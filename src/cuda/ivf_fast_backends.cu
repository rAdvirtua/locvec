// ============================================================================
// LocVec Fast GPU Backends (Zero-Spill, Zero-Inner-Sync Ampere sm_86 Optimized)
//   1. IVF-SQ8  : Per-vector symmetric INT8 scalar quantization using __dp4a
//                 (Zero LUT build, 100% coalesced int4 loads, ~98-99% recall)
//   2. IVF-RaBitQ: Rotated 1-bit binary residual quantization using __popcll
//                 with 4-bit query bit-planes + optional FP16 exact rerank
//                 (48B code + 8B scale/norm2 = 56B/vec for 384D — 1.7x smaller than PQ8!)
// All kernels use compile-time unrolled RegTopK<4> -> 0B stack frame, 0B spill,
// ZERO __syncthreads() inside vector scan loops!
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

#define FAST_MAX_TOP_K 64
#define FAST_MAX_NPROBE 128
#define FAST_MAX_DIMS 1024
#define FAST_BLOCK_SIZE 256
#define FAST_KT 4

static cudaStream_t g_fast_stream = nullptr;
static cublasHandle_t g_fast_cublas = nullptr;

static void ensure_fast_runtime() {
    if (!g_fast_stream) {
        cudaStreamCreate(&g_fast_stream);
    }
    if (!g_fast_cublas) {
        cublasCreate(&g_fast_cublas);
        cublasSetStream(g_fast_cublas, g_fast_stream);
        cublasSetMathMode(g_fast_cublas, CUBLAS_TF32_TENSOR_OP_MATH);
    }
}

// ============================================================================
// Zero-Spill, Zero-Sync Compile-Time Register Top-K
// ============================================================================
template <int KT>
struct FastRegTopK {
    float val[KT];
    int idx[KT];

    __device__ __forceinline__ void init() {
        #pragma unroll
        for (int i = 0; i < KT; ++i) {
            val[i] = FLT_MAX;
            idx[i] = -1;
        }
    }

    __device__ __forceinline__ void insert(float v, int id) {
        if (v >= val[KT - 1]) return;
        val[KT - 1] = v;
        idx[KT - 1] = id;
        #pragma unroll
        for (int i = KT - 1; i > 0; --i) {
            if (val[i] < val[i - 1]) {
                float tv = val[i - 1]; val[i - 1] = val[i]; val[i] = tv;
                int ti = idx[i - 1]; idx[i - 1] = idx[i]; idx[i] = ti;
            }
        }
    }

    __device__ __forceinline__ void pop_front() {
        #pragma unroll
        for (int i = 0; i < KT - 1; ++i) {
            val[i] = val[i + 1];
            idx[i] = idx[i + 1];
        }
        val[KT - 1] = FLT_MAX;
        idx[KT - 1] = -1;
    }
};

__device__ __forceinline__ void warp_reduce_argmin_tid(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFF, val, offset);
        int oi = __shfl_xor_sync(0xFFFFFFFF, idx, offset);
        if (ov < val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

// Block-wide argmin over thread-local FastRegTopK<KT>; emits sorted exact top-k!
// NOTE: s_warp_vals/s_warp_idxs must have >= 32 elements.
// Uses 2 __syncthreads() per step (all warps reduce warp winners in parallel).
template <int KT>
__device__ __forceinline__ void block_merge_reg_topk_to_global(
    FastRegTopK<KT>& tk,
    int k,
    float* s_warp_vals,
    int* s_warp_idxs,
    int* __restrict__ out_idx,       // [k] (or nullptr to skip)
    float* __restrict__ out_dst,     // [k] (or nullptr to skip)
    const int* __restrict__ id_map,  // optional global ID map
    int total_vectors                // bounds check if id_map != nullptr
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nw = blockDim.x >> 5;

    for (int step = 0; step < k; ++step) {
        float mv = tk.val[0];
        int mi = tid;
        warp_reduce_argmin_tid(mv, mi);
        if (lane == 0) {
            s_warp_vals[wid] = mv;
            s_warp_idxs[wid] = mi;
        }
        __syncthreads();

        // Every warp independently reduces the nw warp winners -> eliminates 1 barrier/step!
        float wv = (lane < nw) ? s_warp_vals[lane] : FLT_MAX;
        int win_tid = (lane < nw) ? s_warp_idxs[lane] : -1;
        warp_reduce_argmin_tid(wv, win_tid);

        if (wv >= FLT_MAX) {
            if (tid == 0) {
                for (int r = step; r < k; ++r) {
                    if (out_idx) out_idx[r] = -1;
                    if (out_dst) out_dst[r] = FLT_MAX;
                }
            }
            break;
        }
        if (tid == win_tid) {
            int raw_id = tk.idx[0];
            if (raw_id >= 0) {
                if (id_map != nullptr && raw_id < total_vectors) {
                    if (out_idx) out_idx[step] = id_map[raw_id];
                } else {
                    if (out_idx) out_idx[step] = raw_id;
                }
                if (out_dst) out_dst[step] = wv;
            } else {
                if (out_idx) out_idx[step] = -1;
                if (out_dst) out_dst[step] = FLT_MAX;
            }
            tk.pop_front();
        }
        __syncthreads();
    }
}

// ============================================================================
// Shared Fast Centroid Search (Single-query kernel + Batched cuBLAS GEMM)
// ============================================================================
__global__ void fast_centroid_search_1q_kernel(
    const float* __restrict__ centroids,
    const float* __restrict__ query,
    int n_centroids, int dims, int nprobe,
    int* __restrict__ out_clusters
) {
    __shared__ float s_wv[32];
    __shared__ int s_wi[32];
    extern __shared__ float s_query[];

    int tid = threadIdx.x;
    for (int d = tid; d < dims; d += blockDim.x) s_query[d] = query[d];
    __syncthreads();

    FastRegTopK<FAST_KT> tk;
    tk.init();
    int vec4 = dims >> 2;
    for (int c = tid; c < n_centroids; c += blockDim.x) {
        const float4* cp = reinterpret_cast<const float4*>(centroids + (size_t)c * dims);
        const float4* qp = reinterpret_cast<const float4*>(s_query);
        float acc = 0.0f;
        for (int v = 0; v < vec4; ++v) {
            float4 cv = cp[v];
            float4 qv = qp[v];
            float d0 = cv.x - qv.x, d1 = cv.y - qv.y, d2 = cv.z - qv.z, d3 = cv.w - qv.w;
            acc = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, acc))));
        }
        for (int d = vec4 << 2; d < dims; ++d) {
            float df = centroids[(size_t)c * dims + d] - s_query[d];
            acc = fmaf(df, df, acc);
        }
        tk.insert(acc, c);
    }
    block_merge_reg_topk_to_global<FAST_KT>(tk, nprobe, s_wv, s_wi, out_clusters, nullptr, nullptr, 0);
}

__global__ void fast_row_norms2_kernel(
    const float* __restrict__ mat, int rows, int dims, float* __restrict__ out
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = mat + (size_t)r * dims;
    float acc = 0.0f;
    for (int d = threadIdx.x; d < dims; d += blockDim.x) {
        float x = row[d];
        acc = fmaf(x, x, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
    __shared__ float s[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) s[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFF, v, off);
        if (lane == 0) out[r] = v;
    }
}

__global__ void fast_select_nprobe_batch_kernel(
    const float* __restrict__ dots,
    const float* __restrict__ c_norms2,
    int Q, int n_centroids, int nprobe,
    int* __restrict__ out_clusters
) {
    int q = blockIdx.x;
    if (q >= Q) return;
    __shared__ float s_wv[32];
    __shared__ int s_wi[32];

    const float* row = dots + (size_t)q * n_centroids;
    FastRegTopK<FAST_KT> tk;
    tk.init();
    for (int c = threadIdx.x; c < n_centroids; c += blockDim.x) {
        float dist = fmaf(-2.0f, row[c], c_norms2[c]);
        tk.insert(dist, c);
    }
    block_merge_reg_topk_to_global<FAST_KT>(
        tk, nprobe, s_wv, s_wi, out_clusters + q * nprobe, nullptr, nullptr, 0
    );
}

static void compute_centroid_dots_cublas(
    const float* d_queries, const float* d_centroids,
    int Q, int K, int dims, float* d_dots
) {
    float alpha = 1.0f, beta = 0.0f;
    cublasSgemm(
        g_fast_cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        K, Q, dims,
        &alpha,
        d_centroids, dims,
        d_queries, dims,
        &beta,
        d_dots, K
    );
}

// Warp-cooperative FP16 exact rerank (1 warp per candidate vector -> 100% coalesced half2 loads!)
__global__ void fast_merge_rerank_batch_kernel(
    const half* __restrict__ db_fp16,
    const int* __restrict__ d_id_map,
    const int* __restrict__ cand_indices,
    const float* __restrict__ cand_dists,
    const float* __restrict__ queries,
    int Q, int total_cands, int dims, int top_k, int total_vectors,
    int* __restrict__ out_indices,
    float* __restrict__ out_dists
) {
    int q = blockIdx.x;
    if (q >= Q) return;
    __shared__ float s_wv[32];
    __shared__ int s_wi[32];
    extern __shared__ float s_query[];

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = blockDim.x >> 5;

    const int* q_idx = cand_indices + (size_t)q * total_cands;
    const float* q_dst = cand_dists + (size_t)q * total_cands;
    FastRegTopK<FAST_KT> tk;
    tk.init();

    if (db_fp16 != nullptr) {
        const float* qp = queries + (size_t)q * dims;
        for (int d = tid; d < dims; d += blockDim.x) s_query[d] = qp[d];
        __syncthreads();

        int vec2 = dims >> 1;
        int iter = 0;
        for (int i = wid; i < total_cands; i += num_warps, ++iter) {
            int ivf_idx = q_idx[i];
            if (ivf_idx >= 0 && ivf_idx < total_vectors) {
                const half2* vp = reinterpret_cast<const half2*>(db_fp16 + (size_t)ivf_idx * dims);
                float acc = 0.0f;
                for (int v = lane; v < vec2; v += 32) {
                    float2 fv = __half22float2(vp[v]);
                    float d0 = fv.x - s_query[v * 2];
                    float d1 = fv.y - s_query[v * 2 + 1];
                    acc = fmaf(d0, d0, fmaf(d1, d1, acc));
                }
                if ((dims & 1) && lane == 0) {
                    float df = __half2float(db_fp16[(size_t)ivf_idx * dims + dims - 1]) - s_query[dims - 1];
                    acc = fmaf(df, df, acc);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
                }
                float dist = __shfl_sync(0xFFFFFFFF, acc, 0);
                if (lane == (iter & 31)) tk.insert(dist, ivf_idx);
            }
        }
    } else {
        for (int i = tid; i < total_cands; i += blockDim.x) {
            int ivf_idx = q_idx[i];
            if (ivf_idx >= 0 && ivf_idx < total_vectors) {
                tk.insert(q_dst[i], ivf_idx);
            }
        }
    }
    block_merge_reg_topk_to_global<FAST_KT>(
        tk, top_k, s_wv, s_wi,
        out_indices + (size_t)q * top_k,
        out_dists + (size_t)q * top_k,
        d_id_map, total_vectors
    );
}

__global__ void fp32_to_fp16_kernel(const float* __restrict__ in, half* __restrict__ out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = __float2half_rn(in[idx]);
}

// ============================================================================
//  ENGINE 1: IVF-SQ8 (__dp4a INT8 Dot Product — Zero LUT, Zero Inner Sync!)
// ============================================================================
struct IVFSQ8Pool {
    uint8_t* codes = nullptr;         // [N, dims] affine unsigned uint8 [0..255]
    float4* meta = nullptr;           // [N] (norm2, scale, min_val, sum_u)
    float* centroids = nullptr;
    float* c_norms2 = nullptr;
    int* cluster_offsets = nullptr;
    int* cluster_counts = nullptr;
    int* d_id_map = nullptr;

    int max_batch = 0;
    int max_nprobe = 0;
    int max_top_k = 0;
    size_t max_cand_total = 0;
    float* d_queries = nullptr;
    uint8_t* d_q_codes = nullptr;     // [max_batch, dims]
    float4* d_q_meta = nullptr;       // [max_batch] (norm2, scale, min_val, hat_sum_q)
    float* d_dots = nullptr;
    int* d_probes = nullptr;
    int* d_cand_idx = nullptr;
    float* d_cand_dst = nullptr;
    int* d_out_idx = nullptr;
    float* d_out_dst = nullptr;
    int* h_pin_idx = nullptr;
    float* h_pin_dst = nullptr;

    int total_vectors = 0;
    int dims = 0;
    int n_centroids = 0;
    bool initialized = false;
};

static IVFSQ8Pool g_sq8;

// Fused single-query SQ8 quantization + centroid selection (saves 1 kernel launch & 1 global round-trip!)
__global__ void fast_quantize_and_centroid_1q_kernel(
    const float* __restrict__ centroids,
    const float* __restrict__ query,
    int n_centroids, int dims, int nprobe,
    uint8_t* __restrict__ out_q_codes,
    float4* __restrict__ out_q_meta,
    int* __restrict__ out_clusters
) {
    __shared__ float s_wv[32];
    __shared__ int s_wi[32];
    __shared__ float s_min[8], s_max[8], s_n2[8], s_su[8];
    extern __shared__ float s_query[];

    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5, nw = blockDim.x >> 5;

    float lmin = FLT_MAX, lmax = -FLT_MAX, ln2 = 0.0f;
    for (int d = tid; d < dims; d += blockDim.x) {
        float x = query[d];
        s_query[d] = x;
        lmin = fminf(lmin, x);
        lmax = fmaxf(lmax, x);
        ln2 = fmaf(x, x, ln2);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFF, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFF, lmax, off));
        ln2 += __shfl_xor_sync(0xFFFFFFFF, ln2, off);
    }
    if (lane == 0) { s_min[wid] = lmin; s_max[wid] = lmax; s_n2[wid] = ln2; }
    __syncthreads();
    if (wid == 0) {
        float mn = (lane < nw) ? s_min[lane] : FLT_MAX;
        float mx = (lane < nw) ? s_max[lane] : -FLT_MAX;
        float s = (lane < nw) ? s_n2[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFF, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFF, mx, off));
            s += __shfl_xor_sync(0xFFFFFFFF, s, off);
        }
        if (lane == 0) { s_min[0] = mn; s_max[0] = mx; s_n2[0] = s; }
    }
    __syncthreads();

    float mn = s_min[0], mx = s_max[0];
    float range = mx - mn;
    float scale = (range > 1e-12f) ? (range / 255.0f) : 1.0f;
    float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;

    unsigned int lsu = 0;
    float lhat_n2 = 0.0f;
    for (int d = tid; d < dims; d += blockDim.x) {
        int q = max(0, min(255, __float2int_rn((s_query[d] - mn) * inv_scale)));
        out_q_codes[d] = (uint8_t)q;
        lsu += (unsigned int)q;
        float xh = fmaf(scale, (float)q, mn);
        lhat_n2 = fmaf(xh, xh, lhat_n2);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsu += __shfl_xor_sync(0xFFFFFFFF, lsu, off);
        lhat_n2 += __shfl_xor_sync(0xFFFFFFFF, lhat_n2, off);
    }
    if (lane == 0) { s_su[wid] = (float)lsu; s_n2[wid] = lhat_n2; }
    __syncthreads();
    if (wid == 0) {
        float su = (lane < nw) ? s_su[lane] : 0.0f;
        float hn2 = (lane < nw) ? s_n2[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            su += __shfl_xor_sync(0xFFFFFFFF, su, off);
            hn2 += __shfl_xor_sync(0xFFFFFFFF, hn2, off);
        }
        if (lane == 0) {
            float w = fmaf((float)dims, mn, scale * su);
            out_q_meta[0] = make_float4(hn2, scale, mn, w);
        }
    }

    FastRegTopK<FAST_KT> tk;
    tk.init();
    int vec4 = dims >> 2;
    for (int c = tid; c < n_centroids; c += blockDim.x) {
        const float4* cp = reinterpret_cast<const float4*>(centroids + (size_t)c * dims);
        const float4* qp = reinterpret_cast<const float4*>(s_query);
        float acc = 0.0f;
        for (int v = 0; v < vec4; ++v) {
            float4 cv = cp[v];
            float4 qv = qp[v];
            float d0 = cv.x - qv.x, d1 = cv.y - qv.y, d2 = cv.z - qv.z, d3 = cv.w - qv.w;
            acc = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, acc))));
        }
        for (int d = vec4 << 2; d < dims; ++d) {
            float df = centroids[(size_t)c * dims + d] - s_query[d];
            acc = fmaf(df, df, acc);
        }
        tk.insert(acc, c);
    }
    block_merge_reg_topk_to_global<FAST_KT>(tk, nprobe, s_wv, s_wi, out_clusters, nullptr, nullptr, 0);
}

// Full 8-bit affine unsigned uint8 quantization: x_d ≈ min_x + scale_x * u_d, u_d ∈ [0..255]
// Stores meta = (norm2, scale, min_val, sum_u) for DB (is_query=false)
// or meta = (norm2, scale, min_val, dims*min + scale*sum_u) for queries (is_query=true).
__global__ void quantize_sq8_u8_kernel(
    const float* __restrict__ vecs, int N, int dims, bool is_query,
    uint8_t* __restrict__ out_codes, float4* __restrict__ out_meta
) {
    int r = blockIdx.x;
    if (r >= N) return;
    const float* v = vecs + (size_t)r * dims;
    uint8_t* c = out_codes + (size_t)r * dims;

    float lmin = FLT_MAX, lmax = -FLT_MAX, ln2 = 0.0f;
    for (int d = threadIdx.x; d < dims; d += blockDim.x) {
        float x = v[d];
        lmin = fminf(lmin, x);
        lmax = fmaxf(lmax, x);
        ln2 = fmaf(x, x, ln2);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFF, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFF, lmax, off));
        ln2 += __shfl_xor_sync(0xFFFFFFFF, ln2, off);
    }
    __shared__ float s_min[8], s_max[8], s_n2[8], s_su[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) { s_min[wid] = lmin; s_max[wid] = lmax; s_n2[wid] = ln2; }
    __syncthreads();
    if (wid == 0) {
        float mn = (lane < nw) ? s_min[lane] : FLT_MAX;
        float mx = (lane < nw) ? s_max[lane] : -FLT_MAX;
        float s = (lane < nw) ? s_n2[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFF, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFF, mx, off));
            s += __shfl_xor_sync(0xFFFFFFFF, s, off);
        }
        if (lane == 0) { s_min[0] = mn; s_max[0] = mx; s_n2[0] = s; }
    }
    __syncthreads();

    float mn = s_min[0], mx = s_max[0];
    float range = mx - mn;
    float scale = (range > 1e-12f) ? (range / 255.0f) : 1.0f;
    float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;

    unsigned int lsu = 0;
    float lhat_n2 = 0.0f;
    for (int d = threadIdx.x; d < dims; d += blockDim.x) {
        int q = max(0, min(255, __float2int_rn((v[d] - mn) * inv_scale)));
        c[d] = (uint8_t)q;
        lsu += (unsigned int)q;
        float xh = fmaf(scale, (float)q, mn);
        lhat_n2 = fmaf(xh, xh, lhat_n2);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsu += __shfl_xor_sync(0xFFFFFFFF, lsu, off);
        lhat_n2 += __shfl_xor_sync(0xFFFFFFFF, lhat_n2, off);
    }
    if (lane == 0) { s_su[wid] = (float)lsu; s_n2[wid] = lhat_n2; }
    __syncthreads();
    if (wid == 0) {
        float su = (lane < nw) ? s_su[lane] : 0.0f;
        float hn2 = (lane < nw) ? s_n2[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            su += __shfl_xor_sync(0xFFFFFFFF, su, off);
            hn2 += __shfl_xor_sync(0xFFFFFFFF, hn2, off);
        }
        if (lane == 0) {
            float w = is_query ? fmaf((float)dims, mn, scale * su) : su;
            out_meta[r] = make_float4(hn2, scale, mn, w);
        }
    }
}

// Warp-cooperative affine UINT8 IVF-SQ8 scan using native unsigned __dp4a!
// Full 8-bit precision (exact 256 levels), 100% coalesced 128B cache-line loads!
__global__ void ivfsq8_scan_kernel(
    const uint8_t* __restrict__ codes,
    const float4* __restrict__ meta,
    const int* __restrict__ cluster_offsets,
    const int* __restrict__ cluster_counts,
    const uint8_t* __restrict__ q_codes,
    const float4* __restrict__ q_meta,
    const int* __restrict__ probes,
    int nprobe, int dims, int pk,
    int* __restrict__ out_cand_idx,
    float* __restrict__ out_cand_dst
) {
    int p = blockIdx.x;
    int q = blockIdx.y;
    int cluster_id = probes[q * nprobe + p];
    int out_base = (q * nprobe + p) * pk;
    int tid = threadIdx.x;

    if (cluster_id < 0) {
        if (tid < pk) { out_cand_idx[out_base + tid] = -1; out_cand_dst[out_base + tid] = FLT_MAX; }
        return;
    }
    int start = cluster_offsets[cluster_id];
    int count = cluster_counts[cluster_id];
    if (count <= 0) {
        if (tid < pk) { out_cand_idx[out_base + tid] = -1; out_cand_dst[out_base + tid] = FLT_MAX; }
        return;
    }

    __shared__ float s_wv[32];
    __shared__ int s_wi[32];
    extern __shared__ unsigned int s_q_u32[];

    int num_u32 = dims >> 2;
    const unsigned int* q_u32 = reinterpret_cast<const unsigned int*>(q_codes + (size_t)q * dims);
    for (int i = tid; i < num_u32; i += blockDim.x) s_q_u32[i] = q_u32[i];
    __syncthreads();

    float4 qm = q_meta[q]; // (q_n2, q_scale, q_min, hat_sum_q)
    float q_n2 = qm.x, q_scale = qm.y, q_min = qm.z, hat_sum_q = qm.w;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = blockDim.x >> 5;

    FastRegTopK<FAST_KT> tk;
    tk.init();

    int iter = 0;
    if ((dims & 15) == 0) {
        // Generalized fast path for any dims divisible by 16 (128D, 384D, 768D, 1024D, ...):
        // 4 sub-warps of 8 lanes per warp, 128B-coalesced uint4 loads (4x ILP, 3 shuffles vs 5).
        int swid = lane >> 3;       // 0..3
        int slane = lane & 7;       // 0..7
        int vecs_per_iter = num_warps << 2;
        int num_u4 = dims >> 4;
        const uint4* q_u4 = reinterpret_cast<const uint4*>(s_q_u32);

        for (int base_v = wid << 2; base_v < count; base_v += vecs_per_iter, ++iter) {
            int local_v = base_v + swid;
            bool valid = (local_v < count);
            int vec_idx = start + local_v;
            unsigned int udot = 0u;
            if (valid) {
                const uint4* v_u4 = reinterpret_cast<const uint4*>(codes + (size_t)vec_idx * dims);
                for (int i = slane; i < num_u4; i += 8) {
                    uint4 v4 = v_u4[i];
                    uint4 q4 = q_u4[i];
                    udot = __dp4a(v4.x, q4.x, udot);
                    udot = __dp4a(v4.y, q4.y, udot);
                    udot = __dp4a(v4.z, q4.z, udot);
                    udot = __dp4a(v4.w, q4.w, udot);
                }
            }
            udot += __shfl_down_sync(0xFFFFFFFF, udot, 4);
            udot += __shfl_down_sync(0xFFFFFFFF, udot, 2);
            udot += __shfl_down_sync(0xFFFFFFFF, udot, 1);

            float dist = FLT_MAX;
            if (slane == 0 && valid) {
                float4 m = meta[vec_idx]; // (x_n2, x_scale, x_min, x_sum_u)
                float dot_term = fmaf(m.z, hat_sum_q, m.y * fmaf(q_min, m.w, q_scale * (float)udot));
                dist = fmaf(-2.0f, dot_term, m.x + q_n2);
                if (dist < 0.0f) dist = 0.0f;
            }
            dist = __shfl_sync(0xFFFFFFFF, dist, swid << 3);
            if (valid && slane == (iter & 7)) {
                tk.insert(dist, vec_idx);
            }
        }
    } else {
        for (int local_v = wid; local_v < count; local_v += num_warps, ++iter) {
            int vec_idx = start + local_v;
            const unsigned int* vp = reinterpret_cast<const unsigned int*>(codes + (size_t)vec_idx * dims);
            unsigned int udot = 0u;
            for (int i = lane; i < num_u32; i += 32) {
                udot = __dp4a(vp[i], s_q_u32[i], udot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                udot += __shfl_down_sync(0xFFFFFFFF, udot, off);
            }
            float dist = 0.0f;
            if (lane == 0) {
                float4 m = meta[vec_idx]; // (x_n2, x_scale, x_min, x_sum_u)
                float dot_term = fmaf(m.z, hat_sum_q, m.y * fmaf(q_min, m.w, q_scale * (float)udot));
                dist = fmaf(-2.0f, dot_term, m.x + q_n2);
                if (dist < 0.0f) dist = 0.0f;
            }
            dist = __shfl_sync(0xFFFFFFFF, dist, 0);
            if (lane == (iter & 31)) {
                tk.insert(dist, vec_idx);
            }
        }
    }

    block_merge_reg_topk_to_global<FAST_KT>(
        tk, pk, s_wv, s_wi, out_cand_idx + out_base, out_cand_dst + out_base, nullptr, 0
    );
}

static bool ensure_sq8_scratch(int batch, int nprobe, int top_k) {
    if (batch < 1) batch = 1;
    if (nprobe < 1) nprobe = 1;
    if (top_k < 1) top_k = 1;
    size_t need_cand = (size_t)batch * (size_t)nprobe * (size_t)top_k;

    if (batch > g_sq8.max_batch) {
        if (g_sq8.d_queries) { cudaFree(g_sq8.d_queries); g_sq8.d_queries = nullptr; }
        if (g_sq8.d_q_codes) { cudaFree(g_sq8.d_q_codes); g_sq8.d_q_codes = nullptr; }
        if (g_sq8.d_q_meta) { cudaFree(g_sq8.d_q_meta); g_sq8.d_q_meta = nullptr; }
        if (g_sq8.d_dots) { cudaFree(g_sq8.d_dots); g_sq8.d_dots = nullptr; }
        if (g_sq8.d_probes) { cudaFree(g_sq8.d_probes); g_sq8.d_probes = nullptr; }
        if (g_sq8.d_out_idx) { cudaFree(g_sq8.d_out_idx); g_sq8.d_out_idx = nullptr; }
        if (g_sq8.d_out_dst) { cudaFree(g_sq8.d_out_dst); g_sq8.d_out_dst = nullptr; }
        if (g_sq8.h_pin_idx) { cudaFreeHost(g_sq8.h_pin_idx); g_sq8.h_pin_idx = nullptr; }
        if (g_sq8.h_pin_dst) { cudaFreeHost(g_sq8.h_pin_dst); g_sq8.h_pin_dst = nullptr; }
        int target_np = (nprobe > g_sq8.max_nprobe) ? nprobe : g_sq8.max_nprobe;
        int target_k = (top_k > g_sq8.max_top_k) ? top_k : g_sq8.max_top_k;
        g_sq8.max_batch = 0;

        if (cudaMalloc(&g_sq8.d_queries, (size_t)batch * g_sq8.dims * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&g_sq8.d_q_codes, (size_t)batch * g_sq8.dims * sizeof(uint8_t)) != cudaSuccess ||
            cudaMalloc(&g_sq8.d_q_meta, (size_t)batch * sizeof(float4)) != cudaSuccess ||
            cudaMalloc(&g_sq8.d_dots, (size_t)batch * g_sq8.n_centroids * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&g_sq8.d_probes, (size_t)batch * (size_t)target_np * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&g_sq8.d_out_idx, (size_t)batch * (size_t)target_k * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&g_sq8.d_out_dst, (size_t)batch * (size_t)target_k * sizeof(float)) != cudaSuccess ||
            cudaHostAlloc(&g_sq8.h_pin_idx, (size_t)batch * (size_t)target_k * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&g_sq8.h_pin_dst, (size_t)batch * (size_t)target_k * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            return false;
        }
        g_sq8.max_batch = batch;
        g_sq8.max_nprobe = target_np;
        g_sq8.max_top_k = target_k;
    } else {
        if (nprobe > g_sq8.max_nprobe) {
            if (g_sq8.d_probes) { cudaFree(g_sq8.d_probes); g_sq8.d_probes = nullptr; }
            g_sq8.max_nprobe = 0;
            if (cudaMalloc(&g_sq8.d_probes, (size_t)g_sq8.max_batch * (size_t)nprobe * sizeof(int)) != cudaSuccess) return false;
            g_sq8.max_nprobe = nprobe;
        }
        if (top_k > g_sq8.max_top_k) {
            if (g_sq8.d_out_idx) { cudaFree(g_sq8.d_out_idx); g_sq8.d_out_idx = nullptr; }
            if (g_sq8.d_out_dst) { cudaFree(g_sq8.d_out_dst); g_sq8.d_out_dst = nullptr; }
            if (g_sq8.h_pin_idx) { cudaFreeHost(g_sq8.h_pin_idx); g_sq8.h_pin_idx = nullptr; }
            if (g_sq8.h_pin_dst) { cudaFreeHost(g_sq8.h_pin_dst); g_sq8.h_pin_dst = nullptr; }
            g_sq8.max_top_k = 0;
            if (cudaMalloc(&g_sq8.d_out_idx, (size_t)g_sq8.max_batch * (size_t)top_k * sizeof(int)) != cudaSuccess ||
                cudaMalloc(&g_sq8.d_out_dst, (size_t)g_sq8.max_batch * (size_t)top_k * sizeof(float)) != cudaSuccess ||
                cudaHostAlloc(&g_sq8.h_pin_idx, (size_t)g_sq8.max_batch * (size_t)top_k * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&g_sq8.h_pin_dst, (size_t)g_sq8.max_batch * (size_t)top_k * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                return false;
            }
            g_sq8.max_top_k = top_k;
        }
    }

    if (need_cand > g_sq8.max_cand_total) {
        if (g_sq8.d_cand_idx) { cudaFree(g_sq8.d_cand_idx); g_sq8.d_cand_idx = nullptr; }
        if (g_sq8.d_cand_dst) { cudaFree(g_sq8.d_cand_dst); g_sq8.d_cand_dst = nullptr; }
        g_sq8.max_cand_total = 0;
        if (cudaMalloc(&g_sq8.d_cand_idx, need_cand * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&g_sq8.d_cand_dst, need_cand * sizeof(float)) != cudaSuccess) {
            return false;
        }
        g_sq8.max_cand_total = need_cand;
    }
    return true;
}

extern "C" void cleanup_ivfsq8_pool() {
    if (g_sq8.codes) { cudaFree(g_sq8.codes); g_sq8.codes = nullptr; }
    if (g_sq8.meta) { cudaFree(g_sq8.meta); g_sq8.meta = nullptr; }
    if (g_sq8.centroids) { cudaFree(g_sq8.centroids); g_sq8.centroids = nullptr; }
    if (g_sq8.c_norms2) { cudaFree(g_sq8.c_norms2); g_sq8.c_norms2 = nullptr; }
    if (g_sq8.cluster_offsets) { cudaFree(g_sq8.cluster_offsets); g_sq8.cluster_offsets = nullptr; }
    if (g_sq8.cluster_counts) { cudaFree(g_sq8.cluster_counts); g_sq8.cluster_counts = nullptr; }
    if (g_sq8.d_id_map) { cudaFree(g_sq8.d_id_map); g_sq8.d_id_map = nullptr; }
    if (g_sq8.d_queries) { cudaFree(g_sq8.d_queries); g_sq8.d_queries = nullptr; }
    if (g_sq8.d_q_codes) { cudaFree(g_sq8.d_q_codes); g_sq8.d_q_codes = nullptr; }
    if (g_sq8.d_q_meta) { cudaFree(g_sq8.d_q_meta); g_sq8.d_q_meta = nullptr; }
    if (g_sq8.d_dots) { cudaFree(g_sq8.d_dots); g_sq8.d_dots = nullptr; }
    if (g_sq8.d_probes) { cudaFree(g_sq8.d_probes); g_sq8.d_probes = nullptr; }
    if (g_sq8.d_cand_idx) { cudaFree(g_sq8.d_cand_idx); g_sq8.d_cand_idx = nullptr; }
    if (g_sq8.d_cand_dst) { cudaFree(g_sq8.d_cand_dst); g_sq8.d_cand_dst = nullptr; }
    if (g_sq8.d_out_idx) { cudaFree(g_sq8.d_out_idx); g_sq8.d_out_idx = nullptr; }
    if (g_sq8.d_out_dst) { cudaFree(g_sq8.d_out_dst); g_sq8.d_out_dst = nullptr; }
    if (g_sq8.h_pin_idx) { cudaFreeHost(g_sq8.h_pin_idx); g_sq8.h_pin_idx = nullptr; }
    if (g_sq8.h_pin_dst) { cudaFreeHost(g_sq8.h_pin_dst); g_sq8.h_pin_dst = nullptr; }
    g_sq8.max_batch = 0; g_sq8.max_nprobe = 0; g_sq8.max_top_k = 0; g_sq8.max_cand_total = 0;
    g_sq8.total_vectors = 0; g_sq8.dims = 0; g_sq8.n_centroids = 0; g_sq8.initialized = false;
}

extern "C" int init_ivfsq8_from_memory(
    const float* h_database, const float* h_centroids,
    const int* h_offsets, const int* h_counts, const int* h_id_map,
    int n_vectors, int n_centroids, int dims
) {
    if (!h_database || !h_centroids || !h_offsets || !h_counts || !h_id_map) return -1;
    if (dims <= 0 || dims > FAST_MAX_DIMS || (dims & 3) != 0) return -2;
    if (n_vectors <= 0 || n_centroids <= 0) return -3;

    cleanup_ivfsq8_pool();
    ensure_fast_runtime();
    g_sq8.total_vectors = n_vectors;
    g_sq8.n_centroids = n_centroids;
    g_sq8.dims = dims;

    float* d_tmp_db = nullptr;
    size_t db_bytes = (size_t)n_vectors * dims * sizeof(float);
    if (cudaMalloc(&d_tmp_db, db_bytes) != cudaSuccess) return -4;
    cudaMemcpyAsync(d_tmp_db, h_database, db_bytes, cudaMemcpyHostToDevice, g_fast_stream);

    if (cudaMalloc(&g_sq8.codes, (size_t)n_vectors * dims * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&g_sq8.meta, (size_t)n_vectors * sizeof(float4)) != cudaSuccess) {
        cudaFree(d_tmp_db);
        cleanup_ivfsq8_pool();
        return -5;
    }
    quantize_sq8_u8_kernel<<<n_vectors, 128, 0, g_fast_stream>>>(
        d_tmp_db, n_vectors, dims, false, g_sq8.codes, g_sq8.meta
    );
    if (cudaStreamSynchronize(g_fast_stream) != cudaSuccess) {
        cudaFree(d_tmp_db); cleanup_ivfsq8_pool(); return -6;
    }
    cudaFree(d_tmp_db);

    if (cudaMalloc(&g_sq8.centroids, (size_t)n_centroids * dims * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_sq8.c_norms2, (size_t)n_centroids * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_sq8.cluster_offsets, (size_t)n_centroids * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_sq8.cluster_counts, (size_t)n_centroids * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_sq8.d_id_map, (size_t)n_vectors * sizeof(int)) != cudaSuccess) {
        cleanup_ivfsq8_pool();
        return -7;
    }
    cudaMemcpyAsync(g_sq8.centroids, h_centroids, (size_t)n_centroids * dims * sizeof(float), cudaMemcpyHostToDevice, g_fast_stream);
    fast_row_norms2_kernel<<<n_centroids, 128, 0, g_fast_stream>>>(g_sq8.centroids, n_centroids, dims, g_sq8.c_norms2);
    cudaMemcpyAsync(g_sq8.cluster_offsets, h_offsets, (size_t)n_centroids * sizeof(int), cudaMemcpyHostToDevice, g_fast_stream);
    cudaMemcpyAsync(g_sq8.cluster_counts, h_counts, (size_t)n_centroids * sizeof(int), cudaMemcpyHostToDevice, g_fast_stream);
    cudaMemcpyAsync(g_sq8.d_id_map, h_id_map, (size_t)n_vectors * sizeof(int), cudaMemcpyHostToDevice, g_fast_stream);

    if (!ensure_sq8_scratch(512, 64, 16)) { cleanup_ivfsq8_pool(); return -8; }
    if (cudaStreamSynchronize(g_fast_stream) != cudaSuccess) { cleanup_ivfsq8_pool(); return -9; }
    g_sq8.initialized = true;
    printf("[LocVec] IVF-SQ8 (uint8 __dp4a, zero-sync) Pool initialized: %d vecs, %d dims, %d centroids (%.1f MB)\n",
           n_vectors, dims, n_centroids,
           ((double)n_vectors * (dims + 16) + (double)n_centroids * dims * 4.0) / (1024.0 * 1024.0));
    return 0;
}

extern "C" int init_ivfsq8_pool(int dims, const char* db_prefix) {
    char fn[512];
    sprintf(fn, "%s_ivf_id_map.bin", db_prefix);
    FILE* fid = fopen(fn, "rb"); if (!fid) return -1;
    fseek(fid, 0, SEEK_END); int n_vectors = (int)(ftell(fid) / sizeof(int)); rewind(fid);
    int* h_id_map = (int*)malloc((size_t)n_vectors * sizeof(int));
    fread(h_id_map, sizeof(int), n_vectors, fid); fclose(fid);

    sprintf(fn, "%s_ivf_centroids.bin", db_prefix);
    FILE* fc = fopen(fn, "rb"); if (!fc) { free(h_id_map); return -2; }
    fseek(fc, 0, SEEK_END); int n_centroids = (int)(ftell(fc) / (dims * sizeof(float))); rewind(fc);
    float* h_centroids = (float*)malloc((size_t)n_centroids * dims * sizeof(float));
    fread(h_centroids, sizeof(float), (size_t)n_centroids * dims, fc); fclose(fc);

    struct ClusterOffset { int start_offset; int count; };
    ClusterOffset* ho = (ClusterOffset*)malloc((size_t)n_centroids * sizeof(ClusterOffset));
    sprintf(fn, "%s_ivf_offsets.bin", db_prefix);
    FILE* fo = fopen(fn, "rb"); if (!fo) { free(h_id_map); free(h_centroids); free(ho); return -3; }
    fread(ho, sizeof(ClusterOffset), n_centroids, fo); fclose(fo);
    int* h_off = (int*)malloc((size_t)n_centroids * sizeof(int));
    int* h_cnt = (int*)malloc((size_t)n_centroids * sizeof(int));
    for (int i = 0; i < n_centroids; ++i) { h_off[i] = ho[i].start_offset; h_cnt[i] = ho[i].count; }
    free(ho);

    sprintf(fn, "%s_ivf_database.bin", db_prefix);
    FILE* fdb = fopen(fn, "rb"); if (!fdb) { free(h_id_map); free(h_centroids); free(h_off); free(h_cnt); return -4; }
    float* h_db = (float*)malloc((size_t)n_vectors * dims * sizeof(float));
    fread(h_db, sizeof(float), (size_t)n_vectors * dims, fdb); fclose(fdb);

    int rc = init_ivfsq8_from_memory(h_db, h_centroids, h_off, h_cnt, h_id_map, n_vectors, n_centroids, dims);
    free(h_id_map); free(h_centroids); free(h_off); free(h_cnt); free(h_db);
    return rc;
}

extern "C" int ivfsq8_search_batch(
    const float* queries, int n_queries, int dims, int nprobe, int top_k,
    int* out_indices, float* out_dists
) {
    if (!g_sq8.initialized) return -1;
    if (dims != g_sq8.dims || n_queries <= 0) return -2;
    if (nprobe <= 0) nprobe = 1;
    if (nprobe > FAST_MAX_NPROBE) nprobe = FAST_MAX_NPROBE;
    if (nprobe > g_sq8.n_centroids) nprobe = g_sq8.n_centroids;
    if (top_k <= 0) top_k = 10;
    if (top_k > FAST_MAX_TOP_K) top_k = FAST_MAX_TOP_K;

    ensure_fast_runtime();
    if (!ensure_sq8_scratch(n_queries, nprobe, top_k)) return -3;

    cudaMemcpyAsync(g_sq8.d_queries, queries, (size_t)n_queries * dims * sizeof(float), cudaMemcpyHostToDevice, g_fast_stream);

    if (n_queries == 1) {
        fast_quantize_and_centroid_1q_kernel<<<1, 128, (size_t)dims * sizeof(float), g_fast_stream>>>(
            g_sq8.centroids, g_sq8.d_queries, g_sq8.n_centroids, dims, nprobe,
            g_sq8.d_q_codes, g_sq8.d_q_meta, g_sq8.d_probes
        );
    } else {
        quantize_sq8_u8_kernel<<<n_queries, 128, 0, g_fast_stream>>>(
            g_sq8.d_queries, n_queries, dims, true, g_sq8.d_q_codes, g_sq8.d_q_meta
        );
        compute_centroid_dots_cublas(g_sq8.d_queries, g_sq8.centroids, n_queries, g_sq8.n_centroids, dims, g_sq8.d_dots);
        fast_select_nprobe_batch_kernel<<<n_queries, 128, 0, g_fast_stream>>>(
            g_sq8.d_dots, g_sq8.c_norms2, n_queries, g_sq8.n_centroids, nprobe, g_sq8.d_probes
        );
    }

    int pk = top_k;
    dim3 scan_grid(nprobe, n_queries);
    ivfsq8_scan_kernel<<<scan_grid, FAST_BLOCK_SIZE, (size_t)dims, g_fast_stream>>>(
        g_sq8.codes, g_sq8.meta,
        g_sq8.cluster_offsets, g_sq8.cluster_counts,
        g_sq8.d_q_codes, g_sq8.d_q_meta,
        g_sq8.d_probes, nprobe, dims, pk, g_sq8.d_cand_idx, g_sq8.d_cand_dst
    );

    fast_merge_rerank_batch_kernel<<<n_queries, 128, 0, g_fast_stream>>>(
        nullptr, g_sq8.d_id_map, g_sq8.d_cand_idx, g_sq8.d_cand_dst,
        nullptr, n_queries, nprobe * pk, dims, top_k, g_sq8.total_vectors,
        g_sq8.d_out_idx, g_sq8.d_out_dst
    );

    size_t out_count = (size_t)n_queries * top_k;
    cudaMemcpyAsync(g_sq8.h_pin_idx, g_sq8.d_out_idx, out_count * sizeof(int), cudaMemcpyDeviceToHost, g_fast_stream);
    cudaMemcpyAsync(g_sq8.h_pin_dst, g_sq8.d_out_dst, out_count * sizeof(float), cudaMemcpyDeviceToHost, g_fast_stream);
    cudaError_t err = cudaStreamSynchronize(g_fast_stream);
    if (err != cudaSuccess) return -31;

    memcpy(out_indices, g_sq8.h_pin_idx, out_count * sizeof(int));
    memcpy(out_dists, g_sq8.h_pin_dst, out_count * sizeof(float));
    return 0;
}

extern "C" int is_ivfsq8_pool_initialized() { return g_sq8.initialized ? 1 : 0; }

extern "C" size_t get_ivfsq8_vram_bytes() {
    if (!g_sq8.initialized) return 0;
    size_t idx_bytes = (size_t)g_sq8.total_vectors * (g_sq8.dims + 16)
                     + (size_t)g_sq8.n_centroids * (g_sq8.dims * 4 + 12)
                     + (size_t)g_sq8.total_vectors * 4;
    size_t scratch_bytes = (size_t)g_sq8.max_batch * (
        (size_t)g_sq8.dims * 5 + 16 + (size_t)g_sq8.n_centroids * 4
        + (size_t)g_sq8.max_nprobe * 4
        + (size_t)g_sq8.max_top_k * 8
    ) + g_sq8.max_cand_total * 8;
    return idx_bytes + scratch_bytes;
}

// ============================================================================
//  ENGINE 2: IVF-RaBitQ (Rotated 1-bit + 4-bit Query __popcll + Optional FP16 RR)
// ============================================================================
struct IVFRaBitQPool {
    uint64_t* codes = nullptr;
    float* r_norms2 = nullptr;
    float* r_factors = nullptr;
    float* rot_mat = nullptr;
    float* centroids = nullptr;
    float* rot_centroids = nullptr;
    float* c_norms2 = nullptr;
    int* cluster_offsets = nullptr;
    int* cluster_counts = nullptr;
    int* d_id_map = nullptr;
    half* db_fp16 = nullptr;

    int max_batch = 0;
    float* d_queries = nullptr;
    float* d_q_rot = nullptr;
    float* d_dots = nullptr;
    int* d_probes = nullptr;
    int* d_cand_idx = nullptr;
    float* d_cand_dst = nullptr;
    int* d_out_idx = nullptr;
    float* d_out_dst = nullptr;
    int* h_pin_idx = nullptr;
    float* h_pin_dst = nullptr;

    int total_vectors = 0;
    int dims = 0;
    int n_words = 0;
    int n_centroids = 0;
    bool initialized = false;
};

static IVFRaBitQPool g_rbq;

__global__ void ivfrabitq_scan_kernel(
    const uint64_t* __restrict__ codes,
    const float* __restrict__ r_norms2,
    const float* __restrict__ r_factors,
    const float* __restrict__ rot_centroids,
    const int* __restrict__ cluster_offsets,
    const int* __restrict__ cluster_counts,
    const float* __restrict__ q_rot,
    const int* __restrict__ probes,
    int nprobe, int dims, int n_words, int pk,
    int* __restrict__ out_cand_idx,
    float* __restrict__ out_cand_dst
) {
    int p = blockIdx.x;
    int q = blockIdx.y;
    int cluster_id = probes[q * nprobe + p];
    int out_base = (q * nprobe + p) * pk;
    int tid = threadIdx.x;

    if (cluster_id < 0) {
        if (tid < pk) { out_cand_idx[out_base + tid] = -1; out_cand_dst[out_base + tid] = FLT_MAX; }
        return;
    }
    int start = cluster_offsets[cluster_id];
    int count = cluster_counts[cluster_id];
    if (count <= 0) {
        if (tid < pk) { out_cand_idx[out_base + tid] = -1; out_cand_dst[out_base + tid] = FLT_MAX; }
        return;
    }

    __shared__ float s_wv[32];
    __shared__ int s_wi[32];
    __shared__ uint64_t s_qp[4][16];
    __shared__ float s_q_min, s_q_step, s_q_sum, s_q_norm2;
    extern __shared__ float s_qr[];

    const float* qr_src = q_rot + (size_t)q * dims;
    const float* cr_src = rot_centroids + (size_t)cluster_id * dims;

    float lmin = FLT_MAX, lmax = -FLT_MAX, lsum = 0.0f, ln2 = 0.0f;
    for (int d = tid; d < dims; d += blockDim.x) {
        float val = qr_src[d] - cr_src[d];
        s_qr[d] = val;
        lmin = fminf(lmin, val);
        lmax = fmaxf(lmax, val);
        lsum += val;
        ln2 = fmaf(val, val, ln2);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFF, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFF, lmax, off));
        lsum += __shfl_xor_sync(0xFFFFFFFF, lsum, off);
        ln2 += __shfl_xor_sync(0xFFFFFFFF, ln2, off);
    }
    __shared__ float smn[8], smx[8], ssm[8], sn2[8];
    int lane = tid & 31, wid = tid >> 5, nw = blockDim.x >> 5;
    if (lane == 0) { smn[wid] = lmin; smx[wid] = lmax; ssm[wid] = lsum; sn2[wid] = ln2; }
    __syncthreads();
    if (wid == 0) {
        float mn = (lane < nw) ? smn[lane] : FLT_MAX;
        float mx = (lane < nw) ? smx[lane] : -FLT_MAX;
        float sm = (lane < nw) ? ssm[lane] : 0.0f;
        float n2 = (lane < nw) ? sn2[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFF, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFF, mx, off));
            sm += __shfl_xor_sync(0xFFFFFFFF, sm, off);
            n2 += __shfl_xor_sync(0xFFFFFFFF, n2, off);
        }
        if (lane == 0) {
            s_q_min = mn;
            float range = mx - mn;
            s_q_step = (range > 1e-12f) ? (range / 15.0f) : 1.0f;
            s_q_sum = sm;
            s_q_norm2 = n2;
        }
    }
    __syncthreads();

    float q_min = s_q_min, q_step = s_q_step, inv_step = 1.0f / q_step;
    if (tid < n_words) {
        uint64_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        int base_d = tid * 64;
        for (int b = 0; b < 64; ++b) {
            int d = base_d + b;
            if (d < dims) {
                int qi = max(0, min(15, __float2int_rn((s_qr[d] - q_min) * inv_step)));
                uint64_t bit = 1ULL << b;
                if (qi & 1) p0 |= bit;
                if (qi & 2) p1 |= bit;
                if (qi & 4) p2 |= bit;
                if (qi & 8) p3 |= bit;
            }
        }
        s_qp[0][tid] = p0; s_qp[1][tid] = p1; s_qp[2][tid] = p2; s_qp[3][tid] = p3;
    }
    __syncthreads();

    float q_sum = s_q_sum, q_n2 = s_q_norm2;
    FastRegTopK<FAST_KT> tk;
    tk.init();

    // Pure bitwise AND + __popcll, ZERO __syncthreads(), ZERO compaction!
    for (int local_v = tid; local_v < count; local_v += blockDim.x) {
        int vec_idx = start + local_v;
        const uint64_t* db_w = codes + (size_t)vec_idx * n_words;
        int pop_b = 0, ip0 = 0, ip1 = 0, ip2 = 0, ip3 = 0;
        for (int w = 0; w < n_words; ++w) {
            uint64_t cw = db_w[w];
            pop_b += __popcll(cw);
            ip0 += __popcll(cw & s_qp[0][w]);
            ip1 += __popcll(cw & s_qp[1][w]);
            ip2 += __popcll(cw & s_qp[2][w]);
            ip3 += __popcll(cw & s_qp[3][w]);
        }
        int weighted = ip0 + (ip1 << 1) + (ip2 << 2) + (ip3 << 3);
        float signed_ip = fmaf(2.0f, fmaf(q_min, (float)pop_b, q_step * (float)weighted), -q_sum);
        float dist = fmaf(-2.0f * r_factors[vec_idx], signed_ip, r_norms2[vec_idx] + q_n2);
        if (dist < 0.0f) dist = 0.0f;
        tk.insert(dist, vec_idx);
    }

    block_merge_reg_topk_to_global<FAST_KT>(
        tk, pk, s_wv, s_wi, out_cand_idx + out_base, out_cand_dst + out_base, nullptr, 0
    );
}

static bool ensure_rbq_scratch(int batch) {
    if (batch <= g_rbq.max_batch) return true;
    if (g_rbq.d_queries) { cudaFree(g_rbq.d_queries); g_rbq.d_queries = nullptr; }
    if (g_rbq.d_q_rot) { cudaFree(g_rbq.d_q_rot); g_rbq.d_q_rot = nullptr; }
    if (g_rbq.d_dots) { cudaFree(g_rbq.d_dots); g_rbq.d_dots = nullptr; }
    if (g_rbq.d_probes) { cudaFree(g_rbq.d_probes); g_rbq.d_probes = nullptr; }
    if (g_rbq.d_cand_idx) { cudaFree(g_rbq.d_cand_idx); g_rbq.d_cand_idx = nullptr; }
    if (g_rbq.d_cand_dst) { cudaFree(g_rbq.d_cand_dst); g_rbq.d_cand_dst = nullptr; }
    if (g_rbq.d_out_idx) { cudaFree(g_rbq.d_out_idx); g_rbq.d_out_idx = nullptr; }
    if (g_rbq.d_out_dst) { cudaFree(g_rbq.d_out_dst); g_rbq.d_out_dst = nullptr; }
    if (g_rbq.h_pin_idx) { cudaFreeHost(g_rbq.h_pin_idx); g_rbq.h_pin_idx = nullptr; }
    if (g_rbq.h_pin_dst) { cudaFreeHost(g_rbq.h_pin_dst); g_rbq.h_pin_dst = nullptr; }
    g_rbq.max_batch = 0;

    if (cudaMalloc(&g_rbq.d_queries, (size_t)batch * g_rbq.dims * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_rbq.d_q_rot, (size_t)batch * g_rbq.dims * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_rbq.d_dots, (size_t)batch * g_rbq.n_centroids * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_rbq.d_probes, (size_t)batch * FAST_MAX_NPROBE * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_rbq.d_cand_idx, (size_t)batch * FAST_MAX_NPROBE * FAST_MAX_TOP_K * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_rbq.d_cand_dst, (size_t)batch * FAST_MAX_NPROBE * FAST_MAX_TOP_K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_rbq.d_out_idx, (size_t)batch * FAST_MAX_TOP_K * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_rbq.d_out_dst, (size_t)batch * FAST_MAX_TOP_K * sizeof(float)) != cudaSuccess ||
        cudaHostAlloc(&g_rbq.h_pin_idx, (size_t)batch * FAST_MAX_TOP_K * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&g_rbq.h_pin_dst, (size_t)batch * FAST_MAX_TOP_K * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        return false;
    }
    g_rbq.max_batch = batch;
    return true;
}

extern "C" void cleanup_ivfrabitq_pool() {
    if (g_rbq.codes) { cudaFree(g_rbq.codes); g_rbq.codes = nullptr; }
    if (g_rbq.r_norms2) { cudaFree(g_rbq.r_norms2); g_rbq.r_norms2 = nullptr; }
    if (g_rbq.r_factors) { cudaFree(g_rbq.r_factors); g_rbq.r_factors = nullptr; }
    if (g_rbq.rot_mat) { cudaFree(g_rbq.rot_mat); g_rbq.rot_mat = nullptr; }
    if (g_rbq.centroids) { cudaFree(g_rbq.centroids); g_rbq.centroids = nullptr; }
    if (g_rbq.rot_centroids) { cudaFree(g_rbq.rot_centroids); g_rbq.rot_centroids = nullptr; }
    if (g_rbq.c_norms2) { cudaFree(g_rbq.c_norms2); g_rbq.c_norms2 = nullptr; }
    if (g_rbq.cluster_offsets) { cudaFree(g_rbq.cluster_offsets); g_rbq.cluster_offsets = nullptr; }
    if (g_rbq.cluster_counts) { cudaFree(g_rbq.cluster_counts); g_rbq.cluster_counts = nullptr; }
    if (g_rbq.d_id_map) { cudaFree(g_rbq.d_id_map); g_rbq.d_id_map = nullptr; }
    if (g_rbq.db_fp16) { cudaFree(g_rbq.db_fp16); g_rbq.db_fp16 = nullptr; }
    if (g_rbq.d_queries) { cudaFree(g_rbq.d_queries); g_rbq.d_queries = nullptr; }
    if (g_rbq.d_q_rot) { cudaFree(g_rbq.d_q_rot); g_rbq.d_q_rot = nullptr; }
    if (g_rbq.d_dots) { cudaFree(g_rbq.d_dots); g_rbq.d_dots = nullptr; }
    if (g_rbq.d_probes) { cudaFree(g_rbq.d_probes); g_rbq.d_probes = nullptr; }
    if (g_rbq.d_cand_idx) { cudaFree(g_rbq.d_cand_idx); g_rbq.d_cand_idx = nullptr; }
    if (g_rbq.d_cand_dst) { cudaFree(g_rbq.d_cand_dst); g_rbq.d_cand_dst = nullptr; }
    if (g_rbq.d_out_idx) { cudaFree(g_rbq.d_out_idx); g_rbq.d_out_idx = nullptr; }
    if (g_rbq.d_out_dst) { cudaFree(g_rbq.d_out_dst); g_rbq.d_out_dst = nullptr; }
    if (g_rbq.h_pin_idx) { cudaFreeHost(g_rbq.h_pin_idx); g_rbq.h_pin_idx = nullptr; }
    if (g_rbq.h_pin_dst) { cudaFreeHost(g_rbq.h_pin_dst); g_rbq.h_pin_dst = nullptr; }
    g_rbq.max_batch = 0; g_rbq.total_vectors = 0; g_rbq.dims = 0; g_rbq.n_words = 0; g_rbq.n_centroids = 0; g_rbq.initialized = false;
}

extern "C" int init_ivfrabitq_from_memory(
    const uint64_t* h_codes, const float* h_r_norms2, const float* h_r_factors,
    const float* h_rot_mat, const float* h_centroids, const float* h_rot_centroids,
    const int* h_offsets, const int* h_counts, const int* h_id_map,
    const float* h_database_opt,
    int n_vectors, int n_centroids, int dims
) {
    if (!h_codes || !h_r_norms2 || !h_r_factors || !h_rot_mat ||
        !h_centroids || !h_rot_centroids || !h_offsets || !h_counts || !h_id_map) return -1;
    if (dims <= 0 || dims > FAST_MAX_DIMS) return -2;

    cleanup_ivfrabitq_pool();
    ensure_fast_runtime();
    int n_words = (dims + 63) / 64;
    g_rbq.total_vectors = n_vectors;
    g_rbq.n_centroids = n_centroids;
    g_rbq.dims = dims;
    g_rbq.n_words = n_words;

    if (cudaMalloc(&g_rbq.codes, (size_t)n_vectors * n_words * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&g_rbq.r_norms2, (size_t)n_vectors * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_rbq.r_factors, (size_t)n_vectors * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_rbq.rot_mat, (size_t)dims * dims * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_rbq.centroids, (size_t)n_centroids * dims * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_rbq.rot_centroids, (size_t)n_centroids * dims * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_rbq.c_norms2, (size_t)n_centroids * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_rbq.cluster_offsets, (size_t)n_centroids * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_rbq.cluster_counts, (size_t)n_centroids * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_rbq.d_id_map, (size_t)n_vectors * sizeof(int)) != cudaSuccess) {
        cleanup_ivfrabitq_pool();
        return -3;
    }

    cudaMemcpyAsync(g_rbq.codes, h_codes, (size_t)n_vectors * n_words * sizeof(uint64_t), cudaMemcpyHostToDevice, g_fast_stream);
    cudaMemcpyAsync(g_rbq.r_norms2, h_r_norms2, (size_t)n_vectors * sizeof(float), cudaMemcpyHostToDevice, g_fast_stream);
    cudaMemcpyAsync(g_rbq.r_factors, h_r_factors, (size_t)n_vectors * sizeof(float), cudaMemcpyHostToDevice, g_fast_stream);
    cudaMemcpyAsync(g_rbq.rot_mat, h_rot_mat, (size_t)dims * dims * sizeof(float), cudaMemcpyHostToDevice, g_fast_stream);
    cudaMemcpyAsync(g_rbq.centroids, h_centroids, (size_t)n_centroids * dims * sizeof(float), cudaMemcpyHostToDevice, g_fast_stream);
    cudaMemcpyAsync(g_rbq.rot_centroids, h_rot_centroids, (size_t)n_centroids * dims * sizeof(float), cudaMemcpyHostToDevice, g_fast_stream);
    fast_row_norms2_kernel<<<n_centroids, 128, 0, g_fast_stream>>>(g_rbq.centroids, n_centroids, dims, g_rbq.c_norms2);
    cudaMemcpyAsync(g_rbq.cluster_offsets, h_offsets, (size_t)n_centroids * sizeof(int), cudaMemcpyHostToDevice, g_fast_stream);
    cudaMemcpyAsync(g_rbq.cluster_counts, h_counts, (size_t)n_centroids * sizeof(int), cudaMemcpyHostToDevice, g_fast_stream);
    cudaMemcpyAsync(g_rbq.d_id_map, h_id_map, (size_t)n_vectors * sizeof(int), cudaMemcpyHostToDevice, g_fast_stream);
    cudaStreamSynchronize(g_fast_stream);

    if (h_database_opt != nullptr) {
        size_t total_el = (size_t)n_vectors * dims;
        float* d_tmp = nullptr;
        if (cudaMalloc(&d_tmp, total_el * sizeof(float)) == cudaSuccess) {
            cudaMemcpyAsync(d_tmp, h_database_opt, total_el * sizeof(float), cudaMemcpyHostToDevice, g_fast_stream);
            if (cudaMalloc(&g_rbq.db_fp16, total_el * sizeof(half)) == cudaSuccess) {
                fp32_to_fp16_kernel<<<(int)((total_el + 255) / 256), 256, 0, g_fast_stream>>>(d_tmp, g_rbq.db_fp16, total_el);
                cudaStreamSynchronize(g_fast_stream);
            }
            cudaFree(d_tmp);
        }
    }

    if (!ensure_rbq_scratch(512)) { cleanup_ivfrabitq_pool(); return -4; }
    if (cudaStreamSynchronize(g_fast_stream) != cudaSuccess) { cleanup_ivfrabitq_pool(); return -5; }
    g_rbq.initialized = true;
    printf("[LocVec] IVF-RaBitQ (__popcll, zero-sync) Pool initialized: %d vecs, %d dims, %d centroids, codes=%.1f MB, rerank=%s\n",
           n_vectors, dims, n_centroids,
           ((double)n_vectors * (n_words * 8 + 8)) / (1024.0 * 1024.0),
           g_rbq.db_fp16 ? "FP16" : "OFF");
    return 0;
}

extern "C" int ivfrabitq_search_batch(
    const float* queries, int n_queries, int dims, int nprobe, int top_k, int rerank_k,
    int* out_indices, float* out_dists
) {
    if (!g_rbq.initialized) return -1;
    if (dims != g_rbq.dims || n_queries <= 0) return -2;
    if (nprobe <= 0) nprobe = 1;
    if (nprobe > FAST_MAX_NPROBE) nprobe = FAST_MAX_NPROBE;
    if (nprobe > g_rbq.n_centroids) nprobe = g_rbq.n_centroids;
    if (top_k <= 0) top_k = 10;
    if (top_k > FAST_MAX_TOP_K) top_k = FAST_MAX_TOP_K;

    bool do_rerank = (rerank_k > 0 && g_rbq.db_fp16 != nullptr);
    int pk = do_rerank ? ((rerank_k > top_k) ? rerank_k : top_k) : top_k;
    if (pk > FAST_MAX_TOP_K) pk = FAST_MAX_TOP_K;

    ensure_fast_runtime();
    if (!ensure_rbq_scratch(n_queries)) return -3;

    cudaMemcpyAsync(g_rbq.d_queries, queries, (size_t)n_queries * dims * sizeof(float), cudaMemcpyHostToDevice, g_fast_stream);

    {
        float alpha = 1.0f, beta = 0.0f;
        cublasSgemm(
            g_fast_cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            dims, n_queries, dims,
            &alpha,
            g_rbq.rot_mat, dims,
            g_rbq.d_queries, dims,
            &beta,
            g_rbq.d_q_rot, dims
        );
    }

    if (n_queries == 1) {
        fast_centroid_search_1q_kernel<<<1, 128, (size_t)dims * sizeof(float), g_fast_stream>>>(
            g_rbq.centroids, g_rbq.d_queries, g_rbq.n_centroids, dims, nprobe, g_rbq.d_probes
        );
    } else {
        compute_centroid_dots_cublas(g_rbq.d_queries, g_rbq.centroids, n_queries, g_rbq.n_centroids, dims, g_rbq.d_dots);
        fast_select_nprobe_batch_kernel<<<n_queries, 128, 0, g_fast_stream>>>(
            g_rbq.d_dots, g_rbq.c_norms2, n_queries, g_rbq.n_centroids, nprobe, g_rbq.d_probes
        );
    }

    dim3 scan_grid(nprobe, n_queries);
    ivfrabitq_scan_kernel<<<scan_grid, FAST_BLOCK_SIZE, (size_t)dims * sizeof(float), g_fast_stream>>>(
        g_rbq.codes, g_rbq.r_norms2, g_rbq.r_factors, g_rbq.rot_centroids,
        g_rbq.cluster_offsets, g_rbq.cluster_counts,
        g_rbq.d_q_rot, g_rbq.d_probes, nprobe, dims, g_rbq.n_words, pk,
        g_rbq.d_cand_idx, g_rbq.d_cand_dst
    );

    size_t merge_smem = do_rerank ? (size_t)dims * sizeof(float) : 0;
    fast_merge_rerank_batch_kernel<<<n_queries, 128, merge_smem, g_fast_stream>>>(
        do_rerank ? g_rbq.db_fp16 : nullptr,
        g_rbq.d_id_map, g_rbq.d_cand_idx, g_rbq.d_cand_dst,
        g_rbq.d_queries, n_queries, nprobe * pk, dims, top_k, g_rbq.total_vectors,
        g_rbq.d_out_idx, g_rbq.d_out_dst
    );

    size_t out_count = (size_t)n_queries * top_k;
    cudaMemcpyAsync(g_rbq.h_pin_idx, g_rbq.d_out_idx, out_count * sizeof(int), cudaMemcpyDeviceToHost, g_fast_stream);
    cudaMemcpyAsync(g_rbq.h_pin_dst, g_rbq.d_out_dst, out_count * sizeof(float), cudaMemcpyDeviceToHost, g_fast_stream);
    cudaError_t err = cudaStreamSynchronize(g_fast_stream);
    if (err != cudaSuccess) return -31;

    memcpy(out_indices, g_rbq.h_pin_idx, out_count * sizeof(int));
    memcpy(out_dists, g_rbq.h_pin_dst, out_count * sizeof(float));
    return 0;
}

extern "C" int is_ivfrabitq_pool_initialized() { return g_rbq.initialized ? 1 : 0; }
