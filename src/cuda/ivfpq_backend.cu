// ============================================================================
// LocVec Optimized IVF-PQ8 Backend (Zero-Spill, Zero-Inner-Sync Ampere sm_86)
//   - Cluster-local SoA PQ code layout [M, count] in VRAM (100% coalesced!)
//   - Single-pass full FP16 LUT in dynamic smem (50KB on sm_86, 2 blocks/SM!)
//   - float4 codebook loads + 1-time residual computation per probe
//   - Compile-time unrolled RegTopK<4> -> 0B stack frame, 0B spill, NO inner sync!
//   - Persistent CUDA stream, pinned host staging buffers, cuBLAS batched centroids
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

#define MAX_DIMS 1024
#define MAX_NPROBE 64
#define MAX_TOP_K 64
#define PQ_BLOCK_SIZE 256
#define PQ_KT 4

__constant__ float c_query[384];

static cudaStream_t g_pq_stream = nullptr;
static cublasHandle_t g_pq_cublas = nullptr;

static void ensure_pq_runtime() {
    if (!g_pq_stream) cudaStreamCreate(&g_pq_stream);
    if (!g_pq_cublas) {
        cublasCreate(&g_pq_cublas);
        cublasSetStream(g_pq_cublas, g_pq_stream);
        cublasSetMathMode(g_pq_cublas, CUBLAS_TF32_TENSOR_OP_MATH);
    }
}

extern "C" void cleanup_ivfpq_pool();

extern "C" float* copy_query_to_device(const float* query, int dims) {
    float* d_query = nullptr;
    cudaMalloc(&d_query, (size_t)dims * sizeof(float));
    cudaMemcpy(d_query, query, (size_t)dims * sizeof(float), cudaMemcpyHostToDevice);
    return d_query;
}

extern "C" void free_query_device(float* d_query) {
    if (d_query) cudaFree(d_query);
}

struct IVFPQPool {
    unsigned char* pq_codes_soa = nullptr;
    int* cluster_soa_offsets = nullptr;
    float* codebooks = nullptr;
    float* centroids = nullptr;
    float* c_norms2 = nullptr;
    int* cluster_offsets = nullptr;
    int* cluster_counts = nullptr;
    int* id_map = nullptr;
    int* d_id_map = nullptr;
    half* db_fp16 = nullptr;

    int max_batch = 0;
    float* d_queries = nullptr;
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
    int M = 0;
    int sub_dim = 4;
    int ks = 256;
    int n_centroids = 0;
    bool initialized = false;
};

static IVFPQPool g_pool;

// Zero-spill register Top-K
template <int KT>
struct PQRegTopK {
    float val[KT];
    int idx[KT];
    __device__ __forceinline__ void init() {
        #pragma unroll
        for (int i = 0; i < KT; ++i) { val[i] = FLT_MAX; idx[i] = -1; }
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
        for (int i = 0; i < KT - 1; ++i) { val[i] = val[i + 1]; idx[i] = idx[i + 1]; }
        val[KT - 1] = FLT_MAX; idx[KT - 1] = -1;
    }
};

__device__ __forceinline__ void pq_warp_argmin_tid(float& val, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFF, val, off);
        int oi = __shfl_xor_sync(0xFFFFFFFF, idx, off);
        if (ov < val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
}

template <int KT>
__device__ __forceinline__ void pq_block_merge_to_global(
    PQRegTopK<KT>& tk, int k, float* s_wv, int* s_wi,
    int* __restrict__ out_idx, float* __restrict__ out_dst,
    const int* __restrict__ id_map, int total_vectors
) {
    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5, nw = blockDim.x >> 5;
    for (int step = 0; step < k; ++step) {
        float mv = tk.val[0]; int mi = tid;
        pq_warp_argmin_tid(mv, mi);
        if (lane == 0) { s_wv[wid] = mv; s_wi[wid] = mi; }
        __syncthreads();
        float bv = (lane < nw) ? s_wv[lane] : FLT_MAX;
        int bi = (lane < nw) ? s_wi[lane] : -1;
        pq_warp_argmin_tid(bv, bi);
        if (tid == 0) { s_wv[0] = bv; s_wi[0] = bi; }
        __syncthreads();
        float wv = s_wv[0]; int wt = s_wi[0];
        if (tid == wt) {
            int raw_id = tk.idx[0];
            if (wv < FLT_MAX && raw_id >= 0) {
                if (out_idx) out_idx[step] = (id_map && raw_id < total_vectors) ? id_map[raw_id] : raw_id;
                if (out_dst) out_dst[step] = wv;
            } else {
                if (out_idx) out_idx[step] = -1;
                if (out_dst) out_dst[step] = FLT_MAX;
            }
            tk.pop_front();
        }
        __syncthreads();
        if (wv >= FLT_MAX) {
            if (tid == 0) {
                for (int r = step + 1; r < k; ++r) {
                    if (out_idx) out_idx[r] = -1;
                    if (out_dst) out_dst[r] = FLT_MAX;
                }
            }
            break;
        }
    }
}

__global__ void pq_fp32_to_fp16_kernel(const float* __restrict__ in, half* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(in[i]);
}

__global__ void pq_row_norms2_kernel(const float* __restrict__ mat, int rows, int dims, float* __restrict__ out) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = mat + (size_t)r * dims;
    float acc = 0.0f;
    for (int d = threadIdx.x; d < dims; d += blockDim.x) acc = fmaf(row[d], row[d], acc);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
    __shared__ float s[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) s[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFF, v, off);
        if (lane == 0) out[r] = v;
    }
}

__global__ void pq_centroid_search_1q_kernel(
    const float* __restrict__ centroids, const float* __restrict__ query,
    int n_centroids, int dims, int nprobe, int* __restrict__ out_clusters
) {
    __shared__ float s_wv[32];
    __shared__ int s_wi[32];
    extern __shared__ float s_query[];
    int tid = threadIdx.x;
    for (int d = tid; d < dims; d += blockDim.x) s_query[d] = query[d];
    __syncthreads();

    PQRegTopK<PQ_KT> tk; tk.init();
    int vec4 = dims >> 2;
    for (int c = tid; c < n_centroids; c += blockDim.x) {
        const float4* cp = reinterpret_cast<const float4*>(centroids + (size_t)c * dims);
        const float4* qp = reinterpret_cast<const float4*>(s_query);
        float acc = 0.0f;
        for (int v = 0; v < vec4; ++v) {
            float4 cv = cp[v], qv = qp[v];
            float d0 = cv.x - qv.x, d1 = cv.y - qv.y, d2 = cv.z - qv.z, d3 = cv.w - qv.w;
            acc = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, acc))));
        }
        for (int d = vec4 << 2; d < dims; ++d) {
            float df = centroids[(size_t)c * dims + d] - s_query[d];
            acc = fmaf(df, df, acc);
        }
        tk.insert(acc, c);
    }
    pq_block_merge_to_global<PQ_KT>(tk, nprobe, s_wv, s_wi, out_clusters, nullptr, nullptr, 0);
}

__global__ void pq_select_nprobe_batch_kernel(
    const float* __restrict__ dots, const float* __restrict__ c_norms2,
    int Q, int n_centroids, int nprobe, int* __restrict__ out_clusters
) {
    int q = blockIdx.x;
    if (q >= Q) return;
    __shared__ float s_wv[32];
    __shared__ int s_wi[32];
    const float* row = dots + (size_t)q * n_centroids;
    PQRegTopK<PQ_KT> tk; tk.init();
    for (int c = threadIdx.x; c < n_centroids; c += blockDim.x) {
        tk.insert(fmaf(-2.0f, row[c], c_norms2[c]), c);
    }
    pq_block_merge_to_global<PQ_KT>(tk, nprobe, s_wv, s_wi, out_clusters + q * nprobe, nullptr, nullptr, 0);
}

// Single-pass SoA IVF-PQ8 scan kernel: zero inner sync, zero stack frame, 2 blocks/SM on sm_86!
__global__ void ivfpq_soa_scan_kernel(
    const float* __restrict__ centroids,
    const unsigned char* __restrict__ codes_soa,
    const int* __restrict__ cluster_soa_offsets,
    const int* __restrict__ cluster_offsets,
    const int* __restrict__ cluster_counts,
    const float* __restrict__ codebooks,
    const float* __restrict__ queries,
    const int* __restrict__ probes,
    int nprobe, int dims, int M, int ks, int sub_dim, int pk,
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

    extern __shared__ char dyn_smem[];
    float* s_residual = reinterpret_cast<float*>(dyn_smem);
    half* s_lut = reinterpret_cast<half*>(s_residual + dims);

    const float* q_ptr = queries + (size_t)q * dims;
    const float* c_ptr = centroids + (size_t)cluster_id * dims;
    for (int d = tid; d < dims; d += blockDim.x) s_residual[d] = q_ptr[d] - c_ptr[d];
    __syncthreads();

    int total_lut = M * ks;
    if (sub_dim == 4) {
        const float4* cb4 = reinterpret_cast<const float4*>(codebooks);
        const float4* res4 = reinterpret_cast<const float4*>(s_residual);
        for (int idx = tid; idx < total_lut; idx += blockDim.x) {
            int m = idx / ks;
            float4 r = res4[m];
            float4 c = cb4[idx];
            float d0 = r.x - c.x, d1 = r.y - c.y, d2 = r.z - c.z, d3 = r.w - c.w;
            s_lut[idx] = __float2half_rn(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3))));
        }
    } else {
        for (int idx = tid; idx < total_lut; idx += blockDim.x) {
            int m = idx / ks;
            const float* cb = codebooks + (size_t)idx * sub_dim;
            const float* r = s_residual + m * sub_dim;
            float dist = 0.0f;
            for (int d = 0; d < sub_dim; ++d) { float df = r[d] - cb[d]; dist = fmaf(df, df, dist); }
            s_lut[idx] = __float2half_rn(dist);
        }
    }
    __syncthreads();

    const unsigned char* c_soa = codes_soa + (size_t)cluster_soa_offsets[cluster_id];
    PQRegTopK<PQ_KT> tk; tk.init();

    // ZERO inner sync, ZERO atomics, 100% coalesced SoA reads!
    for (int local_v = tid; local_v < count; local_v += blockDim.x) {
        float acc = 0.0f;
        const unsigned char* col = c_soa + local_v;
        const half* lut_row = s_lut;
        for (int m = 0; m < M; ++m) {
            acc += __half2float(lut_row[*col]);
            col += count;
            lut_row += ks;
        }
        tk.insert(acc, start + local_v);
    }

    pq_block_merge_to_global<PQ_KT>(
        tk, pk, s_wv, s_wi, out_cand_idx + out_base, out_cand_dst + out_base, nullptr, 0
    );
}

__global__ void ivfpq_merge_rerank_batch_kernel(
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
    int lane = tid & 31, wid = tid >> 5, num_warps = blockDim.x >> 5;
    const int* q_idx = cand_indices + (size_t)q * total_cands;
    const float* q_dst = cand_dists + (size_t)q * total_cands;
    PQRegTopK<PQ_KT> tk; tk.init();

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
                    float d0 = fv.x - s_query[v * 2], d1 = fv.y - s_query[v * 2 + 1];
                    acc = fmaf(d0, d0, fmaf(d1, d1, acc));
                }
                if ((dims & 1) && lane == 0) {
                    float df = __half2float(db_fp16[(size_t)ivf_idx * dims + dims - 1]) - s_query[dims - 1];
                    acc = fmaf(df, df, acc);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
                float dist = __shfl_sync(0xFFFFFFFF, acc, 0);
                if (lane == (iter & 31)) tk.insert(dist, ivf_idx);
            }
        }
    } else {
        for (int i = tid; i < total_cands; i += blockDim.x) {
            int ivf_idx = q_idx[i];
            if (ivf_idx >= 0 && ivf_idx < total_vectors) tk.insert(q_dst[i], ivf_idx);
        }
    }

    pq_block_merge_to_global<PQ_KT>(
        tk, top_k, s_wv, s_wi,
        out_indices + (size_t)q * top_k,
        out_dists + (size_t)q * top_k,
        d_id_map, total_vectors
    );
}

static bool ensure_pq_scratch(int batch) {
    if (batch <= g_pool.max_batch) return true;
    if (g_pool.d_queries) cudaFree(g_pool.d_queries);
    if (g_pool.d_dots) cudaFree(g_pool.d_dots);
    if (g_pool.d_probes) cudaFree(g_pool.d_probes);
    if (g_pool.d_cand_idx) cudaFree(g_pool.d_cand_idx);
    if (g_pool.d_cand_dst) cudaFree(g_pool.d_cand_dst);
    if (g_pool.d_out_idx) cudaFree(g_pool.d_out_idx);
    if (g_pool.d_out_dst) cudaFree(g_pool.d_out_dst);
    if (g_pool.h_pin_idx) cudaFreeHost(g_pool.h_pin_idx);
    if (g_pool.h_pin_dst) cudaFreeHost(g_pool.h_pin_dst);

    if (cudaMalloc(&g_pool.d_queries, (size_t)batch * g_pool.dims * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pool.d_dots, (size_t)batch * g_pool.n_centroids * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pool.d_probes, (size_t)batch * MAX_NPROBE * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pool.d_cand_idx, (size_t)batch * MAX_NPROBE * MAX_TOP_K * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pool.d_cand_dst, (size_t)batch * MAX_NPROBE * MAX_TOP_K * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pool.d_out_idx, (size_t)batch * MAX_TOP_K * sizeof(int)) != cudaSuccess) return false;
    if (cudaMalloc(&g_pool.d_out_dst, (size_t)batch * MAX_TOP_K * sizeof(float)) != cudaSuccess) return false;
    if (cudaHostAlloc(&g_pool.h_pin_idx, (size_t)batch * MAX_TOP_K * sizeof(int), cudaHostAllocDefault) != cudaSuccess) return false;
    if (cudaHostAlloc(&g_pool.h_pin_dst, (size_t)batch * MAX_TOP_K * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return false;
    g_pool.max_batch = batch;
    return true;
}

extern "C" int init_ivfpq_from_memory(
    const unsigned char* h_codes_aos, const float* h_codebooks,
    const float* h_centroids, const int* h_offsets, const int* h_counts,
    const int* h_id_map, const float* h_database_opt,
    int n_vectors, int n_centroids, int dims, int sub_dim, int ks
) {
    if (!h_codes_aos || !h_codebooks || !h_centroids || !h_offsets || !h_counts || !h_id_map) return -1;
    if (dims <= 0 || dims > MAX_DIMS || sub_dim <= 0 || (dims % sub_dim) != 0) return -2;

    cleanup_ivfpq_pool();
    ensure_pq_runtime();

    int M = dims / sub_dim;
    g_pool.total_vectors = n_vectors;
    g_pool.n_centroids = n_centroids;
    g_pool.dims = dims;
    g_pool.M = M;
    g_pool.sub_dim = sub_dim;
    g_pool.ks = ks;

    size_t codes_bytes = (size_t)n_vectors * M;
    unsigned char* h_soa = (unsigned char*)malloc(codes_bytes);
    int* h_soa_off = (int*)malloc((size_t)n_centroids * sizeof(int));
    size_t byte_cursor = 0;
    for (int c = 0; c < n_centroids; ++c) {
        h_soa_off[c] = (int)byte_cursor;
        int start = h_offsets[c], cnt = h_counts[c];
        for (int v = 0; v < cnt; ++v) {
            const unsigned char* src = h_codes_aos + (size_t)(start + v) * M;
            for (int m = 0; m < M; ++m) h_soa[byte_cursor + (size_t)m * cnt + v] = src[m];
        }
        byte_cursor += (size_t)cnt * M;
    }

    if (cudaMalloc(&g_pool.pq_codes_soa, codes_bytes) != cudaSuccess ||
        cudaMalloc(&g_pool.cluster_soa_offsets, (size_t)n_centroids * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_pool.codebooks, (size_t)M * ks * sub_dim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_pool.centroids, (size_t)n_centroids * dims * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_pool.c_norms2, (size_t)n_centroids * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_pool.cluster_offsets, (size_t)n_centroids * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_pool.cluster_counts, (size_t)n_centroids * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&g_pool.d_id_map, (size_t)n_vectors * sizeof(int)) != cudaSuccess) {
        free(h_soa); free(h_soa_off); cleanup_ivfpq_pool(); return -3;
    }

    cudaMemcpyAsync(g_pool.pq_codes_soa, h_soa, codes_bytes, cudaMemcpyHostToDevice, g_pq_stream);
    cudaStreamSynchronize(g_pq_stream);
    free(h_soa);
    cudaMemcpyAsync(g_pool.cluster_soa_offsets, h_soa_off, (size_t)n_centroids * sizeof(int), cudaMemcpyHostToDevice, g_pq_stream);
    cudaStreamSynchronize(g_pq_stream);
    free(h_soa_off);
    cudaMemcpyAsync(g_pool.codebooks, h_codebooks, (size_t)M * ks * sub_dim * sizeof(float), cudaMemcpyHostToDevice, g_pq_stream);
    cudaMemcpyAsync(g_pool.centroids, h_centroids, (size_t)n_centroids * dims * sizeof(float), cudaMemcpyHostToDevice, g_pq_stream);
    pq_row_norms2_kernel<<<n_centroids, 128, 0, g_pq_stream>>>(g_pool.centroids, n_centroids, dims, g_pool.c_norms2);
    cudaMemcpyAsync(g_pool.cluster_offsets, h_offsets, (size_t)n_centroids * sizeof(int), cudaMemcpyHostToDevice, g_pq_stream);
    cudaMemcpyAsync(g_pool.cluster_counts, h_counts, (size_t)n_centroids * sizeof(int), cudaMemcpyHostToDevice, g_pq_stream);
    g_pool.id_map = (int*)malloc((size_t)n_vectors * sizeof(int));
    memcpy(g_pool.id_map, h_id_map, (size_t)n_vectors * sizeof(int));
    cudaMemcpyAsync(g_pool.d_id_map, h_id_map, (size_t)n_vectors * sizeof(int), cudaMemcpyHostToDevice, g_pq_stream);
    cudaStreamSynchronize(g_pq_stream);

    if (h_database_opt != nullptr) {
        size_t total_el = (size_t)n_vectors * dims;
        float* d_tmp = nullptr;
        if (cudaMalloc(&d_tmp, total_el * sizeof(float)) == cudaSuccess) {
            cudaMemcpyAsync(d_tmp, h_database_opt, total_el * sizeof(float), cudaMemcpyHostToDevice, g_pq_stream);
            if (cudaMalloc(&g_pool.db_fp16, total_el * sizeof(half)) == cudaSuccess) {
                pq_fp32_to_fp16_kernel<<<(int)((total_el + 255) / 256), 256, 0, g_pq_stream>>>(d_tmp, g_pool.db_fp16, total_el);
                cudaStreamSynchronize(g_pq_stream);
            }
            cudaFree(d_tmp);
        }
    }

    size_t dyn_smem = (size_t)dims * sizeof(float) + (size_t)M * ks * sizeof(half);
    if (dyn_smem > 48 * 1024) {
        cudaFuncSetAttribute(ivfpq_soa_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_smem);
    }

    if (!ensure_pq_scratch(512)) { cleanup_ivfpq_pool(); return -4; }
    if (cudaStreamSynchronize(g_pq_stream) != cudaSuccess) { cleanup_ivfpq_pool(); return -5; }
    g_pool.initialized = true;
    printf("[LocVec] IVF-PQ8 (SoA, zero-sync) Pool initialized: %d vecs, %d dims, M=%d, ks=%d, centroids=%d, rerank=%s\n",
           n_vectors, dims, M, ks, n_centroids, g_pool.db_fp16 ? "FP16" : "OFF");
    return 0;
}

extern "C" int init_ivfpq_pool(int dims, const char* db_prefix) {
    char fn[512];
    int M = dims / 4, sub_dim = 4, ks = 256;
    sprintf(fn, "%s_pq_codes.bin", db_prefix);
    FILE* fp = fopen(fn, "rb"); if (!fp) return -1;
    fseek(fp, 0, SEEK_END); int n_vectors = (int)(ftell(fp) / M); rewind(fp);
    unsigned char* h_codes = (unsigned char*)malloc((size_t)n_vectors * M);
    fread(h_codes, 1, (size_t)n_vectors * M, fp); fclose(fp);

    sprintf(fn, "%s_pq_codebooks.bin", db_prefix);
    FILE* fcb = fopen(fn, "rb"); if (!fcb) { free(h_codes); return -2; }
    size_t cb_el = (size_t)M * ks * sub_dim;
    float* h_cb = (float*)malloc(cb_el * sizeof(float));
    fread(h_cb, sizeof(float), cb_el, fcb); fclose(fcb);

    sprintf(fn, "%s_ivf_centroids.bin", db_prefix);
    FILE* fc = fopen(fn, "rb"); if (!fc) { free(h_codes); free(h_cb); return -3; }
    fseek(fc, 0, SEEK_END); int n_centroids = (int)(ftell(fc) / (dims * sizeof(float))); rewind(fc);
    float* h_cent = (float*)malloc((size_t)n_centroids * dims * sizeof(float));
    fread(h_cent, sizeof(float), (size_t)n_centroids * dims, fc); fclose(fc);

    struct ClusterOffset { int start_offset; int count; };
    ClusterOffset* ho = (ClusterOffset*)malloc((size_t)n_centroids * sizeof(ClusterOffset));
    sprintf(fn, "%s_ivf_offsets.bin", db_prefix);
    FILE* fo = fopen(fn, "rb"); if (!fo) { free(h_codes); free(h_cb); free(h_cent); free(ho); return -4; }
    fread(ho, sizeof(ClusterOffset), n_centroids, fo); fclose(fo);
    int* h_off = (int*)malloc((size_t)n_centroids * sizeof(int));
    int* h_cnt = (int*)malloc((size_t)n_centroids * sizeof(int));
    for (int i = 0; i < n_centroids; ++i) { h_off[i] = ho[i].start_offset; h_cnt[i] = ho[i].count; }
    free(ho);

    sprintf(fn, "%s_ivf_id_map.bin", db_prefix);
    FILE* fid = fopen(fn, "rb"); if (!fid) { free(h_codes); free(h_cb); free(h_cent); free(h_off); free(h_cnt); return -5; }
    int* h_id_map = (int*)malloc((size_t)n_vectors * sizeof(int));
    fread(h_id_map, sizeof(int), n_vectors, fid); fclose(fid);

    float* h_db = nullptr;
    sprintf(fn, "%s_ivf_database.bin", db_prefix);
    FILE* fdb = fopen(fn, "rb");
    if (fdb) {
        h_db = (float*)malloc((size_t)n_vectors * dims * sizeof(float));
        fread(h_db, sizeof(float), (size_t)n_vectors * dims, fdb); fclose(fdb);
    }

    int rc = init_ivfpq_from_memory(h_codes, h_cb, h_cent, h_off, h_cnt, h_id_map, h_db,
                                    n_vectors, n_centroids, dims, sub_dim, ks);
    free(h_codes); free(h_cb); free(h_cent); free(h_off); free(h_cnt); free(h_id_map);
    if (h_db) free(h_db);
    return rc;
}

extern "C" void cleanup_ivfpq_pool() {
    if (g_pool.pq_codes_soa) { cudaFree(g_pool.pq_codes_soa); g_pool.pq_codes_soa = nullptr; }
    if (g_pool.cluster_soa_offsets) { cudaFree(g_pool.cluster_soa_offsets); g_pool.cluster_soa_offsets = nullptr; }
    if (g_pool.codebooks) { cudaFree(g_pool.codebooks); g_pool.codebooks = nullptr; }
    if (g_pool.centroids) { cudaFree(g_pool.centroids); g_pool.centroids = nullptr; }
    if (g_pool.c_norms2) { cudaFree(g_pool.c_norms2); g_pool.c_norms2 = nullptr; }
    if (g_pool.cluster_offsets) { cudaFree(g_pool.cluster_offsets); g_pool.cluster_offsets = nullptr; }
    if (g_pool.cluster_counts) { cudaFree(g_pool.cluster_counts); g_pool.cluster_counts = nullptr; }
    if (g_pool.db_fp16) { cudaFree(g_pool.db_fp16); g_pool.db_fp16 = nullptr; }
    if (g_pool.d_id_map) { cudaFree(g_pool.d_id_map); g_pool.d_id_map = nullptr; }
    if (g_pool.id_map) { free(g_pool.id_map); g_pool.id_map = nullptr; }
    if (g_pool.d_queries) { cudaFree(g_pool.d_queries); g_pool.d_queries = nullptr; }
    if (g_pool.d_dots) { cudaFree(g_pool.d_dots); g_pool.d_dots = nullptr; }
    if (g_pool.d_probes) { cudaFree(g_pool.d_probes); g_pool.d_probes = nullptr; }
    if (g_pool.d_cand_idx) { cudaFree(g_pool.d_cand_idx); g_pool.d_cand_idx = nullptr; }
    if (g_pool.d_cand_dst) { cudaFree(g_pool.d_cand_dst); g_pool.d_cand_dst = nullptr; }
    if (g_pool.d_out_idx) { cudaFree(g_pool.d_out_idx); g_pool.d_out_idx = nullptr; }
    if (g_pool.d_out_dst) { cudaFree(g_pool.d_out_dst); g_pool.d_out_dst = nullptr; }
    if (g_pool.h_pin_idx) { cudaFreeHost(g_pool.h_pin_idx); g_pool.h_pin_idx = nullptr; }
    if (g_pool.h_pin_dst) { cudaFreeHost(g_pool.h_pin_dst); g_pool.h_pin_dst = nullptr; }
    g_pool.max_batch = 0; g_pool.initialized = false; g_pool.total_vectors = 0; g_pool.dims = 0;
}

extern "C" int is_ivfpq_pool_initialized() { return g_pool.initialized ? 1 : 0; }

extern "C" int ivfpq_search_batch(
    const float* queries, int n_queries, int dims, int nprobe, int top_k,
    int* out_indices, float* out_dists
) {
    if (!g_pool.initialized) return -1;
    if (dims != g_pool.dims || n_queries <= 0) return -2;
    if (nprobe <= 0) nprobe = 1;
    if (nprobe > MAX_NPROBE) nprobe = MAX_NPROBE;
    if (nprobe > g_pool.n_centroids) nprobe = g_pool.n_centroids;
    if (top_k <= 0) top_k = 10;
    if (top_k > MAX_TOP_K) top_k = MAX_TOP_K;

    bool do_rerank = (g_pool.db_fp16 != nullptr);
    int pk = do_rerank ? ((top_k > 24) ? top_k : 24) : top_k;
    if (pk > MAX_TOP_K) pk = MAX_TOP_K;

    ensure_pq_runtime();
    if (!ensure_pq_scratch(n_queries)) return -3;

    cudaMemcpyAsync(g_pool.d_queries, queries, (size_t)n_queries * dims * sizeof(float), cudaMemcpyHostToDevice, g_pq_stream);

    if (n_queries == 1) {
        pq_centroid_search_1q_kernel<<<1, 128, (size_t)dims * sizeof(float), g_pq_stream>>>(
            g_pool.centroids, g_pool.d_queries, g_pool.n_centroids, dims, nprobe, g_pool.d_probes
        );
    } else {
        float alpha = 1.0f, beta = 0.0f;
        cublasSgemm(
            g_pq_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            g_pool.n_centroids, n_queries, dims,
            &alpha, g_pool.centroids, dims, g_pool.d_queries, dims,
            &beta, g_pool.d_dots, g_pool.n_centroids
        );
        pq_select_nprobe_batch_kernel<<<n_queries, 128, 0, g_pq_stream>>>(
            g_pool.d_dots, g_pool.c_norms2, n_queries, g_pool.n_centroids, nprobe, g_pool.d_probes
        );
    }

    size_t scan_smem = (size_t)dims * sizeof(float) + (size_t)g_pool.M * g_pool.ks * sizeof(half);
    dim3 scan_grid(nprobe, n_queries);
    ivfpq_soa_scan_kernel<<<scan_grid, PQ_BLOCK_SIZE, scan_smem, g_pq_stream>>>(
        g_pool.centroids, g_pool.pq_codes_soa, g_pool.cluster_soa_offsets,
        g_pool.cluster_offsets, g_pool.cluster_counts, g_pool.codebooks,
        g_pool.d_queries, g_pool.d_probes,
        nprobe, dims, g_pool.M, g_pool.ks, g_pool.sub_dim, pk,
        g_pool.d_cand_idx, g_pool.d_cand_dst
    );

    size_t merge_smem = do_rerank ? (size_t)dims * sizeof(float) : 0;
    ivfpq_merge_rerank_batch_kernel<<<n_queries, 128, merge_smem, g_pq_stream>>>(
        g_pool.db_fp16, g_pool.d_id_map, g_pool.d_cand_idx, g_pool.d_cand_dst,
        g_pool.d_queries, n_queries, nprobe * pk, dims, top_k, g_pool.total_vectors,
        g_pool.d_out_idx, g_pool.d_out_dst
    );

    size_t out_count = (size_t)n_queries * top_k;
    cudaMemcpyAsync(g_pool.h_pin_idx, g_pool.d_out_idx, out_count * sizeof(int), cudaMemcpyDeviceToHost, g_pq_stream);
    cudaMemcpyAsync(g_pool.h_pin_dst, g_pool.d_out_dst, out_count * sizeof(float), cudaMemcpyDeviceToHost, g_pq_stream);
    cudaError_t err = cudaStreamSynchronize(g_pq_stream);
    if (err != cudaSuccess) return -31;

    memcpy(out_indices, g_pool.h_pin_idx, out_count * sizeof(int));
    memcpy(out_dists, g_pool.h_pin_dst, out_count * sizeof(float));
    return 0;
}

extern "C" int ivfpq_search_multikernel(const float* q, int d, int np, int k, int* oi, float* od) {
    return ivfpq_search_batch(q, 1, d, np, k, oi, od);
}

extern "C" int ivfpq_search(const float* q, int d, int np, int k, int* oi, float* od) {
    return ivfpq_search_batch(q, 1, d, np, k, oi, od);
}
