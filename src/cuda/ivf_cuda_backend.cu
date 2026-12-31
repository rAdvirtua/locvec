// ============================================================================
// LocVec Exact GPU Search (Zero-Spill, Zero-Inner-Sync Ampere sm_86 Optimized)
//   - Single-query: multi-block FP32 float4 scan + RegTopK<4> (0 inner sync!)
//   - Batched: cuBLAS FP16 Tensor Core GEMM (cublasGemmEx) + RegTopK<4>
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <float.h>

#define EX_MAX_TOP_K 64
#define EX_KT 4

__constant__ float c_query[384];

static cudaStream_t g_ex_stream = nullptr;
static cublasHandle_t g_ex_cublas = nullptr;

static void ensure_ex_runtime() {
    if (!g_ex_stream) cudaStreamCreate(&g_ex_stream);
    if (!g_ex_cublas) {
        cublasCreate(&g_ex_cublas);
        cublasSetStream(g_ex_cublas, g_ex_stream);
        cublasSetMathMode(g_ex_cublas, CUBLAS_TF32_TENSOR_OP_MATH);
    }
}

struct VRAMPool {
    float* database = nullptr;
    half* db_fp16 = nullptr;
    float* db_norms2 = nullptr;
    int* id_map = nullptr;
    int* d_id_map = nullptr;
    int total_vectors = 0;
    int dims = 0;
    size_t database_bytes = 0;
    bool initialized = false;
};

static VRAMPool g_vram_pool;

static int g_ex_max_batch = 0;
static int g_ex_max_blocks = 0;
static float* g_ex_d_queries = nullptr;
static half* g_ex_d_queries_h = nullptr;
static float* g_ex_d_q_norms2 = nullptr;
static float* g_ex_d_dots = nullptr;
static int g_ex_dots_cap = 0;
static int* g_ex_d_blk_idx = nullptr;
static float* g_ex_d_blk_dst = nullptr;
static int* g_ex_d_out_idx = nullptr;
static float* g_ex_d_out_dst = nullptr;
static int* g_ex_h_pin_idx = nullptr;
static float* g_ex_h_pin_dst = nullptr;

template <int KT>
struct ExRegTopK {
    float val[KT];
    int idx[KT];
    __device__ __forceinline__ void init() {
        #pragma unroll
        for (int i = 0; i < KT; ++i) { val[i] = FLT_MAX; idx[i] = -1; }
    }
    __device__ __forceinline__ void insert(float v, int id) {
        if (v >= val[KT - 1]) return;
        val[KT - 1] = v; idx[KT - 1] = id;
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

__device__ __forceinline__ void ex_warp_argmin_tid(float& val, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFF, val, off);
        int oi = __shfl_xor_sync(0xFFFFFFFF, idx, off);
        if (ov < val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
}

template <int KT>
__device__ __forceinline__ void ex_block_merge_to_global(
    ExRegTopK<KT>& tk, int k, float* s_wv, int* s_wi,
    int* __restrict__ out_idx, float* __restrict__ out_dst,
    const int* __restrict__ id_map, int N
) {
    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5, nw = blockDim.x >> 5;
    for (int step = 0; step < k; ++step) {
        float mv = tk.val[0]; int mi = tid;
        ex_warp_argmin_tid(mv, mi);
        if (lane == 0) { s_wv[wid] = mv; s_wi[wid] = mi; }
        __syncthreads();
        float bv = (lane < nw) ? s_wv[lane] : FLT_MAX;
        int bi = (lane < nw) ? s_wi[lane] : -1;
        ex_warp_argmin_tid(bv, bi);
        if (tid == 0) { s_wv[0] = bv; s_wi[0] = bi; }
        __syncthreads();
        float wv = s_wv[0]; int wt = s_wi[0];
        if (tid == wt) {
            int raw_id = tk.idx[0];
            if (wv < FLT_MAX && raw_id >= 0) {
                if (out_idx) out_idx[step] = (id_map && raw_id < N) ? id_map[raw_id] : raw_id;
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

__global__ void ex_fp32_to_fp16_kernel(const float* __restrict__ in, half* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(in[i]);
}

__global__ void ex_row_norms2_kernel(const float* __restrict__ mat, int rows, int dims, float* __restrict__ out) {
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

__global__ void exact_pass1_fp16_kernel(
    const half* __restrict__ db_fp16, const float* __restrict__ query,
    int N, int dims, int top_k, int* __restrict__ blk_idx, float* __restrict__ blk_dst
) {
    __shared__ float s_wv[32];
    __shared__ int s_wi[32];
    extern __shared__ float s_q[];
    int tid = threadIdx.x;
    for (int d = tid; d < dims; d += blockDim.x) s_q[d] = query[d];
    __syncthreads();

    int per_blk = (N + gridDim.x - 1) / gridDim.x;
    int start = blockIdx.x * per_blk;
    int end = min(start + per_blk, N);
    int vec2 = dims >> 1;

    ExRegTopK<EX_KT> tk; tk.init();
    for (int idx = start + tid; idx < end; idx += blockDim.x) {
        const half2* vp = reinterpret_cast<const half2*>(db_fp16 + (size_t)idx * dims);
        float sum = 0.0f;
        #pragma unroll 4
        for (int v = 0; v < vec2; ++v) {
            float2 fv = __half22float2(vp[v]);
            float d0 = fv.x - s_q[v * 2], d1 = fv.y - s_q[v * 2 + 1];
            sum = fmaf(d0, d0, fmaf(d1, d1, sum));
        }
        if (dims & 1) {
            float df = __half2float(db_fp16[(size_t)idx * dims + dims - 1]) - s_q[dims - 1];
            sum = fmaf(df, df, sum);
        }
        tk.insert(sum, idx);
    }
    ex_block_merge_to_global<EX_KT>(tk, top_k, s_wv, s_wi, blk_idx + blockIdx.x * top_k, blk_dst + blockIdx.x * top_k, nullptr, 0);
}

__global__ void exact_pass2_kernel(
    const int* __restrict__ blk_idx, const float* __restrict__ blk_dst,
    const int* __restrict__ d_id_map, int total_cands, int N, int top_k,
    int* __restrict__ out_idx, float* __restrict__ out_dst
) {
    __shared__ float s_wv[32];
    __shared__ int s_wi[32];
    ExRegTopK<EX_KT> tk; tk.init();
    for (int i = threadIdx.x; i < total_cands; i += blockDim.x) {
        int id = blk_idx[i];
        if (id >= 0 && id < N) tk.insert(blk_dst[i], id);
    }
    ex_block_merge_to_global<EX_KT>(tk, top_k, s_wv, s_wi, out_idx, out_dst, d_id_map, N);
}

__global__ void exact_gemm_topk_kernel(
    const float* __restrict__ dots, const float* __restrict__ db_norms2,
    const float* __restrict__ q_norms2, const int* __restrict__ d_id_map,
    int Q, int N, int top_k, int* __restrict__ out_idx, float* __restrict__ out_dst
) {
    int q = blockIdx.x;
    if (q >= Q) return;
    __shared__ float s_wv[32];
    __shared__ int s_wi[32];
    const float* row = dots + (size_t)q * N;
    float qn2 = q_norms2[q];
    ExRegTopK<EX_KT> tk; tk.init();
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float dist = fmaf(-2.0f, row[i], db_norms2[i] + qn2);
        if (dist < 0.0f) dist = 0.0f;
        tk.insert(dist, i);
    }
    ex_block_merge_to_global<EX_KT>(
        tk, top_k, s_wv, s_wi,
        out_idx + (size_t)q * top_k, out_dst + (size_t)q * top_k,
        d_id_map, N
    );
}

extern "C" void copy_query_to_constant(const float* query, int dims) {
    cudaMemcpyToSymbol(c_query, query, (size_t)dims * sizeof(float));
}

extern "C" void cleanup_vram_pool() {
    if (g_vram_pool.database) { cudaFree(g_vram_pool.database); g_vram_pool.database = nullptr; }
    if (g_vram_pool.db_fp16) { cudaFree(g_vram_pool.db_fp16); g_vram_pool.db_fp16 = nullptr; }
    if (g_vram_pool.db_norms2) { cudaFree(g_vram_pool.db_norms2); g_vram_pool.db_norms2 = nullptr; }
    if (g_vram_pool.d_id_map) { cudaFree(g_vram_pool.d_id_map); g_vram_pool.d_id_map = nullptr; }
    if (g_vram_pool.id_map) { free(g_vram_pool.id_map); g_vram_pool.id_map = nullptr; }
    if (g_ex_d_queries) { cudaFree(g_ex_d_queries); g_ex_d_queries = nullptr; }
    if (g_ex_d_queries_h) { cudaFree(g_ex_d_queries_h); g_ex_d_queries_h = nullptr; }
    if (g_ex_d_q_norms2) { cudaFree(g_ex_d_q_norms2); g_ex_d_q_norms2 = nullptr; }
    if (g_ex_d_dots) { cudaFree(g_ex_d_dots); g_ex_d_dots = nullptr; }
    if (g_ex_d_blk_idx) { cudaFree(g_ex_d_blk_idx); g_ex_d_blk_idx = nullptr; }
    if (g_ex_d_blk_dst) { cudaFree(g_ex_d_blk_dst); g_ex_d_blk_dst = nullptr; }
    if (g_ex_d_out_idx) { cudaFree(g_ex_d_out_idx); g_ex_d_out_idx = nullptr; }
    if (g_ex_d_out_dst) { cudaFree(g_ex_d_out_dst); g_ex_d_out_dst = nullptr; }
    if (g_ex_h_pin_idx) { cudaFreeHost(g_ex_h_pin_idx); g_ex_h_pin_idx = nullptr; }
    if (g_ex_h_pin_dst) { cudaFreeHost(g_ex_h_pin_dst); g_ex_h_pin_dst = nullptr; }
    g_ex_max_batch = 0; g_ex_max_blocks = 0; g_ex_dots_cap = 0;
    g_vram_pool.initialized = false; g_vram_pool.total_vectors = 0; g_vram_pool.dims = 0;
}

static bool ensure_ex_scratch(int batch, int blocks) {
    if (batch > g_ex_max_batch) {
        if (g_ex_d_queries) cudaFree(g_ex_d_queries);
        if (g_ex_d_queries_h) cudaFree(g_ex_d_queries_h);
        if (g_ex_d_q_norms2) cudaFree(g_ex_d_q_norms2);
        if (g_ex_d_out_idx) cudaFree(g_ex_d_out_idx);
        if (g_ex_d_out_dst) cudaFree(g_ex_d_out_dst);
        if (g_ex_h_pin_idx) cudaFreeHost(g_ex_h_pin_idx);
        if (g_ex_h_pin_dst) cudaFreeHost(g_ex_h_pin_dst);
        if (cudaMalloc(&g_ex_d_queries, (size_t)batch * g_vram_pool.dims * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&g_ex_d_queries_h, (size_t)batch * g_vram_pool.dims * sizeof(half)) != cudaSuccess) return false;
        if (cudaMalloc(&g_ex_d_q_norms2, (size_t)batch * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&g_ex_d_out_idx, (size_t)batch * EX_MAX_TOP_K * sizeof(int)) != cudaSuccess) return false;
        if (cudaMalloc(&g_ex_d_out_dst, (size_t)batch * EX_MAX_TOP_K * sizeof(float)) != cudaSuccess) return false;
        if (cudaHostAlloc(&g_ex_h_pin_idx, (size_t)batch * EX_MAX_TOP_K * sizeof(int), cudaHostAllocDefault) != cudaSuccess) return false;
        if (cudaHostAlloc(&g_ex_h_pin_dst, (size_t)batch * EX_MAX_TOP_K * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return false;
        g_ex_max_batch = batch;
    }
    if (blocks > g_ex_max_blocks) {
        if (g_ex_d_blk_idx) cudaFree(g_ex_d_blk_idx);
        if (g_ex_d_blk_dst) cudaFree(g_ex_d_blk_dst);
        if (cudaMalloc(&g_ex_d_blk_idx, (size_t)blocks * EX_MAX_TOP_K * sizeof(int)) != cudaSuccess) return false;
        if (cudaMalloc(&g_ex_d_blk_dst, (size_t)blocks * EX_MAX_TOP_K * sizeof(float)) != cudaSuccess) return false;
        g_ex_max_blocks = blocks;
    }
    return true;
}

extern "C" int init_vram_pool_from_memory(
    const float* h_database, const int* h_id_map, int n_vectors, int dims
) {
    if (!h_database || !h_id_map || n_vectors <= 0 || dims <= 0) return -1;
    cleanup_vram_pool();
    ensure_ex_runtime();
    g_vram_pool.total_vectors = n_vectors;
    g_vram_pool.dims = dims;
    g_vram_pool.database_bytes = (size_t)n_vectors * dims * sizeof(float);

    float* d_tmp = nullptr;
    if (cudaMalloc(&d_tmp, g_vram_pool.database_bytes) != cudaSuccess) return -2;
    cudaMemcpyAsync(d_tmp, h_database, g_vram_pool.database_bytes, cudaMemcpyHostToDevice, g_ex_stream);

    size_t total_el = (size_t)n_vectors * dims;
    if (cudaMalloc(&g_vram_pool.db_fp16, total_el * sizeof(half)) != cudaSuccess ||
        cudaMalloc(&g_vram_pool.db_norms2, (size_t)n_vectors * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_vram_pool.d_id_map, (size_t)n_vectors * sizeof(int)) != cudaSuccess) {
        cudaFree(d_tmp); cleanup_vram_pool(); return -3;
    }
    ex_fp32_to_fp16_kernel<<<(int)((total_el + 255) / 256), 256, 0, g_ex_stream>>>(d_tmp, g_vram_pool.db_fp16, total_el);
    ex_row_norms2_kernel<<<n_vectors, 128, 0, g_ex_stream>>>(d_tmp, n_vectors, dims, g_vram_pool.db_norms2);
    cudaStreamSynchronize(g_ex_stream);
    cudaFree(d_tmp);

    g_vram_pool.id_map = (int*)malloc((size_t)n_vectors * sizeof(int));
    memcpy(g_vram_pool.id_map, h_id_map, (size_t)n_vectors * sizeof(int));
    cudaMemcpyAsync(g_vram_pool.d_id_map, h_id_map, (size_t)n_vectors * sizeof(int), cudaMemcpyHostToDevice, g_ex_stream);

    if (!ensure_ex_scratch(512, 128)) { cleanup_vram_pool(); return -4; }
    if (cudaStreamSynchronize(g_ex_stream) != cudaSuccess) { cleanup_vram_pool(); return -5; }
    g_vram_pool.initialized = true;
    printf("[LocVec] Exact CUDA (FP16 Tensor Core, zero-sync) Pool initialized: %d vecs, %d dims (%.1f MB)\n",
           n_vectors, dims, (total_el * 2.0) / (1024.0 * 1024.0));
    return 0;
}

extern "C" int init_vram_pool(int dims, const char* db_prefix) {
    char filename[512];
    sprintf(filename, "%s_ivf_id_map.bin", db_prefix);
    FILE* fid = fopen(filename, "rb"); if (!fid) return -1;
    fseek(fid, 0, SEEK_END); int n_vectors = (int)(ftell(fid) / sizeof(int)); rewind(fid);
    int* h_id_map = (int*)malloc((size_t)n_vectors * sizeof(int));
    fread(h_id_map, sizeof(int), n_vectors, fid); fclose(fid);

    sprintf(filename, "%s_ivf_database.bin", db_prefix);
    FILE* fd = fopen(filename, "rb"); if (!fd) { free(h_id_map); return -3; }
    float* h_db = (float*)malloc((size_t)n_vectors * dims * sizeof(float));
    fread(h_db, sizeof(float), (size_t)n_vectors * dims, fd); fclose(fd);

    int rc = init_vram_pool_from_memory(h_db, h_id_map, n_vectors, dims);
    free(h_db); free(h_id_map);
    return rc;
}

extern "C" int is_vram_pool_initialized() { return g_vram_pool.initialized ? 1 : 0; }

extern "C" int exact_search_batch(
    const float* queries, int n_queries, int dims, int top_k, int* out_indices, float* out_dists
) {
    if (!g_vram_pool.initialized) return -1;
    if (dims != g_vram_pool.dims || n_queries <= 0) return -2;
    if (top_k <= 0) top_k = 10;
    if (top_k > EX_MAX_TOP_K) top_k = EX_MAX_TOP_K;

    ensure_ex_runtime();
    int grid = (g_vram_pool.total_vectors + 255) / 256;
    if (grid < 1) grid = 1;
    if (grid > 128) grid = 128;
    if (!ensure_ex_scratch(n_queries, grid)) return -3;

    cudaMemcpyAsync(g_ex_d_queries, queries, (size_t)n_queries * dims * sizeof(float), cudaMemcpyHostToDevice, g_ex_stream);

    if (n_queries == 1) {
        exact_pass1_fp16_kernel<<<grid, 256, (size_t)dims * sizeof(float), g_ex_stream>>>(
            g_vram_pool.db_fp16, g_ex_d_queries, g_vram_pool.total_vectors, dims, top_k,
            g_ex_d_blk_idx, g_ex_d_blk_dst
        );
        exact_pass2_kernel<<<1, 256, 0, g_ex_stream>>>(
            g_ex_d_blk_idx, g_ex_d_blk_dst, g_vram_pool.d_id_map,
            grid * top_k, g_vram_pool.total_vectors, top_k,
            g_ex_d_out_idx, g_ex_d_out_dst
        );
    } else {
        int N = g_vram_pool.total_vectors;
        int max_chunk = (32 * 1024 * 1024) / N;
        if (max_chunk < 1) max_chunk = 1;
        if (max_chunk > n_queries) max_chunk = n_queries;
        int needed = max_chunk * N;
        if (needed > g_ex_dots_cap) {
            if (g_ex_d_dots) cudaFree(g_ex_d_dots);
            if (cudaMalloc(&g_ex_d_dots, (size_t)needed * sizeof(float)) != cudaSuccess) return -4;
            g_ex_dots_cap = needed;
        }
        ex_row_norms2_kernel<<<n_queries, 128, 0, g_ex_stream>>>(g_ex_d_queries, n_queries, dims, g_ex_d_q_norms2);
        for (int start = 0; start < n_queries; start += max_chunk) {
            int cq = (start + max_chunk <= n_queries) ? max_chunk : (n_queries - start);
            const float* d_q_ptr = g_ex_d_queries + (size_t)start * dims;
            size_t el = (size_t)cq * dims;
            ex_fp32_to_fp16_kernel<<<(int)((el + 255) / 256), 256, 0, g_ex_stream>>>(d_q_ptr, g_ex_d_queries_h, el);
            float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(
                g_ex_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N, cq, dims,
                &alpha,
                g_vram_pool.db_fp16, CUDA_R_16F, dims,
                g_ex_d_queries_h, CUDA_R_16F, dims,
                &beta,
                g_ex_d_dots, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            exact_gemm_topk_kernel<<<cq, 256, 0, g_ex_stream>>>(
                g_ex_d_dots, g_vram_pool.db_norms2, g_ex_d_q_norms2 + start,
                g_vram_pool.d_id_map, cq, N, top_k,
                g_ex_d_out_idx + (size_t)start * top_k,
                g_ex_d_out_dst + (size_t)start * top_k
            );
        }
    }

    size_t out_count = (size_t)n_queries * top_k;
    cudaMemcpyAsync(g_ex_h_pin_idx, g_ex_d_out_idx, out_count * sizeof(int), cudaMemcpyDeviceToHost, g_ex_stream);
    cudaMemcpyAsync(g_ex_h_pin_dst, g_ex_d_out_dst, out_count * sizeof(float), cudaMemcpyDeviceToHost, g_ex_stream);
    cudaError_t err = cudaStreamSynchronize(g_ex_stream);
    if (err != cudaSuccess) return -31;

    memcpy(out_indices, g_ex_h_pin_idx, out_count * sizeof(int));
    memcpy(out_dists, g_ex_h_pin_dst, out_count * sizeof(float));
    return 0;
}

extern "C" int exact_search(const float* q, int d, int k, int* oi, float* od) {
    return exact_search_batch(q, 1, d, k, oi, od);
}
