#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>

#ifdef USE_CUDA
    #include <cuda_runtime.h>
    extern int init_vram_pool(int dims, const char* db_prefix);
    extern int init_vram_pool_from_memory(const float* h_database, const int* h_id_map, int n_vectors, int dims);
    extern void cleanup_vram_pool();
    extern int exact_search(const float* query, int dims, int top_k, int* out_indices, float* out_dists);
    extern int exact_search_batch(const float* queries, int n_queries, int dims, int top_k, int* out_indices, float* out_dists);
    extern int init_ivfpq_pool(int dims, const char* db_prefix);
    extern int init_ivfpq_from_memory(const unsigned char* h_codes_aos, const float* h_codebooks, const float* h_centroids, const int* h_offsets, const int* h_counts, const int* h_id_map, const float* h_database_opt, int n_vectors, int n_centroids, int dims, int sub_dim, int ks);
    extern void cleanup_ivfpq_pool();
    extern int ivfpq_search(const float* query, int dims, int nprobe, int top_k, int* out_indices, float* out_dists);
    extern int ivfpq_search_multikernel(const float* query, int dims, int nprobe, int top_k, int* out_indices, float* out_dists);
    extern int ivfpq_search_batch(const float* queries, int n_queries, int dims, int nprobe, int top_k, int* out_indices, float* out_dists);
    extern int is_ivfpq_pool_initialized();
    extern int init_ivfsq8_pool(int dims, const char* db_prefix);
    extern int init_ivfsq8_from_memory(const float* h_database, const float* h_centroids, const int* h_offsets, const int* h_counts, const int* h_id_map, int n_vectors, int n_centroids, int dims);
    extern int ivfsq8_search_batch(const float* queries, int n_queries, int dims, int nprobe, int top_k, int* out_indices, float* out_dists);
    extern void cleanup_ivfsq8_pool();
    extern int is_ivfsq8_pool_initialized();
    extern size_t get_ivfsq8_vram_bytes();
    extern int init_ivfrabitq_from_memory(const uint64_t* h_codes, const float* h_r_norms2, const float* h_r_factors, const float* h_rot_mat, const float* h_centroids, const float* h_rot_centroids, const int* h_offsets, const int* h_counts, const int* h_id_map, const float* h_database_opt, int n_vectors, int n_centroids, int dims);
    extern int ivfrabitq_search_batch(const float* queries, int n_queries, int dims, int nprobe, int top_k, int rerank_k, int* out_indices, float* out_dists);
    extern void cleanup_ivfrabitq_pool();
    extern int is_ivfrabitq_pool_initialized();
    extern int train_index_kernel(int k, int dims, const char* db_prefix, int max_iter);
#endif

extern int build_ivf_structure(int k, int dims, const char* db_prefix);

typedef struct {
    int start_offset;
    int count;
} ClusterOffset;

// Global state for CPU fallback mode
float* global_centroids = NULL;
ClusterOffset* global_offsets = NULL;
int* global_id_map = NULL;
float* global_database = NULL;
int global_k = 0;
int total_vectors_indexed = 0;
int global_dims = 0;

#ifndef DEBUG_WRAPPER
#define DEBUG_WRAPPER 0
#endif

// Global log file handle
static FILE* g_log_file = NULL;

static void log_open() {
#if DEBUG_WRAPPER
    if (!g_log_file) {
        g_log_file = fopen("debug_wrapper.log", "a");
    }
#endif
}

static void log_write(const char* fmt, ...) {
#if DEBUG_WRAPPER
    if (!g_log_file) log_open();
    if (g_log_file) {
        va_list args;
        va_start(args, fmt);
        vfprintf(g_log_file, fmt, args);
        va_end(args);
        fflush(g_log_file);
    }
#else
    (void)fmt;
#endif
}

static void log_close() {
#if DEBUG_WRAPPER
    if (g_log_file) {
        fclose(g_log_file);
        g_log_file = NULL;
    }
#endif
}

#ifdef _WIN32
    #define LOCVEC_API __declspec(dllexport)
#else
    #define LOCVEC_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Cleanup function - works for both CUDA and CPU modes
LOCVEC_API void cleanup_engine() {
    // CUDA IVF-PQ pool
#ifdef USE_CUDA
    cleanup_ivfpq_pool();
    cleanup_vram_pool();
    cleanup_ivfsq8_pool();
    cleanup_ivfrabitq_pool();
#endif

    // CPU fallback buffers
    if (global_centroids) { free(global_centroids); global_centroids = NULL; }
    if (global_offsets) { free(global_offsets); global_offsets = NULL; }
    if (global_id_map) { free(global_id_map); global_id_map = NULL; }
    if (global_database) {
#ifdef USE_CUDA
        cudaFreeHost(global_database);
#else
        free(global_database);
#endif
        global_database = NULL;
    }
    global_k = 0;
    total_vectors_indexed = 0;
    global_dims = 0;

    log_close();
}

// Initialize engine - loads index into VRAM (CUDA) or host memory (CPU)
LOCVEC_API int init_engine(int dims, const char* db_prefix) {
    log_open();
    log_write("=== init_engine called ===\n");
    log_write("dims=%d, db_prefix=%s\n", dims, db_prefix);

    cleanup_engine();

#ifdef USE_CUDA
    // Try to initialize IVF-PQ pool first (fastest search)
    int ret = init_ivfpq_pool(dims, db_prefix);
    log_write("init_ivfpq_pool returned: %d\n", ret);

    if (ret == 0) {
        global_dims = dims;
        printf("[LocVec] IVF-PQ pool initialized successfully\n");
        log_write("IVF-PQ pool initialized successfully\n");
        return 0;
    }
    printf("[LocVec] IVF-PQ pool init failed (%d), trying VRAM pool\n", ret);
    log_write("IVF-PQ pool init failed, trying VRAM pool\n");

    // Try to initialize VRAM pool (exact search)
    ret = init_vram_pool(dims, db_prefix);
    log_write("init_vram_pool returned: %d\n", ret);

    if (ret == 0) {
        global_dims = dims;
        log_write("VRAM pool initialized successfully\n");
        return 0;
    }
    // If VRAM pool fails, fall back to CPU mode
    printf("[LocVec] VRAM pool init failed (%d), falling back to CPU mode\n", ret);
    log_write("VRAM pool init failed, falling back to CPU mode\n");
#endif

    // CPU fallback mode
    char filename[512];

    sprintf(filename, "%s_ivf_centroids.bin", db_prefix);
    FILE* fc = fopen(filename, "rb");
    if (!fc) return -1;
    fseek(fc, 0, SEEK_END);
    long sz = ftell(fc);
    if (sz <= 0) { fclose(fc); return -1; }
    global_k = sz / (dims * sizeof(float));
    rewind(fc);

    global_centroids = (float*)malloc(global_k * dims * sizeof(float));
    if (!global_centroids) { fclose(fc); return -1; }
    fread(global_centroids, sizeof(float), global_k * dims, fc);
    fclose(fc);

    global_offsets = (ClusterOffset*)malloc(global_k * sizeof(ClusterOffset));
    if (!global_offsets) { cleanup_engine(); return -2; }
    sprintf(filename, "%s_ivf_offsets.bin", db_prefix);
    FILE* fo = fopen(filename, "rb");
    if (!fo) { cleanup_engine(); return -2; }
    fread(global_offsets, sizeof(ClusterOffset), global_k, fo);
    fclose(fo);

    total_vectors_indexed = 0;
    for(int i = 0; i < global_k; i++) {
        if (global_offsets[i].count > 0) {
            total_vectors_indexed += global_offsets[i].count;
        }
    }
    if (total_vectors_indexed <= 0) { cleanup_engine(); return -3; }

    global_id_map = (int*)malloc(total_vectors_indexed * sizeof(int));
    if (!global_id_map) { cleanup_engine(); return -4; }
    sprintf(filename, "%s_ivf_id_map.bin", db_prefix);
    FILE* fid = fopen(filename, "rb");
    if (fid) {
        fread(global_id_map, sizeof(int), total_vectors_indexed, fid);
        fclose(fid);
    } else {
        cleanup_engine(); return -4;
    }

    size_t db_size = (size_t)total_vectors_indexed * dims * sizeof(float);

#ifdef USE_CUDA
    cudaError_t err = cudaHostAlloc((void**)&global_database, db_size, cudaHostAllocDefault);
    if (err != cudaSuccess || !global_database) { cleanup_engine(); return -5; }
#else
    global_database = (float*)malloc(db_size);
    if (!global_database) { cleanup_engine(); return -5; }
#endif

    sprintf(filename, "%s_ivf_database.bin", db_prefix);
    FILE* fd = fopen(filename, "rb");
    if (fd) {
        fread(global_database, sizeof(float), (size_t)total_vectors_indexed * dims, fd);
        fclose(fd);
    } else {
        cleanup_engine(); return -5;
    }

    global_dims = dims;
    return 0;
}

LOCVEC_API int train_index(int k, int dims, const char* db_prefix, int max_iter) {
    if (k <= 0 || dims <= 0 || !db_prefix) return -1;
#ifdef USE_CUDA
    return train_index_kernel(k, dims, db_prefix, max_iter);
#else
    /* Pure C CPU k-means fallback (works on macOS / Apple Silicon / AMD / CPU-only) */
    char filename[512];
    sprintf(filename, "%s_offline_embeddings.bin", db_prefix);
    FILE* f = fopen(filename, "rb");
    if (!f) return -2;
    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    rewind(f);
    int n_vectors = (int)(file_size / ((long)dims * (long)sizeof(float)));
    if (n_vectors <= 0) { fclose(f); return -3; }
    if (k > n_vectors) k = n_vectors;

    float* data = (float*)malloc((size_t)n_vectors * dims * sizeof(float));
    float* centroids = (float*)malloc((size_t)k * dims * sizeof(float));
    float* sums = (float*)malloc((size_t)k * dims * sizeof(float));
    int* counts = (int*)malloc((size_t)k * sizeof(int));
    int* labels = (int*)malloc((size_t)n_vectors * sizeof(int));
    if (!data || !centroids || !sums || !counts || !labels) {
        free(data); free(centroids); free(sums); free(counts); free(labels);
        fclose(f); return -4;
    }
    fread(data, sizeof(float), (size_t)n_vectors * dims, f);
    fclose(f);

    int stride = (n_vectors >= k) ? (n_vectors / k) : 1;
    for (int c = 0; c < k; ++c) {
        int src = (c * stride) % n_vectors;
        memcpy(&centroids[(size_t)c * dims], &data[(size_t)src * dims], (size_t)dims * sizeof(float));
    }
    if (max_iter <= 0) max_iter = 25;

    for (int iter = 0; iter < max_iter; ++iter) {
        memset(sums, 0, (size_t)k * dims * sizeof(float));
        memset(counts, 0, (size_t)k * sizeof(int));
        int changed = 0;
        for (int i = 0; i < n_vectors; ++i) {
            const float* vec = data + (size_t)i * dims;
            float best_d = 1e30f;
            int best_c = 0;
            for (int c = 0; c < k; ++c) {
                const float* cent = centroids + (size_t)c * dims;
                float dist = 0.0f;
                for (int d = 0; d < dims; ++d) {
                    float diff = vec[d] - cent[d];
                    dist += diff * diff;
                }
                if (dist < best_d) { best_d = dist; best_c = c; }
            }
            if (iter == 0 || labels[i] != best_c) changed = 1;
            labels[i] = best_c;
            counts[best_c]++;
            float* s = sums + (size_t)best_c * dims;
            for (int d = 0; d < dims; ++d) s[d] += vec[d];
        }
        float max_shift = 0.0f;
        for (int c = 0; c < k; ++c) {
            if (counts[c] <= 0) continue;
            float inv = 1.0f / (float)counts[c];
            float* cent = centroids + (size_t)c * dims;
            float* s = sums + (size_t)c * dims;
            float shift = 0.0f;
            for (int d = 0; d < dims; ++d) {
                float nv = s[d] * inv;
                float diff = nv - cent[d];
                shift += diff * diff;
                cent[d] = nv;
            }
            if (shift > max_shift) max_shift = shift;
        }
        if (!changed || max_shift < 1e-4f) break;
    }

    sprintf(filename, "%s_ivf_centroids.bin", db_prefix);
    FILE* oc = fopen(filename, "wb");
    if (!oc) { free(data); free(centroids); free(sums); free(counts); free(labels); return -5; }
    fwrite(centroids, sizeof(float), (size_t)k * dims, oc);
    fclose(oc);

    sprintf(filename, "%s_ivf_labels.bin", db_prefix);
    FILE* ol = fopen(filename, "wb");
    if (!ol) { free(data); free(centroids); free(sums); free(counts); free(labels); return -6; }
    fwrite(labels, sizeof(int), (size_t)n_vectors, ol);
    fclose(ol);

    printf("[LocVec CPU] Trained k=%d on %d vectors (%d dims)\n", k, n_vectors, dims);
    free(data); free(centroids); free(sums); free(counts); free(labels);
    return 0;
#endif
}

LOCVEC_API int build_index(int k, int dims, const char* db_prefix) {
    if (k <= 0 || dims <= 0 || !db_prefix) return -1;
    return build_ivf_structure(k, dims, db_prefix);
}

// Multi-probe vector search with configurable nprobe
LOCVEC_API int vector_search_multi(float* query, int dims, const char* db_prefix, int nprobe, int top_k, int* out_indices, float* out_dists) {
    if (!query || dims <= 0 || top_k <= 0) return -405;

#if DEBUG_WRAPPER
    printf("[WRAPPER] vector_search_multi called\n");
    fflush(stdout);
    log_write("\n=== vector_search_multi called ===\n");
    log_write("nprobe=%d, top_k=%d\n", nprobe, top_k);
#endif

#ifdef USE_CUDA
    // Try IVF-PQ search first (fast approximate with PQ)
    int ivfpq_initialized = is_ivfpq_pool_initialized();
#if DEBUG_WRAPPER
    printf("[WRAPPER] IVF-PQ initialized: %d\n", ivfpq_initialized);
    fflush(stdout);
    log_write("is_ivfpq_pool_initialized=%d\n", ivfpq_initialized);
#endif

    if (ivfpq_initialized) {
        int ret = ivfpq_search_multikernel(query, dims, nprobe, top_k, out_indices, out_dists);
#if DEBUG_WRAPPER
        printf("[WRAPPER] ivfpq_search_multikernel returned: %d\n", ret);
        fflush(stdout);
        log_write("ivfpq_search_multikernel returned: %d\n", ret);
#endif

        if (ret == 0) {
            return 0;
        }

        log_write("IVF-PQ search failed, trying exact search\n");
    }

    // Try VRAM pool exact search as fallback
    extern int is_vram_pool_initialized();
    int vram_initialized = is_vram_pool_initialized();
    log_write("is_vram_pool_initialized=%d\n", vram_initialized);

    if (vram_initialized) {
        int ret = exact_search(query, dims, top_k, out_indices, out_dists);
        log_write("exact_search returned: %d\n", ret);

        if (ret == 0) return 0;
#if DEBUG_WRAPPER
        printf("[LocVec] Exact search failed (%d), falling back to CPU\n", ret);
#endif
        log_write("Exact search failed, falling back to CPU\n");
    }
#endif

    // CPU fallback: real multi-probe top-k IVF search
    if (!global_centroids || !global_offsets || !global_database || !global_id_map) {
        log_write("CPU fallback: missing global data\n");
        return -404;
    }
    if (nprobe <= 0) nprobe = 1;
    if (nprobe > global_k) nprobe = global_k;

    int* probe_ids = (int*)malloc((size_t)nprobe * sizeof(int));
    float* probe_dists = (float*)malloc((size_t)nprobe * sizeof(float));
    if (!probe_ids || !probe_dists) { free(probe_ids); free(probe_dists); return -406; }
    for (int i = 0; i < nprobe; ++i) { probe_ids[i] = -1; probe_dists[i] = 1e30f; }

    for (int k = 0; k < global_k; ++k) {
        if (global_offsets[k].count <= 0) continue;
        float dist = 0.0f;
        const float* cent = global_centroids + (size_t)k * dims;
        for (int d = 0; d < dims; ++d) {
            float diff = query[d] - cent[d];
            dist += diff * diff;
        }
        if (dist < probe_dists[nprobe - 1]) {
            int pos = nprobe - 1;
            while (pos > 0 && dist < probe_dists[pos - 1]) {
                probe_dists[pos] = probe_dists[pos - 1];
                probe_ids[pos] = probe_ids[pos - 1];
                pos--;
            }
            probe_dists[pos] = dist;
            probe_ids[pos] = k;
        }
    }

    for (int i = 0; i < top_k; ++i) { out_indices[i] = -1; out_dists[i] = 1e30f; }

    for (int p = 0; p < nprobe; ++p) {
        int c = probe_ids[p];
        if (c < 0) continue;
        int off = global_offsets[c].start_offset;
        int cnt = global_offsets[c].count;
        if (off < 0 || cnt <= 0 || (off + cnt) > total_vectors_indexed) continue;

        for (int i = 0; i < cnt; ++i) {
            int ivf_idx = off + i;
            const float* vec_ptr = global_database + (size_t)ivf_idx * dims;
            float dist = 0.0f;
            for (int d = 0; d < dims; ++d) {
                float diff = query[d] - vec_ptr[d];
                dist += diff * diff;
            }
            if (dist < out_dists[top_k - 1]) {
                int pos = top_k - 1;
                while (pos > 0 && dist < out_dists[pos - 1]) {
                    out_dists[pos] = out_dists[pos - 1];
                    out_indices[pos] = out_indices[pos - 1];
                    pos--;
                }
                out_dists[pos] = dist;
                out_indices[pos] = global_id_map[ivf_idx];
            }
        }
    }

    free(probe_ids);
    free(probe_dists);
    return (out_indices[0] >= 0) ? 0 : -1;
}

// Explicitly initialize VRAM exact-search pool
LOCVEC_API int init_exact_engine(int dims, const char* db_prefix) {
#ifdef USE_CUDA
    cleanup_vram_pool();
    int ret = init_vram_pool(dims, db_prefix);
    if (ret == 0) {
        global_dims = dims;
    }
    return ret;
#else
    return -99;
#endif
}

// Exact search wrapper (uses VRAM pool)
LOCVEC_API int exact_search_wrapper(float* query, int dims, int top_k, int* out_indices, float* out_dists) {
#ifdef USE_CUDA
    return exact_search(query, dims, top_k, out_indices, out_dists);
#else
    return -99;
#endif
}

// Batched exact search wrapper
LOCVEC_API int exact_search_batch_wrapper(const float* queries, int n_queries, int dims, int top_k, int* out_indices, float* out_dists) {
#ifdef USE_CUDA
    return exact_search_batch(queries, n_queries, dims, top_k, out_indices, out_dists);
#else
    return -99;
#endif
}

// Batched IVF-PQ search wrapper (with CPU multi-probe fallback)
LOCVEC_API int vector_search_batch(const float* queries, int n_queries, int dims, int nprobe, int top_k, int* out_indices, float* out_dists) {
#ifdef USE_CUDA
    if (is_ivfpq_pool_initialized()) {
        return ivfpq_search_batch(queries, n_queries, dims, nprobe, top_k, out_indices, out_dists);
    }
    return -404;
#else
    if (!queries || n_queries <= 0 || dims <= 0 || top_k <= 0 || !out_indices || !out_dists) return -405;
    for (int q = 0; q < n_queries; ++q) {
        int rc = vector_search_multi(
            (float*)(queries + (size_t)q * dims), dims, NULL, nprobe, top_k,
            out_indices + (size_t)q * top_k, out_dists + (size_t)q * top_k
        );
        if (rc != 0) return rc;
    }
    return 0;
#endif
}

// In-memory initialization wrappers (skip disk I/O during benchmarking / live indexing)
LOCVEC_API int init_vram_pool_memory(const float* db, const int* id_map, int n_vectors, int dims) {
#ifdef USE_CUDA
    return init_vram_pool_from_memory(db, id_map, n_vectors, dims);
#else
    return -99;
#endif
}

LOCVEC_API int init_ivfpq_memory(
    const unsigned char* codes_aos, const float* codebooks, const float* centroids,
    const int* offsets, const int* counts, const int* id_map, const float* db_opt,
    int n_vectors, int n_centroids, int dims, int sub_dim, int ks
) {
#ifdef USE_CUDA
    return init_ivfpq_from_memory(codes_aos, codebooks, centroids, offsets, counts, id_map, db_opt,
                                  n_vectors, n_centroids, dims, sub_dim, ks);
#else
    return -99;
#endif
}

// IVF-SQ8 (__dp4a) wrappers
LOCVEC_API int init_ivfsq8_engine(int dims, const char* db_prefix) {
#ifdef USE_CUDA
    return init_ivfsq8_pool(dims, db_prefix);
#else
    return -99;
#endif
}

LOCVEC_API int init_ivfsq8_memory(
    const float* db, const float* centroids, const int* offsets, const int* counts,
    const int* id_map, int n_vectors, int n_centroids, int dims
) {
#ifdef USE_CUDA
    return init_ivfsq8_from_memory(db, centroids, offsets, counts, id_map, n_vectors, n_centroids, dims);
#else
    return -99;
#endif
}

LOCVEC_API int ivfsq8_search_batch_api(
    const float* queries, int n_queries, int dims, int nprobe, int top_k, int* out_indices, float* out_dists
) {
#ifdef USE_CUDA
    return ivfsq8_search_batch(queries, n_queries, dims, nprobe, top_k, out_indices, out_dists);
#else
    return -99;
#endif
}

LOCVEC_API size_t ivfsq8_vram_bytes_api() {
#ifdef USE_CUDA
    return get_ivfsq8_vram_bytes();
#else
    return 0;
#endif
}

// IVF-RaBitQ (__popcll) wrappers
LOCVEC_API int init_ivfrabitq_memory(
    const uint64_t* codes, const float* r_norms2, const float* r_factors,
    const float* rot_mat, const float* centroids, const float* rot_centroids,
    const int* offsets, const int* counts, const int* id_map, const float* db_opt,
    int n_vectors, int n_centroids, int dims
) {
#ifdef USE_CUDA
    return init_ivfrabitq_from_memory(codes, r_norms2, r_factors, rot_mat, centroids, rot_centroids,
                                      offsets, counts, id_map, db_opt, n_vectors, n_centroids, dims);
#else
    return -99;
#endif
}

LOCVEC_API int ivfrabitq_search_batch_api(
    const float* queries, int n_queries, int dims, int nprobe, int top_k, int rerank_k,
    int* out_indices, float* out_dists
) {
#ifdef USE_CUDA
    return ivfrabitq_search_batch(queries, n_queries, dims, nprobe, top_k, rerank_k, out_indices, out_dists);
#else
    return -99;
#endif
}

// Legacy single-result search (backward compatibility)
LOCVEC_API int vector_search(float* query, int dims, const char* db_prefix) {
    int idx;
    float dist;
    int ret = vector_search_multi(query, dims, db_prefix, 1, 1, &idx, &dist);
    return ret == 0 ? idx : ret;
}

#ifdef __cplusplus
}
#endif