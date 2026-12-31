#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

// Configuration (will be overridden by function parameters)
#define DEFAULT_DIMS 384
#define MAX_K 4096
#define TILE_SIZE 32

__global__ void assign_kernel(
    const float* __restrict__ data,
    const float* __restrict__ centroids,
    int* __restrict__ labels,
    int n_vectors,
    int dims,
    int k
) {
    int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= n_vectors) return;

    float min_dist = 1e30f;
    int best_cluster = 0;

    for (int c = 0; c < k; ++c) {
        float dist = 0.0f;
        for (int d = 0; d < dims; ++d) {
            float val = data[(size_t)vec_idx * dims + d];
            float diff = val - centroids[(size_t)c * dims + d];
            dist += diff * diff;
        }
        if (dist < min_dist) {
            min_dist = dist;
            best_cluster = c;
        }
    }
    labels[vec_idx] = best_cluster;
}

__global__ void sum_centroids_kernel(
    const float* __restrict__ data,
    const int* __restrict__ labels,
    float* __restrict__ new_centroids,
    int* __restrict__ counts,
    int n_vectors,
    int dims,
    int k
) {
    int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx < n_vectors) {
        int cluster_id = labels[vec_idx];
        if (cluster_id >= 0 && cluster_id < k) {
            atomicAdd(&counts[cluster_id], 1);
            for (int d = 0; d < dims; ++d) {
                atomicAdd(&new_centroids[(size_t)cluster_id * dims + d], data[(size_t)vec_idx * dims + d]);
            }
        }
    }
}

__global__ void average_and_check_kernel(
    float* __restrict__ new_centroids,
    float* __restrict__ old_centroids,
    const int* __restrict__ counts,
    int* __restrict__ d_converged,
    int k,
    int dims
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < k) {
        int count = counts[c];
        float max_shift = 0.0f;
        if (count > 0) {
            for (int d = 0; d < dims; ++d) {
                int idx = c * dims + d;
                float avg = new_centroids[idx] / count;
                float diff = avg - old_centroids[idx];
                max_shift += diff * diff;
                new_centroids[idx] = avg;
            }
        }
        if (max_shift > 0.0001f) {
            atomicExch(d_converged, 0);
        }
    }
}

extern "C" int train_index_kernel(int k, int dims, const char* db_prefix, int max_iter) {
    if (k <= 0 || k > MAX_K || dims <= 0 || !db_prefix) return -1;

    char filename[512];

    // Load embeddings
    sprintf(filename, "%s_offline_embeddings.bin", db_prefix);
    FILE* f = fopen(filename, "rb");
    if (!f) return -2;
    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    rewind(f);

    int n_vectors = file_size / (dims * sizeof(float));
    if (n_vectors <= 0) { fclose(f); return -3; }

    size_t data_bytes = (size_t)n_vectors * dims * sizeof(float);
    size_t centroid_bytes = (size_t)k * dims * sizeof(float);
    size_t label_bytes = (size_t)n_vectors * sizeof(int);
    size_t count_bytes = (size_t)k * sizeof(int);

    float* h_data = (float*)malloc(data_bytes);
    float* h_centroids = (float*)malloc(centroid_bytes);
    if (!h_data || !h_centroids) {
        free(h_data); free(h_centroids);
        fclose(f);
        return -4;
    }

    fread(h_data, sizeof(float), (size_t)n_vectors * dims, f);
    fclose(f);

    // Strided centroid initialization across dataset
    int stride = (n_vectors >= k) ? (n_vectors / k) : 1;
    for (int c = 0; c < k; ++c) {
        int src_idx = (c * stride) % n_vectors;
        memcpy(&h_centroids[(size_t)c * dims], &h_data[(size_t)src_idx * dims], (size_t)dims * sizeof(float));
    }

    float *d_data, *d_centroids, *d_new_centroids;
    int *d_labels, *d_counts, *d_converged;

    cudaMalloc(&d_data, data_bytes);
    cudaMalloc(&d_centroids, centroid_bytes);
    cudaMalloc(&d_new_centroids, centroid_bytes);
    cudaMalloc(&d_labels, label_bytes);
    cudaMalloc(&d_counts, count_bytes);
    cudaMalloc(&d_converged, sizeof(int));

    cudaMemcpy(d_data, h_data, data_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_centroids, h_centroids, centroid_bytes, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks_N = (n_vectors + threads - 1) / threads;
    int blocks_K = (k + threads - 1) / threads;

    printf("[LocVec] Training k=%d on %d vectors (%d dims) for max %d iterations\n", k, n_vectors, dims, max_iter);

    for (int iter = 0; iter < max_iter; ++iter) {
        int h_converged = 1;
        cudaMemcpy(d_converged, &h_converged, sizeof(int), cudaMemcpyHostToDevice);

        assign_kernel<<<blocks_N, threads>>>(d_data, d_centroids, d_labels, n_vectors, dims, k);
        cudaMemset(d_new_centroids, 0, centroid_bytes);
        cudaMemset(d_counts, 0, count_bytes);

        sum_centroids_kernel<<<blocks_N, threads>>>(d_data, d_labels, d_new_centroids, d_counts, n_vectors, dims, k);
        average_and_check_kernel<<<blocks_K, threads>>>(d_new_centroids, d_centroids, d_counts, d_converged, k, dims);

        cudaMemcpy(d_centroids, d_new_centroids, centroid_bytes, cudaMemcpyDeviceToDevice);
        cudaMemcpy(&h_converged, d_converged, sizeof(int), cudaMemcpyDeviceToHost);

        if (h_converged) {
            printf("[LocVec] K-means converged at iteration %d\n", iter + 1);
            break;
        }
    }

    cudaMemcpy(h_centroids, d_centroids, centroid_bytes, cudaMemcpyDeviceToHost);

    // Save centroids
    sprintf(filename, "%s_ivf_centroids.bin", db_prefix);
    FILE* out_c = fopen(filename, "wb");
    if (!out_c) {
        cudaFree(d_data); cudaFree(d_centroids); cudaFree(d_new_centroids);
        cudaFree(d_labels); cudaFree(d_counts); cudaFree(d_converged);
        free(h_data); free(h_centroids);
        return -5;
    }
    fwrite(h_centroids, sizeof(float), (size_t)k * dims, out_c);
    fclose(out_c);

    // Save labels
    int* h_labels = (int*)malloc(label_bytes);
    cudaMemcpy(h_labels, d_labels, label_bytes, cudaMemcpyDeviceToHost);
    sprintf(filename, "%s_ivf_labels.bin", db_prefix);
    FILE* out_l = fopen(filename, "wb");
    if (out_l) {
        fwrite(h_labels, sizeof(int), n_vectors, out_l);
        fclose(out_l);
    }

    cudaFree(d_data); cudaFree(d_centroids); cudaFree(d_new_centroids);
    cudaFree(d_labels); cudaFree(d_counts); cudaFree(d_converged);
    free(h_data); free(h_centroids); free(h_labels);

    return 0;
}

extern "C" int build_ivf_structure(int k, int dims, const char* db_prefix) {
    if (k <= 0 || k > MAX_K || dims <= 0 || !db_prefix) return -1;

    char filename[512];

    // Load embeddings
    sprintf(filename, "%s_offline_embeddings.bin", db_prefix);
    FILE* f = fopen(filename, "rb");
    if (!f) return -2;
    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    rewind(f);

    int n_vectors = file_size / (dims * sizeof(float));
    if (n_vectors <= 0) { fclose(f); return -3; }

    size_t data_bytes = (size_t)n_vectors * dims * sizeof(float);
    size_t centroid_bytes = (size_t)k * dims * sizeof(float);
    size_t label_bytes = (size_t)n_vectors * sizeof(int);

    float* h_data = (float*)malloc(data_bytes);
    float* h_centroids = (float*)malloc(centroid_bytes);
    if (!h_data || !h_centroids) {
        free(h_data); free(h_centroids);
        fclose(f);
        return -4;
    }

    fread(h_data, sizeof(float), (size_t)n_vectors * dims, f);
    fclose(f);

    // Load trained centroids
    sprintf(filename, "%s_ivf_centroids.bin", db_prefix);
    FILE* fc = fopen(filename, "rb");
    if (!fc) {
        free(h_data); free(h_centroids);
        return -5;
    }
    fread(h_centroids, sizeof(float), (size_t)k * dims, fc);
    fclose(fc);

    // Load labels
    int* h_labels = (int*)malloc(label_bytes);
    sprintf(filename, "%s_ivf_labels.bin", db_prefix);
    FILE* fl = fopen(filename, "rb");
    if (!fl) {
        free(h_data); free(h_centroids); free(h_labels);
        return -6;
    }
    fread(h_labels, sizeof(int), n_vectors, fl);
    fclose(fl);

    // Build offsets and ID map
    int* h_offsets = (int*)malloc(k * sizeof(int));
    int* h_counts = (int*)malloc(k * sizeof(int));
    memset(h_offsets, 0, k * sizeof(int));
    memset(h_counts, 0, k * sizeof(int));

    for (int i = 0; i < n_vectors; ++i) {
        int c = h_labels[i];
        if (c >= 0 && c < k) h_counts[c]++;
    }

    // Compute offsets
    int total = 0;
    for (int c = 0; c < k; ++c) {
        h_offsets[c] = total;
        total += h_counts[c];
    }

    // Save offsets
    struct ClusterOffset { int start_offset; int count; };
    ClusterOffset* h_cluster_offsets = (ClusterOffset*)malloc(k * sizeof(ClusterOffset));
    for (int c = 0; c < k; ++c) {
        h_cluster_offsets[c].start_offset = h_offsets[c];
        h_cluster_offsets[c].count = h_counts[c];
    }

    sprintf(filename, "%s_ivf_offsets.bin", db_prefix);
    FILE* fo = fopen(filename, "wb");
    if (!fo) {
        free(h_data); free(h_centroids); free(h_labels);
        free(h_offsets); free(h_counts); free(h_cluster_offsets);
        return -7;
    }
    fwrite(h_cluster_offsets, sizeof(ClusterOffset), k, fo);
    fclose(fo);

    // Build database (reorder vectors by cluster)
    float* h_database = (float*)malloc((size_t)total * dims * sizeof(float));
    int* h_id_map = (int*)malloc(total * sizeof(int));
    int* cluster_pos = (int*)calloc(k, sizeof(int));

    for (int i = 0; i < n_vectors; ++i) {
        int c = h_labels[i];
        if (c >= 0 && c < k) {
            int pos = h_offsets[c] + cluster_pos[c];
            memcpy(&h_database[(size_t)pos * dims], &h_data[(size_t)i * dims], dims * sizeof(float));
            h_id_map[pos] = i;  // Global ID is the original index
            cluster_pos[c]++;
        }
    }

    // Save database
    sprintf(filename, "%s_ivf_database.bin", db_prefix);
    FILE* fd = fopen(filename, "wb");
    if (!fd) {
        free(h_data); free(h_centroids); free(h_labels);
        free(h_offsets); free(h_counts); free(h_cluster_offsets);
        free(h_database); free(h_id_map); free(cluster_pos);
        return -8;
    }
    fwrite(h_database, sizeof(float), (size_t)total * dims, fd);
    fclose(fd);

    // Save ID map
    sprintf(filename, "%s_ivf_id_map.bin", db_prefix);
    FILE* fid = fopen(filename, "wb");
    if (fid) {
        fwrite(h_id_map, sizeof(int), total, fid);
        fclose(fid);
    }

    printf("[LocVec] Built IVF structure: %d clusters, %d vectors, %d dims\n", k, total, dims);

    free(h_data); free(h_centroids); free(h_labels);
    free(h_offsets); free(h_counts); free(h_cluster_offsets);
    free(h_database); free(h_id_map); free(cluster_pos);

    return 0;
}