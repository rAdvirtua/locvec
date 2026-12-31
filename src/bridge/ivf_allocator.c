#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int start_offset;
    int count;
} ClusterOffset;

int build_ivf_structure(int k_clusters, int dims, const char* db_prefix) {
    if (k_clusters <= 0 || dims <= 0 || !db_prefix) return -1;
    char filename[512];

    sprintf(filename, "%s_offline_embeddings.bin", db_prefix);
    FILE* f_data = fopen(filename, "rb");
    if (!f_data) return 1;

    fseek(f_data, 0, SEEK_END);
    long file_size = ftell(f_data);
    rewind(f_data);

    int n_vectors = (int)(file_size / (dims * sizeof(float)));
    if (n_vectors <= 0) { fclose(f_data); return 1; }

    float* raw_data = (float*)malloc((size_t)n_vectors * dims * sizeof(float));
    int* labels = (int*)malloc((size_t)n_vectors * sizeof(int));
    float* organized_data = (float*)malloc((size_t)n_vectors * dims * sizeof(float));
    int* write_pointers = (int*)malloc((size_t)k_clusters * sizeof(int));
    ClusterOffset* offsets = (ClusterOffset*)calloc((size_t)k_clusters, sizeof(ClusterOffset));
    int* original_ids = (int*)malloc((size_t)n_vectors * sizeof(int));

    if (!raw_data || !labels || !organized_data || !write_pointers || !offsets || !original_ids) {
        free(raw_data); free(labels); free(organized_data);
        free(write_pointers); free(offsets); free(original_ids);
        fclose(f_data);
        return 1;
    }

    sprintf(filename, "%s_ivf_labels.bin", db_prefix);
    FILE* f_labels = fopen(filename, "rb");
    if (!f_labels) {
        free(raw_data); free(labels); free(organized_data);
        free(write_pointers); free(offsets); free(original_ids);
        fclose(f_data);
        return 1;
    }

    fread(raw_data, sizeof(float), (size_t)n_vectors * dims, f_data);
    fread(labels, sizeof(int), (size_t)n_vectors, f_labels);
    fclose(f_data);
    fclose(f_labels);

    for (int i = 0; i < n_vectors; ++i) {
        if (labels[i] >= 0 && labels[i] < k_clusters) {
            offsets[labels[i]].count++;
        }
    }

    int current_offset = 0;
    for (int k = 0; k < k_clusters; ++k) {
        offsets[k].start_offset = current_offset;
        write_pointers[k] = current_offset;
        current_offset += offsets[k].count;
    }

    for (int i = 0; i < n_vectors; ++i) {
        int cluster = labels[i];
        if (cluster >= 0 && cluster < k_clusters) {
            int write_idx = write_pointers[cluster];
            original_ids[write_idx] = i;
            memcpy(&organized_data[(size_t)write_idx * dims], &raw_data[(size_t)i * dims], (size_t)dims * sizeof(float));
            write_pointers[cluster]++;
        }
    }

    sprintf(filename, "%s_ivf_database.bin", db_prefix);
    FILE* f_out_data = fopen(filename, "wb");
    sprintf(filename, "%s_ivf_offsets.bin", db_prefix);
    FILE* f_out_offsets = fopen(filename, "wb");
    sprintf(filename, "%s_ivf_id_map.bin", db_prefix);
    FILE* f_out_ids = fopen(filename, "wb");

    if (f_out_data && f_out_offsets && f_out_ids) {
        fwrite(organized_data, sizeof(float), (size_t)current_offset * dims, f_out_data);
        fwrite(offsets, sizeof(ClusterOffset), (size_t)k_clusters, f_out_offsets);
        fwrite(original_ids, sizeof(int), (size_t)current_offset, f_out_ids);
    }
    if (f_out_data) fclose(f_out_data);
    if (f_out_offsets) fclose(f_out_offsets);
    if (f_out_ids) fclose(f_out_ids);

    free(raw_data); free(labels); free(organized_data);
    free(write_pointers); free(offsets); free(original_ids);
    return 0;
}