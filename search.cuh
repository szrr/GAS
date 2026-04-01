#pragma once
#include <stdio.h>
#include <string.h>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <ctime>
#include <cstdlib>
#include <iomanip>
#include <sys/stat.h>
#include <vector>
#include <cuda_fp16.h>
#include "./common.h"
#include "./RVQ/RVQ.cuh"
#include "./graph/graph_index/kernel_populate_chunk_distances.cuh"
#include "./graph/graph_index/pq.cuh"

#include "./graph/graph_index/data.h"
#include "./graph/graph_index/nsw_graph_operations.cuh"
#include "./graph/graph_kernel_operation/bamWriteSSD.cuh"
#include "./graph/graph_kernel_operation/settings.cuh"
#include "./graph/graph_kernel_operation/structure_on_device.cuh"
#include "./graph/graph_kernel_operation/settings.cuh"
#include "./graph/graph_kernel_operation/cagra.cuh"
#include "blockSearch.cuh"

__global__ void debug_dump_logical_block(array_d_t<char>* ssd_data,
                                         size_t logical_block_id,
                                         int dim,
                                         int max_points_to_dump);

#define PREFETCH 0
#define READ_BY_FREQUENCY 0
#ifndef HNSW_ENTRY_POINT
#define HNSW_ENTRY_POINT 0
#endif
#define INIT_FRENQUENCY_BLOCK 0

#ifndef SEARCH_HOT_SPOT
#define SEARCH_HOT_SPOT 1
#endif

#ifndef ANNS_WRITE_SSD
#define ANNS_WRITE_SSD 0
#endif

#ifndef ANNS_ENABLE_SEARCH
#define ANNS_ENABLE_SEARCH 1
#endif

#ifndef ANNS_DEBUG_TRACE_QUERY_LIMIT
#define ANNS_DEBUG_TRACE_QUERY_LIMIT 0
#endif

__global__ void read_selected_pages(array_d_t<char> *ssd_data, size_t* page_ids, size_t num_pages) {
    // 每个线程处理一个页
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_pages) {
        size_t page_id = page_ids[idx];   // 获取要读取的页ID
        size_t offset = page_id * 4096;   // 计算偏移量
        char value = (*ssd_data)[offset];    // 读取第一个字节
    }
}

void printGpuMemoryUsage(string info) {
    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);

    std::cout << info <<" GPU memory usage: "
              << (total_mem - free_mem) / (1024.0 * 1024.0) << " MB used / "
              << total_mem / (1024.0 * 1024.0) << " MB total\n";
}

inline bool anns_file_exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

inline std::string anns_parent_dir(std::string path) {
    while (!path.empty() && path.back() == '/') {
        path.pop_back();
    }
    const size_t pos = path.find_last_of('/');
    if (pos == std::string::npos) {
        return ".";
    }
    if (pos == 0) {
        return "/";
    }
    return path.substr(0, pos);
}

inline bool anns_read_bvec_by_id(const std::string& path, int vec_id, int dim,
                                 std::vector<uint8_t>& out_vec) {
    if (vec_id < 0) {
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return false;
    }
    const std::streamoff record_bytes =
        static_cast<std::streamoff>(sizeof(int) + dim * sizeof(uint8_t));
    in.seekg(static_cast<std::streamoff>(vec_id) * record_bytes, std::ios::beg);
    int row_dim = 0;
    in.read(reinterpret_cast<char*>(&row_dim), sizeof(int));
    if (!in || row_dim != dim) {
        return false;
    }
    out_vec.resize(dim);
    in.read(reinterpret_cast<char*>(out_vec.data()), dim * sizeof(uint8_t));
    return static_cast<bool>(in);
}

template <typename T>
inline float anns_sq_l2_host(const T* query, const std::vector<uint8_t>& base_vec,
                             int dim) {
    float acc = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float diff =
            static_cast<float>(query[i]) - static_cast<float>(base_vec[i]);
        acc += diff * diff;
    }
    return acc;
}

inline std::string anns_resolve_starling_root(const std::string& base_path) {
    const char* env_root = std::getenv("ANNS_STARLING_ROOT");
    if (env_root != nullptr && env_root[0] != '\0') {
        return std::string(env_root);
    }

    std::string current = anns_parent_dir(base_path);
    for (int depth = 0; depth < 6; ++depth) {
        if (anns_file_exists(current + "/starlingIndex.bin") &&
            anns_file_exists(current + "/starlingBlockPrefix.bin") &&
            anns_file_exists(current + "/starlingResverIndex.bin")) {
            return current;
        }
        const std::string parent = anns_parent_dir(current);
        if (parent == current) {
            break;
        }
        current = parent;
    }

    std::cerr << "Failed to resolve Starling root from base_path=" << base_path
              << ". Set ANNS_STARLING_ROOT explicitly." << std::endl;
    exit(1);
}

inline void dump_hotspot_results_if_enabled(const char* dump_path,
                                            int batch_start,
                                            int current_batch_size,
                                            int num_of_topk,
                                            const int* results) {
    if (dump_path == nullptr || dump_path[0] == '\0' || results == nullptr) {
        return;
    }

    std::ofstream dump_file(dump_path, std::ios::app);
    if (!dump_file.is_open()) {
        std::cerr << "Failed to open hotspot result dump file: " << dump_path << std::endl;
        exit(1);
    }

    for (int i = 0; i < current_batch_size; ++i) {
        dump_file << (batch_start + i);
        const int* result_start = results + i * num_of_topk;
        for (int j = 0; j < num_of_topk; ++j) {
            dump_file << ' ' << result_start[j];
        }
        dump_file << '\n';
    }
}

inline bool anns_random_entry_point_enabled() {
#if HNSW_ENTRY_POINT
    const char* env = std::getenv("ANNS_RANDOM_ENTRY_POINT");
    return env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
#else
    return false;
#endif
}

__device__ __forceinline__ unsigned long long
anns_random_entry_mix64(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__global__ void anns_fill_random_entry_points_kernel(int* d_cache_result,
                                                     int num_of_query_points,
                                                     int num_of_cache_results,
                                                     int total_num_of_points) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total_slots =
        size_t(num_of_query_points) * size_t(num_of_cache_results);
    if (idx >= total_slots) {
        return;
    }

    const unsigned long long query_id = idx / size_t(num_of_cache_results);
    const unsigned long long slot_id = idx % size_t(num_of_cache_results);
    unsigned long long seed =
        0x9e3779b97f4a7c15ULL * (query_id + 1ULL) ^
        0xbf58476d1ce4e5b9ULL * (slot_id + 1ULL) ^
        0x94d049bb133111ebULL;
    seed = anns_random_entry_mix64(seed);
    const unsigned long long total_points =
        static_cast<unsigned long long>(total_num_of_points);
    d_cache_result[idx] = static_cast<int>(seed % total_points);
}

struct SearchPersistentResources {
    size_t page_size = PAGE_SIZE_4K;
    size_t element_size = 0;
    size_t num_elements_per_block = 0;
    int length_of_block = 0;
    size_t num_of_blocks = 0;
    std::string starling_root;
    int* h_starling_resver_index = nullptr;
    int* d_starling_resver_index = nullptr;
    int* d_starling_index = nullptr;
    int* d_block_prefix = nullptr;
    int* d_num_of_block_accesses = nullptr;
    PQ* pq_index = nullptr;
    float* d_centroid = nullptr;
    uint32_t* d_chunk_offsets = nullptr;
    uint8_t* d_pq_data = nullptr;
    float* d_pq_tables = nullptr;
    float* d_page_min_error = nullptr;
    __half* d_vertex_fp16_error = nullptr;
    float* d_cache_data = nullptr;
    int* d_cache_graph = nullptr;
    int* d_cache_tags = nullptr;
    int num_of_cache_points = 0;
    int degree_of_cache_point = 0;
    int cache_offset_shift = 0;
    int num_of_cache_results = 1;
    int num_of_cache_candidates = 1;
    bool initialized = false;
};

struct HotspotAggregateMetrics {
    double total_elapsed_ms = 0.0;
    long long total_queries = 0;
    long long total_correct = 0;
    long long total_truth = 0;
};

template <typename T>
void ensure_search_persistent_resources(SearchPersistentResources& resources,
                                        const std::string& base_path,
                                        int total_num_of_points,
                                        int dim_of_point,
                                        int num_of_neighbors) {
    if (resources.initialized) {
        return;
    }

    resources.element_size =
        dim_of_point * sizeof(T) + (num_of_neighbors + 1) * sizeof(int);
    resources.num_elements_per_block =
        resources.page_size / resources.element_size;
    resources.length_of_block = pow(
        2.0, ceil(log(int(resources.num_elements_per_block)) / log(2)));
    resources.num_of_blocks = ceil(
        size_t(total_num_of_points) / resources.num_elements_per_block);

    resources.starling_root = anns_resolve_starling_root(base_path);

    {
        std::ifstream in(resources.starling_root + "/starlingIndex.bin",
                         std::ios::binary);
        int* starling_index = new int[total_num_of_points];
        in.read(reinterpret_cast<char*>(starling_index),
                size_t(total_num_of_points) * sizeof(int));
        in.close();
        cudaMalloc(&resources.d_starling_index,
                   size_t(total_num_of_points) * sizeof(int));
        cudaMemcpy(resources.d_starling_index, starling_index,
                   size_t(total_num_of_points) * sizeof(int),
                   cudaMemcpyHostToDevice);
        delete[] starling_index;
    }

    {
        std::ifstream block_in(resources.starling_root + "/starlingBlockPrefix.bin",
                               std::ios::binary);
        int* block_prefix = new int[resources.num_of_blocks + 1];
        block_in.read(reinterpret_cast<char*>(block_prefix),
                      size_t(resources.num_of_blocks + 1) * sizeof(int));
        block_in.close();
        cudaMalloc(&resources.d_block_prefix,
                   size_t(resources.num_of_blocks + 1) * sizeof(int));
        cudaMemcpy(resources.d_block_prefix, block_prefix,
                   size_t(resources.num_of_blocks + 1) * sizeof(int),
                   cudaMemcpyHostToDevice);
        delete[] block_prefix;
    }

    cudaMalloc(&resources.d_num_of_block_accesses,
               size_t(resources.num_of_blocks) * sizeof(int));
    cudaMemset(resources.d_num_of_block_accesses, 0,
               size_t(resources.num_of_blocks) * sizeof(int));

    {
        std::ifstream resver_in(resources.starling_root + "/starlingResverIndex.bin",
                                std::ios::binary);
        cudaMallocHost(&resources.h_starling_resver_index,
                       size_t(total_num_of_points) * sizeof(int));
        resver_in.read(reinterpret_cast<char*>(resources.h_starling_resver_index),
                       size_t(total_num_of_points) * sizeof(int));
        resver_in.close();
        cudaHostGetDevicePointer(
            reinterpret_cast<void**>(&resources.d_starling_resver_index),
            resources.h_starling_resver_index, 0);
    }

    printGpuMemoryUsage("After load_gmt_page_tables");

    resources.pq_index = new PQ();
    const std::string pq_pivots = resources.starling_root + "/_pq_pivots.bin";
    const std::string pq_compressed = resources.starling_root + "/_pq_compressed.bin";
    resources.pq_index->load_from_separate_paths(pq_pivots.c_str(),
                                                 pq_compressed.c_str());

    cudaMalloc(&resources.d_centroid,
               resources.pq_index->ndims * sizeof(float));
    cudaMemcpy(resources.d_centroid, resources.pq_index->centroid,
               resources.pq_index->ndims * sizeof(float),
               cudaMemcpyHostToDevice);

    cudaMalloc(&resources.d_chunk_offsets,
               (resources.pq_index->num_of_chunks + 1) * sizeof(uint32_t));
    cudaMemcpy(resources.d_chunk_offsets, resources.pq_index->chunk_offsets,
               (resources.pq_index->num_of_chunks + 1) * sizeof(uint32_t),
               cudaMemcpyHostToDevice);

    cudaMalloc(&resources.d_pq_data,
               uint64_t(total_num_of_points) * resources.pq_index->num_of_chunks *
                   sizeof(uint8_t));
    cudaMemcpy(resources.d_pq_data, resources.pq_index->data,
               uint64_t(total_num_of_points) * resources.pq_index->num_of_chunks *
                   sizeof(uint8_t),
               cudaMemcpyHostToDevice);

    cudaMalloc(&resources.d_pq_tables,
               NUM_PQ_CENTROIDS * resources.pq_index->ndims * sizeof(float));
    cudaMemcpy(resources.d_pq_tables, resources.pq_index->tables_tr,
               NUM_PQ_CENTROIDS * resources.pq_index->ndims * sizeof(float),
               cudaMemcpyHostToDevice);

    printGpuMemoryUsage("After load_pq_index");

#if ANNS_PREIO_USE_PAGE_MIN_ERROR
    {
        const std::string page_error_path =
            resources.starling_root + "/pq_page_min_error.bin";
        if (!anns_file_exists(page_error_path)) {
            std::cerr << "Missing per-page PQ error file: " << page_error_path
                      << std::endl;
            exit(1);
        }
        std::ifstream error_in(page_error_path, std::ios::binary | std::ios::ate);
        const std::streamsize error_bytes = error_in.tellg();
        const std::streamsize expected_bytes =
            static_cast<std::streamsize>(resources.num_of_blocks * sizeof(float));
        if (error_bytes < expected_bytes) {
            std::cerr << "Per-page PQ error file too small. expected_bytes="
                      << expected_bytes << " actual_bytes=" << error_bytes
                      << " path=" << page_error_path << std::endl;
            exit(1);
        }
        error_in.seekg(0, std::ios::beg);
        std::vector<float> h_page_min_error(resources.num_of_blocks);
        error_in.read(reinterpret_cast<char*>(h_page_min_error.data()), expected_bytes);
        error_in.close();
        cudaMalloc(&resources.d_page_min_error,
                   resources.num_of_blocks * sizeof(float));
        cudaMemcpy(resources.d_page_min_error, h_page_min_error.data(),
                   resources.num_of_blocks * sizeof(float),
                   cudaMemcpyHostToDevice);
    }
#endif

#if ANNS_PREIO_USE_VERTEX_FP16_ERROR
    {
        const std::string vertex_error_path =
            resources.starling_root + "/pq_vertex_fp16_error.bin";
        if (!anns_file_exists(vertex_error_path)) {
            std::cerr << "Missing per-vertex fp16 PQ error file: "
                      << vertex_error_path << std::endl;
            exit(1);
        }
        std::ifstream error_in(vertex_error_path,
                               std::ios::binary | std::ios::ate);
        const std::streamsize error_bytes = error_in.tellg();
        const std::streamsize expected_bytes =
            static_cast<std::streamsize>(total_num_of_points * sizeof(uint16_t));
        if (error_bytes < expected_bytes) {
            std::cerr << "Per-vertex fp16 PQ error file too small. expected_bytes="
                      << expected_bytes << " actual_bytes=" << error_bytes
                      << " path=" << vertex_error_path << std::endl;
            exit(1);
        }
        error_in.seekg(0, std::ios::beg);
        cudaMalloc(&resources.d_vertex_fp16_error,
                   size_t(total_num_of_points) * sizeof(__half));
        const size_t chunk_bytes = size_t(64) * 1024 * 1024;
        std::vector<uint16_t> h_chunk(chunk_bytes / sizeof(uint16_t));
        size_t copied_bytes = 0;
        while (copied_bytes < size_t(expected_bytes)) {
            const size_t remaining = size_t(expected_bytes) - copied_bytes;
            const size_t to_read = std::min(remaining, chunk_bytes);
            error_in.read(reinterpret_cast<char*>(h_chunk.data()), to_read);
            if (size_t(error_in.gcount()) != to_read) {
                std::cerr << "Short read while loading per-vertex fp16 PQ error file: "
                          << vertex_error_path << std::endl;
                exit(1);
            }
            cudaMemcpy(reinterpret_cast<char*>(resources.d_vertex_fp16_error) +
                           copied_bytes,
                       h_chunk.data(), to_read, cudaMemcpyHostToDevice);
            copied_bytes += to_read;
        }
        error_in.close();
    }
#endif

    CUDA_SYNC_CHECK();
    resources.initialized = true;
}

inline void ensure_hnsw_entry_resources(SearchPersistentResources& resources,
                                        const std::string& graph_path) {
    if (resources.d_cache_data != nullptr && resources.d_cache_graph != nullptr &&
        resources.d_cache_tags != nullptr) {
        return;
    }

    const std::string data_path = graph_path + ".data";
    const std::string tags_path = graph_path + ".tags";
    float* h_cache_data = nullptr;
    int* h_cache_graph = nullptr;
    int* h_cache_tags = nullptr;
    load_vamana_graph(data_path, graph_path, tags_path, h_cache_data, h_cache_graph,
                      h_cache_tags, resources.num_of_cache_points,
                      resources.degree_of_cache_point);
    resources.cache_offset_shift = static_cast<int>(
        ceil(log(resources.degree_of_cache_point) / log(2)));
    cudaMalloc(&resources.d_cache_data,
               size_t(resources.num_of_cache_points) * ANNS_SEARCH_DIM *
                   sizeof(float));
    cudaMemcpy(resources.d_cache_data, h_cache_data,
               size_t(resources.num_of_cache_points) * ANNS_SEARCH_DIM *
                   sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMalloc(&resources.d_cache_graph,
               size_t(resources.num_of_cache_points) *
                   size_t(resources.degree_of_cache_point) * sizeof(int));
    cudaMemcpy(resources.d_cache_graph, h_cache_graph,
               size_t(resources.num_of_cache_points) *
                   size_t(resources.degree_of_cache_point) * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&resources.d_cache_tags,
               size_t(resources.num_of_cache_points) * sizeof(int));
    cudaMemcpy(resources.d_cache_tags, h_cache_tags,
               size_t(resources.num_of_cache_points) * sizeof(int),
               cudaMemcpyHostToDevice);
    delete[] h_cache_data;
    delete[] h_cache_graph;
    delete[] h_cache_tags;
}

inline void destroy_search_persistent_resources(
    SearchPersistentResources& resources) {
    if (resources.d_starling_index != nullptr) {
        cudaFree(resources.d_starling_index);
        resources.d_starling_index = nullptr;
    }
    if (resources.d_block_prefix != nullptr) {
        cudaFree(resources.d_block_prefix);
        resources.d_block_prefix = nullptr;
    }
    if (resources.d_num_of_block_accesses != nullptr) {
        cudaFree(resources.d_num_of_block_accesses);
        resources.d_num_of_block_accesses = nullptr;
    }
    if (resources.d_centroid != nullptr) {
        cudaFree(resources.d_centroid);
        resources.d_centroid = nullptr;
    }
    if (resources.d_chunk_offsets != nullptr) {
        cudaFree(resources.d_chunk_offsets);
        resources.d_chunk_offsets = nullptr;
    }
    if (resources.d_pq_data != nullptr) {
        cudaFree(resources.d_pq_data);
        resources.d_pq_data = nullptr;
    }
    if (resources.d_pq_tables != nullptr) {
        cudaFree(resources.d_pq_tables);
        resources.d_pq_tables = nullptr;
    }
    if (resources.d_page_min_error != nullptr) {
        cudaFree(resources.d_page_min_error);
        resources.d_page_min_error = nullptr;
    }
    if (resources.d_vertex_fp16_error != nullptr) {
        cudaFree(resources.d_vertex_fp16_error);
        resources.d_vertex_fp16_error = nullptr;
    }
    if (resources.h_starling_resver_index != nullptr) {
        cudaFreeHost(resources.h_starling_resver_index);
    }
    resources.h_starling_resver_index = nullptr;
    resources.d_starling_resver_index = nullptr;
    delete resources.pq_index;
    resources.pq_index = nullptr;
    resources.starling_root.clear();
    resources.initialized = false;
}

template <typename T = float>
void read_query(string query_path, T* &query, int& num_of_query){
    ifstream in_descriptor(query_path, std::ios::binary);
        
    if (!in_descriptor.is_open()) {
        cout<<"Cant open the query file!"<<endl;
        exit(1);
    }
    
    in_descriptor.read((char*)&num_of_query, 4);
    int dim;
    in_descriptor.read((char*)&dim, 4);
    
    cout<<"Query dim: "<<dim<<" Query number: "<<num_of_query<<endl;
    query = new T[size_t(dim) * size_t(num_of_query)];
    in_descriptor.read((char*)(query), size_t(dim) * size_t(num_of_query) * sizeof(T));

    in_descriptor.close();
}
template <typename T = float>
void ssdSearch(string base_path, string query_path, string graph_path, string Centroids_path, int num_of_candidates, int search_width, int num_of_topk, int num_of_points, int dim_of_points, 
               int degree_of_graph, int numCoarseCentroids, int numFineCentroids, page_cache_t &h_pc, page_cache_d_t *&d_pc, int* &results, int &num_of_query,
               Settings settings, uint64_t pc_pages, std::vector<Controller *> ctrls, string hotspot_query_path,
               float runtime_delta_pq, float runtime_delta_exact){

    size_t elementSize = dim_of_points * sizeof(T) + degree_of_graph * sizeof(int) + sizeof(int);
    size_t numElementsPerBlock = settings.pageSize / elementSize;
    size_t remainingSpace = settings.pageSize - numElementsPerBlock * elementSize;
    size_t data_pages = (num_of_points + numElementsPerBlock - 1) / numElementsPerBlock;
    size_t totalSize = settings.pageSize * data_pages;
    size_t num_of_data_elements = totalSize / sizeof(char);

#if ANNS_WRITE_SSD
    std::cout << "[ANNS] Writing base index to SSD via backend runtime from: " << base_path << std::endl;
    writeArray2Disk<char>(base_path, num_of_data_elements, 0, h_pc, d_pc, settings);
    CUDA_SYNC_CHECK();
    std::cout << "[ANNS] writeArray2Disk completed." << std::endl;
#if !ANNS_ENABLE_SEARCH
    num_of_query = 0;
    results = nullptr;
    return;
#endif
#endif

    range_t<char> *data_range = new range_t<char>(
        (uint64_t)0, num_of_data_elements, 0, data_pages,
        (uint64_t)0, settings.pageSize, &h_pc, settings.cudaDevice);

    std::vector<range_t<char> *> vec_datarange(1);

    vec_datarange[0] = data_range;

    #if USE_HOST_CACHE
    array_t<char> *d_data_array = new array_t<char>(num_of_data_elements, 0, vec_datarange, settings.cudaDevice,0); /*, 0);*/
    #else
    array_t<char> *d_data_array = new array_t<char>(num_of_data_elements, 0, vec_datarange, settings.cudaDevice);
    #endif

    const char* debug_dump_block_env = std::getenv("ANNS_DEBUG_DUMP_BLOCK");
    if (debug_dump_block_env != nullptr && debug_dump_block_env[0] != '\0') {
        const size_t logical_block_id =
            static_cast<size_t>(std::strtoull(debug_dump_block_env, nullptr, 10));
        const char* debug_dump_points_env =
            std::getenv("ANNS_DEBUG_DUMP_BLOCK_POINTS");
        int points_to_dump = 5;
        if (debug_dump_points_env != nullptr && debug_dump_points_env[0] != '\0') {
            points_to_dump = std::max(1, atoi(debug_dump_points_env));
        }
        std::cout << "[ANNS] Debug-dumping logical block " << logical_block_id
                  << " from SSD view before search." << std::endl;
        debug_dump_logical_block<<<1, 1>>>(d_data_array->d_array_ptr, logical_block_id,
                                           dim_of_points, points_to_dump);
        CUDA_SYNC_CHECK();
        num_of_query = 0;
        results = nullptr;
        return;
    }

    #if USE_HOST_CACHE
    uint64_t pc_page_size = settings.pageSize; 
    uint64_t n_pages = pc_pages;
    uint64_t total_size = (size_t)1024 * (size_t)1024 * (size_t)1024 * (size_t)1;
    // uint64_t total_size = (size_t)1024 * (size_t)1024 * (size_t)1024 * (size_t)64;
    // HostCache* host_cache = createHostCache(ctrls[0], (size_t)10 * n_pages * pc_page_size);
    HostCache* host_cache = createHostCache(ctrls[0], total_size);
    uint64_t offset = 0;
    host_cache->registerRangesLBA(offset/512); offset += total_size / 4;
    host_cache->registerRangesLBA(offset/512); offset += total_size / 4;
    host_cache->registerRangesLBA(offset/512); offset += total_size / 4;
    host_cache->registerRangesLBA(offset/512); offset += total_size / 4;
    // host_cache->registerRangesLBA(offset/512); offset += n_pages*pc_page_size;
    // host_cache->registerRangesLBA(offset/512); offset += n_pages*pc_page_size;
    // host_cache->registerRangesLBA(offset/512); offset += n_pages*pc_page_size;
    // host_cache->registerRangesLBA(offset/512); offset += n_pages*pc_page_size;
    // host_cache->registerRangesLBA(offset/512); offset += n_pages*pc_page_size;
    // host_cache->registerRangesLBA(offset/512); offset += n_pages*pc_page_size;
    #if HOT_SPOT_OPT
    h_pc.add_host_cache(host_cache);
    #endif
    #endif

    printGpuMemoryUsage("After BaM/GMT allocate");
    
    // printGpuMemoryUsage("0.1");

#if PREFETCH
    // size_t total_pages = (size_t)HOST_MEM_SIZE / (size_t)PAGE_SIZE_4K;
    size_t total_pages = HOST_MEM_NUM_PAGES;
    // total_pages = total_pages * 3 / 4;
    printf("需要读取的页数: %zu\n", total_pages);
    const std::string prefetch_file =
        anns_env_or_default("ANNS_PREFETCH_BLOCK_ACCESS_FILE", "");
    FILE* file = nullptr;
    if (!prefetch_file.empty()) {
        file = fopen(prefetch_file.c_str(), "r");
    }
    if (!file) {
        perror("无法打开文件");
    }
    
    // 分配内存存储块ID
    size_t* page_ids = (size_t*)malloc(total_pages * sizeof(size_t));
    if (!page_ids) {
        perror("内存分配失败");
        fclose(file);
    }
    
#if READ_BY_FREQUENCY
    // 读取文件
    size_t count = 0;
    char line[256];
    while (fgets(line, sizeof(line), file) && count < total_pages) {
        size_t block_id;
        int accesses;
        if (sscanf(line, "%zu,%d", &block_id, &accesses) == 2) {
            page_ids[count++] = block_id;
	}
}

	    fclose(file);
    printf("实际读取的页数: %zu\n", count);
#else
    // 直接生成连续的页ID序列 (0 到 total_pages-1)
    for (size_t i = 0; i < total_pages; i++) {
        page_ids[i] = i;  // 按顺序填充ID
    }
    size_t count = total_pages;
    printf("实际读取的页数: %zu\n", count);
#endif

    // 设备内存指针
    size_t* d_page_ids = NULL;
    // 分配设备内存
    cudaMalloc((void**)&d_page_ids, count * sizeof(size_t));
    // 拷贝页ID到设备
    cudaMemcpy(d_page_ids, page_ids, count * sizeof(size_t), cudaMemcpyHostToDevice);
    // 配置内核参数
    const int blockSize = 1;
    const int gridSize = (count + blockSize - 1) / blockSize;
    printf("启动内核: grid=%d blocks, %d threads/block\n", gridSize, blockSize);
    
    // 执行内核
    for (int i = 0; i < 3; i++) {
        read_selected_pages<<<gridSize, blockSize, 0, stream_mngr->kernel_stream>>>(d_data_array->d_array_ptr, d_page_ids, count);
        CUDA_SYNC_CHECK();
        printf("==========================[iteration %d]=================================\n", i);
    }

    CUDA_SYNC_CHECK();
    cudaFree(d_page_ids);
    free(page_ids);
#endif


    Timer* graphSearch = new Timer[4];
    graphSearch[0].Start();
    T* query_points;
    read_query<T>(query_path, query_points, num_of_query);
    T *d_queries;
    cudaMalloc((void **)&d_queries, sizeof(T) * num_of_query * dim_of_points);
    cudaMemcpy(d_queries, query_points, sizeof(T) * num_of_query * dim_of_points, cudaMemcpyHostToDevice);
    CUDA_SYNC_CHECK();
    cout << "Load query done" << endl;
    graphSearch[0].Stop();
    
    SearchPersistentResources persistent_resources;
    ensure_search_persistent_resources<T>(persistent_resources, base_path, num_of_points,
                                          dim_of_points, degree_of_graph);
    printGpuMemoryUsage("After persistent_resources_ready");
    RVQ* rvq = nullptr;
    GPUIndex* d_rvq_index = nullptr;
#if !HNSW_ENTRY_POINT
    rvq = new RVQ(dim_of_points, numCoarseCentroids, numFineCentroids);
    rvq->load(Centroids_path);
    printGpuMemoryUsage("After hybrid_load");
    cout << "Load rvq centroids done" << endl;

    d_rvq_index = new GPUIndex;
    rvq->copyIndexToGPU(d_rvq_index);
    printGpuMemoryUsage("After copyIndexToGPU");
    cout << "Load rvq index done" << endl;
#else
    if (anns_random_entry_point_enabled()) {
        persistent_resources.num_of_cache_results = 16;
        persistent_resources.num_of_cache_candidates = 16;
        cout << "Use random entry points instead of HNSW graph" << endl;
    } else {
        ensure_hnsw_entry_resources(persistent_resources, graph_path);
        printGpuMemoryUsage("After load_vamana_graph");
        cout << "Load HNSW entry graph done" << endl;
    }
#endif

    // Timer rvqSearch;
    // rvqSearch.Start();
    // int* d_enter_cluster;
    // cudaMalloc((void**)&d_enter_cluster, num_of_query * sizeof(int));
    // rvq->search<T>(d_queries, num_of_query, d_enter_cluster, rvq->d_index_->sizes);
    // rvqSearch.Stop();
    // printGpuMemoryUsage("After rvq->search");

    // cudaMallocHost(&results, sizeof(int) * num_of_query * num_of_topk);
    // int num_of_explored_points = num_of_candidates;
    // num_of_candidates = pow(2.0, ceil(log(num_of_candidates) / log(2)));
    // cout << "Parameters:" << endl;
    // cout << "           the number of topk = " << num_of_topk << endl;
    // cout << "           e = " << num_of_candidates << endl << endl;
    // Search(d_data_array, d_queries, results, num_of_query, num_of_points, 
    //     dim_of_points, degree_of_graph, num_of_topk, num_of_candidates, num_of_explored_points, 
    //     d_enter_cluster, d_rvq_index, graphSearch, search_width, rvq);
    // CUDA_SYNC_CHECK();
    // std::cout<<"Find enter points time: "<<rvqSearch.DurationInMilliseconds()<<" ms"<<std::endl;
    // std::cout<<"Transfer data time: "<<graphSearch[0].DurationInMilliseconds() + graphSearch[1].DurationInMilliseconds() + graphSearch[3].DurationInMilliseconds()<<" ms"<<std::endl;
    // //std::cout<<"Transfer enter points time: "<<graphSearch[1].DurationInMilliseconds()<<" ms"<<std::endl;
    // // std::cout<<"Search time: "<<graphSearch[2].DurationInMilliseconds()<<" ms"<<std::endl;
    // std::cout<<"QPS without RVQ: "<<int64_t(double(num_of_query)/((graphSearch[0].DurationInMilliseconds() 
    //                                                             + graphSearch[1].DurationInMilliseconds()
    //                                                             + graphSearch[2].DurationInMilliseconds() 
    //                                                             + graphSearch[3].DurationInMilliseconds())/1000))<<std::endl;

    // std::cout<<"QPS without Transfer: "<<int64_t(double(num_of_query)/((rvqSearch.DurationInMilliseconds() + graphSearch[2].DurationInMilliseconds())/1000))<<std::endl;

    // std::cout<<"QPS: "<<int64_t(double(num_of_query)/((rvqSearch.DurationInMilliseconds()+graphSearch[0].DurationInMilliseconds() + 
    // graphSearch[1].DurationInMilliseconds() + graphSearch[2].DurationInMilliseconds() + graphSearch[3].DurationInMilliseconds())/1000))<<std::endl;
    
    // d_data_array->print_reset_stats();
    
	// cudaFree(d_enter_cluster);
	// cudaFree(d_queries);

#if ANNS_ENABLE_SEARCH && SEARCH_HOT_SPOT
    ensure_search_persistent_resources<T>(persistent_resources, base_path, num_of_points,
                                          dim_of_points, degree_of_graph);
    printGpuMemoryUsage("After persistent_resources_ready");
    const char* result_dump_path = std::getenv("ANNS_RESULT_DUMP");
    const char* debug_batch_ptrs = std::getenv("ANNS_DEBUG_BATCH_PTRS");
    if (result_dump_path != nullptr && result_dump_path[0] != '\0') {
        std::ofstream reset_dump(result_dump_path, std::ios::trunc);
        if (!reset_dump.is_open()) {
            std::cerr << "Failed to initialize hotspot result dump file: "
                      << result_dump_path << std::endl;
            exit(1);
        }
    }
    std::ifstream query_file(hotspot_query_path, std::ios::binary);

    if (!query_file.is_open()) {
        std::cerr << "Error opening query file!" << std::endl;
        exit(1);
    }
    query_file.seekg(0, std::ios::end);
    const std::streamoff query_bytes = query_file.tellg();
    query_file.seekg(0, std::ios::beg);
    const std::streamoff query_stride_bytes =
        static_cast<std::streamoff>(dim_of_points) * sizeof(T);
    if (query_stride_bytes <= 0 || query_bytes <= 0 || (query_bytes % query_stride_bytes) != 0) {
        std::cerr << "Hotspot query file size is invalid. actual=" << query_bytes
                  << " stride=" << query_stride_bytes
                  << " dim_of_points=" << dim_of_points << std::endl;
        exit(1);
    }
    const int TOTAL_QUERIES = static_cast<int>(query_bytes / query_stride_bytes);
    const std::streamoff expected_query_bytes =
        static_cast<std::streamoff>(TOTAL_QUERIES) * query_stride_bytes;
    std::vector<T> all_queries(TOTAL_QUERIES * dim_of_points);
    query_file.read(reinterpret_cast<char*>(all_queries.data()), expected_query_bytes);
    if (!query_file) {
        std::cerr << "Failed to read hotspot query file completely. expected="
                  << expected_query_bytes << " bytes" << std::endl;
        exit(1);
    }
    query_file.close();
    std::cout << "Hotspot query file inferred queries: " << TOTAL_QUERIES
              << " from " << query_bytes << " bytes" << std::endl;
    if (debug_batch_ptrs != nullptr && debug_batch_ptrs[0] != '\0') {
        std::cout << "[ANNS_DEBUG_BATCH_PTRS] all_queries.data()=" << (const void*)all_queries.data()
                  << " total_queries=" << TOTAL_QUERIES << " dim=" << dim_of_points << std::endl;
    }
    
    const char* hotspot_gt_path = std::getenv("ANNS_HOTSPOT_GT_PATH");
    const char* skip_hotspot_gt_env = std::getenv("ANNS_HOTSPOT_SKIP_GT");
    const bool skip_hotspot_gt = (skip_hotspot_gt_env != nullptr && skip_hotspot_gt_env[0] != '\0' &&
                                  std::string(skip_hotspot_gt_env) != "0");
    std::vector<std::vector<int>> groundtruth_hotspot;
    int hotspot_groundtruth_k = 0;
    if (!skip_hotspot_gt) {
        if (hotspot_gt_path == nullptr || hotspot_gt_path[0] == '\0') {
            std::cerr << "ANNS_HOTSPOT_GT_PATH is required unless ANNS_HOTSPOT_SKIP_GT=1" << std::endl;
            exit(1);
        }
        std::ifstream gt_file(hotspot_gt_path, std::ios::binary);
        if (!gt_file.is_open()) {
            std::cerr << "Error opening hotspot groundtruth file: " << hotspot_gt_path << std::endl;
            exit(1);
        }
        gt_file.read(reinterpret_cast<char*>(&hotspot_groundtruth_k), sizeof(int));
        gt_file.seekg(0, std::ios::end);
        const std::streamoff gt_bytes = gt_file.tellg();
        gt_file.seekg(0, std::ios::beg);
        const std::streamoff gt_row_bytes =
            static_cast<std::streamoff>(hotspot_groundtruth_k + 1) * sizeof(int);
        const std::streamoff gt_rows = gt_bytes / gt_row_bytes;
        if (gt_rows < TOTAL_QUERIES) {
            std::cerr << "Hotspot groundtruth file has fewer rows than expected. rows="
                      << gt_rows << " expected=" << TOTAL_QUERIES << std::endl;
            exit(1);
        }
        std::vector<int> gt_full_data(TOTAL_QUERIES * (hotspot_groundtruth_k + 1));
        gt_file.read(reinterpret_cast<char*>(gt_full_data.data()),
                     TOTAL_QUERIES * (hotspot_groundtruth_k + 1) * sizeof(int));
        gt_file.close();
        groundtruth_hotspot.resize(TOTAL_QUERIES);
        for (int i = 0; i < TOTAL_QUERIES; ++i) {
            int* start_ptr =
                gt_full_data.data() + i * (hotspot_groundtruth_k + 1) + 1;
            groundtruth_hotspot[i] = std::vector<int>(
                start_ptr, start_ptr + hotspot_groundtruth_k);
        }
    }

    const int BATCH_SIZE = 10000;
    std::vector<int> batch_results(BATCH_SIZE * num_of_topk); // 存储批次搜索结果
    std::vector<double> batch_recalls;
    HotspotAggregateMetrics hotspot_metrics;
    int iter = 0;

    for(int l = 0; l < 1; l++){
        for (int batch_start = 0; batch_start < TOTAL_QUERIES; batch_start += BATCH_SIZE) {
            int current_batch_size = std::min(BATCH_SIZE, TOTAL_QUERIES - batch_start);
            
            // 获取当前批次的查询数据
            T* batch_queries = all_queries.data() + static_cast<size_t>(batch_start) * dim_of_points;
            if (debug_batch_ptrs != nullptr && debug_batch_ptrs[0] != '\0' && batch_start >= 90000) {
                std::cout << "[ANNS_DEBUG_BATCH_PTRS] batch_start=" << batch_start
                          << " current_batch_size=" << current_batch_size
                          << " batch_queries=" << (const void*)batch_queries << std::endl;
            }
            Timer* graphSearch = new Timer[4];
            graphSearch[0].Start();
            T *d_queries;
            cudaMalloc(&d_queries, current_batch_size * dim_of_points * sizeof(T));
            cudaMemcpy(d_queries, batch_queries, current_batch_size * dim_of_points * sizeof(T), cudaMemcpyHostToDevice);
            cout << "Load query done" << endl;
            CUDA_SYNC_CHECK();
            graphSearch[0].Stop();
          
            Timer entrySearch;
            entrySearch.Start();
            int* d_enter_cluster = nullptr;
#if !HNSW_ENTRY_POINT
            cudaMalloc((void**)&d_enter_cluster, current_batch_size * sizeof(int));
            rvq->search<T>(d_queries, current_batch_size, d_enter_cluster, rvq->d_index_->sizes);
            CUDA_SYNC_CHECK();
            printGpuMemoryUsage("After rvq->search");
#endif
            entrySearch.Stop();
            cudaMallocHost(&results, sizeof(int) * current_batch_size * num_of_topk);
            int num_of_explored_points = num_of_candidates;
            const int effective_num_of_candidates =
                pow(2.0, ceil(log(num_of_candidates) / log(2)));
            cout << "Parameters:" << endl;
            cout << "           the number of topk = " << num_of_topk << endl;
            cout << "           e = " << effective_num_of_candidates << endl << endl;
            Search(d_data_array, d_queries, results, current_batch_size, num_of_points, 
                dim_of_points, degree_of_graph, num_of_topk, effective_num_of_candidates, num_of_explored_points, 
                d_enter_cluster, d_rvq_index, graphSearch, search_width, rvq, persistent_resources,
                runtime_delta_pq, runtime_delta_exact);
            CUDA_SYNC_CHECK();
            std::cout<<"Find enter points time: "<<entrySearch.DurationInMilliseconds()<<" ms"<<std::endl;
            std::cout<<"Transfer data time: "<<graphSearch[0].DurationInMilliseconds() + graphSearch[1].DurationInMilliseconds() + graphSearch[3].DurationInMilliseconds()<<" ms"<<std::endl;
            //std::cout<<"Transfer enter points time: "<<graphSearch[1].DurationInMilliseconds()<<" ms"<<std::endl;
            // std::cout<<"Search time: "<<graphSearch[2].DurationInMilliseconds()<<" ms"<<std::endl;
            std::cout<<"QPS without RVQ: "<<int64_t(double(current_batch_size)/((graphSearch[0].DurationInMilliseconds() 
                                                                        + graphSearch[1].DurationInMilliseconds()
                                                                        + graphSearch[2].DurationInMilliseconds() 
                                                                        + graphSearch[3].DurationInMilliseconds())/1000))<<std::endl;

            std::cout<<"QPS without Transfer: "<<int64_t(double(current_batch_size)/((entrySearch.DurationInMilliseconds() + graphSearch[2].DurationInMilliseconds())/1000))<<std::endl;

            std::cout<<"QPS: "<<int64_t(double(current_batch_size)/((entrySearch.DurationInMilliseconds()+graphSearch[0].DurationInMilliseconds() + 
            graphSearch[1].DurationInMilliseconds() + graphSearch[2].DurationInMilliseconds() + graphSearch[3].DurationInMilliseconds())/1000))<<std::endl;
            
            // d_data_array->print_reset_stats();
            #if USE_HOST_CACHE && HOT_SPOT_OPT
            h_pc.print_and_reset_round_stats();
            #endif
            #if USE_HOST_CACHE && !HOT_SPOT_OPT
            host_cache->resetFetches();
            d_data_array->print_reset_stats();
            #endif

            #if USE_HOST_CACHE && HOT_SPOT_OPT
            auto start_time = std::chrono::high_resolution_clock::now();
            h_pc.run_idle_time_partial_eviction();
            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
            std::cout << "函数 run_idle_time_partial_eviction() 的执行时间: "
                        << duration.count()
                        << " 毫秒" << std::endl;
            const double idle_eviction_ms = static_cast<double>(duration.count());
            #else
            const double idle_eviction_ms = 0.0;
            #endif

            const double batch_total_elapsed_ms =
                entrySearch.DurationInMilliseconds() +
                graphSearch[0].DurationInMilliseconds() +
                graphSearch[1].DurationInMilliseconds() +
                graphSearch[2].DurationInMilliseconds() +
                graphSearch[3].DurationInMilliseconds() + idle_eviction_ms;
            hotspot_metrics.total_elapsed_ms += batch_total_elapsed_ms;
            hotspot_metrics.total_queries += current_batch_size;
            const double batch_total_qps = double(current_batch_size) /
                                           (batch_total_elapsed_ms / 1000.0);
            std::cout << "Batch [" << batch_start << "-" << batch_start + current_batch_size - 1
                      << "] total time (with idle): " << batch_total_elapsed_ms << " ms" << std::endl;
            std::cout << "Batch [" << batch_start << "-" << batch_start + current_batch_size - 1
                      << "] total QPS (with idle): " << int64_t(batch_total_qps) << std::endl;

            if (!skip_hotspot_gt) {
                double batch_recall_sum = 0.0;
                long long batch_correct = 0;
                long long batch_truth = 0;
                for (int i = 0; i < current_batch_size; ++i) {
                    int global_idx = batch_start + i;
                    int* result_start = results + i * num_of_topk;
                    std::unordered_set<int> result_set(result_start, result_start + num_of_topk);
                    const std::vector<int>& truth = groundtruth_hotspot[global_idx];
                    int common = 0;
                    const int truth_limit = std::min<int>(num_of_topk, truth.size());
                    for (int j = 0; j < truth_limit; ++j) {
                        if (result_set.find(truth[j]) != result_set.end()) {
                            common++;
                        }
                    }
                    double recall = static_cast<double>(common) / truth_limit;
                    batch_recall_sum += recall;
                    batch_correct += common;
                    batch_truth += truth_limit;
                }

                double batch_avg_recall = batch_recall_sum / current_batch_size;
                batch_recalls.push_back(batch_avg_recall);
                hotspot_metrics.total_correct += batch_correct;
                hotspot_metrics.total_truth += batch_truth;
                const std::ios::fmtflags old_flags = std::cout.flags();
                const std::streamsize old_precision = std::cout.precision();
                std::cout << std::fixed << std::setprecision(6);
                std::cout << "Batch [" << batch_start << "-" << batch_start + current_batch_size - 1
                          << "] recall@" << num_of_topk << ": " << batch_avg_recall << std::endl;
                std::cout << "Batch [" << batch_start << "-" << batch_start + current_batch_size - 1
                          << "] total recall@" << num_of_topk << ": "
                          << (batch_truth > 0 ? static_cast<double>(batch_correct) / batch_truth : 0.0)
                          << std::endl;
                std::cout.flags(old_flags);
                std::cout.precision(old_precision);
            }
            dump_hotspot_results_if_enabled(result_dump_path, batch_start, current_batch_size,
                                            num_of_topk, results);
            iter++;
            if (d_enter_cluster != nullptr) {
                cudaFree(d_enter_cluster);
            }
            cudaFree(d_queries);
            cudaFreeHost(results);
            delete[] graphSearch;
        }
        iter = 0;
    }
    std::cout << "Overall hotspot total time (with idle): "
              << hotspot_metrics.total_elapsed_ms << " ms" << std::endl;
    if (hotspot_metrics.total_elapsed_ms > 0.0) {
        std::cout << "Overall hotspot total QPS (with idle): "
                  << int64_t(double(hotspot_metrics.total_queries) /
                             (hotspot_metrics.total_elapsed_ms / 1000.0))
                  << std::endl;
    }
    if (!skip_hotspot_gt) {
        const std::ios::fmtflags old_flags = std::cout.flags();
        const std::streamsize old_precision = std::cout.precision();
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Overall hotspot total recall@" << num_of_topk << ": "
                  << (hotspot_metrics.total_truth > 0
                          ? static_cast<double>(hotspot_metrics.total_correct) /
                                hotspot_metrics.total_truth
                          : 0.0)
                  << std::endl;
        std::cout.flags(old_flags);
        std::cout.precision(old_precision);
    }
#elif ANNS_ENABLE_SEARCH
    Timer entrySearch;
    entrySearch.Start();
    int* d_enter_cluster = nullptr;
#if !HNSW_ENTRY_POINT
    cudaMalloc((void**)&d_enter_cluster, num_of_query * sizeof(int));
    rvq->search<T>(d_queries, num_of_query, d_enter_cluster, rvq->d_index_->sizes);
    CUDA_SYNC_CHECK();
    printGpuMemoryUsage("After rvq->search");
#endif
    entrySearch.Stop();

#if !HNSW_ENTRY_POINT && ANNS_DEBUG_TRACE_QUERY_LIMIT > 0
    {
        const char* rvq_base_bvecs = std::getenv("ANNS_DEBUG_RVQ_BASE_BVECS");
        const int debug_queries =
            std::min<int>(ANNS_DEBUG_TRACE_QUERY_LIMIT, num_of_query);
        if (rvq_base_bvecs != nullptr && rvq_base_bvecs[0] != '\0' &&
            debug_queries > 0) {
            std::vector<int> h_enter_cluster(debug_queries);
            cudaMemcpy(h_enter_cluster.data(), d_enter_cluster,
                       debug_queries * sizeof(int), cudaMemcpyDeviceToHost);
            CUDA_SYNC_CHECK();
            const int num_fine = rvq->get_numFineCentroid();
            std::vector<uint8_t> base_vec;
            for (int qi = 0; qi < debug_queries; ++qi) {
                const int cluster_id = h_enter_cluster[qi];
                const int coarse_id = cluster_id / num_fine;
                const int fine_id = cluster_id % num_fine;
                const auto& enter_points = rvq->index_[coarse_id][fine_id];

                float full_best_dist = 1e30f;
                int full_best_id = -1;
                float first256_best_dist = 1e30f;
                int first256_best_id = -1;
                float first8_best_dist = 1e30f;
                int first8_best_id = -1;
                const int cluster_size = static_cast<int>(enter_points.size());

                for (int i = 0; i < cluster_size; ++i) {
                    const int vertex_id = static_cast<int>(enter_points[i]);
                    if (!anns_read_bvec_by_id(rvq_base_bvecs, vertex_id,
                                              dim_of_points, base_vec)) {
                        continue;
                    }
                    const float dist = anns_sq_l2_host(
                        query_points + size_t(qi) * dim_of_points, base_vec,
                        dim_of_points);
                    if (dist < full_best_dist) {
                        full_best_dist = dist;
                        full_best_id = vertex_id;
                    }
                    if (i < 256 && dist < first256_best_dist) {
                        first256_best_dist = dist;
                        first256_best_id = vertex_id;
                    }
                    if (i < 8 && dist < first8_best_dist) {
                        first8_best_dist = dist;
                        first8_best_id = vertex_id;
                    }
                }

                std::cout << "[ANNS_DEBUG_RVQ_QUALITY] q=" << qi
                          << " cluster=" << cluster_id
                          << " cluster_size=" << cluster_size
                          << " first8_best_id=" << first8_best_id
                          << " first8_best_dist=" << first8_best_dist
                          << " first256_best_id=" << first256_best_id
                          << " first256_best_dist=" << first256_best_dist
                          << " full_best_id=" << full_best_id
                          << " full_best_dist=" << full_best_dist
                          << std::endl;
            }
        }
    }
#endif

    ensure_search_persistent_resources<T>(persistent_resources, base_path, num_of_points,
                                          dim_of_points, degree_of_graph);

    cudaMallocHost(&results, sizeof(int) * num_of_query * num_of_topk);
    int num_of_explored_points = num_of_candidates;
    const int effective_num_of_candidates =
        pow(2.0, ceil(log(num_of_candidates) / log(2)));
    cout << "Parameters:" << endl;
    cout << "           the number of topk = " << num_of_topk << endl;
    cout << "           e = " << effective_num_of_candidates << endl << endl;
    Search(d_data_array, d_queries, results, num_of_query, num_of_points,
        dim_of_points, degree_of_graph, num_of_topk, effective_num_of_candidates,
        num_of_explored_points, d_enter_cluster, d_rvq_index, graphSearch,
        search_width, rvq, persistent_resources, runtime_delta_pq,
        runtime_delta_exact);
    CUDA_SYNC_CHECK();
    std::cout << "Find enter points time: "
              << entrySearch.DurationInMilliseconds() << " ms" << std::endl;
    std::cout << "Transfer data time: "
              << graphSearch[0].DurationInMilliseconds() +
                     graphSearch[1].DurationInMilliseconds() +
                     graphSearch[3].DurationInMilliseconds()
              << " ms" << std::endl;
    std::cout << "QPS without RVQ: "
              << int64_t(double(num_of_query) /
                         ((graphSearch[0].DurationInMilliseconds() +
                           graphSearch[1].DurationInMilliseconds() +
                           graphSearch[2].DurationInMilliseconds() +
                           graphSearch[3].DurationInMilliseconds()) /
                          1000))
              << std::endl;
    std::cout << "QPS without Transfer: "
              << int64_t(double(num_of_query) /
                         ((entrySearch.DurationInMilliseconds() +
                           graphSearch[2].DurationInMilliseconds()) /
                          1000))
              << std::endl;
    std::cout << "QPS: "
              << int64_t(double(num_of_query) /
                         ((entrySearch.DurationInMilliseconds() +
                           graphSearch[0].DurationInMilliseconds() +
                           graphSearch[1].DurationInMilliseconds() +
                           graphSearch[2].DurationInMilliseconds() +
                           graphSearch[3].DurationInMilliseconds()) /
                          1000))
              << std::endl;

    if (d_enter_cluster != nullptr) {
        cudaFree(d_enter_cluster);
    }
    cudaFree(d_queries);
    delete[] query_points;
    delete[] graphSearch;
#endif
    destroy_search_persistent_resources(persistent_resources);
   
}

__global__ void printFirstAndLast10(const int* d_data, int num_elements) {
    // 计算全局唯一的线程 ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 确保线程ID没有越界
    if (idx >= num_elements) {
        return;
    }

    // 第一个10个线程打印前10个元素
    if (idx < 10) {
        printf("First 10: d_block_prefix[%d] = %d\n", idx, d_data[idx]);
    }

    // 对应最后10个位置的线程打印最后10个元素
    if (idx >= num_elements - 10) {
        printf("Last 10:  d_block_prefix[%d] = %d\n", idx, d_data[idx]);
    }
}

template <typename T = float>
void Search(array_t<char> *&ssd_data, T *&d_query, 
                                int *&h_result, int num_of_query_points,
                                int total_num_of_points, int dim_of_point,
                                int num_of_neighbors, int num_of_topk,
                                int num_of_candidates,
                                int num_of_explored_points,
                                int *d_enter_cluster, GPUIndex *d_rvq_index,
                                Timer *&graphSearch, int search_width, RVQ* rvq,
                                SearchPersistentResources& persistent_resources,
                                float runtime_delta_pq,
                                float runtime_delta_exact){
    graphSearch[1].Start();
    int *d_result;
    cudaMalloc(&d_result, sizeof(int) * (num_of_topk * num_of_query_points));
    graphSearch[1].Stop();
    CUDA_SYNC_CHECK();
    printGpuMemoryUsage("After cudaMalloc d_result");

    size_t page_size = persistent_resources.page_size;
    size_t element_size = persistent_resources.element_size;
    size_t num_elements_per_block = persistent_resources.num_elements_per_block;
    int length_of_block = persistent_resources.length_of_block;
    size_t num_of_blocks = persistent_resources.num_of_blocks;
    printf("num_elements_per_block:%lu, length_of_block:%d\n",num_elements_per_block ,length_of_block);
    int *d_num_of_block_accesses = persistent_resources.d_num_of_block_accesses;
    cudaMemset(d_num_of_block_accesses, 0, size_t(num_of_blocks) * sizeof(int));
    printGpuMemoryUsage("After cudaMalloc d_starling_index");
    printGpuMemoryUsage("After cudaMalloc d_block_prefix");
    printGpuMemoryUsage("After cudaMalloc d_centroid");
    printGpuMemoryUsage("After cudaMalloc d_chunk_offsets");
    printGpuMemoryUsage("After cudaMalloc d_pq_data");
    printGpuMemoryUsage("After cudaMalloc d_pq_tables");

    int *d_cache_result = nullptr;
    Timer search_cache_graph_time;
#if HNSW_ENTRY_POINT
    const bool use_random_entry_points = anns_random_entry_point_enabled();
    cudaMalloc(&d_cache_result,
               size_t(persistent_resources.num_of_cache_results) *
                   size_t(num_of_query_points) * sizeof(int));
    search_cache_graph_time.Start();
    if (use_random_entry_points) {
        const size_t total_slots =
            size_t(persistent_resources.num_of_cache_results) *
            size_t(num_of_query_points);
        const int threads = 256;
        const int blocks = int((total_slots + size_t(threads) - 1) / size_t(threads));
        anns_fill_random_entry_points_kernel<<<blocks, threads>>>(
            d_cache_result, num_of_query_points,
            persistent_resources.num_of_cache_results, total_num_of_points);
    } else {
        cagra_in_memory<<<num_of_query_points, 64,
                          ((1 << persistent_resources.cache_offset_shift) +
                           persistent_resources.num_of_cache_candidates) *
                              sizeof(KernelPair<float, int>)>>>(
            persistent_resources.d_cache_data,
            reinterpret_cast<float*>(d_query),
            d_cache_result,
            persistent_resources.d_cache_graph,
            persistent_resources.num_of_cache_points,
            persistent_resources.cache_offset_shift,
            persistent_resources.num_of_cache_candidates,
            persistent_resources.num_of_cache_results,
            persistent_resources.num_of_cache_candidates,
            1,
            persistent_resources.d_cache_tags);
    }
    CUDA_SYNC_CHECK();
    search_cache_graph_time.Stop();
    const char* debug_hnsw_dump = std::getenv("ANNS_DEBUG_HNSW_ENTRY_DUMP");
    if (debug_hnsw_dump != nullptr && debug_hnsw_dump[0] != '\0') {
        const int dump_queries = std::min<int>(num_of_query_points, 4);
        const int dump_k = std::min<int>(persistent_resources.num_of_cache_results, 8);
        std::vector<int> h_cache_result(size_t(dump_queries) * size_t(dump_k));
        cudaMemcpy(h_cache_result.data(), d_cache_result,
                   size_t(dump_queries) * size_t(dump_k) * sizeof(int),
                   cudaMemcpyDeviceToHost);
        CUDA_SYNC_CHECK();
        for (int qi = 0; qi < dump_queries; ++qi) {
            std::cout << "[ANNS_HNSW_ENTRY] q=" << qi << " result=";
            for (int ki = 0; ki < dump_k; ++ki) {
                const int v = h_cache_result[size_t(qi) * size_t(dump_k) + size_t(ki)];
                std::cout << (ki == 0 ? "" : ",") << v;
            }
            std::cout << std::endl;
        }
    }
    const char* debug_hnsw_entry_only =
        std::getenv("ANNS_DEBUG_HNSW_ENTRY_ONLY");
    if (debug_hnsw_entry_only != nullptr && debug_hnsw_entry_only[0] != '\0') {
        std::vector<int> h_cache_result(
            size_t(num_of_query_points) *
            size_t(persistent_resources.num_of_cache_results));
        cudaMemcpy(h_cache_result.data(), d_cache_result,
                   h_cache_result.size() * sizeof(int),
                   cudaMemcpyDeviceToHost);
        CUDA_SYNC_CHECK();
        int min_entry = total_num_of_points;
        int max_entry = -1;
        int neg_count = 0;
        int oob_count = 0;
        for (int v : h_cache_result) {
            min_entry = std::min(min_entry, v);
            max_entry = std::max(max_entry, v);
            neg_count += (v < 0);
            oob_count += (v >= total_num_of_points);
        }
        std::cout << "[ANNS_HNSW_ENTRY_ONLY] queries=" << num_of_query_points
                  << " results_per_query="
                  << persistent_resources.num_of_cache_results
                  << " min_entry=" << min_entry
                  << " max_entry=" << max_entry
                  << " neg_count=" << neg_count
                  << " oob_count=" << oob_count << std::endl;
        const int dump_queries = std::min<int>(num_of_query_points, 8);
        const int dump_k =
            std::min<int>(persistent_resources.num_of_cache_results, 8);
        for (int qi = 0; qi < dump_queries; ++qi) {
            std::cout << "[ANNS_HNSW_ENTRY_ONLY] q=" << qi << " result=";
            for (int ki = 0; ki < dump_k; ++ki) {
                const int idx = qi * persistent_resources.num_of_cache_results + ki;
                std::cout << (ki == 0 ? "" : ",") << h_cache_result[idx];
            }
            std::cout << std::endl;
        }
        cudaFree(d_cache_result);
        return;
    }
    std::cout << "Search cache graph time: "
              << search_cache_graph_time.DurationInMilliseconds() << " ms"
              << std::endl;
#else
    cudaMalloc(&d_cache_result,
               size_t(persistent_resources.num_of_cache_results) *
                   size_t(num_of_query_points) * sizeof(int));
#endif

#if ANNS_DEBUG_TRACE_QUERY_LIMIT > 0
    {
#if !HNSW_ENTRY_POINT
        const int debug_queries =
            std::min<int>(ANNS_DEBUG_TRACE_QUERY_LIMIT, num_of_query_points);
        if (debug_queries > 0) {
            std::vector<int> h_enter_cluster(debug_queries);
            cudaMemcpy(h_enter_cluster.data(), d_enter_cluster,
                       debug_queries * sizeof(int), cudaMemcpyDeviceToHost);
            CUDA_SYNC_CHECK();
            const int num_fine = rvq->get_numFineCentroid();
            const int enter_batch_capacity =
                (search_width * num_of_neighbors) * length_of_block;
            for (int qi = 0; qi < debug_queries; ++qi) {
                const int cluster_id = h_enter_cluster[qi];
                const int coarse_id = cluster_id / num_fine;
                const int fine_id = cluster_id % num_fine;
                const auto& enter_points = rvq->index_[coarse_id][fine_id];
                const int enter_points_num =
                    std::min<int>(enter_batch_capacity, enter_points.size());
                std::cout << "[ANNS_TRACE_INIT_HOST] q=" << qi
                          << " cluster=" << cluster_id
                          << " coarse=" << coarse_id
                          << " fine=" << fine_id
                          << " enter_points_num=" << enter_points_num
                          << " enter_points=";
                const int debug_print_n = std::min<int>(enter_points_num, 8);
                for (int i = 0; i < debug_print_n; ++i) {
                    const int vertex_id = static_cast<int>(enter_points[i]);
                    std::cout << (i == 0 ? "" : ",") << vertex_id;
                }
                std::cout << std::endl;
            }

        }
#endif
    }
#endif


#if INIT_FRENQUENCY_BLOCK
    int *h_num_of_block_accesses = new int[num_of_blocks];
    Timer warmup_time;
    warmup_time.Start();
    int warmup_batch_size = 10000;
    int num_of_warmup_explored_points = 64;
    int num_of_warmup_candidates = pow(2, ceil(log(num_of_warmup_explored_points) / log(2)));
    int num_of_warmup_query;
    int dim_of_warmup_query;
    std::ifstream warmup_in(persistent_resources.starling_root + "/_sample_data.bin", std::ios::binary);
    warmup_in.read((char*)&num_of_warmup_query, sizeof(int));
    warmup_in.read((char*)&dim_of_warmup_query, sizeof(int));
    num_of_warmup_query = min(150000, num_of_warmup_query);
    T *h_warmup_query = new T[num_of_warmup_query * dim_of_warmup_query];
    warmup_in.read((char*)h_warmup_query, num_of_warmup_query * dim_of_warmup_query * sizeof(T));
    warmup_in.close();
    // num_of_warmup_query = num_of_warmup_vectors;
    std::cout<<"Start warmup......Number of warmup query: "<< num_of_warmup_query <<std::endl;
    
    for(int i = 0; i < (num_of_warmup_query + warmup_batch_size - 1) / warmup_batch_size; i++){
        std::cout<<"Warmup......Iteration: "<< i <<std::endl;
        int num_of_batch_query = min(warmup_batch_size, num_of_warmup_query - warmup_batch_size * i);
        T *d_warmup_query;
        cudaMalloc(&d_warmup_query, num_of_batch_query * dim_of_warmup_query * sizeof(T));
        cudaMemcpy(d_warmup_query, h_warmup_query + i * warmup_batch_size * dim_of_warmup_query, num_of_batch_query * dim_of_warmup_query * sizeof(T), cudaMemcpyHostToDevice);
        // d_warmup_query = d_warmup_vectors + i * warmup_batch_size * dim_of_warmup_query;
        int* d_enter_cluster;
        cudaMalloc((void**)&d_enter_cluster, num_of_batch_query * sizeof(int));
        rvq->search<T>(d_warmup_query, num_of_batch_query, d_enter_cluster, d_rvq_index->sizes);
        float *d_dist_vec;
        cudaMalloc(&d_dist_vec, size_t(num_of_batch_query) * NUM_PQ_CENTROIDS * persistent_resources.pq_index->num_of_chunks * sizeof(float));
        cudaMemset(d_dist_vec, 0, size_t(num_of_batch_query) * NUM_PQ_CENTROIDS * persistent_resources.pq_index->num_of_chunks * sizeof(float));
        populate_chunk_distances<T><<<num_of_batch_query, 32, dim_of_point * sizeof(float)>>>(size_t(num_of_batch_query), size_t(dim_of_warmup_query), persistent_resources.pq_index->num_of_chunks, d_warmup_query, 
                                                            d_dist_vec, persistent_resources.d_centroid, persistent_resources.d_chunk_offsets, persistent_resources.d_pq_data, persistent_resources.d_pq_tables);
        CUDA_SYNC_CHECK();
        size_t hash_size = 100 * 1024 / sizeof(uint32_t);
        uint32_t* d_hash_table;
        cudaMalloc(&d_hash_table, hash_size * size_t(num_of_batch_query) * sizeof(uint32_t));
        cudaMemset(d_hash_table, 0, hash_size * size_t(num_of_batch_query) * sizeof(uint32_t));
        std::cout <<"Warmup search..." << std::endl;
        cagra_bam_pq_blocksearch_warmup<<<num_of_batch_query, 32, (1 * num_of_neighbors * length_of_block + num_of_warmup_candidates) * sizeof(KernelPair<float, int>)>>>
        (ssd_data->d_array_ptr, total_num_of_points, num_of_neighbors, num_of_warmup_candidates, num_of_warmup_explored_points, 
        1, hash_size, d_hash_table, page_size, num_elements_per_block, element_size, length_of_block, d_dist_vec, 
        persistent_resources.d_pq_data, persistent_resources.pq_index->num_of_chunks, persistent_resources.d_starling_index, d_num_of_block_accesses, d_enter_cluster, d_rvq_index->indices, d_rvq_index->sizes, persistent_resources.d_block_prefix);
        cudaFree(d_warmup_query);
        cudaFree(d_dist_vec);
        cudaFree(d_hash_table);
        cudaFree(d_enter_cluster);
        CUDA_SYNC_CHECK();
    }
   
    cudaMemcpy(h_num_of_block_accesses, d_num_of_block_accesses, num_of_blocks * sizeof(int), cudaMemcpyDeviceToHost);
   
    vector<int> block_index(num_of_blocks);
    for (size_t i = 0; i < block_index.size(); ++i) {
        block_index[i] = i;
    }

    sort(block_index.begin(), block_index.end(), [&](int a, int b) {
        return h_num_of_block_accesses[a] > h_num_of_block_accesses[b];
    });

    const std::string block_accesses_filename =
        anns_path_join(anns_block_access_dir(),
                       "block_accesses_candidates" +
                           to_string(num_of_blocks) + "_times.txt");
    ofstream block_accesses_out_file(block_accesses_filename);

    for (int i = 0; i < num_of_blocks; ++i) {
        int block_id = block_index[i];
        block_accesses_out_file << block_id << "," << h_num_of_block_accesses[block_id] << endl;
    }

    block_accesses_out_file.close();

    delete[] h_warmup_query;
    warmup_time.Stop();
    ssd_data->print_reset_stats();
    std::cout<<"Warmup time: "<<warmup_time.DurationInMilliseconds()<<" ms"<<std::endl;
#endif
    
    //Hash
    size_t hash_size = 100 * 1024 / sizeof(uint32_t); // block visited, tested by recall
    uint32_t* d_hash_table;
    cudaMalloc(&d_hash_table, hash_size * size_t(num_of_query_points) * sizeof(uint32_t));
    cudaMemset(d_hash_table, 0, hash_size * size_t(num_of_query_points) * sizeof(uint32_t));
    CUDA_SYNC_CHECK();

    Timer populate_chunk_distances_time;
    populate_chunk_distances_time.Start();
    
    float *d_dist_vec;
    cudaMalloc(&d_dist_vec, size_t(num_of_query_points) * NUM_PQ_CENTROIDS * persistent_resources.pq_index->num_of_chunks * sizeof(float));
    cudaMemset(d_dist_vec, 0, size_t(num_of_query_points) * NUM_PQ_CENTROIDS * persistent_resources.pq_index->num_of_chunks * sizeof(float));
    populate_chunk_distances<T><<<num_of_query_points, 32, dim_of_point * sizeof(float)>>>(size_t(num_of_query_points), size_t(dim_of_point), persistent_resources.pq_index->num_of_chunks, d_query, 
                                                          d_dist_vec, persistent_resources.d_centroid, persistent_resources.d_chunk_offsets, persistent_resources.d_pq_data, persistent_resources.d_pq_tables);
    CUDA_SYNC_CHECK();
    populate_chunk_distances_time.Stop();
    // cudaFree(d_query_vec);
    cout<< "Initialize PQ: " << populate_chunk_distances_time.DurationInMilliseconds() <<" ms" << endl;

    //统计
    unsigned long long* h_time_breakdown;
	unsigned long long* d_time_breakdown;
	int num_of_phases = 4;
	cudaMallocHost(&h_time_breakdown, num_of_query_points * num_of_phases * sizeof(unsigned long long));
	cudaMalloc(&d_time_breakdown, num_of_query_points * num_of_phases * sizeof(unsigned long long));
	cudaMemset(d_time_breakdown, 0, num_of_query_points * num_of_phases * sizeof(unsigned long long));
    size_t* h_IO_count = new size_t[num_of_query_points];
    size_t* IO_count;
    cudaMalloc(&IO_count, num_of_query_points * sizeof(size_t));
    cudaMemset(IO_count, 0, num_of_query_points * sizeof(size_t));
    size_t* h_actual_page_read_count = new size_t[num_of_query_points];
    size_t* d_actual_page_read_count;
    cudaMalloc(&d_actual_page_read_count, num_of_query_points * sizeof(size_t));
    cudaMemset(d_actual_page_read_count, 0, num_of_query_points * sizeof(size_t));
    size_t* h_skipped_page_count = new size_t[num_of_query_points];
    size_t* d_skipped_page_count;
    cudaMalloc(&d_skipped_page_count, num_of_query_points * sizeof(size_t));
    cudaMemset(d_skipped_page_count, 0, num_of_query_points * sizeof(size_t));
    size_t* h_skipped_exact_vertex_count = new size_t[num_of_query_points];
    size_t* d_skipped_exact_vertex_count;
    cudaMalloc(&d_skipped_exact_vertex_count, num_of_query_points * sizeof(size_t));
    cudaMemset(d_skipped_exact_vertex_count, 0, num_of_query_points * sizeof(size_t));

    int final_num_of_candidates = pow(2, ceil(log(num_of_topk) / log(2)));
    // int final_num_of_candidates = 64;
    int num_of_points_to_sort = pow(2, ceil(log(num_elements_per_block) / log(2)));
    printf("final_num_of_candidates: %d\n", final_num_of_candidates);
    printGpuMemoryUsage("After cudaMalloc hash");
    
    void* d_host_block_cache_ptr = nullptr;
    int* d_cache_map = nullptr;

    // warmup for gmt and bam
    // gmt reads the frequency blocks and evcit to host cache
    // bam create a buffer that stores the frequency blocks in host memory, they can be accessed through zero copy during the search process
    #if USE_HOST_CACHE
    // size_t total_pages = (size_t)HOST_MEM_SIZE / (size_t)PAGE_SIZE_4K;
    // // total_pages = total_pages * 3 / 4;
    // printf("需要读取的页数: %zu\n", total_pages);
    // if (!file) {
    //     perror("无法打开文件");
    // }
    
    // // 分配内存存储块ID
    // size_t* page_ids = (size_t*)malloc(total_pages * sizeof(size_t));
    // if (!page_ids) {
    //     perror("内存分配失败");
    //     fclose(file);
    // }
    
    // // 读取文件
    // size_t count = 0;
    // char line[256];
    // while (fgets(line, sizeof(line), file) && count < total_pages) {
    //     size_t block_id;
    //     int accesses;
    //     if (sscanf(line, "%zu,%d", &block_id, &accesses) == 2) {
    //         page_ids[count++] = block_id;
    //     }
    // }
    // fclose(file);

    // printf("实际读取的页数: %zu\n", count);
    // // 设备内存指针
    // size_t* d_page_ids = NULL;
    // // 分配设备内存
    // cudaMalloc((void**)&d_page_ids, count * sizeof(size_t));
    // // 拷贝页ID到设备
    // cudaMemcpy(d_page_ids, page_ids, count * sizeof(size_t), cudaMemcpyHostToDevice);
    // // 配置内核参数
    // const int blockSize = 1;
    // const int gridSize = (count + blockSize - 1) / blockSize;
    // printf("启动内核: grid=%d blocks, %d threads/block\n", gridSize, blockSize);
    
    // // 执行内核
    // for (int i = 0; i < 2; i++) {
    //     read_selected_pages<<<gridSize, blockSize, 0, stream_mngr->kernel_stream>>>(ssd_data->d_array_ptr, d_page_ids, count);
    // }

    // CUDA_SYNC_CHECK();
    // cudaFree(d_page_ids);
    // free(page_ids);

    #else
    // load blocks to cpu cache by frequency
    // std::vector<BlockAccess> accesses;
    // std::string line;
    // while (std::getline(infile, line)) {
    //     std::istringstream iss(line);
    //     int block_id, count;
    //     char comma;
        
    //     if (iss >> block_id >> comma >> count) {
    //         if (comma == ',') {
    //             accesses.push_back({block_id, count});
    //         }
    //     }
    // }
    // infile.close();
    // for (const auto& access : accesses) {
    //     if(access.count >= 1000)
    //         std::cout << "blocks access: " <<access.block_id << ", " << access.count << std::endl;
    // }
    // const size_t cache_size = 64ULL * 1024 * 1024; // 64GB
    // const size_t max_blocks = num_of_blocks / PAGE_SIZE_4K;

    // void* host_block_cache = nullptr;
    // cudaHostAlloc(&host_block_cache, cache_size, cudaHostAllocMapped);
    // std::vector<int> cache_map(num_of_blocks, -1);
    // struct stat st;
    // if (fstat(fd, &st) < 0) {
    //     perror("Failed to get file size");
    //     close(fd);
    // }
    // size_t filesize = st.st_size;

    // // 创建内存映射
    // void* map_ptr = mmap(NULL, filesize, PROT_READ, MAP_PRIVATE, fd, 0);
    // if (map_ptr == MAP_FAILED) {
    //     perror("mmap failed");
    //     close(fd);
    // }
    // // 建议操作系统预读取模式
    // madvise(map_ptr, filesize, MADV_SEQUENTIAL | MADV_WILLNEED);
    // size_t loaded_blocks = 0;
    // for (const auto& a : accesses) {
    //     if (loaded_blocks >= max_blocks) break;
    //     // 计算块在文件中的偏移
    //     size_t offset = (a.block_id+1) * PAGE_SIZE_4K;
    //     // 检查偏移是否有效
    //     if (offset + PAGE_SIZE_4K > filesize) {
    //         fprintf(stderr, "Block %d offset out of bounds\n", a.block_id);
    //         continue;
    //     }
    //     // 直接从内存映射区域复制数据
    //     char* source_addr = static_cast<char*>(map_ptr) + offset;
    //     memcpy(
    //         (char*)host_block_cache + loaded_blocks * PAGE_SIZE_4K,
    //         source_addr,
    //         PAGE_SIZE_4K
    //     );
    //     // 更新映射表
    //     cache_map[a.block_id] = loaded_blocks;
    //     loaded_blocks++;
    // }

    // // 清理资源
    // if (munmap(map_ptr, filesize) < 0) {
    //     perror("munmap failed");
    // }
    // close(fd);

    // cudaHostGetDevicePointer(&d_host_block_cache_ptr, host_block_cache, 0);
    // cudaMalloc(&d_cache_map, cache_map.size() * sizeof(int));
    // cudaMemcpy(d_cache_map, cache_map.data(), num_of_blocks * sizeof(int), cudaMemcpyHostToDevice);
    // printGpuMemoryUsage("After cudaMalloc map table");
    // CUDA_SYNC_CHECK();
    // // cudaFreeHost(host_block_cache);
    // // cudaFree(d_cache_map);
    #endif

    // int *d_cache_result;
    // int num_of_cache_results;
#if HNSW_ENTRY_POINT
    int** rvq_indices_ptr = nullptr;
    int* rvq_sizes_ptr = nullptr;
#else
    int** rvq_indices_ptr = d_rvq_index->indices;
    int* rvq_sizes_ptr = d_rvq_index->sizes;
#endif
    #if USE_HOST_CACHE && SEARCH_HOT_SPOT
    graphSearch[2].Start();
    cagra_gmt_pq_blocksearch<T><<<num_of_query_points, 32, ((search_width * num_of_neighbors) * length_of_block + num_of_candidates + final_num_of_candidates + num_of_points_to_sort) * sizeof(KernelPair<float, int>),stream_mngr->kernel_stream>>>/*,stream_mngr->kernel_stream>>>*/
    (ssd_data->d_array_ptr, d_query, d_result, total_num_of_points, num_of_neighbors, num_of_candidates, final_num_of_candidates, num_of_topk, num_of_points_to_sort, 
    num_of_explored_points, search_width, d_enter_cluster, rvq_indices_ptr, rvq_sizes_ptr, hash_size, d_hash_table, page_size, num_elements_per_block,
    element_size, length_of_block, d_time_breakdown, IO_count, d_dist_vec, persistent_resources.d_pq_data, persistent_resources.pq_index->num_of_chunks, persistent_resources.d_starling_index, 
    d_cache_result, persistent_resources.num_of_cache_results, d_num_of_block_accesses, persistent_resources.d_block_prefix);
    #else
    graphSearch[2].Start();
    cagra_bam_pq_blocksearch<T><<<num_of_query_points, 32, ((search_width * num_of_neighbors) * length_of_block + num_of_candidates + final_num_of_candidates + num_of_points_to_sort) * sizeof(KernelPair<float, int>)>>>/*,stream_mngr->kernel_stream>>>*/
    (ssd_data->d_array_ptr, d_query, d_result, total_num_of_points, num_of_neighbors, num_of_candidates, final_num_of_candidates, num_of_topk, num_of_points_to_sort, 
    num_of_explored_points, search_width, d_enter_cluster, rvq_indices_ptr, rvq_sizes_ptr, hash_size, d_hash_table, page_size, num_elements_per_block,
    element_size, length_of_block, d_time_breakdown, IO_count, d_dist_vec, persistent_resources.d_pq_data, persistent_resources.pq_index->num_of_chunks, persistent_resources.d_starling_index,
    d_cache_result, persistent_resources.num_of_cache_results, d_num_of_block_accesses, d_cache_map, d_host_block_cache_ptr, persistent_resources.d_block_prefix,
    d_actual_page_read_count, d_skipped_page_count,
    persistent_resources.d_page_min_error, persistent_resources.d_vertex_fp16_error,
    persistent_resources.d_starling_resver_index,
    d_skipped_exact_vertex_count, runtime_delta_pq, runtime_delta_exact);
    #endif

    CUDA_SYNC_CHECK();
    graphSearch[2].Stop();
    cout << "Search Time: " << graphSearch[2].DurationInMilliseconds() <<" ms" << endl;
    #if !HNSW_ENTRY_POINT
    graphSearch[2].duration += populate_chunk_distances_time.duration;
    #else
    graphSearch[2].duration += populate_chunk_distances_time.duration + search_cache_graph_time.duration;
    #endif

    graphSearch[3].Start();
    cudaMemcpy(h_result, d_result, sizeof(int) * num_of_query_points * num_of_topk, cudaMemcpyDeviceToHost);
    graphSearch[3].Stop();
    CUDA_SYNC_CHECK();
    for(int i = 0; i < num_of_query_points * num_of_topk; i++){
        h_result[i] = persistent_resources.h_starling_resver_index[h_result[i]];
        if(i < num_of_topk){
            printf("%d ", h_result[i]);
        }
    }
    printf("\n");

    for (int i = 0; i < num_of_query_points; i++) {
        int flag = 0;
        for (int l = 0; l < num_of_topk; l++) {
            // printf("%d ", h_result[i * num_of_topk + l]);
            for (int k = l; k < num_of_topk; k++) {
                if (l == k || h_result[i * num_of_topk + l] == total_num_of_points)
                    continue;
                if (h_result[i * num_of_topk + l] == h_result[i * num_of_topk + k]) {
                    printf("%d %d %d\n", i, l, h_result[i * num_of_topk + l]);
                    flag = 1;
                    break;
                }
            }
            if (flag == 1)
                break;
        }
        // printf("\n");
    }

    cudaMemcpy(h_time_breakdown, d_time_breakdown, num_of_query_points * num_of_phases * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    CUDA_SYNC_CHECK();
    unsigned long long stage_1 = 0;
    unsigned long long stage_2 = 0;
    unsigned long long stage_3 = 0;
    unsigned long long stage_4 = 0;
    // unsigned long long stage_5 = 0;
    // unsigned long long stage_6 = 0;
    // unsigned long long stage_7 = 0;

    for (int i = 0; i < num_of_query_points; i++) {
    	stage_1	+= h_time_breakdown[i * num_of_phases];
    	stage_2	+= h_time_breakdown[i * num_of_phases + 1];
    	stage_3	+= h_time_breakdown[i * num_of_phases + 2];
    	stage_4	+= h_time_breakdown[i * num_of_phases + 3];
    	// stage_5	+= h_time_breakdown[i * num_of_phases + 4];
    	// stage_6	+= h_time_breakdown[i * num_of_phases + 5];
    	// stage_7 += h_time_breakdown[i * num_of_phases + 6];
    }
    unsigned long long sum_of_all_stages = stage_1 + stage_2 + stage_3 + stage_4 /*+ stage_5 + stage_6 + stage_7*/; 
    cout << "stages percentage: " <<
    (double)(stage_1) / sum_of_all_stages << " " << (double)(stage_2) / sum_of_all_stages
    << " " << (double)(stage_3) / sum_of_all_stages <<" " << (double)(stage_4) / sum_of_all_stages
    // << " " << (double)(stage_5) / sum_of_all_stages <<" " << (double)(stage_6) / sum_of_all_stages
    // << " " << (double)(stage_7) / sum_of_all_stages 
    << endl; 
    cudaMemcpy(h_IO_count, IO_count, num_of_query_points * sizeof(size_t), cudaMemcpyDeviceToHost);
    size_t avg_IO = 0;
    for(int i = 0; i < num_of_query_points; i++){
        avg_IO += h_IO_count[i];
    }
    cout << "average IO: " << double(avg_IO) / double(num_of_query_points) << endl;
    cudaMemcpy(h_actual_page_read_count, d_actual_page_read_count,
               num_of_query_points * sizeof(size_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_skipped_page_count, d_skipped_page_count,
               num_of_query_points * sizeof(size_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_skipped_exact_vertex_count, d_skipped_exact_vertex_count,
               num_of_query_points * sizeof(size_t), cudaMemcpyDeviceToHost);
    size_t total_actual_page_reads = 0;
    size_t total_skipped_pages = 0;
    size_t total_skipped_exact_vertices = 0;
    for (int i = 0; i < num_of_query_points; ++i) {
        total_actual_page_reads += h_actual_page_read_count[i];
        total_skipped_pages += h_skipped_page_count[i];
        total_skipped_exact_vertices += h_skipped_exact_vertex_count[i];
    }
    cout << "average actual page reads: "
         << double(total_actual_page_reads) / double(num_of_query_points) << endl;
    cout << "average skipped pages: "
         << double(total_skipped_pages) / double(num_of_query_points) << endl;
    cout << "average skipped exact vertices: "
         << double(total_skipped_exact_vertices) / double(num_of_query_points) << endl;
    cout << "total actual page reads: " << total_actual_page_reads << endl;
    cout << "total skipped pages: " << total_skipped_pages << endl;
    cout << "total skipped exact vertices: " << total_skipped_exact_vertices << endl;
    CUDA_SYNC_CHECK();

    cudaFree(d_result);
    cudaFree(d_hash_table);
    cudaFree(d_time_breakdown);
    cudaFree(d_dist_vec);
    cudaFree(IO_count);
    cudaFree(d_actual_page_read_count);
    cudaFree(d_skipped_page_count);
    cudaFree(d_skipped_exact_vertex_count);
    cudaFree(d_cache_result);
    cudaFreeHost(h_time_breakdown);
    delete[] h_IO_count;
    delete[] h_actual_page_read_count;
    delete[] h_skipped_page_count;
    delete[] h_skipped_exact_vertex_count;

#if INIT_FRENQUENCY_BLOCK
    delete[] h_num_of_block_accesses;
#endif
    
}
