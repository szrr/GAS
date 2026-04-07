#pragma once
#include <stdio.h>
#include <string.h>
#include <iostream>
#include <fstream>
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <ctime>
#include <cstdlib>
#include <iomanip>
#include <unordered_set>
#include <vector>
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

#define PREFETCH 0
#define READ_BY_FREQUENCY 0
#ifndef HNSW_ENTRY_POINT
#define HNSW_ENTRY_POINT 0
#endif
#define INIT_FRENQUENCY_BLOCK 0
#ifndef SEARCH_HOT_SPOT
#define SEARCH_HOT_SPOT 0
#endif
#ifndef ANNS_ENABLE_SEARCH
#define ANNS_ENABLE_SEARCH 1
#endif
#ifndef ANNS_WRITE_SSD
#define ANNS_WRITE_SSD 0
#endif
#ifndef ANNS_SEARCH_DIM
#define ANNS_SEARCH_DIM 128
#endif
#ifndef ANNS_PREIO_USE_PAGE_MIN_ERROR
#define ANNS_PREIO_USE_PAGE_MIN_ERROR 0
#endif
#ifndef ANNS_PREIO_USE_VERTEX_FP16_ERROR
#define ANNS_PREIO_USE_VERTEX_FP16_ERROR 0
#endif

#if SEARCH_HOT_SPOT
#include "blockSearch_hotspot_pqv2.cuh"
#else
#include "blockSearch.cuh"
#endif

inline bool anns_file_exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

inline std::string anns_env_string(const char* name, const std::string& fallback = "") {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }
    return std::string(value);
}

inline std::string anns_resolve_starling_root(const std::string& base_path) {
    const std::string starling_suffix = "/_disk_starling.index";
    const std::string disk_suffix = "/_disk.index";
    if (base_path.size() >= starling_suffix.size() &&
        base_path.compare(base_path.size() - starling_suffix.size(),
                          starling_suffix.size(), starling_suffix) == 0) {
        return base_path.substr(0, base_path.size() - starling_suffix.size());
    }
    if (base_path.size() >= disk_suffix.size() &&
        base_path.compare(base_path.size() - disk_suffix.size(),
                          disk_suffix.size(), disk_suffix) == 0) {
        return base_path.substr(0, base_path.size() - disk_suffix.size());
    }
    std::cerr << "Unable to infer Starling root from base path: " << base_path
              << std::endl;
    exit(1);
}

struct HotspotAggregateMetrics {
    double total_elapsed_ms = 0.0;
    long long total_queries = 0;
    long long total_correct = 0;
    long long total_truth = 0;
};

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
    (void)graph_path;
    (void)hotspot_query_path;

    size_t elementSize = dim_of_points * sizeof(T) + degree_of_graph * sizeof(int) + sizeof(int);
    size_t numElementsPerBlock = settings.pageSize / elementSize;
    size_t remainingSpace = settings.pageSize - numElementsPerBlock * elementSize;
    size_t data_pages = (num_of_points + numElementsPerBlock - 1) / numElementsPerBlock;
    size_t totalSize = settings.pageSize * data_pages;
    size_t num_of_data_elements = totalSize / sizeof(char);
#if ANNS_WRITE_SSD
    std::cout << "[ANNS] Writing base index to SSD from: " << base_path << std::endl;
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

    #if USE_HOST_CACHE
    uint64_t pc_page_size = settings.pageSize; 
    uint64_t n_pages = pc_pages;
    uint64_t total_size = (size_t)1024 * (size_t)1024 * (size_t)1024 * (size_t)1;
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
    h_pc.add_host_cache(host_cache);
    #endif

    printGpuMemoryUsage("After BaM/GMT allocate");
    
    printGpuMemoryUsage("0.1");

#if PREFETCH
    // size_t total_pages = (size_t)HOST_MEM_SIZE / (size_t)PAGE_SIZE_4K;
    size_t total_pages = HOST_MEM_NUM_PAGES;
    // total_pages = total_pages * 3 / 4;
    printf("需要读取的页数: %zu\n", total_pages);
    const std::string prefetch_file = anns_env_string("ANNS_PREFETCH_BLOCK_LIST", "./block_accesses_candidates.txt");
    FILE* file = fopen(prefetch_file.c_str(), "r");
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


    RVQ* rvq = new RVQ(dim_of_points, numCoarseCentroids, numFineCentroids);
    rvq->load(Centroids_path);
    printGpuMemoryUsage("After hybrid_load");
    cout << "Load rvq centroids done" << endl;

    GPUIndex* d_rvq_index = new GPUIndex;
    rvq->copyIndexToGPU(d_rvq_index);
    printGpuMemoryUsage("After copyIndexToGPU");
    cout << "Load rvq index done" << endl;
#if SEARCH_HOT_SPOT
    results = nullptr;
    num_of_query = 0;
    std::ifstream query_file(hotspot_query_path, std::ios::binary);
    if (!query_file.is_open()) {
        std::cerr << "Error opening hotspot query file: " << hotspot_query_path << std::endl;
        exit(1);
    }
    query_file.seekg(0, std::ios::end);
    const std::streamoff query_bytes = query_file.tellg();
    query_file.seekg(0, std::ios::beg);
    const std::streamoff query_stride_bytes =
        static_cast<std::streamoff>(dim_of_points) * sizeof(T);
    if (query_stride_bytes <= 0 || query_bytes <= 0 ||
        (query_bytes % query_stride_bytes) != 0) {
        std::cerr << "Hotspot query file size is invalid. actual=" << query_bytes
                  << " stride=" << query_stride_bytes << std::endl;
        exit(1);
    }
    const int TOTAL_QUERIES = static_cast<int>(query_bytes / query_stride_bytes);
    std::vector<T> all_queries(TOTAL_QUERIES * dim_of_points);
    query_file.read(reinterpret_cast<char*>(all_queries.data()), query_bytes);
    if (!query_file) {
        std::cerr << "Failed to read hotspot query file completely." << std::endl;
        exit(1);
    }
    query_file.close();
    std::cout << "Hotspot query file inferred queries: " << TOTAL_QUERIES
              << " from " << query_bytes << " bytes" << std::endl;

    const char* hotspot_gt_path = std::getenv("ANNS_HOTSPOT_GT_PATH");
    const char* skip_hotspot_gt_env = std::getenv("ANNS_HOTSPOT_SKIP_GT");
    const bool skip_hotspot_gt =
        (skip_hotspot_gt_env != nullptr && skip_hotspot_gt_env[0] != '\0' &&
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
            int* start_ptr = gt_full_data.data() + i * (hotspot_groundtruth_k + 1) + 1;
            groundtruth_hotspot[i] =
                std::vector<int>(start_ptr, start_ptr + hotspot_groundtruth_k);
        }
    }

    const int BATCH_SIZE = 10000;
    HotspotAggregateMetrics hotspot_metrics;
    for (int batch_start = 0; batch_start < TOTAL_QUERIES; batch_start += BATCH_SIZE) {
        const int current_batch_size = std::min(BATCH_SIZE, TOTAL_QUERIES - batch_start);
        T* batch_queries = all_queries.data() + static_cast<size_t>(batch_start) * dim_of_points;
        Timer* batch_graph_search = new Timer[4];
        batch_graph_search[0].Start();
        T* d_queries;
        cudaMalloc(&d_queries, current_batch_size * dim_of_points * sizeof(T));
        cudaMemcpy(d_queries, batch_queries,
                   current_batch_size * dim_of_points * sizeof(T),
                   cudaMemcpyHostToDevice);
        CUDA_SYNC_CHECK();
        cout << "Load query done" << endl;
        batch_graph_search[0].Stop();

        Timer entry_search;
        entry_search.Start();
        int* d_enter_cluster;
        cudaMalloc((void**)&d_enter_cluster, current_batch_size * sizeof(int));
        rvq->search<T>(d_queries, current_batch_size, d_enter_cluster, rvq->d_index_->sizes);
        CUDA_SYNC_CHECK();
        entry_search.Stop();
        printGpuMemoryUsage("After rvq->search");

        cudaMallocHost(&results, sizeof(int) * current_batch_size * num_of_topk);
        const int num_of_explored_points = num_of_candidates;
        const int effective_num_of_candidates =
            pow(2.0, ceil(log(num_of_candidates) / log(2)));
        cout << "Parameters:" << endl;
        cout << "           the number of topk = " << num_of_topk << endl;
        cout << "           e = " << effective_num_of_candidates << endl << endl;
        Search(d_data_array, d_queries, results, current_batch_size, num_of_points,
               dim_of_points, degree_of_graph, num_of_topk, effective_num_of_candidates,
               num_of_explored_points, d_enter_cluster, d_rvq_index,
               batch_graph_search, search_width, rvq, base_path, runtime_delta_pq,
               runtime_delta_exact);
        CUDA_SYNC_CHECK();
        std::cout << "Find enter points time: "
                  << entry_search.DurationInMilliseconds() << " ms" << std::endl;
        std::cout << "Transfer data time: "
                  << batch_graph_search[0].DurationInMilliseconds() +
                         batch_graph_search[1].DurationInMilliseconds() +
                         batch_graph_search[3].DurationInMilliseconds()
                  << " ms" << std::endl;
        std::cout << "QPS without RVQ: "
                  << int64_t(double(current_batch_size) /
                             ((batch_graph_search[0].DurationInMilliseconds() +
                               batch_graph_search[1].DurationInMilliseconds() +
                               batch_graph_search[2].DurationInMilliseconds() +
                               batch_graph_search[3].DurationInMilliseconds()) /
                              1000))
                  << std::endl;
        std::cout << "QPS without Transfer: "
                  << int64_t(double(current_batch_size) /
                             ((entry_search.DurationInMilliseconds() +
                               batch_graph_search[2].DurationInMilliseconds()) /
                              1000))
                  << std::endl;
        std::cout << "QPS: "
                  << int64_t(double(current_batch_size) /
                             ((entry_search.DurationInMilliseconds() +
                               batch_graph_search[0].DurationInMilliseconds() +
                               batch_graph_search[1].DurationInMilliseconds() +
                               batch_graph_search[2].DurationInMilliseconds() +
                               batch_graph_search[3].DurationInMilliseconds()) /
                              1000))
                  << std::endl;

#if USE_HOST_CACHE
        h_pc.print_and_reset_round_stats();
        auto idle_start = std::chrono::high_resolution_clock::now();
        h_pc.run_idle_time_partial_eviction();
        auto idle_end = std::chrono::high_resolution_clock::now();
        const double idle_eviction_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(idle_end - idle_start)
                .count();
        std::cout << "函数 run_idle_time_partial_eviction() 的执行时间: "
                  << idle_eviction_ms << " 毫秒" << std::endl;
#else
        const double idle_eviction_ms = 0.0;
#endif

        const double batch_total_elapsed_ms =
            entry_search.DurationInMilliseconds() +
            batch_graph_search[0].DurationInMilliseconds() +
            batch_graph_search[1].DurationInMilliseconds() +
            batch_graph_search[2].DurationInMilliseconds() +
            batch_graph_search[3].DurationInMilliseconds() + idle_eviction_ms;
        hotspot_metrics.total_elapsed_ms += batch_total_elapsed_ms;
        hotspot_metrics.total_queries += current_batch_size;
        std::cout << "Batch [" << batch_start << "-"
                  << batch_start + current_batch_size - 1
                  << "] total time (with idle): " << batch_total_elapsed_ms << " ms"
                  << std::endl;
        std::cout << "Batch [" << batch_start << "-"
                  << batch_start + current_batch_size - 1
                  << "] total QPS (with idle): "
                  << int64_t(double(current_batch_size) /
                             (batch_total_elapsed_ms / 1000.0))
                  << std::endl;

        if (!skip_hotspot_gt) {
            double batch_recall_sum = 0.0;
            long long batch_correct = 0;
            long long batch_truth = 0;
            for (int i = 0; i < current_batch_size; ++i) {
                const int global_idx = batch_start + i;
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
                batch_recall_sum += static_cast<double>(common) / truth_limit;
                batch_correct += common;
                batch_truth += truth_limit;
            }
            const double batch_avg_recall = batch_recall_sum / current_batch_size;
            hotspot_metrics.total_correct += batch_correct;
            hotspot_metrics.total_truth += batch_truth;
            const std::ios::fmtflags old_flags = std::cout.flags();
            const std::streamsize old_precision = std::cout.precision();
            std::cout << std::fixed << std::setprecision(6);
            std::cout << "Batch [" << batch_start << "-"
                      << batch_start + current_batch_size - 1 << "] recall@"
                      << num_of_topk << ": " << batch_avg_recall << std::endl;
            std::cout << "Batch [" << batch_start << "-"
                      << batch_start + current_batch_size - 1 << "] total recall@"
                      << num_of_topk << ": "
                      << (batch_truth > 0
                              ? static_cast<double>(batch_correct) / batch_truth
                              : 0.0)
                      << std::endl;
            std::cout.flags(old_flags);
            std::cout.precision(old_precision);
        }

        cudaFree(d_enter_cluster);
        cudaFree(d_queries);
        cudaFreeHost(results);
        results = nullptr;
        delete[] batch_graph_search;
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
#else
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
    
    Timer rvqSearch;
    rvqSearch.Start();
    int* d_enter_cluster;
    cudaMalloc((void**)&d_enter_cluster, num_of_query * sizeof(int));
    rvq->search<T>(d_queries, num_of_query, d_enter_cluster, rvq->d_index_->sizes);
    CUDA_SYNC_CHECK();
    rvqSearch.Stop();
    printGpuMemoryUsage("After rvq->search");

    cudaMallocHost(&results, sizeof(int) * num_of_query * num_of_topk);
    int num_of_explored_points = num_of_candidates;
    num_of_candidates = pow(2.0, ceil(log(num_of_candidates) / log(2)));
    cout << "Parameters:" << endl;
    cout << "           the number of topk = " << num_of_topk << endl;
    cout << "           e = " << num_of_candidates << endl << endl;
    Search(d_data_array, d_queries, results, num_of_query, num_of_points, 
        dim_of_points, degree_of_graph, num_of_topk, num_of_candidates, num_of_explored_points, 
        d_enter_cluster, d_rvq_index, graphSearch, search_width, rvq,
        base_path, runtime_delta_pq, runtime_delta_exact);
    CUDA_SYNC_CHECK();
    std::cout<<"Find enter points time: "<<rvqSearch.DurationInMilliseconds()<<" ms"<<std::endl;
    std::cout<<"Transfer data time: "<<graphSearch[0].DurationInMilliseconds() + graphSearch[1].DurationInMilliseconds() + graphSearch[3].DurationInMilliseconds()<<" ms"<<std::endl;
    std::cout<<"QPS without RVQ: "<<int64_t(double(num_of_query)/((graphSearch[0].DurationInMilliseconds() 
                                                                + graphSearch[1].DurationInMilliseconds()
                                                                + graphSearch[2].DurationInMilliseconds() 
                                                                + graphSearch[3].DurationInMilliseconds())/1000))<<std::endl;

    std::cout<<"QPS without Transfer: "<<int64_t(double(num_of_query)/((rvqSearch.DurationInMilliseconds() + graphSearch[2].DurationInMilliseconds())/1000))<<std::endl;

    std::cout<<"QPS: "<<int64_t(double(num_of_query)/((rvqSearch.DurationInMilliseconds()+graphSearch[0].DurationInMilliseconds() + 
    graphSearch[1].DurationInMilliseconds() + graphSearch[2].DurationInMilliseconds() + graphSearch[3].DurationInMilliseconds())/1000))<<std::endl;
    
    d_data_array->print_reset_stats();
    
	cudaFree(d_enter_cluster);
	cudaFree(d_queries);
    delete[] graphSearch;
    delete[] query_points;
#endif
    
   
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
                                const std::string& base_path,
                                float runtime_delta_pq,
                                float runtime_delta_exact){
    graphSearch[1].Start();
    int *d_result;
    cudaMalloc(&d_result, sizeof(int) * (num_of_topk * num_of_query_points));
    graphSearch[1].Stop();
    CUDA_SYNC_CHECK();
    printGpuMemoryUsage("After cudaMalloc d_result");

    size_t page_size = PAGE_SIZE_4K;
    size_t element_size = dim_of_point * sizeof(T) + (num_of_neighbors + 1) * sizeof(int);
    size_t num_elements_per_block = page_size / element_size;
    int length_of_block = pow(2.0, ceil(log(int(num_elements_per_block)) / log(2)));
    size_t num_of_blocks = ceil(size_t(total_num_of_points) / num_elements_per_block);
    printf("num_elements_per_block:%lu, length_of_block:%d\n",num_elements_per_block ,length_of_block);
    const std::string starling_root = anns_resolve_starling_root(base_path);
    int *d_num_of_block_accesses = nullptr;
    // cudaMalloc(&d_num_of_block_accesses, size_t(num_of_blocks) * sizeof(int));
    // cudaMemset(d_num_of_block_accesses, 0, size_t(num_of_blocks) * sizeof(int));
    int *h_num_of_block_accesses = new int[num_of_blocks];

    std::ifstream in(starling_root + "/starlingIndex.bin", std::ios::binary);
    int *starling_index = new int[total_num_of_points];
    in.read((char*)starling_index, size_t(total_num_of_points) * sizeof(int));
    in.close();
    int *d_starling_index;
    cudaMalloc(&d_starling_index, size_t(total_num_of_points) * sizeof(int));
    cudaMemcpy(d_starling_index, starling_index, size_t(total_num_of_points) * sizeof(int), cudaMemcpyHostToDevice);
    CUDA_SYNC_CHECK();
    printGpuMemoryUsage("After cudaMalloc d_starling_index");

    std::ifstream block_in(starling_root + "/starlingBlockPrefix.bin", std::ios::binary);
    int *block_prefix = new int[num_of_blocks + 1];
    block_in.read((char*)block_prefix, size_t(num_of_blocks + 1) * sizeof(int));
    block_in.close();
    int *d_block_prefix;
    cudaMalloc(&d_block_prefix, size_t(num_of_blocks + 1) * sizeof(int));
    cudaMemcpy(d_block_prefix, block_prefix, size_t(num_of_blocks + 1) * sizeof(int), cudaMemcpyHostToDevice);
    CUDA_SYNC_CHECK();
    printGpuMemoryUsage("After cudaMalloc d_block_prefix");

    std::ifstream resver_in(starling_root + "/starlingResverIndex.bin", std::ios::binary);
    int* starling_resver_index = nullptr;
    int* d_starling_resver_index = nullptr;
    cudaMallocHost(&starling_resver_index, size_t(total_num_of_points) * sizeof(int));
    resver_in.read((char*)starling_resver_index, size_t(total_num_of_points) * sizeof(int));
    resver_in.close();
    cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_starling_resver_index),
                             starling_resver_index, 0);

    PQ* pq_index = new PQ();
    pq_index->load_from_separate_paths((starling_root + "/_pq_pivots.bin").c_str(),
                                       (starling_root + "/_pq_compressed.bin").c_str());
    
    
    float *d_centroid;
    cudaMalloc(&d_centroid, pq_index->ndims * sizeof(float));
    cudaMemcpy(d_centroid, pq_index->centroid, pq_index->ndims * sizeof(float), cudaMemcpyHostToDevice);
    CUDA_SYNC_CHECK();
    printGpuMemoryUsage("After cudaMalloc d_centroid");

    uint32_t *d_chunk_offsets; 
    cudaMalloc(&d_chunk_offsets, (pq_index->num_of_chunks + 1) * sizeof(uint32_t));
    cudaMemcpy(d_chunk_offsets, pq_index->chunk_offsets, (pq_index->num_of_chunks + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice);
    CUDA_SYNC_CHECK();
    printGpuMemoryUsage("After cudaMalloc d_chunk_offsets");

    uint8_t *d_pq_data; 
    cudaMalloc(&d_pq_data, uint64_t(total_num_of_points) * pq_index->num_of_chunks * sizeof(uint8_t));
    cudaMemcpy(d_pq_data, pq_index->data, uint64_t(total_num_of_points) * pq_index->num_of_chunks * sizeof(uint8_t), cudaMemcpyHostToDevice);
    CUDA_SYNC_CHECK();
    printGpuMemoryUsage("After cudaMalloc d_pq_data");
    
    float *d_pq_tables;
    cudaMalloc(&d_pq_tables, NUM_PQ_CENTROIDS * pq_index->ndims * sizeof(float));
    cudaMemcpy(d_pq_tables, pq_index->tables_tr, NUM_PQ_CENTROIDS * pq_index->ndims * sizeof(float), cudaMemcpyHostToDevice);
    CUDA_SYNC_CHECK();
    printGpuMemoryUsage("After cudaMalloc d_pq_tables");

    float* d_page_min_error = nullptr;
#if ANNS_PREIO_USE_PAGE_MIN_ERROR
    {
        const std::string page_error_path = starling_root + "/pq_page_min_error.bin";
        if (!anns_file_exists(page_error_path)) {
            std::cerr << "Missing per-page PQ error file: " << page_error_path << std::endl;
            exit(1);
        }
        std::ifstream error_in(page_error_path, std::ios::binary | std::ios::ate);
        const std::streamsize error_bytes = error_in.tellg();
        const std::streamsize expected_bytes =
            static_cast<std::streamsize>(num_of_blocks * sizeof(float));
        if (error_bytes < expected_bytes) {
            std::cerr << "Per-page PQ error file too small. expected_bytes=" << expected_bytes
                      << " actual_bytes=" << error_bytes << " path=" << page_error_path << std::endl;
            exit(1);
        }
        error_in.seekg(0, std::ios::beg);
        std::vector<float> h_page_min_error(num_of_blocks);
        error_in.read(reinterpret_cast<char*>(h_page_min_error.data()), expected_bytes);
        error_in.close();
        cudaMalloc(&d_page_min_error, num_of_blocks * sizeof(float));
        cudaMemcpy(d_page_min_error, h_page_min_error.data(),
                   num_of_blocks * sizeof(float), cudaMemcpyHostToDevice);
    }
#endif

    __half* d_vertex_fp16_error = nullptr;
#if ANNS_PREIO_USE_VERTEX_FP16_ERROR
    {
        const std::string vertex_error_path = starling_root + "/pq_vertex_fp16_error.bin";
        if (!anns_file_exists(vertex_error_path)) {
            std::cerr << "Missing per-vertex fp16 PQ error file: " << vertex_error_path << std::endl;
            exit(1);
        }
        std::ifstream error_in(vertex_error_path, std::ios::binary | std::ios::ate);
        const std::streamsize error_bytes = error_in.tellg();
        const std::streamsize expected_bytes =
            static_cast<std::streamsize>(total_num_of_points * sizeof(uint16_t));
        if (error_bytes < expected_bytes) {
            std::cerr << "Per-vertex fp16 PQ error file too small. expected_bytes=" << expected_bytes
                      << " actual_bytes=" << error_bytes << " path=" << vertex_error_path << std::endl;
            exit(1);
        }
        error_in.seekg(0, std::ios::beg);
        cudaMalloc(&d_vertex_fp16_error, size_t(total_num_of_points) * sizeof(__half));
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
            cudaMemcpy(reinterpret_cast<char*>(d_vertex_fp16_error) + copied_bytes,
                       h_chunk.data(), to_read, cudaMemcpyHostToDevice);
            copied_bytes += to_read;
        }
        error_in.close();
    }
#endif


#if INIT_FRENQUENCY_BLOCK
    Timer warmup_time;
    warmup_time.Start();
    int warmup_batch_size = 10000;
    int num_of_warmup_explored_points = 64;
    int num_of_warmup_candidates = pow(2, ceil(log(num_of_warmup_explored_points) / log(2)));
    int num_of_warmup_query;
    int dim_of_warmup_query;
    std::ifstream warmup_in(anns_env_string("ANNS_WARMUP_SAMPLE_PATH", "./warmup_sample.bin"), std::ios::binary);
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
        cudaMalloc(&d_dist_vec, size_t(num_of_batch_query) * NUM_PQ_CENTROIDS * pq_index->num_of_chunks * sizeof(float));
        cudaMemset(d_dist_vec, 0, size_t(num_of_batch_query) * NUM_PQ_CENTROIDS * pq_index->num_of_chunks * sizeof(float));
        populate_chunk_distances<T><<<num_of_batch_query, 32, dim_of_point * sizeof(float)>>>(size_t(num_of_batch_query), size_t(dim_of_warmup_query), pq_index->num_of_chunks, d_warmup_query, 
                                                            d_dist_vec, d_centroid, d_chunk_offsets, d_pq_data, d_pq_tables);
        CUDA_SYNC_CHECK();
        size_t hash_size = 100 * 1024 / sizeof(uint32_t);
        uint32_t* d_hash_table;
        cudaMalloc(&d_hash_table, hash_size * size_t(num_of_batch_query) * sizeof(uint32_t));
        cudaMemset(d_hash_table, 0, hash_size * size_t(num_of_batch_query) * sizeof(uint32_t));
        std::cout <<"Warmup search..." << std::endl;
        cagra_bam_pq_blocksearch_warmup<<<num_of_batch_query, 32, (1 * num_of_neighbors * length_of_block + num_of_warmup_candidates) * sizeof(KernelPair<float, int>)>>>
        (ssd_data->d_array_ptr, total_num_of_points, num_of_neighbors, num_of_warmup_candidates, num_of_warmup_explored_points, 
        1, hash_size, d_hash_table, page_size, num_elements_per_block, element_size, length_of_block, d_dist_vec, 
        d_pq_data, pq_index->num_of_chunks, d_starling_index, d_num_of_block_accesses, d_enter_cluster, d_rvq_index->indices, d_rvq_index->sizes, d_block_prefix);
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

    std::string block_access_dir = anns_env_string("ANNS_BLOCK_ACCESS_DIR", ".");
    string block_accesses_filename = block_access_dir + "/block_accesses_candidates" + to_string(num_of_blocks) + "_times.txt";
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
    
    int num_of_cache_results = 1;
    // int num_of_cache_candidates = 16;
    int num_of_cache_candidates = 1;
    // num_of_cache_results = min(num_of_cache_results, num_of_candidates);
    float *h_cache_data;
    int *h_cache_graph;
    int *h_cache_tags;
    int num_of_cache_points;
    int degree_of_cache_point;
    
    // load_vamana_graph(data_path, graph_path, tags_path, h_cache_data, h_cache_graph, h_cache_tags, num_of_cache_points, degree_of_cache_point);
    // int cache_offset_shift = ceil(log(degree_of_cache_point) / log(2));
    // float *d_cache_data;
    // cudaMalloc(&d_cache_data, size_t(num_of_cache_points) * size_t(dim_of_point) * sizeof(float));
    // cudaMemcpy(d_cache_data, h_cache_data, size_t(num_of_cache_points) * size_t(dim_of_point) * sizeof(float), cudaMemcpyHostToDevice);
    // int *d_cache_graph;
    // cudaMalloc(&d_cache_graph, size_t(num_of_cache_points) * size_t(degree_of_cache_point) * sizeof(int));
    // cudaMemcpy(d_cache_graph, h_cache_graph, size_t(num_of_cache_points) * size_t(degree_of_cache_point) * sizeof(int), cudaMemcpyHostToDevice);
    // int *d_cache_tags;
    // cudaMalloc(&d_cache_tags, size_t(num_of_cache_points) * sizeof(int));
    // cudaMemcpy(d_cache_tags, h_cache_tags, size_t(num_of_cache_points) * sizeof(int), cudaMemcpyHostToDevice);
    int *d_cache_result = nullptr;
    // cudaMalloc(&d_cache_result, size_t(num_of_cache_results) * size_t(num_of_query_points) * sizeof(int)); // hnsw entry points
    // CUDA_SYNC_CHECK();
    // printf("cache points %d, degree: %d, offset: %d\n", num_of_cache_points, degree_of_cache_point, cache_offset_shift);
    // int cache_search_width = 1;
    // Timer search_cache_graph_time;
    // search_cache_graph_time.Start();
    // cagra_in_memory<<<num_of_query_points, 64, ((cache_search_width << cache_offset_shift) + num_of_cache_candidates) * sizeof(KernelPair<float, int>)>>>
    // (d_cache_data, d_query, d_cache_result, d_cache_graph, num_of_cache_points, cache_offset_shift, num_of_cache_candidates, 
    // num_of_cache_results, num_of_cache_candidates, cache_search_width, d_cache_tags);
    // CUDA_SYNC_CHECK();
    // search_cache_graph_time.Stop();
    // std::cout<<"Search cache graph time: "<<search_cache_graph_time.DurationInMilliseconds()<<" ms"<<std::endl;
    
    //Hash
    size_t hash_size = 100 * 1024 / sizeof(uint32_t); // block visited, tested by recall
    uint32_t* d_hash_table;
    cudaMalloc(&d_hash_table, hash_size * size_t(num_of_query_points) * sizeof(uint32_t));
    cudaMemset(d_hash_table, 0, hash_size * size_t(num_of_query_points) * sizeof(uint32_t));
    CUDA_SYNC_CHECK();

    Timer populate_chunk_distances_time;
    populate_chunk_distances_time.Start();
    
    float *d_dist_vec;
    cudaMalloc(&d_dist_vec, size_t(num_of_query_points) * NUM_PQ_CENTROIDS * pq_index->num_of_chunks * sizeof(float));
    cudaMemset(d_dist_vec, 0, size_t(num_of_query_points) * NUM_PQ_CENTROIDS * pq_index->num_of_chunks * sizeof(float));
    populate_chunk_distances<T><<<num_of_query_points, 32, dim_of_point * sizeof(float)>>>(size_t(num_of_query_points), size_t(dim_of_point), pq_index->num_of_chunks, d_query, 
                                                          d_dist_vec, d_centroid, d_chunk_offsets, d_pq_data, d_pq_tables);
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
    #if USE_HOST_CACHE && SEARCH_HOT_SPOT
    graphSearch[2].Start();
    cagra_gmt_pq_blocksearch<T><<<num_of_query_points, 32, ((search_width * num_of_neighbors) * length_of_block + num_of_candidates + final_num_of_candidates + num_of_points_to_sort) * sizeof(KernelPair<float, int>),stream_mngr->kernel_stream>>>/*,stream_mngr->kernel_stream>>>*/
    (ssd_data->d_array_ptr, d_query, d_result, total_num_of_points, num_of_neighbors, num_of_candidates, final_num_of_candidates, num_of_topk, num_of_points_to_sort, 
    num_of_explored_points, search_width, d_enter_cluster, d_rvq_index->indices, d_rvq_index->sizes, hash_size, d_hash_table, page_size, num_elements_per_block,
    element_size, length_of_block, d_time_breakdown, IO_count, d_dist_vec, d_pq_data, pq_index->num_of_chunks, d_starling_index, 
    d_cache_result, num_of_cache_results, d_num_of_block_accesses, d_block_prefix);
    #else
    graphSearch[2].Start();
    cagra_bam_pq_blocksearch_bpf<T><<<num_of_query_points, 32, ((search_width * num_of_neighbors) * length_of_block + num_of_candidates + final_num_of_candidates + num_of_points_to_sort) * sizeof(KernelPair<float, int>)>>>/*,stream_mngr->kernel_stream>>>*/
    (ssd_data->d_array_ptr, d_query, d_result, total_num_of_points, num_of_neighbors, num_of_candidates, final_num_of_candidates, num_of_topk, num_of_points_to_sort, 
    num_of_explored_points, search_width, d_enter_cluster, d_rvq_index->indices, d_rvq_index->sizes, hash_size, d_hash_table, page_size, num_elements_per_block,
    element_size, length_of_block, d_time_breakdown, IO_count, d_dist_vec, d_pq_data, pq_index->num_of_chunks, d_starling_index,
    d_cache_result, num_of_cache_results, d_num_of_block_accesses, d_cache_map, d_host_block_cache_ptr, d_block_prefix,
    d_actual_page_read_count, d_skipped_page_count,
    d_page_min_error, d_vertex_fp16_error,
    d_starling_resver_index,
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
        h_result[i] = starling_resver_index[h_result[i]];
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
    CUDA_SYNC_CHECK();
    size_t avg_actual_page_reads = 0;
    size_t avg_skipped_pages = 0;
    size_t avg_skipped_exact_vertices = 0;
    for (int i = 0; i < num_of_query_points; ++i) {
        avg_actual_page_reads += h_actual_page_read_count[i];
        avg_skipped_pages += h_skipped_page_count[i];
        avg_skipped_exact_vertices += h_skipped_exact_vertex_count[i];
    }
    cout << "average actual page reads: "
         << double(avg_actual_page_reads) / double(num_of_query_points) << endl;
    cout << "average skipped pages: "
         << double(avg_skipped_pages) / double(num_of_query_points) << endl;
    cout << "average skipped exact vertices: "
         << double(avg_skipped_exact_vertices) / double(num_of_query_points) << endl;
    CUDA_SYNC_CHECK();

    cudaFree(d_result);
    cudaFree(d_starling_index);
    cudaFree(d_block_prefix);
    cudaFree(d_centroid);
    cudaFree(d_chunk_offsets);
    cudaFree(d_pq_data);
    cudaFree(d_pq_tables);
    cudaFree(d_hash_table);
    cudaFree(d_time_breakdown);
    cudaFree(d_dist_vec);
    cudaFree(IO_count);
    cudaFree(d_actual_page_read_count);
    cudaFree(d_skipped_page_count);
    cudaFree(d_skipped_exact_vertex_count);
    if (d_page_min_error != nullptr) cudaFree(d_page_min_error);
    if (d_vertex_fp16_error != nullptr) cudaFree(d_vertex_fp16_error);

    delete[] h_actual_page_read_count;
    delete[] h_skipped_page_count;
    delete[] h_skipped_exact_vertex_count;
    delete[] h_num_of_block_accesses;
    delete[] starling_index;
    delete[] block_prefix;
    cudaFreeHost(starling_resver_index);
    delete pq_index;
    
}
