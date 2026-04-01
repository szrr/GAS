#include <stdio.h>
#include <string.h>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <ctime>
#include "search.cuh"

#define READ_ALL_PAGES 0

// #define PREFETCH 1
// #define READ_BY_FREQUENCY 1

using namespace std;

#define CUDA_SYNC_CHECK()                                                      \
    {                                                                          \
        cudaDeviceSynchronize();                                               \
        cudaError_t res = cudaGetLastError();                                  \
        if (res != cudaSuccess) {                                              \
            fprintf(stderr, "error (%s: line %d): %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(res));                                  \
            exit(2);                                                           \
        }                                                                      \
    }

const char* get_current_time() {
    static char time_str[9];  // 存储"HH:MM:SS"格式（8字符+终止符）
    time_t now = time(nullptr);
    struct tm* local_time = localtime(&now);
    snprintf(time_str, sizeof(time_str), "%02d:%02d:%02d", 
             local_time->tm_hour, local_time->tm_min, local_time->tm_sec);
    return time_str;
}

void LoadGroundtruth(int* &groundtruth, string groundtruth_path, int &k_of_groundtruth){

    ifstream in_descriptor(groundtruth_path, std::ios::binary);
    if (!in_descriptor.is_open()) {
        cout << "the file path is wrong." << endl;
        exit(-1);
    }
    in_descriptor.seekg(0, std::ios::end);
    const std::streamoff file_size = in_descriptor.tellg();
    in_descriptor.seekg(0, std::ios::beg);

    int first = 0;
    int second = 0;
    in_descriptor.read((char*)&first, 4);
    in_descriptor.read((char*)&second, 4);
    in_descriptor.seekg(0, std::ios::beg);

    const bool looks_like_ivecs =
        first > 0 &&
        file_size >= static_cast<std::streamoff>((first + 1) * sizeof(int)) &&
        (file_size % static_cast<std::streamoff>((first + 1) * sizeof(int)) == 0);

    if (looks_like_ivecs) {
        k_of_groundtruth = first;
        int num_of_points =
            static_cast<int>(file_size / ((k_of_groundtruth + 1) * sizeof(int)));
        cout<<"k_of_groundtruth: "<<k_of_groundtruth<<" query_num: "<<num_of_points<<endl;
        cudaMallocHost(&groundtruth,
                       size_t(num_of_points) * size_t(k_of_groundtruth) * sizeof(int));
        for (int i = 0; i < num_of_points; i++) {
            int row_k = 0;
            in_descriptor.read((char*)&row_k, 4);
            if (row_k != k_of_groundtruth) {
                cout << "groundtruth row width mismatch." << endl;
                exit(-1);
            }
            in_descriptor.read((char*)(groundtruth + i * k_of_groundtruth),
                               size_t(k_of_groundtruth) * sizeof(int));
        }
    } else {
        int num_of_points = 0;
        in_descriptor.read((char*)&num_of_points, 4);
        in_descriptor.read((char*)&k_of_groundtruth, 4);
        cout<<"k_of_groundtruth: "<<k_of_groundtruth<<" query_num: "<<num_of_points<<endl;
        cudaMallocHost(&groundtruth,
                       size_t(num_of_points) * size_t(k_of_groundtruth) * sizeof(int));
        in_descriptor.read((char*)(groundtruth),
                           size_t(num_of_points) * size_t(k_of_groundtruth) * sizeof(int));
    }
    in_descriptor.close();

}

void ComputeRecall(int* results, int* groundtruth, int num_of_queries, int num_of_topk, int k_of_groundtruth, int num_of_topk_, float &recall){
    int num_of_right_candidates = 0;

    for (int i = 0; i < num_of_queries; i++) {
        for (int j = 0; j < num_of_topk; j++) {
            int crt_candidate_id = results[i * num_of_topk_ + j];
            int* position_of_candidate = NULL;
            // position_of_candidate = find(groundtruth + i * k_of_groundtruth, groundtruth + i * k_of_groundtruth + num_of_topk, crt_candidate_id);
            position_of_candidate = find(groundtruth + i * k_of_groundtruth, groundtruth + i * k_of_groundtruth + num_of_topk, crt_candidate_id);
            if (position_of_candidate != groundtruth + i * k_of_groundtruth + num_of_topk) {
                num_of_right_candidates++;
            }
        }
        /*if(i == 0){
            for (int j = 0; j < num_of_topk; j++) {
                int crt_candidate_id = results[i * num_of_topk_ + j];
                cout<<crt_candidate_id<<" ";
            }
            cout<<endl;
            for (int j = 0; j < num_of_topk; j++) {
                cout<<groundtruth[i * k_of_groundtruth + j]<<" ";
            }
             cout<<endl;
        }*/
    }

    recall = (float)num_of_right_candidates / (num_of_queries * num_of_topk);
}

void readData(string path, int dim, int num, float* data, int start_loc){
    ifstream in_descriptor(path, std::ios::binary);
    
    if (!in_descriptor.is_open()) {
        exit(1);
    }
    //in_descriptor.seekg(0, std::ios::beg);
    for (int i = 0; i < num; i++) {
        unsigned char tmp_data[dim];
        in_descriptor.seekg(4, std::ios::cur);
        in_descriptor.read((char*)(tmp_data), dim);
        for(int l = 0;l < dim; l++){
            data[start_loc * dim + i * dim + l] = float(tmp_data[l]);
        }
    }

    in_descriptor.close();
}

void readSubgraphData(float* data, int dim, int num_of_subgraph, int* pre_fix_of_subgraph_size){
    const std::string subdata_dir = anns_subdata_dir();
    for(int i = 0; i < num_of_subgraph; i++){
        ostringstream data_filename;
        data_filename << "subData" << std::setw(4) << std::setfill('0') << i << ".bin";
        string data_path = anns_path_join(subdata_dir, data_filename.str());
        readData(data_path, dim, pre_fix_of_subgraph_size[i+1] - pre_fix_of_subgraph_size[i] ,data, pre_fix_of_subgraph_size[i]);
    }
}

// template <typename T>
// void read_data_point(const std::string& filepath, size_t target_id, size_t dim, size_t degree, size_t numElementsPerBlock) {
//     // 打开文件
//     std::ifstream file(filepath, std::ios::binary);
//     if (!file.is_open()) {
//         std::cerr << "Failed to open the file!" << std::endl;
//         return;
//     }
//     size_t page_size = 4096;
//     size_t data_point_size = (dim + degree) * sizeof(T);

//     size_t target_offset = (target_id / numElementsPerBlock) * page_size + (target_id % numElementsPerBlock) * (dim + degree) * sizeof(T);

//     // 将文件指针移动到目标数据点的位置
//     file.seekg(target_offset, std::ios::beg);
//     if (!file) {
//         std::cerr << "Error seeking to the desired position!" << std::endl;
//         file.close();
//         return;
//     }

//     std::vector<char> elements((dim + degree) * sizeof(T));
//     file.read(reinterpret_cast<char*>(elements.data()), data_point_size);
//     printf("Offste: %lu\n", target_offset / sizeof(T));
//     // 输出读取的n个元素
//     if (file) {
//         std::cout << "Data for ID " << target_id << ": ";
//         for (int i = 0; i < dim; i++) { 
//             float* data = reinterpret_cast<float*>(elements.data());
//             printf("%f ", data[i]);
//         }
//         std::cout << std::endl;
//         std::cout << "Neighbors for ID " << target_id << ": ";
//         for(int i = 0; i < degree; i++){
//             int* neighbors = reinterpret_cast<int*>(elements.data() + dim * sizeof(float));
//             printf("%d ", neighbors[i]);
//         }
//         std::cout << std::endl;
//     } else {
//         std::cerr << "Error reading data!" << std::endl;
//     }

//     // 文件关闭
//     file.close();
// }
template <typename T>
void read_data_point(const std::string& filepath, size_t target_id, size_t n, size_t offset) {
    // 打开文件
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open the file!" << std::endl;
        return;
    }
    // 计算目标数据点的偏移量
    // 假设文件中的每个数据点由n个元素组成，元素类型为T
    // 每个数据点的大小为 n * sizeof(T)
    size_t data_point_size = n * sizeof(T);

    // 计算目标数据点的位置
    size_t target_offset = offset + target_id * data_point_size;

    // 将文件指针移动到目标数据点的位置
    file.seekg(target_offset, std::ios::beg);
    if (!file) {
        std::cerr << "Error seeking to the desired position!" << std::endl;
        file.close();
        return;
    }

    // 读取n个元素
    std::vector<T> elements(n);
    file.read(reinterpret_cast<char*>(elements.data()), data_point_size);
    printf("Offste: %lu\n", target_offset / sizeof(T));
    // 输出读取的n个元素
    if (file) {
        std::cout << "Data for ID " << target_id << ": ";
        for (const auto& elem : elements) {
            std::cout << elem << " ";
        }
        std::cout << std::endl;
    } else {
        std::cerr << "Error reading data!" << std::endl;
    }

    // 文件关闭
    file.close();
}

__global__ void read_test(array_d_t<char> *ssd_data, size_t num_of_page_to_read_per_warp, size_t offset){
    size_t t_id = threadIdx.x;
    size_t b_id = size_t(blockIdx.x);
    size_t size_of_block = blockDim.x;
    size_t size_of_warp = 32;
    size_t size_of_grid = gridDim.x;
    size_t lane_id = size_t(threadIdx.x) % size_t(size_of_warp);
    size_t warp_id = threadIdx.x / size_of_warp;
    size_t warp_size = size_of_block / size_of_warp;
    for(size_t i = 0; i < num_of_page_to_read_per_warp; i++){
        size_t idx = size_of_grid * warp_size * i + b_id * warp_size + warp_id;
        char target = (*ssd_data)[idx * offset];
        // if(b_id == 0){
        //     printf("t_id : %lu\n", t_id);
        // }
    }
}

__global__ void read_first_element(array_d_t<char> *ssd_data, size_t page_num) {
    size_t block_id = blockIdx.x;
    // if (threadIdx.x == 0 && block_id % 1024 == 0)
    //     printf("start %lu block\n", block_id);
    if (block_id < page_num) {
        // 计算当前页的起始地址
        size_t offset = (size_t)block_id * 4096;
        // 读取当前页的第一个 float 元素
        char first_element = (*ssd_data)[offset];
        // 简单打印读取的元素，实际应用中可以根据需求处理
        // printf("Block %lu read first float: %f\n", block_id, first_float);
    }
    // if (threadIdx.x == 0 && block_id % 1024 == 0)
    //     printf("finish %lu block\n", block_id);
}

__global__ void debug_dump_logical_block(array_d_t<char>* ssd_data,
                                         size_t logical_block_id,
                                         int dim,
                                         int max_points_to_dump) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    constexpr size_t page_size = 4096;
    const size_t int_offset = logical_block_id * page_size / sizeof(int);
    auto* ints = reinterpret_cast<array_d_t<int>*>(ssd_data);
    printf("[ANNS_DEBUG_DUMP_BLOCK] logical_block=%llu int_offset=%llu\n",
           (unsigned long long)logical_block_id,
           (unsigned long long)int_offset);
    printf("[ANNS_DEBUG_DUMP_BLOCK] first16ints:");
    for (int k = 0; k < 16; ++k) {
        printf(" %d", (*ints)[int_offset + k]);
    }
    printf("\n");

    const int degree_offset = dim;
    const int ints_per_record = dim + 1 + 64;
    for (int i = 0; i < max_points_to_dump; ++i) {
        const int rec_base = int_offset + i * ints_per_record;
        const int degree = (*ints)[rec_base + degree_offset];
        printf("[ANNS_DEBUG_DUMP_BLOCK] rec=%d degree=%d nbr0=%d nbr1=%d\n",
               i, degree, (*ints)[rec_base + degree_offset + 1],
               (*ints)[rec_base + degree_offset + 2]);
    }
}

enum class DataType { INT8, UINT8, FLOAT32 };
DataType parse_type(const std::string& str) {
    if (str == "int8") return DataType::INT8;
    if (str == "uint8") return DataType::UINT8;
    if (str == "float") return DataType::FLOAT32;
    throw std::invalid_argument("Unsupported data type: " + str);
}

void print_query_usage(const char* prog) {
#if ANNS_ENABLE_SEARCH
    std::cerr << "Usage: " << prog
              << " <base_path> <query_path> <graph_path> <groundtruth_path> <rvq_path>"
              << " <num_candidates> <search_width> <topk> <num_points> <dim> <degree>"
              << " <max_page_size> <num_queues> <queue_depth> <num_block> <page_size>"
              << " <num_coarse_centroids> <num_fine_centroids> <data_type> <hotspot_query_path>"
              << " [delta_pq] [delta_exact] [evict_threshold]"
              << std::endl;
#else
    std::cerr << "Write-only mode supports either:" << std::endl;
    std::cerr << "  " << prog
              << " <base_path> <query_path> <graph_path> <groundtruth_path>"
              << " <num_candidates> <search_width> <topk> <num_points> <dim> <degree>"
              << " <max_page_size> <num_queues> <queue_depth> <num_block> <page_size>"
              << std::endl;
    std::cerr << "or the full search-mode argument list." << std::endl;
#endif
}

int main(int argc,char** argv){
    cudaSetDevice(0);
    string base_path;
    string query_path;
    string graph_path;
    string groundtruth_path;
    string Centroids_path;
    string data_type = "float";
    string hotspot_query_path;
    float runtime_delta_pq = float(ANNS_PREIO_DELTA);
    float runtime_delta_exact = float(ANNS_PAGE_FILTER_DELTA);
    int num_of_candidates = 0;
    int search_width = 0;
    int num_of_topk = 0;
    int num_of_points = 0;
    int dim_of_points = 0;
    int degree_of_graph = 0;
    size_t max_page_size = 0;
    size_t num_of_queues = 0;
    size_t depth_of_queue = 0;
    size_t num_of_block = 0;
    size_t page_size = 0;
    int numCoarseCentroids = 0;
    int numFineCentroids = 0;
#if USE_HOST_CACHE
    uint32_t runtime_evict_threshold = EVICT_THRESHOLD;
#else
    uint32_t runtime_evict_threshold = 0;
#endif

#if ANNS_ENABLE_SEARCH
    if (argc != 21 && argc != 22 && argc != 23 && argc != 24) {
        print_query_usage(argv[0]);
        return 1;
    }
    base_path = argv[1];
    query_path = argv[2];
    graph_path = argv[3];
    groundtruth_path = argv[4];
    Centroids_path = argv[5];
    num_of_candidates = atoi(argv[6]);
    search_width = atoi(argv[7]);
    num_of_topk = atoi(argv[8]);
    num_of_points = atoi(argv[9]);
    dim_of_points = atoi(argv[10]);
    degree_of_graph = atoi(argv[11]);
    max_page_size = stoul(argv[12]);
    num_of_queues = stoul(argv[13]);
    depth_of_queue = stoul(argv[14]);
    num_of_block = stoul(argv[15]);
    page_size = stoul(argv[16]);
    numCoarseCentroids = atoi(argv[17]);
    numFineCentroids = atoi(argv[18]);
    data_type = argv[19];
    hotspot_query_path = argv[20];
    if (argc >= 22) {
        runtime_delta_pq = std::stof(argv[21]);
    }
    if (argc >= 23) {
        runtime_delta_exact = std::stof(argv[22]);
    }
    if (argc >= 24) {
        runtime_evict_threshold = static_cast<uint32_t>(std::stoul(argv[23]));
    }
#else
    if (argc == 16) {
        base_path = argv[1];
        query_path = argv[2];
        graph_path = argv[3];
        groundtruth_path = argv[4];
        num_of_candidates = atoi(argv[5]);
        search_width = atoi(argv[6]);
        num_of_topk = atoi(argv[7]);
        num_of_points = atoi(argv[8]);
        dim_of_points = atoi(argv[9]);
        degree_of_graph = atoi(argv[10]);
        max_page_size = stoul(argv[11]);
        num_of_queues = stoul(argv[12]);
        depth_of_queue = stoul(argv[13]);
        num_of_block = stoul(argv[14]);
        page_size = stoul(argv[15]);
    } else if (argc == 21) {
        base_path = argv[1];
        query_path = argv[2];
        graph_path = argv[3];
        groundtruth_path = argv[4];
        Centroids_path = argv[5];
        num_of_candidates = atoi(argv[6]);
        search_width = atoi(argv[7]);
        num_of_topk = atoi(argv[8]);
        num_of_points = atoi(argv[9]);
        dim_of_points = atoi(argv[10]);
        degree_of_graph = atoi(argv[11]);
        max_page_size = stoul(argv[12]);
        num_of_queues = stoul(argv[13]);
        depth_of_queue = stoul(argv[14]);
        num_of_block = stoul(argv[15]);
        page_size = stoul(argv[16]);
        numCoarseCentroids = atoi(argv[17]);
        numFineCentroids = atoi(argv[18]);
        data_type = argv[19];
        hotspot_query_path = argv[20];
    } else {
        print_query_usage(argv[0]);
        return 1;
    }
#endif

    int* groundtruth = NULL;
    int k_of_groundtruth = 0;
#if ANNS_ENABLE_SEARCH
    LoadGroundtruth(groundtruth, groundtruth_path, k_of_groundtruth);
#endif

    Settings settings;
    settings.pageSize = page_size;
    settings.maxPageCacheSize = max_page_size;
    settings.numQueues = num_of_queues;
    settings.queueDepth = depth_of_queue;
    std::vector<Controller *> ctrls(settings.n_ctrls);
    const std::string ctrl_path = anns_nvme_device_path();
    const char *const ctrls_paths[] = {ctrl_path.c_str()};
    ctrls[0] = new Controller(ctrls_paths[0], settings.nvmNamespace,
                              settings.cudaDevice, settings.queueDepth,
                              settings.numQueues);
    const DataType parsed_type = parse_type(data_type);
    size_t point_component_size = sizeof(float);
    switch (parsed_type) {
        case DataType::INT8:
            point_component_size = sizeof(int8_t);
            break;
        case DataType::UINT8:
            point_component_size = sizeof(uint8_t);
            break;
        case DataType::FLOAT32:
            point_component_size = sizeof(float);
            break;
    }
    size_t elementSize = dim_of_points * point_component_size + degree_of_graph * sizeof(int) + sizeof(int);
    size_t numElementsPerBlock = settings.pageSize / elementSize;
    size_t remainingSpace = settings.pageSize - numElementsPerBlock * elementSize;
    size_t data_pages = (num_of_points + numElementsPerBlock - 1) / numElementsPerBlock;
    size_t totalSize = settings.pageSize * data_pages;
    size_t num_of_data_elements = totalSize / sizeof(char);
    // initialize GPU page cacahe
    uint64_t pc_pages =  settings.maxPageCacheSize / settings.pageSize;
    
    printf("pageSize %d, pageNum %d, cudaDevice %d\n", settings.pageSize, pc_pages, settings.cudaDevice);
#if USE_HOST_CACHE
    #if HOT_SPOT_OPT
    page_cache_t h_pc(settings.pageSize, pc_pages, settings.cudaDevice, ctrls[0][0], (uint64_t)16, ctrls, runtime_evict_threshold); //, data_pages
    #else
    page_cache_t h_pc(settings.pageSize, pc_pages, settings.cudaDevice, ctrls[0][0], (uint64_t)16, ctrls, runtime_evict_threshold);
    #endif
#else
    page_cache_t h_pc(settings.pageSize, pc_pages, settings.cudaDevice, ctrls[0][0], (uint64_t)16, ctrls);
#endif
    page_cache_d_t *d_pc = (page_cache_d_t *)(h_pc.d_pc_ptr);

    int* results = NULL;
    int num_of_query;
    switch (parsed_type) {
        case DataType::INT8:
            ssdSearch<int8_t>(base_path, query_path, graph_path, Centroids_path, num_of_candidates, search_width, num_of_topk, num_of_points, dim_of_points, degree_of_graph, numCoarseCentroids, numFineCentroids, 
                h_pc, d_pc, results, num_of_query, settings, pc_pages, ctrls, hotspot_query_path,
                runtime_delta_pq, runtime_delta_exact);
            break;
        case DataType::UINT8:
            ssdSearch<uint8_t>(base_path, query_path, graph_path, Centroids_path, num_of_candidates, search_width, num_of_topk, num_of_points, dim_of_points, degree_of_graph, numCoarseCentroids, numFineCentroids,
                h_pc, d_pc, results, num_of_query, settings, pc_pages, ctrls, hotspot_query_path,
                runtime_delta_pq, runtime_delta_exact);
            break;
        case DataType::FLOAT32:
            ssdSearch<float>(base_path, query_path, graph_path, Centroids_path, num_of_candidates, search_width, num_of_topk, num_of_points, dim_of_points, degree_of_graph, numCoarseCentroids, numFineCentroids, 
                h_pc, d_pc, results, num_of_query, settings, pc_pages, ctrls, hotspot_query_path,
                runtime_delta_pq, runtime_delta_exact);
            break;
    }
	
    CUDA_SYNC_CHECK();
#if ANNS_ENABLE_SEARCH
    float recall = 0;
    ComputeRecall(results, groundtruth, num_of_query, num_of_topk, k_of_groundtruth, num_of_topk, recall);
    cout << "Recall: " << recall << endl;
    CUDA_SYNC_CHECK();
#else
    cout << "Write-only mode complete; recall is skipped." << endl;
#endif

    ctrls[0]->print_reset_stats();
    h_pc.print_tier_access_stats();
#if USE_HOST_CACHE
    std::cout << "Total Pages Evicted: " << h_pc.get_total_evictions() << std::endl;
#else
    std::cout << "Total Pages Evicted: 0" << std::endl;
#endif
    // delete host_cache;

    return 0;
}
