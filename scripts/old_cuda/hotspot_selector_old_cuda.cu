#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <curand_kernel.h>

#define CUDA_CHECK(call)                                                       \
do {                                                                           \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
        fprintf(stderr, "CUDA Error in %s at line %d: %s\n",                   \
                __FILE__, __LINE__, cudaGetErrorString(err));                  \
        exit(EXIT_FAILURE);                                                    \
    }                                                                          \
} while (0)

namespace {

constexpr int MAX_DIMS = 128;
constexpr long long DEFAULT_TOTAL_POINTS = 1000000000LL;
constexpr int DEFAULT_BATCH_SIZE = 1048576;
constexpr int MAX_SELECTED = 100000;
constexpr int SAMPLE_SIZE = 100000;

enum class SourceType { Float32, Int8, UInt8 };
enum class SourceFormat { Raw, XBin, Vecs };

struct DatasetSpec {
    int dims = 128;
    long long total_points = DEFAULT_TOTAL_POINTS;
    SourceType type = SourceType::Float32;
    SourceFormat format = SourceFormat::Raw;
    size_t global_header_bytes = 0;
    size_t per_vector_header_bytes = 0;
    size_t record_bytes = 0;
};

SourceType parse_source_type(const std::string& name) {
    if (name == "float" || name == "float32") {
        return SourceType::Float32;
    }
    if (name == "int8") {
        return SourceType::Int8;
    }
    if (name == "uint8") {
        return SourceType::UInt8;
    }
    throw std::invalid_argument("Unsupported source type: " + name);
}

DatasetSpec make_dataset_spec(int dims,
                              long long total_points,
                              const std::string& source_type_name,
                              const std::string& format_name) {
    DatasetSpec spec;
    spec.dims = dims;
    spec.total_points = total_points;
    spec.type = parse_source_type(source_type_name);

    if (format_name == "rawf32") {
        spec.format = SourceFormat::Raw;
        spec.global_header_bytes = 0;
        spec.record_bytes = static_cast<size_t>(dims) * sizeof(float);
    } else if (format_name == "fbin") {
        spec.format = SourceFormat::XBin;
        spec.global_header_bytes = 8;
        spec.record_bytes = static_cast<size_t>(dims) * sizeof(float);
    } else if (format_name == "i8bin" || format_name == "u8bin") {
        spec.format = SourceFormat::XBin;
        spec.global_header_bytes = 8;
        spec.record_bytes = static_cast<size_t>(dims);
    } else if (format_name == "bvecs") {
        spec.format = SourceFormat::Vecs;
        spec.global_header_bytes = 0;
        spec.per_vector_header_bytes = 4;
        spec.record_bytes = static_cast<size_t>(dims) + 4;
    } else if (format_name == "fvecs") {
        spec.format = SourceFormat::Vecs;
        spec.global_header_bytes = 0;
        spec.per_vector_header_bytes = 4;
        spec.record_bytes = static_cast<size_t>(dims) * sizeof(float) + 4;
    } else {
        throw std::invalid_argument("Unsupported dataset format: " + format_name);
    }

    return spec;
}

size_t payload_bytes(const DatasetSpec& spec) {
    if (spec.type == SourceType::Float32) {
        return static_cast<size_t>(spec.dims) * sizeof(float);
    }
    return static_cast<size_t>(spec.dims);
}

void convert_record_to_float(const DatasetSpec& spec, const char* src, float* dst) {
    if (spec.type == SourceType::Float32) {
        const float* src_float = reinterpret_cast<const float*>(src);
        for (int i = 0; i < spec.dims; ++i) {
            dst[i] = src_float[i];
        }
        return;
    }

    if (spec.type == SourceType::Int8) {
        const int8_t* src_i8 = reinterpret_cast<const int8_t*>(src);
        for (int i = 0; i < spec.dims; ++i) {
            dst[i] = static_cast<float>(src_i8[i]);
        }
        return;
    }

    const uint8_t* src_u8 = reinterpret_cast<const uint8_t*>(src);
    for (int i = 0; i < spec.dims; ++i) {
        dst[i] = static_cast<float>(src_u8[i]);
    }
}

bool read_point_at(std::ifstream& ifs,
                   long long point_index,
                   const DatasetSpec& spec,
                   float* dst) {
    std::vector<char> row(spec.record_bytes);
    const std::streamoff offset =
        static_cast<std::streamoff>(spec.global_header_bytes +
                                    static_cast<size_t>(point_index) * spec.record_bytes);

    ifs.clear();
    ifs.seekg(offset, std::ios::beg);
    if (!ifs.good()) {
        return false;
    }

    ifs.read(row.data(), static_cast<std::streamsize>(row.size()));
    if (ifs.gcount() != static_cast<std::streamsize>(row.size())) {
        return false;
    }

    const char* payload = row.data();
    if (spec.format == SourceFormat::Vecs) {
        int file_dim = 0;
        std::memcpy(&file_dim, row.data(), sizeof(int));
        if (file_dim != spec.dims) {
            throw std::runtime_error("Per-vector dim header mismatch: expected " +
                                     std::to_string(spec.dims) + ", got " +
                                     std::to_string(file_dim));
        }
        payload += spec.per_vector_header_bytes;
    }

    convert_record_to_float(spec, payload, dst);
    return true;
}

int read_batch(std::ifstream& ifs,
               std::vector<float>& batch_vectors,
               int batch_size,
               const DatasetSpec& spec) {
    const size_t bytes_to_read = static_cast<size_t>(batch_size) * spec.record_bytes;
    std::vector<char> raw(bytes_to_read);
    ifs.read(raw.data(), static_cast<std::streamsize>(bytes_to_read));
    const size_t bytes_read = static_cast<size_t>(ifs.gcount());
    const int points_read = static_cast<int>(bytes_read / spec.record_bytes);
    if (points_read <= 0) {
        batch_vectors.clear();
        return 0;
    }

    batch_vectors.resize(static_cast<size_t>(points_read) * spec.dims);
    for (int i = 0; i < points_read; ++i) {
        const char* record = raw.data() + static_cast<size_t>(i) * spec.record_bytes;
        const char* payload = record;
        if (spec.format == SourceFormat::Vecs) {
            int file_dim = 0;
            std::memcpy(&file_dim, record, sizeof(int));
            if (file_dim != spec.dims) {
                throw std::runtime_error("Per-vector dim header mismatch in batch read");
            }
            payload += spec.per_vector_header_bytes;
        }
        convert_record_to_float(spec, payload,
                                batch_vectors.data() + static_cast<size_t>(i) * spec.dims);
    }
    return points_read;
}

std::pair<float, float> safe_min_max(const std::vector<float>& values) {
    if (values.empty()) {
        return {0.0f, 0.0f};
    }
    float min_val = values[0];
    float max_val = values[0];
    for (float val : values) {
        min_val = std::min(min_val, val);
        max_val = std::max(max_val, val);
    }
    return {min_val, max_val};
}

void save_all_data(const std::string& save_path,
                   const std::vector<float>& selected_dists,
                   const std::vector<int>& selected_indices,
                   const std::vector<float>& sample_dists) {
    std::ofstream dist_file(save_path + "/selected_distances.bin", std::ios::binary);
    dist_file.write(reinterpret_cast<const char*>(selected_dists.data()),
                    static_cast<std::streamsize>(selected_dists.size() * sizeof(float)));

    std::ofstream idx_file(save_path + "/selected_indices.bin", std::ios::binary);
    idx_file.write(reinterpret_cast<const char*>(selected_indices.data()),
                   static_cast<std::streamsize>(selected_indices.size() * sizeof(int)));

    std::ofstream sample_file(save_path + "/sample_distances.bin", std::ios::binary);
    sample_file.write(reinterpret_cast<const char*>(sample_dists.data()),
                      static_cast<std::streamsize>(sample_dists.size() * sizeof(float)));
}

}  // namespace

__global__ void setup_curand_kernel(curandState* states, unsigned long long seed, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        curand_init(seed, idx, 0, &states[idx]);
    }
}

__global__ void compute_min_distance(const float* vectors,
                                     const float* hotspots,
                                     float* min_distances,
                                     int num_vectors,
                                     int k,
                                     int dims) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vectors) {
        return;
    }

    __shared__ float s_hotspots[3 * MAX_DIMS];
    if (threadIdx.x < k * dims) {
        s_hotspots[threadIdx.x] = hotspots[threadIdx.x];
    }
    __syncthreads();

    const float* p_vector = vectors + static_cast<size_t>(idx) * dims;
    float min_sq_dist = FLT_MAX;
    for (int i = 0; i < k; ++i) {
        const float* p_hotspot = s_hotspots + static_cast<size_t>(i) * dims;
        float current_sq_dist = 0.0f;
        for (int j = 0; j < dims; ++j) {
            float diff = p_vector[j] - p_hotspot[j];
            current_sq_dist += diff * diff;
        }
        min_sq_dist = fminf(min_sq_dist, current_sq_dist);
    }
    min_distances[idx] = sqrtf(min_sq_dist);
}

__global__ void select_points_kernel(const float* d_batch_vectors,
                                     const float* d_hotspots,
                                     curandState* d_rand_states,
                                     int* d_global_selection_count,
                                     float* d_selected_distances,
                                     int* d_selected_indices,
                                     int* d_selected_count,
                                     int num_vectors_in_batch,
                                     int k,
                                     int dims,
                                     float global_min_distance,
                                     float global_max_distance,
                                     float base_prob,
                                     float power_exponent,
                                     long long batch_offset) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vectors_in_batch) {
        return;
    }

    __shared__ float s_hotspots[3 * MAX_DIMS];
    if (threadIdx.x < k * dims) {
        s_hotspots[threadIdx.x] = d_hotspots[threadIdx.x];
    }
    __syncthreads();

    const float* p_vector = d_batch_vectors + static_cast<size_t>(idx) * dims;
    float min_sq_dist = FLT_MAX;
    for (int i = 0; i < k; ++i) {
        const float* p_hotspot = s_hotspots + static_cast<size_t>(i) * dims;
        float current_sq_dist = 0.0f;
        for (int j = 0; j < dims; ++j) {
            float diff = p_vector[j] - p_hotspot[j];
            current_sq_dist += diff * diff;
        }
        min_sq_dist = fminf(min_sq_dist, current_sq_dist);
    }

    float distance = sqrtf(min_sq_dist);
    float normalized_distance = 0.5f;
    if (global_max_distance > global_min_distance) {
        normalized_distance =
            (distance - global_min_distance) / (global_max_distance - global_min_distance);
        normalized_distance = fminf(fmaxf(normalized_distance, 0.0f), 1.0f);
    }

    float probability = base_prob * (1.0f / powf(fmaxf(normalized_distance, 1e-6f), power_exponent));

    bool selected = false;
    if (distance <= global_min_distance) {
        selected = true;
    } else {
        curandState local_state = d_rand_states[idx];
        float rand_val = curand_uniform(&local_state);
        d_rand_states[idx] = local_state;
        selected = (rand_val < probability);
    }

    if (selected) {
        atomicAdd(d_global_selection_count, 1);
        int store_idx = atomicAdd(d_selected_count, 1);
        if (store_idx < MAX_SELECTED) {
            d_selected_distances[store_idx] = distance;
            d_selected_indices[store_idx] = static_cast<int>(batch_offset + idx);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <dataset_path> <base_output_directory> <k_hotspots>"
                  << " [base_prob] [power_exponent] [dims] [total_points]"
                  << " [source_type] [dataset_format] [batch_size] [fixed_hotspot_id]" << std::endl;
        return 1;
    }

    const std::string file_path = argv[1];
    const std::string base_output_dir = argv[2];
    const int k = std::stoi(argv[3]);
    const float base_prob = (argc > 4) ? std::stof(argv[4]) : 0.001f;
    const float power_exponent = (argc > 5) ? std::stof(argv[5]) : 4.0f;
    const int dims = (argc > 6) ? std::stoi(argv[6]) : 128;
    const long long total_points =
        (argc > 7) ? std::stoll(argv[7]) : DEFAULT_TOTAL_POINTS;
    const std::string source_type_name = (argc > 8) ? argv[8] : "float32";
    const std::string format_name = (argc > 9) ? argv[9] : "rawf32";
    const int batch_size =
        (argc > 10) ? std::stoi(argv[10]) : DEFAULT_BATCH_SIZE;
    const long long fixed_hotspot_id =
        (argc > 11) ? std::stoll(argv[11]) : -1LL;

    if (dims <= 0 || dims > MAX_DIMS) {
        std::cerr << "dims must be in (0, " << MAX_DIMS << "], got " << dims << std::endl;
        return 1;
    }
    if (k != 1) {
        std::cerr << "This workflow currently requires k=1." << std::endl;
        return 1;
    }
    if (base_prob <= 0 || base_prob > 1.0f) {
        std::cerr << "base_prob must be in (0, 1]." << std::endl;
        return 1;
    }
    if (power_exponent < 0.1f) {
        std::cerr << "power_exponent must be at least 0.1." << std::endl;
        return 1;
    }
    if (batch_size <= 0) {
        std::cerr << "batch_size must be positive." << std::endl;
        return 1;
    }
    if (fixed_hotspot_id >= total_points) {
        std::cerr << "fixed_hotspot_id must be in [0, " << (total_points - 1)
                  << "], got " << fixed_hotspot_id << std::endl;
        return 1;
    }

    DatasetSpec spec;
    try {
        spec = make_dataset_spec(dims, total_points, source_type_name, format_name);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }

    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        std::cerr << "Failed to open dataset: " << file_path << std::endl;
        return 1;
    }

    if (spec.global_header_bytes == 8) {
        int header_points = 0;
        int header_dims = 0;
        ifs.read(reinterpret_cast<char*>(&header_points), sizeof(int));
        ifs.read(reinterpret_cast<char*>(&header_dims), sizeof(int));
        if (header_dims != dims || header_points < total_points) {
            std::cerr << "Dataset header mismatch. header_points=" << header_points
                      << " header_dims=" << header_dims
                      << " expected_points=" << total_points
                      << " expected_dims=" << dims << std::endl;
            return 1;
        }
    }

    std::cout << "Configuration:" << std::endl;
    std::cout << "  Dataset: " << file_path << std::endl;
    std::cout << "  Format: " << format_name << std::endl;
    std::cout << "  Source Type: " << source_type_name << std::endl;
    std::cout << "  Dims: " << dims << std::endl;
    std::cout << "  Total Points: " << total_points << std::endl;
    std::cout << "  Hotspots (k): " << k << std::endl;
    std::cout << "  Base Probability: " << base_prob << std::endl;
    std::cout << "  Power Exponent: " << power_exponent << std::endl;
    std::cout << "  Batch Size: " << batch_size << std::endl;
    if (fixed_hotspot_id >= 0) {
        std::cout << "  Fixed Hotspot ID: " << fixed_hotspot_id << std::endl;
    }
    std::cout << "------------------------------------------" << std::endl;

    std::cout << "Step 1: Selecting hotspot..." << std::endl;
    std::vector<float> h_hotspots(static_cast<size_t>(k) * dims);
    long long selected_hotspot_id = fixed_hotspot_id;
    if (selected_hotspot_id < 0) {
        std::mt19937 gen(std::chrono::high_resolution_clock::now().time_since_epoch().count());
        std::uniform_int_distribution<long long> distrib(0, total_points - 1);
        selected_hotspot_id = distrib(gen);
    }
    if (!read_point_at(ifs, selected_hotspot_id, spec, h_hotspots.data())) {
        std::cerr << "Failed to read hotspot vector at index " << selected_hotspot_id << std::endl;
        return 1;
    }
    std::cout << "  Hotspot selected from point index " << selected_hotspot_id << std::endl;

    std::cout << "Step 2: Building global distance sample..." << std::endl;
    ifs.clear();
    ifs.seekg(static_cast<std::streamoff>(spec.global_header_bytes), std::ios::beg);
    const int sample_points = std::min<int>(SAMPLE_SIZE, static_cast<int>(total_points));
    std::vector<float> h_sample_vectors;
    const int points_in_sample = read_batch(ifs, h_sample_vectors, sample_points, spec);
    if (points_in_sample <= 0) {
        std::cerr << "Failed to read sample vectors." << std::endl;
        return 1;
    }

    float* d_sample_vectors = nullptr;
    float* d_sample_distances = nullptr;
    float* d_hotspots_for_sample = nullptr;
    std::vector<float> h_sample_distances(points_in_sample);

    CUDA_CHECK(cudaMalloc(&d_sample_vectors, static_cast<size_t>(points_in_sample) * dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sample_distances, static_cast<size_t>(points_in_sample) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hotspots_for_sample, static_cast<size_t>(k) * dims * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_sample_vectors, h_sample_vectors.data(),
                          static_cast<size_t>(points_in_sample) * dims * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hotspots_for_sample, h_hotspots.data(),
                          static_cast<size_t>(k) * dims * sizeof(float),
                          cudaMemcpyHostToDevice));

    int threads_per_block = 256;
    int num_blocks_sample = (points_in_sample + threads_per_block - 1) / threads_per_block;
    compute_min_distance<<<num_blocks_sample, threads_per_block>>>(
        d_sample_vectors, d_hotspots_for_sample, d_sample_distances, points_in_sample, k, dims);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_sample_distances.data(), d_sample_distances,
                          static_cast<size_t>(points_in_sample) * sizeof(float),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_sample_vectors));
    CUDA_CHECK(cudaFree(d_sample_distances));
    CUDA_CHECK(cudaFree(d_hotspots_for_sample));

    auto [global_min_distance, global_max_distance] = safe_min_max(h_sample_distances);
    if (global_min_distance == global_max_distance) {
        global_max_distance = (global_min_distance == 0.0f) ? 1.0f : global_min_distance * 1.1f;
    }
    std::cout << "  Global min distance: " << global_min_distance << std::endl;
    std::cout << "  Global max distance: " << global_max_distance << std::endl;

    std::cout << "Step 3: Initializing GPU resources..." << std::endl;
    float* d_batch_vectors = nullptr;
    float* d_hotspots = nullptr;
    curandState* d_rand_states = nullptr;
    int* d_global_selection_count = nullptr;
    float* d_selected_distances = nullptr;
    int* d_selected_indices = nullptr;
    int* d_selected_count = nullptr;

    CUDA_CHECK(cudaMalloc(&d_batch_vectors, static_cast<size_t>(batch_size) * dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hotspots, static_cast<size_t>(k) * dims * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rand_states, static_cast<size_t>(batch_size) * sizeof(curandState)));
    CUDA_CHECK(cudaMalloc(&d_global_selection_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_selected_distances, static_cast<size_t>(MAX_SELECTED) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_selected_indices, static_cast<size_t>(MAX_SELECTED) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_selected_count, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_hotspots, h_hotspots.data(),
                          static_cast<size_t>(k) * dims * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_global_selection_count, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_selected_count, 0, sizeof(int)));

    const int num_blocks_setup = (batch_size + threads_per_block - 1) / threads_per_block;
    setup_curand_kernel<<<num_blocks_setup, threads_per_block>>>(d_rand_states, time(0), batch_size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::cout << "Step 4: Processing " << total_points << " points in batches..." << std::endl;
    ifs.clear();
    ifs.seekg(static_cast<std::streamoff>(spec.global_header_bytes), std::ios::beg);
    std::vector<float> h_batch_vectors;
    long long total_points_processed = 0;
    int batch_num = 0;
    const auto start_time = std::chrono::high_resolution_clock::now();

    while (total_points_processed < total_points) {
        const int remaining_points = static_cast<int>(total_points - total_points_processed);
        const int batch_to_read = std::min(batch_size, remaining_points);
        const int points_in_batch = read_batch(ifs, h_batch_vectors, batch_to_read, spec);
        if (points_in_batch <= 0) {
            break;
        }

        std::cout << "  Processing batch " << (++batch_num)
                  << " with " << points_in_batch << " points..." << std::endl;
        CUDA_CHECK(cudaMemcpy(d_batch_vectors, h_batch_vectors.data(),
                              static_cast<size_t>(points_in_batch) * dims * sizeof(float),
                              cudaMemcpyHostToDevice));

        const int num_blocks_main = (points_in_batch + threads_per_block - 1) / threads_per_block;
        select_points_kernel<<<num_blocks_main, threads_per_block>>>(
            d_batch_vectors,
            d_hotspots,
            d_rand_states,
            d_global_selection_count,
            d_selected_distances,
            d_selected_indices,
            d_selected_count,
            points_in_batch,
            k,
            dims,
            global_min_distance,
            global_max_distance,
            base_prob,
            power_exponent,
            total_points_processed);
        CUDA_CHECK(cudaGetLastError());
        total_points_processed += points_in_batch;

        // The output buffer keeps only the first MAX_SELECTED points. Once it is full,
        // continuing to scan the remaining 1B rows does not change the saved candidate.
        if ((batch_num % 8) == 0 || points_in_batch < batch_size) {
            int h_current_selected_count = 0;
            CUDA_CHECK(cudaMemcpy(&h_current_selected_count, d_selected_count, sizeof(int),
                                  cudaMemcpyDeviceToHost));
            if (h_current_selected_count >= MAX_SELECTED) {
                std::cout << "  Reached MAX_SELECTED after batch " << batch_num
                          << ", stopping early." << std::endl;
                break;
            }
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    const auto end_time = std::chrono::high_resolution_clock::now();

    std::cout << "Step 5: Collecting selected data..." << std::endl;
    int h_total_selected_count = 0;
    int h_selected_count = 0;
    CUDA_CHECK(cudaMemcpy(&h_total_selected_count, d_global_selection_count, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_selected_count, d_selected_count, sizeof(int), cudaMemcpyDeviceToHost));
    h_selected_count = std::min(h_selected_count, MAX_SELECTED);

    std::vector<float> h_selected_distances(h_selected_count);
    std::vector<int> h_selected_indices(h_selected_count);
    if (h_selected_count > 0) {
        CUDA_CHECK(cudaMemcpy(h_selected_distances.data(), d_selected_distances,
                              static_cast<size_t>(h_selected_count) * sizeof(float),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_selected_indices.data(), d_selected_indices,
                              static_cast<size_t>(h_selected_count) * sizeof(int),
                              cudaMemcpyDeviceToHost));
    }

    std::cout << "Step 6: Calculating statistics..." << std::endl;
    auto [sel_min, sel_max] = safe_min_max(h_selected_distances);
    float sel_avg = 0.0f;
    if (!h_selected_distances.empty()) {
        sel_avg = std::accumulate(h_selected_distances.begin(), h_selected_distances.end(), 0.0f) /
                  static_cast<float>(h_selected_distances.size());
    }
    auto [samp_min, samp_max] = safe_min_max(h_sample_distances);
    float samp_avg = 0.0f;
    if (!h_sample_distances.empty()) {
        samp_avg = std::accumulate(h_sample_distances.begin(), h_sample_distances.end(), 0.0f) /
                   static_cast<float>(h_sample_distances.size());
    }

    std::cout << "\n===== DISTANCE STATISTICS =====" << std::endl;
    std::cout << "Selected Points (n=" << h_selected_distances.size() << "):" << std::endl;
    std::cout << "  Min: " << sel_min << std::endl;
    std::cout << "  Max: " << sel_max << std::endl;
    std::cout << "  Avg: " << sel_avg << std::endl;
    std::cout << "Global Sample (n=" << h_sample_distances.size() << "):" << std::endl;
    std::cout << "  Min: " << samp_min << std::endl;
    std::cout << "  Max: " << samp_max << std::endl;
    std::cout << "  Avg: " << samp_avg << std::endl;

    std::filesystem::path final_output_path(base_output_dir);
    if (h_total_selected_count >= MAX_SELECTED) {
        final_output_path /= std::to_string(selected_hotspot_id);
        try {
            std::filesystem::create_directories(final_output_path);
        } catch (const std::filesystem::filesystem_error& e) {
            std::cerr << "Failed to create output directory: " << e.what() << std::endl;
            return 1;
        }
        save_all_data(final_output_path.string(),
                      h_selected_distances,
                      h_selected_indices,
                      h_sample_distances);

        const std::filesystem::path log_file_path =
            std::filesystem::path(base_output_dir).parent_path() / "hotspots.log";
        std::ofstream log_file(log_file_path, std::ios::app);
        if (!log_file.is_open()) {
            std::cerr << "Failed to open hotspot log file: " << log_file_path << std::endl;
            return 1;
        }
        log_file << selected_hotspot_id << std::endl;
        std::cout << "Saved candidate " << selected_hotspot_id
                  << " to " << final_output_path.string() << std::endl;
    } else {
        std::cout << "Threshold not met: selected " << h_total_selected_count
                  << " points, need at least " << MAX_SELECTED << std::endl;
    }

    CUDA_CHECK(cudaFree(d_batch_vectors));
    CUDA_CHECK(cudaFree(d_hotspots));
    CUDA_CHECK(cudaFree(d_rand_states));
    CUDA_CHECK(cudaFree(d_global_selection_count));
    CUDA_CHECK(cudaFree(d_selected_distances));
    CUDA_CHECK(cudaFree(d_selected_indices));
    CUDA_CHECK(cudaFree(d_selected_count));
    ifs.close();

    const std::chrono::duration<double> elapsed = end_time - start_time;
    std::cout << "\n----------------- RESULTS -----------------" << std::endl;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Total processing time: " << elapsed.count() << " seconds" << std::endl;
    std::cout << "Points processed per second: "
              << (total_points_processed / elapsed.count()) / 1e6
              << " Million" << std::endl;
    std::cout << "Total points selected: " << h_total_selected_count << std::endl;
    std::cout << "Indices saved: " << h_selected_indices.size() << std::endl;
    if (h_total_selected_count >= MAX_SELECTED) {
        std::cout << "Data saved to directory: " << final_output_path.string() << std::endl;
    }
    std::cout << "------------------------------------------" << std::endl;
    return 0;
}
