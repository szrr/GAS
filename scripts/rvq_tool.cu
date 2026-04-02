#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../RVQ/RVQ.cuh"
#include "../common.h"
#include "../functions/check.h"

namespace {

std::string expected_codebook_name(int coarse, int fine, int num_vectors) {
    const int selected = std::min(200000, num_vectors);
    return "Codebook_" + std::to_string(coarse) + "_" + std::to_string(fine) +
           "_" + std::to_string(selected) + "_" +
           std::to_string(num_vectors / 1000000) + "M.bin";
}

std::vector<float> load_raw_float_vectors(const std::string& path, int dim, int count) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open raw float vector file: " + path);
    }
    std::vector<float> vectors(static_cast<size_t>(dim) * count);
    in.read(reinterpret_cast<char*>(vectors.data()),
            static_cast<std::streamsize>(vectors.size() * sizeof(float)));
    if (in.gcount() != static_cast<std::streamsize>(vectors.size() * sizeof(float))) {
        throw std::runtime_error("Failed to read enough query vectors from: " + path);
    }
    return vectors;
}

void train_export(const std::string& raw_base_path,
                  int dim,
                  int num_vectors,
                  int coarse,
                  int fine,
                  int batch_size,
                  const std::string& output_model_path) {
    RVQ rvq(dim, coarse, fine);
    rvq.train(raw_base_path, num_vectors);
    const std::string codebook_path =
        anns_path_join(anns_rvq_output_dir(), expected_codebook_name(coarse, fine, num_vectors));
    rvq.loadCodebook(codebook_path);

    std::ifstream in(raw_base_path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open raw base vectors: " + raw_base_path);
    }

    std::vector<float> host_batch(static_cast<size_t>(batch_size) * dim);
    int processed = 0;
    while (processed < num_vectors) {
        const int current = std::min(batch_size, num_vectors - processed);
        in.read(reinterpret_cast<char*>(host_batch.data()),
                static_cast<std::streamsize>(static_cast<size_t>(current) * dim * sizeof(float)));
        if (in.gcount() != static_cast<std::streamsize>(static_cast<size_t>(current) * dim * sizeof(float))) {
            throw std::runtime_error("Failed while reading raw base vectors for RVQ build");
        }
        float* d_batch = nullptr;
        CUDA_CHECK(cudaMalloc(&d_batch, static_cast<size_t>(current) * dim * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_batch,
                              host_batch.data(),
                              static_cast<size_t>(current) * dim * sizeof(float),
                              cudaMemcpyHostToDevice));
        rvq.build(d_batch, current, processed);
        CUDA_CHECK(cudaFree(d_batch));
        processed += current;
        std::cout << "[rvq_tool] built " << processed << " / " << num_vectors << " vectors" << std::endl;
    }

    rvq.save(output_model_path);
    std::cout << "[rvq_tool] codebook: " << codebook_path << std::endl;
    std::cout << "[rvq_tool] full model: " << output_model_path << std::endl;
}

void verify_model(const std::string& model_path,
                  const std::string& raw_query_path,
                  int dim,
                  int num_queries,
                  int coarse,
                  int fine) {
    RVQ rvq(dim, coarse, fine);
    rvq.load(model_path);
    GPUIndex gpu_index{};
    rvq.copyIndexToGPU(&gpu_index);

    std::vector<float> queries = load_raw_float_vectors(raw_query_path, dim, num_queries);
    float* d_queries = nullptr;
    int* d_clusters = nullptr;
    std::vector<int> h_clusters(num_queries, -1);
    CUDA_CHECK(cudaMalloc(&d_queries, static_cast<size_t>(num_queries) * dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_clusters, static_cast<size_t>(num_queries) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_queries,
                          queries.data(),
                          static_cast<size_t>(num_queries) * dim * sizeof(float),
                          cudaMemcpyHostToDevice));
    rvq.search<float>(d_queries, num_queries, d_clusters, gpu_index.sizes);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_clusters.data(),
                          d_clusters,
                          static_cast<size_t>(num_queries) * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_queries));
    CUDA_CHECK(cudaFree(d_clusters));
    freeGPUIndex(gpu_index);

    std::cout << "[rvq_tool] verify clusters:";
    for (int i = 0; i < std::min(num_queries, 8); ++i) {
        std::cout << " " << h_clusters[i];
    }
    std::cout << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  rvq_tool train_export <raw_base> <dim> <num_vectors> <coarse> <fine> <batch_size> <output_model>\n"
                  << "  rvq_tool verify <model> <raw_query> <dim> <num_queries> <coarse> <fine>\n";
        return 1;
    }

    const std::string mode = argv[1];
    try {
        if (mode == "train_export") {
            if (argc != 9) {
                throw std::runtime_error("train_export expects 7 arguments");
            }
            train_export(argv[2],
                         std::stoi(argv[3]),
                         std::stoi(argv[4]),
                         std::stoi(argv[5]),
                         std::stoi(argv[6]),
                         std::stoi(argv[7]),
                         argv[8]);
            return 0;
        }
        if (mode == "verify") {
            if (argc != 8) {
                throw std::runtime_error("verify expects 6 arguments");
            }
            verify_model(argv[2],
                         argv[3],
                         std::stoi(argv[4]),
                         std::stoi(argv[5]),
                         std::stoi(argv[6]),
                         std::stoi(argv[7]));
            return 0;
        }
        throw std::runtime_error("unknown mode: " + mode);
    } catch (const std::exception& e) {
        std::cerr << "[rvq_tool] " << e.what() << std::endl;
        return 1;
    }
}
