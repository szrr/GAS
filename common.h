#pragma once

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

using idx_t = int;
using num_t = int;
using val_t = float;
using dis_t = float;
using linklistsize_t = unsigned int;
#define HOT_SPOT_QUERY 0
#ifndef HNSW_ENTRY_POINT
#define HNSW_ENTRY_POINT 0
#endif
#define INIT_FRENQUENCY_BLOCK 0
#define PAGE_SIZE_4K ((size_t)1024*(size_t)4)
#define PAGE_SIZE_64K ((size_t)1024*(size_t)64)
#define PAGE_SIZE_2M ((size_t)1024*(size_t)1024*(size_t)2)

struct BlockAccess {
    int block_id;
    int count;
};

inline std::string anns_env_or_default(const char* name,
                                       const std::string& fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }
    return std::string(value);
}

inline std::string anns_require_env(const char* name, const char* label) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        throw std::runtime_error(std::string("Missing required environment variable ") +
                                 name + " for " + label);
    }
    return std::string(value);
}

inline std::string anns_path_join(std::string base, const std::string& leaf) {
    if (base.empty() || base == ".") {
        return leaf;
    }
    if (leaf.empty()) {
        return base;
    }
    if (base.back() == '/') {
        return base + leaf;
    }
    return base + "/" + leaf;
}

inline std::string anns_runtime_output_dir() {
    return anns_env_or_default("ANNS_OUTPUT_DIR", ".");
}

inline std::string anns_subdata_dir() {
    return anns_env_or_default("ANNS_SUBDATA_DIR",
                               anns_path_join(anns_runtime_output_dir(), "subdata"));
}

inline std::string anns_rvq_output_dir() {
    return anns_env_or_default("ANNS_RVQ_OUTPUT_DIR",
                               anns_path_join(anns_runtime_output_dir(), "rvq"));
}

inline std::string anns_block_access_dir() {
    return anns_env_or_default("ANNS_BLOCK_ACCESS_DIR", anns_runtime_output_dir());
}

inline std::string anns_nvme_device_path() {
    return anns_env_or_default("ANNS_NVME_DEVICE", "/dev/libnvm0");
}

struct Timer {
    std::chrono::time_point<std::chrono::high_resolution_clock> start_point,
        end_point;
    std::chrono::duration<double, std::milli> duration;
    void Start() { start_point = std::chrono::high_resolution_clock::now(); }

    void Stop() { end_point = std::chrono::high_resolution_clock::now(); 
                  duration = end_point - start_point;}

    double DurationInMilliseconds() {
        // std::chrono::duration<double, std::milli> duration =
        //     end_point - start_point;
        return duration.count();
    }
};

enum SelectionStrategy { Simple = 0, Heuristic = 1 };

enum EntryStrategy { Fixed = 0, Prior = 1, Random = 2 };

//* serch time in ms
// struct HNSWSearchTime {
//     //* time of finding entry
//     double upper_time{0.0};
//     //* time of seaching in base layer
//     double base_time{0.0};

//     double GetSearchTime() { return upper_time + base_time; }
// };

struct SearchTime {
    //* time of finding entry
    double entry_time{0.0};
    //* time of seaching in base layer
    double beam_search_time{0.0};

    double total_time{0.0};
    SearchTime(double s, double e, double d) : entry_time(s), beam_search_time(e), total_time(d) {}
    void SumTime() { total_time = entry_time + beam_search_time; }
};

//* all times are in milliseconds
struct SearchMetric {
    // bool collect_metrics{false};
    // // construction
    // double construction_time{0.0};
    // search
    SearchTime search_time{0.0, 0.0, 0.0};
    size_t search_hops{0};
    size_t distance_computations{0};
    // entry of base layer
    idx_t entry_node;
};
