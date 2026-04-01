#pragma once
#include <cuda.h>
#include <nvm_ctrl.h>
#include <nvm_types.h>
#include <nvm_queue.h>
#include <nvm_util.h>
#include <nvm_admin.h>
#include <nvm_error.h>
#include <nvm_cmd.h>
#include <string>
#include <stdexcept>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <ctrl.h>
#include <buffer.h>
#include <event.h>
#include <queue.h>
#include <nvm_parallel_queue.h>
#include <nvm_io.h>
#include <page_cache.h>
#include <util.h>
#include <iostream>
#include <fstream>
#include <byteswap.h>

#include<math.h>
#include<cuda_runtime.h>
#include <cuda_fp16.h>
#include "./graph/graph_kernel_operation/structure_on_device.cuh"
#include "./graph/graph_kernel_operation/cagra.cuh"

#define EARLY_STOP 0

#ifndef ANNS_SEARCH_DIM
#define ANNS_SEARCH_DIM 100
#endif

#ifndef ANNS_DEBUG_TRACE_QUERY_LIMIT
#define ANNS_DEBUG_TRACE_QUERY_LIMIT 0
#endif

#ifndef ANNS_DEBUG_TRACE_MAX_ROUNDS
#define ANNS_DEBUG_TRACE_MAX_ROUNDS 8
#endif

#ifndef ANNS_DEBUG_TRACE_MAX_ENTER
#define ANNS_DEBUG_TRACE_MAX_ENTER 8
#endif

template <typename PairT>
__device__ __forceinline__ int anns_debug_count_active_candidates(
    PairT* neighbors_array, int num_of_explored_points, int total_num_of_points) {
    int active = 0;
    for (int i = 0; i < num_of_explored_points; ++i) {
        const int vertex_id = neighbors_array[i].second;
        if (vertex_id >= 0 && vertex_id < total_num_of_points) {
            ++active;
        }
    }
    return active;
}

#ifndef ANNS_PAGE_FILTER_MODE
#define ANNS_PAGE_FILTER_MODE 0
#endif

#ifndef ANNS_PAGE_FILTER_DELTA
#define ANNS_PAGE_FILTER_DELTA 1.5f
#endif

#ifndef ANNS_PAGE_FILTER_RATIO
#define ANNS_PAGE_FILTER_RATIO 0.3f
#endif

#ifndef ANNS_PAGE_FILTER_MAX_POINTS
#define ANNS_PAGE_FILTER_MAX_POINTS 64
#endif

#ifndef ANNS_PREIO_SKIP_MODE
#define ANNS_PREIO_SKIP_MODE 0
#endif

#ifndef ANNS_PREIO_DELTA
#define ANNS_PREIO_DELTA ANNS_PAGE_FILTER_DELTA
#endif

#ifndef ANNS_PREIO_RANK_GATE_PERCENT
#define ANNS_PREIO_RANK_GATE_PERCENT 50
#endif

#ifndef ANNS_PREIO_ERROR_BOUND
#define ANNS_PREIO_ERROR_BOUND 0.0f
#endif

#ifndef ANNS_PREIO_USE_PAGE_MIN_ERROR
#define ANNS_PREIO_USE_PAGE_MIN_ERROR 0
#endif

#ifndef ANNS_PREIO_USE_VERTEX_FP16_ERROR
#define ANNS_PREIO_USE_VERTEX_FP16_ERROR 0
#endif

#ifndef ANNS_PREIO_SKIP_EXACT_VERTEX
#define ANNS_PREIO_SKIP_EXACT_VERTEX 1
#endif

#ifndef ANNS_DEBUG_NEIGHBOR_BOUNDS
#define ANNS_DEBUG_NEIGHBOR_BOUNDS 0
#endif

#define ANNS_PAGE_FILTER_MODE_DELTA 0
#define ANNS_PAGE_FILTER_MODE_RATIO 1
#define ANNS_PAGE_FILTER_MODE_OFF 2
#define ANNS_PREIO_SKIP_MODE_OFF 0
#define ANNS_PREIO_SKIP_MODE_CURRENT_POINT 1
#define ANNS_PREIO_SKIP_MODE_PAGE_MIN_LB 2
#define ANNS_PREIO_SKIP_MODE_PAGE_ALL_VERTEX_LB 3

typedef ulonglong4 vectype; // 64字节向量类型

__device__ __forceinline__ float anns_compute_page_ratio_threshold(
    KernelPair<float, int>* final_neighbors_array,
    int final_num_of_candidates,
    size_t page_start_read,
    size_t num_of_points_in_block) {
    if (num_of_points_in_block == 0) {
        return MAX;
    }
    const size_t capped_points =
        min(num_of_points_in_block, size_t(ANNS_PAGE_FILTER_MAX_POINTS));
    float local_dists[ANNS_PAGE_FILTER_MAX_POINTS];
    for (size_t idx = 0; idx < capped_points; ++idx) {
        local_dists[idx] =
            final_neighbors_array[final_num_of_candidates + page_start_read + idx].first;
    }
    for (size_t i = 0; i < capped_points; ++i) {
        for (size_t j = i + 1; j < capped_points; ++j) {
            if (local_dists[j] < local_dists[i]) {
                float tmp = local_dists[i];
                local_dists[i] = local_dists[j];
                local_dists[j] = tmp;
            }
        }
    }
    int keep_count = int(ceilf(float(capped_points) * float(ANNS_PAGE_FILTER_RATIO)));
    keep_count = max(1, min(keep_count, int(capped_points)));
    return local_dists[keep_count - 1];
}

__device__ __forceinline__ bool anns_preio_rank_gate(
    int candidate_rank,
    int num_of_explored_points,
    int num_of_results) {
    const int gate_percent = max(0, min(ANNS_PREIO_RANK_GATE_PERCENT, 100));
    if (gate_percent == 0 || num_of_explored_points <= 0) {
        return false;
    }
    const int gated_prefix =
        (gate_percent >= 100) ? 0
                              : (num_of_explored_points * (100 - gate_percent)) / 100;
    const int min_rank = max(num_of_results, gated_prefix);
    return candidate_rank >= min_rank;
}

__device__ __forceinline__ float anns_preio_error_bound_for_page(
    size_t block_id,
    const float* d_page_min_error) {
#if ANNS_PREIO_USE_PAGE_MIN_ERROR
    if (d_page_min_error != nullptr) {
        return d_page_min_error[block_id];
    }
#endif
    return float(ANNS_PREIO_ERROR_BOUND);
}

__device__ __forceinline__ float anns_preio_error_bound_for_vertex(
    int vertex_id,
    size_t block_id,
    const __half* d_vertex_fp16_error,
    const float* d_page_min_error) {
#if ANNS_PREIO_USE_VERTEX_FP16_ERROR
    if (d_vertex_fp16_error != nullptr && vertex_id >= 0) {
        return __half2float(d_vertex_fp16_error[vertex_id]);
    }
#endif
    return anns_preio_error_bound_for_page(block_id, d_page_min_error);
}

__device__ __forceinline__ float anns_preio_lb_sq_from_pq(float pq_dist_sq,
                                                          float error_bound) {
    const float clipped = pq_dist_sq > 0.0f ? pq_dist_sq : 0.0f;
    const float pq_dist = sqrtf(clipped);
    const float lb = fmaxf(0.0f, pq_dist - error_bound);
    return lb * lb;
}

__device__ __forceinline__ bool anns_preio_pq_passes_threshold_sq(
    float pq_dist_sq,
    float error_bound,
    float threshold_sq) {
    const float clipped_threshold = threshold_sq > 0.0f ? threshold_sq : 0.0f;
    const float threshold_dist = sqrtf(clipped_threshold);
    const float optimistic_dist = threshold_dist + error_bound;
    return pq_dist_sq <= optimistic_dist * optimistic_dist;
}

__device__ __forceinline__ float anns_pq_dist_sq_for_vertex(
    size_t target_point_id,
    size_t num_of_chunks,
    float* crt_dist_vec,
    uint8_t* d_pq_data,
    size_t lane_id,
    size_t size_of_warp) {
    float dist = 0.0f;
    for (size_t l = 0; l < (num_of_chunks + size_of_warp - 1) / size_of_warp; ++l) {
        const size_t idx = lane_id + l * size_of_warp;
        if (idx < num_of_chunks) {
            float* chunk_dists = crt_dist_vec + idx * 256;
            const uint8_t pq_centerid = d_pq_data[target_point_id * num_of_chunks + idx];
            dist += chunk_dists[pq_centerid];
        }
    }
    dist += __shfl_down_sync(FULL_MASK, dist, 16);
    dist += __shfl_down_sync(FULL_MASK, dist, 8);
    dist += __shfl_down_sync(FULL_MASK, dist, 4);
    dist += __shfl_down_sync(FULL_MASK, dist, 2);
    dist += __shfl_down_sync(FULL_MASK, dist, 1);
    return dist;
}

__device__ __forceinline__ float anns_page_min_lb_sq(
    KernelPair<float, int>* neighbors_array,
    int num_of_explored_points,
    size_t block_id,
    size_t num_elements_per_block,
    int* d_starling_index,
    int total_num_of_points,
    int current_vertex_id,
    float current_pq_dist_sq,
    const __half* d_vertex_fp16_error,
    const float* d_page_min_error) {
    const float current_error_bound = anns_preio_error_bound_for_vertex(
        current_vertex_id, block_id, d_vertex_fp16_error, d_page_min_error);
    float min_lb_sq =
        anns_preio_lb_sq_from_pq(current_pq_dist_sq, current_error_bound);
    for (int idx = 0; idx < num_of_explored_points; ++idx) {
        const int raw_vertex_id = neighbors_array[idx].second;
        if (raw_vertex_id < 0 || raw_vertex_id >= total_num_of_points) {
            continue;
        }
        const int vertex_id = raw_vertex_id;
        if (size_t(d_starling_index[vertex_id]) / num_elements_per_block != block_id) {
            continue;
        }
        const float error_bound = anns_preio_error_bound_for_vertex(
            vertex_id, block_id, d_vertex_fp16_error, d_page_min_error);
        const float lb_sq =
            anns_preio_lb_sq_from_pq(neighbors_array[idx].first, error_bound);
        min_lb_sq = fminf(min_lb_sq, lb_sq);
    }
    return min_lb_sq;
}

template <typename T = float>
__global__ void cagra_bam_pq_blocksearch(array_d_t<char>* d_data, T* d_query, int* d_result, int total_num_of_points, int degree_of_point, 
                    int num_of_candidates, int final_num_of_candidates, int num_of_results, int num_of_points_to_sort, int num_of_explored_points, int search_width,
                    int *d_enter_cluster, int** d_rvq_indices, int* d_rvq_indices_size, size_t hash_size, uint32_t* d_hash_table, size_t page_size, 
                    size_t num_elements_per_block, size_t bytes_of_element, int length_of_block, unsigned long long* time_breakdown, size_t* IO_count, float *d_dist_vec, 
                    uint8_t *d_pq_data, size_t num_of_chunks, int *d_starling_index, int *d_cache_result, int num_of_cache_candidates,
                    int *num_of_block_accesses, int* cache_map, void* host_cache, int* d_block_prefix,
                    size_t* actual_page_read_count, size_t* skipped_page_count,
                    const float* d_page_min_error, const __half* d_vertex_fp16_error,
                    const int* d_starling_resver_index,
                    size_t* skipped_exact_vertex_count,
                    float runtime_delta_pq,
                    float runtime_delta_exact){

    #define DIM ANNS_SEARCH_DIM
    int t_id = threadIdx.x;
    size_t b_id = size_t(blockIdx.x);
    int size_of_warp = 32;
    int size_of_block = blockDim.x;
    size_t lane_id = size_t(threadIdx.x) % size_t(size_of_warp);
    int warp_id = threadIdx.x / size_of_warp;
    int warp_size = size_of_block / size_of_warp;
    float* crt_dist_vec = d_dist_vec + b_id * num_of_chunks * 256;
    int* crt_result = d_result + b_id * num_of_results;
    unsigned long long* crt_time_breakdown = time_breakdown + b_id * 4;
    

    int num_of_visited_points_one_batch = (search_width * degree_of_point) * length_of_block;
    int length_of_compared_list = num_of_candidates;
    if(num_of_visited_points_one_batch < num_of_candidates){
        length_of_compared_list = num_of_visited_points_one_batch;
    }

    int final_num_of_visited_points_one_batch = num_of_points_to_sort;
    int final_length_of_compared_list = final_num_of_candidates;
    if(final_num_of_visited_points_one_batch < final_num_of_candidates){
        final_length_of_compared_list = final_num_of_visited_points_one_batch;
    }

    extern __shared__ KernelPair<float, int> shared_memory_space_s[];
    KernelPair<float, int>* neighbors_array = shared_memory_space_s; // candidate list + neighbor PQ
    KernelPair<float, int>* final_neighbors_array = shared_memory_space_s + num_of_candidates + num_of_visited_points_one_batch; // result list + precision distance array
    
    array_d_t<T>* vector_data = reinterpret_cast<array_d_t<T>*>(d_data);
    array_d_t<int>* neighbor_data = reinterpret_cast<array_d_t<int>*>(d_data);
    size_t size_of_graph_element = bytes_of_element / sizeof(int);
    size_t size_of_data_element = bytes_of_element / sizeof(T);

    // __shared__ char shared_block_data[4096];

    __shared__ uint32_t data[size32];
    __shared__ float page_vertex_pq_dist_sq[ANNS_PAGE_FILTER_MAX_POINTS];
    __shared__ int page_vertex_raw_id[ANNS_PAGE_FILTER_MAX_POINTS];
    __shared__ float page_vertex_error_bound[ANNS_PAGE_FILTER_MAX_POINTS];
    __shared__ unsigned long long page_vertex_eligible_mask;
    

    uint32_t* block_data = d_hash_table + b_id * hash_size;
    // uint32_t* data = d_hash_table + b_id * hash_size;
    // uint32_t random_number[10 * 2] = {
	// 	0x924ed183U,0xd854fc0aU,0xecf5e3b7U,
	// 	0x1bead407U,0x28a30449U,0xbfc4d99fU,
	// 	0x715030e2U,0xffcfb45bU,0x6e4ce166U,
	// 	0xeb53c362U,0xa93c4f40U,0xcecde0a4U,
	// 	0x0288592dU,0x362c37bcU,0x9d4824f0U,
	// 	0xfdbdd68bU,0x63258c85U,0x6726905cU,
	// 	0x609500f9U,0x4de48422U
    // };
    uint32_t random_number[10] = {
		0x924ed183U,0xd854fc0aU,0xecf5e3b7U,
		0x1bead407U,0x28a30449U,0xbfc4d99fU,
		0x715030e2U,0xffcfb45bU,0x6e4ce166U,
		0xeb53c362U
    };

#if DIM > 0
	float q1 = 0;
	if (lane_id < DIM) {
		q1 = float(d_query[b_id * DIM + lane_id]);
	}
#endif
#if DIM > 32
    float q2 = 0;
    if (lane_id + 32 < DIM) {
        q2 = float(d_query[b_id * DIM + lane_id + 32]);
    }
#endif
#if DIM > 64
    float q3 = 0;
    if (lane_id + 64 < DIM) {
    	q3 = float(d_query[b_id * DIM + lane_id + 64]);
   	}
#endif
#if DIM > 96
    float q4 = 0;
    if (lane_id + 96 < DIM) {
    	q4 = float(d_query[b_id * DIM + lane_id + 96]);
    }
#endif
#if DIM > 128
    float q5 = 0;
    if (lane_id + 128 < DIM) {
        q5 = float(d_query[b_id * DIM + lane_id + 128]);
    }
#endif
#if DIM > 160
    float q6 = 0;
    if (lane_id + 160 < DIM) {
        q6 = float(d_query[b_id * DIM + lane_id + 160]);
    }
#endif
#if DIM > 192
    float q7 = 0;
    if (lane_id + 192 < DIM) {
        q7 = float(d_query[b_id * DIM + lane_id + 192]);
    }
#endif
#if DIM > 224
    float q8 = 0;
    if (lane_id + 224 < DIM) {
        q8 = float(d_query[b_id * DIM + lane_id + 224]);
    }
#endif
#if DIM > 256
    float q9 = 0;
    if (lane_id + 256 < DIM) {
        q9 = float(d_query[b_id * DIM + lane_id + 256]);
    }
#endif
#if DIM > 288
    float q10 = 0;
    if (lane_id + 288 < DIM) {
        q10 = float(d_query[b_id * DIM + lane_id + 288]);
    }
#endif
#if DIM > 320
    float q11 = 0;
    if (lane_id + 320 < DIM) {
        q11 = float(d_query[b_id * DIM + lane_id + 320]);
    }
#endif
#if DIM > 352
    float q12 = 0;
    if (lane_id + 352 < DIM) {
        q12 = float(d_query[b_id * DIM + lane_id + 352]);
    }
#endif
#if DIM > 384
    float q13 = 0;
    if (lane_id + 384 < DIM) {
        q13 = float(d_query[b_id * DIM + lane_id + 384]);
    }
#endif
#if DIM > 416
    float q14 = 0;
    if (lane_id + 416 < DIM) {
        q14 = float(d_query[b_id * DIM + lane_id + 416]);
    }
#endif
#if DIM > 448
    float q15 = 0;
    if (lane_id + 448 < DIM) {
        q15 = float(d_query[b_id * DIM + lane_id + 448]);
    }
#endif
#if DIM > 480
    float q16 = 0;
    if (lane_id + 480 < DIM) {
        q16 = float(d_query[b_id * DIM + lane_id + 480]);
    }
#endif
#if DIM > 512
    float q17 = 0;
    if (lane_id + 512 < DIM) {
        q17 = float(d_query[b_id * DIM + lane_id + 512]);
    }
#endif
#if DIM > 544
    float q18 = 0;
    if (lane_id + 544 < DIM) {
        q18 = float(d_query[b_id * DIM + lane_id + 544]);
    }
#endif
#if DIM > 576
    float q19 = 0;
    if (lane_id + 576 < DIM) {
        q19 = float(d_query[b_id * DIM + lane_id + 576]);
    }
#endif
#if DIM > 608
    float q20 = 0;
    if (lane_id + 608 < DIM) {
        q20 = float(d_query[b_id * DIM + lane_id + 608]);
    }
#endif
#if DIM > 640
    float q21 = 0;
    if (lane_id + 640 < DIM) {
        q21 = float(d_query[b_id * DIM + lane_id + 640]);
    }
#endif
#if DIM > 672
    float q22 = 0;
    if (lane_id + 672 < DIM) {
        q22 = float(d_query[b_id * DIM + lane_id + 672]);
    }
#endif
#if DIM > 704
    float q23 = 0;
    if (lane_id + 704 < DIM) {
        q23 = float(d_query[b_id * DIM + lane_id + 704]);
    }
#endif
#if DIM > 736
    float q24 = 0;
    if (lane_id + 736 < DIM) {
        q24 = float(d_query[b_id * DIM + lane_id + 736]);
    }
#endif
#if DIM > 768
    float q25 = 0;
    if (lane_id + 768 < DIM) {
        q25 = float(d_query[b_id * DIM + lane_id + 768]);
    }
#endif
#if DIM > 800
    float q26 = 0;
    if (lane_id + 800 < DIM) {
        q26 = float(d_query[b_id * DIM + lane_id + 800]);
    }
#endif
#if DIM > 832
    float q27 = 0;
    if (lane_id + 832 < DIM) {
        q27 = float(d_query[b_id * DIM + lane_id + 832]);
    }
#endif
#if DIM > 864
    float q28 = 0;
    if (lane_id + 864 < DIM) {
        q28 = float(d_query[b_id * DIM + lane_id + 864]);
    }
#endif
#if DIM > 896
    float q29 = 0;
    if (lane_id + 896 < DIM) {
        q29 = float(d_query[b_id * DIM + lane_id + 896]);
    }
#endif
#if DIM > 928
    float q30 = 0;
    if (lane_id + 224 < DIM) {
        q30 = float(d_query[b_id * DIM + lane_id + 928]);
    }
#endif
    
//Search    
    //First iteration

#if HNSW_ENTRY_POINT
    int cluster_id = -1;
    int enter_points_num = min(num_of_cache_candidates, num_of_visited_points_one_batch);
    int* enter_points_pos = d_cache_result + num_of_cache_candidates * b_id;
#else
    int cluster_id = d_enter_cluster[b_id];
    int enter_points_num = min(num_of_visited_points_one_batch, d_rvq_indices_size[cluster_id]);
    int* enter_points_pos = d_rvq_indices[cluster_id];
#endif
    int iteration;
  
    int step_id;
    int substep_id;
    
    KernelPair<float, int> temporary_neighbor;

    if (t_id == 0 && b_id < ANNS_DEBUG_TRACE_QUERY_LIMIT) {
        printf("[ANNS_TRACE_INIT] q=%llu cluster=%d enter_points_num=%d enter_points=",
               (unsigned long long)b_id, cluster_id, enter_points_num);
        const int debug_enter_points =
            min(enter_points_num, int(ANNS_DEBUG_TRACE_MAX_ENTER));
        for (int i = 0; i < debug_enter_points; ++i) {
            const int vertex_id = enter_points_pos[i];
            const int page_id = d_starling_index[vertex_id] / num_elements_per_block;
            printf("%s%d@p%d", (i == 0 ? "" : ","), vertex_id, page_id);
        }
        printf("\n");
    }

    for (int i = 0; i < (num_of_candidates + num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++) {
        int unrollt_id = t_id + size_of_block * i;

        if (unrollt_id < num_of_candidates + num_of_visited_points_one_batch) {

            neighbors_array[unrollt_id].first = MAX;
            neighbors_array[unrollt_id].second = total_num_of_points;
        }
    }

    for (int i = 0; i < (final_num_of_candidates + final_num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++) {
        int unrollt_id = t_id + size_of_block * i;

        if (unrollt_id < final_num_of_candidates + final_num_of_visited_points_one_batch) {

            final_neighbors_array[unrollt_id].first = MAX;
            final_neighbors_array[unrollt_id].second = total_num_of_points;
        }
    }
    
    __syncthreads();
    iteration = (enter_points_num + num_of_visited_points_one_batch -1) / num_of_visited_points_one_batch;
    for(int iter = 0; iter < iteration; iter++){ // calculate all entry points: bw * degree * 8
        auto compute_distance_start = clock64();
        for (int i = 0; i < (num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++) {
            int unrollt_id = t_id + size_of_block * i;

            if (unrollt_id < num_of_visited_points_one_batch && iter * num_of_visited_points_one_batch + unrollt_id < enter_points_num
                /*&& !test(enter_points_pos[iter * num_of_visited_points_one_batch + unrollt_id], random_number, data)*/) { //enter_points_num
                
                neighbors_array[num_of_candidates + unrollt_id].second = enter_points_pos[iter * num_of_visited_points_one_batch + unrollt_id]; // hnsw or rvq
                
                // neighbors_array[num_of_candidates + unrollt_id].second = iter * num_of_visited_points_one_batch + unrollt_id; // random
                
                add(neighbors_array[num_of_candidates + unrollt_id].second, random_number, data);
            }
            else if(unrollt_id < num_of_visited_points_one_batch){
                neighbors_array[num_of_candidates + unrollt_id].second = total_num_of_points;
                neighbors_array[num_of_candidates + unrollt_id].first = MAX;
            }
        }
        __syncthreads();
       
        for (int i = 0; i < num_of_visited_points_one_batch; i++) { // PQ distance
            size_t target_point_id = size_t(neighbors_array[num_of_candidates + i].second);
            
            
            if (target_point_id >= total_num_of_points) {
                continue;
            }

            float dist = 0;
            for(size_t l = 0; l < (num_of_chunks + size_of_warp - 1) / size_of_warp; l++){
                size_t idx = lane_id + l * size_of_warp;
                if(idx < num_of_chunks){
                    float *chunk_dists = crt_dist_vec + idx * 256;
                    uint8_t pq_centerid = d_pq_data[target_point_id * num_of_chunks + idx];
                    dist += chunk_dists[pq_centerid];
                }
            }
            dist += __shfl_down_sync(FULL_MASK, dist, 16);
            dist += __shfl_down_sync(FULL_MASK, dist, 8);
            dist += __shfl_down_sync(FULL_MASK, dist, 4);
            dist += __shfl_down_sync(FULL_MASK, dist, 2);
            dist += __shfl_down_sync(FULL_MASK, dist, 1);

            if (lane_id == 0) {
                neighbors_array[num_of_candidates + i].first = dist;
                // if(b_id == 0 && (target_point_id == 83706315) ){
                //     printf("Point: %lu, Dist: %f\n", target_point_id, dist);
                // }
            }
            
        }
        __syncthreads();
        auto compute_distance_end = clock64();
        if(t_id == 0){
            crt_time_breakdown[2] += compute_distance_end - compute_distance_start;
        }
        
        step_id = 1;
        substep_id = 1;
        auto sort_start = clock64();
        for (; step_id <= num_of_visited_points_one_batch / 2; step_id *= 2) { // sort
            substep_id = step_id;

            for (; substep_id >= 1; substep_id /= 2) {
                for (int temparory_id = 0; temparory_id < (num_of_visited_points_one_batch / 2 + size_of_block-1) / size_of_block; temparory_id++) {
                    int unrollt_id = num_of_candidates + ((t_id + size_of_block * temparory_id) / substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                    
                    if (unrollt_id < num_of_candidates + num_of_visited_points_one_batch) {
                        if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                            if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        } else {
                            if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        for (int temparory_id = 0; temparory_id < (length_of_compared_list + size_of_block - 1) / size_of_block; temparory_id++) {
            int unrollt_id = num_of_candidates - length_of_compared_list + t_id + size_of_block * temparory_id;
            if (unrollt_id < num_of_candidates) {
                if ((neighbors_array[unrollt_id].first) > neighbors_array[unrollt_id + num_of_visited_points_one_batch].first) {
                    temporary_neighbor = neighbors_array[unrollt_id];
                    neighbors_array[unrollt_id] = neighbors_array[unrollt_id + num_of_visited_points_one_batch];
                    neighbors_array[unrollt_id + num_of_visited_points_one_batch] = temporary_neighbor;
                    
                }
            }
        }
        __syncthreads();
        step_id = num_of_candidates / 2;
        substep_id = num_of_candidates / 2;
        for (; substep_id >= 1; substep_id /= 2) {
            for (int temparory_id = 0; temparory_id < (num_of_candidates / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                int unrollt_id = ((t_id + size_of_block * temparory_id)/ substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                if (unrollt_id < num_of_candidates) {
                    if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                        if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    } else {
                        if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        auto sort_end = clock64();
        if(t_id == 0){
            crt_time_breakdown[3] += sort_end - sort_start;
        }
    }
    __syncthreads();
    
    int flag_all_blocks = 1;
    int crt_flag = 0;
    int tmp_flag = (1 << min(min(num_of_explored_points, size_of_warp), enter_points_num)) - 1;

    int tmp_search_width;
    int first_position_of_flag;
    int check_zero = 0;
    int hash_iteration = 0;
    int num_of_read = 0;
    iteration = 0;
    int iter = 0;
    int max_iter = num_of_candidates / search_width;

    while (flag_all_blocks /*&& iter < max_iter*/){
        iter++;
        if(t_id == 0){
            IO_count[b_id]++; //steps
        }
        int debug_candidate_before = 0;
        int debug_frontier_before = 0;
        int debug_new_unique_pages = 0;
        int debug_frontier_ids[4] = {-1, -1, -1, -1};
        int debug_frontier_pages[4] = {-1, -1, -1, -1};
        int debug_frontier_count = 0;
        if (t_id == 0 && b_id < ANNS_DEBUG_TRACE_QUERY_LIMIT &&
            iter <= ANNS_DEBUG_TRACE_MAX_ROUNDS) {
            debug_candidate_before = anns_debug_count_active_candidates(
                neighbors_array, num_of_explored_points, total_num_of_points);
            debug_frontier_before = __popc((unsigned int)tmp_flag);
        }
        for(int i = 0 ; i < (num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++){
            int unrollt_id = t_id + size_of_block * i;
            if(unrollt_id < num_of_visited_points_one_batch){
                neighbors_array[num_of_candidates + unrollt_id].first = MAX;
                neighbors_array[num_of_candidates + unrollt_id].second = total_num_of_points;
            }
        }
        __syncthreads();
        tmp_search_width = 0;
        while(tmp_search_width < search_width && tmp_flag != 0){ // select nearest unvisited point
            int first_position_of_tmp_flag = __ffs(tmp_flag) - 1;
            int neighbor_loc = iteration * size_of_warp + first_position_of_tmp_flag;
            
            // first_position_of_flag = d_starling_index[abs(neighbors_array[neighbor_loc].second)];
            // first_position_of_flag = abs(neighbors_array[neighbor_loc].second);
            tmp_flag &= ~(1 << first_position_of_tmp_flag);
            // size_t block_id = size_t(first_position_of_flag) / num_elements_per_block;
            const int current_vertex_id = abs(neighbors_array[neighbor_loc].second);
            const float current_pq_dist_sq = neighbors_array[neighbor_loc].first;
            const size_t reordered_point_id = size_t(d_starling_index[current_vertex_id]);
            size_t block_id = reordered_point_id / num_elements_per_block;
            const bool page_already_seen = tmp_test(int(block_id), random_number, block_data);
            bool skip_page_before_io = false;
            bool have_page_vertex_scan = false;
            int page_scan_start_vertex = 0;
            size_t page_scan_num_points = 0;
            if (!page_already_seen &&
#if ANNS_PREIO_SKIP_MODE != ANNS_PREIO_SKIP_MODE_OFF
                anns_preio_rank_gate(neighbor_loc, num_of_explored_points, num_of_results) &&
                final_neighbors_array[final_num_of_candidates - 1].first < MAX / 2
#else
                false
#endif
            ) {
                const float current_threshold_sq =
                    final_neighbors_array[final_num_of_candidates - 1].first *
                    runtime_delta_pq;
#if ANNS_PREIO_SKIP_MODE == ANNS_PREIO_SKIP_MODE_PAGE_ALL_VERTEX_LB
                page_scan_start_vertex = d_block_prefix[block_id];
                page_scan_num_points =
                    d_block_prefix[block_id + 1] - d_block_prefix[block_id];
                if (page_scan_num_points <= size_t(ANNS_PAGE_FILTER_MAX_POINTS)) {
                    if (lane_id < page_scan_num_points) {
                        const size_t internal_point_id =
                            size_t(page_scan_start_vertex) + lane_id;
                        const int raw_point_id =
                            d_starling_resver_index != nullptr
                                ? d_starling_resver_index[internal_point_id]
                                : int(internal_point_id);
                        page_vertex_raw_id[lane_id] = raw_point_id;
                        page_vertex_error_bound[lane_id] =
                            anns_preio_error_bound_for_vertex(
                                raw_point_id, block_id, d_vertex_fp16_error,
                                d_page_min_error);
                    }
                    if (lane_id == 0) {
                        page_vertex_eligible_mask = 0ULL;
                    }
                    __syncwarp();
                    for (size_t page_idx = 0; page_idx < page_scan_num_points; ++page_idx) {
                        const float pq_dist_sq = anns_pq_dist_sq_for_vertex(
                            size_t(page_vertex_raw_id[page_idx]), num_of_chunks, crt_dist_vec, d_pq_data,
                            lane_id, size_of_warp);
                        if (lane_id == 0) {
                            page_vertex_pq_dist_sq[page_idx] = pq_dist_sq;
                            if (anns_preio_pq_passes_threshold_sq(
                                    pq_dist_sq,
                                    page_vertex_error_bound[page_idx],
                                    current_threshold_sq)) {
                                page_vertex_eligible_mask |= (1ULL << page_idx);
                            }
                        }
                        __syncwarp();
                    }
                    skip_page_before_io = (page_vertex_eligible_mask == 0ULL);
                    have_page_vertex_scan = true;
                }
#endif
#if ANNS_PREIO_SKIP_MODE != ANNS_PREIO_SKIP_MODE_PAGE_ALL_VERTEX_LB
                const float page_error_bound =
                    anns_preio_error_bound_for_vertex(current_vertex_id, block_id,
                                                      d_vertex_fp16_error,
                                                      d_page_min_error);
#if ANNS_PREIO_SKIP_MODE == ANNS_PREIO_SKIP_MODE_CURRENT_POINT
                const float heuristic_lb_sq =
                    anns_preio_lb_sq_from_pq(current_pq_dist_sq, page_error_bound);
                skip_page_before_io =
                    heuristic_lb_sq >
                    final_neighbors_array[final_num_of_candidates - 1].first *
                        runtime_delta_pq;
#elif ANNS_PREIO_SKIP_MODE == ANNS_PREIO_SKIP_MODE_PAGE_MIN_LB
                const float page_lb_sq = anns_page_min_lb_sq(
                    neighbors_array, num_of_explored_points, block_id,
                    num_elements_per_block, d_starling_index,
                    total_num_of_points, current_vertex_id, current_pq_dist_sq,
                    d_vertex_fp16_error, d_page_min_error);
                skip_page_before_io =
                    page_lb_sq >
                    final_neighbors_array[final_num_of_candidates - 1].first *
                        runtime_delta_pq;
#endif
#endif
            }
            // if(lane_id == 0){
            //     printf("C, block_id = %lu\n", block_id);
            // }
            if(lane_id == 0){
                neighbors_array[neighbor_loc].second = -current_vertex_id; // visited node, idx排除
                // atomicAdd(num_of_block_accesses + block_id, 1);
            }
            if (skip_page_before_io) {
                if (lane_id == 0) {
                    skipped_page_count[b_id]++;
                    tmp_add(int(block_id), random_number, block_data);
                }
                __syncthreads();
                tmp_search_width++;
                continue;
            }
            if(!page_already_seen){
                if (lane_id == 0 && b_id < ANNS_DEBUG_TRACE_QUERY_LIMIT &&
                    iter <= ANNS_DEBUG_TRACE_MAX_ROUNDS && debug_frontier_count < 4) {
                    debug_frontier_ids[debug_frontier_count] = current_vertex_id;
                    debug_frontier_pages[debug_frontier_count] = int(block_id);
                    debug_frontier_count++;
                }
                if (lane_id == 0 && b_id < ANNS_DEBUG_TRACE_QUERY_LIMIT &&
                    iter <= ANNS_DEBUG_TRACE_MAX_ROUNDS) {
                    debug_new_unique_pages++;
                }
                if (lane_id == 0) {
                    actual_page_read_count[b_id]++;
                }
                size_t offset = block_id * page_size / sizeof(int);
                size_t data_offset = block_id * page_size / sizeof(T);
                // first_position_of_flag = block_id * num_elements_per_block;

                first_position_of_flag = d_block_prefix[block_id];
                // if(lane_id == 0){
                //     printf("E, first_position_of_flag = %d\n", first_position_of_flag);
                // }
                // size_t num_of_points_in_block = min(num_elements_per_block, size_t(total_num_of_points) - num_elements_per_block * block_id);
                size_t num_of_points_in_block = d_block_prefix[block_id + 1] - d_block_prefix[block_id];
                // if(lane_id == 0){
                //     printf("F, num_of_points_in_block = %lu\n", num_of_points_in_block);
                // }
	                if(num_of_read + num_of_points_in_block >= num_of_points_to_sort){ //排序结果邻居列表，长度 按2次幂向上取整（topk） + 64
                    auto sort_start = clock64();
                    step_id = 1;
                    substep_id = 1;
                    for (; step_id <= final_num_of_visited_points_one_batch / 2; step_id *= 2) {
                        substep_id = step_id;

                        for (; substep_id >= 1; substep_id /= 2) {
                            for (int temparory_id = 0; temparory_id < (final_num_of_visited_points_one_batch / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                                int unrollt_id = final_num_of_candidates + ((t_id + size_of_block * temparory_id) / substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                                
                                if (unrollt_id < final_num_of_candidates + final_num_of_visited_points_one_batch) {
                                    if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                                        if (final_neighbors_array[unrollt_id].first < final_neighbors_array[unrollt_id + substep_id].first) {
                                            temporary_neighbor = final_neighbors_array[unrollt_id];
                                            final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                            final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                                        }
                                    } else {
                                        if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + substep_id].first) {
                                            temporary_neighbor = final_neighbors_array[unrollt_id];
                                            final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                            final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                                        }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                    }
                    __syncthreads();
                    //将候选列表与邻居列表merge之后排序
                    
                    for (int temparory_id = 0; temparory_id < (final_length_of_compared_list + size_of_block - 1) / size_of_block; temparory_id++) {
                        int unrollt_id = final_num_of_candidates - final_length_of_compared_list + t_id + size_of_block * temparory_id;
                        if (unrollt_id < final_num_of_candidates) {
                            if(final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch].first == MAX) continue;
                            if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch].first) {
                                temporary_neighbor = final_neighbors_array[unrollt_id];
                                final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch];
                                final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch] = temporary_neighbor;
                            }
                        }
                    }
                    __syncthreads();
                    step_id = final_num_of_candidates / 2;
                    substep_id = final_num_of_candidates / 2;
                    for (; substep_id >= 1; substep_id /= 2) {
                        for (int temparory_id = 0; temparory_id < (final_num_of_candidates / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                            int unrollt_id = ((t_id + size_of_block * temparory_id)/ substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                            if (unrollt_id < final_num_of_candidates) {
                                if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                                    if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + substep_id].first) {
                                        temporary_neighbor = final_neighbors_array[unrollt_id];
                                        final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                        final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                                    }
                                } else {
                                    if (final_neighbors_array[unrollt_id].first < final_neighbors_array[unrollt_id + substep_id].first) {
                                        temporary_neighbor = final_neighbors_array[unrollt_id];
                                        final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                        final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                                    }
                                }
                            }
                        }
                        __syncthreads();
                    }
                    __syncthreads();
                    for (int i = 0; i < (final_num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++) {
                        int unrollt_id = t_id + size_of_block * i;

                        if (unrollt_id < final_num_of_visited_points_one_batch) {

                            final_neighbors_array[final_num_of_candidates + unrollt_id].first = MAX;
                            final_neighbors_array[final_num_of_candidates + unrollt_id].second = total_num_of_points;
                        }
                    }
                    // if(b_id == 0 && t_id == 0){
                    //     for(int i = 0; i < final_num_of_candidates; i++){
                    //         printf("Points: %d, Dist: %f\n", final_neighbors_array[i].second, final_neighbors_array[i].first);
                    //     }
                    //     printf("\n");
                    // }
                    num_of_read = 0;
                    __syncthreads();
                    auto sort_end = clock64();
                    if(t_id == 0){
                        crt_time_breakdown[3] += sort_end - sort_start;
                    }
                }
                __syncthreads();

                // if(lane_id == 0){
                //     printf("G\n");
                // }
                // if cache, get neighbor data
                // int cache_index = -1;
                // if (cache_map == nullptr) {
                //     continue;
                // } else {
                //     cache_index = cache_map[(int)block_id];
                //     if (lane_id == 0) {
                //         printf("block_id = %d, cache_index = %d\n", block_id, cache_index);
                //     }
                // }
                // if (block_id == 3349088) {
                //     printf("Actual pointer address: %p\n", cache_map);
                // }
	                
	                    for(size_t i = 0; i < num_of_points_in_block; i++){ // 一直是32threads，1warp
                        bool skip_exact_for_vertex = false;
#if ANNS_PREIO_SKIP_MODE == ANNS_PREIO_SKIP_MODE_PAGE_ALL_VERTEX_LB
#if ANNS_PREIO_SKIP_EXACT_VERTEX
                        if (have_page_vertex_scan &&
                            int(first_position_of_flag) == page_scan_start_vertex &&
                            num_of_points_in_block == page_scan_num_points &&
                            i < size_t(ANNS_PAGE_FILTER_MAX_POINTS)) {
                            const float current_threshold_sq =
                                final_neighbors_array[final_num_of_candidates - 1].first *
                                runtime_delta_pq;
                            skip_exact_for_vertex = !anns_preio_pq_passes_threshold_sq(
                                page_vertex_pq_dist_sq[i], page_vertex_error_bound[i],
                                current_threshold_sq);
                        }
#endif
#endif
                        if (skip_exact_for_vertex) {
                            if (lane_id == 0) {
                                skipped_exact_vertex_count[b_id]++;
                            }
                            __syncthreads();
                            continue;
                        }
	                        //读取邻居
	                       
	                        auto load_neighbors_start = clock64();
                        int tmp_degree_of_point = (*neighbor_data)[offset + i * size_of_graph_element + DIM / (sizeof(int) / sizeof(T))];
                        for (int l = 0; l < (tmp_degree_of_point + size_of_warp - 1) / size_of_warp; l++) {
                            int unrollt_id = lane_id + size_of_warp * l;
                            if (unrollt_id < tmp_degree_of_point) {
                                int neighbor_loc = num_of_candidates + unrollt_id + tmp_search_width * degree_of_point * length_of_block + i * degree_of_point;
                                int target_point = (*neighbor_data)[offset + i * size_of_graph_element + DIM / (sizeof(int) / sizeof(T)) + size_t(unrollt_id + 1)];
#if ANNS_DEBUG_NEIGHBOR_BOUNDS
                                const int neighbor_limit = num_of_candidates + num_of_visited_points_one_batch;
                                if (neighbor_loc >= neighbor_limit) {
                                    if (b_id < 8) {
                                        printf("[ANNS_DEBUG_NEIGHBOR_BOUNDS] b=%llu current_vertex=%d block=%llu first_pos=%d page_points=%llu tmp_search_width=%d search_width=%d i=%llu degree_of_point=%d tmp_degree=%d unroll=%d neighbor_loc=%d limit=%d target=%d\n",
                                               (unsigned long long)b_id, current_vertex_id,
                                               (unsigned long long)block_id, first_position_of_flag,
                                               (unsigned long long)num_of_points_in_block,
                                               tmp_search_width, search_width,
                                               (unsigned long long)i, degree_of_point,
                                               tmp_degree_of_point, unrollt_id,
                                               neighbor_loc, neighbor_limit, target_point);
                                    }
                                    continue;
                                }
#endif
                                if(!test(target_point, random_number, data)){
                                    neighbors_array[neighbor_loc].second = target_point;
                                    add(target_point, random_number, data);
                                }
                            }
                        }
                        __syncthreads();
                        // if(lane_id == 0){
                        //     printf("H\n");
                        // }
                       
                        auto load_neighbors_end = clock64();
                        if(lane_id == 0){
                            crt_time_breakdown[0] += load_neighbors_end - load_neighbors_start;
                        }
                        
                        //计算精确距离
                        auto compute_precise_distance_start = clock64();
                        #if DIM > 0
                            float p1 = 0;
                            if (lane_id < DIM) {
                                p1 = (*vector_data)[data_offset + i * size_of_data_element + lane_id];
                            }
                        #endif
                        #if DIM > 32
                            float p2 = 0;
                            if (lane_id + 32 < DIM) {
                                p2 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 32];
                            }
                        #endif
                        #if DIM > 64
                            float p3 = 0;
                            if (lane_id + 64 < DIM) {
                                p3 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 64];
                            }
                        #endif
                        #if DIM > 96
                            float p4 = 0;
                            if (lane_id + 96 < DIM) {
                                p4 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 96];
                            }
                        #endif
                        #if DIM > 128
                            float p5 = 0;
                            if (lane_id + 128 < DIM) {
                                p5 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 128];
                            }
                        #endif
                        #if DIM > 160
                            float p6 = 0;
                            if (lane_id + 160 < DIM) {
                                p6 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 160];
                            }
                        #endif
                        #if DIM > 192
                            float p7 = 0;
                            if (lane_id + 192 < DIM) {
                                p7 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 192];
                            }
                        #endif
                        #if DIM > 224
                            float p8 = 0;
                            if (lane_id + 224 < DIM) {
                                p8 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 224];
                            }
                        #endif
                        #if DIM > 256
                            float p9 = 0;
                            if (lane_id + 256 < DIM) {
                                p9 = float((*d_data)[target_point_id * DIM + lane_id + 256]);
                            }
                        #endif
                        #if DIM > 288
                            float p10 = 0;
                            if (lane_id + 288 < DIM) {
                                p10 = float((*d_data)[target_point_id * DIM + lane_id + 288]);
                            }
                        #endif
                        #if DIM > 320
                            float p11 = 0;
                            if (lane_id + 320 < DIM) {
                                p11 = float((*d_data)[target_point_id * DIM + lane_id + 320]);
                            }
                        #endif
                        #if DIM > 352
                            float p12 = 0;
                            if (lane_id + 352 < DIM) {
                                p12 = float((*d_data)[target_point_id * DIM + lane_id + 352]);
                            }
                        #endif
                        #if DIM > 384
                            float p13 = 0;
                            if (lane_id + 384 < DIM) {
                                p13 = float((*d_data)[target_point_id * DIM + lane_id + 384]);
                            }
                        #endif
                        #if DIM > 416
                            float p14 = 0;
                            if (lane_id + 416 < DIM) {
                                p14 = float((*d_data)[target_point_id * DIM + lane_id + 416]);
                            }
                        #endif
                        #if DIM > 448
                            float p15 = 0;
                            if (lane_id + 448 < DIM) {
                                p15 = float((*d_data)[target_point_id * DIM + lane_id + 448]);
                            }
                        #endif
                        #if DIM > 480
                            float p16 = 0;
                            if (lane_id + 480 < DIM) {
                                p16 = float((*d_data)[target_point_id * DIM + lane_id + 480]);
                            }
                        #endif
                        #if DIM > 512
                            float p17 = 0;
                            if (lane_id + 512 < DIM) {
                                p17 = float((*d_data)[target_point_id * DIM + lane_id + 512]);
                            }
                        #endif
                        #if DIM > 544
                            float p18 = 0;
                            if (lane_id + 544 < DIM) {
                                p18 = float((*d_data)[target_point_id * DIM + lane_id + 544]);
                            }
                        #endif
                        #if DIM > 576
                            float p19 = 0;
                            if (lane_id + 576 < DIM) {
                                p19 = float((*d_data)[target_point_id * DIM + lane_id + 576]);
                            }
                        #endif
                        #if DIM > 608
                            float p20 = 0;
                            if (lane_id + 608 < DIM) {
                                p20 = float((*d_data)[target_point_id * DIM + lane_id + 608]);
                            }
                        #endif
                        #if DIM > 640
                            float p21 = 0;
                            if (lane_id + 640 < DIM) {
                                p21 = float((*d_data)[target_point_id * DIM + lane_id + 640]);
                            }
                        #endif
                        #if DIM > 672
                            float p22 = 0;
                            if (lane_id + 672 < DIM) {
                                p22 = float((*d_data)[target_point_id * DIM + lane_id + 672]);
                            }
                        #endif
                        #if DIM > 704
                            float p23 = 0;
                            if (lane_id + 704 < DIM) {
                                p23 = float((*d_data)[target_point_id * DIM + lane_id + 704]);
                            }
                        #endif
                        #if DIM > 736
                            float p24 = 0;
                            if (lane_id + 736 < DIM) {
                                p24 = float((*d_data)[target_point_id * DIM + lane_id + 736]);
                            }
                        #endif
                        #if DIM > 768
                            float p25 = 0;
                            if (lane_id + 768 < DIM) {
                                p25 = float((*d_data)[target_point_id * DIM + lane_id + 768]);
                            }
                        #endif
                        #if DIM > 800
                            float p26 = 0;
                            if (lane_id + 800 < DIM) {
                                p26 = float((*d_data)[target_point_id * DIM + lane_id + 800]);
                            }
                        #endif
                        #if DIM > 832
                            float p27 = 0;
                            if (lane_id + 832 < DIM) {
                                p27 = float((*d_data)[target_point_id * DIM + lane_id + 832]);
                            }
                        #endif
                        #if DIM > 864
                            float p28 = 0;
                            if (lane_id + 864 < DIM) {
                                p28 = float((*d_data)[target_point_id * DIM + lane_id + 864]);
                            }
                        #endif
                        #if DIM > 896
                            float p29 = 0;
                            if (lane_id + 896 < DIM) {
                                p29 = float((*d_data)[target_point_id * DIM + lane_id + 896]);
                            }
                        #endif
                        #if DIM > 928
                            float p30 = 0;
                            if (lane_id + 224 < DIM) {
                                p30 = float((*d_data)[target_point_id * DIM + lane_id + 928]);
                            }
                        #endif
                        
                        #if USE_L2_DIST_
                        #if DIM > 0
                            float delta1 = (p1 - q1) * (p1 - q1);
                        #endif
                        #if DIM > 32
                            float delta2 = (p2 - q2) * (p2 - q2);
                        #endif
                        #if DIM > 64
                            float delta3 = (p3 - q3) * (p3 - q3);
                        #endif
                        #if DIM > 96
                            float delta4 = (p4 - q4) * (p4 - q4);
                        #endif
                        #if DIM > 128
                            float delta5 = (p5 - q5) * (p5 - q5);
                        #endif
                        #if DIM > 160
                            float delta6 = (p6 - q6) * (p6 - q6);
                        #endif
                        #if DIM > 192
                            float delta7 = (p7 - q7) * (p7 - q7);
                        #endif
                        #if DIM > 224
                            float delta8 = (p8 - q8) * (p8 - q8);
                        #endif
                        #if DIM > 256
                            float delta9 = (p9 - q9) * (p9 - q9);
                        #endif
                        #if DIM > 288
                            float delta10 = (p10 - q10) * (p10 - q10);
                        #endif
                        #if DIM > 320
                            float delta11 = (p11 - q11) * (p11 - q11);
                        #endif
                        #if DIM > 352
                            float delta12 = (p12 - q12) * (p12 - q12);
                        #endif
                        #if DIM > 384
                            float delta13 = (p13 - q13) * (p13 - q13);
                        #endif
                        #if DIM > 416
                            float delta14 = (p14 - q14) * (p14 - q14);
                        #endif
                        #if DIM > 448
                            float delta15 = (p15 - q15) * (p15 - q15);
                        #endif
                        #if DIM > 480
                            float delta16 = (p16 - q16) * (p16 - q16);
                        #endif
                        #if DIM > 512
                            float delta17 = (p17 - q17) * (p17 - q17);
                        #endif
                        #if DIM > 544
                            float delta18 = (p18 - q18) * (p18 - q18);
                        #endif
                        #if DIM > 576
                            float delta19 = (p19 - q19) * (p19 - q19);
                        #endif
                        #if DIM > 608
                            float delta20 = (p20 - q20) * (p20 - q20);
                        #endif
                        #if DIM > 640
                            float delta21 = (p21 - q21) * (p21 - q21);
                        #endif
                        #if DIM > 672
                            float delta22 = (p22 - q22) * (p22 - q22);
                        #endif
                        #if DIM > 704
                            float delta23 = (p23 - q23) * (p23 - q23);
                        #endif
                        #if DIM > 736
                            float delta24 = (p24 - q24) * (p24 - q24);
                        #endif
                        #if DIM > 768
                            float delta25 = (p25 - q25) * (p25 - q25);
                        #endif
                        #if DIM > 800
                            float delta26 = (p26 - q26) * (p26 - q26);
                        #endif
                        #if DIM > 832
                            float delta27 = (p27 - q27) * (p27 - q27);
                        #endif
                        #if DIM > 864
                            float delta28 = (p28 - q28) * (p28 - q28);
                        #endif
                        #if DIM > 896
                            float delta29 = (p29 - q29) * (p29 - q29);
                        #endif
                        #if DIM > 928
                            float delta30 = (p30 - q30) * (p30 - q30);
                        #endif
                        #endif           
                        #if USE_L2_DIST_
                            float dist = 0;
                        #if DIM > 0
                            dist += delta1;
                        #endif
                        #if DIM > 32
                            dist += delta2;
                        #endif
                        #if DIM > 64
                            dist += delta3;
                        #endif
                        #if DIM > 96
                            dist += delta4;
                        #endif
                        #if DIM > 128
                            dist += delta5;
                        #endif
                        #if DIM > 160
                            dist += delta6;
                        #endif
                        #if DIM > 192
                            dist += delta7;
                        #endif
                        #if DIM > 224
                            dist += delta8;
                        #endif
                        #if DIM > 256
                            dist += delta9;
                        #endif
                        #if DIM > 288
                            dist += delta10;
                        #endif
                        #if DIM > 320
                            dist += delta11;
                        #endif
                        #if DIM > 352
                            dist += delta12;
                        #endif
                        #if DIM > 384
                            dist += delta13;
                        #endif
                        #if DIM > 416
                            dist += delta14;
                        #endif
                        #if DIM > 448
                            dist += delta15;
                        #endif
                        #if DIM > 480
                            dist += delta16;
                        #endif
                        #if DIM > 512
                            dist += delta17;
                        #endif
                        #if DIM > 544
                            dist += delta18;
                        #endif
                        #if DIM > 576
                            dist += delta19;
                        #endif
                        #if DIM > 608
                            dist += delta20;
                        #endif
                        #if DIM > 640
                            dist += delta21;
                        #endif
                        #if DIM > 672
                            dist += delta22;
                        #endif
                        #if DIM > 704
                            dist += delta23;
                        #endif
                        #if DIM > 736
                            dist += delta24;
                        #endif
                        #if DIM > 768
                            dist += delta25;
                        #endif
                        #if DIM > 800
                            dist += delta26;
                        #endif
                        #if DIM > 832
                            dist += delta27;
                        #endif
                        #if DIM > 864
                            dist += delta28;
                        #endif
                        #if DIM > 896
                            dist += delta29;
                        #endif
                        #if DIM > 928
                            dist += delta30;
                        #endif
                        #endif
                        #if USE_L2_DIST_
                        dist += __shfl_down_sync(FULL_MASK, dist, 16);
                        dist += __shfl_down_sync(FULL_MASK, dist, 8);
                        dist += __shfl_down_sync(FULL_MASK, dist, 4);
                        dist += __shfl_down_sync(FULL_MASK, dist, 2);
                        dist += __shfl_down_sync(FULL_MASK, dist, 1);
                        #endif

                        #if USE_L2_DIST_
                        //dist = sqrt(dist);
                        #endif

                        if (lane_id == 0) {
                            final_neighbors_array[final_num_of_candidates + num_of_read].first = dist; 
                            final_neighbors_array[final_num_of_candidates + num_of_read].second = first_position_of_flag + i;
                            // if(b_id == 0 && dist == 0){
                            //     printf("i: %d, Block: %llu, Point: %d, Dist: %f\n", i, block_id, first_position_of_flag + i, dist);
                            // }
                            // if(b_id == 0 && (first_position_of_flag + i == 636401944 || first_position_of_flag + i == 636401943)){
                            //     printf("i: %d, Block: %llu, Point: %d, Dist: %f\n", i, block_id, first_position_of_flag + i, dist);
                            //     for(int l = 0; l < DIM; l++){
                            //         printf("%f ", (*vector_data)[data_offset + i * size_of_data_element + l]);
                            //     }
                            //     printf("\n");
                            // }
                        }
                        auto compute_precise_distance_end = clock64();
                        if(lane_id == 0){
                            crt_time_breakdown[1] += compute_precise_distance_end - compute_precise_distance_start;
                        }
                        
                        // if(lane_id == 0){
                        //     printf("I\n");
                        // }

                        dist = __shfl_sync(0xFFFFFFFF, dist, 0);
#if ANNS_PAGE_FILTER_MODE != ANNS_PAGE_FILTER_MODE_OFF
                        if (dist > final_neighbors_array[final_num_of_candidates-1].first *
                                       runtime_delta_exact) {
                            for (int l = 0; l < (tmp_degree_of_point + size_of_warp - 1) / size_of_warp; l++) {
                                int unrollt_id = lane_id + size_of_warp * l;
                                if (unrollt_id < tmp_degree_of_point) {
                                    int neighbor_loc = num_of_candidates + unrollt_id + tmp_search_width * degree_of_point * length_of_block + i * degree_of_point;
                                    neighbors_array[neighbor_loc].second = total_num_of_points; 
                                }
                            }
                            __syncthreads();
                        }
#endif
                        // if(lane_id == 0){
                        //     printf("J\n");
                        // }
                        
                        num_of_read++;
                        __syncthreads();
                    }
                
                // if(lane_id == 0){
                //     printf("K\n");
                // }
                    
                tmp_search_width++;
                if(lane_id == 0){
                    tmp_add(int(block_id), random_number, block_data);
                    // IO_count[b_id]++;
                    // atomicAdd(num_of_block_accesses + block_id, 1);
                }
                __syncthreads();
            }

            
            if(tmp_search_width == search_width) break;
            auto sort_start = clock64();
            while(tmp_flag == 0 && iteration < (num_of_explored_points + size_of_warp - 1) / size_of_warp){
                iteration++;
                int unrollt_id = lane_id + size_of_warp * iteration;
                crt_flag = 0;
                if(unrollt_id < num_of_explored_points){
                    if(neighbors_array[unrollt_id].second > 0 && neighbors_array[unrollt_id].second < total_num_of_points){
                        crt_flag = 1;
                    }else if(neighbors_array[unrollt_id].second == 0){
                        if(check_zero == 0){
                            check_zero = 1;
                            crt_flag = 1;
                        }
                    }
                }
                tmp_flag = __ballot_sync(FULL_MASK, crt_flag);
            }
            __syncthreads();
            auto sort_end = clock64();
            if(t_id == 0){
                crt_time_breakdown[3] += sort_end - sort_start;
            }
            
        }
        // if(lane_id == 0){
        //     printf("L\n");
        // }
        // auto load_neighbors_end = clock64();
        // if(t_id == 0){
        //     crt_time_breakdown[0] += load_neighbors_end - load_neighbors_start;
        // }
        if (t_id == 0 && b_id < ANNS_DEBUG_TRACE_QUERY_LIMIT &&
            iter <= ANNS_DEBUG_TRACE_MAX_ROUNDS) {
            printf("[ANNS_TRACE_FRONTIER] q=%llu round=%d frontier_count=%d frontier=",
                   (unsigned long long)b_id, iter, debug_frontier_count);
            for (int i = 0; i < debug_frontier_count; ++i) {
                printf("%s%d@p%d", (i == 0 ? "" : ","), debug_frontier_ids[i],
                       debug_frontier_pages[i]);
            }
            printf("\n");
            const int debug_candidate_after = anns_debug_count_active_candidates(
                neighbors_array, num_of_explored_points, total_num_of_points);
            const int debug_frontier_after = __popc((unsigned int)tmp_flag);
            printf("[ANNS_TRACE_ROUND] q=%llu round=%d candidate_before=%d frontier_before=%d new_pages=%d tmp_search_width=%d num_of_read=%d candidate_after=%d frontier_after=%d iteration=%d\n",
                   (unsigned long long)b_id, iter, debug_candidate_before,
                   debug_frontier_before, debug_new_unique_pages, tmp_search_width,
                   num_of_read, debug_candidate_after, debug_frontier_after,
                   iteration);
        }
        if(tmp_search_width == 0) break;
        //计算query与beam_width * degree_of_point个点的邻居的距离
        auto compute_distance_start = clock64();
        for (int i = warp_id; i < tmp_search_width * degree_of_point * length_of_block; i += warp_size) {
            size_t target_point_id = size_t(neighbors_array[num_of_candidates + i].second);

            if (target_point_id >= total_num_of_points) {
                // neighbors_array[num_of_candidates + i].first = MAX;
                continue;
            }
            float dist = 0;
            for(size_t l = 0; l < (num_of_chunks + size_of_warp - 1) / size_of_warp; l++){
                size_t idx = lane_id + l * size_of_warp;
                if(idx < num_of_chunks){
                    float *chunk_dists = crt_dist_vec + idx * 256;
                    uint8_t pq_centerid = d_pq_data[target_point_id * num_of_chunks + idx];
                    dist += chunk_dists[pq_centerid];
                }
            }
            dist += __shfl_down_sync(FULL_MASK, dist, 16);
            dist += __shfl_down_sync(FULL_MASK, dist, 8);
            dist += __shfl_down_sync(FULL_MASK, dist, 4);
            dist += __shfl_down_sync(FULL_MASK, dist, 2);
            dist += __shfl_down_sync(FULL_MASK, dist, 1);

            if (lane_id == 0) {
                neighbors_array[num_of_candidates + i].first = dist;
                // if(b_id == 0 /*&& (target_point_id == 83706315 || target_point_id == 504814)*/ ){
                //     printf("Point: %lu, Dist: %f\n", target_point_id, dist);
                // }
            }
        }
        __syncthreads();
        auto compute_distance_end = clock64();
        if(t_id == 0){
            crt_time_breakdown[2] += compute_distance_end - compute_distance_start;
        }
        // if(lane_id == 0){
        //     printf("M\n");
        // }
        // 对邻居列表排序
        step_id = 1;
        substep_id = 1;
        auto sort_start = clock64();
        for (; step_id <= num_of_visited_points_one_batch / 2; step_id *= 2) {
            substep_id = step_id;

            for (; substep_id >= 1; substep_id /= 2) {
                for (int temparory_id = 0; temparory_id < (num_of_visited_points_one_batch / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                    int unrollt_id = num_of_candidates + ((t_id + size_of_block * temparory_id) / substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                    
                    if (unrollt_id < num_of_candidates + num_of_visited_points_one_batch) {
                        if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                            if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        } else {
                            if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        //将候选列表与邻居列表merge之后排序
        
        // if(lane_id == 0){
        //     printf("M\n");
        // }

        for (int temparory_id = 0; temparory_id < (length_of_compared_list + size_of_block - 1) / size_of_block; temparory_id++) {
            int unrollt_id = num_of_candidates - length_of_compared_list + t_id + size_of_block * temparory_id;
            if (unrollt_id < num_of_candidates) {
                if(neighbors_array[unrollt_id + num_of_visited_points_one_batch].first == MAX) continue;
                if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + num_of_visited_points_one_batch].first) {
                    temporary_neighbor = neighbors_array[unrollt_id];
                    neighbors_array[unrollt_id] = neighbors_array[unrollt_id + num_of_visited_points_one_batch];
                    neighbors_array[unrollt_id + num_of_visited_points_one_batch] = temporary_neighbor;
                }
            }
        }
        __syncthreads();
        step_id = num_of_candidates / 2;
        substep_id = num_of_candidates / 2;
        for (; substep_id >= 1; substep_id /= 2) {
            for (int temparory_id = 0; temparory_id < (num_of_candidates / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                int unrollt_id = ((t_id + size_of_block * temparory_id)/ substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                if (unrollt_id < num_of_candidates) {
                    if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                        if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    } else {
                        if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();

        // if(lane_id == 0){
        //     printf("N\n");
        // }
        // auto sort_end = clock64();
        // if(t_id == 0){
        //     crt_time_breakdown[3] += sort_end - sort_start;
        // }
        // //判断循环条件
        // auto get_next_point_start = clock64();
        for (iteration = 0; iteration < (num_of_explored_points + size_of_warp - 1) / size_of_warp; iteration++) {
            int unrollt_id = lane_id + size_of_warp * iteration;
            crt_flag = 0;

            if(unrollt_id < num_of_explored_points){
                //crt_flag = flags[unrollt_id];
                if(neighbors_array[unrollt_id].second > 0 && neighbors_array[unrollt_id].second < total_num_of_points){
                    crt_flag = 1;
                }else if(neighbors_array[unrollt_id].second == 0){
                    if(check_zero == 0){
                        check_zero = 1;
                        crt_flag = 1;
                    }
                }
            }
            tmp_flag = __ballot_sync(FULL_MASK, crt_flag);

            if(tmp_flag != 0){
                break;
            }else if(iteration == (num_of_explored_points + size_of_warp - 1) / size_of_warp - 1){
                flag_all_blocks = 0;
            }
        }

        // if(lane_id == 0){
        //     printf("O\n");
        // }
        // auto get_next_point_end = clock64();
        // if(t_id == 0){
        //     crt_time_breakdown[0] += get_next_point_end - get_next_point_start;
        // }
        if(hash_iteration == 3){
            for(int i = 0; i < (size32 + size_of_block - 1) / size_of_block; i++){
                int unrollt_id = t_id + i * size_of_block;
                if(unrollt_id < size32){
                    data[unrollt_id] = 0;
                }
            }
            __syncthreads();
            
            for(int i = 0; i < (num_of_candidates * num_hash + size_of_block - 1) / size_of_block; i++){
                int unrollt_id = t_id + i * size_of_block;
                if(unrollt_id < num_of_candidates * num_hash){
                    int index = abs(neighbors_array[unrollt_id / num_hash].second);
                    if(index < total_num_of_points){
                       set_bit(hash_(unrollt_id % num_hash,index,random_number),data); 
                    }
                }
            }
            //__syncthreads();
            hash_iteration = 0;
        }
       
        hash_iteration++;
        auto sort_end = clock64();
        if(t_id == 0){
            crt_time_breakdown[3] += sort_end - sort_start;
        }
    }
    __syncthreads();
    if(num_of_read > 0){
        auto sort_start = clock64();
        step_id = 1;
        substep_id = 1;
        for (; step_id <= final_num_of_visited_points_one_batch / 2; step_id *= 2) {
            substep_id = step_id;

            for (; substep_id >= 1; substep_id /= 2) {
                for (int temparory_id = 0; temparory_id < (final_num_of_visited_points_one_batch / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                    int unrollt_id = final_num_of_candidates + ((t_id + size_of_block * temparory_id) / substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                    
                    if (unrollt_id < final_num_of_candidates + final_num_of_visited_points_one_batch) {
                        if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                            if (final_neighbors_array[unrollt_id].first < final_neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = final_neighbors_array[unrollt_id];
                                final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        } else {
                            if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = final_neighbors_array[unrollt_id];
                                final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        //将候选列表与邻居列表merge之后排序
        
        for (int temparory_id = 0; temparory_id < (final_length_of_compared_list + size_of_block - 1) / size_of_block; temparory_id++) {
            int unrollt_id = final_num_of_candidates - final_length_of_compared_list + t_id + size_of_block * temparory_id;
            if (unrollt_id < final_num_of_candidates) {
                if(final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch].first == MAX) continue;
                if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch].first) {
                    temporary_neighbor = final_neighbors_array[unrollt_id];
                    final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch];
                    final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch] = temporary_neighbor;
                }
            }
        }
        __syncthreads();
        step_id = final_num_of_candidates / 2;
        substep_id = final_num_of_candidates / 2;
        for (; substep_id >= 1; substep_id /= 2) {
            for (int temparory_id = 0; temparory_id < (final_num_of_candidates / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                int unrollt_id = ((t_id + size_of_block * temparory_id)/ substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                if (unrollt_id < final_num_of_candidates) {
                    if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                        if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = final_neighbors_array[unrollt_id];
                            final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                            final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    } else {
                        if (final_neighbors_array[unrollt_id].first < final_neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = final_neighbors_array[unrollt_id];
                            final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                            final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        auto sort_end = clock64();
        if(t_id == 0){
            crt_time_breakdown[3] += sort_end - sort_start;
        }
    }
    
    // if(b_id == 0 && t_id == 0){
    //     for(int i = 0; i < num_of_results; i++){
    //         printf("%d %f\n", neighbors_array[i].second, neighbors_array[i].first);
    //     }
    // }

    // if(b_id == 0 && t_id == 0){
    //     for(int i = 0; i < num_of_results; i++){
    //         printf("%d %f\n", final_neighbors_array[i].second, final_neighbors_array[i].first);
    //     }
    // }
    // if(b_id == 0 && t_id == 0){
    //     for(int i = 0; i < num_of_results; i++){
    //         printf("id: %d, point: %d, dist: %f\n", i, final_neighbors_array[i].second, final_neighbors_array[i].first);
    //     }
    // }
    for (int i = 0; i < (num_of_results + size_of_block - 1) / size_of_block; i++) {
        int unrollt_id = t_id + size_of_block * i;
    
        if (unrollt_id < num_of_results) {
            crt_result[unrollt_id] = final_neighbors_array[unrollt_id].second;
            
        }
    }
    
}

template <typename T = float>
__global__ void cagra_gmt_pq_blocksearch(array_d_t<char>* d_data, T* d_query, int* d_result, int total_num_of_points, int degree_of_point, 
                    int num_of_candidates, int final_num_of_candidates, int num_of_results, int num_of_points_to_sort, int num_of_explored_points, int search_width,
                    int *d_enter_cluster, int** d_rvq_indices, int* d_rvq_indices_size, size_t hash_size, uint32_t* d_hash_table, size_t page_size, 
                    size_t num_elements_per_block, size_t bytes_of_element, int length_of_block, unsigned long long* time_breakdown, size_t* IO_count, float *d_dist_vec, 
                    uint8_t *d_pq_data, size_t num_of_chunks, int *d_starling_index , int *d_cache_result, int num_of_cache_candidates,
                    int *num_of_block_accesses, int* d_block_prefix){

    // constexpr int WARP_SIZE = 32;
	// constexpr int NumWarpQ = 32;
	// constexpr int NumThreadQ = 1;
    
    #define DIM ANNS_SEARCH_DIM
    int t_id = threadIdx.x;
    size_t b_id = size_t(blockIdx.x);
    int size_of_warp = 32;
    int size_of_block = blockDim.x;
    size_t lane_id = size_t(threadIdx.x) % size_t(size_of_warp);
    int warp_id = threadIdx.x / size_of_warp;
    int warp_size = size_of_block / size_of_warp;
    float* crt_dist_vec = d_dist_vec + b_id * num_of_chunks * 256;
    int* crt_result = d_result + b_id * num_of_results;
    unsigned long long* crt_time_breakdown = time_breakdown + b_id * 4;
    

    int num_of_visited_points_one_batch = (search_width * degree_of_point) * length_of_block;
    int length_of_compared_list = num_of_candidates;
    if(num_of_visited_points_one_batch < num_of_candidates){
        length_of_compared_list = num_of_visited_points_one_batch;
    }

    int final_num_of_visited_points_one_batch = num_of_points_to_sort;
    int final_length_of_compared_list = final_num_of_candidates;
    if(final_num_of_visited_points_one_batch < final_num_of_candidates){
        final_length_of_compared_list = final_num_of_visited_points_one_batch;
    }

    extern __shared__ KernelPair<float, int> shared_memory_space_s[];
    KernelPair<float, int>* neighbors_array = shared_memory_space_s; // candidate list + neighbor PQ
    KernelPair<float, int>* final_neighbors_array = shared_memory_space_s + num_of_candidates + num_of_visited_points_one_batch; // result list + precision distance array
    array_d_t<T>* vector_data = reinterpret_cast<array_d_t<T>*>(d_data);
    array_d_t<int>* neighbor_data = reinterpret_cast<array_d_t<int>*>(d_data);

    size_t size_of_graph_element = bytes_of_element / sizeof(int);
    size_t size_of_data_element = bytes_of_element / sizeof(T);

    __shared__ uint32_t data[size32];
    // uint32_t* data = d_hash_table + gridDim.x * hash_size + b_id * hash_size;
    uint32_t* block_data = d_hash_table + b_id * hash_size;
    // uint32_t* data = d_hash_table + b_id * hash_size;
    // uint32_t random_number[10 * 2] = {
	// 	0x924ed183U,0xd854fc0aU,0xecf5e3b7U,
	// 	0x1bead407U,0x28a30449U,0xbfc4d99fU,
	// 	0x715030e2U,0xffcfb45bU,0x6e4ce166U,
	// 	0xeb53c362U,0xa93c4f40U,0xcecde0a4U,
	// 	0x0288592dU,0x362c37bcU,0x9d4824f0U,
	// 	0xfdbdd68bU,0x63258c85U,0x6726905cU,
	// 	0x609500f9U,0x4de48422U
    // };
    uint32_t random_number[10] = {
		0x924ed183U,0xd854fc0aU,0xecf5e3b7U,
		0x1bead407U,0x28a30449U,0xbfc4d99fU,
		0x715030e2U,0xffcfb45bU,0x6e4ce166U,
		0xeb53c362U
    };

#if DIM > 0
	float q1 = 0;
	if (lane_id < DIM) {
		q1 = float(d_query[b_id * DIM + lane_id]);
	}
#endif
#if DIM > 32
    float q2 = 0;
    if (lane_id + 32 < DIM) {
        q2 = float(d_query[b_id * DIM + lane_id + 32]);
    }
#endif
#if DIM > 64
    float q3 = 0;
    if (lane_id + 64 < DIM) {
    	q3 = float(d_query[b_id * DIM + lane_id + 64]);
   	}
#endif
#if DIM > 96
    float q4 = 0;
    if (lane_id + 96 < DIM) {
    	q4 = float(d_query[b_id * DIM + lane_id + 96]);
    }
#endif
#if DIM > 128
    float q5 = 0;
    if (lane_id + 128 < DIM) {
        q5 = float(d_query[b_id * DIM + lane_id + 128]);
    }
#endif
#if DIM > 160
    float q6 = 0;
    if (lane_id + 160 < DIM) {
        q6 = float(d_query[b_id * DIM + lane_id + 160]);
    }
#endif
#if DIM > 192
    float q7 = 0;
    if (lane_id + 192 < DIM) {
        q7 = float(d_query[b_id * DIM + lane_id + 192]);
    }
#endif
#if DIM > 224
    float q8 = 0;
    if (lane_id + 224 < DIM) {
        q8 = float(d_query[b_id * DIM + lane_id + 224]);
    }
#endif
#if DIM > 256
    float q9 = 0;
    if (lane_id + 256 < DIM) {
        q9 = float(d_query[b_id * DIM + lane_id + 256]);
    }
#endif
#if DIM > 288
    float q10 = 0;
    if (lane_id + 288 < DIM) {
        q10 = float(d_query[b_id * DIM + lane_id + 288]);
    }
#endif
#if DIM > 320
    float q11 = 0;
    if (lane_id + 320 < DIM) {
        q11 = float(d_query[b_id * DIM + lane_id + 320]);
    }
#endif
#if DIM > 352
    float q12 = 0;
    if (lane_id + 352 < DIM) {
        q12 = float(d_query[b_id * DIM + lane_id + 352]);
    }
#endif
#if DIM > 384
    float q13 = 0;
    if (lane_id + 384 < DIM) {
        q13 = float(d_query[b_id * DIM + lane_id + 384]);
    }
#endif
#if DIM > 416
    float q14 = 0;
    if (lane_id + 416 < DIM) {
        q14 = float(d_query[b_id * DIM + lane_id + 416]);
    }
#endif
#if DIM > 448
    float q15 = 0;
    if (lane_id + 448 < DIM) {
        q15 = float(d_query[b_id * DIM + lane_id + 448]);
    }
#endif
#if DIM > 480
    float q16 = 0;
    if (lane_id + 480 < DIM) {
        q16 = float(d_query[b_id * DIM + lane_id + 480]);
    }
#endif
#if DIM > 512
    float q17 = 0;
    if (lane_id + 512 < DIM) {
        q17 = float(d_query[b_id * DIM + lane_id + 512]);
    }
#endif
#if DIM > 544
    float q18 = 0;
    if (lane_id + 544 < DIM) {
        q18 = float(d_query[b_id * DIM + lane_id + 544]);
    }
#endif
#if DIM > 576
    float q19 = 0;
    if (lane_id + 576 < DIM) {
        q19 = float(d_query[b_id * DIM + lane_id + 576]);
    }
#endif
#if DIM > 608
    float q20 = 0;
    if (lane_id + 608 < DIM) {
        q20 = float(d_query[b_id * DIM + lane_id + 608]);
    }
#endif
#if DIM > 640
    float q21 = 0;
    if (lane_id + 640 < DIM) {
        q21 = float(d_query[b_id * DIM + lane_id + 640]);
    }
#endif
#if DIM > 672
    float q22 = 0;
    if (lane_id + 672 < DIM) {
        q22 = float(d_query[b_id * DIM + lane_id + 672]);
    }
#endif
#if DIM > 704
    float q23 = 0;
    if (lane_id + 704 < DIM) {
        q23 = float(d_query[b_id * DIM + lane_id + 704]);
    }
#endif
#if DIM > 736
    float q24 = 0;
    if (lane_id + 736 < DIM) {
        q24 = float(d_query[b_id * DIM + lane_id + 736]);
    }
#endif
#if DIM > 768
    float q25 = 0;
    if (lane_id + 768 < DIM) {
        q25 = float(d_query[b_id * DIM + lane_id + 768]);
    }
#endif
#if DIM > 800
    float q26 = 0;
    if (lane_id + 800 < DIM) {
        q26 = float(d_query[b_id * DIM + lane_id + 800]);
    }
#endif
#if DIM > 832
    float q27 = 0;
    if (lane_id + 832 < DIM) {
        q27 = float(d_query[b_id * DIM + lane_id + 832]);
    }
#endif
#if DIM > 864
    float q28 = 0;
    if (lane_id + 864 < DIM) {
        q28 = float(d_query[b_id * DIM + lane_id + 864]);
    }
#endif
#if DIM > 896
    float q29 = 0;
    if (lane_id + 896 < DIM) {
        q29 = float(d_query[b_id * DIM + lane_id + 896]);
    }
#endif
#if DIM > 928
    float q30 = 0;
    if (lane_id + 224 < DIM) {
        q30 = float(d_query[b_id * DIM + lane_id + 928]);
    }
#endif
    
//Search    
    //First iteration

#if HNSW_ENTRY_POINT
    int cluster_id = -1;
    int enter_points_num = min(num_of_cache_candidates, num_of_visited_points_one_batch);
    int* enter_points_pos = d_cache_result + num_of_cache_candidates * b_id;
#else
    int cluster_id = d_enter_cluster[b_id];
    int enter_points_num = min(num_of_visited_points_one_batch, d_rvq_indices_size[cluster_id]);
    int* enter_points_pos = d_rvq_indices[cluster_id];
#endif
    int iteration;
  
    int step_id;
    int substep_id;
    
    KernelPair<float, int> temporary_neighbor;

    for (int i = 0; i < (num_of_candidates + num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++) {
        int unrollt_id = t_id + size_of_block * i;

        if (unrollt_id < num_of_candidates + num_of_visited_points_one_batch) {

            neighbors_array[unrollt_id].first = MAX;
            neighbors_array[unrollt_id].second = total_num_of_points;
        }
    }

    for (int i = 0; i < (final_num_of_candidates + final_num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++) {
        int unrollt_id = t_id + size_of_block * i;

        if (unrollt_id < final_num_of_candidates + final_num_of_visited_points_one_batch) {

            final_neighbors_array[unrollt_id].first = MAX;
            final_neighbors_array[unrollt_id].second = total_num_of_points;
        }
    }
    
    __syncthreads();
    iteration = (enter_points_num + num_of_visited_points_one_batch -1) / num_of_visited_points_one_batch;
    for(int iter = 0; iter < iteration; iter++){ // calculate all entry points: bw * degree * 8
        auto compute_distance_start = clock64();
        for (int i = 0; i < (num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++) {
            int unrollt_id = t_id + size_of_block * i;

            if (unrollt_id < num_of_visited_points_one_batch && iter * num_of_visited_points_one_batch + unrollt_id < enter_points_num
                /*&& !test(enter_points_pos[iter * num_of_visited_points_one_batch + unrollt_id], random_number, data)*/) { //enter_points_num
                
                neighbors_array[num_of_candidates + unrollt_id].second = enter_points_pos[iter * num_of_visited_points_one_batch + unrollt_id]; // hnsw or rvq
                
                // neighbors_array[num_of_candidates + unrollt_id].second = iter * num_of_visited_points_one_batch + unrollt_id; // random
                
                add(neighbors_array[num_of_candidates + unrollt_id].second, random_number, data);
            }
            else if(unrollt_id < num_of_visited_points_one_batch){
                neighbors_array[num_of_candidates + unrollt_id].second = total_num_of_points;
                neighbors_array[num_of_candidates + unrollt_id].first = MAX;
            }
        }
        __syncthreads();
       
        for (int i = 0; i < num_of_visited_points_one_batch; i++) { // PQ distance
            size_t target_point_id = size_t(neighbors_array[num_of_candidates + i].second);
            
            
            if (target_point_id >= total_num_of_points) {
                continue;
            }

            float dist = 0;
            for(size_t l = 0; l < (num_of_chunks + size_of_warp - 1) / size_of_warp; l++){
                size_t idx = lane_id + l * size_of_warp;
                if(idx < num_of_chunks){
                    float *chunk_dists = crt_dist_vec + idx * 256;
                    uint8_t pq_centerid = d_pq_data[target_point_id * num_of_chunks + idx];
                    dist += chunk_dists[pq_centerid];
                }
            }
            dist += __shfl_down_sync(FULL_MASK, dist, 16);
            dist += __shfl_down_sync(FULL_MASK, dist, 8);
            dist += __shfl_down_sync(FULL_MASK, dist, 4);
            dist += __shfl_down_sync(FULL_MASK, dist, 2);
            dist += __shfl_down_sync(FULL_MASK, dist, 1);

            if (lane_id == 0) {
                neighbors_array[num_of_candidates + i].first = dist;
                // if(b_id == 0 && (target_point_id == 83706315) ){
                //     printf("Point: %lu, Dist: %f\n", target_point_id, dist);
                // }
            }
            
        }
        __syncthreads();
        auto compute_distance_end = clock64();
        if(t_id == 0){
            crt_time_breakdown[2] += compute_distance_end - compute_distance_start;
        }
        
        step_id = 1;
        substep_id = 1;
        auto sort_start = clock64();
        for (; step_id <= num_of_visited_points_one_batch / 2; step_id *= 2) { // sort
            substep_id = step_id;

            for (; substep_id >= 1; substep_id /= 2) {
                for (int temparory_id = 0; temparory_id < (num_of_visited_points_one_batch / 2 + size_of_block-1) / size_of_block; temparory_id++) {
                    int unrollt_id = num_of_candidates + ((t_id + size_of_block * temparory_id) / substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                    
                    if (unrollt_id < num_of_candidates + num_of_visited_points_one_batch) {
                        if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                            if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        } else {
                            if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        for (int temparory_id = 0; temparory_id < (length_of_compared_list + size_of_block - 1) / size_of_block; temparory_id++) {
            int unrollt_id = num_of_candidates - length_of_compared_list + t_id + size_of_block * temparory_id;
            if (unrollt_id < num_of_candidates) {
                if ((neighbors_array[unrollt_id].first) > neighbors_array[unrollt_id + num_of_visited_points_one_batch].first) {
                    temporary_neighbor = neighbors_array[unrollt_id];
                    neighbors_array[unrollt_id] = neighbors_array[unrollt_id + num_of_visited_points_one_batch];
                    neighbors_array[unrollt_id + num_of_visited_points_one_batch] = temporary_neighbor;
                    
                }
            }
        }
        __syncthreads();
        step_id = num_of_candidates / 2;
        substep_id = num_of_candidates / 2;
        for (; substep_id >= 1; substep_id /= 2) {
            for (int temparory_id = 0; temparory_id < (num_of_candidates / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                int unrollt_id = ((t_id + size_of_block * temparory_id)/ substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                if (unrollt_id < num_of_candidates) {
                    if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                        if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    } else {
                        if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        auto sort_end = clock64();
        if(t_id == 0){
            crt_time_breakdown[3] += sort_end - sort_start;
        }
    }
    __syncthreads();
    
    int flag_all_blocks = 1;
    int crt_flag = 0;
    int tmp_flag = (1 << min(min(num_of_explored_points, size_of_warp), enter_points_num)) - 1;

    int tmp_search_width;
    int first_position_of_flag;
    int check_zero = 0;
    int hash_iteration = 0;
    int num_of_read = 0;
    iteration = 0;
    int iter = 0;
    
    #if EARLY_STOP
    int max_iter = num_of_candidates;
    #else
    // int max_iter = num_of_candidates / search_width;
    #endif

    // #if EARLY_STOP
    // while (flag_all_blocks && iter < max_iter){
    // #else 
    while (flag_all_blocks /*&& iter < max_iter*/){
    // #endif
        // if(lane_id == 0 && b_id == 0){
        //     printf("loop in iter %d\n", iter);
        // }
        iter++;
        if(t_id == 0){
            IO_count[b_id]++; //steps
        }
        for(int i = 0 ; i < (num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++){
            int unrollt_id = t_id + size_of_block * i;
            if(unrollt_id < num_of_visited_points_one_batch){
                neighbors_array[num_of_candidates + unrollt_id].first = MAX;
                neighbors_array[num_of_candidates + unrollt_id].second = total_num_of_points;
            }
        }
        __syncthreads();
        tmp_search_width = 0;
        while(tmp_search_width < search_width && tmp_flag != 0){ // select nearest unvisited point
            int first_position_of_tmp_flag = __ffs(tmp_flag) - 1;
            int neighbor_loc = iteration * size_of_warp + first_position_of_tmp_flag;
            
            // first_position_of_flag = d_starling_index[abs(neighbors_array[neighbor_loc].second)];
            // first_position_of_flag = abs(neighbors_array[neighbor_loc].second);
            tmp_flag &= ~(1 << first_position_of_tmp_flag);
            // size_t block_id = size_t(first_position_of_flag) / num_elements_per_block;
            const size_t reordered_point_id =
                size_t(d_starling_index[abs(neighbors_array[neighbor_loc].second)]);
            size_t block_id = reordered_point_id / num_elements_per_block;
            // block_id = block_id / 5; // if use 100M dataset
            if(lane_id == 0){
                neighbors_array[neighbor_loc].second = -neighbors_array[neighbor_loc].second; // visited node, idx排除
                // atomicAdd(num_of_block_accesses + block_id, 1);
            }
            if(!tmp_test(int(block_id), random_number, block_data)){
                size_t offset = block_id * page_size / sizeof(int);
                size_t data_offset = block_id * page_size / sizeof(T);
                // first_position_of_flag = block_id * num_elements_per_block;
                first_position_of_flag = d_block_prefix[block_id];
                // size_t num_of_points_in_block = min(num_elements_per_block, size_t(total_num_of_points) - num_elements_per_block * block_id);
                size_t num_of_points_in_block = d_block_prefix[block_id + 1] - d_block_prefix[block_id];
                if(num_of_read + num_of_points_in_block >= num_of_points_to_sort){ //排序结果邻居列表，长度 按2次幂向上取整（topk） + 64
                    auto sort_start = clock64();
                    step_id = 1;
                    substep_id = 1;
                    for (; step_id <= final_num_of_visited_points_one_batch / 2; step_id *= 2) {
                        substep_id = step_id;

                        for (; substep_id >= 1; substep_id /= 2) {
                            for (int temparory_id = 0; temparory_id < (final_num_of_visited_points_one_batch / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                                int unrollt_id = final_num_of_candidates + ((t_id + size_of_block * temparory_id) / substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                                
                                if (unrollt_id < final_num_of_candidates + final_num_of_visited_points_one_batch) {
                                    if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                                        if (final_neighbors_array[unrollt_id].first < final_neighbors_array[unrollt_id + substep_id].first) {
                                            temporary_neighbor = final_neighbors_array[unrollt_id];
                                            final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                            final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                                        }
                                    } else {
                                        if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + substep_id].first) {
                                            temporary_neighbor = final_neighbors_array[unrollt_id];
                                            final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                            final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                                        }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                    }
                    __syncthreads();
                    //将候选列表与邻居列表merge之后排序

                    for (int temparory_id = 0; temparory_id < (final_length_of_compared_list + size_of_block - 1) / size_of_block; temparory_id++) {
                        int unrollt_id = final_num_of_candidates - final_length_of_compared_list + t_id + size_of_block * temparory_id;
                        if (unrollt_id < final_num_of_candidates) {
                            if(final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch].first == MAX) continue;
                            if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch].first) {
                                temporary_neighbor = final_neighbors_array[unrollt_id];
                                final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch];
                                final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch] = temporary_neighbor;
                            }
                        }
                    }
                    __syncthreads();

                    step_id = final_num_of_candidates / 2;
                    substep_id = final_num_of_candidates / 2;
                    for (; substep_id >= 1; substep_id /= 2) {
                        for (int temparory_id = 0; temparory_id < (final_num_of_candidates / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                            int unrollt_id = ((t_id + size_of_block * temparory_id)/ substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                            if (unrollt_id < final_num_of_candidates) {
                                if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                                    if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + substep_id].first) {
                                        temporary_neighbor = final_neighbors_array[unrollt_id];
                                        final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                        final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                                    }
                                } else {
                                    if (final_neighbors_array[unrollt_id].first < final_neighbors_array[unrollt_id + substep_id].first) {
                                        temporary_neighbor = final_neighbors_array[unrollt_id];
                                        final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                        final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                                    }
                                }
                            }
                        }
                        __syncthreads();
                    }
                    __syncthreads();

                    for (int i = 0; i < (final_num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++) {
                        int unrollt_id = t_id + size_of_block * i;

                        if (unrollt_id < final_num_of_visited_points_one_batch) {

                            final_neighbors_array[final_num_of_candidates + unrollt_id].first = MAX;
                            final_neighbors_array[final_num_of_candidates + unrollt_id].second = total_num_of_points;
                        }
                    }
                    // if(b_id == 0 && t_id == 0){
                    //     for(int i = 0; i < final_num_of_candidates; i++){
                    //         printf("Points: %d, Dist: %f\n", final_neighbors_array[i].second, final_neighbors_array[i].first);
                    //     }
                    //     printf("\n");
                    // }
                    num_of_read = 0;
                    __syncthreads();
                    auto sort_end = clock64();
                    if(t_id == 0){
                        crt_time_breakdown[3] += sort_end - sort_start;
                    }
                }
                __syncthreads();
                // if(lane_id == 0 && b_id == 0){
                //     printf("%lu\n", num_of_points_in_block);
                // }
                const size_t page_start_read = num_of_read;
                for(size_t i = 0; i < num_of_points_in_block; i++){ // 一直是32threads，1warp
                    //读取邻居
                    auto load_neighbors_start = clock64();
                    int tmp_degree_of_point = (*neighbor_data)[offset + i * size_of_graph_element + DIM / (sizeof(int) / sizeof(T))];
                    for (int l = 0; l < (tmp_degree_of_point + size_of_warp - 1) / size_of_warp; l++) {
                        int unrollt_id = lane_id + size_of_warp * l;
                        if (unrollt_id < tmp_degree_of_point) {
                            int neighbor_loc = num_of_candidates + unrollt_id + tmp_search_width * degree_of_point * length_of_block + i * degree_of_point;
                            int target_point = (*neighbor_data)[offset + i * size_of_graph_element + DIM / (sizeof(int) / sizeof(T)) + size_t(unrollt_id + 1)]; 
                            if(!test(target_point, random_number, data)){
                                neighbors_array[neighbor_loc].second = target_point; 
                                add(target_point, random_number, data);
                            }
                           
                        }
                    }
                    __syncthreads();
                    auto load_neighbors_end = clock64();
                    if(lane_id == 0){
                        crt_time_breakdown[0] += load_neighbors_end - load_neighbors_start;
                    }

                    //计算精确距离
                    auto compute_precise_distance_start = clock64();
                    #if DIM > 0
                        float p1 = 0;
                        if (lane_id < DIM) {
                            p1 = (*vector_data)[data_offset + i * size_of_data_element + lane_id];
                        }
                    #endif
                    #if DIM > 32
                        float p2 = 0;
                        if (lane_id + 32 < DIM) {
                            p2 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 32];
                        }
                    #endif
                    #if DIM > 64
                        float p3 = 0;
                        if (lane_id + 64 < DIM) {
                            p3 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 64];
                        }
                    #endif
                    #if DIM > 96
                        float p4 = 0;
                        if (lane_id + 96 < DIM) {
                            p4 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 96];
                        }
                    #endif
                    #if DIM > 128
                        float p5 = 0;
                        if (lane_id + 128 < DIM) {
                            p5 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 128];
                        }
                    #endif
                    #if DIM > 160
                        float p6 = 0;
                        if (lane_id + 160 < DIM) {
                            p6 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 160];
                        }
                    #endif
                    #if DIM > 192
                        float p7 = 0;
                        if (lane_id + 192 < DIM) {
                            p7 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 192];
                        }
                    #endif
                    #if DIM > 224
                        float p8 = 0;
                        if (lane_id + 224 < DIM) {
                            p8 = (*vector_data)[data_offset + i * size_of_data_element + lane_id + 224];
                        }
                    #endif
                    #if DIM > 256
                        float p9 = 0;
                        if (lane_id + 256 < DIM) {
                            p9 = float((*d_data)[target_point_id * DIM + lane_id + 256]);
                        }
                    #endif
                    #if DIM > 288
                        float p10 = 0;
                        if (lane_id + 288 < DIM) {
                            p10 = float((*d_data)[target_point_id * DIM + lane_id + 288]);
                        }
                    #endif
                    #if DIM > 320
                        float p11 = 0;
                        if (lane_id + 320 < DIM) {
                            p11 = float((*d_data)[target_point_id * DIM + lane_id + 320]);
                        }
                    #endif
                    #if DIM > 352
                        float p12 = 0;
                        if (lane_id + 352 < DIM) {
                            p12 = float((*d_data)[target_point_id * DIM + lane_id + 352]);
                        }
                    #endif
                    #if DIM > 384
                        float p13 = 0;
                        if (lane_id + 384 < DIM) {
                            p13 = float((*d_data)[target_point_id * DIM + lane_id + 384]);
                        }
                    #endif
                    #if DIM > 416
                        float p14 = 0;
                        if (lane_id + 416 < DIM) {
                            p14 = float((*d_data)[target_point_id * DIM + lane_id + 416]);
                        }
                    #endif
                    #if DIM > 448
                        float p15 = 0;
                        if (lane_id + 448 < DIM) {
                            p15 = float((*d_data)[target_point_id * DIM + lane_id + 448]);
                        }
                    #endif
                    #if DIM > 480
                        float p16 = 0;
                        if (lane_id + 480 < DIM) {
                            p16 = float((*d_data)[target_point_id * DIM + lane_id + 480]);
                        }
                    #endif
                    #if DIM > 512
                        float p17 = 0;
                        if (lane_id + 512 < DIM) {
                            p17 = float((*d_data)[target_point_id * DIM + lane_id + 512]);
                        }
                    #endif
                    #if DIM > 544
                        float p18 = 0;
                        if (lane_id + 544 < DIM) {
                            p18 = float((*d_data)[target_point_id * DIM + lane_id + 544]);
                        }
                    #endif
                    #if DIM > 576
                        float p19 = 0;
                        if (lane_id + 576 < DIM) {
                            p19 = float((*d_data)[target_point_id * DIM + lane_id + 576]);
                        }
                    #endif
                    #if DIM > 608
                        float p20 = 0;
                        if (lane_id + 608 < DIM) {
                            p20 = float((*d_data)[target_point_id * DIM + lane_id + 608]);
                        }
                    #endif
                    #if DIM > 640
                        float p21 = 0;
                        if (lane_id + 640 < DIM) {
                            p21 = float((*d_data)[target_point_id * DIM + lane_id + 640]);
                        }
                    #endif
                    #if DIM > 672
                        float p22 = 0;
                        if (lane_id + 672 < DIM) {
                            p22 = float((*d_data)[target_point_id * DIM + lane_id + 672]);
                        }
                    #endif
                    #if DIM > 704
                        float p23 = 0;
                        if (lane_id + 704 < DIM) {
                            p23 = float((*d_data)[target_point_id * DIM + lane_id + 704]);
                        }
                    #endif
                    #if DIM > 736
                        float p24 = 0;
                        if (lane_id + 736 < DIM) {
                            p24 = float((*d_data)[target_point_id * DIM + lane_id + 736]);
                        }
                    #endif
                    #if DIM > 768
                        float p25 = 0;
                        if (lane_id + 768 < DIM) {
                            p25 = float((*d_data)[target_point_id * DIM + lane_id + 768]);
                        }
                    #endif
                    #if DIM > 800
                        float p26 = 0;
                        if (lane_id + 800 < DIM) {
                            p26 = float((*d_data)[target_point_id * DIM + lane_id + 800]);
                        }
                    #endif
                    #if DIM > 832
                        float p27 = 0;
                        if (lane_id + 832 < DIM) {
                            p27 = float((*d_data)[target_point_id * DIM + lane_id + 832]);
                        }
                    #endif
                    #if DIM > 864
                        float p28 = 0;
                        if (lane_id + 864 < DIM) {
                            p28 = float((*d_data)[target_point_id * DIM + lane_id + 864]);
                        }
                    #endif
                    #if DIM > 896
                        float p29 = 0;
                        if (lane_id + 896 < DIM) {
                            p29 = float((*d_data)[target_point_id * DIM + lane_id + 896]);
                        }
                    #endif
                    #if DIM > 928
                        float p30 = 0;
                        if (lane_id + 224 < DIM) {
                            p30 = float((*d_data)[target_point_id * DIM + lane_id + 928]);
                        }
                    #endif

                    #if USE_L2_DIST_
                    #if DIM > 0
                        float delta1 = (p1 - q1) * (p1 - q1);
                    #endif
                    #if DIM > 32
                        float delta2 = (p2 - q2) * (p2 - q2);
                    #endif
                    #if DIM > 64
                        float delta3 = (p3 - q3) * (p3 - q3);
                    #endif
                    #if DIM > 96
                        float delta4 = (p4 - q4) * (p4 - q4);
                    #endif
                    #if DIM > 128
                        float delta5 = (p5 - q5) * (p5 - q5);
                    #endif
                    #if DIM > 160
                        float delta6 = (p6 - q6) * (p6 - q6);
                    #endif
                    #if DIM > 192
                        float delta7 = (p7 - q7) * (p7 - q7);
                    #endif
                    #if DIM > 224
                        float delta8 = (p8 - q8) * (p8 - q8);
                    #endif
                    #if DIM > 256
                        float delta9 = (p9 - q9) * (p9 - q9);
                    #endif
                    #if DIM > 288
                        float delta10 = (p10 - q10) * (p10 - q10);
                    #endif
                    #if DIM > 320
                        float delta11 = (p11 - q11) * (p11 - q11);
                    #endif
                    #if DIM > 352
                        float delta12 = (p12 - q12) * (p12 - q12);
                    #endif
                    #if DIM > 384
                        float delta13 = (p13 - q13) * (p13 - q13);
                    #endif
                    #if DIM > 416
                        float delta14 = (p14 - q14) * (p14 - q14);
                    #endif
                    #if DIM > 448
                        float delta15 = (p15 - q15) * (p15 - q15);
                    #endif
                    #if DIM > 480
                        float delta16 = (p16 - q16) * (p16 - q16);
                    #endif
                    #if DIM > 512
                        float delta17 = (p17 - q17) * (p17 - q17);
                    #endif
                    #if DIM > 544
                        float delta18 = (p18 - q18) * (p18 - q18);
                    #endif
                    #if DIM > 576
                        float delta19 = (p19 - q19) * (p19 - q19);
                    #endif
                    #if DIM > 608
                        float delta20 = (p20 - q20) * (p20 - q20);
                    #endif
                    #if DIM > 640
                        float delta21 = (p21 - q21) * (p21 - q21);
                    #endif
                    #if DIM > 672
                        float delta22 = (p22 - q22) * (p22 - q22);
                    #endif
                    #if DIM > 704
                        float delta23 = (p23 - q23) * (p23 - q23);
                    #endif
                    #if DIM > 736
                        float delta24 = (p24 - q24) * (p24 - q24);
                    #endif
                    #if DIM > 768
                        float delta25 = (p25 - q25) * (p25 - q25);
                    #endif
                    #if DIM > 800
                        float delta26 = (p26 - q26) * (p26 - q26);
                    #endif
                    #if DIM > 832
                        float delta27 = (p27 - q27) * (p27 - q27);
                    #endif
                    #if DIM > 864
                        float delta28 = (p28 - q28) * (p28 - q28);
                    #endif
                    #if DIM > 896
                        float delta29 = (p29 - q29) * (p29 - q29);
                    #endif
                    #if DIM > 928
                        float delta30 = (p30 - q30) * (p30 - q30);
                    #endif
                    #endif           
                    #if USE_L2_DIST_
                        float dist = 0;
                    #if DIM > 0
                        dist += delta1;
                    #endif
                    #if DIM > 32
                        dist += delta2;
                    #endif
                    #if DIM > 64
                        dist += delta3;
                    #endif
                    #if DIM > 96
                        dist += delta4;
                    #endif
                    #if DIM > 128
                        dist += delta5;
                    #endif
                    #if DIM > 160
                        dist += delta6;
                    #endif
                    #if DIM > 192
                        dist += delta7;
                    #endif
                    #if DIM > 224
                        dist += delta8;
                    #endif
                    #if DIM > 256
                        dist += delta9;
                    #endif
                    #if DIM > 288
                        dist += delta10;
                    #endif
                    #if DIM > 320
                        dist += delta11;
                    #endif
                    #if DIM > 352
                        dist += delta12;
                    #endif
                    #if DIM > 384
                        dist += delta13;
                    #endif
                    #if DIM > 416
                        dist += delta14;
                    #endif
                    #if DIM > 448
                        dist += delta15;
                    #endif
                    #if DIM > 480
                        dist += delta16;
                    #endif
                    #if DIM > 512
                        dist += delta17;
                    #endif
                    #if DIM > 544
                        dist += delta18;
                    #endif
                    #if DIM > 576
                        dist += delta19;
                    #endif
                    #if DIM > 608
                        dist += delta20;
                    #endif
                    #if DIM > 640
                        dist += delta21;
                    #endif
                    #if DIM > 672
                        dist += delta22;
                    #endif
                    #if DIM > 704
                        dist += delta23;
                    #endif
                    #if DIM > 736
                        dist += delta24;
                    #endif
                    #if DIM > 768
                        dist += delta25;
                    #endif
                    #if DIM > 800
                        dist += delta26;
                    #endif
                    #if DIM > 832
                        dist += delta27;
                    #endif
                    #if DIM > 864
                        dist += delta28;
                    #endif
                    #if DIM > 896
                        dist += delta29;
                    #endif
                    #if DIM > 928
                        dist += delta30;
                    #endif
                    #endif
                    #if USE_L2_DIST_
                    dist += __shfl_down_sync(FULL_MASK, dist, 16);
                    dist += __shfl_down_sync(FULL_MASK, dist, 8);
                    dist += __shfl_down_sync(FULL_MASK, dist, 4);
                    dist += __shfl_down_sync(FULL_MASK, dist, 2);
                    dist += __shfl_down_sync(FULL_MASK, dist, 1);
                    #endif

                    #if USE_L2_DIST_
                    //dist = sqrt(dist);
                    #endif

                    if (lane_id == 0) {
                        final_neighbors_array[final_num_of_candidates + num_of_read].first = dist;
                        final_neighbors_array[final_num_of_candidates + num_of_read].second = first_position_of_flag + i;
                    }
                    auto compute_precise_distance_end = clock64();
                    if(lane_id == 0){
                        crt_time_breakdown[1] += compute_precise_distance_end - compute_precise_distance_start;
                    }

                    num_of_read++;
                    __syncthreads();

                    dist = __shfl_sync(0xFFFFFFFF, dist, 0);
#if ANNS_PAGE_FILTER_MODE == ANNS_PAGE_FILTER_MODE_DELTA
                    if (dist > final_neighbors_array[final_num_of_candidates - 1].first *
                                   float(ANNS_PAGE_FILTER_DELTA)) {
                        for (int l = 0; l < (tmp_degree_of_point + size_of_warp - 1) / size_of_warp; l++) {
                            int unrollt_id = lane_id + size_of_warp * l;
                            if (unrollt_id < tmp_degree_of_point) {
                                int neighbor_loc = num_of_candidates + unrollt_id +
                                                   tmp_search_width * degree_of_point * length_of_block +
                                                   i * degree_of_point;
                                neighbors_array[neighbor_loc].second = total_num_of_points;
                            }
                        }
                        __syncthreads();
                    }
#endif
                }

#if ANNS_PAGE_FILTER_MODE == ANNS_PAGE_FILTER_MODE_RATIO
                __syncthreads();
                float page_ratio_threshold = MAX;
                if (lane_id == 0) {
                    page_ratio_threshold = anns_compute_page_ratio_threshold(
                        final_neighbors_array, final_num_of_candidates, page_start_read,
                        num_of_points_in_block);
                }
                page_ratio_threshold = __shfl_sync(0xFFFFFFFF, page_ratio_threshold, 0);
                for (size_t i = 0; i < num_of_points_in_block; ++i) {
                    const float point_dist =
                        final_neighbors_array[final_num_of_candidates + page_start_read + i].first;
                    if (point_dist > page_ratio_threshold) {
                        int tmp_degree_of_point = (*neighbor_data)[offset + i * size_of_graph_element +
                                                                  DIM / (sizeof(int) / sizeof(T))];
                        for (int l = 0; l < (tmp_degree_of_point + size_of_warp - 1) / size_of_warp; ++l) {
                            int unrollt_id = lane_id + size_of_warp * l;
                            if (unrollt_id < tmp_degree_of_point) {
                                int neighbor_loc = num_of_candidates + unrollt_id +
                                                   tmp_search_width * degree_of_point * length_of_block +
                                                   i * degree_of_point;
                                neighbors_array[neighbor_loc].second = total_num_of_points;
                            }
                        }
                        __syncthreads();
                    }
                }
#endif
                    
                tmp_search_width++;
                if(lane_id == 0){
                    tmp_add(int(block_id), random_number, block_data);
                    // IO_count[b_id]++;
                    // atomicAdd(num_of_block_accesses + block_id, 1);
                }
                __syncthreads();
            }

            
            if(tmp_search_width == search_width) break;
            auto sort_start = clock64();
            while(tmp_flag == 0 && iteration < (num_of_explored_points + size_of_warp - 1) / size_of_warp){
                iteration++;
                int unrollt_id = lane_id + size_of_warp * iteration;
                crt_flag = 0;
                if(unrollt_id < num_of_explored_points){
                    if(neighbors_array[unrollt_id].second > 0 && neighbors_array[unrollt_id].second < total_num_of_points){
                        crt_flag = 1;
                    }else if(neighbors_array[unrollt_id].second == 0){
                        if(check_zero == 0){
                            check_zero = 1;
                            crt_flag = 1;
                        }
                    }
                }
                tmp_flag = __ballot_sync(FULL_MASK, crt_flag);
            }
            __syncthreads();
            auto sort_end = clock64();
            if(t_id == 0){
                crt_time_breakdown[3] += sort_end - sort_start;
            }
            
        }
        // auto load_neighbors_end = clock64();
        // if(t_id == 0){
        //     crt_time_breakdown[0] += load_neighbors_end - load_neighbors_start;
        // }
        if(tmp_search_width == 0) break;
        //计算query与beam_width * degree_of_point个点的邻居的距离
        auto compute_distance_start = clock64();
        for (int i = warp_id; i < tmp_search_width * degree_of_point * length_of_block; i += warp_size) {
            size_t target_point_id = size_t(neighbors_array[num_of_candidates + i].second);

            if (target_point_id >= total_num_of_points) {
                // neighbors_array[num_of_candidates + i].first = MAX;
                continue;
            }
            float dist = 0;
            for(size_t l = 0; l < (num_of_chunks + size_of_warp - 1) / size_of_warp; l++){
                size_t idx = lane_id + l * size_of_warp;
                if(idx < num_of_chunks){
                    float *chunk_dists = crt_dist_vec + idx * 256;
                    uint8_t pq_centerid = d_pq_data[target_point_id * num_of_chunks + idx];
                    dist += chunk_dists[pq_centerid];
                }
            }
            dist += __shfl_down_sync(FULL_MASK, dist, 16);
            dist += __shfl_down_sync(FULL_MASK, dist, 8);
            dist += __shfl_down_sync(FULL_MASK, dist, 4);
            dist += __shfl_down_sync(FULL_MASK, dist, 2);
            dist += __shfl_down_sync(FULL_MASK, dist, 1);

            if (lane_id == 0) {
                neighbors_array[num_of_candidates + i].first = dist;
                // if(b_id == 0 /*&& (target_point_id == 83706315 || target_point_id == 504814)*/ ){
                //     printf("Point: %lu, Dist: %f\n", target_point_id, dist);
                // }
            }
        }
        __syncthreads();
        auto compute_distance_end = clock64();
        if(t_id == 0){
            crt_time_breakdown[2] += compute_distance_end - compute_distance_start;
        }
        // 对邻居列表排序
        step_id = 1;
        substep_id = 1;
        auto sort_start = clock64();
        for (; step_id <= num_of_visited_points_one_batch / 2; step_id *= 2) {
            substep_id = step_id;

            for (; substep_id >= 1; substep_id /= 2) {
                for (int temparory_id = 0; temparory_id < (num_of_visited_points_one_batch / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                    int unrollt_id = num_of_candidates + ((t_id + size_of_block * temparory_id) / substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                    
                    if (unrollt_id < num_of_candidates + num_of_visited_points_one_batch) {
                        if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                            if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        } else {
                            if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        //将候选列表与邻居列表merge之后排序
        
        for (int temparory_id = 0; temparory_id < (length_of_compared_list + size_of_block - 1) / size_of_block; temparory_id++) {
            int unrollt_id = num_of_candidates - length_of_compared_list + t_id + size_of_block * temparory_id;
            if (unrollt_id < num_of_candidates) {
                if(neighbors_array[unrollt_id + num_of_visited_points_one_batch].first == MAX) continue;
                if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + num_of_visited_points_one_batch].first) {
                    temporary_neighbor = neighbors_array[unrollt_id];
                    neighbors_array[unrollt_id] = neighbors_array[unrollt_id + num_of_visited_points_one_batch];
                    neighbors_array[unrollt_id + num_of_visited_points_one_batch] = temporary_neighbor;
                }
            }
        }
        __syncthreads();
        step_id = num_of_candidates / 2;
        substep_id = num_of_candidates / 2;
        for (; substep_id >= 1; substep_id /= 2) {
            for (int temparory_id = 0; temparory_id < (num_of_candidates / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                int unrollt_id = ((t_id + size_of_block * temparory_id)/ substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                if (unrollt_id < num_of_candidates) {
                    if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                        if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    } else {
                        if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        // auto sort_end = clock64();
        // if(t_id == 0){
        //     crt_time_breakdown[3] += sort_end - sort_start;
        // }
        // //判断循环条件
        // auto get_next_point_start = clock64();
        for (iteration = 0; iteration < (num_of_explored_points + size_of_warp - 1) / size_of_warp; iteration++) {
            int unrollt_id = lane_id + size_of_warp * iteration;
            crt_flag = 0;

            if(unrollt_id < num_of_explored_points){
                //crt_flag = flags[unrollt_id];
                if(neighbors_array[unrollt_id].second > 0 && neighbors_array[unrollt_id].second < total_num_of_points){
                    crt_flag = 1;
                }else if(neighbors_array[unrollt_id].second == 0){
                    if(check_zero == 0){
                        check_zero = 1;
                        crt_flag = 1;
                    }
                }
            }
            tmp_flag = __ballot_sync(FULL_MASK, crt_flag);

            if(tmp_flag != 0){
                break;
            }else if(iteration == (num_of_explored_points + size_of_warp - 1) / size_of_warp - 1){
                flag_all_blocks = 0;
            }
        }
        // auto get_next_point_end = clock64();
        // if(t_id == 0){
        //     crt_time_breakdown[0] += get_next_point_end - get_next_point_start;
        // }
        if(hash_iteration == 3){
            for(int i = 0; i < (size32 + size_of_block - 1) / size_of_block; i++){
                int unrollt_id = t_id + i * size_of_block;
                if(unrollt_id < size32){
                    data[unrollt_id] = 0;
                }
            }
            __syncthreads();
            
            for(int i = 0; i < (num_of_candidates * num_hash + size_of_block - 1) / size_of_block; i++){
                int unrollt_id = t_id + i * size_of_block;
                if(unrollt_id < num_of_candidates * num_hash){
                    int index = abs(neighbors_array[unrollt_id / num_hash].second);
                    if(index < total_num_of_points){
                       set_bit(hash_(unrollt_id % num_hash,index,random_number),data); 
                    }
                }
            }
            //__syncthreads();
            hash_iteration = 0;
        }
       
        hash_iteration++;
        auto sort_end = clock64();
        if(t_id == 0){
            crt_time_breakdown[3] += sort_end - sort_start;
        }
    }
    __syncthreads();
    if(num_of_read > 0){
        auto sort_start = clock64();
        step_id = 1;
        substep_id = 1;
        for (; step_id <= final_num_of_visited_points_one_batch / 2; step_id *= 2) {
            substep_id = step_id;

            for (; substep_id >= 1; substep_id /= 2) {
                for (int temparory_id = 0; temparory_id < (final_num_of_visited_points_one_batch / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                    int unrollt_id = final_num_of_candidates + ((t_id + size_of_block * temparory_id) / substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                    
                    if (unrollt_id < final_num_of_candidates + final_num_of_visited_points_one_batch) {
                        if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                            if (final_neighbors_array[unrollt_id].first < final_neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = final_neighbors_array[unrollt_id];
                                final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        } else {
                            if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = final_neighbors_array[unrollt_id];
                                final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                                final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        //将候选列表与邻居列表merge之后排序
        
        for (int temparory_id = 0; temparory_id < (final_length_of_compared_list + size_of_block - 1) / size_of_block; temparory_id++) {
            int unrollt_id = final_num_of_candidates - final_length_of_compared_list + t_id + size_of_block * temparory_id;
            if (unrollt_id < final_num_of_candidates) {
                if(final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch].first == MAX) continue;
                if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch].first) {
                    temporary_neighbor = final_neighbors_array[unrollt_id];
                    final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch];
                    final_neighbors_array[unrollt_id + final_num_of_visited_points_one_batch] = temporary_neighbor;
                }
            }
        }
        __syncthreads();
        step_id = final_num_of_candidates / 2;
        substep_id = final_num_of_candidates / 2;
        for (; substep_id >= 1; substep_id /= 2) {
            for (int temparory_id = 0; temparory_id < (final_num_of_candidates / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                int unrollt_id = ((t_id + size_of_block * temparory_id)/ substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                if (unrollt_id < final_num_of_candidates) {
                    if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                        if (final_neighbors_array[unrollt_id].first > final_neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = final_neighbors_array[unrollt_id];
                            final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                            final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    } else {
                        if (final_neighbors_array[unrollt_id].first < final_neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = final_neighbors_array[unrollt_id];
                            final_neighbors_array[unrollt_id] = final_neighbors_array[unrollt_id + substep_id];
                            final_neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        auto sort_end = clock64();
        if(t_id == 0){
            crt_time_breakdown[3] += sort_end - sort_start;
        }
    }
    
    // if(b_id == 0 && t_id == 0){
    //     for(int i = 0; i < num_of_results; i++){
    //         printf("%d %f\n", neighbors_array[i].second, neighbors_array[i].first);
    //     }
    // }

    // if(b_id == 0 && t_id == 0){
    //     for(int i = 0; i < num_of_results; i++){
    //         printf("%d %f\n", final_neighbors_array[i].second, final_neighbors_array[i].first);
    //     }
    // }
    for (int i = 0; i < (num_of_results + size_of_block - 1) / size_of_block; i++) {
        int unrollt_id = t_id + size_of_block * i;
    
        if (unrollt_id < num_of_results) {
            crt_result[unrollt_id] = final_neighbors_array[unrollt_id].second;
        }
    }
    
}

__global__ void cagra_bam_pq_blocksearch_warmup(array_d_t<char>* d_data, int total_num_of_points, int degree_of_point, 
                    int num_of_candidates, int num_of_explored_points, int search_width, size_t hash_size, uint32_t* d_hash_table, 
                    size_t page_size, size_t num_elements_per_block, size_t bytes_of_element, int length_of_block, 
                    float *d_dist_vec, uint8_t *d_pq_data, size_t num_of_chunks, int *d_starling_index, int *d_num_of_block_accesses,
                    int* d_enter_cluster, int** d_rvq_indices, int* d_rvq_indices_size, int* d_block_prefix){

    // constexpr int WARP_SIZE = 32;
	// constexpr int NumWarpQ = 32;
	// constexpr int NumThreadQ = 1;
    
    #define DIM ANNS_SEARCH_DIM
    int t_id = threadIdx.x;
    size_t b_id = size_t(blockIdx.x);
    int size_of_warp = 32;
    int size_of_block = blockDim.x;
    size_t lane_id = size_t(threadIdx.x) % size_t(size_of_warp);
    int warp_id = threadIdx.x / size_of_warp;
    int warp_size = size_of_block / size_of_warp;
    float* crt_dist_vec = d_dist_vec + b_id * num_of_chunks * 256;
    

    int num_of_visited_points_one_batch = (search_width * degree_of_point) * length_of_block;
    int length_of_compared_list = num_of_candidates;
    if(num_of_visited_points_one_batch < num_of_candidates){
        length_of_compared_list = num_of_visited_points_one_batch;
    }

    extern __shared__ KernelPair<float, int> shared_memory_space_s[];
    KernelPair<float, int>* neighbors_array = shared_memory_space_s;
    array_d_t<float>* vector_data = reinterpret_cast<array_d_t<float>*>(d_data);
    array_d_t<int>* neighbor_data = reinterpret_cast<array_d_t<int>*>(d_data);

    size_t size_of_graph_element = bytes_of_element / sizeof(int);

    __shared__ uint32_t data[size32];
    // __shared__ uint32_t block_data[tmp_size32];
    uint32_t* block_data = d_hash_table + b_id * hash_size;
    // uint32_t* data = d_hash_table + b_id * hash_size;
    // uint32_t random_number[10 * 2] = {
	// 	0x924ed183U,0xd854fc0aU,0xecf5e3b7U,
	// 	0x1bead407U,0x28a30449U,0xbfc4d99fU,
	// 	0x715030e2U,0xffcfb45bU,0x6e4ce166U,
	// 	0xeb53c362U,0xa93c4f40U,0xcecde0a4U,
	// 	0x0288592dU,0x362c37bcU,0x9d4824f0U,
	// 	0xfdbdd68bU,0x63258c85U,0x6726905cU,
	// 	0x609500f9U,0x4de48422U
    // };
    uint32_t random_number[10] = {
		0x924ed183U,0xd854fc0aU,0xecf5e3b7U,
		0x1bead407U,0x28a30449U,0xbfc4d99fU,
		0x715030e2U,0xffcfb45bU,0x6e4ce166U,
		0xeb53c362U
    };
    
//Search    
    //First iteration
    // int enter_points_num =  num_of_visited_points_one_batch;
    // int enter_points_num = 1;
    int iteration;
  
    int step_id;
    int substep_id;
    
    KernelPair<float, int> temporary_neighbor;

    for (int i = 0; i < (num_of_candidates + num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++) {
        int unrollt_id = t_id + size_of_block * i;

        if (unrollt_id < num_of_candidates + num_of_visited_points_one_batch) {

            neighbors_array[unrollt_id].first = MAX;
            neighbors_array[unrollt_id].second = total_num_of_points;
        }
    }
    //RVQ
    
    int cluster_id = d_enter_cluster[b_id];
    if(t_id == 0 && cluster_id >= (2000 * 200)){
        printf("q_id: %d, cluster: %d\n", b_id, cluster_id);
    }
    int enter_points_num = min(num_of_visited_points_one_batch, d_rvq_indices_size[cluster_id]);
     if(t_id == 0 && enter_points_num == 0){
        printf("q_id: %d, enter_points_num: %d\n", b_id, enter_points_num);
    }
    int* enter_points_pos = d_rvq_indices[cluster_id];
    
    // int enter_points_num = num_of_visited_points_one_batch;
    __syncthreads();
    iteration = (enter_points_num + num_of_visited_points_one_batch -1) / num_of_visited_points_one_batch;
    for(int iter = 0; iter < iteration; iter++){
        
        for (int i = 0; i < (num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++) {
            int unrollt_id = t_id + size_of_block * i;

            if (unrollt_id < num_of_visited_points_one_batch && iter * num_of_visited_points_one_batch + unrollt_id < enter_points_num
                /*&& !test(enter_points_pos[iter * num_of_visited_points_one_batch + unrollt_id], random_number, data)*/) { //enter_points_num
                
                // neighbors_array[num_of_candidates + unrollt_id].second = iter * num_of_visited_points_one_batch + unrollt_id;
                neighbors_array[num_of_candidates + unrollt_id].second = enter_points_pos[iter * num_of_visited_points_one_batch + unrollt_id];
                if(neighbors_array[num_of_candidates + unrollt_id].second >= total_num_of_points){
                    printf("q_id: %d, %d\n", b_id, neighbors_array[num_of_candidates + unrollt_id].second);
                }
                add(neighbors_array[num_of_candidates + unrollt_id].second, random_number, data);
            }
            else if(unrollt_id < num_of_visited_points_one_batch){
                neighbors_array[num_of_candidates + unrollt_id].second = total_num_of_points;
                neighbors_array[num_of_candidates + unrollt_id].first = MAX;
            }
        }
        __syncthreads();
        
        for (int i = warp_id; i < num_of_visited_points_one_batch; i += warp_size) {
            size_t target_point_id = size_t(neighbors_array[num_of_candidates + i].second);
            
            
            if (target_point_id >= total_num_of_points) {
                continue;
            }

            float dist = 0;
            for(size_t l = 0; l < (num_of_chunks + size_of_warp - 1) / size_of_warp; l++){
                size_t idx = lane_id + l * size_of_warp;
                if(idx < num_of_chunks){
                    float *chunk_dists = crt_dist_vec + idx * 256;
                    uint8_t pq_centerid = d_pq_data[target_point_id * num_of_chunks + idx];
                    dist += chunk_dists[pq_centerid];
                }
            }
            dist += __shfl_down_sync(FULL_MASK, dist, 16);
            dist += __shfl_down_sync(FULL_MASK, dist, 8);
            dist += __shfl_down_sync(FULL_MASK, dist, 4);
            dist += __shfl_down_sync(FULL_MASK, dist, 2);
            dist += __shfl_down_sync(FULL_MASK, dist, 1);

            if (lane_id == 0) {
                neighbors_array[num_of_candidates + i].first = dist;
                // if(b_id == 0 && (target_point_id == 83706315) ){
                //     printf("Point: %lu, Dist: %f\n", target_point_id, dist);
                // }
            }
        }
        __syncthreads();
        
        step_id = 1;
        substep_id = 1;
        
        for (; step_id <= num_of_visited_points_one_batch / 2; step_id *= 2) {
            substep_id = step_id;

            for (; substep_id >= 1; substep_id /= 2) {
                for (int temparory_id = 0; temparory_id < (num_of_visited_points_one_batch / 2 + size_of_block-1) / size_of_block; temparory_id++) {
                    int unrollt_id = num_of_candidates + ((t_id + size_of_block * temparory_id) / substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                    
                    if (unrollt_id < num_of_candidates + num_of_visited_points_one_batch) {
                        if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                            if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        } else {
                            if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        for (int temparory_id = 0; temparory_id < (length_of_compared_list + size_of_block - 1) / size_of_block; temparory_id++) {
            int unrollt_id = num_of_candidates - length_of_compared_list + t_id + size_of_block * temparory_id;
            if (unrollt_id < num_of_candidates) {
                if ((neighbors_array[unrollt_id].first) > neighbors_array[unrollt_id + num_of_visited_points_one_batch].first) {
                    temporary_neighbor = neighbors_array[unrollt_id];
                    neighbors_array[unrollt_id] = neighbors_array[unrollt_id + num_of_visited_points_one_batch];
                    neighbors_array[unrollt_id + num_of_visited_points_one_batch] = temporary_neighbor;
                    
                }
            }
        }
        __syncthreads();
        step_id = num_of_candidates / 2;
        substep_id = num_of_candidates / 2;
        for (; substep_id >= 1; substep_id /= 2) {
            for (int temparory_id = 0; temparory_id < (num_of_candidates / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                int unrollt_id = ((t_id + size_of_block * temparory_id)/ substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                if (unrollt_id < num_of_candidates) {
                    if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                        if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    } else {
                        if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        
    }
    __syncthreads();
    
    int flag_all_blocks = 1;
    int crt_flag = 0;
    int tmp_flag = (1 << min(min(num_of_explored_points, size_of_warp), enter_points_num)) - 1;

    int tmp_search_width;
    int first_position_of_flag;
    int check_zero = 0;
    int hash_iteration = 0;
    int num_of_read = 0;
    iteration = 0;
    int iter = 0;
    int max_iter = 0;
    while (flag_all_blocks /*&& iter < max_iter*/){
        iter++;
        for(int i = 0 ; i < (num_of_visited_points_one_batch + size_of_block - 1) / size_of_block; i++){
            int unrollt_id = t_id + size_of_block * i;
            if(unrollt_id < num_of_visited_points_one_batch){
                neighbors_array[num_of_candidates + unrollt_id].first = MAX;
                neighbors_array[num_of_candidates + unrollt_id].second = total_num_of_points;
            }
        }
        __syncthreads();
        tmp_search_width = 0;
        while(tmp_search_width < search_width && tmp_flag != 0){
            int first_position_of_tmp_flag = __ffs(tmp_flag) - 1;
            int neighbor_loc = iteration * size_of_warp + first_position_of_tmp_flag;
            
            // first_position_of_flag = d_starling_index[abs(neighbors_array[neighbor_loc].second)];

            tmp_flag &= ~(1 << first_position_of_tmp_flag);
            if(t_id == 0){
                neighbors_array[neighbor_loc].second = -neighbors_array[neighbor_loc].second;
                if(abs(neighbors_array[neighbor_loc].second) >= total_num_of_points){
                    printf("B id: %d, %d\n",b_id, abs(neighbors_array[neighbor_loc].second));
                }
            }
            // size_t block_id = size_t(first_position_of_flag) / num_elements_per_block;
            const size_t reordered_point_id =
                size_t(d_starling_index[abs(neighbors_array[neighbor_loc].second)]);
            size_t block_id = reordered_point_id / num_elements_per_block;
            if(!tmp_test(int(block_id), random_number, block_data)){
                size_t offset = block_id * page_size / sizeof(int);
                // first_position_of_flag = block_id * num_elements_per_block;
                first_position_of_flag = d_block_prefix[block_id];
                // size_t num_of_points_in_block = min(num_elements_per_block, size_t(total_num_of_points) - num_elements_per_block * block_id);
                size_t num_of_points_in_block = d_block_prefix[block_id + 1] - d_block_prefix[block_id];
                for(size_t i = 0; i < num_of_points_in_block; i++){
                    //读取邻居
                    int tmp_degree_of_point = (*neighbor_data)[offset + i * size_of_graph_element + DIM];
                    for (int l = 0; l < (tmp_degree_of_point + size_of_warp - 1) / size_of_warp; l++) {
                        int unrollt_id = lane_id + size_of_warp * l;
                        if (unrollt_id < tmp_degree_of_point) {
                            int neighbor_loc = num_of_candidates + unrollt_id + tmp_search_width * degree_of_point * length_of_block + i * degree_of_point;
                            int target_point = (*neighbor_data)[offset + i * size_of_graph_element + DIM];  
                            if(!test(target_point, random_number, data)){
                                neighbors_array[neighbor_loc].second = target_point; 
                                add(target_point, random_number, data);
                            }
                        }
                    }
                    __syncthreads();
                }

                tmp_search_width++;
                if(t_id == 0){
                    tmp_add(int(block_id), random_number, block_data);
                    // if(b_id == 0){
                    //     printf("Block id: %lu\n", block_id);
                    // }
                    atomicAdd(d_num_of_block_accesses + block_id, 1);
                }
                __syncthreads();
            }

            
            if(tmp_search_width == search_width) break;
            
            while(tmp_flag == 0 && iteration < (num_of_explored_points + size_of_warp - 1) / size_of_warp){
                iteration++;
                int unrollt_id = lane_id + size_of_warp * iteration;
                crt_flag = 0;
                if(unrollt_id < num_of_explored_points){
                    if(neighbors_array[unrollt_id].second > 0 && neighbors_array[unrollt_id].second < total_num_of_points){
                        crt_flag = 1;
                    }else if(neighbors_array[unrollt_id].second == 0){
                        if(check_zero == 0){
                            check_zero = 1;
                            crt_flag = 1;
                        }
                    }
                }
                tmp_flag = __ballot_sync(FULL_MASK, crt_flag);
            }
            
            
        }
        __syncthreads();
        
        if(tmp_search_width == 0) break;
        //计算query与search_width * degree_of_point个点的邻居的距离
        
        for (int i = warp_id; i < tmp_search_width * degree_of_point * length_of_block; i += warp_size) {
            size_t target_point_id = size_t(neighbors_array[num_of_candidates + i].second);

            if (target_point_id >= total_num_of_points) {
                // neighbors_array[num_of_candidates + i].first = MAX;
                continue;
            }
            float dist = 0;
            for(size_t l = 0; l < (num_of_chunks + size_of_warp - 1) / size_of_warp; l++){
                size_t idx = lane_id + l * size_of_warp;
                if(idx < num_of_chunks){
                    float *chunk_dists = crt_dist_vec + idx * 256;
                    uint8_t pq_centerid = d_pq_data[target_point_id * num_of_chunks + idx];
                    dist += chunk_dists[pq_centerid];
                }
            }
            dist += __shfl_down_sync(FULL_MASK, dist, 16);
            dist += __shfl_down_sync(FULL_MASK, dist, 8);
            dist += __shfl_down_sync(FULL_MASK, dist, 4);
            dist += __shfl_down_sync(FULL_MASK, dist, 2);
            dist += __shfl_down_sync(FULL_MASK, dist, 1);

            if (lane_id == 0) {
                neighbors_array[num_of_candidates + i].first = dist;
                // if(b_id == 0 /*&& (target_point_id == 83706315 || target_point_id == 504814)*/ ){
                //     printf("Point: %lu, Dist: %f\n", target_point_id, dist);
                // }
            }
        }
        __syncthreads();
        
        // 对邻居列表排序
        step_id = 1;
        substep_id = 1;
        
        for (; step_id <= num_of_visited_points_one_batch / 2; step_id *= 2) {
            substep_id = step_id;

            for (; substep_id >= 1; substep_id /= 2) {
                for (int temparory_id = 0; temparory_id < (num_of_visited_points_one_batch / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                    int unrollt_id = num_of_candidates + ((t_id + size_of_block * temparory_id) / substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                    
                    if (unrollt_id < num_of_candidates + num_of_visited_points_one_batch) {
                        if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                            if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        } else {
                            if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                                temporary_neighbor = neighbors_array[unrollt_id];
                                neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                                neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        //将候选列表与邻居列表merge之后排序
        
        for (int temparory_id = 0; temparory_id < (length_of_compared_list + size_of_block - 1) / size_of_block; temparory_id++) {
            int unrollt_id = num_of_candidates - length_of_compared_list + t_id + size_of_block * temparory_id;
            if (unrollt_id < num_of_candidates) {
                if(neighbors_array[unrollt_id + num_of_visited_points_one_batch].first == MAX) continue;
                if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + num_of_visited_points_one_batch].first) {
                    temporary_neighbor = neighbors_array[unrollt_id];
                    neighbors_array[unrollt_id] = neighbors_array[unrollt_id + num_of_visited_points_one_batch];
                    neighbors_array[unrollt_id + num_of_visited_points_one_batch] = temporary_neighbor;
                }
            }
        }
        __syncthreads();
        step_id = num_of_candidates / 2;
        substep_id = num_of_candidates / 2;
        for (; substep_id >= 1; substep_id /= 2) {
            for (int temparory_id = 0; temparory_id < (num_of_candidates / 2 + size_of_block - 1) / size_of_block; temparory_id++) {
                int unrollt_id = ((t_id + size_of_block * temparory_id)/ substep_id) * 2 * substep_id + ((t_id + size_of_block * temparory_id) & (substep_id - 1));
                if (unrollt_id < num_of_candidates) {
                    if (((t_id + size_of_block * temparory_id) / step_id) % 2 == 0) {
                        if (neighbors_array[unrollt_id].first > neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    } else {
                        if (neighbors_array[unrollt_id].first < neighbors_array[unrollt_id + substep_id].first) {
                            temporary_neighbor = neighbors_array[unrollt_id];
                            neighbors_array[unrollt_id] = neighbors_array[unrollt_id + substep_id];
                            neighbors_array[unrollt_id + substep_id] = temporary_neighbor;
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
        
        // //判断循环条件
        
        for (iteration = 0; iteration < (num_of_explored_points + size_of_warp - 1) / size_of_warp; iteration++) {
            int unrollt_id = lane_id + size_of_warp * iteration;
            crt_flag = 0;

            if(unrollt_id < num_of_explored_points){
                //crt_flag = flags[unrollt_id];
                if(neighbors_array[unrollt_id].second > 0 && neighbors_array[unrollt_id].second < total_num_of_points){
                    crt_flag = 1;
                }else if(neighbors_array[unrollt_id].second == 0){
                    if(check_zero == 0){
                        check_zero = 1;
                        crt_flag = 1;
                    }
                }
            }
            tmp_flag = __ballot_sync(FULL_MASK, crt_flag);

            if(tmp_flag != 0){
                break;
            }else if(iteration == (num_of_explored_points + size_of_warp - 1) / size_of_warp - 1){
                flag_all_blocks = 0;
            }
        }
        
        if(hash_iteration == 3){
            for(int i = 0; i < (size32 + size_of_block - 1) / size_of_block; i++){
                int unrollt_id = t_id + i * size_of_block;
                if(unrollt_id < size32){
                    data[unrollt_id] = 0;
                }
            }
            __syncthreads();
            
            for(int i = 0; i < (num_of_candidates * num_hash + size_of_block - 1) / size_of_block; i++){
                int unrollt_id = t_id + i * size_of_block;
                if(unrollt_id < num_of_candidates * num_hash){
                    int index = abs(neighbors_array[unrollt_id / num_hash].second);
                    if(index < total_num_of_points){
                       set_bit(hash_(unrollt_id % num_hash,index,random_number),data); 
                    }
                }
            }
            //__syncthreads();
            hash_iteration = 0;
        }
       
        hash_iteration++;
        
    }
   
    
}
