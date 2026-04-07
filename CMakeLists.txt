cmake_minimum_required(VERSION 3.21)

set(CMAKE_CUDA_COMPILER "/usr/local/cuda-12.3/bin/nvcc")

project(ANNSBaM LANGUAGES CXX CUDA C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 14)
# set(CMAKE_CXX_STANDARD_REQUIRED ON)

set (THREADS_PREFER_PTHREAD_FLAG ON)
find_package (Threads REQUIRED)
find_package (CUDA 12.3)

add_definitions(-D__ATOMIC_THREAD=10)

# set (nvidia_archs "70;80;90" CACHE STRING "NVIDIA compute architectures")
set (no_smartio_samples true CACHE BOOL "Do not use SISCI for examples")
set (no_smartio_benchmarks true CACHE BOOL "Do not use SISCI for benchmarks")
set (no_smartio true CACHE BOOL "Do not use SISCI for library or examples")
set (no_module true CACHE BOOL "Do not build kernel module")
set (no_cuda false CACHE BOOL "Do not build library with CUDA support")
set (no_cc false CACHE BOOL "Do not assume cache-coherent architecture")
set (no_fio true CACHE BOOL "Do not build FIO plugin")
set (BUILD_SHARED_LIBS true CACHE BOOL "Build shared library, set to false for static")




# Ensure MKLROOT is set
if(NOT DEFINED ENV{MKLROOT})
  message(FATAL_ERROR "MKLROOT environment variable is not set. Please set it to your MKL installation path.")
endif()

# Set MKL include and library directories
set(MKL_INCLUDE_DIR "$ENV{MKLROOT}/include")
set(MKL_LIBRARY_DIR "$ENV{MKLROOT}/lib/intel64")

option(ANNS_WRITE_SSD "Write the base index to SSD and skip search" OFF)
option(ANNS_ENABLE_SEARCH "Enable ANN search execution" ON)
option(ANNS_SEARCH_HOT_SPOT "Enable hotspot query workload" OFF)
option(ANNS_GMT_FASTPATH_NON_HOST_TAG "Bypass GMT host-cache miss path when page is not tagged in host cache" OFF)
set(ANNS_SEARCH_DIM "128" CACHE STRING "Compile-time search dimension used by block-search kernels")
set(ANNS_PAGE_FILTER_MODE "DELTA" CACHE STRING "Page-level filter mode: DELTA, RATIO, or OFF")
set_property(CACHE ANNS_PAGE_FILTER_MODE PROPERTY STRINGS DELTA RATIO OFF)
set(ANNS_PAGE_FILTER_DELTA "1.5f" CACHE STRING "Delta multiplier for page-level filtering")
set(ANNS_PAGE_FILTER_RATIO "0.3f" CACHE STRING "Retention ratio for ratio page filtering")
set(ANNS_PREIO_SKIP_MODE "OFF" CACHE STRING "bounded_pq_filter mode: OFF, CURRENT_POINT, PAGE_MIN_LB, or PAGE_ALL_VERTEX_LB")
set_property(CACHE ANNS_PREIO_SKIP_MODE PROPERTY STRINGS OFF CURRENT_POINT PAGE_MIN_LB PAGE_ALL_VERTEX_LB)
set(ANNS_PREIO_DELTA "1.1f" CACHE STRING "Delta multiplier for bounded_pq_filter threshold")
set(ANNS_PREIO_RANK_GATE_PERCENT "50" CACHE STRING "Only prune candidates in the tail rank percentage")
set(ANNS_PREIO_ERROR_BOUND "0.0f" CACHE STRING "Fallback PQ reconstruction-error bound")
option(ANNS_PREIO_USE_PAGE_MIN_ERROR "Use a per-page minimum PQ reconstruction error table" OFF)
option(ANNS_PREIO_USE_VERTEX_FP16_ERROR "Use a per-vertex fp16 PQ reconstruction error table" OFF)
option(ANNS_PREIO_SKIP_EXACT_VERTEX "Skip exact distance after bounded_pq_filter lower-bound scan when enabled" ON)

# Include MKL headers
include_directories(${MKL_INCLUDE_DIR})

# Link MKL libraries
link_directories(${MKL_LIBRARY_DIR})

set(BAM_DIR "${CMAKE_SOURCE_DIR}/GMT")
set(BAM_LIB_DIR "${BAM_DIR}/build/lib")
set(BAM_INCLUDE_DIR "${BAM_DIR}/include")


set (convert_warnings implicit-function-declaration incompatible-pointer-types int-conversion return-type unused-function unused-variable)
set (flags "")
foreach (flag ${convert_warnings})
    string (APPEND flags " -Werror=${flag}")
endforeach()
set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wall -Wextra ${flags}" CACHE INTERNAL "" FORCE)
set (CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS} ${CMAKE_C_FLAGS_DEBUG} -g -DDEBUG" CACHE INTERNAL "" FORCE)
set (CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -O2" CACHE INTERNAL "" FORCE)
set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -std=c++11 -fopenmp -pthread" CACHE INTERNAL "" FORCE)
set (CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_DEBUG} -g -DDEBUG " CACHE INTERNAL "" FORCE)
set (CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O2 -std=c++11" CACHE INTERNAL "" FORCE)
set (CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -lineinfo -D__CUDA__ -D__CUDACC__ -O3;-std=c++11;${GPU_ARCHS}")
set (CUDA_NVCC_FLAGS_RELEASE "${CMAKE_NVCC_FLAGS_RELEASE} -O2" CACHE INTERNAL "" FORCE)


add_subdirectory(${BAM_DIR})
include_directories(${CUDA_INCLUDE_DIRS})
find_package(OpenMP REQUIRED)

link_directories(${BAM_LIB_DIR})

# add_subdirectory(functions)

message(${CMAKE_SOURCE_DIR})

include_directories(${BAM_INCLUDE_DIR})
include_directories(${CMAKE_SOURCE_DIR}/hybrid)
include_directories(${CMAKE_SOURCE_DIR}/graph/graph_index)
include_directories(${CMAKE_SOURCE_DIR}/RVQ)
include_directories(${CMAKE_SOURCE_DIR}/functions)
include_directories(${CMAKE_SOURCE_DIR}/graph/graph_kernel_operation)
include_directories(${CMAKE_SOURCE_DIR}/GMT/include/freestanding/include)

set(BAM_DIR "${CMAKE_SOURCE_DIR}/GMT")
set(BAM_LIB_DIR "${BAM_DIR}/build/lib")
set(BAM_INCLUDE_DIR "${BAM_DIR}/include")
set(BAM_SRC_DIR "${BAM_DIR}/src")

include_directories(${BAM_INCLUDE_DIR})
include_directories(${BAM_INCLUDE_DIR}/freestanding/include)
include_directories(${BAM_SRC_DIR}/linux)
include_directories(${BAM_SRC_DIR})

link_directories(${BAM_LIB_DIR})

file(GLOB BAM_SRC_FILES
    "${BAM_SRC_DIR}/*.cpp"
    "${BAM_SRC_DIR}/dis/*.cu"
    "${BAM_SRC_DIR}/linux/*.cpp"
)
# Search
set(SOURCE_FILES 
    ${BAM_SRC_FILES}
    # ${CMAKE_SOURCE_DIR}/hybrid/hybrid.cpp
    ${CMAKE_SOURCE_DIR}/query.cu
    ${CMAKE_SOURCE_DIR}/RVQ/RVQ.cu
    #${CMAKE_SOURCE_DIR}/graph/graph_index/nsw_graph_operations.cu
    ${CMAKE_SOURCE_DIR}/functions/distance_kernel.cu
    ${CMAKE_SOURCE_DIR}/functions/selectMin1.cu
)

add_executable(query ${SOURCE_FILES})

set(RVQ_TOOL_SOURCE_FILES
    ${BAM_SRC_FILES}
    ${CMAKE_SOURCE_DIR}/scripts/rvq_tool.cu
    ${CMAKE_SOURCE_DIR}/RVQ/RVQ.cu
    ${CMAKE_SOURCE_DIR}/functions/distance_kernel.cu
    ${CMAKE_SOURCE_DIR}/functions/selectMin1.cu
)

add_executable(rvq_tool ${RVQ_TOOL_SOURCE_FILES})

target_link_libraries(query libnvm ${CUDA_LIBRARIES} -lcublas -L/opt/intel/oneapi/mkl/2024.2/lib -lmkl_rt -fopenmp -lnvToolsExt)
target_link_libraries(rvq_tool libnvm ${CUDA_LIBRARIES} -lcublas -L/opt/intel/oneapi/mkl/2024.2/lib -lmkl_rt -fopenmp -lnvToolsExt)

set(ANNS_PAGE_FILTER_MODE_VALUE 0)
if(ANNS_PAGE_FILTER_MODE STREQUAL "RATIO")
  set(ANNS_PAGE_FILTER_MODE_VALUE 1)
elseif(ANNS_PAGE_FILTER_MODE STREQUAL "OFF")
  set(ANNS_PAGE_FILTER_MODE_VALUE 2)
endif()

set(ANNS_PREIO_SKIP_MODE_VALUE 0)
if(ANNS_PREIO_SKIP_MODE STREQUAL "CURRENT_POINT")
  set(ANNS_PREIO_SKIP_MODE_VALUE 1)
elseif(ANNS_PREIO_SKIP_MODE STREQUAL "PAGE_MIN_LB")
  set(ANNS_PREIO_SKIP_MODE_VALUE 2)
elseif(ANNS_PREIO_SKIP_MODE STREQUAL "PAGE_ALL_VERTEX_LB")
  set(ANNS_PREIO_SKIP_MODE_VALUE 3)
endif()

if(ANNS_PREIO_USE_PAGE_MIN_ERROR)
  set(ANNS_PREIO_USE_PAGE_MIN_ERROR_VALUE 1)
else()
  set(ANNS_PREIO_USE_PAGE_MIN_ERROR_VALUE 0)
endif()

if(ANNS_PREIO_USE_VERTEX_FP16_ERROR)
  set(ANNS_PREIO_USE_VERTEX_FP16_ERROR_VALUE 1)
else()
  set(ANNS_PREIO_USE_VERTEX_FP16_ERROR_VALUE 0)
endif()

if(ANNS_PREIO_SKIP_EXACT_VERTEX)
  set(ANNS_PREIO_SKIP_EXACT_VERTEX_VALUE 1)
else()
  set(ANNS_PREIO_SKIP_EXACT_VERTEX_VALUE 0)
endif()

if(ANNS_WRITE_SSD)
  set(ANNS_WRITE_SSD_VALUE 1)
else()
  set(ANNS_WRITE_SSD_VALUE 0)
endif()

if(ANNS_ENABLE_SEARCH)
  set(ANNS_ENABLE_SEARCH_VALUE 1)
else()
  set(ANNS_ENABLE_SEARCH_VALUE 0)
endif()

if(ANNS_SEARCH_HOT_SPOT)
  set(ANNS_SEARCH_HOT_SPOT_VALUE 1)
else()
  set(ANNS_SEARCH_HOT_SPOT_VALUE 0)
endif()

if(ANNS_GMT_FASTPATH_NON_HOST_TAG)
  set(ANNS_GMT_FASTPATH_NON_HOST_TAG_VALUE 1)
else()
  set(ANNS_GMT_FASTPATH_NON_HOST_TAG_VALUE 0)
endif()

target_compile_definitions(query PRIVATE
    USE_L2_DIST_
    _CUDA
    __CUDA__
    ANNS_WRITE_SSD=${ANNS_WRITE_SSD_VALUE}
    ANNS_ENABLE_SEARCH=${ANNS_ENABLE_SEARCH_VALUE}
    SEARCH_HOT_SPOT=${ANNS_SEARCH_HOT_SPOT_VALUE}
    ANNS_SEARCH_DIM=${ANNS_SEARCH_DIM}
    ANNS_PAGE_FILTER_MODE=${ANNS_PAGE_FILTER_MODE_VALUE}
    ANNS_PAGE_FILTER_DELTA=${ANNS_PAGE_FILTER_DELTA}
    ANNS_PAGE_FILTER_RATIO=${ANNS_PAGE_FILTER_RATIO}
    ANNS_PREIO_SKIP_MODE=${ANNS_PREIO_SKIP_MODE_VALUE}
    ANNS_PREIO_DELTA=${ANNS_PREIO_DELTA}
    ANNS_PREIO_RANK_GATE_PERCENT=${ANNS_PREIO_RANK_GATE_PERCENT}
    ANNS_PREIO_ERROR_BOUND=${ANNS_PREIO_ERROR_BOUND}
    ANNS_PREIO_USE_PAGE_MIN_ERROR=${ANNS_PREIO_USE_PAGE_MIN_ERROR_VALUE}
    ANNS_PREIO_USE_VERTEX_FP16_ERROR=${ANNS_PREIO_USE_VERTEX_FP16_ERROR_VALUE}
    ANNS_PREIO_SKIP_EXACT_VERTEX=${ANNS_PREIO_SKIP_EXACT_VERTEX_VALUE}
    GMT_FASTPATH_NON_HOST_TAG=${ANNS_GMT_FASTPATH_NON_HOST_TAG_VALUE}
)

target_compile_definitions(rvq_tool PRIVATE USE_L2_DIST_ _CUDA __CUDA__)
target_compile_definitions(rvq_tool PRIVATE ANNS_SEARCH_DIM=${ANNS_SEARCH_DIM})

set_target_properties(query PROPERTIES CUDA_ARCHITECTURES "89")
set_target_properties(rvq_tool PROPERTIES CUDA_ARCHITECTURES "89")

#Build
# set(SOURCE_FILES 
#     ${BAM_SRC_FILES}
#     ${CMAKE_SOURCE_DIR}/build.cu
#     # ${CMAKE_SOURCE_DIR}/graph/graph_index/nsw_graph_operations.cu
# )

# add_executable(build ${SOURCE_FILES})

# target_link_libraries(build libnvm ${CUDA_LIBRARIES} -lcublas -L/opt/intel/oneapi/mkl/2024.2/lib -lmkl_rt -fopenmp)

# target_compile_definitions(build PRIVATE USE_L2_DIST_ _CUDA __CUDA__)

# set_target_properties(build PROPERTIES CUDA_ARCHITECTURES "70;80;90")
