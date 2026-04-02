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
set (no_module true CACHE BOOL "Do not build kernel module" FORCE)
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

set(ANNS_STORAGE_BACKEND "GMT_GAS" CACHE STRING "Storage backend directory (e.g. bam, GMT_GAS)")
option(ANNS_BUILD_BACKEND_BENCHMARKS "Build backend-only benchmark targets" OFF)
option(ANNS_WRITE_SSD "Write the base index to SSD and skip search" OFF)
option(ANNS_ENABLE_SEARCH "Enable ANN search execution" ON)
option(ANNS_SEARCH_HOT_SPOT "Enable hotspot query workload" ON)
option(ANNS_GMT_USE_HOST_CACHE "Enable GMT host cache" ON)
option(ANNS_GMT_ACCESS_HOST_CACHE_WITH_ZERO_COPY "Enable GMT host-cache zero-copy fetch path" ON)
option(ANNS_GMT_DIRECT_ZERO_COPY "Enable GMT direct zero-copy host path" ON)
option(ANNS_GMT_FASTPATH_NON_HOST_TAG "For GMT, bypass host-cache miss path and use acquire_page() when CACHED_BY_HOST is not set" OFF)
option(ANNS_HNSW_ENTRY_POINT "Use the in-memory HNSW/Vamana graph as the entry-point generator instead of RVQ" OFF)
set(ANNS_SEARCH_DIM "100" CACHE STRING "Compile-time search dimension used by block-search kernels")
set(ANNS_CUDA_ARCHS "89" CACHE STRING "CUDA architectures for this build")
set(ANNS_PAGE_FILTER_MODE "DELTA" CACHE STRING "Page-level neighbor filtering mode: DELTA, RATIO, or OFF")
set_property(CACHE ANNS_PAGE_FILTER_MODE PROPERTY STRINGS DELTA RATIO OFF)
set(ANNS_PAGE_FILTER_DELTA "1.5f" CACHE STRING "Delta multiplier for kth-distance page filtering")
set(ANNS_PAGE_FILTER_RATIO "0.3f" CACHE STRING "Retention ratio for page-level ratio filtering")
set(ANNS_PREIO_SKIP_MODE "OFF" CACHE STRING "Pre-I/O pruning mode: OFF, CURRENT_POINT, PAGE_MIN_LB, or PAGE_ALL_VERTEX_LB")
set_property(CACHE ANNS_PREIO_SKIP_MODE PROPERTY STRINGS OFF CURRENT_POINT PAGE_MIN_LB PAGE_ALL_VERTEX_LB)
set(ANNS_PREIO_DELTA "1.1f" CACHE STRING "Delta multiplier for pre-I/O pruning threshold")
set(ANNS_PREIO_RANK_GATE_PERCENT "50" CACHE STRING "Only prune candidates in the tail rank percentage (25/50/75/90)")
set(ANNS_PREIO_ERROR_BOUND "0.0f" CACHE STRING "Heuristic PQ reconstruction-error bound used for pre-I/O pruning")
option(ANNS_PREIO_USE_PAGE_MIN_ERROR "Use a per-page minimum PQ reconstruction error table instead of a global heuristic bound" OFF)
option(ANNS_PREIO_USE_VERTEX_FP16_ERROR "Use a per-vertex fp16 PQ reconstruction error table for pre-I/O pruning" OFF)
option(ANNS_PREIO_SKIP_EXACT_VERTEX "Skip per-vertex exact distance after pre-I/O lower-bound scan when enabled" ON)

set(BAM_DIR "${CMAKE_SOURCE_DIR}/${ANNS_STORAGE_BACKEND}")
if(NOT EXISTS "${BAM_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "ANNS_STORAGE_BACKEND='${ANNS_STORAGE_BACKEND}' is invalid: missing ${BAM_DIR}/CMakeLists.txt")
endif()

if(ANNS_STORAGE_BACKEND STREQUAL "GMT_GAS")
  if(ANNS_GMT_USE_HOST_CACHE)
    add_definitions(-DUSE_HOST_CACHE=1)
  else()
    add_definitions(-DUSE_HOST_CACHE=0)
  endif()
  if(ANNS_GMT_ACCESS_HOST_CACHE_WITH_ZERO_COPY)
    add_definitions(-DACCESS_HOST_CACHE_WITH_ZERO_COPY=1)
  else()
    add_definitions(-DACCESS_HOST_CACHE_WITH_ZERO_COPY=0)
  endif()
  if(ANNS_GMT_DIRECT_ZERO_COPY)
    add_definitions(-DDIRECT_ZERO_COPY=1)
  else()
    add_definitions(-DDIRECT_ZERO_COPY=0)
  endif()
  if(ANNS_GMT_FASTPATH_NON_HOST_TAG)
    add_definitions(-DGMT_FASTPATH_NON_HOST_TAG=1)
  else()
    add_definitions(-DGMT_FASTPATH_NON_HOST_TAG=0)
  endif()
endif()

# Include MKL headers
include_directories(${MKL_INCLUDE_DIR})

# Link MKL libraries
link_directories(${MKL_LIBRARY_DIR})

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
include_directories(${CMAKE_SOURCE_DIR}/${ANNS_STORAGE_BACKEND}/include/freestanding/include)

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

if(ANNS_STORAGE_BACKEND STREQUAL "GMT_GAS")
    if(ANNS_GMT_USE_HOST_CACHE)
        target_compile_definitions(query PRIVATE USE_HOST_CACHE=1)
    else()
        target_compile_definitions(query PRIVATE USE_HOST_CACHE=0)
    endif()
    if(ANNS_GMT_ACCESS_HOST_CACHE_WITH_ZERO_COPY)
        target_compile_definitions(query PRIVATE ACCESS_HOST_CACHE_WITH_ZERO_COPY=1)
    else()
        target_compile_definitions(query PRIVATE ACCESS_HOST_CACHE_WITH_ZERO_COPY=0)
    endif()
    if(ANNS_GMT_DIRECT_ZERO_COPY)
        target_compile_definitions(query PRIVATE DIRECT_ZERO_COPY=1)
    else()
        target_compile_definitions(query PRIVATE DIRECT_ZERO_COPY=0)
    endif()
    if(ANNS_GMT_FASTPATH_NON_HOST_TAG)
        target_compile_definitions(query PRIVATE GMT_FASTPATH_NON_HOST_TAG=1)
    else()
        target_compile_definitions(query PRIVATE GMT_FASTPATH_NON_HOST_TAG=0)
    endif()
endif()

target_link_libraries(query libnvm ${CUDA_LIBRARIES} -lcublas -L/opt/intel/oneapi/mkl/2024.2/lib -lmkl_rt -fopenmp -lnvToolsExt)
target_link_libraries(rvq_tool libnvm ${CUDA_LIBRARIES} -lcublas -L/opt/intel/oneapi/mkl/2024.2/lib -lmkl_rt -fopenmp -lnvToolsExt)

target_compile_definitions(query PRIVATE USE_L2_DIST_ _CUDA __CUDA__)
target_compile_definitions(query PRIVATE ANNS_SEARCH_DIM=${ANNS_SEARCH_DIM})
target_compile_definitions(rvq_tool PRIVATE USE_L2_DIST_ _CUDA __CUDA__)
target_compile_definitions(rvq_tool PRIVATE ANNS_SEARCH_DIM=${ANNS_SEARCH_DIM})
if(ANNS_HNSW_ENTRY_POINT)
    target_compile_definitions(query PRIVATE HNSW_ENTRY_POINT=1)
else()
    target_compile_definitions(query PRIVATE HNSW_ENTRY_POINT=0)
endif()
if(ANNS_PAGE_FILTER_MODE STREQUAL "DELTA")
    set(ANNS_PAGE_FILTER_MODE_VALUE 0)
elseif(ANNS_PAGE_FILTER_MODE STREQUAL "RATIO")
    set(ANNS_PAGE_FILTER_MODE_VALUE 1)
elseif(ANNS_PAGE_FILTER_MODE STREQUAL "OFF")
    set(ANNS_PAGE_FILTER_MODE_VALUE 2)
else()
    message(FATAL_ERROR "Unsupported ANNS_PAGE_FILTER_MODE='${ANNS_PAGE_FILTER_MODE}'. Use DELTA, RATIO, or OFF.")
endif()
target_compile_definitions(query PRIVATE ANNS_PAGE_FILTER_MODE=${ANNS_PAGE_FILTER_MODE_VALUE})
target_compile_definitions(query PRIVATE ANNS_PAGE_FILTER_DELTA=${ANNS_PAGE_FILTER_DELTA})
target_compile_definitions(query PRIVATE ANNS_PAGE_FILTER_RATIO=${ANNS_PAGE_FILTER_RATIO})
if(ANNS_PREIO_SKIP_MODE STREQUAL "OFF")
    set(ANNS_PREIO_SKIP_MODE_VALUE 0)
elseif(ANNS_PREIO_SKIP_MODE STREQUAL "CURRENT_POINT")
    set(ANNS_PREIO_SKIP_MODE_VALUE 1)
elseif(ANNS_PREIO_SKIP_MODE STREQUAL "PAGE_MIN_LB")
    set(ANNS_PREIO_SKIP_MODE_VALUE 2)
elseif(ANNS_PREIO_SKIP_MODE STREQUAL "PAGE_ALL_VERTEX_LB")
    set(ANNS_PREIO_SKIP_MODE_VALUE 3)
else()
    message(FATAL_ERROR "Unsupported ANNS_PREIO_SKIP_MODE='${ANNS_PREIO_SKIP_MODE}'. Use OFF, CURRENT_POINT, PAGE_MIN_LB, or PAGE_ALL_VERTEX_LB.")
endif()
target_compile_definitions(query PRIVATE ANNS_PREIO_SKIP_MODE=${ANNS_PREIO_SKIP_MODE_VALUE})
target_compile_definitions(query PRIVATE ANNS_PREIO_DELTA=${ANNS_PREIO_DELTA})
target_compile_definitions(query PRIVATE ANNS_PREIO_RANK_GATE_PERCENT=${ANNS_PREIO_RANK_GATE_PERCENT})
target_compile_definitions(query PRIVATE ANNS_PREIO_ERROR_BOUND=${ANNS_PREIO_ERROR_BOUND})
if(ANNS_PREIO_USE_PAGE_MIN_ERROR)
    target_compile_definitions(query PRIVATE ANNS_PREIO_USE_PAGE_MIN_ERROR=1)
else()
    target_compile_definitions(query PRIVATE ANNS_PREIO_USE_PAGE_MIN_ERROR=0)
endif()
if(ANNS_PREIO_USE_VERTEX_FP16_ERROR)
    target_compile_definitions(query PRIVATE ANNS_PREIO_USE_VERTEX_FP16_ERROR=1)
else()
    target_compile_definitions(query PRIVATE ANNS_PREIO_USE_VERTEX_FP16_ERROR=0)
endif()
if(ANNS_PREIO_SKIP_EXACT_VERTEX)
    target_compile_definitions(query PRIVATE ANNS_PREIO_SKIP_EXACT_VERTEX=1)
else()
    target_compile_definitions(query PRIVATE ANNS_PREIO_SKIP_EXACT_VERTEX=0)
endif()
if(ANNS_WRITE_SSD)
    target_compile_definitions(query PRIVATE ANNS_WRITE_SSD=1)
else()
    target_compile_definitions(query PRIVATE ANNS_WRITE_SSD=0)
endif()
if(ANNS_ENABLE_SEARCH)
    target_compile_definitions(query PRIVATE ANNS_ENABLE_SEARCH=1)
else()
    target_compile_definitions(query PRIVATE ANNS_ENABLE_SEARCH=0)
endif()
if(ANNS_SEARCH_HOT_SPOT)
    target_compile_definitions(query PRIVATE SEARCH_HOT_SPOT=1)
else()
    target_compile_definitions(query PRIVATE SEARCH_HOT_SPOT=0)
endif()

set_target_properties(query PROPERTIES CUDA_ARCHITECTURES "${ANNS_CUDA_ARCHS}")
set_target_properties(rvq_tool PROPERTIES CUDA_ARCHITECTURES "${ANNS_CUDA_ARCHS}")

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
