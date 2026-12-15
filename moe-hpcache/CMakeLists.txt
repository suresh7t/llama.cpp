set(TARGET moe-hpcache)

set(HPCACHE_SOURCES
    moe-provider.cpp
    ${PROJECT_SOURCE_DIR}/common/json.cpp
    ${PROJECT_SOURCE_DIR}/common/json.h
    moe-provider.cpp
    hpcache-io.cpp
    hpcache-io.h
    hpcache-lazy-map.h
    hpcache-placement.cpp
    hpcache-placement.h
    hpcache-scheduler.cpp
    hpcache-scheduler.h
    hpcache.cpp
    hpcache.h
    hpcache-sync.h
)

# the doorbell decode needs the CUDA runtime for pinned memory and three small kernels
set(HPCACHE_WITH_CUDA OFF)
if (GGML_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if (CMAKE_CUDA_COMPILER)
        if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "native")
        endif()
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(HPCACHE_WITH_CUDA ON)
        list(APPEND HPCACHE_SOURCES
            hpcache-arena.cpp
            hpcache-arena.h
            hpcache-cuda.cu
            hpcache-cuda.h
            hpcache-cpu.cpp
            hpcache-cpu.h
            hpcache-iq512.cpp
            hpcache-iq512.h
            hpcache-iq256.cpp
            hpcache-iq256.h
            hpcache-decode.cpp
            hpcache-decode.h
            hpcache-draft-head.cpp
            hpcache-draft-head.h
        )
    endif()
endif()

add_library(${TARGET} SHARED ${HPCACHE_SOURCES})

target_include_directories(${TARGET} PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/common
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/src
)
target_link_libraries(${TARGET} PUBLIC ggml vendor::nlohmann vendor::sheredom)
target_compile_features(${TARGET} PUBLIC cxx_std_17)

if (HPCACHE_WITH_CUDA)
    # the shared runtime, like ggml-cuda: one runtime instance and one context per process
    target_link_libraries(${TARGET} PUBLIC CUDA::cudart)
    # the driver API for the virtual memory of the expert pool (cuMemAddressReserve, cuMemCreate, cuMemMap), as ggml-cuda's pool
    target_link_libraries(${TARGET} PRIVATE CUDA::cuda_driver)
    target_compile_definitions(${TARGET} PRIVATE HPCACHE_CUDA)
    # the multi-token i-quant rows are AVX-512 code, called only after a CPUID check (MSVC takes the intrinsics without flags)
    if (NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        set_source_files_properties(hpcache-iq512.cpp PROPERTIES COMPILE_OPTIONS
            "-mavx2;-mfma;-mf16c;-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx512vpopcntdq")
        # the same rows for AVX2 + AVX-VNNI without AVX-512 (Alder Lake and later client cores)
        set_source_files_properties(hpcache-iq256.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavxvnni")
    endif()
    # benchmark event log, see hpcache-metrics.h; off unless asked for, the stamps and the logger are not compiled
    option(HPCACHE_EVENT_LOG "moe-hpcache: build the event log for benchmarks" OFF)
    if (HPCACHE_EVENT_LOG)
        target_sources(${TARGET} PRIVATE hpcache-metrics.cpp hpcache-metrics.h)
        target_compile_definitions(${TARGET} PRIVATE HPCACHE_EVENT_LOG)
    endif()
endif()

if (WIN32)
    # WaitOnAddress and WakeByAddress (hpcache-sync.h)
    target_link_libraries(${TARGET} PRIVATE synchronization)
    set_target_properties(${TARGET} PROPERTIES OUTPUT_NAME moe-hpcache)
else()
    set_target_properties(${TARGET} PROPERTIES OUTPUT_NAME moe-hpcache PREFIX "")
endif()

if (LLAMA_BUILD_TOOLS AND LLAMA_BUILD_COMMON)
    add_subdirectory(calibrate)
endif()
