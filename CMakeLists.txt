cmake_minimum_required(VERSION 3.24)
project(HFT_Engine VERSION 1.0.0 LANGUAGES CXX)

# --- 1. Global standards and build type ---------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)  # strict ISO C++

# Never silently fall back to an unoptimised/unspecified build for benchmarks.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

option(HFT_BUILD_TESTS        "Build the unit tests (fetches GoogleTest)"                         ON)
option(HFT_MARCH_NATIVE       "Compile for the build machine's CPU (-march=native); OFF for CI" ON)
option(HFT_BUILD_EXPERIMENTAL "Also build the experimental parts (GPU/DSL/WebSocket/execution/WAL)" OFF)
set(HFT_SANITIZER "" CACHE STRING "Sanitizer for all targets: address, thread or undefined (empty = none)")

include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_supported OUTPUT ipo_msg)

# --- 2. Per-target compile flags (never global: third-party code is left alone) -
# -ffast-math is deliberately NOT used: it removed inf/NaN semantics (breaking
# the SPFA code under clang) and gave no measurable speedup.
function(hft_target_defaults tgt)
    if(MSVC)
        target_compile_options(${tgt} PRIVATE /W4 /WX /Zc:preprocessor /wd4324)
    else()
        target_compile_options(${tgt} PRIVATE -Wall -Wextra -Wpedantic -Werror)
        if(HFT_MARCH_NATIVE)
            target_compile_options(${tgt} PRIVATE -march=native -mtune=native)
        endif()
        if(HFT_SANITIZER)
            target_compile_options(${tgt} PRIVATE -fsanitize=${HFT_SANITIZER} -fno-omit-frame-pointer)
            target_link_options(${tgt} PRIVATE -fsanitize=${HFT_SANITIZER})
        endif()
    endif()
endfunction()

# Production code additionally disables RTTI (test targets link GoogleTest, which needs it).
function(hft_target_production tgt)
    hft_target_defaults(${tgt})
    if(NOT MSVC)
        target_compile_options(${tgt} PRIVATE -fno-rtti)
    endif()
    if(ipo_supported AND NOT HFT_SANITIZER)
        set_target_properties(${tgt} PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
    endif()
endfunction()

find_package(Threads REQUIRED)

# =============================================================================
# CORE: SPSC ring, SBE decode, order book, timing, TCP loopback benchmark
# (no GPU, no Boost, no simdjson on the main path)
# =============================================================================
add_library(hft_core STATIC src/thread_pinning.cpp)
target_include_directories(hft_core PUBLIC include)
target_link_libraries(hft_core PUBLIC Threads::Threads)
hft_target_production(hft_core)

add_executable(bench_core src/bench_core.cpp)
target_link_libraries(bench_core PRIVATE hft_core)
hft_target_production(bench_core)

add_executable(benchmark_parsers src/benchmark_parsers.cpp)
target_link_libraries(benchmark_parsers PRIVATE hft_core)
hft_target_production(benchmark_parsers)

# TCP loopback latency benchmark: Linux + liburing + Boost.Asio (socket setup only).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_library(URING_LIB uring)
    find_path(URING_INCLUDE liburing.h)
    find_package(Boost QUIET)
    if(URING_LIB AND URING_INCLUDE AND Boost_FOUND)
        add_executable(benchmark_tcp_loopback src/benchmark_tcp_loopback.cpp)
        target_include_directories(benchmark_tcp_loopback PRIVATE ${URING_INCLUDE})
        target_compile_definitions(benchmark_tcp_loopback PRIVATE BOOST_ASIO_DISABLE_IO_URING)
        target_link_libraries(benchmark_tcp_loopback PRIVATE hft_core Boost::headers ${URING_LIB})
        hft_target_production(benchmark_tcp_loopback)
    else()
        message(STATUS "benchmark_tcp_loopback skipped (need liburing and Boost headers)")
    endif()
else()
    message(STATUS "benchmark_tcp_loopback skipped (Linux only)")
endif()

# --- Tests ---------------------------------------------------------------------
if(HFT_BUILD_TESTS)
    enable_testing()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    )
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
    include(GoogleTest)

    add_executable(core_tests
        tests/spsc_ringbuffer_test.cpp
        tests/order_book_test.cpp
        tests/timing_test.cpp
    )
    target_link_libraries(core_tests PRIVATE hft_core GTest::gtest_main)
    hft_target_defaults(core_tests)
    gtest_discover_tests(core_tests)
endif()

# =============================================================================
# EXPERIMENTAL: CUDA Bellman-Ford arbitrage, DSL, WebSocket/UDP feeds, WAL,
# TLS execution engine, the "phase7-*" demo binary
# =============================================================================
if(HFT_BUILD_EXPERIMENTAL)
    include(FetchContent)

    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(CMAKE_CUDA_ARCHITECTURES "native")
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math -Xptxas -O3,-v")
        add_compile_definitions(HAS_CUDA)
        message(STATUS "CUDA toolchain detected and activated.")
    else()
        message(WARNING "No CUDA compiler found. GPU modules will be skipped.")
    endif()

    FetchContent_Declare(
        simdjson
        URL https://github.com/simdjson/simdjson/archive/refs/tags/v3.10.1.tar.gz
        URL_HASH SHA256=1E8F881CB2C0F626C56CD3665832F1E97B9D4FFC648AD9E1067C134862BBA060
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(simdjson)
    if(MSVC)
        set_target_properties(simdjson PROPERTIES SYSTEM ON)
        target_compile_options(simdjson PRIVATE /W0)
    endif()

    find_package(Boost REQUIRED)
    find_package(OpenSSL QUIET)

    set(EXPERIMENTAL_SOURCES src/execution_engine.cpp src/wal_writer.cpp)
    if(CMAKE_CUDA_COMPILER)
        list(APPEND EXPERIMENTAL_SOURCES
            src/cuda_test.cu
            src/graph_generator.cu
            src/bellman_ford.cu
            src/live_arbitrage.cu
            src/arbitrage_optimized.cu
        )
    endif()
    add_library(hft_experimental STATIC ${EXPERIMENTAL_SOURCES})
    target_link_libraries(hft_experimental PUBLIC hft_core Boost::headers Boost::disable_autolinking simdjson::simdjson)
    target_compile_options(hft_experimental PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-Wno-deprecated-literal-operator>)
    if(OPENSSL_FOUND)
        target_link_libraries(hft_experimental PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    endif()
    hft_target_production(hft_experimental)

    add_executable(hft_engine src/main.cpp)
    target_link_libraries(hft_engine PRIVATE hft_experimental)
    hft_target_production(hft_engine)

    if(HFT_BUILD_TESTS)
        set(EXPERIMENTAL_TEST_SOURCES
            tests/main_test.cpp
            tests/dsl_lexer_test.cpp
            tests/dsl_parser_test.cpp
            tests/dsl_compiler_test.cpp
            tests/dsl_vm_test.cpp
            tests/algorithm_test.cpp
            tests/stream_parser_test.cpp
            tests/wal_test.cpp
        )
        if(CMAKE_CUDA_COMPILER)
            list(APPEND EXPERIMENTAL_TEST_SOURCES
                tests/vram_updater_test.cpp
                tests/live_arbitrage_test.cpp
                tests/graph_generator_test.cu
                tests/cross_validation_test.cu
                tests/bf_kernel_v2_test.cu
                tests/numerical_stability_test.cu
                tests/memory_pattern_test.cu
            )
        endif()
        add_executable(experimental_tests ${EXPERIMENTAL_TEST_SOURCES})
        target_link_libraries(experimental_tests PRIVATE hft_experimental GTest::gtest_main)
        hft_target_defaults(experimental_tests)
        gtest_discover_tests(experimental_tests)
    endif()
endif()
