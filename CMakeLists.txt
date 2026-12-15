cmake_minimum_required(VERSION 3.20)
project(SphereLUT VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SPHERELUT_AVX512 "Enable x86-64 AVX-512F/BW/VL (+VBMI) SIMD kernels" OFF)
option(SPHERELUT_NATIVE "Enable host-native ISA tuning (-march=native on GCC/Clang)" OFF)

find_package(Threads REQUIRED)

function(spherelut_configure_target tgt)
    target_include_directories(${tgt} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/runtime")
    target_link_libraries(${tgt} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    if(WIN32)
        target_link_libraries(${tgt} PRIVATE ws2_32)
    endif()
    if(MSVC)
        target_compile_options(${tgt} PRIVATE /O2 /EHsc /W3)
        if(SPHERELUT_AVX512 OR SPHERELUT_NATIVE)
            target_compile_options(${tgt} PRIVATE /arch:AVX512)
        endif()
    else()
        target_compile_options(${tgt} PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
        if(SPHERELUT_NATIVE)
            target_compile_options(${tgt} PRIVATE -march=native)
        elseif(SPHERELUT_AVX512)
            target_compile_options(${tgt} PRIVATE -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vbmi -mfma -mf16c)
        endif()
    endif()
endfunction()

add_executable(spherelut-cli
    runtime/spherelut_cli.cpp
    runtime/spherelut_avx512_decode.cpp
)
spherelut_configure_target(spherelut-cli)

add_executable(spherelut-bench
    runtime/spherelut_cli.cpp
    runtime/spherelut_avx512_decode.cpp
)
target_compile_definitions(spherelut-bench PRIVATE SPHERELUT_DEFAULT_BENCH=1)
spherelut_configure_target(spherelut-bench)

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/spherelut_sm89_decode.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/spherelut_sm89_decode.cu"
    COPYONLY
)
