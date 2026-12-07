cmake_minimum_required(VERSION 3.16)
project(av2_repnet_int LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(av2_repnet_cli
    src/av2_repnet_int.cpp
    src/main_cli.cpp
)
target_include_directories(av2_repnet_cli PRIVATE include)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(av2_repnet_cli PRIVATE -O3 -Wall -Wextra)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        target_compile_options(av2_repnet_cli PRIVATE -mavx2)
    endif()
endif()

option(BUILD_CUDA_REF "Build pure-integer CUDA reference kernel for cross-platform MD5 test" OFF)
if(BUILD_CUDA_REF)
    enable_language(CUDA)
    add_executable(av2_repnet_cuda_ref
        src/av2_repnet_int.cpp
        src/cuda_int_ref.cu
    )
    target_include_directories(av2_repnet_cuda_ref PRIVATE include)
endif()
