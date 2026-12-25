# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.30)

set(FASTLFS_SOURCES
        # rasterizer
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/rasterization_api.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/forward.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/backward.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/backward_blend.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/backward_sparse.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/backward_preprocess_fast_nomip.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/backward_preprocess_fast_mip.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/backward_preprocess_generic_nomip.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/backward_preprocess_generic_mip.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/backward_preprocess_camgrad_nomip.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/backward_preprocess_camgrad_mip.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/backward_preprocess_native_nomip.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/backward_preprocess_native_mip.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/src/pop_scores.cu
        # optimizer
        ${CMAKE_CURRENT_SOURCE_DIR}/optimizer/src/adam_api.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/optimizer/src/adam_shN_joint.cu
)

# One unified library - renamed from fastgs_backend to fastlfs_backend
add_library(fastlfs_backend STATIC ${FASTLFS_SOURCES})

set_target_properties(fastlfs_backend PROPERTIES
        CUDA_ARCHITECTURES "${LichtFeld-Studio_CUDA_ARCH}"
        CUDA_SEPARABLE_COMPILATION OFF
        POSITION_INDEPENDENT_CODE ON
)

target_include_directories(fastlfs_backend
        PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/rasterization/include
        ${CMAKE_CURRENT_SOURCE_DIR}/optimizer/include
        ${CMAKE_CURRENT_SOURCE_DIR}/utils
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src/core/include
        ${CUDAToolkit_INCLUDE_DIRS}
        PRIVATE
        ${CMAKE_SOURCE_DIR}/src/training/include
)

# The arena singleton resolves from lfs_core when this static backend reaches its final link.
target_link_libraries(fastlfs_backend
        PUBLIC
        lfs_backend_configuration
        CUDA::cudart
        CUDA::curand
        ${CUDA_CUDA_LIBRARY}
        lfs_core_cuda  # CUDA utilities from core module (memory arena)
)

target_compile_options(fastlfs_backend PRIVATE
  # CUDA device code + MSVC host compiler flags (Windows only)
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:-O0 -g>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:-O3 --use_fast_math --expt-relaxed-constexpr --diag-suppress=20012,186,221 -Xcompiler=/DNDEBUG>

  # CUDA device code for non-Windows (same device flags as the MSVC branch)
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Debug>>:-O0 -g>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Release>>:-O3 --use_fast_math --expt-relaxed-constexpr --diag-suppress=20012,186,221>

  # CUDA on Windows: Pass /utf-8 to MSVC when invoked by nvcc
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:
    -Xcompiler=/utf-8
    -Xcompiler=/D_CRT_SECURE_NO_WARNINGS
    --diag-suppress=27  # Suppress "character value out of range" warnings from fmt
  >

  # C++ MSVC
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:/Od>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:/O2 /DNDEBUG>

  # C++ no-MSVC (GCC/Clang/AppleClang/IntelLLVM)
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Debug>>:-O0 -g>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Release>>:-O3 -DNDEBUG>
)

# Windows: Disable fmt Unicode check for CUDA files (nvcc doesn't properly propagate /utf-8)
if(MSVC)
    target_compile_definitions(fastlfs_backend PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>
    )
endif()
