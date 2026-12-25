# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later

set(LFS_NN_CUDA_SOURCES
    gemm.cu
    gemm_fp16_aligned_128x128.cu
    gemm_fp16_aligned_128x64.cu
    gemm_fp16_wmma.cu
    attention.cu
    conv.cu
    conv3x3_mma.cu
    lpips_kernels.cu
    dense_match_kernels.cu
    llmdet_kernels.cu
    elementwise.cu
)

add_library(lfs_nn_kernels STATIC ${LFS_NN_CUDA_SOURCES})

set_target_properties(lfs_nn_kernels PROPERTIES
    CUDA_ARCHITECTURES "${LichtFeld-Studio_CUDA_ARCH}"
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
)

target_include_directories(lfs_nn_kernels
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_BINARY_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(lfs_nn_kernels
    PUBLIC
        CUDA::cudart
        lfs_diagnostics
)

target_compile_options(lfs_nn_kernels PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:-O0 -g --extended-lambda --expt-relaxed-constexpr -Xcompiler=/utf-8>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:-O3 -use_fast_math --extended-lambda --expt-relaxed-constexpr -Xcompiler=/DNDEBUG -Xcompiler=/utf-8>
)

target_compile_definitions(lfs_nn_kernels PRIVATE LFS_CORE_EXPORTS)
