# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# compute_75 PTX-only modules for lichtfeld_ptx_precompile_tests. Native builds
# append their own -gencode targets to CMAKE_CUDA_FLAGS (read per directory);
# here they are removed so the driver must JIT these modules on every GPU.
string(REGEX REPLACE "-gencode[ =]+[^ ]+" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")

add_library(lfs_ptx_precompile_test_kernels OBJECT light_kernels.cu heavy_kernels.cu)
set_target_properties(lfs_ptx_precompile_test_kernels PROPERTIES
    CUDA_ARCHITECTURES "75-virtual"
    CUDA_SEPARABLE_COMPILATION OFF)

# Relocatable device code, device-linked into the library like the vendored
# PopSift: the executable gets a relocatable section for the worker to prelink.
add_library(lfs_ptx_precompile_test_rdc STATIC rdc_kernels.cu rdc_callee.cu)
set_target_properties(lfs_ptx_precompile_test_rdc PROPERTIES
    CUDA_ARCHITECTURES "75-virtual"
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)
