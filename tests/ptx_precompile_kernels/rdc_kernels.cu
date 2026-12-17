/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Caller half of the relocatable fixture (see rdc_callee.cu).

#include <cuda_runtime.h>

extern __device__ float lfs_ptx_test_rdc_scale(float x);

namespace {

    __global__ void rdc_kernel(float* const out, const float* const in, const int n) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
            out[i] = lfs_ptx_test_rdc_scale(in[i]);
    }

} // namespace

extern "C" void* lfs_ptx_test_rdc_kernels() {
    return reinterpret_cast<void*>(rdc_kernel);
}
