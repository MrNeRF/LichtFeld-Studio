/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// PTX-only modules for lichtfeld_ptx_precompile_tests. Each translation unit
// becomes one fatbin container in the test executable; the heavy one
// (heavy_kernels.cu) keeps the driver's JIT busy long enough to cancel a worker
// in the middle of a compile.

#include <cuda_runtime.h>

namespace {

    __global__ void light_kernel(float* const out, const float* const in, const int n) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
            out[i] = in[i] * 2.0f + 1.0f;
    }

    template <int Seed>
    __global__ void heavy_kernel(float* const out, const float* const in, const int n) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
            return;
        float a = in[i];
        float b = a * 0.5f + Seed;
        float c = a + 1.0f;
#pragma unroll
        for (int k = 0; k < 1536; ++k) {
            a = __sinf(a * 1.0001f + b) * c + static_cast<float>(Seed + k);
            b = __cosf(b + a * 0.999f) - c * 0.5f;
            c = fmaf(a, b, c) * 0.9999f;
        }
        out[i] = a + b + c;
    }

} // namespace

#if defined(LFS_PTX_TEST_HEAVY)
extern "C" void* lfs_ptx_test_heavy_kernels() {
    static void* kernels[] = {
        reinterpret_cast<void*>(heavy_kernel<1>), reinterpret_cast<void*>(heavy_kernel<2>),
        reinterpret_cast<void*>(heavy_kernel<3>), reinterpret_cast<void*>(heavy_kernel<4>),
        reinterpret_cast<void*>(heavy_kernel<5>), reinterpret_cast<void*>(heavy_kernel<6>)};
    return static_cast<void*>(kernels);
}
#else
extern "C" void* lfs_ptx_test_light_kernels() {
    return reinterpret_cast<void*>(light_kernel);
}
#endif
