/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/cuda/splat_transform.hpp"
#include "core/cuda_error.hpp"

namespace lfs::core::cuda {
    namespace {
#include "core/device/affine_splat.cuh"

        __global__ void contract_skybox(splat_transform::SkyboxContraction params,
                                        float* means, float* scales, float* rotations,
                                        const unsigned char* deleted, unsigned char* moved,
                                        std::size_t count) {
            const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < count)
                moved[i] = !(deleted && deleted[i]) &&
                           splat_transform::contract_splat(params, means + 3 * i, scales + 3 * i, rotations + 4 * i);
        }
    } // namespace
    void transform_splat_geometry(const splat_transform::LinearTransform& matrix,
                                  const float* scales, const float* rotations,
                                  float* out_scales, float* out_rotations,
                                  std::size_t count, cudaStream_t stream, const float* matrices) {
        if (!count)
            return;
        transform_geometry<<<(count + 255) / 256, 256, 0, stream>>>(
            matrix, scales, rotations, out_scales, out_rotations, count, matrices);
        LFS_CUDA_CHECK(cudaGetLastError());
    }

    void contract_splats_into_skybox(const splat_transform::SkyboxContraction& params,
                                     float* means, float* scales, float* rotations,
                                     const unsigned char* deleted, unsigned char* moved,
                                     std::size_t count, cudaStream_t stream) {
        if (!count)
            return;
        contract_skybox<<<(count + 255) / 256, 256, 0, stream>>>(
            params, means, scales, rotations, deleted, moved, count);
        LFS_CUDA_CHECK(cudaGetLastError());
    }
} // namespace lfs::core::cuda
