/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "pruning_kernels.hpp"
#include <cuda_runtime.h>

#include "kernel_stream.hpp"

namespace lfs::training::pruning {

    __global__ void compute_dead_mask_kernel(
        const float* __restrict__ opacities, // [N]
        const float* __restrict__ rotations, // [N, 4]
        uint8_t* __restrict__ dead_mask,     // [N]
        size_t N,
        float min_opacity) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;

        bool is_dead = opacities[idx] <= min_opacity;
        if (!is_dead) {
            const float4 q = reinterpret_cast<const float4*>(rotations)[idx];
            const float mag_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            is_dead = mag_sq < 1e-8f;
        }

        dead_mask[idx] = is_dead ? 1 : 0;
    }

    void launch_compute_dead_mask(
        const float* opacities,
        const float* rotations,
        uint8_t* dead_mask,
        size_t N,
        float min_opacity,
        void* stream) {

        if (N == 0) {
            return;
        }

        dim3 threads(256);
        dim3 grid((N + threads.x - 1) / threads.x);

        cudaStream_t cuda_stream = resolve_stream(stream);
        compute_dead_mask_kernel<<<grid, threads, 0, cuda_stream>>>(
            opacities,
            rotations,
            dead_mask,
            N,
            min_opacity);
        LFS_CUDA_LAUNCH_CHECK(cuda_stream, "training.pruning.dead_mask");
    }

    __global__ void compute_near_zero_rotation_mask_kernel(
        const float* __restrict__ rotations, // [N, 4]
        uint8_t* __restrict__ mask,          // [N]
        size_t N) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;

        const float4 q = reinterpret_cast<const float4*>(rotations)[idx];
        const float mag_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        mask[idx] = (!(mag_sq >= 1e-8f) || !isfinite(mag_sq)) ? 1 : 0;
    }

    void launch_compute_near_zero_rotation_mask(
        const float* rotations,
        uint8_t* mask,
        size_t N,
        void* stream) {

        if (N == 0) {
            return;
        }

        dim3 threads(256);
        dim3 grid((N + threads.x - 1) / threads.x);

        cudaStream_t cuda_stream = resolve_stream(stream);
        compute_near_zero_rotation_mask_kernel<<<grid, threads, 0, cuda_stream>>>(
            rotations,
            mask,
            N);
        LFS_CUDA_LAUNCH_CHECK(cuda_stream, "training.pruning.near_zero_rotation_mask");
    }

    __global__ void compute_mrnf_hard_invalid_mask_kernel(
        const float* __restrict__ means,
        const float* __restrict__ log_scales,
        const float* __restrict__ rotations,
        const float* __restrict__ raw_opacities,
        uint8_t* __restrict__ mask,
        size_t N,
        float min_raw_opacity,
        float min_log_scale) {
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= N)
            return;

        const float raw_op = raw_opacities[idx];
        bool invalid = !isfinite(raw_op) || raw_op < min_raw_opacity;
        if (!invalid) {
            const float* m = &means[idx * 3];
            invalid = !isfinite(m[0]) || !isfinite(m[1]) || !isfinite(m[2]);
        }
        if (!invalid) {
            const float* s = &log_scales[idx * 3];
            invalid = !isfinite(s[0]) || !isfinite(s[1]) || !isfinite(s[2]) ||
                      fmaxf(fmaxf(s[0], s[1]), s[2]) < min_log_scale;
        }
        if (!invalid) {
            const float4 q = reinterpret_cast<const float4*>(rotations)[idx];
            const float mag_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            invalid = !(mag_sq >= 1e-8f) || !isfinite(mag_sq);
        }
        mask[idx] = invalid ? 1 : 0;
    }

    void launch_compute_mrnf_hard_invalid_mask(
        const float* means,
        const float* log_scales,
        const float* rotations,
        const float* raw_opacities,
        uint8_t* mask,
        size_t N,
        float min_raw_opacity,
        float min_log_scale,
        void* stream) {
        if (N == 0)
            return;
        dim3 threads(256);
        dim3 grid((N + threads.x - 1) / threads.x);
        cudaStream_t cuda_stream = resolve_stream(stream);
        compute_mrnf_hard_invalid_mask_kernel<<<grid, threads, 0, cuda_stream>>>(
            means, log_scales, rotations, raw_opacities, mask, N, min_raw_opacity, min_log_scale);
        LFS_CUDA_LAUNCH_CHECK(cuda_stream, "training.pruning.mrnf_hard_invalid_mask");
    }

} // namespace lfs::training::pruning
