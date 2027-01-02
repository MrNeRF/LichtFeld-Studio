/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "kernels/depth_seed_init.hpp"

#include <cmath>
#include <cuda_runtime.h>
#include <float.h>

namespace lfs::training::depth_seed_kernels {

    namespace {

        constexpr int kThreads = 256;
        constexpr float kShC0 = 0.28209479177387814f;

        __global__ void sfm_sample_spacing_kernel(
            const float* __restrict__ means,
            const uint32_t n_points,
            const uint32_t n_samples,
            float* __restrict__ out_spacings) {
            const uint32_t s_idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (s_idx >= n_samples)
                return;

            const uint64_t pt_idx64 =
                (static_cast<uint64_t>(s_idx) * static_cast<uint64_t>(n_points)) / static_cast<uint64_t>(n_samples);
            const uint32_t q_idx = static_cast<uint32_t>(pt_idx64 < n_points ? pt_idx64 : (n_points - 1u));

            const float qx = means[q_idx * 3u + 0u];
            const float qy = means[q_idx * 3u + 1u];
            const float qz = means[q_idx * 3u + 2u];
            if (!isfinite(qx) || !isfinite(qy) || !isfinite(qz)) {
                out_spacings[s_idx] = 0.0f;
                return;
            }

            float best1 = FLT_MAX;
            float best2 = FLT_MAX;
            for (uint32_t i = 0; i < n_points; ++i) {
                if (i == q_idx)
                    continue;
                const float dx = means[i * 3u + 0u] - qx;
                const float dy = means[i * 3u + 1u] - qy;
                const float dz = means[i * 3u + 2u] - qz;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (!(d2 > 0.0f) || !isfinite(d2))
                    continue;
                if (d2 < best1) {
                    best2 = best1;
                    best1 = d2;
                } else if (d2 < best2) {
                    best2 = d2;
                }
            }
            if (best1 < FLT_MAX && best2 < FLT_MAX) {
                out_spacings[s_idx] = 0.5f * (sqrtf(best1) + sqrtf(best2));
            } else if (best1 < FLT_MAX) {
                out_spacings[s_idx] = sqrtf(best1);
            } else {
                out_spacings[s_idx] = 0.0f;
            }
        }

        __global__ void materialize_seeds_kernel(
            const DepthSeedCandidate* __restrict__ seeds,
            const uint32_t n_seeds,
            const float log_sigma_t,
            const float log_sigma_n,
            const float raw_opacity,
            float* __restrict__ means,
            float* __restrict__ sh0,
            float* __restrict__ scaling_raw,
            float* __restrict__ rotation_raw,
            float* __restrict__ opacity_raw) {
            const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= n_seeds)
                return;

            const DepthSeedCandidate s = seeds[idx];
            means[idx * 3u + 0u] = s.x;
            means[idx * 3u + 1u] = s.y;
            means[idx * 3u + 2u] = s.z;

            sh0[idx * 3u + 0u] = (s.r - 0.5f) / kShC0;
            sh0[idx * 3u + 1u] = (s.g - 0.5f) / kShC0;
            sh0[idx * 3u + 2u] = (s.b - 0.5f) / kShC0;

            scaling_raw[idx * 3u + 0u] = log_sigma_t;
            scaling_raw[idx * 3u + 1u] = log_sigma_t;
            scaling_raw[idx * 3u + 2u] = log_sigma_n;

            float nx = s.nx, ny = s.ny, nz = s.nz;
            const float nlen = sqrtf(nx * nx + ny * ny + nz * nz);
            if (isfinite(nlen) && nlen > 1.0e-8f) {
                nx /= nlen;
                ny /= nlen;
                nz /= nlen;
            } else {
                nx = 0.0f;
                ny = 0.0f;
                nz = 1.0f;
            }

            float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
            if (nz < -0.999999f) {
                qw = 0.0f;
                qx = 1.0f;
                qy = 0.0f;
                qz = 0.0f;
            } else {
                qw = 1.0f + nz;
                qx = -ny;
                qy = nx;
                qz = 0.0f;
                const float qinv = rsqrtf(fmaxf(qw * qw + qx * qx + qy * qy + qz * qz, 1.0e-20f));
                qw *= qinv;
                qx *= qinv;
                qy *= qinv;
                qz *= qinv;
            }
            rotation_raw[idx * 4u + 0u] = qw;
            rotation_raw[idx * 4u + 1u] = qx;
            rotation_raw[idx * 4u + 2u] = qy;
            rotation_raw[idx * 4u + 3u] = qz;

            opacity_raw[idx] = raw_opacity;
        }

    } // namespace

    bool launch_sfm_sample_spacing(
        const float* const d_means,
        const uint32_t n_points,
        const uint32_t n_samples,
        float* const d_out_spacings,
        const cudaStream_t stream) {
        if (!d_means || !d_out_spacings || n_points < 2u || n_samples == 0u)
            return false;
        const unsigned blocks = (n_samples + kThreads - 1u) / kThreads;
        sfm_sample_spacing_kernel<<<blocks, kThreads, 0, stream>>>(
            d_means, n_points, n_samples, d_out_spacings);
        return cudaGetLastError() == cudaSuccess;
    }

    bool launch_materialize_seeds(
        const DepthSeedCandidate* const d_seeds,
        const uint32_t n_seeds,
        const float log_sigma_t,
        const float log_sigma_n,
        const float raw_opacity,
        float* const d_means,
        float* const d_sh0,
        float* const d_scaling_raw,
        float* const d_rotation_raw,
        float* const d_opacity_raw,
        const cudaStream_t stream) {
        if (!d_seeds || n_seeds == 0u || !d_means || !d_sh0 || !d_scaling_raw || !d_rotation_raw || !d_opacity_raw)
            return false;
        const unsigned blocks = (n_seeds + kThreads - 1u) / kThreads;
        materialize_seeds_kernel<<<blocks, kThreads, 0, stream>>>(
            d_seeds, n_seeds, log_sigma_t, log_sigma_n, raw_opacity,
            d_means, d_sh0, d_scaling_raw, d_rotation_raw, d_opacity_raw);
        return cudaGetLastError() == cudaSuccess;
    }

} // namespace lfs::training::depth_seed_kernels
