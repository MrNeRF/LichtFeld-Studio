/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "background_equirect.hpp"

#include "background_equirect_math.hpp"
#include "core/cuda_error.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace lfs::training::kernels {
    namespace {

        namespace eqr = lfs::training::background_equirect;

        constexpr int kThreads = 256;
        constexpr int kMaxBlocks = 65535;

        __global__ void __launch_bounds__(kThreads) equirect_background_kernel(
            const float* __restrict__ panorama,
            const int pano_width,
            const int pano_height,
            const BackgroundShCamera camera,
            const float cos_yaw,
            const float sin_yaw,
            float* __restrict__ out) {
            __shared__ float shared_w2c[12];
            for (int i = threadIdx.x; i < 12; i += blockDim.x)
                shared_w2c[i] = camera.world_to_camera[i];
            __syncthreads();

            const size_t n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                const int x = static_cast<int>(idx % static_cast<size_t>(camera.width));
                const int y = static_cast<int>(idx / static_cast<size_t>(camera.width));
                // Like the sky, a pixel the lens does not see takes the ideal ray.
                float ray[3];
                calibrated_camera_ray(camera, x, y, ray);
                float dir[3];
                eqr::data_direction(shared_w2c, ray, dir);
                const auto uv = eqr::uv_for_data_direction(dir[0], dir[1], dir[2], cos_yaw, sin_yaw);
                const auto rgb = eqr::sample_chw(panorama, pano_width, pano_height, uv.u, uv.v);
                out[idx] = rgb.x;
                out[n + idx] = rgb.y;
                out[2 * n + idx] = rgb.z;
            }
        }

    } // namespace

    void launch_equirect_background(const float* panorama, const int pano_width, const int pano_height,
                                    const BackgroundShCamera& camera, const float yaw_degrees, float* out,
                                    const cudaStream_t stream) {
        const size_t n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
        if (n == 0 || pano_width <= 0 || pano_height <= 0)
            return;
        const float yaw = yaw_degrees * (eqr::envmath::kPi / 180.0f);
        const int blocks = static_cast<int>(std::min<size_t>((n + kThreads - 1) / kThreads, kMaxBlocks));
        equirect_background_kernel<<<blocks, kThreads, 0, stream>>>(
            panorama, pano_width, pano_height, camera, std::cos(yaw), std::sin(yaw), out);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_equirect");
    }

} // namespace lfs::training::kernels
