/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <memory>

namespace lfs::training::kernels {
    constexpr uint32_t kInvalidOctRay = 0x80008000u;

    __host__ __device__ inline bool decode_oct_ray(uint32_t word, float3& ray) {
        if (word == kInvalidOctRay)
            return false;
        float x = static_cast<int16_t>(word) * (1.f / 32767.f);
        float y = static_cast<int16_t>(word >> 16) * (1.f / 32767.f);
        const float z = 1.f - fabsf(x) - fabsf(y);
        const float fold = fmaxf(-z, 0.f);
        x += x < 0 ? fold : -fold;
        y += y < 0 ? fold : -fold;
        const float norm2 = x * x + y * y + z * z;
#ifdef __CUDA_ARCH__
        const float inv = rsqrtf(norm2);
#else
        const float inv = 1.f / sqrtf(norm2);
#endif
        ray = make_float3(x * inv, y * inv, z * inv);
        return true;
    }

    // Choose the closest of the four surrounding lattice points by chord distance.
    // Dot products round to one well before the resolution of a 16-bit coordinate.
    __host__ __device__ inline uint32_t encode_oct_ray(float3 ray) {
        const float length = fabsf(ray.x) + fabsf(ray.y) + fabsf(ray.z);
        if (!(length > 0.f && length <= 2.f))
            return kInvalidOctRay;
        float u = ray.x / length, v = ray.y / length;
        if (ray.z < 0.f) {
            const float old_u = u;
            u = copysignf(1.f - fabsf(v), u);
            v = copysignf(1.f - fabsf(old_u), v);
        }
        const int x = static_cast<int>(floorf(fmaxf(-1.f, fminf(1.f, u)) * 32767.f));
        const int y = static_cast<int>(floorf(fmaxf(-1.f, fminf(1.f, v)) * 32767.f));
        float best = 5.f;
        uint32_t result = kInvalidOctRay;
        for (int i = 0; i < 4; ++i) {
            const int a = x + (i & 1), b = y + (i >> 1);
            if (a > 32767 || b > 32767)
                continue;
            const uint32_t word = static_cast<uint16_t>(a) | (static_cast<uint32_t>(b) << 16);
            float3 d{};
            decode_oct_ray(word, d);
            const float dx = d.x - ray.x, dy = d.y - ray.y, dz = d.z - ray.z;
            const float error = dx * dx + dy * dy + dz * dz;
            if (error < best) {
                best = error;
                result = word;
            }
        }
        return result;
    }

    struct BackgroundShCamera;
    struct CameraRays {
        std::shared_ptr<const uint32_t> storage;
    };

    struct CameraSupport {
        std::shared_ptr<uint8_t> pixel_validity;
        const uint32_t* active_tiles = nullptr;
        size_t ray_bytes = 0;
    };

    // Keep this lease through submission. The view points at the requested crop in full-frame storage.
    [[nodiscard]] CameraRays cache_camera_rays(BackgroundShCamera& view, cudaStream_t stream,
                                               int x = 0, int y = 0, int full_width = 0, int full_height = 0);
    [[nodiscard]] CameraSupport cache_camera_support(const BackgroundShCamera& view, cudaStream_t stream);
    void clear_camera_ray_cache();
} // namespace lfs::training::kernels
