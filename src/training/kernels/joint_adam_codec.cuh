/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

/**
 * Device-side joint (u, log_s) Adam codec.
 * Mirrors host math in joint_adam_codec.hpp.
 */

#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::joint_adam {

    constexpr int kBlockSizeDevice = 256;
    constexpr float kEpsDevice = 1e-15f;

    template <int BITS>
    struct DeviceCodec {
        static_assert(BITS == 8 || BITS == 16, "joint Adam codec supports 8 or 16 bits");
        static constexpr int kBits = BITS;
        static constexpr float kQMax = static_cast<float>((1 << BITS) - 1);
        static constexpr float kInvQMax = 1.0f / kQMax;
        static constexpr int kBytesPerCell = (BITS == 16) ? 4 : 2;

        // Guarded fast transcode: __logf/__expf for the bulk of the range;
        // 5-term Horner polynomials near zero (< 1e-6 error, 0<->0 bit-exact)
        // to avoid log1pf/expm1f register pressure inside fused backward kernels.
        __device__ static __forceinline__ float forward_sqrt_g2(const float sqrt_g2) {
            const float x = fmaxf(sqrt_g2, 0.0f) * (1.0f / kEpsDevice);
            if (x > 0.125f)
                return __logf(1.0f + x);
            return x * (1.0f - x * (0.5f - x * (0.333333343f - x * (0.25f - 0.2f * x))));
        }
        __device__ static __forceinline__ float inverse_sqrt_g2(const float log_s) {
            float e1;
            if (log_s > 0.118f) {
                e1 = __expf(log_s) - 1.0f;
            } else {
                e1 = log_s * (1.0f + log_s * (0.5f + log_s * (0.166666672f + log_s * (0.041666668f + 0.008333334f * log_s))));
            }
            return kEpsDevice * e1;
        }

        __device__ static __forceinline__ float2 g1g2_to_us(const float g1, const float g2) {
            const float sqrt_g2 = sqrtf(fmaxf(g2, 0.0f));
            return make_float2(g1 / (sqrt_g2 + kEpsDevice), forward_sqrt_g2(sqrt_g2));
        }

        __device__ static inline float2 decode_us(const uint8_t* __restrict__ packed,
                                                  const int64_t idx,
                                                  const float4 mm) {
            float u_q, s_q;
            if constexpr (BITS == 16) {
                const uint32_t word = reinterpret_cast<const uint32_t*>(packed)[idx];
                u_q = static_cast<float>(word & 0xffffu);
                s_q = static_cast<float>(word >> 16u);
            } else {
                const uint16_t word = reinterpret_cast<const uint16_t*>(packed)[idx];
                u_q = static_cast<float>(word & 0xffu);
                s_q = static_cast<float>(word >> 8u);
            }
            return make_float2(mm.x + (mm.y - mm.x) * (u_q * kInvQMax),
                               mm.z + (mm.w - mm.z) * (s_q * kInvQMax));
        }

        __device__ static inline float2 decode_g1g2(const uint8_t* __restrict__ packed,
                                                    const int64_t idx,
                                                    const float4 mm) {
            const float2 prim = decode_us(packed, idx, mm);
            const float sqrt_g2 = inverse_sqrt_g2(prim.y);
            const float g2 = sqrt_g2 * sqrt_g2;
            // Match the host decoder: zero variance must not turn quantized
            // u=0 residue into momentum that Adam amplifies by 1/eps.
            const float g1 = (g2 == 0.0f) ? 0.0f : prim.x * (sqrt_g2 + kEpsDevice);
            return make_float2(g1, g2);
        }

        // Block-uniform ranges: caller hoists inv_u_range / inv_s_range once
        // per encode pass (2 fdiv → FMA per cell).
        __device__ static inline void encode_us(uint8_t* __restrict__ packed,
                                                const int64_t idx,
                                                const float u_val,
                                                const float log_s_val,
                                                const float umin,
                                                const float smin,
                                                const float inv_u_range,
                                                const float inv_s_range) {
            const float u_qf = fminf(fmaxf(roundf(kQMax * (u_val - umin) * inv_u_range), 0.0f), kQMax);
            const float s_qf = fminf(fmaxf(roundf(kQMax * (log_s_val - smin) * inv_s_range), 0.0f), kQMax);
            if constexpr (BITS == 16) {
                const uint32_t u_q = static_cast<uint32_t>(static_cast<uint16_t>(u_qf));
                const uint32_t s_q = static_cast<uint32_t>(static_cast<uint16_t>(s_qf));
                reinterpret_cast<uint32_t*>(packed)[idx] = u_q | (s_q << 16u);
            } else {
                const uint16_t u_q = static_cast<uint16_t>(static_cast<uint8_t>(u_qf));
                const uint16_t s_q = static_cast<uint16_t>(static_cast<uint8_t>(s_qf));
                reinterpret_cast<uint16_t*>(packed)[idx] = static_cast<uint16_t>(u_q | (s_q << 8u));
            }
        }

        __device__ static inline void encode_us(uint8_t* __restrict__ packed,
                                                const int64_t idx,
                                                const float u_val,
                                                const float log_s_val,
                                                const float4 mm) {
            const float inv_u = 1.0f / fmaxf(mm.y - mm.x, kEpsDevice);
            const float inv_s = 1.0f / fmaxf(mm.w - mm.z, kEpsDevice);
            encode_us(packed, idx, u_val, log_s_val, mm.x, mm.z, inv_u, inv_s);
        }
    };

    /// Expand-only bounds of one 256-splat block of joint moments.
    ///
    /// The upper u bound is a hair smaller than the lower one, so that the centre code decodes to exactly 0.0f and
    /// decayed momentum reaches true zero.
    template <int BITS>
    struct BlockBounds {
        static constexpr float kCentre = static_cast<float>(1 << (BITS - 1));
        static constexpr float kHiRatio = (kCentre - 1.0f) / kCentre;
        static constexpr float kHiInvRatio = kCentre / (kCentre - 1.0f);
        static constexpr float kMinU = 8.0f;
        static constexpr float kMinS = (BITS == 16) ? 44.0f : 36.0f;

        __device__ static __forceinline__ float4 make(const float u, const float s) {
            return make_float4(-u, u * kHiRatio, 0.0f, s);
        }
        __device__ static __forceinline__ float4 initial() { return make(kMinU, kMinS); }

        __device__ static __forceinline__ bool unset(const float4 mm) {
            return mm.x == 0.0f && mm.y == 0.0f && mm.z == 0.0f && mm.w == 0.0f;
        }
        /// Bounds that cannot represent zero momentum, or have no width.
        __device__ static __forceinline__ bool degenerate(const float4 mm) {
            return mm.x > 0.0f || mm.y < 0.0f || mm.z > 0.0f ||
                   mm.y <= mm.x + 1e-6f || mm.w <= mm.z + 1e-6f;
        }
        __device__ static __forceinline__ float half_width_u(const float4 mm) {
            return fmaxf(fabsf(mm.x), fabsf(mm.y) * kHiInvRatio);
        }
        __device__ static __forceinline__ float4 widened(const float4 mm) {
            return make(fmaxf(half_width_u(mm), kMinU), fmaxf(mm.w, kMinS));
        }
        /// Widened with headroom to hold |u| = need_u and log_s = need_s.
        __device__ static __forceinline__ float4 widened(const float4 mm, const float need_u, const float need_s) {
            return make(fmaxf(half_width_u(mm), fmaxf(need_u * kHiInvRatio * 1.25f, kMinU)),
                        fmaxf(mm.w, fmaxf(need_s + 2.0f, kMinS)));
        }
    };

    /// Re-encodes cells of a block after its bounds changed.
    template <int BITS>
    struct Requantizer {
        float4 from;
        float4 to;
        float inv_u;
        float inv_s;

        __device__ __forceinline__ Requantizer(const float4 from_mm, const float4 to_mm)
            : from(from_mm),
              to(to_mm),
              inv_u(1.0f / fmaxf(to_mm.y - to_mm.x, kEpsDevice)),
              inv_s(1.0f / fmaxf(to_mm.w - to_mm.z, kEpsDevice)) {}

        __device__ __forceinline__ void operator()(uint8_t* __restrict__ packed, const int64_t cell) const {
            const float2 us = DeviceCodec<BITS>::decode_us(packed, cell, from);
            DeviceCodec<BITS>::encode_us(packed, cell, us.x, us.y, to.x, to.z, inv_u, inv_s);
        }
        __device__ __forceinline__ void encode_zero(uint8_t* __restrict__ packed, const int64_t cell) const {
            DeviceCodec<BITS>::encode_us(packed, cell, 0.0f, 0.0f, to.x, to.z, inv_u, inv_s);
        }
    };

} // namespace lfs::training::joint_adam
