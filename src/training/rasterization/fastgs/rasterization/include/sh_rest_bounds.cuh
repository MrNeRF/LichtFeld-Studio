/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// Bounds of the swizzled SH-rest state: 8-bit joint Adam moments and q16 values.
// Shared by the fused FastGS backward pass and the standalone 3DGUT optimizer step.

#include "core/sh_value_codec.cuh"
#include "kernel_utils.cuh"
#include "training/kernels/joint_adam_codec.cuh"

namespace fast_lfs::rasterization::kernels {

    using ShMomentBounds = lfs::training::joint_adam::BlockBounds<8>;

    // Same zero-centred scheme as BlockBounds<16>, for the q16 values themselves.
    struct ShValueBounds {
        using Q16 = lfs::training::joint_adam::BlockBounds<16>;
        static constexpr float kMinHalf = 0.25f;

        __device__ static __forceinline__ bool degenerate(const float2 vmm) {
            return vmm.y <= vmm.x + 1e-6f;
        }
        __device__ static __forceinline__ float2 make(const float half) {
            return make_float2(-half, half * Q16::kHiRatio);
        }
        __device__ static __forceinline__ float half_width(const float2 vmm) {
            return fmaxf(fabsf(vmm.x), fabsf(vmm.y) * Q16::kHiInvRatio);
        }
        __device__ static __forceinline__ float2 widened(const float2 vmm) {
            return make(fmaxf(half_width(vmm), kMinHalf));
        }
        __device__ static __forceinline__ float2 widened(const float2 vmm, const float need_v) {
            return make(fmaxf(half_width(vmm), fmaxf(need_v * Q16::kHiInvRatio * 1.25f, kMinHalf)));
        }
    };

    // Re-encodes the 8-bit moments of one primitive after its block bounds changed.
    __device__ __forceinline__ void requantize_sh_moment_row(
        uint8_t* __restrict__ packed,
        const uint prim,
        const uint sh_layout_slots,
        const float4 old_mm,
        const float4 new_mm) {
        using C8 = lfs::training::joint_adam::DeviceCodec<8>;
        const float inv_u = 1.0f / fmaxf(new_mm.y - new_mm.x, lfs::training::joint_adam::kEpsDevice);
        const float inv_s = 1.0f / fmaxf(new_mm.w - new_mm.z, lfs::training::joint_adam::kEpsDevice);
        const float u_span = old_mm.y - old_mm.x;
        const float s_span = old_mm.w - old_mm.z;
        uint2* const row = reinterpret_cast<uint2*>(packed) + shAtF4(prim, 0u, sh_layout_slots);
        for (uint k = 0; k < sh_layout_slots; ++k) {
            const uint2 words = row[k * config::sh_reorder_size];
            uint2 out_words = make_uint2(0u, 0u);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t word = (c < 2) ? words.x : words.y;
                const uint32_t shift = (c & 1) ? 16u : 0u;
                const uint32_t pair = (word >> shift) & 0xffffu;
                const float u_val = old_mm.x + u_span * (static_cast<float>(pair & 0xffu) * C8::kInvQMax);
                const float s_val = old_mm.z + s_span * (static_cast<float>(pair >> 8u) * C8::kInvQMax);
                const uint32_t u_q = static_cast<uint32_t>(
                    fminf(fmaxf(roundf(C8::kQMax * (u_val - new_mm.x) * inv_u), 0.0f), C8::kQMax));
                const uint32_t s_q = static_cast<uint32_t>(
                    fminf(fmaxf(roundf(C8::kQMax * (s_val - new_mm.z) * inv_s), 0.0f), C8::kQMax));
                const uint32_t out_pair = u_q | (s_q << 8u);
                if (c < 2)
                    out_words.x |= (out_pair << shift);
                else
                    out_words.y |= (out_pair << shift);
            }
            row[k * config::sh_reorder_size] = out_words;
        }
    }

    // Re-encodes the q16 values of one primitive after its block bounds changed.
    __device__ __forceinline__ void requantize_sh_value_row(
        uint16_t* __restrict__ values,
        const uint prim,
        const uint n_cells,
        const float2 old_vmm,
        const float2 new_vmm) {
        using lfs::core::sh_value::kQMaxDevice;
        const float inv_range = 1.0f / fmaxf(new_vmm.y - new_vmm.x, lfs::core::sh_value::kEpsDevice);
        for (uint c = 0; c < n_cells; ++c) {
            const size_t idx = lfs::core::sh_value::shAtU16(prim, c, n_cells);
            const float v = lfs::core::sh_value::DeviceCodec16::decode(values[idx], old_vmm.x, old_vmm.y);
            const float qf = fminf(fmaxf(roundf(kQMaxDevice * (v - new_vmm.x) * inv_range), 0.0f), kQMaxDevice);
            values[idx] = static_cast<uint16_t>(qf);
        }
    }

} // namespace fast_lfs::rasterization::kernels
