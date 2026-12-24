/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include "Common.h"
#include "SphericalHarmonics.h"
#include "Utils.cuh"
#include "core/sh_value_codec.cuh"
#include <type_traits>

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    // SH basis constants (Sloan, JCGT 2013)
    constexpr float SH_C0 = 0.2820947917738781f;
    constexpr float SH_C1 = 0.48860251190292f;
    constexpr float SH_DC_OFFSET = 0.5f; // 3DGS stores colors as (color - 0.5) / C0
    constexpr uint32_t kShReorderSize = 32u;
    constexpr uint32_t kShMaxCoeffs = 16u;

    __host__ __device__ __forceinline__ uint32_t shSlotsForDegree(const uint32_t degree) {
        const uint32_t d = degree > 3u ? 3u : degree;
        const uint32_t rest_coeffs = d == 0u ? 0u : (d + 1u) * (d + 1u) - 1u;
        return (rest_coeffs * 3u + 3u) / 4u;
    }

    __host__ __device__ __forceinline__ uint32_t shBasisCountForDegree(const uint32_t degree) {
        const uint32_t d = degree > 3u ? 3u : degree;
        return (d + 1u) * (d + 1u);
    }

    __device__ __forceinline__ uint32_t shAt(
        const uint32_t primitive_idx,
        const uint32_t float4_slot,
        const uint32_t slots_per_primitive) {
        const uint32_t block = primitive_idx / kShReorderSize;
        const uint32_t lane = primitive_idx % kShReorderSize;
        return block * (slots_per_primitive * kShReorderSize) + float4_slot * kShReorderSize + lane;
    }

    __device__ __forceinline__ float float4_component(const float4 v, const uint32_t component) {
        switch (component) {
        case 0:
            return v.x;
        case 1:
            return v.y;
        case 2:
            return v.z;
        default:
            return v.w;
        }
    }

    template <bool Quantized>
    __device__ __forceinline__ float swizzled_rest_coeff_channel(
        const float4* __restrict__ sh_rest,
        const uint32_t primitive_idx,
        const uint32_t rest_coeff_idx,
        const uint32_t channel,
        const uint32_t slots_per_primitive,
        const uint32_t n_cells,
        const float2 bounds) {
        if (sh_rest == nullptr) {
            return 0.0f;
        }
        const uint32_t offset = rest_coeff_idx * 3u + channel;
        if constexpr (Quantized) {
            const auto* codes = reinterpret_cast<const uint16_t*>(sh_rest);
            return lfs::core::sh_value::DeviceCodec16::decode(
                codes[lfs::core::sh_value::shAtU16(primitive_idx, offset, n_cells)],
                bounds.x, bounds.y);
        }
        const uint32_t slot = offset / 4u;
        const uint32_t component = offset % 4u;
        return float4_component(sh_rest[shAt(primitive_idx, slot, slots_per_primitive)], component);
    }

    template <typename scalar_t>
    __device__ void sh_coeffs_to_color_fast_vjp(
        const uint32_t degree,
        const uint32_t c,
        const vec3& dir,
        const scalar_t* __restrict__ coeffs,
        const scalar_t* __restrict__ v_colors,
        scalar_t* __restrict__ v_coeffs,
        float* __restrict__ v_dir_x,
        float* __restrict__ v_dir_y,
        float* __restrict__ v_dir_z) {
        const float v_colors_local = v_colors[c];

        v_coeffs[c] = SH_C0 * v_colors_local;
        if (degree < 1) {
            return;
        }
        float inorm = rsqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
        float x = dir.x * inorm;
        float y = dir.y * inorm;
        float z = dir.z * inorm;
        float v_x = 0.f, v_y = 0.f, v_z = 0.f;

        v_coeffs[1 * 3 + c] = -SH_C1 * y * v_colors_local;
        v_coeffs[2 * 3 + c] = SH_C1 * z * v_colors_local;
        v_coeffs[3 * 3 + c] = -SH_C1 * x * v_colors_local;

        if (v_dir_x != nullptr) {
            v_x += -SH_C1 * coeffs[3 * 3 + c] * v_colors_local;
            v_y += -SH_C1 * coeffs[1 * 3 + c] * v_colors_local;
            v_z += SH_C1 * coeffs[2 * 3 + c] * v_colors_local;
        }
        if (degree < 2) {
            if (v_dir_x != nullptr) {
                vec3 dir_n = vec3(x, y, z);
                vec3 v_dir_n = vec3(v_x, v_y, v_z);
                vec3 v_d = (v_dir_n - glm::dot(v_dir_n, dir_n) * dir_n) * inorm;
                *v_dir_x = v_d.x;
                *v_dir_y = v_d.y;
                *v_dir_z = v_d.z;
            }
            return;
        }

        float z2 = z * z;
        float fTmp0B = -1.092548430592079f * z;
        float fC1 = x * x - y * y;
        float fS1 = 2.f * x * y;
        float pSH6 = (0.9461746957575601f * z2 - 0.3153915652525201f);
        float pSH7 = fTmp0B * x;
        float pSH5 = fTmp0B * y;
        float pSH8 = 0.5462742152960395f * fC1;
        float pSH4 = 0.5462742152960395f * fS1;
        v_coeffs[4 * 3 + c] = pSH4 * v_colors_local;
        v_coeffs[5 * 3 + c] = pSH5 * v_colors_local;
        v_coeffs[6 * 3 + c] = pSH6 * v_colors_local;
        v_coeffs[7 * 3 + c] = pSH7 * v_colors_local;
        v_coeffs[8 * 3 + c] = pSH8 * v_colors_local;

        float fTmp0B_z, fC1_x, fC1_y, fS1_x, fS1_y, pSH6_z, pSH7_x, pSH7_z, pSH5_y,
            pSH5_z, pSH8_x, pSH8_y, pSH4_x, pSH4_y;
        if (v_dir_x != nullptr) {
            fTmp0B_z = -1.092548430592079f;
            fC1_x = 2.f * x;
            fC1_y = -2.f * y;
            fS1_x = 2.f * y;
            fS1_y = 2.f * x;
            pSH6_z = 2.f * 0.9461746957575601f * z;
            pSH7_x = fTmp0B;
            pSH7_z = fTmp0B_z * x;
            pSH5_y = fTmp0B;
            pSH5_z = fTmp0B_z * y;
            pSH8_x = 0.5462742152960395f * fC1_x;
            pSH8_y = 0.5462742152960395f * fC1_y;
            pSH4_x = 0.5462742152960395f * fS1_x;
            pSH4_y = 0.5462742152960395f * fS1_y;

            v_x += v_colors_local *
                   (pSH4_x * coeffs[4 * 3 + c] + pSH8_x * coeffs[8 * 3 + c] +
                    pSH7_x * coeffs[7 * 3 + c]);
            v_y += v_colors_local *
                   (pSH4_y * coeffs[4 * 3 + c] + pSH8_y * coeffs[8 * 3 + c] +
                    pSH5_y * coeffs[5 * 3 + c]);
            v_z += v_colors_local *
                   (pSH6_z * coeffs[6 * 3 + c] + pSH7_z * coeffs[7 * 3 + c] +
                    pSH5_z * coeffs[5 * 3 + c]);
        }

        if (degree < 3) {
            if (v_dir_x != nullptr) {
                vec3 dir_n = vec3(x, y, z);
                vec3 v_dir_n = vec3(v_x, v_y, v_z);
                vec3 v_d = (v_dir_n - glm::dot(v_dir_n, dir_n) * dir_n) * inorm;
                *v_dir_x = v_d.x;
                *v_dir_y = v_d.y;
                *v_dir_z = v_d.z;
            }
            return;
        }

        float fTmp0C = -2.285228997322329f * z2 + 0.4570457994644658f;
        float fTmp1B = 1.445305721320277f * z;
        float fC2 = x * fC1 - y * fS1;
        float fS2 = x * fS1 + y * fC1;
        float pSH12 = z * (1.865881662950577f * z2 - 1.119528997770346f);
        float pSH13 = fTmp0C * x;
        float pSH11 = fTmp0C * y;
        float pSH14 = fTmp1B * fC1;
        float pSH10 = fTmp1B * fS1;
        float pSH15 = -0.5900435899266435f * fC2;
        float pSH9 = -0.5900435899266435f * fS2;
        v_coeffs[9 * 3 + c] = pSH9 * v_colors_local;
        v_coeffs[10 * 3 + c] = pSH10 * v_colors_local;
        v_coeffs[11 * 3 + c] = pSH11 * v_colors_local;
        v_coeffs[12 * 3 + c] = pSH12 * v_colors_local;
        v_coeffs[13 * 3 + c] = pSH13 * v_colors_local;
        v_coeffs[14 * 3 + c] = pSH14 * v_colors_local;
        v_coeffs[15 * 3 + c] = pSH15 * v_colors_local;

        float fTmp0C_z, fTmp1B_z, fC2_x, fC2_y, fS2_x, fS2_y, pSH12_z, pSH13_x,
            pSH13_z, pSH11_y, pSH11_z, pSH14_x, pSH14_y, pSH14_z, pSH10_x, pSH10_y,
            pSH10_z, pSH15_x, pSH15_y, pSH9_x, pSH9_y;
        if (v_dir_x != nullptr) {
            fTmp0C_z = -2.285228997322329f * 2.f * z;
            fTmp1B_z = 1.445305721320277f;
            fC2_x = fC1 + x * fC1_x - y * fS1_x;
            fC2_y = x * fC1_y - fS1 - y * fS1_y;
            fS2_x = fS1 + x * fS1_x + y * fC1_x;
            fS2_y = x * fS1_y + fC1 + y * fC1_y;
            pSH12_z = 3.f * 1.865881662950577f * z2 - 1.119528997770346f;
            pSH13_x = fTmp0C;
            pSH13_z = fTmp0C_z * x;
            pSH11_y = fTmp0C;
            pSH11_z = fTmp0C_z * y;
            pSH14_x = fTmp1B * fC1_x;
            pSH14_y = fTmp1B * fC1_y;
            pSH14_z = fTmp1B_z * fC1;
            pSH10_x = fTmp1B * fS1_x;
            pSH10_y = fTmp1B * fS1_y;
            pSH10_z = fTmp1B_z * fS1;
            pSH15_x = -0.5900435899266435f * fC2_x;
            pSH15_y = -0.5900435899266435f * fC2_y;
            pSH9_x = -0.5900435899266435f * fS2_x;
            pSH9_y = -0.5900435899266435f * fS2_y;

            v_x += v_colors_local *
                   (pSH9_x * coeffs[9 * 3 + c] + pSH15_x * coeffs[15 * 3 + c] +
                    pSH10_x * coeffs[10 * 3 + c] + pSH14_x * coeffs[14 * 3 + c] +
                    pSH13_x * coeffs[13 * 3 + c]);

            v_y += v_colors_local *
                   (pSH9_y * coeffs[9 * 3 + c] + pSH15_y * coeffs[15 * 3 + c] +
                    pSH10_y * coeffs[10 * 3 + c] + pSH14_y * coeffs[14 * 3 + c] +
                    pSH11_y * coeffs[11 * 3 + c]);

            v_z += v_colors_local *
                   (pSH12_z * coeffs[12 * 3 + c] + pSH13_z * coeffs[13 * 3 + c] +
                    pSH11_z * coeffs[11 * 3 + c] + pSH14_z * coeffs[14 * 3 + c] +
                    pSH10_z * coeffs[10 * 3 + c]);
        }

        if (degree < 4) {
            if (v_dir_x != nullptr) {
                vec3 dir_n = vec3(x, y, z);
                vec3 v_dir_n = vec3(v_x, v_y, v_z);
                vec3 v_d = (v_dir_n - glm::dot(v_dir_n, dir_n) * dir_n) * inorm;
                *v_dir_x = v_d.x;
                *v_dir_y = v_d.y;
                *v_dir_z = v_d.z;
            }
            return;
        }

        float fTmp0D = z * (-4.683325804901025f * z2 + 2.007139630671868f);
        float fTmp1C = 3.31161143515146f * z2 - 0.47308734787878f;
        float fTmp2B = -1.770130769779931f * z;
        float fC3 = x * fC2 - y * fS2;
        float fS3 = x * fS2 + y * fC2;
        float pSH20 = (1.984313483298443f * z * pSH12 + -1.006230589874905f * pSH6);
        float pSH21 = fTmp0D * x;
        float pSH19 = fTmp0D * y;
        float pSH22 = fTmp1C * fC1;
        float pSH18 = fTmp1C * fS1;
        float pSH23 = fTmp2B * fC2;
        float pSH17 = fTmp2B * fS2;
        float pSH24 = 0.6258357354491763f * fC3;
        float pSH16 = 0.6258357354491763f * fS3;
        v_coeffs[16 * 3 + c] = pSH16 * v_colors_local;
        v_coeffs[17 * 3 + c] = pSH17 * v_colors_local;
        v_coeffs[18 * 3 + c] = pSH18 * v_colors_local;
        v_coeffs[19 * 3 + c] = pSH19 * v_colors_local;
        v_coeffs[20 * 3 + c] = pSH20 * v_colors_local;
        v_coeffs[21 * 3 + c] = pSH21 * v_colors_local;
        v_coeffs[22 * 3 + c] = pSH22 * v_colors_local;
        v_coeffs[23 * 3 + c] = pSH23 * v_colors_local;
        v_coeffs[24 * 3 + c] = pSH24 * v_colors_local;

        float fTmp0D_z, fTmp1C_z, fTmp2B_z, fC3_x, fC3_y, fS3_x, fS3_y, pSH20_z,
            pSH21_x, pSH21_z, pSH19_y, pSH19_z, pSH22_x, pSH22_y, pSH22_z, pSH18_x,
            pSH18_y, pSH18_z, pSH23_x, pSH23_y, pSH23_z, pSH17_x, pSH17_y, pSH17_z,
            pSH24_x, pSH24_y, pSH16_x, pSH16_y;
        if (v_dir_x != nullptr) {
            fTmp0D_z = 3.f * -4.683325804901025f * z2 + 2.007139630671868f;
            fTmp1C_z = 2.f * 3.31161143515146f * z;
            fTmp2B_z = -1.770130769779931f;
            fC3_x = fC2 + x * fC2_x - y * fS2_x;
            fC3_y = x * fC2_y - fS2 - y * fS2_y;
            fS3_x = fS2 + y * fC2_x + x * fS2_x;
            fS3_y = x * fS2_y + fC2 + y * fC2_y;
            pSH20_z = 1.984313483298443f * (pSH12 + z * pSH12_z) +
                      -1.006230589874905f * pSH6_z;
            pSH21_x = fTmp0D;
            pSH21_z = fTmp0D_z * x;
            pSH19_y = fTmp0D;
            pSH19_z = fTmp0D_z * y;
            pSH22_x = fTmp1C * fC1_x;
            pSH22_y = fTmp1C * fC1_y;
            pSH22_z = fTmp1C_z * fC1;
            pSH18_x = fTmp1C * fS1_x;
            pSH18_y = fTmp1C * fS1_y;
            pSH18_z = fTmp1C_z * fS1;
            pSH23_x = fTmp2B * fC2_x;
            pSH23_y = fTmp2B * fC2_y;
            pSH23_z = fTmp2B_z * fC2;
            pSH17_x = fTmp2B * fS2_x;
            pSH17_y = fTmp2B * fS2_y;
            pSH17_z = fTmp2B_z * fS2;
            pSH24_x = 0.6258357354491763f * fC3_x;
            pSH24_y = 0.6258357354491763f * fC3_y;
            pSH16_x = 0.6258357354491763f * fS3_x;
            pSH16_y = 0.6258357354491763f * fS3_y;

            v_x += v_colors_local *
                   (pSH16_x * coeffs[16 * 3 + c] + pSH24_x * coeffs[24 * 3 + c] +
                    pSH17_x * coeffs[17 * 3 + c] + pSH23_x * coeffs[23 * 3 + c] +
                    pSH18_x * coeffs[18 * 3 + c] + pSH22_x * coeffs[22 * 3 + c] +
                    pSH21_x * coeffs[21 * 3 + c]);
            v_y += v_colors_local *
                   (pSH16_y * coeffs[16 * 3 + c] + pSH24_y * coeffs[24 * 3 + c] +
                    pSH17_y * coeffs[17 * 3 + c] + pSH23_y * coeffs[23 * 3 + c] +
                    pSH18_y * coeffs[18 * 3 + c] + pSH22_y * coeffs[22 * 3 + c] +
                    pSH19_y * coeffs[19 * 3 + c]);
            v_z += v_colors_local *
                   (pSH20_z * coeffs[20 * 3 + c] + pSH21_z * coeffs[21 * 3 + c] +
                    pSH19_z * coeffs[19 * 3 + c] + pSH22_z * coeffs[22 * 3 + c] +
                    pSH18_z * coeffs[18 * 3 + c] + pSH23_z * coeffs[23 * 3 + c] +
                    pSH17_z * coeffs[17 * 3 + c]);

            vec3 dir_n = vec3(x, y, z);
            vec3 v_dir_n = vec3(v_x, v_y, v_z);
            vec3 v_d = (v_dir_n - glm::dot(v_dir_n, dir_n) * dir_n) * inorm;
            *v_dir_x = v_d.x;
            *v_dir_y = v_d.y;
            *v_dir_z = v_d.z;
        }
    }

    __device__ __forceinline__ vec3 extract_campos(const float* __restrict__ vm) {
        const float R00 = vm[0], R01 = vm[1], R02 = vm[2], tx = vm[3];
        const float R10 = vm[4], R11 = vm[5], R12 = vm[6], ty = vm[7];
        const float R20 = vm[8], R21 = vm[9], R22 = vm[10], tz = vm[11];
        return vec3(
            -(R00 * tx + R10 * ty + R20 * tz),
            -(R01 * tx + R11 * ty + R21 * tz),
            -(R02 * tx + R12 * ty + R22 * tz));
    }

    // One thread per Gaussian: a warp covers one 32-primitive swizzle block so every float4 / q16
    // load is 100% coalesced, basis polynomials are computed once for all 3 RGB channels, and
    // invisible splats (radii <= 0) exit immediately.
    template <typename scalar_t, bool Quantized, bool FromMeans>
    __global__ void spherical_harmonics_swizzled_fwd_kernel(
        const uint32_t C,
        const uint32_t N,
        const uint32_t degrees_to_use,
        const uint32_t layout_degree,
        const uint32_t color_stride,
        const vec3* __restrict__ dirs,
        const float* __restrict__ means,
        const float* __restrict__ viewmats,
        const scalar_t* __restrict__ sh0,
        const float4* __restrict__ sh_rest,
        const float2* __restrict__ sh_value_bounds,
        const bool* __restrict__ masks,
        const int32_t* __restrict__ radii,
        scalar_t* __restrict__ colors) {
        __shared__ vec3 s_campos;
        if constexpr (FromMeans) {
            if (C == 1u && viewmats != nullptr) {
                if (threadIdx.x == 0u) {
                    s_campos = extract_campos(viewmats);
                }
                __syncthreads();
            }
        }
        const uint32_t total = C * N;
        const uint32_t elem_id = cg::this_grid().thread_rank();
        if (elem_id >= total) {
            return;
        }
        if (masks != nullptr && !masks[elem_id]) {
            return;
        }
        if (radii != nullptr) {
            const size_t rb = static_cast<size_t>(elem_id) * 2u;
            if (radii[rb] <= 0 || radii[rb + 1u] <= 0) {
                return;
            }
        }

        const uint32_t gid = (C == 1u) ? elem_id : (elem_id % N);
        const uint32_t sh_id = FromMeans ? gid : elem_id;
        const size_t sh0_base = static_cast<size_t>(sh_id) * 3u;
        float r = SH_C0 * sh0[sh0_base + 0u];
        float g = SH_C0 * sh0[sh0_base + 1u];
        float b = SH_C0 * sh0[sh0_base + 2u];

        const uint32_t effective_degree =
            FromMeans ? ((means != nullptr && viewmats != nullptr) ? degrees_to_use : 0u)
                      : (dirs != nullptr ? degrees_to_use : 0u);

        if (effective_degree >= 1u && sh_rest != nullptr) {
            vec3 dir;
            if constexpr (FromMeans) {
                const vec3 campos =
                    (C == 1u) ? s_campos : extract_campos(viewmats + static_cast<size_t>(elem_id / N) * 16u);
                const float* const mp = means + static_cast<size_t>(gid) * 3u;
                dir = vec3(mp[0] - campos.x, mp[1] - campos.y, mp[2] - campos.z);
            } else {
                dir = dirs[elem_id];
            }

            const float inorm = rsqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
            const float x = dir.x * inorm;
            const float y = dir.y * inorm;
            const float z = dir.z * inorm;

            const uint32_t slots_per_primitive = shSlotsForDegree(layout_degree);
            const uint32_t n_cells = (shBasisCountForDegree(layout_degree) - 1u) * 3u;
            const float2 bounds = Quantized ? sh_value_bounds[sh_id / 256u] : make_float2(0.f, 0.f);
            const auto* const codes = reinterpret_cast<const uint16_t*>(sh_rest);
            auto load_q3 = [&](const uint32_t rest_idx) -> vec3 {
                const uint32_t base = rest_idx * 3u;
                return vec3(
                    lfs::core::sh_value::DeviceCodec16::decode(
                        codes[lfs::core::sh_value::shAtU16(sh_id, base + 0u, n_cells)], bounds.x, bounds.y),
                    lfs::core::sh_value::DeviceCodec16::decode(
                        codes[lfs::core::sh_value::shAtU16(sh_id, base + 1u, n_cells)], bounds.x, bounds.y),
                    lfs::core::sh_value::DeviceCodec16::decode(
                        codes[lfs::core::sh_value::shAtU16(sh_id, base + 2u, n_cells)], bounds.x, bounds.y));
            };

            float4 s2_cached{};
            vec3 c0, c1, c2;
            if constexpr (Quantized) {
                c0 = load_q3(0u);
                c1 = load_q3(1u);
                c2 = load_q3(2u);
            } else {
                const float4 s0 = sh_rest[shAt(sh_id, 0u, slots_per_primitive)];
                const float4 s1 = sh_rest[shAt(sh_id, 1u, slots_per_primitive)];
                s2_cached = sh_rest[shAt(sh_id, 2u, slots_per_primitive)];
                c0 = vec3(s0.x, s0.y, s0.z);
                c1 = vec3(s0.w, s1.x, s1.y);
                c2 = vec3(s1.z, s1.w, s2_cached.x);
            }

            r += SH_C1 * (-y * c0.x + z * c1.x - x * c2.x);
            g += SH_C1 * (-y * c0.y + z * c1.y - x * c2.y);
            b += SH_C1 * (-y * c0.z + z * c1.z - x * c2.z);

            if (effective_degree >= 2u) {
                const float z2 = z * z;
                const float fTmp0B = -1.092548430592079f * z;
                const float fC1 = x * x - y * y;
                const float fS1 = 2.f * x * y;
                const float pSH6 = (0.9461746957575601f * z2 - 0.3153915652525201f);
                const float pSH7 = fTmp0B * x;
                const float pSH5 = fTmp0B * y;
                const float pSH8 = 0.5462742152960395f * fC1;
                const float pSH4 = 0.5462742152960395f * fS1;

                vec3 c3, c4, c5, c6, c7;
                if constexpr (Quantized) {
                    c3 = load_q3(3u);
                    c4 = load_q3(4u);
                    c5 = load_q3(5u);
                    c6 = load_q3(6u);
                    c7 = load_q3(7u);
                } else {
                    const float4 s3 = sh_rest[shAt(sh_id, 3u, slots_per_primitive)];
                    const float4 s4 = sh_rest[shAt(sh_id, 4u, slots_per_primitive)];
                    const float4 s5 = sh_rest[shAt(sh_id, 5u, slots_per_primitive)];
                    c3 = vec3(s2_cached.y, s2_cached.z, s2_cached.w);
                    c4 = vec3(s3.x, s3.y, s3.z);
                    c5 = vec3(s3.w, s4.x, s4.y);
                    c6 = vec3(s4.z, s4.w, s5.x);
                    c7 = vec3(s5.y, s5.z, s5.w);
                }

                r += pSH4 * c3.x + pSH5 * c4.x + pSH6 * c5.x + pSH7 * c6.x + pSH8 * c7.x;
                g += pSH4 * c3.y + pSH5 * c4.y + pSH6 * c5.y + pSH7 * c6.y + pSH8 * c7.y;
                b += pSH4 * c3.z + pSH5 * c4.z + pSH6 * c5.z + pSH7 * c6.z + pSH8 * c7.z;

                if (effective_degree >= 3u) {
                    const float fTmp0C = -2.285228997322329f * z2 + 0.4570457994644658f;
                    const float fTmp1B = 1.445305721320277f * z;
                    const float fC2 = x * fC1 - y * fS1;
                    const float fS2 = x * fS1 + y * fC1;
                    const float pSH12 =
                        z * (1.865881662950577f * z2 - 1.119528997770346f);
                    const float pSH13 = fTmp0C * x;
                    const float pSH11 = fTmp0C * y;
                    const float pSH14 = fTmp1B * fC1;
                    const float pSH10 = fTmp1B * fS1;
                    const float pSH15 = -0.5900435899266435f * fC2;
                    const float pSH9 = -0.5900435899266435f * fS2;

                    vec3 c8, c9, c10, c11, c12, c13, c14;
                    if constexpr (Quantized) {
                        c8 = load_q3(8u);
                        c9 = load_q3(9u);
                        c10 = load_q3(10u);
                        c11 = load_q3(11u);
                        c12 = load_q3(12u);
                        c13 = load_q3(13u);
                        c14 = load_q3(14u);
                    } else {
                        const float4 s6 = sh_rest[shAt(sh_id, 6u, slots_per_primitive)];
                        const float4 s7 = sh_rest[shAt(sh_id, 7u, slots_per_primitive)];
                        const float4 s8 = sh_rest[shAt(sh_id, 8u, slots_per_primitive)];
                        const float4 s9 = sh_rest[shAt(sh_id, 9u, slots_per_primitive)];
                        const float4 s10 = sh_rest[shAt(sh_id, 10u, slots_per_primitive)];
                        const float4 s11 = sh_rest[shAt(sh_id, 11u, slots_per_primitive)];
                        c8 = vec3(s6.x, s6.y, s6.z);
                        c9 = vec3(s6.w, s7.x, s7.y);
                        c10 = vec3(s7.z, s7.w, s8.x);
                        c11 = vec3(s8.y, s8.z, s8.w);
                        c12 = vec3(s9.x, s9.y, s9.z);
                        c13 = vec3(s9.w, s10.x, s10.y);
                        c14 = vec3(s10.z, s10.w, s11.x);
                    }

                    r += pSH9 * c8.x + pSH10 * c9.x + pSH11 * c10.x + pSH12 * c11.x +
                         pSH13 * c12.x + pSH14 * c13.x + pSH15 * c14.x;
                    g += pSH9 * c8.y + pSH10 * c9.y + pSH11 * c10.y + pSH12 * c11.y +
                         pSH13 * c12.y + pSH14 * c13.y + pSH15 * c14.y;
                    b += pSH9 * c8.z + pSH10 * c9.z + pSH11 * c10.z + pSH12 * c11.z +
                         pSH13 * c12.z + pSH14 * c13.z + pSH15 * c14.z;
                }
            }
        }

        scalar_t* const out = colors + static_cast<size_t>(elem_id) * color_stride;
        out[0] = r + SH_DC_OFFSET;
        out[1] = g + SH_DC_OFFSET;
        out[2] = b + SH_DC_OFFSET;
    }

    void launch_spherical_harmonics_swizzled_fwd_kernel(
        uint32_t degrees_to_use,
        uint32_t layout_degree,
        uint32_t color_stride,
        const float* dirs,
        const float* sh0,
        const float* sh_rest_swizzled,
        const bool* masks,
        int64_t total_elements,
        float* colors,
        cudaStream_t stream,
        const float* sh_value_bounds,
        const int32_t* radii) {
        const uint32_t N = static_cast<uint32_t>(total_elements);
        if (N == 0u) {
            return;
        }

        dim3 threads(256);
        dim3 grid((N + threads.x - 1u) / threads.x);
        const auto launch = [&](auto quantized) {
            spherical_harmonics_swizzled_fwd_kernel<float, decltype(quantized)::value, false>
                <<<grid, threads, 0, stream>>>(
                    1u,
                    N,
                    degrees_to_use,
                    layout_degree,
                    color_stride,
                    reinterpret_cast<const vec3*>(dirs),
                    nullptr,
                    nullptr,
                    sh0,
                    reinterpret_cast<const float4*>(sh_rest_swizzled),
                    reinterpret_cast<const float2*>(sh_value_bounds),
                    masks,
                    radii,
                    colors);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.sh_swizzled_fwd");
        };
        if (sh_value_bounds != nullptr)
            launch(std::true_type{});
        else
            launch(std::false_type{});
    }

    void launch_spherical_harmonics_swizzled_fwd_kernel(
        uint32_t degrees_to_use,
        uint32_t layout_degree,
        uint32_t color_stride,
        const float* means,
        const float* viewmats,
        uint32_t C,
        uint32_t N,
        const float* sh0,
        const float* sh_rest_swizzled,
        const bool* masks,
        const int32_t* radii,
        float* colors,
        cudaStream_t stream,
        const float* sh_value_bounds) {
        const uint64_t total = static_cast<uint64_t>(C) * static_cast<uint64_t>(N);
        if (total == 0u) {
            return;
        }

        dim3 threads(256);
        dim3 grid(static_cast<uint32_t>((total + threads.x - 1u) / threads.x));
        const auto launch = [&](auto quantized) {
            spherical_harmonics_swizzled_fwd_kernel<float, decltype(quantized)::value, true>
                <<<grid, threads, 0, stream>>>(
                    C,
                    N,
                    degrees_to_use,
                    layout_degree,
                    color_stride,
                    nullptr,
                    means,
                    viewmats,
                    sh0,
                    reinterpret_cast<const float4*>(sh_rest_swizzled),
                    reinterpret_cast<const float2*>(sh_value_bounds),
                    masks,
                    radii,
                    colors);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.sh_swizzled_fwd_from_means");
        };
        if (sh_value_bounds != nullptr)
            launch(std::true_type{});
        else
            launch(std::false_type{});
    }

    template <typename scalar_t, bool ComputeVDirs, bool FromMeans>
    __global__ void spherical_harmonics_swizzled_bwd_kernel(
        const uint32_t C,
        const uint32_t N,
        const uint32_t K,
        const uint32_t degrees_to_use,
        const uint32_t layout_degree,
        const uint32_t color_stride,
        const vec3* __restrict__ dirs,
        const float* __restrict__ means,
        const float* __restrict__ viewmats,
        const scalar_t* __restrict__ sh0,
        const float4* __restrict__ sh_rest,
        const float2* __restrict__ sh_value_bounds,
        const bool* __restrict__ masks,
        const scalar_t* __restrict__ v_colors,
        scalar_t* __restrict__ v_coeffs,
        scalar_t* __restrict__ v_dirs,
        float* __restrict__ grad_sh0,
        float* __restrict__ grad_shN,
        const uint32_t grad_shN_slots) {
        __shared__ vec3 s_campos;
        if constexpr (FromMeans) {
            if (C == 1u && viewmats != nullptr) {
                if (threadIdx.x == 0u) {
                    s_campos = extract_campos(viewmats);
                }
                __syncthreads();
            }
        }
        const uint32_t total = C * N;
        const uint32_t idx = cg::this_grid().thread_rank();
        if (idx >= total * 3u) {
            return;
        }
        const uint32_t elem_id = idx / 3u;
        const uint32_t c = idx % 3u;
        if (masks != nullptr && !masks[elem_id]) {
            return;
        }

        const uint32_t gid = (C == 1u) ? elem_id : (elem_id % N);
        const uint32_t sh_id = FromMeans ? gid : elem_id;
        vec3 dir = vec3{0.f, 0.f, 1.f};
        uint32_t effective_degree = 0u;
        if constexpr (FromMeans) {
            if (means != nullptr && viewmats != nullptr) {
                effective_degree = degrees_to_use;
                if (degrees_to_use > 0u) {
                    const vec3 campos =
                        (C == 1u) ? s_campos : extract_campos(viewmats + static_cast<size_t>(elem_id / N) * 16u);
                    const float* const mp = means + static_cast<size_t>(gid) * 3u;
                    dir = vec3(mp[0] - campos.x, mp[1] - campos.y, mp[2] - campos.z);
                }
            }
        } else {
            effective_degree = dirs != nullptr ? degrees_to_use : 0u;
            if (degrees_to_use > 0u && dirs != nullptr) {
                dir = dirs[elem_id];
            }
        }

        const uint32_t stored_coeff_count = K < kShMaxCoeffs ? K : kShMaxCoeffs;
        const uint32_t active_coeff_count = shBasisCountForDegree(effective_degree);
        const uint32_t coeff_count = stored_coeff_count < active_coeff_count ? stored_coeff_count : active_coeff_count;
        const uint32_t slots_per_primitive = shSlotsForDegree(layout_degree);

        scalar_t coeffs[kShMaxCoeffs * 3u];
        scalar_t v_coeffs_local[kShMaxCoeffs * 3u];
#pragma unroll
        for (uint32_t i = 0; i < kShMaxCoeffs * 3u; ++i) {
            coeffs[i] = 0.0f;
            v_coeffs_local[i] = 0.0f;
        }

        const bool compute_dir_grad = ComputeVDirs && (FromMeans ? (means != nullptr && viewmats != nullptr) : (dirs != nullptr));
        if constexpr (ComputeVDirs) {
            if (compute_dir_grad) {
                const uint32_t n_cells = (shBasisCountForDegree(layout_degree) - 1u) * 3u;
                const float2 bounds = sh_value_bounds != nullptr
                                          ? sh_value_bounds[sh_id / 256u]
                                          : make_float2(0.f, 0.f);
                for (uint32_t k = 1; k < coeff_count; ++k) {
                    coeffs[k * 3u + c] = sh_value_bounds != nullptr
                                             ? swizzled_rest_coeff_channel<true>(sh_rest, sh_id, k - 1u, c,
                                                                                 slots_per_primitive, n_cells, bounds)
                                             : swizzled_rest_coeff_channel<false>(sh_rest, sh_id, k - 1u, c,
                                                                                  slots_per_primitive, n_cells, bounds);
                }
            }
        }

        float v_dir_x = 0.f, v_dir_y = 0.f, v_dir_z = 0.f;
        sh_coeffs_to_color_fast_vjp(
            effective_degree,
            c,
            dir,
            coeffs,
            v_colors + static_cast<size_t>(elem_id) * color_stride,
            v_coeffs_local,
            compute_dir_grad ? &v_dir_x : nullptr,
            compute_dir_grad ? &v_dir_y : nullptr,
            compute_dir_grad ? &v_dir_z : nullptr);

        if (grad_sh0 != nullptr) {
            // One thread owns each (Gaussian, channel) when C == 1; atomic when C > 1.
            if (C == 1u) {
                grad_sh0[static_cast<size_t>(sh_id) * 3u + c] += v_coeffs_local[c];
                if (grad_shN != nullptr) {
                    for (uint32_t k = 1; k < coeff_count; ++k) {
                        const uint32_t offset = (k - 1u) * 3u + c;
                        grad_shN[static_cast<size_t>(shAt(sh_id, offset / 4u, grad_shN_slots)) * 4u + offset % 4u] +=
                            v_coeffs_local[k * 3u + c];
                    }
                }
            } else {
                atomicAdd(&grad_sh0[static_cast<size_t>(sh_id) * 3u + c], v_coeffs_local[c]);
                if (grad_shN != nullptr) {
                    for (uint32_t k = 1; k < coeff_count; ++k) {
                        const uint32_t offset = (k - 1u) * 3u + c;
                        atomicAdd(
                            &grad_shN[static_cast<size_t>(shAt(sh_id, offset / 4u, grad_shN_slots)) * 4u + offset % 4u],
                            v_coeffs_local[k * 3u + c]);
                    }
                }
            }
        } else {
            for (uint32_t k = 0; k < coeff_count; ++k) {
                v_coeffs[static_cast<size_t>(elem_id) * K * 3u + k * 3u + c] = v_coeffs_local[k * 3u + c];
            }
        }
        if (compute_dir_grad) {
            atomicAdd(v_dirs + static_cast<size_t>(elem_id) * 3u, v_dir_x);
            atomicAdd(v_dirs + static_cast<size_t>(elem_id) * 3u + 1u, v_dir_y);
            atomicAdd(v_dirs + static_cast<size_t>(elem_id) * 3u + 2u, v_dir_z);
        }
    }

    __global__ void spherical_harmonics_sh0_bwd_kernel(
        const uint32_t N,
        const uint32_t K,
        const uint32_t color_stride,
        const bool* __restrict__ masks,
        const float* __restrict__ v_colors,
        float* __restrict__ v_coeffs,
        float* __restrict__ grad_sh0) {
        const uint32_t idx = cg::this_grid().thread_rank();
        if (idx >= N * 3u) {
            return;
        }
        const uint32_t elem_id = idx / 3u;
        const uint32_t c = idx % 3u;
        if (masks != nullptr && !masks[elem_id]) {
            return;
        }
        const float v_color = v_colors[elem_id * color_stride + c];
        const float v_coeff = SH_C0 * v_color;
        if (grad_sh0 != nullptr) {
            // Culled and occluded Gaussians have a zero color gradient; adding it changes nothing.
            if (v_color == 0.f) {
                return;
            }
            grad_sh0[elem_id * 3u + c] += v_coeff;
        } else {
            v_coeffs[elem_id * K * 3u + c] = v_coeff;
        }
    }

    // Adds (a, b, c, d) to one float4 slot. Callers form the products with __fmul_rn, which is never
    // fused with the addition, so each product is rounded first, as in the general kernel.
    __device__ __forceinline__ void add_to_slot(
        float4* __restrict__ slot, const float a, const float b, const float c, const float d) {
        float4 v = *slot;
        v.x += a;
        v.y += b;
        v.z += c;
        v.w += d;
        *slot = v;
    }

    // Coefficient gradients of degrees 1..3 added straight into sh0 and the swizzled shN gradient, one
    // thread per Gaussian. A warp covers one swizzle block, so each slot is one coalesced float4 access.
    // Rest coefficient r, channel c lives at float r * 3 + c. The last slot of degrees 1 and 3 is only
    // partly used: its other floats belong to higher degrees or padding and are never written.
    template <bool FromMeans>
    __global__ void spherical_harmonics_swizzled_bwd_direct_kernel(
        const uint32_t N,
        const uint32_t degrees_to_use,
        const uint32_t color_stride,
        const vec3* __restrict__ dirs,
        const float* __restrict__ means,
        const float* __restrict__ viewmats,
        const bool* __restrict__ masks,
        const float* __restrict__ v_colors,
        float* __restrict__ grad_sh0,
        float* __restrict__ grad_shN,
        const uint32_t grad_shN_slots) {
        __shared__ vec3 s_campos;
        if constexpr (FromMeans) {
            if (viewmats != nullptr) {
                if (threadIdx.x == 0u) {
                    s_campos = extract_campos(viewmats);
                }
                __syncthreads();
            }
        }
        const uint32_t elem_id = cg::this_grid().thread_rank();
        if (elem_id >= N) {
            return;
        }
        if (masks != nullptr && !masks[elem_id]) {
            return;
        }

        const float* const v_color = v_colors + static_cast<size_t>(elem_id) * color_stride;
        const float vr = v_color[0];
        const float vg = v_color[1];
        const float vb = v_color[2];
        // Culled and occluded Gaussians have a zero color gradient; adding it changes nothing.
        if (vr == 0.f && vg == 0.f && vb == 0.f) {
            return;
        }

        float* const sh0 = grad_sh0 + static_cast<size_t>(elem_id) * 3u;
        sh0[0] += __fmul_rn(SH_C0, vr);
        sh0[1] += __fmul_rn(SH_C0, vg);
        sh0[2] += __fmul_rn(SH_C0, vb);
        if (grad_shN == nullptr) {
            return;
        }
        if constexpr (FromMeans) {
            if (means == nullptr || viewmats == nullptr) {
                return;
            }
        } else {
            if (dirs == nullptr) {
                return;
            }
        }

        vec3 dir;
        if constexpr (FromMeans) {
            const float* const mp = means + static_cast<size_t>(elem_id) * 3u;
            dir = vec3(mp[0] - s_campos.x, mp[1] - s_campos.y, mp[2] - s_campos.z);
        } else {
            dir = dirs[elem_id];
        }
        const float inorm = rsqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
        const float x = dir.x * inorm;
        const float y = dir.y * inorm;
        const float z = dir.z * inorm;

        float4* const slots = reinterpret_cast<float4*>(grad_shN);
        const auto slot = [&](const uint32_t i) { return slots + shAt(elem_id, i, grad_shN_slots); };

        const float p1 = -SH_C1 * y;
        const float p2 = SH_C1 * z;
        const float p3 = -SH_C1 * x;
        add_to_slot(slot(0), __fmul_rn(p1, vr), __fmul_rn(p1, vg), __fmul_rn(p1, vb), __fmul_rn(p2, vr));
        add_to_slot(slot(1), __fmul_rn(p2, vg), __fmul_rn(p2, vb), __fmul_rn(p3, vr), __fmul_rn(p3, vg));
        if (degrees_to_use < 2) {
            slot(2)->x += __fmul_rn(p3, vb);
            return;
        }

        const float z2 = z * z;
        const float fTmp0B = -1.092548430592079f * z;
        const float fC1 = x * x - y * y;
        const float fS1 = 2.f * x * y;
        const float p4 = 0.5462742152960395f * fS1;
        const float p5 = fTmp0B * y;
        const float p6 = 0.9461746957575601f * z2 - 0.3153915652525201f;
        const float p7 = fTmp0B * x;
        const float p8 = 0.5462742152960395f * fC1;
        add_to_slot(slot(2), __fmul_rn(p3, vb), __fmul_rn(p4, vr), __fmul_rn(p4, vg), __fmul_rn(p4, vb));
        add_to_slot(slot(3), __fmul_rn(p5, vr), __fmul_rn(p5, vg), __fmul_rn(p5, vb), __fmul_rn(p6, vr));
        add_to_slot(slot(4), __fmul_rn(p6, vg), __fmul_rn(p6, vb), __fmul_rn(p7, vr), __fmul_rn(p7, vg));
        add_to_slot(slot(5), __fmul_rn(p7, vb), __fmul_rn(p8, vr), __fmul_rn(p8, vg), __fmul_rn(p8, vb));
        if (degrees_to_use < 3) {
            return;
        }

        const float fTmp0C = -2.285228997322329f * z2 + 0.4570457994644658f;
        const float fTmp1B = 1.445305721320277f * z;
        const float fC2 = x * fC1 - y * fS1;
        const float fS2 = x * fS1 + y * fC1;
        const float p9 = -0.5900435899266435f * fS2;
        const float p10 = fTmp1B * fS1;
        const float p11 = fTmp0C * y;
        const float p12 = z * (1.865881662950577f * z2 - 1.119528997770346f);
        const float p13 = fTmp0C * x;
        const float p14 = fTmp1B * fC1;
        const float p15 = -0.5900435899266435f * fC2;
        add_to_slot(slot(6), __fmul_rn(p9, vr), __fmul_rn(p9, vg), __fmul_rn(p9, vb), __fmul_rn(p10, vr));
        add_to_slot(slot(7), __fmul_rn(p10, vg), __fmul_rn(p10, vb), __fmul_rn(p11, vr), __fmul_rn(p11, vg));
        add_to_slot(slot(8), __fmul_rn(p11, vb), __fmul_rn(p12, vr), __fmul_rn(p12, vg), __fmul_rn(p12, vb));
        add_to_slot(slot(9), __fmul_rn(p13, vr), __fmul_rn(p13, vg), __fmul_rn(p13, vb), __fmul_rn(p14, vr));
        add_to_slot(slot(10), __fmul_rn(p14, vg), __fmul_rn(p14, vb), __fmul_rn(p15, vr), __fmul_rn(p15, vg));
        slot(11)->x += __fmul_rn(p15, vb);
    }

    template <bool FromMeans>
    void dispatch_spherical_harmonics_swizzled_bwd(
        uint32_t degrees_to_use,
        uint32_t layout_degree,
        uint32_t color_stride,
        const float* dirs,
        const float* means,
        const float* viewmats,
        uint32_t C,
        uint32_t N,
        const float* sh0,
        const float* sh_rest_swizzled,
        const bool* masks,
        const float* v_colors,
        int32_t K,
        bool compute_v_dirs,
        float* v_coeffs,
        float* v_dirs,
        cudaStream_t stream,
        const float* sh_value_bounds,
        float* grad_sh0,
        float* grad_shN,
        const uint32_t grad_shN_slots) {
        const uint64_t total = static_cast<uint64_t>(C) * static_cast<uint64_t>(N);
        const int64_t n_elements = static_cast<int64_t>(total) * 3;
        if (n_elements == 0) {
            return;
        }

        dim3 threads(256);
        dim3 grid(static_cast<uint32_t>((n_elements + threads.x - 1) / threads.x));
        if (degrees_to_use == 0u && (!FromMeans || C == 1u)) {
            spherical_harmonics_sh0_bwd_kernel<<<grid, threads, 0, stream>>>(
                static_cast<uint32_t>(total), static_cast<uint32_t>(K), color_stride, masks, v_colors, v_coeffs, grad_sh0);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.sh0_bwd");
            return;
        }

        // Full bands into swizzled gradients without direction gradients take the direct kernel; anything
        // else (canonical output, fewer stored coefficients, a layout too small) uses the general one.
        const bool full_bands = K > 0 && static_cast<uint32_t>(K) >= shBasisCountForDegree(degrees_to_use);
        const bool shN_target_fits =
            grad_shN == nullptr ||
            (grad_shN_slots >= shSlotsForDegree(degrees_to_use) &&
             reinterpret_cast<uintptr_t>(grad_shN) % alignof(float4) == 0);
        if (!compute_v_dirs && grad_sh0 != nullptr && C == 1u && degrees_to_use <= 3u && full_bands && shN_target_fits) {
            const dim3 direct_grid((static_cast<int64_t>(N) + threads.x - 1) / threads.x);
            spherical_harmonics_swizzled_bwd_direct_kernel<FromMeans><<<direct_grid, threads, 0, stream>>>(
                N, degrees_to_use, color_stride, reinterpret_cast<const vec3*>(dirs), means, viewmats,
                masks, v_colors, grad_sh0, grad_shN, grad_shN_slots);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.sh_swizzled_bwd_direct");
            return;
        }
        const auto launch = [&](auto direction_grad) {
            spherical_harmonics_swizzled_bwd_kernel<float, decltype(direction_grad)::value, FromMeans>
                <<<grid, threads, 0, stream>>>(
                    C,
                    N,
                    static_cast<uint32_t>(K),
                    degrees_to_use,
                    layout_degree,
                    color_stride,
                    reinterpret_cast<const vec3*>(dirs),
                    means,
                    viewmats,
                    sh0,
                    reinterpret_cast<const float4*>(sh_rest_swizzled),
                    reinterpret_cast<const float2*>(sh_value_bounds),
                    masks,
                    v_colors,
                    v_coeffs,
                    compute_v_dirs ? v_dirs : nullptr,
                    grad_sh0,
                    grad_shN,
                    grad_shN_slots);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.sh_swizzled_bwd");
        };
        if (compute_v_dirs && v_dirs != nullptr)
            launch(std::true_type{});
        else
            launch(std::false_type{});
    }

    void launch_spherical_harmonics_swizzled_bwd_kernel(
        uint32_t degrees_to_use,
        uint32_t layout_degree,
        uint32_t color_stride,
        const float* dirs,
        const float* sh0,
        const float* sh_rest_swizzled,
        const bool* masks,
        const float* v_colors,
        int64_t total_elements,
        int32_t K,
        bool compute_v_dirs,
        float* v_coeffs,
        float* v_dirs,
        cudaStream_t stream,
        const float* sh_value_bounds,
        float* grad_sh0,
        float* grad_shN,
        const uint32_t grad_shN_slots) {
        dispatch_spherical_harmonics_swizzled_bwd<false>(
            degrees_to_use, layout_degree, color_stride, dirs, nullptr, nullptr,
            1u, static_cast<uint32_t>(total_elements), sh0, sh_rest_swizzled, masks,
            v_colors, K, compute_v_dirs, v_coeffs, v_dirs, stream, sh_value_bounds,
            grad_sh0, grad_shN, grad_shN_slots);
    }

    void launch_spherical_harmonics_swizzled_bwd_from_means_kernel(
        uint32_t degrees_to_use,
        uint32_t layout_degree,
        uint32_t color_stride,
        const float* means,
        const float* viewmats,
        uint32_t C,
        uint32_t N,
        const float* sh0,
        const float* sh_rest_swizzled,
        const bool* masks,
        const float* v_colors,
        int32_t K,
        bool compute_v_dirs,
        float* v_coeffs,
        float* v_dirs,
        cudaStream_t stream,
        const float* sh_value_bounds,
        float* grad_sh0,
        float* grad_shN,
        const uint32_t grad_shN_slots) {
        dispatch_spherical_harmonics_swizzled_bwd<true>(
            degrees_to_use, layout_degree, color_stride, nullptr, means, viewmats,
            C, N, sh0, sh_rest_swizzled, masks,
            v_colors, K, compute_v_dirs, v_coeffs, v_dirs, stream, sh_value_bounds,
            grad_sh0, grad_shN, grad_shN_slots);
    }

    // Compute viewing directions: dir = mean - camera_position
    __global__ void compute_view_dirs_kernel(
        const float* __restrict__ means,
        const float* __restrict__ viewmats,
        const uint32_t C,
        const uint32_t N,
        float* __restrict__ dirs) {
        const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= C * N)
            return;

        const uint32_t c = idx / N;
        const uint32_t n = idx % N;

        const float* vm = viewmats + c * 16;

        // Extract R and t from viewmat [4, 4] (row-major)
        const float R00 = vm[0], R01 = vm[1], R02 = vm[2], tx = vm[3];
        const float R10 = vm[4], R11 = vm[5], R12 = vm[6], ty = vm[7];
        const float R20 = vm[8], R21 = vm[9], R22 = vm[10], tz = vm[11];

        // Camera position: campos = -R^T * t
        const float campos_x = -(R00 * tx + R10 * ty + R20 * tz);
        const float campos_y = -(R01 * tx + R11 * ty + R21 * tz);
        const float campos_z = -(R02 * tx + R12 * ty + R22 * tz);

        const float mx = means[n * 3 + 0];
        const float my = means[n * 3 + 1];
        const float mz = means[n * 3 + 2];

        const uint32_t out_idx = (c * N + n) * 3;
        dirs[out_idx + 0] = mx - campos_x;
        dirs[out_idx + 1] = my - campos_y;
        dirs[out_idx + 2] = mz - campos_z;
    }

    void compute_view_dirs(
        const float* means,
        const float* viewmats,
        const uint32_t C,
        const uint32_t N,
        float* dirs,
        cudaStream_t stream) {
        if (C * N == 0)
            return;

        constexpr uint32_t BLOCK_SIZE = 256;
        const uint32_t num_blocks = (C * N + BLOCK_SIZE - 1) / BLOCK_SIZE;

        compute_view_dirs_kernel<<<num_blocks, BLOCK_SIZE, 0, stream>>>(
            means, viewmats, C, N, dirs);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.compute_view_dirs");
    }

} // namespace gsplat_lfs
