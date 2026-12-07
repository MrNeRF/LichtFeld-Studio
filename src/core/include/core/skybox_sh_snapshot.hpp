/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#if defined(__CUDACC__)
#define LFS_SH_HD __host__ __device__ __forceinline__
#else
#define LFS_SH_HD inline
#endif

namespace lfs::core {

    inline constexpr int kSkyboxShMaxDegree = 3;
    inline constexpr int kSkyboxShMaxCoeffs = (kSkyboxShMaxDegree + 1) * (kSkyboxShMaxDegree + 1);
    inline constexpr float kSkyboxShColorOffset = 0.5f;

    LFS_SH_HD constexpr int skybox_sh_num_coeffs(const int degree) noexcept {
        return (degree + 1) * (degree + 1);
    }

    // Real spherical harmonics of unit direction (x, y, z) up to degree 3, matching the splat SH convention.
    template <int Degree, typename T>
    LFS_SH_HD void eval_sh_basis(const T x, const T y, const T z, T* out) noexcept {
        static_assert(Degree >= 0 && Degree <= kSkyboxShMaxDegree, "SH degree must be within 0..3");
        out[0] = T(0.28209479177387814);
        if constexpr (Degree >= 1) {
            constexpr T C1 = T(0.4886025119029199);
            out[1] = -C1 * y;
            out[2] = C1 * z;
            out[3] = -C1 * x;
        }
        if constexpr (Degree >= 2) {
            const T xx = x * x, yy = y * y, zz = z * z;
            const T xy = x * y, yz = y * z, xz = x * z;
            out[4] = T(1.0925484305920792) * xy;
            out[5] = T(-1.0925484305920792) * yz;
            out[6] = T(0.31539156525252005) * (T(2) * zz - xx - yy);
            out[7] = T(-1.0925484305920792) * xz;
            out[8] = T(0.5462742152960396) * (xx - yy);
            if constexpr (Degree >= 3) {
                out[9] = T(-0.5900435899266435) * y * (T(3) * xx - yy);
                out[10] = T(2.890611442640554) * xy * z;
                out[11] = T(-0.4570457994644658) * y * (T(4) * zz - xx - yy);
                out[12] = T(0.3731763325901154) * z * (T(2) * zz - T(3) * xx - T(3) * yy);
                out[13] = T(-0.4570457994644658) * x * (T(4) * zz - xx - yy);
                out[14] = T(1.445305721320277) * z * (xx - yy);
                out[15] = T(-0.5900435899266435) * x * (xx - T(3) * yy);
            }
        }
    }

    struct SkyboxSHSnapshot {
        int degree = kSkyboxShMaxDegree;
        std::uint64_t revision = 0;
        std::array<float, 3 * kSkyboxShMaxCoeffs> coeffs{}; // [K, 3] row-major, K = (degree + 1)^2 <= 16
        std::array<float, 3> up_axis{0.0f, -1.0f, 0.0f};    // Unit scene up axis in training data world space
        std::array<float, 3> shell_center{0.0f, 0.0f, 0.0f};
        float shell_radius = 0.0f; // > 0 pins the materialized shell sphere (matches finalized pruning bounds)
    };

    // Host/device evaluation of raw SH skybox coeffs [K, 3] in training data world space, rectified at 0.
    // Accumulates directly without a local basis array so CUDA callers stay register-only (LOCAL:0 STACK:0).
    LFS_SH_HD void eval_skybox_sh_rgb_raw(
        const float* coeffs,
        const int degree_in,
        const float x,
        const float y,
        const float z,
        float out_rgb[3]) noexcept {
        const int degree = degree_in < 0 ? 0 : (degree_in > kSkyboxShMaxDegree ? kSkyboxShMaxDegree : degree_in);
        float r = kSkyboxShColorOffset;
        float g = kSkyboxShColorOffset;
        float b = kSkyboxShColorOffset;
        auto add_term = [&](const int k, const float bk) noexcept {
            const int base = 3 * k;
            r += coeffs[base + 0] * bk;
            g += coeffs[base + 1] * bk;
            b += coeffs[base + 2] * bk;
        };
        add_term(0, 0.28209479177387814f);
        if (degree >= 1) {
            constexpr float C1 = 0.4886025119029199f;
            add_term(1, -C1 * y);
            add_term(2, C1 * z);
            add_term(3, -C1 * x);
        }
        if (degree >= 2) {
            const float xx = x * x, yy = y * y, zz = z * z;
            const float xy = x * y, yz = y * z, xz = x * z;
            add_term(4, 1.0925484305920792f * xy);
            add_term(5, -1.0925484305920792f * yz);
            add_term(6, 0.31539156525252005f * (2.0f * zz - xx - yy));
            add_term(7, -1.0925484305920792f * xz);
            add_term(8, 0.5462742152960396f * (xx - yy));
            if (degree >= 3) {
                add_term(9, -0.5900435899266435f * y * (3.0f * xx - yy));
                add_term(10, 2.890611442640554f * xy * z);
                add_term(11, -0.4570457994644658f * y * (4.0f * zz - xx - yy));
                add_term(12, 0.3731763325901154f * z * (2.0f * zz - 3.0f * xx - 3.0f * yy));
                add_term(13, -0.4570457994644658f * x * (4.0f * zz - xx - yy));
                add_term(14, 1.445305721320277f * z * (xx - yy));
                add_term(15, -0.5900435899266435f * x * (xx - 3.0f * yy));
            }
        }
        out_rgb[0] = r > 0.0f ? r : 0.0f;
        out_rgb[1] = g > 0.0f ? g : 0.0f;
        out_rgb[2] = b > 0.0f ? b : 0.0f;
    }

    // Evaluates the learned SH skybox in training data world space for a unit direction (x, y, z).
    [[nodiscard]] inline std::array<float, 3> eval_skybox_sh_rgb(
        const SkyboxSHSnapshot& snapshot,
        const float x,
        const float y,
        const float z) noexcept {
        float rgb[3];
        eval_skybox_sh_rgb_raw(snapshot.coeffs.data(), snapshot.degree, x, y, z, rgb);
        return {rgb[0], rgb[1], rgb[2]};
    }

} // namespace lfs::core

#undef LFS_SH_HD
