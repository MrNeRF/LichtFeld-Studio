/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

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
        // Optional high-resolution upper-hemisphere directional sky residual map (gated G(d) * R_sky(d)).
        int res_width = 0;
        int res_height = 0;
        float res_el_min = -0.04f;
        std::array<float, 3> res_e1{1.0f, 0.0f, 0.0f};
        std::array<float, 3> res_e2{0.0f, 0.0f, 1.0f};
        std::array<float, 3> res_u{0.0f, -1.0f, 0.0f};
        std::vector<float> res_rgb; // [res_height * res_width * 3] row-major

        [[nodiscard]] bool has_residual() const noexcept {
            return res_width > 0 && res_height > 0 &&
                   res_rgb.size() == static_cast<size_t>(res_width) * static_cast<size_t>(res_height) * 3u;
        }
    };

    // Host/device evaluation of raw SH skybox coeffs [K, 3] in training data world space, unclamped.
    LFS_SH_HD void eval_skybox_sh_rgb_unclamped(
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
        out_rgb[0] = r;
        out_rgb[1] = g;
        out_rgb[2] = b;
    }

    // Host/device evaluation of raw SH skybox coeffs [K, 3] in training data world space, rectified at 0.
    // Accumulates directly without a local basis array so CUDA callers stay register-only (LOCAL:0 STACK:0).
    LFS_SH_HD void eval_skybox_sh_rgb_raw(
        const float* coeffs,
        const int degree_in,
        const float x,
        const float y,
        const float z,
        float out_rgb[3]) noexcept {
        eval_skybox_sh_rgb_unclamped(coeffs, degree_in, x, y, z, out_rgb);
        out_rgb[0] = out_rgb[0] > 0.0f ? out_rgb[0] : 0.0f;
        out_rgb[1] = out_rgb[1] > 0.0f ? out_rgb[1] : 0.0f;
        out_rgb[2] = out_rgb[2] > 0.0f ? out_rgb[2] : 0.0f;
    }

    // C1 shoulders on combined radiance. Preserve midtones exactly, including their gradient.
    LFS_SH_HD float sky_radiance(float raw, float* derivative = nullptr) noexcept {
        const bool low = raw < 0.08f;
        const bool high = raw > 0.98f;
        const float t = low ? 0.06f / (0.14f - raw) : (high ? 0.07f / (raw - 0.91f) : 1.f);
        if (derivative)
            *derivative = t * t;
        return low ? 0.02f + 0.06f * t : (high ? 1.05f - 0.07f * t : raw);
    }

    // Apply the shoulder once, after interpolating the baked residual.
    LFS_SH_HD void eval_skybox_sh_rgb_with_residual_raw(
        const float* coeffs,
        const int degree_in,
        const float* res_rgb,
        const int res_width,
        const int res_height,
        const float res_el_min,
        const float res_e1[3],
        const float res_e2[3],
        const float res_u[3],
        const float x,
        const float y,
        const float z,
        float out_rgb[3]) noexcept {
        eval_skybox_sh_rgb_unclamped(coeffs, degree_in, x, y, z, out_rgb);
        if (res_rgb != nullptr && res_width > 0 && res_height > 0) {
            constexpr float kPi = 3.14159265358979323846f;
            constexpr float kHalfPi = 0.5f * kPi;
            constexpr float kNadirFadeSpan = 0.3420201433256687f; // sin(20 deg)
            constexpr float kShC0 = 0.28209479177387814f;
            float sin_el = x * res_u[0] + y * res_u[1] + z * res_u[2];
            sin_el = sin_el < -1.0f ? -1.0f : (sin_el > 1.0f ? 1.0f : sin_el);
            const float dc0 = coeffs[0] * kShC0 + kSkyboxShColorOffset;
            const float dc1 = coeffs[1] * kShC0 + kSkyboxShColorOffset;
            const float dc2 = coeffs[2] * kShC0 + kSkyboxShColorOffset;
            const float dc_max = dc0 > dc1 ? (dc0 > dc2 ? dc0 : dc2) : (dc1 > dc2 ? dc1 : dc2);
            const float nadir_grey = dc_max <= 0.0f ? 0.0f : (dc_max < 0.20f ? dc_max : 0.20f);
            // Legacy upper-hemisphere maps need a lower cap. A complete
            // sphere already contains the interpolated radiance at the nadir.
            const bool full_sphere = res_el_min <= -kHalfPi;
            if (!full_sphere && sin_el <= -kNadirFadeSpan) {
                out_rgb[0] = out_rgb[1] = out_rgb[2] = nadir_grey;
                return;
            }
            const float el = asinf(sin_el);
            // When the residual map reaches the horizon (res_el_min <= 0), keep res_fade = 1
            // across [-20 deg, 0 deg] so the lower-hemisphere blend fades monotonically to nadir_grey
            // without a mid-band bump from residual taper fighting the nadir blend.
            constexpr float kLowerTaperSpan = 0.30f;
            const float taper_top = full_sphere ? -kHalfPi : (res_el_min <= 0.0f ? -0.36f : res_el_min);
            const float taper_min = taper_top - kLowerTaperSpan;
            if (el > taper_min) {
                float res_fade = 1.0f;
                if (el < taper_top) {
                    const float t = (el - taper_min) / kLowerTaperSpan;
                    res_fade = t * t * (3.0f - 2.0f * t);
                }
                const float ex = x * res_e1[0] + y * res_e1[1] + z * res_e1[2];
                const float ey = x * res_e2[0] + y * res_e2[1] + z * res_e2[2];
                const float az = atan2f(ey, ex);
                const float el_span = (kHalfPi - res_el_min) > 1e-4f ? (kHalfPi - res_el_min) : 1e-4f;
                const float u_f = (az + kPi) / (2.0f * kPi) * static_cast<float>(res_width) - 0.5f;
                const float max_v = static_cast<float>(res_height - 1);
                float v_f = (el - res_el_min) / el_span * max_v;
                v_f = v_f < 0.0f ? 0.0f : (v_f > max_v ? max_v : v_f);
                const int x0_raw = static_cast<int>(floorf(u_f));
                const float fx = u_f - static_cast<float>(x0_raw);
                const int x0 = ((x0_raw % res_width) + res_width) % res_width;
                const int x1 = (x0 + 1) % res_width;
                int y0 = static_cast<int>(floorf(v_f));
                y0 = y0 < 0 ? 0 : (y0 >= res_height ? res_height - 1 : y0);
                const int y1 = (y0 + 1 < res_height) ? (y0 + 1) : (res_height - 1);
                const float fy = v_f - static_cast<float>(y0);
                const float w00 = (1.0f - fx) * (1.0f - fy);
                const float w10 = fx * (1.0f - fy);
                const float w01 = (1.0f - fx) * fy;
                const float w11 = fx * fy;
                const size_t W = static_cast<size_t>(res_width);
                const size_t i00 = (static_cast<size_t>(y0) * W + static_cast<size_t>(x0)) * 3u;
                const size_t i10 = (static_cast<size_t>(y0) * W + static_cast<size_t>(x1)) * 3u;
                const size_t i01 = (static_cast<size_t>(y1) * W + static_cast<size_t>(x0)) * 3u;
                const size_t i11 = (static_cast<size_t>(y1) * W + static_cast<size_t>(x1)) * 3u;
                for (int c = 0; c < 3; ++c) {
                    out_rgb[c] += res_fade * (w00 * res_rgb[i00 + c] + w10 * res_rgb[i10 + c] +
                                              w01 * res_rgb[i01 + c] + w11 * res_rgb[i11 + c]);
                }
            }
            // Older closed-scene snapshots can carry an empty residual texture alongside black SH.
            if (dc_max <= 1.e-6f && out_rgb[0] <= 1.e-6f && out_rgb[1] <= 1.e-6f && out_rgb[2] <= 1.e-6f) {
                out_rgb[0] = out_rgb[1] = out_rgb[2] = 0.f;
                return;
            }
            for (int c = 0; c < 3; ++c)
                out_rgb[c] = sky_radiance(out_rgb[c]);
            if (!full_sphere && sin_el < 0.0f) {
                float a = 1.0f + sin_el / kNadirFadeSpan;
                a = a < 0.0f ? 0.0f : (a > 1.0f ? 1.0f : a);
                a = a * a * (3.0f - 2.0f * a);
                for (int c = 0; c < 3; ++c) {
                    out_rgb[c] = nadir_grey * (1.0f - a) + a * out_rgb[c];
                }
            }
            return;
        }
        out_rgb[0] = out_rgb[0] > 0.0f ? out_rgb[0] : 0.0f;
        out_rgb[1] = out_rgb[1] > 0.0f ? out_rgb[1] : 0.0f;
        out_rgb[2] = out_rgb[2] > 0.0f ? out_rgb[2] : 0.0f;
    }

    // Evaluates the learned SH skybox (+ optional upper-hemisphere residual map) in training data world space.
    [[nodiscard]] inline std::array<float, 3> eval_skybox_sh_rgb(
        const SkyboxSHSnapshot& snapshot,
        const float x,
        const float y,
        const float z) noexcept {
        float rgb[3];
        eval_skybox_sh_rgb_with_residual_raw(
            snapshot.coeffs.data(), snapshot.degree,
            snapshot.has_residual() ? snapshot.res_rgb.data() : nullptr,
            snapshot.res_width, snapshot.res_height, snapshot.res_el_min,
            snapshot.res_e1.data(), snapshot.res_e2.data(), snapshot.res_u.data(),
            x, y, z, rgb);
        return {rgb[0], rgb[1], rgb[2]};
    }

} // namespace lfs::core

#undef LFS_SH_HD
