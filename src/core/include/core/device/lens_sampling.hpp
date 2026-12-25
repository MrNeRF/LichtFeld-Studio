/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"
#include "core/device/portability.cuh"
#include "core/distortion_model.hpp"
#include "core/mask_sampling.hpp"

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if LFS_DEVICE_CODE
#define LFS_LENS_UNROLL _Pragma("unroll")
#else
#define LFS_LENS_UNROLL
#endif

// Forward lens resampling shared by the CPU reference and the CUDA and HIP kernels.
namespace lfs::core::lens {

    // Bound on adaptive quadrature samples per axis (panorama poles and distorted corners).
    inline constexpr int MAX_ADAPTIVE_QUADRATURE = 64;
    inline constexpr float MIN_SIGNED_WEIGHT_RATIO = 1.0e-4f;

    enum class AreaFilterMode : int {
        NONNEGATIVE,
        DEPTH,
        NORMAL,
        THREE_CLASS
    };

    LFS_HOST_DEVICE LFS_FORCEINLINE float madd(const float a, const float b, const float c) {
#if LFS_DEVICE_CODE
        return fmaf(a, b, c);
#else
        return a * b + c;
#endif
    }

    LFS_HOST_DEVICE LFS_FORCEINLINE float inverse_sqrt(const float value) {
#if LFS_DEVICE_CODE
        return rsqrtf(value);
#else
        return 1.0f / std::sqrt(value);
#endif
    }

    template <typename Sample>
    LFS_HOST_DEVICE LFS_FORCEINLINE float load_sample(const Sample* source) {
#if LFS_DEVICE_CODE
        const Sample value = __ldg(source);
#else
        const Sample value = *source;
#endif
        if constexpr (std::is_same_v<Sample, std::uint8_t>)
            return static_cast<float>(value) / 255.0f;
        else
            return static_cast<float>(value);
    }

    LFS_HOST_DEVICE LFS_FORCEINLINE std::size_t pixel_index(const int x, const int y, const int width) {
        return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
    }

    // Rounds down to a pixel index. Coordinates past the int range land outside the image on their own side.
    LFS_HOST_DEVICE LFS_FORCEINLINE bool floor_coordinate_to_int(const float value, const int extent, int& result) {
        if (!detail::finite_value(value))
            return false;
        const float rounded_down = std::floor(value);
        if (rounded_down <= -2147483648.0f)
            result = -2;
        else if (rounded_down >= 2147483648.0f)
            result = extent < INT_MAX - 1 ? extent + 1 : INT_MAX - 1;
        else
            result = static_cast<int>(rounded_down);
        return true;
    }

    // One texel of a plane. A pole crossing of an odd-width panorama lands between two columns.
    template <typename Sample>
    LFS_HOST_DEVICE LFS_FORCEINLINE float load_tap(const Sample* plane, const int x, const int y, const bool half,
                                                   const int width, const int stride) {
        const float value = load_sample(plane + pixel_index(x, y, stride));
        return half ? 0.5f * (value + load_sample(plane + pixel_index((x + 1) % width, y, stride))) : value;
    }

    template <typename Lens>
    LFS_HOST_DEVICE LFS_FORCEINLINE bool is_panorama(const Lens& params) {
        return params.view && static_cast<CameraModelType>(params.model_type) == CameraModelType::EQUIRECTANGULAR;
    }

    template <typename Sample>
    LFS_HOST_DEVICE inline float bilinear_sample_renormalized(
        const Sample* src,
        const int width, const int height, const int stride,
        const float sx, const float sy,
        const bool positive_only = false, const bool panorama = false) {
        int x0 = 0;
        int y0 = 0;
        if (!floor_coordinate_to_int(sx, width, x0) || !floor_coordinate_to_int(sy, height, y0))
            return 0.0f;
        const float fx = sx - static_cast<float>(x0);
        const float fy = sy - static_cast<float>(y0);
        float value = 0.0f;
        float weight_sum = 0.0f;
        for (int dy = 0; dy < 2; ++dy) {
            const float wy = dy == 0 ? 1.0f - fy : fy;
            for (int dx = 0; dx < 2; ++dx) {
                int x = x0 + dx;
                int y = y0 + dy;
                bool half = false;
                if (!detail::remap_tap(x, y, half, width, height, panorama))
                    continue;
                const float sample = load_tap(src, x, y, half, width, stride);
                if (!detail::finite_value(sample) || (positive_only && sample <= 0.0f))
                    continue;
                const float wx = dx == 0 ? 1.0f - fx : fx;
                const float weight = wx * wy;
                value += sample * weight;
                weight_sum += weight;
            }
        }
        if (weight_sum > 1.0e-8f)
            return value / weight_sum;
        if (positive_only)
            return 0.0f;
        int nearest_x = 0;
        int nearest_y = 0;
        if (!floor_coordinate_to_int(sx + 0.5f, width, nearest_x) ||
            !floor_coordinate_to_int(sy + 0.5f, height, nearest_y))
            return 0.0f;
        bool half = false;
        if (!detail::remap_tap(nearest_x, nearest_y, half, width, height, panorama)) {
            nearest_x = nearest_x < 0 ? 0 : (nearest_x >= width ? width - 1 : nearest_x);
            nearest_y = nearest_y < 0 ? 0 : (nearest_y >= height ? height - 1 : nearest_y);
        }
        return load_tap(src, nearest_x, nearest_y, half, width, stride);
    }

    // Lanczos-3 weights of the taps floor - 2 .. floor + 3 at the fraction `frac` past the floor.
    LFS_HOST_DEVICE LFS_FORCEINLINE void lanczos3_weights(const float frac, float w[6]) {
        if (frac < 1.0e-6f || frac >= 1.0f - 1.0e-6f) {
            const int center = frac < 0.5f ? 2 : 3;
            LFS_LENS_UNROLL
            for (int i = 0; i < 6; ++i)
                w[i] = i == center ? 1.0f : 0.0f;
            return;
        }
        constexpr float PI_OVER_3 = 1.04719755119659774615f;
        constexpr float SQRT3_OVER_2 = 0.86602540378443864676f;
        constexpr float THREE_OVER_PI2 = 0.30396355092701331433f;

        // The kernel is even, so the weights at frac are those at 1 - frac in reverse. Evaluating the smaller
        // fraction keeps the sines clear of cancellation next to the upper tap, which a border sample that
        // renormalizes over the small remaining weights would amplify.
        const bool mirrored = frac > 0.5f;
        const float f = mirrored ? 1.0f - frac : frac;

        // Exact trig identities for integer shifts k in {-2, -1, 0, 1, 2, 3}:
        // sin(pi*(f-k)) = (-1)^k * sin(pi*f), and sin(pi*f) = 3*s - 4*s^3 for s = sin(pi/3*f).
        float s, c;
#if LFS_DEVICE_CODE
        sincosf(PI_OVER_3 * f, &s, &c);
#else
        s = std::sin(PI_OVER_3 * f);
        c = std::cos(PI_OVER_3 * f);
#endif
        const float s_pi = s * (3.0f - 4.0f * s * s);
        const float scale = THREE_OVER_PI2 * s_pi;

        const float n0 = scale * (SQRT3_OVER_2 * c - 0.5f * s);
        const float n1 = scale * (-(SQRT3_OVER_2 * c + 0.5f * s));
        const float n2 = scale * s;

        const float d0 = f + 2.0f;
        const float d1 = f + 1.0f;
        const float d2 = f;
        const float d3 = f - 1.0f;
        const float d4 = f - 2.0f;
        const float d5 = f - 3.0f;

        const float w0 = n0 / (d0 * d0);
        const float w1 = n1 / (d1 * d1);
        const float w2 = n2 / (d2 * d2);
        const float w3 = n0 / (d3 * d3);
        const float w4 = n1 / (d4 * d4);
        const float w5 = n2 / (d5 * d5);
        w[0] = mirrored ? w5 : w0;
        w[1] = mirrored ? w4 : w1;
        w[2] = mirrored ? w3 : w2;
        w[3] = mirrored ? w2 : w3;
        w[4] = mirrored ? w1 : w4;
        w[5] = mirrored ? w0 : w5;
    }

    LFS_HOST_DEVICE LFS_FORCEINLINE int quadrature_count_for_span(const float span) {
        if (!detail::finite_value(span) || span <= 1.15f)
            return 2; // 2-point Gauss-Legendre (exact to degree 3)
        if (span <= 2.25f)
            return 3; // 3-point Gauss-Legendre (exact to degree 5)
        if (span >= static_cast<float>(MAX_ADAPTIVE_QUADRATURE))
            return MAX_ADAPTIVE_QUADRATURE;
        const int rounded_up = static_cast<int>(std::ceil(span));
        return rounded_up < 4 ? 4 : rounded_up;
    }

    LFS_HOST_DEVICE LFS_FORCEINLINE void quadrature_node(const int q, const int idx, float& pos, float& weight) {
        if (q == 2) {
            constexpr float GL2_OFF = 0.28867513459481288225f; // 1 / (2 * sqrt(3))
            pos = (idx == 0) ? (0.5f - GL2_OFF) : (0.5f + GL2_OFF);
            weight = 0.5f;
            return;
        }
        if (q == 3) {
            constexpr float GL3_OFF = 0.38729833462074168852f; // sqrt(3/5) / 2
            if (idx == 0) {
                pos = 0.5f - GL3_OFF;
                weight = 5.0f / 18.0f;
            } else if (idx == 1) {
                pos = 0.5f;
                weight = 8.0f / 18.0f;
            } else {
                pos = 0.5f + GL3_OFF;
                weight = 5.0f / 18.0f;
            }
            return;
        }
        const float inv_q = 1.0f / static_cast<float>(q);
        pos = (static_cast<float>(idx) + 0.5f) * inv_q;
        weight = inv_q;
    }

    // Source pixels one destination pixel covers along each of its axes.
    template <bool FusedProjection = false, typename Lens>
    LFS_HOST_DEVICE LFS_FORCEINLINE void pixel_source_span(
        const int ox, const int oy, const Lens& params, const bool panorama,
        float& span_x, float& span_y) {
        const float fx = static_cast<float>(ox);
        const float fy = static_cast<float>(oy);
        const auto s_l = detail::source_position<FusedProjection>(fx, fy + 0.5f, params);
        const auto s_r = detail::source_position<FusedProjection>(fx + 1.0f, fy + 0.5f, params);
        const auto s_t = detail::source_position<FusedProjection>(fx + 0.5f, fy, params);
        const auto s_b = detail::source_position<FusedProjection>(fx + 0.5f, fy + 1.0f, params);
        float dxx = s_r.x - s_l.x;
        const float dxy = s_r.y - s_l.y;
        float dyx = s_b.x - s_t.x;
        const float dyy = s_b.y - s_t.y;
        if (panorama) {
            const float src_w = static_cast<float>(params.src_width);
            const float half_w = 0.5f * src_w;
            if (dxx > half_w)
                dxx -= src_w;
            else if (dxx < -half_w)
                dxx += src_w;
            if (dyx > half_w)
                dyx -= src_w;
            else if (dyx < -half_w)
                dyx += src_w;
        }
        span_x = std::hypot(dxx, dxy);
        span_y = std::hypot(dyx, dyy);
        if (panorama) {
            // Near a panorama pole a face pixel spans 1 / cos(latitude) columns even if
            // edge midpoints straddle the pole; keep the exact latitude floor on longitude.
            const float nx = (fx + 0.5f - params.dst_cx) / params.dst_fx;
            const float ny = (fy + 0.5f - params.dst_cy) / params.dst_fy;
            const auto* r = params.view_rotation;
            const float x = r[0] * nx + r[1] * ny + r[2];
            const float y = r[3] * nx + r[4] * ny + r[5];
            const float z = r[6] * nx + r[7] * ny + r[8];
            const float cos_latitude = std::hypot(x, z) / std::sqrt(x * x + y * y + z * z);
            const float columns = std::fmax(params.src_fx / params.dst_fx, params.src_fy / params.dst_fy) /
                                  std::fmax(cos_latitude, 1.0f / MAX_ADAPTIVE_QUADRATURE);
            span_x = std::fmax(span_x, columns);
            if (cos_latitude < 0.25f)
                span_y = std::fmax(span_y, columns);
        }
    }

    template <int Channels, typename Sample>
    LFS_HOST_DEVICE LFS_FORCEINLINE void lanczos3_interior(
        const Sample* src, const std::size_t plane, const int width, const int channels,
        const int start_x, const int start_y,
        const float* weights_x, const float* weights_y, float* values) {
        const int count = Channels ? Channels : channels;
        float acc[Channels ? Channels : 4] = {};
        const Sample* row = src + pixel_index(start_x, start_y, width);
        LFS_LENS_UNROLL
        for (int j = 0; j < 6; ++j) {
            float row_acc[Channels ? Channels : 4] = {};
            LFS_LENS_UNROLL
            for (int i = 0; i < 6; ++i) {
                for (int channel = 0; channel < count; ++channel)
                    row_acc[channel] = madd(weights_x[i], load_sample(row + channel * plane + i), row_acc[channel]);
            }
            for (int channel = 0; channel < count; ++channel)
                acc[channel] = madd(weights_y[j], row_acc[channel], acc[channel]);
            row += width;
        }
        for (int channel = 0; channel < count; ++channel)
            values[channel] = acc[channel];
    }

    template <typename Sample>
    LFS_HOST_DEVICE LFS_FORCEINLINE bool lanczos3_sample(
        const Sample* src,
        const int width, const int height, const int channels,
        const float sx, const float sy,
        float* values, float& absolute_inside, float& absolute_full, const bool panorama = false) {
        int base_x = 0;
        int base_y = 0;
        if (!floor_coordinate_to_int(sx, width, base_x) ||
            !floor_coordinate_to_int(sy, height, base_y)) {
            absolute_inside = 0.0f;
            absolute_full = 0.0f;
            for (int channel = 0; channel < channels; ++channel)
                values[channel] = 0.0f;
            return false;
        }
        float weights_x[6];
        float weights_y[6];
        lanczos3_weights(sx - static_cast<float>(base_x), weights_x);
        lanczos3_weights(sy - static_cast<float>(base_y), weights_y);

        const std::size_t plane = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        if (base_x >= 2 && base_x + 3 < width && base_y >= 2 && base_y + 3 < height) {
            float sum_wx = 0.0f;
            float sum_wy = 0.0f;
            float abs_wx = 0.0f;
            float abs_wy = 0.0f;
            LFS_LENS_UNROLL
            for (int i = 0; i < 6; ++i) {
                sum_wx += weights_x[i];
                sum_wy += weights_y[i];
                abs_wx += std::fabs(weights_x[i]);
                abs_wy += std::fabs(weights_y[i]);
            }
            const float signed_inside = sum_wx * sum_wy;
            const float abs_total = abs_wx * abs_wy;
            absolute_inside = abs_total;
            absolute_full = abs_total;

            if (std::fabs(signed_inside) > MIN_SIGNED_WEIGHT_RATIO * abs_total) {
                const float inv_wx = 1.0f / sum_wx;
                const float inv_wy = 1.0f / sum_wy;
                LFS_LENS_UNROLL
                for (int i = 0; i < 6; ++i) {
                    weights_x[i] *= inv_wx;
                    weights_y[i] *= inv_wy;
                }
                const int start_x = base_x - 2;
                const int start_y = base_y - 2;
                if (channels == 3)
                    lanczos3_interior<3>(src, plane, width, channels, start_x, start_y, weights_x, weights_y, values);
                else if (channels == 1)
                    lanczos3_interior<1>(src, plane, width, channels, start_x, start_y, weights_x, weights_y, values);
                else
                    lanczos3_interior<0>(src, plane, width, channels, start_x, start_y, weights_x, weights_y, values);
                return true;
            }
        }

        float weighted[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float signed_inside = 0.0f;
        absolute_inside = 0.0f;
        absolute_full = 0.0f;
        for (int j = 0; j < 6; ++j) {
            for (int i = 0; i < 6; ++i) {
                int x = base_x + i - 2;
                int y = base_y + j - 2;
                const float weight = weights_x[i] * weights_y[j];
                absolute_full += std::fabs(weight);
                bool half = false;
                if (!detail::remap_tap(x, y, half, width, height, panorama))
                    continue;
                signed_inside += weight;
                absolute_inside += std::fabs(weight);
                for (int channel = 0; channel < channels; ++channel)
                    weighted[channel] += load_tap(src + channel * plane, x, y, half, width, width) * weight;
            }
        }

        if (std::fabs(signed_inside) > MIN_SIGNED_WEIGHT_RATIO * absolute_inside) {
            for (int channel = 0; channel < channels; ++channel)
                values[channel] = weighted[channel] / signed_inside;
            return true;
        }

        for (int channel = 0; channel < channels; ++channel) {
            values[channel] = bilinear_sample_renormalized(
                src + channel * plane, width, height, width, sx, sy, false, panorama);
        }
        return false;
    }

    LFS_HOST_DEVICE LFS_FORCEINLINE bool valid_normal(const float nx, const float ny, const float nz) {
        return detail::finite_value(nx) && detail::finite_value(ny) && detail::finite_value(nz) &&
               (nx * nx + ny * ny + nz * nz) >= 0.25f;
    }

    // Normalizes a mean of unit normals, or clears it where the normals it averages cancel.
    LFS_HOST_DEVICE LFS_FORCEINLINE bool normalize_normal(float* normal) {
        const float norm_sq = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
        if (!detail::finite_value(norm_sq) || norm_sq < 0.25f) {
            normal[0] = normal[1] = normal[2] = 0.0f;
            return false;
        }
        const float inv_norm = inverse_sqrt(norm_sq);
        normal[0] *= inv_norm;
        normal[1] *= inv_norm;
        normal[2] *= inv_norm;
        return true;
    }

    LFS_HOST_DEVICE inline bool sample_valid_normal(
        const float* src, const int width, const int height, const std::size_t input_plane,
        const float sx, const float sy, const bool panorama, float out[3]) {
        const auto fetch = [&](const int x, const int y, const bool half, float* normal) {
            for (int axis = 0; axis < 3; ++axis)
                normal[axis] = load_tap(src + axis * input_plane, x, y, half, width, width);
        };

        // Nearest texel must be valid (mirrors the prior resize to prevent neutral-sky bleed).
        int nearest_x = 0;
        int nearest_y = 0;
        if (!floor_coordinate_to_int(sx + 0.5f, width, nearest_x) ||
            !floor_coordinate_to_int(sy + 0.5f, height, nearest_y))
            return false;
        bool nearest_half = false;
        if (!detail::remap_tap(nearest_x, nearest_y, nearest_half, width, height, panorama))
            return false;
        float texel[3];
        fetch(nearest_x, nearest_y, nearest_half, texel);
        if (!valid_normal(texel[0], texel[1], texel[2]))
            return false;

        int x0 = 0;
        int y0 = 0;
        if (!floor_coordinate_to_int(sx, width, x0) || !floor_coordinate_to_int(sy, height, y0))
            return false;
        const float fx = sx - static_cast<float>(x0);
        const float fy = sy - static_cast<float>(y0);
        float sum[3] = {0.0f, 0.0f, 0.0f};
        float weight_sum = 0.0f;
        for (int dy = 0; dy < 2; ++dy) {
            const float wy = dy == 0 ? 1.0f - fy : fy;
            for (int dx = 0; dx < 2; ++dx) {
                int x = x0 + dx;
                int y = y0 + dy;
                bool half = false;
                if (!detail::remap_tap(x, y, half, width, height, panorama))
                    continue;
                fetch(x, y, half, texel);
                if (!valid_normal(texel[0], texel[1], texel[2]))
                    continue;
                const float weight = (dx == 0 ? 1.0f - fx : fx) * wy;
                for (int axis = 0; axis < 3; ++axis)
                    sum[axis] += texel[axis] * weight;
                weight_sum += weight;
            }
        }
        if (weight_sum <= 1.0e-8f)
            return false;
        const float inverse_weight = 1.0f / weight_sum;
        for (int axis = 0; axis < 3; ++axis)
            out[axis] = sum[axis] * inverse_weight;
        return normalize_normal(out);
    }

    LFS_HOST_DEVICE LFS_FORCEINLINE bool accumulate_bilinear(
        const float* src, const int width, const int height, const std::size_t input_plane, const int channels,
        const float sx, const float sy, const bool panorama, float* result) {
        int x0 = 0;
        int y0 = 0;
        if (!floor_coordinate_to_int(sx, width, x0) || !floor_coordinate_to_int(sy, height, y0))
            return false;
        const bool interior = x0 >= 0 && x0 < width - 1 && y0 >= 0 && y0 < height - 1;
        const float fx = sx - static_cast<float>(x0);
        const float fy = sy - static_cast<float>(y0);
        const float w00 = (1.0f - fx) * (1.0f - fy);
        const float w10 = fx * (1.0f - fy);
        const float w01 = (1.0f - fx) * fy;
        const float w11 = fx * fy;
        for (int channel = 0; channel < channels; ++channel) {
            const float* plane = src + channel * input_plane;
            if (interior) {
                const float* row = plane + pixel_index(x0, y0, width);
                const float s00 = load_sample(row);
                const float s10 = load_sample(row + 1);
                const float s01 = load_sample(row + width);
                const float s11 = load_sample(row + width + 1);
                if (detail::finite_value(s00) && detail::finite_value(s10) &&
                    detail::finite_value(s01) && detail::finite_value(s11)) {
                    result[channel] += madd(w00, s00, madd(w10, s10, madd(w01, s01, w11 * s11)));
                    continue;
                }
            }
            result[channel] += bilinear_sample_renormalized(plane, width, height, width, sx, sy, false, panorama);
        }
        return true;
    }

    LFS_HOST_DEVICE LFS_FORCEINLINE bool accumulate_three_class_tap(
        const float* src, const int width, const int x, const int y, const bool half,
        const double weight, double* class_mass) {
        if (!(weight > 0.0) || !detail::finite_value(weight))
            return false;
        const int first_class = classify_three_class(load_sample(src + pixel_index(x, y, width)));
        if (first_class < 0)
            return false;
        if (!half) {
            class_mass[first_class] += weight;
            return true;
        }
        const int second_class = classify_three_class(load_sample(src + pixel_index((x + 1) % width, y, width)));
        if (second_class < 0)
            return false;
        class_mass[first_class] += 0.5 * weight;
        class_mass[second_class] += 0.5 * weight;
        return true;
    }

    LFS_HOST_DEVICE LFS_FORCEINLINE bool add_normalized_three_class_sample(
        const double* sample_mass, const double quadrature_weight, double* class_mass) {
        const double sample_total = sample_mass[0] + sample_mass[1] + sample_mass[2];
        if (!(sample_total > 1.0e-8) || !detail::finite_value(sample_total))
            return false;
        const double scale = quadrature_weight / sample_total;
        for (int sample_class = 0; sample_class < 3; ++sample_class)
            class_mass[sample_class] += sample_mass[sample_class] * scale;
        return true;
    }

    LFS_HOST_DEVICE inline bool accumulate_three_class(
        const float* src, const int width, const int height, const float sx, const float sy,
        const double quadrature_weight, const bool panorama, double* class_mass) {
        int x0 = 0;
        int y0 = 0;
        if (!floor_coordinate_to_int(sx, width, x0) || !floor_coordinate_to_int(sy, height, y0))
            return false;
        const double fx = static_cast<double>(sx) - static_cast<double>(x0);
        const double fy = static_cast<double>(sy) - static_cast<double>(y0);
        double sample_mass[3] = {0.0, 0.0, 0.0};
        for (int dy = 0; dy < 2; ++dy) {
            const double wy = dy == 0 ? 1.0 - fy : fy;
            for (int dx = 0; dx < 2; ++dx) {
                int x = x0 + dx;
                int y = y0 + dy;
                bool half = false;
                if (!detail::remap_tap(x, y, half, width, height, panorama))
                    continue;
                const double wx = dx == 0 ? 1.0 - fx : fx;
                accumulate_three_class_tap(src, width, x, y, half, wx * wy, sample_mass);
            }
        }
        if (add_normalized_three_class_sample(sample_mass, quadrature_weight, class_mass))
            return true;

        // No labelled tap: take the nearest texel, clamped to the border outside a panorama.
        int x = 0;
        int y = 0;
        if (!floor_coordinate_to_int(sx + 0.5f, width, x) || !floor_coordinate_to_int(sy + 0.5f, height, y))
            return false;
        bool half = false;
        if (!detail::remap_tap(x, y, half, width, height, panorama)) {
            x = x < 0 ? 0 : (x >= width ? width - 1 : x);
            y = y < 0 ? 0 : (y >= height ? height - 1 : y);
        }
        double nearest_mass[3] = {0.0, 0.0, 0.0};
        return accumulate_three_class_tap(src, width, x, y, half, 1.0, nearest_mass) &&
               add_normalized_three_class_sample(nearest_mass, quadrature_weight, class_mass);
    }

    // Area samples of one pixel and what they add up to.
    struct AreaAccumulator {
        float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        double class_mass[3] = {0.0, 0.0, 0.0};
        int valid_samples = 0;
    };

    LFS_HOST_DEVICE LFS_FORCEINLINE void accumulate_area_sample(
        const float* src, const int width, const int height, const int channels, const AreaFilterMode mode,
        const float sx, const float sy, const double quadrature_weight, const bool panorama, AreaAccumulator& sum) {
        const std::size_t plane = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        if (mode == AreaFilterMode::THREE_CLASS) {
            sum.valid_samples += accumulate_three_class(
                src, width, height, sx, sy, quadrature_weight, panorama, sum.class_mass);
        } else if (mode == AreaFilterMode::DEPTH) {
            const float sample = bilinear_sample_renormalized(src, width, height, width, sx, sy, true, panorama);
            if (sample > 0.0f && detail::finite_value(sample)) {
                sum.result[0] += sample;
                ++sum.valid_samples;
            }
        } else if (mode == AreaFilterMode::NORMAL) {
            float normal[3];
            if (sample_valid_normal(src, width, height, plane, sx, sy, panorama, normal)) {
                for (int axis = 0; axis < 3; ++axis)
                    sum.result[axis] += normal[axis];
                ++sum.valid_samples;
            }
        } else {
            sum.valid_samples += accumulate_bilinear(
                src, width, height, plane, channels, sx, sy, panorama, sum.result);
        }
    }

    // Writes the area mean, or zero where no sample was valid. A normal needs half of its samples.
    LFS_HOST_DEVICE LFS_FORCEINLINE void store_area_pixel(
        float* dst, const std::size_t output_index, const std::size_t output_plane, const int channels,
        const AreaFilterMode mode, const int total_samples, const bool converged, AreaAccumulator& sum) {
        if (!converged || sum.valid_samples <= 0 ||
            (mode == AreaFilterMode::NORMAL && 2 * sum.valid_samples < total_samples)) {
            for (int channel = 0; channel < channels; ++channel)
                dst[channel * output_plane + output_index] = 0.0f;
            return;
        }
        if (mode == AreaFilterMode::THREE_CLASS) {
            dst[output_index] = dominant_three_class(sum.class_mass[0], sum.class_mass[1], sum.class_mass[2]);
            return;
        }
        for (int channel = 0; channel < channels; ++channel)
            sum.result[channel] /= static_cast<float>(sum.valid_samples);
        if (mode == AreaFilterMode::NORMAL)
            normalize_normal(sum.result);
        for (int channel = 0; channel < channels; ++channel)
            dst[channel * output_plane + output_index] = sum.result[channel];
    }

    template <bool FusedProjection = false, int Channels = 0, typename Sample, typename Lens>
    LFS_HOST_DEVICE LFS_FORCEINLINE void undistort_image_pixel(
        const Sample* src, float* dst, const int runtime_channels,
        const int ox, const int oy, const Lens& params) {
        const int channels = Channels ? Channels : runtime_channels;
        const bool panorama = is_panorama(params);
        float span_x = 1.0f;
        float span_y = 1.0f;
        pixel_source_span<FusedProjection>(ox, oy, params, panorama, span_x, span_y);
        const int qx_count = quadrature_count_for_span(span_x);
        const int qy_count = quadrature_count_for_span(span_y);

        float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int qy = 0; qy < qy_count; ++qy) {
            float off_y, wy;
            quadrature_node(qy_count, qy, off_y, wy);
            const float pixel_y = static_cast<float>(oy) + off_y;
            // Sum each row separately to bound rounding at polar pixels
            // with thousands of quadrature nodes.
            float row[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int qx = 0; qx < qx_count; ++qx) {
                float off_x, wx;
                quadrature_node(qx_count, qx, off_x, wx);
                const float pixel_x = static_cast<float>(ox) + off_x;
                const auto source = detail::source_position<FusedProjection>(pixel_x, pixel_y, params);
                float sample[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float absolute_inside = 0.0f;
                float absolute_full = 0.0f;
                (void)lanczos3_sample(
                    src, params.src_width, params.src_height, channels,
                    source.x, source.y, sample, absolute_inside, absolute_full, panorama);
                for (int channel = 0; channel < channels; ++channel)
                    row[channel] = madd(sample[channel], wx, row[channel]);
            }
            for (int channel = 0; channel < channels; ++channel)
                result[channel] = madd(row[channel], wy, result[channel]);
        }

        const std::size_t output_index = pixel_index(ox, oy, params.dst_width);
        const std::size_t output_plane = pixel_index(0, params.dst_height, params.dst_width);
        for (int channel = 0; channel < channels; ++channel)
            dst[channel * output_plane + output_index] = result[channel];
    }

    template <bool FusedProjection = false, typename Lens>
    LFS_HOST_DEVICE LFS_FORCEINLINE void undistort_area_pixel(
        const float* src, float* dst, const int channels, const AreaFilterMode mode,
        const int ox, const int oy, const Lens& params) {
        const bool panorama = is_panorama(params);
        float span_x = 1.0f;
        float span_y = 1.0f;
        pixel_source_span<FusedProjection>(ox, oy, params, panorama, span_x, span_y);
        const int qx_count = quadrature_count_for_span(span_x);
        const int qy_count = quadrature_count_for_span(span_y);
        const float inv_qx = 1.0f / static_cast<float>(qx_count);
        const float inv_qy = 1.0f / static_cast<float>(qy_count);
        const double quadrature_weight = 1.0 / (static_cast<double>(qx_count) * static_cast<double>(qy_count));

        AreaAccumulator sum;
        for (int qy = 0; qy < qy_count; ++qy) {
            const float pixel_y = static_cast<float>(oy) + (static_cast<float>(qy) + 0.5f) * inv_qy;
            for (int qx = 0; qx < qx_count; ++qx) {
                const float pixel_x = static_cast<float>(ox) + (static_cast<float>(qx) + 0.5f) * inv_qx;
                const auto source = detail::source_position<FusedProjection>(pixel_x, pixel_y, params);
                accumulate_area_sample(src, params.src_width, params.src_height, channels, mode,
                                       source.x, source.y, quadrature_weight, panorama, sum);
            }
        }
        store_area_pixel(dst, pixel_index(ox, oy, params.dst_width),
                         pixel_index(0, params.dst_height, params.dst_width),
                         channels, mode, qx_count * qy_count, true, sum);
    }

} // namespace lfs::core::lens

#undef LFS_LENS_UNROLL
