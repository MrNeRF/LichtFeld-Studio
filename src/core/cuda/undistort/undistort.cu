/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera_distortion_layout.hpp"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "distortion_model.cuh"
#include "undistort.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <nvtx3/nvToolsExt.h>
#include <stdexcept>

namespace lfs::core {

    namespace {

        constexpr int BLOCK_DIM = 16;
        constexpr float PIXEL_CENTER_OFFSET = 0.5f;
        constexpr float NEWTON_EPSILON = 1e-6f;
        // CUDA fast tan rounds the nearest float below pi/2 to infinity.
        constexpr float MAX_FISHEYE_THETA = 1.570795f;
        constexpr int MAX_NEWTON_ITERATIONS = 20;
        constexpr float INVERSE_RESIDUAL_PIXELS = 5.0e-4f;
        // Float32 Newton stalls near 6e-4 px at 8k image scales; accepting up to 1e-2 px keeps
        // those pixels valid while the geometric error stays far below sampling resolution.
        constexpr float INVERSE_ACCEPT_PIXELS = 1.0e-2f;
        constexpr float INVERSE_JACOBIAN_STEP = 1.0e-4f;
        constexpr float INVERSE_MAX_STEP = 2.0f;
        constexpr float COLMAP_MIN_SCALE = 0.2f;
        constexpr float COLMAP_MAX_SCALE = 2.0f;
        constexpr int AREA_QUADRATURE = 8;
        // Bound on adaptive quadrature samples per axis (panorama poles and distorted corners).
        constexpr int MAX_ADAPTIVE_QUADRATURE = 64;
        constexpr int OUTPUT_TILE_ROWS = 256;
        constexpr float MIN_SIGNED_WEIGHT_RATIO = 1.0e-4f;
        constexpr float EVALUATION_MIN_COVERAGE = 0.999f;
        // Keeps 2D CUDA grid-Y <= 65,535, tiled loop increments overflow-free, and crop scaling within int.
        constexpr int MAX_UNDISTORT_EXTENT = 65535 * BLOCK_DIM;

        void validate_undistort_lens(const UndistortParams& params) {
            const auto finite_positive = [](const float value) {
                return value > 0.0f && std::isfinite(value);
            };
            const auto finite = [](const float value) {
                return std::isfinite(value);
            };
            if (!finite_positive(params.src_fx) || !finite_positive(params.src_fy) ||
                !finite_positive(params.dst_fx) || !finite_positive(params.dst_fy) ||
                !finite(params.src_cx) || !finite(params.src_cy) ||
                !finite(params.dst_cx) || !finite(params.dst_cy) ||
                params.src_width <= 0 || params.src_height <= 0 ||
                params.dst_width <= 0 || params.dst_height <= 0 ||
                params.src_width > MAX_UNDISTORT_EXTENT || params.src_height > MAX_UNDISTORT_EXTENT ||
                params.dst_width > MAX_UNDISTORT_EXTENT || params.dst_height > MAX_UNDISTORT_EXTENT) {
                throw std::invalid_argument("Invalid undistortion lens calibration");
            }
        }

        // Release builds drop the shape asserts, and the kernels hold at most four channels per pixel.
        // Plane offsets are 64-bit; both grids must stay within a byte-addressable float allocation.
        int validated_channels(const Tensor& input, const UndistortParams& params, const bool input_is_source) {
            const size_t rank = input.ndim();
            const size_t channels = rank == 3 ? input.shape()[0] : 1;
            const int width = input_is_source ? params.src_width : params.dst_width;
            const int height = input_is_source ? params.src_height : params.dst_height;
            constexpr size_t max_elements = static_cast<size_t>(PTRDIFF_MAX) / sizeof(float);
            const auto fits = [&](const int w, const int h) {
                return channels * static_cast<size_t>(w) <= max_elements / static_cast<size_t>(h);
            };
            if ((rank != 2 && rank != 3) || channels == 0 || channels > 4 ||
                input.shape()[rank - 2] != static_cast<size_t>(height) ||
                input.shape()[rank - 1] != static_cast<size_t>(width) ||
                !fits(params.src_width, params.src_height) || !fits(params.dst_width, params.dst_height))
                throw std::invalid_argument("Undistortion input does not match its calibration");
            return static_cast<int>(channels);
        }

        using detail::apply_distortion;
        using detail::thin_prism_fisheye_from_theta_point;

        using detail::source_position;

        __device__ bool remap_tap(int& x, int& y, bool& half, const int width, const int height, const bool panorama) {
            half = false;
            if (x >= 0 && x < width && y >= 0 && y < height)
                return true;
            if (!panorama)
                return false;
            while (y < 0 || y >= height) {
                y = y < 0 ? -1 - y : height - 1 - (y - height);
                if (width % 2) {
                    if (half)
                        ++x;
                    half = !half;
                }
                x += width / 2;
            }
            x %= width;
            if (x < 0)
                x += width;
            return true;
        }

        __device__ __forceinline__ size_t pixel_index(const int x, const int y, const int width) {
            return static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
        }

        __device__ __forceinline__ bool floor_coordinate_to_int(
            const float value, const int extent, int& result) {
            if (!isfinite(value))
                return false;
            const double rounded_down = floor(static_cast<double>(value));
            const int upper_bound = extent < INT_MAX - 1 ? extent + 1 : INT_MAX - 1;
            if (rounded_down <= static_cast<double>(INT_MIN))
                result = -2;
            else if (rounded_down >= static_cast<double>(INT_MAX))
                result = upper_bound;
            else
                result = static_cast<int>(rounded_down);
            return true;
        }

        __device__ float bilinear_sample_renormalized(
            const float* __restrict__ src,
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
                    bool half;
                    if (!remap_tap(x, y, half, width, height, panorama))
                        continue;
                    const float sample = half ? .5f * (src[pixel_index(x, y, stride)] + src[pixel_index((x + 1) % width, y, stride)])
                                              : src[pixel_index(x, y, stride)];
                    if (!isfinite(sample) || (positive_only && sample <= 0.0f))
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
            if (panorama) {
                int x = 0;
                int y = 0;
                if (!floor_coordinate_to_int(sx + 0.5f, width, x) ||
                    !floor_coordinate_to_int(sy + 0.5f, height, y))
                    return 0.0f;
                bool half;
                remap_tap(x, y, half, width, height, true);
                return half ? .5f * (src[pixel_index(x, y, stride)] + src[pixel_index((x + 1) % width, y, stride)])
                            : src[pixel_index(x, y, stride)];
            }
            int nearest_x = 0;
            int nearest_y = 0;
            if (!floor_coordinate_to_int(sx + 0.5f, width, nearest_x) ||
                !floor_coordinate_to_int(sy + 0.5f, height, nearest_y))
                return 0.0f;
            nearest_x = nearest_x < 0 ? 0 : (nearest_x >= width ? width - 1 : nearest_x);
            nearest_y = nearest_y < 0 ? 0 : (nearest_y >= height ? height - 1 : nearest_y);
            return src[pixel_index(nearest_x, nearest_y, stride)];
        }

        __device__ __forceinline__ void lanczos3_weights(const float frac, float w[6]) {
            if (frac < 1.0e-6f) {
                w[0] = 0.0f;
                w[1] = 0.0f;
                w[2] = 1.0f;
                w[3] = 0.0f;
                w[4] = 0.0f;
                w[5] = 0.0f;
                return;
            }
            if (frac >= 1.0f - 1.0e-6f) {
                w[0] = 0.0f;
                w[1] = 0.0f;
                w[2] = 0.0f;
                w[3] = 1.0f;
                w[4] = 0.0f;
                w[5] = 0.0f;
                return;
            }
            constexpr float PI_OVER_3 = 1.04719755119659774615f;
            constexpr float SQRT3_OVER_2 = 0.86602540378443864676f;
            constexpr float THREE_OVER_PI2 = 0.30396355092701331433f;

            // Exact trig identities for integer shifts k in {-2, -1, 0, 1, 2, 3}:
            // sin(pi*(f-k)) = (-1)^k * sin(pi*f), and sin(pi*f) = 3*s - 4*s^3 for s = sin(pi/3*f).
            float s, c;
            sincosf(PI_OVER_3 * frac, &s, &c);
            const float s_pi = s * (3.0f - 4.0f * s * s);
            const float scale = THREE_OVER_PI2 * s_pi;

            const float n0 = scale * (SQRT3_OVER_2 * c - 0.5f * s);
            const float n1 = scale * (-(SQRT3_OVER_2 * c + 0.5f * s));
            const float n2 = scale * s;

            const float d0 = frac + 2.0f;
            const float d1 = frac + 1.0f;
            const float d2 = frac;
            const float d3 = frac - 1.0f;
            const float d4 = frac - 2.0f;
            const float d5 = frac - 3.0f;

            w[0] = n0 / (d0 * d0);
            w[1] = n1 / (d1 * d1);
            w[2] = n2 / (d2 * d2);
            w[3] = n0 / (d3 * d3);
            w[4] = n1 / (d4 * d4);
            w[5] = n2 / (d5 * d5);
        }

        __device__ __forceinline__ int quadrature_count_for_span(const float span) {
            if (!isfinite(span) || span <= 1.15f)
                return 2; // 2-point Gauss-Legendre (exact to degree 3)
            if (span <= 2.25f)
                return 3; // 3-point Gauss-Legendre (exact to degree 5)
            if (span >= static_cast<float>(MAX_ADAPTIVE_QUADRATURE))
                return MAX_ADAPTIVE_QUADRATURE;
            const int rounded_up = static_cast<int>(ceilf(span));
            return rounded_up < 4 ? 4 : rounded_up;
        }

        __device__ __forceinline__ void quadrature_node(
            const int q, const int idx, float& pos, float& weight) {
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

        __device__ __forceinline__ void pixel_source_span(
            const int ox, const int oy, const UndistortParams& params, const bool panorama,
            float& span_x, float& span_y) {
            const float fx = static_cast<float>(ox);
            const float fy = static_cast<float>(oy);
            const float2 s_l = source_position(fx, fy + 0.5f, params);
            const float2 s_r = source_position(fx + 1.0f, fy + 0.5f, params);
            const float2 s_t = source_position(fx + 0.5f, fy, params);
            const float2 s_b = source_position(fx + 0.5f, fy + 1.0f, params);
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
            span_x = hypotf(dxx, dxy);
            span_y = hypotf(dyx, dyy);
            if (panorama) {
                // Near a panorama pole a face pixel spans 1 / cos(latitude) columns even if
                // edge midpoints straddle the pole; keep the exact latitude floor on longitude.
                const float nx = (fx + 0.5f - params.dst_cx) / params.dst_fx;
                const float ny = (fy + 0.5f - params.dst_cy) / params.dst_fy;
                const auto* r = params.view_rotation;
                const float x = r[0] * nx + r[1] * ny + r[2];
                const float y = r[3] * nx + r[4] * ny + r[5];
                const float z = r[6] * nx + r[7] * ny + r[8];
                const float cos_latitude = hypotf(x, z) / sqrtf(x * x + y * y + z * z);
                const float columns = fmaxf(params.src_fx / params.dst_fx, params.src_fy / params.dst_fy) /
                                      fmaxf(cos_latitude, 1.0f / MAX_ADAPTIVE_QUADRATURE);
                span_x = fmaxf(span_x, columns);
                if (cos_latitude < 0.25f)
                    span_y = fmaxf(span_y, columns);
            }
        }

        __device__ __forceinline__ bool lanczos3_sample(
            const float* __restrict__ src,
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

            const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
            if (base_x >= 2 && base_x + 3 < width && base_y >= 2 && base_y + 3 < height) {
                float sum_wx = 0.0f;
                float sum_wy = 0.0f;
                float abs_wx = 0.0f;
                float abs_wy = 0.0f;
#pragma unroll
                for (int i = 0; i < 6; ++i) {
                    sum_wx += weights_x[i];
                    sum_wy += weights_y[i];
                    abs_wx += fabsf(weights_x[i]);
                    abs_wy += fabsf(weights_y[i]);
                }
                const float signed_inside = sum_wx * sum_wy;
                const float abs_total = abs_wx * abs_wy;
                absolute_inside = abs_total;
                absolute_full = abs_total;

                if (fabsf(signed_inside) > MIN_SIGNED_WEIGHT_RATIO * abs_total) {
                    const float inv_wx = 1.0f / sum_wx;
                    const float inv_wy = 1.0f / sum_wy;
#pragma unroll
                    for (int i = 0; i < 6; ++i) {
                        weights_x[i] *= inv_wx;
                        weights_y[i] *= inv_wy;
                    }
                    const int start_x = base_x - 2;
                    const int start_y = base_y - 2;
                    if (channels == 3) {
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
                        const float* __restrict__ p0 = src + pixel_index(start_x, start_y, width);
                        const float* __restrict__ p1 = p0 + plane;
                        const float* __restrict__ p2 = p1 + plane;
#pragma unroll
                        for (int j = 0; j < 6; ++j) {
                            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
#pragma unroll
                            for (int i = 0; i < 6; ++i) {
                                const float wx = weights_x[i];
                                r0 = fmaf(wx, __ldg(p0 + i), r0);
                                r1 = fmaf(wx, __ldg(p1 + i), r1);
                                r2 = fmaf(wx, __ldg(p2 + i), r2);
                            }
                            const float wy = weights_y[j];
                            acc0 = fmaf(wy, r0, acc0);
                            acc1 = fmaf(wy, r1, acc1);
                            acc2 = fmaf(wy, r2, acc2);
                            p0 += width;
                            p1 += width;
                            p2 += width;
                        }
                        values[0] = acc0;
                        values[1] = acc1;
                        values[2] = acc2;
                        return true;
                    }
                    if (channels == 1) {
                        float acc0 = 0.0f;
                        const float* __restrict__ p0 = src + pixel_index(start_x, start_y, width);
#pragma unroll
                        for (int j = 0; j < 6; ++j) {
                            float r0 = 0.0f;
#pragma unroll
                            for (int i = 0; i < 6; ++i) {
                                r0 = fmaf(weights_x[i], __ldg(p0 + i), r0);
                            }
                            acc0 = fmaf(weights_y[j], r0, acc0);
                            p0 += width;
                        }
                        values[0] = acc0;
                        return true;
                    }
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int j = 0; j < 6; ++j) {
                        float row_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const size_t row_base = pixel_index(start_x, start_y + j, width);
#pragma unroll
                        for (int i = 0; i < 6; ++i) {
                            const float wx = weights_x[i];
                            const size_t idx = row_base + i;
                            for (int channel = 0; channel < channels; ++channel)
                                row_acc[channel] = fmaf(wx, __ldg(src + channel * plane + idx), row_acc[channel]);
                        }
                        const float wy = weights_y[j];
                        for (int channel = 0; channel < channels; ++channel)
                            acc[channel] = fmaf(wy, row_acc[channel], acc[channel]);
                    }
                    for (int channel = 0; channel < channels; ++channel)
                        values[channel] = acc[channel];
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
                    absolute_full += fabsf(weight);
                    bool half;
                    if (!remap_tap(x, y, half, width, height, panorama))
                        continue;
                    signed_inside += weight;
                    absolute_inside += fabsf(weight);
                    const size_t index = pixel_index(x, y, width);
                    for (int channel = 0; channel < channels; ++channel) {
                        const auto* data = src + channel * plane;
                        const float sample = half ? .5f * (data[index] + data[pixel_index((x + 1) % width, y, width)]) : data[index];
                        weighted[channel] += sample * weight;
                    }
                }
            }

            if (fabsf(signed_inside) > MIN_SIGNED_WEIGHT_RATIO * absolute_inside) {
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

        __global__ void __launch_bounds__(BLOCK_DIM* BLOCK_DIM)
            undistort_image_kernel(
                const float* __restrict__ src,
                float* __restrict__ dst,
                const int channels,
                const int output_y_offset,
                const UndistortParams params) {
            const int ox = blockIdx.x * BLOCK_DIM + threadIdx.x;
            const int oy = output_y_offset + blockIdx.y * BLOCK_DIM + threadIdx.y;
            if (ox >= params.dst_width || oy >= params.dst_height)
                return;

            const bool panorama = params.model_type == CameraModelType::EQUIRECTANGULAR;
            float span_x = 1.0f;
            float span_y = 1.0f;
            pixel_source_span(ox, oy, params, panorama, span_x, span_y);
            const int qx_count = quadrature_count_for_span(span_x);
            const int qy_count = quadrature_count_for_span(span_y);

            float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int qy = 0; qy < qy_count; ++qy) {
                float off_y, wy;
                quadrature_node(qy_count, qy, off_y, wy);
                const float pixel_y = static_cast<float>(oy) + off_y;
                // Sum each row separately to bound rounding at polar pixels
                // with thousands of quadrature nodes.
                float row[4]{};
                for (int qx = 0; qx < qx_count; ++qx) {
                    float off_x, wx;
                    quadrature_node(qx_count, qx, off_x, wx);
                    const float pixel_x = static_cast<float>(ox) + off_x;
                    const float2 source = source_position(pixel_x, pixel_y, params);
                    float sample[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float absolute_inside = 0.0f;
                    float absolute_full = 0.0f;
                    (void)lanczos3_sample(
                        src, params.src_width, params.src_height, channels,
                        source.x, source.y, sample, absolute_inside, absolute_full, panorama);
                    for (int channel = 0; channel < channels; ++channel)
                        row[channel] = fmaf(sample[channel], wx, row[channel]);
                }
                for (int channel = 0; channel < channels; ++channel)
                    result[channel] = fmaf(row[channel], wy, result[channel]);
            }

            const size_t output_index = pixel_index(ox, oy, params.dst_width);
            const size_t output_plane = static_cast<size_t>(params.dst_width) * static_cast<size_t>(params.dst_height);
            for (int channel = 0; channel < channels; ++channel)
                dst[channel * output_plane + output_index] = result[channel];
        }

        struct RadialBranch {
            float bound;
            float maximum;
        };

        __device__ void radial_mapping(const float r, const UndistortParams& params,
                                       float& value, float& derivative, float& denominator) {
            const auto* k = params.distortion;
            const bool fisheye = params.model_type != CameraModelType::PINHOLE;
            const float s = r * r;
            const float k1 = params.num_distortion > 0 ? k[0] : 0.0f;
            const float k2 = params.num_distortion > 1 ? k[1] : 0.0f;
            const float k3 = params.num_distortion > 2 ? k[2] : 0.0f;
            const float k4 = fisheye && params.num_distortion > 3 ? k[3] : 0.0f;
            const float numerator = 1.0f + s * (k1 + s * (k2 + s * (k3 + s * k4)));
            const float dn = k1 + s * (2.0f * k2 + s * (3.0f * k3 + s * 4.0f * k4));
            const bool rational = !fisheye && params.num_distortion >= 6;
            denominator = rational ? 1.0f + s * (k[3] + s * (k[4] + s * k[5])) : 1.0f;
            const float dd = rational ? k[3] + s * (2.0f * k[4] + s * 3.0f * k[5]) : 0.0f;
            const float radial = numerator / denominator;
            value = r * radial;
            derivative = radial + 2.0f * s * (dn - radial * dd) / denominator;
        }

        __device__ RadialBranch radial_branch(const UndistortParams& params) {
            constexpr int SAMPLES = 1024;
            constexpr int THREADS = BLOCK_DIM * BLOCK_DIM;
            __shared__ int first[THREADS];
            __shared__ RadialBranch branch;
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const bool fisheye = params.model_type != CameraModelType::PINHOLE;
            int crossing = SAMPLES + 1;
            // Scanning atan(r) covers pinhole radii without a lens-specific cutoff.
            for (int i = tid + 1; i <= SAMPLES; i += THREADS) {
                const float angle = MAX_FISHEYE_THETA * (static_cast<float>(i) / SAMPLES);
                const float r = fisheye ? angle : tanf(angle);
                float value, derivative, denominator;
                radial_mapping(r, params, value, derivative, denominator);
                if (derivative <= 0.0f || denominator <= 0.0f)
                    crossing = min(crossing, i);
            }
            first[tid] = crossing;
            __syncthreads();
            for (int stride = THREADS / 2; stride > 0; stride /= 2) {
                if (tid < stride)
                    first[tid] = min(first[tid], first[tid + stride]);
                __syncthreads();
            }
            if (tid == 0) {
                branch.bound = fisheye ? MAX_FISHEYE_THETA : INFINITY;
                branch.maximum = INFINITY;
                if (first[0] <= SAMPLES) {
                    float lo = MAX_FISHEYE_THETA * (static_cast<float>(first[0] - 1) / SAMPLES);
                    float hi = MAX_FISHEYE_THETA * (static_cast<float>(first[0]) / SAMPLES);
                    for (int i = 0; i < 24; ++i) {
                        const float mid = 0.5f * (lo + hi);
                        float value, derivative, denominator;
                        radial_mapping(fisheye ? mid : tanf(mid), params, value, derivative, denominator);
                        if (derivative > 0.0f && denominator > 0.0f)
                            lo = mid;
                        else
                            hi = mid;
                    }
                    branch.bound = fisheye ? lo : tanf(lo);
                }
                if (isfinite(branch.bound)) {
                    float derivative, denominator;
                    radial_mapping(branch.bound, params, branch.maximum, derivative, denominator);
                }
            }
            __syncthreads();
            return branch;
        }

        __device__ bool inverse_distortion(
            const float xd, const float yd, const UndistortParams& params, const RadialBranch branch,
            float& ux, float& uy) {
            const bool fisheye = params.model_type != CameraModelType::PINHOLE;
            const bool prism = params.model_type == CameraModelType::THIN_PRISM_FISHEYE;
            const int offset = params.num_distortion >= 6 ? 6 : 3;
            bool coupled = !fisheye &&
                           ((params.num_distortion > offset && params.distortion[offset] != 0.0f) ||
                            (params.num_distortion > offset + 1 && params.distortion[offset + 1] != 0.0f));
            if (prism) {
                for (int i = 4; i < params.num_distortion; ++i)
                    coupled |= params.distortion[i] != 0.0f;
            }
            const float rd = sqrtf(xd * xd + yd * yd);
            if (!isfinite(rd) || (!coupled && rd >= branch.maximum))
                return false;
            if (rd < 1e-8f) {
                ux = xd;
                uy = yd;
                return true;
            }
            const float px = params.src_fx * xd;
            const float py = params.src_fy * yd;
            const float pixel_scale = sqrtf(px * px + py * py) / rd;
            float lo = 0.0f;
            float hi = branch.bound;
            if (!isfinite(hi)) {
                hi = fmaxf(1.0f, 2.0f * rd);
                for (int i = 0; i < 32; ++i) {
                    float value, derivative, denominator;
                    radial_mapping(hi, params, value, derivative, denominator);
                    if (value >= rd)
                        break;
                    hi *= 2.0f;
                }
            }
            float r = isfinite(branch.maximum) ? rd * (branch.bound / branch.maximum) : rd;
            r = fminf(r, hi);
            if (rd >= branch.maximum) {
                r = nextafterf(branch.bound, 0.0f);
            } else {
                float previous_error_px = INFINITY;
                for (int i = 0; i < 40; ++i) {
                    float value, derivative, denominator;
                    radial_mapping(r, params, value, derivative, denominator);
                    const float residual = value - rd;
                    const float error_px = fabsf(residual) * pixel_scale;
                    if (error_px <= INVERSE_RESIDUAL_PIXELS ||
                        (error_px <= INVERSE_ACCEPT_PIXELS && error_px >= previous_error_px))
                        break;
                    previous_error_px = error_px;
                    if (residual < 0.0f)
                        lo = r;
                    else
                        hi = r;
                    const float next = r - residual / derivative;
                    r = next > lo && next < hi ? next : 0.5f * (lo + hi);
                }
            }
            if (!coupled) {
                float value, derivative, denominator;
                radial_mapping(r, params, value, derivative, denominator);
                if (!(r < branch.bound) || !isfinite(value) ||
                    fabsf(value - rd) * pixel_scale > INVERSE_ACCEPT_PIXELS)
                    return false;
                const float scale = (fisheye ? tanf(r) : r) / rd;
                ux = xd * scale;
                uy = yd * scale;
                return isfinite(ux) && isfinite(uy);
            }
            ux = xd * r / rd;
            uy = yd * r / rd;

            // Coupled roots must converge in pixels inside the first radial branch with det J > 0.
            // Prism refinement stays in theta coordinates so a horizon seed does not overflow tan(theta).
            const auto forward = [&](const float x, const float y, float& dx, float& dy) {
                if (prism)
                    thin_prism_fisheye_from_theta_point(x, y, params.distortion, params.num_distortion, dx, dy);
                else
                    apply_distortion(x, y, params.model_type, params.distortion, params.num_distortion, dx, dy);
            };
            float previous_error_px = INFINITY;
            for (int iter = 0; iter <= MAX_NEWTON_ITERATIONS; ++iter) {
                float eval_x, eval_y;
                forward(ux, uy, eval_x, eval_y);
                const float rx = eval_x - xd;
                const float ry = eval_y - yd;
                const float error_px = hypotf(rx * params.src_fx, ry * params.src_fy);
                if (!isfinite(error_px))
                    return false;
                float xp_x, xp_y, xm_x, xm_y;
                float yp_x, yp_y, ym_x, ym_y;
                forward(ux + INVERSE_JACOBIAN_STEP, uy, xp_x, xp_y);
                forward(ux - INVERSE_JACOBIAN_STEP, uy, xm_x, xm_y);
                forward(ux, uy + INVERSE_JACOBIAN_STEP, yp_x, yp_y);
                forward(ux, uy - INVERSE_JACOBIAN_STEP, ym_x, ym_y);
                const float inverse_step = 0.5f / INVERSE_JACOBIAN_STEP;
                const float j00 = (xp_x - xm_x) * inverse_step;
                const float j10 = (xp_y - xm_y) * inverse_step;
                const float j01 = (yp_x - ym_x) * inverse_step;
                const float j11 = (yp_y - ym_y) * inverse_step;
                const float det = j00 * j11 - j01 * j10;
                if (!isfinite(det) || fabsf(det) < NEWTON_EPSILON)
                    return false;
                const bool stalled = error_px <= INVERSE_ACCEPT_PIXELS && error_px >= previous_error_px;
                if (error_px <= INVERSE_RESIDUAL_PIXELS || stalled || iter == MAX_NEWTON_ITERATIONS) {
                    const float radius = hypotf(ux, uy);
                    if (error_px > INVERSE_ACCEPT_PIXELS || det <= 0.0f || !(radius < branch.bound))
                        return false;
                    if (prism && radius > 1e-8f) {
                        const float scale = tanf(radius) / radius;
                        ux *= scale;
                        uy *= scale;
                    }
                    return isfinite(ux) && isfinite(uy);
                }
                previous_error_px = error_px;
                float step_x = (j11 * rx - j01 * ry) / det;
                float step_y = (-j10 * rx + j00 * ry) / det;
                if (!isfinite(step_x) || !isfinite(step_y))
                    return false;
                const float step_length = fmaxf(fabsf(step_x), fabsf(step_y));
                if (step_length > INVERSE_MAX_STEP) {
                    step_x *= INVERSE_MAX_STEP / step_length;
                    step_y *= INVERSE_MAX_STEP / step_length;
                }
                ux -= step_x;
                uy -= step_y;
            }
            return false;
        }

        // Parameter memory avoids a private calibration copy when the inverse takes its address.
        __global__ void compute_undistort_crop(const __grid_constant__ UndistortParams params, const float blank_pixels, int* dimensions) {
            constexpr int THREADS = BLOCK_DIM * BLOCK_DIM;
            __shared__ float bounds[8][THREADS];
            const auto branch = radial_branch(params);
            const float radius = params.model_type == CameraModelType::PINHOLE ? branch.bound : tanf(branch.bound);
            const int tid = threadIdx.x;
            float low[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
            float high[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (int edge = 0; edge < 4; ++edge) {
                const int length = edge < 2 ? params.src_height : params.src_width;
                for (int i = tid; i < length; i += THREADS) {
                    const float px = edge < 2 ? (edge == 0 ? 0.5f : params.src_width - 0.5f) : i + 0.5f;
                    const float py = edge >= 2 ? (edge == 2 ? 0.5f : params.src_height - 0.5f) : i + 0.5f;
                    const float xd = (px - params.src_cx) / params.src_fx;
                    const float yd = (py - params.src_cy) / params.src_fy;
                    float ux, uy;
                    if (!inverse_distortion(xd, yd, params, branch, ux, uy)) {
                        const float rd = hypotf(xd, yd);
                        if (!isfinite(radius) || rd <= 0.0f)
                            continue;
                        ux = xd * radius / rd;
                        uy = yd * radius / rd;
                    }
                    const float value = edge < 2 ? params.src_fx * ux : params.src_fy * uy;
                    low[edge] = fminf(low[edge], value);
                    high[edge] = fmaxf(high[edge], value);
                }
                bounds[2 * edge][tid] = low[edge];
                bounds[2 * edge + 1][tid] = high[edge];
            }
            __syncthreads();
            for (int stride = THREADS / 2; stride > 0; stride /= 2) {
                if (tid < stride) {
                    for (int edge = 0; edge < 4; ++edge) {
                        bounds[2 * edge][tid] = fminf(bounds[2 * edge][tid], bounds[2 * edge][tid + stride]);
                        bounds[2 * edge + 1][tid] = fmaxf(bounds[2 * edge + 1][tid], bounds[2 * edge + 1][tid + stride]);
                    }
                }
                __syncthreads();
            }
            if (tid != 0)
                return;
            float scale[2];
            for (int axis = 0; axis < 2; ++axis) {
                const float center = axis == 0 ? params.src_cx : params.src_cy;
                const float size = axis == 0 ? params.src_width : params.src_height;
                const int e = 4 * axis;
                const float outer = fminf(center / -bounds[e][0], (size - 0.5f - center) / bounds[e + 3][0]);
                const float inner = fmaxf(center / -bounds[e + 1][0], (size - 0.5f - center) / bounds[e + 2][0]);
                const float blended = outer * blank_pixels + inner * (1.0f - blank_pixels);
                if (!isfinite(blended) || blended <= 0.0f) {
                    dimensions[0] = dimensions[1] = 0;
                    return;
                }
                scale[axis] = fminf(COLMAP_MAX_SCALE, fmaxf(COLMAP_MIN_SCALE, 1.0f / blended));
            }
            const float corner = hypotf(
                fmaxf(params.src_cx, params.src_width - params.src_cx) * scale[0] / params.src_fx,
                fmaxf(params.src_cy, params.src_height - params.src_cy) * scale[1] / params.src_fy);
            if (corner >= radius) {
                const float shrink = nextafterf(radius, 0.0f) / corner;
                scale[0] *= shrink;
                scale[1] *= shrink;
            }
            if (scale[0] < COLMAP_MIN_SCALE || scale[1] < COLMAP_MIN_SCALE) {
                dimensions[0] = dimensions[1] = 0;
                return;
            }
            const double scaled_w = static_cast<double>(params.src_width) * static_cast<double>(scale[0]);
            const double scaled_h = static_cast<double>(params.src_height) * static_cast<double>(scale[1]);
            if (!isfinite(scaled_w) || !isfinite(scaled_h) ||
                scaled_w > static_cast<double>(MAX_UNDISTORT_EXTENT) ||
                scaled_h > static_cast<double>(MAX_UNDISTORT_EXTENT)) {
                dimensions[0] = dimensions[1] = 0;
                return;
            }
            dimensions[0] = max(1, static_cast<int>(scaled_w));
            dimensions[1] = max(1, static_cast<int>(scaled_h));
        }

        __global__ void __launch_bounds__(BLOCK_DIM* BLOCK_DIM)
            distort_image_to_source_kernel(
                const float* __restrict__ src,
                float* __restrict__ dst,
                uint8_t* __restrict__ validity,
                const int channels,
                const int output_y_offset,
                const __grid_constant__ UndistortParams params) {
            const auto branch = radial_branch(params);
            const int ox = blockIdx.x * BLOCK_DIM + threadIdx.x;
            const int oy = output_y_offset + blockIdx.y * BLOCK_DIM + threadIdx.y;
            if (ox >= params.src_width || oy >= params.src_height)
                return;

            float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float absolute_inside_sum = 0.0f;
            float absolute_full_sum = 0.0f;
            bool converged = true;
            for (int qy = 0; qy < AREA_QUADRATURE && converged; ++qy) {
                const float pixel_y = static_cast<float>(oy) +
                                      (static_cast<float>(qy) + 0.5f) / AREA_QUADRATURE;
                for (int qx = 0; qx < AREA_QUADRATURE; ++qx) {
                    const float pixel_x = static_cast<float>(ox) +
                                          (static_cast<float>(qx) + 0.5f) / AREA_QUADRATURE;
                    const float xd = (pixel_x - params.src_cx) / params.src_fx;
                    const float yd = (pixel_y - params.src_cy) / params.src_fy;
                    float ux, uy;
                    if (!inverse_distortion(xd, yd, params, branch, ux, uy)) {
                        converged = false;
                        break;
                    }
                    const float sx = ux * params.dst_fx + params.dst_cx - PIXEL_CENTER_OFFSET;
                    const float sy = uy * params.dst_fy + params.dst_cy - PIXEL_CENTER_OFFSET;
                    if (!isfinite(sx) || !isfinite(sy)) {
                        converged = false;
                        break;
                    }
                    float sample[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float absolute_inside = 0.0f;
                    float absolute_full = 0.0f;
                    if (!lanczos3_sample(
                            src, params.dst_width, params.dst_height, channels,
                            sx, sy, sample, absolute_inside, absolute_full)) {
                        converged = false;
                        break;
                    }
                    absolute_inside_sum += absolute_inside;
                    absolute_full_sum += absolute_full;
                    for (int channel = 0; channel < channels; ++channel)
                        result[channel] += sample[channel];
                }
            }

            const size_t output_index = pixel_index(ox, oy, params.src_width);
            const size_t output_plane = static_cast<size_t>(params.src_width) * static_cast<size_t>(params.src_height);
            const float coverage = absolute_full_sum > 0.0f
                                       ? absolute_inside_sum / absolute_full_sum
                                       : 0.0f;
            if (!converged || coverage < EVALUATION_MIN_COVERAGE) {
                validity[output_index] = 0;
                for (int channel = 0; channel < channels; ++channel)
                    dst[channel * output_plane + output_index] = 0.0f;
                return;
            }

            validity[output_index] = 1;
            constexpr float inverse_samples = 1.0f / (AREA_QUADRATURE * AREA_QUADRATURE);
            for (int channel = 0; channel < channels; ++channel)
                dst[channel * output_plane + output_index] = result[channel] * inverse_samples;
        }

        enum class AreaFilterMode : int {
            NONNEGATIVE,
            THREE_CLASS,
            DEPTH,
            NORMAL
        };

        __device__ __forceinline__ bool valid_normal_vec(const float nx, const float ny, const float nz) {
            return isfinite(nx) && isfinite(ny) && isfinite(nz) &&
                   (nx * nx + ny * ny + nz * nz) >= 0.25f;
        }

        __device__ __forceinline__ bool sample_valid_normal(
            const float* __restrict__ src,
            const int width, const int height, const size_t input_plane,
            const float sx, const float sy, const bool panorama, float out[3]) {
            const float* __restrict__ p0 = src;
            const float* __restrict__ p1 = src + input_plane;
            const float* __restrict__ p2 = src + 2 * input_plane;
            const auto fetch = [&](const int x, const int y, const bool half, float& nx, float& ny, float& nz) {
                const size_t idx = pixel_index(x, y, width);
                if (half) {
                    const size_t idx2 = pixel_index((x + 1) % width, y, width);
                    nx = 0.5f * (__ldg(p0 + idx) + __ldg(p0 + idx2));
                    ny = 0.5f * (__ldg(p1 + idx) + __ldg(p1 + idx2));
                    nz = 0.5f * (__ldg(p2 + idx) + __ldg(p2 + idx2));
                } else {
                    nx = __ldg(p0 + idx);
                    ny = __ldg(p1 + idx);
                    nz = __ldg(p2 + idx);
                }
            };

            // Nearest texel must be valid (mirrors resize_prior_kernel to prevent neutral-sky bleed).
            int nx_i = 0;
            int ny_i = 0;
            if (!floor_coordinate_to_int(sx + 0.5f, width, nx_i) ||
                !floor_coordinate_to_int(sy + 0.5f, height, ny_i))
                return false;
            bool nhalf = false;
            if (!remap_tap(nx_i, ny_i, nhalf, width, height, panorama))
                return false;
            float near_x = 0.0f, near_y = 0.0f, near_z = 0.0f;
            fetch(nx_i, ny_i, nhalf, near_x, near_y, near_z);
            if (!valid_normal_vec(near_x, near_y, near_z))
                return false;

            int x0 = 0;
            int y0 = 0;
            if (!floor_coordinate_to_int(sx, width, x0) ||
                !floor_coordinate_to_int(sy, height, y0))
                return false;
            const float fx = sx - static_cast<float>(x0);
            const float fy = sy - static_cast<float>(y0);
            float acc_x = 0.0f, acc_y = 0.0f, acc_z = 0.0f;
            float weight_sum = 0.0f;
            for (int dy = 0; dy < 2; ++dy) {
                const float wy = dy == 0 ? 1.0f - fy : fy;
                for (int dx = 0; dx < 2; ++dx) {
                    int x = x0 + dx;
                    int y = y0 + dy;
                    bool half = false;
                    if (!remap_tap(x, y, half, width, height, panorama))
                        continue;
                    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
                    fetch(x, y, half, vx, vy, vz);
                    if (!valid_normal_vec(vx, vy, vz))
                        continue;
                    const float w = (dx == 0 ? 1.0f - fx : fx) * wy;
                    acc_x += vx * w;
                    acc_y += vy * w;
                    acc_z += vz * w;
                    weight_sum += w;
                }
            }
            if (weight_sum <= 1.0e-8f)
                return false;
            const float inv_w = 1.0f / weight_sum;
            const float bx = acc_x * inv_w;
            const float by = acc_y * inv_w;
            const float bz = acc_z * inv_w;
            const float norm_sq = bx * bx + by * by + bz * bz;
            if (!isfinite(norm_sq) || norm_sq < 0.25f)
                return false;
            const float inv_n = rsqrtf(norm_sq);
            out[0] = bx * inv_n;
            out[1] = by * inv_n;
            out[2] = bz * inv_n;
            return true;
        }

        __device__ __forceinline__ bool accumulate_bilinear_multichannel(
            const float* __restrict__ src,
            const int width, const int height, const size_t input_plane,
            const int channels, const float sx, const float sy,
            const float qw, const bool panorama, float* result) {
            int x0 = 0;
            int y0 = 0;
            if (!floor_coordinate_to_int(sx, width, x0) ||
                !floor_coordinate_to_int(sy, height, y0))
                return false;
            if (x0 >= 0 && x0 < width - 1 && y0 >= 0 && y0 < height - 1) {
                const float fx = sx - static_cast<float>(x0);
                const float fy = sy - static_cast<float>(y0);
                const float w00 = (1.0f - fx) * (1.0f - fy);
                const float w10 = fx * (1.0f - fy);
                const float w01 = (1.0f - fx) * fy;
                const float w11 = fx * fy;
                const size_t idx00 = pixel_index(x0, y0, width);
                const size_t idx01 = idx00 + static_cast<size_t>(width);
                for (int channel = 0; channel < channels; ++channel) {
                    const float* __restrict__ plane = src + channel * input_plane;
                    const float s00 = __ldg(plane + idx00);
                    const float s10 = __ldg(plane + idx00 + 1);
                    const float s01 = __ldg(plane + idx01);
                    const float s11 = __ldg(plane + idx01 + 1);
                    if (isfinite(s00) && isfinite(s10) && isfinite(s01) && isfinite(s11)) {
                        const float val = fmaf(w00, s00, fmaf(w10, s10, fmaf(w01, s01, w11 * s11)));
                        result[channel] = fmaf(val, qw, result[channel]);
                    } else {
                        result[channel] = fmaf(
                            bilinear_sample_renormalized(plane, width, height, width, sx, sy, false, panorama),
                            qw, result[channel]);
                    }
                }
                return true;
            }
            for (int channel = 0; channel < channels; ++channel) {
                result[channel] = fmaf(
                    bilinear_sample_renormalized(
                        src + channel * input_plane, width, height, width, sx, sy, false, panorama),
                    qw, result[channel]);
            }
            return true;
        }

        __device__ __forceinline__ bool accumulate_three_class_tap(
            const float* __restrict__ src, const int width,
            const int x, const int y, const bool half,
            const double weight, double* class_mass) {
            if (!(weight > 0.0) || !isfinite(weight))
                return false;
            const size_t index = pixel_index(x, y, width);
            const int first_class = classify_three_class(__ldg(src + index));
            if (first_class < 0)
                return false;
            if (!half) {
                class_mass[first_class] += weight;
                return true;
            }
            const int second_class = classify_three_class(__ldg(src + pixel_index((x + 1) % width, y, width)));
            if (second_class < 0)
                return false;
            class_mass[first_class] += 0.5 * weight;
            class_mass[second_class] += 0.5 * weight;
            return true;
        }

        __device__ __forceinline__ bool add_normalized_three_class_sample(
            const double* sample_mass, const double quadrature_weight,
            double* class_mass) {
            const double sample_total = sample_mass[0] + sample_mass[1] + sample_mass[2];
            if (!(sample_total > 1.0e-8) || !isfinite(sample_total))
                return false;
            const double scale = quadrature_weight / sample_total;
            for (int sample_class = 0; sample_class < 3; ++sample_class)
                class_mass[sample_class] += sample_mass[sample_class] * scale;
            return true;
        }

        __device__ __forceinline__ bool accumulate_nearest_three_class(
            const float* __restrict__ src,
            const int width, const int height,
            const float sx, const float sy,
            const double quadrature_weight, const bool panorama,
            double* class_mass) {
            int x = 0;
            int y = 0;
            if (!floor_coordinate_to_int(sx + 0.5f, width, x) ||
                !floor_coordinate_to_int(sy + 0.5f, height, y))
                return false;
            bool half = false;
            if (panorama) {
                if (!remap_tap(x, y, half, width, height, true))
                    return false;
            } else {
                x = x < 0 ? 0 : (x >= width ? width - 1 : x);
                y = y < 0 ? 0 : (y >= height ? height - 1 : y);
            }
            double sample_mass[3] = {0.0, 0.0, 0.0};
            if (!accumulate_three_class_tap(src, width, x, y, half, 1.0, sample_mass))
                return false;
            return add_normalized_three_class_sample(sample_mass, quadrature_weight, class_mass);
        }

        __device__ __forceinline__ bool accumulate_bilinear_three_class(
            const float* __restrict__ src,
            const int width, const int height,
            const float sx, const float sy,
            const double quadrature_weight, const bool panorama,
            double* class_mass) {
            int x0 = 0;
            int y0 = 0;
            if (!floor_coordinate_to_int(sx, width, x0) ||
                !floor_coordinate_to_int(sy, height, y0))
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
                    if (!remap_tap(x, y, half, width, height, panorama))
                        continue;
                    const double wx = dx == 0 ? 1.0 - fx : fx;
                    accumulate_three_class_tap(
                        src, width, x, y, half, wx * wy, sample_mass);
                }
            }
            if (add_normalized_three_class_sample(sample_mass, quadrature_weight, class_mass))
                return true;
            return accumulate_nearest_three_class(
                src, width, height, sx, sy, quadrature_weight, panorama, class_mass);
        }

        __global__ void __launch_bounds__(BLOCK_DIM* BLOCK_DIM)
            undistort_area_kernel(
                const float* __restrict__ src,
                float* __restrict__ dst,
                const int channels,
                const AreaFilterMode mode,
                const int output_y_offset,
                const UndistortParams params) {
            const int ox = blockIdx.x * BLOCK_DIM + threadIdx.x;
            const int oy = output_y_offset + blockIdx.y * BLOCK_DIM + threadIdx.y;
            if (ox >= params.dst_width || oy >= params.dst_height)
                return;

            const bool panorama = params.model_type == CameraModelType::EQUIRECTANGULAR;
            float span_x = 1.0f;
            float span_y = 1.0f;
            pixel_source_span(ox, oy, params, panorama, span_x, span_y);
            const int qx_count = quadrature_count_for_span(span_x);
            const int qy_count = quadrature_count_for_span(span_y);

            float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            double class_mass[3] = {0.0, 0.0, 0.0};
            float valid_samples = 0.0f;
            const size_t input_plane = static_cast<size_t>(params.src_width) * static_cast<size_t>(params.src_height);
            const float inv_qx = 1.0f / static_cast<float>(qx_count);
            const float inv_qy = 1.0f / static_cast<float>(qy_count);
            const double quadrature_weight =
                1.0 / (static_cast<double>(qx_count) * static_cast<double>(qy_count));
            for (int qy = 0; qy < qy_count; ++qy) {
                const float pixel_y = static_cast<float>(oy) + (static_cast<float>(qy) + 0.5f) * inv_qy;
                for (int qx = 0; qx < qx_count; ++qx) {
                    const float pixel_x = static_cast<float>(ox) + (static_cast<float>(qx) + 0.5f) * inv_qx;
                    const float2 source = source_position(pixel_x, pixel_y, params);
                    if (mode == AreaFilterMode::THREE_CLASS) {
                        if (accumulate_bilinear_three_class(
                                src, params.src_width, params.src_height,
                                source.x, source.y, quadrature_weight, panorama, class_mass))
                            valid_samples += 1.0f;
                    } else if (mode == AreaFilterMode::DEPTH) {
                        const float sample = bilinear_sample_renormalized(
                            src, params.src_width, params.src_height, params.src_width,
                            source.x, source.y, true, panorama);
                        if (sample > 0.0f && isfinite(sample)) {
                            result[0] += sample;
                            valid_samples += 1.0f;
                        }
                    } else if (mode == AreaFilterMode::NORMAL) {
                        float sample_n[3];
                        if (sample_valid_normal(
                                src, params.src_width, params.src_height, input_plane,
                                source.x, source.y, panorama, sample_n)) {
                            result[0] += sample_n[0];
                            result[1] += sample_n[1];
                            result[2] += sample_n[2];
                            valid_samples += 1.0f;
                        }
                    } else {
                        if (accumulate_bilinear_multichannel(
                                src, params.src_width, params.src_height, input_plane,
                                channels, source.x, source.y, 1.0f, panorama, result))
                            valid_samples += 1.0f;
                    }
                }
            }

            const size_t output_index = pixel_index(ox, oy, params.dst_width);
            const size_t output_plane = static_cast<size_t>(params.dst_width) * static_cast<size_t>(params.dst_height);
            if (valid_samples <= 0.0f ||
                (mode == AreaFilterMode::NORMAL &&
                 2.0f * valid_samples < static_cast<float>(qx_count * qy_count))) {
                for (int channel = 0; channel < channels; ++channel)
                    dst[channel * output_plane + output_index] = 0.0f;
                return;
            }
            if (mode == AreaFilterMode::THREE_CLASS) {
                dst[output_index] = dominant_three_class(
                    class_mass[0], class_mass[1], class_mass[2]);
                return;
            }
            for (int channel = 0; channel < channels; ++channel)
                result[channel] /= valid_samples;
            if (mode == AreaFilterMode::NORMAL) {
                const float norm_sq = result[0] * result[0] + result[1] * result[1] +
                                      result[2] * result[2];
                if (norm_sq >= 0.25f && isfinite(norm_sq)) {
                    const float inv_norm = rsqrtf(norm_sq);
                    result[0] *= inv_norm;
                    result[1] *= inv_norm;
                    result[2] *= inv_norm;
                } else {
                    result[0] = result[1] = result[2] = 0.0f;
                }
            }
            for (int channel = 0; channel < channels; ++channel)
                dst[channel * output_plane + output_index] = result[channel];
        }

        __global__ void __launch_bounds__(BLOCK_DIM* BLOCK_DIM)
            distort_area_to_source_kernel(
                const float* __restrict__ src,
                float* __restrict__ dst,
                const int channels,
                const AreaFilterMode mode,
                const int output_y_offset,
                const __grid_constant__ UndistortParams params) {
            const auto branch = radial_branch(params);
            const int ox = blockIdx.x * BLOCK_DIM + threadIdx.x;
            const int oy = output_y_offset + blockIdx.y * BLOCK_DIM + threadIdx.y;
            if (ox >= params.src_width || oy >= params.src_height)
                return;

            float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float valid_samples = 0.0f;
            const size_t input_plane = static_cast<size_t>(params.dst_width) * static_cast<size_t>(params.dst_height);
            bool converged = true;
            for (int qy = 0; qy < AREA_QUADRATURE && converged; ++qy) {
                const float pixel_y = static_cast<float>(oy) +
                                      (static_cast<float>(qy) + 0.5f) / AREA_QUADRATURE;
                for (int qx = 0; qx < AREA_QUADRATURE; ++qx) {
                    const float pixel_x = static_cast<float>(ox) +
                                          (static_cast<float>(qx) + 0.5f) / AREA_QUADRATURE;
                    const float xd = (pixel_x - params.src_cx) / params.src_fx;
                    const float yd = (pixel_y - params.src_cy) / params.src_fy;
                    float ux, uy;
                    if (!inverse_distortion(xd, yd, params, branch, ux, uy)) {
                        converged = false;
                        break;
                    }
                    const float sx = ux * params.dst_fx + params.dst_cx - PIXEL_CENTER_OFFSET;
                    const float sy = uy * params.dst_fy + params.dst_cy - PIXEL_CENTER_OFFSET;
                    if (mode == AreaFilterMode::DEPTH) {
                        const float sample = bilinear_sample_renormalized(
                            src, params.dst_width, params.dst_height, params.dst_width,
                            sx, sy, true);
                        if (sample > 0.0f && isfinite(sample)) {
                            result[0] += sample;
                            valid_samples += 1.0f;
                        }
                    } else if (mode == AreaFilterMode::NORMAL) {
                        float sample_n[3];
                        if (sample_valid_normal(
                                src, params.dst_width, params.dst_height, input_plane,
                                sx, sy, false, sample_n)) {
                            result[0] += sample_n[0];
                            result[1] += sample_n[1];
                            result[2] += sample_n[2];
                            valid_samples += 1.0f;
                        }
                    } else {
                        accumulate_bilinear_multichannel(
                            src, params.dst_width, params.dst_height, input_plane,
                            channels, sx, sy, 1.0f, false, result);
                        valid_samples += 1.0f;
                    }
                }
            }

            const size_t output_index = pixel_index(ox, oy, params.src_width);
            const size_t output_plane = static_cast<size_t>(params.src_width) * static_cast<size_t>(params.src_height);
            if (!converged || valid_samples <= 0.0f ||
                (mode == AreaFilterMode::NORMAL &&
                 2.0f * valid_samples < static_cast<float>(AREA_QUADRATURE * AREA_QUADRATURE))) {
                for (int channel = 0; channel < channels; ++channel)
                    dst[channel * output_plane + output_index] = 0.0f;
                return;
            }
            for (int channel = 0; channel < channels; ++channel)
                result[channel] /= valid_samples;
            if (mode == AreaFilterMode::NORMAL) {
                const float norm_sq = result[0] * result[0] + result[1] * result[1] +
                                      result[2] * result[2];
                if (norm_sq >= 0.25f && isfinite(norm_sq)) {
                    const float inv_norm = rsqrtf(norm_sq);
                    result[0] *= inv_norm;
                    result[1] *= inv_norm;
                    result[2] *= inv_norm;
                } else {
                    result[0] = result[1] = result[2] = 0.0f;
                }
            }
            for (int channel = 0; channel < channels; ++channel)
                dst[channel * output_plane + output_index] = result[channel];
        }

        bool is_identity_resample(const UndistortParams& params) {
            if (params.model_type != CameraModelType::PINHOLE ||
                params.src_width != params.dst_width ||
                params.src_height != params.dst_height ||
                params.src_fx != params.dst_fx || params.src_fy != params.dst_fy ||
                params.src_cx != params.dst_cx || params.src_cy != params.dst_cy) {
                return false;
            }
            for (int i = 0; i < params.num_distortion; ++i) {
                if (params.distortion[i] != 0.0f)
                    return false;
            }
            return true;
        }

        __global__ void __launch_bounds__(BLOCK_DIM* BLOCK_DIM)
            inverse_distortion_sample_map_kernel(
                float2* __restrict__ samples,
                const __grid_constant__ UndistortParams params) {
            const auto branch = radial_branch(params);
            const int ox = blockIdx.x * BLOCK_DIM + threadIdx.x;
            const int oy = blockIdx.y * BLOCK_DIM + threadIdx.y;
            if (ox >= params.src_width || oy >= params.src_height)
                return;
            const float xd = (static_cast<float>(ox) + PIXEL_CENTER_OFFSET - params.src_cx) /
                             params.src_fx;
            const float yd = (static_cast<float>(oy) + PIXEL_CENTER_OFFSET - params.src_cy) /
                             params.src_fy;
            float ux, uy;
            if (!inverse_distortion(xd, yd, params, branch, ux, uy)) {
                ux = nanf("");
                uy = nanf("");
            }
            samples[pixel_index(ox, oy, params.src_width)] = make_float2(ux, uy);
        }

    } // anonymous namespace

    UndistortParams compute_undistort_params(
        float fx, float fy, float cx, float cy,
        int width, int height,
        const Tensor& radial, const Tensor& tangential,
        CameraModelType model, float blank_pixels) {

        UndistortParams params{};
        params.src_fx = fx;
        params.src_fy = fy;
        params.src_cx = cx;
        params.src_cy = cy;
        params.src_width = width;
        params.src_height = height;
        params.model_type = model;

        const auto coefficients = [](const Tensor& tensor) {
            std::vector<float> values;
            if (tensor.is_valid() && tensor.numel() > 0) {
                assert(tensor.ndim() == 1);
                auto cpu = tensor.cpu();
                auto acc = cpu.accessor<float, 1>();
                for (size_t i = 0; i < cpu.numel(); ++i)
                    values.push_back(acc(i));
            }
            return values;
        };
        const auto rad_vec = coefficients(radial);
        const auto tan_vec = coefficients(tangential);

        switch (model) {
        case CameraModelType::PINHOLE: {
            if (rad_vec.size() > 3 && rad_vec.size() != 6) {
                throw std::invalid_argument(
                    "Pinhole distortion requires at most three polynomial radial coefficients or six rational radial coefficients");
            }
            if (!tan_vec.empty() && tan_vec.size() != 2) {
                throw std::invalid_argument(
                    "Pinhole distortion supports exactly two tangential coefficients");
            }
            break;
        }

        case CameraModelType::FISHEYE:
            if (rad_vec.size() > 4) {
                throw std::invalid_argument(
                    "Fisheye distortion supports at most four radial coefficients");
            }
            if (std::any_of(tan_vec.begin(), tan_vec.end(), [](const float value) {
                    return value != 0.0f;
                })) {
                throw std::invalid_argument(
                    "Fisheye distortion does not support tangential coefficients");
            }
            break;

        case CameraModelType::THIN_PRISM_FISHEYE: {
            if (rad_vec.size() > 4 || tan_vec.size() > 6) {
                throw std::invalid_argument(
                    "Thin prism fisheye distortion supports four radial and six tangential or prism coefficients");
            }
            break;
        }

        default:
            if (!rad_vec.empty() || !tan_vec.empty()) {
                throw std::invalid_argument(
                    "Distortion coefficients are unsupported by this camera model");
            }
            break;
        }

        params.num_distortion = packCameraDistortion(model, rad_vec, tan_vec, std::span(params.distortion));

        params.dst_fx = fx;
        params.dst_fy = fy;
        params.dst_cx = cx;
        params.dst_cy = cy;
        params.dst_width = width;
        params.dst_height = height;

        if (width <= 0 || height <= 0 ||
            width > MAX_UNDISTORT_EXTENT || height > MAX_UNDISTORT_EXTENT ||
            !(fx > 0.0f && std::isfinite(fx)) ||
            !(fy > 0.0f && std::isfinite(fy)) ||
            !std::isfinite(cx) || !std::isfinite(cy)) {
            params.crop_solve_failed = true;
            return params;
        }

        if (is_identity_resample(params)) {
            return params;
        }
        auto dimensions = Tensor::empty({2}, Device::CUDA, DataType::Int32);
        compute_undistort_crop<<<1, BLOCK_DIM * BLOCK_DIM, 0, dimensions.stream()>>>(
            params, blank_pixels, dimensions.ptr<int>());
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "Undistort crop kernel launch");
        const auto result = dimensions.cpu();
        const int* size = result.ptr<int>();
        if (size[0] <= 0 || size[1] <= 0) {
            params.crop_solve_failed = true;
            return params;
        }
        params.dst_width = size[0];
        params.dst_height = size[1];
        params.dst_cx = cx * static_cast<float>(params.dst_width) / static_cast<float>(width);
        params.dst_cy = cy * static_cast<float>(params.dst_height) / static_cast<float>(height);

        LOG_DEBUG("Undistort: %dx%d -> %dx%d, fx=%.1f->%.1f, fy=%.1f->%.1f",
                  width, height, params.dst_width, params.dst_height,
                  fx, params.dst_fx, fy, params.dst_fy);

        return params;
    }

    UndistortGrid compute_undistort_grid(
        const UndistortParams& params, const int resize_factor, const int max_width) {
        assert(params.dst_width > 0 && params.dst_height > 0);
        const float resize_scale = 1.0f / static_cast<float>(std::max(1, resize_factor));
        const int largest_crop_dimension = std::max(params.dst_width, params.dst_height);
        const float width_scale = max_width > 0
                                      ? static_cast<float>(max_width) /
                                            static_cast<float>(largest_crop_dimension)
                                      : 1.0f;
        const float scale = std::min({1.0f, resize_scale, width_scale});
        const int width = std::max(
            1, static_cast<int>(std::lround(static_cast<double>(params.dst_width) * scale)));
        const int height = std::max(
            1, static_cast<int>(std::lround(static_cast<double>(params.dst_height) * scale)));
        return {
            .width = width,
            .height = height,
            .scale_x = static_cast<float>(width) / static_cast<float>(params.dst_width),
            .scale_y = static_cast<float>(height) / static_cast<float>(params.dst_height)};
    }

    UndistortParams prepare_undistort_params(
        const UndistortParams& params,
        const int actual_src_width,
        const int actual_src_height,
        const int resize_factor,
        const int max_width) {
        validate_undistort_lens(params);
        if (actual_src_width <= 0 || actual_src_height <= 0)
            throw std::invalid_argument("Invalid undistortion source dimensions");
        const auto grid = compute_undistort_grid(params, resize_factor, max_width);
        assert(grid.width > 0 && grid.height > 0);
        UndistortParams scaled = params;
        const float src_scale_x = static_cast<float>(actual_src_width) /
                                  static_cast<float>(params.src_width);
        const float src_scale_y = static_cast<float>(actual_src_height) /
                                  static_cast<float>(params.src_height);
        scaled.src_fx = params.src_fx * src_scale_x;
        scaled.src_fy = params.src_fy * src_scale_y;
        scaled.src_cx = params.src_cx * src_scale_x;
        scaled.src_cy = params.src_cy * src_scale_y;
        scaled.src_width = actual_src_width;
        scaled.src_height = actual_src_height;
        scaled.dst_fx = params.dst_fx * grid.scale_x;
        scaled.dst_fy = params.dst_fy * grid.scale_y;
        scaled.dst_cx = params.dst_cx * grid.scale_x;
        scaled.dst_cy = params.dst_cy * grid.scale_y;
        scaled.dst_width = grid.width;
        scaled.dst_height = grid.height;
        return scaled;
    }

    Tensor undistort_image(
        const Tensor& src, const UndistortParams& params, cudaStream_t stream) {
        validate_undistort_lens(params);
        assert(src.is_valid());
        assert(src.ndim() == 3);
        assert(src.device() == Device::CUDA);
        assert(src.dtype() == DataType::Float32);
        const CUDAStreamGuard stream_guard(stream);
        const auto input = src.contiguous();
        input.sync_to_stream(stream);
        const int channels = validated_channels(input, params, true);
        if (is_identity_resample(params))
            return input.clone();

        nvtxRangePush("undistort_image");
        auto dst = Tensor::empty(
            {static_cast<size_t>(channels), static_cast<size_t>(params.dst_height),
             static_cast<size_t>(params.dst_width)},
            Device::CUDA, DataType::Float32);
        const dim3 block(BLOCK_DIM, BLOCK_DIM);
        for (int output_y = 0; output_y < params.dst_height; output_y += OUTPUT_TILE_ROWS) {
            const int tile_rows = std::min(OUTPUT_TILE_ROWS, params.dst_height - output_y);
            const dim3 grid(
                (params.dst_width + BLOCK_DIM - 1) / BLOCK_DIM,
                (tile_rows + BLOCK_DIM - 1) / BLOCK_DIM);
            undistort_image_kernel<<<grid, block, 0, stream>>>(
                input.ptr<float>(), dst.ptr<float>(), channels, output_y, params);
        }
        const cudaError_t error = cudaGetLastError();
        assert(error == cudaSuccess && "undistort_image_kernel launch failed");
        nvtxRangePop();
        return dst;
    }

    Tensor distort_image_to_source(
        const Tensor& src, const UndistortParams& params,
        Tensor& validity_mask, cudaStream_t stream) {
        validate_undistort_lens(params);
        assert(!is_view(params));
        assert(src.is_valid());
        assert(src.ndim() == 3);
        assert(src.device() == Device::CUDA);
        assert(src.dtype() == DataType::Float32);
        const CUDAStreamGuard stream_guard(stream);
        const auto input = src.contiguous();
        input.sync_to_stream(stream);
        const int channels = validated_channels(input, params, false);

        auto dst = Tensor::zeros(
            {static_cast<size_t>(channels), static_cast<size_t>(params.src_height),
             static_cast<size_t>(params.src_width)},
            Device::CUDA, DataType::Float32);
        validity_mask = Tensor::zeros(
            {static_cast<size_t>(params.src_height), static_cast<size_t>(params.src_width)},
            Device::CUDA, DataType::UInt8);
        const dim3 block(BLOCK_DIM, BLOCK_DIM);
        for (int output_y = 0; output_y < params.src_height; output_y += OUTPUT_TILE_ROWS) {
            const int tile_rows = std::min(OUTPUT_TILE_ROWS, params.src_height - output_y);
            const dim3 grid(
                (params.src_width + BLOCK_DIM - 1) / BLOCK_DIM,
                (tile_rows + BLOCK_DIM - 1) / BLOCK_DIM);
            distort_image_to_source_kernel<<<grid, block, 0, stream>>>(
                input.ptr<float>(), dst.ptr<float>(), validity_mask.ptr<uint8_t>(),
                channels, output_y, params);
        }
        const cudaError_t error = cudaGetLastError();
        assert(error == cudaSuccess && "distort_image_to_source_kernel launch failed");
        return dst;
    }

    namespace {
        Tensor launch_undistort_area(
            const Tensor& src, const UndistortParams& params,
            const AreaFilterMode mode, cudaStream_t stream) {
            assert(src.is_valid());
            assert(src.device() == Device::CUDA);
            assert(src.dtype() == DataType::Float32);
            const CUDAStreamGuard stream_guard(stream);
            const auto input = src.contiguous();
            input.sync_to_stream(stream);
            const bool scalar = input.ndim() == 2;
            const int channels = validated_channels(input, params, true);
            if ((mode == AreaFilterMode::NORMAL && (scalar || channels != 3)) ||
                (mode == AreaFilterMode::DEPTH && !scalar) ||
                (mode == AreaFilterMode::THREE_CLASS && !scalar))
                throw std::invalid_argument("Undistortion input has the wrong channel layout");

            TensorShape output_shape = scalar
                                           ? TensorShape({static_cast<size_t>(params.dst_height),
                                                          static_cast<size_t>(params.dst_width)})
                                           : TensorShape({static_cast<size_t>(channels),
                                                          static_cast<size_t>(params.dst_height),
                                                          static_cast<size_t>(params.dst_width)});
            auto dst = Tensor::zeros(output_shape, Device::CUDA, DataType::Float32);
            const dim3 block(BLOCK_DIM, BLOCK_DIM);
            for (int output_y = 0; output_y < params.dst_height; output_y += OUTPUT_TILE_ROWS) {
                const int tile_rows = std::min(OUTPUT_TILE_ROWS, params.dst_height - output_y);
                const dim3 grid(
                    (params.dst_width + BLOCK_DIM - 1) / BLOCK_DIM,
                    (tile_rows + BLOCK_DIM - 1) / BLOCK_DIM);
                undistort_area_kernel<<<grid, block, 0, stream>>>(
                    input.ptr<float>(), dst.ptr<float>(), channels, mode, output_y, params);
            }
            const cudaError_t error = cudaGetLastError();
            assert(error == cudaSuccess && "undistort_area_kernel launch failed");
            return dst;
        }
    } // namespace

    Tensor undistort_mask_area(
        const Tensor& src, const UndistortParams& params, cudaStream_t stream,
        const MaskSampling sampling) {
        validate_undistort_lens(params);
        return launch_undistort_area(
            src, params,
            sampling == MaskSampling::ThreeClass ? AreaFilterMode::THREE_CLASS
                                                 : AreaFilterMode::NONNEGATIVE,
            stream);
    }

    Tensor undistort_depth_area(
        const Tensor& src, const UndistortParams& params, cudaStream_t stream) {
        validate_undistort_lens(params);
        return launch_undistort_area(src, params, AreaFilterMode::DEPTH, stream);
    }

    Tensor undistort_normal_area(
        const Tensor& src, const UndistortParams& params, cudaStream_t stream) {
        validate_undistort_lens(params);
        return launch_undistort_area(src, params, AreaFilterMode::NORMAL, stream);
    }

    namespace {
        Tensor launch_distort_area_to_source(
            const Tensor& src, const UndistortParams& params,
            const AreaFilterMode mode, cudaStream_t stream) {
            assert(src.is_valid());
            assert(src.device() == Device::CUDA);
            assert(src.dtype() == DataType::Float32);
            const CUDAStreamGuard stream_guard(stream);
            const auto input = src.contiguous();
            input.sync_to_stream(stream);
            const bool scalar = input.ndim() == 2;
            const int channels = validated_channels(input, params, false);
            if ((mode == AreaFilterMode::NORMAL && (scalar || channels != 3)) ||
                (mode == AreaFilterMode::DEPTH && !scalar))
                throw std::invalid_argument("Undistortion input has the wrong channel layout");

            TensorShape output_shape = scalar
                                           ? TensorShape({static_cast<size_t>(params.src_height),
                                                          static_cast<size_t>(params.src_width)})
                                           : TensorShape({static_cast<size_t>(channels),
                                                          static_cast<size_t>(params.src_height),
                                                          static_cast<size_t>(params.src_width)});
            auto dst = Tensor::zeros(output_shape, Device::CUDA, DataType::Float32);
            const dim3 block(BLOCK_DIM, BLOCK_DIM);
            for (int output_y = 0; output_y < params.src_height; output_y += OUTPUT_TILE_ROWS) {
                const int tile_rows = std::min(OUTPUT_TILE_ROWS, params.src_height - output_y);
                const dim3 grid(
                    (params.src_width + BLOCK_DIM - 1) / BLOCK_DIM,
                    (tile_rows + BLOCK_DIM - 1) / BLOCK_DIM);
                distort_area_to_source_kernel<<<grid, block, 0, stream>>>(
                    input.ptr<float>(), dst.ptr<float>(), channels, mode, output_y, params);
            }
            const cudaError_t error = cudaGetLastError();
            assert(error == cudaSuccess && "distort_area_to_source_kernel launch failed");
            return dst;
        }
    } // namespace

    Tensor distort_mask_to_source_area(
        const Tensor& src, const UndistortParams& params, cudaStream_t stream) {
        validate_undistort_lens(params);
        assert(!is_view(params));
        return launch_distort_area_to_source(
            src, params, AreaFilterMode::NONNEGATIVE, stream);
    }

    Tensor distort_depth_to_source_area(
        const Tensor& src, const UndistortParams& params, cudaStream_t stream) {
        validate_undistort_lens(params);
        assert(!is_view(params));
        return launch_distort_area_to_source(src, params, AreaFilterMode::DEPTH, stream);
    }

    Tensor distort_normal_to_source_area(
        const Tensor& src, const UndistortParams& params, cudaStream_t stream) {
        validate_undistort_lens(params);
        assert(!is_view(params));
        return launch_distort_area_to_source(src, params, AreaFilterMode::NORMAL, stream);
    }

    Tensor inverse_distortion_sample_map(const UndistortParams& params, cudaStream_t stream) {
        validate_undistort_lens(params);
        assert(!is_view(params));
        assert(params.src_width > 0 && params.src_height > 0);
        nvtxRangePush("inverse_distortion_sample_map");
        const CUDAStreamGuard stream_guard(stream);
        auto samples = Tensor::empty(
            {static_cast<size_t>(params.src_height), static_cast<size_t>(params.src_width), 2},
            Device::CUDA, DataType::Float32);
        const dim3 block(BLOCK_DIM, BLOCK_DIM);
        const dim3 grid(
            (params.src_width + BLOCK_DIM - 1) / BLOCK_DIM,
            (params.src_height + BLOCK_DIM - 1) / BLOCK_DIM);
        inverse_distortion_sample_map_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<float2*>(samples.ptr<float>()), params);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "inverse_distortion_sample_map_kernel launch");
        nvtxRangePop();
        return samples;
    }

} // namespace lfs::core
