/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "background_sh.hpp"

#include "../rasterization/gsplat/Cameras.cuh"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "depth_loss.hpp"
#include "lfs/core/warp_reduce.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>

#include "kernel_stream.hpp"

namespace lfs::training::kernels {
    namespace {
        namespace slots = depth_loss_slots;

        constexpr int kThreadsPerBlock = 256;
        constexpr size_t kMaxBlocks = 1024;

        constexpr float kMinFloorAbs = 1.0e-8f;
        constexpr double kMinVariance = 1.0e-20;
        constexpr double kMinSigmaSq = 1.0e-20;

        constexpr int kPrimaryStatCount = 7;
        constexpr int kInverseStatCount = 3;
        constexpr int kLossStatCount = 2;

        [[nodiscard]] size_t depth_loss_block_count(const size_t num_pixels) {
            return std::min((num_pixels + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks);
        }

        __device__ __forceinline__ float sign_of(const float v) {
            return v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
        }

        __device__ __forceinline__ float robust_rho(const float x) {
            const float x2 = x * x;
            return 0.5f * x2 / (1.0f + x2);
        }

        __device__ __forceinline__ float robust_psi(const float x) {
            const float x2 = x * x;
            const float den = 1.0f + x2;
            return x / (den * den);
        }

        __device__ __forceinline__ float deadband_signed_residual(const float r, const float delta) {
            const float excess = fabsf(r) - delta;
            return excess > 0.0f ? sign_of(r) * excess : 0.0f;
        }

        __device__ __forceinline__ bool pixel_active(
            const float target,
            const float depth_accum,
            const float alpha) {
            return target > 0.0f &&
                   alpha > kDepthLossMinAlpha &&
                   isfinite(target) &&
                   isfinite(depth_accum) &&
                   isfinite(alpha);
        }

        template <bool Weighted>
        __device__ __forceinline__ float load_pixel_weight(
            const float* __restrict__ pixel_weight,
            const size_t idx) {
            if constexpr (Weighted) {
                const float value = pixel_weight[idx];
                return isfinite(value) && value > 0.0f ? value : 0.0f;
            }
            return 1.0f;
        }

        // Sequential block reductions share warp_reduce's static shared buffer;
        // the leading __syncthreads keeps consecutive reductions from racing.
        template <int N>
        __device__ void reduce_and_store(
            double (&vals)[N],
            double* __restrict__ out,
            const int num_blocks) {
#pragma unroll
            for (int i = 0; i < N; ++i) {
                __syncthreads();
                const double reduced = lfs::core::warp_ops::block_reduce_sum(vals[i]);
                if (threadIdx.x == 0) {
                    out[i * num_blocks + blockIdx.x] = reduced;
                }
            }
        }

        template <int N>
        __device__ void reduce_block_partials(
            const double* __restrict__ block_partials,
            double (&sums)[N],
            const int num_blocks) {
            for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
#pragma unroll
                for (int k = 0; k < N; ++k) {
                    sums[k] += block_partials[k * num_blocks + i];
                }
            }
#pragma unroll
            for (int k = 0; k < N; ++k) {
                __syncthreads();
                sums[k] = lfs::core::warp_ops::block_reduce_sum(sums[k]);
            }
        }

        struct RayDistanceDepth {
            const float* values;
            DepthRayGrid grid;
            int stride;

            __device__ float scale_for_ray(const float value, const size_t idx) const {
                const int x = static_cast<int>(idx % stride);
                const int y = static_cast<int>(idx / stride);
                return value * grid.ray_length(x, y);
            }

            __device__ float operator[](const size_t idx) const {
                return scale_for_ray(values[idx], idx);
            }
        };

        struct PixelSample {
            bool ok;
            float alpha;
            float weighted_alpha;
            float conf2_alpha;
            float e;
            float p;
            float d;
            float fit;
            float delta;
        };

        template <bool Weighted, bool HasConfidence, typename Depth>
        __device__ __forceinline__ PixelSample load_sample(
            const size_t idx,
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ confidence,
            const int model,
            const float a,
            const float b,
            const float floor_f,
            const float p_max,
            const float half_step) {

            PixelSample s{};
            const float t = target_depth[idx];
            const float d_raw = rendered_depth_accum[idx];
            const float alpha = rendered_alpha_accum[idx];
            if (!pixel_active(t, d_raw, alpha)) {
                return s;
            }
            const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
            if (w == 0.0f) {
                return s;
            }
            float conf = 1.0f;
            if constexpr (HasConfidence) {
                const float c = confidence[idx];
                if (!isfinite(c) || c <= 0.0f) {
                    return s;
                }
                conf = c;
            }
            const float fit = a * t + b;
            if (!(fit > 0.0f) || !isfinite(fit)) {
                return s;
            }
            s.alpha = alpha;
            s.weighted_alpha = alpha * w * conf;
            s.conf2_alpha = alpha * w * conf * conf;
            s.e = fmaxf(d_raw, 0.0f) / alpha;
            s.p = 1.0f / (s.e + floor_f);
            s.fit = fit;
            if (model == 0) {
                s.d = fminf(fit, p_max);
                s.delta = half_step;
            } else {
                s.d = 1.0f / (fit + floor_f);
                s.delta = half_step * s.d * s.d;
            }
            s.ok = true;
            return s;
        }

        template <bool Weighted, bool HasConfidence, typename Depth>
        __global__ void depth_loss_stats_primary_kernel(
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ confidence,
            double* __restrict__ block_partials,
            const size_t num_pixels,
            const int num_blocks,
            const bool use_anchor,
            const int model,
            const float a,
            const float b,
            const float floor_f,
            const float half_step,
            const bool metric) {

            double sums[kPrimaryStatCount] = {};
            if (use_anchor && floor_f > 0.0f && isfinite(a) && isfinite(b)) {
                const float p_max = 1.0f / floor_f;
                for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                     idx < num_pixels;
                     idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                    const PixelSample s = load_sample<Weighted, HasConfidence>(
                        idx, rendered_depth_accum, rendered_alpha_accum, target_depth,
                        pixel_weight, confidence, model, a, b, floor_f, p_max, half_step);
                    if (!s.ok) {
                        continue;
                    }
                    const double wa = static_cast<double>(s.weighted_alpha);
                    const double floor_i =
                        metric ? static_cast<double>(
                                     (kDepthLossMetricSigmaAbs + kDepthLossMetricSigmaRel * s.fit) * s.d * s.d)
                               : static_cast<double>(s.delta);
                    sums[0] += wa;
                    sums[1] += wa * static_cast<double>(s.e);
                    sums[2] += 1.0;
                    sums[3] += wa * static_cast<double>(s.p);
                    sums[4] += wa * static_cast<double>(s.d);
                    sums[5] += wa * floor_i;
                    sums[6] += static_cast<double>(s.conf2_alpha);
                }
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        __global__ void depth_loss_finalize_primary_kernel(
            const double* __restrict__ block_partials,
            float* __restrict__ finals,
            const int num_blocks,
            const bool use_anchor,
            const int anchor_model,
            const float anchor_scale,
            const float anchor_shift,
            const float anchor_floor) {

            double sums[kPrimaryStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }

            const double sum_wa = sums[0];
            const double count = sums[2];
            const double c_eff = (sum_wa > 0.0) ? fmin(sums[6] / sum_wa, 1.0) : 0.0;
            const bool valid = use_anchor &&
                               sum_wa > 0.0 &&
                               c_eff > 0.0 &&
                               anchor_floor > 0.0f &&
                               isfinite(anchor_scale) &&
                               isfinite(anchor_shift);
            const double mean_e = valid ? sums[1] / sum_wa : 0.0;
            const double mean_p = valid ? sums[3] / sum_wa : 0.0;
            const double mean_d = valid ? sums[4] / sum_wa : 0.0;
            const double mean_floor = valid ? sums[5] / sum_wa : 0.0;

            finals[slots::kValid] = valid ? 1.0f : 0.0f;
            finals[slots::kModel] = static_cast<float>(anchor_model);
            finals[slots::kScale] = anchor_scale;
            finals[slots::kShift] = anchor_shift;
            finals[slots::kFloor] = valid ? anchor_floor : kMinFloorAbs;
            finals[slots::kInvNorm] = valid ? static_cast<float>(c_eff / sum_wa) : 0.0f;
            finals[slots::kSumAlpha] = static_cast<float>(sum_wa);
            finals[slots::kCount] = static_cast<float>(count);
            finals[slots::kMeanExpectedDepth] = static_cast<float>(mean_e);
            finals[slots::kMeanP] = static_cast<float>(mean_p);
            finals[slots::kMeanD] = static_cast<float>(mean_d);
            finals[slots::kSigmaFloor] = static_cast<float>(mean_floor);
        }

        template <bool Weighted, bool HasConfidence, typename Depth>
        __global__ void depth_loss_stats_inverse_kernel(
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ confidence,
            const float* __restrict__ finals,
            double* __restrict__ block_partials,
            const size_t num_pixels,
            const int num_blocks,
            const float half_step) {

            const bool valid = finals[slots::kValid] > 0.5f;
            const int model = static_cast<int>(finals[slots::kModel]);
            const float a = finals[slots::kScale];
            const float b = finals[slots::kShift];
            const float floor_f = finals[slots::kFloor];
            const double mean_p = static_cast<double>(finals[slots::kMeanP]);
            const double mean_d = static_cast<double>(finals[slots::kMeanD]);

            double sums[kInverseStatCount] = {};
            if (valid) {
                const float p_max = 1.0f / floor_f;
                for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                     idx < num_pixels;
                     idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                    const PixelSample s = load_sample<Weighted, HasConfidence>(
                        idx, rendered_depth_accum, rendered_alpha_accum, target_depth,
                        pixel_weight, confidence, model, a, b, floor_f, p_max, half_step);
                    if (!s.ok) {
                        continue;
                    }
                    const double wa = static_cast<double>(s.weighted_alpha);
                    const double dp = static_cast<double>(s.p) - mean_p;
                    const double dd = static_cast<double>(s.d) - mean_d;
                    sums[0] += wa;
                    sums[1] += wa * dp * dp;
                    sums[2] += wa * dd * dd;
                }
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        __global__ void depth_loss_finalize_alignment_kernel(
            const double* __restrict__ block_partials,
            float* __restrict__ finals,
            const int num_blocks,
            const bool metric) {

            double sums[kInverseStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }

            const bool valid = finals[slots::kValid] > 0.5f && sums[0] > 0.0;
            double sigma_p = 0.0;
            if (valid) {
                const double sum_wa = sums[0];
                const double var_p = fmax(sums[1] / sum_wa, 0.0);
                const double var_d = fmax(sums[2] / sum_wa, 0.0);
                const double mean_p = static_cast<double>(finals[slots::kMeanP]);
                const double mean_floor = static_cast<double>(finals[slots::kSigmaFloor]);
                const double sigma_floor =
                    metric ? mean_floor : fmax(mean_floor, static_cast<double>(kDepthLossMinRelSigma) * mean_p);
                constexpr double kFracSq =
                    static_cast<double>(kDepthLossTargetSigmaFraction) *
                    static_cast<double>(kDepthLossTargetSigmaFraction);
                const double var_floor = fmax(sigma_floor * sigma_floor, kMinSigmaSq);
                sigma_p = sqrt(fmax(fmax(var_p, kFracSq * var_d), var_floor));
            }
            finals[slots::kValid] = valid ? 1.0f : 0.0f;
            finals[slots::kSigmaP] = static_cast<float>(sigma_p);
            if (!valid) {
                finals[slots::kInvNorm] = 0.0f;
            }
        }

        template <bool Weighted, bool HasConfidence, typename Depth>
        __global__ void depth_loss_grad_kernel(
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ confidence,
            float* __restrict__ grad_depth,
            float* __restrict__ grad_alpha,
            const float* __restrict__ finals,
            double* __restrict__ block_partials,
            const int width,
            const int height,
            const float weight,
            const float lambda_grad,
            const float quantization_step,
            const int num_blocks,
            const bool wrap_x) {

            const bool valid = finals[slots::kValid] > 0.5f;
            const int model = static_cast<int>(finals[slots::kModel]);
            const float a = finals[slots::kScale];
            const float b = finals[slots::kShift];
            const float floor_f = finals[slots::kFloor];
            const float inv_norm = finals[slots::kInvNorm];
            const float sigma_p = finals[slots::kSigmaP];
            const float inv_scaled_sigma =
                valid && sigma_p > 0.0f ? 1.0f / (kDepthLossResidualScale * sigma_p) : 0.0f;
            const float p_max = 1.0f / floor_f;
            const float half_step = 0.5f * quantization_step * fabsf(a);
            const size_t num_pixels = static_cast<size_t>(width) * height;
            const bool wrap = wrap_x && width > 2;

            double sums[kLossStatCount] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                if (!valid) {
                    grad_depth[idx] = 0.0f;
                    grad_alpha[idx] = 0.0f;
                    continue;
                }
                const int x = static_cast<int>(idx % width);
                const int y = static_cast<int>(idx / width);
                const size_t row = static_cast<size_t>(y) * width;
                const PixelSample c = load_sample<Weighted, HasConfidence>(
                    idx, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight, confidence,
                    model, a, b, floor_f, p_max, half_step);

                float gp = 0.0f;
                if (c.ok) {
                    const float x_r =
                        deadband_signed_residual(c.p - c.d, c.delta) * inv_scaled_sigma;
                    if (x_r != 0.0f) {
                        sums[0] += static_cast<double>(c.weighted_alpha) * robust_rho(x_r);
                        gp += c.weighted_alpha * robust_psi(x_r) * inv_scaled_sigma;
                    }

                    if (x + 1 < width || wrap) {
                        const size_t right_idx = row + static_cast<size_t>((x + 1) % width);
                        const PixelSample n = load_sample<Weighted, HasConfidence>(
                            right_idx, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight, confidence,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float h = (n.p - c.p) - (n.d - c.d);
                            const float x_h =
                                deadband_signed_residual(h, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_h != 0.0f) {
                                const float w2 = fminf(c.weighted_alpha, n.weighted_alpha);
                                sums[1] += static_cast<double>(w2) * robust_rho(x_h);
                                gp -= lambda_grad * w2 * robust_psi(x_h) * inv_scaled_sigma;
                            }
                        }
                    }
                    if (y + 1 < height) {
                        const PixelSample n = load_sample<Weighted, HasConfidence>(
                            idx + width, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight, confidence,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float v = (n.p - c.p) - (n.d - c.d);
                            const float x_v =
                                deadband_signed_residual(v, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_v != 0.0f) {
                                const float w2 = fminf(c.weighted_alpha, n.weighted_alpha);
                                sums[1] += static_cast<double>(w2) * robust_rho(x_v);
                                gp -= lambda_grad * w2 * robust_psi(x_v) * inv_scaled_sigma;
                            }
                        }
                    }
                    if (x > 0 || wrap) {
                        const size_t left_idx = row + static_cast<size_t>((x + width - 1) % width);
                        const PixelSample n = load_sample<Weighted, HasConfidence>(
                            left_idx, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight, confidence,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float h = (c.p - n.p) - (c.d - n.d);
                            const float x_h =
                                deadband_signed_residual(h, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_h != 0.0f) {
                                const float w2 = fminf(n.weighted_alpha, c.weighted_alpha);
                                gp += lambda_grad * w2 * robust_psi(x_h) * inv_scaled_sigma;
                            }
                        }
                    }
                    if (y > 0) {
                        const PixelSample n = load_sample<Weighted, HasConfidence>(
                            idx - width, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight, confidence,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float v = (c.p - n.p) - (c.d - n.d);
                            const float x_v =
                                deadband_signed_residual(v, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_v != 0.0f) {
                                const float w2 = fminf(n.weighted_alpha, c.weighted_alpha);
                                gp += lambda_grad * w2 * robust_psi(x_v) * inv_scaled_sigma;
                            }
                        }
                    }
                }

                if (c.ok && gp != 0.0f) {
                    const float dp_de = -c.p * c.p;
                    const float g = weight * inv_norm * gp * dp_de;
                    float dz = g / c.alpha;
                    if constexpr (std::is_same_v<Depth, RayDistanceDepth>)
                        dz = rendered_depth_accum.scale_for_ray(dz, idx);
                    grad_depth[idx] = dz;
                    grad_alpha[idx] = -g * c.e / c.alpha;
                } else {
                    grad_depth[idx] = 0.0f;
                    grad_alpha[idx] = 0.0f;
                }
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        constexpr size_t kMaxAnchorSamples = 262144;
        constexpr size_t kRansacScoreSubset = 16384;
        constexpr int kRansacIterations = 256;
        constexpr float kMinAnchorCorr = 0.35f;
        constexpr float kMinAnchorInlierFraction = 0.3f;
        constexpr uint32_t kAnchorFrontInfBits = 0x7f7fffffu;
        constexpr float kAnchorVisibilityTol = 1.08f;

        // Projects every stride-th point, samples the prior at the landing
        // pixel, and appends (prior value, camera-space depth) pairs.
        __device__ float2 project_anchor(const DepthCameraProjection& p, float x, float y, float z,
                                         float fx, float fy, float cx, float cy, int w, int h) {
            if (p.native.kind != core::ProjectionKind::Pinhole) {
                BackgroundShCamera camera{.fx = fx, .fy = fy, .cx = cx, .cy = cy, .width = w, .height = h, .model = p.model};
                camera.calibrated = camera.native_lens_domain = true;
                camera.radial_limit = p.native.domain_limit;
                camera.num_distortion = p.native.num_distortion;
                for (int i = 0; i < camera.num_distortion; ++i)
                    camera.distortion[i] = p.native.distortion[i];
                float2 uv;
                float depth;
                if (!project_camera_point(camera, make_float3(x, y, z), uv, depth))
                    return make_float2(-1.f, -1.f);
                // A valid continuous projection can land in a pixel whose centre is beyond the fold.
                float3 ray;
                if (!parent::unproject(calibrated_lens(camera), floorf(uv.x) + .5f, floorf(uv.y) + .5f,
                                       camera.radial_limit, ray))
                    return make_float2(-1.f, -1.f);
                return uv;
            }
            const glm::vec3 point(x, y, z);
            if (p.model == CameraModelType::EQUIRECTANGULAR) {
                EquirectangularCameraModel::Parameters k{};
                k.resolution = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
                const auto uv = EquirectangularCameraModel(k).camera_ray_to_image_point(point, 0.f);
                return make_float2(uv.imagePoint.x, uv.imagePoint.y);
            }
            if (p.model == CameraModelType::FISHEYE) {
                OpenCVFisheyeCameraModel<>::Parameters k{};
                k.resolution = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
                k.focal_length = {fx, fy};
                k.principal_point = {cx, cy};
                for (int i = 0; i < 4; ++i)
                    k.radial_coeffs[i] = p.radial[i];
                const auto uv = OpenCVFisheyeCameraModel<>(k).camera_ray_to_image_point(point, 0.f);
                return uv.valid_flag ? make_float2(uv.imagePoint.x, uv.imagePoint.y) : make_float2(-1.f, -1.f);
            }
            if (p.model == CameraModelType::THIN_PRISM_FISHEYE) {
                ThinPrismFisheyeCameraModel<>::Parameters k{};
                k.resolution = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
                k.focal_length = {fx, fy};
                k.principal_point = {cx, cy};
                for (int i = 0; i < 4; ++i) {
                    k.radial_coeffs[i] = p.radial[i];
                    k.thin_prism_coeffs[i] = p.thin_prism[i];
                }
                const auto uv = ThinPrismFisheyeCameraModel<>(k).camera_ray_to_image_point(point, 0.f);
                return uv.valid_flag ? make_float2(uv.imagePoint.x, uv.imagePoint.y) : make_float2(-1.f, -1.f);
            }
            OpenCVPinholeCameraModel<>::Parameters k{};
            k.resolution = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
            k.focal_length = {fx, fy};
            k.principal_point = {cx, cy};
            for (int i = 0; i < 6; ++i)
                k.radial_coeffs[i] = p.radial[i];
            for (int i = 0; i < 2; ++i)
                k.tangential_coeffs[i] = p.tangential[i];
            const auto uv = OpenCVPinholeCameraModel<>(k).camera_ray_to_image_point(point, 0.f);
            return uv.valid_flag ? make_float2(uv.imagePoint.x, uv.imagePoint.y) : make_float2(-1.f, -1.f);
        }

        struct ProjectedAnchorPoint {
            bool ok = false;
            int u = 0;
            int v = 0;
            float depth = 0.0f;
            float prior_val = 0.0f;
        };

        __device__ __forceinline__ ProjectedAnchorPoint project_anchor_sample(
            const float* __restrict__ points_xyz,
            const size_t idx,
            const float4 r1,
            const float4 r2,
            const float4 r3,
            const float fx,
            const float fy,
            const float cx,
            const float cy,
            const float* __restrict__ prior,
            const int width,
            const int height,
            const float near_plane,
            const float3 aabb_lo,
            const float3 aabb_hi,
            const DepthCameraProjection& projection) {
            ProjectedAnchorPoint out{};
            const float x = points_xyz[idx * 3 + 0];
            const float y = points_xyz[idx * 3 + 1];
            const float zw = points_xyz[idx * 3 + 2];
            if (!isfinite(x) || !isfinite(y) || !isfinite(zw))
                return out;
            if (x < aabb_lo.x || x > aabb_hi.x ||
                y < aabb_lo.y || y > aabb_hi.y ||
                zw < aabb_lo.z || zw > aabb_hi.z)
                return out;
            const float z = r3.x * x + r3.y * y + r3.z * zw + r3.w;
            const float xc = r1.x * x + r1.y * y + r1.z * zw + r1.w;
            const float yc = r2.x * x + r2.y * y + r2.z * zw + r2.w;
            if (projection.pinhole_ray_distance && !(z > near_plane))
                return out;
            const float depth = projection.model == CameraModelType::PINHOLE && !projection.pinhole_ray_distance
                                    ? z
                                    : sqrtf(xc * xc + yc * yc + z * z);
            if (!(depth > near_plane) || !isfinite(depth))
                return out;
            const float2 uv = project_anchor(projection, xc, yc, z, fx, fy, cx, cy, width, height);
            if (!isfinite(uv.x) || !isfinite(uv.y))
                return out;
            const int u = static_cast<int>(floorf(uv.x));
            const int v = static_cast<int>(floorf(uv.y));
            if (u < 0 || u >= width || v < 0 || v >= height)
                return out;
            const float t = prior[static_cast<size_t>(v) * width + u];
            if (!(t > 0.0f) || !isfinite(t))
                return out;
            out.ok = true;
            out.u = u;
            out.v = v;
            out.depth = depth;
            out.prior_val = t;
            return out;
        }

        __global__ void init_u32_kernel(uint32_t* __restrict__ buf, const size_t count, const uint32_t value) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < count)
                buf[i] = value;
        }

        __global__ void depth_anchor_front_buffer_kernel(
            const float* __restrict__ points_xyz,
            const size_t num_samples,
            const size_t stride,
            const float* __restrict__ w2c,
            const float fx,
            const float fy,
            const float cx,
            const float cy,
            const float* __restrict__ prior,
            const int width,
            const int height,
            const float near_plane,
            const float3 aabb_lo,
            const float3 aabb_hi,
            uint32_t* __restrict__ front_z_u32,
            const int grid_w,
            const int cell_px,
            const DepthCameraProjection projection) {
            const float4 r1 = make_float4(w2c[0], w2c[1], w2c[2], w2c[3]);
            const float4 r2 = make_float4(w2c[4], w2c[5], w2c[6], w2c[7]);
            const float4 r3 = make_float4(w2c[8], w2c[9], w2c[10], w2c[11]);

            for (size_t s = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 s < num_samples;
                 s += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const ProjectedAnchorPoint p = project_anchor_sample(
                    points_xyz, s * stride, r1, r2, r3, fx, fy, cx, cy,
                    prior, width, height, near_plane, aabb_lo, aabb_hi, projection);
                if (!p.ok)
                    continue;
                const int cell = (p.v / cell_px) * grid_w + (p.u / cell_px);
                atomicMin(&front_z_u32[cell], __float_as_uint(p.depth));
            }
        }

        __global__ void depth_anchor_collect_kernel(
            const float* __restrict__ points_xyz,
            const size_t num_samples,
            const size_t stride,
            const float* __restrict__ w2c,
            const float fx,
            const float fy,
            const float cx,
            const float cy,
            const float* __restrict__ prior,
            const int width,
            const int height,
            const float near_plane,
            const float3 aabb_lo,
            const float3 aabb_hi,
            float2* __restrict__ pairs_out,
            int* __restrict__ pair_count,
            const int pair_capacity,
            const DepthCameraProjection projection,
            const uint32_t* __restrict__ front_z_u32,
            const int grid_w,
            const int cell_px) {

            const float4 r1 = make_float4(w2c[0], w2c[1], w2c[2], w2c[3]);
            const float4 r2 = make_float4(w2c[4], w2c[5], w2c[6], w2c[7]);
            const float4 r3 = make_float4(w2c[8], w2c[9], w2c[10], w2c[11]);

            for (size_t s = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 s < num_samples;
                 s += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const ProjectedAnchorPoint p = project_anchor_sample(
                    points_xyz, s * stride, r1, r2, r3, fx, fy, cx, cy,
                    prior, width, height, near_plane, aabb_lo, aabb_hi, projection);
                if (!p.ok)
                    continue;
                if (front_z_u32 != nullptr) {
                    const int cell = (p.v / cell_px) * grid_w + (p.u / cell_px);
                    const uint32_t front_bits = front_z_u32[cell];
                    if (front_bits != kAnchorFrontInfBits) {
                        const float front = __uint_as_float(front_bits);
                        if (p.depth > kAnchorVisibilityTol * front)
                            continue;
                    }
                }
                const int slot = atomicAdd(pair_count, 1);
                if (slot < pair_capacity) {
                    pairs_out[slot] = make_float2(p.prior_val, p.depth);
                }
            }
        }

        struct RobustFit {
            bool usable = false;
            double a = 0.0;
            double b = 0.0;
            double corr = 0.0;
            size_t inliers = 0;
        };

        // RANSAC affine fit y = a*t + b over (t, y) pairs, least-squares refit
        // on the consensus set. Survives the heavily contaminated sparse
        // clouds that break a plain least-squares + trim.
        [[nodiscard]] RobustFit ransac_affine_fit(
            const std::vector<float>& ts,
            const std::vector<float>& ys,
            const uint32_t seed,
            const size_t min_samples) {
            RobustFit out;
            const size_t n = ts.size();
            if (n < min_samples) {
                return out;
            }

            const auto ls_fit = [&](const auto& accept) {
                double st = 0.0, sy = 0.0, stt = 0.0, syy = 0.0, sty = 0.0;
                size_t m = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (!accept(i)) {
                        continue;
                    }
                    const double t = ts[i];
                    const double y = ys[i];
                    st += t;
                    sy += y;
                    stt += t * t;
                    syy += y * y;
                    sty += t * y;
                    ++m;
                }
                RobustFit fit;
                if (m < min_samples) {
                    return fit;
                }
                const double inv_m = 1.0 / static_cast<double>(m);
                const double mean_t = st * inv_m;
                const double mean_y = sy * inv_m;
                const double var_t = std::max(stt * inv_m - mean_t * mean_t, 0.0);
                const double var_y = std::max(syy * inv_m - mean_y * mean_y, 0.0);
                const double cov = sty * inv_m - mean_t * mean_y;
                fit.a = cov / (var_t + kDepthLossTargetVarRidge);
                fit.b = mean_y - fit.a * mean_t;
                if (var_t > kMinVariance && var_y > kMinVariance) {
                    fit.corr = cov / std::sqrt(var_t * var_y);
                }
                fit.inliers = m;
                fit.usable = true;
                return fit;
            };

            const RobustFit initial = ls_fit([](size_t) { return true; });
            if (!initial.usable) {
                return out;
            }

            // Least-Median-of-Squares (LMedS, 50% breakdown point, scale-equivariant) over sampled
            // pairs so extreme outlier landmarks cannot inflate the initial OLS residual scale.
            const size_t score_stride = std::max<size_t>(1, n / kRansacScoreSubset);
            const size_t sub_n = (n + score_stride - 1) / score_stride;
            std::vector<double> sub_res(sub_n);
            const auto median_abs_residual = [&](const double a, const double b) {
                size_t k = 0;
                for (size_t i = 0; i < n; i += score_stride) {
                    sub_res[k++] = std::fabs(static_cast<double>(ys[i]) - (a * static_cast<double>(ts[i]) + b));
                }
                const size_t mid = k / 2;
                std::nth_element(sub_res.begin(), sub_res.begin() + static_cast<std::ptrdiff_t>(mid),
                                 sub_res.begin() + static_cast<std::ptrdiff_t>(k));
                return sub_res[mid];
            };

            uint32_t state = seed | 1u;
            const auto next_rand = [&state]() {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                return state;
            };

            double best_a = initial.a;
            double best_b = initial.b;
            double best_med = median_abs_residual(initial.a, initial.b);

            for (int it = 0; it < kRansacIterations; ++it) {
                const size_t i0 = next_rand() % n;
                const size_t i1 = next_rand() % n;
                const double dt = static_cast<double>(ts[i1]) - ts[i0];
                if (std::fabs(dt) < 1.0e-12) {
                    continue;
                }
                const double a = (static_cast<double>(ys[i1]) - ys[i0]) / dt;
                const double b = ys[i0] - a * ts[i0];
                const double med = median_abs_residual(a, b);
                if (med < best_med) {
                    best_med = med;
                    best_a = a;
                    best_b = b;
                }
            }

            const double mad_sigma = 1.4826 * best_med;
            size_t y_k = 0;
            for (size_t i = 0; i < n; i += score_stride) {
                sub_res[y_k++] = std::fabs(static_cast<double>(ys[i]));
            }
            const size_t y_mid = y_k / 2;
            std::nth_element(sub_res.begin(), sub_res.begin() + static_cast<std::ptrdiff_t>(y_mid),
                             sub_res.begin() + static_cast<std::ptrdiff_t>(y_k));
            const double y_scale = std::max(std::fabs(best_b), sub_res[y_mid]);
            const double eps = std::max(3.0 * mad_sigma, 1.0e-6 + 1.0e-4 * y_scale);

            const double consensus_a = best_a;
            const double consensus_b = best_b;
            RobustFit refined = ls_fit([&](size_t i) {
                return std::fabs(ys[i] - (consensus_a * ts[i] + consensus_b)) <= eps;
            });
            if (!refined.usable) {
                return out;
            }
            const double refined_a = refined.a;
            const double refined_b = refined.b;
            // Re-evaluate the median residual on the ridged least-squares refit so noiseless
            // synthetic/LiDAR depth pairs are not rejected when best_med == 0 < ridge shrinkage.
            const double eps_refined =
                std::max(eps, 3.0 * 1.4826 * median_abs_residual(refined_a, refined_b));
            refined = ls_fit([&](size_t i) {
                return std::fabs(ys[i] - (refined_a * ts[i] + refined_b)) <= eps_refined;
            });
            return refined.usable ? refined : out;
        }

        __global__ void depth_loss_finalize_loss_kernel(
            const double* __restrict__ block_partials,
            const float* __restrict__ finals,
            float* __restrict__ loss_out,
            const int num_blocks,
            const float weight,
            const float lambda_grad) {

            double sums[kLossStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x == 0) {
                const bool valid = finals[slots::kValid] > 0.5f;
                const float inv_norm = finals[slots::kInvNorm];
                loss_out[0] = valid
                                  ? weight * inv_norm * static_cast<float>(sums[0] + lambda_grad * sums[1])
                                  : 0.0f;
            }
        }
    } // namespace

    size_t depth_loss_partial_count(const size_t num_pixels) {
        const size_t num_blocks = depth_loss_block_count(num_pixels);
        return static_cast<size_t>(slots::kSlotCount) +
               2 * static_cast<size_t>(kPrimaryStatCount) * num_blocks;
    }

    std::vector<float2> collect_depth_anchor_samples(
        const float* points_xyz,
        const size_t num_points,
        const float* w2c,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const float* prior,
        const int width,
        const int height,
        const float near_plane,
        const float aabb_lo[3],
        const float aabb_hi[3],
        cudaStream_t stream,
        const DepthCameraProjection& projection,
        const DepthAnchorCollectOptions options) {
        stream = resolve_stream(stream);

        if (num_points == 0 || width <= 0 || height <= 0) {
            return {};
        }
        const size_t stride = std::max<size_t>(1, num_points / kMaxAnchorSamples);
        const size_t num_samples = (num_points + stride - 1) / stride;
        const int num_blocks = static_cast<int>(
            std::min((num_samples + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks));
        const int pair_capacity = static_cast<int>(kMaxAnchorSamples);

        float2* pairs_dev = nullptr;
        int* count_dev = nullptr;
        uint32_t* front_dev = nullptr;
        int grid_w = 0;
        int cell_px = 1;
        if (cudaMallocAsync(&pairs_dev, sizeof(float2) * kMaxAnchorSamples, stream) != cudaSuccess) {
            return {};
        }
        if (cudaMallocAsync(&count_dev, sizeof(int), stream) != cudaSuccess) {
            cudaFreeAsync(pairs_dev, stream);
            return {};
        }
        cudaMemsetAsync(count_dev, 0, sizeof(int), stream);

        const auto cleanup = [&]() {
            if (front_dev != nullptr)
                cudaFreeAsync(front_dev, stream);
            cudaFreeAsync(pairs_dev, stream);
            cudaFreeAsync(count_dev, stream);
        };

        const float3 lo = make_float3(aabb_lo[0], aabb_lo[1], aabb_lo[2]);
        const float3 hi = make_float3(aabb_hi[0], aabb_hi[1], aabb_hi[2]);

        if (options.visibility) {
            const double area = static_cast<double>(width) * static_cast<double>(height);
            cell_px = std::clamp(
                static_cast<int>(std::ceil(std::sqrt(8.0 * area / static_cast<double>(std::max<size_t>(num_samples, 1))))),
                4, 64);
            grid_w = (width + cell_px - 1) / cell_px;
            const int grid_h = (height + cell_px - 1) / cell_px;
            const size_t grid_cells = static_cast<size_t>(grid_w) * static_cast<size_t>(grid_h);
            if (cudaMallocAsync(&front_dev, sizeof(uint32_t) * grid_cells, stream) != cudaSuccess) {
                cleanup();
                return {};
            }
            const int init_blocks = static_cast<int>((grid_cells + kThreadsPerBlock - 1) / kThreadsPerBlock);
            init_u32_kernel<<<init_blocks, kThreadsPerBlock, 0, stream>>>(front_dev, grid_cells, kAnchorFrontInfBits);
            if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
                LOG_ERROR("init_u32_kernel launch failed: %s", cudaGetErrorString(err));
                cleanup();
                return {};
            }
            depth_anchor_front_buffer_kernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                points_xyz, num_samples, stride, w2c, fx, fy, cx, cy,
                prior, width, height, near_plane, lo, hi,
                front_dev, grid_w, cell_px, projection);
            if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
                LOG_ERROR("depth_anchor_front_buffer_kernel launch failed: %s", cudaGetErrorString(err));
                cleanup();
                return {};
            }
        }

        const auto anchor_ticket =
            ::lfs::core::cuda_record_range(stream, "training.depth.anchor_collect_pipeline");
        depth_anchor_collect_kernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
            points_xyz, num_samples, stride, w2c, fx, fy, cx, cy,
            prior, width, height, near_plane, lo, hi,
            pairs_dev, count_dev, pair_capacity, projection,
            front_dev, grid_w, cell_px);
        if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
            LOG_ERROR("depth_anchor_collect_kernel launch failed: %s", cudaGetErrorString(err));
            cleanup();
            return {};
        }

        int pair_count = 0;
        cudaMemcpyAsync(&pair_count, count_dev, sizeof(int), cudaMemcpyDeviceToHost, stream);
        try {
            LFS_CUDA_AWAIT(anchor_ticket, cudaStreamSynchronize(stream), "training.depth.anchor_count_readback");
        } catch (const std::exception& e) {
            LOG_ERROR("depth anchor count readback failed: %s", e.what());
            cleanup();
            return {};
        }
        pair_count = std::min(pair_count, pair_capacity);
        const int min_required = std::max(1, options.min_samples);
        if (pair_count < min_required) {
            cleanup();
            return {};
        }

        const auto pairs_ticket =
            ::lfs::core::cuda_record_range(stream, "training.depth.anchor_pairs_pipeline");
        std::vector<float2> pairs(static_cast<size_t>(pair_count));
        cudaMemcpyAsync(pairs.data(), pairs_dev, sizeof(float2) * pair_count,
                        cudaMemcpyDeviceToHost, stream);
        try {
            LFS_CUDA_AWAIT(pairs_ticket, cudaStreamSynchronize(stream), "training.depth.anchor_pairs_readback");
        } catch (const std::exception& e) {
            LOG_ERROR("depth anchor pairs readback failed: %s", e.what());
            cleanup();
            return {};
        }
        cleanup();
        return pairs;
    }

    DepthAnchor fit_depth_anchor_from_samples(const std::vector<float2>& pairs, size_t min_samples) {
        DepthAnchor anchor;
        min_samples = std::max<size_t>(3, min_samples);
        const size_t n = pairs.size();
        if (n < min_samples) {
            return anchor;
        }
        std::vector<float> ts(n);
        std::vector<float> zs(n);
        for (size_t i = 0; i < n; ++i) {
            ts[i] = pairs[i].x;
            zs[i] = pairs[i].y;
        }

        // Robust floor from the median depth: contaminated sparse clouds have
        // extreme outliers that would wreck a mean-based floor.
        std::vector<float> z_sorted = zs;
        std::nth_element(z_sorted.begin(), z_sorted.begin() + n / 2, z_sorted.end());
        const float median_z = z_sorted[n / 2];
        const float floor_f = std::max(1.0e-8f, kDepthLossFloorFraction * median_z);

        std::vector<float> qs(n);
        for (size_t i = 0; i < n; ++i) {
            qs[i] = 1.0f / (zs[i] + floor_f);
        }

        double mean_t = 0.0;
        for (const float t : ts) {
            mean_t += t;
        }
        mean_t /= static_cast<double>(n);
        double var_t = 0.0;
        for (const float t : ts) {
            var_t += (t - mean_t) * (t - mean_t);
        }
        var_t /= static_cast<double>(n);

        if (var_t <= kDepthLossFlatPriorVar) {
            return anchor;
        }

        const uint32_t seed = 0x9e3779b9u ^ static_cast<uint32_t>(n);
        const RobustFit fit_q = ransac_affine_fit(ts, qs, seed, min_samples);
        const RobustFit fit_z = ransac_affine_fit(ts, zs, seed * 2654435761u, min_samples);

        const auto resolvable = [&](const RobustFit& fit) {
            return fit.usable &&
                   fit.inliers >= static_cast<size_t>(kMinAnchorInlierFraction * n) &&
                   std::fabs(fit.corr) >= kMinAnchorCorr;
        };
        const bool q_ok = resolvable(fit_q);
        const bool z_ok = resolvable(fit_z);
        if (q_ok) {
            anchor.disparity.valid = true;
            anchor.disparity.scale = static_cast<float>(fit_q.a);
            anchor.disparity.shift = static_cast<float>(fit_q.b);
            anchor.disparity.corr = static_cast<float>(fit_q.corr);
            anchor.disparity.samples = static_cast<int>(fit_q.inliers);
        }
        if (z_ok) {
            anchor.depth.valid = true;
            anchor.depth.scale = static_cast<float>(fit_z.a);
            anchor.depth.shift = static_cast<float>(fit_z.b);
            anchor.depth.corr = static_cast<float>(fit_z.corr);
            anchor.depth.samples = static_cast<int>(fit_z.inliers);
        }

        if (q_ok || z_ok) {
            const bool use_q = q_ok && (!z_ok || std::fabs(fit_q.corr) >= std::fabs(fit_z.corr));
            const DepthAnchorCandidate& fit = use_q ? anchor.disparity : anchor.depth;
            anchor.valid = true;
            anchor.model = use_q ? 0 : 1;
            anchor.scale = fit.scale;
            anchor.shift = fit.shift;
            anchor.floor = floor_f;
            anchor.corr = fit.corr;
            anchor.samples = fit.samples;
            return anchor;
        }

        return anchor;
    }

    DepthAnchor fit_depth_anchor(
        const float* points_xyz,
        const size_t num_points,
        const float* w2c,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const float* prior,
        const int width,
        const int height,
        const float near_plane,
        const float aabb_lo[3],
        const float aabb_hi[3],
        cudaStream_t stream) {
        return fit_depth_anchor_from_samples(collect_depth_anchor_samples(
            points_xyz, num_points, w2c, fx, fy, cx, cy,
            prior, width, height, near_plane, aabb_lo, aabb_hi, stream));
    }

    namespace {
        template <bool Weighted, bool HasConfidence, typename Depth>
        void launch_depth_loss_impl(
            const Depth rendered_depth_accum,
            const float* rendered_alpha_accum,
            const float* target_depth,
            float* grad_depth,
            float* grad_alpha,
            float* loss_out,
            float* partial_sums,
            const int width,
            const int height,
            const float weight,
            const float gradient_term_weight,
            const float prior_quantization_step,
            const DepthAnchor* anchor,
            const float* pixel_weight,
            const float* confidence,
            const bool wrap_horizontal,
            const cudaStream_t stream) {
            const size_t num_pixels = static_cast<size_t>(width) * height;
            const int num_blocks = static_cast<int>(depth_loss_block_count(num_pixels));
            float* finals = partial_sums;
            double* block_partials = reinterpret_cast<double*>(partial_sums + slots::kSlotCount);
            const bool use_anchor = anchor != nullptr && anchor->valid;
            const int model = use_anchor ? anchor->model : 0;
            const float scale = use_anchor ? anchor->scale : 0.0f;
            const float shift = use_anchor ? anchor->shift : 0.0f;
            const float floor_f = use_anchor ? anchor->floor : 0.0f;
            const bool metric = use_anchor && anchor->metric;
            const float q_step = fmaxf(prior_quantization_step, 0.0f);
            const float half_step = 0.5f * q_step * fabsf(scale);

            depth_loss_stats_primary_kernel<Weighted, HasConfidence><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_alpha_accum,
                target_depth,
                pixel_weight,
                confidence,
                block_partials,
                num_pixels,
                num_blocks,
                use_anchor,
                model,
                scale,
                shift,
                floor_f,
                half_step,
                metric);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.stats_primary");
            depth_loss_finalize_primary_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                num_blocks,
                use_anchor,
                model,
                scale,
                shift,
                floor_f);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.finalize_primary");
            depth_loss_stats_inverse_kernel<Weighted, HasConfidence><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_alpha_accum,
                target_depth,
                pixel_weight,
                confidence,
                finals,
                block_partials,
                num_pixels,
                num_blocks,
                half_step);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.stats_inverse");
            depth_loss_finalize_alignment_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                num_blocks,
                metric);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.finalize_alignment");
            depth_loss_grad_kernel<Weighted, HasConfidence><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_alpha_accum,
                target_depth,
                pixel_weight,
                confidence,
                grad_depth,
                grad_alpha,
                finals,
                block_partials,
                width,
                height,
                weight,
                gradient_term_weight,
                q_step,
                num_blocks,
                wrap_horizontal);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.grad");
            depth_loss_finalize_loss_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                loss_out,
                num_blocks,
                weight,
                gradient_term_weight);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.finalize_loss");
        }
    } // namespace

    void launch_depth_loss(
        const float* rendered_depth_accum,
        const float* rendered_alpha_accum,
        const float* target_depth,
        float* grad_depth,
        float* grad_alpha,
        float* loss_out,
        float* partial_sums,
        const int width,
        const int height,
        const float weight,
        const float gradient_term_weight,
        const float prior_quantization_step,
        const DepthAnchor* anchor,
        cudaStream_t stream,
        const float* pixel_weight,
        const DepthRayGrid* ray_grid,
        const float* confidence,
        const bool wrap_horizontal) {
        stream = resolve_stream(stream);
        const auto launch = [&](const auto depth) {
            if (pixel_weight && confidence) {
                launch_depth_loss_impl<true, true>(
                    depth, rendered_alpha_accum, target_depth, grad_depth, grad_alpha, loss_out,
                    partial_sums, width, height, weight, gradient_term_weight, prior_quantization_step,
                    anchor, pixel_weight, confidence, wrap_horizontal, stream);
            } else if (pixel_weight) {
                launch_depth_loss_impl<true, false>(
                    depth, rendered_alpha_accum, target_depth, grad_depth, grad_alpha, loss_out,
                    partial_sums, width, height, weight, gradient_term_weight, prior_quantization_step,
                    anchor, pixel_weight, nullptr, wrap_horizontal, stream);
            } else if (confidence) {
                launch_depth_loss_impl<false, true>(
                    depth, rendered_alpha_accum, target_depth, grad_depth, grad_alpha, loss_out,
                    partial_sums, width, height, weight, gradient_term_weight, prior_quantization_step,
                    anchor, nullptr, confidence, wrap_horizontal, stream);
            } else {
                launch_depth_loss_impl<false, false>(
                    depth, rendered_alpha_accum, target_depth, grad_depth, grad_alpha, loss_out,
                    partial_sums, width, height, weight, gradient_term_weight, prior_quantization_step,
                    anchor, nullptr, nullptr, wrap_horizontal, stream);
            }
        };
        if (ray_grid)
            launch(RayDistanceDepth{rendered_depth_accum, *ray_grid, width});
        else
            launch(rendered_depth_accum);
    }

    namespace {
        struct MetricPixelSample {
            bool ok;
            float alpha;
            float weighted_alpha;
            float e;
            float z;
            float sigma;
        };

        __device__ __forceinline__ float redescending_huber_rho(
            const float x, const float k, const float c_lo, const float c_hi) {
            const float ax = fabsf(x);
            if (ax <= k)
                return 0.5f * x * x;
            if (c_lo <= k || c_hi <= c_lo || ax <= c_lo)
                return k * (ax - 0.5f * k);
            const float base = k * (c_lo - 0.5f * k);
            const float w = c_hi - c_lo;
            if (ax >= c_hi)
                return base + 0.5f * k * w;
            const float u = (ax - c_lo) / w;
            constexpr float kPi = 3.14159265358979323846f;
            return base + k * w * (0.5f * u + (0.5f / kPi) * sinf(kPi * u));
        }

        __device__ __forceinline__ float redescending_huber_psi(
            const float x, const float k, const float c_lo, const float c_hi) {
            const float ax = fabsf(x);
            if (ax <= k)
                return x;
            const float s = (x > 0.0f) ? 1.0f : -1.0f;
            if (c_lo <= k || c_hi <= c_lo || ax <= c_lo)
                return s * k;
            if (ax >= c_hi)
                return 0.0f;
            const float u = (ax - c_lo) / (c_hi - c_lo);
            constexpr float kPi = 3.14159265358979323846f;
            return s * k * 0.5f * (1.0f + cosf(kPi * u));
        }

        template <bool Weighted, bool HasConfidence, typename Depth>
        __device__ __forceinline__ MetricPixelSample load_metric_sample(
            const size_t idx,
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ confidence,
            const std::uint8_t* __restrict__ mono_source_mask,
            const float sigma_abs_m,
            const float sigma_rel,
            const float mono_sigma_abs_m,
            const float mono_sigma_rel,
            const float mono_conf_thresh) {
            MetricPixelSample s{};
            const float z = target_depth[idx];
            const float d_raw = rendered_depth_accum[idx];
            const float alpha = rendered_alpha_accum[idx];
            if (!pixel_active(z, d_raw, alpha)) {
                return s;
            }
            const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
            if (w == 0.0f) {
                return s;
            }
            float conf = 1.0f;
            if constexpr (HasConfidence) {
                const float c = confidence[idx];
                if (!isfinite(c) || c <= 0.0f) {
                    return s;
                }
                conf = c;
            }
            const bool is_mono = (mono_source_mask != nullptr)
                                     ? (mono_source_mask[idx] != 0u)
                                     : (HasConfidence && conf < mono_conf_thresh);
            const float sigma_raw = is_mono
                                        ? (mono_sigma_abs_m + mono_sigma_rel * z)
                                        : (sigma_abs_m + sigma_rel * z);
            s.alpha = alpha;
            s.weighted_alpha = alpha * w * conf;
            s.e = fmaxf(d_raw, 0.0f) / alpha;
            s.z = z;
            s.sigma = fmaxf(sigma_raw, 1.0e-4f);
            s.ok = true;
            return s;
        }

        template <bool Weighted, bool HasConfidence, typename Depth>
        __global__ void metric_depth_loss_stats_kernel(
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ confidence,
            double* __restrict__ block_partials,
            const size_t num_pixels,
            const int num_blocks) {
            double sums[kInverseStatCount] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const float z = target_depth[idx];
                const float d_raw = rendered_depth_accum[idx];
                const float alpha = rendered_alpha_accum[idx];
                if (!pixel_active(z, d_raw, alpha)) {
                    continue;
                }
                const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
                if (w == 0.0f) {
                    continue;
                }
                float conf = 1.0f;
                if constexpr (HasConfidence) {
                    const float c = confidence[idx];
                    if (!isfinite(c) || c <= 0.0f) {
                        continue;
                    }
                    conf = c;
                }
                sums[0] += static_cast<double>(alpha * w * fmaxf(conf, 1.0f));
                sums[1] += static_cast<double>(alpha * w * conf);
                sums[2] += 1.0;
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        __global__ void metric_depth_loss_finalize_norm_kernel(
            const double* __restrict__ block_partials,
            float* __restrict__ finals,
            const int num_blocks) {
            double sums[kInverseStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }
            const bool valid = sums[0] > 0.0 && sums[1] > 0.0;
            finals[slots::kValid] = valid ? 1.0f : 0.0f;
            finals[slots::kModel] = 1.0f;
            finals[slots::kScale] = 1.0f;
            finals[slots::kShift] = 0.0f;
            finals[slots::kFloor] = 0.0f;
            finals[slots::kInvNorm] = valid ? static_cast<float>(1.0 / sums[0]) : 0.0f;
            finals[slots::kSumAlpha] = static_cast<float>(sums[1]);
            finals[slots::kCount] = static_cast<float>(sums[2]);
        }

        template <bool Weighted, bool HasConfidence, typename Depth>
        __global__ void metric_depth_loss_grad_kernel(
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ confidence,
            const std::uint8_t* __restrict__ mono_source_mask,
            float* __restrict__ grad_depth,
            float* __restrict__ grad_alpha,
            const float* __restrict__ finals,
            double* __restrict__ block_partials,
            const int width,
            const int height,
            const float weight,
            const float deadband_m,
            const float sigma_abs_m,
            const float sigma_rel,
            const float mono_sigma_abs_m,
            const float mono_sigma_rel,
            const float mono_conf_thresh,
            const float huber_k,
            const float outlier_taper_start,
            const float outlier_taper_end,
            const float lambda_grad,
            const float grad_jump_rel,
            const int num_blocks,
            const bool wrap_x) {
            const bool valid = finals[slots::kValid] > 0.5f && weight > 0.0f;
            const float inv_norm = valid ? finals[slots::kInvNorm] : 0.0f;
            const size_t num_pixels = static_cast<size_t>(width) * height;
            const bool wrap = wrap_x && width > 2;
            const bool do_grad = lambda_grad > 0.0f;
            const float k = fmaxf(huber_k, 1.0e-4f);
            const float db = fmaxf(deadband_m, 0.0f);

            double sums[kLossStatCount] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                if (!valid) {
                    grad_depth[idx] = 0.0f;
                    grad_alpha[idx] = 0.0f;
                    continue;
                }
                const int x = static_cast<int>(idx % width);
                const int y = static_cast<int>(idx / width);
                const size_t row = static_cast<size_t>(y) * width;
                const MetricPixelSample c = load_metric_sample<Weighted, HasConfidence>(
                    idx, rendered_depth_accum, rendered_alpha_accum, target_depth,
                    pixel_weight, confidence, mono_source_mask,
                    sigma_abs_m, sigma_rel, mono_sigma_abs_m, mono_sigma_rel, mono_conf_thresh);

                float ge = 0.0f;
                if (c.ok) {
                    const float r_db = deadband_signed_residual(c.e - c.z, db);
                    if (r_db != 0.0f) {
                        const float inv_sig = 1.0f / c.sigma;
                        const float xr = r_db * inv_sig;
                        sums[0] += static_cast<double>(c.weighted_alpha) *
                                   redescending_huber_rho(xr, k, outlier_taper_start, outlier_taper_end);
                        ge += c.weighted_alpha *
                              redescending_huber_psi(xr, k, outlier_taper_start, outlier_taper_end) * inv_sig;
                    }

                    if (do_grad) {
                        const auto accum_pair = [&](const size_t n_idx, const bool forward_edge) {
                            const MetricPixelSample n = load_metric_sample<Weighted, HasConfidence>(
                                n_idx, rendered_depth_accum, rendered_alpha_accum, target_depth,
                                pixel_weight, confidence, mono_source_mask,
                                sigma_abs_m, sigma_rel, mono_sigma_abs_m, mono_sigma_rel, mono_conf_thresh);
                            if (!n.ok) {
                                return;
                            }
                            const float z_bar = 0.5f * (c.z + n.z);
                            if (fabsf(n.z - c.z) > grad_jump_rel * z_bar) {
                                return;
                            }
                            const float inv_sig_pair = 2.0f / (c.sigma + n.sigma);
                            const float w2 = fminf(c.weighted_alpha, n.weighted_alpha);
                            if (forward_edge) {
                                const float h = (n.e - c.e) - (n.z - c.z);
                                const float xh = h * inv_sig_pair;
                                sums[1] += static_cast<double>(w2) *
                                           redescending_huber_rho(xh, k, outlier_taper_start, outlier_taper_end);
                                ge -= lambda_grad * w2 *
                                      redescending_huber_psi(xh, k, outlier_taper_start, outlier_taper_end) * inv_sig_pair;
                            } else {
                                const float h = (c.e - n.e) - (c.z - n.z);
                                const float xh = h * inv_sig_pair;
                                ge += lambda_grad * w2 *
                                      redescending_huber_psi(xh, k, outlier_taper_start, outlier_taper_end) * inv_sig_pair;
                            }
                        };
                        if (x + 1 < width || wrap) {
                            accum_pair(row + static_cast<size_t>((x + 1) % width), true);
                        }
                        if (y + 1 < height) {
                            accum_pair(idx + width, true);
                        }
                        if (x > 0 || wrap) {
                            accum_pair(row + static_cast<size_t>((x + width - 1) % width), false);
                        }
                        if (y > 0) {
                            accum_pair(idx - width, false);
                        }
                    }
                }

                if (c.ok && ge != 0.0f) {
                    const float g = weight * inv_norm * ge;
                    float dz = g / c.alpha;
                    if constexpr (std::is_same_v<Depth, RayDistanceDepth>) {
                        dz = rendered_depth_accum.scale_for_ray(dz, idx);
                    }
                    grad_depth[idx] = dz;
                    grad_alpha[idx] = -g * c.e / c.alpha;
                } else {
                    grad_depth[idx] = 0.0f;
                    grad_alpha[idx] = 0.0f;
                }
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        template <bool Weighted, bool HasConfidence, typename Depth>
        void launch_metric_depth_loss_impl(
            const Depth rendered_depth_accum,
            const float* rendered_alpha_accum,
            const float* target_depth,
            float* grad_depth,
            float* grad_alpha,
            float* loss_out,
            float* partial_sums,
            const int width,
            const int height,
            const float weight,
            const MetricDepthLossOptions& options,
            const float* pixel_weight,
            const float* confidence,
            const cudaStream_t stream) {
            const size_t num_pixels = static_cast<size_t>(width) * height;
            const int num_blocks = static_cast<int>(depth_loss_block_count(num_pixels));
            float* finals = partial_sums;
            double* block_partials = reinterpret_cast<double*>(partial_sums + slots::kSlotCount);
            const float lambda_grad = fmaxf(options.gradient_term_weight, 0.0f);

            metric_depth_loss_stats_kernel<Weighted, HasConfidence><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_alpha_accum,
                target_depth,
                pixel_weight,
                confidence,
                block_partials,
                num_pixels,
                num_blocks);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.metric_stats");
            metric_depth_loss_finalize_norm_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                num_blocks);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.metric_finalize_norm");
            metric_depth_loss_grad_kernel<Weighted, HasConfidence><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_alpha_accum,
                target_depth,
                pixel_weight,
                confidence,
                options.mono_source_mask,
                grad_depth,
                grad_alpha,
                finals,
                block_partials,
                width,
                height,
                weight,
                options.deadband_m,
                options.sigma_abs_m,
                options.sigma_rel,
                options.mono_sigma_abs_m,
                options.mono_sigma_rel,
                options.mono_confidence_threshold,
                options.huber_k,
                options.outlier_taper_start,
                options.outlier_taper_end,
                lambda_grad,
                options.grad_jump_rel,
                num_blocks,
                options.wrap_horizontal);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.metric_grad");
            depth_loss_finalize_loss_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                loss_out,
                num_blocks,
                weight,
                lambda_grad);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.metric_finalize_loss");
        }
    } // namespace

    void launch_metric_depth_loss(
        const float* rendered_depth_accum,
        const float* rendered_alpha_accum,
        const float* target_depth,
        float* grad_depth,
        float* grad_alpha,
        float* loss_out,
        float* partial_sums,
        const int width,
        const int height,
        const float weight,
        const MetricDepthLossOptions& options,
        cudaStream_t stream,
        const float* pixel_weight,
        const DepthRayGrid* ray_grid,
        const float* confidence) {
        stream = resolve_stream(stream);
        const auto launch = [&](const auto depth) {
            if (pixel_weight && confidence) {
                launch_metric_depth_loss_impl<true, true>(
                    depth, rendered_alpha_accum, target_depth, grad_depth, grad_alpha, loss_out,
                    partial_sums, width, height, weight, options, pixel_weight, confidence, stream);
            } else if (pixel_weight) {
                launch_metric_depth_loss_impl<true, false>(
                    depth, rendered_alpha_accum, target_depth, grad_depth, grad_alpha, loss_out,
                    partial_sums, width, height, weight, options, pixel_weight, nullptr, stream);
            } else if (confidence) {
                launch_metric_depth_loss_impl<false, true>(
                    depth, rendered_alpha_accum, target_depth, grad_depth, grad_alpha, loss_out,
                    partial_sums, width, height, weight, options, nullptr, confidence, stream);
            } else {
                launch_metric_depth_loss_impl<false, false>(
                    depth, rendered_alpha_accum, target_depth, grad_depth, grad_alpha, loss_out,
                    partial_sums, width, height, weight, options, nullptr, nullptr, stream);
            }
        };
        if (ray_grid)
            launch(RayDistanceDepth{rendered_depth_accum, *ray_grid, width});
        else
            launch(rendered_depth_accum);
    }

} // namespace lfs::training::kernels
