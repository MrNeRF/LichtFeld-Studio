/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "background_sh.hpp"

#include "background_sh_math.hpp"
#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "kernel_stream.hpp"
#include "lfs/core/warp_reduce.cuh"
#include "lfs/training/splat_dilation.hpp"
#include "mask_preprocess.hpp"
#include "training/rasterization/fastgs/rasterization/include/rolling_shutter.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>

namespace lfs::training::kernels {
    namespace {

        namespace sky = lfs::training::background_sh;

        constexpr int kThreads = 256;
        constexpr int kWarps = kThreads / 32;
        constexpr int kMaxForwardBlocks = 65535;
        // Enough blocks to fill the GPU while each adds its sums once per coefficient.
        constexpr int kMaxBackwardBlocks = 512;

        __device__ __forceinline__ float kept_share(const BackgroundShMask& mask, const size_t idx) {
            if (mask.mask_f32 != nullptr) {
                const float value = mask.mask_f32[idx];
                if (mask.segment_and_ignore)
                    return value > kMaskKeepMin ? 1.0f : 0.0f;
                return fminf(fmaxf(value, 0.0f), 1.0f);
            }
            if (mask.mask_u8 != nullptr) {
                const uint8_t value = mask.mask_u8[idx];
                return (mask.segment_and_ignore ? value > 250 : value != 0) ? 1.0f : 0.0f;
            }
            return 0.0f;
        }

        constexpr float kPiF = 3.14159265358979323846f;
        constexpr float kHalfPiF = 0.5f * kPiF;

        __device__ __forceinline__ float smoothstep_f(const float edge0, const float edge1, const float x) {
            const float t = fminf(fmaxf((x - edge0) / fmaxf(edge1 - edge0, 1e-6f), 0.0f), 1.0f);
            return t * t * (3.0f - 2.0f * t);
        }

        __device__ __forceinline__ float sample_prior_p_bilinear(
            const float* __restrict__ prior_p,
            const int az_bins,
            const int el_bins,
            const float az,
            const float el) {
            const float uf = (az + kPiF) / (2.0f * kPiF) * static_cast<float>(az_bins) - 0.5f;
            const float vf = (el + kHalfPiF) / kPiF * static_cast<float>(el_bins) - 0.5f;
            const int x0_raw = static_cast<int>(floorf(uf));
            const float fx = uf - static_cast<float>(x0_raw);
            const int x0 = ((x0_raw % az_bins) + az_bins) % az_bins;
            const int x1 = (x0 + 1) % az_bins;
            const int y0 = max(0, min(el_bins - 1, static_cast<int>(floorf(vf))));
            const int y1 = min(y0 + 1, el_bins - 1);
            const float fy = fminf(fmaxf(vf - static_cast<float>(y0), 0.0f), 1.0f);
            const float p00 = prior_p[y0 * az_bins + x0];
            const float p10 = prior_p[y0 * az_bins + x1];
            const float p01 = prior_p[y1 * az_bins + x0];
            const float p11 = prior_p[y1 * az_bins + x1];
            return (1.0f - fx) * (1.0f - fy) * p00 + fx * (1.0f - fy) * p10 +
                   (1.0f - fx) * fy * p01 + fx * fy * p11;
        }

        struct ResBilinearTap {
            float gate = 0.0f;
            int i00 = 0, i10 = 0, i01 = 0, i11 = 0;
            float w00 = 0.0f, w10 = 0.0f, w01 = 0.0f, w11 = 0.0f;
        };

        __device__ __forceinline__ ResBilinearTap compute_sky_res_tap(
            const SkyResidualGrid& res,
            const float wx,
            const float wy,
            const float wz) {
            ResBilinearTap tap{};
            if (res.res_rgb == nullptr || res.width <= 0 || res.height <= 0 || !(res.strength > 0.0f))
                return tap;
            const float sin_el = fminf(fmaxf(wx * res.u[0] + wy * res.u[1] + wz * res.u[2], -1.0f), 1.0f);
            const float el = asinf(sin_el);
            if (el < res.el_min)
                return tap;
            const float w_el = res.el_min <= -kHalfPiF ? 1.f : smoothstep_f(-0.02f, 0.06f, el);
            if (!(w_el > 0.0f))
                return tap;
            const float ex = wx * res.e1[0] + wy * res.e1[1] + wz * res.e1[2];
            const float ey = wx * res.e2[0] + wy * res.e2[1] + wz * res.e2[2];
            const float az = atan2f(ey, ex);
            float w_prior = 1.0f;
            if (res.prior_p != nullptr && res.prior_az_bins > 0 && res.prior_el_bins > 0) {
                const float p_val = sample_prior_p_bilinear(res.prior_p, res.prior_az_bins, res.prior_el_bins, az, el);
                w_prior = smoothstep_f(0.10f, 0.35f, p_val);
                // Moving cumulus clouds high in open sky can lower multi-view parallax consensus p_val;
                // above 10 deg elevation let R_sky learn clouds cleanly while keeping horizon/mountains gated.
                w_prior = fmaxf(w_prior, smoothstep_f(0.16f, 0.26f, el));
                if (!(w_prior > 0.0f))
                    return tap;
            }
            const int W = res.width;
            const int H = res.height;
            const float el_span = fmaxf(kHalfPiF - res.el_min, 1e-4f);
            const float uf = (az + kPiF) / (2.0f * kPiF) * static_cast<float>(W) - 0.5f;
            const float vf = fminf(fmaxf((el - res.el_min) / el_span * static_cast<float>(H - 1), 0.0f),
                                   static_cast<float>(H - 1));
            const int x0_raw = static_cast<int>(floorf(uf));
            const float fx = uf - static_cast<float>(x0_raw);
            const int x0 = ((x0_raw % W) + W) % W;
            const int x1 = (x0 + 1) % W;
            const int y0 = max(0, min(H - 1, static_cast<int>(floorf(vf))));
            const int y1 = min(y0 + 1, H - 1);
            const float fy = vf - static_cast<float>(y0);
            tap.gate = res.strength * w_el * w_prior;
            tap.i00 = y0 * W + x0;
            tap.i10 = y0 * W + x1;
            tap.i01 = y1 * W + x0;
            tap.i11 = y1 * W + x1;
            tap.w00 = (1.0f - fx) * (1.0f - fy);
            tap.w10 = fx * (1.0f - fy);
            tap.w01 = (1.0f - fx) * fy;
            tap.w11 = fx * fy;
            return tap;
        }

        __device__ __forceinline__ float eval_sky_res_channel(
            const float* __restrict__ res_rgb,
            const ResBilinearTap& tap,
            const int c) {
            return tap.w00 * res_rgb[tap.i00 * 3 + c] + tap.w10 * res_rgb[tap.i10 * 3 + c] +
                   tap.w01 * res_rgb[tap.i01 * 3 + c] + tap.w11 * res_rgb[tap.i11 * 3 + c];
        }

        namespace fast = fast_lfs::rasterization;

        // Dispatch on the host so global-shutter kernels carry no motion math.
        template <class Kernel>
        Kernel select_shutter(const BackgroundShCamera& camera, Kernel global, Kernel rolling) {
            const auto& rs = camera.shutter;
            if (rs.shutter_type == fast::RollingShutterParams::Global)
                return global;
            LFS_ASSERT_MSG(rs.w2c_start && rs.w2c_end, "rolling sky requires both camera poses");
            return rolling;
        }

        __device__ inline fast::RollingShutterParams sensor(const BackgroundShCamera& camera) {
            auto rs = camera.shutter;
            if (!rs.width)
                rs.width = camera.width;
            if (!rs.height)
                rs.height = camera.height;
            return rs;
        }

        __device__ inline fast::rolling::Pose pixel_pose(const BackgroundShCamera& camera, float x, float y,
                                                         const fast::rolling::Motion* cached_motion = nullptr) {
            const auto rs = sensor(camera);
            const float u = fast::rolling::Scan(rs).time(x, y);
            const fast::rolling::Motion motion = cached_motion ? *cached_motion : fast::rolling::load_motion(rs);
            return fast::rolling::pose_at_u(motion, u);
        }

        template <bool Rolling>
        __device__ inline void world_ray(const BackgroundShCamera& camera, const float* mid, float x, float y,
                                         const float* local, float* world,
                                         const fast::rolling::Motion* cached_motion = nullptr) {
            if constexpr (Rolling) {
                const auto dir = glm::vec3(local[0], local[1], local[2]) * pixel_pose(camera, x, y, cached_motion).R;
                world[0] = dir.x;
                world[1] = dir.y;
                world[2] = dir.z;
            } else {
                sky::world_direction<float>(mid, local, world);
            }
        }

        __device__ inline bool rolling_project(const BackgroundShCamera& camera, float3 mean,
                                               float2& pixel, float& depth, float3& center) {
            fast::RollingLens lens{};
            lens.frame.params = sensor(camera);
            lens.kind = camera.model == sky::kModelPinhole ? fast::ProjectionKind::DistortedPerspective
                                                           : fast::ProjectionKind::Fisheye;
            lens.domain_limit = camera.calibrated ? camera.radial_limit : 1.e8f;
            lens.num_distortion = camera.num_distortion;
            lens.render_min_dx = camera.render_min_dx;
            lens.render_max_dx = camera.render_max_dx;
            lens.render_min_dy = camera.render_min_dy;
            lens.render_max_dy = camera.render_max_dy;
#pragma unroll
            for (int i = 0; i < 12; ++i)
                lens.distortion[i] = camera.distortion[i];
            const auto hit = fast::rolling::solve_rolling_shutter_projection(
                mean, lens, camera.fx, camera.fy, camera.cx, camera.cy);
            if (!hit.p.valid)
                return false;
            pixel = make_float2(hit.p.mean_x, hit.p.mean_y);
            depth = hit.p.depth;
            center = fast::rolling::xyz(hit.pose.C);
            return true;
        }

        // Unit world direction of the ray through pixel idx and the basis there; false where the lens has no ray.
        template <int Degree, bool Rolling>
        __device__ __forceinline__ bool pixel_dir_and_basis(
            const BackgroundShCamera& camera,
            const float* w2c,
            const size_t idx,
            float* out_dir,
            float* basis,
            const fast::rolling::Motion* cached_motion = nullptr) {
            const size_t w = static_cast<size_t>(camera.width);
            const int x = static_cast<int>(idx % w);
            const int y = static_cast<int>(idx / w);
            float cam[3];
            const bool valid = calibrated_camera_ray(camera, x, y, cam);
            float world[3];
            world_ray<Rolling>(camera, w2c, x + 0.5f, y + 0.5f, cam, world, cached_motion);
            const float inv = rsqrtf(fmaxf(world[0] * world[0] + world[1] * world[1] + world[2] * world[2], 1e-20f));
            out_dir[0] = world[0] * inv;
            out_dir[1] = world[1] * inv;
            out_dir[2] = world[2] * inv;
            sky::eval_basis<Degree, float>(out_dir[0], out_dir[1], out_dir[2], basis);
            return valid;
        }

        template <int Degree>
        __device__ __forceinline__ float sky_channel(const float* coeffs, const float* basis, const int channel) {
            constexpr int K = sky::num_coeffs(Degree);
            float raw = sky::kColorOffset;
#pragma unroll
            for (int k = 0; k < K; ++k)
                raw = fmaf(coeffs[3 * k + channel], basis[k], raw);
            return raw;
        }

        template <int Degree, bool Rolling>
        __global__ void __launch_bounds__(kThreads) background_sh_forward_kernel(
            const float* __restrict__ coeffs,
            const BackgroundShCamera camera,
            const BackgroundShMask mask,
            const float* __restrict__ kept_background,
            const SkyResidualGrid residual,
            float* __restrict__ out) {
            constexpr int K = sky::num_coeffs(Degree);
            __shared__ float shared_coeffs[3 * K];
            __shared__ float shared_w2c[12];
            __shared__ fast::rolling::Motion shared_motion;
            for (int i = threadIdx.x; i < 3 * K; i += blockDim.x)
                shared_coeffs[i] = coeffs[i];
            for (int i = threadIdx.x; i < 12; i += blockDim.x)
                shared_w2c[i] = camera.world_to_camera[i];
            if constexpr (Rolling) {
                if (threadIdx.x == 0)
                    shared_motion = fast::rolling::load_motion(sensor(camera));
            }
            __syncthreads();

            const fast::rolling::Motion* const cached_motion = Rolling ? &shared_motion : nullptr;
            const bool has_res = (residual.res_rgb != nullptr && residual.width > 0 &&
                                  residual.height > 0 && residual.strength > 0.0f);
            const size_t w = static_cast<size_t>(camera.width);
            const size_t n = w * static_cast<size_t>(camera.height);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                if (mask.has_skip_outside_circle) {
                    const float dx = static_cast<float>(static_cast<int>(idx % w)) + 0.5f - mask.skip_cx_px;
                    const float dy = static_cast<float>(static_cast<int>(idx / w)) + 0.5f - mask.skip_cy_px;
                    if (fmaf(dx, dx, dy * dy) > mask.skip_r2_px) {
                        out[idx] = 0.0f;
                        out[n + idx] = 0.0f;
                        out[2 * n + idx] = 0.0f;
                        continue;
                    }
                }
                const float kept = kept_share(mask, idx);
                float color[3] = {0.0f, 0.0f, 0.0f};
                if (kept < 1.0f) {
                    float dir[3];
                    float basis[K];
                    pixel_dir_and_basis<Degree, Rolling>(camera, shared_w2c, idx, dir, basis, cached_motion);
                    ResBilinearTap tap{};
                    if (has_res)
                        tap = compute_sky_res_tap(residual, dir[0], dir[1], dir[2]);
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        float raw = sky_channel<Degree>(shared_coeffs, basis, c);
                        if (tap.gate > 0.0f)
                            raw = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, c), raw);
                        color[c] = has_res ? core::sky_radiance(raw) : fmaxf(raw, 0.0f);
                    }
                }
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const size_t at = static_cast<size_t>(c) * n + idx;
                    out[at] = kept > 0.0f ? kept * (mask.has_kept_solid ? mask.kept_solid[c] : kept_background[at]) + (1.0f - kept) * color[c] : color[c];
                }
            }
        }

        template <int Degree, bool Rolling>
        __global__ void __launch_bounds__(kThreads) background_sh_backward_kernel(
            const float* __restrict__ coeffs,
            const BackgroundShCamera camera,
            const BackgroundShMask mask,
            const float* __restrict__ grad_image,
            const float* __restrict__ alpha,
            float* __restrict__ grad_coeffs,
            const bool allow_negative_recovery,
            const SkyResidualGrid residual,
            float* __restrict__ grad_residual,
            float* __restrict__ residual_hits,
            const PhotoCHW direct_target,
            const float* __restrict__ direct_exposure_ev,
            const float* __restrict__ direct_valid_mask) {
            constexpr int K = sky::num_coeffs(Degree);
            constexpr int V = 3 * K;
            __shared__ float shared_coeffs[V];
            __shared__ float shared_w2c[12];
            __shared__ float partial[kWarps][V];
            __shared__ fast::rolling::Motion shared_motion;
            __shared__ float shared_direct_gain;
            for (int i = threadIdx.x; i < V; i += blockDim.x)
                shared_coeffs[i] = coeffs[i];
            for (int i = threadIdx.x; i < 12; i += blockDim.x)
                shared_w2c[i] = camera.world_to_camera[i];
            if (threadIdx.x == 0) {
                float gain = 1.0f;
                if (direct_exposure_ev != nullptr) {
                    const float ev = direct_exposure_ev[0];
                    if (isfinite(ev))
                        gain = exp2f(fminf(fmaxf(ev, -3.0f), 3.0f));
                }
                shared_direct_gain = gain;
            }
            if constexpr (Rolling) {
                if (threadIdx.x == 0)
                    shared_motion = fast::rolling::load_motion(sensor(camera));
            }
            __syncthreads();
            const fast::rolling::Motion* const cached_motion = Rolling ? &shared_motion : nullptr;
            const float direct_gain = shared_direct_gain;

            float acc[V];
#pragma unroll
            for (int i = 0; i < V; ++i)
                acc[i] = 0.0f;

            const bool has_res = (residual.res_rgb != nullptr && residual.width > 0 &&
                                  residual.height > 0 && residual.strength > 0.0f);
            const bool learn_res = has_res && grad_residual != nullptr && residual_hits != nullptr;
            const size_t n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                if (mask.sky_fg_bwd_mask != nullptr && mask.sky_fg_bwd_mask[idx] != 0u)
                    continue;
                const float open_share = 1.0f - kept_share(mask, idx);
                if (!(open_share > 0.0f))
                    continue;
                // Premultiplied foreground leaves (1 - alpha) of the sky derivative.
                const float raw_alpha_i = alpha[idx];
                if (!isfinite(raw_alpha_i))
                    continue;
                const float alpha_i = fminf(fmaxf(raw_alpha_i, 0.0f), 1.0f);
                const float photo_w = fmaxf(1.0f - alpha_i, 0.0f) * open_share;
                const bool has_explicit_sky_mask = (mask.sky_fg_bwd_mask != nullptr);
                const bool direct_valid_ok = (direct_valid_mask == nullptr) || (direct_valid_mask[idx] > 0.5f);
                const bool direct_res_open =
                    learn_res && static_cast<bool>(direct_target) && direct_valid_ok &&
                    has_explicit_sky_mask && open_share >= 0.95f && alpha_i >= 0.65f;
                if (!(photo_w > 0.0f) && !direct_res_open)
                    continue;
                float photo_g[3] = {0.0f, 0.0f, 0.0f};
                bool photo_g_finite = true;
                if (photo_w > 0.0f) {
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        const float gi = grad_image[static_cast<size_t>(c) * n + idx];
                        if (!isfinite(gi)) {
                            photo_g_finite = false;
                            break;
                        }
                        photo_g[c] = photo_w * gi;
                    }
                    if (!photo_g_finite) {
                        photo_g[0] = photo_g[1] = photo_g[2] = 0.0f;
                    }
                }
                const bool have_photo_g =
                    photo_g_finite && (photo_g[0] != 0.0f || photo_g[1] != 0.0f || photo_g[2] != 0.0f);
                if (!have_photo_g && !direct_res_open)
                    continue;
                float dir[3];
                float basis[K];
                if (!pixel_dir_and_basis<Degree, Rolling>(camera, shared_w2c, idx, dir, basis, cached_motion))
                    continue; // outside the lens: rendered from the ideal ray, learns nothing
                ResBilinearTap tap{};
                if (has_res)
                    tap = compute_sky_res_tap(residual, dir[0], dir[1], dir[2]);
                float g[3] = {0.0f, 0.0f, 0.0f};
                float g_direct[3] = {0.0f, 0.0f, 0.0f};
                bool direct_sample_valid = direct_res_open && tap.gate > 0.0f && isfinite(direct_gain);
                const float inv_3n = 1.0f / (3.0f * static_cast<float>(n));
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    float raw_c = sky_channel<Degree>(shared_coeffs, basis, c);
                    if (tap.gate > 0.0f)
                        raw_c = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, c), raw_c);
                    if (has_res) {
                        float slope;
                        const float rad = core::sky_radiance(raw_c, &slope);
                        if (have_photo_g && isfinite(slope))
                            g[c] = slope * photo_g[c];
                        if (direct_sample_valid) {
                            const float tgt = direct_target[static_cast<size_t>(c) * n + idx];
                            const float raw_pred = rad * direct_gain;
                            if (!isfinite(tgt) || !isfinite(raw_pred) || !isfinite(slope)) {
                                direct_sample_valid = false;
                            } else if (!(tgt >= 0.985f && raw_pred >= 0.985f)) {
                                // Censored highlight match: never darken saturated sky when both
                                // exposure-adjusted prediction and photograph are already clipped.
                                const float pred = fminf(1.0f, raw_pred);
                                const float diff = fminf(fmaxf(pred - tgt, -0.5f), 0.5f);
                                g_direct[c] = slope * direct_gain * diff * inv_3n;
                            }
                        }
                    } else if (have_photo_g) {
                        g[c] = (raw_c > 0.0f || (allow_negative_recovery && photo_g[c] < 0.0f)) ? photo_g[c] : 0.0f;
                    }
                }
                if (!direct_sample_valid) {
                    g_direct[0] = g_direct[1] = g_direct[2] = 0.0f;
                }
                if (have_photo_g) {
#pragma unroll
                    for (int k = 0; k < K; ++k) {
#pragma unroll
                        for (int c = 0; c < 3; ++c)
                            acc[3 * k + c] = fmaf(g[c], basis[k], acc[3 * k + c]);
                    }
                }
                // Allow the sky residual map to learn on explicitly masked open-sky rays even
                // through translucent or opaque sky cards: when foreground alpha > 0.35 blocks
                // compositing gradients on certified radiometrically-safe open sky, direct_res_open
                // feeds the target photo color straight into the residual map to break the
                // opaque-card self-reinforcement loop.
                const bool photo_res_ok = have_photo_g || (photo_w > 0.0f && photo_g_finite);
                const bool open_sky_res_eligible =
                    (residual.el_min <= -kHalfPiF)
                        ? (has_explicit_sky_mask ? (open_share >= 0.95f && ((photo_res_ok && photo_w > 0.35f) || direct_sample_valid))
                                                 : (photo_res_ok && photo_w > 0.97f))
                        : ((photo_res_ok && photo_w > 0.35f) || direct_sample_valid);
                if (learn_res && tap.gate > 0.0f && open_sky_res_eligible) {
                    const float eff_hit_w = direct_sample_valid ? fmaxf(photo_w, 0.5f * open_share) : photo_w;
                    const float h00 = eff_hit_w * tap.gate * tap.w00;
                    const float h10 = eff_hit_w * tap.gate * tap.w10;
                    const float h01 = eff_hit_w * tap.gate * tap.w01;
                    const float h11 = eff_hit_w * tap.gate * tap.w11;
                    if (h00 > 0.0f)
                        atomicAdd(&residual_hits[tap.i00], h00);
                    if (h10 > 0.0f)
                        atomicAdd(&residual_hits[tap.i10], h10);
                    if (h01 > 0.0f)
                        atomicAdd(&residual_hits[tap.i01], h01);
                    if (h11 > 0.0f)
                        atomicAdd(&residual_hits[tap.i11], h11);
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        const float gc = (g[c] + g_direct[c]) * tap.gate;
                        if (gc != 0.0f) {
                            if (tap.w00 > 0.0f)
                                atomicAdd(&grad_residual[tap.i00 * 3 + c], gc * tap.w00);
                            if (tap.w10 > 0.0f)
                                atomicAdd(&grad_residual[tap.i10 * 3 + c], gc * tap.w10);
                            if (tap.w01 > 0.0f)
                                atomicAdd(&grad_residual[tap.i01 * 3 + c], gc * tap.w01);
                            if (tap.w11 > 0.0f)
                                atomicAdd(&grad_residual[tap.i11 * 3 + c], gc * tap.w11);
                        }
                    }
                }
            }

            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const float sum = lfs::core::warp_ops::warp_reduce_sum(acc[i]);
                if (lane == 0)
                    partial[warp][i] = sum;
            }
            __syncthreads();
            for (int i = threadIdx.x; i < V; i += blockDim.x) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w)
                    sum += partial[w][i];
                atomicAdd(&grad_coeffs[i], sum);
            }
        }

        __global__ void __launch_bounds__(64) background_sh_adam_kernel(
            float* __restrict__ state,
            float* __restrict__ grad,
            const float* __restrict__ c_init,
            const float* __restrict__ y_sphere,
            const int num_coeffs,
            const BackgroundShAdam adam) {
            const int n = 3 * num_coeffs;
            const int i = static_cast<int>(threadIdx.x);
            __shared__ float s_param[3 * sky::kMaxCoeffs];
            if (i < n)
                s_param[i] = state[i];
            __syncthreads();
            if (i >= n)
                return;

            const int k = i / 3;
            const int c = i - 3 * k;
            const float c_val = s_param[i];
            float g = grad[i];

            if (adam.lambda_anc > 0.0f) {
                const float anchor = c_init != nullptr ? c_init[i] : 0.0f;
                g = fmaf(adam.lambda_anc, c_val - anchor, g);
            }
            if (adam.lambda_lap > 0.0f && k > 0) {
                // Dirichlet spherical energy weight l(l + 1): 2 (l=1), 6 (l=2), 12 (l=3).
                const float ell = k < 4 ? 2.0f : (k < 9 ? 6.0f : 12.0f);
                g = fmaf(adam.lambda_lap * ell, c_val, g);
            }
            if ((adam.lambda_floor > 0.0f || adam.lambda_lower_soft > 0.0f) && y_sphere != nullptr) {
                constexpr float kInvFloorSamples = 1.0f / static_cast<float>(kBackgroundShFloorSamples);
                constexpr float kInvLowerCapCount = 1.0f / static_cast<float>(kBackgroundShLowerCapCount);
                float floor_sum = 0.0f;
                float lower_sum = 0.0f;
                for (int m = 0; m < kBackgroundShFloorSamples; ++m) {
                    const float* const ym = y_sphere + m * num_coeffs;
                    float raw = sky::kColorOffset;
                    for (int j = 0; j < num_coeffs; ++j)
                        raw = fmaf(s_param[3 * j + c], ym[j], raw);
                    if (adam.lambda_floor > 0.0f) {
                        const float deficit = adam.floor_min - raw;
                        if (deficit > 0.0f)
                            floor_sum = fmaf(-deficit, ym[k], floor_sum);
                    }
                    if (adam.lambda_lower_soft > 0.0f &&
                        m >= kBackgroundShLowerCapStart &&
                        m < kBackgroundShLowerCapStart + kBackgroundShLowerCapCount) {
                        lower_sum = fmaf(raw - adam.lower_target, ym[k], lower_sum);
                    }
                }
                if (adam.lambda_floor > 0.0f)
                    g = fmaf(adam.lambda_floor * kInvFloorSamples, floor_sum, g);
                if (adam.lambda_lower_soft > 0.0f)
                    g = fmaf(adam.lambda_lower_soft * kInvLowerCapCount, lower_sum, g);
            }

            grad[i] = 0.0f;
            if (!isfinite(g))
                return;
            float* const exp_avg = state + n;
            float* const exp_avg_sq = state + 2 * n;
            const float m = adam.beta1 * exp_avg[i] + (1.0f - adam.beta1) * g;
            const float v = adam.beta2 * exp_avg_sq[i] + (1.0f - adam.beta2) * g * g;
            exp_avg[i] = m;
            exp_avg_sq[i] = v;
            const float lr = k == 0 ? adam.lr_dc : adam.lr_rest;
            const float updated = c_val - lr * (m * adam.bias_correction1_rcp) /
                                              (sqrtf(v) * adam.bias_correction2_sqrt_rcp + adam.eps);
            if (isfinite(updated))
                state[i] = updated;
        }

        void check_inputs(const float* coeffs, const int degree, const BackgroundShCamera& camera) {
            LFS_ASSERT_MSG(coeffs != nullptr, "sky coefficients must not be null");
            LFS_ASSERT_MSG(degree >= 0 && degree <= sky::kMaxDegree, "sky degree must be within 0..3");
            LFS_ASSERT_MSG(camera.world_to_camera != nullptr, "sky world-to-camera pointer must not be null");
            LFS_ASSERT_MSG(camera.width > 0 && camera.height > 0, "sky render dimensions must be positive");
            const bool needs_focal = camera.model != sky::kModelOrtho && camera.model != sky::kModelEquirectangular;
            LFS_ASSERT_MSG(!needs_focal || (std::isfinite(camera.fx) && camera.fx > 0.0f &&
                                            std::isfinite(camera.fy) && camera.fy > 0.0f &&
                                            std::isfinite(camera.cx) && std::isfinite(camera.cy)),
                           "sky camera intrinsics must be finite with positive focal lengths");
        }

        [[nodiscard]] int blocks_for(const BackgroundShCamera& camera, const int cap) {
            const size_t pixels = static_cast<size_t>(camera.width) * camera.height;
            return static_cast<int>(std::min<size_t>((pixels + kThreads - 1) / kThreads, static_cast<size_t>(cap)));
        }

        using ForwardKernel = void (*)(const float*, BackgroundShCamera, BackgroundShMask, const float*, SkyResidualGrid, float*);
        using BackwardKernel = void (*)(const float*, BackgroundShCamera, BackgroundShMask, const float*, const float*,
                                        float*, bool, SkyResidualGrid, float*, float*, PhotoCHW, const float*, const float*);

        template <bool Rolling>
        constexpr ForwardKernel kForwardKernels[] = {
            background_sh_forward_kernel<0, Rolling>, background_sh_forward_kernel<1, Rolling>, background_sh_forward_kernel<2, Rolling>,
            background_sh_forward_kernel<3, Rolling>};
        template <bool Rolling>
        constexpr BackwardKernel kBackwardKernels[] = {
            background_sh_backward_kernel<0, Rolling>, background_sh_backward_kernel<1, Rolling>, background_sh_backward_kernel<2, Rolling>,
            background_sh_backward_kernel<3, Rolling>};
        static_assert(sizeof(kForwardKernels<false>) / sizeof(kForwardKernels<false>[0]) == sky::kMaxDegree + 1);
        static_assert(sizeof(kBackwardKernels<false>) / sizeof(kBackwardKernels<false>[0]) == sky::kMaxDegree + 1);

        __device__ float3 sky_base(const SkyResidualGrid& grid, const float* coeffs, int degree, int x, int y);

        // Pre-pass: accumulate anisotropic TV gradient into grad[p] from read-only state before Adam
        // mutates state in place, avoiding cross-block read/write races on neighbor texels.
        __global__ void __launch_bounds__(kThreads) background_sh_res_tv_grad_kernel(
            const float* __restrict__ state,
            float* __restrict__ grad,
            const float* __restrict__ hits,
            const int W,
            const int H,
            const SkyResidualAdam adam) {
            const size_t n_tex = static_cast<size_t>(W) * static_cast<size_t>(H);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n_tex)
                return;

            const int x = static_cast<int>(idx % static_cast<size_t>(W));
            const int y = static_cast<int>(idx / static_cast<size_t>(W));
            const float el_span = fmaxf(kHalfPiF - adam.el_min, 1e-4f);
            const float el = adam.el_min + (static_cast<float>(y) / fmaxf(static_cast<float>(H - 1), 1.0f)) * el_span;
            const float cos_el = fmaxf(cosf(el), 0.05f);
            if (hits[idx] < adam.min_hits * cos_el)
                return;

            const int xl = (x + W - 1) % W;
            const int xr = (x + 1) % W;
            const int yd = max(0, y - 1);
            const int yu = min(H - 1, y + 1);
            const float inv_cos = 1.0f / fmaxf(cosf(el), 0.12f);

            const size_t il = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(xl)) * 3u;
            const size_t ir = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(xr)) * 3u;
            const size_t id = (static_cast<size_t>(yd) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
            const size_t iu = (static_cast<size_t>(yu) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;

            float rc[3], rl[3], rr[3], rd[3], ru[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                rc[c] = state[idx * 3u + c];
                rl[c] = state[il + c];
                rr[c] = state[ir + c];
                rd[c] = state[id + c];
                ru[c] = state[iu + c];
            }

            // Constrain the sum, including chromatic drift orthogonal to a common RGB offset.
            // Scale spherical regularizers by solid angle dOmega ~ cos(el) to match data gradients
            // across latitudes so high-elevation clouds are not over-damped relative to the horizon.
            const float trust = smoothstep_f(0.5f, 3.f, adam.confidence ? adam.confidence[idx] : (hits[idx] / cos_el));
            const float weak = 1.f - trust;
            if (adam.coefficients && adam.reference) {
                const auto base = sky_base(adam.grid, adam.coefficients, adam.degree, x, y);
                const auto ref = sky_base(adam.grid, adam.reference, adam.degree, x, y);
                const float rgb[3] = {base.x + rc[0], base.y + rc[1], base.z + rc[2]};
                const float delta[3] = {rgb[0] - ref.x, rgb[1] - ref.y, rgb[2] - ref.z};
                const float mean = (delta[0] + delta[1] + delta[2]) / 3.f;
                for (int c = 0; c < 3; ++c) {
                    const float range = rgb[c] - fminf(1.f, fmaxf(0.08f, rgb[c]));
                    grad[idx * 3u + c] += cos_el * (2.e-5f * range +
                                                    (0.5e-6f + weak * 2.e-6f) * (delta[c] + (delta[c] - mean)));
                }
            }
            const float eps2 = adam.tv_eps * adam.tv_eps;
            float n2_l = 0.0f, n2_r = 0.0f, n2_d = 0.0f, n2_u = 0.0f;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float dl = (rc[c] - rl[c]) * inv_cos;
                const float dr = (rc[c] - rr[c]) * inv_cos;
                const float dd = rc[c] - rd[c];
                const float du = rc[c] - ru[c];
                n2_l += dl * dl;
                n2_r += dr * dr;
                n2_d += dd * dd;
                n2_u += du * du;
            }
            const float wl = rsqrtf(n2_l + eps2) * inv_cos;
            const float wr = rsqrtf(n2_r + eps2) * inv_cos;
            const float wd = (y > 0) ? rsqrtf(n2_d + eps2) : 0.0f;
            const float wu = (y + 1 < H) ? rsqrtf(n2_u + eps2) : 0.0f;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const size_t p = idx * 3u + static_cast<size_t>(c);
                const float g_tv =
                    adam.lambda_tv * cos_el * (1.f + 0.5f * weak) *
                    (wl * (rc[c] - rl[c]) + wr * (rc[c] - rr[c]) + wd * (rc[c] - rd[c]) + wu * (rc[c] - ru[c]));
                grad[p] += g_tv;
            }
        }

        __global__ void __launch_bounds__(kThreads) background_sh_res_adam_kernel(
            float* __restrict__ state,
            float* __restrict__ grad,
            float* __restrict__ hits,
            const int W,
            const int H,
            const SkyResidualAdam adam) {
            const size_t n_tex = static_cast<size_t>(W) * static_cast<size_t>(H);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n_tex)
                return;

            const int y = static_cast<int>(idx / static_cast<size_t>(W));
            const float el_span = fmaxf(kHalfPiF - adam.el_min, 1e-4f);
            const float el = adam.el_min + (static_cast<float>(y) / fmaxf(static_cast<float>(H - 1), 1.0f)) * el_span;
            const float cos_el = fmaxf(cosf(el), 0.05f);
            const float eff_min_hits = adam.min_hits * cos_el;

            const size_t stride_state = n_tex * 3u;
            const float hit = hits[idx];
            hits[idx] = 0.0f;
            if (adam.confidence) {
                // Cap each view's influence independently of focal length and equirectangular
                // latitude shrinkage cos(el). Finite memory lets old observations expire.
                const float weight = hit >= eff_min_hits ? fminf(1.f, hit / cos_el) : 0.f;
                // Limit memory to one pass so a frequently revisited
                // photograph cannot indefinitely certify its own residual.
                const float decay = 1.f - 1.f / fminf(2000.f, fmaxf(1.f, adam.view_count));
                adam.confidence[idx] = adam.confidence[idx] * decay + weight;
            }

            const float trust = smoothstep_f(0.5f, 3.f, adam.confidence ? adam.confidence[idx] : (hit / cos_el));
            if (hit < eff_min_hits) {
                for (int c = 0; c < 3; ++c) {
                    const size_t p = idx * 3u + static_cast<size_t>(c);
                    state[p] *= adam.unhit_decay + (1.f - adam.unhit_decay) * trust;
                    grad[p] = 0.0f;
                }
                return;
            }

            float* const exp_avg = state + stride_state;
            float* const exp_avg_sq = state + 2u * stride_state;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const size_t p = idx * 3u + static_cast<size_t>(c);
                const float rc = state[p];
                // Regularize weakly observed cells (trust < 1) toward the smooth harmonic
                // completion so single-photograph boundaries cannot ring, while letting
                // multi-view confirmed sky (trust -> 1) preserve sharp cloud detail.
                const float disagreement = adam.consensus ? rc - adam.consensus[p] : 0.f;
                const float g = grad[p] + adam.lambda_l2 * cos_el * (2.f - trust) * rc +
                                adam.repeat * (1.f - trust) * fminf(hit, 4.0f * cos_el) * disagreement / n_tex;
                grad[p] = 0.0f;
                if (!isfinite(g))
                    continue;
                const float m = adam.beta1 * exp_avg[p] + (1.0f - adam.beta1) * g;
                const float v = adam.beta2 * exp_avg_sq[p] + (1.0f - adam.beta2) * g * g;
                exp_avg[p] = m;
                exp_avg_sq[p] = v;
                const float updated =
                    rc - adam.lr * (m * adam.bias_correction1_rcp) /
                             (sqrtf(v) * adam.bias_correction2_sqrt_rcp + adam.eps);
                if (isfinite(updated))
                    state[p] = fminf(fmaxf(updated, -1.5f), 4.0f);
            }
        }

        __global__ void __launch_bounds__(kThreads) bake_sky_residual_kernel(
            const SkyResidualGrid res,
            float* __restrict__ out_baked) {
            const size_t n_tex = static_cast<size_t>(res.width) * static_cast<size_t>(res.height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n_tex)
                return;
            const int x = static_cast<int>(idx % static_cast<size_t>(res.width));
            const int y = static_cast<int>(idx / static_cast<size_t>(res.width));
            const float el_span = fmaxf(kHalfPiF - res.el_min, 1e-4f);
            const float el = res.el_min + (static_cast<float>(y) / fmaxf(static_cast<float>(res.height - 1), 1.0f)) * el_span;
            const float az = (static_cast<float>(x) + 0.5f) / static_cast<float>(res.width) * (2.0f * kPiF) - kPiF;
            const float w_el = res.el_min <= -kHalfPiF ? 1.f : smoothstep_f(-0.02f, 0.06f, el);
            float w_prior = 1.0f;
            if (res.prior_p != nullptr && res.prior_az_bins > 0 && res.prior_el_bins > 0) {
                const float p_val = sample_prior_p_bilinear(res.prior_p, res.prior_az_bins, res.prior_el_bins, az, el);
                w_prior = smoothstep_f(0.10f, 0.35f, p_val);
                // Match compute_sky_res_tap: allow high-elevation clouds/sun even where parallax prior is sparse.
                w_prior = fmaxf(w_prior, smoothstep_f(0.16f, 0.26f, el));
            }
            const float gate = res.strength * w_el * w_prior;
#pragma unroll
            for (int c = 0; c < 3; ++c)
                out_baked[idx * 3u + c] = gate * res.res_rgb[idx * 3u + c];
        }

        constexpr uint8_t kCellSupport = 1u;
        constexpr uint8_t kCellOverhead = 2u;
        constexpr uint8_t kCellFiniteF = 4u;
        constexpr uint8_t kCellOpenAperture = 8u;
        // Unsupported in-frame cell holding two or more distant landmarks low over the horizon.
        constexpr uint8_t kCellLandscape = 16u;
        constexpr uint32_t kPatchHasDomeColor = 1u << 26;
        constexpr uint32_t kPatchValidSupport = 1u << 27;

        __device__ inline bool pixel_in_lens(const BackgroundShCamera& cam, const int px, const int py) {
            if (!cam.calibrated)
                return true;
            if (cam.ray_lut) {
                const int stride = cam.ray_stride ? cam.ray_stride : cam.width;
                float3 unused{};
                return decode_oct_ray(cam.ray_lut[static_cast<size_t>(py) * stride + px], unused);
            }
            float d[3];
            return calibrated_camera_ray(cam, px, py, d);
        }

        // Project frozen SfM landmarks into a resolution-scaled 2x-extent depth-buffered support grid,
        // plus near-top / near-bottom off-frame edge bins so close-up walls still see their roofline.
        // Landmarks past max_finite_depth stay out of that grid. In frame they count as distant landscape
        // in landscape_hits instead, out to 4x max_finite_depth at elevations up to +3 degrees, fading back
        // to max_finite_depth by +5 degrees.
        template <bool Rolling>
        __global__ void __launch_bounds__(kThreads) project_support_field_kernel(
            BackgroundShCamera cam,
            float3 up,
            const float* __restrict__ points,
            const int count,
            const int sup_px,
            const int scols,
            const int srows,
            const int off_x,
            const int off_y,
            const float max_finite_depth,
            uint32_t* __restrict__ sup_count,
            uint32_t* __restrict__ sup_zmin_bits,
            uint32_t* __restrict__ edge_hits,
            float* __restrict__ landscape_hits,
            const int cols,
            const int rows,
            uint32_t* __restrict__ patch_sup) {
            __shared__ float m[12];
            if (threadIdx.x < 12)
                m[threadIdx.x] = cam.world_to_camera[threadIdx.x];
            __syncthreads();

            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= count)
                return;
            const float x = points[3 * i];
            const float y = points[3 * i + 1];
            const float z = points[3 * i + 2];
            constexpr float min_depth = 1e-3f;
            const float X = m[0] * x + m[1] * y + m[2] * z + m[3];
            const float Y = m[4] * x + m[5] * y + m[6] * z + m[7];
            const float Z = m[8] * x + m[9] * y + m[10] * z + m[11];
            float2 uv{};
            float depth = 0.0f;
            float3 center{};
            if constexpr (Rolling) {
                if (!rolling_project(cam, make_float3(x, y, z), uv, depth, center))
                    return;
            } else if (!project_camera_point(cam, make_float3(X, Y, Z), uv, depth)) {
                return;
            }
            if (!(depth > min_depth) || !isfinite(depth))
                return;
            const float u = uv.x;
            const float v = uv.y;
            const float inv_sup = 1.0f / static_cast<float>(sup_px);
            if (max_finite_depth > 0.0f && depth > max_finite_depth) {
                if (!(u >= 0.0f && u < static_cast<float>(cam.width) && v >= 0.0f && v < static_cast<float>(cam.height)))
                    return;
                float world[3];
                float d2;
                if constexpr (Rolling) {
                    world[0] = x - center.x;
                    world[1] = y - center.y;
                    world[2] = z - center.z;
                    d2 = world[0] * world[0] + world[1] * world[1] + world[2] * world[2];
                } else {
                    const float local[3] = {X, Y, Z};
                    sky::world_direction<float>(m, local, world);
                    d2 = X * X + Y * Y + Z * Z;
                }
                const float far_limit = 4.0f * max_finite_depth;
                if (!isfinite(d2) || d2 > far_limit * far_limit)
                    return;
                const float el = (world[0] * up.x + world[1] * up.y + world[2] * up.z) * rsqrtf(d2);
                constexpr float sin3 = 0.05233596f;
                constexpr float sin5 = 0.08715574f;
                const float limit = max_finite_depth * (4.0f - 3.0f * smoothstep_f(sin3, sin5, el));
                if (d2 <= limit * limit) {
                    const int sx = min(scols - 1, static_cast<int>(u * inv_sup));
                    const int sy = min(srows - 1, static_cast<int>(v * inv_sup));
                    atomicAdd(&landscape_hits[sy * scols + sx], 1.0f);
                }
                return;
            }
            const int scols_ex = scols + 2 * off_x;
            const int srows_ex = srows + 2 * off_y;
            const float gx_f = floorf(u * inv_sup) + static_cast<float>(off_x);
            const float gy_f = floorf(v * inv_sup) + static_cast<float>(off_y);
            if (gx_f >= 0.0f && gx_f < static_cast<float>(scols_ex) &&
                gy_f >= 0.0f && gy_f < static_cast<float>(srows_ex)) {
                const int gx = static_cast<int>(gx_f);
                const int gy = static_cast<int>(gy_f);
                const int gidx = gy * scols_ex + gx;
                atomicAdd(&sup_count[gidx], 1u);
                atomicMin(&sup_zmin_bits[gidx], __float_as_uint(depth));
            }
            if (patch_sup != nullptr &&
                u >= 0.0f && u < static_cast<float>(cam.width) &&
                v >= 0.0f && v < static_cast<float>(cam.height)) {
                const int px = min(cols - 1, static_cast<int>(u) / kSupportPatch);
                const int py = min(rows - 1, static_cast<int>(v) / kSupportPatch);
                const int cell = py * cols + px;
                atomicOr(&patch_sup[cell >> 5], 1u << (cell & 31));
            }
            if ((!cam.calibrated || cam.model == sky::kModelPinhole) &&
                u >= 0.0f && u < static_cast<float>(cam.width)) {
                const int sx = min(scols - 1, max(0, static_cast<int>(u * inv_sup)));
                const float h_f = static_cast<float>(cam.height);
                if (v >= -0.35f * h_f && v < 0.0f) {
                    atomicAdd(&edge_hits[sx], 1u);
                } else if (v >= h_f && v < 1.35f * h_f) {
                    atomicAdd(&edge_hits[scols + sx], 1u);
                }
            }
        }

        // Per support cell: compute direct support, overhead support (along gravity up in the column),
        // and planar finite-surface interior F via 16-ray inverse-depth plane fitting on the 2x grid.
        template <bool Rolling>
        __global__ void __launch_bounds__(kThreads) compute_finite_field_kernel(
            BackgroundShCamera cam,
            float3 up,
            const int sup_px,
            const int scols,
            const int srows,
            const int off_x,
            const int off_y,
            const float max_finite_depth,
            const uint32_t* __restrict__ sup_count,
            const uint32_t* __restrict__ sup_zmin_bits,
            const uint32_t* __restrict__ edge_hits,
            const float* __restrict__ landscape_hits,
            uint8_t* __restrict__ cell_flags,
            float* __restrict__ cell_plane_z) {
            __shared__ float m[12];
            __shared__ int projected_up_inside;
            if (threadIdx.x < 12)
                m[threadIdx.x] = cam.world_to_camera[threadIdx.x];
            __syncthreads();

            if (threadIdx.x == 0) {
                const float up_x = m[0] * up.x + m[1] * up.y + m[2] * up.z;
                const float up_y = m[4] * up.x + m[5] * up.y + m[6] * up.z;
                const float up_z = m[8] * up.x + m[9] * up.y + m[10] * up.z;
                projected_up_inside = 0;
                float2 up_uv{};
                float up_d = 0.0f;
                if (project_camera_point(cam, make_float3(up_x, up_y, up_z), up_uv, up_d)) {
                    projected_up_inside = isfinite(up_uv.x) && isfinite(up_uv.y) &&
                                          up_uv.x >= 0.0f && up_uv.x < static_cast<float>(cam.width) &&
                                          up_uv.y >= 0.0f && up_uv.y < static_cast<float>(cam.height);
                }
            }
            __syncthreads();

            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= scols * srows)
                return;
            const int sx = idx % scols;
            const int sy = idx / scols;
            const int scols_ex = scols + 2 * off_x;
            const int srows_ex = srows + 2 * off_y;
            const int gx = sx + off_x;
            const int gy = sy + off_y;

            const bool has_sup = sup_count[gy * scols_ex + gx] > 0u;
            uint8_t flags = has_sup ? kCellSupport : 0u;
            // Distant landscape only tightens the neutral band: it never enters the support counts, depths and
            // edge bins behind direct support, overhead protection and plane fitting.
            if (!has_sup && landscape_hits[idx] >= 2.0f)
                flags |= kCellLandscape;

            auto is_finite_cell = [&](const int cx_g, const int cy_g) -> bool {
                const int gidx = cy_g * scols_ex + cx_g;
                if (sup_count[gidx] < 2u)
                    return false;
                if (max_finite_depth > 0.0f) {
                    const float z = __uint_as_float(sup_zmin_bits[gidx]);
                    if (!(z > 0.0f) || z > max_finite_depth)
                        return false;
                }
                return true;
            };

            auto cell_elev = [&](const int px_cell, const int py_cell, float& out_elev) -> bool {
                const float px_f = (static_cast<float>(px_cell) + 0.5f) * static_cast<float>(sup_px);
                const float py_f = (static_cast<float>(py_cell) + 0.5f) * static_cast<float>(sup_px);
                float local[3];
                if (cam.calibrated) {
                    const int pxi = min(cam.width - 1, max(0, static_cast<int>(floorf(px_f))));
                    const int pyi = min(cam.height - 1, max(0, static_cast<int>(floorf(py_f))));
                    if (!calibrated_camera_ray(cam, pxi, pyi, local))
                        return false;
                } else {
                    local[0] = (px_f - cam.cx) / cam.fx;
                    local[1] = (py_f - cam.cy) / cam.fy;
                    local[2] = 1.0f;
                }
                float w[3];
                world_ray<Rolling>(cam, m, px_f, py_f, local, w);
                out_elev = (up.x * w[0] + up.y * w[1] + up.z * w[2]) *
                           rsqrtf(fmaxf(w[0] * w[0] + w[1] * w[1] + w[2] * w[2], 1e-20f));
                return true;
            };

            // Check overhead support along dominant gravity-up image axis (supports both upright/inverted
            // landscape shots and 90-degree rolled portrait cameras). A connected roofline cell (>=1
            // adjacent perpendicular finite cell) counts as a solid roof eave (2 votes), while isolated
            // 1-cell SfM outliers require >=2 cells.
            float de_y = 0.0f;
            float de_x = 0.0f;
            bool can_overhead_y = false;
            bool can_overhead_x = false;
            if (!projected_up_inside) {
                float e_top = 0.0f, e_bot = 0.0f, e_left = 0.0f, e_right = 0.0f;
                if (cell_elev(sx, 0, e_top) && cell_elev(sx, srows - 1, e_bot)) {
                    de_y = e_top - e_bot;
                    can_overhead_y = true;
                }
                if (cell_elev(0, sy, e_left) && cell_elev(scols - 1, sy, e_right)) {
                    de_x = e_left - e_right;
                    can_overhead_x = true;
                }
            }
            int above_cnt = 0;
            if (!projected_up_inside && can_overhead_y && (!can_overhead_x || fabsf(de_y) >= fabsf(de_x))) {
                auto has_horiz_finite_neighbor = [&](const int cy_g) -> bool {
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int ny = cy_g + dy;
                        if (ny < 0 || ny >= srows_ex)
                            continue;
                        if (gx > 0 && is_finite_cell(gx - 1, ny))
                            return true;
                        if (gx + 1 < scols_ex && is_finite_cell(gx + 1, ny))
                            return true;
                    }
                    return false;
                };
                const bool top_down = (de_y >= 0.0f);
                above_cnt = ((top_down ? edge_hits[sx] : edge_hits[scols + sx]) >= 3u) ? 3 : 0;
                if (top_down) {
                    for (int ry = 0; ry < sy && above_cnt < 2; ++ry) {
                        const int cy_g = ry + off_y;
                        if (is_finite_cell(gx, cy_g))
                            above_cnt += has_horiz_finite_neighbor(cy_g) ? 2 : 1;
                    }
                } else {
                    for (int ry = srows - 1; ry > sy && above_cnt < 2; --ry) {
                        const int cy_g = ry + off_y;
                        if (is_finite_cell(gx, cy_g))
                            above_cnt += has_horiz_finite_neighbor(cy_g) ? 2 : 1;
                    }
                }
            } else if (!projected_up_inside && can_overhead_x) {
                auto has_vert_finite_neighbor = [&](const int cx_g) -> bool {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = cx_g + dx;
                        if (nx < 0 || nx >= scols_ex)
                            continue;
                        if (gy > 0 && is_finite_cell(nx, gy - 1))
                            return true;
                        if (gy + 1 < srows_ex && is_finite_cell(nx, gy + 1))
                            return true;
                    }
                    return false;
                };
                const bool left_to_right = (de_x >= 0.0f);
                if (left_to_right) {
                    for (int rx = 0; rx < sx && above_cnt < 2; ++rx) {
                        const int cx_g = rx + off_x;
                        if (is_finite_cell(cx_g, gy))
                            above_cnt += has_vert_finite_neighbor(cx_g) ? 2 : 1;
                    }
                } else {
                    for (int rx = scols - 1; rx > sx && above_cnt < 2; --rx) {
                        const int cx_g = rx + off_x;
                        if (is_finite_cell(cx_g, gy))
                            above_cnt += has_vert_finite_neighbor(cx_g) ? 2 : 1;
                    }
                }
            }
            if (above_cnt >= 2)
                flags |= kCellOverhead;

            // Planar finite-surface interior F (unsupported cells only).
            // Fits 1/depth = n . q where q = (u, v, 1) on ideal pinhole, (r_x/r_z, r_y/r_z, 1) on
            // calibrated distorted pinhole, and unit ray (r_x, r_y, r_z) on calibrated fisheye
            // (exact for radial depth P = d * r_unit even across theta >= 90 deg).
            float plane_z = 0.0f;
            auto cell_ray_basis = [&](const int cell_gx, const int cell_gy,
                                      float& q0, float& q1, float& q2) -> bool {
                if (!cam.calibrated) {
                    q0 = static_cast<float>(cell_gx - gx);
                    q1 = static_cast<float>(cell_gy - gy);
                    q2 = 1.0f;
                    return true;
                }
                const int hsx = cell_gx - off_x;
                const int hsy = cell_gy - off_y;
                const float px_f = (static_cast<float>(hsx) + 0.5f) * static_cast<float>(sup_px);
                const float py_f = (static_cast<float>(hsy) + 0.5f) * static_cast<float>(sup_px);
                if (hsx >= 0 && hsx < scols && hsy >= 0 && hsy < srows) {
                    const int pxi = min(cam.width - 1, max(0, static_cast<int>(floorf(px_f))));
                    const int pyi = min(cam.height - 1, max(0, static_cast<int>(floorf(py_f))));
                    float cr[3];
                    if (!calibrated_camera_ray(cam, pxi, pyi, cr))
                        return false;
                    if (cam.model == sky::kModelPinhole) {
                        if (!(cr[2] > 1e-4f))
                            return false;
                        q0 = cr[0] / cr[2];
                        q1 = cr[1] / cr[2];
                        q2 = 1.0f;
                        return true;
                    }
                    const float inv_n = rsqrtf(fmaxf(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2], 1e-20f));
                    q0 = cr[0] * inv_n;
                    q1 = cr[1] * inv_n;
                    q2 = cr[2] * inv_n;
                    return true;
                }
                if (cam.model != sky::kModelPinhole || !(cam.radial_limit > 0.0f))
                    return false;
                float3 d{};
                if (!parent::unproject(calibrated_lens(cam), px_f, py_f, cam.radial_limit, d) || !(d.z > 1e-4f))
                    return false;
                q0 = d.x / d.z;
                q1 = d.y / d.z;
                q2 = 1.0f;
                return true;
            };

            // Planar finite-surface interior F: run for unsupported cells AND partially supported
            // coarse cells (sup_px > kSupportPatch) so unsupported fine subpatches inside a
            // coarse cell on a real wall/roof still receive planar finite-interior protection.
            float cq0 = 0.0f, cq1 = 0.0f, cq2 = 1.0f;
            if ((!has_sup || sup_px > kSupportPatch) && cell_ray_basis(gx, gy, cq0, cq1, cq2)) {
                constexpr float kRayDx[16] = {
                    1.0000000f, 0.9238795f, 0.7071068f, 0.3826834f,
                    0.0000000f, -0.3826834f, -0.7071068f, -0.9238795f,
                    -1.0000000f, -0.9238795f, -0.7071068f, -0.3826834f,
                    0.0000000f, 0.3826834f, 0.7071068f, 0.9238795f};
                constexpr float kRayDy[16] = {
                    0.0000000f, 0.3826834f, 0.7071068f, 0.9238795f,
                    1.0000000f, 0.9238795f, 0.7071068f, 0.3826834f,
                    0.0000000f, -0.3826834f, -0.7071068f, -0.9238795f,
                    -1.0000000f, -0.9238795f, -0.7071068f, -0.3826834f};
                int hit_cell[16];
                uint32_t hit_k_mask[16];
                float hit_q0[16], hit_q1[16], hit_q2[16], hit_w[16];
                int nh = 0;
                for (int k = 0; k < 16; ++k) {
                    const float dx = kRayDx[k];
                    const float dy = kRayDy[k];
                    for (int s = 1; s <= 24; ++s) {
                        const int nx = gx + __float2int_rn(dx * static_cast<float>(s));
                        const int ny = gy + __float2int_rn(dy * static_cast<float>(s));
                        if (nx < 0 || nx >= scols_ex || ny < 0 || ny >= srows_ex)
                            break;
                        if (is_finite_cell(nx, ny)) {
                            const int cid = ny * scols_ex + nx;
                            const float z = __uint_as_float(sup_zmin_bits[cid]);
                            if (z > 0.0f) {
                                int dup = -1;
                                for (int h = 0; h < nh; ++h) {
                                    if (hit_cell[h] == cid) {
                                        dup = h;
                                        break;
                                    }
                                }
                                if (dup >= 0) {
                                    hit_k_mask[dup] |= (1u << k);
                                } else {
                                    float b0 = 0.0f, b1 = 0.0f, b2 = 1.0f;
                                    if (cell_ray_basis(nx, ny, b0, b1, b2)) {
                                        hit_cell[nh] = cid;
                                        hit_k_mask[nh] = (1u << k);
                                        hit_q0[nh] = b0;
                                        hit_q1[nh] = b1;
                                        hit_q2[nh] = b2;
                                        hit_w[nh] = 1.0f / z;
                                        ++nh;
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
                if (nh >= 5) {
                    constexpr float kRelTol = 0.06f;
                    const float min_det = cam.calibrated ? 1e-6f : 1e-3f;
                    uint32_t best_mask = 0u;
                    int best_cnt = 0;
                    for (int t = 0; t < 24; ++t) {
                        const int i0 = t % nh;
                        const int pass = t / nh;
                        const int i1 = (i0 + max(1, nh / 3) + pass) % nh;
                        const int i2 = (i0 + max(2, (2 * nh) / 3) + 2 * pass) % nh;
                        if (i0 == i1 || i1 == i2 || i0 == i2)
                            continue;
                        const float x0 = hit_q0[i0], y0 = hit_q1[i0], z0 = hit_q2[i0], w0 = hit_w[i0];
                        const float x1 = hit_q0[i1], y1 = hit_q1[i1], z1 = hit_q2[i1], w1 = hit_w[i1];
                        const float x2 = hit_q0[i2], y2 = hit_q1[i2], z2 = hit_q2[i2], w2 = hit_w[i2];
                        const float c12x = y1 * z2 - z1 * y2;
                        const float c12y = z1 * x2 - x1 * z2;
                        const float c12z = x1 * y2 - y1 * x2;
                        const float det = x0 * c12x + y0 * c12y + z0 * c12z;
                        if (fabsf(det) < min_det)
                            continue;
                        const float c20x = y2 * z0 - z2 * y0;
                        const float c20y = z2 * x0 - x2 * z0;
                        const float c20z = x2 * y0 - y2 * x0;
                        const float c01x = y0 * z1 - z0 * y1;
                        const float c01y = z0 * x1 - x0 * z1;
                        const float c01z = x0 * y1 - y0 * x1;
                        const float inv_det = 1.0f / det;
                        const float n0 = (w0 * c12x + w1 * c20x + w2 * c01x) * inv_det;
                        const float n1 = (w0 * c12y + w1 * c20y + w2 * c01y) * inv_det;
                        const float n2 = (w0 * c12z + w1 * c20z + w2 * c01z) * inv_det;
                        const float c_pred = n0 * cq0 + n1 * cq1 + n2 * cq2;
                        if (!(c_pred > 0.0f) || !isfinite(c_pred))
                            continue;
                        uint32_t mask = 0u;
                        int cnt = 0;
                        for (int h = 0; h < nh; ++h) {
                            const float pred = n0 * hit_q0[h] + n1 * hit_q1[h] + n2 * hit_q2[h];
                            if (pred > 0.0f && fabsf(pred - hit_w[h]) <= kRelTol * fmaxf(hit_w[h], pred)) {
                                mask |= (1u << h);
                                ++cnt;
                            }
                        }
                        if (cnt > best_cnt) {
                            best_cnt = cnt;
                            best_mask = mask;
                        }
                    }
                    if (best_cnt >= 5 && best_cnt * 10 >= 6 * nh) {
                        // Least-squares refit of 1/depth = n . q on unique inlier cells.
                        double s00 = 0.0, s01 = 0.0, s02 = 0.0, s11 = 0.0, s12 = 0.0, s22 = 0.0;
                        double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                        for (int h = 0; h < nh; ++h) {
                            if ((best_mask & (1u << h)) == 0u)
                                continue;
                            const double h0 = hit_q0[h], h1 = hit_q1[h], h2 = hit_q2[h], hw = hit_w[h];
                            s00 += h0 * h0;
                            s01 += h0 * h1;
                            s02 += h0 * h2;
                            s11 += h1 * h1;
                            s12 += h1 * h2;
                            s22 += h2 * h2;
                            r0 += h0 * hw;
                            r1 += h1 * hw;
                            r2 += h2 * hw;
                        }
                        const double c00 = s11 * s22 - s12 * s12;
                        const double c01 = -(s01 * s22 - s12 * s02);
                        const double c02 = s01 * s12 - s11 * s02;
                        const double c11 = s00 * s22 - s02 * s02;
                        const double c12 = -(s00 * s12 - s01 * s02);
                        const double c22 = s00 * s11 - s01 * s01;
                        const double det = s00 * c00 + s01 * c01 + s02 * c02;
                        const double min_ls_det = cam.calibrated ? 1e-18 : 1e-12;
                        if (fabs(det) > min_ls_det) {
                            const double inv_d = 1.0 / det;
                            const float n0 = static_cast<float>((c00 * r0 + c01 * r1 + c02 * r2) * inv_d);
                            const float n1 = static_cast<float>((c01 * r0 + c11 * r1 + c12 * r2) * inv_d);
                            const float n2 = static_cast<float>((c02 * r0 + c12 * r1 + c22 * r2) * inv_d);
                            const float c_pred = n0 * cq0 + n1 * cq1 + n2 * cq2;
                            if (c_pred > 0.0f && isfinite(c_pred)) {
                                uint32_t k_mask = 0u;
                                int good_cnt = 0;
                                for (int h = 0; h < nh; ++h) {
                                    const float pred = n0 * hit_q0[h] + n1 * hit_q1[h] + n2 * hit_q2[h];
                                    if (pred > 0.0f && fabsf(pred - hit_w[h]) <= kRelTol * fmaxf(hit_w[h], pred)) {
                                        k_mask |= hit_k_mask[h];
                                        ++good_cnt;
                                    }
                                }
                                if (good_cnt >= 5 && good_cnt * 10 >= 6 * nh) {
                                    int first_k = -1, prev_k = -1, max_gap = 0;
                                    for (int k = 0; k < 16; ++k) {
                                        if ((k_mask & (1u << k)) != 0u) {
                                            if (first_k < 0)
                                                first_k = k;
                                            else
                                                max_gap = max(max_gap, k - prev_k);
                                            prev_k = k;
                                        }
                                    }
                                    if (first_k >= 0) {
                                        max_gap = max(max_gap, 16 + first_k - prev_k);
                                        if (max_gap <= 6) { // <= 135 degrees angular gap
                                            flags |= kCellFiniteF;
                                            plane_z = 1.0f / c_pred;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cell_flags[idx] = flags;
            if (cell_plane_z != nullptr)
                cell_plane_z[idx] = plane_z;
        }

        // Multi-view plane-consistency verification on kCellFiniteF cells: reprojects each fitted 3D
        // plane point X into compact same-side training thumbnails (cos_ang in [0.45, 0.995]). Solid
        // walls (including clipped white plaster) are photo-consistent across views and stay
        // kCellFiniteF; empty apertures in coplanar frames (e.g. lattice frames, arches)
        // strongly disagree across >=1/3 of views and flip to kCellOpenAperture.
        template <bool Rolling>
        __global__ void __launch_bounds__(kThreads) verify_finite_apertures_kernel(
            BackgroundShCamera cam,
            const int sup_px,
            const int sup_scale,
            const int cols,
            const int rows,
            const int scols,
            const int srows,
            const float4* __restrict__ patch_info,
            const float* __restrict__ cell_plane_z,
            const SfmMultiViewThumbs mv,
            uint8_t* __restrict__ cell_flags) {
            __shared__ float m[12];
            if (threadIdx.x < 12)
                m[threadIdx.x] = cam.world_to_camera[threadIdx.x];
            __syncthreads();

            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= scols * srows)
                return;
            const uint8_t flags = cell_flags[idx];
            if ((flags & kCellFiniteF) == 0u || (flags & kCellSupport) != 0u)
                return;
            constexpr float min_depth = 1e-3f;
            const float min_dist2 = min_depth * min_depth;
            const float z_p = cell_plane_z[idx];
            if (!(z_p > min_depth) || !isfinite(z_p))
                return;

            const int sx = idx % scols;
            const int sy = idx / scols;
            const int bx0 = sx * sup_scale;
            const int by0 = sy * sup_scale;
            const int bx1 = min(cols, bx0 + sup_scale);
            const int by1 = min(rows, by0 + sup_scale);
            float mn_r = 0.0f, mn_g = 0.0f, mn_b = 0.0f;
            int cnt = 0;
            for (int by = by0; by < by1; ++by) {
                for (int bx = bx0; bx < bx1; ++bx) {
                    const float4 p = patch_info[by * cols + bx];
                    if (p.x + p.y + p.z > 0.0f) {
                        mn_r += p.x;
                        mn_g += p.y;
                        mn_b += p.z;
                        ++cnt;
                    }
                }
            }
            if (cnt == 0)
                return;
            const float inv_c = 1.0f / static_cast<float>(cnt);
            mn_r *= inv_c;
            mn_g *= inv_c;
            mn_b *= inv_c;
            if (fmaxf(mn_r, fmaxf(mn_g, mn_b)) < 0.50f)
                return;

            const float x0_c = static_cast<float>(sx * sup_px);
            const float y0_c = static_cast<float>(sy * sup_px);
            const float x1_c = fminf(static_cast<float>((sx + 1) * sup_px), static_cast<float>(cam.width));
            const float y1_c = fminf(static_cast<float>((sy + 1) * sup_px), static_cast<float>(cam.height));
            const float px = 0.5f * (x0_c + x1_c);
            const float py = 0.5f * (y0_c + y1_c);
            float xc = 0.0f, yc = 0.0f, zc = 0.0f;
            if (cam.calibrated) {
                const int pxi = min(cam.width - 1, max(0, static_cast<int>(floorf(px))));
                const int pyi = min(cam.height - 1, max(0, static_cast<int>(floorf(py))));
                float cr[3];
                if (!calibrated_camera_ray(cam, pxi, pyi, cr))
                    return;
                if (cam.model == sky::kModelPinhole) {
                    if (!(cr[2] > 1e-4f))
                        return;
                    const float s = z_p / cr[2];
                    xc = cr[0] * s;
                    yc = cr[1] * s;
                    zc = z_p;
                } else {
                    const float inv_n = rsqrtf(fmaxf(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2], 1e-20f));
                    const float s = z_p * inv_n;
                    xc = cr[0] * s;
                    yc = cr[1] * s;
                    zc = cr[2] * s;
                }
            } else {
                xc = (px - cam.cx) / cam.fx * z_p;
                yc = (py - cam.cy) / cam.fy * z_p;
                zc = z_p;
            }
            float Xx, Xy, Xz, rix, riy, riz;
            if constexpr (Rolling) {
                const auto pose = pixel_pose(cam, px, py);
                const auto ray = glm::vec3(xc, yc, zc) * pose.R;
                const auto point = pose.C + ray;
                Xx = point.x;
                Xy = point.y;
                Xz = point.z;
                rix = ray.x;
                riy = ray.y;
                riz = ray.z;
            } else {
                const float dxt = xc - m[3];
                const float dyt = yc - m[7];
                const float dzt = zc - m[11];
                Xx = m[0] * dxt + m[4] * dyt + m[8] * dzt;
                Xy = m[1] * dxt + m[5] * dyt + m[9] * dzt;
                Xz = m[2] * dxt + m[6] * dyt + m[10] * dzt;
                rix = m[0] * xc + m[4] * yc + m[8] * zc;
                riy = m[1] * xc + m[5] * yc + m[9] * zc;
                riz = m[2] * xc + m[6] * yc + m[10] * zc;
            }
            const float inv_ri = rsqrtf(fmaxf(rix * rix + riy * riy + riz * riz, 1e-12f));
            const float dix = rix * inv_ri;
            const float diy = riy * inv_ri;
            const float diz = riz * inv_ri;

            const float max_dist = 3.5f * z_p;
            const float max_dist2 = max_dist * max_dist;
            constexpr float kInv255 = 1.0f / 255.0f;
            static_assert(kMaxSfmThumbCount % 32 == 0, "kMaxSfmThumbCount must be a multiple of 32");
            constexpr int kVoteBitWords = kMaxSfmThumbCount / 32;
            uint32_t visited_cam_bits[kVoteBitWords] = {};
            const int thumb_count = mv.count < kMaxSfmThumbCount ? mv.count : kMaxSfmThumbCount;
            int n_same = 0;
            int n_match = 0;
            int n_dis = 0;
            for (int j = 0; j < thumb_count; ++j) {
                if ((visited_cam_bits[j >> 5] & (1u << (j & 31))) != 0u)
                    continue;
                visited_cam_bits[j >> 5] |= (1u << (j & 31));
                const uint32_t photo_id = mv.cams[j].pad;
                const int k_end = photo_id != 0u ? thumb_count : (j + 1);

                bool have_best = false;
                float best_front = -2.0f;
                float best_margin = -1.0f;
                float best_r = 0.0f;
                float best_g = 0.0f;
                float best_b = 0.0f;

                for (int k = j; k < k_end; ++k) {
                    const SfmThumbCamera tc = mv.cams[k];
                    if (photo_id != 0u) {
                        if (tc.pad != photo_id)
                            continue;
                        visited_cam_bits[k >> 5] |= (1u << (k & 31));
                    }
                    const float djx = Xx - tc.c[0];
                    const float djy = Xy - tc.c[1];
                    const float djz = Xz - tc.c[2];
                    const float dist2 = djx * djx + djy * djy + djz * djz;
                    if (!(dist2 > min_dist2) || dist2 > max_dist2)
                        continue;
                    const float inv_dist = rsqrtf(dist2);
                    const float cos_ang = (dix * djx + diy * djy + diz * djz) * inv_dist;
                    if (cos_ang < 0.45f || cos_ang > 0.995f)
                        continue;
                    const float pz = tc.r[6] * djx + tc.r[7] * djy + tc.r[8] * djz;
                    if (!(pz > min_depth))
                        continue;
                    const float inv_pz = 1.0f / pz;
                    const float u_tex =
                        tc.fx * (tc.r[0] * djx + tc.r[1] * djy + tc.r[2] * djz) * inv_pz + tc.cx - 0.5f;
                    const float v_tex =
                        tc.fy * (tc.r[3] * djx + tc.r[4] * djy + tc.r[5] * djz) * inv_pz + tc.cy - 0.5f;
                    if (u_tex < 0.5f || u_tex >= static_cast<float>(tc.width) - 1.5f ||
                        v_tex < 0.5f || v_tex >= static_cast<float>(tc.height) - 1.5f)
                        continue;
                    const int x0 = static_cast<int>(floorf(u_tex));
                    const int y0 = static_cast<int>(floorf(v_tex));
                    const float fx_b = u_tex - static_cast<float>(x0);
                    const float fy_b = v_tex - static_cast<float>(y0);
                    const uint8_t* base = mv.rgb + tc.rgb_offset;
                    const int row_stride = tc.width * kSfmThumbChannels;
                    const int o00 = y0 * row_stride + x0 * kSfmThumbChannels;
                    const int o10 = o00 + kSfmThumbChannels;
                    const int o01 = o00 + row_stride;
                    const int o11 = o01 + kSfmThumbChannels;
                    if (base[o00 + 3] != kSfmThumbValid || base[o10 + 3] != kSfmThumbValid ||
                        base[o01 + 3] != kSfmThumbValid || base[o11 + 3] != kSfmThumbValid)
                        continue;
                    const float w00 = (1.0f - fx_b) * (1.0f - fy_b) * kInv255;
                    const float w10 = fx_b * (1.0f - fy_b) * kInv255;
                    const float w01 = (1.0f - fx_b) * fy_b * kInv255;
                    const float w11 = fx_b * fy_b * kInv255;
                    const float sr = w00 * base[o00] + w10 * base[o10] + w01 * base[o01] + w11 * base[o11];
                    const float sg =
                        w00 * base[o00 + 1] + w10 * base[o10 + 1] + w01 * base[o01 + 1] + w11 * base[o11 + 1];
                    const float sb =
                        w00 * base[o00 + 2] + w10 * base[o10 + 2] + w01 * base[o01 + 2] + w11 * base[o11 + 2];

                    // Deterministic order-independent representative across overlapping sibling faces:
                    // prefer the most front-facing chart (largest pz / dist), then interior border margin,
                    // then lexicographic RGB so any thumbnail permutation yields the identical vote.
                    const float front = pz * inv_dist;
                    const float margin = fminf(fminf(u_tex, static_cast<float>(tc.width - 1) - u_tex),
                                               fminf(v_tex, static_cast<float>(tc.height - 1) - v_tex));
                    const bool better =
                        !have_best || front > best_front ||
                        (front == best_front &&
                         (margin > best_margin ||
                          (margin == best_margin &&
                           (sr > best_r || (sr == best_r && (sg > best_g || (sg == best_g && sb > best_b)))))));
                    if (better) {
                        have_best = true;
                        best_front = front;
                        best_margin = margin;
                        best_r = sr;
                        best_g = sg;
                        best_b = sb;
                    }
                }
                if (!have_best)
                    continue;

                const float dr = best_r - mn_r;
                const float dg = best_g - mn_g;
                const float db = best_b - mn_b;
                const float raw_d2 = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);
                const float s_sq = fmaxf(best_r * best_r + best_g * best_g + best_b * best_b, 1e-6f);
                const float k_g =
                    fminf(1.35f, fmaxf(0.75f, (best_r * mn_r + best_g * mn_g + best_b * mn_b) / s_sq));
                const float er = k_g * best_r - mn_r;
                const float eg = k_g * best_g - mn_g;
                const float eb = k_g * best_b - mn_b;
                const float exp_d2 = (er * er + eg * eg + eb * eb) * (1.0f / 3.0f);

                ++n_same;
                if (exp_d2 < 0.10f * 0.10f || raw_d2 < 0.14f * 0.14f)
                    ++n_match;
                if (raw_d2 > 0.22f * 0.22f && exp_d2 > 0.12f * 0.12f)
                    ++n_dis;
            }
            // Require strict majority disagreement (>50%, at least 3 views) and <50% matching so
            // foreground occluders in up to half of views cannot falsely flip a solid wall into an open aperture.
            if (n_same >= 4 && n_dis >= 3 && n_dis * 2 > n_same && n_match * 2 < n_same)
                cell_flags[idx] = static_cast<uint8_t>((flags & ~kCellFiniteF) | kCellOpenAperture);
        }

        // Candidate sky patches (16x16 smoothness + 8x8 quadrant uniformity) + dome comparison +
        // unobstructed exposure-gain histogram for self-calibrated per-photo sky scaling.
        template <bool Rolling>
        __global__ void __launch_bounds__(256) candidate_patches_and_gain_kernel(
            BackgroundShCamera cam,
            float3 up,
            const uint8_t* __restrict__ cell_flags,
            const int sup_scale,
            const int scols,
            const int srows,
            PhotoCHW photo,
            const uint8_t* __restrict__ valid,
            float4* __restrict__ patch_info,
            float4* __restrict__ patch_dome,
            uint32_t* __restrict__ gain_hist,
            const float* __restrict__ sh_coeffs,
            const int sh_degree,
            const SfmSkyPriorGrid prior, const SkyResidualGrid residual,
            const uint32_t* __restrict__ patch_sup) {
            constexpr int side = kSupportPatch;
            const int bx = static_cast<int>(blockIdx.x);
            const int by = static_cast<int>(blockIdx.y);
            const int t = static_cast<int>(threadIdx.x);
            const int cell = by * static_cast<int>(gridDim.x) + bx;
            const int lx = t % side;
            const int ly = t / side;
            const int x = bx * side + lx;
            const int y = by * side + ly;
            const int n = cam.width * cam.height;
            const bool pixel_in_image = x < cam.width && y < cam.height;
            const int i = y * cam.width + x;
            const bool pixel_valid = pixel_in_image &&
                                     (valid == nullptr || valid[i] != 0u) &&
                                     (!cam.calibrated || pixel_in_lens(cam, x, y));
            const int valid_size = __syncthreads_count(pixel_valid);
            const int sx = min(bx / sup_scale, scols - 1);
            const int sy = min(by / sup_scale, srows - 1);
            const uint8_t flags = cell_flags[sy * scols + sx];

            __shared__ float m[12];
            __shared__ float s_wx, s_wy, s_wz, s_el;
            __shared__ int s_center_ok;
            __shared__ float4 pix_vals[side * side];
            __shared__ float4 red_vals[side * side];

            if (t < 12)
                m[t] = cam.world_to_camera[t];
            __syncthreads();

            if (t == 0) {
                float local_dir[3];
                bool ok_c = true;
                if (cam.calibrated) {
                    const int cx_p = min(cam.width - 1, bx * side + side / 2);
                    const int cy_p = min(cam.height - 1, by * side + side / 2);
                    ok_c = calibrated_camera_ray(cam, cx_p, cy_p, local_dir);
                } else {
                    local_dir[0] = (static_cast<float>(bx * side) + 0.5f * static_cast<float>(side) - cam.cx) / cam.fx;
                    local_dir[1] = (static_cast<float>(by * side) + 0.5f * static_cast<float>(side) - cam.cy) / cam.fy;
                    local_dir[2] = 1.0f;
                }
                float world_dir[3];
                world_ray<Rolling>(cam, m, (bx + 0.5f) * side, (by + 0.5f) * side, local_dir, world_dir);
                const float inv_r = rsqrtf(
                    fmaxf(world_dir[0] * world_dir[0] + world_dir[1] * world_dir[1] + world_dir[2] * world_dir[2],
                          1e-20f));
                s_wx = world_dir[0] * inv_r;
                s_wy = world_dir[1] * inv_r;
                s_wz = world_dir[2] * inv_r;
                s_el = up.x * s_wx + up.y * s_wy + up.z * s_wz;
                s_center_ok = ok_c ? 1 : 0;
            }
            __syncthreads();

            const float wx = s_wx, wy = s_wy, wz = s_wz, el_sin = s_el;
            const bool has_fine_sup =
                (patch_sup != nullptr)
                    ? (((patch_sup[cell >> 5] >> (cell & 31)) & 1u) != 0u)
                    : ((flags & kCellSupport) != 0u);

            auto eval_patch_dome = [&](float& out_sr, float& out_sg, float& out_sb) -> bool {
                if (sh_coeffs == nullptr || sh_degree < 0 || sh_degree > sky::kMaxDegree)
                    return false;
                float basis[sky::kMaxCoeffs]{};
                int k_cnt = 1;
                if (sh_degree == 0) {
                    sky::eval_basis<0, float>(wx, wy, wz, basis);
                    k_cnt = 1;
                } else if (sh_degree == 1) {
                    sky::eval_basis<1, float>(wx, wy, wz, basis);
                    k_cnt = 4;
                } else if (sh_degree == 2) {
                    sky::eval_basis<2, float>(wx, wy, wz, basis);
                    k_cnt = 9;
                } else {
                    sky::eval_basis<3, float>(wx, wy, wz, basis);
                    k_cnt = 16;
                }
                out_sr = out_sg = out_sb = sky::kColorOffset;
                for (int k = 0; k < k_cnt; ++k) {
                    out_sr += sh_coeffs[k * 3 + 0] * basis[k];
                    out_sg += sh_coeffs[k * 3 + 1] * basis[k];
                    out_sb += sh_coeffs[k * 3 + 2] * basis[k];
                }
                if (residual.res_rgb) {
                    const auto tap = compute_sky_res_tap(residual, wx, wy, wz);
                    if (tap.gate > 0.f) {
                        out_sr += tap.gate * eval_sky_res_channel(residual.res_rgb, tap, 0);
                        out_sg += tap.gate * eval_sky_res_channel(residual.res_rgb, tap, 1);
                        out_sb += tap.gate * eval_sky_res_channel(residual.res_rgb, tap, 2);
                    }
                    out_sr = core::sky_radiance(out_sr);
                    out_sg = core::sky_radiance(out_sg);
                    out_sb = core::sky_radiance(out_sb);
                } else {
                    out_sr = fmaxf(out_sr, 0.f);
                    out_sg = fmaxf(out_sg, 0.f);
                    out_sb = fmaxf(out_sb, 0.f);
                }
                return true;
            };

            if (has_fine_sup || s_center_ok == 0 || el_sin <= 0.04f) {
                if (t == 0) {
                    patch_info[cell] = {};
                    uint32_t packed = 0u;
                    if (valid != nullptr || cam.calibrated)
                        packed = (s_center_ok != 0 && valid_size >= side * side / 2) ? kPatchValidSupport : 0u;
                    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
                    if (s_center_ok != 0 && el_sin > 0.04f && eval_patch_dome(sr, sg, sb))
                        packed |= kPatchHasDomeColor;
                    patch_dome[cell] = make_float4(sr, sg, sb, __uint_as_float(packed));
                }
                return;
            }

            float4 a{};
            float4 pv = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
            if (pixel_valid) {
                const float r = photo[i], g = photo[i + n], b = photo[i + 2 * n];
                a = make_float4(r, g, b, r * r + g * g + b * b);
                pv = a;
            }
            pix_vals[t] = pv;
            red_vals[t] = a;
            __syncthreads();

            for (int k = side * side / 2; k > 0; k >>= 1) {
                if (t < k) {
                    const float4 b = red_vals[t + k];
                    a.x += b.x;
                    a.y += b.y;
                    a.z += b.z;
                    a.w += b.w;
                    red_vals[t] = a;
                }
                __syncthreads();
            }

            // Compute 4 quadrant means in parallel with threads 0..3 (64 reads each, zero atomics).
            __shared__ float4 q_mean[4];
            if (t < 4) {
                const int qx0 = (t & 1) ? (side / 2) : 0;
                const int qx1 = (t & 1) ? side : (side / 2);
                const int qy0 = (t & 2) ? (side / 2) : 0;
                const int qy1 = (t & 2) ? side : (side / 2);
                float qr = 0.f, qg = 0.f, qb = 0.f;
                int qn = 0;
                for (int py = qy0; py < qy1; ++py) {
                    if (by * side + py >= cam.height)
                        break;
                    for (int px = qx0; px < qx1; ++px) {
                        if (bx * side + px >= cam.width)
                            break;
                        const float4 qv = pix_vals[py * side + px];
                        if (qv.w < 0.0f)
                            continue;
                        qr += qv.x;
                        qg += qv.y;
                        qb += qv.z;
                        ++qn;
                    }
                }
                const float inv_q = qn > 0 ? (1.0f / static_cast<float>(qn)) : 0.0f;
                q_mean[t] = make_float4(qr * inv_q, qg * inv_q, qb * inv_q, static_cast<float>(qn));
            }
            __syncthreads();

            if (t == 0) {
                const int pw = min(side, cam.width - bx * side);
                const int ph = min(side, cam.height - by * side);
                int size = pw * ph;
                if (valid != nullptr || cam.calibrated)
                    size = valid_size;
                const float inv = size > 0 ? (1.0f / static_cast<float>(size)) : 0.0f;
                float4 mean = red_vals[0];
                mean.x *= inv;
                mean.y *= inv;
                mean.z *= inv;
                const float energy = mean.x * mean.x + mean.y * mean.y + mean.z * mean.z;
                const float variance = fmaxf(0.0f, mean.w * inv - energy);
                bool ok = (size >= side * side / 2) && (variance < 0.0009f * energy);
                // Restrict the 2.5% quadrant step-edge check to cells under overhead/finite structure
                // so unobstructed smooth sky gradients and soft cloud transitions match master.
                if (ok && (flags & (kCellOverhead | kCellFiniteF)) != 0u) {
                    const float q_thresh_sq = 0.025f * 0.025f * fmaxf(energy, 1e-6f);
                    for (int q = 0; q < 4; ++q) {
                        if (q_mean[q].w >= 8.0f) {
                            const float dr = q_mean[q].x - mean.x;
                            const float dg = q_mean[q].y - mean.y;
                            const float db = q_mean[q].z - mean.z;
                            if (dr * dr + dg * dg + db * db > q_thresh_sq) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }

                float sr = 0.0f, sg = 0.0f, sb = 0.0f;
                uint32_t packed = 0u;
                if (valid != nullptr || cam.calibrated)
                    packed = size >= side * side / 2 ? kPatchValidSupport : 0u;
                const bool have_dome = eval_patch_dome(sr, sg, sb);
                if (have_dome)
                    packed |= kPatchHasDomeColor;
                if (ok) {
                    float p_max = 0.0f;
                    const bool has_prior = prior.p_sky != nullptr && prior.az_bins > 0 && prior.el_bins > 0;
                    if (has_prior) {
                        const float e1_proj = wx * prior.e1[0] + wy * prior.e1[1] + wz * prior.e1[2];
                        const float e2_proj = wx * prior.e2[0] + wy * prior.e2[1] + wz * prior.e2[2];
                        const float el = asinf(fminf(fmaxf(el_sin, -1.0f), 1.0f));
                        const float az = atan2f(e2_proj, e1_proj);
                        const int iel = max(0, min(prior.el_bins - 1,
                                                   static_cast<int>(floorf((el + 0.5f * kPiF) / kPiF * static_cast<float>(prior.el_bins)))));
                        const int iaz = max(0, min(prior.az_bins - 1,
                                                   static_cast<int>(floorf((az + kPiF) / (2.0f * kPiF) * static_cast<float>(prior.az_bins)))));
                        for (int da = -1; da <= 1; ++da) {
                            const int na = (iaz + da + prior.az_bins) % prior.az_bins;
                            p_max = fmaxf(p_max, prior.p_sky[iel * prior.az_bins + na]);
                        }
                    }
                    const uint32_t p_bits = static_cast<uint32_t>(fminf(fmaxf(p_max, 0.0f), 1.0f) * 65535.0f + 0.5f);
                    packed |= p_bits & 0xffffu;
                    const bool prior_gate_ok = !has_prior || p_max > 0.01f || el_sin > 0.15f;
                    if (prior_gate_ok)
                        packed |= (1u << 29);

                    if (have_dome) {
                        const float s_sq = sr * sr + sg * sg + sb * sb;
                        const float p_sum = mean.x + mean.y + mean.z;
                        const float s_sum = sr + sg + sb;
                        if (s_sq > 1e-4f && p_sum > 1e-4f && s_sum > 1e-4f) {
                            const float ratio = (mean.x * sr + mean.y * sg + mean.z * sb) / s_sq;
                            const float k_exp = fminf(1.55f, fmaxf(0.65f, ratio));
                            const float dr = mean.x - k_exp * sr;
                            const float dg = mean.y - k_exp * sg;
                            const float db = mean.z - k_exp * sb;
                            const float mse = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);
                            const float inv_ps = 1.0f / p_sum;
                            const float inv_ss = 1.0f / s_sum;
                            const float dcr = mean.x * inv_ps - sr * inv_ss;
                            const float dcg = mean.y * inv_ps - sg * inv_ss;
                            const float dcb = mean.z * inv_ps - sb * inv_ss;
                            const float d_ch2 = dcr * dcr + dcg * dcg + dcb * dcb;
                            const float min_mean = fminf(mean.x, fminf(mean.y, mean.z));
                            // Match master's clipped sunlit sky rule on unobstructed sky (secondary/overhead
                            // anchors explicitly pass allow_clipped=false so sunlit white walls never seed,
                            // and clipped pixels are excluded from sky learning below).
                            const bool clipped_sunlit =
                                (!has_prior || p_max > 0.05f) && min_mean >= 0.85f;
                            const bool ratio_in_range = (ratio >= 0.65f && ratio <= 1.55f);
                            // Per-patch exposure-tolerant dome match (matches master on Rayleigh blue skies
                            // and multi-tone overcast clouds without biasing R_sky bright).
                            const bool sky_color_ok = clipped_sunlit || (mse <= 0.020f);
                            // Strict chromaticity match used for secondary anchors under kCellOverhead and
                            // multi-view verified open apertures.
                            const bool ch_strict = ratio_in_range && d_ch2 <= 0.025f * 0.025f;
                            if (clipped_sunlit)
                                packed |= (1u << 28);
                            if (sky_color_ok) {
                                packed |= (1u << 31);
                                if (prior_gate_ok &&
                                    (flags & (kCellOverhead | kCellFiniteF | kCellSupport)) == 0u) {
                                    const int bin = max(0, min(63, static_cast<int>((ratio - 0.65f) / 0.90f * 64.0f)));
                                    // Keep sun-clipped white glare (mse > 0.020) out of the primary gain histogram
                                    // so partial glare cannot skew k80/k50; fall back to [64..127] only when the
                                    // whole frame's sky is clipped (globally overexposed).
                                    const int hist_off = (mse <= 0.020f) ? 0 : 64;
                                    atomicAdd(&gain_hist[hist_off + bin], 1u);
                                }
                            }
                            if (ch_strict)
                                packed |= (1u << 30);
                        }
                    } else {
                        packed |= (1u << 31) | (1u << 30);
                    }
                }
                patch_info[cell] = make_float4(mean.x, mean.y, mean.z, ok ? energy : 0.0f);
                patch_dome[cell] = make_float4(sr, sg, sb, __uint_as_float(packed));
            }
        }

        __global__ void __launch_bounds__(64) compute_photo_gain_kernel(
            const uint32_t* __restrict__ gain_hist,
            float* __restrict__ photo_gain_out) {
            __shared__ uint32_t hist_u[64];
            __shared__ uint32_t hist_c[64];
            const int t = static_cast<int>(threadIdx.x);
            hist_u[t] = gain_hist[t];
            hist_c[t] = gain_hist[64 + t];
            __syncthreads();
            if (t == 0) {
                uint32_t total_u = 0u;
                uint32_t total_c = 0u;
                for (int b = 0; b < 64; ++b) {
                    total_u += hist_u[b];
                    total_c += hist_c[b];
                }
                const uint32_t* active = (total_u >= 4u) ? hist_u : hist_c;
                const uint32_t total = (total_u >= 4u) ? total_u : total_c;
                if (total >= 4u) {
                    auto pct_ratio = [&](const uint32_t target) -> float {
                        uint32_t acc = 0u;
                        int chosen = 31;
                        for (int b = 0; b < 64; ++b) {
                            acc += active[b];
                            if (acc >= target) {
                                chosen = b;
                                break;
                            }
                        }
                        const float ratio = 0.65f + (static_cast<float>(chosen) + 0.5f) / 64.0f * 0.90f;
                        return fminf(1.45f, fmaxf(0.70f, ratio));
                    };
                    // photo_gain_out[0]: 80th percentile locks onto bright sky over shaded walls under kCellOverhead.
                    // photo_gain_out[1]: 50th percentile (median, >=0.70 when valid) tracks unbiased frame exposure.
                    photo_gain_out[0] = pct_ratio((total * 4u + 4u) / 5u);
                    photo_gain_out[1] = pct_ratio((total + 1u) / 2u);
                } else {
                    photo_gain_out[0] = 1.0f;
                    photo_gain_out[1] = 0.0f;
                }
            }
        }

        __global__ void __launch_bounds__(kThreads) mark_anchors_and_links_kernel(
            const float4* __restrict__ patch_info,
            const float4* __restrict__ patch_dome,
            const bool has_valid_mask,
            const uint8_t* __restrict__ cell_flags,
            const float* __restrict__ photo_gain,
            const int cols,
            const int rows,
            const int sup_scale,
            const int scols,
            const int srows,
            const bool has_sh,
            const bool has_prior,
            uint16_t* __restrict__ flood_links,
            uint8_t* __restrict__ flood_a,
            uint8_t* __restrict__ flood_b) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= cols * rows)
                return;
            const int x = i % cols;
            const int y = i / cols;
            const float4 a = patch_info[i];
            const auto flags_at = [&](const int px, const int py) -> uint8_t {
                const int sx = min(px / sup_scale, scols - 1);
                const int sy = min(py / sup_scale, srows - 1);
                return cell_flags[sy * scols + sx];
            };
            const uint8_t fl = flags_at(x, y);
            if (!(a.w > 0.0f)) {
                flood_links[i] = 0u;
                flood_a[i] = 0u;
                flood_b[i] = 0u;
                return;
            }

            const float k_photo = photo_gain[0];
            const float k_med = photo_gain[1];
            const bool has_primary_gain = k_med > 0.5f;
            auto dome_ok = [&](const int idx, const bool tight, const float lim_override = -1.0f,
                               const bool allow_clipped = true, const bool use_median_gain = false) -> bool {
                const float4 p = patch_info[idx];
                if (!(p.w > 0.0f))
                    return false;
                if (!has_sh)
                    return true;
                const float4 d = patch_dome[idx];
                const uint32_t packed = __float_as_uint(d.w);
                if (allow_clipped && ((packed & (1u << 28)) != 0u))
                    return true;
                if (tight ? ((packed & (1u << 30)) == 0u) : ((packed & (1u << 31)) == 0u))
                    return false;
                const float gain = use_median_gain ? k_med : k_photo;
                const float sr = gain * d.x;
                const float sg = gain * d.y;
                const float sb = gain * d.z;
                const float s_sq = sr * sr + sg * sg + sb * sb;
                if (!(s_sq > 1e-4f))
                    return false;
                const float dr = p.x - sr, dg = p.y - sg, db = p.z - sb;
                const float rel_sq = (dr * dr + dg * dg + db * db) / s_sq;
                const float lim = lim_override > 0.0f ? lim_override : (tight ? (0.07f * 0.07f) : (0.12f * 0.12f));
                return rel_sq <= lim;
            };

            const uint32_t packed_i = __float_as_uint(patch_dome[i].w);
            const bool prior_ok_i = !has_prior || ((packed_i & (1u << 29)) != 0u);
            const bool sky_ok_i = !has_sh || ((packed_i & (1u << 31)) != 0u);
            const bool ok07_strict = dome_ok(i, true, -1.0f, false);
            const bool ok14_strict = dome_ok(i, true, 0.14f * 0.14f, false);
            const bool is_open_ap = (fl & kCellOpenAperture) != 0u;
            // Any cell that remains kCellFiniteF strictly blocks open-sky carving regardless of
            // whether multi-view thumbnails are loaded; verified empty apertures clear kCellFiniteF
            // and set kCellOpenAperture so they can seed isolated pockets and bridge 1-cell bars.
            const bool f_blocks = (fl & kCellFiniteF) != 0u;
            if (f_blocks) {
                flood_links[i] = 0u;
                flood_a[i] = 0u;
                flood_b[i] = 0u;
                return;
            }

            // Primary unobstructed sky anchors: when a calibrated median frame sky gain is available,
            // seed from the median +/-15% exposure band (clipped sunlit sky >=0.85 passes via allow_clipped,
            // and smooth gradients outside +/-15% still flood via sky_ok_i) so disconnected shaded walls
            // whose roofline is far off-frame cannot self-seed; fall back to sky_ok_i on step-0 cold dome.
            const bool primary_match = sky_ok_i && (!has_primary_gain || dome_ok(i, false, 0.15f * 0.15f, true, true));
            const bool primary_ok = (fl & (kCellOverhead | kCellFiniteF | kCellSupport)) == 0u && prior_ok_i && primary_match;
            // Secondary anchor recovers sky pockets separated by towers/blades/lattices (never via
            // clipped-white bypass) when k_photo was calibrated from primary sky and match <= 7%.
            const bool secondary_ok = !primary_ok && prior_ok_i && has_primary_gain && ok07_strict;
            bool is_anchor = false;
            if (is_open_ap && has_primary_gain && dome_ok(i, true, 0.145f * 0.145f, false)) {
                // Multi-view parallax already proved this coplanar aperture is empty air, not a solid wall.
                // Allow even isolated 1x2 aperture pockets matching calibrated sky chroma within 14.5% to seed.
                is_anchor = true;
            } else if (primary_ok || secondary_ok) {
                int votes = 0;
                for (int py = max(0, y - 1); py <= min(rows - 1, y + 1); ++py) {
                    for (int px = max(0, x - 1); px <= min(cols - 1, x + 1); ++px) {
                        const int nidx = py * cols + px;
                        const float4 b = patch_info[nidx];
                        if (!(b.w > 0.0f))
                            continue;
                        if (primary_ok) {
                            const uint32_t n_pk = __float_as_uint(patch_dome[nidx].w);
                            if (has_sh && ((n_pk & (1u << 31)) == 0u))
                                continue;
                            if (has_primary_gain && !dome_ok(nidx, false, 0.15f * 0.15f, true, true))
                                continue;
                        } else if (!dome_ok(nidx, false, 0.12f * 0.12f, false)) {
                            continue;
                        }
                        const float dr = a.x - b.x, dg = a.y - b.y, db = a.z - b.z;
                        if (dr * dr + dg * dg + db * db < 0.01f * a.w)
                            ++votes;
                    }
                }
                is_anchor = (votes >= 4);
            }

            // Precompute 4-connected flood links (6% color step). Flood requires exposure-tolerant sky dome
            // agreement (sky_color_ok) and parallax prior support on both endpoints; beneath an overhead
            // overhang (e.g. lattice beams, tree branches) continuous step-1 open sky may continue within
            // 14% calibrated sky chroma (no clipped-white bypass), while disconnected pockets under roofs
            // still require strict 7% secondary_ok. Unobstructed low-elevation patches (above 2.3 deg with
            // zero finite/overhead/SfM support) that match the calibrated sky dome within 12% may join a
            // contiguous step-1 flood from verified higher-elevation anchors even when the coarse parallax
            // prior had no samples in that elevation bin (never seeding new anchors on their own).
            uint16_t links = 0u;
            const bool overhead_blocks_flood =
                ((fl & (kCellOverhead | kCellSupport)) != 0u) && !is_open_ap && !(has_primary_gain && ok14_strict);
            const bool low_el_flood_i =
                ((fl & (kCellOverhead | kCellFiniteF | kCellSupport)) == 0u) &&
                has_primary_gain && dome_ok(i, false, 0.12f * 0.12f, true);
            const int max_step = min(15, max(1, sup_scale + 1));
            if (!overhead_blocks_flood && (prior_ok_i || is_open_ap || low_el_flood_i) && sky_ok_i) {
                constexpr int kDx[4] = {-1, 1, 0, 0};
                constexpr int kDy[4] = {0, 0, -1, 1};
                for (int dir = 0; dir < 4; ++dir) {
                    uint16_t chosen_step = 0u;
                    bool crossed_sup = false;
                    int sup_sx = -1, sup_sy = -1;
                    for (int step = 1; step <= max_step; ++step) {
                        const int nx = x + kDx[dir] * step;
                        const int ny = y + kDy[dir] * step;
                        if (nx < 0 || nx >= cols || ny < 0 || ny >= rows)
                            break;
                        if (step > 1) {
                            const int ix = x + kDx[dir] * (step - 1);
                            const int iy = y + kDy[dir] * (step - 1);
                            const int isx = min(ix / sup_scale, scols - 1);
                            const int isy = min(iy / sup_scale, srows - 1);
                            if ((cell_flags[isy * scols + isx] & kCellSupport) != 0u) {
                                if (!crossed_sup) {
                                    crossed_sup = true;
                                    sup_sx = isx;
                                    sup_sy = isy;
                                } else if (isx != sup_sx || isy != sup_sy) {
                                    break;
                                }
                            }
                        }
                        const int nb = ny * cols + nx;
                        const uint32_t nb_packed = __float_as_uint(patch_dome[nb].w);
                        if (has_valid_mask && (nb_packed & kPatchValidSupport) == 0u)
                            break;
                        const float4 b = patch_info[nb];
                        if (b.w > 0.0f) {
                            const uint8_t nb_fl = flags_at(nx, ny);
                            const bool nb_open_ap = (nb_fl & kCellOpenAperture) != 0u;
                            if (step > 1 && (!(is_open_ap || nb_open_ap) || (!prior_ok_i && !is_open_ap)))
                                break;
                            const bool nb_prior_ok = !has_prior || ((nb_packed & (1u << 29)) != 0u);
                            const bool nb_sky_ok = !has_sh || ((nb_packed & (1u << 31)) != 0u);
                            const bool nb_f_blocks = (nb_fl & kCellFiniteF) != 0u;
                            const bool nb_low_el_flood =
                                (step == 1) && ((nb_fl & (kCellOverhead | kCellFiniteF | kCellSupport)) == 0u) &&
                                has_primary_gain && dome_ok(nb, false, 0.12f * 0.12f, true);
                            if (!nb_f_blocks && (nb_prior_ok || nb_open_ap || nb_low_el_flood) && nb_sky_ok) {
                                const float dr = a.x - b.x, dg = a.y - b.y, db = a.z - b.z;
                                const float max_en = fmaxf(fmaxf(a.w, b.w), 1e-6f);
                                if (dr * dr + dg * dg + db * db <= 0.06f * 0.06f * max_en)
                                    chosen_step = static_cast<uint16_t>(step);
                            }
                            break;
                        }
                    }
                    links |= static_cast<uint16_t>(chosen_step << (4 * dir));
                }
            }
            flood_links[i] = links;
            flood_a[i] = is_anchor ? 1u : 0u;
            flood_b[i] = is_anchor ? 1u : 0u;
        }

        // Single-block race-free ping-pong open-sky flood from verified anchors, then emit verified seeds.
        __global__ void __launch_bounds__(1024) flood_open_sky_kernel(
            const uint16_t* __restrict__ flood_links,
            const float4* __restrict__ patch_info,
            uint8_t* __restrict__ flood_a,
            uint8_t* __restrict__ flood_b,
            float4* __restrict__ seeds_out,
            const int cols,
            const int rows,
            const int max_iters) {
            __shared__ uint32_t s_changed;
            const int tid = static_cast<int>(threadIdx.x);
            const int n_cells = cols * rows;
            const uint8_t* final_src = flood_a;

            for (int it = 0; it < max_iters; ++it) {
                const uint8_t* src = (it & 1) ? flood_b : flood_a;
                uint8_t* dst = (it & 1) ? flood_a : flood_b;
                if (tid == 0)
                    s_changed = 0u;
                __syncthreads();

                uint32_t local_changed = 0u;
                for (int i = tid; i < n_cells; i += 1024) {
                    uint8_t v = src[i];
                    if (v == 0u) {
                        const uint16_t links = flood_links[i];
                        if (links != 0u) {
                            const int x = i % cols;
                            const int y = i / cols;
                            const int sl = links & 15;
                            const int sr = (links >> 4) & 15;
                            const int su = (links >> 8) & 15;
                            const int sd = (links >> 12) & 15;
                            if ((sl && src[i - sl]) || (sr && src[i + sr]) ||
                                (su && src[(y - su) * cols + x]) || (sd && src[(y + sd) * cols + x])) {
                                v = 1u;
                                local_changed = 1u;
                            }
                        }
                    }
                    dst[i] = v;
                }
                if (local_changed != 0u)
                    atomicOr(&s_changed, 1u);
                __syncthreads();
                final_src = dst;
                const bool done = (s_changed == 0u);
                __syncthreads();
                if (done)
                    break;
            }
            for (int i = tid; i < n_cells; i += 1024)
                seeds_out[i] = final_src[i] ? patch_info[i] : float4{};
        }

        // Wide support only proposes a local background color for matting.
        // It must never be sufficient for carving or a sky learning signal.
        __global__ void extend_seeds(const float4* seeds, float4* nearby, int cols, int rows, int radius) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= cols * rows)
                return;
            const int x = i % cols, y = i / cols;
            int best = radius * radius + 1;
            float4 nearest = seeds[i];
            if (nearest.w == 0.f) {
                for (int py = max(0, y - radius); py <= min(rows - 1, y + radius); ++py) {
                    for (int px = max(0, x - radius); px <= min(cols - 1, x + radius); ++px) {
                        const int d = (x - px) * (x - px) + (y - py) * (y - py);
                        const auto s = seeds[py * cols + px];
                        if (d < best && s.w > 0.f) {
                            nearest = s;
                            best = d;
                        }
                    }
                }
            }
            nearby[i] = nearest;
        }

        // A repeated transition between a dark occluder and the surrounding
        // sky contains information even when no whole patch sees through it.
        // Estimate coverage from the two local modes along a crossing.
        template <int Radius>
        __device__ float crossing_alpha(const BackgroundShCamera& cam, PhotoCHW photo, const uint8_t* valid,
                                        int n, int i, int x, int y, int step_x, int step_y, int stride,
                                        float value, float background) {
            float lo = value, hi = value;
            int dark = 0, light = 0;
            static_assert(Radius <= 15);
            for (int j = -Radius; j <= Radius; ++j) {
                const int p = i + j * stride;
                if (valid != nullptr && valid[p] == 0u)
                    return -1.f;
                if (cam.calibrated && !pixel_in_lens(cam, x + j * step_x, y + j * step_y))
                    return -1.f;
                const float v = photo[p] + photo[p + n] + photo[p + 2 * n];
                lo = fminf(lo, v);
                hi = fmaxf(hi, v);
                dark |= (v < 0.55f * background) << (j + Radius);
                light |= (v > 0.88f * background) << (j + Radius);
            }
            // At least two distinct dark runs separated by a verified sky-bright interval
            // (prevents dark window | pale plaster | dark window from triggering gap carving,
            // while keeping dark lattice | overcast sky | dark lattice responsive).
            if (!dark || !light || hi > 1.15f * background)
                return -1.f;
            const int first = __ffs(dark) - 1, last = 31 - __clz(dark);
            if (!(light & (((1 << last) - 1) & ~((1 << first) - 1))))
                return -1.f;
            return (hi - value) / (hi - lo);
        }

        // Local color propagation informs neutral uncertainty near boundaries.
        // Only directly observed, zero-support, non-finite-interior open-sky patches may emit clear sky,
        // and gap carving is restricted to zero-support rays above the horizon matching verified sky.
        template <bool Rolling>
        __global__ void label_rays(BackgroundShCamera cam, float3 up, PhotoCHW photo,
                                   const float4* seeds, const float4* nearby, int cols, int rows, uint8_t* raw,
                                   uint8_t* clear, bool refine,
                                   const uint8_t* cell_flags, int sup_scale, int scols, int srows,
                                   const uint8_t* valid,
                                   const uint32_t* patch_sup,
                                   const float4* patch_dome,
                                   const float* photo_gain) {
            __shared__ float m[12];
            if (threadIdx.x < 12)
                m[threadIdx.x] = cam.world_to_camera[threadIdx.x];
            __syncthreads();

            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            const int w = cam.width, h = cam.height, n = w * h;
            if (i >= n)
                return;
            if (valid != nullptr && valid[i] == 0u) {
                raw[i] = 128u;
                clear[i] = 0u;
                return;
            }
            const int x = i % w, y = i / w;
            float cam_ray[3];
            if (cam.calibrated) {
                if (!calibrated_camera_ray(cam, x, y, cam_ray)) {
                    raw[i] = 128u;
                    clear[i] = 0u;
                    return;
                }
            } else {
                cam_ray[0] = (static_cast<float>(x) + 0.5f - cam.cx) / cam.fx;
                cam_ray[1] = (static_cast<float>(y) + 0.5f - cam.cy) / cam.fy;
                cam_ray[2] = 1.0f;
            }
            const int bx = x / kSupportPatch, by = y / kSupportPatch;
            const int cell = by * cols + bx;
            const int sx = min(bx / sup_scale, scols - 1);
            const int sy = min(by / sup_scale, srows - 1);
            const uint8_t fl = cell_flags[sy * scols + sx];
            const bool has_sfm_support = (fl & kCellSupport) != 0u;
            const bool has_direct_sfm_support =
                (patch_sup != nullptr)
                    ? (((patch_sup[cell >> 5] >> (cell & 31)) & 1u) != 0u)
                    : has_sfm_support;
            const bool finite_interior = (fl & kCellFiniteF) != 0u;
            const bool open_aperture = (fl & kCellOpenAperture) != 0u;
            const bool landscape = (fl & kCellLandscape) != 0u;
            bool near_open_aperture = open_aperture;
            if (!near_open_aperture && has_sfm_support) {
                for (int dy = -1; dy <= 1 && !near_open_aperture; ++dy) {
                    const int nsy = sy + dy;
                    if (nsy < 0 || nsy >= srows)
                        continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nsx = sx + dx;
                        if (nsx >= 0 && nsx < scols && (cell_flags[nsy * scols + nsx] & kCellOpenAperture) != 0u) {
                            near_open_aperture = true;
                            break;
                        }
                    }
                }
            }
            float w_dir[3];
            world_ray<Rolling>(cam, m, x + 0.5f, y + 0.5f, cam_ray, w_dir);
            const float el_sin = (up.x * w_dir[0] + up.y * w_dir[1] + up.z * w_dir[2]) *
                                 rsqrtf(fmaxf(w_dir[0] * w_dir[0] + w_dir[1] * w_dir[1] + w_dir[2] * w_dir[2], 1e-20f));
            const bool above_horizon = el_sin > 0.04f;
            const bool well_below_horizon = el_sin <= -0.12f;
            const float r = photo[i], g = photo[i + n], b = photo[i + 2 * n];
            const auto distance = [&](float4 s) {
                const float dr = s.x - r, dg = s.y - g, db = s.z - b;
                return s.w > 0 ? (dr * dr + dg * dg + db * db) / s.w : 1.f;
            };
            const float direct_cost = distance(seeds[cell]);
            float cost = direct_cost;
            constexpr int radius = 4;
            if (cost > 0.0025f) {
                for (int py = max(0, by - radius); py <= min(rows - 1, by + radius); ++py)
                    for (int px = max(0, bx - radius); px <= min(cols - 1, bx + radius); ++px)
                        cost = fminf(cost, distance(seeds[py * cols + px]));
            }
            const auto sky = nearby[cell];
            // Check calibrated sky-dome compatibility for above-horizon rays outside direct SfM
            // support and planar finite interiors (rescues bare-tree sky gaps and near-roof sky
            // from false foreground sealing without touching dark branches, walls, roofs, or ground).
            bool dome_sky_match = false;
            bool dome_sky_tight = false;
            float4 dome_ref{};
            if (above_horizon && !has_direct_sfm_support && !(finite_interior && seeds[cell].w == 0.f) &&
                !landscape && photo_gain != nullptr && patch_dome != nullptr) {
                const float k_med = photo_gain[1];
                const float4 d = patch_dome[cell];
                const uint32_t pk = __float_as_uint(d.w);
                if (k_med > 0.5f && (pk & kPatchHasDomeColor) != 0u) {
                    const float sr = k_med * d.x;
                    const float sg = k_med * d.y;
                    const float sb = k_med * d.z;
                    const float s_sq = sr * sr + sg * sg + sb * sb;
                    const float max_rgb = fmaxf(r, fmaxf(g, b));
                    if (s_sq > 1e-4f && max_rgb < 0.96f) {
                        const float dr = r - sr, dg = g - sg, db = b - sb;
                        const float d2 = dr * dr + dg * dg + db * db;
                        if (d2 <= (0.11f * 0.11f) * s_sq) {
                            dome_sky_match = true;
                            dome_sky_tight = (sky.w > 0.f) && ((fl & kCellOverhead) == 0u) &&
                                             (d2 <= (0.08f * 0.08f) * s_sq);
                            dome_ref = make_float4(sr, sg, sb, s_sq);
                        }
                    } else if (s_sq > 1e-4f && max_rgb >= 0.96f && (fl & kCellOverhead) == 0u &&
                               sky.w > 0.f && fminf(r, fminf(g, b)) >= 0.85f &&
                               fminf(sr, fminf(sg, sb)) >= 0.72f &&
                               (fmaxf(sr, fmaxf(sg, sb)) - fminf(sr, fminf(sg, sb))) <= 0.15f) {
                        // Clipped bright overcast sky near rooftops (only when the predicted sky dome
                        // itself is bright and neutral, never rescuing white walls against blue sky):
                        // hold neutral rather than sealing as solid FG (255).
                        dome_sky_match = true;
                        dome_ref = make_float4(sr, sg, sb, s_sq);
                    }
                }
            }
            const float4 crossing_sky = (sky.w > 0.f) ? sky : (dome_sky_match ? dome_ref : float4{});
            // Never trigger gap-carving crossings inside a verified planar finite interior F (e.g.
            // narrow white plaster pillar between two dark windows); open coplanar apertures clear F.
            if (!finite_interior && !well_below_horizon && crossing_sky.w > 0.f &&
                x >= 6 && y >= 6 && x + 6 < w && y + 6 < h) {
                const float background = crossing_sky.x + crossing_sky.y + crossing_sky.z;
                const float value = r + g + b;
                float coverage = crossing_alpha<6>(cam, photo, valid, n, i, x, y, 1, 0, 1, value, background);
                if (coverage < 0.f)
                    coverage = crossing_alpha<6>(cam, photo, valid, n, i, x, y, 0, 1, w, value, background);
                // Once initial visibility has been fitted, also check
                // intervals as wide as a support patch. Missing the second
                // transition at the fine scale is not evidence of a surface.
                if (refine && coverage < 0.f && distance(crossing_sky) < 0.0225f &&
                    x >= 15 && y >= 15 && x + 15 < w && y + 15 < h) {
                    coverage = crossing_alpha<15>(cam, photo, valid, n, i, x, y, 1, 0, 1, value, background);
                    if (coverage < 0.f)
                        coverage = crossing_alpha<15>(cam, photo, valid, n, i, x, y, 0, 1, w, value, background);
                }
                if (coverage >= 0.f) {
                    // Only an above-horizon, zero-direct-support near-sky peak backed by nearby
                    // verified open-sky seeds (sky.w > 0) may request gap carving. For wide bare
                    // tree canopies (>64 px from an unobstructed seed), also allow a gap when the
                    // pixel is unobstructed overhead, matches the nearby verified open-sky seed
                    // AND tightly matches the calibrated directional sky dome (never clipped white),
                    // so white walls between dark windows remain protected while bare-tree sky gaps clear.
                    const bool near_verified_sky =
                        sky.w > 0.f &&
                        (cost < 0.0144f ||
                         (dome_sky_match && distance(sky) < 0.0144f && (fl & kCellOverhead) == 0u));
                    const bool gap = !has_direct_sfm_support && above_horizon && coverage < 0.2f &&
                                     near_verified_sky;
                    raw[i] = gap ? 64 : (coverage > 0.8f ? 192 : (dome_sky_tight ? 96 : 128));
                    clear[i] = 0;
                    return;
                }
            }
            float contrast = 0.f;
            if (cost < 0.01f) {
                const int xl = max(0, x - 1);
                const int xr = min(w - 1, x + 1);
                const int yu = max(0, y - 1);
                const int yd = min(h - 1, y + 1);
                const int il = y * w + xl;
                const int ir = y * w + xr;
                const int iu = yu * w + x;
                const int id = yd * w + x;
                const bool use_dx = (valid == nullptr || (valid[il] != 0u && valid[ir] != 0u)) &&
                                    (!cam.calibrated || (pixel_in_lens(cam, xl, y) && pixel_in_lens(cam, xr, y)));
                const bool use_dy = (valid == nullptr || (valid[iu] != 0u && valid[id] != 0u)) &&
                                    (!cam.calibrated || (pixel_in_lens(cam, x, yu) && pixel_in_lens(cam, x, yd)));
                for (int c = 0; c < 3; ++c) {
                    const int offset = c * n;
                    const float dx = use_dx ? photo[offset + ir] - photo[offset + il] : 0.0f;
                    const float dy = use_dy ? photo[offset + id] - photo[offset + iu] : 0.0f;
                    contrast += dx * dx + dy * dy;
                }
            }
            const bool low_contrast = contrast < 0.004f * (r * r + g * g + b * b);
            const bool low_contrast_match = cost < 0.01f && low_contrast;
            const bool direct_sky_seed = (seeds[cell].w > 0.f) && !has_direct_sfm_support;
            const bool open = direct_sky_seed && above_horizon && direct_cost < 0.01f && low_contrast;
            // Inside directly supported patches or planar finite interiors F (that are not verified open sky),
            // tighten the neutral band from 15% to 12% so smooth white/cream plaster walls exit the
            // 128 photometric nullspace and seal as foreground (255), while real clouds/sky stay neutral.
            // Distant landscape tightens it too, unless the ray is open sky or an open aperture.
            const bool finite_protected = has_direct_sfm_support || (finite_interior && seeds[cell].w == 0.f) ||
                                          (landscape && !open_aperture && !open);
            const float ref_cost = fminf(cost, distance(sky));
            const float neutral_thresh =
                (near_open_aperture && above_horizon) ? 0.04f : (finite_protected ? 0.0144f : 0.0225f);
            const bool uncertain = !well_below_horizon &&
                                   ((!open && !finite_protected && low_contrast_match) ||
                                    (ref_cost < neutral_thresh) || dome_sky_match);
            // A frame's exposure is not evidence against sky. Exclude locally clipped samples at either end.
            const bool safe_sky_bwd = fminf(r, fminf(g, b)) > 0.005f && fmaxf(r, fmaxf(g, b)) < 0.995f;
            raw[i] = open ? 0 : (uncertain ? (dome_sky_tight ? 96 : 128) : 255);
            clear[i] = open ? (safe_sky_bwd ? 3u : 2u) : 0u;
        }

        __global__ void route_ray_gradients(const float* labels, const float* alpha, float* rgb_grad,
                                            float* alpha_grad, float* error, int n, float repeat,
                                            const float* support, float carve_weight) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const float weight = support ? support[i] : 1.f;
            if (!(weight > 0))
                return;
            // Penalize coverage defects in optical depth. At a silhouette
            // use both the color and occupancy residual for adaptive sampling.
            const float a = alpha[i];
            const float carve = fminf(fmaxf(carve_weight, 0.0f), 1.0f);
            const float lam = 0.75f * carve;
            if (labels[i] == -0.05f) {
                // Non-destructive sky-appearance neutral pixel (e.g. bare-tree canopy gap that
                // failed 16x16 patch smoothness): never carve opacity or alter RGB gradients, only
                // attenuate MRNF densification error so sky residuals stop financing finite clouds.
                if (error && carve > 0.f)
                    error[i] *= (1.f - 0.95f * carve);
                return;
            }
            const bool mixed = labels[i] == -1.25f || labels[i] == -0.25f;
            if (mixed) {
                const float gap = labels[i] == -0.25f ? 1.f : 0.f;
                const float defect = gap > 0.f ? a : 1.f - a;
                const float scale = gap > 0.f ? carve : 1.f;
                if (defect > 0.05f && scale > 0.f)
                    alpha_grad[i] += scale * weight * (2.f * gap - 1.f) / (n * fmaxf(1.f - defect, 0.05f));
                // Preserve the photometric edge derivative on both sides.
                // Suppress densification error on verified sky gaps without bootstrap inflation,
                // while keeping full coverage error boost on thin dark foreground (gap == 0).
                if (error)
                    error[i] = (1.f - gap * carve) * (error[i] + (1.f - gap) * weight * 4.f * defect);
            } else if (labels[i] == -1.f && a < 0.995f) {
                // Bootstrap with the hit likelihood. After one pass also
                // minimize the remaining optical depth deficit. Unlike the
                // hit likelihood, this keeps a gradient on nearly solid rays.
                const float hit = 0.25f / fmaxf(a, 0.01f);
                const float density = 0.75f * repeat / fmaxf(1.f - a, 0.01f);
                alpha_grad[i] -= weight * (hit + density) / n;
                if (error)
                    error[i] += weight * 4.f * repeat * (1.f - a);
            }
            if (labels[i] >= -1.5f)
                return;
            // Suppress sky-floater densification/RGB updates and carve open-sky optical depth at 0.75*carve
            // (gentler than 1.0 so once repeat approaches 1.0, one sealed view (-0.25/a - 0.75*repeat/(1-a))
            // beats one stray open view while still keeping sky and thin lattices free of floaters from step 1).
            const float keep_photo = 1.f - carve;
            if (keep_photo == 0.f) {
                rgb_grad[i] = rgb_grad[n + i] = rgb_grad[2 * n + i] = 0.f;
                if (error)
                    error[i] = 0.f;
            } else {
                rgb_grad[i] *= keep_photo;
                rgb_grad[n + i] *= keep_photo;
                rgb_grad[2 * n + i] *= keep_photo;
                if (error)
                    error[i] *= keep_photo;
            }
            if (lam > 0.f)
                alpha_grad[i] += lam * weight / (n * fmaxf(1.f - a, 0.01f));
        }

        __global__ void __launch_bounds__(kThreads) finalize_sfm_sky_masks_kernel(
            const uint8_t* __restrict__ raw_state,
            const uint8_t* __restrict__ clear_sky,
            const uint8_t* __restrict__ valid,
            uint8_t* __restrict__ fg_seal_out,
            uint8_t* __restrict__ fg_bwd_out,
            float* __restrict__ seal_depth_out,
            const int W,
            const int H) {
            const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                if (valid != nullptr && valid[idx] == 0u) {
                    fg_seal_out[idx] = 0u;
                    fg_bwd_out[idx] = 255u;
                    seal_depth_out[idx] = 0.0f;
                    continue;
                }
                const int x = static_cast<int>(idx % static_cast<size_t>(W));
                const int y = static_cast<int>(idx / static_cast<size_t>(W));

                const uint8_t c = raw_state[idx];
                bool fg_eroded = (c == 255u);
                bool any_non_sky = (c != 0u);
                const int y0 = max(0, y - 2);
                const int y1 = min(H - 1, y + 2);
                const int x0 = max(0, x - 2);
                const int x1 = min(W - 1, x + 2);
                for (int ny = y0; ny <= y1 && (fg_eroded || !any_non_sky); ++ny) {
                    const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(W);
                    for (int nx = x0; nx <= x1; ++nx) {
                        const size_t nidx = row + static_cast<size_t>(nx);
                        if (valid != nullptr && valid[nidx] == 0u) {
                            fg_eroded = false;
                            any_non_sky = true;
                            continue;
                        }
                        const uint8_t v = raw_state[nidx];
                        if (v != 255u)
                            fg_eroded = false;
                        if (v != 0u)
                            any_non_sky = true;
                    }
                }

                fg_seal_out[idx] = fg_eroded ? 255u : 0u;
                fg_bwd_out[idx] = 255u;
                if (c == 64u || c == 192u) {
                    seal_depth_out[idx] = c == 64u ? -0.25f : -1.25f;
                    continue;
                }
                if (c == 96u) {
                    seal_depth_out[idx] = -0.05f;
                    continue;
                }

                // A one-pixel interior suffices for coverage supervision on
                // thin objects. Keep the wider margin for randomized compositing.
                bool interior = fg_eroded;
                if (!fg_eroded && c == 255u) {
                    interior = true;
                    for (int ny = max(0, y - 1); ny <= min(H - 1, y + 1); ++ny) {
                        for (int nx = max(0, x - 1); nx <= min(W - 1, x + 1); ++nx) {
                            const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(W) +
                                                static_cast<size_t>(nx);
                            if (valid != nullptr && valid[nidx] == 0u) {
                                interior = false;
                                continue;
                            }
                            interior &= raw_state[nidx] == 255u;
                        }
                    }
                }
                if (interior) {
                    seal_depth_out[idx] = !fg_eroded ? -1.25f : -1.f;
                } else if (!any_non_sky && clear_sky[idx] >= 2u) {
                    bool clear_eroded = true;
                    bool bwd_eroded = true;
                    const int cy0 = max(0, y - 3);
                    const int cy1 = min(H - 1, y + 3);
                    const int cx0 = max(0, x - 3);
                    const int cx1 = min(W - 1, x + 3);
                    for (int ny = cy0; ny <= cy1 && clear_eroded; ++ny) {
                        const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(W);
                        for (int nx = cx0; nx <= cx1; ++nx) {
                            const size_t nidx = row + static_cast<size_t>(nx);
                            if (valid != nullptr && valid[nidx] == 0u) {
                                clear_eroded = false;
                                bwd_eroded = false;
                                break;
                            }
                            const uint8_t cv = clear_sky[nidx];
                            if (cv < 2u) {
                                clear_eroded = false;
                                bwd_eroded = false;
                                break;
                            }
                            if (cv < 3u)
                                bwd_eroded = false;
                        }
                    }
                    seal_depth_out[idx] = clear_eroded ? -2.0f : 0.0f;
                    if (bwd_eroded)
                        fg_bwd_out[idx] = 0u;
                } else {
                    seal_depth_out[idx] = 0.0f;
                }
            }
        }

        template <bool Rolling>
        __global__ void __launch_bounds__(kThreads) accumulate_sky_floater_votes_kernel(
            const float* __restrict__ means,
            const float* __restrict__ raw_opacities,
            const uint8_t* __restrict__ zone_flags,
            const int zone_flags_n,
            const bool* __restrict__ core_mask,
            const int core_mask_n,
            const size_t num_splats,
            const BackgroundShCamera camera,
            const float* __restrict__ seal_depth,
            const uint8_t* __restrict__ fg_bwd,
            const float* __restrict__ rendered_alpha,
            const float* __restrict__ rendered_depth,
            const float* __restrict__ cam_center,
            const float3 cap_center,
            const float min_cap_radius2,
            const float3 up_axis,
            uint32_t* __restrict__ vis_cnt,
            uint32_t* __restrict__ sky_cnt,
            uint32_t* __restrict__ fg_cnt) {
            __shared__ float s_w2c[12];
            __shared__ float s_cam_pos[3];
            if (threadIdx.x < 12)
                s_w2c[threadIdx.x] = camera.world_to_camera[threadIdx.x];
            if (threadIdx.x < 3)
                s_cam_pos[threadIdx.x] = cam_center[threadIdx.x];
            __syncthreads();

            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats)
                return;
            if (raw_opacities[i] <= -4.6f) // op <= 0.01 already dead
                return;
            if (core_mask != nullptr && i < static_cast<size_t>(core_mask_n) && core_mask[i])
                return;
            if (zone_flags != nullptr && i < static_cast<size_t>(zone_flags_n) && (zone_flags[i] & 3u) == 0u)
                return; // A_solid LiDAR surface is never a sky floater

            const float mx = means[i * 3u + 0u];
            const float my = means[i * 3u + 1u];
            const float mz = means[i * 3u + 2u];
            if (!isfinite(mx) || !isfinite(my) || !isfinite(mz))
                return;

            if (min_cap_radius2 > 0.0f) {
                const float dx = mx - cap_center.x;
                const float dy = my - cap_center.y;
                const float dz = mz - cap_center.z;
                if (dx * dx + dy * dy + dz * dz < min_cap_radius2)
                    return;
            }

            float2 pixel;
            float depth;
            float3 center = make_float3(s_cam_pos[0], s_cam_pos[1], s_cam_pos[2]);
            if constexpr (Rolling) {
                if (!rolling_project(camera, make_float3(mx, my, mz), pixel, depth, center))
                    return;
            }
            const float vx = mx - center.x;
            const float vy = my - center.y;
            const float vz = mz - center.z;
            const float dist2 = vx * vx + vy * vy + vz * vz;
            if (!(dist2 > 0.25f))
                return;
            const float el_sin = (vx * up_axis.x + vy * up_axis.y + vz * up_axis.z) * rsqrtf(dist2);
            if (el_sin <= 0.04f)
                return;

            if constexpr (!Rolling) {
                const float cx_cam = s_w2c[0] * mx + s_w2c[1] * my + s_w2c[2] * mz + s_w2c[3];
                const float cy_cam = s_w2c[4] * mx + s_w2c[5] * my + s_w2c[6] * mz + s_w2c[7];
                const float cz_cam = s_w2c[8] * mx + s_w2c[9] * my + s_w2c[10] * mz + s_w2c[11];
                if (!project_camera_point(camera, make_float3(cx_cam, cy_cam, cz_cam), pixel, depth))
                    return;
            }
            if (!(depth > 0.5f))
                return;
            if (!(pixel.x >= 2.0f && pixel.x < static_cast<float>(camera.width - 2) && pixel.y >= 2.0f &&
                  pixel.y < static_cast<float>(camera.height - 2)))
                return;
            const int px = static_cast<int>(floorf(pixel.x));
            const int py = static_cast<int>(floorf(pixel.y));

            const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(camera.width) + static_cast<size_t>(px);
            if (camera.calibrated) {
                float pixel_ray[3];
                if (!calibrated_camera_ray(camera, px, py, pixel_ray))
                    return;
            }
            if (rendered_alpha != nullptr && rendered_depth != nullptr) {
                const float ra = rendered_alpha[pidx];
                if (ra > 0.50f) {
                    const float rd = rendered_depth[pidx] / ra;
                    if (isfinite(rd) && rd > 0.1f && depth > 1.35f * rd + 0.5f)
                        return; // occluded behind nearer foreground geometry
                }
            }
            vis_cnt[i] += 1u;
            if (fg_bwd[pidx] != 0u) {
                fg_cnt[i] += 1u;
            } else if (seal_depth[pidx] < -1.5f) {
                sky_cnt[i] += 1u;
            }
        }

        template <int Degree>
        __global__ void __launch_bounds__(kThreads) suppress_sky_floaters_kernel(
            const float* __restrict__ means,
            const float* __restrict__ sh0,
            float* __restrict__ raw_opacities,
            const uint32_t* __restrict__ vis_cnt,
            const uint32_t* __restrict__ sky_cnt,
            const uint32_t* __restrict__ fg_cnt,
            const size_t num_splats,
            const float* __restrict__ coeffs,
            const SkyResidualGrid residual,
            const float3 cap_center,
            const int min_vis,
            const float min_sky_ratio,
            const float far_uncond_r2,
            uint32_t* __restrict__ out_killed_count) {
            constexpr int K = sky::num_coeffs(Degree);
            __shared__ float shared_coeffs[3 * K];
            for (int t = threadIdx.x; t < 3 * K; t += blockDim.x)
                shared_coeffs[t] = coeffs[t];
            __syncthreads();

            const bool has_res = (residual.res_rgb != nullptr && residual.width > 0 &&
                                  residual.height > 0 && residual.strength > 0.0f);
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats)
                return;

            const int v = static_cast<int>(vis_cnt[i]);
            if (v < min_vis || fg_cnt[i] != 0u)
                return;
            if (static_cast<float>(sky_cnt[i]) < min_sky_ratio * static_cast<float>(v))
                return;

            // Direction from scene center to splat -> compare against sky model (protects dark wires/antennas).
            const float dx = means[i * 3u + 0u] - cap_center.x;
            const float dy = means[i * 3u + 1u] - cap_center.y;
            const float dz = means[i * 3u + 2u] - cap_center.z;
            const float dist2 = dx * dx + dy * dy + dz * dz;
            const bool is_far_uncond = (far_uncond_r2 > 0.0f && dist2 > far_uncond_r2);
            if (!is_far_uncond) {
                constexpr float kShC0 = 0.28209479177387814f;
                const float r = fminf(fmaxf(0.5f + kShC0 * sh0[i * 3u + 0u], 0.0f), 1.5f);
                const float g = fminf(fmaxf(0.5f + kShC0 * sh0[i * 3u + 1u], 0.0f), 1.5f);
                const float b = fminf(fmaxf(0.5f + kShC0 * sh0[i * 3u + 2u], 0.0f), 1.5f);
                const float lum = fmaxf(r, fmaxf(g, b));
                const float cmin = fminf(r, fminf(g, b));
                const float sat = (lum > 1e-4f) ? ((lum - cmin) / lum) : 0.0f;

                const float inv_n = rsqrtf(fmaxf(dist2, 1e-12f));
                const float wx = dx * inv_n;
                const float wy = dy * inv_n;
                const float wz = dz * inv_n;

                float basis[K];
                sky::eval_basis<Degree, float>(wx, wy, wz, basis);
                float bg_r = sky_channel<Degree>(shared_coeffs, basis, 0);
                float bg_g = sky_channel<Degree>(shared_coeffs, basis, 1);
                float bg_b = sky_channel<Degree>(shared_coeffs, basis, 2);
                if (has_res) {
                    const ResBilinearTap tap = compute_sky_res_tap(residual, wx, wy, wz);
                    if (tap.gate > 0.0f) {
                        bg_r = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 0), bg_r);
                        bg_g = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 1), bg_g);
                        bg_b = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 2), bg_b);
                    }
                }
                bg_r = has_res ? core::sky_radiance(bg_r) : fmaxf(bg_r, 0.0f);
                bg_g = has_res ? core::sky_radiance(bg_g) : fmaxf(bg_g, 0.0f);
                bg_b = has_res ? core::sky_radiance(bg_b) : fmaxf(bg_b, 0.0f);

                const float diff_bg =
                    sqrtf(((r - bg_r) * (r - bg_r) + (g - bg_g) * (g - bg_g) + (b - bg_b) * (b - bg_b)) / 3.0f);
                const bool sky_colored = (diff_bg < 0.30f) || (lum > 0.65f && sat < 0.25f);
                if (!sky_colored)
                    return;
            }

            raw_opacities[i] = -10.0f;
            if (out_killed_count != nullptr)
                atomicAdd(out_killed_count, 1u);
        }

        template <int Degree, bool Rolling>
        __device__ __forceinline__ int evaluate_sfm_sky_sample(
            const float px_w,
            const float py_w,
            const float pz_w,
            const float* __restrict__ s_w2c,
            const float* __restrict__ s_cam_pos,
            const float* __restrict__ shared_coeffs,
            const BackgroundShCamera& camera,
            const SkyResidualGrid& residual,
            const bool has_res,
            const float* __restrict__ raw_render_chw,
            const FloatImageView& corr_render_chw,
            const PhotoCHW& photo_chw,
            const float* __restrict__ seal_depth,
            const uint8_t* __restrict__ fg_bwd_mask,
            const float* __restrict__ valid_mask,
            const float* __restrict__ rendered_alpha,
            const float* __restrict__ rendered_depth,
            const float3 up_axis,
            const FloatImageView& corrected_sky,
            const bool strict_fg_only,
            float2* out_pixel = nullptr,
            float* out_depth = nullptr) {
            constexpr int K = sky::num_coeffs(Degree);
            float2 pixel;
            float depth;
            float3 center = make_float3(s_cam_pos[0], s_cam_pos[1], s_cam_pos[2]);
            if constexpr (Rolling) {
                if (!rolling_project(camera, make_float3(px_w, py_w, pz_w), pixel, depth, center))
                    return 0;
            }
            const float vx = px_w - center.x;
            const float vy = py_w - center.y;
            const float vz = pz_w - center.z;
            const float dist2 = vx * vx + vy * vy + vz * vz;
            if (!(dist2 > 0.25f))
                return 0;

            if constexpr (!Rolling) {
                const float cx_cam = s_w2c[0] * px_w + s_w2c[1] * py_w + s_w2c[2] * pz_w + s_w2c[3];
                const float cy_cam = s_w2c[4] * px_w + s_w2c[5] * py_w + s_w2c[6] * pz_w + s_w2c[7];
                const float cz_cam = s_w2c[8] * px_w + s_w2c[9] * py_w + s_w2c[10] * pz_w + s_w2c[11];
                if (!project_camera_point(camera, make_float3(cx_cam, cy_cam, cz_cam), pixel, depth))
                    return 0;
            }
            if (!(depth > 0.5f))
                return 0;
            // Bounds in float first: a rational lens projects finite pixels far past the int range.
            if (!(pixel.x >= 2.0f && pixel.x < static_cast<float>(camera.width - 2) && pixel.y >= 2.0f &&
                  pixel.y < static_cast<float>(camera.height - 2)))
                return 0;
            const int px = static_cast<int>(floorf(pixel.x));
            const int py = static_cast<int>(floorf(pixel.y));

            const size_t img_n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(camera.width) + static_cast<size_t>(px);
            if (valid_mask != nullptr && valid_mask[pidx] <= 0.0f)
                return 0; // masked-out / ignored pixel: abstain
            float pixel_ray[3];
            if (!calibrated_camera_ray(camera, px, py, pixel_ray))
                return 0; // the lens has no ray at this pixel (HOLD): abstain from both outcomes
            if (out_pixel != nullptr)
                *out_pixel = pixel;
            if (out_depth != nullptr)
                *out_depth = depth;

            const float sd = (seal_depth != nullptr) ? seal_depth[pidx] : -1.0f;
            const bool is_geom_open_sky = (seal_depth != nullptr && sd < -1.5f);
            const bool is_sky_gap = (seal_depth != nullptr && sd > -0.5f && sd < -0.1f);
            const bool is_ambiguous_sky = (seal_depth != nullptr && sd > -0.08f && sd < -0.02f);
            const bool is_hold_sky = (seal_depth != nullptr && sd > -0.02f && sd < 0.02f);

            // Universal occlusion culling on every pixel (including OPEN_SKY): never allow a
            // misclassified front wall to vote against real surfaces behind it.
            // Resolve HOLD/ambiguous eligibility BEFORE returning -1 so occluded HOLD pixels
            // abstain (0) and never enable wing voting.
            float rd = 0.0f;
            bool has_surface = false;
            const float ra = rendered_alpha[pidx];
            if (!isfinite(ra))
                return 0;
            if (ra > 0.50f) {
                const float d = rendered_depth[pidx] / ra;
                if (!isfinite(d) || d <= 0.1f)
                    return 0;
                if (depth > 1.25f * d + 0.5f)
                    return (is_hold_sky || is_ambiguous_sky) ? 0 : -1;
                rd = d;
                has_surface = true;
            }

            const float ir = photo_chw[pidx];
            const float ig = photo_chw[img_n + pidx];
            const float ib = photo_chw[2u * img_n + pidx];
            const float cr = corr_render_chw.load(pidx);
            const float cg = corr_render_chw.load(img_n + pidx);
            const float cb = corr_render_chw.load(2u * img_n + pidx);
            const float e_corr = ((ir - cr) * (ir - cr) + (ig - cg) * (ig - cg) + (ib - cb) * (ib - cb)) / 3.0f;

            const float inv_d = rsqrtf(dist2);
            const float wx = vx * inv_d;
            const float wy = vy * inv_d;
            const float wz = vz * inv_d;
            const float el_sin = wx * up_axis.x + wy * up_axis.y + wz * up_axis.z;
            const bool direct_clear_sky = (fg_bwd_mask == nullptr || fg_bwd_mask[pidx] == 0u);
            const bool is_open_sky = direct_clear_sky && is_geom_open_sky;

            // Outcome A: geometrically open sky (even if radiometrically clipped/blocked from sky
            // learning), verified narrow sky gap, or above-horizon ambiguous/HOLD boundary.
            // Never allow sky-colored clouds on clipped open sky or HOLD boundaries to self-validate as FG.
            bool block_open_sky_fg = false;
            if (el_sin > 0.04f && (is_geom_open_sky || is_sky_gap || is_ambiguous_sky || is_hold_sky)) {
                float basis[K];
                sky::eval_basis<Degree, float>(wx, wy, wz, basis);
                float sr = sky_channel<Degree>(shared_coeffs, basis, 0);
                float sg = sky_channel<Degree>(shared_coeffs, basis, 1);
                float sb = sky_channel<Degree>(shared_coeffs, basis, 2);
                if (has_res) {
                    const ResBilinearTap tap = compute_sky_res_tap(residual, wx, wy, wz);
                    if (tap.gate > 0.0f) {
                        sr = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 0), sr);
                        sg = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 1), sg);
                        sb = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 2), sb);
                    }
                }
                sr = has_res ? core::sky_radiance(sr) : fmaxf(sr, 0.0f);
                sg = has_res ? core::sky_radiance(sg) : fmaxf(sg, 0.0f);
                sb = has_res ? core::sky_radiance(sb) : fmaxf(sb, 0.0f);
                const float e_sky = ((ir - sr) * (ir - sr) + (ig - sg) * (ig - sg) + (ib - sb) * (ib - sb)) / 3.0f;
                const float rr = raw_render_chw[pidx];
                const float rg = raw_render_chw[img_n + pidx];
                const float rb = raw_render_chw[2u * img_n + pidx];
                const float e_raw = ((ir - rr) * (ir - rr) + (ig - rg) * (ig - rg) + (ib - rb) * (ib - rb)) / 3.0f;
                const float raw_sq = rr * rr + rg * rg + rb * rb;
                const float k_ppisp =
                    (raw_sq > 1e-4f) ? fminf(1.85f, fmaxf(0.55f, (cr * rr + cg * rg + cb * rb) / raw_sq)) : 1.0f;
                const float sr_p = corrected_sky.data ? corrected_sky.load(pidx) : fminf(1.f, k_ppisp * sr);
                const float sg_p = corrected_sky.data ? corrected_sky.load(img_n + pidx) : fminf(1.f, k_ppisp * sg);
                const float sb_p = corrected_sky.data ? corrected_sky.load(2u * img_n + pidx) : fminf(1.f, k_ppisp * sb);
                const float e_sky_ppisp =
                    ((ir - sr_p) * (ir - sr_p) + (ig - sg_p) * (ig - sg_p) + (ib - sb_p) * (ib - sb_p)) / 3.0f;
                const float e_ren_vs_sky =
                    ((cr - sr_p) * (cr - sr_p) + (cg - sg_p) * (cg - sg_p) + (cb - sb_p) * (cb - sb_p)) / 3.0f;
                constexpr float kSkyBeatMargin = 0.0025f;         // 0.05^2 RMS
                constexpr float kOpenSkyPhotoMatchMse = 0.0081f;  // 0.09^2 RMS
                constexpr float kOpenSkyRenderMatchMse = 0.0064f; // 0.08^2 RMS
                const bool ppisp_active = fabsf(k_ppisp - 1.0f) > 0.02f;
                const bool sky_match = corrected_sky.data
                                           ? e_sky_ppisp - e_corr <= kSkyBeatMargin
                                           : (e_sky - e_raw <= kSkyBeatMargin ||
                                              (ppisp_active && e_sky_ppisp - e_corr <= kSkyBeatMargin));
                const float max_i = fmaxf(ir, fmaxf(ig, ib));
                const float min_i = fminf(ir, fminf(ig, ib));
                const bool clipped_geom_open_sky =
                    is_geom_open_sky && !direct_clear_sky && max_i >= 0.96f && min_i >= 0.85f;
                if ((is_open_sky && sky_match) ||
                    (clipped_geom_open_sky && sky_match && e_sky_ppisp <= 0.0225f)) {
                    return 1;
                }
                if (is_geom_open_sky) {
                    // Block FG self-validation on both direct and radiometrically-clipped open sky.
                    block_open_sky_fg =
                        (e_sky_ppisp <= kOpenSkyPhotoMatchMse) || (e_ren_vs_sky <= kOpenSkyRenderMatchMse) ||
                        (!direct_clear_sky && max_i >= 0.96f && min_i >= 0.85f);
                } else {
                    constexpr float kStrictNeutralSkyMse = 0.0036f; // 0.06^2 RMS
                    const float min_sr = fminf(sr_p, fminf(sg_p, sb_p));
                    const float max_sr = fmaxf(sr_p, fmaxf(sg_p, sb_p));
                    const bool clipped_bright_sky =
                        max_i >= 0.97f && min_i >= 0.88f && min_sr >= 0.72f && (max_sr - min_sr) <= 0.15f;
                    block_open_sky_fg =
                        ((e_sky_ppisp <= kStrictNeutralSkyMse) && (e_ren_vs_sky <= kStrictNeutralSkyMse)) ||
                        clipped_bright_sky;
                }
            }

            // Outcome B: verified physical surface support (for wing samples on large splats,
            // require an explicitly foreground-labeled pixel so wings only protect genuine geometry).
            const bool fg_pixel_ok = !strict_fg_only || (seal_depth == nullptr || (sd < -0.5f && sd > -1.5f));
            if (!block_open_sky_fg && fg_pixel_ok && has_surface && fabsf(depth - rd) <= 0.25f * rd + 0.5f) {
                constexpr float kSurfaceMatchMse = 0.0225f; // 0.15^2 RMS
                if (e_corr <= kSurfaceMatchMse) {
                    return 2;
                }
            }
            return (!strict_fg_only && is_geom_open_sky) ? -2 : 0;
        }

        template <int Degree, bool Rolling>
        __global__ void __launch_bounds__(kThreads) accumulate_sfm_sky_evidence_kernel(
            const float* __restrict__ means,
            const float* __restrict__ raw_opacities,
            const size_t num_splats,
            const BackgroundShCamera camera,
            const float* __restrict__ coeffs,
            const SkyResidualGrid residual,
            const float* __restrict__ raw_render_chw,
            FloatImageView corr_render_chw,
            PhotoCHW photo_chw,
            const float* __restrict__ seal_depth,
            const uint8_t* __restrict__ fg_bwd_mask,
            const float* __restrict__ valid_mask,
            const float* __restrict__ rendered_alpha,
            const float* __restrict__ rendered_depth,
            const float* __restrict__ cam_center,
            const float3 up_axis,
            uint32_t* __restrict__ vis_cnt,
            uint32_t* __restrict__ sky_cnt,
            uint32_t* __restrict__ fg_cnt,
            FloatImageView corrected_sky,
            const float* __restrict__ log_scales,
            const float* __restrict__ rotations) {
            constexpr int K = sky::num_coeffs(Degree);
            __shared__ float s_w2c[12];
            __shared__ float s_cam_pos[3];
            __shared__ float shared_coeffs[3 * K];
            if (threadIdx.x < 12)
                s_w2c[threadIdx.x] = camera.world_to_camera[threadIdx.x];
            if (threadIdx.x < 3)
                s_cam_pos[threadIdx.x] = cam_center[threadIdx.x];
            for (int t = threadIdx.x; t < 3 * K; t += blockDim.x)
                shared_coeffs[t] = coeffs[t];
            __syncthreads();

            const bool has_res = (residual.res_rgb != nullptr && residual.width > 0 &&
                                  residual.height > 0 && residual.strength > 0.0f);
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats)
                return;
            if (raw_opacities[i] <= -4.6f)
                return;
            if (rendered_alpha == nullptr || rendered_depth == nullptr)
                return;

            const float mx = means[i * 3u + 0u];
            const float my = means[i * 3u + 1u];
            const float mz = means[i * 3u + 2u];
            if (!isfinite(mx) || !isfinite(my) || !isfinite(mz))
                return;

            float2 center_px = make_float2(0.0f, 0.0f);
            float center_depth = 0.0f;
            int vote = evaluate_sfm_sky_sample<Degree, Rolling>(
                mx, my, mz, s_w2c, s_cam_pos, shared_coeffs, camera, residual, has_res,
                raw_render_chw, corr_render_chw, photo_chw, seal_depth, fg_bwd_mask, valid_mask,
                rendered_alpha, rendered_depth, up_axis, corrected_sky, /*strict_fg_only=*/false,
                &center_px, &center_depth);

            // Giant clouds behind facades or along the skyline often have strictly occluded
            // centers (vote == -1) or unoccluded open-sky abstaining centers (vote == -2) while
            // their rendered EWA wings poke into verified open sky. HOLD, ambiguous, masked, and
            // invalid centers always return 0 and never trigger wings.
            if ((vote == -1 || vote == -2) && log_scales != nullptr && rotations != nullptr && center_depth > 0.5f) {
                const float ls0 = log_scales[i * 3u + 0u];
                const float ls1 = log_scales[i * 3u + 1u];
                const float ls2 = log_scales[i * 3u + 2u];
                if (isfinite(ls0) && isfinite(ls1) && isfinite(ls2)) {
                    const float s0 = expf(fminf(ls0, 6.0f));
                    const float s1 = expf(fminf(ls1, 6.0f));
                    const float s2 = expf(fminf(ls2, 6.0f));
                    const float smax = fmaxf(s0, fmaxf(s1, s2));
                    const float op_i = 1.0f / (1.0f + expf(-raw_opacities[i]));
                    if (smax >= 0.35f && op_i >= 0.08f) {
                        const float qr = rotations[i * 4u + 0u];
                        const float qx = rotations[i * 4u + 1u];
                        const float qy = rotations[i * 4u + 2u];
                        const float qz = rotations[i * 4u + 3u];
                        const float qn = qr * qr + qx * qx + qy * qy + qz * qz;
                        if (isfinite(qn) && qn > 1e-8f) {
                            const float inv_qn = 2.0f / qn;
                            const float3 ax[3] = {
                                make_float3(1.0f - (qy * qy + qz * qz) * inv_qn,
                                            (qx * qy + qr * qz) * inv_qn,
                                            (qx * qz - qr * qy) * inv_qn),
                                make_float3((qx * qy - qr * qz) * inv_qn,
                                            1.0f - (qx * qx + qz * qz) * inv_qn,
                                            (qy * qz + qr * qx) * inv_qn),
                                make_float3((qx * qz + qr * qy) * inv_qn,
                                            (qy * qz - qr * qx) * inv_qn,
                                            1.0f - (qx * qx + qy * qy) * inv_qn),
                            };
                            const float sc[3] = {s0, s1, s2};
                            // Match FastGS analytic EWA covariance (exact analytic lens Jacobian +
                            // exact mip_filter dilation 0.1 I / 0.3 I + Cauchy-Binet raw determinant)
                            // so world-coordinate offsets and high-anisotropy slivers never fabricate
                            // sky votes on primitives rejected by the rasterizer.
                            float3 jw_r1 = make_float3(0.0f, 0.0f, 0.0f);
                            float3 jw_r2 = make_float3(0.0f, 0.0f, 0.0f);
                            bool jac_ok = false;
                            if constexpr (Rolling) {
                                fast::RollingLens rlens{};
                                rlens.frame.params = sensor(camera);
                                rlens.kind = camera.model == sky::kModelPinhole
                                                 ? fast::ProjectionKind::DistortedPerspective
                                                 : fast::ProjectionKind::Fisheye;
                                rlens.domain_limit = camera.calibrated ? camera.radial_limit : 1.e8f;
                                rlens.num_distortion = camera.num_distortion;
                                rlens.render_min_dx = camera.render_min_dx;
                                rlens.render_max_dx = camera.render_max_dx;
                                rlens.render_min_dy = camera.render_min_dy;
                                rlens.render_max_dy = camera.render_max_dy;
#pragma unroll
                                for (int d = 0; d < 12; ++d)
                                    rlens.distortion[d] = camera.distortion[d];
                                const auto rs = fast::rolling::solve_rolling_shutter_projection(
                                    make_float3(mx, my, mz), rlens, camera.fx, camera.fy, camera.cx, camera.cy);
                                if (rs.p.valid) {
                                    jw_r1 = rs.world_row(rs.k0);
                                    jw_r2 = rs.world_row(rs.k1);
                                    jac_ok = isfinite(jw_r1.x) && isfinite(jw_r1.y) && isfinite(jw_r1.z) &&
                                             isfinite(jw_r2.x) && isfinite(jw_r2.y) && isfinite(jw_r2.z);
                                }
                            } else {
                                // Double-precision w2c transform prevents catastrophic float32 cancellation
                                // when world coordinates are thousands of meters from the origin.
                                const float cam_x = static_cast<float>(
                                    static_cast<double>(s_w2c[0]) * static_cast<double>(mx) +
                                    static_cast<double>(s_w2c[1]) * static_cast<double>(my) +
                                    static_cast<double>(s_w2c[2]) * static_cast<double>(mz) +
                                    static_cast<double>(s_w2c[3]));
                                const float cam_y = static_cast<float>(
                                    static_cast<double>(s_w2c[4]) * static_cast<double>(mx) +
                                    static_cast<double>(s_w2c[5]) * static_cast<double>(my) +
                                    static_cast<double>(s_w2c[6]) * static_cast<double>(mz) +
                                    static_cast<double>(s_w2c[7]));
                                const float cam_z = static_cast<float>(
                                    static_cast<double>(s_w2c[8]) * static_cast<double>(mx) +
                                    static_cast<double>(s_w2c[9]) * static_cast<double>(my) +
                                    static_cast<double>(s_w2c[10]) * static_cast<double>(mz) +
                                    static_cast<double>(s_w2c[11]));
                                fast::NativeLens nlens{};
                                nlens.kind = camera.model == sky::kModelPinhole
                                                 ? fast::ProjectionKind::DistortedPerspective
                                                 : fast::ProjectionKind::Fisheye;
                                nlens.domain_limit = camera.calibrated ? camera.radial_limit : 1.e8f;
                                nlens.num_distortion = camera.num_distortion;
                                nlens.render_min_dx = camera.render_min_dx;
                                nlens.render_max_dx = camera.render_max_dx;
                                nlens.render_min_dy = camera.render_min_dy;
                                nlens.render_max_dy = camera.render_max_dy;
#pragma unroll
                                for (int d = 0; d < 12; ++d)
                                    nlens.distortion[d] = camera.distortion[d];
                                const auto proj = fast::native::project<float>(
                                    nlens, camera.fx, camera.fy, camera.cx, camera.cy, cam_x, cam_y, cam_z);
                                if (proj.valid) {
                                    const float4 w2c_r1 = make_float4(s_w2c[0], s_w2c[1], s_w2c[2], s_w2c[3]);
                                    const float4 w2c_r2 = make_float4(s_w2c[4], s_w2c[5], s_w2c[6], s_w2c[7]);
                                    const float4 w2c_r3 = make_float4(s_w2c[8], s_w2c[9], s_w2c[10], s_w2c[11]);
                                    jw_r1 = fast::native::jw_row(proj.j[0], proj.j[1], proj.j[2], w2c_r1, w2c_r2, w2c_r3);
                                    jw_r2 = fast::native::jw_row(proj.j[3], proj.j[4], proj.j[5], w2c_r1, w2c_r2, w2c_r3);
                                    jac_ok = isfinite(jw_r1.x) && isfinite(jw_r1.y) && isfinite(jw_r1.z) &&
                                             isfinite(jw_r2.x) && isfinite(jw_r2.y) && isfinite(jw_r2.z);
                                }
                            }
                            // Match FastGS FP32 3D-to-2D covariance construction (cov3d -> jwc -> cov2d ->
                            // det_raw -> dilation -> output_opacity) identically so severely anisotropic
                            // slivers rejected by FastGS never emit destructive sky votes via wings.
                            const float qxx = qx * qx * inv_qn, qyy = qy * qy * inv_qn, qzz = qz * qz * inv_qn;
                            const float qxy = qx * qy * inv_qn, qxz = qx * qz * inv_qn, qyz = qy * qz * inv_qn;
                            const float qrx = qr * qx * inv_qn, qry = qr * qy * inv_qn, qrz = qr * qz * inv_qn;
                            const float r11 = 1.0f - (qyy + qzz), r12 = qxy - qrz, r13 = qry + qxz;
                            const float r21 = qrz + qxy, r22 = 1.0f - (qxx + qzz), r23 = qyz - qrx;
                            const float r31 = qxz - qry, r32 = qrx + qyz, r33 = 1.0f - (qxx + qyy);
                            const float vx = expf(2.0f * fminf(ls0, 6.0f));
                            const float vy = expf(2.0f * fminf(ls1, 6.0f));
                            const float vz = expf(2.0f * fminf(ls2, 6.0f));
                            const float rs11 = r11 * vx, rs12 = r12 * vy, rs13 = r13 * vz;
                            const float rs21 = r21 * vx, rs22 = r22 * vy, rs23 = r23 * vz;
                            const float rs31 = r31 * vx, rs32 = r32 * vy, rs33 = r33 * vz;
                            const float c11 = rs11 * r11 + rs12 * r12 + rs13 * r13;
                            const float c12 = rs11 * r21 + rs12 * r22 + rs13 * r23;
                            const float c13 = rs11 * r31 + rs12 * r32 + rs13 * r33;
                            const float c22 = rs21 * r21 + rs22 * r22 + rs23 * r23;
                            const float c23 = rs21 * r31 + rs22 * r32 + rs23 * r33;
                            const float c33 = rs31 * r31 + rs32 * r32 + rs33 * r33;
                            float raw_xx = 0.0f, raw_xy = 0.0f, raw_yy = 0.0f;
                            if (jac_ok) {
                                const float3 jwc_r1 = make_float3(
                                    jw_r1.x * c11 + jw_r1.y * c12 + jw_r1.z * c13,
                                    jw_r1.x * c12 + jw_r1.y * c22 + jw_r1.z * c23,
                                    jw_r1.x * c13 + jw_r1.y * c23 + jw_r1.z * c33);
                                const float3 jwc_r2 = make_float3(
                                    jw_r2.x * c11 + jw_r2.y * c12 + jw_r2.z * c13,
                                    jw_r2.x * c12 + jw_r2.y * c22 + jw_r2.z * c23,
                                    jw_r2.x * c13 + jw_r2.y * c23 + jw_r2.z * c33);
                                raw_xx = jwc_r1.x * jw_r1.x + jwc_r1.y * jw_r1.y + jwc_r1.z * jw_r1.z;
                                raw_xy = jwc_r1.x * jw_r2.x + jwc_r1.y * jw_r2.y + jwc_r1.z * jw_r2.z;
                                raw_yy = jwc_r2.x * jw_r2.x + jwc_r2.y * jw_r2.y + jwc_r2.z * jw_r2.z;
                            }
                            const float raw_det =
                                camera.mip_filter ? fmaxf(raw_xx * raw_yy - raw_xy * raw_xy, 0.0f) : 0.0f;
                            const float kernel_size =
                                camera.mip_filter ? lfs::training::kMipFilterDilation : lfs::training::kSplatDilation;
                            const float cov_xx = raw_xx + kernel_size;
                            const float cov_xy = raw_xy;
                            const float cov_yy = raw_yy + kernel_size;
                            const float cov_det = cov_xx * cov_yy - cov_xy * cov_xy;
                            const float op_mip =
                                (jac_ok && isfinite(cov_det) && cov_det >= 1e-6f)
                                    ? (camera.mip_filter
                                           ? (op_i * sqrtf(fminf(fmaxf(raw_det / cov_det, 0.0f), 1.0f)))
                                           : op_i)
                                    : 0.0f;
                            if (jac_ok && isfinite(cov_det) && cov_det >= 1e-6f && op_mip >= 0.08f) {
                                const float inv_det = 1.0f / cov_det;
                                const float ic_xx = cov_yy * inv_det;
                                const float ic_xy = -cov_xy * inv_det;
                                const float ic_yy = cov_xx * inv_det;

                                int a0 = 0, a1 = 1;
                                if (sc[1] > sc[a0]) {
                                    a1 = a0;
                                    a0 = 1;
                                }
                                if (sc[2] > sc[a0]) {
                                    a1 = a0;
                                    a0 = 2;
                                } else if (sc[2] > sc[a1]) {
                                    a1 = 2;
                                }
                                int wing_sky = 0;
                                int wing_fg = 0;
                                const int axes[2] = {a0, a1};
                                for (int k = 0; k < 2 && wing_fg == 0; ++k) {
                                    const int a = axes[k];
                                    if (k == 1 && sc[a] < 0.25f)
                                        continue;
                                    const float step = 1.25f * sc[a];
                                    for (int sgn = -1; sgn <= 1 && wing_fg == 0; sgn += 2) {
                                        const float f = static_cast<float>(sgn) * step;
                                        float2 wing_px{};
                                        float wing_depth = 0.0f;
                                        const int wv = evaluate_sfm_sky_sample<Degree, Rolling>(
                                            mx + f * ax[a].x, my + f * ax[a].y, mz + f * ax[a].z,
                                            s_w2c, s_cam_pos, shared_coeffs, camera, residual, has_res,
                                            raw_render_chw, corr_render_chw, photo_chw, seal_depth, fg_bwd_mask,
                                            valid_mask, rendered_alpha, rendered_depth, up_axis, corrected_sky,
                                            /*strict_fg_only=*/true, &wing_px, &wing_depth);
                                        if (wv == 2) {
                                            ++wing_fg;
                                        } else if (wv == 1 && wing_depth >= 0.75f * center_depth) {
                                            const float dpx = (floorf(wing_px.x) + 0.5f) - center_px.x;
                                            const float dpy = (floorf(wing_px.y) + 0.5f) - center_px.y;
                                            const float m2 = ic_xx * dpx * dpx + 2.0f * ic_xy * dpx * dpy +
                                                             ic_yy * dpy * dpy;
                                            if (isfinite(m2) && m2 <= 3.0f &&
                                                op_mip * expf(-0.5f * m2) >= 0.08f) {
                                                ++wing_sky;
                                            }
                                        }
                                    }
                                }
                                if (wing_fg > 0)
                                    vote = 2;
                                else if (wing_sky > 0)
                                    vote = 1;
                                else
                                    vote = 0;
                            } else {
                                vote = 0;
                            }
                        }
                    }
                }
            }

            if (vote == 1) {
                vis_cnt[i] += 1u;
                sky_cnt[i] += 1u;
            } else if (vote == 2) {
                vis_cnt[i] += 1u;
                fg_cnt[i] += 1u;
            }
        }

        __global__ void __launch_bounds__(kThreads) suppress_sfm_sky_redundant_kernel(
            float* __restrict__ raw_opacities,
            const uint32_t* __restrict__ vis_cnt,
            const uint32_t* __restrict__ sky_cnt,
            const uint32_t* __restrict__ fg_cnt,
            const size_t num_splats,
            const int min_vis,
            const int min_sky_hits,
            const int min_sky_to_fg_ratio,
            uint32_t* __restrict__ out_killed_count,
            const bool* __restrict__ frozen_mask,
            const size_t frozen_n) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats)
                return;
            if (frozen_mask != nullptr && i < frozen_n && frozen_mask[i])
                return;
            if (raw_opacities[i] <= -4.6f)
                return;
            const int v = static_cast<int>(vis_cnt[i]);
            const int s = static_cast<int>(sky_cnt[i]);
            const int f = static_cast<int>(fg_cnt[i]);
            if (v < min_vis || s < min_sky_hits || s < min_sky_to_fg_ratio * f)
                return;
            raw_opacities[i] = -10.0f;
            if (out_killed_count != nullptr)
                atomicAdd(out_killed_count, 1u);
        }

        using SuppressSkyKernel = void (*)(const float*, const float*, float*, const uint32_t*, const uint32_t*,
                                           const uint32_t*, size_t, const float*, SkyResidualGrid, float3,
                                           int, float, float, uint32_t*);
        constexpr SuppressSkyKernel kSuppressSkyKernels[] = {
            suppress_sky_floaters_kernel<0>, suppress_sky_floaters_kernel<1>,
            suppress_sky_floaters_kernel<2>, suppress_sky_floaters_kernel<3>};
        static_assert(sizeof(kSuppressSkyKernels) / sizeof(kSuppressSkyKernels[0]) == sky::kMaxDegree + 1);

        using SfmEvidenceKernel = void (*)(const float*, const float*, size_t, BackgroundShCamera, const float*,
                                           SkyResidualGrid, const float*, FloatImageView, PhotoCHW, const float*,
                                           const uint8_t*, const float*, const float*, const float*, const float*, float3,
                                           uint32_t*, uint32_t*, uint32_t*, FloatImageView, const float*, const float*);
        template <bool Rolling>
        constexpr SfmEvidenceKernel kSfmEvidenceKernels[] = {
            accumulate_sfm_sky_evidence_kernel<0, Rolling>, accumulate_sfm_sky_evidence_kernel<1, Rolling>,
            accumulate_sfm_sky_evidence_kernel<2, Rolling>, accumulate_sfm_sky_evidence_kernel<3, Rolling>};
        static_assert(sizeof(kSfmEvidenceKernels<false>) / sizeof(kSfmEvidenceKernels<false>[0]) == sky::kMaxDegree + 1);

    } // namespace

    void launch_background_sh_forward(
        const float* coeffs,
        const int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* kept_background,
        float* out,
        cudaStream_t stream,
        const SkyResidualGrid* residual) {
        check_inputs(coeffs, degree, camera);
        LFS_ASSERT_MSG(out != nullptr, "sky output must not be null");
        LFS_ASSERT_MSG((mask.mask_f32 == nullptr && mask.mask_u8 == nullptr) || mask.has_kept_solid || kept_background != nullptr,
                       "a masked sky needs the background of its kept pixels");
        stream = resolve_stream(stream);
        const SkyResidualGrid res = residual ? *residual : SkyResidualGrid{};
        const int blocks = blocks_for(camera, kMaxForwardBlocks);
        const auto kernel = select_shutter(camera, kForwardKernels<false>[degree], kForwardKernels<true>[degree]);
        kernel<<<blocks, kThreads, 0, stream>>>(coeffs, camera, mask, kept_background, res, out);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.forward");
    }

    void launch_background_sh_backward(
        const float* coeffs,
        const int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* grad_image,
        const float* alpha,
        float* grad_coeffs,
        const bool allow_negative_recovery,
        cudaStream_t stream,
        const SkyResidualGrid* residual,
        float* grad_residual,
        float* residual_hits,
        const PhotoCHW direct_target,
        const float* direct_exposure_ev,
        const float* direct_valid_mask) {
        check_inputs(coeffs, degree, camera);
        LFS_ASSERT_MSG(grad_image != nullptr && alpha != nullptr, "sky backward needs the image gradient and alpha");
        LFS_ASSERT_MSG(grad_coeffs != nullptr, "sky coefficient gradient must not be null");
        stream = resolve_stream(stream);
        const SkyResidualGrid res = residual ? *residual : SkyResidualGrid{};
        const int blocks = blocks_for(camera, kMaxBackwardBlocks);
        const auto kernel = select_shutter(camera, kBackwardKernels<false>[degree], kBackwardKernels<true>[degree]);
        kernel<<<blocks, kThreads, 0, stream>>>(
            coeffs, camera, mask, grad_image, alpha, grad_coeffs, allow_negative_recovery, res, grad_residual,
            residual_hits, direct_target, direct_exposure_ev, direct_valid_mask);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.backward");
    }

    void launch_background_sh_adam(
        float* state,
        float* grad,
        const float* c_init,
        const float* y_sphere,
        const int num_coeffs,
        const BackgroundShAdam& adam,
        cudaStream_t stream) {
        LFS_ASSERT_MSG(state != nullptr && grad != nullptr, "sky Adam state and gradient must not be null");
        LFS_ASSERT_MSG(num_coeffs > 0 && num_coeffs <= sky::kMaxCoeffs, "sky coefficient count must be within 1..16");
        stream = resolve_stream(stream);
        background_sh_adam_kernel<<<1, 64, 0, stream>>>(state, grad, c_init, y_sphere, num_coeffs, adam);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.adam");
    }

    void launch_background_sh_res_adam(
        float* state,
        float* grad,
        float* hits,
        const int width,
        const int height,
        const SkyResidualAdam& adam,
        cudaStream_t stream) {
        LFS_ASSERT_MSG(state != nullptr && grad != nullptr && hits != nullptr,
                       "sky residual Adam buffers must not be null");
        if (width <= 0 || height <= 0)
            return;
        stream = resolve_stream(stream);
        const size_t n_tex = static_cast<size_t>(width) * static_cast<size_t>(height);
        const int blocks = static_cast<int>((n_tex + kThreads - 1) / kThreads);
        background_sh_res_tv_grad_kernel<<<blocks, kThreads, 0, stream>>>(state, grad, hits, width, height, adam);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.res_tv_grad");
        background_sh_res_adam_kernel<<<blocks, kThreads, 0, stream>>>(state, grad, hits, width, height, adam);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.res_adam");
    }

    void launch_bake_sky_residual(
        const SkyResidualGrid& residual,
        float* out_baked,
        cudaStream_t stream) {
        if (residual.res_rgb == nullptr || out_baked == nullptr || residual.width <= 0 || residual.height <= 0)
            return;
        stream = resolve_stream(stream);
        const size_t n_tex = static_cast<size_t>(residual.width) * static_cast<size_t>(residual.height);
        const int blocks = static_cast<int>((n_tex + kThreads - 1) / kThreads);
        bake_sky_residual_kernel<<<blocks, kThreads, 0, stream>>>(residual, out_baked);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.bake_residual");
    }

    namespace {
        // Evaluate the SH field at a residual texel center in the fitted sky frame.
        __device__ float3 sky_base(const SkyResidualGrid& grid, const float* coeffs, int degree, int x, int y) {
            const float az = (x + 0.5f) * (2 * kPiF / grid.width) - kPiF;
            const float el = grid.el_min + y * ((kHalfPiF - grid.el_min) / max(1, grid.height - 1));
            const float a = cosf(az) * cosf(el), b = sinf(az) * cosf(el), c = sinf(el);
            float dir[3], rgb[3];
            for (int j = 0; j < 3; ++j)
                dir[j] = a * grid.e1[j] + b * grid.e2[j] + c * grid.u[j];
            lfs::core::eval_skybox_sh_rgb_unclamped(coeffs, degree, dir[0], dir[1], dir[2], rgb);
            return make_float3(rgb[0], rgb[1], rgb[2]);
        }

        __device__ float4 blend(float4 a, float4 b, float t) {
            return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                               a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
        }

        __global__ void sphere_observations(SkyResidualGrid grid, const float* coeffs, int degree,
                                            const float* confidence, float4* observations) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= grid.width * grid.height)
                return;
            const int y = i / grid.width;
            const auto base = sky_base(grid, coeffs, degree, i % grid.width, y);
            const auto* r = grid.res_rgb + 3 * i;
            // Require repeated open observations. The solid angle of a cell
            // shrinks towards the poles, which must not dominate coarser levels.
            const float mass = sinf(kPiF * (y + 0.5f) / grid.height) * smoothstep_f(0.5f, 3.f, confidence[i]);
            observations[i] = make_float4(base.x + r[0], base.y + r[1], base.z + r[2], mass);
        }

        __global__ void restrict_sphere(const float4* src, float4* dst, int w, int h) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= w * h)
                return;
            const int p = 2 * (i % w) + 4 * w * (i / w);
            float4 sum{};
            for (int j = 0; j < 4; ++j) {
                const float4 s = src[p + (j & 1) + (j >> 1) * 2 * w];
                sum.x += s.x * s.w;
                sum.y += s.y * s.w;
                sum.z += s.z * s.w;
                sum.w += s.w;
            }
            const float inv = 1.f / fmaxf(sum.w, 1.e-12f);
            dst[i] = make_float4(sum.x * inv, sum.y * inv, sum.z * inv, sum.w * 0.25f);
        }

        __global__ void solve_sphere_level(const float4* observations, const float4* src, float4* dst,
                                           int w, int h, bool prolong) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= w * h)
                return;
            const int x = i % w, y = i / w;
            const float d = kPiF / h;
            const float cos_el = sinf(d * (y + 0.5f));
            float4 estimate;
            if (prolong) {
                const int pw = w / 2, ph = h / 2;
                const int l = x / 2, r = (l + ((x & 1) ? 1 : pw - 1)) % pw;
                const int a = y / 2, b = max(0, min(ph - 1, a + ((y & 1) ? 1 : -1)));
                estimate = blend(blend(src[a * pw + l], src[a * pw + r], 0.25f),
                                 blend(src[b * pw + l], src[b * pw + r], 0.25f), 0.25f);
                if (ph == 1)
                    estimate = blend(src[0], src[1], src[1].w / fmaxf(src[0].w + src[1].w, 1.e-12f));
            } else {
                // Finite-volume Laplace-Beltrami stencil. Take a longer
                // longitude step near the poles to keep angular lengths similar.
                const int dx = min(w / 2, __float2int_rn(1.f / cos_el));
                const float lon = 1.f / (cos_el * dx * dx);
                const float south = y ? sinf(y * d) : 0.f;
                const float north = y + 1 < h ? sinf((y + 1) * d) : 0.f;
                const float4 ew = blend(src[y * w + (x + w - dx) % w], src[y * w + (x + dx) % w], 0.5f);
                const float4 ns = blend(src[max(y - 1, 0) * w + x], src[min(y + 1, h - 1) * w + x], north / (south + north));
                estimate = blend(ew, ns, (south + north) / (south + north + 2 * lon));
                estimate = blend(src[i], estimate, 0.8f);
            }
            const auto sample = observations[i];
            // Screened diffusion. The data precision scales with the
            // observed solid angle. Stiffness scales inversely with squared
            // angular spacing, keeping smoothing independent of resolution.
            const float precision = fminf(sample.w / cos_el, 1.f);
            const float stiffness = (h / 64.f) * (h / 64.f);
            dst[i] = blend(estimate, sample, precision / (precision + stiffness));
        }

        // All azimuths at an end point of the latitude grid are the same ray.
        __global__ void collapse_poles(float4* field, int w, int h) {
            __shared__ float3 sums[256];
            const int t = threadIdx.x;
            const int row = blockIdx.x * (h - 1) * w;
            float3 s{};
            for (int x = t; x < w; x += blockDim.x) {
                const auto c = field[row + x];
                s.x += c.x;
                s.y += c.y;
                s.z += c.z;
            }
            sums[t] = s;
            __syncthreads();
            for (int step = blockDim.x / 2; step; step /= 2) {
                if (t < step) {
                    sums[t].x += sums[t + step].x;
                    sums[t].y += sums[t + step].y;
                    sums[t].z += sums[t + step].z;
                }
                __syncthreads();
            }
            for (int x = t; x < w; x += blockDim.x)
                field[row + x] = make_float4(sums[0].x / w, sums[0].y / w, sums[0].z / w, 1.f);
        }

        // Fade unsupported lower latitudes before collapsing poles so the nadir stays azimuth invariant.
        __global__ void anchor_completion(SkyResidualGrid grid, const float* reference, int degree,
                                          const float* confidence, const float4* root, float4* field) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= grid.width * grid.height)
                return;
            const int y = i / grid.width;
            const float3 init = sky_base(grid, reference, degree, i % grid.width, y);
            const float4 prior = make_float4(init.x, init.y, init.z, 1.f);
            const float weak = 1.f - smoothstep_f(1.f, 8.f, confidence[i]);
            const bool observed = root[0].w + root[1].w > 0.f;
            float4 rgb = observed ? blend(field[i], prior, 0.25f * weak) : prior;
            const float below = 1.f - 2.f * y / (grid.height - 1);
            const float neutral = fminf(0.55f, fmaxf(0.20f, (init.x + init.y + init.z) / 3.f));
            field[i] = blend(rgb, make_float4(neutral, neutral, neutral, 1.f),
                             weak * smoothstep_f(0.f, 0.85f, below));
        }

        __global__ void sphere_to_residual(SkyResidualGrid grid, const float* coeffs, int degree,
                                           const float* confidence, const float4* field, float* result) {
            (void)confidence;
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= grid.width * grid.height)
                return;
            const int y = i / grid.width;
            const auto base = sky_base(grid, coeffs, degree, i % grid.width, y);
            result[3 * i + 0] = field[i].x - base.x;
            result[3 * i + 1] = field[i].y - base.y;
            result[3 * i + 2] = field[i].z - base.z;
        }

        __global__ void __launch_bounds__(kThreads) compose_sky_residual_kernel(
            const float* __restrict__ raw_state,
            const float* __restrict__ completed,
            const float* __restrict__ confidence,
            const int count,
            float* __restrict__ out_render) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= count)
                return;
            const float trust = smoothstep_f(0.5f, 3.f, confidence[i]);
            const size_t base = static_cast<size_t>(i) * 3u;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float comp = completed[base + c];
                out_render[base + c] = comp + trust * (raw_state[base + c] - comp);
            }
        }

        // Keep zenith and nadir rows azimuth-invariant after blending in live observations.
        __global__ void collapse_residual_poles_kernel(
            float* __restrict__ render_rgb,
            const float* __restrict__ confidence,
            const int w,
            const int h) {
            __shared__ float4 sums[256];
            const int t = static_cast<int>(threadIdx.x);
            const int row = static_cast<int>(blockIdx.x) * (h - 1) * w;
            float4 s{};
            for (int x = t; x < w; x += static_cast<int>(blockDim.x)) {
                const int idx = row + x;
                const float wt = 0.05f + smoothstep_f(0.5f, 3.f, confidence[idx]);
                const size_t p = static_cast<size_t>(idx) * 3u;
                s.x += render_rgb[p + 0] * wt;
                s.y += render_rgb[p + 1] * wt;
                s.z += render_rgb[p + 2] * wt;
                s.w += wt;
            }
            sums[t] = s;
            __syncthreads();
            for (int step = static_cast<int>(blockDim.x) / 2; step > 0; step /= 2) {
                if (t < step) {
                    sums[t].x += sums[t + step].x;
                    sums[t].y += sums[t + step].y;
                    sums[t].z += sums[t + step].z;
                    sums[t].w += sums[t + step].w;
                }
                __syncthreads();
            }
            const float inv = 1.f / fmaxf(sums[0].w, 1.e-12f);
            const float r0 = sums[0].x * inv;
            const float g0 = sums[0].y * inv;
            const float b0 = sums[0].z * inv;
            for (int x = t; x < w; x += static_cast<int>(blockDim.x)) {
                const size_t p = static_cast<size_t>(row + x) * 3u;
                render_rgb[p + 0] = r0;
                render_rgb[p + 1] = g0;
                render_rgb[p + 2] = b0;
            }
        }
    } // namespace

    void launch_compose_sky_residual(const float* raw_state, const float* completed, const float* confidence,
                                     const int width, const int height, float* out_render, cudaStream_t stream) {
        LFS_ASSERT_MSG(raw_state && completed && confidence && out_render,
                       "compose_sky_residual buffers must not be null");
        if (width <= 0 || height <= 0)
            return;
        stream = resolve_stream(stream);
        const int count = width * height;
        compose_sky_residual_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            raw_state, completed, confidence, count, out_render);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.compose_sky_residual");
        const int pole_blocks = height > 1 ? 2 : 1;
        collapse_residual_poles_kernel<<<pole_blocks, 256, 0, stream>>>(out_render, confidence, width, height);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.compose_sky_residual.poles");
    }

    void launch_complete_sphere(const SkyResidualGrid& grid, const float* coefficients, int degree,
                                const float* confidence, float* scratch, float* output, const float* reference, cudaStream_t stream) {
        int w = grid.width, h = grid.height;
        LFS_ASSERT_MSG(w == 2 * h && h >= 2 && (h & (h - 1)) == 0, "invalid spherical grid dimensions");
        const int count = w * h;
        auto* level = reinterpret_cast<float4*>(scratch);
        auto* a = level + 2 * count;
        auto* b = a + count;
        sphere_observations<<<(count + 255) / 256, 256, 0, stream>>>(grid, coefficients, degree, confidence, level);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere.observations");
        while (h > 1) {
            auto* parent = level + w * h;
            w /= 2;
            h /= 2;
            restrict_sphere<<<(w * h + 255) / 256, 256, 0, stream>>>(level, parent, w, h);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere.restrict");
            level = parent;
        }
        // Start the solve at the weighted global mean even when only
        // one side of the longitude seam has been observed.
        const auto* root = level;
        while (h < grid.height) {
            w *= 2;
            h *= 2;
            level -= w * h;
            const int blocks = (w * h + 255) / 256;
            solve_sphere_level<<<blocks, 256, 0, stream>>>(level, h == 2 ? root : a, b, w, h, true);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere.prolong");
            std::swap(a, b);
            for (int j = 0; j < 6; ++j) {
                solve_sphere_level<<<blocks, 256, 0, stream>>>(level, a, b, w, h, false);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere.relax");
                std::swap(a, b);
            }
            if (h == grid.height) {
                anchor_completion<<<blocks, 256, 0, stream>>>(grid, reference, degree, confidence, root, a);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere.anchor");
            }
            collapse_poles<<<2, 256, 0, stream>>>(a, w, h);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere.poles");
        }
        sphere_to_residual<<<(count + 255) / 256, 256, 0, stream>>>(grid, coefficients, degree, confidence, a, output);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere");
    }

    void launch_sfm_ray_labels(const BackgroundShCamera& camera, float3 up, const float* points,
                               int count, bool enclosed, float* scratch, PhotoCHW photo,
                               uint8_t* raw, uint8_t* clear, uint8_t* seal, uint8_t* blocked,
                               float* labels, cudaStream_t stream, bool refine,
                               const float* sh_coeffs, int sh_degree, const SfmSkyPriorGrid* prior,
                               const SfmSupportGeometry* geom, const uint8_t* valid, SkyResidualGrid residual) {
        stream = resolve_stream(stream);
        const int w = camera.width, h = camera.height;
        const int cols = (w + kSupportPatch - 1) / kSupportPatch, rows = (h + kSupportPatch - 1) / kSupportPatch;
        if (enclosed) {
            LFS_CUDA_CHECK(cudaMemsetAsync(raw, 255, w * h, stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(clear, 0, w * h, stream));
        } else {
            LFS_ASSERT_MSG(geom != nullptr && geom->sup_count != nullptr && geom->sup_zmin_bits != nullptr &&
                               geom->edge_hits != nullptr && geom->cell_flags != nullptr &&
                               geom->patch_dome != nullptr && geom->gain_hist != nullptr &&
                               geom->photo_gain != nullptr && geom->flood_links != nullptr &&
                               geom->flood_a != nullptr && geom->flood_b != nullptr &&
                               geom->sup_scale >= 1 && geom->scols > 0 && geom->srows > 0,
                           "launch_sfm_ray_labels requires a valid SfmSupportGeometry workspace");
            auto* patch_info = reinterpret_cast<float4*>(scratch);
            auto* seeds = patch_info + cols * rows;
            auto* nearby = seeds + cols * rows;
            const int scols_ex = geom->scols + 2 * geom->off_x;
            const int srows_ex = geom->srows + 2 * geom->off_y;
            const size_t ex_cells = static_cast<size_t>(scols_ex) * static_cast<size_t>(srows_ex);
            LFS_CUDA_CHECK(cudaMemsetAsync(geom->sup_count, 0, ex_cells * sizeof(uint32_t), stream));
            // Fill sup_zmin_bits with +inf bit pattern (0x7f800000 -> byte-wise memset isn't uniform,
            // so fill with 0x7f which gives ~3.39e38, strictly greater than any valid finite depth!).
            LFS_CUDA_CHECK(cudaMemsetAsync(geom->sup_zmin_bits, 0x7f, ex_cells * sizeof(uint32_t), stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(geom->edge_hits, 0, static_cast<size_t>(2 * geom->scols) * sizeof(uint32_t), stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(geom->gain_hist, 0, 128u * sizeof(uint32_t), stream));
            if (geom->patch_sup != nullptr) {
                const size_t patch_sup_words =
                    (static_cast<size_t>(cols) * static_cast<size_t>(rows) + 31u) / 32u;
                LFS_CUDA_CHECK(cudaMemsetAsync(geom->patch_sup, 0, patch_sup_words * sizeof(uint32_t), stream));
            }
            // The landscape counts borrow the head of scratch: scols <= cols and srows <= rows, and patch_info
            // is first written by candidate_patches_and_gain_kernel, after the finite field read them.
            const int scells = geom->scols * geom->srows;
            float* landscape_hits = scratch;
            LFS_CUDA_CHECK(cudaMemsetAsync(landscape_hits, 0, static_cast<size_t>(scells) * sizeof(float), stream));
            if (count > 0 && points != nullptr) {
                const auto project_support_field_fn = select_shutter<decltype(&project_support_field_kernel<false>)>(camera, project_support_field_kernel<false>, project_support_field_kernel<true>);
                project_support_field_fn<<<(count + 255) / 256, 256, 0, stream>>>(
                    camera, up, points, count, kSupportPatch * geom->sup_scale,
                    geom->scols, geom->srows, geom->off_x, geom->off_y, geom->max_finite_depth,
                    geom->sup_count, geom->sup_zmin_bits, geom->edge_hits, landscape_hits,
                    cols, rows, geom->patch_sup);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.project_field");
            }
            const auto compute_finite_field_fn = select_shutter<decltype(&compute_finite_field_kernel<false>)>(camera, compute_finite_field_kernel<false>, compute_finite_field_kernel<true>);
            compute_finite_field_fn<<<(scells + 255) / 256, 256, 0, stream>>>(
                camera, up, kSupportPatch * geom->sup_scale,
                geom->scols, geom->srows, geom->off_x, geom->off_y, geom->max_finite_depth,
                geom->sup_count, geom->sup_zmin_bits, geom->edge_hits, landscape_hits, geom->cell_flags,
                geom->cell_plane_z);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.finite_field");

            const SfmSkyPriorGrid prior_val = prior ? *prior : SfmSkyPriorGrid{};
            const bool has_sh = (sh_coeffs != nullptr && sh_degree >= 0 && sh_degree <= sky::kMaxDegree);
            const bool has_prior = (prior_val.p_sky != nullptr && prior_val.az_bins > 0 && prior_val.el_bins > 0);
            const auto candidate_patches_and_gain_fn = select_shutter<decltype(&candidate_patches_and_gain_kernel<false>)>(camera, candidate_patches_and_gain_kernel<false>, candidate_patches_and_gain_kernel<true>);
            candidate_patches_and_gain_fn<<<dim3(cols, rows), kSupportPatch * kSupportPatch, 0, stream>>>(
                camera, up, geom->cell_flags, geom->sup_scale, geom->scols, geom->srows,
                photo, valid, patch_info, geom->patch_dome, geom->gain_hist, sh_coeffs, sh_degree, prior_val, residual,
                geom->patch_sup);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.candidates");

            compute_photo_gain_kernel<<<1, 64, 0, stream>>>(geom->gain_hist, geom->photo_gain);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.photo_gain");

            const bool has_mv_thumbs = (geom->cell_plane_z != nullptr && geom->mv_thumbs.cams != nullptr &&
                                        geom->mv_thumbs.rgb != nullptr && geom->mv_thumbs.count >= 3);
            if (has_mv_thumbs) {
                LFS_ASSERT_MSG(geom->mv_thumbs.count <= kMaxSfmThumbCount,
                               "SfM multiview thumbnail bank exceeds kMaxSfmThumbCount");
                const auto verify_finite_apertures_fn = select_shutter<decltype(&verify_finite_apertures_kernel<false>)>(camera, verify_finite_apertures_kernel<false>, verify_finite_apertures_kernel<true>);
                verify_finite_apertures_fn<<<(scells + 255) / 256, 256, 0, stream>>>(
                    camera, kSupportPatch * geom->sup_scale, geom->sup_scale, cols, rows,
                    geom->scols, geom->srows,
                    patch_info, geom->cell_plane_z, geom->mv_thumbs, geom->cell_flags);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.verify_apertures");
            }

            const bool has_valid_mask = (valid != nullptr || camera.calibrated);
            mark_anchors_and_links_kernel<<<(cols * rows + 255) / 256, 256, 0, stream>>>(
                patch_info, geom->patch_dome, has_valid_mask, geom->cell_flags, geom->photo_gain,
                cols, rows, geom->sup_scale, geom->scols, geom->srows, has_sh, has_prior,
                geom->flood_links, geom->flood_a, geom->flood_b);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.anchors");

            const int max_flood_iters = std::max(2, std::min(cols + rows, 512) & ~1);
            flood_open_sky_kernel<<<1, 1024, 0, stream>>>(
                geom->flood_links, patch_info, geom->flood_a, geom->flood_b, seeds,
                cols, rows, max_flood_iters);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.flood");

            extend_seeds<<<(cols * rows + 255) / 256, 256, 0, stream>>>(
                seeds, nearby, cols, rows, std::max(4, std::min(cols, rows) / 3));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.extend");

            const auto label_rays_fn = select_shutter(camera, label_rays<false>, label_rays<true>);
            label_rays_fn<<<(w * h + 255) / 256, 256, 0, stream>>>(
                camera, up, photo, seeds, nearby, cols, rows, raw, clear, refine,
                geom->cell_flags, geom->sup_scale, geom->scols, geom->srows, valid,
                geom->patch_sup, geom->patch_dome, geom->photo_gain);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.label");
        }
        finalize_sfm_sky_masks_kernel<<<blocks_for(camera, kMaxForwardBlocks), kThreads, 0, stream>>>(
            raw, clear, valid, seal, blocked, labels, w, h);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels");
    }

    void launch_sfm_ray_gradients(const float* labels, const float* alpha, float* rgb_grad,
                                  float* alpha_grad, float* error, int pixels, float repeat, cudaStream_t stream,
                                  const float* support, float carve_weight) {
        route_ray_gradients<<<(pixels + 255) / 256, 256, 0, stream>>>(
            labels, alpha, rgb_grad, alpha_grad, error, pixels, repeat, support, carve_weight);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_gradients");
    }

    void launch_accumulate_sky_floater_votes(
        const float* means,
        const float* raw_opacities,
        const uint8_t* zone_flags,
        const int zone_flags_n,
        const bool* core_mask,
        const int core_mask_n,
        const size_t num_splats,
        const BackgroundShCamera& camera,
        const float* seal_depth,
        const uint8_t* fg_bwd,
        const float* rendered_alpha,
        const float* rendered_depth,
        const float* cam_center,
        const float cap_center[3],
        const float min_cap_radius,
        const float up_axis[3],
        uint32_t* vis_cnt,
        uint32_t* sky_cnt,
        uint32_t* fg_cnt,
        cudaStream_t stream) {
        if (num_splats == 0 || (camera.model != sky::kModelPinhole && !camera.calibrated) ||
            means == nullptr || raw_opacities == nullptr ||
            seal_depth == nullptr || fg_bwd == nullptr || cam_center == nullptr || vis_cnt == nullptr ||
            sky_cnt == nullptr || fg_cnt == nullptr)
            return;
        stream = resolve_stream(stream);
        const int blocks = static_cast<int>((num_splats + kThreads - 1) / kThreads);
        const auto accumulate_sky_floater_votes_fn = select_shutter<decltype(&accumulate_sky_floater_votes_kernel<false>)>(camera, accumulate_sky_floater_votes_kernel<false>, accumulate_sky_floater_votes_kernel<true>);
        accumulate_sky_floater_votes_fn<<<blocks, kThreads, 0, stream>>>(
            means, raw_opacities, zone_flags, zone_flags_n, core_mask, core_mask_n, num_splats, camera, seal_depth,
            fg_bwd, rendered_alpha, rendered_depth, cam_center,
            make_float3(cap_center[0], cap_center[1], cap_center[2]), min_cap_radius * min_cap_radius,
            make_float3(up_axis[0], up_axis[1], up_axis[2]), vis_cnt, sky_cnt, fg_cnt);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.sky_floater_votes");
    }

    void launch_suppress_sky_floaters(
        const float* means,
        const float* sh0,
        float* raw_opacities,
        const uint32_t* vis_cnt,
        const uint32_t* sky_cnt,
        const uint32_t* fg_cnt,
        const size_t num_splats,
        const float* coeffs,
        const int degree,
        const SkyResidualGrid* residual,
        const float cap_center[3],
        const int min_vis,
        const float min_sky_ratio,
        const float far_uncond_radius,
        uint32_t* out_killed_count,
        cudaStream_t stream) {
        if (num_splats == 0 || means == nullptr || sh0 == nullptr || raw_opacities == nullptr ||
            vis_cnt == nullptr || sky_cnt == nullptr || fg_cnt == nullptr || coeffs == nullptr)
            return;
        LFS_ASSERT_MSG(degree >= 0 && degree <= sky::kMaxDegree, "sky degree must be within 0..3");
        stream = resolve_stream(stream);
        const SkyResidualGrid res = residual ? *residual : SkyResidualGrid{};
        const int blocks = static_cast<int>((num_splats + kThreads - 1) / kThreads);
        const float far_r2 = (far_uncond_radius > 0.0f) ? (far_uncond_radius * far_uncond_radius) : 0.0f;
        kSuppressSkyKernels[degree]<<<blocks, kThreads, 0, stream>>>(
            means, sh0, raw_opacities, vis_cnt, sky_cnt, fg_cnt, num_splats, coeffs, res,
            make_float3(cap_center[0], cap_center[1], cap_center[2]), min_vis, min_sky_ratio, far_r2,
            out_killed_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.suppress_sky_floaters");
    }

    void launch_accumulate_sfm_sky_evidence(
        const float* means,
        const float* raw_opacities,
        const size_t num_splats,
        const BackgroundShCamera& camera,
        const float* coeffs,
        const int degree,
        const SkyResidualGrid* residual,
        const float* raw_render_chw,
        FloatImageView corr_render_chw,
        PhotoCHW photo_chw,
        const float* seal_depth,
        const uint8_t* fg_bwd_mask,
        const float* valid_mask,
        const float* rendered_alpha,
        const float* rendered_depth,
        const float* cam_center,
        const float up_axis[3],
        uint32_t* vis_cnt,
        uint32_t* sky_cnt,
        uint32_t* fg_cnt,
        cudaStream_t stream, FloatImageView corrected_sky,
        const float* log_scales,
        const float* rotations) {
        if (num_splats == 0 || (camera.model != sky::kModelPinhole && !camera.calibrated) ||
            means == nullptr || raw_opacities == nullptr ||
            coeffs == nullptr || raw_render_chw == nullptr || !corr_render_chw || !photo_chw ||
            cam_center == nullptr || rendered_alpha == nullptr || rendered_depth == nullptr ||
            vis_cnt == nullptr || sky_cnt == nullptr || fg_cnt == nullptr)
            return;
        LFS_ASSERT_MSG(degree >= 0 && degree <= sky::kMaxDegree, "sky degree must be within 0..3");
        stream = resolve_stream(stream);
        const SkyResidualGrid res = residual ? *residual : SkyResidualGrid{};
        const int blocks = static_cast<int>((num_splats + kThreads - 1) / kThreads);
        const auto kernel = select_shutter(camera, kSfmEvidenceKernels<false>[degree], kSfmEvidenceKernels<true>[degree]);
        kernel<<<blocks, kThreads, 0, stream>>>(
            means, raw_opacities, num_splats, camera, coeffs, res, raw_render_chw, corr_render_chw, photo_chw,
            seal_depth, fg_bwd_mask, valid_mask, rendered_alpha, rendered_depth, cam_center,
            make_float3(up_axis[0], up_axis[1], up_axis[2]), vis_cnt, sky_cnt, fg_cnt, corrected_sky,
            log_scales, rotations);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.sfm_sky_evidence");
    }

    void launch_suppress_sfm_sky_redundant(
        float* raw_opacities,
        const uint32_t* vis_cnt,
        const uint32_t* sky_cnt,
        const uint32_t* fg_cnt,
        const size_t num_splats,
        const int min_vis,
        const int min_sky_hits,
        const int min_sky_to_fg_ratio,
        uint32_t* out_killed_count,
        cudaStream_t stream,
        const bool* frozen_mask,
        const size_t frozen_n) {
        if (num_splats == 0 || raw_opacities == nullptr || vis_cnt == nullptr || sky_cnt == nullptr ||
            fg_cnt == nullptr)
            return;
        stream = resolve_stream(stream);
        const int blocks = static_cast<int>((num_splats + kThreads - 1) / kThreads);
        suppress_sfm_sky_redundant_kernel<<<blocks, kThreads, 0, stream>>>(
            raw_opacities, vis_cnt, sky_cnt, fg_cnt, num_splats, min_vis, min_sky_hits, min_sky_to_fg_ratio,
            out_killed_count, frozen_mask, frozen_n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.suppress_sfm_sky_redundant");
    }

} // namespace lfs::training::kernels
