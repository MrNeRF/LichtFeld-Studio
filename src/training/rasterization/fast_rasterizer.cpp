/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "fast_rasterizer.hpp"
#include "core/camera_distortion_layout.hpp"
#include "core/crash_handler.hpp"
#include "core/distortion_model.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/native_lens.hpp"
#include "core/path_utils.hpp"
#include "core/sh_value_quant.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "lfs/training/signed_evidence.cuh"
#include "training/kernels/background_sh.hpp"
#include "training/kernels/coarse_downsample.cuh"
#include "training/kernels/multiview.hpp"
#include "training/rasterization/fastgs/rasterization/include/forward.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace lfs::training {

    fast_lfs::rasterization::FusedAdamSettings make_fastgs_fused_adam_settings(
        const FastGSFusedAdamState& optimizer_fused,
        const FastGSFusedExtraGradients& fused_extra_gradients) {
        fast_lfs::rasterization::FusedAdamSettings fused_adam;
        auto convert_param = [](const FastGSFusedAdamParam& src) {
            fast_lfs::rasterization::FusedAdamParam dst;
            dst.param = src.param;
            dst.joint_packed = src.joint_packed;
            dst.joint_bounds = src.joint_bounds;
            dst.joint_bits = src.joint_bits;
            dst.sh_value_bounds = src.sh_value_bounds;
            dst.sh_value_bits = src.sh_value_bits;
            dst.sh_value_n_cells = src.sh_value_n_cells;
            dst.n_primitives = src.n_primitives;
            dst.frozen_mask = src.frozen_mask;
            dst.frozen_mask_size = src.frozen_mask_size;
            dst.frozen_lr_scale = src.frozen_lr_scale;
            dst.crop_damping_mask = src.crop_damping_mask;
            dst.crop_damping_mask_size = src.crop_damping_mask_size;
            dst.cropbox_lr_scale = src.cropbox_lr_scale;
            dst.n_elements = src.n_elements;
            dst.n_attributes = src.n_attributes;
            dst.step_size = src.step_size;
            dst.bias_correction2_sqrt_rcp = src.bias_correction2_sqrt_rcp;
            dst.enabled = src.enabled;
            dst.screen_share_max = src.screen_share_max;
            dst.screen_share_n = src.screen_share_n;
            dst.screen_share_limit = src.screen_share_limit;
            dst.screen_share_penalty = src.screen_share_penalty;
            return dst;
        };
        fused_adam.enabled = optimizer_fused.enabled;
        fused_adam.step_seed = optimizer_fused.step_seed;
        fused_adam.lazy_last_step = optimizer_fused.lazy_last_step;
        fused_adam.lazy_last_step_n = optimizer_fused.lazy_last_step_n;
        fused_adam.geom_last_step = optimizer_fused.geom_last_step;
        fused_adam.geom_last_step_n = optimizer_fused.geom_last_step_n;
        fused_adam.rendered_count = fused_extra_gradients.rendered_count;
        fused_adam.window_contrib_views = fused_extra_gradients.window_contrib_views;
        fused_adam.window_expected_alpha = fused_extra_gradients.window_expected_alpha;
        fused_adam.polish_window_vis = fused_extra_gradients.polish_window_vis;
        fused_adam.blend_peak = fused_extra_gradients.blend_peak;
        fused_adam.mrnf_fold = fused_extra_gradients.mrnf_fold;
        fused_adam.mrnf_noise = fused_extra_gradients.mrnf_noise;
        fused_adam.elongation = fused_extra_gradients.elongation;
        fused_adam.reg_rendered_only = fused_extra_gradients.reg_rendered_only;
        fused_adam.value_only_geometry_grad = fused_extra_gradients.value_only_geometry_grad;
        fused_adam.beta1 = optimizer_fused.beta1;
        fused_adam.beta2 = optimizer_fused.beta2;
        fused_adam.eps = optimizer_fused.eps;
        fused_adam.scale_reg_weight = fused_extra_gradients.scale_reg_weight;
        fused_adam.scale_reg_log = fused_extra_gradients.scale_reg_log;
        fused_adam.scale_reg_normalizer = fused_extra_gradients.scale_reg_normalizer;
        fused_adam.erank_reg_weight = fused_extra_gradients.erank_reg_weight;
        fused_adam.dc_reg_weight = fused_extra_gradients.dc_reg_weight;
        fused_adam.sh_rest_reg_weight = fused_extra_gradients.sh_rest_reg_weight;
        fused_adam.sh_rest_band_weighted = fused_extra_gradients.sh_rest_band_weighted;
        fused_adam.vis_opacity_entropy_reg_weight = fused_extra_gradients.vis_opacity_entropy_reg_weight;
        fused_adam.sky_nullspace_reg_weight = fused_extra_gradients.sky_nullspace_reg_weight;
        if (fused_extra_gradients.sky_nullspace_exclude_mask != nullptr &&
            fused_extra_gradients.sky_nullspace_exclude_mask_n > 0) {
            fused_adam.sky_nullspace_exclude_mask = fused_extra_gradients.sky_nullspace_exclude_mask;
            fused_adam.sky_nullspace_exclude_mask_n = fused_extra_gradients.sky_nullspace_exclude_mask_n;
        }
        if (fused_extra_gradients.sky_fg_render_mask != nullptr &&
            fused_extra_gradients.sky_mask_w > 0 && fused_extra_gradients.sky_mask_h > 0) {
            fused_adam.sky_fg_render_mask = fused_extra_gradients.sky_fg_render_mask;
            fused_adam.sky_fg_bwd_mask = fused_extra_gradients.sky_fg_bwd_mask;
            fused_adam.sky_mask_w = fused_extra_gradients.sky_mask_w;
            fused_adam.sky_mask_h = fused_extra_gradients.sky_mask_h;
        }
        if (fused_extra_gradients.splat_zone_flags != nullptr &&
            fused_extra_gradients.splat_zone_flags_n > 0 && optimizer_fused.means.n_primitives > 0) {
            fused_adam.splat_zone_flags = fused_extra_gradients.splat_zone_flags;
            fused_adam.splat_zone_flags_n = std::min(
                fused_extra_gradients.splat_zone_flags_n, optimizer_fused.means.n_primitives);
        }
        fused_adam.sky_sh_coeffs = fused_extra_gradients.sky_sh_coeffs;
        fused_adam.sky_sh_degree = fused_extra_gradients.sky_sh_degree;
        fused_adam.sky_up_x = fused_extra_gradients.sky_up_x;
        fused_adam.sky_up_y = fused_extra_gradients.sky_up_y;
        fused_adam.sky_up_z = fused_extra_gradients.sky_up_z;
        fused_adam.sky_cap_center_x = fused_extra_gradients.sky_cap_center_x;
        fused_adam.sky_cap_center_y = fused_extra_gradients.sky_cap_center_y;
        fused_adam.sky_cap_center_z = fused_extra_gradients.sky_cap_center_z;
        fused_adam.sky_cap_radius = fused_extra_gradients.sky_cap_radius;
        if (fused_extra_gradients.sky_render_alpha != nullptr &&
            fused_extra_gradients.sky_render_alpha_w > 0 &&
            fused_extra_gradients.sky_render_alpha_h > 0) {
            fused_adam.sky_render_alpha = fused_extra_gradients.sky_render_alpha;
            fused_adam.sky_render_alpha_w = fused_extra_gradients.sky_render_alpha_w;
            fused_adam.sky_render_alpha_h = fused_extra_gradients.sky_render_alpha_h;
        }
        fused_adam.flatten_reg_weight = fused_extra_gradients.flatten_reg_weight;
        fused_adam.opacity_reg_weight = fused_extra_gradients.opacity_reg_weight;
        fused_adam.scale_reg_loss_out = fused_extra_gradients.scale_reg_loss_out;
        fused_adam.opacity_reg_loss_out = fused_extra_gradients.opacity_reg_loss_out;
        fused_adam.erank_reg_loss_out = fused_extra_gradients.erank_reg_loss_out;
        fused_adam.sh_rest_reg_loss_out = fused_extra_gradients.sh_rest_reg_loss_out;
        fused_adam.dc_reg_loss_out = fused_extra_gradients.dc_reg_loss_out;
        fused_adam.means = convert_param(optimizer_fused.means);
        fused_adam.scaling = convert_param(optimizer_fused.scaling);
        fused_adam.rotation = convert_param(optimizer_fused.rotation);
        fused_adam.opacity = convert_param(optimizer_fused.opacity);
        fused_adam.sh0 = convert_param(optimizer_fused.sh0);
        fused_adam.shN = convert_param(optimizer_fused.shN);
        fused_adam.per_splat_mean_step = optimizer_fused.per_splat_mean_step;
        fused_adam.mean_step_median_extent = optimizer_fused.mean_step_median_extent;
        // The kernel compares an unsigned row index with this count. Reject
        // nonpositive counts and limit the mask to live mean rows.
        if (optimizer_fused.mean_step_far_mask != nullptr &&
            optimizer_fused.mean_step_far_mask_n > 0 && optimizer_fused.means.n_primitives > 0) {
            fused_adam.mean_step_far_mask = optimizer_fused.mean_step_far_mask;
            fused_adam.mean_step_far_mask_n = std::min(
                optimizer_fused.mean_step_far_mask_n, optimizer_fused.means.n_primitives);
        }
        if (optimizer_fused.ray_depth_state != nullptr && optimizer_fused.means.n_primitives > 0) {
            fused_adam.ray_depth_state = optimizer_fused.ray_depth_state;
            fused_adam.ray_depth_n = std::min(optimizer_fused.ray_depth_n, optimizer_fused.means.n_primitives);
            fused_adam.ray_depth_lr = optimizer_fused.ray_depth_lr;
            fused_adam.ray_depth_mean_lr = optimizer_fused.ray_depth_mean_lr;
            fused_adam.ray_depth_symmetric = optimizer_fused.ray_depth_symmetric;
            fused_adam.camera_clearance = optimizer_fused.camera_clearance;
        }
        fused_adam.support_envelope = optimizer_fused.support_envelope;
        if (optimizer_fused.signed_evidence != nullptr && optimizer_fused.signed_evidence_n > 0 &&
            optimizer_fused.means.n_primitives > 0) {
            fused_adam.signed_evidence = optimizer_fused.signed_evidence;
            fused_adam.signed_evidence_n =
                std::min(optimizer_fused.signed_evidence_n, optimizer_fused.means.n_primitives);
        }
        return fused_adam;
    }

    namespace {
        struct FastRasterizerThreadLocalCaches {
            core::Tensor image;
            core::Tensor alpha;
            core::Tensor depth;
            core::Tensor normal;
            int width = -1;
            int height = -1;
        };

        thread_local FastRasterizerThreadLocalCaches fast_rasterizer_thread_caches;

        [[nodiscard]] int checked_dim_to_int(size_t value, const char* name) {
            if (value > static_cast<size_t>(std::numeric_limits<int>::max())) {
                throw std::overflow_error(std::string(name) + " exceeds int range");
            }
            return static_cast<int>(value);
        }

        [[nodiscard]] bool has_background_image(const core::Tensor& bg_image) {
            return bg_image.is_valid() && !bg_image.is_empty();
        }

        // The blend backward derives the background alpha gradient per pixel
        // from grad_image and the background; no [H, W] map is materialized.
        [[nodiscard]] fast_lfs::rasterization::BackgroundAlphaGradient background_alpha_gradient(
            const FastRasterizeContext& ctx, const core::Tensor& grad_image) {
            fast_lfs::rasterization::BackgroundAlphaGradient background_grad;
            if (has_background_image(ctx.bg_image)) {
                core::pin_operands({&grad_image, &ctx.bg_image});
                background_grad.bg_image = ctx.bg_image.ptr<float>();
            } else if (ctx.bg_color.is_valid() && ctx.bg_color.numel() >= 3) {
                core::pin_operands({&grad_image, &ctx.bg_color});
                background_grad.bg_color = ctx.bg_color.ptr<float>();
            }
            return background_grad;
        }

        struct BackwardShNBind {
            const float* values = nullptr;
            const float* bounds = nullptr;
            unsigned n_cells = 0u;
            unsigned bits = 0u;
        };

        // the backward binds shN-rest exactly like the forward
        // generation-checked resolve plus EXPLICIT representation params
        // (bounds / n_cells / bits). The fused Adam settings' sh_value_* copy is
        // enablement-gated (null through SH warmup) and gates only the update
        // path; the first ACTIVE_SH_BASES>1 backward lands on the degree-up
        // iteration, which at default cadence (interval 1000 == warmup) decoded
        // q16 u16 codes as fp32 float4-swizzle → ~3x region overread → Warp MMU
        // fault on the exportable block's committed-page edge (GUI); silent
        // garbage gradients on plain arenas (headless).
        [[nodiscard]] BackwardShNBind backward_shN_bind(core::SplatData& gaussian_model, const FastRasterizeContext& ctx) {
            BackwardShNBind bind;
            if (gaussian_model.shN_value_quantized()) {
                const auto q16 = lfs::core::resolve_q16_bind_ptrs(gaussian_model);
                bind.values = q16.codes;
                bind.bounds = q16.bounds;
                bind.n_cells = q16.n_cells_per_prim;
                bind.bits = 16u;
            } else if (gaussian_model.shN_ieee_f16()) {
                bind.values = static_cast<const float*>(
                    lfs::core::resolve_exportable_device_ptr(gaussian_model.shN()));
                bind.bits = 16u;
            } else if (ctx.shN.is_valid()) {
                bind.values = ctx.shN.ptr<float>();
            }
            return bind;
        }

        using fast_lfs::rasterization::NativeLens;
        using fast_lfs::rasterization::ProjectionKind;

        lfs::Error lens_error(const core::Camera& camera, const std::string_view reason) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = std::format("FastGS cannot project camera '{}' through its lens: {}",
                                            camera.image_name(), reason),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        float fastgs_dilation_ablation() {
            static const float scale = [] {
                const char* value = std::getenv("LFS_FASTGS_DILATION_SCALE");
                if (value == nullptr || *value == '\0')
                    return 1.0f;
                char* end = nullptr;
                const float parsed = std::strtof(value, &end);
                if (end == value || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0f) {
                    LOG_WARN("Ignoring LFS_FASTGS_DILATION_SCALE={}: expected a finite value >= 0", value);
                    return 1.0f;
                }
                LOG_INFO("FastGS screen-space dilation scaled by {} (LFS_FASTGS_DILATION_SCALE)", parsed);
                return parsed;
            }();
            return scale;
        }
    } // namespace

    bool renders_through_calibrated_lens(const core::Camera& camera) {
        if (camera.is_undistort_prepared())
            return false;
        const auto model = camera.camera_model_type();
        if (model == core::CameraModelType::FISHEYE || model == core::CameraModelType::THIN_PRISM_FISHEYE)
            return true;
        const auto lens = core::resolve_native_lens(camera);
        return lens && lens->kind == ProjectionKind::DistortedPerspective;
    }

    std::expected<NativeLens, lfs::Error> resolve_fastgs_lens(const core::Camera& camera) {
        auto lens = core::resolve_native_lens(camera);
        if (!lens)
            return std::unexpected(lens_error(camera, lens.error()));
        return *lens;
    }

    namespace {
        // Process-wide results that depend only on a camera calibration. Keys hold bit patterns, so
        // that a hit has exactly the inputs of the computation it replaces.
        template <size_t KeyWords, class Value, size_t MaxEntries = 4096>
        class CalibrationCache {
        public:
            using Key = std::array<std::uint32_t, KeyWords>;

            [[nodiscard]] std::optional<Value> find(const Key& key) {
                const std::lock_guard lock(mutex_);
                const auto it = values_.find(key);
                return it != values_.end() ? std::optional<Value>(it->second) : std::nullopt;
            }

            void store(const Key& key, const Value value) {
                const std::lock_guard lock(mutex_);
                if (values_.size() >= MaxEntries && !values_.contains(key))
                    values_.clear();
                values_.insert_or_assign(key, value);
            }

            void clear() noexcept {
                decltype(values_) dropped; // Destroyed only after unlocking.
                const std::lock_guard lock(mutex_);
                dropped.swap(values_);
            }

        private:
            struct KeyHash {
                size_t operator()(const Key& key) const noexcept {
                    std::uint64_t hash = 0;
                    for (const std::uint32_t word : key) {
                        hash = (hash ^ word) * 0x9e3779b97f4a7c15ull;
                        hash ^= hash >> 32;
                    }
                    return static_cast<size_t>(hash);
                }
            };

            std::mutex mutex_;
            std::unordered_map<Key, Value, KeyHash> values_;
        };

        // Bound DistortedPerspective lenses to the camera's unprojected sensor perimeter plus a tight
        // margin so off-screen splats cannot enter the extrapolated OpenCV polynomial blowup zone (where
        // +k2*r^4 / +k3*r^6 inflates the EWA Jacobian 5-10x and stretches off-screen splats across the
        // image) or leak across the shorter axis of non-square sensors (e.g. 16:9). Always uses full
        // camera dimensions so tiled and scaled renders stay invariant.
        NativeLens solve_distorted_perspective_render_domain(const core::Camera& camera, NativeLens lens) {
            const auto [fx_f, fy_f, cx_f, cy_f] = camera.get_intrinsics();
            const double fx = fx_f, fy = fy_f, cx = cx_f, cy = cy_f;
            const double w = static_cast<double>(camera.image_width());
            const double h = static_cast<double>(camera.image_height());
            const double limit = static_cast<double>(lens.domain_limit);
            const double limit2 = limit * limit;
            double k[8]{};
            for (int i = 0; i < 8; ++i)
                k[i] = static_cast<double>(lens.distortion[i]);

            auto jacobian_spectral_norm = [](const double xx, const double xy, const double yy) {
                return 0.5 * (std::abs(xx + yy) + std::hypot(xx - yy, 2.0 * xy));
            };

            constexpr int kEdgeSteps = 16;
            double max_r = 0.0;
            double max_rd = 0.0;
            double max_jd = 0.0;
            auto sample = [&](const double px, const double py) -> bool {
                const double a = (px - cx) / fx;
                const double b = (py - cy) / fy;
                max_rd = std::max(max_rd, std::hypot(a, b));
                const double scale = std::min(1.0, 0.9 * limit / std::max(std::hypot(a, b), 1e-8));
                double u = a * scale, v = b * scale;
                double f = 0.0, g = 0.0, xx = 0.0, xy = 0.0, yy = 0.0;
                for (int i = 0; i < 12 && !core::detail::opencv_lens(k, u, v, f, g, xx, xy, yy); ++i) {
                    u *= 0.5;
                    v *= 0.5;
                }
                for (int it = 0; it < 32; ++it) {
                    if (!core::detail::opencv_lens(k, u, v, f, g, xx, xy, yy))
                        return false;
                    const double df = f - a, dg = g - b;
                    const double err = df * df + dg * dg;
                    if (err < 1e-18) {
                        const double r2 = u * u + v * v;
                        if (!(r2 < limit2))
                            return false;
                        max_r = std::max(max_r, std::sqrt(r2));
                        max_jd = std::max(max_jd, jacobian_spectral_norm(xx, xy, yy));
                        return true;
                    }
                    const double det = xx * yy - xy * xy;
                    const double du = (yy * df - xy * dg) / det;
                    const double dv = (xx * dg - xy * df) / det;
                    double step = std::min(1.0, 0.5 / std::max(std::hypot(du, dv), 1e-12));
                    bool accepted = false;
                    for (int ls = 0; ls < 16; ++ls, step *= 0.5) {
                        const double m = u - step * du, n = v - step * dv;
                        double fm = 0.0, gm = 0.0, mxx = 0.0, mxy = 0.0, myy = 0.0;
                        if (m * m + n * n >= limit2 || !core::detail::opencv_lens(k, m, n, fm, gm, mxx, mxy, myy))
                            continue;
                        if ((fm - a) * (fm - a) + (gm - b) * (gm - b) < err) {
                            u = m;
                            v = n;
                            accepted = true;
                            break;
                        }
                    }
                    if (!accepted)
                        return false;
                }
                return false;
            };
            for (int i = 0; i <= kEdgeSteps; ++i) {
                const double t = static_cast<double>(i) / static_cast<double>(kEdgeSteps);
                if (!sample(t * w, 0.0) || !sample(t * w, h) || !sample(0.0, t * h) || !sample(w, t * h))
                    return lens;
            }
            if (std::isfinite(max_r) && max_r > 0.0) {
                const double min_r = std::min(limit, max_r * 1.02 + 1e-3);
                const double upper_r = std::min(limit, 1.15 * max_r + 0.05);
                const double rd_cap = 1.30 * max_rd;
                const double jd_cap = std::max(2.0, 2.0 * max_jd);
                double safe_r = min_r;
                constexpr int kRadialSteps = 64;
                constexpr int kAzimuths = 16;
                constexpr double kTwoPi = 6.28318530717958647692;
                for (int s = 1; s <= kRadialSteps && upper_r > min_r; ++s) {
                    const double r = min_r + (upper_r - min_r) * static_cast<double>(s) / static_cast<double>(kRadialSteps);
                    bool ok = true;
                    for (int a = 0; a < kAzimuths; ++a) {
                        const double ang = kTwoPi * static_cast<double>(a) / static_cast<double>(kAzimuths);
                        double f = 0.0, g = 0.0, xx = 0.0, xy = 0.0, yy = 0.0;
                        if (!core::detail::opencv_lens(k, r * std::cos(ang), r * std::sin(ang), f, g, xx, xy, yy) ||
                            std::hypot(f, g) > rd_cap || jacobian_spectral_norm(xx, xy, yy) > jd_cap) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok)
                        break;
                    safe_r = r;
                }
                const float render_limit = static_cast<float>(safe_r);
                if (render_limit < lens.domain_limit)
                    lens.domain_limit = render_limit;
            }
            return lens;
        }

        // The render domain depends only on the calibration, so each one is solved once.
        NativeLens tighten_distorted_perspective_render_domain(const core::Camera& camera, NativeLens lens) {
            if (lens.kind == ProjectionKind::Fisheye) {
                const auto [fx, fy, cx, cy] = camera.get_intrinsics();
                const float w = static_cast<float>(camera.image_width());
                const float h = static_cast<float>(camera.image_height());
                // Full-sensor normalized bounds (independent of render tile/crop) for rear-hemisphere
                // fisheye visibility checks so tiled and full-frame renders stay bit-invariant.
                lens.render_min_dx = -cx / fx;
                lens.render_max_dx = (w - cx) / fx;
                lens.render_min_dy = -cy / fy;
                lens.render_max_dy = (h - cy) / fy;
                return lens;
            }
            if (lens.kind != ProjectionKind::DistortedPerspective)
                return lens;
            using Cache = CalibrationCache<15, float>;
            static Cache cache;

            const auto [fx, fy, cx, cy] = camera.get_intrinsics();
            const float w = static_cast<float>(camera.image_width());
            const float h = static_cast<float>(camera.image_height());
            // Keep a tight margin around the full sensor (20% of width/height) so border splats render smoothly
            // without admitting far off-screen splats from the extrapolated OpenCV polynomial or non-square short axis.
            constexpr float kRenderMargin = 0.20f;
            lens.render_min_dx = (-kRenderMargin * w - cx) / fx;
            lens.render_max_dx = ((1.0f + kRenderMargin) * w - cx) / fx;
            lens.render_min_dy = (-kRenderMargin * h - cy) / fy;
            lens.render_max_dy = ((1.0f + kRenderMargin) * h - cy) / fy;

            Cache::Key key{std::bit_cast<std::uint32_t>(fx), std::bit_cast<std::uint32_t>(fy),
                           std::bit_cast<std::uint32_t>(cx), std::bit_cast<std::uint32_t>(cy),
                           static_cast<std::uint32_t>(camera.image_width()),
                           static_cast<std::uint32_t>(camera.image_height()),
                           std::bit_cast<std::uint32_t>(lens.domain_limit)};
            for (size_t i = 0; i < 8; ++i)
                key[7 + i] = std::bit_cast<std::uint32_t>(lens.distortion[i]);
            if (const auto domain_limit = cache.find(key)) {
                lens.domain_limit = *domain_limit;
                return lens;
            }
            lens = solve_distorted_perspective_render_domain(camera, lens);
            cache.store(key, lens.domain_limit);
            return lens;
        }
    } // namespace

    core::UndistortParams native_lens_params(const core::Camera& camera, const NativeLens& lens) {
        assert(lens.kind != ProjectionKind::Pinhole);
        const auto [fx, fy, cx, cy] = camera.get_intrinsics();
        core::UndistortParams params{};
        params.src_fx = fx;
        params.src_fy = fy;
        params.src_cx = cx;
        params.src_cy = cy;
        params.src_width = camera.image_width();
        params.src_height = camera.image_height();
        params.model_type = camera.camera_model_type();
        params.num_distortion = lens.num_distortion;
        std::copy(std::begin(lens.distortion), std::end(lens.distortion), params.distortion);
        return params;
    }

    static kernels::CameraSupport native_support(const core::Camera& camera, const NativeLens& lens, cudaStream_t stream) {
        const auto [fx, fy, cx, cy] = camera.get_intrinsics();
        kernels::BackgroundShCamera view{.fx = fx,
                                         .fy = fy,
                                         .cx = cx,
                                         .cy = cy,
                                         .width = camera.image_width(),
                                         .height = camera.image_height(),
                                         .model = static_cast<int>(camera.camera_model_type()),
                                         .num_distortion = lens.num_distortion,
                                         .radial_limit = lens.domain_limit,
                                         .calibrated = true,
                                         .native_lens_domain = true};
        std::copy_n(lens.distortion, 12, view.distortion);
        return kernels::cache_camera_support(view, stream);
    }

    // Whether every tile of the full frame sees the lens domain, so the rasterizer needs no per-tile test.
    using FullSupportCache = CalibrationCache<21, bool>;

    static FullSupportCache& full_support_cache() {
        static FullSupportCache cache;
        return cache;
    }

    // Every calibration input of native_support().
    static FullSupportCache::Key native_support_key(const core::Camera& camera, const NativeLens& lens) {
        const auto [fx, fy, cx, cy] = camera.get_intrinsics();
        FullSupportCache::Key key{std::bit_cast<std::uint32_t>(fx), std::bit_cast<std::uint32_t>(fy),
                                  std::bit_cast<std::uint32_t>(cx), std::bit_cast<std::uint32_t>(cy),
                                  static_cast<std::uint32_t>(camera.image_width()),
                                  static_cast<std::uint32_t>(camera.image_height()),
                                  static_cast<std::uint32_t>(camera.camera_model_type()),
                                  static_cast<std::uint32_t>(lens.num_distortion),
                                  std::bit_cast<std::uint32_t>(lens.domain_limit)};
        for (size_t i = 0; i < 12; ++i)
            key[9 + i] = std::bit_cast<std::uint32_t>(lens.distortion[i]);
        return key;
    }

    // Reads the tile bitset back and waits for it. Empty when there is no bitset or the readback fails.
    static std::optional<bool> read_all_tiles_active(const std::uint32_t* active_tiles, const size_t n_tiles,
                                                     const cudaStream_t stream) {
        if (!active_tiles || n_tiles == 0)
            return std::nullopt;
        std::vector<std::uint32_t> words((n_tiles + 31) / 32);
        cudaError_t err = cudaMemcpyAsync(words.data(), active_tiles, words.size() * sizeof(std::uint32_t),
                                          cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess)
            err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            LOG_WARN("FastGS could not read back the lens support tiles, keeping the per-tile test: {}",
                     cudaGetErrorString(err));
            // The forward pass checks the last error and must not report this one as its own.
            (void)cudaGetLastError();
            return std::nullopt;
        }
        if (const auto rem = static_cast<unsigned>(n_tiles % 32); rem != 0)
            words.back() |= ~((1u << rem) - 1u);
        return std::all_of(words.begin(), words.end(), [](const std::uint32_t word) { return word == 0xffffffffu; });
    }

    core::Tensor native_lens_validity(const core::Camera& camera, const NativeLens& lens, const cudaStream_t stream) {
        const auto support = native_support(camera, lens, stream);
        if (!support.pixel_validity)
            return {};
        return core::Tensor::from_external_owner(
            support.pixel_validity.get(), {static_cast<size_t>(camera.image_height()), static_cast<size_t>(camera.image_width())},
            core::Device::CUDA, core::DataType::UInt8, support.pixel_validity, 0, stream, "camera.support");
    }

    // Lens validity resampled to a scaled render (UInt8). The key holds every input of the mask, so a refined
    // calibration misses instead of reading a stale mask, and all cameras of one calibration share an entry.
    using CoarseValidityCache = CalibrationCache<std::tuple_size_v<FullSupportCache::Key> + 2, core::Tensor, 64>;

    static CoarseValidityCache& coarse_validity_cache() {
        // Released with the rasterizer caches. Never free GPU memory from static destruction.
        static auto* const cache = new CoarseValidityCache{};
        return *cache;
    }

    static core::Tensor coarse_lens_validity(const core::Camera& camera, const NativeLens& lens, const int height,
                                             const int width, const cudaStream_t stream) {
        const auto support_key = native_support_key(camera, lens);
        CoarseValidityCache::Key key{};
        std::ranges::copy(support_key, key.begin());
        key[support_key.size()] = static_cast<std::uint32_t>(width);
        key[support_key.size() + 1] = static_cast<std::uint32_t>(height);

        auto& cache = coarse_validity_cache();
        if (const auto cached = cache.find(key)) {
            cached->sync_to_stream(stream);
            return *cached;
        }
        const core::Tensor validity = native_lens_validity(camera, lens, stream);
        if (!validity.is_valid())
            return {};
        // The reference is box-averaged over the same footprints, so one invalid camera pixel taints the average.
        // The margin below 1 only absorbs rounding.
        constexpr float kWholeFootprint = 0.9999f;
        const core::Tensor whole = kernels::coarse_downsample_mask(validity.to(core::DataType::Float32), height, width, stream)
                                       .gt(kWholeFootprint);
        const core::Tensor coarse = whole.to(core::DataType::UInt8);
        cache.store(key, coarse);
        return coarse;
    }

    core::Tensor native_render_validity(const core::Camera& camera, const FastRasterizeContext& ctx,
                                        const cudaStream_t stream, const core::DataType dtype) {
        if (ctx.forward_ctx.lens.kind == ProjectionKind::Pinhole)
            return {};
        const bool scaled_render = ctx.full_width > 0 && ctx.full_height > 0 &&
                                   (ctx.full_width != camera.image_width() || ctx.full_height != camera.image_height());
        const int full_width = scaled_render ? ctx.full_width : camera.image_width();
        const int full_height = scaled_render ? ctx.full_height : camera.image_height();
        assert(ctx.width > 0 && ctx.height > 0 && ctx.tile_x_offset >= 0 && ctx.tile_y_offset >= 0);
        assert(ctx.tile_x_offset + ctx.width <= full_width && ctx.tile_y_offset + ctx.height <= full_height);
        core::Tensor validity;
        if (scaled_render) {
            validity = coarse_lens_validity(camera, ctx.forward_ctx.lens, full_height, full_width, stream);
        } else {
            // Training does not return to a coarse stage once it renders at full size.
            coarse_validity_cache().clear();
            if (ctx.camera_support.pixel_validity) {
                validity = core::Tensor::from_external_owner(
                    ctx.camera_support.pixel_validity.get(),
                    {static_cast<size_t>(camera.image_height()), static_cast<size_t>(camera.image_width())},
                    core::Device::CUDA, core::DataType::UInt8, ctx.camera_support.pixel_validity, 0, stream, "camera.support");
            } else {
                validity = native_lens_validity(camera, ctx.forward_ctx.lens, stream);
            }
        }
        if (!validity.is_valid())
            return {};
        if (ctx.tile_x_offset != 0 || ctx.tile_y_offset != 0 || ctx.width != full_width || ctx.height != full_height) {
            validity = validity
                           .slice(0, ctx.tile_y_offset, ctx.tile_y_offset + ctx.height)
                           .slice(1, ctx.tile_x_offset, ctx.tile_x_offset + ctx.width);
        }
        if (validity.dtype() != dtype)
            validity = validity.to(dtype);
        if (!validity.is_contiguous())
            validity = validity.contiguous();
        return validity;
    }

    /**
     * @brief Dumps all rasterizer input data when a crash occurs for debugging.
     *
     * Creates a directory in the CURRENT WORKING DIRECTORY with the format:
     *   crash_dump_YYYYMMDD_HHMMSS_MMM/
     *
     * Where YYYYMMDD_HHMMSS is the timestamp and MMM is milliseconds.
     *
     * The directory contains:
     *   - means.tensor         : float32 [N, 3] - Gaussian positions
     *   - raw_scales.tensor    : float32 [N, 3] - Raw scale parameters (pre-activation)
     *   - raw_rotations.tensor : float32 [N, 4] - Raw rotation quaternions (pre-normalization)
     *   - raw_opacities.tensor : float32 [N, 1] - Raw opacity values (pre-sigmoid)
     *   - sh0.tensor           : float32 [N, 3] - DC spherical harmonic coefficients
     *   - shN.tensor           : float32 [swizzled_floats] - vksplat swizzled higher-order SH
     *   - w2c.tensor           : float32 [1, 4, 4] - World-to-camera transformation matrix
     *   - cam_position.tensor  : float32 [3] - Camera position in world coordinates
     *   - params.json          : JSON file with scalar parameters and tensor shapes
     *
     * Tensor file format (.tensor):
     *   - Header: magic (4B) + version (4B) + dtype (1B) + device (1B) + rank (2B) + numel (8B)
     *   - Shape: rank * uint64 dimension values
     *   - Data: raw float32 values (always saved from CPU, regardless of original device)
     *
     * To reload tensors in code:
     *   auto tensor = lfs::core::load_tensor("crash_dump_.../means.tensor");
     *
     * @param error_msg The exception message that triggered the crash
     * @param means Gaussian positions tensor [N, 3]
     * @param raw_scales Raw scale parameters [N, 3]
     * @param raw_rotations Raw rotation quaternions [N, 4]
     * @param raw_opacities Raw opacity values [N, 1]
     * @param sh0 DC spherical harmonic coefficients [N, 3]
     * @param shN Higher-order SH coefficients in vksplat swizzled layout
     * @param w2c World-to-camera transform [1, 4, 4]
     * @param cam_position Camera position [3]
     * @param n_primitives Number of Gaussians
     * @param active_sh_bases Number of active SH bases: (sh_degree+1)^2
     * @param width Render width in pixels
     * @param height Render height in pixels
     * @param fx Focal length x
     * @param fy Focal length y
     * @param cx Principal point x (adjusted for tile offset)
     * @param cy Principal point y (adjusted for tile offset)
     * @param near_plane Near clipping plane
     * @param far_plane Far clipping plane
     */
    static void dump_crash_data(
        const std::string& error_msg,
        const core::Tensor& means,
        const core::Tensor& raw_scales,
        const core::Tensor& raw_rotations,
        const core::Tensor& raw_opacities,
        const core::Tensor& sh0,
        const core::Tensor& shN,
        const core::Tensor& w2c,
        const core::Tensor& cam_position,
        int n_primitives,
        int active_sh_bases,
        int width,
        int height,
        float fx,
        float fy,
        float cx,
        float cy,
        float near_plane,
        float far_plane) {

        // Create crash dump directory with timestamp in CURRENT WORKING DIRECTORY
        // Example: ./crash_dump_20251211_143052_847/
        auto now = std::chrono::system_clock::now();
        auto time_t_val = std::chrono::system_clock::to_time_t(now);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      now.time_since_epoch()) %
                  1000;

        std::tm tm{};
#ifdef _WIN32
        localtime_s(&tm, &time_t_val);
#else
        localtime_r(&time_t_val, &tm);
#endif
        char time_buf[64];
        std::strftime(time_buf, sizeof(time_buf), "%Y%m%d_%H%M%S", &tm);

        // Directory path is relative to cwd, e.g. "./crash_dump_20251211_143052_847"
        std::string dump_dir = std::string("crash_dump_") + time_buf + "_" + std::to_string(ms.count());
        lfs::core::native_fs::create_directories(dump_dir);

        // Log absolute path for easier debugging
        auto abs_path = std::filesystem::absolute(dump_dir);

        LOG_ERROR("Rasterizer crash! Dumping data to: {}", lfs::core::path_to_utf8(abs_path));
        LOG_ERROR("Error: {}", error_msg);

        try {
            // Dump tensors as binary .tensor files
            // Each file contains: header + shape dims + raw float32 data
            // Tensors are copied to CPU before saving if they're on CUDA
            if (means.is_valid())
                core::save_tensor(means, dump_dir + "/means.tensor"); // [N, 3]
            if (raw_scales.is_valid())
                core::save_tensor(raw_scales, dump_dir + "/raw_scales.tensor"); // [N, 3]
            if (raw_rotations.is_valid())
                core::save_tensor(raw_rotations, dump_dir + "/raw_rotations.tensor"); // [N, 4]
            if (raw_opacities.is_valid())
                core::save_tensor(raw_opacities, dump_dir + "/raw_opacities.tensor"); // [N, 1]
            if (sh0.is_valid())
                core::save_tensor(sh0, dump_dir + "/sh0.tensor"); // [N, 3]
            if (shN.is_valid())
                core::save_tensor(shN, dump_dir + "/shN.tensor"); // swizzled shN
            if (w2c.is_valid())
                core::save_tensor(w2c, dump_dir + "/w2c.tensor"); // [1, 4, 4]
            if (cam_position.is_valid())
                core::save_tensor(cam_position, dump_dir + "/cam_position.tensor"); // [3]

            // Dump scalar parameters to params.json
            // This is a human-readable JSON file containing:
            // - error: The exception message
            // - n_primitives: Number of Gaussians (N)
            // - active_sh_bases: (sh_degree+1)^2, e.g., 1 for degree 0, 4 for degree 1
            // - shN_layout: storage layout of the dumped higher-order SH tensor
            // - width, height: Render dimensions in pixels
            // - fx, fy, cx, cy: Camera intrinsics
            // - near_plane, far_plane: Clipping planes
            // - *_shape: Shape of each tensor for verification
            std::ofstream params_file;
            if (lfs::core::open_file_for_write(std::filesystem::path(dump_dir) / "params.json",
                                               std::ios::out | std::ios::binary, params_file)) {
                params_file << "{\n";
                params_file << "  \"error\": \"" << error_msg << "\",\n";
                params_file << "  \"n_primitives\": " << n_primitives << ",\n";
                params_file << "  \"active_sh_bases\": " << active_sh_bases << ",\n";
                params_file << "  \"shN_layout\": \"swizzled-sh-reorder-32\",\n";
                params_file << "  \"width\": " << width << ",\n";
                params_file << "  \"height\": " << height << ",\n";
                params_file << "  \"fx\": " << fx << ",\n";
                params_file << "  \"fy\": " << fy << ",\n";
                params_file << "  \"cx\": " << cx << ",\n";
                params_file << "  \"cy\": " << cy << ",\n";
                params_file << "  \"near_plane\": " << near_plane << ",\n";
                params_file << "  \"far_plane\": " << far_plane << ",\n";
                params_file << "  \"means_shape\": [" << means.shape()[0];
                for (size_t i = 1; i < means.ndim(); ++i)
                    params_file << ", " << means.shape()[i];
                params_file << "],\n";
                params_file << "  \"raw_scales_shape\": [" << raw_scales.shape()[0];
                for (size_t i = 1; i < raw_scales.ndim(); ++i)
                    params_file << ", " << raw_scales.shape()[i];
                params_file << "],\n";
                params_file << "  \"raw_rotations_shape\": [" << raw_rotations.shape()[0];
                for (size_t i = 1; i < raw_rotations.ndim(); ++i)
                    params_file << ", " << raw_rotations.shape()[i];
                params_file << "],\n";
                params_file << "  \"raw_opacities_shape\": [" << raw_opacities.shape()[0];
                for (size_t i = 1; i < raw_opacities.ndim(); ++i)
                    params_file << ", " << raw_opacities.shape()[i];
                params_file << "],\n";
                params_file << "  \"sh0_shape\": [" << sh0.shape()[0];
                for (size_t i = 1; i < sh0.ndim(); ++i)
                    params_file << ", " << sh0.shape()[i];
                params_file << "],\n";
                params_file << "  \"shN_shape\": [" << shN.shape()[0];
                for (size_t i = 1; i < shN.ndim(); ++i)
                    params_file << ", " << shN.shape()[i];
                params_file << "],\n";
                // shN is stored in compact vksplat float4-packed swizzled layout
                // (ceil(N/32) * active_slots * 32 * 4 floats). Crash-dump consumers should
                // deswizzle via shAt(p, k) (returns a float4-slot index; multiply by 4 for the
                // float offset) before interpreting as canonical [N, K, 3].
                params_file << "  \"shN_layout\": \"swizzled-sh-reorder-32\"\n";
                params_file << "}\n";
            }

            LOG_ERROR("Crash dump complete: {}", lfs::core::path_to_utf8(abs_path));
        } catch (const std::exception& dump_error) {
            LOG_ERROR("Failed to create crash dump: {}", dump_error.what());
        }
    }

    std::expected<std::pair<RenderOutput, FastRasterizeContext>, lfs::Error> fast_rasterize_forward(
        core::Camera& viewpoint_camera,
        core::SplatData& gaussian_model,
        core::Tensor& bg_color,
        int tile_x_offset,
        int tile_y_offset,
        int tile_width,
        int tile_height,
        bool mip_filter,
        const core::Tensor& bg_image,
        bool render_normal,
        bool render_depth,
        float dilation_scale,
        bool update_screen_share,
        const GsplatTemporalSample* temporal,
        bool surface_depth,
        int render_width,
        int render_height,
        const bool reserve_color_mean,
        const bool reserve_edge) {
        if (render_width < 0 || render_height < 0 || ((render_width > 0) != (render_height > 0))) {
            return std::unexpected(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "FastGS render_width and render_height must both be zero or both be positive.",
                .detail = std::format("render_width={}, render_height={}", render_width, render_height),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        // Get camera parameters
        const int cam_width = viewpoint_camera.image_width();
        const int cam_height = viewpoint_camera.image_height();
        const bool scaled_render =
            render_width > 0 && render_height > 0 && (render_width != cam_width || render_height != cam_height);
        const int full_width = scaled_render ? render_width : cam_width;
        const int full_height = scaled_render ? render_height : cam_height;

        // Determine tile dimensions (tile_width/height=0 means render full image)
        const int width = (tile_width > 0) ? tile_width : full_width;
        const int height = (tile_height > 0) ? tile_height : full_height;

        auto [fx, fy, cx, cy] = viewpoint_camera.get_intrinsics();
        if (scaled_render) {
            const float sx = static_cast<float>(render_width) / static_cast<float>(cam_width);
            const float sy = static_cast<float>(render_height) / static_cast<float>(cam_height);
            fx *= sx;
            cx *= sx;
            fy *= sy;
            cy *= sy;
        }

        // Adjust camera center point for tile rendering
        // When rendering a tile at offset, the principal point shifts
        const float cx_adjusted = cx - static_cast<float>(tile_x_offset);
        const float cy_adjusted = cy - static_cast<float>(tile_y_offset);

        // Get Gaussian parameters
        const auto& canonical_means = gaussian_model.means();
        const auto& canonical_opacities = gaussian_model.opacity_raw();
        const auto& raw_scales = gaussian_model.scaling_raw();
        const auto& canonical_rotations = gaussian_model.rotation_raw();
        auto& sh0 = gaussian_model.sh0();
        auto& shN = gaussian_model.shN();

        const int sh_degree = gaussian_model.get_active_sh_degree();
        const int active_sh_bases = (sh_degree + 1) * (sh_degree + 1);
        const int max_sh_degree = gaussian_model.get_max_sh_degree();
        const int sh_layout_bases = (max_sh_degree + 1) * (max_sh_degree + 1);

        constexpr float near_plane = 0.01f;
        constexpr float far_plane = 1e10f;

        // Get direct GPU pointers (tensors are already contiguous on CUDA)
        const float* w2c_ptr = viewpoint_camera.world_view_transform_ptr();
        const float* cam_position_ptr = viewpoint_camera.cam_position_ptr();
        using Shutter = fast_lfs::rasterization::RollingShutterParams;
        Shutter shutter{};
        if (viewpoint_camera.has_rolling_shutter()) {
            // Core numbers the four readout directions 0..3 and GLOBAL 4.
            static_assert(static_cast<int>(core::ShutterType::ROLLING_TOP_TO_BOTTOM) + 1 == Shutter::TopToBottom);
            static_assert(static_cast<int>(core::ShutterType::ROLLING_LEFT_TO_RIGHT) + 1 == Shutter::LeftToRight);
            static_assert(static_cast<int>(core::ShutterType::ROLLING_BOTTOM_TO_TOP) + 1 == Shutter::BottomToTop);
            static_assert(static_cast<int>(core::ShutterType::ROLLING_RIGHT_TO_LEFT) + 1 == Shutter::RightToLeft);
            shutter = {viewpoint_camera.world_view_transform_start_ptr(), viewpoint_camera.world_view_transform_end_ptr(),
                       static_cast<int>(viewpoint_camera.shutter_type()) + 1, full_width, full_height, tile_x_offset, tile_y_offset};
        }
        const auto lens = resolve_fastgs_lens(viewpoint_camera);
        if (!lens)
            return std::unexpected(lens.error());
        const NativeLens render_lens = tighten_distorted_perspective_render_domain(viewpoint_camera, *lens);
        const bool radial_sort =
            render_lens.kind == ProjectionKind::Fisheye ||
            (viewpoint_camera.is_undistort_prepared() && lfs::core::is_view(viewpoint_camera.undistort_params()));

        const int n_primitives = checked_dim_to_int(canonical_means.shape()[0], "n_primitives");
        if (n_primitives == 0) {
            return std::unexpected(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "FastGS cannot render an empty Gaussian model.",
                .detail = "n_primitives is 0 - model has no gaussians",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        // The blend reads the background with the strides of the rendered region, so any other size
        // reads the wrong pixels.
        if (has_background_image(bg_image) &&
            (bg_image.ndim() != 3 || bg_image.shape()[0] != 3 || bg_image.shape()[1] != static_cast<size_t>(height) ||
             bg_image.shape()[2] != static_cast<size_t>(width))) {
            return std::unexpected(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "The background image does not match the size of the rendered image.",
                .detail = std::format("background image {} for a {}x{} render", bg_image.shape().str(), width, height),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        // Pre-allocate output tensors (reused across iterations)
        auto& image = fast_rasterizer_thread_caches.image;
        auto& alpha = fast_rasterizer_thread_caches.alpha;
        auto& depth = fast_rasterizer_thread_caches.depth;
        auto& normal = fast_rasterizer_thread_caches.normal;
        auto& last_width = fast_rasterizer_thread_caches.width;
        auto& last_height = fast_rasterizer_thread_caches.height;

        // Thread-local outputs can survive a Trainer. A same-sized render on the
        // next Trainer must not reuse tensors whose stream handle was destroyed
        // during the previous Trainer's shutdown.
        const cudaStream_t raster_stream = lfs::core::getCurrentCUDAStream()
                                               ? lfs::core::getCurrentCUDAStream()
                                               : canonical_means.stream();
        const auto deformed = temporal
                                  ? temporal_forward_pose(canonical_means, canonical_rotations, canonical_opacities,
                                                          *temporal, raster_stream)
                                  : TemporalRasterTensors{};
        const auto& means = temporal ? deformed.means : canonical_means;
        const auto& raw_rotations = temporal ? deformed.rotations : canonical_rotations;
        const auto& raw_opacities = temporal ? deformed.logits : canonical_opacities;

        // Reallocate when either the shape or owning stream changes. Calling
        // Tensor::set_stream on a cache backed by a destroyed stream would try
        // to bridge from that dead handle before re-homing it.
        if (!image.is_valid() || !alpha.is_valid() ||
            last_width != width || last_height != height ||
            image.stream() != raster_stream || alpha.stream() != raster_stream) {
            image = core::Tensor::empty_exact({3, static_cast<size_t>(height), static_cast<size_t>(width)});
            alpha = core::Tensor::empty_exact({1, static_cast<size_t>(height), static_cast<size_t>(width)});
            depth = core::Tensor();
            normal = core::Tensor();
            if (image.stream() != raster_stream)
                image.set_stream(raster_stream);
            if (alpha.stream() != raster_stream)
                alpha.set_stream(raster_stream);
            last_width = width;
            last_height = height;
        }
        if (!render_depth) {
            depth = core::Tensor();
        } else if (!depth.is_valid() || depth.stream() != raster_stream) {
            depth = core::Tensor::empty_exact({1, static_cast<size_t>(height), static_cast<size_t>(width)});
            if (depth.stream() != raster_stream)
                depth.set_stream(raster_stream);
        }
        if (!render_normal) {
            normal = core::Tensor();
        } else if (!normal.is_valid() ||
                   normal.shape() != core::TensorShape({3, static_cast<size_t>(height), static_cast<size_t>(width)}) ||
                   normal.stream() != raster_stream) {
            normal = core::Tensor::empty_exact({3, static_cast<size_t>(height), static_cast<size_t>(width)});
            if (normal.stream() != raster_stream)
                normal.set_stream(raster_stream);
        }

        // Call forward_raw with raw pointers (no PyTorch wrappers)
        // Use adjusted cx/cy for tile rendering
        fast_lfs::rasterization::ForwardContext forward_ctx;
        kernels::CameraSupport support;
        try {
            const float* bg_image_ptr =
                has_background_image(bg_image) ? bg_image.ptr<float>() : nullptr;
            const float* bg_color_ptr =
                bg_image_ptr != nullptr
                    ? nullptr
                    : (bg_color.is_valid() && bg_color.numel() >= 3 ? bg_color.ptr<float>() : nullptr);
            // q16: Float16 codes + bounds. IEEE f16 float4-swizzle: Float16 without
            // bounds (exportable GUI). fp32: Float32 float4-swizzle.
            // Generation-checked fetch: never pass a baked exportable pointer that
            // survived a capacity grow.
            const bool shN_q16 = gaussian_model.shN_value_quantized();
            const bool shN_f16 = gaussian_model.shN_ieee_f16();
            const float* shN_ptr = nullptr;
            const float* shN_bounds_ptr = nullptr;
            unsigned shN_n_cells = 0u;
            if (shN_q16) {
                const auto q16 = lfs::core::resolve_q16_bind_ptrs(gaussian_model);
                shN_ptr = q16.codes;
                shN_bounds_ptr = q16.bounds;
                shN_n_cells = q16.n_cells_per_prim;
            } else if (shN_f16) {
                shN_ptr = static_cast<const float*>(
                    lfs::core::resolve_exportable_device_ptr(gaussian_model.shN()));
            } else {
                shN_ptr = gaussian_model.shN().ptr<float>();
            }
            const unsigned shN_bits = (shN_q16 || shN_f16) ? 16u : 0u;
            fast_lfs::rasterization::NativeLensTiles tiles;
            // A misaligned crop or scaled render can straddle full-res support tiles; keep all instances conservatively.
            if (!scaled_render && render_lens.kind != ProjectionKind::Pinhole && tile_x_offset % 16 == 0 && tile_y_offset % 16 == 0 &&
                tile_x_offset >= 0 && tile_y_offset >= 0 && tile_x_offset <= full_width - width &&
                tile_y_offset <= full_height - height) {
                const auto key = native_support_key(viewpoint_camera, render_lens);
                auto all_active = full_support_cache().find(key);
                if (!all_active.value_or(false)) {
                    support = native_support(viewpoint_camera, render_lens, raster_stream);
                    const auto stride = static_cast<unsigned>((full_width + 15) / 16);
                    if (!all_active.has_value()) {
                        const size_t n_full_tiles = static_cast<size_t>(stride) * static_cast<size_t>((full_height + 15) / 16);
                        all_active = read_all_tiles_active(support.active_tiles, n_full_tiles, raster_stream);
                        if (all_active.has_value())
                            full_support_cache().store(key, *all_active);
                    }
                    if (!all_active.value_or(false)) {
                        tiles = {support.active_tiles, stride,
                                 static_cast<unsigned>(tile_x_offset / 16), static_cast<unsigned>(tile_y_offset / 16)};
                    }
                }
            }
            forward_ctx = fast_lfs::rasterization::forward_raw(
                means.ptr<float>(),
                raw_scales.ptr<float>(),
                raw_rotations.ptr<float>(),
                raw_opacities.ptr<float>(),
                sh0.ptr<float>(),
                shN_ptr,
                w2c_ptr,
                cam_position_ptr,
                image.ptr<float>(),
                alpha.ptr<float>(),
                render_depth ? depth.ptr<float>() : nullptr,
                render_normal ? normal.ptr<float>() : nullptr,
                bg_color_ptr,
                bg_image_ptr,
                n_primitives,
                active_sh_bases,
                sh_layout_bases,
                width,
                height,
                fx,
                fy,
                cx_adjusted, // Use adjusted cx for tile offset
                cy_adjusted, // Use adjusted cy for tile offset
                near_plane,
                far_plane,
                mip_filter,
                raster_stream,
                shN_bounds_ptr,
                shN_n_cells,
                shN_bits,
                (update_screen_share && gaussian_model._max_screen_share.is_valid() &&
                 gaussian_model._max_screen_share.ndim() == 1 &&
                 gaussian_model._max_screen_share.numel() >= static_cast<size_t>(n_primitives))
                    ? gaussian_model._max_screen_share.ptr<float>()
                    : nullptr,
                dilation_scale * fastgs_dilation_ablation(),
                surface_depth,
                radial_sort,
                render_lens, tiles,
                reserve_color_mean,
                reserve_edge, shutter);
        } catch (const std::exception& e) {
            // Dump all input data for debugging
            dump_crash_data(
                e.what(),
                means,
                raw_scales,
                raw_rotations,
                raw_opacities,
                sh0,
                shN,
                viewpoint_camera.world_view_transform(),
                viewpoint_camera.cam_position(),
                n_primitives,
                active_sh_bases,
                width,
                height,
                fx,
                fy,
                cx_adjusted,
                cy_adjusted,
                near_plane,
                far_plane);
            throw; // Re-throw after dumping
        } catch (...) {
            // Handle non-std::exception crashes
            dump_crash_data(
                "Unknown exception (not std::exception)",
                means,
                raw_scales,
                raw_rotations,
                raw_opacities,
                sh0,
                shN,
                viewpoint_camera.world_view_transform(),
                viewpoint_camera.cam_position(),
                n_primitives,
                active_sh_bases,
                width,
                height,
                fx,
                fy,
                cx_adjusted,
                cy_adjusted,
                near_plane,
                far_plane);
            throw; // Re-throw after dumping
        }

        if (!forward_ctx.success) {
            const std::string message = forward_ctx.error_message
                                            ? forward_ctx.error_message
                                            : "unknown forward failure";
            // instance-count overflow is a bad frame, not a run-killer.
            // FailedPrecondition → trainer skips the step and continues.
            if (forward_ctx.instance_count_overflow) {
                return std::unexpected(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::FailedPrecondition,
                    .domain = lfs::ErrorDomain::CUDA,
                    .user_message =
                        "Pathological splat extents produced more tile instances "
                        "than the 32-bit FastGS path can represent; skipping step.",
                    .detail = message,
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }
            return std::unexpected(lfs::make_error(lfs::ErrorInit{
                .code = forward_ctx.resource_exhausted
                            ? lfs::ErrorCode::ResourceExhausted
                            : lfs::ErrorCode::Internal,
                .domain = lfs::ErrorDomain::CUDA,
                .user_message = forward_ctx.resource_exhausted
                                    ? "Ran out of GPU memory while rendering during training."
                                    : "FastGS forward rasterization failed.",
                .detail = message,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        // Take ownership before any post-forward tensor work so exceptions cannot leave
        // the arena frame active.
        FastRasterizeContext ctx;
        ctx.set_forward_context(forward_ctx);

        // Prepare render output
        RenderOutput render_output;
        const cudaStream_t stream = image.stream();

        // background is composed inside blend_cu (single write).
        // No separate full-image compose pass.

        render_output.image = image;
        render_output.alpha = alpha;
        render_output.depth = depth;
        if (render_normal) {
            render_output.normal = normal;
        }
        render_output.width = width;
        render_output.height = height;

        // Prepare context for backward
        ctx.image = image;
        ctx.alpha = alpha;
        ctx.depth = depth;
        if (render_normal) {
            ctx.normal = normal;
        }
        ctx.bg_color = bg_color; // Save bg_color for alpha gradient
        ctx.bg_image = bg_image; // Save bg_image for alpha gradient

        // Save parameters (avoid re-fetching in backward)
        ctx.means = means;
        ctx.raw_scales = raw_scales;
        ctx.raw_rotations = raw_rotations;
        ctx.raw_opacities = raw_opacities;
        ctx.shN = shN;
        if (temporal) {
            ctx.temporal = *temporal;
            ctx.canonical = {canonical_means, canonical_rotations, canonical_opacities};
        }

        // Store camera pointers directly (tensors are managed by camera, already contiguous)
        ctx.w2c_ptr = w2c_ptr;
        ctx.cam_position_ptr = cam_position_ptr;
        ctx.camera_uid = viewpoint_camera.uid();

        ctx.active_sh_bases = active_sh_bases;
        ctx.width = width;
        ctx.height = height;
        ctx.full_width = full_width;
        ctx.full_height = full_height;
        ctx.focal_x = fx;
        ctx.focal_y = fy;
        ctx.center_x = cx_adjusted; // Store adjusted cx for backward
        ctx.center_y = cy_adjusted; // Store adjusted cy for backward
        ctx.near_plane = near_plane;
        ctx.far_plane = far_plane;
        ctx.mip_filter = mip_filter;

        // Store tile information
        ctx.tile_x_offset = tile_x_offset;
        ctx.tile_y_offset = tile_y_offset;
        ctx.tile_width = tile_width;
        ctx.tile_height = tile_height;
        ctx.camera_support = std::move(support);

        return std::pair{std::move(render_output), std::move(ctx)};
    }

    void fast_rasterize_backward(
        FastRasterizeContext& ctx,
        const core::Tensor& grad_image,
        core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const core::Tensor& grad_alpha_extra,
        const core::Tensor& pixel_error_map,
        DensificationType densification_type,
        int iteration,
        const FastGSFusedExtraGradients& fused_extra_gradients,
        const core::Tensor& grad_depth,
        const core::Tensor& grad_normal,
        const bool defer_optimizer_step,
        const FastGSColorVarianceLoss& color_variance,
        TemporalRasterTensors* temporal_gradient_scratch) {

        if (grad_image.ndim() != 3 || grad_image.shape()[0] != 3) {
            throw std::runtime_error("FastGS backward expects a [3, H, W] image gradient");
        }
        const int H = checked_dim_to_int(grad_image.shape()[1], "grad_image height");
        const int W = checked_dim_to_int(grad_image.shape()[2], "grad_image width");
        const cudaStream_t stream = grad_image.stream();

        fast_lfs::rasterization::ColorVarianceLoss variance;
        // Lives until the backward below is enqueued; freeing it then orders the kernel's read.
        core::Tensor pixel_weight_sum;
        if (!std::isfinite(color_variance.weight) || color_variance.weight < 0.0f)
            throw std::runtime_error("Color variance weight must be finite and nonnegative");
        if (color_variance.weight > 0.0f) {
            if (ctx.mip_filter)
                throw std::runtime_error("Color variance does not yet support mip filtering");
            auto loss = color_variance.loss;
            if (loss.is_valid() && (loss.numel() != 1 || loss.device() != core::Device::CUDA ||
                                    loss.dtype() != core::DataType::Float32 || !loss.is_contiguous())) {
                throw std::runtime_error("Color variance loss must be a CUDA Float32 scalar");
            }
            const auto& pixel_weight = color_variance.pixel_weight;
            if (pixel_weight.is_valid()) {
                if (pixel_weight.shape() != core::TensorShape{static_cast<size_t>(H), static_cast<size_t>(W)} ||
                    pixel_weight.device() != core::Device::CUDA || !pixel_weight.is_contiguous() ||
                    pixel_weight.dtype() != core::DataType::Float32) {
                    throw std::runtime_error("Color variance pixel weights must be contiguous CUDA Float32 [H, W]");
                }
                pixel_weight_sum = pixel_weight.sum();
            }
            core::pin_operands({&grad_image, &loss, &pixel_weight, &pixel_weight_sum});
            if (loss.is_valid())
                loss.sync_to_stream(ctx.forward_ctx.stream);
            variance.weight = color_variance.weight;
            if (pixel_weight.is_valid()) {
                pixel_weight.sync_to_stream(ctx.forward_ctx.stream);
                pixel_weight_sum.sync_to_stream(ctx.forward_ctx.stream);
                variance.pixel_weight = pixel_weight.ptr<float>();
                variance.pixel_weight_sum = pixel_weight_sum.ptr<float>();
            }
            variance.loss_out = loss.is_valid() ? loss.ptr<float>() : nullptr;
        }

        auto background_grad = background_alpha_gradient(ctx, grad_image);
        core::Tensor grad_alpha_extra_2d;
        if (grad_alpha_extra.is_valid() && grad_alpha_extra.numel() > 0) {
            grad_alpha_extra_2d = (grad_alpha_extra.ndim() == 3 && grad_alpha_extra.shape()[0] == 1)
                                      ? grad_alpha_extra.squeeze(0)
                                      : grad_alpha_extra;
            if (!(grad_alpha_extra_2d.ndim() == 2 &&
                  checked_dim_to_int(grad_alpha_extra_2d.shape()[0], "grad_alpha_extra height") == H &&
                  checked_dim_to_int(grad_alpha_extra_2d.shape()[1], "grad_alpha_extra width") == W &&
                  grad_alpha_extra_2d.dtype() == core::DataType::Float32)) {
                throw std::runtime_error("grad_alpha_extra must have shape [H, W] or [1, H, W]");
            }
            grad_alpha_extra_2d = grad_alpha_extra_2d.contiguous();
            background_grad.grad_alpha_extra = grad_alpha_extra_2d.ptr<float>();
        }

        core::Tensor grad_depth_2d;
        const float* grad_depth_ptr = nullptr;
        if (grad_depth.is_valid() && grad_depth.numel() > 0) {
            if (!ctx.depth.is_valid() || ctx.depth.numel() == 0) {
                throw std::runtime_error("grad_depth requires forward render_depth=true");
            }
            grad_depth_2d = grad_depth;
            if (grad_depth_2d.ndim() == 3 && grad_depth_2d.shape()[0] == 1) {
                grad_depth_2d = grad_depth_2d.squeeze(0);
            }
            if (!(grad_depth_2d.ndim() == 2 &&
                  checked_dim_to_int(grad_depth_2d.shape()[0], "grad_depth height") == H &&
                  checked_dim_to_int(grad_depth_2d.shape()[1], "grad_depth width") == W)) {
                throw std::runtime_error("grad_depth must have shape [H, W] or [1, H, W]");
            }
            if (grad_depth_2d.device() != core::Device::CUDA) {
                grad_depth_2d = grad_depth_2d.cuda();
            }
            if (!grad_depth_2d.is_contiguous()) {
                grad_depth_2d = grad_depth_2d.contiguous();
            }
            grad_depth_ptr = grad_depth_2d.ptr<float>();
        }

        core::Tensor grad_normal_chw;
        const float* grad_normal_ptr = nullptr;
        if (grad_normal.is_valid() && grad_normal.numel() > 0) {
            grad_normal_chw = grad_normal;
            if (!(grad_normal_chw.ndim() == 3 &&
                  grad_normal_chw.shape()[0] == 3 &&
                  checked_dim_to_int(grad_normal_chw.shape()[1], "grad_normal height") == H &&
                  checked_dim_to_int(grad_normal_chw.shape()[2], "grad_normal width") == W)) {
                throw std::runtime_error("grad_normal must have shape [3, H, W]");
            }
            if (grad_normal_chw.device() != core::Device::CUDA) {
                grad_normal_chw = grad_normal_chw.cuda();
            }
            if (!grad_normal_chw.is_contiguous()) {
                grad_normal_chw = grad_normal_chw.contiguous();
            }
            grad_normal_ptr = grad_normal_chw.ptr<float>();
        }

        const int n_primitives = checked_dim_to_int(ctx.means.shape()[0], "n_primitives");
        const auto densification_rows = gaussian_model.densification_rows(static_cast<size_t>(n_primitives));
        const bool update_densification_info = densification_rows.error != nullptr;
        const bool use_pixel_error_densification = update_densification_info &&
                                                   pixel_error_map.is_valid() &&
                                                   pixel_error_map.numel() > 0;

        core::Tensor error_map_2d;
        if (use_pixel_error_densification) {
            error_map_2d = pixel_error_map;
            if (error_map_2d.ndim() == 3 && error_map_2d.shape()[0] == 1) {
                error_map_2d = error_map_2d.squeeze(0);
            }
            assert(error_map_2d.ndim() == 2 &&
                   checked_dim_to_int(error_map_2d.shape()[0], "error_map height") == H &&
                   checked_dim_to_int(error_map_2d.shape()[1], "error_map width") == W &&
                   "pixel_error_map must have shape [H, W] or [1, H, W]");
            if (error_map_2d.device() != core::Device::CUDA) {
                error_map_2d = error_map_2d.cuda();
            }
            if (!error_map_2d.is_contiguous()) {
                error_map_2d = error_map_2d.contiguous();
            }
        }

        // Only the color variance loss reads the forward image, for each pixel's
        // expected splat color; the blend backward reconstructs transmittance from
        // the tile buffers. Do not allocate a separate pre-blend cache.
        auto raw_image = ctx.image;

        std::array<core::Tensor*, 6> captured_gradients{};
        size_t captured_count = 0;
        const cudaStream_t backward_stream = ctx.forward_ctx.stream;
        const bool deferred = defer_optimizer_step || ctx.temporal.has_value();
        if (ctx.temporal && !ctx.temporal->gradient.is_valid())
            throw std::invalid_argument("FastGS temporal backward requires a motion gradient");
        TemporalRasterTensors local_deformed_grad;
        auto& deformed_grad = ctx.temporal && temporal_gradient_scratch ? *temporal_gradient_scratch : local_deformed_grad;
        if (deferred && optimizer.geom_last_step_mutable().is_valid()) {
            // The deferred dense step updates every row; settle lazy rotation/sh0
            // coast first and restart tracking from the next fused step.
            fast_rasterize_flush_lazy_adam(gaussian_model, optimizer,
                                           fused_extra_gradients.dc_reg_weight,
                                           fused_extra_gradients.sh_rest_reg_weight, stream,
                                           fused_extra_gradients.sh_rest_band_weighted);
            optimizer.geom_last_step_mutable() = {};
        }
        const auto optimizer_fused = deferred ? FastGSFusedAdamState{} : optimizer.prepare_fastgs_fused_adam(iteration, stream);
        auto fused_adam = make_fastgs_fused_adam_settings(optimizer_fused, fused_extra_gradients);
        if (deferred && !ctx.temporal) {
            const auto& se = optimizer.signed_evidence();
            if (se.is_valid() && se.device() == core::Device::CUDA &&
                se.dtype() == core::DataType::Float32 && se.ndim() == 2 &&
                se.shape()[1] == signed_evidence::kStateStride &&
                se.shape()[0] >= static_cast<size_t>(n_primitives)) {
                fused_adam.signed_evidence = const_cast<float*>(se.ptr<float>());
                fused_adam.signed_evidence_n = n_primitives;
            }
        }
        if (fused_adam.signed_evidence != nullptr) {
            const float raw_scale = gaussian_model.get_scene_scale();
            const float scene_scale = (std::isfinite(raw_scale) && raw_scale > 1e-4f) ? raw_scale : 1.0f;
            fused_adam.signed_evidence_inv_cell = 1.0f / std::max(1e-3f, 2e-3f * scene_scale);
            fused_adam.signed_evidence_observer_bucket =
                optimizer.signed_evidence_observer_bucket(ctx.camera_uid);
        }
        fused_adam.sky_mask_x_offset = ctx.tile_x_offset;
        fused_adam.sky_mask_y_offset = ctx.tile_y_offset;
        if (deferred) {
            auto capture = [&](auto& param, const core::Tensor& value, int attributes, core::Tensor& grad) {
                captured_gradients[captured_count++] = &grad;
                param.gradient_out = grad.ptr<float>();
                param.param = const_cast<float*>(value.ptr<float>());
                param.n_primitives = n_primitives;
                param.n_elements = static_cast<int>(grad.numel());
                param.n_attributes = attributes;
            };
            if (ctx.temporal) {
                const bool shape_matches =
                    deformed_grad.means.is_valid() &&
                    deformed_grad.means.shape() == ctx.means.shape() &&
                    deformed_grad.rotations.shape() == ctx.raw_rotations.shape() &&
                    deformed_grad.logits.shape() == ctx.raw_opacities.shape();
                if (!temporal_gradient_scratch || !shape_matches) {
                    // Standalone callers get fresh per-call staging buffers; synchronized
                    // batch callers accumulate posed gradients across all views/tiles and
                    // apply the FP64 temporal chain rule once at batch commit.
                    const core::CUDAStreamGuard guard(backward_stream);
                    deformed_grad = {core::Tensor::zeros_like(ctx.means),
                                     core::Tensor::zeros_like(ctx.raw_rotations),
                                     core::Tensor::zeros_like(ctx.raw_opacities)};
                }
            }
            capture(fused_adam.means, ctx.means, 3,
                    ctx.temporal ? deformed_grad.means : optimizer.get_grad(ParamType::Means));
            capture(fused_adam.scaling, ctx.raw_scales, 3, optimizer.get_grad(ParamType::Scaling));
            capture(fused_adam.rotation, ctx.raw_rotations, 4,
                    ctx.temporal ? deformed_grad.rotations : optimizer.get_grad(ParamType::Rotation));
            capture(fused_adam.opacity, ctx.raw_opacities, 1,
                    ctx.temporal ? deformed_grad.logits : optimizer.get_grad(ParamType::Opacity));
            capture(fused_adam.sh0, gaussian_model.sh0(), 3, optimizer.get_grad(ParamType::Sh0));
            if (ctx.active_sh_bases > 1) {
                // SH values may be packed; capture uses only the swizzled Float32 gradient.
                auto& grad = optimizer.get_grad(ParamType::ShN);
                captured_gradients[captured_count++] = &grad;
                fused_adam.shN.gradient_out = grad.ptr<float>();
                fused_adam.shN.n_primitives = n_primitives;
            }
            fused_adam.enabled = true;
            for (size_t i = 0; i < captured_count; ++i)
                captured_gradients[i]->sync_to_stream(backward_stream);
        }
        if (!fused_adam.enabled) {
            throw std::runtime_error("FastGS fused Adam state is not available");
        }
        const float scene_far = optimizer.ray_depth_scene_far_limit();
        const float effective_rd_far =
            (scene_far > 0.0f) ? std::min(ctx.far_plane, scene_far) : ctx.far_plane;
        fused_adam.ray_depth_far_limit = effective_rd_far;
        if (deferred && !ctx.temporal)
            optimizer.set_ray_depth_view(ctx.cam_position_ptr, effective_rd_far);

        fast_lfs::rasterization::DepthCoherenceLoss depth_coherence;
        if (!std::isfinite(fused_extra_gradients.depth_coherence_reg_weight) ||
            fused_extra_gradients.depth_coherence_reg_weight < 0.0f) {
            throw std::runtime_error("Depth coherence weight must be finite and nonnegative");
        }
        if (!std::isfinite(fused_extra_gradients.foreground_spill_reg_weight) ||
            fused_extra_gradients.foreground_spill_reg_weight < 0.0f) {
            throw std::runtime_error("Foreground spill weight must be finite and nonnegative");
        }
        if (!std::isfinite(fused_extra_gradients.lidar_solid_weight) ||
            fused_extra_gradients.lidar_solid_weight < 0.0f) {
            throw std::runtime_error("LiDAR solid opacity weight must be finite and nonnegative");
        }
        if (!std::isfinite(fused_extra_gradients.lidar_band_weight) ||
            fused_extra_gradients.lidar_band_weight < 0.0f) {
            throw std::runtime_error("LiDAR band opacity weight must be finite and nonnegative");
        }
        if (!std::isfinite(fused_extra_gradients.lidar_band_conic_scale) ||
            fused_extra_gradients.lidar_band_conic_scale < 0.0f) {
            throw std::runtime_error("LiDAR band conic scale must be finite and nonnegative");
        }
        const bool want_depth_coherence =
            fused_extra_gradients.depth_coherence_reg_weight > 0.0f ||
            fused_extra_gradients.foreground_spill_reg_weight > 0.0f;
        const bool want_lidar_los =
            fused_extra_gradients.lidar_los_weight > 0.0f && fused_extra_gradients.lidar_depth_map != nullptr;
        const bool want_lidar_solid =
            fused_extra_gradients.lidar_solid_weight > 0.0f && fused_extra_gradients.lidar_solid_depth_map != nullptr;
        const bool want_lidar_band =
            fused_extra_gradients.lidar_band_weight > 0.0f && fused_extra_gradients.lidar_band_depth_map != nullptr;
        depth_coherence.mrnf_valid_pixel_mask = fused_extra_gradients.mrnf_valid_pixel_mask;
        if (want_depth_coherence || want_lidar_los || want_lidar_solid || want_lidar_band) {
            if (want_depth_coherence &&
                (!ctx.depth.is_valid() || ctx.depth.numel() < static_cast<size_t>(H) * static_cast<size_t>(W))) {
                throw std::runtime_error("Depth coherence requires forward render_depth=true");
            }
            if (ctx.depth.is_valid()) {
                core::pin_operands({&grad_image, &ctx.depth, &ctx.alpha});
                depth_coherence.depth_map = ctx.depth.ptr<float>();
            } else {
                core::pin_operands({&grad_image, &ctx.alpha});
            }
            depth_coherence.weight = fused_extra_gradients.depth_coherence_reg_weight;
            depth_coherence.foreground_spill_weight = fused_extra_gradients.foreground_spill_reg_weight;
            depth_coherence.lidar_depth_map = fused_extra_gradients.lidar_depth_map;
            depth_coherence.lidar_los_block_mask = fused_extra_gradients.lidar_los_block_mask;
            depth_coherence.lidar_los_weight = fused_extra_gradients.lidar_los_weight;
            depth_coherence.lidar_solid_depth_map = fused_extra_gradients.lidar_solid_depth_map;
            depth_coherence.lidar_solid_weight = fused_extra_gradients.lidar_solid_weight;
            depth_coherence.lidar_band_depth_map = fused_extra_gradients.lidar_band_depth_map;
            depth_coherence.lidar_band_weight = fused_extra_gradients.lidar_band_weight;
            depth_coherence.lidar_band_conic_scale = fused_extra_gradients.lidar_band_conic_scale;
            depth_coherence.valid_pixel_mask = fused_extra_gradients.valid_pixel_mask;
            depth_coherence.lidar_solid_band_mask = fused_extra_gradients.lidar_solid_band_mask;
            depth_coherence.lidar_solid_band_mask_n = fused_extra_gradients.lidar_solid_band_mask_n;
            depth_coherence.sky_carve_cap_center = {
                fused_extra_gradients.sky_carve_cap_center_x,
                fused_extra_gradients.sky_carve_cap_center_y,
                fused_extra_gradients.sky_carve_cap_center_z};
            depth_coherence.sky_carve_cap_radius = fused_extra_gradients.sky_carve_cap_radius;
            depth_coherence.sfm_sky_vote_fg = fused_extra_gradients.sfm_sky_vote_fg;
            depth_coherence.sfm_sky_vote_sky = fused_extra_gradients.sfm_sky_vote_sky;
            depth_coherence.sfm_sky_vote_n = fused_extra_gradients.sfm_sky_vote_n;
            depth_coherence.lidar_depth_is_radial = fused_extra_gradients.lidar_depth_is_radial;
            depth_coherence.lidar_ray_fx = fused_extra_gradients.lidar_ray_fx;
            depth_coherence.lidar_ray_fy = fused_extra_gradients.lidar_ray_fy;
            depth_coherence.lidar_ray_cx = fused_extra_gradients.lidar_ray_cx;
            depth_coherence.lidar_ray_cy = fused_extra_gradients.lidar_ray_cy;
        }

        const auto shN = backward_shN_bind(gaussian_model, ctx);
        // MRNF accumulates coverage over the synchronized views, but its entropy
        // gradient must see only the footprint of the view being differentiated.
        core::Tensor view_coverage;
        if (ctx.temporal && densification_rows.weight && fused_extra_gradients.vis_opacity_entropy_reg_weight > 0.0f) {
            const core::CUDAStreamGuard guard(backward_stream);
            view_coverage = core::Tensor::zeros({static_cast<size_t>(n_primitives)}, core::Device::CUDA);
        }
        // Keep foreground-spill opacity gradient in a separate [n_visible] buffer so SignedEvidence
        // observes strictly pure photometric opacity gradients and fused/standalone spill match.
        core::Tensor grad_opacity_spill_buf;
        if (depth_coherence.foreground_spill_weight > 0.0f && ctx.forward_ctx.n_visible > 0) {
            const core::CUDAStreamGuard guard(backward_stream);
            grad_opacity_spill_buf = core::Tensor::zeros(
                {static_cast<size_t>(ctx.forward_ctx.n_visible)}, core::Device::CUDA, core::DataType::Float32);
            depth_coherence.grad_opacity_spill = grad_opacity_spill_buf.ptr<float>();
            fused_adam.grad_opacity_spill = grad_opacity_spill_buf.ptr<float>();
        }
        auto backward_result = fast_lfs::rasterization::backward_raw(
            view_coverage.is_valid() ? view_coverage.ptr<float>() : densification_rows.weight,
            densification_rows.error,
            use_pixel_error_densification ? error_map_2d.ptr<float>() : nullptr,
            grad_image.ptr<float>(),
            background_grad,
            grad_depth_ptr,
            grad_normal_ptr,
            raw_image.ptr<float>(),
            ctx.alpha.ptr<float>(),
            ctx.means.ptr<float>(),
            ctx.raw_scales.ptr<float>(),
            ctx.raw_rotations.ptr<float>(),
            ctx.raw_opacities.ptr<float>(),
            shN.values,
            ctx.w2c_ptr,
            ctx.cam_position_ptr,
            ctx.forward_ctx,
            fused_extra_gradients.grad_w2c,
            fused_extra_gradients.grad_cam_position,
            n_primitives,
            ctx.forward_ctx.n_visible,
            ctx.active_sh_bases,
            ctx.forward_ctx.sh_layout_bases,
            ctx.width,
            ctx.height,
            ctx.focal_x,
            ctx.focal_y,
            ctx.center_x,
            ctx.center_y,
            ctx.mip_filter,
            densification_type,
            &fused_adam,
            shN.bounds,
            shN.n_cells,
            shN.bits,
            fused_extra_gradients.edge_weight_map,
            fused_extra_gradients.edge_score_out,
            variance,
            fused_extra_gradients.post_backward_hook,
            depth_coherence);

        if (backward_result.success) {
            auto sample = fast_lfs::rasterization::phase_memory(ctx.forward_ctx);
            sample.rows = static_cast<size_t>(n_primitives);
            optimizer.phase_memory.record(sample);
        }
        ctx.mark_forward_context_released();
        for (size_t i = 0; i < captured_count; ++i)
            captured_gradients[i]->set_stream(backward_stream);

        if (!backward_result.success) {
            throw std::runtime_error(std::string("Backward failed: ") + backward_result.error_message);
        }
        if (view_coverage.is_valid()) {
            const core::CUDAStreamGuard guard(backward_stream);
            gaussian_model._densification_info.slice(0, 0, 1).squeeze(0).slice(0, 0, n_primitives).add_(view_coverage);
        }
        if (ctx.temporal && !temporal_gradient_scratch) {
            auto& means_grad = optimizer.get_grad(ParamType::Means);
            auto& rotation_grad = optimizer.get_grad(ParamType::Rotation);
            auto& opacity_grad = optimizer.get_grad(ParamType::Opacity);
            accumulate_temporal_gradients(ctx.canonical, *ctx.temporal,
                                          {deformed_grad.means.ptr<float>(), deformed_grad.rotations.ptr<float>(),
                                           deformed_grad.logits.ptr<float>()},
                                          means_grad, rotation_grad, opacity_grad, backward_stream);
        }
        if (fused_adam.enabled && !deferred) {
            optimizer.commit_fastgs_fused_adam(iteration);
        }
    }

    void fast_rasterize_camera_backward(
        FastRasterizeContext& ctx,
        const core::Tensor& grad_image,
        core::SplatData& gaussian_model,
        float* grad_w2c,
        float* grad_cam_position) {
        if (grad_image.ndim() != 3 || grad_image.shape()[0] != 3 ||
            grad_image.shape()[1] != static_cast<size_t>(ctx.height) ||
            grad_image.shape()[2] != static_cast<size_t>(ctx.width)) {
            throw std::runtime_error("FastGS camera backward expects a [3, H, W] image gradient of the render");
        }
        const auto background_grad = background_alpha_gradient(ctx, grad_image);
        const auto shN = backward_shN_bind(gaussian_model, ctx);
        // Enabled with no parameter bound: the kernels form every gradient and apply none.
        fast_lfs::rasterization::FusedAdamSettings frozen;
        frozen.enabled = true;
        auto backward_result = fast_lfs::rasterization::backward_raw(
            nullptr,
            nullptr,
            nullptr,
            grad_image.ptr<float>(),
            background_grad,
            nullptr,
            nullptr,
            ctx.image.ptr<float>(),
            ctx.alpha.ptr<float>(),
            ctx.means.ptr<float>(),
            ctx.raw_scales.ptr<float>(),
            ctx.raw_rotations.ptr<float>(),
            ctx.raw_opacities.ptr<float>(),
            shN.values,
            ctx.w2c_ptr,
            ctx.cam_position_ptr,
            ctx.forward_ctx,
            grad_w2c,
            grad_cam_position,
            checked_dim_to_int(ctx.means.shape()[0], "n_primitives"),
            ctx.forward_ctx.n_visible,
            ctx.active_sh_bases,
            ctx.forward_ctx.sh_layout_bases,
            ctx.width,
            ctx.height,
            ctx.focal_x,
            ctx.focal_y,
            ctx.center_x,
            ctx.center_y,
            ctx.mip_filter,
            DensificationType::None,
            &frozen,
            shN.bounds,
            shN.n_cells,
            shN.bits);
        ctx.mark_forward_context_released();
        if (!backward_result.success) {
            throw std::runtime_error(std::string("Camera backward failed: ") + backward_result.error_message);
        }
    }

    void fast_rasterize_flush_lazy_adam(
        lfs::core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const float dc_reg_weight,
        const float sh_rest_reg_weight,
        cudaStream_t stream,
        const bool sh_rest_band_weighted) {
        if (gaussian_model.size() == 0 || !optimizer.has_unsettled_rows())
            return;
        if (optimizer.has_standalone_lazy_adam()) {
            optimizer.flush_lazy_adam(stream);
            return;
        }

        const cudaStream_t s = stream ? stream : lfs::core::getCurrentCUDAStream();
        const auto optimizer_fused = optimizer.prepare_fastgs_fused_adam(optimizer.fused_step_iteration(), s);
        if (!optimizer_fused.enabled)
            return;

        FastGSFusedExtraGradients extra;
        extra.dc_reg_weight = dc_reg_weight;
        extra.sh_rest_reg_weight = sh_rest_reg_weight;
        extra.sh_rest_band_weighted = sh_rest_band_weighted;
        const auto fused_adam = make_fastgs_fused_adam_settings(optimizer_fused, extra);

        const int active_deg = gaussian_model.get_active_sh_degree();
        const int max_deg = gaussian_model.get_max_sh_degree();
        const int active_sh_bases = (active_deg + 1) * (active_deg + 1);
        const int sh_layout_bases = (max_deg + 1) * (max_deg + 1);

        fast_lfs::rasterization::flush_lazy_adam_raw(
            fused_adam,
            static_cast<int>(gaussian_model.size()),
            active_sh_bases,
            sh_layout_bases,
            s);
        for (auto* const last_step : {&optimizer.lazy_last_step_mutable(), &optimizer.geom_last_step_mutable()})
            if (last_step->is_valid())
                last_step->set_stream(s);
        optimizer.mark_rows_settled();
    }

    bool release_fast_rasterizer_thread_local_caches() noexcept {
        fast_rasterizer_thread_caches.image = {};
        fast_rasterizer_thread_caches.alpha = {};
        fast_rasterizer_thread_caches.depth = {};
        fast_rasterizer_thread_caches.normal = {};
        fast_rasterizer_thread_caches.width = -1;
        fast_rasterizer_thread_caches.height = -1;
        coarse_validity_cache().clear();
        return !fast_rasterizer_thread_caches.image.is_valid() &&
               !fast_rasterizer_thread_caches.alpha.is_valid() &&
               !fast_rasterizer_thread_caches.depth.is_valid() &&
               !fast_rasterizer_thread_caches.normal.is_valid();
    }

    void release_fast_rasterizer_normal_cache() noexcept {
        fast_rasterizer_thread_caches.normal = {};
    }

    namespace {
        // Register the main-thread rasterizer cache release sequence as a
        // process pre-shutdown hook.
        void release_main_thread_fastgs_cuda_caches() noexcept {
            (void)release_fast_rasterizer_thread_local_caches();
        }

        const bool g_fastgs_tls_release_hook_registered = [] {
            lfs::core::register_gpu_pre_shutdown_hook(release_main_thread_fastgs_cuda_caches);
            return true;
        }();
    } // namespace
} // namespace lfs::training
