/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lens_domain.hpp"

#include "core/distortion_model.hpp"
#include "core/native_lens.hpp"
#include "lfs/training/ops/extensions.hpp"
#include "lfs/training/ops/registry.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <format>
#include <string_view>

namespace lfs::training {

    namespace {

        lfs::Error lens_error(const core::Camera& camera, const std::string_view reason) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = std::format("FastGS cannot project camera '{}' through its lens: {}",
                                            camera.image_name(), reason),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        // Lens validity resampled to a scaled render (UInt8). The key holds every input of the mask, so a refined
        // calibration misses instead of reading a stale mask, and all cameras of one calibration share an entry.
        using CoarseValidityCache = CalibrationCache<23, core::Tensor, 64>;

        CoarseValidityCache& coarse_validity_cache() {
            // Released with the rasterizer caches. Never free GPU memory from static destruction.
            static auto* const cache = new CoarseValidityCache{};
            return *cache;
        }

        core::Tensor coarse_lens_validity(const core::Camera& camera, const core::NativeLens& lens, const int height,
                                          const int width) {
            const auto [fx, fy, cx, cy] = camera.get_intrinsics();
            CoarseValidityCache::Key key{std::bit_cast<std::uint32_t>(fx), std::bit_cast<std::uint32_t>(fy),
                                         std::bit_cast<std::uint32_t>(cx), std::bit_cast<std::uint32_t>(cy),
                                         static_cast<std::uint32_t>(camera.image_width()),
                                         static_cast<std::uint32_t>(camera.image_height()),
                                         static_cast<std::uint32_t>(camera.camera_model_type()),
                                         static_cast<std::uint32_t>(lens.num_distortion),
                                         std::bit_cast<std::uint32_t>(lens.domain_limit)};
            for (size_t i = 0; i < 12; ++i)
                key[9 + i] = std::bit_cast<std::uint32_t>(lens.distortion[i]);
            key[21] = static_cast<std::uint32_t>(width);
            key[22] = static_cast<std::uint32_t>(height);

            auto& cache = coarse_validity_cache();
            if (const auto cached = cache.find(key))
                return *cached;
            const core::Tensor validity = native_lens_validity(camera, lens);
            const auto* images = training_ops(core::default_gpu_backend()).training_image;
            if (!validity.is_valid() || !images || !images->downsample)
                return {};
            // The reference is box-averaged over the same footprints, so one invalid camera pixel taints the average.
            // A mask keeps the smallest value of each footprint, which excludes exactly those pixels.
            auto coarse = core::Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width)}, core::Device::GPU,
                                              core::DataType::UInt8);
            images->downsample(validity, coarse, gpu_ops::DownsampleKind::Mask);
            cache.store(key, coarse);
            return coarse;
        }

    } // namespace

    bool renders_through_calibrated_lens(const core::Camera& camera) {
        if (camera.is_undistort_prepared())
            return false;
        const auto model = camera.camera_model_type();
        if (model == core::CameraModelType::FISHEYE || model == core::CameraModelType::THIN_PRISM_FISHEYE)
            return true;
        const auto lens = core::resolve_native_lens(camera);
        return lens && lens->kind == core::ProjectionKind::DistortedPerspective;
    }

    std::expected<core::NativeLens, lfs::Error> resolve_fastgs_lens(const core::Camera& camera) {
        auto lens = core::resolve_native_lens(camera);
        if (!lens)
            return std::unexpected(lens_error(camera, lens.error()));
        return *lens;
    }

    // Bound DistortedPerspective lenses to the camera's unprojected sensor perimeter plus a tight
    // margin so off-screen splats cannot enter the extrapolated OpenCV polynomial blowup zone (where
    // +k2*r^4 / +k3*r^6 inflates the EWA Jacobian 5-10x and stretches off-screen splats across the
    // image) or leak across the shorter axis of non-square sensors (e.g. 16:9). Always uses full
    // camera dimensions so tiled and scaled renders stay invariant.
    core::NativeLens solve_distorted_perspective_render_domain(const core::Camera& camera, core::NativeLens lens) {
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
    core::NativeLens tighten_distorted_perspective_render_domain(const core::Camera& camera, core::NativeLens lens) {
        if (lens.kind != core::ProjectionKind::DistortedPerspective)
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
    gpu_ops::FastNativeLens fast_native_lens(const core::NativeLens& lens) {
        gpu_ops::FastNativeLens out;
        out.kind = static_cast<gpu_ops::FastNativeLens::Kind>(lens.kind);
        out.num_distortion = lens.num_distortion;
        std::copy(std::begin(lens.distortion), std::end(lens.distortion), out.distortion.begin());
        out.domain_limit = lens.domain_limit;
        out.has_prism_or_tangential = lens.has_prism_or_tangential;
        out.render_min_dx = lens.render_min_dx;
        out.render_max_dx = lens.render_max_dx;
        out.render_min_dy = lens.render_min_dy;
        out.render_max_dy = lens.render_max_dy;
        return out;
    }

    core::UndistortParams native_lens_params(const core::Camera& camera, const core::NativeLens& lens) {
        assert(lens.kind != core::ProjectionKind::Pinhole);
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

    core::UndistortParams native_render_lens_params(const core::Camera& camera, const core::NativeLens& lens,
                                                    const RenderTile& tile) {
        auto params = native_lens_params(camera, lens);
        if (tile.full_width <= 0 || tile.full_height <= 0 || params.src_width <= 0 || params.src_height <= 0 ||
            (tile.full_width == params.src_width && tile.full_height == params.src_height))
            return params;
        const float sx = static_cast<float>(tile.full_width) / static_cast<float>(params.src_width);
        const float sy = static_cast<float>(tile.full_height) / static_cast<float>(params.src_height);
        params.src_fx *= sx;
        params.src_fy *= sy;
        params.src_cx *= sx;
        params.src_cy *= sy;
        params.src_width = tile.full_width;
        params.src_height = tile.full_height;
        return params;
    }

    gpu_ops::SkyCamera native_lens_camera(const core::Camera& camera, const core::NativeLens& lens) {
        const auto [fx, fy, cx, cy] = camera.get_intrinsics();
        gpu_ops::SkyCamera view;
        view.intrinsics = {fx, fy, cx, cy};
        view.image = {.h = camera.image_height(), .w = camera.image_width()};
        view.model = camera.camera_model_type();
        std::copy(std::begin(lens.distortion), std::end(lens.distortion), view.distortion.begin());
        view.num_distortion = lens.num_distortion;
        view.radial_limit = lens.domain_limit;
        view.calibrated = true;
        view.native_lens_domain = true;
        return view;
    }

    core::Tensor native_lens_validity(const core::Camera& camera, const core::NativeLens& lens) {
        const auto* ops = training_op_extensions(core::default_gpu_backend()).lens;
        if (!ops || lens.kind == core::ProjectionKind::Pinhole)
            return {};
        return ops->validity(native_lens_camera(camera, lens));
    }

    core::Tensor native_render_validity(const core::Camera& camera, const core::NativeLens& lens,
                                        const RenderTile& tile, const core::DataType dtype) {
        if (lens.kind == core::ProjectionKind::Pinhole)
            return {};
        const bool scaled_render = tile.full_width > 0 && tile.full_height > 0 &&
                                   (tile.full_width != camera.image_width() || tile.full_height != camera.image_height());
        const int full_width = scaled_render ? tile.full_width : camera.image_width();
        const int full_height = scaled_render ? tile.full_height : camera.image_height();
        const int width = tile.width > 0 ? tile.width : full_width;
        const int height = tile.height > 0 ? tile.height : full_height;
        assert(tile.x >= 0 && tile.y >= 0 && tile.x + width <= full_width && tile.y + height <= full_height);
        core::Tensor validity;
        if (scaled_render) {
            validity = coarse_lens_validity(camera, lens, full_height, full_width);
        } else {
            // Training does not return to a coarse stage once it renders at full size.
            coarse_validity_cache().clear();
            validity = native_lens_validity(camera, lens);
        }
        if (!validity.is_valid())
            return {};
        if (tile.x != 0 || tile.y != 0 || width != full_width || height != full_height) {
            validity = validity.slice(0, tile.y, tile.y + height).slice(1, tile.x, tile.x + width);
        }
        if (validity.dtype() != dtype)
            validity = validity.to(dtype);
        if (!validity.is_contiguous())
            validity = validity.contiguous();
        return validity;
    }

    void release_lens_domain_caches() noexcept {
        coarse_validity_cache().clear();
    }

} // namespace lfs::training
