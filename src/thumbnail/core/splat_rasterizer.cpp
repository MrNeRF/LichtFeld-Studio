/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "splat_rasterizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <new>

namespace lfs::thumbnail {

    namespace {

        constexpr double kPi = 3.14159265358979323846;
        constexpr double kFovDegrees = 45.0;
        constexpr double kLowPassVariance = 0.3;
        constexpr float kGaussianCutoffPower = 4.5f; // ~3 sigma
        constexpr float kSaturationTransmittance = 1.0f / 255.0f;
        constexpr float kMinPixelAlpha = 1.0f / 255.0f;
        constexpr float kMaxPixelAlpha = 0.99f;

        void setError(std::string* out_error, const char* msg) noexcept {
            if (out_error != nullptr) {
                try {
                    out_error->assign(msg != nullptr ? msg : "");
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): noexcept error-output helper in zero-dep core
                    out_error->clear();
                }
            }
        }

        struct Vec3d {
            double x = 0.0;
            double y = 0.0;
            double z = 0.0;
        };

        Vec3d operator+(const Vec3d& a, const Vec3d& b) noexcept {
            return {a.x + b.x, a.y + b.y, a.z + b.z};
        }

        Vec3d operator-(const Vec3d& a, const Vec3d& b) noexcept {
            return {a.x - b.x, a.y - b.y, a.z - b.z};
        }

        Vec3d operator*(const Vec3d& a, const double s) noexcept {
            return {a.x * s, a.y * s, a.z * s};
        }

        double dot(const Vec3d& a, const Vec3d& b) noexcept {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }

        Vec3d cross(const Vec3d& a, const Vec3d& b) noexcept {
            return {
                a.y * b.z - a.z * b.y,
                a.z * b.x - a.x * b.z,
                a.x * b.y - a.y * b.x,
            };
        }

        double length(const Vec3d& v) noexcept {
            return std::sqrt(dot(v, v));
        }

        Vec3d normalizeOr(const Vec3d& v, const Vec3d& fallback) noexcept {
            const double len = length(v);
            if (!std::isfinite(len) || len <= 1e-12) {
                return fallback;
            }
            return v * (1.0 / len);
        }

        double percentile(std::vector<double>& values, const double frac) noexcept {
            if (values.empty()) {
                return 0.0;
            }
            const size_t idx = std::min(
                values.size() - 1u,
                static_cast<size_t>(std::lround(frac * static_cast<double>(values.size() - 1u))));
            std::nth_element(values.begin(), values.begin() + static_cast<ptrdiff_t>(idx), values.end());
            return values[idx];
        }

        struct CameraFrame {
            Vec3d pos{};
            // Rows of R_c: camera +X (right), camera +Y (screen down), camera +Z (forward).
            Vec3d right{};
            Vec3d down{};
            Vec3d forward{};
            double fx = 0.0;
            double fy = 0.0;
            double cx = 0.0;
            double cy = 0.0;
            double z_near = 1e-4;
            double scene_radius = 1.0;
            double tan_lim_x = 1.0;
            double tan_lim_y = 1.0;
        };

        struct ProjectedSplat {
            double depth = 0.0;
            uint32_t id = 0;
            float u = 0.0f;
            float v = 0.0f;
            float inv00 = 0.0f;
            float inv01 = 0.0f;
            float inv11 = 0.0f;
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            float opacity = 0.0f;
            uint16_t x0 = 0;
            uint16_t y0 = 0;
            uint16_t x1 = 0;
            uint16_t y1 = 0;
        };

        bool computeAutoCamera(const std::vector<GaussianSplat>& splats,
                               const uint32_t width, const uint32_t height,
                               MemoryBudget& budget, const Deadline& deadline,
                               CameraFrame& out_cam, RasterStatus& out_status) {
            out_status = RasterStatus::Ok;
            const size_t sample_count = std::min<size_t>(splats.size(), kMaxPlyBoundsSamples);
            if (sample_count == 0u) {
                out_status = RasterStatus::EmptyScene;
                return false;
            }

            ScopedMemoryCharge xs_charge;
            std::vector<double> xs;
            ScopedMemoryCharge ys_charge;
            std::vector<double> ys;
            ScopedMemoryCharge zs_charge;
            std::vector<double> zs;
            ScopedMemoryCharge sc_charge;
            std::vector<double> scales;

            const size_t vec_bytes = sample_count * sizeof(double);
            if (!xs_charge.acquire(budget, vec_bytes) ||
                !ys_charge.acquire(budget, vec_bytes) ||
                !zs_charge.acquire(budget, vec_bytes) ||
                !sc_charge.acquire(budget, vec_bytes)) {
                out_status = RasterStatus::OutOfMemory;
                return false;
            }
            try {
                xs.reserve(sample_count);
                ys.reserve(sample_count);
                zs.reserve(sample_count);
                scales.reserve(sample_count);
            } catch (const std::bad_alloc&) {
                out_status = RasterStatus::OutOfMemory;
                return false;
            }

            for (size_t i = 0; i < sample_count; ++i) {
                if ((i & 1023u) == 0u && deadline.expired()) {
                    out_status = RasterStatus::Timeout;
                    return false;
                }
                const size_t idx = (i * splats.size()) / sample_count;
                const auto& s = splats[idx];
                xs.push_back(static_cast<double>(s.x));
                ys.push_back(static_cast<double>(s.y));
                zs.push_back(static_cast<double>(s.z));
                scales.push_back(static_cast<double>(std::max({s.sx, s.sy, s.sz})));
            }

            const double p5_x = percentile(xs, 0.05);
            const double p95_x = percentile(xs, 0.95);
            const double p5_y = percentile(ys, 0.05);
            const double p95_y = percentile(ys, 0.95);
            const double p5_z = percentile(zs, 0.05);
            const double p95_z = percentile(zs, 0.95);
            const double med_scale = percentile(scales, 0.50);

            releaseVectorWithCharge(scales, sc_charge);
            releaseVectorWithCharge(zs, zs_charge);
            releaseVectorWithCharge(ys, ys_charge);
            releaseVectorWithCharge(xs, xs_charge);

            const double extent_floor = std::max(1e-3, std::min(med_scale * 4.0, 1e4));
            const Vec3d target{
                0.5 * (p5_x + p95_x),
                0.5 * (p5_y + p95_y),
                0.5 * (p5_z + p95_z),
            };
            const double hx = std::max(0.5 * (p95_x - p5_x), extent_floor);
            const double hy = std::max(0.5 * (p95_y - p5_y), extent_floor);
            const double hz = std::max(0.5 * (p95_z - p5_z), extent_floor);
            const double radius = std::sqrt(hx * hx + hy * hy + hz * hz);

            // Default -Y up convention with an elevated 3/4 view angle so XY, XZ,
            // and YZ planar scenes are always framed obliquely.
            const Vec3d view_dir = normalizeOr({0.55, -0.35, -0.75}, {0.0, 0.0, -1.0});
            const double half_fov = 0.5 * kFovDegrees * kPi / 180.0;
            const double tan_half = std::tan(half_fov);
            const double sin_half = std::sin(half_fov);
            const double dist = std::max((radius / sin_half) * 1.15, 1e-2);

            out_cam.pos = target + view_dir * dist;
            out_cam.forward = normalizeOr(target - out_cam.pos, {0.0, 0.0, 1.0});

            Vec3d world_up{0.0, -1.0, 0.0};
            if (std::abs(dot(out_cam.forward, world_up)) > 0.99) {
                world_up = {0.0, 0.0, 1.0};
            }
            // Right-handed camera basis: +X right, +Y down (screen Y), +Z forward.
            out_cam.right = normalizeOr(cross(out_cam.forward, world_up), {1.0, 0.0, 0.0});
            out_cam.down = normalizeOr(cross(out_cam.forward, out_cam.right), {0.0, 1.0, 0.0});

            const double min_dim = static_cast<double>(std::min(width, height));
            const double focal = (0.5 * min_dim) / tan_half;
            out_cam.fx = focal;
            out_cam.fy = focal;
            out_cam.cx = 0.5 * static_cast<double>(width);
            out_cam.cy = 0.5 * static_cast<double>(height);
            out_cam.z_near = std::max(dist * 0.01, 1e-4);
            out_cam.scene_radius = radius;
            out_cam.tan_lim_x = 1.3 * (0.5 * static_cast<double>(width) / focal);
            out_cam.tan_lim_y = 1.3 * (0.5 * static_cast<double>(height) / focal);
            return true;
        }

        // Deterministic iterative bottom-up merge sort with periodic cooperative deadline checks.
        bool sortIndicesFrontToBack(const std::vector<ProjectedSplat>& proj,
                                    std::vector<uint32_t>& order,
                                    MemoryBudget& budget,
                                    const Deadline& deadline,
                                    RasterStatus& out_status) {
            out_status = RasterStatus::Ok;
            const size_t n = proj.size();
            if (n <= 1u) {
                return true;
            }

            ScopedMemoryCharge scratch_charge;
            std::vector<uint32_t> scratch;
            if (!scratch_charge.acquire(budget, n * sizeof(uint32_t))) {
                out_status = RasterStatus::OutOfMemory;
                return false;
            }
            try {
                scratch.resize(n);
            } catch (const std::bad_alloc&) {
                out_status = RasterStatus::OutOfMemory;
                return false;
            }

            auto less = [&](const uint32_t ia, const uint32_t ib) noexcept -> bool {
                const auto& a = proj[ia];
                const auto& b = proj[ib];
                if (a.depth != b.depth) {
                    return a.depth < b.depth;
                }
                return a.id < b.id;
            };

            size_t ops = 0;
            for (size_t width = 1u; width < n; width *= 2u) {
                for (size_t left = 0u; left < n; left += 2u * width) {
                    const size_t mid = std::min(left + width, n);
                    const size_t right = std::min(left + 2u * width, n);
                    size_t i = left;
                    size_t j = mid;
                    size_t k = left;
                    while (i < mid && j < right) {
                        if (less(order[i], order[j])) {
                            scratch[k++] = order[i++];
                        } else {
                            scratch[k++] = order[j++];
                        }
                        if ((++ops & 4095u) == 0u && deadline.expired()) {
                            out_status = RasterStatus::Timeout;
                            return false;
                        }
                    }
                    while (i < mid) {
                        scratch[k++] = order[i++];
                    }
                    while (j < right) {
                        scratch[k++] = order[j++];
                    }
                }
                order.swap(scratch);
                if (deadline.expired()) {
                    out_status = RasterStatus::Timeout;
                    return false;
                }
            }

            releaseVectorWithCharge(scratch, scratch_charge);
            return true;
        }

    } // namespace

    RasterStatus rasterizeGaussianSplats(const std::vector<GaussianSplat>& splats,
                                         const uint32_t width,
                                         const uint32_t height,
                                         RgbaImage& out_image,
                                         ScopedMemoryCharge& out_image_charge,
                                         MemoryBudget& budget,
                                         const Deadline& deadline,
                                         std::string* out_error) {
        releaseVectorWithCharge(out_image.rgba, out_image_charge);
        out_image.width = 0u;
        out_image.height = 0u;
        if (out_error != nullptr) {
            out_error->clear();
        }

        if (width == 0u || height == 0u || width > kMaxOutputSide || height > kMaxOutputSide) {
            setError(out_error, "invalid thumbnail raster dimensions");
            return RasterStatus::InvalidParams;
        }
        if (splats.empty()) {
            setError(out_error, "cannot rasterize empty Gaussian splat scene");
            return RasterStatus::EmptyScene;
        }
        if (deadline.expired()) {
            setError(out_error, "splat rasterization timed out");
            return RasterStatus::Timeout;
        }

        CameraFrame cam{};
        RasterStatus status = RasterStatus::Ok;
        if (!computeAutoCamera(splats, width, height, budget, deadline, cam, status)) {
            setError(out_error, status == RasterStatus::Timeout
                                    ? "bounds estimation timed out"
                                    : "failed to compute auto-framing camera");
            return status;
        }

        ScopedMemoryCharge proj_charge;
        std::vector<ProjectedSplat> projected;
        if (!proj_charge.acquire(budget, splats.size() * sizeof(ProjectedSplat))) {
            setError(out_error, "projected splats exceed memory budget");
            return RasterStatus::OutOfMemory;
        }
        try {
            projected.reserve(splats.size());
        } catch (const std::bad_alloc&) {
            setError(out_error, "failed to allocate projected splats");
            return RasterStatus::OutOfMemory;
        }

        const double max_splat_scale = std::min(cam.scene_radius * 4.0, 1e5);
        const double max_radius_px =
            std::clamp(0.35 * static_cast<double>(std::max(width, height)), 8.0, 128.0);
        const double max_total_var = (max_radius_px * max_radius_px) / 9.0;
        const double max_sig_var = std::max(0.0, max_total_var - kLowPassVariance);
        const double dw = static_cast<double>(width);
        const double dh = static_cast<double>(height);

        const double rc00 = cam.right.x;
        const double rc01 = cam.right.y;
        const double rc02 = cam.right.z;
        const double rc10 = cam.down.x;
        const double rc11 = cam.down.y;
        const double rc12 = cam.down.z;
        const double rc20 = cam.forward.x;
        const double rc21 = cam.forward.y;
        const double rc22 = cam.forward.z;

        for (size_t idx = 0; idx < splats.size(); ++idx) {
            if ((idx & 1023u) == 0u && deadline.expired()) {
                setError(out_error, "splat projection timed out");
                return RasterStatus::Timeout;
            }
            const auto& s = splats[idx];
            const Vec3d rel{
                static_cast<double>(s.x) - cam.pos.x,
                static_cast<double>(s.y) - cam.pos.y,
                static_cast<double>(s.z) - cam.pos.z,
            };
            const double xc = dot(cam.right, rel);
            const double yc = dot(cam.down, rel);
            const double zc = dot(cam.forward, rel);
            if (!std::isfinite(xc) || !std::isfinite(yc) || !std::isfinite(zc) || zc <= cam.z_near) {
                continue;
            }

            const double inv_z = 1.0 / zc;
            const double u = cam.cx + cam.fx * xc * inv_z;
            const double v = cam.cy + cam.fy * yc * inv_z;
            if (!std::isfinite(u) || !std::isfinite(v)) {
                continue;
            }

            // Rotation matrix R from WXYZ unit quaternion (computed in double to avoid
            // catastrophic cancellation on extreme anisotropic ratios).
            const double w = static_cast<double>(s.qw);
            const double x = static_cast<double>(s.qx);
            const double y = static_cast<double>(s.qy);
            const double z = static_cast<double>(s.qz);
            const double xx = x * x;
            const double yy = y * y;
            const double zz = z * z;
            const double xy = x * y;
            const double xz = x * z;
            const double yz = y * z;
            const double wx = w * x;
            const double wy = w * y;
            const double wz = w * z;

            const double sx = std::min(static_cast<double>(s.sx), max_splat_scale);
            const double sy = std::min(static_cast<double>(s.sy), max_splat_scale);
            const double sz = std::min(static_cast<double>(s.sz), max_splat_scale);

            // M = R * diag(sx, sy, sz), columns scaled by (sx, sy, sz).
            const double m00 = (1.0 - 2.0 * (yy + zz)) * sx;
            const double m01 = (2.0 * (xy - wz)) * sy;
            const double m02 = (2.0 * (xz + wy)) * sz;
            const double m10 = (2.0 * (xy + wz)) * sx;
            const double m11 = (1.0 - 2.0 * (xx + zz)) * sy;
            const double m12 = (2.0 * (yz - wx)) * sz;
            const double m20 = (2.0 * (xz - wy)) * sx;
            const double m21 = (2.0 * (yz + wx)) * sy;
            const double m22 = (1.0 - 2.0 * (xx + yy)) * sz;

            // T_cam = R_c * M (3x3).
            const double t00 = rc00 * m00 + rc01 * m10 + rc02 * m20;
            const double t01 = rc00 * m01 + rc01 * m11 + rc02 * m21;
            const double t02 = rc00 * m02 + rc01 * m12 + rc02 * m22;
            const double t10 = rc10 * m00 + rc11 * m10 + rc12 * m20;
            const double t11 = rc10 * m01 + rc11 * m11 + rc12 * m21;
            const double t12 = rc10 * m02 + rc11 * m12 + rc12 * m22;
            const double t20 = rc20 * m00 + rc21 * m10 + rc22 * m20;
            const double t21 = rc20 * m01 + rc21 * m11 + rc22 * m21;
            const double t22 = rc20 * m02 + rc21 * m12 + rc22 * m22;

            // Perspective projection Jacobian J (2x3) with clamped tangent angles.
            const double tx = std::clamp(xc * inv_z, -cam.tan_lim_x, cam.tan_lim_x);
            const double ty = std::clamp(yc * inv_z, -cam.tan_lim_y, cam.tan_lim_y);
            const double j00 = cam.fx * inv_z;
            const double j02 = -cam.fx * tx * inv_z;
            const double j11 = cam.fy * inv_z;
            const double j12 = -cam.fy * ty * inv_z;

            // A = J * T_cam (2x3).
            const double a00 = j00 * t00 + j02 * t20;
            const double a01 = j00 * t01 + j02 * t21;
            const double a02 = j00 * t02 + j02 * t22;
            const double a10 = j11 * t10 + j12 * t20;
            const double a11 = j11 * t11 + j12 * t21;
            const double a12 = j11 * t12 + j12 * t22;

            // Signal covariance S = A * A^T (PSD) in double precision. Shrink signal
            // variance BEFORE adding isotropic low-pass variance so both eigenvalues
            // remain strictly >= kLowPassVariance (0.3) even after float32 rounding.
            double sig00 = a00 * a00 + a01 * a01 + a02 * a02;
            double sig01 = a00 * a10 + a01 * a11 + a02 * a12;
            double sig11 = a10 * a10 + a11 * a11 + a12 * a12;
            if (!std::isfinite(sig00) || !std::isfinite(sig01) || !std::isfinite(sig11)) {
                continue;
            }

            const double sig_mid = 0.5 * (sig00 + sig11);
            const double sig_disc = std::hypot(0.5 * (sig00 - sig11), sig01);
            const double sig_lambda_max = sig_mid + sig_disc;
            if (sig_lambda_max > max_sig_var && sig_lambda_max > 0.0) {
                const double shrink = max_sig_var / sig_lambda_max;
                sig00 *= shrink;
                sig01 *= shrink;
                sig11 *= shrink;
            }

            double cov00 = sig00 + kLowPassVariance;
            const double cov01 = sig01;
            double cov11 = sig11 + kLowPassVariance;

            const double cov_mid = 0.5 * (cov00 + cov11);
            const double cov_disc = std::hypot(0.5 * (cov00 - cov11), cov01);
            const double lambda_min = cov_mid - cov_disc;
            if (lambda_min < kLowPassVariance) {
                const double floor_bump = kLowPassVariance - lambda_min;
                cov00 += floor_bump;
                cov11 += floor_bump;
            }

            // Guard against float32 rounding on the stored inverse covariance pulling
            // the effective minimum eigenvalue below 0.3 for high-aspect-ratio splats.
            const double round_margin = std::max(
                1e-6 * std::max(cov00, cov11),
                4.0 * static_cast<double>(std::numeric_limits<float>::epsilon()));
            cov00 += round_margin;
            cov11 += round_margin;

            const double det = cov00 * cov11 - cov01 * cov01;
            if (!std::isfinite(det) || det <= 1e-12) {
                continue;
            }

            // Reject off-screen footprints in double precision BEFORE clamping and int cast
            // so extreme finite projected coordinates never invoke UB.
            const double rx = std::min(
                max_radius_px, std::ceil(3.0 * std::sqrt(std::max(cov00, kLowPassVariance))));
            const double ry = std::min(
                max_radius_px, std::ceil(3.0 * std::sqrt(std::max(cov11, kLowPassVariance))));
            const double min_x = std::floor(u - rx);
            const double max_x = std::ceil(u + rx);
            const double min_y = std::floor(v - ry);
            const double max_y = std::ceil(v + ry);
            if (!std::isfinite(min_x) || !std::isfinite(max_x) ||
                !std::isfinite(min_y) || !std::isfinite(max_y) ||
                max_x <= 0.0 || min_x >= dw || max_y <= 0.0 || min_y >= dh) {
                continue;
            }
            const int ix0 = static_cast<int>(std::clamp(min_x, 0.0, dw));
            const int iy0 = static_cast<int>(std::clamp(min_y, 0.0, dh));
            const int ix1 = static_cast<int>(std::clamp(max_x, 0.0, dw));
            const int iy1 = static_cast<int>(std::clamp(max_y, 0.0, dh));
            if (ix0 >= ix1 || iy0 >= iy1) {
                continue;
            }

            const double inv_det = 1.0 / det;
            ProjectedSplat ps{};
            ps.depth = zc;
            ps.id = static_cast<uint32_t>(idx);
            ps.u = static_cast<float>(u);
            ps.v = static_cast<float>(v);
            ps.inv00 = static_cast<float>(cov11 * inv_det);
            ps.inv01 = static_cast<float>(-cov01 * inv_det);
            ps.inv11 = static_cast<float>(cov00 * inv_det);
            ps.r = s.r;
            ps.g = s.g;
            ps.b = s.b;
            ps.opacity = s.opacity;
            ps.x0 = static_cast<uint16_t>(ix0);
            ps.y0 = static_cast<uint16_t>(iy0);
            ps.x1 = static_cast<uint16_t>(ix1);
            ps.y1 = static_cast<uint16_t>(iy1);
            projected.push_back(ps);
        }

        if (projected.empty()) {
            setError(out_error, "no Gaussian splats projected into thumbnail frame");
            return RasterStatus::EmptyScene;
        }

        ScopedMemoryCharge order_charge;
        std::vector<uint32_t> order;
        if (!order_charge.acquire(budget, projected.size() * sizeof(uint32_t))) {
            setError(out_error, "sort order buffer exceeds memory budget");
            return RasterStatus::OutOfMemory;
        }
        try {
            order.resize(projected.size());
        } catch (const std::bad_alloc&) {
            setError(out_error, "failed to allocate sort order buffer");
            return RasterStatus::OutOfMemory;
        }
        for (size_t i = 0; i < projected.size(); ++i) {
            order[i] = static_cast<uint32_t>(i);
        }
        if (!sortIndicesFrontToBack(projected, order, budget, deadline, status)) {
            setError(out_error, status == RasterStatus::Timeout
                                    ? "depth sort timed out"
                                    : "depth sort exceeded memory budget");
            return status;
        }

        // Allocate RGBA float framebuffer: (acc_r, acc_g, acc_b, transmittance T).
        const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        ScopedMemoryCharge fb_charge;
        std::vector<float> fb;
        if (!fb_charge.acquire(budget, num_pixels * 4u * sizeof(float))) {
            setError(out_error, "framebuffer exceeds memory budget");
            return RasterStatus::OutOfMemory;
        }
        try {
            fb.resize(num_pixels * 4u, 0.0f);
        } catch (const std::bad_alloc&) {
            setError(out_error, "failed to allocate framebuffer");
            return RasterStatus::OutOfMemory;
        }
        for (size_t i = 0; i < num_pixels; ++i) {
            if ((i & 16383u) == 0u && deadline.expired()) {
                setError(out_error, "framebuffer initialization timed out");
                return RasterStatus::Timeout;
            }
            fb[i * 4u + 3u] = 1.0f; // initial transmittance T = 1
        }

        // Front-to-back alpha compositing with early saturation (T < 1/255).
        bool any_contribution = false;
        for (size_t k = 0; k < order.size(); ++k) {
            if ((k & 255u) == 0u && deadline.expired()) {
                setError(out_error, "splat rasterization timed out");
                return RasterStatus::Timeout;
            }
            const auto& ps = projected[order[k]];
            const int x0 = ps.x0;
            const int y0 = ps.y0;
            const int x1 = ps.x1;
            const int y1 = ps.y1;
            const bool large_footprint = (y1 - y0) >= 32;

            for (int py = y0; py < y1; ++py) {
                if (large_footprint && ((py - y0) & 15) == 0 && deadline.expired()) {
                    setError(out_error, "splat rasterization timed out");
                    return RasterStatus::Timeout;
                }
                const float dy = (static_cast<float>(py) + 0.5f) - ps.v;
                const float row_base_power = 0.5f * ps.inv11 * dy * dy;
                const float row_cross = ps.inv01 * dy;
                float* row_fb = fb.data() + static_cast<size_t>(py) * width * 4u;

                for (int px = x0; px < x1; ++px) {
                    float* pix = row_fb + static_cast<size_t>(px) * 4u;
                    const float T = pix[3];
                    if (T < kSaturationTransmittance) {
                        continue;
                    }
                    const float dx = (static_cast<float>(px) + 0.5f) - ps.u;
                    const float power = row_base_power + dx * (0.5f * ps.inv00 * dx + row_cross);
                    if (power > kGaussianCutoffPower) {
                        continue;
                    }
                    const float alpha = std::min(kMaxPixelAlpha, ps.opacity * std::exp(-std::max(0.0f, power)));
                    if (alpha < kMinPixelAlpha) {
                        continue;
                    }
                    const float weight = T * alpha;
                    pix[0] += weight * ps.r;
                    pix[1] += weight * ps.g;
                    pix[2] += weight * ps.b;
                    pix[3] = T * (1.0f - alpha);
                    any_contribution = true;
                }
            }
        }

        // Release sort and projection arrays BEFORE allocating final RGBA8 output.
        releaseVectorWithCharge(order, order_charge);
        releaseVectorWithCharge(projected, proj_charge);

        if (!any_contribution) {
            releaseVectorWithCharge(fb, fb_charge);
            setError(out_error, "no visible Gaussian splat contributions in thumbnail frame");
            return RasterStatus::EmptyScene;
        }
        if (deadline.expired()) {
            releaseVectorWithCharge(fb, fb_charge);
            setError(out_error, "splat rasterization timed out");
            return RasterStatus::Timeout;
        }

        if (!out_image_charge.acquire(budget, num_pixels * 4u)) {
            setError(out_error, "output RGBA image exceeds memory budget");
            return RasterStatus::OutOfMemory;
        }
        try {
            out_image.width = width;
            out_image.height = height;
            out_image.rgba.resize(num_pixels * 4u);
        } catch (const std::bad_alloc&) {
            releaseVectorWithCharge(out_image.rgba, out_image_charge);
            out_image.width = 0u;
            out_image.height = 0u;
            setError(out_error, "failed to allocate output RGBA image");
            return RasterStatus::OutOfMemory;
        }

        // Composite over subtle dark studio vertical gradient (#1d222b -> #11141a).
        constexpr float kBgTopR = 29.0f / 255.0f;
        constexpr float kBgTopG = 34.0f / 255.0f;
        constexpr float kBgTopB = 43.0f / 255.0f;
        constexpr float kBgBotR = 17.0f / 255.0f;
        constexpr float kBgBotG = 20.0f / 255.0f;
        constexpr float kBgBotB = 26.0f / 255.0f;
        const float inv_h = (height > 1u) ? (1.0f / static_cast<float>(height - 1u)) : 0.0f;

        auto toU8 = [](const float v) noexcept -> uint8_t {
            return static_cast<uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
        };

        for (uint32_t py = 0; py < height; ++py) {
            if ((py & 31u) == 0u && deadline.expired()) {
                releaseVectorWithCharge(out_image.rgba, out_image_charge);
                out_image.width = 0u;
                out_image.height = 0u;
                setError(out_error, "thumbnail output compositing timed out");
                return RasterStatus::Timeout;
            }
            const float t = static_cast<float>(py) * inv_h;
            const float bg_r = kBgTopR + (kBgBotR - kBgTopR) * t;
            const float bg_g = kBgTopG + (kBgBotG - kBgTopG) * t;
            const float bg_b = kBgTopB + (kBgBotB - kBgTopB) * t;
            const float* src_row = fb.data() + static_cast<size_t>(py) * width * 4u;
            uint8_t* dst_row = out_image.rgba.data() + static_cast<size_t>(py) * width * 4u;

            for (uint32_t px = 0; px < width; ++px) {
                const float* p = src_row + static_cast<size_t>(px) * 4u;
                uint8_t* d = dst_row + static_cast<size_t>(px) * 4u;
                const float T = p[3];
                d[0] = toU8(p[0] + T * bg_r);
                d[1] = toU8(p[1] + T * bg_g);
                d[2] = toU8(p[2] + T * bg_b);
                d[3] = 255u;
            }
        }

        releaseVectorWithCharge(fb, fb_charge);
        if (deadline.expired()) {
            releaseVectorWithCharge(out_image.rgba, out_image_charge);
            out_image.width = 0u;
            out_image.height = 0u;
            setError(out_error, "splat rasterization timed out");
            return RasterStatus::Timeout;
        }
        return RasterStatus::Ok;
    }

    RasterStatus rasterizeGaussianSplats(const std::vector<GaussianSplat>& splats,
                                         const uint32_t width,
                                         const uint32_t height,
                                         RgbaImage& out_image,
                                         MemoryBudget& budget,
                                         const Deadline& deadline,
                                         std::string* out_error) {
        ScopedMemoryCharge local_out_charge;
        return rasterizeGaussianSplats(splats, width, height, out_image, local_out_charge,
                                       budget, deadline, out_error);
    }

} // namespace lfs::thumbnail
