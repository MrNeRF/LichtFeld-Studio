/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/camera_distortion_layout.hpp"
#include "core/camera_types.h"
#include "core/distortion_model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <map>
#include <mutex>
#include <span>
#include <string_view>
#include <utility>

// The lenses FastGS projects without undistorting their images. One resolver serves the rasterizer that projects
// them and the GUI that decides whether a scene needs undistortion, so the two cannot disagree.
namespace lfs::core {

    namespace detail {
        // A perspective lens that never folds stops at tan(89.4 degrees), where float projections still stay finite.
        inline constexpr double kPerspectiveRadiusCap = 100.0;

        // The smallest scan value below limit at which determinant(value, cos_az, sin_az) of a lens stops being
        // positive, where it starts folding rays back over rays it already holds. Unlike the radial fold this is
        // sampled: 180 azimuths, 1024 values each and the fold found so far, the first non-positive sample refined
        // by bisection. A fold narrower than the grid can be missed; the device keeps rejecting every point whose own
        // det J_D is not positive.
        template <typename Determinant>
        double sampled_lens_fold(const Determinant& determinant, const double limit) {
            constexpr double pi = 3.14159265358979323846;
            constexpr int azimuths = 180;
            constexpr int steps = 1024;
            double fold = limit;
            for (int a = 0; a < azimuths; ++a) {
                const double azimuth = 2.0 * pi * a / azimuths;
                const double cos_az = std::cos(azimuth), sin_az = std::sin(azimuth);
                for (int i = 1; i <= steps; ++i) {
                    double hi = std::min(limit * i / steps, fold);
                    if (determinant(hi, cos_az, sin_az) > 0.0) {
                        if (hi < fold)
                            continue;
                        break;
                    }
                    double lo = limit * (i - 1) / steps;
                    for (int j = 0; j < 64; ++j) {
                        const double mid = 0.5 * (lo + hi);
                        (determinant(mid, cos_az, sin_az) > 0.0 ? lo : hi) = mid;
                    }
                    fold = lo;
                    break;
                }
            }
            return fold;
        }

        // First fold of a packed native lens: in radians off the axis for a fisheye, the exact radial fold and, with
        // prism terms, the sampled azimuthal Jacobian fold below it; in radius of (x / z, y / z) for a distorted
        // perspective, the exact fold at every azimuth of perspective_lens_limit. Cached per calibration so renders
        // never repeat the solve.
        inline double native_lens_fold(const ProjectionKind kind, const std::array<float, 12>& k, const bool tangential) {
            static std::mutex mutex;
            static std::map<std::pair<ProjectionKind, std::array<float, 12>>, double> folds;
            const std::pair key{kind, k};
            {
                const std::lock_guard lock(mutex);
                if (const auto it = folds.find(key); it != folds.end())
                    return it->second;
            }
            std::array<double, 12> kd{};
            std::copy(k.begin(), k.end(), kd.begin());
            double fold;
            if (kind == ProjectionKind::Fisheye) {
                fold = fisheye_radial_limit(k.data());
                if (tangential)
                    fold = sampled_lens_fold(
                        [&kd](const double theta, const double cos_az, const double sin_az) {
                            double xx, xy, yx, yy;
                            thin_prism_fisheye_jacobian(kd.data(), theta * cos_az, theta * sin_az, xx, xy, yx, yy);
                            return xx * yy - xy * yx;
                        },
                        fold);
            } else {
                fold = perspective_lens_limit(k.data(), kPerspectiveRadiusCap);
            }
            const std::lock_guard lock(mutex);
            return folds.try_emplace(key, fold).first->second;
        }

        // Host copy of a camera's coefficient tensor; false when it is not a float vector of at most max entries.
        inline bool coefficient_values(const Tensor& tensor, const std::size_t max, std::array<float, 8>& values,
                                       std::size_t& count) {
            values.fill(0.0f);
            count = 0;
            if (!tensor.is_valid() || tensor.numel() == 0)
                return true;
            if (tensor.dtype() != DataType::Float32 || tensor.ndim() != 1 || tensor.numel() > max)
                return false;
            const auto host = (tensor.device() == Device::CPU ? tensor : tensor.cpu()).contiguous();
            count = host.numel();
            std::copy_n(host.ptr<float>(), count, values.begin());
            return true;
        }

        // Finite positive focal lengths, a finite principal point and a nonempty image.
        inline bool valid_intrinsics(const Camera& camera) {
            const auto [fx, fy, cx, cy] = camera.get_intrinsics();
            return std::isfinite(fx) && fx > 0.0f && std::isfinite(fy) && fy > 0.0f && std::isfinite(cx) &&
                   std::isfinite(cy) && camera.image_width() > 0 && camera.image_height() > 0;
        }

        inline bool finite_values(const std::span<const float> values) {
            return std::ranges::all_of(values, [](const float v) { return std::isfinite(v); });
        }
    } // namespace detail

    // The lens FastGS projects the camera through, or why it cannot. Every camera needs finite positive focal lengths,
    // a finite principal point and a nonempty image. An undistorted image, or a pinhole whose coefficients are all
    // zero in a layout undistortion takes, projects as a plain Pinhole. A pinhole with COLMAP SIMPLE_RADIAL, RADIAL,
    // OPENCV or FULL_OPENCV coefficients (k1 k2 k3 or k1..k6, and none or both of p1 p2) is a DistortedPerspective, a
    // fisheye or thin-prism fisheye a Fisheye. Equirectangular and orthographic cameras, coefficients that are no float
    // vector in a layout undistortion takes, non-finite calibrations and lenses folding at their axis are not projected.
    inline std::expected<NativeLens, std::string_view> resolve_native_lens(const Camera& camera) {
        NativeLens lens;
        const auto model = camera.camera_model_type();
        const bool prepared = camera.is_undistort_prepared();
        if (!prepared && model != CameraModelType::PINHOLE && model != CameraModelType::FISHEYE &&
            model != CameraModelType::THIN_PRISM_FISHEYE)
            return std::unexpected("FastGS projects pinhole, fisheye and thin-prism fisheye cameras only; undistort "
                                   "it or render it with GUT");
        if (!detail::valid_intrinsics(camera))
            return std::unexpected("its intrinsics need finite positive focal lengths, a finite principal point and a "
                                   "nonempty image");
        if (prepared)
            return lens;
        std::array<float, 8> radial{}, tangential{};
        std::size_t radial_count = 0, tangential_count = 0;
        std::array<float, 12> k{};
        if (model == CameraModelType::PINHOLE) {
            if (!detail::coefficient_values(camera.radial_distortion(), radial.size(), radial, radial_count) ||
                !detail::coefficient_values(camera.tangential_distortion(), tangential.size(), tangential,
                                            tangential_count) ||
                undistortion_layout_error(model, std::span<const float>(radial.data(), radial_count),
                                          std::span<const float>(tangential.data(), tangential_count)))
                return std::unexpected(
                    "its pinhole lens needs float OpenCV coefficients, k1 k2 k3 or k1..k6 and none or both of p1 p2; "
                    "undistort it or render it with GUT");
            const auto zero = [](const float v) { return v == 0.0f; };
            if (std::ranges::all_of(radial, zero) && std::ranges::all_of(tangential, zero))
                return lens;
            lens.kind = ProjectionKind::DistortedPerspective;
            std::copy_n(radial.begin(), 6, k.begin());
            std::copy_n(tangential.begin(), 2, k.begin() + 6);
            lens.num_distortion = 8;
            lens.has_prism_or_tangential = k[6] != 0.0f || k[7] != 0.0f;
        } else {
            const bool thin_prism = model == CameraModelType::THIN_PRISM_FISHEYE;
            if (!detail::coefficient_values(camera.radial_distortion(), 4, radial, radial_count))
                return std::unexpected("it needs at most four float radial coefficients (k1 k2 k3 k4)");
            if (!detail::coefficient_values(camera.tangential_distortion(), thin_prism ? 6 : 8, tangential,
                                            tangential_count))
                return std::unexpected(
                    "it needs at most six float tangential and prism coefficients (p1 p2 sx1 sy1 sx2 sy2)");
            if (!thin_prism && std::ranges::any_of(tangential, [](const float v) { return v != 0.0f; }))
                return std::unexpected("an OpenCV fisheye lens has no tangential coefficients");
            lens.kind = ProjectionKind::Fisheye;
            lens.num_distortion = packCameraDistortion(model, std::span<const float>(radial.data(), radial_count),
                                                       std::span<const float>(tangential.data(), tangential_count),
                                                       std::span<float, 12>(k));
            lens.has_prism_or_tangential = std::any_of(k.begin() + 4, k.end(), [](const float v) { return v != 0.0f; });
        }
        if (!detail::finite_values(k))
            return std::unexpected("its calibration is not finite");
        std::copy(k.begin(), k.end(), lens.distortion);

        // The physical lens domain only: whether a splat inside it reaches the image is decided by its covariance
        // footprint, since tangential and prism terms can carry rays past any radial corner bound back onto the
        // sensor.
        double limit = detail::native_lens_fold(lens.kind, k, lens.has_prism_or_tangential);
        if (lens.kind == ProjectionKind::Fisheye)
            limit = std::min(limit, 0.999 * 3.14159265358979323846);
        lens.domain_limit = static_cast<float>(limit);
        if (static_cast<double>(lens.domain_limit) > limit)
            lens.domain_limit = std::nextafter(lens.domain_limit, 0.0f);
        if (!(lens.domain_limit > 0.0f))
            return std::unexpected("its distortion folds at the optical axis");
        return lens;
    }

    // Whether FastGS renders the camera as it is, without undistorting its images.
    inline bool fastgs_projects_natively(const Camera& camera) { return resolve_native_lens(camera).has_value(); }

    // Whether Undistort can turn the camera into pinhole views: an equirectangular panorama, or a pinhole, fisheye or
    // thin-prism fisheye with the intrinsics resolve_native_lens asks for and finite float coefficient vectors in a
    // layout undistortion takes.
    inline bool undistortion_supports(const Camera& camera) {
        const auto model = camera.camera_model_type();
        if (model == CameraModelType::EQUIRECTANGULAR)
            return true;
        if (model != CameraModelType::PINHOLE && model != CameraModelType::FISHEYE &&
            model != CameraModelType::THIN_PRISM_FISHEYE)
            return false;
        std::array<float, 8> radial{}, tangential{};
        std::size_t radial_count = 0, tangential_count = 0;
        return detail::valid_intrinsics(camera) &&
               detail::coefficient_values(camera.radial_distortion(), radial.size(), radial, radial_count) &&
               detail::coefficient_values(camera.tangential_distortion(), tangential.size(), tangential,
                                          tangential_count) &&
               detail::finite_values(radial) && detail::finite_values(tangential) &&
               !undistortion_layout_error(model, std::span<const float>(radial.data(), radial_count),
                                          std::span<const float>(tangential.data(), tangential_count));
    }

} // namespace lfs::core
