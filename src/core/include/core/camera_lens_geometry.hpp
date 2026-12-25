/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/camera_distortion_layout.hpp"
#include "core/camera_types.h"
#include "core/distortion_model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <numbers>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace lfs::core {

    enum class CameraLensShape : std::uint8_t {
        Pinhole = 0,
        Orthographic = 1,
        Fisheye = 2,
        Equirectangular = 3,
    };

    inline constexpr std::uint32_t kPinholeLensEdgeCount = 13u;
    inline constexpr std::uint32_t kOrthoLensEdgeCount = 17u;
    inline constexpr std::uint32_t kFisheyeLensRingSegments = 24u;
    inline constexpr std::uint32_t kFisheyeLensMeridianSegments = 5u;
    // 24 outer rim + 24 mid-dome ring + 4 * 5 curved meridians + 4 center-to-rim rays + 5 forward arrow.
    inline constexpr std::uint32_t kFisheyeLensEdgeCount =
        kFisheyeLensRingSegments * 2u + 4u * kFisheyeLensMeridianSegments + 4u + 5u;
    inline constexpr std::uint32_t kEquirectLensRingSegments = 24u;
    inline constexpr std::uint32_t kEquirectLensLatSegments = 16u;
    // 3 great circles (24 each) + 2 +/-45 deg latitude rings (16 each) + 5 forward heading arrow.
    inline constexpr std::uint32_t kEquirectLensEdgeCount =
        kEquirectLensRingSegments * 3u + kEquirectLensLatSegments * 2u + 5u;

    inline constexpr float kFisheyeDomeRadius = 0.75f;
    inline constexpr float kEquirectSphereRadius = 0.55f;
    inline constexpr float kOrthoBoxHalfHeight = 0.45f;
    inline constexpr float kFisheyeMinHalfAngleRad = 0.15f;
    inline constexpr float kFisheyeMaxHalfAngleRad = 2.18166156f; // 125 deg half-FOV (250 deg full FOV).

    inline constexpr float kMinCameraHalfFovRad = std::numbers::pi_v<float> / 180.0f;

    struct CameraLensSpec {
        CameraLensShape shape = CameraLensShape::Pinhole;
        float half_width = 0.5f;
        float half_height = 0.5f;
        float theta_x = 0.0f;
        float theta_y = 0.0f;
        float radius = 1.0f;
    };

    [[nodiscard]] inline CameraLensShape cameraLensShapeForModel(const CameraModelType model) noexcept {
        switch (model) {
        case CameraModelType::ORTHO:
            return CameraLensShape::Orthographic;
        case CameraModelType::FISHEYE:
        case CameraModelType::THIN_PRISM_FISHEYE:
            return CameraLensShape::Fisheye;
        case CameraModelType::EQUIRECTANGULAR:
            return CameraLensShape::Equirectangular;
        case CameraModelType::PINHOLE:
        default:
            return CameraLensShape::Pinhole;
        }
    }

    // The model a camera's current intrinsics follow. Camera::prepare_undistortion() replaces them with a pinhole
    // calibration, while camera_model_type() keeps naming the lens of the source image.
    [[nodiscard]] inline CameraModelType calibratedCameraModel(
        const CameraModelType model,
        const bool undistort_prepared) noexcept {
        return undistort_prepared ? CameraModelType::PINHOLE : model;
    }

    [[nodiscard]] inline CameraModelType cameraModelTypeFromColmapId(
        const int colmap_model_id,
        const bool fallback_fisheye = false) noexcept {
        switch (colmap_model_id) {
        case 10: // THIN_PRISM_FISHEYE
            return CameraModelType::THIN_PRISM_FISHEYE;
        case 5: // OPENCV_FISHEYE
        case 8: // SIMPLE_RADIAL_FISHEYE
        case 9: // RADIAL_FISHEYE
            return CameraModelType::FISHEYE;
        case 17: // EQUIRECTANGULAR
            return CameraModelType::EQUIRECTANGULAR;
        default:
            return fallback_fisheye ? CameraModelType::FISHEYE : CameraModelType::PINHOLE;
        }
    }

    [[nodiscard]] inline std::uint32_t cameraLensEdgeCount(const CameraLensShape shape) noexcept {
        switch (shape) {
        case CameraLensShape::Orthographic:
            return kOrthoLensEdgeCount;
        case CameraLensShape::Fisheye:
            return kFisheyeLensEdgeCount;
        case CameraLensShape::Equirectangular:
            return kEquirectLensEdgeCount;
        case CameraLensShape::Pinhole:
        default:
            return kPinholeLensEdgeCount;
        }
    }

    [[nodiscard]] inline int packCameraDistortionFromTensors(
        const CameraModelType model,
        const Tensor& radial_tensor,
        const Tensor& tangential_tensor,
        std::array<float, 12>& output) {
        std::array<float, 6> radial_buf{};
        std::size_t radial_count = 0;
        if (radial_tensor.is_valid() && radial_tensor.numel() > 0 &&
            radial_tensor.dtype() == DataType::Float32) {
            const Tensor cpu = radial_tensor.device() == Device::CPU
                                   ? radial_tensor.contiguous()
                                   : radial_tensor.cpu().contiguous();
            radial_count = std::min<std::size_t>(cpu.numel(), radial_buf.size());
            std::copy_n(cpu.ptr<float>(), radial_count, radial_buf.begin());
        }

        std::array<float, 6> tangential_buf{};
        std::size_t tangential_count = 0;
        if (tangential_tensor.is_valid() && tangential_tensor.numel() > 0 &&
            tangential_tensor.dtype() == DataType::Float32) {
            const Tensor cpu = tangential_tensor.device() == Device::CPU
                                   ? tangential_tensor.contiguous()
                                   : tangential_tensor.cpu().contiguous();
            tangential_count = std::min<std::size_t>(cpu.numel(), tangential_buf.size());
            std::copy_n(cpu.ptr<float>(), tangential_count, tangential_buf.begin());
        }

        return packCameraDistortion(
            model,
            std::span<const float>(radial_buf.data(), radial_count),
            std::span<const float>(tangential_buf.data(), tangential_count),
            std::span<float, 12>(output));
    }

    [[nodiscard]] inline int packColmapCameraDistortion(
        const int colmap_model_id,
        const std::span<const double> colmap_params,
        std::array<float, 12>& output) {
        output.fill(0.0f);
        if (colmap_model_id == 5 && colmap_params.size() >= 8) {
            // OPENCV_FISHEYE: fx, fy, cx, cy, k1, k2, k3, k4
            for (int i = 0; i < 4; ++i)
                output[i] = static_cast<float>(colmap_params[4 + i]);
            return 4;
        }
        if (colmap_model_id == 10 && colmap_params.size() >= 12) {
            // THIN_PRISM_FISHEYE: fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1
            std::array<float, 4> radial{
                static_cast<float>(colmap_params[4]),
                static_cast<float>(colmap_params[5]),
                static_cast<float>(colmap_params[8]),
                static_cast<float>(colmap_params[9]),
            };
            std::array<float, 4> tangential{
                static_cast<float>(colmap_params[6]),
                static_cast<float>(colmap_params[7]),
                static_cast<float>(colmap_params[10]),
                static_cast<float>(colmap_params[11]),
            };
            return packCameraDistortion(
                CameraModelType::THIN_PRISM_FISHEYE,
                std::span<const float>(radial),
                std::span<const float>(tangential),
                std::span<float, 12>(output));
        }
        if (colmap_model_id == 8 && colmap_params.size() >= 4) {
            // SIMPLE_RADIAL_FISHEYE: f, cx, cy, k
            output[0] = static_cast<float>(colmap_params[3]);
            return 1;
        }
        if (colmap_model_id == 9 && colmap_params.size() >= 5) {
            // RADIAL_FISHEYE: f, cx, cy, k1, k2
            output[0] = static_cast<float>(colmap_params[3]);
            output[1] = static_cast<float>(colmap_params[4]);
            return 2;
        }
        return 0;
    }

    [[nodiscard]] inline std::pair<float, float> computeFisheyeHalfAngles(
        const CameraModelType model,
        const int width,
        const int height,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const float* const dist,
        const int num_dist,
        const float fallback_fov_y = 0.0f,
        const float explicit_theta_max = 0.0f) {
        std::array<float, 4> k{0.0f, 0.0f, 0.0f, 0.0f};
        std::array<double, 12> dist_d{};
        const int count = dist ? std::clamp(num_dist, 0, 12) : 0;
        for (int i = 0; i < count; ++i) {
            if (std::isfinite(dist[i])) {
                dist_d[static_cast<std::size_t>(i)] = static_cast<double>(dist[i]);
                if (i < 4)
                    k[static_cast<std::size_t>(i)] = dist[i];
            }
        }

        const bool has_radial = (k[0] != 0.0f || k[1] != 0.0f || k[2] != 0.0f || k[3] != 0.0f);
        const double radial_limit = has_radial ? fisheye_radial_limit(k.data()) : std::numbers::pi;
        double max_theta = std::min(radial_limit * 0.99, static_cast<double>(kFisheyeMaxHalfAngleRad));
        if (std::isfinite(explicit_theta_max) && explicit_theta_max > kFisheyeMinHalfAngleRad) {
            max_theta = std::min(max_theta, static_cast<double>(explicit_theta_max));
        }
        max_theta = std::max(max_theta, static_cast<double>(kFisheyeMinHalfAngleRad));

        if (width > 0 && height > 0 && std::isfinite(fx) && std::isfinite(fy) && fx > 1e-4f && fy > 1e-4f) {
            const double w_d = static_cast<double>(width);
            const double h_d = static_cast<double>(height);
            const double cx_use = (std::isfinite(cx) && cx > 0.0f && cx < static_cast<float>(width))
                                      ? static_cast<double>(cx)
                                      : 0.5 * w_d;
            const double cy_use = (std::isfinite(cy) && cy > 0.0f && cy < static_cast<float>(height))
                                      ? static_cast<double>(cy)
                                      : 0.5 * h_d;

            const auto solve_axis_reach = [&](const double dir_x, const double dir_y) -> double {
                const auto inside = [&](const double theta) -> bool {
                    double dx = 0.0;
                    double dy = 0.0;
                    detail::project_fisheye_ray(
                        std::sin(theta) * dir_x,
                        std::sin(theta) * dir_y,
                        std::cos(theta),
                        model,
                        dist_d.data(),
                        count,
                        dx,
                        dy);
                    const double u = static_cast<double>(fx) * dx + cx_use;
                    const double v = static_cast<double>(fy) * dy + cy_use;
                    return std::isfinite(u) && std::isfinite(v) &&
                           u >= 0.0 && u <= w_d && v >= 0.0 && v <= h_d;
                };

                if (inside(max_theta))
                    return max_theta;

                double lo = 0.0;
                double hi = max_theta;
                for (int iter = 0; iter < 24; ++iter) {
                    const double mid = 0.5 * (lo + hi);
                    if (inside(mid))
                        lo = mid;
                    else
                        hi = mid;
                }
                return lo;
            };

            const double reach_x = 0.5 * (solve_axis_reach(1.0, 0.0) + solve_axis_reach(-1.0, 0.0));
            const double reach_y = 0.5 * (solve_axis_reach(0.0, 1.0) + solve_axis_reach(0.0, -1.0));
            return {
                static_cast<float>(std::clamp(reach_x, static_cast<double>(kFisheyeMinHalfAngleRad), max_theta)),
                static_cast<float>(std::clamp(reach_y, static_cast<double>(kFisheyeMinHalfAngleRad), max_theta)),
            };
        }

        const float aspect = (width > 0 && height > 0)
                                 ? static_cast<float>(width) / static_cast<float>(height)
                                 : 1.0f;
        const float max_theta_f = static_cast<float>(max_theta);
        const float base_y = (std::isfinite(fallback_fov_y) && fallback_fov_y > 0.0f)
                                 ? fallback_fov_y * 0.5f
                                 : (explicit_theta_max > 0.0f ? explicit_theta_max : 1.05f);
        const float theta_y = std::clamp(base_y, kFisheyeMinHalfAngleRad, max_theta_f);
        const float theta_x = std::clamp(theta_y * aspect, kFisheyeMinHalfAngleRad, max_theta_f);
        return {theta_x, theta_y};
    }

    [[nodiscard]] inline CameraLensSpec computeCameraLensSpec(
        const CameraModelType model,
        const int width,
        const int height,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const float* const dist,
        const int num_dist,
        const float fov_x = 0.0f,
        const float fov_y = 0.0f,
        const float explicit_theta_max = 0.0f) {
        CameraLensSpec spec{};
        spec.shape = cameraLensShapeForModel(model);
        const float aspect = (width > 0 && height > 0)
                                 ? static_cast<float>(width) / static_cast<float>(height)
                                 : 1.0f;

        switch (spec.shape) {
        case CameraLensShape::Equirectangular:
            spec.half_width = kEquirectSphereRadius;
            spec.half_height = kEquirectSphereRadius;
            spec.radius = kEquirectSphereRadius;
            return spec;

        case CameraLensShape::Orthographic: {
            const float half_h = kOrthoBoxHalfHeight;
            const float half_w = std::clamp(half_h * aspect, 0.15f, 1.5f);
            spec.half_width = half_w;
            spec.half_height = half_h;
            spec.radius = 1.0f;
            return spec;
        }

        case CameraLensShape::Fisheye: {
            const auto [tx, ty] = computeFisheyeHalfAngles(
                model, width, height, fx, fy, cx, cy, dist, num_dist, fov_y, explicit_theta_max);
            spec.theta_x = tx;
            spec.theta_y = ty;
            spec.radius = kFisheyeDomeRadius;
            spec.half_width = kFisheyeDomeRadius;
            spec.half_height = kFisheyeDomeRadius;
            return spec;
        }

        case CameraLensShape::Pinhole:
        default: {
            float half_h = 0.5f;
            if (std::isfinite(fov_y) && fov_y > 0.0f && fov_y < std::numbers::pi_v<float>) {
                half_h = std::tan(fov_y * 0.5f);
            } else if (height > 0 && std::isfinite(fy) && fy > 1e-4f) {
                half_h = 0.5f * static_cast<float>(height) / fy;
            }
            float half_w = half_h * aspect;
            if (std::isfinite(fov_x) && fov_x > 0.0f && fov_x < std::numbers::pi_v<float>) {
                half_w = std::tan(fov_x * 0.5f);
            } else if (width > 0 && std::isfinite(fx) && fx > 1e-4f) {
                half_w = 0.5f * static_cast<float>(width) / fx;
            }
            spec.half_width = std::clamp(half_w, 0.05f, 6.0f);
            spec.half_height = std::clamp(half_h, 0.05f, 6.0f);
            spec.radius = 1.0f;
            return spec;
        }
        }
    }

    [[nodiscard]] inline CameraLensSpec computeCameraLensSpec(const Camera& camera) {
        const CameraModelType model = camera.camera_model_type();
        std::array<float, 12> dist{};
        int num_dist = 0;
        if (model == CameraModelType::FISHEYE || model == CameraModelType::THIN_PRISM_FISHEYE) {
            num_dist = packCameraDistortionFromTensors(
                model, camera.radial_distortion(), camera.tangential_distortion(), dist);
        }
        return computeCameraLensSpec(
            model,
            camera.camera_width(),
            camera.camera_height(),
            camera.focal_x(),
            camera.focal_y(),
            camera.center_x(),
            camera.center_y(),
            dist.data(),
            num_dist,
            camera.FoVx(),
            camera.FoVy());
    }

    // Half field of view in radians along the wider image axis, for comparing what cameras see. CameraLensSpec
    // describes a drawn shape instead: it has no angle for a panorama and clamps a pinhole's extent for display.
    // Intrinsics no camera can have give the minimum. An orthographic camera has a pixel density in place of a focal
    // length and is measured as a pinhole.
    [[nodiscard]] inline float computeCameraHalfFov(
        const CameraModelType model,
        const int width,
        const int height,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const float* const dist,
        const int num_dist) {
        if (model == CameraModelType::EQUIRECTANGULAR)
            return std::numbers::pi_v<float>;
        if (width <= 0 || height <= 0 || !std::isfinite(fx) || !std::isfinite(fy) || fx <= 0.0f || fy <= 0.0f)
            return kMinCameraHalfFovRad;

        float half_x = 0.0f;
        float half_y = 0.0f;
        if (cameraLensShapeForModel(model) == CameraLensShape::Fisheye) {
            std::tie(half_x, half_y) =
                computeFisheyeHalfAngles(model, width, height, fx, fy, cx, cy, dist, num_dist);
        } else {
            half_x = std::atan(0.5f * static_cast<float>(width) / fx);
            half_y = std::atan(0.5f * static_cast<float>(height) / fy);
        }
        return std::clamp(std::max(half_x, half_y), kMinCameraHalfFovRad, 0.5f * std::numbers::pi_v<float>);
    }

    [[nodiscard]] inline float computeCameraHalfFov(const Camera& camera) {
        const CameraModelType model =
            calibratedCameraModel(camera.camera_model_type(), camera.is_undistort_prepared());
        std::array<float, 12> dist{};
        int num_dist = 0;
        if (cameraLensShapeForModel(model) == CameraLensShape::Fisheye) {
            num_dist = packCameraDistortionFromTensors(
                model, camera.radial_distortion(), camera.tangential_distortion(), dist);
        }
        return computeCameraHalfFov(
            model,
            camera.camera_width(),
            camera.camera_height(),
            camera.focal_x(),
            camera.focal_y(),
            camera.center_x(),
            camera.center_y(),
            dist.data(),
            num_dist);
    }

    [[nodiscard]] inline glm::mat4 cameraLensModelMatrix(
        const CameraLensSpec& spec,
        const glm::mat4& visualizer_camera_to_world,
        const float scale) {
        if (spec.shape == CameraLensShape::Fisheye || spec.shape == CameraLensShape::Equirectangular) {
            return visualizer_camera_to_world * glm::scale(glm::mat4(1.0f), glm::vec3(scale));
        }
        return visualizer_camera_to_world *
               glm::scale(glm::mat4(1.0f),
                          glm::vec3(spec.half_width * 2.0f * scale,
                                    spec.half_height * 2.0f * scale,
                                    scale));
    }

    [[nodiscard]] inline glm::vec4 cameraLensParamsVec(const CameraLensSpec& spec) noexcept {
        switch (spec.shape) {
        case CameraLensShape::Orthographic:
            return {1.0f, spec.half_width, spec.half_height, 1.0f};
        case CameraLensShape::Fisheye:
            return {2.0f, spec.theta_x, spec.theta_y, spec.radius};
        case CameraLensShape::Equirectangular:
            return {3.0f, 0.0f, 0.0f, spec.radius};
        case CameraLensShape::Pinhole:
        default:
            return {0.0f, spec.half_width, spec.half_height, 1.0f};
        }
    }

    [[nodiscard]] inline float fisheyeRimTheta(
        const float phi,
        const float theta_x,
        const float theta_y) noexcept {
        const float c = std::cos(phi);
        const float s = std::sin(phi);
        const float tx = std::max(theta_x, 1e-4f);
        const float ty = std::max(theta_y, 1e-4f);
        const float inv_r = std::hypot(c / tx, s / ty);
        return std::clamp(1.0f / std::max(inv_r, 1e-4f), 0.05f, kFisheyeMaxHalfAngleRad);
    }

    // Evaluates a point on the fisheye spherical dome in visualizer camera-local coordinates
    // (+X right, +Y up, -Z forward).
    [[nodiscard]] inline glm::vec3 fisheyeDomePointLocal(
        const float radial_fraction,
        const float phi,
        const float theta_x,
        const float theta_y,
        const float radius = kFisheyeDomeRadius) noexcept {
        const float theta = radial_fraction * fisheyeRimTheta(phi, theta_x, theta_y);
        const float st = std::sin(theta);
        return {
            radius * st * std::cos(phi),
            radius * st * std::sin(phi),
            -radius * std::cos(theta),
        };
    }

    // Returns local-space endpoints matching frustum.vert for any shape and edge index.
    // Apply cameraLensModelMatrix(spec, visualizer_camera_to_world, scale) to map to world space.
    [[nodiscard]] inline bool cameraLensEdgeLocal(
        const CameraLensSpec& spec,
        const std::uint32_t edge,
        glm::vec3& a,
        glm::vec3& b,
        bool& is_arrow) noexcept {
        constexpr float kTwoPi = 2.0f * std::numbers::pi_v<float>;
        is_arrow = false;

        switch (spec.shape) {
        case CameraLensShape::Pinhole: {
            static constexpr std::array<glm::vec3, 10> kPts{{
                {-0.5f, -0.5f, -1.0f},
                {0.5f, -0.5f, -1.0f},
                {0.5f, 0.5f, -1.0f},
                {-0.5f, 0.5f, -1.0f},
                {0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, -1.7f},
                {-0.09f, 0.0f, -1.4f},
                {0.09f, 0.0f, -1.4f},
                {0.0f, -0.09f, -1.4f},
                {0.0f, 0.09f, -1.4f},
            }};
            static constexpr std::array<std::pair<int, int>, 13> kEdges{{
                {0, 1},
                {1, 2},
                {2, 3},
                {3, 0},
                {0, 4},
                {1, 4},
                {2, 4},
                {3, 4},
                {4, 5},
                {5, 6},
                {5, 7},
                {5, 8},
                {5, 9},
            }};
            if (edge >= kEdges.size())
                return false;
            a = kPts[static_cast<std::size_t>(kEdges[edge].first)];
            b = kPts[static_cast<std::size_t>(kEdges[edge].second)];
            is_arrow = edge >= 8u;
            return true;
        }

        case CameraLensShape::Orthographic: {
            static constexpr std::array<glm::vec3, 14> kPts{{
                {-0.5f, -0.5f, -1.0f},
                {0.5f, -0.5f, -1.0f},
                {0.5f, 0.5f, -1.0f},
                {-0.5f, 0.5f, -1.0f},
                {-0.5f, -0.5f, 0.0f},
                {0.5f, -0.5f, 0.0f},
                {0.5f, 0.5f, 0.0f},
                {-0.5f, 0.5f, 0.0f},
                {0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, -1.6f},
                {-0.09f, 0.0f, -1.35f},
                {0.09f, 0.0f, -1.35f},
                {0.0f, -0.09f, -1.35f},
                {0.0f, 0.09f, -1.35f},
            }};
            static constexpr std::array<std::pair<int, int>, 17> kEdges{{
                {0, 1},
                {1, 2},
                {2, 3},
                {3, 0},
                {4, 5},
                {5, 6},
                {6, 7},
                {7, 4},
                {0, 4},
                {1, 5},
                {2, 6},
                {3, 7},
                {8, 9},
                {9, 10},
                {9, 11},
                {9, 12},
                {9, 13},
            }};
            if (edge >= kEdges.size())
                return false;
            a = kPts[static_cast<std::size_t>(kEdges[edge].first)];
            b = kPts[static_cast<std::size_t>(kEdges[edge].second)];
            is_arrow = edge >= 12u;
            return true;
        }

        case CameraLensShape::Fisheye: {
            const float r = spec.radius;
            const float tx = spec.theta_x;
            const float ty = spec.theta_y;
            if (edge < kFisheyeLensRingSegments) {
                const float phi0 = static_cast<float>(edge) * (kTwoPi / static_cast<float>(kFisheyeLensRingSegments));
                const float phi1 = static_cast<float>(edge + 1u) * (kTwoPi / static_cast<float>(kFisheyeLensRingSegments));
                a = fisheyeDomePointLocal(1.0f, phi0, tx, ty, r);
                b = fisheyeDomePointLocal(1.0f, phi1, tx, ty, r);
                return true;
            }
            std::uint32_t idx = edge - kFisheyeLensRingSegments;
            if (idx < kFisheyeLensRingSegments) {
                const float phi0 = static_cast<float>(idx) * (kTwoPi / static_cast<float>(kFisheyeLensRingSegments));
                const float phi1 = static_cast<float>(idx + 1u) * (kTwoPi / static_cast<float>(kFisheyeLensRingSegments));
                a = fisheyeDomePointLocal(0.55f, phi0, tx, ty, r);
                b = fisheyeDomePointLocal(0.55f, phi1, tx, ty, r);
                return true;
            }
            idx -= kFisheyeLensRingSegments;
            if (idx < 4u * kFisheyeLensMeridianSegments) {
                const std::uint32_t m = idx / kFisheyeLensMeridianSegments;
                const std::uint32_t seg = idx % kFisheyeLensMeridianSegments;
                const float phi = static_cast<float>(m) * (0.5f * std::numbers::pi_v<float>);
                const float s0 = static_cast<float>(seg) / static_cast<float>(kFisheyeLensMeridianSegments);
                const float s1 = static_cast<float>(seg + 1u) / static_cast<float>(kFisheyeLensMeridianSegments);
                a = fisheyeDomePointLocal(s0, phi, tx, ty, r);
                b = fisheyeDomePointLocal(s1, phi, tx, ty, r);
                return true;
            }
            idx -= 4u * kFisheyeLensMeridianSegments;
            if (idx < 4u) {
                const float phi = (static_cast<float>(idx) + 0.5f) * (0.5f * std::numbers::pi_v<float>);
                a = {0.0f, 0.0f, 0.0f};
                b = fisheyeDomePointLocal(1.0f, phi, tx, ty, r);
                return true;
            }
            idx -= 4u;
            if (idx < 5u) {
                is_arrow = true;
                const glm::vec3 tail{0.0f, 0.0f, -r};
                const glm::vec3 tip{0.0f, 0.0f, -r * 1.55f};
                const float wing_z = -r * 1.32f;
                const float wing_w = r * 0.10f;
                if (idx == 0u) {
                    a = tail;
                    b = tip;
                } else if (idx == 1u) {
                    a = tip;
                    b = {-wing_w, 0.0f, wing_z};
                } else if (idx == 2u) {
                    a = tip;
                    b = {wing_w, 0.0f, wing_z};
                } else if (idx == 3u) {
                    a = tip;
                    b = {0.0f, -wing_w, wing_z};
                } else {
                    a = tip;
                    b = {0.0f, wing_w, wing_z};
                }
                return true;
            }
            return false;
        }

        case CameraLensShape::Equirectangular: {
            const float r = spec.radius;
            if (edge < kEquirectLensRingSegments) {
                const float phi0 = static_cast<float>(edge) * (kTwoPi / static_cast<float>(kEquirectLensRingSegments));
                const float phi1 = static_cast<float>(edge + 1u) * (kTwoPi / static_cast<float>(kEquirectLensRingSegments));
                a = {r * std::sin(phi0), 0.0f, -r * std::cos(phi0)};
                b = {r * std::sin(phi1), 0.0f, -r * std::cos(phi1)};
                return true;
            }
            std::uint32_t idx = edge - kEquirectLensRingSegments;
            if (idx < kEquirectLensRingSegments) {
                const float phi0 = static_cast<float>(idx) * (kTwoPi / static_cast<float>(kEquirectLensRingSegments));
                const float phi1 = static_cast<float>(idx + 1u) * (kTwoPi / static_cast<float>(kEquirectLensRingSegments));
                a = {0.0f, r * std::sin(phi0), -r * std::cos(phi0)};
                b = {0.0f, r * std::sin(phi1), -r * std::cos(phi1)};
                return true;
            }
            idx -= kEquirectLensRingSegments;
            if (idx < kEquirectLensRingSegments) {
                const float phi0 = static_cast<float>(idx) * (kTwoPi / static_cast<float>(kEquirectLensRingSegments));
                const float phi1 = static_cast<float>(idx + 1u) * (kTwoPi / static_cast<float>(kEquirectLensRingSegments));
                a = {r * std::cos(phi0), r * std::sin(phi0), 0.0f};
                b = {r * std::cos(phi1), r * std::sin(phi1), 0.0f};
                return true;
            }
            idx -= kEquirectLensRingSegments;
            if (idx < kEquirectLensLatSegments * 2u) {
                const float sign = idx < kEquirectLensLatSegments ? 1.0f : -1.0f;
                const std::uint32_t seg = idx % kEquirectLensLatSegments;
                const float phi0 = static_cast<float>(seg) * (kTwoPi / static_cast<float>(kEquirectLensLatSegments));
                const float phi1 = static_cast<float>(seg + 1u) * (kTwoPi / static_cast<float>(kEquirectLensLatSegments));
                const float ring_r = r * 0.70710678f;
                const float ring_y = sign * r * 0.70710678f;
                a = {ring_r * std::sin(phi0), ring_y, -ring_r * std::cos(phi0)};
                b = {ring_r * std::sin(phi1), ring_y, -ring_r * std::cos(phi1)};
                return true;
            }
            idx -= kEquirectLensLatSegments * 2u;
            if (idx < 5u) {
                is_arrow = true;
                const glm::vec3 tail{0.0f, 0.0f, -r};
                const glm::vec3 tip{0.0f, 0.0f, -r * 1.55f};
                const float wing_z = -r * 1.32f;
                const float wing_w = r * 0.12f;
                if (idx == 0u) {
                    a = tail;
                    b = tip;
                } else if (idx == 1u) {
                    a = tip;
                    b = {-wing_w, 0.0f, wing_z};
                } else if (idx == 2u) {
                    a = tip;
                    b = {wing_w, 0.0f, wing_z};
                } else if (idx == 3u) {
                    a = tip;
                    b = {0.0f, -wing_w, wing_z};
                } else {
                    a = tip;
                    b = {0.0f, wing_w, wing_z};
                }
                return true;
            }
            return false;
        }
        }
        return false;
    }

    // Returns compact local-space bounding points (in the same local frame as cameraLensModelMatrix).
    [[nodiscard]] inline std::vector<glm::vec3> cameraLensBoundPointsLocal(const CameraLensSpec& spec) {
        std::vector<glm::vec3> points;
        switch (spec.shape) {
        case CameraLensShape::Pinhole:
            points = {
                {-0.5f, -0.5f, -1.0f},
                {0.5f, -0.5f, -1.0f},
                {0.5f, 0.5f, -1.0f},
                {-0.5f, 0.5f, -1.0f},
                {0.0f, 0.0f, 0.0f},
            };
            break;
        case CameraLensShape::Orthographic:
            points = {
                {-0.5f, -0.5f, -1.0f},
                {0.5f, -0.5f, -1.0f},
                {0.5f, 0.5f, -1.0f},
                {-0.5f, 0.5f, -1.0f},
                {-0.5f, -0.5f, 0.0f},
                {0.5f, -0.5f, 0.0f},
                {0.5f, 0.5f, 0.0f},
                {-0.5f, 0.5f, 0.0f},
            };
            break;
        case CameraLensShape::Fisheye: {
            points.reserve(14);
            points.emplace_back(0.0f, 0.0f, 0.0f);
            points.emplace_back(0.0f, 0.0f, -spec.radius);
            constexpr float kStep = 0.25f * std::numbers::pi_v<float>;
            for (int i = 0; i < 8; ++i) {
                points.push_back(fisheyeDomePointLocal(
                    1.0f, static_cast<float>(i) * kStep, spec.theta_x, spec.theta_y, spec.radius));
            }
            for (int i = 0; i < 4; ++i) {
                points.push_back(fisheyeDomePointLocal(
                    0.55f, static_cast<float>(i) * (0.5f * std::numbers::pi_v<float>),
                    spec.theta_x, spec.theta_y, spec.radius));
            }
            break;
        }
        case CameraLensShape::Equirectangular: {
            const float r = spec.radius;
            const float d = r * 0.57735027f;
            points = {
                {r, 0.0f, 0.0f},
                {-r, 0.0f, 0.0f},
                {0.0f, r, 0.0f},
                {0.0f, -r, 0.0f},
                {0.0f, 0.0f, r},
                {0.0f, 0.0f, -r},
                {-d, -d, -d},
                {d, -d, -d},
                {d, d, -d},
                {-d, d, -d},
                {-d, -d, d},
                {d, -d, d},
                {d, d, d},
                {-d, d, d},
            };
            break;
        }
        }
        return points;
    }

} // namespace lfs::core
