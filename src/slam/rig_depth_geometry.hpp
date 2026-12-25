/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>

namespace lfs::slam {

    // Cube-face geometry owned by RigDepthProjector::observe. Tracked face mapping
    // and rectangle admission must call these helpers rather than a second copy.
    inline constexpr int kRigDepthFaceExtent = 512;
    inline constexpr double kRigDepthFaceHalfFovDegrees = 50.0;
    inline constexpr unsigned kRigDepthLensCount = 2;
    inline constexpr unsigned kRigDepthFaceCount = 6;
    inline constexpr double kRigDepthFacePrincipal = 0.5 * (kRigDepthFaceExtent - 1);

    inline double rigDepthFacePrincipal(int extent = kRigDepthFaceExtent) {
        return 0.5 * double(extent - 1);
    }

    inline double rigDepthFaceFocal(int extent = kRigDepthFaceExtent) {
        return 0.5 * double(extent) /
               std::tan(kRigDepthFaceHalfFovDegrees * std::numbers::pi / 180.0);
    }

    inline Eigen::Matrix3d rigDepthFaceRotation(unsigned face) {
        const std::array<Eigen::Vector3d, 6> directions{
            {{0, 0, 1}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, -1}}};
        const auto forward = directions.at(face);
        const Eigen::Vector3d down =
            std::abs(forward.y()) > 0.5 ? Eigen::Vector3d(0, 0, -1) : Eigen::Vector3d(0, 1, 0);
        const Eigen::Vector3d right = down.cross(forward).normalized();
        Eigen::Matrix3d rotation;
        rotation.col(0) = right;
        rotation.col(1) = forward.cross(right);
        rotation.col(2) = forward;
        return rotation;
    }

    // Same rectangle as RigDepthProjector::observe: view-Z > 0 and pixel-centre
    // coordinates inside [0, extent-1].
    inline bool rigDepthAdmitViewPixel(double bx, double by, double bz, double& x, double& y,
                                       int extent = kRigDepthFaceExtent) {
        if (!(bz > 0) || !std::isfinite(bx) || !std::isfinite(by) || !std::isfinite(bz))
            return false;
        const double focal = rigDepthFaceFocal(extent);
        const double principal = rigDepthFacePrincipal(extent);
        x = focal * bx / bz + principal;
        y = focal * by / bz + principal;
        return std::isfinite(x) && std::isfinite(y) && x >= 0 && y >= 0 &&
               x <= double(extent - 1) && y <= double(extent - 1);
    }

    inline Eigen::Vector3d rigDepthSensorToView(unsigned face, const Eigen::Vector3d& sensor_bearing) {
        return rigDepthFaceRotation(face).transpose() * sensor_bearing;
    }

    // One physical measurement maps to at most one cube face: unique maximum view-Z
    // among admitted faces. Ties and empty admission are refusal, not aliasing.
    inline std::optional<unsigned> rigDepthUniqueAdmittedFace(const Eigen::Vector3d& sensor_bearing) {
        if (!sensor_bearing.allFinite())
            return std::nullopt;
        unsigned count = 0;
        unsigned best_face = 0;
        double best_z = 0;
        bool tie = false;
        for (unsigned face = 0; face < kRigDepthFaceCount; ++face) {
            const Eigen::Vector3d view = rigDepthSensorToView(face, sensor_bearing);
            double x = 0, y = 0;
            if (!rigDepthAdmitViewPixel(view.x(), view.y(), view.z(), x, y))
                continue;
            if (count == 0 || view.z() > best_z) {
                best_face = face;
                best_z = view.z();
                tie = false;
            } else if (view.z() == best_z) {
                tie = true;
            }
            ++count;
        }
        if (count == 0 || tie)
            return std::nullopt;
        return best_face;
    }

    inline bool rigDepthViewIdValid(uint64_t pair_index, unsigned lens, unsigned face) {
        return lens < kRigDepthLensCount && face < kRigDepthFaceCount &&
               pair_index <= (uint64_t(std::numeric_limits<uint32_t>::max()) - 12) / 12;
    }

    inline std::optional<uint32_t> rigTryDepthViewId(uint64_t pair_index, unsigned lens, unsigned face) {
        if (!rigDepthViewIdValid(pair_index, lens, face))
            return std::nullopt;
        return uint32_t(pair_index * 12 + lens * 6 + face);
    }

} // namespace lfs::slam
