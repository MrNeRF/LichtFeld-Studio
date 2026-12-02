/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "rig_camera.hpp"
#include "rig_depth_geometry.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace lfs::slam {

    inline uint64_t rigTimestampBits(double timestamp) {
        uint64_t bits = 0;
        static_assert(sizeof(double) == sizeof(uint64_t), "timestamp identity packs a double");
        std::memcpy(&bits, &timestamp, sizeof(bits));
        return bits;
    }

    // Exact source-clock identity. A collision is refusal, never a nearest-time pick.
    struct RigExactExposureIndex {
        void add(double timestamp, uint64_t pair_index) {
            const uint64_t bits = rigTimestampBits(timestamp);
            const auto found = pair_by_bits.find(bits);
            if (found == pair_by_bits.end()) {
                pair_by_bits.emplace(bits, pair_index);
                return;
            }
            if (found->second != pair_index)
                ambiguous_bits.insert(bits);
        }
        bool ambiguous(double timestamp) const { return ambiguous_bits.contains(rigTimestampBits(timestamp)); }
        std::optional<uint64_t> pair_index(double timestamp) const {
            const uint64_t bits = rigTimestampBits(timestamp);
            if (ambiguous_bits.contains(bits))
                return std::nullopt;
            const auto found = pair_by_bits.find(bits);
            if (found == pair_by_bits.end())
                return std::nullopt;
            return found->second;
        }
        std::unordered_map<uint64_t, uint64_t> pair_by_bits;
        std::unordered_set<uint64_t> ambiguous_bits;
    };

    struct RigMappedDepthEndpoint {
        uint64_t pair_index = 0;
        unsigned lens = 0;
        unsigned face = 0;
        uint32_t depth_view_id = 0;
    };

    inline std::optional<unsigned> rigUniqueDepthFace(double sx, double sy, double sz) {
        return rigDepthUniqueAdmittedFace(Eigen::Vector3d(sx, sy, sz));
    }

    inline std::optional<RigMappedDepthEndpoint> rigMapMeasuredDepthEndpoint(uint64_t pair_index, unsigned lens, double sx,
                                                                             double sy, double sz) {
        const auto face = rigDepthUniqueAdmittedFace(Eigen::Vector3d(sx, sy, sz));
        if (!face)
            return std::nullopt;
        const auto id = rigTryDepthViewId(pair_index, lens, *face);
        if (!id)
            return std::nullopt;
        return RigMappedDepthEndpoint{pair_index, lens, *face, *id};
    }

    inline std::optional<uint32_t> rigMeasuredDepthViewId(uint64_t pair_index, unsigned lens, double sx, double sy,
                                                          double sz) {
        const auto mapped = rigMapMeasuredDepthEndpoint(pair_index, lens, sx, sy, sz);
        if (!mapped)
            return std::nullopt;
        return mapped->depth_view_id;
    }

    // Matches RigDepthProjector::observe physical_observation_ids packing.
    inline uint64_t rigPhysicalObservationId(uint64_t pair_index, unsigned lens, uint32_t physical_keypoint_index) {
        return ((pair_index * 2 + lens) << 32) | (uint64_t(physical_keypoint_index) + 1);
    }

    // rigMap writes the primary atlas row i as depth keypoint 2*i.
    inline std::optional<uint32_t> rigDepthPrimaryKeypointIndex(uint32_t slam_keypoint) {
        if (slam_keypoint > (UINT32_MAX / 2))
            return std::nullopt;
        return slam_keypoint * 2;
    }

    // Original observed endpoint: both the stored keypoint index and the physical
    // pixel id must match a row. A physical-only hit with a different keypoint is
    // substitution and is refused.
    inline bool rigViewHoldsMeasuredEndpoint(std::span<const uint32_t> keypoint_indices,
                                             std::span<const uint64_t> physical_observation_ids, uint32_t keypoint_index,
                                             uint64_t physical_observation_id) {
        if (keypoint_indices.size() != physical_observation_ids.size() || !physical_observation_id)
            return false;
        for (size_t i = 0; i < keypoint_indices.size(); ++i) {
            if (keypoint_indices[i] == keypoint_index && physical_observation_ids[i] == physical_observation_id)
                return true;
        }
        return false;
    }

    // Delayed mapping associations must land on the same unique-face view as
    // provenance. A different pair_index is another exposure and is refused.
    inline bool rigDelayedAnchorMatchesView(uint64_t pair_index, unsigned lens, const Eigen::Vector3d& sensor_bearing,
                                            uint32_t view_id) {
        const auto mapped = rigMapMeasuredDepthEndpoint(pair_index, lens, sensor_bearing.x(), sensor_bearing.y(),
                                                        sensor_bearing.z());
        return mapped.has_value() && mapped->pair_index == pair_index && mapped->depth_view_id == view_id;
    }

    // Same 4-neighbor test as RigDepthProjector::rectify. Empty or undersized masks
    // refuse the candidate; they do not bypass exposure rejection.
    inline bool rigDelayedAnchorPassesExposureMask(const Eigen::Vector3d& view_bearing, std::span<const uint8_t> mask,
                                                   int extent) {
        if (extent <= 0 || mask.size() != size_t(extent) * size_t(extent))
            return false;
        double x = 0, y = 0;
        if (!rigDepthAdmitViewPixel(view_bearing.x(), view_bearing.y(), view_bearing.z(), x, y, extent))
            return false;
        const int x0 = int(std::floor(x)), x1 = int(std::ceil(x));
        const int y0 = int(std::floor(y)), y1 = int(std::ceil(y));
        if (x0 < 0 || y0 < 0 || x1 >= extent || y1 >= extent)
            return false;
        const int stride = extent;
        return mask[size_t(y0) * size_t(stride) + size_t(x0)] && mask[size_t(y0) * size_t(stride) + size_t(x1)] &&
               mask[size_t(y1) * size_t(stride) + size_t(x0)] && mask[size_t(y1) * size_t(stride) + size_t(x1)];
    }

    inline uint8_t rigPhysicalOriginRank(uint8_t origin) {
        if (origin == 0)
            return 0; // Sequential
        if (origin == 1)
            return 1; // Loop
        if (origin == 3)
            return 2; // LocalGeometry
        return 3;
    }

    // Deterministic keeper among true physical-pixel alias duplicates of one pair.
    // Sequential outranks Loop outranks LocalGeometry, then smaller observation_id.
    inline bool rigPreferPhysicalAlias(uint8_t origin_keep, uint64_t observation_keep, uint8_t origin_candidate,
                                       uint64_t observation_candidate) {
        const auto rank_keep = rigPhysicalOriginRank(origin_keep);
        const auto rank_candidate = rigPhysicalOriginRank(origin_candidate);
        if (rank_candidate != rank_keep)
            return rank_candidate < rank_keep;
        return observation_candidate < observation_keep;
    }

    inline uint64_t rigPhysicalPairKeyLo(uint64_t physical_a, uint64_t physical_b) {
        return std::min(physical_a, physical_b);
    }
    inline uint64_t rigPhysicalPairKeyHi(uint64_t physical_a, uint64_t physical_b) {
        return std::max(physical_a, physical_b);
    }

    struct RigPhysicalPairHashKey {
        uint64_t lo = 0, hi = 0;
        bool operator==(const RigPhysicalPairHashKey&) const = default;
    };
    struct RigPhysicalPairHash {
        size_t operator()(const RigPhysicalPairHashKey& key) const noexcept {
            size_t h = std::hash<uint64_t>{}(key.lo);
            h ^= std::hash<uint64_t>{}(key.hi) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };

    // Calibrated d(cube_face_pixel)/d(raw_sensor_pixel) through unproject and the
    // shared face admission. Default step matches the monocular 0.5 px probe.
    inline std::optional<Eigen::Matrix2d> rigRawToCubeJacobian(const rig::LensCalibration& calibration,
                                                               const rig::ImageAffine& image, rig::InverseBranch branch,
                                                               const Eigen::Vector2d& sensor_pixel, unsigned face,
                                                               double step = 0.5) {
        if (!(step > 0) || !sensor_pixel.allFinite() || face >= kRigDepthFaceCount)
            return std::nullopt;
        const auto project_face = [&](const Eigen::Vector2d& pixel) -> std::optional<Eigen::Vector2d> {
            const auto bearing = rig::unproject(calibration, pixel, image, branch);
            if (!bearing)
                return std::nullopt;
            const Eigen::Vector3d view = rigDepthSensorToView(face, *bearing);
            double x = 0, y = 0;
            if (!rigDepthAdmitViewPixel(view.x(), view.y(), view.z(), x, y))
                return std::nullopt;
            return Eigen::Vector2d(x, y);
        };
        if (!project_face(sensor_pixel))
            return std::nullopt;
        Eigen::Matrix2d jacobian;
        for (int axis = 0; axis < 2; ++axis) {
            Eigen::Vector2d lo = sensor_pixel, hi = sensor_pixel;
            lo[axis] -= step;
            hi[axis] += step;
            const auto a = project_face(lo);
            const auto b = project_face(hi);
            if (!a || !b)
                return std::nullopt;
            jacobian.col(axis) = (*b - *a) / (2.0 * step);
        }
        if (!jacobian.allFinite())
            return std::nullopt;
        return jacobian;
    }

    // Independent chain-rule check: numerical d(bearing)/d(raw) times analytic
    // d(cube)/d(view_bearing). Used by the probe, not the live weight path.
    inline std::optional<Eigen::Matrix2d> rigRawToCubeJacobianChainRule(const rig::LensCalibration& calibration,
                                                                        const rig::ImageAffine& image,
                                                                        rig::InverseBranch branch,
                                                                        const Eigen::Vector2d& sensor_pixel, unsigned face,
                                                                        double step = 1e-4) {
        if (!(step > 0) || !sensor_pixel.allFinite() || face >= kRigDepthFaceCount)
            return std::nullopt;
        const auto bearing0 = rig::unproject(calibration, sensor_pixel, image, branch);
        if (!bearing0)
            return std::nullopt;
        const Eigen::Vector3d view = rigDepthSensorToView(face, *bearing0);
        double x = 0, y = 0;
        if (!rigDepthAdmitViewPixel(view.x(), view.y(), view.z(), x, y))
            return std::nullopt;
        const double focal = rigDepthFaceFocal();
        const double bz = view.z();
        Eigen::Matrix<double, 2, 3> d_cube_d_view;
        d_cube_d_view(0, 0) = focal / bz;
        d_cube_d_view(0, 1) = 0;
        d_cube_d_view(0, 2) = -focal * view.x() / (bz * bz);
        d_cube_d_view(1, 0) = 0;
        d_cube_d_view(1, 1) = focal / bz;
        d_cube_d_view(1, 2) = -focal * view.y() / (bz * bz);
        const Eigen::Matrix3d view_from_sensor = rigDepthFaceRotation(face).transpose();
        Eigen::Matrix<double, 3, 2> d_sensor_d_pixel;
        for (int axis = 0; axis < 2; ++axis) {
            Eigen::Vector2d lo = sensor_pixel, hi = sensor_pixel;
            lo[axis] -= step;
            hi[axis] += step;
            const auto a = rig::unproject(calibration, lo, image, branch);
            const auto b = rig::unproject(calibration, hi, image, branch);
            if (!a || !b)
                return std::nullopt;
            d_sensor_d_pixel.col(axis) = (*b - *a) / (2.0 * step);
        }
        const Eigen::Matrix2d jacobian = d_cube_d_view * view_from_sensor * d_sensor_d_pixel;
        if (!jacobian.allFinite())
            return std::nullopt;
        return jacobian;
    }

    // Octave and residual are raw/sensor pixels on the rig path. Transform both
    // through J = d(cube)/d(raw). Do not add an identity residual in cube space.
    inline Eigen::Matrix2d rigRawPixelConfidenceProxy(const Eigen::Matrix2d& jacobian, double sigma, double residual,
                                                      bool residual_valid) {
        const double variance = std::max(0.0625, sigma * sigma);
        const double residual_variance = residual_valid ? 0.5 * residual * residual : 0.0;
        return (variance + residual_variance) * (jacobian * jacobian.transpose());
    }

} // namespace lfs::slam
