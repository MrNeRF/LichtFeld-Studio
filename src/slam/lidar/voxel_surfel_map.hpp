/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <Eigen/Core>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace lfs::slam::lidar {

    // 21-bit signed spatial hash per axis (covers +/- 1,048,575 voxels per axis).
    [[nodiscard]] inline uint64_t packVoxelKey(const int64_t ix, const int64_t iy, const int64_t iz) noexcept {
        constexpr uint64_t kMask = (1ULL << 21) - 1ULL;
        constexpr int64_t kBias = 1LL << 20;
        return ((uint64_t(ix + kBias) & kMask) << 42) |
               ((uint64_t(iy + kBias) & kMask) << 21) |
               (uint64_t(iz + kBias) & kMask);
    }

    [[nodiscard]] inline uint64_t voxelKeyFor(const Eigen::Vector3d& p, const double inv_leaf) noexcept {
        return packVoxelKey(
            static_cast<int64_t>(std::floor(p.x() * inv_leaf)),
            static_cast<int64_t>(std::floor(p.y() * inv_leaf)),
            static_cast<int64_t>(std::floor(p.z() * inv_leaf)));
    }

    // SplitMix64 mixer so hash-table iteration never traverses spatially clustered strips.
    struct VoxelKeyHash {
        [[nodiscard]] size_t operator()(uint64_t x) const noexcept {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return static_cast<size_t>(x ^ (x >> 31));
        }
    };

    // Centroid voxel downsampling with finite-point guard.
    [[nodiscard]] std::vector<Eigen::Vector3d> voxelDownsample(
        const std::vector<Eigen::Vector3d>& pts,
        double leaf_size);

    // Spatial-hash incremental surfel voxel map with bounded memory eviction.
    class VoxelSurfelMap {
    public:
        struct Voxel {
            std::vector<Eigen::Vector3d> pts;
            Eigen::Vector3d mean = Eigen::Vector3d::Zero();
            Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
            bool valid_plane = false;
            bool dirty = false;
            uint32_t last_touched_epoch = 0;
        };

        VoxelSurfelMap(double voxel_size, size_t max_pts_per_voxel, double planarity_thresh,
                       size_t max_voxels = 400'000);

        void insert(const std::vector<Eigen::Vector3d>& world_pts);
        void finalizePlanes();

        // Evicts farthest / stalest voxels when map exceeds max_voxels_.
        void evictIfNeeded(const Eigen::Vector3d& anchor_pos);

        [[nodiscard]] bool findNearestPlane(
            const Eigen::Vector3d& q,
            double max_dist_sq,
            Eigen::Vector3d& center_out,
            Eigen::Vector3d& normal_out,
            int max_voxel_radius = 1) const;

        [[nodiscard]] size_t voxelCount() const noexcept { return map_.size(); }
        [[nodiscard]] double voxelSize() const noexcept { return voxel_size_; }

    private:
        double voxel_size_ = 0.40;
        double inv_voxel_ = 2.5;
        size_t max_pts_ = 20;
        double planarity_thresh_ = 0.10;
        size_t max_voxels_ = 400'000;
        uint32_t epoch_ = 0;
        std::unordered_map<uint64_t, Voxel> map_;
        std::vector<uint64_t> dirty_keys_;
    };

} // namespace lfs::slam::lidar
