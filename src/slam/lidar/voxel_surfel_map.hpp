/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace lfs::slam::lidar {

    // 21-bit signed spatial hash per axis (covers +/- 1,048,575 voxels per axis; bit 63 is always 0).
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

    // High-speed open-addressing flat hash map from 63-bit voxel key -> uint32_t index.
    // UINT64_MAX is the empty sentinel (never collides with 63-bit packVoxelKey).
    struct FlatVoxelIndex {
        static constexpr uint64_t kEmptyKey = UINT64_MAX;
        static constexpr uint32_t kNotFound = UINT32_MAX;

        std::vector<uint64_t> keys;
        std::vector<uint32_t> values;
        size_t count = 0;
        size_t mask = 0;

        void reserve(const size_t expected_entries) {
            size_t cap = 64;
            const size_t target = (expected_entries * 10) / 6 + 16;
            while (cap < target)
                cap <<= 1;
            if (cap > keys.size())
                rehash(cap);
        }

        void clear() {
            std::fill(keys.begin(), keys.end(), kEmptyKey);
            count = 0;
        }

        void release() {
            std::vector<uint64_t>().swap(keys);
            std::vector<uint32_t>().swap(values);
            count = 0;
            mask = 0;
        }

        void rehash(const size_t new_cap) {
            std::vector<uint64_t> old_keys = std::move(keys);
            std::vector<uint32_t> old_values = std::move(values);
            keys.assign(new_cap, kEmptyKey);
            values.assign(new_cap, 0u);
            mask = new_cap - 1;
            count = 0;
            const VoxelKeyHash hasher{};
            for (size_t i = 0; i < old_keys.size(); ++i) {
                const uint64_t k = old_keys[i];
                if (k == kEmptyKey)
                    continue;
                size_t slot = hasher(k) & mask;
                while (keys[slot] != kEmptyKey)
                    slot = (slot + 1) & mask;
                keys[slot] = k;
                values[slot] = old_values[i];
                ++count;
            }
        }

        [[nodiscard]] inline uint32_t find(const uint64_t key) const noexcept {
            if (keys.empty())
                return kNotFound;
            size_t slot = VoxelKeyHash{}(key)&mask;
            while (true) {
                const uint64_t cur = keys[slot];
                if (cur == key)
                    return values[slot];
                if (cur == kEmptyKey)
                    return kNotFound;
                slot = (slot + 1) & mask;
            }
        }

        inline std::pair<uint32_t, bool> emplace(const uint64_t key, const uint32_t value) {
            if (keys.empty() || (count + 1) * 10 >= keys.size() * 6)
                rehash(keys.empty() ? 1024 : keys.size() * 2);
            size_t slot = VoxelKeyHash{}(key)&mask;
            while (true) {
                const uint64_t cur = keys[slot];
                if (cur == key)
                    return {values[slot], false};
                if (cur == kEmptyKey) {
                    keys[slot] = key;
                    values[slot] = value;
                    ++count;
                    return {value, true};
                }
                slot = (slot + 1) & mask;
            }
        }
    };

    // Centroid voxel downsampling with finite-point guard.
    [[nodiscard]] std::vector<Eigen::Vector3d> voxelDownsample(
        const std::vector<Eigen::Vector3d>& pts,
        double leaf_size);

    struct DownsampledCloud {
        std::vector<Eigen::Vector3d> points;
        std::vector<uint8_t> reflectivity;
    };

    // Centroid voxel downsampling preserving per-voxel mean Livox reflectivity.
    [[nodiscard]] DownsampledCloud voxelDownsampleWithReflectivity(
        const std::vector<Eigen::Vector3d>& pts,
        const std::vector<uint8_t>& reflectivity,
        double leaf_size);

    // Spatial-hash incremental surfel voxel map with flat SoA storage and bounded memory eviction.
    class VoxelSurfelMap {
    public:
        struct SurfelPlane {
            Eigen::Vector3d mean = Eigen::Vector3d::Zero();
            Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
            float weight = 1.0f;
            float mean_reflectivity = 0.0f;
            float reflectivity_var = 0.0f;
            uint8_t valid_plane = 0;
            uint8_t dirty = 0;
            uint8_t has_reflectivity = 0;
        };

        struct SurfelPoints {
            uint64_t key = 0;
            uint32_t last_touched_epoch = 0;
            std::vector<Eigen::Vector3d> pts;
            double reflectivity_sum = 0.0;
            double reflectivity_sq_sum = 0.0;
            uint32_t reflectivity_count = 0;
        };

        VoxelSurfelMap(double voxel_size, size_t max_pts_per_voxel, double planarity_thresh,
                       size_t max_voxels = 400'000);

        void insert(const std::vector<Eigen::Vector3d>& world_pts,
                    const std::vector<uint8_t>* reflectivity = nullptr);
        void finalizePlanes();

        // Evicts farthest voxels when map exceeds max_voxels_.
        void evictIfNeeded(const Eigen::Vector3d& anchor_pos);

        [[nodiscard]] bool findNearestPlane(
            const Eigen::Vector3d& q,
            double max_dist_sq,
            Eigen::Vector3d& center_out,
            Eigen::Vector3d& normal_out,
            int max_voxel_radius = 1,
            float* weight_out = nullptr,
            float* reflectivity_out = nullptr,
            bool* has_reflectivity_out = nullptr) const;

        [[nodiscard]] size_t voxelCount() const noexcept { return planes_.size(); }
        [[nodiscard]] double voxelSize() const noexcept { return voxel_size_; }

    private:
        double voxel_size_ = 0.40;
        double inv_voxel_ = 2.5;
        size_t max_pts_ = 20;
        double planarity_thresh_ = 0.10;
        size_t max_voxels_ = 400'000;
        uint32_t epoch_ = 0;
        FlatVoxelIndex index_;
        std::vector<SurfelPlane> planes_;
        std::vector<SurfelPoints> points_;
        std::vector<uint32_t> dirty_indices_;
    };

} // namespace lfs::slam::lidar
