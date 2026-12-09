/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar/voxel_surfel_map.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <utility>

namespace lfs::slam::lidar {

    std::vector<Eigen::Vector3d> voxelDownsample(const std::vector<Eigen::Vector3d>& pts, const double leaf_size) {
        if (pts.empty() || leaf_size <= 0.0)
            return pts;
        const double inv = 1.0 / leaf_size;
        struct Acc {
            Eigen::Vector3d sum = Eigen::Vector3d::Zero();
            uint32_t count = 0;
        };
        std::unordered_map<uint64_t, Acc> grid;
        grid.reserve(pts.size() / 2 + 64);
        for (const auto& p : pts) {
            if (!p.allFinite())
                continue;
            auto& a = grid[voxelKeyFor(p, inv)];
            a.sum += p;
            ++a.count;
        }
        std::vector<Eigen::Vector3d> out;
        out.reserve(grid.size());
        for (const auto& [k, a] : grid)
            out.push_back(a.sum / double(a.count));
        return out;
    }

    VoxelSurfelMap::VoxelSurfelMap(const double voxel_size, const size_t max_pts_per_voxel,
                                   const double planarity_thresh, const size_t max_voxels)
        : voxel_size_(voxel_size),
          inv_voxel_(1.0 / voxel_size),
          max_pts_(max_pts_per_voxel),
          planarity_thresh_(planarity_thresh),
          max_voxels_(max_voxels) {
        map_.reserve(std::min<size_t>(max_voxels_, 131072));
    }

    void VoxelSurfelMap::insert(const std::vector<Eigen::Vector3d>& world_pts) {
        ++epoch_;
        for (const auto& p : world_pts) {
            if (!p.allFinite())
                continue;
            const uint64_t key = voxelKeyFor(p, inv_voxel_);
            auto& v = map_[key];
            v.last_touched_epoch = epoch_;
            if (v.pts.size() >= max_pts_)
                continue;
            v.pts.push_back(p);
            if (!v.dirty) {
                v.dirty = true;
                dirty_keys_.push_back(key);
            }
        }
    }

    void VoxelSurfelMap::finalizePlanes() {
        for (const uint64_t key : dirty_keys_) {
            auto it = map_.find(key);
            if (it == map_.end())
                continue;
            auto& v = it->second;
            v.dirty = false;
            if (v.pts.size() < 5) {
                v.valid_plane = false;
                continue;
            }
            Eigen::Vector3d mean = Eigen::Vector3d::Zero();
            for (const auto& p : v.pts)
                mean += p;
            mean /= double(v.pts.size());
            Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
            for (const auto& p : v.pts) {
                const Eigen::Vector3d d = p - mean;
                cov.noalias() += d * d.transpose();
            }
            cov /= double(v.pts.size());
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
            if (eig.info() != Eigen::Success) {
                v.valid_plane = false;
                continue;
            }
            const Eigen::Vector3d ev = eig.eigenvalues();
            const double max_thickness_var = (0.12 * voxel_size_) * (0.12 * voxel_size_);
            if (ev(0) < planarity_thresh_ * ev(1) &&
                ev(0) < max_thickness_var &&
                ev(1) > 1e-4) {
                v.mean = mean;
                v.normal = eig.eigenvectors().col(0).normalized();
                v.valid_plane = true;
            } else {
                v.valid_plane = false;
            }
        }
        dirty_keys_.clear();
    }

    void VoxelSurfelMap::evictIfNeeded(const Eigen::Vector3d& anchor_pos) {
        if (max_voxels_ == 0 || map_.size() <= max_voxels_)
            return;
        const size_t target_size = (max_voxels_ * 3) / 4;
        std::vector<std::pair<double, uint64_t>> candidates;
        candidates.reserve(map_.size());
        for (const auto& [key, v] : map_) {
            const Eigen::Vector3d pos = v.valid_plane ? v.mean : (v.pts.empty() ? anchor_pos : v.pts.front());
            const double d2 = (pos - anchor_pos).squaredNorm();
            candidates.emplace_back(d2, key);
        }
        const size_t to_remove = map_.size() - target_size;
        std::nth_element(candidates.begin(), candidates.begin() + ptrdiff_t(to_remove), candidates.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < to_remove; ++i)
            map_.erase(candidates[i].second);
    }

    bool VoxelSurfelMap::findNearestPlane(
        const Eigen::Vector3d& q,
        const double max_dist_sq,
        Eigen::Vector3d& center_out,
        Eigen::Vector3d& normal_out,
        const int max_voxel_radius) const {
        const int64_t ix = static_cast<int64_t>(std::floor(q.x() * inv_voxel_));
        const int64_t iy = static_cast<int64_t>(std::floor(q.y() * inv_voxel_));
        const int64_t iz = static_cast<int64_t>(std::floor(q.z() * inv_voxel_));
        const int64_t max_rad = std::max<int64_t>(1, max_voxel_radius);
        const int64_t rad = std::clamp<int64_t>(
            static_cast<int64_t>(std::ceil(std::sqrt(std::max(max_dist_sq, 0.0)) * inv_voxel_)), 1, max_rad);
        double best_d2 = max_dist_sq;
        bool found = false;
        auto checkVoxel = [&](const int64_t dx, const int64_t dy, const int64_t dz) {
            const auto it = map_.find(packVoxelKey(ix + dx, iy + dy, iz + dz));
            if (it == map_.end() || !it->second.valid_plane)
                return;
            const double d2 = (q - it->second.mean).squaredNorm();
            if (d2 < best_d2) {
                best_d2 = d2;
                center_out = it->second.mean;
                normal_out = it->second.normal;
                found = true;
            }
        };

        for (int64_t dx = -1; dx <= 1; ++dx)
            for (int64_t dy = -1; dy <= 1; ++dy)
                for (int64_t dz = -1; dz <= 1; ++dz)
                    checkVoxel(dx, dy, dz);

        for (int64_t r = 2; r <= rad; ++r) {
            const double min_shell_dist = double(r - 1) * voxel_size_;
            if (found && best_d2 <= min_shell_dist * min_shell_dist)
                break;
            for (int64_t dx = -r; dx <= r; ++dx) {
                const bool bx = (dx == -r || dx == r);
                for (int64_t dy = -r; dy <= r; ++dy) {
                    const bool bxy = bx || (dy == -r || dy == r);
                    for (int64_t dz = -r; dz <= r; ++dz) {
                        if (!bxy && dz != -r && dz != r)
                            continue;
                        checkVoxel(dx, dy, dz);
                    }
                }
            }
        }
        return found;
    }

} // namespace lfs::slam::lidar
