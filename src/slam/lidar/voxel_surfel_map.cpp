/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar/voxel_surfel_map.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <utility>

namespace lfs::slam::lidar {

    namespace {
        struct DownsampleScratch {
            struct Acc {
                Eigen::Vector3d sum = Eigen::Vector3d::Zero();
                uint32_t refl_sum = 0;
                uint32_t count = 0;
            };
            std::vector<uint64_t> keys;
            std::vector<uint32_t> vals;
            std::vector<Acc> accs;
            std::vector<size_t> used_slots;
            size_t mask = 0;

            void ensureCapacity(const size_t min_entries) {
                size_t cap = keys.empty() ? 1024 : keys.size();
                const size_t target = (min_entries * 10) / 5 + 32;
                while (cap < target)
                    cap <<= 1;
                if (cap != keys.size()) {
                    keys.assign(cap, FlatVoxelIndex::kEmptyKey);
                    vals.assign(cap, 0u);
                    mask = cap - 1;
                    used_slots.clear();
                }
            }

            void clearUsed() {
                for (const size_t slot : used_slots)
                    keys[slot] = FlatVoxelIndex::kEmptyKey;
                used_slots.clear();
                accs.clear();
            }
        };
    } // namespace

    std::vector<Eigen::Vector3d> voxelDownsample(const std::vector<Eigen::Vector3d>& pts, const double leaf_size) {
        if (pts.empty() || leaf_size <= 0.0)
            return pts;
        const double inv = 1.0 / leaf_size;
        thread_local DownsampleScratch scratch;
        scratch.ensureCapacity(pts.size());
        scratch.accs.reserve(pts.size());
        scratch.used_slots.reserve(pts.size());

        const VoxelKeyHash hasher{};
        for (const auto& p : pts) {
            if (!p.allFinite())
                continue;
            const uint64_t key = voxelKeyFor(p, inv);
            size_t slot = hasher(key) & scratch.mask;
            while (true) {
                const uint64_t cur = scratch.keys[slot];
                if (cur == key) {
                    auto& a = scratch.accs[scratch.vals[slot]];
                    a.sum += p;
                    ++a.count;
                    break;
                }
                if (cur == FlatVoxelIndex::kEmptyKey) {
                    const uint32_t idx = static_cast<uint32_t>(scratch.accs.size());
                    scratch.keys[slot] = key;
                    scratch.vals[slot] = idx;
                    scratch.used_slots.push_back(slot);
                    scratch.accs.push_back({p, 0u, 1u});
                    break;
                }
                slot = (slot + 1) & scratch.mask;
            }
        }
        std::vector<Eigen::Vector3d> out;
        out.reserve(scratch.accs.size());
        for (const auto& a : scratch.accs)
            out.push_back(a.sum / double(a.count));
        scratch.clearUsed();
        return out;
    }

    DownsampledCloud voxelDownsampleWithReflectivity(
        const std::vector<Eigen::Vector3d>& pts,
        const std::vector<uint8_t>& reflectivity,
        const double leaf_size) {
        DownsampledCloud out;
        if (reflectivity.size() != pts.size()) {
            out.points = voxelDownsample(pts, leaf_size);
            return out;
        }
        if (pts.empty() || leaf_size <= 0.0) {
            out.points = pts;
            out.reflectivity = reflectivity;
            return out;
        }
        const double inv = 1.0 / leaf_size;
        thread_local DownsampleScratch scratch;
        scratch.ensureCapacity(pts.size());
        scratch.accs.reserve(pts.size());
        scratch.used_slots.reserve(pts.size());

        const VoxelKeyHash hasher{};
        for (size_t i = 0; i < pts.size(); ++i) {
            const auto& p = pts[i];
            if (!p.allFinite())
                continue;
            const uint32_t refl = reflectivity[i];
            const uint64_t key = voxelKeyFor(p, inv);
            size_t slot = hasher(key) & scratch.mask;
            while (true) {
                const uint64_t cur = scratch.keys[slot];
                if (cur == key) {
                    auto& a = scratch.accs[scratch.vals[slot]];
                    a.sum += p;
                    a.refl_sum += refl;
                    ++a.count;
                    break;
                }
                if (cur == FlatVoxelIndex::kEmptyKey) {
                    const uint32_t idx = static_cast<uint32_t>(scratch.accs.size());
                    scratch.keys[slot] = key;
                    scratch.vals[slot] = idx;
                    scratch.used_slots.push_back(slot);
                    scratch.accs.push_back({p, refl, 1u});
                    break;
                }
                slot = (slot + 1) & scratch.mask;
            }
        }
        out.points.reserve(scratch.accs.size());
        out.reflectivity.reserve(scratch.accs.size());
        for (const auto& a : scratch.accs) {
            out.points.push_back(a.sum / double(a.count));
            const uint32_t mean_r = (a.refl_sum + (a.count / 2u)) / a.count;
            out.reflectivity.push_back(static_cast<uint8_t>(std::min<uint32_t>(mean_r, 255u)));
        }
        scratch.clearUsed();
        return out;
    }

    VoxelSurfelMap::VoxelSurfelMap(const double voxel_size, const size_t max_pts_per_voxel,
                                   const double planarity_thresh, const size_t max_voxels)
        : voxel_size_(voxel_size),
          inv_voxel_(1.0 / voxel_size),
          max_pts_(max_pts_per_voxel),
          planarity_thresh_(planarity_thresh),
          max_voxels_(max_voxels) {
        const size_t hint = std::min<size_t>(max_voxels_, 65536);
        index_.reserve(hint);
        planes_.reserve(hint);
        points_.reserve(hint);
    }

    void VoxelSurfelMap::insert(const std::vector<Eigen::Vector3d>& world_pts,
                                const std::vector<uint8_t>* reflectivity) {
        ++epoch_;
        const bool has_refl = (reflectivity != nullptr && reflectivity->size() == world_pts.size());
        constexpr uint32_t kMaxReflSamples = 1024u;
        auto updatePlaneRefl = [](SurfelPlane& pln, const SurfelPoints& sp) {
            if (sp.reflectivity_count == 0u) {
                pln.mean_reflectivity = 0.0f;
                pln.reflectivity_var = 0.0f;
                pln.has_reflectivity = 0;
                return;
            }
            const double inv_c = 1.0 / double(sp.reflectivity_count);
            const double mean_r = sp.reflectivity_sum * inv_c;
            const double var_r = std::max(0.0, sp.reflectivity_sq_sum * inv_c - mean_r * mean_r);
            pln.mean_reflectivity = static_cast<float>(mean_r);
            pln.reflectivity_var = static_cast<float>(var_r);
            pln.has_reflectivity = 1;
        };

        for (size_t i = 0; i < world_pts.size(); ++i) {
            const auto& p = world_pts[i];
            if (!p.allFinite())
                continue;
            const uint64_t key = voxelKeyFor(p, inv_voxel_);
            const auto [idx, inserted] = index_.emplace(key, static_cast<uint32_t>(planes_.size()));
            if (inserted) {
                planes_.emplace_back();
                SurfelPoints sp;
                sp.key = key;
                sp.last_touched_epoch = epoch_;
                sp.pts.reserve(std::min<size_t>(max_pts_, 8));
                sp.pts.push_back(p);
                if (has_refl) {
                    const double r = double((*reflectivity)[i]);
                    sp.reflectivity_sum = r;
                    sp.reflectivity_sq_sum = r * r;
                    sp.reflectivity_count = 1u;
                }
                points_.push_back(std::move(sp));
                planes_[idx].dirty = 1;
                dirty_indices_.push_back(idx);
                continue;
            }
            auto& sp = points_[idx];
            sp.last_touched_epoch = epoch_;
            if (has_refl && sp.reflectivity_count < kMaxReflSamples) {
                const double r = double((*reflectivity)[i]);
                sp.reflectivity_sum += r;
                sp.reflectivity_sq_sum += r * r;
                ++sp.reflectivity_count;
                if (!planes_[idx].dirty && planes_[idx].valid_plane)
                    updatePlaneRefl(planes_[idx], sp);
            }
            if (sp.pts.size() >= max_pts_)
                continue;
            sp.pts.push_back(p);
            if (!planes_[idx].dirty) {
                planes_[idx].dirty = 1;
                dirty_indices_.push_back(idx);
            }
        }
    }

    void VoxelSurfelMap::finalizePlanes() {
        const double max_thickness_var = (0.09 * voxel_size_) * (0.09 * voxel_size_);
        for (const uint32_t idx : dirty_indices_) {
            if (idx >= planes_.size())
                continue;
            auto& pln = planes_[idx];
            const auto& sp = points_[idx];
            const auto& pts = sp.pts;
            pln.dirty = 0;
            if (sp.reflectivity_count > 0u) {
                const double inv_rc = 1.0 / double(sp.reflectivity_count);
                const double mean_r = sp.reflectivity_sum * inv_rc;
                const double var_r = std::max(0.0, sp.reflectivity_sq_sum * inv_rc - mean_r * mean_r);
                pln.mean_reflectivity = static_cast<float>(mean_r);
                pln.reflectivity_var = static_cast<float>(var_r);
                pln.has_reflectivity = 1;
            } else {
                pln.mean_reflectivity = 0.0f;
                pln.reflectivity_var = 0.0f;
                pln.has_reflectivity = 0;
            }
            if (pts.size() < 5) {
                pln.valid_plane = 0;
                pln.weight = 0.0f;
                continue;
            }
            Eigen::Vector3d mean = Eigen::Vector3d::Zero();
            for (const auto& p : pts)
                mean += p;
            const double inv_n = 1.0 / double(pts.size());
            mean *= inv_n;

            Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
            for (const auto& p : pts) {
                const Eigen::Vector3d d = p - mean;
                cov.noalias() += d * d.transpose();
            }
            cov *= inv_n;

            // Closed-form analytical 3x3 symmetric eigensolver (~5x faster than iterative QR).
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig;
            eig.computeDirect(cov);
            if (eig.info() != Eigen::Success) {
                pln.valid_plane = 0;
                pln.weight = 0.0f;
                continue;
            }
            const Eigen::Vector3d ev = eig.eigenvalues();
            if (ev(0) < planarity_thresh_ * ev(1) &&
                ev(0) < max_thickness_var &&
                ev(1) > 1e-4) {
                pln.mean = mean;
                pln.normal = eig.eigenvectors().col(0).normalized();
                // Keep crisp, well-sampled, isotropic planar walls/ground near 1.0 while
                // downweighting thin foliage clusters, branches (low ev1/ev2), and sparse voxels.
                const double flat_ratio = ev(0) / std::max(planarity_thresh_ * ev(1), 1e-9);
                const double flat_score = std::clamp(1.0 - 0.75 * flat_ratio, 0.20, 1.0);
                const double iso_score = std::clamp((ev(1) / std::max(ev(2), 1e-9)) / 0.15, 0.25, 1.0);
                const double count_score = std::clamp(double(pts.size() - 4) / 10.0, 0.30, 1.0);
                pln.weight = static_cast<float>(flat_score * iso_score * count_score);
                pln.valid_plane = 1;
            } else {
                pln.valid_plane = 0;
                pln.weight = 0.0f;
            }
        }
        dirty_indices_.clear();
    }

    void VoxelSurfelMap::evictIfNeeded(const Eigen::Vector3d& anchor_pos) {
        if (max_voxels_ == 0 || planes_.size() <= max_voxels_)
            return;
        const size_t n = planes_.size();
        const size_t target_size = (max_voxels_ * 3) / 4;
        std::vector<std::pair<double, uint32_t>> candidates;
        candidates.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const Eigen::Vector3d pos =
                planes_[i].valid_plane ? planes_[i].mean
                                       : (points_[i].pts.empty() ? anchor_pos : points_[i].pts.front());
            candidates.emplace_back((pos - anchor_pos).squaredNorm(), static_cast<uint32_t>(i));
        }
        std::nth_element(candidates.begin(), candidates.begin() + ptrdiff_t(target_size), candidates.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<SurfelPlane> new_planes;
        std::vector<SurfelPoints> new_points;
        new_planes.reserve(target_size);
        new_points.reserve(target_size);
        index_.clear();
        dirty_indices_.clear();

        for (size_t k = 0; k < target_size; ++k) {
            const uint32_t old_idx = candidates[k].second;
            const uint32_t new_idx = static_cast<uint32_t>(new_planes.size());
            const uint64_t key = points_[old_idx].key;
            index_.emplace(key, new_idx);
            new_planes.push_back(planes_[old_idx]);
            new_points.push_back(std::move(points_[old_idx]));
            if (new_planes.back().dirty)
                dirty_indices_.push_back(new_idx);
        }
        planes_.swap(new_planes);
        points_.swap(new_points);
    }

    bool VoxelSurfelMap::findNearestPlane(
        const Eigen::Vector3d& q,
        const double max_dist_sq,
        Eigen::Vector3d& center_out,
        Eigen::Vector3d& normal_out,
        const int max_voxel_radius,
        float* weight_out,
        float* reflectivity_out,
        bool* has_reflectivity_out) const {
        if (index_.keys.empty())
            return false;
        const int64_t ix = static_cast<int64_t>(std::floor(q.x() * inv_voxel_));
        const int64_t iy = static_cast<int64_t>(std::floor(q.y() * inv_voxel_));
        const int64_t iz = static_cast<int64_t>(std::floor(q.z() * inv_voxel_));
        const double fx = q.x() - double(ix) * voxel_size_;
        const double fy = q.y() - double(iy) * voxel_size_;
        const double fz = q.z() - double(iz) * voxel_size_;

        const int64_t max_rad = std::max<int64_t>(1, max_voxel_radius);
        const int64_t rad = std::clamp<int64_t>(
            static_cast<int64_t>(std::ceil(std::sqrt(std::max(max_dist_sq, 0.0)) * inv_voxel_)), 1, max_rad);
        double best_d2 = max_dist_sq;
        bool found = false;

        auto probeVoxel = [&](const int64_t vx, const int64_t vy, const int64_t vz) {
            const uint32_t idx = index_.find(packVoxelKey(vx, vy, vz));
            if (idx == FlatVoxelIndex::kNotFound)
                return;
            const auto& pln = planes_[idx];
            if (!pln.valid_plane)
                return;
            const double d2 = (q - pln.mean).squaredNorm();
            if (d2 < best_d2) {
                best_d2 = d2;
                center_out = pln.mean;
                normal_out = pln.normal;
                if (weight_out)
                    *weight_out = pln.weight;
                if (reflectivity_out)
                    *reflectivity_out = pln.mean_reflectivity;
                if (has_reflectivity_out)
                    *has_reflectivity_out = (pln.has_reflectivity != 0);
                found = true;
            }
        };

        auto axisDistSq = [v = voxel_size_](const int64_t d, const double f) noexcept -> double {
            if (d == 0)
                return 0.0;
            const double dist = d > 0 ? (double(d) * v - f) : (double(-d - 1) * v + f);
            return dist * dist;
        };

        // 1. Center voxel + 6 immediate face neighbors tighten best_d2 immediately so exact AABB
        // lower-bound pruning skips ~80-95% of outer edge/corner/shell hash probes.
        probeVoxel(ix, iy, iz);
        const double dx_m1 = fx * fx;
        const double dx_p1 = (voxel_size_ - fx) * (voxel_size_ - fx);
        const double dy_m1 = fy * fy;
        const double dy_p1 = (voxel_size_ - fy) * (voxel_size_ - fy);
        const double dz_m1 = fz * fz;
        const double dz_p1 = (voxel_size_ - fz) * (voxel_size_ - fz);

        if (dx_m1 < best_d2)
            probeVoxel(ix - 1, iy, iz);
        if (dx_p1 < best_d2)
            probeVoxel(ix + 1, iy, iz);
        if (dy_m1 < best_d2)
            probeVoxel(ix, iy - 1, iz);
        if (dy_p1 < best_d2)
            probeVoxel(ix, iy + 1, iz);
        if (dz_m1 < best_d2)
            probeVoxel(ix, iy, iz - 1);
        if (dz_p1 < best_d2)
            probeVoxel(ix, iy, iz + 1);

        // 2. Remaining 20 edge/corner voxels of shell r = 1 with exact AABB distance pruning.
        for (int64_t dx = -1; dx <= 1; ++dx) {
            const double d2_x = dx == 0 ? 0.0 : (dx < 0 ? dx_m1 : dx_p1);
            if (d2_x >= best_d2)
                continue;
            for (int64_t dy = -1; dy <= 1; ++dy) {
                const double d2_xy = d2_x + (dy == 0 ? 0.0 : (dy < 0 ? dy_m1 : dy_p1));
                if (d2_xy >= best_d2)
                    continue;
                for (int64_t dz = -1; dz <= 1; ++dz) {
                    if ((dx == 0) + (dy == 0) + (dz == 0) >= 2)
                        continue; // center & 6 faces already checked
                    const double d2_xyz = d2_xy + (dz == 0 ? 0.0 : (dz < 0 ? dz_m1 : dz_p1));
                    if (d2_xyz >= best_d2)
                        continue;
                    probeVoxel(ix + dx, iy + dy, iz + dz);
                }
            }
        }

        // 3. Outer shells r >= 2 (used by coarse/loop-closure ICP) with exact AABB pruning.
        for (int64_t r = 2; r <= rad; ++r) {
            const double min_shell_dist = double(r - 1) * voxel_size_;
            if (min_shell_dist * min_shell_dist >= best_d2)
                break;
            for (int64_t dx = -r; dx <= r; ++dx) {
                const double d2_x = axisDistSq(dx, fx);
                if (d2_x >= best_d2)
                    continue;
                const bool bx = (dx == -r || dx == r);
                for (int64_t dy = -r; dy <= r; ++dy) {
                    const double d2_xy = d2_x + axisDistSq(dy, fy);
                    if (d2_xy >= best_d2)
                        continue;
                    const bool bxy = bx || (dy == -r || dy == r);
                    for (int64_t dz = -r; dz <= r; ++dz) {
                        if (!bxy && dz != -r && dz != r)
                            continue;
                        if (d2_xy + axisDistSq(dz, fz) >= best_d2)
                            continue;
                        probeVoxel(ix + dx, iy + dy, iz + dz);
                    }
                }
            }
        }
        return found;
    }

} // namespace lfs::slam::lidar
