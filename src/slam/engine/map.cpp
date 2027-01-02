/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/map.hpp"

#include "engine/geometry.hpp"
#include "engine/optimizer.hpp"
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace lfs::slam::engine {

    void SpatialGrid::build(const std::vector<Observation>& obs, const unsigned sensor,
                            const int img_w, const int img_h) {
        width = std::max(1, img_w);
        height = std::max(1, img_h);
        inv_cell_w = double(kCols) / double(width);
        inv_cell_h = double(kRows) / double(height);
        offsets.fill(0);

        std::array<uint32_t, kCells> counts{};
        counts.fill(0);
        size_t total = 0;
        for (size_t i = 0; i < obs.size(); ++i) {
            if (obs[i].sensor != sensor)
                continue;
            const int cx = std::clamp(int(std::floor(obs[i].pixel.x() * inv_cell_w)), 0, kCols - 1);
            const int cy = std::clamp(int(std::floor(obs[i].pixel.y() * inv_cell_h)), 0, kRows - 1);
            ++counts[cy * kCols + cx];
            ++total;
        }
        uint32_t sum = 0;
        for (int c = 0; c < kCells; ++c) {
            offsets[c] = sum;
            sum += counts[c];
        }
        offsets[kCells] = sum;
        indices.resize(total);
        auto cursor = offsets;
        for (size_t i = 0; i < obs.size(); ++i) {
            if (obs[i].sensor != sensor)
                continue;
            const int cx = std::clamp(int(std::floor(obs[i].pixel.x() * inv_cell_w)), 0, kCols - 1);
            const int cy = std::clamp(int(std::floor(obs[i].pixel.y() * inv_cell_h)), 0, kRows - 1);
            indices[cursor[cy * kCols + cx]++] = static_cast<uint32_t>(i);
        }
    }

    std::vector<uint32_t> Keyframe::topCovisibles(const size_t max_count) const {
        std::vector<uint32_t> out;
        const size_t n = std::min(max_count, ordered_covisibles.size());
        out.reserve(n);
        for (size_t i = 0; i < n; ++i)
            out.push_back(ordered_covisibles[i].first);
        return out;
    }

    void SlamMap::clear() {
        keyframes.clear();
        landmarks.clear();
        keyframe_order.clear();
        compaction_cursor_ = 0;
        ++pose_generation;
        spatial_dirty_ids.clear();
        recent_landmarks.clear();
        trajectory.clear();
        provenance.clear();
        landmark_replacements.clear();
        landmark_erasures.clear();
        place_db.clear();
        dirty_landmarks.clear();
        removed_landmarks.clear();
        dirty_keyframes.clear();
        removed_keyframes.clear();
        dirty_pose_keyframes.clear();
        dirty_covisibility_keyframes.clear();
        removed_keyframe_pairs.clear();
        dirty_trajectory_indices.clear();
        trajectory_by_ref_kf.clear();
        loop_measurements.clear();
        next_kf_id = 1;
        next_lm_id = 1;
        next_prov_id = 1;
        ++geometry_version;
        warp_epoch = 0;
        local_ba_epoch = 0;
        publication_reset = true;
    }

    void SlamMap::moveDataFrom(SlamMap&& other) {
        if (this == &other)
            return;
        next_kf_id = other.next_kf_id;
        next_lm_id = other.next_lm_id;
        next_prov_id = other.next_prov_id;
        geometry_version = other.geometry_version;
        warp_epoch = other.warp_epoch;
        local_ba_epoch = other.local_ba_epoch;
        keyframes = std::move(other.keyframes);
        landmarks = std::move(other.landmarks);
        keyframe_order = std::move(other.keyframe_order);
        compaction_cursor_ = std::min(other.compaction_cursor_, keyframe_order.size());
        ++pose_generation;
        spatial_dirty_ids.clear();
        recent_landmarks = std::move(other.recent_landmarks);
        trajectory = std::move(other.trajectory);
        provenance = std::move(other.provenance);
        landmark_replacements = std::move(other.landmark_replacements);
        landmark_erasures = std::move(other.landmark_erasures);
        place_db = std::move(other.place_db);
        dirty_landmarks = std::move(other.dirty_landmarks);
        removed_landmarks = std::move(other.removed_landmarks);
        dirty_keyframes = std::move(other.dirty_keyframes);
        removed_keyframes = std::move(other.removed_keyframes);
        dirty_pose_keyframes = std::move(other.dirty_pose_keyframes);
        dirty_covisibility_keyframes = std::move(other.dirty_covisibility_keyframes);
        removed_keyframe_pairs = std::move(other.removed_keyframe_pairs);
        dirty_trajectory_indices = std::move(other.dirty_trajectory_indices);
        trajectory_by_ref_kf = std::move(other.trajectory_by_ref_kf);
        loop_measurements = std::move(other.loop_measurements);
        publication_reset = true;
        other.clear();
    }

    std::shared_ptr<Keyframe> SlamMap::getKeyframe(const uint32_t id) const {
        const auto it = keyframes.find(id);
        return (it != keyframes.end() && it->second && !it->second->erased) ? it->second : nullptr;
    }

    std::shared_ptr<Landmark> SlamMap::getLandmark(const uint32_t id) const {
        const auto it = landmarks.find(id);
        return (it != landmarks.end() && it->second && !it->second->erased) ? it->second : nullptr;
    }

    std::shared_ptr<Keyframe> SlamMap::addKeyframe(std::shared_ptr<Keyframe> kf) {
        if (!kf)
            return nullptr;
        kf->id = next_kf_id++;
        keyframes[kf->id] = kf;
        keyframe_order.push_back(kf->id);
        spatial_dirty_ids.insert(kf->id);
        place_db.add(kf->id, kf->place_sig);
        if (kf->has_neural_place_sig)
            place_db.addNeural(kf->id, kf->neural_place_sig);
        dirty_keyframes.insert(kf->id);
        dirty_pose_keyframes.insert(kf->id);
        dirty_covisibility_keyframes.insert(kf->id);
        return kf;
    }

    std::shared_ptr<Landmark> SlamMap::createLandmark(
        const Eigen::Vector3d& pos,
        const uint32_t creator_kf_id,
        const std::array<float, 3>& color) {
        auto lm = std::make_shared<Landmark>();
        lm->id = next_lm_id++;
        lm->position = pos;
        lm->created_kf_id = creator_kf_id;
        lm->color = color;
        landmarks[lm->id] = lm;
        recent_landmarks.push_back(lm->id);
        dirty_landmarks.insert(lm->id);
        return lm;
    }

    void SlamMap::addObservation(const uint32_t kf_id, const uint32_t obs_idx, const uint32_t lm_id) {
        auto kf = getKeyframe(kf_id);
        auto lm = getLandmark(lm_id);
        if (!kf || !lm || obs_idx >= kf->landmark_ids.size())
            return;
        if (kf->landmark_ids[obs_idx] == lm_id)
            return;
        if (kf->landmark_ids[obs_idx] != 0)
            removeObservation(kf_id, obs_idx);
        kf->landmark_ids[obs_idx] = lm_id;
        ++kf->landmark_revision;
        for (const auto& [okf, oidx] : lm->observations) {
            if (okf == kf_id && oidx == obs_idx)
                return;
        }
        lm->observations.emplace_back(kf_id, obs_idx);
        lm->descriptor_dirty = true;
        dirty_landmarks.insert(lm_id);
        dirty_keyframes.insert(kf_id);
    }

    void SlamMap::removeObservation(const uint32_t kf_id, const uint32_t obs_idx) {
        auto kf = getKeyframe(kf_id);
        if (!kf || obs_idx >= kf->landmark_ids.size())
            return;
        const uint32_t lm_id = kf->landmark_ids[obs_idx];
        if (lm_id == 0)
            return;
        kf->landmark_ids[obs_idx] = 0;
        ++kf->landmark_revision;
        dirty_keyframes.insert(kf_id);
        unlinkLandmarkObservation(kf_id, obs_idx, lm_id);
    }

    void SlamMap::reassignObservations(const uint32_t kf_id, const std::vector<uint32_t>& landmark_ids) {
        const auto kf = getKeyframe(kf_id);
        if (!kf || kf->landmark_ids.size() != landmark_ids.size())
            return;
        std::unordered_set<uint32_t> refresh;
        const auto previous = kf->landmark_ids;
        for (uint32_t oi = 0; oi < landmark_ids.size(); ++oi) {
            const auto old = previous[oi];
            const auto next = landmark_ids[oi];
            if (old)
                refresh.insert(old);
            if (!next || old == next || !getLandmark(next))
                continue;
            // Keep the reverse link until all replacements are installed, even for swaps.
            kf->landmark_ids[oi] = 0;
            addObservation(kf_id, oi, next);
            refresh.insert(next);
        }
        // A two-view landmark must already have its new observation when the old one is culled.
        for (uint32_t oi = 0; oi < previous.size(); ++oi) {
            if (!previous[oi])
                continue;
            if (!landmark_ids[oi])
                removeObservation(kf_id, oi);
            else if (previous[oi] != kf->landmark_ids[oi])
                unlinkLandmarkObservation(kf_id, oi, previous[oi]);
        }
        // No global pass follows the retry. Refresh retained, moved and surviving old tracks.
        for (const auto id : refresh)
            if (auto lm = getLandmark(id))
                updateLandmarkGeometry(*lm);
    }

    void SlamMap::unlinkLandmarkObservation(const uint32_t kf_id, const uint32_t obs_idx, const uint32_t lm_id) {
        auto lm = getLandmark(lm_id);
        if (!lm)
            return;
        std::erase_if(lm->observations, [&](const auto& p) { return p.first == kf_id && p.second == obs_idx; });
        lm->descriptor_dirty = true;
        dirty_landmarks.insert(lm_id);
        if (lm->observations.size() < 2) {
            // Keep 1-obs landmarks only if they are stereo-triangulated in their creator KF
            bool has_stereo = false;
            if (lm->observations.size() == 1) {
                const auto okf = getKeyframe(lm->observations[0].first);
                if (okf && lm->observations[0].second < okf->observations.size() &&
                    okf->observations[lm->observations[0].second].stereo_partner >= 0) {
                    has_stereo = true;
                }
            }
            if (!has_stereo)
                eraseLandmark(lm_id, 1);
            else
                recent_landmarks.push_back(lm_id);
        } else if (lm->observations.size() == 2) {
            // Re-queue degraded landmarks so cullLandmarks can re-check them.
            recent_landmarks.push_back(lm_id);
        }
    }

    void SlamMap::eraseLandmark(const uint32_t lm_id, const uint8_t reason) {
        auto it = landmarks.find(lm_id);
        if (it == landmarks.end() || !it->second)
            return;
        auto lm = it->second;
        lm->erased = true;
        const auto obs_copy = std::move(lm->observations);
        lm->observations.clear();
        for (const auto& [kf_id, obs_idx] : obs_copy) {
            auto kf_it = keyframes.find(kf_id);
            if (kf_it != keyframes.end() && kf_it->second && obs_idx < kf_it->second->landmark_ids.size()) {
                if (kf_it->second->landmark_ids[obs_idx] == lm_id) {
                    kf_it->second->landmark_ids[obs_idx] = 0;
                    ++kf_it->second->landmark_revision;
                    dirty_keyframes.insert(kf_id);
                }
            }
        }
        landmarks.erase(it);
        dirty_landmarks.erase(lm_id);
        removed_landmarks.insert(lm_id);
        landmark_erasures[lm_id] = reason;
    }

    void SlamMap::replaceLandmark(const uint32_t old_lm_id, const uint32_t new_lm_id) {
        if (old_lm_id == new_lm_id)
            return;
        auto old_lm = getLandmark(old_lm_id);
        auto new_lm = getLandmark(new_lm_id);
        if (!old_lm || !new_lm)
            return;
        new_lm->visible_count += old_lm->visible_count;
        new_lm->found_count += old_lm->found_count;
        const auto obs_copy = old_lm->observations;
        // Mark old as erased before reattaching so removeObservation doesn't recurse
        old_lm->erased = true;
        old_lm->observations.clear();
        landmarks.erase(old_lm_id);
        dirty_landmarks.erase(old_lm_id);
        removed_landmarks.insert(old_lm_id);
        landmark_replacements[old_lm_id] = new_lm_id;
        landmark_erasures[old_lm_id] = 3; // merged

        for (const auto& [kf_id, obs_idx] : obs_copy) {
            auto kf = getKeyframe(kf_id);
            if (!kf || obs_idx >= kf->landmark_ids.size())
                continue;
            // Check whether new_lm already observed in kf
            bool already_in_kf = false;
            for (const auto& [nkf, nidx] : new_lm->observations) {
                if (nkf == kf_id) {
                    already_in_kf = true;
                    break;
                }
            }
            if (already_in_kf) {
                kf->landmark_ids[obs_idx] = 0;
                ++kf->landmark_revision;
                dirty_keyframes.insert(kf_id);
            } else {
                kf->landmark_ids[obs_idx] = new_lm_id;
                ++kf->landmark_revision;
                new_lm->observations.emplace_back(kf_id, obs_idx);
                dirty_keyframes.insert(kf_id);
            }
        }
        new_lm->descriptor_dirty = true;
        updateLandmarkGeometry(*new_lm);
        dirty_landmarks.insert(new_lm_id);
    }

    void SlamMap::eraseKeyframe(const uint32_t kf_id, const bool invalidate_trajectory) {
        auto it = keyframes.find(kf_id);
        if (it == keyframes.end() || !it->second || it->second->loop_anchor || kf_id <= 2)
            return;
        eraseKeyframeImpl(kf_id, invalidate_trajectory);
    }

    void SlamMap::recordLoop(uint32_t i, uint32_t j, const Sim3& i_from_j) {
        if (i < j)
            loop_measurements[{j, i}] = i_from_j.inverse();
        else
            loop_measurements[{i, j}] = i_from_j;
    }

    void SlamMap::discardComponent(const std::unordered_set<uint32_t>& ids) {
        if (ids.empty())
            return;
        // Remove records before ordinary culling can reparent them into another gauge.
        std::erase_if(trajectory, [&](const auto& rec) { return ids.contains(rec.ref_kf_id); });
        truncateTrajectory(trajectory.size());
        std::erase_if(provenance, [&](const auto& link) {
            return ids.contains(link.kf_a) || ids.contains(link.kf_b);
        });
        for (const auto id : ids) {
            if (const auto kf = getKeyframe(id)) {
                for (const auto peer : kf->loop_edges)
                    if (auto other = getKeyframe(peer))
                        other->loop_edges.erase(id);
                eraseKeyframeImpl(id, true);
            }
        }
        // Only removals in the compacted prefix shift the first unvisited slot.
        const auto prefix_end = keyframe_order.begin() + std::min(compaction_cursor_, keyframe_order.size());
        compaction_cursor_ = std::count_if(keyframe_order.begin(), prefix_end,
                                           [&](uint32_t id) { return !ids.contains(id); });
        std::erase_if(keyframe_order, [&](uint32_t id) { return ids.contains(id); });
        std::erase_if(loop_measurements, [&](const auto& item) {
            return ids.contains(item.first.first) || ids.contains(item.first.second);
        });
        bumpGeometryVersion();
    }

    void SlamMap::eraseKeyframeImpl(const uint32_t kf_id, const bool invalidate_trajectory) {
        auto it = keyframes.find(kf_id);
        auto kf = it->second;

        // Re-parent any tracked trajectory records referencing this keyframe so
        // their resolved poses remain coherent after culling.
        const uint32_t new_parent = (kf->spanning_parent != 0 && getKeyframe(kf->spanning_parent))
                                        ? kf->spanning_parent
                                        : (kf->ordered_covisibles.empty() ? 0 : kf->ordered_covisibles.front().first);
        const auto parent_kf = new_parent ? getKeyframe(new_parent) : nullptr;
        if (const auto traj_it = trajectory_by_ref_kf.find(kf_id); traj_it != trajectory_by_ref_kf.end()) {
            const auto indices = std::move(traj_it->second);
            trajectory_by_ref_kf.erase(traj_it);
            auto* parent_bucket = parent_kf ? &trajectory_by_ref_kf[parent_kf->id] : nullptr;
            for (const size_t idx : indices) {
                if (idx >= trajectory.size())
                    continue;
                auto& rec = trajectory[idx];
                if (rec.ref_kf_id != kf_id)
                    continue;
                if (invalidate_trajectory && rec.clip_id == kf->clip_id && rec.frame_id == kf->frame_id) {
                    rec.pruned = true;
                    rec.ref_kf_id = 0;
                    publication_reset = true;
                    dirty_trajectory_indices.insert(idx);
                    continue;
                }
                const SE3 pose_cw = rec.rel_pose_from_ref * kf->pose_cw;
                if (parent_kf) {
                    // Keep cached_pose_cw untouched in its epoch frame when re-parenting so
                    // resolveTrajectoryPoses() never mixes online and post-BA coordinates.
                    rec.ref_kf_id = parent_kf->id;
                    rec.rel_pose_from_ref = pose_cw * parent_kf->pose_cw.inverse();
                    parent_bucket->push_back(idx);
                } else {
                    // Detached pose: tag with a sentinel epoch so online-epoch interval
                    // smoothing does not double-apply shifts before advanceWarpEpoch().
                    rec.cached_pose_cw = pose_cw;
                    rec.pose_epoch = std::numeric_limits<uint64_t>::max();
                    rec.ref_kf_id = 0;
                }
                dirty_trajectory_indices.insert(idx);
            }
        }

        // Re-attach spanning tree children to parent.
        if (parent_kf) {
            parent_kf->spanning_children.erase(kf_id);
            for (const uint32_t child_id : kf->spanning_children) {
                if (auto child = getKeyframe(child_id)) {
                    child->spanning_parent = parent_kf->id;
                    parent_kf->spanning_children.insert(child_id);
                }
            }
        }
        // Detach all observations
        for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
            if (kf->landmark_ids[i] != 0)
                removeObservation(kf_id, static_cast<uint32_t>(i));
        }
        // Detach covisibility edges from neighbors
        for (const auto& [other_id, w] : kf->covisibility) {
            if (auto other = getKeyframe(other_id)) {
                other->covisibility.erase(kf_id);
                std::erase_if(other->ordered_covisibles, [&](const auto& p) { return p.first == kf_id; });
                dirty_keyframes.insert(other_id);
                dirty_covisibility_keyframes.insert(other_id);
            }
        }
        const uint64_t erased_pair = kf->frame_id;
        kf->erased = true;
        place_db.remove(kf_id);
        keyframes.erase(it);
        spatial_dirty_ids.insert(kf_id);
        dirty_keyframes.erase(kf_id);
        dirty_pose_keyframes.erase(kf_id);
        dirty_covisibility_keyframes.erase(kf_id);
        removed_keyframes.insert(kf_id);
        removed_keyframe_pairs.insert(erased_pair);
    }

    void SlamMap::updateLandmarkGeometry(Landmark& lm) {
        if (lm.erased || lm.observations.empty())
            return;

        // Gather viewing directions (and descriptors only when the observation set changed).
        const bool need_desc = lm.descriptor_dirty;
        std::vector<const uint8_t*> descs;
        if (need_desc)
            descs.reserve(lm.observations.size());
        std::vector<Eigen::Vector3d> view_dirs;
        view_dirs.reserve(std::min<size_t>(lm.observations.size(), 16));
        Eigen::Vector3d normal_sum = Eigen::Vector3d::Zero();
        double min_d = std::numeric_limits<double>::infinity();
        double max_d = 0.0;
        size_t valid_views = 0;

        for (const auto& [kf_id, obs_idx] : lm.observations) {
            const auto kf = getKeyframe(kf_id);
            if (!kf || obs_idx >= kf->observations.size())
                continue;
            const auto& obs = kf->observations[obs_idx];
            const SE3 T_wc = kf->pose_cw.inverse();
            const Eigen::Vector3d sensor_w = T_wc * obs.rig_origin;
            const Eigen::Vector3d vec = lm.position - sensor_w;
            const double dist = vec.norm();
            if (dist > 1e-4 && std::isfinite(dist)) {
                const Eigen::Vector3d unit_dir = vec / dist;
                normal_sum += unit_dir;
                if (view_dirs.size() < 16)
                    view_dirs.push_back(unit_dir);
                const double scale_factor = std::max(0.5, double(obs.sigma_px));
                min_d = std::min(min_d, dist / (scale_factor * 2.5));
                max_d = std::max(max_d, dist * scale_factor * 2.5);
                ++valid_views;
            }
            if (need_desc)
                descs.push_back(kf->descRow(obs_idx));
        }

        if (valid_views > 0 && normal_sum.squaredNorm() > 1e-12) {
            lm.mean_normal = normal_sum.normalized();
            lm.min_dist = std::max(0.01, min_d);
            lm.max_dist = std::max(lm.min_dist * 4.0, max_d);
            double min_cos = 1.0;
            for (size_t a = 0; a < view_dirs.size(); ++a) {
                for (size_t b = a + 1; b < view_dirs.size(); ++b) {
                    min_cos = std::min(min_cos, view_dirs[a].dot(view_dirs[b]));
                }
            }
            lm.max_parallax_deg = view_dirs.size() >= 2
                                      ? float(std::acos(std::clamp(min_cos, -1.0, 1.0)) * (180.0 / std::numbers::pi))
                                      : 0.0f;
        }

        if (!need_desc)
            return;
        if (descs.size() == 1) {
            std::memcpy(lm.descriptor.data(), descs[0], kRootSiftDim);
        } else if (descs.size() > 1) {
            // Pick the medoid descriptor (highest median dot product with all other observations).
            const size_t m = std::min<size_t>(descs.size(), 16);
            size_t best_idx = 0;
            int64_t best_score = std::numeric_limits<int64_t>::min();
            for (size_t i = 0; i < m; ++i) {
                int64_t sum = 0;
                for (size_t j = 0; j < m; ++j) {
                    if (i != j)
                        sum += dotUint8x128(descs[i], descs[j]);
                }
                if (sum > best_score) {
                    best_score = sum;
                    best_idx = i;
                }
            }
            std::memcpy(lm.descriptor.data(), descs[best_idx], kRootSiftDim);
        }
        lm.descriptor_dirty = false;
    }

    void SlamMap::updateCovisibility(const uint32_t kf_id) {
        auto kf = getKeyframe(kf_id);
        if (!kf)
            return;
        std::unordered_map<uint32_t, uint32_t> counts;
        for (const uint32_t lm_id : kf->landmark_ids) {
            if (lm_id == 0)
                continue;
            const auto lm = getLandmark(lm_id);
            if (!lm)
                continue;
            for (const auto& [other_id, oidx] : lm->observations) {
                if (other_id != kf_id)
                    ++counts[other_id];
            }
        }

        auto previous_edges = std::move(kf->covisibility);
        kf->covisibility.clear();
        constexpr uint32_t kMinCovisWeight = 12;
        kf->ordered_covisibles.clear();
        uint32_t best_other = 0;
        uint32_t best_weight = 0;
        for (const auto& [other_id, w] : counts) {
            if (!getKeyframe(other_id))
                continue;
            if (w > best_weight) {
                best_weight = w;
                best_other = other_id;
            }
            if (w >= kMinCovisWeight) {
                kf->covisibility[other_id] = w;
                kf->ordered_covisibles.emplace_back(other_id, w);
            }
        }
        if (kf->ordered_covisibles.empty() && best_other != 0) {
            kf->covisibility[best_other] = best_weight;
            kf->ordered_covisibles.emplace_back(best_other, best_weight);
        }
        std::sort(kf->ordered_covisibles.begin(), kf->ordered_covisibles.end(),
                  [](const auto& a, const auto& b) {
                      return a.second != b.second ? a.second > b.second : a.first < b.first;
                  });

        // Reciprocal links must reflect the filtered graph, including the
        // strongest-neighbor fallback, rather than all nonzero counts.
        for (const auto& [old_other, w] : previous_edges) {
            if (!kf->covisibility.contains(old_other)) {
                if (auto other = getKeyframe(old_other)) {
                    other->covisibility.erase(kf_id);
                    std::erase_if(other->ordered_covisibles, [&](const auto& p) { return p.first == kf_id; });
                    dirty_keyframes.insert(old_other);
                    dirty_covisibility_keyframes.insert(old_other);
                }
            }
        }

        // Symmetrically update neighbors.
        for (const auto& [other_id, w] : kf->ordered_covisibles) {
            auto other = getKeyframe(other_id);
            if (!other)
                continue;
            other->covisibility[kf_id] = w;
            bool found = false;
            for (auto& entry : other->ordered_covisibles) {
                if (entry.first == kf_id) {
                    entry.second = w;
                    found = true;
                    break;
                }
            }
            if (!found)
                other->ordered_covisibles.emplace_back(kf_id, w);
            std::sort(other->ordered_covisibles.begin(), other->ordered_covisibles.end(),
                      [](const auto& a, const auto& b) {
                          return a.second != b.second ? a.second > b.second : a.first < b.first;
                      });
            dirty_keyframes.insert(other_id);
            dirty_covisibility_keyframes.insert(other_id);
        }

        // Attach to spanning tree if not yet attached and not root.
        if (kf->id != kf->spanning_root && kf->spanning_parent == 0 && best_other != 0) {
            if (auto parent = getKeyframe(best_other)) {
                kf->spanning_parent = parent->id;
                kf->spanning_root = parent->spanning_root;
                parent->spanning_children.insert(kf->id);
            }
        }
        dirty_keyframes.insert(kf_id);
        dirty_covisibility_keyframes.insert(kf_id);
    }

    void SlamMap::recordProvenance(const uint32_t kf_a, const uint32_t obs_a,
                                   const uint32_t kf_b, const uint32_t obs_b,
                                   const LinkOrigin origin, const float sigma_a, const float sigma_b) {
        if (kf_a == kf_b)
            return;
        // Keep provenance bounded so very long sessions stay fast & lean.
        constexpr size_t kMaxProvenance = 120000;
        if (provenance.size() >= kMaxProvenance)
            return;
        const uint64_t id = next_prov_id++;
        provenance.push_back({id, id, kf_a, kf_b, obs_a, obs_b, origin, sigma_a, sigma_b});
    }

    void SlamMap::recordTrackedPose(const uint64_t frame_id, const double timestamp,
                                    const uint32_t ref_kf_id, const SE3& pose_cw,
                                    const bool starts_segment, const uint32_t clip_id,
                                    const uint8_t mono_camera_index, const TrackedPoseMeta* meta,
                                    std::vector<TrackedPoseAnchor> anchors) {
        TrackedPoseRecord rec;
        rec.frame_id = frame_id;
        rec.clip_id = clip_id;
        rec.mono_camera_index = mono_camera_index;
        rec.timestamp = timestamp;
        if (meta) {
            rec.source_local_timestamp = meta->source_local_timestamp;
            rec.source_pts = meta->source_pts;
            rec.source_image_width = meta->source_image_width;
            rec.source_image_height = meta->source_image_height;
            rec.display_rotation = meta->display_rotation;
            rec.sharpness = meta->sharpness;
            rec.source_image_path = meta->source_image_path;
            rec.source_mask_path = meta->source_mask_path;
            rec.sensor_subframe_R = meta->sensor_subframe_R;
        }
        rec.ref_kf_id = ref_kf_id;
        rec.cached_pose_cw = pose_cw;
        rec.pose_epoch = warp_epoch;
        rec.starts_segment = starts_segment;
        rec.anchors = std::move(anchors);
        if (const auto ref = getKeyframe(ref_kf_id)) {
            rec.rel_pose_from_ref = pose_cw * ref->pose_cw.inverse();
        }
        const size_t idx = trajectory.size();
        trajectory.push_back(std::move(rec));
        if (ref_kf_id != 0)
            trajectory_by_ref_kf[ref_kf_id].push_back(idx);
    }

    void SlamMap::markKeyframePoseDirty(const uint32_t kf_id) {
        spatial_dirty_ids.insert(kf_id);
        dirty_keyframes.insert(kf_id);
        dirty_pose_keyframes.insert(kf_id);
    }

    void SlamMap::rebindLastTrajectoryKeyframe(const uint64_t frame_id, const uint32_t new_kf_id) {
        if (trajectory.empty() || trajectory.back().frame_id != frame_id)
            return;
        const size_t idx = trajectory.size() - 1;
        auto& rec = trajectory.back();
        const uint32_t old_ref = rec.ref_kf_id;
        if (old_ref != new_kf_id) {
            if (old_ref != 0) {
                if (auto it = trajectory_by_ref_kf.find(old_ref); it != trajectory_by_ref_kf.end()) {
                    auto& bucket = it->second;
                    if (!bucket.empty() && bucket.back() == idx)
                        bucket.pop_back();
                    else
                        std::erase(bucket, idx);
                    if (bucket.empty())
                        trajectory_by_ref_kf.erase(it);
                }
            }
            rec.ref_kf_id = new_kf_id;
            if (new_kf_id != 0)
                trajectory_by_ref_kf[new_kf_id].push_back(idx);
        }
        rec.rel_pose_from_ref = SE3{};
        rec.anchors.clear();
        rec.anchors.shrink_to_fit();
        dirty_trajectory_indices.insert(idx);
    }

    void SlamMap::truncateTrajectory(const size_t new_size) {
        if (new_size > trajectory.size())
            return;
        trajectory.resize(new_size);
        trajectory_by_ref_kf.clear();
        for (size_t i = 0; i < trajectory.size(); ++i) {
            if (trajectory[i].ref_kf_id != 0)
                trajectory_by_ref_kf[trajectory[i].ref_kf_id].push_back(i);
        }
        dirty_trajectory_indices.clear();
        publication_reset = true;
    }

    SE3 SlamMap::resolvePose(const TrackedPoseRecord& rec) const {
        if (rec.ref_kf_id != 0) {
            if (const auto ref = getKeyframe(rec.ref_kf_id)) {
                return rec.rel_pose_from_ref * ref->pose_cw;
            }
        }
        return rec.cached_pose_cw;
    }

    std::vector<SE3> SlamMap::resolveTrajectoryPoses() const {
        size_t base = 0;
        return resolveTrajectoryPosesFrom(0, base);
    }

    bool SlamMap::resolveTrajectoryPosesWithLookup(const std::vector<TrackedPoseRecord>& traj,
                                                   const size_t start_idx,
                                                   const size_t kf_hint_count,
                                                   const KeyframePoseLookupFn& lookup_kf,
                                                   std::vector<SE3>& out_resolved,
                                                   size_t& out_base_idx,
                                                   const std::function<bool()>& should_abort) {
        const size_t n = traj.size();
        if (n == 0 || start_idx >= n) {
            out_base_idx = n;
            out_resolved.clear();
            return !should_abort || !should_abort();
        }
        if (should_abort && should_abort())
            return false;

        // Walk back from start_idx to include the immediately preceding surviving keyframe
        // so interval smoothing for any frame at or after start_idx matches full resolution.
        size_t base = std::min(start_idx, n - 1);
        size_t walk_steps = 0;
        while (base > 0) {
            if (should_abort && (walk_steps++ & 1023u) == 0 && should_abort())
                return false;
            const auto& rec = traj[base];
            if (!rec.pruned && rec.ref_kf_id != 0) {
                SE3 kf_pose;
                uint32_t kf_clip = 0;
                uint64_t kf_frame = 0;
                if (lookup_kf(rec.ref_kf_id, kf_pose, kf_clip, kf_frame) && kf_clip == rec.clip_id &&
                    kf_frame == rec.frame_id) {
                    break;
                }
            }
            --base;
        }
        out_base_idx = base;

        const size_t count = n - base;
        out_resolved.resize(count);

        std::vector<size_t> kf_indices;
        kf_indices.reserve(std::min(kf_hint_count, count));
        for (size_t i = base; i < n; ++i) {
            if (should_abort && ((i - base) & 1023u) == 0 && should_abort())
                return false;
            const auto& rec = traj[i];
            SE3 kf_pose;
            uint32_t kf_clip = 0;
            uint64_t kf_frame = 0;
            if (rec.ref_kf_id != 0 && lookup_kf(rec.ref_kf_id, kf_pose, kf_clip, kf_frame)) {
                out_resolved[i - base] = rec.rel_pose_from_ref * kf_pose;
                if (!rec.pruned && kf_clip == rec.clip_id && kf_frame == rec.frame_id)
                    kf_indices.push_back(i);
            } else {
                out_resolved[i - base] = rec.cached_pose_cw;
            }
        }
        if (kf_indices.size() < 2)
            return !should_abort || !should_abort();

        // Sim(3)-consistent bidirectional SE(3) interval smoothing between consecutive surviving
        // keyframes so Global BA / loop closure adjustments propagate continuously to non-KF frames
        // while preserving exact high-frequency frame-to-frame camera motion.
        for (size_t k = 0; k + 1 < kf_indices.size(); ++k) {
            if (should_abort && (k & 63u) == 0 && should_abort())
                return false;
            const size_t ia = kf_indices[k];
            const size_t ib = kf_indices[k + 1];
            if (ib <= ia + 1)
                continue;
            const auto& rec_a = traj[ia];
            const auto& rec_b = traj[ib];
            if (rec_a.clip_id != rec_b.clip_id || rec_a.pose_epoch != rec_b.pose_epoch)
                continue;
            bool segment_break = false;
            for (size_t i = ia + 1; i <= ib; ++i) {
                if (should_abort && ((i - ia) & 1023u) == 0 && should_abort())
                    return false;
                if (traj[i].starts_segment || traj[i].clip_id != rec_a.clip_id) {
                    segment_break = true;
                    break;
                }
            }
            if (segment_break)
                continue;

            SE3 T_a_post;
            SE3 T_b_post;
            uint32_t clip_a = 0, clip_b = 0;
            uint64_t frame_a = 0, frame_b = 0;
            if (!lookup_kf(rec_a.ref_kf_id, T_a_post, clip_a, frame_a) ||
                !lookup_kf(rec_b.ref_kf_id, T_b_post, clip_b, frame_b)) {
                continue;
            }
            const SE3& T_a_onl = rec_a.cached_pose_cw;
            const SE3& T_b_onl = rec_b.cached_pose_cw;
            if (!T_a_post.R.allFinite() || !T_a_post.t.allFinite() ||
                !T_b_post.R.allFinite() || !T_b_post.t.allFinite() ||
                !T_a_onl.R.allFinite() || !T_a_onl.t.allFinite() ||
                !T_b_onl.R.allFinite() || !T_b_onl.t.allFinite()) {
                continue;
            }

            const double d_onl = (T_b_onl.center() - T_a_onl.center()).norm();
            const double d_post = (T_b_post.center() - T_a_post.center()).norm();
            double s_ab = 1.0;
            if (d_onl > 1e-4 && d_post > 1e-4 && std::isfinite(d_onl) && std::isfinite(d_post))
                s_ab = std::clamp(d_post / d_onl, 0.25, 4.0);

            // Check endpoint discrepancy under Sim(3) propagation; skip smoothing on huge reloc jumps.
            SE3 dT_ba_onl = T_b_onl * T_a_onl.inverse();
            dT_ba_onl.t *= s_ab;
            const SE3 T_b_pred = dT_ba_onl * T_a_post;
            const Eigen::Matrix<double, 6, 1> end_err = logSE3(T_b_post * T_b_pred.inverse());
            const double end_rot_rad = end_err.head<3>().norm();
            const double end_trans = (T_b_post.center() - T_b_pred.center()).norm();
            if (!end_err.allFinite() || end_rot_rad > 0.35 || end_trans > std::max(0.75 * d_post, 0.25))
                continue;

            const double dt_ab = rec_b.timestamp - rec_a.timestamp;
            const SE3 T_a_onl_inv = T_a_onl.inverse();
            const SE3 T_b_onl_inv = T_b_onl.inverse();
            for (size_t i = ia + 1; i < ib; ++i) {
                if (should_abort && ((i - ia) & 255u) == 0 && should_abort())
                    return false;
                const auto& rec = traj[i];
                if (rec.pruned || rec.pose_epoch != rec_a.pose_epoch ||
                    !rec.cached_pose_cw.R.allFinite() || !rec.cached_pose_cw.t.allFinite()) {
                    continue;
                }
                const double alpha =
                    (dt_ab > 1e-6)
                        ? std::clamp((rec.timestamp - rec_a.timestamp) / dt_ab, 0.0, 1.0)
                        : (double(i - ia) / double(ib - ia));
                SE3 dT_ia = rec.cached_pose_cw * T_a_onl_inv;
                SE3 dT_ib = rec.cached_pose_cw * T_b_onl_inv;
                dT_ia.t *= s_ab;
                dT_ib.t *= s_ab;
                const SE3 P_fwd = dT_ia * T_a_post;
                const SE3 P_bwd = dT_ib * T_b_post;
                const Eigen::Matrix<double, 6, 1> xi = logSE3(P_bwd * P_fwd.inverse());
                if (!xi.allFinite())
                    continue;
                const SE3 blended = expSE3(alpha * xi) * P_fwd;
                if (blended.R.allFinite() && blended.t.allFinite())
                    out_resolved[i - base] = blended;
            }
        }
        return !should_abort || !should_abort();
    }

    bool SlamMap::prepareAdvancedWarpEpoch(std::vector<TrackedPoseRecord>& traj,
                                           const uint64_t next_warp_epoch,
                                           const size_t kf_hint_count,
                                           const KeyframePoseLookupFn& lookup_kf,
                                           const std::function<bool()>& should_abort) {
        if (traj.empty())
            return !should_abort || !should_abort();
        std::vector<SE3> resolved;
        size_t base_idx = 0;
        if (!resolveTrajectoryPosesWithLookup(traj, 0, kf_hint_count, lookup_kf, resolved, base_idx, should_abort))
            return false;
        for (size_t i = 0; i < traj.size(); ++i) {
            if (should_abort && (i & 1023u) == 0 && should_abort())
                return false;
            auto& rec = traj[i];
            if (rec.pruned)
                continue;
            if (resolved[i].R.allFinite() && resolved[i].t.allFinite()) {
                rec.cached_pose_cw = resolved[i];
                SE3 ref_pose;
                uint32_t ref_clip = 0;
                uint64_t ref_frame = 0;
                if (rec.ref_kf_id != 0 && lookup_kf(rec.ref_kf_id, ref_pose, ref_clip, ref_frame))
                    rec.rel_pose_from_ref = resolved[i] * ref_pose.inverse();
                rec.pose_epoch = next_warp_epoch;
            }
        }
        return !should_abort || !should_abort();
    }

    std::vector<SE3> SlamMap::resolveTrajectoryPosesFrom(const size_t start_idx, size_t& out_base_idx) const {
        std::vector<SE3> resolved;
        const auto live_lookup = [this](const uint32_t kf_id, SE3& out_pose, uint32_t& out_clip,
                                        uint64_t& out_frame) -> bool {
            const auto kf = getKeyframe(kf_id);
            if (!kf || kf->erased)
                return false;
            out_pose = kf->pose_cw;
            out_clip = kf->clip_id;
            out_frame = kf->frame_id;
            return true;
        };
        (void)resolveTrajectoryPosesWithLookup(trajectory, start_idx, keyframes.size(), live_lookup, resolved,
                                               out_base_idx);
        return resolved;
    }

    void SlamMap::rescaleWorld(const double scale) {
        for (auto& [id, kf] : keyframes) {
            if (!kf)
                continue;
            kf->pose_cw.t *= scale;
            if (!kf->erased)
                markKeyframePoseDirty(kf->id);
        }
        for (auto& [id, lm] : landmarks) {
            if (!lm || lm->erased)
                continue;
            lm->position *= scale;
            updateLandmarkGeometry(*lm);
            dirty_landmarks.insert(lm->id);
        }
        rescaleCameraUnits([&](uint32_t) { return scale; });
        for (auto& rec : trajectory) {
            rec.rel_pose_from_ref.t *= scale;
            rec.cached_pose_cw.t *= scale;
        }
        advanceWarpEpoch();
        publication_reset = true;
        bumpGeometryVersion();
    }

    void SlamMap::advanceWarpEpoch() {
        const uint64_t next_epoch = warp_epoch + 1;
        const auto live_lookup = [this](const uint32_t kf_id, SE3& out_pose, uint32_t& out_clip,
                                        uint64_t& out_frame) -> bool {
            const auto kf = getKeyframe(kf_id);
            if (!kf || kf->erased)
                return false;
            out_pose = kf->pose_cw;
            out_clip = kf->clip_id;
            out_frame = kf->frame_id;
            return true;
        };
        (void)prepareAdvancedWarpEpoch(trajectory, next_epoch, keyframes.size(), live_lookup);
        warp_epoch = next_epoch;
    }

    SlamMap::TrajectoryRefineStats SlamMap::refineTrajectoryAgainstMap(
        const CameraModel& camera,
        std::unordered_map<uint32_t, ClipPoseCounts>* by_clip,
        const TrajectoryRsDeskew* rs_deskew) {
        if (by_clip)
            by_clip->clear();
        TrajectoryRefineStats stats;
        const size_t n = trajectory.size();
        if (n == 0)
            return stats;
        const bool use_rs_deskew =
            rs_deskew != nullptr && std::isfinite(rs_deskew->readout_s) &&
            std::abs(rs_deskew->readout_s) > 1e-6 && static_cast<bool>(rs_deskew->omega_rig_at);

        const auto init_poses = resolveTrajectoryPoses();
        std::vector<SE3> final_poses = init_poses;

        // Collect surviving keyframe indices and segment IDs along the trajectory for local baseline computation.
        std::vector<size_t> kf_indices;
        std::vector<uint8_t> is_kf_rec(n, 0);
        std::vector<uint32_t> segment_id(n, 0);
        uint32_t cur_seg = 0;
        kf_indices.reserve(keyframes.size());
        for (size_t i = 0; i < n; ++i) {
            const auto& rec = trajectory[i];
            if (i > 0 && (rec.starts_segment || rec.clip_id != trajectory[i - 1].clip_id))
                ++cur_seg;
            segment_id[i] = cur_seg;
            if (rec.pruned || rec.ref_kf_id == 0)
                continue;
            if (const auto kf = getKeyframe(rec.ref_kf_id);
                kf && !kf->erased && kf->clip_id == rec.clip_id && kf->frame_id == rec.frame_id) {
                kf_indices.push_back(i);
                is_kf_rec[i] = 1;
            }
        }

        std::vector<double> kf_baselines;
        kf_baselines.reserve(kf_indices.size());
        for (size_t k = 0; k + 1 < kf_indices.size(); ++k) {
            const size_t ia = kf_indices[k];
            const size_t ib = kf_indices[k + 1];
            if (segment_id[ia] != segment_id[ib])
                continue;
            const double d = (init_poses[ib].center() - init_poses[ia].center()).norm();
            if (std::isfinite(d) && d > 1e-4)
                kf_baselines.push_back(d);
        }
        double med_kf_baseline = 0.25;
        if (!kf_baselines.empty()) {
            const size_t mid = kf_baselines.size() / 2;
            std::nth_element(kf_baselines.begin(), kf_baselines.begin() + mid, kf_baselines.end());
            med_kf_baseline = kf_baselines[mid];
        }

        std::vector<size_t> work_indices;
        work_indices.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (!trajectory[i].pruned && !is_kf_rec[i])
                work_indices.push_back(i);
        }
        stats.total_non_kf = work_indices.size();

        auto resolve_landmark = [&](uint32_t lm_id) -> std::shared_ptr<Landmark> {
            for (int hop = 0; hop < 32; ++hop) {
                const auto it = landmark_replacements.find(lm_id);
                if (it == landmark_replacements.end() || it->second == lm_id)
                    break;
                lm_id = it->second;
            }
            const auto lm = getLandmark(lm_id);
            if (!lm || lm->erased || !lm->position.allFinite())
                return nullptr;
            return lm;
        };

        auto local_baseline_for = [&](size_t idx) -> double {
            if (kf_indices.size() < 2)
                return med_kf_baseline;
            const auto it = std::upper_bound(kf_indices.begin(), kf_indices.end(), idx);
            if (it != kf_indices.begin() && it != kf_indices.end()) {
                const size_t ia = *(it - 1);
                const size_t ib = *it;
                if (segment_id[ia] == segment_id[ib]) {
                    const double d = (init_poses[ib].center() - init_poses[ia].center()).norm();
                    if (std::isfinite(d) && d > 1e-4)
                        return d;
                }
            }
            return med_kf_baseline;
        };

        auto bracket_pose_for = [&](size_t idx) -> std::optional<SE3> {
            if (kf_indices.size() < 2)
                return std::nullopt;
            const auto it = std::upper_bound(kf_indices.begin(), kf_indices.end(), idx);
            if (it == kf_indices.begin() || it == kf_indices.end())
                return std::nullopt;
            const size_t ia = *(it - 1);
            const size_t ib = *it;
            if (segment_id[ia] != segment_id[idx] || segment_id[ib] != segment_id[idx])
                return std::nullopt;
            const double dt = trajectory[ib].timestamp - trajectory[ia].timestamp;
            if (!(dt > 1e-6 && dt <= 2.0))
                return std::nullopt;
            const double u = (trajectory[idx].timestamp - trajectory[ia].timestamp) / dt;
            if (!(u > 0.0 && u < 1.0))
                return std::nullopt;
            const SE3& A = init_poses[ia];
            const SE3& B = init_poses[ib];
            if (!A.R.allFinite() || !A.t.allFinite() || !B.R.allFinite() || !B.t.allFinite())
                return std::nullopt;
            const Eigen::Quaterniond qa(A.R), qb(B.R);
            SE3 interp;
            interp.R = qa.slerp(u, qb).toRotationMatrix();
            interp.t = -interp.R * ((1.0 - u) * A.center() + u * B.center());
            if (!interp.R.allFinite() || !interp.t.allFinite())
                return std::nullopt;
            return interp;
        };

        std::vector<uint8_t> accepted(work_indices.size(), 0);
        std::vector<double> err_before_med(work_indices.size(), -1.0);
        std::vector<double> err_after_med(work_indices.size(), -1.0);
        std::vector<size_t> valid_obs_cnt(work_indices.size(), 0);
        std::vector<size_t> init_proj_cnt(work_indices.size(), 0);

        // Precompute per-frame deskew angular and world linear velocities cleanly before
        // parallel_for using the exact same immediate-neighbor central-difference rule as
        // tracker.cpp::estimateTrajectoryKinematics (Astra P1.14) so non-KF refinement,
        // landmark deskew, and exported rolling-shutter.json stay strictly consistent.
        std::vector<std::optional<Eigen::Vector3d>> rs_omega_by_traj;
        std::vector<std::optional<Eigen::Vector3d>> rs_vel_world_by_traj;
        if (use_rs_deskew) {
            rs_omega_by_traj.resize(n);
            rs_vel_world_by_traj.resize(n);
            constexpr double kMinVelDt = 1e-4;
            constexpr double kMaxVelDt = 0.5;
            constexpr double kMaxSpeedMps = 25.0;
            for (const size_t idx : work_indices) {
                const auto& rec = trajectory[idx];
                if (auto w = rs_deskew->omega_rig_at(rec.clip_id, rec.timestamp); w && w->allFinite()) {
                    rs_omega_by_traj[idx] = *w;
                }
                const uint32_t seg = segment_id[idx];
                const double t0 = rec.timestamp;
                size_t prev_idx = idx;
                bool has_prev = false;
                for (size_t j = idx; j-- > 0;) {
                    if (segment_id[j] != seg)
                        break;
                    if (trajectory[j].pruned || !std::isfinite(trajectory[j].timestamp))
                        continue;
                    const double dt_side = t0 - trajectory[j].timestamp;
                    if (dt_side > kMaxVelDt)
                        break;
                    if (dt_side >= kMinVelDt) {
                        prev_idx = j;
                        has_prev = true;
                        break;
                    }
                }
                size_t next_idx = idx;
                bool has_next = false;
                for (size_t j = idx + 1; j < n; ++j) {
                    if (segment_id[j] != seg)
                        break;
                    if (trajectory[j].pruned || !std::isfinite(trajectory[j].timestamp))
                        continue;
                    const double dt_side = trajectory[j].timestamp - t0;
                    if (dt_side > kMaxVelDt)
                        break;
                    if (dt_side >= kMinVelDt) {
                        next_idx = j;
                        has_next = true;
                        break;
                    }
                }
                size_t a = idx, b = idx;
                if (has_prev && has_next &&
                    (trajectory[next_idx].timestamp - trajectory[prev_idx].timestamp) <= kMaxVelDt) {
                    a = prev_idx;
                    b = next_idx;
                } else if (has_prev) {
                    a = prev_idx;
                } else if (has_next) {
                    b = next_idx;
                }
                if (a != b) {
                    const double dt = trajectory[b].timestamp - trajectory[a].timestamp;
                    if (dt >= kMinVelDt && dt <= kMaxVelDt &&
                        init_poses[a].R.allFinite() && init_poses[a].t.allFinite() &&
                        init_poses[b].R.allFinite() && init_poses[b].t.allFinite()) {
                        const Eigen::Vector3d v_w = (init_poses[b].center() - init_poses[a].center()) / dt;
                        if (v_w.allFinite() && v_w.norm() <= kMaxSpeedMps)
                            rs_vel_world_by_traj[idx] = v_w;
                    }
                }
            }
        }
        auto resolve_anchor_pixel = [&](const size_t traj_idx, const unsigned sensor,
                                        const TrackedPoseAnchor& a,
                                        const Eigen::Vector3d& lm_pos,
                                        Eigen::Vector2d& out_px) -> bool {
            const Eigen::Vector2d raw_px(double(a.u), double(a.v));
            if (!raw_px.allFinite())
                return false;
            if (!use_rs_deskew) {
                out_px = raw_px;
                return true;
            }
            const auto& w_opt = rs_omega_by_traj[traj_idx];
            if (!w_opt)
                return false;
            const double h = double(std::max(1, camera.height(sensor)));
            const double dt_row = rs_deskew->readout_s * (raw_px.y() / h - 0.5);
            const auto b_raw_opt = camera.unprojectSensor(sensor, raw_px);
            if (!b_raw_opt)
                return false;
            const Eigen::Matrix3d& R_sr = camera.R_sr(sensor);
            const Eigen::Vector3d w_s = R_sr * (*w_opt);
            const Eigen::Vector3d b_rot = (expSO3(w_s * dt_row) * (*b_raw_opt)).normalized();
            Eigen::Vector3d b_gs = b_rot;
            if (const auto& v_w_opt = rs_vel_world_by_traj[traj_idx];
                v_w_opt && lm_pos.allFinite()) {
                const SE3& pose0 = init_poses[traj_idx];
                const Eigen::Vector3d o_s_rig = camera.sensorOriginInRig(sensor);
                const Eigen::Vector3d v_rig_in_rig = pose0.R * (*v_w_opt);
                const Eigen::Vector3d v_s = R_sr * (v_rig_in_rig + w_opt->cross(o_s_rig));
                const Eigen::Vector3d C_s_0 = pose0.center() + pose0.R.transpose() * o_s_rig;
                const Eigen::Vector3d v_s_w = pose0.R.transpose() * (R_sr.transpose() * v_s);
                const Eigen::Vector3d C_s_dt = C_s_0 + v_s_w * dt_row;
                const double d = (lm_pos - C_s_dt).norm();
                const Eigen::Vector3d shift_s = v_s * dt_row;
                if (std::isfinite(d) && d >= 0.25 && d <= 200.0 &&
                    shift_s.allFinite() && shift_s.norm() < 0.25 * d) {
                    const Eigen::Vector3d p_s_gs = d * b_rot + shift_s;
                    if (p_s_gs.allFinite() && p_s_gs.norm() > 1e-6)
                        b_gs = p_s_gs.normalized();
                }
            }
            return camera.projectSensor(sensor, b_gs, out_px, true) && out_px.allFinite();
        };

        constexpr double kRadToDegLocal = 180.0 / std::numbers::pi;
        constexpr double kMedianErrorTolerancePx = 0.05;
        if (!work_indices.empty()) {
            tbb::parallel_for(
                tbb::blocked_range<size_t>(0, work_indices.size(), 8),
                [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t wi = range.begin(); wi < range.end(); ++wi) {
                        const size_t idx = work_indices[wi];
                        const auto& rec = trajectory[idx];
                        const SE3& init_pose = init_poses[idx];
                        if (!init_pose.R.allFinite() || !init_pose.t.allFinite())
                            continue;
                        if (use_rs_deskew && !rs_omega_by_traj[idx])
                            continue;

                        std::vector<PoseOnlyObs> obs;
                        obs.reserve(rec.anchors.size());
                        std::vector<double> pre_errs;
                        pre_errs.reserve(rec.anchors.size());
                        for (const auto& a : rec.anchors) {
                            const auto lm = resolve_landmark(a.lm_id);
                            if (!lm)
                                continue;
                            const unsigned sensor = camera.isRig() ? unsigned(a.sensor) : unsigned(rec.mono_camera_index);
                            Eigen::Vector2d px;
                            if (!resolve_anchor_pixel(idx, sensor, a, lm->position, px))
                                continue;
                            Eigen::Vector2d uv_pre;
                            if (camera.projectRig(sensor, init_pose * lm->position, uv_pre, false)) {
                                const double e = (uv_pre - px).norm();
                                if (std::isfinite(e))
                                    pre_errs.push_back(e);
                            }
                            const double iv = 1.0 / std::max(0.25, double(a.sigma_px) * double(a.sigma_px));
                            obs.push_back({lm->position, px, sensor, iv, false});
                        }
                        valid_obs_cnt[wi] = obs.size();
                        init_proj_cnt[wi] = pre_errs.size();
                        if (!pre_errs.empty()) {
                            const size_t mid = pre_errs.size() / 2;
                            std::nth_element(pre_errs.begin(), pre_errs.begin() + mid, pre_errs.end());
                            err_before_med[wi] = pre_errs[mid];
                        }
                        if (obs.size() < 12)
                            continue;

                        const auto bracket_pose = bracket_pose_for(idx);
                        auto median_err_for = [&](const SE3& pose) -> std::pair<size_t, double> {
                            std::vector<double> errs;
                            errs.reserve(obs.size());
                            for (const auto& o : obs) {
                                Eigen::Vector2d uv;
                                if (camera.projectRig(o.sensor, pose * o.world, uv, false)) {
                                    const double e = (uv - o.pixel).norm();
                                    if (std::isfinite(e))
                                        errs.push_back(e);
                                }
                            }
                            if (errs.empty())
                                return {0, std::numeric_limits<double>::infinity()};
                            const size_t mid = errs.size() / 2;
                            std::nth_element(errs.begin(), errs.begin() + mid, errs.end());
                            return {errs.size(), errs[mid]};
                        };

                        // Prefer the post-BA neighbor-KF bracket when init_pose has degraded
                        // reprojection (e.g. stale pre-loop-closure or pruned-KF reference).
                        std::vector<SE3> seeds;
                        seeds.reserve(2);
                        if (bracket_pose) {
                            const auto [n_br, e_br] = median_err_for(*bracket_pose);
                            const bool br_better =
                                (n_br >= obs.size() / 2) &&
                                (pre_errs.size() < obs.size() / 2 ||
                                 (std::isfinite(e_br) && err_before_med[wi] >= 0.0 && e_br + 0.5 < err_before_med[wi]));
                            if (br_better) {
                                seeds.push_back(*bracket_pose);
                                seeds.push_back(init_pose);
                            } else {
                                seeds.push_back(init_pose);
                                seeds.push_back(*bracket_pose);
                            }
                        } else {
                            seeds.push_back(init_pose);
                        }

                        const size_t min_inliers =
                            obs.size() >= 24 ? std::max<size_t>(20, obs.size() / 2)
                                             : std::max<size_t>(12, (obs.size() * 3 + 3) / 4);
                        const double max_rmse_px =
                            obs.size() >= 24 ? (camera.isMultiCameraRig() ? 4.0 : 2.5)
                                             : (camera.isMultiCameraRig() ? 3.0 : 2.0);
                        const double max_shift = 3.0 * std::max({local_baseline_for(idx), med_kf_baseline, 1e-2});

                        auto within_motion_gate = [&](const SE3& cand, const SE3& ref) -> bool {
                            const double rot_deg =
                                Eigen::AngleAxisd(cand.R * ref.R.transpose()).angle() * kRadToDegLocal;
                            const double shift = (cand.center() - ref.center()).norm();
                            return std::isfinite(rot_deg) && rot_deg <= 15.0 &&
                                   std::isfinite(shift) && shift <= max_shift;
                        };

                        // When rolling-shutter deskew is active, pair rotation-free pose optimization
                        // with a scale-normalized translation prior around the smoothed trajectory
                        // (Astra SLAM P0.2: eliminates intermittent 0.45 deg angular spikes while
                        // preserving the 1.3 cm positional accuracy of the smoothed trajectory).
                        std::optional<PositionPrior> rs_pos_prior;
                        if (use_rs_deskew) {
                            // Keep arbitrary-unit monocular maps scale-invariant (Astra SLAM P1):
                            // apply the 5 mm metric floor only on calibrated rigs.
                            const double metric_floor = camera.isRig() ? 0.005 : 0.0;
                            const double sigma_t =
                                std::max(metric_floor, 0.03 * std::max(local_baseline_for(idx), med_kf_baseline));
                            if (sigma_t > 1e-9) {
                                rs_pos_prior = PositionPrior{
                                    .center_prior = init_pose.center(),
                                    .inv_var = 1.0 / (sigma_t * sigma_t),
                                    .huber_delta = 3.0,
                                };
                            }
                        }

                        for (const SE3& seed : seeds) {
                            for (auto& o : obs)
                                o.outlier = false;
                            const auto opt = optimizePoseOnly(camera, seed, obs, std::nullopt, 10, rs_pos_prior);
                            if (opt.inliers < min_inliers || !std::isfinite(opt.rmse_px) || opt.rmse_px > max_rmse_px ||
                                !opt.pose_cw.R.allFinite() || !opt.pose_cw.t.allFinite()) {
                                continue;
                            }
                            const bool motion_ok =
                                (obs.size() < 24 && bracket_pose)
                                    ? within_motion_gate(opt.pose_cw, *bracket_pose)
                                    : (within_motion_gate(opt.pose_cw, init_pose) ||
                                       (bracket_pose && within_motion_gate(opt.pose_cw, *bracket_pose)));
                            if (!motion_ok)
                                continue;

                            std::vector<double> pre_inlier_errs, post_errs;
                            pre_inlier_errs.reserve(opt.inliers);
                            post_errs.reserve(opt.inliers);
                            for (const auto& o : obs) {
                                if (o.outlier)
                                    continue;
                                Eigen::Vector2d uv_pre, uv_post;
                                if (camera.projectRig(o.sensor, init_pose * o.world, uv_pre, false)) {
                                    const double ep = (uv_pre - o.pixel).norm();
                                    if (std::isfinite(ep))
                                        pre_inlier_errs.push_back(ep);
                                }
                                if (camera.projectRig(o.sensor, opt.pose_cw * o.world, uv_post, false)) {
                                    const double e = (uv_post - o.pixel).norm();
                                    if (std::isfinite(e))
                                        post_errs.push_back(e);
                                }
                            }
                            if (post_errs.empty())
                                continue;
                            std::nth_element(post_errs.begin(), post_errs.begin() + post_errs.size() / 2, post_errs.end());
                            const double med_post = post_errs[post_errs.size() / 2];
                            if (pre_inlier_errs.size() * 2 >= opt.inliers) {
                                std::nth_element(pre_inlier_errs.begin(),
                                                 pre_inlier_errs.begin() + pre_inlier_errs.size() / 2,
                                                 pre_inlier_errs.end());
                                const double med_pre_inl = pre_inlier_errs[pre_inlier_errs.size() / 2];
                                // Under RS deskew, require strict visual improvement over the already-smoothed
                                // trajectory; otherwise retain the original tolerance gate.
                                const bool regressed = use_rs_deskew
                                                           ? (med_post + kMedianErrorTolerancePx >= med_pre_inl)
                                                           : (med_post > med_pre_inl + kMedianErrorTolerancePx);
                                if (regressed)
                                    continue;
                                err_before_med[wi] = med_pre_inl;
                            } else if (use_rs_deskew) {
                                // Require matched before/after visual evidence before modifying a finite RS pose (Astra P1).
                                continue;
                            }
                            err_after_med[wi] = med_post;
                            final_poses[idx] = opt.pose_cw;
                            accepted[wi] = 1;
                            break;
                        }
                    }
                });
        }

        // Bridge rejected/unrefined non-KF runs bracketed by trusted poses within the same continuous
        // segment when the fallback pose disagrees with the post-BA map or spikes off the bracket.
        std::vector<uint8_t> trusted = is_kf_rec;
        std::vector<size_t> idx_to_wi(n, work_indices.size());
        for (size_t wi = 0; wi < work_indices.size(); ++wi) {
            const size_t idx = work_indices[wi];
            idx_to_wi[idx] = wi;
            if (accepted[wi])
                trusted[idx] = 1;
        }
        std::vector<double> trusted_steps;
        trusted_steps.reserve(n);
        for (size_t i = 1; i < n; ++i) {
            if (!trusted[i - 1] || !trusted[i] || segment_id[i - 1] != segment_id[i])
                continue;
            const SE3& p0 = final_poses[i - 1];
            const SE3& p1 = final_poses[i];
            if (!p0.R.allFinite() || !p0.t.allFinite() || !p1.R.allFinite() || !p1.t.allFinite())
                continue;
            const double d = (p1.center() - p0.center()).norm();
            if (std::isfinite(d) && d > 1e-6)
                trusted_steps.push_back(d);
        }
        const bool has_med_step = trusted_steps.size() >= 10;
        double med_step = 0.0;
        if (has_med_step) {
            const size_t mid = trusted_steps.size() / 2;
            std::nth_element(trusted_steps.begin(), trusted_steps.begin() + mid, trusted_steps.end());
            med_step = trusted_steps[mid];
        }
        // Demote isolated 1-frame refined non-KF V-spikes (large out-and-back excursion relative to
        // both immediate trusted neighbors) in a two-pass read-only sweep so adjacent spikes or
        // loop-closure seams are never order-dependent.
        if (has_med_step) {
            // A monocular map can have arbitrary units. Use the observed step and
            // chord for refined poses, retaining the absolute floor for rigs.
            const double spike_floor = camera.isRig() ? 0.04 : 0.0;
            std::vector<uint8_t> spike_cand(n, 0);
            for (size_t i = 1; i + 1 < n; ++i) {
                if (is_kf_rec[i] || trajectory[i].pruned || !trusted[i])
                    continue;
                if (!trusted[i - 1] || !trusted[i + 1] ||
                    segment_id[i - 1] != segment_id[i] || segment_id[i] != segment_id[i + 1])
                    continue;
                const double dt_adj = trajectory[i + 1].timestamp - trajectory[i - 1].timestamp;
                if (!(dt_adj > 1e-6 && dt_adj <= 0.5))
                    continue;
                const SE3& P0 = final_poses[i - 1];
                const SE3& P1 = final_poses[i];
                const SE3& P2 = final_poses[i + 1];
                if (!P0.R.allFinite() || !P0.t.allFinite() || !P1.R.allFinite() || !P1.t.allFinite() ||
                    !P2.R.allFinite() || !P2.t.allFinite())
                    continue;
                const double d01 = (P1.center() - P0.center()).norm();
                const double d12 = (P2.center() - P1.center()).norm();
                const double chord_adj = (P2.center() - P0.center()).norm();
                const double u = (trajectory[i].timestamp - trajectory[i - 1].timestamp) / dt_adj;
                const Eigen::Vector3d c_mid = (1.0 - u) * P0.center() + u * P2.center();
                const double dev_mid = (P1.center() - c_mid).norm();
                const double spike_thresh = std::max({4.0 * med_step, 2.5 * chord_adj, spike_floor});
                if (d01 > spike_thresh && d12 > spike_thresh && dev_mid > spike_thresh)
                    spike_cand[i] = 1;
            }
            const std::vector<uint8_t> orig_trusted = trusted;
            // In mono keep the refined pose until the bracket wins on visual support.
            const auto demote = [&](size_t i) {
                if (camera.isRig())
                    accepted[idx_to_wi[i]] = 0;
                trusted[i] = 0;
            };
            for (size_t i = 1; i + 1 < n;) {
                if (!spike_cand[i]) {
                    ++i;
                    continue;
                }
                size_t run_end = i;
                while (run_end + 1 < n - 1 && spike_cand[run_end + 1] &&
                       segment_id[run_end + 1] == segment_id[i]) {
                    ++run_end;
                }
                if (run_end == i) {
                    demote(i);
                } else {
                    // Contiguous candidate run (e.g., alternating A->B->A->B->A excursion): evaluate each
                    // member against linear interpolation between the outer trusted poses [L, R] and demote
                    // inconsistent members before bridging.
                    const size_t L = i - 1;
                    const size_t R = run_end + 1;
                    const double dt_out = trajectory[R].timestamp - trajectory[L].timestamp;
                    if (orig_trusted[L] && orig_trusted[R] &&
                        segment_id[L] == segment_id[i] && segment_id[R] == segment_id[i] &&
                        dt_out > 1e-6 && dt_out <= 1.5 &&
                        final_poses[L].R.allFinite() && final_poses[L].t.allFinite() &&
                        final_poses[R].R.allFinite() && final_poses[R].t.allFinite()) {
                        const Eigen::Vector3d cL = final_poses[L].center();
                        const Eigen::Vector3d cR = final_poses[R].center();
                        const double chord_out = (cR - cL).norm();
                        const double run_thresh = std::max({4.0 * med_step, 1.5 * chord_out, spike_floor});
                        for (size_t k = i; k <= run_end; ++k) {
                            const double uk = (trajectory[k].timestamp - trajectory[L].timestamp) / dt_out;
                            const Eigen::Vector3d c_exp = (1.0 - uk) * cL + uk * cR;
                            if ((final_poses[k].center() - c_exp).norm() > run_thresh)
                                demote(k);
                        }
                    }
                }
                i = run_end + 1;
            }
        }
        std::vector<uint8_t> bridged_flag(work_indices.size(), 0);
        size_t left = n;
        for (size_t right = 0; right < n; ++right) {
            if (!trusted[right])
                continue;
            const size_t a = left;
            left = right;
            if (a == n || right <= a + 1 || segment_id[a] != segment_id[right])
                continue;
            const size_t run_len = right - a - 1;
            const double dt = trajectory[right].timestamp - trajectory[a].timestamp;
            if (!(dt > 1e-6 && dt <= 1.5) || run_len > 30)
                continue;
            const SE3& A = final_poses[a];
            const SE3& B = final_poses[right];
            if (!A.R.allFinite() || !A.t.allFinite() || !B.R.allFinite() || !B.t.allFinite())
                continue;
            const double chord = (B.center() - A.center()).norm();
            const double severe_pos_thresh = std::max({0.65 * chord, 0.55 * med_kf_baseline, 0.04});
            const double step_pos_thresh = std::max({0.45 * chord, 4.0 * med_step, 0.03});
            constexpr size_t kMinFallbackSupport = 8;
            const Eigen::Quaterniond qa(A.R), qb(B.R);
            for (size_t i = a + 1; i < right; ++i) {
                if (trajectory[i].pruned)
                    continue;
                // Never overwrite a finite RS smoothed pose without valid gyro data (Astra SLAM P0.2).
                if (use_rs_deskew && !rs_omega_by_traj[i])
                    continue;
                const size_t wi = idx_to_wi[i];
                if (wi >= work_indices.size())
                    continue;
                const double u = (trajectory[i].timestamp - trajectory[a].timestamp) / dt;
                if (!(u > 0.0 && u < 1.0))
                    continue;
                SE3 interp;
                interp.R = qa.slerp(u, qb).toRotationMatrix();
                interp.t = -interp.R * ((1.0 - u) * A.center() + u * B.center());
                if (!interp.R.allFinite() || !interp.t.allFinite())
                    continue;

                const SE3& cur = final_poses[i];
                const bool invalid_cur = !cur.R.allFinite() || !cur.t.allFinite();
                const bool bad_reproj =
                    valid_obs_cnt[wi] >= kMinFallbackSupport &&
                    ((err_before_med[wi] > 4.0) || (init_proj_cnt[wi] * 2 < valid_obs_cnt[wi]));
                bool kinematic_outlier = false;
                bool relative_fallback_spike = false;
                if (!invalid_cur) {
                    const double dev_pos = (cur.center() - interp.center()).norm();
                    const double dev_rot =
                        Eigen::AngleAxisd(cur.R * interp.R.transpose()).angle() * kRadToDegLocal;
                    const bool severe_outlier =
                        !std::isfinite(dev_pos) || !std::isfinite(dev_rot) ||
                        dev_pos > severe_pos_thresh || dev_rot > 12.0;
                    const bool step_spike = has_med_step && dev_pos > step_pos_thresh;
                    kinematic_outlier = severe_outlier || step_spike;
                    // Mono map units can hide an isolated fallback excursion below both
                    // absolute floors. Leave existing recovery cases on their original path.
                    relative_fallback_spike = !accepted[wi] && !kinematic_outlier && !bad_reproj && !camera.isRig() &&
                                              run_len == 1 && dt <= 0.5 && has_med_step && valid_obs_cnt[wi] >= kMinFallbackSupport &&
                                              dev_pos > std::max(4.0 * med_step, 2.5 * chord);
                }
                // Refined spikes already failed the relative motion test above.
                // Neither relative test should require a second absolute distance gate.
                const bool require_visual_gain = accepted[wi] != 0 || relative_fallback_spike;
                if (require_visual_gain || invalid_cur || bad_reproj || kinematic_outlier) {
                    // When sufficient visual anchors project under a finite pose, require bracket
                    // interpolation to actually improve median reprojection error before replacing it
                    // (preserves genuine sharp turns with <12 anchors while keeping kinematic fallback
                    // when visual evidence is insufficient).
                    bool allow_bridge = !require_visual_gain && !use_rs_deskew;
                    if (!invalid_cur && valid_obs_cnt[wi] >= 6) {
                        size_t cur_inliers = 0, interp_inliers = 0;
                        std::vector<double> cur_errs;
                        std::vector<double> interp_errs;
                        cur_errs.reserve(trajectory[i].anchors.size());
                        interp_errs.reserve(trajectory[i].anchors.size());
                        for (const auto& a : trajectory[i].anchors) {
                            const auto lm = resolve_landmark(a.lm_id);
                            if (!lm)
                                continue;
                            const unsigned sensor =
                                camera.isRig() ? unsigned(a.sensor) : unsigned(trajectory[i].mono_camera_index);
                            Eigen::Vector2d px;
                            if (!resolve_anchor_pixel(i, sensor, a, lm->position, px))
                                continue;
                            const auto measure = [&](const SE3& pose, std::vector<double>& errors, size_t& inliers) {
                                Eigen::Vector2d uv;
                                if (!camera.projectRig(sensor, pose * lm->position, uv, require_visual_gain))
                                    return false;
                                const double e2 = (uv - px).squaredNorm();
                                if (!std::isfinite(e2))
                                    return false;
                                errors.push_back(std::sqrt(e2));
                                if (require_visual_gain && e2 < PoseOnlyObs::kInlierChi2 * std::max(0.25, double(a.sigma_px) * a.sigma_px))
                                    ++inliers;
                                return true;
                            };
                            if (!measure(cur, cur_errs, cur_inliers) && require_visual_gain)
                                continue;
                            measure(interp, interp_errs, interp_inliers);
                        }
                        // A fallback has no accepted pose fit. A marginally lower median
                        // alone cannot justify moving it below the normal recovery gates.
                        if (relative_fallback_spike &&
                            (interp_inliers < kMinFallbackSupport || interp_inliers <= cur_inliers ||
                             interp_inliers * 2 < valid_obs_cnt[wi]))
                            continue;
                        if (cur_errs.size() * 2 >= valid_obs_cnt[wi]) {
                            if (interp_errs.size() * 2 < valid_obs_cnt[wi] ||
                                (require_visual_gain && (interp_errs.size() != cur_errs.size() || interp_inliers < cur_inliers))) {
                                allow_bridge = false;
                            } else {
                                std::nth_element(cur_errs.begin(), cur_errs.begin() + cur_errs.size() / 2, cur_errs.end());
                                std::nth_element(interp_errs.begin(),
                                                 interp_errs.begin() + interp_errs.size() / 2,
                                                 interp_errs.end());
                                const double margin = require_visual_gain ? kMedianErrorTolerancePx : 0.0;
                                allow_bridge = interp_errs[interp_errs.size() / 2] + margin < cur_errs[cur_errs.size() / 2];
                            }
                        }
                    }
                    if (allow_bridge) {
                        final_poses[i] = interp;
                        accepted[wi] = 0;
                        bridged_flag[wi] = 1;
                        ++stats.bridged;
                    }
                }
            }
        }

        std::vector<double> all_before, all_after;
        all_before.reserve(work_indices.size());
        all_after.reserve(work_indices.size());
        for (size_t wi = 0; wi < work_indices.size(); ++wi) {
            auto* clip = by_clip ? &(*by_clip)[trajectory[work_indices[wi]].clip_id] : nullptr;
            if (clip)
                ++clip->total;
            if (accepted[wi]) {
                ++stats.refined;
                if (err_before_med[wi] >= 0.0)
                    all_before.push_back(err_before_med[wi]);
                if (err_after_med[wi] >= 0.0)
                    all_after.push_back(err_after_med[wi]);
            } else if (!bridged_flag[wi]) {
                ++stats.fallback;
                if (clip)
                    ++clip->fallback;
            }
        }
        if (!all_before.empty()) {
            const size_t mid = all_before.size() / 2;
            std::nth_element(all_before.begin(), all_before.begin() + mid, all_before.end());
            stats.median_err_before_px = all_before[mid];
        }
        if (!all_after.empty()) {
            const size_t mid = all_after.size() / 2;
            std::nth_element(all_after.begin(), all_after.begin() + mid, all_after.end());
            stats.median_err_after_px = all_after[mid];
        }

        // Write back final poses into both cached_pose_cw & rel_pose_from_ref and advance warp_epoch
        // so resolvePose() and resolveTrajectoryPoses() agree everywhere.
        const uint64_t next_epoch = warp_epoch + 1;
        for (size_t i = 0; i < n; ++i) {
            auto& rec = trajectory[i];
            if (rec.pruned)
                continue;
            if (final_poses[i].R.allFinite() && final_poses[i].t.allFinite()) {
                rec.cached_pose_cw = final_poses[i];
                if (const auto ref = getKeyframe(rec.ref_kf_id); ref && !ref->erased)
                    rec.rel_pose_from_ref = final_poses[i] * ref->pose_cw.inverse();
                rec.pose_epoch = next_epoch;
            }
        }

        // For multi-camera rigs, refine per-sensor poses cleanly using per-sensor keyframe-bracket
        // initialization (avoiding rigid-fallback bias) and light visual-anchor priors so per-frame
        // mount flex and sub-frame sync jitter are absorbed on intermediate tracked frames too.
        if (camera.isMultiCameraRig() && camera.sensorCount() >= 2) {
            const unsigned n_sensors = camera.sensorCount();
            const CameraModel id_cam = camera.withIdentityRigExtrinsics();
            const double max_b = camera.maxPairwiseBaseline();
            const double max_sensor_shift = std::max(0.20, 0.6 * std::max(max_b, 0.1));

            // Precompute per-sensor bracketed initial poses from neighboring keyframes' soft-rig
            // sensor_poses_cw whenever available; fall back to T_sr * final_poses[i].
            auto effective_sensor_pose = [&](const unsigned s, const SE3& rig_pose,
                                             const std::vector<Eigen::Matrix3d>& sub_R) -> SE3 {
                if (s < sub_R.size() && sub_R[s].allFinite()) {
                    const Eigen::Matrix3d& dR = sub_R[s];
                    return SE3{dR * camera.R_sr(s) * rig_pose.R,
                               dR * (camera.R_sr(s) * rig_pose.t + camera.t_sr(s))};
                }
                return SE3{camera.R_sr(s) * rig_pose.R,
                           camera.R_sr(s) * rig_pose.t + camera.t_sr(s)};
            };
            std::vector<std::vector<SE3>> init_sensor_poses(n);
            for (size_t i = 0; i < n; ++i) {
                const auto& rec = trajectory[i];
                if (rec.pruned)
                    continue;
                if (is_kf_rec[i]) {
                    if (const auto kf = getKeyframe(rec.ref_kf_id);
                        kf && !kf->erased && kf->sensor_poses_cw.size() == n_sensors) {
                        init_sensor_poses[i] = kf->sensor_poses_cw;
                        continue;
                    }
                }
                const SE3& rig_pose = final_poses[i];
                if (!rig_pose.R.allFinite() || !rig_pose.t.allFinite())
                    continue;
                init_sensor_poses[i].resize(n_sensors);
                for (unsigned s = 0; s < n_sensors; ++s)
                    init_sensor_poses[i][s] = effective_sensor_pose(s, rig_pose, rec.sensor_subframe_R);
            }
            // Interpolate each sensor's flex smoothly across bracketing soft-rig keyframes so even
            // frames without enough anchors inherit continuous per-sensor geometry.
            for (size_t k = 0; k + 1 < kf_indices.size(); ++k) {
                const size_t ia = kf_indices[k];
                const size_t ib = kf_indices[k + 1];
                if (segment_id[ia] != segment_id[ib] || ib <= ia + 1)
                    continue;
                const auto kf_a = getKeyframe(trajectory[ia].ref_kf_id);
                const auto kf_b = getKeyframe(trajectory[ib].ref_kf_id);
                if (!kf_a || !kf_b || kf_a->erased || kf_b->erased ||
                    kf_a->sensor_poses_cw.size() != n_sensors || kf_b->sensor_poses_cw.size() != n_sensors)
                    continue;
                const double dt_ab = trajectory[ib].timestamp - trajectory[ia].timestamp;
                for (unsigned s = 0; s < n_sensors; ++s) {
                    if (!camera.usesSensor(s))
                        continue;
                    const SE3 rig_a = effective_sensor_pose(s, kf_a->pose_cw, kf_a->sensor_subframe_R);
                    const SE3 rig_b = effective_sensor_pose(s, kf_b->pose_cw, kf_b->sensor_subframe_R);
                    const Eigen::Matrix<double, 6, 1> flex_a = logSE3(kf_a->sensor_poses_cw[s] * rig_a.inverse());
                    const Eigen::Matrix<double, 6, 1> flex_b = logSE3(kf_b->sensor_poses_cw[s] * rig_b.inverse());
                    if (!flex_a.allFinite() || !flex_b.allFinite())
                        continue;
                    for (size_t i = ia + 1; i < ib; ++i) {
                        if (init_sensor_poses[i].size() != n_sensors)
                            continue;
                        const double alpha =
                            (dt_ab > 1e-6)
                                ? std::clamp((trajectory[i].timestamp - trajectory[ia].timestamp) / dt_ab, 0.0, 1.0)
                                : (double(i - ia) / double(ib - ia));
                        const SE3 flex_i = expSE3((1.0 - alpha) * flex_a + alpha * flex_b);
                        const SE3 cand = flex_i * init_sensor_poses[i][s];
                        if (cand.R.allFinite() && cand.t.allFinite())
                            init_sensor_poses[i][s] = cand;
                    }
                }
            }

            std::vector<std::vector<SE3>> refined_sensor_poses = init_sensor_poses;
            tbb::parallel_for(
                tbb::blocked_range<size_t>(0, n, 8),
                [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t i = range.begin(); i < range.end(); ++i) {
                        const auto& rec = trajectory[i];
                        if (rec.pruned || is_kf_rec[i] || init_sensor_poses[i].size() != n_sensors ||
                            rec.anchors.empty())
                            continue;
                        if (use_rs_deskew && !rs_omega_by_traj[i])
                            continue;
                        for (unsigned s = 0; s < n_sensors; ++s) {
                            if (!camera.usesSensor(s))
                                continue;
                            const SE3& init_s = init_sensor_poses[i][s];
                            std::vector<PoseOnlyObs> s_obs;
                            for (const auto& a : rec.anchors) {
                                if (unsigned(a.sensor) != s)
                                    continue;
                                const auto lm = resolve_landmark(a.lm_id);
                                if (!lm)
                                    continue;
                                Eigen::Vector2d px;
                                if (!resolve_anchor_pixel(i, s, a, lm->position, px))
                                    continue;
                                const double iv = 1.0 / std::max(0.25, double(a.sigma_px) * double(a.sigma_px));
                                s_obs.push_back({lm->position, px, s, iv, false});
                            }
                            if (s_obs.size() < 14)
                                continue;

                            // Physical rig flex and sync jitter manifest mainly as rotational
                            // deflection (~0.5-1.0 deg) with small center displacement (~5-20 mm).
                            // Keep rotation loose so each sensor absorbs wobble freely, while
                            // holding position tightly to the multi-camera rigid solution so
                            // far-scene views do not drift laterally in translation.
                            const bool well_obs = s_obs.size() >= 28;
                            const double sigma_rot_rad = (well_obs ? 3.5 : 1.5) * (std::numbers::pi / 180.0);
                            const double sigma_pos_m = well_obs ? 0.015 : 0.012;
                            const RotationPrior rp{init_s.R, 1.0 / (sigma_rot_rad * sigma_rot_rad)};
                            const PositionPrior pp{init_s.center(), 1.0 / (sigma_pos_m * sigma_pos_m), 3.0};
                            const auto opt = optimizePoseOnly(id_cam, init_s, s_obs, rp, 12, pp);
                            const size_t min_inl = std::max<size_t>(12, s_obs.size() / 2);
                            if (opt.inliers < min_inl || !std::isfinite(opt.rmse_px) || opt.rmse_px > 3.5 ||
                                !opt.pose_cw.R.allFinite() || !opt.pose_cw.t.allFinite()) {
                                continue;
                            }
                            const double rot_deg =
                                Eigen::AngleAxisd(opt.pose_cw.R * init_s.R.transpose()).angle() * kRadToDegLocal;
                            const double shift = (opt.pose_cw.center() - init_s.center()).norm();
                            if (!std::isfinite(rot_deg) || rot_deg > 6.0 ||
                                !std::isfinite(shift) || shift > max_sensor_shift) {
                                continue;
                            }

                            std::vector<double> pre_e, post_e;
                            pre_e.reserve(opt.inliers);
                            post_e.reserve(opt.inliers);
                            for (const auto& o : s_obs) {
                                if (o.outlier)
                                    continue;
                                Eigen::Vector2d uv0, uv1;
                                if (id_cam.projectRig(s, init_s * o.world, uv0, false))
                                    pre_e.push_back((uv0 - o.pixel).norm());
                                if (id_cam.projectRig(s, opt.pose_cw * o.world, uv1, false))
                                    post_e.push_back((uv1 - o.pixel).norm());
                            }
                            if (post_e.size() < 12 || pre_e.size() < 12)
                                continue;
                            std::nth_element(pre_e.begin(), pre_e.begin() + pre_e.size() / 2, pre_e.end());
                            std::nth_element(post_e.begin(), post_e.begin() + post_e.size() / 2, post_e.end());
                            const double med_pre = pre_e[pre_e.size() / 2];
                            const double med_post = post_e[post_e.size() / 2];
                            const bool improved = use_rs_deskew
                                                      ? (med_post + kMedianErrorTolerancePx < med_pre)
                                                      : (med_post <= med_pre + 0.05);
                            if (med_post <= 2.2 && improved)
                                refined_sensor_poses[i][s] = opt.pose_cw;
                        }
                    }
                });
            for (size_t i = 0; i < n; ++i) {
                if (!refined_sensor_poses[i].empty())
                    trajectory[i].sensor_poses_cw = std::move(refined_sensor_poses[i]);
            }
        }

        warp_epoch = next_epoch;
        publication_reset = true;
        bumpGeometryVersion();
        return stats;
    }

    size_t SlamMap::compactHistoricalKeyframes(const size_t keep_recent) {
        compaction_cursor_ = std::min(compaction_cursor_, keyframe_order.size());
        if (keyframe_order.size() <= keep_recent)
            return 0;
        const size_t cutoff = keyframe_order.size() - keep_recent;
        size_t compacted = 0;
        for (; compaction_cursor_ < cutoff; ++compaction_cursor_) {
            const auto kf = getKeyframe(keyframe_order[compaction_cursor_]);
            if (!kf || kf->compacted)
                continue;
            kf->compactStorage();
            ++compacted;
        }
        return compacted;
    }

    SlamMap::MemoryStats SlamMap::memoryStats() const {
        MemoryStats stats;
        for (const auto& [id, kf] : keyframes) {
            if (!kf || kf->erased)
                continue;
            ++stats.total_keyframes;
            if (kf->compacted)
                ++stats.compacted_keyframes;
            stats.keyframe_descriptor_bytes += kf->descriptors.capacity() * sizeof(uint8_t);
            stats.keyframe_observation_bytes += kf->observations.capacity() * sizeof(Observation);
        }
        for (const auto& [id, lm] : landmarks) {
            if (!lm || lm->erased)
                continue;
            stats.landmark_bytes += sizeof(Landmark) + lm->observations.capacity() * sizeof(std::pair<uint32_t, uint32_t>);
        }
        return stats;
    }

} // namespace lfs::slam::engine
