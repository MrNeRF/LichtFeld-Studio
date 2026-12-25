/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace lfs::slam {

    // Display cameras stay on the configured interval, defaulting to 1.0 s. Depth exposures are a
    // separate inventory: every periodic display sample plus every actual newly
    // inserted SLAM keyframe whose original RGB is still the current frame.
    // Coincident pair_index is captured once. An older init keyframe whose image
    // is no longer current is not synthesized.
    struct RigDepthCaptureRequest {
        bool initialized = false;
        bool lost = false;
        bool last_frame_was_keyframe = false;
        double frame_timestamp = 0;
        uint64_t pair_index = 0;
        double last_display_keyframe_time = -1;
        double last_depth_exposure_time = -1;
        bool pair_already_has_depth_exposure = false;
        bool pair_already_has_display = false;
        bool depth_enabled = true;
        bool pose_valid = true;
    };

    struct RigDepthCapturePlan {
        bool display_interval_consumed = false;
        bool update_display = false;
        bool capture_depth_exposure = false;
        bool coincident_periodic_and_keyframe = false;
        bool skipped_duplicate_depth = false;
        bool skipped_duplicate_display = false;
        const char* depth_source = "";
    };

    inline double rigDisplaySampleInterval(double requested_interval_s) {
        return std::isfinite(requested_interval_s) && requested_interval_s > 0 ? requested_interval_s : 0.5;
    }

    inline bool rigDisplaySampleDue(bool initialized, bool lost, double frame_timestamp,
                                    double last_display_keyframe_time, double interval_s = 0.5) {
        return initialized && !lost &&
               (last_display_keyframe_time < 0 ||
                frame_timestamp - last_display_keyframe_time >= rigDisplaySampleInterval(interval_s));
    }

    inline RigDepthCapturePlan rigPlanDepthCapture(const RigDepthCaptureRequest& r, double interval_s = 0.5) {
        RigDepthCapturePlan plan;
        if (!r.initialized || r.lost || !r.pose_valid)
            return plan;
        const bool display_due = rigDisplaySampleDue(true, false, r.frame_timestamp, r.last_display_keyframe_time, interval_s);
        const double min_kf_depth_spacing = std::min(0.5, 0.5 * rigDisplaySampleInterval(interval_s));
        const bool keyframe_depth_spaced =
            r.last_depth_exposure_time < 0 ||
            (r.frame_timestamp - r.last_depth_exposure_time) >= min_kf_depth_spacing;
        const bool keyframe_due = r.last_frame_was_keyframe && keyframe_depth_spaced;
        plan.display_interval_consumed = display_due;
        plan.update_display = display_due && !r.pair_already_has_display;
        plan.skipped_duplicate_display = display_due && r.pair_already_has_display;
        plan.coincident_periodic_and_keyframe = display_due && keyframe_due;
        const bool want_depth = r.depth_enabled && (display_due || keyframe_due);
        plan.capture_depth_exposure = want_depth && !r.pair_already_has_depth_exposure;
        plan.skipped_duplicate_depth = want_depth && r.pair_already_has_depth_exposure;
        if (plan.capture_depth_exposure) {
            if (plan.coincident_periodic_and_keyframe)
                plan.depth_source = "coincident";
            else if (keyframe_due)
                plan.depth_source = "slam_keyframe";
            else
                plan.depth_source = "periodic";
        }
        return plan;
    }

    inline size_t rigCountUncapturedKeyframePairs(const std::vector<uint64_t>& live_keyframe_pairs,
                                                  const std::unordered_set<uint64_t>& captured_depth_pairs) {
        size_t missing = 0;
        for (const auto pair : live_keyframe_pairs)
            if (!captured_depth_pairs.contains(pair))
                ++missing;
        return missing;
    }

    enum class RigDepthAdmissionKind : uint8_t {
        None = 0,
        VerifiedRevisitEndpoint,
        ActualProvenanceEndpoint,
        TemporalSpacing
    };

    struct RigDepthAdmissionCamera {
        uint32_t id = 0;
        double timestamp = 0;
        unsigned depth_view_index = 0;
        bool depth_rectified = false;
        bool has_anchors = false;
        bool has_image = false;
        bool periodic_depth_sample = true;
        bool gate_supply = true;
        bool sibling_calibrated = false;
        glm::dvec3 center{};
        glm::dvec3 forward{0, 0, 1};
    };

    struct RigDepthAdmissionLink {
        uint32_t view_a = 0;
        uint32_t view_b = 0;
        bool sequential = false;
        bool loop = false;
        float empirical_weight = 0;
    };

    struct RigDepthAdmissionResult {
        uint32_t id = UINT32_MAX;
        RigDepthAdmissionKind kind = RigDepthAdmissionKind::None;
        const char* reason = "none";
        bool updates_periodic_spacing = false;
    };

    inline bool rigDepthAdmissionEligible(const RigDepthAdmissionCamera& camera,
                                          const std::set<uint32_t>& admitted) {
        return camera.id != UINT32_MAX && std::isfinite(camera.timestamp) &&
               !admitted.contains(camera.id) && camera.has_anchors && camera.has_image &&
               (camera.gate_supply || camera.sibling_calibrated);
    }

    struct MonoCoveragePick {
        uint32_t add = UINT32_MAX;
        uint32_t retire = UINT32_MAX;
    };

    // Choose the largest uncovered displacement in position and viewing
    // direction. Use median consecutive translation to remove the map gauge.
    inline MonoCoveragePick monoCoveragePick(const std::vector<RigDepthAdmissionCamera>& cameras,
                                             const std::set<uint32_t>& admitted,
                                             size_t capacity, double gap) {
        std::vector<const RigDepthAdmissionCamera*> selected;
        std::vector<double> steps;
        const RigDepthAdmissionCamera* previous = nullptr;
        for (const auto& c : cameras) {
            if (admitted.contains(c.id))
                selected.push_back(&c);
            if (previous) {
                const double step = glm::length(c.center - previous->center);
                if (std::isfinite(step) && step > 0)
                    steps.push_back(step);
            }
            previous = &c;
        }
        if (selected.empty() || capacity == 0)
            return {};
        double spacing = 1;
        if (!steps.empty()) {
            auto mid = steps.begin() + steps.size() / 2;
            std::nth_element(steps.begin(), mid, steps.end());
            spacing = *mid;
        }
        auto distance = [spacing](const auto& a, const auto& b) {
            // A change of viewing direction by one radian covers roughly
            // a working neighborhood even when rotating in place.
            return glm::length(a.center - b.center) / spacing +
                   8 * glm::length(a.forward - b.forward);
        };
        MonoCoveragePick pick;
        double best = 0;
        for (const auto& c : cameras) {
            if (!rigDepthAdmissionEligible(c, admitted))
                continue;
            double closest = std::numeric_limits<double>::infinity();
            double time_gap = closest;
            for (const auto* a : selected) {
                closest = std::min(closest, distance(c, *a));
                time_gap = std::min(time_gap, std::abs(a->timestamp - c.timestamp));
            }
            if (closest < 1 && time_gap < gap)
                continue;
            if (closest > best) {
                pick.add = c.id;
                best = closest;
            }
        }
        if (selected.size() >= capacity) {
            // Replacement must at least double the minimum spacing of
            // the replaced pair. This prevents repeated eviction/reload.
            double redundant = best / 2;
            for (size_t i = 1; i + 1 < selected.size(); ++i)
                for (const auto* a : selected) {
                    if (a == selected[i])
                        continue;
                    const double d = distance(*a, *selected[i]);
                    if (d < redundant) {
                        pick.retire = selected[i]->id;
                        redundant = d;
                    }
                }
            if (pick.retire == UINT32_MAX)
                return {};
        }
        return pick;
    }

    inline double rigDepthAdmissionHole(const std::vector<double>& sorted_face_times, double timestamp) {
        double hole = std::numeric_limits<double>::infinity();
        const auto next = std::lower_bound(sorted_face_times.begin(), sorted_face_times.end(), timestamp);
        if (next != sorted_face_times.end())
            hole = *next - timestamp;
        if (next != sorted_face_times.begin())
            hole = std::min(hole, timestamp - *std::prev(next));
        return hole;
    }

    // One missing camera per lens per pop. Sequential provenance endpoints use
    // their exact published depth-view IDs. Periodic faces fill the widest
    // temporal gap first; extra provenance admissions do not move periodic spacing.
    inline RigDepthAdmissionResult rigSelectDepthAdmission(
        const std::vector<RigDepthAdmissionCamera>& cameras, const std::set<uint32_t>& admitted,
        const std::vector<RigDepthAdmissionLink>& links, uint32_t revisit_a, uint32_t revisit_b, double gap,
        double last_admitted_time, const std::map<unsigned, double>& rig_last_admitted_time,
        bool prefer_provenance = true, const std::vector<uint32_t>& sequential_endpoint_ids = {}) {
        (void)rig_last_admitted_time;
        std::unordered_map<uint32_t, const RigDepthAdmissionCamera*> by_id;
        by_id.reserve(cameras.size());
        for (const auto& camera : cameras)
            by_id[camera.id] = &camera;
        const auto eligible = [&](uint32_t id) -> const RigDepthAdmissionCamera* {
            const auto found = by_id.find(id);
            if (found == by_id.end() || !rigDepthAdmissionEligible(*found->second, admitted))
                return nullptr;
            return found->second;
        };
        const auto lens = [](const RigDepthAdmissionCamera& camera) {
            return camera.depth_rectified ? camera.depth_view_index / 6 : 0u;
        };
        std::map<unsigned, size_t> admitted_by_lens;
        std::unordered_map<unsigned, std::vector<double>> face_times;
        std::vector<double> mono_times;
        for (const auto id : admitted) {
            const auto found = by_id.find(id);
            if (found != by_id.end()) {
                ++admitted_by_lens[lens(*found->second)];
                if (found->second->depth_rectified)
                    face_times[found->second->depth_view_index].push_back(found->second->timestamp);
                else
                    mono_times.push_back(found->second->timestamp);
            }
        }
        for (auto& [face, times] : face_times)
            std::sort(times.begin(), times.end());
        if (mono_times.empty() && last_admitted_time >= 0)
            mono_times.push_back(last_admitted_time);
        std::sort(mono_times.begin(), mono_times.end());
        const auto rig_hole = [&](const RigDepthAdmissionCamera& camera) {
            const auto ft = face_times.find(camera.depth_view_index);
            return ft == face_times.end() ? std::numeric_limits<double>::infinity()
                                          : rigDepthAdmissionHole(ft->second, camera.timestamp);
        };
        const auto earlier = [&](const RigDepthAdmissionCamera* a, const RigDepthAdmissionCamera* b) {
            if (!b)
                return true;
            const auto la = lens(*a), lb = lens(*b);
            if (la != lb && admitted_by_lens[la] != admitted_by_lens[lb])
                return admitted_by_lens[la] < admitted_by_lens[lb];
            if (a->timestamp != b->timestamp)
                return a->timestamp < b->timestamp;
            if (a->depth_view_index % 6 != b->depth_view_index % 6)
                return a->depth_view_index % 6 < b->depth_view_index % 6;
            if (la != lb)
                return (la + admitted.size() % 2) % 2 < (lb + admitted.size() % 2) % 2;
            return a->id < b->id;
        };
        const RigDepthAdmissionCamera* revisit = nullptr;
        for (const uint32_t id : {revisit_a, revisit_b}) {
            if (const auto* camera = eligible(id); camera && earlier(camera, revisit))
                revisit = camera;
        }
        if (revisit)
            return {revisit->id, RigDepthAdmissionKind::VerifiedRevisitEndpoint, "verified_revisit_endpoint", false};
        std::map<unsigned, const RigDepthAdmissionCamera*> sequential, temporal;
        // Monocular endpoints outlive the bounded auxiliary observation-row log.
        // They authorize inference only; graph construction still requires real links.
        for (const uint32_t id : sequential_endpoint_ids) {
            const auto* camera = eligible(id);
            if (camera && earlier(camera, sequential[lens(*camera)]))
                sequential[lens(*camera)] = camera;
        }
        for (const auto& link : links) {
            if (!link.sequential || !(link.empirical_weight > 0.f) || !std::isfinite(link.empirical_weight) ||
                link.view_a == link.view_b)
                continue;
            for (const uint32_t id : {link.view_a, link.view_b}) {
                const auto* camera = eligible(id);
                if (!camera)
                    continue;
                if (camera->depth_rectified && rig_hole(*camera) < 0.85 * gap)
                    continue;
                if (earlier(camera, sequential[lens(*camera)]))
                    sequential[lens(*camera)] = camera;
            }
        }
        std::map<unsigned, std::pair<double, const RigDepthAdmissionCamera*>> widest;
        for (const auto& camera : cameras) {
            if (!camera.periodic_depth_sample || !rigDepthAdmissionEligible(camera, admitted))
                continue;
            if (camera.depth_rectified) {
                const double hole = rig_hole(camera);
                if (hole < gap)
                    continue;
                auto& [best_hole, best] = widest[lens(camera)];
                const bool better =
                    !best || hole > best_hole ||
                    (hole == best_hole &&
                     (camera.timestamp > best->timestamp ||
                      (camera.timestamp == best->timestamp &&
                       (camera.depth_view_index % 6 < best->depth_view_index % 6 ||
                        (camera.depth_view_index % 6 == best->depth_view_index % 6 && camera.id < best->id)))));
                if (better) {
                    best_hole = hole;
                    best = &camera;
                }
                continue;
            }
            const double mono_hole = mono_times.empty()
                                         ? std::numeric_limits<double>::infinity()
                                         : rigDepthAdmissionHole(mono_times, camera.timestamp);
            if (admitted.size() >= 2 && mono_hole < gap)
                continue;
            if (earlier(&camera, temporal[lens(camera)]))
                temporal[lens(camera)] = &camera;
        }
        for (const auto& [l, entry] : widest)
            temporal[l] = entry.second;
        const RigDepthAdmissionCamera* selected = nullptr;
        bool selected_provenance = false;
        std::set<unsigned> lenses;
        for (const auto& [index, camera] : sequential)
            if (camera)
                lenses.insert(index);
        for (const auto& [index, camera] : temporal)
            if (camera)
                lenses.insert(index);
        for (const auto index : lenses) {
            const bool use_provenance = sequential[index] && (prefer_provenance || !temporal[index]);
            const auto* camera = use_provenance ? sequential[index] : temporal[index];
            if (!camera)
                continue;
            if (!selected) {
                selected = camera;
                selected_provenance = use_provenance;
                continue;
            }
            const auto la = lens(*camera), lb = lens(*selected);
            if (la != lb && admitted_by_lens[la] != admitted_by_lens[lb]) {
                if (admitted_by_lens[la] < admitted_by_lens[lb]) {
                    selected = camera;
                    selected_provenance = use_provenance;
                }
                continue;
            }
            if (!use_provenance && !selected_provenance && camera->depth_rectified && selected->depth_rectified) {
                const double ha = rig_hole(*camera), hb = rig_hole(*selected);
                if (ha != hb) {
                    if (ha > hb) {
                        selected = camera;
                        selected_provenance = use_provenance;
                    }
                    continue;
                }
            }
            if (earlier(camera, selected)) {
                selected = camera;
                selected_provenance = use_provenance;
            }
        }
        if (selected) {
            if (selected_provenance)
                return {selected->id, RigDepthAdmissionKind::ActualProvenanceEndpoint, "actual_provenance_endpoint",
                        false};
            return {selected->id, RigDepthAdmissionKind::TemporalSpacing, "temporal_spacing", true};
        }
        return {};
    }

    struct RigNeighborhoodView {
        uint32_t id = 0;
        double timestamp = 0;
    };

    struct RigNeighborhoodLink {
        uint32_t view_a = 0;
        uint32_t view_b = 0;
        bool sequential = false;
        bool loop = false;
        float empirical_weight = 0;
        uint64_t observation_id = 0;
    };

    struct RigNeighborhoodReservation {
        bool have_loop = false;
        bool have_sequential = false;
        uint32_t loop_a = 0, loop_b = 0;
        uint32_t sequential_a = 0, sequential_b = 0;
    };

    inline uint64_t rigUnorderedViewKey(uint32_t a, uint32_t b) {
        const uint32_t lo = std::min(a, b), hi = std::max(a, b);
        return (uint64_t(lo) << 32) | uint64_t(hi);
    }

    // Loop keeps the existing latest-then-information rule and 2 s age cut.
    // Sequential reserves one exact published pair nearest the current focus.
    // No landmark-adjacency substitute; missing endpoints are not replaced.
    inline RigNeighborhoodReservation rigReserveProvenanceNeighborhood(
        const std::vector<RigNeighborhoodView>& accepted, const std::vector<RigNeighborhoodLink>& links, double focus) {
        RigNeighborhoodReservation out;
        std::unordered_map<uint32_t, double> timestamps;
        timestamps.reserve(accepted.size());
        for (const auto& view : accepted)
            timestamps[view.id] = view.timestamp;
        struct Agg {
            uint32_t a = 0, b = 0;
            double information = 0;
            double latest = -1;
            double focus_distance = std::numeric_limits<double>::infinity();
        };
        std::unordered_map<uint64_t, Agg> loops, sequential;
        for (const auto& link : links) {
            if (!(link.empirical_weight > 0.f) || !std::isfinite(link.empirical_weight) ||
                !link.observation_id || link.view_a == link.view_b)
                continue;
            if (!timestamps.contains(link.view_a) || !timestamps.contains(link.view_b))
                continue;
            if (!link.loop && !link.sequential)
                continue;
            const auto latest = std::max(timestamps[link.view_a], timestamps[link.view_b]);
            if (link.loop && latest < focus - 2.0)
                continue;
            auto& dest = link.loop ? loops : sequential;
            auto& agg = dest[rigUnorderedViewKey(link.view_a, link.view_b)];
            agg.a = link.view_a;
            agg.b = link.view_b;
            agg.latest = latest;
            agg.focus_distance = std::abs(latest - focus);
            agg.information += double(link.empirical_weight) * link.empirical_weight;
        }
        if (!loops.empty()) {
            const auto best = std::max_element(loops.begin(), loops.end(), [](const auto& a, const auto& b) {
                if (a.second.latest != b.second.latest)
                    return a.second.latest < b.second.latest;
                if (a.second.information != b.second.information)
                    return a.second.information < b.second.information;
                return a.first > b.first;
            });
            out.have_loop = true;
            out.loop_a = best->second.a;
            out.loop_b = best->second.b;
        }
        if (!sequential.empty()) {
            const auto best = std::max_element(sequential.begin(), sequential.end(), [](const auto& a, const auto& b) {
                if (a.second.focus_distance != b.second.focus_distance)
                    return a.second.focus_distance > b.second.focus_distance;
                if (a.second.information != b.second.information)
                    return a.second.information < b.second.information;
                return a.first > b.first;
            });
            if (!out.have_loop || rigUnorderedViewKey(out.loop_a, out.loop_b) != best->first) {
                out.have_sequential = true;
                out.sequential_a = best->second.a;
                out.sequential_b = best->second.b;
            }
        }
        return out;
    }

} // namespace lfs::slam
