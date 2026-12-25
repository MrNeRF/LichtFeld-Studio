/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/camera_views.hpp"
#include "core/exif.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::training {
    struct HoldoutAppearanceFrame {
        const lfs::core::Camera* camera;
        bool training;
        lfs::core::PhotoExif exif{};
    };

    struct HoldoutAppearanceSelection {
        int left_uid;
        int right_uid;
        int camera_id;
        float fraction;
        std::optional<double> exif_difference;
    };

    class HoldoutAppearanceIndex {
    public:
        explicit HoldoutAppearanceIndex(const std::vector<HoldoutAppearanceFrame>& capture) {
            using namespace std::chrono;
            std::map<std::pair<int, local_days>, Group> days;
            std::map<std::pair<int, std::filesystem::path>, Group> folders;
            // A split photograph has a single exposure and occupies one position
            // in capture order. Only representative view IDs enter the index.
            std::map<std::pair<int, int>, int> representatives;
            for (const auto& frame : capture) {
                const auto key = std::pair{frame.camera->camera_id(), frame.camera->photograph_uid()};
                auto [it, first] = representatives.try_emplace(key, frame.camera->uid());
                if (!first)
                    it->second = std::min(it->second, frame.camera->uid());
            }
            for (const auto& frame : capture) {
                const int id = frame.camera->camera_id();
                const int representative = representatives.at({id, frame.camera->photograph_uid()});
                if (frame.camera->uid() != representative) {
                    siblings_.emplace(frame.camera->uid(), representative);
                    continue;
                }
                if (frame.exif.capture_time)
                    days[{id, floor<std::chrono::days>(*frame.exif.capture_time)}].push_back(&frame);
                // The positions of all photographs contribute to filename-based interpolation.
                folders[{id, frame.camera->image_path().parent_path().lexically_normal()}].push_back(&frame);
            }
            for (auto& [_, group] : days)
                index_group(group, true);
            for (auto& [_, group] : folders)
                index_group(group, false);
        }

        // Independently calibrated photos can have unique camera identifiers.
        // Use the closest training frustum in the same folder and lens family.
        // Pose and calibration are available at inference without a target image.
        void add_pose_neighbors(const std::vector<HoldoutAppearanceFrame>& capture, float radius) {
            if (!(radius > 0.f))
                return;
            struct Pose {
                const lfs::core::Camera* camera;
                std::vector<float> center;
                std::vector<float> rotation;
                float focal;
                core::CameraModelType model;
            };
            std::vector<Pose> train, queries;
            for (const auto& frame : capture) {
                const auto* c = frame.camera;
                if (siblings_.contains(c->uid()) || frame.exif.capture_time || c->camera_width() <= 0 || c->focal_x() <= 0)
                    continue;
                Pose pose{c, c->cam_position().cpu().to_vector(), c->R().cpu().to_vector(),
                          c->focal_x() / c->camera_width(), c->camera_model_type()};
                if (c->is_undistort_prepared() && is_view(c->undistort_params()) && pose.rotation.size() == 9) {
                    const auto& p = c->undistort_params();
                    pose.model = p.model_type;
                    pose.focal = p.src_fx / p.src_width;
                    const auto chart = pose.rotation;
                    for (int j = 0; j < 3; ++j)
                        pose.rotation[6 + j] = p.view_rotation[6] * chart[j] + p.view_rotation[7] * chart[3 + j] + p.view_rotation[8] * chart[6 + j];
                }
                if (pose.center.size() == 3 && pose.rotation.size() == 9)
                    (frame.training ? train : queries).push_back(std::move(pose));
            }
            for (const auto& q : queries) {
                if (selections_.contains(q.camera->uid()))
                    continue;
                float best = std::numeric_limits<float>::infinity();
                for (const auto& t : train) {
                    if (q.model != t.model ||
                        q.camera->image_path().parent_path() != t.camera->image_path().parent_path() ||
                        std::abs(std::log(q.focal / t.focal)) > 0.1f)
                        continue;
                    float score = 0.f;
                    for (int j = 0; j < 3; ++j) {
                        const float dx = (q.center[j] - t.center[j]) / radius;
                        const float dd = q.rotation[6 + j] - t.rotation[6 + j];
                        score += dx * dx + dd * dd;
                    }
                    if (score < best || (score == best && selections_.contains(q.camera->uid()) && t.camera->uid() < selections_.at(q.camera->uid()).left_uid)) {
                        best = score;
                        selections_[q.camera->uid()] = HoldoutAppearanceSelection{
                            t.camera->uid(), t.camera->uid(), t.camera->camera_id(), 0.f, std::nullopt};
                    }
                }
            }
        }

        [[nodiscard]] std::optional<HoldoutAppearanceSelection> lookup(int uid) const {
            if (const auto sibling = siblings_.find(uid); sibling != siblings_.end())
                uid = sibling->second;
            const auto it = selections_.find(uid);
            if (it == selections_.end())
                return std::nullopt;
            return it->second;
        }

    private:
        using Group = std::vector<const HoldoutAppearanceFrame*>;
        std::unordered_map<int, int> siblings_;
        std::unordered_map<int, HoldoutAppearanceSelection> selections_;

        void index_group(Group& group, bool timed) {
            std::sort(group.begin(), group.end(), [timed](const auto* a, const auto* b) {
                if (timed && a->exif.capture_time != b->exif.capture_time)
                    return a->exif.capture_time < b->exif.capture_time;
                const auto name = [](const core::Camera& c) {
                    return c.is_undistort_prepared() && is_view(c.undistort_params()) ? core::photograph_image_name(c.image_name()) : c.image_name();
                };
                if (const auto order = name(*a->camera).compare(name(*b->camera)); order != 0)
                    return order < 0;
                return a->camera->photograph_uid() < b->camera->photograph_uid();
            });
            const auto end = group.size();
            size_t left = end;
            size_t right = 0;
            for (size_t i = 0; i < end; ++i) {
                const auto& query = *group[i];
                if (query.training) {
                    left = i;
                    continue;
                }
                if (timed != query.exif.capture_time.has_value())
                    continue;
                if (right <= i) {
                    right = i + 1;
                    while (right < end && !group[right]->training)
                        ++right;
                }
                if (left == end && right == end)
                    continue;
                auto a = left == end ? right : left;
                auto b = right == end ? left : right;
                float fraction = 0.0f;
                if (a != b && timed) {
                    const auto time = *query.exif.capture_time;
                    const auto ta = *group[a]->exif.capture_time, tb = *group[b]->exif.capture_time;
                    if (time == ta)
                        b = a;
                    else if (time == tb)
                        a = b;
                    else
                        fraction = static_cast<float>((time - ta).count()) / static_cast<float>((tb - ta).count());
                } else if (a != b) {
                    fraction = static_cast<float>(i - a) / static_cast<float>(b - a);
                }
                const auto& before = *group[a];
                const auto& after = *group[b];
                std::optional<double> difference;
                if (query.exif.complete_exposure && before.exif.complete_exposure && after.exif.complete_exposure)
                    difference = *query.exif.exposure_ev - std::lerp(*before.exif.exposure_ev, *after.exif.exposure_ev,
                                                                     static_cast<double>(fraction));
                selections_.emplace(query.camera->uid(), HoldoutAppearanceSelection{
                                                             before.camera->uid(), after.camera->uid(), query.camera->camera_id(), fraction, difference});
            }
        }
    };

    inline std::optional<HoldoutAppearanceSelection> select_holdout_appearance(
        const std::vector<HoldoutAppearanceFrame>& capture, const lfs::core::Camera& query) {
        return HoldoutAppearanceIndex(capture).lookup(query.uid());
    }

    // Regression of learned training exposures on complete EXIF exposure values.
    struct ExposureFit {
        int count = 0;
        double mean_exif = 0, mean_learned = 0, exif_variance = 0, learned_variance = 0, covariance = 0;

        void add(double exif, double learned) {
            if (!std::isfinite(exif) || !std::isfinite(learned))
                return;
            ++count;
            const double dx = exif - mean_exif, dy = learned - mean_learned;
            mean_exif += dx / count;
            mean_learned += dy / count;
            exif_variance += dx * (exif - mean_exif);
            learned_variance += dy * (learned - mean_learned);
            covariance += dx * (learned - mean_learned);
        }

        [[nodiscard]] std::optional<double> slope() const {
            if (count < 3 || exif_variance <= 1e-10)
                return std::nullopt;
            return covariance / exif_variance;
        }

        [[nodiscard]] std::optional<double> r_squared() const {
            if (!slope() || learned_variance <= 1e-10)
                return std::nullopt;
            return std::clamp(covariance * covariance / (exif_variance * learned_variance), 0., 1.);
        }
    };
} // namespace lfs::training
