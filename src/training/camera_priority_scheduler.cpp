/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "camera_priority_scheduler.hpp"

#include "core/logger.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <utility>

namespace lfs::training {

    namespace {

        constexpr std::size_t kMinCheckInterval = 128;
        constexpr std::size_t kMinSeenCameras = 4;

        // Pose neighbors
        constexpr std::size_t kNeighbors = 6;
        constexpr float kNeighborCosMin = 0.5f;     // viewing directions that can show the same content
        constexpr float kIsolationFullRatio = 1.5f; // third neighbor within this many median distances: full confidence
        constexpr float kIsolationZeroRatio = 2.5f; // beyond this many: no comparison

        // Loss comparison, on log losses in units of the robust deviation
        constexpr float kMadToSigma = 1.4826f;
        constexpr float kMinLossSigma = 0.08f;
        constexpr float kMinNeighborSigma = 0.10f;
        constexpr float kNeighborZ = 2.0f;

        // Stagnation: a high loss that falls much slower than those of the other views above the median
        constexpr std::uint32_t kStagnationMinVisits = 4;
        constexpr float kStagnationZ = 1.8f;
        constexpr float kStagnationProgressRatio = 0.25f;
        constexpr float kMinTypicalProgress = 0.02f;

        // Confirmation and recovery
        constexpr float kOutlierScore = 2.2f;
        constexpr float kOutlierZ = 2.3f;
        constexpr float kRecoveredScore = 1.6f;
        constexpr int kConfirmChecks = 2;

        constexpr float kMinLoss = 1e-6f;

        [[nodiscard]] float sorted_quantile(const std::vector<float>& sorted, const float q) {
            const float pos = std::clamp(q, 0.0f, 1.0f) * static_cast<float>(sorted.size() - 1u);
            const auto lo = static_cast<std::size_t>(pos);
            const std::size_t hi = std::min(sorted.size() - 1u, lo + 1u);
            return sorted[lo] + (pos - static_cast<float>(lo)) * (sorted[hi] - sorted[lo]);
        }

        [[nodiscard]] float median(std::vector<float> values) {
            if (values.empty())
                return 0.0f;
            std::ranges::sort(values);
            return sorted_quantile(values, 0.5f);
        }

        // Median and median absolute deviation.
        [[nodiscard]] std::pair<float, float> median_and_mad(std::vector<float> values) {
            const float center = median(values);
            for (float& value : values)
                value = std::abs(value - center);
            return {center, median(std::move(values))};
        }

        using Vec3 = std::array<float, 3>;

        [[nodiscard]] float dot(const Vec3& a, const Vec3& b) noexcept {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        [[nodiscard]] float distance(const Vec3& a, const Vec3& b) noexcept {
            const Vec3 d{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
            return std::sqrt(dot(d, d));
        }

        [[nodiscard]] Vec3 normalized(const Vec3& v) noexcept {
            const float squared = dot(v, v);
            if (!(squared > 1e-12f))
                return {0.0f, 0.0f, 1.0f};
            const float inv = 1.0f / std::sqrt(squared);
            return {v[0] * inv, v[1] * inv, v[2] * inv};
        }

    } // namespace

    void compute_robust_camera_loss_colors(
        const std::span<const float> losses,
        std::vector<std::array<float, 3>>& out_colors,
        std::vector<std::uint8_t>& out_valid,
        const std::span<const std::uint8_t> outlier_flags) {
        constexpr Vec3 kBest{0.10f, 0.84f, 0.24f};
        constexpr Vec3 kWorst{0.90f, 0.16f, 0.16f};
        constexpr Vec3 kOutlier{0.88f, 0.22f, 0.85f};

        const auto has_loss = [&](const std::size_t i) { return std::isfinite(losses[i]) && losses[i] >= 0.0f; };
        const auto is_outlier = [&](const std::size_t i) { return i < outlier_flags.size() && outlier_flags[i] != 0u; };

        out_colors.assign(losses.size(), Vec3{});
        out_valid.assign(losses.size(), 0u);

        std::vector<float> range;
        range.reserve(losses.size());
        for (std::size_t i = 0; i < losses.size(); ++i) {
            if (has_loss(i) && !is_outlier(i))
                range.push_back(losses[i]);
        }
        std::ranges::sort(range);
        float lo = range.empty() ? 0.0f : range.front();
        float hi = range.empty() ? 0.0f : range.back();
        if (range.size() >= 5u) {
            const float p05 = sorted_quantile(range, 0.05f);
            const float p95 = sorted_quantile(range, 0.95f);
            if (p95 - p05 >= 1e-6f) {
                lo = p05;
                hi = p95;
            }
        }
        const float inv_span = hi - lo < 1e-6f ? 0.0f : 1.0f / (hi - lo);

        for (std::size_t i = 0; i < losses.size(); ++i) {
            if (!has_loss(i))
                continue;
            out_valid[i] = 1u;
            if (is_outlier(i)) {
                out_colors[i] = kOutlier;
                continue;
            }
            const float t = std::clamp((losses[i] - lo) * inv_span, 0.0f, 1.0f);
            for (std::size_t c = 0; c < 3u; ++c)
                out_colors[i][c] = kBest[c] + (kWorst[c] - kBest[c]) * t;
        }
    }

    CameraOutlierDetector::CameraOutlierDetector(const std::span<const CameraPoseMeta> cameras)
        : check_interval_(std::max(cameras.size(), kMinCheckInterval)),
          next_check_iter_(check_interval_),
          previous_z_(cameras.size(), std::numeric_limits<float>::quiet_NaN()),
          streak_(cameras.size(), 0),
          confirmed_(cameras.size(), 0u),
          ever_confirmed_(cameras.size(), 0u) {
        names_.reserve(cameras.size());
        for (const auto& camera : cameras)
            names_.push_back(camera.image_name.empty() ? std::format("uid {}", camera.uid) : camera.image_name);
        build_pose_neighbors(cameras);
    }

    CameraOutlierDetector::~CameraOutlierDetector() {
        if (checks_ > 0u)
            log_outlier_summary();
    }

    void CameraOutlierDetector::build_pose_neighbors(const std::span<const CameraPoseMeta> cameras) {
        const std::size_t m = cameras.size();
        neighbors_.resize(m);

        const auto same_photograph = [&](const std::size_t a, const std::size_t b) {
            return cameras[a].photograph_uid >= 0 && cameras[a].photograph_uid == cameras[b].photograph_uid;
        };

        std::vector<Vec3> forward(m);
        std::vector<float> nearest;
        nearest.reserve(m);
        for (std::size_t i = 0; i < m; ++i) {
            forward[i] = normalized(cameras[i].forward);
            float best = std::numeric_limits<float>::infinity();
            for (std::size_t j = 0; j < m; ++j) {
                if (i != j && !same_photograph(i, j))
                    best = std::min(best, distance(cameras[i].position, cameras[j].position));
            }
            if (std::isfinite(best))
                nearest.push_back(best);
        }
        const float spacing = median(std::move(nearest));
        const float inv_spacing = spacing > 1e-6f ? 1.0f / spacing : 0.0f;

        struct Candidate {
            float distance;
            std::size_t camera;
            bool same_day;
        };
        std::vector<Candidate> candidates;
        candidates.reserve(m);
        std::vector<float> third_distance(m, -1.0f);
        std::vector<float> compared_distances;
        compared_distances.reserve(m);

        for (std::size_t i = 0; i < m; ++i) {
            candidates.clear();
            for (std::size_t j = 0; j < m; ++j) {
                if (i == j || same_photograph(i, j))
                    continue;
                const float cosine = std::clamp(dot(forward[i], forward[j]), -1.0f, 1.0f);
                if (cosine < kNeighborCosMin)
                    continue;
                candidates.push_back({
                    .distance = distance(cameras[i].position, cameras[j].position) * inv_spacing +
                                0.5f * std::acos(cosine),
                    .camera = j,
                    .same_day = cameras[i].capture_day_bucket >= 0 &&
                                cameras[i].capture_day_bucket == cameras[j].capture_day_bucket,
                });
            }
            if (candidates.size() < 2u)
                continue;
            // Another day's light changes the loss too, so neighbors from the same day win when there are enough.
            if (std::ranges::count_if(candidates, &Candidate::same_day) >= 3)
                std::erase_if(candidates, [](const Candidate& candidate) { return !candidate.same_day; });

            const std::size_t keep = std::min(kNeighbors, candidates.size());
            std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(keep),
                              candidates.end(), [](const Candidate& a, const Candidate& b) {
                                  return a.distance != b.distance ? a.distance < b.distance : a.camera < b.camera;
                              });
            for (std::size_t r = 0; r < keep; ++r)
                neighbors_[i].cameras.push_back(candidates[r].camera);
            third_distance[i] = candidates[std::min<std::size_t>(3u, keep) - 1u].distance;
            compared_distances.push_back(third_distance[i]);
        }

        const float typical = std::max(median(std::move(compared_distances)), 1e-4f);
        for (std::size_t i = 0; i < m; ++i) {
            if (third_distance[i] < 0.0f)
                continue;
            neighbors_[i].confidence = std::clamp((kIsolationZeroRatio - third_distance[i] / typical) /
                                                      (kIsolationZeroRatio - kIsolationFullRatio),
                                                  0.0f, 1.0f);
        }
    }

    void CameraOutlierDetector::evaluate(const std::span<const CameraLossSample> samples, const std::size_t iter) {
        const std::size_t m = camera_count();
        if (iter < baseline_iter_ || samples.size() != m)
            return;
        next_check_iter_ = iter + check_interval_;

        std::vector<float> log_loss(m, 0.0f);
        std::vector<std::uint8_t> seen(m, 0u);
        std::vector<float> seen_losses;
        seen_losses.reserve(m);
        for (std::size_t i = 0; i < m; ++i) {
            const auto& sample = samples[i];
            if (sample.visit_count == 0u || !std::isfinite(sample.ema_fast) || sample.ema_fast <= 0.0f)
                continue;
            log_loss[i] = std::log(std::max(sample.ema_fast, kMinLoss));
            seen[i] = 1u;
            seen_losses.push_back(log_loss[i]);
        }
        if (seen_losses.size() < kMinSeenCameras)
            return;

        const auto [loss_median, loss_mad] = median_and_mad(std::move(seen_losses));
        const float loss_sigma = std::max(kMadToSigma * loss_mad, kMinLossSigma);
        std::vector<float> z(m, 0.0f);
        std::vector<float> progress(m, 0.0f);
        std::vector<float> upper_progress;
        for (std::size_t i = 0; i < m; ++i) {
            if (!seen[i])
                continue;
            z[i] = (log_loss[i] - loss_median) / loss_sigma;
            const auto& sample = samples[i];
            if (sample.visit_count >= 2u && std::isfinite(sample.ema_slow) && sample.ema_slow > kMinLoss) {
                progress[i] = (sample.ema_slow - sample.ema_fast) / sample.ema_slow;
                if (z[i] > 0.0f)
                    upper_progress.push_back(progress[i]);
            }
        }
        const float stagnant_progress =
            kStagnationProgressRatio * std::max(median(std::move(upper_progress)), kMinTypicalProgress);

        // How far each view lies above its pose neighbors.
        std::vector<float> residual(m, 0.0f);
        std::vector<std::uint8_t> compared(m, 0u);
        std::vector<float> residuals;
        residuals.reserve(m);
        std::vector<float> neighbor_losses;
        for (std::size_t i = 0; i < m; ++i) {
            if (!seen[i] || neighbors_[i].confidence <= 0.0f)
                continue;
            neighbor_losses.clear();
            for (const std::size_t j : neighbors_[i].cameras) {
                if (seen[j])
                    neighbor_losses.push_back(log_loss[j]);
            }
            if (neighbor_losses.size() < 2u)
                continue;
            residual[i] = log_loss[i] - median(neighbor_losses);
            compared[i] = 1u;
            residuals.push_back(residual[i]);
        }
        const auto [residual_median, residual_mad] = median_and_mad(std::move(residuals));
        const float residual_sigma = std::max(kMadToSigma * residual_mad, kMinNeighborSigma);

        for (std::size_t i = 0; i < m; ++i) {
            if (!seen[i])
                continue;
            float score = 0.0f;
            if (compared[i]) {
                const float excess = (residual[i] - residual_median) / residual_sigma - kNeighborZ;
                score += neighbors_[i].confidence * std::max(0.0f, excess);
            }
            // Also catches a burst of bad photos, where the neighbors are as bad as the view itself.
            if (samples[i].visit_count >= kStagnationMinVisits && z[i] > kStagnationZ &&
                progress[i] < stagnant_progress) {
                const float deficit = std::clamp(1.0f - progress[i] / stagnant_progress, 0.0f, 1.0f);
                const float drift = std::isnan(previous_z_[i]) ? 0.0f : z[i] - previous_z_[i];
                const float trend = drift < -0.05f ? 0.5f : std::clamp(1.0f + 0.5f * drift, 1.0f, 1.5f);
                score += (z[i] - kStagnationZ) * deficit * trend;
            }

            if (score >= kOutlierScore && z[i] >= kOutlierZ)
                ++streak_[i];
            else if (score < kRecoveredScore)
                streak_[i] = 0;
            confirmed_[i] = streak_[i] >= kConfirmChecks ? 1u : 0u;
            ever_confirmed_[i] |= confirmed_[i];
            previous_z_[i] = z[i];
        }
        ++checks_;
    }

    void CameraOutlierDetector::reset_baseline(const std::size_t iter) {
        baseline_iter_ = iter;
        next_check_iter_ = iter + check_interval_;
        std::ranges::fill(previous_z_, std::numeric_limits<float>::quiet_NaN());
        std::ranges::fill(streak_, 0);
        std::ranges::fill(confirmed_, std::uint8_t{0});
    }

    void CameraOutlierDetector::log_outlier_summary() noexcept {
        if (summary_logged_)
            return;
        try {
            constexpr std::size_t kMaxNames = 32;
            std::size_t flagged = 0;
            std::string names;
            for (std::size_t i = 0; i < camera_count(); ++i) {
                if (ever_confirmed_[i] == 0u)
                    continue;
                if (flagged < kMaxNames) {
                    names += flagged > 0u ? ", " : "";
                    names += names_[i];
                }
                ++flagged;
            }
            if (flagged > kMaxNames)
                names += std::format(", +{} more", flagged - kMaxNames);
            LOG_INFO("[CameraPriority] Outlier summary: {}/{} views flagged [{}] in {} loss checks, {} flagged at the last one",
                     flagged, camera_count(), names, checks_, std::ranges::count(confirmed_, std::uint8_t{1}));
            summary_logged_ = true;
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): this summary is only diagnostic and also runs from the destructor, which must not throw.
        }
    }

} // namespace lfs::training
