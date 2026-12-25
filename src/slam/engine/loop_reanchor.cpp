/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/slam_engine.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace lfs::slam::engine::detail {
    namespace {
        constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
        constexpr double kMaxStepSeconds = 2.5;       // Longer gaps are tracking seams, not steps.
        constexpr double kVoteRotationDeg = 4.0;      // Votes of one keyframe agree within this.
        constexpr double kOdometryRotationDeg = 15.0; // Scale loss leaves tracked rotation intact.
        constexpr uint32_t kSingleVoteInliers = 100;
        constexpr size_t kMinRun = 3;
        constexpr size_t kMaxRunGap = 2;
        constexpr size_t kMaxExtension = 8;

        double angleDeg(const Eigen::Matrix3d& a, const Eigen::Matrix3d& b) {
            return Eigen::AngleAxisd(a * b.transpose()).angle() * kRadToDeg;
        }

        double median(std::vector<double> values) {
            if (values.empty())
                return 0.0;
            const auto mid = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
            std::nth_element(values.begin(), mid, values.end());
            return *mid;
        }

        struct Consensus {
            bool strong = false;
            bool lost = false;
            SE3 pose_cw;
            std::vector<size_t> votes;
        };

        // Largest group of votes that place a keyframe at the same pose.
        Consensus agree(const std::vector<LoopPoseVote>& votes, const std::vector<size_t>& mine,
                        const double center_tolerance) {
            Consensus best;
            uint64_t best_inliers = 0;
            for (const size_t seed : mine) {
                std::vector<size_t> group;
                uint64_t inliers = 0;
                size_t strongest = seed;
                for (const size_t other : mine) {
                    if (angleDeg(votes[seed].pose_cw.R, votes[other].pose_cw.R) > kVoteRotationDeg ||
                        (votes[seed].pose_cw.center() - votes[other].pose_cw.center()).norm() > center_tolerance)
                        continue;
                    group.push_back(other);
                    inliers += votes[other].inliers;
                    if (votes[other].inliers > votes[strongest].inliers)
                        strongest = other;
                }
                if (inliers > best_inliers) {
                    best_inliers = inliers;
                    best.votes = std::move(group);
                    best.pose_cw = votes[strongest].pose_cw;
                    best.strong = best.votes.size() >= 2 || votes[strongest].inliers >= kSingleVoteInliers;
                }
            }
            uint64_t lost = 0, total = 0;
            for (const size_t v : mine) {
                total += votes[v].inliers;
                if (votes[v].scale_lost)
                    lost += votes[v].inliers;
            }
            best.lost = total > 0 && 2 * lost >= total;
            return best;
        }
    } // namespace

    ReanchorPlan planLoopReanchors(const std::vector<ReanchorKeyframe>& keyframes,
                                   const std::vector<LoopPoseVote>& votes) {
        ReanchorPlan plan;
        const size_t n = keyframes.size();
        if (n < 10 || votes.empty())
            return plan;

        std::unordered_map<uint32_t, size_t> index;
        index.reserve(n);
        for (size_t i = 0; i < n; ++i)
            index.emplace(keyframes[i].id, i);

        std::vector<double> steps, speeds;
        for (size_t i = 1; i < n; ++i) {
            const double dt = keyframes[i].timestamp - keyframes[i - 1].timestamp;
            if (keyframes[i].clip_id != keyframes[i - 1].clip_id || !(dt > 0.0) || dt > kMaxStepSeconds)
                continue;
            const double d = (keyframes[i].pose_cw.center() - keyframes[i - 1].pose_cw.center()).norm();
            if (std::isfinite(d) && d > 1e-9) {
                steps.push_back(d);
                speeds.push_back(d / dt);
            }
        }
        const double median_step = median(std::move(steps));
        const double median_speed = median(std::move(speeds));
        if (!(median_step > 0.0))
            return plan;

        const auto collect = [&](const std::vector<uint8_t>& untrusted) {
            std::vector<std::vector<size_t>> per_keyframe(n);
            for (size_t v = 0; v < votes.size(); ++v) {
                const auto kf = index.find(votes[v].kf_id), ref = index.find(votes[v].ref_kf_id);
                if (kf == index.end() || ref == index.end() || ref->second >= kf->second || untrusted[ref->second] ||
                    !votes[v].pose_cw.finite())
                    continue;
                per_keyframe[kf->second].push_back(v);
            }
            std::vector<Consensus> out(n);
            for (size_t i = 0; i < n; ++i)
                out[i] = agree(votes, per_keyframe[i], median_step);
            return out;
        };
        std::vector<uint8_t> lost(n, 0);
        auto consensus = collect(lost);
        for (size_t i = 0; i < n; ++i)
            lost[i] = consensus[i].strong && consensus[i].lost;
        // A keyframe that lost its own map cannot vouch for another one.
        consensus = collect(lost);

        for (size_t i = 0; i < n;) {
            if (!lost[i]) {
                ++i;
                continue;
            }
            size_t first = i, last = i, count = 1;
            for (size_t j = i + 1; j < n && j - last <= kMaxRunGap + 1 && keyframes[j].clip_id == keyframes[i].clip_id; ++j) {
                if (lost[j]) {
                    last = j;
                    ++count;
                }
            }
            i = last + 1;
            if (count < kMinRun)
                continue;

            // The map bends before it breaks, so neighbours that earlier passes also place elsewhere join the run.
            const auto displaced = [&](const size_t k) {
                return consensus[k].strong && keyframes[k].clip_id == keyframes[first].clip_id &&
                       (consensus[k].pose_cw.center() - keyframes[k].pose_cw.center()).norm() > 0.5 * median_step;
            };
            for (size_t e = 0; e < kMaxExtension && first > 0 && displaced(first - 1); ++e)
                --first;
            for (size_t e = 0; e < kMaxExtension && last + 1 < n && displaced(last + 1); ++e)
                ++last;

            // Every anchor must continue the tracked motion of the one before it.
            ReanchorPlan run;
            bool have_previous = first > 0 && keyframes[first - 1].clip_id == keyframes[first].clip_id;
            size_t previous = have_previous ? first - 1 : first;
            SE3 previous_pose = keyframes[previous].pose_cw;
            for (size_t k = first; k <= last; ++k) {
                bool plausible = consensus[k].strong;
                if (plausible && have_previous) {
                    const double dt = keyframes[k].timestamp - keyframes[previous].timestamp;
                    const Eigen::Matrix3d tracked = keyframes[k].pose_cw.R * keyframes[previous].pose_cw.R.transpose();
                    const Eigen::Matrix3d measured = consensus[k].pose_cw.R * previous_pose.R.transpose();
                    const double distance = (consensus[k].pose_cw.center() - previous_pose.center()).norm();
                    plausible = angleDeg(measured, tracked) <= kOdometryRotationDeg &&
                                distance <= 3.0 * std::max(median_step, median_speed * std::max(0.0, dt));
                }
                if (!plausible) {
                    run.stranded.push_back(keyframes[k].id);
                    continue;
                }
                run.anchors.push_back({keyframes[k].id, consensus[k].pose_cw, consensus[k].votes});
                previous = k;
                previous_pose = consensus[k].pose_cw;
                have_previous = true;
            }
            // Keyframes after the run that share its broken map but were never seen before cannot stay behind.
            if (n - 1 - last <= kMaxRunGap) {
                for (size_t k = last + 1; k < n && keyframes[k].clip_id == keyframes[first].clip_id; ++k)
                    run.stranded.push_back(keyframes[k].id);
            }
            if (run.anchors.size() < kMinRun || run.stranded.size() > run.anchors.size())
                continue;
            plan.anchors.insert(plan.anchors.end(), run.anchors.begin(), run.anchors.end());
            plan.stranded.insert(plan.stranded.end(), run.stranded.begin(), run.stranded.end());
        }
        // A map that is mostly lost has no reliable reference left.
        if (10 * (plan.anchors.size() + plan.stranded.size()) > 4 * n)
            return {};
        return plan;
    }

} // namespace lfs::slam::engine::detail
