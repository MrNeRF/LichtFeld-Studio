/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "capture_motion.hpp"
#include "depth_sparse_check.hpp"
#include "engine/lens_selection.hpp"
#include "engine/slam_engine.hpp"
#include "srt_metadata.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <random>
#include <vector>

namespace lfs::slam::engine {
    struct SlamEngineTestAccess {
        using Seed = SlamEngine::DeferredLoopSeed;
        static size_t applySeeds(SlamEngine& engine, const std::vector<Seed>& seeds) {
            return engine.applyDeferredLoopSeeds(seeds);
        }
        static size_t reanchor(SlamEngine& engine, const std::vector<detail::LoopPoseVote>& votes) {
            return engine.reanchorLostKeyframes(votes);
        }
        static bool selectLens(SlamEngine& engine, const double budget_seconds) {
            return engine.selectMonoLensModel(engine.snapshotLensObservations(), budget_seconds);
        }
    };
} // namespace lfs::slam::engine

namespace {
    using namespace lfs::slam::engine;
    using lfs::slam::Calibration;
    using lfs::slam::kRootSiftDim;
    using lfs::slam::parseDjiFlightSample;
    using lfs::slam::SparseCheckView;
    using lfs::slam::SparseDepthCheck;
    using Access = SlamEngineTestAccess;

    constexpr int kPerLap = 40;

    Calibration pinhole() {
        Calibration cal;
        cal.width = 1280;
        cal.height = 720;
        cal.fx = cal.fy = 760.0;
        cal.cx = 640.0;
        cal.cy = 360.0;
        return cal;
    }

    SE3 poseAt(const Eigen::Vector3d& center, const Eigen::Vector3d& forward) {
        const Eigen::Vector3d z = forward.normalized();
        const Eigen::Vector3d x = Eigen::Vector3d::UnitY().cross(z).normalized();
        Eigen::Matrix3d R_wc;
        R_wc << x, z.cross(x), z;
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        return {R_cw, -(R_cw * center)};
    }

    // Laps of an oval, looking along the track.
    std::vector<SE3> lapPoses(const int count) {
        std::vector<SE3> poses;
        for (int k = 0; k < count; ++k) {
            const double phi = 2.0 * std::numbers::pi * double(k) / double(kPerLap);
            const double side = 0.05 * double(k / kPerLap);
            poses.push_back(poseAt({(20.0 + side) * std::sin(phi), 0.0, (10.0 + side) * (1.0 - std::cos(phi))},
                                   {20.0 * std::cos(phi), 0.0, 10.0 * std::sin(phi)}));
        }
        return poses;
    }

    SE3 withCenter(const SE3& pose, const Eigen::Vector3d& center) { return {pose.R, -(pose.R * center)}; }

    // Everything from `first` on is tracked in a map that has shrunk to `scale` of its size.
    std::vector<SE3> collapseTail(std::vector<SE3> poses, const size_t first, const double scale) {
        const Eigen::Vector3d pivot = poses[first - 1].center();
        for (size_t k = first; k < poses.size(); ++k)
            poses[k] = withCenter(poses[k], pivot + scale * (poses[k].center() - pivot));
        return poses;
    }

    std::vector<std::shared_ptr<Keyframe>> addChain(SlamMap& map, const std::vector<SE3>& poses) {
        std::vector<std::shared_ptr<Keyframe>> kfs;
        for (size_t k = 0; k < poses.size(); ++k) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = k;
            kf->timestamp = 0.5 * double(k);
            kf->pose_cw = poses[k];
            kfs.push_back(map.addKeyframe(kf));
        }
        for (size_t k = 0; k < kfs.size(); ++k) {
            kfs[k]->spanning_root = kfs[0]->id;
            if (k > 0) {
                kfs[k]->spanning_parent = kfs[k - 1]->id;
                kfs[k - 1]->spanning_children.insert(kfs[k]->id);
            }
        }
        return kfs;
    }

    void linkNeighbors(const std::vector<std::shared_ptr<Keyframe>>& kfs) {
        for (size_t k = 0; k < kfs.size(); ++k) {
            for (const auto& [gap, shared] : {std::pair<size_t, uint32_t>{1, 150}, {2, 70}}) {
                if (k + gap < kfs.size()) {
                    kfs[k]->covisibility[kfs[k + gap]->id] = shared;
                    kfs[k]->ordered_covisibles.emplace_back(kfs[k + gap]->id, shared);
                }
                if (k >= gap) {
                    kfs[k]->covisibility[kfs[k - gap]->id] = shared;
                    kfs[k]->ordered_covisibles.emplace_back(kfs[k - gap]->id, shared);
                }
            }
        }
    }

    Access::Seed seedBetween(const std::vector<std::shared_ptr<Keyframe>>& kfs, const std::vector<SE3>& truth,
                             const size_t curr, const size_t cand, const double curr_scale) {
        const SE3 rel = truth[curr] * truth[cand].inverse();
        return {kfs[curr]->id, kfs[cand]->id, Sim3{curr_scale, rel.R, curr_scale * rel.t}, 120, 80};
    }

    double worstCenterError(const std::vector<std::shared_ptr<Keyframe>>& kfs, const std::vector<SE3>& truth) {
        double worst = 0.0;
        for (size_t k = 0; k < kfs.size(); ++k)
            worst = std::max(worst, (kfs[k]->pose_cw.center() - truth[k].center()).norm());
        return worst;
    }

    std::vector<detail::ReanchorKeyframe> chainOf(const std::vector<SE3>& poses) {
        std::vector<detail::ReanchorKeyframe> chain;
        for (size_t k = 0; k < poses.size(); ++k)
            chain.push_back({uint32_t(k + 1), 0, 0.5 * double(k), poses[k]});
        return chain;
    }

    void vote(std::vector<detail::LoopPoseVote>& votes, const std::vector<SE3>& truth, const size_t kf,
              const bool scale_lost, const uint32_t inliers = 150) {
        for (const size_t back : {size_t(kPerLap), size_t(2 * kPerLap)}) {
            if (kf >= back)
                votes.push_back({uint32_t(kf + 1), uint32_t(kf - back + 1), truth[kf], inliers, scale_lost, {}});
        }
    }
} // namespace

TEST(SlamLoopRecovery, OdometryGateAsksRepeatedAgreementOnlyForMonocularScale) {
    using detail::OdometryGate;
    const auto judge = [](const bool rig, const bool free_scale, const double rot_deg, const double scale) {
        return detail::judgeLoopAgainstOdometry(rig, free_scale, 32, 100.0, 3.0, rot_deg, std::abs(std::log(scale)), 5.0);
    };
    EXPECT_EQ(judge(false, true, 3.0, 1.40), OdometryGate::Pass);
    // 32 fast forward keyframes really drift this far; one match may not decide it.
    EXPECT_EQ(judge(false, true, 3.0, 1.70), OdometryGate::NeedsCorroboration);
    EXPECT_EQ(judge(false, true, 3.0, 1.0 / 1.70), OdometryGate::NeedsCorroboration);
    EXPECT_EQ(judge(false, true, 3.0, 2.60), OdometryGate::Reject);
    EXPECT_EQ(judge(false, true, 60.0, 1.70), OdometryGate::Reject);
    EXPECT_EQ(judge(false, false, 3.0, 1.70), OdometryGate::Reject);
    EXPECT_EQ(judge(true, true, 3.0, 1.70), OdometryGate::Reject);
    EXPECT_EQ(judge(false, true, std::numeric_limits<double>::quiet_NaN(), 1.0), OdometryGate::Reject);
}

TEST(SlamLoopRecovery, BrokenOdometryLinkFollowsTheLoopsBeyondIt) {
    constexpr size_t kTail = 150;
    constexpr double kScale = 0.36;
    const auto truth = lapPoses(160);
    SlamEngine engine(CameraModel::fromMono(pinhole()), EngineConfig{}, std::stop_token{});
    const auto kfs = addChain(engine.map(), collapseTail(truth, kTail, kScale));
    linkNeighbors(kfs);
    ASSERT_GT(worstCenterError(kfs, truth), 5.0);

    std::vector<Access::Seed> seeds;
    for (const size_t k : {size_t(45), size_t(70), size_t(95), size_t(120), kTail - 1})
        seeds.push_back(seedBetween(kfs, truth, k, k - kPerLap, 1.0));
    for (const size_t k : {kTail, kTail + 2, kTail + 5, kTail + 8})
        seeds.push_back(seedBetween(kfs, truth, k, k - kPerLap, kScale));
    EXPECT_EQ(Access::applySeeds(engine, seeds), seeds.size());
    EXPECT_LT(worstCenterError(kfs, truth), 0.5);
}

TEST(SlamLoopRecovery, OneWrongLoopCannotBreakHealthyOdometry) {
    const auto truth = lapPoses(160);
    // Tracked with small errors: a solver without anything to improve reports failure.
    auto tracked = truth;
    std::mt19937 rng(5);
    std::normal_distribution<double> noise(0.0, 0.02);
    for (size_t k = 1; k < tracked.size(); ++k)
        tracked[k] = withCenter(truth[k], truth[k].center() + Eigen::Vector3d(noise(rng), noise(rng), noise(rng)));
    SlamEngine engine(CameraModel::fromMono(pinhole()), EngineConfig{}, std::stop_token{});
    const auto kfs = addChain(engine.map(), tracked);
    linkNeighbors(kfs);

    std::vector<Access::Seed> seeds;
    for (const size_t k : {size_t(45), size_t(70), size_t(95), size_t(120), size_t(149), size_t(158)})
        seeds.push_back(seedBetween(kfs, truth, k, k - kPerLap, 1.0));
    auto wrong = seedBetween(kfs, truth, 151, 111, 0.25);
    wrong.opt_inliers = 24;
    seeds.push_back(wrong);
    EXPECT_EQ(Access::applySeeds(engine, seeds), seeds.size() - 1);
    EXPECT_LT(worstCenterError(kfs, truth), 0.3);
}

TEST(SlamLoopRecovery, ScaleDipsNeedLoopsOnBothSidesThatDisagree) {
    const auto dips = [](const std::vector<detail::LoopScaleClaim>& claims) { return detail::isolatedScaleDips(claims); };
    using Flags = std::vector<uint8_t>;
    EXPECT_EQ(dips({{100, 60, 0, 0.0}, {104, 64, 0, -1.2}, {110, 70, 0, 0.05}}), (Flags{0, 1, 0}));
    // Drift accumulates, and a broken map stays broken.
    EXPECT_EQ(dips({{100, 60, 0, 0.0}, {110, 60, 0, 0.3}, {120, 60, 0, 0.6}}), (Flags{0, 0, 0}));
    EXPECT_EQ(dips({{100, 60, 0, 0.0}, {104, 64, 0, -1.2}, {110, 70, 0, -1.1}}), (Flags{0, 0, 0}));
    // Two loops that agree on the dip outweigh the suspicion.
    EXPECT_EQ(dips({{100, 60, 0, 0.0}, {104, 64, 0, -1.2}, {105, 65, 0, -1.2}, {110, 70, 0, 0.0}}), (Flags{0, 0, 0, 0}));
    // Another clip or a restarted track has its own scale.
    EXPECT_EQ(dips({{100, 60, 0, 0.0}, {104, 64, 1, -1.2}, {110, 70, 2, 0.0}}), (Flags{0, 0, 0}));
    EXPECT_TRUE(dips({}).empty());
}

TEST(SlamLoopRecovery, PlanMovesOnlyKeyframesThatLostTheirMap) {
    constexpr size_t kTail = 150;
    const auto truth = lapPoses(160);
    const auto chain = chainOf(collapseTail(truth, kTail, 0.36));
    std::vector<detail::LoopPoseVote> votes;
    for (size_t k = 100; k < truth.size(); ++k) {
        if (k != 154)
            vote(votes, truth, k, k >= kTail);
    }
    const auto plan = detail::planLoopReanchors(chain, votes);
    // The first collapsed keyframe is displaced as well, so the whole tail but the unseen one is placed.
    ASSERT_EQ(plan.anchors.size(), 9u);
    for (const auto& anchor : plan.anchors) {
        EXPECT_GE(anchor.kf_id, kTail + 1);
        EXPECT_LT((anchor.pose_cw.center() - truth[anchor.kf_id - 1].center()).norm(), 1e-9);
        EXPECT_FALSE(anchor.votes.empty());
    }
    EXPECT_EQ(plan.stranded, std::vector<uint32_t>{155});
}

TEST(SlamLoopRecovery, PlanLeavesDriftAndDoubtfulVotesAlone) {
    const auto truth = lapPoses(160);
    const auto chain = chainOf(collapseTail(truth, 150, 0.36));

    std::vector<detail::LoopPoseVote> drift, single, weak, turned, everywhere;
    for (size_t k = 150; k < truth.size(); ++k)
        vote(drift, truth, k, false);
    EXPECT_TRUE(detail::planLoopReanchors(chain, drift).anchors.empty()) << "a common scale is pose graph work";

    vote(single, truth, 155, true);
    EXPECT_TRUE(detail::planLoopReanchors(chain, single).anchors.empty()) << "one keyframe is not a lost run";

    for (size_t k = 150; k < truth.size(); ++k)
        weak.push_back({uint32_t(k + 1), uint32_t(k - kPerLap + 1), truth[k], 45, true, {}});
    EXPECT_TRUE(detail::planLoopReanchors(chain, weak).anchors.empty()) << "a lone weak vote needs a second one";

    for (size_t k = 150; k < truth.size(); ++k) {
        vote(turned, truth, k, true);
        const double angle = (k % 2 ? 40.0 : -40.0) * std::numbers::pi / 180.0;
        const Eigen::Matrix3d spin = Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitY()).toRotationMatrix();
        for (auto& v : turned) {
            if (v.kf_id == k + 1)
                v.pose_cw = {spin * truth[k].R, -(spin * truth[k].R * truth[k].center())};
        }
    }
    EXPECT_TRUE(detail::planLoopReanchors(chain, turned).anchors.empty()) << "tracked rotation contradicts the votes";

    for (size_t k = kPerLap; k < truth.size(); ++k)
        vote(everywhere, truth, k, k >= 60);
    EXPECT_TRUE(detail::planLoopReanchors(chain, everywhere).anchors.empty()) << "a map lost for the most part has no reference";
}

TEST(SlamLoopRecovery, LostKeyframesReturnToTheMapOfEarlierLaps) {
    constexpr size_t kTail = 112;
    const auto truth = lapPoses(120);
    const auto broken = collapseTail(truth, kTail, 0.36);
    const CameraModel camera = CameraModel::fromMono(pinhole());
    SlamEngine engine(camera, EngineConfig{}, std::stop_token{});
    auto& map = engine.map();
    const auto kfs = addChain(map, broken);

    const auto observe = [&](const size_t k, const Eigen::Vector3d& world) -> std::optional<uint32_t> {
        Eigen::Vector2d uv;
        if (!camera.projectRig(0u, truth[k] * world, uv, true, 8.0))
            return std::nullopt;
        Observation obs;
        obs.pixel = uv;
        obs.bearing_sensor = obs.rig_dir = *camera.unprojectSensor(0u, uv);
        kfs[k]->observations.push_back(obs);
        kfs[k]->descriptors.resize(kfs[k]->descriptors.size() + kRootSiftDim, 1);
        kfs[k]->landmark_ids.push_back(0);
        return uint32_t(kfs[k]->observations.size() - 1);
    };

    std::mt19937 rng(7);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    std::vector<detail::LoopPoseVote> votes;
    std::vector<uint32_t> broken_landmarks;
    size_t links = 0;
    for (size_t k = kTail; k < truth.size(); ++k) {
        const size_t ref = k - kPerLap;
        detail::LoopPoseVote v{kfs[k]->id, kfs[ref]->id, truth[k], 0, true, {}};
        for (int i = 0; i < 160; ++i) {
            const Eigen::Vector3d local(4.0 * uni(rng), 2.2 * uni(rng), 9.0 + 3.0 * uni(rng));
            const Eigen::Vector3d world = truth[ref].inverse() * local;
            const auto a = observe(ref, world), b = observe(k, world);
            if (!a || !b)
                continue;
            const auto lm = map.createLandmark(world, kfs[ref]->id, {0.5f, 0.5f, 0.5f});
            map.addObservation(kfs[ref]->id, *a, lm->id);
            if (const auto c = observe(ref + 1, world))
                map.addObservation(kfs[ref + 1]->id, *c, lm->id);
            v.links.emplace_back(*b, lm->id);
            ++v.inliers;
        }
        ASSERT_GE(v.inliers, 100u);
        links += v.links.size();
        votes.push_back(std::move(v));
        const auto stale = map.createLandmark(broken[k].inverse() * Eigen::Vector3d(0.2, 0.1, 3.0), kfs[k]->id, {0.5f, 0.5f, 0.5f});
        if (const auto oi = observe(k, truth[k].inverse() * Eigen::Vector3d(0.2, 0.1, 3.0)))
            map.addObservation(kfs[k]->id, *oi, stale->id);
        broken_landmarks.push_back(stale->id);
    }
    ASSERT_GT(worstCenterError(kfs, truth), 5.0);

    EXPECT_EQ(Access::reanchor(engine, votes), truth.size() - kTail);
    EXPECT_LT(worstCenterError(kfs, truth), 0.02);
    for (const uint32_t id : broken_landmarks)
        EXPECT_EQ(map.getLandmark(id), nullptr) << "a landmark of the broken map survived";
    size_t linked = 0;
    for (size_t k = kTail; k < truth.size(); ++k) {
        linked += size_t(std::ranges::count_if(kfs[k]->landmark_ids, [](const uint32_t id) { return id != 0; }));
        EXPECT_FALSE(kfs[k]->covisibility.empty()) << "kf " << kfs[k]->id;
    }
    EXPECT_GT(linked, links * 9 / 10);
    EXPECT_EQ(Access::reanchor(engine, {}), 0u);
}

TEST(SlamLoopRecovery, PolishBudgetReservesTimeOnlyForAnAppliedLoop) {
    // Applying a late loop and matching across the seam can consume the time
    // left by the first solve. Only an already warped map warrants extra time.
    for (const double remaining : {-0.1, 0.0, 0.4, 0.5}) {
        EXPECT_DOUBLE_EQ(detail::polishBaBudget(remaining, false), 0.0);
        EXPECT_DOUBLE_EQ(detail::polishBaBudget(remaining, true), 0.5);
    }
    for (const bool applied : {false, true})
        EXPECT_DOUBLE_EQ(detail::polishBaBudget(0.57, applied), 0.57);
    EXPECT_DOUBLE_EQ(detail::polishBaBudget(85.0, false), 20.0);
    EXPECT_DOUBLE_EQ(detail::polishBaBudget(85.0, true), 24.0);
}

TEST(SlamHighResGuard, RefusesTheRegressionsSeenOnWideLenses) {
    // Frozen cost before and after, with the number of tracked observations, from four real runs.
    struct Run {
        double before, after;
        size_t edges;
    };
    for (const Run& run : {Run{290184.6, 396807.9, 399100}, Run{190856.8, 238969.8, 268641},
                           Run{369494.8, 538085.4, 503699}, Run{116281.2, 143207.9, 180474}})
        EXPECT_GT(run.after, detail::frozenCostLimit(run.before, run.edges));
    // Rounding and re-fitted landmarks move a good refinement by a few percent.
    EXPECT_LT(1.05 * 290184.6, detail::frozenCostLimit(290184.6, 399100));
    EXPECT_GT(detail::frozenCostLimit(0.0, 1000), 0.0);
}

namespace {
    struct LensScene {
        std::vector<BaPose> poses;
        std::vector<BaPoint> points;
        std::vector<BaEdge> edges;
    };

    Calibration wideFisheye() {
        Calibration cal;
        cal.model = Calibration::Model::Fisheye;
        cal.width = 1920;
        cal.height = 1080;
        cal.fx = cal.fy = 952.0;
        cal.cx = 960.0;
        cal.cy = 540.0;
        cal.k = {0.091, -0.006, 0.0, 0.0};
        return cal;
    }

    // The radial lens an automatic calibration arrives at for `lens`: least squares over the image.
    Calibration radialFit(const Calibration& lens) {
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g = Eigen::Vector3d::Zero();
        for (double x = 0; x < lens.width; x += 40) {
            for (double y = 0; y < lens.height; y += 40) {
                const auto ray = lens.bearing({x, y});
                if (!ray || !(ray->z > 0.05))
                    continue;
                const double r = std::hypot(ray->x, ray->y) / ray->z, r2 = r * r;
                const Eigen::Vector3d row(r, r * r2, r * r2 * r2);
                H += row * row.transpose();
                g += row * std::hypot(x - lens.cx, y - lens.cy);
            }
        }
        const Eigen::Vector3d x = H.ldlt().solve(g);
        Calibration radial = lens;
        radial.model = Calibration::Model::RadialTangential;
        radial.source = "Automatic pinhole estimate";
        radial.fx = radial.fy = x[0];
        radial.k = {x[1] / x[0], x[2] / x[0], 0.0, 0.0};
        return radial;
    }

    LensScene photograph(const Calibration& lens, const double noise_px) {
        LensScene scene;
        std::mt19937 rng(11);
        std::uniform_real_distribution<double> uni(-1.0, 1.0);
        std::normal_distribution<double> noise(0.0, noise_px);
        const CameraModel camera = CameraModel::fromMono(lens);
        for (int k = 0; k < 24; ++k) {
            const double t = double(k) / 23.0;
            scene.poses.push_back({uint32_t(k + 1), poseAt({6.0 * t - 3.0, 0.4 * std::sin(6.0 * t), 2.0 * t}, {0.5 * std::sin(5.0 * t), 0.15 * std::cos(7.0 * t), 1.0}),
                                   false});
        }
        for (int i = 0; i < 1500; ++i) {
            const Eigen::Vector3d world(14.0 * uni(rng), 8.0 * uni(rng), 7.0 + 4.0 * uni(rng));
            std::vector<BaEdge> seen;
            for (size_t k = 0; k < scene.poses.size(); ++k) {
                BaEdge edge;
                if (!camera.projectRig(0u, scene.poses[k].pose_cw * world, edge.pixel, true, 4.0))
                    continue;
                edge.pose_idx = int(k);
                edge.point_idx = int(scene.points.size());
                edge.pixel += Eigen::Vector2d(noise(rng), noise(rng));
                seen.push_back(edge);
            }
            if (seen.size() < 3)
                continue;
            scene.points.push_back({uint32_t(scene.points.size() + 1), world, false});
            scene.edges.insert(scene.edges.end(), seen.begin(), seen.end());
        }
        return scene;
    }
} // namespace

TEST(SlamLensSelection, OnlyStrongBarrelAutomaticLensesAreCandidates) {
    const auto radial = radialFit(wideFisheye());
    EXPECT_LT(radial.k[0], kStrongBarrelK1);
    EXPECT_TRUE(isFisheyeCandidate(radial));
    auto supplied = radial;
    supplied.source = "calibration.json";
    EXPECT_FALSE(isFisheyeCandidate(supplied));
    auto mild = radial;
    mild.k = {-0.08, 0.01, 0.0, 0.0};
    EXPECT_FALSE(isFisheyeCandidate(mild));
    auto narrow = radial;
    narrow.fx = narrow.fy = 3000.0;
    EXPECT_FALSE(isFisheyeCandidate(narrow));
    EXPECT_FALSE(isFisheyeCandidate(pinhole()));
    EXPECT_FALSE(isFisheyeCandidate(wideFisheye()));
}

TEST(SlamLensSelection, SwitchNeedsBothErrorAndInliers) {
    const LensFit radial{1.00, 9000, 10000};
    EXPECT_TRUE(fisheyeClearlyBetter(radial, {0.90, 9300, 10000}));
    EXPECT_FALSE(fisheyeClearlyBetter(radial, {0.995, 9300, 10000}));
    EXPECT_FALSE(fisheyeClearlyBetter(radial, {0.90, 9010, 10000}));
    EXPECT_FALSE(fisheyeClearlyBetter(radial, {0.90, 8900, 10000}));
    EXPECT_FALSE(fisheyeClearlyBetter({1.0, 900, 1000}, {0.5, 990, 1000}));
}

TEST(SlamLensSelection, RealFisheyeIsRecognized) {
    const auto lens = wideFisheye();
    const auto scene = photograph(lens, 0.6);
    const auto result = compareLensModels(CameraModel::fromMono(radialFit(lens)), scene.poses, scene.points,
                                          scene.edges, 60.0, {});
    ASSERT_TRUE(result.valid);
    RecordProperty("radial_rmse_px", std::to_string(result.radial.rmse_px));
    RecordProperty("fisheye_rmse_px", std::to_string(result.fisheye.rmse_px));
    EXPECT_TRUE(result.prefer_fisheye) << result.radial.rmse_px << " px, " << result.radial.inliers << " vs "
                                       << result.fisheye.rmse_px << " px, " << result.fisheye.inliers;
    const auto& found = result.camera.monoCalibration(0);
    EXPECT_NEAR(found.fx, lens.fx, 0.01 * lens.fx);
    EXPECT_NEAR(found.k[0], lens.k[0], 0.02);
}

TEST(SlamLensSelection, RealRadialLensesStay) {
    for (const double k1 : {-0.14, -0.20, -0.26}) {
        Calibration lens = wideFisheye();
        lens.model = Calibration::Model::RadialTangential;
        lens.source = "Automatic pinhole estimate";
        lens.fx = lens.fy = 1050.0;
        lens.k = {k1, 0.18 * k1 * k1 + 0.02, 0.0, 0.0};
        const auto scene = photograph(lens, 0.6);
        const auto result = compareLensModels(CameraModel::fromMono(lens), scene.poses, scene.points, scene.edges, 60.0, {});
        EXPECT_FALSE(result.prefer_fisheye) << "k1=" << k1 << ": " << result.radial.rmse_px << " px, " << result.radial.inliers
                                            << " vs " << result.fisheye.rmse_px << " px, " << result.fisheye.inliers;
    }
}

TEST(SlamLensSelection, EngineAdoptsTheFisheyeAndItsMap) {
    const auto lens = wideFisheye();
    const auto scene = photograph(lens, 0.6);
    SlamEngine engine(CameraModel::fromMono(radialFit(lens)), EngineConfig{}, std::stop_token{});
    auto& map = engine.map();
    std::vector<SE3> poses;
    for (const auto& pose : scene.poses)
        poses.push_back(pose.pose_cw);
    const auto kfs = addChain(map, poses);
    std::vector<uint32_t> ids;
    for (const auto& point : scene.points)
        ids.push_back(map.createLandmark(point.pos, kfs[0]->id, {0.5f, 0.5f, 0.5f})->id);
    for (const auto& edge : scene.edges) {
        auto& kf = *kfs[size_t(edge.pose_idx)];
        Observation obs;
        obs.pixel = edge.pixel;
        if (const auto bearing = engine.camera().unprojectSensor(0u, edge.pixel))
            obs.bearing_sensor = obs.rig_dir = *bearing;
        kf.observations.push_back(obs);
        kf.descriptors.resize(kf.descriptors.size() + kRootSiftDim, 1);
        kf.landmark_ids.push_back(0);
        map.addObservation(kf.id, uint32_t(kf.observations.size() - 1), ids[size_t(edge.point_idx)]);
    }
    ASSERT_TRUE(Access::selectLens(engine, 60.0));
    const auto& found = engine.camera().monoCalibration(0);
    EXPECT_EQ(found.model, Calibration::Model::Fisheye);
    EXPECT_NEAR(found.fx, lens.fx, 0.01 * lens.fx);
    // Stored bearings must follow the new lens.
    const auto& obs = kfs[5]->observations.front();
    EXPECT_LT((obs.bearing_sensor - *engine.camera().unprojectSensor(0u, obs.pixel)).norm(), 1e-9);
    EXPECT_FALSE(Access::selectLens(engine, 60.0)) << "a fisheye is no longer a candidate";
}

namespace {
    constexpr int kDepthWidth = 504, kDepthHeight = 280;
    constexpr double kGround = 2.4; // Below the camera; +Y points down.

    // Depth map of a camera pitched down to the ground, with optional changes per pixel.
    SparseCheckView groundView(const double x, const double z,
                               const std::function<double(int, int, double)>& change = {}) {
        SparseCheckView view;
        view.width = kDepthWidth;
        view.height = kDepthHeight;
        view.fx = view.fy = 300.0;
        view.cx = 252.0;
        view.cy = 140.0;
        const double pitch = 0.35;
        view.rotation = glm::dmat3(glm::dvec3(1, 0, 0), glm::dvec3(0, std::cos(pitch), -std::sin(pitch)),
                                   glm::dvec3(0, std::sin(pitch), std::cos(pitch)));
        view.center = {x, 0.0, z};
        std::vector<float> depth(size_t(kDepthWidth) * kDepthHeight, 0.f);
        for (int v = 0; v < kDepthHeight; ++v) {
            for (int u = 0; u < kDepthWidth; ++u) {
                const glm::dvec3 ray = view.rotation * glm::dvec3((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0);
                double d = ray.y > 0.02 ? kGround / ray.y : 0.0;
                if (d > 60.0)
                    d = 0.0;
                depth[size_t(v) * kDepthWidth + size_t(u)] = float(change ? change(u, v, d) : d);
            }
        }
        const auto tensor = lfs::core::Tensor::from_vector(depth, {size_t(kDepthHeight), size_t(kDepthWidth)}, lfs::core::Device::CPU);
        view.depth = [tensor] { return tensor; };
        return view;
    }

    void addSurface(std::vector<float>& xyz, const SparseCheckView& view, const int u0, const int u1, const int v0, const int v1) {
        const auto depth = view.depth();
        for (int v = v0; v < v1; v += 6) {
            for (int u = u0; u < u1; u += 6) {
                const double d = depth.ptr<float>()[size_t(v) * kDepthWidth + size_t(u)];
                if (!(d > 0))
                    continue;
                const glm::dvec3 p =
                    view.rotation * (d * glm::dvec3((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0)) + view.center;
                xyz.insert(xyz.end(), {float(p.x), float(p.y), float(p.z)});
            }
        }
    }

    std::vector<glm::dvec3> groundLandmarks() {
        std::mt19937 rng(3);
        std::uniform_real_distribution<double> uni(-1.0, 1.0);
        std::vector<glm::dvec3> out;
        for (int i = 0; i < 20000; ++i)
            out.emplace_back(12.0 * uni(rng), kGround + 0.03 * uni(rng), 14.0 + 14.0 * uni(rng));
        return out;
    }

    size_t flagged(const SparseDepthCheck& check, const std::vector<float>& xyz) {
        const auto flags = check.contradictedPoints(xyz, {});
        return size_t(std::ranges::count(flags, uint8_t{1}));
    }
} // namespace

TEST(SlamSparseDepthCheck, SecondGroundBelowTheLandmarksIsRemoved) {
    const auto too_deep = [](int, int, const double d) { return 1.6 * d; };
    std::vector<SparseCheckView> views;
    for (int i = 0; i < 5; ++i)
        views.push_back(groundView(0.3 * i, 0.5 * i));
    views.push_back(groundView(0.4, 0.2, too_deep));
    views.push_back(groundView(0.6, 0.9, too_deep));
    std::vector<float> ground, layer;
    addSurface(ground, views[2], 0, kDepthWidth, 60, kDepthHeight);
    addSurface(layer, views[5], 60, 440, 90, 230);
    ASSERT_GT(ground.size(), 3000u);

    const SparseDepthCheck check(views, groundLandmarks(), {});
    EXPECT_EQ(check.contradictedViews(), 2u);
    EXPECT_EQ(flagged(check, ground), 0u);
    EXPECT_GT(flagged(check, layer), layer.size() / 3 * 95 / 100);

    const auto masked = check.maskDepth(5, views[5].depth());
    size_t left = 0;
    for (int v = 80; v < 220; ++v)
        for (int u = 60; u < 440; ++u)
            left += masked.ptr<float>()[size_t(v) * kDepthWidth + size_t(u)] > 0;
    EXPECT_LT(left, size_t(140 * 380 / 20));
}

TEST(SlamSparseDepthCheck, ObjectsWithoutLandmarksStay) {
    // A plain box 1.5 units ahead covers part of the view, once over correct and once over wrong ground.
    const auto box = [](const int u, const int v) { return u > 200 && u < 300 && v > 100 && v < 200; };
    const auto over_true = [&](const int u, const int v, const double d) { return box(u, v) ? 1.5 : d; };
    const auto over_false = [&](const int u, const int v, const double d) { return box(u, v) ? 1.5 : 1.6 * d; };
    const std::vector<SparseCheckView> views = {groundView(0, 0, over_true), groundView(0, 0, over_false), groundView(0.5, 0.5)};
    const SparseDepthCheck check(views, groundLandmarks(), {});
    std::vector<float> object;
    addSurface(object, views[0], 206, 296, 106, 196);
    ASSERT_GT(object.size(), 300u);
    EXPECT_EQ(flagged(check, object), 0u);
    const auto masked = check.maskDepth(1, views[1].depth());
    for (int v = 101; v < 200; ++v)
        for (int u = 201; u < 300; ++u)
            ASSERT_GT(masked.ptr<float>()[size_t(v) * kDepthWidth + size_t(u)], 0.f) << u << "," << v;
}

TEST(SlamSparseDepthCheck, OpeningsAndNarrowObjectsAreNotWrongDepth) {
    // Wall 5 units ahead whose landmarks surround a doorway into a plain room behind it.
    const auto door = [](const int u, const int v) { return u > 235 && u < 265 && v > 120 && v < 170; };
    const auto wall = [&](const int u, const int v, double) { return door(u, v) ? 9.0 : 5.0; };
    auto view = groundView(0, 0, wall);
    view.rotation = glm::dmat3(1);
    std::vector<glm::dvec3> landmarks;
    for (int v = 6; v < kDepthHeight; v += 10)
        for (int u = 6; u < kDepthWidth; u += 10)
            if (!door(u, v))
                landmarks.push_back(5.0 * glm::dvec3((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0));
    EXPECT_EQ(SparseDepthCheck({view}, landmarks, {}).contradictedViews(), 0u);

    // The depth map misses a pole with landmarks. That says nothing about the wall beside it.
    auto plain = groundView(0, 0, [](int, int, double) { return 5.0; });
    plain.rotation = glm::dmat3(1);
    std::vector<glm::dvec3> pole;
    for (int v = 6; v < kDepthHeight; v += 5)
        pole.push_back(2.0 * glm::dvec3((250.0 - plain.cx) / plain.fx, (v - plain.cy) / plain.fy, 1.0));
    std::vector<float> beside;
    addSurface(beside, plain, 220, 244, 20, 260);
    EXPECT_EQ(flagged(SparseDepthCheck({plain}, pole, {}), beside), 0u);
}

TEST(SlamSparseDepthCheck, FarSideOfAWallKeepsItsPoints) {
    // Two rooms share a wall with landmarks on one side only. The plain side is seen by its own camera.
    auto textured = groundView(0, 0, [](int, int, double) { return 4.0; });
    textured.rotation = glm::dmat3(1);
    auto plain = groundView(0, 0, [](int, int, double) { return 3.0; });
    plain.rotation = glm::dmat3(glm::dvec3(-1, 0, 0), glm::dvec3(0, 1, 0), glm::dvec3(0, 0, -1));
    plain.center = {0, 0, 9.0}; // Its wall is at z = 6, behind the textured one at z = 4.
    std::vector<glm::dvec3> landmarks;
    for (int v = 6; v < kDepthHeight; v += 10)
        for (int u = 6; u < kDepthWidth; u += 10)
            landmarks.push_back(4.0 * glm::dvec3((u - textured.cx) / textured.fx, (v - textured.cy) / textured.fy, 1.0));
    std::vector<float> far_side;
    addSurface(far_side, plain, 0, kDepthWidth, 0, kDepthHeight);
    EXPECT_EQ(flagged(SparseDepthCheck({textured, plain}, landmarks, {}), far_side), 0u);
}

TEST(SlamSparseDepthCheck, WithoutEvidenceNothingChanges) {
    const std::vector<SparseCheckView> views = {groundView(0, 0, [](int, int, const double d) { return 1.6 * d; })};
    std::vector<float> points;
    addSurface(points, views[0], 0, kDepthWidth, 60, kDepthHeight);
    const SparseDepthCheck blind(views, {}, {});
    EXPECT_EQ(blind.contradictedViews(), 0u);
    EXPECT_EQ(flagged(blind, points), 0u);
    const auto depth = views[0].depth();
    EXPECT_EQ(blind.maskDepth(0, depth).ptr<float>(), depth.ptr<float>());
    EXPECT_EQ(flagged(SparseDepthCheck({}, groundLandmarks(), {}), points), 0u);
}

TEST(SlamSparseDepthCheck, CoherentTenPercentUndergroundCraterIsRemoved) {
    // Models a 10% behind-landmark underground bowl (e.g. 18m crater at 180m aerial range)
    // surrounded by flat ground landmarks; must be caught by the tight surrounded consensus check.
    const auto crater = [](int, int, const double d) { return 1.11 * d; };
    std::vector<SparseCheckView> views;
    for (int i = 0; i < 4; ++i)
        views.push_back(groundView(0.3 * i, 0.5 * i));
    views.push_back(groundView(0.4, 0.2, crater));
    views.push_back(groundView(0.6, 0.8, crater));
    std::vector<float> ground, bowl;
    addSurface(ground, views[1], 0, kDepthWidth, 60, kDepthHeight);
    addSurface(bowl, views[4], 80, 420, 100, 220);
    ASSERT_GT(bowl.size(), 1500u);

    const SparseDepthCheck check(views, groundLandmarks(), {});
    EXPECT_EQ(check.contradictedViews(), 2u);
    EXPECT_EQ(flagged(check, ground), 0u);
    EXPECT_GT(flagged(check, bowl), bowl.size() / 3 * 90 / 100);
}

TEST(SlamSparseDepthCheck, UnrefinedLearnedCraterBetweenMvsLandmarksIsMaskedWhileMvsStays) {
    // When MVS snaps textured pixels (confidence = 1) to the true ground while leaving
    // smooth patches (confidence = 0) at raw learned depth 18% behind the landmarks, the
    // unrefined pixels must be masked via pre-MVS learned_depth while MVS pixels survive.
    auto mvs_view = groundView(0.4, 0.2);
    const auto raw_seed_view = groundView(0.4, 0.2, [](int, int, const double d) { return 1.18 * d; });
    auto conf = lfs::core::Tensor::zeros({size_t(kDepthHeight), size_t(kDepthWidth)}, lfs::core::Device::CPU);
    auto mixed = lfs::core::Tensor::empty_unpinned({size_t(kDepthHeight), size_t(kDepthWidth)});
    const auto true_d = mvs_view.depth();
    const auto seed_d = raw_seed_view.depth();
    const float* td = true_d.ptr<float>();
    const float* sd = seed_d.ptr<float>();
    float* md = mixed.ptr<float>();
    float* cp = conf.ptr<float>();
    for (int v = 0; v < kDepthHeight; ++v) {
        for (int u = 0; u < kDepthWidth; ++u) {
            const size_t i = size_t(v) * size_t(kDepthWidth) + size_t(u);
            // Smooth patch [180..250) left unrefined; patch [250..320) MVS-trapped near contradicted seed (1.14*d);
            // surrounding MVS pixels snapped cleanly to the true ground (1.0*d).
            const bool smooth_gap = u >= 180 && u < 250 && v >= 110 && v < 200;
            const bool mvs_trapped = u >= 250 && u < 320 && v >= 110 && v < 200;
            cp[i] = smooth_gap ? 0.f : 1.f;
            md[i] = smooth_gap ? sd[i] : (mvs_trapped ? float(1.14 * td[i]) : td[i]);
        }
    }
    mvs_view.depth = [mixed]() { return mixed; };
    mvs_view.learned_depth = raw_seed_view.depth;
    mvs_view.confidence = conf;

    const SparseDepthCheck check({mvs_view}, groundLandmarks(), {});
    EXPECT_EQ(check.contradictedViews(), 1u);
    const auto masked = check.maskDepth(0, mixed);
    const float* mp = masked.ptr<float>();
    size_t gap_remaining = 0, mvs_kept = 0, mvs_total = 0;
    for (int v = 110; v < 200; ++v) {
        for (int u = 100; u < 400; ++u) {
            const size_t i = size_t(v) * size_t(kDepthWidth) + size_t(u);
            if (u >= 180 && u < 320) {
                if (mp[i] > 0.f)
                    ++gap_remaining;
            } else {
                ++mvs_total;
                if (mp[i] > 0.f)
                    ++mvs_kept;
            }
        }
    }
    EXPECT_LT(gap_remaining, size_t(140 * 90 / 20));
    EXPECT_EQ(mvs_kept, mvs_total);
}

namespace {
    // Deterministic high-contrast cobblestone-like procedural texture on world (x, z).
    uint8_t cobblestoneLuma(const double x, const double z) {
        const double v = 128.0 +
                         48.0 * std::sin(7.3 * x + 1.9 * z) * std::cos(6.1 * z - 2.3 * x) +
                         32.0 * std::sin(17.1 * x - 11.7 * z) +
                         24.0 * std::cos(23.5 * z + 13.9 * x);
        return static_cast<uint8_t>(std::clamp(std::lround(v), 10L, 245L));
    }

    // Distinct high-contrast texture for a real foreground occluder object.
    uint8_t occluderLuma(const double x, const double z) {
        const double v = 128.0 +
                         55.0 * std::cos(19.0 * x + 15.0 * z) +
                         40.0 * std::sin(29.0 * x - 21.0 * z);
        return static_cast<uint8_t>(std::clamp(std::lround(v), 10L, 245L));
    }

    // Renders a calibrated RGB image of the textured ground (and optional real 3D foreground slab).
    lfs::core::Tensor renderGroundSceneRgb(const SparseCheckView& view,
                                           const bool with_real_slab = false,
                                           const double slab_y = kGround - 0.55) {
        std::vector<uint8_t> rgb(size_t(kDepthWidth) * size_t(kDepthHeight) * 3, 128);
        for (int v = 0; v < kDepthHeight; ++v) {
            for (int u = 0; u < kDepthWidth; ++u) {
                const glm::dvec3 ray =
                    view.rotation * glm::dvec3((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0);
                uint8_t luma = 128;
                bool hit_slab = false;
                if (with_real_slab && ray.y > 0.02) {
                    const double d_slab = (slab_y - view.center.y) / ray.y;
                    if (d_slab > 0.5 && d_slab < 40.0) {
                        const glm::dvec3 p = view.center + d_slab * ray;
                        if (p.x >= -1.2 && p.x <= 1.2 && p.z >= 5.2 && p.z <= 8.2) {
                            luma = occluderLuma(p.x, p.z);
                            hit_slab = true;
                        }
                    }
                }
                if (!hit_slab && ray.y > 0.02) {
                    const double d = (kGround - view.center.y) / ray.y;
                    if (d > 0.5 && d < 60.0) {
                        const glm::dvec3 p = view.center + d * ray;
                        luma = cobblestoneLuma(p.x, p.z);
                    }
                }
                const size_t off = (size_t(v) * size_t(kDepthWidth) + size_t(u)) * 3;
                rgb[off + 0] = luma;
                rgb[off + 1] = luma;
                rgb[off + 2] = luma;
            }
        }
        auto tensor = lfs::core::Tensor::empty(
            {size_t(kDepthHeight), size_t(kDepthWidth), size_t{3}},
            lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        std::memcpy(tensor.ptr<uint8_t>(), rgb.data(), rgb.size());
        return tensor;
    }

    std::vector<glm::dvec3> denseRoadLandmarks() {
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> uni(-1.0, 1.0);
        std::vector<glm::dvec3> out;
        out.reserve(16000);
        for (int i = 0; i < 16000; ++i)
            out.emplace_back(10.0 * uni(rng), kGround + 0.003 * uni(rng), 10.0 + 10.0 * uni(rng));
        return out;
    }
} // namespace

TEST(SlamSparseDepthCheck, TwoSidedCheckRejectsElevatedFalseRoadConfirmedByPhotometricZncc) {
    // Models Astra-4's Volvo road failure: learned depth raises the road by +18 cm in a patch
    // while triangulated landmarks sit within 3 mm of the real cobblestone road, and multi-view
    // photographs confirm the lower road plane across independent baselines.
    auto make_view = [](const double cx, const double cz, const double ts, const bool elevated_false_mound) {
        auto view = groundView(cx, cz);
        view.timestamp = ts;
        const auto rgb = renderGroundSceneRgb(view, /*with_real_slab=*/false);
        view.rgb = [rgb] { return rgb; };
        if (elevated_false_mound) {
            const auto base_d = view.depth();
            auto mound_d = lfs::core::Tensor::empty_unpinned({size_t(kDepthHeight), size_t(kDepthWidth)});
            const float* src = base_d.ptr<float>();
            float* dst = mound_d.ptr<float>();
            for (int v = 0; v < kDepthHeight; ++v) {
                for (int u = 0; u < kDepthWidth; ++u) {
                    const size_t i = size_t(v) * size_t(kDepthWidth) + size_t(u);
                    const glm::dvec3 ray =
                        view.rotation * glm::dvec3((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0);
                    float d = src[i];
                    if (d > 0.f && ray.y > 0.02) {
                        const glm::dvec3 p_road = view.center + double(d) * ray;
                        if (p_road.x >= -1.8 && p_road.x <= 1.8 && p_road.z >= 4.5 && p_road.z <= 9.5) {
                            d = float((kGround - 0.18 - view.center.y) / ray.y);
                        }
                    }
                    dst[i] = d;
                }
            }
            view.depth = [mound_d] { return mound_d; };
        }
        return view;
    };

    const std::vector<SparseCheckView> views = {
        make_view(-1.4, 0.0, 0.0, false),
        make_view(-0.5, 0.3, 2.0, false),
        make_view(0.0, 0.0, 4.0, true), // Bad view 1 with +18 cm elevated false road mound.
        make_view(0.6, 0.2, 6.0, true), // Bad view 2 (independent baseline) with same false road mound.
        make_view(1.3, 0.5, 8.0, false),
        make_view(1.9, -0.2, 10.0, false),
    };

    const SparseDepthCheck check(views, denseRoadLandmarks(), {});
    EXPECT_EQ(check.contradictedViews(), 2u);
    EXPECT_TRUE(check.contradicted(2));
    EXPECT_TRUE(check.contradicted(3));
    EXPECT_FALSE(check.contradicted(0));

    // Verify 4-state votes directly: false mound pixel is InFrontOfSurface, clean road is SupportedSurface.
    const auto bad_depth = views[2].depth();
    const float mound_z = bad_depth.ptr<float>()[size_t(150) * size_t(kDepthWidth) + size_t(252)];
    EXPECT_EQ(check.pixelVote(2, 252, 150, mound_z), lfs::slam::SparseDepthVote::InFrontOfSurface);
    const auto good_depth = views[0].depth();
    const float road_z = good_depth.ptr<float>()[size_t(150) * size_t(kDepthWidth) + size_t(252)];
    EXPECT_EQ(check.pixelVote(0, 252, 150, road_z), lfs::slam::SparseDepthVote::SupportedSurface);

    // Points inside the false mound (z in [4.9, 8.0], x in [-1.1, 1.1]) are rejected when >= 2
    // independent bad views contradict them; points on the true road survive.
    std::vector<float> false_mound_pts;
    addSurface(false_mound_pts, views[2], 215, 290, 124, 170);
    std::vector<float> true_road_pts;
    addSurface(true_road_pts, views[0], 120, 380, 120, 230);
    ASSERT_GT(false_mound_pts.size(), 150u);
    EXPECT_GT(flagged(check, false_mound_pts), false_mound_pts.size() / 3 * 85 / 100);
    EXPECT_EQ(flagged(check, true_road_pts), 0u);

    const auto masked = check.maskDepth(2, bad_depth);
    size_t mound_remaining = 0, mound_total = 0;
    for (int v = 124; v < 170; ++v) {
        for (int u = 215; u < 290; ++u) {
            ++mound_total;
            if (masked.ptr<float>()[size_t(v) * size_t(kDepthWidth) + size_t(u)] > 0.f)
                ++mound_remaining;
        }
    }
    EXPECT_LT(mound_remaining, mound_total / 10);
    // Clean road below the mound (v in [195..225]) remains unmasked.
    size_t clean_remaining = 0, clean_total = 0;
    for (int v = 195; v < 225; ++v) {
        for (int u = 215; u < 290; ++u) {
            ++clean_total;
            if (masked.ptr<float>()[size_t(v) * size_t(kDepthWidth) + size_t(u)] > 0.f)
                ++clean_remaining;
        }
    }
    EXPECT_EQ(clean_remaining, clean_total);
}

TEST(SlamSparseDepthCheck, InvalidOrOccludedDensePatchAbstainsInsteadOfScoringMinusOne) {
    // Regression test for Astra P0.7: when the dense-hypothesis patch is masked/occluded in
    // source views while the landmark-plane patch remains valid, comparison MUST abstain rather
    // than substituting -1.0 for the missing dense patch.
    auto make_view = [](const double cx, const double cz, const double ts, const bool elevated) {
        auto view = groundView(cx, cz);
        view.timestamp = ts;
        const auto rgb = renderGroundSceneRgb(view, /*with_real_slab=*/false);
        view.rgb = [rgb] { return rgb; };
        if (elevated) {
            const auto base_d = view.depth();
            auto mound_d = lfs::core::Tensor::empty_unpinned({size_t(kDepthHeight), size_t(kDepthWidth)});
            const float* src = base_d.ptr<float>();
            float* dst = mound_d.ptr<float>();
            for (int v = 0; v < kDepthHeight; ++v) {
                for (int u = 0; u < kDepthWidth; ++u) {
                    const size_t i = size_t(v) * size_t(kDepthWidth) + size_t(u);
                    const glm::dvec3 ray =
                        view.rotation * glm::dvec3((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0);
                    float d = src[i];
                    if (d > 0.f && ray.y > 0.02) {
                        const glm::dvec3 p_road = view.center + double(d) * ray;
                        if (p_road.x >= -2.2 && p_road.x <= 2.2 && p_road.z >= 4.0 && p_road.z <= 10.0)
                            d = float((kGround - 0.55 - view.center.y) / ray.y);
                    }
                    dst[i] = d;
                }
            }
            view.depth = [mound_d] { return mound_d; };
        }
        return view;
    };

    const std::vector<SparseCheckView> base_views = {
        make_view(-1.4, 0.0, 0.0, false),
        make_view(-0.9, 0.2, 2.0, false),
        make_view(0.0, 0.0, 4.0, true), // Reference view with +55 cm false elevation.
        make_view(0.9, 0.2, 6.0, false),
        make_view(1.4, 0.0, 8.0, false),
    };
    const auto landmarks = denseRoadLandmarks();
    const auto bad_depth = base_views[2].depth();
    const float mound_z = bad_depth.ptr<float>()[size_t(150) * size_t(kDepthWidth) + size_t(252)];

    // Baseline without occlusion: cell (252, 150) IS verified as InFrontOfSurface.
    const SparseDepthCheck unmasked_check(base_views, landmarks, {});
    ASSERT_EQ(unmasked_check.pixelVote(2, 252, 150, mound_z), lfs::slam::SparseDepthVote::InFrontOfSurface);

    // Mask out ONLY the dense-hypothesis projection in every source view while keeping the
    // lower landmark-plane projection 100% valid and unmasked.
    std::vector<SparseCheckView> occluded_views = base_views;
    const auto& ref = base_views[2];
    const glm::dvec3 ray_center =
        ref.rotation * glm::dvec3((252.0 - ref.cx) / ref.fx, (150.0 - ref.cy) / ref.fy, 1.0);
    const glm::dvec3 x_dense = ref.center + double(mound_z) * ray_center;
    for (size_t s : {size_t{0}, size_t{1}, size_t{3}, size_t{4}}) {
        auto mask = lfs::core::Tensor::empty(
            {size_t(kDepthHeight), size_t(kDepthWidth)}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        std::memset(mask.ptr<uint8_t>(), 255, mask.numel());
        const glm::dmat3 w2c = glm::transpose(occluded_views[s].rotation);
        const glm::dvec3 psd = w2c * (x_dense - occluded_views[s].center);
        const int sdx = int(std::lround(occluded_views[s].fx * psd.x / psd.z + occluded_views[s].cx));
        const int sdy = int(std::lround(occluded_views[s].fy * psd.y / psd.z + occluded_views[s].cy));
        uint8_t* mp = mask.ptr<uint8_t>();
        for (int yy = std::max(0, sdy - 8); yy <= std::min(kDepthHeight - 1, sdy + 8); ++yy) {
            for (int xx = std::max(0, sdx - 8); xx <= std::min(kDepthWidth - 1, sdx + 8); ++xx)
                mp[size_t(yy) * size_t(kDepthWidth) + size_t(xx)] = 0;
        }
        occluded_views[s].valid_mask = mask;
    }

    const SparseDepthCheck occluded_check(occluded_views, landmarks, {});
    EXPECT_EQ(occluded_check.pixelVote(2, 252, 150, mound_z), lfs::slam::SparseDepthVote::Unknown);
}

TEST(SlamSparseDepthCheck, CloserForegroundObjectInSameCellAndHighConfidenceArePreserved) {
    // Regression test for Astra P0.7:
    // 1. Inside an 8x8 cell verified as InFrontOfSurface for an erroneous road band (~5.5 m),
    //    a genuinely closer foreground object pixel (2.0 m) crossing the SAME 8x8 cell MUST survive.
    // 2. High MVS confidence (>= 0.5) vetoes learned-depth InFrontOfSurface rejection.
    auto make_view = [](const double cx, const double cz, const double ts, const bool elevated) {
        auto view = groundView(cx, cz);
        view.timestamp = ts;
        const auto rgb = renderGroundSceneRgb(view, /*with_real_slab=*/false);
        view.rgb = [rgb] { return rgb; };
        if (elevated) {
            const auto base_d = view.depth();
            auto mound_d = lfs::core::Tensor::empty_unpinned({size_t(kDepthHeight), size_t(kDepthWidth)});
            const float* src = base_d.ptr<float>();
            float* dst = mound_d.ptr<float>();
            for (int v = 0; v < kDepthHeight; ++v) {
                for (int u = 0; u < kDepthWidth; ++u) {
                    const size_t i = size_t(v) * size_t(kDepthWidth) + size_t(u);
                    const glm::dvec3 ray =
                        view.rotation * glm::dvec3((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0);
                    float d = src[i];
                    if (d > 0.f && ray.y > 0.02) {
                        const glm::dvec3 p_road = view.center + double(d) * ray;
                        if (p_road.x >= -1.8 && p_road.x <= 1.8 && p_road.z >= 4.5 && p_road.z <= 9.5)
                            d = float((kGround - 0.18 - view.center.y) / ray.y);
                    }
                    dst[i] = d;
                }
            }
            view.depth = [mound_d] { return mound_d; };
        }
        return view;
    };

    std::vector<SparseCheckView> views = {
        make_view(-1.2, 0.0, 0.0, false),
        make_view(-0.4, 0.3, 2.0, false),
        make_view(0.0, 0.0, 4.0, true),
        make_view(0.6, 0.2, 6.0, false),
        make_view(1.3, 0.5, 8.0, false),
    };
    const auto bad_depth = views[2].depth();
    const size_t idx_fg = size_t(150) * size_t(kDepthWidth) + size_t(252);
    const size_t idx_mound = size_t(150) * size_t(kDepthWidth) + size_t(253); // Same 8x8 cell [248..255, 144..151].
    const float mound_z = bad_depth.ptr<float>()[idx_mound];

    const SparseDepthCheck check(views, denseRoadLandmarks(), {});
    ASSERT_EQ(check.pixelVote(2, 253, 150, mound_z), lfs::slam::SparseDepthVote::InFrontOfSurface);
    // Closer foreground depth (2.0 m) in the EXACT SAME 8x8 cell is outside the erroneous band -> Unknown!
    EXPECT_EQ(check.pixelVote(2, 252, 150, 2.0f), lfs::slam::SparseDepthVote::Unknown);

    auto mixed = bad_depth.clone();
    mixed.ptr<float>()[idx_fg] = 2.0f;
    const auto masked = check.maskDepth(2, mixed);
    EXPECT_FLOAT_EQ(masked.ptr<float>()[idx_fg], 2.0f);
    EXPECT_FLOAT_EQ(masked.ptr<float>()[idx_mound], 0.0f);

    // Learned-depth confidence protection: strong MVS confidence (0.9) vetoes learned-grid rejection,
    // while unrefined learned depth (confidence 0.0) in the same cell is still masked.
    auto learned_views = views;
    learned_views[2].learned_depth = views[2].depth;
    learned_views[2].depth = views[0].depth; // Clean final MVS depth except at our tested pixels.
    auto conf = lfs::core::Tensor::zeros({size_t(kDepthHeight), size_t(kDepthWidth)}, lfs::core::Device::CPU);
    conf.ptr<float>()[idx_fg] = 0.9f;    // High measured MVS foreground confidence.
    conf.ptr<float>()[idx_mound] = 0.0f; // Unrefined raw learned depth.
    learned_views[2].confidence = conf;

    const SparseDepthCheck learned_check(learned_views, denseRoadLandmarks(), {});
    const auto learned_masked = learned_check.maskDepth(2, bad_depth);
    EXPECT_FLOAT_EQ(learned_masked.ptr<float>()[idx_fg], bad_depth.ptr<float>()[idx_fg]);
    EXPECT_FLOAT_EQ(learned_masked.ptr<float>()[idx_mound], 0.0f);
}

TEST(SlamSparseDepthCheck, SingleUnopposedContradictionCannotDeletePoint) {
    // Regression test for Astra P0.7: a single contradicted view can mask its own depth map,
    // but point-level deletion MUST require >= 2 independent contradicting views.
    auto make_view = [](const double cx, const double cz, const double ts, const bool elevated) {
        auto view = groundView(cx, cz);
        view.timestamp = ts;
        const auto rgb = renderGroundSceneRgb(view, /*with_real_slab=*/false);
        view.rgb = [rgb] { return rgb; };
        if (elevated) {
            const auto base_d = view.depth();
            auto mound_d = lfs::core::Tensor::empty_unpinned({size_t(kDepthHeight), size_t(kDepthWidth)});
            const float* src = base_d.ptr<float>();
            float* dst = mound_d.ptr<float>();
            for (int v = 0; v < kDepthHeight; ++v) {
                for (int u = 0; u < kDepthWidth; ++u) {
                    const size_t i = size_t(v) * size_t(kDepthWidth) + size_t(u);
                    const glm::dvec3 ray =
                        view.rotation * glm::dvec3((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0);
                    float d = src[i];
                    if (d > 0.f && ray.y > 0.02) {
                        const glm::dvec3 p_road = view.center + double(d) * ray;
                        if (p_road.x >= -1.8 && p_road.x <= 1.8 && p_road.z >= 4.5 && p_road.z <= 9.5)
                            d = float((kGround - 0.18 - view.center.y) / ray.y);
                    }
                    dst[i] = d;
                }
            }
            view.depth = [mound_d] { return mound_d; };
        }
        return view;
    };

    const std::vector<SparseCheckView> views = {
        make_view(-1.2, 0.0, 0.0, false),
        make_view(-0.4, 0.3, 2.0, false),
        make_view(0.0, 0.0, 4.0, true), // ONLY ONE bad view.
        make_view(0.6, 0.2, 6.0, false),
        make_view(1.3, 0.5, 8.0, false),
    };
    const SparseDepthCheck check(views, denseRoadLandmarks(), {});
    ASSERT_EQ(check.contradictedViews(), 1u);
    ASSERT_TRUE(check.contradicted(2));

    std::vector<float> single_view_pts;
    addSurface(single_view_pts, views[2], 215, 290, 124, 170);
    ASSERT_GT(single_view_pts.size(), 150u);
    EXPECT_EQ(flagged(check, single_view_pts), 0u);
}

TEST(SlamSparseDepthCheck, AuthoritativeLidarDepthIsExcludedAndVetoesDeletion) {
    // Regression test for Astra P0.7: authoritative LiDAR views are completely excluded from
    // contradiction rejection and veto point-level deletion even when multiple visual views disagree.
    auto make_view = [](const double cx, const double cz, const double ts, const bool elevated,
                        const bool lidar = false) {
        auto view = groundView(cx, cz);
        view.timestamp = ts;
        view.authoritative_lidar = lidar;
        const auto rgb = renderGroundSceneRgb(view, /*with_real_slab=*/false);
        view.rgb = [rgb] { return rgb; };
        if (elevated) {
            const auto base_d = view.depth();
            auto mound_d = lfs::core::Tensor::empty_unpinned({size_t(kDepthHeight), size_t(kDepthWidth)});
            const float* src = base_d.ptr<float>();
            float* dst = mound_d.ptr<float>();
            for (int v = 0; v < kDepthHeight; ++v) {
                for (int u = 0; u < kDepthWidth; ++u) {
                    const size_t i = size_t(v) * size_t(kDepthWidth) + size_t(u);
                    const glm::dvec3 ray =
                        view.rotation * glm::dvec3((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0);
                    float d = src[i];
                    if (d > 0.f && ray.y > 0.02) {
                        const glm::dvec3 p_road = view.center + double(d) * ray;
                        if (p_road.x >= -1.8 && p_road.x <= 1.8 && p_road.z >= 4.5 && p_road.z <= 9.5)
                            d = float((kGround - 0.18 - view.center.y) / ray.y);
                    }
                    dst[i] = d;
                }
            }
            view.depth = [mound_d] { return mound_d; };
        }
        return view;
    };

    // 1. Authoritative LiDAR view itself is NEVER marked contradicted and maskDepth returns it untouched.
    {
        const std::vector<SparseCheckView> views = {
            make_view(-1.2, 0.0, 0.0, false),
            make_view(-0.4, 0.3, 2.0, false),
            make_view(0.0, 0.0, 4.0, true, /*lidar=*/true),
            make_view(0.6, 0.2, 6.0, false),
            make_view(1.3, 0.5, 8.0, false),
        };
        const SparseDepthCheck check(views, denseRoadLandmarks(), {});
        EXPECT_FALSE(check.contradicted(2));
        EXPECT_EQ(check.contradictedViews(), 0u);
        const auto d = views[2].depth();
        EXPECT_EQ(check.maskDepth(2, d).ptr<float>(), d.ptr<float>());
    }

    // 2. Authoritative LiDAR support vetoes point-level deletion even when 2 visual views contradict.
    {
        const std::vector<SparseCheckView> views = {
            make_view(-1.4, 0.0, 0.0, false),
            make_view(-0.5, 0.3, 2.0, false),
            make_view(0.0, 0.0, 4.0, true, /*lidar=*/false),
            make_view(0.6, 0.2, 6.0, true, /*lidar=*/false),
            make_view(0.25, 0.1, 5.0, true, /*lidar=*/true), // Authoritative LiDAR confirms surface.
            make_view(1.3, 0.5, 8.0, false),
            make_view(1.9, -0.2, 10.0, false),
        };
        const SparseDepthCheck check(views, denseRoadLandmarks(), {});
        ASSERT_EQ(check.contradictedViews(), 2u);
        ASSERT_FALSE(check.contradicted(4));
        std::vector<float> lidar_supported_pts;
        addSurface(lidar_supported_pts, views[2], 215, 290, 124, 170);
        ASSERT_GT(lidar_supported_pts.size(), 150u);
        EXPECT_EQ(flagged(check, lidar_supported_pts), 0u);
    }
}

TEST(SlamSparseDepthCheck, GenuineTexturedForegroundOccluderIsPreserved) {
    // A REAL textured slab sitting 55 cm above the road is photographed by all views.
    // Even though triangulated road landmarks lie behind the slab, photometric ZNCC favors the
    // real slab surface over the hidden road, so the slab MUST NOT be discarded.
    constexpr double kSlabY = kGround - 0.55;
    auto make_view = [&](const double cx, const double cz, const double ts) {
        auto view = groundView(cx, cz);
        view.timestamp = ts;
        const auto rgb = renderGroundSceneRgb(view, /*with_real_slab=*/true, kSlabY);
        view.rgb = [rgb] { return rgb; };
        const auto base_d = view.depth();
        auto scene_d = lfs::core::Tensor::empty_unpinned({size_t(kDepthHeight), size_t(kDepthWidth)});
        const float* src = base_d.ptr<float>();
        float* dst = scene_d.ptr<float>();
        for (int v = 0; v < kDepthHeight; ++v) {
            for (int u = 0; u < kDepthWidth; ++u) {
                const size_t i = size_t(v) * size_t(kDepthWidth) + size_t(u);
                const glm::dvec3 ray =
                    view.rotation * glm::dvec3((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0);
                float d = src[i];
                if (ray.y > 0.02) {
                    const double d_slab = (kSlabY - view.center.y) / ray.y;
                    if (d_slab > 0.5 && d_slab < 40.0) {
                        const glm::dvec3 p = view.center + d_slab * ray;
                        if (p.x >= -1.2 && p.x <= 1.2 && p.z >= 5.2 && p.z <= 8.2)
                            d = float(d_slab);
                    }
                }
                dst[i] = d;
            }
        }
        view.depth = [scene_d] { return scene_d; };
        return view;
    };

    const std::vector<SparseCheckView> views = {
        make_view(-1.1, 0.0, 0.0),
        make_view(-0.4, 0.2, 2.0),
        make_view(0.0, 0.0, 4.0),
        make_view(0.5, 0.2, 6.0),
        make_view(1.1, 0.4, 8.0),
    };

    const SparseDepthCheck check(views, denseRoadLandmarks(), {});
    EXPECT_EQ(check.contradictedViews(), 0u);
    const auto slab_depth = views[2].depth();
    const float slab_z = slab_depth.ptr<float>()[size_t(120) * size_t(kDepthWidth) + size_t(252)];
    EXPECT_NE(check.pixelVote(2, 252, 120, slab_z), lfs::slam::SparseDepthVote::InFrontOfSurface);
    std::vector<float> slab_pts;
    addSurface(slab_pts, views[2], 220, 284, 108, 134);
    ASSERT_GT(slab_pts.size(), 90u);
    EXPECT_EQ(flagged(check, slab_pts), 0u);
}

TEST(SlamSparseDepthCheck, MultiLayerLandmarksAndDuplicateBaselineAbstainFromFrontRejection) {
    auto make_elevated = [](const double cx, const double cz, const bool elevated) {
        auto view = groundView(cx, cz);
        const auto rgb = renderGroundSceneRgb(view, /*with_real_slab=*/false);
        view.rgb = [rgb] { return rgb; };
        if (elevated) {
            const auto base_d = view.depth();
            auto mound_d = lfs::core::Tensor::empty_unpinned({size_t(kDepthHeight), size_t(kDepthWidth)});
            const float* src = base_d.ptr<float>();
            float* dst = mound_d.ptr<float>();
            for (int v = 0; v < kDepthHeight; ++v) {
                for (int u = 0; u < kDepthWidth; ++u) {
                    const size_t i = size_t(v) * size_t(kDepthWidth) + size_t(u);
                    const glm::dvec3 ray =
                        view.rotation * glm::dvec3((u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0);
                    float d = src[i];
                    if (d > 0.f && ray.y > 0.02)
                        d = float((kGround - 0.18 - view.center.y) / ray.y);
                    dst[i] = d;
                }
            }
            view.depth = [mound_d] { return mound_d; };
        }
        return view;
    };

    // 1. Two nearly co-located source views provide only ONE independent baseline -> must abstain.
    {
        const std::vector<SparseCheckView> views = {
            make_elevated(0.0, 0.0, true),
            make_elevated(0.8, 0.0, false),
            make_elevated(0.81, 0.0, false), // Same viewing angle (< 3 deg separation) as view 1.
        };
        const SparseDepthCheck check(views, denseRoadLandmarks(), {});
        EXPECT_EQ(check.contradictedViews(), 0u);
    }

    // 2. Ambiguous multi-layer landmark neighborhood (50% at kGround, 50% at kGround + 0.6) -> must abstain.
    {
        auto multi_layer = denseRoadLandmarks();
        for (size_t i = 0; i < multi_layer.size(); i += 2)
            multi_layer[i].y += 0.60;
        const std::vector<SparseCheckView> views = {
            make_elevated(-1.0, 0.0, false),
            make_elevated(0.0, 0.0, true),
            make_elevated(1.0, 0.0, false),
            make_elevated(1.5, 0.4, false),
        };
        const SparseDepthCheck check(views, multi_layer, {});
        EXPECT_EQ(check.contradictedViews(), 0u);
    }

    // 3. Deterministic pairwise independence even when >16 early contradicting views are co-located
    //    and only the 19th view provides the required >= 3 deg independent baseline!
    {
        std::vector<SparseCheckView> views_fwd;
        views_fwd.push_back(make_elevated(-1.0, 0.0, false));
        views_fwd.push_back(make_elevated(1.0, 0.0, false));
        for (int k = 0; k < 18; ++k)
            views_fwd.push_back(make_elevated(0.0 + 1e-4 * k, 0.0, true));
        views_fwd.push_back(make_elevated(0.85, 0.35, true)); // Independent baseline contradicting view!
        std::vector<SparseCheckView> views_rev(views_fwd.rbegin(), views_fwd.rend());

        std::vector<float> mound_pts;
        addSurface(mound_pts, views_fwd[2], 220, 284, 140, 165);
        ASSERT_GT(mound_pts.size(), 90u);
        const SparseDepthCheck check_fwd(views_fwd, denseRoadLandmarks(), {});
        const SparseDepthCheck check_rev(views_rev, denseRoadLandmarks(), {});
        const auto flags_fwd = check_fwd.contradictedPoints(mound_pts, {});
        const auto flags_rev = check_rev.contradictedPoints(mound_pts, {});
        EXPECT_EQ(flags_fwd, flags_rev);
        const size_t n_flagged = std::count(flags_fwd.begin(), flags_fwd.end(), uint8_t{1});
        EXPECT_GT(n_flagged, mound_pts.size() / 6);
    }
}

TEST(SlamSrtMetadata, LegacyFlightReadoutsKeepHeightAndSignedSpeedSeparateFromGps) {
    const auto sample = parseDjiFlightSample(
        "F/2.8, SS 30.15, ISO 330, EV 0, DZOOM 1.000, GPS (-81.70, 43.73, 22), "
        "D 1.47m, H 103.20m, H.S 0.00m/s, V.S -2.50m/s ");
    ASSERT_TRUE(sample);
    EXPECT_EQ(sample->distance_m, 1.47);
    EXPECT_EQ(sample->relative_height_m, 103.2);
    EXPECT_EQ(sample->horizontal_speed_mps, 0.0);
    EXPECT_EQ(sample->vertical_speed_mps, -2.5);

    const auto partial = parseDjiFlightSample("GPS (0,0,20), D -1m, H.S 3m/s, V.S nanm/s");
    ASSERT_TRUE(partial);
    EXPECT_FALSE(partial->distance_m);
    EXPECT_FALSE(partial->relative_height_m);
    EXPECT_EQ(partial->horizontal_speed_mps, 3.0);
    EXPECT_FALSE(partial->vertical_speed_mps);
    const auto duplicate = parseDjiFlightSample("GPS (0,0,20), H 3m, H 6m, V.S +2.5m/s");
    ASSERT_TRUE(duplicate);
    EXPECT_FALSE(duplicate->relative_height_m);
    EXPECT_EQ(duplicate->vertical_speed_mps, 2.5);
    EXPECT_FALSE(parseDjiFlightSample("GPS (0,0,20), H 3m, H.S 4km/h, V.S 5m"));
    EXPECT_FALSE(parseDjiFlightSample("D 1m, H 2m, H.S 3m/s, V.S 4m/s"));
    EXPECT_FALSE(parseDjiFlightSample("[latitude: 43.73] [longitude: -81.70] [rel_alt: 2]"));
}

TEST(SlamSrtMetadata, ParsesPotensicDjiLegacyDeduplicatesAndBuildsSharedEnuTrack) {
    using namespace lfs::slam;
    // Potensic format: GPS:(lon,lat) with repeated 1 Hz fixes across ~0.5s cues + relative H:122m.
    const std::string potensic_srt =
        "1\n"
        "00:00:00,000 --> 00:00:00,500\n"
        "{\\a2\\fs8}F1.8 SS:1/1433 ISO: 113 EV:0.0 H:122m D:174m HS:0.0km/h DS:0.0km/h GPS:(-81.707985,43.733658) ZOOM:1.00X\n\n"
        "2\n"
        "00:00:00,500 --> 00:00:01,000\n"
        "{\\a2\\fs8}F1.8 SS:1/1433 ISO: 113 EV:0.0 H:122m D:174m HS:0.0km/h DS:0.0km/h GPS:(-81.707985,43.733658) ZOOM:1.00X\n\n"
        "3\n"
        "00:00:01,000 --> 00:00:02,000\n"
        "{\\a2\\fs8}F1.8 SS:1/1433 ISO: 113 EV:0.0 H:122m D:174m HS:10.0km/h DS:0.0km/h GPS:(0.000000,0.000000) ZOOM:1.00X\n\n"
        "4\n"
        "00:00:02,000 --> 00:00:03,000\n"
        "{\\a2\\fs8}F1.8 SS:1/1433 ISO: 113 EV:0.0 H:122m D:175m HS:12.0km/h DS:0.0km/h GPS:(-81.707860,43.733658) ZOOM:1.00X\n";

    const auto parsed = readSrtMetadataFromText(potensic_srt);
    ASSERT_TRUE(parsed.has_value());
    EXPECT_TRUE(parsed->recognized);
    EXPECT_EQ(parsed->format, "potensic");
    // Blocks 1 & 2 deduplicate to midpoint 0.5s; block 3 (0,0) rejected; block 4 at 2.5s.
    ASSERT_EQ(parsed->gps.size(), 2u);
    EXPECT_NEAR(parsed->gps[0].time_s, 0.5, 1e-6);
    EXPECT_NEAR(parsed->gps[0].lat_deg, 43.733658, 1e-6);
    EXPECT_NEAR(parsed->gps[0].lon_deg, -81.707985, 1e-6);
    EXPECT_NEAR(parsed->gps[0].alt_m, 122.0, 1e-6);
    EXPECT_FALSE(parsed->gps[0].has_absolute_alt);
    EXPECT_TRUE(parsed->gps[0].has_relative_alt);
    EXPECT_NEAR(parsed->gps[1].time_s, 2.5, 1e-6);

    // Build shared ENU tracks across two clips with a common GPS origin.
    CaptureMotion m1(true);
    m1.setSrtSource(std::make_shared<const SrtMetadata>(*parsed), 0.0);
    ASSERT_TRUE(m1.hasGpsTrack());
    ASSERT_TRUE(m1.gpsOrigin().has_value());
    const auto fm = m1.frame(1.5);
    ASSERT_TRUE(fm.gps_track != nullptr);
    const auto p_mid = fm.gps_track->positionAt(1.5);
    ASSERT_TRUE(p_mid.has_value());
    // Delta lon = +0.000125 deg at lat 43.733658 -> ~10.05m East; midpoint ~5.02m East.
    EXPECT_NEAR(p_mid->x(), 5.02, 0.25);
    EXPECT_NEAR(p_mid->y(), 0.0, 0.05);
    EXPECT_NEAR(p_mid->z(), 0.0, 0.05);

    // DJI modern bracketed SRT with both rel_alt and abs_alt.
    const std::string dji_srt =
        "1\n"
        "00:00:00,000 --> 00:00:01,000\n"
        "[iso: 100] [latitude: 43.733658] [longitude: -81.707985] [rel_alt: 118.000 abs_alt: 318.000]\n\n"
        "2\n"
        "00:00:01,000 --> 00:00:02,000\n"
        "[iso: 100] [latitude: 43.733758] [longitude: -81.707985] [rel_alt: 120.000 abs_alt: 320.000]\n";
    const auto parsed_dji = readSrtMetadataFromText(dji_srt);
    ASSERT_TRUE(parsed_dji.has_value());
    EXPECT_EQ(parsed_dji->format, "dji");
    ASSERT_EQ(parsed_dji->gps.size(), 2u);
    EXPECT_TRUE(parsed_dji->gps[0].has_absolute_alt);
    EXPECT_TRUE(parsed_dji->gps[0].has_relative_alt);
    EXPECT_NEAR(parsed_dji->gps[0].alt_m, 318.0, 1e-6);
    EXPECT_NEAR(parsed_dji->gps[0].relative_alt_m, 118.0, 1e-6);

    // Companion .SRT sidecar discovery.
    const auto tmp_dir = std::filesystem::temp_directory_path() / "lfs_test_srt_companion";
    std::filesystem::create_directories(tmp_dir);
    const auto fake_mp4 = tmp_dir / "PTSC_9999.MP4";
    const auto fake_srt = tmp_dir / "PTSC_9999.SRT";
    {
        std::ofstream(fake_mp4) << "mp4";
        std::ofstream(fake_srt) << potensic_srt;
    }
    const auto found = findCompanionSrtPath(fake_mp4);
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(found->filename(), "PTSC_9999.SRT");
    const auto disk_meta = readSrtMetadata(fake_mp4);
    ASSERT_TRUE(disk_meta.has_value());
    EXPECT_EQ(disk_meta->gps.size(), 2u);
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}
