/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "calibration.hpp"
#include "capture_motion.hpp"
#include "cuda/depth_fusion.cuh"
#include "engine/camera_model.hpp"
#include "engine/geometry.hpp"
#include "engine/imu.hpp"
#include "engine/map.hpp"
#include "engine/optimizer.hpp"
#include "engine/place_db.hpp"
#include "engine/slam_engine.hpp"
#include "image_sequence.hpp"
#include "motion.hpp"
#include "recording_calibration.hpp"
#include "recording_metadata.hpp"
#include "rig_depth.hpp"
#include "rig_depth_schedule.hpp"
#include "rig_frontend.hpp"
#include "rig_self_calibration.hpp"
#include "rig_video.hpp"
#include "sift_matcher.hpp"

#include <core/image_io.hpp>
#include <core/native_fs.hpp>
#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace {
    using namespace lfs::slam;
    using namespace lfs::slam::engine;

    Calibration makePinhole(int w = 1280, int h = 720, double f = 900.0) {
        Calibration c;
        c.model = Calibration::Model::Pinhole;
        c.width = w;
        c.height = h;
        c.fx = c.fy = f;
        c.cx = 0.5 * w;
        c.cy = 0.5 * h;
        return c;
    }

    Calibration makeFisheye(int w = 1920, int h = 1080) {
        Calibration c;
        c.model = Calibration::Model::Fisheye;
        c.width = w;
        c.height = h;
        c.fx = c.fy = 850.0;
        c.cx = 0.5 * w;
        c.cy = 0.5 * h;
        c.k = {-0.03, 0.01, -0.002, 0.0004};
        return c;
    }
} // namespace

TEST(NativeSlamGeometry, Essential5PointRecoversExactPose) {
    const Eigen::Matrix3d R_gt = expSO3(Eigen::Vector3d(0.08, -0.15, 0.04));
    const Eigen::Vector3d t_gt = Eigen::Vector3d(0.5, -0.1, 0.2).normalized();

    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> u_xy(-2.0, 2.0);
    std::uniform_real_distribution<double> u_z(3.0, 8.0);

    std::array<Eigen::Vector3d, 5> b1, b2;
    for (int i = 0; i < 5; ++i) {
        const Eigen::Vector3d X(u_xy(rng), u_xy(rng), u_z(rng));
        b1[i] = X.normalized();
        b2[i] = (R_gt * X + t_gt).normalized();
    }

    const auto candidates = solveEssential5Point(b1, b2);
    ASSERT_FALSE(candidates.empty());

    double min_rot_err = 1e9;
    double min_dir_err = 1e9;
    for (const auto& E : candidates) {
        for (const auto& pose : decomposeEssential(E)) {
            const double re = logSO3(pose.R * R_gt.transpose()).norm();
            const double de = std::acos(std::clamp(pose.t.normalized().dot(t_gt), -1.0, 1.0));
            if (re < min_rot_err) {
                min_rot_err = re;
                min_dir_err = de;
            }
        }
    }
    EXPECT_LT(min_rot_err, 1e-6);
    EXPECT_LT(min_dir_err, 1e-6);
}

TEST(NativeSlamGeometry, Homography4PointDecomposesPlanarScene) {
    const Eigen::Matrix3d R_gt = expSO3(Eigen::Vector3d(0.05, -0.12, 0.03));
    const Eigen::Vector3d t_gt = Eigen::Vector3d(0.4, 0.1, 0.05);
    const Eigen::Vector3d n_gt = Eigen::Vector3d(0.1, -0.05, 1.0).normalized();
    const double d_plane = 4.0;

    std::array<Eigen::Vector2d, 4> p1 = {
        Eigen::Vector2d(-0.4, -0.3),
        Eigen::Vector2d(0.5, -0.2),
        Eigen::Vector2d(0.4, 0.4),
        Eigen::Vector2d(-0.3, 0.35),
    };
    std::array<Eigen::Vector2d, 4> p2;
    for (int i = 0; i < 4; ++i) {
        const Eigen::Vector3d ray(p1[i].x(), p1[i].y(), 1.0);
        const double depth = d_plane / n_gt.dot(ray);
        const Eigen::Vector3d X = depth * ray;
        const Eigen::Vector3d X2 = R_gt * X + t_gt;
        p2[i] = X2.head<2>() / X2.z();
    }

    const auto H = solveHomography4Point(p1, p2);
    ASSERT_TRUE(H.has_value());
    const auto poses = decomposeHomography(*H);
    ASSERT_FALSE(poses.empty());

    double best_rot = 1e9;
    for (const auto& pose : poses) {
        best_rot = std::min(best_rot, logSO3(pose.R * R_gt.transpose()).norm());
    }
    EXPECT_LT(best_rot, 1e-5);
}

TEST(NativeSlamGeometry, LambdaTwistP3PRecoversExactPose) {
    const SE3 T_gt{expSO3(Eigen::Vector3d(-0.2, 0.35, -0.1)), Eigen::Vector3d(-0.8, 0.3, 1.2)};
    const std::array<Eigen::Vector3d, 3> world = {
        Eigen::Vector3d(-1.5, -0.8, 4.2),
        Eigen::Vector3d(1.8, -0.4, 5.1),
        Eigen::Vector3d(0.2, 1.6, 3.8),
    };
    std::array<Eigen::Vector3d, 3> bearings;
    for (int i = 0; i < 3; ++i)
        bearings[i] = (T_gt * world[i]).normalized();

    const auto poses = solveP3P(bearings, world);
    ASSERT_FALSE(poses.empty());

    double best_rot = 1e9, best_t = 1e9;
    for (const auto& p : poses) {
        const double re = logSO3(p.R * T_gt.R.transpose()).norm();
        const double te = (p.t - T_gt.t).norm();
        if (re + te < best_rot + best_t) {
            best_rot = re;
            best_t = te;
        }
    }
    EXPECT_LT(best_rot, 1e-8);
    EXPECT_LT(best_t, 1e-8);
}

TEST(NativeSlamGeometry, FisheyeAnalyticJacobianMatchesFiniteDifference) {
    const auto cam = CameraModel::fromMono(makeFisheye());
    const Eigen::Vector3d p(0.8, -0.5, 1.4);
    Eigen::Vector2d uv;
    Eigen::Matrix<double, 2, 3> J_analytic;
    ASSERT_TRUE(cam.projectRigWithJacobian(0, p, uv, J_analytic, true));

    const double eps = 1e-6;
    Eigen::Matrix<double, 2, 3> J_num;
    for (int axis = 0; axis < 3; ++axis) {
        Eigen::Vector3d pp = p, pm = p;
        pp[axis] += eps;
        pm[axis] -= eps;
        Eigen::Vector2d uvp, uvm;
        ASSERT_TRUE(cam.projectRig(0, pp, uvp, false));
        ASSERT_TRUE(cam.projectRig(0, pm, uvm, false));
        J_num.col(axis) = (uvp - uvm) / (2.0 * eps);
    }
    EXPECT_LT((J_analytic - J_num).norm(), 1e-5);
}

TEST(NativeSlamOptimizer, SchurBundleAdjustmentConvergesToGroundTruth) {
    const auto cam = CameraModel::fromMono(makeFisheye());
    std::mt19937 rng(777);
    std::normal_distribution<double> noise_pos(0.0, 0.08);
    std::normal_distribution<double> noise_rot(0.0, 0.02);

    // 6 cameras along an arc observing 80 3D points.
    std::vector<SE3> gt_poses;
    for (int i = 0; i < 6; ++i) {
        const double angle = 0.08 * i;
        SE3 T;
        T.R = expSO3(Eigen::Vector3d(0.02 * i, angle, -0.01 * i));
        T.t = -T.R * Eigen::Vector3d(0.6 * i, 0.05 * i, 0.1 * i);
        gt_poses.push_back(T);
    }

    std::uniform_real_distribution<double> ux(-2.0, 5.0), uy(-2.0, 2.0), uz(3.5, 9.0);
    std::vector<Eigen::Vector3d> gt_pts;
    for (int i = 0; i < 80; ++i)
        gt_pts.emplace_back(ux(rng), uy(rng), uz(rng));

    std::vector<BaPose> poses;
    for (int i = 0; i < 6; ++i) {
        SE3 perturbed = gt_poses[i];
        if (i >= 2) {
            perturbed.R = expSO3(Eigen::Vector3d(noise_rot(rng), noise_rot(rng), noise_rot(rng))) * perturbed.R;
            perturbed.t += Eigen::Vector3d(noise_pos(rng), noise_pos(rng), noise_pos(rng));
        }
        poses.push_back({uint32_t(i + 1), perturbed, i < 2}); // fix 2 poses to fix gauge + scale
    }
    std::vector<BaPoint> points;
    for (size_t i = 0; i < gt_pts.size(); ++i) {
        points.push_back({uint32_t(i + 1), gt_pts[i] + Eigen::Vector3d(noise_pos(rng), noise_pos(rng), noise_pos(rng)), false});
    }
    std::vector<BaEdge> edges;
    for (int c = 0; c < 6; ++c) {
        for (size_t p = 0; p < gt_pts.size(); ++p) {
            Eigen::Vector2d uv;
            if (cam.projectRig(0, gt_poses[c] * gt_pts[p], uv, true))
                edges.push_back({c, int(p), uint32_t(p), 0, uv, 1.0, false});
        }
    }

    BaOptions opts;
    opts.max_iterations = 20;
    opts.second_pass_iterations = 5;
    const auto stats = optimizeBundleAdjustment(cam, poses, points, edges, {}, opts);
    EXPECT_TRUE(stats.applied);
    EXPECT_LT(stats.final_cost, 1e-4);
    for (int c = 2; c < 6; ++c) {
        EXPECT_LT(logSO3(poses[c].pose_cw.R * gt_poses[c].R.transpose()).norm(), 1e-4);
        EXPECT_LT((poses[c].pose_cw.center() - gt_poses[c].center()).norm(), 1e-3);
    }
}

TEST(NativeSlamOptimizer, PoseGraphSim3ClosesLoopDrift) {
    // 10-node circular trajectory with artificial scale & translation drift on node 9 -> 0.
    constexpr int N = 10;
    std::vector<Sim3> gt(N);
    for (int i = 0; i < N; ++i) {
        const double th = (2.0 * M_PI * i) / N;
        const Eigen::Matrix3d R = expSO3(Eigen::Vector3d(0.0, th, 0.0));
        const Eigen::Vector3d C(5.0 * std::cos(th), 0.0, 5.0 * std::sin(th));
        gt[i] = {1.0, R, -R * C};
    }

    std::vector<PoseGraphNode> nodes;
    for (int i = 0; i < N; ++i) {
        // Inject cumulative scale + translation drift
        const double drift_s = 1.0 + 0.03 * i;
        Sim3 drifted = gt[i];
        drifted.s = drift_s;
        drifted.t += Eigen::Vector3d(0.05 * i, -0.02 * i, 0.04 * i);
        nodes.push_back({uint32_t(i + 1), drifted, i == 0});
    }
    std::vector<PoseGraphEdge> edges;
    for (int i = 1; i < N; ++i) {
        edges.push_back({i, i - 1, gt[i] * gt[i - 1].inverse(), 1.0});
    }
    // Loop closure edge connecting node N-1 back to node 0!
    edges.push_back({N - 1, 0, gt[N - 1] * gt[0].inverse(), 4.0});

    ASSERT_TRUE(optimizePoseGraphSim3(nodes, edges, false, 25));
    for (int i = 0; i < N; ++i) {
        const double err = logSim3(nodes[i].S_cw * gt[i].inverse()).norm();
        EXPECT_LT(err, 1e-3) << "node " << i;
    }
}

TEST(NativeSlamPlaceDb, TopKRetrievesMatchingKeyframeWithoutVocabulary) {
    PlaceDatabase db;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.02f);

    auto make_desc = [&](size_t rows) {
        DescriptorMatrix m(rows, 128);
        for (size_t r = 0; r < rows; ++r) {
            float n = 0.0f;
            for (size_t d = 0; d < 128; ++d) {
                float v = dist(rng);
                m.floatRow(r)[d] = v;
                n += v * v;
            }
            float inv = 1.0f / std::sqrt(n);
            for (size_t d = 0; d < 128; ++d)
                m.floatRow(r)[d] *= inv;
        }
        m.quantize();
        return m;
    };

    DescriptorMatrix target = make_desc(400);
    for (uint32_t kf = 1; kf <= 50; ++kf) {
        auto m = (kf == 27) ? target : make_desc(400);
        db.add(kf, db.computeSignature(m));
    }

    // Create noisy query overlapping 60% of KF #27's descriptors.
    DescriptorMatrix query(400, 128);
    for (size_t r = 0; r < 400; ++r) {
        float n = 0.0f;
        for (size_t d = 0; d < 128; ++d) {
            float v = (r < 240) ? std::max(0.0f, target.floatRow(r)[d] + noise(rng)) : dist(rng);
            query.floatRow(r)[d] = v;
            n += v * v;
        }
        float inv = 1.0f / std::sqrt(n);
        for (size_t d = 0; d < 128; ++d)
            query.floatRow(r)[d] *= inv;
    }
    query.quantize();

    const auto hits = db.query(db.computeSignature(query), 5, 0.1f);
    ASSERT_FALSE(hits.empty());
    EXPECT_EQ(hits.front().keyframe_id, 27u);
}

TEST(NativeSlamImu, MidpointGyroIntegrationMatchesConstantRateRotation) {
    const Eigen::Vector3d omega(0.1, -0.25, 0.15);
    std::vector<ImuSample> samples;
    for (int i = 0; i <= 200; ++i) {
        samples.push_back({i * 0.005, omega, Eigen::Vector3d(0, 0, 9.80665)});
    }
    auto meas = std::make_shared<ImuMeasurements>(
        std::move(samples), Eigen::Matrix3d::Identity(), 0.002, 0.02, 0.02, "unit-test");

    FrameMotion m0{0.0, meas, true, std::nullopt, false};
    FrameMotion m1{0.5, meas, true, std::nullopt, false};
    const auto interval = integrateRelativeRotation(m0, m1);
    ASSERT_TRUE(interval.has_value());

    // R_{curr <- prev} = exp(-omega * dt) because body rotates by exp(+omega * dt) in world.
    const Eigen::Matrix3d R_expected = expSO3(-omega * 0.5);
    EXPECT_LT(logSO3(interval->current_from_previous * R_expected.transpose()).norm(), 1e-6);
}

TEST(NativeSlamGeometry, SO3OrthonormalityStaysExactUnder1000VelocityCompositions) {
    SE3 prev;
    SE3 curr{expSO3(Eigen::Vector3d(0.01, -0.02, 0.015)), Eigen::Vector3d(0.03, -0.01, 0.02)};
    // Deliberately inject a tiny 1e-12 non-orthonormal perturbation to test stability against (1+sqrt(2))^k blowup.
    curr.R *= (1.0 + 1e-12);
    SE3 vel = curr * prev.inverse();
    for (int i = 0; i < 1000; ++i) {
        const SE3 pred = vel * curr;
        Eigen::Matrix<double, 6, 1> delta;
        delta << 0.002, -0.001, 0.003, 0.001, -0.002, 0.001;
        const SE3 next = expSE3(delta) * pred;
        vel = next * curr.inverse();
        curr = next;
    }
    EXPECT_LT((curr.R.transpose() * curr.R - Eigen::Matrix3d::Identity()).norm(), 1e-13);
    EXPECT_NEAR(curr.R.determinant(), 1.0, 1e-13);
}

TEST(NativeSlamOptimizer, SparseSchurBundleAdjustmentConvergesWith50Cameras) {
    const auto cam = CameraModel::fromMono(makePinhole());
    std::mt19937 rng(777);
    std::uniform_real_distribution<double> uxy(-5.0, 5.0);
    std::uniform_real_distribution<double> uz(4.0, 14.0);
    std::normal_distribution<double> rot_n(0.0, 0.015);
    std::normal_distribution<double> tr_n(0.0, 0.03);
    std::normal_distribution<double> pt_n(0.0, 0.06);

    constexpr int kNumCams = 50; // > 40 -> exercises sparse SimplicialLDLT Schur path!
    std::vector<SE3> gt_poses(kNumCams);
    std::vector<BaPose> ba_poses(kNumCams);
    for (int i = 0; i < kNumCams; ++i) {
        const double ang = 0.03 * i;
        gt_poses[i].R = expSO3(Eigen::Vector3d(0.02 * std::sin(ang), ang, 0.01 * std::cos(ang)));
        const Eigen::Vector3d C(0.15 * i, 0.2 * std::sin(0.2 * i), 0.1 * std::cos(0.15 * i));
        gt_poses[i].t = -(gt_poses[i].R * C);
        ba_poses[i].kf_id = uint32_t(i + 1);
        ba_poses[i].fixed = (i < 2);
        if (i < 2) {
            ba_poses[i].pose_cw = gt_poses[i];
        } else {
            ba_poses[i].pose_cw.R = expSO3(Eigen::Vector3d(rot_n(rng), rot_n(rng), rot_n(rng))) * gt_poses[i].R;
            ba_poses[i].pose_cw.t = gt_poses[i].t + Eigen::Vector3d(tr_n(rng), tr_n(rng), tr_n(rng));
        }
    }

    std::vector<Eigen::Vector3d> gt_pts;
    std::vector<BaPoint> ba_pts;
    std::vector<BaEdge> ba_edges;
    for (int p = 0; p < 300; ++p) {
        const Eigen::Vector3d X(uxy(rng) + 3.5, uxy(rng), uz(rng));
        std::vector<std::pair<int, Eigen::Vector2d>> obs;
        for (int i = 0; i < kNumCams; ++i) {
            Eigen::Vector2d uv;
            if (cam.projectRig(0, gt_poses[i] * X, uv, true, 5.0))
                obs.emplace_back(i, uv);
        }
        if (obs.size() < 4)
            continue;
        const int pi = int(ba_pts.size());
        gt_pts.push_back(X);
        ba_pts.push_back({uint32_t(pi + 1), X + Eigen::Vector3d(pt_n(rng), pt_n(rng), pt_n(rng)), false});
        for (const auto& [ci, uv] : obs) {
            ba_edges.push_back({ci, pi, uint32_t(pi), 0, uv, 1.0, false});
        }
    }
    ASSERT_GT(ba_pts.size(), 100u);

    BaOptions opts;
    opts.max_iterations = 20;
    opts.second_pass_iterations = 8;
    opts.reject_outliers = false;
    const auto stats = optimizeBundleAdjustment(cam, ba_poses, ba_pts, ba_edges, {}, opts);
    ASSERT_TRUE(stats.applied);
    EXPECT_LT(stats.final_cost, 1e-4);
    for (int i = 2; i < kNumCams; ++i) {
        EXPECT_LT((ba_poses[i].pose_cw.center() - gt_poses[i].center()).norm(), 1e-3);
        EXPECT_LT(logSO3(ba_poses[i].pose_cw.R * gt_poses[i].R.transpose()).norm(), 1e-3);
    }
}

TEST(NativeSlamOptimizer, MultiSensorUnitBaselineRigBARecoversTrueScale) {
    // Build a synthetic back-to-back unit-baseline dual-fisheye rig (|t_rig| = 1.0) observing
    // a room at ~40 baseline-units depth; initialize poses/points off by 1.3x scale with ONLY
    // keyframe 0 fixed and verify multi-sensor Schur BA recovers exact unit-baseline scale.
    lfs::slam::rig::RigFrontendOptions rig_opts;
    rig_opts.processing_width_per_camera = 960;
    rig_opts.processing_height_per_camera = 960;
    for (unsigned s = 0; s < 2; ++s) {
        auto& c = rig_opts.cameras[s];
        c.calibration.width = 960;
        c.calibration.height = 960;
        c.calibration.camera_matrix = Eigen::Matrix3d::Identity();
        c.calibration.camera_matrix(0, 0) = 680.0;
        c.calibration.camera_matrix(1, 1) = 680.0;
        c.calibration.camera_matrix(0, 2) = 480.0;
        c.calibration.camera_matrix(1, 2) = 480.0;
        c.calibration.insta360_distortion = {0.0, 0.0, 0.0, 0.0, 0.0, 1.5};
        c.image = lfs::slam::rig::ImageAffine{1.0, 1.0, 0.0, 0.0, 960, 960};
        c.inverse_branch = lfs::slam::rig::InverseBranch::PlusRoot;
    }
    rig_opts.cameras[0].R_sr = Eigen::Matrix3d::Identity();
    rig_opts.cameras[0].t_sr = Eigen::Vector3d::Zero();
    // Sensor 1 faces opposite direction (-Z) offset by 1.0 unit along rig Z.
    rig_opts.cameras[1].R_sr = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
    rig_opts.cameras[1].t_sr = Eigen::Vector3d(0.0, 0.0, -1.0);

    const auto cam = CameraModel::fromRig(rig_opts);
    constexpr int kNumCams = 6;
    std::vector<SE3> gt_poses(kNumCams);
    std::vector<BaPose> ba_poses(kNumCams);
    const double wrong_scale = 1.30;
    for (int i = 0; i < kNumCams; ++i) {
        const double yaw = 0.18 * i;
        gt_poses[i].R = expSO3(Eigen::Vector3d(0.03 * i, yaw, -0.02 * i));
        const Eigen::Vector3d C(4.0 * i, 1.5 * std::sin(0.5 * i), 3.0 * i);
        gt_poses[i].t = -(gt_poses[i].R * C);
        ba_poses[i].kf_id = uint32_t(i + 1);
        ba_poses[i].fixed = (i == 0); // ONLY KF 0 fixed -> scale comes from |t_rig| = 1.0!
        ba_poses[i].pose_cw.R = gt_poses[i].R;
        ba_poses[i].pose_cw.t = (i == 0) ? gt_poses[i].t : (gt_poses[i].t * wrong_scale);
    }

    std::mt19937 rng(909);
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * M_PI);
    std::uniform_real_distribution<double> u_y(-18.0, 18.0);
    std::uniform_real_distribution<double> u_r(25.0, 55.0);
    std::vector<BaPoint> ba_pts;
    std::vector<BaEdge> ba_edges;
    for (int p = 0; p < 250; ++p) {
        const double a = u_ang(rng);
        const double r = u_r(rng);
        const Eigen::Vector3d X(10.0 + r * std::cos(a), u_y(rng), 8.0 + r * std::sin(a));
        std::vector<std::tuple<int, unsigned, Eigen::Vector2d>> obs;
        for (int i = 0; i < kNumCams; ++i) {
            const Eigen::Vector3d p_rig = gt_poses[i] * X;
            for (unsigned s = 0; s < 2; ++s) {
                Eigen::Vector2d uv;
                if (cam.projectRig(s, p_rig, uv, true, 5.0))
                    obs.emplace_back(i, s, uv);
            }
        }
        if (obs.size() < 4)
            continue;
        const int pi = int(ba_pts.size());
        ba_pts.push_back({uint32_t(pi + 1), X * wrong_scale, false});
        for (const auto& [ci, s, uv] : obs) {
            ba_edges.push_back({ci, pi, uint32_t(pi), s, uv, 1.0, false});
        }
    }
    ASSERT_GT(ba_pts.size(), 80u);

    BaOptions opts;
    opts.max_iterations = 25;
    opts.second_pass_iterations = 8;
    opts.reject_outliers = false;
    const auto stats = optimizeBundleAdjustment(cam, ba_poses, ba_pts, ba_edges, {}, opts);
    ASSERT_TRUE(stats.applied);
    EXPECT_LT(stats.final_cost, 1e-4);
    for (int i = 1; i < kNumCams; ++i) {
        EXPECT_LT((ba_poses[i].pose_cw.center() - gt_poses[i].center()).norm(), 0.05);
        EXPECT_LT(logSO3(ba_poses[i].pose_cw.R * gt_poses[i].R.transpose()).norm(), 1e-3);
    }
}

TEST(ImageSequenceAndMasks, DualSequenceDiscoveryAndStaticMaskReuse) {
    struct TempDirGuard {
        std::filesystem::path dir;
        ~TempDirGuard() {
            std::error_code ec;
            if (!dir.empty())
                lfs::core::native_fs::remove_all(dir, ec);
        }
    };
    const auto base = lfs::core::native_fs::temp_directory_path() / "lfs_test_dual_img_seq_masks";
    TempDirGuard guard{base};
    {
        std::error_code ec;
        lfs::core::native_fs::remove_all(base, ec);
    }
    lfs::core::native_fs::create_directories(base / "images" / "cam0");
    lfs::core::native_fs::create_directories(base / "images" / "cam1");
    lfs::core::native_fs::create_directories(base / "masks" / "cam0");
    lfs::core::native_fs::create_directories(base / "masks" / "cam1");

    constexpr int W = 256, H = 256;
    auto img = lfs::core::Tensor::empty_unpinned({H, W, 3}, lfs::core::DataType::UInt8);
    std::vector<uint8_t> mask(size_t(W) * size_t(H), 0);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double dx = x - 128.0, dy = y - 128.0;
            const bool inside = (dx * dx + dy * dy) <= 95.0 * 95.0;
            mask[size_t(y) * size_t(W) + size_t(x)] = inside ? 255 : 0;
            uint8_t* p = img.ptr<uint8_t>() + (size_t(y) * size_t(W) + size_t(x)) * 3;
            const uint8_t val = inside ? uint8_t(((x / 8 + y / 8) % 2) ? 210 : 50) : 0;
            p[0] = val;
            p[1] = val;
            p[2] = val;
        }
    }

    for (int f = 1; f <= 3; ++f) {
        const std::string name = "frame_000" + std::to_string(f) + ".jpg";
        for (const char* cam : {"cam0", "cam1"}) {
            lfs::core::save_image_u8(base / "images" / cam / name, img, 92);
            ASSERT_TRUE(lfs::core::save_png(base / "masks" / cam / (name + ".png"),
                                            mask.data(), W, H, 1, 8, 3));
        }
    }

    EXPECT_TRUE(isImageSequenceDirectory(base));
    const auto seq = discoverImageSequence(base);
    ASSERT_EQ(seq.tracks.size(), 2u);
    ASSERT_EQ(seq.tracks[0].image_paths.size(), 3u);
    ASSERT_EQ(seq.tracks[1].image_paths.size(), 3u);
    EXPECT_TRUE(seq.tracks[0].has_masks);
    EXPECT_TRUE(seq.tracks[1].has_masks);

    const auto meta = readRecordingMetadata(base, CameraVendor::Auto);
    EXPECT_EQ(meta.report.at("input_kind").get<std::string>(), "dual_image_sequence");
    EXPECT_TRUE(meta.report.value("self_calibration_supported", false));
    EXPECT_TRUE(meta.report.value("tracking_calibration_ready", false));
    ASSERT_EQ(meta.report.at("video_tracks").size(), 2u);

    RigVideoOptions ropts;
    ropts.processing_width_per_camera = W;
    ropts.decoding.causal_replay = false;
    ropts.decoding.sequence_fps = 30.0;
    for (int c = 0; c < 2; ++c) {
        ropts.cameras[c].path = base;
        ropts.cameras[c].video_stream_index = c;
        ropts.cameras[c].metadata_format = RigMetadataFormat::None;
    }
    RigVideo rv(ropts);
    RigVideoFrame f0, f1, f2, f_eof;
    ASSERT_TRUE(rv.next(f0, 0.0));
    ASSERT_TRUE(rv.next(f1, 1.0 / 30.0 - 0.001));
    ASSERT_TRUE(rv.next(f2, 2.0 / 30.0 - 0.001));
    EXPECT_FALSE(rv.next(f_eof, 3.0 / 30.0 - 0.001));

    ASSERT_TRUE(f0.cameras[0].mask.is_valid());
    ASSERT_TRUE(f1.cameras[0].mask.is_valid());
    EXPECT_EQ(f0.cameras[0].mask.shape()[0], size_t(H));
    EXPECT_EQ(f0.cameras[0].mask.shape()[1], size_t(W));
    // Identical static mask PNGs must share the exact same underlying CPU tensor buffer.
    EXPECT_EQ(f0.cameras[0].mask.data_ptr(), f1.cameras[0].mask.data_ptr());
    EXPECT_EQ(f1.cameras[0].mask.data_ptr(), f2.cameras[0].mask.data_ptr());
    EXPECT_EQ(f0.cameras[1].mask.data_ptr(), f1.cameras[1].mask.data_ptr());
}

TEST(ImageSequenceAndMasks, RigFrontendMaskRejectsMaskedKeypointsAndRectifyIntersectsMask) {
    constexpr int W = 512, H = 512;
    constexpr double R_MASK = 160.0;
    auto rgb = lfs::core::Tensor::empty_unpinned({H, W, 3}, lfs::core::DataType::UInt8);
    auto mask = lfs::core::Tensor::empty_unpinned({H, W}, lfs::core::DataType::UInt8);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double dx = x - 256.0, dy = y - 256.0;
            const bool inside = (dx * dx + dy * dy) <= R_MASK * R_MASK;
            mask.ptr<uint8_t>()[size_t(y) * size_t(W) + size_t(x)] = inside ? 255 : 0;
            // High-contrast multi-scale corners BOTH inside and outside the mask circle!
            const int cell = ((x / 12) + (y / 12)) & 1;
            const int fine = ((x / 5) ^ (y / 7)) & 1;
            const uint8_t val = uint8_t(cell ? (fine ? 235 : 190) : (fine ? 55 : 15));
            uint8_t* p = rgb.ptr<uint8_t>() + (size_t(y) * size_t(W) + size_t(x)) * 3;
            p[0] = val;
            p[1] = val;
            p[2] = val;
        }
    }

    rig::RigFrontendOptions opts;
    opts.processing_width_per_camera = W;
    opts.processing_height_per_camera = H;
    opts.single_lens = 0;
    for (unsigned s = 0; s < 2; ++s) {
        auto& cam = opts.cameras[s];
        cam.video_stream_index = int(s);
        cam.calibration.model = rig::LensModel::ThetaPolynomial4;
        cam.calibration.width = W;
        cam.calibration.height = H;
        cam.calibration.camera_matrix << 160.0, 0.0, 256.0, 0.0, 160.0, 256.0, 0.0, 0.0, 1.0;
        cam.calibration.theta_polynomial = {0.0, 0.0, 0.0, 0.0};
        cam.calibration.theta_max = 1.75;
        cam.calibration.provenance = "unit-test";
        cam.image = {1.0, 1.0, 0.0, 0.0, W, H};
        cam.inverse_branch = rig::InverseBranch::RejectAmbiguous;
        cam.provenance = "unit-test";
    }
    opts.cameras[1].R_sr = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();

    rig::RigFrontend frontend(opts);
    RigVideoFrame vf;
    vf.pair_index = 0;
    vf.timestamp = 0.0;
    for (unsigned s = 0; s < 2; ++s) {
        vf.cameras[s].rgb = rgb;
        vf.cameras[s].preview_rgb = rgb;
        vf.cameras[s].mask = mask;
        vf.cameras[s].timestamp = 0.0;
    }

    const auto extracted = frontend.extract(vf);
    ASSERT_GT(extracted.lenses[0].keypoints.size(), 50u);
    size_t valid_count = 0, rejected_count = 0;
    for (const auto& obs : extracted.lenses[0].observations) {
        const double r = std::hypot(obs.pixel.x() - 256.0, obs.pixel.y() - 256.0);
        if (obs.calibration_valid) {
            ++valid_count;
            // Eroded by 7 px -> valid observations must stay strictly inside R_MASK - 5.5 px.
            EXPECT_LT(r, R_MASK - 5.0);
        } else {
            ++rejected_count;
        }
    }
    EXPECT_GT(valid_count, 20u);
    EXPECT_GT(rejected_count, 20u);

    // Verify RigDepthProjector::rectify intersects source_mask cleanly at custom face_extent (384).
    RigDepthProjector projector(opts, 384);
    EXPECT_EQ(projector.faceExtent(), 384);
    const rig::FramePose pose{0, 0.0, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero()};
    auto view_unmasked = projector.observe(pose, 0, 1, {}); // side face (X+) straddles mask rim
    auto view_masked = view_unmasked;
    projector.rectify(view_unmasked, rgb);
    projector.rectify(view_masked, rgb, mask);
    ASSERT_EQ(view_masked.image_width, 384);
    ASSERT_EQ(view_masked.depth_valid_mask.shape()[0], 384u);
    ASSERT_EQ(view_masked.depth_valid_mask.shape()[1], 384u);
    size_t unmasked_valid = 0, masked_valid = 0;
    const auto* uptr = view_unmasked.depth_valid_mask.ptr<uint8_t>();
    const auto* mptr = view_masked.depth_valid_mask.ptr<uint8_t>();
    for (size_t i = 0; i < 384u * 384u; ++i) {
        unmasked_valid += (uptr[i] != 0);
        masked_valid += (mptr[i] != 0);
        if (mptr[i])
            EXPECT_NE(uptr[i], 0); // masked valid set is a strict subset of unmasked valid set
    }
    EXPECT_GT(unmasked_valid, masked_valid + 10000u);
}

TEST(RigSelfCalibration, SyntheticDualFisheyeBARecoversIntrinsicsAndExtrinsics) {
    // Ground-truth back-to-back circular fisheye rig (ThetaPolynomial4, 1920x1920).
    std::array<rig::RigFrontendCamera, 2> gt_cams;
    for (unsigned s = 0; s < 2; ++s) {
        auto& c = gt_cams[s];
        c.video_stream_index = int(s);
        c.calibration.model = rig::LensModel::ThetaPolynomial4;
        c.calibration.width = 1920;
        c.calibration.height = 1920;
        const double fx = (s == 0) ? 545.0 : 541.0;
        const double fy = (s == 0) ? 543.5 : 540.0;
        const double cx = (s == 0) ? 966.0 : 954.0;
        const double cy = (s == 0) ? 956.0 : 964.0;
        c.calibration.camera_matrix << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0;
        c.calibration.theta_polynomial = {(s == 0) ? -0.038 : -0.032, (s == 0) ? 0.009 : 0.007, 0.0, 0.0};
        c.calibration.theta_max = 1.78;
        c.calibration.provenance = "gt";
        c.image = {1.0, 1.0, 0.0, 0.0, 1920, 1920};
        c.inverse_branch = rig::InverseBranch::RejectAmbiguous;
        c.provenance = "gt";
    }
    gt_cams[0].R_sr = Eigen::Matrix3d::Identity();
    gt_cams[0].t_sr = Eigen::Vector3d::Zero();
    const Eigen::Matrix3d Ry_pi = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
    gt_cams[1].R_sr = orthonormalizeSO3(Ry_pi * expSO3(Eigen::Vector3d(0.035, -0.025, 0.04)));
    gt_cams[1].t_sr = Eigen::Vector3d(0.006, -0.005, -0.048);

    // 24 rig poses walking forward + turning through a 3D environment -> strong rim + temporal crossover.
    constexpr int kPoses = 24;
    std::vector<SE3> gt_poses(kPoses);
    for (int i = 0; i < kPoses; ++i) {
        const double s = double(i) / double(kPoses - 1);
        const Eigen::Vector3d C(0.6 * std::sin(2.5 * s), 0.25 * std::sin(4.0 * s), 7.5 * s);
        const Eigen::Matrix3d R = expSO3(Eigen::Vector3d(0.08 * std::sin(3.0 * s),
                                                         0.35 * std::sin(2.0 * s),
                                                         0.12 * std::cos(3.5 * s)));
        gt_poses[i] = {R, -(R * C)};
    }

    std::mt19937 rng(2026);
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * M_PI);
    std::uniform_real_distribution<double> u_r(1.6, 5.5);
    std::uniform_real_distribution<double> u_z(-1.5, 9.0);
    std::normal_distribution<double> px_noise(0.0, 0.15);

    std::vector<Eigen::Vector3d> gt_points;
    SelfCalibProblem problem;
    problem.poses_rw = gt_poses;

    for (int p = 0; p < 340; ++p) {
        const double ang = u_ang(rng);
        const double rad = u_r(rng);
        const Eigen::Vector3d X(rad * std::cos(ang), rad * std::sin(ang), u_z(rng));
        std::vector<SelfCalibObservation> obs;
        for (int i = 0; i < kPoses; ++i) {
            const Eigen::Vector3d p_rig = gt_poses[i] * X;
            for (unsigned s = 0; s < 2; ++s) {
                const Eigen::Vector3d p_s = gt_cams[s].R_sr * p_rig + gt_cams[s].t_sr;
                const auto uv = rig::project(gt_cams[s].calibration, p_s.normalized(), gt_cams[s].image, true);
                if (!uv)
                    continue;
                if (std::hypot(uv->x() - 960.0, uv->y() - 960.0) > 900.0)
                    continue;
                obs.push_back({i, -1, s, *uv + Eigen::Vector2d(px_noise(rng), px_noise(rng)), 1.0});
            }
        }
        if (obs.size() < 4)
            continue;
        const int pt_idx = int(gt_points.size());
        gt_points.push_back(X);
        for (auto& o : obs) {
            o.point_index = pt_idx;
            problem.observations.push_back(o);
        }
    }
    ASSERT_GT(gt_points.size(), 150u);

    // Perturb intrinsics (~6% focal, ~10px center, zero distortion), extrinsics (~4 deg, zero t_10),
    // poses (~2 deg, ~5cm), and 3D points (~6cm).
    problem.cameras = gt_cams;
    for (unsigned s = 0; s < 2; ++s) {
        problem.cameras[s].calibration.camera_matrix(0, 0) *= (s == 0 ? 0.94 : 1.06);
        problem.cameras[s].calibration.camera_matrix(1, 1) *= (s == 0 ? 0.95 : 1.05);
        problem.cameras[s].calibration.camera_matrix(0, 2) += (s == 0 ? -11.0 : 9.0);
        problem.cameras[s].calibration.camera_matrix(1, 2) += (s == 0 ? 10.0 : -12.0);
        problem.cameras[s].calibration.theta_polynomial = {0.0, 0.0, 0.0, 0.0};
    }
    problem.cameras[1].R_sr = orthonormalizeSO3(expSO3(Eigen::Vector3d(-0.04, 0.05, -0.03)) * gt_cams[1].R_sr);
    problem.cameras[1].t_sr.setZero();

    std::normal_distribution<double> pose_r(0.0, 0.025);
    std::normal_distribution<double> pose_t(0.0, 0.04);
    std::normal_distribution<double> pt_n(0.0, 0.05);
    for (int i = 1; i < kPoses; ++i) {
        problem.poses_rw[i].R = orthonormalizeSO3(expSO3(Eigen::Vector3d(pose_r(rng), pose_r(rng), pose_r(rng))) * gt_poses[i].R);
        problem.poses_rw[i].t = gt_poses[i].t + Eigen::Vector3d(pose_t(rng), pose_t(rng), pose_t(rng));
    }
    problem.points_w.resize(gt_points.size());
    for (size_t j = 0; j < gt_points.size(); ++j)
        problem.points_w[j] = gt_points[j] + Eigen::Vector3d(pt_n(rng), pt_n(rng), pt_n(rng));

    SelfCalibBaOptions ba_opts;
    ba_opts.optimize_intrinsics = true;
    ba_opts.optimize_k3_k4 = false;
    ba_opts.optimize_extrinsics = true;
    ba_opts.optimize_poses = true;
    ba_opts.optimize_points = true;
    ba_opts.max_iterations = 50;
    ba_opts.huber_delta_px = 3.0;

    const auto res = optimizeRigSelfCalibrationBA(problem, ba_opts);
    EXPECT_LT(res.median_reproj_px[0], 0.5);
    EXPECT_LT(res.median_reproj_px[1], 0.5);

    const double rot_err_deg =
        logSO3(problem.cameras[1].R_sr * gt_cams[1].R_sr.transpose()).norm() * 180.0 / M_PI;
    EXPECT_LT(rot_err_deg, 0.1);
    for (unsigned s = 0; s < 2; ++s) {
        EXPECT_NEAR(problem.cameras[s].calibration.camera_matrix(0, 0),
                    gt_cams[s].calibration.camera_matrix(0, 0), 1.5);
        EXPECT_NEAR(problem.cameras[s].calibration.camera_matrix(1, 1),
                    gt_cams[s].calibration.camera_matrix(1, 1), 1.5);
        EXPECT_NEAR(problem.cameras[s].calibration.camera_matrix(0, 2),
                    gt_cams[s].calibration.camera_matrix(0, 2), 1.5);
        EXPECT_NEAR(problem.cameras[s].calibration.camera_matrix(1, 2),
                    gt_cams[s].calibration.camera_matrix(1, 2), 1.5);
    }
}

TEST(NativeSlamOptimizer, MonoIntrinsicsGlobalBARecoversFocalPrincipalAndDistortionOnHelix) {
    // Ground-truth monocular RadialTangential camera orbiting a 3D tower on 2 helical rings
    // (48 poses -> exercises the sparse SimplicialLDLT block-Schur intrinsics + GPS/gimbal prior path).
    Calibration gt_cal;
    gt_cal.model = Calibration::Model::RadialTangential;
    gt_cal.width = 1280;
    gt_cal.height = 720;
    gt_cal.fx = 910.0;
    gt_cal.fy = 910.0;
    gt_cal.cx = 642.0;
    gt_cal.cy = 368.0;
    gt_cal.k = {-0.06, 0.025, 0.0, 0.0};
    const CameraModel gt_cam = CameraModel::fromMono(gt_cal);

    constexpr int kPoses = 48;
    std::vector<SE3> gt_poses(kPoses);
    for (int i = 0; i < kPoses; ++i) {
        const double u = double(i) / double(kPoses);
        const double ang = 4.0 * M_PI * u;
        const double radius = 22.0 + 1.5 * std::sin(2.0 * ang);
        const double height = 5.0 + 25.0 * u;
        const Eigen::Vector3d C(radius * std::cos(ang), radius * std::sin(ang), height);
        const Eigen::Vector3d target(0.0, 0.0, 14.0);
        const Eigen::Vector3d z_axis = (target - C).normalized();
        const Eigen::Vector3d world_up(0.0, 0.0, 1.0);
        const Eigen::Vector3d x_axis = z_axis.cross(world_up).normalized();
        const Eigen::Vector3d y_axis = z_axis.cross(x_axis).normalized();
        Eigen::Matrix3d R_wc;
        R_wc.col(0) = x_axis;
        R_wc.col(1) = y_axis;
        R_wc.col(2) = z_axis;
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        gt_poses[i] = {R_cw, -(R_cw * C)};
    }

    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * M_PI);
    std::uniform_real_distribution<double> u_r(2.0, 8.5);
    std::uniform_real_distribution<double> u_z(0.0, 28.0);
    std::normal_distribution<double> px_noise(0.0, 0.15);

    std::vector<BaPoint> points;
    std::vector<BaEdge> edges;
    for (int p = 0; p < 380; ++p) {
        const double a = u_ang(rng);
        const double r = u_r(rng);
        const Eigen::Vector3d X(r * std::cos(a), r * std::sin(a), u_z(rng));
        std::vector<std::pair<int, Eigen::Vector2d>> obs;
        for (int i = 0; i < kPoses; ++i) {
            Eigen::Vector2d uv;
            if (gt_cam.projectRig(0, gt_poses[i] * X, uv, true, 16.0))
                obs.emplace_back(i, uv + Eigen::Vector2d(px_noise(rng), px_noise(rng)));
        }
        if (obs.size() < 4)
            continue;
        const int pidx = int(points.size());
        points.push_back({uint32_t(pidx + 1), X, false});
        for (const auto& [pi, uv] : obs)
            edges.push_back({pi, pidx, 0, 0, uv, 1.0, false});
    }
    ASSERT_GT(points.size(), 200u);

    // Perturb intrinsics (-5% focal, -8.5 px cy, zero distortion Pinhole), poses (smooth bow + noise), and 3D points.
    Calibration init_cal = gt_cal;
    init_cal.model = Calibration::Model::Pinhole;
    init_cal.fx = 865.0;
    init_cal.fy = 865.0;
    init_cal.cx = 640.0;
    init_cal.cy = 359.5;
    init_cal.k = {0.0, 0.0, 0.0, 0.0};
    const CameraModel init_cam = CameraModel::fromMono(init_cal);

    std::normal_distribution<double> rot_n(0.0, 0.02);
    std::normal_distribution<double> pos_n(0.0, 0.35);
    std::normal_distribution<double> gps_n(0.0, 0.45);
    std::normal_distribution<double> gim_n(0.0, 0.015);
    std::normal_distribution<double> pt_n(0.0, 0.25);

    std::vector<BaPose> poses(kPoses);
    std::vector<BaPosPrior> pos_priors;
    std::vector<BaAbsRotPrior> abs_rot_priors;
    for (int i = 0; i < kPoses; ++i) {
        const double bow = 0.06 * (double(i) / double(kPoses) - 0.5);
        const Eigen::Matrix3d R_pert =
            expSO3(Eigen::Vector3d(bow + rot_n(rng), rot_n(rng), rot_n(rng))) * gt_poses[i].R;
        const Eigen::Vector3d C_pert = gt_poses[i].center() + Eigen::Vector3d(pos_n(rng), pos_n(rng), pos_n(rng));
        poses[i] = {uint32_t(i + 1), {R_pert, -(R_pert * C_pert)}, false};

        const Eigen::Vector3d C_gps = gt_poses[i].center() + Eigen::Vector3d(gps_n(rng), gps_n(rng), gps_n(rng));
        pos_priors.push_back({i, C_gps, 1.0 / (1.5 * 1.5), 2.5});

        const Eigen::Matrix3d R_gim =
            expSO3(Eigen::Vector3d(gim_n(rng), gim_n(rng), gim_n(rng))) * gt_poses[i].R;
        const double sigma_rad = 3.0 * M_PI / 180.0;
        abs_rot_priors.push_back({i, R_gim, 1.0 / (sigma_rad * sigma_rad), 2.5});
    }
    for (auto& pt : points)
        pt.pos += Eigen::Vector3d(pt_n(rng), pt_n(rng), pt_n(rng));

    BaOptions opts;
    opts.max_iterations = 45;
    opts.second_pass_iterations = 12;
    opts.huber_delta_px = 2.447;
    opts.outlier_chi2 = 5.991;
    opts.reject_outliers = true;
    opts.optimize_mono_intrinsics = true;

    CameraModel refined_cam = init_cam;
    const auto stats = optimizeBundleAdjustment(
        init_cam, poses, points, edges, {}, opts, {}, &refined_cam, pos_priors, abs_rot_priors);
    ASSERT_TRUE(stats.applied);
    EXPECT_LT(stats.final_cost, stats.initial_cost * 0.05);

    const auto& rc = refined_cam.monoCalibration();
    EXPECT_EQ(rc.model, Calibration::Model::RadialTangential);
    EXPECT_NEAR(rc.fx, gt_cal.fx, 1.5);
    EXPECT_NEAR(rc.fy, gt_cal.fy, 1.5);
    EXPECT_NEAR(rc.cx, gt_cal.cx, 1.2);
    EXPECT_NEAR(rc.cy, gt_cal.cy, 1.2);
    EXPECT_NEAR(rc.k[0], gt_cal.k[0], 0.008);
    EXPECT_NEAR(rc.k[1], gt_cal.k[1], 0.015);
    // BA refinement must preserve mono_initial_cameras_ so subsequent clips from the same camera reuse index 0.
    EXPECT_EQ(refined_cam.addMonoCalibration(init_cal), 0u);
    EXPECT_EQ(refined_cam.monoCameraCount(), 1u);

    double max_rot_err_deg = 0.0;
    for (int i = 0; i < kPoses; ++i) {
        const double deg = logSO3(poses[i].pose_cw.R * gt_poses[i].R.transpose()).norm() * 180.0 / M_PI;
        max_rot_err_deg = std::max(max_rot_err_deg, deg);
    }
    EXPECT_LT(max_rot_err_deg, 0.25);
}

TEST(NativeSlamMotion, ParsesGenericDroneTelemetryAndEnuAndGimbal) {
    auto write_varint = [](std::string& out, uint64_t v) {
        while (v >= 0x80) {
            out.push_back(char((v & 0x7Fu) | 0x80u));
            v >>= 7;
        }
        out.push_back(char(v));
    };
    auto field_varint = [&](unsigned num, uint64_t v) {
        std::string s;
        write_varint(s, (uint64_t(num) << 3) | 0u);
        write_varint(s, v);
        return s;
    };
    auto field_bytes = [&](unsigned num, std::string_view payload) {
        std::string s;
        write_varint(s, (uint64_t(num) << 3) | 2u);
        write_varint(s, payload.size());
        s.append(payload);
        return s;
    };
    auto field_f32 = [&](unsigned num, float v) {
        std::string s;
        write_varint(s, (uint64_t(num) << 3) | 5u);
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        for (int i = 0; i < 4; ++i)
            s.push_back(char((bits >> (8 * i)) & 0xFFu));
        return s;
    };
    auto field_f64 = [&](unsigned num, double v) {
        std::string s;
        write_varint(s, (uint64_t(num) << 3) | 1u);
        uint64_t bits = 0;
        std::memcpy(&bits, &v, 8);
        for (int i = 0; i < 8; ++i)
            s.push_back(char((bits >> (8 * i)) & 0xFFu));
        return s;
    };

    auto make_packet = [&](bool with_clip, uint64_t stamp_us, double lat, double lon,
                           int64_t gps_alt_mm, float rel_alt_mm, float qw, float qx, float qy, float qz) {
        std::string pkt;
        if (with_clip) {
            const std::string hdr = field_bytes(1, "dvtm_DroneTest.proto") + field_bytes(10, "GenericDrone");
            pkt += field_bytes(1, field_bytes(1, hdr));
        }
        const std::string ll = field_f64(2, lat) + field_f64(3, lon);
        const std::string gps = field_bytes(1, ll) + field_varint(2, uint64_t(gps_alt_mm));
        const std::string rel = field_f32(1, rel_alt_mm);
        const std::string drone = field_bytes(4, gps) + field_bytes(5, rel);
        const std::string qmsg = field_f32(1, qw) + field_f32(2, qx) + field_f32(3, qy) + field_f32(4, qz);
        const std::string gimbal = field_bytes(4, qmsg);
        const std::string frame = field_bytes(1, field_varint(2, stamp_us)) + field_bytes(3, drone) + field_bytes(4, gimbal);
        pkt += field_bytes(3, frame);
        return pkt;
    };

    lfs::slam::Motion motion;
    const double lat0 = 48.200000;
    const double lon0 = 16.370000;
    // Step ~11.1 m north (+0.0001 deg lat) and +2.5 m up via barometric relative altitude over 33.33 ms.
    motion.ingest(make_packet(true, 1000000, lat0, lon0, 250000, 90000.0f, 1.0f, 0.0f, 0.0f, 0.0f), 0.0);
    motion.ingest(make_packet(false, 1033333, lat0 + 0.0001, lon0, 250000, 92500.0f, 1.0f, 0.0f, 0.0f, 0.0f), 0.033333);

    EXPECT_TRUE(motion.isGimbalAttitude());
    EXPECT_EQ(motion.sampleCount(), 2u);
    EXPECT_EQ(motion.gpsSampleCount(), 2u);

    const auto q0 = motion.orientation(0.0);
    ASSERT_TRUE(q0.has_value());
    // Identity NED gimbal looks North -> ENU +Y, optical +X (right) -> ENU +X (East), optical +Y (down) -> ENU -Z.
    const glm::dmat3 R_enu_cam = glm::mat3_cast(*q0);
    EXPECT_NEAR(R_enu_cam[0].x, 1.0, 1e-6);
    EXPECT_NEAR(R_enu_cam[1].z, -1.0, 1e-6);
    EXPECT_NEAR(R_enu_cam[2].y, 1.0, 1e-6);

    const auto down0 = motion.downOptical(0.0);
    ASSERT_TRUE(down0.has_value());
    EXPECT_NEAR(down0->x, 0.0, 1e-6);
    EXPECT_NEAR(down0->y, 1.0, 1e-6);
    EXPECT_NEAR(down0->z, 0.0, 1e-6);

    const auto p_mid = motion.positionEnu(0.0166665);
    ASSERT_TRUE(p_mid.has_value());
    EXPECT_NEAR(p_mid->x, 0.0, 1e-3);
    EXPECT_NEAR(p_mid->y, 5.56, 0.05);
    EXPECT_NEAR(p_mid->z, 1.25, 1e-3);
}

TEST(NativeSlamFeatures, QuantizedOnlyDescriptorsSurviveCopyAndMatchOnGpu) {
    std::mt19937 rng(7711);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    constexpr size_t kRows = 128;
    std::vector<uint8_t> bytes(kRows * kRootSiftDim);
    for (size_t r = 0; r < kRows; ++r) {
        std::array<float, kRootSiftDim> row{};
        float n2 = 0.0f;
        for (size_t d = 0; d < kRootSiftDim; ++d) {
            row[d] = dist(rng);
            n2 += row[d] * row[d];
        }
        const float inv = 1.0f / std::sqrt(n2);
        for (size_t d = 0; d < kRootSiftDim; ++d) {
            const int q = static_cast<int>(row[d] * inv * float(kRootSiftQuantScale) + 0.5f);
            bytes[r * kRootSiftDim + d] = static_cast<uint8_t>(std::clamp(q, 0, 255));
        }
    }

    DescriptorMatrix q1;
    q1.setQuantizedOnly(kRows, bytes);
    EXPECT_FALSE(q1.hasFloat());
    EXPECT_EQ(q1.rows, int(kRows));
    EXPECT_EQ(q1.uint8Bytes().size(), kRows * kRootSiftDim);

    DescriptorMatrix q2 = q1; // copy construction / assignment must preserve quantized storage
    EXPECT_EQ(q2.uint8Bytes().size(), kRows * kRootSiftDim);

    SiftMatchConfig cfg;
    cfg.max_ratio = 0.80f;
    cfg.max_distance = 0.60f;
    cfg.cross_check = true;
    const auto matches = matchSiftGpu(q1, q2, cfg);
    EXPECT_EQ(matches.size(), kRows);
    for (const auto& [a, b] : matches)
        EXPECT_EQ(a, b);
}

TEST(NativeSlamMasks, ErodeBinaryMaskMatchesBruteForceReference) {
    constexpr int H = 97;
    constexpr int W = 113;
    constexpr int R = 7;
    auto mask = lfs::core::Tensor::empty_unpinned({size_t(H), size_t(W)}, lfs::core::DataType::UInt8);
    uint8_t* ptr = mask.ptr<uint8_t>();
    std::mt19937 rng(9901);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const bool inside_disk = (x - W / 2) * (x - W / 2) + (y - H / 2) * (y - H / 2) < 42 * 42;
            const bool random_hole = (rng() % 250) == 0;
            ptr[size_t(y) * W + x] = (inside_disk && !random_hole) ? 255 : 0;
        }
    }

    const auto fast = erodeBinaryMaskU8(mask, R);
    ASSERT_TRUE(fast.is_valid());
    ASSERT_EQ(fast.shape()[0], size_t(H));
    ASSERT_EQ(fast.shape()[1], size_t(W));
    const uint8_t* fptr = fast.ptr<uint8_t>();

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            bool all_valid = true;
            for (int dy = -R; dy <= R && all_valid; ++dy) {
                const int yy = y + dy;
                if (yy < 0 || yy >= H)
                    continue;
                for (int dx = -R; dx <= R; ++dx) {
                    const int xx = x + dx;
                    if (xx < 0 || xx >= W)
                        continue;
                    if (ptr[size_t(yy) * W + xx] == 0) {
                        all_valid = false;
                        break;
                    }
                }
            }
            const uint8_t expected = all_valid ? 255 : 0;
            ASSERT_EQ(fptr[size_t(y) * W + x], expected) << "mismatch at (" << x << ", " << y << ")";
            ASSERT_EQ(maskSquareClear(ptr, W, H, x, y, R), all_valid) << "maskSquareClear mismatch at (" << x << ", " << y << ")";
        }
    }
}

TEST(NativeSlamMotion, Action5ProCalibrationAndMotionIngestion) {
    auto write_varint = [](std::string& out, uint64_t v) {
        while (v >= 0x80) {
            out.push_back(char((v & 0x7Fu) | 0x80u));
            v >>= 7;
        }
        out.push_back(char(v));
    };
    auto field_varint = [&](unsigned num, uint64_t v) {
        std::string s;
        write_varint(s, (uint64_t(num) << 3) | 0u);
        write_varint(s, v);
        return s;
    };
    auto field_bytes = [&](unsigned num, std::string_view payload) {
        std::string s;
        write_varint(s, (uint64_t(num) << 3) | 2u);
        write_varint(s, payload.size());
        s.append(payload);
        return s;
    };
    auto field_f32 = [&](unsigned num, float v) {
        std::string s;
        write_varint(s, (uint64_t(num) << 3) | 5u);
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        for (int i = 0; i < 4; ++i)
            s.push_back(char((bits >> (8 * i)) & 0xFFu));
        return s;
    };

    auto make_clip_packet = [&](std::string_view schema, std::string_view product, uint64_t stamp_us,
                                const std::array<float, 4>& q0, const std::array<float, 4>& q1) {
        const std::string hdr = field_bytes(1, schema) + field_bytes(10, product);
        const std::string dist = field_f32(1, 0.1551f) + field_f32(1, 0.1371f) +
                                 field_f32(1, -0.0939f) + field_f32(1, 0.0042f);
        const std::string focal = field_f32(1, 1457.07f);
        const std::string eis = field_varint(1, 0);
        const std::string sensor_fps = field_f32(1, 30.0f);
        const std::string clip = field_bytes(1, hdr) + field_bytes(3, dist) + field_bytes(8, focal) +
                                 field_bytes(9, eis) + field_bytes(11, sensor_fps);
        const std::string stream_meta = field_varint(1, 3840) + field_varint(2, 2880) + field_f32(3, 30.0f);
        const std::string pkt2 = field_bytes(3, stream_meta);

        auto pack_quat = [&](const std::array<float, 4>& q) {
            return field_f32(1, q[0]) + field_f32(2, q[1]) + field_f32(3, q[2]) + field_f32(4, q[3]);
        };
        const std::string attitude = field_bytes(3, pack_quat(q0)) + field_bytes(3, pack_quat(q1)) + field_f32(4, 0.0f);
        const std::string frame = field_bytes(1, field_varint(2, stamp_us)) + field_bytes(3, field_bytes(2, attitude));
        return field_bytes(1, clip) + field_bytes(2, pkt2) + field_bytes(3, frame);
    };

    const std::string pkt_ac5 = make_clip_packet(
        "dvtm_ac204.proto", "DJI OsmoAction5 Pro", 1000000,
        {1.0f, 0.0f, 0.0f, 0.0f}, {0.9998477f, 0.0f, 0.0f, 0.0174524f});
    const Calibration cal = calibrationFromDjiPacket(pkt_ac5, 3840, 2880);
    EXPECT_EQ(cal.model, Calibration::Model::Fisheye);
    EXPECT_NEAR(cal.fx, 1457.07, 1e-2);
    EXPECT_NEAR(cal.fy, 1457.07, 1e-2);
    EXPECT_NEAR(cal.cx, 1920.0, 1e-6);
    EXPECT_NEAR(cal.cy, 1440.0, 1e-6);
    EXPECT_NEAR(cal.k[0], 0.1551, 1e-4);
    EXPECT_NEAR(cal.k[1], 0.1371, 1e-4);
    EXPECT_NEAR(cal.k[2], -0.0939, 1e-4);
    EXPECT_NEAR(cal.k[3], 0.0042, 1e-4);

    Motion motion;
    motion.ingest(pkt_ac5);
    EXPECT_FALSE(motion.isGimbalAttitude());
    EXPECT_EQ(motion.sampleCount(), 2u);
    const auto q_mid = motion.orientation(0.008);
    ASSERT_TRUE(q_mid.has_value());
    EXPECT_NEAR(glm::length(*q_mid), 1.0, 1e-6);

    const std::string pkt_unknown = make_clip_packet(
        "dvtm_ac999.proto", "DJI Unknown", 1000000,
        {1.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f});
    EXPECT_THROW((void)calibrationFromDjiPacket(pkt_unknown, 3840, 2880), std::runtime_error);
}

TEST(NativeSlamOptimizer, PoseGraphSim3SeamScaleRelaxationRestoresGlobalScale) {
    // Two-segment circular loop modeling a relocalization seam with scale drift:
    // segment 1 (0..9) has scale 1.0; segment 2 (10..19) has local odometry shrunk by kSeg2Scale
    // (0.62x), so its ground-truth world->camera Sim3 has s = kSeg2Scale. Initially the seam edge
    // (9->10) assumes s = 1.0; relaxing scale_weight on the seam edge lets the loop closure (19->0)
    // rescale segment 2 cleanly and recover all true camera centers.
    constexpr int kN = 20;
    constexpr double kRadius = 10.0;
    constexpr double kSeg2Scale = 0.62;

    std::vector<Eigen::Vector3d> gt_centers(kN);
    std::vector<Eigen::Matrix3d> gt_rot(kN);
    std::vector<Sim3> gt(kN);
    for (int i = 0; i < kN; ++i) {
        const double ang = 2.0 * M_PI * i / kN;
        gt_centers[i] = Eigen::Vector3d(kRadius * std::cos(ang), 0.0, kRadius * std::sin(ang));
        gt_rot[i] = Eigen::AngleAxisd(-ang, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const double s = (i < 10) ? 1.0 : kSeg2Scale;
        gt[i] = {s, gt_rot[i], -s * gt_rot[i] * gt_centers[i]};
    }

    // Initial drifted poses: segment 1 exact; segment 2 attached at wrong scale 1.0 with shrunk steps.
    std::vector<PoseGraphNode> nodes(kN);
    for (int i = 0; i < kN; ++i) {
        nodes[i].kf_id = uint32_t(i + 1);
        nodes[i].fixed = (i == 0);
        if (i < 10) {
            nodes[i].S_cw = gt[i];
        } else {
            const Eigen::Vector3d ci_drift = gt_centers[9] + kSeg2Scale * (gt_centers[i] - gt_centers[9]);
            nodes[i].S_cw = {1.0, gt_rot[i], -gt_rot[i] * ci_drift};
        }
    }

    auto run_with_seam_scale_weight = [&](double seam_pose_w, double seam_scale_w) {
        auto opt_nodes = nodes;
        std::vector<PoseGraphEdge> edges;
        for (int i = 0; i + 1 < kN; ++i) {
            PoseGraphEdge e;
            e.idx_i = i + 1;
            e.idx_j = i;
            if (i == 9) {
                // Temporal/relocalization seam edge carries initial wrong scale ratio 1.0.
                e.S_ij_meas = opt_nodes[i + 1].S_cw * opt_nodes[i].S_cw.inverse();
                e.weight = seam_pose_w;
                e.scale_weight = seam_scale_w;
            } else {
                // Within each segment, relative odometry is exact in that segment's local scale.
                e.S_ij_meas = gt[i + 1] * gt[i].inverse();
                e.weight = 4.0;
                e.scale_weight = 4.0;
            }
            edges.push_back(e);
        }
        // Strong loop closure linking end of segment 2 back to map origin with ground-truth Sim(3).
        PoseGraphEdge loop_edge;
        loop_edge.idx_i = kN - 1;
        loop_edge.idx_j = 0;
        loop_edge.S_ij_meas = gt[kN - 1] * gt[0].inverse();
        loop_edge.weight = 12.0;
        loop_edge.scale_weight = 16.0;
        edges.push_back(loop_edge);

        EXPECT_TRUE(optimizePoseGraphSim3(opt_nodes, edges, /*fix_scale=*/false, /*max_iterations=*/30));
        double max_pos = 0.0;
        double max_scale = 0.0;
        for (int i = 0; i < kN; ++i) {
            const Eigen::Vector3d c_opt =
                -(1.0 / opt_nodes[i].S_cw.s) * (opt_nodes[i].S_cw.R.transpose() * opt_nodes[i].S_cw.t);
            max_pos = std::max(max_pos, (c_opt - gt_centers[i]).norm());
            max_scale = std::max(max_scale, std::abs(opt_nodes[i].S_cw.s - gt[i].s));
        }
        return std::pair{max_scale, max_pos};
    };

    const auto [stiff_scale_err, stiff_pos_err] = run_with_seam_scale_weight(1.0, 4.0);
    const auto [relaxed_scale_err, relaxed_pos_err] = run_with_seam_scale_weight(1.0, 0.25);
    const auto [decoupled_scale_err, decoupled_pos_err] = run_with_seam_scale_weight(1e-4, 1e-4);

    // Relaxing seam scale_weight strictly reduces both scale and position error relative to stiff seam edges.
    EXPECT_LT(relaxed_scale_err, 0.5 * stiff_scale_err);
    EXPECT_LT(relaxed_pos_err, 0.5 * stiff_pos_err);
    EXPECT_LT(relaxed_scale_err, 0.12);
    // Fully decoupled seam edge recovers exact ground truth across both segments.
    EXPECT_LT(decoupled_scale_err, 1e-3);
    EXPECT_LT(decoupled_pos_err, 1e-2);
}

TEST(NativeSlamOptimizer, MonoIntrinsicsGlobalBARecoversWideFovFocalFromDefaultEstimate) {
    // Verify the widened focal prior (0.60 * f0) and bounds ([0.32, 2.5] * f0) recover a
    // wide-FOV lens whose true focal length is 0.50x the automatic default estimate.
    Calibration gt_cal;
    gt_cal.model = Calibration::Model::RadialTangential;
    gt_cal.width = 1280;
    gt_cal.height = 720;
    gt_cal.fx = gt_cal.fy = 440.0;
    gt_cal.cx = 640.0;
    gt_cal.cy = 360.0;
    gt_cal.k = {-0.08, 0.02, 0.0, 0.0};
    const CameraModel gt_cam = CameraModel::fromMono(gt_cal);

    Calibration init_cal = gt_cal;
    init_cal.fx = init_cal.fy = 880.0; // 2.0x too long (true f = 0.50 * f0)
    init_cal.k = {0.0, 0.0, 0.0, 0.0};
    CameraModel refined_cam = CameraModel::fromMono(init_cal);

    constexpr int kPoses = 16;
    constexpr int kPts = 220;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> u_xy(-4.5, 4.5);
    std::uniform_real_distribution<double> u_z(2.0, 7.5);
    std::normal_distribution<double> px_noise(0.0, 0.15);

    std::vector<BaPose> poses(kPoses);
    for (int i = 0; i < kPoses; ++i) {
        const double ang = 0.55 * M_PI * double(i) / (kPoses - 1) - 0.275 * M_PI;
        const Eigen::Vector3d c(2.4 * std::sin(ang), 0.4 * std::sin(2.0 * ang), -1.8 + 0.6 * std::cos(ang));
        const Eigen::Matrix3d R =
            (Eigen::AngleAxisd(0.35 * std::sin(ang), Eigen::Vector3d::UnitX()) *
             Eigen::AngleAxisd(-ang * 0.85, Eigen::Vector3d::UnitY()))
                .toRotationMatrix();
        poses[i].kf_id = uint32_t(i + 1);
        poses[i].pose_cw = {R, -R * c};
        poses[i].fixed = (i == 0 || i == kPoses - 1);
    }

    std::vector<BaPoint> pts(kPts);
    std::vector<BaEdge> edges;
    for (int j = 0; j < kPts; ++j) {
        pts[j].lm_id = uint32_t(j + 1);
        pts[j].pos = Eigen::Vector3d(u_xy(rng), u_xy(rng) * 0.6, u_z(rng));
        for (int i = 0; i < kPoses; ++i) {
            Eigen::Vector2d uv;
            if (!gt_cam.projectRig(0, poses[i].pose_cw * pts[j].pos, uv, true, 16.0))
                continue;
            BaEdge e;
            e.pose_idx = i;
            e.point_idx = j;
            e.pixel = uv + Eigen::Vector2d(px_noise(rng), px_noise(rng));
            edges.push_back(e);
        }
    }
    ASSERT_GT(edges.size(), 1500u);

    // Perturb non-fixed poses & points slightly to simulate a rough initial solve.
    std::normal_distribution<double> pert(0.0, 0.03);
    for (int i = 1; i + 1 < kPoses; ++i)
        poses[i].pose_cw.t += Eigen::Vector3d(pert(rng), pert(rng), pert(rng));
    for (auto& pt : pts)
        pt.pos += Eigen::Vector3d(pert(rng), pert(rng), pert(rng));

    BaOptions opts;
    opts.max_iterations = 25;
    opts.second_pass_iterations = 10;
    opts.optimize_mono_intrinsics = true;
    const BaStats stats = optimizeBundleAdjustment(refined_cam, poses, pts, edges, {}, opts, {}, &refined_cam);
    EXPECT_TRUE(stats.applied);
    EXPECT_NEAR(refined_cam.monoCalibration().fx, gt_cal.fx, 10.0);
    EXPECT_NEAR(refined_cam.monoCalibration().k[0], gt_cal.k[0], 0.02);
}

TEST(NativeSlamRecordingMetadata, DualFisheyeSelfCalFallbackWithoutSidecar) {
    RecordingMetadata meta;
    meta.source = "/tmp/nonexistent_dual_fisheye_test_clip.insv";
    meta.report = {
        {"video_tracks",
         {{{"stream_index", 0}, {"width", 3840}, {"height", 3840}},
          {{"stream_index", 1}, {"width", 3840}, {"height", 3840}}}},
        {"tracking_calibration_ready", false},
        {"self_calibration_supported", false},
        {"status", ""}};
    appendRecordingLensReport(meta);
    EXPECT_TRUE(meta.report.value("self_calibration_supported", false));
    EXPECT_TRUE(meta.report.value("tracking_calibration_ready", false));
    EXPECT_NE(meta.report.value("status", std::string{}).find("dual-fisheye self-calibration"), std::string::npos);

    // Mismatched aspect ratios across two video tracks must not silently enable dual-fisheye self-cal.
    RecordingMetadata mismatched;
    mismatched.source = "/tmp/nonexistent_mismatched_tracks.mp4";
    mismatched.report = {
        {"video_tracks",
         {{{"stream_index", 0}, {"width", 3840}, {"height", 3840}},
          {{"stream_index", 1}, {"width", 1920}, {"height", 1080}}}},
        {"tracking_calibration_ready", false},
        {"self_calibration_supported", false},
        {"status", ""}};
    appendRecordingLensReport(mismatched);
    EXPECT_FALSE(mismatched.report.value("self_calibration_supported", false));
    EXPECT_FALSE(mismatched.report.value("tracking_calibration_ready", false));
}

TEST(NativeSlamRigSchedule, InvalidPoseNeverCapturesDisplayOrDepthExposure) {
    RigDepthCaptureRequest req;
    req.initialized = true;
    req.lost = false;
    req.pose_valid = false; // Coasted or mid-frame-warped frame: must never emit origin [0,0,0] keyframe.
    req.last_frame_was_keyframe = false;
    req.frame_timestamp = 10.0;
    req.pair_index = 410;
    req.last_display_keyframe_time = 9.0;
    req.last_depth_exposure_time = 9.0;
    req.depth_enabled = true;

    const auto invalid_plan = rigPlanDepthCapture(req, 0.5);
    EXPECT_FALSE(invalid_plan.update_display);
    EXPECT_FALSE(invalid_plan.capture_depth_exposure);
    EXPECT_FALSE(invalid_plan.display_interval_consumed);

    req.pose_valid = true;
    const auto valid_plan = rigPlanDepthCapture(req, 0.5);
    EXPECT_TRUE(valid_plan.update_display);
    EXPECT_TRUE(valid_plan.capture_depth_exposure);
    EXPECT_TRUE(valid_plan.display_interval_consumed);
}

namespace {
    DepthFusionInput makeSyntheticPlaneFusionView(int width, int height, float focal,
                                                  glm::vec3 center, float plane_z, uint32_t keyframe_id) {
        const size_t pixels = size_t(width) * size_t(height);
        DepthFusionInput view;
        view.width = width;
        view.height = height;
        view.fx = focal;
        view.fy = focal;
        view.cx = 0.5f * float(width);
        view.cy = 0.5f * float(height);
        view.rotation = glm::mat3(1.0f);
        view.center = center;
        view.keyframe_id = keyframe_id;
        view.timestamp = double(keyframe_id);

        std::vector<float> depth(pixels, plane_z);
        std::vector<float> normal(pixels * 3, 0.0f);
        std::vector<uint8_t> rgb(pixels * 3, 0);
        for (size_t i = 0; i < pixels; ++i) {
            normal[3 * i + 2] = -1.0f;
            rgb[3 * i + 0] = 120;
            rgb[3 * i + 1] = 160;
            rgb[3 * i + 2] = 200;
        }
        view.depth = lfs::core::Tensor::from_vector(depth, {size_t(height), size_t(width)}, lfs::core::Device::CPU);
        view.normal = lfs::core::Tensor::from_vector(normal, {size_t(height), size_t(width), size_t(3)}, lfs::core::Device::CPU);
        view.rgb = lfs::core::Tensor::empty({size_t(height), size_t(width), size_t(3)}, lfs::core::Device::CPU,
                                            lfs::core::DataType::UInt8);
        std::memcpy(view.rgb.ptr<uint8_t>(), rgb.data(), rgb.size());
        return view;
    }
} // namespace

TEST(NativeSlamDepthFusion, RebuildCoarsensVoxelSizeUnderTightGpuMemoryBudget) {
    constexpr int kSize = 524;
    constexpr float kFocal = 600.0f;
    constexpr float kPlaneZ = 5.0f;
    std::vector<DepthFusionInput> views;
    views.reserve(4);
    for (int i = 0; i < 4; ++i) {
        views.push_back(makeSyntheticPlaneFusionView(
            kSize, kSize, kFocal, glm::vec3(float(i) * 0.503f, 0.0f, 0.0f), kPlaneZ, uint32_t(i + 1)));
    }
    const float scene_span = 1.509f;
    const float base_voxel = scene_span / 700.0f;

    DepthFusionAccumulator accumulator;
    // Allow initial_capacity (2^18 slots = 12 MiB) but forbid growing to 2^19 (24 MiB).
    accumulator.setHashMemoryBudgetBytes(16ULL << 20);
    std::stop_source stop;
    const auto result = accumulator.rebuild(views, scene_span, stop.get_token(), {});

    EXPECT_TRUE(result.rebuilt);
    EXPECT_TRUE(result.points.is_valid());
    EXPECT_GT(result.output_count, 5000);
    EXPECT_GT(result.voxel_size, base_voxel * 1.1f);
    EXPECT_LE(result.hash_capacity, size_t{1} << 18);

    const auto pts = result.points.to(lfs::core::Device::CPU).contiguous();
    const float* p = pts.ptr<float>();
    const size_t n = pts.shape()[0];
    ASSERT_GT(n, 0u);
    double max_z_err = 0.0;
    for (size_t i = 0; i < std::min<size_t>(n, 1000); ++i)
        max_z_err = std::max(max_z_err, std::abs(double(p[3 * i + 2]) - double(kPlaneZ)));
    EXPECT_LT(max_z_err, 0.05);
}

TEST(NativeSlamDepthFusion, RebuildRescalesStaleEarlyVoxelSizeWhenSceneSpanGrows) {
    constexpr int kSize = 128;
    constexpr float kFocal = 160.0f;
    std::vector<DepthFusionInput> early_views;
    early_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, glm::vec3(0.0f, 0.0f, 0.0f), 4.0f, 1));
    early_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, glm::vec3(0.5f, 0.0f, 0.0f), 4.0f, 2));

    DepthFusionAccumulator accumulator;
    std::stop_source stop;
    const auto early = accumulator.rebuild(early_views, 0.5f, stop.get_token(), {});
    ASSERT_TRUE(early.points.is_valid());
    EXPECT_NEAR(early.voxel_size, 0.5f / 700.0f, 1e-5f);

    std::vector<DepthFusionInput> wide_views;
    wide_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, glm::vec3(0.0f, 0.0f, 0.0f), 20.0f, 10));
    wide_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, glm::vec3(2.5f, 0.0f, 0.0f), 20.0f, 11));
    wide_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, glm::vec3(25.0f, 0.0f, 0.0f), 20.0f, 12));
    wide_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, glm::vec3(27.5f, 0.0f, 0.0f), 20.0f, 13));

    auto candidate = accumulator.forkForUpdate();
    accumulator.releaseHashStorage();
    EXPECT_EQ(accumulator.hashCapacity(), 0u);
    EXPECT_TRUE(accumulator.empty());

    const auto wide = candidate.rebuild(wide_views, 27.5f, stop.get_token(), {});
    EXPECT_TRUE(wide.points.is_valid());
    EXPECT_GT(wide.output_count, 500);
    EXPECT_GE(wide.voxel_size, (27.5f / 700.0f) * 0.99f);
}

TEST(NativeSlamDepthFusion, IntegrateReturnsFalseCleanlyWhenHashMemoryBudgetExceeded) {
    constexpr int kSize = 524;
    constexpr float kFocal = 600.0f;
    constexpr float kPlaneZ = 5.0f;
    std::vector<DepthFusionInput> views;
    views.reserve(5);
    for (int i = 0; i < 5; ++i) {
        views.push_back(makeSyntheticPlaneFusionView(
            kSize, kSize, kFocal, glm::vec3(float(i) * 0.503f, 0.0f, 0.0f), kPlaneZ, uint32_t(i + 1)));
    }
    const float scene_span = 2.012f;

    DepthFusionAccumulator accumulator;
    accumulator.setHashMemoryBudgetBytes(16ULL << 20);
    std::stop_source stop;

    // Seed with first 2 views (fits inside 2^18 = 12 MiB).
    const auto seeded = accumulator.rebuild(std::span<const DepthFusionInput>(views.data(), 2),
                                            scene_span, stop.get_token(), {});
    ASSERT_TRUE(seeded.points.is_valid());
    ASSERT_EQ(accumulator.hashCapacity(), size_t{1} << 18);

    // Incrementally adding the remaining views pushes occupied slots past 2^18
    // without room to rehash to 2^19; integrate() must return false cleanly
    // instead of throwing so the caller falls back to a coarsened rebuild.
    bool integrated_all = true;
    for (size_t i = 2; i < views.size(); ++i) {
        if (!accumulator.integrate(views, i, 1, scene_span, stop.get_token(), {})) {
            integrated_all = false;
            break;
        }
    }
    EXPECT_FALSE(integrated_all);
    EXPECT_TRUE(accumulator.empty());

    // Subsequent rebuild under the same 16 MiB budget succeeds via automatic coarsening.
    const auto recovered = accumulator.rebuild(views, scene_span, stop.get_token(), {});
    EXPECT_TRUE(recovered.points.is_valid());
    EXPECT_GT(recovered.output_count, 5000);
    EXPECT_LE(recovered.hash_capacity, size_t{1} << 18);
}

TEST(NativeSlamDepthFusion, RebuildRetainsPreviousStateWhenMinimumHashExceedsBudget) {
    constexpr int kSize = 96;
    constexpr float kFocal = 120.0f;
    std::vector<DepthFusionInput> views;
    views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, glm::vec3(0.0f, 0.0f, 0.0f), 4.0f, 1));
    views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, glm::vec3(0.5f, 0.0f, 0.0f), 4.0f, 2));

    DepthFusionAccumulator accumulator;
    std::stop_source stop;
    const auto initial = accumulator.rebuild(views, 0.5f, stop.get_token(), {});
    ASSERT_TRUE(initial.points.is_valid());
    const size_t prev_capacity = accumulator.hashCapacity();
    const float prev_voxel = accumulator.voxel_size();
    const size_t prev_views = accumulator.fused_views();

    accumulator.setHashMemoryBudgetBytes(1024);
    try {
        (void)accumulator.rebuild(views, 0.5f, stop.get_token(), {});
        FAIL() << "Expected rebuild to throw under 1 KiB hash memory budget";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("Insufficient GPU memory"), std::string::npos);
    }
    EXPECT_EQ(accumulator.hashCapacity(), prev_capacity);
    EXPECT_FLOAT_EQ(accumulator.voxel_size(), prev_voxel);
    EXPECT_EQ(accumulator.fused_views(), prev_views);
}

TEST(NativeSlamDepthFusion, RebuildStridesConsensusDisplacementsWhenPixelCountExceedsCap) {
    // 10 views at 724x724 produce ~1.30M half-res samples (> 1M displacement cap),
    // exercising the strided consensus-displacement reservoir path.
    constexpr int kSize = 724;
    constexpr float kFocal = 700.0f;
    constexpr float kPlaneZ = 6.0f;
    std::vector<DepthFusionInput> views;
    views.reserve(10);
    for (int i = 0; i < 10; ++i) {
        views.push_back(makeSyntheticPlaneFusionView(
            kSize, kSize, kFocal, glm::vec3(float(i) * 0.45f, 0.0f, 0.0f), kPlaneZ, uint32_t(i + 1)));
    }
    const float scene_span = 4.05f;

    DepthFusionAccumulator accumulator;
    std::stop_source stop;
    const auto result = accumulator.rebuild(views, scene_span, stop.get_token(), {});
    EXPECT_TRUE(result.rebuilt);
    EXPECT_TRUE(result.points.is_valid());
    EXPECT_GT(result.output_count, 5000);
    EXPECT_TRUE(std::isfinite(result.consensus_displacement_median));
    EXPECT_TRUE(std::isfinite(result.consensus_displacement_p95));
    EXPECT_GE(result.consensus_displacement_median, 0.0);
    EXPECT_LE(result.consensus_displacement_p95, 0.01);
}

TEST(NativeSlamDjiMetadata, CaptureMotionKeepsStabilizedAttitudeUnfused) {
    CaptureMotion cm(/*enabled=*/true, nullptr, nullptr);
    const glm::dquat q_id(1.0, 0.0, 0.0, 0.0);
    const auto m0 = cm.frame(0.0, q_id, std::nullopt, /*attitude_is_gimbal=*/false, /*attitude_is_stabilized=*/true);
    EXPECT_TRUE(m0.attitude_is_stabilized);
    EXPECT_FALSE(m0.rotation_enabled);
    ASSERT_TRUE(m0.world_from_camera_attitude.has_value());
    EXPECT_TRUE(m0.world_from_camera_attitude->isApprox(Eigen::Matrix3d::Identity(), 1e-9));

    cm.observe(m0, Eigen::Matrix3d::Identity(), true);
    const glm::dquat q1 = glm::angleAxis(0.3, glm::dvec3(0.0, 1.0, 0.0));
    const auto m1 = cm.frame(1.0, q1, std::nullopt, false, true);
    cm.observe(m1, Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitY()).toRotationMatrix(), true);
    const auto m2 = cm.frame(2.0, q1, std::nullopt, false, true);
    EXPECT_FALSE(m2.rotation_enabled);
    EXPECT_FALSE(cm.diagnostics().value("rotation_qualified", true));
    EXPECT_NE(cm.status().find("stabilization"), std::string::npos);
}

TEST(NativeSlamOptimizer, DistPriorFixesScaleWithoutOverconstrainingFocalRecovery) {
    // Verify that a 1-DOF scalar baseline distance prior (BaDistPrior) combined with
    // Cauchy pass-1 / Huber pass-2 polish and fixed principal point recovers a wide-angle
    // focal length from a +65% too-long initial guess even with systematically biased outliers,
    // across both dense (n <= 40) and sparse (n > 40) Schur-complement BA paths.
    auto run_case = [](int n_poses) {
        Calibration gt_cal;
        gt_cal.model = Calibration::Model::RadialTangential;
        gt_cal.width = 1920;
        gt_cal.height = 1080;
        gt_cal.fx = gt_cal.fy = 800.0;
        gt_cal.cx = 960.0;
        gt_cal.cy = 540.0;
        gt_cal.k = {0.004, -0.001, 0.0, 0.0};
        const CameraModel gt_cam = CameraModel::fromMono(gt_cal);

        Calibration init_cal = gt_cal;
        init_cal.fx = init_cal.fy = 1320.0; // +65% too long (typical 0.60*diag default on wide action cam)
        init_cal.k = {0.0, 0.0, 0.0, 0.0};
        init_cal.model = Calibration::Model::Pinhole;
        init_cal.source = "Automatic pinhole estimate";
        CameraModel refined_cam = CameraModel::fromMono(init_cal);

        std::mt19937 rng(2026 + n_poses);
        std::uniform_real_distribution<double> u_xy(-4.5, 4.5);
        std::uniform_real_distribution<double> u_y(-2.0, 3.0);
        std::normal_distribution<double> px_noise(0.0, 0.25);

        std::vector<BaPose> poses(n_poses);
        for (int i = 0; i < n_poses; ++i) {
            const double ang = 1.6 * M_PI * double(i) / double(n_poses - 1);
            const double rad = 5.2 + 0.25 * std::sin(2.0 * ang);
            const Eigen::Vector3d c(rad * std::cos(ang), 0.15 * std::sin(3.0 * ang), rad * std::sin(ang));
            // Look roughly inward toward the origin with mild pitch variation.
            const Eigen::Vector3d z_axis = (-c + Eigen::Vector3d(0.0, 0.3, 0.0)).normalized();
            const Eigen::Vector3d up_ref(0.0, -1.0, 0.0);
            const Eigen::Vector3d x_axis = up_ref.cross(z_axis).normalized();
            const Eigen::Vector3d y_axis = z_axis.cross(x_axis).normalized();
            Eigen::Matrix3d R_cw;
            R_cw.row(0) = x_axis.transpose();
            R_cw.row(1) = y_axis.transpose();
            R_cw.row(2) = z_axis.transpose();
            poses[i].kf_id = uint32_t(i + 1);
            poses[i].pose_cw = {R_cw, -R_cw * c};
            poses[i].fixed = (i == 0); // Only pose 0 fixed; scale locked via 1-DOF BaDistPrior!
        }

        constexpr int kPts = 260;
        std::vector<BaPoint> pts(kPts);
        std::vector<BaEdge> edges;
        for (int j = 0; j < kPts; ++j) {
            pts[j].lm_id = uint32_t(j + 1);
            pts[j].pos = Eigen::Vector3d(u_xy(rng) * 0.55, u_y(rng), u_xy(rng) * 0.55);
            for (int i = 0; i < n_poses; ++i) {
                Eigen::Vector2d uv;
                if (!gt_cam.projectRig(0, poses[i].pose_cw * pts[j].pos, uv, true, 16.0))
                    continue;
                BaEdge e;
                e.pose_idx = i;
                e.point_idx = j;
                e.pixel = uv + Eigen::Vector2d(px_noise(rng), px_noise(rng));
                // Inject 8% radially-outward biased outliers (mimicking wrong-f tracking tracks).
                if ((i * 31 + j * 17) % 13 == 0) {
                    const Eigen::Vector2d radial = uv - Eigen::Vector2d(960.0, 540.0);
                    e.pixel += 0.06 * radial;
                }
                edges.push_back(e);
            }
        }
        ASSERT_GT(edges.size(), 1500u);

        const double target_d = (poses[2].pose_cw.center() - poses[0].pose_cw.center()).norm();
        ASSERT_GT(target_d, 0.2);

        // Perturb all non-fixed poses (including pose 2's rotation!) and 3D points.
        std::normal_distribution<double> t_pert(0.0, 0.08);
        std::normal_distribution<double> r_pert(0.0, 0.03);
        for (int i = 1; i < n_poses; ++i) {
            Eigen::Matrix<double, 6, 1> xi;
            xi << r_pert(rng), r_pert(rng), r_pert(rng), t_pert(rng), t_pert(rng), t_pert(rng);
            poses[i].pose_cw = expSE3(xi) * poses[i].pose_cw;
        }
        for (auto& pt : pts)
            pt.pos += Eigen::Vector3d(t_pert(rng), t_pert(rng), t_pert(rng));

        const double sigma_d = 0.01 * target_d;
        std::vector<BaDistPrior> dist_priors = {{0, 2, target_d, 1.0 / (sigma_d * sigma_d)}};

        BaOptions opts;
        opts.max_iterations = 45;
        opts.second_pass_iterations = 15;
        opts.reject_outliers = true;
        opts.optimize_mono_intrinsics = true;
        opts.optimize_principal_point = false;
        opts.initial_lambda = 1e-4;
        const BaStats stats = optimizeBundleAdjustment(
            refined_cam, poses, pts, edges, {}, opts, {}, &refined_cam, {}, {}, dist_priors);
        EXPECT_TRUE(stats.applied);
        EXPECT_LE(stats.final_cost, stats.initial_cost);
        EXPECT_NEAR(refined_cam.monoCalibration().fx, gt_cal.fx, 15.0);
        EXPECT_NEAR(refined_cam.monoCalibration().cx, gt_cal.cx, 1e-6);
        EXPECT_NEAR(refined_cam.monoCalibration().cy, gt_cal.cy, 1e-6);
        const double final_d = (poses[2].pose_cw.center() - poses[0].pose_cw.center()).norm();
        EXPECT_NEAR(final_d, target_d, 0.05 * target_d);
    };

    run_case(20); // Dense Schur path (n_var <= 40)
    run_case(48); // Sparse Schur path (n_var > 40)
}

TEST(NativeSlamEngine, MultiClipCameraModelReusesRefinedMonoCalibrationAndSeparatesHeterogeneous) {
    Calibration initial = makePinhole(1920, 1080, 837.1);
    CameraModel model = CameraModel::fromMono(initial);
    ASSERT_EQ(model.monoCameraCount(), 1u);

    // Simulate early global BA refining camera 0's focal length and adding radial distortion.
    Calibration refined = initial;
    refined.model = Calibration::Model::RadialTangential;
    refined.fx = refined.fy = 815.8;
    refined.k = {-0.057, 0.009, 0.0, 0.0};
    model.setMonoCalibration(refined, 0);

    // Clips 1..4 from the same camera model start with the unrefined initial calibration;
    // CameraModel must recognize they match mono_initial_cameras_[0] and reuse camera 0.
    EXPECT_EQ(model.addMonoCalibration(initial), 0u);
    EXPECT_EQ(model.addMonoCalibration(refined), 0u);
    EXPECT_EQ(model.monoCameraCount(), 1u);
    EXPECT_NEAR(model.monoCalibration(0).fx, 815.8, 1e-6);

    // A genuinely different camera (different resolution or intrinsics) gets its own camera index.
    Calibration other = makePinhole(1280, 720, 620.0);
    EXPECT_EQ(model.addMonoCalibration(other), 1u);
    EXPECT_EQ(model.monoCameraCount(), 2u);
    EXPECT_EQ(model.addMonoCalibration(other), 1u);
    EXPECT_EQ(model.monoCameraCount(), 2u);
    EXPECT_NEAR(model.monoCalibration(0).fx, 815.8, 1e-6);
    EXPECT_NEAR(model.monoCalibration(1).fx, 620.0, 1e-6);
    EXPECT_EQ(model.width(0), 1920);
    EXPECT_EQ(model.width(1), 1280);
}

TEST(NativeSlamEngine, BeginNewClipResetsContinuityAndPreservesMap) {
    const Calibration cal0 = makePinhole(1280, 720, 900.0);
    const Calibration cal1 = makePinhole(1920, 1080, 1150.0);
    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    std::stop_source stop;
    SlamEngine engine(CameraModel::fromMono(cal0), cfg, stop.get_token());

    // Empty-map clip transition reuses calibration 0 and keeps map empty.
    EXPECT_EQ(engine.beginNewClip(1, &cal0), 0u);
    EXPECT_EQ(engine.map().numKeyframes(), 0u);

    // Populate a keyframe and landmark belonging to clip 0.
    uint32_t kf_id = 0;
    {
        std::unique_lock lk(engine.map().mutex);
        auto kf = std::make_shared<Keyframe>();
        kf->clip_id = 0;
        kf->mono_camera_index = 0;
        kf->timestamp = 1.0;
        kf->pose_cw = SE3{};
        auto added_kf = engine.map().addKeyframe(std::move(kf));
        kf_id = added_kf->id;
        (void)engine.map().createLandmark(Eigen::Vector3d(0.0, 0.0, 3.0), kf_id, {0.5f, 0.5f, 0.5f});
    }

    // Transition to clip 2 with a distinct camera calibration: map must be preserved and cam index 1 registered.
    EXPECT_EQ(engine.beginNewClip(2, &cal1), 1u);
    EXPECT_EQ(engine.camera().monoCameraCount(), 2u);
    EXPECT_EQ(engine.map().numKeyframes(), 1u);
    EXPECT_EQ(engine.map().numLandmarks(), 1u);
    ASSERT_NE(engine.map().getKeyframe(kf_id), nullptr);
    EXPECT_EQ(engine.map().getKeyframe(kf_id)->clip_id, 0u);

    // CaptureMotion::resetForClip clears previous clip's anchor & resets qualification for the new clip.
    CaptureMotion cm(/*enabled=*/true, nullptr, nullptr);
    const glm::dquat q0(1.0, 0.0, 0.0, 0.0);
    const auto f0 = cm.frame(0.0, q0, std::nullopt, false, false);
    cm.observe(f0, Eigen::Matrix3d::Identity(), true);
    cm.resetForClip(10.0);
    EXPECT_FALSE(cm.diagnostics().value("rotation_qualified", true));
    const auto f1 = cm.frame(10.5, q0, std::nullopt, false, false);
    EXPECT_FALSE(f1.rotation_enabled);
}
