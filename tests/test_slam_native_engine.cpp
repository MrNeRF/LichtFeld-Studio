/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "bounded_image_writer.hpp"
#include "calibration.hpp"
#include "capture_motion.hpp"
#include "colmap_export.hpp"
#include "cuda/depth_fusion.cuh"
#include "cuda/klt_se2.cuh"
#include "cuda/video_preprocess.cuh"
#include "depth.hpp"
#include "engine/camera_model.hpp"
#include "engine/geometry.hpp"
#include "engine/imu.hpp"
#include "engine/map.hpp"
#include "engine/optimizer.hpp"
#include "engine/place_db.hpp"
#include "engine/slam_engine.hpp"
#include "gpmf_metadata.hpp"
#include "gpu_service.hpp"
#include "image_sequence.hpp"
#include "insv_metadata.hpp"
#include "io/formats/colmap.hpp"
#include "io/formats/ply.hpp"
#include "io/video/video_encoder.hpp"
#include "motion.hpp"
#include "recording_calibration.hpp"
#include "recording_metadata.hpp"
#include "rig_depth.hpp"
#include "rig_depth_schedule.hpp"
#include "rig_frontend.hpp"
#include "rig_self_calibration.hpp"
#include "rig_video.hpp"
#include "sift_matcher.hpp"
#include "submap_merge.hpp"
#include "vi_mcap.hpp"
#include "video.hpp"
#include <core/nn/models/anycalib.hpp>

#include <algorithm>
#include <core/camera.hpp>
#include <core/event_bridge/localization_manager.hpp>
#include <core/exif.hpp>
#include <core/image_io.hpp>
#include <core/native_fs.hpp>
#include <core/slam_capture_path.hpp>
#include <core/uuid.hpp>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <slam/capture_mask.hpp>
#include <slam/capture_source.hpp>
#include <slam/recording_playback.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <atomic>
#include <cmath>
#include <cstring>
#include <numbers>
#include <random>
#include <thread>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
}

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

    // Each rotation is paired with both translation signs. Check both errors on the same pose.
    constexpr double tolerance = 1e-6;
    for (const auto& E : candidates) {
        for (const auto& pose : decomposeEssential(E)) {
            const double re = logSO3(pose.R * R_gt.transpose()).norm();
            const double de = std::acos(std::clamp(pose.t.normalized().dot(t_gt), -1.0, 1.0));
            if (re < tolerance && de < tolerance)
                return;
        }
    }
    FAIL() << "No candidate recovered both rotation and translation direction within " << tolerance << " radians";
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
        const double th = (2.0 * std::numbers::pi * i) / N;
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
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);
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

namespace {
    struct TempDirGuard {
        std::filesystem::path dir;
        ~TempDirGuard() {
            std::error_code ec;
            if (!dir.empty())
                lfs::core::native_fs::remove_all(dir, ec);
        }
    };
} // namespace

TEST(ImageSequenceAndMasks, DualSequenceDiscoveryAndStaticMaskReuse) {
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

    const auto calibration = base / "swapped.rig.json";
    const auto lens_calibration = nlohmann::json{
        {"model", "ThetaPolynomial4"},
        {"width", W},
        {"height", H},
        {"theta_polynomial4", {0.0, 0.0, 0.0, 0.0}},
        {"theta_max", 1.8},
        {"camera_matrix", {{90., 0., W / 2.}, {0., 90., H / 2.}, {0., 0., 1.}}}};
    nlohmann::json cameras = nlohmann::json::array();
    for (const int lens : {0, 1}) {
        cameras.push_back({{"profile_id", "inline"}, {"stream_index", 1 - lens}, {"lens_calibration", lens_calibration}, {"sensor_from_rig_rotation", {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}}, {"sensor_from_rig_translation", {-0.06 * lens, 0., 0.}}});
    }
    {
        std::ofstream file(lfs::core::native_fs::native_path(calibration));
        file << nlohmann::json{{"schema", "lichtfeld-rig-v1"}, {"provenance", "synthetic fixture"}, {"cameras", cameras}};
    }
    const auto rig = loadRecordingRigConfiguration(meta, calibration, W);
    const auto indices = recordingRigTrackIndices(
        meta, {rig.cameras[0].video_stream_index, rig.cameras[1].video_stream_index});
    EXPECT_EQ(indices, (std::array<size_t, 2>{1, 0}));
    RigVideoOptions swapped_inputs = ropts;
    configureRecordingRigInputs(swapped_inputs, meta, base, indices);
    EXPECT_EQ(swapped_inputs.cameras[0].video_stream_index, 1);
    EXPECT_EQ(swapped_inputs.cameras[1].video_stream_index, 0);
    RigVideo swapped_reader(swapped_inputs);
    RigVideoFrame swapped_pair;
    ASSERT_TRUE(swapped_reader.next(swapped_pair, 0.0));
    EXPECT_EQ(swapped_pair.cameras[0].source_image_path, f0.cameras[1].source_image_path);
    EXPECT_EQ(swapped_pair.cameras[1].source_image_path, f0.cameras[0].source_image_path);
}

TEST(SlamImageWriter, PropagatesEncoderFailureAfterJoiningWorkers) {
    lfs::slam::BoundedImageWriter writer(2, 1);
    auto rgb = lfs::core::Tensor::zeros({8, 8, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    writer.push("unsupported-image.invalid", rgb);
    writer.finish();

    EXPECT_THROW(writer.rethrowIfError(), std::runtime_error);
    EXPECT_THROW(writer.push("subsequent-image.invalid", rgb), std::runtime_error);
}

TEST(RigVideo, PanoramaTimelineAndNativeExtractionKeepSourceFrameIdentity) {
    // FFmpeg nullsrc with geq luminance 16+mod(N*71,220), 128x64 H.264. Fragmented MP4: 30 fps, 12 frames,
    // -bf 2 -g 6 -movflags +empty_moov+frag_keyframe. MKV: 25 fps, 12 frames,
    // -output_ts_offset 2. Compare independently decoded frame bytes, not just timestamps.
    const auto fixtures = std::filesystem::path(__FILE__).parent_path() / "fixtures";
    for (const auto* name : {"panorama-fragmented.mp4", "panorama-offset.mkv"}) {
        SCOPED_TRACE(name);
        const auto path = fixtures / name;
        const auto source = CaptureSource::openEquirectangular(path);
        const auto metadata = readRecordingMetadata(path, CameraVendor::Auto, {}, std::nullopt, true);
        std::stop_source cancelled;
        cancelled.request_stop();
        EXPECT_THROW((void)resolveClipTimeline(metadata.report, {path}, 30.0, cancelled.get_token()), std::runtime_error);
        VideoOptions options;
        options.decoder = VideoDecoder::Software;
        options.use_demux_timeline = true;
        options.causal_replay = true;
        Video causal(path, 0, {}, options);
        options.causal_replay = false;
        Video offline(path, 0, {}, options);
        const auto& times = source->frameTimes();
        ASSERT_EQ(times.size(), 12u);
        EXPECT_GE(source->duration(), times.back());
        std::vector<NativeFrameRequest> requests;
        std::vector<lfs::core::Tensor> expected;
        for (size_t i = 0; i < times.size(); ++i) {
            VideoFrame a, b;
            ASSERT_TRUE(causal.next(a, 0.0));
            ASSERT_TRUE(offline.next(b, 0.0));
            ASSERT_EQ(a.source_pts, b.source_pts);
            EXPECT_NEAR(a.timestamp, times[i], 1e-6);
            EXPECT_NEAR(b.timestamp, times[i], 1e-6);
            requests.push_back({i, times[i], a.source_pts, true});
            expected.push_back(b.rgb.cpu().contiguous().clone());
        }
        // An intentionally wrong timestamp must not override a known exact PTS.
        auto exact = requests[6];
        exact.timestamp = times[0];
        size_t emitted = 0;
        extractNativeVideoFrames(path, std::nullopt, VideoColorMatrix::SoftwareDefault, {exact},
                                 [&](uint64_t id, const lfs::core::Tensor& frame) {
                                     ASSERT_EQ(id, 6u);
                                     ASSERT_EQ(frame.shape(), expected[6].shape());
                                     // The native extractor can select NVDEC, so compare a tolerant
                                     // image error against the sequential software reference.
                                     const auto* actual = frame.ptr<uint8_t>();
                                     const auto* reference = expected[6].ptr<uint8_t>();
                                     double error = 0.0;
                                     for (size_t i = 0; i < frame.numel(); ++i)
                                         error += std::abs(int(actual[i]) - int(reference[i]));
                                     EXPECT_LT(error / frame.numel(), 5.0);
                                     ++emitted;
                                 });
        EXPECT_EQ(emitted, 1u);

        RecordingPlayback playback;
        const auto wait_for = [&](const auto& pending) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            auto snapshot = playback.snapshot();
            while (pending(*snapshot) && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                snapshot = playback.snapshot();
            }
            return snapshot;
        };
        playback.open(path, CameraVendor::Auto, 128, false, std::nullopt, true);
        const auto opened = wait_for([](const auto& snapshot) { return snapshot.loading; });
        ASSERT_FALSE(opened->loading);
        ASSERT_TRUE(opened->error.empty()) << opened->error;
        playback.seek(times[6]);
        const auto preview = wait_for([&](const auto& snapshot) { return snapshot.revision == opened->revision; });
        ASSERT_TRUE(preview->error.empty()) << preview->error;
        EXPECT_EQ(preview->source_pts[0], exact.source_pts);
        EXPECT_NEAR(preview->timestamp, times[6], 1e-6);
    }
}

TEST(RigVideo, PanoramaOpenGopSeekMatchesSequentialPresentationOrder) {
    // FFmpeg testsrc2, 160x80 at 30 fps, 150 HEVC frames; x265 keyint=30,
    // min-keyint=30, scenecut=0, bframes=4, open-gop=1.
    const auto path = std::filesystem::path(__FILE__).parent_path() / "fixtures" / "panorama-open-gop.mp4";
    VideoOptions options;
    options.decoder = VideoDecoder::Software;
    options.use_demux_timeline = true;
    Video sequential(path, 0, {}, options);
    Video seeking(path, 0, {}, options);
    VideoFrame reference;
    std::vector<int64_t> presentation_pts;
    size_t visited = 0;
    while (sequential.next(reference, 0.0)) {
        SCOPED_TRACE(reference.timestamp);
        seeking.seekForTarget(std::numeric_limits<double>::infinity(), reference.timestamp);
        VideoFrame actual;
        ASSERT_TRUE(seeking.next(actual, reference.timestamp));
        EXPECT_EQ(actual.source_pts, reference.source_pts);
        presentation_pts.push_back(reference.source_pts);
        ++visited;
    }
    ASSERT_EQ(visited, 150u);

    const auto source = CaptureSource::openEquirectangular(path);
    const auto& times = source->frameTimes();
    ASSERT_EQ(times.size(), presentation_pts.size());
    RecordingPlayback playback;
    playback.open(path, CameraVendor::Auto, 160, false, std::nullopt, true);
    const auto open_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    auto preview = playback.snapshot();
    while (preview->loading && std::chrono::steady_clock::now() < open_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        preview = playback.snapshot();
    }
    ASSERT_FALSE(preview->loading);
    ASSERT_TRUE(preview->error.empty()) << preview->error;
    // Alternate across the one-second GOP boundary to force backward seeks
    // to the leading pictures rather than decoding forward from the last frame.
    for (const size_t index : {32u, 26u, 33u, 27u, 34u, 28u, 35u, 29u}) {
        SCOPED_TRACE(index);
        const auto revision = preview->revision;
        playback.seek(times[index]);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while ((preview->revision == revision || playback.hasPendingSeek(preview->revision)) &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            preview = playback.snapshot();
        }
        ASSERT_NE(preview->revision, revision);
        ASSERT_TRUE(preview->error.empty()) << preview->error;
        EXPECT_EQ(preview->source_pts[0], presentation_pts[index]);
    }
}

TEST(RigVideo, PanoramaLowRateOpenGopSeekKeepsLeadingPictures) {
    // testsrc2 at 12 FPS, x265 open GOP with keyint=12, bframes=4, b-adapt=0.
    // The first CRA's DTS precedes its leading picture's PTS by two frames.
    const auto path = std::filesystem::path(__FILE__).parent_path() / "fixtures" / "panorama-open-gop-12fps.mp4";
    VideoOptions options;
    options.decoder = VideoDecoder::Software;
    options.use_demux_timeline = true;
    Video sequential(path, 0, {}, options);
    Video seeking(path, 0, {}, options);
    VideoFrame reference;
    size_t visited = 0;
    while (sequential.next(reference, 0.0)) {
        SCOPED_TRACE(reference.timestamp);
        seeking.seekForTarget(std::numeric_limits<double>::infinity(), reference.timestamp);
        VideoFrame actual;
        ASSERT_TRUE(seeking.next(actual, reference.timestamp - 1e-6));
        EXPECT_EQ(actual.source_pts, reference.source_pts);
        ++visited;
    }
    EXPECT_EQ(visited, 60u);
}

TEST(RigVideo, PanoramaUnindexedHevcKeepsDecodingOnForwardJump) {
    // The 12 FPS open-GOP fixture remuxed into MPEG-TS without an MP4 index.
    const auto path = std::filesystem::path(__FILE__).parent_path() / "fixtures" / "panorama-open-gop-unindexed.ts";
    VideoOptions options;
    options.decoder = VideoDecoder::Software;
    options.use_demux_timeline = true;
    Video sequential(path, 0, {}, options);
    Video seeking(path, 0, {}, options);
    VideoFrame first, reference, actual;
    ASSERT_TRUE(sequential.next(first, 0.0));
    const double target = first.timestamp + 4.0;
    ASSERT_TRUE(sequential.next(reference, target - 1e-6));

    EXPECT_FALSE(seeking.seekForTarget(-1.0, target));
    ASSERT_TRUE(seeking.next(actual, 0.0));
    ASSERT_EQ(actual.source_pts, first.source_pts);
    EXPECT_FALSE(seeking.seekForTarget(actual.timestamp, target));
    ASSERT_TRUE(seeking.next(actual, target - 1e-6));
    EXPECT_EQ(actual.source_pts, reference.source_pts);

    EXPECT_TRUE(seeking.seekForTarget(actual.timestamp, first.timestamp));
    ASSERT_TRUE(seeking.next(actual, first.timestamp - 1e-6));
    EXPECT_EQ(actual.source_pts, first.source_pts);

    seeking.seekForTarget(actual.timestamp, target);
    ASSERT_TRUE(seeking.next(actual, target - 1e-6));
    EXPECT_EQ(actual.source_pts, reference.source_pts);
    const auto expected_rgb = reference.rgb.cpu().contiguous();
    const auto actual_rgb = actual.rgb.cpu().contiguous();
    ASSERT_EQ(actual_rgb.shape(), expected_rgb.shape());
    EXPECT_EQ(std::memcmp(actual_rgb.ptr<uint8_t>(), expected_rgb.ptr<uint8_t>(), expected_rgb.numel()), 0);
}

TEST(RigVideo, PanoramaOpenGopSessionStartsAtSelectedLeadingPicture) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required by SLAM";

    const auto path = std::filesystem::path(__FILE__).parent_path() / "fixtures" / "panorama-open-gop-12fps.mp4";
    const auto capture = CaptureSource::openEquirectangular(path);
    const auto& times = capture->frameTimes();
    ASSERT_GT(times.size(), 12u);
    Options opts;
    opts.video = path;
    opts.capture_source = capture;
    opts.assume_equirectangular = true;
    opts.processing_width = 640;
    opts.target_fps = 12.0;
    opts.decoder = "software";
    opts.realtime = false;
    opts.no_dense = true;
    opts.range.excluded_spans = {{0.0, (times[10] + times[11]) / 2.0}};
    opts.range.out_time = (times[11] + times[12]) / 2.0;
    ASSERT_EQ(capture->selectFrames(opts.range), (std::vector<size_t>{11}));

    Session session;
    session.start(opts);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    auto state = session.snapshot();
    while (state->running && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        state = session.snapshot();
    }
    session.stop();
    ASSERT_EQ(state->phase, SlamPhase::Finished) << state->error;
    EXPECT_EQ(state->frames, 1u);
    EXPECT_NEAR(state->timestamp, times[11], 1e-6);
    EXPECT_NEAR(state->progress_start_time, times[11], 1e-6);
}

TEST(RigVideo, PanoramaVfrPreservesFrameSelectionAtExclusionBoundary) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required by SLAM";
    // Generated from FFmpeg testsrc2 (320x160 at 60 fps), four frames with
    // setpts=if(eq(N,3),18,N), passthrough timestamps, H.264 with no B frames.
    const auto path = std::filesystem::path(__FILE__).parent_path() / "fixtures" / "panorama-vfr.mp4";
    const auto capture = CaptureSource::openEquirectangular(path);
    const auto& times = capture->frameTimes();
    ASSERT_EQ(times.size(), 4u);
    EXPECT_NEAR(times[0], 0.0, 1e-6);
    EXPECT_NEAR(times[1], 1.0 / 60.0, 1e-6);
    EXPECT_NEAR(times[2], 2.0 / 60.0, 1e-6);
    EXPECT_NEAR(times[3], 0.3, 1e-6);

    Options opts;
    opts.video = path;
    opts.assume_equirectangular = true;
    opts.processing_width = 640;
    opts.target_fps = 60.0;
    opts.realtime = false;
    opts.no_dense = true;
    Session session;
    const auto run = [&] {
        session.start(opts);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        auto state = session.snapshot();
        while (state->running && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            state = session.snapshot();
        }
        session.stop();
        return state;
    };
    const auto all = run();
    ASSERT_EQ(all->phase, SlamPhase::Finished) << all->error;
    EXPECT_EQ(all->frames, 4u);

    opts.capture_source = capture;
    opts.range.clip_density = {{0, lfs::io::CaptureDensityMode::EveryNth}};
    opts.range.clip_density_param = {{0, 2.0}};
    ASSERT_EQ(capture->selectFrames(opts.range), (std::vector<size_t>{0, 2}));
    const auto sampled = run();
    ASSERT_EQ(sampled->phase, SlamPhase::Finished) << sampled->error;
    EXPECT_EQ(sampled->frames, 2u);
    opts.range.clip_density.clear();
    opts.range.clip_density_param.clear();
    opts.range.in_time = times[2];
    opts.range.out_time = times[2] + 0.004;
    opts.range.excluded_spans = {{times[2] + 0.0005, times[2] + 0.002}};
    ASSERT_EQ(capture->selectFrames(opts.range), (std::vector<size_t>{2}));
    const auto subset = run();
    ASSERT_EQ(subset->phase, SlamPhase::Finished) << subset->error;
    EXPECT_EQ(subset->frames, 1u);
    EXPECT_NEAR(subset->timestamp, times[2], 1e-6);
}

TEST(RigVideo, PackedMp4DecodesAndSeeksBothLensesTogether) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required by VideoEncoder";
    constexpr int lens_size = 32;
    const auto root = lfs::core::native_fs::temp_directory_path() /
                      ("lfs_packed_rig_" + lfs::core::generate_uuid_v4().to_string());
    lfs::core::native_fs::create_directories(root);
    struct RootCleanup {
        std::filesystem::path dir;
        ~RootCleanup() {
            std::error_code ec;
            lfs::core::native_fs::remove_all(dir, ec);
        }
    } cleanup{root};
    for (const auto [horizontal, spherical] : {std::pair{true, false}, std::pair{false, false}, std::pair{true, true}}) {
        const auto path = root / (spherical ? "spherical.mp4" : horizontal ? "horizontal.mp4"
                                                                           : "vertical.mp4");
        const int width = horizontal ? 2 * lens_size : lens_size;
        const int height = horizontal ? lens_size : 2 * lens_size;
        lfs::io::video::VideoEncoder encoder;
        const auto opened = encoder.open(path, {.preset = lfs::io::video::VideoPreset::CUSTOM,
                                                .width = width,
                                                .height = height,
                                                .framerate = 4,
                                                .spherical_video = spherical});
        ASSERT_TRUE(opened) << opened.error();
        std::vector<float> image(size_t(width) * height * 3);
        for (const int step : {0, 40, 80}) {
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const float level = float(((horizontal ? x : y) < lens_size ? 24 : 142) + step) / 255.0f;
                    std::fill_n(image.data() + (y * width + x) * 3, 3, level);
                }
            }
            const auto rgb = lfs::core::Tensor::from_vector(
                image, {size_t(height), size_t(width), 3}, lfs::core::Device::CUDA);
            const auto written = encoder.writeFrameGpu(rgb.ptr<float>(), width, height);
            ASSERT_TRUE(written) << written.error();
        }
        const auto closed = encoder.close();
        ASSERT_TRUE(closed) << closed.error();
        if (spherical) {
            // Stitched exports can keep the source camera's trailer.
            {
                std::ofstream trailer(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::app);
                trailer << "8db42d694ccc418790edff439fe026bf";
                ASSERT_TRUE(trailer);
            }
            const auto report = readRecordingMetadata(path, CameraVendor::Auto).report;
            EXPECT_EQ(report.value("spherical_projection", ""), "equirectangular");
            EXPECT_TRUE(report.value("equirectangular_tracking", false));
            const auto manual = readRecordingMetadata(path, CameraVendor::Auto, {}, std::nullopt, true);
            EXPECT_EQ(manual.detected_vendor, CameraVendor::Auto);
            EXPECT_TRUE(manual.report.value("equirectangular_tracking", false));
            const auto capture = CaptureSource::open(path);
            EXPECT_EQ(capture->frameTimes(0), (std::vector<double>{0.0, 0.25, 0.5}));
            size_t emitted = 0;
            EXPECT_THROW(
                extractNativeVideoFrames(path, 0, VideoColorMatrix::SoftwareDefault,
                                         {{0, 0.125, std::numeric_limits<int64_t>::min(), /*exact_timestamp=*/true}},
                                         [&](uint64_t, const lfs::core::Tensor&) { ++emitted; }),
                std::runtime_error);
            EXPECT_EQ(emitted, 0u);
            EXPECT_THROW(readMultiVideoMetadata({root / "horizontal.mp4", path}, CameraVendor::Auto), std::invalid_argument);
            EXPECT_THROW(CaptureSource::open(path, PackedFisheyeSource{PackedFisheyeLayout::SideBySide}),
                         std::invalid_argument);

            Snapshot panorama;
            panorama.equirectangular = true;
            panorama.lens_count = 6;
            panorama.source_video_paths = {path};
            CameraSample face;
            face.id = 1;
            face.video_stream_index = 0;
            face.colmap_model_id = 1;
            face.colmap_width = face.colmap_height = lens_size;
            face.colmap_params = {16., 16., 15.5, 15.5};
            face.source_image_path = root / "face.jpg";
            const auto face_rgb = lfs::core::Tensor::zeros(
                {lens_size, lens_size, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
            lfs::core::save_image_u8(face.source_image_path, face_rgb, 95);
            panorama.cameras.push_back(face);
            face.id = 2;
            face.lens_index = 1;
            face.image_path = face.source_image_path; // Provisional image alone cannot complete the export.
            face.source_image_path.clear();
            panorama.cameras.push_back(face);

            const auto export_dir = root / "incomplete-panorama";
            const auto cache_dir = root / "incomplete-panorama-cache";
            EXPECT_THROW(exportColmapDataset(panorama, export_dir), std::runtime_error);
            EXPECT_THROW((void)buildLoadedSceneFromSnapshot(panorama, cache_dir), std::runtime_error);
            EXPECT_FALSE(lfs::core::native_fs::exists(export_dir));
            EXPECT_FALSE(lfs::core::native_fs::exists(cache_dir));
            continue;
        }
        EXPECT_FALSE(readRecordingMetadata(path, CameraVendor::Auto).report.value("equirectangular_tracking", false));

        RigVideoOptions options;
        options.packed_layout = horizontal ? PackedFisheyeLayout::SideBySide : PackedFisheyeLayout::TopBottom;
        options.reverse_packed_lenses = !horizontal;
        options.processing_width_per_camera = lens_size;
        options.decoding.decoder = VideoDecoder::Software;
        for (auto& camera : options.cameras) {
            camera.path = path;
            camera.video_stream_index = 0;
        }

        RigVideo reader(options);
        RigVideoFrame first, second, sought;
        ASSERT_TRUE(reader.next(first));
        ASSERT_TRUE(reader.next(second));
        EXPECT_EQ(second.pair_skew_ns, 0);
        EXPECT_EQ(second.cameras[0].source_pts, second.cameras[1].source_pts);
        EXPECT_GT(second.cameras[0].source_pts, first.cameras[0].source_pts);
        EXPECT_EQ(reader.diagnostics().cameras[0].converted_frames, 2u);
        EXPECT_EQ(reader.diagnostics().cameras[1].converted_frames, 0u);
        reader.seek(second.timestamp);
        ASSERT_TRUE(reader.next(sought, second.timestamp));
        for (int lens = 0; lens < 2; ++lens) {
            const auto rgb = second.cameras[lens].rgb.cpu();
            EXPECT_EQ(rgb.size(0), lens_size);
            EXPECT_EQ(rgb.size(1), lens_size);
            EXPECT_NEAR(rgb.ptr<uint8_t>()[0], (lens == 0) == horizontal ? 64 : 182, 8);
            EXPECT_EQ(sought.cameras[lens].source_pts, second.cameras[lens].source_pts);
            EXPECT_EQ(sought.cameras[lens].rgb.cpu().ptr<uint8_t>()[0], rgb.ptr<uint8_t>()[0]);
        }

        RigVideoFrame last;
        ASSERT_TRUE(reader.next(last));
        EXPECT_GT(last.timestamp, sought.timestamp);
        EXPECT_FALSE(reader.next(last));
        EXPECT_TRUE(reader.diagnostics().finished);
        reader.seek(0.0);
        ASSERT_TRUE(reader.next(sought));
        EXPECT_EQ(sought.cameras[0].source_pts, first.cameras[0].source_pts);

        std::array<int, 3> samples{-1, -1, -1};
        const auto record_sample = [&](const uint64_t id, const lfs::core::Tensor& frame) {
            EXPECT_EQ(frame.size(0), height);
            EXPECT_EQ(frame.size(1), width);
            samples.at(id) = frame.ptr<uint8_t>()[0];
        };
        extractNativeVideoFrames(path, 0, VideoColorMatrix::SoftwareDefault,
                                 {{0, first.timestamp, first.cameras[0].source_pts},
                                  {1, first.timestamp, first.cameras[0].source_pts},
                                  {2, second.timestamp, second.cameras[0].source_pts}},
                                 record_sample, {}, true);
        EXPECT_GE(samples[0], 0);
        EXPECT_EQ(samples[0], samples[1]);
        EXPECT_GT(samples[2], samples[0]);

        RecordingPlayback playback;
        const auto opened_snapshot = [&] {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            auto snapshot = playback.snapshot();
            while (snapshot->loading && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                snapshot = playback.snapshot();
            }
            return snapshot;
        };
        playback.open(path, CameraVendor::Auto, lens_size);
        const auto flat = opened_snapshot();
        ASSERT_FALSE(flat->loading);
        ASSERT_TRUE(flat->error.empty()) << flat->error;
        ASSERT_EQ(flat->lens_count, 1u);

        playback.open(path, CameraVendor::Auto, lens_size, false,
                      PackedFisheyeSource{*options.packed_layout, options.reverse_packed_lenses});
        const auto packed = opened_snapshot();
        ASSERT_FALSE(packed->loading);
        ASSERT_TRUE(packed->error.empty()) << packed->error;
        ASSERT_EQ(packed->lens_count, 2u);
        EXPECT_EQ(packed->source_pts[0], packed->source_pts[1]);
        for (size_t lens = 0; lens < 2; ++lens) {
            const auto rgb = packed->preview[lens].cpu();
            ASSERT_TRUE(rgb.is_valid());
            EXPECT_EQ(rgb.size(0), lens_size);
            EXPECT_EQ(rgb.size(1), lens_size);
            EXPECT_NEAR(rgb.ptr<uint8_t>()[0], (lens == 0) == horizontal ? 24 : 142, 8);
        }

        const PackedFisheyeSource layout{*options.packed_layout, options.reverse_packed_lenses};
        const auto source = CaptureSource::open(path, layout);
        ASSERT_EQ(source->lensCount(), 2u);
        for (size_t lens = 0; lens < 2; ++lens) {
            const auto view = source->readPreview(lens, 0, lens_size).cpu();
            ASSERT_TRUE(view.is_valid());
            EXPECT_EQ(view.size(0), lens_size);
            EXPECT_EQ(view.size(1), lens_size);
            EXPECT_NEAR(view.ptr<uint8_t>()[0], (lens == 0) == horizontal ? 24 : 142, 8);
        }
        lfs::io::CaptureRange range;
        range.reset(source->duration());
        const auto output = root / (horizontal ? "horizontal-export" : "vertical-export");
        const auto exported = source->exportFrames(range, output, "png");
        EXPECT_EQ(exported.written_frames, 6u);
        for (const int lens : {0, 1}) {
            const auto file = output / std::format("frame_000000_lens{}.png", lens + 1);
            const auto [data, width, height, channels] = lfs::core::load_image(file);
            ASSERT_NE(data, nullptr);
            EXPECT_EQ(width, lens_size);
            EXPECT_EQ(height, lens_size);
            EXPECT_EQ(channels, 3);
            EXPECT_NEAR(data[0], (lens == 0) == horizontal ? 24 : 142, 8);
            lfs::core::free_image(data);
        }

        Options tracking;
        tracking.packed_fisheye = layout;
        tracking.video = root / "missing.mp4";
        Session session;
        EXPECT_THROW(session.start(tracking), std::invalid_argument);
        EXPECT_FALSE(session.snapshot()->running);

        const auto metadata = readRecordingMetadata(path, CameraVendor::Auto, {}, layout);
        EXPECT_TRUE(metadata.report.value("self_calibration_supported", false));
        const auto calibration = root / "packed.rig.json";
        const auto lens_calibration = nlohmann::json{
            {"model", "ThetaPolynomial4"},
            {"width", lens_size},
            {"height", lens_size},
            {"theta_polynomial4", {0.0, 0.0, 0.0, 0.0}},
            {"theta_max", 1.8},
            {"camera_matrix", {{10., 0., 16.}, {0., 10., 16.}, {0., 0., 1.}}}};
        nlohmann::json cameras = nlohmann::json::array();
        for (const int lens : {0, 1}) {
            cameras.push_back({{"profile_id", "inline"}, {"stream_index", 0}, {"lens_calibration", lens_calibration}, {"sensor_from_rig_rotation", {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}}, {"sensor_from_rig_translation", {-0.06 * lens, 0., 0.}}});
        }
        {
            std::ofstream file(lfs::core::native_fs::native_path(calibration));
            file << nlohmann::json{{"schema", "lichtfeld-rig-v1"}, {"provenance", "synthetic fixture"}, {"cameras", cameras}};
        }
        EXPECT_NO_THROW(source->validatePackedCalibration(calibration));
        auto invalid_cameras = cameras;
        invalid_cameras[1]["stream_index"] = 1;
        const auto invalid_calibration = root / "packed-invalid.rig.json";
        {
            std::ofstream file(lfs::core::native_fs::native_path(invalid_calibration));
            file << nlohmann::json{{"schema", "lichtfeld-rig-v1"}, {"provenance", "synthetic fixture"}, {"cameras", invalid_cameras}};
        }
        EXPECT_THROW(source->validatePackedCalibration(invalid_calibration), std::invalid_argument);
        const auto rig = loadRecordingRigConfiguration(metadata, calibration, lens_size);
        EXPECT_EQ(rig.cameras[0].video_stream_index, rig.cameras[1].video_stream_index);
        EXPECT_NEAR(rig.cameras[1].t_sr.x(), -0.06, 1e-8);

        Snapshot state;
        state.lens_count = 2;
        state.packed_fisheye = layout;
        state.source_video_path = path;
        for (const auto* pair : {&first, &second}) {
            for (const unsigned lens : {0, 1}) {
                CameraSample sample;
                sample.id = uint32_t(state.cameras.size());
                sample.pair_index = pair->pair_index;
                sample.timestamp = pair->timestamp;
                sample.source_pts = pair->cameras[lens].source_pts;
                sample.video_stream_index = 0;
                sample.lens_index = lens;
                sample.center = {0.06 * lens, 0., 0.};
                sample.image_width = sample.colmap_width = lens_size;
                sample.image_height = sample.colmap_height = lens_size;
                sample.colmap_model_id = 5;
                sample.colmap_params = {10., 10., 16., 16., 0., 0., 0., 0.};
                state.cameras.push_back(std::move(sample));
            }
        }
        const auto colmap = root / (horizontal ? "horizontal-colmap" : "vertical-colmap");
        exportColmapDataset(state, colmap);
        for (const unsigned pair : {0, 1}) {
            for (const unsigned lens : {0, 1}) {
                const auto image_path = colmap / "images" / std::format("rig_{:012}_lens{}.jpg", pair, lens + 1);
                const auto [data, width, height, channels] = lfs::core::load_image(image_path);
                ASSERT_NE(data, nullptr);
                EXPECT_EQ(width, lens_size);
                EXPECT_EQ(height, lens_size);
                EXPECT_EQ(channels, 3);
                EXPECT_NEAR(data[0], ((lens == 0) == horizontal ? 24 : 142) + 40 * pair, 8);
                lfs::core::free_image(data);
            }
        }

        options.packed_layout = horizontal ? PackedFisheyeLayout::TopBottom : PackedFisheyeLayout::SideBySide;
        EXPECT_THROW((void)RigVideo{options}, std::invalid_argument);
    }
}

TEST(SlamDatasetPlacement, PreservesCamerasPointsNormalsAndSidecarInBothExports) {
    const auto root = lfs::core::native_fs::temp_directory_path() /
                      ("lfs_dataset_placement_" + lfs::core::generate_uuid_v4().to_string());
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ec;
            lfs::core::native_fs::remove_all(path, ec);
        }
    } cleanup{root};
    const auto input = root / "input";
    lfs::core::native_fs::create_directories(input);
    auto rgb = lfs::core::Tensor::empty({24, 32, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::fill_n(rgb.ptr<uint8_t>(), 24 * 32 * 3, 150);
    Snapshot state;
    state.lens_count = 1;
    state.image_width = 32;
    state.image_height = 24;
    state.fx = state.fy = 24.0;
    state.cx = 16.0;
    state.cy = 12.0;
    state.gravity_alignment.rotation = glm::mat3_cast(glm::angleAxis(0.7, glm::dvec3(1, 0, 0)));
    for (unsigned i = 0; i < 2; ++i) {
        CameraSample sample;
        sample.id = i + 1;
        sample.timestamp = i;
        sample.is_slam_keyframe = true;
        sample.image_path = sample.source_image_path = input / ("frame" + std::to_string(i) + ".jpg");
        lfs::core::save_image_u8(sample.image_path, rgb, 90);
        sample.image_width = 32;
        sample.image_height = 24;
        sample.rotation = glm::mat3_cast(glm::angleAxis(0.2 * (i + 1), glm::dvec3(0, 1, 0)));
        sample.center = glm::dvec3(i + 1.0, 2.0, 3.0);
        state.cameras.push_back(sample);
    }
    // LiDAR surfels and their normals, with an independent far-field visual sidecar.
    constexpr size_t count = 1200;
    std::vector<float> positions, normals;
    for (size_t i = 0; i < count; ++i) {
        positions.insert(positions.end(), {float(i % 40) * 0.1f, 1.5f, float(i / 40) * 0.1f + 4.0f});
        normals.insert(normals.end(), {0.0f, -1.0f, 0.0f});
    }
    state.lidar_rmse_m = 0.025;
    state.depth_points = lfs::core::Tensor::from_vector(positions, {count, 3}, lfs::core::Device::CPU);
    state.depth_normals = lfs::core::Tensor::from_vector(normals, {count, 3}, lfs::core::Device::CPU);
    state.depth_colors = lfs::core::Tensor::full({count, 3}, 90, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    state.visual_points = lfs::core::Tensor::from_vector(std::vector<float>{40.0f, 20.0f, 60.0f}, {1, 3}, lfs::core::Device::CPU);

    const auto rotation = glm::mat3_cast(glm::angleAxis(1.2, glm::dvec3(0, 0, 1)));
    const double scale = 1.5;
    const glm::dvec3 translation(5.0, -4.0, 2.0);
    glm::dmat4 placement(rotation * scale);
    placement[3] = glm::dvec4(translation, 1.0);
    const auto expect_vec = [](const glm::dvec3& actual, const glm::dvec3& expected) {
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(actual[i], expected[i], 1e-4);
    };
    const auto world_point = [&](const glm::dvec3& raw) {
        return scale * (rotation * state.outputAlignment() * raw) + translation;
    };
    const auto unplaced = buildLoadedSceneFromSnapshot(state, root / "unplaced");
    const auto staging = root / "persistent";
    lfs::core::native_fs::create_directories(staging);
    const auto placed = buildLoadedSceneFromSnapshot(state, staging, {}, {}, nullptr, {}, true, placement);
    const auto transient = buildLoadedSceneFromSnapshot(state, root / "transient", {}, {}, nullptr, {}, false, placement);
    ASSERT_EQ(placed.point_count, unplaced.point_count);
    ASSERT_EQ(transient.point_count, placed.point_count);
    ASSERT_EQ(placed.camera_count, 2u);
    const auto& scene = std::get<lfs::io::LoadedScene>(placed.load_result.data);
    const auto& transient_scene = std::get<lfs::io::LoadedScene>(transient.load_result.data);
    const auto& original_scene = std::get<lfs::io::LoadedScene>(unplaced.load_result.data);
    const auto expected_normal = rotation * state.outputAlignment() * glm::dvec3(0, -1, 0);
    const auto as_vec = [](const lfs::core::Tensor& tensor) {
        auto value = tensor.cpu().contiguous();
        const float* p = value.ptr<float>();
        return glm::dvec3(p[0], p[1], p[2]);
    };
    for (size_t i = 0; i < scene.cameras.size(); ++i) {
        const auto expected = world_point(state.cameras[i].center);
        expect_vec(as_vec(scene.cameras[i]->cam_position()), expected);
        expect_vec(as_vec(transient_scene.cameras[i]->cam_position()), expected);
        const auto expected_R = glm::transpose(rotation * state.outputAlignment() * state.cameras[i].rotation);
        const auto actual = scene.cameras[i]->R().cpu().contiguous();
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(actual.ptr<float>()[r * 3 + c], expected_R[c][r], 1e-5);
    }
    expect_vec(as_vec(placed.load_result.scene_center), world_point((state.cameras[0].center + state.cameras[1].center) * 0.5));
    const auto original_points = original_scene.point_cloud->means.cpu().contiguous();
    const auto transformed_points = scene.point_cloud->means.cpu().contiguous();
    const auto transformed_normals = scene.point_cloud->normals.cpu().contiguous();
    for (size_t i = 0; i < placed.point_count; ++i) {
        const float* src = original_points.ptr<float>() + 3 * i;
        const float* dst = transformed_points.ptr<float>() + 3 * i;
        const float* normal = transformed_normals.ptr<float>() + 3 * i;
        expect_vec(glm::dvec3(dst[0], dst[1], dst[2]), scale * rotation * glm::dvec3(src[0], src[1], src[2]) + translation);
        expect_vec(glm::dvec3(normal[0], normal[1], normal[2]), expected_normal);
    }
    DatasetExportOptions options;
    options.output_transform = placement;
    const auto disk = root / "disk";
    exportColmapDataset(state, disk, kDefaultColmapExportMaxPoints, {}, nullptr, options);
    for (const auto& dir : {disk, staging}) {
        const auto sparse = dir / "sparse" / "0";
        const auto images = lfs::io::read_colmap_images_binary(sparse / "images.bin");
        ASSERT_TRUE(images.has_value());
        ASSERT_EQ(images->value.size(), 2u);
        for (size_t i = 0; i < 2; ++i) {
            const auto& img = images->value[i];
            const glm::dmat3 R = glm::mat3_cast(glm::dquat(img.qvec[0], img.qvec[1], img.qvec[2], img.qvec[3]));
            expect_vec(-(glm::transpose(R) * glm::dvec3(img.tvec[0], img.tvec[1], img.tvec[2])), world_point(state.cameras[i].center));
            const auto expected_R = glm::transpose(rotation * state.outputAlignment() * state.cameras[i].rotation);
            for (int c = 0; c < 3; ++c)
                expect_vec(R[c], expected_R[c]);
        }
        const auto points = lfs::io::read_colmap_point3D_binary_records(sparse / "points3D.bin");
        ASSERT_TRUE(points.has_value());
        ASSERT_EQ(points->value.size(), placed.point_count);
        for (size_t i = 0; i < placed.point_count; ++i) {
            const auto& xyz = points->value[i].xyz;
            const float* dst = transformed_points.ptr<float>() + 3 * i;
            expect_vec(glm::dvec3(xyz[0], xyz[1], xyz[2]), glm::dvec3(dst[0], dst[1], dst[2]));
        }
        const auto vis = lfs::io::load_ply_point_cloud(sparse / "points3D_visual.ply");
        ASSERT_TRUE(vis.has_value());
        ASSERT_EQ(vis->means.shape()[0], 1u);
        expect_vec(as_vec(vis->means), world_point(glm::dvec3(40, 20, 60)));
    }
    options.binary = false;
    const auto text_export = root / "text";
    exportColmapDataset(state, text_export, kDefaultColmapExportMaxPoints, {}, nullptr, options);
    const auto text_cameras = lfs::io::read_colmap_cameras_and_images_text(text_export);
    ASSERT_TRUE(text_cameras.has_value());
    const auto& text_views = std::get<0>(text_cameras->value);
    ASSERT_EQ(text_views.size(), 2u);
    for (size_t i = 0; i < text_views.size(); ++i)
        expect_vec(as_vec(text_views[i]->cam_position()), world_point(state.cameras[i].center));

    std::array<glm::dmat4, 5> invalid;
    invalid.fill(glm::dmat4(1.0));
    invalid[0][1][1] = 2.0;  // Non-uniform scale.
    invalid[1][0][0] = -1.0; // Reflection.
    invalid[2][1][0] = 0.1;  // Shear.
    invalid[3][3][0] = std::numeric_limits<double>::quiet_NaN();
    invalid[4][0][0] = 0.0; // Degenerate scale.
    const auto rejected = root / "rejected";
    for (const auto& transform : invalid) {
        options.output_transform = transform;
        EXPECT_THROW(exportColmapDataset(state, rejected, kDefaultColmapExportMaxPoints, {}, nullptr, options), std::invalid_argument);
        EXPECT_FALSE(lfs::core::native_fs::exists(rejected));
        EXPECT_THROW((void)buildLoadedSceneFromSnapshot(state, rejected, {}, {}, nullptr, {}, false, transform), std::invalid_argument);
        EXPECT_FALSE(lfs::core::native_fs::exists(rejected));
    }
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
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);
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
        logSO3(problem.cameras[1].R_sr * gt_cams[1].R_sr.transpose()).norm() * 180.0 / std::numbers::pi;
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
        const double ang = 4.0 * std::numbers::pi * u;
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
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);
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
        const double sigma_rad = 3.0 * std::numbers::pi / 180.0;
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
        const double deg = logSO3(poses[i].pose_cw.R * gt_poses[i].R.transpose()).norm() * 180.0 / std::numbers::pi;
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
                                const std::array<float, 4>& q0, const std::array<float, 4>& q1,
                                std::string_view serial = {}) {
        std::string hdr = field_bytes(1, schema) + field_bytes(10, product);
        if (!serial.empty())
            hdr += field_bytes(5, serial);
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
        {1.0f, 0.0f, 0.0f, 0.0f}, {0.9998477f, 0.0f, 0.0f, 0.0174524f},
        std::string_view("UNIT0001SERIAL\0", 15));
    const Calibration cal = calibrationFromDjiPacket(pkt_ac5, 3840, 2880);
    EXPECT_EQ(cal.model, Calibration::Model::Fisheye);
    EXPECT_EQ(cal.device_serial, "UNIT0001SERIAL");
    EXPECT_TRUE(cal.isNominalEmbeddedFisheye());
    EXPECT_NEAR(cal.fx, 1457.07, 1e-2);
    EXPECT_NEAR(cal.fy, 1457.07, 1e-2);
    EXPECT_NEAR(cal.cx, 1920.0, 1e-6);
    EXPECT_NEAR(cal.cy, 1440.0, 1e-6);
    EXPECT_NEAR(cal.k[0], 0.1551, 1e-4);
    EXPECT_NEAR(cal.k[1], 0.1371, 1e-4);
    EXPECT_NEAR(cal.k[2], -0.0939, 1e-4);
    EXPECT_NEAR(cal.k[3], 0.0042, 1e-4);

    // Non-printable serial bytes must be ignored instead of polluting device identity.
    const std::string pkt_bad_serial = make_clip_packet(
        "dvtm_ac204.proto", "DJI OsmoAction5 Pro", 1000000,
        {1.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f},
        std::string_view("BAD\x01SERIAL", 10));
    const Calibration cal_bad_serial = calibrationFromDjiPacket(pkt_bad_serial, 3840, 2880);
    EXPECT_TRUE(cal_bad_serial.device_serial.empty());
    EXPECT_FALSE(cal_bad_serial.isNominalEmbeddedFisheye());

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
        const double ang = 2.0 * std::numbers::pi * i / kN;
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
        const double ang = 0.55 * std::numbers::pi * double(i) / (kPoses - 1) - 0.275 * std::numbers::pi;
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
            const double ang = 1.6 * std::numbers::pi * double(i) / double(n_poses - 1);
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

TEST(NativeSlamEngine, RejectsImpossibleShortChainExtremeScaleDeferredLoopSeed) {
    // Construct an unbroken 14-KF tracked odometry chain (13 hops, 0 seams, dt = 0.5s, shared >= 30)
    // and inject an adversarial descriptor match between kf 1 and kf 14 implying a 12x scale jump
    // and >20 deg rotation jump. enrichSpatialCovisibility's chain-scale and bidirectional checks
    // (plus verifyPoseGraphSanity's nodes >= 30 gate) must reject this false-positive deferred seed
    // without tearing the map.
    const Calibration cal = makePinhole(1280, 720, 900.0);
    const CameraModel model = CameraModel::fromMono(cal);
    EngineConfig cfg;
    cfg.enable_loop_closure = true;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 2.0;
    std::stop_source stop;
    SlamEngine engine(model, cfg, stop.get_token());

    auto make_unique_desc = [](uint32_t seed) {
        QuantizedDesc d{};
        std::mt19937 rng(seed * 2654435761u + 17u);
        std::uniform_real_distribution<float> u(0.05f, 1.0f);
        float tmp[kRootSiftDim];
        float norm_sq = 0.0f;
        for (int i = 0; i < kRootSiftDim; ++i) {
            tmp[i] = u(rng);
            norm_sq += tmp[i] * tmp[i];
        }
        const float inv = 512.0f / std::sqrt(norm_sq);
        for (int i = 0; i < kRootSiftDim; ++i)
            d[i] = uint8_t(std::clamp(int(std::lround(tmp[i] * inv)), 0, 255));
        return d;
    };

    constexpr int kNumKfs = 14;
    std::vector<uint32_t> kf_ids(kNumKfs, 0);
    std::vector<Eigen::Vector3d> true_centers(kNumKfs);
    std::vector<std::shared_ptr<Keyframe>> kfs(kNumKfs);

    {
        std::unique_lock lk(engine.map().mutex);
        for (int i = 0; i < kNumKfs; ++i) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = uint64_t(i + 1);
            kf->clip_id = 0;
            kf->mono_camera_index = 0;
            kf->timestamp = double(i) * 0.5;
            true_centers[i] = Eigen::Vector3d(double(i) * 0.12, 0.0, 0.0);
            kf->pose_cw = SE3{Eigen::Matrix3d::Identity(), -true_centers[i]};
            auto added = engine.map().addKeyframe(std::move(kf));
            kf_ids[i] = added->id;
            kfs[i] = added;
        }

        // Create 40 well-spread shared scene landmarks visible to every consecutive pair
        // (and all visible in kf 0..13) with distinct descriptors.
        std::vector<uint32_t> shared_lms;
        std::vector<QuantizedDesc> shared_descs;
        for (int idx = 0; idx < 40; ++idx) {
            const int gx = idx % 8;
            const int gy = idx / 8;
            const Eigen::Vector3d pos(-0.4 + 0.35 * double(gx), -0.6 + 0.30 * double(gy), 3.0 + 0.15 * double(idx % 3));
            const auto lm = engine.map().createLandmark(pos, kf_ids[0], {0.5f, 0.5f, 0.5f});
            const auto desc = make_unique_desc(uint32_t(idx + 100));
            lm->descriptor = desc;
            shared_lms.push_back(lm->id);
            shared_descs.push_back(desc);
        }

        // Populate observations across consecutive keyframes so covisibility >= 35 everywhere.
        for (int k = 0; k < kNumKfs; ++k) {
            auto& kf = *kfs[k];
            for (size_t j = 0; j < shared_lms.size(); ++j) {
                const auto lm = engine.map().getLandmark(shared_lms[j]);
                Eigen::Vector2d uv;
                if (!model.projectRig(0, kf.pose_cw * lm->position, uv, true))
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.sensor = 0;
                const uint32_t obs_idx = uint32_t(kf.observations.size());
                kf.observations.push_back(obs);
                kf.descriptors.insert(kf.descriptors.end(), shared_descs[j].begin(), shared_descs[j].end());
                kf.landmark_ids.push_back(0);
                // Keep kf 0 and kf 13 disjoint on shared_lms so kf 13 is a non-covisible enrichment candidate
                // (while intermediate kfs connect 0->1->...->13 seamlessly with >= 35 shared landmarks each).
                if (k == 0 && j < 36) {
                    engine.map().addObservation(kf.id, obs_idx, shared_lms[j]);
                } else if (k > 0 && k < kNumKfs - 1) {
                    engine.map().addObservation(kf.id, obs_idx, shared_lms[j]);
                } else if (k == kNumKfs - 1 && j >= 36) {
                    engine.map().addObservation(kf.id, obs_idx, shared_lms[j]);
                }
            }
        }
        // Add 36 dedicated landmarks between kf 12 and kf 13 so the 12->13 edge has shared >= 36.
        for (int idx = 0; idx < 36; ++idx) {
            const int gx = idx % 6;
            const int gy = idx / 6;
            const Eigen::Vector3d pos(1.1 + 0.22 * double(gx), -0.5 + 0.20 * double(gy), 2.8 + 0.1 * double(idx % 3));
            const auto lm = engine.map().createLandmark(pos, kf_ids[kNumKfs - 2], {0.4f, 0.6f, 0.4f});
            const auto desc = make_unique_desc(uint32_t(idx + 500));
            lm->descriptor = desc;
            for (int k : {kNumKfs - 2, kNumKfs - 1}) {
                auto& kf = *kfs[k];
                Eigen::Vector2d uv;
                if (!model.projectRig(0, kf.pose_cw * pos, uv, true))
                    continue;
                const uint32_t obs_idx = uint32_t(kf.observations.size());
                Observation obs;
                obs.pixel = uv;
                obs.sensor = 0;
                kf.observations.push_back(obs);
                kf.descriptors.insert(kf.descriptors.end(), desc.begin(), desc.end());
                kf.landmark_ids.push_back(0);
                engine.map().addObservation(kf.id, obs_idx, lm->id);
            }
        }

        // Inject 36 adversarial observations into kf 13 with identical descriptors to kf 0's landmarks,
        // projected from a rotated fake pose AND paired with local landmarks at 12x depth in kf 13.
        const Eigen::Matrix3d R_fake = Eigen::AngleAxisd(25.0 * std::numbers::pi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const SE3 fake_pose_cw{R_fake, -(R_fake * Eigen::Vector3d(0.15, 0.05, 0.10))};
        auto& kf_last = *kfs.back();
        for (size_t j = 0; j < 36; ++j) {
            const auto lm0 = engine.map().getLandmark(shared_lms[j]);
            const Eigen::Vector3d p_fake_c = fake_pose_cw * lm0->position;
            Eigen::Vector2d uv_fake;
            if (!model.projectRig(0, p_fake_c, uv_fake, true))
                continue;
            // Create a fake landmark in kf 13 at 12x depth along the exact same viewing ray in kf 13.
            const Eigen::Vector3d p_last_world = kf_last.pose_cw.inverse() * (12.0 * p_fake_c);
            const auto lm_fake = engine.map().createLandmark(p_last_world, kf_last.id, {0.5f, 0.5f, 0.5f});
            lm_fake->descriptor = shared_descs[j];
            const uint32_t obs_idx = uint32_t(kf_last.observations.size());
            Observation obs;
            obs.pixel = uv_fake;
            obs.sensor = 0;
            kf_last.observations.push_back(obs);
            kf_last.descriptors.insert(kf_last.descriptors.end(), shared_descs[j].begin(), shared_descs[j].end());
            kf_last.landmark_ids.push_back(0);
            engine.map().addObservation(kf_last.id, obs_idx, lm_fake->id);
        }

        for (int k = 0; k < kNumKfs; ++k) {
            engine.map().updateCovisibility(kf_ids[k]);
            if (k > 0) {
                kfs[k]->spanning_parent = kf_ids[k - 1];
                kfs[k]->spanning_root = kf_ids[0];
                kfs[k - 1]->spanning_children.insert(kf_ids[k]);
            }
        }
    }

    (void)engine.finish();

    // The impossible 12x scale jump across a 13-hop unbroken odometry chain must be rejected.
    EXPECT_EQ(engine.loopClosures(), 0u);
    {
        std::unique_lock lk(engine.map().mutex);
        const auto kf0 = engine.map().getKeyframe(kf_ids.front());
        const auto kfl = engine.map().getKeyframe(kf_ids.back());
        ASSERT_NE(kf0, nullptr);
        ASSERT_NE(kfl, nullptr);
        EXPECT_TRUE(kf0->loop_edges.empty());
        EXPECT_TRUE(kfl->loop_edges.empty());
        const double dist = (kfl->pose_cw.center() - kf0->pose_cw.center()).norm();
        const double expected_dist = (true_centers.back() - true_centers.front()).norm();
        EXPECT_NEAR(dist, expected_dist, 0.25);
    }
}

TEST(NativeSlamDepthFusion, CarvingTubeRespectsLowClearanceAndSkipsClipJump) {
    // Two orbits around a boulder at origin with ground below and overhead canopy above
    // (making height_valid == true). Clip 1 passes close (clearance ~0.10) to the boulder;
    // clip 2 is farther (clearance ~0.40) on the opposite side, with a teleport jump across the
    // boulder between the last camera of clip 1 and first camera of clip 2.
    std::vector<glm::vec3> cameras;
    // Clip 1: 10 cameras along x in [-0.25, +0.25], z = -0.30, y = 0.0 (close to boulder face at z = -0.20)
    for (int i = 0; i < 10; ++i)
        cameras.emplace_back(-0.25f + 0.055f * float(i), 0.0f, -0.30f);
    // Clip 2: 20 cameras on the opposite side z = +0.60, y = 0.0 (farther clearance ~0.40)
    for (int i = 0; i < 20; ++i)
        cameras.emplace_back(-0.25f + 0.026f * float(i), 0.0f, 0.60f);

    std::vector<float> pts, nrms, cols;
    auto push_pt = [&](float x, float y, float z, float nx, float ny, float nz) {
        pts.insert(pts.end(), {x, y, z});
        nrms.insert(nrms.end(), {nx, ny, nz});
        cols.insert(cols.end(), {0.5f, 0.5f, 0.5f});
    };

    // Dense floor below cameras (y = -0.50, normal +Y) and canopy above (y = +0.50, normal -Y)
    // so height_valid == true with height = 1.0 (height_radius = 0.2 * 1.0 = 0.20).
    for (int ix = -8; ix <= 8; ++ix) {
        for (int iz = -8; iz <= 8; ++iz) {
            push_pt(float(ix) * 0.06f, -0.50f, float(iz) * 0.08f, 0.f, 1.f, 0.f);
            push_pt(float(ix) * 0.06f, 0.50f, float(iz) * 0.08f, 0.f, -1.f, 0.f);
        }
    }
    // Boulder front face at z = -0.20 (0.10 away from clip 1 cameras) with normal facing -Z.
    const size_t boulder_front_begin = pts.size() / 3;
    for (int ix = -6; ix <= 6; ++ix) {
        for (int iy = -4; iy <= 4; ++iy) {
            push_pt(float(ix) * 0.04f, float(iy) * 0.04f, -0.20f, 0.f, 0.f, -1.f);
        }
    }
    const size_t boulder_front_end = pts.size() / 3;

    // Boulder center slab right on the straight-line jump between cameras[9] and cameras[10].
    const glm::vec3 jump_mid = 0.5f * (cameras[9] + cameras[10]);
    const size_t jump_slab_begin = pts.size() / 3;
    for (int ix = -4; ix <= 4; ++ix) {
        for (int iy = -4; iy <= 4; ++iy) {
            push_pt(jump_mid.x + float(ix) * 0.03f, jump_mid.y + float(iy) * 0.03f, jump_mid.z, 0.f, 0.f, 1.f);
        }
    }
    const size_t jump_slab_end = pts.size() / 3;

    // Far surface for clip 2 at z = +0.20 (distance 0.40 from clip 2 cameras).
    for (int ix = -8; ix <= 8; ++ix) {
        for (int iy = -4; iy <= 4; ++iy) {
            push_pt(float(ix) * 0.04f, float(iy) * 0.04f, 0.20f, 0.f, 0.f, 1.f);
        }
    }

    // Floating ghost cluster sitting right on top of camera[0] (distance 0.005).
    for (int k = 0; k < 20; ++k) {
        push_pt(cameras[0].x + 0.002f * float(k % 5), cameras[0].y + 0.002f * float(k / 5),
                cameras[0].z + 0.004f, 0.f, 0.f, -1.f);
    }

    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = false;
    params.tube_height_fraction = 0.2f;
    params.up_hint = {0.f, 1.f, 0.f};

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/3.0f, stop.get_token(), params);

    // Tube radius must be clamped by low_clearance (p10 ~ 0.10 -> cap ~ 0.04), NOT median (~0.40)!
    EXPECT_GT(fused.surface_consolidation.carving_tube_radius, 0.0);
    EXPECT_LT(fused.surface_consolidation.carving_tube_radius, 0.06);

    const auto out_pts = fused.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    const size_t out_n = out_pts.shape()[0];

    // Count surviving points on boulder front face (z ~= -0.20), jump slab, and on-camera ghost.
    size_t survived_front = 0;
    size_t survived_jump = 0;
    size_t survived_ghost = 0;
    for (size_t i = 0; i < out_n; ++i) {
        const glm::vec3 q(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
        if (std::abs(q.z - (-0.20f)) < 0.03f && std::abs(q.y) < 0.25f)
            ++survived_front;
        if (glm::length(q - jump_mid) < 0.15f)
            ++survived_jump;
        if (glm::length(q - cameras[0]) < 0.02f)
            ++survived_ghost;
    }
    EXPECT_GT(survived_front, (boulder_front_end - boulder_front_begin) / 2);
    EXPECT_GT(survived_jump, (jump_slab_end - jump_slab_begin) / 2);
    EXPECT_EQ(survived_ghost, 0u);
}

TEST(DepthFusionConsolidation, CylindricalConsolidationRemovesWideDoubledGhostSheetAndPreservesDoubleSidedWall) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras;
    for (int i = 0; i < 8; ++i)
        cameras.emplace_back(-0.35f + 0.10f * float(i), 0.f, 0.f);

    std::vector<float> pts, nrms, cols;
    auto push_pt = [&](float x, float y, float z, float nx, float ny, float nz, float r = 0.5f) {
        pts.push_back(x);
        pts.push_back(y);
        pts.push_back(z);
        nrms.push_back(nx);
        nrms.push_back(ny);
        nrms.push_back(nz);
        cols.push_back(r);
        cols.push_back(0.5f);
        cols.push_back(0.5f);
    };

    // Real front wall at z = 2.00 facing -Z (normals (0,0,-1)), range r = 2.0.
    constexpr int kGrid = 21;
    for (int iy = -kGrid / 2; iy <= kGrid / 2; ++iy) {
        for (int ix = -kGrid / 2; ix <= kGrid / 2; ++ix) {
            push_pt(float(ix) * 0.025f, float(iy) * 0.025f, 2.00f, 0.f, 0.f, -1.f, 0.2f);
        }
    }
    // Equal-density doubled ghost sheet at z = 2.22 (11% of range behind z = 2.00 — outside old 8% sphere!).
    for (int iy = -kGrid / 2; iy <= kGrid / 2; ++iy) {
        for (int ix = -kGrid / 2; ix <= kGrid / 2; ++ix) {
            push_pt(float(ix) * 0.025f, float(iy) * 0.025f, 2.22f, 0.f, 0.f, -1.f, 0.9f);
        }
    }
    // Real back face of the same thin wall at z = 2.10 facing +Z (opposite normal (0,0,+1)) — MUST survive!
    for (int iy = -kGrid / 2; iy <= kGrid / 2; ++iy) {
        for (int ix = -kGrid / 2; ix <= kGrid / 2; ++ix) {
            push_pt(float(ix) * 0.025f, float(iy) * 0.025f, 2.10f, 0.f, 0.f, 1.f, 0.6f);
        }
    }

    // Build synthetic camera depth views that observe the real front wall at z = 2.00 from close range.
    std::vector<DepthFusionInput> views;
    constexpr int kW = 128, kH = 128;
    std::vector<float> depth_buf(kW * kH, 2.00f);
    auto depth_tensor = lfs::core::Tensor::from_vector(depth_buf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    for (size_t c = 0; c < cameras.size(); ++c) {
        DepthFusionInput v;
        v.depth = depth_tensor;
        v.width = kW;
        v.height = kH;
        v.fx = 120.f;
        v.fy = 120.f;
        v.cx = 63.5f;
        v.cy = 63.5f;
        v.rotation = glm::mat3(1.f);
        v.center = cameras[c];
        v.keyframe_id = uint32_t(c);
        v.timestamp = double(c);
        views.push_back(std::move(v));
    }

    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = true;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params, views);

    const auto out_pts = fused.points.cpu().contiguous();
    const auto out_nrms = fused.normals.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    const float* n = out_nrms.ptr<float>();
    const size_t out_n = out_pts.shape()[0];

    size_t real_front = 0, ghost_back = 0, opposite_face = 0;
    for (size_t i = 0; i < out_n; ++i) {
        const float z = p[3 * i + 2];
        const float nz = n[3 * i + 2];
        if (nz > 0.5f && std::abs(z - 2.10f) < 0.03f)
            ++opposite_face;
        else if (nz < -0.5f && std::abs(z - 2.00f) < 0.04f)
            ++real_front;
        else if (nz < -0.5f && std::abs(z - 2.22f) < 0.04f)
            ++ghost_back;
    }
    const size_t sheet_size = size_t(kGrid) * size_t(kGrid);
    EXPECT_GT(real_front, (sheet_size * 80) / 100);
    EXPECT_GT(opposite_face, (sheet_size * 80) / 100);
    EXPECT_LT(ghost_back, (sheet_size * 15) / 100);
}

TEST(DepthFusionConsolidation, CellSideDoesNotStarveNearSurfacesWithFarBackground) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras = {{0.f, 0.f, 0.f}, {0.3f, 0.f, 0.f}, {0.6f, 0.f, 0.f}};
    std::vector<float> pts, nrms, cols;
    auto push_pt = [&](float x, float y, float z, float nx, float ny, float nz) {
        pts.push_back(x);
        pts.push_back(y);
        pts.push_back(z);
        nrms.push_back(nx);
        nrms.push_back(ny);
        nrms.push_back(nz);
        cols.push_back(0.5f);
        cols.push_back(0.5f);
        cols.push_back(0.5f);
    };

    // Dense near surface at z = 1.00 with symmetric +/- 0.025 (5% peak-to-peak) doubling.
    constexpr int kNear = 25;
    for (int iy = -kNear / 2; iy <= kNear / 2; ++iy) {
        for (int ix = -kNear / 2; ix <= kNear / 2; ++ix) {
            push_pt(float(ix) * 0.015f, float(iy) * 0.015f, 0.975f, 0.f, 0.f, -1.f);
            push_pt(float(ix) * 0.015f, float(iy) * 0.015f, 1.025f, 0.f, 0.f, -1.f);
        }
    }
    // Far-field background wall at z = 12.0 (12x camera range!) — must NOT bloat cell_side and starve near surface.
    for (int iy = -6; iy <= 6; ++iy) {
        for (int ix = -6; ix <= 6; ++ix) {
            push_pt(float(ix) * 0.4f, float(iy) * 0.4f, 12.0f, 0.f, 0.f, -1.f);
        }
    }

    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/1.0f, stop.get_token(), params);

    const auto out_pts = fused.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    const size_t out_n = out_pts.shape()[0];
    std::vector<float> near_z;
    size_t far_kept = 0;
    for (size_t i = 0; i < out_n; ++i) {
        const float z = p[3 * i + 2];
        if (z < 2.0f)
            near_z.push_back(z);
        else if (z > 10.0f)
            ++far_kept;
    }
    ASSERT_GT(near_z.size(), 200u);
    std::sort(near_z.begin(), near_z.end());
    const float iqr = near_z[(near_z.size() * 3) / 4] - near_z[near_z.size() / 4];
    // Original IQR was 0.050 (5%); after tangent-only cylindrical consolidation it must collapse to < 0.010 (1%).
    EXPECT_LT(iqr, 0.010f);
    // Far-field background points must also survive.
    EXPECT_GT(far_kept, 100u);
}

TEST(DepthFusionConsolidation, MultiLevelHashConsolidatesDenseNearAndFarDoubledWalls) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras = {{0.f, 0.f, 0.f}, {0.15f, 0.f, 0.f}, {0.30f, 0.f, 0.f}};
    std::vector<float> pts, nrms, cols;
    auto push_pt = [&](float x, float y, float z, float nx, float ny, float nz, float r, float g, float b) {
        pts.push_back(x);
        pts.push_back(y);
        pts.push_back(z);
        nrms.push_back(nx);
        nrms.push_back(ny);
        nrms.push_back(nz);
        cols.push_back(r);
        cols.push_back(g);
        cols.push_back(b);
    };

    // High-density near foreground subject at z = 0.50 with 10% doubled ghost sheet (z = 0.55)
    // and dense sampling so a coarse single-level cell_side would starve its neighborhood.
    constexpr int kNear = 40;
    for (int iy = -kNear / 2; iy <= kNear / 2; ++iy) {
        for (int ix = -kNear / 2; ix <= kNear / 2; ++ix) {
            push_pt(float(ix) * 0.004f, float(iy) * 0.004f, 0.50f, 0.f, 0.f, -1.f, 0.6f, 0.55f, 0.5f);
            if ((ix + iy) % 2 == 0)
                push_pt(float(ix) * 0.004f, float(iy) * 0.004f, 0.55f, 0.f, 0.f, -1.f, 0.6f, 0.55f, 0.5f);
        }
    }
    // Mid-distance filler to set median around z = 0.80.
    for (int iy = -12; iy <= 12; ++iy) {
        for (int ix = -12; ix <= 12; ++ix) {
            push_pt(float(ix) * 0.04f + 1.5f, float(iy) * 0.04f, 0.80f, 0.f, 0.f, -1.f, 0.4f, 0.5f, 0.4f);
        }
    }
    // Far doubled wall at z = 3.20 (~4x median!) with 10% separation (z = 3.52) — exceeds old 2x-median cell_side cap.
    constexpr int kFar = 22;
    for (int iy = -kFar / 2; iy <= kFar / 2; ++iy) {
        for (int ix = -kFar / 2; ix <= kFar / 2; ++ix) {
            push_pt(float(ix) * 0.06f, float(iy) * 0.06f, 3.20f, 0.f, 0.f, -1.f, 0.75f, 0.72f, 0.68f);
            if ((ix + iy) % 3 == 0)
                push_pt(float(ix) * 0.06f, float(iy) * 0.06f, 3.52f, 0.f, 0.f, -1.f, 0.75f, 0.72f, 0.68f);
        }
    }

    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/1.0f, stop.get_token(), params);

    const auto out_pts = fused.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    const size_t out_n = out_pts.shape()[0];
    size_t near_main = 0, near_ghost = 0, far_main = 0, far_ghost = 0;
    for (size_t i = 0; i < out_n; ++i) {
        const float x = p[3 * i + 0];
        const float z = p[3 * i + 2];
        if (std::abs(x) < 0.2f && z > 0.45f && z < 0.60f) {
            if (std::abs(z - 0.50f) < 0.02f)
                ++near_main;
            else if (std::abs(z - 0.55f) < 0.02f)
                ++near_ghost;
        } else if (z > 2.9f && z < 3.8f) {
            if (std::abs(z - 3.20f) < 0.12f)
                ++far_main;
            else if (std::abs(z - 3.52f) < 0.12f)
                ++far_ghost;
        }
    }
    EXPECT_GT(near_main, 1200u);
    EXPECT_LT(near_ghost, 120u);
    EXPECT_GT(far_main, 350u);
    EXPECT_LT(far_ghost, 40u);
}

TEST(DepthFusionConsolidation, ColorAwareMergeCollapsesSymmetricSameColorAndPreservesDistinctOccluder) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras = {{0.f, 0.f, 0.f}, {0.2f, 0.f, 0.f}};
    std::vector<float> pts, nrms, cols;
    auto push_pt = [&](float x, float y, float z, float r, float g, float b) {
        pts.push_back(x);
        pts.push_back(y);
        pts.push_back(z);
        nrms.push_back(0.f);
        nrms.push_back(0.f);
        nrms.push_back(-1.f);
        cols.push_back(r);
        cols.push_back(g);
        cols.push_back(b);
    };

    // Patch A (left, x ~ -1.0): 50/50 symmetric SAME-COLOR doubled wall separated by 10% (z=1.90 vs z=2.10).
    constexpr int kG = 21;
    for (int iy = -kG / 2; iy <= kG / 2; ++iy) {
        for (int ix = -kG / 2; ix <= kG / 2; ++ix) {
            push_pt(-1.0f + float(ix) * 0.025f, float(iy) * 0.025f, 1.90f, 0.72f, 0.70f, 0.65f);
            push_pt(-1.0f + float(ix) * 0.025f, float(iy) * 0.025f, 2.10f, 0.70f, 0.68f, 0.63f);
        }
    }
    // Patch B (right, x ~ +1.0): 50/50 overlapping DISTINCT-COLOR surfaces separated by 10% (red foreground vs blue wall).
    for (int iy = -kG / 2; iy <= kG / 2; ++iy) {
        for (int ix = -kG / 2; ix <= kG / 2; ++ix) {
            push_pt(1.0f + float(ix) * 0.025f, float(iy) * 0.025f, 1.90f, 0.90f, 0.10f, 0.10f);
            push_pt(1.0f + float(ix) * 0.025f, float(iy) * 0.025f, 2.10f, 0.10f, 0.20f, 0.90f);
        }
    }

    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params);

    const auto out_pts = fused.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    const size_t out_n = out_pts.shape()[0];
    std::vector<float> same_z, diff_z;
    for (size_t i = 0; i < out_n; ++i) {
        if (p[3 * i + 0] < 0.f)
            same_z.push_back(p[3 * i + 2]);
        else
            diff_z.push_back(p[3 * i + 2]);
    }
    ASSERT_GT(same_z.size(), 400u);
    ASSERT_GT(diff_z.size(), 400u);
    std::sort(same_z.begin(), same_z.end());
    std::sort(diff_z.begin(), diff_z.end());
    const float same_iqr = same_z[(same_z.size() * 3) / 4] - same_z[same_z.size() / 4];
    const float diff_iqr = diff_z[(diff_z.size() * 3) / 4] - diff_z[diff_z.size() / 4];
    // Same-color symmetric doubled wall must collapse from 0.20 separation down to < 0.03 IQR.
    EXPECT_LT(same_iqr, 0.03f);
    // Distinct-color foreground/background must stay separated (~0.20 IQR).
    EXPECT_GT(diff_iqr, 0.14f);
}

TEST(DepthFusionConsolidation, SameColorStepKerbSurvivesWithoutFlattening) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras = {{0.f, 0.f, 0.f}, {0.2f, 0.f, 0.f}};
    std::vector<float> pts, nrms, cols;
    // Rotate step edge by 37 deg in XY to test rotation-invariant Fisher overlap separation.
    const float ang = 37.f * 3.14159265f / 180.f;
    const float ca = std::cos(ang), sa = std::sin(ang);
    constexpr int kG = 28;
    for (int iy = -kG / 2; iy <= kG / 2; ++iy) {
        for (int ix = -kG / 2; ix <= kG / 2; ++ix) {
            const float u = float(ix) * 0.015f;
            const float v = float(iy) * 0.015f;
            const float x = ca * u - sa * v;
            const float y = sa * u + ca * v;
            // Disjoint same-color kerb step: u < 0 sits at z = 1.92, u >= 0 sits at z = 2.08 (8% step).
            const float z = u < 0.f ? 1.92f : 2.08f;
            pts.insert(pts.end(), {x, y, z});
            nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
            cols.insert(cols.end(), {0.55f, 0.55f, 0.54f});
        }
    }
    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params);

    const auto out_pts = fused.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    const size_t out_n = out_pts.shape()[0];
    size_t low_kept = 0, high_kept = 0;
    for (size_t i = 0; i < out_n; ++i) {
        const float u = ca * p[3 * i + 0] + sa * p[3 * i + 1];
        const float z = p[3 * i + 2];
        if (u < -0.02f && std::abs(z - 1.92f) < 0.025f)
            ++low_kept;
        else if (u > 0.02f && std::abs(z - 2.08f) < 0.025f)
            ++high_kept;
    }
    EXPECT_GT(low_kept, 280u);
    EXPECT_GT(high_kept, 280u);
}

TEST(DepthFusionConsolidation, SmallSameColorBoxTopSurvivesAboveTable) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras = {{0.f, 0.f, 0.f}, {0.2f, 0.f, 0.f}};
    std::vector<float> pts, nrms, cols;
    // Large same-color tabletop at z = 2.00, with a small same-color box top (< 10% share) at z = 1.84 (8% closer).
    constexpr int kTable = 36;
    for (int iy = -kTable / 2; iy <= kTable / 2; ++iy) {
        for (int ix = -kTable / 2; ix <= kTable / 2; ++ix) {
            const float x = float(ix) * 0.015f;
            const float y = float(iy) * 0.015f;
            const bool on_box = std::abs(x) <= 0.035f && std::abs(y) <= 0.035f;
            pts.insert(pts.end(), {x, y, on_box ? 1.84f : 2.00f});
            nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
            cols.insert(cols.end(), {0.62f, 0.58f, 0.52f});
        }
    }
    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params);

    const auto out_pts = fused.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    const size_t out_n = out_pts.shape()[0];
    size_t box_kept = 0, table_kept = 0;
    for (size_t i = 0; i < out_n; ++i) {
        const float x = p[3 * i + 0], y = p[3 * i + 1], z = p[3 * i + 2];
        if (std::abs(x) <= 0.035f && std::abs(y) <= 0.035f) {
            if (std::abs(z - 1.84f) < 0.03f)
                ++box_kept;
        } else if (std::abs(z - 2.00f) < 0.03f) {
            ++table_kept;
        }
    }
    // Small box top (5x5 = 25 points) must stay at z=1.84 instead of getting dragged down onto the table.
    EXPECT_GE(box_kept, 18u);
    EXPECT_GT(table_kept, 1000u);
}

TEST(DepthFusionConsolidation, Balanced5050SameColorSheetCollapsesWithoutHole) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras = {{0.f, 0.f, 0.f}, {0.2f, 0.f, 0.f}};
    std::vector<float> pts, nrms, cols;
    constexpr int kG = 25;
    for (int iy = -kG / 2; iy <= kG / 2; ++iy) {
        for (int ix = -kG / 2; ix <= kG / 2; ++ix) {
            const float x = float(ix) * 0.02f;
            const float y = float(iy) * 0.02f;
            pts.insert(pts.end(), {x, y, 1.94f});
            nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
            cols.insert(cols.end(), {0.65f, 0.65f, 0.65f});
            pts.insert(pts.end(), {x, y, 2.06f});
            nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
            cols.insert(cols.end(), {0.64f, 0.64f, 0.64f});
        }
    }
    const size_t total = pts.size() / 3; // 1250 points across two 50/50 sheets
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params);

    const auto out_pts = fused.points.cpu().contiguous();
    const size_t out_n = out_pts.shape()[0];
    // Balanced 50/50 sheet must NOT double-drop into a hole in mark_kernel!
    EXPECT_GT(out_n, (total * 85) / 100);
    std::vector<float> zs(out_n);
    for (size_t i = 0; i < out_n; ++i)
        zs[i] = out_pts.ptr<float>()[3 * i + 2];
    std::sort(zs.begin(), zs.end());
    const float iqr = zs[(out_n * 3) / 4] - zs[out_n / 4];
    EXPECT_LT(iqr, 0.025f);
}

TEST(NativeSlamDepthFusion, ContributionCacheIsSceneSpanInvariant) {
    using namespace lfs::slam;
    constexpr int kSize = 96;
    constexpr float kFocal = 120.0f;
    constexpr float kPlaneZ = 3.0f;
    std::vector<DepthFusionInput> views;
    for (int i = 0; i < 3; ++i) {
        auto v = makeSyntheticPlaneFusionView(kSize, kSize, kFocal, glm::vec3(float(i) * 0.25f, 0.0f, 0.0f),
                                              kPlaneZ, uint32_t(i + 1));
        v.contribution_identity = std::make_shared<const int>(i + 1);
        v.input_revision = 1;
        views.push_back(std::move(v));
    }

    DepthFusionAccumulator cached_acc(DepthFusionConsistency{SurfacePolicy::Balanced});
    std::stop_source stop;
    const auto r_small = cached_acc.rebuild(views, /*scene_span=*/1.0f, stop.get_token(), {});
    ASSERT_GT(r_small.output_count, 500);

    // Rebuilding at a 100x different scene_span with the same cached contributions must reuse ALL
    // cached entries and match a fresh cold rebuild at scene_span = 100.0f bit-for-bit in count & points.
    const auto r_reused = cached_acc.rebuild(views, /*scene_span=*/100.0f, stop.get_token(), {});
    EXPECT_EQ(r_reused.reused_source_views, views.size());
    EXPECT_EQ(r_reused.recomputed_source_views, 0u);

    DepthFusionAccumulator cold_acc(DepthFusionConsistency{SurfacePolicy::Balanced});
    const auto r_cold = cold_acc.rebuild(views, /*scene_span=*/100.0f, stop.get_token(), {});
    EXPECT_EQ(r_reused.output_count, r_cold.output_count);
    ASSERT_GT(r_reused.output_count, 100);
    ASSERT_FLOAT_EQ(r_reused.voxel_size, r_cold.voxel_size);
    const auto p_reused = r_reused.points.cpu().contiguous();
    const auto p_cold = r_cold.points.cpu().contiguous();
    ASSERT_EQ(p_reused.shape(), p_cold.shape());
    const size_t np = p_reused.shape()[0];
    double max_hausdorff = 0.0;
    for (size_t i = 0; i < np; ++i) {
        const double ax = p_reused.ptr<float>()[3 * i + 0];
        const double ay = p_reused.ptr<float>()[3 * i + 1];
        const double az = p_reused.ptr<float>()[3 * i + 2];
        double best2 = std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < np; ++j) {
            const double dx = ax - p_cold.ptr<float>()[3 * j + 0];
            const double dy = ay - p_cold.ptr<float>()[3 * j + 1];
            const double dz = az - p_cold.ptr<float>()[3 * j + 2];
            best2 = std::min(best2, dx * dx + dy * dy + dz * dz);
        }
        max_hausdorff = std::max(max_hausdorff, std::sqrt(best2));
    }
    EXPECT_LT(max_hausdorff, 1e-5);
}

TEST(NativeSlamDepthFusion, SeeThroughTieKeepsValidSurfaceWhileStrictMajorityDropsGhost) {
    using namespace lfs::slam;
    constexpr int kSize = 80;
    constexpr float kFocal = 120.0f;
    // View 0 sits at z = 2.0 (the candidate plane).
    // Test A (2-vs-2 tie): 2 supporters agree at z = 2.0, 2 neighbors see through to z = 2.6.
    // Strict majority (see_through > support) must NOT drop view 0's surface!
    std::vector<DepthFusionInput> tie_views;
    tie_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, {0.00f, 0.0f, 0.0f}, 2.0f, 1));
    tie_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, {0.15f, 0.0f, 0.0f}, 2.0f, 2));
    tie_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, {0.30f, 0.0f, 0.0f}, 2.0f, 3));
    tie_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, {-0.15f, 0.0f, 0.0f}, 2.6f, 4));
    tie_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, {-0.30f, 0.0f, 0.0f}, 2.6f, 5));

    DepthFusionAccumulator tie_acc(DepthFusionConsistency{SurfacePolicy::Balanced});
    std::stop_source stop;
    const auto r_tie = tie_acc.rebuild(tie_views, /*scene_span=*/0.6f, stop.get_token(), {});
    const auto p_tie = r_tie.points.cpu().contiguous();
    size_t tie_near = 0;
    for (size_t i = 0; i < p_tie.shape()[0]; ++i)
        if (std::abs(p_tie.ptr<float>()[3 * i + 2] - 2.0f) < 0.05f)
            ++tie_near;
    EXPECT_GT(tie_near, 300u);

    // Test B (3-vs-1 strict majority): only 1 supporter agrees at z = 2.0, while 3 neighbors see cleanly
    // through to z = 2.6. Strict majority must drop the ghost sheet at z = 2.0!
    std::vector<DepthFusionInput> ghost_views;
    ghost_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, {0.00f, 0.0f, 0.0f}, 2.0f, 1));
    ghost_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, {0.15f, 0.0f, 0.0f}, 2.0f, 2));
    ghost_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, {-0.15f, 0.0f, 0.0f}, 2.6f, 3));
    ghost_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, {-0.30f, 0.0f, 0.0f}, 2.6f, 4));
    ghost_views.push_back(makeSyntheticPlaneFusionView(kSize, kSize, kFocal, {0.30f, 0.0f, 0.0f}, 2.6f, 5));

    DepthFusionAccumulator ghost_acc(DepthFusionConsistency{SurfacePolicy::Balanced});
    const auto r_ghost = ghost_acc.rebuild(ghost_views, /*scene_span=*/0.6f, stop.get_token(), {});
    const auto p_ghost = r_ghost.points.cpu().contiguous();
    size_t ghost_near = 0, ghost_far = 0;
    for (size_t i = 0; i < p_ghost.shape()[0]; ++i) {
        const float z = p_ghost.ptr<float>()[3 * i + 2];
        if (std::abs(z - 2.0f) < 0.05f)
            ++ghost_near;
        else if (std::abs(z - 2.6f) < 0.05f)
            ++ghost_far;
    }
    EXPECT_EQ(ghost_near, 0u);
    EXPECT_GT(ghost_far, 300u);
}

TEST(DepthFusionConsolidation, ExposureShiftedSameColorDoubledWallCollapsesWithoutMergingDarkOccluder) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras = {{0.f, 0.f, 0.f}, {0.2f, 0.f, 0.f}};
    std::vector<float> pts, nrms, cols;
    auto push_pt = [&](float x, float y, float z, float r, float g, float b) {
        pts.insert(pts.end(), {x, y, z});
        nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
        cols.insert(cols.end(), {r, g, b});
    };

    // Patch A (left, x ~ -1.0): 40/60 doubled wall with 20% auto-exposure brightness shift
    // (L1 ~ 0.56 > 0.45, chroma_L1 ~ 0.01 < 0.12), separated by 10% (z=1.90 vs z=2.10).
    constexpr int kG = 21;
    for (int iy = -kG / 2; iy <= kG / 2; ++iy) {
        for (int ix = -kG / 2; ix <= kG / 2; ++ix) {
            const float x = -1.0f + float(ix) * 0.025f;
            const float y = float(iy) * 0.025f;
            push_pt(x, y, 1.90f, 0.46f, 0.45f, 0.41f);
            push_pt(x, y, 2.10f, 0.65f, 0.64f, 0.58f);
        }
    }
    // Patch B (right, x ~ +1.0): distinct dark foreground object in front of bright wall (L1 ~ 2.1).
    for (int iy = -kG / 2; iy <= kG / 2; ++iy) {
        for (int ix = -kG / 2; ix <= kG / 2; ++ix) {
            const float x = 1.0f + float(ix) * 0.025f;
            const float y = float(iy) * 0.025f;
            push_pt(x, y, 1.90f, 0.12f, 0.12f, 0.12f);
            push_pt(x, y, 2.10f, 0.85f, 0.85f, 0.85f);
        }
    }

    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params);

    const auto out_pts = fused.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    const size_t out_n = out_pts.shape()[0];
    std::vector<float> exp_z, occ_z;
    for (size_t i = 0; i < out_n; ++i) {
        if (p[3 * i + 0] < 0.f)
            exp_z.push_back(p[3 * i + 2]);
        else
            occ_z.push_back(p[3 * i + 2]);
    }
    ASSERT_GT(exp_z.size(), 400u);
    ASSERT_GT(occ_z.size(), 400u);
    std::sort(exp_z.begin(), exp_z.end());
    std::sort(occ_z.begin(), occ_z.end());
    const float exp_iqr = exp_z[(exp_z.size() * 3) / 4] - exp_z[exp_z.size() / 4];
    const float occ_iqr = occ_z[(occ_z.size() * 3) / 4] - occ_z[occ_z.size() / 4];
    EXPECT_LT(exp_iqr, 0.03f);
    EXPECT_GT(occ_iqr, 0.14f);
}

TEST(DepthFusionConsolidation, UnimodalNoisyWallCollapsesInsteadOfSplittingBimodal) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras = {{0.f, 0.f, 0.f}, {0.2f, 0.f, 0.f}};
    std::vector<float> pts, nrms, cols;
    std::mt19937 rng(12345);
    std::normal_distribution<float> z_noise(0.0f, 0.044f); // 2.2% of r=2.0 unimodal Gaussian spread
    constexpr int kG = 31;
    for (int iy = -kG / 2; iy <= kG / 2; ++iy) {
        for (int ix = -kG / 2; ix <= kG / 2; ++ix) {
            const float x = float(ix) * 0.015f;
            const float y = float(iy) * 0.015f;
            const float z = 2.0f + std::clamp(z_noise(rng), -0.09f, 0.09f);
            pts.insert(pts.end(), {x, y, z});
            nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
            // Deliberately add slight color gradient correlated with z so naive bimodal fallback would split it.
            const float shade = 0.55f + 0.12f * (z - 2.0f) / 0.09f;
            cols.insert(cols.end(), {shade, shade * 0.95f, shade * 0.90f});
        }
    }
    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params);

    const auto out_pts = fused.points.cpu().contiguous();
    const size_t out_n = out_pts.shape()[0];
    EXPECT_GT(out_n, (total * 85) / 100);
    std::vector<float> zs(out_n);
    for (size_t i = 0; i < out_n; ++i)
        zs[i] = out_pts.ptr<float>()[3 * i + 2];
    std::sort(zs.begin(), zs.end());
    const float iqr = zs[(out_n * 3) / 4] - zs[out_n / 4];
    EXPECT_LT(iqr, 0.02f);
}

TEST(DepthFusionConsolidation, AsymmetricDistinctColorForegroundOccluderSurvivesConsolidation) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras = {{0.f, 0.f, 0.f}, {0.2f, 0.f, 0.f}};
    std::vector<float> pts, nrms, cols;
    auto push_pt = [&](float x, float y, float z, float r, float g, float b) {
        pts.insert(pts.end(), {x, y, z});
        nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
        cols.insert(cols.end(), {r, g, b});
    };

    // Dense bright background wall at z = 2.15 (21x21 = 441 pts, ~66% share).
    constexpr int kBg = 21;
    for (int iy = -kBg / 2; iy <= kBg / 2; ++iy) {
        for (int ix = -kBg / 2; ix <= kBg / 2; ++ix) {
            push_pt(float(ix) * 0.025f, float(iy) * 0.025f, 2.15f, 0.85f, 0.85f, 0.85f);
        }
    }
    // Slightly sparser distinct-color dark-red foreground object (sign/frame) at z = 1.95
    // (15x15 = 225 pts, ~34% share < minor_mode_share=0.38, overlapping >50% in tangent plane,
    // separated by 10% of range, with NO see-through carving views contradicting it).
    constexpr int kFg = 15;
    for (int iy = -kFg / 2; iy <= kFg / 2; ++iy) {
        for (int ix = -kFg / 2; ix <= kFg / 2; ++ix) {
            push_pt(float(ix) * 0.032f, float(iy) * 0.032f, 1.95f, 0.65f, 0.10f, 0.10f);
        }
    }

    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params);

    const auto out_pts = fused.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    const size_t out_n = out_pts.shape()[0];
    size_t fg_count = 0, bg_count = 0;
    for (size_t i = 0; i < out_n; ++i) {
        if (std::abs(p[3 * i + 2] - 1.95f) < 0.04f)
            ++fg_count;
        else if (std::abs(p[3 * i + 2] - 2.15f) < 0.04f)
            ++bg_count;
    }
    EXPECT_GT(fg_count, 160u) << "Distinct-color foreground occluder was erroneously deleted";
    EXPECT_GT(bg_count, 380u);
}

TEST(DepthFusionConsolidation, NoisyAndTangentOffsetSameColorDoubledWallCollapsesCleanly) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras = {{0.f, 0.f, 0.f}, {0.2f, 0.f, 0.f}};
    std::vector<float> pts, nrms, cols;
    std::mt19937 rng(4242);
    std::normal_distribution<float> z_noise(0.0f, 0.030f); // std0 + std1 ~= 0.86 * sep (> 0.72 * sep!)

    // Patch A (left, x ~ -1.0): noisy same-color doubled wall (z=1.965 vs z=2.035, sep=0.070=3.5% of r=2.0,
    // std0 + std1 ~= 0.060 >= 0.72 * 0.070 = 0.0504). Previously fell through to spherical mode-seeking
    // and got sharpened into two parallel crisp sheets!
    constexpr int kG = 25;
    for (int iy = -kG / 2; iy <= kG / 2; ++iy) {
        for (int ix = -kG / 2; ix <= kG / 2; ++ix) {
            const float x = -1.0f + float(ix) * 0.020f;
            const float y = float(iy) * 0.020f;
            pts.insert(pts.end(), {x, y, 1.965f + std::clamp(z_noise(rng), -0.045f, 0.045f)});
            nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
            cols.insert(cols.end(), {0.48f, 0.46f, 0.42f});
            pts.insert(pts.end(), {x, y, 2.035f + std::clamp(z_noise(rng), -0.045f, 0.045f)});
            nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
            cols.insert(cols.end(), {0.52f, 0.50f, 0.46f});
        }
    }

    // Patch B (right, x ~ +1.0): partially overlapping tangent-offset same-color doubled wall
    // (z=1.96 vs z=2.04, sep=0.08=4% of r=2.0, shifted in X by 0.07 so combined two-sheet PCA tilts diagonally).
    for (int iy = -kG / 2; iy <= kG / 2; ++iy) {
        for (int ix = -kG / 2; ix <= kG / 2; ++ix) {
            const float x = 1.0f + float(ix) * 0.020f;
            const float y = float(iy) * 0.020f;
            if (ix <= 6) {
                pts.insert(pts.end(), {x, y, 1.96f});
                nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
                cols.insert(cols.end(), {0.42f, 0.43f, 0.41f});
            }
            if (ix >= -6) {
                pts.insert(pts.end(), {x, y, 2.04f});
                nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
                cols.insert(cols.end(), {0.44f, 0.45f, 0.43f});
            }
        }
    }

    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params);

    const auto out_pts = fused.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    const size_t out_n = out_pts.shape()[0];
    std::vector<float> noisy_z, offset_overlap_z;
    for (size_t i = 0; i < out_n; ++i) {
        if (p[3 * i + 0] < -0.5f && std::abs(p[3 * i + 0] + 1.0f) < 0.15f && std::abs(p[3 * i + 1]) < 0.15f)
            noisy_z.push_back(p[3 * i + 2]);
        else if (p[3 * i + 0] > 0.5f && std::abs(p[3 * i + 0] - 1.0f) < 0.08f && std::abs(p[3 * i + 1]) < 0.15f)
            offset_overlap_z.push_back(p[3 * i + 2]);
    }
    ASSERT_GT(noisy_z.size(), 200u);
    ASSERT_GT(offset_overlap_z.size(), 150u);
    std::sort(noisy_z.begin(), noisy_z.end());
    std::sort(offset_overlap_z.begin(), offset_overlap_z.end());
    const float noisy_iqr = noisy_z[(noisy_z.size() * 3) / 4] - noisy_z[noisy_z.size() / 4];
    const float offset_iqr =
        offset_overlap_z[(offset_overlap_z.size() * 3) / 4] - offset_overlap_z[offset_overlap_z.size() / 4];
    EXPECT_LT(noisy_iqr, 0.025f);
    EXPECT_LT(offset_iqr, 0.025f);
}

TEST(DepthFusionConsolidation, SkyMaskCarvesFloatingGhostPreservingSolidSurfaceAndSilhouette) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras;
    for (int i = 0; i < 8; ++i)
        cameras.push_back({(float(i) - 3.5f) * 0.05f, 0.f, 0.f});

    std::vector<float> pts, nrms, cols;
    auto push_pt = [&](float x, float y, float z) {
        pts.insert(pts.end(), {x, y, z});
        nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
        cols.insert(cols.end(), {0.5f, 0.5f, 0.5f});
    };

    // Solid object patch on the left (x in [-0.55, -0.25], y in [-0.15, 0.15], z = 2.00).
    for (int iy = -6; iy <= 6; ++iy)
        for (int ix = -6; ix <= 6; ++ix)
            push_pt(-0.40f + float(ix) * 0.025f, float(iy) * 0.025f, 2.00f);

    // Dense floating ghost patch on the right (x in [+0.25, +0.55], y in [-0.15, 0.15], z = 1.40)
    // projecting onto open sky in 6 of the 8 cameras.
    for (int iy = -6; iy <= 6; ++iy)
        for (int ix = -6; ix <= 6; ++ix)
            push_pt(0.40f + float(ix) * 0.025f, float(iy) * 0.025f, 1.40f);

    constexpr int kW = 160, kH = 160;
    constexpr float kF = 120.f, kCx = 80.f, kCy = 80.f;
    std::vector<DepthFusionInput> views;
    std::vector<lfs::core::Tensor> mask_holders;
    mask_holders.reserve(cameras.size());
    for (size_t c = 0; c < cameras.size(); ++c) {
        std::vector<float> depth_buf(kW * kH, 0.f);
        std::vector<float> sky_buf(kW * kH, 1.f); // default confirmed open sky
        const bool ghost_view = c < 2;
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                // Project left solid object (x in [-0.58, -0.22], y in [-0.18, 0.18], z = 2.00).
                const float wx_solid = cameras[c].x + (float(x) - kCx) * 2.00f / kF;
                const float wy_solid = (float(y) - kCy) * 2.00f / kF;
                if (wx_solid >= -0.58f && wx_solid <= -0.22f && std::abs(wy_solid) <= 0.18f) {
                    depth_buf[size_t(y) * kW + x] = 2.00f;
                    sky_buf[size_t(y) * kW + x] = 0.f;
                    continue;
                }
                if (ghost_view) {
                    const float wx_ghost = cameras[c].x + (float(x) - kCx) * 1.40f / kF;
                    const float wy_ghost = (float(y) - kCy) * 1.40f / kF;
                    if (wx_ghost >= 0.20f && wx_ghost <= 0.60f && std::abs(wy_ghost) <= 0.20f) {
                        depth_buf[size_t(y) * kW + x] = 1.40f;
                        sky_buf[size_t(y) * kW + x] = 0.f;
                    }
                }
            }
        }
        mask_holders.push_back(lfs::core::Tensor::from_vector(sky_buf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU));
        const auto mask_tensor = mask_holders.back();
        DepthFusionInput v;
        v.depth = lfs::core::Tensor::from_vector(depth_buf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.materialize_sky_mask = [mask_tensor] { return mask_tensor; };
        v.width = kW;
        v.height = kH;
        v.fx = kF;
        v.fy = kF;
        v.cx = kCx;
        v.cy = kCy;
        v.rotation = glm::mat3(1.f);
        v.center = cameras[c];
        v.keyframe_id = uint32_t(c);
        v.timestamp = double(c);
        views.push_back(std::move(v));
    }

    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = true;
    params.carve_photometric = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params, views);

    const auto out_pts = fused.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    size_t solid_kept = 0, ghost_kept = 0;
    for (size_t i = 0; i < out_pts.shape()[0]; ++i) {
        if (p[3 * i + 0] < 0.f)
            ++solid_kept;
        else
            ++ghost_kept;
    }
    constexpr size_t kPatch = 13 * 13;
    EXPECT_GT(solid_kept, (kPatch * 85) / 100);
    EXPECT_LT(ghost_kept, (kPatch * 15) / 100);
    EXPECT_GT(fused.surface_consolidation.carving_see_through_removed, (kPatch * 80) / 100);
}

TEST(DepthFusionConsolidation, DenseGhostCarvedWhenOverrideRatioMetWithoutTripleRatio) {
    using namespace lfs::slam;
    std::vector<glm::vec3> cameras;
    for (int i = 0; i < 10; ++i)
        cameras.push_back({(float(i) - 4.5f) * 0.04f, 0.f, 0.f});

    std::vector<float> pts, nrms, cols;
    // Dense ghost sheet at z = 1.60: 4 cameras see z = 1.60 (agree = 4),
    // 6 cameras see straight through to z = 2.40 (through = 6).
    // 6 >= 5 and 6 >= 1.05 * 4, even though 6 < 3.0 * 4.
    for (int iy = -6; iy <= 6; ++iy) {
        for (int ix = -6; ix <= 6; ++ix) {
            pts.insert(pts.end(), {float(ix) * 0.025f, float(iy) * 0.025f, 1.60f});
            nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
            cols.insert(cols.end(), {0.5f, 0.5f, 0.5f});
        }
    }
    // Real wall at z = 2.40 (seen by 6 cameras, zero see-through) — must survive.
    for (int iy = -6; iy <= 6; ++iy) {
        for (int ix = -6; ix <= 6; ++ix) {
            pts.insert(pts.end(), {float(ix) * 0.025f, float(iy) * 0.025f, 2.40f});
            nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
            cols.insert(cols.end(), {0.5f, 0.5f, 0.5f});
        }
    }

    constexpr int kW = 128, kH = 128;
    std::vector<DepthFusionInput> views;
    auto d_ghost = lfs::core::Tensor::from_vector(std::vector<float>(kW * kH, 1.60f), {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    auto d_real = lfs::core::Tensor::from_vector(std::vector<float>(kW * kH, 2.40f), {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    for (size_t c = 0; c < cameras.size(); ++c) {
        DepthFusionInput v;
        v.depth = c < 4 ? d_ghost : d_real;
        v.width = kW;
        v.height = kH;
        v.fx = 120.f;
        v.fy = 120.f;
        v.cx = 63.5f;
        v.cy = 63.5f;
        v.rotation = glm::mat3(1.f);
        v.center = cameras[c];
        v.keyframe_id = uint32_t(c);
        v.timestamp = double(c);
        views.push_back(std::move(v));
    }

    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = true;
    params.carve_photometric = false;
    params.carve_see_through_ratio = 3.f;
    params.carve_dense_neighbors = 8;
    params.carve_dense_override_see_through = 5;
    params.carve_dense_override_ratio = 1.05f;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params, views);

    const auto out_pts = fused.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    size_t ghost_kept = 0, real_kept = 0;
    for (size_t i = 0; i < out_pts.shape()[0]; ++i) {
        if (std::abs(p[3 * i + 2] - 1.60f) < 0.15f)
            ++ghost_kept;
        else if (std::abs(p[3 * i + 2] - 2.40f) < 0.15f)
            ++real_kept;
    }
    constexpr size_t kPatch = 13 * 13;
    EXPECT_LT(ghost_kept, (kPatch * 15) / 100);
    EXPECT_GT(real_kept, (kPatch * 85) / 100);
}

TEST(DepthFusionConsolidation, DefaultConsolidationRunsTsdfAndCarvingOnMonocularViews) {
    using namespace lfs::slam;
    constexpr int kW = 64, kH = 64;
    constexpr float kF = 60.f, kCx = 32.f, kCy = 32.f;
    std::vector<glm::vec3> cameras;
    std::vector<DepthFusionInput> views;
    std::vector<lfs::core::Tensor> masks;
    auto rgb = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.data_ptr(), 140, rgb.bytes());
    const auto nrm = lfs::core::Tensor::from_vector([&] {
        std::vector<float> v(kW * kH * 3, 0.f);
        for (int i = 0; i < kW * kH; ++i)
            v[3 * i + 2] = -1.f;
        return v;
    }(),
                                                    {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);

    for (int i = 0; i < 6; ++i) {
        cameras.push_back({float(i) * 0.10f, 0.f, 0.f});
        std::vector<float> depth(kW * kH, 2.0f);
        std::vector<float> sky(kW * kH, 0.f);
        masks.push_back(lfs::core::Tensor::from_vector(sky, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU));
        const auto m = masks.back();
        DepthFusionInput v;
        v.depth = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.normal = nrm;
        v.rgb = rgb;
        v.materialize_sky_mask = [m] { return m; };
        v.width = kW;
        v.height = kH;
        v.fx = kF;
        v.fy = kF;
        v.cx = kCx;
        v.cy = kCy;
        v.rotation = glm::mat3(1.f);
        v.center = cameras.back();
        v.keyframe_id = uint32_t(i);
        v.timestamp = double(i);
        v.monocular = true;
        views.push_back(std::move(v));
    }

    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, 2.f}, {1, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = true;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params, views);

    EXPECT_TRUE(fused.surface_consolidation.enabled);
    EXPECT_EQ(fused.surface_consolidation.carving_views, views.size());
    EXPECT_GT(fused.points.shape()[0], 256u);
    EXPECT_GT(fused.surface_consolidation.median_radius, 0.0);
}

TEST(DepthFusionConsolidation, TsdfSurfaceRecoversStraightPlaneAndCarvesGhost) {
    using namespace lfs::slam;
    constexpr int kW = 64, kH = 64;
    constexpr float kF = 60.f, kCx = 32.f, kCy = 32.f;
    const glm::vec3 world_origin(12000.f, -8000.f, 5000.f);
    std::vector<glm::vec3> cameras;
    std::vector<DepthFusionInput> views;
    auto rgb = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.data_ptr(), 160, rgb.bytes());
    const auto nrm = lfs::core::Tensor::from_vector([&] {
        std::vector<float> v(kW * kH * 3, 0.f);
        for (int i = 0; i < kW * kH; ++i)
            v[3 * i + 2] = -1.f;
        return v;
    }(),
                                                    {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);

    for (int i = 0; i < 10; ++i) {
        cameras.push_back(world_origin + glm::vec3(float(i - 4) * 0.06f, 0.f, 0.f));
        std::vector<float> depth(kW * kH, 2.0f);
        std::vector<float> conf(kW * kH, 1.0f);
        if (i == 0) {
            for (int y = 20; y < 44; ++y) {
                for (int x = 20; x < 44; ++x) {
                    depth[size_t(y) * kW + x] = 1.4f;
                    conf[size_t(y) * kW + x] = 0.0f;
                }
            }
        }
        DepthFusionInput v;
        v.depth = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.confidence = lfs::core::Tensor::from_vector(conf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.normal = nrm;
        v.rgb = rgb;
        v.width = kW;
        v.height = kH;
        v.fx = kF;
        v.fy = kF;
        v.cx = kCx;
        v.cy = kCy;
        v.rotation = glm::mat3(1.f);
        v.center = cameras.back();
        v.keyframe_id = uint32_t(i);
        v.timestamp = double(i);
        v.monocular = false;
        views.push_back(std::move(v));
    }

    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(
        std::vector<float>{world_origin.x, world_origin.y, world_origin.z + 2.f}, {1, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = true;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params, views);

    EXPECT_TRUE(fused.surface_consolidation.enabled);
    EXPECT_EQ(fused.surface_consolidation.carving_views, views.size());
    ASSERT_GT(fused.points.shape()[0], 256u);

    const auto pts_cpu = fused.points.cpu().contiguous();
    const auto nrm_cpu = fused.normals.cpu().contiguous();
    const float* p = pts_cpu.ptr<float>();
    const float* n = nrm_cpu.ptr<float>();
    const size_t count = pts_cpu.shape()[0];
    size_t ghost_count = 0;
    std::vector<float> plane_errs;
    std::vector<float> normal_z;
    plane_errs.reserve(count);
    normal_z.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const float z = p[3 * i + 2] - world_origin.z;
        if (std::abs(z - 1.4f) < 0.15f)
            ++ghost_count;
        plane_errs.push_back(std::abs(z - 2.0f));
        normal_z.push_back(n[3 * i + 2]);
    }
    std::sort(plane_errs.begin(), plane_errs.end());
    std::sort(normal_z.begin(), normal_z.end());
    EXPECT_LT(ghost_count, count / 50u);
    EXPECT_LT(plane_errs[count / 2], 0.015f);
    EXPECT_LT(normal_z[count / 2], -0.95f);
}

TEST(DepthFusionConsolidation, TsdfSurfaceCoversDistantWallOnShortTrajectoryAndPreservesOutsideGeometry) {
    using namespace lfs::slam;
    constexpr int kW = 64, kH = 64;
    constexpr float kF = 60.f, kCx = 32.f, kCy = 32.f;
    std::vector<glm::vec3> cameras;
    std::vector<DepthFusionInput> views;
    auto rgb = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.data_ptr(), 170, rgb.bytes());
    std::vector<float> nrm_vec(kW * kH * 3, 0.f);
    for (int i = 0; i < kW * kH; ++i)
        nrm_vec[3 * i + 2] = -1.f;
    const auto nrm = lfs::core::Tensor::from_vector(nrm_vec, {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);

    // 1.0 m camera trajectory observing nearby furniture (z = 1.2 m on left) and a wall at z = 4.0 m
    // (> 2.5 * scene_span = 2.5 m). TSDF must cover the 4.0 m wall from validated scene depths.
    for (int i = 0; i < 8; ++i) {
        cameras.emplace_back(float(i) / 7.f - 0.5f, 0.f, 0.f);
        std::vector<float> depth(kW * kH, 4.0f);
        std::vector<float> conf(kW * kH, 1.0f);
        for (int y = 20; y < 44; ++y)
            for (int x = 6; x < 22; ++x)
                depth[size_t(y) * kW + x] = 1.2f;
        DepthFusionInput v;
        v.depth = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.confidence = lfs::core::Tensor::from_vector(conf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.normal = nrm;
        v.rgb = rgb;
        v.width = kW;
        v.height = kH;
        v.fx = kF;
        v.fy = kF;
        v.cx = kCx;
        v.cy = kCy;
        v.rotation = glm::mat3(1.f);
        v.center = cameras.back();
        v.keyframe_id = uint32_t(i);
        v.timestamp = double(i);
        v.monocular = false;
        views.push_back(std::move(v));
    }

    // Seed existing validated cloud with:
    //  (a) a distant wall patch at z = 12.0 m completely outside TSDF coverage, AND
    //  (b) a validated point inside the SAME 8^3 TSDF brick as the 4 m wall (offset +0.02 m in Z,
    //      ~4 fine voxels behind the surface where TSDF has zero observations and no surviving crossing).
    std::vector<float> existing_pts, existing_nrm, existing_col;
    for (int iy = -6; iy <= 6; ++iy) {
        for (int ix = -6; ix <= 6; ++ix) {
            existing_pts.insert(existing_pts.end(), {float(ix) * 0.1f, float(iy) * 0.1f, 12.0f});
            existing_nrm.insert(existing_nrm.end(), {0.f, 0.f, -1.f});
            existing_col.insert(existing_col.end(), {0.6f, 0.6f, 0.6f});
        }
    }
    const size_t n_far = existing_pts.size() / 3;
    // Point behind the 4 m wall inside the same level-3 8^3 brick ([3.84..4.80] m at vs=0.12 m,
    // b.z=4), 4 voxels behind the z=4.0 m crossing (outside its 3x3x3 stencil) and uncarved,
    // with an orthogonal normal so post-TSDF surface merge does not collapse it into the wall.
    existing_pts.insert(existing_pts.end(), {0.0f, 0.0f, 4.55f});
    existing_nrm.insert(existing_nrm.end(), {0.f, 1.f, 0.f});
    existing_col.insert(existing_col.end(), {0.4f, 0.8f, 0.4f});
    const size_t n_exist = existing_pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(existing_pts, {n_exist, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(existing_nrm, {n_exist, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(existing_col, {n_exist, 3}, lfs::core::Device::CUDA);

    std::stop_source stop;
    ASSERT_TRUE(reconstructTsdfSurface(fused, views, /*scene_span=*/1.0f, stop.get_token()));
    ASSERT_TRUE(fused.points.is_valid());
    const auto pts_cpu = fused.points.cpu().contiguous();
    const float* p = pts_cpu.ptr<float>();
    size_t wall_4m = 0, preserved_12m = 0, preserved_same_brick = 0;
    for (size_t i = 0; i < pts_cpu.shape()[0]; ++i) {
        const float x = p[3 * i + 0];
        const float y = p[3 * i + 1];
        const float z = p[3 * i + 2];
        if (std::abs(z - 4.0f) < 0.04f)
            ++wall_4m;
        if (std::abs(z - 12.0f) < 0.15f)
            ++preserved_12m;
        if (std::abs(x) < 0.02f && std::abs(y) < 0.02f && std::abs(z - 4.55f) < 0.02f)
            ++preserved_same_brick;
    }
    EXPECT_GT(wall_4m, 200u);
    EXPECT_EQ(preserved_12m, n_far);
    EXPECT_EQ(preserved_same_brick, 1u);
}

TEST(DepthFusionConsolidation, TsdfSurfaceEnforcesWideParallaxVetoAgainstCarriedObject) {
    using namespace lfs::slam;
    constexpr int kSize = 96;
    constexpr float kFocal = 60.f;
    auto run_tsdf = [&](const std::function<bool(int, float)>& covers) -> std::pair<size_t, size_t> {
        std::vector<glm::vec3> cameras;
        std::vector<DepthFusionInput> views;
        for (int i = 0; i < 11; ++i) {
            cameras.emplace_back(0.1f * float(i - 5), 0.f, 0.f);
            auto& view = views.emplace_back(makeSyntheticPlaneFusionView(
                kSize, kSize, kFocal, cameras.back(), 4.f, uint32_t(i + 1)));
            view.timestamp = double(i);
            view.monocular = false;
            for (int y = 0; y < kSize; ++y)
                for (int x = 0; x < kSize; ++x)
                    if (covers(i, (float(x) - view.cx) / kFocal))
                        view.depth.ptr<float>()[y * kSize + x] = 1.f;
        }
        DepthFusionResult fused;
        fused.points = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, 4.f}, {1, 3}, lfs::core::Device::CUDA);
        fused.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
        fused.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);
        std::stop_source stop;
        EXPECT_TRUE(reconstructTsdfSurface(fused, views, /*scene_span=*/4.0f, stop.get_token()));
        const auto pts = fused.points.cpu().contiguous();
        size_t fg = 0, wall = 0;
        for (size_t i = 0; i < pts.shape()[0]; ++i) {
            const float* p = pts.ptr<float>() + 3 * i;
            if (p[2] < 2.0f && std::abs(p[0]) < 0.12f && std::abs(p[1]) < 0.3f)
                ++fg;
            if (std::abs(p[2] - 4.0f) < 0.1f)
                ++wall;
        }
        return {fg, wall};
    };

    // Carried object moves with the camera: adjacent views support it, wide views see past it -> vetoed.
    const auto [carried_fg, carried_wall] =
        run_tsdf([](int, const float x) { return std::abs(x) < 0.21f; });
    EXPECT_EQ(carried_fg, 0u);
    EXPECT_GT(carried_wall, 200u);

    // Static object stays fixed in world space: wide views support it -> preserved.
    const auto [static_fg, static_wall] =
        run_tsdf([](const int view, const float x) { return std::abs(x + 0.1f * float(view - 5)) < 0.20f; });
    EXPECT_GT(static_fg, 50u);
    EXPECT_GT(static_wall, 200u);

    // Exact per-source wide-parallax equivalence test: supporting rays at -6, -4, +4, +6 deg
    // (mean ray = 0 deg, span = 12 deg < 15 deg) with unobstructed see-past views at +-13 deg.
    // A mean-ray check would fail (13 deg < 15 deg), whereas per-source checking vetoes every
    // supporter against the opposing see-past view (17..19 deg > 15 deg), matching initial fusion.
    {
        constexpr float kPi = 3.14159265358979323846f;
        const std::array<float, 6> degs{-13.f, -6.f, -4.f, 4.f, 6.f, 13.f};
        std::vector<glm::vec3> cams;
        std::vector<DepthFusionInput> views;
        for (size_t i = 0; i < degs.size(); ++i) {
            const float rad = degs[i] * (kPi / 180.f);
            // Camera sits at x = -tan(rad) so ray from camera to (0, 0, 1) has angle = degs[i].
            const float cx_pos = -std::tan(rad);
            cams.emplace_back(cx_pos, 0.f, 0.f);
            auto& view = views.emplace_back(makeSyntheticPlaneFusionView(
                kSize, kSize, kFocal, cams.back(), 4.f, uint32_t(i + 1)));
            view.timestamp = double(i);
            view.monocular = false;
            const bool is_supporter = std::abs(degs[i]) < 10.f;
            if (is_supporter) {
                for (int y = 0; y < kSize; ++y) {
                    const float wy = (float(y) - view.cy) / kFocal;
                    if (std::abs(wy) > 0.12f)
                        continue;
                    for (int x = 0; x < kSize; ++x) {
                        const float wx = cx_pos + (float(x) - view.cx) / kFocal;
                        if (std::abs(wx) < 0.08f)
                            view.depth.ptr<float>()[y * kSize + x] = 1.f;
                    }
                }
            }
        }
        DepthFusionResult fused;
        fused.points = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, 4.f}, {1, 3}, lfs::core::Device::CUDA);
        fused.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
        fused.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);
        std::stop_source stop;
        ASSERT_TRUE(reconstructTsdfSurface(fused, views, /*scene_span=*/4.0f, stop.get_token()));
        const auto pts = fused.points.cpu().contiguous();
        size_t fg_near_origin = 0, wall = 0;
        for (size_t i = 0; i < pts.shape()[0]; ++i) {
            const float* p = pts.ptr<float>() + 3 * i;
            if (p[2] < 2.0f && std::abs(p[0]) < 0.04f && std::abs(p[1]) < 0.06f)
                ++fg_near_origin;
            if (std::abs(p[2] - 4.0f) < 0.1f)
                ++wall;
        }
        EXPECT_EQ(fg_near_origin, 0u);
        EXPECT_GT(wall, 150u);
    }

    // Order-independence test: supporting rays at -4, -2, 0 deg with contradictory rays in order
    // (14, 16 deg) vs (16, 14 deg). Both orderings must veto the foreground identically.
    for (const std::array<float, 5> degs : {
             std::array<float, 5>{-4.f, -2.f, 0.f, 14.f, 16.f},
             std::array<float, 5>{-4.f, -2.f, 0.f, 16.f, 14.f},
         }) {
        constexpr float kPi = 3.14159265358979323846f;
        std::vector<glm::vec3> cams;
        std::vector<DepthFusionInput> views;
        for (size_t i = 0; i < degs.size(); ++i) {
            const float rad = degs[i] * (kPi / 180.f);
            const float cx_pos = -std::tan(rad);
            cams.emplace_back(cx_pos, 0.f, 0.f);
            auto& view = views.emplace_back(makeSyntheticPlaneFusionView(
                kSize, kSize, kFocal, cams.back(), 4.f, uint32_t(i + 1)));
            view.timestamp = double(i);
            view.monocular = false;
            if (degs[i] <= 0.f) {
                for (int y = 0; y < kSize; ++y) {
                    const float wy = (float(y) - view.cy) / kFocal;
                    if (std::abs(wy) > 0.12f)
                        continue;
                    for (int x = 0; x < kSize; ++x) {
                        const float wx = cx_pos + (float(x) - view.cx) / kFocal;
                        if (std::abs(wx) < 0.08f)
                            view.depth.ptr<float>()[y * kSize + x] = 1.f;
                    }
                }
            }
        }
        DepthFusionResult fused;
        fused.points = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, 4.f}, {1, 3}, lfs::core::Device::CUDA);
        fused.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
        fused.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);
        std::stop_source stop;
        ASSERT_TRUE(reconstructTsdfSurface(fused, views, /*scene_span=*/4.0f, stop.get_token()));
        const auto pts = fused.points.cpu().contiguous();
        size_t fg_near_origin = 0, wall = 0;
        for (size_t i = 0; i < pts.shape()[0]; ++i) {
            const float* p = pts.ptr<float>() + 3 * i;
            if (p[2] < 2.0f && std::abs(p[0]) < 0.04f && std::abs(p[1]) < 0.06f)
                ++fg_near_origin;
            if (std::abs(p[2] - 4.0f) < 0.1f)
                ++wall;
        }
        EXPECT_EQ(fg_near_origin, 0u) << "order first_contra=" << degs[3];
        EXPECT_GT(wall, 150u);
    }

    // Zero-compression supporting-ray order independence + source-relative 3-vs-3 MVS see-through:
    //  (a) Supporting rays (-6, -3, -0.03, +0.03 deg) vs +15 deg contradictory ray in both orders
    //      must yield the exact same decision (zero lossy angular deduplication).
    //  (b) 3 MVS supporters + 3 see-through views (all <15 deg, 12% behind) must reject since
    //      source-relative other_sup = 2 < see_through = 3 (matching initial fusion).
    {
        constexpr float kPi = 3.14159265358979323846f;
        auto run_angles = [&](const std::vector<float>& degs, const size_t n_sup,
                              const float back_z, const float conf_val) -> size_t {
            std::vector<glm::vec3> cams;
            std::vector<DepthFusionInput> views;
            for (size_t i = 0; i < degs.size(); ++i) {
                const float rad = degs[i] * (kPi / 180.f);
                const float cx_pos = -std::tan(rad);
                cams.emplace_back(cx_pos, 0.f, 0.f);
                auto& view = views.emplace_back(makeSyntheticPlaneFusionView(
                    kSize, kSize, kFocal, cams.back(), back_z, uint32_t(i + 1)));
                view.timestamp = double(i);
                view.monocular = false;
                if (conf_val > 0.f)
                    view.confidence = lfs::core::Tensor::full({size_t(kSize), size_t(kSize)}, conf_val,
                                                              lfs::core::Device::CPU);
                if (i < n_sup) {
                    for (int y = 0; y < kSize; ++y) {
                        const float wy = (float(y) - view.cy) / kFocal;
                        if (std::abs(wy) > 0.14f)
                            continue;
                        for (int x = 0; x < kSize; ++x) {
                            const float wx = cx_pos + (float(x) - view.cx) / kFocal;
                            if (std::abs(wx) < 0.10f)
                                view.depth.ptr<float>()[y * kSize + x] = 1.f;
                        }
                    }
                }
            }
            DepthFusionResult fused;
            fused.points = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, back_z}, {1, 3}, lfs::core::Device::CUDA);
            fused.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
            fused.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);
            std::stop_source stop;
            EXPECT_TRUE(reconstructTsdfSurface(fused, views, /*scene_span=*/4.0f, stop.get_token()));
            const auto pts = fused.points.cpu().contiguous();
            size_t fg = 0;
            for (size_t i = 0; i < pts.shape()[0]; ++i) {
                const float* p = pts.ptr<float>() + 3 * i;
                if (p[2] < 1.05f && std::abs(p[0]) < 0.02f && std::abs(p[1]) < 0.04f)
                    ++fg;
            }
            return fg;
        };
        const size_t fg_ord_a = run_angles({-6.f, -3.f, -0.03f, 0.03f, 15.f}, 4, 4.f, 0.f);
        const size_t fg_ord_b = run_angles({-6.f, -3.f, 0.03f, -0.03f, 15.f}, 4, 4.f, 0.f);
        EXPECT_EQ(fg_ord_a, fg_ord_b);
        EXPECT_GT(fg_ord_a, 0u); // +0.03 deg ray is 14.97 deg (< 15 deg) from +15 deg -> survives in BOTH orders.

        // 3 MVS supporters + 3 see-through views at 1.12 m (12% behind, all angles < 15 deg):
        // source-relative other_sup = 2 < see_through = 3 -> rejected.
        const size_t fg_3v3 = run_angles({-4.f, -2.f, 0.f, 4.f, 6.f, 8.f}, 3, 1.12f, 1.0f);
        EXPECT_EQ(fg_3v3, 0u);
    }
}

TEST(DepthFusionConsolidation, TsdfSurfaceCoarseLevelDoesNotLeaveHolesWhenFinerLevelFailsNormalAgreement) {
    using namespace lfs::slam;
    // Exact adaptive-level setup (base_voxel = 4.0/800 = 0.005 m, tr0 = 0.0175 m,
    // vs3 = 0.040 m, tr3 = 0.140 m, res_factor = 1.45, kF = 180):
    //   24 MVS far views at z = 0.31645833 m observing wall z = 4.000 m (depth = 3.68354167 m):
    //     desired = 1.45 * 3.68354 / 180 = 0.02967 m, ratio = 5.935 >= 2^2.5 -> level 3.
    //   2 near views at z = 3.255 m observing conflicting-normal sheet z = 3.9525 m (depth = 0.6975 m):
    //     desired = 1.45 * 0.6975 / 180 = 0.005619 m, ratio = 1.124 < sqrt(2) -> level 0.
    // Mean camera origin Z = (24 * 0.31645833 + 2 * 3.255) / 26 = 0.5425 m.
    // Level-0 brick 85 covers v0.z in [680, 687] (centers [3.9450, 3.9800] m):
    //   - Near sheet z = 3.9525 m sits at v0.z = 682 (682 >> 3 == 85), truncation band [3.935, 3.970] m
    //     stays strictly inside bricks 84..85 (brick 86 is NEVER allocated at level 0).
    //   - Far wall z = 4.000 m sits 0.020 m (> tr0 = 0.0175 m) beyond brick 85's last fine voxel
    //     (v0.z = 687 at 3.980 m), making any level-0 far-wall crossing mathematically impossible.
    //   - Coarse level-3 crossing lies at v3.z = 85 (center 3.9625 m, positive) vs v3.z = 86
    //     (center 4.0025 m, negative) with resultant normal agreement ~0.86 >= 0.80.
    constexpr int kW = 64, kH = 64;
    constexpr float kF = 180.f, kCx = 32.f, kCy = 32.f;
    auto rgb = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.data_ptr(), 160, rgb.bytes());
    std::vector<float> good_nrm_v(kW * kH * 3, 0.f);
    std::vector<float> bad_nrm_a(kW * kH * 3, 0.f);
    std::vector<float> bad_nrm_b(kW * kH * 3, 0.f);
    for (int i = 0; i < kW * kH; ++i) {
        good_nrm_v[3 * i + 2] = -1.f;
        // Strongly opposing normals (valid incidence 0.34 > 0.22): resultant agreement = 0.34 < 0.80.
        bad_nrm_a[3 * i + 0] = 0.94f;
        bad_nrm_a[3 * i + 2] = -0.34f;
        bad_nrm_b[3 * i + 0] = -0.94f;
        bad_nrm_b[3 * i + 2] = -0.34f;
    }
    const auto good_nrm = lfs::core::Tensor::from_vector(good_nrm_v, {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);
    const auto nrm_a = lfs::core::Tensor::from_vector(bad_nrm_a, {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);
    const auto nrm_b = lfs::core::Tensor::from_vector(bad_nrm_b, {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);

    constexpr float kFarCamZ = 7.595f / 24.f;
    constexpr float kFarDepth = 4.000f - kFarCamZ;
    std::vector<glm::vec3> cameras;
    std::vector<DepthFusionInput> views;
    for (int i = 0; i < 24; ++i) {
        cameras.emplace_back(float(i - 12) * 0.02f, 0.f, kFarCamZ);
        DepthFusionInput v;
        v.depth = lfs::core::Tensor::full({size_t(kH), size_t(kW)}, kFarDepth, lfs::core::Device::CPU);
        v.confidence = lfs::core::Tensor::full({size_t(kH), size_t(kW)}, 1.0f, lfs::core::Device::CPU);
        v.normal = good_nrm;
        v.rgb = rgb;
        v.width = kW;
        v.height = kH;
        v.fx = kF;
        v.fy = kF;
        v.cx = kCx;
        v.cy = kCy;
        v.rotation = glm::mat3(1.f);
        v.center = cameras.back();
        v.keyframe_id = uint32_t(i);
        v.timestamp = double(i);
        v.monocular = false;
        views.push_back(std::move(v));
    }
    for (int i = 0; i < 2; ++i) {
        cameras.emplace_back(float(i) * 0.01f, 0.f, 3.255f);
        DepthFusionInput v;
        v.depth = lfs::core::Tensor::full({size_t(kH), size_t(kW)}, 0.6975f, lfs::core::Device::CPU);
        v.confidence = lfs::core::Tensor::full({size_t(kH), size_t(kW)}, 0.0f, lfs::core::Device::CPU);
        v.normal = (i % 2 == 0) ? nrm_a : nrm_b;
        v.rgb = rgb;
        v.width = kW;
        v.height = kH;
        v.fx = kF;
        v.fy = kF;
        v.cx = kCx;
        v.cy = kCy;
        v.rotation = glm::mat3(1.f);
        v.center = cameras.back();
        v.keyframe_id = uint32_t(24 + i);
        v.timestamp = double(24 + i);
        v.monocular = false;
        views.push_back(std::move(v));
    }

    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, 4.f}, {1, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);
    std::stop_source stop;
    ASSERT_TRUE(reconstructTsdfSurface(fused, views, /*scene_span=*/4.0f, stop.get_token()));
    const auto pts = fused.points.cpu().contiguous();
    // Prove strictly via BOTH adaptive-level diagnostics AND world-space wall coordinates that:
    //  (1) zero level-0 points survived anywhere (the rejected fine sheet produced no crossings and
    //      the far wall sits outside all level-0 bricks), AND
    //  (2) coarse level-3 crossings survived without a hole in the overlapped center patch.
    EXPECT_EQ(fused.surface_consolidation.tsdf_level_points[0], 0u);
    EXPECT_EQ(fused.surface_consolidation.tsdf_level_points[1], 0u);
    EXPECT_EQ(fused.surface_consolidation.tsdf_level_points[2], 0u);
    EXPECT_GT(fused.surface_consolidation.tsdf_level_points[3], 8u);
    size_t fine_rejected_sheet = 0;
    size_t coarse_center_wall = 0;
    for (size_t i = 0; i < pts.shape()[0]; ++i) {
        const float* p = pts.ptr<float>() + 3 * i;
        if (std::abs(p[0]) < 0.08f && std::abs(p[1]) < 0.08f) {
            if (p[2] > 3.935f && p[2] < 3.970f)
                ++fine_rejected_sheet;
            if (p[2] >= 3.980f && p[2] <= 4.020f)
                ++coarse_center_wall;
        }
    }
    EXPECT_EQ(fine_rejected_sheet, 0u);
    EXPECT_GT(coarse_center_wall, 8u);
}

TEST(DepthFusionConsolidation, TsdfSurfaceUsesSourceMedianDepthForFarFieldSeeThroughThreshold) {
    using namespace lfs::slam;
    // Exact source-relative far-field threshold test on a short camera trajectory (scene_span = 0.5 m):
    //   - 3 MVS foreground views see a small foreground patch at z = 1.00 m inside a 1.09 m room
    //     (view median depth = 1.09 m -> 1.5 * 1.09 = 1.635 m > 1.00 m -> NEAR-FIELD -> 1.08 ratio).
    //   - 3 unobstructed views see cleanly through to z = 1.09 m (> 1.00 * 1.08 = 1.08 m, < 1.00 * 1.10 = 1.10 m).
    //   - Angular separation stays < 15 deg so only Rule 1 (see-through) applies:
    //     other_sup = 3 - 1 = 2, min_see = 3 (MVS), see08 = 3 >= 3 && 3 > 2 -> REJECTED!
    //   - Using trajectory span (0.75 * 0.5 = 0.375 m) would falsely mark 1.00 m as far (1.10 ratio -> KEPT).
    constexpr int kW = 64, kH = 64;
    constexpr float kF = 160.f, kCx = 32.f, kCy = 32.f;
    auto rgb = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.data_ptr(), 150, rgb.bytes());
    std::vector<float> nrm_v(kW * kH * 3, 0.f);
    for (int i = 0; i < kW * kH; ++i)
        nrm_v[3 * i + 2] = -1.f;
    const auto nrm = lfs::core::Tensor::from_vector(nrm_v, {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);

    std::vector<glm::vec3> cameras;
    std::vector<DepthFusionInput> views;
    for (int i = 0; i < 6; ++i) {
        const bool is_fg = (i < 3);
        // Keep all 6 cameras within 0.08 m laterally (< 5 deg parallax at z = 1.0 m).
        const float cx_pos = float(i - 2) * 0.015f;
        cameras.emplace_back(cx_pos, 0.f, 0.f);
        std::vector<float> depth(kW * kH, 1.09f);
        std::vector<float> conf(kW * kH, 1.0f);
        if (is_fg) {
            // Project the same world-space foreground patch (|x| <= 0.045, |y| <= 0.045 at z = 1.00 m)
            // into each foreground camera so all 3 views observe the identical 3D surface.
            for (int y = 0; y < kH; ++y) {
                const float wy = (float(y) - kCy) / kF;
                if (std::abs(wy) > 0.045f)
                    continue;
                for (int x = 0; x < kW; ++x) {
                    const float wx = cx_pos + (float(x) - kCx) / kF;
                    if (std::abs(wx) <= 0.045f)
                        depth[size_t(y) * kW + size_t(x)] = 1.00f;
                }
            }
        }
        DepthFusionInput v;
        v.depth = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.confidence = lfs::core::Tensor::from_vector(conf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.normal = nrm;
        v.rgb = rgb;
        v.width = kW;
        v.height = kH;
        v.fx = kF;
        v.fy = kF;
        v.cx = kCx;
        v.cy = kCy;
        v.rotation = glm::mat3(1.f);
        v.center = cameras.back();
        v.keyframe_id = uint32_t(i);
        v.timestamp = double(i);
        v.monocular = false;
        views.push_back(std::move(v));
    }

    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, 1.09f}, {1, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);
    std::stop_source stop;
    ASSERT_TRUE(reconstructTsdfSurface(fused, views, /*scene_span=*/0.5f, stop.get_token()));
    const auto pts = fused.points.cpu().contiguous();
    size_t fg_ghost_pts = 0;
    size_t bg_wall_pts = 0;
    for (size_t i = 0; i < pts.shape()[0]; ++i) {
        const float* p = pts.ptr<float>() + 3 * i;
        if (std::abs(p[0]) < 0.03f && std::abs(p[1]) < 0.03f && p[2] < 1.035f)
            ++fg_ghost_pts;
        if (p[2] > 1.06f && p[2] < 1.12f)
            ++bg_wall_pts;
    }
    EXPECT_EQ(fg_ghost_pts, 0u);
    EXPECT_GT(bg_wall_pts, 64u);
}

TEST(DepthFusionConsolidation, TsdfSurfaceClassifiesFarFieldFromSourceDepthNotShiftedCrossing) {
    using namespace lfs::slam;
    // Boundary-crossing regression:
    //   - 3 MVS foreground views observe a central patch at measured depth z = 1.00 m while their
    //     view median depth is 0.668 m (far-field cutoff 1.5 * 0.668 = 1.002 m > 1.00 m -> NEAR-FIELD,
    //     1.08 see-through threshold).
    //   - 3 unobstructed MVS views observe z = 1.09 m through the same patch (> 1.08 * 1.00, < 1.10 * 1.0046).
    //   - Free-space carving shifts the TSDF zero-crossing slightly past 1.002 m (~1.0046 m).
    //   - All 6 cameras sit within a 4 cm radius (< 5 deg angular separation) so wide-parallax veto
    //     cannot rescue a misclassified crossing.
    //   - Classifying far-field from measured obs_z (matching initial fusion) keeps the patch near-field
    //     and rejects the transient foreground ghost; classifying from reconstructed pc.z falsely keeps it.
    constexpr int kW = 64, kH = 64;
    constexpr float kF = 160.f, kCx = 32.f, kCy = 32.f;
    auto rgb = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.data_ptr(), 150, rgb.bytes());
    std::vector<float> nrm_v(kW * kH * 3, 0.f);
    for (int i = 0; i < kW * kH; ++i)
        nrm_v[3 * i + 2] = -1.f;
    const auto nrm = lfs::core::Tensor::from_vector(nrm_v, {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);

    std::vector<glm::vec3> cameras;
    std::vector<DepthFusionInput> views;
    for (int i = 0; i < 6; ++i) {
        const bool is_fg = (i < 3);
        const float angle = float(i) * (2.f * 3.14159265f / 6.f);
        cameras.emplace_back(0.04f * std::cos(angle), 0.04f * std::sin(angle), 0.f);
        std::vector<float> depth(kW * kH, 1.09f);
        std::vector<float> conf(kW * kH, 1.0f);
        if (is_fg) {
            // Set outer surround (>55% of image pixels) to 0.668 m so the view median depth is 0.668 m
            // (1.5 * 0.668 = 1.002 m) while the central world-space patch sits at z = 1.000 m.
            for (int y = 0; y < kH; ++y) {
                const float wy = cameras.back().y + (float(y) - kCy) / kF;
                for (int x = 0; x < kW; ++x) {
                    const float wx = cameras.back().x + (float(x) - kCx) / kF;
                    if (std::abs(wx) <= 0.045f && std::abs(wy) <= 0.045f)
                        depth[size_t(y) * kW + size_t(x)] = 1.00f;
                    else if (x < 16 || x >= kW - 16 || y < 12 || y >= kH - 12)
                        depth[size_t(y) * kW + size_t(x)] = 0.668f;
                }
            }
        }
        DepthFusionInput v;
        v.depth = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.confidence = lfs::core::Tensor::from_vector(conf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.normal = nrm;
        v.rgb = rgb;
        v.width = kW;
        v.height = kH;
        v.fx = kF;
        v.fy = kF;
        v.cx = kCx;
        v.cy = kCy;
        v.rotation = glm::mat3(1.f);
        v.center = cameras.back();
        v.keyframe_id = uint32_t(i);
        v.timestamp = double(i);
        v.monocular = false;
        views.push_back(std::move(v));
    }

    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, 1.09f}, {1, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);
    std::stop_source stop;
    ASSERT_TRUE(reconstructTsdfSurface(fused, views, /*scene_span=*/0.5f, stop.get_token()));
    const auto pts = fused.points.cpu().contiguous();
    size_t fg_ghost_pts = 0;
    size_t bg_wall_pts = 0;
    for (size_t i = 0; i < pts.shape()[0]; ++i) {
        const float* p = pts.ptr<float>() + 3 * i;
        if (std::abs(p[0]) < 0.03f && std::abs(p[1]) < 0.03f && p[2] > 0.90f && p[2] < 1.04f)
            ++fg_ghost_pts;
        if (std::abs(p[0]) < 0.08f && std::abs(p[1]) < 0.08f && p[2] > 1.06f && p[2] < 1.12f)
            ++bg_wall_pts;
    }
    EXPECT_EQ(fg_ghost_pts, 0u);
    EXPECT_GT(bg_wall_pts, 16u);
}

TEST(DepthFusionConsolidation, TsdfSurfaceOverlappingRectifiedFacesAreOrderIndependent) {
    using namespace lfs::slam;
    // Two supporting physical photographs + two non-grazing contradictory photographs (no wide
    // parallax, near-field). Physical photo 0 has two overlapping rectified faces observing the
    // same foreground patch at z = 1.00 m with different MVS confidence (0.0 vs 1.0). Physical
    // photo 1 has confidence 0.0. Because physical photo 0 has an MVS-supported face (min_see = 3
    // vs 2 see-through views), the patch must survive identically under BOTH (0, 1) and (1, 0) orders.
    constexpr int kW = 64, kH = 64;
    constexpr float kF = 160.f, kCx = 32.f, kCy = 32.f;
    auto rgb = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.data_ptr(), 150, rgb.bytes());
    std::vector<float> nrm_v(kW * kH * 3, 0.f);
    for (int i = 0; i < kW * kH; ++i)
        nrm_v[3 * i + 2] = -1.f;
    const auto nrm = lfs::core::Tensor::from_vector(nrm_v, {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);

    auto run_order = [&](const float first_face_conf, const float second_face_conf) -> size_t {
        std::vector<glm::vec3> cameras;
        std::vector<DepthFusionInput> views;
        auto add_view = [&](const float x_pos, const double ts, const bool fg, const float fg_conf) {
            cameras.emplace_back(x_pos, 0.f, 0.f);
            std::vector<float> depth(kW * kH, 1.50f);
            std::vector<float> conf(kW * kH, 1.0f);
            if (fg) {
                for (int y = 22; y <= 42; ++y) {
                    for (int x = 22; x <= 42; ++x) {
                        depth[size_t(y) * kW + size_t(x)] = 1.00f;
                        conf[size_t(y) * kW + size_t(x)] = fg_conf;
                    }
                }
            }
            DepthFusionInput v;
            v.depth = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
            v.confidence = lfs::core::Tensor::from_vector(conf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
            v.normal = nrm;
            v.rgb = rgb;
            v.width = kW;
            v.height = kH;
            v.fx = kF;
            v.fy = kF;
            v.cx = kCx;
            v.cy = kCy;
            v.rotation = glm::mat3(1.f);
            v.center = cameras.back();
            v.keyframe_id = uint32_t(views.size());
            v.timestamp = ts;
            v.lens_index = 0;
            v.monocular = false;
            views.push_back(std::move(v));
        };
        // Physical photo 0 (ts = 0.0): two overlapping rectified faces with differing confidence.
        add_view(-0.02f, 0.0, /*fg=*/true, first_face_conf);
        add_view(-0.02f, 0.0, /*fg=*/true, second_face_conf);
        // Physical photo 1 (ts = 1.0): unrefined foreground supporter (conf = 0.0).
        add_view(-0.01f, 1.0, /*fg=*/true, 0.0f);
        // Physical photos 2 & 3 (ts = 2.0, 3.0): two non-grazing see-through views at z = 1.50 m
        // within < 5 deg parallax so wide-parallax rule does not trigger.
        add_view(0.01f, 2.0, /*fg=*/false, 1.0f);
        add_view(0.02f, 3.0, /*fg=*/false, 1.0f);

        DepthFusionResult fused;
        fused.points = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, 1.5f}, {1, 3}, lfs::core::Device::CUDA);
        fused.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
        fused.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);
        std::stop_source stop;
        EXPECT_TRUE(reconstructTsdfSurface(fused, views, /*scene_span=*/2.0f, stop.get_token()));
        const auto pts = fused.points.cpu().contiguous();
        size_t fg_pts = 0;
        for (size_t i = 0; i < pts.shape()[0]; ++i) {
            const float* p = pts.ptr<float>() + 3 * i;
            if (std::abs(p[0]) < 0.04f && std::abs(p[1]) < 0.04f && p[2] > 0.95f && p[2] < 1.05f)
                ++fg_pts;
        }
        return fg_pts;
    };

    const size_t order_01 = run_order(0.0f, 1.0f);
    const size_t order_10 = run_order(1.0f, 0.0f);
    EXPECT_GT(order_01, 4u);
    EXPECT_EQ(order_01, order_10);
}

TEST(DepthFusionConsolidation, TsdfSurfaceIsBitwiseDeterministicAcrossRepeatedRuns) {
    using namespace lfs::slam;
    constexpr int kW = 64, kH = 64;
    constexpr float kF = 60.f, kCx = 32.f, kCy = 32.f;
    const glm::vec3 world_origin(12000.f, -8000.f, 5000.f);
    auto rgb = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.data_ptr(), 150, rgb.bytes());
    std::vector<float> nrm_v(kW * kH * 3, 0.f);
    for (int i = 0; i < kW * kH; ++i)
        nrm_v[3 * i + 2] = -1.f;
    const auto nrm = lfs::core::Tensor::from_vector(nrm_v, {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);

    std::vector<DepthFusionInput> views;
    for (int i = 0; i < 12; ++i) {
        std::vector<float> depth(kW * kH, 2.0f + 0.01f * float(i % 3));
        std::vector<float> conf(kW * kH, 1.0f);
        DepthFusionInput v;
        v.depth = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.confidence = lfs::core::Tensor::from_vector(conf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.normal = nrm;
        v.rgb = rgb;
        v.width = kW;
        v.height = kH;
        v.fx = kF;
        v.fy = kF;
        v.cx = kCx;
        v.cy = kCy;
        v.rotation = glm::mat3(1.f);
        v.center = world_origin + glm::vec3(float(i - 6) * 0.08f, float(i % 2) * 0.03f, 0.f);
        v.keyframe_id = uint32_t(i);
        v.timestamp = double(i);
        v.monocular = false;
        views.push_back(std::move(v));
    }

    auto run_once = [&]() {
        DepthFusionResult res;
        std::stop_source stop;
        EXPECT_TRUE(reconstructTsdfSurface(res, views, /*scene_span=*/2.0f, stop.get_token()));
        return std::tuple{res.points.cpu().contiguous(), res.normals.cpu().contiguous(), res.colors.cpu().contiguous()};
    };
    const auto [p0, n0, c0] = run_once();
    const auto [p1, n1, c1] = run_once();
    ASSERT_GT(p0.shape()[0], 128u);
    ASSERT_EQ(p0.shape(), p1.shape());
    ASSERT_EQ(n0.shape(), n1.shape());
    ASSERT_EQ(c0.shape(), c1.shape());
    EXPECT_EQ(std::memcmp(p0.data_ptr(), p1.data_ptr(), p0.bytes()), 0);
    EXPECT_EQ(std::memcmp(n0.data_ptr(), n1.data_ptr(), n0.bytes()), 0);
    EXPECT_EQ(std::memcmp(c0.data_ptr(), c1.data_ptr(), c0.bytes()), 0);
}

TEST(DepthFusionConsolidation, TsdfSurfaceSkipsDepthOnlyInputsWithoutRgb) {
    using namespace lfs::slam;
    constexpr int kW = 64, kH = 64;
    std::vector<DepthFusionInput> views;
    for (int i = 0; i < 4; ++i) {
        DepthFusionInput v;
        v.depth = lfs::core::Tensor::full({size_t(kH), size_t(kW)}, 2.0f, lfs::core::Device::CPU);
        v.width = kW;
        v.height = kH;
        v.fx = 60.f;
        v.fy = 60.f;
        v.cx = 32.f;
        v.cy = 32.f;
        v.rotation = glm::mat3(1.f);
        v.center = {float(i) * 0.1f, 0.f, 0.f};
        v.timestamp = double(i);
        views.push_back(std::move(v));
    }
    DepthFusionResult res;
    res.points = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, 2.f}, {1, 3}, lfs::core::Device::CUDA);
    res.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
    res.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);
    std::stop_source stop;
    EXPECT_FALSE(reconstructTsdfSurface(res, views, /*scene_span=*/2.0f, stop.get_token()));
    EXPECT_EQ(res.points.shape()[0], 1u);
}

TEST(DepthFusionConsolidation, TsdfSurfaceLargeWorldOffsetFrustumEquivalence) {
    using namespace lfs::slam;
    constexpr int kW = 64, kH = 64;
    constexpr float kFocal = 1000.f;
    constexpr float kDepth = 0.5f;
    const auto run_at_offset = [&](const glm::vec3& offset) {
        std::vector<DepthFusionInput> views;
        for (int i = 0; i < 4; ++i) {
            DepthFusionInput v;
            v.depth = lfs::core::Tensor::full({size_t(kH), size_t(kW)}, kDepth, lfs::core::Device::CPU);
            v.rgb = lfs::core::Tensor::full({size_t(kH), size_t(kW), 3}, 140.f, lfs::core::Device::CPU)
                        .to(lfs::core::DataType::UInt8);
            v.width = kW;
            v.height = kH;
            v.fx = kFocal;
            v.fy = kFocal;
            v.cx = 32.f;
            v.cy = 32.f;
            v.rotation = glm::mat3(1.f);
            v.center = offset + glm::vec3{float(i - 1) * 0.002f, 0.f, 0.f};
            v.timestamp = double(i);
            v.monocular = true;
            views.push_back(std::move(v));
        }
        DepthFusionResult res;
        std::stop_source stop;
        EXPECT_TRUE(reconstructTsdfSurface(res, views, /*scene_span=*/0.5f, stop.get_token()));
        return res.points.cpu().contiguous();
    };
    const auto near_origin = run_at_offset({0.f, 0.f, 0.f});
    const auto far_offset = run_at_offset({12000.f, -8000.f, 4000.f});
    ASSERT_GT(near_origin.shape()[0], 128u);
    ASSERT_GT(far_offset.shape()[0], 128u);
    // Conservative camera-relative frustum culling must recover comparable surface coverage at 12 km offset.
    EXPECT_NEAR(double(far_offset.shape()[0]), double(near_origin.shape()[0]),
                0.08 * double(near_origin.shape()[0]));
}

TEST(DepthFusionConsolidation, TsdfSurfaceMixedRgbMaterializeDepthAndInvalidDepthOnlyViews) {
    using namespace lfs::slam;
    constexpr int kW = 64, kH = 64;
    std::vector<DepthFusionInput> views;
    // Invalid depth-only view (width=0, no RGB) must be skipped rather than aborting valid RGB views.
    {
        DepthFusionInput bad_depth_only;
        bad_depth_only.width = 0;
        bad_depth_only.height = 0;
        bad_depth_only.fx = 0.f;
        bad_depth_only.fy = 0.f;
        views.push_back(std::move(bad_depth_only));
    }
    // RGB-capable views exposing only materialize_depth + materialize_rgb (no materialize_depth_normal).
    const auto depth_cpu = lfs::core::Tensor::full({size_t(kH), size_t(kW)}, 2.0f, lfs::core::Device::CPU);
    const auto rgb_cpu =
        lfs::core::Tensor::full({size_t(kH), size_t(kW), 3}, 180.f, lfs::core::Device::CPU)
            .to(lfs::core::DataType::UInt8);
    for (int i = 0; i < 4; ++i) {
        DepthFusionInput v;
        v.width = kW;
        v.height = kH;
        v.fx = 60.f;
        v.fy = 60.f;
        v.cx = 32.f;
        v.cy = 32.f;
        v.rotation = glm::mat3(1.f);
        v.center = {float(i) * 0.12f, 0.f, 0.f};
        v.timestamp = double(i);
        v.monocular = true;
        v.materialize_depth = [depth_cpu] { return depth_cpu; };
        v.materialize_rgb = [rgb_cpu] { return rgb_cpu; };
        views.push_back(std::move(v));
    }
    DepthFusionResult res;
    std::stop_source stop;
    EXPECT_TRUE(reconstructTsdfSurface(res, views, /*scene_span=*/2.0f, stop.get_token()));
    EXPECT_GT(res.points.shape()[0], 128u);
}

TEST(DepthFusionConsolidation, TsdfSurfaceRejectsOversizedPhysicalGroupAboveUploadCap) {
    using namespace lfs::slam;
    constexpr int kW = 1280, kH = 1280;
    const auto depth_cpu = lfs::core::Tensor::full({size_t(kH), size_t(kW)}, 2.0f, lfs::core::Device::CPU);
    const auto rgb_cpu =
        lfs::core::Tensor::full({size_t(kH), size_t(kW), 3}, 128.f, lfs::core::Device::CPU)
            .to(lfs::core::DataType::UInt8);
    std::atomic<int> depth_calls{0};
    std::atomic<int> rgb_calls{0};
    std::vector<DepthFusionInput> views;
    // 4 faces in one physical group at 1280x1280 * 24 B = 150 MiB > 128 MiB upload cap.
    for (int p = 0; p < 2; ++p) {
        for (int face = 0; face < 4; ++face) {
            DepthFusionInput v;
            v.width = kW;
            v.height = kH;
            v.fx = 640.f;
            v.fy = 640.f;
            v.cx = 640.f;
            v.cy = 640.f;
            v.rotation = glm::mat3(1.f);
            v.center = {float(p) * 0.1f, 0.f, 0.f};
            v.timestamp = double(p);
            v.lens_index = 0;
            v.materialize_depth = [&depth_calls, depth_cpu]() -> lfs::core::Tensor {
                depth_calls.fetch_add(1, std::memory_order_relaxed);
                return depth_cpu;
            };
            v.materialize_rgb = [&rgb_calls, rgb_cpu]() -> lfs::core::Tensor {
                rgb_calls.fetch_add(1, std::memory_order_relaxed);
                return rgb_cpu;
            };
            views.push_back(std::move(v));
        }
    }
    DepthFusionResult res;
    std::stop_source stop;
    EXPECT_FALSE(reconstructTsdfSurface(res, views, /*scene_span=*/4.0f, stop.get_token()));
    EXPECT_EQ(depth_calls.load(), 0);
    EXPECT_EQ(rgb_calls.load(), 0);
}

TEST(DepthFusionConsolidation, TsdfSurfaceAcceptsMixedResolutionPhysicalGroupsWithinUploadCap) {
    using namespace lfs::slam;
    // Group A: 1 face at 1920x1080 (~47.5 MiB). Group B: 4 faces at 640x640 (~37.5 MiB total).
    // Each physical group individually fits under the 128 MiB cap even though 4 * 47.5 MiB would not.
    const auto depth_a = lfs::core::Tensor::full({1080u, 1920u}, 2.0f, lfs::core::Device::CPU);
    const auto rgb_a =
        lfs::core::Tensor::full({1080u, 1920u, 3u}, 140.f, lfs::core::Device::CPU).to(lfs::core::DataType::UInt8);
    const auto depth_b = lfs::core::Tensor::full({640u, 640u}, 2.0f, lfs::core::Device::CPU);
    const auto rgb_b =
        lfs::core::Tensor::full({640u, 640u, 3u}, 140.f, lfs::core::Device::CPU).to(lfs::core::DataType::UInt8);

    std::vector<DepthFusionInput> views;
    {
        DepthFusionInput v;
        v.width = 1920;
        v.height = 1080;
        v.fx = 1000.f;
        v.fy = 1000.f;
        v.cx = 960.f;
        v.cy = 540.f;
        v.rotation = glm::mat3(1.f);
        v.center = {0.f, 0.f, 0.f};
        v.timestamp = 0.0;
        v.lens_index = 0;
        v.monocular = true;
        v.materialize_depth = [depth_a] { return depth_a; };
        v.materialize_rgb = [rgb_a] { return rgb_a; };
        views.push_back(std::move(v));
    }
    for (int face = 0; face < 4; ++face) {
        DepthFusionInput v;
        v.width = 640;
        v.height = 640;
        v.fx = 500.f;
        v.fy = 500.f;
        v.cx = 320.f;
        v.cy = 320.f;
        v.rotation = glm::mat3(1.f);
        v.center = {0.10f, 0.f, 0.f};
        v.timestamp = 1.0;
        v.lens_index = 0;
        v.monocular = true;
        v.materialize_depth = [depth_b] { return depth_b; };
        v.materialize_rgb = [rgb_b] { return rgb_b; };
        views.push_back(std::move(v));
    }
    DepthFusionResult res;
    std::stop_source stop;
    EXPECT_TRUE(reconstructTsdfSurface(res, views, /*scene_span=*/2.0f, stop.get_token()));
    EXPECT_GT(res.points.shape()[0], 128u);
}

TEST(DepthFusionConsolidation, TsdfSurfaceMultiBatchSlotReuseOverflowAndMidRunCancellation) {
    using namespace lfs::slam;
    constexpr int kW = 48, kH = 48;
    const auto depth_cpu = lfs::core::Tensor::full({size_t(kH), size_t(kW)}, 2.0f, lfs::core::Device::CPU);
    const auto rgb_cpu =
        lfs::core::Tensor::full({size_t(kH), size_t(kW), 3}, 120.f, lfs::core::Device::CPU)
            .to(lfs::core::DataType::UInt8);

    // 54 views produce 3 batches (24 + 24 + 6), forcing double-buffered upload slot reuse.
    // When force_coord_overflow is enabled, the first two views sit 15 km away so Pass 1 triggers
    // kCoordOverflow, exercising pinned overflow lookahead and deterministic retry coarsening.
    std::atomic<int> v26_calls{0};
    const auto make_views = [&](const bool force_coord_overflow, std::stop_source* cancel_midrun) {
        std::vector<DepthFusionInput> views;
        views.reserve(54);
        for (int i = 0; i < 54; ++i) {
            DepthFusionInput v;
            v.width = kW;
            v.height = kH;
            v.fx = 1500.f;
            v.fy = 1500.f;
            v.cx = 24.f;
            v.cy = 24.f;
            v.rotation = glm::mat3(1.f);
            if (force_coord_overflow && i < 2)
                v.center = {15000.f + float(i) * 0.004f, 0.f, 0.f};
            else
                v.center = {float(i - 27) * 0.004f, 0.f, 0.f};
            v.timestamp = double(i);
            v.monocular = true;
            if (cancel_midrun && i == 26) {
                v.materialize_depth = [depth_cpu, cancel_midrun, &v26_calls] {
                    // First call happens during depth probing; cancel on the second call inside
                    // Pass 1 batch 1 while batch 0 is in flight with live upload slots and pinned snapshots.
                    if (v26_calls.fetch_add(1, std::memory_order_relaxed) == 1)
                        cancel_midrun->request_stop();
                    return depth_cpu;
                };
            } else {
                v.materialize_depth = [depth_cpu] { return depth_cpu; };
            }
            v.materialize_rgb = [rgb_cpu] { return rgb_cpu; };
            views.push_back(std::move(v));
        }
        return views;
    };

    // 1. Multi-batch slot reuse with real kCoordOverflow + retry must succeed deterministically.
    const auto run_overflow = [&] {
        auto views = make_views(/*force_coord_overflow=*/true, nullptr);
        DepthFusionResult res;
        std::stop_source stop;
        EXPECT_TRUE(reconstructTsdfSurface(res, views, /*scene_span=*/2.0f, stop.get_token()));
        EXPECT_GT(res.voxel_size, 0.0035f); // Coarsened from 0.0025 m across kCoordOverflow retries.
        return res.points.cpu().contiguous();
    };
    const auto p0 = run_overflow();
    const auto p1 = run_overflow();
    ASSERT_GT(p0.shape()[0], 128u);
    ASSERT_EQ(p0.shape(), p1.shape());
    EXPECT_EQ(std::memcmp(p0.data_ptr(), p1.data_ptr(), p0.bytes()), 0);

    // 2. Symmetric all-out-of-range fixture guarantees demanded == 0 on attempts 0 and 1
    //    regardless of GPU block scheduling, verifying deterministic kCoordOverflow retry.
    {
        std::vector<DepthFusionInput> sym_views;
        const float xs[4] = {-15000.f, -15000.004f, 15000.f, 15000.004f};
        for (int i = 0; i < 4; ++i) {
            DepthFusionInput v;
            v.width = kW;
            v.height = kH;
            v.fx = 1500.f;
            v.fy = 1500.f;
            v.cx = 24.f;
            v.cy = 24.f;
            v.rotation = glm::mat3(1.f);
            v.center = {xs[i], 0.f, 0.f};
            v.timestamp = double(i);
            v.monocular = true;
            v.materialize_depth = [depth_cpu] { return depth_cpu; };
            v.materialize_rgb = [rgb_cpu] { return rgb_cpu; };
            sym_views.push_back(std::move(v));
        }
        DepthFusionResult sym_res;
        std::stop_source stop;
        EXPECT_TRUE(reconstructTsdfSurface(sym_res, sym_views, /*scene_span=*/2.0f, stop.get_token()));
        EXPECT_GT(sym_res.voxel_size, 0.0035f);
        EXPECT_GT(sym_res.points.shape()[0], 64u);
    }

    // 3. Mid-reconstruction cancellation triggered during Pass 1 batch 1 must abort cleanly
    //    without overwriting the existing point cloud, normals, or colors.
    std::stop_source stop;
    auto views = make_views(/*force_coord_overflow=*/false, &stop);
    DepthFusionResult cancelled;
    cancelled.points = lfs::core::Tensor::from_vector(std::vector<float>{1.f, 2.f, 3.f}, {1, 3}, lfs::core::Device::CUDA);
    cancelled.normals = lfs::core::Tensor::from_vector(std::vector<float>{0.f, 0.f, -1.f}, {1, 3}, lfs::core::Device::CUDA);
    cancelled.colors = lfs::core::Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f}, {1, 3}, lfs::core::Device::CUDA);
    EXPECT_FALSE(reconstructTsdfSurface(cancelled, views, /*scene_span=*/2.0f, stop.get_token()));
    EXPECT_EQ(v26_calls.load(), 2);
    EXPECT_TRUE(stop.stop_requested());
    ASSERT_EQ(cancelled.points.shape()[0], 1u);
    ASSERT_EQ(cancelled.normals.shape()[0], 1u);
    ASSERT_EQ(cancelled.colors.shape()[0], 1u);
    const auto cp = cancelled.points.cpu().contiguous();
    const auto cn = cancelled.normals.cpu().contiguous();
    const auto cc = cancelled.colors.cpu().contiguous();
    EXPECT_FLOAT_EQ(cp.ptr<float>()[0], 1.f);
    EXPECT_FLOAT_EQ(cp.ptr<float>()[1], 2.f);
    EXPECT_FLOAT_EQ(cp.ptr<float>()[2], 3.f);
    EXPECT_FLOAT_EQ(cn.ptr<float>()[2], -1.f);
    EXPECT_FLOAT_EQ(cc.ptr<float>()[0], 0.5f);
}

TEST(DepthFusionConsolidation, ValidatedDepthCorrectionWorksWithDepthOnlyMaterializerInTsdf) {
    using namespace lfs::slam;
    constexpr int kW = 128, kH = 128;
    constexpr float kF = 110.f, kCx = 64.f, kCy = 64.f;
    const size_t pixels = size_t(kW) * size_t(kH);
    std::vector<float> seed(pixels, 0.f), depth(pixels, 0.f), conf(pixels, 0.f);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const size_t idx = size_t(y) * size_t(kW) + size_t(x);
            const double inv_true = 0.30 + 0.14 * (double(y) / kH) + 0.08 * (double(x) / kW);
            const double z_true = 1.0 / inv_true;
            const double z_seed = 1.0 / ((inv_true - 0.04) / 0.88);
            seed[idx] = float(z_seed);
            const bool is_mvs = (x % 4 == 0 && y % 4 == 0);
            conf[idx] = is_mvs ? 1.0f : 0.0f;
            depth[idx] = float(is_mvs ? z_true : z_seed);
        }
    }
    const auto depth_tensor = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    const auto conf_tensor = lfs::core::Tensor::from_vector(conf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    const auto rgb_tensor =
        lfs::core::Tensor::full({size_t(kH), size_t(kW), 3}, 135.f, lfs::core::Device::CPU)
            .to(lfs::core::DataType::UInt8);
    std::vector<DepthFusionInput> views;
    CameraSample cam;
    for (int i = 0; i < 3; ++i) {
        DepthFusionInput input;
        input.width = kW;
        input.height = kH;
        input.fx = kF;
        input.fy = kF;
        input.cx = kCx;
        input.cy = kCy;
        input.rotation = glm::mat3(1.f);
        input.center = {float(i) * 0.12f, 0.f, 0.f};
        input.timestamp = double(i);
        input.monocular = true;
        input.confidence = conf_tensor;
        // Expose only materialize_depth + materialize_rgb (no materialize_depth_normal, no eager depth).
        input.materialize_depth = [depth_tensor] { return depth_tensor; };
        input.materialize_rgb = [rgb_tensor] { return rgb_tensor; };
        const auto report =
            applyValidatedLearnedDepthCorrection(input, cam, seed, /*refresh_mvs_normals_when_rejected=*/false);
        ASSERT_TRUE(report.accepted);
        const auto [out_d, out_n] = input.materialize_depth_normal();
        ASSERT_TRUE(out_d.is_valid());
        ASSERT_TRUE(out_n.is_valid());
        views.push_back(std::move(input));
    }
    DepthFusionResult res;
    std::stop_source stop;
    EXPECT_TRUE(reconstructTsdfSurface(res, views, /*scene_span=*/4.0f, stop.get_token()));
    EXPECT_GT(res.points.shape()[0], 128u);
}

TEST(DepthFusionConsolidation, ValidatedDepthCorrectionRecomputesMonocularNormals) {
    using namespace lfs::slam;
    constexpr int kW = 128, kH = 128;
    constexpr float kF = 110.f, kCx = 64.f, kCy = 64.f;
    const size_t pixels = size_t(kW) * size_t(kH);
    std::vector<float> seed(pixels, 0.f), depth(pixels, 0.f), conf(pixels, 0.f);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const size_t idx = size_t(y) * size_t(kW) + size_t(x);
            const double inv_true = 0.30 + 0.14 * (double(y) / kH) + 0.08 * (double(x) / kW);
            const double z_true = 1.0 / inv_true;
            const double z_seed = 1.0 / ((inv_true - 0.04) / 0.88);
            seed[idx] = float(z_seed);
            const bool is_mvs = (x % 4 == 0 && y % 4 == 0);
            conf[idx] = is_mvs ? 1.0f : 0.0f;
            depth[idx] = float(is_mvs ? z_true : z_seed);
        }
    }
    const auto depth_tensor = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    const auto zero_normals = lfs::core::Tensor::zeros({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);
    DepthFusionInput input;
    input.width = kW;
    input.height = kH;
    input.fx = kF;
    input.fy = kF;
    input.cx = kCx;
    input.cy = kCy;
    input.monocular = true;
    input.confidence = lfs::core::Tensor::from_vector(conf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    input.materialize_depth_normal = [depth_tensor, zero_normals] {
        return std::pair{depth_tensor, zero_normals};
    };
    CameraSample cam;
    const auto report = applyValidatedLearnedDepthCorrection(input, cam, seed, /*refresh_mvs_normals_when_rejected=*/false);
    ASSERT_TRUE(report.accepted);
    const auto [out_d, out_n] = input.materialize_depth_normal();
    ASSERT_TRUE(out_d.is_valid());
    ASSERT_TRUE(out_n.is_valid());
    const float* np = out_n.ptr<float>();
    const size_t mid = size_t(kH / 2) * size_t(kW) + size_t(kW / 2);
    const float nx = np[3 * mid + 0], ny = np[3 * mid + 1], nz = np[3 * mid + 2];
    const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
    EXPECT_NEAR(nlen, 1.0f, 1e-3f);
    EXPECT_LT(nz, -0.5f);
}

TEST(DepthFusionConsolidation, ValidatedDepthCorrectionPreservesPlanarStraightnessStratifiesAnchorsAndStaysLazy) {
    using namespace lfs::slam;
    constexpr int kW = 256, kH = 256;
    constexpr float kF = 180.f, kCx = 128.f, kCy = 128.f;
    const size_t pixels = size_t(kW) * size_t(kH);

    // True slanted floor/wall plane: 1/z_true = 0.25 + 0.16 * (y/H) + 0.06 * (x/W).
    // Seed depth has inverse-depth scale + shift drift: 1/z_seed = (1/z_true - 0.03) / 0.90.
    // Upper half is 100% MVS-verified (conf=1), lower half has sparse MVS-verified strips so
    // row-major sampling would exhaust all anchors in the upper half while stratified sampling
    // must cover both halves.
    std::vector<float> seed(pixels, 0.f);
    std::vector<float> depth(pixels, 0.f);
    std::vector<float> conf(pixels, 0.f);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const size_t idx = size_t(y) * size_t(kW) + size_t(x);
            const double inv_true = 0.25 + 0.16 * (double(y) / kH) + 0.06 * (double(x) / kW);
            const double z_true = 1.0 / inv_true;
            const double inv_seed = (inv_true - 0.03) / 0.90;
            const double z_seed = 1.0 / inv_seed;
            seed[idx] = float(z_seed);
            const bool is_mvs = (y < kH / 2) || (y >= kH / 2 && (x % 8 == 0) && (y % 8 == 0));
            conf[idx] = is_mvs ? 1.0f : 0.0f;
            depth[idx] = float(is_mvs ? z_true : z_seed);
        }
    }

    const auto depth_tensor = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    const auto normal_tensor = lfs::core::Tensor::zeros({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);
    DepthFusionInput input;
    input.width = kW;
    input.height = kH;
    input.fx = kF;
    input.fy = kF;
    input.cx = kCx;
    input.cy = kCy;
    input.monocular = false;
    input.confidence = lfs::core::Tensor::from_vector(conf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    input.materialize_depth_normal = [depth_tensor, normal_tensor] {
        return std::pair{depth_tensor, normal_tensor};
    };

    CameraSample cam;
    const auto report = applyValidatedLearnedDepthCorrection(input, cam, seed, /*refresh_mvs_normals_when_rejected=*/true);
    EXPECT_TRUE(report.accepted);
    EXPECT_FALSE(report.used_field);
    EXPECT_GT(report.lower_half_mvs_samples, 50u);
    EXPECT_LT(report.val_error_after, 0.015);
    EXPECT_LT(report.planar_residual_after, 5e-4);

    // Must remain lazy (no retained dense depth/normal tensors).
    EXPECT_FALSE(input.depth.is_valid());
    EXPECT_FALSE(input.normal.is_valid());
    ASSERT_TRUE(bool(input.materialize_depth));
    ASSERT_TRUE(bool(input.materialize_depth_normal));

    // Materialized lower-half unrefined slanted plane must stay straight (zero inverse-depth curvature).
    const auto out_d = input.materialize_depth();
    ASSERT_TRUE(out_d.is_valid());
    const float* od = out_d.ptr<float>();
    double max_curv = 0.0;
    for (int y = kH / 2 + 12; y < kH - 12; y += 8) {
        for (int x = 12; x < kW - 12; x += 8) {
            if (conf[size_t(y) * kW + x] > 0.f || conf[size_t(y) * kW + (x - 4)] > 0.f ||
                conf[size_t(y) * kW + (x + 4)] > 0.f)
                continue;
            const double dl = 1.0 / double(od[size_t(y) * kW + (x - 4)]);
            const double dc = 1.0 / double(od[size_t(y) * kW + x]);
            const double dr = 1.0 / double(od[size_t(y) * kW + (x + 4)]);
            max_curv = std::max(max_curv, std::abs(dl - 2.0 * dc + dr) / dc);
        }
    }
    EXPECT_LT(max_curv, 2e-4);

    // Negative gate check: when unrefined depth already matches MVS seamlessly across the
    // boundary, a conflicting seed scale must be rejected by the boundary-discontinuity gate
    // so untouched MVS boundaries are never torn apart.
    DepthFusionInput reject_input;
    reject_input.width = kW;
    reject_input.height = kH;
    reject_input.fx = kF;
    reject_input.fy = kF;
    reject_input.cx = kCx;
    reject_input.cy = kCy;
    reject_input.monocular = false;
    reject_input.confidence = input.confidence;
    std::vector<float> exact_plane(pixels, 0.f);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const size_t idx = size_t(y) * size_t(kW) + size_t(x);
            exact_plane[idx] = float(1.0 / (0.25 + 0.16 * (double(y) / kH) + 0.06 * (double(x) / kW)));
        }
    }
    const auto exact_t = lfs::core::Tensor::from_vector(exact_plane, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    reject_input.materialize_depth_normal = [exact_t, normal_tensor] {
        return std::pair{exact_t, normal_tensor};
    };
    const auto reject_report = applyValidatedLearnedDepthCorrection(
        reject_input, cam, seed, /*refresh_mvs_normals_when_rejected=*/false);
    EXPECT_FALSE(reject_report.accepted);

    // Anti-aliasing & twist planar gate check: 512x512 constant-2m plane with periodic MVS
    // observations every 10th pixel in x and y carrying a smooth spatially varying warp.
    // The nonlinear Stage 2 residual field MUST be rejected so unrefined corners stay planar.
    {
        constexpr int kW5 = 512, kH5 = 512;
        const size_t pix5 = size_t(kW5) * size_t(kH5);
        std::vector<float> seed5(pix5, 2.0f);
        std::vector<float> depth5(pix5, 2.0f);
        std::vector<float> conf5(pix5, 0.0f);
        for (int y = 0; y < kH5; ++y) {
            const double ny = (double(y) / double(kH5 - 1)) * 2.0 - 1.0;
            for (int x = 0; x < kW5; ++x) {
                const double nx = (double(x) / double(kW5 - 1)) * 2.0 - 1.0;
                const size_t idx = size_t(y) * size_t(kW5) + size_t(x);
                if ((x % 10 == 0) && (y % 10 == 0)) {
                    conf5[idx] = 1.0f;
                    // Smooth saddle + bowl residual that Stage 2 would fit and bend corners to ~1.88..2.13 m.
                    depth5[idx] = float(2.0 * std::exp(0.065 * nx * ny + 0.04 * (nx * nx - ny * ny)));
                }
            }
        }
        const auto d5_t = lfs::core::Tensor::from_vector(depth5, {size_t(kH5), size_t(kW5)}, lfs::core::Device::CPU);
        const auto n5_t = lfs::core::Tensor::zeros({size_t(kH5), size_t(kW5), 3}, lfs::core::Device::CPU);
        DepthFusionInput warp_in;
        warp_in.width = kW5;
        warp_in.height = kH5;
        warp_in.fx = 360.f;
        warp_in.fy = 360.f;
        warp_in.cx = 256.f;
        warp_in.cy = 256.f;
        warp_in.monocular = false;
        warp_in.confidence = lfs::core::Tensor::from_vector(conf5, {size_t(kH5), size_t(kW5)}, lfs::core::Device::CPU);
        warp_in.materialize_depth_normal = [d5_t, n5_t] { return std::pair{d5_t, n5_t}; };
        const auto warp_report = applyValidatedLearnedDepthCorrection(
            warp_in, cam, seed5, /*refresh_mvs_normals_when_rejected=*/false);
        EXPECT_FALSE(warp_report.used_field);
        if (warp_report.accepted) {
            const auto out5 = warp_in.materialize_depth();
            ASSERT_TRUE(out5.is_valid());
            const float* p5 = out5.ptr<float>();
            // Corners (unrefined pixels near all 4 corners) must stay equal (flat plane, unbent).
            const float c00 = p5[5 * kW5 + 5];
            const float c01 = p5[5 * kW5 + (kW5 - 5)];
            const float c10 = p5[(kH5 - 5) * kW5 + 5];
            const float c11 = p5[(kH5 - 5) * kW5 + (kW5 - 5)];
            EXPECT_NEAR(c00, c01, 1e-4f);
            EXPECT_NEAR(c00, c10, 1e-4f);
            EXPECT_NEAR(c00, c11, 1e-4f);
        }
    }
}

TEST(DepthFusionConsolidation, VoxelRebuildRejectsSkyContradictedGhost) {
    using namespace lfs::slam;
    constexpr int kW = 64, kH = 64;
    constexpr float kF = 60.f, kCx = 32.f, kCy = 32.f;
    auto rgb = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.data_ptr(), 150, rgb.bytes());
    std::vector<float> nrm_vec(kW * kH * 3, 0.f);
    for (int i = 0; i < kW * kH; ++i)
        nrm_vec[3 * i + 2] = -1.f;
    const auto nrm = lfs::core::Tensor::from_vector(nrm_vec, {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);

    std::vector<DepthFusionInput> views;
    std::vector<lfs::core::Tensor> masks;
    // 2 views see a ghost surface at z = 2.0 on the right half (x > 36),
    // while 4 neighboring views see confirmed open sky on the right half and solid wall on the left half.
    for (int i = 0; i < 6; ++i) {
        std::vector<float> depth(kW * kH, 0.f);
        std::vector<float> sky(kW * kH, 1.f);
        const bool ghost_view = i < 2;
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const float wx = float(i) * 0.08f + (float(x) - kCx) * 2.0f / kF;
                if (wx <= -0.08f) {
                    depth[size_t(y) * kW + x] = 2.0f;
                    sky[size_t(y) * kW + x] = 0.f;
                } else if (ghost_view && wx >= 0.25f && wx <= 0.75f && y >= 8 && y < kH - 8) {
                    depth[size_t(y) * kW + x] = 2.0f;
                    sky[size_t(y) * kW + x] = 0.f;
                }
            }
        }
        masks.push_back(lfs::core::Tensor::from_vector(sky, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU));
        const auto m = masks.back();
        DepthFusionInput v;
        v.depth = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
        v.normal = nrm;
        v.rgb = rgb;
        v.materialize_sky_mask = [m] { return m; };
        v.width = kW;
        v.height = kH;
        v.fx = kF;
        v.fy = kF;
        v.cx = kCx;
        v.cy = kCy;
        v.rotation = glm::mat3(1.f);
        v.center = {float(i) * 0.08f, 0.f, 0.f};
        v.keyframe_id = uint32_t(i);
        v.timestamp = double(i);
        v.monocular = true;
        views.push_back(std::move(v));
    }

    DepthFusionAccumulator acc(DepthFusionConsistency{SurfacePolicy::Balanced});
    std::stop_source stop;
    const auto res = acc.rebuild(views, /*scene_span=*/2.0f, stop.get_token(), {});
    ASSERT_TRUE(res.points.is_valid());
    const auto out_pts = res.points.cpu().contiguous();
    const float* p = out_pts.ptr<float>();
    size_t solid = 0, ghost = 0;
    for (size_t i = 0; i < out_pts.shape()[0]; ++i) {
        if (p[3 * i + 0] < 0.f)
            ++solid;
        else if (p[3 * i + 0] > 0.20f)
            ++ghost;
    }
    EXPECT_GT(solid, 50u);
    EXPECT_EQ(ghost, 0u);
}

TEST(DepthFusionConsolidation, ExcludedInvalidAndEdgeSuppressedViewsDoNotCarveSolidSurface) {
    using namespace lfs::slam;
    constexpr int kW = 128, kH = 128;
    constexpr float kF = 120.f, kCx = 64.f, kCy = 64.f;

    std::vector<glm::vec3> cameras;
    for (int i = 0; i < 16; ++i)
        cameras.push_back({(float(i) - 7.5f) * 0.02f, 0.f, 0.f});

    std::vector<float> pts, nrms, cols;
    for (int iy = -6; iy <= 6; ++iy) {
        for (int ix = -6; ix <= 6; ++ix) {
            pts.insert(pts.end(), {float(ix) * 0.025f, float(iy) * 0.025f, 2.00f});
            nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
            cols.insert(cols.end(), {0.5f, 0.5f, 0.5f});
        }
    }

    // 10 views see the solid surface at z = 2.00; 6 views have depth = 0 (simulating excluded
    // camera regions, invalid depth, or depth-edge suppression) with sky_mask = 0 (not sky).
    auto d_solid = lfs::core::Tensor::from_vector(std::vector<float>(kW * kH, 2.00f),
                                                  {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    auto d_zero = lfs::core::Tensor::from_vector(std::vector<float>(kW * kH, 0.f),
                                                 {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    auto sky_zero_u8 = lfs::core::Tensor::empty({size_t(kH), size_t(kW)}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(sky_zero_u8.data_ptr(), 0, sky_zero_u8.bytes());
    auto rgb = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.data_ptr(), 130, rgb.bytes());
    std::vector<float> nrm_vec(kW * kH * 3, 0.f);
    for (int i = 0; i < kW * kH; ++i)
        nrm_vec[3 * i + 2] = -1.f;
    auto nrm = lfs::core::Tensor::from_vector(nrm_vec, {size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);

    std::vector<DepthFusionInput> views;
    for (size_t c = 0; c < cameras.size(); ++c) {
        DepthFusionInput v;
        v.depth = c < 10 ? d_solid : d_zero;
        v.normal = nrm;
        v.rgb = rgb;
        // Mix views with all-zero UInt8 sky mask and views without a sky mask.
        if (c % 2 == 0)
            v.materialize_sky_mask = [sky_zero_u8] { return sky_zero_u8; };
        v.width = kW;
        v.height = kH;
        v.fx = kF;
        v.fy = kF;
        v.cx = kCx;
        v.cy = kCy;
        v.rotation = glm::mat3(1.f);
        v.center = cameras[c];
        v.keyframe_id = uint32_t(c);
        v.timestamp = double(c);
        v.monocular = true;
        views.push_back(std::move(v));
    }

    const size_t total = pts.size() / 3;
    DepthFusionResult fused;
    fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
    fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
    fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

    SurfaceConsolidationParameters params;
    params.remove_outliers = true;
    params.carve_visibility = true;
    params.carve_photometric = false;
    params.tube_height_fraction = 0.f;

    std::stop_source stop;
    consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params, views);

    EXPECT_EQ(fused.surface_consolidation.carving_see_through_removed, 0u);
    ASSERT_GT(fused.points.shape()[0], 200u);
    const auto pts_after = fused.points.cpu().contiguous();
    const float* pa = pts_after.ptr<float>();
    size_t on_wall = 0;
    for (size_t i = 0; i < pts_after.shape()[0]; ++i) {
        if (std::abs(pa[3 * i + 2] - 2.00f) < 0.03f)
            ++on_wall;
    }
    EXPECT_GT(on_wall, pts_after.shape()[0] * 9u / 10u);

    // Also verify voxel rebuild preserves the solid wall when non-sky views have depth == 0.
    DepthFusionAccumulator acc(DepthFusionConsistency{SurfacePolicy::Balanced});
    const auto rebuilt = acc.rebuild(views, /*scene_span=*/2.0f, stop.get_token(), {});
    ASSERT_TRUE(rebuilt.points.is_valid());
    EXPECT_GT(rebuilt.points.shape()[0], 200u);
}

TEST(DepthFusionConsolidation, BuildConfirmedSkyMaskRejectsEdgeSuppressedExcludedAndInvalidPixels) {
    using namespace lfs::slam;
    constexpr int kW = 64, kH = 64;
    constexpr float kSkyThreshold = 0.30f;

    std::vector<float> sky_prob(size_t(kW) * kH, 0.99f);
    std::vector<float> raw_depth(size_t(kW) * kH, 20.0f);
    std::vector<uint8_t> domain(size_t(kW) * kH, 1u);

    // Foreground block at x in [20..40], y in [20..40] with z = 2.0m creates a sharp depth
    // discontinuity (rel = 9.0 >> 0.06) along its entire 1-pixel outer boundary even when the
    // sky head predicts 0.99 on the adjacent sky pixel.
    for (int y = 20; y <= 40; ++y) {
        for (int x = 20; x <= 40; ++x) {
            raw_depth[size_t(y) * kW + size_t(x)] = 2.0f;
            sky_prob[size_t(y) * kW + size_t(x)] = 0.01f;
        }
    }
    // Excluded camera domain pixel inside interior sky.
    domain[size_t(5) * kW + size_t(5)] = 0u;
    // Invalid zero and NaN depths inside interior sky.
    raw_depth[size_t(5) * kW + size_t(10)] = 0.0f;
    raw_depth[size_t(5) * kW + size_t(15)] = std::numeric_limits<float>::quiet_NaN();
    // Below confirmed-sky cutoff (sky_threshold + 0.045 = 0.345).
    sky_prob[size_t(5) * kW + size_t(20)] = kSkyThreshold;

    const auto mask = buildConfirmedSkyMask(
        sky_prob.data(), raw_depth.data(), domain.data(), kW, kH, kSkyThreshold);
    ASSERT_TRUE(mask != nullptr);
    ASSERT_EQ(mask->size(), size_t(kW) * kH);

    // Interior uniform-depth sky pixel passes.
    EXPECT_EQ((*mask)[size_t(10) * kW + size_t(10)], 1u);
    // Depth-edge-suppressed sky pixels directly bordering the foreground jump are rejected!
    EXPECT_EQ((*mask)[size_t(19) * kW + size_t(30)], 0u);
    EXPECT_EQ((*mask)[size_t(41) * kW + size_t(30)], 0u);
    EXPECT_EQ((*mask)[size_t(30) * kW + size_t(19)], 0u);
    EXPECT_EQ((*mask)[size_t(30) * kW + size_t(41)], 0u);
    // Excluded domain, invalid/NaN depth, and below-cutoff sky pixels are rejected!
    EXPECT_EQ((*mask)[size_t(5) * kW + size_t(5)], 0u);
    EXPECT_EQ((*mask)[size_t(5) * kW + size_t(10)], 0u);
    EXPECT_EQ((*mask)[size_t(5) * kW + size_t(15)], 0u);
    EXPECT_EQ((*mask)[size_t(5) * kW + size_t(20)], 0u);
    // Foreground interior is rejected.
    EXPECT_EQ((*mask)[size_t(30) * kW + size_t(30)], 0u);

    // When every sky pixel is edge-suppressed (checkerboard depth jump), producer returns nullptr.
    std::vector<float> edge_everywhere(size_t(kW) * kH, 20.0f);
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x)
            if ((x + y) & 1)
                edge_everywhere[size_t(y) * kW + size_t(x)] = 2.0f;
    std::vector<float> all_sky(size_t(kW) * kH, 0.99f);
    EXPECT_EQ(buildConfirmedSkyMask(all_sky.data(), edge_everywhere.data(), domain.data(), kW, kH, kSkyThreshold),
              nullptr);
}

TEST(DepthFusionConsolidation, SkyMaskUInt8BinaryAndProbabilityNormalization) {
    using namespace lfs::slam;
    constexpr int kW = 160, kH = 160;
    constexpr float kF = 120.f, kCx = 80.f, kCy = 80.f;

    auto run_case = [&](uint8_t solid_missing_val, uint8_t ghost_sky_val) {
        std::vector<glm::vec3> cameras;
        for (int i = 0; i < 8; ++i)
            cameras.push_back({(float(i) - 3.5f) * 0.05f, 0.f, 0.f});

        std::vector<float> pts, nrms, cols;
        auto push_pt = [&](float x, float y, float z) {
            pts.insert(pts.end(), {x, y, z});
            nrms.insert(nrms.end(), {0.f, 0.f, -1.f});
            cols.insert(cols.end(), {0.5f, 0.5f, 0.5f});
        };
        for (int iy = -6; iy <= 6; ++iy)
            for (int ix = -6; ix <= 6; ++ix)
                push_pt(-0.40f + float(ix) * 0.025f, float(iy) * 0.025f, 2.00f);
        for (int iy = -6; iy <= 6; ++iy)
            for (int ix = -6; ix <= 6; ++ix)
                push_pt(0.40f + float(ix) * 0.025f, float(iy) * 0.025f, 1.40f);

        std::vector<DepthFusionInput> views;
        std::vector<lfs::core::Tensor> sky_holders;
        sky_holders.reserve(cameras.size());
        for (size_t c = 0; c < cameras.size(); ++c) {
            std::vector<float> depth_buf(kW * kH, 0.f);
            auto sky_u8 = lfs::core::Tensor::empty({size_t(kH), size_t(kW)}, lfs::core::Device::CPU,
                                                   lfs::core::DataType::UInt8);
            auto* sptr = sky_u8.ptr<uint8_t>();
            std::memset(sptr, ghost_sky_val, sky_u8.bytes());
            const bool keep_solid_depth = c < 2;
            const bool ghost_view = c < 2;
            for (int y = 0; y < kH; ++y) {
                for (int x = 0; x < kW; ++x) {
                    const float wx_solid = cameras[c].x + (float(x) - kCx) * 2.00f / kF;
                    const float wy_solid = (float(y) - kCy) * 2.00f / kF;
                    if (wx_solid >= -0.58f && wx_solid <= -0.22f && std::abs(wy_solid) <= 0.18f) {
                        // In 6 views, depth is missing (0) over the solid region, but the sky
                        // mask marks it non-sky (solid_missing_val: 0 in binary 0/1 or 1 in 0..255).
                        depth_buf[size_t(y) * kW + x] = keep_solid_depth ? 2.00f : 0.f;
                        sptr[size_t(y) * kW + x] = keep_solid_depth ? uint8_t{0} : solid_missing_val;
                        continue;
                    }
                    if (ghost_view) {
                        const float wx_ghost = cameras[c].x + (float(x) - kCx) * 1.40f / kF;
                        const float wy_ghost = (float(y) - kCy) * 1.40f / kF;
                        if (wx_ghost >= 0.20f && wx_ghost <= 0.60f && std::abs(wy_ghost) <= 0.20f) {
                            depth_buf[size_t(y) * kW + x] = 1.40f;
                            sptr[size_t(y) * kW + x] = 0u;
                        }
                    }
                }
            }
            sky_holders.push_back(sky_u8);
            DepthFusionInput v;
            v.depth = lfs::core::Tensor::from_vector(depth_buf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
            v.materialize_sky_mask = [sky_u8] { return sky_u8; };
            v.width = kW;
            v.height = kH;
            v.fx = kF;
            v.fy = kF;
            v.cx = kCx;
            v.cy = kCy;
            v.rotation = glm::mat3(1.f);
            v.center = cameras[c];
            v.keyframe_id = uint32_t(c);
            v.timestamp = double(c);
            views.push_back(std::move(v));
        }

        const size_t total = pts.size() / 3;
        DepthFusionResult fused;
        fused.points = lfs::core::Tensor::from_vector(pts, {total, 3}, lfs::core::Device::CUDA);
        fused.normals = lfs::core::Tensor::from_vector(nrms, {total, 3}, lfs::core::Device::CUDA);
        fused.colors = lfs::core::Tensor::from_vector(cols, {total, 3}, lfs::core::Device::CUDA);

        SurfaceConsolidationParameters params;
        params.remove_outliers = true;
        params.carve_visibility = true;
        params.carve_photometric = false;
        params.tube_height_fraction = 0.f;

        std::stop_source stop;
        consolidateDepthSurface(fused, cameras, /*scene_span=*/2.0f, stop.get_token(), params, views);

        const auto out_pts = fused.points.cpu().contiguous();
        const float* p = out_pts.ptr<float>();
        size_t solid_kept = 0, ghost_kept = 0;
        for (size_t i = 0; i < out_pts.shape()[0]; ++i) {
            if (p[3 * i + 0] < 0.f)
                ++solid_kept;
            else
                ++ghost_kept;
        }
        return std::pair{solid_kept, ghost_kept};
    };

    constexpr size_t kPatch = 13 * 13;
    // Binary 0/1 UInt8 sky mask: 0 over missing-depth solid region never carves; 1 carves ghost.
    const auto [bin_solid, bin_ghost] = run_case(/*solid_missing_val=*/0u, /*ghost_sky_val=*/1u);
    EXPECT_GT(bin_solid, (kPatch * 85) / 100);
    EXPECT_LT(bin_ghost, (kPatch * 15) / 100);

    // Probability 0..255 UInt8 sky mask: low value 1 over missing-depth solid region is NOT
    // misclassified as sky, while 255 carves the floating ghost.
    const auto [prob_solid, prob_ghost] = run_case(/*solid_missing_val=*/1u, /*ghost_sky_val=*/255u);
    EXPECT_GT(prob_solid, (kPatch * 85) / 100);
    EXPECT_LT(prob_ghost, (kPatch * 15) / 100);
}

TEST(SharedGpuService, ConcurrentWorkersShareOnePopSiftWithoutDuplication) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
        GTEST_SKIP() << "CUDA device required";

    constexpr int kW = 640;
    constexpr int kH = 480;
    auto make_textured_rgb = [](uint32_t seed) {
        auto img = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        uint8_t* ptr = img.ptr<uint8_t>();
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const uint32_t h = (uint32_t(x / 12 + seed) * 2654435761u) ^ (uint32_t(y / 12 + seed * 3) * 2246822519u);
                const uint8_t v = static_cast<uint8_t>(((x / 16 + y / 16) & 1) ? (180 + (h & 63)) : (30 + (h & 63)));
                const size_t idx = (size_t(y) * size_t(kW) + size_t(x)) * 3;
                ptr[idx + 0] = v;
                ptr[idx + 1] = static_cast<uint8_t>(v ^ 0x2a);
                ptr[idx + 2] = static_cast<uint8_t>(255 - v);
            }
        }
        return img;
    };

    auto& service = SlamGpuService::instance();
    const auto before = service.stats();

    constexpr size_t kWorkers = 4;
    std::array<lfs::core::Tensor, kWorkers> frames;
    for (size_t w = 0; w < kWorkers; ++w)
        frames[w] = make_textured_rgb(static_cast<uint32_t>(w + 1));

    // Hold 4 concurrent TensorSift handles simultaneously across threads — must share ONE PopSIFT instance!
    std::array<std::unique_ptr<TensorSift>, kWorkers> extractors;
    for (size_t w = 0; w < kWorkers; ++w)
        extractors[w] = std::make_unique<TensorSift>();

    const auto leased_stats = service.stats();
    EXPECT_GE(leased_stats.active_sift_leases, kWorkers);

    std::atomic<size_t> total_kps{0};
    std::atomic<bool> any_float_retained{false};
    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (size_t w = 0; w < kWorkers; ++w) {
        threads.emplace_back([&, w] {
            std::vector<Keypoint> kps;
            DescriptorMatrix desc;
            SiftFingerprint fp;
            fp.compute_hashes = (w == 0);
            extractors[w]->extract(frames[w], kps, desc, true, &fp);
            total_kps.fetch_add(kps.size(), std::memory_order_relaxed);
            if (desc.hasFloat())
                any_float_retained.store(true, std::memory_order_relaxed);

            // Also exercise batched extraction through the shared worker.
            std::array<const lfs::core::Tensor*, 2> batch_imgs = {&frames[w], &frames[(w + 1) % kWorkers]};
            std::vector<std::vector<Keypoint>> batch_kps;
            std::vector<DescriptorMatrix> batch_desc;
            extractors[w]->extractBatch(batch_imgs, batch_kps, batch_desc, true);
            EXPECT_EQ(batch_kps.size(), 2u);
            EXPECT_EQ(batch_desc.size(), 2u);
            for (const auto& d : batch_desc) {
                if (d.hasFloat())
                    any_float_retained.store(true, std::memory_order_relaxed);
            }
        });
    }
    for (auto& t : threads)
        t.join();

    // The SIFT worker fulfills the result promises before accounting for the batch.
    constexpr size_t expected_requests = kWorkers * 3;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    auto after = service.stats();
    while (after.sift_requests_served - before.sift_requests_served < expected_requests &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        after = service.stats();
    }
    EXPECT_GT(total_kps.load(), 100u);
    EXPECT_FALSE(any_float_retained.load());
    // All 4 concurrent workers + 12 extractions must allocate at most 1 PopSIFT context.
    EXPECT_LE(after.sift_instances_allocated - before.sift_instances_allocated, 1u);
    EXPECT_GE(after.sift_requests_served - before.sift_requests_served, expected_requests);
    EXPECT_LT(after.sift_batches_served - before.sift_batches_served,
              after.sift_requests_served - before.sift_requests_served);

    for (auto& e : extractors)
        e.reset();
}

TEST(SharedGpuService, DescriptorCompactionAndHistoricalKeyframeMemoryDiet) {
    constexpr size_t kRows = 2000;
    DescriptorMatrix mat(kRows, kRootSiftDim);
    for (size_t r = 0; r < kRows; ++r) {
        float* row = mat.floatRow(r);
        const float val = 1.0f / std::sqrt(float(kRootSiftDim));
        for (size_t c = 0; c < kRootSiftDim; ++c)
            row[c] = val;
    }
    EXPECT_TRUE(mat.hasFloat());
    const size_t float_bytes = mat.memoryBytes();
    EXPECT_GE(float_bytes, kRows * kRootSiftDim * sizeof(float));

    mat.compactToQuantized();
    EXPECT_FALSE(mat.hasFloat());
    EXPECT_EQ(mat.memoryBytes(), kRows * kRootSiftDim);
    EXPECT_LE(mat.memoryBytes() * 4, float_bytes);
    const int32_t self_dot = dotUint8x128(mat.uint8Row(0), mat.uint8Row(0));
    EXPECT_NEAR(double(self_dot), double(kRootSiftQuantNormSq), 8000.0);

    SlamMap map;
    for (size_t k = 0; k < 40; ++k) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = k;
        kf->timestamp = double(k) * 0.1;
        kf->observations.reserve(1000);
        kf->observations.resize(200);
        kf->descriptors.reserve(1000 * kRootSiftDim);
        kf->descriptors.assign(200 * kRootSiftDim, 12);
        kf->landmark_ids.reserve(1000);
        kf->landmark_ids.assign(200, 0);
        map.addKeyframe(kf);
    }
    const auto before = map.memoryStats();
    const size_t compacted = map.compactHistoricalKeyframes(8);
    EXPECT_EQ(compacted, 32u);
    const auto after = map.memoryStats();
    EXPECT_EQ(after.total_keyframes, 40u);
    EXPECT_EQ(after.compacted_keyframes, 32u);
    EXPECT_LT(after.keyframe_descriptor_bytes, before.keyframe_descriptor_bytes);
    EXPECT_EQ(map.compactHistoricalKeyframes(8), 0u);
}

TEST(SharedGpuService, DepthLeaseLifecycleAndErrorRecovery) {
    auto& service = SlamGpuService::instance();
    const auto base = service.stats();
    {
        auto lease1 = service.acquireDepthLease();
        auto lease2 = service.acquireDepthLease();
        EXPECT_EQ(service.stats().active_depth_leases, base.active_depth_leases + 2);
        EXPECT_THROW(
            (void)service.ensureDepthModel("/nonexistent/path/da3_missing.lfw"),
            std::runtime_error);
        // Worker thread must survive error and continue handling requests cleanly.
        EXPECT_THROW(
            (void)service.ensureDepthModel("/nonexistent/path/da3_still_missing.lfw"),
            std::runtime_error);
    }
    EXPECT_EQ(service.stats().active_depth_leases, base.active_depth_leases);
}

TEST(SharedGpuService, OverlappingBatchLowTextureBoostDoesNotCorruptSiblingFeatures) {
    auto& service = SlamGpuService::instance();
    auto lease = service.acquireSiftLease();

    // Build 1 flat low-texture image (triggers low-texture DoG boost) and 3 richly textured images.
    auto make_img = [](const int seed, const bool flat) {
        constexpr int kW = 320;
        constexpr int kH = 240;
        auto t = lfs::core::Tensor::empty({kH, kW, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        uint8_t* p = t.ptr<uint8_t>();
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const size_t idx = 3 * (size_t(y) * kW + size_t(x));
                if (flat) {
                    p[idx] = p[idx + 1] = p[idx + 2] = 128;
                } else {
                    const int checker = (((x / 10) + (y / 10) + seed) & 1) ? 210 : 45;
                    const int wave = int(35.0 * std::sin(double(x + seed * 17) * 0.23) * std::cos(double(y) * 0.19));
                    const uint8_t v = static_cast<uint8_t>(std::clamp(checker + wave, 0, 255));
                    p[idx] = v;
                    p[idx + 1] = static_cast<uint8_t>(std::clamp(int(v) + 10, 0, 255));
                    p[idx + 2] = static_cast<uint8_t>(std::clamp(int(v) - 10, 0, 255));
                }
            }
        }
        return t;
    };

    const auto flat_img = make_img(0, true);
    const auto tex1 = make_img(1, false);
    const auto tex2 = make_img(2, false);
    const auto tex3 = make_img(3, false);

    // Baseline isolated single-image extraction counts.
    const auto solo1 = service.extractSift(SiftExtractRequest{tex1, true, false, true});
    const auto solo2 = service.extractSift(SiftExtractRequest{tex2, true, false, true});
    const auto solo3 = service.extractSift(SiftExtractRequest{tex3, true, false, true});
    ASSERT_GT(solo1.keypoints.size(), 20u);

    // Overlapping batch starting with the low-texture image must NOT mutate peak threshold
    // while sibling textured images are still executing in PopSIFT.
    const auto batch = service.extractSiftBatch({
        SiftExtractRequest{flat_img, true, false, true},
        SiftExtractRequest{tex1, true, false, true},
        SiftExtractRequest{tex2, true, false, true},
        SiftExtractRequest{tex3, true, false, true},
    });
    ASSERT_EQ(batch.size(), 4u);
    EXPECT_EQ(batch[1].keypoints.size(), solo1.keypoints.size());
    EXPECT_EQ(batch[2].keypoints.size(), solo2.keypoints.size());
    EXPECT_EQ(batch[3].keypoints.size(), solo3.keypoints.size());

    // releaseIdleResources() while an active SiftLease is held must NOT tear down the leased context.
    service.releaseIdleResources();
    EXPECT_TRUE(service.stats().sift_loaded);

    // Cancelled stop_token on inferDepth must fail immediately with cancellation.
    std::stop_source cancelled;
    cancelled.request_stop();
    DepthInferRequest dreq;
    dreq.stop = cancelled.get_token();
    EXPECT_THROW((void)service.inferDepth(std::move(dreq)), std::runtime_error);
}

TEST(SubmapMerge, PreScanAutoOrdersOverlappingClipsAndDetectsSimultaneousCameras) {
    auto make_sig = [](const std::vector<size_t>& active_bins) {
        PlaceDatabase::Signature sig{};
        sig.fill(0.0f);
        const float w = 1.0f / std::sqrt(float(std::max<size_t>(1, active_bins.size())));
        for (const size_t b : active_bins)
            sig[b % sig.size()] = w;
        return sig;
    };

    // Scrambled clips:
    //   0 & 2: simultaneous dual-camera recordings (overlapping time + nearby GPS + strong visual overlap)
    //   3: overlaps visually with clip 2 (later time)
    //   1: overlaps visually with clip 3 (still later)
    std::vector<ClipPreScanInput> clips(4);
    clips[0].path = "cam_a.mp4";
    clips[0].start_epoch_s = 1700000000.0;
    clips[0].duration_s = 30.0;
    clips[0].gps_enu_anchor = Eigen::Vector3d(0.0, 0.0, 0.0);
    clips[0].visual_signatures = {make_sig({1, 2, 3, 4, 5, 6})};

    clips[1].path = "clip_tail.mp4";
    clips[1].start_epoch_s = 1700000100.0;
    clips[1].duration_s = 25.0;
    clips[1].gps_enu_anchor = Eigen::Vector3d(40.0, 0.0, 0.0);
    clips[1].visual_signatures = {make_sig({20, 21, 22, 23, 24, 25})};

    clips[2].path = "cam_b.mp4";
    clips[2].start_epoch_s = 1700000005.0;
    clips[2].duration_s = 30.0;
    clips[2].gps_enu_anchor = Eigen::Vector3d(1.5, 0.5, 0.0);
    clips[2].visual_signatures = {make_sig({1, 2, 3, 4, 10, 11})};

    clips[3].path = "clip_mid.mp4";
    clips[3].start_epoch_s = 1700000045.0;
    clips[3].duration_s = 35.0;
    clips[3].gps_enu_anchor = Eigen::Vector3d(18.0, 0.0, 0.0);
    clips[3].visual_signatures = {make_sig({10, 11, 12, 20, 21, 22})};

    const auto res = preScanClips(clips);
    ASSERT_EQ(res.ordered_indices.size(), 4u);
    std::vector<size_t> sorted = res.ordered_indices;
    std::sort(sorted.begin(), sorted.end());
    EXPECT_EQ(sorted, (std::vector<size_t>{0, 1, 2, 3}));

    // Simultaneous group {0, 2} must be detected.
    ASSERT_EQ(res.simultaneous_groups.size(), 1u);
    EXPECT_EQ(res.simultaneous_groups[0], (std::vector<size_t>{0, 2}));

    // Clip 1 only links to clip 3, so clip 3 must appear before clip 1 in the auto-ordered sequence.
    const auto pos1 = std::find(res.ordered_indices.begin(), res.ordered_indices.end(), 1u) - res.ordered_indices.begin();
    const auto pos3 = std::find(res.ordered_indices.begin(), res.ordered_indices.end(), 3u) - res.ordered_indices.begin();
    EXPECT_LT(pos3, pos1);

    // Overlap edges sorted descending.
    ASSERT_FALSE(res.overlap_edges.empty());
    for (size_t i = 1; i < res.overlap_edges.size(); ++i)
        EXPECT_GE(res.overlap_edges[i - 1].combined_score, res.overlap_edges[i].combined_score);
}

TEST(SubmapMerge, CountsLostFramesAcrossChunksAndClearsPreviousLoss) {
    using lfs::slam::engine::TrackingStatus;
    SubmapTrackingCounts first;
    first.record(TrackingStatus::Initializing);
    first.record(TrackingStatus::Tracking);
    first.record(TrackingStatus::Lost);
    EXPECT_EQ(first.tracked, 1u);
    EXPECT_EQ(first.lost, 1u);

    SubmapTrackingCounts second;
    second.record(TrackingStatus::Lost);
    second.record(TrackingStatus::Lost);
    second.record(TrackingStatus::Tracking);
    ParallelSubmapResult result;
    result.merged_map = std::make_unique<lfs::slam::engine::SlamMap>();
    result.addChunkCounts(3, first);
    result.addChunkCounts(3, second);
    Snapshot snap;
    populateSnapshotFromMergedMap(result, snap);
    EXPECT_EQ(snap.frames, 6u);
    EXPECT_EQ(snap.lost_frames, 3u);

    ParallelSubmapResult recovered;
    SubmapTrackingCounts clean;
    clean.record(TrackingStatus::Initializing);
    clean.record(TrackingStatus::Tracking);
    recovered.merged_map = std::move(result.merged_map);
    recovered.addChunkCounts(2, clean);
    populateSnapshotFromMergedMap(recovered, snap);
    EXPECT_EQ(snap.frames, 2u);
    EXPECT_EQ(snap.lost_frames, 0u);
}

TEST(SubmapMerge, WorkerSelectionRespectsRangeAndExplicitSplits) {
    using lfs::slam::submapWorkers;
    lfs::io::CaptureRange range;
    range.reset(20.0);
    EXPECT_EQ(submapWorkers(2, 20.0, range, false, 0, 0.0), 2);
    EXPECT_EQ(submapWorkers(6, 20.0, range, false, 0, 0.0), 4);
    EXPECT_EQ(submapWorkers(2, 20.0, range, true, 0, 0.0), 1);
    EXPECT_EQ(submapWorkers(2, 20.0, range, false, 1, 0.0), 1);
    EXPECT_EQ(submapWorkers(2, 20.0, range, false, 0, 1.0), 1);
    EXPECT_EQ(submapWorkers(1, 20.0, range, false, 0, 0.0), 1);
    EXPECT_EQ(submapWorkers(1, 19.9, range, false, 3, 0.0), 1);
    EXPECT_EQ(submapWorkers(1, 20.0, range, false, 3, 0.0), 3);
    range.excludeSpan(2.0, 3.0, 20.0);
    EXPECT_EQ(submapWorkers(2, 20.0, range, false, 0, 0.0), 1);
    EXPECT_EQ(submapWorkers(1, 20.0, range, false, 3, 0.0), 1);
}

static void checkTwoClipFrameCount(const size_t limit, const size_t expected, const bool expect_parallel,
                                   const char* second_clip = "panorama-open-gop.mp4", const double fps = 1.0,
                                   const double last_time = -1.0) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required by SLAM";

    // These small fixtures produce no usable map, exposing the transition back to ordered tracking.
    const auto fixtures = std::filesystem::path(__FILE__).parent_path() / "fixtures";
    Options opts;
    opts.videos = {fixtures / "panorama-open-gop-12fps.mp4", fixtures / second_clip};
    opts.video = opts.videos.front();
    opts.auto_order_clips = false;
    opts.target_fps = fps;
    opts.decoder = "software";
    opts.no_dense = true;
    opts.operator_mask = false;
    opts.maximum_frames = limit;
    opts.parallel_submap_workers = 2;
    opts.ignore_sky = false;
    opts.final_sparse_ba_budget_seconds = 0.0;

    std::atomic<bool> parallel{false};
    std::shared_ptr<const Snapshot> fallback;
    Session session;
    opts.on_update = [&] {
        const auto update = session.snapshot();
        if (update->parallel_submap_active)
            parallel = true;
        else if (parallel.exchange(false))
            fallback = update;
    };
    session.start(opts);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    auto state = session.snapshot();
    while (state->running && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        state = session.snapshot();
    }
    session.stop();
    ASSERT_FALSE(state->running) << "Timed out waiting for sequential fallback after 20 seconds";
    ASSERT_EQ(state->phase, SlamPhase::Finished) << state->error;
    ASSERT_EQ(bool(fallback), expect_parallel);
    if (expect_parallel) {
        EXPECT_EQ(fallback->phase, SlamPhase::Opening);
        EXPECT_EQ(fallback->state, "Opening");
        EXPECT_EQ(fallback->startup_progress, 0.0);
        EXPECT_EQ(fallback->frames, 0u);
        EXPECT_EQ(fallback->timestamp, 0.0);
        EXPECT_EQ(fallback->image_width, 0);
        EXPECT_EQ(fallback->fx, 0.0);
        EXPECT_EQ(fallback->features, 0u);
        EXPECT_EQ(fallback->sky_masked_keypoints, 0u);
        EXPECT_EQ(fallback->source_video_paths, opts.videos);
        EXPECT_GT(fallback->map_version, 0u);
    }
    EXPECT_FALSE(state->parallel_submap_active);
    EXPECT_EQ(state->frames, expected);
    const auto timings = session.frameTimings();
    ASSERT_EQ(timings.size(), expected);
    for (size_t i = 0; i < timings.size(); ++i)
        EXPECT_EQ(timings[i].frame, i + 1);
    EXPECT_DOUBLE_EQ(state->timestamp, last_time >= 0.0 ? last_time : double(expected - 1));
}

TEST(SubmapMerge, SequentialFallbackCountsEachFrameOnce) {
    checkTwoClipFrameCount(0, 10, true);
}

TEST(SubmapMerge, FrameLimitSelectsOnePrefixAcrossClips) {
    checkTwoClipFrameCount(7, 7, false);
}

TEST(SubmapMerge, FrameLimitCoveringBothClipsPreservesParallelTracking) {
    checkTwoClipFrameCount(50, 10, true);
}

TEST(SubmapMerge, ExactFrameLimitPreservesParallelTracking) {
    checkTwoClipFrameCount(10, 10, true);
}

TEST(SubmapMerge, UnderestimatedVariableFrameRateRetriesInRecordingOrder) {
    // At 3.5 fps the first clip yields 15 samples. The VFR clip's average rate
    // predicts one more, but timestamps 0 and 0.3 both qualify. Stop at 5s.
    checkTwoClipFrameCount(16, 16, true, "panorama-vfr.mp4", 3.5, 5.0);
}

TEST(SubmapMerge, FrameBudgetCountsInteriorEndButStopsAtEof) {
    const auto chunks = planOverlappingChunks("clip.mp4", 20.0, 2, 3.0);
    ASSERT_EQ(chunks.size(), 2u);
    EXPECT_EQ(chunks[0].estimatedSamples(600, 30), 346u);
    EXPECT_EQ(chunks[1].estimatedSamples(600, 30), 345u);
    const nlohmann::json clip = {{"duration_seconds", 125.0 / 30}, {"fps", 30.0}};
    const auto timeline = resolveClipTimeline({{"clips", {clip, clip}}}, {"a.mp4", "b.mp4"}, 30.0, {});
    ASSERT_EQ(timeline.size(), 2u);
    for (const auto& entry : timeline)
        EXPECT_EQ(VideoChunkPlan{}.estimatedSamples(entry.frame_count, 30), 125u);
}

TEST(SubmapMerge, ParallelFrameBudgetCommitsOnlyAcceptedImages) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required by SLAM";
    namespace fs = lfs::core::native_fs;
    const auto root = fs::temp_directory_path() / ("slam_budget_" + lfs::core::generate_uuid_v4().to_string());
    TempDirGuard guard{root};
    const auto input = root / "sequence";
    fs::create_directories(input);
    // Translate textured strips at different depths to give the tracker parallax.
    constexpr int width = 640, height = 480, frames = 24;
    std::mt19937 rng(42);
    std::vector<uint8_t> texture(width * (height / 3));
    for (auto& pixel : texture)
        pixel = static_cast<uint8_t>(rng());
    auto image = lfs::core::Tensor::empty_unpinned({height, width, 3}, lfs::core::DataType::UInt8);
    for (int i = 0; i < frames; ++i) {
        for (int y = 0; y < height; ++y) {
            const int shift = i * (2 + y / 80);
            for (int x = 0; x < width; ++x)
                std::fill_n(image.ptr<uint8_t>() + (y * width + x) * 3, 3, texture[y / 3 * width + (x + shift) / 3]);
        }
        lfs::core::save_image_u8(input / std::format("{:03}.jpg", i), image, 95);
    }
    Options opts;
    opts.video = input;
    opts.target_fps = 30;
    opts.no_dense = true;
    opts.save_camera_images = true;
    opts.operator_mask = false;
    opts.ignore_sky = false;
    opts.final_sparse_ba_budget_seconds = 0;
    opts.camera_image_directory = root / "accepted";
    opts.maximum_frames = 2 * frames;
    const std::vector<VideoChunkPlan> chunks = {{.path = input}, {.chunk_index = 1, .clip_index = 1, .path = input, .global_offset_s = frames / 30.0}};
    const auto accepted = runParallelSubmapTracking(chunks, opts, 2);
    ASSERT_TRUE(accepted.merged_map);
    ASSERT_GT(accepted.merged_map->numKeyframes(), 0u);
    ASSERT_EQ(accepted.total_frames_processed, opts.maximum_frames);
    ASSERT_FALSE(accepted.keyframe_image_paths.empty());
    for (const auto& [id, path] : accepted.keyframe_image_paths)
        EXPECT_GT(fs::file_size(path), 0u);

    opts.camera_image_directory = root / "existing";
    fs::create_directories(opts.camera_image_directory);
    const auto sentinel = opts.camera_image_directory / accepted.keyframe_image_paths.begin()->second.filename();
    std::ofstream(fs::native_path(sentinel)) << "original";
    const auto checkDiscarded = [&] {
        std::string contents;
        std::ifstream(fs::native_path(sentinel)) >> contents;
        EXPECT_EQ(contents, "original");
        for (const auto& entry : fs::directory_iterator(opts.camera_image_directory))
            EXPECT_EQ(entry.path().filename(), sentinel.filename());
    };
    // A short duration estimate admits both chunks, but the last sample exceeds the budget.
    --opts.maximum_frames;
    ASSERT_LE(2 * chunks.front().estimatedSamples(frames - 1, opts.target_fps), opts.maximum_frames);
    const auto overflow = runParallelSubmapTracking(chunks, opts, 2);
    EXPECT_EQ(overflow.total_frames_processed, opts.maximum_frames);
    EXPECT_TRUE(!overflow.merged_map || overflow.merged_map->numKeyframes() == 0);
    EXPECT_TRUE(overflow.keyframe_image_paths.empty());
    checkDiscarded();

    for (bool cancel : {false, true}) {
        std::stop_source stop;
        bool wrote_image = false;
        const auto run = [&] {
            return runParallelSubmapTracking(chunks, opts, 1, stop.get_token(), [&](size_t, size_t, const std::string&) {
                for (const auto& entry : fs::recursive_directory_iterator(opts.camera_image_directory))
                    if (entry.path().extension() == ".jpg" && entry.path().parent_path().filename() != opts.camera_image_directory.filename())
                        wrote_image = true;
                if (!cancel)
                    throw std::runtime_error("worker callback failed");
                stop.request_stop();
            });
        };
        if (cancel) {
            EXPECT_TRUE(run().keyframe_image_paths.empty());
        } else {
            EXPECT_THROW((void)run(), std::runtime_error);
        }
        EXPECT_TRUE(wrote_image);
        checkDiscarded();
    }
    // The first chunk has written images when the second starts. A callback that
    // also throws while reporting failure must not mask the original exception.
    ParallelSubmapLiveCallbacks live;
    live.preview_enabled = false;
    bool reported_failure = false;
    live.on_status = [](const auto& statuses, auto&&...) {
        if (statuses.at(1).state == SubmapWorkerState::Tracking)
            throw std::runtime_error("tracking callback failed");
        if (statuses.at(1).state == SubmapWorkerState::Failed)
            throw std::logic_error("failure callback failed");
    };
    live.on_merge_report = [&](const SubmapMergeReport& report) {
        reported_failure = report.submaps_failed == 1;
        throw std::logic_error("report callback failed");
    };
    EXPECT_THROW((void)runParallelSubmapTracking(chunks, opts, 1, {}, {}, nullptr, &live), std::runtime_error);
    EXPECT_TRUE(reported_failure);
    checkDiscarded();
}

TEST(SubmapMerge, PlanOverlappingChunksCoversDurationWithOverlap) {
    const auto chunks = planOverlappingChunks("long_walk.mp4", 120.0, 3, 4.0);
    ASSERT_EQ(chunks.size(), 3u);
    EXPECT_DOUBLE_EQ(chunks.front().local_start_s, 0.0);
    EXPECT_DOUBLE_EQ(chunks.back().local_end_s, 120.0);
    for (size_t i = 1; i < chunks.size(); ++i) {
        EXPECT_GT(chunks[i - 1].local_end_s, chunks[i].local_start_s);
        EXPECT_NEAR(chunks[i - 1].local_end_s - chunks[i].local_start_s, 4.0, 1e-6);
    }

    // Worker count clamped to [2, 4].
    EXPECT_EQ(planOverlappingChunks("long_walk.mp4", 80.0, 9, 3.0).size(), 4u);
    EXPECT_EQ(planOverlappingChunks("long_walk.mp4", 80.0, 1, 3.0).size(), 2u);
    // Degenerate duration falls back to single chunk.
    EXPECT_EQ(planOverlappingChunks("short.mp4", 0.0, 3, 3.0).size(), 1u);
}

namespace {
    TrackedSubmap buildSyntheticSubmap(
        const uint32_t submap_id,
        const CameraModel& cam,
        const std::vector<SE3>& true_poses_cw,
        const std::vector<Eigen::Vector3d>& true_points,
        const std::vector<QuantizedDesc>& point_descs,
        const Sim3& S_sub_from_world,
        const double pixel_noise_sigma,
        const uint64_t rng_seed) {
        std::mt19937_64 rng(rng_seed);
        std::normal_distribution<double> px_noise(0.0, pixel_noise_sigma);

        TrackedSubmap sub;
        sub.submap_id = submap_id;
        sub.clip_id = submap_id;
        sub.camera = cam;
        sub.map = std::make_unique<SlamMap>();

        const Sim3 S_world_from_sub = S_sub_from_world.inverse();
        auto warp_pose = [&](const SE3& pose_cw_world) -> SE3 {
            const Eigen::Matrix3d R_cw_sub = orthonormalizeSO3(pose_cw_world.R * S_sub_from_world.R.transpose());
            const Eigen::Vector3d c_sub = S_sub_from_world * pose_cw_world.center();
            return SE3{R_cw_sub, -(R_cw_sub * c_sub)};
        };
        (void)S_world_from_sub;

        std::vector<uint32_t> lm_ids(true_points.size(), 0);
        for (size_t i = 0; i < true_points.size(); ++i) {
            const Eigen::Vector3d p_sub = S_sub_from_world * true_points[i];
            auto lm = sub.map->createLandmark(p_sub, 1, {0.5f, 0.6f, 0.7f});
            lm->descriptor = point_descs[i];
            lm_ids[i] = lm->id;
        }

        uint32_t prev_kf_id = 0;
        for (size_t k = 0; k < true_poses_cw.size(); ++k) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = (uint64_t(submap_id) << 32) | uint64_t(k);
            kf->clip_id = submap_id;
            kf->timestamp = double(submap_id) * 10.0 + double(k) * 0.5;
            kf->pose_cw = warp_pose(true_poses_cw[k]);

            std::vector<uint32_t> obs_lms;
            for (size_t pi = 0; pi < true_points.size(); ++pi) {
                const Eigen::Vector3d p_cam = true_poses_cw[k] * true_points[pi];
                Eigen::Vector2d uv;
                if (!cam.projectRig(0, p_cam, uv, true, 12.0))
                    continue;
                uv.x() += px_noise(rng);
                uv.y() += px_noise(rng);
                const auto b = cam.unprojectSensor(0, uv);
                if (!b)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b;
                obs.rig_dir = *b;
                obs.sigma_px = 1.0f;
                obs.sensor = 0;
                obs.physical_group = uint32_t(kf->observations.size());
                obs.raw_index = uint32_t(kf->observations.size());
                kf->observations.push_back(obs);
                kf->descriptors.insert(kf->descriptors.end(), point_descs[pi].begin(), point_descs[pi].end());
                obs_lms.push_back(lm_ids[pi]);
            }
            kf->landmark_ids.assign(kf->observations.size(), 0);
            kf->grids[0].build(kf->observations, 0, cam.width(0), cam.height(0));
            kf->place_sig = sub.map->place_db.computeSignature(kf->descriptors, kf->observations.size());
            auto added = sub.map->addKeyframe(kf);
            if (prev_kf_id != 0) {
                added->spanning_parent = prev_kf_id;
                if (auto pkf = sub.map->getKeyframe(prev_kf_id))
                    pkf->spanning_children.insert(added->id);
            }
            for (size_t oi = 0; oi < obs_lms.size(); ++oi)
                sub.map->addObservation(added->id, uint32_t(oi), obs_lms[oi]);
            sub.map->updateCovisibility(added->id);
            sub.map->recordTrackedPose(kf->frame_id, kf->timestamp, added->id, added->pose_cw, k == 0, submap_id, 0);
            prev_kf_id = added->id;
        }
        for (const auto& [id, lm] : sub.map->landmarks) {
            if (lm && !lm->erased)
                sub.map->updateLandmarkGeometry(*lm);
        }
        return sub;
    }

    std::vector<QuantizedDesc> makeDistinctDescriptors(size_t count, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> uni(0.05f, 1.0f);
        std::vector<QuantizedDesc> out(count);
        for (size_t i = 0; i < count; ++i) {
            std::array<float, kRootSiftDim> raw{};
            float sum_sq = 0.0f;
            for (size_t c = 0; c < kRootSiftDim; ++c) {
                raw[c] = uni(rng);
                sum_sq += raw[c] * raw[c];
            }
            const float inv = 1.0f / std::sqrt(std::max(1e-8f, sum_sq));
            for (size_t c = 0; c < kRootSiftDim; ++c) {
                const float q = std::round(std::clamp(raw[c] * inv, 0.0f, 1.0f) * kRootSiftQuantScale);
                out[i][c] = static_cast<uint8_t>(std::clamp(q, 0.0f, 255.0f));
            }
        }
        return out;
    }
} // namespace

TEST(SubmapMerge, MergeSubmapsRecoversSim3AndFusesLandmarksWithGlobalBA) {
    const Calibration cal = makePinhole(1280, 720, 820.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    // Build 120 well-distributed 3D landmarks in front of a smooth arc of 9 cameras.
    std::mt19937_64 rng(424242);
    std::uniform_real_distribution<double> ux(-3.2, 5.2);
    std::uniform_real_distribution<double> uy(-2.0, 2.0);
    std::uniform_real_distribution<double> uz(4.5, 9.5);
    std::vector<Eigen::Vector3d> true_pts;
    true_pts.reserve(120);
    for (size_t i = 0; i < 120; ++i)
        true_pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs = makeDistinctDescriptors(true_pts.size(), 998877);

    std::vector<SE3> all_poses;
    for (int k = 0; k < 9; ++k) {
        const double x = double(k) * 0.45;
        const double yaw = -0.05 * double(k - 4);
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d center(x, 0.1 * std::sin(double(k)), 0.0);
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        all_poses.push_back(SE3{R_cw, -(R_cw * center)});
    }

    // Submap 0 covers poses 0..4 in world frame.
    // Submap 1 covers poses 3..8 (2 overlapping keyframes + 4 new keyframes) warped by an arbitrary Sim(3).
    std::vector<SE3> poses_a(all_poses.begin(), all_poses.begin() + 5);
    std::vector<SE3> poses_b(all_poses.begin() + 3, all_poses.end());

    Sim3 S_sub1_from_world;
    S_sub1_from_world.s = 1.45;
    S_sub1_from_world.R = Eigen::AngleAxisd(22.0 * std::numbers::pi / 180.0, Eigen::Vector3d(0.3, 0.8, -0.4).normalized()).toRotationMatrix();
    S_sub1_from_world.t = Eigen::Vector3d(1.8, -0.9, 2.3);

    std::vector<TrackedSubmap> submaps;
    submaps.push_back(buildSyntheticSubmap(0, cam, poses_a, true_pts, descs, Sim3{}, 0.15, 101));
    submaps.push_back(buildSyntheticSubmap(1, cam, poses_b, true_pts, descs, S_sub1_from_world, 0.15, 202));

    SlamMap merged_map;
    CameraModel merged_cam = cam;
    SubmapMergeOptions mopts;
    mopts.fix_scale = false;
    mopts.min_inliers = 12;
    mopts.run_global_ba = true;
    mopts.global_ba_budget_seconds = 5.0;

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    EXPECT_EQ(report.submaps_merged, 2u);
    EXPECT_EQ(report.submaps_disconnected, 0u);
    EXPECT_GE(report.seam_matches, 1u);
    EXPECT_GE(report.landmarks_fused, 40u);
    EXPECT_TRUE(report.ba_applied);

    // Every merged keyframe from Submap 1 must now match its ground-truth world pose closely.
    size_t checked_b = 0;
    for (const uint32_t kid : merged_map.keyframe_order) {
        const auto kf = merged_map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        if (kf->clip_id != 1)
            continue;
        const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
        ASSERT_LT(local_k, poses_b.size());
        const double pos_err = (kf->pose_cw.center() - poses_b[local_k].center()).norm();
        const double rot_err_deg =
            Eigen::AngleAxisd(kf->pose_cw.R * poses_b[local_k].R.transpose()).angle() * (180.0 / std::numbers::pi);
        EXPECT_LT(pos_err, 0.03);
        EXPECT_LT(rot_err_deg, 0.5);
        ++checked_b;
    }
    EXPECT_EQ(checked_b, poses_b.size());

    // Snapshot export helper must produce coherent cameras, sparse points, and trajectory.
    ParallelSubmapResult par;
    par.merged_map = std::make_unique<SlamMap>();
    par.merged_map->moveDataFrom(std::move(merged_map));
    par.merged_camera = merged_cam;
    par.merge_report = report;
    par.total_frames_processed = poses_a.size() + poses_b.size();
    // A stop after keyframes were merged skips GPS refinement but retains the
    // images of the map that Session publishes.
    std::vector<ParallelSubmapResult::ImagePaths> images(1);
    const auto first = par.merged_map->getKeyframe(par.merged_map->keyframe_order.front());
    ASSERT_TRUE(first);
    images.front()[first->frame_id] = "retained.jpg";
    std::stop_source late_stop;
    late_stop.request_stop();
    par.finishMerge(images, late_stop.get_token());
    Snapshot snap;
    populateSnapshotFromMergedMap(par, snap);
    ASSERT_FALSE(snap.cameras.empty());
    EXPECT_EQ(snap.cameras.front().image_path, "retained.jpg");
    EXPECT_EQ(snap.keyframes, poses_a.size() + poses_b.size());
    EXPECT_GE(snap.map_points, 60u);
    EXPECT_TRUE(snap.points.is_valid());
    EXPECT_TRUE(snap.point_normals.is_valid());
    EXPECT_EQ(snap.trajectory.size(), poses_a.size() + poses_b.size());
}

TEST(SubmapMerge, MergeSubmapsFixedScaleSE3ForMetricRig) {
    const Calibration cal = makePinhole(1280, 720, 820.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    std::mt19937_64 rng(737373);
    std::uniform_real_distribution<double> ux(-3.0, 4.5);
    std::uniform_real_distribution<double> uy(-1.8, 1.8);
    std::uniform_real_distribution<double> uz(4.5, 9.0);
    std::vector<Eigen::Vector3d> true_pts;
    for (size_t i = 0; i < 100; ++i)
        true_pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs = makeDistinctDescriptors(true_pts.size(), 554433);

    std::vector<SE3> all_poses;
    for (int k = 0; k < 7; ++k) {
        const Eigen::Vector3d center(double(k) * 0.4, 0.0, 0.0);
        all_poses.push_back(SE3{Eigen::Matrix3d::Identity(), -center});
    }
    std::vector<SE3> poses_a(all_poses.begin(), all_poses.begin() + 4);
    std::vector<SE3> poses_b(all_poses.begin() + 2, all_poses.end());

    Sim3 S_se3;
    S_se3.s = 1.0;
    S_se3.R = Eigen::AngleAxisd(30.0 * std::numbers::pi / 180.0, Eigen::Vector3d(-0.5, 0.7, 0.2).normalized()).toRotationMatrix();
    S_se3.t = Eigen::Vector3d(-2.0, 1.5, 0.8);

    std::vector<TrackedSubmap> submaps;
    submaps.push_back(buildSyntheticSubmap(0, cam, poses_a, true_pts, descs, Sim3{}, 0.1, 303));
    submaps.push_back(buildSyntheticSubmap(1, cam, poses_b, true_pts, descs, S_se3, 0.1, 404));

    SlamMap merged_map;
    CameraModel merged_cam = cam;
    SubmapMergeOptions mopts;
    mopts.fix_scale = true;
    mopts.min_inliers = 12;
    mopts.run_global_ba = true;
    mopts.global_ba_budget_seconds = 5.0;

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    EXPECT_EQ(report.submaps_merged, 2u);
    EXPECT_EQ(report.submaps_disconnected, 0u);
    EXPECT_GE(report.landmarks_fused, 30u);

    for (const uint32_t kid : merged_map.keyframe_order) {
        const auto kf = merged_map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        if (kf->clip_id != 1)
            continue;
        const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
        const double pos_err = (kf->pose_cw.center() - poses_b[local_k].center()).norm();
        EXPECT_LT(pos_err, 0.03);
    }
}

TEST(SubmapMerge, BeginNewClipIsNonBlockingWhileAsyncWorkersActive) {
    const Calibration cal0 = makePinhole(1280, 720, 820.0);
    const Calibration cal1 = makePinhole(1920, 1080, 1100.0);
    const CameraModel cam = CameraModel::fromMono(cal0);

    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = false; // Async mapper + loop threads active!
    cfg.enable_loop_closure = true;
    cfg.final_global_ba_budget_seconds = 0.0;
    std::stop_source stop;
    SlamEngine engine(cam, cfg, stop.get_token());

    // Populate a synthetic keyframe in the map before transitioning clips.
    {
        std::lock_guard lock(engine.map().mutex);
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = 1;
        kf->clip_id = 0;
        kf->timestamp = 0.0;
        engine.map().addKeyframe(kf);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint8_t idx = engine.beginNewClip(1, &cal1);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    EXPECT_EQ(idx, 1u);
    EXPECT_EQ(engine.camera().monoCameraCount(), 2u);
    EXPECT_LT(elapsed_ms, 25.0);
    EXPECT_EQ(engine.map().numKeyframes(), 1u);
    engine.stopWorkers();
}

TEST(MultiCameraRig, FourAndSixCameraRigProjectionAndAnalyticJacobian) {
    // 6-camera ring rig: 60 deg azimuth spacing, 0.18 m radius, mixed Pinhole/RadialTangential/Fisheye models.
    MultiCameraRigOptions opts;
    opts.source = "synthetic-6cam-ring";
    constexpr unsigned kN = 6;
    const double radius = 0.18;
    for (unsigned s = 0; s < kN; ++s) {
        MultiCameraRigSensor sensor;
        sensor.name = "cam" + std::to_string(s);
        Calibration cal = makePinhole(1280, 720, 750.0);
        if (s % 3 == 1) {
            cal.model = Calibration::Model::RadialTangential;
            cal.k = {-0.12, 0.03, 0.0, 0.0};
            cal.p1 = 0.001;
            cal.p2 = -0.001;
        } else if (s % 3 == 2) {
            cal.model = Calibration::Model::Fisheye;
            cal.k = {-0.04, 0.01, -0.002, 0.0005};
        }
        sensor.calibration = cal;
        const double yaw = double(s) * (2.0 * std::numbers::pi / double(kN));
        // Sensor +Z points radially outward along (sin(yaw), 0, cos(yaw)) from rig center.
        const Eigen::Matrix3d R_rs = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d origin_rig = R_rs * Eigen::Vector3d(0.0, 0.0, radius);
        sensor.R_sr = R_rs.transpose();
        sensor.t_sr = -(sensor.R_sr * origin_rig);
        opts.sensors.push_back(std::move(sensor));
    }

    const CameraModel cam = CameraModel::fromMultiCameraRig(opts);
    EXPECT_TRUE(cam.isRig());
    EXPECT_TRUE(cam.isMultiCameraRig());
    EXPECT_EQ(cam.sensorCount(), kN);
    EXPECT_NEAR(cam.baseline(0, 3), 2.0 * radius, 1e-9);
    EXPECT_NEAR(cam.maxPairwiseBaseline(), 2.0 * radius, 1e-9);

    for (unsigned s = 0; s < kN; ++s) {
        EXPECT_TRUE(cam.usesSensor(s));
        // Test point 4 meters in front of sensor s (with off-axis offset).
        const Eigen::Vector3d p_s(0.7, -0.45, 4.0);
        const Eigen::Vector3d p_rig = cam.R_sr(s).transpose() * (p_s - cam.t_sr(s));

        Eigen::Vector2d uv;
        Eigen::Matrix<double, 2, 3> J_rig;
        ASSERT_TRUE(cam.projectRigWithJacobian(s, p_rig, uv, J_rig, true));

        // Round-trip unprojection in rig coordinates must recover the exact ray direction.
        const auto ray_rig = cam.unprojectRig(s, uv);
        ASSERT_TRUE(ray_rig.has_value());
        const Eigen::Vector3d expected_dir = (p_rig - cam.sensorOriginInRig(s)).normalized();
        EXPECT_NEAR(ray_rig->dot(expected_dir), 1.0, 1e-9);

        // Verify analytic Jacobian against central finite differences in rig coordinates.
        const double eps = 1e-5;
        Eigen::Matrix<double, 2, 3> J_fd;
        for (int axis = 0; axis < 3; ++axis) {
            Eigen::Vector3d dp = Eigen::Vector3d::Zero();
            dp[axis] = eps;
            Eigen::Vector2d uv_p, uv_m;
            ASSERT_TRUE(cam.projectRig(s, p_rig + dp, uv_p, false));
            ASSERT_TRUE(cam.projectRig(s, p_rig - dp, uv_m, false));
            J_fd.col(axis) = (uv_p - uv_m) / (2.0 * eps);
        }
        EXPECT_LT((J_rig - J_fd).cwiseAbs().maxCoeff(), 1e-3);
    }
}

TEST(MultiCameraRig, FourCameraJointPoseOnlyAndBARecoverExactRigTrajectoryAndScale) {
    // 4-camera rigid rig facing Front (0), Right (1), Back (2), Left (3) with 0.25 m arm radius.
    MultiCameraRigOptions opts;
    const double arm = 0.25;
    for (unsigned s = 0; s < 4; ++s) {
        MultiCameraRigSensor sensor;
        sensor.name = "lens_" + std::to_string(s);
        sensor.calibration = makePinhole(1280, 720, 760.0);
        const double yaw = double(s) * (std::numbers::pi * 0.5);
        const Eigen::Matrix3d R_rs = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d origin_rig = R_rs * Eigen::Vector3d(0.0, 0.0, arm);
        sensor.R_sr = R_rs.transpose();
        sensor.t_sr = -(sensor.R_sr * origin_rig);
        opts.sensors.push_back(std::move(sensor));
    }
    const CameraModel cam = CameraModel::fromMultiCameraRig(opts);

    // Generate 160 landmarks on a surrounding cylinder (radius 4..7 m) visible across all 4 cameras.
    std::mt19937_64 rng(202604);
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> u_rad(3.8, 7.0);
    std::uniform_real_distribution<double> u_y(-1.5, 1.5);
    std::vector<Eigen::Vector3d> true_pts;
    true_pts.reserve(160);
    for (size_t i = 0; i < 160; ++i) {
        const double a = u_ang(rng);
        const double r = u_rad(rng);
        true_pts.emplace_back(r * std::sin(a), u_y(rng), r * std::cos(a));
    }

    // 6 smooth rig poses moving along a curved path.
    std::vector<SE3> true_poses;
    for (int k = 0; k < 6; ++k) {
        const double x = double(k) * 0.35;
        const double z = 0.25 * std::sin(double(k) * 0.6);
        const double yaw = 0.08 * double(k);
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d center(x, 0.05 * double(k), z);
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        true_poses.push_back(SE3{R_cw, -(R_cw * center)});
    }

    // 1. Test joint pose-only optimization across all 4 lenses simultaneously.
    std::vector<PoseOnlyObs> pose_obs;
    std::array<size_t, 4> per_sensor_obs{0, 0, 0, 0};
    for (size_t pi = 0; pi < true_pts.size(); ++pi) {
        const Eigen::Vector3d p_rig = true_poses[3] * true_pts[pi];
        for (unsigned s = 0; s < 4; ++s) {
            Eigen::Vector2d uv;
            if (!cam.projectRig(s, p_rig, uv, true, 10.0))
                continue;
            pose_obs.push_back({true_pts[pi], uv, s, 1.0, false});
            ++per_sensor_obs[s];
        }
    }
    for (unsigned s = 0; s < 4; ++s)
        EXPECT_GE(per_sensor_obs[s], 10u);

    SE3 init_pose = true_poses[3];
    init_pose.R = orthonormalizeSO3(
        Eigen::AngleAxisd(0.12, Eigen::Vector3d(0.2, 0.9, -0.3).normalized()).toRotationMatrix() * init_pose.R);
    init_pose.t += Eigen::Vector3d(0.25, -0.18, 0.20);
    const auto p_res = optimizePoseOnly(cam, init_pose, pose_obs);
    EXPECT_GE(p_res.inliers, pose_obs.size() - 2);
    EXPECT_LT((p_res.pose_cw.center() - true_poses[3].center()).norm(), 1e-4);
    EXPECT_LT(Eigen::AngleAxisd(p_res.pose_cw.R * true_poses[3].R.transpose()).angle(), 1e-4);

    // 2. Test full 4-camera rigid rig BA with ONLY pose 0 fixed (metric scale must emerge purely from rig baselines!).
    std::vector<BaPose> ba_poses;
    std::vector<BaPoint> ba_points;
    std::vector<BaEdge> ba_edges;
    const double wrong_scale = 1.32;
    for (size_t k = 0; k < true_poses.size(); ++k) {
        SE3 p = true_poses[k];
        if (k > 0) {
            const Eigen::Vector3d scaled_center =
                true_poses[0].center() + wrong_scale * (p.center() - true_poses[0].center()) +
                Eigen::Vector3d(0.03 * double(k), -0.02, 0.02);
            p.R = orthonormalizeSO3(
                Eigen::AngleAxisd(0.03, Eigen::Vector3d(0.1, 1.0, -0.2).normalized()).toRotationMatrix() * p.R);
            p.t = -(p.R * scaled_center);
        }
        ba_poses.push_back({uint32_t(k + 1), p, k == 0}); // ONLY pose 0 fixed!
    }
    for (size_t pi = 0; pi < true_pts.size(); ++pi) {
        const Eigen::Vector3d scaled_pt =
            true_poses[0].center() + wrong_scale * (true_pts[pi] - true_poses[0].center());
        ba_points.push_back({uint32_t(pi + 1), scaled_pt, false});
    }
    for (size_t k = 0; k < true_poses.size(); ++k) {
        for (size_t pi = 0; pi < true_pts.size(); ++pi) {
            const Eigen::Vector3d p_rig = true_poses[k] * true_pts[pi];
            for (unsigned s = 0; s < 4; ++s) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(s, p_rig, uv, true, 10.0))
                    continue;
                ba_edges.push_back({int(k), int(pi), uint32_t(pi), s, uv, 1.0, false});
            }
        }
    }
    BaOptions bopts;
    bopts.max_iterations = 30;
    bopts.second_pass_iterations = 8;
    bopts.reject_outliers = false;
    const auto stats = optimizeBundleAdjustment(cam, ba_poses, ba_points, ba_edges, {}, bopts);
    EXPECT_TRUE(stats.applied);
    for (size_t k = 1; k < true_poses.size(); ++k) {
        EXPECT_LT((ba_poses[k].pose_cw.center() - true_poses[k].center()).norm(), 5e-3);
    }
}

TEST(MultiCameraRig, LoadMultiCameraRigCalibrationJsonAndTrackFourLensFrames) {
    const auto tmp = std::filesystem::temp_directory_path() / "lfs_test_ncam_rig_json";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp);
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code e;
            std::filesystem::remove_all(dir, e);
        }
    } cleanup{tmp};

    const auto rig_json = tmp / "quad_rig.json";
    {
        std::ofstream out(rig_json);
        out << R"({
            "rig_type": "multi_camera",
            "cameras": [
                {
                    "name": "front",
                    "projection_model": "PINHOLE",
                    "width": 1280, "height": 720,
                    "fx": 760.0, "fy": 760.0, "cx": 640.0, "cy": 360.0,
                    "R_sr": [[1,0,0],[0,1,0],[0,0,1]],
                    "t_sr": [0.0, 0.0, -0.2]
                },
                {
                    "name": "right",
                    "projection_model": "OPENCV",
                    "width": 1280, "height": 720,
                    "fx": 760.0, "fy": 760.0, "cx": 640.0, "cy": 360.0,
                    "k1": -0.05, "k2": 0.01,
                    "T_sensor_from_rig": [[0,0,-1,0],[0,1,0,0],[1,0,0,-0.2],[0,0,0,1]]
                },
                {
                    "name": "back",
                    "projection_model": "PINHOLE",
                    "width": 1280, "height": 720,
                    "fx": 760.0, "fy": 760.0, "cx": 640.0, "cy": 360.0,
                    "T_rig_from_sensor": [[-1,0,0,0],[0,1,0,0],[0,0,-1,-0.2],[0,0,0,1]]
                },
                {
                    "name": "left",
                    "projection_model": "OPENCV_FISHEYE",
                    "width": 1280, "height": 720,
                    "fx": 680.0, "fy": 680.0, "cx": 640.0, "cy": 360.0,
                    "distortion_coefficients_k1_k2_k3_k4": [-0.02, 0.005, 0.0, 0.0],
                    "q_sr": [0.70710678, 0.0, 0.70710678, 0.0],
                    "sensor_origin_in_rig": [-0.2, 0.0, 0.0]
                }
            ]
        })";
    }
    const auto transforms_json = tmp / "transforms.json";
    {
        std::ofstream out(transforms_json);
        out << R"({"frames": []})";
    }

    EXPECT_TRUE(isMultiCameraRigCalibrationJson(rig_json));
    EXPECT_FALSE(isMultiCameraRigCalibrationJson(transforms_json));
    EXPECT_TRUE(lfs::core::is_slam_calibration_json(rig_json));
    EXPECT_FALSE(lfs::core::is_slam_calibration_json(transforms_json));

    const auto rig_opts = loadMultiCameraRigCalibration(rig_json);
    ASSERT_EQ(rig_opts.sensors.size(), 4u);
    const std::vector<std::filesystem::path> videos{"left.mp4", "front.mp4", "back.mp4", "right.mp4"};
    bool positional = true;
    const auto ordered_rig = resolveMultiCameraRigCalibration(rig_json, videos, &positional);
    ASSERT_TRUE(ordered_rig);
    EXPECT_FALSE(positional);
    EXPECT_EQ(ordered_rig->sensors[0].name, "left");
    EXPECT_EQ(ordered_rig->sensors[1].name, "front");
    EXPECT_EQ(ordered_rig->sensors[3].name, "right");
    EXPECT_NEAR(ordered_rig->sensors[1].t_sr.z(), -0.2, 1e-6);
    EXPECT_THROW((void)resolveMultiCameraRigCalibration(rig_json, {"front.mp4"}), std::invalid_argument);
    EXPECT_THROW((void)resolveMultiCameraRigCalibration(rig_json, {"front.mp4", "front.mov", "back.mp4", "right.mp4"}),
                 std::invalid_argument);
    EXPECT_THROW((void)resolveMultiCameraRigCalibration(rig_json, {"left.mp4", "other.mp4", "back.mp4", "right.mp4"}),
                 std::invalid_argument);

    const auto positional_rig =
        resolveMultiCameraRigCalibration(rig_json, {"a.mp4", "b.mp4", "c.mp4", "d.mp4"}, &positional);
    ASSERT_TRUE(positional_rig);
    EXPECT_TRUE(positional);
    EXPECT_EQ(positional_rig->sensors.front().name, "front");

    Options trimmed_options;
    for (const auto& video : videos) {
        const auto path = tmp / video;
        std::ofstream out(lfs::core::native_fs::native_path(path));
        ASSERT_TRUE(out);
        trimmed_options.videos.push_back(path);
    }
    trimmed_options.calibration = rig_json;
    trimmed_options.range.out_time = 1.0;
    Session session;
    const auto revision = session.snapshot()->revision;
    try {
        session.start(trimmed_options);
        ADD_FAILURE() << "SLAM accepted a trimmed synchronized rig";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), LOC("capture.err_rig_range"));
    }
    EXPECT_FALSE(session.snapshot()->running);
    EXPECT_EQ(session.snapshot()->revision, revision);

    const CameraModel cam = CameraModel::fromMultiCameraRig(rig_opts);
    EXPECT_EQ(cam.sensorCount(), 4u);
    EXPECT_NEAR(cam.sensorOriginInRig(0).z(), 0.2, 1e-6);
    EXPECT_NEAR(cam.sensorOriginInRig(1).x(), 0.2, 1e-6);
    EXPECT_NEAR(cam.sensorOriginInRig(2).z(), -0.2, 1e-6);
    EXPECT_NEAR(cam.sensorOriginInRig(3).x(), -0.2, 1e-6);
    EXPECT_NEAR(cam.baseline(0, 2), 0.4, 1e-6);
    EXPECT_NEAR(cam.baseline(1, 3), 0.4, 1e-6);

    // Verify SlamEngine initializes and tracks with all 4 SpatialGrids & sensor_inliers slots.
    FrameData fd;
    fd.ensureGridCount(4);
    EXPECT_EQ(fd.grids.size(), 4u);
    for (unsigned s = 0; s < 4; ++s) {
        Observation o;
        o.pixel = {640.0, 360.0};
        o.sensor = static_cast<uint8_t>(s);
        fd.observations.push_back(o);
    }
    for (unsigned s = 0; s < 4; ++s)
        fd.grids[s].build(fd.observations, s, 1280, 720);
    for (unsigned s = 0; s < 4; ++s)
        EXPECT_EQ(fd.grids[s].indices.size(), 1u);
}

TEST(MultiCameraRig, SeparateVideoResolverLeavesOtherCalibrationFormatsToTheirLoaders) {
    const auto temp = lfs::core::native_fs::temp_directory_path() /
                      ("lfs-rig-calibration-" + lfs::core::generate_uuid_v4().to_string());
    lfs::core::native_fs::create_directories(temp);
    const auto path = temp / "rig.json";
    const auto check = [&](const char* json) {
        {
            std::ofstream out(lfs::core::native_fs::native_path(path));
            out << json;
        }
        EXPECT_FALSE(isMultiCameraRigCalibrationJson(path));
        EXPECT_FALSE(resolveMultiCameraRigCalibration(path, {"recording.insv"}));
    };
    check(R"({"schema":"lichtfeld-rig-v1","cameras":[{"width":1280,"height":720,"fx":760},{"width":1280,"height":720,"fx":760}],"provenance":{}})");
    check(R"({"projection_model":"PINHOLE","width":1280,"height":720,"fx":760,"sensors":[{"type":"imu"}]})");
    check(R"({"rig_type":42,"cameras":[{"width":1280,"height":720,"fx":760}]})");
    {
        std::ofstream out(lfs::core::native_fs::native_path(path));
        out << R"({"rig_type":"multi_camera","cameras":[{}]})";
    }
    EXPECT_THROW((void)resolveMultiCameraRigCalibration(path, {"a.mp4", "b.mp4"}), std::invalid_argument);
    std::error_code error;
    lfs::core::native_fs::remove_all(temp, error);
}

TEST(MultiCameraRig, ClassifyMixedMultiCameraDropAndCaptureMaskN) {
    const auto tmp = std::filesystem::temp_directory_path() / "lfs_test_mixed_drop";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp / "cam_a");
    std::filesystem::create_directories(tmp / "cam_b");
    std::filesystem::create_directories(tmp / "masks");
    std::filesystem::create_directories(tmp / "colmap_ds");
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code e;
            std::filesystem::remove_all(dir, e);
        }
    } cleanup{tmp};

    auto touch = [](const std::filesystem::path& p, const std::string& content = "x") {
        std::ofstream o(p, std::ios::binary);
        o << content;
    };
    const auto vid_a = tmp / "cam_a" / "clip01.mp4";
    const auto vid_b = tmp / "cam_b" / "clip02.mp4";
    const auto vid_loose = tmp / "clip03.mov";
    const auto calib = tmp / "rig_calib.json";
    const auto static_mask = tmp / "lens_mask.png";
    const auto seq_mask0 = tmp / "masks" / "0000.png";
    const auto seq_mask1 = tmp / "masks" / "0001.png";
    const auto splat = tmp / "scene.ply";
    touch(vid_a);
    touch(vid_b);
    touch(vid_loose);
    touch(calib, R"({"rig_type":"multi_camera","cameras":[{"width":1280,"height":720,"fx":700,"fy":700},{"width":1280,"height":720,"fx":700,"fy":700}]})");
    touch(splat);
    touch(tmp / "colmap_ds" / "transforms.json", R"({"frames":[]})");

    // Write valid 16x16 grayscale PNG masks so CaptureMaskSpec file loading is exercised end-to-end.
    auto mask_tensor = lfs::core::Tensor::empty({16, 16, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    uint8_t* ptr = mask_tensor.ptr<uint8_t>();
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            const uint8_t v = (x < 8) ? 0 : 255;
            const size_t idx = 3 * (size_t(y) * 16 + size_t(x));
            ptr[idx] = ptr[idx + 1] = ptr[idx + 2] = v;
        }
    }
    lfs::core::save_image_u8(static_mask, mask_tensor);
    lfs::core::save_image_u8(seq_mask0, mask_tensor);
    lfs::core::save_image_u8(seq_mask1, mask_tensor);

    // 1. Clean mixed multi-camera drop: 2 camera folders + 1 loose video + rig calibration JSON + static mask + mask folder.
    const auto bundle = lfs::core::classify_slam_capture_drop(
        {tmp / "cam_b", vid_loose, calib, static_mask, tmp / "masks", tmp / "cam_a"});
    EXPECT_TRUE(bundle.is_clean_slam_drop());
    EXPECT_TRUE(bundle.unhandled.empty());
    ASSERT_EQ(bundle.videos.size(), 3u);
    EXPECT_EQ(bundle.calibration_json, calib);
    EXPECT_EQ(bundle.mask_paths.size(), 2u);

    // 2. Drop mixing a splat or training dataset must record them in unhandled and NOT claim clean SLAM drop.
    const auto dirty = lfs::core::classify_slam_capture_drop({vid_loose, splat, tmp / "colmap_ds"});
    EXPECT_FALSE(dirty.is_clean_slam_drop());
    EXPECT_EQ(dirty.unhandled.size(), 2u);

    // 3. Generalized N-lens CaptureMaskSpec supports arbitrary lens indices (e.g. lens 2 & lens 3).
    CaptureMaskSpec spec;
    EXPECT_TRUE(spec.setStaticLensMaskFromFile(3, static_mask));
    EXPECT_EQ(spec.loadFrameMasksFromDirectory(2, tmp / "masks"), 2u);
    EXPECT_TRUE(spec.hasExternalMasks());
    EXPECT_TRUE(spec.hasExternalMasksForLens(2));
    EXPECT_TRUE(spec.hasExternalMasksForLens(3));
    EXPECT_FALSE(spec.isPixelValid(3, 0, 0.2, 0.5)); // left half masked (0)
    EXPECT_TRUE(spec.isPixelValid(3, 0, 0.8, 0.5));  // right half valid (255)
    EXPECT_TRUE(spec.hasFrameMask(2, 0));
    EXPECT_TRUE(spec.hasFrameMask(2, 1));
}

TEST(SubmapMerge, NonRootSeamReRootsSpanningTreeAndPopulatesOutwardNormalsAndDistortion) {
    Calibration cal = makePinhole(1280, 720, 820.0);
    cal.model = Calibration::Model::RadialTangential;
    cal.k = {-0.08, 0.02, 0.0, 0.0};
    cal.p1 = 0.001;
    cal.p2 = -0.001;
    const CameraModel cam = CameraModel::fromMono(cal);

    std::mt19937_64 rng(771122);
    std::uniform_real_distribution<double> ux(-3.0, 5.0);
    std::uniform_real_distribution<double> uy(-1.8, 1.8);
    std::uniform_real_distribution<double> uz(4.5, 9.0);
    std::vector<Eigen::Vector3d> true_pts;
    for (size_t i = 0; i < 120; ++i)
        true_pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs = makeDistinctDescriptors(true_pts.size(), 554433);

    std::vector<SE3> all_poses;
    for (int k = 0; k < 9; ++k) {
        const double x = double(k) * 0.45;
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(-0.04 * double(k - 4), Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d center(x, 0.05 * double(k), 0.0);
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        all_poses.push_back(SE3{R_cw, -(R_cw * center)});
    }

    // Submap 0 covers poses 0..4.
    // Submap 1 is reversed (poses 8, 7, 6, 5, 4, 3) so its spanning root is pose 8 (far from submap 0)
    // and its overlapping seam keyframes are its LAST keyframes (non-root!), forcing spanning-tree re-rooting!
    std::vector<SE3> poses_a(all_poses.begin(), all_poses.begin() + 5);
    std::vector<SE3> poses_b(all_poses.begin() + 3, all_poses.end());
    std::reverse(poses_b.begin(), poses_b.end());

    Sim3 S_sub1;
    S_sub1.s = 1.25;
    S_sub1.R = Eigen::AngleAxisd(15.0 * std::numbers::pi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
    S_sub1.t = Eigen::Vector3d(1.2, -0.5, 0.8);

    std::vector<TrackedSubmap> submaps;
    submaps.push_back(buildSyntheticSubmap(0, cam, poses_a, true_pts, descs, Sim3{}, 0.1, 303));
    submaps.push_back(buildSyntheticSubmap(1, cam, poses_b, true_pts, descs, S_sub1, 0.1, 404));

    auto merged_map = std::make_unique<SlamMap>();
    CameraModel merged_cam = cam;
    SubmapMergeOptions mopts;
    mopts.fix_scale = false;
    mopts.min_inliers = 12;
    mopts.run_global_ba = true;
    mopts.global_ba_budget_seconds = 5.0;

    const auto report = mergeSubmaps(*merged_map, merged_cam, submaps, mopts);
    ASSERT_EQ(report.submaps_merged, 2u);
    EXPECT_EQ(report.submaps_disconnected, 0u);

    // Every single keyframe in the merged map must reach ONE unique spanning root with zero cycles!
    size_t root_count = 0;
    uint32_t unique_root = 0;
    for (const uint32_t kid : merged_map->keyframe_order) {
        const auto kf = merged_map->getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        if (kf->spanning_parent == 0) {
            ++root_count;
            unique_root = kid;
        }
        std::unordered_set<uint32_t> visited;
        uint32_t cur = kid;
        while (cur != 0) {
            ASSERT_TRUE(visited.insert(cur).second) << "Cycle detected in merged spanning tree at KF " << cur;
            const auto ckf = merged_map->getKeyframe(cur);
            ASSERT_NE(ckf, nullptr);
            if (ckf->spanning_parent == 0)
                break;
            cur = ckf->spanning_parent;
        }
        EXPECT_EQ(cur, merged_map->keyframe_order.front());
    }
    EXPECT_EQ(root_count, 1u);
    EXPECT_EQ(unique_root, merged_map->keyframe_order.front());

    // populateSnapshotFromMergedMap must emit outward unit normals (opposite mean_normal), distortion, & tracked_frames.
    ParallelSubmapResult par;
    par.merged_map = std::move(merged_map);
    par.merged_camera = merged_cam;
    par.merge_report = report;
    par.total_frames_processed = 11;
    Snapshot snap;
    populateSnapshotFromMergedMap(par, snap);
    EXPECT_EQ(snap.lens_count, 1u);
    EXPECT_EQ(snap.tracked_frames, snap.trajectory.size());
    EXPECT_NEAR(snap.radial_distortion[0], -0.08, 1e-6);
    EXPECT_NEAR(snap.tangential_distortion[0], 0.001, 1e-6);
    ASSERT_TRUE(snap.point_normals.is_valid());
    const float* np = snap.point_normals.ptr<float>();
    size_t outward_z_neg = 0;
    for (size_t i = 0; i < snap.map_points; ++i) {
        const Eigen::Vector3f n(np[3 * i + 0], np[3 * i + 1], np[3 * i + 2]);
        ASSERT_TRUE(n.allFinite());
        if (n.squaredNorm() > 0.5f) {
            EXPECT_NEAR(n.norm(), 1.0f, 1e-3f);
            // Cameras sit near z=0 looking toward +z points; outward normals point toward cameras (-z).
            if (n.z() < 0.0f)
                ++outward_z_neg;
        }
    }
    EXPECT_GT(outward_z_neg, snap.map_points / 2);
}

TEST(NativeSlamImuTest, SingleDropped100HzSampleInflatesSigmaWithoutDroppingPrior) {
    // Construct a 100 Hz IMU stream rotating at constant 0.8 rad/s around Y, plus an identical stream
    // with one dropped sample (dt = 20 ms) and a third stream with a 70 ms dropout.
    const Eigen::Vector3d omega(0.0, 0.8, 0.0);
    auto make_stream = [&](double drop_start, double drop_end) {
        std::vector<ImuSample> samples;
        for (int i = 0; i <= 50; ++i) {
            const double t = 0.01 * double(i);
            if (t > drop_start && t < drop_end)
                continue;
            samples.push_back(ImuSample{t, omega, Eigen::Vector3d(0.0, 0.0, 9.80665)});
        }
        return std::make_shared<const ImuMeasurements>(
            std::move(samples), Eigen::Matrix3d::Identity(), 0.002, 0.02, 0.02, "test_100hz");
    };

    const auto clean_src = make_stream(-1.0, -1.0);
    const auto single_drop_src = make_stream(0.195, 0.205); // drops t=0.20 -> dt = 0.02 s
    const auto big_gap_src = make_stream(0.195, 0.265);     // drops 7 samples -> dt = 0.08 s

    auto eval_interval = [](const std::shared_ptr<const ImuMeasurements>& src) {
        FrameMotion m0, m1;
        m0.timestamp = 0.10;
        m1.timestamp = 0.30;
        m0.source = src;
        m1.source = src;
        m0.rotation_enabled = true;
        m1.rotation_enabled = true;
        return integrateRelativeRotation(m0, m1, Eigen::Vector3d::Zero(), 1.0, 0.0);
    };

    const auto r_clean = eval_interval(clean_src);
    const auto r_drop = eval_interval(single_drop_src);
    const auto r_gap = eval_interval(big_gap_src);

    ASSERT_TRUE(r_clean.has_value());
    ASSERT_TRUE(r_drop.has_value());
    EXPECT_FALSE(r_gap.has_value());

    const Eigen::Matrix3d R_expected = expSO3(-omega * 0.20);
    const double err_clean = Eigen::AngleAxisd(r_clean->current_from_previous * R_expected.transpose()).angle();
    const double err_drop = Eigen::AngleAxisd(r_drop->current_from_previous * R_expected.transpose()).angle();
    EXPECT_LT(err_clean, 1e-6);
    EXPECT_LT(err_drop, 1e-6);
    EXPECT_GT(r_drop->sigma_rad, r_clean->sigma_rad);
}

TEST(NativeSlamImuTest, CaptureMotionStationarityGateRejectsWalkingBiasAndRecoversRestBias) {
    rig::RigFrontendOptions rig_opts;
    rig_opts.cameras[0].R_sr = Eigen::Matrix3d::Identity();
    rig_opts.cameras[0].t_sr = Eigen::Vector3d::Zero();

    auto make_meta = [](const std::vector<ViImuSample>& samples) {
        RecordingMetadata meta;
        auto vi = std::make_shared<ViMcapMetadata>();
        vi->cameras[0].has_extrinsics = true;
        vi->cameras[0].R_cam_imu = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        vi->start_time_ns = 1'000'000'000ULL;
        vi->imu = samples;
        meta.vi_mcap = vi;
        return meta;
    };

    // Case 1: Slow walking motion with |w| = 0.03 rad/s (< 0.05 threshold!) and footstep accel variation
    // must NOT be absorbed into startup gyro bias.
    std::vector<ViImuSample> walking;
    for (int i = 0; i < 120; ++i) {
        ViImuSample s;
        s.timestamp_ns = 1'000'000'000ULL + uint64_t(i) * 10'000'000ULL;
        const double t = 0.01 * double(i);
        s.gyro_radps = {0.0, 0.0, 0.03 + 0.002 * std::sin(8.0 * t)};
        s.accel_mps2 = {0.8 * std::sin(12.0 * t), 0.5 * std::cos(10.0 * t), 9.80665 + 1.2 * std::sin(14.0 * t)};
        walking.push_back(s);
    }
    const auto walk_meta = make_meta(walking);
    CaptureMotion cm_walk(/*enabled=*/true, &walk_meta, &rig_opts);
    const auto fm_walk = cm_walk.frame(0.5);
    ASSERT_NE(fm_walk.source, nullptr);
    EXPECT_NEAR(fm_walk.source->samples[50].angular_velocity.z(), 0.03 + 0.002 * std::sin(8.0 * 0.5), 1e-6);

    // Case 2: Genuine stationary rest window with 0.018 rad/s bias + low sensor noise must recover and subtract bias.
    std::vector<ViImuSample> rest;
    for (int i = 0; i < 120; ++i) {
        ViImuSample s;
        s.timestamp_ns = 1'000'000'000ULL + uint64_t(i) * 10'000'000ULL;
        const double ripple = 0.0005 * double((i % 3) - 1);
        s.gyro_radps = {0.018 + ripple, -0.009, 0.006};
        s.accel_mps2 = {0.02 * ripple, -0.02 * ripple, 9.80665 + 0.02 * ripple};
        rest.push_back(s);
    }
    const auto rest_meta = make_meta(rest);
    CaptureMotion cm_rest(/*enabled=*/true, &rest_meta, &rig_opts);
    const auto fm_rest = cm_rest.frame(0.5);
    ASSERT_NE(fm_rest.source, nullptr);
    EXPECT_NEAR(fm_rest.source->samples[50].angular_velocity.x(), 0.0, 1e-3);
    EXPECT_NEAR(fm_rest.source->samples[50].angular_velocity.y(), 0.0, 1e-3);
    EXPECT_NEAR(fm_rest.source->samples[50].angular_velocity.z(), 0.0, 1e-3);
}

TEST(NativeSlamCameraModel, MonoMonotonicFoldLimitRejectsPastFoldRays) {
    // 1. RadialTangential with strong negative k1 folds radially: d(r*(1 + k1*r^2))/dr = 1 + 3*k1*r^2 = 0
    // at r = sqrt(-1 / (3 * k1)). For k1 = -0.35, fold occurs at r ~ 0.976.
    Calibration rt = makePinhole(1280, 720, 400.0);
    rt.model = Calibration::Model::RadialTangential;
    rt.k = {-0.35, 0.0, 0.0, 0.0};
    const CameraModel rt_cam = CameraModel::fromMono(rt);

    Eigen::Vector2d uv;
    Eigen::Matrix<double, 2, 3> J;
    // Ray well inside monotonic region (r = 0.5 < 0.976) succeeds with finite Jacobian.
    EXPECT_TRUE(rt_cam.projectRig(0u, Eigen::Vector3d(0.5, 0.0, 1.0), uv, false));
    EXPECT_TRUE(rt_cam.projectRigWithJacobian(0u, Eigen::Vector3d(0.5, 0.0, 1.0), uv, J, false));
    EXPECT_TRUE(J.allFinite());
    // Ray past the fold turning point (r = 1.4 > 0.976) must be rejected by both projection and Jacobian paths.
    EXPECT_FALSE(rt_cam.projectRig(0u, Eigen::Vector3d(1.4, 0.0, 1.0), uv, false));
    EXPECT_FALSE(rt_cam.projectRigWithJacobian(0u, Eigen::Vector3d(1.4, 0.0, 1.0), uv, J, false));

    // 2. Fisheye with strong negative k1 = -0.30 folds around theta ~ 1.05 rad (d(theta*(1 + k1*theta^2))/dtheta = 0).
    Calibration fe = makeFisheye(1280, 720);
    fe.k = {-0.30, 0.0, 0.0, 0.0};
    const CameraModel fe_cam = CameraModel::fromMono(fe);
    // theta = 0.5 rad (inside monotonic region) succeeds.
    EXPECT_TRUE(fe_cam.projectRig(0u, Eigen::Vector3d(std::sin(0.5), 0.0, std::cos(0.5)), uv, false));
    EXPECT_TRUE(fe_cam.projectRigWithJacobian(0u, Eigen::Vector3d(std::sin(0.5), 0.0, std::cos(0.5)), uv, J, false));
    // theta = 1.35 rad (past fold) must be rejected by both paths.
    EXPECT_FALSE(fe_cam.projectRig(0u, Eigen::Vector3d(std::sin(1.35), 0.0, std::cos(1.35)), uv, false));
    EXPECT_FALSE(fe_cam.projectRigWithJacobian(0u, Eigen::Vector3d(std::sin(1.35), 0.0, std::cos(1.35)), uv, J, false));
}

TEST(NativeSlamGeometry, SolveSim3RansacLoRefitHandlesLowInlierNoisyData) {
    const CameraModel cam = CameraModel::fromMono(makePinhole(1280, 720, 800.0));
    const SE3 T_a_cw = SE3{};
    const SE3 T_b_cw = SE3{};
    Sim3 S_gt;
    S_gt.s = 2.6;
    S_gt.R = expSO3(Eigen::Vector3d(0.18, -0.22, 0.12));
    S_gt.t = Eigen::Vector3d(0.45, -0.30, 0.70);

    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> u_xy(-2.0, 2.0);
    std::uniform_real_distribution<double> u_z(2.5, 7.0);
    std::normal_distribution<double> noise_3d(0.0, 0.008);
    std::normal_distribution<double> noise_px(0.0, 0.4);

    std::vector<Sim3Observation> obs;
    // 28 noisy inliers + 72 gross outliers (~28% inlier ratio).
    for (int i = 0; i < 28; ++i) {
        const Eigen::Vector3d pb(u_xy(rng), u_xy(rng), u_z(rng));
        const Eigen::Vector3d pa = S_gt * pb;
        Eigen::Vector2d uva, uvb;
        if (!cam.projectRig(0u, pa, uva, true) || !cam.projectRig(0u, pb, uvb, true)) {
            --i;
            continue;
        }
        Sim3Observation o;
        o.point_a = pa + Eigen::Vector3d(noise_3d(rng), noise_3d(rng), noise_3d(rng));
        o.point_b = pb + Eigen::Vector3d(noise_3d(rng), noise_3d(rng), noise_3d(rng));
        o.pixel_a = uva + Eigen::Vector2d(noise_px(rng), noise_px(rng));
        o.pixel_b = uvb + Eigen::Vector2d(noise_px(rng), noise_px(rng));
        obs.push_back(o);
    }
    for (int i = 0; i < 72; ++i) {
        const Eigen::Vector3d pa(u_xy(rng) * 3.0, u_xy(rng) * 3.0, u_z(rng));
        const Eigen::Vector3d pb(u_xy(rng) * 3.0, u_xy(rng) * 3.0, u_z(rng));
        Eigen::Vector2d uva(640.0 + 250.0 * u_xy(rng), 360.0 + 150.0 * u_xy(rng));
        Eigen::Vector2d uvb(640.0 + 250.0 * u_xy(rng), 360.0 + 150.0 * u_xy(rng));
        obs.push_back(Sim3Observation{pa, pb, uva, uvb, 0u, 0u});
    }

    const auto res = solveSim3Ransac(cam, T_a_cw, T_b_cw, obs, /*fix_scale=*/false, 5.0, 600, 0x12345ULL);
    ASSERT_TRUE(res.success);
    EXPECT_GE(res.inlier_count, 24u);
    EXPECT_NEAR(res.S_a_from_b.s, S_gt.s, 0.04);
    const double rot_err_deg =
        Eigen::AngleAxisd(res.S_a_from_b.R * S_gt.R.transpose()).angle() * (180.0 / std::numbers::pi);
    EXPECT_LT(rot_err_deg, 1.5);
    EXPECT_LT((res.S_a_from_b.t - S_gt.t).norm(), 0.08);
}

TEST(NativeSlamOptimizer, PoseGraphSim3ScaleInvariantAndFixScale) {
    auto run_loop = [](double world_scale, bool fix_scale) {
        constexpr int N = 24;
        std::vector<Sim3> gt(N);
        for (int i = 0; i < N; ++i) {
            const double ang = 2.0 * std::numbers::pi * double(i) / double(N);
            const Eigen::Vector3d c(world_scale * 5.0 * std::cos(ang), 0.0, world_scale * 5.0 * std::sin(ang));
            const Eigen::Matrix3d R_cw = Eigen::AngleAxisd(-ang, Eigen::Vector3d::UnitY()).toRotationMatrix();
            gt[size_t(i)] = Sim3(1.0, R_cw, -(R_cw * c));
        }

        // Accumulate progressive translation, rotation, and (when !fix_scale) scale drift along the ring.
        auto sim3_center = [](const Sim3& S) -> Eigen::Vector3d {
            return S.inverse().t;
        };
        std::vector<PoseGraphNode> nodes(N);
        for (int i = 0; i < N; ++i) {
            const double frac = double(i) / double(N - 1);
            const double drift_s = fix_scale ? 1.0 : (1.0 + 0.14 * frac);
            const Eigen::Matrix3d drift_R = expSO3(Eigen::Vector3d(0.0, 0.12 * frac, 0.02 * frac));
            const Eigen::Vector3d drift_c = sim3_center(gt[size_t(i)]) * drift_s +
                                            Eigen::Vector3d(0.4 * world_scale * frac, 0.1 * world_scale * frac, 0.0);
            const Eigen::Matrix3d R_d = drift_R * gt[size_t(i)].R;
            nodes[size_t(i)] = PoseGraphNode{uint32_t(i + 1), Sim3(drift_s, R_d, -(drift_s * R_d * drift_c)), i == 0};
        }

        std::vector<PoseGraphEdge> edges;
        for (int i = 0; i + 1 < N; ++i) {
            // Sequential odometry edges come from true relative transforms.
            edges.push_back(PoseGraphEdge{i, i + 1, gt[size_t(i)] * gt[size_t(i + 1)].inverse(), 1.0, 1.0});
        }
        // Loop edge tying node N-1 back to node 0 with true relative transform.
        edges.push_back(PoseGraphEdge{0, N - 1, gt[0] * gt[size_t(N - 1)].inverse(), 4.0, 4.0});

        EXPECT_TRUE(optimizePoseGraphSim3(nodes, edges, fix_scale, 30));

        double max_rel_pos_err = 0.0;
        for (int i = 0; i < N; ++i) {
            if (fix_scale)
                EXPECT_NEAR(nodes[size_t(i)].S_cw.s, 1.0, 1e-12);
            const double rel_err = (sim3_center(nodes[size_t(i)].S_cw) - sim3_center(gt[size_t(i)])).norm() / (5.0 * world_scale);
            max_rel_pos_err = std::max(max_rel_pos_err, rel_err);
        }
        return max_rel_pos_err;
    };

    const double err_tiny = run_loop(0.02, false);
    const double err_unit = run_loop(1.0, false);
    const double err_huge = run_loop(25.0, false);
    const double err_se3 = run_loop(1.0, true);

    EXPECT_LT(err_tiny, 0.01);
    EXPECT_LT(err_unit, 0.01);
    EXPECT_LT(err_huge, 0.01);
    EXPECT_LT(err_se3, 0.01);
    EXPECT_NEAR(err_tiny, err_unit, 0.005);
    EXPECT_NEAR(err_huge, err_unit, 0.005);
}

TEST(NativeSlamMap, DescriptorDirtyAndRecentLandmarksTracking) {
    SlamMap map;
    auto kf1 = std::make_shared<Keyframe>();
    kf1->pose_cw = SE3{};
    Observation obs1;
    obs1.pixel = {640.0, 360.0};
    obs1.rig_origin = Eigen::Vector3d::Zero();
    obs1.rig_dir = Eigen::Vector3d::UnitZ();
    kf1->observations.push_back(obs1);
    kf1->descriptors.assign(kRootSiftDim, 11u);
    kf1->landmark_ids.assign(1, 0);
    auto added1 = map.addKeyframe(kf1);

    auto kf2 = std::make_shared<Keyframe>();
    kf2->pose_cw = SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.5, 0.0, 0.0));
    kf2->observations.push_back(obs1);
    kf2->descriptors.assign(kRootSiftDim, 77u);
    kf2->landmark_ids.assign(1, 0);
    auto added2 = map.addKeyframe(kf2);

    auto lm = map.createLandmark(Eigen::Vector3d(0.0, 0.0, 4.0), added1->id, {0.5f, 0.5f, 0.5f});
    ASSERT_NE(lm, nullptr);
    EXPECT_EQ(map.recent_landmarks.size(), 1u);
    EXPECT_EQ(map.recent_landmarks.front(), lm->id);
    EXPECT_TRUE(lm->descriptor_dirty);

    map.addObservation(added1->id, 0, lm->id);
    map.updateLandmarkGeometry(*lm);
    EXPECT_FALSE(lm->descriptor_dirty);
    EXPECT_EQ(lm->descriptor[0], 11u);

    // Sentinel descriptor check: updating position alone does NOT recompute medoid descriptor.
    lm->descriptor[0] = 222u;
    lm->position = Eigen::Vector3d(0.1, 0.0, 4.2);
    map.updateLandmarkGeometry(*lm);
    EXPECT_EQ(lm->descriptor[0], 222u);

    // Adding a second observation marks descriptor_dirty and recomputes medoid on next geometry update.
    map.addObservation(added2->id, 0, lm->id);
    EXPECT_TRUE(lm->descriptor_dirty);
    map.updateLandmarkGeometry(*lm);
    EXPECT_FALSE(lm->descriptor_dirty);
    EXPECT_NE(lm->descriptor[0], 222u);

    map.clear();
    EXPECT_TRUE(map.recent_landmarks.empty());
}

TEST(NativeSlamEngine, StereoRigMultiLensTrackingIrregularDtAndUpdateCamera) {
    // 2-lens forward-facing stereo rig with 0.30 m baseline observing shared 3D landmarks from both sensors.
    MultiCameraRigOptions opts;
    opts.source = "synthetic-stereo";
    for (unsigned s = 0; s < 2; ++s) {
        MultiCameraRigSensor sensor;
        sensor.name = "cam" + std::to_string(s);
        sensor.calibration = makePinhole(1280, 720, 750.0);
        sensor.R_sr = Eigen::Matrix3d::Identity();
        sensor.t_sr = Eigen::Vector3d(s == 0 ? 0.0 : -0.30, 0.0, 0.0);
        opts.sensors.push_back(std::move(sensor));
    }
    const CameraModel cam = CameraModel::fromMultiCameraRig(opts);

    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = false; // Exercise async mapper + loop closer worker pause/resume.
    cfg.enable_loop_closure = true;
    cfg.final_global_ba_budget_seconds = 0.0;
    std::stop_source stop;
    SlamEngine engine(cam, cfg, stop.get_token());

    // Generate 120 3D landmarks visible from both lenses at depth matching 45x rig baseline (~13.5 m).
    std::mt19937 rng(98765);
    std::uniform_real_distribution<double> ux(-5.0, 5.0);
    std::uniform_real_distribution<double> uy(-3.0, 3.0);
    std::uniform_real_distribution<double> uz(10.0, 17.0);
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(120);
    for (int i = 0; i < 120; ++i)
        pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs = makeDistinctDescriptors(pts.size(), 123456);

    auto build_frame = [&](uint64_t fid, double t, const SE3& T_cw) {
        FrameData fd;
        fd.frame_id = fid;
        fd.timestamp = t;
        fd.ensureGridCount(2);
        for (size_t i = 0; i < pts.size(); ++i) {
            const Eigen::Vector3d p_rig = T_cw * pts[i];
            for (unsigned s = 0; s < 2; ++s) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(s, p_rig, uv, true, 12.0))
                    continue;
                const auto ray = cam.unprojectRig(s, uv);
                if (!ray)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.rig_origin = cam.sensorOriginInRig(s);
                obs.rig_dir = *ray;
                obs.sigma_px = 1.0f;
                obs.sensor = uint8_t(s);
                fd.observations.push_back(obs);
                fd.descriptors.insert(fd.descriptors.end(), descs[i].begin(), descs[i].end());
            }
        }
        fd.landmark_ids.assign(fd.observations.size(), 0);
        for (unsigned s = 0; s < 2; ++s)
            fd.grids[s].build(fd.observations, s, cam.width(s), cam.height(s));
        return fd;
    };

    // Initial step gives clear baseline parallax to initialize, followed by irregular frame intervals
    // (0.04 s, 0.04 s, 0.16 s, 0.03 s, 0.12 s, 0.04 s) to exercise time-based SE(3) twist prediction.
    const std::vector<double> times = {0.00, 0.25, 0.29, 0.33, 0.49, 0.52, 0.64, 0.68};
    const Eigen::Matrix<double, 6, 1> twist =
        (Eigen::Matrix<double, 6, 1>() << 0.0, 0.12, 0.0, -4.5, 0.4, 1.2).finished();

    size_t dual_sensor_obs_frames = 0;
    for (size_t k = 0; k < times.size(); ++k) {
        const SE3 T_gt = expSE3(twist * times[k]);
        FrameData fd = build_frame(uint64_t(k + 1), times[k], T_gt);
        const TrackingMetrics m = engine.processFrame(fd);
        if (k >= 1) {
            ASSERT_TRUE(m.pose_valid) << "Failed tracking at step " << k << " (t=" << times[k] << ")";
            // Verify BOTH sensors observe landmarks simultaneously (not collapsed to 1 obs per landmark).
            std::unordered_map<uint32_t, uint8_t> sensor_mask;
            for (size_t i = 0; i < fd.landmark_ids.size(); ++i) {
                if (fd.landmark_ids[i] != 0)
                    sensor_mask[fd.landmark_ids[i]] |= uint8_t(1u << fd.observations[i].sensor);
            }
            size_t shared_both = 0;
            for (const auto& [lm_id, mask] : sensor_mask)
                if (mask == 3u)
                    ++shared_both;
            if (k >= 2 && shared_both >= 15)
                ++dual_sensor_obs_frames;
        }
    }
    EXPECT_GE(dual_sensor_obs_frames, 4u);

    // Exercise updateCameraModel while async loop closer + mapper threads are active (must not deadlock).
    engine.updateCameraModel(cam);
    engine.stopWorkers();
}

TEST(MultiCameraRig, CalibrationJsonAcceptsModelAliasAlongsideProjectionModel) {
    const auto tmp = lfs::core::native_fs::temp_directory_path() /
                     ("lfs-rig-model-alias-" + lfs::core::generate_uuid_v4().to_string());
    lfs::core::native_fs::create_directories(tmp);
    const auto rig_json = tmp / "rig.json";
    {
        std::ofstream out(lfs::core::native_fs::native_path(rig_json));
        out << R"({
            "cameras": [
                {"name": "cam_a", "model": "OPENCV_FISHEYE", "width": 1280, "height": 720,
                 "fx": 500, "fy": 500, "cx": 640, "cy": 360, "k1": -0.02, "k2": 0.005,
                 "R_sr": [[1,0,0],[0,1,0],[0,0,1]], "t_sr": [0,0,0]},
                {"name": "cam_b", "model": "OPENCV", "width": 1280, "height": 720,
                 "fx": 700, "fy": 700, "cx": 640, "cy": 360, "k1": -0.1, "k2": 0.02, "p1": 0.001, "p2": -0.001,
                 "R_sr": [[1,0,0],[0,1,0],[0,0,1]], "t_sr": [0.5,0,0]}
            ]
        })";
    }
    bool positional = true;
    const auto rig = resolveMultiCameraRigCalibration(rig_json, {"cam_b.mp4", "cam_a.mp4"}, &positional);
    ASSERT_TRUE(rig);
    EXPECT_FALSE(positional);
    ASSERT_EQ(rig->sensors.size(), 2u);
    EXPECT_EQ(rig->sensors[0].name, "cam_b");
    EXPECT_EQ(rig->sensors[0].calibration.model, Calibration::Model::RadialTangential);
    EXPECT_EQ(rig->sensors[1].name, "cam_a");
    EXPECT_EQ(rig->sensors[1].calibration.model, Calibration::Model::Fisheye);
    EXPECT_DOUBLE_EQ(rig->sensors[1].calibration.k[0], -0.02);

    // Hardware metadata in "model" (without "projection_model") must still default to PINHOLE.
    const auto hw_rig_json = tmp / "hw_rig.json";
    {
        std::ofstream out(lfs::core::native_fs::native_path(hw_rig_json));
        out << R"({
            "cameras": [
                {"name": "cam_a", "model": "ActionCam Mk2", "width": 1280, "height": 720,
                 "fx": 600, "fy": 600, "cx": 640, "cy": 360,
                 "R_sr": [[1,0,0],[0,1,0],[0,0,1]], "t_sr": [0,0,0]},
                {"name": "cam_b", "model": "ActionCam Mk2", "width": 1280, "height": 720,
                 "fx": 600, "fy": 600, "cx": 640, "cy": 360,
                 "R_sr": [[1,0,0],[0,1,0],[0,0,1]], "t_sr": [0.4,0,0]}
            ]
        })";
    }
    const auto hw_rig = resolveMultiCameraRigCalibration(hw_rig_json, {"cam_a.mp4", "cam_b.mp4"});
    ASSERT_TRUE(hw_rig);
    ASSERT_EQ(hw_rig->sensors.size(), 2u);
    EXPECT_EQ(hw_rig->sensors[0].calibration.model, Calibration::Model::Pinhole);
    EXPECT_EQ(hw_rig->sensors[1].calibration.model, Calibration::Model::Pinhole);

    // Non-string "projection_model" must throw instead of silently defaulting to PINHOLE.
    const auto bad_type_json = tmp / "bad_type.json";
    {
        std::ofstream out(lfs::core::native_fs::native_path(bad_type_json));
        out << R"({
            "cameras": [
                {"name": "cam_a", "projection_model": 42, "width": 1280, "height": 720,
                 "fx": 600, "fy": 600, "cx": 640, "cy": 360},
                {"name": "cam_b", "projection_model": "PINHOLE", "width": 1280, "height": 720,
                 "fx": 600, "fy": 600, "cx": 640, "cy": 360}
            ]
        })";
    }
    EXPECT_THROW((void)resolveMultiCameraRigCalibration(bad_type_json, {"cam_a.mp4", "cam_b.mp4"}), std::runtime_error);

    // Single-camera loadCalibration also accepts "model" alias.
    const auto single_json = tmp / "single_model.json";
    {
        std::ofstream out(lfs::core::native_fs::native_path(single_json));
        out << R"({"model": "OPENCV", "width": 1280, "height": 720,
                   "fx": 700, "fy": 700, "cx": 640, "cy": 360, "k1": -0.08, "k2": 0.015})";
    }
    EXPECT_TRUE(lfs::core::is_slam_calibration_json(single_json));
    std::stop_source stop;
    const auto single_cal = loadCalibration({}, single_json, 1280, 720, CameraVendor::Auto, stop.get_token());
    EXPECT_EQ(single_cal.model, Calibration::Model::RadialTangential);
    EXPECT_DOUBLE_EQ(single_cal.k[0], -0.08);
    EXPECT_DOUBLE_EQ(single_cal.k[1], 0.015);

    // Single-camera OPENCV_FISHEYE loadCalibration also accepts scalar k1..k4 keys.
    const auto single_fisheye_json = tmp / "single_fisheye_scalar.json";
    {
        std::ofstream out(lfs::core::native_fs::native_path(single_fisheye_json));
        out << R"({"projection_model": "OPENCV_FISHEYE", "width": 1280, "height": 720,
                   "fx": 420, "fy": 420, "cx": 640, "cy": 360,
                   "k1": -0.04, "k2": 0.012, "k3": -0.002, "k4": 0.0003})";
    }
    const auto fisheye_cal = loadCalibration({}, single_fisheye_json, 1280, 720, CameraVendor::Auto, stop.get_token());
    EXPECT_EQ(fisheye_cal.model, Calibration::Model::Fisheye);
    EXPECT_DOUBLE_EQ(fisheye_cal.k[0], -0.04);
    EXPECT_DOUBLE_EQ(fisheye_cal.k[1], 0.012);
    EXPECT_DOUBLE_EQ(fisheye_cal.k[2], -0.002);
    EXPECT_DOUBLE_EQ(fisheye_cal.k[3], 0.0003);

    // Single-camera OPENCV_FISHEYE accepts distortion_coeffs alias and rejects missing distortion keys.
    const auto single_fisheye_alias = tmp / "single_fisheye_coeffs_alias.json";
    {
        std::ofstream out(lfs::core::native_fs::native_path(single_fisheye_alias));
        out << R"({"projection_model": "OPENCV_FISHEYE", "width": 1280, "height": 720,
                   "fx": 420, "fy": 420, "cx": 640, "cy": 360,
                   "distortion_coeffs": [-0.04, 0.012, -0.002, 0.0003]})";
    }
    const auto alias_cal = loadCalibration({}, single_fisheye_alias, 1280, 720, CameraVendor::Auto, stop.get_token());
    EXPECT_EQ(alias_cal.model, Calibration::Model::Fisheye);
    EXPECT_DOUBLE_EQ(alias_cal.k[0], -0.04);
    EXPECT_DOUBLE_EQ(alias_cal.k[1], 0.012);
    EXPECT_DOUBLE_EQ(alias_cal.k[2], -0.002);
    EXPECT_DOUBLE_EQ(alias_cal.k[3], 0.0003);

    const auto single_fisheye_missing = tmp / "single_fisheye_missing_dist.json";
    {
        std::ofstream out(lfs::core::native_fs::native_path(single_fisheye_missing));
        out << R"({"projection_model": "OPENCV_FISHEYE", "width": 1280, "height": 720,
                   "fx": 420, "fy": 420, "cx": 640, "cy": 360})";
    }
    EXPECT_THROW(
        (void)loadCalibration({}, single_fisheye_missing, 1280, 720, CameraVendor::Auto, stop.get_token()),
        std::runtime_error);

    std::error_code ec;
    lfs::core::native_fs::remove_all(tmp, ec);
}

namespace {
    CameraModel makePoleRigCamera() {
        MultiCameraRigOptions opts;
        opts.source = "synthetic_pole_rig";
        const std::array<Eigen::Vector3d, 3> origins = {
            Eigen::Vector3d(0.0, 0.0, 0.0),
            Eigen::Vector3d(0.0, -0.62, 0.0),
            Eigen::Vector3d(0.0, -1.24, 0.0),
        };
        const std::array<double, 3> yaws_deg = {0.0, 12.0, -12.0};
        for (unsigned s = 0; s < 3; ++s) {
            MultiCameraRigSensor sensor;
            sensor.name = "pole_cam" + std::to_string(s);
            sensor.active = true;
            sensor.calibration.model = Calibration::Model::Fisheye;
            sensor.calibration.width = 960;
            sensor.calibration.height = 540;
            sensor.calibration.fx = 430.0;
            sensor.calibration.fy = 430.0;
            sensor.calibration.cx = 480.0;
            sensor.calibration.cy = 270.0;
            sensor.calibration.k = {-0.03, 0.01, -0.002, 0.0004};
            const double yaw_rad = yaws_deg[s] * std::numbers::pi / 180.0;
            sensor.R_sr = Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitY()).toRotationMatrix();
            sensor.t_sr = -(sensor.R_sr * origins[s]);
            opts.sensors.push_back(std::move(sensor));
        }
        return CameraModel::fromMultiCameraRig(opts);
    }

    struct PoleRigScene {
        CameraModel cam;
        std::vector<Eigen::Vector3d> pts;
        std::vector<QuantizedDesc> descs;
    };

    PoleRigScene makePoleRigScene() {
        PoleRigScene sc;
        sc.cam = makePoleRigCamera();
        std::mt19937 rng(454501);
        std::uniform_real_distribution<double> ux(-3.5, 5.5);
        std::uniform_real_distribution<double> uy(-3.2, 2.0);
        std::uniform_real_distribution<double> uz_near(2.5, 6.0);
        std::uniform_real_distribution<double> uz_far(6.0, 9.5);
        sc.pts.reserve(650);
        for (int i = 0; i < 400; ++i)
            sc.pts.emplace_back(ux(rng), uy(rng), uz_near(rng));
        for (int i = 0; i < 250; ++i)
            sc.pts.emplace_back(ux(rng), uy(rng), uz_far(rng));
        sc.descs = makeDistinctDescriptors(sc.pts.size(), 454502);
        return sc;
    }

    SE3 poleRigPoseAt(double t) {
        const Eigen::Vector3d C(0.5 * t, 0.03 * std::sin(4.0 * t), 1.1 * t);
        const double yaw = (3.0 * std::numbers::pi / 180.0) * std::sin(1.5 * t);
        const double pitch = (1.5 * std::numbers::pi / 180.0) * std::sin(2.3 * t);
        const Eigen::Matrix3d R_wc =
            Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix() *
            Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX()).toRotationMatrix();
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        return SE3(R_cw, -(R_cw * C));
    }

    FrameData buildPoleRigFrame(const PoleRigScene& sc, uint64_t fid, double t, const SE3& T_cw,
                                double stereo_keep_frac, uint64_t rng_seed,
                                std::vector<int>* obs_to_pt = nullptr) {
        FrameData fd;
        fd.frame_id = fid;
        fd.timestamp = t;
        const unsigned n_cams = sc.cam.sensorCount();
        fd.ensureGridCount(n_cams);
        std::vector<std::array<int32_t, 3>> pt_obs(sc.pts.size(), {-1, -1, -1});
        if (obs_to_pt)
            obs_to_pt->clear();

        for (size_t i = 0; i < sc.pts.size(); ++i) {
            const Eigen::Vector3d p_rig = T_cw * sc.pts[i];
            for (unsigned s = 0; s < n_cams; ++s) {
                Eigen::Vector2d uv;
                if (!sc.cam.projectRig(s, p_rig, uv, true, 10.0))
                    continue;
                const auto b_sensor = sc.cam.unprojectSensor(s, uv);
                const auto ray = sc.cam.unprojectRig(s, uv);
                if (!b_sensor || !ray)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b_sensor;
                obs.rig_origin = sc.cam.sensorOriginInRig(s);
                obs.rig_dir = *ray;
                obs.sigma_px = 1.0f;
                obs.sensor = uint8_t(s);
                const int32_t idx = int32_t(fd.observations.size());
                pt_obs[i][s] = idx;
                fd.observations.push_back(obs);
                fd.descriptors.insert(fd.descriptors.end(), sc.descs[i].begin(), sc.descs[i].end());
                if (obs_to_pt)
                    obs_to_pt->push_back(int(i));
            }
        }

        // Link cross-sensor stereo partners using the same 2.5 px triangulation check as session.cpp.
        std::mt19937 st_rng{static_cast<uint32_t>(rng_seed)};
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const SE3 id_pose;
        const std::array<std::pair<unsigned, unsigned>, 3> pairs = {{{0, 1}, {1, 2}, {0, 2}}};
        for (size_t i = 0; i < sc.pts.size(); ++i) {
            if (stereo_keep_frac < 1.0 && u01(st_rng) > stereo_keep_frac)
                continue;
            for (const auto& [s1, s2] : pairs) {
                const int32_t idx1 = pt_obs[i][s1];
                const int32_t idx2 = pt_obs[i][s2];
                if (idx1 < 0 || idx2 < 0)
                    continue;
                auto& o1 = fd.observations[size_t(idx1)];
                auto& o2 = fd.observations[size_t(idx2)];
                if (o1.stereo_partner >= 0 || o2.stereo_partner >= 0)
                    continue;
                const auto tri = triangulateRigObservations(
                    id_pose, o1.rig_origin, o1.rig_dir, id_pose, o2.rig_origin, o2.rig_dir);
                if (!tri.valid)
                    continue;
                Eigen::Vector2d uv1, uv2;
                if (!sc.cam.projectRig(s1, tri.position, uv1, true) ||
                    !sc.cam.projectRig(s2, tri.position, uv2, true))
                    continue;
                if ((uv1 - o1.pixel).squaredNorm() <= 6.25 && (uv2 - o2.pixel).squaredNorm() <= 6.25) {
                    o1.stereo_partner = idx2;
                    o2.stereo_partner = idx1;
                }
            }
        }

        fd.landmark_ids.assign(fd.observations.size(), 0);
        for (unsigned s = 0; s < n_cams; ++s)
            fd.grids[s].build(fd.observations, s, sc.cam.width(s), sc.cam.height(s));
        return fd;
    }
} // namespace

TEST(MultiCameraRig, PoleRigTwoViewInitRecoversMetricScaleFromCrossSensorStereo) {
    const PoleRigScene sc = makePoleRigScene();
    Initializer init(sc.cam);

    InitResult res;
    SE3 T_init_gt;
    std::vector<int> obs_to_pt_ref;
    for (int f = 0; f < 15; ++f) {
        const double t = double(f) / 15.0;
        const SE3 T_gt = poleRigPoseAt(t);
        std::vector<int> o2p;
        const FrameData fd = buildPoleRigFrame(sc, uint64_t(f + 1), t, T_gt, 1.0, 1000u + uint64_t(f), &o2p);
        if (f == 0)
            obs_to_pt_ref = o2p;
        res = init.tryInitialize(fd);
        if (res.initialized) {
            T_init_gt = T_gt;
            break;
        }
    }
    ASSERT_TRUE(res.initialized);
    ASSERT_TRUE(res.metric_scale);

    const double est_travel = res.curr_pose_cw.center().norm();
    const double gt_travel = T_init_gt.center().norm();
    ASSERT_GT(gt_travel, 0.05);
    EXPECT_NEAR(est_travel / gt_travel, 1.0, 0.02);

    std::vector<double> rel_errs;
    size_t with_partner = 0;
    for (const auto& pt : res.points) {
        if (pt.ref_partner_idx >= 0 || pt.curr_partner_idx >= 0)
            ++with_partner;
        ASSERT_LT(pt.ref_obs_idx, obs_to_pt_ref.size());
        const Eigen::Vector3d& gt_X = sc.pts[size_t(obs_to_pt_ref[pt.ref_obs_idx])];
        rel_errs.push_back((pt.world_pos - gt_X).norm() / std::max(0.1, gt_X.norm()));
    }
    std::nth_element(rel_errs.begin(), rel_errs.begin() + rel_errs.size() / 2, rel_errs.end());
    EXPECT_LT(rel_errs[rel_errs.size() / 2], 0.02);
    EXPECT_GE(with_partner * 3, res.points.size());
}

TEST(MultiCameraRig, PoleRigFirstSecondsTrackAtMetricScaleWithoutGiantCopy) {
    const PoleRigScene sc = makePoleRigScene();
    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = true;
    cfg.enable_loop_closure = false;
    cfg.final_global_ba_budget_seconds = 0.0;
    std::stop_source stop;
    SlamEngine engine(sc.cam, cfg, stop.get_token());

    std::unordered_map<uint64_t, SE3> gt_by_fid;
    std::unordered_map<uint64_t, std::vector<int>> o2p_by_fid;
    for (int f = 0; f < 60; ++f) {
        const double t = double(f) / 15.0;
        const SE3 T_gt = poleRigPoseAt(t);
        const uint64_t fid = uint64_t(f + 1);
        gt_by_fid[fid] = T_gt;
        std::vector<int> o2p;
        FrameData fd = buildPoleRigFrame(sc, fid, t, T_gt, 1.0, 2000u + uint64_t(f), &o2p);
        o2p_by_fid[fid] = std::move(o2p);
        engine.processFrame(fd);
    }

    const auto& map = engine.map();
    ASSERT_GE(map.keyframe_order.size(), 6u);
    const auto kf1 = map.getKeyframe(1);
    ASSERT_NE(kf1, nullptr);
    const Eigen::Vector3d c1_est = kf1->pose_cw.center();
    const Eigen::Vector3d c1_gt = gt_by_fid.at(kf1->frame_id).center();

    size_t checked_kfs = 0;
    for (const uint32_t kid : map.keyframe_order) {
        const auto kf = map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        const double gt_dist = (gt_by_fid.at(kf->frame_id).center() - c1_gt).norm();
        if (gt_dist > 0.10) {
            const double est_dist = (kf->pose_cw.center() - c1_est).norm();
            EXPECT_NEAR(est_dist / gt_dist, 1.0, 0.03) << "KF " << kid << " frame " << kf->frame_id;
            ++checked_kfs;
        }
    }
    EXPECT_GE(checked_kfs, 5u);

    size_t lm_total = 0;
    size_t lm_within_5pct = 0;
    size_t lm_over_25pct = 0;
    size_t kf12_lms = 0;
    size_t kf12_cross_sensor = 0;
    for (const auto& [lm_id, lm] : map.landmarks) {
        if (!lm || lm->erased || lm->observations.empty())
            continue;
        const auto [okf_id, oidx] = lm->observations.front();
        const auto okf = map.getKeyframe(okf_id);
        if (!okf || oidx >= o2p_by_fid.at(okf->frame_id).size())
            continue;
        const Eigen::Vector3d& gt_X = sc.pts[size_t(o2p_by_fid.at(okf->frame_id)[oidx])];
        const double rel_err = (lm->position - gt_X).norm() / std::max(0.1, gt_X.norm());
        ++lm_total;
        if (rel_err <= 0.05)
            ++lm_within_5pct;
        if (rel_err > 0.25)
            ++lm_over_25pct;

        bool in_kf12 = false;
        uint8_t sensor_mask = 0;
        for (const auto& [kid, oi] : lm->observations) {
            if (kid == 1 || kid == 2) {
                in_kf12 = true;
                if (const auto k = map.getKeyframe(kid); k && oi < k->observations.size())
                    sensor_mask |= uint8_t(1u << k->observations[oi].sensor);
            }
        }
        if (in_kf12) {
            ++kf12_lms;
            if ((sensor_mask & (sensor_mask - 1)) != 0)
                ++kf12_cross_sensor;
        }
    }
    ASSERT_GT(lm_total, 100u);
    EXPECT_GE(double(lm_within_5pct) / double(lm_total), 0.98);
    EXPECT_EQ(lm_over_25pct, 0u);
    ASSERT_GT(kf12_lms, 50u);
    EXPECT_GE(double(kf12_cross_sensor) / double(kf12_lms), 0.30);
    engine.stopWorkers();
}

TEST(MultiCameraRig, SoftRigPerSensorBARecoversFlexExtrinsicsAndIntrinsics) {
    const PoleRigScene true_sc = makePoleRigScene();

    // Perturb the nominal rig calibration passed to the engine: +0.45 deg yaw & 6 mm shift on
    // sensor 1 plus -1.2% focal and +5 px principal point error on sensor 1.
    MultiCameraRigOptions nom_opts = true_sc.cam.multiCameraRigOptions();
    const Eigen::Matrix3d R_err =
        Eigen::AngleAxisd(0.45 * std::numbers::pi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
    nom_opts.sensors[1].R_sr = R_err * nom_opts.sensors[1].R_sr;
    nom_opts.sensors[1].t_sr += Eigen::Vector3d(0.006, 0.0, 0.0);
    nom_opts.sensors[1].calibration.fx *= 0.988;
    nom_opts.sensors[1].calibration.fy *= 0.988;
    nom_opts.sensors[1].calibration.cx += 5.0;
    const CameraModel nom_cam = CameraModel::fromMultiCameraRig(nom_opts);

    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = true;
    cfg.enable_loop_closure = false;
    cfg.final_global_ba_budget_seconds = 6.0;
    std::stop_source stop;
    SlamEngine engine(nom_cam, cfg, stop.get_token());

    // Build 90 frames where sensor 1 additionally experiences +/-0.40 deg per-frame dynamic yaw flex.
    for (int f = 0; f < 90; ++f) {
        const double t = double(f) / 15.0;
        const SE3 T_gt = poleRigPoseAt(t);
        const uint64_t fid = uint64_t(f + 1);
        const double flex_rad = (0.40 * std::numbers::pi / 180.0) * std::sin(2.4 * t + 0.3);
        const Eigen::Matrix3d R_flex = Eigen::AngleAxisd(flex_rad, Eigen::Vector3d::UnitY()).toRotationMatrix();

        FrameData fd;
        fd.frame_id = fid;
        fd.timestamp = t;
        const unsigned n_cams = nom_cam.sensorCount();
        fd.ensureGridCount(n_cams);
        std::vector<std::array<int32_t, 3>> pt_obs(true_sc.pts.size(), {-1, -1, -1});

        for (size_t i = 0; i < true_sc.pts.size(); ++i) {
            const Eigen::Vector3d p_rig = T_gt * true_sc.pts[i];
            for (unsigned s = 0; s < n_cams; ++s) {
                Eigen::Vector3d p_s = true_sc.cam.R_sr(s) * p_rig + true_sc.cam.t_sr(s);
                if (s == 1)
                    p_s = R_flex * p_s;
                Eigen::Vector2d uv;
                if (!true_sc.cam.projectSensor(s, p_s, uv, true, 12.0))
                    continue;
                const auto b_nom = nom_cam.unprojectSensor(s, uv);
                const auto ray_nom = nom_cam.unprojectRig(s, uv);
                if (!b_nom || !ray_nom)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b_nom;
                obs.rig_origin = nom_cam.sensorOriginInRig(s);
                obs.rig_dir = *ray_nom;
                obs.sigma_px = 1.0f;
                obs.sensor = uint8_t(s);
                const int32_t idx = int32_t(fd.observations.size());
                pt_obs[i][s] = idx;
                fd.observations.push_back(obs);
                fd.descriptors.insert(fd.descriptors.end(), true_sc.descs[i].begin(), true_sc.descs[i].end());
            }
        }
        // Stereo partners ordered by descending baseline (0-2 before 1-2 / 0-1).
        const SE3 id_pose;
        const std::array<std::pair<unsigned, unsigned>, 3> pairs = {{{0, 2}, {1, 2}, {0, 1}}};
        for (size_t i = 0; i < true_sc.pts.size(); ++i) {
            for (const auto& [s1, s2] : pairs) {
                const int32_t i1 = pt_obs[i][s1];
                const int32_t i2 = pt_obs[i][s2];
                if (i1 < 0 || i2 < 0)
                    continue;
                auto& o1 = fd.observations[size_t(i1)];
                auto& o2 = fd.observations[size_t(i2)];
                if (o1.stereo_partner >= 0 || o2.stereo_partner >= 0)
                    continue;
                const auto tri = triangulateRigObservations(
                    id_pose, o1.rig_origin, o1.rig_dir, id_pose, o2.rig_origin, o2.rig_dir);
                if (!tri.valid)
                    continue;
                Eigen::Vector2d uv1, uv2;
                if (nom_cam.projectRig(s1, tri.position, uv1, true) &&
                    nom_cam.projectRig(s2, tri.position, uv2, true) &&
                    (uv1 - o1.pixel).squaredNorm() <= 16.0 && (uv2 - o2.pixel).squaredNorm() <= 16.0) {
                    o1.stereo_partner = i2;
                    o2.stereo_partner = i1;
                }
            }
        }
        fd.landmark_ids.assign(fd.observations.size(), 0);
        for (unsigned s = 0; s < n_cams; ++s)
            fd.grids[s].build(fd.observations, s, nom_cam.width(s), nom_cam.height(s));
        engine.processFrame(fd);
    }

    const BaStats ba = engine.finish();
    EXPECT_TRUE(ba.applied);

    const auto& map = engine.map();
    const auto& final_cam = engine.camera();
    ASSERT_GE(map.keyframe_order.size(), 6u);

    // Every surviving keyframe must carry refined per-sensor poses, and final per-sensor median
    // reprojection error must collapse to sub-pixel accuracy.
    std::vector<double> errs;
    size_t kfs_with_sensor_poses = 0;
    for (const uint32_t kid : map.keyframe_order) {
        const auto kf = map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        if (kf->sensor_poses_cw.size() == 3u)
            ++kfs_with_sensor_poses;
        for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
            const uint32_t lid = kf->landmark_ids[oi];
            if (lid == 0)
                continue;
            const auto lm = map.getLandmark(lid);
            if (!lm || lm->erased)
                continue;
            const auto& obs = kf->observations[oi];
            const SE3 pose_sw = (obs.sensor < kf->sensor_poses_cw.size())
                                    ? kf->sensor_poses_cw[obs.sensor]
                                    : SE3{final_cam.R_sr(obs.sensor) * kf->pose_cw.R,
                                          final_cam.R_sr(obs.sensor) * kf->pose_cw.t + final_cam.t_sr(obs.sensor)};
            Eigen::Vector2d uv;
            if (final_cam.projectSensor(obs.sensor, pose_sw * lm->position, uv, false))
                errs.push_back((uv - obs.pixel).norm());
        }
    }
    EXPECT_EQ(kfs_with_sensor_poses, map.keyframe_order.size());
    ASSERT_GT(errs.size(), 500u);
    std::nth_element(errs.begin(), errs.begin() + errs.size() / 2, errs.end());
    EXPECT_LT(errs[errs.size() / 2], 0.35);

    // Intermediate tracked trajectory records must also receive per-sensor poses.
    size_t non_kf_with_sensors = 0;
    for (const auto& rec : map.trajectory) {
        if (!rec.pruned && rec.sensor_poses_cw.size() == 3u)
            ++non_kf_with_sensors;
    }
    EXPECT_GE(non_kf_with_sensors, 30u);

    engine.stopWorkers();
}

TEST(MultiCameraRig, PoleRigSparseStereoInitIsRescaledBeforeWindowSlides) {
    const PoleRigScene sc = makePoleRigScene();
    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = true;
    cfg.enable_loop_closure = false;
    cfg.final_global_ba_budget_seconds = 0.0;
    std::stop_source stop;
    SlamEngine engine(sc.cam, cfg, stop.get_token());

    std::unordered_map<uint64_t, SE3> gt_by_fid;
    std::unordered_map<uint64_t, std::vector<int>> o2p_by_fid;
    bool confirmed_fallback_init = false;
    for (int f = 0; f < 60; ++f) {
        const double t = double(f) / 15.0;
        const SE3 T_gt = poleRigPoseAt(t);
        const uint64_t fid = uint64_t(f + 1);
        gt_by_fid[fid] = T_gt;
        // Sparse 2% stereo (<30 pairs) for first 0.6s forces fallback 45x init; full stereo afterward triggers early rescale.
        const double keep_frac = (t < 0.6) ? 0.02 : 1.0;
        std::vector<int> o2p;
        FrameData fd = buildPoleRigFrame(sc, fid, t, T_gt, keep_frac, 3000u + uint64_t(f), &o2p);
        o2p_by_fid[fid] = std::move(o2p);
        const auto m = engine.processFrame(fd);
        if (!confirmed_fallback_init && m.inserted_keyframe && engine.map().numKeyframes() == 2) {
            const auto kf2 = engine.map().getKeyframe(2);
            ASSERT_NE(kf2, nullptr);
            const double init_ratio = kf2->pose_cw.center().norm() / std::max(1e-4, T_gt.center().norm());
            EXPECT_GT(init_ratio, 5.0);
            confirmed_fallback_init = true;
        }
    }
    ASSERT_TRUE(confirmed_fallback_init);

    const auto& map = engine.map();
    ASSERT_GE(map.keyframe_order.size(), 6u);
    const auto kf1 = map.getKeyframe(1);
    ASSERT_NE(kf1, nullptr);
    const Eigen::Vector3d c1_est = kf1->pose_cw.center();
    const Eigen::Vector3d c1_gt = gt_by_fid.at(kf1->frame_id).center();

    // Every keyframe including KF2 must be rescaled cleanly to metric scale.
    for (const uint32_t kid : map.keyframe_order) {
        const auto kf = map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        const double gt_dist = (gt_by_fid.at(kf->frame_id).center() - c1_gt).norm();
        if (gt_dist > 0.10) {
            const double est_dist = (kf->pose_cw.center() - c1_est).norm();
            EXPECT_NEAR(est_dist / gt_dist, 1.0, 0.04) << "KF " << kid << " frame " << kf->frame_id;
        }
    }

    size_t lm_total = 0;
    size_t lm_over_25pct = 0;
    for (const auto& [lm_id, lm] : map.landmarks) {
        if (!lm || lm->erased || lm->observations.empty())
            continue;
        const auto [okf_id, oidx] = lm->observations.front();
        const auto okf = map.getKeyframe(okf_id);
        if (!okf || oidx >= o2p_by_fid.at(okf->frame_id).size())
            continue;
        const Eigen::Vector3d& gt_X = sc.pts[size_t(o2p_by_fid.at(okf->frame_id)[oidx])];
        const double rel_err = (lm->position - gt_X).norm() / std::max(0.1, gt_X.norm());
        ++lm_total;
        if (rel_err > 0.25)
            ++lm_over_25pct;
    }
    ASSERT_GT(lm_total, 100u);
    EXPECT_EQ(lm_over_25pct, 0u);
    engine.stopWorkers();
}

class DualFisheyeLegacyGaugeTest : public ::testing::TestWithParam<double> {};

TEST_P(DualFisheyeLegacyGaugeTest, DualFisheyeInitKeepsLegacyGauge) {
    const double baseline = GetParam();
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
    rig_opts.cameras[1].R_sr = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
    rig_opts.cameras[1].t_sr = Eigen::Vector3d(0.0, 0.0, -baseline);
    const CameraModel cam = CameraModel::fromRig(rig_opts);

    // Build 360-degree surrounding scene (at ~1.5-4m for 0.04/0.12m, or 30-60 units for b=1.0),
    // including equatorial rim points seen by both back-to-back lenses.
    const double r_min = (baseline >= 0.5) ? 30.0 : 1.5;
    const double r_max = (baseline >= 0.5) ? 60.0 : 4.0;
    std::mt19937 rng(991100u + uint32_t(baseline * 1000.0));
    std::uniform_real_distribution<double> u_az(0.0, 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> u_el(-0.6, 0.6);
    std::uniform_real_distribution<double> u_r(r_min, r_max);
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(450);
    for (int i = 0; i < 300; ++i) {
        const double az = u_az(rng);
        const double el = u_el(rng);
        const double r = u_r(rng);
        pts.emplace_back(r * std::cos(el) * std::cos(az), r * std::sin(el), r * std::cos(el) * std::sin(az));
    }
    // Add 150 rim-overlap points near z ≈ 0 (angle ~90 deg from both +/-Z lens axes).
    std::uniform_real_distribution<double> u_rim_z(-0.08 * r_min, 0.08 * r_min);
    for (int i = 0; i < 150; ++i) {
        const double ang = u_az(rng);
        const double r = u_r(rng);
        pts.emplace_back(r * std::cos(ang), r * std::sin(ang), u_rim_z(rng));
    }
    const auto descs = makeDistinctDescriptors(pts.size(), 991200u);

    auto make_frame = [&](uint64_t fid, double t, const SE3& T_cw) {
        FrameData fd;
        fd.frame_id = fid;
        fd.timestamp = t;
        fd.ensureGridCount(2);
        std::vector<std::array<int32_t, 2>> pt_obs(pts.size(), {-1, -1});
        for (size_t i = 0; i < pts.size(); ++i) {
            const Eigen::Vector3d p_rig = T_cw * pts[i];
            for (unsigned s = 0; s < 2; ++s) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(s, p_rig, uv, true, 8.0))
                    continue;
                const auto b_sensor = cam.unprojectSensor(s, uv);
                const auto ray = cam.unprojectRig(s, uv);
                if (!b_sensor || !ray)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b_sensor;
                obs.rig_origin = cam.sensorOriginInRig(s);
                obs.rig_dir = *ray;
                obs.sigma_px = 1.0f;
                obs.sensor = uint8_t(s);
                pt_obs[i][s] = int32_t(fd.observations.size());
                fd.observations.push_back(obs);
                fd.descriptors.insert(fd.descriptors.end(), descs[i].begin(), descs[i].end());
            }
        }
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pt_obs[i][0] >= 0 && pt_obs[i][1] >= 0) {
                fd.observations[size_t(pt_obs[i][0])].stereo_partner = pt_obs[i][1];
                fd.observations[size_t(pt_obs[i][1])].stereo_partner = pt_obs[i][0];
            }
        }
        fd.landmark_ids.assign(fd.observations.size(), 0);
        for (unsigned s = 0; s < 2; ++s)
            fd.grids[s].build(fd.observations, s, cam.width(s), cam.height(s));
        return fd;
    };

    Initializer init(cam);
    InitResult res;
    const double step_scale = (baseline >= 0.5) ? 1.5 : 0.12;
    for (int f = 0; f < 15; ++f) {
        const double t = double(f) / 15.0;
        const Eigen::Matrix3d R_cw = Eigen::AngleAxisd(0.04 * t, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d C(step_scale * f, 0.05 * step_scale * std::sin(double(f)), 0.3 * step_scale * f);
        const SE3 T_cw(R_cw, -(R_cw * C));
        res = init.tryInitialize(make_frame(uint64_t(f + 1), t, T_cw));
        if (res.initialized)
            break;
    }
    ASSERT_TRUE(res.initialized);
    EXPECT_FALSE(res.metric_scale);

    std::vector<double> depths;
    depths.reserve(res.points.size());
    for (const auto& pt : res.points)
        depths.push_back(pt.world_pos.norm());
    const size_t mid = size_t(0.5 * double(depths.size() - 1));
    std::nth_element(depths.begin(), depths.begin() + mid, depths.end());
    EXPECT_NEAR(depths[mid], 45.0 * baseline, 45.0 * baseline * 1e-9);

    if (baseline < 0.05) {
        EngineConfig cfg;
        cfg.deterministic_ordered_mapping = true;
        cfg.enable_loop_closure = false;
        cfg.final_global_ba_budget_seconds = 0.0;
        std::stop_source stop;
        SlamEngine engine(cam, cfg, stop.get_token());
        for (int f = 0; f < 20; ++f) {
            const double t = double(f) / 15.0;
            const Eigen::Matrix3d R_cw = Eigen::AngleAxisd(0.04 * t, Eigen::Vector3d::UnitY()).toRotationMatrix();
            const Eigen::Vector3d C(step_scale * f, 0.05 * step_scale * std::sin(double(f)), 0.3 * step_scale * f);
            FrameData fd = make_frame(uint64_t(f + 1), t, SE3(R_cw, -(R_cw * C)));
            engine.processFrame(fd);
        }
        EXPECT_EQ(engine.map().warp_epoch, 0u);
        engine.stopWorkers();
    }
}

INSTANTIATE_TEST_SUITE_P(Baselines, DualFisheyeLegacyGaugeTest, ::testing::Values(0.04, 0.12, 1.0));

TEST(MultiCameraRig, BiasedStereoGuardRejectionRestoresNonMetricFivePointFallback) {
    const PoleRigScene sc = makePoleRigScene();
    // Inject a systematic along-baseline disparity bias (+4 px in v, which is along the vertical Y pole
    // baseline so epipolar error stays < 1 px!) on ref_frame stereo partners ONLY while leaving curr_frame
    // stereo partners exact. The wide-baseline metric stereo path passes RANSAC + PoseOnly at biased scale,
    // then 2-view BA with conflicting ref vs curr stereo edges fails the post-BA scale guard (|st/ba - 1| > 0.03)
    // and MUST cleanly restore the original 5-pt candidate at the 45 * maxPairwiseBaseline fallback gauge.
    Initializer init(sc.cam);
    InitResult res;
    for (int f = 0; f < 15; ++f) {
        const double t = double(f) / 15.0;
        const SE3 T_gt = poleRigPoseAt(t);
        FrameData fd = buildPoleRigFrame(sc, uint64_t(f + 1), t, T_gt, 1.0, 7700u + uint64_t(f));
        if (f == 0) {
            for (auto& o : fd.observations) {
                if (o.sensor > 0 && o.stereo_partner >= 0) {
                    o.pixel.y() += 4.0;
                    if (const auto b_sensor = sc.cam.unprojectSensor(o.sensor, o.pixel)) {
                        if (const auto ray = sc.cam.unprojectRig(o.sensor, o.pixel)) {
                            o.bearing_sensor = *b_sensor;
                            o.rig_dir = *ray;
                        }
                    }
                }
            }
            for (unsigned s = 0; s < sc.cam.sensorCount(); ++s)
                fd.grids[s].build(fd.observations, s, sc.cam.width(s), sc.cam.height(s));
        }
        res = init.tryInitialize(fd);
        if (res.initialized)
            break;
    }
    ASSERT_TRUE(res.initialized);
    ASSERT_FALSE(res.metric_scale);
    EXPECT_TRUE(res.curr_pose_cw.R.allFinite());
    EXPECT_TRUE(res.curr_pose_cw.t.allFinite());
    EXPECT_GE(res.points.size(), 45u);

    std::vector<double> depths;
    depths.reserve(res.points.size());
    for (const auto& pt : res.points)
        depths.push_back(pt.world_pos.norm());
    const size_t mid = size_t(0.5 * double(depths.size() - 1));
    std::nth_element(depths.begin(), depths.begin() + mid, depths.end());
    const double expected = 45.0 * sc.cam.maxPairwiseBaseline();
    EXPECT_NEAR(depths[mid], expected, expected * 1e-6);
}

TEST(SlamTrajectoryEpoch, CommitAfterWarpKeepsIntervalConsistent) {
    SlamMap map;
    auto kf1 = std::make_shared<Keyframe>();
    kf1->frame_id = 1;
    kf1->timestamp = 0.0;
    kf1->pose_cw = SE3{};
    auto a = map.addKeyframe(kf1);

    const SE3 T_mid_onl(expSO3(Eigen::Vector3d(0.01, 0.04, -0.02)), Eigen::Vector3d(-0.4, 0.05, -0.1));
    const SE3 T_b_onl(expSO3(Eigen::Vector3d(0.02, 0.08, -0.04)), Eigen::Vector3d(-0.9, 0.10, -0.2));

    map.recordTrackedPose(1, 0.0, a->id, a->pose_cw, true);
    map.recordTrackedPose(2, 0.1, a->id, T_mid_onl, false);

    // Apply a global similarity warp W (scale + rotation + translation) AFTER frame 2 was recorded
    // and BEFORE KF 2 (frame 3) arrives!
    const double s = 1.65;
    const Eigen::Matrix3d Rw = expSO3(Eigen::Vector3d(0.08, -0.12, 0.05));
    const Eigen::Vector3d tw(1.2, -0.7, 0.4);
    auto warp_pose = [&](const SE3& T) -> SE3 {
        const Eigen::Matrix3d R_new = T.R * Rw.transpose();
        const Eigen::Vector3d c_new = s * (Rw * T.center()) + tw;
        return SE3(R_new, -(R_new * c_new));
    };

    a->pose_cw = warp_pose(a->pose_cw);
    for (auto& rec : map.trajectory)
        rec.rel_pose_from_ref.t *= s;
    map.advanceWarpEpoch();

    // Frame 3 arrives as KF 2 in the POST-warp coordinate frame!
    const SE3 T_b_post = warp_pose(T_b_onl);
    auto kf2 = std::make_shared<Keyframe>();
    kf2->frame_id = 3;
    kf2->timestamp = 0.2;
    kf2->pose_cw = T_b_post;
    kf2->spanning_parent = a->id;
    auto b = map.addKeyframe(kf2);
    map.recordTrackedPose(3, 0.2, b->id, b->pose_cw, false);

    // Frame 4 arrives between KF 2 and KF 3 in the post-warp frame.
    const SE3 T_mid_expected = warp_pose(T_mid_onl);
    const auto resolved = map.resolveTrajectoryPoses();
    ASSERT_EQ(resolved.size(), 3u);
    EXPECT_LT(logSE3(resolved[1] * T_mid_expected.inverse()).norm(), 1e-9);
    EXPECT_LT(logSE3(resolved[2] * T_b_post.inverse()).norm(), 1e-9);
}

TEST(SlamTrajectoryEpoch, EraseKeyframeKeepsCachedPoseAndInvalidateMarksPruned) {
    SlamMap map;
    auto make_kf = [&](uint64_t fid, double t, const SE3& pose, uint32_t parent) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = fid;
        kf->timestamp = t;
        kf->pose_cw = pose;
        kf->spanning_parent = parent;
        auto added = map.addKeyframe(kf);
        if (parent != 0) {
            if (auto pkf = map.getKeyframe(parent))
                pkf->spanning_children.insert(added->id);
        }
        map.recordTrackedPose(fid, t, added->id, added->pose_cw, fid == 1);
        return added;
    };

    auto k1 = make_kf(1, 0.0, SE3{}, 0);
    auto k2 = make_kf(2, 0.1, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-1.0, 0.0, 0.0)), k1->id);
    auto k3 = make_kf(3, 0.2, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-2.0, 0.0, 0.0)), k2->id);
    const SE3 T_nonkf_onl(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-2.4, 0.1, 0.0));
    map.recordTrackedPose(4, 0.25, k3->id, T_nonkf_onl, false);
    auto k4 = make_kf(5, 0.3, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-3.0, 0.0, 0.0)), k3->id);

    // Move k3 as if Global BA shifted it, then erase k3 normally (culling).
    k3->pose_cw.t += Eigen::Vector3d(0.0, 0.5, 0.0);
    const SE3 before_resolve = map.resolvePose(map.trajectory[3]);
    const SE3 before_cached = map.trajectory[3].cached_pose_cw;

    map.eraseKeyframe(k3->id, /*invalidate_trajectory=*/false);
    EXPECT_FALSE(map.trajectory[2].pruned);
    EXPECT_LT(logSE3(map.trajectory[3].cached_pose_cw * before_cached.inverse()).norm(), 1e-12);
    EXPECT_LT(logSE3(map.resolvePose(map.trajectory[3]) * before_resolve.inverse()).norm(), 1e-12);

    // Now prune k4 with invalidate_trajectory=true -> k4's own trajectory record is marked pruned.
    map.eraseKeyframe(k4->id, /*invalidate_trajectory=*/true);
    EXPECT_TRUE(map.trajectory[4].pruned);
}

TEST(SlamTrajectoryRefine, RecoversPoseAfterFocalChangeFollowsReplacementsRejectsOutliersAndFallsBack) {
    // True camera has f = 1608; online tracking used wrong f = 1123 causing a 5 deg + translation error.
    Calibration cal_true;
    cal_true.model = Calibration::Model::Pinhole;
    cal_true.width = 1280;
    cal_true.height = 720;
    cal_true.fx = 1608.0;
    cal_true.fy = 1608.0;
    cal_true.cx = 640.0;
    cal_true.cy = 360.0;
    const CameraModel cam = CameraModel::fromMono(cal_true);

    SlamMap map;
    auto kf1 = std::make_shared<Keyframe>();
    kf1->frame_id = 1;
    kf1->timestamp = 0.0;
    kf1->pose_cw = SE3{};
    auto k1 = map.addKeyframe(kf1);
    map.recordTrackedPose(1, 0.0, k1->id, k1->pose_cw, true);

    const SE3 T_mid_gt(expSO3(Eigen::Vector3d(0.02, 0.06, -0.01)), Eigen::Vector3d(-0.45, 0.04, -0.10));
    const SE3 T_k2_gt(expSO3(Eigen::Vector3d(0.04, 0.12, -0.02)), Eigen::Vector3d(-0.90, 0.08, -0.20));

    // Create 80 3D landmarks visible from T_mid_gt, plus a replacement chain A -> B -> C.
    std::mt19937 rng(20261214);
    std::uniform_real_distribution<double> ux(-2.2, 2.2);
    std::uniform_real_distribution<double> uy(-1.2, 1.2);
    std::uniform_real_distribution<double> uz(4.0, 9.0);
    std::vector<uint32_t> lm_ids;
    std::vector<TrackedPoseAnchor> clean_anchors;
    for (int i = 0; i < 80; ++i) {
        const Eigen::Vector3d X(ux(rng), uy(rng), uz(rng));
        Eigen::Vector2d uv;
        if (!cam.projectRig(0, T_mid_gt * X, uv, true, 16.0))
            continue;
        auto lm = map.createLandmark(X, k1->id, {0.5f, 0.5f, 0.5f});
        lm_ids.push_back(lm->id);
        clean_anchors.push_back({lm->id, float(uv.x()), float(uv.y()), 1.0f, 0});
    }
    ASSERT_GE(clean_anchors.size(), 50u);

    // Build a 2-hop replacement chain on the first 10 anchors: fake_a -> fake_b -> real_c.
    std::vector<TrackedPoseAnchor> chain_anchors = clean_anchors;
    for (size_t i = 0; i < 10; ++i) {
        const uint32_t real_id = chain_anchors[i].lm_id;
        const uint32_t hop1 = 900000u + uint32_t(i);
        const uint32_t hop2 = 910000u + uint32_t(i);
        map.landmark_replacements[hop1] = hop2;
        map.landmark_replacements[hop2] = real_id;
        chain_anchors[i].lm_id = hop1;
    }

    // Corrupt 20% of anchors by 80 px for outlier-rejection test.
    std::vector<TrackedPoseAnchor> outlier_anchors = clean_anchors;
    for (size_t i = 0; i < outlier_anchors.size(); i += 5) {
        outlier_anchors[i].u += 80.0f;
        outlier_anchors[i].v -= 80.0f;
    }

    // Build an erased-anchor record (95% erased -> must fall back to smoothed pose).
    std::vector<TrackedPoseAnchor> erased_anchors = clean_anchors;
    for (size_t i = 2; i < erased_anchors.size(); ++i)
        erased_anchors[i].lm_id = 888888u + uint32_t(i); // nonexistent / erased

    // Perturb online pose by 5 deg rotation + 0.15 m translation (simulating f=1123 -> 1608 mismatch).
    const SE3 T_pert = SE3(expSO3(Eigen::Vector3d(0.04, -0.07, 0.03)), Eigen::Vector3d(0.12, -0.08, 0.05)) * T_mid_gt;
    map.recordTrackedPose(2, 0.05, k1->id, T_pert, false, 0, 0, nullptr, chain_anchors);
    map.recordTrackedPose(3, 0.10, k1->id, T_pert, false, 0, 0, nullptr, outlier_anchors);
    map.recordTrackedPose(4, 0.15, k1->id, T_pert, false, 0, 0, nullptr, erased_anchors);

    auto kf2 = std::make_shared<Keyframe>();
    kf2->frame_id = 5;
    kf2->timestamp = 0.20;
    kf2->pose_cw = T_k2_gt;
    kf2->spanning_parent = k1->id;
    auto k2 = map.addKeyframe(kf2);
    map.recordTrackedPose(5, 0.20, k2->id, k2->pose_cw, false);

    const auto smoothed_before = map.resolveTrajectoryPoses();
    const auto stats = map.refineTrajectoryAgainstMap(cam);
    EXPECT_EQ(stats.total_non_kf, 3u);
    EXPECT_EQ(stats.refined, 2u);
    EXPECT_EQ(stats.fallback, 1u);

    const auto after = map.resolveTrajectoryPoses();
    ASSERT_EQ(after.size(), 5u);

    // Record 1 (chain_anchors): exact recovery < 1e-5 rad (float32 u,v quantization).
    EXPECT_LT(logSO3(after[1].R * T_mid_gt.R.transpose()).norm(), 1e-4);
    EXPECT_LT((after[1].center() - T_mid_gt.center()).norm(), 1e-3);

    // Record 2 (20% 80-px outliers): still cleanly recovered!
    EXPECT_LT(logSO3(after[2].R * T_mid_gt.R.transpose()).norm(), 1e-4);
    EXPECT_LT((after[2].center() - T_mid_gt.center()).norm(), 1e-3);

    // Record 3 (95% erased): stayed exactly at smoothed_before!
    EXPECT_LT(logSE3(after[3] * smoothed_before[3].inverse()).norm(), 1e-12);

    // All resolvers (resolvePose vs resolveTrajectoryPoses) agree within 1e-12 for EVERY record!
    for (size_t i = 0; i < map.trajectory.size(); ++i) {
        EXPECT_LT(logSE3(map.resolvePose(map.trajectory[i]) * after[i].inverse()).norm(), 1e-12)
            << "Resolver drift at trajectory index " << i;
    }
}

TEST(NativeSlamEngine, ResolveTrajectoryPosesFromMatchesFullResolution) {
    SlamMap map;
    auto make_kf = [&](uint32_t frame_id, double ts, const SE3& online_pose, const SE3& opt_pose) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = frame_id;
        kf->timestamp = ts;
        kf->pose_cw = online_pose;
        auto added = map.addKeyframe(kf);
        map.recordTrackedPose(frame_id, ts, added->id, online_pose, false);
        added->pose_cw = opt_pose;
        return added;
    };

    const SE3 T0{};
    const SE3 T0_opt(expSO3(Eigen::Vector3d(0.01, -0.02, 0.01)), Eigen::Vector3d(0.05, -0.03, 0.02));
    auto k0 = make_kf(0, 0.0, T0, T0_opt);
    // Mid-interval non-KF frames between k0 and k1
    map.recordTrackedPose(1, 0.1, k0->id, SE3(expSO3(Eigen::Vector3d(0.0, 0.01, 0.0)), Eigen::Vector3d(0.2, 0.0, 0.0)), false);
    map.recordTrackedPose(2, 0.2, k0->id, SE3(expSO3(Eigen::Vector3d(0.0, 0.02, 0.0)), Eigen::Vector3d(0.4, 0.0, 0.0)), false);

    // An erased keyframe in the middle of the interval
    auto k_erased = make_kf(3, 0.3, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.6, 0.0, 0.0)),
                            SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.6, 0.0, 0.0)));
    k_erased->erased = true;
    map.recordTrackedPose(4, 0.4, k0->id, SE3(expSO3(Eigen::Vector3d(0.0, 0.04, 0.0)), Eigen::Vector3d(0.8, 0.0, 0.0)), false);

    const SE3 T1(expSO3(Eigen::Vector3d(0.0, 0.05, 0.0)), Eigen::Vector3d(1.0, 0.0, 0.0));
    const SE3 T1_opt(expSO3(Eigen::Vector3d(0.02, 0.04, -0.01)), Eigen::Vector3d(1.15, 0.08, -0.04));
    auto k1 = make_kf(5, 0.5, T1, T1_opt);

    // Segment break followed by another interval and trailing non-KF frame
    map.recordTrackedPose(6, 0.6, k1->id, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(1.3, 0.1, 0.0)), true);
    const SE3 T2(Eigen::Matrix3d::Identity(), Eigen::Vector3d(1.6, 0.2, 0.0));
    const SE3 T2_opt(expSO3(Eigen::Vector3d(-0.01, 0.02, 0.01)), Eigen::Vector3d(1.75, 0.25, 0.05));
    auto k2 = make_kf(7, 0.7, T2, T2_opt);
    map.recordTrackedPose(8, 0.8, k2->id, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(1.9, 0.3, 0.0)), false);

    const auto full = map.resolveTrajectoryPoses();
    ASSERT_EQ(full.size(), map.trajectory.size());
    for (size_t start = 0; start < map.trajectory.size(); ++start) {
        size_t base = 9999;
        const auto partial = map.resolveTrajectoryPosesFrom(start, base);
        ASSERT_LE(base, start);
        ASSERT_EQ(partial.size(), map.trajectory.size() - base);
        for (size_t i = start; i < map.trajectory.size(); ++i) {
            EXPECT_LT(logSE3(partial[i - base] * full[i].inverse()).norm(), 1e-12)
                << "Mismatch at start=" << start << " idx=" << i << " base=" << base;
        }
    }
    size_t oob_base = 0;
    EXPECT_TRUE(map.resolveTrajectoryPosesFrom(map.trajectory.size(), oob_base).empty());
    EXPECT_EQ(oob_base, map.trajectory.size());
    EXPECT_TRUE(map.resolveTrajectoryPosesFrom(map.trajectory.size() + 5, oob_base).empty());
    EXPECT_EQ(oob_base, map.trajectory.size());
}

TEST(NativeSlamEngine, MetricMapLoopClosesNarrowConeWithSE3) {
    const Calibration cal = makePinhole(1280, 720, 900.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    // Candidate KF B at origin; Current KF A offset 0.20 m + mild rotation.
    const SE3 T_b_gt{};
    const SE3 T_a_gt(expSO3(Eigen::Vector3d(0.01, -0.02, 0.005)), Eigen::Vector3d(-0.20, 0.04, -0.05));
    // Rigid drift accumulated in KF A's local submap (s = 1.0, pure SE(3) drift).
    const SE3 T_drift(expSO3(Eigen::Vector3d(0.02, -0.04, 0.015)), Eigen::Vector3d(0.32, -0.07, 0.14));
    const SE3 T_a_est = T_a_gt * T_drift.inverse();
    const Sim3 S_gt_a_from_b(1.0,
                             (T_a_gt * T_b_gt.inverse()).R,
                             (T_a_gt * T_b_gt.inverse()).t);

    std::mt19937 rng(44001);
    std::uniform_real_distribution<double> u_ang(-0.125, 0.125); // ~14.3 deg full cone
    std::uniform_real_distribution<double> u_z(6.0, 14.0);
    std::normal_distribution<double> px_noise(0.0, 0.5);
    std::normal_distribution<double> d_noise(0.0, 0.02);

    std::vector<Sim3Observation> narrow_obs;
    narrow_obs.reserve(60);
    for (int i = 0; i < 60; ++i) {
        const double z = u_z(rng);
        const Eigen::Vector3d X_b(u_ang(rng) * z, u_ang(rng) * z, z);
        const Eigen::Vector3d X_a = T_drift * X_b; // same scene point expressed in A's drifted world frame
        Eigen::Vector2d uv_a, uv_b;
        if (!cam.projectRig(0, T_a_gt * X_b, uv_a, true) ||
            !cam.projectRig(0, T_b_gt * X_b, uv_b, true))
            continue;
        uv_a += Eigen::Vector2d(px_noise(rng), px_noise(rng));
        uv_b += Eigen::Vector2d(px_noise(rng), px_noise(rng));
        // Slight depth noise on triangulated points along viewing rays.
        const Eigen::Vector3d p_a_noisy = X_a * (1.0 + d_noise(rng));
        const Eigen::Vector3d p_b_noisy = X_b * (1.0 + d_noise(rng));
        narrow_obs.push_back({p_a_noisy, p_b_noisy, uv_a, uv_b, 0u, 0u});
    }
    ASSERT_GE(narrow_obs.size(), 50u);

    auto ransac = solveSim3Ransac(cam, T_a_est, T_b_gt, narrow_obs, /*fix_scale=*/true, 4.5, 600, 0x4C4F4F50ULL);
    ASSERT_TRUE(ransac.success);
    ASSERT_GE(ransac.inlier_count, 40u);
    Sim3 S_se3 = ransac.S_a_from_b;
    S_se3.s = 1.0;
    const size_t opt_inl =
        optimizeSim3Bidirectional(cam, T_a_est, T_b_gt, S_se3, narrow_obs, ransac.inliers, /*fix_scale=*/true, 3.5, 15);
    EXPECT_GE(opt_inl, 45u);
    EXPECT_DOUBLE_EQ(S_se3.s, 1.0);
    const double rot_err_deg =
        Eigen::AngleAxisd(S_se3.R * S_gt_a_from_b.R.transpose()).angle() * (180.0 / std::numbers::pi);
    const double trans_err_m = (S_se3.t - S_gt_a_from_b.t).norm();
    EXPECT_LT(rot_err_deg, 1.0);
    EXPECT_LT(trans_err_m, 0.08);

    // Control: wide-cone scene with genuine scale drift s_gt = 0.85 recovers free scale cleanly.
    const double s_gt = 0.85;
    std::uniform_real_distribution<double> u_wide(-0.55, 0.55);
    std::uniform_real_distribution<double> u_zw(3.5, 10.0);
    std::vector<Sim3Observation> wide_obs;
    wide_obs.reserve(70);
    for (int i = 0; i < 70; ++i) {
        const double z = u_zw(rng);
        const Eigen::Vector3d X_b(u_wide(rng) * z, u_wide(rng) * z, z);
        // Scale world coordinates in A by s_gt (so S_a_from_b has s = s_gt).
        const Eigen::Vector3d X_a = s_gt * X_b;
        const SE3 T_a_scaled(T_a_gt.R, s_gt * T_a_gt.t);
        Eigen::Vector2d uv_a, uv_b;
        if (!cam.projectRig(0, T_a_scaled * X_a, uv_a, true) ||
            !cam.projectRig(0, T_b_gt * X_b, uv_b, true))
            continue;
        uv_a += Eigen::Vector2d(px_noise(rng), px_noise(rng));
        uv_b += Eigen::Vector2d(px_noise(rng), px_noise(rng));
        wide_obs.push_back({X_a, X_b, uv_a, uv_b, 0u, 0u});
    }
    ASSERT_GE(wide_obs.size(), 50u);
    const SE3 T_a_scaled(T_a_gt.R, s_gt * T_a_gt.t);
    auto sim_ransac = solveSim3Ransac(cam, T_a_scaled, T_b_gt, wide_obs, /*fix_scale=*/false, 4.5, 600, 0x53494D33ULL);
    ASSERT_TRUE(sim_ransac.success);
    Sim3 S_sim = sim_ransac.S_a_from_b;
    const size_t sim_inl =
        optimizeSim3Bidirectional(cam, T_a_scaled, T_b_gt, S_sim, wide_obs, sim_ransac.inliers, /*fix_scale=*/false, 3.5, 15);
    EXPECT_GE(sim_inl, 45u);
    EXPECT_NEAR(S_sim.s, s_gt, 0.02);
}

TEST(SubmapMerge, MergedSnapshotPopulatesHeterogeneousTrajectoryIntrinsicsSkipsPrunedAndComputesRmse) {
    Calibration cal0 = makePinhole(1280, 720, 820.0);
    Calibration cal1 = makePinhole(1920, 1080, 1450.0);
    cal1.model = Calibration::Model::RadialTangential;
    cal1.k = {-0.04, 0.01, -0.002, 0.0};
    cal1.p1 = 0.0005;
    cal1.p2 = -0.0003;

    CameraModel merged_cam = CameraModel::fromMono(cal0);
    const uint8_t cam1_idx = merged_cam.addMonoCalibration(cal1);
    ASSERT_EQ(cam1_idx, 1u);

    ParallelSubmapResult res;
    res.merged_map = std::make_unique<SlamMap>();
    res.merged_camera = merged_cam;
    res.total_frames_processed = 4;

    auto& map = *res.merged_map;
    auto kf1 = std::make_shared<Keyframe>();
    kf1->frame_id = 1;
    kf1->clip_id = 0;
    kf1->mono_camera_index = 0;
    kf1->timestamp = 0.0;
    kf1->pose_cw = SE3{};
    const Eigen::Vector3d X_pt(0.4, -0.2, 5.0);
    Eigen::Vector2d uv1;
    ASSERT_TRUE(merged_cam.projectRig(0, X_pt, uv1, true));
    Observation o1;
    o1.pixel = uv1 + Eigen::Vector2d(0.6, 0.0); // 0.6 px residual
    o1.sensor = 0;
    kf1->observations.push_back(o1);
    kf1->landmark_ids.push_back(0);
    auto k1 = map.addKeyframe(kf1);

    auto kf2 = std::make_shared<Keyframe>();
    kf2->frame_id = 2;
    kf2->clip_id = 1;
    kf2->mono_camera_index = cam1_idx;
    kf2->timestamp = 1.0;
    kf2->pose_cw = SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.5, 0.0, 0.0));
    Eigen::Vector2d uv2;
    ASSERT_TRUE(merged_cam.projectRig(cam1_idx, kf2->pose_cw * X_pt, uv2, true));
    Observation o2;
    o2.pixel = uv2 + Eigen::Vector2d(0.0, 0.8); // 0.8 px residual
    o2.sensor = 0;
    kf2->observations.push_back(o2);
    kf2->landmark_ids.push_back(0);
    auto k2 = map.addKeyframe(kf2);

    auto lm = map.createLandmark(X_pt, k1->id, {0.5f, 0.5f, 0.5f});
    map.addObservation(k1->id, 0, lm->id);
    map.addObservation(k2->id, 0, lm->id);

    map.recordTrackedPose(1, 0.0, k1->id, k1->pose_cw, true, 0, 0);
    map.recordTrackedPose(2, 1.0, k2->id, k2->pose_cw, true, 1, cam1_idx);
    map.recordTrackedPose(3, 1.1, k2->id,
                          SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.6, 0.0, 0.0)),
                          false, 1, cam1_idx);
    map.recordTrackedPose(4, 1.2, k2->id,
                          SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.7, 0.0, 0.0)),
                          false, 1, cam1_idx);
    map.trajectory.back().pruned = true;

    Snapshot snap;
    populateSnapshotFromMergedMap(res, snap);

    // Pruned record #4 must be omitted; 3 trajectory poses remain.
    ASSERT_EQ(snap.trajectory.size(), 3u);
    // Trajectory record for clip 1 non-KF must carry camera 1's FULL_OPENCV intrinsics (preserving k3).
    EXPECT_DOUBLE_EQ(snap.trajectory[2].fx, 1450.0);
    EXPECT_EQ(snap.trajectory[2].colmap_model_id, 6);
    ASSERT_EQ(snap.trajectory[2].colmap_params.size(), 12u);
    EXPECT_DOUBLE_EQ(snap.trajectory[2].colmap_params[8], -0.002);
    EXPECT_DOUBLE_EQ(snap.trajectory[2].colmap_params[9], 0.0);
    // Post-merge median reprojection RMSE must be populated (> 0.5 px, <= 0.85 px).
    EXPECT_GE(snap.rmse, 0.55);
    EXPECT_LE(snap.rmse, 0.85);
    EXPECT_DOUBLE_EQ(snap.reprojection_median_px, snap.rmse);
    EXPECT_DOUBLE_EQ(snap.image_rmse, snap.rmse);

    // Empty-landmark merged map must reset stale snapshot RMSE instead of keeping old values.
    ParallelSubmapResult empty_res;
    empty_res.merged_map = std::make_unique<SlamMap>();
    empty_res.merged_camera = merged_cam;
    populateSnapshotFromMergedMap(empty_res, snap);
    EXPECT_DOUBLE_EQ(snap.rmse, 0.0);
    EXPECT_DOUBLE_EQ(snap.reprojection_median_px, 0.0);
    EXPECT_DOUBLE_EQ(snap.image_rmse, 0.0);
}

TEST(SlamTrajectoryEpoch, DetachedOrphanNonFiniteEpochAndMultiClipEraseIsolation) {
    SlamMap map;
    auto make_kf = [&](uint64_t fid, uint32_t clip_id, double t, const SE3& pose, uint32_t parent) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = fid;
        kf->clip_id = clip_id;
        kf->timestamp = t;
        kf->pose_cw = pose;
        kf->spanning_parent = parent;
        auto added = map.addKeyframe(kf);
        if (parent != 0) {
            if (auto pkf = map.getKeyframe(parent))
                pkf->spanning_children.insert(added->id);
        }
        map.recordTrackedPose(fid, t, added->id, added->pose_cw, fid == 1 && clip_id == 0, clip_id);
        return added;
    };

    auto k1 = make_kf(1, 0, 0.0, SE3{}, 0);
    auto k2 = make_kf(2, 0, 0.1, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-1.0, 0.0, 0.0)), k1->id);
    // Isolated KF k3 (no spanning parent / no covisibles) with a child non-KF record plus a cross-clip same-frame_id record.
    auto k3 = make_kf(10, 0, 0.2, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-2.0, 0.0, 0.0)), 0);
    const SE3 T_mid_onl(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-2.5, 0.0, 0.0));
    map.recordTrackedPose(11, 0.25, k3->id, T_mid_onl, false, 0);
    // Cross-clip record sharing frame_id=10 with k3, referencing k3->id.
    const SE3 T_cross_clip(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-2.6, 0.1, 0.0));
    map.recordTrackedPose(10, 0.26, k3->id, T_cross_clip, false, 1);
    auto k4 = make_kf(12, 0, 0.3, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-3.0, 0.0, 0.0)), k2->id);

    // Simulate Global BA shifting k3 and k4 by +1.0 m in Y (online cached_pose_cw stays at Y=0).
    k3->pose_cw.t += Eigen::Vector3d(0.0, -1.0, 0.0); // center moves +1.0 in Y
    k4->pose_cw.t += Eigen::Vector3d(0.0, -1.0, 0.0);

    // Erase k3 with invalidate_trajectory=true:
    //  1) k3's own record (clip 0, frame 10) must be marked pruned.
    //  2) Cross-clip record (clip 1, frame 10) must NOT be pruned.
    //  3) Orphan record (clip 0, frame 11) must be tagged detached (UINT64_MAX) so resolveTrajectoryPoses
    //     does NOT double-apply the +1.0 m Y BA shift on top of its already post-BA cached_pose_cw!
    map.eraseKeyframe(k3->id, /*invalidate_trajectory=*/true);
    EXPECT_TRUE(map.trajectory[2].pruned);
    EXPECT_FALSE(map.trajectory[3].pruned);
    EXPECT_FALSE(map.trajectory[4].pruned);
    EXPECT_EQ(map.trajectory[3].ref_kf_id, 0u);
    EXPECT_EQ(map.trajectory[3].pose_epoch, std::numeric_limits<uint64_t>::max());

    const auto resolved = map.resolveTrajectoryPoses();
    ASSERT_EQ(resolved.size(), map.trajectory.size());
    // Frame 11 (index 3) center must be at Y = +1.0 m (single BA shift), NOT +2.0 m (double shift)!
    EXPECT_NEAR(resolved[3].center().y(), 1.0, 1e-9);

    // Add a non-finite trajectory record and verify advanceWarpEpoch() does NOT stamp it with next_epoch.
    SE3 bad_pose;
    bad_pose.t = Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0);
    map.recordTrackedPose(99, 0.9, 0, bad_pose, false, 0);
    const uint64_t old_epoch = map.trajectory.back().pose_epoch;
    map.advanceWarpEpoch();
    EXPECT_EQ(map.trajectory[3].pose_epoch, map.warp_epoch);
    EXPECT_EQ(map.trajectory.back().pose_epoch, old_epoch);
    EXPECT_NE(map.trajectory.back().pose_epoch, map.warp_epoch);
}

TEST(SubmapMerge, AutoPinholeUnificationMergesDriftedClipsAndPreservesHeterogeneousCameras) {
    const Calibration true_cal = makePinhole(1280, 720, 820.0);
    const CameraModel true_cam = CameraModel::fromMono(true_cal);

    std::mt19937_64 rng(20261214);
    std::uniform_real_distribution<double> ux(-3.0, 5.0);
    std::uniform_real_distribution<double> uy(-1.8, 1.8);
    std::uniform_real_distribution<double> uz(4.5, 9.0);
    std::vector<Eigen::Vector3d> true_pts;
    true_pts.reserve(120);
    for (size_t i = 0; i < 120; ++i)
        true_pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs = makeDistinctDescriptors(true_pts.size(), 112233);

    std::vector<SE3> all_poses;
    for (int k = 0; k < 10; ++k) {
        const double x = double(k) * 0.42;
        const double yaw = -0.06 * double(k - 4);
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d center(x, 0.12 * std::sin(double(k)), 0.08 * std::cos(double(k)));
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        all_poses.push_back(SE3{R_cw, -(R_cw * center)});
    }
    const std::vector<SE3> poses_a(all_poses.begin(), all_poses.begin() + 6);
    const std::vector<SE3> poses_b(all_poses.begin() + 4, all_poses.end());

    auto make_auto_cal = [](double f) {
        Calibration c = makePinhole(1280, 720, f);
        c.source = "Automatic pinhole (approx 60 deg HFOV)";
        return c;
    };

    // Case 1: Three clips from the same auto-pinhole camera with asymmetric focal drift
    // (805, 845, 850 against 820 px truth) must unify into one camera starting at median-fx
    // (845 px, +25 px off truth) and jointly refine focal strictly back toward 820 px.
    {
        const std::vector<SE3> poses_c(all_poses.begin() + 2, all_poses.begin() + 8);
        std::vector<TrackedSubmap> submaps;
        submaps.push_back(buildSyntheticSubmap(0, true_cam, poses_a, true_pts, descs, Sim3{}, 0.1, 1001));
        submaps.push_back(buildSyntheticSubmap(1, true_cam, poses_b, true_pts, descs, Sim3{}, 0.1, 1002));
        submaps.push_back(buildSyntheticSubmap(2, true_cam, poses_c, true_pts, descs, Sim3{}, 0.1, 1003));
        submaps[0].camera = CameraModel::fromMono(make_auto_cal(805.0));
        submaps[1].camera = CameraModel::fromMono(make_auto_cal(845.0));
        submaps[2].camera = CameraModel::fromMono(make_auto_cal(850.0));

        SlamMap merged_map;
        CameraModel merged_cam = submaps[0].camera;
        SubmapMergeOptions mopts;
        mopts.fix_scale = false;
        mopts.min_inliers = 12;
        mopts.run_global_ba = true;
        mopts.global_ba_budget_seconds = 15.0;

        const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
        EXPECT_EQ(report.submaps_merged, 3u);
        EXPECT_TRUE(report.ba_applied);
        EXPECT_EQ(merged_cam.monoCameraCount(), 1u);
        // Unification starts from the median-fx member (845 px, +25 px off truth); BA must pull
        // focal strictly back toward 820 px.
        EXPECT_NEAR(merged_cam.monoCalibration(0).fx, 820.0, 10.0);
        for (const uint32_t kid : merged_map.keyframe_order) {
            const auto kf = merged_map.getKeyframe(kid);
            ASSERT_NE(kf, nullptr);
            EXPECT_EQ(kf->mono_camera_index, 0u);
        }
        for (const auto& rec : merged_map.trajectory) {
            EXPECT_EQ(rec.mono_camera_index, 0u);
        }
    }

    // Case 2: Mixed capture (2 drifted auto-pinhole clips + 1 calibrated fisheye clip) must unify
    // the compatible auto-pinhole cluster onto one camera and refine its focal length in Global BA,
    // while keeping the calibrated fisheye camera separate and bit-exact.
    {
        Calibration fish_cal = makePinhole(1280, 720, 520.0);
        fish_cal.model = Calibration::Model::Fisheye;
        fish_cal.k = {-0.04, 0.01, 0.0, 0.0};
        fish_cal.source = "Preset fisheye";
        const CameraModel fish_cam = CameraModel::fromMono(fish_cal);

        std::vector<TrackedSubmap> submaps;
        submaps.push_back(buildSyntheticSubmap(0, true_cam, poses_a, true_pts, descs, Sim3{}, 0.1, 2001));
        submaps.push_back(buildSyntheticSubmap(1, true_cam, poses_b, true_pts, descs, Sim3{}, 0.1, 2002));
        submaps.push_back(buildSyntheticSubmap(2, fish_cam, poses_b, true_pts, descs, Sim3{}, 0.1, 2003));
        submaps[0].camera = CameraModel::fromMono(make_auto_cal(800.0));
        submaps[1].camera = CameraModel::fromMono(make_auto_cal(840.0));

        SlamMap merged_map;
        CameraModel merged_cam = submaps[0].camera;
        SubmapMergeOptions mopts;
        mopts.fix_scale = true;
        mopts.min_inliers = 12;
        mopts.run_global_ba = true;
        mopts.global_ba_budget_seconds = 10.0;

        const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
        EXPECT_EQ(report.submaps_merged, 3u);
        ASSERT_EQ(merged_cam.monoCameraCount(), 2u);
        EXPECT_FALSE(merged_cam.isFisheye(0));
        EXPECT_TRUE(merged_cam.isFisheye(1));
        EXPECT_NEAR(merged_cam.monoCalibration(0).fx, 820.0, 10.0);
        EXPECT_DOUBLE_EQ(merged_cam.monoCalibration(1).fx, fish_cal.fx);
        EXPECT_DOUBLE_EQ(merged_cam.monoCalibration(1).k[0], fish_cal.k[0]);
        size_t fisheye_kfs = 0;
        for (const uint32_t kid : merged_map.keyframe_order) {
            const auto kf = merged_map.getKeyframe(kid);
            ASSERT_NE(kf, nullptr);
            for (const auto& obs : kf->observations)
                EXPECT_EQ(obs.sensor, unsigned(kf->mono_camera_index));
            if (kf->clip_id == 2) {
                EXPECT_EQ(kf->mono_camera_index, 1u);
                ++fisheye_kfs;
            } else {
                EXPECT_EQ(kf->mono_camera_index, 0u);
            }
        }
        EXPECT_EQ(fisheye_kfs, poses_b.size());
    }

    // Case 3: Auto-pinhole clips with >8% focal spread (10% distinct lenses) must NOT be unified.
    {
        const CameraModel cam_wide = CameraModel::fromMono(make_auto_cal(800.0));
        const CameraModel cam_tele = CameraModel::fromMono(make_auto_cal(890.0));
        std::vector<TrackedSubmap> submaps;
        submaps.push_back(buildSyntheticSubmap(0, cam_wide, poses_a, true_pts, descs, Sim3{}, 0.1, 3001));
        submaps.push_back(buildSyntheticSubmap(1, cam_tele, poses_b, true_pts, descs, Sim3{}, 0.1, 3002));

        SlamMap merged_map;
        CameraModel merged_cam = cam_wide;
        SubmapMergeOptions mopts;
        mopts.fix_scale = true;
        mopts.min_inliers = 12;
        mopts.run_global_ba = true;
        mopts.global_ba_budget_seconds = 10.0;

        const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
        EXPECT_EQ(report.submaps_merged, 2u);
        EXPECT_EQ(merged_cam.monoCameraCount(), 2u);
    }
}

TEST(SubmapMerge, PostMergeCrossSubmapEnrichmentBridgesMissedLoopOverlapAndSnapsDrift) {
    const Calibration cal = makePinhole(1280, 720, 820.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    // Build two distinct landmark banks:
    // - Bank 0 (points 0..69): shared between Submap 0 and Submap 2 (the loop revisit overlap).
    // - Bank 1 (points 70..139): shared between Submap 0->1 and Submap 1->2 (the attach chain).
    std::mt19937_64 rng(778899);
    std::uniform_real_distribution<double> ux(-2.8, 3.8);
    std::uniform_real_distribution<double> uy(-1.6, 1.6);
    std::uniform_real_distribution<double> uz(4.8, 8.8);
    std::vector<Eigen::Vector3d> bank0, bank1;
    bank0.reserve(70);
    bank1.reserve(70);
    for (size_t i = 0; i < 70; ++i)
        bank0.emplace_back(ux(rng), uy(rng), uz(rng));
    for (size_t i = 0; i < 70; ++i)
        bank1.emplace_back(ux(rng) + 1.8, uy(rng), uz(rng) + 0.5);

    std::vector<Eigen::Vector3d> all_pts = bank0;
    all_pts.insert(all_pts.end(), bank1.begin(), bank1.end());
    const auto all_descs = makeDistinctDescriptors(all_pts.size(), 665544);
    const std::vector<QuantizedDesc> descs0(all_descs.begin(), all_descs.begin() + 70);
    const std::vector<QuantizedDesc> descs1(all_descs.begin() + 70, all_descs.end());

    auto make_pose = [](double x, double y, double z, double yaw) {
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        return SE3{R_cw, -(R_cw * Eigen::Vector3d(x, y, z))};
    };

    // Submap 0: 4 keyframes covering x=0.0..1.2 (sees bank0 + bank1).
    std::vector<SE3> poses_0 = {
        make_pose(0.0, 0.0, 0.0, 0.02),
        make_pose(0.4, 0.05, 0.0, 0.01),
        make_pose(0.8, 0.0, 0.0, -0.01),
        make_pose(1.2, -0.05, 0.0, -0.02),
    };
    // Submap 1: 4 keyframes bridging from x=0.8..2.2 (sees bank1 only).
    std::vector<SE3> poses_1 = {
        make_pose(0.8, 0.02, 0.05, -0.01),
        make_pose(1.2, -0.03, 0.05, -0.02),
        make_pose(1.7, 0.0, 0.05, -0.04),
        make_pose(2.2, 0.04, 0.05, -0.05),
    };
    // Submap 2: 5 keyframes starting at x=1.7..2.2 (attaches to Submap 1 via bank1) and looping
    // back to revisit x=0.0..0.8 (sees bank0).
    std::vector<SE3> poses_2_true = {
        make_pose(1.7, 0.0, 0.05, -0.04),
        make_pose(2.2, 0.04, 0.05, -0.05),
        make_pose(0.8, 0.02, 0.02, -0.01),
        make_pose(0.4, 0.04, 0.02, 0.01),
        make_pose(0.0, 0.02, 0.02, 0.02),
    };

    auto sub0 = buildSyntheticSubmap(0, cam, poses_0, all_pts, all_descs, Sim3{}, 0.1, 4001);
    auto sub1 = buildSyntheticSubmap(1, cam, poses_1, bank1, descs1, Sim3{}, 0.1, 4002);
    auto sub2 = buildSyntheticSubmap(2, cam, poses_2_true, all_pts, all_descs, Sim3{}, 0.1, 4003);

    // Simulate chunked single-video submaps where every submap shares clip_id == 0.
    for (auto* sub : {&sub0, &sub1, &sub2}) {
        sub->clip_id = 0;
        for (const uint32_t kid : sub->map->keyframe_order) {
            if (auto kf = sub->map->getKeyframe(kid))
                kf->clip_id = 0;
        }
        for (auto& rec : sub->map->trajectory)
            rec.clip_id = 0;
    }

    // Clear PlaceDB signatures on Submap 2's revisit keyframes (local_k >= 2), strip bank1 from
    // revisit keyframes and bank0 from attach keyframes so initial attach ONLY connects Submap 2
    // to Submap 1 (missing Submap 2 <-> Submap 0 completely), and shift both the revisit keyframes
    // and Submap 2's bank0 landmarks by +0.22 m / 3.5 deg yaw so only post-merge enrichment +
    // Pass-2 BA can close the loop and eliminate the drift.
    const Eigen::Matrix3d R_drift =
        Eigen::AngleAxisd(3.5 * std::numbers::pi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d t_drift(0.18, 0.06, -0.11);
    Sim3 S_drift;
    S_drift.s = 1.0;
    S_drift.R = R_drift;
    S_drift.t = t_drift;
    for (const uint32_t kid : sub2.map->keyframe_order) {
        auto kf = sub2.map->getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
        if (local_k >= 2) {
            kf->place_sig.fill(0.0f);
            for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                const uint32_t lid = kf->landmark_ids[oi];
                if (lid > 70)
                    sub2.map->removeObservation(kf->id, uint32_t(oi));
            }
            const Eigen::Vector3d c_drifted = S_drift * kf->pose_cw.center();
            const Eigen::Matrix3d R_drifted = kf->pose_cw.R * S_drift.R.transpose();
            kf->pose_cw = SE3{R_drifted, -(R_drifted * c_drifted)};
        } else {
            for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                const uint32_t lid = kf->landmark_ids[oi];
                if (lid >= 1 && lid <= 70)
                    sub2.map->removeObservation(kf->id, uint32_t(oi));
            }
        }
    }
    for (uint32_t lid = 1; lid <= 70; ++lid) {
        if (auto lm = sub2.map->getLandmark(lid)) {
            lm->position = S_drift * lm->position;
            sub2.map->updateLandmarkGeometry(*lm);
        }
    }

    std::vector<TrackedSubmap> submaps;
    submaps.push_back(std::move(sub0));
    submaps.push_back(std::move(sub1));
    submaps.push_back(std::move(sub2));

    // Exercise the production fix_scale = false (free monocular scale gauge) path.
    SlamMap merged_map;
    CameraModel merged_cam = cam;
    SubmapMergeOptions mopts;
    mopts.fix_scale = false;
    mopts.min_inliers = 12;
    mopts.run_global_ba = true;
    mopts.global_ba_budget_seconds = 15.0;

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    EXPECT_EQ(report.submaps_merged, 3u);
    EXPECT_EQ(report.submaps_disconnected, 0u);
    EXPECT_TRUE(report.ba_applied);

    // Collect Submap 0 KFs and Submap 2 revisit KFs (tagged via upper 32 bits of frame_id).
    std::unordered_set<uint32_t> sub0_kfs;
    std::vector<std::shared_ptr<Keyframe>> sub2_revisit_kfs;
    for (const uint32_t kid : merged_map.keyframe_order) {
        const auto kf = merged_map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        const uint32_t orig_sub = uint32_t(kf->frame_id >> 32);
        const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
        if (orig_sub == 0)
            sub0_kfs.insert(kf->id);
        else if (orig_sub == 2 && local_k >= 2)
            sub2_revisit_kfs.push_back(kf);
    }
    ASSERT_EQ(sub2_revisit_kfs.size(), 3u);

    // Verify post-merge cross-submap enrichment bridged Submap 2 revisit KFs <-> Submap 0 KFs
    // and Pass-2 Global BA snapped the injected 0.22 m / 3.5 deg drift back onto ground truth.
    size_t max_cross_cov = 0;
    for (const auto& kf : sub2_revisit_kfs) {
        for (const uint32_t s0_id : sub0_kfs) {
            if (const auto cit = kf->covisibility.find(s0_id); cit != kf->covisibility.end())
                max_cross_cov = std::max<size_t>(max_cross_cov, cit->second);
        }
        const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
        const double pos_err = (kf->pose_cw.center() - poses_2_true[local_k].center()).norm();
        const double rot_err_deg =
            Eigen::AngleAxisd(kf->pose_cw.R * poses_2_true[local_k].R.transpose()).angle() *
            (180.0 / std::numbers::pi);
        EXPECT_LT(pos_err, 0.04);
        EXPECT_LT(rot_err_deg, 0.8);
    }
    EXPECT_GE(max_cross_cov, 20u);

    // Verify no landmark acquired duplicate observations within the same monocular keyframe.
    for (const auto& [lid, lm] : merged_map.landmarks) {
        if (!lm || lm->erased)
            continue;
        std::unordered_set<uint32_t> seen_kfs;
        for (const auto& [okf, oidx] : lm->observations) {
            EXPECT_TRUE(seen_kfs.insert(okf).second)
                << "Landmark " << lid << " has duplicate observation in KF " << okf;
        }
    }
}

TEST(SubmapMerge, CrossSubmapEnrichmentRejectsGrossFalseSnapAndPreservesHealthyLowTextureKf) {
    const Calibration cal = makePinhole(1280, 720, 820.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    std::mt19937_64 rng(901234);
    std::uniform_real_distribution<double> ux(-2.5, 3.5);
    std::uniform_real_distribution<double> uy(-1.5, 1.5);
    std::uniform_real_distribution<double> uz(5.0, 9.0);
    std::vector<Eigen::Vector3d> bank_attach, bank_rep;
    for (size_t i = 0; i < 65; ++i)
        bank_attach.emplace_back(ux(rng), uy(rng), uz(rng));
    for (size_t i = 0; i < 45; ++i)
        bank_rep.emplace_back(ux(rng), uy(rng), uz(rng));

    std::vector<Eigen::Vector3d> pts_a = bank_attach;
    pts_a.insert(pts_a.end(), bank_rep.begin(), bank_rep.end());
    const auto all_descs = makeDistinctDescriptors(pts_a.size(), 334455);
    const std::vector<QuantizedDesc> descs_attach(all_descs.begin(), all_descs.begin() + 65);
    const std::vector<QuantizedDesc> descs_rep(all_descs.begin() + 65, all_descs.end());

    auto make_pose = [](double x, double y, double z, double yaw) {
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        return SE3{R_cw, -(R_cw * Eigen::Vector3d(x, y, z))};
    };

    // Submap 0 has 4 poses near x=0..1.2; Submap 1 attaches cleanly on bank_attach (poses 0..1)
    // and also has a distant pose (pose 2) observing a geometrically incompatible repetitive copy
    // of bank_rep (rotated 35 deg and shifted 6 m away, exceeding the 18 deg / 0.5x depth snap gate).
    std::vector<SE3> poses_0 = {
        make_pose(0.0, 0.0, 0.0, 0.0),
        make_pose(0.4, 0.0, 0.0, 0.0),
        make_pose(0.8, 0.0, 0.0, 0.0),
        make_pose(1.2, 0.0, 0.0, 0.0),
    };
    const Eigen::Matrix3d R_false =
        Eigen::AngleAxisd(35.0 * std::numbers::pi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d t_false(6.0, 0.0, 1.5);
    Sim3 S_false;
    S_false.s = 1.0;
    S_false.R = R_false;
    S_false.t = t_false;

    std::vector<Eigen::Vector3d> pts_b = bank_attach;
    for (const auto& p : bank_rep)
        pts_b.push_back(S_false * p);

    std::vector<SE3> poses_1 = {
        make_pose(0.4, 0.0, 0.02, 0.0),
        make_pose(0.8, 0.0, 0.02, 0.0),
        SE3{R_false.transpose(), -(R_false.transpose() * (S_false * Eigen::Vector3d(0.0, 0.0, 0.0)))},
        SE3{R_false.transpose(), -(R_false.transpose() * (S_false * Eigen::Vector3d(0.4, 0.0, 0.0)))},
    };

    auto sub0 = buildSyntheticSubmap(0, cam, poses_0, pts_a, all_descs, Sim3{}, 0.1, 5001);
    auto sub1 = buildSyntheticSubmap(1, cam, poses_1, pts_b, all_descs, Sim3{}, 0.1, 5002);

    // Strip bank_rep from sub1 attach KFs and strip bank_attach from sub1 distant KFs so the
    // distant KFs only match sub0 through the 35-deg/6m false repetitive copy.
    // Also reduce sub0's last KF to 10 healthy observations to confirm low-texture KFs are kept.
    if (auto last_kf0 = sub0.map->getKeyframe(sub0.map->keyframe_order.back())) {
        size_t kept = 0;
        for (size_t oi = 0; oi < last_kf0->landmark_ids.size(); ++oi) {
            if (last_kf0->landmark_ids[oi] != 0) {
                if (kept >= 10)
                    sub0.map->removeObservation(last_kf0->id, uint32_t(oi));
                else
                    ++kept;
            }
        }
    }
    for (const uint32_t kid : sub1.map->keyframe_order) {
        auto kf = sub1.map->getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
        for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
            const uint32_t lid = kf->landmark_ids[oi];
            if (local_k < 2 && lid > 65)
                sub1.map->removeObservation(kf->id, uint32_t(oi));
            else if (local_k >= 2 && lid >= 1 && lid <= 65)
                sub1.map->removeObservation(kf->id, uint32_t(oi));
        }
    }

    std::vector<TrackedSubmap> submaps;
    submaps.push_back(std::move(sub0));
    submaps.push_back(std::move(sub1));

    SlamMap merged_map;
    CameraModel merged_cam = cam;
    SubmapMergeOptions mopts;
    mopts.fix_scale = true;
    mopts.min_inliers = 12;
    mopts.run_global_ba = true;
    mopts.global_ba_budget_seconds = 10.0;

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    EXPECT_EQ(report.submaps_merged, 2u);
    // Healthy low-texture KF (10 valid obs out of 10 mapped) must NOT be pruned.
    EXPECT_EQ(merged_map.numKeyframes(), 8u);

    // Distant repetitive-copy KFs (sub1 local_k >= 2) must NOT be falsely fused with sub0 KFs.
    std::unordered_set<uint32_t> sub0_kfs;
    for (const uint32_t kid : merged_map.keyframe_order) {
        const auto kf = merged_map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        if ((kf->frame_id >> 32) == 0)
            sub0_kfs.insert(kf->id);
    }
    for (const uint32_t kid : merged_map.keyframe_order) {
        const auto kf = merged_map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        if ((kf->frame_id >> 32) == 1 && (kf->frame_id & 0xFFFFFFFFULL) >= 2) {
            for (const uint32_t s0_id : sub0_kfs) {
                EXPECT_EQ(kf->covisibility.count(s0_id), 0u)
                    << "False repetitive overlap (35 deg / 6 m) should not fuse across submaps";
            }
        }
    }
}

TEST(SubmapMerge, PixelRefinedPooledSeamResistsNoisyFarFieldBackgroundBias) {
    const Calibration cal = makePinhole(1280, 720, 820.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    std::mt19937_64 rng(20261231);
    std::uniform_real_distribution<double> fg_x(-1.8, 2.8);
    std::uniform_real_distribution<double> fg_y(-1.0, 1.2);
    std::uniform_real_distribution<double> fg_z(3.2, 5.5);
    std::uniform_real_distribution<double> bg_x(-22.0, 24.0);
    std::uniform_real_distribution<double> bg_y(-8.0, 10.0);
    std::uniform_real_distribution<double> bg_z(45.0, 65.0);

    std::vector<Eigen::Vector3d> pts_true;
    pts_true.reserve(80);
    for (size_t i = 0; i < 30; ++i)
        pts_true.emplace_back(fg_x(rng), fg_y(rng), fg_z(rng));
    for (size_t i = 0; i < 50; ++i)
        pts_true.emplace_back(bg_x(rng), bg_y(rng), bg_z(rng));
    const auto descs = makeDistinctDescriptors(pts_true.size(), 918273);

    auto make_pose = [](double x, double y, double z, double yaw) {
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        return SE3{R_cw, -(R_cw * Eigen::Vector3d(x, y, z))};
    };

    // Vertical dual-camera rig (~0.70 m Y separation) translating along X.
    std::vector<SE3> poses_0 = {
        make_pose(0.0, 0.0, 0.0, 0.02),
        make_pose(0.45, 0.0, 0.05, 0.01),
        make_pose(0.90, 0.0, 0.02, -0.01),
        make_pose(1.35, 0.0, 0.0, -0.02),
    };
    std::vector<SE3> poses_1 = {
        make_pose(0.05, 0.70, 0.02, 0.02),
        make_pose(0.50, 0.70, 0.06, 0.01),
        make_pose(0.95, 0.70, 0.03, -0.01),
        make_pose(1.40, 0.70, 0.01, -0.02),
    };

    Sim3 S_sub1_from_world;
    S_sub1_from_world.s = 1.15;
    S_sub1_from_world.R = expSO3(Eigen::Vector3d(0.03, -0.08, 0.02));
    S_sub1_from_world.t = Eigen::Vector3d(0.8, -0.4, 0.6);

    auto sub0 = buildSyntheticSubmap(0, cam, poses_0, pts_true, descs, Sim3{}, 0.1, 6101);
    auto sub1 = buildSyntheticSubmap(1, cam, poses_1, pts_true, descs, S_sub1_from_world, 0.1, 6102);

    // Inject realistic far-field triangulation depth noise into sub1's background landmarks (indices >= 30):
    // shifting distant points along their viewing rays changes pixel reprojection by < 1 px,
    // but introduces ~2-3 m of 3D Euclidean error that biases unweighted 3D Umeyama by ~15-25 cm.
    {
        std::lock_guard lock(sub1.map->mutex);
        const Eigen::Vector3d sub1_mid = S_sub1_from_world * Eigen::Vector3d(0.7, 0.7, 0.0);
        for (auto& [lid, lm] : sub1.map->landmarks) {
            if (!lm || lm->erased || lid <= 30)
                continue;
            const Eigen::Vector3d ray = lm->position - sub1_mid;
            // Coherent +5% depth overestimation on far trees + lateral ray-orthogonal noise < 0.12 m.
            lm->position = sub1_mid + 1.05 * ray + Eigen::Vector3d(0.10, 0.0, 0.04);
        }
    }

    std::vector<TrackedSubmap> submaps;
    submaps.push_back(std::move(sub0));
    submaps.push_back(std::move(sub1));

    SlamMap merged_map;
    CameraModel merged_cam = cam;
    SubmapMergeOptions mopts;
    mopts.fix_scale = false;
    mopts.min_inliers = 12;
    mopts.run_global_ba = false; // Verify initial seam alignment itself without relying on BA.

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    EXPECT_EQ(report.submaps_merged, 2u);
    EXPECT_EQ(report.submaps_disconnected, 0u);

    std::lock_guard lock(merged_map.mutex);
    size_t checked = 0;
    for (const uint32_t kid : merged_map.keyframe_order) {
        const auto kf = merged_map.getKeyframe(kid);
        if (!kf || kf->clip_id != 1)
            continue;
        const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
        ASSERT_LT(local_k, poses_1.size());
        const double pos_err = (kf->pose_cw.center() - poses_1[local_k].center()).norm();
        EXPECT_LT(pos_err, 0.04) << "Far-field depth bias dragged merged submap 1 pose " << local_k;
        ++checked;
    }
    EXPECT_EQ(checked, poses_1.size());
}

TEST(SubmapMerge, CrossSubmapEnrichmentPnpRescuesUnmappedForegroundDrift) {
    const Calibration cal = makePinhole(1280, 720, 820.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    std::mt19937_64 rng(20261232);
    std::uniform_real_distribution<double> ux(-2.2, 3.2);
    std::uniform_real_distribution<double> uy(-1.4, 1.4);
    std::uniform_real_distribution<double> uz(3.8, 7.2);
    std::vector<Eigen::Vector3d> bank0, bank1;
    bank0.reserve(60);
    bank1.reserve(60);
    for (size_t i = 0; i < 60; ++i)
        bank0.emplace_back(ux(rng), uy(rng), uz(rng));
    for (size_t i = 0; i < 60; ++i)
        bank1.emplace_back(ux(rng) + 1.8, uy(rng), uz(rng) + 0.5);

    std::vector<Eigen::Vector3d> all_pts = bank0;
    all_pts.insert(all_pts.end(), bank1.begin(), bank1.end());
    const auto all_descs = makeDistinctDescriptors(all_pts.size(), 554433);
    const std::vector<QuantizedDesc> descs1(all_descs.begin() + 60, all_descs.end());

    auto make_pose = [](double x, double y, double z, double yaw) {
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        return SE3{R_cw, -(R_cw * Eigen::Vector3d(x, y, z))};
    };

    std::vector<SE3> poses_0 = {
        make_pose(0.0, 0.0, 0.0, 0.02),
        make_pose(0.4, 0.04, 0.0, 0.01),
        make_pose(0.8, 0.0, 0.0, -0.01),
        make_pose(1.2, -0.04, 0.0, -0.02),
    };
    std::vector<SE3> poses_1 = {
        make_pose(0.8, 0.02, 0.05, -0.01),
        make_pose(1.2, -0.03, 0.05, -0.02),
        make_pose(1.7, 0.0, 0.05, -0.04),
        make_pose(2.2, 0.04, 0.05, -0.05),
    };
    std::vector<SE3> poses_2_true = {
        make_pose(1.7, 0.0, 0.05, -0.04),
        make_pose(2.2, 0.04, 0.05, -0.05),
        make_pose(0.8, 0.02, 0.02, -0.01),
        make_pose(0.4, 0.04, 0.02, 0.01),
        make_pose(0.0, 0.02, 0.02, 0.02),
    };

    auto sub0 = buildSyntheticSubmap(0, cam, poses_0, all_pts, all_descs, Sim3{}, 0.1, 7001);
    auto sub1 = buildSyntheticSubmap(1, cam, poses_1, bank1, descs1, Sim3{}, 0.1, 7002);
    auto sub2 = buildSyntheticSubmap(2, cam, poses_2_true, all_pts, all_descs, Sim3{}, 0.1, 7003);

    // Inject 20 cm rigid drift on Submap 2 revisit KFs (local_k >= 2) AND unlink their bank0
    // 3D landmark_ids so revisit KFs observe bank0 ONLY as 2D keypoints (0 mutual 3D-3D matches,
    // and ~25-40 px foreground error at the drifted pose, failing direct_inliers).
    const Eigen::Vector3d t_drift(0.18, 0.02, -0.09);
    Sim3 S_drift;
    S_drift.s = 1.0;
    S_drift.R = Eigen::Matrix3d::Identity();
    S_drift.t = t_drift;
    {
        std::lock_guard lock(sub2.map->mutex);
        for (const uint32_t kid : sub2.map->keyframe_order) {
            auto kf = sub2.map->getKeyframe(kid);
            ASSERT_NE(kf, nullptr);
            const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
            if (local_k < 2) {
                for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                    if (kf->landmark_ids[oi] >= 1 && kf->landmark_ids[oi] <= 60)
                        sub2.map->removeObservation(kf->id, uint32_t(oi));
                }
            } else {
                kf->place_sig.fill(0.0f);
                kf->pose_cw = SE3{kf->pose_cw.R, -(kf->pose_cw.R * (S_drift * kf->pose_cw.center()))};
                for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                    // Unlink bank0 on sub2 (keeping the 2D observations + descriptors!) and remove bank1.
                    if (kf->landmark_ids[oi] != 0)
                        sub2.map->removeObservation(kf->id, uint32_t(oi));
                }
            }
        }
    }

    std::vector<TrackedSubmap> submaps;
    submaps.push_back(std::move(sub0));
    submaps.push_back(std::move(sub1));
    submaps.push_back(std::move(sub2));

    SlamMap merged_map;
    CameraModel merged_cam = cam;
    SubmapMergeOptions mopts;
    mopts.fix_scale = true;
    mopts.min_inliers = 12;
    mopts.run_global_ba = true;
    mopts.global_ba_budget_seconds = 15.0;

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    EXPECT_EQ(report.submaps_merged, 3u);
    EXPECT_EQ(report.submaps_disconnected, 0u);
    EXPECT_TRUE(report.ba_applied);

    std::unordered_set<uint32_t> sub0_kfs;
    std::vector<std::shared_ptr<Keyframe>> sub2_revisit_kfs;
    for (const uint32_t kid : merged_map.keyframe_order) {
        const auto kf = merged_map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        const uint32_t orig_sub = uint32_t(kf->frame_id >> 32);
        const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
        if (orig_sub == 0)
            sub0_kfs.insert(kf->id);
        else if (orig_sub == 2 && local_k >= 2)
            sub2_revisit_kfs.push_back(kf);
    }
    ASSERT_EQ(sub2_revisit_kfs.size(), 3u);

    size_t max_cross_cov = 0;
    for (const auto& kf : sub2_revisit_kfs) {
        for (const uint32_t s0_id : sub0_kfs) {
            if (const auto cit = kf->covisibility.find(s0_id); cit != kf->covisibility.end())
                max_cross_cov = std::max<size_t>(max_cross_cov, cit->second);
        }
        const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
        const double pos_err = (kf->pose_cw.center() - poses_2_true[local_k].center()).norm();
        EXPECT_LT(pos_err, 0.04) << "2D-3D PnP enrichment should snap drifted revisit KF " << local_k;
    }
    EXPECT_GE(max_cross_cov, 20u);
}

TEST(SubmapMerge, CrossSubmapEnrichmentPrioritizesSameHeadingOverWideAngleZeroCov) {
    const Calibration cal = makePinhole(1280, 720, 820.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    std::mt19937_64 rng(20261233);
    std::uniform_real_distribution<double> ux(-1.8, 2.6);
    std::uniform_real_distribution<double> uy(-1.1, 1.1);
    std::uniform_real_distribution<double> uz(3.8, 6.8);

    std::vector<Eigen::Vector3d> bank_attach, bank_fg, bank_side;
    bank_attach.reserve(55);
    bank_fg.reserve(45);
    bank_side.reserve(45);
    for (size_t i = 0; i < 55; ++i)
        bank_attach.emplace_back(ux(rng), uy(rng), uz(rng));
    for (size_t i = 0; i < 45; ++i)
        bank_fg.emplace_back(ux(rng) + 0.4, uy(rng), uz(rng) - 0.5);

    const double side_yaw = 62.0 * std::numbers::pi / 180.0; // cos(62 deg) ~ 0.47: passes 0.30, below 0.70
    const Eigen::Matrix3d R_side_wc = Eigen::AngleAxisd(side_yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
    for (size_t i = 0; i < 45; ++i) {
        const Eigen::Vector3d local_pt(ux(rng), uy(rng), uz(rng));
        bank_side.push_back(Eigen::Vector3d(0.8, 0.0, 0.0) + R_side_wc * local_pt);
    }

    std::vector<Eigen::Vector3d> all_pts = bank_attach;
    all_pts.insert(all_pts.end(), bank_fg.begin(), bank_fg.end());
    all_pts.insert(all_pts.end(), bank_side.begin(), bank_side.end());
    const auto all_descs = makeDistinctDescriptors(all_pts.size(), 776655);

    auto make_pose = [](double x, double y, double z, double yaw) {
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        return SE3{R_cw, -(R_cw * Eigen::Vector3d(x, y, z))};
    };

    // Submap 0: 4 forward-facing KFs; KFs 2..3 (x=0.8, 1.0) both observe bank_fg (>= 2 obs so
    // SlamMap::removeObservation keeps bank_fg alive) plus 2 shared bank_attach landmarks.
    std::vector<SE3> poses_0 = {
        make_pose(0.0, 0.0, 0.0, 0.0),
        make_pose(0.4, 0.0, 0.0, 0.0),
        make_pose(0.8, 0.0, 0.0, 0.0),
        make_pose(1.0, 0.0, 0.0, 0.0),
    };
    // Submap 1:
    // - local_k 0..1: attach on bank_attach
    // - local_k 2..3: same-heading vertical-baseline partners of sub0 KFs 2..3 (y=0.40 m, yaw=0),
    //   both observing bank_fg (>= 2 obs so bank_fg stays alive) + 2 bank_attach pts
    // - local_k 4..17: 14 closer (dist=0.05..0.30 m) wide-angle (+62 deg) KFs seeing disjoint bank_side (cov=0).
    //   Under the old cov-then-dist sort, these 14 cov=0 distractors consume all kMaxPerKf=12 slots
    //   of both sub0 KF 2 and sub0 KF 3.
    std::vector<SE3> poses_1 = {
        make_pose(0.0, 0.02, 0.0, 0.0),
        make_pose(0.4, 0.02, 0.0, 0.0),
        make_pose(0.8, 0.40, 0.0, 0.0),
        make_pose(1.0, 0.40, 0.0, 0.0),
    };
    for (int d = 0; d < 14; ++d) {
        poses_1.push_back(make_pose(0.8 + 0.01 * (d - 7), 0.05 + 0.008 * d, 0.0, side_yaw));
    }

    auto sub0 = buildSyntheticSubmap(0, cam, poses_0, all_pts, all_descs, Sim3{}, 0.1, 8101);
    auto sub1 = buildSyntheticSubmap(1, cam, poses_1, all_pts, all_descs, Sim3{}, 0.1, 8102);

    // Pick 2 bank_attach landmark IDs visible across sub0/sub1 KFs 2..3 so initial cov(sub0_kf2, sub1_kf2) == 2 > 0
    // (strictly > 0, while the 14 wide-angle distractors have cov == 0).
    std::unordered_set<uint32_t> kept_attach_ids;
    {
        std::lock_guard lock0(sub0.map->mutex);
        std::lock_guard lock1(sub1.map->mutex);
        std::unordered_set<uint32_t> s0_2, s0_3, s1_2, s1_3;
        auto collect_attach = [](const SlamMap& map, size_t target_local_k, std::unordered_set<uint32_t>& out) {
            for (const uint32_t kid : map.keyframe_order) {
                const auto kf = map.getKeyframe(kid);
                if (!kf || size_t(kf->frame_id & 0xFFFFFFFFULL) != target_local_k)
                    continue;
                for (const uint32_t lid : kf->landmark_ids) {
                    if (lid >= 1 && lid <= 55)
                        out.insert(lid);
                }
            }
        };
        collect_attach(*sub0.map, 2, s0_2);
        collect_attach(*sub0.map, 3, s0_3);
        collect_attach(*sub1.map, 2, s1_2);
        collect_attach(*sub1.map, 3, s1_3);
        for (uint32_t lid = 1; lid <= 55 && kept_attach_ids.size() < 2; ++lid) {
            if (s0_2.count(lid) && s0_3.count(lid) && s1_2.count(lid) && s1_3.count(lid))
                kept_attach_ids.insert(lid);
        }
    }
    ASSERT_EQ(kept_attach_ids.size(), 2u);

    // Strip bank_side from sub0, strip bank_fg from sub0 KFs 0..1 so initial seam attach only fuses bank_attach,
    // and keep bank_fg on both KFs 2..3 so each foreground landmark retains >= 2 observations.
    std::unordered_set<uint32_t> sub0_kf2_fg_obs;
    {
        std::lock_guard lock(sub0.map->mutex);
        for (const uint32_t kid : sub0.map->keyframe_order) {
            auto kf = sub0.map->getKeyframe(kid);
            ASSERT_NE(kf, nullptr);
            const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
            for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                const uint32_t lid = kf->landmark_ids[oi];
                if (lid > 100) {
                    sub0.map->removeObservation(kf->id, uint32_t(oi));
                } else if (local_k < 2 && lid > 55) {
                    sub0.map->removeObservation(kf->id, uint32_t(oi));
                } else if ((local_k == 2 || local_k == 3) && lid >= 1 && lid <= 55 &&
                           !kept_attach_ids.count(lid)) {
                    sub0.map->removeObservation(kf->id, uint32_t(oi));
                }
            }
        }
        for (const uint32_t kid : sub0.map->keyframe_order) {
            const auto kf = sub0.map->getKeyframe(kid);
            if (!kf || size_t(kf->frame_id & 0xFFFFFFFFULL) != 2)
                continue;
            for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                const uint32_t lid = kf->landmark_ids[oi];
                if (lid >= 56 && lid <= 100) {
                    const auto lm = sub0.map->getLandmark(lid);
                    if (lm && !lm->erased)
                        sub0_kf2_fg_obs.insert(uint32_t(oi));
                }
            }
        }
    }
    ASSERT_GE(sub0_kf2_fg_obs.size(), 25u) << "bank_fg landmarks must stay alive on sub0 before merge";

    // Strip irrelevant banks on sub1 and clear place_sig on local_k >= 2 so initial PlaceDB attach
    // does not pre-fuse bank_fg on sub1 KFs 2..3.
    std::unordered_set<uint32_t> sub1_kf2_fg_obs;
    {
        std::lock_guard lock(sub1.map->mutex);
        for (const uint32_t kid : sub1.map->keyframe_order) {
            auto kf = sub1.map->getKeyframe(kid);
            ASSERT_NE(kf, nullptr);
            const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
            if (local_k >= 2)
                kf->place_sig.fill(0.0f);
            for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                const uint32_t lid = kf->landmark_ids[oi];
                if (local_k < 2 && lid > 55) {
                    sub1.map->removeObservation(kf->id, uint32_t(oi));
                } else if ((local_k == 2 || local_k == 3) &&
                           (lid > 100 || (lid >= 1 && lid <= 55 && !kept_attach_ids.count(lid)))) {
                    sub1.map->removeObservation(kf->id, uint32_t(oi));
                } else if (local_k >= 4 && lid <= 100) {
                    sub1.map->removeObservation(kf->id, uint32_t(oi));
                }
            }
        }
        for (const uint32_t kid : sub1.map->keyframe_order) {
            const auto kf = sub1.map->getKeyframe(kid);
            if (!kf || size_t(kf->frame_id & 0xFFFFFFFFULL) != 2)
                continue;
            for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                const uint32_t lid = kf->landmark_ids[oi];
                if (lid >= 56 && lid <= 100) {
                    const auto lm = sub1.map->getLandmark(lid);
                    if (lm && !lm->erased)
                        sub1_kf2_fg_obs.insert(uint32_t(oi));
                }
            }
        }
    }
    ASSERT_GE(sub1_kf2_fg_obs.size(), 25u) << "bank_fg landmarks must stay alive on sub1 before merge";

    std::vector<TrackedSubmap> submaps;
    submaps.push_back(std::move(sub0));
    submaps.push_back(std::move(sub1));

    SlamMap merged_map;
    CameraModel merged_cam = cam;
    SubmapMergeOptions mopts;
    mopts.fix_scale = true;
    mopts.min_inliers = 12;
    mopts.run_global_ba = true;
    mopts.global_ba_budget_seconds = 10.0;

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    EXPECT_EQ(report.submaps_merged, 2u);
    EXPECT_EQ(report.submaps_disconnected, 0u);

    std::shared_ptr<Keyframe> sub0_kf2, sub1_kf2;
    for (const uint32_t kid : merged_map.keyframe_order) {
        const auto kf = merged_map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        const uint32_t orig_sub = uint32_t(kf->frame_id >> 32);
        const size_t local_k = size_t(kf->frame_id & 0xFFFFFFFFULL);
        if (orig_sub == 0 && local_k == 2)
            sub0_kf2 = kf;
        else if (orig_sub == 1 && local_k == 2)
            sub1_kf2 = kf;
    }
    ASSERT_NE(sub0_kf2, nullptr);
    ASSERT_NE(sub1_kf2, nullptr);

    std::unordered_set<uint32_t> sub0_fg_lms;
    for (const uint32_t oi : sub0_kf2_fg_obs) {
        ASSERT_LT(oi, sub0_kf2->landmark_ids.size());
        const uint32_t lid = sub0_kf2->landmark_ids[oi];
        if (lid != 0) {
            const auto lm = merged_map.getLandmark(lid);
            if (lm && !lm->erased)
                sub0_fg_lms.insert(lid);
        }
    }
    size_t shared_fg_lms = 0;
    std::unordered_set<uint32_t> counted_shared;
    for (const uint32_t oi : sub1_kf2_fg_obs) {
        ASSERT_LT(oi, sub1_kf2->landmark_ids.size());
        const uint32_t lid = sub1_kf2->landmark_ids[oi];
        if (lid != 0 && sub0_fg_lms.count(lid) && counted_shared.insert(lid).second)
            ++shared_fg_lms;
    }
    EXPECT_GE(shared_fg_lms, 20u)
        << "Same-heading partner (yaw=0) was starved by closer wide-angle (62 deg, cov=0) distractors";
    const auto cit = sub0_kf2->covisibility.find(sub1_kf2->id);
    ASSERT_NE(cit, sub0_kf2->covisibility.end());
    EXPECT_GE(cit->second, 20u);
}

TEST(NativeSlamOptimizer, CollapsedDepthLandmarkDoesNotStallGlobalBA) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 1280;
    cal.height = 720;
    cal.fx = 760.0;
    cal.fy = 760.0;
    cal.cx = 640.0;
    cal.cy = 360.0;
    const CameraModel cam = CameraModel::fromMono(cal);

    // Deterministic trajectory with pose 0 behind pose 2 along -Z so a landmark collapsed onto
    // pose 2's optical center sits at a clean ~1.5 m depth inside pose 0's image interior.
    constexpr int kPoses = 12;
    std::vector<SE3> gt_poses(kPoses);
    gt_poses[0] = SE3{Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.2, 0.0, 1.5)};
    gt_poses[1] = SE3{Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.8, 0.0, 1.4)};
    for (int i = 2; i < kPoses; ++i) {
        const double s = double(i - 2) / double(kPoses - 3);
        const Eigen::Vector3d c(0.2 + 2.2 * s, 0.22 * std::sin(3.0 * s), 0.12 * std::cos(2.0 * s));
        const Eigen::Matrix3d R =
            expSO3(Eigen::Vector3d(0.025 * std::sin(2.5 * s), -0.12 * s, 0.015 * std::cos(3.0 * s)));
        gt_poses[size_t(i)] = SE3{R, -(R * c)};
    }

    std::vector<BaPose> poses(kPoses);
    for (int i = 0; i < kPoses; ++i) {
        poses[size_t(i)].kf_id = uint32_t(i + 1);
        poses[size_t(i)].fixed = (i == 0 || i == 1);
        if (poses[size_t(i)].fixed) {
            poses[size_t(i)].pose_cw = gt_poses[size_t(i)];
        } else {
            const double k = double(i);
            const Eigen::Vector3d dr(0.012 * std::sin(1.7 * k), 0.010 * std::cos(2.3 * k), 0.008 * std::sin(3.1 * k));
            const Eigen::Vector3d dt(0.035 * std::cos(1.3 * k), 0.028 * std::sin(2.9 * k), 0.030 * std::cos(2.1 * k));
            const Eigen::Matrix3d R = orthonormalizeSO3(expSO3(dr) * gt_poses[size_t(i)].R);
            poses[size_t(i)].pose_cw = SE3{R, gt_poses[size_t(i)].t + dt};
        }
    }

    std::vector<BaPoint> points;
    std::vector<BaEdge> edges;
    for (int p = 0; p < 140; ++p) {
        const double u = double(p);
        const Eigen::Vector3d X_gt(
            -0.6 + 3.4 * std::fmod(u * 0.61803398875, 1.0),
            -1.4 + 2.8 * std::fmod(u * 0.38196601125 + 0.17, 1.0),
            3.2 + 4.2 * std::fmod(u * 0.75487766625 + 0.31, 1.0));
        std::vector<BaEdge> pt_edges;
        for (int i = 0; i < kPoses; ++i) {
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, gt_poses[size_t(i)] * X_gt, uv, true))
                continue;
            pt_edges.push_back(BaEdge{i, int(points.size()), 0u, 0u, uv, 1.0, false});
        }
        if (pt_edges.size() < 4)
            continue;
        const Eigen::Vector3d dp(0.04 * std::sin(1.9 * u), 0.04 * std::cos(2.7 * u), 0.04 * std::sin(3.3 * u));
        points.push_back(BaPoint{uint32_t(points.size() + 1), X_gt + dp, false});
        for (const auto& e : pt_edges)
            edges.push_back(e);
    }
    ASSERT_GT(points.size(), 80u);

    // Inject a 2-view landmark at z = 1.00001e-6 in pose 2 (exact 0 px residual) and well-conditioned
    // depth ~1.5 m inside pose 0's image interior.
    const int bad_pose = 2;
    const int ref_pose = 0;
    const Eigen::Vector3d bad_X_world = poses[size_t(bad_pose)].pose_cw.inverse() * Eigen::Vector3d(0.0, 0.0, 1.00001e-6);
    const Eigen::Vector3d p_in_ref = poses[size_t(ref_pose)].pose_cw * bad_X_world;
    ASSERT_GT(p_in_ref.z(), 1.0);
    Eigen::Vector2d uv_bad0, uv_bad1;
    ASSERT_TRUE(cam.projectRig(0, poses[size_t(bad_pose)].pose_cw * bad_X_world, uv_bad0, true));
    ASSERT_TRUE(cam.projectRig(0, p_in_ref, uv_bad1, true));
    const int bad_pt_idx = int(points.size());
    points.push_back(BaPoint{uint32_t(bad_pt_idx + 1), bad_X_world, false});
    const size_t bad_edge_idx = edges.size();
    edges.push_back(BaEdge{bad_pose, bad_pt_idx, 0u, 0u, uv_bad0, 1.0, false});
    edges.push_back(BaEdge{ref_pose, bad_pt_idx, 0u, 0u, uv_bad1, 1.0, false});

    BaOptions opts;
    opts.max_iterations = 25;
    opts.second_pass_iterations = 10;
    opts.reject_outliers = true;

    const auto stats = optimizeBundleAdjustment(cam, poses, points, edges, {}, opts);
    EXPECT_TRUE(stats.applied);
    EXPECT_TRUE(edges[bad_edge_idx].outlier);
    EXPECT_GE(stats.outlier_edges, 1u);
    EXPECT_LT(stats.final_lambda, 1e-2);
    EXPECT_LT(stats.final_cost, 1e-4);

    double max_center_err = 0.0;
    for (int i = 0; i < kPoses; ++i) {
        max_center_err = std::max(max_center_err, (poses[size_t(i)].pose_cw.center() - gt_poses[size_t(i)].center()).norm());
    }
    EXPECT_LT(max_center_err, 2e-3);
}

TEST(NativeSlamOptimizer, BacksubDomainGuardPreventsCheiralityFlipStall) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 1280;
    cal.height = 720;
    cal.fx = 760.0;
    cal.fy = 760.0;
    cal.cx = 640.0;
    cal.cy = 360.0;
    const CameraModel cam = CameraModel::fromMono(cal);

    constexpr int kPoses = 10;
    std::vector<SE3> gt_poses(kPoses);
    for (int i = 0; i < kPoses; ++i) {
        const double s = double(i) / double(kPoses - 1);
        const Eigen::Vector3d c(2.0 * s, 0.2 * std::sin(2.5 * s), 0.1 * std::cos(2.0 * s));
        const Eigen::Matrix3d R = expSO3(Eigen::Vector3d(0.02 * std::sin(2.0 * s), -0.10 * s, 0.01));
        gt_poses[size_t(i)] = SE3{R, -(R * c)};
    }

    std::vector<BaPose> poses(kPoses);
    for (int i = 0; i < kPoses; ++i) {
        poses[size_t(i)].kf_id = uint32_t(i + 1);
        poses[size_t(i)].fixed = (i == 0 || i == 1);
        if (poses[size_t(i)].fixed) {
            poses[size_t(i)].pose_cw = gt_poses[size_t(i)];
        } else {
            const double k = double(i);
            const Eigen::Vector3d dr(0.010 * std::sin(1.9 * k), 0.008 * std::cos(2.7 * k), 0.006 * std::sin(3.1 * k));
            const Eigen::Vector3d dt(0.030 * std::cos(1.5 * k), 0.025 * std::sin(2.3 * k), 0.025 * std::cos(2.9 * k));
            const Eigen::Matrix3d R = orthonormalizeSO3(expSO3(dr) * gt_poses[size_t(i)].R);
            poses[size_t(i)].pose_cw = SE3{R, gt_poses[size_t(i)].t + dt};
        }
    }

    std::vector<BaPoint> points;
    std::vector<BaEdge> edges;
    for (int p = 0; p < 120; ++p) {
        const double u = double(p);
        const Eigen::Vector3d X_gt(
            -0.6 + 3.0 * std::fmod(u * 0.61803398875, 1.0),
            -1.2 + 2.4 * std::fmod(u * 0.38196601125 + 0.11, 1.0),
            2.8 + 3.8 * std::fmod(u * 0.75487766625 + 0.23, 1.0));
        std::vector<BaEdge> pt_edges;
        for (int i = 0; i < kPoses; ++i) {
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, gt_poses[size_t(i)] * X_gt, uv, true))
                continue;
            pt_edges.push_back(BaEdge{i, int(points.size()), 0u, 0u, uv, 1.0, false});
        }
        if (pt_edges.size() < 4)
            continue;
        const Eigen::Vector3d dp(0.035 * std::sin(1.7 * u), 0.035 * std::cos(2.5 * u), 0.035 * std::sin(3.1 * u));
        points.push_back(BaPoint{uint32_t(points.size() + 1), X_gt + dp, false});
        for (const auto& e : pt_edges)
            edges.push_back(e);
    }
    ASSERT_GT(points.size(), 70u);

    // Inject a near-camera 2-view point whose opposing pixel residuals increase disparity by >3x,
    // pulling the unconstrained Gauss-Newton back-substitution step to z < 0 behind poses 0 and 1
    // while reject_outliers is disabled.
    const Eigen::Vector3d near_X =
        0.5 * (gt_poses[0].center() + gt_poses[1].center()) + Eigen::Vector3d(0.0, 0.0, 0.25);
    Eigen::Vector2d uv0, uv1;
    ASSERT_TRUE(cam.projectRig(0, gt_poses[0] * near_X, uv0, false));
    ASSERT_TRUE(cam.projectRig(0, gt_poses[1] * near_X, uv1, false));
    const int near_idx = int(points.size());
    points.push_back(BaPoint{uint32_t(near_idx + 1), near_X, false});
    edges.push_back(BaEdge{0, near_idx, 0u, 0u, uv0 + Eigen::Vector2d(600.0, 0.0), 1.0, false});
    edges.push_back(BaEdge{1, near_idx, 0u, 0u, uv1 + Eigen::Vector2d(-600.0, 0.0), 1.0, false});

    BaOptions opts;
    opts.max_iterations = 25;
    opts.second_pass_iterations = 0;
    opts.reject_outliers = false;

    const auto stats = optimizeBundleAdjustment(cam, poses, points, edges, {}, opts);
    EXPECT_TRUE(stats.applied);
    EXPECT_GT(stats.domain_guarded_steps, 0u);
    EXPECT_GE(stats.iterations, 4);
    EXPECT_LT(stats.final_lambda, 1e-1);
    EXPECT_GT((poses[0].pose_cw * points[size_t(near_idx)].pos).z(), 1e-5);
    EXPECT_GT((poses[1].pose_cw * points[size_t(near_idx)].pos).z(), 1e-5);

    double max_center_err = 0.0;
    for (int i = 0; i < kPoses; ++i) {
        max_center_err = std::max(max_center_err, (poses[size_t(i)].pose_cw.center() - gt_poses[size_t(i)].center()).norm());
    }
    EXPECT_LT(max_center_err, 5e-3);
}

TEST(RigSelfCalibration, PolishPreservesThetaMaxCoveringOuterDiskObservations) {
    auto run_polish_case = [](int native_w, int native_h, int work_w, int work_h,
                              double f0, double f1, double rim_r_nat, double outer_check_r_nat,
                              bool factory_priors, double init_theta_max,
                              rig::RigFrontendOptions* out_rig = nullptr) {
        const double sx = double(work_w) / double(native_w);
        const double sy = double(work_h) / double(native_h);
        const double ox = 0.5 * sx - 0.5;
        const double oy = 0.5 * sy - 0.5;

        rig::RigFrontendOptions gt_rig;
        for (unsigned s = 0; s < 2; ++s) {
            auto& c = gt_rig.cameras[s];
            c.video_stream_index = int(s);
            c.calibration.model = rig::LensModel::ThetaPolynomial4;
            c.calibration.width = native_w;
            c.calibration.height = native_h;
            const double f = (s == 0) ? f0 : f1;
            const double cx = 0.5 * double(native_w);
            const double cy = 0.5 * double(native_h);
            c.calibration.camera_matrix << f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0;
            c.calibration.theta_polynomial = {-0.020, 0.003, 0.0, 0.0};
            c.calibration.theta_max = init_theta_max;
            c.calibration.provenance = "synthetic";
            c.image = {sx, sy, ox, oy, work_w, work_h};
            c.inverse_branch = rig::InverseBranch::RejectAmbiguous;
            c.provenance = "synthetic";
        }
        gt_rig.cameras[0].R_sr = Eigen::Matrix3d::Identity();
        gt_rig.cameras[0].t_sr = Eigen::Vector3d::Zero();
        const Eigen::Matrix3d Ry_pi = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
        gt_rig.cameras[1].R_sr = orthonormalizeSO3(Ry_pi * expSO3(Eigen::Vector3d(0.004, -0.003, 0.005)));
        gt_rig.cameras[1].t_sr = factory_priors ? Eigen::Vector3d(0.0, 0.0, -0.04) : Eigen::Vector3d::Zero();

        SlamMap map;
        constexpr int kPoses = 20;
        std::vector<std::shared_ptr<Keyframe>> kfs;
        for (int i = 0; i < kPoses; ++i) {
            const double s = double(i) / double(kPoses - 1);
            const Eigen::Vector3d C(0.5 * std::sin(2.5 * s), 0.2 * std::sin(3.5 * s), 6.0 * s);
            const Eigen::Matrix3d R = expSO3(Eigen::Vector3d(0.05 * std::sin(2.0 * s), 0.25 * std::sin(1.8 * s), 0.04));
            auto kf = std::make_shared<Keyframe>();
            kf->pose_cw = SE3{R, -(R * C)};
            kfs.push_back(map.addKeyframe(kf));
        }

        size_t outer_ring_obs = 0;
        double max_outer_theta = 0.0;
        double max_outer_r = 0.0;
        std::vector<std::pair<unsigned, Eigen::Vector3d>> outer_ring_rays;

        for (int p = 0; p < 460; ++p) {
            const double u = double(p);
            const double ang = 2.0 * std::numbers::pi * std::fmod(u * 0.61803398875, 1.0);
            const double rad = 1.8 + 3.6 * std::fmod(u * 0.38196601125 + 0.13, 1.0);
            const double z = -1.5 + 9.0 * std::fmod(u * 0.75487766625 + 0.29, 1.0);
            const Eigen::Vector3d X(rad * std::cos(ang), rad * std::sin(ang), z);

            struct ObsCand {
                size_t kf_i = 0;
                unsigned sensor = 0;
                Eigen::Vector2d uv = Eigen::Vector2d::Zero();
                Eigen::Vector3d dir_s = Eigen::Vector3d::UnitZ();
                double r_nat = 0.0;
                double theta = 0.0;
            };
            std::vector<ObsCand> cands;
            for (size_t i = 0; i < kfs.size(); ++i) {
                const Eigen::Vector3d p_rig = kfs[i]->pose_cw * X;
                for (unsigned s = 0; s < 2; ++s) {
                    const Eigen::Vector3d p_s = gt_rig.cameras[s].R_sr * p_rig + gt_rig.cameras[s].t_sr;
                    const Eigen::Vector3d dir_s = p_s.normalized();
                    const auto uv = rig::project(gt_rig.cameras[s].calibration, dir_s, gt_rig.cameras[s].image, true);
                    if (!uv)
                        continue;
                    const Eigen::Vector2d nat = gt_rig.cameras[s].image.inverse(*uv);
                    const double r_nat = (nat - Eigen::Vector2d(0.5 * double(native_w), 0.5 * double(native_h))).norm();
                    if (r_nat > rim_r_nat)
                        continue;
                    const double th = std::atan2(std::hypot(dir_s.x(), dir_s.y()), dir_s.z());
                    const Eigen::Vector2d noise(0.08 * std::sin(u + double(i)), 0.08 * std::cos(2.0 * u + double(s)));
                    cands.push_back({i, s, *uv + noise, dir_s, r_nat, th});
                }
            }
            if (cands.size() < 4)
                continue;

            auto lm = map.createLandmark(X, kfs[cands[0].kf_i]->id, {0.5f, 0.5f, 0.5f});
            for (const auto& c : cands) {
                auto& kf = kfs[c.kf_i];
                const uint32_t oi = uint32_t(kf->observations.size());
                Observation obs;
                obs.sensor = c.sensor;
                obs.pixel = c.uv;
                obs.rig_origin = Eigen::Vector3d::Zero();
                obs.rig_dir = (gt_rig.cameras[c.sensor].R_sr.transpose() * c.dir_s).normalized();
                kf->observations.push_back(obs);
                kf->landmark_ids.push_back(0);
                map.addObservation(kf->id, oi, lm->id);
                if (c.r_nat > outer_check_r_nat) {
                    ++outer_ring_obs;
                    max_outer_theta = std::max(max_outer_theta, c.theta);
                    max_outer_r = std::max(max_outer_r, c.r_nat);
                    outer_ring_rays.emplace_back(c.sensor, c.dir_s);
                }
            }
        }
        ASSERT_GT(outer_ring_obs, 25u);

        rig::RigFrontendOptions est_rig = gt_rig;
        for (unsigned s = 0; s < 2; ++s) {
            est_rig.cameras[s].calibration.camera_matrix(0, 0) *= 1.005;
            est_rig.cameras[s].calibration.camera_matrix(1, 1) *= 1.005;
        }

        RigSelfCalibrationReport report;
        const bool ok = refineRigCalibrationFromSlamMap(
            map, est_rig, /*optimize_intrinsics=*/true, &report, {}, factory_priors);
        ASSERT_TRUE(ok);

        const CameraModel refined_cam = CameraModel::fromRig(est_rig);
        for (unsigned s = 0; s < 2; ++s) {
            EXPECT_TRUE(est_rig.cameras[s].calibration.valid());
            EXPECT_GT(est_rig.cameras[s].calibration.theta_max, max_outer_theta + 0.01)
                << "Post-SLAM polish must keep theta_max above observed outer rays on lens " << s;
        }
        size_t projected = 0;
        for (const auto& [s, dir_s] : outer_ring_rays) {
            Eigen::Vector2d uv;
            if (refined_cam.projectSensor(s, dir_s * 3.0, uv, false))
                ++projected;
        }
        EXPECT_EQ(projected, outer_ring_rays.size());
        if (out_rig)
            *out_rig = est_rig;
    };

    // Case 1: Square circular fisheye (2000x2000 -> 1000x1000) with outer-rim observations up to r = 992 px.
    // Polished theta_max must cover every observed ray while staying bounded near the image circle (not 2.02).
    {
        SCOPED_TRACE("Case 1: square circular fisheye");
        rig::RigFrontendOptions sq_rig;
        run_polish_case(2000, 2000, 1000, 1000, 600.0, 596.0, 992.0, 970.0, false, 1.90, &sq_rig);
        EXPECT_LT(sq_rig.cameras[0].calibration.theta_max, 1.95);
        EXPECT_LT(sq_rig.cameras[1].calibration.theta_max, 1.95);
    }

    // Case 2: Non-square sensor (2400x1800 -> 1200x900) where valid observations reach r = 1040 px,
    // strictly exceeding 0.50 * min(w, h) = 900 px so the observed-radius expansion branch is required.
    {
        SCOPED_TRACE("Case 2: non-square wide sensor");
        run_polish_case(2400, 1800, 1200, 900, 620.0, 616.0, 1040.0, 960.0, false, 1.92);
    }

    // Case 3: Factory-calibrated priors preserving wide-FOV coverage without shrinking below observed rays.
    {
        SCOPED_TRACE("Case 3: factory-calibrated priors");
        run_polish_case(2000, 2000, 1000, 1000, 580.0, 580.0, 990.0, 965.0, true, 1.95);
    }
}

TEST(RigSelfCalibration, MetricPolishRecoversZBaselineAndStaysBoundedUnderNoise) {
    auto make_osmo_rig = [](const Eigen::Vector3d& t10) {
        constexpr int kNatW = 1920;
        constexpr int kNatH = 1920;
        constexpr int kWorkW = 960;
        constexpr int kWorkH = 960;
        const double sx = double(kWorkW) / double(kNatW);
        const double sy = double(kWorkH) / double(kNatH);
        const double ox = 0.5 * sx - 0.5;
        const double oy = 0.5 * sy - 0.5;

        rig::RigFrontendOptions rig_opts;
        for (unsigned s = 0; s < 2; ++s) {
            auto& c = rig_opts.cameras[s];
            c.video_stream_index = int(s);
            c.calibration.model = rig::LensModel::ThetaPolynomial5Tangential;
            c.calibration.width = kNatW;
            c.calibration.height = kNatH;
            c.calibration.camera_matrix << 600.0, 0.0, 960.0, 0.0, 600.0, 960.0, 0.0, 0.0, 1.0;
            c.calibration.theta_polynomial5 = {-0.015, 0.002, 0.0, 0.0, 0.0};
            c.calibration.theta_tangential = {0.0004, -0.0003};
            c.calibration.theta_max = 1.85;
            c.calibration.provenance = "dji_osmo_factory";
            c.image = {sx, sy, ox, oy, kWorkW, kWorkH};
            c.inverse_branch = rig::InverseBranch::RejectAmbiguous;
            c.provenance = (s == 0) ? "dji_osmo#native_refine_master" : "dji_osmo#native_refine_slave";
        }
        rig_opts.cameras[0].R_sr = Eigen::Matrix3d::Identity();
        rig_opts.cameras[0].t_sr = Eigen::Vector3d::Zero();
        const Eigen::Matrix3d Ry_pi = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
        rig_opts.cameras[1].R_sr = orthonormalizeSO3(Ry_pi * expSO3(Eigen::Vector3d(0.004, -0.003, 0.005)));
        rig_opts.cameras[1].t_sr = t10;
        return rig_opts;
    };

    auto build_map = [](SlamMap& map, const rig::RigFrontendOptions& gt_rig, const bool metric_map,
                        const double noise_sigma_px, const double min_rad, const double max_rad,
                        size_t* out_cross_lms = nullptr) {
        constexpr int kPoses = 20;
        std::vector<std::shared_ptr<Keyframe>> kfs;
        for (int i = 0; i < kPoses; ++i) {
            const double s = double(i) / double(kPoses - 1);
            const Eigen::Vector3d C(0.45 * std::sin(2.5 * s), 0.20 * std::sin(3.5 * s), 6.0 * s);
            const Eigen::Matrix3d R =
                expSO3(Eigen::Vector3d(0.06 * std::sin(2.0 * s), 0.25 * std::sin(1.8 * s), 0.05));
            auto kf = std::make_shared<Keyframe>();
            kf->pose_cw = SE3{R, -(R * C)};
            if (metric_map)
                kf->map_units_per_meter = 1.0;
            kfs.push_back(map.addKeyframe(kf));
        }

        std::mt19937 rng(20261227);
        std::normal_distribution<double> px_noise(0.0, noise_sigma_px);
        size_t cross_lms = 0;

        for (int p = 0; p < 520; ++p) {
            const double u = double(p);
            const double ang = 2.0 * std::numbers::pi * std::fmod(u * 0.61803398875, 1.0);
            const double rad = min_rad + (max_rad - min_rad) * std::fmod(u * 0.38196601125 + 0.13, 1.0);
            const double z = -1.2 + 8.4 * std::fmod(u * 0.75487766625 + 0.29, 1.0);
            const Eigen::Vector3d X(rad * std::cos(ang), rad * std::sin(ang), z);

            struct ObsCand {
                size_t kf_i = 0;
                unsigned sensor = 0;
                Eigen::Vector2d uv = Eigen::Vector2d::Zero();
                Eigen::Vector3d dir_s = Eigen::Vector3d::UnitZ();
            };
            std::vector<ObsCand> cands;
            bool seen0 = false, seen1 = false;
            for (size_t i = 0; i < kfs.size(); ++i) {
                const Eigen::Vector3d p_rig = kfs[i]->pose_cw * X;
                for (unsigned s = 0; s < 2; ++s) {
                    const Eigen::Vector3d p_s = gt_rig.cameras[s].R_sr * p_rig + gt_rig.cameras[s].t_sr;
                    const Eigen::Vector3d dir_s = p_s.normalized();
                    const auto uv = rig::project(gt_rig.cameras[s].calibration, dir_s, gt_rig.cameras[s].image, true);
                    if (!uv)
                        continue;
                    const Eigen::Vector2d noise =
                        noise_sigma_px > 0.0 ? Eigen::Vector2d(px_noise(rng), px_noise(rng)) : Eigen::Vector2d::Zero();
                    cands.push_back({i, s, *uv + noise, dir_s});
                    if (s == 0)
                        seen0 = true;
                    else
                        seen1 = true;
                }
            }
            if (cands.size() < 4)
                continue;
            if (seen0 && seen1)
                ++cross_lms;

            auto lm = map.createLandmark(X, kfs[cands[0].kf_i]->id, {0.5f, 0.5f, 0.5f});
            for (const auto& c : cands) {
                auto& kf = kfs[c.kf_i];
                const uint32_t oi = uint32_t(kf->observations.size());
                Observation obs;
                obs.sensor = c.sensor;
                obs.pixel = c.uv;
                obs.rig_origin = Eigen::Vector3d::Zero();
                obs.rig_dir = (gt_rig.cameras[c.sensor].R_sr.transpose() * c.dir_s).normalized();
                kf->observations.push_back(obs);
                kf->landmark_ids.push_back(0);
                map.addObservation(kf->id, oi, lm->id);
            }
        }
        if (out_cross_lms)
            *out_cross_lms = cross_lms;
    };

    // 1. Metric map + fixed factory intrinsics recovers synthetic 3 cm Z-axis lens separation from t_10 = 0.
    {
        SCOPED_TRACE("Metric recovery of 3 cm Z-axis separation");
        const auto gt_rig = make_osmo_rig(Eigen::Vector3d(0.0, 0.0, -0.030));
        size_t cross_lms = 0;
        SlamMap map;
        build_map(map, gt_rig, /*metric_map=*/true, /*noise_sigma_px=*/0.12, 1.3, 4.2, &cross_lms);
        ASSERT_GT(cross_lms, 40u);

        rig::RigFrontendOptions est_rig = gt_rig;
        est_rig.cameras[1].R_sr =
            orthonormalizeSO3(expSO3(Eigen::Vector3d(0.003, -0.002, 0.004)) * gt_rig.cameras[1].R_sr);
        est_rig.cameras[1].t_sr.setZero();

        RigSelfCalibrationReport report;
        report.baseline_zeroed = true;
        const bool ok = refineRigCalibrationFromSlamMap(
            map, est_rig, /*optimize_intrinsics=*/false, &report, {}, /*factory_calibrated_priors=*/false);
        ASSERT_TRUE(ok);
        EXPECT_NEAR(est_rig.cameras[1].t_sr.z(), -0.030, 0.004);
        EXPECT_LT(std::abs(est_rig.cameras[1].t_sr.x()), 0.004);
        EXPECT_LT(std::abs(est_rig.cameras[1].t_sr.y()), 0.004);
        EXPECT_LE(est_rig.cameras[1].t_sr.norm(), 0.08 + 1e-6);
        EXPECT_FALSE(report.baseline_zeroed);
        EXPECT_NEAR(report.extrinsic_baseline_norm, est_rig.cameras[1].t_sr.norm(), 1e-6);
        EXPECT_EQ(est_rig.cameras[0].calibration.camera_matrix, gt_rig.cameras[0].calibration.camera_matrix);
        EXPECT_EQ(est_rig.cameras[1].calibration.camera_matrix, gt_rig.cameras[1].calibration.camera_matrix);
    }

    // 2. Heavy noise on a zero-baseline metric map and extreme synthetic separation stay bounded <= 0.08 m.
    {
        SCOPED_TRACE("Bounded t_10 under noise and extreme synthetic baseline");
        const auto noisy_gt = make_osmo_rig(Eigen::Vector3d::Zero());
        SlamMap noisy_map;
        build_map(noisy_map, noisy_gt, /*metric_map=*/true, /*noise_sigma_px=*/1.2, 3.0, 9.0);
        rig::RigFrontendOptions est_noisy = noisy_gt;
        (void)refineRigCalibrationFromSlamMap(
            noisy_map, est_noisy, /*optimize_intrinsics=*/false, nullptr, {}, /*factory_calibrated_priors=*/false);
        EXPECT_LE(est_noisy.cameras[1].t_sr.norm(), 0.08 + 1e-6);

        // Direct BA check: even observations from an unphysical 0.25 m offset cannot exceed the 0.08 m bound.
        const auto extreme_gt = make_osmo_rig(Eigen::Vector3d(0.0, 0.0, -0.25));
        SelfCalibProblem prob;
        prob.cameras = extreme_gt.cameras;
        prob.cameras[1].t_sr.setZero();
        for (int i = 0; i < 14; ++i) {
            const double s = double(i) / 13.0;
            const Eigen::Vector3d C(0.4 * std::sin(2.5 * s), 0.2 * std::cos(2.0 * s), 4.5 * s);
            const Eigen::Matrix3d R = expSO3(Eigen::Vector3d(0.05 * std::sin(2.0 * s), 0.20 * s, 0.04));
            prob.poses_rw.push_back(SE3{R, -(R * C)});
        }
        for (int p = 0; p < 220; ++p) {
            const double u = double(p);
            const double ang = 2.0 * std::numbers::pi * std::fmod(u * 0.61803398875, 1.0);
            const double rad = 1.6 + 2.5 * std::fmod(u * 0.38196601125 + 0.17, 1.0);
            const double z = -0.5 + 5.5 * std::fmod(u * 0.75487766625 + 0.23, 1.0);
            const Eigen::Vector3d X(rad * std::cos(ang), rad * std::sin(ang), z);
            std::vector<SelfCalibObservation> pobs;
            for (size_t i = 0; i < prob.poses_rw.size(); ++i) {
                const Eigen::Vector3d p_rig = prob.poses_rw[i] * X;
                for (unsigned s = 0; s < 2; ++s) {
                    const Eigen::Vector3d p_s = extreme_gt.cameras[s].R_sr * p_rig + extreme_gt.cameras[s].t_sr;
                    const auto uv = rig::project(extreme_gt.cameras[s].calibration, p_s.normalized(),
                                                 extreme_gt.cameras[s].image, true);
                    if (uv)
                        pobs.push_back({int(i), -1, s, *uv, 1.0});
                }
            }
            if (pobs.size() < 4)
                continue;
            const int pid = int(prob.points_w.size());
            prob.points_w.push_back(X);
            for (auto& o : pobs) {
                o.point_index = pid;
                prob.observations.push_back(o);
            }
        }
        SelfCalibBaOptions ba_opts;
        ba_opts.optimize_intrinsics = false;
        ba_opts.optimize_extrinsics = true;
        ba_opts.fix_extrinsic_translation = false;
        ba_opts.use_extrinsic_trans_prior = true;
        ba_opts.extrinsic_trans_prior = Eigen::Vector3d::Zero();
        ba_opts.extrinsic_trans_prior_sigma = Eigen::Vector3d(0.005, 0.005, 0.020);
        ba_opts.max_extrinsic_trans_norm = 0.08;
        ba_opts.max_iterations = 35;
        (void)optimizeRigSelfCalibrationBA(prob, ba_opts);
        EXPECT_LE(prob.cameras[1].t_sr.norm(), 0.08 + 1e-6);
        EXPECT_LT(prob.cameras[1].t_sr.z(), -0.05);
    }

    // 3. Non-metric maps, factory-calibrated priors, and explicit fixed-rig files keep t_10 locked.
    {
        SCOPED_TRACE("Translation locks preserved when non-metric or explicitly calibrated");
        const auto gt_rig = make_osmo_rig(Eigen::Vector3d(0.0, 0.0, -0.030));
        SlamMap non_metric_map;
        build_map(non_metric_map, gt_rig, /*metric_map=*/false, /*noise_sigma_px=*/0.1, 1.5, 4.5);
        rig::RigFrontendOptions est_non_metric = gt_rig;
        est_non_metric.cameras[1].t_sr.setZero();
        (void)refineRigCalibrationFromSlamMap(
            non_metric_map, est_non_metric, /*optimize_intrinsics=*/false, nullptr, {}, false);
        EXPECT_LT(est_non_metric.cameras[1].t_sr.norm(), 1e-9);

        SlamMap metric_map;
        build_map(metric_map, gt_rig, /*metric_map=*/true, /*noise_sigma_px=*/0.1, 1.8, 4.5);
        const Eigen::Vector3d locked_t(0.0, 0.0, -0.040);

        rig::RigFrontendOptions est_factory = gt_rig;
        est_factory.cameras[1].t_sr = locked_t;
        (void)refineRigCalibrationFromSlamMap(
            metric_map, est_factory, /*optimize_intrinsics=*/false, nullptr, {}, /*factory_calibrated_priors=*/true);
        EXPECT_EQ(est_factory.cameras[1].t_sr, locked_t);

        rig::RigFrontendOptions est_user_rig = gt_rig;
        est_user_rig.cameras[1].t_sr = locked_t;
        est_user_rig.cameras[1].provenance = "user_lens; fixed rig: custom_rig_json";
        (void)refineRigCalibrationFromSlamMap(
            metric_map, est_user_rig, /*optimize_intrinsics=*/false, nullptr, {}, /*factory_calibrated_priors=*/false);
        EXPECT_EQ(est_user_rig.cameras[1].t_sr, locked_t);
    }

    // 4. Fixed-translation extrinsic BA (ext_dim == 3) with nonzero t_10 recovers rotation accurately and preserves t_10.
    {
        SCOPED_TRACE("Fixed-translation extrinsic Jacobian and 3-row Schur blocks with nonzero t_10");
        const Eigen::Vector3d nonzero_t(0.015, -0.010, -0.060);
        const auto gt_rig = make_osmo_rig(nonzero_t);
        SelfCalibProblem prob;
        prob.cameras = gt_rig.cameras;
        prob.cameras[1].R_sr =
            orthonormalizeSO3(expSO3(Eigen::Vector3d(0.012, -0.009, 0.007)) * gt_rig.cameras[1].R_sr);
        prob.cameras[1].t_sr = nonzero_t;
        for (int i = 0; i < 12; ++i) {
            const double s = double(i) / 11.0;
            const Eigen::Vector3d C(0.4 * std::sin(2.5 * s), 0.2 * std::cos(2.0 * s), 4.0 * s);
            const Eigen::Matrix3d R = expSO3(Eigen::Vector3d(0.06 * std::sin(2.0 * s), 0.18 * s, 0.05));
            prob.poses_rw.push_back(SE3{R, -(R * C)});
        }
        for (int p = 0; p < 240; ++p) {
            const double u = double(p);
            const double ang = 2.0 * std::numbers::pi * std::fmod(u * 0.61803398875, 1.0);
            const double rad = 1.2 + 2.2 * std::fmod(u * 0.38196601125 + 0.17, 1.0);
            const double z = -0.5 + 5.0 * std::fmod(u * 0.75487766625 + 0.23, 1.0);
            const Eigen::Vector3d X(rad * std::cos(ang), rad * std::sin(ang), z);
            std::vector<SelfCalibObservation> pobs;
            for (size_t i = 0; i < prob.poses_rw.size(); ++i) {
                const Eigen::Vector3d p_rig = prob.poses_rw[i] * X;
                for (unsigned s = 0; s < 2; ++s) {
                    const Eigen::Vector3d p_s = gt_rig.cameras[s].R_sr * p_rig + gt_rig.cameras[s].t_sr;
                    const auto uv = rig::project(gt_rig.cameras[s].calibration, p_s.normalized(),
                                                 gt_rig.cameras[s].image, true);
                    if (uv)
                        pobs.push_back({int(i), -1, s, *uv, 1.0});
                }
            }
            if (pobs.size() < 4)
                continue;
            const int pid = int(prob.points_w.size());
            prob.points_w.push_back(X);
            for (auto& o : pobs) {
                o.point_index = pid;
                prob.observations.push_back(o);
            }
        }
        SelfCalibBaOptions ba_opts;
        ba_opts.optimize_intrinsics = false;
        ba_opts.optimize_extrinsics = true;
        ba_opts.fix_extrinsic_translation = true;
        ba_opts.optimize_poses = true;
        ba_opts.optimize_points = true;
        ba_opts.max_iterations = 25;
        const auto res = optimizeRigSelfCalibrationBA(prob, ba_opts);
        EXPECT_TRUE(res.converged || res.final_rmse_px < 1e-4);
        EXPECT_LT(res.final_rmse_px, 1e-4);
        EXPECT_EQ(prob.cameras[1].t_sr, nonzero_t);
        const Eigen::Matrix3d dR = prob.cameras[1].R_sr * gt_rig.cameras[1].R_sr.transpose();
        const double rot_err_rad = std::acos(std::clamp((dR.trace() - 1.0) * 0.5, -1.0, 1.0));
        EXPECT_LT(rot_err_rad, 1e-4);
    }

    // 5. Opposing dual-fisheye metric polish enforces physical back-to-back half-space (c1_in_c0.z <= 0)
    //    even when initialized from an inverted baseline (+4.7 cm) or corrupted observations.
    {
        SCOPED_TRACE("Opposing dual-fisheye half-space prevents inverted Z baseline");
        const auto gt_rig = make_osmo_rig(Eigen::Vector3d(0.0, 0.0, -0.025));
        SlamMap map;
        build_map(map, gt_rig, /*metric_map=*/true, /*noise_sigma_px=*/0.12, 1.3, 4.2);

        rig::RigFrontendOptions inverted_rig = gt_rig;
        inverted_rig.cameras[1].t_sr = Eigen::Vector3d(0.002, -0.001, +0.047);
        const bool ok = refineRigCalibrationFromSlamMap(
            map, inverted_rig, /*optimize_intrinsics=*/false, nullptr, {}, /*factory_calibrated_priors=*/false);
        ASSERT_TRUE(ok);
        const Eigen::Vector3d c1_in_c0 = -(inverted_rig.cameras[1].R_sr.transpose() * inverted_rig.cameras[1].t_sr);
        EXPECT_LE(c1_in_c0.z(), 1e-6);
        EXPECT_NEAR(c1_in_c0.z(), -0.025, 0.005);
        EXPECT_LE(std::abs(c1_in_c0.x()), 0.015 + 1e-6);
        EXPECT_LE(std::abs(c1_in_c0.y()), 0.015 + 1e-6);
    }
}

TEST(SubmapMerge, HeterogeneousRemapAndUnificationKeepObservationSensorsInSync) {
    auto make_auto_pinhole = [](double f) {
        Calibration cal;
        cal.model = Calibration::Model::Pinhole;
        cal.width = 1280;
        cal.height = 720;
        cal.fx = f;
        cal.fy = f;
        cal.cx = 640.0;
        cal.cy = 360.0;
        cal.source = "Automatic pinhole (approx 60 deg HFOV)";
        return cal;
    };

    std::vector<Eigen::Vector3d> pts;
    pts.reserve(120);
    for (int i = 0; i < 120; ++i) {
        const double u = double(i);
        pts.emplace_back(
            -1.8 + 4.4 * std::fmod(u * 0.61803398875, 1.0),
            -1.1 + 2.2 * std::fmod(u * 0.38196601125 + 0.13, 1.0),
            3.6 + 3.2 * std::fmod(u * 0.75487766625 + 0.27, 1.0));
    }
    const auto descs = makeDistinctDescriptors(pts.size(), 9191);

    auto make_pose = [](double x, double yaw) {
        const Eigen::Matrix3d R = expSO3(Eigen::Vector3d(0.0, yaw, 0.0));
        return SE3{R, -(R * Eigen::Vector3d(x, 0.0, 0.0))};
    };
    const std::vector<SE3> poses_a = {
        make_pose(0.0, 0.0),
        make_pose(0.35, -0.02),
        make_pose(0.70, -0.04),
        make_pose(1.05, -0.06),
    };
    const std::vector<SE3> poses_b = {
        make_pose(0.35, -0.02),
        make_pose(0.70, -0.04),
        make_pose(1.05, -0.06),
        make_pose(1.40, -0.08),
    };

    // Case 1: Heterogeneous auto-pinhole cameras (fx=640 vs fx=1040, >8% spread -> distinct camera indices).
    // Verify remapped keyframes keep obs.sensor == kf->mono_camera_index and trajectory anchors keep sensor == new_cam.
    {
        const CameraModel cam0 = CameraModel::fromMono(make_auto_pinhole(640.0));
        const CameraModel cam1 = CameraModel::fromMono(make_auto_pinhole(1040.0));
        auto sub0 = buildSyntheticSubmap(0, cam0, poses_a, pts, descs, Sim3{}, 0.05, 6101);
        auto sub1 = buildSyntheticSubmap(1, cam1, poses_b, pts, descs, Sim3{}, 0.05, 6102);

        // Attach a synthetic non-KF trajectory anchor on sub1 with initial local sensor 0.
        ASSERT_FALSE(sub1.map->trajectory.empty());
        ASSERT_FALSE(sub1.map->landmarks.empty());
        const uint32_t sample_lm_id = sub1.map->landmarks.begin()->first;
        sub1.map->trajectory.back().anchors.push_back(
            TrackedPoseAnchor{sample_lm_id, 640.0f, 360.0f, 1.0f, 0u});

        std::vector<TrackedSubmap> submaps;
        submaps.push_back(std::move(sub0));
        submaps.push_back(std::move(sub1));

        SlamMap merged_map;
        CameraModel merged_cam = cam0;
        SubmapMergeOptions mopts;
        mopts.fix_scale = true;
        mopts.min_inliers = 12;
        mopts.run_global_ba = true;
        mopts.global_ba_budget_seconds = 10.0;

        const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
        ASSERT_EQ(report.submaps_merged, 2u);
        ASSERT_EQ(merged_cam.monoCameraCount(), 2u);

        size_t sub1_kfs = 0;
        std::vector<double> sub1_reproj;
        for (const uint32_t kid : merged_map.keyframe_order) {
            const auto kf = merged_map.getKeyframe(kid);
            ASSERT_NE(kf, nullptr);
            for (const auto& obs : kf->observations) {
                EXPECT_EQ(obs.sensor, unsigned(kf->mono_camera_index));
            }
            if (kf->clip_id == 1) {
                ++sub1_kfs;
                EXPECT_EQ(kf->mono_camera_index, 1u);
                for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
                    const uint32_t lid = kf->landmark_ids[oi];
                    if (lid == 0)
                        continue;
                    if (const auto lm = merged_map.getLandmark(lid)) {
                        Eigen::Vector2d uv;
                        if (merged_cam.projectRig(kf->observations[oi].sensor, kf->pose_cw * lm->position, uv, false))
                            sub1_reproj.push_back((uv - kf->observations[oi].pixel).norm());
                    }
                }
            }
        }
        EXPECT_EQ(sub1_kfs, poses_b.size());
        ASSERT_GT(sub1_reproj.size(), 40u);
        std::nth_element(sub1_reproj.begin(), sub1_reproj.begin() + sub1_reproj.size() / 2, sub1_reproj.end());
        EXPECT_LT(sub1_reproj[sub1_reproj.size() / 2], 2.0);

        size_t sub1_anchors = 0;
        for (const auto& rec : merged_map.trajectory) {
            if (rec.clip_id == 1) {
                EXPECT_EQ(rec.mono_camera_index, 1u);
                for (const auto& a : rec.anchors) {
                    EXPECT_EQ(a.sensor, 1u);
                    ++sub1_anchors;
                }
            }
        }
        EXPECT_GT(sub1_anchors, 0u);
    }

    // Case 2: Homogeneous auto-pinhole cameras (fx=790 vs fx=815, <=8% spread -> unified to camera 0).
    // Verify unification resets mono_camera_index, obs.sensor, and trajectory anchor sensors to 0.
    {
        const CameraModel cam0 = CameraModel::fromMono(make_auto_pinhole(790.0));
        const CameraModel cam1 = CameraModel::fromMono(make_auto_pinhole(815.0));
        auto sub0 = buildSyntheticSubmap(0, cam0, poses_a, pts, descs, Sim3{}, 0.05, 6201);
        auto sub1 = buildSyntheticSubmap(1, cam1, poses_b, pts, descs, Sim3{}, 0.05, 6202);
        ASSERT_FALSE(sub1.map->trajectory.empty());
        ASSERT_FALSE(sub1.map->landmarks.empty());
        sub1.map->trajectory.back().anchors.push_back(
            TrackedPoseAnchor{sub1.map->landmarks.begin()->first, 640.0f, 360.0f, 1.0f, 0u});

        std::vector<TrackedSubmap> submaps;
        submaps.push_back(std::move(sub0));
        submaps.push_back(std::move(sub1));

        SlamMap merged_map;
        CameraModel merged_cam = cam0;
        SubmapMergeOptions mopts;
        mopts.fix_scale = true;
        mopts.min_inliers = 12;
        mopts.run_global_ba = true;
        mopts.global_ba_budget_seconds = 10.0;

        const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
        ASSERT_EQ(report.submaps_merged, 2u);
        ASSERT_EQ(merged_cam.monoCameraCount(), 1u);
        for (const uint32_t kid : merged_map.keyframe_order) {
            const auto kf = merged_map.getKeyframe(kid);
            ASSERT_NE(kf, nullptr);
            EXPECT_EQ(kf->mono_camera_index, 0u);
            for (const auto& obs : kf->observations)
                EXPECT_EQ(obs.sensor, 0u);
        }
        for (const auto& rec : merged_map.trajectory) {
            EXPECT_EQ(rec.mono_camera_index, 0u);
            for (const auto& a : rec.anchors)
                EXPECT_EQ(a.sensor, 0u);
        }
    }
}

TEST(NativeSlamEngine, FinishPreservesHeterogeneousMonoKeyframesWithStaleObsSensor) {
    Calibration cal0;
    cal0.model = Calibration::Model::Pinhole;
    cal0.width = 1280;
    cal0.height = 720;
    cal0.fx = 500.0;
    cal0.fy = 500.0;
    cal0.cx = 640.0;
    cal0.cy = 360.0;

    Calibration cal1 = cal0;
    cal1.fx = 1200.0;
    cal1.fy = 1200.0;

    CameraModel cam = CameraModel::fromMono(cal0);
    const uint8_t cam1_idx = cam.addMonoCalibration(cal1);
    ASSERT_EQ(cam1_idx, 1u);

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.final_global_ba_budget_seconds = 5.0;

    SlamEngine engine(cam, cfg, std::stop_token{});
    auto& map = engine.map();

    std::vector<Eigen::Vector3d> pts;
    pts.reserve(80);
    for (int i = 0; i < 80; ++i) {
        const double u = double(i);
        pts.emplace_back(
            -1.4 + 3.6 * std::fmod(u * 0.61803398875, 1.0),
            -0.9 + 1.8 * std::fmod(u * 0.38196601125 + 0.11, 1.0),
            4.5 + 2.5 * std::fmod(u * 0.75487766625 + 0.23, 1.0));
    }
    const auto descs = makeDistinctDescriptors(pts.size(), 9393);

    std::vector<std::shared_ptr<Keyframe>> kfs;
    for (int k = 0; k < 7; ++k) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k);
        kf->timestamp = double(k) * 0.5;
        kf->mono_camera_index = (k < 5) ? 0u : cam1_idx;
        const Eigen::Vector3d c(0.35 * double(k), 0.0, 0.0);
        kf->pose_cw = SE3{Eigen::Matrix3d::Identity(), -c};
        kfs.push_back(map.addKeyframe(kf));
    }

    for (size_t pi = 0; pi < pts.size(); ++pi) {
        std::shared_ptr<Landmark> lm;
        for (size_t k = 0; k < kfs.size(); ++k) {
            auto& kf = kfs[k];
            const unsigned cam_s = unsigned(kf->mono_camera_index);
            Eigen::Vector2d uv;
            if (!cam.projectRig(cam_s, kf->pose_cw * pts[pi], uv, true))
                continue;
            const auto bearing = cam.unprojectSensor(cam_s, uv);
            if (!bearing)
                continue;
            if (!lm)
                lm = map.createLandmark(pts[pi], kf->id, {0.5f, 0.5f, 0.5f});
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *bearing;
            obs.rig_origin = Eigen::Vector3d::Zero();
            obs.rig_dir = *bearing;
            // Deliberately keep obs.sensor = 0 on cam 1 keyframes to verify Stage 4 uses mono_camera_index.
            obs.sensor = 0u;
            const uint32_t oi = uint32_t(kf->observations.size());
            kf->observations.push_back(obs);
            kf->descriptors.insert(kf->descriptors.end(), descs[pi].begin(), descs[pi].end());
            kf->landmark_ids.push_back(0);
            map.addObservation(kf->id, oi, lm->id);
        }
        if (lm)
            map.updateLandmarkGeometry(*lm);
    }
    for (const auto& kf : kfs) {
        kf->grids[0].build(kf->observations, 0u, 1280, 720);
        map.updateCovisibility(kf->id);
    }

    (void)engine.finish();
    EXPECT_EQ(map.numKeyframes(), 7u);
    for (int k = 0; k < 7; ++k) {
        const auto kf = map.getKeyframe(kfs[size_t(k)]->id);
        ASSERT_NE(kf, nullptr);
        const Eigen::Vector3d expected_c(0.35 * double(k), 0.0, 0.0);
        EXPECT_LT((kf->pose_cw.center() - expected_c).norm(), 0.05)
            << "Keyframe " << k << " drifted due to wrong mono camera sensor index";
    }
}

TEST(NativeSlamEngine, FinishNarrowConeGateRejectsAliasAndAcceptsModerateDriftLoop) {
    // Catches missing or overly aggressive 3D bearing-cone gating on deferred rig loop seeds:
    // a 35-deg narrow-cone symmetry alias must be rejected, while a genuine narrow-cone loop
    // with 13-deg yaw drift (below the 18-deg threshold) must still close cleanly.
    rig::RigFrontendOptions rig_opts;
    for (unsigned s = 0; s < 2; ++s) {
        auto& c = rig_opts.cameras[s];
        c.video_stream_index = int(s);
        c.calibration.model = rig::LensModel::ThetaPolynomial4;
        c.calibration.width = 2000;
        c.calibration.height = 2000;
        c.calibration.camera_matrix << 580.0, 0.0, 1000.0, 0.0, 580.0, 1000.0, 0.0, 0.0, 1.0;
        c.calibration.theta_polynomial = {-0.02, 0.003, 0.0, 0.0};
        c.calibration.theta_max = 1.90;
        c.calibration.provenance = "synthetic";
        c.image = {0.5, 0.5, -0.25, -0.25, 1000, 1000};
        c.inverse_branch = rig::InverseBranch::RejectAmbiguous;
        c.provenance = "synthetic";
    }
    rig_opts.cameras[0].R_sr = Eigen::Matrix3d::Identity();
    rig_opts.cameras[0].t_sr = Eigen::Vector3d::Zero();
    rig_opts.cameras[1].R_sr = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
    rig_opts.cameras[1].t_sr = Eigen::Vector3d::Zero();
    const CameraModel cam = CameraModel::fromRig(rig_opts);

    auto run_narrow_cone_case = [&](double yaw_warp_deg, bool expect_loop_closed) {
        EngineConfig cfg;
        cfg.enable_loop_closure = true;
        cfg.final_global_ba_budget_seconds = 10.0;

        SlamEngine engine(cam, cfg, std::stop_token{});
        auto& map = engine.map();

        constexpr int kKfs = 14;
        const double yaw_rad = yaw_warp_deg * (std::numbers::pi / 180.0);
        std::vector<SE3> init_poses(kKfs);
        std::vector<std::shared_ptr<Keyframe>> kfs;
        for (int k = 0; k < kKfs; ++k) {
            const double t = double(k) / double(kKfs - 1);
            const double phi = 2.0 * std::numbers::pi * t;
            const Eigen::Vector3d c(1.2 * (1.0 - std::cos(phi)) + 0.25 * t, 0.0, 1.2 * std::sin(phi));
            const Eigen::Matrix3d R_cw = expSO3(Eigen::Vector3d(0.0, -yaw_rad * t, 0.0));
            init_poses[size_t(k)] = SE3{R_cw, -(R_cw * c)};
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = uint64_t(k);
            kf->timestamp = double(k) * 0.5;
            kf->pose_cw = init_poses[size_t(k)];
            kfs.push_back(map.addKeyframe(kf));
        }
        for (int k = 1; k < kKfs; ++k) {
            kfs[size_t(k)]->spanning_parent = kfs[size_t(k - 1)]->id;
            kfs[size_t(k - 1)]->spanning_children.insert(kfs[size_t(k)]->id);
            kfs[size_t(k)]->spanning_root = kfs[0]->id;
        }
        kfs[0]->spanning_root = kfs[0]->id;

        constexpr size_t kSegBgPts = 28;
        constexpr size_t kTotalBgPts = size_t(kKfs - 1) * kSegBgPts;
        constexpr size_t kPatchPts = 42;
        const auto all_descs = makeDistinctDescriptors(kTotalBgPts + kPatchPts, 9595);

        auto add_obs_to_kf = [&](std::shared_ptr<Keyframe>& kf, const Eigen::Vector3d& X,
                                 const QuantizedDesc& desc, uint32_t lm_id) -> bool {
            const Eigen::Vector3d p_rig = kf->pose_cw * X;
            for (unsigned s = 0; s < 2; ++s) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(s, p_rig, uv, true, 12.0))
                    continue;
                const auto b_s = cam.unprojectSensor(s, uv);
                if (!b_s)
                    continue;
                Observation obs;
                obs.sensor = s;
                obs.pixel = uv;
                obs.bearing_sensor = *b_s;
                obs.rig_origin = cam.sensorOriginInRig(s);
                obs.rig_dir = (cam.R_sr(s).transpose() * (*b_s)).normalized();
                const uint32_t oi = uint32_t(kf->observations.size());
                kf->observations.push_back(obs);
                kf->descriptors.insert(kf->descriptors.end(), desc.begin(), desc.end());
                kf->landmark_ids.push_back(0);
                map.addObservation(kf->id, oi, lm_id);
                return true;
            }
            return false;
        };

        // Local sliding-window 360-degree background landmarks stabilizing consecutive keyframes.
        size_t desc_idx = 0;
        for (int seg = 0; seg < kKfs - 1; ++seg) {
            const Eigen::Vector3d c_mid =
                0.5 * (init_poses[size_t(seg)].center() + init_poses[size_t(seg + 1)].center());
            for (size_t i = 0; i < kSegBgPts; ++i, ++desc_idx) {
                const double u = double(desc_idx);
                const double az = 2.0 * std::numbers::pi * std::fmod(u * 0.61803398875, 1.0);
                const double el = -0.5 + 1.0 * std::fmod(u * 0.38196601125 + 0.11, 1.0);
                const double r = 4.0 + 2.0 * std::fmod(u * 0.75487766625 + 0.23, 1.0);
                const Eigen::Vector3d X = c_mid + Eigen::Vector3d(r * std::cos(el) * std::cos(az),
                                                                  r * std::sin(el),
                                                                  r * std::cos(el) * std::sin(az));
                auto lm = map.createLandmark(X, kfs[size_t(seg)]->id, {0.5f, 0.5f, 0.5f});
                size_t seen = 0;
                const int k_lo = std::max(0, seg - 1);
                const int k_hi = std::min(kKfs - 1, seg + 2);
                for (int k = k_lo; k <= k_hi; ++k) {
                    if (add_obs_to_kf(kfs[size_t(k)], X, all_descs[desc_idx], lm->id))
                        ++seen;
                }
                if (seen >= 2)
                    map.updateLandmarkGeometry(*lm);
                else
                    map.eraseLandmark(lm->id);
            }
        }

        // Narrow-cone forward patch (~26 deg half-angle -> rbar ~0.95 > 0.88) seen ahead of KF 0
        // and ahead of KF 13, inducing a yaw_warp_deg Sim(3) candidate between KF 13 and KF 0.
        for (size_t j = 0; j < kPatchPts; ++j) {
            const double u = double(j);
            const double lx = -1.90 + 3.80 * std::fmod(u * 0.61803398875, 1.0);
            const double ly = -1.60 + 3.20 * std::fmod(u * 0.38196601125 + 0.17, 1.0);
            const double lz = 3.8 + 0.6 * std::fmod(u * 0.75487766625 + 0.29, 1.0);
            const Eigen::Vector3d p_local(lx, ly, lz);

            const Eigen::Vector3d X_a = init_poses[0].inverse() * p_local;
            const Eigen::Vector3d X_b = init_poses[size_t(kKfs - 1)].inverse() * p_local;
            const auto& desc = all_descs[kTotalBgPts + j];

            auto lm_a = map.createLandmark(X_a, kfs[0]->id, {0.5f, 0.5f, 0.5f});
            for (int k = 0; k < 3; ++k)
                add_obs_to_kf(kfs[size_t(k)], X_a, desc, lm_a->id);
            map.updateLandmarkGeometry(*lm_a);

            auto lm_b = map.createLandmark(X_b, kfs[size_t(kKfs - 1)]->id, {0.5f, 0.5f, 0.5f});
            for (int k = kKfs - 3; k < kKfs; ++k)
                add_obs_to_kf(kfs[size_t(k)], X_b, desc, lm_b->id);
            map.updateLandmarkGeometry(*lm_b);
        }

        for (auto& kf : kfs) {
            for (unsigned s = 0; s < 2; ++s)
                kf->grids[s].build(kf->observations, s, 1000, 1000);
            map.updateCovisibility(kf->id);
        }

        (void)engine.finish();

        const auto kf_end = map.getKeyframe(kfs[size_t(kKfs - 1)]->id);
        ASSERT_NE(kf_end, nullptr);
        if (expect_loop_closed) {
            EXPECT_GE(engine.loopClosures(), 1u);
            const double rot_to_kf0_deg =
                logSO3(kf_end->pose_cw.R * init_poses[0].R.transpose()).norm() * (180.0 / std::numbers::pi);
            EXPECT_LT(rot_to_kf0_deg, 11.0);
        } else {
            EXPECT_EQ(engine.loopClosures(), 0u);
            const double rot_err_deg =
                logSO3(kf_end->pose_cw.R * init_poses[size_t(kKfs - 1)].R.transpose()).norm() *
                (180.0 / std::numbers::pi);
            EXPECT_LT(rot_err_deg, 5.0);
        }
    };

    // Negative case: 35-deg narrow-cone symmetry alias must be rejected without twisting KF 13.
    {
        SCOPED_TRACE("35-deg narrow-cone symmetry alias (reject)");
        run_narrow_cone_case(35.0, /*expect_loop_closed=*/false);
    }
    // Positive case: genuine 13-deg narrow-cone loop drift (< 18 deg) must still close cleanly.
    {
        SCOPED_TRACE("13-deg moderate-drift narrow-cone loop (accept)");
        run_narrow_cone_case(13.0, /*expect_loop_closed=*/true);
    }
}

TEST(NativeSlamEngine, FinishRelaxesScaleTearOnlyOnLowCovisibilitySpanningEdge) {
    // Catches rejecting legitimate monocular scale-drift loops when scale unwinds across a
    // low-covisibility spanning link (shared < 45), while ensuring stiff high-covisibility
    // spanning links (shared >= 45) still reject the same abrupt 24% scale tear.
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 1280;
    cal.height = 720;
    cal.fx = 760.0;
    cal.fy = 760.0;
    cal.cx = 640.0;
    cal.cy = 360.0;
    const CameraModel cam = CameraModel::fromMono(cal);

    auto run_scale_tear_case = [&](size_t bridge_shared_pts, bool expect_loop_closed) {
        EngineConfig cfg;
        cfg.enable_loop_closure = true;
        cfg.final_global_ba_budget_seconds = 10.0;

        SlamEngine engine(cam, cfg, std::stop_token{});
        auto& map = engine.map();

        // 14 keyframes in two stiff multi-view clusters (KFs 0..6 at scale 1.0, KFs 7..13 at
        // scale 1.50) linked across a single spanning bridge KF 6 -> KF 7. Because each cluster is
        // stiffened by internal covisibility edges (w >= 40), closing the loop concentrates ~22-25%
        // scale change (dlog_s ~ 0.20..0.24, between log 1.18 and log 1.30) on the bridge link.
        constexpr int kKfs = 14;
        constexpr int kSplit = 7;
        constexpr double kScaleDrift = 1.50;
        std::vector<SE3> true_poses(kKfs);
        std::vector<SE3> drifted_poses(kKfs);
        std::vector<std::shared_ptr<Keyframe>> kfs;
        for (int k = 0; k < kKfs; ++k) {
            const double t = double(k) / double(kKfs - 1);
            const double phi = 2.0 * std::numbers::pi * t;
            const Eigen::Vector3d c_true(1.2 * std::sin(phi), 0.15 * std::sin(2.0 * phi), 1.0 * (1.0 - std::cos(phi)));
            true_poses[size_t(k)] = SE3{Eigen::Matrix3d::Identity(), -c_true};
            const Eigen::Vector3d c_split = true_poses[kSplit - 1].center();
            const Eigen::Vector3d c_drift =
                (k < kSplit) ? c_true : (c_split + kScaleDrift * (c_true - c_split));
            drifted_poses[size_t(k)] = SE3{Eigen::Matrix3d::Identity(), -c_drift};
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = uint64_t(k);
            kf->timestamp = double(k) * 0.5;
            kf->pose_cw = drifted_poses[size_t(k)];
            kfs.push_back(map.addKeyframe(kf));
        }
        for (int k = 1; k < kKfs; ++k) {
            kfs[size_t(k)]->spanning_parent = kfs[size_t(k - 1)]->id;
            kfs[size_t(k - 1)]->spanning_children.insert(kfs[size_t(k)]->id);
            kfs[size_t(k)]->spanning_root = kfs[0]->id;
        }
        kfs[0]->spanning_root = kfs[0]->id;

        constexpr size_t kClusterPts = 75;
        constexpr size_t kLoopPts = 42;
        const size_t total_descs = 2 * kClusterPts + kClusterPts + kLoopPts;
        const auto descs = makeDistinctDescriptors(total_descs, 9797);

        auto add_mono_obs = [&](std::shared_ptr<Keyframe>& kf, const Eigen::Vector3d& X,
                                const QuantizedDesc& desc, uint32_t lm_id) -> bool {
            Eigen::Vector2d uv;
            if (!cam.projectRig(0u, kf->pose_cw * X, uv, true, 8.0))
                return false;
            const auto b = cam.unprojectSensor(0u, uv);
            if (!b)
                return false;
            Observation obs;
            obs.sensor = 0u;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_origin = Eigen::Vector3d::Zero();
            obs.rig_dir = *b;
            const uint32_t oi = uint32_t(kf->observations.size());
            kf->observations.push_back(obs);
            kf->descriptors.insert(kf->descriptors.end(), desc.begin(), desc.end());
            kf->landmark_ids.push_back(0);
            map.addObservation(kf->id, oi, lm_id);
            return true;
        };

        // Cluster 0 (KFs 0..6, scale 1.0) and Cluster 1 (KFs 7..13, scale 1.50): dense internal
        // multi-view covisibility (w >= 65) keeps each cluster rigid in Sim(3) pose graph.
        size_t di = 0;
        for (int cl = 0; cl < 2; ++cl) {
            const int k_begin = (cl == 0) ? 0 : kSplit;
            const int k_end = (cl == 0) ? kSplit : kKfs;
            const double dscale = (cl == 0) ? 1.0 : kScaleDrift;
            Eigen::Vector3d c_avg = Eigen::Vector3d::Zero();
            for (int k = k_begin; k < k_end; ++k)
                c_avg += drifted_poses[size_t(k)].center();
            c_avg /= double(k_end - k_begin);
            for (size_t i = 0; i < kClusterPts; ++i, ++di) {
                const double u = double(di);
                const Eigen::Vector3d X =
                    c_avg + Eigen::Vector3d((-1.4 + 2.8 * std::fmod(u * 0.61803398875, 1.0)) * dscale,
                                            (-0.8 + 1.6 * std::fmod(u * 0.38196601125 + 0.13, 1.0)) * dscale,
                                            (5.5 + 2.5 * std::fmod(u * 0.75487766625 + 0.27, 1.0)) * dscale);
                auto lm = map.createLandmark(X, kfs[size_t(k_begin)]->id, {0.5f, 0.5f, 0.5f});
                size_t seen = 0;
                for (int k = k_begin; k < k_end; ++k) {
                    if (add_mono_obs(kfs[size_t(k)], X, descs[di], lm->id))
                        ++seen;
                }
                if (seen >= 2)
                    map.updateLandmarkGeometry(*lm);
                else
                    map.eraseLandmark(lm->id);
            }
        }

        // Bridge landmarks shared ONLY across KF 6 -> KF 7 (bridge_shared_pts = 24 vs 70).
        {
            const Eigen::Vector3d c_mid =
                0.5 * (drifted_poses[kSplit - 1].center() + drifted_poses[kSplit].center());
            for (size_t i = 0; i < bridge_shared_pts; ++i, ++di) {
                const double u = double(di);
                const Eigen::Vector3d X =
                    c_mid + Eigen::Vector3d(-1.4 + 2.8 * std::fmod(u * 0.61803398875, 1.0),
                                            -0.8 + 1.6 * std::fmod(u * 0.38196601125 + 0.17, 1.0),
                                            5.5 + 2.5 * std::fmod(u * 0.75487766625 + 0.31, 1.0));
                auto lm = map.createLandmark(X, kfs[kSplit - 1]->id, {0.5f, 0.5f, 0.5f});
                const bool ok0 = add_mono_obs(kfs[kSplit - 1], X, descs[di], lm->id);
                const bool ok1 = add_mono_obs(kfs[kSplit], X, descs[di], lm->id);
                if (ok0 && ok1)
                    map.updateLandmarkGeometry(*lm);
                else
                    map.eraseLandmark(lm->id);
            }
        }

        // Loop landmarks shared between KF 0..1 (scale 1.0) and KF 12..13 (scale 1.50).
        const Eigen::Vector3d c_end_drift = drifted_poses[size_t(kKfs - 1)].center();
        const Eigen::Vector3d c_start = true_poses[0].center();
        for (size_t i = 0; i < kLoopPts; ++i) {
            const double u = double(i);
            const Eigen::Vector3d local_pt(
                -1.8 + 3.6 * std::fmod(u * 0.61803398875, 1.0),
                -1.0 + 2.0 * std::fmod(u * 0.38196601125 + 0.19, 1.0),
                5.0 + 2.4 * std::fmod(u * 0.75487766625 + 0.37, 1.0));
            const Eigen::Vector3d X_start = c_start + local_pt;
            const Eigen::Vector3d X_end = c_end_drift + kScaleDrift * local_pt;
            const auto& desc = descs[3 * kClusterPts + i];

            auto lm_a = map.createLandmark(X_start, kfs[0]->id, {0.5f, 0.5f, 0.5f});
            add_mono_obs(kfs[0], X_start, desc, lm_a->id);
            add_mono_obs(kfs[1], X_start, desc, lm_a->id);
            map.updateLandmarkGeometry(*lm_a);

            auto lm_b = map.createLandmark(X_end, kfs[size_t(kKfs - 1)]->id, {0.5f, 0.5f, 0.5f});
            add_mono_obs(kfs[size_t(kKfs - 2)], X_end, desc, lm_b->id);
            add_mono_obs(kfs[size_t(kKfs - 1)], X_end, desc, lm_b->id);
            map.updateLandmarkGeometry(*lm_b);
        }

        for (auto& kf : kfs) {
            kf->grids[0].build(kf->observations, 0u, 1280, 720);
            map.updateCovisibility(kf->id);
        }

        (void)engine.finish();

        if (expect_loop_closed)
            EXPECT_GE(engine.loopClosures(), 1u);
        else
            EXPECT_EQ(engine.loopClosures(), 0u);
    };

    // Low-covisibility spanning link (24 shared < 45): 1.24x scale drift unwinds cleanly.
    {
        SCOPED_TRACE("Low-covisibility split (24 shared < 45 -> accept)");
        run_scale_tear_case(24, /*expect_loop_closed=*/true);
    }
    // High-covisibility spanning link (70 shared >= 45): abrupt 1.24x tear is rejected.
    {
        SCOPED_TRACE("High-covisibility split (70 shared >= 45 -> reject)");
        run_scale_tear_case(70, /*expect_loop_closed=*/false);
    }
}

TEST(NativeSlamEngine, FinishViShortSpanTripletsCorrectCorridorScaleDrift) {
    // 28 keyframes spaced at dt = 0.25 s along a corridor with realistic 2 Hz vertical motion
    // oscillation (3 cm amplitude, peak ~4.7 m/s^2, sampled at peaks/troughs every 0.25 s via cos)
    // plus lateral S-curve and yaw turns for full gravity/bias observability.
    // Inject a local 1.25x corridor scale distortion in the middle segment while keeping visual
    // observations consistent with the distorted corridor. Verify:
    //   Case 1 (calibrated IMU): short-span (0.25-1.0 s) IMU triplets + adaptive calibrated noise
    //                            pull middle-corridor scale tightly back to metric scale.
    //   Case 2 (noisy consumer IMU: white accel/gyro noise + 3 ms timeshift + accel bias):
    //                            adaptive vel_rms_mps floor prevents over-trusting noisy IMU data.
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 1280;
    cal.height = 720;
    cal.fx = 760.0;
    cal.fy = 760.0;
    cal.cx = 640.0;
    cal.cy = 360.0;
    cal.source = "unit-test-fixed";
    const CameraModel cam = CameraModel::fromMono(cal);

    constexpr int kNumKfs = 28;
    constexpr double kKfDt = 0.25;
    constexpr double kGaitFreq = 2.0; // T = 0.50 s -> cos(2*pi*2*t) hits +A / -A every 0.25 s
    constexpr double kGaitAmp = 0.03; // 3 cm amplitude (~4.74 m/s^2 peak acceleration < 0.5 g)
    constexpr double kOmegaGait = 2.0 * std::numbers::pi * kGaitFreq;
    const Eigen::Vector3d kGravity(0.0, 0.0, -9.80665);

    auto gt_center = [](double t) -> Eigen::Vector3d {
        const double x = 1.4 * t;
        const double y = 0.45 * std::sin(0.9 * t);
        const double z = kGaitAmp * std::cos(kOmegaGait * t);
        return {x, y, z};
    };
    auto gt_accel = [](double t) -> Eigen::Vector3d {
        const double ax = 0.0;
        const double ay = -0.45 * 0.9 * 0.9 * std::sin(0.9 * t);
        const double az = -kGaitAmp * kOmegaGait * kOmegaGait * std::cos(kOmegaGait * t);
        return {ax, ay, az};
    };
    auto gt_yaw = [](double t) -> double {
        return 0.35 * std::sin(0.8 * t);
    };
    auto gt_yaw_rate = [](double t) -> double {
        return 0.35 * 0.8 * std::cos(0.8 * t);
    };
    auto gt_R_wc = [&](double t) -> Eigen::Matrix3d {
        Eigen::Matrix3d R_base;
        R_base << 0.0, 0.0, 1.0,
            -1.0, 0.0, 0.0,
            0.0, -1.0, 0.0;
        return Eigen::AngleAxisd(gt_yaw(t), Eigen::Vector3d::UnitZ()).toRotationMatrix() * R_base;
    };

    auto run_vi_case = [&](double accel_noise_std, double gyro_noise_std,
                           double timeshift_s, const Eigen::Vector3d& accel_bias,
                           uint32_t seed, double max_rel_err) {
        std::mt19937 imu_rng(seed);
        std::normal_distribution<double> an(0.0, accel_noise_std);
        std::normal_distribution<double> gn(0.0, gyro_noise_std);

        std::vector<ImuSample> imu_samples;
        constexpr double kImuDt = 0.005;
        const double t_end = (kNumKfs - 1) * kKfDt + 0.5;
        for (double t = -0.25; t <= t_end; t += kImuDt) {
            const double t_phys = t - timeshift_s;
            const Eigen::Matrix3d R_cw = gt_R_wc(t_phys).transpose();
            const Eigen::Vector3d omega_body = R_cw * Eigen::Vector3d(0.0, 0.0, gt_yaw_rate(t_phys)) +
                                               Eigen::Vector3d(gn(imu_rng), gn(imu_rng), gn(imu_rng));
            const Eigen::Vector3d accel_body = R_cw * (gt_accel(t_phys) - kGravity) + accel_bias +
                                               Eigen::Vector3d(an(imu_rng), an(imu_rng), an(imu_rng));
            imu_samples.push_back({t, omega_body, accel_body});
        }
        auto imu_src = std::make_shared<ImuMeasurements>(
            std::move(imu_samples), Eigen::Matrix3d::Identity(),
            0.002, 0.02, 0.02, "unit-test-vi", Eigen::Vector3d::Zero(), /*calibrated_accel=*/true);

        std::vector<SE3> gt_cw(kNumKfs);
        std::vector<SE3> dist_cw(kNumKfs);
        std::vector<Eigen::Vector3d> dist_c(kNumKfs);
        for (int i = 0; i < kNumKfs; ++i) {
            const double t = i * kKfDt;
            const Eigen::Matrix3d R_cw = gt_R_wc(t).transpose();
            const Eigen::Vector3d c_gt = gt_center(t);
            gt_cw[i] = SE3(R_cw, -(R_cw * c_gt));
            if (i == 0) {
                dist_c[i] = c_gt;
            } else {
                const Eigen::Vector3d step_gt = c_gt - gt_center((i - 1) * kKfDt);
                const double local_s = (i >= 9 && i <= 18) ? 1.25 : 1.0;
                dist_c[i] = dist_c[i - 1] + local_s * step_gt;
            }
            dist_cw[i] = SE3(R_cw, -(R_cw * dist_c[i]));
        }

        std::mt19937 rng(202607);
        std::uniform_real_distribution<double> u_lat(-2.8, 2.8);
        std::uniform_real_distribution<double> u_ver(-1.8, 1.8);
        std::uniform_real_distribution<double> u_fwd(2.5, 6.0);
        std::vector<Eigen::Vector3d> lm_positions;
        std::vector<std::array<int, 2>> lm_kf_range;
        for (int i = 0; i < kNumKfs - 1; ++i) {
            const Eigen::Matrix3d R_wc = dist_cw[i].R.transpose();
            for (int p = 0; p < 20; ++p) {
                const Eigen::Vector3d p_cam(u_lat(rng), u_ver(rng), u_fwd(rng));
                lm_positions.push_back(dist_c[i] + R_wc * p_cam);
                lm_kf_range.push_back({std::max(0, i - 1), std::min(kNumKfs - 1, i + 3)});
            }
        }
        const auto descs = makeDistinctDescriptors(lm_positions.size(), 9101);

        EngineConfig cfg;
        cfg.enable_loop_closure = false;
        cfg.final_global_ba_budget_seconds = 10.0;
        SlamEngine engine(cam, cfg, std::stop_token{});
        auto& map = engine.map();

        std::vector<uint32_t> kf_ids(kNumKfs, 0);
        for (int i = 0; i < kNumKfs; ++i) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = uint64_t(i * 7);
            kf->timestamp = i * kKfDt;
            kf->pose_cw = dist_cw[i];
            kf->clip_id = 0;
            kf->motion.timestamp = kf->timestamp;
            kf->motion.source = imu_src;
            kf->motion.rotation_enabled = true;
            kf->grids.resize(1);
            auto added = map.addKeyframe(kf);
            kf_ids[i] = added->id;
            if (i > 0)
                added->spanning_parent = kf_ids[i - 1];
        }

        for (size_t li = 0; li < lm_positions.size(); ++li) {
            std::vector<std::pair<uint32_t, uint32_t>> obs_links;
            for (int i = lm_kf_range[li][0]; i <= lm_kf_range[li][1]; ++i) {
                auto kf = map.getKeyframe(kf_ids[i]);
                Eigen::Vector2d uv;
                if (!cam.projectRig(0, kf->pose_cw * lm_positions[li], uv, true, 12.0))
                    continue;
                const auto bearing = cam.unprojectSensor(0, uv);
                if (!bearing)
                    continue;
                Observation o;
                o.pixel = uv;
                o.bearing_sensor = *bearing;
                o.rig_origin = Eigen::Vector3d::Zero();
                o.rig_dir = *bearing;
                o.sigma_px = 1.0f;
                o.sensor = 0;
                const uint32_t oidx = uint32_t(kf->observations.size());
                kf->observations.push_back(o);
                kf->descriptors.insert(kf->descriptors.end(), descs[li].begin(), descs[li].end());
                kf->landmark_ids.push_back(0);
                obs_links.emplace_back(kf_ids[i], oidx);
            }
            if (obs_links.size() < 2)
                continue;
            auto lm = map.createLandmark(lm_positions[li], obs_links.front().first, {0.5f, 0.5f, 0.5f});
            lm->descriptor = descs[li];
            for (const auto& [kid, oidx] : obs_links)
                map.addObservation(kid, oidx, lm->id);
        }
        for (const uint32_t kid : kf_ids)
            map.updateCovisibility(kid);

        const auto stats = engine.finish();
        EXPECT_TRUE(stats.applied);
        // Confirm VI metric rescaling actually activated during finish().
        EXPECT_GE(map.warp_epoch, 1u);

        auto seg_path_ratio = [&](int a, int b) {
            double len_est = 0.0, len_gt = 0.0;
            for (int i = a + 1; i <= b; ++i) {
                const auto ka = map.getKeyframe(kf_ids[i - 1]);
                const auto kb = map.getKeyframe(kf_ids[i]);
                len_est += (kb->pose_cw.center() - ka->pose_cw.center()).norm();
                len_gt += (gt_cw[i].center() - gt_cw[i - 1].center()).norm();
            }
            return len_est / std::max(1e-6, len_gt);
        };
        const double outer_ratio = 0.5 * (seg_path_ratio(0, 8) + seg_path_ratio(19, kNumKfs - 1));
        const double mid_ratio = seg_path_ratio(9, 18);
        const double rel_corridor_scale_err = std::abs(mid_ratio / std::max(1e-6, outer_ratio) - 1.0);
        EXPECT_LT(rel_corridor_scale_err, max_rel_err)
            << "mid_ratio=" << mid_ratio << ", outer_ratio=" << outer_ratio;
        EXPECT_NEAR(outer_ratio, 1.0, 0.08);
        EXPECT_NEAR(mid_ratio, 1.0, 0.12);
    };

    {
        SCOPED_TRACE("Case 1: calibrated IMU (3 cm @ 2 Hz motion)");
        run_vi_case(0.0, 0.0, 0.0, Eigen::Vector3d::Zero(), 4101, 0.06);
    }
    {
        SCOPED_TRACE("Case 2: noisy consumer IMU (0.15 m/s^2 accel, 0.008 rad/s gyro, 3 ms shift, bias)");
        run_vi_case(0.15, 0.008, 0.003, Eigen::Vector3d(0.03, -0.02, 0.04), 4102, 0.10);
    }
}

TEST(NativeSlamEngine, SolvePnpRansacWideBaselineRigSameSensorSampling) {
    // 5-camera wide-baseline overlapping rig (~1.0 m pairwise baseline).
    // With 10 observations per sensor (4 true inliers + 6 gross outliers = 40% inlier rate),
    // uniform mixed-sensor P3P wastes 96% of samples on parallax-corrupted cross-sensor triples,
    // failing most seeds within 180 iterations. Sensor-bucketed same-sensor P3P recovers the
    // exact rig pose deterministically across all 20 seeds.
    MultiCameraRigOptions opts;
    opts.source = "synthetic_5cam_wide_rig";
    const std::array<Eigen::Vector3d, 5> origins = {
        Eigen::Vector3d(0.0, 0.0, 0.0),
        Eigen::Vector3d(0.0, 0.65, -0.20),
        Eigen::Vector3d(0.0, -0.50, -0.15),
        Eigen::Vector3d(0.0, -0.20, 0.05),
        Eigen::Vector3d(0.0, 0.25, 0.05),
    };
    const std::array<double, 5> yaws_deg = {0.0, 12.0, -10.0, -8.0, 14.0};
    const std::array<double, 5> pitches_deg = {0.0, -5.0, 18.0, 8.0, 15.0};
    for (unsigned s = 0; s < 5; ++s) {
        MultiCameraRigSensor sensor;
        sensor.name = "cam" + std::to_string(s);
        sensor.active = true;
        sensor.calibration.model = Calibration::Model::Pinhole;
        sensor.calibration.width = 1280;
        sensor.calibration.height = 960;
        sensor.calibration.fx = 600.0;
        sensor.calibration.fy = 600.0;
        sensor.calibration.cx = 640.0;
        sensor.calibration.cy = 480.0;
        const Eigen::Matrix3d R_sr =
            Eigen::AngleAxisd(pitches_deg[s] * std::numbers::pi / 180.0, Eigen::Vector3d::UnitX()).toRotationMatrix() *
            Eigen::AngleAxisd(yaws_deg[s] * std::numbers::pi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
        sensor.R_sr = R_sr;
        sensor.t_sr = -(R_sr * origins[s]);
        opts.sensors.push_back(std::move(sensor));
    }
    const CameraModel cam = CameraModel::fromMultiCameraRig(opts);
    ASSERT_TRUE(cam.isRig());
    ASSERT_GE(cam.maxPairwiseBaseline(), 0.8);
    EXPECT_TRUE(cam.hasOverlappingRigSensors());

    const Eigen::Matrix3d R_gt =
        Eigen::AngleAxisd(0.28, Eigen::Vector3d(0.2, 0.9, -0.3).normalized()).toRotationMatrix();
    const Eigen::Vector3d C_gt(1.2, -0.4, 0.7);
    const SE3 T_gt(R_gt, -(R_gt * C_gt));
    const SE3 T_gt_inv = T_gt.inverse();

    std::mt19937 rng(48001);
    std::uniform_real_distribution<double> u_x(-1.4, 1.4);
    std::uniform_real_distribution<double> u_y(-1.0, 1.0);
    std::uniform_real_distribution<double> u_z(2.2, 4.8);
    std::uniform_real_distribution<double> u_px(40.0, 1240.0);
    std::uniform_real_distribution<double> u_py(40.0, 920.0);

    std::vector<PnpObservation> obs;
    obs.reserve(50);
    for (unsigned s = 0; s < 5; ++s) {
        const Eigen::Matrix3d R_rs = cam.R_sr(s).transpose();
        const Eigen::Vector3d o_s = cam.sensorOriginInRig(s);
        int inliers_added = 0;
        while (inliers_added < 4) {
            const Eigen::Vector3d p_s(u_x(rng), u_y(rng), u_z(rng));
            const Eigen::Vector3d p_rig = R_rs * p_s + o_s;
            Eigen::Vector2d uv;
            if (!cam.projectRig(s, p_rig, uv, true, 20.0))
                continue;
            const auto b_s = cam.unprojectSensor(s, uv);
            if (!b_s)
                continue;
            const Eigen::Vector3d p_w = T_gt_inv * p_rig;
            obs.push_back({p_w, (R_rs * (*b_s)).normalized(), uv, s, int(obs.size())});
            ++inliers_added;
        }
        for (int out = 0; out < 6; ++out) {
            const Eigen::Vector2d uv_bad(u_px(rng), u_py(rng));
            const auto b_s = cam.unprojectSensor(s, uv_bad);
            ASSERT_TRUE(b_s.has_value());
            const Eigen::Vector3d p_w_bad(u_x(rng) * 3.0, u_y(rng) * 3.0, u_z(rng) + 2.0);
            obs.push_back({p_w_bad, (R_rs * (*b_s)).normalized(), uv_bad, s, int(obs.size())});
        }
    }

    for (uint64_t seed = 1001; seed < 1021; ++seed) {
        const auto res = solvePnpRansac(cam, obs, 3.5, 180, seed);
        ASSERT_TRUE(res.success) << "Failed on seed " << seed;
        ASSERT_EQ(res.inlier_count, 20u) << "Incomplete inliers on seed " << seed;
        const double rot_err_deg =
            Eigen::AngleAxisd(res.pose_cw.R * T_gt.R.transpose()).angle() * 180.0 / std::numbers::pi;
        const double trans_err_m = (res.pose_cw.center() - C_gt).norm();
        EXPECT_LT(rot_err_deg, 0.1) << "seed=" << seed;
        EXPECT_LT(trans_err_m, 0.005) << "seed=" << seed;
    }

    // Mixed-sensor fallback check: sensor 0 has 4 gross outliers (forming a >= 3 bucket) while
    // sensors 1..4 each hold only 2 true inliers on a far scene (8 inliers total, no single sensor
    // >= 3 inliers). The global mixed-sensor fallback branch must still recover the rig pose.
    {
        std::vector<PnpObservation> thin_obs;
        thin_obs.reserve(12);
        std::mt19937 rng_thin(48099);
        std::uniform_real_distribution<double> u_far_x(-40.0, 40.0);
        std::uniform_real_distribution<double> u_far_y(-25.0, 25.0);
        std::uniform_real_distribution<double> u_far_z(160.0, 220.0);
        const Eigen::Matrix3d R_rs0 = cam.R_sr(0).transpose();
        for (int out = 0; out < 4; ++out) {
            const Eigen::Vector2d uv_bad(u_px(rng_thin), u_py(rng_thin));
            const auto b_s = cam.unprojectSensor(0, uv_bad);
            ASSERT_TRUE(b_s.has_value());
            const Eigen::Vector3d p_w_bad(u_far_x(rng_thin) * 2.0, u_far_y(rng_thin) * 2.0, u_far_z(rng_thin));
            thin_obs.push_back({p_w_bad, (R_rs0 * (*b_s)).normalized(), uv_bad, 0u, int(thin_obs.size())});
        }
        for (unsigned s = 1; s < 5; ++s) {
            const Eigen::Matrix3d R_rs = cam.R_sr(s).transpose();
            const Eigen::Vector3d o_s = cam.sensorOriginInRig(s);
            int added = 0;
            while (added < 2) {
                const Eigen::Vector3d p_s(u_far_x(rng_thin), u_far_y(rng_thin), u_far_z(rng_thin));
                const Eigen::Vector3d p_rig = R_rs * p_s + o_s;
                Eigen::Vector2d uv;
                if (!cam.projectRig(s, p_rig, uv, true, 20.0))
                    continue;
                const auto b_s = cam.unprojectSensor(s, uv);
                if (!b_s)
                    continue;
                thin_obs.push_back({T_gt_inv * p_rig, (R_rs * (*b_s)).normalized(), uv, s, int(thin_obs.size())});
                ++added;
            }
        }
        const auto thin_res = solvePnpRansac(cam, thin_obs, 8.0, 400, 7771);
        EXPECT_TRUE(thin_res.success);
        EXPECT_GE(thin_res.inlier_count, 8u);
        const double thin_rot_err_deg =
            Eigen::AngleAxisd(thin_res.pose_cw.R * T_gt.R.transpose()).angle() * 180.0 / std::numbers::pi;
        EXPECT_LT(thin_rot_err_deg, 3.0);
    }

    // Compact back-to-back 2-camera rig (< 10 cm baseline, 180 deg apart) and wide back-to-back
    // 2-camera rig (>= 10 cm baseline, 180 deg apart): both report non-overlapping sensors.
    for (const double baseline_m : {0.04, 0.25}) {
        MultiCameraRigOptions b2b_opts;
        b2b_opts.source = "synthetic_b2b_360";
        for (unsigned s = 0; s < 2; ++s) {
            MultiCameraRigSensor sensor;
            sensor.name = "lens" + std::to_string(s);
            sensor.active = true;
            sensor.calibration.model = Calibration::Model::Pinhole;
            sensor.calibration.width = 1000;
            sensor.calibration.height = 1000;
            sensor.calibration.fx = 450.0;
            sensor.calibration.fy = 450.0;
            sensor.calibration.cx = 500.0;
            sensor.calibration.cy = 500.0;
            sensor.R_sr = (s == 0)
                              ? Eigen::Matrix3d::Identity()
                              : Eigen::AngleAxisd(std::numbers::pi, Eigen::Vector3d::UnitY()).toRotationMatrix();
            sensor.t_sr = (s == 0) ? Eigen::Vector3d::Zero() : Eigen::Vector3d(0.0, 0.0, baseline_m);
            b2b_opts.sensors.push_back(std::move(sensor));
        }
        const CameraModel b2b_cam = CameraModel::fromMultiCameraRig(b2b_opts);
        EXPECT_NEAR(b2b_cam.maxPairwiseBaseline(), baseline_m, 1e-6);
        EXPECT_FALSE(b2b_cam.hasOverlappingRigSensors());
    }
}

TEST(NativeSlamEngine, OverlappingWideBaselineRigFastTurnGpuRecoveryAndTriangulation) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
        GTEST_SKIP() << "CUDA device required";

    // 3-camera overlapping wide-baseline rig (1.24 m baseline) where every frame-4 landmark lies
    // inside the shared overlap region of >= 2 sensors and produces the same descriptor in each
    // camera. After clean stereo initialization, apply an abrupt 24-degree in-place yaw pan
    // (~190 px shift, well outside trackFromPrevious's 68 px guided window) so recovery must
    // go through trackFromPreviousGpu / trackFromReferenceGpu, followed by a further step
    // triggering triangulateWithNeighbors. Without per-sensor same-sensor matching, pooled
    // Lowe's ratio test self-suppresses every overlapping landmark (d1/d2 = 1.0 > 0.80) and
    // loses tracking.
    PoleRigScene sc = makePoleRigScene();
    ASSERT_TRUE(sc.cam.hasOverlappingRigSensors());
    ASSERT_GE(sc.cam.maxPairwiseBaseline(), 1.0);

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 5.0;
    SlamEngine engine(sc.cam, cfg, std::stop_token{});

    // Frames 0..3: smooth forward motion to initialize metric stereo map.
    for (int f = 0; f < 4; ++f) {
        const double t = 0.25 * double(f);
        const SE3 T_gt = poleRigPoseAt(t);
        FrameData fd = buildPoleRigFrame(sc, uint64_t(f), t, T_gt, /*stereo_keep_frac=*/1.0, 5000 + uint64_t(f));
        const auto m = engine.processFrame(fd);
        if (f >= 2) {
            ASSERT_EQ(m.status, TrackingStatus::Tracking) << "Init failed at frame " << f;
            ASSERT_TRUE(m.pose_valid);
        }
    }

    // Frame 4: pure 24-degree in-place yaw pan (~190 px shift, well outside trackFromPrevious's
    // 68 px guided radius) so recovery must go through trackFromPreviousGpu / trackFromReferenceGpu.
    // Restrict frame 4's scene to landmarks visible across >= 2 sensors at T_jump so every
    // observed feature has a duplicate across overlapping sensors (which self-suppresses under
    // pooled Lowe's ratio test without per-sensor matching).
    const SE3 T_prev = poleRigPoseAt(0.75);
    const Eigen::Vector3d C_jump = T_prev.center() + Eigen::Vector3d(0.10, 0.0, 0.10);
    const Eigen::Matrix3d dR =
        Eigen::AngleAxisd(24.0 * std::numbers::pi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Matrix3d R_jump_wc = T_prev.R.transpose() * dR;
    const SE3 T_jump(R_jump_wc.transpose(), -(R_jump_wc.transpose() * C_jump));

    PoleRigScene sc_overlap;
    sc_overlap.cam = sc.cam;
    for (size_t i = 0; i < sc.pts.size(); ++i) {
        int vis_j = 0;
        const Eigen::Vector3d pj = T_jump * sc.pts[i];
        for (unsigned s = 0; s < sc.cam.sensorCount(); ++s) {
            Eigen::Vector2d uv;
            if (sc.cam.projectRig(s, pj, uv, true, 16.0))
                ++vis_j;
        }
        if (vis_j >= 2) {
            sc_overlap.pts.push_back(sc.pts[i]);
            sc_overlap.descs.push_back(sc.descs[i]);
        }
    }
    ASSERT_GE(sc_overlap.pts.size(), 100u);

    FrameData fd_jump = buildPoleRigFrame(sc_overlap, 4, 1.0, T_jump, /*stereo_keep_frac=*/0.0, 5004);
    const auto m_jump = engine.processFrame(fd_jump);

    ASSERT_EQ(m_jump.status, TrackingStatus::Tracking);
    ASSERT_TRUE(m_jump.pose_valid);
    EXPECT_GE(m_jump.inliers, 40u);
    const double rot_err_deg =
        Eigen::AngleAxisd(m_jump.pose_cw.R * T_jump.R.transpose()).angle() * 180.0 / std::numbers::pi;
    const double pos_err_m = (m_jump.pose_cw.center() - C_jump).norm();
    EXPECT_LT(rot_err_deg, 1.0);
    EXPECT_LT(pos_err_m, 0.08);

    // Follow-up frame 5 at further translation triggers KF insertion + triangulateWithNeighbors.
    const Eigen::Vector3d C_next = C_jump + Eigen::Vector3d(0.35, 0.0, 0.30);
    const SE3 T_next(R_jump_wc.transpose(), -(R_jump_wc.transpose() * C_next));
    FrameData fd_next = buildPoleRigFrame(sc_overlap, 5, 1.35, T_next, /*stereo_keep_frac=*/0.0, 5005);
    const auto m_next = engine.processFrame(fd_next);
    ASSERT_EQ(m_next.status, TrackingStatus::Tracking);
    ASSERT_TRUE(m_next.pose_valid);
    EXPECT_GE(m_next.inliers, 40u);
}

TEST(NativeSlamEngine, OverlappingWideBaselineRigCrossSensorPanFallback) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
        GTEST_SKIP() << "CUDA device required";

    // Fanned 2-camera wide-baseline rig (0.25 m baseline, +/-25 deg yaw -> dot = cos(50 deg) > 0.15,
    // so hasOverlappingRigSensors() is true). After initializing on landmarks visible across both
    // cameras, apply an abrupt +50-degree yaw pan so landmarks previously visible ONLY in sensor 0
    // move strictly into sensor 1 (zero same-sensor overlap). The cross-sensor GPU fallback pass
    // must recover the pose cleanly.
    MultiCameraRigOptions opts;
    opts.source = "synthetic_fanned_2cam_rig";
    const std::array<Eigen::Vector3d, 2> origins = {
        Eigen::Vector3d(-0.125, 0.0, 0.0),
        Eigen::Vector3d(0.125, 0.0, 0.0),
    };
    const std::array<double, 2> yaws_deg = {-25.0, 25.0};
    for (unsigned s = 0; s < 2; ++s) {
        MultiCameraRigSensor sensor;
        sensor.name = "fan" + std::to_string(s);
        sensor.active = true;
        sensor.calibration.model = Calibration::Model::Pinhole;
        sensor.calibration.width = 960;
        sensor.calibration.height = 540;
        sensor.calibration.fx = 480.0;
        sensor.calibration.fy = 480.0;
        sensor.calibration.cx = 480.0;
        sensor.calibration.cy = 270.0;
        sensor.R_sr =
            Eigen::AngleAxisd(yaws_deg[s] * std::numbers::pi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
        sensor.t_sr = -(sensor.R_sr * origins[s]);
        opts.sensors.push_back(std::move(sensor));
    }
    const CameraModel cam = CameraModel::fromMultiCameraRig(opts);
    ASSERT_TRUE(cam.hasOverlappingRigSensors());
    ASSERT_GE(cam.maxPairwiseBaseline(), 0.24);

    std::mt19937 rng(61001);
    std::uniform_real_distribution<double> ux(-5.0, 5.0);
    std::uniform_real_distribution<double> uy(-1.8, 1.8);
    std::uniform_real_distribution<double> uz(3.5, 8.0);
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(450);
    for (int i = 0; i < 450; ++i)
        pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs = makeDistinctDescriptors(pts.size(), 61002);

    auto build_frame = [&](uint64_t fid, double t, const SE3& T_cw, int only_sensor = -1,
                           const std::vector<uint8_t>* allow_pt = nullptr) {
        FrameData fd;
        fd.frame_id = fid;
        fd.timestamp = t;
        fd.ensureGridCount(2);
        std::vector<std::array<int32_t, 2>> pt_obs(pts.size(), {-1, -1});
        for (size_t i = 0; i < pts.size(); ++i) {
            if (allow_pt && !(*allow_pt)[i])
                continue;
            const Eigen::Vector3d p_rig = T_cw * pts[i];
            for (unsigned s = 0; s < 2; ++s) {
                if (only_sensor >= 0 && int(s) != only_sensor)
                    continue;
                Eigen::Vector2d uv;
                if (!cam.projectRig(s, p_rig, uv, true, 12.0))
                    continue;
                const auto b_s = cam.unprojectSensor(s, uv);
                const auto ray = cam.unprojectRig(s, uv);
                if (!b_s || !ray)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b_s;
                obs.rig_origin = cam.sensorOriginInRig(s);
                obs.rig_dir = *ray;
                obs.sigma_px = 1.0f;
                obs.sensor = uint8_t(s);
                pt_obs[i][s] = int32_t(fd.observations.size());
                fd.observations.push_back(obs);
                fd.descriptors.insert(fd.descriptors.end(), descs[i].begin(), descs[i].end());
            }
        }
        const SE3 id_pose;
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pt_obs[i][0] >= 0 && pt_obs[i][1] >= 0) {
                auto& o0 = fd.observations[size_t(pt_obs[i][0])];
                auto& o1 = fd.observations[size_t(pt_obs[i][1])];
                const auto tri = triangulateRigObservations(
                    id_pose, o0.rig_origin, o0.rig_dir, id_pose, o1.rig_origin, o1.rig_dir);
                if (tri.valid) {
                    o0.stereo_partner = pt_obs[i][1];
                    o1.stereo_partner = pt_obs[i][0];
                }
            }
        }
        fd.landmark_ids.assign(fd.observations.size(), 0);
        for (unsigned s = 0; s < 2; ++s)
            fd.grids[s].build(fd.observations, s, cam.width(s), cam.height(s));
        return fd;
    };

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 5.0;
    SlamEngine engine(cam, cfg, std::stop_token{});

    std::vector<uint8_t> seen_in_s0(pts.size(), 0);
    std::vector<uint8_t> seen_in_s1(pts.size(), 0);
    for (int f = 0; f < 4; ++f) {
        const double t = 0.25 * double(f);
        const Eigen::Vector3d C(0.25 * double(f), 0.0, 0.35 * double(f));
        const SE3 T_gt(Eigen::Matrix3d::Identity(), -C);
        for (size_t i = 0; i < pts.size(); ++i) {
            Eigen::Vector2d uv;
            if (cam.projectRig(0, T_gt * pts[i], uv, true, 12.0))
                seen_in_s0[i] = 1;
            if (cam.projectRig(1, T_gt * pts[i], uv, true, 12.0))
                seen_in_s1[i] = 1;
        }
        FrameData fd = build_frame(uint64_t(f), t, T_gt);
        const auto m = engine.processFrame(fd);
        if (f >= 2) {
            ASSERT_EQ(m.status, TrackingStatus::Tracking);
            ASSERT_TRUE(m.pose_valid);
        }
    }

    // Frame 4: abrupt +50-degree yaw pan keeping ONLY landmarks previously observed exclusively
    // by sensor 0 (never sensor 1) and now appearing strictly in sensor 1 -> 0 same-sensor
    // overlap, forcing the cross-sensor GPU fallback pass to recover the rig pose.
    std::vector<uint8_t> s0_only(pts.size(), 0);
    size_t s0_only_count = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        if (seen_in_s0[i] && !seen_in_s1[i]) {
            s0_only[i] = 1;
            ++s0_only_count;
        }
    }
    ASSERT_GE(s0_only_count, 40u);
    const Eigen::Vector3d C_pan(0.80, 0.0, 1.10);
    const Eigen::Matrix3d R_pan_wc =
        Eigen::AngleAxisd(50.0 * std::numbers::pi / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const SE3 T_pan(R_pan_wc.transpose(), -(R_pan_wc.transpose() * C_pan));
    FrameData fd_pan = build_frame(4, 1.0, T_pan, /*only_sensor=*/1, &s0_only);
    const auto m_pan = engine.processFrame(fd_pan);

    ASSERT_EQ(m_pan.status, TrackingStatus::Tracking);
    ASSERT_TRUE(m_pan.pose_valid);
    EXPECT_GE(m_pan.inliers, 20u);
    const double rot_err_deg =
        Eigen::AngleAxisd(m_pan.pose_cw.R * T_pan.R.transpose()).angle() * 180.0 / std::numbers::pi;
    const double pos_err_m = (m_pan.pose_cw.center() - C_pan).norm();
    EXPECT_LT(rot_err_deg, 1.0);
    EXPECT_LT(pos_err_m, 0.08);
}

TEST(NativeSlamEngine, ComputeCompoundLoopScaleBoundClustersParallelAndSumsChained) {
    using lfs::slam::engine::detail::computeCompoundLoopScaleBound;
    using lfs::slam::engine::detail::LoopScaleInterval;

    // Empty and invalid entries yield zero.
    EXPECT_DOUBLE_EQ(computeCompoundLoopScaleBound({}), 0.0);
    EXPECT_DOUBLE_EQ(
        computeCompoundLoopScaleBound({{0, 10, -1.0}, {10, 20, std::numeric_limits<double>::quiet_NaN()}}), 0.0);

    // Parallel corridor seeds covering overlapping spans must NOT multiply their drift bounds.
    const std::vector<LoopScaleInterval> parallel = {
        {0, 60, std::log(3.0)},
        {5, 65, std::log(2.9)},
        {10, 70, std::log(2.8)},
        {15, 75, std::log(2.7)},
    };
    EXPECT_NEAR(computeCompoundLoopScaleBound(parallel), std::log(3.0), 1e-9);

    // Distinct sequential chained loops sum their |log(s)| drift maxima deterministically
    // regardless of input order or endpoint orientation.
    const std::vector<LoopScaleInterval> chained_a = {
        {0, 40, std::log(3.0)},
        {45, 90, std::log(3.5)},
    };
    const std::vector<LoopScaleInterval> chained_b = {
        {90, 45, std::log(3.5)},
        {40, 0, std::log(3.0)},
    };
    EXPECT_NEAR(computeCompoundLoopScaleBound(chained_a), std::log(3.0) + std::log(3.5), 1e-9);
    EXPECT_NEAR(computeCompoundLoopScaleBound(chained_b), std::log(3.0) + std::log(3.5), 1e-9);

    // Non-overlapping mild loops (<= 1.35x) do not accumulate into an inflated bound.
    std::vector<LoopScaleInterval> mild_loops;
    for (int i = 0; i < 10; ++i)
        mild_loops.push_back({i * 40, i * 40 + 30, std::log(1.15)});
    EXPECT_NEAR(computeCompoundLoopScaleBound(mild_loops), std::log(1.15), 1e-9);

    // Cumulative bound is capped at log(64).
    const std::vector<LoopScaleInterval> many = {
        {0, 30, std::log(5.0)},
        {35, 65, std::log(5.0)},
        {70, 100, std::log(5.0)},
        {105, 135, std::log(5.0)},
    };
    EXPECT_NEAR(computeCompoundLoopScaleBound(many), std::log(64.0), 1e-9);
}

TEST(NativeSlamEngine, FinishChainedMultiLoopScaleDriftAppliesBothLoops) {
    // Two sequential monocular loops each accumulating ~3.2x scale drift yield ~10.24x cumulative
    // drift at the trajectory end. Single-seed max_node_log_s (3.2 * 1.85 = 5.92x) rejects the
    // valid two-loop pose graph, while clustered compound scale bounds allow both loops to close.
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 1280;
    cal.height = 720;
    cal.fx = 760.0;
    cal.fy = 760.0;
    cal.cx = 640.0;
    cal.cy = 360.0;
    const CameraModel cam = CameraModel::fromMono(cal);

    EngineConfig cfg;
    cfg.enable_loop_closure = true;
    cfg.final_global_ba_budget_seconds = 10.0;
    SlamEngine engine(cam, cfg, std::stop_token{});
    auto& map = engine.map();

    constexpr int kLoop1End = 30;
    constexpr int kKfs = 61;
    constexpr double kPerKfScale = 1.040; // 1.040^30 ~= 3.24, 1.040^60 ~= 10.52
    std::vector<double> kf_scale(kKfs, 1.0);
    for (int k = 1; k < kKfs; ++k)
        kf_scale[size_t(k)] = kf_scale[size_t(k - 1)] * kPerKfScale;

    // Two compact sequential loops sharing KF 30 at the junction so both loop pairs stay well
    // within spatial candidate radius while accumulating ~10.5x total scale drift across 61 KFs.
    std::vector<Eigen::Vector3d> true_c(kKfs);
    for (int k = 0; k <= kLoop1End; ++k) {
        const double phi = 2.0 * std::numbers::pi * double(k) / double(kLoop1End);
        true_c[size_t(k)] = Eigen::Vector3d(0.45 * std::sin(phi), 0.05 * std::sin(2.0 * phi), 0.45 * (1.0 - std::cos(phi)));
    }
    for (int k = kLoop1End + 1; k < kKfs; ++k) {
        const double phi = 2.0 * std::numbers::pi * double(k - kLoop1End) / double(kKfs - 1 - kLoop1End);
        true_c[size_t(k)] = Eigen::Vector3d(-0.45 * std::sin(phi), -0.05 * std::sin(2.0 * phi), 0.45 * (1.0 - std::cos(phi)));
    }

    // Integrate drifted trajectory centers so each step (k-1 -> k) is scaled by kf_scale[k].
    std::vector<Eigen::Vector3d> drift_c(kKfs, Eigen::Vector3d::Zero());
    for (int k = 1; k < kKfs; ++k)
        drift_c[size_t(k)] = drift_c[size_t(k - 1)] + kf_scale[size_t(k)] * (true_c[size_t(k)] - true_c[size_t(k - 1)]);

    std::vector<std::shared_ptr<Keyframe>> kfs;
    for (int k = 0; k < kKfs; ++k) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k);
        kf->timestamp = double(k) * 0.5;
        // Mild cumulative yaw drift (~0.20 deg/KF -> ~6.0 deg per 30-KF loop) triggers loop-seed
        // verification cleanly while keeping per-step relative rotation well under sanity bounds.
        const double yaw_drift_rad = 0.20 * double(k) * std::numbers::pi / 180.0;
        const Eigen::Matrix3d R_cw =
            Eigen::AngleAxisd(yaw_drift_rad, Eigen::Vector3d::UnitY()).toRotationMatrix();
        kf->pose_cw = SE3{R_cw, -(R_cw * drift_c[size_t(k)])};
        kfs.push_back(map.addKeyframe(kf));
    }
    kfs[0]->spanning_root = kfs[0]->id;
    for (int k = 1; k < kKfs; ++k) {
        kfs[size_t(k)]->spanning_parent = kfs[size_t(k - 1)]->id;
        kfs[size_t(k - 1)]->spanning_children.insert(kfs[size_t(k)]->id);
        kfs[size_t(k)]->spanning_root = kfs[0]->id;
    }

    constexpr size_t kStepPts = 36;
    constexpr size_t kLoopPts = 40;
    const auto descs = makeDistinctDescriptors(size_t(kKfs) * kStepPts + 2 * kLoopPts, 4242);
    size_t di = 0;

    auto add_obs_with_pixel = [&](std::shared_ptr<Keyframe>& kf, const Eigen::Vector2d& uv,
                                  const QuantizedDesc& desc, uint32_t lm_id) -> bool {
        if (uv.x() < 8.0 || uv.x() > 1272.0 || uv.y() < 8.0 || uv.y() > 712.0)
            return false;
        const auto b = cam.unprojectSensor(0u, uv);
        if (!b)
            return false;
        Observation obs;
        obs.sensor = 0u;
        obs.pixel = uv;
        obs.bearing_sensor = *b;
        obs.rig_origin = Eigen::Vector3d::Zero();
        obs.rig_dir = *b;
        const uint32_t oi = uint32_t(kf->observations.size());
        kf->observations.push_back(obs);
        kf->descriptors.insert(kf->descriptors.end(), desc.begin(), desc.end());
        kf->landmark_ids.push_back(0);
        map.addObservation(kf->id, oi, lm_id);
        return true;
    };

    // Local 3-view spanning tracks whose pixels come from true constant-scale world geometry
    // while initial poses and landmarks carry accumulated monocular scale drift (up to ~10.5x).
    for (int k = 0; k + 1 < kKfs; ++k) {
        const double s = kf_scale[size_t(k)];
        const Eigen::Vector3d tc_mid = 0.5 * (true_c[size_t(k)] + true_c[size_t(k + 1)]);
        const Eigen::Matrix3d R_wc = kfs[size_t(k)]->pose_cw.R.transpose();
        for (size_t i = 0; i < kStepPts; ++i, ++di) {
            const double u = double(di);
            const Eigen::Vector3d X_true =
                tc_mid + Eigen::Vector3d(-1.3 + 2.6 * std::fmod(u * 0.61803398875, 1.0),
                                         -0.75 + 1.5 * std::fmod(u * 0.38196601125 + 0.13, 1.0),
                                         4.0 + 2.0 * std::fmod(u * 0.75487766625 + 0.27, 1.0));
            const Eigen::Vector3d X_drift = drift_c[size_t(k)] + s * (R_wc * (X_true - true_c[size_t(k)]));
            auto lm = map.createLandmark(X_drift, kfs[size_t(k)]->id, {0.5f, 0.5f, 0.5f});
            size_t seen = 0;
            for (int m = k; m <= std::min(k + 2, kKfs - 1); ++m) {
                Eigen::Vector2d uv;
                if (cam.projectRig(0u, X_true - true_c[size_t(m)], uv, true, 8.0) &&
                    add_obs_with_pixel(kfs[size_t(m)], uv, descs[di], lm->id)) {
                    ++seen;
                }
            }
            if (seen >= 2)
                map.updateLandmarkGeometry(*lm);
            else
                map.eraseLandmark(lm->id);
        }
    }

    auto add_loop_pair = [&](int a_idx, int b_idx) {
        const double sa = kf_scale[size_t(a_idx)];
        const double sb = kf_scale[size_t(b_idx)];
        const Eigen::Matrix3d Ra_wc = kfs[size_t(a_idx)]->pose_cw.R.transpose();
        const Eigen::Matrix3d Rb_wc = kfs[size_t(b_idx)]->pose_cw.R.transpose();
        for (size_t i = 0; i < kLoopPts; ++i, ++di) {
            const double u = double(di);
            const Eigen::Vector3d local_pt(
                -1.6 + 3.2 * std::fmod(u * 0.61803398875, 1.0),
                -0.9 + 1.8 * std::fmod(u * 0.38196601125 + 0.19, 1.0),
                5.2 + 2.4 * std::fmod(u * 0.75487766625 + 0.37, 1.0));
            const Eigen::Vector3d X_true = true_c[size_t(a_idx)] + local_pt;
            const Eigen::Vector3d Xa = drift_c[size_t(a_idx)] + sa * (Ra_wc * local_pt);
            const Eigen::Vector3d Xb = drift_c[size_t(b_idx)] + sb * (Rb_wc * local_pt);
            auto lm_a = map.createLandmark(Xa, kfs[size_t(a_idx)]->id, {0.5f, 0.5f, 0.5f});
            Eigen::Vector2d uv;
            if (cam.projectRig(0u, X_true - true_c[size_t(a_idx)], uv, true, 8.0))
                add_obs_with_pixel(kfs[size_t(a_idx)], uv, descs[di], lm_a->id);
            if (cam.projectRig(0u, X_true - true_c[size_t(a_idx + 1)], uv, true, 8.0))
                add_obs_with_pixel(kfs[size_t(a_idx + 1)], uv, descs[di], lm_a->id);
            map.updateLandmarkGeometry(*lm_a);

            auto lm_b = map.createLandmark(Xb, kfs[size_t(b_idx)]->id, {0.5f, 0.5f, 0.5f});
            if (cam.projectRig(0u, X_true - true_c[size_t(b_idx - 1)], uv, true, 8.0))
                add_obs_with_pixel(kfs[size_t(b_idx - 1)], uv, descs[di], lm_b->id);
            if (cam.projectRig(0u, X_true - true_c[size_t(b_idx)], uv, true, 8.0))
                add_obs_with_pixel(kfs[size_t(b_idx)], uv, descs[di], lm_b->id);
            map.updateLandmarkGeometry(*lm_b);
        }
    };

    // Loop 1: KF 0 <-> KF 30 (scale ~3.24x), Loop 2: KF 30 <-> KF 60 (scale ~3.24x, cumulative ~10.52x).
    add_loop_pair(0, kLoop1End);
    add_loop_pair(kLoop1End, kKfs - 1);

    for (auto& kf : kfs) {
        kf->grids[0].build(kf->observations, 0u, 1280, 720);
        map.updateCovisibility(kf->id);
    }

    (void)engine.finish();

    const double step_early = (kfs[5]->pose_cw.center() - kfs[4]->pose_cw.center()).norm();
    const double step_mid = (kfs[kLoop1End]->pose_cw.center() - kfs[kLoop1End - 1]->pose_cw.center()).norm();
    const double step_loop2 = (kfs[50]->pose_cw.center() - kfs[49]->pose_cw.center()).norm();
    const double gap_loop1 = (kfs[kLoop1End]->pose_cw.center() - kfs[0]->pose_cw.center()).norm();
    const double gap_loop2 = (kfs[kKfs - 1]->pose_cw.center() - kfs[kLoop1End]->pose_cw.center()).norm();
    EXPECT_GE(engine.loopClosures(), 2u);
    EXPECT_FALSE(kfs[0]->loop_edges.empty()) << "Loop 1 (KF 0 <-> 30) did not close";
    EXPECT_FALSE(kfs[kKfs - 1]->loop_edges.empty()) << "Loop 2 (KF 30 <-> 60) did not close";
    EXPECT_LT(gap_loop1, 0.15) << "step_early=" << step_early << " step_mid=" << step_mid << " step_loop2=" << step_loop2;
    EXPECT_LT(gap_loop2, 0.15) << "step_early=" << step_early << " step_mid=" << step_mid << " step_loop2=" << step_loop2;
    ASSERT_GT(step_early, 1e-4);
    const double true_ratio =
        (true_c[50] - true_c[49]).norm() / (true_c[5] - true_c[4]).norm();
    const double recovered_ratio = step_loop2 / step_early;
    EXPECT_NEAR(recovered_ratio, true_ratio, 0.35 * true_ratio)
        << "step_early=" << step_early << " step_mid=" << step_mid << " step_loop2=" << step_loop2
        << " gap1=" << gap_loop1 << " gap2=" << gap_loop2;
}

TEST(NativeSlamEngine, EarlyMonoAutoPinholeRefinesDistortionAfterFocalOnlyPass) {
    // Verifies that an automatic-pinhole calibration does not lock early calibration after the
    // focal-only pass 1 (even when >= 25 KFs and focal shift <= 6%), allowing pass 2 to unlock
    // and recover radial distortion (k1, k2) during live tracking.
    Calibration true_cal;
    true_cal.model = Calibration::Model::RadialTangential;
    true_cal.width = 1280;
    true_cal.height = 720;
    true_cal.fx = 860.0;
    true_cal.fy = 860.0;
    true_cal.cx = 640.0;
    true_cal.cy = 360.0;
    true_cal.k = {-0.12, 0.02, 0.0, 0.0};
    const CameraModel true_cam = CameraModel::fromMono(true_cal);

    // Initialize near the focal-only equivalent focal length (~815 px for f_true=860, k1=-0.12)
    // so focal-only pass 1 shifts focal length by < 4% at 25 KFs. Without requiring
    // opts.optimize_distortion before locking, pass 1 locks early_mono_calibrated_ with k1 = 0.
    Calibration init_cal;
    init_cal.model = Calibration::Model::Pinhole;
    init_cal.width = 1280;
    init_cal.height = 720;
    init_cal.fx = 815.0;
    init_cal.fy = 815.0;
    init_cal.cx = 640.0;
    init_cal.cy = 360.0;
    init_cal.source = "Automatic pinhole estimate (synthetic)";
    const CameraModel init_cam = CameraModel::fromMono(init_cal);

    // Rich 3D scene filling the image including corners where radial distortion is strongly observable.
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(450);
    for (int i = 0; i < 450; ++i) {
        const double u = double(i + 1);
        const double x = -4.2 + 8.4 * std::fmod(u * 0.61803398875, 1.0);
        const double y = -2.4 + 4.8 * std::fmod(u * 0.38196601125 + 0.17, 1.0);
        const double z = 3.2 + 4.5 * std::fmod(u * 0.75487766625 + 0.29, 1.0);
        pts.emplace_back(x, y, z);
    }
    const auto descs = makeDistinctDescriptors(pts.size(), 7319);

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 5.0;
    SlamEngine engine(init_cam, cfg, std::stop_token{});

    // Keep rotation zero through KF 20 so pass 1 triggers at n_kfs == 25 (testing that a
    // focal-only pass with >= 25 KFs and small focal shift does not lock early calibration),
    // then smoothly ramp yaw past 22 deg across frames so pass 1 fires at 25 KFs and pass 2
    // unlocks (k1, k2) at 28 KFs.
    int yaw_ramp_start = -1;
    bool ever_tracked = false;
    for (int f = 0; f < 220; ++f) {
        size_t n_kfs = 0;
        {
            std::lock_guard lock(engine.map().mutex);
            n_kfs = engine.map().numKeyframes();
        }
        if (n_kfs >= 32)
            break;
        if (yaw_ramp_start < 0 && n_kfs >= 22)
            yaw_ramp_start = f;
        const double s = double(f) / 220.0;
        const double yaw_deg = (yaw_ramp_start < 0)
                                   ? 0.0
                                   : std::min(30.0, 5.0 * double(f - yaw_ramp_start + 1));
        const double pitch_deg = (yaw_ramp_start < 0) ? 0.0 : 4.0 * std::sin(6.0 * std::numbers::pi * s);
        const Eigen::Vector3d C(-1.8 + 3.6 * std::sin(3.5 * std::numbers::pi * s),
                                0.35 * std::sin(5.0 * std::numbers::pi * s),
                                -0.45 * std::sin(2.5 * std::numbers::pi * s));
        const Eigen::Matrix3d R_wc =
            (Eigen::AngleAxisd(yaw_deg * std::numbers::pi / 180.0, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(pitch_deg * std::numbers::pi / 180.0, Eigen::Vector3d::UnitX()))
                .toRotationMatrix();
        const SE3 T_cw(R_wc.transpose(), -(R_wc.transpose() * C));

        const auto cur_cam = engine.camera();
        FrameData fd;
        fd.frame_id = uint64_t(f);
        fd.timestamp = 0.25 * double(f);
        for (size_t i = 0; i < pts.size(); ++i) {
            Eigen::Vector2d uv;
            if (!true_cam.projectRig(0u, T_cw * pts[i], uv, true, 12.0))
                continue;
            const auto ray = cur_cam.unprojectSensor(0u, uv);
            if (!ray)
                continue;
            Observation obs;
            obs.sensor = 0u;
            obs.pixel = uv;
            obs.bearing_sensor = *ray;
            obs.rig_origin = Eigen::Vector3d::Zero();
            obs.rig_dir = *ray;
            obs.sigma_px = 1.0f;
            fd.observations.push_back(obs);
            fd.descriptors.insert(fd.descriptors.end(), descs[i].begin(), descs[i].end());
        }
        fd.landmark_ids.assign(fd.observations.size(), 0);
        fd.grids[0].build(fd.observations, 0u, init_cal.width, init_cal.height);
        const auto metrics = engine.processFrame(fd);
        if (metrics.status == TrackingStatus::Tracking)
            ever_tracked = true;
        if (ever_tracked) {
            ASSERT_EQ(metrics.status, TrackingStatus::Tracking) << "lost at frame " << f;
        }
    }
    ASSERT_TRUE(ever_tracked);
    {
        std::lock_guard lock(engine.map().mutex);
        ASSERT_GE(engine.map().numKeyframes(), 29u);
    }

    // Without calling finish(), online early calibration must have progressed past the focal-only
    // pass 1 and recovered radial barrel distortion k1 close to the true lens (-0.12).
    const Calibration refined = engine.camera().monoCalibration();
    EXPECT_EQ(refined.model, Calibration::Model::RadialTangential);
    EXPECT_LT(refined.k[0], -0.06);
    EXPECT_NEAR(refined.fx, true_cal.fx, 60.0);
}

TEST(NativeSlamEngine, EnrichSpatialCovisibilityP3pSim3RefinesNoisyScaleLoopSeed) {
    // When a loop pair has >= 30 2D-3D P3P matches but only 10 dual-landmark pairs (< 12 required
    // for 3D-3D Sim(3) RANSAC), enrichment uses the P3P loop-seed path. If median-depth scale has
    // ~15% bias on a translated camera, raw cand_S fails reverse reprojection gating (> 4 px),
    // whereas bidirectional Sim(3) refinement recovers the exact scale/pose while still rejecting
    // geometrically inconsistent false loops.
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 1280;
    cal.height = 720;
    cal.fx = 1000.0;
    cal.fy = 1000.0;
    cal.cx = 640.0;
    cal.cy = 360.0;
    const CameraModel cam = CameraModel::fromMono(cal);

    enum class P3pSeedMode { TrueBiased,
                             FalseContradictoryDualLandmarks };
    auto run_p3p_seed_case = [&](P3pSeedMode mode) -> size_t {
        EngineConfig cfg;
        cfg.enable_loop_closure = true;
        cfg.final_global_ba_budget_seconds = 10.0;
        SlamEngine engine(cam, cfg, std::stop_token{});
        auto& map = engine.map();

        constexpr int kKfs = 31;
        constexpr double kDriftEnd = 2.0;
        std::vector<double> kf_scale(kKfs, 1.0);
        for (int k = 1; k < kKfs; ++k)
            kf_scale[size_t(k)] = std::pow(kDriftEnd, double(k) / double(kKfs - 1));

        // Smoothly pull back 3.0m along -Z from KF 0 (z_a ~= 2.5m) to KF 30 (z_b ~= 5.5m).
        // A tiny 1.15cm lateral pose offset in raw P3P produces only ~2.1 px forward error in KF 30
        // (<= 2.5 px gate), but magnifies to ~4.6 px reverse error in KF 0 (> 4.0 px gate) until
        // bidirectional Sim(3) refinement snaps cand_S jointly to < 1 px reverse / ~2.1 px forward.
        std::vector<Eigen::Vector3d> true_c(kKfs);
        for (int k = 0; k < kKfs; ++k) {
            const double t = double(k) / double(kKfs - 1);
            const double phi = 2.0 * std::numbers::pi * t;
            true_c[size_t(k)] = Eigen::Vector3d(0.65 * std::sin(phi), 0.06 * std::sin(2.0 * phi), -3.0 * t);
        }

        std::vector<Eigen::Vector3d> drift_c(kKfs, Eigen::Vector3d::Zero());
        for (int k = 1; k < kKfs; ++k)
            drift_c[size_t(k)] = drift_c[size_t(k - 1)] + kf_scale[size_t(k)] * (true_c[size_t(k)] - true_c[size_t(k - 1)]);

        std::vector<std::shared_ptr<Keyframe>> kfs;
        for (int k = 0; k < kKfs; ++k) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = uint64_t(k);
            kf->timestamp = double(k) * 0.5;
            const double yaw_rad = 0.15 * double(k) * std::numbers::pi / 180.0;
            const Eigen::Matrix3d R_cw =
                Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitY()).toRotationMatrix();
            kf->pose_cw = SE3{R_cw, -(R_cw * drift_c[size_t(k)])};
            kfs.push_back(map.addKeyframe(kf));
        }
        kfs[0]->spanning_root = kfs[0]->id;
        for (int k = 1; k < kKfs; ++k) {
            kfs[size_t(k)]->spanning_parent = kfs[size_t(k - 1)]->id;
            kfs[size_t(k - 1)]->spanning_children.insert(kfs[size_t(k)]->id);
            kfs[size_t(k)]->spanning_root = kfs[0]->id;
        }

        constexpr size_t kStepPts = 32;
        constexpr size_t kLoopPts = 36;
        const auto descs = makeDistinctDescriptors(size_t(kKfs) * kStepPts + kLoopPts, 8821);
        size_t di = 0;

        auto add_obs_raw = [&](std::shared_ptr<Keyframe>& kf, const Eigen::Vector2d& uv,
                               const QuantizedDesc& desc, uint32_t lm_id) -> bool {
            if (uv.x() < 8.0 || uv.x() > 1272.0 || uv.y() < 8.0 || uv.y() > 712.0)
                return false;
            const auto b = cam.unprojectSensor(0u, uv);
            if (!b)
                return false;
            Observation obs;
            obs.sensor = 0u;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_origin = Eigen::Vector3d::Zero();
            obs.rig_dir = *b;
            const uint32_t oi = uint32_t(kf->observations.size());
            kf->observations.push_back(obs);
            kf->descriptors.insert(kf->descriptors.end(), desc.begin(), desc.end());
            kf->landmark_ids.push_back(0);
            if (lm_id != 0)
                map.addObservation(kf->id, oi, lm_id);
            return true;
        };

        auto add_obs = [&](std::shared_ptr<Keyframe>& kf, const Eigen::Vector3d& X,
                           const QuantizedDesc& desc, uint32_t lm_id) -> bool {
            Eigen::Vector2d uv;
            if (!cam.projectRig(0u, kf->pose_cw * X, uv, true, 8.0))
                return false;
            return add_obs_raw(kf, uv, desc, lm_id);
        };

        for (int k = 0; k + 1 < kKfs; ++k) {
            const double s = kf_scale[size_t(k)];
            const Eigen::Vector3d c_mid = 0.5 * (drift_c[size_t(k)] + drift_c[size_t(k + 1)]);
            const Eigen::Matrix3d R_wc = kfs[size_t(k)]->pose_cw.R.transpose();
            for (size_t i = 0; i < kStepPts; ++i, ++di) {
                const double u = double(di);
                const Eigen::Vector3d X =
                    c_mid + s * (R_wc * Eigen::Vector3d(-1.4 + 2.8 * std::fmod(u * 0.61803398875, 1.0),
                                                        -0.8 + 1.6 * std::fmod(u * 0.38196601125 + 0.13, 1.0),
                                                        5.0 + 2.5 * std::fmod(u * 0.75487766625 + 0.27, 1.0)));
                auto lm = map.createLandmark(X, kfs[size_t(k)]->id, {0.5f, 0.5f, 0.5f});
                const bool ok0 = add_obs(kfs[size_t(k)], X, descs[di], lm->id);
                const bool ok1 = add_obs(kfs[size_t(k + 1)], X, descs[di], lm->id);
                if (ok0 && ok1)
                    map.updateLandmarkGeometry(*lm);
                else
                    map.eraseLandmark(lm->id);
            }
        }

        // 36 loop features observed in KF 0 (all with landmarks at z_a ~= 2.5m) and KF 30 (at
        // z_b ~= 5.5m, only 10 with landmarks so 3D-3D Sim(3) RANSAC falls through to P3P).
        // - TrueBiased: the 26 P3P-only observations carry a 1.15cm lateral offset (2.1 px in
        //   KF 30), biasing raw P3P so reverse reprojection in closer KF 0 exceeds 4.0 px until
        //   bidirectional Sim(3) refinement snaps cand_S jointly to < 1 px reverse / ~2.1 px forward.
        // - FalseContradictoryDualLandmarks: the 10 dual landmarks in KF 30 are self-consistent
        //   with a shifted pose (so optimizeSim3Bidirectional actually runs on all 10 dual
        //   landmarks), while the 26 P3P-only observations contradict that pose by > 4.0 px so the
        //   independent forward check over all P3P inliers must reject the false loop.
        const Eigen::Vector3d c_end_drift = drift_c[kKfs - 1];
        const Eigen::Vector3d rel_true = true_c[kKfs - 1] - true_c[0];
        const Eigen::Vector3d pnp_lateral_bias(0.0115, 0.0, 0.0);
        const Eigen::Vector3d bad_dual_shift(0.021, 0.0, 0.0); // ~3.8 px in KF 30 (P3P inlier), ~8.4 px in KF 0
        for (size_t i = 0; i < kLoopPts; ++i, ++di) {
            const double u = double(i + 1);
            const Eigen::Vector3d X_true(
                -1.45 + 2.90 * std::fmod(u * 0.61803398875, 1.0),
                -0.82 + 1.64 * std::fmod(u * 0.38196601125 + 0.19, 1.0),
                2.40 + 0.25 * std::fmod(u * 0.75487766625 + 0.37, 1.0));
            const Eigen::Vector3d Xa = true_c[0] + X_true;
            auto lm_a = map.createLandmark(Xa, kfs[0]->id, {0.5f, 0.5f, 0.5f});
            add_obs(kfs[0], Xa, descs[di], lm_a->id);
            add_obs(kfs[1], Xa, descs[di], lm_a->id);
            map.updateLandmarkGeometry(*lm_a);

            const Eigen::Vector3d p_in_end_true = X_true - rel_true;
            if (i < 10) {
                const Eigen::Matrix3d Rb_wc = kfs[kKfs - 1]->pose_cw.R.transpose();
                const Eigen::Vector3d p_dual = (mode == P3pSeedMode::FalseContradictoryDualLandmarks)
                                                   ? (p_in_end_true + bad_dual_shift)
                                                   : p_in_end_true;
                const Eigen::Vector3d Xb = c_end_drift + kDriftEnd * (Rb_wc * p_dual);
                auto lm_b = map.createLandmark(Xb, kfs[kKfs - 1]->id, {0.5f, 0.5f, 0.5f});
                add_obs(kfs[kKfs - 1], Xb, descs[di], lm_b->id);
                add_obs(kfs[kKfs - 2], Xb, descs[di], lm_b->id);
                map.updateLandmarkGeometry(*lm_b);
            } else {
                Eigen::Vector2d uvb;
                const Eigen::Vector3d p_pnp = (mode == P3pSeedMode::TrueBiased)
                                                  ? (p_in_end_true - pnp_lateral_bias)
                                                  : p_in_end_true;
                if (cam.projectRig(0u, p_pnp, uvb, true, 8.0))
                    add_obs_raw(kfs[kKfs - 1], uvb, descs[di], 0);
            }
        }

        for (auto& kf : kfs) {
            kf->grids[0].build(kf->observations, 0u, 1280, 720);
            map.updateCovisibility(kf->id);
        }

        (void)engine.finish();
        return engine.loopClosures();
    };

    EXPECT_GE(run_p3p_seed_case(P3pSeedMode::TrueBiased), 1u);
    EXPECT_EQ(run_p3p_seed_case(P3pSeedMode::FalseContradictoryDualLandmarks), 0u);
}

TEST(CalibrationCircularFisheye, DetectsFullAndCroppedDisksAndRejectsRectilinearAndLetterbox) {
    auto make_blank = [](int w, int h, uint8_t val = 4) {
        auto t = lfs::core::Tensor::empty({size_t(h), size_t(w), size_t{3}},
                                          lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        std::memset(t.ptr<uint8_t>(), val, size_t(w) * size_t(h) * 3);
        return t;
    };

    auto paint_disk = [](lfs::core::Tensor& img, double cx, double cy, double r,
                         int shadow_quadrant = -1) {
        const int h = int(img.shape()[0]);
        const int w = int(img.shape()[1]);
        uint8_t* px = img.ptr<uint8_t>();
        const double r2 = r * r;
        for (int y = 0; y < h; ++y) {
            const double dy = double(y) - cy;
            for (int x = 0; x < w; ++x) {
                const double dx = double(x) - cx;
                if (dx * dx + dy * dy <= r2) {
                    const int quad = (dx >= 0.0 ? 0 : 1) + (dy >= 0.0 ? 0 : 2);
                    if (quad == shadow_quadrant)
                        continue;
                    const uint8_t v = uint8_t(120 + ((x * 7 + y * 13) % 90));
                    uint8_t* p = px + (size_t(y) * size_t(w) + size_t(x)) * 3;
                    p[0] = v;
                    p[1] = uint8_t(std::min(255, int(v) + 12));
                    p[2] = uint8_t(std::max(40, int(v) - 10));
                }
            }
        }
    };

    // Positive 1: full circular fisheye disk inside a square sensor.
    {
        auto img = make_blank(512, 512, 5);
        paint_disk(img, 254.0, 260.0, 232.0);
        const auto det = detectSingleLensCircularFisheye({img});
        ASSERT_TRUE(det.detected);
        EXPECT_NEAR(det.cx, 254.0, 2.5);
        EXPECT_NEAR(det.cy, 260.0, 2.5);
        EXPECT_NEAR(det.radius, 232.0, 3.0);
        EXPECT_GE(det.interior_boundary_points, 24u);

        const Calibration cal = makeAutoCircularFisheyeCalibration(det, 512, 512, 2048, 2048);
        EXPECT_EQ(cal.model, Calibration::Model::Fisheye);
        EXPECT_TRUE(cal.isAutoCircularFisheye());
        EXPECT_TRUE(cal.isAutoEstimated());
        EXPECT_TRUE(cal.supportsWideHemisphere());
        EXPECT_NEAR(cal.detected_cx, cal.cx, 1e-9);
        EXPECT_NEAR(cal.detected_cy, cal.cy, 1e-9);
        const Calibration half = cal.scaled(1024, 1024);
        EXPECT_NEAR(half.detected_cx, half.cx, 1e-9);
        EXPECT_NEAR(half.detected_cy, half.cy, 1e-9);

        Calibration supplied = cal;
        supplied.source = "Calibration file: lens.json";
        EXPECT_FALSE(supplied.isAutoCircularFisheye());
        EXPECT_FALSE(supplied.isAutoEstimated());
        EXPECT_FALSE(supplied.supportsWideHemisphere());

        // Even a supplied calibration file whose filename contains the auto-profile label must not match.
        Calibration deceptive = cal;
        deceptive.source = "Calibration file: Automatic circular fisheye.json";
        EXPECT_FALSE(deceptive.isAutoCircularFisheye());
        EXPECT_FALSE(deceptive.isAutoEstimated());
        EXPECT_FALSE(deceptive.supportsWideHemisphere());
    }

    // Positive 2: slightly cropped circular fisheye (R/W ~= 0.531) where edge midpoints are bright
    // while diagonal corners stay dark and interior diagonal arcs define the aperture circle.
    {
        auto img = make_blank(512, 512, 6);
        paint_disk(img, 256.0, 262.0, 272.0);
        const auto det = detectSingleLensCircularFisheye({img});
        ASSERT_TRUE(det.detected);
        EXPECT_NEAR(det.cx, 256.0, 3.5);
        EXPECT_NEAR(det.cy, 262.0, 3.5);
        EXPECT_NEAR(det.radius, 272.0, 4.5);
    }

    // Positive 3: temporal-max aggregation across frames recovers a disk partially shadowed in each frame.
    {
        auto f0 = make_blank(384, 384, 5);
        auto f1 = make_blank(384, 384, 5);
        auto f2 = make_blank(384, 384, 5);
        paint_disk(f0, 192.0, 192.0, 175.0, /*shadow_quadrant=*/0);
        paint_disk(f1, 192.0, 192.0, 175.0, /*shadow_quadrant=*/1);
        paint_disk(f2, 192.0, 192.0, 175.0, /*shadow_quadrant=*/2);
        const auto det = detectSingleLensCircularFisheye({f0, f1, f2});
        ASSERT_TRUE(det.detected);
        EXPECT_NEAR(det.radius, 175.0, 3.5);
    }

    // Positive 4: 16:9 circular fisheye sensor (dark left/right wings + bright circular disk).
    {
        auto img = make_blank(512, 288, 5);
        paint_disk(img, 256.0, 144.0, 136.0);
        const auto det = detectSingleLensCircularFisheye({img});
        ASSERT_TRUE(det.detected);
        EXPECT_NEAR(det.cx, 256.0, 2.5);
        EXPECT_NEAR(det.cy, 144.0, 2.5);
        EXPECT_NEAR(det.radius, 136.0, 3.0);
    }

    // Positive 5: anti-aliased / soft-edge circular disk with compression-like pseudo-noise at 512x512.
    {
        auto img = make_blank(512, 512, 5);
        uint8_t* px = img.ptr<uint8_t>();
        const double cx = 258.0, cy = 252.0, R = 228.0;
        for (int y = 0; y < 512; ++y) {
            for (int x = 0; x < 512; ++x) {
                const double dist = std::hypot(double(x) - cx, double(y) - cy);
                const double alpha = 1.0 / (1.0 + std::exp((dist - R) / 1.8));
                const int noise = ((x * 37 + y * 91) % 9) - 4;
                const int base = int(std::lround(5.0 + alpha * (145.0 + double((x * 11 + y * 17) % 60)))) + noise;
                const uint8_t v = uint8_t(std::clamp(base, 0, 255));
                uint8_t* p = px + (size_t(y) * 512 + size_t(x)) * 3;
                p[0] = v;
                p[1] = v;
                p[2] = v;
            }
        }
        const auto det = detectSingleLensCircularFisheye({img});
        ASSERT_TRUE(det.detected);
        EXPECT_NEAR(det.cx, cx, 3.0);
        EXPECT_NEAR(det.cy, cy, 3.0);
        EXPECT_NEAR(det.radius, R, 5.0);
    }

    // Positive 6: dim/low-light circular fisheye whose rim sits at luma 18..19 (below fixed threshold 20),
    // verifying the adaptive low-light rim threshold accepts dim apertures while dark corners stay <= 4.
    {
        auto img = make_blank(512, 512, 3);
        uint8_t* px = img.ptr<uint8_t>();
        const double cx = 256.0, cy = 256.0, R = 230.0;
        for (int y = 0; y < 512; ++y) {
            for (int x = 0; x < 512; ++x) {
                const double dist = std::hypot(double(x) - cx, double(y) - cy);
                if (dist <= R) {
                    const uint8_t v = (dist < 0.35 * R)
                                          ? uint8_t(36 + ((x * 5 + y * 3) % 12))
                                          : uint8_t(18 + ((x + y) % 2));
                    uint8_t* p = px + (size_t(y) * 512 + size_t(x)) * 3;
                    p[0] = v;
                    p[1] = v;
                    p[2] = v;
                }
            }
        }
        const auto det = detectSingleLensCircularFisheye({img});
        ASSERT_TRUE(det.detected);
        EXPECT_NEAR(det.radius, R, 3.5);
    }

    // Negative 1: standard rectilinear full-frame image.
    {
        auto img = make_blank(512, 384, 140);
        EXPECT_FALSE(detectSingleLensCircularFisheye({img}).detected);
    }

    // Negative 2: letterboxed 16:9 rectilinear frame inside a square container.
    {
        auto img = make_blank(512, 512, 4);
        uint8_t* px = img.ptr<uint8_t>();
        for (int y = 112; y < 400; ++y)
            std::memset(px + size_t(y) * 512 * 3, 150, 512 * 3);
        EXPECT_FALSE(detectSingleLensCircularFisheye({img}).detected);
    }

    // Negative 3: pillarboxed 4:3 rectilinear frame inside a 16:9 container.
    {
        auto img = make_blank(512, 288, 4);
        uint8_t* px = img.ptr<uint8_t>();
        for (int y = 0; y < 288; ++y)
            std::memset(px + (size_t(y) * 512 + 64) * 3, 150, 384 * 3);
        EXPECT_FALSE(detectSingleLensCircularFisheye({img}).detected);
    }

    // Negative 4: centered bright square box inside dark borders (non-circular residual must reject).
    {
        auto img = make_blank(512, 512, 4);
        uint8_t* px = img.ptr<uint8_t>();
        for (int y = 100; y < 412; ++y)
            std::memset(px + (size_t(y) * 512 + 100) * 3, 160, 312 * 3);
        EXPECT_FALSE(detectSingleLensCircularFisheye({img}).detected);
    }

    // Negative 5: 2:1 panoramic aspect ratio.
    {
        auto img = make_blank(640, 320, 4);
        paint_disk(img, 320.0, 160.0, 145.0);
        EXPECT_FALSE(detectSingleLensCircularFisheye({img}).detected);
    }

    // Negative 6: pitch-dark / low-signal frame.
    {
        auto img = make_blank(512, 512, 8);
        EXPECT_FALSE(detectSingleLensCircularFisheye({img}).detected);
    }

    // Negative 7: heavily off-center circular disk.
    {
        auto img = make_blank(512, 512, 4);
        paint_disk(img, 160.0, 256.0, 150.0);
        EXPECT_FALSE(detectSingleLensCircularFisheye({img}).detected);
    }

    // Negative 8: smoothly vignetted rectilinear image (cos^4 radial falloff with dark corners).
    {
        auto img = make_blank(512, 512, 0);
        uint8_t* px = img.ptr<uint8_t>();
        for (int y = 0; y < 512; ++y) {
            for (int x = 0; x < 512; ++x) {
                const double r = std::hypot(double(x) - 255.5, double(y) - 255.5);
                const double c = std::cos(std::min(1.55, r / 245.0));
                const uint8_t v = uint8_t(std::clamp(std::lround(220.0 * c * c * c * c), 0L, 255L));
                uint8_t* p = px + (size_t(y) * 512 + size_t(x)) * 3;
                p[0] = v;
                p[1] = v;
                p[2] = v;
            }
        }
        EXPECT_FALSE(detectSingleLensCircularFisheye({img}).detected);
    }

    // Circular aperture mask + binary mask composition.
    {
        const auto circ = buildCircularApertureMask(100, 100, 50.0, 50.0, 45.0, 5.0);
        ASSERT_TRUE(circ.is_valid());
        ASSERT_EQ(circ.shape()[0], 100u);
        ASSERT_EQ(circ.shape()[1], 100u);
        const uint8_t* cp = circ.ptr<uint8_t>();
        EXPECT_EQ(cp[50 * 100 + 50], 255);
        EXPECT_EQ(cp[0], 0);
        EXPECT_EQ(cp[50 * 100 + 92], 0);   // inside inset band (r=42 > 45-5=40)
        EXPECT_EQ(cp[50 * 100 + 88], 255); // strictly inside valid disk (r=38 <= 40)

        // Zero-copy passthrough when first mask is empty.
        const auto passthrough = composeBinaryValidMasks({}, circ);
        EXPECT_EQ(passthrough.data_ptr(), circ.data_ptr());

        // Pixelwise AND with a second mask of different size (50x50 top half cleared).
        auto other = lfs::core::Tensor::empty({50, 50}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        std::memset(other.ptr<uint8_t>(), 255, 50 * 50);
        std::memset(other.ptr<uint8_t>(), 0, 25 * 50);
        const auto combined = composeBinaryValidMasks(circ, other);
        const uint8_t* mp = combined.ptr<uint8_t>();
        EXPECT_EQ(mp[20 * 100 + 50], 0);
        EXPECT_EQ(mp[70 * 100 + 50], 255);
        EXPECT_EQ(mp[99 * 100 + 99], 0);
    }
}

TEST(CameraModelFisheye, ProjectsUnprojectsAndDifferentiatesPastNinetyDegrees) {
    Calibration cal;
    cal.model = Calibration::Model::Fisheye;
    cal.width = 1000;
    cal.height = 1000;
    cal.fx = 310.0;
    cal.fy = 310.0;
    cal.cx = 504.0;
    cal.cy = 493.0;
    cal.k = {0.04, -0.015, 0.0, 0.0};
    cal.source = "Automatic circular fisheye estimate (self-calibrated)";

    const CameraModel cam = CameraModel::fromMono(cal);
    EXPECT_TRUE(cam.supportsWideHemisphere(0));
    EXPECT_GT(cam.monotonicLimitForSensor(0), 1.75);

    const std::array<double, 6> test_angles_deg = {0.0, 45.0, 88.0, 90.0, 95.0, 100.0};
    for (const double deg : test_angles_deg) {
        const double th = deg * (std::numbers::pi / 180.0);
        const double phi = 0.63;
        const Eigen::Vector3d dir(std::sin(th) * std::cos(phi), std::sin(th) * std::sin(phi), std::cos(th));
        const Eigen::Vector3d p = 2.5 * dir;

        const auto proj = cal.project({p.x(), p.y(), p.z()});
        ASSERT_TRUE(proj.has_value()) << "Calibration::project failed at theta=" << deg;
        const auto unproj = cal.bearing(*proj);
        ASSERT_TRUE(unproj.has_value()) << "Calibration::bearing failed at theta=" << deg;
        const Eigen::Vector3d b(unproj->x, unproj->y, unproj->z);
        EXPECT_GT(b.dot(dir), 1.0 - 1e-10) << "Round-trip mismatch at theta=" << deg;

        Eigen::Vector2d uv;
        Eigen::Matrix<double, 2, 3> J_s;
        ASSERT_TRUE(cam.projectRigWithJacobian(0, p, uv, J_s, false))
            << "projectRigWithJacobian failed at theta=" << deg;
        EXPECT_NEAR(uv.x(), proj->x, 1e-9);
        EXPECT_NEAR(uv.y(), proj->y, 1e-9);

        // Central finite-difference verification of the 2x3 spatial Jacobian across z = 0 and z < 0.
        constexpr double kEps = 1e-6;
        for (int axis = 0; axis < 3; ++axis) {
            Eigen::Vector3d dp = Eigen::Vector3d::Zero();
            dp[axis] = kEps;
            Eigen::Vector2d uv_hi, uv_lo;
            ASSERT_TRUE(cam.projectRig(0, p + dp, uv_hi, false));
            ASSERT_TRUE(cam.projectRig(0, p - dp, uv_lo, false));
            const Eigen::Vector2d fd = (uv_hi - uv_lo) / (2.0 * kEps);
            EXPECT_NEAR(J_s(0, axis), fd.x(), 1e-4) << "J_s(0," << axis << ") at theta=" << deg;
            EXPECT_NEAR(J_s(1, axis), fd.y(), 1e-4) << "J_s(1," << axis << ") at theta=" << deg;
        }
    }

    // Supplied (non-auto) fisheye calibrations keep strict forward-hemisphere behavior (z > 0, <= 1.54 rad).
    Calibration supplied_cal = cal;
    supplied_cal.source = "Calibration file: supplied.json";
    const CameraModel supplied_cam = CameraModel::fromMono(supplied_cal);
    EXPECT_FALSE(supplied_cam.supportsWideHemisphere(0));
    EXPECT_LE(supplied_cam.monotonicLimitForSensor(0), 1.54 + 1e-9);
    const double th_back = 95.0 * (std::numbers::pi / 180.0);
    const Eigen::Vector3d p_back(std::sin(th_back), 0.0, std::cos(th_back));
    EXPECT_FALSE(supplied_cal.project({p_back.x(), p_back.y(), p_back.z()}).has_value());
    Eigen::Vector2d uv_back;
    EXPECT_FALSE(supplied_cam.projectRig(0, p_back, uv_back, false));

    // Folding fisheye polynomial (k1 = -0.35 folds near theta ~= 0.98 rad) rejects past-fold rays.
    Calibration fold_cal = cal;
    fold_cal.k = {-0.35, 0.0, 0.0, 0.0};
    const CameraModel fold_cam = CameraModel::fromMono(fold_cal);
    EXPECT_LT(fold_cam.monotonicLimitForSensor(0), 1.05);
    const double th_past = 1.35;
    const Eigen::Vector3d p_past(std::sin(th_past), 0.0, std::cos(th_past));
    Eigen::Vector2d uv_past;
    EXPECT_FALSE(fold_cam.projectRig(0, p_past, uv_past, false));
    EXPECT_FALSE(fold_cal.project({p_past.x(), p_past.y(), p_past.z()}).has_value());
}

TEST(OptimizerMonoFisheye, SelfCalibratesFocalPrincipalPointAndDistortionWithoutFolding) {
    Calibration true_cal;
    true_cal.model = Calibration::Model::Fisheye;
    true_cal.width = 1000;
    true_cal.height = 1000;
    true_cal.fx = 285.0;
    true_cal.fy = 285.0;
    true_cal.cx = 508.0;
    true_cal.cy = 491.0;
    true_cal.detected_cx = 500.0;
    true_cal.detected_cy = 500.0;
    true_cal.k = {0.045, -0.018, 0.0, 0.0};
    true_cal.source = "Automatic circular fisheye estimate (self-calibrated)";
    const CameraModel true_cam = CameraModel::fromMono(true_cal);

    // 18 camera poses orbiting a 3D scene with viewing rotation diversity and rays up to ~98 deg.
    constexpr int kPoses = 18;
    std::vector<BaPose> true_poses;
    true_poses.reserve(kPoses);
    for (int i = 0; i < kPoses; ++i) {
        const double t = double(i) / double(kPoses - 1);
        const double yaw = -0.65 + 1.30 * t;
        const double pitch = 0.22 * std::sin(2.0 * std::numbers::pi * t);
        const double roll = 0.14 * std::cos(3.0 * std::numbers::pi * t);
        const Eigen::Matrix3d R = expSO3(Eigen::Vector3d(pitch, yaw, roll));
        const Eigen::Vector3d C(1.2 * std::sin(1.8 * t), 0.35 * std::cos(2.4 * t), -0.8 * t);
        true_poses.push_back({uint32_t(i + 1), SE3{R, -(R * C)}, i == 0});
    }

    std::vector<BaPoint> true_points;
    true_points.reserve(240);
    for (int i = 0; i < 240; ++i) {
        const double u = double(i + 1);
        const double az = -2.2 + 4.4 * std::fmod(u * 0.61803398875, 1.0);
        const double el = -1.15 + 2.30 * std::fmod(u * 0.38196601125 + 0.11, 1.0);
        const double dist = 1.8 + 4.5 * std::fmod(u * 0.75487766625 + 0.23, 1.0);
        const Eigen::Vector3d X(dist * std::cos(el) * std::sin(az),
                                dist * std::sin(el),
                                dist * std::cos(el) * std::cos(az));
        true_points.push_back({uint32_t(i + 1), X, false});
    }

    std::vector<BaEdge> edges;
    size_t wide_edges = 0;
    for (size_t pi = 0; pi < true_points.size(); ++pi) {
        for (size_t ki = 0; ki < true_poses.size(); ++ki) {
            const Eigen::Vector3d p_cam = true_poses[ki].pose_cw * true_points[pi].pos;
            Eigen::Vector2d uv;
            if (!true_cam.projectRig(0, p_cam, uv, true))
                continue;
            const double r_px = std::hypot(uv.x() - true_cal.cx, uv.y() - true_cal.cy);
            if (r_px > 490.0)
                continue;
            if (p_cam.z() <= 0.0)
                ++wide_edges;
            edges.push_back({int(ki), int(pi), uint32_t(edges.size()), 0u, uv, 1.0, false});
        }
    }
    ASSERT_GT(edges.size(), 800u);
    ASSERT_GT(wide_edges, 20u);

    // Perturbed initial circular fisheye intrinsics (wrong f by +19%, wrong cx/cy, zero distortion).
    Calibration init_cal = true_cal;
    init_cal.fx = 340.0;
    init_cal.fy = 340.0;
    init_cal.cx = 500.0;
    init_cal.cy = 500.0;
    init_cal.detected_cx = 500.0;
    init_cal.detected_cy = 500.0;
    init_cal.k = {0.0, 0.0, 0.0, 0.0};
    const CameraModel init_cam = CameraModel::fromMono(init_cal);

    std::vector<BaPose> ba_poses = true_poses;
    for (size_t ki = 1; ki < ba_poses.size(); ++ki) {
        const double a = 0.015 * std::sin(double(ki) * 1.7);
        ba_poses[ki].pose_cw.R = expSO3(Eigen::Vector3d(a, -a, 0.5 * a)) * ba_poses[ki].pose_cw.R;
        ba_poses[ki].pose_cw.t += Eigen::Vector3d(0.03 * std::cos(double(ki)), -0.02 * std::sin(double(ki)), 0.02);
    }
    std::vector<BaPoint> ba_points = true_points;
    for (size_t pi = 0; pi < ba_points.size(); ++pi) {
        ba_points[pi].pos += Eigen::Vector3d(0.04 * std::sin(double(pi)), 0.03 * std::cos(double(pi)), 0.02);
    }

    const double d01 = (true_poses[1].pose_cw.center() - true_poses[0].pose_cw.center()).norm();
    const std::vector<BaDistPrior> dist_priors = {{0, 1, d01, 1.0 / ((0.005 * d01) * (0.005 * d01))}};

    // Positive: optimizing monocular fisheye intrinsics recovers true (f, cx, cy, k1, k2) while keeping
    // Model::Fisheye, strict monotonicity across the full rim, and preserving detected_cx/cy anchor.
    {
        auto poses_opt = ba_poses;
        auto points_opt = ba_points;
        auto edges_opt = edges;
        CameraModel refined = init_cam;
        BaOptions opts;
        opts.max_iterations = 50;
        opts.second_pass_iterations = 10;
        opts.reject_outliers = false;
        opts.optimize_mono_intrinsics = true;
        opts.optimize_principal_point = true;
        opts.optimize_distortion = true;
        opts.budget_seconds = 5.0;

        const BaStats stats = optimizeBundleAdjustment(
            init_cam, poses_opt, points_opt, edges_opt, {}, opts, {}, &refined, {}, {}, dist_priors);
        ASSERT_TRUE(stats.applied);
        const Calibration& out_cal = refined.monoCalibration();
        EXPECT_EQ(out_cal.model, Calibration::Model::Fisheye);
        EXPECT_NEAR(out_cal.fx, true_cal.fx, 2.0);
        EXPECT_NEAR(out_cal.fy, true_cal.fy, 2.0);
        EXPECT_NEAR(out_cal.cx, true_cal.cx, 1.5);
        EXPECT_NEAR(out_cal.cy, true_cal.cy, 1.5);
        EXPECT_DOUBLE_EQ(out_cal.detected_cx, 500.0);
        EXPECT_DOUBLE_EQ(out_cal.detected_cy, 500.0);
        EXPECT_NEAR(out_cal.k[0], true_cal.k[0], 0.015);
        EXPECT_NEAR(out_cal.k[1], true_cal.k[1], 0.015);
        EXPECT_GE(refined.monotonicLimitForSensor(0), 1.75);
    }

    // Principal point prior + clamp stay anchored to detected_cx/cy even when a prior pass drifted cx.
    {
        Calibration drifted_init = init_cal;
        drifted_init.cx = 565.0; // +65 px away from detected_cx = 500
        drifted_init.cy = 445.0;
        drifted_init.detected_cx = 500.0;
        drifted_init.detected_cy = 500.0;
        const CameraModel drifted_cam = CameraModel::fromMono(drifted_init);
        auto poses_opt = ba_poses;
        auto points_opt = ba_points;
        auto edges_opt = edges;
        CameraModel refined = drifted_cam;
        BaOptions opts;
        opts.max_iterations = 50;
        opts.second_pass_iterations = 10;
        opts.reject_outliers = false;
        opts.optimize_mono_intrinsics = true;
        opts.optimize_principal_point = true;
        opts.optimize_distortion = true;
        opts.budget_seconds = 5.0;

        const BaStats stats = optimizeBundleAdjustment(
            drifted_cam, poses_opt, points_opt, edges_opt, {}, opts, {}, &refined, {}, {}, dist_priors);
        ASSERT_TRUE(stats.applied);
        const Calibration& out_cal = refined.monoCalibration();
        EXPECT_NEAR(out_cal.cx, true_cal.cx, 2.0);
        EXPECT_NEAR(out_cal.cy, true_cal.cy, 2.0);
    }

    // End-to-end SlamEngine::finish() gate test:
    // - Auto circular fisheye unlocks Global BA self-calibration and recovers true focal length.
    // - Supplied fisheye calibration stays strictly locked (bit-identical intrinsics).
    auto run_engine_finish = [&](const Calibration& start_cal) -> Calibration {
        EngineConfig cfg;
        cfg.enable_loop_closure = false;
        cfg.deterministic_ordered_mapping = true;
        cfg.final_global_ba_budget_seconds = 5.0;
        SlamEngine eng(CameraModel::fromMono(start_cal), cfg, {});
        auto& map = eng.map();
        const auto descs = makeDistinctDescriptors(true_points.size(), 4242);

        std::vector<std::shared_ptr<Keyframe>> kfs;
        kfs.reserve(ba_poses.size());
        for (size_t ki = 0; ki < ba_poses.size(); ++ki) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = uint64_t(ki + 1);
            kf->timestamp = double(ki) * 0.2;
            kf->pose_cw = ba_poses[ki].pose_cw;
            kf->mono_camera_index = 0;
            map.addKeyframe(kf);
            kfs.push_back(kf);
        }
        std::vector<uint32_t> lm_ids(true_points.size(), 0);
        for (size_t pi = 0; pi < true_points.size(); ++pi) {
            auto lm = map.createLandmark(ba_points[pi].pos, kfs[0]->id, {0.5f, 0.5f, 0.5f});
            lm_ids[pi] = lm->id;
        }
        const CameraModel start_cam = CameraModel::fromMono(start_cal);
        for (const auto& e : edges) {
            const auto& kf = kfs[size_t(e.pose_idx)];
            const auto b = start_cam.unprojectSensor(0, e.pixel);
            if (!b)
                continue;
            Observation obs;
            obs.pixel = e.pixel;
            obs.bearing_sensor = *b;
            obs.rig_origin = Eigen::Vector3d::Zero();
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            obs.sensor = 0;
            const uint32_t obs_idx = uint32_t(kf->observations.size());
            kf->observations.push_back(obs);
            kf->landmark_ids.push_back(0);
            const auto& d = descs[size_t(e.point_idx)];
            kf->descriptors.insert(kf->descriptors.end(), d.begin(), d.end());
            map.addObservation(kf->id, obs_idx, lm_ids[size_t(e.point_idx)]);
        }
        for (size_t pi = 0; pi < lm_ids.size(); ++pi) {
            if (auto lm = map.getLandmark(lm_ids[pi])) {
                if (lm->observations.size() < 2)
                    map.eraseLandmark(lm_ids[pi], 2);
                else
                    map.updateLandmarkGeometry(*lm);
            }
        }
        for (const auto& kf : kfs) {
            kf->grids[0].build(kf->observations, 0, start_cal.width, start_cal.height);
            map.updateCovisibility(kf->id);
        }
        (void)eng.finish();
        return eng.camera().monoCalibration();
    };

    {
        const Calibration auto_out = run_engine_finish(init_cal);
        EXPECT_EQ(auto_out.model, Calibration::Model::Fisheye);
        EXPECT_NEAR(auto_out.fx, true_cal.fx, 3.0);
        EXPECT_NEAR(auto_out.k[0], true_cal.k[0], 0.02);
    }

    {
        Calibration supplied_init = init_cal;
        supplied_init.source = "Calibration file: explicit_fisheye.json";
        const Calibration supplied_out = run_engine_finish(supplied_init);
        EXPECT_DOUBLE_EQ(supplied_out.fx, supplied_init.fx);
        EXPECT_DOUBLE_EQ(supplied_out.fy, supplied_init.fy);
        EXPECT_DOUBLE_EQ(supplied_out.cx, supplied_init.cx);
        EXPECT_DOUBLE_EQ(supplied_out.cy, supplied_init.cy);
        EXPECT_DOUBLE_EQ(supplied_out.k[0], supplied_init.k[0]);
        EXPECT_DOUBLE_EQ(supplied_out.k[1], supplied_init.k[1]);
    }
}

TEST(SubmapMerge, AutoCircularFisheyeUnificationRespectsCenterAndPreservesSuppliedFisheye) {
    auto make_fisheye = [](double f, double cx, double cy, const std::string& src) {
        Calibration cal;
        cal.model = Calibration::Model::Fisheye;
        cal.width = 1000;
        cal.height = 1000;
        cal.fx = f;
        cal.fy = f;
        cal.cx = cx;
        cal.cy = cy;
        cal.detected_cx = cx;
        cal.detected_cy = cy;
        cal.k = {0.03, -0.01, 0.0, 0.0};
        cal.source = src;
        return cal;
    };

    std::vector<Eigen::Vector3d> pts;
    pts.reserve(120);
    for (int i = 0; i < 120; ++i) {
        const double u = double(i);
        pts.emplace_back(
            -1.8 + 4.4 * std::fmod(u * 0.61803398875, 1.0),
            -1.1 + 2.2 * std::fmod(u * 0.38196601125 + 0.13, 1.0),
            3.2 + 3.2 * std::fmod(u * 0.75487766625 + 0.27, 1.0));
    }
    const auto descs = makeDistinctDescriptors(pts.size(), 9494);
    auto make_pose = [](double x, double yaw) {
        const Eigen::Matrix3d R = expSO3(Eigen::Vector3d(0.0, yaw, 0.0));
        return SE3{R, -(R * Eigen::Vector3d(x, 0.0, 0.0))};
    };
    const std::vector<SE3> poses_a = {make_pose(0.0, 0.0), make_pose(0.35, -0.02), make_pose(0.70, -0.04), make_pose(1.05, -0.06)};
    const std::vector<SE3> poses_b = {make_pose(0.35, -0.02), make_pose(0.70, -0.04), make_pose(1.05, -0.06), make_pose(1.40, -0.08)};

    const std::string auto_src = "Automatic circular fisheye estimate (self-calibrated)";
    const std::string supplied_src = "Calibration file: supplied_fisheye.json";

    auto run_merge = [&](const Calibration& c0, const Calibration& c1) -> CameraModel {
        const CameraModel cam0 = CameraModel::fromMono(c0);
        const CameraModel cam1 = CameraModel::fromMono(c1);
        std::vector<TrackedSubmap> submaps;
        submaps.push_back(buildSyntheticSubmap(0, cam0, poses_a, pts, descs, Sim3{}, 0.05, 7101));
        submaps.push_back(buildSyntheticSubmap(1, cam1, poses_b, pts, descs, Sim3{}, 0.05, 7102));
        SlamMap merged_map;
        CameraModel merged_cam = cam0;
        SubmapMergeOptions mopts;
        mopts.fix_scale = true;
        mopts.min_inliers = 12;
        mopts.run_global_ba = true;
        mopts.global_ba_budget_seconds = 5.0;
        const auto rep = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
        EXPECT_EQ(rep.submaps_merged, 2u);
        return merged_cam;
    };

    // Case 1: two auto circular fisheye clips with matching center & close focal -> unified to 1 camera.
    {
        const auto cam = run_merge(make_fisheye(310.0, 500.0, 500.0, auto_src),
                                   make_fisheye(320.0, 504.0, 498.0, auto_src));
        EXPECT_EQ(cam.monoCameraCount(), 1u);
        EXPECT_EQ(cam.monoCalibration(0).model, Calibration::Model::Fisheye);
    }

    // Case 2: two auto circular fisheye clips with distinct disk centers (>2% shift) -> kept separate.
    {
        const auto cam = run_merge(make_fisheye(310.0, 500.0, 500.0, auto_src),
                                   make_fisheye(315.0, 540.0, 500.0, auto_src));
        EXPECT_EQ(cam.monoCameraCount(), 2u);
    }

    // Case 3: two supplied fisheye clips -> never unified and intrinsics stay locked.
    {
        const Calibration c0 = make_fisheye(310.0, 500.0, 500.0, supplied_src);
        const Calibration c1 = make_fisheye(318.0, 500.0, 500.0, supplied_src);
        const auto cam = run_merge(c0, c1);
        EXPECT_EQ(cam.monoCameraCount(), 2u);
        EXPECT_DOUBLE_EQ(cam.monoCalibration(0).fx, c0.fx);
        EXPECT_DOUBLE_EQ(cam.monoCalibration(1).fx, c1.fx);
    }
}

TEST(SubmapMerge, HeterogeneousCalibratedFisheyeFirstUnifiesMixedPinholeAndRadialAutoClips) {
    Calibration fish_cal = makePinhole(1280, 960, 520.0);
    fish_cal.model = Calibration::Model::Fisheye;
    fish_cal.k = {0.15, 0.13, -0.09, 0.004};
    fish_cal.source = "Embedded calibration";
    const CameraModel fish_cam = CameraModel::fromMono(fish_cal);

    Calibration true_persp = makePinhole(1280, 720, 820.0);
    true_persp.model = Calibration::Model::RadialTangential;
    true_persp.k = {-0.03, 0.008, 0.0, 0.0};
    true_persp.source = "Automatic pinhole (estimated FOV)";
    const CameraModel true_persp_cam = CameraModel::fromMono(true_persp);

    std::mt19937_64 rng(20261215);
    std::uniform_real_distribution<double> ux(-3.0, 5.0);
    std::uniform_real_distribution<double> uy(-1.8, 1.8);
    std::uniform_real_distribution<double> uz(4.5, 9.0);
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(160);
    for (size_t i = 0; i < 160; ++i)
        pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs = makeDistinctDescriptors(pts.size(), 556677);

    std::vector<SE3> all_poses;
    for (int k = 0; k < 14; ++k) {
        const double x = double(k) * 0.30;
        const double yaw = -0.045 * double(k - 6);
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d center(x, 0.16 * std::sin(double(k) * 0.7), 0.10 * std::cos(double(k) * 0.5));
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        all_poses.push_back(SE3{R_cw, -(R_cw * center)});
    }
    const std::vector<SE3> poses_fish(all_poses.begin(), all_poses.begin() + 8);
    const std::vector<SE3> poses_short(all_poses.begin() + 2, all_poses.begin() + 8);
    const std::vector<SE3> poses_long(all_poses.begin() + 4, all_poses.end());

    // Submap 0 is calibrated fisheye (slot 0); submap 1 is a shorter auto-pinhole clip that stayed
    // Pinhole (k1=k2=0, f=800); submap 2 is a longer clip that reached RadialTangential (f=845).
    Calibration auto_short = makePinhole(1280, 720, 800.0);
    auto_short.model = Calibration::Model::Pinhole;
    auto_short.source = "Automatic pinhole (estimated FOV)";

    Calibration auto_long = makePinhole(1280, 720, 845.0);
    auto_long.model = Calibration::Model::RadialTangential;
    auto_long.k = {-0.008, 0.002, 0.0, 0.0};
    auto_long.source = "Automatic pinhole (estimated FOV)";

    std::vector<TrackedSubmap> submaps;
    submaps.push_back(buildSyntheticSubmap(0, fish_cam, poses_fish, pts, descs, Sim3{}, 0.1, 8101));
    submaps.push_back(buildSyntheticSubmap(1, true_persp_cam, poses_short, pts, descs, Sim3{}, 0.1, 8102));
    submaps.push_back(buildSyntheticSubmap(2, true_persp_cam, poses_long, pts, descs, Sim3{}, 0.1, 8103));
    submaps[1].camera = CameraModel::fromMono(auto_short);
    submaps[2].camera = CameraModel::fromMono(auto_long);

    SlamMap merged_map;
    CameraModel merged_cam = submaps[0].camera;
    SubmapMergeOptions mopts;
    mopts.fix_scale = true;
    mopts.min_inliers = 12;
    mopts.run_global_ba = true;
    mopts.global_ba_budget_seconds = 15.0;

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    ASSERT_EQ(report.submaps_merged, 3u);
    EXPECT_TRUE(report.ba_applied);
    ASSERT_EQ(merged_cam.monoCameraCount(), 2u);
    EXPECT_TRUE(merged_cam.isFisheye(0));
    EXPECT_FALSE(merged_cam.isFisheye(1));

    // Calibrated fisheye in slot 0 must stay bit-for-bit locked.
    EXPECT_DOUBLE_EQ(merged_cam.monoCalibration(0).fx, fish_cal.fx);
    EXPECT_DOUBLE_EQ(merged_cam.monoCalibration(0).fy, fish_cal.fy);
    EXPECT_DOUBLE_EQ(merged_cam.monoCalibration(0).cx, fish_cal.cx);
    EXPECT_DOUBLE_EQ(merged_cam.monoCalibration(0).cy, fish_cal.cy);
    EXPECT_DOUBLE_EQ(merged_cam.monoCalibration(0).k[0], fish_cal.k[0]);

    // Unified auto-pinhole slot 1 starts at 845 px (longer clip) and BA must pull focal & k1 back to truth.
    const Calibration& refined = merged_cam.monoCalibration(1);
    EXPECT_NEAR(refined.fx, 820.0, 10.0);
    EXPECT_NEAR(refined.k[0], -0.03, 0.015);
    for (const uint32_t kid : merged_map.keyframe_order) {
        const auto kf = merged_map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        EXPECT_EQ(kf->mono_camera_index, kf->clip_id == 0 ? 0u : 1u);
        for (const auto& obs : kf->observations)
            EXPECT_EQ(obs.sensor, unsigned(kf->mono_camera_index));
    }
}

TEST(SubmapMerge, PerBodyNominalEmbeddedFisheyeSeparatesAndRefinesDistinctBodies) {
    auto make_nominal_fisheye = [](const std::string& serial) {
        Calibration c = makePinhole(1280, 960, 520.0);
        c.model = Calibration::Model::Fisheye;
        c.k = {0.1551, 0.1371, -0.0939, 0.0042};
        c.source = "Embedded fisheye calibration";
        c.device_serial = serial;
        c.centered_principal_point = true;
        return c;
    };

    const Calibration nom_a = make_nominal_fisheye("BODY_ALPHA_01");
    const Calibration nom_b = make_nominal_fisheye("BODY_BETA_02");
    Calibration supplied_file = nom_a;
    supplied_file.source = "Calibration file: custom.json";
    EXPECT_TRUE(nom_a.isNominalEmbeddedFisheye());
    EXPECT_TRUE(nom_b.isNominalEmbeddedFisheye());
    EXPECT_FALSE(supplied_file.isNominalEmbeddedFisheye());

    // CameraModel deduplicates identical device_serial clips while separating distinct physical units.
    {
        CameraModel cm = CameraModel::fromMono(nom_a);
        EXPECT_EQ(cm.addMonoCalibration(nom_a), 0u);
        EXPECT_EQ(cm.addMonoCalibration(nom_b), 1u);
        EXPECT_EQ(cm.addMonoCalibration(nom_b), 1u);
        EXPECT_EQ(cm.monoCameraCount(), 2u);
    }

    // Ground-truth physical units share identical nominal factory parameters but differ in focal and
    // principal point by manufacturing tolerances (at 1280x960 working resolution, +/-3 px corresponds
    // to +/-9 px at 4K).
    Calibration true_a = nom_a;
    true_a.fx = true_a.fy = 525.0;
    true_a.cx = 643.0;
    true_a.cy = 477.0;
    true_a.k[0] = 0.160;

    Calibration true_b = nom_b;
    true_b.fx = true_b.fy = 515.0;
    true_b.cx = 637.0;
    true_b.cy = 483.0;
    true_b.k[0] = 0.150;

    const CameraModel true_cam_a = CameraModel::fromMono(true_a);
    const CameraModel true_cam_b = CameraModel::fromMono(true_b);

    std::mt19937_64 rng(20261216);
    std::uniform_real_distribution<double> ux(-3.2, 5.4);
    std::uniform_real_distribution<double> uy(-2.0, 2.0);
    std::uniform_real_distribution<double> uz(3.8, 8.8);
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(220);
    for (size_t i = 0; i < 220; ++i)
        pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs = makeDistinctDescriptors(pts.size(), 778899);

    std::vector<SE3> all_poses;
    for (int k = 0; k < 20; ++k) {
        const double x = double(k) * 0.24;
        const double yaw = -0.05 * double(k - 9);
        const double pitch = 0.04 * std::sin(double(k) * 0.6);
        const Eigen::Matrix3d R_wc =
            (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX()))
                .toRotationMatrix();
        const Eigen::Vector3d center(x, 0.22 * std::sin(double(k) * 0.5), 0.18 * std::cos(double(k) * 0.4));
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        all_poses.push_back(SE3{R_cw, -(R_cw * center)});
    }

    const std::vector<SE3> poses_a0(all_poses.begin(), all_poses.begin() + 10);
    const std::vector<SE3> poses_a1(all_poses.begin() + 6, all_poses.begin() + 14);
    const std::vector<SE3> poses_b0(all_poses.begin() + 4, all_poses.end());

    // Submaps 0 and 1 come from body A; submap 2 comes from body B. All start from the shared
    // factory-nominal calibration.
    std::vector<TrackedSubmap> submaps;
    submaps.push_back(buildSyntheticSubmap(0, true_cam_a, poses_a0, pts, descs, Sim3{}, 0.08, 9101));
    submaps.push_back(buildSyntheticSubmap(1, true_cam_a, poses_a1, pts, descs, Sim3{}, 0.08, 9102));
    submaps.push_back(buildSyntheticSubmap(2, true_cam_b, poses_b0, pts, descs, Sim3{}, 0.08, 9103));
    submaps[0].camera = CameraModel::fromMono(nom_a);
    submaps[1].camera = CameraModel::fromMono(nom_a);
    submaps[2].camera = CameraModel::fromMono(nom_b);

    SlamMap merged_map;
    CameraModel merged_cam = submaps[0].camera;
    SubmapMergeOptions mopts;
    mopts.fix_scale = true;
    mopts.min_inliers = 12;
    mopts.run_global_ba = true;
    mopts.global_ba_budget_seconds = 15.0;

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    ASSERT_EQ(report.submaps_merged, 3u);
    EXPECT_TRUE(report.ba_applied);
    ASSERT_EQ(merged_cam.monoCameraCount(), 2u);

    const Calibration& ref_a = merged_cam.monoCalibration(0);
    const Calibration& ref_b = merged_cam.monoCalibration(1);
    EXPECT_EQ(ref_a.device_serial, "BODY_ALPHA_01");
    EXPECT_EQ(ref_b.device_serial, "BODY_BETA_02");

    // Both bodies must converge cleanly toward their physical principal points and relative focal lengths.
    EXPECT_NEAR(ref_a.cx, true_a.cx, 1.5);
    EXPECT_NEAR(ref_a.cy, true_a.cy, 1.5);
    EXPECT_NEAR(ref_b.cx, true_b.cx, 1.5);
    EXPECT_NEAR(ref_b.cy, true_b.cy, 1.5);
    EXPECT_NEAR(ref_a.fx, true_a.fx, 3.0);
    EXPECT_NEAR(ref_b.fx, true_b.fx, 3.0);
    EXPECT_GT(ref_a.cx, ref_b.cx + 3.5);
    EXPECT_LT(ref_a.cy, ref_b.cy - 3.5);
    EXPECT_GT(ref_a.fx, ref_b.fx + 5.0);
}

TEST(SubmapMerge, RobustAutoPinholeClusteringAbsorbsUnlockedOutliersAndSeparatesBodies) {
    auto make_auto = [](double fx, Calibration::Model model, const std::string& serial = {}) {
        Calibration c = makePinhole(1280, 960, fx);
        c.model = model;
        if (model == Calibration::Model::RadialTangential)
            c.k = {-0.004, 0.001, 0.0, 0.0};
        c.source = "Automatic pinhole estimate";
        c.device_serial = serial;
        return c;
    };

    std::mt19937_64 rng(20261217);
    std::uniform_real_distribution<double> ux(-2.8, 4.8);
    std::uniform_real_distribution<double> uy(-1.6, 1.6);
    std::uniform_real_distribution<double> uz(4.0, 8.5);
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(180);
    for (size_t i = 0; i < 180; ++i)
        pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs = makeDistinctDescriptors(pts.size(), 664422);

    std::vector<SE3> poses;
    for (int k = 0; k < 12; ++k) {
        const double x = double(k) * 0.25;
        const double yaw = -0.04 * double(k - 5);
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d center(x, 0.12 * std::sin(double(k) * 0.6), 0.10 * std::cos(double(k) * 0.4));
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        poses.push_back(SE3{R_cw, -(R_cw * center)});
    }
    const std::vector<SE3> p0(poses.begin(), poses.begin() + 7);
    const std::vector<SE3> p1(poses.begin() + 2, poses.begin() + 9);
    const std::vector<SE3> p2(poses.begin() + 4, poses.begin() + 10);
    const std::vector<SE3> p3(poses.begin() + 5, poses.end());

    // Case 1: Serial-free auto-pinhole clips where one short un-locked Pinhole clip (900, +10.4%
    // over converged 815) previously tripped the all-or-nothing 8% gate, while a distinct narrow
    // lens (1320) must remain separate -> 2 cameras total.
    {
        const CameraModel cam0 = CameraModel::fromMono(make_auto(815.0, Calibration::Model::RadialTangential));
        const CameraModel cam1 = CameraModel::fromMono(make_auto(825.0, Calibration::Model::RadialTangential));
        const CameraModel cam2 = CameraModel::fromMono(make_auto(900.0, Calibration::Model::Pinhole));
        const CameraModel cam3 = CameraModel::fromMono(make_auto(1320.0, Calibration::Model::RadialTangential));
        std::vector<TrackedSubmap> submaps;
        submaps.push_back(buildSyntheticSubmap(0, cam0, p0, pts, descs, Sim3{}, 0.08, 9301));
        submaps.push_back(buildSyntheticSubmap(1, cam1, p1, pts, descs, Sim3{}, 0.08, 9302));
        submaps.push_back(buildSyntheticSubmap(2, cam2, p2, pts, descs, Sim3{}, 0.08, 9303));
        submaps.push_back(buildSyntheticSubmap(3, cam3, p3, pts, descs, Sim3{}, 0.08, 9304));

        SlamMap merged_map;
        CameraModel merged_cam = submaps[0].camera;
        SubmapMergeOptions mopts;
        mopts.fix_scale = true;
        mopts.min_inliers = 12;
        mopts.run_global_ba = true;
        mopts.global_ba_budget_seconds = 10.0;
        const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
        ASSERT_EQ(report.submaps_merged, 4u);
        ASSERT_EQ(merged_cam.monoCameraCount(), 2u);
        EXPECT_EQ(merged_cam.monoCalibration(0).model, Calibration::Model::RadialTangential);
        EXPECT_NEAR(merged_cam.monoCalibration(1).fx / merged_cam.monoCalibration(0).fx, 1320.0 / 820.0, 0.10);
        for (const uint32_t kid : merged_map.keyframe_order) {
            const auto kf = merged_map.getKeyframe(kid);
            ASSERT_NE(kf, nullptr);
            EXPECT_EQ(kf->mono_camera_index, kf->clip_id == 3 ? 1u : 0u);
        }
    }

    // Case 2: Auto-pinhole clips with per-body hardware serials (BODY_A x2 including an un-locked
    // short clip at 905, BODY_B x2) must unify per physical body into 2 cameras rather than
    // collapsing across bodies or fragmenting into 4.
    {
        const CameraModel cam_a0 = CameraModel::fromMono(make_auto(815.0, Calibration::Model::RadialTangential, "BODY_A"));
        const CameraModel cam_a1 = CameraModel::fromMono(make_auto(905.0, Calibration::Model::Pinhole, "BODY_A"));
        const CameraModel cam_b0 = CameraModel::fromMono(make_auto(818.0, Calibration::Model::RadialTangential, "BODY_B"));
        const CameraModel cam_b1 = CameraModel::fromMono(make_auto(824.0, Calibration::Model::RadialTangential, "BODY_B"));
        std::vector<TrackedSubmap> submaps;
        submaps.push_back(buildSyntheticSubmap(0, cam_a0, p0, pts, descs, Sim3{}, 0.08, 9401));
        submaps.push_back(buildSyntheticSubmap(1, cam_a1, p1, pts, descs, Sim3{}, 0.08, 9402));
        submaps.push_back(buildSyntheticSubmap(2, cam_b0, p2, pts, descs, Sim3{}, 0.08, 9403));
        submaps.push_back(buildSyntheticSubmap(3, cam_b1, p3, pts, descs, Sim3{}, 0.08, 9404));

        SlamMap merged_map;
        CameraModel merged_cam = submaps[0].camera;
        SubmapMergeOptions mopts;
        mopts.fix_scale = true;
        mopts.min_inliers = 12;
        mopts.run_global_ba = true;
        mopts.global_ba_budget_seconds = 10.0;
        const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
        ASSERT_EQ(report.submaps_merged, 4u);
        ASSERT_EQ(merged_cam.monoCameraCount(), 2u);
        EXPECT_EQ(merged_cam.monoCalibration(0).device_serial, "BODY_A");
        EXPECT_EQ(merged_cam.monoCalibration(1).device_serial, "BODY_B");
        EXPECT_EQ(merged_cam.monoCalibration(0).model, Calibration::Model::RadialTangential);
        EXPECT_EQ(merged_cam.monoCalibration(1).model, Calibration::Model::RadialTangential);
        for (const uint32_t kid : merged_map.keyframe_order) {
            const auto kf = merged_map.getKeyframe(kid);
            ASSERT_NE(kf, nullptr);
            EXPECT_EQ(kf->mono_camera_index, kf->clip_id < 2 ? 0u : 1u);
        }
    }
}

TEST(EmbeddedGpsMotion, FlightScaleUsesClipTimeAndRejectsTurnsStopsAndSparseCoverage) {
    RecordingMetadata metadata;
    auto& track = metadata.flight_tracks.emplace_back();
    SlamMap map;
    const auto camera = CameraModel::fromMono(makePinhole());
    // Clip-local t starts at 2.25 s. Speed = 2 + t, so the exact integrated
    // distance is quadratic. Neither whole cues nor global timestamps suffice.
    for (int i = 0; i <= 20; ++i)
        track.push_back({double(i), {}, {}, 2.0 + i, 0.0});
    for (int i = 0; i <= 16; ++i) {
        auto kf = map.addKeyframe(std::make_shared<Keyframe>());
        const double t = 2.25 + i;
        kf->timestamp = 200.0 + t;
        kf->source_local_timestamp = t;
        kf->pose_cw.t.x() = -(2.0 * t + 0.5 * t * t) / 4.0;
    }
    const auto scale = estimateFlightAlignment(map, camera, metadata, {});
    ASSERT_TRUE(scale);
    EXPECT_NEAR(scale->meters_per_unit, 4.0, 1e-10);
    auto& mid = *map.getKeyframe(2);
    mid.erased = true;
    EXPECT_FALSE(estimateFlightAlignment(map, camera, metadata, {}));
    mid.erased = false;
    mid.pose_cw.t.y() = 10.0;
    EXPECT_FALSE(estimateFlightAlignment(map, camera, metadata, {}));
    mid.pose_cw.t.y() = 0.0;
    track[3].horizontal_speed_mps = 0.0;
    EXPECT_FALSE(estimateFlightAlignment(map, camera, metadata, {}));
    track[3].horizontal_speed_mps = 5.0;
    map.getKeyframe(17)->source_local_timestamp += 3.0;
    EXPECT_FALSE(estimateFlightAlignment(map, camera, metadata, {}));
}

TEST(EmbeddedGpsMotion, ShortFlightSegmentMustConfirmAnIndependentlySupportedScale) {
    RecordingMetadata metadata;
    auto& track = metadata.flight_tracks.emplace_back();
    SlamMap map;
    const auto camera = CameraModel::fromMono(makePinhole());
    for (int i = 0; i < 22; ++i) {
        track.push_back({double(i), {}, {}, 5.0, 0.0});
        auto kf = map.addKeyframe(std::make_shared<Keyframe>());
        kf->spanning_root = i < 17 ? 1 : 18;
        kf->source_local_timestamp = i;
        kf->pose_cw.t.x() = -double(i);
    }
    // Two straight windows alone cannot establish the scale after a reset.
    auto estimate = [&] { return estimateFlightAlignment(map, camera, metadata, {}); };
    EXPECT_FALSE(estimate());
    auto link = [&](uint32_t a, uint32_t b, uint32_t count) {
        map.getKeyframe(a)->covisibility[b] = count;
        map.getKeyframe(b)->covisibility[a] = count;
    };
    link(18, 17, 24);
    link(19, 17, 24);
    link(19, 16, 1);
    EXPECT_FALSE(estimate()); // One external view and a weak fallback edge.
    link(19, 16, 24);
    const auto scale = estimate();
    ASSERT_TRUE(scale);
    EXPECT_NEAR(scale->meters_per_unit, 5.0, 1e-10);
    track[20].horizontal_speed_mps = 10.0;
    EXPECT_FALSE(estimate()); // An inconsistent window vetoes the result.
    track[20].horizontal_speed_mps = 5.0;
    track[1].horizontal_speed_mps.reset();
    EXPECT_FALSE(estimate()); // The short segment cannot supply a missing vote.
    track[1].horizontal_speed_mps = 5.0;
    for (int i = 22; i < 27; ++i) {
        track.push_back({double(i), {}, {}, 5.0, 0.0});
        auto kf = map.addKeyframe(std::make_shared<Keyframe>());
        kf->spanning_root = 23;
        kf->source_local_timestamp = i;
        kf->pose_cw.t.x() = -double(i);
    }
    link(23, 21, 24);
    link(24, 22, 24);
    EXPECT_FALSE(estimate()); // A chain of short segments is not independent support.
    link(23, 16, 24);
    link(24, 17, 24);
    EXPECT_TRUE(estimate());
}

TEST(EmbeddedGpsMotion, FlightHeightNeedsConsistentIndependentThreeDimensionalTracks) {
    RecordingMetadata metadata;
    SlamMap map;
    const auto camera = CameraModel::fromMono(makePinhole());
    const Eigen::Matrix3d rotation = Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitX()).toRotationMatrix();
    // Two helical climbs with different local altitude datums and origins.
    for (uint32_t clip = 0; clip < 2; ++clip) {
        auto& track = metadata.flight_tracks.emplace_back();
        for (int i = 0; i <= 80; ++i) {
            track.push_back({double(i), {}, 300.0 * clip + i, 1.2, 1.0});
            auto kf = map.addKeyframe(std::make_shared<Keyframe>());
            kf->clip_id = clip;
            kf->source_local_timestamp = i;
            const Eigen::Vector3d center(12 * std::cos(i * 0.1) + 60 * clip, 12 * std::sin(i * 0.1), i);
            kf->pose_cw.t = -rotation * center / 5.0;
        }
    }
    const auto fit = estimateFlightAlignment(map, camera, metadata, {});
    ASSERT_TRUE(fit);
    EXPECT_NEAR(fit->meters_per_unit, 5.0, 0.02);
    const auto& g = fit->gravity;
    ASSERT_TRUE(g.available);
    EXPECT_EQ(g.source, GravitySource::FlightHeight);
    const glm::dvec3 down(0, std::sin(0.7), -std::cos(0.7));
    EXPECT_LT(glm::length(g.down_map - down), 1e-6);
    EXPECT_LT(glm::length(gravityOutputRotation(g, true) * down - glm::dvec3(0, 1, 0)), 1e-6);
    EXPECT_EQ(gravityOutputRotation(g, false), glm::dmat3(1));

    auto reject_height = [&](const RecordingMetadata& invalid) {
        const auto result = estimateFlightAlignment(map, camera, invalid, {});
        ASSERT_TRUE(result);
        EXPECT_FALSE(result->gravity.available);
    };
    auto bad = metadata;
    for (auto& sample : bad.flight_tracks.back())
        sample.relative_height_m = 0.0;
    reject_height(bad);
    bad = metadata;
    for (auto& sample : bad.flight_tracks.front())
        if (sample.time_s > 40.0)
            sample.relative_height_m = 80.0 - sample.time_s;
    reject_height(bad);
    bad = metadata;
    for (auto& sample : bad.flight_tracks.back())
        sample.relative_height_m.reset();
    reject_height(bad);
    bad = metadata;
    for (auto& track : bad.flight_tracks)
        for (auto& sample : track)
            sample.relative_height_m = -sample.time_s;
    reject_height(bad); // A perfect inverted fit contradicts signed climb speed.
    bad = metadata;
    for (auto& track : bad.flight_tracks)
        for (auto& sample : track)
            sample.relative_height_m = sample.time_s + 0.85 * std::cos(0.65 * sample.time_s);
    reject_height(bad); // Small relative to the climb, large on the weakest axis.
    // A tilted plane can perfectly predict height but cannot determine up.
    for (auto& [id, kf] : map.keyframes) {
        const double t = kf->source_local_timestamp;
        kf->pose_cw.t = -rotation * Eigen::Vector3d(1.2 * t, 3 * std::sin(0.1 * t), t) / 5.0;
    }
    reject_height(metadata);
}

TEST(EmbeddedGpsMotion, FlightSpeedSetsOneScaleForTheFinishedMapAndTrackedCameras) {
    RecordingMetadata metadata;
    const auto camera = CameraModel::fromMono(makePinhole());
    SlamEngine engine(camera, EngineConfig{.deterministic_ordered_mapping = true}, {});
    auto& map = engine.map();
    for (uint32_t clip = 0; clip < 2; ++clip) {
        auto& samples = metadata.flight_tracks.emplace_back();
        for (int i = 0; i <= 12; ++i) {
            // Same local times, different speeds. The distance from home is constant.
            const double rate = clip == 0 ? 1.0 : 2.0;
            samples.push_back({double(i), 50.0, {}, 3.0 * rate, -4.0 * rate});
            auto kf = map.addKeyframe(std::make_shared<Keyframe>());
            kf->frame_id = 100 * clip + 2 * i;
            kf->timestamp = 100.0 * clip + i;
            kf->clip_id = clip;
            kf->source_local_timestamp = i;
            kf->pose_cw.t.x() = -(100.0 * clip + i * rate);
            kf->map_units_per_meter = 0.2;
            map.recordTrackedPose(kf->frame_id, kf->timestamp, kf->id, kf->pose_cw, i == 0, clip);
            if (i < 12) {
                auto mid = kf->pose_cw;
                mid.t.x() -= 0.5 * rate;
                mid.t.y() = 0.125;
                map.recordTrackedPose(kf->frame_id + 1, kf->timestamp + 0.5, kf->id, mid, false, clip);
            }
        }
    }
    auto point = map.createLandmark({1, 2, 3}, 1, {});
    auto before = map.resolveTrajectoryPoses();
    const auto version = map.geometry_version;
    auto reject = [&](const RecordingMetadata& invalid) {
        EXPECT_FALSE(estimateFlightAlignment(map, camera, invalid, {}));
        EXPECT_EQ(map.geometry_version, version);
        EXPECT_DOUBLE_EQ(point->position.z(), 3);
        EXPECT_DOUBLE_EQ(map.getKeyframe(2)->pose_cw.t.x(), -1);
    };
    reject({});
    auto bad = metadata;
    for (auto& sample : bad.flight_tracks.back())
        sample.vertical_speed_mps = 0.0;
    reject(bad); // Neither clip can impose its scale on the other.
    bad = metadata;
    bad.flight_tracks.back().erase(bad.flight_tracks.back().begin() + 2, bad.flight_tracks.back().end() - 2);
    reject(bad);
    bad = metadata;
    bad.flight_tracks.front()[4].time_s = 3.0;
    reject(bad);
    bad = metadata;
    for (auto& sample : bad.flight_tracks.front())
        sample.horizontal_speed_mps.reset();
    reject(bad);
    std::stop_source stop;
    stop.request_stop();
    EXPECT_FALSE(estimateFlightAlignment(map, camera, metadata, stop.get_token()));
    EXPECT_FALSE(estimateFlightAlignment(map, CameraModel::fromRig({}), metadata, {}));
    map.getKeyframe(1)->spanning_root = 9;
    reject(metadata);
    map.getKeyframe(1)->spanning_root = 1;
    map.getKeyframe(1)->motion.position_enu = Eigen::Vector3d::Zero();
    reject(metadata);
    map.getKeyframe(1)->motion.position_enu.reset();

    metadata.flight_tracks.front()[1].horizontal_speed_mps = 30.0; // Single outlier.
    const auto scale = estimateFlightAlignment(map, camera, metadata, {});
    ASSERT_TRUE(scale);
    engine.rescaleWorld(scale->meters_per_unit);
    EXPECT_EQ(map.geometry_version, version + 1);
    EXPECT_TRUE(map.publication_reset);
    EXPECT_DOUBLE_EQ(point->position.z(), 15);
    EXPECT_DOUBLE_EQ(map.getKeyframe(2)->map_units_per_meter, 1);
    const auto after = map.resolveTrajectoryPoses();
    ASSERT_EQ(before.size(), after.size());
    for (size_t i = 0; i < before.size(); ++i) {
        EXPECT_TRUE(after[i].t.isApprox(before[i].t * 5.0));
        EXPECT_TRUE(after[i].R.isApprox(before[i].R));
        EXPECT_TRUE(map.resolvePose(map.trajectory[i]).t.isApprox(after[i].t));
    }
    EXPECT_FALSE(estimateFlightAlignment(map, camera, metadata, {}));
    EXPECT_EQ(map.geometry_version, version + 1);
}

TEST(EmbeddedGpsMotion, CaptureMotionParsesEnuInterpolatesAndSharesOriginAcrossClips) {
    constexpr double kLat0 = 10.0;
    constexpr double kLon0 = 20.0;
    constexpr double kAlt0 = 100.0;
    constexpr double kDegToRad = std::numbers::pi / 180.0;
    constexpr double kWgs84A = 6378137.0;
    constexpr double kWgs84F = 1.0 / 298.257223563;
    constexpr double kWgs84E2 = kWgs84F * (2.0 - kWgs84F);
    const double lat0_rad = kLat0 * kDegToRad;
    const double s_lat = std::sin(lat0_rad);
    const double c_lat = std::cos(lat0_rad);
    const double rn = kWgs84A / std::sqrt(1.0 - kWgs84E2 * s_lat * s_lat);
    const double rm = rn * (1.0 - kWgs84E2) / (1.0 - kWgs84E2 * s_lat * s_lat);

    auto make_fix = [&](double unix_s, char fix, double east_m, double north_m, double up_m) {
        InsvGpsSample s;
        s.unix_timestamp = unix_s;
        s.fix = fix;
        s.latitude_degrees = kLat0 + north_m / (rm * kDegToRad);
        s.longitude_degrees = kLon0 + east_m / (rn * c_lat * kDegToRad);
        s.altitude_m = kAlt0 + up_m;
        return s;
    };

    const double base_unix = 1700000000.0;
    auto insv0 = std::make_shared<InsvMetadata>();
    insv0->maker.emplace();
    insv0->maker->first_gps_timestamp_raw = static_cast<uint64_t>((base_unix + 1.5) * 1000.0);
    insv0->gps.usable_fix_present = true;
    auto& s0 = insv0->gps.samples;
    s0.push_back(make_fix(base_unix - 1.0, 'V', 999.0, 999.0, 999.0));
    {
        InsvGpsSample null_island;
        null_island.unix_timestamp = base_unix - 0.5;
        null_island.fix = 'A';
        s0.push_back(null_island);
    }
    s0.push_back(make_fix(base_unix + 0.0, 'A', 0.0, 0.0, 0.0));
    s0.push_back(make_fix(base_unix + 0.0, 'A', 0.0, 0.0, 0.0));
    s0.push_back(make_fix(base_unix + 0.0, 'A', 0.0, 0.0, 0.0));
    s0.push_back(make_fix(base_unix + 1.6, 'A', 10.0, 20.0, 2.0));
    s0.push_back(make_fix(base_unix + 3.2, 'A', 30.0, 40.0, 6.0));
    s0.push_back(make_fix(base_unix + 4.8, 'A', 50.0, 60.0, 10.0));
    s0.push_back(make_fix(base_unix + 16.8, 'A', 90.0, 100.0, 14.0));
    insv0->gps.acquired_count = 7;
    RecordingMetadata meta0;
    meta0.insta360 = insv0;

    {
        CaptureMotion disabled(/*enabled=*/false, &meta0, nullptr);
        const auto m = disabled.frame(0.9);
        EXPECT_FALSE(m.position_enu.has_value());
        EXPECT_EQ(m.gps_track, nullptr);
    }

    CaptureMotion cm(/*enabled=*/true, &meta0, nullptr);
    const auto m_mid = cm.frame(0.9);
    ASSERT_TRUE(m_mid.position_enu.has_value());
    ASSERT_NE(m_mid.gps_track, nullptr);
    EXPECT_NEAR(m_mid.position_enu->x(), 20.0, 0.05);
    EXPECT_NEAR(m_mid.position_enu->y(), 30.0, 0.05);
    EXPECT_NEAR(m_mid.position_enu->z(), 4.0, 0.05);

    EXPECT_FALSE(cm.frame(9.3).position_enu.has_value());
    EXPECT_FALSE(cm.frame(30.0).position_enu.has_value());
    EXPECT_FALSE(m_mid.gps_track->positionAt(-2.0, /*allow_extrapolation=*/false).has_value());

    const auto m_override = cm.frame(0.9, std::nullopt, glm::dvec3(1.0, 2.0, 3.0));
    ASSERT_TRUE(m_override.position_enu.has_value());
    EXPECT_NEAR(m_override.position_enu->x(), 1.0, 1e-9);
    EXPECT_EQ(m_override.gps_track, nullptr);

    // Header timestamp units: seconds and microseconds.
    for (const uint64_t raw_ts : {static_cast<uint64_t>(base_unix), static_cast<uint64_t>(base_unix * 1e6)}) {
        auto insv_u = std::make_shared<InsvMetadata>();
        insv_u->maker.emplace();
        insv_u->maker->first_gps_timestamp_raw = raw_ts;
        insv_u->gps.usable_fix_present = true;
        insv_u->gps.samples.push_back(make_fix(base_unix + 0.0, 'A', 0.0, 0.0, 0.0));
        insv_u->gps.samples.push_back(make_fix(base_unix + 2.0, 'A', 20.0, 0.0, 0.0));
        insv_u->gps.acquired_count = 2;
        RecordingMetadata meta_u;
        meta_u.insta360 = insv_u;
        CaptureMotion cm_u(/*enabled=*/true, &meta_u, nullptr);
        const auto mu = cm_u.frame(1.0);
        ASSERT_TRUE(mu.position_enu.has_value());
        EXPECT_NEAR(mu.position_enu->x(), 10.0, 0.05);
    }

    // Cold-start late-fix GPS tracks covering <75% of total_time_raw must be rejected both when
    // unanchored and when header timestamp equals the first fix (no independent video t=0 anchor).
    for (const bool with_first_fix_header : {false, true}) {
        auto insv_late = std::make_shared<InsvMetadata>();
        insv_late->maker.emplace();
        insv_late->maker->total_time_raw = 120;
        if (with_first_fix_header)
            insv_late->maker->first_gps_timestamp_raw = static_cast<uint64_t>((base_unix + 90.0) * 1000.0);
        insv_late->gps.usable_fix_present = true;
        insv_late->gps.samples.push_back(make_fix(base_unix + 90.0, 'A', 0.0, 0.0, 0.0));
        insv_late->gps.samples.push_back(make_fix(base_unix + 120.0, 'A', 30.0, 0.0, 0.0));
        insv_late->gps.acquired_count = 2;
        RecordingMetadata meta_late;
        meta_late.insta360 = insv_late;
        CaptureMotion cm_late(/*enabled=*/true, &meta_late, nullptr);
        EXPECT_EQ(cm_late.frame(10.0).gps_track, nullptr);
    }

    // Second clip with bogus first_gps_timestamp_raw=0 falls back to first fix and shares Clip 0 ENU origin.
    auto insv1 = std::make_shared<InsvMetadata>();
    insv1->maker.emplace();
    insv1->maker->first_gps_timestamp_raw = 0;
    insv1->gps.usable_fix_present = true;
    insv1->gps.samples.push_back(make_fix(base_unix + 500.0, 'A', 120.0, -30.0, 8.0));
    insv1->gps.samples.push_back(make_fix(base_unix + 502.0, 'A', 130.0, -20.0, 10.0));
    insv1->gps.acquired_count = 2;
    RecordingMetadata meta1;
    meta1.insta360 = insv1;

    cm.resetForClip(/*time_offset=*/60.0, &meta1, nullptr);
    const auto m_clip1 = cm.frame(61.0);
    ASSERT_TRUE(m_clip1.position_enu.has_value());
    EXPECT_NEAR(m_clip1.position_enu->x(), 125.0, 0.1);
    EXPECT_NEAR(m_clip1.position_enu->y(), -25.0, 0.1);
    EXPECT_NEAR(m_clip1.position_enu->z(), 9.0, 0.05);
}

TEST(EmbeddedGpsMotion, SlamEngineRecoversGpsTimeOffsetAndRescalesToMetricMeters) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 640;
    cal.height = 480;
    cal.fx = 480.0;
    cal.fy = 480.0;
    cal.cx = 320.0;
    cal.cy = 240.0;
    cal.source = "Calibration file: unit_test_metric_gps.json";

    const CameraModel cam = CameraModel::fromMono(cal);
    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = true;
    cfg.enable_loop_closure = false;
    cfg.final_global_ba_budget_seconds = 4.0;
    std::stop_source stop;
    SlamEngine eng(cam, cfg, stop.get_token());

    // Curved 3D metric trajectory (40s, ~110m span) rotated relative to ENU so Sim(3) & dt are both well-conditioned.
    const double true_scale_inv = 0.15; // map initially at 0.15 units/meter (needs 6.667x rescale to 1.0 m/unit)
    const double true_dt_shift = -0.80; // gps_track(t - 0.80) == true_enu(t)
    const Eigen::Matrix3d R_enu_from_world =
        Eigen::AngleAxisd(0.65, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
        Eigen::AngleAxisd(0.12, Eigen::Vector3d::UnitX()).toRotationMatrix();
    const Eigen::Vector3d t_enu_offset(15.0, -22.0, 7.0);

    auto true_center_m = [](double t) -> Eigen::Vector3d {
        const double w = 0.14 * t;
        return Eigen::Vector3d(
            45.0 * std::sin(w) + 12.0 * std::sin(2.0 * w),
            10.0 * std::sin(0.25 * t) + 0.30 * t,
            32.0 * std::sin(2.0 * w) + 1.0 * t);
    };
    auto true_enu_m = [&](double t) -> Eigen::Vector3d {
        return R_enu_from_world * true_center_m(t) + t_enu_offset;
    };

    auto gps_track = std::make_shared<GpsTrack>();
    gps_track->max_gap = 4.0;
    gps_track->max_extrapolation = 1.6;
    for (int i = -1; i <= 28; ++i) {
        const double t_gps = double(i) * 1.6;
        Eigen::Vector3d p = true_enu_m(t_gps - true_dt_shift);
        if (i == 9 || i == 19)
            p += Eigen::Vector3d(25.0, -18.0, 12.0);
        gps_track->samples.push_back({t_gps, p});
    }

    std::mt19937 rng(42110);
    std::uniform_real_distribution<double> u_d(12.0, 45.0);
    std::uniform_real_distribution<double> u_xy(-15.0, 15.0);
    std::vector<Eigen::Vector3d> world_pts_m;
    world_pts_m.reserve(720);
    for (int k = 0; k < 40; ++k) {
        const double t = 1.0 + double(k) * 0.95;
        const Eigen::Vector3d c = true_center_m(t);
        const Eigen::Vector3d fwd = (true_center_m(t + 0.5) - c).normalized();
        const Eigen::Vector3d right = Eigen::Vector3d::UnitY().cross(fwd).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();
        for (int j = 0; j < 18; ++j)
            world_pts_m.emplace_back(c + fwd * u_d(rng) + right * u_xy(rng) + down * u_xy(rng));
    }
    const auto descs = makeDistinctDescriptors(world_pts_m.size(), 5151);

    auto& map = eng.map();
    std::vector<std::shared_ptr<Keyframe>> kfs;
    std::vector<Eigen::Vector3d> gt_centers_m;
    std::vector<SE3> scaled_poses;
    kfs.reserve(40);
    for (int k = 0; k < 40; ++k) {
        const double t = 1.0 + double(k) * 0.95;
        const Eigen::Vector3d c_m = true_center_m(t);
        const Eigen::Vector3d c_next = true_center_m(t + 0.5);
        Eigen::Vector3d fwd = (c_next - c_m).normalized();
        Eigen::Vector3d right = Eigen::Vector3d::UnitY().cross(fwd).normalized();
        Eigen::Vector3d down = fwd.cross(right).normalized();
        Eigen::Matrix3d R_cw;
        R_cw.row(0) = right.transpose();
        R_cw.row(1) = down.transpose();
        R_cw.row(2) = fwd.transpose();
        const SE3 pose_scaled(R_cw, -(R_cw * (true_scale_inv * c_m)));

        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k + 1);
        kf->timestamp = t;
        kf->pose_cw = pose_scaled;
        kf->motion.timestamp = t;
        kf->motion.gps_track = gps_track;
        kf->motion.position_enu = gps_track->positionAt(t);
        kf->ensureGridCount(1);
        map.addKeyframe(kf);
        kfs.push_back(kf);
        gt_centers_m.push_back(c_m);
        scaled_poses.push_back(pose_scaled);

        // Add a non-KF trajectory sample right after KF k to verify trajectory rescaling as well.
        TrackedPoseRecord rec;
        rec.frame_id = uint64_t(1000 + k);
        rec.timestamp = t + 0.1;
        rec.ref_kf_id = kf->id;
        rec.rel_pose_from_ref = SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.0, 0.0, -0.5 * true_scale_inv));
        rec.cached_pose_cw = rec.rel_pose_from_ref * pose_scaled;
        map.trajectory.push_back(rec);
    }
    std::vector<uint32_t> lm_ids(world_pts_m.size(), 0);
    for (size_t i = 0; i < world_pts_m.size(); ++i) {
        auto lm = map.createLandmark(true_scale_inv * world_pts_m[i], kfs[0]->id, {0.5f, 0.5f, 0.5f});
        lm_ids[i] = lm->id;
    }
    for (size_t k = 0; k < kfs.size(); ++k) {
        auto& kf = kfs[k];
        for (size_t i = 0; i < world_pts_m.size(); ++i) {
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, scaled_poses[k] * (true_scale_inv * world_pts_m[i]), uv, true, 6.0))
                continue;
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            obs.sensor = 0;
            const uint32_t obs_idx = uint32_t(kf->observations.size());
            kf->observations.push_back(obs);
            kf->descriptors.insert(kf->descriptors.end(), descs[i].begin(), descs[i].end());
            kf->landmark_ids.push_back(0);
            map.addObservation(kf->id, obs_idx, lm_ids[i]);
        }
        kf->grids[0].build(kf->observations, 0, cal.width, cal.height);
    }
    for (uint32_t lid : lm_ids) {
        if (auto lm = map.getLandmark(lid)) {
            if (lm->observations.size() < 2)
                map.eraseLandmark(lid, 2);
            else
                map.updateLandmarkGeometry(*lm);
        }
    }
    for (const auto& kf : kfs)
        map.updateCovisibility(kf->id);

    // The tracker publishes the live camera separately from the map.
    FrameData live;
    live.frame_id = kfs.back()->frame_id;
    live.timestamp = kfs.back()->timestamp;
    live.pose_cw = scaled_poses.back();
    (void)eng.processFrame(live);
    ASSERT_TRUE(eng.currentFrame().pose_cw.t.isApprox(scaled_poses.back().t));
    (void)eng.finish();

    const auto& gps_rep = eng.lastGpsMetricReport();
    EXPECT_TRUE(gps_rep.valid);
    EXPECT_TRUE(gps_rep.rescaled);
    EXPECT_NEAR(gps_rep.time_offset_s, true_dt_shift, 0.10);
    EXPECT_TRUE(eng.currentFrame().pose_cw.t.isApprox(scaled_poses.back().t * gps_rep.scale_applied));
    EXPECT_TRUE(eng.currentFrame().pose_cw.R.isApprox(scaled_poses.back().R));

    double gt_chord = 0.0;
    double est_chord = 0.0;
    for (size_t i = 1; i < kfs.size(); ++i) {
        gt_chord += (gt_centers_m[i] - gt_centers_m[i - 1]).norm();
        est_chord += (kfs[i]->pose_cw.center() - kfs[i - 1]->pose_cw.center()).norm();
    }
    const double scale_ratio = est_chord / std::max(1e-6, gt_chord);
    EXPECT_NEAR(scale_ratio, 1.0, 0.03);

    // Non-KF trajectory record must also have been rescaled to metric scale (~0.5 m step).
    ASSERT_FALSE(map.trajectory.empty());
    EXPECT_NEAR(map.trajectory.front().rel_pose_from_ref.t.norm(), 0.5, 0.05);

    // Reprojection accuracy must remain sub-pixel after rescaling.
    std::vector<double> errs;
    for (const auto& kf : kfs) {
        for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
            if (kf->landmark_ids[oi] == 0)
                continue;
            if (const auto lm = map.getLandmark(kf->landmark_ids[oi])) {
                Eigen::Vector2d uv;
                if (cam.projectRig(0, kf->pose_cw * lm->position, uv, false))
                    errs.push_back((uv - kf->observations[oi].pixel).norm());
            }
        }
    }
    ASSERT_GT(errs.size(), 500u);
    std::nth_element(errs.begin(), errs.begin() + ptrdiff_t(errs.size() / 2), errs.end());
    EXPECT_LT(errs[errs.size() / 2], 0.5);
    eng.stopWorkers();
}

TEST(EmbeddedGpsMotion, SlamEngineRejectsNoisyUrbanGpsWithoutCorruptingScale) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 640;
    cal.height = 480;
    cal.fx = 480.0;
    cal.fy = 480.0;
    cal.cx = 320.0;
    cal.cy = 240.0;
    cal.source = "Calibration file: unit_test_urban_gps.json";

    const CameraModel cam = CameraModel::fromMono(cal);
    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = true;
    cfg.enable_loop_closure = false;
    cfg.final_global_ba_budget_seconds = 3.0;
    std::stop_source stop;
    SlamEngine eng(cam, cfg, stop.get_token());

    const double init_scale = 0.35;
    std::mt19937 rng(88221);
    std::normal_distribution<double> noise_m(0.0, 1.6);
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> u_rad(4.0, 12.0);
    std::uniform_real_distribution<double> u_y(-3.0, 4.0);

    auto walk_m = [](int k) -> Eigen::Vector3d {
        return Eigen::Vector3d(0.85 * double(k), 0.3 * std::sin(0.3 * double(k)), 0.2 * double(k));
    };

    auto noisy_track = std::make_shared<GpsTrack>();
    noisy_track->max_gap = 3.0;
    noisy_track->max_extrapolation = 1.5;
    for (int k = 0; k < 30; ++k) {
        Eigen::Vector3d p = walk_m(k) + Eigen::Vector3d(noise_m(rng), noise_m(rng), noise_m(rng));
        if (k % 6 == 3)
            p += Eigen::Vector3d(9.5, -7.0, 6.0);
        noisy_track->samples.push_back({double(k), p});
    }

    std::vector<Eigen::Vector3d> pts_m;
    for (int k = 0; k < 30; ++k) {
        const Eigen::Vector3d c = walk_m(k);
        for (int j = 0; j < 10; ++j) {
            const double a = u_ang(rng);
            const double r = u_rad(rng);
            pts_m.emplace_back(c.x() + r * std::cos(a), c.y() + u_y(rng), c.z() + r * std::sin(a));
        }
    }
    const auto descs = makeDistinctDescriptors(pts_m.size(), 88229);

    auto& map = eng.map();
    std::vector<std::shared_ptr<Keyframe>> kfs;
    for (int k = 0; k < 30; ++k) {
        const Eigen::Vector3d c_m = walk_m(k);
        const SE3 pose(Eigen::Matrix3d::Identity(), -(init_scale * c_m));
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k + 1);
        kf->timestamp = double(k);
        kf->pose_cw = pose;
        kf->motion.timestamp = double(k);
        kf->motion.gps_track = noisy_track;
        kf->motion.position_enu = noisy_track->positionAt(double(k));
        kf->ensureGridCount(1);
        map.addKeyframe(kf);
        kfs.push_back(kf);
    }
    std::vector<uint32_t> lm_ids(pts_m.size(), 0);
    for (size_t i = 0; i < pts_m.size(); ++i) {
        auto lm = map.createLandmark(init_scale * pts_m[i], kfs[0]->id, {0.5f, 0.5f, 0.5f});
        lm_ids[i] = lm->id;
    }
    for (size_t k = 0; k < kfs.size(); ++k) {
        auto& kf = kfs[k];
        for (size_t i = 0; i < pts_m.size(); ++i) {
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, kf->pose_cw * (init_scale * pts_m[i]), uv, true, 6.0))
                continue;
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            obs.sensor = 0;
            const uint32_t obs_idx = uint32_t(kf->observations.size());
            kf->observations.push_back(obs);
            kf->descriptors.insert(kf->descriptors.end(), descs[i].begin(), descs[i].end());
            kf->landmark_ids.push_back(0);
            map.addObservation(kf->id, obs_idx, lm_ids[i]);
        }
        kf->grids[0].build(kf->observations, 0, cal.width, cal.height);
    }
    for (uint32_t lid : lm_ids) {
        if (auto lm = map.getLandmark(lid)) {
            if (lm->observations.size() < 2)
                map.eraseLandmark(lid, 2);
            else
                map.updateLandmarkGeometry(*lm);
        }
    }
    for (const auto& kf : kfs)
        map.updateCovisibility(kf->id);

    double pre_len = 0.0;
    for (size_t i = 1; i < kfs.size(); ++i)
        pre_len += (kfs[i]->pose_cw.center() - kfs[i - 1]->pose_cw.center()).norm();

    (void)eng.finish();

    const auto& gps_rep = eng.lastGpsMetricReport();
    EXPECT_FALSE(gps_rep.valid);
    EXPECT_FALSE(gps_rep.rescaled);

    double post_len = 0.0;
    for (size_t i = 1; i < kfs.size(); ++i)
        post_len += (kfs[i]->pose_cw.center() - kfs[i - 1]->pose_cw.center()).norm();

    EXPECT_NEAR(post_len / std::max(1e-6, pre_len), 1.0, 0.08);
    eng.stopWorkers();
}

TEST(EmbeddedGpsMotion, SlamEngineMetricRigSkipsGpsRescale) {
    MultiCameraRigOptions mrig;
    mrig.sensors.resize(2);
    for (unsigned s = 0; s < 2; ++s) {
        auto& sens = mrig.sensors[s];
        sens.calibration.model = Calibration::Model::Pinhole;
        sens.calibration.width = 640;
        sens.calibration.height = 480;
        sens.calibration.fx = 480.0;
        sens.calibration.fy = 480.0;
        sens.calibration.cx = 320.0;
        sens.calibration.cy = 240.0;
        sens.R_sr = Eigen::Matrix3d::Identity();
        sens.t_sr = (s == 0) ? Eigen::Vector3d::Zero() : Eigen::Vector3d(-0.50, 0.0, 0.0); // 0.50 m stereo baseline
    }
    const CameraModel cam = CameraModel::fromMultiCameraRig(mrig);
    ASSERT_GE(cam.maxPairwiseBaseline(), 0.49);

    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = true;
    cfg.enable_loop_closure = false;
    cfg.final_global_ba_budget_seconds = 2.0;
    std::stop_source stop;
    SlamEngine eng(cam, cfg, stop.get_token());

    std::mt19937 rng(73731);
    std::uniform_real_distribution<double> ux(-15.0, 40.0);
    std::uniform_real_distribution<double> uy(-6.0, 6.0);
    std::uniform_real_distribution<double> uz(6.0, 28.0);
    std::vector<Eigen::Vector3d> pts;
    for (int i = 0; i < 320; ++i)
        pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs = makeDistinctDescriptors(pts.size(), 73739);

    auto& map = eng.map();
    std::vector<std::shared_ptr<Keyframe>> kfs;
    for (int k = 0; k < 25; ++k) {
        const Eigen::Vector3d c(1.2 * double(k), 0.2 * std::sin(0.2 * double(k)), 0.1 * double(k));
        const SE3 pose(Eigen::Matrix3d::Identity(), -c);
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k + 1);
        kf->timestamp = double(k);
        kf->pose_cw = pose;
        kf->motion.timestamp = double(k);
        // Deliberately attach a 2x-scaled GPS track to confirm calibrated wide-baseline rigs ignore GPS rescale.
        kf->motion.position_enu = 2.0 * c;
        kf->ensureGridCount(2);
        map.addKeyframe(kf);
        kfs.push_back(kf);
    }
    std::vector<uint32_t> lm_ids(pts.size(), 0);
    for (size_t i = 0; i < pts.size(); ++i) {
        auto lm = map.createLandmark(pts[i], kfs[0]->id, {0.5f, 0.5f, 0.5f});
        lm_ids[i] = lm->id;
    }
    for (size_t k = 0; k < kfs.size(); ++k) {
        auto& kf = kfs[k];
        for (size_t i = 0; i < pts.size(); ++i) {
            for (unsigned s = 0; s < 2; ++s) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(s, kf->pose_cw * pts[i], uv, true, 6.0))
                    continue;
                const auto b = cam.unprojectSensor(s, uv);
                const auto r = cam.unprojectRig(s, uv);
                if (!b || !r)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b;
                obs.rig_origin = cam.sensorOriginInRig(s);
                obs.rig_dir = *r;
                obs.sigma_px = 1.0f;
                obs.sensor = uint8_t(s);
                const uint32_t obs_idx = uint32_t(kf->observations.size());
                kf->observations.push_back(obs);
                kf->descriptors.insert(kf->descriptors.end(), descs[i].begin(), descs[i].end());
                kf->landmark_ids.push_back(0);
                map.addObservation(kf->id, obs_idx, lm_ids[i]);
            }
        }
        for (unsigned s = 0; s < 2; ++s)
            kf->grids[s].build(kf->observations, s, 640, 480);
    }
    for (uint32_t lid : lm_ids) {
        if (auto lm = map.getLandmark(lid)) {
            if (lm->observations.size() < 2)
                map.eraseLandmark(lid, 2);
            else
                map.updateLandmarkGeometry(*lm);
        }
    }
    for (const auto& kf : kfs)
        map.updateCovisibility(kf->id);

    double pre_len = 0.0;
    for (size_t i = 1; i < kfs.size(); ++i)
        pre_len += (kfs[i]->pose_cw.center() - kfs[i - 1]->pose_cw.center()).norm();

    (void)eng.finish();

    EXPECT_FALSE(eng.lastGpsMetricReport().rescaled);

    double post_len = 0.0;
    for (size_t i = 1; i < kfs.size(); ++i)
        post_len += (kfs[i]->pose_cw.center() - kfs[i - 1]->pose_cw.center()).norm();

    EXPECT_NEAR(post_len / std::max(1e-6, pre_len), 1.0, 0.03);
    eng.stopWorkers();
}

TEST(EmbeddedGpsMotion, SlamEngineNonZeroSmallBaselineRigSkipsPureGpsRescale) {
    rig::RigFrontendOptions rig_opts;
    rig_opts.processing_width_per_camera = 640;
    rig_opts.processing_height_per_camera = 640;
    for (unsigned s = 0; s < 2; ++s) {
        auto& c = rig_opts.cameras[s];
        c.calibration.model = rig::LensModel::ThetaPolynomial4;
        c.calibration.width = 640;
        c.calibration.height = 640;
        c.calibration.camera_matrix = Eigen::Matrix3d::Identity();
        c.calibration.camera_matrix(0, 0) = 240.0;
        c.calibration.camera_matrix(1, 1) = 240.0;
        c.calibration.camera_matrix(0, 2) = 320.0;
        c.calibration.camera_matrix(1, 2) = 320.0;
        c.calibration.theta_polynomial = {0.0, 0.0, 0.0, 0.0};
        c.calibration.theta_max = 1.75;
        c.image = rig::ImageAffine{1.0, 1.0, 0.0, 0.0, 640, 640};
    }
    rig_opts.cameras[0].R_sr = Eigen::Matrix3d::Identity();
    rig_opts.cameras[0].t_sr = Eigen::Vector3d::Zero();
    rig_opts.cameras[1].R_sr = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
    rig_opts.cameras[1].t_sr = Eigen::Vector3d(0.0, 0.0, -0.048); // 4.8 cm non-zero rig baseline
    const CameraModel cam = CameraModel::fromRig(rig_opts);
    ASSERT_GT(cam.maxPairwiseBaseline(), 0.04);
    ASSERT_LT(cam.maxPairwiseBaseline(), 0.10);

    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = true;
    cfg.enable_loop_closure = false;
    cfg.final_global_ba_budget_seconds = 2.0;
    std::stop_source stop;
    SlamEngine eng(cam, cfg, stop.get_token());

    std::mt19937 rng(61231);
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> u_rad(4.0, 18.0);
    std::uniform_real_distribution<double> u_y(-5.0, 5.0);
    std::vector<Eigen::Vector3d> pts;
    for (int k = 0; k < 24; ++k) {
        const Eigen::Vector3d c(1.0 * double(k), 0.2 * std::sin(0.3 * double(k)), 0.1 * double(k));
        for (int j = 0; j < 12; ++j) {
            const double a = u_ang(rng);
            const double r = u_rad(rng);
            pts.emplace_back(c.x() + r * std::cos(a), c.y() + u_y(rng), c.z() + r * std::sin(a));
        }
    }
    const auto descs = makeDistinctDescriptors(pts.size(), 61239);

    auto& map = eng.map();
    std::vector<std::shared_ptr<Keyframe>> kfs;
    for (int k = 0; k < 24; ++k) {
        const Eigen::Vector3d c(1.0 * double(k), 0.2 * std::sin(0.3 * double(k)), 0.1 * double(k));
        const SE3 pose(Eigen::Matrix3d::Identity(), -c);
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k + 1);
        kf->timestamp = double(k);
        kf->pose_cw = pose;
        kf->motion.timestamp = double(k);
        kf->motion.position_enu = 3.0 * c;
        kf->ensureGridCount(2);
        map.addKeyframe(kf);
        kfs.push_back(kf);
    }
    std::vector<uint32_t> lm_ids(pts.size(), 0);
    for (size_t i = 0; i < pts.size(); ++i)
        lm_ids[i] = map.createLandmark(pts[i], kfs[0]->id, {0.5f, 0.5f, 0.5f})->id;
    for (const auto& kf : kfs) {
        for (size_t i = 0; i < pts.size(); ++i) {
            for (unsigned s = 0; s < 2; ++s) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(s, kf->pose_cw * pts[i], uv, true, 6.0))
                    continue;
                const auto b = cam.unprojectSensor(s, uv);
                const auto r = cam.unprojectRig(s, uv);
                if (!b || !r)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b;
                obs.rig_origin = cam.sensorOriginInRig(s);
                obs.rig_dir = *r;
                obs.sigma_px = 1.0f;
                obs.sensor = uint8_t(s);
                const uint32_t oi = uint32_t(kf->observations.size());
                kf->observations.push_back(obs);
                kf->descriptors.insert(kf->descriptors.end(), descs[i].begin(), descs[i].end());
                kf->landmark_ids.push_back(0);
                map.addObservation(kf->id, oi, lm_ids[i]);
            }
        }
        for (unsigned s = 0; s < 2; ++s)
            kf->grids[s].build(kf->observations, s, 640, 640);
    }
    for (uint32_t lid : lm_ids) {
        if (auto lm = map.getLandmark(lid)) {
            if (lm->observations.size() < 2)
                map.eraseLandmark(lid, 2);
            else
                map.updateLandmarkGeometry(*lm);
        }
    }
    for (const auto& kf : kfs)
        map.updateCovisibility(kf->id);

    double pre_len = 0.0;
    for (size_t i = 1; i < kfs.size(); ++i)
        pre_len += (kfs[i]->pose_cw.center() - kfs[i - 1]->pose_cw.center()).norm();

    (void)eng.finish();

    EXPECT_FALSE(eng.lastGpsMetricReport().rescaled);
    double post_len = 0.0;
    for (size_t i = 1; i < kfs.size(); ++i)
        post_len += (kfs[i]->pose_cw.center() - kfs[i - 1]->pose_cw.center()).norm();
    EXPECT_NEAR(post_len / std::max(1e-6, pre_len), 1.0, 0.05);
    eng.stopWorkers();
}

TEST(EmbeddedGpsMotion, SlamEngineRecoversIndependentPerClipGpsTimeOffsets) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 640;
    cal.height = 480;
    cal.fx = 480.0;
    cal.fy = 480.0;
    cal.cx = 320.0;
    cal.cy = 240.0;
    cal.source = "Calibration file: unit_test_multiclip_gps.json";

    const CameraModel cam = CameraModel::fromMono(cal);
    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = true;
    cfg.enable_loop_closure = false;
    cfg.final_global_ba_budget_seconds = 3.0;
    std::stop_source stop;
    SlamEngine eng(cam, cfg, stop.get_token());

    const double scale_inv = 0.25;
    const double dt_clip0 = -0.75;
    const double dt_clip1 = 0.55;

    auto pos_m = [](double t) -> Eigen::Vector3d {
        const double w = 0.22 * t;
        return Eigen::Vector3d(
            42.0 * std::sin(w) + 12.0 * std::sin(2.0 * w),
            8.0 * std::sin(0.35 * t) + 0.25 * t,
            32.0 * std::sin(2.0 * w) + 1.4 * t);
    };

    auto make_track = [&](double t_start, double t_end, double dt_shift) {
        auto tr = std::make_shared<GpsTrack>();
        tr->max_gap = 3.0;
        tr->max_extrapolation = 1.5;
        for (double t = t_start - 3.0; t <= t_end + 3.0; t += 1.0)
            tr->samples.push_back({t, pos_m(t - dt_shift)});
        return tr;
    };
    const auto track0 = make_track(0.0, 22.0, dt_clip0);
    const auto track1 = make_track(22.0, 44.0, dt_clip1);

    std::mt19937 rng(93110);
    std::uniform_real_distribution<double> u_d(12.0, 40.0);
    std::uniform_real_distribution<double> u_xy(-14.0, 14.0);
    std::vector<Eigen::Vector3d> pts_m;
    pts_m.reserve(528);
    for (int k = 0; k < 44; ++k) {
        const double t = double(k) + 0.5;
        const Eigen::Vector3d c = pos_m(t);
        const Eigen::Vector3d fwd = (pos_m(t + 0.5) - c).normalized();
        const Eigen::Vector3d right = Eigen::Vector3d::UnitY().cross(fwd).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();
        for (int j = 0; j < 12; ++j)
            pts_m.emplace_back(c + fwd * u_d(rng) + right * u_xy(rng) + down * u_xy(rng));
    }
    const auto descs = makeDistinctDescriptors(pts_m.size(), 93119);

    auto& map = eng.map();
    std::vector<std::shared_ptr<Keyframe>> kfs;
    std::vector<Eigen::Vector3d> gt_m;
    for (int k = 0; k < 44; ++k) {
        const double t = double(k) + 0.5;
        const Eigen::Vector3d c = pos_m(t);
        const Eigen::Vector3d cn = pos_m(t + 0.5);
        Eigen::Vector3d fwd = (cn - c).normalized();
        Eigen::Vector3d right = Eigen::Vector3d::UnitY().cross(fwd).normalized();
        Eigen::Vector3d down = fwd.cross(right).normalized();
        Eigen::Matrix3d R_cw;
        R_cw.row(0) = right.transpose();
        R_cw.row(1) = down.transpose();
        R_cw.row(2) = fwd.transpose();
        const SE3 pose(R_cw, -(R_cw * (scale_inv * c)));

        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k + 1);
        kf->clip_id = k < 22 ? 0u : 1u;
        kf->timestamp = t;
        kf->pose_cw = pose;
        kf->motion.timestamp = t;
        kf->motion.gps_track = (k < 22) ? track0 : track1;
        kf->motion.position_enu = kf->motion.gps_track->positionAt(t);
        kf->ensureGridCount(1);
        map.addKeyframe(kf);
        kfs.push_back(kf);
        gt_m.push_back(c);
    }
    std::vector<uint32_t> lm_ids(pts_m.size(), 0);
    for (size_t i = 0; i < pts_m.size(); ++i)
        lm_ids[i] = map.createLandmark(scale_inv * pts_m[i], kfs[0]->id, {0.5f, 0.5f, 0.5f})->id;
    for (const auto& kf : kfs) {
        for (size_t i = 0; i < pts_m.size(); ++i) {
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, kf->pose_cw * (scale_inv * pts_m[i]), uv, true, 6.0))
                continue;
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            obs.sensor = 0;
            const uint32_t oi = uint32_t(kf->observations.size());
            kf->observations.push_back(obs);
            kf->descriptors.insert(kf->descriptors.end(), descs[i].begin(), descs[i].end());
            kf->landmark_ids.push_back(0);
            map.addObservation(kf->id, oi, lm_ids[i]);
        }
        kf->grids[0].build(kf->observations, 0, cal.width, cal.height);
    }
    for (uint32_t lid : lm_ids) {
        if (auto lm = map.getLandmark(lid)) {
            if (lm->observations.size() < 2)
                map.eraseLandmark(lid, 2);
            else
                map.updateLandmarkGeometry(*lm);
        }
    }
    for (const auto& kf : kfs)
        map.updateCovisibility(kf->id);

    (void)eng.finish();

    const auto& rep = eng.lastGpsMetricReport();
    EXPECT_TRUE(rep.valid);
    EXPECT_TRUE(rep.rescaled);
    ASSERT_TRUE(rep.clip_time_offsets.contains(0u));
    ASSERT_TRUE(rep.clip_time_offsets.contains(1u));
    EXPECT_NEAR(rep.clip_time_offsets.at(0u), dt_clip0, 0.12);
    EXPECT_NEAR(rep.clip_time_offsets.at(1u), dt_clip1, 0.12);

    double gt_len = 0.0;
    double est_len = 0.0;
    for (size_t i = 1; i < kfs.size(); ++i) {
        gt_len += (gt_m[i] - gt_m[i - 1]).norm();
        est_len += (kfs[i]->pose_cw.center() - kfs[i - 1]->pose_cw.center()).norm();
    }
    EXPECT_NEAR(est_len / std::max(1e-6, gt_len), 1.0, 0.03);
    eng.stopWorkers();
}

TEST(EmbeddedGpsMotion, SlamEngineExplicitMonoGpsRescalesExactWithoutReprojDrift) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 640;
    cal.height = 480;
    cal.fx = 480.0;
    cal.fy = 480.0;
    cal.cx = 320.0;
    cal.cy = 240.0;
    cal.source = "Calibration file: unit_test_explicit_mono_gps.json";

    const CameraModel cam = CameraModel::fromMono(cal);
    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = true;
    cfg.enable_loop_closure = false;
    cfg.final_global_ba_budget_seconds = 2.0;
    std::stop_source stop;
    SlamEngine eng(cam, cfg, stop.get_token());

    const double scale_inv = 0.20;
    auto pos_m = [](int k) {
        const double ang = 0.15 * double(k);
        return Eigen::Vector3d(30.0 * std::sin(ang), 2.0 * std::cos(ang), 30.0 * (1.0 - std::cos(ang)));
    };
    std::mt19937 rng(54321);
    std::uniform_real_distribution<double> u_d(12.0, 36.0);
    std::uniform_real_distribution<double> u_xy(-12.0, 12.0);
    std::vector<Eigen::Vector3d> pts_m;
    pts_m.reserve(300);
    for (int k = 0; k < 25; ++k) {
        const Eigen::Vector3d c = pos_m(k);
        const Eigen::Vector3d fwd = (pos_m(k + 1) - c).normalized();
        const Eigen::Vector3d right = Eigen::Vector3d::UnitY().cross(fwd).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();
        for (int j = 0; j < 12; ++j)
            pts_m.emplace_back(c + fwd * u_d(rng) + right * u_xy(rng) + down * u_xy(rng));
    }
    const auto descs = makeDistinctDescriptors(pts_m.size(), 54329);

    auto& map = eng.map();
    std::vector<std::shared_ptr<Keyframe>> kfs;
    std::vector<Eigen::Vector3d> gt_m;
    for (int k = 0; k < 25; ++k) {
        const Eigen::Vector3d c = pos_m(k);
        const Eigen::Vector3d cn = pos_m(k + 1);
        const Eigen::Vector3d fwd = (cn - c).normalized();
        const Eigen::Vector3d right = Eigen::Vector3d::UnitY().cross(fwd).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();
        Eigen::Matrix3d R_cw;
        R_cw.row(0) = right.transpose();
        R_cw.row(1) = down.transpose();
        R_cw.row(2) = fwd.transpose();
        const SE3 pose(R_cw, -(R_cw * (scale_inv * c)));
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k + 1);
        kf->timestamp = double(k);
        kf->pose_cw = pose;
        kf->motion.timestamp = double(k);
        kf->motion.position_enu = c; // explicit per-frame ENU (no gps_track)
        kf->ensureGridCount(1);
        map.addKeyframe(kf);
        kfs.push_back(kf);
        gt_m.push_back(c);
    }
    std::vector<uint32_t> lm_ids(pts_m.size(), 0);
    for (size_t i = 0; i < pts_m.size(); ++i)
        lm_ids[i] = map.createLandmark(scale_inv * pts_m[i], kfs[0]->id, {0.5f, 0.5f, 0.5f})->id;
    for (const auto& kf : kfs) {
        for (size_t i = 0; i < pts_m.size(); ++i) {
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, kf->pose_cw * (scale_inv * pts_m[i]), uv, true, 6.0))
                continue;
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            obs.sensor = 0;
            const uint32_t oi = uint32_t(kf->observations.size());
            kf->observations.push_back(obs);
            kf->descriptors.insert(kf->descriptors.end(), descs[i].begin(), descs[i].end());
            kf->landmark_ids.push_back(0);
            map.addObservation(kf->id, oi, lm_ids[i]);
        }
        kf->grids[0].build(kf->observations, 0, cal.width, cal.height);
    }
    for (uint32_t lid : lm_ids) {
        if (auto lm = map.getLandmark(lid)) {
            if (lm->observations.size() < 2)
                map.eraseLandmark(lid, 2);
            else
                map.updateLandmarkGeometry(*lm);
        }
    }
    for (const auto& kf : kfs)
        map.updateCovisibility(kf->id);

    (void)eng.finish();

    const auto& rep = eng.lastGpsMetricReport();
    EXPECT_TRUE(rep.valid);
    EXPECT_TRUE(rep.rescaled);
    EXPECT_DOUBLE_EQ(rep.time_offset_s, 0.0);

    double gt_len = 0.0;
    double est_len = 0.0;
    for (size_t i = 1; i < kfs.size(); ++i) {
        gt_len += (gt_m[i] - gt_m[i - 1]).norm();
        est_len += (kfs[i]->pose_cw.center() - kfs[i - 1]->pose_cw.center()).norm();
    }
    EXPECT_NEAR(est_len / std::max(1e-6, gt_len), 1.0, 0.02);

    std::vector<double> errs;
    for (const auto& kf : kfs) {
        for (size_t oi = 0; oi < kf->landmark_ids.size(); ++oi) {
            if (kf->landmark_ids[oi] == 0)
                continue;
            if (const auto lm = map.getLandmark(kf->landmark_ids[oi])) {
                Eigen::Vector2d uv;
                if (cam.projectRig(0, kf->pose_cw * lm->position, uv, false))
                    errs.push_back((uv - kf->observations[oi].pixel).norm());
            }
        }
    }
    ASSERT_GT(errs.size(), 200u);
    std::nth_element(errs.begin(), errs.begin() + ptrdiff_t(errs.size() / 2), errs.end());
    EXPECT_LT(errs[errs.size() / 2], 0.05);
    eng.stopWorkers();
}

TEST(EmbeddedGpsMotion, SlamEnginePlainPositionEnuPreservesLegacyAdmissionOnShortNoisyOrbit) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 640;
    cal.height = 480;
    cal.fx = 480.0;
    cal.fy = 480.0;
    cal.cx = 320.0;
    cal.cy = 240.0;
    cal.source = "Calibration file: unit_test_plain_enu_admission.json";

    const CameraModel cam = CameraModel::fromMono(cal);
    EngineConfig cfg;
    cfg.deterministic_ordered_mapping = true;
    cfg.enable_loop_closure = false;
    cfg.final_global_ba_budget_seconds = 2.0;
    std::stop_source stop;
    SlamEngine eng(cam, cfg, stop.get_token());

    // 18m-diameter orbit with ~1.7m median plain position_enu noise (exceeds 0.06*18=1.08m gps_track gate,
    // but must still be accepted by the preserved plain position_enu gate max(4.0, 0.12*span)).
    auto pos_m = [](int k) {
        const double ang = 0.25 * double(k);
        return Eigen::Vector3d(9.0 * std::sin(ang), 1.5 * std::cos(ang), 9.0 * (1.0 - std::cos(ang)));
    };
    std::mt19937 rng(77411);
    std::normal_distribution<double> gps_noise(0.0, 1.15);
    std::uniform_real_distribution<double> u_d(8.0, 22.0);
    std::uniform_real_distribution<double> u_xy(-7.0, 7.0);
    std::vector<Eigen::Vector3d> pts_m;
    for (int k = 0; k < 24; ++k) {
        const Eigen::Vector3d c = pos_m(k);
        const Eigen::Vector3d fwd = (pos_m(k + 1) - c).normalized();
        const Eigen::Vector3d right = Eigen::Vector3d::UnitY().cross(fwd).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();
        for (int j = 0; j < 12; ++j)
            pts_m.emplace_back(c + fwd * u_d(rng) + right * u_xy(rng) + down * u_xy(rng));
    }
    const auto descs = makeDistinctDescriptors(pts_m.size(), 77419);

    auto& map = eng.map();
    std::vector<std::shared_ptr<Keyframe>> kfs;
    for (int k = 0; k < 24; ++k) {
        const Eigen::Vector3d c = pos_m(k);
        const Eigen::Vector3d fwd = (pos_m(k + 1) - c).normalized();
        const Eigen::Vector3d right = Eigen::Vector3d::UnitY().cross(fwd).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();
        Eigen::Matrix3d R_cw;
        R_cw.row(0) = right.transpose();
        R_cw.row(1) = down.transpose();
        R_cw.row(2) = fwd.transpose();
        const SE3 pose(R_cw, -(R_cw * c));
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k + 1);
        kf->timestamp = double(k);
        kf->pose_cw = pose;
        kf->motion.timestamp = double(k);
        kf->motion.position_enu = c + Eigen::Vector3d(gps_noise(rng), gps_noise(rng), gps_noise(rng));
        kf->ensureGridCount(1);
        map.addKeyframe(kf);
        kfs.push_back(kf);
    }
    std::vector<uint32_t> lm_ids(pts_m.size(), 0);
    for (size_t i = 0; i < pts_m.size(); ++i)
        lm_ids[i] = map.createLandmark(pts_m[i], kfs[0]->id, {0.5f, 0.5f, 0.5f})->id;
    for (const auto& kf : kfs) {
        for (size_t i = 0; i < pts_m.size(); ++i) {
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, kf->pose_cw * pts_m[i], uv, true, 6.0))
                continue;
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            obs.sensor = 0;
            const uint32_t oi = uint32_t(kf->observations.size());
            kf->observations.push_back(obs);
            kf->descriptors.insert(kf->descriptors.end(), descs[i].begin(), descs[i].end());
            kf->landmark_ids.push_back(0);
            map.addObservation(kf->id, oi, lm_ids[i]);
        }
        kf->grids[0].build(kf->observations, 0, cal.width, cal.height);
    }
    for (uint32_t lid : lm_ids) {
        if (auto lm = map.getLandmark(lid)) {
            if (lm->observations.size() < 2)
                map.eraseLandmark(lid, 2);
            else
                map.updateLandmarkGeometry(*lm);
        }
    }
    for (const auto& kf : kfs)
        map.updateCovisibility(kf->id);

    (void)eng.finish();

    const auto& rep = eng.lastGpsMetricReport();
    EXPECT_TRUE(rep.valid);
    EXPECT_FALSE(rep.rescaled);
    EXPECT_GT(rep.median_err_m, 1.1);
    EXPECT_LT(rep.median_err_m, 4.0);
    eng.stopWorkers();
}

TEST(SubmapMerge, RelaxedRetrievalRescuesLowBowOverlapWhileRejectingDisjointSubmaps) {
    const CameraModel cam = CameraModel::fromMono(makePinhole(1280, 960, 820.0));
    std::mt19937_64 rng(20261218);
    std::uniform_real_distribution<double> ux(-2.5, 4.5);
    std::uniform_real_distribution<double> uy(-1.5, 1.5);
    std::uniform_real_distribution<double> uz(4.0, 8.5);
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(160);
    for (size_t i = 0; i < 160; ++i)
        pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs_scene_a = makeDistinctDescriptors(pts.size(), 314159);
    const auto descs_scene_b = makeDistinctDescriptors(pts.size(), 998877);

    std::vector<SE3> poses;
    for (int k = 0; k < 10; ++k) {
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(-0.04 * double(k - 4), Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d center(double(k) * 0.25, 0.10 * std::sin(double(k)), 0.08 * std::cos(double(k)));
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        poses.push_back(SE3{R_cw, -(R_cw * center)});
    }
    const std::vector<SE3> p0(poses.begin(), poses.begin() + 6);
    const std::vector<SE3> p1(poses.begin() + 3, poses.end());

    // Submap 0 & 1 observe the exact same 3D scene, while submap 2 observes completely disjoint
    // descriptors. Setting min_place_score above any real BoW score forces the strict pass to
    // return zero candidates; the relaxed rescue pass must attach submap 1 via geometric Sim(3)
    // verification while keeping disjoint submap 2 disconnected.
    std::vector<TrackedSubmap> submaps;
    submaps.push_back(buildSyntheticSubmap(0, cam, p0, pts, descs_scene_a, Sim3{}, 0.08, 9501));
    submaps.push_back(buildSyntheticSubmap(1, cam, p1, pts, descs_scene_a, Sim3{}, 0.08, 9502));
    submaps.push_back(buildSyntheticSubmap(2, cam, p1, pts, descs_scene_b, Sim3{}, 0.08, 9503));

    SlamMap merged_map;
    CameraModel merged_cam = cam;
    SubmapMergeOptions mopts;
    mopts.fix_scale = true;
    mopts.min_place_score = 1.01f; // Impossible in strict pass; triggers relaxed rescue pass.
    mopts.min_inliers = 12;
    mopts.run_global_ba = false;

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    EXPECT_EQ(report.submaps_merged, 2u);
    EXPECT_EQ(report.submaps_disconnected, 1u);
}

TEST(SubmapMerge, PooledMultiPairSeamRescuesWideBaselineSubmapAndRejectsDisjoint) {
    const CameraModel cam = CameraModel::fromMono(makePinhole(1280, 960, 820.0));
    // Build a 4-segment corridor where each keyframe pair sees ONLY 6 shared landmarks (below
    // min_inliers = 14 for single-pair verifySeamPair), while 4 pairs together share 24 landmarks
    // obeying one global Sim(3). Plus a 3rd disjoint submap that must remain unmerged.
    std::mt19937_64 rng(20261220);
    std::uniform_real_distribution<double> ux(-1.8, 1.8);
    std::uniform_real_distribution<double> uy(-1.2, 1.2);
    std::uniform_real_distribution<double> uz_off(4.5, 7.0);

    std::vector<SE3> poses_a;
    std::vector<SE3> poses_b;
    std::vector<Eigen::Vector3d> pts_a;
    std::vector<Eigen::Vector3d> pts_b;
    std::vector<QuantizedDesc> descs_a;
    std::vector<QuantizedDesc> descs_b;
    const auto shared_descs = makeDistinctDescriptors(32, 412345);
    const auto uniq_a_descs = makeDistinctDescriptors(160, 512345);
    const auto uniq_b_descs = makeDistinctDescriptors(160, 612345);
    const auto disjoint_descs = makeDistinctDescriptors(160, 712345);

    auto make_pose = [](double z, double x, double yaw) {
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d C(x, 0.05 * std::sin(z), z);
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        return SE3{R_cw, -(R_cw * C)};
    };

    // 4 well-separated stations along Z (step = 20 m -> disjoint visibility windows per station).
    constexpr int kStations = 4;
    for (int s = 0; s < kStations; ++s) {
        const double z0 = double(s) * 20.0;
        poses_a.push_back(make_pose(z0, -0.6, 0.04));
        poses_b.push_back(make_pose(z0 + 0.3, 0.6, -0.04));
    }

    auto build_station_submap = [&](uint32_t sub_id, const std::vector<SE3>& poses,
                                    const std::vector<std::vector<Eigen::Vector3d>>& station_shared,
                                    const std::vector<std::vector<Eigen::Vector3d>>& station_local,
                                    const std::vector<QuantizedDesc>& local_descs,
                                    const std::vector<QuantizedDesc>& sh_descs,
                                    const Sim3& S_sub_from_world) {
        TrackedSubmap sub;
        sub.submap_id = sub_id;
        sub.clip_id = sub_id;
        sub.camera = cam;
        sub.map = std::make_unique<SlamMap>();
        uint32_t prev_kf_id = 0;
        for (int s = 0; s < kStations; ++s) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = (uint64_t(sub_id) << 32) | uint64_t(s);
            kf->clip_id = sub_id;
            kf->timestamp = double(sub_id) * 20.0 + double(s);
            const Eigen::Matrix3d R_cw_sub =
                orthonormalizeSO3(poses[s].R * S_sub_from_world.R.transpose());
            const Eigen::Vector3d c_sub = S_sub_from_world * poses[s].center();
            kf->pose_cw = SE3{R_cw_sub, -(R_cw_sub * c_sub)};

            std::vector<uint32_t> obs_lms;
            auto push_pt = [&](const Eigen::Vector3d& p_world, const QuantizedDesc& desc) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(0, poses[s] * p_world, uv, true))
                    return;
                const auto b = cam.unprojectSensor(0, uv);
                if (!b)
                    return;
                auto lm = sub.map->createLandmark(S_sub_from_world * p_world, 1, {0.5f, 0.5f, 0.5f});
                lm->descriptor = desc;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b;
                obs.rig_dir = *b;
                obs.sigma_px = 1.0f;
                kf->observations.push_back(obs);
                kf->descriptors.insert(kf->descriptors.end(), desc.begin(), desc.end());
                obs_lms.push_back(lm->id);
            };
            for (size_t j = 0; j < station_shared[s].size(); ++j)
                push_pt(station_shared[s][j], sh_descs[size_t(s) * 8u + j]);
            for (size_t j = 0; j < station_local[s].size(); ++j)
                push_pt(station_local[s][j], local_descs[size_t(s) * 40u + j]);

            kf->landmark_ids.assign(obs_lms.size(), 0);
            kf->grids[0].build(kf->observations, 0, cam.width(0), cam.height(0));
            kf->place_sig = sub.map->place_db.computeSignature(kf->descriptors, kf->observations.size());
            auto added = sub.map->addKeyframe(kf);
            for (size_t oi = 0; oi < obs_lms.size(); ++oi)
                sub.map->addObservation(added->id, uint32_t(oi), obs_lms[oi]);
            if (prev_kf_id != 0) {
                added->spanning_parent = prev_kf_id;
                sub.map->getKeyframe(prev_kf_id)->spanning_children.insert(added->id);
            }
            sub.map->updateCovisibility(added->id);
            prev_kf_id = added->id;
        }
        return sub;
    };

    std::vector<std::vector<Eigen::Vector3d>> sh_pts(kStations);
    std::vector<std::vector<Eigen::Vector3d>> loc_a(kStations), loc_b(kStations);
    for (int s = 0; s < kStations; ++s) {
        const double z0 = double(s) * 20.0;
        for (int j = 0; j < 7; ++j)
            sh_pts[s].emplace_back(ux(rng), uy(rng), z0 + uz_off(rng));
        for (int j = 0; j < 35; ++j) {
            loc_a[s].emplace_back(ux(rng), uy(rng), z0 + uz_off(rng));
            loc_b[s].emplace_back(ux(rng), uy(rng), z0 + uz_off(rng));
        }
    }

    // Independent monocular reconstructions can have very different units in either direction.
    for (const double scale : {1.45, 40.0, 1.0 / 40.0, 80.0, 1.0 / 80.0}) {
        SCOPED_TRACE(scale);
        Sim3 S_b_from_world;
        S_b_from_world.s = scale;
        S_b_from_world.R = expSO3(Eigen::Vector3d(0.08, -0.15, 0.05));
        S_b_from_world.t = Eigen::Vector3d(2.3, -1.1, 0.9);

        std::vector<TrackedSubmap> submaps;
        submaps.push_back(build_station_submap(0, poses_a, sh_pts, loc_a, uniq_a_descs, shared_descs, Sim3{}));
        submaps.push_back(build_station_submap(1, poses_b, sh_pts, loc_b, uniq_b_descs, shared_descs, S_b_from_world));
        submaps.push_back(build_station_submap(2, poses_b, sh_pts, loc_b, disjoint_descs, disjoint_descs, S_b_from_world));

        SlamMap merged_map;
        CameraModel merged_cam = cam;
        SubmapMergeOptions mopts;
        mopts.fix_scale = false;
        mopts.min_place_score = 0.99f; // Force relaxed retrieval + pooled multi-pair seam rescue.
        mopts.min_inliers = 14;        // Strictly above any single station pair's 7 shared landmarks!
        mopts.run_global_ba = false;

        const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
        if (scale == 80.0 || scale == 1.0 / 80.0) {
            EXPECT_EQ(report.submaps_merged, 1u);
            EXPECT_EQ(report.submaps_disconnected, 2u);
            continue;
        }
        EXPECT_EQ(report.submaps_merged, 2u);
        EXPECT_EQ(report.submaps_disconnected, 1u);

        // Check that submap 1's merged keyframe centers match ground-truth world poses_b accurately.
        std::lock_guard lock(merged_map.mutex);
        size_t checked_b = 0;
        for (const uint32_t kid : merged_map.keyframe_order) {
            const auto kf = merged_map.getKeyframe(kid);
            if (!kf || kf->clip_id != 1)
                continue;
            const size_t station = size_t(kf->frame_id & 0xFFFFFFFFu);
            ASSERT_LT(station, poses_b.size());
            EXPECT_LT((kf->pose_cw.center() - poses_b[station].center()).norm(), 0.05);
            ++checked_b;
        }
        EXPECT_EQ(checked_b, poses_b.size());
    }
}

TEST(SubmapMerge, SecondaryClusterConsolidationBridgesMultiClipPass) {
    const CameraModel cam = CameraModel::fromMono(makePinhole(1280, 960, 820.0));
    std::mt19937_64 rng(20261221);
    std::uniform_real_distribution<double> ux(-1.8, 1.8);
    std::uniform_real_distribution<double> uy(-1.2, 1.2);
    std::uniform_real_distribution<double> uz_off(4.5, 7.0);

    const auto bridge_descs = makeDistinctDescriptors(32, 812345);
    const auto pass_a_internal = makeDistinctDescriptors(80, 822345);
    const auto pass_b_internal = makeDistinctDescriptors(80, 832345);
    const auto uniq_descs = makeDistinctDescriptors(320, 842345);

    auto make_pose = [](double z, double x, double yaw) {
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d C(x, 0.0, z);
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        return SE3{R_cw, -(R_cw * C)};
    };

    // Pass A (sub0, sub1) and Pass B (sub2, sub3).
    // Within Pass B, sub2 and sub3 share 30 internal landmarks on station 0/1 so they consolidate
    // into a single secondary cluster. Across passes, sub2 alone shares only 12 landmarks with Pass A
    // and sub3 alone shares only 12 landmarks with Pass A (both strictly below pooled min_total = 18!),
    // while the consolidated Pass B cluster shares 24 landmarks across 4 KFs with Pass A.
    const std::vector<SE3> poses_a0 = {make_pose(0.0, -0.5, 0.03), make_pose(20.0, -0.5, 0.03)};
    const std::vector<SE3> poses_a1 = {make_pose(0.2, -0.4, 0.02), make_pose(20.2, -0.4, 0.02)};
    const std::vector<SE3> poses_b0 = {make_pose(0.1, 0.5, -0.03), make_pose(20.1, 0.5, -0.03)};
    const std::vector<SE3> poses_b1 = {make_pose(0.3, 0.4, -0.02), make_pose(20.3, 0.4, -0.02)};

    std::vector<Eigen::Vector3d> br0, br1, ia0, ib0;
    for (int j = 0; j < 12; ++j)
        br0.emplace_back(ux(rng), uy(rng), uz_off(rng));
    for (int j = 0; j < 12; ++j)
        br1.emplace_back(ux(rng), uy(rng), 20.0 + uz_off(rng));
    for (int j = 0; j < 32; ++j) {
        ia0.emplace_back(ux(rng), uy(rng), uz_off(rng));
        ib0.emplace_back(ux(rng), uy(rng), uz_off(rng));
    }

    auto make_two_station_submap = [&](uint32_t sub_id, const std::vector<SE3>& poses,
                                       const std::vector<Eigen::Vector3d>& s0_br, size_t s0_br_off,
                                       const std::vector<Eigen::Vector3d>& s1_br, size_t s1_br_off,
                                       const std::vector<Eigen::Vector3d>& s0_int,
                                       const std::vector<QuantizedDesc>& int_descs,
                                       size_t uniq_off, const Sim3& S_sub_from_world) {
        TrackedSubmap sub;
        sub.submap_id = sub_id;
        sub.clip_id = sub_id;
        sub.camera = cam;
        sub.map = std::make_unique<SlamMap>();
        uint32_t prev_kf_id = 0;
        for (int s = 0; s < 2; ++s) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = (uint64_t(sub_id) << 32) | uint64_t(s);
            kf->clip_id = sub_id;
            kf->timestamp = double(sub_id) * 10.0 + double(s);
            const Eigen::Matrix3d R_cw_sub =
                orthonormalizeSO3(poses[s].R * S_sub_from_world.R.transpose());
            const Eigen::Vector3d c_sub = S_sub_from_world * poses[s].center();
            kf->pose_cw = SE3{R_cw_sub, -(R_cw_sub * c_sub)};

            std::vector<uint32_t> obs_lms;
            auto push_pt = [&](const Eigen::Vector3d& p_world, const QuantizedDesc& desc) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(0, poses[s] * p_world, uv, true))
                    return;
                const auto b = cam.unprojectSensor(0, uv);
                if (!b)
                    return;
                auto lm = sub.map->createLandmark(S_sub_from_world * p_world, 1, {0.5f, 0.5f, 0.5f});
                lm->descriptor = desc;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b;
                obs.rig_dir = *b;
                obs.sigma_px = 1.0f;
                kf->observations.push_back(obs);
                kf->descriptors.insert(kf->descriptors.end(), desc.begin(), desc.end());
                obs_lms.push_back(lm->id);
            };
            if (s == 0) {
                for (size_t j = 0; j < s0_br.size(); ++j)
                    push_pt(s0_br[j], bridge_descs[s0_br_off + j]);
                for (size_t j = 0; j < s0_int.size(); ++j)
                    push_pt(s0_int[j], int_descs[j]);
            } else {
                for (size_t j = 0; j < s1_br.size(); ++j)
                    push_pt(s1_br[j], bridge_descs[s1_br_off + j]);
            }
            for (int j = 0; j < 20; ++j) {
                const Eigen::Vector3d p(ux(rng), uy(rng), double(s) * 20.0 + uz_off(rng));
                push_pt(p, uniq_descs[uniq_off + size_t(s) * 20u + size_t(j)]);
            }

            kf->landmark_ids.assign(obs_lms.size(), 0);
            kf->grids[0].build(kf->observations, 0, cam.width(0), cam.height(0));
            kf->place_sig = sub.map->place_db.computeSignature(kf->descriptors, kf->observations.size());
            auto added = sub.map->addKeyframe(kf);
            for (size_t oi = 0; oi < obs_lms.size(); ++oi)
                sub.map->addObservation(added->id, uint32_t(oi), obs_lms[oi]);
            if (prev_kf_id != 0) {
                added->spanning_parent = prev_kf_id;
                sub.map->getKeyframe(prev_kf_id)->spanning_children.insert(added->id);
            }
            sub.map->updateCovisibility(added->id);
            prev_kf_id = added->id;
        }
        return sub;
    };

    Sim3 S_pass_b;
    S_pass_b.s = 1.25;
    S_pass_b.R = expSO3(Eigen::Vector3d(-0.06, 0.12, -0.04));
    S_pass_b.t = Eigen::Vector3d(-1.7, 0.8, 1.4);

    // sub0 sees br0 on s0 + br1 on s1 + Pass-A internal; sub1 shares Pass-A internal with sub0.
    // sub2 sees ONLY br0 on s0 (12 shared < 14 single and < 18 pooled!) + Pass-B internal.
    // sub3 sees ONLY br1 on s1 (12 shared < 14 single and < 18 pooled!) + Pass-B internal.
    // Together, the consolidated Pass-B cluster shares 24 landmarks across both stations with Pass A!
    std::vector<TrackedSubmap> submaps;
    submaps.push_back(make_two_station_submap(0, poses_a0, br0, 0, br1, 12, ia0, pass_a_internal, 0, Sim3{}));
    submaps.push_back(make_two_station_submap(1, poses_a1, {}, 0, {}, 0, ia0, pass_a_internal, 40, Sim3{}));
    submaps.push_back(make_two_station_submap(2, poses_b0, br0, 0, {}, 0, ib0, pass_b_internal, 80, S_pass_b));
    submaps.push_back(make_two_station_submap(3, poses_b1, {}, 0, br1, 12, ib0, pass_b_internal, 120, S_pass_b));

    SlamMap merged_map;
    CameraModel merged_cam = cam;
    SubmapMergeOptions mopts;
    mopts.fix_scale = false;
    mopts.min_place_score = 0.12f;
    mopts.min_inliers = 14;
    mopts.run_global_ba = false;

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    EXPECT_EQ(report.submaps_merged, 4u);
    EXPECT_EQ(report.submaps_disconnected, 0u);

    std::lock_guard lock(merged_map.mutex);
    size_t checked_b0 = 0, checked_b1 = 0;
    for (const uint32_t kid : merged_map.keyframe_order) {
        const auto kf = merged_map.getKeyframe(kid);
        if (!kf)
            continue;
        const size_t st = size_t(kf->frame_id & 0xFFFFFFFFu);
        if (kf->clip_id == 2) {
            EXPECT_LT((kf->pose_cw.center() - poses_b0[st].center()).norm(), 0.05);
            ++checked_b0;
        } else if (kf->clip_id == 3) {
            EXPECT_LT((kf->pose_cw.center() - poses_b1[st].center()).norm(), 0.05);
            ++checked_b1;
        }
    }
    EXPECT_EQ(checked_b0, 2u);
    EXPECT_EQ(checked_b1, 2u);
}

TEST(NativeSlamEngine, ChunkEncodedFrameIdTracksIdenticallyToLocalFrameId) {
    const Calibration cal = makePinhole(1280, 960, 820.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    std::vector<Eigen::Vector3d> pts;
    pts.reserve(240);
    for (int i = 0; i < 240; ++i) {
        const double u = double(i + 1);
        const double x = -3.2 + 6.4 * std::fmod(u * 0.61803398875, 1.0);
        const double y = -2.2 + 4.4 * std::fmod(u * 0.38196601125 + 0.13, 1.0);
        const double z = 3.5 + 4.5 * std::fmod(u * 0.75487766625 + 0.27, 1.0);
        pts.emplace_back(x, y, z);
    }
    const auto descs = makeDistinctDescriptors(pts.size(), 424242);

    auto run_with_chunk_prefix = [&](uint64_t chunk_index) {
        EngineConfig cfg;
        cfg.enable_loop_closure = false;
        cfg.deterministic_ordered_mapping = true;
        cfg.final_global_ba_budget_seconds = 0.0;
        SlamEngine engine(cam, cfg, std::stop_token{});

        for (int f = 0; f < 18; ++f) {
            const double t = double(f) * 0.25;
            const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(-0.03 * double(f), Eigen::Vector3d::UnitY()).toRotationMatrix();
            const Eigen::Vector3d center(double(f) * 0.18, 0.06 * std::sin(double(f) * 0.5), 0.04 * std::cos(double(f) * 0.4));
            const SE3 T_cw{R_wc.transpose(), -(R_wc.transpose() * center)};

            FrameData fd;
            fd.frame_id = (chunk_index << 32) | uint64_t(f);
            fd.clip_id = uint32_t(chunk_index);
            fd.timestamp = t;
            fd.observations.reserve(pts.size());
            fd.descriptors.reserve(pts.size() * kRootSiftDim);
            for (size_t i = 0; i < pts.size(); ++i) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(0, T_cw * pts[i], uv, true, 6.0))
                    continue;
                const auto b = cam.unprojectSensor(0, uv);
                if (!b)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b;
                obs.rig_dir = *b;
                obs.sigma_px = 1.0f;
                obs.physical_group = uint32_t(i);
                obs.raw_index = uint32_t(i);
                fd.observations.push_back(obs);
                fd.descriptors.insert(fd.descriptors.end(), descs[i].begin(), descs[i].end());
            }
            fd.grids[0].build(fd.observations, 0, cal.width, cal.height);
            (void)engine.processFrame(fd);
        }
        engine.stopWorkers();
        std::vector<SE3> poses;
        std::lock_guard lock(engine.map().mutex);
        poses.reserve(engine.map().keyframe_order.size());
        for (const uint32_t kid : engine.map().keyframe_order) {
            if (const auto kf = engine.map().getKeyframe(kid); kf && !kf->erased)
                poses.push_back(kf->pose_cw);
        }
        return poses;
    };

    const auto poses_solo = run_with_chunk_prefix(0);
    const auto poses_chunk5 = run_with_chunk_prefix(5);
    ASSERT_GE(poses_solo.size(), 4u);
    ASSERT_EQ(poses_solo.size(), poses_chunk5.size());
    for (size_t i = 0; i < poses_solo.size(); ++i) {
        EXPECT_LT((poses_solo[i].R - poses_chunk5[i].R).norm(), 1e-12);
        EXPECT_LT((poses_solo[i].t - poses_chunk5[i].t).norm(), 1e-12);
    }
}

namespace {
    void appendProtoVarint(std::vector<uint8_t>& out, uint64_t v) {
        while (v >= 0x80) {
            out.push_back(static_cast<uint8_t>((v & 0x7fu) | 0x80u));
            v >>= 7;
        }
        out.push_back(static_cast<uint8_t>(v));
    }

    void appendProtoString(std::vector<uint8_t>& out, const uint32_t field_num, const std::string_view value) {
        appendProtoVarint(out, (uint64_t(field_num) << 3) | 2u);
        appendProtoVarint(out, value.size());
        out.insert(out.end(), value.begin(), value.end());
    }

    void appendProtoInt(std::vector<uint8_t>& out, const uint32_t field_num, const uint64_t value) {
        appendProtoVarint(out, (uint64_t(field_num) << 3) | 0u);
        appendProtoVarint(out, value);
    }

    void writeMinimalInsvTrailer(const std::filesystem::path& path, const std::vector<uint8_t>& maker_pb,
                                 const bool legacy = false, const size_t extra_prefix = 0,
                                 const uint32_t extra_record_size = 0) {
        std::vector<uint8_t> buf(extra_prefix, 0);
        buf.insert(buf.end(), maker_pb.begin(), maker_pb.end());
        auto push_u16 = [&](uint16_t v) {
            buf.push_back(uint8_t(v & 0xffu));
            buf.push_back(uint8_t((v >> 8) & 0xffu));
        };
        auto push_u32 = [&](uint32_t v) {
            for (unsigned s = 0; s < 32; s += 8)
                buf.push_back(uint8_t((v >> s) & 0xffu));
        };
        // Directory: single 0x101 (MakerMetadataProtobuf) entry at offset 0.
        if (!legacy) {
            push_u16(0x0101u);
            push_u32(static_cast<uint32_t>(maker_pb.size()));
            push_u32(0u);
        }
        // 78-byte terminal footer.
        const uint32_t dir_len = legacy ? static_cast<uint32_t>(maker_pb.size()) + extra_record_size : 10u;
        const uint32_t trailer_len = static_cast<uint32_t>(buf.size()) + 78u;
        std::array<uint8_t, 78> footer{};
        auto put_u32 = [&](size_t off, uint32_t v) {
            for (unsigned i = 0; i < 4; ++i)
                footer[off + i] = uint8_t((v >> (8 * i)) & 0xffu);
        };
        if (legacy) {
            footer[0] = 1u;
            footer[1] = 1u;
        }
        put_u32(2, dir_len);
        put_u32(38, trailer_len);
        put_u32(42, 3u);
        constexpr std::string_view kMagic = "8db42d694ccc418790edff439fe026bf";
        std::memcpy(footer.data() + 78 - kMagic.size(), kMagic.data(), kMagic.size());
        buf.insert(buf.end(), footer.begin(), footer.end());
        std::ofstream out(lfs::core::native_fs::native_path(path), std::ios::binary);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    rig::RigFrontendOptions makeSyntheticDualFisheyeBody(
        const int size,
        const double fx0, const double fy0, const double cx0, const double cy0,
        const double fx1, const double fy1, const double cx1, const double cy1,
        const Eigen::Matrix3d& R_10,
        const Eigen::Vector3d& t_10 = Eigen::Vector3d::Zero(),
        const std::array<double, 4>& k0 = {0.08, -0.025, 0.003, -0.0005},
        const std::array<double, 4>& k1 = {0.075, -0.022, 0.0025, -0.0004}) {
        rig::RigFrontendOptions opts;
        opts.processing_width_per_camera = size;
        opts.processing_height_per_camera = size;
        opts.single_lens = -1;
        opts.canonical_features = true;

        const std::array<double, 2> fxs{fx0, fx1};
        const std::array<double, 2> fys{fy0, fy1};
        const std::array<double, 2> cxs{cx0, cx1};
        const std::array<double, 2> cys{cy0, cy1};
        const std::array<std::array<double, 4>, 2> ks{k0, k1};
        const std::array<Eigen::Matrix3d, 2> Rs{Eigen::Matrix3d::Identity(), R_10};
        const std::array<Eigen::Vector3d, 2> ts{Eigen::Vector3d::Zero(), t_10};

        for (unsigned s = 0; s < 2; ++s) {
            auto& cam = opts.cameras[s];
            cam.video_stream_index = int(s);
            cam.inverse_branch = rig::InverseBranch::RejectAmbiguous;
            cam.R_sr = Rs[s];
            cam.t_sr = ts[s];
            cam.image.scale_x = 1.0;
            cam.image.scale_y = 1.0;
            cam.image.offset_x = 0.0;
            cam.image.offset_y = 0.0;
            cam.image.output_width = size;
            cam.image.output_height = size;
            cam.calibration.model = rig::LensModel::ThetaPolynomial4;
            cam.calibration.width = size;
            cam.calibration.height = size;
            cam.calibration.camera_matrix << fxs[s], 0.0, cxs[s], 0.0, fys[s], cys[s], 0.0, 0.0, 1.0;
            cam.calibration.theta_polynomial = ks[s];
            cam.calibration.theta_max = 1.85;
        }
        return opts;
    }
} // namespace

TEST(MultiBodyDualFisheye, LegacyInsvTrailerValidatesDescriptorBounds) {
    const auto dir = lfs::core::native_fs::temp_directory_path() /
                     ("lfs_insv_legacy_test_" + lfs::core::generate_uuid_v4().to_string());
    lfs::core::native_fs::create_directories(dir);
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code ec;
            lfs::core::native_fs::remove_all(dir, ec);
        }
    } cleanup{dir};

    std::vector<uint8_t> maker;
    appendProtoString(maker, 2, "Insta360 ONE X2");
    const auto valid = dir / "legacy.insv";
    const auto truncated = dir / "truncated.insv";
    const auto oversized = dir / "oversized.insv";
    writeMinimalInsvTrailer(valid, maker, true);
    writeMinimalInsvTrailer(truncated, maker, true, 1);
    writeMinimalInsvTrailer(oversized, maker, true, 0, 1);

    const auto parsed = readInsvMetadata(valid);
    ASSERT_TRUE(parsed.maker);
    EXPECT_EQ(parsed.maker->camera_type, "Insta360 ONE X2");
    EXPECT_EQ(parsed.records.size(), 1u);
    const auto identity = readInsvMetadata(valid, {.maker_only = true});
    ASSERT_TRUE(identity.maker);
    EXPECT_EQ(identity.maker->camera_type, parsed.maker->camera_type);
    EXPECT_TRUE(identity.records.empty());
    EXPECT_THROW(readInsvMetadata(truncated), std::runtime_error);
    EXPECT_THROW(readInsvMetadata(oversized), std::runtime_error);

    // Fail closed when container probes fail (unreadable non-container stubs are never rewritten/deduplicated).
    const auto stub_primary = dir / "VID_20200101_010101_00_001.insv";
    const auto stub_secondary = dir / "VID_20200101_010101_10_001.insv";
    {
        std::ofstream file(lfs::core::native_fs::native_path(stub_secondary), std::ios::binary);
        file.put('x');
        ASSERT_TRUE(file);
    }
    writeMinimalInsvTrailer(stub_primary, maker, true);
    EXPECT_EQ(resolveRecordingVideoPaths({stub_secondary}, CameraVendor::Auto), (std::vector{stub_secondary}));
    EXPECT_EQ(resolveRecordingVideoPaths({stub_primary, stub_secondary}, CameraVendor::Auto),
              (std::vector{stub_primary, stub_secondary}));

    // With valid compatible single-track containers, oversized primary trailer is rejected
    // while valid primary trailer resolves the companion to the primary.
    const auto write_tiny_mp4 = [](const std::filesystem::path& path) -> bool {
        const AVCodec* enc_codec = avcodec_find_encoder(AV_CODEC_ID_MJPEG);
        if (!enc_codec)
            enc_codec = avcodec_find_encoder(AV_CODEC_ID_MPEG4);
        if (!enc_codec)
            return false;
        AVFormatContext* fmt = nullptr;
        if (avformat_alloc_output_context2(&fmt, nullptr, "mp4", path.string().c_str()) < 0 || !fmt)
            return false;
        auto close_fmt = [](AVFormatContext* c) {
            if (c) {
                if (c->pb)
                    avio_closep(&c->pb);
                avformat_free_context(c);
            }
        };
        std::unique_ptr<AVFormatContext, decltype(close_fmt)> fmt_guard(fmt, close_fmt);
        AVCodecContext* enc = avcodec_alloc_context3(enc_codec);
        if (!enc)
            return false;
        auto close_enc = [](AVCodecContext* c) { avcodec_free_context(&c); };
        std::unique_ptr<AVCodecContext, decltype(close_enc)> enc_guard(enc, close_enc);
        enc->width = 64;
        enc->height = 64;
        enc->pix_fmt = (enc_codec->id == AV_CODEC_ID_MJPEG) ? AV_PIX_FMT_YUVJ420P : AV_PIX_FMT_YUV420P;
        enc->time_base = {1, 30};
        enc->framerate = {30, 1};
        if (fmt->oformat->flags & AVFMT_GLOBALHEADER)
            enc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        if (avcodec_open2(enc, enc_codec, nullptr) < 0)
            return false;
        AVStream* st = avformat_new_stream(fmt, nullptr);
        if (!st)
            return false;
        st->time_base = enc->time_base;
        if (avcodec_parameters_from_context(st->codecpar, enc) < 0)
            return false;
        if (avio_open(&fmt->pb, path.string().c_str(), AVIO_FLAG_WRITE) < 0)
            return false;
        if (avformat_write_header(fmt, nullptr) < 0)
            return false;
        AVFrame* frame = av_frame_alloc();
        AVPacket* pkt = av_packet_alloc();
        auto cleanup_fp = [&]() {
            av_packet_free(&pkt);
            av_frame_free(&frame);
        };
        frame->format = enc->pix_fmt;
        frame->width = enc->width;
        frame->height = enc->height;
        if (av_frame_get_buffer(frame, 0) < 0) {
            cleanup_fp();
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            av_frame_make_writable(frame);
            std::memset(frame->data[0], 128, static_cast<size_t>(frame->linesize[0]) * frame->height);
            std::memset(frame->data[1], 128, static_cast<size_t>(frame->linesize[1]) * (frame->height / 2));
            std::memset(frame->data[2], 128, static_cast<size_t>(frame->linesize[2]) * (frame->height / 2));
            frame->pts = i;
            if (avcodec_send_frame(enc, frame) < 0) {
                cleanup_fp();
                return false;
            }
            while (avcodec_receive_packet(enc, pkt) == 0) {
                av_packet_rescale_ts(pkt, enc->time_base, st->time_base);
                pkt->stream_index = st->index;
                av_interleaved_write_frame(fmt, pkt);
                av_packet_unref(pkt);
            }
        }
        avcodec_send_frame(enc, nullptr);
        while (avcodec_receive_packet(enc, pkt) == 0) {
            av_packet_rescale_ts(pkt, enc->time_base, st->time_base);
            pkt->stream_index = st->index;
            av_interleaved_write_frame(fmt, pkt);
            av_packet_unref(pkt);
        }
        cleanup_fp();
        return av_write_trailer(fmt) >= 0;
    };
    const auto primary = dir / "VID_20200101_010101_00_002.insv";
    const auto secondary = dir / "VID_20200101_010101_10_002.insv";
    const auto trailer_tmp = dir / "trailer.bin";
    ASSERT_TRUE(write_tiny_mp4(secondary));
    auto append_trailer_to = [&](const std::filesystem::path& dst, uint32_t extra_trailer_len) {
        ASSERT_TRUE(write_tiny_mp4(dst));
        writeMinimalInsvTrailer(trailer_tmp, maker, true, 0, extra_trailer_len);
        std::ifstream tin(lfs::core::native_fs::native_path(trailer_tmp), std::ios::binary);
        std::vector<char> tbytes((std::istreambuf_iterator<char>(tin)), {});
        std::ofstream dout(lfs::core::native_fs::native_path(dst), std::ios::binary | std::ios::app);
        dout.write(tbytes.data(), static_cast<std::streamsize>(tbytes.size()));
        ASSERT_TRUE(dout.good());
    };
    append_trailer_to(primary, 1);
    EXPECT_EQ(resolveRecordingVideoPaths({secondary}, CameraVendor::Auto), (std::vector{secondary}));
    append_trailer_to(primary, 0);
    EXPECT_EQ(resolveRecordingVideoPaths({secondary}, CameraVendor::Auto), (std::vector{primary}));
}

TEST(SlamCapturePath, IgnoresInsta360PreviewFilesInVideoFolders) {
    namespace fs = std::filesystem;
    const auto root = lfs::core::native_fs::temp_directory_path() /
                      ("lfs_slam_insta360_proxy_" + lfs::core::generate_uuid_v4().to_string());
    const auto folder = root / "videos";
    lfs::core::native_fs::create_directories(folder);
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            std::error_code ec;
            lfs::core::native_fs::remove_all(root, ec);
        }
    } cleanup{root};
    for (const char* name : {"VID_20201031_094049_00_188.insv", "VID_20201031_094049_10_188.insv",
                             "LRV_20201031_094049_11_188.insv", "lrv_20201031_094049_01_188.INSV",
                             "VID_20221023_104947_00_238.insv", "VID_20221023_104947_10_238.insv",
                             "LRV_20221023_104947_11_238.lrv", "LRV_custom.insv",
                             "LRV_20201031_094049_00_188.insv", "LRV_2020103X_094049_11_188.insv",
                             "LRV_20201031_094049_11_18A.insv"}) {
        std::ofstream(lfs::core::native_fs::native_path(folder / name), std::ios::binary) << "ftypmp42";
    }
    const std::vector<fs::path> expected{
        folder / "LRV_2020103X_094049_11_188.insv",
        folder / "LRV_20201031_094049_00_188.insv", folder / "LRV_20201031_094049_11_18A.insv",
        folder / "LRV_custom.insv",
        folder / "VID_20201031_094049_00_188.insv", folder / "VID_20201031_094049_10_188.insv",
        folder / "VID_20221023_104947_00_238.insv", folder / "VID_20221023_104947_10_238.insv"};
    EXPECT_EQ(lfs::core::discover_slam_video_files(folder), expected);
    EXPECT_EQ(lfs::core::discover_slam_video_files(root), expected);
    const auto bundle = lfs::core::classify_slam_capture_drop({root});
    EXPECT_EQ(bundle.videos, expected);
    EXPECT_TRUE(bundle.is_clean_slam_drop());

    const auto proxies_only = root / "proxies";
    lfs::core::native_fs::create_directories(proxies_only);
    std::ofstream(lfs::core::native_fs::native_path(proxies_only / "LRV_20201031_094049_11_188.insv"), std::ios::binary) << "ftypmp42";
    std::ofstream(lfs::core::native_fs::native_path(proxies_only / "LRV_20221023_104947_11_238.lrv"), std::ios::binary) << "ftypmp42";
    EXPECT_TRUE(lfs::core::discover_slam_video_files(proxies_only).empty());
    EXPECT_FALSE(lfs::core::resolve_slam_capture_path(proxies_only).has_value());
    // Explicit file selection retains its existing semantics, while folder
    // discovery with a master and preview returns only the master.
    const auto proxy = proxies_only / "LRV_20201031_094049_11_188.insv";
    EXPECT_EQ(lfs::core::discover_slam_video_files(proxy), (std::vector{proxy}));
    const auto master = proxies_only / "VID_20201031_094049_00_188.insv";
    std::ofstream(lfs::core::native_fs::native_path(master), std::ios::binary) << "ftypmp42";
    EXPECT_EQ(lfs::core::discover_slam_video_files(proxies_only), (std::vector{master}));
    EXPECT_EQ(lfs::core::resolve_slam_capture_path(proxies_only), std::optional{master});
    EXPECT_EQ(lfs::core::classify_slam_capture_drop({master, proxy}).videos, (std::vector{proxy, master}));
    ASSERT_TRUE(lfs::core::native_fs::remove(master));
    const auto movie = proxies_only / "clip.mp4";
    std::ofstream(lfs::core::native_fs::native_path(movie), std::ios::binary) << "ftypmp42";
    EXPECT_EQ(lfs::core::discover_slam_video_files(proxies_only), (std::vector{movie}));
}

TEST(MultiBodyDualFisheye, SplitInsvExportsCommonTailAndRejectsRemovedLens) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required by VideoEncoder";

    const auto dir = lfs::core::native_fs::temp_directory_path() /
                     ("lfs_insv_pair_" + lfs::core::generate_uuid_v4().to_string());
    lfs::core::native_fs::create_directories(dir);
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code ec;
            lfs::core::native_fs::remove_all(dir, ec);
        }
    } cleanup{dir};

    const auto primary = dir / "VID_20200101_010101_00_001.insv";
    const auto secondary = dir / "VID_20200101_010101_10_001.insv";
    const auto encode = [&](const std::filesystem::path& path, const int count, const float intensity) {
        const auto mp4 = dir / "fixture.mp4";
        lfs::io::video::VideoEncoder encoder;
        ASSERT_TRUE(encoder.open(mp4, {.preset = lfs::io::video::VideoPreset::CUSTOM,
                                       .width = 64,
                                       .height = 64,
                                       .framerate = 4})
                        .has_value());
        const auto frame = lfs::core::Tensor::from_vector(
            std::vector<float>(64 * 64 * 3, intensity), {64, 64, 3}, lfs::core::Device::CUDA);
        for (int i = 0; i < count; ++i)
            ASSERT_TRUE(encoder.writeFrameGpu(frame.ptr<float>(), 64, 64, frame.stream()).has_value());
        ASSERT_TRUE(encoder.close().has_value());
        lfs::core::native_fs::rename(mp4, path);
    };
    ASSERT_NO_FATAL_FAILURE(encode(primary, 5, 0.2f));
    ASSERT_NO_FATAL_FAILURE(encode(secondary, 4, 0.8f));
    std::vector<uint8_t> maker;
    appendProtoString(maker, 2, "Insta360 ONE X2");
    const auto trailer = dir / "trailer.bin";
    writeMinimalInsvTrailer(trailer, maker, true);
    {
        std::ifstream input(lfs::core::native_fs::native_path(trailer), std::ios::binary);
        std::ofstream output(lfs::core::native_fs::native_path(primary), std::ios::binary | std::ios::app);
        output << input.rdbuf();
        ASSERT_TRUE(output);
    }

    const auto proxy = dir / "LRV_20200101_010101_11_001.insv";
    ASSERT_TRUE(lfs::core::native_fs::copy_file(primary, proxy));
    const auto folder_source = CaptureSource::open(dir);
    ASSERT_EQ(folder_source->clipCount(), 1u);
    ASSERT_EQ(folder_source->lensCount(), 2u);
    EXPECT_EQ(folder_source->videoPaths(), (std::vector{primary}));

    const auto source = CaptureSource::open(std::vector{secondary, primary});
    ASSERT_EQ(source->clipCount(), 1u);
    ASSERT_EQ(source->lensCount(), 2u);
    EXPECT_EQ(source->frameTimes(0), (std::vector<double>{0.0, 0.25, 0.5, 0.75}));
    EXPECT_EQ(source->frameTimes(0), source->frameTimes(1));
    const auto metadata = readRecordingMetadata(primary, CameraVendor::Auto);
    EXPECT_TRUE(metadata.hasPairedSplitInsvTracks());
    const auto explicit_calibration = dir / "rig.json";
    {
        std::ofstream file(lfs::core::native_fs::native_path(explicit_calibration));
        file << "{}";
    }
    EXPECT_THROW(loadRecordingRigConfiguration(metadata, explicit_calibration, 64), std::invalid_argument);
    {
        RigVideoOptions reader_options;
        const auto indices = recordingRigTrackIndices(metadata, {0, 0});
        EXPECT_EQ(indices, (std::array<size_t, 2>{0, 1}));
        configureRecordingRigInputs(reader_options, metadata, primary, indices);
        EXPECT_EQ(reader_options.cameras[0].path, primary);
        EXPECT_EQ(reader_options.cameras[1].path, secondary);
        RigVideo reader(reader_options);
        RigVideoFrame pair;
        for (size_t i = 0; i < 4; ++i)
            ASSERT_TRUE(reader.next(pair));
        EXPECT_FALSE(reader.next(pair));
        EXPECT_FALSE(reader.diagnostics().unequal_end_of_stream);
        reader.seek(0.5);
        ASSERT_TRUE(reader.next(pair, 0.5));
        EXPECT_NEAR(pair.timestamp, 0.5, 1e-8);
        EXPECT_FALSE(reader.next(pair, 1.0));
        EXPECT_FALSE(reader.diagnostics().failed);

        reader_options.cameras[1].source_to_rig_offset_ns = 1'000'000;
        RigVideo skewed(reader_options);
        EXPECT_THROW(skewed.next(pair), std::runtime_error);
        EXPECT_EQ(skewed.diagnostics().timestamp_mismatches, 1u);
    }

    lfs::io::CaptureRange tail;
    tail.in_time = 0.75;
    const auto output_dir = dir / "valid_export";
    EXPECT_EQ(source->exportFrames(tail, output_dir, "png", 90).written_frames, 2u);
    std::ifstream left(lfs::core::native_fs::native_path(output_dir / "frame_000003_lens1.png"), std::ios::binary);
    std::ifstream right(lfs::core::native_fs::native_path(output_dir / "frame_000003_lens2.png"), std::ios::binary);
    ASSERT_TRUE(left && right);
    EXPECT_FALSE(std::equal(std::istreambuf_iterator<char>(left), {}, std::istreambuf_iterator<char>(right), {}));
    ASSERT_TRUE(lfs::core::native_fs::remove(secondary));
    EXPECT_THROW((void)source->exportFrames(tail, dir / "stale_export", "png", 90), std::runtime_error);
    EXPECT_FALSE(lfs::core::native_fs::exists(dir / "stale_export"));
    Options options;
    options.video = primary;
    options.capture_source = source;
    Session session;
    EXPECT_THROW(session.start(options), std::runtime_error);

    const auto mono_source = CaptureSource::open(primary);
    ASSERT_EQ(mono_source->lensCount(), 1u);
    ASSERT_NO_FATAL_FAILURE(encode(secondary, 4, 0.8f));
    options.capture_source = mono_source;
    EXPECT_THROW(session.start(options), std::runtime_error);
    EXPECT_THROW((void)mono_source->exportFrames(tail, dir / "new_lens_export", "png", 90), std::runtime_error);
    EXPECT_FALSE(lfs::core::native_fs::exists(dir / "new_lens_export"));
    ASSERT_TRUE(lfs::core::native_fs::remove(secondary));
    ASSERT_NO_FATAL_FAILURE(encode(secondary, 2, 0.8f));
    EXPECT_THROW((void)CaptureSource::open(primary), std::invalid_argument);
}

TEST(MultiBodyDualFisheye, SingleLensInsta360Mp4UsesAutoPinholeWithoutSplitPairing) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required by VideoEncoder";

    const auto dir = lfs::core::native_fs::temp_directory_path() /
                     ("lfs_insta360_single_mp4_" + lfs::core::generate_uuid_v4().to_string());
    lfs::core::native_fs::create_directories(dir);
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code ec;
            lfs::core::native_fs::remove_all(dir, ec);
        }
    } cleanup{dir};

    const auto encode_16x9 = [&](const std::filesystem::path& path, const int count, const float intensity) {
        const auto mp4 = dir / "fixture.mp4";
        lfs::io::video::VideoEncoder encoder;
        ASSERT_TRUE(encoder.open(mp4, {.preset = lfs::io::video::VideoPreset::CUSTOM,
                                       .width = 128,
                                       .height = 72,
                                       .framerate = 4})
                        .has_value());
        const auto frame = lfs::core::Tensor::from_vector(
            std::vector<float>(128 * 72 * 3, intensity), {72, 128, 3}, lfs::core::Device::CUDA);
        for (int i = 0; i < count; ++i)
            ASSERT_TRUE(encoder.writeFrameGpu(frame.ptr<float>(), 128, 72, frame.stream()).has_value());
        ASSERT_TRUE(encoder.close().has_value());
        lfs::core::native_fs::rename(mp4, path);
    };
    const auto append_insta_trailer = [&](const std::filesystem::path& path,
                                          std::string_view camera_type,
                                          std::string_view offset_v3 = {}) {
        std::vector<uint8_t> maker;
        appendProtoString(maker, 2, camera_type);
        if (!offset_v3.empty())
            appendProtoString(maker, 54, offset_v3);
        const auto trailer = dir / "trailer.bin";
        writeMinimalInsvTrailer(trailer, maker, true);
        std::ifstream input(lfs::core::native_fs::native_path(trailer), std::ios::binary);
        std::ofstream output(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::app);
        output << input.rdbuf();
        ASSERT_TRUE(output);
    };

    // 1. Single-lens Insta360 X5 16:9 .mp4 with 1-lens offset_v3 sensor profile and sibling _10_.mp4.
    const auto x5_primary = dir / "VID_20260509_154718_00_209.mp4";
    const auto x5_sibling = dir / "VID_20260509_154718_10_209.mp4";
    ASSERT_NO_FATAL_FAILURE(encode_16x9(x5_primary, 4, 0.35f));
    ASSERT_NO_FATAL_FAILURE(encode_16x9(x5_sibling, 4, 0.65f));
    ASSERT_NO_FATAL_FAILURE(append_insta_trailer(
        x5_primary, "Insta360 X5",
        "1_1.0_2500.0_2500.0_2688.0_2688.0_0_0_0_0_0_0_0_0_0_0_0_5376_5376_0_1"));

    EXPECT_EQ(resolveRecordingVideoPaths({x5_sibling, x5_primary}, CameraVendor::Auto),
              (std::vector{x5_sibling, x5_primary}));

    const auto meta_x5 = readRecordingMetadata(x5_primary, CameraVendor::Auto);
    EXPECT_EQ(meta_x5.detected_vendor, CameraVendor::Insta360);
    EXPECT_EQ(meta_x5.report.at("product"), "Insta360 X5");
    EXPECT_TRUE(meta_x5.report.at("tracking_calibration_ready").get<bool>());
    ASSERT_TRUE(meta_x5.tracking_calibration.has_value());
    EXPECT_EQ(meta_x5.report.at("tracking_calibration_kind"), "auto_pinhole");
    EXPECT_EQ(meta_x5.report.at("video_tracks").size(), 1u);
    EXPECT_FALSE(meta_x5.hasPairedSplitInsvTracks());
    ASSERT_EQ(meta_x5.report.at("lens_calibration_profiles").size(), 1u);
    ASSERT_EQ(meta_x5.report.at("lenses").size(), 1u);
    EXPECT_EQ(meta_x5.report.at("lenses")[0].at("profile_id"), "single:active");
    EXPECT_EQ(meta_x5.report.at("lenses")[0].at("model"), "PINHOLE");

    Calibration loaded_cal;
    ASSERT_NO_THROW(loaded_cal = loadCalibration(x5_primary, {}, 128, 72, CameraVendor::Auto));
    EXPECT_EQ(loaded_cal.model, Calibration::Model::Pinhole);
    EXPECT_EQ(loaded_cal.width, 128);
    EXPECT_EQ(loaded_cal.height, 72);
    EXPECT_NEAR(loaded_cal.fx, 0.60 * std::hypot(128.0, 72.0), 1e-6);

    // 2. Single-lens Insta360 X3 .mp4 must also NOT pair with sibling _10_.mp4.
    const auto x3_mp4 = dir / "VID_20260509_154718_00_210.mp4";
    const auto x3_sibling_mp4 = dir / "VID_20260509_154718_10_210.mp4";
    ASSERT_NO_FATAL_FAILURE(encode_16x9(x3_mp4, 4, 0.4f));
    ASSERT_NO_FATAL_FAILURE(encode_16x9(x3_sibling_mp4, 4, 0.7f));
    ASSERT_NO_FATAL_FAILURE(append_insta_trailer(x3_mp4, "Insta360 X3"));
    const auto meta_x3_mp4 = readRecordingMetadata(x3_mp4, CameraVendor::Auto);
    EXPECT_EQ(meta_x3_mp4.report.at("video_tracks").size(), 1u);
    EXPECT_FALSE(meta_x3_mp4.hasPairedSplitInsvTracks());
    EXPECT_TRUE(meta_x3_mp4.report.at("tracking_calibration_ready").get<bool>());
    EXPECT_NO_THROW((void)loadCalibration(x3_mp4, {}, 128, 72, CameraVendor::Auto));

    // 3. Unpaired split .insv (Insta360 X3 without _10_.insv) still rejects single-lens tracking.
    const auto x3_unpaired_insv = dir / "VID_20260509_154718_00_211.insv";
    ASSERT_NO_FATAL_FAILURE(encode_16x9(x3_unpaired_insv, 4, 0.4f));
    ASSERT_NO_FATAL_FAILURE(append_insta_trailer(x3_unpaired_insv, "Insta360 X3"));
    const auto meta_x3_insv = readRecordingMetadata(x3_unpaired_insv, CameraVendor::Auto);
    EXPECT_FALSE(meta_x3_insv.report.at("tracking_calibration_ready").get<bool>());
    EXPECT_FALSE(meta_x3_insv.tracking_calibration.has_value());
    EXPECT_THROW((void)loadCalibration(x3_unpaired_insv, {}, 128, 72, CameraVendor::Auto), std::runtime_error);
}

TEST(MultiBodyDualFisheye, Insta360SingleLensFisheyeDerivationAndEpipolarSelection) {
    // 1. Construct realistic single-lens Insta360 X5 metadata with offset_v3 and window_crop_info.
    InsvMetadata insv;
    InsvMakerMetadata maker;
    maker.camera_type = "Insta360 X5";
    maker.window_crop_info[1] = {5376};
    maker.window_crop_info[2] = {5376};
    maker.window_crop_info[3] = {4352};
    maker.window_crop_info[4] = {3264};
    maker.window_crop_info[5] = {0};
    maker.window_crop_info[6] = {0};

    InsvCalibrationProfile prof_v3;
    prof_v3.protobuf_field = 54;
    prof_v3.field_name = "offset_v3";
    InsvLensCalibration lens;
    lens.xi = 2.0;
    lens.fx = 4288.56;
    lens.fy = 4288.38;
    lens.cx = 2720.64;
    lens.cy = 2679.80;
    lens.roll = 89.93;
    lens.k1 = 0.18755159;
    lens.k2 = 2.08956480;
    lens.k3 = -3.30193400;
    lens.width = 5376;
    lens.height = 5376;
    prof_v3.lenses.push_back(lens);
    maker.calibration_profiles.push_back(prof_v3);
    insv.maker = maker;

    const auto cands = deriveInsta360SingleLensFisheyeCandidates(insv, 3840, 2160);
    ASSERT_EQ(cands.size(), 3u);
    EXPECT_EQ(cands[0].crop_label, "window_crop");
    EXPECT_EQ(cands[1].crop_label, "full_sensor");
    EXPECT_EQ(cands[2].crop_label, "native_crop");
    EXPECT_EQ(cands[0].calibration.model, Calibration::Model::Fisheye);
    EXPECT_TRUE(cands[0].calibration.isNominalEmbeddedFisheye());
    EXPECT_NEAR(cands[0].calibration.fx, 1261.4, 2.0);
    EXPECT_LT(cands[0].fit_max_px, 0.15);
    EXPECT_LT(cands[0].fit_rms_px, 0.05);

    // Also verify offset_v6-only fallback derives an accurate fisheye candidate.
    InsvMetadata insv_v6;
    InsvMakerMetadata maker_v6 = maker;
    maker_v6.calibration_profiles.clear();
    InsvCalibrationProfile prof_v6;
    prof_v6.protobuf_field = 111;
    prof_v6.field_name = "offset_v6";
    InsvLensCalibration lens_v6 = lens;
    lens_v6.fx = 4285.02;
    lens_v6.fy = 4284.87;
    lens_v6.distortion_v6 = std::array<double, 13>{
        0.22383261, 1.63351822, -1.20003903, -3.18776727, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    prof_v6.lenses.push_back(lens_v6);
    maker_v6.calibration_profiles.push_back(prof_v6);
    insv_v6.maker = maker_v6;
    const auto cands_v6 = deriveInsta360SingleLensFisheyeCandidates(insv_v6, 3840, 2160);
    ASSERT_GE(cands_v6.size(), 1u);
    EXPECT_EQ(cands_v6[0].crop_label, "window_crop");
    EXPECT_NEAR(cands_v6[0].calibration.fx, 1260.4, 3.0);
    EXPECT_LT(cands_v6[0].fit_max_px, 0.25);

    // 2. Synthesize 3 realistic two-view correspondence pairs at 960x540 probe resolution
    // from a 3D point cloud spanning both center and outer periphery (with optional pixel noise
    // and optional center-only spatial restriction).
    constexpr int kPW = 960, kPH = 540;
    auto make_pairs = [&](const Calibration& true_cal, const double noise_sigma_px = 0.0,
                          const bool center_only = false) {
        const Calibration scaled = true_cal.scaled(kPW, kPH);
        std::vector<MotionMatchPair> pairs;
        const std::array<Eigen::Vector3d, 3> translations = {
            Eigen::Vector3d(0.45, -0.05, 0.12),
            Eigen::Vector3d(-0.35, 0.18, 0.20),
            Eigen::Vector3d(0.28, 0.22, -0.15)};
        const std::array<Eigen::Vector3d, 3> rot_axes = {
            Eigen::Vector3d(0.03, 0.14, -0.02),
            Eigen::Vector3d(-0.08, -0.10, 0.04),
            Eigen::Vector3d(0.06, -0.12, -0.03)};
        std::mt19937 rng(42u);
        const double u_lo = center_only ? double(kPW) * 0.36 : 20.0;
        const double u_hi = center_only ? double(kPW) * 0.64 : double(kPW - 20);
        const double v_lo = center_only ? double(kPH) * 0.36 : 20.0;
        const double v_hi = center_only ? double(kPH) * 0.64 : double(kPH - 20);
        std::uniform_real_distribution<double> u_dist(u_lo, u_hi);
        std::uniform_real_distribution<double> v_dist(v_lo, v_hi);
        std::uniform_real_distribution<double> z_dist(1.8, 9.0);
        std::normal_distribution<double> noise_dist(0.0, noise_sigma_px > 0.0 ? noise_sigma_px : 1.0);
        for (size_t p = 0; p < 3; ++p) {
            const Eigen::Matrix3d R =
                Eigen::AngleAxisd(rot_axes[p].norm(), rot_axes[p].normalized()).toRotationMatrix();
            const Eigen::Vector3d t = translations[p];
            MotionMatchPair mp;
            for (int k = 0; k < 700 && mp.pts1.size() < 260; ++k) {
                const glm::dvec2 px1(u_dist(rng), v_dist(rng));
                const auto ray1 = scaled.bearing(px1);
                if (!ray1)
                    continue;
                const double depth = z_dist(rng);
                const Eigen::Vector3d X1(ray1->x * depth, ray1->y * depth, ray1->z * depth);
                const Eigen::Vector3d X2 = R * X1 + t;
                if (X2.z() <= 0.3)
                    continue;
                const auto px2 = scaled.project(glm::dvec3(X2.x(), X2.y(), X2.z()));
                if (!px2 || px2->x < 5.0 || px2->x >= double(kPW - 5) ||
                    px2->y < 5.0 || px2->y >= double(kPH - 5))
                    continue;
                glm::dvec2 p1 = px1;
                glm::dvec2 p2 = *px2;
                if (noise_sigma_px > 0.0) {
                    p1.x += noise_dist(rng);
                    p1.y += noise_dist(rng);
                    p2.x += noise_dist(rng);
                    p2.y += noise_dist(rng);
                }
                mp.pts1.push_back(p1);
                mp.pts2.push_back(p2);
            }
            pairs.push_back(std::move(mp));
        }
        return pairs;
    };

    std::vector<Calibration> cands_probe;
    for (const auto& c : cands)
        cands_probe.push_back(c.calibration.scaled(kPW, kPH));

    Calibration pinhole_base;
    pinhole_base.model = Calibration::Model::Pinhole;
    pinhole_base.width = 3840;
    pinhole_base.height = 2160;
    pinhole_base.fx = 1400.0;
    pinhole_base.fy = 1400.0;
    pinhole_base.cx = 1920.0;
    pinhole_base.cy = 1080.0;

    // 2a. True window_crop fisheye (with realistic pixel noise) -> MUST select index 0 cleanly.
    const auto win_pairs = make_pairs(cands[0].calibration, /*noise_sigma_px=*/0.25);
    const auto win_dec = selectBestCandidateByEpipolarGeometry(
        cands_probe, pinhole_base.scaled(kPW, kPH), win_pairs);
    EXPECT_EQ(win_dec.best_index, 0);
    EXPECT_LT(win_dec.best_score.mean_msac_px, 0.75);
    EXPECT_GT(win_dec.pinhole_score.peripheral_msac_px, 1.5);
    EXPECT_GT(win_dec.best_score.inliers_2px, win_dec.pinhole_score.inliers_2px);

    // 2b. True native_crop fisheye -> MUST select index 2 (native_crop).
    const auto nat_pairs = make_pairs(cands[2].calibration, /*noise_sigma_px=*/0.25);
    const auto nat_dec = selectBestCandidateByEpipolarGeometry(
        cands_probe, pinhole_base.scaled(kPW, kPH), nat_pairs);
    EXPECT_EQ(nat_dec.best_index, 2);
    EXPECT_LT(nat_dec.best_score.mean_msac_px, 0.75);

    // 2c. True rectilinear / Dewarp-ON pinhole video (fx=1850) evaluated against an INACCURATE
    // automatic pinhole focal guess (0.60 * diag = 2643.5 px) + pixel noise -> MUST still
    // reject ALL fisheye candidates (-1)!
    Calibration linear_true;
    linear_true.model = Calibration::Model::Pinhole;
    linear_true.width = 3840;
    linear_true.height = 2160;
    linear_true.fx = 1850.0;
    linear_true.fy = 1850.0;
    linear_true.cx = 1920.0;
    linear_true.cy = 1080.0;
    Calibration inaccurate_auto_pinhole = linear_true;
    const double default_auto_f = 0.60 * std::hypot(3840.0, 2160.0);
    inaccurate_auto_pinhole.fx = default_auto_f;
    inaccurate_auto_pinhole.fy = default_auto_f;
    const auto lin_pairs = make_pairs(linear_true, /*noise_sigma_px=*/0.35);
    const auto lin_dec = selectBestCandidateByEpipolarGeometry(
        cands_probe, inaccurate_auto_pinhole.scaled(kPW, kPH), lin_pairs);
    EXPECT_EQ(lin_dec.best_index, -1);

    // 2d. Insufficient peripheral coverage (center-only matches) -> MUST refuse to force fisheye!
    const auto center_pairs = make_pairs(cands[0].calibration, /*noise_sigma_px=*/0.15, /*center_only=*/true);
    const auto center_dec = selectBestCandidateByEpipolarGeometry(
        cands_probe, pinhole_base.scaled(kPW, kPH), center_pairs);
    EXPECT_EQ(center_dec.best_index, -1);
}

TEST(MultiBodyDualFisheye, InsvBodyFingerprintSeparatesBodiesAndHidesSerial) {
    const auto tmp_dir =
        lfs::core::native_fs::temp_directory_path() / ("lfs_insv_fp_test_" + lfs::core::generate_uuid_v4().to_string());
    lfs::core::native_fs::create_directories(tmp_dir);
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code ec;
            lfs::core::native_fs::remove_all(dir, ec);
        }
    } cleanup{tmp_dir};

    auto build_maker = [](std::string_view serial, std::string_view profile, uint64_t created, uint64_t fsize) {
        std::vector<uint8_t> pb;
        appendProtoString(pb, 1, serial);
        appendProtoString(pb, 2, "SyntheticDualFisheye");
        appendProtoInt(pb, 7, created);
        appendProtoInt(pb, 9, fsize);
        appendProtoString(pb, 53, profile);
        return pb;
    };

    const auto p_a1 = tmp_dir / "a1.insv";
    const auto p_a2 = tmp_dir / "a2.insv";
    const auto p_b1 = tmp_dir / "b1.insv";
    const auto p_c1 = tmp_dir / "c1.insv";
    writeMinimalInsvTrailer(p_a1, build_maker("SYN-BODY-A-0001", "2_0_500_500_profile_a", 1700000001, 100000));
    writeMinimalInsvTrailer(p_a2, build_maker("SYN-BODY-A-0001", "2_0_500_500_profile_a", 1700000999, 250000));
    writeMinimalInsvTrailer(p_b1, build_maker("SYN-BODY-B-0002", "2_0_500_500_profile_a", 1700000001, 100000));
    writeMinimalInsvTrailer(p_c1, build_maker("SYN-BODY-A-0001", "2_0_500_500_profile_c", 1700000001, 100000));

    const auto m_a1 = readInsvMetadata(p_a1);
    const auto m_a2 = readInsvMetadata(p_a2);
    const auto m_b1 = readInsvMetadata(p_b1);
    const auto m_c1 = readInsvMetadata(p_c1);

    ASSERT_TRUE(m_a1.maker.has_value());
    ASSERT_TRUE(m_a2.maker.has_value());
    ASSERT_TRUE(m_b1.maker.has_value());
    ASSERT_TRUE(m_c1.maker.has_value());
    EXPECT_TRUE(m_a1.maker->serial_number_present);
    ASSERT_TRUE(m_a1.maker->body_fingerprint.has_value());
    ASSERT_TRUE(m_a2.maker->body_fingerprint.has_value());
    ASSERT_TRUE(m_b1.maker->body_fingerprint.has_value());
    ASSERT_TRUE(m_c1.maker->body_fingerprint.has_value());

    // Same physical body across different recordings produces identical fingerprint.
    EXPECT_EQ(*m_a1.maker->body_fingerprint, *m_a2.maker->body_fingerprint);
    // Different serial or different embedded calibration profile separates bodies.
    EXPECT_NE(*m_a1.maker->body_fingerprint, *m_b1.maker->body_fingerprint);
    EXPECT_NE(*m_a1.maker->body_fingerprint, *m_c1.maker->body_fingerprint);

    // Privacy check: raw serial bytes are never retained or emitted to diagnostic JSON.
    EXPECT_EQ(m_a1.maker->raw_fields.count(1), 0u);
    const std::string dumped = insvMetadataToJson(m_a1).dump();
    EXPECT_EQ(dumped.find("SYN-BODY-A-0001"), std::string::npos);
    EXPECT_EQ(dumped.find("body_fingerprint"), std::string::npos);
}

TEST(MultiBodyDualFisheye, CameraModelFromRigBodiesGeometryAndGuards) {
    const Eigen::Matrix3d R_flip_y = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
    const Eigen::Matrix3d R_tilt = expSO3(Eigen::Vector3d(0.007, -0.005, 0.009)) * R_flip_y;

    const auto body0 = makeSyntheticDualFisheyeBody(
        1920, 520.0, 520.0, 960.0, 960.0, 520.0, 520.0, 960.0, 960.0, R_flip_y);
    const auto body1 = makeSyntheticDualFisheyeBody(
        1920, 525.0, 525.0, 968.0, 952.0, 524.0, 524.0, 954.0, 966.0, R_tilt);

    const CameraModel cam = CameraModel::fromRigBodies({body0, body1});
    EXPECT_TRUE(cam.isRig());
    EXPECT_FALSE(cam.isMultiCameraRig());
    EXPECT_EQ(cam.sensorCount(), 4u);
    EXPECT_EQ(cam.rigBodyCount(), 2u);
    // Sensors 0 and 2 both face +Z on distinct bodies, so same-body overlap must stay false.
    EXPECT_FALSE(cam.hasOverlappingRigSensors());
    EXPECT_DOUBLE_EQ(cam.maxPairwiseBaseline(), 0.0);
    EXPECT_TRUE(cam.sameRigidBody(0, 1));
    EXPECT_TRUE(cam.sameRigidBody(2, 3));
    EXPECT_FALSE(cam.sameRigidBody(0, 2));
    EXPECT_FALSE(cam.sameRigidBody(1, 3));
    EXPECT_EQ(cam.activeSensorRange(0), (std::pair<unsigned, unsigned>{0u, 2u}));
    EXPECT_EQ(cam.activeSensorRange(1), (std::pair<unsigned, unsigned>{2u, 4u}));
    EXPECT_EQ(cam.primarySensor(0), 0u);
    EXPECT_EQ(cam.primarySensor(1), 2u);

    // Distinct principal points project the same forward point to distinct pixels.
    Eigen::Vector2d uv0, uv2;
    ASSERT_TRUE(cam.projectRig(0, Eigen::Vector3d(0.0, 0.0, 5.0), uv0, true));
    ASSERT_TRUE(cam.projectRig(2, Eigen::Vector3d(0.0, 0.0, 5.0), uv2, true));
    EXPECT_NEAR(uv2.x() - uv0.x(), 8.0, 1e-6);
    EXPECT_NEAR(uv2.y() - uv0.y(), -8.0, 1e-6);

    // Analytic Jacobians match central finite differences across all 4 sensors.
    const std::array<Eigen::Vector3d, 4> test_pts = {
        Eigen::Vector3d(1.2, -0.8, 3.5),
        Eigen::Vector3d(-1.1, 0.7, -3.4),
        Eigen::Vector3d(0.9, 1.1, 3.8),
        Eigen::Vector3d(0.8, -1.0, -3.6),
    };
    for (unsigned s = 0; s < 4; ++s) {
        Eigen::Vector2d uv_a;
        Eigen::Matrix<double, 2, 3> J_a;
        ASSERT_TRUE(cam.projectRigWithJacobian(s, test_pts[s], uv_a, J_a, true));
        constexpr double eps = 1e-6;
        for (int axis = 0; axis < 3; ++axis) {
            Eigen::Vector3d pp = test_pts[s], pm = test_pts[s];
            pp[axis] += eps;
            pm[axis] -= eps;
            Eigen::Vector2d uvp, uvm;
            ASSERT_TRUE(cam.projectRig(s, pp, uvp, false));
            ASSERT_TRUE(cam.projectRig(s, pm, uvm, false));
            const Eigen::Vector2d fd = (uvp - uvm) / (2.0 * eps);
            EXPECT_NEAR(J_a(0, axis), fd.x(), 1e-4) << "sensor=" << s << " axis=" << axis;
            EXPECT_NEAR(J_a(1, axis), fd.y(), 1e-4) << "sensor=" << s << " axis=" << axis;
        }
    }

    // Cross-body baseline must always report 0.0 even when bodies have non-zero intra-body baselines.
    auto b0_base = body0;
    auto b1_base = body1;
    b0_base.cameras[1].t_sr = Eigen::Vector3d(0.20, 0.0, 0.0);
    b1_base.cameras[1].t_sr = Eigen::Vector3d(0.35, 0.0, 0.0);
    const CameraModel cam_base = CameraModel::fromRigBodies({b0_base, b1_base});
    EXPECT_NEAR(cam_base.baseline(0, 1), 0.20, 1e-9);
    EXPECT_NEAR(cam_base.baseline(2, 3), 0.35, 1e-9);
    EXPECT_DOUBLE_EQ(cam_base.baseline(0, 2), 0.0);
    EXPECT_DOUBLE_EQ(cam_base.baseline(1, 3), 0.0);
    EXPECT_NEAR(cam_base.maxPairwiseBaseline(), 0.35, 1e-9);
}

TEST(MultiBodyDualFisheye, RefineRigCalibrationRecoversDistinctPerBodyIntrinsicsAndExtrinsics) {
    const Eigen::Matrix3d R_flip_y = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
    const Eigen::Matrix3d R_body1_gt = expSO3(Eigen::Vector3d(0.0025, -0.0020, 0.0030)) * R_flip_y;

    const auto body0_gt = makeSyntheticDualFisheyeBody(
        1920, 520.0, 520.0, 960.0, 960.0, 520.0, 520.0, 960.0, 960.0, R_flip_y);
    const auto body1_gt = makeSyntheticDualFisheyeBody(
        1920, 522.0, 522.0, 962.2, 957.8, 521.8, 521.8, 958.0, 962.0, R_body1_gt);
    const CameraModel gt_cam = CameraModel::fromRigBodies({body0_gt, body1_gt});

    // Generate a 3D spherical landmark cloud around an oval walk observed by both bodies.
    std::mt19937 rng(20261215);
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> u_z(-3.5, 4.0);
    std::uniform_real_distribution<double> u_r(5.5, 13.0);
    std::vector<Eigen::Vector3d> pts;
    pts.reserve(520);
    for (int i = 0; i < 520; ++i) {
        const double a = u_ang(rng);
        const double r = u_r(rng);
        pts.emplace_back(r * std::cos(a), u_z(rng), r * std::sin(a));
    }

    SlamMap map;
    std::vector<std::shared_ptr<Keyframe>> kfs;
    // 14 keyframes from Body 0 + 14 keyframes from Body 1 sharing the same map.
    for (int b = 0; b < 2; ++b) {
        for (int k = 0; k < 14; ++k) {
            const double th = (2.0 * std::numbers::pi * double(k) / 14.0) + double(b) * 0.17;
            const Eigen::Vector3d center(2.8 * std::cos(th), 0.35 * std::sin(2.0 * th) + 0.4 * double(b),
                                         2.8 * std::sin(th));
            const Eigen::Matrix3d R_cw =
                expSO3(Eigen::Vector3d(0.08 * std::sin(th), th + 0.25 * double(k), 0.06 * std::cos(th)));
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = uint64_t(b * 100 + k + 1);
            kf->clip_id = uint32_t(b);
            kf->mono_camera_index = static_cast<uint8_t>(b);
            kf->timestamp = double(b * 20 + k);
            kf->pose_cw = SE3(R_cw, -(R_cw * center));
            kf->ensureGridCount(4);
            map.addKeyframe(kf);
            kfs.push_back(kf);
        }
    }

    std::vector<uint32_t> lm_ids(pts.size(), 0);
    for (size_t i = 0; i < pts.size(); ++i)
        lm_ids[i] = map.createLandmark(pts[i], kfs[0]->id, {0.5f, 0.5f, 0.5f})->id;

    for (const auto& kf : kfs) {
        const unsigned s_base = unsigned(kf->mono_camera_index) * 2u;
        for (size_t i = 0; i < pts.size(); ++i) {
            for (unsigned l = 0; l < 2; ++l) {
                const unsigned s = s_base + l;
                Eigen::Vector2d uv;
                if (!gt_cam.projectRig(s, kf->pose_cw * pts[i], uv, true, 40.0))
                    continue;
                const auto b = gt_cam.unprojectSensor(s, uv);
                if (!b)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b;
                obs.rig_dir = (gt_cam.R_sr(s).transpose() * (*b)).normalized();
                obs.sigma_px = 1.0f;
                obs.sensor = static_cast<uint8_t>(s);
                const uint32_t oi = uint32_t(kf->observations.size());
                kf->observations.push_back(obs);
                kf->landmark_ids.push_back(0);
                map.addObservation(kf->id, oi, lm_ids[i]);
            }
        }
    }

    // Start both bodies from the exact same nominal calibration so recovery proves per-body isolation.
    const auto nominal = makeSyntheticDualFisheyeBody(
        1920, 519.0, 519.0, 960.0, 960.0, 519.0, 519.0, 960.0, 960.0, R_flip_y);
    auto est_body0 = nominal;
    auto est_body1 = nominal;

    RigSelfCalibrationReport rep0, rep1;
    ASSERT_TRUE(refineRigCalibrationFromSlamMap(map, est_body0, true, &rep0, {}, false, 0));
    ASSERT_TRUE(refineRigCalibrationFromSlamMap(map, est_body1, true, &rep1, {}, false, 1));

    // Body 0 remains centered and aligned to R_flip_y.
    EXPECT_NEAR(est_body0.cameras[0].calibration.camera_matrix(0, 2), 960.0, 0.5);
    EXPECT_NEAR(est_body0.cameras[0].calibration.camera_matrix(1, 2), 960.0, 0.5);
    EXPECT_LT(logSO3(est_body0.cameras[1].R_sr * R_flip_y.transpose()).norm() * 180.0 / std::numbers::pi, 0.08);

    // Body 1 independently recovers its shifted principal points and tilted inter-lens R_10.
    EXPECT_NEAR(est_body1.cameras[0].calibration.camera_matrix(0, 2), 962.2, 0.6);
    EXPECT_NEAR(est_body1.cameras[0].calibration.camera_matrix(1, 2), 957.8, 0.6);
    EXPECT_NEAR(est_body1.cameras[1].calibration.camera_matrix(0, 2), 958.0, 0.6);
    EXPECT_NEAR(est_body1.cameras[1].calibration.camera_matrix(1, 2), 962.0, 0.9);
    const double initial_rot_err_deg =
        logSO3(R_flip_y * R_body1_gt.transpose()).norm() * 180.0 / std::numbers::pi;
    const double final_rot_err_deg =
        logSO3(est_body1.cameras[1].R_sr * R_body1_gt.transpose()).norm() * 180.0 / std::numbers::pi;
    EXPECT_LT(final_rot_err_deg, 0.15);
    EXPECT_LT(final_rot_err_deg, initial_rot_err_deg * 0.65);
    EXPECT_LT(rep0.median_reproj_px[0], 0.15);
    EXPECT_LT(rep0.median_reproj_px[1], 0.15);
    EXPECT_LT(rep1.median_reproj_px[0], 0.15);
    EXPECT_LT(rep1.median_reproj_px[1], 0.15);

    // Verify clear per-body separation was preserved (not averaged together).
    EXPECT_GT(est_body1.cameras[0].calibration.camera_matrix(0, 2) -
                  est_body0.cameras[0].calibration.camera_matrix(0, 2),
              1.5);
    EXPECT_LT(est_body1.cameras[0].calibration.camera_matrix(1, 2) -
                  est_body0.cameras[0].calibration.camera_matrix(1, 2),
              -1.5);
}

TEST(MultiBodyDualFisheye, JointGlobalBaOptimizesCrossBodySharedLandmarks) {
    const Eigen::Matrix3d R_flip_y = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
    const Eigen::Matrix3d R_body1_gt = expSO3(Eigen::Vector3d(0.008, -0.006, 0.009)) * R_flip_y;

    const auto body0 = makeSyntheticDualFisheyeBody(
        1920, 520.0, 520.0, 960.0, 960.0, 520.0, 520.0, 960.0, 960.0, R_flip_y);
    const auto body1 = makeSyntheticDualFisheyeBody(
        1920, 528.0, 528.0, 967.0, 953.0, 527.0, 527.0, 954.0, 966.0, R_body1_gt);
    const CameraModel cam = CameraModel::fromRigBodies({body0, body1});

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 10.0;
    SlamEngine eng(cam, cfg, {});

    std::mt19937 rng(771234);
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> u_z(-3.0, 3.5);
    std::uniform_real_distribution<double> u_r(5.0, 11.5);
    std::normal_distribution<double> rot_noise(0.0, 0.025);
    std::normal_distribution<double> pos_noise(0.0, 0.08);

    std::vector<Eigen::Vector3d> pts_gt;
    pts_gt.reserve(320);
    for (int i = 0; i < 320; ++i) {
        const double a = u_ang(rng);
        const double r = u_r(rng);
        pts_gt.emplace_back(r * std::cos(a), u_z(rng), r * std::sin(a));
    }
    const auto descs = makeDistinctDescriptors(pts_gt.size(), 91827);

    auto& map = eng.map();
    std::vector<std::shared_ptr<Keyframe>> kfs;
    std::vector<SE3> gt_poses;
    for (int b = 0; b < 2; ++b) {
        for (int k = 0; k < 10; ++k) {
            const double th = (2.0 * std::numbers::pi * double(k) / 10.0) + double(b) * 0.21;
            const Eigen::Vector3d c_gt(2.4 * std::cos(th), 0.3 * double(b), 2.4 * std::sin(th));
            const Eigen::Matrix3d R_gt = expSO3(Eigen::Vector3d(0.05 * std::sin(th), th, 0.04 * std::cos(th)));
            const SE3 T_gt(R_gt, -(R_gt * c_gt));
            gt_poses.push_back(T_gt);

            SE3 T_init = T_gt;
            if (!(b == 0 && k == 0)) {
                const Eigen::Matrix3d R_pert = expSO3(Eigen::Vector3d(rot_noise(rng), rot_noise(rng), rot_noise(rng))) * R_gt;
                const Eigen::Vector3d c_pert = c_gt + Eigen::Vector3d(pos_noise(rng), pos_noise(rng), pos_noise(rng));
                T_init = SE3(R_pert, -(R_pert * c_pert));
            }
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = uint64_t(b * 100 + k + 1);
            kf->clip_id = uint32_t(b);
            kf->mono_camera_index = static_cast<uint8_t>(b);
            kf->timestamp = double(b * 15 + k);
            kf->pose_cw = T_init;
            kf->ensureGridCount(4);
            map.addKeyframe(kf);
            kfs.push_back(kf);
        }
    }

    std::vector<uint32_t> lm_ids(pts_gt.size(), 0);
    for (size_t i = 0; i < pts_gt.size(); ++i) {
        const Eigen::Vector3d p_pert = pts_gt[i] + Eigen::Vector3d(pos_noise(rng), pos_noise(rng), pos_noise(rng));
        lm_ids[i] = map.createLandmark(p_pert, kfs[0]->id, {0.5f, 0.5f, 0.5f})->id;
    }

    for (size_t ki = 0; ki < kfs.size(); ++ki) {
        const auto& kf = kfs[ki];
        const unsigned s_base = unsigned(kf->mono_camera_index) * 2u;
        for (size_t i = 0; i < pts_gt.size(); ++i) {
            for (unsigned l = 0; l < 2; ++l) {
                const unsigned s = s_base + l;
                Eigen::Vector2d uv;
                if (!cam.projectRig(s, gt_poses[ki] * pts_gt[i], uv, true, 40.0))
                    continue;
                const auto b = cam.unprojectSensor(s, uv);
                if (!b)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b;
                obs.rig_dir = (cam.R_sr(s).transpose() * (*b)).normalized();
                obs.sigma_px = 1.0f;
                obs.sensor = static_cast<uint8_t>(s);
                const uint32_t oi = uint32_t(kf->observations.size());
                kf->observations.push_back(obs);
                kf->descriptors.insert(kf->descriptors.end(), descs[i].begin(), descs[i].end());
                kf->landmark_ids.push_back(0);
                map.addObservation(kf->id, oi, lm_ids[i]);
            }
        }
        for (unsigned l = 0; l < 2; ++l)
            kf->grids[s_base + l].build(kf->observations, s_base + l, 1920, 1920);
    }
    for (uint32_t lid : lm_ids) {
        if (auto lm = map.getLandmark(lid)) {
            if (lm->observations.size() < 2)
                map.eraseLandmark(lid, 2);
            else
                map.updateLandmarkGeometry(*lm);
        }
    }
    for (const auto& kf : kfs)
        map.updateCovisibility(kf->id);

    const auto stats = eng.finish();
    ASSERT_TRUE(stats.applied);

    // Every sensor across both bodies must achieve sub-pixel reprojection after joint Global BA.
    std::array<std::vector<double>, 4> errs;
    std::array<size_t, 2> active_keyframes{};
    {
        std::lock_guard lock(map.mutex);
        for (const auto& kf : kfs) {
            if (kf->erased)
                continue;
            ++active_keyframes[kf->mono_camera_index];
            for (size_t oi = 0; oi < kf->observations.size(); ++oi) {
                const uint32_t lid = kf->landmark_ids[oi];
                if (lid == 0)
                    continue;
                const auto lm = map.getLandmark(lid);
                if (!lm || lm->erased)
                    continue;
                const auto& obs = kf->observations[oi];
                Eigen::Vector2d uv;
                if (cam.projectRig(obs.sensor, kf->pose_cw * lm->position, uv, false))
                    errs[obs.sensor].push_back((uv - obs.pixel).norm());
            }
        }
    }
    ASSERT_GE(active_keyframes[0], 2u);
    ASSERT_GE(active_keyframes[1], 2u);
    for (unsigned s = 0; s < 4; ++s) {
        ASSERT_GT(errs[s].size(), 100u) << "sensor=" << s;
        std::nth_element(errs[s].begin(), errs[s].begin() + errs[s].size() / 2, errs[s].end());
        EXPECT_LT(errs[s][errs[s].size() / 2], 0.35) << "sensor=" << s;
    }

    // Global BA may cull a keyframe while this fixture still owns its shared_ptr.
    // Check cross-body relative orientation only for poses retained in the map.
    ASSERT_FALSE(kfs[0]->erased);
    double max_rot_err_deg = 0.0;
    const Eigen::Matrix3d R_align = kfs[0]->pose_cw.R.transpose() * gt_poses[0].R;
    for (size_t ki = 10; ki < kfs.size(); ++ki) {
        if (kfs[ki]->erased)
            continue;
        const Eigen::Matrix3d R_est_aligned = kfs[ki]->pose_cw.R * R_align;
        const double err_deg =
            logSO3(R_est_aligned * gt_poses[ki].R.transpose()).norm() * 180.0 / std::numbers::pi;
        max_rot_err_deg = std::max(max_rot_err_deg, err_deg);
    }
    EXPECT_LT(max_rot_err_deg, 0.25);
    eng.stopWorkers();
}

TEST(NativeSlamOptimizer, DenseBlockedCholeskyJointIntrinsicsConverges) {
    Calibration true_c0;
    true_c0.model = Calibration::Model::RadialTangential;
    true_c0.width = 1280;
    true_c0.height = 960;
    true_c0.fx = 740.0;
    true_c0.fy = 740.0;
    true_c0.cx = 648.0;
    true_c0.cy = 472.0;
    true_c0.k = {-0.085, 0.028, 0.0, 0.0};
    true_c0.device_serial = "cam-a";

    Calibration true_c1 = true_c0;
    true_c1.fx = 815.0;
    true_c1.fy = 815.0;
    true_c1.cx = 631.0;
    true_c1.cy = 489.0;
    true_c1.k = {-0.042, 0.015, 0.0, 0.0};
    true_c1.device_serial = "cam-b";

    CameraModel true_cam = CameraModel::fromMono(true_c0);
    ASSERT_EQ(true_cam.addMonoCalibration(true_c1), 1u);

    // 64 poses orbiting a shared landmark volume -> n_var = 63 (> 40), dense covisibility -> blocked Cholesky.
    constexpr int kPoses = 64;
    std::vector<BaPose> true_poses;
    true_poses.reserve(kPoses);
    for (int i = 0; i < kPoses; ++i) {
        const double ang = 2.0 * std::numbers::pi * double(i) / double(kPoses);
        const double radius = 5.2 + 0.45 * std::sin(3.0 * ang);
        const Eigen::Vector3d C(radius * std::cos(ang), 0.7 * std::sin(2.0 * ang), radius * std::sin(ang));
        const Eigen::Vector3d target(0.3 * std::cos(2.0 * ang), 0.15 * std::sin(ang), 0.25 * std::sin(2.0 * ang));
        const Eigen::Vector3d z_axis = (target - C).normalized();
        const Eigen::Vector3d up(0.08 * std::sin(ang), 1.0, 0.0);
        const Eigen::Vector3d x_axis = up.cross(z_axis).normalized();
        const Eigen::Vector3d y_axis = z_axis.cross(x_axis).normalized();
        Eigen::Matrix3d R_cw;
        R_cw.row(0) = x_axis.transpose();
        R_cw.row(1) = y_axis.transpose();
        R_cw.row(2) = z_axis.transpose();
        true_poses.push_back({uint32_t(i + 1), SE3{R_cw, -(R_cw * C)}, i == 0});
    }

    std::vector<BaPoint> true_points;
    true_points.reserve(560);
    for (int i = 0; i < 560; ++i) {
        const double u = double(i + 1);
        const double x = -2.0 + 4.0 * std::fmod(u * 0.61803398875, 1.0);
        const double y = -1.6 + 3.2 * std::fmod(u * 0.38196601125 + 0.13, 1.0);
        const double z = -2.0 + 4.0 * std::fmod(u * 0.75487766625 + 0.27, 1.0);
        true_points.push_back({uint32_t(i + 1), Eigen::Vector3d(x, y, z), false});
    }

    std::vector<BaEdge> edges;
    for (int pi = 0; pi < int(true_points.size()); ++pi) {
        for (int ki = 0; ki < kPoses; ++ki) {
            const unsigned sensor = static_cast<unsigned>(ki % 2);
            Eigen::Vector2d uv;
            if (!true_cam.projectRig(sensor, true_poses[ki].pose_cw * true_points[pi].pos, uv, true))
                continue;
            edges.push_back({ki, pi, uint32_t(edges.size()), sensor, uv, 1.0, false});
        }
    }
    ASSERT_GT(edges.size(), 4000u);

    Calibration init_c0 = true_c0;
    init_c0.fx = 810.0;
    init_c0.fy = 810.0;
    init_c0.cx = 640.0;
    init_c0.cy = 480.0;
    init_c0.k = {0.0, 0.0, 0.0, 0.0};

    Calibration init_c1 = true_c1;
    init_c1.fx = 760.0;
    init_c1.fy = 760.0;
    init_c1.cx = 640.0;
    init_c1.cy = 480.0;
    init_c1.k = {0.0, 0.0, 0.0, 0.0};

    CameraModel init_cam = CameraModel::fromMono(init_c0);
    ASSERT_EQ(init_cam.addMonoCalibration(init_c1), 1u);

    auto ba_poses = true_poses;
    for (int ki = 1; ki < kPoses; ++ki) {
        const double a = 0.012 * std::sin(double(ki) * 1.3);
        ba_poses[ki].pose_cw.R = expSO3(Eigen::Vector3d(a, -a, 0.5 * a)) * ba_poses[ki].pose_cw.R;
        ba_poses[ki].pose_cw.t += Eigen::Vector3d(0.03 * std::cos(double(ki)), -0.02 * std::sin(double(ki)), 0.025);
    }
    auto ba_points = true_points;
    for (size_t pi = 0; pi < ba_points.size(); ++pi) {
        ba_points[pi].pos += Eigen::Vector3d(0.04 * std::sin(double(pi)), 0.03 * std::cos(double(pi)), 0.02);
    }

    const double d01 = (true_poses[1].pose_cw.center() - true_poses[0].pose_cw.center()).norm();
    const std::vector<BaDistPrior> dist_priors = {{0, 1, d01, 1.0 / ((0.005 * d01) * (0.005 * d01))}};

    CameraModel refined = init_cam;
    BaOptions opts;
    opts.max_iterations = 30;
    opts.second_pass_iterations = 8;
    opts.reject_outliers = false;
    opts.optimize_mono_intrinsics = true;
    opts.optimize_mono_camera_indices = {0u, 1u};
    opts.optimize_principal_point = true;
    opts.optimize_distortion = true;
    opts.budget_seconds = 10.0;

    const BaStats stats = optimizeBundleAdjustment(
        init_cam, ba_poses, ba_points, edges, {}, opts, {}, &refined, {}, {}, dist_priors);
    ASSERT_TRUE(stats.applied);
    EXPECT_TRUE(stats.used_blocked_dense_llt);
    EXPECT_EQ(stats.pcg_solves, 0);
    EXPECT_GT(stats.ldlt_solves, 0);
    EXPECT_LT(stats.final_cost, 1e-2 * stats.initial_cost);

    const Calibration& out0 = refined.monoCalibration(0);
    const Calibration& out1 = refined.monoCalibration(1);
    EXPECT_NEAR(out0.fx, true_c0.fx, 1.5);
    EXPECT_NEAR(out0.cx, true_c0.cx, 1.5);
    EXPECT_NEAR(out0.cy, true_c0.cy, 1.5);
    EXPECT_NEAR(out0.k[0], true_c0.k[0], 0.008);
    EXPECT_NEAR(out0.k[1], true_c0.k[1], 0.008);

    EXPECT_NEAR(out1.fx, true_c1.fx, 1.5);
    EXPECT_NEAR(out1.cx, true_c1.cx, 1.5);
    EXPECT_NEAR(out1.cy, true_c1.cy, 1.5);
    EXPECT_NEAR(out1.k[0], true_c1.k[0], 0.008);
    EXPECT_NEAR(out1.k[1], true_c1.k[1], 0.008);
}

TEST(NativeSlamOptimizer, LargeSparseJointIntrinsicsPcgConverges) {
    Calibration true_c0;
    true_c0.model = Calibration::Model::RadialTangential;
    true_c0.width = 1280;
    true_c0.height = 960;
    true_c0.fx = 755.0;
    true_c0.fy = 755.0;
    true_c0.cx = 647.0;
    true_c0.cy = 474.0;
    true_c0.k = {-0.075, 0.022, 0.0, 0.0};
    true_c0.device_serial = "sparse-a";

    Calibration true_c1 = true_c0;
    true_c1.fx = 825.0;
    true_c1.fy = 825.0;
    true_c1.cx = 632.0;
    true_c1.cy = 487.0;
    true_c1.k = {-0.035, 0.012, 0.0, 0.0};
    true_c1.device_serial = "sparse-b";

    CameraModel true_cam = CameraModel::fromMono(true_c0);
    ASSERT_EQ(true_cam.addMonoCalibration(true_c1), 1u);

    // 144 poses on a wide circular corridor loop with local visibility windows -> n_var = 143 (> 120),
    // sparse covisibility (density ~0.04 < 0.08) -> triggers coupled pose + intrinsics Block-Jacobi PCG.
    constexpr int kPoses = 144;
    constexpr double kRingR = 30.0;
    std::vector<BaPose> true_poses;
    true_poses.reserve(kPoses);
    for (int i = 0; i < kPoses; ++i) {
        const double ang = 2.0 * std::numbers::pi * double(i) / double(kPoses);
        const Eigen::Vector3d C(kRingR * std::cos(ang), 0.25 * std::sin(4.0 * ang), kRingR * std::sin(ang));
        const Eigen::Vector3d radial_out(std::cos(ang), 0.0, std::sin(ang));
        const Eigen::Vector3d tangent(-std::sin(ang), 0.0, std::cos(ang));
        const Eigen::Vector3d z_axis = (0.75 * radial_out + 0.65 * tangent).normalized();
        const Eigen::Vector3d up(0.0, 1.0, 0.0);
        const Eigen::Vector3d x_axis = up.cross(z_axis).normalized();
        const Eigen::Vector3d y_axis = z_axis.cross(x_axis).normalized();
        Eigen::Matrix3d R_cw;
        R_cw.row(0) = x_axis.transpose();
        R_cw.row(1) = y_axis.transpose();
        R_cw.row(2) = z_axis.transpose();
        true_poses.push_back({uint32_t(i + 1), SE3{R_cw, -(R_cw * C)}, i == 0});
    }

    std::vector<BaPoint> true_points;
    std::vector<int> point_anchor_pose;
    true_points.reserve(kPoses * 10);
    point_anchor_pose.reserve(kPoses * 10);
    for (int i = 0; i < kPoses; ++i) {
        const double base_ang = 2.0 * std::numbers::pi * double(i) / double(kPoses);
        for (int j = 0; j < 10; ++j) {
            const double u = double(i * 10 + j + 1);
            const double d_ang = 0.015 * (std::fmod(u * 0.61803398875, 1.0) - 0.5);
            const double r = kRingR + 4.0 + 3.5 * std::fmod(u * 0.38196601125 + 0.11, 1.0);
            const double y = -2.4 + 4.8 * std::fmod(u * 0.75487766625 + 0.23, 1.0);
            const double a = base_ang + d_ang;
            true_points.push_back({uint32_t(true_points.size() + 1),
                                   Eigen::Vector3d(r * std::cos(a), y, r * std::sin(a)),
                                   false});
            point_anchor_pose.push_back(i);
        }
    }

    // Restrict each landmark to a +/- 2 pose neighborhood around its anchor (loop-wrapped) so block density is ~0.04.
    std::vector<BaEdge> edges;
    for (int pi = 0; pi < int(true_points.size()); ++pi) {
        const int anchor = point_anchor_pose[pi];
        int obs_count = 0;
        for (int dk = -2; dk <= 2; ++dk) {
            const int ki = (anchor + dk + kPoses) % kPoses;
            const unsigned sensor = static_cast<unsigned>(ki % 2);
            Eigen::Vector2d uv;
            if (!true_cam.projectRig(sensor, true_poses[ki].pose_cw * true_points[pi].pos, uv, true))
                continue;
            edges.push_back({ki, pi, uint32_t(edges.size()), sensor, uv, 1.0, false});
            ++obs_count;
        }
        if (obs_count < 2)
            true_points[pi].outlier = true;
    }
    ASSERT_GT(edges.size(), 3000u);

    Calibration init_c0 = true_c0;
    init_c0.fx = 815.0;
    init_c0.fy = 815.0;
    init_c0.cx = 640.0;
    init_c0.cy = 480.0;
    init_c0.k = {0.0, 0.0, 0.0, 0.0};

    Calibration init_c1 = true_c1;
    init_c1.fx = 770.0;
    init_c1.fy = 770.0;
    init_c1.cx = 640.0;
    init_c1.cy = 480.0;
    init_c1.k = {0.0, 0.0, 0.0, 0.0};

    CameraModel init_cam = CameraModel::fromMono(init_c0);
    ASSERT_EQ(init_cam.addMonoCalibration(init_c1), 1u);

    auto ba_poses = true_poses;
    for (int ki = 1; ki < kPoses; ++ki) {
        const double a = 0.008 * std::sin(double(ki) * 0.9);
        ba_poses[ki].pose_cw.R = expSO3(Eigen::Vector3d(a, -a, 0.5 * a)) * ba_poses[ki].pose_cw.R;
        ba_poses[ki].pose_cw.t += Eigen::Vector3d(0.025 * std::cos(double(ki)), -0.02 * std::sin(double(ki)), 0.02);
    }
    auto ba_points = true_points;
    for (size_t pi = 0; pi < ba_points.size(); ++pi) {
        ba_points[pi].pos += Eigen::Vector3d(0.03 * std::sin(double(pi)), 0.025 * std::cos(double(pi)), 0.02);
    }

    const double d01 = (true_poses[1].pose_cw.center() - true_poses[0].pose_cw.center()).norm();
    const std::vector<BaDistPrior> dist_priors = {{0, 1, d01, 1.0 / ((0.005 * d01) * (0.005 * d01))}};

    CameraModel refined = init_cam;
    BaOptions opts;
    opts.max_iterations = 35;
    opts.second_pass_iterations = 8;
    opts.reject_outliers = false;
    opts.optimize_mono_intrinsics = true;
    opts.optimize_mono_camera_indices = {0u, 1u};
    opts.optimize_principal_point = true;
    opts.optimize_distortion = true;
    opts.budget_seconds = 15.0;

    const BaStats stats = optimizeBundleAdjustment(
        init_cam, ba_poses, ba_points, edges, {}, opts, {}, &refined, {}, {}, dist_priors);
    ASSERT_TRUE(stats.applied);
    EXPECT_FALSE(stats.used_blocked_dense_llt);
    EXPECT_GT(stats.pcg_solves, 0);
    EXPECT_GT(stats.ldlt_solves, 0);
    EXPECT_LT(stats.final_cost, 1e-2 * stats.initial_cost);

    const Calibration& out0 = refined.monoCalibration(0);
    const Calibration& out1 = refined.monoCalibration(1);
    EXPECT_NEAR(out0.fx, true_c0.fx, 2.0);
    EXPECT_NEAR(out0.cx, true_c0.cx, 2.0);
    EXPECT_NEAR(out0.cy, true_c0.cy, 2.0);
    EXPECT_NEAR(out0.k[0], true_c0.k[0], 0.01);
    EXPECT_NEAR(out0.k[1], true_c0.k[1], 0.01);

    EXPECT_NEAR(out1.fx, true_c1.fx, 2.0);
    EXPECT_NEAR(out1.cx, true_c1.cx, 2.0);
    EXPECT_NEAR(out1.cy, true_c1.cy, 2.0);
    EXPECT_NEAR(out1.k[0], true_c1.k[0], 0.01);
    EXPECT_NEAR(out1.k[1], true_c1.k[1], 0.01);
}

TEST(NativeSlamOptimizer, PoseGraphSim3ExactInverseLeftJacobianClosesLargeScaleLoop) {
    // Verify the exact Sim(3) inverse left Jacobian and trust-region LM trials close extreme
    // multi-fold scale drifts (both 6.0x expansion and 0.16x contraction) cleanly without stalling.
    constexpr int kN = 30;
    constexpr double kRadius = 12.0;

    for (const double seg2_scale : {6.0, 0.16}) {
        std::vector<Eigen::Vector3d> gt_centers(kN);
        std::vector<Eigen::Matrix3d> gt_rot(kN);
        std::vector<Sim3> gt(kN);
        for (int i = 0; i < kN; ++i) {
            const double ang = 2.0 * std::numbers::pi * i / kN;
            gt_centers[i] = Eigen::Vector3d(kRadius * std::cos(ang), 0.3 * std::sin(2.0 * ang), kRadius * std::sin(ang));
            gt_rot[i] = Eigen::AngleAxisd(-ang, Eigen::Vector3d::UnitY()).toRotationMatrix();
            const double s = (i < kN / 2) ? 1.0 : seg2_scale;
            gt[i] = {s, gt_rot[i], -s * gt_rot[i] * gt_centers[i]};
        }

        std::vector<PoseGraphNode> nodes(kN);
        for (int i = 0; i < kN; ++i) {
            nodes[i].kf_id = uint32_t(i + 1);
            nodes[i].fixed = (i == 0);
            if (i < kN / 2) {
                nodes[i].S_cw = gt[i];
            } else {
                const Eigen::Vector3d ci_drift =
                    gt_centers[kN / 2 - 1] + seg2_scale * (gt_centers[i] - gt_centers[kN / 2 - 1]);
                nodes[i].S_cw = {1.0, gt_rot[i], -gt_rot[i] * ci_drift};
            }
        }

        std::vector<PoseGraphEdge> edges;
        for (int i = 0; i + 1 < kN; ++i) {
            PoseGraphEdge e;
            e.idx_i = i + 1;
            e.idx_j = i;
            if (i == kN / 2 - 1) {
                e.S_ij_meas = nodes[i + 1].S_cw * nodes[i].S_cw.inverse();
                e.weight = 1e-4;
                e.scale_weight = 1e-4;
            } else {
                e.S_ij_meas = gt[i + 1] * gt[i].inverse();
                e.weight = 4.0;
                e.scale_weight = 4.0;
            }
            edges.push_back(e);
        }
        PoseGraphEdge loop_edge;
        loop_edge.idx_i = kN - 1;
        loop_edge.idx_j = 0;
        loop_edge.S_ij_meas = gt[kN - 1] * gt[0].inverse();
        loop_edge.weight = 12.0;
        loop_edge.scale_weight = 16.0;
        edges.push_back(loop_edge);

        ASSERT_TRUE(optimizePoseGraphSim3(nodes, edges, /*fix_scale=*/false, /*max_iterations=*/65))
            << "seg2_scale=" << seg2_scale;
        double max_pos_err = 0.0;
        double max_log_s_err = 0.0;
        for (int i = 0; i < kN; ++i) {
            ASSERT_TRUE(std::isfinite(nodes[i].S_cw.s) && nodes[i].S_cw.s > 0.0);
            const Eigen::Vector3d c_opt =
                -(1.0 / nodes[i].S_cw.s) * (nodes[i].S_cw.R.transpose() * nodes[i].S_cw.t);
            max_pos_err = std::max(max_pos_err, (c_opt - gt_centers[i]).norm());
            max_log_s_err = std::max(max_log_s_err, std::abs(std::log(nodes[i].S_cw.s / gt[i].s)));
        }
        EXPECT_LT(max_log_s_err, 5e-3) << "seg2_scale=" << seg2_scale;
        EXPECT_LT(max_pos_err, 5e-2) << "seg2_scale=" << seg2_scale;
    }
}

TEST(NativeSlamOptimizer, PoseGraphSim3MultiComponentAnchoredGraphStaysWellConditioned) {
    // Two disjoint components (primary component + unmerged submap component), each with one
    // anchored root node. Optimizing the combined graph must close the primary loop cleanly
    // while leaving the disconnected submap finite and well-conditioned.
    std::vector<PoseGraphNode> nodes;
    std::vector<PoseGraphEdge> edges;
    for (int i = 0; i < 10; ++i) {
        const double ang = 2.0 * std::numbers::pi * i / 10.0;
        const Eigen::Vector3d c(5.0 * std::cos(ang), 0.0, 5.0 * std::sin(ang));
        const Eigen::Matrix3d R = Eigen::AngleAxisd(-ang, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const double s = (i == 0) ? 1.0 : 1.05;
        nodes.push_back({uint32_t(i + 1), Sim3{s, R, -s * R * c}, i == 0});
    }
    for (int i = 0; i < 9; ++i) {
        const double ang0 = 2.0 * std::numbers::pi * i / 10.0;
        const double ang1 = 2.0 * std::numbers::pi * (i + 1) / 10.0;
        const Eigen::Vector3d c0(5.0 * std::cos(ang0), 0.0, 5.0 * std::sin(ang0));
        const Eigen::Vector3d c1(5.0 * std::cos(ang1), 0.0, 5.0 * std::sin(ang1));
        const Eigen::Matrix3d R0 = Eigen::AngleAxisd(-ang0, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Matrix3d R1 = Eigen::AngleAxisd(-ang1, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Sim3 S0{1.0, R0, -R0 * c0};
        const Sim3 S1{1.0, R1, -R1 * c1};
        edges.push_back({i + 1, i, S1 * S0.inverse(), 4.0, 2.0});
    }
    {
        const double ang9 = 2.0 * std::numbers::pi * 9.0 / 10.0;
        const Eigen::Vector3d c0(5.0, 0.0, 0.0);
        const Eigen::Vector3d c9(5.0 * std::cos(ang9), 0.0, 5.0 * std::sin(ang9));
        const Eigen::Matrix3d R0 = Eigen::Matrix3d::Identity();
        const Eigen::Matrix3d R9 = Eigen::AngleAxisd(-ang9, Eigen::Vector3d::UnitY()).toRotationMatrix();
        edges.push_back({9, 0, Sim3{1.0, R9, -R9 * c9} * Sim3{1.0, R0, -R0 * c0}.inverse(), 12.0, 16.0});
    }
    // Disconnected submap component (nodes 10..13) with node 10 anchored.
    for (int i = 0; i < 4; ++i) {
        const Eigen::Vector3d c(20.0 + double(i), 0.0, 0.0);
        nodes.push_back({uint32_t(100 + i), Sim3{1.0, Eigen::Matrix3d::Identity(), -c}, i == 0});
    }
    for (int i = 0; i < 3; ++i) {
        edges.push_back({10 + i + 1, 10 + i, nodes[10 + i + 1].S_cw * nodes[10 + i].S_cw.inverse(), 4.0, 4.0});
    }

    ASSERT_TRUE(optimizePoseGraphSim3(nodes, edges, /*fix_scale=*/false, /*max_iterations=*/40));
    for (int i = 0; i < 10; ++i) {
        EXPECT_NEAR(nodes[i].S_cw.s, 1.0, 1e-2);
    }
    for (int i = 10; i < 14; ++i) {
        EXPECT_NEAR(nodes[i].S_cw.s, 1.0, 1e-3);
        const Eigen::Vector3d c = -(1.0 / nodes[i].S_cw.s) * (nodes[i].S_cw.R.transpose() * nodes[i].S_cw.t);
        EXPECT_NEAR(c.x(), 20.0 + double(i - 10), 1e-2);
    }
}

TEST(NativeSlamCalib, AnyCalibFitCameraAccurateAcrossFovsAndRadialDistortion) {
    constexpr int kW = 160;
    constexpr int kH = 120;
    const double cx = 0.5 * kW;
    const double cy = 0.5 * kH;

    for (const double f_true : {85.0, 145.0, 225.0, 350.0, 520.0}) {
        std::vector<float> rays_vec(size_t(kW) * kH * 3, 0.0f);
        for (int y = 0; y < kH; ++y) {
            const double my = (double(y) + 0.5 - cy) / f_true;
            for (int x = 0; x < kW; ++x) {
                const double mx = (double(x) + 0.5 - cx) / f_true;
                const double inv_r = 1.0 / std::sqrt(mx * mx + my * my + 1.0);
                const size_t idx = (size_t(y) * kW + x) * 3;
                rays_vec[idx + 0] = static_cast<float>(mx * inv_r);
                rays_vec[idx + 1] = static_cast<float>(my * inv_r);
                rays_vec[idx + 2] = static_cast<float>(inv_r);
            }
        }
        auto rays = lfs::core::Tensor::from_vector(
            rays_vec, lfs::core::TensorShape({1, size_t(kH), size_t(kW), 3}), lfs::core::Device::CPU);
        auto est = lfs::core::nn::models::AnyCalib::fit_camera(
            rays, kW, kH, 1.0, 1.0, 0.0, 0.0,
            {.model = lfs::core::nn::models::AnyCalibCameraModel::SimplePinhole,
             .fix_principal_point = true});
        ASSERT_TRUE(est.has_value() && est->valid) << "f_true=" << f_true;
        EXPECT_NEAR(est->fx, f_true, 0.005 * f_true) << "f_true=" << f_true;
        EXPECT_LT(est->rms_angular_error_deg, 0.01);
    }
}

TEST(NativeSlamPlaceDb, NeuralQueryAndRemoval) {
    lfs::slam::engine::PlaceDatabase db;
    auto make_unit = [](uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        lfs::slam::engine::PlaceDatabase::NeuralSignature sig{};
        double n2 = 0.0;
        for (float& v : sig) {
            v = dist(rng);
            n2 += double(v) * double(v);
        }
        const float inv = float(1.0 / std::sqrt(n2));
        for (float& v : sig)
            v *= inv;
        return sig;
    };
    const auto base = make_unit(101);
    auto near_signature = base;
    const auto noise = make_unit(202);
    double n2 = 0.0;
    for (size_t i = 0; i < near_signature.size(); ++i) {
        near_signature[i] = 0.92f * base[i] + 0.39f * noise[i];
        n2 += double(near_signature[i]) * double(near_signature[i]);
    }
    for (float& v : near_signature)
        v /= float(std::sqrt(n2));
    const auto far_signature = make_unit(303);

    db.addNeural(10, base);
    db.addNeural(20, near_signature);
    db.addNeural(30, far_signature);
    EXPECT_EQ(db.neuralSize(), 3u);

    std::unordered_set<uint32_t> excl{10};
    const auto hits = db.queryNeural(base, 5, 0.55f, &excl);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits[0].keyframe_id, 20u);
    EXPECT_GT(hits[0].score, 0.85f);

    db.remove(20);
    EXPECT_EQ(db.neuralSize(), 2u);
    EXPECT_TRUE(db.queryNeural(base, 5, 0.55f, &excl).empty());
    db.clear();
    EXPECT_EQ(db.neuralSize(), 0u);
}

TEST(NativeSlamOptimizer, BaEdgeLogDepthPriorRecoversScaleAndConvergesCleanly) {
    Calibration cal;
    cal.width = 640;
    cal.height = 480;
    cal.fx = 520.0;
    cal.fy = 520.0;
    cal.cx = 320.0;
    cal.cy = 240.0;
    const auto cam = lfs::slam::engine::CameraModel::fromMono(cal);

    std::vector<lfs::slam::engine::SE3> gt_poses(6);
    for (int i = 0; i < 6; ++i) {
        gt_poses[i].R = Eigen::Matrix3d::Identity();
        gt_poses[i].t = Eigen::Vector3d(-0.6 * double(i), 0.0, 0.0); // Camera moves +X by 0.6 m per KF
    }
    std::mt19937 rng(777);
    std::uniform_real_distribution<double> ux(-1.5, 4.5);
    std::uniform_real_distribution<double> uy(-1.4, 1.4);
    std::uniform_real_distribution<double> uz(2.5, 6.0);
    std::vector<Eigen::Vector3d> gt_pts;
    for (int k = 0; k < 80; ++k)
        gt_pts.emplace_back(ux(rng), uy(rng), uz(rng));

    // Start from a 0.45x collapsed scale estimate (pure monocular nullspace with only pose 0 fixed).
    constexpr double kInitScale = 0.45;
    std::vector<lfs::slam::engine::BaPose> poses(6);
    for (int i = 0; i < 6; ++i) {
        poses[i].kf_id = uint32_t(i + 1);
        poses[i].pose_cw.R = gt_poses[i].R;
        poses[i].pose_cw.t = gt_poses[i].t * kInitScale;
        poses[i].fixed = (i == 0);
    }
    std::vector<lfs::slam::engine::BaPoint> points(gt_pts.size());
    for (size_t k = 0; k < gt_pts.size(); ++k) {
        points[k].lm_id = uint32_t(k + 1);
        points[k].pos = gt_pts[k] * kInitScale;
    }
    std::vector<lfs::slam::engine::BaEdge> edges;
    for (int i = 0; i < 6; ++i) {
        for (size_t k = 0; k < gt_pts.size(); ++k) {
            const Eigen::Vector3d pc = gt_poses[i] * gt_pts[k];
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, pc, uv, true))
                continue;
            edges.push_back({i, int(k), uint32_t(edges.size()), 0u, uv, 1.0, false, pc.z(), 4.0});
        }
    }
    ASSERT_GT(edges.size(), 200u);

    lfs::slam::engine::BaOptions opts;
    opts.max_iterations = 25;
    opts.second_pass_iterations = 5;
    opts.reject_outliers = false;
    const auto stats = lfs::slam::engine::optimizeBundleAdjustment(cam, poses, points, edges, {}, opts);
    ASSERT_TRUE(stats.applied);
    EXPECT_LT(stats.final_cost, 1e-4 * stats.initial_cost);
    for (int i = 1; i < 6; ++i) {
        EXPECT_NEAR(poses[i].pose_cw.center().x(), 0.6 * double(i), 1e-3);
        EXPECT_NEAR(poses[i].pose_cw.center().y(), 0.0, 1e-3);
        EXPECT_NEAR(poses[i].pose_cw.center().z(), 0.0, 1e-3);
    }
}

TEST(NativeSlamOptimizer, OptimizeFocalFalseHoldsFocalWhileSolvingDistortion) {
    Calibration gt_cal;
    gt_cal.width = 640;
    gt_cal.height = 480;
    gt_cal.fx = 600.0;
    gt_cal.fy = 600.0;
    gt_cal.cx = 320.0;
    gt_cal.cy = 240.0;
    gt_cal.model = Calibration::Model::RadialTangential;
    gt_cal.k = {-0.18, 0.05, 0.0, 0.0};
    const auto gt_cam = lfs::slam::engine::CameraModel::fromMono(gt_cal);

    Calibration init_cal = gt_cal;
    init_cal.fx = 600.0;
    init_cal.fy = 600.0;
    init_cal.k = {0.0, 0.0, 0.0, 0.0};
    const auto init_cam = lfs::slam::engine::CameraModel::fromMono(init_cal);

    std::vector<lfs::slam::engine::SE3> gt_poses(8);
    for (int i = 0; i < 8; ++i) {
        const double ang = -0.18 + 0.05 * double(i);
        gt_poses[i].R = Eigen::AngleAxisd(ang, Eigen::Vector3d::UnitY()).toRotationMatrix();
        gt_poses[i].t = Eigen::Vector3d(-0.45 * double(i), 0.12 * std::sin(double(i)), 0.15 * double(i % 3));
    }
    std::mt19937 rng(9001);
    std::uniform_real_distribution<double> ux(-2.2, 5.0);
    std::uniform_real_distribution<double> uy(-1.8, 1.8);
    std::uniform_real_distribution<double> uz(2.2, 5.5);
    std::vector<Eigen::Vector3d> gt_pts;
    for (int k = 0; k < 140; ++k)
        gt_pts.emplace_back(ux(rng), uy(rng), uz(rng));

    std::vector<lfs::slam::engine::BaPose> poses(8);
    for (int i = 0; i < 8; ++i) {
        poses[i].kf_id = uint32_t(i + 1);
        poses[i].pose_cw = gt_poses[i];
        poses[i].fixed = (i == 0 || i == 1);
    }
    std::vector<lfs::slam::engine::BaPoint> points(gt_pts.size());
    for (size_t k = 0; k < gt_pts.size(); ++k) {
        points[k].lm_id = uint32_t(k + 1);
        points[k].pos = gt_pts[k];
    }
    std::vector<lfs::slam::engine::BaEdge> edges;
    for (int i = 0; i < 8; ++i) {
        for (size_t k = 0; k < gt_pts.size(); ++k) {
            const Eigen::Vector3d pc = gt_poses[i] * gt_pts[k];
            Eigen::Vector2d uv;
            if (!gt_cam.projectRig(0, pc, uv, true))
                continue;
            edges.push_back({i, int(k), uint32_t(edges.size()), 0u, uv, 1.0, false});
        }
    }
    ASSERT_GT(edges.size(), 300u);

    lfs::slam::engine::CameraModel refined = init_cam;
    lfs::slam::engine::BaOptions opts;
    opts.max_iterations = 35;
    opts.second_pass_iterations = 10;
    opts.reject_outliers = false;
    opts.optimize_mono_intrinsics = true;
    opts.optimize_focal = false;
    opts.optimize_principal_point = false;
    opts.optimize_distortion = true;
    const auto stats = lfs::slam::engine::optimizeBundleAdjustment(init_cam, poses, points, edges, {}, opts, {}, &refined);
    ASSERT_TRUE(stats.applied);
    EXPECT_DOUBLE_EQ(refined.monoCalibration().fx, 600.0);
    EXPECT_DOUBLE_EQ(refined.monoCalibration().fy, 600.0);
    EXPECT_NEAR(refined.monoCalibration().k[0], -0.18, 1e-2);
    EXPECT_NEAR(refined.monoCalibration().k[1], 0.05, 2e-2);
    EXPECT_LT(stats.final_cost, 1e-3 * stats.initial_cost);
}

TEST(NativeSlamOptimizer, SparseMultiCameraMonoIntrinsicsBaConvergesDirectly) {
    // n_var = 46 (> 40) forces the sparse Schur Phase 1/Phase 2 path with two jointly
    // optimized monocular cameras (intr_dim = 10), verifying direct Phase-2 edge_W_ip
    // accumulation (including fixed-pose observations) without point_W_ip_sum.
    Calibration gt_cal0;
    gt_cal0.width = 640;
    gt_cal0.height = 480;
    gt_cal0.fx = 600.0;
    gt_cal0.fy = 600.0;
    gt_cal0.cx = 320.0;
    gt_cal0.cy = 240.0;
    gt_cal0.model = Calibration::Model::RadialTangential;
    gt_cal0.k = {-0.12, 0.03, 0.0, 0.0};

    Calibration gt_cal1 = gt_cal0;
    gt_cal1.fx = 640.0;
    gt_cal1.fy = 640.0;
    gt_cal1.cx = 316.0;
    gt_cal1.cy = 244.0;
    gt_cal1.k = {-0.08, 0.02, 0.0, 0.0};

    auto gt_cam = lfs::slam::engine::CameraModel::fromMono(gt_cal0);
    const unsigned cam1_idx = gt_cam.addMonoCalibration(gt_cal1);
    ASSERT_EQ(cam1_idx, 1u);

    Calibration init_cal0 = gt_cal0;
    init_cal0.fx = 622.0;
    init_cal0.fy = 622.0;
    init_cal0.k = {0.0, 0.0, 0.0, 0.0};

    Calibration init_cal1 = gt_cal1;
    init_cal1.fx = 615.0;
    init_cal1.fy = 615.0;
    init_cal1.k = {0.0, 0.0, 0.0, 0.0};

    auto init_cam = lfs::slam::engine::CameraModel::fromMono(init_cal0);
    ASSERT_EQ(init_cam.addMonoCalibration(init_cal1), 1u);

    constexpr int kNumPoses = 48;
    std::vector<lfs::slam::engine::SE3> gt_poses(kNumPoses);
    for (int i = 0; i < kNumPoses; ++i) {
        const double t = double(i) / double(kNumPoses - 1);
        const double yaw = -0.22 + 0.44 * t;
        const double pitch = 0.05 * std::sin(3.0 * t);
        gt_poses[i].R = (Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitX()) *
                         Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()))
                            .toRotationMatrix();
        const Eigen::Vector3d center(-2.4 + 4.8 * t, 0.25 * std::sin(4.0 * t), 0.30 * std::cos(5.0 * t));
        gt_poses[i].t = -(gt_poses[i].R * center);
    }

    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> ux(-3.2, 3.2);
    std::uniform_real_distribution<double> uy(-1.6, 1.6);
    std::uniform_real_distribution<double> uz(2.4, 6.2);
    std::vector<Eigen::Vector3d> gt_pts;
    gt_pts.reserve(180);
    for (int k = 0; k < 180; ++k)
        gt_pts.emplace_back(ux(rng), uy(rng), uz(rng));

    std::normal_distribution<double> pos_noise(0.0, 0.015);
    std::vector<lfs::slam::engine::BaPose> poses(kNumPoses);
    for (int i = 0; i < kNumPoses; ++i) {
        poses[i].kf_id = uint32_t(i + 1);
        poses[i].pose_cw = gt_poses[i];
        poses[i].fixed = (i == 0 || i == 1);
        if (!poses[i].fixed) {
            poses[i].pose_cw.t += Eigen::Vector3d(pos_noise(rng), pos_noise(rng), pos_noise(rng));
        }
    }
    std::vector<lfs::slam::engine::BaPoint> points(gt_pts.size());
    for (size_t k = 0; k < gt_pts.size(); ++k) {
        points[k].lm_id = uint32_t(k + 1);
        points[k].pos = gt_pts[k] + Eigen::Vector3d(pos_noise(rng), pos_noise(rng), pos_noise(rng));
    }

    std::vector<lfs::slam::engine::BaEdge> edges;
    for (int i = 0; i < kNumPoses; ++i) {
        const unsigned sensor = unsigned(i % 2);
        for (size_t k = 0; k < gt_pts.size(); ++k) {
            const Eigen::Vector3d pc = gt_poses[i] * gt_pts[k];
            Eigen::Vector2d uv;
            if (!gt_cam.projectRig(sensor, pc, uv, true))
                continue;
            edges.push_back({i, int(k), uint32_t(edges.size()), sensor, uv, 1.0, false});
        }
    }
    ASSERT_GT(edges.size(), 2500u);

    lfs::slam::engine::CameraModel refined = init_cam;
    lfs::slam::engine::BaOptions opts;
    opts.max_iterations = 35;
    opts.second_pass_iterations = 10;
    opts.reject_outliers = false;
    opts.optimize_mono_intrinsics = true;
    opts.optimize_mono_camera_indices = {0u, 1u};
    opts.optimize_focal = true;
    opts.optimize_principal_point = false;
    opts.optimize_distortion = true;

    const auto stats = lfs::slam::engine::optimizeBundleAdjustment(init_cam, poses, points, edges, {}, opts, {}, &refined);
    ASSERT_TRUE(stats.applied);
    EXPECT_LT(stats.final_cost, 1e-3 * stats.initial_cost);
    EXPECT_NEAR(refined.monoCalibration(0).fx, gt_cal0.fx, 3.0);
    EXPECT_NEAR(refined.monoCalibration(1).fx, gt_cal1.fx, 3.0);
    EXPECT_NEAR(refined.monoCalibration(0).k[0], gt_cal0.k[0], 2e-2);
    EXPECT_NEAR(refined.monoCalibration(1).k[0], gt_cal1.k[0], 2e-2);
}

TEST(SlamTrajectoryEpoch, DiscardComponentRemovesProtectedRootsAndReindexesSurvivors) {
    SlamMap map;
    for (uint32_t i = 1; i <= 5; ++i) {
        auto k = map.addKeyframe(std::make_shared<Keyframe>());
        k->frame_id = i;
        k->loop_anchor = (i == 3);
        map.recordTrackedPose(i, 0.1 * i, k->id, SE3{}, i == 1 || i == 4);
    }
    map.eraseKeyframe(1);
    EXPECT_TRUE(map.getKeyframe(1));
    map.discardComponent({1, 2, 3});
    EXPECT_EQ(map.keyframes.size(), 2u);
    EXPECT_EQ(map.place_db.size(), 2u);
    ASSERT_EQ(map.trajectory.size(), 2u);
    EXPECT_EQ(map.trajectory[0].frame_id, 4u);
    EXPECT_TRUE(map.trajectory[0].starts_segment);
    EXPECT_EQ(map.trajectory_by_ref_kf.at(4), std::vector<size_t>{0});
    EXPECT_EQ(map.trajectory_by_ref_kf.at(5), std::vector<size_t>{1});
    EXPECT_TRUE(map.publication_reset);
    EXPECT_TRUE(map.dirty_trajectory_indices.empty());
    map.eraseKeyframe(5, true);
    EXPECT_TRUE(map.trajectory.back().pruned);
}

TEST(NativeSlamGeometry, CanonicalDepthIsIndependentOfCalibrationUpdateOrder) {
    Keyframe k;
    k.has_mono_depth = true;
    k.inference_fx = k.inference_fy = 500;
    k.inference_metric_factor = 0.5;
    k.canonical_depth = {0, 4, 8};
    k.map_units_per_meter = 3;
    k.refreshDepthScale(makePinhole(640, 480, 750));
    EXPECT_DOUBLE_EQ(k.map_units_per_meter, 3);
    EXPECT_EQ(k.obs_mono_depth, (std::vector<float>{0, 3, 6}));
    k.refreshDepthScale(makePinhole(640, 480, 500));
    EXPECT_DOUBLE_EQ(k.map_units_per_meter, 3);
    EXPECT_EQ(k.obs_mono_depth, (std::vector<float>{0, 2, 4}));
}

TEST(NativeSlamOptimizer, FrozenCostPenalizesDroppedAndInvalidProjections) {
    const auto camera = CameraModel::fromMono(makePinhole());
    std::vector<BaPose> poses(1);
    std::vector<BaPoint> points{{1, {0, 0, 2}}};
    std::vector<BaEdge> observations{{0, 0, 0, 0, {642, 360}}};
    EXPECT_DOUBLE_EQ(frozenReprojectionCost(camera, poses, points, observations, 6), 4);
    points[0].outlier = true;
    EXPECT_DOUBLE_EQ(frozenReprojectionCost(camera, poses, points, observations, 6), 4);
    points[0].pos.z() = -1;
    EXPECT_DOUBLE_EQ(frozenReprojectionCost(camera, poses, points, observations, 6), 6);
}

TEST(NativeSlamOptimizer, LoopMeasurementSurvivesIndependentChangesOfCameraUnits) {
    SlamMap map;
    const Sim3 m{2, Eigen::Matrix3d::Identity(), {1, 2, 3}};
    map.recordLoop(1, 2, m);
    map.rescaleCameraUnits([](uint32_t id) { return id == 1 ? 3.0 : 0.5; });
    const auto rebased = map.loop_measurements.at({2, 1}).inverse();
    const Eigen::Vector3d x(2, 1, 4);
    EXPECT_LT((rebased * Eigen::Vector3d(0.5 * x) - 3 * (m * x)).norm(), 1e-10);
    map.discardComponent({1});
    EXPECT_TRUE(map.loop_measurements.empty());
}

TEST(NativeSlamDepthFusion, SparseHoldoutLimitsApplyEvenWithStrongDenseGain) {
    EXPECT_TRUE(preservesSparseHoldout(.02, .021, .08, .083));
    EXPECT_FALSE(preservesSparseHoldout(.02, .027, .08, .083));
    EXPECT_FALSE(preservesSparseHoldout(.02, .021, .08, .10));
}

TEST(NativeSlamDepthFusion, CoverageReplacesRedundantInteriorViewsAndRetainsEndpoints) {
    std::vector<RigDepthAdmissionCamera> cameras;
    for (uint32_t i = 0; i < 6; ++i) {
        RigDepthAdmissionCamera c;
        c.id = i;
        c.timestamp = i;
        c.has_anchors = c.has_image = true;
        c.center.x = i == 2 ? 1.001 : double(i);
        cameras.push_back(c);
    }
    cameras.back().forward = {0, 0, -1};
    const auto pick = monoCoveragePick(cameras, {0, 1, 2, 3}, 4, 0.5);
    EXPECT_EQ(pick.add, 5u);
    EXPECT_TRUE(pick.retire == 1 || pick.retire == 2);
    for (auto& c : cameras)
        c.center *= 100;
    EXPECT_EQ(monoCoveragePick(cameras, {0, 1, 2, 3}, 4, 0.5).add, pick.add);
}

TEST(NativeSlamDepthFusion, WeakBaselineAllowsFillButFreeSpaceVetoesForeground) {
    for (const float z : {4.f, 6.f}) {
        std::vector<DepthFusionInput> views;
        for (unsigned i = 0; i < 2; ++i) {
            auto& v = views.emplace_back(makeSyntheticPlaneFusionView(
                96, 96, 120, {i * 0.01f, 0, 0}, i ? z : 4.f, i + 1));
            v.monocular = true;
            v.neighbor_count = 1;
            v.neighbor_indices[0] = 1 - i;
        }
        DepthFusionAccumulator accumulator({SurfacePolicy::Balanced});
        auto result = accumulator.rebuild(views, 1.f, std::stop_token{}, {});
        ASSERT_TRUE(result.rebuilt);
        ASSERT_GT(result.output_count, 0u);
        auto points = result.points.cpu().contiguous();
        size_t foreground = 0, background = 0;
        for (size_t i = 0; i < points.shape()[0]; ++i) {
            const auto* p = points.ptr<float>() + 3 * i;
            if (std::abs(p[0]) < 0.5 && std::abs(p[1]) < 0.5) {
                foreground += p[2] < 5;
                background += p[2] > 5;
            }
        }
        if (z == 4)
            EXPECT_GT(foreground, 0u);
        else {
            EXPECT_EQ(foreground, 0u);
            EXPECT_GT(background, 0u);
        }
    }
}

namespace {
    // Views 10 cm apart look at a wall 4 m away with something 1 m in front of it. Each view is checked against
    // its close neighbors and two wide ones. Returns the fused points of the object seen by the middle view.
    size_t fusedForegroundPoints(const std::function<bool(int, float)>& covers) {
        constexpr int kSize = 128;
        constexpr float kFocal = 60.f;
        std::vector<DepthFusionInput> views;
        for (int i = 0; i < 11; ++i) {
            auto& view = views.emplace_back(makeSyntheticPlaneFusionView(
                kSize, kSize, kFocal, {0.1f * float(i - 5), 0, 0}, 4.f, uint32_t(i + 1)));
            for (int y = 0; y < kSize; ++y)
                for (int x = 0; x < kSize; ++x)
                    if (covers(i, (float(x) - view.cx) / kFocal))
                        view.depth.ptr<float>()[y * kSize + x] = 1.f;
            view.neighbor_count = 0;
            for (const int offset : {-1, 1, -2, 2, -5, 5})
                if (i + offset >= 0 && i + offset < 11)
                    view.neighbor_indices[view.neighbor_count++] = i + offset;
        }
        DepthFusionAccumulator accumulator({SurfacePolicy::Balanced});
        const auto result = accumulator.rebuild(views, 4.f, std::stop_token{}, {});
        const auto points = result.points.cpu().contiguous();
        size_t foreground = 0;
        for (size_t i = 0; i < points.shape()[0]; ++i) {
            const auto* p = points.ptr<float>() + 3 * i;
            foreground += p[2] < 2.f && std::abs(p[0]) < 0.1f && std::abs(p[1]) < 0.3f;
        }
        return foreground;
    }
} // namespace

TEST(NativeSlamDepthFusion, WideViewsRemoveObjectsCarriedWithTheCamera) {
    EXPECT_EQ(fusedForegroundPoints([](int, const float x) { return std::abs(x) < 0.21f; }), 0u);
}

TEST(NativeSlamDepthFusion, WideViewsKeepStaticObjectsNextToThePath) {
    EXPECT_GT(fusedForegroundPoints([](const int view, const float x) {
                  return std::abs(x + 0.1f * float(view - 5)) < 0.2f;
              }),
              100u);
}

TEST(NativeSlamDepthFusion, WideViewsKeepThinPolesDespitePoseError) {
    EXPECT_GT(fusedForegroundPoints([](const int view, const float x) {
                  const float pose_error = view == 0 || view == 10 ? 4.f / 60.f : 0.f;
                  return std::abs(x + 0.1f * float(view - 5) + pose_error) < 0.06f;
              }),
              20u);
}

TEST(NativeSlamGeometry, DepthSeedsSkipEmptyCellsAndSpanTheGrid) {
    std::array<int, 80> cells;
    cells.fill(-1);
    cells[3] = 11;
    cells[79] = 22;
    auto seeds = lfs::slam::engine::detail::spatialDepthSeeds(cells, 3);
    std::sort(seeds.begin(), seeds.end());
    EXPECT_EQ(seeds, (std::vector<int>{11, 22}));
    for (size_t i = 0; i < cells.size(); ++i)
        cells[i] = int(i);
    const auto partial = lfs::slam::engine::detail::spatialDepthSeeds(cells, 4);
    EXPECT_EQ(partial.size(), 4u);
    EXPECT_GT(*std::max_element(partial.begin(), partial.end()), 60);
}

TEST(NativeSlamGeometry, RecoveryRetainsRecentCandidatesAfterBothRetrievalListsFill) {
    std::vector<PlaceDatabase::Candidate> neural, visual;
    for (uint32_t i = 1; i <= 6; ++i) {
        neural.push_back({i, 1});
        visual.push_back({i + 6, 1});
    }
    const auto ids = lfs::slam::engine::detail::recoveryCandidates(neural, visual, {5, 15, 14, 13, 11});
    ASSERT_EQ(ids.size(), 15u);
    EXPECT_EQ(std::vector<uint32_t>(ids.end() - 3, ids.end()), (std::vector<uint32_t>{15, 14, 13}));
}

TEST(NativeSlamGeometry, DepthConversionAccountsForAnisotropicEncoderResize) {
    Keyframe k;
    k.has_mono_depth = true;
    k.inference_fx = k.inference_fy = 500;
    k.encoder_scale_x = 0.5;
    k.encoder_scale_y = 0.25;
    k.canonical_depth = {3};
    auto cal = makePinhole(640, 480, 500);
    cal.fx = 750;
    k.map_units_per_meter = 2;
    k.refreshDepthScale(cal);
    EXPECT_DOUBLE_EQ(k.map_units_per_meter, 2);
    EXPECT_FLOAT_EQ(k.obs_mono_depth.front(), 4);
}

TEST(NativeSlamGeometry, DepthScaleIsGaugeEquivariantAndRejectsMapCollapse) {
    using lfs::slam::engine::detail::fixedDepthScale;
    EXPECT_DOUBLE_EQ(fixedDepthScale(12, .05, 0), 12);
    EXPECT_DOUBLE_EQ(fixedDepthScale(.01, .05, 2), 0);
    EXPECT_DOUBLE_EQ(fixedDepthScale(1.01, .05, 1), 1);
    EXPECT_DOUBLE_EQ(fixedDepthScale(1, .31, 1), 0);
    EXPECT_NEAR(fixedDepthScale(12.6, .05, 12), 12 * fixedDepthScale(1.05, .05, 1), 1e-10);
}

TEST(SlamTrajectoryEpoch, CovisibilityDropsBothDirectionsWhenSharedWeightFalls) {
    SlamMap map;
    for (int i = 0; i < 3; ++i) {
        auto k = map.addKeyframe(std::make_shared<Keyframe>());
        k->observations.resize(26);
        k->landmark_ids.resize(26);
    }
    for (uint32_t i = 0; i < 26; ++i) {
        const auto lm = map.createLandmark({0, 0, 1}, 1, {});
        map.addObservation(1, i, lm->id);
        map.addObservation(i < 13 ? 2 : 3, i, lm->id);
    }
    map.updateCovisibility(1);
    ASSERT_TRUE(map.getKeyframe(2)->covisibility.contains(1));
    map.removeObservation(1, 0);
    map.removeObservation(1, 1);
    map.updateCovisibility(1);
    EXPECT_FALSE(map.getKeyframe(1)->covisibility.contains(2));
    EXPECT_FALSE(map.getKeyframe(2)->covisibility.contains(1));
    EXPECT_TRUE(map.getKeyframe(2)->ordered_covisibles.empty());
    EXPECT_TRUE(map.getKeyframe(3)->covisibility.contains(1));
}

TEST(SlamTrajectoryEpoch, AtlasRootDoesNotAcquireItsOwnChildAsParent) {
    SlamMap map;
    map.addKeyframe(std::make_shared<Keyframe>());
    auto root = map.addKeyframe(std::make_shared<Keyframe>());
    auto child = map.addKeyframe(std::make_shared<Keyframe>());
    root->spanning_root = root->id;
    child->spanning_root = child->spanning_parent = root->id;
    auto lm = map.createLandmark({0, 0, 1}, root->id, {});
    for (auto k : {root, child}) {
        k->observations.resize(1);
        k->landmark_ids.resize(1);
        map.addObservation(k->id, 0, lm->id);
    }
    map.updateCovisibility(root->id);
    EXPECT_EQ(root->spanning_parent, 0u);
}

TEST(GpmfTelemetry, SynchronizeRecoversFractionalOffsetsRotationsAndRejectsGravityMismatch) {
    constexpr double kDeg = std::numbers::pi / 180.0;
    const Eigen::Matrix3d R_10 =
        Eigen::AngleAxisd(27.25 * kDeg, Eigen::Vector3d(0.15, -0.95, 0.25).normalized()).toRotationMatrix();
    const Eigen::Matrix3d R_20 =
        Eigen::AngleAxisd(23.30 * kDeg, Eigen::Vector3d(-0.20, 0.90, 0.38).normalized()).toRotationMatrix();
    const double off1 = 0.052;
    const double off2 = 0.301;

    auto omega_ref = [](const double t) -> Eigen::Vector3d {
        return {
            0.55 * std::sin(1.9 * t) + 0.35 * std::cos(4.7 * t + 0.4),
            0.70 * std::cos(1.3 * t + 0.2) - 0.40 * std::sin(5.3 * t),
            0.45 * std::sin(2.6 * t + 0.8) + 0.30 * std::cos(6.1 * t),
        };
    };

    // Integrate true gravity g_ref(t) via dg/dt = -omega x g so kinematics are exact.
    constexpr double dt = 0.005;
    constexpr int N = 2400; // 12 seconds at 200 Hz
    std::vector<Eigen::Vector3d> g_ref(N);
    Eigen::Matrix3d R_cw = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d g_world(0.0, 1.0, 0.0);
    for (int i = 0; i < N; ++i) {
        const double t = double(i) * dt;
        g_ref[size_t(i)] = R_cw * g_world;
        const Eigen::Vector3d w = omega_ref(t + 0.5 * dt);
        R_cw = expSO3(-w * dt) * R_cw;
    }

    auto make_clip = [&](const double offset_s, const Eigen::Matrix3d& R_s0, const bool invert_gravity) {
        GpmfMetadata m;
        m.recognized = true;
        m.stabilization_known = true;
        m.stabilization_off = true;
        m.video_fps = 30.0;
        m.duration_seconds = 10.0;
        for (int i = 0; i < 2000; ++i) {
            const double t_local = double(i) * dt;
            const double t_common = t_local + offset_s;
            if (t_common < 0.0 || t_common >= double(N - 1) * dt)
                continue;
            const Eigen::Vector3d w = R_s0 * omega_ref(t_common);
            const size_t gi = static_cast<size_t>(std::clamp(t_common / dt, 0.0, double(N - 1)));
            const Eigen::Vector3d g = (invert_gravity ? -1.0 : 1.0) * (R_s0 * g_ref[gi]);
            m.gyroscope.push_back({t_local, w});
            m.accelerometer.push_back({t_local, -9.80665 * g});
            if (i % 7 == 0)
                m.gravity.push_back({t_local, g});
        }
        return m;
    };

    std::vector<std::optional<GpmfMetadata>> clips;
    clips.push_back(make_clip(0.0, Eigen::Matrix3d::Identity(), false));
    clips.push_back(make_clip(off1, R_10, false));
    clips.push_back(make_clip(off2, R_20, false));

    const GpmfRigSync sync = synchronizeGpmfRig(clips);
    ASSERT_TRUE(sync.valid);
    ASSERT_EQ(sync.offsets_s.size(), 3u);
    EXPECT_NEAR(sync.offsets_s[0], 0.0, 1e-9);
    EXPECT_NEAR(sync.offsets_s[1], off1, 0.0015);
    EXPECT_NEAR(sync.offsets_s[2], off2, 0.0015);
    EXPECT_LT(Eigen::AngleAxisd(sync.R_s_from_ref[1] * R_10.transpose()).angle() / kDeg, 0.5);
    EXPECT_LT(Eigen::AngleAxisd(sync.R_s_from_ref[2] * R_20.transpose()).angle() / kDeg, 0.5);
    EXPECT_LT(sync.gravity_median_deg[1], 1.5);
    EXPECT_LT(sync.gravity_median_deg[2], 1.5);

    // Mismatched gravity must fail closed.
    clips[2] = make_clip(off2, R_20, true);
    const GpmfRigSync bad_sync = synchronizeGpmfRig(clips);
    EXPECT_FALSE(bad_sync.valid);
}

TEST(GpmfTelemetry, IntegrateRotationRoundTripAndCaptureMotionQualification) {
    GpmfMetadata m;
    m.recognized = true;
    m.stabilization_known = true;
    m.stabilization_off = true;
    m.video_fps = 30.0;
    m.duration_seconds = 8.0;
    constexpr double dt = 0.005;
    Eigen::Matrix3d R_cw = Eigen::Matrix3d::Identity();
    std::vector<std::pair<double, Eigen::Matrix3d>> gt_poses;
    for (int i = 0; i <= 1600; ++i) {
        const double t = double(i) * dt;
        const Eigen::Vector3d w(0.30 * std::sin(1.7 * t), 0.45 * std::cos(1.1 * t), 0.25 * std::sin(2.3 * t));
        m.gyroscope.push_back({t, w});
        m.accelerometer.push_back({t, R_cw * Eigen::Vector3d(0.0, -9.80665, 0.0)});
        if (i % 7 == 0)
            gt_poses.emplace_back(t, R_cw);
        const Eigen::Vector3d w_mid(0.30 * std::sin(1.7 * (t + 0.5 * dt)),
                                    0.45 * std::cos(1.1 * (t + 0.5 * dt)),
                                    0.25 * std::sin(2.3 * (t + 0.5 * dt)));
        R_cw = expSO3(-w_mid * dt) * R_cw;
    }

    const auto dR_fwd = m.integrateRotation(1.203, 1.218);
    const auto dR_bwd = m.integrateRotation(1.218, 1.203);
    ASSERT_TRUE(dR_fwd.has_value());
    ASSERT_TRUE(dR_bwd.has_value());
    EXPECT_LT(logSO3((*dR_fwd) * (*dR_bwd)).norm(), 1e-6);

    const auto gpmf_ptr = std::make_shared<const GpmfMetadata>(m);
    CaptureMotion good_motion(true);
    good_motion.setGpmfSource(gpmf_ptr, Eigen::Matrix3d::Identity(), 0.0);
    for (const auto& [t, R] : gt_poses) {
        const auto fm = good_motion.frame(t);
        good_motion.observe(fm, R, true);
    }
    EXPECT_TRUE(good_motion.diagnostics().value("rotation_qualified", false));

    // Inverted visual rotation must be rejected.
    CaptureMotion bad_motion(true);
    bad_motion.setGpmfSource(gpmf_ptr, Eigen::Matrix3d::Identity(), 0.0);
    for (const auto& [t, R] : gt_poses) {
        const auto fm = bad_motion.frame(t);
        bad_motion.observe(fm, R.transpose(), true);
    }
    EXPECT_FALSE(bad_motion.diagnostics().value("rotation_qualified", false));
}

TEST(SlamMapRefinement, BracketSeededPnpAndFallbackBridgingEliminateNonKfSpikes) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 640;
    cal.height = 480;
    cal.fx = 500.0;
    cal.fy = 500.0;
    cal.cx = 320.0;
    cal.cy = 240.0;
    cal.source = "synthetic_calibrated";
    const CameraModel cam = CameraModel::fromMono(cal);

    SlamMap map;
    auto pose_at = [](double t) {
        const Eigen::Vector3d c(1.0 * t, 0.0, 0.0);
        return SE3(Eigen::Matrix3d::Identity(), -c);
    };

    // Populate a rich 3D point cloud visible across x in [0, 1].
    std::mt19937 rng(778899);
    std::uniform_real_distribution<double> ux(-1.5, 2.5);
    std::uniform_real_distribution<double> uy(-1.2, 1.2);
    std::uniform_real_distribution<double> uz(2.5, 6.0);
    std::vector<std::shared_ptr<Landmark>> lms;
    for (int i = 0; i < 60; ++i) {
        auto lm = std::make_shared<Landmark>();
        lm->id = uint32_t(i + 1);
        lm->position = Eigen::Vector3d(ux(rng), uy(rng), uz(rng));
        map.landmarks[lm->id] = lm;
        lms.push_back(lm);
    }

    auto make_kf = [&](uint32_t id, uint64_t fid, double t) {
        auto kf = std::make_shared<Keyframe>();
        kf->id = id;
        kf->clip_id = 0;
        kf->frame_id = fid;
        kf->timestamp = t;
        kf->pose_cw = pose_at(t);
        map.keyframes[id] = kf;
        map.keyframe_order.push_back(id);
        return kf;
    };
    const auto kf1 = make_kf(1, 0, 0.0);
    const auto kf2 = make_kf(2, 4, 0.40);

    auto make_anchors = [&](const SE3& true_pose, size_t max_count) {
        std::vector<TrackedPoseAnchor> out;
        for (const auto& lm : lms) {
            if (out.size() >= max_count)
                break;
            Eigen::Vector2d uv;
            if (cam.projectRig(0, true_pose * lm->position, uv, true)) {
                out.push_back({lm->id, float(uv.x()), float(uv.y()), 1.0f, 0});
            }
        }
        return out;
    };

    // Frame 0: KF 1 at t=0.0
    {
        TrackedPoseRecord r;
        r.frame_id = 0;
        r.timestamp = 0.0;
        r.ref_kf_id = kf1->id;
        r.cached_pose_cw = kf1->pose_cw;
        r.pose_epoch = 0;
        map.trajectory.push_back(r);
    }
    // Frame 1: Non-KF at t=0.10 with 16 anchors (< 24 old cutoff) and 0.15m corrupted init pose.
    {
        const SE3 gt = pose_at(0.10);
        const SE3 bad(gt.R, -(gt.center() + Eigen::Vector3d(0.0, 0.15, 0.0)));
        TrackedPoseRecord r;
        r.frame_id = 1;
        r.timestamp = 0.10;
        r.ref_kf_id = kf1->id;
        r.rel_pose_from_ref = bad * kf1->pose_cw.inverse();
        r.cached_pose_cw = bad;
        r.pose_epoch = 1; // Deliberately skip resolveTrajectoryPoses smoothing to simulate stale fallback.
        r.anchors = make_anchors(gt, 16);
        ASSERT_GE(r.anchors.size(), 14u);
        map.trajectory.push_back(r);
    }
    // Frame 2: Non-KF at t=0.20 with 36 anchors and 1.5m stale pre-loop-closure spike pose.
    {
        const SE3 gt = pose_at(0.20);
        const SE3 bad(gt.R, -(gt.center() + Eigen::Vector3d(0.0, 1.50, -0.50)));
        TrackedPoseRecord r;
        r.frame_id = 2;
        r.timestamp = 0.20;
        r.ref_kf_id = kf1->id;
        r.rel_pose_from_ref = bad * kf1->pose_cw.inverse();
        r.cached_pose_cw = bad;
        r.pose_epoch = 1;
        r.anchors = make_anchors(gt, 36);
        ASSERT_GE(r.anchors.size(), 28u);
        map.trajectory.push_back(r);
    }
    // Frame 3: Non-KF at t=0.30 with 0 anchors (blur/pruned) and 0.8m spike pose.
    {
        const SE3 gt = pose_at(0.30);
        const SE3 bad(gt.R, -(gt.center() + Eigen::Vector3d(0.0, -0.80, 0.20)));
        TrackedPoseRecord r;
        r.frame_id = 3;
        r.timestamp = 0.30;
        r.ref_kf_id = kf1->id;
        r.rel_pose_from_ref = bad * kf1->pose_cw.inverse();
        r.cached_pose_cw = bad;
        r.pose_epoch = 1;
        map.trajectory.push_back(r);
    }
    // Frame 4: KF 2 at t=0.40
    {
        TrackedPoseRecord r;
        r.frame_id = 4;
        r.timestamp = 0.40;
        r.ref_kf_id = kf2->id;
        r.cached_pose_cw = kf2->pose_cw;
        r.pose_epoch = 0;
        map.trajectory.push_back(r);
    }

    const auto stats = map.refineTrajectoryAgainstMap(cam);
    EXPECT_EQ(stats.total_non_kf, 3u);
    EXPECT_EQ(stats.refined, 2u);
    EXPECT_EQ(stats.bridged, 1u);
    EXPECT_EQ(stats.fallback, 0u);
    EXPECT_EQ(stats.refined + stats.bridged + stats.fallback, stats.total_non_kf);
    EXPECT_LT((map.trajectory[1].cached_pose_cw.center() - pose_at(0.10).center()).norm(), 0.01);
    EXPECT_LT((map.trajectory[2].cached_pose_cw.center() - pose_at(0.20).center()).norm(), 0.01);
    EXPECT_LT((map.trajectory[3].cached_pose_cw.center() - pose_at(0.30).center()).norm(), 0.01);
}

TEST(SlamMapRefinement, PreservesVisuallyCorroboratedTurnAndDemotesAlternatingSpikeRun) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 640;
    cal.height = 480;
    cal.fx = 500.0;
    cal.fy = 500.0;
    cal.cx = 320.0;
    cal.cy = 240.0;
    cal.source = "synthetic_calibrated";
    const CameraModel cam = CameraModel::fromMono(cal);

    // Case 1: Visually corroborated non-KF (< 12 anchors, so PnP skips) with a genuine 18 deg turn
    // must NOT be overwritten by linear bracket interpolation.
    {
        SlamMap map;
        auto pose_at = [](double t) {
            const Eigen::Vector3d c(1.0 * t, 0.0, 0.0);
            return SE3(Eigen::Matrix3d::Identity(), -c);
        };
        const double yaw_rad = 18.0 * std::numbers::pi / 180.0;
        const Eigen::Matrix3d R_turn = Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const SE3 turned_pose(R_turn, -(R_turn * Eigen::Vector3d(0.20, 0.0, 0.0)));

        std::mt19937 rng(424242);
        std::uniform_real_distribution<double> ux(-1.2, 1.8);
        std::uniform_real_distribution<double> uy(-1.0, 1.0);
        std::uniform_real_distribution<double> uz(3.0, 6.0);
        std::vector<TrackedPoseAnchor> anchors;
        for (int i = 0; i < 80 && anchors.size() < 10; ++i) {
            auto lm = std::make_shared<Landmark>();
            lm->id = uint32_t(i + 1);
            lm->position = Eigen::Vector3d(ux(rng), uy(rng), uz(rng));
            Eigen::Vector2d uv;
            if (cam.projectRig(0, turned_pose * lm->position, uv, true)) {
                map.landmarks[lm->id] = lm;
                anchors.push_back({lm->id, float(uv.x()), float(uv.y()), 1.0f, 0});
            }
        }
        ASSERT_EQ(anchors.size(), 10u);

        auto add_kf = [&](uint32_t id, uint64_t fid, double t) {
            auto kf = std::make_shared<Keyframe>();
            kf->id = id;
            kf->frame_id = fid;
            kf->timestamp = t;
            kf->pose_cw = pose_at(t);
            map.keyframes[id] = kf;
            map.keyframe_order.push_back(id);
            TrackedPoseRecord r;
            r.frame_id = fid;
            r.timestamp = t;
            r.ref_kf_id = id;
            r.cached_pose_cw = kf->pose_cw;
            map.trajectory.push_back(r);
        };
        add_kf(1, 0, 0.0);
        {
            TrackedPoseRecord r;
            r.frame_id = 1;
            r.timestamp = 0.20;
            r.ref_kf_id = 1;
            r.rel_pose_from_ref = turned_pose * pose_at(0.0).inverse();
            r.cached_pose_cw = turned_pose;
            r.pose_epoch = 1;
            r.anchors = anchors;
            map.trajectory.push_back(r);
        }
        add_kf(2, 2, 0.40);

        const auto stats = map.refineTrajectoryAgainstMap(cam);
        EXPECT_EQ(stats.bridged, 0u);
        EXPECT_EQ(stats.fallback, 1u);
        const double rot_err_deg =
            logSO3(map.trajectory[1].cached_pose_cw.R * turned_pose.R.transpose()).norm() * 180.0 / std::numbers::pi;
        EXPECT_LT(rot_err_deg, 0.5);
    }

    // Case 2: Alternating A -> B -> A -> B -> A excursion creates a contiguous run of 3 spike
    // candidates; evaluating the run against outer trusted poses must demote and bridge both B spikes.
    {
        SlamMap map;
        auto pose_at = [](double t) {
            const Eigen::Vector3d c(1.0 * t, 0.0, 0.0);
            return SE3(Eigen::Matrix3d::Identity(), -c);
        };
        auto add_kf = [&](uint32_t id, uint64_t fid, double t) {
            auto kf = std::make_shared<Keyframe>();
            kf->id = id;
            kf->frame_id = fid;
            kf->timestamp = t;
            kf->pose_cw = pose_at(t);
            map.keyframes[id] = kf;
            map.keyframe_order.push_back(id);
            TrackedPoseRecord r;
            r.frame_id = fid;
            r.timestamp = t;
            r.ref_kf_id = id;
            r.cached_pose_cw = kf->pose_cw;
            map.trajectory.push_back(r);
        };
        add_kf(1, 0, 0.0);
        for (int k = 1; k <= 3; ++k) {
            const double t = 0.10 * double(k);
            SE3 p = pose_at(t);
            if (k == 1 || k == 3) {
                p = SE3(p.R, -(p.center() + Eigen::Vector3d(0.0, 1.20, 0.0)));
            }
            TrackedPoseRecord r;
            r.frame_id = uint64_t(k);
            r.timestamp = t;
            r.ref_kf_id = 1;
            r.rel_pose_from_ref = p * pose_at(0.0).inverse();
            r.cached_pose_cw = p;
            r.pose_epoch = 1;
            map.trajectory.push_back(r);
        }
        add_kf(2, 4, 0.40);

        const auto stats = map.refineTrajectoryAgainstMap(cam);
        EXPECT_GE(stats.bridged, 2u);
        for (int k = 1; k <= 3; ++k) {
            const double err = (map.trajectory[size_t(k)].cached_pose_cw.center() - pose_at(0.10 * double(k)).center()).norm();
            EXPECT_LT(err, 0.05) << "Frame " << k << " remained spiky";
        }
    }
}

TEST(SlamMapRefinement, MonocularSpikeDecisionSurvivesChangeOfMapUnits) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 640;
    cal.height = 480;
    cal.fx = cal.fy = 500.0;
    cal.cx = 320.0;
    cal.cy = 240.0;
    const auto camera = CameraModel::fromMono(cal);

    enum class Motion {
        Spike,
        Alternating,
        RealTurn,
        TwoPlanes,
        ForegroundLoss,
    };
    for (double scale : {1.0 / 64.0, 1.0, 64.0}) {
        for (auto motion : {Motion::Spike, Motion::Alternating, Motion::RealTurn, Motion::TwoPlanes, Motion::ForegroundLoss}) {
            SCOPED_TRACE(::testing::Message() << scale << " motion " << int(motion));
            const bool alternating = motion == Motion::Alternating;
            const bool real_turn = motion == Motion::RealTurn;
            const bool two_planes = motion == Motion::TwoPlanes;
            const bool foreground_loss = motion == Motion::ForegroundLoss;
            SlamMap map;
            uint32_t ref = 0;
            for (int i = 0; i <= 16; ++i) {
                const double t = i / 30.0;
                // Keep all fits inside the upstream motion gate even without its
                // absolute floor. This exercises the decision on refined poses.
                const Eigen::Vector3d center = scale * Eigen::Vector3d(0.0016 * i, 0, 0);
                SE3 pose(Eigen::Matrix3d::Identity(), -center);
                std::vector<TrackedPoseAnchor> anchors;
                if (std::abs(i - 8) > (alternating ? 1 : 0)) {
                    auto kf = std::make_shared<Keyframe>();
                    kf->frame_id = i;
                    kf->timestamp = t;
                    kf->pose_cw = pose;
                    ref = map.addKeyframe(kf)->id;
                } else {
                    if (!alternating || i != 8)
                        pose.t.y() -= scale * 0.016;
                    // A small foreground cluster biases the fit. In the control the
                    // background also sees the excursion, so it must be preserved.
                    for (int k = 0; k < 60; ++k) {
                        const bool near_point = k < 12;
                        // On two planes the median gain is marginal. A closer
                        // foreground makes the bracket lose 12 inliers.
                        constexpr double depths[] = {4.0, 7.0, 10.0, 14.0, 20.0};
                        const double z = near_point ? (foreground_loss ? 1.0 : depths[0]) : (two_planes ? 12.0 : depths[k / 12]);
                        const Eigen::Vector3d x = center + scale * z * Eigen::Vector3d((k % 4 - 1.5) * 0.2, ((k / 4) % 3 - 1) * 0.2, 1.0);
                        auto lm = map.createLandmark(x, ref, {});
                        Eigen::Vector2d uv;
                        const Eigen::Vector3d view = near_point || real_turn ? pose * x : Eigen::Vector3d(x - center);
                        ASSERT_TRUE(camera.projectRig(0, view, uv, true));
                        anchors.push_back({lm->id, float(uv.x()), float(uv.y()), 1.0f, 0});
                    }
                }
                map.recordTrackedPose(i, t, ref, pose, false, 0, 0, nullptr, std::move(anchors));
            }
            const auto stats = map.refineTrajectoryAgainstMap(camera);
            const bool keep = real_turn || two_planes || foreground_loss;
            EXPECT_EQ(stats.bridged, keep ? 0u : (alternating ? 2u : 1u));
            EXPECT_EQ(stats.refined, motion == Motion::Spike ? 0u : 1u);
            EXPECT_EQ(stats.fallback, 0u);
            for (size_t i = 7; i <= 9; ++i) {
                const Eigen::Vector3d center = map.trajectory[i].cached_pose_cw.center() / scale;
                if ((two_planes || foreground_loss) && i == 8)
                    EXPECT_GT(center.y(), 0.01);
                else
                    EXPECT_NEAR(center.y(), real_turn && i == 8 ? 0.016 : 0.0, 1e-5);
                const auto& record = map.trajectory[i];
                for (const auto& anchor : record.anchors) {
                    const auto lm = map.getLandmark(anchor.lm_id);
                    ASSERT_TRUE(lm);
                    Eigen::Vector2d projected;
                    ASSERT_TRUE(camera.projectRig(0, record.cached_pose_cw * lm->position, projected, true));
                    EXPECT_LT((projected - Eigen::Vector2d(anchor.u, anchor.v)).norm(), 2.45);
                }
            }
        }
    }
}

TEST(OptimizerLiveBudget, DenseLargeLiveGraphProgressesWithinShortBudget) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 640;
    cal.height = 480;
    cal.fx = 500.0;
    cal.fy = 500.0;
    cal.cx = 320.0;
    cal.cy = 240.0;
    const CameraModel cam = CameraModel::fromMono(cal);

    // 420 cameras observing a shared 3D landmark ring produces block_density >> 0.12 (previously hit
    // dense blocked Cholesky cliff on tight live budgets).
    constexpr int kNumPoses = 420;
    constexpr int kNumPts = 80;
    std::mt19937 rng(20261217);
    std::normal_distribution<double> pos_noise(0.0, 0.02);
    std::uniform_real_distribution<double> ux(-2.0, 2.0);
    std::uniform_real_distribution<double> uy(-1.5, 1.5);
    std::uniform_real_distribution<double> uz(4.0, 8.0);

    std::vector<BaPose> poses;
    poses.reserve(kNumPoses);
    std::vector<SE3> gt_poses;
    gt_poses.reserve(kNumPoses);
    for (int i = 0; i < kNumPoses; ++i) {
        const double ang = 0.002 * double(i - kNumPoses / 2);
        const Eigen::Vector3d c(0.005 * double(i - kNumPoses / 2), 0.1 * std::sin(0.05 * i), 0.0);
        const Eigen::Matrix3d R = Eigen::AngleAxisd(ang, Eigen::Vector3d::UnitY()).toRotationMatrix();
        gt_poses.emplace_back(R, -(R * c));
        SE3 noisy = gt_poses.back();
        if (i > 0)
            noisy.t += Eigen::Vector3d(pos_noise(rng), pos_noise(rng), pos_noise(rng));
        poses.push_back({uint32_t(i + 1), noisy, i == 0});
    }

    std::vector<BaPoint> points;
    points.reserve(kNumPts);
    std::vector<BaEdge> edges;
    for (int p = 0; p < kNumPts; ++p) {
        const Eigen::Vector3d X(ux(rng), uy(rng), uz(rng));
        points.push_back({uint32_t(p + 1), X + Eigen::Vector3d(pos_noise(rng), pos_noise(rng), pos_noise(rng)), false});
        for (int i = 0; i < kNumPoses; ++i) {
            Eigen::Vector2d uv;
            if (cam.projectRig(0, gt_poses[size_t(i)] * X, uv, true))
                edges.push_back({i, p, uint32_t(p), 0, uv, 1.0, false});
        }
    }
    ASSERT_GT(edges.size(), 10000u);

    BaOptions opts;
    opts.max_iterations = 4;
    opts.second_pass_iterations = 0;
    opts.budget_seconds = 2.0;
    opts.reject_outliers = false;
    std::stop_source stop;
    const auto t0 = std::chrono::steady_clock::now();
    const auto stats = optimizeBundleAdjustment(cam, poses, points, edges, {}, opts, stop.get_token());
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_TRUE(stats.applied);
    EXPECT_GE(stats.iterations, 1);
    EXPECT_LT(stats.final_cost, stats.initial_cost);
    EXPECT_LT(wall_s, 3.0);
}

TEST(GrayscaleJpegMemory, RoundTripEncodeDecodePreservesLuma) {
    constexpr int W = 320;
    constexpr int H = 180;
    std::vector<uint8_t> src(size_t(W) * size_t(H));
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int grad = (x * 200) / (W - 1);
            const int checker = (((x / 16) + (y / 16)) & 1) ? 40 : 0;
            src[size_t(y) * size_t(W) + size_t(x)] = static_cast<uint8_t>(std::clamp(grad + checker, 0, 255));
        }
    }

    std::vector<uint8_t> jpeg;
    ASSERT_TRUE(lfs::core::encode_jpeg_memory(src.data(), W, H, 1, 95, jpeg));
    ASSERT_GT(jpeg.size(), 100u);
    ASSERT_LT(jpeg.size(), src.size());

    auto [decoded, dw, dh] = lfs::core::load_image_grayscale_from_memory(jpeg.data(), jpeg.size());
    ASSERT_NE(decoded, nullptr);
    EXPECT_EQ(dw, W);
    EXPECT_EQ(dh, H);
    double sum_abs = 0.0;
    for (size_t i = 0; i < src.size(); ++i)
        sum_abs += std::abs(int(decoded[i]) - int(src[i]));
    lfs::core::free_image(decoded);
    EXPECT_LT(sum_abs / double(src.size()), 2.0);

    // Invalid inputs must fail gracefully.
    std::vector<uint8_t> bad;
    EXPECT_FALSE(lfs::core::encode_jpeg_memory(nullptr, W, H, 1, 95, bad));
    EXPECT_FALSE(lfs::core::encode_jpeg_memory(src.data(), 0, H, 1, 95, bad));
    EXPECT_FALSE(lfs::core::encode_jpeg_memory(src.data(), W, H, 2, 95, bad));
}

TEST(VideoPreprocessCuda, ExtractLumaU8ResizeMatchesNv12AndP010) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
        GTEST_SKIP() << "CUDA device required";

    constexpr int SW = 64, SH = 36;
    constexpr int DW = 48, DH = 28;

    // 1. NV12 limited-range ramp: Y in [16..235] -> normalized [0..255].
    std::vector<uint8_t> y8_host(size_t(SW) * size_t(SH));
    for (int y = 0; y < SH; ++y) {
        for (int x = 0; x < SW; ++x) {
            const double u = double(x) / double(SW - 1);
            y8_host[size_t(y) * size_t(SW) + size_t(x)] = static_cast<uint8_t>(std::lround(16.0 + 219.0 * u));
        }
    }
    auto y8_cpu = lfs::core::Tensor::empty({size_t(SH), size_t(SW)}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memcpy(y8_cpu.ptr<uint8_t>(), y8_host.data(), y8_host.size());
    auto y8_gpu = y8_cpu.to(lfs::core::Device::CUDA).contiguous();
    auto out8 = lfs::core::Tensor::empty({size_t(DH), size_t(DW)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
    lfs::slam::cuda::VideoSurface surf8;
    surf8.y = y8_gpu.data_ptr();
    surf8.y_pitch = size_t(SW);
    surf8.width = SW;
    surf8.height = SH;
    surf8.p010 = false;
    surf8.full_range = false;
    lfs::slam::cuda::extract_luma_u8_resize(surf8, out8, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto out8_cpu = out8.to(lfs::core::Device::CPU).contiguous();
    const uint8_t* p8 = out8_cpu.ptr<uint8_t>();
    EXPECT_LE(int(p8[0]), 6);
    EXPECT_GE(int(p8[DW - 1]), 249);
    EXPECT_NEAR(double(p8[DW / 2]), 127.5, 6.0);

    // 2. P010 10-bit (MSB-aligned in uint16) limited range: code = 502 (mid-gray -> (502-64)/876 = 0.5 -> 128).
    std::vector<uint16_t> y10_host(size_t(SW) * size_t(SH), static_cast<uint16_t>(502u << 6));
    uint16_t* y10_dev = nullptr;
    ASSERT_EQ(cudaMalloc(&y10_dev, y10_host.size() * sizeof(uint16_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(y10_dev, y10_host.data(), y10_host.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto out10 = lfs::core::Tensor::empty({size_t(DH), size_t(DW)}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
    lfs::slam::cuda::VideoSurface surf10;
    surf10.y = y10_dev;
    surf10.y_pitch = size_t(SW) * sizeof(uint16_t);
    surf10.width = SW;
    surf10.height = SH;
    surf10.p010 = true;
    surf10.full_range = false;
    lfs::slam::cuda::extract_luma_u8_resize(surf10, out10, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    auto out10_cpu = out10.to(lfs::core::Device::CPU).contiguous();
    const uint8_t* p10 = out10_cpu.ptr<uint8_t>();
    for (int i = 0; i < DW * DH; ++i)
        EXPECT_NEAR(int(p10[i]), 128, 1);

    // 3. P010 alignment and dimension validation must reject misaligned pointers, odd pitch, and empty output.
    auto surf10_odd_pitch = surf10;
    surf10_odd_pitch.y_pitch = size_t(SW) * sizeof(uint16_t) + 1;
    EXPECT_THROW(lfs::slam::cuda::extract_luma_u8_resize(surf10_odd_pitch, out10, nullptr), std::invalid_argument);
    auto surf10_unaligned_ptr = surf10;
    surf10_unaligned_ptr.y = reinterpret_cast<const uint8_t*>(y10_dev) + 1;
    EXPECT_THROW(lfs::slam::cuda::extract_luma_u8_resize(surf10_unaligned_ptr, out10, nullptr), std::invalid_argument);
    lfs::core::Tensor empty_out;
    EXPECT_THROW(lfs::slam::cuda::extract_luma_u8_resize(surf10, empty_out, nullptr), std::invalid_argument);
    ASSERT_EQ(cudaFree(y10_dev), cudaSuccess);
}

TEST(SlamGpuServiceTest, GrayscaleInputAndSkipPhysicalGroupsOverride) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
        GTEST_SKIP() << "CUDA device required";

    constexpr int W = 320, H = 240;
    auto gray = lfs::core::Tensor::empty({size_t(H), size_t(W)}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    uint8_t* ptr = gray.ptr<uint8_t>();
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const double v = 127.5 + 80.0 * std::sin(0.18 * x) * std::cos(0.18 * y) +
                             40.0 * std::sin(0.07 * (x + y));
            ptr[size_t(y) * size_t(W) + size_t(x)] = static_cast<uint8_t>(std::clamp(v, 0.0, 255.0));
        }
    }

    auto lease = SlamGpuService::instance().acquireSiftLease();
    SiftExtractRequest req;
    req.rgb = gray;
    req.canonical_order = false;
    req.allow_low_texture_boost = false;
    req.skip_physical_groups = true;
    TrackingExtractConfig cfg = trackingExtractConfig();
    cfg.feature_extract_width = W;
    cfg.sift_filter_max_extrema = 1000;
    cfg.sift_dog_threshold = 0.005f;
    req.config_override = cfg;

    auto results = SlamGpuService::instance().extractSiftBatch({std::move(req)});
    ASSERT_EQ(results.size(), 1u);
    EXPECT_GT(results[0].keypoints.size(), 20u);
    EXPECT_EQ(results[0].descriptors.rows, int(results[0].keypoints.size()));
    for (const auto& kp : results[0].keypoints)
        EXPECT_EQ(kp.class_id, -1);

    // Non-contiguous 2D CUDA grayscale tensor (e.g. transposed view) must materialize cleanly instead of
    // falling through to 3D HWC permute.
    auto noncontig_cuda_gray = gray.to(lfs::core::Device::CUDA).transpose(0, 1);
    ASSERT_FALSE(noncontig_cuda_gray.is_contiguous());
    SiftExtractRequest nc_req;
    nc_req.rgb = noncontig_cuda_gray;
    nc_req.canonical_order = true;
    nc_req.allow_low_texture_boost = false;
    nc_req.skip_physical_groups = true;
    nc_req.config_override = cfg;
    auto nc_res = SlamGpuService::instance().extractSiftBatch({std::move(nc_req)});
    ASSERT_EQ(nc_res.size(), 1u);
    EXPECT_GT(nc_res[0].keypoints.size(), 20u);

    // Downscaled 2D grayscale extraction must report extract dimensions and map keypoints back to source space.
    TrackingExtractConfig down_cfg = cfg;
    down_cfg.feature_extract_width = W / 2;
    SiftExtractRequest down_req;
    down_req.rgb = gray;
    down_req.canonical_order = true;
    down_req.allow_low_texture_boost = false;
    down_req.skip_physical_groups = true;
    down_req.config_override = down_cfg;
    auto down_res = SlamGpuService::instance().extractSiftBatch({std::move(down_req)});
    ASSERT_EQ(down_res.size(), 1u);
    EXPECT_EQ(down_res[0].fingerprint.extract_width, W / 2);
    EXPECT_GT(down_res[0].keypoints.size(), 10u);
    for (const auto& kp : down_res[0].keypoints) {
        EXPECT_GE(kp.pt.x, -0.5f);
        EXPECT_LE(kp.pt.x, float(W) + 0.5f);
        EXPECT_GE(kp.pt.y, -0.5f);
        EXPECT_LE(kp.pt.y, float(H) + 0.5f);
    }

    // Unsupported tensor ranks and non-uint8 2D tensors must fail with invalid_argument.
    SiftExtractRequest bad_rank_req;
    bad_rank_req.rgb = lfs::core::Tensor::empty({size_t(W)}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    bad_rank_req.config_override = cfg;
    EXPECT_THROW((void)SlamGpuService::instance().extractSift(std::move(bad_rank_req)), std::invalid_argument);

    SiftExtractRequest bad_dtype_req;
    bad_dtype_req.rgb = lfs::core::Tensor::empty({size_t(H), size_t(W)}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    bad_dtype_req.config_override = cfg;
    EXPECT_THROW((void)SlamGpuService::instance().extractSift(std::move(bad_dtype_req)), std::invalid_argument);
}

TEST(HighResMonocularRefinement, RecoversPerturbedIntrinsicsAndBowedArc) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
        GTEST_SKIP() << "CUDA device required";

    Calibration gt_cal;
    gt_cal.model = Calibration::Model::RadialTangential;
    gt_cal.width = 1920;
    gt_cal.height = 1080;
    gt_cal.fx = 1600.0;
    gt_cal.fy = 1600.0;
    gt_cal.cx = 960.0;
    gt_cal.cy = 540.0;
    gt_cal.k = {0.09, -0.13, 0.0, 0.0};
    gt_cal.source = "Automatic pinhole estimate";
    const CameraModel gt_cam = CameraModel::fromMono(gt_cal);

    Calibration init_cal = gt_cal;
    init_cal.fx = 1555.0;
    init_cal.fy = 1555.0;
    init_cal.cx = 960.0;
    init_cal.cy = 528.0;
    init_cal.k = {0.055, -0.075, 0.0, 0.0};
    const CameraModel init_cam = CameraModel::fromMono(init_cal);

    constexpr int kNumKfs = 20;
    constexpr int kNumPts = 620;
    std::mt19937 rng(20261218);
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> u_rad(1.2, 4.2);
    std::uniform_real_distribution<double> u_y(-2.8, 2.8);
    std::uniform_real_distribution<float> u_desc(0.0f, 1.0f);
    std::normal_distribution<double> px_noise_low(0.0, 0.85);
    std::normal_distribution<double> px_noise_high(0.0, 0.08);

    std::vector<Eigen::Vector3d> gt_pts;
    std::vector<std::array<uint8_t, kRootSiftDim>> pt_descs;
    gt_pts.reserve(kNumPts);
    pt_descs.reserve(kNumPts);
    for (int p = 0; p < kNumPts; ++p) {
        const double a = u_ang(rng);
        const double r = u_rad(rng);
        gt_pts.emplace_back(r * std::cos(a), u_y(rng), r * std::sin(a));
        std::array<float, kRootSiftDim> raw{};
        float n2 = 0.0f;
        for (size_t d = 0; d < kRootSiftDim; ++d) {
            raw[d] = u_desc(rng);
            n2 += raw[d] * raw[d];
        }
        const float inv = 1.0f / std::sqrt(n2);
        std::array<uint8_t, kRootSiftDim> q{};
        for (size_t d = 0; d < kRootSiftDim; ++d)
            q[d] = static_cast<uint8_t>(std::clamp(int(raw[d] * inv * float(kRootSiftQuantScale) + 0.5f), 0, 255));
        pt_descs.push_back(q);
    }

    // Closed orbital walk looking inward at the central 3D structure.
    std::vector<SE3> gt_poses;
    std::vector<SE3> bowed_poses;
    gt_poses.reserve(kNumKfs);
    bowed_poses.reserve(kNumKfs);
    for (int k = 0; k < kNumKfs; ++k) {
        const double theta = (2.0 * std::numbers::pi * double(k)) / double(kNumKfs);
        const double R_orb = 7.5;
        const Eigen::Vector3d c_gt(R_orb * std::cos(theta), 0.25 * std::sin(2.0 * theta), R_orb * std::sin(theta));
        const Eigen::Vector3d fwd = (-c_gt).normalized();
        const Eigen::Vector3d right = Eigen::Vector3d(0.0, 1.0, 0.0).cross(fwd).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();
        Eigen::Matrix3d R_wc;
        R_wc.col(0) = right;
        R_wc.col(1) = down;
        R_wc.col(2) = fwd;
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        gt_poses.emplace_back(R_cw, -(R_cw * c_gt));

        // Perturb with a systematic radial bow (~25 cm peak) + slight yaw perturbation.
        const double bow = 0.25 * std::sin(theta);
        const Eigen::Vector3d c_bow = c_gt + bow * Eigen::Vector3d(std::cos(theta), 0.0, std::sin(theta));
        const Eigen::Matrix3d R_bow =
            Eigen::AngleAxisd(0.004 * std::cos(theta), Eigen::Vector3d::UnitY()).toRotationMatrix() * R_cw;
        bowed_poses.emplace_back(R_bow, -(R_bow * c_bow));
    }

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 12.0;
    SlamEngine engine(init_cam, cfg, std::stop_token{});

    // Populate perturbed map with noisy low-res observations.
    auto& map = engine.map();
    std::vector<uint32_t> lm_ids(kNumPts, 0);
    std::vector<uint32_t> kf_ids(kNumKfs, 0);
    for (int k = 0; k < kNumKfs; ++k) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k);
        kf->timestamp = 0.5 * double(k);
        kf->pose_cw = bowed_poses[size_t(k)];
        kf->source_image_width = 3840;
        kf->source_image_height = 2160;
        kf = map.addKeyframe(kf);
        kf_ids[size_t(k)] = kf->id;
    }
    for (int p = 0; p < kNumPts; ++p) {
        std::vector<std::pair<int, Eigen::Vector2d>> vis;
        for (int k = 0; k < kNumKfs; ++k) {
            Eigen::Vector2d uv;
            if (gt_cam.projectRig(0, gt_poses[size_t(k)] * gt_pts[size_t(p)], uv, true, 16.0))
                vis.emplace_back(k, uv);
        }
        if (vis.size() < 3)
            continue;
        const auto lm = map.createLandmark(
            gt_pts[size_t(p)] + Eigen::Vector3d(0.06, -0.04, 0.05), kf_ids[size_t(vis.front().first)], {});
        lm_ids[size_t(p)] = lm->id;
        for (const auto& [k, uv_gt] : vis) {
            auto kf = map.getKeyframe(kf_ids[size_t(k)]);
            const Eigen::Vector2d uv_noisy = uv_gt + Eigen::Vector2d(px_noise_low(rng), px_noise_low(rng));
            const auto b = init_cam.unprojectSensor(0, uv_noisy);
            if (!b)
                continue;
            const uint32_t oi = uint32_t(kf->observations.size());
            Observation obs;
            obs.pixel = uv_noisy;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            obs.sensor = 0;
            kf->observations.push_back(obs);
            kf->landmark_ids.push_back(0);
            kf->descriptors.insert(kf->descriptors.end(), pt_descs[size_t(p)].begin(), pt_descs[size_t(p)].end());
            map.addObservation(kf->id, oi, lm->id);
        }
    }
    for (uint32_t kid : kf_ids)
        map.updateCovisibility(kid);
    for (int k = 0; k < kNumKfs; ++k) {
        const auto kf = map.getKeyframe(kf_ids[size_t(k)]);
        TrackedPoseRecord rec;
        rec.frame_id = kf->frame_id;
        rec.clip_id = kf->clip_id;
        rec.timestamp = kf->timestamp;
        rec.ref_kf_id = kf->id;
        rec.rel_pose_from_ref = SE3{};
        rec.cached_pose_cw = kf->pose_cw;
        rec.pose_epoch = map.warp_epoch;
        map.trajectory.push_back(rec);
        if (k + 1 < kNumKfs) {
            const auto kf_next = map.getKeyframe(kf_ids[size_t(k + 1)]);
            TrackedPoseRecord mid;
            mid.frame_id = kf->frame_id + 1000;
            mid.clip_id = kf->clip_id;
            mid.timestamp = 0.5 * (kf->timestamp + kf_next->timestamp);
            mid.ref_kf_id = kf->id;
            const Eigen::Matrix<double, 6, 1> xi = logSE3(kf_next->pose_cw * kf->pose_cw.inverse());
            mid.cached_pose_cw = expSE3(0.5 * xi) * kf->pose_cw;
            mid.rel_pose_from_ref = mid.cached_pose_cw * kf->pose_cw.inverse();
            mid.pose_epoch = map.warp_epoch;
            map.trajectory.push_back(mid);
        }
    }
    const uint64_t pre_warp_epoch = map.warp_epoch;

    auto sim3_ate = [&](const std::vector<Eigen::Vector3d>& est, const std::vector<Eigen::Vector3d>& ref) {
        const size_t n = est.size();
        Eigen::Vector3d me = Eigen::Vector3d::Zero(), mr = Eigen::Vector3d::Zero();
        for (size_t i = 0; i < n; ++i) {
            me += est[i];
            mr += ref[i];
        }
        me /= double(n);
        mr /= double(n);
        Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
        double var_e = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const Eigen::Vector3d de = est[i] - me;
            const Eigen::Vector3d dr = ref[i] - mr;
            cov += dr * de.transpose();
            var_e += de.squaredNorm();
        }
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
        if (R.determinant() < 0.0) {
            Eigen::Matrix3d U = svd.matrixU();
            U.col(2) *= -1.0;
            R = U * svd.matrixV().transpose();
        }
        const double s = (R * cov.transpose()).trace() / std::max(1e-12, var_e);
        const Eigen::Vector3d t = mr - s * (R * me);
        double sq = 0.0;
        for (size_t i = 0; i < n; ++i)
            sq += ((s * (R * est[i]) + t) - ref[i]).squaredNorm();
        return std::sqrt(sq / double(n));
    };

    std::vector<Eigen::Vector3d> gt_centers, bowed_centers;
    for (int k = 0; k < kNumKfs; ++k) {
        gt_centers.push_back(gt_poses[size_t(k)].center());
        bowed_centers.push_back(bowed_poses[size_t(k)].center());
    }
    const double init_ate = sim3_ate(bowed_centers, gt_centers);
    ASSERT_GT(init_ate, 0.10);

    // Exercise pixel-center coordinate transform from 4K (3840x2160) source space into 1920x1080 tracking space,
    // and intentionally omit 1 of 20 KFs (95% coverage) to verify excluded KFs are pose-aligned under refined intrinsics.
    constexpr int kSrcW = 3840;
    constexpr int kSrcH = 2160;
    const Calibration gt_cal_4k = gt_cal.scaled(kSrcW, kSrcH);
    const CameraModel gt_cam_4k = CameraModel::fromMono(gt_cal_4k);
    const double sx = double(gt_cal.width) / double(kSrcW);
    const double sy = double(gt_cal.height) / double(kSrcH);
    constexpr size_t kOmittedKfIdx = 10;

    bool hr_called = false;
    SlamEngine::HighResExtractFn on_extract_highres =
        [&](const std::vector<SlamEngine::HighResKeyframeRequest>& requests,
            std::vector<SlamEngine::HighResKeyframeFeatures>& out_features,
            std::chrono::steady_clock::time_point) -> bool {
        hr_called = true;
        out_features.resize(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) {
            const size_t k = size_t(std::find(kf_ids.begin(), kf_ids.end(), requests[i].kf_id) - kf_ids.begin());
            if (k >= kNumKfs || k == kOmittedKfIdx)
                continue;
            auto& dst = out_features[i];
            dst.kf_id = requests[i].kf_id;
            dst.extract_width = 3200;
            dst.extract_height = 1800;
            for (int p = 0; p < kNumPts; ++p) {
                Eigen::Vector2d uv_4k;
                if (!gt_cam_4k.projectRig(0, gt_poses[k] * gt_pts[size_t(p)], uv_4k, true, 32.0))
                    continue;
                const Eigen::Vector2d noisy_4k =
                    uv_4k + Eigen::Vector2d(px_noise_high(rng) * 2.0, px_noise_high(rng) * 2.0);
                const Eigen::Vector2d uv_trk((noisy_4k.x() + 0.5) * sx - 0.5,
                                             (noisy_4k.y() + 0.5) * sy - 0.5);
                dst.pixels.push_back(uv_trk);
                dst.sigmas.push_back(0.6f);
                dst.descriptors.insert(dst.descriptors.end(), pt_descs[size_t(p)].begin(), pt_descs[size_t(p)].end());
            }
        }
        return true;
    };

    const auto stats = engine.finish({}, {}, on_extract_highres);
    ASSERT_TRUE(hr_called);
    ASSERT_TRUE(stats.applied);
    const auto diag = engine.lastHighResRefinementDiag();
    EXPECT_TRUE(diag.ran_ba);
    EXPECT_TRUE(diag.frozen_guard_evaluated);
    EXPECT_TRUE(diag.frozen_guard_accepted);
    EXPECT_TRUE(diag.committed);
    EXPECT_EQ(diag.degraded_kfs, 0u);

    const Calibration& fin_cal = engine.camera().monoCalibration(0);
    EXPECT_NEAR(fin_cal.fx, gt_cal.fx, 6.0);
    EXPECT_NEAR(fin_cal.cy, gt_cal.cy, 4.0);
    EXPECT_NEAR(fin_cal.k[0], gt_cal.k[0], 0.012);
    EXPECT_NEAR(fin_cal.k[1], gt_cal.k[1], 0.025);

    std::vector<Eigen::Vector3d> refined_centers;
    for (int k = 0; k < kNumKfs; ++k) {
        const auto kf = map.getKeyframe(kf_ids[size_t(k)]);
        ASSERT_NE(kf, nullptr);
        refined_centers.push_back(kf->pose_cw.center());
    }
    const double post_ate = sim3_ate(refined_centers, gt_centers);
    EXPECT_LT(post_ate, init_ate * 0.25);
    EXPECT_LT(post_ate, 0.025);
    EXPECT_GE(map.numLandmarks(), 80u);
    EXPECT_GT(map.warp_epoch, pre_warp_epoch);
    ASSERT_EQ(map.trajectory.size(), size_t(2 * kNumKfs - 1));
    for (int k = 0; k < kNumKfs; ++k) {
        const auto kf = map.getKeyframe(kf_ids[size_t(k)]);
        const auto& rec = map.trajectory[size_t(2 * k)];
        EXPECT_EQ(rec.pose_epoch, map.warp_epoch);
        EXPECT_TRUE(rec.cached_pose_cw.R.isApprox(kf->pose_cw.R, 1e-9));
        EXPECT_TRUE(rec.cached_pose_cw.t.isApprox(kf->pose_cw.t, 1e-9));
    }
}

TEST(HighResMonocularRefinement, SafeFallbackExecutesStage3DOnCallbackException) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
        GTEST_SKIP() << "CUDA device required";

    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 1280;
    cal.height = 720;
    cal.fx = 900.0;
    cal.fy = 900.0;
    cal.cx = 640.0;
    cal.cy = 360.0;
    cal.source = "Automatic pinhole estimate";
    const CameraModel cam = CameraModel::fromMono(cal);

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 8.0;
    SlamEngine engine(cam, cfg, std::stop_token{});

    auto& map = engine.map();
    std::vector<uint32_t> kf_ids;
    for (int k = 0; k < 10; ++k) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k);
        kf->timestamp = 0.2 * double(k);
        const Eigen::Vector3d c(0.45 * double(k), 0.0, 0.0);
        kf->pose_cw = SE3(Eigen::Matrix3d::Identity(), -c);
        kf->source_image_width = 3840;
        kf->source_image_height = 2160;
        kf = map.addKeyframe(kf);
        kf_ids.push_back(kf->id);
    }
    std::mt19937 rng(9911);
    std::uniform_real_distribution<double> ux(-0.4, 4.4);
    std::uniform_real_distribution<double> uy(-1.2, 1.2);
    std::uniform_real_distribution<double> uz(4.0, 7.0);
    std::uniform_real_distribution<float> u_desc(0.0f, 1.0f);
    auto make_desc = [&]() {
        std::array<float, kRootSiftDim> raw{};
        float n2 = 0.0f;
        for (size_t d = 0; d < kRootSiftDim; ++d) {
            raw[d] = u_desc(rng);
            n2 += raw[d] * raw[d];
        }
        const float inv = 1.0f / std::sqrt(n2);
        std::array<uint8_t, kRootSiftDim> q{};
        for (size_t d = 0; d < kRootSiftDim; ++d)
            q[d] = static_cast<uint8_t>(std::clamp(int(raw[d] * inv * float(kRootSiftQuantScale) + 0.5f), 0, 255));
        return q;
    };

    // 70 initial landmarks observed by all KFs.
    for (int p = 0; p < 70; ++p) {
        const Eigen::Vector3d X(ux(rng), uy(rng), uz(rng));
        const auto desc = make_desc();
        const auto lm = map.createLandmark(X, kf_ids.front(), {});
        for (uint32_t kid : kf_ids) {
            auto kf = map.getKeyframe(kid);
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, kf->pose_cw * X, uv, true, 12.0))
                continue;
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            const uint32_t oi = uint32_t(kf->observations.size());
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            kf->observations.push_back(obs);
            kf->landmark_ids.push_back(0);
            kf->descriptors.insert(kf->descriptors.end(), desc.begin(), desc.end());
            map.addObservation(kid, oi, lm->id);
        }
    }
    // Add 35 unassociated multi-view observations that only Stage 3D retriangulation can turn into new landmarks
    // after Stage 3E throws (Stage 1/3B enrichSpatialCovisibility skips adjacent KFs with high covisibility).
    for (int p = 0; p < 35; ++p) {
        const Eigen::Vector3d X(ux(rng), uy(rng), uz(rng));
        const auto desc = make_desc();
        for (size_t ki : {size_t(0), size_t(4), size_t(9)}) {
            auto kf = map.getKeyframe(kf_ids[ki]);
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, kf->pose_cw * X, uv, true, 12.0))
                continue;
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            kf->observations.push_back(obs);
            kf->landmark_ids.push_back(0);
            kf->descriptors.insert(kf->descriptors.end(), desc.begin(), desc.end());
        }
    }
    for (uint32_t kid : kf_ids)
        map.updateCovisibility(kid);

    size_t lms_at_stage3e = 0;
    bool cb_invoked = false;
    SlamEngine::HighResExtractFn throwing_cb =
        [&](const std::vector<SlamEngine::HighResKeyframeRequest>&,
            std::vector<SlamEngine::HighResKeyframeFeatures>&,
            std::chrono::steady_clock::time_point) -> bool {
        cb_invoked = true;
        lms_at_stage3e = map.numLandmarks();
        throw std::runtime_error("simulated high-res extraction error");
    };

    const auto stats = engine.finish({}, {}, throwing_cb);
    EXPECT_TRUE(cb_invoked);
    EXPECT_TRUE(stats.applied);
    EXPECT_GE(map.numKeyframes(), 8u);
    // Stage 3D fallback must have run after Stage 3E threw and triangulated additional landmarks.
    EXPECT_GT(map.numLandmarks(), lms_at_stage3e);
    for (uint32_t kid : kf_ids) {
        const auto kf = map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        EXPECT_TRUE(kf->pose_cw.R.allFinite());
        EXPECT_TRUE(kf->pose_cw.t.allFinite());
    }
}

TEST(HighResMonocularRefinement, SkipsStage3EWhenSourceMatchesTrackingResolution) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 1280;
    cal.height = 720;
    cal.fx = 900.0;
    cal.fy = 900.0;
    cal.cx = 640.0;
    cal.cy = 360.0;
    cal.source = "Automatic pinhole estimate";
    const CameraModel cam = CameraModel::fromMono(cal);

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 5.0;
    SlamEngine engine(cam, cfg, std::stop_token{});

    auto& map = engine.map();
    std::vector<uint32_t> kf_ids;
    for (int k = 0; k < 10; ++k) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k);
        kf->timestamp = 0.2 * double(k);
        kf->pose_cw = SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.4 * double(k), 0.0, 0.0));
        kf->source_image_width = cal.width;
        kf->source_image_height = cal.height;
        kf = map.addKeyframe(kf);
        kf_ids.push_back(kf->id);
    }
    std::mt19937 rng(7733);
    std::uniform_real_distribution<double> ux(-0.5, 4.0);
    std::uniform_real_distribution<double> uy(-1.2, 1.2);
    std::uniform_real_distribution<double> uz(4.0, 7.0);
    for (int p = 0; p < 60; ++p) {
        const Eigen::Vector3d X(ux(rng), uy(rng), uz(rng));
        const auto lm = map.createLandmark(X, kf_ids.front(), {});
        for (uint32_t kid : kf_ids) {
            auto kf = map.getKeyframe(kid);
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, kf->pose_cw * X, uv, true, 12.0))
                continue;
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            const uint32_t oi = uint32_t(kf->observations.size());
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            kf->observations.push_back(obs);
            kf->landmark_ids.push_back(0);
            kf->descriptors.resize(kf->observations.size() * kRootSiftDim, 1);
            map.addObservation(kid, oi, lm->id);
        }
    }
    for (uint32_t kid : kf_ids)
        map.updateCovisibility(kid);

    bool cb_invoked = false;
    SlamEngine::HighResExtractFn cb =
        [&](const std::vector<SlamEngine::HighResKeyframeRequest>&,
            std::vector<SlamEngine::HighResKeyframeFeatures>&,
            std::chrono::steady_clock::time_point) -> bool {
        cb_invoked = true;
        return false;
    };

    const auto stats = engine.finish({}, {}, cb);
    EXPECT_FALSE(cb_invoked);
    EXPECT_TRUE(stats.applied);
}

TEST(HighResMonocularRefinement, RejectsDegradingCandidateAndLeavesMapUntouched) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
        GTEST_SKIP() << "CUDA device required";

    Calibration cal;
    cal.model = Calibration::Model::RadialTangential;
    cal.width = 1920;
    cal.height = 1080;
    cal.fx = 1600.0;
    cal.fy = 1600.0;
    cal.cx = 960.0;
    cal.cy = 540.0;
    cal.k = {0.0, 0.0, 0.0, 0.0};
    cal.source = "Automatic pinhole estimate";
    const CameraModel cam = CameraModel::fromMono(cal);

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 10.0;
    SlamEngine engine(cam, cfg, std::stop_token{});

    auto& map = engine.map();
    constexpr int kNumKfs = 12;
    constexpr int kNumPts = 140;
    std::vector<uint32_t> kf_ids;
    std::vector<SE3> true_poses;
    for (int k = 0; k < kNumKfs; ++k) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k);
        kf->timestamp = 0.25 * double(k);
        const double ang = -0.35 + 0.07 * double(k);
        const Eigen::Vector3d c(3.2 * std::sin(ang), 0.1 * std::cos(2.0 * ang), -3.2 * std::cos(ang));
        const Eigen::Vector3d fwd = (-c).normalized();
        const Eigen::Vector3d right = Eigen::Vector3d(0.0, 1.0, 0.0).cross(fwd).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();
        Eigen::Matrix3d R_wc;
        R_wc.col(0) = right;
        R_wc.col(1) = down;
        R_wc.col(2) = fwd;
        kf->pose_cw = SE3(R_wc.transpose(), -(R_wc.transpose() * c));
        kf->source_image_width = 3840;
        kf->source_image_height = 2160;
        kf = map.addKeyframe(kf);
        kf_ids.push_back(kf->id);
        true_poses.push_back(kf->pose_cw);
    }

    std::mt19937 rng(4242);
    std::uniform_real_distribution<double> u_xyz(-1.2, 1.2);
    std::uniform_real_distribution<float> u_desc(0.0f, 1.0f);
    std::vector<Eigen::Vector3d> pts;
    std::vector<std::array<uint8_t, kRootSiftDim>> descs;
    for (int p = 0; p < kNumPts; ++p) {
        pts.emplace_back(u_xyz(rng), u_xyz(rng), u_xyz(rng));
        std::array<float, kRootSiftDim> raw{};
        float n2 = 0.0f;
        for (size_t d = 0; d < kRootSiftDim; ++d) {
            raw[d] = u_desc(rng);
            n2 += raw[d] * raw[d];
        }
        const float inv = 1.0f / std::sqrt(n2);
        std::array<uint8_t, kRootSiftDim> q{};
        for (size_t d = 0; d < kRootSiftDim; ++d)
            q[d] = static_cast<uint8_t>(std::clamp(int(raw[d] * inv * float(kRootSiftQuantScale) + 0.5f), 0, 255));
        descs.push_back(q);
    }

    for (int p = 0; p < kNumPts; ++p) {
        std::vector<std::pair<int, Eigen::Vector2d>> vis;
        for (int k = 0; k < kNumKfs; ++k) {
            Eigen::Vector2d uv;
            if (cam.projectRig(0, true_poses[size_t(k)] * pts[size_t(p)], uv, true, 12.0))
                vis.emplace_back(k, uv);
        }
        if (vis.size() < 3)
            continue;
        const auto lm = map.createLandmark(pts[size_t(p)], kf_ids[size_t(vis.front().first)], {});
        for (const auto& [k, uv] : vis) {
            auto kf = map.getKeyframe(kf_ids[size_t(k)]);
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            const uint32_t oi = uint32_t(kf->observations.size());
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            kf->observations.push_back(obs);
            kf->landmark_ids.push_back(0);
            kf->descriptors.insert(kf->descriptors.end(), descs[size_t(p)].begin(), descs[size_t(p)].end());
            map.addObservation(kf->id, oi, lm->id);
        }
    }
    for (uint32_t kid : kf_ids)
        map.updateCovisibility(kid);

    // Build an internally consistent high-res scene with a strongly shifted focal length & distortion
    // (small enough that Pass 1 track matching and HR BA converge to ~0 px on the bogus HR tracks,
    // yet incompatible with the frozen original tracking observations).
    Calibration bogus_cal = cal;
    bogus_cal.fx = 1880.0;
    bogus_cal.fy = 1880.0;
    bogus_cal.cx = 985.0;
    bogus_cal.cy = 515.0;
    bogus_cal.k = {0.20, -0.25, 0.0, 0.0};
    const CameraModel bogus_cam = CameraModel::fromMono(bogus_cal);

    std::unordered_map<uint32_t, SE3> pre_hr_poses;
    std::unordered_map<uint32_t, Eigen::Vector3d> pre_hr_lms;
    Calibration pre_hr_cal;
    bool cb_invoked = false;

    SlamEngine::HighResExtractFn degrading_cb =
        [&](const std::vector<SlamEngine::HighResKeyframeRequest>& requests,
            std::vector<SlamEngine::HighResKeyframeFeatures>& out_features,
            std::chrono::steady_clock::time_point) -> bool {
        cb_invoked = true;
        pre_hr_cal = engine.camera().monoCalibration(0);
        for (uint32_t kid : kf_ids)
            pre_hr_poses[kid] = map.getKeyframe(kid)->pose_cw;
        for (const auto& [lm_id, lm] : map.landmarks) {
            if (lm && !lm->erased)
                pre_hr_lms[lm_id] = lm->position;
        }
        out_features.resize(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) {
            const size_t k = size_t(std::find(kf_ids.begin(), kf_ids.end(), requests[i].kf_id) - kf_ids.begin());
            if (k >= kNumKfs)
                continue;
            auto& dst = out_features[i];
            dst.kf_id = requests[i].kf_id;
            dst.extract_width = 3200;
            dst.extract_height = 1800;
            // Construct internally consistent bogus observations matching a shifted focal length & scaled depth
            // so HR tracks pass Pass 1 verification and converge in HR BA, exercising the frozen-support guard.
            const Eigen::Vector3d c_true = true_poses[k].center();
            const SE3 bogus_pose(true_poses[k].R, -(true_poses[k].R * (c_true * 1.18)));
            for (int p = 0; p < kNumPts; ++p) {
                Eigen::Vector2d uv;
                if (!bogus_cam.projectRig(0, bogus_pose * pts[size_t(p)], uv, true, 12.0))
                    continue;
                dst.pixels.push_back(uv);
                dst.sigmas.push_back(0.6f);
                dst.descriptors.insert(dst.descriptors.end(), descs[size_t(p)].begin(), descs[size_t(p)].end());
            }
        }
        return true;
    };

    const auto stats = engine.finish({}, {}, degrading_cb);
    EXPECT_TRUE(cb_invoked);
    EXPECT_TRUE(stats.applied);

    // Frozen-support guard must reject the degrading Stage 3E candidate and preserve pre-Stage-3E calibration,
    // keyframe poses, and landmarks without partial mutation.
    const Calibration& post_cal = engine.camera().monoCalibration(0);
    EXPECT_DOUBLE_EQ(post_cal.fx, pre_hr_cal.fx);
    EXPECT_DOUBLE_EQ(post_cal.fy, pre_hr_cal.fy);
    EXPECT_DOUBLE_EQ(post_cal.cx, pre_hr_cal.cx);
    EXPECT_DOUBLE_EQ(post_cal.cy, pre_hr_cal.cy);
    EXPECT_EQ(map.numLandmarks(), pre_hr_lms.size());
    for (const auto& [kid, pre_pose] : pre_hr_poses) {
        const auto kf = map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        EXPECT_TRUE(kf->pose_cw.R.isApprox(pre_pose.R, 1e-12));
        EXPECT_TRUE(kf->pose_cw.t.isApprox(pre_pose.t, 1e-12));
    }
    for (const auto& [lm_id, pre_pos] : pre_hr_lms) {
        const auto lm = map.getLandmark(lm_id);
        ASSERT_NE(lm, nullptr);
        EXPECT_TRUE(lm->position.isApprox(pre_pos, 1e-12));
    }
}

TEST(HighResMonocularRefinement, CancellationDuringStage3ELeavesMapUntouched) {
    Calibration cal;
    cal.model = Calibration::Model::Pinhole;
    cal.width = 1280;
    cal.height = 720;
    cal.fx = 900.0;
    cal.fy = 900.0;
    cal.cx = 640.0;
    cal.cy = 360.0;
    cal.source = "Automatic pinhole estimate";
    const CameraModel cam = CameraModel::fromMono(cal);

    std::stop_source stop_src;
    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 8.0;
    SlamEngine engine(cam, cfg, stop_src.get_token());

    auto& map = engine.map();
    std::vector<uint32_t> kf_ids;
    for (int k = 0; k < 10; ++k) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k);
        kf->timestamp = 0.2 * double(k);
        kf->pose_cw = SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.4 * double(k), 0.0, 0.0));
        kf->source_image_width = 3840;
        kf->source_image_height = 2160;
        kf = map.addKeyframe(kf);
        kf_ids.push_back(kf->id);
    }
    std::mt19937 rng(5151);
    std::uniform_real_distribution<double> ux(-0.4, 4.0);
    std::uniform_real_distribution<double> uy(-1.0, 1.0);
    std::uniform_real_distribution<double> uz(4.0, 6.5);
    for (int p = 0; p < 70; ++p) {
        const Eigen::Vector3d X(ux(rng), uy(rng), uz(rng));
        std::vector<std::pair<uint32_t, Eigen::Vector2d>> vis;
        for (uint32_t kid : kf_ids) {
            Eigen::Vector2d uv;
            if (cam.projectRig(0, map.getKeyframe(kid)->pose_cw * X, uv, true, 12.0))
                vis.emplace_back(kid, uv);
        }
        if (vis.size() < 3)
            continue;
        const auto lm = map.createLandmark(X, vis.front().first, {});
        for (const auto& [kid, uv] : vis) {
            auto kf = map.getKeyframe(kid);
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            const uint32_t oi = uint32_t(kf->observations.size());
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            kf->observations.push_back(obs);
            kf->landmark_ids.push_back(0);
            kf->descriptors.resize(kf->observations.size() * kRootSiftDim, 1);
            map.addObservation(kid, oi, lm->id);
        }
    }
    for (uint32_t kid : kf_ids)
        map.updateCovisibility(kid);

    std::unordered_map<uint32_t, SE3> pre_hr_poses;
    Calibration pre_hr_cal;
    size_t pre_hr_lm_count = 0;
    bool cb_invoked = false;
    SlamEngine::HighResExtractFn cancel_cb =
        [&](const std::vector<SlamEngine::HighResKeyframeRequest>&,
            std::vector<SlamEngine::HighResKeyframeFeatures>&,
            std::chrono::steady_clock::time_point) -> bool {
        cb_invoked = true;
        pre_hr_cal = engine.camera().monoCalibration(0);
        pre_hr_lm_count = map.numLandmarks();
        for (uint32_t kid : kf_ids)
            pre_hr_poses[kid] = map.getKeyframe(kid)->pose_cw;
        stop_src.request_stop();
        return true;
    };

    (void)engine.finish({}, {}, cancel_cb);
    EXPECT_TRUE(cb_invoked);
    EXPECT_EQ(map.numLandmarks(), pre_hr_lm_count);
    EXPECT_DOUBLE_EQ(engine.camera().monoCalibration(0).fx, pre_hr_cal.fx);
    for (const auto& [kid, pre_pose] : pre_hr_poses) {
        const auto kf = map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        EXPECT_TRUE(kf->pose_cw.R.isApprox(pre_pose.R, 1e-12));
        EXPECT_TRUE(kf->pose_cw.t.isApprox(pre_pose.t, 1e-12));
    }
}

static void checkLocalizedHighResFailure(const bool disconnected) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
        GTEST_SKIP() << "CUDA device required";

    // A shifted view in a fully supported arc must trip the frozen-support guard.
    // In a weak independent group it should instead keep its tracking alignment.
    Calibration cal;
    cal.model = Calibration::Model::RadialTangential;
    cal.width = 1920;
    cal.height = 1080;
    cal.fx = 1600.0;
    cal.fy = 1600.0;
    cal.cx = 960.0;
    cal.cy = 540.0;
    cal.k = {0.0, 0.0, 0.0, 0.0};
    cal.source = "Automatic pinhole estimate";
    const CameraModel cam = CameraModel::fromMono(cal);

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 12.0;
    SlamEngine engine(cam, cfg, std::stop_token{});

    auto& map = engine.map();
    constexpr int kNumKfs = 30;
    constexpr int kNumPts = 180;
    std::vector<uint32_t> kf_ids;
    std::vector<SE3> true_poses;
    for (int k = 0; k < kNumKfs; ++k) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k);
        kf->timestamp = 0.2 * double(k);
        const double ang = -0.45 + 0.03 * double(k);
        const Eigen::Vector3d c(4.0 * std::sin(ang), 0.1 * std::cos(2.0 * ang), -4.0 * std::cos(ang));
        const Eigen::Vector3d fwd = (-c).normalized();
        const Eigen::Vector3d right = Eigen::Vector3d(0.0, 1.0, 0.0).cross(fwd).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();
        Eigen::Matrix3d R_wc;
        R_wc.col(0) = right;
        R_wc.col(1) = down;
        R_wc.col(2) = fwd;
        kf->pose_cw = SE3(R_wc.transpose(), -(R_wc.transpose() * c));
        kf->source_image_width = 3840;
        kf->source_image_height = 2160;
        kf = map.addKeyframe(kf);
        kf_ids.push_back(kf->id);
        true_poses.push_back(kf->pose_cw);
    }

    std::mt19937 rng(7373);
    std::uniform_real_distribution<double> u_xyz(-1.3, 1.3);
    std::uniform_real_distribution<float> u_desc(0.0f, 1.0f);
    std::normal_distribution<double> trk_noise(0.0, 0.25);
    std::vector<Eigen::Vector3d> pts;
    std::vector<std::array<uint8_t, kRootSiftDim>> descs;
    for (int p = 0; p < kNumPts; ++p) {
        pts.emplace_back(u_xyz(rng), u_xyz(rng), u_xyz(rng));
        std::array<float, kRootSiftDim> raw{};
        float n2 = 0.0f;
        for (size_t d = 0; d < kRootSiftDim; ++d) {
            raw[d] = u_desc(rng);
            n2 += raw[d] * raw[d];
        }
        const float inv = 1.0f / std::sqrt(n2);
        std::array<uint8_t, kRootSiftDim> q{};
        for (size_t d = 0; d < kRootSiftDim; ++d)
            q[d] = static_cast<uint8_t>(std::clamp(int(raw[d] * inv * float(kRootSiftQuantScale) + 0.5f), 0, 255));
        descs.push_back(q);
    }

    for (int p = 0; p < kNumPts; ++p) {
        std::vector<std::pair<int, Eigen::Vector2d>> vis;
        for (int k = 0; k < kNumKfs; ++k) {
            Eigen::Vector2d uv;
            if (cam.projectRig(0, true_poses[size_t(k)] * pts[size_t(p)], uv, true, 16.0))
                vis.emplace_back(k, uv);
        }
        if (vis.size() < 4)
            continue;
        const auto lm = map.createLandmark(pts[size_t(p)], kf_ids[size_t(vis.front().first)], {});
        for (const auto& [k, uv] : vis) {
            auto kf = map.getKeyframe(kf_ids[size_t(k)]);
            const Eigen::Vector2d uv_obs = uv + Eigen::Vector2d(trk_noise(rng), trk_noise(rng));
            const auto b = cam.unprojectSensor(0, uv_obs);
            if (!b)
                continue;
            const uint32_t oi = uint32_t(kf->observations.size());
            Observation obs;
            obs.pixel = uv_obs;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            kf->observations.push_back(obs);
            kf->landmark_ids.push_back(0);
            kf->descriptors.insert(kf->descriptors.end(), descs[size_t(p)].begin(), descs[size_t(p)].end());
            map.addObservation(kf->id, oi, lm->id);
        }
    }
    for (uint32_t kid : kf_ids)
        map.updateCovisibility(kid);

    std::unordered_map<uint32_t, SE3> pre_hr_poses;
    std::unordered_map<uint32_t, Eigen::Vector3d> pre_hr_lms;
    Calibration pre_hr_cal;
    bool cb_invoked = false;
    constexpr size_t kCorruptedKfIdx = 15;
    constexpr size_t kSupportedKfIdx = 8;
    const auto island = makeDistinctDescriptors(kNumPts, 443);
    const auto unmatched = makeDistinctDescriptors(kNumPts, 444);

    SlamEngine::HighResExtractFn localized_bad_cb =
        [&](const std::vector<SlamEngine::HighResKeyframeRequest>& requests,
            std::vector<SlamEngine::HighResKeyframeFeatures>& out_features,
            std::chrono::steady_clock::time_point) -> bool {
        cb_invoked = true;
        pre_hr_cal = engine.camera().monoCalibration(0);
        for (uint32_t kid : kf_ids)
            pre_hr_poses[kid] = map.getKeyframe(kid)->pose_cw;
        for (const auto& [lm_id, lm] : map.landmarks) {
            if (lm && !lm->erased)
                pre_hr_lms[lm_id] = lm->position;
        }
        // The shifted high-res observations are internally consistent but disagree with tracking.
        SE3 shifted_pose = pre_hr_poses[kf_ids[kCorruptedKfIdx]];
        shifted_pose.t.x() += 0.012; // ~4.8 px shift at Z=4m, f=1600 -> within Pass 1 gate, > 3 px frozen error
        const CameraModel pre_cam_model = engine.camera();
        out_features.resize(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) {
            const size_t k = size_t(std::find(kf_ids.begin(), kf_ids.end(), requests[i].kf_id) - kf_ids.begin());
            if (k >= kNumKfs)
                continue;
            auto& dst = out_features[i];
            dst.kf_id = requests[i].kf_id;
            dst.extract_width = 3200;
            dst.extract_height = 1800;
            SE3 pose_use = (k == kCorruptedKfIdx) ? shifted_pose : pre_hr_poses[kf_ids[k]];
            if (disconnected && k == kSupportedKfIdx)
                pose_use.t.y() += 0.002;
            for (const auto& [lm_id, lm_pos] : pre_hr_lms) {
                (void)lm_id;
                Eigen::Vector2d uv;
                if (!pre_cam_model.projectRig(0, pose_use * lm_pos, uv, true, 16.0))
                    continue;
                // Find matching descriptor index by matching nearest original point.
                size_t best_p = 0;
                double best_d2 = 1e18;
                for (size_t p = 0; p < pts.size(); ++p) {
                    const double d2 = (pts[p] - lm_pos).squaredNorm();
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_p = p;
                    }
                }
                dst.pixels.push_back(uv);
                dst.sigmas.push_back(0.6f);
                // A separate descriptor set disconnects five views in the high-res solve.
                // One of them shares too few features, although overall coverage is high.
                if (disconnected && k >= 13 && k <= 17) {
                    const auto& d = k == 17 && dst.pixels.size() > 19 ? unmatched[best_p] : island[best_p];
                    dst.descriptors.insert(dst.descriptors.end(), d.begin(), d.end());
                } else {
                    dst.descriptors.insert(dst.descriptors.end(), descs[best_p].begin(), descs[best_p].end());
                }
            }
        }
        return true;
    };

    const auto stats = engine.finish({}, {}, localized_bad_cb);
    EXPECT_TRUE(cb_invoked);
    EXPECT_TRUE(stats.applied);

    // Both cases must reach the frozen-support guard after high-res BA.
    const auto diag = engine.lastHighResRefinementDiag();
    EXPECT_TRUE(diag.ran_ba);
    EXPECT_TRUE(diag.frozen_guard_evaluated);
    if (disconnected) {
        EXPECT_TRUE(diag.frozen_guard_accepted);
        ASSERT_TRUE(diag.committed);
        for (size_t k = 13; k <= 17; ++k) {
            const auto id = kf_ids[k];
            const auto kf = map.getKeyframe(id);
            ASSERT_NE(kf, nullptr);
            EXPECT_LT((kf->pose_cw.center() - pre_hr_poses.at(id).center()).norm(), 0.003);
        }
        // The independent, well-supported part still follows its high-res observations.
        const auto id = kf_ids[kSupportedKfIdx];
        const auto kf = map.getKeyframe(id);
        ASSERT_NE(kf, nullptr);
        EXPECT_NEAR(kf->pose_cw.t.y() - pre_hr_poses.at(id).t.y(), 0.002, 0.001);
        return;
    }
    EXPECT_FALSE(diag.frozen_guard_accepted);
    EXPECT_FALSE(diag.committed);
    EXPECT_GE(diag.degraded_kfs, 1u);
    EXPECT_GT(diag.post_high3_frac - diag.pre_high3_frac, 0.028);

    // Localized 3.3% >=3px degradation on KF 15 must be rejected, leaving KF 15's pose & calibration untouched.
    const Calibration& post_cal = engine.camera().monoCalibration(0);
    EXPECT_DOUBLE_EQ(post_cal.fx, pre_hr_cal.fx);
    EXPECT_DOUBLE_EQ(post_cal.cy, pre_hr_cal.cy);
    const auto kf15 = map.getKeyframe(kf_ids[kCorruptedKfIdx]);
    ASSERT_NE(kf15, nullptr);
    EXPECT_TRUE(kf15->pose_cw.R.isApprox(pre_hr_poses[kf_ids[kCorruptedKfIdx]].R, 1e-12));
    EXPECT_TRUE(kf15->pose_cw.t.isApprox(pre_hr_poses[kf_ids[kCorruptedKfIdx]].t, 1e-12));
}

TEST(HighResMonocularRefinement, RejectsLocalizedThreePercentFailureOnFrozenSupport) {
    checkLocalizedHighResFailure(false);
}

TEST(HighResMonocularRefinement, RealignsUndercoveredComponentWithoutDiscardingHighResResult) {
    checkLocalizedHighResFailure(true);
}

TEST(HighResMonocularRefinement, CancellationAfterExtractionBeforeCommitLeavesMapUntouched) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
        GTEST_SKIP() << "CUDA device required";

    Calibration cal;
    cal.model = Calibration::Model::RadialTangential;
    cal.width = 1920;
    cal.height = 1080;
    cal.fx = 1600.0;
    cal.fy = 1600.0;
    cal.cx = 960.0;
    cal.cy = 540.0;
    cal.k = {0.04, -0.05, 0.0, 0.0};
    cal.source = "Automatic pinhole estimate";
    const CameraModel cam = CameraModel::fromMono(cal);

    std::stop_source stop_src;
    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    cfg.final_global_ba_budget_seconds = 12.0;
    SlamEngine engine(cam, cfg, stop_src.get_token());

    auto& map = engine.map();
    constexpr int kNumKfs = 20;
    constexpr int kNumPts = 360;
    std::vector<uint32_t> kf_ids;
    std::vector<SE3> true_poses;
    for (int k = 0; k < kNumKfs; ++k) {
        auto kf = std::make_shared<Keyframe>();
        kf->frame_id = uint64_t(k);
        kf->timestamp = 0.25 * double(k);
        const double theta = (2.0 * std::numbers::pi * double(k)) / double(kNumKfs);
        const Eigen::Vector3d c(6.5 * std::cos(theta), 0.2 * std::sin(2.0 * theta), 6.5 * std::sin(theta));
        const Eigen::Vector3d fwd = (-c).normalized();
        const Eigen::Vector3d right = Eigen::Vector3d(0.0, 1.0, 0.0).cross(fwd).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();
        Eigen::Matrix3d R_wc;
        R_wc.col(0) = right;
        R_wc.col(1) = down;
        R_wc.col(2) = fwd;
        kf->pose_cw = SE3(R_wc.transpose(), -(R_wc.transpose() * c));
        kf->source_image_width = 3840;
        kf->source_image_height = 2160;
        kf = map.addKeyframe(kf);
        kf_ids.push_back(kf->id);
        true_poses.push_back(kf->pose_cw);
    }

    std::mt19937 rng(8181);
    std::uniform_real_distribution<double> u_ang(0.0, 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> u_rad(1.0, 3.5);
    std::uniform_real_distribution<double> u_y(-2.0, 2.0);
    std::uniform_real_distribution<float> u_desc(0.0f, 1.0f);
    std::vector<Eigen::Vector3d> pts;
    std::vector<std::array<uint8_t, kRootSiftDim>> descs;
    for (int p = 0; p < kNumPts; ++p) {
        const double a = u_ang(rng);
        const double r = u_rad(rng);
        pts.emplace_back(r * std::cos(a), u_y(rng), r * std::sin(a));
        std::array<float, kRootSiftDim> raw{};
        float n2 = 0.0f;
        for (size_t d = 0; d < kRootSiftDim; ++d) {
            raw[d] = u_desc(rng);
            n2 += raw[d] * raw[d];
        }
        const float inv = 1.0f / std::sqrt(n2);
        std::array<uint8_t, kRootSiftDim> q{};
        for (size_t d = 0; d < kRootSiftDim; ++d)
            q[d] = static_cast<uint8_t>(std::clamp(int(raw[d] * inv * float(kRootSiftQuantScale) + 0.5f), 0, 255));
        descs.push_back(q);
    }
    for (int p = 0; p < kNumPts; ++p) {
        std::vector<std::pair<int, Eigen::Vector2d>> vis;
        for (int k = 0; k < kNumKfs; ++k) {
            Eigen::Vector2d uv;
            if (cam.projectRig(0, true_poses[size_t(k)] * pts[size_t(p)], uv, true, 16.0))
                vis.emplace_back(k, uv);
        }
        if (vis.size() < 3)
            continue;
        const auto lm = map.createLandmark(pts[size_t(p)], kf_ids[size_t(vis.front().first)], {});
        for (const auto& [k, uv] : vis) {
            auto kf = map.getKeyframe(kf_ids[size_t(k)]);
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            const uint32_t oi = uint32_t(kf->observations.size());
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.sigma_px = 1.0f;
            kf->observations.push_back(obs);
            kf->landmark_ids.push_back(0);
            kf->descriptors.insert(kf->descriptors.end(), descs[size_t(p)].begin(), descs[size_t(p)].end());
            map.addObservation(kf->id, oi, lm->id);
        }
    }
    for (uint32_t kid : kf_ids)
        map.updateCovisibility(kid);

    std::unordered_map<uint32_t, SE3> pre_hr_poses;
    std::unordered_map<uint32_t, Eigen::Vector3d> pre_hr_lms;
    Calibration pre_hr_cal;
    bool cb_invoked = false;
    bool hook_invoked = false;

    SlamEngine::HighResExtractFn post_extract_cancel_cb =
        [&](const std::vector<SlamEngine::HighResKeyframeRequest>& requests,
            std::vector<SlamEngine::HighResKeyframeFeatures>& out_features,
            std::chrono::steady_clock::time_point) -> bool {
        cb_invoked = true;
        pre_hr_cal = engine.camera().monoCalibration(0);
        for (uint32_t kid : kf_ids)
            pre_hr_poses[kid] = map.getKeyframe(kid)->pose_cw;
        for (const auto& [lm_id, lm] : map.landmarks) {
            if (lm && !lm->erased)
                pre_hr_lms[lm_id] = lm->position;
        }
        // Return valid high-res features so extraction, matching, BA, guard evaluation, and
        // commit preparation all complete before deterministic cancellation right before commit.
        out_features.resize(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) {
            const size_t k = size_t(std::find(kf_ids.begin(), kf_ids.end(), requests[i].kf_id) - kf_ids.begin());
            if (k >= kNumKfs)
                continue;
            auto& dst = out_features[i];
            dst.kf_id = requests[i].kf_id;
            dst.extract_width = 3200;
            dst.extract_height = 1800;
            for (int p = 0; p < kNumPts; ++p) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(0, true_poses[k] * pts[size_t(p)], uv, true, 16.0))
                    continue;
                dst.pixels.push_back(uv);
                dst.sigmas.push_back(0.6f);
                dst.descriptors.insert(dst.descriptors.end(), descs[size_t(p)].begin(), descs[size_t(p)].end());
            }
        }
        return true;
    };

    engine.setHighResBeforeCommitHookForTest([&]() {
        hook_invoked = true;
        stop_src.request_stop();
    });

    (void)engine.finish({}, {}, post_extract_cancel_cb);

    EXPECT_TRUE(cb_invoked);
    EXPECT_TRUE(hook_invoked);
    EXPECT_TRUE(stop_src.stop_requested());
    const auto diag = engine.lastHighResRefinementDiag();
    EXPECT_TRUE(diag.ran_ba);
    EXPECT_TRUE(diag.frozen_guard_evaluated);
    EXPECT_TRUE(diag.frozen_guard_accepted);
    EXPECT_FALSE(diag.committed);
    EXPECT_EQ(map.numLandmarks(), pre_hr_lms.size());
    EXPECT_DOUBLE_EQ(engine.camera().monoCalibration(0).fx, pre_hr_cal.fx);
    for (const auto& [kid, pre_pose] : pre_hr_poses) {
        const auto kf = map.getKeyframe(kid);
        ASSERT_NE(kf, nullptr);
        EXPECT_TRUE(kf->pose_cw.R.isApprox(pre_pose.R, 1e-12));
        EXPECT_TRUE(kf->pose_cw.t.isApprox(pre_pose.t, 1e-12));
    }
    for (const auto& [lm_id, pre_pos] : pre_hr_lms) {
        const auto lm = map.getLandmark(lm_id);
        ASSERT_NE(lm, nullptr);
        EXPECT_TRUE(lm->position.isApprox(pre_pos, 1e-12));
    }
}

TEST(DepthFusionConsolidation, ValidatedDepthCorrectionAcceptsWithFarAerialHorizon) {
    using namespace lfs::slam;
    constexpr int kW = 256, kH = 256;
    constexpr float kF = 180.f, kCx = 128.f, kCy = 128.f;
    const size_t pixels = size_t(kW) * size_t(kH);

    // Oblique aerial view: top strip is distant horizon at 25x ground depth (which previously
    // shrunk q to ~0 via z_max), while the ground below has inverse-depth shift warp.
    std::vector<float> seed(pixels, 0.f);
    std::vector<float> depth(pixels, 0.f);
    std::vector<float> conf(pixels, 0.f);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const size_t idx = size_t(y) * size_t(kW) + size_t(x);
            if (y < 24) {
                seed[idx] = 80.0f;
                depth[idx] = 80.0f;
                conf[idx] = 0.0f;
                continue;
            }
            const double inv_true = 0.25 + 0.16 * (double(y) / kH) + 0.04 * (double(x) / kW);
            const double z_true = 1.0 / inv_true;
            const double inv_seed = (inv_true - 0.035) / 0.88;
            const double z_seed = 1.0 / inv_seed;
            seed[idx] = float(z_seed);
            const bool is_mvs = (x % 4 == 0 && y % 4 == 0);
            conf[idx] = is_mvs ? 1.0f : 0.0f;
            depth[idx] = float(is_mvs ? z_true : z_seed);
        }
    }

    const auto depth_tensor = lfs::core::Tensor::from_vector(depth, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    const auto normal_tensor = lfs::core::Tensor::zeros({size_t(kH), size_t(kW), 3}, lfs::core::Device::CPU);
    DepthFusionInput input;
    input.width = kW;
    input.height = kH;
    input.fx = kF;
    input.fy = kF;
    input.cx = kCx;
    input.cy = kCy;
    input.monocular = true;
    input.confidence = lfs::core::Tensor::from_vector(conf, {size_t(kH), size_t(kW)}, lfs::core::Device::CPU);
    input.materialize_depth_normal = [depth_tensor, normal_tensor] {
        return std::pair{depth_tensor, normal_tensor};
    };

    CameraSample cam;
    const auto report = applyValidatedLearnedDepthCorrection(input, cam, seed, /*refresh_mvs_normals_when_rejected=*/false);
    EXPECT_TRUE(report.accepted);
    EXPECT_LT(report.val_error_after, 0.015);
    EXPECT_GT(std::abs(report.inv_depth_shift), 0.01);
}

TEST(SlamNativeEngine, DotUint8x128SimdMatchesScalar) {
    using namespace lfs::slam;
    std::array<uint8_t, kRootSiftDim + 7> buf_a{};
    std::array<uint8_t, kRootSiftDim + 7> buf_b{};

    // All zeros and all 255s (maximum possible sum = 128 * 255 * 255 = 8,323,200).
    EXPECT_EQ(dotUint8x128(buf_a.data(), buf_b.data()), 0);
    buf_a.fill(255u);
    buf_b.fill(255u);
    EXPECT_EQ(dotUint8x128(buf_a.data(), buf_b.data()), 128 * 255 * 255);
    EXPECT_EQ(dotUint8x128(buf_a.data() + 1, buf_b.data() + 3), 128 * 255 * 255);

    // Deterministic pseudo-random vectors at misaligned byte offsets.
    uint32_t state = 0x12345678u;
    auto next_u8 = [&]() -> uint8_t {
        state = state * 1664525u + 1013904223u;
        return static_cast<uint8_t>(state >> 24);
    };
    for (int trial = 0; trial < 200; ++trial) {
        for (auto& v : buf_a)
            v = next_u8();
        for (auto& v : buf_b)
            v = next_u8();
        const size_t off_a = static_cast<size_t>(trial % 7);
        const size_t off_b = static_cast<size_t>((trial * 3) % 7);
        const int32_t simd = dotUint8x128(buf_a.data() + off_a, buf_b.data() + off_b);
        const int32_t scalar = dotUint8x128Scalar(buf_a.data() + off_a, buf_b.data() + off_b);
        EXPECT_EQ(simd, scalar) << "trial=" << trial;
    }

    // Default Session::Options decouples wall-clock causal replay from deterministic mapping.
    const lfs::slam::Options defaults;
    EXPECT_FALSE(defaults.realtime);
    EXPECT_FALSE(defaults.deterministic_ordered_mapping);
}

TEST(SlamCudaKltSe2, SubpixelTranslationRotationExposureAndOcclusionChecks) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required";

    using namespace lfs::slam::cuda;
    constexpr int kW = 640, kH = 480;
    auto eval_texture = [](double x, double y) -> double {
        // Multi-frequency rich 2D synthetic texture bounded in [24, 196] so 1.25x gain stays unsaturated.
        const double v = 110.0 +
                         32.0 * std::sin(0.21 * x + 0.09 * y) * std::cos(0.17 * y - 0.07 * x) +
                         24.0 * std::cos(0.37 * x - 0.29 * y) +
                         18.0 * std::sin(0.13 * x + 0.43 * y) +
                         12.0 * std::cos(0.05 * x) * std::sin(0.06 * y);
        return std::clamp(v, 24.0, 196.0);
    };

    // Build source image and exact SE(2)-warped target image with 1.25x gain change:
    // Forward warp of a point p around image center c = (320, 240):
    //   p_curr = c + R(theta) * (p_prev - c) + (dx, dy)
    // So curr(q) = gain * prev(c + R(-theta) * (q - c - t)).
    constexpr double kCx = 320.0, kCy = 240.0;
    constexpr double kDx = 11.35, kDy = -7.65;
    constexpr double kTheta = 6.5 * std::numbers::pi / 180.0;
    const double cos_t = std::cos(kTheta);
    const double sin_t = std::sin(kTheta);

    std::vector<uint8_t> prev_u8(size_t(kW) * size_t(kH));
    std::vector<uint8_t> curr_u8(size_t(kW) * size_t(kH));
    std::vector<uint8_t> curr_occ_u8(size_t(kW) * size_t(kH));
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const size_t idx = size_t(y) * size_t(kW) + size_t(x);
            prev_u8[idx] = static_cast<uint8_t>(std::lround(eval_texture(double(x), double(y))));
            const double ux = double(x) - kCx - kDx;
            const double uy = double(y) - kCy - kDy;
            const double sx = kCx + cos_t * ux + sin_t * uy;
            const double sy = kCy - sin_t * ux + cos_t * uy;
            const double warped_val = std::clamp(1.25 * eval_texture(sx, sy), 12.0, 250.0);
            curr_u8[idx] = static_cast<uint8_t>(std::lround(warped_val));
            // Occlude right half with flat constant gray to verify backward/det rejection.
            curr_occ_u8[idx] = (x >= kW / 2) ? uint8_t(120) : curr_u8[idx];
        }
    }

    auto make_u8_tensor = [&](const std::vector<uint8_t>& buf) {
        auto t = lfs::core::Tensor::empty({size_t(kH), size_t(kW)}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        std::memcpy(t.ptr<uint8_t>(), buf.data(), buf.size());
        return t;
    };
    auto prev_t = make_u8_tensor(prev_u8);
    auto curr_t = make_u8_tensor(curr_u8);
    auto occ_t = make_u8_tensor(curr_occ_u8);

    KltSe2Workspace ws;
    GrayPyramidU8 prev_pyr, curr_pyr, occ_pyr;
    buildGrayPyramidU8(prev_t, prev_pyr, ws.stream());
    buildGrayPyramidU8(curr_t, curr_pyr, ws.stream());
    buildGrayPyramidU8(occ_t, occ_pyr, ws.stream());

    // 1. Seeded SE(2) recovery with 4 px noisy initial guess + 1.25x exposure change.
    std::vector<KltPointInput> inputs;
    std::vector<std::pair<double, double>> gt_targets;
    for (int gy = 80; gy <= 400; gy += 32) {
        for (int gx = 80; gx <= 560; gx += 32) {
            const double ux = double(gx) - kCx;
            const double uy = double(gy) - kCy;
            const double tx = kCx + cos_t * ux - sin_t * uy + kDx;
            const double ty = kCy + sin_t * ux + cos_t * uy + kDy;
            if (tx < 30.0 || ty < 30.0 || tx > kW - 30.0 || ty > kH - 30.0)
                continue;
            const float noise_x = ((gx + gy) % 2 == 0) ? 3.5f : -3.5f;
            const float noise_y = ((gx * 3 + gy) % 2 == 0) ? -2.8f : 2.8f;
            inputs.push_back({float(gx), float(gy), float(tx) + noise_x, float(ty) + noise_y});
            gt_targets.emplace_back(tx, ty);
        }
    }
    ASSERT_GT(inputs.size(), 100u);

    std::vector<KltPointResult> results;
    KltSe2Options opts;
    opts.max_iterations = 6;
    opts.exit_step_px = 0.05f;
    opts.max_fb_err_px = 0.35f;
    trackKltSe2ForwardBackward(prev_pyr, curr_pyr, inputs, results, opts, &ws);
    ASSERT_EQ(results.size(), inputs.size());

    std::vector<double> errs;
    errs.reserve(results.size());
    for (size_t i = 0; i < results.size(); ++i) {
        if (!results[i].valid)
            continue;
        EXPECT_LE(results[i].fb_err, opts.max_fb_err_px + 1e-4f);
        errs.push_back(std::hypot(results[i].x - gt_targets[i].first, results[i].y - gt_targets[i].second));
    }
    ASSERT_GT(errs.size(), size_t(0.95 * double(inputs.size())));
    std::sort(errs.begin(), errs.end());
    EXPECT_LT(errs[errs.size() / 2], 0.12);
    EXPECT_LT(errs[size_t(0.95 * double(errs.size()))], 0.30);

    // 2. Occluded flat region must be completely rejected while unoccluded left half survives.
    std::vector<KltPointResult> occ_results;
    trackKltSe2ForwardBackward(prev_pyr, occ_pyr, inputs, occ_results, opts, &ws);
    size_t left_valid = 0, right_valid = 0, left_total = 0;
    for (size_t i = 0; i < occ_results.size(); ++i) {
        if (gt_targets[i].first < double(kW / 2 - 20)) {
            ++left_total;
            if (occ_results[i].valid)
                ++left_valid;
        } else if (gt_targets[i].first > double(kW / 2 + 20)) {
            if (occ_results[i].valid)
                ++right_valid;
        }
    }
    EXPECT_GT(left_valid, size_t(0.90 * double(left_total)));
    EXPECT_EQ(right_valid, 0u);
}

TEST(SlamCudaKltSe2, EdgeCasesOddSizeEmptyMismatchAndNullWorkspace) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required";

    using namespace lfs::slam::cuda;
    // Odd-dimension HWC RGB input on GPU + null workspace + NaN/OOB inputs + empty input + size mismatch.
    constexpr int kW = 321, kH = 241;
    auto make_rgb_gpu = [](int w, int h, float shift_x, float shift_y) {
        auto cpu = lfs::core::Tensor::empty({size_t(h), size_t(w), 3u}, lfs::core::Device::CPU,
                                            lfs::core::DataType::UInt8);
        uint8_t* ptr = cpu.ptr<uint8_t>();
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const double sx = double(x) - shift_x;
                const double sy = double(y) - shift_y;
                const double v = std::clamp(
                    120.0 + 45.0 * std::sin(0.19 * sx) * std::cos(0.17 * sy) +
                        30.0 * std::cos(0.11 * sx + 0.23 * sy),
                    16.0, 235.0);
                const uint8_t u = static_cast<uint8_t>(std::lround(v));
                const size_t base = (size_t(y) * size_t(w) + size_t(x)) * 3u;
                ptr[base + 0] = u;
                ptr[base + 1] = u;
                ptr[base + 2] = u;
            }
        }
        return cpu.to(lfs::core::Device::CUDA);
    };

    GrayPyramidU8 p0, p1, p_small;
    buildGrayPyramidU8(make_rgb_gpu(kW, kH, 0.0f, 0.0f), p0);
    buildGrayPyramidU8(make_rgb_gpu(kW, kH, 2.25f, -1.75f), p1);
    buildGrayPyramidU8(make_rgb_gpu(160, 120, 0.0f, 0.0f), p_small);
    EXPECT_TRUE(p0.valid());
    EXPECT_EQ(p0.width, kW);
    EXPECT_EQ(p0.height, kH);

    // Empty inputs produce empty outputs.
    std::vector<KltPointResult> out;
    trackKltSe2ForwardBackward(p0, p1, {}, out, {}, nullptr);
    EXPECT_TRUE(out.empty());

    // Dimension mismatch produces all-invalid outputs of matching length.
    std::vector<KltPointInput> pts = {
        {160.0f, 120.0f, 162.0f, 118.0f},
        {std::numeric_limits<float>::quiet_NaN(), 50.0f, 50.0f, 50.0f},
        {2.0f, 2.0f, 2.0f, 2.0f},
    };
    trackKltSe2ForwardBackward(p0, p_small, pts, out, {}, nullptr);
    ASSERT_EQ(out.size(), pts.size());
    for (const auto& r : out)
        EXPECT_EQ(r.valid, 0u);

    // Valid interior point tracks accurately while NaN and border OOB points are rejected cleanly.
    trackKltSe2ForwardBackward(p0, p1, pts, out, {}, nullptr);
    ASSERT_EQ(out.size(), pts.size());
    EXPECT_EQ(out[0].valid, 1u);
    EXPECT_NEAR(out[0].x, 162.25f, 0.25f);
    EXPECT_NEAR(out[0].y, 118.25f, 0.25f);
    EXPECT_EQ(out[1].valid, 0u);
    EXPECT_EQ(out[2].valid, 0u);
}

class KltGeometryEpochTest : public ::testing::TestWithParam<bool> {};

TEST_P(KltGeometryEpochTest, TracksNonKeyframesAndRespectsRejects) {
    const bool local_ba_changed = GetParam();
    // End-to-end SlamEngine hybrid KLT contract test:
    // 1. Initialize monocular map with two synthetic SIFT frames -> frames_since_kf_ == 0 disables KLT.
    // 2. Process 1 post-KF SIFT frame -> canUseKltNonKeyframe() becomes true.
    // 3. prepareKltSeed() prioritizes fine-scale landmarks and predicts accurate pixel locations.
    // 4. commitKltFrame() accepts accurate non-KF observations, updates trajectory + descriptors.
    // 5. commitKltFrame() rejects LowTracked, PoseRejected, and KeyframeDue without mutating trajectory.
    const Calibration cal = makePinhole(1280, 720, 820.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    // Deterministic synthetic 3D scene with 240 well-spread landmarks and unique quantized descriptors.
    struct SynthLm {
        Eigen::Vector3d pos;
        QuantizedDesc desc;
        int octave = 0;
    };
    std::vector<SynthLm> scene;
    scene.reserve(240);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };
    for (int iy = -5; iy <= 5; ++iy) {
        for (int ix = -10; ix <= 10; ++ix) {
            const double depth = 6.0 + double((std::abs(ix * 7 + iy * 13)) % 7) * 1.1;
            const double x = double(ix) * 0.42;
            const double y = double(iy) * 0.36;
            SynthLm lm;
            lm.pos = Eigen::Vector3d(x, y, depth);
            lm.octave = ((ix + iy) % 3 == 0) ? 2 : 0;
            std::array<float, kRootSiftDim> raw{};
            float sum_sq = 0.0f;
            for (size_t d = 0; d < kRootSiftDim; ++d) {
                raw[d] = float(next_u32() & 0xFFFFu) + 1.0f;
                sum_sq += raw[d] * raw[d];
            }
            const float inv_n = 1.0f / std::sqrt(sum_sq);
            for (size_t d = 0; d < kRootSiftDim; ++d) {
                const int q = int(std::lround(raw[d] * inv_n * float(kRootSiftQuantScale)));
                lm.desc[d] = static_cast<uint8_t>(std::clamp(q, 0, 255));
            }
            scene.push_back(lm);
        }
    }

    auto make_frame = [&](uint64_t fid, double ts, const SE3& pose_cw) {
        FrameData f;
        f.frame_id = fid;
        f.clip_id = 0;
        f.mono_camera_index = 0;
        f.timestamp = ts;
        f.source_local_timestamp = ts;
        for (size_t i = 0; i < scene.size(); ++i) {
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, pose_cw * scene[i].pos, uv, true, 8.0))
                continue;
            const auto bearing = cam.unprojectSensor(0, uv);
            if (!bearing)
                continue;
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *bearing;
            obs.rig_dir = *bearing;
            obs.octave = scene[i].octave;
            obs.sigma_px = 1.0f;
            obs.sensor = 0;
            obs.physical_group = uint32_t(f.observations.size());
            obs.raw_index = uint32_t(f.observations.size());
            f.observations.push_back(obs);
            f.descriptors.insert(f.descriptors.end(), scene[i].desc.begin(), scene[i].desc.end());
        }
        f.landmark_ids.assign(f.observations.size(), 0);
        f.grids[0].build(f.observations, 0, cal.width, cal.height);
        return f;
    };

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    std::stop_source stop;
    SlamEngine engine(cam, cfg, stop.get_token());

    // Initialize with sideways motion across frames 0..6.
    bool initialized = false;
    uint64_t next_fid = 0;
    SE3 last_pose{};
    for (int step = 0; step <= 8; ++step) {
        SE3 p;
        p.t = Eigen::Vector3d(-0.18 * double(step), 0.01 * double(step), 0.0);
        auto f = make_frame(next_fid++, double(step) * (1.0 / 30.0), p);
        const auto m = engine.processFrame(f);
        last_pose = p;
        if (m.status == TrackingStatus::Tracking) {
            initialized = true;
            break;
        }
    }
    ASSERT_TRUE(initialized);
    // Right after initialization/KF insertion (frames_since_kf_ == 0), KLT must wait 1 SIFT frame.
    EXPECT_FALSE(engine.canUseKltNonKeyframe(0, 0));

    // Process 1 post-KF SIFT frame with small motion to seed prev_frame_ landmarks.
    SE3 p_sift = last_pose;
    p_sift.t.x() -= 0.02;
    auto f_sift = make_frame(next_fid++, double(next_fid) * (1.0 / 30.0), p_sift);
    const auto m_sift = engine.processFrame(f_sift);
    ASSERT_EQ(m_sift.status, TrackingStatus::Tracking);
    ASSERT_FALSE(m_sift.inserted_keyframe);
    ASSERT_TRUE(engine.canUseKltNonKeyframe(0, 0));

    // Prepare KLT seed for the next frame (small motion).
    const double ts_klt = double(next_fid) * (1.0 / 30.0);
    SlamEngine::KltSeedContext seed;
    ASSERT_TRUE(engine.prepareKltSeed(0, 0, ts_klt, FrameMotion{}, seed, 200));
    ASSERT_GE(seed.points.size(), 80u);

    // 1. LowTracked rejection must not mutate trajectory.
    const size_t traj_before = engine.map().trajectory.size();
    {
        FrameData f_low;
        f_low.frame_id = next_fid;
        f_low.timestamp = ts_klt;
        std::vector<SlamEngine::KltTrackedObservation> tiny(10);
        for (size_t i = 0; i < 10; ++i)
            tiny[i] = {i, seed.points[i].init_pixel};
        TrackingMetrics m_low;
        SlamEngine::KltCommitStatus st = SlamEngine::KltCommitStatus::Accepted;
        EXPECT_FALSE(engine.commitKltFrame(f_low, seed, tiny, m_low, false, &st));
        EXPECT_EQ(st, SlamEngine::KltCommitStatus::LowTracked);
        EXPECT_EQ(engine.map().trajectory.size(), traj_before);
    }

    // 2. Corrupted observations trigger PoseRejected without mutating trajectory.
    {
        FrameData f_bad;
        f_bad.frame_id = next_fid;
        f_bad.timestamp = ts_klt;
        std::vector<SlamEngine::KltTrackedObservation> bad;
        bad.reserve(seed.points.size());
        for (size_t i = 0; i < seed.points.size(); ++i) {
            bad.push_back({i, seed.points[i].init_pixel + Eigen::Vector2d((i % 2 ? 35.0 : -35.0), 25.0)});
        }
        TrackingMetrics m_bad;
        SlamEngine::KltCommitStatus st = SlamEngine::KltCommitStatus::Accepted;
        EXPECT_FALSE(engine.commitKltFrame(f_bad, seed, bad, m_bad, false, &st));
        EXPECT_EQ(st, SlamEngine::KltCommitStatus::PoseRejected);
        EXPECT_EQ(engine.map().trajectory.size(), traj_before);
    }

    // 3. Accurate KLT tracked observations at a small incremental pose succeed and record trajectory.
    SE3 klt_pose = m_sift.pose_cw;
    klt_pose.t.x() -= 0.015;
    std::vector<SlamEngine::KltTrackedObservation> good;
    good.reserve(seed.points.size());
    for (size_t i = 0; i < seed.points.size(); ++i) {
        Eigen::Vector2d uv;
        if (cam.projectRig(0, klt_pose * seed.points[i].position, uv, true, 4.0))
            good.push_back({i, uv});
    }
    // Local BA can move points between the KLT snapshot and commit without a global warp.
    // Keep the tracked pixels fixed and move their projections by a known horizontal offset.
    ASSERT_NE(seed.traj_ref_kf_id, 0u);
    auto shift_projections = [&](double pixels, double reference_shift = 0.0) {
        std::lock_guard lock(engine.map().mutex);
        const auto ref = engine.map().getKeyframe(seed.traj_ref_kf_id);
        ASSERT_TRUE(ref);
        const Eigen::Vector3d shift(reference_shift, 0, 0);
        ref->pose_cw = seed.traj_ref_pose_before;
        ref->pose_cw.t -= ref->pose_cw.R * shift;
        for (const auto& point : seed.points) {
            const auto lm = engine.map().getLandmark(point.landmark_id);
            ASSERT_TRUE(lm);
            const double dx = pixels * (klt_pose * point.position).z() / cal.fx;
            lm->position = point.position + shift + klt_pose.R.transpose() * Eigen::Vector3d(dx, 0, 0);
        }
        ++engine.map().local_ba_epoch;
        engine.map().bumpGeometryVersion();
    };
    auto expect_stale = [&] {
        FrameData stale;
        stale.frame_id = next_fid;
        stale.timestamp = ts_klt;
        TrackingMetrics metrics;
        SlamEngine::KltCommitStatus status{};
        ASSERT_FALSE(engine.commitKltFrame(stale, seed, good, metrics, false, &status));
        EXPECT_EQ(status, SlamEngine::KltCommitStatus::WarpChanged);
        EXPECT_FALSE(metrics.pose_valid);
        EXPECT_FALSE(stale.pose_valid);
        EXPECT_EQ(engine.map().trajectory.size(), traj_before);
        EXPECT_EQ(engine.currentFrame().frame_id, f_sift.frame_id);
    };
    if (local_ba_changed) {
        ASSERT_NO_FATAL_FAILURE(shift_projections(3.0));
        ASSERT_NO_FATAL_FAILURE(expect_stale());
        ASSERT_NO_FATAL_FAILURE(shift_projections(0.0));
    }

    // Even a perfect fit on the remaining points cannot replace the minimum support.
    ASSERT_GT(good.size(), 80u);
    const auto landmarks = engine.map().landmarks;
    auto retain = [&](size_t count) {
        std::lock_guard lock(engine.map().mutex);
        engine.map().landmarks = landmarks;
        for (size_t i = count; i < good.size(); ++i)
            engine.map().landmarks.erase(seed.points[good[i].seed_index].landmark_id);
        engine.map().bumpGeometryVersion();
    };
    retain(20);
    ASSERT_NO_FATAL_FAILURE(expect_stale());
    retain(good.size());

    const uint32_t invalid_projection_id = seed.points[good.front().seed_index].landmark_id;
    const uint32_t missing_id = seed.points[good[80].seed_index].landmark_id;
    if (local_ba_changed) {
        // Common motion is accounted for by the reference-camera rebase.
        // The fit has enough support to commit, but fewer than 80 points for the next seed.
        ASSERT_NO_FATAL_FAILURE(shift_projections(0.25, 0.01));
        retain(80);
        // A single landmark moved behind the camera must not discard the valid fit.
        std::lock_guard lock(engine.map().mutex);
        const auto lm = engine.map().getLandmark(invalid_projection_id);
        ASSERT_TRUE(lm);
        lm->position = klt_pose.inverse() * Eigen::Vector3d(0, 0, -1);
        engine.map().bumpGeometryVersion();
    }
    FrameData f_klt;
    f_klt.frame_id = next_fid++;
    f_klt.timestamp = ts_klt;
    TrackingMetrics m_klt;
    SlamEngine::KltCommitStatus st_klt = SlamEngine::KltCommitStatus::LowTracked;
    ASSERT_TRUE(engine.commitKltFrame(f_klt, seed, good, m_klt, false, &st_klt));
    EXPECT_EQ(st_klt, SlamEngine::KltCommitStatus::Accepted);
    EXPECT_EQ(m_klt.status, TrackingStatus::Tracking);
    EXPECT_TRUE(m_klt.pose_valid);
    EXPECT_FALSE(m_klt.inserted_keyframe);
    ASSERT_FALSE(m_klt.sensor_inliers.empty());
    EXPECT_EQ(m_klt.sensor_inliers[0], m_klt.inliers);
    ASSERT_EQ(engine.map().trajectory.size(), traj_before + 1u);
    if (local_ba_changed) {
        EXPECT_NEAR(m_klt.rmse_px, 0.25, 1e-3);
        EXPECT_EQ(m_klt.inliers, 79u);
        EXPECT_FALSE(engine.canUseKltNonKeyframe(0, 0));
        const auto& anchors = engine.map().trajectory.back().anchors;
        EXPECT_TRUE(std::ranges::none_of(anchors, [&](const auto& anchor) { return anchor.lm_id == invalid_projection_id; }));
        EXPECT_TRUE(std::ranges::any_of(anchors, [&](const auto& anchor) { return anchor.lm_id == missing_id; }));
        retain(good.size());
        ASSERT_NO_FATAL_FAILURE(shift_projections(0.0));
    } else {
        EXPECT_LT(m_klt.rmse_px, 0.5);
        EXPECT_EQ(m_klt.inliers, good.size());
    }
    EXPECT_EQ(f_klt.descriptors.size(), f_klt.observations.size() * kRootSiftDim);

    // 4. Subsequent SIFT frame tracks seamlessly against KLT-populated prev_frame_.
    SE3 p_after = p_sift;
    p_after.t.x() -= 0.03;
    auto f_after = make_frame(next_fid++, double(next_fid) * (1.0 / 30.0), p_after);
    const auto m_after = engine.processFrame(f_after);
    EXPECT_EQ(m_after.status, TrackingStatus::Tracking);
    EXPECT_TRUE(m_after.pose_valid);
    EXPECT_GE(m_after.inliers, 80u);

    // 5. SlamEngine::finish() reports refining sub-stage messages through on_stage.
    std::vector<std::string> stages;
    (void)engine.finish({}, {}, {}, [&](const std::string_view stage_msg) {
        stages.emplace_back(stage_msg);
    });
    EXPECT_FALSE(stages.empty());
    EXPECT_NE(std::find(stages.begin(), stages.end(), "Enriching spatial covisibility"), stages.end());
    EXPECT_NE(std::find(stages.begin(), stages.end(), "Running Global BA"), stages.end());
    EXPECT_NE(std::find(stages.begin(), stages.end(), "Refining trajectory & scale"), stages.end());

    // 6. GrayPyramidU8::valid() rejects partially constructed pyramids.
    lfs::slam::cuda::GrayPyramidU8 partial_pyr;
    partial_pyr.width = 64;
    partial_pyr.height = 64;
    partial_pyr.levels[0] =
        lfs::core::Tensor::empty({64, 64}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
    EXPECT_FALSE(partial_pyr.valid());
}

INSTANTIATE_TEST_SUITE_P(KltCommit, KltGeometryEpochTest, ::testing::Bool(),
                         [](const auto& info) { return info.param ? "LocalBAChanged" : "UnchangedBA"; });

namespace lfs::slam::engine {
    struct SlamEngineTestAccess {
        static void markAtlasRoot(SlamEngine& engine, uint32_t id) {
            engine.atlas_submap_roots_.insert(id);
        }
        static bool refineAfterFocalOnlyPass(SlamEngine& engine) {
            engine.early_mono_calib_passes_ = 1;
            engine.runEarlyMonoIntrinsicsCalibration();
            return engine.early_mono_calibrated_;
        }
        static bool triangulate(SlamEngine& engine, uint32_t kf_id, std::optional<uint64_t> expected_warp) {
            return engine.triangulateWithNeighbors(kf_id, expected_warp);
        }
        static void setTriangulationBeforeCommit(SlamEngine& engine, std::function<void()> hook) {
            engine.triangulation_before_commit_hook_ = std::move(hook);
        }
        static bool preTriangulate(SlamEngine& engine, uint32_t kf_id, uint64_t warp_epoch) {
            return engine.preTriangulateKeyframe(kf_id, warp_epoch);
        }
        static void mapKeyframe(SlamEngine& engine, uint32_t kf_id, bool pre_triangulated, uint64_t warp_epoch) {
            engine.processKeyframeMapping(kf_id, pre_triangulated, warp_epoch, false, nullptr, 0);
        }
        static void seedMonoDepth(SlamEngine& engine, uint32_t kf_id, std::optional<uint64_t> expected_warp) {
            engine.seedMonocularDepthLandmarks(kf_id, expected_warp);
        }
        static void setMonoMetricScaleInit(SlamEngine& engine, bool v) {
            engine.mono_metric_scale_initialized_.store(v, std::memory_order_release);
        }
        static void applyLoop(SlamEngine& engine, uint32_t curr_kf_id, uint32_t cand_kf_id, const Sim3& S) {
            engine.applyLoopClosure(curr_kf_id, cand_kf_id, S, 40, 40, 60, true, cand_kf_id, std::nullopt);
        }
        static void runLocalBa(SlamEngine& engine, uint32_t kf_id) {
            engine.runLocalBA(kf_id);
        }
        static void setStaleAnchors(SlamEngine& engine, bool gps_valid, bool gimbal_valid) {
            std::lock_guard lock(engine.map_.mutex);
            engine.live_gps_anchor_.valid = gps_valid;
            engine.live_gps_anchor_.uses_gps_track = gps_valid;
            engine.live_gimbal_anchor_.valid = gimbal_valid;
            engine.last_local_gps_fit_kfs_ = 42;
            engine.last_local_gps_fit_warp_epoch_ = engine.map_.warp_epoch;
        }
        static bool gpsAnchorValid(const SlamEngine& engine) { return engine.live_gps_anchor_.valid; }
        static bool gimbalAnchorValid(const SlamEngine& engine) { return engine.live_gimbal_anchor_.valid; }
        static size_t lastLocalGpsFitKfs(const SlamEngine& engine) { return engine.last_local_gps_fit_kfs_; }
        static uint64_t lastLocalGpsFitWarpEpoch(const SlamEngine& engine) {
            return engine.last_local_gps_fit_warp_epoch_;
        }
        static bool insertKf(SlamEngine& engine, FrameData& frame,
                             std::optional<uint64_t> expected_warp_epoch = std::nullopt) {
            return engine.insertKeyframe(frame, expected_warp_epoch);
        }
        static void setEarlyViRescaled(SlamEngine& engine, bool v) {
            engine.early_vi_rescaled_.store(v, std::memory_order_release);
        }
        static void setEarlyStereoScaleConfirmed(SlamEngine& engine, bool v) {
            engine.early_stereo_scale_confirmed_.store(v, std::memory_order_release);
        }
        static size_t applyDeferredLoop(SlamEngine& engine, uint32_t curr_kf_id, uint32_t cand_kf_id,
                                        const Sim3& S) {
            SlamEngine::DeferredLoopSeed seed;
            seed.curr_kf_id = curr_kf_id;
            seed.cand_kf_id = cand_kf_id;
            seed.S_curr_from_cand = S;
            seed.raw_matches = 40;
            seed.opt_inliers = 40;
            return engine.applyDeferredLoopSeeds({seed});
        }
        static uint32_t lastKfId(const SlamEngine& engine) { return engine.last_kf_id_; }
        static size_t framesSinceKf(const SlamEngine& engine) { return engine.frames_since_kf_; }
        static void setFramesSinceKf(SlamEngine& engine, size_t n) { engine.frames_since_kf_ = n; }
        static void setMapperFaultHook(SlamEngine& engine, std::function<void()> fn) {
            engine.mapper_fault_hook_ = std::move(fn);
        }
        static void setLoopFaultHook(SlamEngine& engine, std::function<void()> fn) {
            engine.loop_fault_hook_ = std::move(fn);
        }
        static void enqueueLoopKf(SlamEngine& engine, uint32_t kf_id) {
            {
                std::lock_guard lock(engine.loop_queue_mutex_);
                engine.loop_queue_.push_back(kf_id);
            }
            engine.loop_queue_cv_.notify_all();
        }
    };
} // namespace lfs::slam::engine

TEST(SlamNativeEngine, EarlyMonoOfflineCalibrationKeepsRefiningAfterLargeFocalCorrection) {
    using Access = lfs::slam::engine::SlamEngineTestAccess;
    const auto truth = CameraModel::fromMono(makePinhole(1280, 720, 860.0));
    const auto descriptors = makeDistinctDescriptors(256, 7319);
    // Same turn and depth variation, different residual errors after the focal-only pass.
    // A wide range of viewing directions alone does not establish convergence.
    struct Scenario {
        double focal;
        bool ordered = false;
        bool live = false;
        bool expect_locked = false;
        bool atlas = false;
    };
    const Scenario scenarios[] = {
        {.focal = 826.0},
        {.focal = 826.0, .ordered = true},
        {.focal = 826.0, .ordered = true, .atlas = true},
        {.focal = 845.0, .expect_locked = true},
        {.focal = 826.0, .live = true, .expect_locked = true},
    };
    for (const auto& [focal, ordered, live, expect_locked, atlas] : scenarios) {
        SCOPED_TRACE(focal);
        SCOPED_TRACE(ordered);
        SCOPED_TRACE(live);
        SCOPED_TRACE(atlas);
        auto cal = makePinhole(1280, 720, focal);
        cal.source = "Automatic pinhole estimate (synthetic)";
        EngineConfig cfg;
        cfg.deterministic_ordered_mapping = ordered;
        cfg.allow_load_shedding = live;
        SlamEngine engine(CameraModel::fromMono(cal), cfg, std::stop_token{});
        auto& map = engine.map();
        const Eigen::Vector3d remote_point(3.0, 1.0, 8.0);
        const Eigen::Vector3d single_point(-1.0, 0.0, 8.0);
        uint32_t remote_id = 0, single_id = 0;
        uint32_t shared_id = 0;
        Eigen::Vector3d shared_truth = Eigen::Vector3d::Zero();
        {
            std::lock_guard lock(map.mutex);
            std::vector<uint32_t> landmarks;
            auto observe = [&](const std::shared_ptr<Keyframe>& kf, uint32_t id, const Eigen::Vector3d& point) {
                Observation obs;
                ASSERT_TRUE(truth.projectRig(0, kf->pose_cw * point, obs.pixel, true));
                const auto ray = engine.camera().unprojectSensor(0, obs.pixel);
                ASSERT_TRUE(ray);
                obs.rig_dir = obs.bearing_sensor = *ray;
                const auto idx = static_cast<uint32_t>(kf->observations.size());
                kf->observations.push_back(obs);
                kf->descriptors.insert(kf->descriptors.end(), descriptors[idx % descriptors.size()].begin(), descriptors[idx % descriptors.size()].end());
                kf->landmark_ids.push_back(0);
                map.addObservation(kf->id, idx, id);
            };
            for (int i = 0; i < 28; ++i) {
                auto kf = map.addKeyframe(std::make_shared<Keyframe>());
                kf->frame_id = i;
                if (atlas && i > 0)
                    kf->spanning_parent = map.keyframe_order[i - 1];
                kf->timestamp = 0.25 * i;
                const double t = double(i) / 27.0 - 0.5;
                kf->pose_cw.R = Eigen::AngleAxisd(0.65 * t, Eigen::Vector3d::UnitY()).toRotationMatrix();
                kf->pose_cw.t = -kf->pose_cw.R * Eigen::Vector3d(1.5 * t, 0.2 * std::sin(i), t * t);
                for (uint32_t j = 0; j < descriptors.size(); ++j) {
                    const Eigen::Vector3d point(0.22 * (j % 16 - 7.5), 0.18 * (j / 16 - 7.5), 6.0 + j % 7);
                    if (i == 0)
                        landmarks.push_back(map.createLandmark(point, kf->id, {})->id);
                    observe(kf, landmarks[j], point);
                }
            }
            if (atlas) {
                // A disconnected pair has its own scale. Perturb the main baseline
                // so the calibration must normalize the optimized map.
                map.getKeyframe(map.keyframe_order[1])->pose_cw.t.x() += 0.02;
                shared_id = landmarks.front();
                shared_truth = map.getLandmark(shared_id)->position;
                map.getLandmark(shared_id)->position.x() += 0.02;
                for (int i = 0; i < 2; ++i) {
                    auto kf = map.addKeyframe(std::make_shared<Keyframe>());
                    kf->frame_id = 28 + i;
                    kf->timestamp = 0.25 * kf->frame_id;
                    kf->pose_cw.t.x() = -i;
                    if (i == 0) {
                        Access::markAtlasRoot(engine, kf->id);
                        remote_id = map.createLandmark(remote_point, kf->id, {})->id;
                        single_id = map.createLandmark(single_point, kf->id, {})->id;
                    } else {
                        kf->spanning_parent = map.keyframe_order[28];
                    }
                    observe(kf, remote_id, remote_point);
                    observe(kf, single_id, single_point);
                    if (i == 0) {
                        // Only the second link has enough support in the selected component.
                        observe(map.getKeyframe(map.keyframe_order.front()), single_id, single_point);
                        observe(kf, shared_id, shared_truth);
                    }
                }
            }
        }
        EXPECT_EQ(Access::refineAfterFocalOnlyPass(engine), expect_locked);
        EXPECT_NEAR(engine.camera().monoCalibration().fx, truth.monoCalibration().fx, 1.0);
        if (atlas) {
            const auto remote = map.getLandmark(remote_id);
            ASSERT_TRUE(remote);
            EXPECT_EQ(remote->observations.size(), 2u);
            EXPECT_EQ(remote->position, remote_point);
            EXPECT_EQ(map.getKeyframe(map.keyframe_order.back())->pose_cw.center(), Eigen::Vector3d(1, 0, 0));
            const auto shared = map.getLandmark(shared_id);
            ASSERT_TRUE(shared);
            EXPECT_LT((shared->position - shared_truth).norm(), 1e-3);
            const auto single = map.getLandmark(single_id);
            ASSERT_TRUE(single);
            EXPECT_EQ(single->position, single_point);
            EXPECT_EQ(single->observations.size(), 3u);
        }
    }
}

TEST(SlamCudaKltSe2, FourLevelLargeDisplacementInitThetaAsyncAndResolutionFloors) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required";

    using namespace lfs::slam::cuda;
    static_assert(GrayPyramidU8::kLevels == 4);

    // 1. Verify 4-level pyramid construction, small 32x32 top_lvl safety, and large ~45 px displacement capture.
    constexpr int kW = 640, kH = 480;
    struct Blob {
        double cx, cy, inv_2sig2, amp;
    };
    std::vector<Blob> blobs;
    blobs.reserve(240);
    {
        uint64_t brng = 0x517CC1B727220A95ULL;
        auto next_u01 = [&]() -> double {
            brng ^= brng >> 12;
            brng ^= brng << 25;
            brng ^= brng >> 27;
            return double((brng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / double(1ULL << 53));
        };
        for (int i = 0; i < 240; ++i) {
            const double sig = 14.0 + 34.0 * next_u01();
            blobs.push_back({next_u01() * double(kW), next_u01() * double(kH),
                             0.5 / (sig * sig), (next_u01() * 2.0 - 1.0) * 60.0});
        }
    }
    auto eval_multi = [&](double x, double y) -> double {
        double v = 125.0;
        for (const auto& b : blobs) {
            const double dx = x - b.cx;
            const double dy = y - b.cy;
            const double d2 = dx * dx + dy * dy;
            if (d2 < 9.0 / (2.0 * b.inv_2sig2))
                v += b.amp * std::exp(-d2 * b.inv_2sig2);
        }
        v += 16.0 * std::sin(0.29 * x + 0.17 * y) * std::cos(0.23 * y - 0.19 * x);
        return std::clamp(v, 20.0, 235.0);
    };
    auto make_gray_gpu = [&](int w, int h, const std::function<double(double, double)>& fn) {
        auto cpu = lfs::core::Tensor::empty({size_t(h), size_t(w)}, lfs::core::Device::CPU,
                                            lfs::core::DataType::UInt8);
        uint8_t* ptr = cpu.ptr<uint8_t>();
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                ptr[size_t(y) * size_t(w) + size_t(x)] = static_cast<uint8_t>(std::lround(fn(double(x), double(y))));
        return cpu.to(lfs::core::Device::CUDA);
    };

    KltSe2Workspace ws;
    GrayPyramidU8 pyr_prev, pyr_shift, pyr_rot, pyr_tiny;
    const auto prev_gpu = make_gray_gpu(kW, kH, eval_multi);
    constexpr double kShiftX = 42.25, kShiftY = -18.75;
    const auto shift_gpu = make_gray_gpu(kW, kH, [&](double x, double y) {
        return eval_multi(x - kShiftX, y - kShiftY);
    });
    constexpr double kRollRad = 0.42; // ~24 deg in-plane rotation
    const double cr = std::cos(kRollRad), sr = std::sin(kRollRad);
    constexpr double kCx = 320.0, kCy = 240.0;
    const auto rot_gpu = make_gray_gpu(kW, kH, [&](double x, double y) {
        const double ux = x - kCx;
        const double uy = y - kCy;
        return eval_multi(kCx + cr * ux + sr * uy, kCy - sr * ux + cr * uy);
    });
    const auto tiny_gpu = make_gray_gpu(32, 32, eval_multi);

    buildGrayPyramidU8(prev_gpu, pyr_prev, ws.stream(), /*sync=*/true);
    ASSERT_TRUE(pyr_prev.valid());
    EXPECT_EQ(pyr_prev.levels[3].shape()[1], size_t(kW / 8));
    EXPECT_EQ(pyr_prev.levels[3].shape()[0], size_t(kH / 8));

    // Small 32x32 image stays safe via top_lvl clamping.
    buildGrayPyramidU8(tiny_gpu, pyr_tiny, ws.stream(), /*sync=*/true);
    ASSERT_TRUE(pyr_tiny.valid());
    std::vector<KltPointInput> tiny_in = {{16.0f, 16.0f, 16.5f, 16.5f, 0.0f}};
    std::vector<KltPointResult> tiny_out;
    trackKltSe2ForwardBackward(pyr_tiny, pyr_tiny, tiny_in, tiny_out, {}, &ws);
    ASSERT_EQ(tiny_out.size(), 1u);
    EXPECT_EQ(tiny_out[0].valid, 1u);

    // Async CUDA pyramid build (sync = false) directly feeding trackKltSe2ForwardBackward on same stream,
    // with ~20 px initial guess error on a ~46 px displacement (requires 4-level L3 coarse capture).
    buildGrayPyramidU8(shift_gpu, pyr_shift, ws.stream(), /*sync=*/false);
    std::vector<KltPointInput> shift_in;
    std::vector<std::pair<double, double>> shift_gt;
    for (int gy = 100; gy <= 380; gy += 35) {
        for (int gx = 100; gx <= 480; gx += 35) {
            const double tx = double(gx) + kShiftX;
            const double ty = double(gy) + kShiftY;
            shift_in.push_back({float(gx), float(gy), float(tx - 18.0), float(ty + 8.0), 0.0f});
            shift_gt.emplace_back(tx, ty);
        }
    }
    std::vector<KltPointResult> shift_out;
    KltSe2Options opts;
    opts.max_iterations = 6;
    opts.exit_step_px = 0.05f;
    opts.max_fb_err_px = 0.45f;
    trackKltSe2ForwardBackward(pyr_prev, pyr_shift, shift_in, shift_out, opts, &ws);
    std::vector<double> shift_errs;
    for (size_t i = 0; i < shift_out.size(); ++i) {
        if (shift_out[i].valid)
            shift_errs.push_back(std::hypot(shift_out[i].x - shift_gt[i].first, shift_out[i].y - shift_gt[i].second));
    }
    ASSERT_GT(shift_errs.size(), size_t(0.80 * double(shift_in.size())));
    std::sort(shift_errs.begin(), shift_errs.end());
    EXPECT_LT(shift_errs[shift_errs.size() / 2], 0.20);

    // 2. init_theta seeding under large 24 deg in-plane rotation.
    buildGrayPyramidU8(rot_gpu, pyr_rot, ws.stream(), /*sync=*/false);
    std::vector<KltPointInput> rot_seeded_in, rot_unseeded_in;
    std::vector<std::pair<double, double>> rot_gt;
    for (int gy = 120; gy <= 360; gy += 30) {
        for (int gx = 160; gx <= 480; gx += 30) {
            const double ux = double(gx) - kCx;
            const double uy = double(gy) - kCy;
            const double tx = kCx + cr * ux - sr * uy;
            const double ty = kCy + sr * ux + cr * uy;
            rot_seeded_in.push_back({float(gx), float(gy), float(tx + 3.0), float(ty - 2.0), float(kRollRad)});
            rot_unseeded_in.push_back({float(gx), float(gy), float(tx + 3.0), float(ty - 2.0), 0.0f});
            rot_gt.emplace_back(tx, ty);
        }
    }
    std::vector<KltPointResult> rot_seeded_out, rot_unseeded_out;
    trackKltSe2ForwardBackward(pyr_prev, pyr_rot, rot_seeded_in, rot_seeded_out, opts, &ws);
    trackKltSe2ForwardBackward(pyr_prev, pyr_rot, rot_unseeded_in, rot_unseeded_out, opts, &ws);
    size_t seeded_ok = 0, unseeded_ok = 0;
    std::vector<double> rot_errs;
    for (size_t i = 0; i < rot_seeded_out.size(); ++i) {
        if (rot_seeded_out[i].valid) {
            ++seeded_ok;
            rot_errs.push_back(std::hypot(rot_seeded_out[i].x - rot_gt[i].first, rot_seeded_out[i].y - rot_gt[i].second));
        }
        if (rot_unseeded_out[i].valid)
            ++unseeded_ok;
    }
    ASSERT_GT(seeded_ok, size_t(0.90 * double(rot_seeded_in.size())));
    EXPECT_GE(seeded_ok, unseeded_ok);
    std::sort(rot_errs.begin(), rot_errs.end());
    EXPECT_LT(rot_errs[rot_errs.size() / 2], 0.15);

    // 3. Resolution-scaled 640x480 KLT floors (min_seed=40, min_tracked=33, max_fb=0.35) + signed init_theta in prepareKltSeed.
    const Calibration cal640 = makePinhole(640, 480, 520.0);
    const CameraModel cam640 = CameraModel::fromMono(cal640);
    struct SynthLm {
        Eigen::Vector3d pos;
        QuantizedDesc desc;
    };
    std::vector<SynthLm> scene;
    uint64_t rng = 0x123456789ABCDEFULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };
    for (int iy = -5; iy <= 5; ++iy) {
        for (int ix = -6; ix <= 6; ++ix) {
            SynthLm lm;
            lm.pos = Eigen::Vector3d(double(ix) * 0.28, double(iy) * 0.24, 5.0 + double((std::abs(ix * 7 + iy * 13)) % 5) * 0.9);
            std::array<float, kRootSiftDim> raw{};
            float sum_sq = 0.0f;
            for (size_t d = 0; d < kRootSiftDim; ++d) {
                raw[d] = float(next_u32() & 0xFFFFu) + 1.0f;
                sum_sq += raw[d] * raw[d];
            }
            const float inv_n = 1.0f / std::sqrt(sum_sq);
            for (size_t d = 0; d < kRootSiftDim; ++d)
                lm.desc[d] = static_cast<uint8_t>(std::clamp(int(std::lround(raw[d] * inv_n * float(kRootSiftQuantScale))), 0, 255));
            scene.push_back(lm);
        }
    }
    auto make_frame = [&](uint64_t fid, double ts, const SE3& pose_cw, size_t max_obs = 1000) {
        FrameData f;
        f.frame_id = fid;
        f.clip_id = 0;
        f.mono_camera_index = 0;
        f.timestamp = ts;
        f.source_local_timestamp = ts;
        for (size_t i = 0; i < scene.size() && f.observations.size() < max_obs; ++i) {
            Eigen::Vector2d uv;
            if (!cam640.projectRig(0, pose_cw * scene[i].pos, uv, true, 6.0))
                continue;
            const auto b = cam640.unprojectSensor(0, uv);
            if (!b)
                continue;
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.octave = 0;
            obs.sigma_px = 1.0f;
            obs.sensor = 0;
            obs.physical_group = uint32_t(f.observations.size());
            obs.raw_index = uint32_t(f.observations.size());
            f.observations.push_back(obs);
            f.descriptors.insert(f.descriptors.end(), scene[i].desc.begin(), scene[i].desc.end());
        }
        f.landmark_ids.assign(f.observations.size(), 0);
        f.grids[0].build(f.observations, 0, cal640.width, cal640.height);
        return f;
    };

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    std::stop_source stop;
    SlamEngine engine(cam640, cfg, stop.get_token());

    bool init_ok = false;
    uint64_t fid = 0;
    SE3 last_p{};
    for (int step = 0; step <= 8; ++step) {
        SE3 p;
        p.t = Eigen::Vector3d(-0.18 * double(step), 0.01 * double(step), 0.0);
        auto f = make_frame(fid++, double(step) / 30.0, p);
        const auto m = engine.processFrame(f);
        last_p = p;
        if (m.status == TrackingStatus::Tracking) {
            init_ok = true;
            break;
        }
    }
    ASSERT_TRUE(init_ok);
    // Process 1 post-KF SIFT frame with 58 visible landmarks (< 80 1280p floor, >= 40 640p floor)
    // and a known roll so constant-velocity twist predicts a roll into KLT seed!
    SE3 p_roll = last_p;
    const double roll_step = 0.12;
    p_roll.R = Eigen::AngleAxisd(roll_step, Eigen::Vector3d::UnitZ()).toRotationMatrix() * last_p.R;
    p_roll.t.x() -= 0.01;
    auto f_sift = make_frame(fid++, double(fid) / 30.0, p_roll, /*max_obs=*/58);
    const auto m_sift = engine.processFrame(f_sift);
    ASSERT_EQ(m_sift.status, TrackingStatus::Tracking);
    ASSERT_FALSE(m_sift.inserted_keyframe);
    // 58 mapped landmarks (< 80 1280p floor, >= 40 scaled 640p floor) MUST pass hasKltTrackingSupport!
    ASSERT_TRUE(engine.canUseKltNonKeyframe(0, 0));

    SlamEngine::KltSeedContext seed;
    ASSERT_TRUE(engine.prepareKltSeed(0, 0, double(fid) / 30.0, FrameMotion{}, seed, 200));
    EXPECT_NEAR(seed.max_fb_err_px, 0.55f, 1e-4f);
    ASSERT_GE(seed.points.size(), 46u);
    ASSERT_LT(seed.points.size(), 65u);
    // Verify signed init_theta matches the predicted in-plane camera roll (+0.12 rad).
    double avg_theta = 0.0;
    for (const auto& sp : seed.points)
        avg_theta += sp.init_theta;
    avg_theta /= double(seed.points.size());
    EXPECT_NEAR(avg_theta, roll_step, 0.05);

    // Commit 48 tracked observations (< 65 1280p floor, >= 33 scaled 640p floor) at a small
    // non-keyframe pose increment -> MUST succeed!
    SE3 klt_p = m_sift.pose_cw;
    klt_p.t.x() -= 0.005;
    std::vector<SlamEngine::KltTrackedObservation> obs_640;
    for (size_t i = 0; i < seed.points.size() && obs_640.size() < 48; ++i) {
        Eigen::Vector2d uv;
        if (cam640.projectRig(0, klt_p * seed.points[i].position, uv, true, 4.0))
            obs_640.push_back({i, uv});
    }
    ASSERT_EQ(obs_640.size(), 48u);
    FrameData f_klt;
    f_klt.frame_id = fid++;
    f_klt.timestamp = double(fid) / 30.0;
    TrackingMetrics m_klt;
    SlamEngine::KltCommitStatus st = SlamEngine::KltCommitStatus::LowTracked;
    EXPECT_TRUE(engine.commitKltFrame(f_klt, seed, obs_640, m_klt, false, &st));
    EXPECT_EQ(st, SlamEngine::KltCommitStatus::Accepted);
}

TEST(SlamNativeEngine, GlobalBaDistinguishesDistantPointsFromUncertainNearDepth) {
    enum class Expected { VisualOnly,
                          DepthPrior,
                          RecoverNear };
    enum class View { Pinhole,
                      NoisyPinhole,
                      Fisheye };
    const auto check = [](const double gauge, const double background_m, const double depth_m,
                          const double step_m, const Expected expected, const View view = View::Pinhole,
                          const double scale_drift = 1.0) {
        SCOPED_TRACE(gauge);
        SCOPED_TRACE(background_m);
        SCOPED_TRACE(depth_m);
        SCOPED_TRACE(step_m);
        SCOPED_TRACE(static_cast<int>(view));
        SCOPED_TRACE(scale_drift);
        const double units_per_meter = gauge > 0.0 ? gauge : 1.0;
        const auto cam = CameraModel::fromMono(view == View::Fisheye ? makeFisheye(1280, 720) : makePinhole());
        EngineConfig cfg;
        cfg.enable_loop_closure = false;
        cfg.deterministic_ordered_mapping = true;
        cfg.final_global_ba_budget_seconds = 5.0;
        SlamEngine engine(cam, cfg, std::stop_token{});
        SlamEngineTestAccess::setMonoMetricScaleInit(engine, true);
        auto& map = engine.map();
        const auto descs = makeDistinctDescriptors(60, 912);
        std::vector<std::shared_ptr<Landmark>> points;
        for (size_t i = 0; i < descs.size(); ++i) {
            const double z = i < 40 ? 6.0 : background_m;
            const Eigen::Vector3d ray(0.08 * (double(i % 10) - 4.5), 0.08 * (double(i / 10) - 2.5), 1.0);
            points.push_back(map.createLandmark(units_per_meter * z * ray, 1, {}));
        }
        for (int k = 0; k < 5; ++k) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = uint64_t(k);
            kf->timestamp = 0.25 * k;
            kf->pose_cw.t.x() = -step_m * k * units_per_meter;
            kf->map_units_per_meter = gauge;
            kf->has_mono_depth = true;
            kf->landmark_ids.resize(points.size());
            map.addKeyframe(kf);
            for (size_t i = 0; i < points.size(); ++i) {
                Observation obs;
                kf->obs_mono_depth.push_back(float((i < 40 ? 6.0 : depth_m) / scale_drift));
                ASSERT_TRUE(cam.projectRig(0, kf->pose_cw * points[i]->position, obs.pixel, true));
                if (view == View::NoisyPinhole) {
                    // Mix observation precisions and perturb each projection by up to 0.06 px per axis.
                    obs.sigma_px = (i + k) % 3 == 0 ? 2.0f : 1.0f;
                    obs.pixel.x() += 0.02 * (int((i * 3 + k * 2) % 7) - 3);
                    obs.pixel.y() += 0.02 * (int((i * 2 + k * 5) % 7) - 3);
                }
                obs.bearing_sensor = cam.unprojectSensor(0, obs.pixel).value();
                obs.rig_dir = obs.bearing_sensor;
                kf->observations.push_back(obs);
                kf->descriptors.insert(kf->descriptors.end(), descs[i].begin(), descs[i].end());
                map.addObservation(kf->id, uint32_t(i), points[i]->id);
            }
            kf->grids[0].build(kf->observations, 0u, 1280, 720);
        }
        for (const auto& lm : points)
            map.updateLandmarkGeometry(*lm);
        for (const auto id : map.keyframe_order)
            map.updateCovisibility(id);

        const auto stats = engine.finish();
        ASSERT_EQ(map.numKeyframes(), 5u);
        ASSERT_EQ(map.numLandmarks(), points.size());
        for (size_t i = 0; i < points.size(); ++i) {
            ASSERT_EQ(map.getLandmark(points[i]->id), points[i]);
            const double z_m = points[i]->position.z() / units_per_meter;
            if (expected == Expected::VisualOnly) {
                const double target_m = i < 40 ? 6.0 : background_m;
                EXPECT_NEAR(z_m, target_m, view == View::NoisyPinhole ? 0.025 * target_m : 0.01);
            } else if (i >= 40) {
                const double remaining = expected == Expected::RecoverNear ? 0.5 : 0.95;
                EXPECT_LT(std::abs(z_m - depth_m), remaining * std::abs(background_m - depth_m));
            }
        }
        if (expected == Expected::VisualOnly && view != View::NoisyPinhole)
            EXPECT_NEAR(stats.initial_cost, 0.0, 1e-8);
    };
    // At 0.2 units/m the distant background at 40 m is only 8 map units away.
    check(1.0, 40.0, 6.0, 0.09, Expected::VisualOnly);
    check(0.2, 40.0, 6.0, 0.09, Expected::VisualOnly);
    check(1.0, 40.0, 6.0, 0.09, Expected::VisualOnly, View::Pinhole, 1.3);
    check(1.0, 40.0, 6.0, 0.09, Expected::VisualOnly, View::NoisyPinhole, 0.8);
    check(1.0, 40.0, 6.0, 0.09, Expected::VisualOnly, View::Fisheye);
    check(2.0, 10.0, 6.0, 0.09, Expected::DepthPrior);
    check(2.0, 10.01, 6.0, 0.09, Expected::VisualOnly);
    check(0.0, 40.0, 6.0, 0.09, Expected::DepthPrior); // No metric reference.

    // Over 64 mm of motion at 900 px focal length, 9.5 m and 10.01 m differ by
    // just 0.31 px. Losing this prior causes the final parallax filter to drop points.
    check(1.0, 10.01, 9.5, 0.016, Expected::RecoverNear);
    check(0.2, 10.01, 9.5, 0.016, Expected::RecoverNear);
    check(1.0, 10.01, 9.8, 0.020, Expected::RecoverNear);
    check(1.0, 11.25, 9.5, 0.016, Expected::RecoverNear); // 0.94 px disparity error.
    // A coherent scale change must not turn the same noisy near points into outliers.
    check(1.0, 10.01, 9.5, 0.016, Expected::RecoverNear, View::Pinhole, 1.3);
    check(1.0, 10.01, 9.5, 0.016, Expected::RecoverNear, View::Fisheye);
    // At 36 cm the projections differ by 1.74 px across the two views. At 64 cm
    // the difference exceeds 3 px and the visual geometry is better constrained.
    check(1.0, 10.01, 9.5, 0.09, Expected::DepthPrior);
    check(1.0, 10.01, 9.5, 0.16, Expected::VisualOnly);
    check(1.0, 10.01, 8.0, 0.020, Expected::RecoverNear);
    check(1.0, 10.50, 8.5, 0.025, Expected::RecoverNear);
    // At very low parallax, even 1.3 to 1.5 px of disparity error can move
    // the visual estimate several metres. These points need the prior most.
    check(1.0, 12.1, 9.5, 0.016, Expected::RecoverNear);
    check(1.0, 12.6, 9.5, 0.016, Expected::RecoverNear);
    check(1.0, 10.01, 8.0, 0.020, Expected::RecoverNear, View::NoisyPinhole);
}

TEST(SlamNativeEngine, ShortBaselineDefersWeakParallaxButKeepsNearForeground) {
    using Access = lfs::slam::engine::SlamEngineTestAccess;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required by SLAM";

    EngineConfig config;
    config.deterministic_ordered_mapping = true;
    config.enable_loop_closure = false;
    enum class View { Automatic,
                      Calibrated,
                      Fisheye,
                      Rig };
    enum class Move { None,
                      Current,
                      Neighbor };
    const auto check = [&](const size_t background, const double baseline, const bool defer,
                           const View view = View::Automatic, const uint32_t current_id = 2, const Move move = Move::None) {
        SCOPED_TRACE(::testing::Message() << background << " landmarks, baseline " << baseline << ", KF " << current_id << ", view " << int(view));
        auto calibration = makePinhole(640, 480, 500.0);
        if (view == View::Fisheye) {
            calibration = makeFisheye(640, 480);
            calibration.fx = calibration.fy = 500.0;
            calibration.source = "Automatic circular fisheye";
        } else if (view != View::Calibrated) {
            calibration.source = "Automatic pinhole";
        }
        const auto camera = [&]() {
            if (view != View::Rig)
                return CameraModel::fromMono(calibration);
            MultiCameraRigOptions opts;
            MultiCameraRigSensor sensor;
            sensor.name = "center";
            sensor.calibration = calibration;
            sensor.R_sr.setIdentity();
            sensor.t_sr.setZero();
            opts.sensors.push_back(sensor);
            return CameraModel::fromMultiCameraRig(opts);
        }();
        std::stop_source stop;
        SlamEngine engine(camera, config, stop.get_token());
        auto& map = engine.map();
        map.next_kf_id = current_id - 1;

        // Leave enough weak matches for the mapper to retry on a subsequent view.
        const size_t weak_end = background + 6;
        const size_t count = move == Move::None ? weak_end + 6 : weak_end;
        const double weak_depth = baseline * 50.0;
        std::shared_ptr<Keyframe> first;
        for (size_t j = 0; j < (defer ? 3u : 2u); ++j) {
            auto kf = std::make_shared<Keyframe>();
            kf->timestamp = 0.1 * j;
            kf->frame_id = 3 * j;
            kf->pose_cw.t.x() = j == 2 ? -0.25 : -baseline * j;
            kf->landmark_ids.resize(count);
            map.addKeyframe(kf);
            if (j == 0)
                first = kf;
            for (size_t i = 0; i < count; ++i) {
                const double z = i < background ? 20.0 : (i < weak_end ? weak_depth : 2.0);
                const Eigen::Vector3d point((double(i % 12) - 5.5) * z * 0.05, (double(i / 12) - 5.0) * z * 0.05, z);
                Observation obs;
                ASSERT_TRUE(camera.projectRig(0, kf->pose_cw * point, obs.pixel, true));
                const auto ray = camera.unprojectSensor(0, obs.pixel);
                ASSERT_TRUE(ray);
                obs.bearing_sensor = obs.rig_dir = *ray;
                obs.sigma_px = 1.0f;
                kf->observations.push_back(obs);
                QuantizedDesc descriptor{};
                std::fill_n(descriptor.begin(), 3, uint8_t{255});
                descriptor[3 + i] = 255;
                kf->descriptors.insert(kf->descriptors.end(), descriptor.begin(), descriptor.end());
                if (j == 0 && i < background)
                    map.addObservation(kf->id, i, map.createLandmark(point, kf->id, {0.5f, 0.5f, 0.5f})->id);
                else if (first->landmark_ids[i] != 0)
                    map.addObservation(kf->id, i, first->landmark_ids[i]);
            }
            kf->grids[0].build(kf->observations, 0, calibration.width, calibration.height);
            map.updateCovisibility(kf->id);
            if (j == 0)
                continue;
            if (move != Move::None) {
                // Start with no valid points. Mono defers all weak matches on a
                // short baseline. A reversed rig baseline puts them behind the camera.
                auto& pose = move == Move::Current ? kf->pose_cw : first->pose_cw;
                const auto original = pose;
                const double initial = view == View::Rig ? -baseline : 0.07;
                pose.t.x() = move == Move::Current ? -initial : initial - baseline;
                Access::setTriangulationBeforeCommit(engine, [&] {
                    std::lock_guard lock(map.mutex);
                    ++map.warp_epoch;
                });
                EXPECT_FALSE(Access::preTriangulate(engine, kf->id, map.warp_epoch));
                Access::setTriangulationBeforeCommit(engine, {});
                const auto warp = map.warp_epoch;
                const auto version = map.geometry_version;
                ASSERT_TRUE(Access::preTriangulate(engine, kf->id, warp));
                EXPECT_EQ(map.numLandmarks(), background);
                EXPECT_EQ(map.geometry_version, version);
                int attempts = 0;
                Access::setTriangulationBeforeCommit(engine, [&] {
                    std::lock_guard lock(map.mutex);
                    if (++attempts == 1) {
                        pose = original;
                        ++map.local_ba_epoch;
                    }
                });
                const bool done = view == View::Rig ? Access::triangulate(engine, kf->id, warp)
                                                    : Access::preTriangulate(engine, kf->id, warp);
                EXPECT_FALSE(done);
                EXPECT_EQ(attempts, 1);
                EXPECT_EQ(map.warp_epoch, warp);
                EXPECT_EQ(map.geometry_version, version);
                EXPECT_EQ(map.numLandmarks(), background);
                Access::mapKeyframe(engine, kf->id, done, warp);
                Access::setTriangulationBeforeCommit(engine, {});
                EXPECT_EQ(attempts, 2);
                EXPECT_EQ(kf->landmark_ids, first->landmark_ids);
            } else if (j == 1) {
                ASSERT_TRUE(Access::preTriangulate(engine, kf->id, map.warp_epoch));
            } else {
                ASSERT_TRUE(Access::triangulate(engine, kf->id, map.warp_epoch));
            }
            for (size_t i = background; i < count; ++i) {
                if (defer && j == 1 && i < weak_end) {
                    EXPECT_EQ(kf->landmark_ids[i], 0u);
                    continue;
                }
                const auto lm = map.getLandmark(kf->landmark_ids[i]);
                ASSERT_TRUE(lm);
                EXPECT_NEAR(lm->position.z(), i < weak_end ? weak_depth : 2.0, 1e-4);
            }
        }
    };
    check(109, 0.07, false);
    check(110, 0.07, true);
    check(112, 0.25, false);
    check(112, 0.07, false, View::Calibrated);
    check(112, 0.07, false, View::Fisheye);
    check(112, 0.07, false, View::Rig);
    check(112, 0.07, true, View::Automatic, 14);
    check(112, 0.07, false, View::Automatic, 15);
    check(112, 0.25, false, View::Automatic, 11, Move::Current);
    check(112, 0.25, false, View::Automatic, 14, Move::Neighbor);
    check(112, 0.25, false, View::Rig, 14, Move::Current);
}

TEST(SlamNativeEngine, OfflineMonoRetriesTriangulationAfterConcurrentPoseChange) {
    using Access = lfs::slam::engine::SlamEngineTestAccess;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required by SLAM";

    const Calibration calibration = makePinhole(640, 480, 500.0);
    const CameraModel camera = CameraModel::fromMono(calibration);
    EngineConfig config;
    config.deterministic_ordered_mapping = true;
    config.enable_loop_closure = false;
    std::stop_source stop;
    SlamEngine engine(camera, config, stop.get_token());
    auto& map = engine.map();
    auto neighbor = std::make_shared<Keyframe>();
    auto current = std::make_shared<Keyframe>();
    current->timestamp = 0.2;
    current->frame_id = 6;
    current->pose_cw.t.x() = -0.5;
    std::vector<Eigen::Vector3d> points;
    for (size_t i = 0; i < 36; ++i) {
        const Eigen::Vector3d point((double(i % 6) - 2.5) * 0.35,
                                    (double(i / 6) - 2.5) * 0.35, 4.0);
        points.push_back(point);
        for (const auto& kf : {neighbor, current}) {
            Observation obs;
            ASSERT_TRUE(camera.projectRig(0, kf->pose_cw * point, obs.pixel, true));
            const auto ray = camera.unprojectSensor(0, obs.pixel);
            ASSERT_TRUE(ray);
            obs.bearing_sensor = obs.rig_dir = *ray;
            obs.sigma_px = 1.0f;
            kf->observations.push_back(obs);
            QuantizedDesc descriptor{};
            std::fill_n(descriptor.begin(), 3, uint8_t{255});
            descriptor[3 + i] = 255;
            kf->descriptors.insert(kf->descriptors.end(), descriptor.begin(), descriptor.end());
        }
    }
    // A depth observation with no descriptor match remains available for mapper seeding.
    Observation depth_only;
    depth_only.pixel = Eigen::Vector2d(40.0, 40.0);
    const auto depth_ray = camera.unprojectSensor(0, depth_only.pixel);
    ASSERT_TRUE(depth_ray);
    depth_only.bearing_sensor = depth_only.rig_dir = *depth_ray;
    const size_t depth_index = current->observations.size();
    current->observations.push_back(depth_only);
    current->descriptors.insert(current->descriptors.end(), kRootSiftDim, uint8_t{0});

    for (const auto& kf : {neighbor, current}) {
        kf->landmark_ids.assign(kf->observations.size(), 0);
        kf->grids[0].build(kf->observations, 0, calibration.width, calibration.height);
        map.addKeyframe(kf);
    }
    current->spanning_parent = neighbor->id;
    current->has_mono_depth = true;
    current->obs_mono_depth.assign(current->observations.size(), 4.0f);
    Access::setMonoMetricScaleInit(engine, true);
    for (uint32_t i = 0; i < 16; ++i) {
        const auto lm = map.createLandmark(points[i], neighbor->id, {0.5f, 0.5f, 0.5f});
        map.addObservation(neighbor->id, i, lm->id);
        map.addObservation(current->id, i, lm->id);
        map.updateLandmarkGeometry(*lm);
    }
    map.updateCovisibility(neighbor->id);
    map.updateCovisibility(current->id);
    const auto warp_epoch = map.warp_epoch;
    int attempts = 0;
    Access::setTriangulationBeforeCommit(engine, [&] {
        std::lock_guard lock(map.mutex);
        if (++attempts == 1) {
            current->pose_cw.t.x() -= 0.05;
            ++map.local_ba_epoch;
        }
    });

    const bool pre_triangulated = Access::preTriangulate(engine, current->id, warp_epoch);
    EXPECT_FALSE(pre_triangulated);
    EXPECT_EQ(attempts, 1);
    EXPECT_EQ(map.warp_epoch, warp_epoch);
    EXPECT_EQ(map.numLandmarks(), 16u);
    EXPECT_EQ(current->landmark_ids[16], 0u);
    EXPECT_EQ(current->landmark_ids[depth_index], 0u);

    Access::mapKeyframe(engine, current->id, pre_triangulated, warp_epoch);
    EXPECT_EQ(attempts, 2);
    const auto recovered = map.getLandmark(current->landmark_ids[16]);
    ASSERT_TRUE(recovered);
    EXPECT_FALSE(recovered->mono_depth_seeded);
    EXPECT_EQ(neighbor->landmark_ids[16], recovered->id);
    const auto seeded = map.getLandmark(current->landmark_ids[depth_index]);
    ASSERT_TRUE(seeded);
    EXPECT_TRUE(seeded->mono_depth_seeded);
}

TEST(SlamNativeEngine, AsyncWarpEpochGuardsLoopAnchorInvalidationAndAsyncNeuralPrior) {
    using Access = lfs::slam::engine::SlamEngineTestAccess;
    const Calibration cal = makePinhole(640, 480, 500.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    // 1. Test warp_epoch abort on triangulateWithNeighbors & seedMonocularDepthLandmarks,
    //    plus live anchor invalidation across applyLoopClosure and failed gimbal refit in runLocalBA.
    {
        EngineConfig cfg;
        cfg.enable_loop_closure = false;
        cfg.deterministic_ordered_mapping = true;
        std::stop_source stop;
        SlamEngine engine(cam, cfg, stop.get_token());

        std::vector<Eigen::Vector3d> world_pts;
        for (int iy = -2; iy <= 2; ++iy) {
            for (int ix = -3; ix <= 3; ++ix) {
                world_pts.emplace_back(double(ix) * 0.4, double(iy) * 0.4, 4.0);
            }
        }
        auto make_kf = [&](uint64_t fid, double ts, const SE3& pose) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = fid;
            kf->timestamp = ts;
            kf->pose_cw = pose;
            for (size_t idx = 0; idx < world_pts.size(); ++idx) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(0, pose * world_pts[idx], uv, true))
                    continue;
                const auto b = cam.unprojectSensor(0, uv);
                if (!b)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b;
                obs.rig_dir = *b;
                obs.sigma_px = 1.0f;
                kf->observations.push_back(obs);
                QuantizedDesc d{};
                d.fill(10);
                d[idx % kRootSiftDim] = 240;
                kf->descriptors.insert(kf->descriptors.end(), d.begin(), d.end());
            }
            // Also include an unmapped top-left cell observation for monocular depth seeding coverage.
            if (const auto b_tl = cam.unprojectSensor(0, Eigen::Vector2d(30.0, 30.0))) {
                Observation obs;
                obs.pixel = Eigen::Vector2d(30.0, 30.0);
                obs.bearing_sensor = *b_tl;
                obs.rig_dir = *b_tl;
                obs.sigma_px = 1.0f;
                kf->observations.push_back(obs);
                QuantizedDesc d{};
                d.fill(20);
                d[127] = 230;
                kf->descriptors.insert(kf->descriptors.end(), d.begin(), d.end());
            }
            kf->landmark_ids.assign(kf->observations.size(), 0);
            kf->grids[0].build(kf->observations, 0, cal.width, cal.height);
            kf->obs_mono_depth.assign(kf->observations.size(), 4.0f);
            kf->has_mono_depth = true;
            return kf;
        };

        auto& map = engine.map();
        uint32_t kf1_id = 0, kf2_id = 0, kf3_id = 0, kf4_id = 0;
        {
            std::lock_guard lock(map.mutex);
            kf1_id = map.addKeyframe(make_kf(0, 0.0, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.0, 0.0, 0.0))))->id;
            kf2_id = map.addKeyframe(make_kf(1, 0.2, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.3, 0.0, 0.0))))->id;
            kf3_id = map.addKeyframe(make_kf(2, 0.4, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.6, 0.0, 0.0))))->id;
            kf4_id = map.addKeyframe(make_kf(3, 0.6, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.9, 0.0, 0.0))))->id;
            map.getKeyframe(kf2_id)->spanning_parent = kf1_id;
            map.getKeyframe(kf3_id)->spanning_parent = kf2_id;
            map.getKeyframe(kf4_id)->spanning_parent = kf3_id;
            // Seed 16 shared landmarks across kf1..kf4 so covisibility and seedMonocularDepthLandmarks scale fit work.
            auto k1 = map.getKeyframe(kf1_id);
            auto k2 = map.getKeyframe(kf2_id);
            auto k3 = map.getKeyframe(kf3_id);
            auto k4 = map.getKeyframe(kf4_id);
            const size_t n_share = std::min({size_t(16), world_pts.size(), k1->observations.size(),
                                             k2->observations.size(), k3->observations.size(),
                                             k4->observations.size()});
            for (size_t i = 0; i < n_share; ++i) {
                auto lm = map.createLandmark(world_pts[i], kf1_id, {0.5f, 0.5f, 0.5f});
                map.addObservation(kf1_id, uint32_t(i), lm->id);
                map.addObservation(kf2_id, uint32_t(i), lm->id);
                map.addObservation(kf3_id, uint32_t(i), lm->id);
                map.addObservation(kf4_id, uint32_t(i), lm->id);
                map.updateLandmarkGeometry(*lm);
            }
            map.updateCovisibility(kf1_id);
            map.updateCovisibility(kf2_id);
            map.updateCovisibility(kf3_id);
            map.updateCovisibility(kf4_id);
        }

        // Mismatched warp_epoch MUST abort triangulateWithNeighbors and seedMonocularDepthLandmarks.
        Access::setMonoMetricScaleInit(engine, true);
        const size_t lms_before = map.numLandmarks();
        const uint64_t stale_epoch = map.warp_epoch + 7;
        EXPECT_FALSE(Access::triangulate(engine, kf4_id, stale_epoch));
        Access::seedMonoDepth(engine, kf4_id, stale_epoch);
        EXPECT_EQ(map.numLandmarks(), lms_before);

        // Matching warp_epoch succeeds in seeding monocular depth landmarks.
        Access::seedMonoDepth(engine, kf4_id, map.warp_epoch);
        EXPECT_GT(map.numLandmarks(), lms_before);

        // Stale GPS & gimbal anchors MUST be invalidated across loop closure pose-graph warp.
        Access::setStaleAnchors(engine, /*gps_valid=*/true, /*gimbal_valid=*/true);
        ASSERT_TRUE(Access::gpsAnchorValid(engine));
        ASSERT_TRUE(Access::gimbalAnchorValid(engine));
        Sim3 S_loop(1.0, Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.88, 0.0, 0.0));
        Access::applyLoop(engine, kf4_id, kf1_id, S_loop);
        EXPECT_FALSE(Access::gpsAnchorValid(engine));
        EXPECT_FALSE(Access::gimbalAnchorValid(engine));

        // Stale gimbal anchor MUST also be cleared when runLocalBA fails to refit gimbal attitude.
        Access::setStaleAnchors(engine, /*gps_valid=*/false, /*gimbal_valid=*/true);
        {
            std::lock_guard lock(map.mutex);
            map.advanceWarpEpoch();
        }
        Access::runLocalBa(engine, kf4_id);
        EXPECT_FALSE(Access::gimbalAnchorValid(engine));
    }

    // 2. Async mapper thread runs neural_place_fn_ off tracking thread for KF > 10 and drainMapping completes cleanly.
    {
        EngineConfig cfg;
        cfg.enable_loop_closure = false;
        cfg.deterministic_ordered_mapping = false;
        std::stop_source stop;
        SlamEngine engine(cam, cfg, stop.get_token());

        const std::thread::id tracking_tid = std::this_thread::get_id();
        std::mutex cb_mu;
        std::unordered_map<uint64_t, std::thread::id> call_tids;
        engine.setNeuralPlaceCallback([&](uint64_t fid, bool /*need_depth*/, SlamEngine::NeuralPriorOutput& out) {
            {
                std::lock_guard lock(cb_mu);
                call_tids[fid] = std::this_thread::get_id();
            }
            out.has_place = true;
            out.place_desc.fill(0.0f);
            out.place_desc[fid % out.place_desc.size()] = 1.0f;
            return true;
        });

        for (uint64_t fid = 0; fid < 13; ++fid) {
            FrameData f;
            f.frame_id = fid;
            f.timestamp = double(fid) * 0.1;
            f.pose_cw = SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.1 * double(fid), 0.0, 0.0));
            Access::insertKf(engine, f);
        }
        engine.drainMapping();
        engine.stopWorkers();

        std::lock_guard lock(cb_mu);
        ASSERT_EQ(call_tids.size(), 13u);
        // Bootstrap KFs 1..10 run synchronously on tracking thread; KFs 11..13 run asynchronously on mapper_thread_.
        for (uint64_t fid = 0; fid < 10; ++fid)
            EXPECT_EQ(call_tids.at(fid), tracking_tid) << "fid=" << fid;
        for (uint64_t fid = 10; fid < 13; ++fid)
            EXPECT_NE(call_tids.at(fid), tracking_tid) << "fid=" << fid;
        EXPECT_EQ(engine.map().place_db.neuralSize(), 13u);
    }
}

TEST(SlamGpuService, ExtremaCapacityOverflowIsNonFatal) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required";

    // High-contrast dense random noise at 1600x1200 with a tiny DoG threshold overflows PopSIFT's
    // internal extrema buffer and must log a warning instead of throwing a fatal exception.
    constexpr int kW = 1600, kH = 1200;
    auto img = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3u}, lfs::core::Device::CPU,
                                        lfs::core::DataType::UInt8);
    uint8_t* ptr = img.ptr<uint8_t>();
    uint64_t rng = 0xDEADBEEFCAFEBABEULL;
    for (size_t i = 0; i < size_t(kW) * size_t(kH); ++i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint8_t v = ((rng * 0x2545F4914F6CDD1DULL) >> 63) ? 255u : 0u;
        ptr[3 * i + 0] = v;
        ptr[3 * i + 1] = v;
        ptr[3 * i + 2] = v;
    }

    lfs::slam::TrackingExtractConfig cfg = lfs::slam::trackingExtractConfig();
    cfg.feature_extract_width = kW;
    cfg.sift_octaves = 4;
    cfg.sift_levels = 3;
    cfg.sift_dog_threshold = 0.0001f;
    cfg.sift_filter_max_extrema = -1;

    lfs::slam::SiftExtractRequest req;
    req.rgb = std::move(img);
    req.canonical_order = false;
    req.allow_low_texture_boost = false;
    req.config_override = cfg;

    lfs::slam::SiftExtractResult res;
    EXPECT_NO_THROW(res = lfs::slam::SlamGpuService::instance().extractSift(std::move(req)));
    EXPECT_GT(res.keypoints.size(), 1000u);
}

TEST(SlamNativeEngine, TrustedMetricLoopLockRejectsScaleWarpAndAllowsRigidSE3) {
    using Access = lfs::slam::engine::SlamEngineTestAccess;
    const Calibration cal = makePinhole(640, 480, 500.0);
    const CameraModel mono_cam = CameraModel::fromMono(cal);

    MultiCameraRigOptions stereo_opts;
    stereo_opts.source = "synthetic-wide-stereo";
    {
        MultiCameraRigSensor left;
        left.name = "cam0";
        left.calibration = cal;
        left.R_sr = Eigen::Matrix3d::Identity();
        left.t_sr = Eigen::Vector3d::Zero();
        stereo_opts.sensors.push_back(std::move(left));

        MultiCameraRigSensor right;
        right.name = "cam1";
        right.calibration = cal;
        right.R_sr = Eigen::Matrix3d::Identity();
        right.t_sr = Eigen::Vector3d(-0.25, 0.0, 0.0);
        stereo_opts.sensors.push_back(std::move(right));
    }
    const CameraModel stereo_cam = CameraModel::fromMultiCameraRig(stereo_opts);

    auto build_four_kf_map = [&](SlamEngine& engine, const CameraModel& cam, uint32_t& kf1_id, uint32_t& kf4_id) {
        std::vector<Eigen::Vector3d> world_pts;
        for (int iy = -2; iy <= 2; ++iy) {
            for (int ix = -3; ix <= 3; ++ix) {
                world_pts.emplace_back(double(ix) * 0.4, double(iy) * 0.4, 4.0);
            }
        }
        auto make_kf = [&](uint64_t fid, double ts, const SE3& pose) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = fid;
            kf->timestamp = ts;
            kf->pose_cw = pose;
            for (size_t idx = 0; idx < world_pts.size(); ++idx) {
                Eigen::Vector2d uv;
                if (!cam.projectRig(0, pose * world_pts[idx], uv, true))
                    continue;
                const auto b = cam.unprojectSensor(0, uv);
                if (!b)
                    continue;
                Observation obs;
                obs.pixel = uv;
                obs.bearing_sensor = *b;
                obs.rig_dir = *b;
                obs.sigma_px = 1.0f;
                kf->observations.push_back(obs);
                QuantizedDesc d{};
                d.fill(10);
                d[idx % kRootSiftDim] = 240;
                kf->descriptors.insert(kf->descriptors.end(), d.begin(), d.end());
            }
            kf->landmark_ids.assign(kf->observations.size(), 0);
            kf->map_units_per_meter = 1.0;
            kf->grids[0].build(kf->observations, 0, cal.width, cal.height);
            return kf;
        };
        auto& map = engine.map();
        std::lock_guard lock(map.mutex);
        kf1_id = map.addKeyframe(make_kf(0, 0.0, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.0, 0.0, 0.0))))->id;
        const uint32_t kf2_id =
            map.addKeyframe(make_kf(1, 0.2, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.3, 0.0, 0.0))))->id;
        const uint32_t kf3_id =
            map.addKeyframe(make_kf(2, 0.4, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.6, 0.0, 0.0))))->id;
        kf4_id = map.addKeyframe(make_kf(3, 0.6, SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.9, 0.0, 0.0))))->id;
        map.getKeyframe(kf1_id)->spanning_root = kf1_id;
        map.getKeyframe(kf2_id)->spanning_parent = kf1_id;
        map.getKeyframe(kf2_id)->spanning_root = kf1_id;
        map.getKeyframe(kf3_id)->spanning_parent = kf2_id;
        map.getKeyframe(kf3_id)->spanning_root = kf1_id;
        map.getKeyframe(kf4_id)->spanning_parent = kf3_id;
        map.getKeyframe(kf4_id)->spanning_root = kf1_id;
        auto k1 = map.getKeyframe(kf1_id);
        auto k2 = map.getKeyframe(kf2_id);
        auto k3 = map.getKeyframe(kf3_id);
        auto k4 = map.getKeyframe(kf4_id);
        const size_t n_share = std::min({size_t(16), world_pts.size(), k1->observations.size(),
                                         k2->observations.size(), k3->observations.size(),
                                         k4->observations.size()});
        for (size_t i = 0; i < n_share; ++i) {
            auto lm = map.createLandmark(world_pts[i], kf1_id, {0.5f, 0.5f, 0.5f});
            map.addObservation(kf1_id, uint32_t(i), lm->id);
            map.addObservation(kf2_id, uint32_t(i), lm->id);
            map.addObservation(kf3_id, uint32_t(i), lm->id);
            map.addObservation(kf4_id, uint32_t(i), lm->id);
            map.updateLandmarkGeometry(*lm);
        }
        map.updateCovisibility(kf1_id);
        map.updateCovisibility(kf2_id);
        map.updateCovisibility(kf3_id);
        map.updateCovisibility(kf4_id);
    };

    // 1. Scale-locked wide-baseline stereo metric map MUST reject large scale-discrepant loops in
    //    BOTH online & deferred pose-graph paths, while accepting rigid SE(3) loops cleanly.
    {
        EngineConfig cfg;
        cfg.enable_loop_closure = false;
        cfg.deterministic_ordered_mapping = true;
        std::stop_source stop;
        SlamEngine engine(stereo_cam, cfg, stop.get_token());

        uint32_t kf1_id = 0, kf4_id = 0;
        build_four_kf_map(engine, stereo_cam, kf1_id, kf4_id);
        Access::setEarlyStereoScaleConfirmed(engine, true);
        ASSERT_TRUE(engine.isMetricMap());
        ASSERT_TRUE(engine.isRigidScaleLockedMetricMap());

        const uint64_t epoch_before = engine.map().warp_epoch;
        const Eigen::Vector3d t4_before = engine.map().getKeyframe(kf4_id)->pose_cw.t;

        const Sim3 S_bad_scale(0.437, Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.40, 0.0, 0.0));
        Access::applyLoop(engine, kf4_id, kf1_id, S_bad_scale);
        EXPECT_EQ(engine.loopClosures(), 0u);
        EXPECT_EQ(engine.map().warp_epoch, epoch_before);
        EXPECT_NEAR((engine.map().getKeyframe(kf4_id)->pose_cw.t - t4_before).norm(), 0.0, 1e-12);

        const size_t deferred_bad = Access::applyDeferredLoop(engine, kf4_id, kf1_id, S_bad_scale);
        EXPECT_EQ(deferred_bad, 0u);
        EXPECT_EQ(engine.map().warp_epoch, epoch_before);

        const Sim3 S_rigid(1.0, Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.88, 0.0, 0.0));
        Access::applyLoop(engine, kf4_id, kf1_id, S_rigid);
        EXPECT_EQ(engine.loopClosures(), 1u);
        EXPECT_GT(engine.map().warp_epoch, epoch_before);
        EXPECT_NEAR(engine.map().getKeyframe(kf4_id)->map_units_per_meter, 1.0, 1e-6);
    }

    // 2. Monocular / concentric VI-rescaled map (no wide-baseline stereo depth) remains metric
    //    for near-unit rigid loops while still allowing Sim(3) correction of genuine scale drift.
    {
        EngineConfig cfg;
        cfg.enable_loop_closure = false;
        cfg.deterministic_ordered_mapping = true;
        std::stop_source stop;
        SlamEngine engine(mono_cam, cfg, stop.get_token());

        uint32_t kf1_id = 0, kf4_id = 0;
        build_four_kf_map(engine, mono_cam, kf1_id, kf4_id);
        Access::setEarlyViRescaled(engine, true);
        ASSERT_TRUE(engine.isMetricMap());
        ASSERT_FALSE(engine.isRigidScaleLockedMetricMap());

        const Sim3 S_drifted(0.85, Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.78, 0.0, 0.0));
        Access::applyLoop(engine, kf4_id, kf1_id, S_drifted);
        EXPECT_EQ(engine.loopClosures(), 1u);
    }

    // 3. Non-metric monocular map preserves free-scale Sim(3) loop closure.
    {
        EngineConfig cfg;
        cfg.enable_loop_closure = false;
        cfg.deterministic_ordered_mapping = true;
        std::stop_source stop;
        SlamEngine engine(mono_cam, cfg, stop.get_token());

        uint32_t kf1_id = 0, kf4_id = 0;
        build_four_kf_map(engine, mono_cam, kf1_id, kf4_id);
        ASSERT_FALSE(engine.isMetricMap());
        ASSERT_FALSE(engine.isRigidScaleLockedMetricMap());

        const Sim3 S_free(0.85, Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.78, 0.0, 0.0));
        Access::applyLoop(engine, kf4_id, kf1_id, S_free);
        EXPECT_EQ(engine.loopClosures(), 1u);
    }
}

TEST(SlamNativeEngine, AsyncKeyframeInsertionRejectsStaleWarpEpoch) {
    using Access = lfs::slam::engine::SlamEngineTestAccess;
    const Calibration cal = makePinhole(640, 480, 500.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    EngineConfig cfg;
    cfg.enable_loop_closure = false;
    cfg.deterministic_ordered_mapping = true;
    std::stop_source stop;
    SlamEngine engine(cam, cfg, stop.get_token());

    FrameData f1;
    f1.frame_id = 1;
    f1.timestamp = 0.0;
    f1.pose_cw = SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.0, 0.0, 0.0));
    ASSERT_TRUE(Access::insertKf(engine, f1, engine.map().warp_epoch));
    const uint32_t kf1_id = Access::lastKfId(engine);
    const uint64_t stale_epoch = engine.map().warp_epoch;
    Access::setFramesSinceKf(engine, 7);

    // Advance warp_epoch as if loop closure warped the map between tracking validation and KF admission.
    {
        std::lock_guard lock(engine.map().mutex);
        engine.map().advanceWarpEpoch();
    }

    FrameData f_stale;
    f_stale.frame_id = 2;
    f_stale.timestamp = 0.1;
    f_stale.pose_cw = SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.2, 0.0, 0.0));
    EXPECT_FALSE(Access::insertKf(engine, f_stale, stale_epoch));
    EXPECT_EQ(engine.map().numKeyframes(), 1u);
    EXPECT_EQ(Access::lastKfId(engine), kf1_id);
    EXPECT_EQ(Access::framesSinceKf(engine), 7u);

    // Matching the current warp_epoch succeeds cleanly and resets frames_since_kf_.
    EXPECT_TRUE(Access::insertKf(engine, f_stale, engine.map().warp_epoch));
    EXPECT_EQ(engine.map().numKeyframes(), 2u);
    EXPECT_NE(Access::lastKfId(engine), kf1_id);
    EXPECT_EQ(Access::framesSinceKf(engine), 0u);
}

TEST(SlamNativeEngine, WorkerExceptionsSurfaceCleanlyAndNeuralFailureIsNonFatal) {
    using Access = lfs::slam::engine::SlamEngineTestAccess;
    const Calibration cal = makePinhole(640, 480, 500.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    // 1. Mapper worker exception wakes waiters without std::terminate and surfaces cleanly.
    {
        EngineConfig cfg;
        cfg.enable_loop_closure = false;
        cfg.deterministic_ordered_mapping = false;
        cfg.final_global_ba_budget_seconds = 0.0;
        std::stop_source stop;
        SlamEngine engine(cam, cfg, stop.get_token());
        Access::setMapperFaultHook(engine, []() { throw std::runtime_error("injected mapper fault"); });

        FrameData f;
        f.frame_id = 0;
        f.timestamp = 0.0;
        bool threw = false;
        try {
            Access::insertKf(engine, f);
            (void)engine.finish();
        } catch (const std::runtime_error& e) {
            threw = (std::string_view(e.what()).find("injected mapper fault") != std::string_view::npos);
        }
        EXPECT_TRUE(threw);
    }

    // 2. Loop worker exception wakes waiters without std::terminate and surfaces in finish().
    {
        EngineConfig cfg;
        cfg.enable_loop_closure = true;
        cfg.deterministic_ordered_mapping = false;
        cfg.final_global_ba_budget_seconds = 0.0;
        std::stop_source stop;
        SlamEngine engine(cam, cfg, stop.get_token());
        Access::setLoopFaultHook(engine, []() { throw std::runtime_error("injected loop fault"); });
        Access::enqueueLoopKf(engine, 1);

        bool threw = false;
        try {
            (void)engine.finish();
        } catch (const std::runtime_error& e) {
            threw = (std::string_view(e.what()).find("injected loop fault") != std::string_view::npos);
        }
        EXPECT_TRUE(threw);
    }

    // 3. Optional neural callback exceptions are non-fatal and must not disrupt geometric SLAM.
    {
        EngineConfig cfg;
        cfg.enable_loop_closure = false;
        cfg.deterministic_ordered_mapping = false;
        cfg.final_global_ba_budget_seconds = 0.0;
        std::stop_source stop;
        SlamEngine engine(cam, cfg, stop.get_token());
        std::atomic<size_t> neural_calls{0};
        engine.setNeuralPlaceCallback([&](uint64_t, bool, SlamEngine::NeuralPriorOutput&) -> bool {
            neural_calls.fetch_add(1, std::memory_order_relaxed);
            throw std::runtime_error("simulated optional neural failure");
        });

        for (uint64_t fid = 0; fid < 12; ++fid) {
            FrameData f;
            f.frame_id = fid;
            f.timestamp = double(fid) * 0.1;
            f.pose_cw = SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.1 * double(fid), 0.0, 0.0));
            EXPECT_NO_THROW(Access::insertKf(engine, f));
        }
        EXPECT_NO_THROW(engine.drainMapping());
        EXPECT_NO_THROW((void)engine.finish());
        EXPECT_EQ(engine.map().numKeyframes(), 12u);
        EXPECT_EQ(neural_calls.load(), 12u);
    }
}

TEST(SlamInitializer, SharpnessPreferencePromotesSharpStartAndGuardsCommitBlur) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required";

    const Calibration cal = makePinhole(640, 480, 520.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    // Rich 3D scene (~220 visible points) so both min_obs (>=100) and commit guard (>=140 pts) trigger cleanly.
    struct SynthLm {
        Eigen::Vector3d pos;
        QuantizedDesc desc;
    };
    std::vector<SynthLm> scene;
    uint64_t rng = 0x51A7F00D12345678ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };
    for (int iy = -6; iy <= 6; ++iy) {
        for (int ix = -8; ix <= 8; ++ix) {
            SynthLm lm;
            const double z = 3.2 + double((std::abs(ix * 11 + iy * 17)) % 7) * 0.65;
            lm.pos = Eigen::Vector3d(double(ix) * 0.22, double(iy) * 0.20, z);
            std::array<float, kRootSiftDim> raw{};
            float sum_sq = 0.0f;
            for (size_t d = 0; d < kRootSiftDim; ++d) {
                raw[d] = float(next_u32() & 0xFFFFu) + 1.0f;
                sum_sq += raw[d] * raw[d];
            }
            const float inv_n = 1.0f / std::sqrt(sum_sq);
            for (size_t d = 0; d < kRootSiftDim; ++d) {
                lm.desc[d] = static_cast<uint8_t>(
                    std::clamp(int(std::lround(raw[d] * inv_n * float(kRootSiftQuantScale))), 0, 255));
            }
            scene.push_back(lm);
        }
    }

    auto make_frame = [&](uint64_t fid, double ts, const SE3& pose_cw, float sharpness) {
        FrameData f;
        f.frame_id = fid;
        f.timestamp = ts;
        f.source_local_timestamp = ts;
        f.sharpness = sharpness;
        for (size_t i = 0; i < scene.size(); ++i) {
            Eigen::Vector2d uv;
            if (!cam.projectRig(0, pose_cw * scene[i].pos, uv, true, 6.0))
                continue;
            const auto b = cam.unprojectSensor(0, uv);
            if (!b)
                continue;
            Observation obs;
            obs.pixel = uv;
            obs.bearing_sensor = *b;
            obs.rig_dir = *b;
            obs.octave = 0;
            obs.sigma_px = 1.0f;
            obs.sensor = 0;
            obs.physical_group = uint32_t(f.observations.size());
            obs.raw_index = uint32_t(f.observations.size());
            f.observations.push_back(obs);
            f.descriptors.insert(f.descriptors.end(), scene[i].desc.begin(), scene[i].desc.end());
        }
        f.landmark_ids.assign(f.observations.size(), 0);
        f.grids[0].build(f.observations, 0, cal.width, cal.height);
        return f;
    };

    // 1. Blurry start frames (0..2) followed by a sharp frame (3) while stationary must promote frame 3 as KF 1.
    {
        Initializer init(cam);
        for (uint64_t fid = 0; fid < 3; ++fid) {
            SE3 p;
            p.t = Eigen::Vector3d(-0.002 * double(fid), 0.0, 0.0);
            const auto r = init.tryInitialize(make_frame(fid, double(fid) / 30.0, p, 20.0f));
            EXPECT_FALSE(r.initialized);
        }
        EXPECT_EQ(init.referenceFrame().frame_id, 0u);

        SE3 p_sharp_start;
        p_sharp_start.t = Eigen::Vector3d(-0.006, 0.0, 0.0);
        const auto r_prom = init.tryInitialize(make_frame(3, 3.0 / 30.0, p_sharp_start, 120.0f));
        EXPECT_FALSE(r_prom.initialized);
        EXPECT_EQ(r_prom.status, InitStatus::RefPromotedSharper);
        EXPECT_EQ(r_prom.sharp_promotions, 1u);
        EXPECT_EQ(init.referenceFrame().frame_id, 3u);

        InitResult committed;
        for (uint64_t fid = 4; fid < 24 && !committed.initialized; ++fid) {
            SE3 p;
            p.t = Eigen::Vector3d(-0.006 - 0.08 * double(fid - 3), 0.005 * double(fid - 3), 0.0);
            committed = init.tryInitialize(make_frame(fid, double(fid) / 30.0, p, 120.0f));
        }
        ASSERT_TRUE(committed.initialized);
        EXPECT_EQ(committed.status, InitStatus::Initialized);
        EXPECT_EQ(committed.ref_frame.frame_id, 3u);
    }

    // 2. When frame 0 is already sharp, initialization incurs zero latency penalty vs unset sharpness (-1).
    uint64_t commit_frame_unset = 0;
    uint64_t commit_frame_sharp = 0;
    {
        Initializer init_unset(cam);
        Initializer init_sharp(cam);
        for (uint64_t fid = 0; fid < 24; ++fid) {
            SE3 p;
            p.t = Eigen::Vector3d(-0.08 * double(fid), 0.005 * double(fid), 0.0);
            if (commit_frame_unset == 0) {
                const auto r = init_unset.tryInitialize(make_frame(fid, double(fid) / 30.0, p, -1.0f));
                if (r.initialized)
                    commit_frame_unset = fid;
            }
            if (commit_frame_sharp == 0) {
                const auto r = init_sharp.tryInitialize(make_frame(fid, double(fid) / 30.0, p, 120.0f));
                if (r.initialized) {
                    commit_frame_sharp = fid;
                    EXPECT_EQ(r.sharp_promotions, 0u);
                    EXPECT_EQ(r.ref_frame.frame_id, 0u);
                }
            }
        }
        ASSERT_GT(commit_frame_unset, 0u);
        EXPECT_EQ(commit_frame_sharp, commit_frame_unset);
    }

    // 3. Transient blur dip on the committing frame defers KF 2 by 1 frame to lock the sharper follow-up frame.
    {
        Initializer init(cam);
        bool saw_wait_sharp_commit = false;
        uint64_t committed_fid = 0;
        for (uint64_t fid = 0; fid < 24; ++fid) {
            SE3 p;
            p.t = Eigen::Vector3d(-0.08 * double(fid), 0.005 * double(fid), 0.0);
            const float sharp = (fid == commit_frame_sharp) ? 50.0f : 120.0f;
            const auto r = init.tryInitialize(make_frame(fid, double(fid) / 30.0, p, sharp));
            if (r.status == InitStatus::WaitingForSharperCommit)
                saw_wait_sharp_commit = true;
            if (r.initialized) {
                committed_fid = fid;
                break;
            }
        }
        EXPECT_TRUE(saw_wait_sharp_commit);
        EXPECT_EQ(committed_fid, commit_frame_sharp + 1);
    }
}

TEST(SlamVideoExtract, WorkerPlanCapsConcurrentDecodersAndSpreadsLargeClipSets) {
    using lfs::slam::nativeVideoExtractStartGroup;
    using lfs::slam::NativeVideoExtractWorkerPlan;
    using lfs::slam::planNativeVideoExtractWorkers;

    // Empty inputs produce zero workers.
    {
        const auto plan = planNativeVideoExtractWorkers(0, 10, 100, 16, 0);
        EXPECT_EQ(plan.num_hw_workers, 0u);
        EXPECT_EQ(plan.num_cpu_helpers, 0u);
    }
    {
        const auto plan = planNativeVideoExtractWorkers(4, 0, 0, 16, 0);
        EXPECT_EQ(plan.num_hw_workers, 0u);
        EXPECT_EQ(plan.num_cpu_helpers, 0u);
    }

    // Small 1..4 clip captures preserve existing concurrency bounds.
    EXPECT_EQ(planNativeVideoExtractWorkers(1, 1, 16, 16, 0).num_hw_workers, 1u);
    EXPECT_EQ(planNativeVideoExtractWorkers(1, 8, 256, 16, 0).num_hw_workers, 2u);
    EXPECT_EQ(planNativeVideoExtractWorkers(2, 8, 256, 16, 0).num_hw_workers, 2u);
    EXPECT_EQ(planNativeVideoExtractWorkers(3, 8, 256, 16, 0).num_hw_workers, 3u);
    EXPECT_EQ(planNativeVideoExtractWorkers(4, 8, 256, 16, 0).num_hw_workers, 4u);

    // Large 88-clip capture caps hardware decode workers at kMaxHwDecodeWorkers (4)
    // and keeps spare CPU cores available for controlled software helpers instead of underflowing.
    {
        const auto plan = planNativeVideoExtractWorkers(88, 650, 20675, 16, 2);
        EXPECT_EQ(plan.num_hw_workers, NativeVideoExtractWorkerPlan::kMaxHwDecodeWorkers);
        EXPECT_EQ(plan.num_cpu_helpers, 1u);
        EXPECT_GE(plan.cpu_threads_each, 4);
        EXPECT_LE(plan.cpu_threads_each, 12);
    }
    {
        const auto plan = planNativeVideoExtractWorkers(88, 650, 20675, 32, 2);
        EXPECT_EQ(plan.num_hw_workers, NativeVideoExtractWorkerPlan::kMaxHwDecodeWorkers);
        EXPECT_EQ(plan.num_cpu_helpers, 2u);
        EXPECT_GE(plan.cpu_threads_each, 4);
        EXPECT_LE(plan.cpu_threads_each, 12);
    }
    // Never spawn more workers than chunks even on many clips.
    EXPECT_EQ(planNativeVideoExtractWorkers(88, 3, 30, 16, 0).num_hw_workers, 3u);

    // Starting groups spread evenly across 88 clips with non-colliding CPU helper offsets.
    EXPECT_EQ(nativeVideoExtractStartGroup(0, 4, 88), 0u);
    EXPECT_EQ(nativeVideoExtractStartGroup(1, 4, 88), 22u);
    EXPECT_EQ(nativeVideoExtractStartGroup(2, 4, 88), 44u);
    EXPECT_EQ(nativeVideoExtractStartGroup(3, 4, 88), 66u);
    EXPECT_EQ(nativeVideoExtractStartGroup(0, 2, 88, 11), 11u);
    EXPECT_EQ(nativeVideoExtractStartGroup(1, 2, 88, 11), 55u);
    EXPECT_EQ(nativeVideoExtractStartGroup(0, 2, 1), 0u);
    EXPECT_EQ(nativeVideoExtractStartGroup(1, 2, 1), 0u);
}

TEST(SubmapMerge, SummarizeMergedBaBudgetExhaustedOnlyWarnsWhenRefinementCutShort) {
    using lfs::slam::MergedBaPassOutcome;
    using lfs::slam::summarizeMergedBaBudgetExhausted;

    const MergedBaPassOutcome not_run{};
    const MergedBaPassOutcome converged{.ran = true, .budget_exhausted = false, .skipped_for_budget = false};
    const MergedBaPassOutcome exhausted{.ran = true, .budget_exhausted = true, .skipped_for_budget = false};
    const MergedBaPassOutcome skipped{.ran = false, .budget_exhausted = false, .skipped_for_budget = true};

    // Pass 1 hits its 35% sub-budget slice, but Passes 2 & 3 (or Pass 2 alone) converge cleanly:
    // must NOT raise a false-positive time-limit warning.
    EXPECT_FALSE(summarizeMergedBaBudgetExhausted(exhausted, converged, converged, false, false));
    EXPECT_FALSE(summarizeMergedBaBudgetExhausted(exhausted, converged, not_run, false, false));

    // Pass 1 hits its slice and no later BA pass runs: refinement WAS left incomplete.
    EXPECT_TRUE(summarizeMergedBaBudgetExhausted(exhausted, not_run, not_run, false, false));

    // Pass 2 hits its budget and Pass 3 does not run, or Pass 3 itself hits budget: warn.
    EXPECT_TRUE(summarizeMergedBaBudgetExhausted(converged, exhausted, not_run, false, false));
    EXPECT_TRUE(summarizeMergedBaBudgetExhausted(converged, converged, exhausted, false, false));

    // Any required enrichment or follow-up BA/retry skipped because budget ran out: warn,
    // even if earlier passes finished within their slices or never ran (e.g. 0.30 s total budget
    // where Pass 1 and Pass 2 slices both fall below the 0.2 s solver minimum).
    EXPECT_TRUE(summarizeMergedBaBudgetExhausted(converged, converged, not_run, true, false));
    EXPECT_TRUE(summarizeMergedBaBudgetExhausted(exhausted, skipped, converged, false, false));
    EXPECT_TRUE(summarizeMergedBaBudgetExhausted(converged, converged, skipped, false, false));
    EXPECT_TRUE(summarizeMergedBaBudgetExhausted(not_run, skipped, not_run, false, false));
    EXPECT_TRUE(summarizeMergedBaBudgetExhausted(skipped, skipped, not_run, false, false));

    // Disabled / zero-budget runs (nothing ran, nothing skipped for budget): do not warn.
    EXPECT_FALSE(summarizeMergedBaBudgetExhausted(not_run, not_run, not_run, false, false));

    // User cancellation never reports a time-limit warning even if a pass flagged exhaustion.
    EXPECT_FALSE(summarizeMergedBaBudgetExhausted(exhausted, skipped, not_run, true, true));
}

TEST(SubmapMerge, TinyPositiveBudgetMarksSkippedRefinementAsBudgetExhausted) {
    using namespace lfs::slam;
    using namespace lfs::slam::engine;

    const Calibration cal = makePinhole(1280, 720, 820.0);
    const CameraModel cam = CameraModel::fromMono(cal);

    std::mt19937_64 rng(424242);
    std::uniform_real_distribution<double> ux(-3.2, 5.2);
    std::uniform_real_distribution<double> uy(-2.0, 2.0);
    std::uniform_real_distribution<double> uz(4.5, 9.5);
    std::vector<Eigen::Vector3d> true_pts;
    true_pts.reserve(120);
    for (size_t i = 0; i < 120; ++i)
        true_pts.emplace_back(ux(rng), uy(rng), uz(rng));
    const auto descs = makeDistinctDescriptors(true_pts.size(), 998877);

    std::vector<SE3> all_poses;
    for (int k = 0; k < 9; ++k) {
        const double x = double(k) * 0.45;
        const double yaw = -0.05 * double(k - 4);
        const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d center(x, 0.1 * std::sin(double(k)), 0.0);
        const Eigen::Matrix3d R_cw = R_wc.transpose();
        all_poses.push_back(SE3{R_cw, -(R_cw * center)});
    }
    const std::vector<SE3> poses_a(all_poses.begin(), all_poses.begin() + 5);
    const std::vector<SE3> poses_b(all_poses.begin() + 3, all_poses.end());

    Sim3 S_sub1_from_world;
    S_sub1_from_world.s = 1.45;
    S_sub1_from_world.R = Eigen::AngleAxisd(
                              22.0 * std::numbers::pi / 180.0,
                              Eigen::Vector3d(0.3, 0.8, -0.4).normalized())
                              .toRotationMatrix();
    S_sub1_from_world.t = Eigen::Vector3d(1.8, -0.9, 2.3);

    auto run_with_budget = [&](const double budget_s) {
        std::vector<TrackedSubmap> submaps;
        submaps.push_back(buildSyntheticSubmap(0, cam, poses_a, true_pts, descs, Sim3{}, 0.15, 101));
        submaps.push_back(buildSyntheticSubmap(1, cam, poses_b, true_pts, descs, S_sub1_from_world, 0.15, 202));

        SlamMap merged_map;
        CameraModel merged_cam = cam;
        SubmapMergeOptions mopts;
        mopts.fix_scale = false;
        mopts.min_inliers = 12;
        mopts.run_global_ba = true;
        mopts.global_ba_budget_seconds = budget_s;
        return mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    };

    // Positive enabled budgets <= 0.25 s and 0.30 s: Pass 1 and Pass 2 slices fall below the
    // 0.2 s solver minimum (or enrichment <= 0.25 s threshold) and are skipped for budget ->
    // must report ba_budget_exhausted = true.
    for (const double tiny_budget : {0.20, 0.25, 0.30}) {
        const auto rep_tiny = run_with_budget(tiny_budget);
        EXPECT_EQ(rep_tiny.submaps_merged, 2u) << "budget=" << tiny_budget;
        EXPECT_TRUE(rep_tiny.ba_budget_exhausted) << "budget=" << tiny_budget;
    }

    // 0.0 s disabled budget: BA is intentionally off -> must NOT report ba_budget_exhausted.
    const auto rep_disabled = run_with_budget(0.0);
    EXPECT_EQ(rep_disabled.submaps_merged, 2u);
    EXPECT_FALSE(rep_disabled.ba_applied);
    EXPECT_FALSE(rep_disabled.ba_budget_exhausted);
}

TEST(SubmapMerge, ReleasesMergedSubmapMapsWhilePreservingDisconnectedSubmaps) {
    Calibration cal;
    cal.width = 640;
    cal.height = 480;
    cal.fx = 520.0;
    cal.fy = 520.0;
    cal.cx = 320.0;
    cal.cy = 240.0;
    cal.model = Calibration::Model::Pinhole;
    const CameraModel cam = CameraModel::fromMono(cal);

    std::mt19937 rng(7331);
    std::uniform_real_distribution<double> ux(-2.5, 4.5);
    std::uniform_real_distribution<double> uy(-1.4, 1.4);
    std::uniform_real_distribution<double> uz(2.8, 6.2);
    std::uniform_int_distribution<int> udesc(0, 255);

    constexpr size_t kNumPts = 140;
    std::vector<Eigen::Vector3d> true_pts;
    true_pts.reserve(kNumPts);
    std::vector<QuantizedDesc> descs(kNumPts);
    std::vector<QuantizedDesc> disjoint_descs(kNumPts);
    for (size_t i = 0; i < kNumPts; ++i) {
        true_pts.emplace_back(ux(rng), uy(rng), uz(rng));
        double norm2_a = 0.0, norm2_b = 0.0;
        std::array<double, kRootSiftDim> fa{}, fb{};
        for (size_t d = 0; d < kRootSiftDim; ++d) {
            fa[d] = (d < kRootSiftDim / 2) ? double(udesc(rng)) : 0.0;
            fb[d] = (d >= kRootSiftDim / 2) ? double(udesc(rng)) : 0.0;
            norm2_a += fa[d] * fa[d];
            norm2_b += fb[d] * fb[d];
        }
        const double sa = double(kRootSiftQuantScale) / std::sqrt(std::max(1.0, norm2_a));
        const double sb = double(kRootSiftQuantScale) / std::sqrt(std::max(1.0, norm2_b));
        for (size_t d = 0; d < kRootSiftDim; ++d) {
            descs[i][d] = static_cast<uint8_t>(std::clamp(int(std::lround(fa[d] * sa)), 0, 255));
            disjoint_descs[i][d] = static_cast<uint8_t>(std::clamp(int(std::lround(fb[d] * sb)), 0, 255));
        }
    }

    std::vector<SE3> all_poses;
    for (int i = 0; i < 8; ++i) {
        const double x = 0.45 * double(i) - 0.5;
        const double y = 0.1 * std::sin(0.5 * double(i));
        const double z = 0.08 * std::cos(0.4 * double(i));
        const Eigen::Matrix3d R_cw =
            Eigen::AngleAxisd(0.05 * double(i - 4), Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d center(x, y, z);
        all_poses.push_back(SE3{R_cw, -(R_cw * center)});
    }
    const std::vector<SE3> poses_a(all_poses.begin(), all_poses.begin() + 5);
    const std::vector<SE3> poses_b(all_poses.begin() + 3, all_poses.end());

    Sim3 S_sub1_from_world;
    S_sub1_from_world.s = 1.25;
    S_sub1_from_world.R = Eigen::AngleAxisd(
                              15.0 * std::numbers::pi / 180.0,
                              Eigen::Vector3d(0.2, 0.9, -0.3).normalized())
                              .toRotationMatrix();
    S_sub1_from_world.t = Eigen::Vector3d(1.2, -0.5, 1.4);

    std::vector<TrackedSubmap> submaps;
    submaps.push_back(buildSyntheticSubmap(0, cam, poses_a, true_pts, descs, Sim3{}, 0.10, 11));
    submaps.push_back(buildSyntheticSubmap(1, cam, poses_b, true_pts, descs, S_sub1_from_world, 0.10, 22));
    submaps.push_back(buildSyntheticSubmap(2, cam, poses_a, true_pts, disjoint_descs, Sim3{}, 0.10, 33));
    TrackedSubmap empty_sub;
    empty_sub.submap_id = 3;
    empty_sub.clip_id = 3;
    empty_sub.camera = cam;
    empty_sub.map = std::make_unique<SlamMap>();
    submaps.push_back(std::move(empty_sub));

    SlamMap merged_map;
    CameraModel merged_cam = cam;
    SubmapMergeOptions mopts;
    mopts.fix_scale = false;
    mopts.min_inliers = 12;
    mopts.run_global_ba = true;
    mopts.global_ba_budget_seconds = 5.0;

    const auto report = mergeSubmaps(merged_map, merged_cam, submaps, mopts);
    EXPECT_EQ(report.submaps_total, 4u);
    EXPECT_EQ(report.submaps_merged, 2u);
    EXPECT_EQ(report.submaps_disconnected, 1u);
    EXPECT_EQ(report.submaps_empty, 1u);
    ASSERT_EQ(report.disconnected_clip_ids.size(), 1u);
    EXPECT_EQ(report.disconnected_clip_ids[0], 2u);
    EXPECT_TRUE(report.ba_applied);

    // Merged submaps must release their source SlamMap before Global BA; disconnected submaps stay intact.
    EXPECT_EQ(submaps[0].map, nullptr);
    EXPECT_EQ(submaps[1].map, nullptr);
    ASSERT_NE(submaps[2].map, nullptr);
    EXPECT_EQ(submaps[2].map->numKeyframes(), poses_a.size());
}

TEST(Osmo360Telemetry, ParsesOq101AndOq102ImuGpsAndFeedsCaptureMotion) {
    auto encodeVarint = [](std::string& out, uint64_t v) {
        while (v >= 0x80u) {
            out.push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
            v >>= 7;
        }
        out.push_back(static_cast<char>(v));
    };
    auto appendTag = [&](std::string& out, unsigned num, unsigned wire) {
        encodeVarint(out, (uint64_t(num) << 3) | uint64_t(wire));
    };
    auto appendVarintField = [&](std::string& out, unsigned num, uint64_t v) {
        appendTag(out, num, 0);
        encodeVarint(out, v);
    };
    auto appendFloatField = [&](std::string& out, unsigned num, float v) {
        appendTag(out, num, 5);
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        for (int i = 0; i < 4; ++i)
            out.push_back(static_cast<char>((bits >> (8 * i)) & 0xFFu));
    };
    auto appendDoubleField = [&](std::string& out, unsigned num, double v) {
        appendTag(out, num, 1);
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        for (int i = 0; i < 8; ++i)
            out.push_back(static_cast<char>((bits >> (8 * i)) & 0xFFu));
    };
    auto appendBytesField = [&](std::string& out, unsigned num, const std::string& bytes) {
        appendTag(out, num, 2);
        encodeVarint(out, bytes.size());
        out.append(bytes);
    };
    auto makeQuatMsg = [&](float w, float x, float y, float z, bool omit_zeros) {
        std::string m;
        if (!omit_zeros || w != 0.0f)
            appendFloatField(m, 1, w);
        if (!omit_zeros || x != 0.0f)
            appendFloatField(m, 2, x);
        if (!omit_zeros || y != 0.0f)
            appendFloatField(m, 3, y);
        if (!omit_zeros || z != 0.0f)
            appendFloatField(m, 4, z);
        return m;
    };
    auto makeDewarpProfile = [&](bool oq102_zero_tan, float fx, float cx) {
        std::string dp;
        appendFloatField(dp, 1, fx);
        appendFloatField(dp, 2, fx);
        appendFloatField(dp, 3, cx);
        appendFloatField(dp, 4, cx);
        appendFloatField(dp, 5, 0.06f);
        appendFloatField(dp, 6, -0.01f);
        appendFloatField(dp, 7, 0.005f);
        appendFloatField(dp, 8, -0.004f);
        appendFloatField(dp, 15, 0.0007f);
        appendFloatField(dp, 10, 3840.0f);
        appendFloatField(dp, 11, 3840.0f);
        appendFloatField(dp, 24, 8.0f);
        appendFloatField(dp, 20, -0.0004f);
        appendFloatField(dp, 20, 0.0003f);
        if (oq102_zero_tan) {
            appendFloatField(dp, 27, 0.0f);
            appendFloatField(dp, 27, 0.0f);
        } else {
            appendFloatField(dp, 27, -0.0004f);
            appendFloatField(dp, 27, 0.0003f);
        }
        // Identity quaternion with proto3 omitted zeros must still parse as present.
        appendBytesField(dp, 28, makeQuatMsg(1.0f, 0.0f, 0.0f, 0.0f, /*omit_zeros=*/true));
        return dp;
    };
    auto makeGpsMsg = [&](double lat_deg, double lon_deg, double alt_m) {
        std::string ll;
        appendDoubleField(ll, 2, lat_deg);
        appendDoubleField(ll, 3, lon_deg);
        std::string g;
        appendBytesField(g, 1, ll);
        appendVarintField(g, 2, static_cast<uint64_t>(std::llround(alt_m * 1000.0)));
        return g;
    };

    // 1. Synthetic Osmo 360 v1 (dvtm_oq101.proto): 1000 Hz frame.3.2.1 attitude + 50 Hz cam.10 accel + GPS.
    constexpr double kOmegaZ = 0.6; // rad/s around IMU +Z
    constexpr double kLat0 = 35.0116;
    constexpr double kLon0 = 135.7681;
    std::vector<std::string> oq101_raw;
    std::vector<osmo::OsmoTelemetryPacket> oq101_pkts;
    for (int f = 0; f < 10; ++f) {
        std::string pkt;
        if (f == 0) {
            std::string head;
            appendBytesField(head, 1, "dvtm_oq101.proto");
            appendBytesField(head, 10, "Osmo 360");
            std::string clip;
            appendBytesField(clip, 1, head);
            std::string imu_hz;
            appendVarintField(imu_hz, 1, 1000);
            appendBytesField(clip, 10, imu_hz);
            appendBytesField(pkt, 1, clip);
            std::string pano;
            appendBytesField(pano, 1, makeDewarpProfile(false, 1042.0f, 1918.0f));
            appendBytesField(pano, 2, makeDewarpProfile(false, 1048.0f, 1918.0f));
            std::string st;
            appendBytesField(st, 6, pano);
            appendBytesField(pkt, 2, st);
        }
        std::string fh;
        appendVarintField(fh, 1, uint64_t(f + 1));
        appendVarintField(fh, 2, 1'000'000ULL + uint64_t(f) * 20'000ULL);
        std::string acc_msg;
        appendFloatField(acc_msg, 2, 0.0f);
        appendFloatField(acc_msg, 3, 0.0f);
        appendFloatField(acc_msg, 4, -1.0f); // Upright in DJI NED IMU frame -> -1g on Z
        std::string cam;
        appendBytesField(cam, 9, makeQuatMsg(1.0f, 0.0f, 0.0f, 0.0f, true));
        appendBytesField(cam, 10, acc_msg);

        std::string att_main;
        appendVarintField(att_main, 1, 1'000'000ULL + uint64_t(f) * 20'000ULL);
        for (int k = 0; k < 20; ++k) {
            const double t = double(f) * 0.02 + double(k) * 0.001;
            const double half = 0.5 * kOmegaZ * t;
            appendBytesField(att_main, 3, makeQuatMsg(float(std::cos(half)), 0.0f, 0.0f, float(std::sin(half)), false));
        }
        std::string att_grp;
        appendBytesField(att_grp, 1, att_main);
        std::string sensor;
        appendBytesField(sensor, 2, att_grp);
        appendBytesField(sensor, 4, makeGpsMsg(kLat0 + 0.0001 * double(f), kLon0, 50.0 + double(f)));
        std::string frame;
        appendBytesField(frame, 1, fh);
        appendBytesField(frame, 2, cam);
        appendBytesField(frame, 3, sensor);
        appendBytesField(pkt, 3, frame);
        oq101_raw.push_back(std::move(pkt));
    }
    for (size_t i = 0; i < oq101_raw.size(); ++i)
        oq101_pkts.push_back({double(i) * 0.02, oq101_raw[i]});

    const auto parsed_v1 = osmo::parse(oq101_raw.front(), 3);
    EXPECT_EQ(parsed_v1.schema, "dvtm_oq101.proto");
    EXPECT_EQ(parsed_v1.dewarp_profiles.size(), 2u);
    EXPECT_TRUE(parsed_v1.dewarp_profiles[0].cam_extri_q.present);

    const auto tel_v1 = osmo::parse_telemetry_packets(oq101_pkts, 3);
    ASSERT_TRUE(tel_v1.has_value());
    EXPECT_TRUE(tel_v1->has_attitude_imu);
    EXPECT_FALSE(tel_v1->has_raw_imu);
    ASSERT_GE(tel_v1->imu.size(), 180u);
    EXPECT_NEAR(tel_v1->imu[50].gyro_radps[2], kOmegaZ, 0.01);
    EXPECT_NEAR(tel_v1->imu[50].accel_mps2[2], -9.80665, 1e-3);
    ASSERT_EQ(tel_v1->gps.size(), 10u);

    // OQ101 alternating-drop regression: when every second 20 ms packet is missing (40 ms spans),
    // the attitude fallback must honor the clip header's nominal 1000 Hz rate, avoid stretching
    // within-batch dt to 2 ms, and avoid finite-differencing across dropped-packet gaps.
    std::vector<std::string> oq101_alt_raw;
    std::vector<osmo::OsmoTelemetryPacket> oq101_alt_pkts;
    for (int f = 0; f < 20; f += 2) {
        std::string pkt;
        if (f == 0) {
            std::string head;
            appendBytesField(head, 1, "dvtm_oq101.proto");
            appendBytesField(head, 10, "Osmo 360");
            std::string clip;
            appendBytesField(clip, 1, head);
            std::string imu_hz;
            appendVarintField(imu_hz, 1, 1000);
            appendBytesField(clip, 10, imu_hz);
            appendBytesField(pkt, 1, clip);
        }
        std::string fh;
        appendVarintField(fh, 1, uint64_t(f + 1));
        appendVarintField(fh, 2, 1'000'000ULL + uint64_t(f) * 20'000ULL);
        std::string acc_msg;
        appendFloatField(acc_msg, 2, 0.0f);
        appendFloatField(acc_msg, 3, 0.0f);
        appendFloatField(acc_msg, 4, -1.0f);
        std::string cam;
        appendBytesField(cam, 9, makeQuatMsg(1.0f, 0.0f, 0.0f, 0.0f, true));
        appendBytesField(cam, 10, acc_msg);
        std::string att_main;
        appendVarintField(att_main, 1, 1'000'000ULL + uint64_t(f) * 20'000ULL);
        for (int k = 0; k < 20; ++k) {
            const double t = double(f) * 0.02 + double(k) * 0.001;
            const double half = 0.5 * kOmegaZ * t;
            appendBytesField(att_main, 3, makeQuatMsg(float(std::cos(half)), 0.0f, 0.0f, float(std::sin(half)), false));
        }
        std::string att_grp;
        appendBytesField(att_grp, 1, att_main);
        std::string sensor;
        appendBytesField(sensor, 2, att_grp);
        std::string frame;
        appendBytesField(frame, 1, fh);
        appendBytesField(frame, 2, cam);
        appendBytesField(frame, 3, sensor);
        appendBytesField(pkt, 3, frame);
        oq101_alt_raw.push_back(std::move(pkt));
    }
    for (size_t i = 0; i < oq101_alt_raw.size(); ++i)
        oq101_alt_pkts.push_back({double(i * 2) * 0.02, oq101_alt_raw[i]});
    const auto tel_v1_alt = osmo::parse_telemetry_packets(oq101_alt_pkts, 3);
    ASSERT_TRUE(tel_v1_alt.has_value());
    EXPECT_TRUE(tel_v1_alt->has_attitude_imu);
    EXPECT_NEAR(tel_v1_alt->imu_rate_hz, 1000.0, 1.0);
    EXPECT_EQ(tel_v1_alt->imu.size(), 190u); // 10 packets x 19 within-batch diffs, 0 cross-gap diffs
    for (const auto& s : tel_v1_alt->imu) {
        EXPECT_NEAR(s.gyro_radps[2], kOmegaZ, 0.02);
    }

    // 2. Synthetic Osmo 360 II (dvtm_OQ102.proto): dewarp in stream.5, p!=0 & tangent_coeff==0, raw 1000 Hz frame.3.5 IMU.
    std::vector<std::string> oq102_raw;
    std::vector<osmo::OsmoTelemetryPacket> oq102_pkts;
    for (int f = 0; f < 6; ++f) {
        std::string pkt;
        if (f == 0) {
            std::string head;
            appendBytesField(head, 1, "dvtm_OQ102.proto");
            appendBytesField(head, 10, "Osmo 360 II");
            std::string clip;
            appendBytesField(clip, 1, head);
            std::string imu_hz;
            appendVarintField(imu_hz, 1, 1000);
            appendBytesField(clip, 8, imu_hz);
            std::string fps_m;
            appendFloatField(fps_m, 1, 29.97f);
            appendBytesField(clip, 9, fps_m);
            std::string dim_m;
            appendVarintField(dim_m, 1, 3840);
            appendVarintField(dim_m, 2, 3840);
            appendBytesField(clip, 12, dim_m);
            appendBytesField(pkt, 1, clip);
            std::string pano;
            appendBytesField(pano, 1, makeDewarpProfile(true, 1055.8f, 1917.0f));
            appendBytesField(pano, 2, makeDewarpProfile(true, 1056.1f, 1921.4f));
            std::string st;
            appendBytesField(st, 5, pano);
            appendBytesField(pkt, 2, st);
        }
        std::string fh;
        appendVarintField(fh, 1, uint64_t(f + 1));
        appendVarintField(fh, 2, 2'000'000ULL + uint64_t(f) * 33'000ULL);
        std::string cam;
        appendBytesField(cam, 22, makeQuatMsg(1.0f, 0.0f, 0.0f, 0.0f, true));
        std::string acc_msg;
        appendFloatField(acc_msg, 2, 0.0f);
        appendFloatField(acc_msg, 3, 0.0f);
        appendFloatField(acc_msg, 4, -1.0f);
        appendBytesField(cam, 23, acc_msg);

        std::string raw_imu;
        appendVarintField(raw_imu, 1, 2'000'000ULL + uint64_t(f) * 33'000ULL);
        for (int k = 0; k < 33; ++k) {
            std::string s;
            appendFloatField(s, 1, 0.10f);
            appendFloatField(s, 2, -0.20f);
            appendFloatField(s, 3, 0.30f);
            appendFloatField(s, 4, 0.0f);
            appendFloatField(s, 5, 0.0f);
            appendFloatField(s, 6, -1.0f);
            appendBytesField(raw_imu, 2, s);
        }
        std::string sensor;
        appendBytesField(sensor, 5, raw_imu);
        appendBytesField(sensor, 4, makeGpsMsg(kLat0 + 0.0002 * double(f), kLon0 + 0.0001 * double(f), 55.0));
        std::string frame;
        appendBytesField(frame, 1, fh);
        appendBytesField(frame, 2, cam);
        appendBytesField(frame, 3, sensor);
        appendBytesField(pkt, 3, frame);
        oq102_raw.push_back(std::move(pkt));
    }
    for (size_t i = 0; i < oq102_raw.size(); ++i)
        oq102_pkts.push_back({double(i) * 0.033, oq102_raw[i]});

    const auto parsed_v2 = osmo::parse(oq102_raw.front(), 3);
    EXPECT_EQ(parsed_v2.schema, "dvtm_OQ102.proto");
    EXPECT_EQ(parsed_v2.product, "Osmo 360 II");
    EXPECT_EQ(parsed_v2.imu_sampling_rate_hz, 1000u);
    EXPECT_EQ(parsed_v2.sensor_width, 3840u);
    ASSERT_EQ(parsed_v2.dewarp_profiles.size(), 2u);
    EXPECT_TRUE(parsed_v2.dewarp_profiles[0].cam_extri_q.present);

    RecordingMetadata meta_v2;
    meta_v2.dji_osmo.push_back(parsed_v2);
    const auto profiles_v2 = recordingLensProfiles(meta_v2);
    ASSERT_EQ(profiles_v2.size(), 2u);
    EXPECT_TRUE(profiles_v2[0].supported);
    EXPECT_TRUE(profiles_v2[1].supported);
    EXPECT_NEAR(profiles_v2[0].calibration.theta_tangential[0], -0.0004, 1e-6);

    const auto tel_v2 = osmo::parse_telemetry_packets(oq102_pkts, 3);
    ASSERT_TRUE(tel_v2.has_value());
    EXPECT_TRUE(tel_v2->has_raw_imu);
    ASSERT_EQ(tel_v2->imu.size(), 198u);
    // Forward batch timestamping: frame.3.5.1 is sample 0 of each 33 ms batch (not end of batch).
    EXPECT_NEAR(tel_v2->imu.front().time_s, 0.0, 1e-6);
    EXPECT_NEAR(tel_v2->imu[1].time_s, 0.001, 1e-6);
    EXPECT_NEAR(tel_v2->imu[33].time_s, 0.033, 1e-6);
    EXPECT_NEAR(tel_v2->imu.back().time_s, 5.0 * 0.033 + 0.032, 1e-5);
    EXPECT_NEAR(tel_v2->imu[50].gyro_radps[0], 0.10, 1e-4);
    EXPECT_NEAR(tel_v2->imu[50].accel_mps2[2], -9.80665, 1e-3);

    // Dropped batch gap preservation: removing packet 2 (66 ms gap) must keep nominal 1 ms sample dt
    // in packet 1 instead of stretching its 33 samples across 66 ms.
    std::vector<osmo::OsmoTelemetryPacket> gapped_pkts;
    for (size_t i = 0; i < oq102_pkts.size(); ++i) {
        if (i != 2)
            gapped_pkts.push_back(oq102_pkts[i]);
    }
    const auto tel_v2_gapped = osmo::parse_telemetry_packets(gapped_pkts, 3);
    ASSERT_TRUE(tel_v2_gapped.has_value());
    ASSERT_EQ(tel_v2_gapped->imu.size(), 165u);
    EXPECT_NEAR(tel_v2_gapped->imu[33].time_s, 0.033, 1e-6);
    EXPECT_NEAR(tel_v2_gapped->imu[65].time_s, 0.033 + 0.032, 1e-5); // preserves 33 ms gap before 0.099
    // Repeated dropped batches (100% of inter-batch spans are 66 ms = 2 ms/sample)
    // must still honor the clip header's nominal 1000 Hz imu_sampling_rate_hz and preserve gaps.
    std::string pkt6;
    {
        std::string fh, raw_imu, sensor, frame;
        appendVarintField(fh, 1, 7u);
        appendVarintField(fh, 2, 2'000'000ULL + 6ULL * 33'000ULL);
        appendVarintField(raw_imu, 1, 2'000'000ULL + 6ULL * 33'000ULL);
        for (int k = 0; k < 33; ++k) {
            std::string s;
            appendFloatField(s, 1, 0.10f);
            appendFloatField(s, 6, -1.0f);
            appendBytesField(raw_imu, 2, s);
        }
        appendBytesField(sensor, 5, raw_imu);
        appendBytesField(frame, 1, fh);
        appendBytesField(frame, 3, sensor);
        appendBytesField(pkt6, 3, frame);
    }
    const std::vector<osmo::OsmoTelemetryPacket> repeated_gap_pkts = {
        oq102_pkts[0],
        oq102_pkts[2],
        oq102_pkts[4],
        {6.0 * 0.033, pkt6}};
    const auto tel_v2_rep = osmo::parse_telemetry_packets(repeated_gap_pkts, 3);
    ASSERT_TRUE(tel_v2_rep.has_value());
    ASSERT_EQ(tel_v2_rep->imu.size(), 132u);
    EXPECT_NEAR(tel_v2_rep->imu[0].time_s, 0.0, 1e-6);
    EXPECT_NEAR(tel_v2_rep->imu[32].time_s, 0.032, 1e-5);
    EXPECT_NEAR(tel_v2_rep->imu[33].time_s, 0.066, 1e-6);
    EXPECT_NEAR(tel_v2_rep->imu[65].time_s, 0.066 + 0.032, 1e-5);
    EXPECT_NEAR(tel_v2_rep->imu[66].time_s, 0.132, 1e-6);
    EXPECT_NEAR(tel_v2_rep->imu[98].time_s, 0.132 + 0.032, 1e-5);
    EXPECT_NEAR(tel_v2_rep->imu[99].time_s, 0.198, 1e-6);
    EXPECT_NEAR(tel_v2_rep->imu[131].time_s, 0.198 + 0.032, 1e-5);

    // 3. CaptureMotion builds calibrated IMU (with exact master vs slave R_cam0_imu) and shared-origin GPS.
    RecordingMetadata meta_v1;
    meta_v1.dji_osmo_telemetry = std::make_shared<const osmo::OsmoTelemetry>(*tel_v1);
    meta_v2.dji_osmo_telemetry = std::make_shared<const osmo::OsmoTelemetry>(*tel_v2);

    rig::RigFrontendOptions slave_rig;
    slave_rig.cameras[0].provenance = "clip.osv#CAM3.native_refine_slave";
    CaptureMotion cm_slave(/*enabled=*/true, &meta_v1, &slave_rig);
    const auto fm_slave = cm_slave.frame(0.10);
    ASSERT_NE(fm_slave.source, nullptr);
    EXPECT_TRUE(fm_slave.source->has_calibrated_accel);
    EXPECT_TRUE(cm_slave.hasGpsTrack());
    ASSERT_TRUE(fm_slave.position_enu.has_value());
    EXPECT_GT(fm_slave.position_enu->y(), 40.0); // Moved north
    // Slave lens: +X_cam = -Y_imu, +Y_cam = +Z_imu, +Z_cam = -X_imu.
    EXPECT_NEAR(fm_slave.source->rig_from_imu(0, 1), -1.0, 1e-9);
    EXPECT_NEAR(fm_slave.source->rig_from_imu(1, 2), 1.0, 1e-9);
    EXPECT_NEAR(fm_slave.source->rig_from_imu(2, 0), -1.0, 1e-9);
    const auto up_slave = cm_slave.imageUp(0.15);
    ASSERT_TRUE(up_slave.has_value());
    EXPECT_NEAR(up_slave->y(), -1.0, 0.05); // Upright specific force maps to -Y_cam (image up)

    // Multi-clip reset onto Osmo 360 II with slave cam0 (stream 0) preserves clip-0 GPS origin
    // and applies Osmo 360 II's 180-deg-yawed IMU mounting (+X_cam = +Y_imu, +Y_cam = +Z_imu, +Z_cam = +X_imu).
    rig::RigFrontendOptions oq102_slave_rig;
    oq102_slave_rig.cameras[0].provenance = "clip2.mp4#CAM3.native_refine_slave";
    cm_slave.resetForClip(10.0, &meta_v2, &oq102_slave_rig);
    const auto fm_oq102 = cm_slave.frame(10.10);
    ASSERT_NE(fm_oq102.source, nullptr);
    EXPECT_TRUE(fm_oq102.source->has_calibrated_accel);
    EXPECT_NEAR(fm_oq102.source->rig_from_imu(0, 1), 1.0, 1e-9);
    EXPECT_NEAR(fm_oq102.source->rig_from_imu(1, 2), 1.0, 1e-9);
    EXPECT_NEAR(fm_oq102.source->rig_from_imu(2, 0), 1.0, 1e-9);
    ASSERT_TRUE(fm_oq102.position_enu.has_value());
    EXPECT_GT(fm_oq102.position_enu->x(), 10.0); // Moved east relative to shared Clip 0 origin

    // Master-labeled cam0 on Osmo 360 II must KEEP stream 0's physical (+Y_imu, +Z_imu, +X_imu) mounting
    // regardless of rig self-calibration's master/slave profile assignment.
    rig::RigFrontendOptions oq102_master_rig;
    oq102_master_rig.cameras[0].provenance = "clip2.mp4#CAM3.native_refine_master";
    cm_slave.resetForClip(20.0, &meta_v2, &oq102_master_rig);
    const auto fm_oq102_m = cm_slave.frame(20.10);
    ASSERT_NE(fm_oq102_m.source, nullptr);
    EXPECT_NEAR(fm_oq102_m.source->rig_from_imu(0, 1), 1.0, 1e-9);
    EXPECT_NEAR(fm_oq102_m.source->rig_from_imu(1, 2), 1.0, 1e-9);
    EXPECT_NEAR(fm_oq102_m.source->rig_from_imu(2, 0), 1.0, 1e-9);
}

TEST(OsmoMetadataTest, ExposureDbgiExifRoundtripAndCamImuCalibration) {
    using namespace lfs::slam;
    auto appendVarint = [](std::string& dst, uint64_t value) {
        do {
            uint8_t b = static_cast<uint8_t>(value & 0x7fu);
            value >>= 7;
            if (value)
                b |= 0x80u;
            dst.push_back(static_cast<char>(b));
        } while (value);
    };
    auto appendVarintField = [&](std::string& dst, uint32_t fnum, uint64_t value) {
        appendVarint(dst, (uint64_t(fnum) << 3) | 0u);
        appendVarint(dst, value);
    };
    auto appendBytesField = [&](std::string& dst, uint32_t fnum, std::string_view payload) {
        appendVarint(dst, (uint64_t(fnum) << 3) | 2u);
        appendVarint(dst, payload.size());
        dst.append(payload.data(), payload.size());
    };
    auto appendFloatField = [&](std::string& dst, uint32_t fnum, float value) {
        appendVarint(dst, (uint64_t(fnum) << 3) | 5u);
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int i = 0; i < 4; ++i)
            dst.push_back(static_cast<char>((bits >> (8 * i)) & 0xffu));
    };
    auto makeQuat = [&](float w, float x, float y, float z) {
        std::string q;
        appendFloatField(q, 1, w);
        appendFloatField(q, 2, x);
        appendFloatField(q, 3, y);
        appendFloatField(q, 4, z);
        return q;
    };
    auto makePackedVarints = [&](uint64_t a, uint64_t b) {
        std::string packed;
        appendVarint(packed, a);
        appendVarint(packed, b);
        std::string msg;
        appendBytesField(msg, 1, packed);
        return msg;
    };

    // 1. Build synthetic dvtm_OQ102.proto packet with calibrated cam_imu_extri_q (slot 3/4) + per-frame exposure.
    std::string head;
    appendBytesField(head, 1, "dvtm_OQ102.proto");
    appendBytesField(head, 10, "Osmo 360 II");
    std::string clip;
    appendBytesField(clip, 1, head);

    std::string far_slave, far_master;
    appendBytesField(far_slave, 26, makeQuat(-0.00256097f, -0.00614315f, 0.00121007f, 0.999977f));
    appendVarintField(far_slave, 29, 1);
    appendBytesField(far_master, 26, makeQuat(0.99998f, -0.00207858f, -0.00595976f, 0.000377474f));
    appendVarintField(far_master, 29, 1);
    std::string pano;
    appendBytesField(pano, 3, far_slave);
    appendBytesField(pano, 4, far_master);
    std::string stream_msg;
    appendBytesField(stream_msg, 5, pano);

    std::string cam;
    {
        std::string iso_m, bias_m, ct_m, sub3, gain_m;
        appendFloatField(iso_m, 1, 1250.0f);
        appendFloatField(bias_m, 1, -0.234375f);
        appendVarintField(ct_m, 1, 5805u);
        appendFloatField(sub3, 5, 11.6758f);
        appendBytesField(gain_m, 3, sub3);
        appendBytesField(cam, 3, iso_m);
        appendBytesField(cam, 4, makePackedVarints(100000u, 596058624u));
        appendBytesField(cam, 6, ct_m);
        appendBytesField(cam, 8, bias_m);
        appendBytesField(cam, 10, makePackedVarints(2500u, 1000u));
        appendBytesField(cam, 19, gain_m);
    }
    std::string fh;
    appendVarintField(fh, 1, 1u);
    appendVarintField(fh, 2, 3'561'063'000ULL);
    std::string frame;
    appendBytesField(frame, 1, fh);
    appendBytesField(frame, 2, cam);

    std::string pkt;
    appendBytesField(pkt, 1, clip);
    appendBytesField(pkt, 2, stream_msg);
    appendBytesField(pkt, 3, frame);

    const auto parsed = osmo::parse(pkt, 3);
    ASSERT_TRUE(parsed.frame_exposure.has_value());
    EXPECT_NEAR(parsed.frame_exposure->discrete_iso, 1250.0, 1e-4);
    EXPECT_NEAR(parsed.frame_exposure->sensor_gain, 11.6758, 1e-4);
    EXPECT_NEAR(parsed.frame_exposure->iso, 1167.58, 1e-2);
    EXPECT_EQ(parsed.frame_exposure->exposure_num, 100000u);
    EXPECT_EQ(parsed.frame_exposure->exposure_den, 596058624u);
    EXPECT_NEAR(parsed.frame_exposure->f_number, 2.5, 1e-6);
    EXPECT_TRUE(parsed.frame_exposure->has_exposure_bias);
    EXPECT_NEAR(parsed.frame_exposure->exposure_bias_ev, -0.234375, 1e-6);
    EXPECT_EQ(parsed.frame_exposure->color_temp_k, 5805u);

    const std::array<osmo::OsmoTelemetryPacket, 1> tel_pkts = {{{0.0, pkt, 1001}}};
    const auto tel = osmo::parse_telemetry_packets(tel_pkts, 3);
    ASSERT_TRUE(tel.has_value());
    EXPECT_TRUE(tel->cam_imu_extrinsics.master_valid);
    EXPECT_TRUE(tel->cam_imu_extrinsics.slave_valid);
    ASSERT_EQ(tel->exposure.size(), 1u);
    EXPECT_EQ(tel->exposure.front().pts, 1001);

    // 2. Verify calibrated_stream0_from_imu applies the ~0.725 deg factory master offset and rejects >5 deg corruption.
    const auto flat_cal = osmo::calibrated_stream0_from_imu(*tel);
    Eigen::Matrix3d R_cal;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            R_cal(r, c) = flat_cal[size_t(3 * r + c)];
    Eigen::Matrix3d P_nom;
    P_nom << 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0;
    const double delta_deg = Eigen::AngleAxisd(R_cal * P_nom.transpose()).angle() * 180.0 / std::numbers::pi;
    EXPECT_NEAR(delta_deg, 0.725, 0.02);
    EXPECT_NEAR((R_cal * R_cal.transpose() - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-12);

    auto bad_tel = *tel;
    bad_tel.cam_imu_extrinsics.master_q = {0.92388f, 0.38268f, 0.0f, 0.0f, true}; // 45 deg > 5 deg guard
    const auto flat_fallback = osmo::calibrated_stream0_from_imu(bad_tel);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            EXPECT_NEAR(flat_fallback[size_t(3 * r + c)], P_nom(r, c), 1e-12);

    // 3. Verify dbgi per-lens LV parsing.
    std::string dbgi_inner;
    {
        std::string dbgi_hdr;
        appendVarintField(dbgi_hdr, 2, 3'561'096'366ULL);
        appendBytesField(dbgi_inner, 1, dbgi_hdr);
        std::string blob(16, '\0');
        const float lv_val = 13.8257f;
        std::memcpy(blob.data() + 4, &lv_val, sizeof(lv_val));
        std::string b12_sub1, b12;
        appendBytesField(b12_sub1, 1, blob);
        appendBytesField(b12, 1, b12_sub1);
        appendBytesField(dbgi_inner, 12, b12);
        std::string f14;
        appendFloatField(f14, 12, 0.581758f);
        appendBytesField(dbgi_inner, 14, f14);
    }
    std::string dbgi_outer, dbgi_pkt;
    appendBytesField(dbgi_outer, 1, dbgi_inner);
    appendBytesField(dbgi_pkt, 2, dbgi_outer);
    const auto dbgi = osmo::parse_dbgi_packet(dbgi_pkt);
    ASSERT_TRUE(dbgi.has_value());
    EXPECT_EQ(dbgi->frame_timestamp_us, 3'561'096'366ULL);
    EXPECT_TRUE(dbgi->has_metered_lv);
    EXPECT_NEAR(dbgi->metered_lv, 13.8257f, 1e-4f);
    EXPECT_TRUE(dbgi->has_exposure_ratio);
    EXPECT_NEAR(dbgi->exposure_ratio, 0.581758f, 1e-4f);

    // 4. Verify EXIF APP1 roundtrip on a real JPEG against LichtFeld's core::exif parser.
    const auto tmp_dir = std::filesystem::temp_directory_path() / "lfs_osmo_exif_roundtrip_test";
    std::filesystem::create_directories(tmp_dir);
    const auto jpg_path = tmp_dir / "frame_lens1.jpg";
    auto rgb = lfs::core::Tensor::zeros({16, 16, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    lfs::core::save_image_u8(jpg_path, rgb, 95);

    const auto app1 = osmo::build_exif_app1_segment(tel->exposure.front(), 0);
    ASSERT_FALSE(app1.empty());
    ASSERT_TRUE(osmo::inject_jpeg_exif_app1(jpg_path, app1));

    const auto exif = lfs::core::photo_exif_for_training_image(jpg_path, tmp_dir, jpg_path.filename());
    ASSERT_TRUE(exif.exposure_ev.has_value());
    EXPECT_TRUE(exif.complete_exposure);
    const double expected_ev = std::log2((100000.0 / 596058624.0) / (2.5 * 2.5) * 1168.0);
    EXPECT_NEAR(*exif.exposure_ev, expected_ev, 1e-4);

    // Replacing existing EXIF with a +0.5 EV per-lens adjustment must update cleanly without duplicating APP1.
    auto adjusted = tel->exposure.front();
    adjusted.per_lens_ev_delta[1] = 0.5f;
    adjusted.has_per_lens_ev_delta[1] = true;
    const auto app1_adj = osmo::build_exif_app1_segment(adjusted, 1);
    ASSERT_TRUE(osmo::inject_jpeg_exif_app1(jpg_path, app1_adj));
    const auto ev_adj = lfs::core::exif_exposure_ev(jpg_path);
    ASSERT_TRUE(ev_adj.has_value());
    EXPECT_NEAR(*ev_adj, expected_ev + 0.5, 1e-3);

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

TEST(OsmoMetadataTest, Oq102ReadoutTimingCalmCurationAndRollingShutterExport) {
    using namespace lfs::slam;
    auto appendVarint = [](std::string& dst, uint64_t value) {
        do {
            uint8_t b = static_cast<uint8_t>(value & 0x7fu);
            value >>= 7;
            if (value)
                b |= 0x80u;
            dst.push_back(static_cast<char>(b));
        } while (value);
    };
    auto appendVarintField = [&](std::string& dst, uint32_t fnum, uint64_t value) {
        appendVarint(dst, (uint64_t(fnum) << 3) | 0u);
        appendVarint(dst, value);
    };
    auto appendBytesField = [&](std::string& dst, uint32_t fnum, std::string_view payload) {
        appendVarint(dst, (uint64_t(fnum) << 3) | 2u);
        appendVarint(dst, payload.size());
        dst.append(payload.data(), payload.size());
    };
    auto appendFloatField = [&](std::string& dst, uint32_t fnum, float value) {
        appendVarint(dst, (uint64_t(fnum) << 3) | 5u);
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int i = 0; i < 4; ++i)
            dst.push_back(static_cast<char>((bits >> (8 * i)) & 0xffu));
    };

    // 1. Verify OQ102 18.48 ms readout parsing (clip.f4 empty, clip.f11.f1=4813 ns/line, clip.f12.f2=3840 rows, clip.f10.f1=-275 us).
    {
        std::string head, clip, f8, f9, f10, f11, f12, pkt;
        appendBytesField(head, 1, "dvtm_OQ102.proto");
        appendBytesField(head, 10, "Osmo 360 II");
        appendVarintField(f8, 1, 1000u);
        appendFloatField(f9, 1, 29.970606f);
        appendVarintField(f10, 1, static_cast<uint64_t>(int64_t{-275}));
        appendVarintField(f11, 1, 4813u);
        appendVarintField(f12, 1, 3840u);
        appendVarintField(f12, 2, 3840u);
        appendBytesField(clip, 1, head);
        appendBytesField(clip, 4, "");
        appendBytesField(clip, 5, "");
        appendBytesField(clip, 8, f8);
        appendBytesField(clip, 9, f9);
        appendBytesField(clip, 10, f10);
        appendBytesField(clip, 11, f11);
        appendBytesField(clip, 12, f12);
        appendBytesField(pkt, 1, clip);

        const auto meta = osmo::parse(pkt, 3);
        EXPECT_FALSE(meta.has_sensor_readout);
        EXPECT_TRUE(meta.has_sensor_line_time);
        EXPECT_EQ(meta.sensor_line_time_ns, 4813u);
        EXPECT_TRUE(meta.has_sensor_timestamp_offset);
        EXPECT_EQ(meta.sensor_timestamp_offset_us, -275);
        EXPECT_TRUE(meta.has_sensor_readout_seconds);
        EXPECT_NEAR(meta.sensor_readout_seconds, 4813.0 * 3840.0 * 1e-9, 1e-9);

        // Telemetry accumulator must expose the same readout duration on packets with telemetry payloads.
        std::string fh, iso_m, cam_m, frame, pkt_with_frame = pkt;
        appendVarintField(fh, 1, 1u);
        appendVarintField(fh, 2, 1'000'000ULL);
        appendFloatField(iso_m, 1, 400.0f);
        appendBytesField(cam_m, 3, iso_m);
        appendBytesField(frame, 1, fh);
        appendBytesField(frame, 2, cam_m);
        appendBytesField(pkt_with_frame, 3, frame);
        const std::array<osmo::OsmoTelemetryPacket, 1> tel_pkts = {{{0.0, pkt_with_frame, 0}}};
        const auto tel = osmo::parse_telemetry_packets(tel_pkts, 3);
        ASSERT_TRUE(tel.has_value());
        EXPECT_NEAR(tel->sensor_readout_seconds, 4813.0 * 3840.0 * 1e-9, 1e-9);
    }
    // Fallback to clip.f4.f1 when clip.f11 is absent + clip.f5.f1 direction parsing.
    {
        std::string head, clip, f4, f5, f9, f12, pkt;
        appendBytesField(head, 1, "dvtm_OQ102.proto");
        appendVarintField(f4, 1, 15'000'000u);
        appendVarintField(f5, 1, 2u);
        appendFloatField(f9, 1, 30.0f);
        appendVarintField(f12, 1, 3840u);
        appendVarintField(f12, 2, 3840u);
        appendBytesField(clip, 1, head);
        appendBytesField(clip, 4, f4);
        appendBytesField(clip, 5, f5);
        appendBytesField(clip, 9, f9);
        appendBytesField(clip, 12, f12);
        appendBytesField(pkt, 1, clip);

        const auto meta = osmo::parse(pkt, 3);
        EXPECT_TRUE(meta.has_sensor_readout);
        EXPECT_EQ(meta.sensor_readout_time, 15'000'000u);
        EXPECT_TRUE(meta.has_sensor_read_direction);
        EXPECT_EQ(meta.sensor_read_direction, 2u);
        EXPECT_TRUE(meta.has_sensor_readout_seconds);
        EXPECT_NEAR(meta.sensor_readout_seconds, 0.015, 1e-9);
    }

    const auto tmp_root = std::filesystem::temp_directory_path() / "lfs_slam_rolling_shutter_export_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_root, ec);
    std::filesystem::create_directories(tmp_root / "src_imgs");

    auto dummy_rgb = lfs::core::Tensor::zeros({64, 64, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::array<std::filesystem::path, 3> img_paths = {
        tmp_root / "src_imgs" / "frame_000.jpg",
        tmp_root / "src_imgs" / "frame_001.jpg",
        tmp_root / "src_imgs" / "frame_002.jpg",
    };
    for (const auto& p : img_paths)
        lfs::core::save_image_u8(p, dummy_rgb, 95);

    // 2. Verify calm-frame RS curation prefers low-shear frames over rapidly panning neighbors.
    {
        Snapshot state;
        state.image_width = 640;
        state.image_height = 480;
        state.fx = 500.0;
        state.fy = 500.0;
        state.cx = 320.0;
        state.cy = 240.0;
        state.rolling_shutter_readout_s = 0.0121;
        state.rolling_shutter_residual_reduction = 0.09;

        // 4 spatial clusters of 2 frames each (identical sharpness): even IDs calm, odd IDs fast-panning.
        for (int cluster = 0; cluster < 4; ++cluster) {
            for (int pair = 0; pair < 2; ++pair) {
                CameraSample c;
                c.id = static_cast<uint32_t>(cluster * 2 + pair);
                c.timestamp = double(cluster) * 1.0 + double(pair) * 0.033;
                c.rotation = glm::dmat3(1.0);
                c.center = glm::dvec3(double(cluster) * 2.0 + double(pair) * 0.01, 0.0, 0.0);
                c.is_slam_keyframe = true;
                c.source_image_path = img_paths[0];
                c.sharpness = 100.0f;
                c.has_omega_camera = true;
                c.omega_from_gyro = true;
                c.omega_camera = (pair == 0) ? glm::dvec3(0.0, 0.02, 0.0) : glm::dvec3(0.0, 2.5, 0.0);
                state.cameras.push_back(std::move(c));
            }
        }

        DatasetFrameSelectionOptions opts;
        opts.enabled = true;
        opts.sharp_only = false;
        opts.spatial_select = false;
        opts.target_max_frames = 4;
        opts.use_tracked_trajectory = false;
        const auto bin_prop = proposeDatasetKeyframes(state, opts);
        ASSERT_EQ(bin_prop.selected_camera_ids.size(), 4u);
        for (const uint32_t id : bin_prop.selected_camera_ids)
            EXPECT_EQ(id % 2u, 0u) << "Temporal-bin curation should prefer calm frame over high-RS-shear neighbor";

        opts.spatial_select = true;
        const auto spatial_prop = proposeDatasetKeyframes(state, opts);
        ASSERT_EQ(spatial_prop.selected_camera_ids.size(), 4u);
        for (const uint32_t id : spatial_prop.selected_camera_ids)
            EXPECT_EQ(id % 2u, 0u) << "Spatial curation should prefer calm frame over high-RS-shear neighbor";
    }

    // 3. Verify sparse/0/rolling-shutter.json v1 emission + placement scaling + in-memory Camera RS handoff.

    Snapshot snap;
    snap.gravity_leveling = false;
    snap.image_width = 64;
    snap.image_height = 64;
    snap.fx = 50.0;
    snap.fy = 50.0;
    snap.cx = 31.5;
    snap.cy = 31.5;
    snap.rolling_shutter_readout_s = 0.0121;
    snap.rolling_shutter_residual_reduction = 0.085;
    snap.points = lfs::core::Tensor::from_vector(
        {0.0f, 0.0f, 5.0f, 1.0f, 0.0f, 5.0f, 0.0f, 1.0f, 5.0f}, {3, 3}, lfs::core::Device::CPU);
    snap.colors = lfs::core::Tensor::from_vector(
        {0.5f, 0.5f, 0.5f, 0.6f, 0.6f, 0.6f, 0.7f, 0.7f, 0.7f}, {3, 3}, lfs::core::Device::CPU);

    for (int i = 0; i < 3; ++i) {
        CameraSample c;
        c.id = static_cast<uint32_t>(i);
        c.timestamp = double(i) * 0.1;
        c.rotation = glm::dmat3(1.0);
        c.center = glm::dvec3(double(i) * 0.1, 0.0, 0.0); // 1.0 m/s along +X
        c.is_slam_keyframe = true;
        c.source_image_path = img_paths[size_t(i)];
        c.image_width = 64;
        c.image_height = 64;
        if (i < 2) {
            c.has_omega_camera = true;
            c.omega_from_gyro = true;
            c.omega_camera = glm::dvec3(0.0, 1.2, 0.0);
            c.has_velocity_camera = true;
            c.velocity_camera = glm::dvec3(0.5, 0.0, 0.0);
        }
        snap.cameras.push_back(std::move(c));
    }

    // Export with 2x uniform placement scale to verify velocity scales while omega stays invariant.
    glm::dmat4 scale2_transform(1.0);
    scale2_transform[0][0] = 2.0;
    scale2_transform[1][1] = 2.0;
    scale2_transform[2][2] = 2.0;
    scale2_transform[3] = glm::dvec4(1.0, -2.0, 3.0, 1.0);

    const auto colmap_dir = tmp_root / "colmap_out";
    DatasetExportOptions exp_opts;
    exp_opts.binary = true;
    exp_opts.output_transform = scale2_transform;
    exportColmapDataset(snap, colmap_dir, 1000, {}, nullptr, exp_opts);

    const auto sidecar_path = colmap_dir / "sparse" / "0" / "rolling-shutter.json";
    ASSERT_TRUE(lfs::core::native_fs::is_regular_file(sidecar_path));
    {
        std::ifstream in;
        ASSERT_TRUE(lfs::core::open_file_for_read(sidecar_path, std::ios::binary, in));
        const auto doc = nlohmann::json::parse(in);
        EXPECT_EQ(doc.at("version").get<int>(), 1);
        EXPECT_EQ(doc.at("pose_convention").get<std::string>(), "world_to_camera_colmap");
        ASSERT_EQ(doc.at("cameras").size(), 1u);
        const auto& cam0 = doc["cameras"][0];
        EXPECT_EQ(cam0.at("shutter_type").get<std::string>(), "ROLLING_TOP_TO_BOTTOM");
        EXPECT_EQ(cam0.at("motion_time_unit").get<std::string>(), "second");
        EXPECT_NEAR(cam0.at("readout_seconds")[0].get<double>(), 0.0, 1e-9);
        EXPECT_NEAR(cam0.at("readout_seconds")[1].get<double>(), 0.0121, 1e-9);
        EXPECT_NEAR(cam0.at("residual_reduction").get<double>(), 0.085, 1e-9);

        ASSERT_EQ(doc.at("views").size(), 3u);
        const auto& v0 = doc["views"][0];
        EXPECT_EQ(v0.at("angular_rate_source").get<std::string>(), "gyro");
        EXPECT_NEAR(v0.at("omega_camera")[1].get<double>(), 1.2, 1e-9);
        EXPECT_NEAR(v0.at("velocity_camera")[0].get<double>(), 1.0, 1e-9); // 0.5 * 2.0 placement scale
        EXPECT_TRUE(v0.contains("pose_start"));
        EXPECT_TRUE(v0.contains("pose_end"));

        // Verify pose_start & pose_end centers differ by velocity * span.
        const auto center_of = [](const nlohmann::json& p) {
            const glm::dquat q(p["qvec"][0].get<double>(), p["qvec"][1].get<double>(),
                               p["qvec"][2].get<double>(), p["qvec"][3].get<double>());
            const glm::dvec3 t(p["tvec"][0].get<double>(), p["tvec"][1].get<double>(), p["tvec"][2].get<double>());
            return -(glm::transpose(glm::mat3_cast(q)) * t);
        };
        const glm::dvec3 dc = center_of(v0["pose_end"]) - center_of(v0["pose_start"]);
        EXPECT_NEAR(dc.x, 1.0 * 0.0121, 1e-6);
        EXPECT_NEAR(dc.y, 0.0, 1e-6);
        EXPECT_NEAR(dc.z, 0.0, 1e-6);

        // View 2 lacked explicit kinematics -> finite-difference fallback must recover 1.0 * 2.0 = 2.0 m/s.
        const auto& v2 = doc["views"][2];
        EXPECT_EQ(v2.at("angular_rate_source").get<std::string>(), "sequence");
        EXPECT_NEAR(v2.at("velocity_camera")[0].get<double>(), 2.0, 1e-6);
    }

    // Roundtrip the emitted COLMAP + rolling-shutter.json through Layer 3's COLMAP loader!
    {
        auto loaded = lfs::io::read_colmap_cameras_and_images(colmap_dir, "images");
        ASSERT_TRUE(loaded.has_value());
        const auto& cams = std::get<0>(loaded->value);
        ASSERT_EQ(cams.size(), 3u);
        EXPECT_TRUE(cams[0]->has_rolling_shutter());
        EXPECT_EQ(cams[0]->shutter_type(), lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM);
        EXPECT_NEAR(cams[0]->rolling_shutter().readout_seconds, 0.0121f, 1e-6f);
        EXPECT_NEAR(cams[0]->rolling_shutter().omega_camera[1], 1.2f, 1e-5f);
        EXPECT_NEAR(cams[0]->rolling_shutter().velocity_camera[0], 1.0f, 1e-5f);
    }

    // Verify in-memory SLAM -> 3DGS handoff attaches RS directly onto core::Camera AND writes sidecar when persisted.
    const auto handoff_dir = tmp_root / "handoff_out";
    std::filesystem::create_directories(handoff_dir);
    const auto handoff = buildLoadedSceneFromSnapshot(
        snap, handoff_dir, {}, {}, nullptr, {}, /*persist_dataset=*/true, scale2_transform);
    ASSERT_TRUE(std::holds_alternative<lfs::io::LoadedScene>(handoff.load_result.data));
    const auto& scene = std::get<lfs::io::LoadedScene>(handoff.load_result.data);
    ASSERT_EQ(scene.cameras.size(), 3u);
    const auto& hc0 = scene.cameras[0];
    ASSERT_NE(hc0, nullptr);
    EXPECT_TRUE(hc0->has_rolling_shutter());
    EXPECT_EQ(hc0->shutter_type(), lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM);
    EXPECT_NEAR(hc0->rolling_shutter().readout_seconds, 0.0121f, 1e-6f);
    EXPECT_NEAR(hc0->rolling_shutter().omega_camera[1], 1.2f, 1e-5f);
    EXPECT_NEAR(hc0->rolling_shutter().velocity_camera[0], 1.0f, 1e-5f);
    EXPECT_TRUE(lfs::core::native_fs::is_regular_file(handoff_dir / "sparse" / "0" / "rolling-shutter.json"));

    // Global shutter (readout_s == 0) must omit rolling-shutter.json and leave cameras GLOBAL.
    snap.rolling_shutter_readout_s = 0.0;
    const auto gs_dir = tmp_root / "global_out";
    exportColmapDataset(snap, gs_dir, 1000);
    EXPECT_FALSE(lfs::core::native_fs::is_regular_file(gs_dir / "sparse" / "0" / "rolling-shutter.json"));

    std::filesystem::remove_all(tmp_root, ec);
}
