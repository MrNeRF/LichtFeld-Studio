/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "capture_motion.hpp"
#include "engine/optimizer.hpp"
#include "recording_calibration.hpp"
#include "recording_metadata.hpp"
#include "rig_frontend.hpp"
#include "vi_mcap.hpp"
#include "vi_metric_align.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <core/native_fs.hpp>
#include <gtest/gtest.h>
#include <stb_image_write.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <random>
#include <vector>

namespace lfs::slam {
    namespace {

        Eigen::Matrix3d expSo3(const Eigen::Vector3d& w) {
            const double ang = w.norm();
            if (ang < 1e-12)
                return Eigen::Matrix3d::Identity();
            return Eigen::AngleAxisd(ang, w / ang).toRotationMatrix();
        }

        std::array<double, 9> mat3ToArr(const Eigen::Matrix3d& m) {
            std::array<double, 9> a{};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    a[size_t(3 * r + c)] = m(r, c);
            return a;
        }

        // Smooth analytical 3D walking motion with 3-axis rotations and accelerations.
        void evalSyntheticMotion(double t, Eigen::Vector3d& p, Eigen::Vector3d& v, Eigen::Vector3d& a_world,
                                 Eigen::Matrix3d& R_w_i, Eigen::Vector3d& w_imu) {
            const double wx = 0.25, wy = 0.35, wz = 0.50;
            p = Eigen::Vector3d(
                4.0 * std::sin(wx * t) + 0.5 * std::cos(2.0 * wx * t),
                3.0 * std::cos(wy * t) + 0.4 * std::sin(2.0 * wy * t),
                1.2 + 0.12 * std::sin(wz * t));
            v = Eigen::Vector3d(
                4.0 * wx * std::cos(wx * t) - 1.0 * wx * std::sin(2.0 * wx * t),
                -3.0 * wy * std::sin(wy * t) + 0.8 * wy * std::cos(2.0 * wy * t),
                0.12 * wz * std::cos(wz * t));
            a_world = Eigen::Vector3d(
                -4.0 * wx * wx * std::sin(wx * t) - 2.0 * wx * wx * std::cos(2.0 * wx * t),
                -3.0 * wy * wy * std::cos(wy * t) - 1.6 * wy * wy * std::sin(2.0 * wy * t),
                -0.12 * wz * wz * std::sin(wz * t));
            const double roll = 0.15 * std::sin(0.6 * t);
            const double pitch = 0.12 * std::cos(0.45 * t);
            const double yaw = 0.4 * t + 0.3 * std::sin(0.3 * t);
            const double dr = 0.15 * 0.6 * std::cos(0.6 * t);
            const double dp = -0.12 * 0.45 * std::sin(0.45 * t);
            const double dy = 0.4 + 0.3 * 0.3 * std::cos(0.3 * t);

            const Eigen::Matrix3d Rz = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            const Eigen::Matrix3d Ry = Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()).toRotationMatrix();
            const Eigen::Matrix3d Rx = Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()).toRotationMatrix();
            R_w_i = Rz * Ry * Rx;

            w_imu = Eigen::Vector3d(dr, 0.0, 0.0) +
                    Rx.transpose() * Eigen::Vector3d(0.0, dp, 0.0) +
                    (Ry * Rx).transpose() * Eigen::Vector3d(0.0, 0.0, dy);
        }

        struct SyntheticCapture {
            std::vector<ViImuSample> imu;
            std::vector<ViKeyframePose> kfs;
            std::array<double, 9> R_c0_i{};
            std::array<double, 3> t_c0_i{};
            Eigen::Matrix3d R_c0_i_mat = Eigen::Matrix3d::Identity();
            Eigen::Vector3d t_c0_i_vec = Eigen::Vector3d::Zero();
        };

        SyntheticCapture buildSyntheticCapture(double duration_s, double kf_dt_s, double true_scale,
                                               double timeshift_s, const Eigen::Vector3d& bg_true,
                                               const Eigen::Vector3d& ba_true, double pos_noise_m = 0.0) {
            SyntheticCapture cap;
            const Eigen::Vector3d g_zup(0.0, 0.0, -9.80665);
            const Eigen::Matrix3d R_vis_zup = expSo3(Eigen::Vector3d(0.45, -0.65, 1.15));
            cap.R_c0_i_mat = Eigen::AngleAxisd(0.5 * std::numbers::pi, Eigen::Vector3d(0, 1, -1).normalized()).toRotationMatrix();
            cap.t_c0_i_vec = Eigen::Vector3d(0.020, 0.015, -0.016);
            cap.R_c0_i = mat3ToArr(cap.R_c0_i_mat);
            cap.t_c0_i = {cap.t_c0_i_vec.x(), cap.t_c0_i_vec.y(), cap.t_c0_i_vec.z()};

            constexpr double t_base = 10000.0;
            const int imu_hz = 250;
            const int n_imu = int(std::llround(duration_s * imu_hz));
            cap.imu.reserve(size_t(n_imu + 1));
            for (int i = 0; i <= n_imu; ++i) {
                const double t = double(i) / double(imu_hz);
                Eigen::Vector3d p, v, a_w, w_i;
                Eigen::Matrix3d R_w_i;
                evalSyntheticMotion(t, p, v, a_w, R_w_i, w_i);
                const Eigen::Vector3d a_imu = R_w_i.transpose() * (a_w - g_zup) + ba_true;
                const Eigen::Vector3d g_imu = w_i + bg_true;
                ViImuSample s;
                s.timestamp_ns = uint64_t(std::llround((t_base + t) * 1e9));
                s.accel_mps2 = {a_imu.x(), a_imu.y(), a_imu.z()};
                s.gyro_radps = {g_imu.x(), g_imu.y(), g_imu.z()};
                cap.imu.push_back(s);
            }

            std::mt19937 rng(42);
            std::normal_distribution<double> noise(0.0, pos_noise_m);
            const int n_kf = int(std::floor((duration_s - 2.0) / kf_dt_s));
            cap.kfs.reserve(size_t(n_kf + 1));
            for (int k = 0; k <= n_kf; ++k) {
                const double t_cam = 1.0 + double(k) * kf_dt_s;
                const double t_imu = t_cam + timeshift_s;
                Eigen::Vector3d p_i, v_i, a_w, w_i;
                Eigen::Matrix3d R_w_i;
                evalSyntheticMotion(t_imu, p_i, v_i, a_w, R_w_i, w_i);
                const Eigen::Matrix3d R_w_c0 = R_w_i * cap.R_c0_i_mat.transpose();
                Eigen::Vector3d p_w_c0 = p_i - R_w_c0 * cap.t_c0_i_vec;
                if (pos_noise_m > 0.0)
                    p_w_c0 += Eigen::Vector3d(noise(rng), noise(rng), noise(rng));
                const Eigen::Matrix3d R_vis_c0 = R_vis_zup * R_w_c0;
                const Eigen::Vector3d p_vis_c0 = (R_vis_zup * p_w_c0) / true_scale;
                cap.kfs.push_back({uint64_t(std::llround((t_base + t_cam) * 1e9)),
                                   mat3ToArr(R_vis_c0),
                                   {p_vis_c0.x(), p_vis_c0.y(), p_vis_c0.z()}});
            }
            return cap;
        }

    } // namespace

    TEST(SlamViMetricAlignTest, RecoversScaleGravityBiasesTimeshiftAndBridgesContinuous) {
        const Eigen::Vector3d bg_true(0.004, -0.006, 0.003);
        const Eigen::Vector3d ba_true(-0.08, 0.05, -0.06);
        constexpr double kShiftTrue = -0.0065;
        constexpr double kTrueScale = 3.7;

        const auto cap = buildSyntheticCapture(40.0, 0.2, kTrueScale, kShiftTrue, bg_true, ba_true);
        ViMetricAlignOptions opts;
        opts.refine_timeshift = true;
        const auto align = alignVisualInertialMetric(cap.kfs, cap.imu, cap.R_c0_i, cap.t_c0_i, opts);
        ASSERT_TRUE(align.valid);
        EXPECT_NEAR(align.timeshift_cam_imu_s, kShiftTrue, 0.0012);
        EXPECT_NEAR(align.metres_per_unit, kTrueScale, 0.005 * kTrueScale);
        EXPECT_NEAR(align.gyro_bias_radps[0], bg_true.x(), 5e-4);
        EXPECT_NEAR(align.gyro_bias_radps[1], bg_true.y(), 5e-4);
        EXPECT_NEAR(align.gyro_bias_radps[2], bg_true.z(), 5e-4);
        EXPECT_NEAR(align.accel_bias_mps2[0], ba_true.x(), 0.02);
        EXPECT_NEAR(align.accel_bias_mps2[1], ba_true.y(), 0.02);
        EXPECT_NEAR(align.accel_bias_mps2[2], ba_true.z(), 0.02);

        // Verify 30 Hz continuous-time IMU bridging.
        constexpr double t_base = 10000.0;
        std::vector<uint64_t> target_ts;
        for (int i = 0; i <= 1140; ++i)
            target_ts.push_back(uint64_t(std::llround((t_base + 1.0 + double(i) / 30.0) * 1e9)));
        const auto bridged = bridgeTrajectoryImu(cap.kfs, align, cap.imu, cap.R_c0_i, cap.t_c0_i, target_ts);
        ASSERT_EQ(bridged.size(), target_ts.size());

        auto trueCam0At = [&](double t_cam) {
            Eigen::Vector3d p_i, v_i, a_w, w_i;
            Eigen::Matrix3d R_w_i;
            evalSyntheticMotion(t_cam + kShiftTrue, p_i, v_i, a_w, R_w_i, w_i);
            const Eigen::Matrix3d R_w_c0 = R_w_i * cap.R_c0_i_mat.transpose();
            const Eigen::Vector3d p_w_c0 = p_i - R_w_c0 * cap.t_c0_i_vec;
            return std::pair{R_w_c0, p_w_c0};
        };
        const auto [R_gt0, p_gt0] = trueCam0At(bridged[60].timestamp_s - t_base);
        const Eigen::Quaterniond q_b0(bridged[60].quat_xyzw[3], bridged[60].quat_xyzw[0],
                                      bridged[60].quat_xyzw[1], bridged[60].quat_xyzw[2]);
        const Eigen::Matrix3d R_align = R_gt0 * q_b0.toRotationMatrix().transpose();
        const Eigen::Vector3d t_align = p_gt0 - R_align * Eigen::Vector3d(
                                                              bridged[60].position[0], bridged[60].position[1],
                                                              bridged[60].position[2]);
        double max_err = 0.0;
        for (size_t i = 30; i + 30 < bridged.size(); ++i) {
            const auto [R_gt, p_gt] = trueCam0At(bridged[i].timestamp_s - t_base);
            const Eigen::Vector3d p_est =
                R_align * Eigen::Vector3d(bridged[i].position[0], bridged[i].position[1], bridged[i].position[2]) +
                t_align;
            max_err = std::max(max_err, (p_est - p_gt).norm());
        }
        EXPECT_LT(max_err, 0.02);
    }

    TEST(SlamViMetricAlignTest, LongSequenceStrideTimeshiftAndScaleStayAccurate) {
        // N > 1000 keyframes exercises subsampled timeshift evaluation (stride >= 8).
        const Eigen::Vector3d bg_true(-0.003, 0.005, -0.002);
        const Eigen::Vector3d ba_true(0.03, -0.04, 0.02);
        constexpr double kShiftTrue = -0.011;
        constexpr double kTrueScale = 1.85;

        const auto cap = buildSyntheticCapture(220.0, 0.2, kTrueScale, kShiftTrue, bg_true, ba_true);
        ASSERT_GT(cap.kfs.size(), 1000u);

        ViMetricAlignOptions opts;
        opts.refine_timeshift = true;
        const auto align = alignVisualInertialMetric(cap.kfs, cap.imu, cap.R_c0_i, cap.t_c0_i, opts);
        ASSERT_TRUE(align.valid);
        EXPECT_NEAR(align.timeshift_cam_imu_s, kShiftTrue, 0.0015);
        EXPECT_NEAR(align.metres_per_unit, kTrueScale, 0.006 * kTrueScale);
    }

    TEST(SlamViMetricAlignTest, RobustToTeleportJumpOutliersAndVisualNoise) {
        const Eigen::Vector3d bg_true(0.002, -0.003, 0.001);
        const Eigen::Vector3d ba_true(-0.03, 0.02, -0.04);
        constexpr double kShiftTrue = -0.006;
        constexpr double kTrueScale = 2.4;

        auto cap = buildSyntheticCapture(50.0, 0.2, kTrueScale, kShiftTrue, bg_true, ba_true, /*pos_noise_m=*/0.005);
        // Inject two massive pose-teleport jumps (50 units) simulating an unverified relocalization jump.
        ASSERT_GT(cap.kfs.size(), 150u);
        cap.kfs[60].p_w_c0[0] += 50.0;
        cap.kfs[120].p_w_c0[1] -= 45.0;

        ViMetricAlignOptions opts;
        opts.refine_timeshift = true;
        const auto align = alignVisualInertialMetric(cap.kfs, cap.imu, cap.R_c0_i, cap.t_c0_i, opts);
        ASSERT_TRUE(align.valid);
        EXPECT_NEAR(align.metres_per_unit, kTrueScale, 0.015 * kTrueScale);

        // Verify bridgeTrajectoryImu filters a short mis-registered burst (4 KFs shifted +4.5m)
        // and bridges across it smoothly via IMU without emitting any teleport spike.
        for (int b = 80; b <= 83; ++b)
            cap.kfs[size_t(b)].p_w_c0[0] += 4.5 / kTrueScale;
        std::vector<uint64_t> burst_ts;
        for (int i = 0; i <= 180; ++i)
            burst_ts.push_back(uint64_t(std::llround((10000.0 + 15.0 + double(i) / 30.0) * 1e9)));
        const auto bridged_burst =
            bridgeTrajectoryImu(cap.kfs, align, cap.imu, cap.R_c0_i, cap.t_c0_i, burst_ts);
        ASSERT_EQ(bridged_burst.size(), burst_ts.size());
        double max_step_m = 0.0;
        for (size_t i = 1; i < bridged_burst.size(); ++i) {
            const Eigen::Vector3d p0(bridged_burst[i - 1].position[0], bridged_burst[i - 1].position[1],
                                     bridged_burst[i - 1].position[2]);
            const Eigen::Vector3d p1(bridged_burst[i].position[0], bridged_burst[i].position[1],
                                     bridged_burst[i].position[2]);
            max_step_m = std::max(max_step_m, (p1 - p0).norm());
        }
        EXPECT_LT(max_step_m, 0.25);
    }

    TEST(SlamViMetricAlignTest, HandlesDegenerateAndEmptyInputsGracefully) {
        std::vector<ViKeyframePose> empty_kfs;
        std::vector<ViImuSample> empty_imu;
        const std::array<double, 9> eye{1, 0, 0, 0, 1, 0, 0, 0, 1};
        const std::array<double, 3> zero{0, 0, 0};
        EXPECT_FALSE(alignVisualInertialMetric(empty_kfs, empty_imu, eye, zero).valid);

        std::vector<TumPose> empty_traj;
        std::vector<std::array<double, 3>> empty_lms;
        std::vector<int> empty_tracks;
        ViPoseStamped init_pose;
        EXPECT_FALSE(localizeToFloorplan("/nonexistent/floorplan.png", empty_traj, empty_lms, empty_tracks, init_pose).valid);
    }

    TEST(SlamViMetricAlignTest, FloorplanLocalizationRecoversPerturbedPoseWithClutter) {
        constexpr int W = 1600, H = 1600;
        std::vector<uint8_t> img(size_t(W) * size_t(H), 255);
        auto drawWall = [&](double x0, double y0, double x1, double y1, double half_thick = 0.08) {
            const int c0 = std::clamp(int((std::min(x0, x1) - half_thick) / 0.01), 0, W - 1);
            const int c1 = std::clamp(int((std::max(x0, x1) + half_thick) / 0.01), 0, W - 1);
            const int r0 = std::clamp(H - 1 - int((std::max(y0, y1) + half_thick) / 0.01), 0, H - 1);
            const int r1 = std::clamp(H - 1 - int((std::min(y0, y1) - half_thick) / 0.01), 0, H - 1);
            for (int r = r0; r <= r1; ++r)
                for (int c = c0; c <= c1; ++c)
                    img[size_t(r) * size_t(W) + size_t(c)] = 0;
        };
        drawWall(2, 2, 14, 2);
        drawWall(2, 14, 14, 14);
        drawWall(2, 2, 2, 14);
        drawWall(14, 2, 14, 14);
        drawWall(8, 2, 8, 9);
        drawWall(5, 8, 5, 8, 0.35);

        const auto tmp_png = std::filesystem::temp_directory_path() / "test_slam_floorplan_synth.png";
        ASSERT_NE(stbi_write_png(tmp_png.string().c_str(), W, H, 1, img.data(), W), 0);

        std::vector<Eigen::Vector3d> true_traj;
        for (int i = 0; i < 80; ++i) {
            const double ang = 2.0 * std::numbers::pi * double(i) / 80.0;
            true_traj.emplace_back(8.0 + 3.5 * std::cos(ang), 8.0 + 3.5 * std::sin(ang), 1.3);
        }
        std::vector<Eigen::Vector3d> true_lms;
        auto addWallPts = [&](double x0, double y0, double x1, double y1, int n_along) {
            for (int i = 0; i <= n_along; ++i) {
                const double u = double(i) / double(n_along);
                const double x = x0 + u * (x1 - x0);
                const double y = y0 + u * (y1 - y0);
                for (int iz = 0; iz < 6; ++iz)
                    true_lms.emplace_back(x, y, 0.5 + 0.32 * double(iz));
            }
        };
        addWallPts(2.08, 2.08, 13.92, 2.08, 60);
        addWallPts(2.08, 13.92, 13.92, 13.92, 60);
        addWallPts(2.08, 2.08, 2.08, 13.92, 60);
        addWallPts(13.92, 2.08, 13.92, 13.92, 60);
        addWallPts(7.92, 2.08, 7.92, 9.0, 40);
        addWallPts(8.08, 2.08, 8.08, 9.0, 40);
        // Temporary unmapped partition & low clutter.
        addWallPts(11.0, 4.0, 11.0, 9.0, 20);
        for (int i = 0; i < 80; ++i)
            true_lms.emplace_back(4.5 + 0.06 * double(i), 5.5, 0.8 + 0.04 * double(i % 4));

        const double slam_yaw = 0.65;
        const double slam_scale = 1.008;
        const Eigen::Matrix3d R_slam_map = Eigen::AngleAxisd(slam_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        const Eigen::Vector3d t_slam_map(-2.5, 3.2, 0.0);

        std::vector<TumPose> slam_poses;
        for (size_t i = 0; i < true_traj.size(); ++i) {
            const Eigen::Vector3d ps = (R_slam_map * true_traj[i] + t_slam_map) / slam_scale;
            const Eigen::Quaterniond qs(R_slam_map);
            slam_poses.push_back({10005.0 + 0.5 * double(i), {ps.x(), ps.y(), ps.z()}, {qs.x(), qs.y(), qs.z(), qs.w()}});
        }
        std::vector<std::array<double, 3>> lms_slam;
        std::vector<int> tracks;
        for (const auto& pt : true_lms) {
            const Eigen::Vector3d ps = (R_slam_map * pt + t_slam_map) / slam_scale;
            lms_slam.push_back({ps.x(), ps.y(), ps.z()});
            tracks.push_back(6);
        }

        ViPoseStamped init_pose;
        init_pose.timestamp_ns = 10005'000'000'000ULL;
        init_pose.frame_id = "floorplan";
        init_pose.position = {true_traj[0].x() + 0.22, true_traj[0].y() - 0.18, true_traj[0].z()};
        const Eigen::Quaterniond q_noisy(Eigen::AngleAxisd(2.2 * std::numbers::pi / 180.0, Eigen::Vector3d::UnitZ()));
        init_pose.quat_xyzw = {q_noisy.x(), q_noisy.y(), q_noisy.z(), q_noisy.w()};

        FloorplanLocalizationOptions fopts;
        fopts.resolution_m_per_px = 0.01;
        const auto res = localizeToFloorplan(tmp_png, slam_poses, lms_slam, tracks, init_pose, fopts);
        std::error_code ec;
        std::filesystem::remove(tmp_png, ec);

        ASSERT_TRUE(res.valid);
        ASSERT_EQ(res.localized_poses.size(), true_traj.size());
        double err_sq = 0.0;
        for (size_t i = 0; i < true_traj.size(); ++i) {
            const double ex = res.localized_poses[i].position[0] - true_traj[i].x();
            const double ey = res.localized_poses[i].position[1] - true_traj[i].y();
            err_sq += ex * ex + ey * ey;
        }
        const double rmse_2d = std::sqrt(err_sq / double(true_traj.size()));
        EXPECT_LT(rmse_2d, 0.08);
    }

    TEST(SlamViMetricAlignTest, FloorplanLocalizationRejectsClutteredDrift) {
        constexpr int W = 1200, H = 1200;
        std::vector<uint8_t> img(size_t(W) * size_t(H), 255);
        for (int r = 100; r <= 1100; ++r) {
            img[size_t(r) * W + 100] = 0;
            img[size_t(r) * W + 1100] = 0;
        }
        for (int c = 100; c <= 1100; ++c) {
            img[100u * W + size_t(c)] = 0;
            img[1100u * W + size_t(c)] = 0;
        }
        const auto tmp_png = std::filesystem::temp_directory_path() / "test_slam_floorplan_clutter.png";
        ASSERT_NE(stbi_write_png(tmp_png.string().c_str(), W, H, 1, img.data(), W), 0);

        std::vector<TumPose> slam_poses;
        for (int i = 0; i < 40; ++i)
            slam_poses.push_back({10005.0 + 0.5 * double(i), {6.0, 3.0 + 0.12 * double(i), 1.3}, {0, 0, 0, 1}});
        std::vector<std::array<double, 3>> lms;
        std::vector<int> tracks;
        for (int i = 0; i <= 40; ++i) {
            for (int iz = 0; iz < 6; ++iz) {
                lms.push_back({1.45, 2.0 + 0.2 * double(i), 0.5 + 0.35 * double(iz)});
                tracks.push_back(6);
                lms.push_back({4.8, 2.0 + 0.2 * double(i), 0.5 + 0.35 * double(iz)});
                tracks.push_back(6);
                lms.push_back({7.2, 2.0 + 0.2 * double(i), 0.5 + 0.35 * double(iz)});
                tracks.push_back(6);
            }
        }
        ViPoseStamped init_pose;
        init_pose.timestamp_ns = 10005'000'000'000ULL;
        init_pose.position = {6.0, 3.0, 1.3};
        init_pose.quat_xyzw = {0, 0, 0, 1};

        FloorplanLocalizationOptions fopts;
        fopts.resolution_m_per_px = 0.01;
        const auto res = localizeToFloorplan(tmp_png, slam_poses, lms, tracks, init_pose, fopts);
        std::error_code ec;
        std::filesystem::remove(tmp_png, ec);
        ASSERT_TRUE(res.valid);
        EXPECT_LE(res.init_pose_shift_m, 0.301);
        EXPECT_NEAR(res.localized_poses.front().position[0], 6.0, 0.31);
        EXPECT_NEAR(res.localized_poses.front().position[1], 3.0, 0.31);
    }

    TEST(SlamViMetricAlignTest, FloorplanLocalizationStandoffDoesNotBiasScale) {
        constexpr int W = 1600, H = 1600;
        std::vector<uint8_t> img(size_t(W) * size_t(H), 255);
        auto drawWall = [&](double x0, double y0, double x1, double y1, double half_thick = 0.08) {
            const int c0 = std::clamp(int((std::min(x0, x1) - half_thick) / 0.01), 0, W - 1);
            const int c1 = std::clamp(int((std::max(x0, x1) + half_thick) / 0.01), 0, W - 1);
            const int r0 = std::clamp(H - 1 - int((std::max(y0, y1) + half_thick) / 0.01), 0, H - 1);
            const int r1 = std::clamp(H - 1 - int((std::min(y0, y1) - half_thick) / 0.01), 0, H - 1);
            for (int r = r0; r <= r1; ++r)
                for (int c = c0; c <= c1; ++c)
                    img[size_t(r) * size_t(W) + size_t(c)] = 0;
        };
        drawWall(2, 2, 14, 2);
        drawWall(2, 14, 14, 14);
        drawWall(2, 2, 2, 14);
        drawWall(14, 2, 14, 14);
        // Interior partition and pillar break outer-box scale/standoff collinearity.
        drawWall(8, 2, 8, 10);
        drawWall(5, 8, 5, 11, 0.30);

        const auto tmp_png = std::filesystem::temp_directory_path() / "test_slam_floorplan_standoff.png";
        ASSERT_NE(stbi_write_png(tmp_png.string().c_str(), W, H, 1, img.data(), W), 0);

        std::vector<TumPose> slam_poses;
        for (int i = 0; i < 60; ++i) {
            const double ang = 2.0 * std::numbers::pi * double(i) / 60.0;
            slam_poses.push_back(
                {10005.0 + 0.5 * double(i), {8.0 + 3.0 * std::cos(ang), 8.0 + 3.0 * std::sin(ang), 1.3}, {0, 0, 0, 1}});
        }

        // Wall landmarks sit 2.5 cm inside free space in front of each CAD wall face.
        constexpr double kStandoff = 0.025;
        std::vector<std::array<double, 3>> lms;
        std::vector<std::array<double, 2>> dirs;
        std::vector<int> tracks;
        auto addWallPts = [&](double x0, double y0, double x1, double y1, double nx, double ny, int n_along) {
            for (int i = 0; i <= n_along; ++i) {
                const double u = double(i) / double(n_along);
                const double x = x0 + u * (x1 - x0);
                const double y = y0 + u * (y1 - y0);
                for (int iz = 0; iz < 6; ++iz) {
                    lms.push_back({x, y, 0.55 + 0.28 * double(iz)});
                    dirs.push_back({nx, ny});
                    tracks.push_back(6);
                }
            }
        };
        addWallPts(2.08 + kStandoff, 2.5, 2.08 + kStandoff, 13.5, 1.0, 0.0, 80);
        addWallPts(13.92 - kStandoff, 2.5, 13.92 - kStandoff, 13.5, -1.0, 0.0, 80);
        addWallPts(2.5, 2.08 + kStandoff, 13.5, 2.08 + kStandoff, 0.0, 1.0, 80);
        addWallPts(2.5, 13.92 - kStandoff, 13.5, 13.92 - kStandoff, 0.0, -1.0, 80);
        addWallPts(7.92 - kStandoff, 2.5, 7.92 - kStandoff, 9.6, -1.0, 0.0, 60);
        addWallPts(8.08 + kStandoff, 2.5, 8.08 + kStandoff, 9.6, 1.0, 0.0, 60);
        addWallPts(4.70 - kStandoff, 8.2, 4.70 - kStandoff, 10.8, -1.0, 0.0, 30);
        addWallPts(5.30 + kStandoff, 8.2, 5.30 + kStandoff, 10.8, 1.0, 0.0, 30);

        ViPoseStamped init_pose;
        init_pose.timestamp_ns = 10005'000'000'000ULL;
        init_pose.position = {slam_poses[0].position[0] + 0.05, slam_poses[0].position[1] - 0.04, 1.3};
        init_pose.quat_xyzw = {0, 0, 0, 1};

        FloorplanLocalizationOptions fopts;
        fopts.resolution_m_per_px = 0.01;
        const auto res = localizeToFloorplan(tmp_png, slam_poses, lms, tracks, init_pose, fopts, dirs);
        std::error_code ec;
        std::filesystem::remove(tmp_png, ec);

        ASSERT_TRUE(res.valid);
        EXPECT_GE(res.surfels_used, 40u);
        EXPECT_NEAR(res.scale, 1.0, 0.0025);
        EXPECT_GT(res.wall_standoff_m, 0.010);
        double err_sq = 0.0;
        for (size_t i = 0; i < slam_poses.size(); ++i) {
            const double ex = res.localized_poses[i].position[0] - slam_poses[i].position[0];
            const double ey = res.localized_poses[i].position[1] - slam_poses[i].position[1];
            err_sq += ex * ex + ey * ey;
        }
        EXPECT_LT(std::sqrt(err_sq / double(slam_poses.size())), 0.03);
    }

    TEST(SlamViMetricAlignTest, FloorplanLocalizationViewingDirectionPreventsBackFaceLock) {
        constexpr int W = 1600, H = 1600;
        std::vector<uint8_t> img(size_t(W) * size_t(H), 255);
        auto drawWall = [&](double x0, double y0, double x1, double y1, double half_thick = 0.06) {
            const int c0 = std::clamp(int((std::min(x0, x1) - half_thick) / 0.01), 0, W - 1);
            const int c1 = std::clamp(int((std::max(x0, x1) + half_thick) / 0.01), 0, W - 1);
            const int r0 = std::clamp(H - 1 - int((std::max(y0, y1) + half_thick) / 0.01), 0, H - 1);
            const int r1 = std::clamp(H - 1 - int((std::min(y0, y1) - half_thick) / 0.01), 0, H - 1);
            for (int r = r0; r <= r1; ++r)
                for (int c = c0; c <= c1; ++c)
                    img[size_t(r) * size_t(W) + size_t(c)] = 0;
        };
        drawWall(2, 2, 14, 2);
        drawWall(2, 14, 14, 14);
        drawWall(2, 2, 2, 14);
        drawWall(8, 2, 8, 14);

        const auto tmp_png = std::filesystem::temp_directory_path() / "test_slam_floorplan_backface.png";
        ASSERT_NE(stbi_write_png(tmp_png.string().c_str(), W, H, 1, img.data(), W), 0);

        std::vector<TumPose> slam_poses;
        for (int i = 0; i < 60; ++i) {
            const double ang = 2.0 * std::numbers::pi * double(i) / 60.0;
            slam_poses.push_back(
                {10005.0 + 0.5 * double(i), {5.0 + 1.4 * std::cos(ang), 8.0 + 3.0 * std::sin(ang), 1.3}, {0, 0, 0, 1}});
        }

        std::vector<std::array<double, 3>> lms;
        std::vector<std::array<double, 2>> dirs;
        std::vector<int> tracks;
        auto addWallPts = [&](double x0, double y0, double x1, double y1, double nx, double ny, int n_along) {
            for (int i = 0; i <= n_along; ++i) {
                const double u = double(i) / double(n_along);
                const double x = x0 + u * (x1 - x0);
                const double y = y0 + u * (y1 - y0);
                for (int iz = 0; iz < 6; ++iz) {
                    lms.push_back({x, y, 0.55 + 0.28 * double(iz)});
                    dirs.push_back({nx, ny});
                    tracks.push_back(6);
                }
            }
        };
        addWallPts(7.94, 2.5, 7.94, 13.5, -1.0, 0.0, 80);
        addWallPts(2.06, 2.5, 2.06, 13.5, 1.0, 0.0, 80);
        addWallPts(2.4, 2.06, 7.6, 2.06, 0.0, 1.0, 50);
        addWallPts(2.4, 13.94, 7.6, 13.94, 0.0, -1.0, 50);

        // Shift initial pose across the 12 cm partition wall onto its back face (+16 cm in X).
        ViPoseStamped init_pose;
        init_pose.timestamp_ns = 10005'000'000'000ULL;
        init_pose.position = {slam_poses[0].position[0] + 0.16, slam_poses[0].position[1] - 0.06, 1.3};
        init_pose.quat_xyzw = {0, 0, 0, 1};

        FloorplanLocalizationOptions fopts;
        fopts.resolution_m_per_px = 0.01;
        fopts.optimize_scale = false;
        const auto res = localizeToFloorplan(tmp_png, slam_poses, lms, tracks, init_pose, fopts, dirs);
        std::error_code ec;
        std::filesystem::remove(tmp_png, ec);

        ASSERT_TRUE(res.valid);
        EXPECT_GE(res.surfels_used, 40u);
        double err_sq = 0.0;
        for (size_t i = 0; i < slam_poses.size(); ++i) {
            const double ex = res.localized_poses[i].position[0] - slam_poses[i].position[0];
            const double ey = res.localized_poses[i].position[1] - slam_poses[i].position[1];
            err_sq += ex * ex + ey * ey;
        }
        EXPECT_LT(std::sqrt(err_sq / double(slam_poses.size())), 0.04);
    }

    TEST(SlamBaImuTripletTest, RecoversMetricScaleFromPerturbedInitialPoses) {
        // Build a synthetic 12-pose metric trajectory + landmarks and verify that BaImuTripletPrior
        // pulls a 15% scale-perturbed pose graph back to exact metric scale 1.0!
        using namespace lfs::slam::engine;
        const Eigen::Vector3d g_zup(0.0, 0.0, -9.80665);
        constexpr int N = 12;
        constexpr double dt = 0.5;
        std::vector<Eigen::Vector3d> true_c(N);
        std::vector<Eigen::Matrix3d> true_R_cw(N);
        for (int i = 0; i < N; ++i) {
            Eigen::Vector3d p, v, a_w, w_i;
            Eigen::Matrix3d R_w_i;
            evalSyntheticMotion(1.0 + double(i) * dt, p, v, a_w, R_w_i, w_i);
            true_c[size_t(i)] = p;
            true_R_cw[size_t(i)] = R_w_i.transpose();
        }

        // Exact triplet IMU terms satisfy:
        // alpha_a*c_a + alpha_b*c_b + alpha_c*c_c + R_a^T*v_a + R_b^T*v_b + R_c^T*v_c - g_term = 0.
        std::vector<BaImuTripletPrior> triplets;
        for (int i = 0; i + 2 < N; ++i) {
            const double aa = 1.0 / dt;
            const double ab = -(1.0 / dt + 1.0 / dt);
            const double ac = 1.0 / dt;
            const Eigen::Vector3d g_term = 0.5 * g_zup * (2.0 * dt);
            const Eigen::Vector3d acc_w = aa * true_c[size_t(i)] + ab * true_c[size_t(i + 1)] +
                                          ac * true_c[size_t(i + 2)] - g_term;
            // Encode exact IMU acceleration into v_a (in pose a's frame): R_a^T * v_a = -acc_w.
            const Eigen::Vector3d v_a = -true_R_cw[size_t(i)] * acc_w;
            triplets.push_back({i, i + 1, i + 2, aa, ab, ac, v_a, Eigen::Vector3d::Zero(),
                                Eigen::Vector3d::Zero(), g_term, 1.0 / (0.02 * 0.02), 10.0});
        }

        // Perturb pose centers by 1.15x scale while anchoring pose 0 and exact relative rotations.
        std::vector<BaPose> ba_poses;
        std::vector<BaRelRotPrior> rot_priors;
        for (int i = 0; i < N; ++i) {
            const Eigen::Vector3d c_pert = true_c[0] + 1.15 * (true_c[size_t(i)] - true_c[0]);
            const Eigen::Matrix3d& R = true_R_cw[size_t(i)];
            ba_poses.push_back({uint32_t(i + 1), SE3(R, -(R * c_pert)), i == 0});
            if (i > 0) {
                const Eigen::Matrix3d dR = true_R_cw[size_t(i)] * true_R_cw[size_t(i - 1)].transpose();
                rot_priors.push_back({i - 1, i, dR, 1.0 / (1e-3 * 1e-3), 10.0});
            }
        }
        // Create a dummy pinhole camera + synthetic points observed across all poses to provide visual rays.
        Calibration cal;
        cal.width = 800;
        cal.height = 600;
        cal.fx = 500.0;
        cal.fy = 500.0;
        cal.cx = 400.0;
        cal.cy = 300.0;
        const CameraModel cam = CameraModel::fromMono(cal);

        std::vector<BaPoint> ba_points;
        std::vector<BaEdge> ba_edges;
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> u_xy(-2.5, 2.5), u_d(2.0, 8.0);
        for (int p = 0; p < 160; ++p) {
            const int ref_i = p % N;
            const Eigen::Vector3d p_cam(u_xy(rng), u_xy(rng), u_d(rng));
            const Eigen::Vector3d X_true = true_c[size_t(ref_i)] + true_R_cw[size_t(ref_i)].transpose() * p_cam;
            std::vector<std::pair<int, Eigen::Vector2d>> obs;
            for (int i = 0; i < N; ++i) {
                const Eigen::Vector3d pc = true_R_cw[size_t(i)] * (X_true - true_c[size_t(i)]);
                Eigen::Vector2d uv;
                if (pc.z() > 0.5 && cam.projectRig(0u, pc, uv, true))
                    obs.emplace_back(i, uv);
            }
            if (obs.size() < 3)
                continue;
            const int pidx = int(ba_points.size());
            const Eigen::Vector3d X_pert = true_c[0] + 1.15 * (X_true - true_c[0]);
            ba_points.push_back({uint32_t(p + 1), X_pert, false});
            for (const auto& [pi, uv] : obs)
                ba_edges.push_back({pi, pidx, 0u, 0u, uv, 1.0, false});
        }
        ASSERT_GE(ba_points.size(), 25u);

        BaOptions opts;
        opts.max_iterations = 25;
        opts.second_pass_iterations = 10;
        opts.initial_lambda = 1e-4;
        std::stop_token stop;
        const auto stats = optimizeBundleAdjustment(
            cam, ba_poses, ba_points, ba_edges, rot_priors, opts, stop, nullptr, {}, {}, {}, triplets);
        ASSERT_TRUE(stats.applied);

        double true_span = 0.0, opt_span = 0.0;
        for (int i = 1; i < N; ++i) {
            true_span += (true_c[size_t(i)] - true_c[size_t(i - 1)]).norm();
            opt_span += (ba_poses[size_t(i)].pose_cw.center() - ba_poses[size_t(i - 1)].pose_cw.center()).norm();
        }
        EXPECT_NEAR(opt_span / true_span, 1.0, 0.01);
    }

    TEST(SlamViMetricAlignTest, BridgeTrajectoryRespectsCustomGravityMagnitude) {
        const Eigen::Vector3d bg_true(0.001, -0.002, 0.0015);
        const Eigen::Vector3d ba_true(0.02, -0.03, 0.01);
        constexpr double kShiftTrue = -0.004;
        constexpr double kTrueScale = 1.5;
        constexpr double kCustomG = 9.818;

        // Build synthetic capture with custom local gravity magnitude.
        SyntheticCapture cap = buildSyntheticCapture(30.0, 0.2, kTrueScale, kShiftTrue, bg_true, ba_true);
        // Shift accel along gravity by (kCustomG - 9.80665) in body frame by regenerating imu samples cleanly.
        constexpr double t_base = 10000.0;
        const Eigen::Vector3d g_custom(0.0, 0.0, -kCustomG);
        cap.imu.clear();
        for (int i = 0; i <= 30 * 250; ++i) {
            const double t = double(i) / 250.0;
            Eigen::Vector3d p, v, a_w, w_i;
            Eigen::Matrix3d R_w_i;
            evalSyntheticMotion(t, p, v, a_w, R_w_i, w_i);
            const Eigen::Vector3d a_imu = R_w_i.transpose() * (a_w - g_custom) + ba_true;
            const Eigen::Vector3d g_imu = w_i + bg_true;
            ViImuSample s;
            s.timestamp_ns = uint64_t(std::llround((t_base + t) * 1e9));
            s.accel_mps2 = {a_imu.x(), a_imu.y(), a_imu.z()};
            s.gyro_radps = {g_imu.x(), g_imu.y(), g_imu.z()};
            cap.imu.push_back(s);
        }

        ViMetricAlignOptions opts;
        opts.refine_timeshift = true;
        opts.gravity_magnitude = kCustomG;
        const auto align = alignVisualInertialMetric(cap.kfs, cap.imu, cap.R_c0_i, cap.t_c0_i, opts);
        ASSERT_TRUE(align.valid);
        const Eigen::Vector3d g_out(align.gravity_world[0], align.gravity_world[1], align.gravity_world[2]);
        EXPECT_NEAR(g_out.norm(), kCustomG, 1e-4);

        std::vector<uint64_t> target_ts;
        for (int i = 0; i <= 600; ++i)
            target_ts.push_back(uint64_t(std::llround((t_base + 1.0 + double(i) / 30.0) * 1e9)));
        const auto bridged = bridgeTrajectoryImu(cap.kfs, align, cap.imu, cap.R_c0_i, cap.t_c0_i, target_ts);
        ASSERT_EQ(bridged.size(), target_ts.size());
        EXPECT_LT(align.pos_residual_rms_m, 0.01);
    }

    TEST(SlamViMcapRos2CdrTest, DecodesRos2CdrStreamsRejectsInvalidCdrSkipsCorruptPairAndQualifies200HzImu) {
        auto append_le = [](std::vector<uint8_t>& buf, auto val) {
            const size_t off = buf.size();
            buf.resize(off + sizeof(val));
            std::memcpy(buf.data() + off, &val, sizeof(val));
        };
        auto append_str = [&](std::vector<uint8_t>& buf, const std::string& s) {
            append_le(buf, static_cast<uint32_t>(s.size()));
            buf.insert(buf.end(), s.begin(), s.end());
        };
        auto append_record = [&](std::vector<uint8_t>& buf, uint8_t op, const std::vector<uint8_t>& body) {
            append_le(buf, op);
            append_le(buf, static_cast<uint64_t>(body.size()));
            buf.insert(buf.end(), body.begin(), body.end());
        };
        auto cdr_align = [](std::vector<uint8_t>& buf, size_t a) {
            const size_t rem = (buf.size() - 4) % a;
            if (rem != 0)
                buf.resize(buf.size() + (a - rem), 0);
        };
        auto cdr_write_str = [&](std::vector<uint8_t>& buf, const std::string& s) {
            cdr_align(buf, 4);
            append_le(buf, static_cast<uint32_t>(s.size() + 1));
            buf.insert(buf.end(), s.begin(), s.end());
            buf.push_back(0);
        };
        auto encode_cdr_image = [&](int32_t sec, uint32_t nsec, const std::vector<uint8_t>& img_bytes,
                                    bool little_endian = true) {
            std::vector<uint8_t> b{0x00, static_cast<uint8_t>(little_endian ? 0x01 : 0x00), 0x00, 0x00};
            append_le(b, sec);
            append_le(b, nsec);
            cdr_write_str(b, "cam");
            cdr_write_str(b, "png");
            cdr_align(b, 4);
            append_le(b, static_cast<uint32_t>(img_bytes.size()));
            b.insert(b.end(), img_bytes.begin(), img_bytes.end());
            return b;
        };
        auto encode_cdr_imu = [&](int32_t sec, uint32_t nsec, const std::array<double, 3>& gyro,
                                  const std::array<double, 3>& accel, bool little_endian = true) {
            std::vector<uint8_t> b{0x00, static_cast<uint8_t>(little_endian ? 0x01 : 0x00), 0x00, 0x00};
            append_le(b, sec);
            append_le(b, nsec);
            cdr_write_str(b, "imu");
            cdr_align(b, 8);
            for (int i = 0; i < 13; ++i)
                append_le(b, 0.0);
            for (double v : gyro)
                append_le(b, v);
            for (int i = 0; i < 9; ++i)
                append_le(b, 0.0);
            for (double v : accel)
                append_le(b, v);
            for (int i = 0; i < 9; ++i)
                append_le(b, 0.0);
            return b;
        };

        // Synthesize a tiny valid 16x12 RGB PNG in memory.
        std::vector<uint8_t> rgb(16u * 12u * 3u, 128u);
        std::vector<uint8_t> valid_png;
        auto png_cb = [](void* ctx, void* data, int size) {
            auto* v = static_cast<std::vector<uint8_t>*>(ctx);
            const auto* p = static_cast<const uint8_t*>(data);
            v->insert(v->end(), p, p + size);
        };
        ASSERT_NE(stbi_write_png_to_func(png_cb, &valid_png, 16, 12, 3, rgb.data(), 16 * 3), 0);
        ASSERT_GT(valid_png.size(), 16u);
        const std::vector<uint8_t> corrupt_bytes{0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02};

        struct Msg {
            uint16_t ch = 0;
            uint64_t ts = 0;
            std::vector<uint8_t> data;
        };
        std::vector<Msg> msgs;
        constexpr uint64_t t0 = 100'000'000'000ULL;
        // 3 synchronized camera pairs: pair 0 valid, pair 1 corrupt image payload, pair 2 valid with (0,0) CDR header ts.
        msgs.push_back({1, t0 + 0, encode_cdr_image(100, 0, valid_png)});
        msgs.push_back({2, t0 + 1'000'000ULL, encode_cdr_image(100, 1'000'000u, valid_png)});
        msgs.push_back({1, t0 + 100'000'000ULL, encode_cdr_image(100, 100'000'000u, corrupt_bytes)});
        msgs.push_back({2, t0 + 100'000'000ULL, encode_cdr_image(100, 100'000'000u, valid_png)});
        msgs.push_back({1, t0 + 200'000'000ULL, encode_cdr_image(0, 0, valid_png)});
        msgs.push_back({2, t0 + 200'000'000ULL, encode_cdr_image(0, 0, valid_png)});

        // 28 valid 200 Hz IMU samples (dt = 5 ms -> previously rejected by < 0.005s bug!)
        // plus 1 big-endian CDR_BE sample and 1 NaN-accel sample that must be rejected.
        for (int i = 0; i < 28; ++i) {
            const uint64_t ts = t0 + uint64_t(i) * 5'000'000ULL;
            const double ripple = 0.002 * double(i % 3);
            msgs.push_back({3, ts,
                            encode_cdr_imu(int32_t(ts / 1'000'000'000ULL), uint32_t(ts % 1'000'000'000ULL),
                                           {0.01 + ripple, -0.005, 0.002}, {0.1, -0.2, 9.81 + ripple})});
        }
        msgs.push_back({3, t0 + 28ULL * 5'000'000ULL,
                        encode_cdr_imu(100, 140'000'000u, {0.0, 0.0, 0.0}, {0.0, 0.0, 9.81}, /*little_endian=*/false)});
        msgs.push_back({3, t0 + 29ULL * 5'000'000ULL,
                        encode_cdr_imu(100, 145'000'000u, {0.0, 0.0, 0.0},
                                       {0.0, std::numeric_limits<double>::quiet_NaN(), 9.81})});

        // Build uncompressed MCAP file with schemas, channels, single chunk, summary, and footer.
        constexpr std::array<uint8_t, 8> kMagic = {0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n'};
        std::vector<uint8_t> mcap;
        mcap.insert(mcap.end(), kMagic.begin(), kMagic.end());
        {
            std::vector<uint8_t> hdr;
            append_str(hdr, "ros2");
            append_str(hdr, "lfs_test");
            append_record(mcap, 0x01, hdr);
        }
        std::vector<uint8_t> inner;
        uint64_t min_t = std::numeric_limits<uint64_t>::max(), max_t = 0;
        std::map<uint16_t, uint64_t> counts;
        uint32_t seq = 0;
        for (const auto& m : msgs) {
            std::vector<uint8_t> mb;
            append_le(mb, m.ch);
            append_le(mb, ++seq);
            append_le(mb, m.ts);
            append_le(mb, m.ts);
            mb.insert(mb.end(), m.data.begin(), m.data.end());
            append_record(inner, 0x05, mb);
            min_t = std::min(min_t, m.ts);
            max_t = std::max(max_t, m.ts);
            ++counts[m.ch];
        }
        const uint64_t chunk_off = mcap.size();
        {
            std::vector<uint8_t> cb;
            append_le(cb, min_t);
            append_le(cb, max_t);
            append_le(cb, static_cast<uint64_t>(inner.size()));
            append_le(cb, uint32_t(0));
            append_str(cb, "");
            append_le(cb, static_cast<uint64_t>(inner.size()));
            cb.insert(cb.end(), inner.begin(), inner.end());
            append_record(mcap, 0x06, cb);
        }
        const uint64_t chunk_len = mcap.size() - chunk_off;
        {
            std::vector<uint8_t> de;
            append_le(de, uint32_t(0));
            append_record(mcap, 0x0F, de);
        }
        const uint64_t summary_start = mcap.size();
        auto write_schema = [&](uint16_t id, const std::string& name) {
            std::vector<uint8_t> sb;
            append_le(sb, id);
            append_str(sb, name);
            append_str(sb, "ros2msg");
            append_str(sb, "");
            append_record(mcap, 0x03, sb);
        };
        auto write_channel = [&](uint16_t id, uint16_t sid, const std::string& topic) {
            std::vector<uint8_t> cb;
            append_le(cb, id);
            append_le(cb, sid);
            append_str(cb, topic);
            append_str(cb, "cdr");
            append_le(cb, uint32_t(0));
            append_record(mcap, 0x04, cb);
        };
        write_schema(1, "sensor_msgs/msg/CompressedImage");
        write_schema(2, "sensor_msgs/msg/Imu");
        write_channel(1, 1, "/cam0/image_raw/compressed");
        write_channel(2, 1, "/cam1/image_raw/compressed");
        write_channel(3, 2, "/imu/data_raw");
        {
            std::vector<uint8_t> st;
            append_le(st, static_cast<uint64_t>(msgs.size()));
            append_le(st, uint16_t(2));
            append_le(st, uint32_t(3));
            append_le(st, uint32_t(0));
            append_le(st, uint32_t(0));
            append_le(st, uint32_t(1));
            append_le(st, min_t);
            append_le(st, max_t);
            append_le(st, static_cast<uint32_t>(counts.size() * 10));
            for (const auto& [cid, cnt] : counts) {
                append_le(st, cid);
                append_le(st, cnt);
            }
            append_record(mcap, 0x0B, st);
        }
        {
            std::vector<uint8_t> ci;
            append_le(ci, min_t);
            append_le(ci, max_t);
            append_le(ci, chunk_off);
            append_le(ci, chunk_len);
            append_le(ci, uint32_t(0));
            append_le(ci, uint64_t(0));
            append_str(ci, "");
            append_le(ci, static_cast<uint64_t>(inner.size()));
            append_le(ci, static_cast<uint64_t>(inner.size()));
            append_record(mcap, 0x08, ci);
        }
        {
            std::vector<uint8_t> ft;
            append_le(ft, summary_start);
            append_le(ft, uint64_t(0));
            append_le(ft, uint32_t(0));
            append_record(mcap, 0x02, ft);
        }
        mcap.insert(mcap.end(), kMagic.begin(), kMagic.end());

        const auto tmp_mcap = std::filesystem::temp_directory_path() / "test_slam_vi_ros2_cdr.mcap";
        {
            std::ofstream out(lfs::core::native_fs::native_path(tmp_mcap), std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(bool(out));
            out.write(reinterpret_cast<const char*>(mcap.data()), static_cast<std::streamsize>(mcap.size()));
            ASSERT_TRUE(bool(out));
        }

        EXPECT_TRUE(isViMcapCapture(tmp_mcap));
        auto meta = readViMcapMetadata(tmp_mcap);
        ASSERT_NE(meta.vi_mcap, nullptr);
        EXPECT_EQ(meta.vi_mcap->pairs.size(), 3u);
        EXPECT_EQ(meta.vi_mcap->imu.size(), 28u); // rejected CDR_BE and NaN accel samples!
        EXPECT_NEAR(meta.vi_mcap->imu.front().accel_mps2[2], 9.81, 1e-6);
        EXPECT_EQ(meta.vi_mcap->cameras[0].width, 16);
        EXPECT_EQ(meta.vi_mcap->cameras[0].height, 12);

        // Verify ViMcapRigReader::next skips corrupt pair 1 and still decodes pair 2.
        ViMcapRigReader reader(meta.vi_mcap, 16, std::stop_token{});
        RigVideoFrame f0, f2, fend;
        ASSERT_TRUE(reader.next(f0));
        EXPECT_EQ(f0.pair_index, 0u);
        ASSERT_TRUE(reader.next(f2));
        EXPECT_EQ(f2.pair_index, 2u);
        EXPECT_FALSE(reader.next(fend));

        // Verify 200 Hz (dt = 5 ms) IMU is qualified by CaptureMotion instead of silently disabled.
        auto mutable_vi = std::make_shared<ViMcapMetadata>(*meta.vi_mcap);
        mutable_vi->cameras[0].has_extrinsics = true;
        meta.vi_mcap = mutable_vi;
        rig::RigFrontendOptions rig_opts;
        CaptureMotion motion(/*enabled=*/true, &meta, &rig_opts);
        const auto fm = motion.frame(0.05);
        ASSERT_NE(fm.source, nullptr);
        EXPECT_TRUE(fm.rotation_enabled);
        EXPECT_TRUE(fm.source->has_calibrated_accel);
        EXPECT_EQ(fm.source->samples.size(), 28u);

        std::error_code ec;
        std::filesystem::remove(tmp_mcap, ec);
    }

    TEST(ViMcapTest, MonoBundleAdjustmentPreservesNonSquareFocalAspectRatio) {
        Calibration true_cal;
        true_cal.width = 1280;
        true_cal.height = 720;
        true_cal.fx = 920.0;
        true_cal.fy = 840.0;
        true_cal.cx = 640.0;
        true_cal.cy = 360.0;
        true_cal.model = Calibration::Model::Pinhole;
        true_cal.source = "Supplied non-square calibration";
        const auto true_cam = engine::CameraModel::fromMono(true_cal);
        const double expected_aspect = true_cal.fx / true_cal.fy;

        Calibration init_cal = true_cal;
        init_cal.fx *= 1.06;
        init_cal.fy *= 1.06;
        const auto init_cam = engine::CameraModel::fromMono(init_cal);

        std::vector<engine::BaPose> poses;
        for (int i = 0; i < 6; ++i) {
            engine::BaPose p;
            p.kf_id = static_cast<uint32_t>(i + 1);
            const double ang = -0.15 + 0.06 * double(i);
            p.pose_cw.R = Eigen::AngleAxisd(ang, Eigen::Vector3d::UnitY()).toRotationMatrix();
            p.pose_cw.t = Eigen::Vector3d(-1.2 + 0.5 * double(i), 0.1 * std::sin(double(i)), 0.0);
            p.fixed = (i == 0 || i == 5);
            poses.push_back(p);
        }

        std::vector<engine::BaPoint> points;
        std::vector<engine::BaEdge> edges;
        for (int ix = -2; ix <= 2; ++ix) {
            for (int iy = -1; iy <= 1; ++iy) {
                for (int iz = 0; iz < 3; ++iz) {
                    engine::BaPoint pt;
                    pt.lm_id = static_cast<uint32_t>(points.size() + 1);
                    pt.pos = Eigen::Vector3d(0.7 * double(ix), 0.6 * double(iy), 4.5 + 1.4 * double(iz));
                    const int pid = static_cast<int>(points.size());
                    points.push_back(pt);
                    for (int ci = 0; ci < static_cast<int>(poses.size()); ++ci) {
                        Eigen::Vector2d uv;
                        if (true_cam.projectRig(0, poses[size_t(ci)].pose_cw * pt.pos, uv, false)) {
                            engine::BaEdge e;
                            e.pose_idx = ci;
                            e.point_idx = pid;
                            e.sensor = 0;
                            e.pixel = uv;
                            e.inv_var = 1.0;
                            edges.push_back(e);
                        }
                    }
                }
            }
        }
        ASSERT_GT(edges.size(), 150u);

        engine::BaOptions opts;
        opts.max_iterations = 20;
        opts.second_pass_iterations = 10;
        opts.optimize_mono_intrinsics = true;
        opts.optimize_principal_point = false;
        opts.optimize_distortion = false;

        engine::CameraModel refined;
        const auto stats = engine::optimizeBundleAdjustment(init_cam, poses, points, edges, {}, opts, {}, &refined);
        ASSERT_TRUE(stats.applied);
        EXPECT_LT(stats.final_cost, stats.initial_cost * 0.05);
        const auto& rc = refined.monoCalibration();
        EXPECT_NEAR(rc.fx / rc.fy, expected_aspect, 1e-6);
        EXPECT_NEAR(rc.fx, true_cal.fx, 15.0);
        EXPECT_NEAR(rc.fy, true_cal.fy, 15.0);
    }

    TEST(SlamViMetricAlignTest, RefinesPerturbedCameraImuExtrinsicRotation) {
        const Eigen::Vector3d bg_true(0.002, -0.003, 0.001);
        const Eigen::Vector3d ba_true(-0.04, 0.03, -0.05);
        constexpr double kTrueScale = 2.4;
        constexpr double kShiftTrue = -0.005;
        const auto cap = buildSyntheticCapture(35.0, 0.2, kTrueScale, kShiftTrue, bg_true, ba_true);

        // Perturb nominal R_cam0_imu by ~1.1 deg (within the 1.5 deg refinement prior).
        Eigen::Matrix3d R_true;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                R_true(r, c) = cap.R_c0_i[size_t(3 * r + c)];
        const Eigen::Vector3d delta_rad(0.012, -0.010, 0.011); // ~1.09 deg total
        const Eigen::Matrix3d R_pert = R_true * engine::expSO3(delta_rad);
        const auto R_pert_arr = mat3ToArr(R_pert);

        ViMetricAlignOptions opts;
        opts.refine_timeshift = true;
        const auto align = alignVisualInertialMetric(cap.kfs, cap.imu, R_pert_arr, cap.t_c0_i, opts);
        ASSERT_TRUE(align.valid);
        ASSERT_TRUE(align.has_refined_extrinsic);

        Eigen::Matrix3d R_est;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                R_est(r, c) = align.R_cam0_imu_refined[size_t(3 * r + c)];
        const double init_err_deg = Eigen::AngleAxisd(R_true.transpose() * R_pert).angle() * (180.0 / std::numbers::pi);
        const double err_deg = Eigen::AngleAxisd(R_true.transpose() * R_est).angle() * (180.0 / std::numbers::pi);
        EXPECT_LT(err_deg, 0.55 * init_err_deg);
        EXPECT_LT(align.gyro_median_error_deg, 0.10);
        EXPECT_NEAR(align.metres_per_unit, kTrueScale, 0.01 * kTrueScale);
    }

    TEST(SlamViMetricAlignTest, RejectsImuDropoutGapsWithoutCorruptingScale) {
        const Eigen::Vector3d bg_true(-0.002, 0.004, -0.001);
        const Eigen::Vector3d ba_true(0.03, -0.02, 0.04);
        constexpr double kTrueScale = 1.75;
        auto cap = buildSyntheticCapture(36.0, 0.2, kTrueScale, 0.0, bg_true, ba_true);

        // Drop a 250 ms block of IMU samples in the middle of the capture (exceeds 50 ms gap limit).
        const uint64_t t_gap_lo = cap.imu[cap.imu.size() / 2].timestamp_ns;
        const uint64_t t_gap_hi = t_gap_lo + 250'000'000ULL;
        cap.imu.erase(std::remove_if(cap.imu.begin(), cap.imu.end(),
                                     [&](const ViImuSample& s) {
                                         return s.timestamp_ns > t_gap_lo && s.timestamp_ns < t_gap_hi;
                                     }),
                      cap.imu.end());

        ViMetricAlignOptions opts;
        opts.refine_timeshift = false;
        const auto align = alignVisualInertialMetric(cap.kfs, cap.imu, cap.R_c0_i, cap.t_c0_i, opts);
        ASSERT_TRUE(align.valid);
        EXPECT_NEAR(align.metres_per_unit, kTrueScale, 0.01 * kTrueScale);
        EXPECT_LT(align.gyro_median_error_deg, 0.10);
    }

    TEST(SlamViMetricAlignTest, ThreeHzKeyframesAvoidDoubleStepAliasing) {
        const Eigen::Vector3d bg_true(0.001, -0.001, 0.002);
        const Eigen::Vector3d ba_true(-0.02, 0.02, -0.03);
        constexpr double kTrueScale = 2.1;
        // 3.33 Hz (0.30 s) keyframes: previously aliased to 0.60 s under strict dt >= 0.35 s!
        const auto cap = buildSyntheticCapture(36.0, 0.30, kTrueScale, -0.003, bg_true, ba_true);
        ASSERT_GE(cap.kfs.size(), 100u);

        ViMetricAlignOptions opts;
        opts.refine_timeshift = true;
        const auto align = alignVisualInertialMetric(cap.kfs, cap.imu, cap.R_c0_i, cap.t_c0_i, opts);
        ASSERT_TRUE(align.valid);
        EXPECT_NEAR(align.metres_per_unit, kTrueScale, 0.008 * kTrueScale);
        EXPECT_GE(align.intervals_used, 90u);
    }

    TEST(SlamBaBlockedCholeskyTest, DenseMultiPoseLoopConvergesAccurately) {
        using namespace engine;
        // 88 poses (> 80 threshold) observing a shared ring of landmarks produces a dense
        // multi-loop Schur complement that exercises the TBB-parallel blocked Cholesky path.
        Calibration cal;
        cal.width = 800;
        cal.height = 600;
        cal.fx = 450.0;
        cal.fy = 450.0;
        cal.cx = 400.0;
        cal.cy = 300.0;
        const CameraModel cam = CameraModel::fromMono(cal);

        constexpr int kNumPoses = 88;
        std::vector<SE3> true_poses(kNumPoses);
        for (int i = 0; i < kNumPoses; ++i) {
            const double ang = 2.0 * std::numbers::pi * double(i) / double(kNumPoses);
            const Eigen::Vector3d c(6.0 * std::cos(ang), 0.25 * std::sin(2.0 * ang), 6.0 * std::sin(ang));
            // Look roughly inward toward the origin so every landmark is observed across many poses.
            const Eigen::Vector3d z_axis = (-c).normalized();
            const Eigen::Vector3d x_axis = Eigen::Vector3d::UnitY().cross(z_axis).normalized();
            const Eigen::Vector3d y_axis = z_axis.cross(x_axis).normalized();
            Eigen::Matrix3d R_cw;
            R_cw.row(0) = x_axis.transpose();
            R_cw.row(1) = y_axis.transpose();
            R_cw.row(2) = z_axis.transpose();
            true_poses[size_t(i)] = SE3(R_cw, -(R_cw * c));
        }

        std::mt19937 rng(42);
        std::uniform_real_distribution<double> u_pt(-2.5, 2.5);
        std::vector<BaPoint> ba_points;
        std::vector<BaEdge> ba_edges;
        for (int p = 0; p < 180; ++p) {
            const Eigen::Vector3d X(u_pt(rng), u_pt(rng) * 0.6, u_pt(rng));
            std::vector<std::pair<int, Eigen::Vector2d>> obs;
            for (int i = 0; i < kNumPoses; ++i) {
                const Eigen::Vector3d pc = true_poses[size_t(i)] * X;
                Eigen::Vector2d uv;
                if (pc.z() > 1.0 && cam.projectRig(0u, pc, uv, true))
                    obs.emplace_back(i, uv);
            }
            if (obs.size() < 20)
                continue;
            const int pid = int(ba_points.size());
            ba_points.push_back({uint32_t(pid + 1), X + Eigen::Vector3d(0.03 * u_pt(rng), 0.03 * u_pt(rng), 0.03 * u_pt(rng)), false});
            for (const auto& [pi, uv] : obs)
                ba_edges.push_back({pi, pid, 0u, 0u, uv, 1.0, false});
        }
        ASSERT_GE(ba_points.size(), 80u);

        std::normal_distribution<double> n_pos(0.0, 0.04);
        std::normal_distribution<double> n_rot(0.0, 0.01);
        std::vector<BaPose> ba_poses;
        ba_poses.reserve(kNumPoses);
        for (int i = 0; i < kNumPoses; ++i) {
            SE3 pose = true_poses[size_t(i)];
            const bool fixed = (i == 0 || i == kNumPoses / 2);
            if (!fixed) {
                const Eigen::Vector3d c_pert = pose.center() + Eigen::Vector3d(n_pos(rng), n_pos(rng), n_pos(rng));
                const Eigen::Matrix3d R_pert = expSO3(Eigen::Vector3d(n_rot(rng), n_rot(rng), n_rot(rng))) * pose.R;
                pose = SE3(R_pert, -(R_pert * c_pert));
            }
            ba_poses.push_back({uint32_t(i + 1), pose, fixed});
        }

        BaOptions opts;
        opts.max_iterations = 20;
        opts.second_pass_iterations = 5;
        opts.initial_lambda = 1e-3;
        std::stop_token stop;
        const auto stats = optimizeBundleAdjustment(cam, ba_poses, ba_points, ba_edges, {}, opts, stop);
        ASSERT_TRUE(stats.applied);
        EXPECT_LT(stats.final_cost, stats.initial_cost * 1e-4);

        double max_pos_err = 0.0;
        for (int i = 0; i < kNumPoses; ++i)
            max_pos_err = std::max(max_pos_err, (ba_poses[size_t(i)].pose_cw.center() - true_poses[size_t(i)].center()).norm());
        EXPECT_LT(max_pos_err, 0.005);
    }

    TEST(SlamViMetricAlignTest, WidensTimeshiftSearchBeyondDefaultWindow) {
        const Eigen::Vector3d bg_true(0.002, -0.003, 0.001);
        const Eigen::Vector3d ba_true(0.03, -0.02, 0.01);
        constexpr double kTrueScale = 1.9;
        // +48 ms lies outside the default [-30, +30] ms initial coarse bracket and requires
        // automatic boundary expansion.
        constexpr double kShiftTrue = 0.048;
        const auto cap = buildSyntheticCapture(36.0, 0.2, kTrueScale, kShiftTrue, bg_true, ba_true);

        ViMetricAlignOptions opts;
        opts.refine_timeshift = true;
        opts.timeshift_search_radius_s = 0.030;
        const auto align = alignVisualInertialMetric(cap.kfs, cap.imu, cap.R_c0_i, cap.t_c0_i, opts);
        ASSERT_TRUE(align.valid);
        EXPECT_NEAR(align.timeshift_cam_imu_s, kShiftTrue, 0.003);
        EXPECT_NEAR(align.metres_per_unit, kTrueScale, 0.015 * kTrueScale);
        EXPECT_LT(align.eiv_spread, 0.15);
        EXPECT_LT(align.scale_std_rel, 0.10);
    }

    TEST(SlamViMetricAlignTest, ConstantVelocityDegeneracyReportsPoorScaleObservability) {
        // Pure constant-velocity straight motion (zero linear acceleration) leaves metric scale
        // unobservable from inertial measurements. Verify either rejection or degraded observability metrics.
        const Eigen::Matrix3d R_c0_i = Eigen::Matrix3d::Identity();
        const std::array<double, 9> R_arr = mat3ToArr(R_c0_i);
        const std::array<double, 3> t_arr{0.0, 0.0, 0.0};
        const Eigen::Vector3d g_w(0.0, 0.0, -9.80665);
        constexpr double t_base = 10000.0;

        std::vector<ViImuSample> imu;
        std::mt19937 rng(99);
        std::normal_distribution<double> n_acc(0.0, 0.02);
        std::normal_distribution<double> n_gyr(0.0, 0.001);
        for (int i = 0; i <= 25 * 200; ++i) {
            const double t = double(i) / 200.0;
            // Pure constant-speed yaw rotation around gravity with constant linear velocity.
            const double yaw = 0.25 * t;
            const Eigen::Matrix3d R_w_i = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            const Eigen::Vector3d a_imu = R_w_i.transpose() * (-g_w) + Eigen::Vector3d(n_acc(rng), n_acc(rng), n_acc(rng));
            const Eigen::Vector3d w_imu = Eigen::Vector3d(0.0, 0.0, 0.25) + Eigen::Vector3d(n_gyr(rng), n_gyr(rng), n_gyr(rng));
            ViImuSample s;
            s.timestamp_ns = uint64_t(std::llround((t_base + t) * 1e9));
            s.accel_mps2 = {a_imu.x(), a_imu.y(), a_imu.z()};
            s.gyro_radps = {w_imu.x(), w_imu.y(), w_imu.z()};
            imu.push_back(s);
        }

        std::vector<ViKeyframePose> kfs;
        for (int i = 0; i <= 100; ++i) {
            const double t = 0.5 + 0.22 * double(i);
            const double yaw = 0.25 * t;
            const Eigen::Matrix3d R_w_i = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            const Eigen::Vector3d c_w(1.2 * t, 0.0, 1.0); // constant velocity, zero acceleration
            ViKeyframePose kf;
            kf.timestamp_ns = uint64_t(std::llround((t_base + t) * 1e9));
            kf.R_w_c0 = mat3ToArr(R_w_i);
            kf.p_w_c0 = {c_w.x(), c_w.y(), c_w.z()};
            kfs.push_back(kf);
        }

        ViMetricAlignOptions opts;
        opts.refine_timeshift = false;
        const auto align = alignVisualInertialMetric(kfs, imu, R_arr, t_arr, opts);
        if (align.valid) {
            EXPECT_TRUE(align.eiv_spread > 0.20 || align.scale_std_rel > 0.20);
        } else {
            SUCCEED();
        }
    }

    TEST(SlamViMetricAlignTest, FloorplanLocalizationRejectsSparseWallMapAndTracksRefinementFlag) {
        constexpr int W = 400, H = 400;
        // Almost blank floorplan with only 5 wall pixels (< 30 minimum wall cells).
        std::vector<uint8_t> blank_img(size_t(W) * size_t(H), 255);
        for (int c = 100; c < 105; ++c)
            blank_img[200u * W + size_t(c)] = 0;
        const auto tmp_png = std::filesystem::temp_directory_path() / "test_slam_floorplan_sparse.png";
        ASSERT_NE(stbi_write_png(tmp_png.string().c_str(), W, H, 1, blank_img.data(), W), 0);

        std::vector<TumPose> slam_poses;
        for (int i = 0; i < 20; ++i)
            slam_poses.push_back({1000.0 + 0.5 * double(i), {2.0 + 0.05 * double(i), 2.0, 1.3}, {0, 0, 0, 1}});
        std::vector<std::array<double, 3>> lms;
        std::vector<int> tracks;
        for (int i = 0; i < 120; ++i) {
            lms.push_back({1.0 + 0.01 * double(i), 2.0, 1.0 + 0.01 * double(i % 10)});
            tracks.push_back(6);
        }
        ViPoseStamped init_pose;
        init_pose.timestamp_ns = 1000'000'000'000ULL;
        init_pose.position = {2.0, 2.0, 1.3};
        init_pose.quat_xyzw = {0, 0, 0, 1};

        FloorplanLocalizationOptions fopts;
        fopts.resolution_m_per_px = 0.01;
        const auto res = localizeToFloorplan(tmp_png, slam_poses, lms, tracks, init_pose, fopts);
        std::error_code ec;
        std::filesystem::remove(tmp_png, ec);
        EXPECT_FALSE(res.valid);
        EXPECT_FALSE(res.refinement_applied);
    }

    TEST(SlamViMcapRos2CdrTest, ComposesMultiHopTfRejectsNonFisheyeAndPairsOneToOne) {
        auto append_le = [](std::vector<uint8_t>& buf, auto val) {
            const size_t off = buf.size();
            buf.resize(off + sizeof(val));
            std::memcpy(buf.data() + off, &val, sizeof(val));
        };
        auto append_str = [&](std::vector<uint8_t>& buf, const std::string& s) {
            append_le(buf, static_cast<uint32_t>(s.size()));
            buf.insert(buf.end(), s.begin(), s.end());
        };
        auto append_record = [&](std::vector<uint8_t>& buf, uint8_t op, const std::vector<uint8_t>& body) {
            append_le(buf, op);
            append_le(buf, static_cast<uint64_t>(body.size()));
            buf.insert(buf.end(), body.begin(), body.end());
        };
        auto cdr_align = [](std::vector<uint8_t>& buf, size_t a) {
            const size_t rem = (buf.size() - 4) % a;
            if (rem != 0)
                buf.resize(buf.size() + (a - rem), 0);
        };
        auto cdr_write_str = [&](std::vector<uint8_t>& buf, const std::string& s) {
            cdr_align(buf, 4);
            append_le(buf, static_cast<uint32_t>(s.size() + 1));
            buf.insert(buf.end(), s.begin(), s.end());
            buf.push_back(0);
        };
        auto encode_cdr_image = [&](int32_t sec, uint32_t nsec, const std::vector<uint8_t>& img_bytes) {
            std::vector<uint8_t> b{0x00, 0x01, 0x00, 0x00};
            append_le(b, sec);
            append_le(b, nsec);
            cdr_write_str(b, "cam");
            cdr_write_str(b, "png");
            cdr_align(b, 4);
            append_le(b, static_cast<uint32_t>(img_bytes.size()));
            b.insert(b.end(), img_bytes.begin(), img_bytes.end());
            return b;
        };
        auto encode_cdr_imu = [&](int32_t sec, uint32_t nsec, const std::string& frame_id,
                                  const std::array<double, 3>& gyro, const std::array<double, 3>& accel) {
            std::vector<uint8_t> b{0x00, 0x01, 0x00, 0x00};
            append_le(b, sec);
            append_le(b, nsec);
            cdr_write_str(b, frame_id);
            cdr_align(b, 8);
            for (int i = 0; i < 13; ++i)
                append_le(b, 0.0);
            for (double v : gyro)
                append_le(b, v);
            for (int i = 0; i < 9; ++i)
                append_le(b, 0.0);
            for (double v : accel)
                append_le(b, v);
            for (int i = 0; i < 9; ++i)
                append_le(b, 0.0);
            return b;
        };
        auto make_png = [](int w, int h) {
            std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3u, 110u);
            std::vector<uint8_t> out;
            auto cb = [](void* ctx, void* data, int sz) {
                auto* v = static_cast<std::vector<uint8_t>*>(ctx);
                const auto* p = static_cast<const uint8_t*>(data);
                v->insert(v->end(), p, p + sz);
            };
            stbi_write_png_to_func(cb, &out, w, h, 3, rgb.data(), w * 3);
            return out;
        };
        auto append_varint = [](std::vector<uint8_t>& buf, uint64_t v) {
            do {
                uint8_t b = uint8_t(v & 0x7Fu);
                v >>= 7;
                if (v != 0)
                    b |= 0x80u;
                buf.push_back(b);
            } while (v != 0);
        };
        auto append_proto_str = [&](std::vector<uint8_t>& buf, uint32_t field, const std::string& s) {
            append_varint(buf, (uint64_t(field) << 3) | 2u);
            append_varint(buf, s.size());
            buf.insert(buf.end(), s.begin(), s.end());
        };
        auto append_proto_bytes = [&](std::vector<uint8_t>& buf, uint32_t field, const std::vector<uint8_t>& bytes) {
            append_varint(buf, (uint64_t(field) << 3) | 2u);
            append_varint(buf, bytes.size());
            buf.insert(buf.end(), bytes.begin(), bytes.end());
        };
        auto append_proto_fixed32 = [&](std::vector<uint8_t>& buf, uint32_t field, uint32_t v) {
            append_varint(buf, (uint64_t(field) << 3) | 5u);
            append_le(buf, v);
        };
        auto append_proto_double = [&](std::vector<uint8_t>& buf, uint32_t field, double v) {
            append_varint(buf, (uint64_t(field) << 3) | 1u);
            uint64_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            append_le(buf, bits);
        };
        auto encode_calib_proto = [&](const std::string& frame_id, uint32_t w, uint32_t h,
                                      const std::string& dist_model, const std::array<double, 4>& D,
                                      const std::array<double, 9>& K) {
            std::vector<uint8_t> b;
            append_proto_fixed32(b, 2, w);
            append_proto_fixed32(b, 3, h);
            append_proto_str(b, 4, dist_model);
            for (double d : D)
                append_proto_double(b, 5, d);
            for (double k : K)
                append_proto_double(b, 6, k);
            append_proto_str(b, 9, frame_id);
            return b;
        };
        auto encode_tf_proto = [&](const std::string& parent, const std::string& child,
                                   const std::array<double, 3>& t, const std::array<double, 4>& q) {
            std::vector<uint8_t> tv;
            append_proto_double(tv, 1, t[0]);
            append_proto_double(tv, 2, t[1]);
            append_proto_double(tv, 3, t[2]);
            std::vector<uint8_t> qv;
            append_proto_double(qv, 1, q[0]);
            append_proto_double(qv, 2, q[1]);
            append_proto_double(qv, 3, q[2]);
            append_proto_double(qv, 4, q[3]);
            std::vector<uint8_t> b;
            append_proto_str(b, 2, parent);
            append_proto_str(b, 3, child);
            append_proto_bytes(b, 4, tv);
            append_proto_bytes(b, 5, qv);
            return b;
        };
        auto make_mcap = [&](const std::vector<uint8_t>& cam0_calib_pb, const std::vector<uint8_t>& cam1_calib_pb,
                             const std::vector<std::vector<uint8_t>>& tf_pbs) {
            const auto png0 = make_png(32, 24);
            const auto png1 = make_png(16, 12);
            struct Msg {
                uint16_t ch = 0;
                uint64_t ts = 0;
                std::vector<uint8_t> data;
            };
            std::vector<Msg> msgs;
            constexpr uint64_t t0 = 500'000'000'000ULL;
            // Two cam0 frames at +0 ms and +10 ms competing for ONE cam1 frame at +4 ms -> strict 1-to-1 must yield 1 pair.
            // Header timestamp leads log timestamp by 8 ms (within 5 s tolerance) to verify header timestamp usage.
            msgs.push_back({1, t0 + 0, encode_cdr_image(499, 992'000'000u, png0)});
            msgs.push_back({1, t0 + 10'000'000ULL, encode_cdr_image(500, 2'000'000u, png0)});
            msgs.push_back({2, t0 + 4'000'000ULL, encode_cdr_image(499, 996'000'000u, png1)});
            // Second valid pair at +100 ms log time, +96 ms header time (12 ms transport latency vs 8 ms on pair 0).
            msgs.push_back({1, t0 + 100'000'000ULL, encode_cdr_image(500, 88'000'000u, png0)});
            msgs.push_back({2, t0 + 101'000'000ULL, encode_cdr_image(500, 89'000'000u, png1)});
            // IMU stream with custom frame_id "imu_body".
            for (int i = 0; i < 60; ++i) {
                const uint64_t ts = t0 + uint64_t(i) * 5'000'000ULL;
                msgs.push_back({3, ts,
                                encode_cdr_imu(int32_t(ts / 1'000'000'000ULL), uint32_t(ts % 1'000'000'000ULL),
                                               "imu_body", {0.0, 0.0, 0.0}, {0.0, 0.0, 9.80665})});
            }
            msgs.push_back({4, t0, cam0_calib_pb});
            msgs.push_back({5, t0, cam1_calib_pb});
            const bool include_tf = !tf_pbs.empty();
            for (size_t i = 0; i < tf_pbs.size(); ++i)
                msgs.push_back({6, t0 + i, tf_pbs[i]});

            constexpr std::array<uint8_t, 8> kMagic = {0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n'};
            std::vector<uint8_t> mcap;
            mcap.insert(mcap.end(), kMagic.begin(), kMagic.end());
            {
                std::vector<uint8_t> hdr;
                append_str(hdr, "ros2");
                append_str(hdr, "lfs_test");
                append_record(mcap, 0x01, hdr);
            }
            std::vector<uint8_t> inner;
            uint64_t min_t = std::numeric_limits<uint64_t>::max(), max_t = 0;
            std::map<uint16_t, uint64_t> counts;
            uint32_t seq = 0;
            for (const auto& m : msgs) {
                std::vector<uint8_t> mb;
                append_le(mb, m.ch);
                append_le(mb, ++seq);
                append_le(mb, m.ts);
                append_le(mb, m.ts);
                mb.insert(mb.end(), m.data.begin(), m.data.end());
                append_record(inner, 0x05, mb);
                min_t = std::min(min_t, m.ts);
                max_t = std::max(max_t, m.ts);
                ++counts[m.ch];
            }
            const uint64_t chunk_off = mcap.size();
            {
                std::vector<uint8_t> cb;
                append_le(cb, min_t);
                append_le(cb, max_t);
                append_le(cb, static_cast<uint64_t>(inner.size()));
                append_le(cb, uint32_t(0));
                append_str(cb, "");
                append_le(cb, static_cast<uint64_t>(inner.size()));
                cb.insert(cb.end(), inner.begin(), inner.end());
                append_record(mcap, 0x06, cb);
            }
            const uint64_t chunk_len = mcap.size() - chunk_off;
            {
                std::vector<uint8_t> de;
                append_le(de, uint32_t(0));
                append_record(mcap, 0x0F, de);
            }
            const uint64_t summary_start = mcap.size();
            auto write_schema = [&](uint16_t id, const std::string& name, const std::string& enc) {
                std::vector<uint8_t> sb;
                append_le(sb, id);
                append_str(sb, name);
                append_str(sb, enc);
                append_str(sb, "");
                append_record(mcap, 0x03, sb);
            };
            auto write_channel = [&](uint16_t id, uint16_t sid, const std::string& topic, const std::string& enc) {
                std::vector<uint8_t> cb;
                append_le(cb, id);
                append_le(cb, sid);
                append_str(cb, topic);
                append_str(cb, enc);
                append_le(cb, uint32_t(0));
                append_record(mcap, 0x04, cb);
            };
            write_schema(1, "sensor_msgs/msg/CompressedImage", "ros2msg");
            write_schema(2, "sensor_msgs/msg/Imu", "ros2msg");
            write_schema(3, "foxglove.CameraCalibration", "protobuf");
            write_schema(4, "foxglove.FrameTransform", "protobuf");
            write_channel(1, 1, "/cam0/image_raw/compressed", "cdr");
            write_channel(2, 1, "/cam1/image_raw/compressed", "cdr");
            write_channel(3, 2, "/imu/data_raw", "cdr");
            write_channel(4, 3, "/cam0-calibration", "protobuf");
            write_channel(5, 3, "/cam1-calibration", "protobuf");
            if (include_tf)
                write_channel(6, 4, "/tf", "protobuf");
            {
                std::vector<uint8_t> st;
                append_le(st, static_cast<uint64_t>(msgs.size()));
                append_le(st, uint16_t(4));
                append_le(st, uint32_t(include_tf ? 6 : 5));
                append_le(st, uint32_t(0));
                append_le(st, uint32_t(0));
                append_le(st, uint32_t(1));
                append_le(st, min_t);
                append_le(st, max_t);
                append_le(st, static_cast<uint32_t>(counts.size() * 10));
                for (const auto& [cid, cnt] : counts) {
                    append_le(st, cid);
                    append_le(st, cnt);
                }
                append_record(mcap, 0x0B, st);
            }
            {
                std::vector<uint8_t> ci;
                append_le(ci, min_t);
                append_le(ci, max_t);
                append_le(ci, chunk_off);
                append_le(ci, chunk_len);
                append_le(ci, uint32_t(0));
                append_le(ci, uint64_t(0));
                append_str(ci, "");
                append_le(ci, static_cast<uint64_t>(inner.size()));
                append_le(ci, static_cast<uint64_t>(inner.size()));
                append_record(mcap, 0x08, ci);
            }
            {
                std::vector<uint8_t> ft;
                append_le(ft, summary_start);
                append_le(ft, uint64_t(0));
                append_le(ft, uint32_t(0));
                append_record(mcap, 0x02, ft);
            }
            mcap.insert(mcap.end(), kMagic.begin(), kMagic.end());
            return mcap;
        };

        // Case 1: Valid equidistant fisheye (with strong negative k1 folding < 1.65 rad),
        // mixed resolution (32x24 and 16x12), and 2-hop /tf chain via rig_base.
        const auto cam0_ok = encode_calib_proto(
            "cam0_optical", 32, 24, "equidistant", {-0.30, 0.01, 0.0, 0.0},
            {16.0, 0.0, 16.0, 0.0, 16.0, 12.0, 0.0, 0.0, 1.0});
        const auto cam1_ok = encode_calib_proto(
            "cam1_optical", 16, 12, "kannala_brandt", {-0.05, 0.01, 0.0, 0.0},
            {8.0, 0.0, 8.0, 0.0, 8.0, 6.0, 0.0, 0.0, 1.0});
        // Multi-hop graph: rig_base -> imu_body (t=[0.1,0,0], R=I),
        //                  rig_base -> cam0_optical (t=[0.2,0,0], R=I),
        //                  rig_base -> cam1_optical (t=[-0.1,0,0], R=Rz(90deg)).
        // Expected T_cam0_imu = T_cam0_rig * T_rig_imu -> t = [-0.1, 0, 0], R = I.
        // Expected T_cam1_imu = T_cam1_rig * T_rig_imu -> R = Rz(-90deg), t = Rz(-90deg) * [0.2, 0, 0] = [0, -0.2, 0].
        const double s45 = std::sin(std::numbers::pi / 4.0);
        const std::vector<std::vector<uint8_t>> tf_multi_hop = {
            encode_tf_proto("rig_base", "imu_body", {0.1, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0}),
            encode_tf_proto("rig_base", "cam0_optical", {0.2, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0}),
            encode_tf_proto("rig_base", "cam1_optical", {-0.1, 0.0, 0.0}, {0.0, 0.0, s45, s45}),
        };

        const auto tmp_ok = std::filesystem::temp_directory_path() / "test_slam_vi_multihop.mcap";
        {
            const auto bytes = make_mcap(cam0_ok, cam1_ok, tf_multi_hop);
            std::ofstream out(lfs::core::native_fs::native_path(tmp_ok), std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(bool(out));
            out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        const auto meta_ok = readViMcapMetadata(tmp_ok);
        ASSERT_NE(meta_ok.vi_mcap, nullptr);
        EXPECT_TRUE(meta_ok.vi_mcap->cameras[0].has_intrinsics);
        EXPECT_TRUE(meta_ok.vi_mcap->cameras[1].has_intrinsics);
        EXPECT_TRUE(meta_ok.vi_mcap->cameras[0].has_extrinsics);
        EXPECT_TRUE(meta_ok.vi_mcap->cameras[1].has_extrinsics);
        // Strict 1-to-1 pairing must produce exactly 2 pairs (not 3 by reusing cam1 frame 0).
        ASSERT_EQ(meta_ok.vi_mcap->pairs.size(), 2u);
        EXPECT_NEAR(meta_ok.vi_mcap->cameras[0].t_cam_imu[0], -0.1, 1e-6);
        EXPECT_NEAR(meta_ok.vi_mcap->cameras[0].t_cam_imu[1], 0.0, 1e-6);
        EXPECT_NEAR(meta_ok.vi_mcap->cameras[1].t_cam_imu[0], 0.0, 1e-6);
        EXPECT_NEAR(meta_ok.vi_mcap->cameras[1].t_cam_imu[1], -0.2, 1e-6);

        // Build rig config: mixed resolution lenses preserved + strong negative k1 theta_max clamped below fold (< 1.15 rad).
        const auto rig_opts = loadRecordingRigConfiguration(meta_ok, {}, 0);
        EXPECT_EQ(rig_opts.cameras[0].image.output_width, 32);
        EXPECT_EQ(rig_opts.cameras[0].image.output_height, 24);
        EXPECT_EQ(rig_opts.cameras[1].image.output_width, 16);
        EXPECT_EQ(rig_opts.cameras[1].image.output_height, 12);
        EXPECT_LT(rig_opts.cameras[0].calibration.theta_max, 1.15);
        EXPECT_NO_THROW((void)rig::RigFrontend(rig_opts));

        // Verify ViMcapRigReader anchors start_time_ns at pair 0's header timestamp (zero-origin, never negative)
        // and uses header timestamps for frame elapsed times (0.096 s vs 0.100 s log delta).
        EXPECT_EQ(meta_ok.vi_mcap->start_time_ns, 499'992'000'000ULL);
        ViMcapRigReader reader(meta_ok.vi_mcap, 0, std::stop_token{});
        RigVideoFrame f0, f1;
        ASSERT_TRUE(reader.next(f0));
        EXPECT_NEAR(f0.timestamp, 0.0, 1e-6);
        EXPECT_EQ(f0.reader_source_frame_index, 0u);
        ASSERT_TRUE(reader.next(f1));
        EXPECT_NEAR(f1.timestamp, 0.096, 1e-4);
        EXPECT_EQ(f1.reader_source_frame_index, 1u);

        std::error_code ec;
        std::filesystem::remove(tmp_ok, ec);

        // Case 1b: Common-parent /tf fallback when body frame is not named "imu*" (e.g. body -> cam0/cam1).
        const std::vector<std::vector<uint8_t>> tf_body_parent = {
            encode_tf_proto("body", "cam0_optical", {0.05, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0}),
            encode_tf_proto("body", "cam1_optical", {-0.05, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0}),
        };
        const auto tmp_body = std::filesystem::temp_directory_path() / "test_slam_vi_body_tf.mcap";
        {
            const auto bytes = make_mcap(cam0_ok, cam1_ok, tf_body_parent);
            std::ofstream out(lfs::core::native_fs::native_path(tmp_body), std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(bool(out));
            out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        const auto meta_body = readViMcapMetadata(tmp_body);
        ASSERT_NE(meta_body.vi_mcap, nullptr);
        EXPECT_TRUE(meta_body.vi_mcap->cameras[0].has_extrinsics);
        EXPECT_TRUE(meta_body.vi_mcap->cameras[1].has_extrinsics);
        EXPECT_NEAR(meta_body.vi_mcap->cameras[0].t_cam_imu[0], -0.05, 1e-6);
        EXPECT_NEAR(meta_body.vi_mcap->cameras[1].t_cam_imu[0], 0.05, 1e-6);
        std::filesystem::remove(tmp_body, ec);

        // Case 2: Non-fisheye distortion_model ("plumb_bob") must be rejected rather than misinterpreted as equidistant.
        const auto cam0_plumb = encode_calib_proto(
            "cam0_optical", 32, 24, "plumb_bob", {-0.25, 0.08, 0.001, -0.001},
            {16.0, 0.0, 16.0, 0.0, 16.0, 12.0, 0.0, 0.0, 1.0});
        const auto tmp_bad_dist = std::filesystem::temp_directory_path() / "test_slam_vi_plumbbob.mcap";
        {
            const auto bytes = make_mcap(cam0_plumb, cam1_ok, tf_multi_hop);
            std::ofstream out(lfs::core::native_fs::native_path(tmp_bad_dist), std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(bool(out));
            out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        const auto meta_bad_dist = readViMcapMetadata(tmp_bad_dist);
        ASSERT_NE(meta_bad_dist.vi_mcap, nullptr);
        EXPECT_FALSE(meta_bad_dist.vi_mcap->cameras[0].has_intrinsics);
        EXPECT_THROW((void)loadRecordingRigConfiguration(meta_bad_dist, {}, 0), std::invalid_argument);
        std::filesystem::remove(tmp_bad_dist, ec);

        // Case 3: Missing /tf extrinsics must throw from loadRecordingRigConfiguration instead of fabricating identity baseline.
        const auto tmp_no_tf = std::filesystem::temp_directory_path() / "test_slam_vi_notf.mcap";
        {
            const auto bytes = make_mcap(cam0_ok, cam1_ok, {});
            std::ofstream out(lfs::core::native_fs::native_path(tmp_no_tf), std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(bool(out));
            out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        const auto meta_no_tf = readViMcapMetadata(tmp_no_tf);
        ASSERT_NE(meta_no_tf.vi_mcap, nullptr);
        EXPECT_FALSE(meta_no_tf.vi_mcap->cameras[0].has_extrinsics);
        EXPECT_THROW((void)loadRecordingRigConfiguration(meta_no_tf, {}, 0), std::invalid_argument);
        std::filesystem::remove(tmp_no_tf, ec);
    }

} // namespace lfs::slam
