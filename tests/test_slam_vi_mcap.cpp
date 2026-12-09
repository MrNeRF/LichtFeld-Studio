/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/optimizer.hpp"
#include "vi_metric_align.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <stb_image_write.h>

#include <cmath>
#include <filesystem>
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

} // namespace lfs::slam
