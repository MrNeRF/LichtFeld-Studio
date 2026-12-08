/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar/ieskf.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace lfs::slam::lidar {

    ImuInitResult initImuFromStatic(
        const std::vector<Ros1ImuSample>& samples,
        const LioParams& params,
        NavState& nav_out,
        const bool allow_moving_fallback) {
        ImuInitResult res;
        if (samples.size() < params.imu_init_min_samples)
            return res;

        Eigen::Vector3d acc_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d gyro_sum = Eigen::Vector3d::Zero();
        for (const auto& s : samples) {
            acc_sum += Eigen::Vector3d(s.accel[0], s.accel[1], s.accel[2]);
            gyro_sum += Eigen::Vector3d(s.gyro[0], s.gyro[1], s.gyro[2]);
        }
        const Eigen::Vector3d acc_mean = acc_sum / double(samples.size());
        const Eigen::Vector3d gyro_mean = gyro_sum / double(samples.size());
        res.raw_accel_norm = acc_mean.norm();
        if (!(res.raw_accel_norm > 0.25))
            return res;

        double gyro_var = 0.0;
        for (const auto& s : samples) {
            const Eigen::Vector3d dg = Eigen::Vector3d(s.gyro[0], s.gyro[1], s.gyro[2]) - gyro_mean;
            gyro_var += dg.squaredNorm();
        }
        res.gyro_std = std::sqrt(gyro_var / double(samples.size()));
        res.static_verified = (res.gyro_std < params.imu_init_max_gyro_std_rad_s);
        if (!res.static_verified && !allow_moving_fallback)
            return res;

        // Detect g-units (~1.0) vs m/s^2 (~9.81).
        res.accel_scale = (res.raw_accel_norm > 0.5 && res.raw_accel_norm < 2.0) ? params.gravity_mag : 1.0;

        const Eigen::Vector3d z_body = acc_mean.normalized();
        Eigen::Vector3d x_body = Eigen::Vector3d::UnitX() - z_body * z_body.x();
        if (x_body.norm() < 1e-3)
            x_body = Eigen::Vector3d::UnitY() - z_body * z_body.y();
        x_body.normalize();
        const Eigen::Vector3d y_body = z_body.cross(x_body).normalized();

        Eigen::Matrix3d R_init;
        R_init.row(0) = x_body.transpose();
        R_init.row(1) = y_body.transpose();
        R_init.row(2) = z_body.transpose();

        nav_out = NavState{};
        nav_out.R = engine::orthonormalizeSO3(R_init);
        nav_out.p.setZero();
        nav_out.v.setZero();
        nav_out.bg = res.static_verified ? gyro_mean : Eigen::Vector3d::Zero();
        nav_out.ba.setZero();
        nav_out.g = Eigen::Vector3d(0.0, 0.0, -params.gravity_mag);

        nav_out.P.setZero();
        nav_out.P.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * 1e-4;
        nav_out.P.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 1e-4;
        nav_out.P.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * 1e-2;
        nav_out.P.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * 1e-4;
        nav_out.P.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * 1e-2;
        nav_out.P.block<3, 3>(15, 15) = Eigen::Matrix3d::Identity() * 1e-4;

        res.initialized = true;
        return res;
    }

    void propagateImuStep(
        NavState& nav,
        const Ros1ImuSample& imu,
        const double accel_scale,
        const double dt) {
        if (dt <= 0.0 || dt > 0.2)
            return;
        const Eigen::Vector3d wm = Eigen::Vector3d(imu.gyro[0], imu.gyro[1], imu.gyro[2]) - nav.bg;
        const Eigen::Vector3d am = Eigen::Vector3d(imu.accel[0], imu.accel[1], imu.accel[2]) * accel_scale - nav.ba;

        const Eigen::Matrix3d R_prev = nav.R;
        const Eigen::Vector3d a_world = R_prev * am + nav.g;

        nav.p += nav.v * dt + 0.5 * a_world * (dt * dt);
        nav.v += a_world * dt;
        nav.R = engine::orthonormalizeSO3(R_prev * engine::expSO3(wm * dt));

        Eigen::Matrix<double, 18, 18> F = Eigen::Matrix<double, 18, 18>::Identity();
        F.block<3, 3>(0, 0) = engine::expSO3(-wm * dt);
        F.block<3, 3>(0, 9) = -Eigen::Matrix3d::Identity() * dt;
        F.block<3, 3>(3, 6) = Eigen::Matrix3d::Identity() * dt;
        F.block<3, 3>(6, 0) = -R_prev * engine::skew(am) * dt;
        F.block<3, 3>(6, 12) = -R_prev * dt;
        F.block<3, 3>(6, 15) = Eigen::Matrix3d::Identity() * dt;

        Eigen::Matrix<double, 18, 18> Q = Eigen::Matrix<double, 18, 18>::Zero();
        constexpr double kGyroNoise = 0.015;
        constexpr double kAccNoise = 0.15;
        constexpr double kBgWalk = 1e-4;
        constexpr double kBaWalk = 1e-3;
        Q.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (kGyroNoise * kGyroNoise * dt);
        Q.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * (kAccNoise * kAccNoise * dt);
        Q.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * (kBgWalk * kBgWalk * dt);
        Q.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * (kBaWalk * kBaWalk * dt);
        nav.P = F * nav.P * F.transpose() + Q;
    }

    uint64_t ImuLidarSyncBuffer::scanEndNs(const LivoxLidarScan& scan) noexcept {
        uint32_t max_dt = 0;
        for (const auto& pt : scan.points)
            max_dt = std::max(max_dt, pt.offset_time_ns);
        return scan.timebase_ns + uint64_t(max_dt);
    }

    void ImuLidarSyncBuffer::pushImu(const Ros1ImuSample& s) {
        if (!imu_queue_.empty() && s.timestamp_ns < imu_queue_.back().timestamp_ns)
            return;
        imu_queue_.push_back(s);
        // Bound queue length if scans stall.
        while (imu_queue_.size() > 20'000)
            imu_queue_.pop_front();
    }

    void ImuLidarSyncBuffer::pushScan(LivoxLidarScan&& scan) {
        if (scan.points.empty())
            return;
        const uint64_t end_ns = scanEndNs(scan);
        if (last_pushed_scan_end_ns_ > 0 && end_ns <= last_pushed_scan_end_ns_) {
            ++dropped_out_of_order_scans_;
            return;
        }
        last_pushed_scan_end_ns_ = end_ns;
        if (scan_queue_.size() >= max_queued_scans_) {
            scan_queue_.pop_front();
            ++dropped_overflow_scans_;
        }
        scan_queue_.push_back(std::move(scan));
    }

    bool ImuLidarSyncBuffer::hasReadyScan(const bool flush_eof) const noexcept {
        if (scan_queue_.empty())
            return false;
        if (flush_eof)
            return true;
        if (imu_queue_.empty())
            return false;
        return imu_queue_.back().timestamp_ns >= scanEndNs(scan_queue_.front());
    }

    LivoxLidarScan ImuLidarSyncBuffer::popReadyScan() {
        auto scan = std::move(scan_queue_.front());
        scan_queue_.pop_front();
        return scan;
    }

    ScanUpdateResult propagateDeskewAndUpdateIeskf(
        const LivoxLidarScan& scan,
        std::deque<Ros1ImuSample>& imu_buffer,
        uint64_t& last_scan_end_ns,
        const double accel_scale,
        const Eigen::Matrix3d& R_imu_lidar,
        const Eigen::Vector3d& t_imu_lidar,
        const LioParams& params,
        const VoxelSurfelMap& surfel_map,
        NavState& nav) {
        ScanUpdateResult res;
        if (scan.points.empty())
            return res;

        const uint64_t scan_start_ns = scan.timebase_ns;
        const uint64_t scan_end_ns = ImuLidarSyncBuffer::scanEndNs(scan);
        if (last_scan_end_ns > 0 && scan_end_ns <= last_scan_end_ns)
            return res;

        // 1. Propagate IMU across [last_scan_end_ns, scan_end_ns].
        res.scan_imu_poses.reserve(32);
        uint64_t t_cursor = last_scan_end_ns > 0 ? last_scan_end_ns : scan_start_ns;
        res.scan_imu_poses.push_back({t_cursor, nav.R, nav.p});

        Ros1ImuSample last_imu{};
        bool have_last_imu = false;
        while (!imu_buffer.empty() && imu_buffer.front().timestamp_ns <= t_cursor) {
            last_imu = imu_buffer.front();
            have_last_imu = true;
            imu_buffer.pop_front();
        }
        while (!imu_buffer.empty() && imu_buffer.front().timestamp_ns <= scan_end_ns) {
            const auto imu = imu_buffer.front();
            imu_buffer.pop_front();
            const double dt = double(imu.timestamp_ns - t_cursor) * 1e-9;
            propagateImuStep(nav, imu, accel_scale, dt);
            const Eigen::Vector3d wm = Eigen::Vector3d(imu.gyro[0], imu.gyro[1], imu.gyro[2]) - nav.bg;
            const Eigen::Vector3d am =
                Eigen::Vector3d(imu.accel[0], imu.accel[1], imu.accel[2]) * accel_scale - nav.ba;
            const double am_norm = am.norm();
            if (wm.norm() < 0.35 && std::abs(am_norm - params.gravity_mag) < 1.5 && am_norm > 1.0) {
                res.calm_accel_body_sum += am / am_norm;
                ++res.calm_accel_count;
            }
            t_cursor = imu.timestamp_ns;
            res.scan_imu_poses.push_back({t_cursor, nav.R, nav.p});
            last_imu = imu;
            have_last_imu = true;
        }
        if (t_cursor < scan_end_ns && have_last_imu) {
            const double dt = double(scan_end_ns - t_cursor) * 1e-9;
            propagateImuStep(nav, last_imu, accel_scale, dt);
            ++res.extrapolated_imu_steps;
            res.scan_imu_poses.push_back({scan_end_ns, nav.R, nav.p});
        } else if (res.scan_imu_poses.back().t_ns < scan_end_ns) {
            res.scan_imu_poses.push_back({scan_end_ns, nav.R, nav.p});
        }

        const NavState nav_pred = nav;
        const Eigen::Matrix3d R_end_T = nav_pred.R.transpose();
        const Eigen::Vector3d p_end = nav_pred.p;

        // 2. Deskew Livox points into scan-end IMU frame, filtering confidence tag & range.
        const double min_r2 = params.min_range_m * params.min_range_m;
        const double max_r2 = params.max_range_m * params.max_range_m;
        res.deskewed_imu.reserve(scan.points.size());
        for (const auto& pt : scan.points) {
            if ((pt.tag & 0x3C) != 0)
                continue;
            const double d2 = double(pt.x) * pt.x + double(pt.y) * pt.y + double(pt.z) * pt.z;
            if (!std::isfinite(d2) || d2 < min_r2 || d2 > max_r2)
                continue;
            const Eigen::Vector3d p_imu = R_imu_lidar * Eigen::Vector3d(pt.x, pt.y, pt.z) + t_imu_lidar;
            const uint64_t pt_t = scan_start_ns + uint64_t(pt.offset_time_ns);
            Eigen::Matrix3d R_t;
            Eigen::Vector3d p_t;
            if (!interpolatePose(res.scan_imu_poses, pt_t, R_t, p_t, 200'000'000ULL)) {
                R_t = nav_pred.R;
                p_t = nav_pred.p;
            }
            const Eigen::Vector3d p_world_pred = R_t * p_imu + p_t;
            res.deskewed_imu.push_back(R_end_T * (p_world_pred - p_end));
        }
        res.scan_reg = voxelDownsample(res.deskewed_imu, params.reg_voxel_m);

        // 3. Iterated Extended Kalman Filter (IESKF) measurement update against voxel surfel map.
        if (surfel_map.voxelCount() > 50 && res.scan_reg.size() > 50) {
            const Eigen::Matrix<double, 18, 18> I18 = Eigen::Matrix<double, 18, 18>::Identity();
            const Eigen::Matrix<double, 18, 18> P_inv = (nav_pred.P + I18 * 1e-7).inverse();
            constexpr double kMeasInvVar = 1.0 / (0.04 * 0.04);
            constexpr double kHuberDelta = 0.15;

            Eigen::Matrix<double, 18, 18> final_A = P_inv;
            for (int iter = 0; iter < 5; ++iter) {
                Eigen::Matrix<double, 18, 18> HTH = Eigen::Matrix<double, 18, 18>::Zero();
                Eigen::Matrix<double, 18, 1> HTr = Eigen::Matrix<double, 18, 1>::Zero();
                size_t valid_obs = 0;
                double sq_sum = 0.0;

                for (const auto& pb : res.scan_reg) {
                    const Eigen::Vector3d pw = nav.R * pb + nav.p;
                    Eigen::Vector3d c_pln, n_pln;
                    if (!surfel_map.findNearestPlane(pw, 0.85 * 0.85, c_pln, n_pln))
                        continue;
                    const double r = n_pln.dot(pw - c_pln);
                    const double ar = std::abs(r);
                    if (ar > 0.65)
                        continue;
                    const double hw = ar <= kHuberDelta ? 1.0 : (kHuberDelta / ar);
                    const double w = hw * kMeasInvVar;

                    Eigen::Matrix<double, 1, 6> J6;
                    J6.head<3>() = -n_pln.transpose() * nav.R * engine::skew(pb);
                    J6.tail<3>() = n_pln.transpose();

                    HTH.block<6, 6>(0, 0).noalias() += w * (J6.transpose() * J6);
                    HTr.head<6>().noalias() += w * (J6.transpose() * r);
                    ++valid_obs;
                    sq_sum += r * r;
                }

                res.inliers = valid_obs;
                res.rmse_m = valid_obs > 0 ? std::sqrt(sq_sum / double(valid_obs)) : 0.0;
                if (valid_obs < 30)
                    break;

                Eigen::Matrix<double, 18, 1> dx_prior;
                dx_prior.segment<3>(0) = engine::logSO3(nav_pred.R.transpose() * nav.R);
                dx_prior.segment<3>(3) = nav.p - nav_pred.p;
                dx_prior.segment<3>(6) = nav.v - nav_pred.v;
                dx_prior.segment<3>(9) = nav.bg - nav_pred.bg;
                dx_prior.segment<3>(12) = nav.ba - nav_pred.ba;
                dx_prior.segment<3>(15) = nav.g - nav_pred.g;

                final_A = HTH + P_inv;
                const Eigen::Matrix<double, 18, 1> rhs = -(HTr + P_inv * dx_prior);
                const Eigen::Matrix<double, 18, 1> delta = final_A.ldlt().solve(rhs);
                if (!delta.allFinite())
                    break;

                nav.R = engine::orthonormalizeSO3(nav.R * engine::expSO3(delta.segment<3>(0)));
                nav.p += delta.segment<3>(3);
                nav.v += delta.segment<3>(6);
                nav.bg += delta.segment<3>(9);
                nav.ba += delta.segment<3>(12);
                nav.g += delta.segment<3>(15);
                if (nav.g.norm() > 1e-3)
                    nav.g = nav.g.normalized() * params.gravity_mag;

                if (delta.head<6>().norm() < 1e-4)
                    break;
            }

            nav.P = final_A.ldlt().solve(I18);
            nav.P = 0.5 * (nav.P + nav.P.transpose());
        }

        // 4. Smoothly endpoint-correct scan's IMU poses.
        const Eigen::Matrix3d dR_end = nav_pred.R.transpose() * nav.R;
        const Eigen::Vector3d dth_end = engine::logSO3(dR_end);
        const Eigen::Vector3d dp_end = nav.p - nav_pred.p;
        const double span_ns = (last_scan_end_ns > 0 && scan_end_ns > last_scan_end_ns)
                                   ? double(scan_end_ns - last_scan_end_ns)
                                   : 0.0;
        for (size_t i = 1; i < res.scan_imu_poses.size(); ++i) {
            const double a = span_ns > 0.0
                                 ? std::clamp(double(res.scan_imu_poses[i].t_ns - last_scan_end_ns) / span_ns, 0.0, 1.0)
                                 : 1.0;
            res.scan_imu_poses[i].R = engine::orthonormalizeSO3(res.scan_imu_poses[i].R * engine::expSO3(a * dth_end));
            res.scan_imu_poses[i].p += a * dp_end;
        }

        last_scan_end_ns = scan_end_ns;
        res.accepted = true;
        return res;
    }

} // namespace lfs::slam::lidar
