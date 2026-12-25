/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar/ieskf.hpp"

#include <Eigen/Dense>
#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace lfs::slam::lidar {

    // Frozen body-frame scan-to-anchor map used to veto smooth constant-velocity ZUPT latch-ups,
    // sustained low-g accelerations, and slow tripod pans while preserving fast real-dwell locking.
    struct ZuptAnchorMap {
        VoxelSurfelMap fine_map{0.50, 16, 0.06, 12'000};
        VoxelSurfelMap coarse_map{0.90, 20, 0.08, 6'000};
        bool has_map = false;
        int densify_scans = 0;
        uint64_t anchor_t_ns = 0;
        uint32_t quiet_scans = 0;
        Eigen::Vector3d f_raw_anchor = Eigen::Vector3d::Zero();
        Eigen::Matrix3d R_gyro_cum = Eigen::Matrix3d::Identity();
        Eigen::Matrix3d R_rot_lidar_prev = Eigen::Matrix3d::Identity();
        // Rolling pan-onset baseline so a slow tripod pan starting after a long static dwell
        // is measured over the pan window rather than diluted by prior stationary duration.
        uint64_t pan_ref_t_ns = 0;
        Eigen::Matrix3d R_gyro_pan_ref = Eigen::Matrix3d::Identity();
        Eigen::Matrix3d R_lidar_pan_ref = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_ak_prev = Eigen::Vector3d::Zero();
        bool has_t_prev = false;
        // World-frame specific force remembered across brief jerk onsets (<= 3 s) from a verified
        // rest dwell so smooth low-g acceleration (e.g. 0.5 m/s^2) cannot re-anchor and re-latch ZUPT.
        bool has_rest_ref = false;
        uint64_t rest_ref_t_ns = 0;
        Eigen::Vector3d f_world_rest = Eigen::Vector3d::Zero();
    };

    namespace {
        // Exact inverse right Jacobian of SO(3): d/d(dth) Log(R0^T * R * Exp(dth)) = J_r^{-1}(Log(R0^T * R)).
        Eigen::Matrix3d rightJacobianInverseSO3(const Eigen::Vector3d& phi) noexcept {
            const double theta2 = phi.squaredNorm();
            const Eigen::Matrix3d K = engine::skew(phi);
            double coeff = 1.0 / 12.0;
            if (theta2 > 1e-8) {
                const double theta = std::sqrt(theta2);
                const double half = 0.5 * theta;
                const double cot_half = std::cos(half) / std::max(std::sin(half), 1e-12);
                coeff = (1.0 / theta2) - (0.5 * cot_half / theta);
            } else {
                coeff = (1.0 / 12.0) + theta2 / 720.0;
            }
            return Eigen::Matrix3d::Identity() + 0.5 * K + coeff * (K * K);
        }
    } // namespace

    ImuInitResult initImuFromStatic(
        const std::vector<Ros1ImuSample>& samples,
        const LioParams& params,
        NavState& nav_out,
        const bool allow_moving_fallback) {
        ImuInitResult res;
        const size_t min_needed = allow_moving_fallback ? std::min<size_t>(10, params.imu_init_min_samples)
                                                        : params.imu_init_min_samples;
        if (samples.size() < min_needed)
            return res;

        // Evaluate the latest window for stillness; on moving fallback use the opening window so
        // initial gravity aligns with the beginning of the capture.
        const size_t win = std::min(samples.size(), params.imu_init_min_samples);
        auto evalWindow = [&](const size_t begin, const size_t count, Eigen::Vector3d& acc_mean_out,
                              Eigen::Vector3d& gyro_mean_out, double& gyro_std_out) {
            acc_mean_out.setZero();
            gyro_mean_out.setZero();
            for (size_t i = begin; i < begin + count; ++i) {
                acc_mean_out += Eigen::Vector3d(samples[i].accel[0], samples[i].accel[1], samples[i].accel[2]);
                gyro_mean_out += Eigen::Vector3d(samples[i].gyro[0], samples[i].gyro[1], samples[i].gyro[2]);
            }
            acc_mean_out /= double(count);
            gyro_mean_out /= double(count);
            double gyro_var = 0.0;
            for (size_t i = begin; i < begin + count; ++i) {
                const Eigen::Vector3d dg =
                    Eigen::Vector3d(samples[i].gyro[0], samples[i].gyro[1], samples[i].gyro[2]) - gyro_mean_out;
                gyro_var += dg.squaredNorm();
            }
            gyro_std_out = std::sqrt(gyro_var / double(count));
        };

        Eigen::Vector3d acc_mean = Eigen::Vector3d::Zero();
        Eigen::Vector3d gyro_mean = Eigen::Vector3d::Zero();
        double gyro_std = 0.0;
        evalWindow(samples.size() - win, win, acc_mean, gyro_mean, gyro_std);
        res.gyro_std = gyro_std;
        constexpr double kMaxStaticGyroMeanRadS = 0.25;
        res.static_verified =
            (gyro_std < params.imu_init_max_gyro_std_rad_s) && (gyro_mean.norm() < kMaxStaticGyroMeanRadS);
        if (!res.static_verified) {
            if (!allow_moving_fallback)
                return res;
            evalWindow(0, win, acc_mean, gyro_mean, gyro_std);
            res.gyro_std = gyro_std;
            res.static_verified =
                (gyro_std < params.imu_init_max_gyro_std_rad_s) && (gyro_mean.norm() < kMaxStaticGyroMeanRadS);
        }
        res.raw_accel_norm = acc_mean.norm();
        if (!(res.raw_accel_norm > 0.25))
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
        nav_out.gravity_locked = res.static_verified;

        nav_out.P.setZero();
        nav_out.P.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (res.static_verified ? 1e-4 : 1e-2);
        nav_out.P.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 1e-4;
        nav_out.P.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * (res.static_verified ? 1e-2 : 6.25);
        nav_out.P.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * (res.static_verified ? 1e-4 : 1e-3);
        nav_out.P.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * (res.static_verified ? 1e-2 : 1e-1);
        nav_out.P.block<3, 3>(15, 15) = Eigen::Matrix3d::Identity() * (res.static_verified ? 1e-8 : 1e-2);

        res.initialized = true;
        return res;
    }

    bool computeRelativePoseCovariance(
        const KeyframePoseClone& clone,
        const NavState& nav,
        Eigen::Matrix<double, 6, 6>& Sigma_ij_out) noexcept {
        if (!clone.active || !clone.P_ii.allFinite() || !clone.P_xi.allFinite() || !nav.P.allFinite())
            return false;
        const Eigen::Matrix3d RiT = clone.R_anchor.transpose();
        const Eigen::Matrix3d Rij = RiT * nav.R;
        const Eigen::Vector3d tij = RiT * (nav.p - clone.p_anchor);

        Eigen::Matrix<double, 6, 6> Ji = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 6> Jj = Eigen::Matrix<double, 6, 6>::Zero();
        Ji.block<3, 3>(0, 0) = -Rij.transpose();
        Ji.block<3, 3>(3, 0) = engine::skew(tij);
        Ji.block<3, 3>(3, 3) = -RiT;
        Jj.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
        Jj.block<3, 3>(3, 3) = RiT;

        const Eigen::Matrix<double, 6, 6> Pjj = nav.P.block<6, 6>(0, 0);
        const Eigen::Matrix<double, 6, 6> Pji = clone.P_xi.topRows<6>();
        Eigen::Matrix<double, 6, 6> S =
            Ji * clone.P_ii * Ji.transpose() + Jj * Pjj * Jj.transpose() +
            Ji * Pji.transpose() * Jj.transpose() + Jj * Pji * Ji.transpose();
        S = (0.5 * (S + S.transpose())).eval();
        if (!S.allFinite())
            return false;
        // Project any tiny numerical negative eigenvalues to 0 so Sigma_ij is strictly PSD.
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(S);
        if (eig.info() != Eigen::Success)
            return false;
        const Eigen::Matrix<double, 6, 1> ev = eig.eigenvalues().cwiseMax(0.0);
        Sigma_ij_out = eig.eigenvectors() * ev.asDiagonal() * eig.eigenvectors().transpose();
        Sigma_ij_out = (0.5 * (Sigma_ij_out + Sigma_ij_out.transpose())).eval();
        return Sigma_ij_out.allFinite();
    }

    void propagateImuStep(
        NavState& nav,
        const Ros1ImuSample& imu,
        const double accel_scale,
        const double dt_total,
        KeyframePoseClone* kf_clone) {
        if (!(dt_total > 0.0) || dt_total > 2.0)
            return;
        const Eigen::Vector3d wm = Eigen::Vector3d(imu.gyro[0], imu.gyro[1], imu.gyro[2]) - nav.bg;
        const Eigen::Vector3d am = Eigen::Vector3d(imu.accel[0], imu.accel[1], imu.accel[2]) * accel_scale - nav.ba;

        // Sub-step any IMU gap (> 50 ms) with inflated process noise rather than silently skipping it.
        const int n_sub = (dt_total > 0.05) ? std::min(40, int(std::ceil(dt_total / 0.05))) : 1;
        const double dt = dt_total / double(n_sub);
        const double gap_inflate = (dt_total > 0.10) ? (1.0 + 4.0 * dt_total) : 1.0;

        constexpr double kGyroNoise = 0.015;
        constexpr double kAccNoise = 0.15;
        constexpr double kBgWalk = 1e-4;
        constexpr double kBaWalk = 2e-5;

        for (int s = 0; s < n_sub; ++s) {
            const Eigen::Matrix3d R_prev = nav.R;
            const Eigen::Vector3d a_world = R_prev * am + nav.g;

            nav.p += nav.v * dt + 0.5 * a_world * (dt * dt);
            nav.v += a_world * dt;
            nav.R = engine::orthonormalizeSO3(R_prev * engine::expSO3(wm * dt));

            const double dt2 = dt * dt;
            const double dt3 = dt2 * dt;
            const Eigen::Matrix3d skew_am = engine::skew(am);

            Eigen::Matrix<double, 18, 18> F = Eigen::Matrix<double, 18, 18>::Identity();
            F.block<3, 3>(0, 0) = engine::expSO3(-wm * dt);
            F.block<3, 3>(0, 9) = -Eigen::Matrix3d::Identity() * dt;
            F.block<3, 3>(3, 0) = -0.5 * R_prev * skew_am * dt2;
            F.block<3, 3>(3, 6) = Eigen::Matrix3d::Identity() * dt;
            F.block<3, 3>(3, 12) = -0.5 * R_prev * dt2;
            F.block<3, 3>(6, 0) = -R_prev * skew_am * dt;
            F.block<3, 3>(6, 12) = -R_prev * dt;
            if (!nav.gravity_locked) {
                F.block<3, 3>(3, 15) = 0.5 * Eigen::Matrix3d::Identity() * dt2;
                F.block<3, 3>(6, 15) = Eigen::Matrix3d::Identity() * dt;
            }

            Eigen::Matrix<double, 18, 18> Q = Eigen::Matrix<double, 18, 18>::Zero();
            const double gn2 = (kGyroNoise * gap_inflate) * (kGyroNoise * gap_inflate);
            const double an2 = (kAccNoise * gap_inflate) * (kAccNoise * gap_inflate);
            Q.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (gn2 * dt);
            Q.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (0.25 * an2 * dt3);
            Q.block<3, 3>(3, 6) = Eigen::Matrix3d::Identity() * (0.5 * an2 * dt2);
            Q.block<3, 3>(6, 3) = Q.block<3, 3>(3, 6);
            Q.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * (an2 * dt);
            Q.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * (kBgWalk * kBgWalk * dt);
            Q.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * (kBaWalk * kBaWalk * dt);
            nav.P = F * nav.P * F.transpose() + Q;
            nav.P = (0.5 * (nav.P + nav.P.transpose())).eval();
            if (kf_clone != nullptr && kf_clone->active) {
                kf_clone->P_xi = F * kf_clone->P_xi;
            }
        }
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

    std::vector<uint8_t> filterLivoxScanInliers(
        const LivoxLidarScan& scan,
        const double min_range_m,
        const double max_range_m) {
        const size_t n = scan.points.size();
        std::vector<uint8_t> keep(n, 0);
        if (n == 0)
            return keep;

        const double min_r2 = min_range_m * min_range_m;
        const double max_r2 = max_range_m * max_range_m;
        thread_local std::vector<float> ranges;
        thread_local std::array<std::vector<size_t>, 16> by_line;
        ranges.assign(n, 0.0f);
        for (auto& v : by_line)
            v.clear();

        for (size_t i = 0; i < n; ++i) {
            const auto& pt = scan.points[i];
            const double d2 = double(pt.x) * pt.x + double(pt.y) * pt.y + double(pt.z) * pt.z;
            const bool finite_pos = std::isfinite(d2) && d2 > 1e-8;
            if (finite_pos)
                ranges[i] = static_cast<float>(std::sqrt(d2));
            if (pt.line < by_line.size())
                by_line[pt.line].push_back(i);
            if ((pt.tag & 0x3C) == 0 && finite_pos && d2 >= min_r2 && d2 <= max_r2)
                keep[i] = 1;
        }

        // Per-laser-line firing-order continuity filter: rejects lone sky/dust returns surrounded by
        // missing returns (r=0) and mixed-beam flying pixels across foreground/background range jumps.
        // The angular adjacency guard (cos_a >= 0.995, ~5.7 deg) ensures only genuine neighbor rays
        // are compared even when ring metadata is absent (all line == 0).
        constexpr uint32_t kMaxNeighborDtNs = 2'000'000U; // 2 ms along one scan line (~100x Mid-360 firing period)
        constexpr float kAdjacentRayCosMin = 0.995f;      // ~5.7 deg angular adjacency guard

        auto evalNeighbor = [&](const size_t curr_idx, const size_t nb_idx,
                                bool& is_adj_out, bool& is_disc_out, bool& is_edge_disc_out) {
            is_adj_out = false;
            is_disc_out = false;
            is_edge_disc_out = false;
            const auto& cur = scan.points[curr_idx];
            const auto& nb = scan.points[nb_idx];
            const uint32_t dt = cur.offset_time_ns >= nb.offset_time_ns
                                    ? (cur.offset_time_ns - nb.offset_time_ns)
                                    : (nb.offset_time_ns - cur.offset_time_ns);
            if (dt > kMaxNeighborDtNs)
                return;
            const float rc = ranges[curr_idx];
            const float rn = ranges[nb_idx];
            if (rn < 1e-3f) {
                // Missing / open-sky return adjacent in firing order.
                is_adj_out = true;
                is_disc_out = true;
                is_edge_disc_out = true;
                return;
            }
            const float inv_prod = 1.0f / (rc * rn);
            const float cos_a = (cur.x * nb.x + cur.y * nb.y + cur.z * nb.z) * inv_prod;
            if (cos_a < kAdjacentRayCosMin)
                return;
            is_adj_out = true;
            const float dr = std::abs(rc - rn);
            const float thr = std::max(0.35f, 0.06f * rc);
            const float edge_thr = std::max(0.25f, 0.04f * rc);
            is_disc_out = (dr > thr);
            is_edge_disc_out = (dr > edge_thr);
        };

        for (const auto& line_pts : by_line) {
            const size_t len = line_pts.size();
            if (len < 3)
                continue;
            for (size_t k = 0; k < len; ++k) {
                const size_t idx = line_pts[k];
                if (!keep[idx])
                    continue;
                const auto& pt = scan.points[idx];
                bool prev_adj = false, prev_disc = false, prev_edge = false;
                bool next_adj = false, next_disc = false, next_edge = false;
                if (k > 0)
                    evalNeighbor(idx, line_pts[k - 1], prev_adj, prev_disc, prev_edge);
                if (k + 1 < len)
                    evalNeighbor(idx, line_pts[k + 1], next_adj, next_disc, next_edge);

                if (prev_adj && next_adj && prev_disc && next_disc) {
                    keep[idx] = 0;
                    continue;
                }
                if ((pt.tag & 0x03) != 0 && ((prev_adj && prev_edge) || (next_adj && next_edge))) {
                    keep[idx] = 0;
                    continue;
                }
                if (pt.reflectivity == 0 && ranges[idx] > 10.0f &&
                    ((prev_adj && prev_disc) || (next_adj && next_disc))) {
                    keep[idx] = 0;
                    continue;
                }
            }
        }
        return keep;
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
        NavState& nav,
        KeyframePoseClone* kf_clone) {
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
        const Eigen::Matrix3d nav_start_R = nav.R;
        const Eigen::Vector3d nav_start_p = nav.p;
        const Eigen::Vector3d nav_start_v = nav.v;
        res.scan_imu_poses.push_back({t_cursor, nav.R, nav.p});

        Ros1ImuSample last_imu{};
        bool have_last_imu = false;
        Eigen::Vector3d calm_accel_raw_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d scan_acc_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d scan_acc_raw_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d scan_acc_sq_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d scan_gyro_raw_sum = Eigen::Vector3d::Zero();
        Eigen::Matrix3d dR_gyro_scan = Eigen::Matrix3d::Identity();
        double scan_gyro_max = 0.0;
        size_t scan_imu_count = 0;
        while (!imu_buffer.empty() && imu_buffer.front().timestamp_ns <= t_cursor) {
            last_imu = imu_buffer.front();
            have_last_imu = true;
            imu_buffer.pop_front();
        }
        while (!imu_buffer.empty() && imu_buffer.front().timestamp_ns <= scan_end_ns) {
            const auto imu = imu_buffer.front();
            imu_buffer.pop_front();
            const double dt = double(imu.timestamp_ns - t_cursor) * 1e-9;
            propagateImuStep(nav, imu, accel_scale, dt, kf_clone);
            const Eigen::Vector3d w_raw(imu.gyro[0], imu.gyro[1], imu.gyro[2]);
            const Eigen::Vector3d wm = w_raw - nav.bg;
            if (dt > 0.0 && dt < 0.5)
                dR_gyro_scan = dR_gyro_scan * engine::expSO3(wm * dt);
            const Eigen::Vector3d a_raw =
                Eigen::Vector3d(imu.accel[0], imu.accel[1], imu.accel[2]) * accel_scale;
            const Eigen::Vector3d am = a_raw - nav.ba;
            const double am_norm = am.norm();
            const double wm_norm = wm.norm();
            scan_acc_sum += am;
            scan_acc_raw_sum += a_raw;
            scan_acc_sq_sum += am.cwiseProduct(am);
            scan_gyro_raw_sum += w_raw;
            scan_gyro_max = std::max(scan_gyro_max, wm_norm);
            ++scan_imu_count;
            if (wm_norm < 0.28 && std::abs(am_norm - params.gravity_mag) < 0.9 && am_norm > 1.0) {
                calm_accel_raw_sum += a_raw;
                res.calm_accel_body_sum += am / am_norm;
                ++res.calm_accel_count;
            }
            t_cursor = imu.timestamp_ns;
            res.scan_imu_poses.push_back({t_cursor, nav.R, nav.p});
            last_imu = imu;
            have_last_imu = true;
        }
        bool imu_calm_gravity = false;
        bool imu_still_kin = false;
        Eigen::Vector3d scan_a_mean = Eigen::Vector3d::Zero();
        Eigen::Vector3d scan_a_raw_mean = Eigen::Vector3d::Zero();
        if (scan_imu_count >= 5) {
            scan_a_mean = scan_acc_sum / double(scan_imu_count);
            scan_a_raw_mean = scan_acc_raw_sum / double(scan_imu_count);
            const Eigen::Vector3d a_var =
                (scan_acc_sq_sum / double(scan_imu_count) - scan_a_mean.cwiseProduct(scan_a_mean)).cwiseMax(0.0);
            const double a_std = std::sqrt(a_var.sum());
            const double a_mag_err = std::abs(scan_a_mean.norm() - params.gravity_mag);
            // Vector world-frame proper-acceleration residual rejects sustained horizontal linear
            // acceleration (which barely changes scalar |a|) while tolerating up to ~4.4 deg (calm)
            // / ~4.1 deg (static) of tilt error before gravity/PGO converges.
            const double a_world_err = nav.gravity_locked ? (nav.R * scan_a_mean + nav.g).norm() : a_mag_err;
            if (scan_gyro_max < 0.06 && a_std < 0.08 && a_mag_err < 0.40 && a_world_err < 0.75) {
                imu_calm_gravity = true;
            }
            imu_still_kin =
                (scan_imu_count >= 12 || (nav.static_imu_streak >= 3u && scan_imu_count >= 5)) &&
                scan_gyro_max < 0.035 && a_std < 0.045 && a_mag_err < 0.35 && a_world_err < 0.70;
        }
        res.imu_calm_gravity = imu_calm_gravity;
        if (t_cursor < scan_end_ns && have_last_imu) {
            const double dt = double(scan_end_ns - t_cursor) * 1e-9;
            propagateImuStep(nav, last_imu, accel_scale, dt, kf_clone);
            const Eigen::Vector3d wm_ext =
                Eigen::Vector3d(last_imu.gyro[0], last_imu.gyro[1], last_imu.gyro[2]) - nav.bg;
            if (dt > 0.0 && dt < 0.5)
                dR_gyro_scan = dR_gyro_scan * engine::expSO3(wm_ext * dt);
            ++res.extrapolated_imu_steps;
            res.scan_imu_poses.push_back({scan_end_ns, nav.R, nav.p});
        } else if (res.scan_imu_poses.back().t_ns < scan_end_ns) {
            res.scan_imu_poses.push_back({scan_end_ns, nav.R, nav.p});
        }

        // 2. Filter confidence tags & scanline flying pixels, then verify physical stillness
        // via a frozen body-frame scan-to-anchor check (completely independent of nav.v, nav.p,
        // and live surfel_map mutations) that vetoes smooth constant-velocity motion, sustained
        // low-g acceleration, and slow tripod pans without delaying genuine handheld stops.
        const auto inlier_mask = filterLivoxScanInliers(scan, params.min_range_m, params.max_range_m);
        auto clearAnchorMap = [](std::shared_ptr<ZuptAnchorMap>& ptr) {
            if (!ptr)
                return;
            if (ptr->has_rest_ref) {
                if (ptr->has_map) {
                    auto keep = std::make_shared<ZuptAnchorMap>();
                    keep->has_rest_ref = true;
                    keep->rest_ref_t_ns = ptr->rest_ref_t_ns;
                    keep->f_world_rest = ptr->f_world_rest;
                    ptr = std::move(keep);
                }
            } else {
                ptr.reset();
            }
        };
        if (nav.zupt_anchor && nav.zupt_anchor->has_rest_ref &&
            (scan_end_ns < nav.zupt_anchor->rest_ref_t_ns ||
             scan_end_ns - nav.zupt_anchor->rest_ref_t_ns > 800'000'000ULL)) {
            nav.zupt_anchor->has_rest_ref = false;
            if (!nav.zupt_anchor->has_map)
                nav.zupt_anchor.reset();
        }
        if (nav.static_imu_streak == 0u && nav.zupt_anchor && nav.zupt_anchor->has_map &&
            nav.zupt_anchor->quiet_scans >= 3u)
            clearAnchorMap(nav.zupt_anchor);

        bool imu_physically_static = false;
        bool zaru_allowed = true;
        uint32_t static_credit = 1u;
        if (imu_still_kin) {
            if (!nav.gravity_locked) {
                imu_physically_static = true;
            } else {
                const Eigen::Vector3d f_world_now = nav.R * scan_a_mean;
                const bool recent_rest_accel =
                    nav.zupt_anchor && nav.zupt_anchor->has_rest_ref &&
                    (f_world_now - nav.zupt_anchor->f_world_rest).norm() > 0.30 &&
                    (f_world_now + nav.g).norm() >
                        (nav.zupt_anchor->f_world_rest + nav.g).norm() + 0.20;
                if (recent_rest_accel) {
                    // Sustained linear acceleration immediately following a verified rest dwell:
                    // reject ZUPT/calm-gravity without extending the verified-rest expiry timestamp
                    // so a genuine return-to-rest can never be permanently suppressed.
                    clearAnchorMap(nav.zupt_anchor);
                    res.imu_calm_gravity = false;
                    imu_calm_gravity = false;
                } else {
                    const Eigen::Vector3d log_dR_gyro = engine::logSO3(dR_gyro_scan);
                    const double scan_dur_ns = scan_end_ns > scan_start_ns ? double(scan_end_ns - scan_start_ns) : 0.0;

                    // Extract rotation-only-deskewed body-frame points at scan_end (zero nav.v coupling).
                    auto collectRotDeskewed = [&](const size_t max_pts) {
                        std::vector<Eigen::Vector3d> pts;
                        if (scan.points.empty())
                            return pts;
                        const size_t stride = std::max<size_t>(1, scan.points.size() / max_pts);
                        pts.reserve(std::min(scan.points.size(), max_pts + 64));
                        for (size_t i = 0; i < scan.points.size(); i += stride) {
                            if (!inlier_mask[i])
                                continue;
                            const auto& pt = scan.points[i];
                            const Eigen::Vector3d pb = R_imu_lidar * Eigen::Vector3d(pt.x, pt.y, pt.z) + t_imu_lidar;
                            const double r2 = pb.squaredNorm();
                            if (r2 < 0.64 || r2 > 484.0)
                                continue;
                            const double alpha_pt =
                                scan_dur_ns > 0.0 ? std::clamp(double(pt.offset_time_ns) / scan_dur_ns, 0.0, 1.0) : 1.0;
                            const Eigen::Vector3d p_rot_end = pb - ((1.0 - alpha_pt) * log_dR_gyro).cross(pb);
                            pts.push_back(p_rot_end);
                        }
                        return pts;
                    };

                    if (!nav.zupt_anchor || !nav.zupt_anchor->has_map) {
                        auto anchor = std::make_shared<ZuptAnchorMap>();
                        if (nav.zupt_anchor && nav.zupt_anchor->has_rest_ref) {
                            anchor->has_rest_ref = true;
                            anchor->rest_ref_t_ns = nav.zupt_anchor->rest_ref_t_ns;
                            anchor->f_world_rest = nav.zupt_anchor->f_world_rest;
                        }
                        anchor->has_map = true;
                        anchor->anchor_t_ns = scan_end_ns;
                        anchor->pan_ref_t_ns = scan_end_ns;
                        anchor->f_raw_anchor = scan_a_raw_mean;
                        const auto anchor_pts = collectRotDeskewed(5000);
                        if (!anchor_pts.empty()) {
                            anchor->fine_map.insert(anchor_pts);
                            anchor->fine_map.finalizePlanes();
                            anchor->coarse_map.insert(anchor_pts);
                            anchor->coarse_map.finalizePlanes();
                        }
                        nav.zupt_anchor = std::move(anchor);
                        // On scan 0, allow streak 0->1 when speed is modest (< 0.55 m/s) so genuine stops
                        // lock on scan 2 (0.2s) with zero latency; ZUPT only activates at streak >= 3 after
                        // scans 1 and 2 pass the frozen-anchor motion veto.
                        if (nav_start_v.norm() < 0.55)
                            imu_physically_static = true;
                    } else {
                        auto& anchor = *nav.zupt_anchor;
                        anchor.R_gyro_cum = engine::orthonormalizeSO3(anchor.R_gyro_cum * dR_gyro_scan);
                        const auto query_pts = collectRotDeskewed(900);

                        // 1. Pure 3-DOF translation solve under pure gyro rotation (R = R_gyro_cum)
                        // starting from t_ak = 0 with eigen-truncated updates along observed axes only:
                        // eliminates both tilt-translation lever-arm jitter AND unconstrained-axis drift
                        // when n_obs_t < 3 (e.g. open park ground + single facade).
                        const Eigen::Matrix3d R_ak = anchor.R_gyro_cum;
                        Eigen::Vector3d t_ak = Eigen::Vector3d::Zero();
                        Eigen::Matrix3d Lam_t = Eigen::Matrix3d::Zero();
                        size_t valid_anchor_obs = 0;
                        constexpr double kObsLamT = 1.0 / (0.025 * 0.025);

                        if (!query_pts.empty() &&
                            (anchor.fine_map.voxelCount() > 0 || anchor.coarse_map.voxelCount() > 0)) {
                            constexpr double kHuberAnchor = 0.06;
                            for (int it = 0; it < 3; ++it) {
                                Eigen::Matrix3d H3 = Eigen::Matrix3d::Zero();
                                Eigen::Vector3d g3 = Eigen::Vector3d::Zero();
                                size_t n_valid = 0;
                                for (const auto& pk : query_pts) {
                                    const Eigen::Vector3d qa = R_ak * pk + t_ak;
                                    Eigen::Vector3d c_pln, n_pln;
                                    float w_surf = 1.0f;
                                    bool hit = anchor.fine_map.findNearestPlane(qa, 0.36, c_pln, n_pln, 1, &w_surf);
                                    if (!hit || w_surf < 0.25f) {
                                        w_surf = 1.0f;
                                        hit = anchor.coarse_map.findNearestPlane(qa, 0.64, c_pln, n_pln, 1, &w_surf);
                                    }
                                    if (!hit || w_surf < 0.25f)
                                        continue;
                                    const double r = n_pln.dot(qa - c_pln);
                                    const double ar = std::abs(r);
                                    if (ar >= 0.25)
                                        continue;
                                    const double hw = ar <= kHuberAnchor ? 1.0 : (kHuberAnchor / ar);
                                    const double sigma = 0.05 + 0.0025 * pk.norm();
                                    const double w = hw * double(w_surf) / (sigma * sigma);
                                    H3.noalias() += w * (n_pln * n_pln.transpose());
                                    g3.noalias() += (w * r) * n_pln;
                                    ++n_valid;
                                }
                                H3 = (0.5 * (H3 + H3.transpose())).eval();
                                Lam_t = H3;
                                valid_anchor_obs = n_valid;
                                if (n_valid < 12)
                                    break;
                                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_step(H3);
                                if (eig_step.info() != Eigen::Success)
                                    break;
                                const Eigen::Vector3d ev_s = eig_step.eigenvalues().cwiseMax(0.0);
                                const Eigen::Matrix3d V_s = eig_step.eigenvectors();
                                Eigen::Vector3d dt_step = Eigen::Vector3d::Zero();
                                for (int j = 0; j < 3; ++j) {
                                    if (ev_s(j) >= kObsLamT) {
                                        const Eigen::Vector3d q_j = V_s.col(j);
                                        dt_step -= (q_j.dot(g3) / ev_s(j)) * q_j;
                                    }
                                }
                                if (!dt_step.allFinite())
                                    break;
                                t_ak += dt_step;
                                if (dt_step.norm() < 1e-4)
                                    break;
                            }
                        }

                        // 2. Relative specific-force check in anchor body frame: cancels ba & global tilt
                        // exactly and immediately breaks ZUPT on smooth horizontal acceleration (>= 0.30 m/s^2).
                        const double rel_f_err = (anchor.R_gyro_cum * scan_a_raw_mean - anchor.f_raw_anchor).norm();
                        const Eigen::Vector3d th_gyro = engine::logSO3(anchor.R_gyro_cum);

                        const double v_norm = nav.v.norm();
                        const Eigen::Vector3d v_dir_anchor =
                            v_norm > 1e-6 ? (R_ak * (nav.R.transpose() * (nav.v / v_norm))).normalized()
                                          : Eigen::Vector3d::Zero();

                        int n_obs_t = 0;
                        double v_obs_proj2 = 0.0;
                        bool fast_move_veto = false;
                        bool mono_slow_veto = false;
                        bool proven_still_recovery = true;
                        if (valid_anchor_obs >= 12) {
                            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_t(Lam_t);
                            if (eig_t.info() == Eigen::Success) {
                                const Eigen::Vector3d ev_t = eig_t.eigenvalues().cwiseMax(0.0);
                                const Eigen::Matrix3d V_t = eig_t.eigenvectors();
                                Eigen::Vector3d t_obs_cur = Eigen::Vector3d::Zero();
                                Eigen::Vector3d t_obs_prev = Eigen::Vector3d::Zero();
                                Eigen::Matrix3d cov_obs = Eigen::Matrix3d::Zero();
                                double max_sig_obs = 0.0;
                                for (int j = 0; j < 3; ++j) {
                                    const Eigen::Vector3d q_j = V_t.col(j);
                                    if (ev_t(j) >= kObsLamT) {
                                        ++n_obs_t;
                                        const double proj_v = q_j.dot(v_dir_anchor);
                                        v_obs_proj2 += proj_v * proj_v;
                                        const double sig_j = 1.0 / std::sqrt(ev_t(j));
                                        const double cur_j = q_j.dot(t_ak);
                                        const double prev_j = q_j.dot(anchor.t_ak_prev);
                                        t_obs_cur += cur_j * q_j;
                                        t_obs_prev += prev_j * q_j;
                                        cov_obs.noalias() += (1.0 / ev_t(j)) * (q_j * q_j.transpose());
                                        max_sig_obs = std::max(max_sig_obs, sig_j);
                                        if (std::abs(cur_j) > 0.025 + 2.0 * sig_j)
                                            proven_still_recovery = false;
                                    }
                                }
                                if (n_obs_t > 0) {
                                    // Evaluate displacement & constant-velocity progression in the full
                                    // observable translation subspace (rotation-invariant across azimuths).
                                    const double d_cur = t_obs_cur.norm();
                                    const double d_prev = t_obs_prev.norm();
                                    const double sig_dir =
                                        d_cur > 1e-6
                                            ? std::sqrt(std::max(0.0, (t_obs_cur / d_cur).dot(cov_obs * (t_obs_cur / d_cur))))
                                            : max_sig_obs;
                                    if (anchor.has_t_prev && sig_dir <= 0.012 && d_cur > 0.014 + 1.5 * sig_dir &&
                                        d_prev > 0.008 && d_cur >= 1.65 * d_prev && d_cur > d_prev + 0.008 &&
                                        t_obs_cur.dot(t_obs_prev) > 0.5 * d_cur * d_prev) {
                                        mono_slow_veto = true;
                                    }
                                    if (d_cur > 0.12 + 3.0 * sig_dir)
                                        fast_move_veto = true;
                                }
                            } else {
                                proven_still_recovery = false;
                            }
                        } else {
                            proven_still_recovery = false;
                        }
                        // Recovering from a >= 0.55 m/s velocity state requires observability along the
                        // current velocity direction itself (blocks false ZUPT in corridors/tunnels).
                        if (n_obs_t < 2 || (v_norm >= 0.55 && v_obs_proj2 < 0.50))
                            proven_still_recovery = false;

                        // 3. Dual-confirmed angular-rate check for ZARU only: disable gyro-bias updates
                        // when BOTH integrated gyro and LiDAR (solved from pure-LiDAR history, never gyro)
                        // agree on a sustained physical angular rate >= 12 mrad/s in the same direction,
                        // measured over both total dwell and rolling pan-onset windows so a slow tripod
                        // pan starting after a long static dwell cannot be diluted below threshold.
                        const double dwell_dt_s =
                            (scan_end_ns > anchor.anchor_t_ns) ? (double(scan_end_ns - anchor.anchor_t_ns) * 1e-9) : 0.0;
                        const double scan_dt_s =
                            (last_scan_end_ns > 0 && scan_end_ns > last_scan_end_ns)
                                ? (double(scan_end_ns - last_scan_end_ns) * 1e-9)
                                : 0.1;
                        const double scan_gyro_rate = scan_dt_s > 1e-3 ? (log_dR_gyro.norm() / scan_dt_s) : 0.0;
                        if (scan_gyro_rate < 0.008) {
                            anchor.pan_ref_t_ns = scan_end_ns;
                            anchor.R_gyro_pan_ref = anchor.R_gyro_cum;
                            anchor.R_lidar_pan_ref = anchor.R_rot_lidar_prev;
                        }
                        const double pan_dt_s =
                            (scan_end_ns > anchor.pan_ref_t_ns) ? (double(scan_end_ns - anchor.pan_ref_t_ns) * 1e-9) : 0.0;
                        const Eigen::Vector3d th_gyro_pan =
                            engine::logSO3(anchor.R_gyro_pan_ref.transpose() * anchor.R_gyro_cum);
                        const double gyro_rate = dwell_dt_s >= 0.14 ? (th_gyro.norm() / dwell_dt_s) : 0.0;
                        const double gyro_rate_pan = pan_dt_s >= 0.14 ? (th_gyro_pan.norm() / pan_dt_s) : 0.0;
                        if (valid_anchor_obs >= 12 &&
                            ((gyro_rate >= 0.012 && th_gyro.norm() >= 0.0045) ||
                             (gyro_rate_pan >= 0.012 && th_gyro_pan.norm() >= 0.0045))) {
                            // Warm-start from previous pure-LiDAR rotation (never from gyro) so sustained
                            // slow pans stay inside the fine/coarse surfel capture basin beyond 6 deg.
                            Eigen::Matrix3d R_rot_lidar = anchor.R_rot_lidar_prev;
                            Eigen::Matrix3d last_Hr = Eigen::Matrix3d::Zero();
                            constexpr double kHuberRot = 0.06;
                            for (int it = 0; it < 3; ++it) {
                                Eigen::Matrix3d Hr = Eigen::Matrix3d::Zero();
                                Eigen::Vector3d gr = Eigen::Vector3d::Zero();
                                const Eigen::Matrix3d R_T = R_rot_lidar.transpose();
                                for (const auto& pk : query_pts) {
                                    const Eigen::Vector3d qa = R_rot_lidar * pk + t_ak;
                                    Eigen::Vector3d c_pln, n_pln;
                                    float w_surf = 1.0f;
                                    bool hit = anchor.fine_map.findNearestPlane(qa, 0.36, c_pln, n_pln, 1, &w_surf);
                                    if (!hit || w_surf < 0.25f) {
                                        w_surf = 1.0f;
                                        hit = anchor.coarse_map.findNearestPlane(qa, 0.64, c_pln, n_pln, 1, &w_surf);
                                    }
                                    if (!hit || w_surf < 0.25f)
                                        continue;
                                    const double r = n_pln.dot(qa - c_pln);
                                    const double ar = std::abs(r);
                                    if (ar >= 0.25)
                                        continue;
                                    const double hw = ar <= kHuberRot ? 1.0 : (kHuberRot / ar);
                                    const double sigma = 0.05 + 0.0025 * pk.norm();
                                    const double w = hw * double(w_surf) / (sigma * sigma);
                                    const Eigen::Vector3d jr = pk.cross(R_T * n_pln);
                                    Hr.noalias() += w * (jr * jr.transpose());
                                    gr.noalias() += (w * r) * jr;
                                }
                                Hr = (0.5 * (Hr + Hr.transpose())).eval();
                                last_Hr = Hr;
                                Eigen::Matrix3d Hr_reg = Hr;
                                Hr_reg.diagonal().array() += 1.0 / (0.20 * 0.20);
                                const Eigen::Vector3d dth = Hr_reg.ldlt().solve(-gr);
                                if (!dth.allFinite())
                                    break;
                                R_rot_lidar = engine::orthonormalizeSO3(R_rot_lidar * engine::expSO3(dth));
                                if (dth.norm() < 1e-4)
                                    break;
                            }
                            int n_obs_r = 0;
                            {
                                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_r(last_Hr);
                                constexpr double kObsLamR = 1.0 / (0.005 * 0.005);
                                if (eig_r.info() == Eigen::Success) {
                                    for (int j = 0; j < 3; ++j)
                                        if (eig_r.eigenvalues()(j) >= kObsLamR)
                                            ++n_obs_r;
                                }
                            }
                            if (n_obs_r >= 2)
                                anchor.R_rot_lidar_prev = R_rot_lidar;
                            const Eigen::Vector3d th_lidar = engine::logSO3(R_rot_lidar);
                            const double lidar_rate = dwell_dt_s > 0.0 ? (th_lidar.norm() / dwell_dt_s) : 0.0;
                            const Eigen::Vector3d th_lidar_pan =
                                engine::logSO3(anchor.R_lidar_pan_ref.transpose() * R_rot_lidar);
                            const double lidar_rate_pan = pan_dt_s > 0.0 ? (th_lidar_pan.norm() / pan_dt_s) : 0.0;
                            if (n_obs_r >= 2 &&
                                ((lidar_rate >= 0.012 && th_lidar.dot(th_gyro) > 0.0) ||
                                 (pan_dt_s >= 0.14 && lidar_rate_pan >= 0.012 && th_lidar_pan.dot(th_gyro_pan) > 0.0)))
                                zaru_allowed = false;
                        }

                        if (rel_f_err > 0.30) {
                            // Linear acceleration detected relative to the frozen anchor: veto ZUPT
                            // without promoting an unverified anchor to f_world_rest or extending expiry.
                            clearAnchorMap(nav.zupt_anchor);
                            res.imu_calm_gravity = false;
                            imu_calm_gravity = false;
                        } else if (nav.static_imu_streak < 3u) {
                            // Entry window (scans 1-2): reject proven smooth constant-velocity motion
                            // (v >= 0.12 m/s); otherwise preserve fast handheld stop locking (< 0.55 m/s)
                            // or recover from >= 0.55 m/s velocity slips after 3 consecutive verified still scans.
                            if (v_norm >= 0.55) {
                                if (!proven_still_recovery) {
                                    clearAnchorMap(nav.zupt_anchor);
                                } else {
                                    anchor.t_ak_prev = t_ak;
                                    anchor.has_t_prev = (valid_anchor_obs >= 12 && n_obs_t > 0);
                                    ++anchor.quiet_scans;
                                    if (anchor.densify_scans < 4 && valid_anchor_obs >= 12 && t_ak.norm() < 0.020) {
                                        auto dense_pts = collectRotDeskewed(3000);
                                        for (auto& p : dense_pts)
                                            p = R_ak * p + t_ak;
                                        if (!dense_pts.empty()) {
                                            anchor.fine_map.insert(dense_pts);
                                            anchor.fine_map.finalizePlanes();
                                            ++anchor.densify_scans;
                                        }
                                    }
                                    if (anchor.quiet_scans >= 3u) {
                                        imu_physically_static = true;
                                        static_credit = 3u;
                                        if ((f_world_now + nav.g).norm() < 0.35) {
                                            anchor.has_rest_ref = true;
                                            anchor.rest_ref_t_ns = scan_end_ns;
                                            anchor.f_world_rest = f_world_now;
                                        }
                                    }
                                }
                            } else if (v_norm >= 0.12 && (fast_move_veto || mono_slow_veto)) {
                                clearAnchorMap(nav.zupt_anchor);
                            } else {
                                anchor.t_ak_prev = t_ak;
                                anchor.has_t_prev = (valid_anchor_obs >= 12 && n_obs_t > 0);
                                ++anchor.quiet_scans;
                                if (anchor.densify_scans < 4 && valid_anchor_obs >= 12 && t_ak.norm() < 0.020) {
                                    auto dense_pts = collectRotDeskewed(3000);
                                    for (auto& p : dense_pts)
                                        p = R_ak * p + t_ak;
                                    if (!dense_pts.empty()) {
                                        anchor.fine_map.insert(dense_pts);
                                        anchor.fine_map.finalizePlanes();
                                        ++anchor.densify_scans;
                                    }
                                }
                                imu_physically_static = true;
                                if (nav.static_imu_streak + static_credit >= 3u &&
                                    (f_world_now + nav.g).norm() < 0.35) {
                                    anchor.has_rest_ref = true;
                                    anchor.rest_ref_t_ns = scan_end_ns;
                                    anchor.f_world_rest = f_world_now;
                                }
                            }
                        } else {
                            // Active dwell (streak >= 3): stays locked cleanly without outdoor sway or
                            // long-dwell gyro lever-arm drift chatter; exits immediately when IMU moves
                            // or specific force shifts > 0.30 m/s^2.
                            anchor.t_ak_prev = t_ak;
                            anchor.has_t_prev = (valid_anchor_obs >= 12 && n_obs_t > 0);
                            ++anchor.quiet_scans;
                            if ((f_world_now + nav.g).norm() < 0.35) {
                                anchor.has_rest_ref = true;
                                anchor.rest_ref_t_ns = scan_end_ns;
                                anchor.f_world_rest = f_world_now;
                            }
                            imu_physically_static = true;
                        }
                    }
                }
            }
        } else {
            clearAnchorMap(nav.zupt_anchor);
        }
        if (imu_physically_static)
            nav.static_imu_streak += static_credit;
        else
            nav.static_imu_streak = 0;
        const bool zupt_active = nav.gravity_locked && (nav.static_imu_streak >= 3u);
        const bool apply_static_gravity =
            nav.gravity_locked && imu_calm_gravity && res.calm_accel_count >= 5 &&
            nav.static_imu_streak >= 1u && nav.static_imu_streak <= 15u;

        const NavState nav_pred = nav;
        const Eigen::Matrix3d R_end_T = nav_pred.R.transpose();
        const Eigen::Vector3d p_end = nav_pred.p;
        struct DeskewSeg {
            uint64_t t0 = 0;
            uint64_t t1 = 0;
            double inv_dt = 0.0;
            Eigen::Matrix3d R_end_from_0 = Eigen::Matrix3d::Identity();
            Eigen::Vector3d p_end_from_0 = Eigen::Vector3d::Zero();
            Eigen::Vector3d omega_01 = Eigen::Vector3d::Zero();
            Eigen::Vector3d dp_end = Eigen::Vector3d::Zero();
        };
        const size_t n_poses = res.scan_imu_poses.size();
        const uint64_t first_pose_t = n_poses > 0 ? res.scan_imu_poses.front().t_ns : scan_start_ns;
        const uint64_t last_pose_t = n_poses > 0 ? res.scan_imu_poses.back().t_ns : scan_end_ns;
        const Eigen::Matrix3d R_end_from_first =
            n_poses > 0 ? Eigen::Matrix3d(R_end_T * res.scan_imu_poses.front().R) : Eigen::Matrix3d::Identity();
        const Eigen::Vector3d p_end_from_first =
            n_poses > 0 ? Eigen::Vector3d(R_end_T * (res.scan_imu_poses.front().p - p_end)) : Eigen::Vector3d::Zero();
        const Eigen::Matrix3d R_end_from_last =
            n_poses > 0 ? Eigen::Matrix3d(R_end_T * res.scan_imu_poses.back().R) : Eigen::Matrix3d::Identity();
        const Eigen::Vector3d p_end_from_last =
            n_poses > 0 ? Eigen::Vector3d(R_end_T * (res.scan_imu_poses.back().p - p_end)) : Eigen::Vector3d::Zero();

        std::vector<DeskewSeg> segs;
        if (n_poses >= 2) {
            segs.reserve(n_poses - 1);
            for (size_t k = 0; k + 1 < n_poses; ++k) {
                const auto& a = res.scan_imu_poses[k];
                const auto& b = res.scan_imu_poses[k + 1];
                DeskewSeg seg;
                seg.t0 = a.t_ns;
                seg.t1 = b.t_ns;
                seg.inv_dt = b.t_ns > a.t_ns ? (1.0 / double(b.t_ns - a.t_ns)) : 0.0;
                seg.R_end_from_0 = R_end_T * a.R;
                seg.p_end_from_0 = R_end_T * (a.p - p_end);
                seg.omega_01 = engine::logSO3(a.R.transpose() * b.R);
                seg.dp_end = R_end_T * (b.p - a.p);
                segs.push_back(seg);
            }
        }

        constexpr uint64_t kDeskewTolNs = 200'000'000ULL;
        res.deskewed_imu.reserve(scan.points.size());
        res.deskewed_reflectivity.reserve(scan.points.size());
        size_t seg_cursor = 0;
        for (size_t i = 0; i < scan.points.size(); ++i) {
            if (!inlier_mask[i])
                continue;
            const auto& pt = scan.points[i];
            const Eigen::Vector3d p_imu = R_imu_lidar * Eigen::Vector3d(pt.x, pt.y, pt.z) + t_imu_lidar;
            const uint64_t pt_t = scan_start_ns + uint64_t(pt.offset_time_ns);
            res.deskewed_reflectivity.push_back(pt.reflectivity);
            if (n_poses == 0) {
                res.deskewed_imu.push_back(p_imu);
                continue;
            }
            if (pt_t <= first_pose_t) {
                if (first_pose_t - pt_t <= kDeskewTolNs)
                    res.deskewed_imu.push_back(R_end_from_first * p_imu + p_end_from_first);
                else
                    res.deskewed_imu.push_back(p_imu);
                continue;
            }
            if (pt_t >= last_pose_t || segs.empty()) {
                if (pt_t >= last_pose_t && pt_t - last_pose_t <= kDeskewTolNs)
                    res.deskewed_imu.push_back(R_end_from_last * p_imu + p_end_from_last);
                else
                    res.deskewed_imu.push_back(p_imu);
                continue;
            }
            if (!(pt_t >= segs[seg_cursor].t0 && pt_t <= segs[seg_cursor].t1)) {
                if (seg_cursor + 1 < segs.size() &&
                    pt_t >= segs[seg_cursor + 1].t0 && pt_t <= segs[seg_cursor + 1].t1) {
                    ++seg_cursor;
                } else {
                    const auto it = std::lower_bound(
                        segs.begin(), segs.end(), pt_t,
                        [](const DeskewSeg& s, const uint64_t t) { return s.t1 < t; });
                    seg_cursor = it == segs.end() ? (segs.size() - 1) : size_t(it - segs.begin());
                }
            }
            const auto& seg = segs[seg_cursor];
            const double alpha =
                seg.inv_dt > 0.0 ? std::clamp(double(pt_t - seg.t0) * seg.inv_dt, 0.0, 1.0) : 0.0;
            const Eigen::Vector3d w = alpha * seg.omega_01;
            const double theta2 = w.squaredNorm();
            Eigen::Vector3d p_rot;
            if (theta2 < 1e-10) {
                p_rot = p_imu + w.cross(p_imu);
            } else {
                const double theta = std::sqrt(theta2);
                const double s = std::sin(theta) / theta;
                const double c = (1.0 - std::cos(theta)) / theta2;
                const Eigen::Vector3d wxp = w.cross(p_imu);
                p_rot = p_imu + s * wxp + c * w.cross(wxp);
            }
            res.deskewed_imu.push_back(seg.R_end_from_0 * p_rot + seg.p_end_from_0 + alpha * seg.dp_end);
        }
        {
            const bool any_nonzero_refl = std::any_of(
                res.deskewed_reflectivity.begin(), res.deskewed_reflectivity.end(),
                [](const uint8_t r) { return r > 0u; });
            if (!any_nonzero_refl)
                res.deskewed_reflectivity.clear();
            auto reg = voxelDownsampleWithReflectivity(res.deskewed_imu, res.deskewed_reflectivity, params.reg_voxel_m);
            res.scan_reg = std::move(reg.points);
            res.scan_reg_reflectivity = std::move(reg.reflectivity);
        }

        // 3. Iterated Extended Kalman Filter (IESKF) measurement update against voxel surfel map,
        // plus stationary ZUPT / zero-angular-rate / gravity updates independent of LiDAR count.
        const bool can_use_lidar = (surfel_map.voxelCount() > 50 && res.scan_reg.size() > 50);
        if (can_use_lidar || zupt_active || apply_static_gravity) {
            const Eigen::Matrix<double, 18, 18> I18 = Eigen::Matrix<double, 18, 18>::Identity();
            // Variable-scaled prior inversion avoids injecting artificial diagonal noise into
            // small bias variances (P_bg, P_ba) while keeping the 18x18 system well-conditioned.
            Eigen::Matrix<double, 18, 1> scale_vec;
            Eigen::Matrix<double, 18, 1> inv_scale_vec;
            for (int k = 0; k < 18; ++k) {
                const double s = std::sqrt(std::max(nav_pred.P(k, k), 1e-14));
                scale_vec(k) = s;
                inv_scale_vec(k) = 1.0 / s;
            }
            const auto D = scale_vec.asDiagonal();
            const auto D_inv = inv_scale_vec.asDiagonal();
            Eigen::Matrix<double, 18, 18> C_prior = D_inv * nav_pred.P * D_inv;
            C_prior = (0.5 * (C_prior + C_prior.transpose())).eval();
            Eigen::LDLT<Eigen::Matrix<double, 18, 18>> ldlt_c(C_prior);
            if (ldlt_c.info() != Eigen::Success || ldlt_c.vectorD().minCoeff() <= 1e-12) {
                C_prior.diagonal().array() += 1e-9;
                ldlt_c.compute(C_prior);
            }
            Eigen::Matrix<double, 18, 18> C_inv = ldlt_c.solve(I18);
            C_inv = (0.5 * (C_inv + C_inv.transpose())).eval();
            const Eigen::Matrix3d P_inv_RR =
                inv_scale_vec.head<3>().asDiagonal() * C_inv.block<3, 3>(0, 0) * inv_scale_vec.head<3>().asDiagonal();

            struct IeskfAccum {
                Eigen::Matrix<double, 6, 6> H6 = Eigen::Matrix<double, 6, 6>::Zero();
                Eigen::Matrix<double, 6, 1> g6 = Eigen::Matrix<double, 6, 1>::Zero();
                size_t valid_obs = 0;
                double sq_sum = 0.0;
            };

            Eigen::Matrix<double, 18, 18> final_A_scaled = C_inv;
            bool solved_any = false;
            const size_t n_reg = res.scan_reg.size();
            const int max_iters = can_use_lidar ? 5 : 2;
            for (int iter = 0; iter < max_iters; ++iter) {
                Eigen::Matrix<double, 18, 18> HTH = Eigen::Matrix<double, 18, 18>::Zero();
                Eigen::Matrix<double, 18, 1> HTr = Eigen::Matrix<double, 18, 1>::Zero();
                Eigen::Matrix3d M_damp_p = Eigen::Matrix3d::Zero();
                bool iter_degenerate = false;
                size_t valid_obs = 0;
                double sq_sum = 0.0;

                if (can_use_lidar) {
                    const Eigen::Matrix3d R_cur = nav.R;
                    const Eigen::Matrix3d R_cur_T = R_cur.transpose();
                    const Eigen::Vector3d p_cur = nav.p;
                    const double search_r = (iter < 2) ? 0.85 : 0.60;
                    const double search_r2 = search_r * search_r;
                    const double max_ar = (iter < 2) ? 0.55 : 0.30;
                    const double huber_delta = (iter < 2) ? 0.14 : 0.08;

                    auto evalRange = [&](const size_t begin, const size_t end, IeskfAccum& acc) {
                        for (size_t i = begin; i < end; ++i) {
                            const Eigen::Vector3d& pb = res.scan_reg[i];
                            const Eigen::Vector3d pw = R_cur * pb + p_cur;
                            Eigen::Vector3d c_pln, n_pln;
                            float w_surf = 1.0f;
                            float surf_refl = 0.0f;
                            bool has_surf_refl = false;
                            if (!surfel_map.findNearestPlane(pw, search_r2, c_pln, n_pln, 1, &w_surf,
                                                             &surf_refl, &has_surf_refl))
                                continue;
                            const double r = n_pln.dot(pw - c_pln);
                            const double ar = std::abs(r);
                            if (ar > max_ar)
                                continue;
                            const double hw = ar <= huber_delta ? 1.0 : (huber_delta / ar);
                            double w_int = 1.0;
                            if (has_surf_refl && i < res.scan_reg_reflectivity.size()) {
                                constexpr double kSigmaRefl = 40.0;
                                const double dr = (double(res.scan_reg_reflectivity[i]) - double(surf_refl)) / kSigmaRefl;
                                w_int = 1.0 / (1.0 + dr * dr);
                            }
                            const double range_m = pb.norm();
                            const double sigma = 0.06 + 0.0015 * range_m;
                            const double w = hw * double(w_surf) * w_int / (sigma * sigma);

                            // -n_pln^T * R * [pb]_x = (pb x (R^T * n_pln))^T
                            const Eigen::Vector3d j_rot = pb.cross(R_cur_T * n_pln);
                            Eigen::Matrix<double, 6, 1> J6;
                            J6.head<3>() = j_rot;
                            J6.tail<3>() = n_pln;

                            acc.H6.noalias() += w * (J6 * J6.transpose());
                            acc.g6.noalias() += (w * r) * J6;
                            ++acc.valid_obs;
                            acc.sq_sum += r * r;
                        }
                    };

                    IeskfAccum total;
                    if (n_reg >= 256) {
                        total = tbb::parallel_reduce(
                            tbb::blocked_range<size_t>(0, n_reg, 128),
                            IeskfAccum{},
                            [&](const tbb::blocked_range<size_t>& r, IeskfAccum acc) {
                                evalRange(r.begin(), r.end(), acc);
                                return acc;
                            },
                            [](const IeskfAccum& a, const IeskfAccum& b) {
                                IeskfAccum out;
                                out.H6 = a.H6 + b.H6;
                                out.g6 = a.g6 + b.g6;
                                out.valid_obs = a.valid_obs + b.valid_obs;
                                out.sq_sum = a.sq_sum + b.sq_sum;
                                return out;
                            });
                    } else {
                        evalRange(0, n_reg, total);
                    }

                    valid_obs = total.valid_obs;
                    sq_sum = total.sq_sum;
                    res.inliers = valid_obs;
                    res.rmse_m = valid_obs > 0 ? std::sqrt(sq_sum / double(valid_obs)) : 0.0;

                    if (valid_obs >= 30) {
                        HTH.block<6, 6>(0, 0) = total.H6;
                        HTr.head<6>() = total.g6;

                        // Coupled Schur-complement translation observability in physical 1/m^2 units.
                        // Along genuinely underconstrained translation modes, add an explicit
                        // directional prior damping toward nav_pred.p on the solve only (kept out
                        // of posterior covariance nav.P) so weak modes shrink monotonically toward
                        // IMU prediction without distorting rotation-translation coupling.
                        const Eigen::Matrix3d H_RR_reg = HTH.block<3, 3>(0, 0) + P_inv_RR;
                        Eigen::Matrix3d Lambda_t =
                            HTH.block<3, 3>(3, 3) -
                            HTH.block<3, 3>(3, 0) * H_RR_reg.ldlt().solve(HTH.block<3, 3>(0, 3));
                        Lambda_t = (0.5 * (Lambda_t + Lambda_t.transpose())).eval();
                        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig_t(Lambda_t);
                        if (eig_t.info() == Eigen::Success) {
                            const Eigen::Vector3d ev = eig_t.eigenvalues().cwiseMax(0.0);
                            res.min_trans_eig = ev(0);
                            res.mid_trans_eig = ev(1);
                            res.max_trans_eig = ev(2);
                            const double lmax = std::max(ev(2), 1.0);
                            constexpr double kRatioThresh = 0.02;
                            constexpr double kAbsThresh = 250.0;
                            Eigen::Vector3d mu_mode = Eigen::Vector3d::Zero();
                            bool any_degen = false;
                            for (int k = 0; k < 3; ++k) {
                                const double r_ratio = ev(k) / (kRatioThresh * lmax);
                                const double r_abs = ev(k) / kAbsThresh;
                                double alpha = std::clamp(std::max(r_ratio, r_abs), 0.0, 1.0);
                                // Also damp isotropically starved scans where all modes have tiny absolute info.
                                if (ev(k) < 50.0)
                                    alpha = std::min(alpha, std::clamp(ev(k) / 50.0, 0.0, 1.0));
                                const double wk = alpha * alpha;
                                if (wk < 0.999) {
                                    any_degen = true;
                                    mu_mode(k) = ((1.0 - wk) / std::max(wk, 1e-2)) * std::max(ev(k), 10.0);
                                }
                            }
                            if (any_degen) {
                                iter_degenerate = true;
                                const Eigen::Matrix3d V = eig_t.eigenvectors();
                                M_damp_p = V * mu_mode.asDiagonal() * V.transpose();
                            }
                        }
                    } else if (!zupt_active && !apply_static_gravity) {
                        break;
                    }
                }

                // Joint static-IMU gravity measurement observing both roll/pitch (R) and accelerometer
                // bias (ba): r_g = R * (a_raw_mean - ba) + g. Restricted to verified static intervals
                // (1 <= static_imu_streak <= 15) so neither walking accelerations nor long motionless
                // dwells can corrupt ba.
                if (apply_static_gravity) {
                    const Eigen::Vector3d a_raw_mean = calm_accel_raw_sum / double(res.calm_accel_count);
                    const Eigen::Vector3d am_mean = a_raw_mean - nav.ba;
                    const Eigen::Vector3d r_g = nav.R * am_mean + nav.g;
                    const double rg_norm = r_g.norm();
                    constexpr double kGravAccelSigma = 0.15;
                    constexpr double kGravAccelHuber = 0.60;
                    const double hw_g = rg_norm <= kGravAccelHuber ? 1.0 : (kGravAccelHuber / rg_norm);
                    const double w_g = hw_g / (kGravAccelSigma * kGravAccelSigma);
                    const Eigen::Matrix3d J_r = -nav.R * engine::skew(am_mean);
                    const Eigen::Matrix3d J_ba = -nav.R;
                    HTH.block<3, 3>(0, 0).noalias() += w_g * (J_r.transpose() * J_r);
                    HTH.block<3, 3>(0, 12).noalias() += w_g * (J_r.transpose() * J_ba);
                    HTH.block<3, 3>(12, 0).noalias() += w_g * (J_ba.transpose() * J_r);
                    HTH.block<3, 3>(12, 12).noalias() += w_g * (J_ba.transpose() * J_ba);
                    HTr.segment<3>(0).noalias() += w_g * (J_r.transpose() * r_g);
                    HTr.segment<3>(12).noalias() += w_g * (J_ba.transpose() * r_g);
                }

                // True IMU-physics stationary constraints (ZUPT + anchored zero-displacement +
                // innovation-gated zero-angular-rate) after verified stillness confirmation.
                if (zupt_active) {
                    constexpr double kZuptSigmaV = 0.025;
                    constexpr double kWZuptV = 1.0 / (kZuptSigmaV * kZuptSigmaV);
                    HTH.block<3, 3>(6, 6).diagonal().array() += kWZuptV;
                    HTr.segment<3>(6).noalias() += kWZuptV * nav.v;

                    if (!res.scan_imu_poses.empty()) {
                        constexpr double kZuptSigmaP = 0.015;
                        constexpr double kWZuptP = 1.0 / (kZuptSigmaP * kZuptSigmaP);
                        const Eigen::Vector3d dp_still = nav.p - res.scan_imu_poses.front().p;
                        HTH.block<3, 3>(3, 3).diagonal().array() += kWZuptP;
                        HTr.segment<3>(3).noalias() += kWZuptP * dp_still;
                    }

                    if (scan_imu_count >= 12 && zaru_allowed) {
                        constexpr double kZuptSigmaW = 0.015;
                        constexpr double kWZuptW = 1.0 / (kZuptSigmaW * kZuptSigmaW);
                        const Eigen::Vector3d w_raw_mean = scan_gyro_raw_sum / double(scan_imu_count);
                        // r_w = nav.bg - w_raw_mean (d r_w / d bg = +I)
                        HTH.block<3, 3>(9, 9).diagonal().array() += kWZuptW;
                        HTr.segment<3>(9).noalias() += kWZuptW * (nav.bg - w_raw_mean);
                    }
                }

                Eigen::Matrix<double, 18, 1> dx_prior;
                dx_prior.segment<3>(0) = engine::logSO3(nav_pred.R.transpose() * nav.R);
                dx_prior.segment<3>(3) = nav.p - nav_pred.p;
                dx_prior.segment<3>(6) = nav.v - nav_pred.v;
                dx_prior.segment<3>(9) = nav.bg - nav_pred.bg;
                dx_prior.segment<3>(12) = nav.ba - nav_pred.ba;
                dx_prior.segment<3>(15) =
                    nav.gravity_locked ? Eigen::Vector3d(0.0, 0.0, 0.0) : Eigen::Vector3d(nav.g - nav_pred.g);

                // Exact manifold prior Jacobian on SO(3): J_p(0:3, 0:3) = J_r^{-1}(e_R).
                Eigen::Matrix<double, 18, 18> Jp_scaled = I18;
                Jp_scaled.block<3, 3>(0, 0) =
                    inv_scale_vec.head<3>().asDiagonal() * rightJacobianInverseSO3(dx_prior.head<3>()) *
                    scale_vec.head<3>().asDiagonal();
                const Eigen::Matrix<double, 18, 18> prior_H_scaled = Jp_scaled.transpose() * C_inv * Jp_scaled;
                const Eigen::Matrix<double, 18, 1> prior_g_scaled =
                    Jp_scaled.transpose() * (C_inv * (D_inv * dx_prior));

                final_A_scaled = D * HTH * D + prior_H_scaled;
                final_A_scaled = (0.5 * (final_A_scaled + final_A_scaled.transpose())).eval();
                Eigen::Matrix<double, 18, 18> A_solve_scaled = final_A_scaled;
                Eigen::Matrix<double, 18, 1> rhs_scaled = -(D * HTr + prior_g_scaled);
                if (M_damp_p.squaredNorm() > 0.0) {
                    const auto D_p = scale_vec.segment<3>(3).asDiagonal();
                    A_solve_scaled.block<3, 3>(3, 3).noalias() += D_p * M_damp_p * D_p;
                    rhs_scaled.segment<3>(3).noalias() -= D_p * (M_damp_p * dx_prior.segment<3>(3));
                }
                const Eigen::Matrix<double, 18, 1> y = A_solve_scaled.ldlt().solve(rhs_scaled);
                if (!y.allFinite())
                    break;
                const Eigen::Matrix<double, 18, 1> delta = D * y;
                solved_any = true;
                res.degenerate_translation = iter_degenerate;

                nav.R = engine::orthonormalizeSO3(nav.R * engine::expSO3(delta.segment<3>(0)));
                nav.p += delta.segment<3>(3);
                nav.v += delta.segment<3>(6);
                nav.bg += delta.segment<3>(9);
                nav.ba += delta.segment<3>(12);
                if (nav.gravity_locked && nav.ba.norm() > 0.8)
                    nav.ba = nav.ba.normalized() * 0.8;
                if (!nav.gravity_locked) {
                    nav.g += delta.segment<3>(15);
                    if (nav.g.norm() > 1e-3)
                        nav.g = nav.g.normalized() * params.gravity_mag;
                } else {
                    nav.g = Eigen::Vector3d(0.0, 0.0, -params.gravity_mag);
                }

                if (delta.head<6>().norm() < 1e-4)
                    break;
            }

            if (solved_any) {
                // Guard against catastrophic single-scan registration glitches without causing a
                // rejection death spiral, and bound per-scan velocity impulses.
                const double innov_p = (nav.p - nav_pred.p).norm();
                const double innov_r = engine::logSO3(nav_pred.R.transpose() * nav.R).norm();
                if (nav.gravity_locked && (innov_p > 1.5 || innov_r > 0.50)) {
                    nav = nav_pred;
                    nav.v *= 0.90;
                    nav.P.block<3, 3>(3, 3).diagonal().array() += 0.04;
                    nav.g = Eigen::Vector3d(0.0, 0.0, -params.gravity_mag);
                    res.innovation_rejected = true;
                } else {
                    if (nav.gravity_locked) {
                        Eigen::Vector3d dv = nav.v - nav_pred.v;
                        // Exempt verified ZUPT from the 0.30 m/s per-scan velocity clamp so a
                        // transient slip while stopping arrests immediately in one scan.
                        const double max_dv_z =
                            zupt_active ? std::max(0.18, std::abs(nav_pred.v.z()) + 0.05) : 0.18;
                        const double max_dv =
                            zupt_active ? std::max(0.30, nav_pred.v.norm() + 0.10) : 0.30;
                        dv.z() = std::clamp(dv.z(), -max_dv_z, max_dv_z);
                        const double dv_norm = dv.norm();
                        if (dv_norm > max_dv)
                            dv *= (max_dv / dv_norm);
                        nav.v = nav_pred.v + dv;
                    }
                    const Eigen::Matrix<double, 18, 18> A_inv_scaled = final_A_scaled.ldlt().solve(I18);
                    if (A_inv_scaled.allFinite()) {
                        if (kf_clone != nullptr && kf_clone->active) {
                            const Eigen::Matrix<double, 18, 6> P_xi_scaled = D_inv * kf_clone->P_xi;
                            const Eigen::Matrix<double, 18, 6> Cinv_Pxi = C_inv * P_xi_scaled;
                            const Eigen::Matrix<double, 18, 6> Ainv_Cinv_Pxi = A_inv_scaled * Cinv_Pxi;
                            const Eigen::Matrix<double, 6, 6> dP_ii =
                                P_xi_scaled.transpose() * Cinv_Pxi - Cinv_Pxi.transpose() * Ainv_Cinv_Pxi;
                            kf_clone->P_ii -= 0.5 * (dP_ii + dP_ii.transpose());
                            kf_clone->P_ii = (0.5 * (kf_clone->P_ii + kf_clone->P_ii.transpose())).eval();
                            kf_clone->P_xi = D * Ainv_Cinv_Pxi;
                        }
                        nav.P = D * A_inv_scaled * D;
                        nav.P = (0.5 * (nav.P + nav.P.transpose())).eval();
                    }
                }
            }
        }

        // Refresh bias-corrected calm gravity body direction using the updated accelerometer bias.
        if (res.calm_accel_count >= 5) {
            const Eigen::Vector3d am_corr = calm_accel_raw_sum - double(res.calm_accel_count) * nav.ba;
            if (am_corr.norm() > 1e-3)
                res.calm_accel_body_sum = am_corr;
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
