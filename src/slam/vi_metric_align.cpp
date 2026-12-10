/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "vi_metric_align.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numbers>
#include <unordered_map>

namespace lfs::slam {
    namespace {

        Eigen::Matrix3d to_mat3(const std::array<double, 9>& a) noexcept {
            Eigen::Matrix3d m;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    m(r, c) = a[size_t(3 * r + c)];
            return m;
        }

        std::array<double, 9> from_mat3(const Eigen::Matrix3d& m) noexcept {
            std::array<double, 9> a{};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    a[size_t(3 * r + c)] = m(r, c);
            return a;
        }

        Eigen::Vector3d to_vec3(const std::array<double, 3>& a) noexcept {
            return Eigen::Vector3d(a[0], a[1], a[2]);
        }

        std::array<double, 3> from_vec3(const Eigen::Vector3d& v) noexcept {
            return {v.x(), v.y(), v.z()};
        }

        Eigen::Matrix3d skew(const Eigen::Vector3d& v) noexcept {
            Eigen::Matrix3d S;
            S << 0.0, -v.z(), v.y(),
                v.z(), 0.0, -v.x(),
                -v.y(), v.x(), 0.0;
            return S;
        }

        Eigen::Matrix3d so3_exp(const Eigen::Vector3d& w) noexcept {
            const double ang = w.norm();
            if (ang < 1e-12)
                return Eigen::Matrix3d::Identity() + skew(w);
            const Eigen::Matrix3d K = skew(w / ang);
            return Eigen::Matrix3d::Identity() + std::sin(ang) * K + (1.0 - std::cos(ang)) * (K * K);
        }

        Eigen::Vector3d so3_log(const Eigen::Matrix3d& R) noexcept {
            const double tr = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
            const double ang = std::acos(tr);
            if (ang < 1e-10)
                return 0.5 * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
            const double s = std::sin(ang);
            if (std::abs(s) < 1e-10) {
                Eigen::AngleAxisd aa(R);
                return aa.angle() * aa.axis();
            }
            return (ang / (2.0 * s)) * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
        }

        Eigen::Matrix3d shortest_arc_rotation(Eigen::Vector3d from, Eigen::Vector3d to) noexcept {
            from.normalize();
            to.normalize();
            const double c = std::clamp(from.dot(to), -1.0, 1.0);
            const Eigen::Vector3d axis = from.cross(to);
            const double s = axis.norm();
            if (s > 1e-12)
                return Eigen::AngleAxisd(std::atan2(s, c), axis / s).toRotationMatrix();
            if (c < 0.0) {
                const Eigen::Vector3d orth =
                    std::abs(from.x()) < 0.9 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
                return Eigen::AngleAxisd(std::numbers::pi, from.cross(orth).normalized()).toRotationMatrix();
            }
            return Eigen::Matrix3d::Identity();
        }

        double median_of(std::vector<double> vals) {
            if (vals.empty())
                return 0.0;
            const size_t mid = vals.size() / 2;
            std::nth_element(vals.begin(), vals.begin() + std::ptrdiff_t(mid), vals.end());
            return vals[mid];
        }

        struct ImuPreint {
            double dt = 0.0;
            Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
            Eigen::Vector3d dp = Eigen::Vector3d::Zero();
            Eigen::Vector3d dv = Eigen::Vector3d::Zero();
            Eigen::Matrix3d J_r_bg = Eigen::Matrix3d::Zero();
            Eigen::Matrix3d J_p_ba = Eigen::Matrix3d::Zero();
            Eigen::Matrix3d J_v_ba = Eigen::Matrix3d::Zero();
            bool valid = false;
        };

        ImuPreint preintegrate_interval(std::span<const ViImuSample> imu, double t0_s, double t1_s,
                                        const Eigen::Vector3d& bg) {
            ImuPreint out;
            if (imu.size() < 2 || !(t1_s > t0_s) || (t1_s - t0_s) > 4.0)
                return out;
            const double imu_first = double(imu.front().timestamp_ns) * 1e-9;
            const double imu_last = double(imu.back().timestamp_ns) * 1e-9;
            if (t0_s < imu_first - 0.005 || t1_s > imu_last + 0.005)
                return out;
            const double ta = std::max(t0_s, imu_first);
            const double tb = std::min(t1_s, imu_last);
            if (!(tb > ta))
                return out;

            const uint64_t ta_ns = uint64_t(std::llround(ta * 1e9));
            auto it = std::lower_bound(imu.begin(), imu.end(), ta_ns,
                                       [](const ViImuSample& s, uint64_t t) { return s.timestamp_ns < t; });
            if (it == imu.begin())
                ++it;
            if (it == imu.end())
                return out;

            double t_cur = ta;
            while (t_cur < tb && it != imu.end()) {
                const auto& l = *(it - 1);
                const auto& r = *it;
                const double tl = double(l.timestamp_ns) * 1e-9;
                const double tr = double(r.timestamp_ns) * 1e-9;
                const double t_end = std::min(tr, tb);
                const double dt = t_end - t_cur;
                if (dt > 0.0 && tr > tl) {
                    if ((tr - tl) >= 0.05)
                        return ImuPreint{};
                    const double u = std::clamp((0.5 * (t_cur + t_end) - tl) / (tr - tl), 0.0, 1.0);
                    const Eigen::Vector3d w = (1.0 - u) * to_vec3(l.gyro_radps) + u * to_vec3(r.gyro_radps) - bg;
                    const Eigen::Vector3d a = (1.0 - u) * to_vec3(l.accel_mps2) + u * to_vec3(r.accel_mps2);
                    const Eigen::Matrix3d dR_half = so3_exp(0.5 * w * dt);
                    const Eigen::Matrix3d dR_mid = out.dR * dR_half;
                    const Eigen::Matrix3d dR_step = dR_half * dR_half;

                    out.dp += out.dv * dt + 0.5 * (dR_mid * a) * dt * dt;
                    out.dv += (dR_mid * a) * dt;
                    out.J_p_ba += out.J_v_ba * dt - 0.5 * dR_mid * dt * dt;
                    out.J_v_ba += -dR_mid * dt;
                    out.J_r_bg = dR_step.transpose() * out.J_r_bg - Eigen::Matrix3d::Identity() * dt;
                    out.dR = out.dR * dR_step;
                    out.dt += dt;
                }
                t_cur = t_end;
                if (t_end >= tr - 1e-12)
                    ++it;
            }
            out.valid = (out.dt >= 0.95 * (tb - ta) && out.dt > 1e-4 && out.dp.allFinite() && out.dv.allFinite());
            return out;
        }

        double eval_timeshift_and_bg(std::span<const ViKeyframePose> kfs,
                                     std::span<const ViImuSample> imu,
                                     const Eigen::Matrix3d& R_c0_i,
                                     double shift_s,
                                     Eigen::Vector3d& bg_out,
                                     size_t stride = 1,
                                     double* all_median_deg_out = nullptr) {
            const size_t N = kfs.size();
            bg_out.setZero();
            std::vector<double> errs;
            std::vector<double> rot_errs;
            for (int iter = 0; iter < 3; ++iter) {
                Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
                Eigen::Vector3d b = Eigen::Vector3d::Zero();
                errs.clear();
                rot_errs.clear();
                for (size_t k = 0; k + 1 < N; k += stride) {
                    const double t0 = double(kfs[k].timestamp_ns) * 1e-9 + shift_s;
                    const double t1 = double(kfs[k + 1].timestamp_ns) * 1e-9 + shift_s;
                    if (t1 - t0 > 1.5 || t1 - t0 < 0.04)
                        continue;
                    const auto pre = preintegrate_interval(imu, t0, t1, bg_out);
                    if (!pre.valid)
                        continue;
                    const Eigen::Matrix3d Ri0 = to_mat3(kfs[k].R_w_c0) * R_c0_i;
                    const Eigen::Matrix3d Ri1 = to_mat3(kfs[k + 1].R_w_c0) * R_c0_i;
                    const Eigen::Matrix3d dR_vis = Ri0.transpose() * Ri1;
                    const double vis_ang_deg = so3_log(dR_vis).norm() * 180.0 / std::numbers::pi;
                    const Eigen::Vector3d r = so3_log(dR_vis.transpose() * pre.dR);
                    const double err_rad = r.norm();
                    const double err_deg = err_rad * 180.0 / std::numbers::pi;
                    errs.push_back(err_deg);
                    if (vis_ang_deg >= 3.0)
                        rot_errs.push_back(err_deg);
                    const double huber = err_rad <= 0.03 ? 1.0 : (0.03 / err_rad);
                    H.noalias() += huber * (pre.J_r_bg.transpose() * pre.J_r_bg);
                    b.noalias() += huber * (pre.J_r_bg.transpose() * r);
                }
                if (errs.size() < 5)
                    return 1e9;
                const Eigen::Vector3d db = (H + 1e-6 * Eigen::Matrix3d::Identity()).ldlt().solve(b);
                if (db.allFinite())
                    bg_out -= db;
                if (bg_out.norm() > 0.25)
                    bg_out = bg_out.normalized() * 0.25;
            }
            const double all_med = median_of(errs);
            if (all_median_deg_out)
                *all_median_deg_out = all_med;
            // Rotating intervals provide sharp observability of camera-IMU timeshift;
            // fall back to all intervals on mostly straight-line captures.
            if (rot_errs.size() >= 12)
                return median_of(rot_errs);
            return all_med;
        }

        // Exact O(n) 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012).
        void edt_1d(const float* f, float* d, int n, std::vector<int>& v, std::vector<float>& z) {
            constexpr float kInf = 1e20f;
            v.resize(size_t(n));
            z.resize(size_t(n + 1));
            int k = 0;
            v[0] = 0;
            z[0] = -kInf;
            z[1] = kInf;
            for (int q = 1; q < n; ++q) {
                float s = 0.0f;
                while (true) {
                    const int vk = v[size_t(k)];
                    s = ((f[q] + float(q * q)) - (f[vk] + float(vk * vk))) / float(2 * q - 2 * vk);
                    if (s <= z[size_t(k)] && k > 0) {
                        --k;
                    } else {
                        break;
                    }
                }
                ++k;
                v[size_t(k)] = q;
                z[size_t(k)] = s;
                z[size_t(k + 1)] = kInf;
            }
            k = 0;
            for (int q = 0; q < n; ++q) {
                while (z[size_t(k + 1)] < float(q))
                    ++k;
                const int dx = q - v[size_t(k)];
                d[q] = float(dx * dx) + f[v[size_t(k)]];
            }
        }

        struct FloorplanField {
            int width = 0;
            int height = 0;
            double res_m = 0.02;
            std::vector<float> dist_m;
            std::vector<uint8_t> wall_mask;

            bool valid() const noexcept { return width >= 4 && height >= 4 && dist_m.size() == size_t(width) * size_t(height); }

            double sample(double x_m, double y_m, double& gx_out, double& gy_out) const noexcept {
                const double fx = x_m / res_m;
                const double fy = double(height - 1) - y_m / res_m;
                if (!(fx >= 1.0 && fx < double(width - 2) && fy >= 1.0 && fy < double(height - 2))) {
                    gx_out = 0.0;
                    gy_out = 0.0;
                    return 5.0;
                }
                const int x0 = int(std::floor(fx));
                const int y0 = int(std::floor(fy));
                const double tx = fx - double(x0);
                const double ty = fy - double(y0);
                const double d00 = dist_m[size_t(y0) * size_t(width) + size_t(x0)];
                const double d10 = dist_m[size_t(y0) * size_t(width) + size_t(x0 + 1)];
                const double d01 = dist_m[size_t(y0 + 1) * size_t(width) + size_t(x0)];
                const double d11 = dist_m[size_t(y0 + 1) * size_t(width) + size_t(x0 + 1)];
                const double d0 = d00 + tx * (d10 - d00);
                const double d1 = d01 + tx * (d11 - d01);
                const double val = d0 + ty * (d1 - d0);
                const double d_dfx = (1.0 - ty) * (d10 - d00) + ty * (d11 - d01);
                const double d_dfy = (1.0 - tx) * (d01 - d00) + tx * (d11 - d10);
                gx_out = d_dfx / res_m;
                gy_out = -d_dfy / res_m;
                return val;
            }
        };

        FloorplanField load_floorplan_field(const std::filesystem::path& png_path,
                                            double resolution_m_per_px,
                                            bool walls_are_dark) {
            FloorplanField field;
            auto [img, orig_w, orig_h, comp] = core::load_image(png_path, -1, 0);
            if (!img || orig_w < 8 || orig_h < 8 || comp < 1) {
                if (img)
                    core::free_image(img);
                return field;
            }
            const int ds = (orig_w > 2000 || orig_h > 2000) ? 2 : 1;
            field.width = (orig_w + ds - 1) / ds;
            field.height = (orig_h + ds - 1) / ds;
            field.res_m = resolution_m_per_px * double(ds);
            const size_t npix = size_t(field.width) * size_t(field.height);
            field.wall_mask.assign(npix, 0);
            constexpr float kInf = 1e12f;
            std::vector<float> fgrid(npix, kInf);
            for (int y = 0; y < orig_h; ++y) {
                const int dy = y / ds;
                for (int x = 0; x < orig_w; ++x) {
                    const uint8_t px = img[(size_t(y) * size_t(orig_w) + size_t(x)) * size_t(comp)];
                    const bool is_wall = walls_are_dark ? (px < 128) : (px >= 128);
                    if (is_wall) {
                        const size_t idx = size_t(dy) * size_t(field.width) + size_t(x / ds);
                        field.wall_mask[idx] = 1;
                        fgrid[idx] = 0.0f;
                    }
                }
            }
            core::free_image(img);

            // Wall boundary pixels (wall adjacent to free space) avoid interior wall-thickness deadzones.
            for (int y = 0; y < field.height; ++y) {
                for (int x = 0; x < field.width; ++x) {
                    const size_t idx = size_t(y) * size_t(field.width) + size_t(x);
                    if (!field.wall_mask[idx])
                        continue;
                    bool adj_free = (x == 0 || y == 0 || x + 1 == field.width || y + 1 == field.height);
                    if (!adj_free) {
                        adj_free = !field.wall_mask[idx - 1] || !field.wall_mask[idx + 1] ||
                                   !field.wall_mask[idx - size_t(field.width)] ||
                                   !field.wall_mask[idx + size_t(field.width)];
                    }
                    fgrid[idx] = adj_free ? 0.0f : kInf;
                }
            }

            std::vector<float> tmp(npix, kInf);
            std::vector<float> col_in(size_t(field.height)), col_out(size_t(field.height));
            std::vector<int> v;
            std::vector<float> z;
            for (int x = 0; x < field.width; ++x) {
                for (int y = 0; y < field.height; ++y)
                    col_in[size_t(y)] = fgrid[size_t(y) * size_t(field.width) + size_t(x)];
                edt_1d(col_in.data(), col_out.data(), field.height, v, z);
                for (int y = 0; y < field.height; ++y)
                    tmp[size_t(y) * size_t(field.width) + size_t(x)] = col_out[size_t(y)];
            }
            field.dist_m.resize(npix);
            std::vector<float> row_out(size_t(field.width));
            for (int y = 0; y < field.height; ++y) {
                const float* row_in = tmp.data() + size_t(y) * size_t(field.width);
                edt_1d(row_in, row_out.data(), field.width, v, z);
                for (int x = 0; x < field.width; ++x)
                    field.dist_m[size_t(y) * size_t(field.width) + size_t(x)] =
                        std::sqrt(std::max(0.0f, row_out[size_t(x)])) * float(field.res_m);
            }
            return field;
        }

    } // namespace

    ViMetricAlignResult alignVisualInertialMetric(
        std::span<const ViKeyframePose> keyframes,
        std::span<const ViImuSample> imu,
        const std::array<double, 9>& R_cam0_imu_arr,
        const std::array<double, 3>& t_cam0_imu_arr,
        const ViMetricAlignOptions& options) {
        ViMetricAlignResult result;
        const size_t N = keyframes.size();
        if (N < 10 || imu.size() < 100)
            return result;

        const Eigen::Matrix3d R_c0_i = to_mat3(R_cam0_imu_arr);
        const Eigen::Vector3d t_c0_i = to_vec3(t_cam0_imu_arr);

        // 1. Estimate optimal camera-IMU timeshift and global gyro bias.
        double best_shift = options.initial_timeshift_s;
        Eigen::Vector3d best_bg = Eigen::Vector3d::Zero();
        if (options.refine_timeshift) {
            const size_t stride = std::max<size_t>(1, N / 120);
            double radius = std::max(0.005, options.timeshift_search_radius_s);
            constexpr double kMaxRadius = 0.120;
            double lo = options.initial_timeshift_s - radius;
            double hi = options.initial_timeshift_s + radius;
            for (int expand = 0; expand < 3; ++expand) {
                lo = options.initial_timeshift_s - radius;
                hi = options.initial_timeshift_s + radius;
                double best_err = 1e9;
                int best_idx = -1;
                constexpr int kCoarse = 30;
                for (int i = 0; i <= kCoarse; ++i) {
                    const double sh = lo + (hi - lo) * double(i) / double(kCoarse);
                    Eigen::Vector3d bg;
                    const double e = eval_timeshift_and_bg(keyframes, imu, R_c0_i, sh, bg, stride);
                    if (e < best_err) {
                        best_err = e;
                        best_shift = sh;
                        best_bg = bg;
                        best_idx = i;
                    }
                }
                if ((best_idx == 0 || best_idx == kCoarse) && radius < kMaxRadius - 1e-6) {
                    radius = std::min(kMaxRadius, radius * 2.0);
                    continue;
                }
                break;
            }
            const double bracket = std::max(0.003, (hi - lo) / 20.0);
            double a = std::max(lo, best_shift - bracket);
            double b = std::min(hi, best_shift + bracket);
            constexpr double kPhi = 0.6180339887498949;
            double c = b - kPhi * (b - a);
            double d = a + kPhi * (b - a);
            Eigen::Vector3d bg_c, bg_d;
            double fc = eval_timeshift_and_bg(keyframes, imu, R_c0_i, c, bg_c, stride);
            double fd = eval_timeshift_and_bg(keyframes, imu, R_c0_i, d, bg_d, stride);
            for (int it = 0; it < 12; ++it) {
                if (fc < fd) {
                    b = d;
                    d = c;
                    fd = fc;
                    bg_d = bg_c;
                    c = b - kPhi * (b - a);
                    fc = eval_timeshift_and_bg(keyframes, imu, R_c0_i, c, bg_c, stride);
                } else {
                    a = c;
                    c = d;
                    fc = fd;
                    bg_c = bg_d;
                    d = a + kPhi * (b - a);
                    fd = eval_timeshift_and_bg(keyframes, imu, R_c0_i, d, bg_d, stride);
                }
            }
            best_shift = 0.5 * (a + b);
        }
        double all_gyro_med_deg = 0.0;
        (void)eval_timeshift_and_bg(keyframes, imu, R_c0_i, best_shift, best_bg, 1, &all_gyro_med_deg);

        // 1b. Joint 6-DOF (cam0<-IMU extrinsic rotation + gyro bias) refinement with prior toward factory R_c0_i.
        // Solving jointly prevents gyro bias from absorbing constant-turn extrinsic misalignment.
        Eigen::Matrix3d R_c0_i_use = R_c0_i;
        {
            struct RotObs {
                Eigen::Vector3d phi_c;
                Eigen::Vector3d phi_i;
                double dt = 0.0;
            };
            std::vector<RotObs> rot_obs;
            rot_obs.reserve(N);
            for (size_t k = 0; k + 1 < N; ++k) {
                const double t0 = double(keyframes[k].timestamp_ns) * 1e-9 + best_shift;
                const double t1 = double(keyframes[k + 1].timestamp_ns) * 1e-9 + best_shift;
                if (t1 - t0 < 0.04 || t1 - t0 > 1.5)
                    continue;
                const auto pre = preintegrate_interval(imu, t0, t1, best_bg);
                if (!pre.valid)
                    continue;
                const Eigen::Matrix3d Rc0 = to_mat3(keyframes[k].R_w_c0);
                const Eigen::Matrix3d Rc1 = to_mat3(keyframes[k + 1].R_w_c0);
                const Eigen::Vector3d phi_c = so3_log(Rc0.transpose() * Rc1);
                if (phi_c.norm() < 0.015)
                    continue;
                rot_obs.push_back({phi_c, so3_log(pre.dR), pre.dt});
            }
            if (rot_obs.size() >= 15) {
                Eigen::Matrix3d R_ref = R_c0_i;
                Eigen::Vector3d dbg_acc = Eigen::Vector3d::Zero();
                constexpr double kPriorSigmaRad = 1.5 * std::numbers::pi / 180.0;
                constexpr double kPriorInvVar = 1.0 / (kPriorSigmaRad * kPriorSigmaRad);
                constexpr double kBgPriorInvVar = 1.0 / (0.05 * 0.05);
                constexpr double kObsSigmaRad = 0.002;
                constexpr double kObsInvVar = 1.0 / (kObsSigmaRad * kObsSigmaRad);
                for (int it = 0; it < 8; ++it) {
                    const Eigen::Vector3d r_prior = so3_log(R_c0_i.transpose() * R_ref);
                    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
                    Eigen::Matrix<double, 6, 1> rhs = Eigen::Matrix<double, 6, 1>::Zero();
                    H.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * kPriorInvVar;
                    rhs.head<3>() = -kPriorInvVar * r_prior;
                    H.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity() * kBgPriorInvVar;
                    rhs.tail<3>() = -kBgPriorInvVar * dbg_acc;
                    for (const auto& ro : rot_obs) {
                        const Eigen::Vector3d p = R_ref.transpose() * ro.phi_c;
                        const Eigen::Vector3d res = (ro.phi_i - ro.dt * dbg_acc) - p;
                        const double rnorm = res.norm();
                        const double w = (rnorm <= kObsSigmaRad ? 1.0 : (kObsSigmaRad / rnorm)) * kObsInvVar;
                        Eigen::Matrix<double, 3, 6> J;
                        J.leftCols<3>() << 0.0, -p.z(), p.y(),
                            p.z(), 0.0, -p.x(),
                            -p.y(), p.x(), 0.0;
                        J.rightCols<3>() = ro.dt * Eigen::Matrix3d::Identity();
                        H.noalias() += w * (J.transpose() * J);
                        rhs.noalias() += w * (J.transpose() * res);
                    }
                    H.diagonal().array() += 1e-9;
                    const Eigen::Matrix<double, 6, 1> dx = H.ldlt().solve(rhs);
                    if (!dx.allFinite())
                        break;
                    R_ref = R_ref * so3_exp(dx.head<3>());
                    dbg_acc += dx.tail<3>();
                    if (dx.norm() < 1e-6)
                        break;
                }
                const double ext_delta_deg = so3_log(R_c0_i.transpose() * R_ref).norm() * 180.0 / std::numbers::pi;
                if (std::isfinite(ext_delta_deg) && ext_delta_deg > 1e-4 && ext_delta_deg <= 2.5) {
                    Eigen::Vector3d bg_ref = best_bg + dbg_acc;
                    double ref_med_deg = all_gyro_med_deg;
                    (void)eval_timeshift_and_bg(keyframes, imu, R_ref, best_shift, bg_ref, 1, &ref_med_deg);
                    if (std::isfinite(ref_med_deg) && ref_med_deg <= all_gyro_med_deg) {
                        R_c0_i_use = R_ref;
                        best_bg = bg_ref;
                        all_gyro_med_deg = ref_med_deg;
                    }
                }
            }
        }
        result.gyro_median_error_deg = all_gyro_med_deg;
        result.timeshift_cam_imu_s = best_shift;
        result.gyro_bias_radps = from_vec3(best_bg);
        result.R_cam0_imu_refined = from_mat3(R_c0_i_use);
        result.has_refined_extrinsic = true;

        // 2. Velocity-eliminated on-manifold inverse-scale (mu = 1/s) IMU triplet solver.
        // Eliminating per-node velocities removes cross-interval velocity-chain drift and
        // placing mu = 1/s on the IMU/gravity terms eliminates errors-in-variables attenuation bias.
        struct Triplet {
            Eigen::Vector3d vis_dv = Eigen::Vector3d::Zero();
            Eigen::Vector3d imu_dv = Eigen::Vector3d::Zero();
            double g_coeff = 0.0;
            Eigen::Matrix3d ba_mat = Eigen::Matrix3d::Zero();
            double weight = 1.0;
        };
        struct TripletSolveResult {
            bool valid = false;
            double s_est = 1.0;
            double eiv_spread = 1.0;
            double scale_std_rel = 1.0;
            double median_dt_s = 0.0;
            Eigen::Vector3d g_dir = Eigen::Vector3d::UnitZ();
            Eigen::Vector3d ba_est = Eigen::Vector3d::Zero();
            double median_res_mps = 1e9;
            double rms_res_mps = 1e9;
            size_t count = 0;
        };

        const double g_mag = options.gravity_magnitude;
        const double inv_ba_prior = 1.0 / std::max(0.05, options.accel_bias_prior_sigma);
        constexpr double kTripletRowWeight = 1.0 / 0.05; // 1 / sigma_v (m/s)

        auto solve_triplet_scale = [&](double target_dt_s) -> TripletSolveResult {
            TripletSolveResult out;
            std::vector<Triplet> raw_triplets;
            const int num_phases = (target_dt_s > 0.05) ? 2 : 1;
            for (int ph = 0; ph < num_phases; ++ph) {
                size_t k_start = 0;
                if (ph == 1) {
                    const double t_target = double(keyframes[0].timestamp_ns) * 1e-9 + 0.5 * target_dt_s;
                    while (k_start < N && double(keyframes[k_start].timestamp_ns) * 1e-9 < t_target)
                        ++k_start;
                    if (k_start == 0 || k_start + 2 >= N)
                        continue;
                }
                std::vector<size_t> nodes;
                nodes.reserve(N);
                nodes.push_back(k_start);
                // Allow a 20% tolerance around target_dt_s so ~3 Hz keyframes (0.30-0.34s) are
                // used directly for a 0.35s target instead of aliasing to 2x spacing (0.60-0.68s).
                const double min_step_s = 0.80 * target_dt_s;
                for (size_t k = k_start + 1; k < N; ++k) {
                    const double dt =
                        double(keyframes[k].timestamp_ns - keyframes[nodes.back()].timestamp_ns) * 1e-9;
                    if (target_dt_s <= 0.0 || dt >= min_step_s)
                        nodes.push_back(k);
                }
                if (nodes.size() < 3)
                    continue;
                std::vector<ImuPreint> pre_ints(nodes.size() - 1);
                for (size_t m = 0; m + 1 < nodes.size(); ++m) {
                    const double t0 = double(keyframes[nodes[m]].timestamp_ns) * 1e-9 + best_shift;
                    const double t1 = double(keyframes[nodes[m + 1]].timestamp_ns) * 1e-9 + best_shift;
                    if (t1 - t0 >= 0.04 && t1 - t0 <= 2.5)
                        pre_ints[m] = preintegrate_interval(imu, t0, t1, best_bg);
                }
                for (size_t m = 0; m + 2 < nodes.size(); ++m) {
                    const auto& p0 = pre_ints[m];
                    const auto& p1 = pre_ints[m + 1];
                    if (!p0.valid || !p1.valid || p0.dt < 0.04 || p1.dt < 0.04)
                        continue;
                    const size_t k0 = nodes[m];
                    const size_t k1 = nodes[m + 1];
                    const size_t k2 = nodes[m + 2];
                    const Eigen::Matrix3d Rc0 = to_mat3(keyframes[k0].R_w_c0);
                    const Eigen::Matrix3d Rc1 = to_mat3(keyframes[k1].R_w_c0);
                    const Eigen::Matrix3d Rc2 = to_mat3(keyframes[k2].R_w_c0);
                    const Eigen::Matrix3d Ri0 = Rc0 * R_c0_i_use;
                    const Eigen::Matrix3d Ri1 = Rc1 * R_c0_i_use;
                    const Eigen::Vector3d pk0 = to_vec3(keyframes[k0].p_w_c0);
                    const Eigen::Vector3d pk1 = to_vec3(keyframes[k1].p_w_c0);
                    const Eigen::Vector3d pk2 = to_vec3(keyframes[k2].p_w_c0);
                    const Eigen::Vector3d lev0 = (Rc1 - Rc0) * t_c0_i;
                    const Eigen::Vector3d lev1 = (Rc2 - Rc1) * t_c0_i;

                    Triplet tr;
                    tr.vis_dv = (pk2 - pk1) / p1.dt - (pk1 - pk0) / p0.dt;
                    tr.imu_dv = Ri0 * p0.dv + (Ri1 * p1.dp) / p1.dt - (Ri0 * p0.dp) / p0.dt -
                                (lev1 / p1.dt - lev0 / p0.dt);
                    tr.g_coeff = 0.5 * (p0.dt + p1.dt);
                    tr.ba_mat = Ri0 * p0.J_v_ba + (Ri1 * p1.J_p_ba) / p1.dt - (Ri0 * p0.J_p_ba) / p0.dt;
                    if (tr.vis_dv.allFinite() && tr.imu_dv.allFinite())
                        raw_triplets.push_back(tr);
                }
            }
            if (raw_triplets.size() < 6)
                return out;

            // Pre-filter extreme visual teleport/relocalization jumps before Stage A so a single
            // discontinuous pose jump cannot exert quadratic leverage on the initial linear solve.
            std::vector<double> vis_norms;
            vis_norms.reserve(raw_triplets.size());
            for (const auto& tr : raw_triplets)
                vis_norms.push_back(tr.vis_dv.norm());
            const double max_vis_dv = std::max(10.0, 15.0 * median_of(vis_norms));
            std::vector<Triplet> triplets;
            triplets.reserve(raw_triplets.size());
            for (const auto& tr : raw_triplets) {
                if (tr.vis_dv.norm() <= max_vis_dv)
                    triplets.push_back(tr);
            }
            if (triplets.size() < 6)
                triplets = std::move(raw_triplets);

            // Stage A: Robust Huber-IRLS 7-DOF linear solve for initial gravity direction, scale, and accel bias.
            Eigen::Matrix<double, 7, 1> x7 = Eigen::Matrix<double, 7, 1>::Zero();
            std::vector<double> w_lin(triplets.size(), 1.0);
            for (int lin_it = 0; lin_it < 4; ++lin_it) {
                Eigen::Matrix<double, 7, 7> H7 = Eigen::Matrix<double, 7, 7>::Zero();
                Eigen::Matrix<double, 7, 1> b7 = Eigen::Matrix<double, 7, 1>::Zero();
                for (size_t i = 0; i < triplets.size(); ++i) {
                    const auto& tr = triplets[i];
                    Eigen::Matrix<double, 3, 7> J;
                    J.col(0) = tr.vis_dv;
                    J.block<3, 3>(0, 1) = -tr.g_coeff * Eigen::Matrix3d::Identity();
                    J.block<3, 3>(0, 4) = -tr.ba_mat;
                    const double w2 = w_lin[i] * w_lin[i] * kTripletRowWeight * kTripletRowWeight;
                    H7.noalias() += w2 * (J.transpose() * J);
                    b7.noalias() += w2 * (J.transpose() * tr.imu_dv);
                }
                for (int d = 0; d < 3; ++d)
                    H7(4 + d, 4 + d) += inv_ba_prior * inv_ba_prior;
                H7.diagonal().array() += 1e-9;
                x7 = H7.ldlt().solve(b7);
                if (!x7.allFinite())
                    return out;
                std::vector<double> r_lin;
                r_lin.reserve(triplets.size());
                for (const auto& tr : triplets) {
                    const Eigen::Vector3d r =
                        x7[0] * tr.vis_dv - tr.g_coeff * x7.segment<3>(1) - tr.ba_mat * x7.segment<3>(4) - tr.imu_dv;
                    r_lin.push_back(r.norm());
                }
                const double th = std::max(0.05, 2.0 * median_of(r_lin));
                for (size_t i = 0; i < triplets.size(); ++i)
                    w_lin[i] = std::sqrt(th / std::max(th, r_lin[i]));
            }
            Eigen::Vector3d g_dir = x7.segment<3>(1);
            if (!(g_dir.norm() > 1.0))
                return out;
            g_dir.normalize();
            double s_est = (x7[0] > 1e-4 && x7[0] < 1e4) ? x7[0] : 1.0;
            double mu_est = 1.0 / s_est;
            Eigen::Vector3d ba_est = x7.segment<3>(4);
            for (size_t i = 0; i < triplets.size(); ++i)
                triplets[i].weight = w_lin[i];

            // Stage B: Zero-attenuation-bias inverse-scale (mu = 1/s) constrained ||g|| = g_mag
            // dense 6x6 on-manifold Gauss-Newton + Huber IRLS.
            const int n_iters = std::max(8, options.irls_iterations);
            std::vector<double> r_list;
            r_list.reserve(triplets.size());
            Eigen::Matrix<double, 6, 6> H6_last = Eigen::Matrix<double, 6, 6>::Zero();
            for (int it = 0; it < n_iters; ++it) {
                const Eigen::Vector3d orth =
                    std::abs(g_dir.x()) < 0.9 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
                const Eigen::Vector3d e1 = g_dir.cross(orth).normalized();
                const Eigen::Vector3d e2 = g_dir.cross(e1).normalized();
                Eigen::Matrix<double, 3, 2> B;
                B.col(0) = e1 * g_mag;
                B.col(1) = e2 * g_mag;
                const Eigen::Vector3d g_cur = g_dir * g_mag;

                Eigen::Matrix<double, 6, 6> H6 = Eigen::Matrix<double, 6, 6>::Zero();
                Eigen::Matrix<double, 6, 1> b6 = Eigen::Matrix<double, 6, 1>::Zero();
                for (const auto& tr : triplets) {
                    const double ws = tr.weight * kTripletRowWeight * s_est;
                    const double ws2 = ws * ws;
                    Eigen::Matrix<double, 3, 6> J;
                    J.col(0) = tr.imu_dv + tr.g_coeff * g_cur;
                    J.block<3, 2>(0, 1) = (mu_est * tr.g_coeff) * B;
                    J.block<3, 3>(0, 3) = tr.ba_mat;
                    H6.noalias() += ws2 * (J.transpose() * J);
                    b6.noalias() += ws2 * (J.transpose() * tr.vis_dv);
                }
                const double ba_w = inv_ba_prior * s_est;
                for (int d = 0; d < 3; ++d)
                    H6(3 + d, 3 + d) += ba_w * ba_w;
                H6.diagonal().array() += 1e-9;
                H6_last = H6;

                const Eigen::Matrix<double, 6, 1> x6 = H6.ldlt().solve(b6);
                if (!x6.allFinite() || !(x6[0] > 1e-4 && x6[0] < 1e4))
                    break;
                mu_est = x6[0];
                s_est = 1.0 / mu_est;
                ba_est = x6.segment<3>(3) * s_est;
                g_dir = (g_dir + e1 * x6[1] + e2 * x6[2]).normalized();

                const Eigen::Vector3d g_new = g_dir * g_mag;
                r_list.clear();
                for (const auto& tr : triplets) {
                    const Eigen::Vector3d r = s_est * tr.vis_dv - (tr.imu_dv + tr.g_coeff * g_new + tr.ba_mat * ba_est);
                    r_list.push_back(r.norm());
                }
                const double thresh = std::max(0.02, 1.5 * median_of(r_list));
                for (size_t i = 0; i < triplets.size(); ++i)
                    triplets[i].weight = std::sqrt(thresh / std::max(thresh, r_list[i]));
            }

            if (!(s_est > 1e-4 && s_est < 1e4) || !std::isfinite(s_est) || r_list.empty())
                return out;
            double r_sq = 0.0;
            double w_r_sq = 0.0;
            for (size_t i = 0; i < r_list.size(); ++i) {
                r_sq += r_list[i] * r_list[i];
                const double wr = triplets[i].weight * kTripletRowWeight * r_list[i];
                w_r_sq += wr * wr;
            }
            // Estimate relative scale standard deviation (std(s)/s = std(mu)/mu) from the 6x6 normal matrix.
            double scale_std_rel = 1.0;
            {
                const int dof = std::max(1, int(3 * triplets.size()) - 6);
                const double sigma2 = w_r_sq / double(dof);
                const Eigen::Matrix<double, 6, 6> H6_inv =
                    H6_last.ldlt().solve(Eigen::Matrix<double, 6, 6>::Identity());
                if (H6_inv.allFinite() && H6_inv(0, 0) >= 0.0 && std::isfinite(sigma2)) {
                    scale_std_rel = s_est * std::sqrt(sigma2 * H6_inv(0, 0));
                }
            }
            // Measure forward-vs-inverse EIV discrepancy (1/R^2 - 1) at convergence to detect
            // low-excitation / short-window noise inflation in inverse-scale regression.
            double s_vv = 0.0, s_vu = 0.0, s_uu = 0.0;
            const Eigen::Vector3d g_conv = g_dir * g_mag;
            for (const auto& tr : triplets) {
                const double w2 = tr.weight * tr.weight;
                const Eigen::Vector3d y = tr.imu_dv + tr.g_coeff * g_conv + tr.ba_mat * ba_est;
                s_vv += w2 * tr.vis_dv.squaredNorm();
                s_vu += w2 * tr.vis_dv.dot(y);
                s_uu += w2 * y.squaredNorm();
            }
            const double eiv_spread =
                (s_vv > 1e-12 && s_vu > 1e-12 && s_uu > 1e-12) ? std::max(0.0, (s_vv * s_uu) / (s_vu * s_vu) - 1.0) : 1.0;
            std::vector<double> dts;
            dts.reserve(triplets.size());
            for (const auto& tr : triplets)
                dts.push_back(tr.g_coeff);
            out.valid = true;
            out.s_est = s_est;
            out.eiv_spread = eiv_spread;
            out.scale_std_rel = scale_std_rel;
            out.median_dt_s = median_of(std::move(dts));
            out.g_dir = g_dir;
            out.ba_est = ba_est;
            out.median_res_mps = median_of(r_list);
            out.rms_res_mps = std::sqrt(r_sq / double(r_list.size()));
            out.count = triplets.size();
            return out;
        };

        // Adaptive triplet window selection by minimum median velocity residual with EIV-spread guard:
        // - 0.35s (admitting >=0.28s steps) balances position noise against gyro/turn drift cleanly.
        // - Consecutive triplets (target_dt=0) are preferred on crisp 3-5 Hz poses when their median
        //   velocity residual and absolute EIV spread are both low (R^2 > 0.985).
        // - 0.75s suppresses visual position jitter when 0.35s is substantially noisier (>3.2 cm/s).
        const TripletSolveResult sol_035 = solve_triplet_scale(0.35);
        TripletSolveResult best_sol = sol_035;
        const TripletSolveResult short_sol = solve_triplet_scale(0.0);
        const char* chosen_tag = "0.35";
        if (!best_sol.valid || best_sol.count < 10) {
            if (short_sol.valid && (!best_sol.valid || short_sol.count > best_sol.count)) {
                best_sol = short_sol;
                chosen_tag = "0.0_fb";
            }
        } else if (short_sol.valid && short_sol.count >= 12 &&
                   result.gyro_median_error_deg < 0.16 &&
                   short_sol.median_res_mps < 0.025 &&
                   short_sol.median_res_mps <= 1.08 * best_sol.median_res_mps &&
                   short_sol.eiv_spread < 0.015) {
            best_sol = short_sol;
            chosen_tag = "0.0";
        } else if (best_sol.count >= 12) {
            const TripletSolveResult wide_sol = solve_triplet_scale(0.75);
            if (wide_sol.valid && wide_sol.count >= 12 &&
                best_sol.median_res_mps > 0.032 && wide_sol.median_res_mps < 0.85 * best_sol.median_res_mps) {
                best_sol = wide_sol;
                chosen_tag = "0.75";
            }
        }
        LOG_DEBUG("VI triplet window (N={}, chosen={}): dt0[s={:.5f},dt={:.2f},med={:.4f},eiv={:.4f}] "
                  "dt35[s={:.5f},dt={:.2f},med={:.4f},eiv={:.4f}]",
                  N, chosen_tag,
                  short_sol.s_est, short_sol.median_dt_s, short_sol.median_res_mps, short_sol.eiv_spread,
                  sol_035.s_est, sol_035.median_dt_s, sol_035.median_res_mps, sol_035.eiv_spread);
        if (!best_sol.valid)
            return result;

        const double s_est = best_sol.s_est;
        const Eigen::Vector3d g_dir = best_sol.g_dir;
        const Eigen::Vector3d ba_est = best_sol.ba_est;
        const Eigen::Vector3d g_final = g_dir * g_mag;
        result.intervals_used = best_sol.count;

        // 3. Recover smooth metric velocities for ALL N input keyframes given fixed (s_est, g_final, ba_est)
        // and compute consecutive position/velocity consistency diagnostics.
        double rp_sq = 0.0, rv_sq = 0.0;
        size_t diag_edges = 0;
        Eigen::VectorXd all_vel = Eigen::VectorXd::Zero(int(3 * N));
        {
            struct ConsecEdge {
                size_t k = 0;
                ImuPreint pre;
                Eigen::Matrix3d Ri0;
                Eigen::Vector3d dp_vis;
                Eigen::Vector3d lev;
            };
            std::vector<ConsecEdge> cedges;
            cedges.reserve(N);
            std::vector<Eigen::Triplet<double>> vtrips;
            std::vector<double> vrhs;
            vtrips.reserve(N * 18);
            vrhs.reserve(N * 6);
            int vrow = 0;
            for (size_t k = 0; k + 1 < N; ++k) {
                const double t0 = double(keyframes[k].timestamp_ns) * 1e-9 + best_shift;
                const double t1 = double(keyframes[k + 1].timestamp_ns) * 1e-9 + best_shift;
                const auto pre = preintegrate_interval(imu, t0, t1, best_bg);
                if (!pre.valid)
                    continue;
                const Eigen::Matrix3d Rc0 = to_mat3(keyframes[k].R_w_c0);
                const Eigen::Matrix3d Rc1 = to_mat3(keyframes[k + 1].R_w_c0);
                const Eigen::Matrix3d Ri0 = Rc0 * R_c0_i_use;
                const Eigen::Vector3d dp_vis = to_vec3(keyframes[k + 1].p_w_c0) - to_vec3(keyframes[k].p_w_c0);
                const Eigen::Vector3d lev = (Rc1 - Rc0) * t_c0_i;
                cedges.push_back({k, pre, Ri0, dp_vis, lev});
                const double dt = pre.dt;
                const Eigen::Vector3d yp =
                    s_est * dp_vis + lev - 0.5 * g_final * dt * dt - Ri0 * (pre.dp + pre.J_p_ba * ba_est);
                const Eigen::Vector3d yv = g_final * dt + Ri0 * (pre.dv + pre.J_v_ba * ba_est);
                const double wp = 1.0 / 0.025;
                const double wv = 1.0 / 0.03;
                for (int d = 0; d < 3; ++d) {
                    vtrips.emplace_back(vrow + d, int(3 * k) + d, dt * wp);
                    vrhs.push_back(yp[d] * wp);
                }
                vrow += 3;
                for (int d = 0; d < 3; ++d) {
                    vtrips.emplace_back(vrow + d, int(3 * (k + 1)) + d, 1.0 * wv);
                    vtrips.emplace_back(vrow + d, int(3 * k) + d, -1.0 * wv);
                    vrhs.push_back(yv[d] * wv);
                }
                vrow += 3;
            }
            if (vrow > 0) {
                Eigen::SparseMatrix<double> Av(vrow, int(3 * N));
                Av.setFromTriplets(vtrips.begin(), vtrips.end());
                Eigen::SparseMatrix<double> AtA = (Av.transpose() * Av).pruned();
                for (int i = 0; i < int(3 * N); ++i)
                    AtA.coeffRef(i, i) += 1e-6;
                Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
                solver.compute(AtA);
                if (solver.info() == Eigen::Success) {
                    Eigen::Map<const Eigen::VectorXd> brhs(vrhs.data(), int(vrhs.size()));
                    const Eigen::VectorXd sol = solver.solve(Av.transpose() * brhs);
                    if (solver.info() == Eigen::Success && sol.allFinite())
                        all_vel = sol;
                }
            }
            for (const auto& ce : cedges) {
                const Eigen::Vector3d vk0 = all_vel.segment<3>(int(3 * ce.k));
                const Eigen::Vector3d vk1 = all_vel.segment<3>(int(3 * (ce.k + 1)));
                const Eigen::Vector3d rp = s_est * ce.dp_vis + ce.lev - vk0 * ce.pre.dt -
                                           0.5 * g_final * ce.pre.dt * ce.pre.dt -
                                           ce.Ri0 * (ce.pre.dp + ce.pre.J_p_ba * ba_est);
                const Eigen::Vector3d rv = (vk1 - vk0) - g_final * ce.pre.dt -
                                           ce.Ri0 * (ce.pre.dv + ce.pre.J_v_ba * ba_est);
                rp_sq += rp.squaredNorm();
                rv_sq += rv.squaredNorm();
                ++diag_edges;
            }
        }

        const Eigen::Matrix3d R_zup_w = shortest_arc_rotation(-g_dir, Eigen::Vector3d::UnitZ());
        result.valid = true;
        result.metres_per_unit = s_est;
        result.eiv_spread = best_sol.eiv_spread;
        result.scale_std_rel = best_sol.scale_std_rel;
        result.accel_bias_mps2 = from_vec3(ba_est);
        result.gravity_world = from_vec3(g_final);
        result.R_zup_world = from_mat3(R_zup_w);
        result.pos_residual_rms_m = diag_edges > 0 ? std::sqrt(rp_sq / double(diag_edges)) : 0.0;
        result.vel_residual_rms_mps = diag_edges > 0 ? std::sqrt(rv_sq / double(diag_edges)) : best_sol.rms_res_mps;
        result.velocities_zup.resize(N);
        for (size_t k = 0; k < N; ++k)
            result.velocities_zup[k] = from_vec3(R_zup_w * all_vel.segment<3>(int(3 * k)));
        return result;
    }

    std::vector<TumPose> bridgeTrajectoryImu(
        std::span<const ViKeyframePose> keyframes_raw,
        const ViMetricAlignResult& align,
        std::span<const ViImuSample> imu,
        const std::array<double, 9>& R_cam0_imu_arr,
        const std::array<double, 3>& t_cam0_imu_arr,
        std::span<const uint64_t> target_cam0_timestamps_ns) {
        std::vector<TumPose> out;
        if (keyframes_raw.empty() || target_cam0_timestamps_ns.empty())
            return out;

        const Eigen::Matrix3d R_zup_w = to_mat3(align.R_zup_world);
        const Eigen::Matrix3d R_c0_i =
            align.has_refined_extrinsic ? to_mat3(align.R_cam0_imu_refined) : to_mat3(R_cam0_imu_arr);
        const Eigen::Vector3d t_c0_i = to_vec3(t_cam0_imu_arr);
        const Eigen::Vector3d bg = to_vec3(align.gyro_bias_radps);
        const Eigen::Vector3d ba = to_vec3(align.accel_bias_mps2);
        const double g_norm = to_vec3(align.gravity_world).norm();
        const double g_mag = (align.valid && std::isfinite(g_norm) && g_norm > 1.0) ? g_norm : 9.80665;
        const Eigen::Vector3d g_zup(0.0, 0.0, -g_mag);
        const double s = align.valid ? align.metres_per_unit : 1.0;
        const double shift = align.timeshift_cam_imu_s;

        struct MetricKf {
            double t_cam = 0.0;
            Eigen::Matrix3d R_i;
            Eigen::Vector3d p_i;
            Eigen::Vector3d v_i;
        };
        std::vector<MetricKf> kfs(keyframes_raw.size());
        for (size_t k = 0; k < keyframes_raw.size(); ++k) {
            kfs[k].t_cam = double(keyframes_raw[k].timestamp_ns) * 1e-9;
            const Eigen::Matrix3d R_c0 = R_zup_w * to_mat3(keyframes_raw[k].R_w_c0);
            const Eigen::Vector3d p_c0 = R_zup_w * (s * to_vec3(keyframes_raw[k].p_w_c0));
            kfs[k].R_i = R_c0 * R_c0_i;
            kfs[k].p_i = p_c0 + R_c0 * t_c0_i;
            kfs[k].v_i =
                (k < align.velocities_zup.size()) ? to_vec3(align.velocities_zup[k]) : Eigen::Vector3d::Zero();
        }

        // Filter isolated mis-registered outlier keyframes or short impossible-speed bursts
        // bounded by teleport jumps (e.g. a brief un-converged sub-segment) so IMU bridges cleanly across them.
        if (align.valid && kfs.size() >= 6) {
            std::vector<char> keep(kfs.size(), 1);
            const size_t max_burst_kfs = std::max<size_t>(4, std::min<size_t>(40, kfs.size() / 10));
            for (size_t a = 0; a + 2 < kfs.size(); ++a) {
                if (!keep[a])
                    continue;
                const double dt_in = kfs[a + 1].t_cam - kfs[a].t_cam;
                const double dp_in = (kfs[a + 1].p_i - kfs[a].p_i).norm();
                if (dt_in <= 1e-4 || dp_in <= 1.2 || dp_in / dt_in <= 6.5)
                    continue;
                // Look ahead for a return keyframe b within 8 seconds that is mutually consistent with a.
                for (size_t b = a + 2; b < kfs.size() && b <= a + 1 + max_burst_kfs; ++b) {
                    const double dt_ab = kfs[b].t_cam - kfs[a].t_cam;
                    if (dt_ab > 8.0)
                        break;
                    const double dp_ab = (kfs[b].p_i - kfs[a].p_i).norm();
                    if (dp_ab <= 3.5 * dt_ab + 0.6 && dp_ab < 0.75 * dp_in + 1.5 * dt_ab) {
                        for (size_t j = a + 1; j < b; ++j)
                            keep[j] = 0;
                        a = b - 1;
                        break;
                    }
                }
            }
            std::vector<MetricKf> filtered;
            filtered.reserve(kfs.size());
            for (size_t k = 0; k < kfs.size(); ++k) {
                if (keep[k])
                    filtered.push_back(kfs[k]);
            }
            if (filtered.size() >= 2)
                kfs = std::move(filtered);
        }

        auto make_tum = [&](double t_cam, const Eigen::Matrix3d& R_i, const Eigen::Vector3d& p_i) {
            const Eigen::Matrix3d R_c0 = R_i * R_c0_i.transpose();
            const Eigen::Vector3d p_c0 = p_i - R_c0 * t_c0_i;
            const Eigen::Quaterniond q(R_c0);
            TumPose tp;
            tp.timestamp_s = t_cam;
            tp.position = from_vec3(p_c0);
            tp.quat_xyzw = {q.x(), q.y(), q.z(), q.w()};
            return tp;
        };

        auto integrate_imu_pose = [&](double t_start_imu, const Eigen::Matrix3d& R0, const Eigen::Vector3d& p0,
                                      const Eigen::Vector3d& v0, double t_target_imu,
                                      Eigen::Matrix3d& R_out, Eigen::Vector3d& p_out,
                                      Eigen::Vector3d& v_out) -> bool {
            R_out = R0;
            p_out = p0;
            v_out = v0;
            if (std::abs(t_target_imu - t_start_imu) < 1e-9)
                return true;
            if (imu.size() < 2)
                return false;
            const bool forward = (t_target_imu > t_start_imu);
            const double lo = forward ? t_start_imu : t_target_imu;
            const double hi = forward ? t_target_imu : t_start_imu;
            const double imu_lo = double(imu.front().timestamp_ns) * 1e-9;
            const double imu_hi = double(imu.back().timestamp_ns) * 1e-9;
            if (lo < imu_lo - 0.01 || hi > imu_hi + 0.01)
                return false;
            const auto pre = preintegrate_interval(imu, std::max(lo, imu_lo), std::min(hi, imu_hi), bg);
            if (!pre.valid)
                return false;
            const double dt = pre.dt;
            const Eigen::Vector3d dp_c = pre.dp + pre.J_p_ba * ba;
            const Eigen::Vector3d dv_c = pre.dv + pre.J_v_ba * ba;
            if (forward) {
                R_out = R0 * pre.dR;
                p_out = p0 + v0 * dt + 0.5 * g_zup * dt * dt + R0 * dp_c;
                v_out = v0 + g_zup * dt + R0 * dv_c;
            } else {
                R_out = R0 * pre.dR.transpose();
                v_out = v0 - g_zup * dt - R_out * dv_c;
                p_out = p0 - v_out * dt - 0.5 * g_zup * dt * dt - R_out * dp_c;
            }
            return true;
        };

        struct SpanClosure {
            bool use_imu = false;
            Eigen::Vector3d dphi = Eigen::Vector3d::Zero();
            Eigen::Vector3d dp = Eigen::Vector3d::Zero();
            Eigen::Vector3d dv = Eigen::Vector3d::Zero();
            double dt = 0.0;
        };
        std::vector<SpanClosure> spans(kfs.size() > 0 ? kfs.size() - 1 : 0);
        for (size_t k = 0; k + 1 < kfs.size(); ++k) {
            const double dt = kfs[k + 1].t_cam - kfs[k].t_cam;
            spans[k].dt = dt;
            if (align.valid && dt > 1e-4 && dt < 6.5) {
                Eigen::Matrix3d Rf;
                Eigen::Vector3d pf, vf;
                if (integrate_imu_pose(kfs[k].t_cam + shift, kfs[k].R_i, kfs[k].p_i, kfs[k].v_i,
                                       kfs[k + 1].t_cam + shift, Rf, pf, vf)) {
                    spans[k].use_imu = true;
                    spans[k].dphi = so3_log(Rf.transpose() * kfs[k + 1].R_i);
                    spans[k].dp = kfs[k + 1].p_i - pf;
                    spans[k].dv = kfs[k + 1].v_i - vf;
                }
            }
        }

        out.reserve(target_cam0_timestamps_ns.size());
        size_t kf_idx = 0;
        for (const uint64_t ts_ns : target_cam0_timestamps_ns) {
            const double t = double(ts_ns) * 1e-9;
            if (t <= kfs.front().t_cam) {
                Eigen::Matrix3d R_t = kfs.front().R_i;
                Eigen::Vector3d p_t = kfs.front().p_i;
                Eigen::Vector3d v_t = kfs.front().v_i;
                if (align.valid && (kfs.front().t_cam - t) < 3.5) {
                    integrate_imu_pose(kfs.front().t_cam + shift, kfs.front().R_i, kfs.front().p_i,
                                       kfs.front().v_i, t + shift, R_t, p_t, v_t);
                }
                out.push_back(make_tum(t, R_t, p_t));
                continue;
            }
            if (t >= kfs.back().t_cam) {
                Eigen::Matrix3d R_t = kfs.back().R_i;
                Eigen::Vector3d p_t = kfs.back().p_i;
                Eigen::Vector3d v_t = kfs.back().v_i;
                if (align.valid && (t - kfs.back().t_cam) < 3.5) {
                    integrate_imu_pose(kfs.back().t_cam + shift, kfs.back().R_i, kfs.back().p_i,
                                       kfs.back().v_i, t + shift, R_t, p_t, v_t);
                }
                out.push_back(make_tum(t, R_t, p_t));
                continue;
            }

            while (kf_idx + 2 < kfs.size() && kfs[kf_idx + 1].t_cam < t)
                ++kf_idx;
            const auto& k0 = kfs[kf_idx];
            const auto& k1 = kfs[kf_idx + 1];
            const double dt = k1.t_cam - k0.t_cam;
            const double u = dt > 1e-9 ? std::clamp((t - k0.t_cam) / dt, 0.0, 1.0) : 0.0;
            const auto& sp = spans[kf_idx];
            if (sp.use_imu) {
                Eigen::Matrix3d R_imu;
                Eigen::Vector3d p_imu, v_imu;
                if (integrate_imu_pose(k0.t_cam + shift, k0.R_i, k0.p_i, k0.v_i, t + shift, R_imu, p_imu, v_imu)) {
                    Eigen::Vector3d p_corr;
                    if (dt <= 1.2) {
                        const double u2 = u * u;
                        const double u3 = u2 * u;
                        const double h10 = 3.0 * u2 - 2.0 * u3;
                        const double h11 = (u3 - u2) * dt;
                        p_corr = p_imu + h10 * sp.dp + h11 * sp.dv;
                    } else {
                        p_corr = p_imu + u * sp.dp;
                    }
                    const Eigen::Matrix3d R_corr = R_imu * so3_exp(u * sp.dphi);
                    out.push_back(make_tum(t, R_corr, p_corr));
                    continue;
                }
            }
            const Eigen::Vector3d p_lin = (1.0 - u) * k0.p_i + u * k1.p_i;
            const Eigen::Matrix3d R_lin = k0.R_i * so3_exp(u * so3_log(k0.R_i.transpose() * k1.R_i));
            out.push_back(make_tum(t, R_lin, p_lin));
        }
        return out;
    }

    bool writeTumTrajectory(const std::filesystem::path& path, std::span<const TumPose> poses) {
        std::error_code ec;
        if (path.has_parent_path())
            lfs::core::native_fs::create_directories(path.parent_path(), ec);
        std::ofstream out(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::trunc);
        if (!out)
            return false;
        out << std::fixed;
        for (const auto& p : poses) {
            out << std::setprecision(9) << p.timestamp_s << ' '
                << std::setprecision(6)
                << p.position[0] << ' ' << p.position[1] << ' ' << p.position[2] << ' '
                << p.quat_xyzw[0] << ' ' << p.quat_xyzw[1] << ' ' << p.quat_xyzw[2] << ' ' << p.quat_xyzw[3]
                << '\n';
        }
        return bool(out);
    }

    FloorplanLocalizationResult localizeToFloorplan(
        const std::filesystem::path& floorplan_png,
        std::span<const TumPose> metric_zup_poses,
        std::span<const std::array<double, 3>> landmarks_zup,
        std::span<const int> landmark_track_lengths,
        const ViPoseStamped& floorplan_init_pose,
        const FloorplanLocalizationOptions& options) {
        FloorplanLocalizationResult result;
        if (metric_zup_poses.size() < 2)
            return result;

        const auto field = load_floorplan_field(floorplan_png, options.resolution_m_per_px, options.walls_are_dark);
        if (!field.valid())
            return result;

        // 1. Find trajectory pose at floorplan_init_pose timestamp.
        const double t_init = double(floorplan_init_pose.timestamp_ns) * 1e-9;
        auto it = std::lower_bound(metric_zup_poses.begin(), metric_zup_poses.end(), t_init,
                                   [](const TumPose& p, double t) { return p.timestamp_s < t; });
        size_t i1 = (it == metric_zup_poses.end()) ? (metric_zup_poses.size() - 1)
                                                   : size_t(it - metric_zup_poses.begin());
        size_t i0 = (i1 > 0) ? (i1 - 1) : 0;
        const double dt_init = metric_zup_poses[i1].timestamp_s - metric_zup_poses[i0].timestamp_s;
        const double u_init = dt_init > 1e-9 ? std::clamp((t_init - metric_zup_poses[i0].timestamp_s) / dt_init, 0.0, 1.0)
                                             : 0.0;
        const Eigen::Vector3d p_slam_init = (1.0 - u_init) * to_vec3(metric_zup_poses[i0].position) +
                                            u_init * to_vec3(metric_zup_poses[i1].position);
        const Eigen::Quaterniond q0(metric_zup_poses[i0].quat_xyzw[3], metric_zup_poses[i0].quat_xyzw[0],
                                    metric_zup_poses[i0].quat_xyzw[1], metric_zup_poses[i0].quat_xyzw[2]);
        const Eigen::Quaterniond q1(metric_zup_poses[i1].quat_xyzw[3], metric_zup_poses[i1].quat_xyzw[0],
                                    metric_zup_poses[i1].quat_xyzw[1], metric_zup_poses[i1].quat_xyzw[2]);
        const Eigen::Matrix3d R_slam_init = q0.normalized().slerp(u_init, q1.normalized()).toRotationMatrix();

        const Eigen::Quaterniond q_fp_init(floorplan_init_pose.quat_xyzw[3], floorplan_init_pose.quat_xyzw[0],
                                           floorplan_init_pose.quat_xyzw[1], floorplan_init_pose.quat_xyzw[2]);
        const Eigen::Matrix3d R_fp_init = q_fp_init.normalized().toRotationMatrix();
        const Eigen::Vector3d p_fp_init = to_vec3(floorplan_init_pose.position);

        // Extract yaw around +Z from R_fp_init * R_slam_init^T.
        const Eigen::Matrix3d R_delta = R_fp_init * R_slam_init.transpose();
        const double yaw0 = std::atan2(R_delta(1, 0), R_delta(0, 0));
        const double z_offset = p_fp_init.z() - p_slam_init.z();

        // 2. Extract vertical architectural wall/column cells from sparse 3D landmarks.
        double z_cam_med = 0.0;
        {
            std::vector<double> zs;
            zs.reserve(metric_zup_poses.size());
            for (const auto& p : metric_zup_poses)
                zs.push_back(p.position[2]);
            z_cam_med = median_of(std::move(zs));
        }

        struct CellStat {
            double sx = 0.0;
            double sy = 0.0;
            double zmin = 1e9;
            double zmax = -1e9;
            int count = 0;
        };
        struct WallPt {
            double lx = 0.0;
            double ly = 0.0;
            double w = 1.0;
        };
        const double cell_sz = std::max(0.04, options.wall_cell_size_m);
        auto extract_wall_cells = [&](double min_span, int min_pts, int min_track) {
            std::unordered_map<int64_t, CellStat> cells;
            for (size_t i = 0; i < landmarks_zup.size(); ++i) {
                if (i < landmark_track_lengths.size() && landmark_track_lengths[i] < min_track)
                    continue;
                const auto& p = landmarks_zup[i];
                if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
                    continue;
                // Restrict to structural wall height band (exclude floor clutter & ceiling fixtures).
                const double dz = p[2] - z_cam_med;
                if (dz < -0.65 || dz > 1.45)
                    continue;
                const int gx = int(std::floor((p[0] - p_slam_init.x()) / cell_sz));
                const int gy = int(std::floor((p[1] - p_slam_init.y()) / cell_sz));
                if (std::abs(gx) > 3000 || std::abs(gy) > 3000)
                    continue;
                const int64_t key = (int64_t(gx) << 32) ^ (int64_t(gy) & 0xFFFFFFFFLL);
                auto& st = cells[key];
                st.sx += p[0] - p_slam_init.x();
                st.sy += p[1] - p_slam_init.y();
                st.zmin = std::min(st.zmin, p[2]);
                st.zmax = std::max(st.zmax, p[2]);
                ++st.count;
            }
            std::vector<WallPt> out;
            out.reserve(cells.size() / 4 + 16);
            for (const auto& [key, st] : cells) {
                (void)key;
                if (st.count >= min_pts && (st.zmax - st.zmin) >= min_span)
                    out.push_back({st.sx / double(st.count), st.sy / double(st.count), 1.0});
            }
            return out;
        };

        std::vector<WallPt> walls =
            extract_wall_cells(options.min_vertical_span_m, 3, options.min_landmark_track_length);
        if (walls.size() < 200) {
            walls = extract_wall_cells(0.35, 2, std::max(2, options.min_landmark_track_length - 1));
        }
        std::sort(walls.begin(), walls.end(), [](const WallPt& a, const WallPt& b) {
            return (a.lx != b.lx) ? (a.lx < b.lx) : (a.ly < b.ly);
        });
        if (walls.size() > 8000) {
            std::vector<WallPt> sub;
            sub.reserve(8000);
            const double step = double(walls.size()) / 8000.0;
            for (size_t i = 0; i < 8000; ++i)
                sub.push_back(walls[size_t(double(i) * step)]);
            walls = std::move(sub);
        }
        result.wall_cells_used = walls.size();

        std::vector<Eigen::Vector2d> traj_local;
        const size_t traj_stride = std::max<size_t>(1, metric_zup_poses.size() / 150);
        for (size_t i = 0; i < metric_zup_poses.size(); i += traj_stride) {
            traj_local.emplace_back(metric_zup_poses[i].position[0] - p_slam_init.x(),
                                    metric_zup_poses[i].position[1] - p_slam_init.y());
        }

        double dx = 0.0, dy = 0.0, dyaw = 0.0, ds = 0.0;
        auto eval_wall_median = [&](double d_x, double d_y, double d_yaw, double d_s) {
            if (walls.empty())
                return 0.0;
            const double c = std::cos(yaw0 + d_yaw);
            const double s = std::sin(yaw0 + d_yaw);
            const double sc = 1.0 + d_s;
            std::vector<double> dists;
            dists.reserve(walls.size());
            double gx = 0.0, gy = 0.0;
            for (const auto& wp : walls) {
                const double wx = p_fp_init.x() + d_x + sc * (c * wp.lx - s * wp.ly);
                const double wy = p_fp_init.y() + d_y + sc * (s * wp.lx + c * wp.ly);
                dists.push_back(field.sample(wx, wy, gx, gy));
            }
            return median_of(std::move(dists));
        };
        result.initial_wall_median_m = eval_wall_median(0.0, 0.0, 0.0, 0.0);
        if (walls.size() < 30) {
            // Insufficient architectural wall cells to verify or refine floorplan alignment.
            return result;
        }

        const double max_wx = double(field.width - 1) * field.res_m;
        const double max_wy = double(field.height - 1) * field.res_m;
        const double n_eff = std::max(4.0, 0.015 * double(walls.size()));
        const double w_xy = n_eff / (0.20 * 0.20);
        const double w_yaw = n_eff / (0.045 * 0.045);
        const double w_sc = n_eff / (0.025 * 0.025);
        const double w_traj_cell =
            (double(walls.size()) / double(std::max<size_t>(1, traj_local.size()))) * 25.0;
        constexpr double kMaxWallDist = 1.5;
        constexpr double kTrajClearance = 0.12;

        // Unified objective shared verbatim between coarse search, LM normal equations, and step acceptance.
        auto eval_unified_objective = [&](double d_x, double d_y, double d_yaw, double d_s,
                                          double sigma, size_t wall_stride) -> double {
            const double c = std::cos(yaw0 + d_yaw);
            const double s = std::sin(yaw0 + d_yaw);
            const double sc = 1.0 + d_s;
            const double inv_sig2 = 1.0 / (sigma * sigma);
            const double cap_cost = 0.5 * std::log1p(kMaxWallDist * kMaxWallDist * inv_sig2);
            double wall_cost = 0.0;
            size_t cnt = 0;
            double gx = 0.0, gy = 0.0;
            for (size_t i = 0; i < walls.size(); i += wall_stride) {
                const auto& wp = walls[i];
                const double wx = p_fp_init.x() + d_x + sc * (c * wp.lx - s * wp.ly);
                const double wy = p_fp_init.y() + d_y + sc * (s * wp.lx + c * wp.ly);
                if (wx < 0.0 || wy < 0.0 || wx >= max_wx || wy >= max_wy) {
                    wall_cost += cap_cost;
                } else {
                    const double dist = std::min(kMaxWallDist, field.sample(wx, wy, gx, gy));
                    wall_cost += 0.5 * std::log1p(dist * dist * inv_sig2);
                }
                ++cnt;
            }
            const double wall_scale = double(walls.size()) / double(std::max<size_t>(1, cnt));
            double cost = wall_cost * wall_scale;
            for (const auto& pt : traj_local) {
                const double wx = p_fp_init.x() + d_x + sc * (c * pt.x() - s * pt.y());
                const double wy = p_fp_init.y() + d_y + sc * (s * pt.x() + c * pt.y());
                if (wx < 0.0 || wy < 0.0 || wx >= max_wx || wy >= max_wy)
                    continue;
                const double dist = field.sample(wx, wy, gx, gy);
                if (dist < kTrajClearance) {
                    const double pen = kTrajClearance - dist;
                    cost += 0.5 * w_traj_cell * pen * pen;
                }
            }
            cost += 0.5 * w_xy * (d_x * d_x + d_y * d_y);
            cost += 0.5 * w_yaw * (d_yaw * d_yaw);
            if (options.optimize_scale)
                cost += 0.5 * w_sc * (d_s * d_s);
            return cost;
        };

        const size_t coarse_stride = std::max<size_t>(1, walls.size() / 1500);
        double best_cost = eval_unified_objective(0.0, 0.0, 0.0, 0.0, 0.25, coarse_stride);
        for (int iy = -5; iy <= 5; ++iy) {
            const double cand_yaw = double(iy) * (0.75 * std::numbers::pi / 180.0);
            for (int ix = -3; ix <= 3; ++ix) {
                const double cand_x = double(ix) * 0.12;
                for (int iz = -3; iz <= 3; ++iz) {
                    const double cand_y = double(iz) * 0.12;
                    const double cval = eval_unified_objective(cand_x, cand_y, cand_yaw, 0.0, 0.25, coarse_stride);
                    if (cval < best_cost) {
                        best_cost = cval;
                        dx = cand_x;
                        dy = cand_y;
                        dyaw = cand_yaw;
                    }
                }
            }
        }

        // Coarse-to-fine 3-stage Cauchy LM with matched objective and per-stage damping reset.
        const std::array<double, 3> stages = {
            std::max(0.30, options.wall_sigma_m * 5.0),
            std::max(0.14, options.wall_sigma_m * 2.3),
            std::max(0.03, options.wall_sigma_m)};

        for (const double sigma : stages) {
            double lambda = 1e-2;
            const double inv_sig2 = 1.0 / (sigma * sigma);
            double cur_obj = eval_unified_objective(dx, dy, dyaw, ds, sigma, 1);
            for (int iter = 0; iter < 15; ++iter) {
                const double c = std::cos(yaw0 + dyaw);
                const double s = std::sin(yaw0 + dyaw);
                const double sc = 1.0 + ds;
                Eigen::Matrix4d H = Eigen::Matrix4d::Zero();
                Eigen::Vector4d g = Eigen::Vector4d::Zero();

                for (const auto& wp : walls) {
                    const double rx = c * wp.lx - s * wp.ly;
                    const double ry = s * wp.lx + c * wp.ly;
                    const double wx = p_fp_init.x() + dx + sc * rx;
                    const double wy = p_fp_init.y() + dy + sc * ry;
                    if (wx < 0.0 || wy < 0.0 || wx >= max_wx || wy >= max_wy)
                        continue;
                    double gx = 0.0, gy = 0.0;
                    const double dist = field.sample(wx, wy, gx, gy);
                    if (dist >= kMaxWallDist)
                        continue;
                    const double w_cauchy = inv_sig2 / (1.0 + dist * dist * inv_sig2);
                    Eigen::Vector4d J;
                    J[0] = gx;
                    J[1] = gy;
                    J[2] = sc * (-gx * ry + gy * rx);
                    J[3] = options.optimize_scale ? (gx * rx + gy * ry) : 0.0;
                    H.noalias() += w_cauchy * (J * J.transpose());
                    g.noalias() += w_cauchy * dist * J;
                }

                for (const auto& pt : traj_local) {
                    const double rx = c * pt.x() - s * pt.y();
                    const double ry = s * pt.x() + c * pt.y();
                    const double wx = p_fp_init.x() + dx + sc * rx;
                    const double wy = p_fp_init.y() + dy + sc * ry;
                    if (wx < 0.0 || wy < 0.0 || wx >= max_wx || wy >= max_wy)
                        continue;
                    double gx = 0.0, gy = 0.0;
                    const double dist = field.sample(wx, wy, gx, gy);
                    if (dist < kTrajClearance) {
                        const double pen = kTrajClearance - dist;
                        Eigen::Vector4d J;
                        J[0] = -gx;
                        J[1] = -gy;
                        J[2] = -sc * (-gx * ry + gy * rx);
                        J[3] = options.optimize_scale ? -(gx * rx + gy * ry) : 0.0;
                        H.noalias() += w_traj_cell * (J * J.transpose());
                        g.noalias() += w_traj_cell * pen * J;
                    }
                }

                H(0, 0) += w_xy;
                g[0] += w_xy * dx;
                H(1, 1) += w_xy;
                g[1] += w_xy * dy;
                H(2, 2) += w_yaw;
                g[2] += w_yaw * dyaw;
                if (options.optimize_scale) {
                    H(3, 3) += w_sc;
                    g[3] += w_sc * ds;
                } else {
                    H(3, 3) = 1.0;
                    g[3] = 0.0;
                }

                Eigen::Matrix4d H_damp = H;
                for (int k = 0; k < 4; ++k)
                    H_damp(k, k) += lambda * std::max(1.0, H(k, k));
                const Eigen::Vector4d step = H_damp.ldlt().solve(-g);
                if (!step.allFinite())
                    break;
                const double ndx = std::clamp(dx + step[0], -0.45, 0.45);
                const double ndy = std::clamp(dy + step[1], -0.45, 0.45);
                const double ndyaw = std::clamp(dyaw + step[2], -0.07, 0.07);
                const double nds = options.optimize_scale ? std::clamp(ds + step[3], -0.04, 0.04) : 0.0;
                const double cand_obj = eval_unified_objective(ndx, ndy, ndyaw, nds, sigma, 1);
                if (cand_obj <= cur_obj + 1e-9) {
                    dx = ndx;
                    dy = ndy;
                    dyaw = ndyaw;
                    ds = nds;
                    cur_obj = cand_obj;
                    lambda = std::max(1e-4, lambda * 0.5);
                } else {
                    lambda = std::min(1e3, lambda * 4.0);
                }
                if (step.norm() < 1e-5)
                    break;
            }
        }

        result.clamp_hit =
            (std::abs(dx) >= 0.45 - 1e-6) || (std::abs(dy) >= 0.45 - 1e-6) ||
            (std::abs(dyaw) >= 0.07 - 1e-6) || (options.optimize_scale && std::abs(ds) >= 0.04 - 1e-6);

        // Wall-lock quality gate: on clutter-dominated scenes (final wall median > 15 cm,
        // e.g. open garages where most 3D cells are unmapped vehicles/furniture while perimeter
        // walls still constrain yaw cleanly via Cauchy loss), reject large XY shifts (> 30 cm)
        // away from the initial pose prior to prevent jumping across walls.
        const double opt_wall_med = eval_wall_median(dx, dy, dyaw, ds);
        if (opt_wall_med > 0.15 && std::hypot(dx, dy) > 0.30) {
            dx = 0.0;
            dy = 0.0;
            dyaw = 0.0;
            ds = 0.0;
            result.refinement_applied = false;
        } else {
            result.refinement_applied = !result.clamp_hit;
        }

        const double final_yaw = yaw0 + dyaw;
        const double final_scale = 1.0 + ds;
        const Eigen::Matrix3d R_z = Eigen::AngleAxisd(final_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        const Eigen::Vector3d t_fp(p_fp_init.x() + dx, p_fp_init.y() + dy, p_slam_init.z() + z_offset);

        result.valid = true;
        result.scale = final_scale;
        result.yaw_rad = final_yaw;
        result.translation = from_vec3(t_fp);
        result.init_pose_shift_m = std::hypot(dx, dy);
        result.final_wall_median_m = eval_wall_median(dx, dy, dyaw, ds);

        result.localized_poses.reserve(metric_zup_poses.size());
        for (const auto& pose : metric_zup_poses) {
            const Eigen::Vector3d p_rel = to_vec3(pose.position) - p_slam_init;
            const Eigen::Vector3d p_out = t_fp + final_scale * (R_z * p_rel);
            const Eigen::Quaterniond q_in(pose.quat_xyzw[3], pose.quat_xyzw[0], pose.quat_xyzw[1], pose.quat_xyzw[2]);
            const Eigen::Quaterniond q_out(R_z * q_in.normalized().toRotationMatrix());
            TumPose tp;
            tp.timestamp_s = pose.timestamp_s;
            tp.position = from_vec3(p_out);
            tp.quat_xyzw = {q_out.x(), q_out.y(), q_out.z(), q_out.w()};
            result.localized_poses.push_back(tp);
        }
        return result;
    }

} // namespace lfs::slam
