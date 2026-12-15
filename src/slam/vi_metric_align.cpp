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
#include <bit>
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

        struct FloorplanMask {
            int width = 0;
            int height = 0;
            double res_m = 0.01;
            std::vector<uint8_t> wall;

            bool valid() const noexcept { return width >= 4 && height >= 4 && wall.size() == size_t(width) * size_t(height); }
        };

        FloorplanMask load_floorplan_mask(const std::filesystem::path& png_path,
                                          double resolution_m_per_px,
                                          bool walls_are_dark) {
            FloorplanMask mask;
            auto [img, orig_w, orig_h, comp] = core::load_image(png_path, -1, 0);
            if (!img || orig_w < 8 || orig_h < 8 || comp < 1) {
                if (img)
                    core::free_image(img);
                return mask;
            }
            mask.width = orig_w;
            mask.height = orig_h;
            mask.res_m = resolution_m_per_px;
            const size_t npix = size_t(orig_w) * size_t(orig_h);
            mask.wall.assign(npix, 0);
            for (size_t i = 0; i < npix; ++i) {
                const uint8_t px = img[i * size_t(comp)];
                mask.wall[i] = (walls_are_dark ? (px < 128) : (px >= 128)) ? 1 : 0;
            }
            core::free_image(img);
            return mask;
        }

        void compute_2d_edt_sq(const std::vector<float>& seed, int w, int h, std::vector<float>& dist_sq_out) {
            const size_t npix = size_t(w) * size_t(h);
            std::vector<float> tmp(npix, 1e12f);
            std::vector<float> col_in(static_cast<size_t>(h));
            std::vector<float> col_out(static_cast<size_t>(h));
            std::vector<int> v;
            std::vector<float> z;
            for (int x = 0; x < w; ++x) {
                for (int y = 0; y < h; ++y)
                    col_in[size_t(y)] = seed[size_t(y) * size_t(w) + size_t(x)];
                edt_1d(col_in.data(), col_out.data(), h, v, z);
                for (int y = 0; y < h; ++y)
                    tmp[size_t(y) * size_t(w) + size_t(x)] = col_out[size_t(y)];
            }
            dist_sq_out.resize(npix);
            std::vector<float> row_out(static_cast<size_t>(w));
            for (int y = 0; y < h; ++y) {
                const float* row_in = tmp.data() + size_t(y) * size_t(w);
                edt_1d(row_in, row_out.data(), w, v, z);
                std::copy_n(row_out.data(), size_t(w), dist_sq_out.data() + size_t(y) * size_t(w));
            }
        }

        struct FloorplanField {
            int width = 0;
            int height = 0;
            double res_m = 0.01;
            double x0_m = 0.0;
            double y0_m = 0.0;
            std::vector<float> sdf_m; // positive in free space, negative inside walls
            std::vector<uint8_t> wall_mask;

            bool valid() const noexcept { return width >= 4 && height >= 4 && sdf_m.size() == size_t(width) * size_t(height); }

            double sample(double x_m, double y_m, double& gx_out, double& gy_out) const noexcept {
                const double fx = (x_m - x0_m) / res_m;
                const double fy = (y0_m - y_m) / res_m;
                if (!(fx >= 1.0 && fx < double(width - 2) && fy >= 1.0 && fy < double(height - 2))) {
                    gx_out = 0.0;
                    gy_out = 0.0;
                    return 5.0;
                }
                const int x0 = int(std::floor(fx));
                const int y0 = int(std::floor(fy));
                const double tx = fx - double(x0);
                const double ty = fy - double(y0);
                const double d00 = sdf_m[size_t(y0) * size_t(width) + size_t(x0)];
                const double d10 = sdf_m[size_t(y0) * size_t(width) + size_t(x0 + 1)];
                const double d01 = sdf_m[size_t(y0 + 1) * size_t(width) + size_t(x0)];
                const double d11 = sdf_m[size_t(y0 + 1) * size_t(width) + size_t(x0 + 1)];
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

        FloorplanField build_signed_sdf_crop(const FloorplanMask& mask,
                                             double x_min_m, double x_max_m,
                                             double y_min_m, double y_max_m,
                                             double pad_m) {
            const int c0 = std::clamp(int(std::floor((x_min_m - pad_m) / mask.res_m)), 0, mask.width - 1);
            const int c1 = std::clamp(int(std::ceil((x_max_m + pad_m) / mask.res_m)), 0, mask.width - 1);
            const int r0 = std::clamp(mask.height - 1 - int(std::ceil((y_max_m + pad_m) / mask.res_m)), 0, mask.height - 1);
            const int r1 = std::clamp(mask.height - 1 - int(std::floor((y_min_m - pad_m) / mask.res_m)), 0, mask.height - 1);
            const int w = std::max(8, c1 - c0 + 1);
            const int h = std::max(8, r1 - r0 + 1);
            const int oc = std::min(c0, std::max(0, mask.width - w));
            const int orow = std::min(r0, std::max(0, mask.height - h));
            const int cw = std::min(w, mask.width - oc);
            const int ch = std::min(h, mask.height - orow);

            constexpr size_t kMaxCropPixels = 100'000'000;
            int ds = 1;
            while (size_t((cw + ds - 1) / ds) * size_t((ch + ds - 1) / ds) > kMaxCropPixels)
                ++ds;
            const int dw = (ds == 1) ? cw : std::max(8, (cw + ds - 1) / ds);
            const int dh = (ds == 1) ? ch : std::max(8, (ch + ds - 1) / ds);
            std::vector<uint8_t> crop_wall(size_t(dw) * size_t(dh), 0);
            if (ds == 1) {
                for (int y = 0; y < ch; ++y) {
                    const uint8_t* src = mask.wall.data() + size_t(orow + y) * size_t(mask.width) + size_t(oc);
                    std::copy_n(src, size_t(cw), crop_wall.data() + size_t(y) * size_t(cw));
                }
            } else {
                for (int y = 0; y < ch; ++y) {
                    const int dy = std::min(dh - 1, y / ds);
                    const uint8_t* src = mask.wall.data() + size_t(orow + y) * size_t(mask.width) + size_t(oc);
                    uint8_t* dst = crop_wall.data() + size_t(dy) * size_t(dw);
                    for (int x = 0; x < cw; ++x)
                        if (src[x])
                            dst[std::min(dw - 1, x / ds)] = 1;
                }
            }
            FloorplanField field;
            field.width = dw;
            field.height = dh;
            field.res_m = mask.res_m * double(ds);
            field.x0_m = (double(oc) + 0.5 * double(ds - 1)) * mask.res_m;
            field.y0_m = (double(mask.height - 1 - orow) - 0.5 * double(ds - 1)) * mask.res_m;
            field.wall_mask = std::move(crop_wall);
            const size_t npix = size_t(dw) * size_t(dh);
            field.sdf_m.resize(npix);
            constexpr float kInf = 1e12f;
            {
                std::vector<float> seed(npix, kInf);
                for (size_t i = 0; i < npix; ++i)
                    if (field.wall_mask[i])
                        seed[i] = 0.0f;
                std::vector<float> dist_sq;
                compute_2d_edt_sq(seed, dw, dh, dist_sq);
                for (size_t i = 0; i < npix; ++i)
                    field.sdf_m[i] = float(std::max(0.0, std::sqrt(double(dist_sq[i])) - 0.5) * field.res_m);
            }
            {
                std::vector<float> seed(npix, kInf);
                for (size_t i = 0; i < npix; ++i)
                    if (!field.wall_mask[i])
                        seed[i] = 0.0f;
                std::vector<float> dist_sq;
                compute_2d_edt_sq(seed, dw, dh, dist_sq);
                for (size_t i = 0; i < npix; ++i) {
                    const double d_in = std::max(0.0, std::sqrt(double(dist_sq[i])) - 0.5) * field.res_m;
                    field.sdf_m[i] = float(double(field.sdf_m[i]) - d_in);
                }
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
        const FloorplanLocalizationOptions& options,
        std::span<const std::array<double, 2>> landmark_view_dirs_zup) {
        FloorplanLocalizationResult result;
        if (metric_zup_poses.size() < 2)
            return result;

        const auto mask = load_floorplan_mask(floorplan_png, options.resolution_m_per_px, options.walls_are_dark);
        if (!mask.valid())
            return result;

        // 1. Interpolate trajectory pose at floorplan_init_pose timestamp.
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

        const Eigen::Matrix3d R_delta = R_fp_init * R_slam_init.transpose();
        const double yaw0 = std::atan2(R_delta(1, 0), R_delta(0, 0));
        const double z_offset = p_fp_init.z() - p_slam_init.z();

        // 2. Data-driven floor & ceiling height band from landmark Z histogram.
        double z_cam_med = 0.0;
        {
            std::vector<double> zs;
            zs.reserve(metric_zup_poses.size());
            for (const auto& p : metric_zup_poses)
                zs.push_back(p.position[2]);
            z_cam_med = median_of(std::move(zs));
        }

        double z_band_lo = z_cam_med - 0.85;
        double z_band_hi = z_cam_med + 0.85;
        {
            constexpr double kBin = 0.05;
            const double lo_min = z_cam_med - 2.30, lo_max = z_cam_med - 0.60;
            const double mid_min = z_cam_med - 0.50, mid_max = z_cam_med + 0.40;
            const double hi_min = z_cam_med + 0.50, hi_max = z_cam_med + 2.80;
            const int n_lo = std::max(1, int(std::ceil((lo_max - lo_min) / kBin)));
            const int n_mid = std::max(1, int(std::ceil((mid_max - mid_min) / kBin)));
            const int n_hi = std::max(1, int(std::ceil((hi_max - hi_min) / kBin)));
            std::vector<int> h_lo(size_t(n_lo), 0), h_mid(size_t(n_mid), 0), h_hi(size_t(n_hi), 0);
            size_t cnt_lo = 0, cnt_hi = 0;
            for (const auto& pt : landmarks_zup) {
                if (!std::isfinite(pt[2]))
                    continue;
                if (pt[2] > lo_min && pt[2] < lo_max) {
                    const int b = std::clamp(int(std::floor((pt[2] - lo_min) / kBin)), 0, n_lo - 1);
                    ++h_lo[size_t(b)];
                    ++cnt_lo;
                } else if (pt[2] >= mid_min && pt[2] <= mid_max) {
                    const int b = std::clamp(int(std::floor((pt[2] - mid_min) / kBin)), 0, n_mid - 1);
                    ++h_mid[size_t(b)];
                } else if (pt[2] > hi_min && pt[2] < hi_max) {
                    const int b = std::clamp(int(std::floor((pt[2] - hi_min) / kBin)), 0, n_hi - 1);
                    ++h_hi[size_t(b)];
                    ++cnt_hi;
                }
            }
            std::vector<double> mid_nz;
            mid_nz.reserve(h_mid.size());
            for (const int c : h_mid)
                if (c > 0)
                    mid_nz.push_back(double(c));
            const double wall_ref = mid_nz.empty() ? 0.0 : median_of(std::move(mid_nz));

            double z_floor = z_cam_med - 1.35;
            double z_ceil = z_cam_med + 1.25;
            if (cnt_lo > 200) {
                std::vector<double> vals(h_lo.begin(), h_lo.end());
                const double med = median_of(std::move(vals));
                const auto peak = std::max_element(h_lo.begin(), h_lo.end());
                if (*peak > 3.0 * (med + 1e-9) && *peak > 2.5 * wall_ref)
                    z_floor = lo_min + (double(std::distance(h_lo.begin(), peak)) + 0.5) * kBin;
            }
            if (cnt_hi > 200) {
                std::vector<double> vals(h_hi.begin(), h_hi.end());
                const double med = median_of(std::move(vals));
                const auto peak = std::max_element(h_hi.begin(), h_hi.end());
                if (*peak > 3.0 * (med + 1e-9) && *peak > 2.5 * wall_ref)
                    z_ceil = hi_min + (double(std::distance(h_hi.begin(), peak)) + 0.5) * kBin;
            }
            if ((z_ceil - 0.30) - (z_floor + 0.30) >= 0.70) {
                z_band_lo = z_floor + 0.30;
                z_band_hi = z_ceil - 0.30;
            }
        }

        // Subsample trajectory XY for fallback viewing directions and bounding box.
        std::vector<Eigen::Vector2d> traj_xy_sub;
        const size_t t_stride = std::max<size_t>(1, metric_zup_poses.size() / 200);
        for (size_t i = 0; i < metric_zup_poses.size(); i += t_stride)
            traj_xy_sub.emplace_back(metric_zup_poses[i].position[0], metric_zup_poses[i].position[1]);

        struct EvidencePoint {
            Eigen::Vector2d xy;
            Eigen::Vector2d nrm; // unit outward normal for surfels, or unit observing ray direction for cells
            double weight = 1.0;
            bool has_normal = false;
        };

        auto pack_key = [](int64_t gx, int64_t gy) noexcept -> int64_t {
            return (gx << 32) ^ (gy & 0xFFFFFFFFLL);
        };

        const bool have_view_dirs = (landmark_view_dirs_zup.size() == landmarks_zup.size());
        struct BandLm {
            Eigen::Vector3d p;
            Eigen::Vector2d cam_dir;
        };
        auto gather_band = [&](int min_track) {
            std::vector<BandLm> out;
            out.reserve(landmarks_zup.size() / 2 + 16);
            for (size_t i = 0; i < landmarks_zup.size(); ++i) {
                if (i < landmark_track_lengths.size() && landmark_track_lengths[i] < min_track)
                    continue;
                const auto& pt = landmarks_zup[i];
                if (!std::isfinite(pt[0]) || !std::isfinite(pt[1]) || !std::isfinite(pt[2]))
                    continue;
                if (pt[2] <= z_band_lo || pt[2] >= z_band_hi)
                    continue;
                Eigen::Vector2d cdir = Eigen::Vector2d::Zero();
                bool got_dir = false;
                if (have_view_dirs && std::isfinite(landmark_view_dirs_zup[i][0]) &&
                    std::isfinite(landmark_view_dirs_zup[i][1])) {
                    cdir = Eigen::Vector2d(landmark_view_dirs_zup[i][0], landmark_view_dirs_zup[i][1]);
                    const double cn = cdir.norm();
                    if (cn > 1e-4) {
                        cdir /= cn;
                        got_dir = true;
                    }
                }
                if (!got_dir) {
                    double best_d2 = std::numeric_limits<double>::infinity();
                    Eigen::Vector2d cxy = traj_xy_sub.front();
                    for (const auto& tpt : traj_xy_sub) {
                        const double d2 = (tpt.x() - pt[0]) * (tpt.x() - pt[0]) + (tpt.y() - pt[1]) * (tpt.y() - pt[1]);
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            cxy = tpt;
                        }
                    }
                    cdir = cxy - Eigen::Vector2d(pt[0], pt[1]);
                    const double cn = cdir.norm();
                    if (cn > 1e-4)
                        cdir /= cn;
                }
                out.push_back({Eigen::Vector3d(pt[0], pt[1], pt[2]), cdir});
            }
            return out;
        };

        const double cell_sz = std::max(0.04, options.wall_cell_size_m);
        auto extract_evidence = [&](int min_track, double min_span, int min_z_bins, size_t& surfels_out,
                                    size_t& cells_out) {
            auto band = gather_band(min_track);
            std::vector<EvidencePoint> ev;
            surfels_out = 0;
            cells_out = 0;
            if (band.empty())
                return ev;
            std::sort(band.begin(), band.end(), [](const BandLm& a, const BandLm& b) {
                if (a.p.x() != b.p.x())
                    return a.p.x() < b.p.x();
                if (a.p.y() != b.p.y())
                    return a.p.y() < b.p.y();
                if (a.p.z() != b.p.z())
                    return a.p.z() < b.p.z();
                if (a.cam_dir.x() != b.cam_dir.x())
                    return a.cam_dir.x() < b.cam_dir.x();
                return a.cam_dir.y() < b.cam_dir.y();
            });

            // 2a. Oriented vertical wall surfels via 5 cm voxel centroids + 25 cm neighborhood PCA.
            {
                struct SurfelCell {
                    double sx = 0.0, sy = 0.0;
                    int cnt = 0;
                };
                std::unordered_map<int64_t, SurfelCell> cell5;
                cell5.reserve(band.size() / 4 + 16);
                std::unordered_map<int64_t, std::vector<size_t>> hash25;
                hash25.reserve(band.size() / 8 + 16);
                for (size_t i = 0; i < band.size(); ++i) {
                    const double x = band[i].p.x(), y = band[i].p.y();
                    const int64_t k5 = pack_key(int64_t(std::floor(x / 0.05)), int64_t(std::floor(y / 0.05)));
                    auto& c = cell5[k5];
                    c.sx += x;
                    c.sy += y;
                    ++c.cnt;
                    const int64_t k25 = pack_key(int64_t(std::floor(x / 0.25)), int64_t(std::floor(y / 0.25)));
                    hash25[k25].push_back(i);
                }
                constexpr double kRad2 = 0.25 * 0.25;
                for (const auto& [k5, cell] : cell5) {
                    (void)k5;
                    const Eigen::Vector2d cen(cell.sx / double(cell.cnt), cell.sy / double(cell.cnt));
                    const int64_t bx = int64_t(std::floor(cen.x() / 0.25));
                    const int64_t by = int64_t(std::floor(cen.y() / 0.25));
                    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, syy = 0.0;
                    double cdx = 0.0, cdy = 0.0;
                    double zmin = 1e9, zmax = -1e9;
                    int n = 0;
                    for (int64_t dxi = -1; dxi <= 1; ++dxi) {
                        for (int64_t dyi = -1; dyi <= 1; ++dyi) {
                            const auto hit = hash25.find(pack_key(bx + dxi, by + dyi));
                            if (hit == hash25.end())
                                continue;
                            for (const size_t idx : hit->second) {
                                const auto& bl = band[idx];
                                const double rx = bl.p.x() - cen.x();
                                const double ry = bl.p.y() - cen.y();
                                if (rx * rx + ry * ry > kRad2)
                                    continue;
                                sx += bl.p.x();
                                sy += bl.p.y();
                                sxx += bl.p.x() * bl.p.x();
                                sxy += bl.p.x() * bl.p.y();
                                syy += bl.p.y() * bl.p.y();
                                cdx += bl.cam_dir.x();
                                cdy += bl.cam_dir.y();
                                zmin = std::min(zmin, bl.p.z());
                                zmax = std::max(zmax, bl.p.z());
                                ++n;
                            }
                        }
                    }
                    if (n < 10 || (zmax - zmin) < 0.75)
                        continue;
                    const double inv_n = 1.0 / double(n);
                    const double inv_nm1 = 1.0 / double(n - 1);
                    const double mx = sx * inv_n, my = sy * inv_n;
                    const double cxx = (sxx - double(n) * mx * mx) * inv_nm1;
                    const double cxy = (sxy - double(n) * mx * my) * inv_nm1;
                    const double cyy = (syy - double(n) * my * my) * inv_nm1;
                    const double tr = cxx + cyy;
                    const double diff = cxx - cyy;
                    const double disc = std::sqrt(std::max(0.0, diff * diff + 4.0 * cxy * cxy));
                    const double ev0 = std::max(0.0, 0.5 * (tr - disc));
                    const double ev1 = std::max(0.0, 0.5 * (tr + disc));
                    if (!std::isfinite(ev0) || !std::isfinite(ev1) || std::sqrt(ev0) > 0.030 || std::sqrt(ev1) < 0.08)
                        continue;
                    Eigen::Vector2d n_vec;
                    if (std::abs(cxy) > 1e-12)
                        n_vec = Eigen::Vector2d(cxy, ev0 - cxx);
                    else
                        n_vec = (cxx <= cyy) ? Eigen::Vector2d(1.0, 0.0) : Eigen::Vector2d(0.0, 1.0);
                    const double nn = n_vec.norm();
                    if (!(nn > 1e-12))
                        continue;
                    n_vec /= nn;
                    const Eigen::Vector2d t_vec(-n_vec.y(), n_vec.x());
                    const Eigen::Vector2d cd(cdx * inv_n, cdy * inv_n);
                    const double cn = cd.norm();
                    if (!(cn > 1e-6))
                        continue;
                    if (n_vec.dot(cd) < 0.0)
                        n_vec = -n_vec;
                    if (n_vec.dot(cd) / cn < 0.20)
                        continue;
                    const Eigen::Vector2d mu(mx, my);
                    const Eigen::Vector2d proj = mu + ((cen - mu).dot(t_vec)) * t_vec;
                    ev.push_back({proj, n_vec, 2.5, true});
                    ++surfels_out;
                }
            }

            // 2b. Vertical-span cells inside clean height band for full building coverage.
            {
                struct VCell {
                    double z_min = 1e9, z_max = -1e9;
                    double sx = 0.0, sy = 0.0, cdx = 0.0, cdy = 0.0;
                    uint32_t z_mask = 0;
                    int count = 0;
                };
                std::unordered_map<int64_t, VCell> grid;
                grid.reserve(band.size() / 4 + 16);
                const double inv_v = 1.0 / cell_sz;
                for (const auto& bl : band) {
                    const int64_t k = pack_key(int64_t(std::floor(bl.p.x() * inv_v)),
                                               int64_t(std::floor(bl.p.y() * inv_v)));
                    auto& c = grid[k];
                    c.z_min = std::min(c.z_min, bl.p.z());
                    c.z_max = std::max(c.z_max, bl.p.z());
                    c.sx += bl.p.x();
                    c.sy += bl.p.y();
                    c.cdx += bl.cam_dir.x();
                    c.cdy += bl.cam_dir.y();
                    const int zb = std::clamp(int(std::floor((bl.p.z() - z_band_lo) / 0.20)), 0, 31);
                    c.z_mask |= (uint32_t(1) << unsigned(zb));
                    ++c.count;
                }
                for (const auto& [k, c] : grid) {
                    (void)k;
                    const int n_bins = std::popcount(c.z_mask);
                    if (n_bins < min_z_bins || (c.z_max - c.z_min) < min_span)
                        continue;
                    Eigen::Vector2d cdir(c.cdx, c.cdy);
                    const double cn = cdir.norm();
                    if (cn > 1e-6)
                        cdir /= cn;
                    else
                        cdir = Eigen::Vector2d::Zero();
                    ev.push_back({Eigen::Vector2d(c.sx / double(c.count), c.sy / double(c.count)), cdir, 0.5, false});
                    ++cells_out;
                }
            }

            // 2c. Spatial density equalization across 0.50 m building tiles.
            std::unordered_map<int64_t, int> tile_cnt;
            tile_cnt.reserve(ev.size() / 2 + 16);
            for (const auto& e : ev) {
                const int64_t tk = pack_key(int64_t(std::floor(e.xy.x() / 0.50)),
                                            int64_t(std::floor(e.xy.y() / 0.50)));
                ++tile_cnt[tk];
            }
            for (auto& e : ev) {
                const int64_t tk = pack_key(int64_t(std::floor(e.xy.x() / 0.50)),
                                            int64_t(std::floor(e.xy.y() / 0.50)));
                e.weight /= std::pow(std::max(1.0, double(tile_cnt[tk])), 0.8);
            }

            std::sort(ev.begin(), ev.end(), [](const EvidencePoint& a, const EvidencePoint& b) {
                if (a.xy.x() != b.xy.x())
                    return a.xy.x() < b.xy.x();
                if (a.xy.y() != b.xy.y())
                    return a.xy.y() < b.xy.y();
                if (a.has_normal != b.has_normal)
                    return a.has_normal < b.has_normal;
                if (a.nrm.x() != b.nrm.x())
                    return a.nrm.x() < b.nrm.x();
                if (a.nrm.y() != b.nrm.y())
                    return a.nrm.y() < b.nrm.y();
                return a.weight < b.weight;
            });
            return ev;
        };

        size_t surfels_used = 0, cells_used = 0;
        std::vector<EvidencePoint> evidence =
            extract_evidence(options.min_landmark_track_length, options.min_vertical_span_m, 3, surfels_used, cells_used);
        if (evidence.size() < 120) {
            evidence = extract_evidence(std::max(2, options.min_landmark_track_length - 1), 0.35, 2, surfels_used, cells_used);
        }
        result.wall_cells_used = evidence.size();
        result.surfels_used = surfels_used;
        if (evidence.size() < 30)
            return result;

        // 3. Build cropped full-resolution signed distance field around mapped extent.
        const Eigen::Vector2d piv_slam(p_slam_init.x(), p_slam_init.y());
        const Eigen::Vector2d pm0(p_fp_init.x(), p_fp_init.y());
        const double c0 = std::cos(yaw0), s0 = std::sin(yaw0);
        Eigen::Matrix2d R0;
        R0 << c0, -s0, s0, c0;
        double x_min = pm0.x(), x_max = pm0.x(), y_min = pm0.y(), y_max = pm0.y();
        for (const auto& pt : traj_xy_sub) {
            const Eigen::Vector2d mp = pm0 + R0 * (pt - piv_slam);
            x_min = std::min(x_min, mp.x());
            x_max = std::max(x_max, mp.x());
            y_min = std::min(y_min, mp.y());
            y_max = std::max(y_max, mp.y());
        }
        for (const auto& e : evidence) {
            const Eigen::Vector2d mp = pm0 + R0 * (e.xy - piv_slam);
            x_min = std::min(x_min, mp.x());
            x_max = std::max(x_max, mp.x());
            y_min = std::min(y_min, mp.y());
            y_max = std::max(y_max, mp.y());
        }
        const auto field = build_signed_sdf_crop(mask, x_min, x_max, y_min, y_max, 6.0);
        if (!field.valid())
            return result;

        // Weighted evidence centroid decouples translation from yaw and scale.
        Eigen::Vector2d cen_slam = Eigen::Vector2d::Zero();
        double total_w = 0.0;
        for (const auto& e : evidence) {
            cen_slam += e.weight * e.xy;
            total_w += e.weight;
        }
        if (total_w > 0.0)
            cen_slam /= total_w;
        else
            cen_slam = piv_slam;

        const Eigen::Vector2d cm0 = pm0 + R0 * (cen_slam - piv_slam);

        auto tf_pt = [&](const Eigen::Matrix<double, 5, 1>& xv, const Eigen::Vector2d& p) -> Eigen::Vector2d {
            const double th = yaw0 + xv[2];
            const double ct = std::cos(th), st = std::sin(th);
            const double sc = std::exp(xv[3]);
            const Eigen::Vector2d q = p - cen_slam;
            return cm0 + xv.head<2>() + sc * Eigen::Vector2d(ct * q.x() - st * q.y(), st * q.x() + ct * q.y());
        };

        auto eval_wall_med = [&](const Eigen::Matrix<double, 5, 1>& xv) {
            std::vector<double> ds;
            ds.reserve(evidence.size());
            double gx = 0.0, gy = 0.0;
            for (const auto& e : evidence) {
                const Eigen::Vector2d xm = tf_pt(xv, e.xy);
                ds.push_back(std::abs(field.sample(xm.x(), xm.y(), gx, gy) - xv[4]));
            }
            return median_of(std::move(ds));
        };
        result.initial_wall_median_m = eval_wall_med(Eigen::Matrix<double, 5, 1>::Zero());

        const double n_eff = std::max(10.0, total_w);
        const double init_weight = std::min(20.0, 0.10 * n_eff);
        constexpr double kInitSigXY = 0.06;
        constexpr double kInitSigYaw = 0.025;
        constexpr double kInitCauchy = 2.5;
        const Eigen::Matrix<double, 5, 1> sig_prior(0.20, 0.20, 0.05, 0.025, 0.05);

        auto eval_cost_only = [&](const Eigen::Matrix<double, 5, 1>& xv, double sig, size_t stride,
                                  bool apply_init) -> double {
            const double th = yaw0 + xv[2];
            const double ct = std::cos(th), st = std::sin(th);
            const double sc = std::exp(xv[3]);
            const double inv_s2 = 1.0 / (sig * sig);
            const double k_in = 2.0 * sig;
            double cost = 0.0;
            double gx = 0.0, gy = 0.0;
            for (size_t i = 0; i < evidence.size(); i += stride) {
                const auto& e = evidence[i];
                const Eigen::Vector2d q = e.xy - cen_slam;
                const double yx = sc * (ct * q.x() - st * q.y());
                const double yy = sc * (st * q.x() + ct * q.y());
                const double mx = cm0.x() + xv[0] + yx;
                const double my = cm0.y() + xv[1] + yy;
                const double phi = std::clamp(field.sample(mx, my, gx, gy), -0.5, 1.5);
                const double gnorm = std::max(1e-6, std::hypot(gx, gy));
                const double nmx = ct * e.nrm.x() - st * e.nrm.y();
                const double nmy = st * e.nrm.x() + ct * e.nrm.y();
                const double align = (nmx * gx + nmy * gy) / gnorm;
                double gw = 1.0;
                if (e.has_normal) {
                    const double u = std::clamp((align - 0.70) / 0.24, 0.0, 1.0);
                    gw = u * u;
                } else if (e.nrm.squaredNorm() > 0.25) {
                    gw = (align > -0.1) ? 1.0 : 0.10;
                }
                const double r = phi - xv[4];
                double rho = 0.0;
                if (r >= 0.0) {
                    rho = 0.5 * sig * sig * std::log1p(r * r * inv_s2);
                } else {
                    const double a = -r;
                    rho = (a <= k_in) ? (0.5 * a * a) : (k_in * (a - 0.5 * k_in));
                }
                cost += e.weight * gw * rho;
            }
            if (stride > 1)
                cost *= double(stride);
            const double w_sc = (0.005 * n_eff * sig * sig) / (sig_prior[3] * sig_prior[3]);
            const double w_dl = (0.005 * n_eff * sig * sig) / (sig_prior[4] * sig_prior[4]);
            cost += 0.5 * (w_sc * xv[3] * xv[3] + w_dl * xv[4] * xv[4]);
            if (apply_init && init_weight > 0.0) {
                const double sig_eff = std::min(sig, 0.05);
                const Eigen::Vector2d perr = tf_pt(xv, piv_slam) - pm0;
                const double d_xy = std::hypot(perr.x(), perr.y()) / kInitSigXY;
                const double d_yw = std::abs(xv[2]) / kInitSigYaw;
                const double c2 = kInitCauchy * kInitCauchy;
                cost += init_weight * sig_eff * sig_eff * 0.5 * c2 *
                        (std::log1p((d_xy * d_xy) / c2) + std::log1p((d_yw * d_yw) / c2));
            }
            return cost;
        };

        // 4. Coarse local grid search around supplied initial pose.
        Eigen::Matrix<double, 5, 1> x = Eigen::Matrix<double, 5, 1>::Zero();
        {
            const size_t step = std::max<size_t>(1, evidence.size() / 1200);
            double best_c = eval_cost_only(x, 0.25, step, false);
            for (int iy = -5; iy <= 5; ++iy) {
                const double cand_yaw = double(iy) * (0.75 * std::numbers::pi / 180.0);
                for (int ix = -3; ix <= 3; ++ix) {
                    const double cand_x = double(ix) * 0.12;
                    for (int jy = -3; jy <= 3; ++jy) {
                        const double cand_y = double(jy) * 0.12;
                        Eigen::Matrix<double, 5, 1> cand;
                        cand << cand_x, cand_y, cand_yaw, 0.0, 0.0;
                        const double cval = eval_cost_only(cand, 0.25, step, false);
                        if (cval < best_c) {
                            best_c = cval;
                            x = cand;
                        }
                    }
                }
            }
        }

        // 5. Coarse-to-fine 4-stage signed-SDF LM with front-face normal gating and wall standoff.
        const std::array<double, 4> sigmas = {0.30, 0.12, 0.05, 0.03};
        for (const double sig : sigmas) {
            const bool apply_init = (init_weight > 0.0 && sig <= 0.15);
            const double inv_s2 = 1.0 / (sig * sig);
            const double k_in = 2.0 * sig;
            double lam = 1e-3;
            for (int it_lm = 0; it_lm < 25; ++it_lm) {
                const double th = yaw0 + x[2];
                const double ct = std::cos(th), st = std::sin(th);
                const double sc = std::exp(x[3]);
                Eigen::Matrix<double, 5, 5> H = Eigen::Matrix<double, 5, 5>::Zero();
                Eigen::Matrix<double, 5, 1> b = Eigen::Matrix<double, 5, 1>::Zero();
                double gx = 0.0, gy = 0.0;
                for (const auto& e : evidence) {
                    const Eigen::Vector2d q = e.xy - cen_slam;
                    const double yx = sc * (ct * q.x() - st * q.y());
                    const double yy = sc * (st * q.x() + ct * q.y());
                    const double mx = cm0.x() + x[0] + yx;
                    const double my = cm0.y() + x[1] + yy;
                    const double phi = std::clamp(field.sample(mx, my, gx, gy), -0.5, 1.5);
                    const double gnorm = std::max(1e-6, std::hypot(gx, gy));
                    const double nmx = ct * e.nrm.x() - st * e.nrm.y();
                    const double nmy = st * e.nrm.x() + ct * e.nrm.y();
                    const double align = (nmx * gx + nmy * gy) / gnorm;
                    double gw = 1.0;
                    if (e.has_normal) {
                        const double u = std::clamp((align - 0.70) / 0.24, 0.0, 1.0);
                        gw = u * u;
                    } else if (e.nrm.squaredNorm() > 0.25) {
                        gw = (align > -0.1) ? 1.0 : 0.10;
                    }
                    const double r = phi - x[4];
                    const double w_rho = (r >= 0.0)
                                             ? (1.0 / (1.0 + r * r * inv_s2))
                                             : std::min(1.0, k_in / std::max(1e-9, -r));
                    const double w_eff = e.weight * gw * w_rho;
                    Eigen::Matrix<double, 5, 1> J;
                    J[0] = gx;
                    J[1] = gy;
                    J[2] = -gx * yy + gy * yx;
                    J[3] = options.optimize_scale ? (gx * yx + gy * yy) : 0.0;
                    J[4] = -1.0;
                    H.noalias() += w_eff * (J * J.transpose());
                    b.noalias() += w_eff * J * r;
                }
                const Eigen::Vector2d perr = tf_pt(x, piv_slam) - pm0;
                Eigen::Matrix<double, 5, 1> prior_r(perr.x(), perr.y(), x[2], x[3], x[4]);
                Eigen::Matrix<double, 5, 1> Wp = Eigen::Matrix<double, 5, 1>::Zero();
                Wp[3] = (0.005 * n_eff * sig * sig) / (sig_prior[3] * sig_prior[3]);
                Wp[4] = (0.005 * n_eff * sig * sig) / (sig_prior[4] * sig_prior[4]);
                if (apply_init) {
                    const double sig_eff = std::min(sig, 0.05);
                    const double d_xy = std::hypot(perr.x(), perr.y()) / kInitSigXY;
                    const double d_yw = std::abs(x[2]) / kInitSigYaw;
                    const double c2 = kInitCauchy * kInitCauchy;
                    const double m_xy = init_weight * sig_eff * sig_eff / (kInitSigXY * kInitSigXY);
                    const double m_yw = init_weight * sig_eff * sig_eff / (kInitSigYaw * kInitSigYaw);
                    Wp[0] = Wp[1] = m_xy / (1.0 + (d_xy * d_xy) / c2);
                    Wp[2] = m_yw / (1.0 + (d_yw * d_yw) / c2);
                }
                const Eigen::Vector2d qpv = piv_slam - cen_slam;
                const Eigen::Vector2d dpv(sc * (ct * qpv.x() - st * qpv.y()), sc * (st * qpv.x() + ct * qpv.y()));
                Eigen::Matrix<double, 5, 5> Jp = Eigen::Matrix<double, 5, 5>::Identity();
                Jp(0, 2) = -dpv.y();
                Jp(1, 2) = dpv.x();
                Jp(0, 3) = options.optimize_scale ? dpv.x() : 0.0;
                Jp(1, 3) = options.optimize_scale ? dpv.y() : 0.0;
                H.noalias() += Jp.transpose() * Wp.asDiagonal() * Jp;
                b.noalias() += Jp.transpose() * (Wp.cwiseProduct(prior_r));
                if (!options.optimize_scale) {
                    H.row(3).setZero();
                    H.col(3).setZero();
                    H(3, 3) = 1.0;
                    b[3] = 0.0;
                }

                const double c_cur = eval_cost_only(x, sig, 1, apply_init);
                bool accepted = false;
                Eigen::Matrix<double, 5, 1> step = Eigen::Matrix<double, 5, 1>::Zero();
                for (int ls = 0; ls < 8; ++ls) {
                    Eigen::Matrix<double, 5, 5> Hd = H;
                    for (int d = 0; d < 5; ++d)
                        Hd(d, d) += lam * std::max(1e-9, H(d, d));
                    step = -Hd.ldlt().solve(b);
                    if (!step.allFinite()) {
                        lam *= 10.0;
                        continue;
                    }
                    Eigen::Matrix<double, 5, 1> xn = x + step;
                    xn[2] = std::clamp(xn[2], -0.10, 0.10);
                    xn[3] = options.optimize_scale ? std::clamp(xn[3], -0.04, 0.04) : 0.0;
                    xn[4] = std::clamp(xn[4], 0.0, 0.055);
                    if (eval_cost_only(xn, sig, 1, apply_init) < c_cur) {
                        x = xn;
                        lam = std::max(1e-6, lam * 0.3);
                        accepted = true;
                        break;
                    }
                    lam *= 5.0;
                }
                if (!accepted || (std::max(std::abs(step[0]), std::abs(step[1])) < 1e-4 &&
                                  std::abs(step[2]) < 1e-5 && std::abs(step[3]) < 1e-5))
                    break;
            }
        }

        // 6. Prior-whitened observability gate at convergence (guards against clutter / corridor degeneracy).
        bool clutter_rejected = false;
        {
            const double sig = 0.05;
            const double inv_s2 = 1.0 / (sig * sig);
            const double k_in = 2.0 * sig;
            const double th = yaw0 + x[2];
            const double ct = std::cos(th), st = std::sin(th);
            const double sc = std::exp(x[3]);
            Eigen::Matrix<double, 5, 5> H_data = Eigen::Matrix<double, 5, 5>::Zero();
            size_t inliers = 0;
            double gx = 0.0, gy = 0.0;
            for (const auto& e : evidence) {
                const Eigen::Vector2d q = e.xy - cen_slam;
                const double yx = sc * (ct * q.x() - st * q.y());
                const double yy = sc * (st * q.x() + ct * q.y());
                const double mx = cm0.x() + x[0] + yx;
                const double my = cm0.y() + x[1] + yy;
                const double phi = std::clamp(field.sample(mx, my, gx, gy), -0.5, 1.5);
                const double gnorm = std::max(1e-6, std::hypot(gx, gy));
                const double nmx = ct * e.nrm.x() - st * e.nrm.y();
                const double nmy = st * e.nrm.x() + ct * e.nrm.y();
                const double align = (nmx * gx + nmy * gy) / gnorm;
                double gw = 1.0;
                if (e.has_normal) {
                    const double u = std::clamp((align - 0.70) / 0.24, 0.0, 1.0);
                    gw = u * u;
                } else if (e.nrm.squaredNorm() > 0.25) {
                    gw = (align > -0.1) ? 1.0 : 0.10;
                }
                const double r = phi - x[4];
                if (std::abs(r) < 0.08 && gw > 0.25) {
                    const double w_rho = (r >= 0.0)
                                             ? (1.0 / (1.0 + r * r * inv_s2))
                                             : std::min(1.0, k_in / std::max(1e-9, -r));
                    const double w_eff = (e.weight * gw * w_rho) / (sig * sig);
                    Eigen::Matrix<double, 5, 1> J;
                    J[0] = gx;
                    J[1] = gy;
                    J[2] = -gx * yy + gy * yx;
                    J[3] = options.optimize_scale ? (gx * yx + gy * yy) : 0.0;
                    J[4] = -1.0;
                    H_data.noalias() += w_eff * (J * J.transpose());
                    ++inliers;
                }
            }
            if (inliers >= 20) {
                const Eigen::Matrix<double, 5, 5> W =
                    sig_prior.asDiagonal() * H_data * sig_prior.asDiagonal();
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 5, 5>> eig(W);
                if (eig.info() == Eigen::Success) {
                    const Eigen::Matrix<double, 5, 1> z = x.cwiseQuotient(sig_prior);
                    const Eigen::Matrix<double, 5, 1> proj_coeff = eig.eigenvectors().transpose() * z;
                    Eigen::Matrix<double, 5, 1> filtered = Eigen::Matrix<double, 5, 1>::Zero();
                    for (int k = 0; k < 5; ++k)
                        if (eig.eigenvalues()[k] >= 4.0)
                            filtered[k] = proj_coeff[k];
                    x = (eig.eigenvectors() * filtered).cwiseProduct(sig_prior);
                    if (!options.optimize_scale)
                        x[3] = 0.0;
                    x[4] = std::clamp(x[4], 0.0, 0.055);
                }
            } else {
                x.setZero();
                clutter_rejected = true;
            }
        }

        const Eigen::Vector2d final_piv_map = tf_pt(x, piv_slam);
        const double init_shift = (final_piv_map - pm0).norm();
        result.clamp_hit =
            (std::abs(x[2]) >= 0.10 - 1e-6) || (options.optimize_scale && std::abs(x[3]) >= 0.04 - 1e-6);

        const double opt_wall_med = eval_wall_med(x);
        if (clutter_rejected ||
            (init_shift > 0.30 && (opt_wall_med > 0.15 || opt_wall_med > result.initial_wall_median_m))) {
            x.setZero();
            result.refinement_applied = false;
        } else {
            result.refinement_applied = !result.clamp_hit;
        }

        const double final_yaw = yaw0 + x[2];
        const double final_scale = std::exp(x[3]);
        const Eigen::Matrix3d R_z = Eigen::AngleAxisd(final_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        const Eigen::Vector2d final_piv_xy = tf_pt(x, piv_slam);
        const Eigen::Vector3d t_fp(final_piv_xy.x(), final_piv_xy.y(), p_slam_init.z() + z_offset);

        result.valid = true;
        result.scale = final_scale;
        result.yaw_rad = final_yaw;
        result.translation = from_vec3(t_fp);
        result.init_pose_shift_m = (final_piv_xy - pm0).norm();
        result.wall_standoff_m = x[4];
        result.final_wall_median_m = eval_wall_med(x);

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
