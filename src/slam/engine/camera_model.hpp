/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "calibration.hpp"
#include "rig_camera.hpp"
#include "rig_frontend.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace lfs::slam::engine {

    // Unified camera/rig geometry model.
    // A monocular camera (Pinhole, RadialTangential, or Fisheye) is represented
    // as a 1-sensor rig with R_sr = I, t_sr = 0. A calibrated dual-fisheye rig
    // has 2 sensors with exact lens calibrations and rigid sensor extrinsics:
    //   p_sensor = R_sr * p_rig + t_sr.
    class CameraModel {
    public:
        static CameraModel fromMono(const Calibration& cal) {
            CameraModel m;
            m.is_rig_ = false;
            m.sensor_count_ = 1;
            m.mono_ = cal;
            m.width_[0] = cal.width;
            m.height_[0] = cal.height;
            m.focal_[0] = 0.5 * (cal.fx + cal.fy);
            m.R_sr_[0] = Eigen::Matrix3d::Identity();
            m.t_sr_[0] = Eigen::Vector3d::Zero();
            m.sensor_origin_in_rig_[0] = Eigen::Vector3d::Zero();
            m.sensor_active_[0] = true;
            m.sensor_active_[1] = false;
            return m;
        }

        static CameraModel fromRig(const rig::RigFrontendOptions& rig_opts) {
            CameraModel m;
            m.is_rig_ = true;
            m.sensor_count_ = 2;
            m.rig_ = rig_opts;
            for (unsigned s = 0; s < 2; ++s) {
                const auto& cam = rig_opts.cameras[s];
                m.width_[s] = rig_opts.processing_width_per_camera;
                m.height_[s] = rig_opts.processing_height_per_camera;
                const double fx = std::abs(cam.calibration.camera_matrix(0, 0) * cam.image.scale_x);
                const double fy = std::abs(cam.calibration.camera_matrix(1, 1) * cam.image.scale_y);
                m.focal_[s] = std::max(100.0, 0.5 * (fx + fy));
                m.R_sr_[s] = cam.R_sr;
                m.t_sr_[s] = cam.t_sr;
                m.sensor_origin_in_rig_[s] = -cam.R_sr.transpose() * cam.t_sr;
                m.sensor_active_[s] = rig_opts.uses_camera(s);
            }
            return m;
        }

        [[nodiscard]] bool isRig() const { return is_rig_; }
        [[nodiscard]] unsigned sensorCount() const { return sensor_count_; }
        [[nodiscard]] bool usesSensor(unsigned s) const { return s < sensor_count_ && sensor_active_[s]; }
        [[nodiscard]] int width(unsigned s = 0) const { return width_[s]; }
        [[nodiscard]] int height(unsigned s = 0) const { return height_[s]; }
        [[nodiscard]] double focal(unsigned s = 0) const { return focal_[s]; }
        [[nodiscard]] const Eigen::Matrix3d& R_sr(unsigned s) const { return R_sr_[s]; }
        [[nodiscard]] const Eigen::Vector3d& t_sr(unsigned s) const { return t_sr_[s]; }
        [[nodiscard]] const Eigen::Vector3d& sensorOriginInRig(unsigned s) const { return sensor_origin_in_rig_[s]; }
        [[nodiscard]] const Calibration& monoCalibration() const { return mono_; }
        [[nodiscard]] const rig::RigFrontendOptions& rigOptions() const { return rig_; }
        [[nodiscard]] bool isFisheye() const { return is_rig_ || mono_.model == Calibration::Model::Fisheye; }

        // Minimum cosine of bearing angle to consider a point in front of sensor.
        [[nodiscard]] double minViewingCosine() const { return is_rig_ ? -0.35 : (mono_.model == Calibration::Model::Fisheye ? 0.05 : 0.15); }

        // Unproject pixel in sensor s to unit bearing vector in sensor s frame.
        [[nodiscard]] std::optional<Eigen::Vector3d> unprojectSensor(unsigned s, const Eigen::Vector2d& pixel) const {
            if (!usesSensor(s))
                return std::nullopt;
            if (!is_rig_) {
                const auto b = mono_.bearing({pixel.x(), pixel.y()});
                if (!b)
                    return std::nullopt;
                Eigen::Vector3d out(b->x, b->y, b->z);
                const double n = out.norm();
                if (!out.allFinite() || n < 1e-12)
                    return std::nullopt;
                return out / n;
            }
            const auto& cam = rig_.cameras[s];
            return rig::unproject(cam.calibration, pixel, cam.image, cam.inverse_branch);
        }

        // Unproject pixel in sensor s to unit ray direction in rig frame.
        [[nodiscard]] std::optional<Eigen::Vector3d> unprojectRig(unsigned s, const Eigen::Vector2d& pixel) const {
            const auto b = unprojectSensor(s, pixel);
            if (!b)
                return std::nullopt;
            return (R_sr_[s].transpose() * (*b)).normalized();
        }

        // Project 3D point in rig frame into sensor s pixel coordinates.
        [[nodiscard]] bool projectRig(unsigned s, const Eigen::Vector3d& p_rig, Eigen::Vector2d& uv,
                                      bool check_bounds = true, double margin = 0.0) const {
            if (!usesSensor(s))
                return false;
            const Eigen::Vector3d p_s = is_rig_ ? (R_sr_[s] * p_rig + t_sr_[s]) : p_rig;
            return projectSensor(s, p_s, uv, check_bounds, margin);
        }

        // Project 3D point in sensor s frame into sensor s pixel coordinates.
        [[nodiscard]] bool projectSensor(unsigned s, const Eigen::Vector3d& p_s, Eigen::Vector2d& uv,
                                         bool check_bounds = true, double margin = 0.0) const {
            if (!p_s.allFinite())
                return false;
            if (!is_rig_) {
                if (p_s.z() <= 1e-6)
                    return false;
                const double inv_z = 1.0 / p_s.z();
                double dx = p_s.x() * inv_z;
                double dy = p_s.y() * inv_z;
                const double r2 = dx * dx + dy * dy;
                if (mono_.model == Calibration::Model::Fisheye) {
                    if (r2 > 1e-16) {
                        const double r = std::sqrt(r2);
                        const double theta = std::atan(r);
                        if (theta > 1.54)
                            return false;
                        const double t2 = theta * theta;
                        const double td = theta * (1.0 + t2 * (mono_.k[0] + t2 * (mono_.k[1] + t2 * (mono_.k[2] + t2 * mono_.k[3]))));
                        const double scale = td / r;
                        dx *= scale;
                        dy *= scale;
                    }
                } else if (mono_.model == Calibration::Model::RadialTangential) {
                    if (r2 > 16.0)
                        return false;
                    const double radial = 1.0 + r2 * (mono_.k[0] + r2 * (mono_.k[1] + r2 * mono_.k[2]));
                    const double tx = 2.0 * mono_.p1 * dx * dy + mono_.p2 * (r2 + 2.0 * dx * dx);
                    const double ty = mono_.p1 * (r2 + 2.0 * dy * dy) + 2.0 * mono_.p2 * dx * dy;
                    dx = dx * radial + tx;
                    dy = dy * radial + ty;
                }
                uv.x() = dx * mono_.fx + mono_.cx;
                uv.y() = dy * mono_.fy + mono_.cy;
                if (!uv.allFinite())
                    return false;
                if (check_bounds) {
                    return uv.x() >= margin && uv.x() <= double(width_[0]) - 1.0 - margin &&
                           uv.y() >= margin && uv.y() <= double(height_[0]) - 1.0 - margin;
                }
                return true;
            }
            const auto& cam = rig_.cameras[s];
            const double norm = p_s.norm();
            if (!(norm > 1e-6))
                return false;
            const auto px = rig::project(cam.calibration, p_s / norm, cam.image, check_bounds, cam.inverse_branch);
            if (!px)
                return false;
            uv = *px;
            if (check_bounds && margin > 0.0) {
                return uv.x() >= margin && uv.x() <= double(width_[s]) - 1.0 - margin &&
                       uv.y() >= margin && uv.y() <= double(height_[s]) - 1.0 - margin;
            }
            return true;
        }

        // Project 3D point in rig frame and compute 2x3 Jacobian d(uv)/d(p_rig).
        [[nodiscard]] bool projectRigWithJacobian(unsigned s, const Eigen::Vector3d& p_rig,
                                                  Eigen::Vector2d& uv,
                                                  Eigen::Matrix<double, 2, 3>& J_rig,
                                                  bool check_bounds = false) const {
            if (!usesSensor(s))
                return false;
            const Eigen::Vector3d p_s = is_rig_ ? (R_sr_[s] * p_rig + t_sr_[s]) : p_rig;
            Eigen::Matrix<double, 2, 3> J_s;
            if (!projectSensorWithJacobian(s, p_s, uv, J_s, check_bounds))
                return false;
            J_rig = is_rig_ ? (J_s * R_sr_[s]) : J_s;
            return J_rig.allFinite();
        }

        [[nodiscard]] bool projectSensorWithJacobian(unsigned s, const Eigen::Vector3d& p_s,
                                                     Eigen::Vector2d& uv,
                                                     Eigen::Matrix<double, 2, 3>& J_s,
                                                     bool check_bounds = false) const {
            if (!p_s.allFinite())
                return false;
            if (!is_rig_) {
                if (p_s.z() <= 1e-6)
                    return false;
                const double x = p_s.x(), y = p_s.y(), z = p_s.z();
                const double inv_z = 1.0 / z;
                const double inv_z2 = inv_z * inv_z;
                const double a = x * inv_z;
                const double b = y * inv_z;

                // d(a,b)/d(x,y,z)
                Eigen::Matrix<double, 2, 3> J_ab;
                J_ab << inv_z, 0.0, -x * inv_z2,
                    0.0, inv_z, -y * inv_z2;

                if (mono_.model == Calibration::Model::Pinhole) {
                    uv.x() = mono_.fx * a + mono_.cx;
                    uv.y() = mono_.fy * b + mono_.cy;
                    J_s.row(0) = mono_.fx * J_ab.row(0);
                    J_s.row(1) = mono_.fy * J_ab.row(1);
                } else if (mono_.model == Calibration::Model::Fisheye) {
                    const double r2 = a * a + b * b;
                    if (r2 < 1e-14) {
                        uv.x() = mono_.fx * a + mono_.cx;
                        uv.y() = mono_.fy * b + mono_.cy;
                        J_s.row(0) = mono_.fx * J_ab.row(0);
                        J_s.row(1) = mono_.fy * J_ab.row(1);
                    } else {
                        const double r = std::sqrt(r2);
                        const double theta = std::atan(r);
                        if (theta > 1.54)
                            return false;
                        const double t2 = theta * theta;
                        const double td = theta * (1.0 + t2 * (mono_.k[0] + t2 * (mono_.k[1] + t2 * (mono_.k[2] + t2 * mono_.k[3]))));
                        const double dtd_dtheta = 1.0 + t2 * (3.0 * mono_.k[0] + t2 * (5.0 * mono_.k[1] + t2 * (7.0 * mono_.k[2] + t2 * 9.0 * mono_.k[3])));
                        const double dtheta_dr = 1.0 / (1.0 + r2);
                        const double scale = td / r;
                        const double dscale_dr = (dtd_dtheta * dtheta_dr * r - td) / r2;
                        const double c = dscale_dr / r;
                        uv.x() = mono_.fx * (scale * a) + mono_.cx;
                        uv.y() = mono_.fy * (scale * b) + mono_.cy;
                        Eigen::Matrix2d J_dist;
                        J_dist(0, 0) = scale + c * a * a;
                        J_dist(0, 1) = c * a * b;
                        J_dist(1, 0) = c * a * b;
                        J_dist(1, 1) = scale + c * b * b;
                        Eigen::Matrix<double, 2, 3> J_d = J_dist * J_ab;
                        J_s.row(0) = mono_.fx * J_d.row(0);
                        J_s.row(1) = mono_.fy * J_d.row(1);
                    }
                } else { // RadialTangential
                    const double r2 = a * a + b * b;
                    if (r2 > 16.0)
                        return false;
                    const double k1 = mono_.k[0], k2 = mono_.k[1], k3 = mono_.k[2];
                    const double p1 = mono_.p1, p2 = mono_.p2;
                    const double radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
                    const double dradial_dr2 = k1 + r2 * (2.0 * k2 + 3.0 * r2 * k3);
                    const double dx = a * radial + 2.0 * p1 * a * b + p2 * (r2 + 2.0 * a * a);
                    const double dy = b * radial + p1 * (r2 + 2.0 * b * b) + 2.0 * p2 * a * b;
                    uv.x() = mono_.fx * dx + mono_.cx;
                    uv.y() = mono_.fy * dy + mono_.cy;
                    Eigen::Matrix2d J_dist;
                    J_dist(0, 0) = radial + 2.0 * a * a * dradial_dr2 + 2.0 * p1 * b + 6.0 * p2 * a;
                    J_dist(0, 1) = 2.0 * a * b * dradial_dr2 + 2.0 * p1 * a + 2.0 * p2 * b;
                    J_dist(1, 0) = 2.0 * a * b * dradial_dr2 + 2.0 * p1 * a + 2.0 * p2 * b;
                    J_dist(1, 1) = radial + 2.0 * b * b * dradial_dr2 + 6.0 * p1 * b + 2.0 * p2 * a;
                    Eigen::Matrix<double, 2, 3> J_d = J_dist * J_ab;
                    J_s.row(0) = mono_.fx * J_d.row(0);
                    J_s.row(1) = mono_.fy * J_d.row(1);
                }
                if (!uv.allFinite() || !J_s.allFinite())
                    return false;
                if (check_bounds) {
                    return uv.x() >= 0.0 && uv.x() <= double(width_[0]) - 1.0 &&
                           uv.y() >= 0.0 && uv.y() <= double(height_[0]) - 1.0;
                }
                return true;
            }

            // Rig sensor projection & Jacobian.
            const auto& cam = rig_.cameras[s];
            const double norm = p_s.norm();
            if (!(norm > 1e-6))
                return false;
            const auto px = rig::project(cam.calibration, p_s / norm, cam.image, check_bounds, cam.inverse_branch);
            if (!px)
                return false;
            uv = *px;
            if (cam.calibration.model == rig::LensModel::Insta360Unified) {
                const auto J_opt = rig::unified_projection_jacobian(cam.calibration, p_s, cam.image);
                if (!J_opt || !J_opt->allFinite())
                    return false;
                J_s = *J_opt;
                return true;
            }
            if (cam.calibration.model == rig::LensModel::ThetaPolynomial4) {
                const double x = p_s.x(), y = p_s.y(), z = p_s.z();
                const double r_xy2 = x * x + y * y;
                const double r_xy = std::sqrt(r_xy2);
                const double norm2 = r_xy2 + z * z;
                Eigen::Matrix<double, 2, 3> J_n;
                if (r_xy < 1e-8 * norm) {
                    if (!(z > 0.0))
                        return false;
                    const double inv_z = 1.0 / z;
                    const double inv_z2 = inv_z * inv_z;
                    J_n << inv_z, 0.0, -x * inv_z2,
                        0.0, inv_z, -y * inv_z2;
                } else {
                    const double theta = std::atan2(r_xy, z);
                    const double t2 = theta * theta;
                    const auto& k = cam.calibration.theta_polynomial;
                    const double rho = theta * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
                    const double drho_dth = 1.0 + t2 * (3.0 * k[0] + t2 * (5.0 * k[1] + t2 * (7.0 * k[2] + t2 * 9.0 * k[3])));
                    const double ux = x / r_xy;
                    const double uy = y / r_xy;
                    const double inv_r_xy = 1.0 / r_xy;
                    const double inv_norm2 = 1.0 / norm2;
                    const Eigen::RowVector3d dth_dp(z * ux * inv_norm2, z * uy * inv_norm2, -r_xy * inv_norm2);
                    const Eigen::RowVector3d dux_dp((uy * uy) * inv_r_xy, -(ux * uy) * inv_r_xy, 0.0);
                    const Eigen::RowVector3d duy_dp(-(ux * uy) * inv_r_xy, (ux * ux) * inv_r_xy, 0.0);
                    J_n.row(0) = (ux * drho_dth) * dth_dp + rho * dux_dp;
                    J_n.row(1) = (uy * drho_dth) * dth_dp + rho * duy_dp;
                }
                const auto& K = cam.calibration.camera_matrix;
                J_s.row(0) = (K(0, 0) * J_n.row(0) + K(0, 1) * J_n.row(1)) * cam.image.scale_x;
                J_s.row(1) = (K(1, 0) * J_n.row(0) + K(1, 1) * J_n.row(1)) * cam.image.scale_y;
                return J_s.allFinite();
            }
            // Central finite-difference Jacobian for five-term tangential theta-polynomial rig models.
            const double eps = std::max(1e-6, 1e-5 * norm);
            for (int axis = 0; axis < 3; ++axis) {
                Eigen::Vector3d p_plus = p_s, p_minus = p_s;
                p_plus[axis] += eps;
                p_minus[axis] -= eps;
                const auto uv_p = rig::project(cam.calibration, p_plus.normalized(), cam.image, false, cam.inverse_branch);
                const auto uv_m = rig::project(cam.calibration, p_minus.normalized(), cam.image, false, cam.inverse_branch);
                if (!uv_p || !uv_m)
                    return false;
                J_s.col(axis) = (*uv_p - *uv_m) / (2.0 * eps);
            }
            return J_s.allFinite();
        }

    private:
        bool is_rig_ = false;
        unsigned sensor_count_ = 1;
        Calibration mono_;
        rig::RigFrontendOptions rig_;
        std::array<int, 2> width_{0, 0};
        std::array<int, 2> height_{0, 0};
        std::array<double, 2> focal_{500.0, 500.0};
        std::array<Eigen::Matrix3d, 2> R_sr_{Eigen::Matrix3d::Identity(), Eigen::Matrix3d::Identity()};
        std::array<Eigen::Vector3d, 2> t_sr_{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
        std::array<Eigen::Vector3d, 2> sensor_origin_in_rig_{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
        std::array<bool, 2> sensor_active_{true, false};
    };

} // namespace lfs::slam::engine
