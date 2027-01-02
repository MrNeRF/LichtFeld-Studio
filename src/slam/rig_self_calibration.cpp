/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "rig_self_calibration.hpp"
#include "engine/camera_model.hpp"
#include "engine/slam_engine.hpp"
#include "image_sequence.hpp"
#include "recording_calibration.hpp"
#include "rig_video.hpp"
#include "sift_matcher.hpp"
#include "tensor_sift.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace lfs::slam {
    namespace {
        using Clock = std::chrono::steady_clock;

        double quantileValue(std::vector<double> v, double frac) {
            if (v.empty())
                return 0.0;
            std::sort(v.begin(), v.end());
            const double pos = std::clamp(frac, 0.0, 1.0) * double(v.size() - 1);
            const size_t lo = size_t(pos);
            const size_t hi = std::min(lo + 1, v.size() - 1);
            return v[lo] + (pos - double(lo)) * (v[hi] - v[lo]);
        }

        double sigmaForOctave(int octave) {
            return std::pow(1.2, double(std::clamp(octave, 0, 7)));
        }

        double thetaPoly4(const std::array<double, 4>& k, double theta) {
            const double t2 = theta * theta;
            return theta * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
        }

        double thetaPoly4Deriv(const std::array<double, 4>& k, double theta) {
            const double t2 = theta * theta;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t4 * t4;
            return 1.0 + 3.0 * k[0] * t2 + 5.0 * k[1] * t4 + 7.0 * k[2] * t6 + 9.0 * k[3] * t8;
        }

        double thetaPoly5(const std::array<double, 5>& k, double theta) {
            const double t2 = theta * theta;
            return theta * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * (k[3] + t2 * k[4])))));
        }

        double thetaPoly5Deriv(const std::array<double, 5>& k, double theta) {
            const double t2 = theta * theta;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t4 * t4;
            const double t10 = t8 * t2;
            return 1.0 + 3.0 * k[0] * t2 + 5.0 * k[1] * t4 + 7.0 * k[2] * t6 + 9.0 * k[3] * t8 + 11.0 * k[4] * t10;
        }
    } // namespace

    // Exact projection and analytic Jacobians for ThetaPolynomial5Tangential.
    // J_p: 2x3 d(uv)/d(p_s), J_intr: 2x10 d(uv)/d(fx, fy, cx, cy, k1, k2, k3, k4, p1, p2) holding k5 fixed.
    bool projectTheta5WithJacobians(const rig::RigFrontendCamera& cam,
                                    const Eigen::Vector3d& p_s,
                                    Eigen::Vector2d& uv,
                                    Eigen::Matrix<double, 2, 3>& J_p,
                                    Eigen::Matrix<double, 2, 10>* J_intr) {
        if (!p_s.allFinite())
            return false;
        const double x = p_s.x(), y = p_s.y(), z = p_s.z();
        const double r2 = x * x + y * y;
        const double n2 = r2 + z * z;
        if (!(n2 > 1e-12))
            return false;
        const double r = std::sqrt(r2);
        const double theta = std::atan2(r, z);
        if (!std::isfinite(theta) || theta > cam.calibration.theta_max)
            return false;

        const auto& k = cam.calibration.theta_polynomial5;
        const double p1 = cam.calibration.theta_tangential[0];
        const double p2 = cam.calibration.theta_tangential[1];
        const double fx = cam.calibration.camera_matrix(0, 0);
        const double fy = cam.calibration.camera_matrix(1, 1);
        const double cx = cam.calibration.camera_matrix(0, 2);
        const double cy = cam.calibration.camera_matrix(1, 2);
        const double sx = cam.image.scale_x;
        const double sy = cam.image.scale_y;
        const double ox = cam.image.offset_x;
        const double oy = cam.image.offset_y;

        const double t2 = theta * theta;
        const double rho = thetaPoly5(k, theta);
        const double drho = thetaPoly5Deriv(k, theta);
        if (!std::isfinite(rho) || !std::isfinite(drho) || !(drho > 1e-4))
            return false;

        double qx = 0.0, qy = 0.0;
        Eigen::Matrix<double, 2, 3> J_q;
        if (r > 1e-8) {
            const double inv_r = 1.0 / r;
            const double q = rho * inv_r;
            qx = q * x;
            qy = q * y;
            const double A = (drho * z / n2 - q) / r2;
            J_q(0, 0) = q + A * x * x;
            J_q(0, 1) = A * x * y;
            J_q(0, 2) = -x * drho / n2;
            J_q(1, 0) = A * x * y;
            J_q(1, 1) = q + A * y * y;
            J_q(1, 2) = -y * drho / n2;
        } else {
            if (!(z > 1e-8))
                return false;
            const double inv_z = 1.0 / z;
            qx = x * inv_z;
            qy = y * inv_z;
            J_q << inv_z, 0.0, -x * inv_z * inv_z,
                0.0, inv_z, -y * inv_z * inv_z;
        }

        // Brown-Conrady tangential distortion applied after radial KB polynomial (matches rig_camera.cpp).
        const double rq2 = qx * qx + qy * qy;
        const double un = qx + 2.0 * p1 * qx * qy + p2 * (rq2 + 2.0 * qx * qx);
        const double vn = qy + p1 * (rq2 + 2.0 * qy * qy) + 2.0 * p2 * qx * qy;

        Eigen::Matrix2d J_dist;
        J_dist(0, 0) = 1.0 + 2.0 * p1 * qy + 6.0 * p2 * qx;
        J_dist(0, 1) = 2.0 * p1 * qx + 2.0 * p2 * qy;
        J_dist(1, 0) = J_dist(0, 1);
        J_dist(1, 1) = 1.0 + 6.0 * p1 * qy + 2.0 * p2 * qx;

        uv.x() = sx * (fx * un + cx) + ox;
        uv.y() = sy * (fy * vn + cy) + oy;
        if (!uv.allFinite())
            return false;

        Eigen::Matrix2d J_uv_q;
        J_uv_q.row(0) = (sx * fx) * J_dist.row(0);
        J_uv_q.row(1) = (sy * fy) * J_dist.row(1);
        J_p = J_uv_q * J_q;
        if (!J_p.allFinite())
            return false;

        if (J_intr) {
            J_intr->setZero();
            (*J_intr)(0, 0) = sx * un;
            (*J_intr)(1, 1) = sy * vn;
            (*J_intr)(0, 2) = sx;
            (*J_intr)(1, 3) = sy;
            if (r > 1e-8) {
                const Eigen::Vector2d dir_xy(x / r, y / r);
                const Eigen::Vector2d d_uv_drho = J_uv_q * dir_xy;
                double tp = theta * t2; // theta^3
                for (int m = 0; m < 4; ++m) {
                    (*J_intr)(0, 4 + m) = d_uv_drho.x() * tp;
                    (*J_intr)(1, 4 + m) = d_uv_drho.y() * tp;
                    tp *= t2;
                }
            }
            (*J_intr)(0, 8) = sx * fx * (2.0 * qx * qy);
            (*J_intr)(1, 8) = sy * fy * (rq2 + 2.0 * qy * qy);
            (*J_intr)(0, 9) = sx * fx * (rq2 + 2.0 * qx * qx);
            (*J_intr)(1, 9) = sy * fy * (2.0 * qx * qy);
            if (!J_intr->allFinite())
                return false;
        }
        return true;
    }

    namespace {

        // Exact projection and analytic Jacobians for ThetaPolynomial4.
        // J_p: 2x3 d(uv)/d(p_s), J_intr: 2x10 d(uv)/d(fx, fy, cx, cy, k1, k2, k3, k4, 0, 0).
        bool projectTheta4WithJacobians(const rig::RigFrontendCamera& cam,
                                        const Eigen::Vector3d& p_s,
                                        Eigen::Vector2d& uv,
                                        Eigen::Matrix<double, 2, 3>& J_p,
                                        Eigen::Matrix<double, 2, 10>* J_intr) {
            if (!p_s.allFinite())
                return false;
            const double x = p_s.x(), y = p_s.y(), z = p_s.z();
            const double r2 = x * x + y * y;
            const double n2 = r2 + z * z;
            if (!(n2 > 1e-12))
                return false;
            const double r = std::sqrt(r2);
            const double theta = std::atan2(r, z);
            if (!std::isfinite(theta) || theta > cam.calibration.theta_max)
                return false;

            const auto& k = cam.calibration.theta_polynomial;
            const double fx = cam.calibration.camera_matrix(0, 0);
            const double fy = cam.calibration.camera_matrix(1, 1);
            const double cx = cam.calibration.camera_matrix(0, 2);
            const double cy = cam.calibration.camera_matrix(1, 2);
            const double sx = cam.image.scale_x;
            const double sy = cam.image.scale_y;
            const double ox = cam.image.offset_x;
            const double oy = cam.image.offset_y;

            const double t2 = theta * theta;
            const double rho = thetaPoly4(k, theta);
            const double drho = thetaPoly4Deriv(k, theta);
            if (!std::isfinite(rho) || !std::isfinite(drho) || !(drho > 1e-4))
                return false;

            double un = 0.0, vn = 0.0;
            Eigen::Matrix<double, 2, 3> J_n;
            if (r > 1e-8) {
                const double inv_r = 1.0 / r;
                const double q = rho * inv_r;
                un = q * x;
                vn = q * y;
                const double A = (drho * z / n2 - q) / r2;
                J_n(0, 0) = q + A * x * x;
                J_n(0, 1) = A * x * y;
                J_n(0, 2) = -x * drho / n2;
                J_n(1, 0) = A * x * y;
                J_n(1, 1) = q + A * y * y;
                J_n(1, 2) = -y * drho / n2;
            } else {
                if (!(z > 1e-8))
                    return false;
                const double inv_z = 1.0 / z;
                un = x * inv_z;
                vn = y * inv_z;
                J_n << inv_z, 0.0, -x * inv_z * inv_z,
                    0.0, inv_z, -y * inv_z * inv_z;
            }

            uv.x() = sx * (fx * un + cx) + ox;
            uv.y() = sy * (fy * vn + cy) + oy;
            if (!uv.allFinite())
                return false;

            J_p.row(0) = (sx * fx) * J_n.row(0);
            J_p.row(1) = (sy * fy) * J_n.row(1);
            if (!J_p.allFinite())
                return false;

            if (J_intr) {
                J_intr->setZero();
                (*J_intr)(0, 0) = sx * un;
                (*J_intr)(1, 1) = sy * vn;
                (*J_intr)(0, 2) = sx;
                (*J_intr)(1, 3) = sy;
                if (r > 1e-8) {
                    const double ux_dir = sx * fx * (x / r);
                    const double uy_dir = sy * fy * (y / r);
                    double tp = theta * t2; // theta^3
                    for (int m = 0; m < 4; ++m) {
                        (*J_intr)(0, 4 + m) = ux_dir * tp;
                        (*J_intr)(1, 4 + m) = uy_dir * tp;
                        tp *= t2;
                    }
                }
                if (!J_intr->allFinite())
                    return false;
            }
            return true;
        }

        // General projection & 2x3 point Jacobian for any rig LensModel (analytic for ThetaPolynomial4,
        // ThetaPolynomial5Tangential, and Insta360Unified).
        bool projectAnyWithPointJacobian(const rig::RigFrontendCamera& cam,
                                         const Eigen::Vector3d& p_s,
                                         Eigen::Vector2d& uv,
                                         Eigen::Matrix<double, 2, 3>& J_p,
                                         Eigen::Matrix<double, 2, 10>* J_intr) {
            if (cam.calibration.model == rig::LensModel::ThetaPolynomial4) {
                return projectTheta4WithJacobians(cam, p_s, uv, J_p, J_intr);
            }
            if (cam.calibration.model == rig::LensModel::ThetaPolynomial5Tangential) {
                return projectTheta5WithJacobians(cam, p_s, uv, J_p, J_intr);
            }
            const double norm = p_s.norm();
            if (!(norm > 1e-6) || !p_s.allFinite())
                return false;
            const auto px = rig::project(cam.calibration, p_s / norm, cam.image, false, cam.inverse_branch);
            if (!px || !px->allFinite())
                return false;
            uv = *px;
            if (cam.calibration.model == rig::LensModel::Insta360Unified) {
                const auto J_opt = rig::unified_projection_jacobian(cam.calibration, p_s, cam.image);
                if (!J_opt || !J_opt->allFinite())
                    return false;
                J_p = *J_opt;
                return true;
            }
            const double eps = std::max(1e-6, 1e-5 * norm);
            for (int axis = 0; axis < 3; ++axis) {
                Eigen::Vector3d p_plus = p_s, p_minus = p_s;
                p_plus[axis] += eps;
                p_minus[axis] -= eps;
                const auto uv_p = rig::project(cam.calibration, p_plus.normalized(), cam.image, false, cam.inverse_branch);
                const auto uv_m = rig::project(cam.calibration, p_minus.normalized(), cam.image, false, cam.inverse_branch);
                if (!uv_p || !uv_m)
                    return false;
                J_p.col(axis) = (*uv_p - *uv_m) / (2.0 * eps);
            }
            return J_p.allFinite();
        }

        bool projectPixelOnly(const rig::RigFrontendCamera& cam, const Eigen::Vector3d& p_s, Eigen::Vector2d& uv) {
            const double norm = p_s.norm();
            if (!(norm > 1e-6) || !p_s.allFinite())
                return false;
            const auto px = rig::project(cam.calibration, p_s / norm, cam.image, false, cam.inverse_branch);
            if (!px || !px->allFinite())
                return false;
            uv = *px;
            return true;
        }

        double huberCost(double r2, double delta) {
            const double d2 = delta * delta;
            if (r2 <= d2)
                return 0.5 * r2;
            return delta * (std::sqrt(r2) - 0.5 * delta);
        }

        double huberWeight(double r2, double delta) {
            const double d2 = delta * delta;
            if (r2 <= d2)
                return 1.0;
            return delta / std::sqrt(r2);
        }

        bool thetaIntrinsicsPhysicallyValid(const rig::RigFrontendCamera& cam) {
            const bool is_t4 = cam.calibration.model == rig::LensModel::ThetaPolynomial4;
            const bool is_t5 = cam.calibration.model == rig::LensModel::ThetaPolynomial5Tangential;
            if (!is_t4 && !is_t5)
                return true;
            const double fx = cam.calibration.camera_matrix(0, 0);
            const double fy = cam.calibration.camera_matrix(1, 1);
            const double cx = cam.calibration.camera_matrix(0, 2);
            const double cy = cam.calibration.camera_matrix(1, 2);
            const double w = double(cam.calibration.width);
            const double h = double(cam.calibration.height);
            if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy))
                return false;
            if (fx < 0.08 * w || fx > 4.0 * w || fy < 0.08 * h || fy > 4.0 * h)
                return false;
            if (std::abs(fx - fy) / std::min(fx, fy) > 0.25)
                return false;
            if (cx < 0.2 * w || cx > 0.8 * w || cy < 0.2 * h || cy > 0.8 * h)
                return false;
            const double tmax = std::clamp(cam.calibration.theta_max, 0.5, 2.05);
            if (is_t4) {
                const auto& k = cam.calibration.theta_polynomial;
                for (double v : k)
                    if (!std::isfinite(v) || std::abs(v) > 2.5)
                        return false;
                for (int step = 1; step <= 64; ++step) {
                    const double th = tmax * double(step) / 64.0;
                    if (thetaPoly4Deriv(k, th) <= 0.05)
                        return false;
                }
            } else {
                const auto& k = cam.calibration.theta_polynomial5;
                for (double v : k)
                    if (!std::isfinite(v) || std::abs(v) > 2.5)
                        return false;
                for (double p : cam.calibration.theta_tangential)
                    if (!std::isfinite(p) || std::abs(p) > 0.05)
                        return false;
                const double p1 = cam.calibration.theta_tangential[0];
                const double p2 = cam.calibration.theta_tangential[1];
                for (int step = 1; step <= 64; ++step) {
                    const double th = tmax * double(step) / 64.0;
                    const double drho = thetaPoly5Deriv(k, th);
                    const double rho = thetaPoly5(k, th);
                    if (!std::isfinite(drho) || !std::isfinite(rho) || drho <= 0.05 || rho <= 0.0)
                        return false;
                    // Validate full 2D distortion Jacobian across azimuths so tangential terms cannot fold
                    // the image map anywhere inside the lens aperture.
                    if ((step & 3) == 0 || step == 64) {
                        for (int az = 0; az < 8; ++az) {
                            const double phi = double(az) * (0.25 * std::numbers::pi);
                            const double qx = rho * std::cos(phi);
                            const double qy = rho * std::sin(phi);
                            const double j00 = 1.0 + 2.0 * p1 * qy + 6.0 * p2 * qx;
                            const double j01 = 2.0 * p1 * qx + 2.0 * p2 * qy;
                            const double j11 = 1.0 + 6.0 * p1 * qy + 2.0 * p2 * qx;
                            const double det = j00 * j11 - j01 * j01;
                            if (!std::isfinite(det) || det <= 0.15 || j00 <= 0.15 || j11 <= 0.15)
                                return false;
                        }
                    }
                }
            }
            return true;
        }

        struct SampledLensData {
            std::vector<Keypoint> keypoints;
            DescriptorMatrix descriptors;
            std::vector<std::array<float, 3>> colors;
        };

        struct SampledPair {
            uint64_t pair_index = 0;
            double timestamp = 0.0;
            std::array<SampledLensData, 2> lenses;
        };

        struct SampledWindow {
            std::vector<SampledPair> pairs;
            std::array<core::Tensor, 2> first_rgb;
            std::array<core::Tensor, 2> first_mask;
            int processing_width = 0;
            int processing_height = 0;
            size_t total_decoded = 0;
        };

        // Sample an active high-parallax sequential window of synchronized frames and extract masked RootSIFT.
        SampledWindow sampleCalibrationWindow(const Options& options,
                                              const RecordingMetadata& metadata,
                                              const SourceFrameClock clock,
                                              bool is_image_sequence,
                                              bool optimize_intrinsics,
                                              std::stop_token stop,
                                              const SelfCalibProgressCallback& progress_cb = {}) {
            SampledWindow out;
            if (progress_cb) {
                progress_cb(SelfCalibProgress{
                    .state = "Calibrating rig",
                    .message = "Opening dual camera streams for calibration...",
                    .progress = 0.06,
                });
            }
            RigVideoOptions reader;
            if (metadata.packed_fisheye) {
                reader.packed_layout = metadata.packed_fisheye->layout;
                reader.reverse_packed_lenses = metadata.packed_fisheye->reverse_lenses;
            }
            reader.processing_width_per_camera = options.processing_width;
            reader.decoding.decoder = options.decoder == "software" ? VideoDecoder::Software
                                      : options.decoder == "nvdec"  ? VideoDecoder::NVDEC
                                                                    : VideoDecoder::Auto;
            reader.decoding.allow_cpu_fallback = options.decoder != "nvdec";
            reader.decoding.causal_replay = false;
            reader.decoding.sequence_fps = options.target_fps;
            reader.decoding.color = options.color;
            reader.decoding.resolved_colors = std::make_shared<const io::video::VideoStreamColorTable>(
                io::video::buildVideoStreamColorTable(metadata.stream_hdr_formats, options.color));
            reader.decoding.color_matrix = options.color_matrix == "bt709" ? VideoColorMatrix::BT709
                                           : options.color_matrix == "bt601"
                                               ? VideoColorMatrix::BT601
                                               : VideoColorMatrix::SoftwareDefault;

            configureRecordingRigInputs(reader, metadata, options.video);
            const auto& tracks = metadata.report.at("video_tracks");
            const auto duration = std::min(tracks.at(0).at("duration_seconds").get<double>(),
                                           tracks.at(1).at("duration_seconds").get<double>());
            if (!std::isfinite(duration) || duration <= 0.0)
                throw std::runtime_error("Cannot determine duration for dual-fisheye self-calibration");

            RigVideo video(reader, stop);
            if (options.start_timestamp > 0.0)
                video.seek(options.start_timestamp);

            TensorSift extractor;

            const double avail_span = std::max(1.0, duration - options.start_timestamp);
            // For image sequences, step frame-by-frame and let visual displacement skip static frames,
            // since pre-extracted sequences may already be subsampled (e.g. 2-10 fps).
            // Sample ~130 active frames for image sequences so full front-to-back temporal crossover
            // and turns strongly constrain both lenses' intrinsics and R_10.
            const double base_step = is_image_sequence ? 0.0 : std::clamp(avail_span / 360.0, 0.04, 0.12);
            const size_t target_active = optimize_intrinsics ? 130 : 72;
            const size_t max_decoded = optimize_intrinsics ? 460 : 280;

            double next_time = options.start_timestamp;
            RigVideoFrame frame;
            SampledLensData prev_kept_cam0;
            bool has_prev_kept = false;
            Clock::time_point last_progress_emit{};

            while (out.pairs.size() < target_active && out.total_decoded < max_decoded) {
                if (stop.stop_requested())
                    throw std::runtime_error("Self-calibration cancelled");
                if (!video.next(frame, next_time))
                    break;
                ++out.total_decoded;
                next_time = is_image_sequence ? (frame.timestamp + 1e-6) : (frame.timestamp + base_step - 0.001);

                if (out.processing_width == 0) {
                    out.processing_width = int(frame.cameras[0].rgb.shape()[1]);
                    out.processing_height = int(frame.cameras[0].rgb.shape()[0]);
                    for (unsigned s = 0; s < 2; ++s) {
                        out.first_rgb[s] = frame.cameras[s].rgb.cpu().contiguous();
                        if (frame.cameras[s].mask.is_valid())
                            out.first_mask[s] = frame.cameras[s].mask;
                    }
                }

                if (progress_cb) {
                    const auto now = Clock::now();
                    const bool first_emit = (last_progress_emit == Clock::time_point{});
                    if (first_emit ||
                        std::chrono::duration<double>(now - last_progress_emit).count() >= 0.16) {
                        last_progress_emit = now;
                        const double pair_frac = std::min(1.0, double(out.pairs.size()) / double(std::max<size_t>(1, target_active)));
                        const double dec_frac = std::min(1.0, double(out.total_decoded) / double(std::max<size_t>(1, max_decoded)));
                        const double frac = std::max(pair_frac, dec_frac * 0.85);
                        SelfCalibProgress p{};
                        p.state = "Calibrating rig";
                        p.message = "Sampling calibration frames (" + std::to_string(out.pairs.size()) + "/" +
                                    std::to_string(target_active) + " active pairs)";
                        p.progress = 0.08 + 0.30 * frac;
                        if (frame.cameras[0].preview_rgb.is_valid())
                            p.preview_left = frame.cameras[0].preview_rgb;
                        if (frame.cameras[1].preview_rgb.is_valid())
                            p.preview_right = frame.cameras[1].preview_rgb;
                        progress_cb(p);
                    }
                }

                std::array<const core::Tensor*, 2> images = {&frame.cameras[0].rgb, &frame.cameras[1].rgb};
                std::array<std::vector<Keypoint>, 2> kps;
                std::array<DescriptorMatrix, 2> descs;
                extractor.extractPair(images, kps, descs, true, nullptr);

                SampledPair sp;
                sp.pair_index = frame.pair_index;
                sp.timestamp = frame.timestamp;

                for (unsigned s = 0; s < 2; ++s) {
                    const uint64_t source_frame =
                        frame.reader_source_frame_index
                            ? clock.start_frame + *frame.reader_source_frame_index
                            : clock.at(frame.timestamp);
                    const auto raw_mask =
                        options.capture_masks
                            ? options.capture_masks->composeNativeValidMask(
                                  s, source_frame, out.processing_width, out.processing_height,
                                  frame.cameras[s].mask)
                            : frame.cameras[s].mask;
                    const uint8_t* mask_ptr = nullptr;
                    int mw = 0, mh = 0;
                    if (raw_mask.is_valid() && raw_mask.device() == core::Device::CPU &&
                        raw_mask.dtype() == core::DataType::UInt8 && raw_mask.ndim() == 2 &&
                        raw_mask.shape()[0] > 0 && raw_mask.shape()[1] > 0) {
                        mask_ptr = raw_mask.ptr<uint8_t>();
                        mh = int(raw_mask.shape()[0]);
                        mw = int(raw_mask.shape()[1]);
                    }

                    const auto& preview = frame.cameras[s].preview_rgb;
                    const bool have_preview = preview.is_valid() && preview.device() == core::Device::CPU &&
                                              preview.ndim() == 3 && preview.shape()[2] == 3 &&
                                              preview.dtype() == core::DataType::UInt8;
                    const int pw = have_preview ? int(preview.shape()[1]) : 0;
                    const int ph = have_preview ? int(preview.shape()[0]) : 0;
                    const uint8_t* pptr = have_preview ? preview.ptr<uint8_t>() : nullptr;

                    std::vector<size_t> kept_idx;
                    kept_idx.reserve(kps[s].size());
                    for (size_t i = 0; i < kps[s].size(); ++i) {
                        const auto& kp = kps[s][i];
                        if (mask_ptr) {
                            const int mx = int(std::lround((kp.pt.x + 0.5) * double(mw) / double(out.processing_width) - 0.5));
                            const int my = int(std::lround((kp.pt.y + 0.5) * double(mh) / double(out.processing_height) - 0.5));
                            if (!maskSquareClear(mask_ptr, mw, mh, mx, my, 7))
                                continue;
                        }
                        kept_idx.push_back(i);
                    }

                    auto& dst = sp.lenses[s];
                    dst.keypoints.reserve(kept_idx.size());
                    dst.colors.reserve(kept_idx.size());
                    std::vector<uint8_t> kept_bytes(kept_idx.size() * kRootSiftDim);
                    for (size_t r = 0; r < kept_idx.size(); ++r) {
                        const size_t src_i = kept_idx[r];
                        dst.keypoints.push_back(kps[s][src_i]);
                        const uint8_t* row = descs[s].uint8Row(src_i);
                        std::copy_n(row, kRootSiftDim, kept_bytes.data() + r * kRootSiftDim);
                        std::array<float, 3> col{0.7f, 0.7f, 0.7f};
                        if (have_preview) {
                            const int px = std::clamp(int(kps[s][src_i].pt.x * pw / out.processing_width), 0, pw - 1);
                            const int py = std::clamp(int(kps[s][src_i].pt.y * ph / out.processing_height), 0, ph - 1);
                            const uint8_t* rgb = pptr + 3 * (py * pw + px);
                            col = {rgb[0] / 255.f, rgb[1] / 255.f, rgb[2] / 255.f};
                        }
                        dst.colors.push_back(col);
                    }
                    dst.descriptors.setQuantizedOnly(kept_idx.size(), std::move(kept_bytes));
                }

                // Skip near-static frames so every calibration frame contributes parallax.
                if (has_prev_kept && prev_kept_cam0.descriptors.rows >= 80 && sp.lenses[0].descriptors.rows >= 80) {
                    SiftMatchConfig cfg;
                    cfg.max_ratio = 0.80f;
                    cfg.max_distance = 0.65f;
                    cfg.cross_check = true;
                    const auto matches = matchSiftGpu(prev_kept_cam0.descriptors, sp.lenses[0].descriptors, cfg);
                    if (matches.size() >= 30) {
                        std::vector<double> disp;
                        disp.reserve(matches.size());
                        for (const auto& [i0, i1] : matches) {
                            const double dx = sp.lenses[0].keypoints[i1].pt.x - prev_kept_cam0.keypoints[i0].pt.x;
                            const double dy = sp.lenses[0].keypoints[i1].pt.y - prev_kept_cam0.keypoints[i0].pt.y;
                            disp.push_back(std::hypot(dx, dy));
                        }
                        const double med_disp = quantileValue(std::move(disp), 0.5);
                        if (med_disp < 7.0 && out.total_decoded + (target_active - out.pairs.size()) < max_decoded)
                            continue;
                    }
                }

                prev_kept_cam0 = sp.lenses[0];
                has_prev_kept = true;
                out.pairs.push_back(std::move(sp));
            }
            return out;
        }

        // Stage 0.5 (Mode A): Fast 2D (f, k1) 5-point Essential matrix RANSAC grid search over
        // 4 sequential cam0 pairs. Recovers unknown circular-fisheye focal length and primary
        // radial distortion (equisolid, equidistant, stereographic, or general KB) in ~100 ms.
        std::vector<std::pair<double, double>> estimateCoarseFisheyePriors(
            const SampledWindow& window,
            const rig::RigFrontendCamera& base_cam0,
            const CircularDiskPrior& disk0) {
            std::vector<std::pair<double, double>> result;
            const double r_nat = disk0.valid ? (disk0.radius / base_cam0.image.scale_x)
                                             : 0.48 * double(std::min(base_cam0.calibration.width, base_cam0.calibration.height));
            if (window.pairs.size() < 8 || !(r_nat > 30.0))
                return {{r_nat / 1.72, 0.0}};

            // Pick 4 well-separated pairs with moderate stride (2 active frames apart -> high overlap & parallax).
            const size_t n = window.pairs.size();
            const size_t delta = std::min<size_t>(2, std::max<size_t>(1, n / 20));
            std::vector<std::pair<size_t, size_t>> pair_indices;
            for (size_t k = 0; k < 4; ++k) {
                const size_t i0 = (k * (n - delta - 1)) / 4;
                const size_t i1 = std::min(n - 1, i0 + delta);
                if (i1 > i0)
                    pair_indices.emplace_back(i0, i1);
            }

            std::vector<DescriptorBatchItem> items;
            std::vector<DescriptorBatchPair> bpairs;
            for (const auto& [i0, i1] : pair_indices) {
                const uint32_t a = uint32_t(items.size());
                items.push_back({window.pairs[i0].lenses[0].descriptors.uint8Bytes(),
                                 uint32_t(window.pairs[i0].lenses[0].descriptors.rows)});
                const uint32_t b = uint32_t(items.size());
                items.push_back({window.pairs[i1].lenses[0].descriptors.uint8Bytes(),
                                 uint32_t(window.pairs[i1].lenses[0].descriptors.rows)});
                bpairs.push_back({a, b});
            }
            SiftMatchConfig cfg;
            cfg.max_ratio = 0.78f;
            cfg.max_distance = 0.65f;
            cfg.cross_check = true;
            const auto all_matches = matchSiftGpuBatch(items, bpairs, cfg);

            struct PairPixels {
                std::vector<Eigen::Vector2d> p1, p2;
            };
            std::vector<PairPixels> pairs_px;
            for (size_t pi = 0; pi < pair_indices.size(); ++pi) {
                const auto& [i0, i1] = pair_indices[pi];
                const auto& l0 = window.pairs[i0].lenses[0];
                const auto& l1 = window.pairs[i1].lenses[0];
                PairPixels pp;
                for (const auto& [k0, k1] : all_matches[pi]) {
                    pp.p1.emplace_back(l0.keypoints[k0].pt.x, l0.keypoints[k0].pt.y);
                    pp.p2.emplace_back(l1.keypoints[k1].pt.x, l1.keypoints[k1].pt.y);
                }
                if (pp.p1.size() >= 30)
                    pairs_px.push_back(std::move(pp));
            }
            if (pairs_px.empty())
                return {{r_nat / 1.72, 0.0}};

            // Deterministic xorshift64 for reproducible RANSAC sampling.
            auto next_rand = [](uint64_t& s) -> uint64_t {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                return s;
            };

            struct CandidateScore {
                double f = 0.0;
                double k1 = 0.0;
                size_t inliers = 0;
                double err_sum = 0.0;
            };
            std::vector<CandidateScore> scored;
            // A back-to-back 360-degree dual-fisheye lens must reach at least 90 deg within its disk;
            // with k1 = 0 that requires R / f >= pi / 2. Sweep finely across physically valid ratios.
            std::vector<double> ratios;
            for (double ratio = std::numbers::pi / 2.0; ratio <= 2.30; ratio *= 1.03)
                ratios.push_back(ratio);
            // Keep k1 = 0 during Stage 0.5 coarse focal search so (f, k1) cannot trade off via
            // angular threshold scaling; joint BA optimizes (fx, fy, cx, cy, k1..k4) exactly afterwards.
            constexpr std::array<double, 1> kK1Vals = {0.0};

            for (const double ratio : ratios) {
                const double f = r_nat / ratio;
                // Pixel-normalized angular Sampson threshold (~2.5 px at focal length f in processing pixels)
                // so larger focal lengths never receive an unfair looser pixel tolerance.
                const double f_proc = f * base_cam0.image.scale_x;
                const double sampson_thresh = 2.5 / std::max(150.0, f_proc);
                const double sampson_thresh_sq = sampson_thresh * sampson_thresh;
                for (const double k1 : kK1Vals) {
                    auto trial = base_cam0;
                    trial.calibration.camera_matrix(0, 0) = f;
                    trial.calibration.camera_matrix(1, 1) = f;
                    trial.calibration.theta_polynomial = {k1, 0.0, 0.0, 0.0};
                    trial.calibration.theta_max =
                        computeMonotonicThetaMax4(trial.calibration.theta_polynomial, (r_nat + 12.0) / f, 2.02);

                    size_t total_inliers = 0;
                    double total_err = 0.0;
                    for (size_t pi = 0; pi < pairs_px.size(); ++pi) {
                        const auto& pp = pairs_px[pi];
                        std::vector<Eigen::Vector3d> b1, b2;
                        b1.reserve(pp.p1.size());
                        b2.reserve(pp.p2.size());
                        for (size_t i = 0; i < pp.p1.size(); ++i) {
                            const auto u1 = rig::unproject(trial.calibration, pp.p1[i], trial.image, trial.inverse_branch);
                            const auto u2 = rig::unproject(trial.calibration, pp.p2[i], trial.image, trial.inverse_branch);
                            if (u1 && u2) {
                                b1.push_back(*u1);
                                b2.push_back(*u2);
                            }
                        }
                        if (b1.size() < 20)
                            continue;
                        uint64_t rng = 0x5EED1234ULL ^ (uint64_t(pi) * 0x9e3779b97f4a7c15ULL);
                        size_t best_pair_inliers = 0;
                        double best_pair_err = 1e9;
                        for (int it = 0; it < 45; ++it) {
                            std::array<size_t, 5> idx{};
                            for (int m = 0; m < 5; ++m) {
                                size_t cand_i = 0;
                                bool dup = true;
                                for (int tries = 0; tries < 16 && dup; ++tries) {
                                    cand_i = size_t(next_rand(rng) % b1.size());
                                    dup = false;
                                    for (int j = 0; j < m; ++j)
                                        if (idx[j] == cand_i)
                                            dup = true;
                                }
                                idx[m] = cand_i;
                            }
                            std::array<Eigen::Vector3d, 5> s1, s2;
                            for (int m = 0; m < 5; ++m) {
                                s1[m] = b1[idx[m]];
                                s2[m] = b2[idx[m]];
                            }
                            const auto essentials = engine::solveEssential5Point(s1, s2);
                            for (const auto& E : essentials) {
                                size_t cnt = 0;
                                double esum = 0.0;
                                for (size_t i = 0; i < b1.size(); ++i) {
                                    const Eigen::Vector3d Eb1 = E * b1[i];
                                    const Eigen::Vector3d Etb2 = E.transpose() * b2[i];
                                    const double num = b2[i].dot(Eb1);
                                    const double den = Eb1.squaredNorm() + Etb2.squaredNorm();
                                    const double err2 = (den > 1e-12) ? (num * num / (0.5 * den)) : 1.0;
                                    if (err2 < sampson_thresh_sq) {
                                        ++cnt;
                                        esum += err2 * f_proc * f_proc;
                                    }
                                }
                                if (cnt > best_pair_inliers || (cnt == best_pair_inliers && esum < best_pair_err)) {
                                    best_pair_inliers = cnt;
                                    best_pair_err = esum;
                                }
                            }
                        }
                        total_inliers += best_pair_inliers;
                        total_err += best_pair_err;
                    }
                    scored.push_back({f, k1, total_inliers, total_err});
                }
            }

            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                if (a.inliers != b.inliers)
                    return a.inliers > b.inliers;
                return a.err_sum < b.err_sum;
            });
            for (size_t i = 0; i < std::min<size_t>(4, scored.size()); ++i)
                result.emplace_back(scored[i].f, scored[i].k1);
            if (!scored.empty()) {
                LOG_DEBUG("Stage 0.5 coarse circular-fisheye prior: f={:.1f} px (R/f={:.2f}), k1={:.3f}, 5pt_inliers={}",
                          scored[0].f, r_nat / scored[0].f, scored[0].k1, scored[0].inliers);
            }
            return result;
        }

        // Run a temporary monocular SlamEngine on lens 0 over pre-extracted SampledWindow features.
        struct MonoCam0Map {
            bool success = false;
            std::vector<int> tracked_pair_indices;      // indices into window.pairs
            std::vector<engine::SE3> poses_0w;          // aligned with tracked_pair_indices
            std::vector<Eigen::Vector3d> points_w;      // 3D landmarks
            DescriptorMatrix point_descriptors;         // 1 row per landmark
            std::vector<SelfCalibObservation> cam0_obs; // pose_index indexes tracked_pair_indices
            // Maps (tracked_pose_idx, raw_kp_idx) -> point_index for simultaneous & multi-KF linkage.
            std::unordered_map<uint64_t, int> kp_to_point;
            std::vector<int> kf_pose_indices;
            size_t keyframe_count = 0;
        };

        MonoCam0Map runCam0MonocularBootstrap(const SampledWindow& window,
                                              const rig::RigFrontendCamera& cam0_model,
                                              std::stop_token stop,
                                              double max_radius_px = 0.0,
                                              const Eigen::Vector2d& disk_center_px = Eigen::Vector2d::Zero()) {
            MonoCam0Map result;
            rig::RigFrontendOptions rig_opts;
            rig_opts.processing_width_per_camera = window.processing_width;
            rig_opts.processing_height_per_camera = window.processing_height;
            rig_opts.single_lens = 0;
            rig_opts.cameras[0] = cam0_model;
            rig_opts.cameras[0].R_sr = Eigen::Matrix3d::Identity();
            rig_opts.cameras[0].t_sr = Eigen::Vector3d::Zero();
            rig_opts.cameras[1] = rig_opts.cameras[0];
            rig_opts.cameras[1].video_stream_index = cam0_model.video_stream_index + 1;

            const auto cam_model = engine::CameraModel::fromRig(rig_opts);
            engine::EngineConfig cfg;
            cfg.enable_loop_closure = false;
            cfg.deterministic_ordered_mapping = true;
            cfg.final_global_ba_budget_seconds = 3.0;
            cfg.max_local_ba_keyframes = 18;
            cfg.quiet_logs = true;
            engine::SlamEngine slam(cam_model, cfg, stop);

            std::unordered_map<uint64_t, int> frame_id_to_pair_idx;
            for (size_t i = 0; i < window.pairs.size(); ++i) {
                if (stop.stop_requested())
                    throw std::runtime_error("Self-calibration cancelled");
                const auto& sp = window.pairs[i];
                const auto& lens0 = sp.lenses[0];
                engine::FrameData fdata;
                fdata.frame_id = i;
                fdata.timestamp = sp.timestamp;
                fdata.observations.reserve(lens0.keypoints.size());
                fdata.descriptors.reserve(lens0.keypoints.size() * kRootSiftDim);

                for (size_t k = 0; k < lens0.keypoints.size(); ++k) {
                    const auto& kp = lens0.keypoints[k];
                    const Eigen::Vector2d px(kp.pt.x, kp.pt.y);
                    if (max_radius_px > 0.0 && (px - disk_center_px).norm() > max_radius_px)
                        continue;
                    const auto bearing = cam_model.unprojectSensor(0, px);
                    if (!bearing)
                        continue;
                    engine::Observation obs;
                    obs.pixel = px;
                    obs.bearing_sensor = *bearing;
                    obs.rig_origin = Eigen::Vector3d::Zero();
                    obs.rig_dir = *bearing;
                    obs.octave = kp.octave;
                    obs.sigma_px = sigmaForOctave(kp.octave);
                    obs.angle_deg = kp.angle;
                    obs.sensor = 0;
                    obs.physical_group = kp.class_id >= 0 ? uint32_t(kp.class_id) : uint32_t(k);
                    obs.raw_index = uint32_t(k);
                    obs.color = lens0.colors[k];
                    fdata.observations.push_back(obs);
                    const uint8_t* row = lens0.descriptors.uint8Row(k);
                    fdata.descriptors.insert(fdata.descriptors.end(), row, row + kRootSiftDim);
                }
                fdata.grids[0].build(fdata.observations, 0, window.processing_width, window.processing_height);
                frame_id_to_pair_idx[fdata.frame_id] = int(i);
                (void)slam.processFrame(fdata);
                // Keep the monocular bootstrap window long enough (~40 KFs, >= 95 active frames)
                // for buildings/walls on both sides to cross fully from cam0 into cam1 so R_10 and
                // both lenses' intrinsics are jointly over-constrained across the entire FOV.
                if (i >= 96) {
                    std::lock_guard lock(slam.map().mutex);
                    if (slam.map().numKeyframes() >= 42 && slam.map().numLandmarks() >= 2000)
                        break;
                }
            }
            (void)slam.finish();

            const auto& map = slam.map();
            std::lock_guard lock(map.mutex);

            // Map every tracked trajectory frame to a compact pose index.
            std::unordered_map<uint64_t, int> pair_idx_to_pose_idx;
            std::unordered_map<uint32_t, int> kf_id_to_pose_idx;
            for (const auto& tr : map.trajectory) {
                const auto it = frame_id_to_pair_idx.find(tr.frame_id);
                if (it == frame_id_to_pair_idx.end())
                    continue;
                const auto pose = map.resolvePose(tr);
                if (!pose.finite())
                    continue;
                const int pidx = int(result.tracked_pair_indices.size());
                result.tracked_pair_indices.push_back(it->second);
                result.poses_0w.push_back(pose);
                pair_idx_to_pose_idx[uint64_t(it->second)] = pidx;
            }
            for (const uint32_t kf_id : map.keyframe_order) {
                const auto kf = map.getKeyframe(kf_id);
                if (!kf || kf->erased)
                    continue;
                ++result.keyframe_count;
                const auto fit = frame_id_to_pair_idx.find(kf->frame_id);
                if (fit == frame_id_to_pair_idx.end())
                    continue;
                auto pit = pair_idx_to_pose_idx.find(uint64_t(fit->second));
                if (pit == pair_idx_to_pose_idx.end()) {
                    const int pidx = int(result.tracked_pair_indices.size());
                    result.tracked_pair_indices.push_back(fit->second);
                    result.poses_0w.push_back(kf->pose_cw);
                    pair_idx_to_pose_idx[uint64_t(fit->second)] = pidx;
                    kf_id_to_pose_idx[kf_id] = pidx;
                } else {
                    result.poses_0w[pit->second] = kf->pose_cw;
                    kf_id_to_pose_idx[kf_id] = pit->second;
                }
                result.kf_pose_indices.push_back(kf_id_to_pose_idx[kf_id]);
            }

            if (result.tracked_pair_indices.size() < 10 || result.keyframe_count < 4)
                return result;

            // Collect surviving 3D landmarks with >= 2 keyframe observations.
            std::unordered_map<uint32_t, int> lm_id_to_idx;
            std::vector<uint8_t> desc_buf;
            for (const auto& [lm_id, lm] : map.landmarks) {
                if (!lm || lm->erased || !lm->position.allFinite() || lm->observations.size() < 2)
                    continue;
                const int pt_idx = int(result.points_w.size());
                size_t valid_obs = 0;
                for (const auto& [kf_id, obs_idx] : lm->observations) {
                    const auto kpit = kf_id_to_pose_idx.find(kf_id);
                    const auto kf = map.getKeyframe(kf_id);
                    if (kpit == kf_id_to_pose_idx.end() || !kf || obs_idx >= kf->observations.size())
                        continue;
                    const auto& obs = kf->observations[obs_idx];
                    result.cam0_obs.push_back({kpit->second, pt_idx, 0, obs.pixel, 1.0});
                    const uint64_t kp_key = (uint64_t(uint32_t(kpit->second)) << 32) | uint64_t(obs.raw_index);
                    result.kp_to_point.emplace(kp_key, pt_idx);
                    ++valid_obs;
                }
                if (valid_obs < 2) {
                    while (!result.cam0_obs.empty() && result.cam0_obs.back().point_index == pt_idx)
                        result.cam0_obs.pop_back();
                    continue;
                }
                lm_id_to_idx[lm_id] = pt_idx;
                result.points_w.push_back(lm->position);
                desc_buf.insert(desc_buf.end(), lm->descriptor.begin(), lm->descriptor.end());
            }

            result.point_descriptors.setQuantizedOnly(result.points_w.size(), std::move(desc_buf));
            result.success = result.points_w.size() >= 120 && result.cam0_obs.size() >= 400;
            return result;
        }

        // Evaluate a single (cam0, cam1) hypothesis: mono cam0 map -> cam0 intrinsic polish (Mode A)
        // -> cross-lens cam1 localization + consensus (R_10, t_10) -> cam1-only triangulation -> 2-round joint BA.
        struct AssignmentEval {
            bool success = false;
            std::string failure_reason;
            rig::RigFrontendOptions cameras;
            RigSelfCalibrationReport report;
            double score = std::numeric_limits<double>::infinity();
        };

        AssignmentEval runCalibrationPipelineForAssignment(
            const SampledWindow& window,
            const std::array<rig::RigFrontendCamera, 2>& init_cameras,
            const std::array<CircularDiskPrior, 2>& disks,
            const std::vector<engine::SE3>& extra_extrinsic_candidates,
            bool optimize_intrinsics,
            const std::string& mode_name,
            int assignment_id,
            std::stop_token stop,
            const SelfCalibProgressCallback& progress_cb = {}) {
            AssignmentEval eval;
            eval.report.mode = mode_name;
            eval.report.sampled_pairs = window.total_decoded;
            eval.report.active_pairs = window.pairs.size();
            eval.report.selected_stream_assignment = assignment_id;
            const auto emit_stage = [&](const std::string& msg, double progress) {
                if (progress_cb) {
                    progress_cb(SelfCalibProgress{
                        .state = "Calibrating rig",
                        .message = msg,
                        .progress = progress,
                    });
                }
            };

            // Step 1: Monocular cam0 map (in Mode A, first run Stage 0.5 coarse (f, k1) 5-point search,
            // and allow an inner-78%-disk fallback if higher-order rim distortion blocks initial 2-view init).
            std::array<rig::RigFrontendCamera, 2> working_cams = init_cameras;
            working_cams[0].R_sr = Eigen::Matrix3d::Identity();
            working_cams[0].t_sr = Eigen::Vector3d::Zero();

            MonoCam0Map mono;
            const Eigen::Vector2d disk0_center(disks[0].valid ? disks[0].cx : 0.5 * double(window.processing_width - 1),
                                               disks[0].valid ? disks[0].cy : 0.5 * double(window.processing_height - 1));
            const double disk0_radius = disks[0].valid ? disks[0].radius : 0.48 * double(std::min(window.processing_width, window.processing_height));

            std::string mono_diag;
            if (optimize_intrinsics) {
                emit_stage("Estimating coarse fisheye lens prior", 0.44);
                const auto coarse_priors = estimateCoarseFisheyePriors(window, init_cameras[0], disks[0]);
                emit_stage("Building initial calibration map", 0.52);
                const std::array<double, 2> radius_caps = {0.0, 0.78 * disk0_radius};
                for (const double r_cap : radius_caps) {
                    for (const auto& [f_cand, k1_cand] : coarse_priors) {
                        if (stop.stop_requested())
                            throw std::runtime_error("Self-calibration cancelled");
                        auto trial_cam0 = init_cameras[0];
                        trial_cam0.calibration.camera_matrix(0, 0) = f_cand;
                        trial_cam0.calibration.camera_matrix(1, 1) = f_cand;
                        trial_cam0.calibration.theta_polynomial = {k1_cand, 0.0, 0.0, 0.0};
                        const double r_nat = disks[0].valid ? (disks[0].radius / trial_cam0.image.scale_x)
                                                            : 0.48 * double(trial_cam0.calibration.width);
                        trial_cam0.calibration.theta_max =
                            computeMonotonicThetaMax4(trial_cam0.calibration.theta_polynomial, (r_nat + 12.0) / f_cand, 2.02);
                        mono = runCam0MonocularBootstrap(window, trial_cam0, stop, r_cap, disk0_center);
                        if (!mono_diag.empty())
                            mono_diag += "; ";
                        mono_diag += "r=" + std::to_string(int(r_cap)) + " f=" + std::to_string(int(f_cand)) +
                                     " k1=" + std::to_string(k1_cand).substr(0, 6) +
                                     "->tr=" + std::to_string(mono.tracked_pair_indices.size()) +
                                     "/kf=" + std::to_string(mono.keyframe_count) +
                                     "/pt=" + std::to_string(mono.points_w.size());
                        if (mono.success) {
                            working_cams[0] = trial_cam0;
                            // If inner-cone bootstrap succeeded, polish cam0 intrinsics on inner cone first
                            // and then re-run full-disk cam0 bootstrap for full-FOV coverage!
                            if (r_cap > 0.0) {
                                SelfCalibProblem inner_prob;
                                inner_prob.cameras = working_cams;
                                inner_prob.poses_rw = mono.poses_0w;
                                inner_prob.points_w = mono.points_w;
                                inner_prob.observations = mono.cam0_obs;
                                SelfCalibBaOptions inner_ba;
                                inner_ba.optimize_intrinsics = true;
                                inner_ba.optimize_k3_k4 = false;
                                inner_ba.optimize_extrinsics = false;
                                inner_ba.optimize_poses = true;
                                inner_ba.optimize_points = true;
                                inner_ba.max_iterations = 25;
                                inner_ba.huber_delta_px = 3.0;
                                (void)optimizeRigSelfCalibrationBA(inner_prob, inner_ba);
                                auto full_cam0 = inner_prob.cameras[0];
                                const double fmin = std::min(full_cam0.calibration.camera_matrix(0, 0),
                                                             full_cam0.calibration.camera_matrix(1, 1));
                                full_cam0.calibration.theta_max = computeMonotonicThetaMax4(
                                    full_cam0.calibration.theta_polynomial, (r_nat + 12.0) / fmin, 2.02);
                                auto full_mono = runCam0MonocularBootstrap(window, full_cam0, stop, 0.0, disk0_center);
                                if (full_mono.success) {
                                    mono = std::move(full_mono);
                                    working_cams[0] = full_cam0;
                                } else {
                                    working_cams[0] = full_cam0;
                                }
                            }
                            break;
                        }
                    }
                    if (mono.success)
                        break;
                }
            } else {
                mono = runCam0MonocularBootstrap(window, init_cameras[0], stop);
                if (mono.success)
                    working_cams[0] = init_cameras[0];
            }
            if (!mono.success) {
                eval.failure_reason = "Monocular cam0 bootstrap failed (pairs=" + std::to_string(window.pairs.size()) +
                                      ", disk0=(" + std::to_string(int(disks[0].cx)) + "," + std::to_string(int(disks[0].cy)) +
                                      ",r=" + std::to_string(int(disks[0].radius)) + "); " + mono_diag + ")";
                return eval;
            }
            eval.report.cam0_keyframes = mono.keyframe_count;
            eval.report.cam0_landmarks = mono.points_w.size();

            // Step 2 (Mode A): Polish cam0 intrinsics + poses + landmarks before matching cam1,
            // and transfer cam0's polished focal + distortion prior to twin lens cam1.
            SelfCalibProblem problem;
            problem.cameras = working_cams;
            problem.poses_rw = mono.poses_0w;
            problem.points_w = mono.points_w;
            problem.observations = mono.cam0_obs;

            if (optimize_intrinsics) {
                emit_stage("Polishing primary lens intrinsics", 0.64);
                // Keep k3=k4=0 and apply observation-scaled intrinsic regularization during monocular-only
                // polish so single-camera forward motion cannot trade off focal length against distortion
                // before cam1 locks the full 360-degree geometry.
                SelfCalibBaOptions cam0_ba;
                cam0_ba.optimize_intrinsics = true;
                cam0_ba.optimize_k3_k4 = false;
                cam0_ba.optimize_extrinsics = false;
                cam0_ba.optimize_poses = true;
                cam0_ba.optimize_points = true;
                cam0_ba.max_iterations = 20;
                cam0_ba.huber_delta_px = 3.0;
                cam0_ba.use_intrinsic_regularization = true;
                cam0_ba.use_principal_point_prior = true;
                cam0_ba.principal_point_prior_sigma_px = 8.0;
                cam0_ba.use_sphere_coverage_prior = true;
                cam0_ba.coverage_sigma_px = 1.0;
                for (unsigned s = 0; s < 2; ++s) {
                    const double cx_d = disks[s].valid ? (disks[s].cx / problem.cameras[s].image.scale_x)
                                                       : 0.5 * double(problem.cameras[s].calibration.width - 1);
                    const double cy_d = disks[s].valid ? (disks[s].cy / problem.cameras[s].image.scale_y)
                                                       : 0.5 * double(problem.cameras[s].calibration.height - 1);
                    const double r_nat = disks[s].valid ? (disks[s].radius / problem.cameras[s].image.scale_x)
                                                        : 0.48 * double(problem.cameras[s].calibration.width);
                    cam0_ba.principal_point_prior[s] = Eigen::Vector2d(cx_d, cy_d);
                    cam0_ba.coverage_disk_radius_px[s] = r_nat + 2.0;
                }
                (void)optimizeRigSelfCalibrationBA(problem, cam0_ba);

                std::vector<SelfCalibObservation> clean_obs;
                clean_obs.reserve(problem.observations.size());
                std::vector<int> pt_obs(problem.points_w.size(), 0);
                for (const auto& obs : problem.observations) {
                    const Eigen::Vector3d p_s = problem.poses_rw[obs.pose_index] * problem.points_w[obs.point_index];
                    Eigen::Vector2d uv;
                    if (projectPixelOnly(problem.cameras[0], p_s, uv) && (uv - obs.pixel).squaredNorm() <= 3.5 * 3.5) {
                        clean_obs.push_back(obs);
                        ++pt_obs[obs.point_index];
                    }
                }
                std::vector<SelfCalibObservation> kept_obs;
                kept_obs.reserve(clean_obs.size());
                for (const auto& obs : clean_obs) {
                    if (pt_obs[obs.point_index] >= 2)
                        kept_obs.push_back(obs);
                }
                if (kept_obs.size() >= 100) {
                    problem.observations = std::move(kept_obs);
                    cam0_ba.max_iterations = 20;
                    cam0_ba.huber_delta_px = 2.0;
                    (void)optimizeRigSelfCalibrationBA(problem, cam0_ba);
                }

                // Recompute monotonic theta_max for cam0 and copy twin-lens focal + radial prior to cam1.
                const double f0_min = std::min(problem.cameras[0].calibration.camera_matrix(0, 0),
                                               problem.cameras[0].calibration.camera_matrix(1, 1));
                const double r0_nat = disks[0].valid ? (disks[0].radius / problem.cameras[0].image.scale_x)
                                                     : 0.48 * problem.cameras[0].calibration.width;
                problem.cameras[0].calibration.theta_max = computeMonotonicThetaMax4(
                    problem.cameras[0].calibration.theta_polynomial, (r0_nat + 16.0) / f0_min, 2.02);

                problem.cameras[1].calibration.camera_matrix(0, 0) = problem.cameras[0].calibration.camera_matrix(0, 0);
                problem.cameras[1].calibration.camera_matrix(1, 1) = problem.cameras[0].calibration.camera_matrix(1, 1);
                problem.cameras[1].calibration.theta_polynomial = problem.cameras[0].calibration.theta_polynomial;
                const double f1_min = std::min(problem.cameras[1].calibration.camera_matrix(0, 0),
                                               problem.cameras[1].calibration.camera_matrix(1, 1));
                const double r1_nat = disks[1].valid ? (disks[1].radius / problem.cameras[1].image.scale_x)
                                                     : 0.48 * problem.cameras[1].calibration.width;
                problem.cameras[1].calibration.theta_max = computeMonotonicThetaMax4(
                    problem.cameras[1].calibration.theta_polynomial, (r1_nat + 16.0) / f1_min, 2.02);
            }

            // Step 3: Batch-match ALL tracked cam1 frames against BOTH cam0's 3D landmark bank
            // AND individual cam0 keyframes (eliminates Lowe-ratio self-competition and maximizes
            // simultaneous rim + temporal front-to-back crossover matches across viewing angles!).
            const size_t n_poses = mono.tracked_pair_indices.size();
            const size_t n_kfs = mono.kf_pose_indices.size();
            std::vector<DescriptorBatchItem> batch_items;
            batch_items.reserve(1 + n_poses + n_kfs);
            batch_items.push_back({mono.point_descriptors.uint8Bytes(), uint32_t(mono.point_descriptors.rows)});
            for (size_t p = 0; p < n_poses; ++p) {
                const auto& l1 = window.pairs[mono.tracked_pair_indices[p]].lenses[1];
                batch_items.push_back({l1.descriptors.uint8Bytes(), uint32_t(l1.descriptors.rows)});
            }
            for (size_t k = 0; k < n_kfs; ++k) {
                const auto& l0 = window.pairs[mono.tracked_pair_indices[mono.kf_pose_indices[k]]].lenses[0];
                batch_items.push_back({l0.descriptors.uint8Bytes(), uint32_t(l0.descriptors.rows)});
            }
            struct BatchPairMeta {
                int pose_idx = -1;
                int kf_pose_idx = -1; // -1 means landmark bank (item 0)
            };
            std::vector<DescriptorBatchPair> batch_pairs;
            std::vector<BatchPairMeta> batch_meta;
            batch_pairs.reserve(n_poses * (1 + std::min<size_t>(n_kfs, 24)));
            batch_meta.reserve(batch_pairs.capacity());
            for (size_t p = 0; p < n_poses; ++p) {
                batch_pairs.push_back({0u, uint32_t(1 + p)});
                batch_meta.push_back({int(p), -1});
                // Also match cam1[p] against up to 24 cam0 keyframes (uniformly strided if > 24).
                const size_t kf_step = std::max<size_t>(1, (n_kfs + 23) / 24);
                for (size_t k = 0; k < n_kfs; k += kf_step) {
                    batch_pairs.push_back({uint32_t(1 + n_poses + k), uint32_t(1 + p)});
                    batch_meta.push_back({int(p), mono.kf_pose_indices[k]});
                }
            }

            SiftMatchConfig match_cfg;
            match_cfg.max_ratio = 0.80f;
            match_cfg.max_distance = 0.70f;
            match_cfg.cross_check = true;
            const auto batch_matches = matchSiftGpuBatch(batch_items, batch_pairs, match_cfg);

            // Aggregate deduplicated (pt_idx, kp1_idx) correspondences per tracked cam1 frame.
            std::vector<std::vector<std::pair<int, int>>> lm_matches_by_pose(n_poses);
            std::vector<std::unordered_set<uint64_t>> seen_pose_pt(n_poses);
            for (size_t bi = 0; bi < batch_matches.size(); ++bi) {
                const int p = batch_meta[bi].pose_idx;
                const int kf_p = batch_meta[bi].kf_pose_idx;
                for (const auto& [first_idx, kp1_idx] : batch_matches[bi]) {
                    int pt_idx = -1;
                    if (kf_p < 0) {
                        pt_idx = first_idx;
                    } else {
                        const uint64_t kp_key = (uint64_t(uint32_t(kf_p)) << 32) | uint64_t(uint32_t(first_idx));
                        const auto it = mono.kp_to_point.find(kp_key);
                        if (it == mono.kp_to_point.end())
                            continue;
                        pt_idx = it->second;
                    }
                    const uint64_t dedup = (uint64_t(uint32_t(pt_idx)) << 32) | uint64_t(uint32_t(kp1_idx));
                    if (seen_pose_pt[p].insert(dedup).second)
                        lm_matches_by_pose[p].emplace_back(pt_idx, kp1_idx);
                }
            }

            // Build single-lens CameraModel for cam1 P3P localization.
            rig::RigFrontendOptions cam1_only_opts;
            cam1_only_opts.processing_width_per_camera = window.processing_width;
            cam1_only_opts.processing_height_per_camera = window.processing_height;
            cam1_only_opts.single_lens = 0;
            cam1_only_opts.cameras[0] = problem.cameras[1];
            cam1_only_opts.cameras[0].R_sr = Eigen::Matrix3d::Identity();
            cam1_only_opts.cameras[0].t_sr = Eigen::Vector3d::Zero();
            cam1_only_opts.cameras[1] = cam1_only_opts.cameras[0];
            cam1_only_opts.cameras[1].video_stream_index = problem.cameras[1].video_stream_index + 1;
            const auto cam1_model = engine::CameraModel::fromRig(cam1_only_opts);

            // Collect per-frame P3P candidate T_10 = T_1w * T_0w^{-1}.
            struct FrameCorr {
                int pose_idx = -1;
                int point_idx = -1;
                int kp1_idx = -1;
                Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
            };
            std::vector<FrameCorr> all_cam1_corrs;
            std::vector<engine::SE3> t10_candidates = extra_extrinsic_candidates;
            // Also include canonical back-to-back Ry(pi) prior with zero translation as a safety seed.
            {
                engine::SE3 ry_pi;
                ry_pi.R << -1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, -1.0;
                t10_candidates.push_back(ry_pi);
            }

            // Compute trajectory extent to reject physically impossible P3P lens separations
            // (a rigid dual-fisheye body cannot have lenses separated by >20% of the walking path).
            double traj_extent = 0.0;
            for (size_t i = 0; i < problem.poses_rw.size(); ++i) {
                const Eigen::Vector3d ci = problem.poses_rw[i].center();
                for (size_t j = i + 1; j < problem.poses_rw.size(); ++j)
                    traj_extent = std::max(traj_extent, (ci - problem.poses_rw[j].center()).norm());
            }
            const double max_physical_baseline = std::max(0.15, 0.20 * traj_extent);

            const double pnp_thresh = optimize_intrinsics ? 8.0 : 5.0;
            size_t localized_frames = 0;
            std::vector<size_t> pnp_verified;
            for (size_t p = 0; p < n_poses; ++p) {
                if (stop.stop_requested())
                    throw std::runtime_error("Self-calibration cancelled");
                const auto& matches = lm_matches_by_pose[p];
                const auto& l1 = window.pairs[mono.tracked_pair_indices[p]].lenses[1];
                std::vector<engine::PnpObservation> pnp_obs;
                pnp_obs.reserve(matches.size());
                const size_t corr_begin = all_cam1_corrs.size();
                for (const auto& [pt_idx, kp1_idx] : matches) {
                    if (pt_idx < 0 || size_t(pt_idx) >= problem.points_w.size() ||
                        kp1_idx < 0 || size_t(kp1_idx) >= l1.keypoints.size())
                        continue;
                    const Eigen::Vector2d px(l1.keypoints[kp1_idx].pt.x, l1.keypoints[kp1_idx].pt.y);
                    const auto b = cam1_model.unprojectSensor(0, px);
                    if (!b)
                        continue;
                    pnp_obs.push_back({problem.points_w[pt_idx], *b, px, 0, kp1_idx});
                    all_cam1_corrs.push_back({int(p), pt_idx, kp1_idx, px});
                }
                if (pnp_obs.size() < 12)
                    continue;
                const auto pnp = engine::solvePnpRansac(cam1_model, pnp_obs, pnp_thresh, 300,
                                                        0x503350ULL + uint64_t(p) * 1315423911ULL);
                if (pnp.success && pnp.inlier_count >= 12) {
                    ++localized_frames;
                    for (size_t i = 0; i < pnp_obs.size(); ++i) {
                        if (pnp.inliers[i])
                            pnp_verified.push_back(corr_begin + i);
                    }
                    const engine::SE3 T_10 = pnp.pose_cw * problem.poses_rw[p].inverse();
                    if (T_10.finite()) {
                        // Always test the concentric rotation seed; include non-zero baseline seeds
                        // only when factory intrinsics are already fixed (otherwise t absorbs focal bias).
                        t10_candidates.push_back({T_10.R, Eigen::Vector3d::Zero()});
                        if (!optimize_intrinsics && T_10.t.norm() <= max_physical_baseline)
                            t10_candidates.push_back(T_10);
                    }
                }
            }
            eval.report.cam1_localized_frames = localized_frames;

            // Also gather simultaneous rim matches (cam0[p] <-> cam1[p]) that touch existing cam0 landmarks!
            {
                std::vector<DescriptorBatchItem> rim_items;
                std::vector<DescriptorBatchPair> rim_pairs;
                rim_items.reserve(2 * n_poses);
                rim_pairs.reserve(n_poses);
                for (size_t p = 0; p < n_poses; ++p) {
                    const auto& sp = window.pairs[mono.tracked_pair_indices[p]];
                    rim_items.push_back({sp.lenses[0].descriptors.uint8Bytes(), uint32_t(sp.lenses[0].descriptors.rows)});
                    rim_items.push_back({sp.lenses[1].descriptors.uint8Bytes(), uint32_t(sp.lenses[1].descriptors.rows)});
                    rim_pairs.push_back({uint32_t(2 * p), uint32_t(2 * p + 1)});
                }
                SiftMatchConfig rim_cfg;
                rim_cfg.max_ratio = 0.80f;
                rim_cfg.max_distance = 0.68f;
                rim_cfg.cross_check = true;
                const auto rim_matches = matchSiftGpuBatch(rim_items, rim_pairs, rim_cfg);
                std::unordered_set<uint64_t> existing_corr;
                existing_corr.reserve(all_cam1_corrs.size() * 2);
                for (const auto& c : all_cam1_corrs)
                    existing_corr.insert((uint64_t(uint32_t(c.pose_idx)) << 32) | uint64_t(uint32_t(c.point_idx)));
                for (size_t p = 0; p < n_poses; ++p) {
                    const auto& l1 = window.pairs[mono.tracked_pair_indices[p]].lenses[1];
                    for (const auto& [kp0, kp1] : rim_matches[p]) {
                        const uint64_t kp_key = (uint64_t(uint32_t(p)) << 32) | uint64_t(uint32_t(kp0));
                        const auto it = mono.kp_to_point.find(kp_key);
                        if (it == mono.kp_to_point.end())
                            continue;
                        const uint64_t ckey = (uint64_t(uint32_t(p)) << 32) | uint64_t(uint32_t(it->second));
                        if (!existing_corr.insert(ckey).second)
                            continue;
                        const Eigen::Vector2d px(l1.keypoints[kp1].pt.x, l1.keypoints[kp1].pt.y);
                        all_cam1_corrs.push_back({int(p), it->second, kp1, px});
                    }
                }
            }

            if (all_cam1_corrs.size() < 25 || t10_candidates.empty()) {
                eval.failure_reason = "Insufficient cross-lens correspondences between cam0 and cam1";
                return eval;
            }

            // Shared option builder for concentric dual-fisheye joint BA (Step 3 graduated association & Step 5).
            auto build_joint_ba_opts = [&](const Eigen::Matrix3d& R_seed, int max_iters, double huber_px,
                                           bool opt_k3_k4) {
                const Eigen::Matrix3d R_flip_y = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
                const Eigen::Matrix3d R_flip_x = Eigen::DiagonalMatrix<double, 3>(1.0, -1.0, -1.0).toDenseMatrix();
                const double err_y = engine::logSO3(R_seed * R_flip_y.transpose()).norm();
                const double err_x = engine::logSO3(R_seed * R_flip_x.transpose()).norm();
                const Eigen::Matrix3d R_canon = (err_x < err_y) ? R_flip_x : R_flip_y;

                SelfCalibBaOptions opts;
                opts.optimize_intrinsics = optimize_intrinsics;
                opts.optimize_k3_k4 = opt_k3_k4;
                opts.optimize_extrinsics = true;
                opts.fix_extrinsic_translation = true;
                opts.optimize_poses = true;
                opts.optimize_points = true;
                opts.max_iterations = max_iters;
                opts.huber_delta_px = huber_px;
                if (optimize_intrinsics) {
                    opts.use_intrinsic_regularization = true;
                    opts.use_twin_lens_prior =
                        (problem.cameras[0].calibration.width == problem.cameras[1].calibration.width &&
                         problem.cameras[0].calibration.height == problem.cameras[1].calibration.height);
                    opts.use_extrinsic_rot_prior = true;
                    opts.extrinsic_rot_prior_tilt_only = true;
                    opts.extrinsic_rot_prior = R_canon;
                    opts.extrinsic_rot_prior_sigma_rad = 0.008; // ~0.45 deg optical-axis tilt prior (roll free)
                    opts.use_principal_point_prior = true;
                    opts.principal_point_prior_sigma_px = 8.0;
                    opts.use_sphere_coverage_prior = true;
                    opts.coverage_sigma_px = 1.0;
                    for (unsigned s = 0; s < 2; ++s) {
                        const double cx_d = disks[s].valid ? (disks[s].cx / problem.cameras[s].image.scale_x)
                                                           : 0.5 * double(problem.cameras[s].calibration.width - 1);
                        const double cy_d = disks[s].valid ? (disks[s].cy / problem.cameras[s].image.scale_y)
                                                           : 0.5 * double(problem.cameras[s].calibration.height - 1);
                        const double r_nat = disks[s].valid ? (disks[s].radius / problem.cameras[s].image.scale_x)
                                                            : 0.48 * double(problem.cameras[s].calibration.width);
                        opts.principal_point_prior[s] = Eigen::Vector2d(cx_d, cy_d);
                        opts.coverage_disk_radius_px[s] = r_nat + 2.0;
                    }
                }
                return opts;
            };

            // Global cross-frame consensus over all T_10 candidates.
            const double f1_curr = std::min(problem.cameras[1].calibration.camera_matrix(0, 0),
                                            problem.cameras[1].calibration.camera_matrix(1, 1));
            const double consensus_thresh = optimize_intrinsics ? std::max(10.0, 0.05 * f1_curr) : 6.0;
            const double consensus_thresh_sq = consensus_thresh * consensus_thresh;
            int best_cand = -1;
            size_t best_inliers = 0;
            double best_err_sum = std::numeric_limits<double>::infinity();
            const bool score_pnp_only = optimize_intrinsics && pnp_verified.size() >= 25;
            for (size_t ci = 0; ci < t10_candidates.size(); ++ci) {
                const auto& cand = t10_candidates[ci];
                size_t count = 0;
                double err_sum = 0.0;
                const size_t n_eval = score_pnp_only ? pnp_verified.size() : all_cam1_corrs.size();
                for (size_t ei = 0; ei < n_eval; ++ei) {
                    const auto& corr = all_cam1_corrs[score_pnp_only ? pnp_verified[ei] : ei];
                    const Eigen::Vector3d p_rig = problem.poses_rw[corr.pose_idx] * problem.points_w[corr.point_idx];
                    const Eigen::Vector3d p_1 = cand.R * p_rig + cand.t;
                    Eigen::Vector2d uv;
                    if (!projectPixelOnly(problem.cameras[1], p_1, uv))
                        continue;
                    const double e2 = (uv - corr.pixel).squaredNorm();
                    if (e2 <= consensus_thresh_sq) {
                        ++count;
                        err_sum += e2;
                    }
                }
                if (count > best_inliers || (count == best_inliers && err_sum < best_err_sum)) {
                    best_inliers = count;
                    best_err_sum = err_sum;
                    best_cand = int(ci);
                }
            }
            if (best_cand < 0 || best_inliers < 25) {
                eval.failure_reason = "Cross-lens consensus failed (inliers=" + std::to_string(best_inliers) + ")";
                return eval;
            }

            problem.cameras[1].R_sr = engine::orthonormalizeSO3(t10_candidates[best_cand].R);
            problem.cameras[1].t_sr = t10_candidates[best_cand].t;

            if (optimize_intrinsics) {
                // Graduated concentric joint refinement using per-frame PnP-verified crossovers:
                // lets cam0 + cam1 jointly pull focal/distortion out of monocular bias at t = 0
                // BEFORE tightening the pixel re-collection gate.
                problem.cameras[1].t_sr.setZero();
                const auto cam0_obs = problem.observations;
                auto gather = [&](double gate_px) {
                    std::vector<size_t> kept;
                    const double gate_sq = gate_px * gate_px;
                    for (size_t i = 0; i < all_cam1_corrs.size(); ++i) {
                        const auto& c = all_cam1_corrs[i];
                        Eigen::Vector2d uv;
                        const Eigen::Vector3d p_1 =
                            problem.cameras[1].R_sr * (problem.poses_rw[c.pose_idx] * problem.points_w[c.point_idx]);
                        if (projectPixelOnly(problem.cameras[1], p_1, uv) && (uv - c.pixel).squaredNorm() <= gate_sq)
                            kept.push_back(i);
                    }
                    return kept;
                };
                std::vector<size_t> cross = !pnp_verified.empty() ? pnp_verified : gather(consensus_thresh);
                auto assoc = build_joint_ba_opts(problem.cameras[1].R_sr, 6, 12.0, false);
                for (const double gate_px : {24.0, 12.0, 6.0}) {
                    if (cross.size() < 15)
                        break;
                    problem.observations = cam0_obs;
                    problem.observations.reserve(cam0_obs.size() + cross.size());
                    for (const size_t i : cross) {
                        const auto& c = all_cam1_corrs[i];
                        problem.observations.push_back({c.pose_idx, c.point_idx, 1, c.pixel, 1.0});
                    }
                    assoc.huber_delta_px = 0.5 * gate_px;
                    (void)optimizeRigSelfCalibrationBA(problem, assoc);
                    for (unsigned s = 0; s < 2; ++s) {
                        const double f_min = std::min(problem.cameras[s].calibration.camera_matrix(0, 0),
                                                      problem.cameras[s].calibration.camera_matrix(1, 1));
                        const double r_nat = disks[s].valid ? (disks[s].radius / problem.cameras[s].image.scale_x)
                                                            : 0.48 * double(problem.cameras[s].calibration.width);
                        problem.cameras[s].calibration.theta_max = computeMonotonicThetaMax4(
                            problem.cameras[s].calibration.theta_polynomial, (r_nat + 16.0) / f_min, 2.02);
                    }
                    cross = gather(gate_px);
                }
                problem.observations = cam0_obs;
            } else {
                // Polish R_10 concentrically first so unconditioned translation cannot drag R_10 into
                // a false local minimum, then allow bounded baseline refinement if physically plausible.
                SelfCalibProblem ext_prob;
                ext_prob.cameras = problem.cameras;
                ext_prob.cameras[1].t_sr.setZero();
                ext_prob.poses_rw = problem.poses_rw;
                ext_prob.points_w = problem.points_w;
                for (const auto& corr : all_cam1_corrs) {
                    const Eigen::Vector3d p_rig = problem.poses_rw[corr.pose_idx] * problem.points_w[corr.point_idx];
                    const Eigen::Vector3d p_1 = problem.cameras[1].R_sr * p_rig + problem.cameras[1].t_sr;
                    Eigen::Vector2d uv;
                    if (projectPixelOnly(problem.cameras[1], p_1, uv) &&
                        (uv - corr.pixel).squaredNorm() <= consensus_thresh_sq) {
                        ext_prob.observations.push_back({corr.pose_idx, corr.point_idx, 1, corr.pixel, 1.0});
                    }
                }
                SelfCalibBaOptions ext_only;
                ext_only.optimize_intrinsics = false;
                ext_only.optimize_extrinsics = true;
                ext_only.fix_extrinsic_translation = true;
                ext_only.optimize_poses = false;
                ext_only.optimize_points = false;
                ext_only.max_iterations = 25;
                ext_only.huber_delta_px = 4.0;
                (void)optimizeRigSelfCalibrationBA(ext_prob, ext_only);
                problem.cameras[1].R_sr = ext_prob.cameras[1].R_sr;
                problem.cameras[1].t_sr.setZero();
                SelfCalibProblem ext_free = ext_prob;
                ext_only.fix_extrinsic_translation = false;
                ext_only.enforce_opposing_lens_halfspace = (ext_free.cameras[1].R_sr(2, 2) < -0.5);
                (void)optimizeRigSelfCalibrationBA(ext_free, ext_only);
                const bool ext_halfspace_ok =
                    !ext_only.enforce_opposing_lens_halfspace ||
                    (-(ext_free.cameras[1].R_sr.transpose() * ext_free.cameras[1].t_sr)).z() <= 1e-6;
                if (ext_halfspace_ok && ext_free.cameras[1].t_sr.allFinite() &&
                    ext_free.cameras[1].t_sr.norm() <= max_physical_baseline) {
                    problem.cameras[1].R_sr = ext_free.cameras[1].R_sr;
                    problem.cameras[1].t_sr = ext_free.cameras[1].t_sr;
                }
            }

            // Re-collect inlier cross-lens cam1 observations with refined T_10.
            std::unordered_set<int> cross_lens_point_ids;
            std::unordered_set<uint64_t> used_cam1_kps;
            const double add_thresh_sq = (optimize_intrinsics ? 8.0 : 4.5) * (optimize_intrinsics ? 8.0 : 4.5);
            for (const auto& corr : all_cam1_corrs) {
                const Eigen::Vector3d p_rig = problem.poses_rw[corr.pose_idx] * problem.points_w[corr.point_idx];
                const Eigen::Vector3d p_1 = problem.cameras[1].R_sr * p_rig + problem.cameras[1].t_sr;
                Eigen::Vector2d uv;
                if (!projectPixelOnly(problem.cameras[1], p_1, uv))
                    continue;
                if ((uv - corr.pixel).squaredNorm() <= add_thresh_sq) {
                    problem.observations.push_back({corr.pose_idx, corr.point_idx, 1, corr.pixel, 1.0});
                    cross_lens_point_ids.insert(corr.point_idx);
                    used_cam1_kps.insert((uint64_t(uint32_t(corr.pose_idx)) << 32) | uint64_t(uint32_t(corr.kp1_idx)));
                }
            }
            eval.report.cross_lens_landmarks = cross_lens_point_ids.size();
            if (cross_lens_point_ids.size() < 20) {
                eval.failure_reason = "Too few verified cross-lens landmarks (" +
                                      std::to_string(cross_lens_point_ids.size()) + ")";
                return eval;
            }

            // Step 4: Triangulate cam1-only tracks across consecutive/strided frames so cam1 intrinsics
            // and extrinsics are constrained uniformly across the entire cam1 image circle.
            emit_stage("Matching cross-lens overlap & extrinsics", 0.76);
            if (n_poses >= 4) {
                std::vector<DescriptorBatchItem> c1_items;
                c1_items.reserve(n_poses);
                for (size_t p = 0; p < n_poses; ++p) {
                    const auto& l1 = window.pairs[mono.tracked_pair_indices[p]].lenses[1];
                    c1_items.push_back({l1.descriptors.uint8Bytes(), uint32_t(l1.descriptors.rows)});
                }
                std::vector<DescriptorBatchPair> c1_pairs;
                for (size_t p = 0; p + 1 < n_poses; ++p) {
                    c1_pairs.push_back({uint32_t(p), uint32_t(p + 1)});
                    if (p + 2 < n_poses)
                        c1_pairs.push_back({uint32_t(p), uint32_t(p + 2)});
                }
                SiftMatchConfig c1_cfg;
                c1_cfg.max_ratio = 0.78f;
                c1_cfg.max_distance = 0.62f;
                c1_cfg.cross_check = true;
                const auto c1_matches = matchSiftGpuBatch(c1_items, c1_pairs, c1_cfg);

                // Union-find over (pose_idx, kp1_idx) to build multi-frame cam1 tracks.
                std::unordered_map<uint64_t, uint64_t> parent;
                auto find_root = [&](uint64_t x) {
                    auto it = parent.find(x);
                    if (it == parent.end()) {
                        parent[x] = x;
                        return x;
                    }
                    uint64_t r = x;
                    while (parent[r] != r)
                        r = parent[r];
                    while (parent[x] != r) {
                        const uint64_t next = parent[x];
                        parent[x] = r;
                        x = next;
                    }
                    return r;
                };
                for (size_t mi = 0; mi < c1_pairs.size(); ++mi) {
                    const uint32_t pa = c1_pairs[mi].first;
                    const uint32_t pb = c1_pairs[mi].second;
                    for (const auto& [ka, kb] : c1_matches[mi]) {
                        const uint64_t key_a = (uint64_t(pa) << 32) | uint64_t(uint32_t(ka));
                        const uint64_t key_b = (uint64_t(pb) << 32) | uint64_t(uint32_t(kb));
                        if (used_cam1_kps.contains(key_a) || used_cam1_kps.contains(key_b))
                            continue;
                        const uint64_t ra = find_root(key_a);
                        const uint64_t rb = find_root(key_b);
                        if (ra != rb)
                            parent[rb] = ra;
                    }
                }
                std::unordered_map<uint64_t, std::vector<std::pair<int, int>>> tracks;
                for (const auto& [key, _] : parent) {
                    const uint64_t root = find_root(key);
                    tracks[root].emplace_back(int(key >> 32), int(key & 0xffffffffu));
                }

                // Precompute cam1 world-from-sensor poses for triangulation.
                std::vector<Eigen::Vector3d> cam1_centers(n_poses);
                std::vector<Eigen::Matrix3d> cam1_R_ws(n_poses);
                for (size_t p = 0; p < n_poses; ++p) {
                    const engine::SE3 T_1w = engine::SE3{problem.cameras[1].R_sr, problem.cameras[1].t_sr} * problem.poses_rw[p];
                    cam1_R_ws[p] = T_1w.R.transpose();
                    cam1_centers[p] = T_1w.center();
                }

                // Sort candidate tracks by descending length and triangulate up to 2500 clean tracks.
                std::vector<const std::vector<std::pair<int, int>>*> sorted_tracks;
                sorted_tracks.reserve(tracks.size());
                for (const auto& [_, tr] : tracks) {
                    if (tr.size() >= 3)
                        sorted_tracks.push_back(&tr);
                }
                std::sort(sorted_tracks.begin(), sorted_tracks.end(),
                          [](const auto* a, const auto* b) { return a->size() > b->size(); });

                size_t added_cam1_pts = 0;
                const double tri_err_sq = (optimize_intrinsics ? 12.0 : 3.5) * (optimize_intrinsics ? 12.0 : 3.5);
                for (const auto* tr_ptr : sorted_tracks) {
                    if (added_cam1_pts >= 2500)
                        break;
                    // Deduplicate by pose_idx.
                    std::map<int, int> by_pose;
                    for (const auto& [pidx, kpidx] : *tr_ptr)
                        by_pose.try_emplace(pidx, kpidx);
                    if (by_pose.size() < 3)
                        continue;

                    const auto first_it = by_pose.begin();
                    const auto last_it = std::prev(by_pose.end());
                    const int pa = first_it->first, ka = first_it->second;
                    const int pb = last_it->first, kb = last_it->second;
                    const auto& l1a = window.pairs[mono.tracked_pair_indices[pa]].lenses[1];
                    const auto& l1b = window.pairs[mono.tracked_pair_indices[pb]].lenses[1];
                    const Eigen::Vector2d pxa(l1a.keypoints[ka].pt.x, l1a.keypoints[ka].pt.y);
                    const Eigen::Vector2d pxb(l1b.keypoints[kb].pt.x, l1b.keypoints[kb].pt.y);
                    const auto ba = rig::unproject(problem.cameras[1].calibration, pxa, problem.cameras[1].image,
                                                   problem.cameras[1].inverse_branch);
                    const auto bb = rig::unproject(problem.cameras[1].calibration, pxb, problem.cameras[1].image,
                                                   problem.cameras[1].inverse_branch);
                    if (!ba || !bb)
                        continue;
                    const Eigen::Vector3d da = (cam1_R_ws[pa] * (*ba)).normalized();
                    const Eigen::Vector3d db = (cam1_R_ws[pb] * (*bb)).normalized();
                    const auto tri = engine::triangulateRays(cam1_centers[pa], da, cam1_centers[pb], db);
                    // Require >= 2 deg parallax (cos < 0.9994).
                    if (!tri.valid || tri.cos_parallax > 0.9994 || !tri.position.allFinite())
                        continue;

                    std::vector<SelfCalibObservation> track_obs;
                    track_obs.reserve(by_pose.size());
                    for (const auto& [pidx, kpidx] : by_pose) {
                        const auto& l1 = window.pairs[mono.tracked_pair_indices[pidx]].lenses[1];
                        const Eigen::Vector2d px(l1.keypoints[kpidx].pt.x, l1.keypoints[kpidx].pt.y);
                        const Eigen::Vector3d p_rig = problem.poses_rw[pidx] * tri.position;
                        const Eigen::Vector3d p_1 = problem.cameras[1].R_sr * p_rig + problem.cameras[1].t_sr;
                        Eigen::Vector2d uv;
                        if (projectPixelOnly(problem.cameras[1], p_1, uv) && (uv - px).squaredNorm() <= tri_err_sq)
                            track_obs.push_back({pidx, -1, 1, px, 1.0});
                    }
                    if (track_obs.size() < 3)
                        continue;
                    const int new_pt_idx = int(problem.points_w.size());
                    problem.points_w.push_back(tri.position);
                    for (auto& obs : track_obs) {
                        obs.point_index = new_pt_idx;
                        problem.observations.push_back(obs);
                    }
                    ++added_cam1_pts;
                }
                eval.report.cam1_triangulated_landmarks = added_cam1_pts;
            }

            // Step 5: Two-stage Joint Schur-Complement LM BA with cross-lens re-expansion & outlier pruning!
            emit_stage("Refining joint lens intrinsics & rig geometry", 0.86);
            // Always lock extrinsics concentrically (t_10 = 0) through Stages 5a-5c first so unconditioned
            // baseline cannot trade off against principal point or distortion; Step 6 then tests whether
            // a bounded non-zero baseline statistically improves reprojection error.
            // When optimizing concentric back-to-back rigs from scratch, anchor R_10 softly toward the
            // nearest canonical 180-deg back-to-back rotation and (cx, cy) toward the detected lens disk
            // center so unmodeled 2-4cm lens-thickness parallax on a single near wall cannot tilt R_10
            // by several degrees and induce downstream monocular scale drift.
            problem.cameras[1].t_sr.setZero();
            auto ba_opts = build_joint_ba_opts(problem.cameras[1].R_sr, optimize_intrinsics ? 50 : 35,
                                               optimize_intrinsics ? 3.0 : 2.0, false);
            if (optimize_intrinsics) {
                // Preserve sensor roll while removing any gross > 10 deg optical-axis tilt.
                const Eigen::Vector3d r_init =
                    engine::logSO3(problem.cameras[1].R_sr * ba_opts.extrinsic_rot_prior.transpose());
                const double tilt_rad = std::hypot(r_init.x(), r_init.y());
                if (tilt_rad > 0.175) {
                    problem.cameras[1].R_sr =
                        engine::expSO3(Eigen::Vector3d(0.0, 0.0, r_init.z())) * ba_opts.extrinsic_rot_prior;
                }
            }
            (void)optimizeRigSelfCalibrationBA(problem, ba_opts);

            // Stage 5b: Expand theta_max and re-collect any previously clipped cross-lens cam1 correspondences
            // (simultaneous rim + temporal crossover) now that both lenses and R_10 are jointly aligned!
            if (optimize_intrinsics) {
                for (unsigned s = 0; s < 2; ++s) {
                    const double f_min = std::min(problem.cameras[s].calibration.camera_matrix(0, 0),
                                                  problem.cameras[s].calibration.camera_matrix(1, 1));
                    const double r_nat = disks[s].valid ? (disks[s].radius / problem.cameras[s].image.scale_x)
                                                        : 0.48 * double(problem.cameras[s].calibration.width);
                    problem.cameras[s].calibration.theta_max = computeMonotonicThetaMax4(
                        problem.cameras[s].calibration.theta_polynomial, (r_nat + 16.0) / f_min, 2.02);
                }
                std::unordered_set<uint64_t> existing_c1_obs;
                existing_c1_obs.reserve(problem.observations.size());
                for (const auto& obs : problem.observations) {
                    if (obs.lens == 1)
                        existing_c1_obs.insert((uint64_t(uint32_t(obs.pose_index)) << 32) | uint64_t(uint32_t(obs.point_index)));
                }
                for (const auto& corr : all_cam1_corrs) {
                    const uint64_t ckey = (uint64_t(uint32_t(corr.pose_idx)) << 32) | uint64_t(uint32_t(corr.point_idx));
                    if (existing_c1_obs.contains(ckey))
                        continue;
                    const Eigen::Vector3d p_rig = problem.poses_rw[corr.pose_idx] * problem.points_w[corr.point_idx];
                    const Eigen::Vector3d p_1 = problem.cameras[1].R_sr * p_rig + problem.cameras[1].t_sr;
                    Eigen::Vector2d uv;
                    if (projectPixelOnly(problem.cameras[1], p_1, uv) && (uv - corr.pixel).squaredNorm() <= 5.0 * 5.0) {
                        problem.observations.push_back({corr.pose_idx, corr.point_idx, 1, corr.pixel, 1.0});
                        existing_c1_obs.insert(ckey);
                    }
                }
            }

            // Prune outlier observations (> 3.5 px) and under-constrained points (< 2 obs).
            {
                std::vector<SelfCalibObservation> filtered;
                filtered.reserve(problem.observations.size());
                std::vector<int> obs_count(problem.points_w.size(), 0);
                for (const auto& obs : problem.observations) {
                    const auto& cam = problem.cameras[obs.lens];
                    const Eigen::Vector3d p_rig = problem.poses_rw[obs.pose_index] * problem.points_w[obs.point_index];
                    const Eigen::Vector3d p_s = cam.R_sr * p_rig + cam.t_sr;
                    Eigen::Vector2d uv;
                    if (!projectPixelOnly(cam, p_s, uv))
                        continue;
                    if ((uv - obs.pixel).squaredNorm() <= 3.5 * 3.5) {
                        filtered.push_back(obs);
                        ++obs_count[obs.point_index];
                    }
                }
                std::vector<SelfCalibObservation> kept;
                kept.reserve(filtered.size());
                for (const auto& obs : filtered) {
                    if (obs_count[obs.point_index] >= 2)
                        kept.push_back(obs);
                }
                problem.observations = std::move(kept);
            }

            // Stage 5c: Final tight polish including k3, k4 for ultra-wide rim accuracy.
            ba_opts.optimize_k3_k4 = optimize_intrinsics;
            ba_opts.max_iterations = optimize_intrinsics ? 45 : 30;
            ba_opts.huber_delta_px = 1.5;
            auto ba_res = optimizeRigSelfCalibrationBA(problem, ba_opts);

            // Step 6: Evaluate baseline conditioning and normalize scale cleanly!
            std::vector<double> depths;
            depths.reserve(problem.observations.size());
            std::unordered_set<int> surviving_cam0_pts, surviving_cam1_pts;
            for (const auto& obs : problem.observations) {
                const auto& cam = problem.cameras[obs.lens];
                const Eigen::Vector3d p_rig = problem.poses_rw[obs.pose_index] * problem.points_w[obs.point_index];
                const Eigen::Vector3d p_s = cam.R_sr * p_rig + cam.t_sr;
                const double d = p_s.norm();
                if (std::isfinite(d) && d > 1e-4)
                    depths.push_back(d);
                if (obs.lens == 0)
                    surviving_cam0_pts.insert(obs.point_index);
                else
                    surviving_cam1_pts.insert(obs.point_index);
            }
            size_t final_cross_pts = 0;
            for (int pid : surviving_cam0_pts)
                if (surviving_cam1_pts.contains(pid))
                    ++final_cross_pts;
            eval.report.cross_lens_landmarks = final_cross_pts;

            // Step 6: Compare concentric (t_10 = 0, already converged in `problem`/`ba_res`) against a
            // bounded free-baseline refinement; only lock non-zero t_10 when physically conditioned
            // (0.003 <= ratio <= 0.12) AND statistically justified (>= 0.04 px or >= 8% cam1 improvement).
            const double median_depth = quantileValue(std::move(depths), 0.5);
            SelfCalibProblem free_prob = problem;
            auto free_opts = ba_opts;
            free_opts.fix_extrinsic_translation = false;
            free_opts.enforce_opposing_lens_halfspace = (free_prob.cameras[1].R_sr(2, 2) < -0.5);
            free_opts.max_iterations = 25;
            const auto free_res = optimizeRigSelfCalibrationBA(free_prob, free_opts);

            const double raw_baseline = free_prob.cameras[1].t_sr.norm();
            const double baseline_ratio = (median_depth > 1e-4) ? (raw_baseline / median_depth) : 0.0;
            eval.report.extrinsic_baseline_ratio = baseline_ratio;

            const bool free_halfspace_ok =
                !free_opts.enforce_opposing_lens_halfspace ||
                (-(free_prob.cameras[1].R_sr.transpose() * free_prob.cameras[1].t_sr)).z() <= 1e-6;
            bool keep_baseline = (free_halfspace_ok && baseline_ratio >= 0.003 && baseline_ratio <= 0.12 &&
                                  free_prob.cameras[1].t_sr.allFinite());
            if (keep_baseline) {
                const double free_err = free_res.median_reproj_px[1];
                const double zero_err = ba_res.median_reproj_px[1];
                const bool significant = (zero_err - free_err >= 0.04) ||
                                         (zero_err > 1e-6 && (zero_err - free_err) / zero_err >= 0.08);
                if (!significant)
                    keep_baseline = false;
            }
            if (!keep_baseline) {
                eval.report.baseline_zeroed = true;
                eval.report.extrinsic_baseline_norm = 0.0;
            } else {
                problem = std::move(free_prob);
                ba_res = free_res;
                // Scale t_10 consistently to a natural ~3m scene depth scale so baseline-to-depth ratio is exact.
                const double scale_to_3m = 3.0 / median_depth;
                problem.cameras[1].t_sr *= scale_to_3m;
                eval.report.baseline_zeroed = false;
                eval.report.extrinsic_baseline_norm = problem.cameras[1].t_sr.norm();
            }

            // Recompute monotonic theta_max covering the valid disk radius for ThetaPolynomial4 lenses.
            for (unsigned s = 0; s < 2; ++s) {
                auto& cam = problem.cameras[s];
                if (cam.calibration.model == rig::LensModel::ThetaPolynomial4) {
                    const double f_min = std::min(cam.calibration.camera_matrix(0, 0),
                                                  cam.calibration.camera_matrix(1, 1));
                    const double r_nat = disks[s].valid ? (disks[s].radius / cam.image.scale_x)
                                                        : 0.48 * cam.calibration.width;
                    cam.calibration.theta_max =
                        computeMonotonicThetaMax4(cam.calibration.theta_polynomial, (r_nat + 8.0) / f_min, 1.95);
                }
                cam.R_sr = engine::orthonormalizeSO3(cam.R_sr);
            }

            // Angle between cam0 optical axis +Z and cam1 optical axis in rig frame.
            const Eigen::Vector3d cam1_z_in_rig = problem.cameras[1].R_sr.transpose() * Eigen::Vector3d::UnitZ();
            const double cos_axes = std::clamp(cam1_z_in_rig.z(), -1.0, 1.0);
            eval.report.extrinsic_rotation_deg = std::acos(cos_axes) * 180.0 / std::numbers::pi;
            eval.report.median_reproj_px = ba_res.median_reproj_px;
            eval.report.p90_reproj_px = ba_res.p90_reproj_px;

            // Fail-closed quality gates!
            if (final_cross_pts < 20) {
                eval.failure_reason = "Post-BA cross-lens landmarks too few (" + std::to_string(final_cross_pts) + ")";
                return eval;
            }
            if (!(ba_res.median_reproj_px[0] > 0.0 && ba_res.median_reproj_px[0] < 1.5 &&
                  ba_res.median_reproj_px[1] > 0.0 && ba_res.median_reproj_px[1] < 1.5)) {
                eval.failure_reason = "Post-BA median reprojection error exceeded 1.5 px (cam0=" +
                                      std::to_string(ba_res.median_reproj_px[0]) + ", cam1=" +
                                      std::to_string(ba_res.median_reproj_px[1]) + ")";
                return eval;
            }
            for (unsigned s = 0; s < 2; ++s) {
                std::string reason;
                if (!problem.cameras[s].calibration.valid(&reason)) {
                    eval.failure_reason = "Self-calibrated lens " + std::to_string(s) + " invalid: " + reason;
                    return eval;
                }
            }

            eval.cameras.cameras = problem.cameras;
            eval.cameras.processing_width_per_camera = window.processing_width;
            eval.cameras.processing_height_per_camera = window.processing_height;
            eval.cameras.canonical_features = true;
            eval.cameras.single_lens = -1;
            eval.success = true;
            // Lower score = better (average median reproj error with slight tie-breaker for more cross-lens landmarks).
            eval.score = 0.5 * (ba_res.median_reproj_px[0] + ba_res.median_reproj_px[1]) -
                         1e-4 * double(std::min<size_t>(final_cross_pts, 1000));
            return eval;
        }
    } // namespace

    CircularDiskPrior detectCircularFisheyeDisk(const core::Tensor& rgb, const core::Tensor& mask) {
        CircularDiskPrior prior;
        // Prefer explicit binary mask if present and non-trivial (strictly smaller than full frame).
        if (mask.is_valid() && mask.device() == core::Device::CPU &&
            mask.dtype() == core::DataType::UInt8 && mask.ndim() == 2 &&
            mask.shape()[0] > 0 && mask.shape()[1] > 0) {
            const int h = int(mask.shape()[0]);
            const int w = int(mask.shape()[1]);
            const uint8_t* ptr = mask.ptr<uint8_t>();
            double sum_x = 0.0, sum_y = 0.0;
            size_t count = 0;
            int min_x = w, max_x = -1, min_y = h, max_y = -1;
            for (int y = 0; y < h; ++y) {
                const uint8_t* row = ptr + size_t(y) * size_t(w);
                for (int x = 0; x < w; ++x) {
                    if (row[x]) {
                        sum_x += double(x);
                        sum_y += double(y);
                        ++count;
                        min_x = std::min(min_x, x);
                        max_x = std::max(max_x, x);
                        min_y = std::min(min_y, y);
                        max_y = std::max(max_y, y);
                    }
                }
            }
            const size_t total = size_t(w) * size_t(h);
            if (count > total / 10 && count < (total * 98) / 100 && max_x > min_x && max_y > min_y) {
                const double r_area = std::sqrt(double(count) / std::numbers::pi);
                const double r_bbox = 0.25 * (double(max_x - min_x) + double(max_y - min_y));
                // If an interior cutout (e.g. dynamic operator mask) removes area from the circular disk,
                // prefer outer bbox center and radius so the cutout does not shrink the disk prior.
                if (r_area < 0.96 * r_bbox) {
                    prior.cx = 0.5 * double(min_x + max_x);
                    prior.cy = 0.5 * double(min_y + max_y);
                    prior.radius = r_bbox;
                } else {
                    prior.cx = sum_x / double(count);
                    prior.cy = sum_y / double(count);
                    prior.radius = 0.5 * (r_area + r_bbox);
                }
                prior.from_mask = true;
                prior.valid = prior.radius > 16.0;
                return prior;
            }
        }

        // Fallback: detect bright illuminated fisheye circle from RGB frame.
        if (!rgb.is_valid() || rgb.ndim() != 3 || rgb.shape()[2] != 3 || rgb.dtype() != core::DataType::UInt8)
            return prior;
        const auto cpu = rgb.cpu().contiguous();
        const int h = int(cpu.shape()[0]);
        const int w = int(cpu.shape()[1]);
        const uint8_t* ptr = cpu.ptr<uint8_t>();
        double sum_x = 0.0, sum_y = 0.0;
        size_t count = 0;
        int min_x = w, max_x = -1, min_y = h, max_y = -1;
        for (int y = 0; y < h; ++y) {
            const uint8_t* row = ptr + size_t(y) * size_t(w) * 3;
            for (int x = 0; x < w; ++x) {
                const uint8_t mx = std::max({row[3 * x], row[3 * x + 1], row[3 * x + 2]});
                if (mx > 16) {
                    sum_x += double(x);
                    sum_y += double(y);
                    ++count;
                    min_x = std::min(min_x, x);
                    max_x = std::max(max_x, x);
                    min_y = std::min(min_y, y);
                    max_y = std::max(max_y, y);
                }
            }
        }
        const size_t total = size_t(w) * size_t(h);
        if (count > total / 10 && max_x > min_x && max_y > min_y) {
            const double r_area = std::sqrt(double(count) / std::numbers::pi);
            const double r_bbox = 0.25 * (double(max_x - min_x) + double(max_y - min_y));
            if (r_area < 0.96 * r_bbox) {
                prior.cx = 0.5 * double(min_x + max_x);
                prior.cy = 0.5 * double(min_y + max_y);
            } else {
                prior.cx = sum_x / double(count);
                prior.cy = sum_y / double(count);
            }
            if (r_area < 0.90 * r_bbox) {
                const double half_w = 0.5 * double(w - 1);
                const double half_h = 0.5 * double(h - 1);
                prior.cx = std::clamp(prior.cx, half_w - 0.06 * double(w), half_w + 0.06 * double(w));
                prior.cy = std::clamp(prior.cy, half_h - 0.06 * double(h), half_h + 0.06 * double(h));
            }
            prior.radius = std::min(r_bbox, 0.495 * double(std::min(w, h)));
            prior.from_mask = false;
            prior.valid = prior.radius > 16.0;
        } else {
            prior.cx = 0.5 * double(w - 1);
            prior.cy = 0.5 * double(h - 1);
            prior.radius = 0.48 * double(std::min(w, h));
            prior.from_mask = false;
            prior.valid = true;
        }
        return prior;
    }

    double computeMonotonicThetaMax4(const std::array<double, 4>& k, double rho_limit, double hard_max) {
        const double cap = std::clamp(hard_max, 0.6, 2.2);
        double theta_mono = 0.0;
        constexpr int kSteps = 256;
        for (int i = 1; i <= kSteps; ++i) {
            const double th = cap * double(i) / double(kSteps);
            const double d = thetaPoly4Deriv(k, th);
            const double r = thetaPoly4(k, th);
            if (!std::isfinite(d) || !std::isfinite(r) || d <= 0.08 || r <= 0.0)
                break;
            theta_mono = th;
        }
        if (!(theta_mono > 0.5))
            return 0.0;
        if (!(rho_limit > 0.0) || !std::isfinite(rho_limit) || thetaPoly4(k, theta_mono) <= rho_limit)
            return theta_mono;
        double lo = 0.0, hi = theta_mono;
        for (int iter = 0; iter < 48; ++iter) {
            const double mid = 0.5 * (lo + hi);
            if (thetaPoly4(k, mid) < rho_limit)
                lo = mid;
            else
                hi = mid;
        }
        return std::clamp(0.5 * (lo + hi), 0.5, theta_mono);
    }

    double computeMonotonicThetaMax5(const std::array<double, 5>& k, double rho_limit, double hard_max) {
        const double cap = std::clamp(hard_max, 0.6, 2.2);
        double theta_mono = 0.0;
        constexpr int kSteps = 256;
        for (int i = 1; i <= kSteps; ++i) {
            const double th = cap * double(i) / double(kSteps);
            const double d = thetaPoly5Deriv(k, th);
            const double r = thetaPoly5(k, th);
            if (!std::isfinite(d) || !std::isfinite(r) || d <= 0.08 || r <= 0.0)
                break;
            theta_mono = th;
        }
        if (!(theta_mono > 0.5))
            return 0.0;
        if (!(rho_limit > 0.0) || !std::isfinite(rho_limit) || thetaPoly5(k, theta_mono) <= rho_limit)
            return theta_mono;
        double lo = 0.0, hi = theta_mono;
        for (int iter = 0; iter < 48; ++iter) {
            const double mid = 0.5 * (lo + hi);
            if (thetaPoly5(k, mid) < rho_limit)
                lo = mid;
            else
                hi = mid;
        }
        return std::clamp(0.5 * (lo + hi), 0.5, theta_mono);
    }

    SelfCalibBaResult optimizeRigSelfCalibrationBA(SelfCalibProblem& problem, const SelfCalibBaOptions& opts) {
        SelfCalibBaResult res;
        const size_t n_poses = problem.poses_rw.size();
        const size_t n_points = problem.points_w.size();
        if (n_poses == 0 || n_points == 0 || problem.observations.empty())
            return res;

        // Count observations per lens to know which lenses have enough support for intrinsic refinement.
        std::array<size_t, 2> lens_obs{0, 0};
        for (const auto& obs : problem.observations) {
            if (obs.lens < 2 && obs.pose_index >= 0 && size_t(obs.pose_index) < n_poses &&
                obs.point_index >= 0 && size_t(obs.point_index) < n_points)
                ++lens_obs[obs.lens];
        }

        // Determine parameter offsets in the dense global+pose vector x_c.
        int dim_c = 0;
        const int ext_dim = opts.optimize_extrinsics ? (opts.fix_extrinsic_translation ? 3 : 6) : 0;
        const int ext_offset = (ext_dim > 0) ? dim_c : -1;
        dim_c += ext_dim;

        auto lens_k = [](const rig::LensCalibration& c, int m) -> double {
            return (c.model == rig::LensModel::ThetaPolynomial5Tangential)
                       ? c.theta_polynomial5[size_t(m)]
                       : c.theta_polynomial[size_t(m)];
        };
        auto lens_k_mut = [](rig::LensCalibration& c, int m) -> double& {
            return (c.model == rig::LensModel::ThetaPolynomial5Tangential)
                       ? c.theta_polynomial5[size_t(m)]
                       : c.theta_polynomial[size_t(m)];
        };
        auto lens_rho = [](const rig::LensCalibration& c, double th) -> double {
            return (c.model == rig::LensModel::ThetaPolynomial5Tangential)
                       ? thetaPoly5(c.theta_polynomial5, th)
                       : thetaPoly4(c.theta_polynomial, th);
        };

        std::array<int, 2> intr_offset{-1, -1};
        std::array<int, 2> intr_dim{0, 0};
        if (opts.optimize_intrinsics) {
            for (unsigned s = 0; s < 2; ++s) {
                const auto m = problem.cameras[s].calibration.model;
                const bool is_t5 = (m == rig::LensModel::ThetaPolynomial5Tangential);
                const bool supported_theta = (m == rig::LensModel::ThetaPolynomial4 || is_t5);
                if (supported_theta && lens_obs[s] >= 30) {
                    intr_offset[s] = dim_c;
                    const int dim = (is_t5 && opts.optimize_k3_k4 && opts.optimize_tangential)
                                        ? 10
                                        : (opts.optimize_k3_k4 ? 8 : 6);
                    intr_dim[s] = dim;
                    dim_c += dim;
                }
            }
        }

        // Pose 0 is the 6-DOF world gauge anchor; poses 1..n_poses-1 are free when optimize_poses is true.
        std::vector<int> pose_offset(n_poses, -1);
        if (opts.optimize_poses) {
            for (size_t p = 1; p < n_poses; ++p) {
                pose_offset[p] = dim_c;
                dim_c += 6;
            }
        }

        // Pick farthest pose as 1-DOF scale gauge when poses are free and scale isn't otherwise locked.
        int scale_pose = -1;
        double scale_target = 0.0;
        if (opts.optimize_poses && opts.scale_gauge_weight > 0.0) {
            for (size_t p = 1; p < n_poses; ++p) {
                const double norm = problem.poses_rw[p].t.norm();
                if (norm > scale_target) {
                    scale_target = norm;
                    scale_pose = int(p);
                }
            }
            if (scale_target < 1e-4)
                scale_pose = -1;
        }

        // Observation-scaled prior weights so regularization removes flat nullspace ringing
        // independently of total observation count without biasing well-observed lens geometry.
        const std::array<double, 2> w_obs_scale = {
            std::max(1.0, double(lens_obs[0]) / 200.0),
            std::max(1.0, double(lens_obs[1]) / 200.0),
        };
        const double w_twin_scale = std::max(1.0, double(std::min(lens_obs[0], lens_obs[1])) / 200.0);
        const double w_rot_obs_scale = std::max(1.0, double(lens_obs[1]) / 10.0);

        // Fixed-population cost evaluation: invalid/dropped rim projections incur a heavy penalty
        // rather than vanishing from the objective, so calibration can never win by dropping rim observations.
        const double invalid_proj_err_px = std::max(100.0, 50.0 * opts.huber_delta_px);
        const double invalid_proj_cost = huberCost(invalid_proj_err_px * invalid_proj_err_px, opts.huber_delta_px);

        auto eval_state = [&](const std::array<rig::RigFrontendCamera, 2>& cams,
                              const std::vector<engine::SE3>& poses,
                              const std::vector<Eigen::Vector3d>& pts,
                              double& total_cost,
                              double& rmse_px,
                              std::array<double, 2>& med_px,
                              std::array<double, 2>& p90_px,
                              std::array<size_t, 2>& counts,
                              std::array<size_t, 2>& dropped_counts) {
            total_cost = 0.0;
            double sq_sum = 0.0;
            size_t total_scored = 0;
            std::array<std::vector<double>, 2> errs;
            counts = {0, 0};
            dropped_counts = {0, 0};
            for (const auto& obs : problem.observations) {
                if (obs.lens >= 2 || obs.pose_index < 0 || size_t(obs.pose_index) >= poses.size() ||
                    obs.point_index < 0 || size_t(obs.point_index) >= pts.size())
                    continue;
                const auto& cam = cams[obs.lens];
                const Eigen::Vector3d p_rig = poses[obs.pose_index] * pts[obs.point_index];
                const Eigen::Vector3d p_s = cam.R_sr * p_rig + cam.t_sr;
                Eigen::Vector2d uv;
                if (!projectPixelOnly(cam, p_s, uv)) {
                    total_cost += obs.weight * invalid_proj_cost;
                    sq_sum += invalid_proj_err_px * invalid_proj_err_px;
                    ++total_scored;
                    ++dropped_counts[obs.lens];
                    errs[obs.lens].push_back(invalid_proj_err_px);
                    continue;
                }
                const double e2 = (uv - obs.pixel).squaredNorm();
                if (!std::isfinite(e2)) {
                    total_cost += obs.weight * invalid_proj_cost;
                    sq_sum += invalid_proj_err_px * invalid_proj_err_px;
                    ++total_scored;
                    ++dropped_counts[obs.lens];
                    errs[obs.lens].push_back(invalid_proj_err_px);
                    continue;
                }
                total_cost += obs.weight * huberCost(e2, opts.huber_delta_px);
                sq_sum += e2;
                ++total_scored;
                ++counts[obs.lens];
                errs[obs.lens].push_back(std::sqrt(e2));
            }
            if (scale_pose >= 0) {
                const double diff = poses[scale_pose].t.norm() - scale_target;
                total_cost += 0.5 * opts.scale_gauge_weight * diff * diff;
            }
            if (opts.optimize_intrinsics && opts.optimize_k3_k4 && opts.high_order_k_reg > 0.0) {
                for (unsigned s = 0; s < 2; ++s) {
                    if (intr_offset[s] >= 0) {
                        const auto& c = cams[s].calibration;
                        const double dk2 = lens_k(c, 2) - (opts.use_factory_k_prior ? opts.k_prior_ref[s][2] : 0.0);
                        const double dk3 = lens_k(c, 3) - (opts.use_factory_k_prior ? opts.k_prior_ref[s][3] : 0.0);
                        total_cost += 0.5 * opts.high_order_k_reg * (dk2 * dk2 + dk3 * dk3);
                    }
                }
            }
            if (opts.optimize_intrinsics && opts.use_intrinsic_regularization) {
                const int max_k = opts.optimize_k3_k4 ? 4 : 2;
                for (unsigned s = 0; s < 2; ++s) {
                    if (intr_offset[s] < 0)
                        continue;
                    const auto& c = cams[s].calibration;
                    for (int m = 0; m < max_k; ++m) {
                        const double sig = opts.k_prior_sigma[m];
                        if (sig > 1e-6) {
                            const double wm = w_obs_scale[s] / (sig * sig);
                            const double dk = lens_k(c, m) - (opts.use_factory_k_prior ? opts.k_prior_ref[s][m] : 0.0);
                            total_cost += 0.5 * wm * dk * dk;
                        }
                    }
                    if (opts.aspect_ratio_sigma_px > 1e-6) {
                        const double wa = w_obs_scale[s] / (opts.aspect_ratio_sigma_px * opts.aspect_ratio_sigma_px);
                        const double d = c.camera_matrix(0, 0) - c.camera_matrix(1, 1);
                        total_cost += 0.5 * wa * d * d;
                    }
                    if (intr_dim[s] >= 10 && opts.tangential_prior_sigma > 1e-6) {
                        const double wp = w_obs_scale[s] / (opts.tangential_prior_sigma * opts.tangential_prior_sigma);
                        const double p1 = c.theta_tangential[0];
                        const double p2 = c.theta_tangential[1];
                        total_cost += 0.5 * wp * (p1 * p1 + p2 * p2);
                    }
                }
                if (opts.use_twin_lens_prior && intr_offset[0] >= 0 && intr_offset[1] >= 0) {
                    const auto& c0 = cams[0].calibration;
                    const auto& c1 = cams[1].calibration;
                    if (opts.twin_focal_sigma_px > 1e-6) {
                        const double wf = w_twin_scale / (opts.twin_focal_sigma_px * opts.twin_focal_sigma_px);
                        const double dfx = c0.camera_matrix(0, 0) - c1.camera_matrix(0, 0);
                        const double dfy = c0.camera_matrix(1, 1) - c1.camera_matrix(1, 1);
                        total_cost += 0.5 * wf * (dfx * dfx + dfy * dfy);
                    }
                    for (int m = 0; m < max_k; ++m) {
                        const double sig = opts.twin_k_sigma[m];
                        if (sig > 1e-6) {
                            const double wk = w_twin_scale / (sig * sig);
                            const double dk = lens_k(c0, m) - lens_k(c1, m);
                            total_cost += 0.5 * wk * dk * dk;
                        }
                    }
                }
            }
            if (opts.optimize_intrinsics && opts.use_sphere_coverage_prior && opts.coverage_sigma_px > 1e-6) {
                for (unsigned s = 0; s < 2; ++s) {
                    if (intr_offset[s] < 0 || !(opts.coverage_disk_radius_px[s] > 0.0))
                        continue;
                    const auto& c = cams[s].calibration;
                    const double rho = lens_rho(c, std::numbers::pi / 2.0);
                    const double w = w_obs_scale[s] / (opts.coverage_sigma_px * opts.coverage_sigma_px);
                    for (int axis = 0; axis < 2; ++axis) {
                        const double excess =
                            std::max(0.0, c.camera_matrix(axis, axis) * rho - opts.coverage_disk_radius_px[s]);
                        total_cost += 0.5 * w * excess * excess;
                    }
                }
            }
            if (opts.use_extrinsic_rot_prior && ext_offset >= 0 && opts.extrinsic_rot_prior_sigma_rad > 1e-6) {
                const double w_rot = w_rot_obs_scale /
                                     (opts.extrinsic_rot_prior_sigma_rad * opts.extrinsic_rot_prior_sigma_rad);
                const Eigen::Vector3d r_rot = engine::logSO3(cams[1].R_sr * opts.extrinsic_rot_prior.transpose());
                const double w_z = opts.extrinsic_rot_prior_tilt_only ? 0.0 : w_rot;
                total_cost += 0.5 * (w_rot * (r_rot.x() * r_rot.x() + r_rot.y() * r_rot.y()) + w_z * r_rot.z() * r_rot.z());
            }
            if (opts.use_extrinsic_trans_prior && ext_offset >= 0 && ext_dim == 6) {
                const Eigen::Vector3d r_t = cams[1].t_sr - opts.extrinsic_trans_prior;
                for (int a = 0; a < 3; ++a) {
                    const double sig = opts.extrinsic_trans_prior_sigma[a];
                    if (sig > 1e-6) {
                        const double wt = 1.0 / (sig * sig);
                        total_cost += 0.5 * wt * r_t[a] * r_t[a];
                    }
                }
            }
            if (opts.use_principal_point_prior && opts.principal_point_prior_sigma_px > 1e-6) {
                for (unsigned s = 0; s < 2; ++s) {
                    if (intr_offset[s] >= 0) {
                        const double w_pp = w_obs_scale[s] /
                                            (opts.principal_point_prior_sigma_px * opts.principal_point_prior_sigma_px);
                        const double dx = cams[s].calibration.camera_matrix(0, 2) - opts.principal_point_prior[s].x();
                        const double dy = cams[s].calibration.camera_matrix(1, 2) - opts.principal_point_prior[s].y();
                        total_cost += 0.5 * w_pp * (dx * dx + dy * dy);
                    }
                }
            }
            rmse_px = total_scored ? std::sqrt(sq_sum / double(total_scored)) : 0.0;
            for (unsigned s = 0; s < 2; ++s) {
                med_px[s] = quantileValue(errs[s], 0.5);
                p90_px[s] = quantileValue(std::move(errs[s]), 0.9);
            }
        };

        double curr_cost = 0.0;
        std::array<size_t, 2> curr_dropped{0, 0};
        eval_state(problem.cameras, problem.poses_rw, problem.points_w,
                   curr_cost, res.initial_rmse_px, res.median_reproj_px, res.p90_reproj_px,
                   res.inlier_observations, curr_dropped);
        res.dropped_observations = curr_dropped;
        res.final_rmse_px = res.initial_rmse_px;

        if (dim_c == 0 && !opts.optimize_points)
            return res;

        // Group observations by point_index for fast O(N_obs) Schur-complement accumulation!
        std::vector<std::vector<size_t>> point_obs(n_points);
        for (size_t oi = 0; oi < problem.observations.size(); ++oi) {
            const auto& obs = problem.observations[oi];
            if (obs.lens < 2 && obs.pose_index >= 0 && size_t(obs.pose_index) < n_poses &&
                obs.point_index >= 0 && size_t(obs.point_index) < n_points)
                point_obs[obs.point_index].push_back(oi);
        }

        double lambda = std::max(1e-6, opts.lambda_init);
        Eigen::MatrixXd H_cc(dim_c, dim_c);
        Eigen::VectorXd g_c(dim_c);
        std::vector<Eigen::Matrix3d> H_pp(n_points);
        std::vector<Eigen::Vector3d> g_p(n_points);

        struct SparseCpBlock {
            int col_offset = 0;
            int rows = 0; // 3, 6, 8, or 10
            Eigen::Matrix<double, 10, 3> block = Eigen::Matrix<double, 10, 3>::Zero();
        };
        std::vector<std::vector<SparseCpBlock>> H_cp(n_points);

        auto add_cp_block = [](std::vector<SparseCpBlock>& blocks, int offset, int rows,
                               const Eigen::Matrix<double, 10, 3>& val) {
            for (auto& b : blocks) {
                if (b.col_offset == offset) {
                    b.block.topRows(rows) += val.topRows(rows);
                    return;
                }
            }
            SparseCpBlock nb;
            nb.col_offset = offset;
            nb.rows = rows;
            nb.block.topRows(rows) = val.topRows(rows);
            blocks.push_back(nb);
        };

        for (int iter = 0; iter < opts.max_iterations; ++iter) {
            H_cc.setZero();
            g_c.setZero();
            for (size_t j = 0; j < n_points; ++j) {
                H_pp[j].setZero();
                g_p[j].setZero();
                H_cp[j].clear();
            }

            // Build normal equations.
            for (size_t pt_idx = 0; pt_idx < n_points; ++pt_idx) {
                if (point_obs[pt_idx].empty())
                    continue;
                const Eigen::Vector3d& X_w = problem.points_w[pt_idx];
                for (const size_t oi : point_obs[pt_idx]) {
                    const auto& obs = problem.observations[oi];
                    const auto& cam = problem.cameras[obs.lens];
                    const auto& pose = problem.poses_rw[obs.pose_index];
                    const Eigen::Vector3d p_rig = pose * X_w;
                    const Eigen::Vector3d p_s = cam.R_sr * p_rig + cam.t_sr;

                    Eigen::Vector2d uv;
                    Eigen::Matrix<double, 2, 3> J_ps;
                    Eigen::Matrix<double, 2, 10> J_intr_full;
                    const bool want_intr = (intr_offset[obs.lens] >= 0);
                    if (!projectAnyWithPointJacobian(cam, p_s, uv, J_ps, want_intr ? &J_intr_full : nullptr))
                        continue;

                    const Eigen::Vector2d r = uv - obs.pixel;
                    const double e2 = r.squaredNorm();
                    if (!std::isfinite(e2))
                        continue;
                    const double w = obs.weight * huberWeight(e2, opts.huber_delta_px);

                    // Collect active camera-side Jacobian blocks for this observation (at most 3: ext, intr, pose).
                    struct ActiveBlock {
                        int offset = 0;
                        int dim = 0;
                        Eigen::Matrix<double, 2, 10> J = Eigen::Matrix<double, 2, 10>::Zero();
                    };
                    std::array<ActiveBlock, 3> blocks;
                    int n_blocks = 0;

                    if (obs.lens == 1 && ext_offset >= 0) {
                        auto& b = blocks[n_blocks++];
                        b.offset = ext_offset;
                        b.dim = ext_dim;
                        // Left perturbation on T_10: when ext_dim == 6, dp_1 = -[p_1]_x * omega + dt;
                        // when ext_dim == 3, t_10 is held fixed so dp_1 = -[p_1 - t_10]_x * omega.
                        const Eigen::Vector3d rotation_point = (ext_dim == 3) ? (p_s - cam.t_sr) : p_s;
                        b.J.block<2, 3>(0, 0) = -J_ps * engine::skew(rotation_point);
                        if (ext_dim == 6)
                            b.J.block<2, 3>(0, 3) = J_ps;
                    }
                    if (want_intr) {
                        auto& b = blocks[n_blocks++];
                        b.offset = intr_offset[obs.lens];
                        b.dim = intr_dim[obs.lens];
                        b.J.leftCols(b.dim) = J_intr_full.leftCols(b.dim);
                    }
                    if (pose_offset[obs.pose_index] >= 0) {
                        auto& b = blocks[n_blocks++];
                        b.offset = pose_offset[obs.pose_index];
                        b.dim = 6;
                        const Eigen::Matrix<double, 2, 3> J_rig = J_ps * cam.R_sr;
                        b.J.block<2, 3>(0, 0) = -J_rig * engine::skew(p_rig);
                        b.J.block<2, 3>(0, 3) = J_rig;
                    }

                    // H_cc & g_c
                    for (int a = 0; a < n_blocks; ++a) {
                        const auto Ja = blocks[a].J.leftCols(blocks[a].dim);
                        g_c.segment(blocks[a].offset, blocks[a].dim) -= w * (Ja.transpose() * r);
                        H_cc.block(blocks[a].offset, blocks[a].offset, blocks[a].dim, blocks[a].dim).noalias() +=
                            w * (Ja.transpose() * Ja);
                        for (int b = a + 1; b < n_blocks; ++b) {
                            const auto Jb = blocks[b].J.leftCols(blocks[b].dim);
                            const Eigen::MatrixXd Hab = w * (Ja.transpose() * Jb);
                            H_cc.block(blocks[a].offset, blocks[b].offset, blocks[a].dim, blocks[b].dim) += Hab;
                            H_cc.block(blocks[b].offset, blocks[a].offset, blocks[b].dim, blocks[a].dim) += Hab.transpose();
                        }
                    }

                    // H_pp, g_p, H_cp
                    if (opts.optimize_points) {
                        const Eigen::Matrix<double, 2, 3> J_x = J_ps * (cam.R_sr * pose.R);
                        H_pp[pt_idx].noalias() += w * (J_x.transpose() * J_x);
                        g_p[pt_idx].noalias() -= w * (J_x.transpose() * r);
                        for (int a = 0; a < n_blocks; ++a) {
                            Eigen::Matrix<double, 10, 3> cp = Eigen::Matrix<double, 10, 3>::Zero();
                            cp.topRows(blocks[a].dim).noalias() = w * (blocks[a].J.leftCols(blocks[a].dim).transpose() * J_x);
                            add_cp_block(H_cp[pt_idx], blocks[a].offset, blocks[a].dim, cp);
                        }
                    }
                }
            }

            // 1-DOF scale gauge on farthest pose: r = ||t|| - d0, J = [0, 0, 0, t^T / ||t||].
            if (scale_pose >= 0 && pose_offset[scale_pose] >= 0) {
                const Eigen::Vector3d& t = problem.poses_rw[scale_pose].t;
                const double tnorm = t.norm();
                if (tnorm > 1e-8) {
                    const Eigen::Vector3d u = t / tnorm;
                    const double diff = tnorm - scale_target;
                    const int t_off = pose_offset[scale_pose] + 3;
                    H_cc.block<3, 3>(t_off, t_off).noalias() += opts.scale_gauge_weight * (u * u.transpose());
                    g_c.segment<3>(t_off).noalias() -= opts.scale_gauge_weight * diff * u;
                }
            }
            if (opts.optimize_intrinsics && opts.optimize_k3_k4 && opts.high_order_k_reg > 0.0) {
                for (unsigned s = 0; s < 2; ++s) {
                    if (intr_offset[s] >= 0) {
                        const auto& c = problem.cameras[s].calibration;
                        const double dk2 = lens_k(c, 2) - (opts.use_factory_k_prior ? opts.k_prior_ref[s][2] : 0.0);
                        const double dk3 = lens_k(c, 3) - (opts.use_factory_k_prior ? opts.k_prior_ref[s][3] : 0.0);
                        H_cc(intr_offset[s] + 6, intr_offset[s] + 6) += opts.high_order_k_reg;
                        H_cc(intr_offset[s] + 7, intr_offset[s] + 7) += opts.high_order_k_reg;
                        g_c(intr_offset[s] + 6) -= opts.high_order_k_reg * dk2;
                        g_c(intr_offset[s] + 7) -= opts.high_order_k_reg * dk3;
                    }
                }
            }
            if (opts.optimize_intrinsics && opts.use_intrinsic_regularization) {
                const int max_k = opts.optimize_k3_k4 ? 4 : 2;
                for (unsigned s = 0; s < 2; ++s) {
                    const int off = intr_offset[s];
                    if (off < 0)
                        continue;
                    const auto& c = problem.cameras[s].calibration;
                    for (int m = 0; m < max_k; ++m) {
                        const double sig = opts.k_prior_sigma[m];
                        if (sig > 1e-6) {
                            const double wm = w_obs_scale[s] / (sig * sig);
                            const double dk = lens_k(c, m) - (opts.use_factory_k_prior ? opts.k_prior_ref[s][m] : 0.0);
                            H_cc(off + 4 + m, off + 4 + m) += wm;
                            g_c(off + 4 + m) -= wm * dk;
                        }
                    }
                    if (opts.aspect_ratio_sigma_px > 1e-6) {
                        const double wa = w_obs_scale[s] / (opts.aspect_ratio_sigma_px * opts.aspect_ratio_sigma_px);
                        const double d = c.camera_matrix(0, 0) - c.camera_matrix(1, 1);
                        H_cc(off + 0, off + 0) += wa;
                        H_cc(off + 1, off + 1) += wa;
                        H_cc(off + 0, off + 1) -= wa;
                        H_cc(off + 1, off + 0) -= wa;
                        g_c(off + 0) -= wa * d;
                        g_c(off + 1) += wa * d;
                    }
                    if (intr_dim[s] >= 10 && opts.tangential_prior_sigma > 1e-6) {
                        const double wp = w_obs_scale[s] / (opts.tangential_prior_sigma * opts.tangential_prior_sigma);
                        H_cc(off + 8, off + 8) += wp;
                        H_cc(off + 9, off + 9) += wp;
                        g_c(off + 8) -= wp * c.theta_tangential[0];
                        g_c(off + 9) -= wp * c.theta_tangential[1];
                    }
                }
                if (opts.use_twin_lens_prior && intr_offset[0] >= 0 && intr_offset[1] >= 0) {
                    const int o0 = intr_offset[0];
                    const int o1 = intr_offset[1];
                    const auto& c0 = problem.cameras[0].calibration;
                    const auto& c1 = problem.cameras[1].calibration;
                    auto add_diff_prior = [&](int idx0, int idx1, double diff, double w) {
                        H_cc(idx0, idx0) += w;
                        H_cc(idx1, idx1) += w;
                        H_cc(idx0, idx1) -= w;
                        H_cc(idx1, idx0) -= w;
                        g_c(idx0) -= w * diff;
                        g_c(idx1) += w * diff;
                    };
                    if (opts.twin_focal_sigma_px > 1e-6) {
                        const double wf = w_twin_scale / (opts.twin_focal_sigma_px * opts.twin_focal_sigma_px);
                        add_diff_prior(o0 + 0, o1 + 0, c0.camera_matrix(0, 0) - c1.camera_matrix(0, 0), wf);
                        add_diff_prior(o0 + 1, o1 + 1, c0.camera_matrix(1, 1) - c1.camera_matrix(1, 1), wf);
                    }
                    for (int m = 0; m < max_k; ++m) {
                        const double sig = opts.twin_k_sigma[m];
                        if (sig > 1e-6) {
                            const double wk = w_twin_scale / (sig * sig);
                            add_diff_prior(o0 + 4 + m, o1 + 4 + m,
                                           lens_k(c0, m) - lens_k(c1, m), wk);
                        }
                    }
                }
            }
            if (opts.optimize_intrinsics && opts.use_sphere_coverage_prior && opts.coverage_sigma_px > 1e-6) {
                constexpr double th = std::numbers::pi / 2.0;
                const int dim = opts.optimize_k3_k4 ? 8 : 6;
                for (unsigned s = 0; s < 2; ++s) {
                    const int off = intr_offset[s];
                    if (off < 0 || !(opts.coverage_disk_radius_px[s] > 0.0))
                        continue;
                    const auto& c = problem.cameras[s].calibration;
                    const double rho = lens_rho(c, th);
                    const double w = w_obs_scale[s] / (opts.coverage_sigma_px * opts.coverage_sigma_px);
                    for (int axis = 0; axis < 2; ++axis) {
                        const double f = c.camera_matrix(axis, axis);
                        const double excess = f * rho - opts.coverage_disk_radius_px[s];
                        if (excess <= 0.0)
                            continue;
                        Eigen::Matrix<double, 8, 1> J = Eigen::Matrix<double, 8, 1>::Zero();
                        J(axis) = rho;
                        double tp = th * th * th;
                        for (int m = 0; m < dim - 4; ++m, tp *= th * th)
                            J(4 + m) = f * tp;
                        H_cc.block(off, off, dim, dim).noalias() += w * J.head(dim) * J.head(dim).transpose();
                        g_c.segment(off, dim).noalias() -= w * excess * J.head(dim);
                    }
                }
            }
            if (opts.use_extrinsic_rot_prior && ext_offset >= 0 && opts.extrinsic_rot_prior_sigma_rad > 1e-6) {
                const double w_rot = w_rot_obs_scale /
                                     (opts.extrinsic_rot_prior_sigma_rad * opts.extrinsic_rot_prior_sigma_rad);
                const Eigen::Vector3d r_rot = engine::logSO3(problem.cameras[1].R_sr * opts.extrinsic_rot_prior.transpose());
                const Eigen::Matrix3d J_r = Eigen::Matrix3d::Identity() - 0.5 * engine::skew(r_rot);
                const double w_z = opts.extrinsic_rot_prior_tilt_only ? 0.0 : w_rot;
                const Eigen::DiagonalMatrix<double, 3> W(w_rot, w_rot, w_z);
                H_cc.block<3, 3>(ext_offset, ext_offset).noalias() += J_r.transpose() * W * J_r;
                g_c.segment<3>(ext_offset).noalias() -= J_r.transpose() * (W * r_rot);
            }
            if (opts.use_extrinsic_trans_prior && ext_offset >= 0 && ext_dim == 6) {
                const Eigen::Vector3d& t10 = problem.cameras[1].t_sr;
                const Eigen::Vector3d r_t = t10 - opts.extrinsic_trans_prior;
                Eigen::Vector3d w_diag = Eigen::Vector3d::Zero();
                for (int a = 0; a < 3; ++a) {
                    const double sig = opts.extrinsic_trans_prior_sigma[a];
                    if (sig > 1e-6)
                        w_diag[a] = 1.0 / (sig * sig);
                }
                Eigen::Matrix<double, 3, 6> J_t;
                J_t.leftCols<3>() = -engine::skew(t10);
                J_t.rightCols<3>() = Eigen::Matrix3d::Identity();
                const Eigen::DiagonalMatrix<double, 3> W_t(w_diag);
                H_cc.block<6, 6>(ext_offset, ext_offset).noalias() += J_t.transpose() * W_t * J_t;
                g_c.segment<6>(ext_offset).noalias() -= J_t.transpose() * (W_t * r_t);
            }
            if (opts.use_principal_point_prior && opts.principal_point_prior_sigma_px > 1e-6) {
                for (unsigned s = 0; s < 2; ++s) {
                    if (intr_offset[s] >= 0) {
                        const double w_pp = w_obs_scale[s] /
                                            (opts.principal_point_prior_sigma_px * opts.principal_point_prior_sigma_px);
                        const double dx = problem.cameras[s].calibration.camera_matrix(0, 2) - opts.principal_point_prior[s].x();
                        const double dy = problem.cameras[s].calibration.camera_matrix(1, 2) - opts.principal_point_prior[s].y();
                        H_cc(intr_offset[s] + 2, intr_offset[s] + 2) += w_pp;
                        H_cc(intr_offset[s] + 3, intr_offset[s] + 3) += w_pp;
                        g_c(intr_offset[s] + 2) -= w_pp * dx;
                        g_c(intr_offset[s] + 3) -= w_pp * dy;
                    }
                }
            }

            // Inner LM damping loop.
            bool step_accepted = false;
            for (int lm_try = 0; lm_try < 8; ++lm_try) {
                Eigen::MatrixXd S = H_cc;
                Eigen::VectorXd rhs = g_c;
                for (int i = 0; i < dim_c; ++i)
                    S(i, i) += lambda * std::max(1.0, std::abs(H_cc(i, i))) + 1e-6;

                std::vector<Eigen::Matrix3d> H_pp_inv(opts.optimize_points ? n_points : 0);
                std::vector<uint8_t> pt_active(opts.optimize_points ? n_points : 0, 0);
                if (opts.optimize_points) {
                    for (size_t j = 0; j < n_points; ++j) {
                        if (point_obs[j].empty())
                            continue;
                        Eigen::Matrix3d Hpp = H_pp[j];
                        for (int a = 0; a < 3; ++a)
                            Hpp(a, a) += lambda * std::max(1.0, std::abs(H_pp[j](a, a))) + 1e-6;
                        const double det = Hpp.determinant();
                        if (!std::isfinite(det) || std::abs(det) < 1e-18)
                            continue;
                        H_pp_inv[j] = Hpp.inverse();
                        pt_active[j] = 1;
                        const Eigen::Vector3d Hinv_gp = H_pp_inv[j] * g_p[j];
                        const auto& blocks = H_cp[j];
                        for (size_t a = 0; a < blocks.size(); ++a) {
                            const auto Ba = blocks[a].block.topRows(blocks[a].rows);
                            rhs.segment(blocks[a].col_offset, blocks[a].rows).noalias() -= Ba * Hinv_gp;
                            Eigen::Matrix<double, 10, 3> Ba_Hinv = Eigen::Matrix<double, 10, 3>::Zero();
                            Ba_Hinv.topRows(blocks[a].rows).noalias() = Ba * H_pp_inv[j];
                            S.block(blocks[a].col_offset, blocks[a].col_offset, blocks[a].rows, blocks[a].rows).noalias() -=
                                Ba_Hinv.topRows(blocks[a].rows) * Ba.transpose();
                            for (size_t b = a + 1; b < blocks.size(); ++b) {
                                const auto Bb = blocks[b].block.topRows(blocks[b].rows);
                                const Eigen::MatrixXd prod = Ba_Hinv.topRows(blocks[a].rows) * Bb.transpose();
                                S.block(blocks[a].col_offset, blocks[b].col_offset, blocks[a].rows, blocks[b].rows) -= prod;
                                S.block(blocks[b].col_offset, blocks[a].col_offset, blocks[b].rows, blocks[a].rows) -= prod.transpose();
                            }
                        }
                    }
                }

                Eigen::VectorXd dx_c(dim_c);
                if (dim_c > 0) {
                    Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
                    if (ldlt.info() != Eigen::Success) {
                        lambda *= 5.0;
                        continue;
                    }
                    dx_c = ldlt.solve(rhs);
                    if (!dx_c.allFinite()) {
                        lambda *= 5.0;
                        continue;
                    }
                }

                // Apply candidate update.
                auto cand_cams = problem.cameras;
                auto cand_poses = problem.poses_rw;
                auto cand_pts = problem.points_w;

                if (ext_offset >= 0) {
                    Eigen::Matrix<double, 6, 1> xi = Eigen::Matrix<double, 6, 1>::Zero();
                    xi.head<3>() = dx_c.segment<3>(ext_offset);
                    if (ext_dim == 6)
                        xi.tail<3>() = dx_c.segment<3>(ext_offset + 3);
                    const engine::SE3 T_old{cand_cams[1].R_sr, cand_cams[1].t_sr};
                    const engine::SE3 T_new = engine::expSE3(xi) * T_old;
                    cand_cams[1].R_sr = T_new.R;
                    if (ext_dim == 6) {
                        cand_cams[1].t_sr = T_new.t;
                        if (opts.enforce_opposing_lens_halfspace && cand_cams[1].R_sr(2, 2) < -0.5) {
                            Eigen::Vector3d c1_in_c0 = -(cand_cams[1].R_sr.transpose() * cand_cams[1].t_sr);
                            if (opts.max_opposing_lateral_baseline > 0.0) {
                                c1_in_c0.x() = std::clamp(c1_in_c0.x(), -opts.max_opposing_lateral_baseline,
                                                          opts.max_opposing_lateral_baseline);
                                c1_in_c0.y() = std::clamp(c1_in_c0.y(), -opts.max_opposing_lateral_baseline,
                                                          opts.max_opposing_lateral_baseline);
                            }
                            const double min_z = (opts.max_opposing_axial_baseline > 0.0)
                                                     ? -opts.max_opposing_axial_baseline
                                                     : -std::numeric_limits<double>::infinity();
                            c1_in_c0.z() = std::clamp(c1_in_c0.z(), min_z, 0.0);
                            cand_cams[1].t_sr = -(cand_cams[1].R_sr * c1_in_c0);
                        }
                        if (opts.max_extrinsic_trans_norm > 0.0) {
                            const double t_norm = cand_cams[1].t_sr.norm();
                            if (t_norm > opts.max_extrinsic_trans_norm)
                                cand_cams[1].t_sr *= (opts.max_extrinsic_trans_norm / t_norm);
                        }
                    }
                }
                bool intr_ok = true;
                for (unsigned s = 0; s < 2; ++s) {
                    if (intr_offset[s] < 0)
                        continue;
                    const int off = intr_offset[s];
                    auto& c = cand_cams[s].calibration;
                    c.camera_matrix(0, 0) += dx_c(off + 0);
                    c.camera_matrix(1, 1) += dx_c(off + 1);
                    c.camera_matrix(0, 2) += dx_c(off + 2);
                    c.camera_matrix(1, 2) += dx_c(off + 3);
                    lens_k_mut(c, 0) += dx_c(off + 4);
                    lens_k_mut(c, 1) += dx_c(off + 5);
                    if (opts.optimize_k3_k4) {
                        lens_k_mut(c, 2) += dx_c(off + 6);
                        lens_k_mut(c, 3) += dx_c(off + 7);
                    }
                    if (intr_dim[s] >= 10) {
                        c.theta_tangential[0] += dx_c(off + 8);
                        c.theta_tangential[1] += dx_c(off + 9);
                    }
                    if (!thetaIntrinsicsPhysicallyValid(cand_cams[s])) {
                        intr_ok = false;
                        break;
                    }
                }
                if (!intr_ok) {
                    lambda *= 5.0;
                    continue;
                }
                for (size_t p = 1; p < n_poses; ++p) {
                    if (pose_offset[p] < 0)
                        continue;
                    const Eigen::Matrix<double, 6, 1> xi = dx_c.segment<6>(pose_offset[p]);
                    cand_poses[p] = engine::expSE3(xi) * cand_poses[p];
                }
                if (opts.optimize_points) {
                    for (size_t j = 0; j < n_points; ++j) {
                        if (!pt_active[j])
                            continue;
                        Eigen::Vector3d rhs_p = g_p[j];
                        for (const auto& blk : H_cp[j])
                            rhs_p.noalias() -= blk.block.topRows(blk.rows).transpose() * dx_c.segment(blk.col_offset, blk.rows);
                        const Eigen::Vector3d dx_p = H_pp_inv[j] * rhs_p;
                        if (dx_p.allFinite())
                            cand_pts[j] += dx_p;
                    }
                }

                double cand_cost = 0.0, cand_rmse = 0.0;
                std::array<double, 2> cand_med{0.0, 0.0}, cand_p90{0.0, 0.0};
                std::array<size_t, 2> cand_cnt{0, 0}, cand_dropped{0, 0};
                eval_state(cand_cams, cand_poses, cand_pts, cand_cost, cand_rmse, cand_med, cand_p90,
                           cand_cnt, cand_dropped);

                const size_t prev_drop_total = curr_dropped[0] + curr_dropped[1];
                const size_t cand_drop_total = cand_dropped[0] + cand_dropped[1];
                if (std::isfinite(cand_cost) && cand_cost < curr_cost && cand_drop_total <= prev_drop_total) {
                    const double rel = (curr_cost - cand_cost) / std::max(1e-9, curr_cost);
                    problem.cameras = std::move(cand_cams);
                    problem.poses_rw = std::move(cand_poses);
                    problem.points_w = std::move(cand_pts);
                    curr_cost = cand_cost;
                    curr_dropped = cand_dropped;
                    res.final_rmse_px = cand_rmse;
                    res.median_reproj_px = cand_med;
                    res.p90_reproj_px = cand_p90;
                    res.inlier_observations = cand_cnt;
                    res.dropped_observations = cand_dropped;
                    res.iterations = iter + 1;
                    lambda = std::max(1e-7, lambda * 0.35);
                    step_accepted = true;
                    if (rel < 1e-6) {
                        res.converged = true;
                        return res;
                    }
                    break;
                }
                lambda = std::min(1e9, lambda * 5.0);
            }
            if (!step_accepted) {
                res.converged = true;
                break;
            }
        }
        return res;
    }

    nlohmann::json RigSelfCalibrationReport::toJson() const {
        return {
            {"performed", performed},
            {"mode", mode},
            {"sampled_pairs", sampled_pairs},
            {"active_pairs", active_pairs},
            {"cam0_keyframes", cam0_keyframes},
            {"cam0_landmarks", cam0_landmarks},
            {"cam1_localized_frames", cam1_localized_frames},
            {"cross_lens_landmarks", cross_lens_landmarks},
            {"cam1_triangulated_landmarks", cam1_triangulated_landmarks},
            {"selected_stream_assignment", selected_stream_assignment},
            {"elapsed_seconds", elapsed_seconds},
            {"median_reproj_px", median_reproj_px},
            {"p90_reproj_px", p90_reproj_px},
            {"extrinsic_rotation_deg", extrinsic_rotation_deg},
            {"extrinsic_baseline_norm", extrinsic_baseline_norm},
            {"extrinsic_baseline_ratio", extrinsic_baseline_ratio},
            {"baseline_zeroed", baseline_zeroed},
            {"written_rig_json", written_rig_json.empty() ? "" : core::path_to_utf8(written_rig_json)},
        };
    }

    void writeSelfCalibratedRigJson(const std::filesystem::path& path,
                                    const rig::RigFrontendOptions& cameras,
                                    const RigSelfCalibrationReport& report) {
        if (!path.parent_path().empty())
            core::native_fs::create_directories(path.parent_path());

        const auto mat_to_json = [](const Eigen::Matrix3d& m) {
            return nlohmann::json{
                {m(0, 0), m(0, 1), m(0, 2)},
                {m(1, 0), m(1, 1), m(1, 2)},
                {m(2, 0), m(2, 1), m(2, 2)},
            };
        };

        nlohmann::json cams = nlohmann::json::array();
        for (unsigned s = 0; s < 2; ++s) {
            const auto& cam = cameras.cameras[s];
            const auto& c = cam.calibration;
            nlohmann::json entry = {
                {"profile_id", "self_calibrated_cam" + std::to_string(s)},
                {"stream_index", cam.video_stream_index},
                {"inverse_branch", cam.inverse_branch == rig::InverseBranch::PlusRoot    ? "plus"
                                   : cam.inverse_branch == rig::InverseBranch::MinusRoot ? "minus"
                                                                                         : "reject_ambiguous"},
                {"sensor_from_rig_rotation", mat_to_json(cam.R_sr)},
                {"sensor_from_rig_translation", {cam.t_sr.x(), cam.t_sr.y(), cam.t_sr.z()}},
                {"provenance", cam.provenance},
            };
            nlohmann::json lens_cal = {
                {"model", c.model == rig::LensModel::Insta360Unified    ? "Insta360Unified"
                          : c.model == rig::LensModel::ThetaPolynomial4 ? "ThetaPolynomial4"
                                                                        : "ThetaPolynomial5Tangential"},
                {"width", c.width},
                {"height", c.height},
                {"camera_matrix", mat_to_json(c.camera_matrix)},
                {"theta_max", c.theta_max},
                {"provenance", c.provenance},
            };
            if (c.model == rig::LensModel::Insta360Unified) {
                lens_cal["distortion_k1_k2_k3_p1_p2_xi"] = c.insta360_distortion;
            } else if (c.model == rig::LensModel::ThetaPolynomial4) {
                lens_cal["theta_polynomial4"] = c.theta_polynomial;
            } else {
                lens_cal["theta_polynomial5"] = c.theta_polynomial5;
                lens_cal["tangential_p1_p2"] = c.theta_tangential;
            }
            entry["lens_calibration"] = std::move(lens_cal);
            cams.push_back(std::move(entry));
        }

        nlohmann::json doc = {
            {"schema", "lichtfeld-rig-v1"},
            {"provenance", "self_calibrated_dual_fisheye"},
            {"source", "self_calibrated"},
            {"allow_zero_baseline", report.baseline_zeroed},
            {"scale_units", report.baseline_zeroed ? "concentric_zero_baseline" : "self_calibrated_scene_scale"},
            {"self_calibration", report.toJson()},
            {"cameras", std::move(cams)},
        };
        std::ofstream out(lfs::core::native_fs::native_path(path));
        out << doc.dump(2) << '\n';
        if (!out)
            throw std::runtime_error("Cannot write self-calibrated rig JSON: " + core::path_to_utf8(path));
    }

    RigSelfCalibrationResult selfCalibrateDualFisheyeRig(const Options& options,
                                                         const RecordingMetadata& metadata,
                                                         const SourceFrameClock clock,
                                                         std::stop_token stop,
                                                         const SelfCalibProgressCallback& progress_cb) {
        const auto t_start = Clock::now();
        const auto& tracks = metadata.report.at("video_tracks");
        if (tracks.size() != 2)
            throw std::invalid_argument("Dual-fisheye self-calibration requires exactly two video streams");

        const std::array<int, 2> stream_indices = {
            tracks.at(0).at("stream_index").get<int>(),
            tracks.at(1).at("stream_index").get<int>(),
        };
        const std::string input_kind = metadata.report.value("input_kind", std::string("video"));
        const bool is_dual_image_seq = (input_kind == "dual_image_sequence");

        RecordingLensProfile osmo_master, osmo_slave;
        const bool is_osmo_360 = !is_dual_image_seq && selectBestOsmoProfilePair(metadata, osmo_master, osmo_slave);

        const int w0 = tracks.at(0).value("width", 0);
        const int h0 = tracks.at(0).value("height", 0);
        const int w1 = tracks.at(1).value("width", 0);
        const int h1 = tracks.at(1).value("height", 0);
        const bool is_dual_fisheye_video =
            !is_dual_image_seq && !is_osmo_360 &&
            w0 > 0 && h0 > 0 && w1 > 0 && h1 > 0 && int64_t(w0) * h1 == int64_t(w1) * h0;

        if (!is_dual_image_seq && !is_osmo_360 && !is_dual_fisheye_video) {
            throw std::invalid_argument(
                "Automatic dual-fisheye self-calibration requires two matching video streams; "
                "provide an explicit .rig.json calibration file for this capture.");
        }

        const bool optimize_intrinsics = is_dual_image_seq || is_dual_fisheye_video;
        const std::string mode_name = is_dual_image_seq ? "image_sequence_fisheye"
                                      : is_osmo_360     ? "osmo360_extrinsics_verify"
                                                        : "dual_fisheye_video";

        LOG_INFO("Running dual-fisheye self-calibration bootstrap ({})...", mode_name);

        const auto window =
            sampleCalibrationWindow(options, metadata, clock, is_dual_image_seq, optimize_intrinsics, stop, progress_cb);
        if (window.pairs.size() < 12)
            throw std::runtime_error("Dual-fisheye self-calibration needs at least 12 active image pairs");

        if (progress_cb) {
            progress_cb(SelfCalibProgress{
                .state = "Calibrating rig",
                .message = "Detecting circular fisheye lens disks",
                .progress = 0.40,
            });
        }
        std::array<CircularDiskPrior, 2> disks;
        for (unsigned s = 0; s < 2; ++s)
            disks[s] = detectCircularFisheyeDisk(window.first_rgb[s], window.first_mask[s]);

        AssignmentEval winner;
        if (optimize_intrinsics) {
            std::array<rig::RigFrontendCamera, 2> init_cams;
            for (unsigned s = 0; s < 2; ++s) {
                const int src_w = tracks.at(s).at("width").get<int>();
                const int src_h = tracks.at(s).at("height").get<int>();
                auto& cam = init_cams[s];
                cam.video_stream_index = stream_indices[s];
                cam.inverse_branch = rig::InverseBranch::RejectAmbiguous;
                cam.image.scale_x = double(window.processing_width) / double(src_w);
                cam.image.scale_y = double(window.processing_height) / double(src_h);
                cam.image.offset_x = 0.5 * cam.image.scale_x - 0.5;
                cam.image.offset_y = 0.5 * cam.image.scale_y - 0.5;
                cam.image.output_width = window.processing_width;
                cam.image.output_height = window.processing_height;

                const double cx_nat = disks[s].valid ? (disks[s].cx / cam.image.scale_x) : 0.5 * double(src_w - 1);
                const double cy_nat = disks[s].valid ? (disks[s].cy / cam.image.scale_y) : 0.5 * double(src_h - 1);
                const double r_nat = disks[s].valid ? (disks[s].radius / cam.image.scale_x) : 0.48 * double(std::min(src_w, src_h));
                const double f_init = std::max(100.0, r_nat / 1.72);

                cam.calibration.model = rig::LensModel::ThetaPolynomial4;
                cam.calibration.width = src_w;
                cam.calibration.height = src_h;
                cam.calibration.camera_matrix << f_init, 0.0, cx_nat, 0.0, f_init, cy_nat, 0.0, 0.0, 1.0;
                cam.calibration.theta_polynomial = {0.0, 0.0, 0.0, 0.0};
                cam.calibration.theta_max =
                    computeMonotonicThetaMax4(cam.calibration.theta_polynomial, (r_nat + 12.0) / f_init, 1.98);
                cam.calibration.provenance =
                    is_dual_image_seq ? "Self-calibrated ThetaPolynomial4 from image sequence"
                                      : "Self-calibrated ThetaPolynomial4 from dual-fisheye video";
                cam.provenance = cam.calibration.provenance;
            }
            winner = runCalibrationPipelineForAssignment(
                window, init_cams, disks, {}, true, mode_name, 0, stop, progress_cb);
        } else {
            // Mode B: Osmo 360 factory ThetaPolynomial5Tangential profiles.
            // Empirically verify BOTH stream assignments (stream0=master,stream1=slave vs swapped)
            // and test factory cam_extri_q quaternion conventions alongside P3P estimates!
            auto parse_quat = [](const RecordingLensProfile& p) -> std::optional<Eigen::Quaterniond> {
                if (!p.raw_geometry.value("has_camera_rotation", false))
                    return std::nullopt;
                const auto& qv = p.raw_geometry.at("camera_rotation_wxyz");
                if (!qv.is_array() || qv.size() != 4)
                    return std::nullopt;
                Eigen::Quaterniond q(qv[0].get<double>(), qv[1].get<double>(), qv[2].get<double>(), qv[3].get<double>());
                if (!(q.norm() > 1e-8) || !q.coeffs().allFinite())
                    return std::nullopt;
                return q.normalized();
            };

            const auto q_m = parse_quat(osmo_master);
            const auto q_s = parse_quat(osmo_slave);
            auto make_factory_cands = [&](const std::optional<Eigen::Quaterniond>& q0,
                                          const std::optional<Eigen::Quaterniond>& q1) {
                std::vector<engine::SE3> cands;
                if (q0 && q1) {
                    const std::array<Eigen::Matrix3d, 4> rots = {
                        ((*q1) * q0->conjugate()).toRotationMatrix(),
                        (q1->conjugate() * (*q0)).toRotationMatrix(),
                        ((*q0) * q1->conjugate()).toRotationMatrix(),
                        (q0->conjugate() * (*q1)).toRotationMatrix(),
                    };
                    for (const auto& R : rots)
                        cands.push_back({engine::orthonormalizeSO3(R), Eigen::Vector3d::Zero()});
                }
                return cands;
            };

            const std::array<std::pair<RecordingLensProfile, RecordingLensProfile>, 2> assignments = {{
                {osmo_master, osmo_slave},
                {osmo_slave, osmo_master},
            }};

            std::vector<std::string> errors;
            for (int a = 0; a < 2; ++a) {
                if (stop.stop_requested())
                    throw std::runtime_error("Self-calibration cancelled");
                std::array<rig::RigFrontendCamera, 2> init_cams;
                init_cams[0] = recordingLensCamera(metadata, assignments[a].first.id, stream_indices[0],
                                                   window.processing_width, window.processing_height,
                                                   rig::InverseBranch::RejectAmbiguous);
                init_cams[1] = recordingLensCamera(metadata, assignments[a].second.id, stream_indices[1],
                                                   window.processing_width, window.processing_height,
                                                   rig::InverseBranch::RejectAmbiguous);
                const auto q0 = (a == 0) ? q_m : q_s;
                const auto q1 = (a == 0) ? q_s : q_m;
                const auto cands = make_factory_cands(q0, q1);
                auto trial = runCalibrationPipelineForAssignment(
                    window, init_cams, disks, cands, false, "osmo360_extrinsics_verify", a, stop, progress_cb);
                if (trial.success && (!winner.success || trial.score < winner.score)) {
                    winner = std::move(trial);
                } else if (!trial.success) {
                    errors.push_back("assignment " + std::to_string(a) + ": " + trial.failure_reason);
                }
            }
            if (!winner.success && !errors.empty()) {
                winner.failure_reason = errors[0];
                if (errors.size() > 1)
                    winner.failure_reason += "; " + errors[1];
            }
        }

        if (!winner.success) {
            throw std::runtime_error("Dual-fisheye self-calibration failed: " + winner.failure_reason);
        }

        winner.report.performed = true;
        winner.report.elapsed_seconds = std::chrono::duration<double>(Clock::now() - t_start).count();
        winner.cameras.canonical_features = true;

        const auto& c0 = winner.cameras.cameras[0].calibration;
        const auto& c1 = winner.cameras.cameras[1].calibration;
        const auto& t1 = winner.cameras.cameras[1].t_sr;
        LOG_INFO("Self-calibrated dual-fisheye rig ({}) in {:.2f}s: assignment={}, "
                 "cam0 f=({:.1f},{:.1f}) c=({:.1f},{:.1f}) med={:.3f}px, "
                 "cam1 f=({:.1f},{:.1f}) c=({:.1f},{:.1f}) med={:.3f}px, "
                 "cross_landmarks={}, axis_angle={:.2f}deg, t10=({:.4f},{:.4f},{:.4f})",
                 winner.report.mode, winner.report.elapsed_seconds, winner.report.selected_stream_assignment,
                 c0.camera_matrix(0, 0), c0.camera_matrix(1, 1), c0.camera_matrix(0, 2), c0.camera_matrix(1, 2),
                 winner.report.median_reproj_px[0],
                 c1.camera_matrix(0, 0), c1.camera_matrix(1, 1), c1.camera_matrix(0, 2), c1.camera_matrix(1, 2),
                 winner.report.median_reproj_px[1],
                 winner.report.cross_lens_landmarks, winner.report.extrinsic_rotation_deg,
                 t1.x(), t1.y(), t1.z());

        if (progress_cb) {
            progress_cb(SelfCalibProgress{
                .state = "Calibrating rig",
                .message = "Calibration complete, starting tracker",
                .progress = 0.92,
            });
        }
        return {std::move(winner.cameras), std::move(winner.report)};
    }

    namespace {
        bool hasLidarCalibrationProvenance(const rig::RigFrontendOptions& cameras) {
            auto contains_icase = [](const std::string& haystack, const std::string_view needle) {
                if (haystack.size() < needle.size())
                    return false;
                auto it = std::search(
                    haystack.begin(), haystack.end(), needle.begin(), needle.end(),
                    [](char a, char b) {
                        return std::tolower(static_cast<unsigned char>(a)) ==
                               std::tolower(static_cast<unsigned char>(b));
                    });
                return it != haystack.end();
            };
            for (const auto& cam : cameras.cameras) {
                for (const std::string* src : {&cam.provenance, &cam.calibration.provenance}) {
                    if (contains_icase(*src, "lidar") || contains_icase(*src, "tersus") ||
                        contains_icase(*src, "mvp_s1") || contains_icase(*src, "mvp-s1") ||
                        contains_icase(*src, "share_c1") || contains_icase(*src, "share c1")) {
                        return true;
                    }
                }
            }
            return false;
        }
    } // namespace

    bool refineRigCalibrationFromSlamMap(const engine::SlamMap& map,
                                         rig::RigFrontendOptions& cameras,
                                         const bool optimize_intrinsics,
                                         RigSelfCalibrationReport* report,
                                         std::stop_token stop,
                                         const bool factory_calibrated_priors,
                                         const uint8_t body_index,
                                         const RigCalibrationPolicy* policy) {
        if (stop.stop_requested())
            return false;

        // Ironclad protection: NEVER allow visual calibration polish to modify hardware/LiDAR-calibrated
        // rig extrinsics (e.g., Tersus MVP-S1 / SHARE C1).
        const bool is_lidar_rig =
            (policy && policy->provenance == RigCalibrationProvenance::LidarCalibrated) ||
            hasLidarCalibrationProvenance(cameras);
        const bool effective_opt_intr =
            policy ? policy->allow_intrinsics : (optimize_intrinsics && !is_lidar_rig);
        const bool effective_opt_rot =
            !is_lidar_rig && (policy ? policy->allow_extrinsic_rotation : true);
        const bool effective_factory_priors =
            policy ? policy->use_factory_priors : factory_calibrated_priors;
        if (is_lidar_rig && !effective_opt_intr) {
            LOG_INFO("Post-SLAM rig calibration polish skipped (LiDAR-calibrated rig extrinsics are locked)");
            return false;
        }
        if (!effective_opt_intr && !effective_opt_rot &&
            !(policy && policy->allow_extrinsic_translation && !is_lidar_rig)) {
            return false;
        }

        const unsigned sensor_base = unsigned(body_index) * 2u;
        SelfCalibProblem problem;
        SelfCalibProblem val_problem;
        problem.cameras = cameras.cameras;
        val_problem.cameras = cameras.cameras;

        std::unordered_map<uint32_t, int> kf_to_pose;
        std::vector<uint32_t> sampled_kf_ids;
        std::vector<double> units_per_m_samples;
        size_t vi_imu_kfs = 0;
        size_t gps_kfs = 0;
        size_t near_cross_lens_count = 0;
        std::vector<engine::SE3> initial_poses;
        {
            std::lock_guard lock(map.mutex);
            std::vector<uint32_t> alive_kfs;
            alive_kfs.reserve(map.keyframe_order.size());
            for (const uint32_t id : map.keyframe_order) {
                if (const auto kf = map.getKeyframe(id);
                    kf && !kf->erased && kf->mono_camera_index == body_index) {
                    alive_kfs.push_back(id);
                    if (std::isfinite(kf->map_units_per_meter) && kf->map_units_per_meter > 0.0)
                        units_per_m_samples.push_back(kf->map_units_per_meter);
                    if (kf->motion.source && kf->motion.source->has_calibrated_accel &&
                        kf->motion.source->samples.size() >= 100)
                        ++vi_imu_kfs;
                    if (kf->motion.position_enu.has_value() ||
                        (kf->motion.gps_track && kf->motion.gps_track->samples.size() >= 6))
                        ++gps_kfs;
                }
            }
            if (alive_kfs.size() < 6)
                return false;

            // Sample contiguous short clusters of consecutive keyframes evenly across the trajectory
            // (preserving near-field sequential L1->L2 crossover tracks that directly observe physical
            // lens separation t_sr, R_sr, and focal/radial distortion while covering the full map).
            constexpr size_t kMaxSampledKfs = 180;
            constexpr size_t kClusterLen = 4;
            sampled_kf_ids.reserve(std::min(alive_kfs.size(), kMaxSampledKfs));
            if (alive_kfs.size() <= kMaxSampledKfs) {
                sampled_kf_ids = alive_kfs;
            } else {
                const size_t num_clusters = kMaxSampledKfs / kClusterLen;
                const size_t max_start = alive_kfs.size() - kClusterLen;
                std::unordered_set<uint32_t> seen_kf;
                seen_kf.reserve(kMaxSampledKfs);
                for (size_t c = 0; c < num_clusters; ++c) {
                    const size_t start = (num_clusters > 1) ? ((c * max_start) / (num_clusters - 1)) : 0;
                    for (size_t k = 0; k < kClusterLen && start + k < alive_kfs.size(); ++k) {
                        const uint32_t id = alive_kfs[start + k];
                        if (seen_kf.insert(id).second)
                            sampled_kf_ids.push_back(id);
                    }
                }
            }
            problem.poses_rw.reserve(sampled_kf_ids.size());
            for (const uint32_t id : sampled_kf_ids) {
                const auto kf = map.getKeyframe(id);
                if (!kf)
                    continue;
                kf_to_pose[id] = int(problem.poses_rw.size());
                problem.poses_rw.push_back(kf->pose_cw);
            }
            initial_poses = problem.poses_rw;
            val_problem.poses_rw = initial_poses;

            const size_t n_sampled_poses = problem.poses_rw.size();
            const int revisit_span_thresh = std::max<int>(8, int(n_sampled_poses / 4));
            const double scale_hint =
                units_per_m_samples.size() >= 4 ? quantileValue(std::vector<double>(units_per_m_samples), 0.5) : 1.0;

            struct LmCand {
                uint32_t id = 0;
                bool cross_lens = false;
                bool revisit = false;
                bool near_field = false;
                uint8_t primary_lens = 0;
                uint8_t radial_bin = 0; // 0=inner, 1=mid-inner, 2=mid-outer, 3=rim
                uint8_t sector_bin = 0; // 0..7 azimuth
                uint8_t pass_bin = 0;   // 0..3 trajectory quarter
                uint8_t dist_bin = 0;   // 0=near, 1=mid, 2=far
                double min_depth = 0.0;
                size_t obs_count = 0;
                Eigen::Vector3d pos = Eigen::Vector3d::Zero();
                std::vector<SelfCalibObservation> obs;
            };
            std::vector<LmCand> cands;
            cands.reserve(4096);
            std::vector<double> all_depths;
            all_depths.reserve(4096);
            for (const auto& [lm_id, lm] : map.landmarks) {
                if (!lm || lm->erased || lm->observations.size() < 2)
                    continue;
                bool seen0 = false, seen1 = false;
                int min_pose = std::numeric_limits<int>::max();
                int max_pose = -1;
                double min_depth = std::numeric_limits<double>::infinity();
                double max_norm_r = 0.0;
                double rep_az = 0.0;
                uint8_t rep_lens = 0;
                std::vector<SelfCalibObservation> obs;
                for (const auto& [kf_id, oidx] : lm->observations) {
                    const auto pit = kf_to_pose.find(kf_id);
                    if (pit == kf_to_pose.end())
                        continue;
                    const auto kf = map.getKeyframe(kf_id);
                    if (!kf || oidx >= kf->observations.size())
                        continue;
                    const auto& o = kf->observations[oidx];
                    if (o.sensor < sensor_base || o.sensor >= sensor_base + 2u)
                        continue;
                    const uint8_t local_lens = static_cast<uint8_t>(o.sensor - sensor_base);
                    if (local_lens == 0)
                        seen0 = true;
                    else
                        seen1 = true;
                    min_pose = std::min(min_pose, pit->second);
                    max_pose = std::max(max_pose, pit->second);
                    const double d = (problem.poses_rw[size_t(pit->second)] * lm->position).norm();
                    if (std::isfinite(d) && d > 1e-4)
                        min_depth = std::min(min_depth, d);
                    const auto& cam_cfg = cameras.cameras[local_lens];
                    if (cam_cfg.image.valid() && cam_cfg.calibration.width > 0 && cam_cfg.calibration.height > 0) {
                        const Eigen::Vector2d nat = cam_cfg.image.inverse(o.pixel);
                        const double dx = nat.x() - cam_cfg.calibration.camera_matrix(0, 2);
                        const double dy = nat.y() - cam_cfg.calibration.camera_matrix(1, 2);
                        const double half_dim = 0.5 * double(std::min(cam_cfg.calibration.width, cam_cfg.calibration.height));
                        const double rn = std::hypot(dx, dy) / std::max(1.0, half_dim);
                        if (std::isfinite(rn) && rn >= max_norm_r) {
                            max_norm_r = rn;
                            rep_az = std::atan2(dy, dx);
                            rep_lens = local_lens;
                        }
                    }
                    obs.push_back({pit->second, -1, local_lens, o.pixel, 1.0});
                }
                if (obs.size() < 2 || !std::isfinite(min_depth))
                    continue;
                const bool cross = seen0 && seen1;
                const bool revisit = (max_pose - min_pose) >= revisit_span_thresh;
                const uint8_t r_bin = static_cast<uint8_t>(std::clamp(int(max_norm_r * 4.0), 0, 3));
                const double az_norm = (rep_az + std::numbers::pi) / (2.0 * std::numbers::pi);
                const uint8_t s_bin = static_cast<uint8_t>(std::clamp(int(az_norm * 8.0), 0, 7));
                const uint8_t p_bin =
                    n_sampled_poses > 0
                        ? static_cast<uint8_t>(std::clamp(int((size_t(min_pose) * 4) / n_sampled_poses), 0, 3))
                        : uint8_t{0};
                all_depths.push_back(min_depth);
                cands.push_back(LmCand{
                    .id = lm_id,
                    .cross_lens = cross,
                    .revisit = revisit,
                    .near_field = min_depth <= 6.0 * scale_hint,
                    .primary_lens = rep_lens,
                    .radial_bin = r_bin,
                    .sector_bin = s_bin,
                    .pass_bin = p_bin,
                    .dist_bin = 1,
                    .min_depth = min_depth,
                    .obs_count = obs.size(),
                    .pos = lm->position,
                    .obs = std::move(obs),
                });
            }

            if (cands.size() < 80)
                return false;

            const double d_p33 = quantileValue(std::vector<double>(all_depths), 0.33);
            const double d_p66 = quantileValue(std::vector<double>(all_depths), 0.66);
            for (auto& c : cands) {
                c.dist_bin = (c.min_depth <= d_p33) ? 0 : ((c.min_depth <= d_p66) ? 1 : 2);
                if (c.cross_lens && c.near_field)
                    ++near_cross_lens_count;
            }

            // Balanced selection up to kMaxPoints across near-field crossover, revisit tracks,
            // spatial/pass cells, radial bins (preserving rim), and angular sectors (Astra-3 P2).
            constexpr size_t kMaxPoints = 12000;
            std::vector<LmCand> selected_cands;
            if (cands.size() <= kMaxPoints) {
                selected_cands = std::move(cands);
            } else {
                std::vector<uint8_t> taken(cands.size(), 0);
                selected_cands.reserve(kMaxPoints);

                auto select_balanced_group = [&](auto predicate, const size_t quota) {
                    if (quota == 0 || selected_cands.size() >= kMaxPoints)
                        return;
                    // Group by (lens, radial_bin, sector_bin, pass_bin) = 2 * 4 * 8 * 4 = 256 strata.
                    std::array<std::vector<size_t>, 256> strata;
                    for (size_t i = 0; i < cands.size(); ++i) {
                        if (taken[i] || !predicate(cands[i]))
                            continue;
                        const size_t key = (((size_t(cands[i].primary_lens) * 4u + cands[i].radial_bin) * 8u +
                                             cands[i].sector_bin) *
                                                4u +
                                            cands[i].pass_bin) &
                                           255u;
                        strata[key].push_back(i);
                    }
                    for (auto& bucket : strata) {
                        std::sort(bucket.begin(), bucket.end(), [&](size_t a, size_t b) {
                            if (cands[a].obs_count != cands[b].obs_count)
                                return cands[a].obs_count > cands[b].obs_count;
                            return cands[a].id < cands[b].id;
                        });
                    }
                    size_t added = 0;
                    const size_t limit = std::min(quota, kMaxPoints - selected_cands.size());
                    for (size_t round = 0; added < limit; ++round) {
                        bool any_in_round = false;
                        for (auto& bucket : strata) {
                            if (round < bucket.size() && added < limit) {
                                const size_t idx = bucket[round];
                                if (!taken[idx]) {
                                    taken[idx] = 1;
                                    selected_cands.push_back(std::move(cands[idx]));
                                    ++added;
                                    any_in_round = true;
                                }
                            }
                        }
                        if (!any_in_round)
                            break;
                    }
                };

                // Allocate balanced quotas: near-field crossover, revisit tracks, remaining cross-lens,
                // then single-lens across all radial/angular/pass strata.
                select_balanced_group([](const LmCand& c) { return c.cross_lens && c.near_field; }, kMaxPoints / 4);
                select_balanced_group([](const LmCand& c) { return c.revisit; }, kMaxPoints / 4);
                select_balanced_group([](const LmCand& c) { return c.cross_lens; }, kMaxPoints / 4);
                select_balanced_group([](const LmCand&) { return true; }, kMaxPoints);
            }

            // Deterministic stratified held-out validation split (~20% of landmarks across
            // lens x radial_bin x pass_bin x dist_bin) so before/after calibration acceptance
            // compares the EXACT SAME fixed unpruned validation population (Astra-3 P2).
            std::map<uint32_t, std::vector<size_t>> val_strata;
            for (size_t i = 0; i < selected_cands.size(); ++i) {
                const auto& c = selected_cands[i];
                const uint32_t key = (uint32_t(c.cross_lens ? 1 : 0) << 12) |
                                     (uint32_t(c.primary_lens) << 10) |
                                     (uint32_t(c.radial_bin) << 7) |
                                     (uint32_t(c.pass_bin) << 4) |
                                     uint32_t(c.dist_bin);
                val_strata[key].push_back(i);
            }
            std::vector<uint8_t> is_val(selected_cands.size(), 0);
            for (auto& [_, indices] : val_strata) {
                std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
                    return selected_cands[a].id < selected_cands[b].id;
                });
                // Reserve every 5th landmark in each stratum (starting at index 2 when >= 3) for validation.
                for (size_t k = 2; k < indices.size(); k += 5)
                    is_val[indices[k]] = 1;
            }
            // Guarantee non-empty validation set on smaller maps.
            size_t val_count = size_t(std::ranges::count(is_val, uint8_t{1}));
            if (val_count < 16 && selected_cands.size() >= 80) {
                for (size_t i = 0; i < selected_cands.size() && val_count < selected_cands.size() / 5; i += 5) {
                    if (!is_val[i]) {
                        is_val[i] = 1;
                        ++val_count;
                    }
                }
            }

            size_t cross_count = 0;
            problem.points_w.reserve(selected_cands.size() - val_count);
            val_problem.points_w.reserve(val_count);
            for (size_t i = 0; i < selected_cands.size(); ++i) {
                auto& c = selected_cands[i];
                if (c.cross_lens)
                    ++cross_count;
                auto& dst = is_val[i] ? val_problem : problem;
                const int pt_idx = int(dst.points_w.size());
                dst.points_w.push_back(c.pos);
                for (auto& o : c.obs) {
                    o.point_index = pt_idx;
                    dst.observations.push_back(o);
                }
            }
            if (problem.points_w.size() < 60 || problem.observations.size() < 180)
                return false;
            if (report && cross_count > report->cross_lens_landmarks)
                report->cross_lens_landmarks = cross_count;
        }

        const bool has_explicit_units = units_per_m_samples.size() >= 4;
        const double metric_units_per_meter =
            has_explicit_units ? quantileValue(std::move(units_per_m_samples), 0.5) : 1.0;
        const bool valid_metric_scale =
            std::isfinite(metric_units_per_meter) && metric_units_per_meter > 1e-3 && metric_units_per_meter < 1e3;
        const bool map_is_metric = valid_metric_scale && (has_explicit_units || vi_imu_kfs >= 12 || gps_kfs >= 6);

        const bool concentric = cameras.cameras[1].t_sr.norm() < 1e-4;
        const bool fixed_rig_provenance =
            cameras.cameras[1].provenance.find("fixed rig:") != std::string::npos &&
            cameras.cameras[1].provenance.find("self_calibrated_dual_fisheye") == std::string::npos;
        const bool user_locked_trans =
            is_lidar_rig || effective_factory_priors || (fixed_rig_provenance && !concentric) ||
            (policy && !policy->allow_extrinsic_translation);
        constexpr double kMaxMetricBaselineMeters = 0.08;
        const double max_metric_baseline = kMaxMetricBaselineMeters * metric_units_per_meter;
        // Require BOTH explicit sensor capability AND geometric near-field cross-lens baseline observability
        // before unlocking metric translation t_sr (Astra-3 P2).
        constexpr size_t kMinNearCrossLensForBaseline = 15;
        const bool baseline_observable = near_cross_lens_count >= kMinNearCrossLensForBaseline;
        const bool opposing_geometry = cameras.cameras[1].R_sr(2, 2) < -0.5;
        const bool capability_allows_metric_trans =
            policy ? policy->allow_extrinsic_translation
                   : (!effective_opt_intr || opposing_geometry);
        const bool bounded_metric_trans_polish =
            map_is_metric && !user_locked_trans && capability_allows_metric_trans && baseline_observable &&
            cameras.cameras[1].t_sr.norm() <= max_metric_baseline;
        const bool fix_trans = user_locked_trans || (concentric && !bounded_metric_trans_polish) ||
                               (!bounded_metric_trans_polish && !baseline_observable);
        const bool is_theta4 =
            cameras.cameras[0].calibration.model == rig::LensModel::ThetaPolynomial4 &&
            cameras.cameras[1].calibration.model == rig::LensModel::ThetaPolynomial4;
        const bool is_theta5 =
            cameras.cameras[0].calibration.model == rig::LensModel::ThetaPolynomial5Tangential &&
            cameras.cameras[1].calibration.model == rig::LensModel::ThetaPolynomial5Tangential;
        const bool can_opt_intr = effective_opt_intr && (is_theta4 || is_theta5);
        const bool can_opt_ext = !is_lidar_rig && (effective_opt_rot || !fix_trans);
        if (!can_opt_intr && !can_opt_ext)
            return false;

        // Preserve original calibrated reference priors across repeated polish passes when supplied.
        const rig::RigFrontendOptions& prior_ref =
            (policy && policy->reference_prior.has_value()) ? *policy->reference_prior : cameras;

        SelfCalibBaOptions opts;
        opts.optimize_intrinsics = can_opt_intr;
        opts.optimize_k3_k4 = can_opt_intr;
        opts.optimize_tangential = can_opt_intr && is_theta5;
        opts.optimize_extrinsics = can_opt_ext;
        opts.fix_extrinsic_translation = fix_trans;
        opts.optimize_poses = true;
        opts.optimize_points = true;
        opts.max_iterations = 40;
        opts.huber_delta_px = 2.0;
        const bool opposing_dual_fisheye = can_opt_ext && !fix_trans && opposing_geometry;
        if (opposing_dual_fisheye) {
            opts.enforce_opposing_lens_halfspace = true;
        }
        if (bounded_metric_trans_polish && can_opt_ext) {
            opts.use_extrinsic_trans_prior = true;
            opts.extrinsic_trans_prior = opposing_dual_fisheye ? Eigen::Vector3d::Zero() : prior_ref.cameras[1].t_sr;
            opts.extrinsic_trans_prior_sigma =
                Eigen::Vector3d(0.005, 0.005, opposing_dual_fisheye ? 0.025 : 0.020) * metric_units_per_meter;
            opts.max_extrinsic_trans_norm = max_metric_baseline;
            if (opposing_dual_fisheye) {
                opts.max_opposing_axial_baseline = 0.060 * metric_units_per_meter;
                opts.max_opposing_lateral_baseline = 0.015 * metric_units_per_meter;
            }
        }
        if (effective_factory_priors) {
            opts.use_intrinsic_regularization = can_opt_intr;
            opts.use_twin_lens_prior =
                can_opt_intr &&
                (cameras.cameras[0].calibration.width == cameras.cameras[1].calibration.width &&
                 cameras.cameras[0].calibration.height == cameras.cameras[1].calibration.height);
            opts.use_extrinsic_rot_prior = can_opt_ext;
            opts.extrinsic_rot_prior_tilt_only = false;
            opts.extrinsic_rot_prior = prior_ref.cameras[1].R_sr;
            opts.extrinsic_rot_prior_sigma_rad = 0.015;
            opts.use_principal_point_prior = can_opt_intr;
            opts.principal_point_prior_sigma_px = 4.0;
            for (unsigned s = 0; s < 2; ++s) {
                opts.principal_point_prior[s] = Eigen::Vector2d(
                    prior_ref.cameras[s].calibration.camera_matrix(0, 2),
                    prior_ref.cameras[s].calibration.camera_matrix(1, 2));
            }
        } else if (is_theta5 && can_opt_intr) {
            opts.use_intrinsic_regularization = true;
            opts.use_factory_k_prior = false;
            opts.k_prior_sigma = {0.80, 0.60, 0.35, 0.15};
            opts.high_order_k_reg = 1e-4;
            opts.aspect_ratio_sigma_px = 1.5;
            opts.use_twin_lens_prior =
                (cameras.cameras[0].calibration.width == cameras.cameras[1].calibration.width &&
                 cameras.cameras[0].calibration.height == cameras.cameras[1].calibration.height);
            opts.twin_focal_sigma_px = 6.0;
            opts.twin_k_sigma = {0.015, 0.012, 0.008, 0.004};
            opts.use_principal_point_prior = true;
            opts.principal_point_prior_sigma_px = 25.0;
            for (unsigned s = 0; s < 2; ++s) {
                opts.principal_point_prior[s] = Eigen::Vector2d(
                    prior_ref.cameras[s].calibration.camera_matrix(0, 2),
                    prior_ref.cameras[s].calibration.camera_matrix(1, 2));
            }
        } else if (concentric && can_opt_intr) {
            const Eigen::Matrix3d R_flip_y = Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
            const Eigen::Matrix3d R_flip_x = Eigen::DiagonalMatrix<double, 3>(1.0, -1.0, -1.0).toDenseMatrix();
            const double err_y = engine::logSO3(prior_ref.cameras[1].R_sr * R_flip_y.transpose()).norm();
            const double err_x = engine::logSO3(prior_ref.cameras[1].R_sr * R_flip_x.transpose()).norm();
            opts.use_intrinsic_regularization = true;
            opts.use_twin_lens_prior =
                (cameras.cameras[0].calibration.width == cameras.cameras[1].calibration.width &&
                 cameras.cameras[0].calibration.height == cameras.cameras[1].calibration.height);
            opts.use_extrinsic_rot_prior = can_opt_ext;
            opts.extrinsic_rot_prior_tilt_only = true;
            opts.extrinsic_rot_prior = (err_x < err_y) ? R_flip_x : R_flip_y;
            opts.extrinsic_rot_prior_sigma_rad = 0.008;
            opts.use_principal_point_prior = true;
            opts.principal_point_prior_sigma_px = 8.0;
            for (unsigned s = 0; s < 2; ++s) {
                opts.principal_point_prior[s] = Eigen::Vector2d(
                    prior_ref.cameras[s].calibration.camera_matrix(0, 2),
                    prior_ref.cameras[s].calibration.camera_matrix(1, 2));
            }
        }

        // Helper to score a fixed, unpruned held-out validation population holding cameras & poses fixed
        // and optimizing only validation 3D point coordinates (identical procedure before & after).
        const auto evaluate_fixed_validation = [&](const std::array<rig::RigFrontendCamera, 2>& eval_cams,
                                                   const std::vector<engine::SE3>& eval_poses) {
            SelfCalibProblem vp = val_problem;
            vp.cameras = eval_cams;
            vp.poses_rw = eval_poses;
            SelfCalibBaOptions vopts;
            vopts.optimize_intrinsics = false;
            vopts.optimize_extrinsics = false;
            vopts.optimize_poses = false;
            vopts.optimize_points = true;
            vopts.max_iterations = 8;
            vopts.huber_delta_px = 2.0;
            return optimizeRigSelfCalibrationBA(vp, vopts);
        };
        // Require an independent, stratified held-out validation split before accepting any polish.
        // Never fall back to in-sample validation scoring (Astra P1.7c).
        std::array<size_t, 2> val_lens_obs{0, 0};
        for (const auto& o : val_problem.observations) {
            if (o.lens < 2)
                ++val_lens_obs[o.lens];
        }
        const bool has_valid_holdout =
            val_problem.points_w.size() >= 16 && val_problem.observations.size() >= 40 &&
            val_lens_obs[0] >= 10 && val_lens_obs[1] >= 10;
        if (!has_valid_holdout) {
            LOG_INFO("Post-SLAM rig calibration polish abstained (insufficient held-out validation split: "
                     "{} pts, {} obs, lens0={}, lens1={})",
                     val_problem.points_w.size(), val_problem.observations.size(),
                     val_lens_obs[0], val_lens_obs[1]);
            return false;
        }
        const SelfCalibBaResult before_val = evaluate_fixed_validation(cameras.cameras, initial_poses);

        if (opposing_dual_fisheye) {
            Eigen::Vector3d c1_in_c0 = -(problem.cameras[1].R_sr.transpose() * problem.cameras[1].t_sr);
            if (opts.max_opposing_lateral_baseline > 0.0) {
                c1_in_c0.x() = std::clamp(c1_in_c0.x(), -opts.max_opposing_lateral_baseline,
                                          opts.max_opposing_lateral_baseline);
                c1_in_c0.y() = std::clamp(c1_in_c0.y(), -opts.max_opposing_lateral_baseline,
                                          opts.max_opposing_lateral_baseline);
            }
            const double min_z = (opts.max_opposing_axial_baseline > 0.0)
                                     ? -opts.max_opposing_axial_baseline
                                     : -std::numeric_limits<double>::infinity();
            c1_in_c0.z() = std::clamp(c1_in_c0.z(), min_z, 0.0);
            problem.cameras[1].t_sr = -(problem.cameras[1].R_sr * c1_in_c0);
        }

        // Prune gross outliers on the OPTIMIZATION population only (the held-out validation population
        // remains completely untouched and unpruned for fair before/after acceptance scoring).
        {
            const double pre_pass1_err_sq =
                opposing_dual_fisheye ? 225.0 : ((bounded_metric_trans_polish && concentric) ? 100.0 : 16.0);
            std::vector<SelfCalibObservation> clean;
            clean.reserve(problem.observations.size());
            std::vector<int> cnt(problem.points_w.size(), 0);
            for (const auto& obs : problem.observations) {
                const auto& cam = problem.cameras[obs.lens];
                const Eigen::Vector3d p_s = cam.R_sr * (problem.poses_rw[obs.pose_index] * problem.points_w[obs.point_index]) + cam.t_sr;
                Eigen::Vector2d uv;
                if (projectPixelOnly(cam, p_s, uv) && (uv - obs.pixel).squaredNorm() <= pre_pass1_err_sq) {
                    clean.push_back(obs);
                    ++cnt[obs.point_index];
                }
            }
            std::vector<SelfCalibObservation> kept;
            kept.reserve(clean.size());
            for (const auto& obs : clean)
                if (cnt[obs.point_index] >= 2)
                    kept.push_back(obs);
            if (kept.size() < 140)
                return false;
            problem.observations = std::move(kept);
        }

        if (can_opt_intr && can_opt_ext && !fix_trans && opposing_dual_fisheye) {
            auto stage1_opts = opts;
            stage1_opts.fix_extrinsic_translation = true;
            stage1_opts.max_iterations = 25;
            (void)optimizeRigSelfCalibrationBA(problem, stage1_opts);
        }

        (void)optimizeRigSelfCalibrationBA(problem, opts);

        // Second tight pass on optimization population after > 2.5 px outlier prune.
        {
            std::vector<SelfCalibObservation> clean;
            clean.reserve(problem.observations.size());
            std::vector<int> cnt(problem.points_w.size(), 0);
            for (const auto& obs : problem.observations) {
                const auto& cam = problem.cameras[obs.lens];
                const Eigen::Vector3d p_s = cam.R_sr * (problem.poses_rw[obs.pose_index] * problem.points_w[obs.point_index]) + cam.t_sr;
                Eigen::Vector2d uv;
                if (projectPixelOnly(cam, p_s, uv) && (uv - obs.pixel).squaredNorm() <= 6.25) {
                    clean.push_back(obs);
                    ++cnt[obs.point_index];
                }
            }
            std::vector<SelfCalibObservation> kept;
            kept.reserve(clean.size());
            for (const auto& obs : clean)
                if (cnt[obs.point_index] >= 2)
                    kept.push_back(obs);
            if (kept.size() >= 120)
                problem.observations = std::move(kept);
        }
        opts.max_iterations = 25;
        opts.huber_delta_px = 1.5;
        (void)optimizeRigSelfCalibrationBA(problem, opts);

        if (can_opt_intr) {
            constexpr double kThetaRimMarginPx = 32.0;
            std::array<double, 2> max_obs_r_nat{0.0, 0.0};
            auto scan_rim = [&](const std::vector<SelfCalibObservation>& obs_vec) {
                for (const auto& obs : obs_vec) {
                    if (obs.lens >= 2)
                        continue;
                    const auto& cam = problem.cameras[obs.lens];
                    if (!cam.image.valid())
                        continue;
                    const Eigen::Vector2d nat = cam.image.inverse(obs.pixel);
                    const Eigen::Vector2d c_nat(cam.calibration.camera_matrix(0, 2),
                                                cam.calibration.camera_matrix(1, 2));
                    const double r = (nat - c_nat).norm();
                    if (std::isfinite(r))
                        max_obs_r_nat[obs.lens] = std::max(max_obs_r_nat[obs.lens], r);
                }
            };
            scan_rim(problem.observations);
            scan_rim(val_problem.observations);
            for (unsigned s = 0; s < 2; ++s) {
                auto& cal = problem.cameras[s].calibration;
                const auto& prev_cal = prior_ref.cameras[s].calibration;
                const double f_min = std::min(cal.camera_matrix(0, 0), cal.camera_matrix(1, 1));
                const double prev_f = std::min(prev_cal.camera_matrix(0, 0), prev_cal.camera_matrix(1, 1));
                if (!(f_min > 1.0)) {
                    LOG_INFO("Post-SLAM rig calibration polish rejected (cam{} invalid focal f={:.3f})", s, f_min);
                    return false;
                }
                const double default_r_nat =
                    effective_factory_priors
                        ? 0.56 * double(std::max(cal.width, cal.height))
                        : 0.50 * double(std::min(cal.width, cal.height));
                const double r_nat_limit = std::max(default_r_nat + 16.0, max_obs_r_nat[s] + kThetaRimMarginPx);
                const double max_th = std::max((effective_factory_priors || is_theta5) ? 1.90 : 2.02, prev_cal.theta_max);
                cal.theta_max = (cal.model == rig::LensModel::ThetaPolynomial5Tangential)
                                    ? computeMonotonicThetaMax5(cal.theta_polynomial5, r_nat_limit / f_min, max_th)
                                    : computeMonotonicThetaMax4(cal.theta_polynomial, r_nat_limit / f_min, max_th);
                const double min_th = (effective_factory_priors || is_theta5) ? std::min(1.50, prev_cal.theta_max * 0.90) : 1.65;
                const double max_rel_f = effective_factory_priors ? 0.04 : (is_theta5 ? 0.06 : 0.12);
                if (!cal.valid() || !thetaIntrinsicsPhysicallyValid(problem.cameras[s]) ||
                    cal.theta_max < min_th ||
                    (prev_f > 10.0 && std::abs(f_min - prev_f) / prev_f > max_rel_f)) {
                    LOG_INFO("Post-SLAM rig calibration polish rejected (cam{} valid={}, theta_max={:.3f} vs {:.3f}, f={:.1f} vs {:.1f})",
                             s, cal.valid() ? 1 : 0, cal.theta_max, min_th, f_min, prev_f);
                    return false;
                }
            }
        }
        if (!problem.cameras[1].R_sr.allFinite() || !problem.cameras[1].t_sr.allFinite())
            return false;
        if (bounded_metric_trans_polish && problem.cameras[1].t_sr.norm() > max_metric_baseline + 1e-6)
            return false;
        if (opts.enforce_opposing_lens_halfspace && problem.cameras[1].R_sr(2, 2) < -0.5) {
            const Eigen::Vector3d c1_in_c0 = -(problem.cameras[1].R_sr.transpose() * problem.cameras[1].t_sr);
            if (c1_in_c0.z() > 1e-5) {
                LOG_INFO("Post-SLAM rig calibration polish rejected (non-physical opposing baseline z={:.4f})",
                         c1_in_c0.z());
                return false;
            }
        }

        // Score final candidate strictly on the EXACT SAME fixed, unpruned held-out validation population!
        const SelfCalibBaResult after_val = evaluate_fixed_validation(problem.cameras, problem.poses_rw);

        const size_t before_val_drops = before_val.dropped_observations[0] + before_val.dropped_observations[1];
        const size_t after_val_drops = after_val.dropped_observations[0] + after_val.dropped_observations[1];
        if (after_val_drops > before_val_drops) {
            LOG_INFO("Post-SLAM rig calibration polish rejected (validation dropped obs {} -> {})",
                     before_val_drops, after_val_drops);
            return false;
        }

        const double before_med = 0.5 * (before_val.median_reproj_px[0] + before_val.median_reproj_px[1]);
        const double after_med = 0.5 * (after_val.median_reproj_px[0] + after_val.median_reproj_px[1]);
        if (!(after_med > 0.0) || !(after_med < 2.0) || after_med > before_med + 0.05) {
            LOG_INFO("Post-SLAM rig calibration polish rejected (held-out val reproj {:.3f} -> {:.3f} px)",
                     before_med, after_med);
            return false;
        }

        if (can_opt_intr) {
            cameras.cameras[0].calibration = problem.cameras[0].calibration;
            cameras.cameras[1].calibration = problem.cameras[1].calibration;
        }
        if (can_opt_ext && effective_opt_rot)
            cameras.cameras[1].R_sr = engine::orthonormalizeSO3(problem.cameras[1].R_sr);
        if (can_opt_ext && !fix_trans)
            cameras.cameras[1].t_sr = problem.cameras[1].t_sr;

        if (report) {
            report->median_reproj_px = after_val.median_reproj_px;
            report->p90_reproj_px = after_val.p90_reproj_px;
            const Eigen::AngleAxisd aa(cameras.cameras[1].R_sr);
            report->extrinsic_rotation_deg = aa.angle() * 180.0 / std::numbers::pi;
            if (can_opt_ext && !fix_trans) {
                const double b_norm = cameras.cameras[1].t_sr.norm();
                report->extrinsic_baseline_norm = b_norm;
                report->baseline_zeroed = (b_norm < 1e-4);
            }
        }
        LOG_INFO("Post-SLAM rig calibration polish (body {}): val reproj {:.3f}->{:.3f} px (cam0={:.3f}, cam1={:.3f}), "
                 "axis_angle={:.2f}deg, t10=({:.4f},{:.4f},{:.4f}), cam0 f=({:.1f},{:.1f}), cam1 f=({:.1f},{:.1f})",
                 unsigned(body_index), before_med, after_med, after_val.median_reproj_px[0], after_val.median_reproj_px[1],
                 Eigen::AngleAxisd(cameras.cameras[1].R_sr).angle() * 180.0 / std::numbers::pi,
                 cameras.cameras[1].t_sr.x(), cameras.cameras[1].t_sr.y(), cameras.cameras[1].t_sr.z(),
                 cameras.cameras[0].calibration.camera_matrix(0, 0),
                 cameras.cameras[0].calibration.camera_matrix(1, 1),
                 cameras.cameras[1].calibration.camera_matrix(0, 0),
                 cameras.cameras[1].calibration.camera_matrix(1, 1));
        return true;
    }

} // namespace lfs::slam
