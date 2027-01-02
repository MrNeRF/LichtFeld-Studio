/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "calibration.hpp"
#include "rig_camera.hpp"
#include "rig_camera_detail.hpp"
#include "rig_frontend.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lfs::slam::engine {

    // Unified camera/rig geometry model.
    // Supports:
    //  1. Monocular cameras (Pinhole, RadialTangential, or Fisheye), optionally multi-video with
    //     multiple distinct monocular calibrations.
    //  2. Calibrated dual-fisheye rigs (fromRig / fromRigBodies, 2 sensors per physical body
    //     using rig::LensCalibration; body b owns sensors {2*b, 2*b + 1}).
    //  3. Arbitrary N-camera rigid rigs (fromMultiCameraRig, N >= 1 synchronized lenses with
    //     per-sensor intrinsics and rigid extrinsics p_sensor = R_sr * p_rig + t_sr) solving one
    //     joint rigid rig pose per timestamp.
    class CameraModel {
    public:
        CameraModel() { initSingleSensorStorage(); }

        static CameraModel fromMono(const Calibration& cal) {
            CameraModel m;
            m.is_rig_ = false;
            m.multi_camera_rig_ = false;
            m.sensor_count_ = 1;
            m.mono_ = cal;
            m.mono_limit_ = computeMonotonicLimit(cal);
            m.mono_cameras_.resize(kMaxMonoCameras);
            m.mono_initial_cameras_.resize(kMaxMonoCameras);
            m.mono_limits_.resize(kMaxMonoCameras, 16.0);
            m.mono_cameras_[0] = cal;
            m.mono_initial_cameras_[0] = cal;
            m.mono_limits_[0] = m.mono_limit_;
            m.mono_count_.store(1, std::memory_order_release);
            m.resizeSensorStorage(1);
            m.width_[0] = cal.width;
            m.height_[0] = cal.height;
            m.focal_[0] = 0.5 * (cal.fx + cal.fy);
            m.R_sr_[0] = Eigen::Matrix3d::Identity();
            m.t_sr_[0] = Eigen::Vector3d::Zero();
            m.sensor_origin_in_rig_[0] = Eigen::Vector3d::Zero();
            m.sensor_active_[0] = true;
            return m;
        }

        // Registers a monocular calibration for multi-video captures.
        // Matches against both current (possibly BA-refined) and initial calibrations so
        // identical cameras in a multi-video rig share one camera model and refined intrinsics.
        // Safe to call concurrently with background readers because slots are pre-allocated and
        // published via release/acquire semantics on mono_count_.
        uint8_t addMonoCalibration(const Calibration& cal) {
            if (is_rig_)
                return 0;
            auto approx = [](const double a, const double b) {
                return std::abs(a - b) <= 1e-4 * std::max(1.0, std::max(std::abs(a), std::abs(b)));
            };
            auto matches = [&](const Calibration& existing) {
                return existing.model == cal.model && existing.width == cal.width &&
                       existing.height == cal.height && existing.device_serial == cal.device_serial &&
                       approx(existing.fx, cal.fx) && approx(existing.fy, cal.fy) &&
                       approx(existing.cx, cal.cx) && approx(existing.cy, cal.cy) &&
                       approx(existing.p1, cal.p1) && approx(existing.p2, cal.p2) &&
                       approx(existing.k[0], cal.k[0]) && approx(existing.k[1], cal.k[1]) &&
                       approx(existing.k[2], cal.k[2]) && approx(existing.k[3], cal.k[3]);
            };
            const size_t count = mono_count_.load(std::memory_order_acquire);
            for (size_t i = 0; i < count; ++i) {
                if (matches(mono_cameras_[i]) || matches(mono_initial_cameras_[i])) {
                    return static_cast<uint8_t>(i);
                }
            }
            if (count >= kMaxMonoCameras)
                throw std::runtime_error("Multi-video SLAM supports at most 255 distinct monocular camera models");
            if (mono_cameras_.size() < kMaxMonoCameras) {
                mono_cameras_.resize(kMaxMonoCameras);
                mono_initial_cameras_.resize(kMaxMonoCameras);
                mono_limits_.resize(kMaxMonoCameras, 16.0);
            }
            mono_cameras_[count] = cal;
            mono_initial_cameras_[count] = cal;
            mono_limits_[count] = computeMonotonicLimit(cal);
            if (count == 0) {
                mono_ = cal;
                mono_limit_ = mono_limits_[0];
                width_[0] = cal.width;
                height_[0] = cal.height;
                focal_[0] = 0.5 * (cal.fx + cal.fy);
            }
            mono_count_.store(count + 1, std::memory_order_release);
            return static_cast<uint8_t>(count);
        }

        void setMonoCalibration(const Calibration& cal, unsigned s = 0) {
            if (is_rig_ && !hybrid_)
                return;
            const double lim = computeMonotonicLimit(cal);
            const size_t count = mono_count_.load(std::memory_order_acquire);
            if (s == 0 && count == 0 && !hybrid_) {
                if (mono_cameras_.size() < kMaxMonoCameras) {
                    mono_cameras_.resize(kMaxMonoCameras);
                    mono_initial_cameras_.resize(kMaxMonoCameras);
                    mono_limits_.resize(kMaxMonoCameras, 16.0);
                }
                mono_cameras_[0] = cal;
                mono_initial_cameras_[0] = cal;
                mono_limits_[0] = lim;
                mono_count_.store(1, std::memory_order_release);
            } else if (s < count) {
                mono_cameras_[s] = cal;
                if (s < mono_limits_.size())
                    mono_limits_[s] = lim;
            }
            if (hybrid_ && s < mono_slot_to_sensor_.size()) {
                const unsigned sensor_idx = mono_slot_to_sensor_[s];
                if (sensor_idx < width_.size()) {
                    width_[sensor_idx] = cal.width;
                    height_[sensor_idx] = cal.height;
                    focal_[sensor_idx] = std::max(100.0, 0.5 * (cal.fx + cal.fy));
                }
            } else if (!is_rig_ && s == 0) {
                mono_ = cal;
                mono_limit_ = lim;
                width_[0] = cal.width;
                height_[0] = cal.height;
                focal_[0] = 0.5 * (cal.fx + cal.fy);
            }
        }

        static CameraModel fromRig(const rig::RigFrontendOptions& rig_opts) {
            return fromRigBodies({rig_opts});
        }

        // Constructs a multi-body dual-fisheye rig model where each physical body b owns
        // sensors {2*b, 2*b + 1} with independent intrinsics and inter-lens extrinsics.
        static CameraModel fromRigBodies(const std::vector<rig::RigFrontendOptions>& bodies) {
            if (bodies.empty())
                throw std::invalid_argument("Dual-fisheye rig requires at least one camera body");
            if (bodies.size() > 127)
                throw std::invalid_argument("Multi-body dual-fisheye rig supports at most 127 bodies");
            CameraModel m;
            m.is_rig_ = true;
            m.multi_camera_rig_ = false;
            m.sensor_count_ = static_cast<unsigned>(bodies.size() * 2u);
            m.rig_ = bodies[0];
            m.rig_bodies_ = bodies;
            m.rig_valid_.assign(m.sensor_count_, false);
            m.resizeSensorStorage(m.sensor_count_);
            for (size_t b = 0; b < bodies.size(); ++b) {
                const auto& rig_opts = bodies[b];
                for (unsigned lens = 0; lens < 2; ++lens) {
                    const unsigned s = static_cast<unsigned>(b * 2u + lens);
                    const auto& cam = rig_opts.cameras[lens];
                    m.width_[s] = cam.image.output_width > 0 ? cam.image.output_width : rig_opts.processing_width_per_camera;
                    m.height_[s] = cam.image.output_height > 0 ? cam.image.output_height : rig_opts.processing_height_per_camera;
                    const double fx = std::abs(cam.calibration.camera_matrix(0, 0) * cam.image.scale_x);
                    const double fy = std::abs(cam.calibration.camera_matrix(1, 1) * cam.image.scale_y);
                    m.focal_[s] = std::max(100.0, 0.5 * (fx + fy));
                    m.R_sr_[s] = cam.R_sr;
                    m.t_sr_[s] = cam.t_sr;
                    m.sensor_origin_in_rig_[s] = -cam.R_sr.transpose() * cam.t_sr;
                    m.sensor_active_[s] = rig_opts.uses_camera(lens);
                    m.rig_valid_[s] = cam.calibration.valid() && cam.image.valid();
                }
            }
            return m;
        }

        // Constructs an arbitrary N-camera rigid rig (N >= 1 synchronized lenses) solving one
        // joint rigid rig pose T_cw per timestamp across all active lenses.
        static CameraModel fromMultiCameraRig(const MultiCameraRigOptions& rig_opts) {
            if (rig_opts.sensors.empty())
                throw std::invalid_argument("Multi-camera rig requires at least one sensor");
            CameraModel m;
            m.is_rig_ = true;
            m.multi_camera_rig_ = true;
            m.sensor_count_ = static_cast<unsigned>(rig_opts.sensors.size());
            m.multi_rig_ = rig_opts;
            m.resizeSensorStorage(m.sensor_count_);
            m.multi_rig_limits_.resize(m.sensor_count_, 16.0);
            for (unsigned s = 0; s < m.sensor_count_; ++s) {
                const auto& sensor = rig_opts.sensors[s];
                const auto& cal = sensor.calibration;
                m.width_[s] = cal.width;
                m.height_[s] = cal.height;
                m.focal_[s] = std::max(100.0, 0.5 * (cal.fx + cal.fy));
                m.R_sr_[s] = sensor.R_sr;
                m.t_sr_[s] = sensor.t_sr;
                m.sensor_origin_in_rig_[s] = -sensor.R_sr.transpose() * sensor.t_sr;
                m.sensor_active_[s] = rig_opts.uses_sensor(s);
                m.multi_rig_limits_[s] = computeMonotonicLimit(cal);
            }
            return m;
        }

        // Returns a copy of this multi-camera rig model whose per-sensor extrinsics are set to
        // identity while preserving every sensor's intrinsics, bounds, and monotonic limits.
        // Used when solving per-sensor poses T_cw(t, s) directly in soft-rig refinement.
        [[nodiscard]] CameraModel withIdentityRigExtrinsics() const {
            CameraModel m = *this;
            for (unsigned s = 0; s < m.sensor_count_; ++s) {
                m.R_sr_[s] = Eigen::Matrix3d::Identity();
                m.t_sr_[s] = Eigen::Vector3d::Zero();
                m.sensor_origin_in_rig_[s] = Eigen::Vector3d::Zero();
                if (m.multi_camera_rig_ && s < m.multi_rig_.sensors.size()) {
                    m.multi_rig_.sensors[s].R_sr = Eigen::Matrix3d::Identity();
                    m.multi_rig_.sensors[s].t_sr = Eigen::Vector3d::Zero();
                }
            }
            return m;
        }

        void setMultiCameraRigExtrinsics(const unsigned s, const Eigen::Matrix3d& R_sr, const Eigen::Vector3d& t_sr) {
            if (!multi_camera_rig_ || s >= sensor_count_ || s >= multi_rig_.sensors.size())
                return;
            if (!R_sr.allFinite() || !t_sr.allFinite())
                return;
            R_sr_[s] = R_sr;
            t_sr_[s] = t_sr;
            sensor_origin_in_rig_[s] = -R_sr.transpose() * t_sr;
            multi_rig_.sensors[s].R_sr = R_sr;
            multi_rig_.sensors[s].t_sr = t_sr;
        }

        [[nodiscard]] const Calibration& multiCameraSensorCalibration(const unsigned s) const {
            return multi_rig_.sensors.at(s).calibration;
        }

        void setMultiCameraSensorCalibration(const unsigned s, const Calibration& cal) {
            if (!multi_camera_rig_ || s >= sensor_count_ || s >= multi_rig_.sensors.size())
                return;
            if (!std::isfinite(cal.fx) || !std::isfinite(cal.fy) || !(cal.fx > 10.0) || !(cal.fy > 10.0) ||
                !std::isfinite(cal.cx) || !std::isfinite(cal.cy))
                return;
            multi_rig_.sensors[s].calibration = cal;
            width_[s] = cal.width;
            height_[s] = cal.height;
            focal_[s] = std::max(100.0, 0.5 * (cal.fx + cal.fy));
            if (s < multi_rig_limits_.size())
                multi_rig_limits_[s] = computeMonotonicLimit(cal);
        }

        // Converts a multi-camera rig into a non-rig multi-camera model preserving exact 0..N-1
        // sensor slots without deduplicating identical calibrations, enabling joint per-sensor
        // pose + intrinsics BA in optimizeBundleAdjustment.
        [[nodiscard]] CameraModel asPerSensorMonoModel() const {
            if (!multi_camera_rig_ || sensor_count_ == 0 || multi_rig_.sensors.empty())
                return withIdentityRigExtrinsics();
            CameraModel m;
            m.is_rig_ = false;
            m.multi_camera_rig_ = false;
            m.sensor_count_ = 1;
            m.resizeSensorStorage(1);
            const size_t n = std::min<size_t>(sensor_count_, kMaxMonoCameras);
            m.mono_cameras_.resize(kMaxMonoCameras);
            m.mono_initial_cameras_.resize(kMaxMonoCameras);
            m.mono_limits_.resize(kMaxMonoCameras, 16.0);
            for (size_t s = 0; s < n; ++s) {
                const auto& cal = multi_rig_.sensors[s].calibration;
                m.mono_cameras_[s] = cal;
                m.mono_initial_cameras_[s] = cal;
                m.mono_limits_[s] = computeMonotonicLimit(cal);
            }
            m.mono_ = m.mono_cameras_[0];
            m.mono_limit_ = m.mono_limits_[0];
            m.width_[0] = m.mono_.width;
            m.height_[0] = m.mono_.height;
            m.focal_[0] = std::max(100.0, 0.5 * (m.mono_.fx + m.mono_.fy));
            m.mono_count_.store(n, std::memory_order_release);
            return m;
        }

        // Converts a mono or dual-fisheye rig CameraModel into a hybrid CameraModel that can hold
        // both 2-lens dual-fisheye rigid bodies and 1-sensor monocular cameras simultaneously.
        [[nodiscard]] CameraModel toHybrid() const {
            if (hybrid_)
                return *this;
            if (is_rig_ && multi_camera_rig_)
                throw std::invalid_argument("Multi-camera rigid rig cannot be converted to hybrid dual-fisheye + mono model");
            CameraModel m;
            m.is_rig_ = true;
            m.multi_camera_rig_ = false;
            m.hybrid_ = true;
            m.sensor_count_ = 0;
            m.mono_cameras_.resize(kMaxMonoCameras);
            m.mono_initial_cameras_.resize(kMaxMonoCameras);
            m.mono_limits_.resize(kMaxMonoCameras, 16.0);
            m.mono_count_.store(0, std::memory_order_release);
            m.width_.clear();
            m.height_.clear();
            m.focal_.clear();
            m.R_sr_.clear();
            m.t_sr_.clear();
            m.sensor_origin_in_rig_.clear();
            m.sensor_active_.clear();
            m.rig_valid_.clear();
            if (is_rig_) {
                for (const auto& body : rig_bodies_) {
                    (void)m.addHybridRigBody(body);
                }
            } else {
                const size_t n_mono = mono_count_.load(std::memory_order_acquire);
                for (size_t i = 0; i < n_mono; ++i) {
                    const Calibration* init_cal =
                        i < mono_initial_cameras_.size() ? &mono_initial_cameras_[i] : nullptr;
                    (void)m.addHybridMonoCamera(mono_cameras_[i], init_cal, /*deduplicate=*/false);
                }
            }
            return m;
        }

        // Appends a 2-lens dual-fisheye rigid body to a hybrid CameraModel.
        // Returns {body_index, first_sensor_index}.
        std::pair<uint8_t, unsigned> addHybridRigBody(const rig::RigFrontendOptions& rig_opts) {
            if (!hybrid_)
                throw std::logic_error("addHybridRigBody requires a hybrid CameraModel");
            if (hybrid_bodies_.size() >= kMaxMonoCameras || sensor_count_ + 2u > kMaxMonoCameras)
                throw std::runtime_error("Hybrid SLAM supports at most 255 bodies/sensors");
            const uint8_t body_idx = static_cast<uint8_t>(hybrid_bodies_.size());
            const unsigned sensor_begin = sensor_count_;
            const size_t rig_idx = rig_bodies_.size();
            if (rig_bodies_.empty())
                rig_ = rig_opts;
            rig_bodies_.push_back(rig_opts);
            hybrid_bodies_.push_back(HybridBodyDesc{
                .is_dual_fisheye = true,
                .sensor_begin = sensor_begin,
                .sensor_count = 2u,
                .rig_body_index = rig_idx,
                .mono_slot = 0,
            });
            for (unsigned lens = 0; lens < 2u; ++lens) {
                const auto& cam = rig_opts.cameras[lens];
                const int w = cam.image.output_width > 0 ? cam.image.output_width : rig_opts.processing_width_per_camera;
                const int h = cam.image.output_height > 0 ? cam.image.output_height : rig_opts.processing_height_per_camera;
                const double fx = std::abs(cam.calibration.camera_matrix(0, 0) * cam.image.scale_x);
                const double fy = std::abs(cam.calibration.camera_matrix(1, 1) * cam.image.scale_y);
                width_.push_back(w);
                height_.push_back(h);
                focal_.push_back(std::max(100.0, 0.5 * (fx + fy)));
                R_sr_.push_back(cam.R_sr);
                t_sr_.push_back(cam.t_sr);
                sensor_origin_in_rig_.push_back(-cam.R_sr.transpose() * cam.t_sr);
                sensor_active_.push_back(rig_opts.uses_camera(lens) ? 1u : 0u);
                rig_valid_.push_back(cam.calibration.valid() && cam.image.valid());
                hybrid_sensors_.push_back(HybridSensorDesc{
                    .body_index = body_idx,
                    .is_dual_fisheye = true,
                    .rig_body_index = rig_idx,
                    .rig_lens = lens,
                    .mono_slot = 0,
                });
            }
            sensor_count_ += 2u;
            return {body_idx, sensor_begin};
        }

        // Registers a 1-sensor monocular camera body in a hybrid CameraModel (deduplicating
        // identical calibrations when requested). Returns {body_index, sensor_index}.
        std::pair<uint8_t, unsigned> addHybridMonoCamera(const Calibration& cal,
                                                         const Calibration* initial_cal = nullptr,
                                                         const bool deduplicate = true) {
            if (!hybrid_)
                throw std::logic_error("addHybridMonoCamera requires a hybrid CameraModel");
            auto approx = [](const double a, const double b) {
                return std::abs(a - b) <= 1e-4 * std::max(1.0, std::max(std::abs(a), std::abs(b)));
            };
            auto matches = [&](const Calibration& existing) {
                return existing.model == cal.model && existing.width == cal.width &&
                       existing.height == cal.height && existing.device_serial == cal.device_serial &&
                       approx(existing.fx, cal.fx) && approx(existing.fy, cal.fy) &&
                       approx(existing.cx, cal.cx) && approx(existing.cy, cal.cy) &&
                       approx(existing.p1, cal.p1) && approx(existing.p2, cal.p2) &&
                       approx(existing.k[0], cal.k[0]) && approx(existing.k[1], cal.k[1]) &&
                       approx(existing.k[2], cal.k[2]) && approx(existing.k[3], cal.k[3]);
            };
            if (deduplicate) {
                for (size_t b = 0; b < hybrid_bodies_.size(); ++b) {
                    const auto& bd = hybrid_bodies_[b];
                    if (bd.is_dual_fisheye)
                        continue;
                    const size_t slot = bd.mono_slot;
                    if (matches(mono_cameras_[slot]) || matches(mono_initial_cameras_[slot])) {
                        return {static_cast<uint8_t>(b), bd.sensor_begin};
                    }
                }
            }
            const size_t slot = mono_count_.load(std::memory_order_acquire);
            if (slot >= kMaxMonoCameras || hybrid_bodies_.size() >= kMaxMonoCameras || sensor_count_ >= kMaxMonoCameras)
                throw std::runtime_error("Hybrid SLAM supports at most 255 camera bodies/sensors");
            if (mono_cameras_.size() < kMaxMonoCameras) {
                mono_cameras_.resize(kMaxMonoCameras);
                mono_initial_cameras_.resize(kMaxMonoCameras);
                mono_limits_.resize(kMaxMonoCameras, 16.0);
            }
            const uint8_t body_idx = static_cast<uint8_t>(hybrid_bodies_.size());
            const unsigned sensor_idx = sensor_count_;
            mono_cameras_[slot] = cal;
            mono_initial_cameras_[slot] = initial_cal ? *initial_cal : cal;
            mono_limits_[slot] = computeMonotonicLimit(cal);
            if (slot == 0) {
                mono_ = cal;
                mono_limit_ = mono_limits_[0];
            }
            mono_slot_to_sensor_.push_back(sensor_idx);
            hybrid_bodies_.push_back(HybridBodyDesc{
                .is_dual_fisheye = false,
                .sensor_begin = sensor_idx,
                .sensor_count = 1u,
                .rig_body_index = 0,
                .mono_slot = slot,
            });
            hybrid_sensors_.push_back(HybridSensorDesc{
                .body_index = body_idx,
                .is_dual_fisheye = false,
                .rig_body_index = 0,
                .rig_lens = 0,
                .mono_slot = slot,
            });
            width_.push_back(cal.width);
            height_.push_back(cal.height);
            focal_.push_back(std::max(100.0, 0.5 * (cal.fx + cal.fy)));
            R_sr_.push_back(Eigen::Matrix3d::Identity());
            t_sr_.push_back(Eigen::Vector3d::Zero());
            sensor_origin_in_rig_.push_back(Eigen::Vector3d::Zero());
            sensor_active_.push_back(1u);
            rig_valid_.push_back(false);
            sensor_count_ += 1u;
            mono_count_.store(slot + 1, std::memory_order_release);
            return {body_idx, sensor_idx};
        }

        [[nodiscard]] bool isRig() const { return is_rig_; }
        [[nodiscard]] bool isHybrid() const { return is_rig_ && hybrid_; }
        [[nodiscard]] bool isMultiCameraRig() const { return is_rig_ && multi_camera_rig_; }
        [[nodiscard]] bool isDualFisheyeSensor(const unsigned s) const {
            if (!is_rig_ || multi_camera_rig_)
                return false;
            if (hybrid_)
                return s < hybrid_sensors_.size() && hybrid_sensors_[s].is_dual_fisheye;
            return s < sensor_count_;
        }
        [[nodiscard]] bool isMonoSensor(const unsigned s) const {
            if (!is_rig_)
                return s < mono_count_.load(std::memory_order_acquire);
            if (hybrid_)
                return s < hybrid_sensors_.size() && !hybrid_sensors_[s].is_dual_fisheye;
            return false;
        }
        [[nodiscard]] size_t monoSlotForSensor(const unsigned s) const {
            if (!is_rig_)
                return size_t(s);
            if (hybrid_ && s < hybrid_sensors_.size() && !hybrid_sensors_[s].is_dual_fisheye)
                return hybrid_sensors_[s].mono_slot;
            return 0u;
        }
        [[nodiscard]] unsigned sensorForMonoSlot(const size_t slot) const {
            if (!is_rig_)
                return static_cast<unsigned>(slot);
            if (hybrid_ && slot < mono_slot_to_sensor_.size())
                return mono_slot_to_sensor_[slot];
            return 0u;
        }
        [[nodiscard]] size_t bodyCount() const {
            if (hybrid_)
                return hybrid_bodies_.size();
            if (is_rig_ && !multi_camera_rig_)
                return rig_bodies_.size();
            if (!is_rig_)
                return monoCameraCount();
            return 1u;
        }
        [[nodiscard]] bool bodyIsDualFisheye(const uint8_t b) const {
            if (hybrid_)
                return b < hybrid_bodies_.size() && hybrid_bodies_[b].is_dual_fisheye;
            return is_rig_ && !multi_camera_rig_;
        }
        [[nodiscard]] size_t bodyRigIndex(const uint8_t b) const {
            if (hybrid_ && b < hybrid_bodies_.size())
                return hybrid_bodies_[b].rig_body_index;
            return size_t(b);
        }
        [[nodiscard]] size_t bodyMonoSlot(const uint8_t b) const {
            if (hybrid_ && b < hybrid_bodies_.size())
                return hybrid_bodies_[b].mono_slot;
            return size_t(b);
        }
        [[nodiscard]] unsigned sensorCount() const { return sensor_count_; }
        [[nodiscard]] size_t rigBodyCount() const { return (is_rig_ && !multi_camera_rig_) ? rig_bodies_.size() : 0u; }
        [[nodiscard]] const rig::RigFrontendOptions& rigBodyOptions(const size_t body_index) const {
            return rig_bodies_.at(body_index);
        }
        [[nodiscard]] size_t rigBodyIndex(const unsigned s) const {
            if (hybrid_)
                return (s < hybrid_sensors_.size() && hybrid_sensors_[s].is_dual_fisheye) ? hybrid_sensors_[s].rig_body_index : 0u;
            return (is_rig_ && !multi_camera_rig_ && s < sensor_count_) ? (s / 2u) : 0u;
        }
        [[nodiscard]] bool sameRigidBody(const unsigned s1, const unsigned s2) const {
            if (!is_rig_ || s1 >= sensor_count_ || s2 >= sensor_count_)
                return false;
            if (hybrid_)
                return s1 < hybrid_sensors_.size() && s2 < hybrid_sensors_.size() &&
                       hybrid_sensors_[s1].body_index == hybrid_sensors_[s2].body_index;
            return multi_camera_rig_ || (s1 / 2u) == (s2 / 2u);
        }
        [[nodiscard]] std::pair<unsigned, unsigned> activeSensorRange(const uint8_t camera_or_body_index) const {
            if (!is_rig_) {
                const unsigned s = unsigned(camera_or_body_index);
                return {s, s + 1u};
            }
            if (hybrid_) {
                if (camera_or_body_index >= hybrid_bodies_.size())
                    return {0u, 0u};
                const auto& bd = hybrid_bodies_[camera_or_body_index];
                return {bd.sensor_begin, bd.sensor_begin + bd.sensor_count};
            }
            if (multi_camera_rig_ || rig_bodies_.size() <= 1)
                return {0u, sensor_count_};
            const size_t b = std::min<size_t>(camera_or_body_index, rig_bodies_.size() - 1);
            const unsigned base = static_cast<unsigned>(b * 2u);
            return {base, std::min(sensor_count_, base + 2u)};
        }
        [[nodiscard]] unsigned primarySensor(const uint8_t camera_or_body_index) const {
            const auto [s_begin, s_end] = activeSensorRange(camera_or_body_index);
            for (unsigned s = s_begin; s < s_end; ++s) {
                if (usesSensor(s))
                    return s;
            }
            return s_begin;
        }
        [[nodiscard]] unsigned effectiveSensor(unsigned obs_sensor, uint8_t mono_camera_index) const {
            return is_rig_ ? obs_sensor : unsigned(mono_camera_index);
        }
        [[nodiscard]] size_t monoCameraCount() const {
            return (!is_rig_ || hybrid_) ? mono_count_.load(std::memory_order_acquire) : 0u;
        }
        [[nodiscard]] bool usesSensor(unsigned s) const {
            return is_rig_ ? (s < sensor_count_ && s < sensor_active_.size() && sensor_active_[s])
                           : (s < mono_count_.load(std::memory_order_acquire));
        }
        [[nodiscard]] int width(unsigned s = 0) const {
            return is_rig_ ? width_[s] : monoCalibration(s).width;
        }
        [[nodiscard]] int height(unsigned s = 0) const {
            return is_rig_ ? height_[s] : monoCalibration(s).height;
        }
        [[nodiscard]] double focal(unsigned s = 0) const {
            if (is_rig_)
                return focal_[s];
            const auto& c = monoCalibration(s);
            return 0.5 * (c.fx + c.fy);
        }
        [[nodiscard]] const Eigen::Matrix3d& R_sr(unsigned s) const { return R_sr_[is_rig_ ? s : 0u]; }
        [[nodiscard]] const Eigen::Vector3d& t_sr(unsigned s) const { return t_sr_[is_rig_ ? s : 0u]; }
        [[nodiscard]] const Eigen::Vector3d& sensorOriginInRig(unsigned s) const {
            return sensor_origin_in_rig_[is_rig_ ? s : 0u];
        }
        [[nodiscard]] double baseline(unsigned s1, unsigned s2) const {
            if (!sameRigidBody(s1, s2))
                return 0.0;
            return (sensor_origin_in_rig_[s1] - sensor_origin_in_rig_[s2]).norm();
        }
        [[nodiscard]] double maxPairwiseBaseline() const {
            if (!is_rig_ || sensor_count_ < 2)
                return 0.0;
            double best = 0.0;
            for (unsigned i = 0; i < sensor_count_; ++i) {
                if (!usesSensor(i))
                    continue;
                for (unsigned j = i + 1; j < sensor_count_; ++j) {
                    if (!usesSensor(j) || !sameRigidBody(i, j))
                        continue;
                    best = std::max(best, (sensor_origin_in_rig_[i] - sensor_origin_in_rig_[j]).norm());
                }
            }
            return best;
        }
        // True when an N-camera rig has >= 2 active sensors on the same rigid body whose optical
        // axes share an overlapping forward viewing hemisphere (dot(z_i, z_j) > 0.15, i.e. < ~81 deg),
        // such as stereo pairs or fanned multi-camera rigs. Back-to-back 360 dual-fisheye
        // rigs (~180 deg apart) return false even across multiple physical bodies so full-sphere
        // cross-body descriptor matching is preserved.
        [[nodiscard]] bool hasOverlappingRigSensors() const {
            if (!is_rig_ || sensor_count_ < 2)
                return false;
            for (unsigned i = 0; i < sensor_count_; ++i) {
                if (!usesSensor(i))
                    continue;
                const Eigen::Vector3d zi = R_sr_[i].row(2).transpose();
                for (unsigned j = i + 1; j < sensor_count_; ++j) {
                    if (!usesSensor(j) || !sameRigidBody(i, j))
                        continue;
                    const Eigen::Vector3d zj = R_sr_[j].row(2).transpose();
                    if (zi.dot(zj) > 0.15)
                        return true;
                }
            }
            return false;
        }
        [[nodiscard]] const Calibration& monoCalibration(unsigned s = 0) const {
            if (is_rig_ && multi_camera_rig_ && s < multi_rig_.sensors.size())
                return multi_rig_.sensors[s].calibration;
            if (s < mono_count_.load(std::memory_order_acquire))
                return mono_cameras_[s];
            return mono_;
        }
        [[nodiscard]] const Calibration& monoInitialCalibration(unsigned s = 0) const {
            if (is_rig_ && multi_camera_rig_ && s < multi_rig_.sensors.size())
                return multi_rig_.sensors[s].calibration;
            if (s < mono_count_.load(std::memory_order_acquire) && s < mono_initial_cameras_.size())
                return mono_initial_cameras_[s];
            return mono_;
        }
        [[nodiscard]] const Calibration& monoCalibrationForSensor(unsigned s) const {
            if (hybrid_ && s < hybrid_sensors_.size() && !hybrid_sensors_[s].is_dual_fisheye)
                return monoCalibration(static_cast<unsigned>(hybrid_sensors_[s].mono_slot));
            return monoCalibration(s);
        }
        [[nodiscard]] const rig::RigFrontendOptions& rigOptions() const { return rig_; }
        [[nodiscard]] const MultiCameraRigOptions& multiCameraRigOptions() const { return multi_rig_; }
        [[nodiscard]] bool isFisheye(unsigned s = 0) const {
            if (!is_rig_)
                return monoCalibration(s).model == Calibration::Model::Fisheye;
            if (multi_camera_rig_)
                return s < multi_rig_.sensors.size() &&
                       multi_rig_.sensors[s].calibration.model == Calibration::Model::Fisheye;
            if (hybrid_) {
                if (s < hybrid_sensors_.size() && !hybrid_sensors_[s].is_dual_fisheye)
                    return monoCalibration(static_cast<unsigned>(hybrid_sensors_[s].mono_slot)).model ==
                           Calibration::Model::Fisheye;
                return s < hybrid_sensors_.size() && hybrid_sensors_[s].is_dual_fisheye;
            }
            return true;
        }

        [[nodiscard]] bool supportsWideHemisphere(unsigned s = 0) const {
            if (!is_rig_)
                return monoCalibration(s).supportsWideHemisphere();
            if (hybrid_ && s < hybrid_sensors_.size() && !hybrid_sensors_[s].is_dual_fisheye)
                return monoCalibration(static_cast<unsigned>(hybrid_sensors_[s].mono_slot)).supportsWideHemisphere();
            return false;
        }

        // Minimum cosine of bearing angle to consider a point in front of sensor.
        [[nodiscard]] double minViewingCosine(unsigned s = 0) const {
            if (!is_rig_)
                return monoCalibration(s).model == Calibration::Model::Fisheye ? 0.05 : 0.15;
            if (multi_camera_rig_)
                return isFisheye(s) ? 0.05 : 0.15;
            if (hybrid_ && s < hybrid_sensors_.size() && !hybrid_sensors_[s].is_dual_fisheye)
                return isFisheye(s) ? 0.05 : 0.15;
            return -0.35;
        }
        [[nodiscard]] double monotonicLimitForSensor(unsigned s = 0) const {
            return monotonicLimit(s);
        }

        // Unproject pixel in sensor s to unit bearing vector in sensor s frame.
        [[nodiscard]] std::optional<Eigen::Vector3d> unprojectSensor(unsigned s, const Eigen::Vector2d& pixel) const {
            if (!usesSensor(s))
                return std::nullopt;
            if (!is_rig_ || multi_camera_rig_ || (hybrid_ && !isDualFisheyeSensor(s))) {
                const auto& cal = monoCalibrationForSensor(s);
                const auto b = cal.bearing({pixel.x(), pixel.y()});
                if (!b)
                    return std::nullopt;
                Eigen::Vector3d out(b->x, b->y, b->z);
                const double n = out.norm();
                if (!out.allFinite() || n < 1e-12)
                    return std::nullopt;
                return out / n;
            }
            const size_t body_idx = hybrid_ ? hybrid_sensors_[s].rig_body_index : (s / 2u);
            const unsigned lens_idx = hybrid_ ? hybrid_sensors_[s].rig_lens : (s % 2u);
            if (s >= sensor_count_ || s >= rig_valid_.size() || !rig_valid_[s] || body_idx >= rig_bodies_.size())
                return std::nullopt;
            const auto& cam = rig_bodies_[body_idx].cameras[lens_idx];
            return rig::unproject(cam.calibration, pixel, cam.image, cam.inverse_branch);
        }

        // Unproject pixel in sensor s to unit ray direction in rig frame.
        [[nodiscard]] std::optional<Eigen::Vector3d> unprojectRig(unsigned s, const Eigen::Vector2d& pixel) const {
            const auto b = unprojectSensor(s, pixel);
            if (!b)
                return std::nullopt;
            return is_rig_ ? (R_sr_[s].transpose() * (*b)).normalized() : *b;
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
            if (!is_rig_ || multi_camera_rig_ || (hybrid_ && !isDualFisheyeSensor(s))) {
                return projectCalibration(monoCalibrationForSensor(s), monotonicLimit(s), p_s, uv, check_bounds, margin);
            }
            const size_t body_idx = hybrid_ ? hybrid_sensors_[s].rig_body_index : (s / 2u);
            const unsigned lens_idx = hybrid_ ? hybrid_sensors_[s].rig_lens : (s % 2u);
            if (s >= sensor_count_ || s >= rig_valid_.size() || !rig_valid_[s] || body_idx >= rig_bodies_.size())
                return false;
            const auto& cam = rig_bodies_[body_idx].cameras[lens_idx];
            const double norm = p_s.norm();
            if (!(norm > 1e-6))
                return false;
            const auto px =
                rig::detail::project_assuming_valid(cam.calibration, p_s / norm, cam.image, check_bounds, cam.inverse_branch);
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
            if (!is_rig_ || multi_camera_rig_ || (hybrid_ && !isDualFisheyeSensor(s))) {
                return projectCalibrationWithJacobian(monoCalibrationForSensor(s), monotonicLimit(s), p_s, uv, J_s, check_bounds);
            }

            // Dual-fisheye LensCalibration rig projection & Jacobian.
            const size_t body_idx = hybrid_ ? hybrid_sensors_[s].rig_body_index : (s / 2u);
            const unsigned lens_idx = hybrid_ ? hybrid_sensors_[s].rig_lens : (s % 2u);
            if (s >= sensor_count_ || s >= rig_valid_.size() || !rig_valid_[s] || body_idx >= rig_bodies_.size())
                return false;
            const auto& cam = rig_bodies_[body_idx].cameras[lens_idx];
            const double norm = p_s.norm();
            if (!(norm > 1e-6))
                return false;
            const auto px =
                rig::detail::project_assuming_valid(cam.calibration, p_s / norm, cam.image, check_bounds, cam.inverse_branch);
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
                const auto uv_p = rig::detail::project_assuming_valid(
                    cam.calibration, p_plus.normalized(), cam.image, false, cam.inverse_branch);
                const auto uv_m = rig::detail::project_assuming_valid(
                    cam.calibration, p_minus.normalized(), cam.image, false, cam.inverse_branch);
                if (!uv_p || !uv_m)
                    return false;
                J_s.col(axis) = (*uv_p - *uv_m) / (2.0 * eps);
            }
            return J_s.allFinite();
        }

    private:
        static constexpr size_t kMaxMonoCameras = 255;
        struct CopyableAtomicSize {
            std::atomic<size_t> value{0};
            CopyableAtomicSize() noexcept = default;
            CopyableAtomicSize(const CopyableAtomicSize& other) noexcept
                : value(other.value.load(std::memory_order_acquire)) {}
            CopyableAtomicSize(CopyableAtomicSize&& other) noexcept
                : value(other.value.load(std::memory_order_acquire)) {}
            CopyableAtomicSize& operator=(const CopyableAtomicSize& other) noexcept {
                value.store(other.value.load(std::memory_order_acquire), std::memory_order_release);
                return *this;
            }
            CopyableAtomicSize& operator=(CopyableAtomicSize&& other) noexcept {
                value.store(other.value.load(std::memory_order_acquire), std::memory_order_release);
                return *this;
            }
            size_t load(std::memory_order order = std::memory_order_seq_cst) const noexcept { return value.load(order); }
            void store(size_t v, std::memory_order order = std::memory_order_seq_cst) noexcept { value.store(v, order); }
        };

        void initSingleSensorStorage() { resizeSensorStorage(1); }

        void resizeSensorStorage(const size_t n) {
            width_.assign(n, 0);
            height_.assign(n, 0);
            focal_.assign(n, 500.0);
            R_sr_.assign(n, Eigen::Matrix3d::Identity());
            t_sr_.assign(n, Eigen::Vector3d::Zero());
            sensor_origin_in_rig_.assign(n, Eigen::Vector3d::Zero());
            sensor_active_.assign(n, false);
            if (n > 0)
                sensor_active_[0] = true;
        }

        // Precomputes the strict monotonic projection boundary to prevent polynomial fold-back:
        // - For Fisheye: maximum angle theta_max <= 1.85 rad (~106 deg half-FOV) where d(theta_d)/d(theta) > 0.05.
        // - For RadialTangential: maximum r_max^2 <= 16.0 where d(r * radial(r))/dr > 0.05.
        static double computeMonotonicLimit(const Calibration& cal) {
            if (cal.model == Calibration::Model::Fisheye) {
                double best_th = 0.0;
                const bool wide = cal.supportsWideHemisphere();
                const double kHardMax = wide ? 1.85 : 1.54;
                const int kSteps = wide ? 370 : 308;
                for (int i = 1; i <= kSteps; ++i) {
                    const double th = kHardMax * double(i) / double(kSteps);
                    const double t2 = th * th;
                    const double td = th * (1.0 + t2 * (cal.k[0] + t2 * (cal.k[1] + t2 * (cal.k[2] + t2 * cal.k[3]))));
                    const double dtd =
                        1.0 + t2 * (3.0 * cal.k[0] + t2 * (5.0 * cal.k[1] + t2 * (7.0 * cal.k[2] + t2 * 9.0 * cal.k[3])));
                    if (!std::isfinite(td) || !std::isfinite(dtd) || td <= 0.0 || dtd <= 0.05)
                        break;
                    best_th = th;
                }
                return std::max(0.1, best_th);
            }
            if (cal.model == Calibration::Model::RadialTangential) {
                double best_r = 0.0;
                constexpr double kHardMaxR = 4.0;
                constexpr int kSteps = 400;
                for (int i = 1; i <= kSteps; ++i) {
                    const double r = kHardMaxR * double(i) / double(kSteps);
                    const double r2 = r * r;
                    const double rad = 1.0 + r2 * (cal.k[0] + r2 * (cal.k[1] + r2 * cal.k[2]));
                    const double dr = 1.0 + r2 * (3.0 * cal.k[0] + r2 * (5.0 * cal.k[1] + r2 * 7.0 * cal.k[2]));
                    if (!std::isfinite(rad) || !std::isfinite(dr) || rad <= 0.05 || dr <= 0.05)
                        break;
                    best_r = r;
                }
                return std::max(0.01, best_r * best_r);
            }
            return 16.0;
        }

        [[nodiscard]] double monotonicLimit(unsigned s = 0) const {
            if (is_rig_ && multi_camera_rig_ && s < multi_rig_limits_.size())
                return multi_rig_limits_[s];
            if (hybrid_) {
                if (s < hybrid_sensors_.size() && !hybrid_sensors_[s].is_dual_fisheye) {
                    const size_t slot = hybrid_sensors_[s].mono_slot;
                    if (slot < mono_limits_.size())
                        return mono_limits_[slot];
                }
                return 16.0;
            }
            if (s < mono_count_.load(std::memory_order_acquire) && s < mono_limits_.size())
                return mono_limits_[s];
            return mono_limit_;
        }

        static bool projectCalibration(const Calibration& cal, const double mono_limit,
                                       const Eigen::Vector3d& p_s,
                                       Eigen::Vector2d& uv, bool check_bounds, double margin) {
            if (cal.supportsWideHemisphere()) {
                const double x = p_s.x(), y = p_s.y(), z = p_s.z();
                const double r_xy2 = x * x + y * y;
                const double norm2 = r_xy2 + z * z;
                if (!std::isfinite(norm2) || !(norm2 > 1e-12))
                    return false;
                const double r_xy = std::sqrt(r_xy2);
                const double theta = std::atan2(r_xy, z);
                if (!std::isfinite(theta) || theta > mono_limit)
                    return false;
                double dx = 0.0, dy = 0.0;
                if (r_xy > 1e-8 * std::sqrt(norm2)) {
                    const double t2 = theta * theta;
                    const double td =
                        theta * (1.0 + t2 * (cal.k[0] + t2 * (cal.k[1] + t2 * (cal.k[2] + t2 * cal.k[3]))));
                    const double scale = td / r_xy;
                    dx = x * scale;
                    dy = y * scale;
                } else {
                    if (!(z > 1e-8))
                        return false;
                    dx = x / z;
                    dy = y / z;
                }
                uv.x() = dx * cal.fx + cal.cx;
                uv.y() = dy * cal.fy + cal.cy;
                if (!uv.allFinite())
                    return false;
                if (check_bounds) {
                    return uv.x() >= margin && uv.x() <= double(cal.width) - 1.0 - margin &&
                           uv.y() >= margin && uv.y() <= double(cal.height) - 1.0 - margin;
                }
                return true;
            }
            if (p_s.z() <= 1e-6)
                return false;
            const double inv_z = 1.0 / p_s.z();
            double dx = p_s.x() * inv_z;
            double dy = p_s.y() * inv_z;
            const double r2 = dx * dx + dy * dy;
            if (cal.model == Calibration::Model::Fisheye && r2 > 1e-16) {
                const double r = std::sqrt(r2);
                const double theta = std::atan(r);
                if (theta > mono_limit)
                    return false;
                const double t2 = theta * theta;
                const double td = theta * (1.0 + t2 * (cal.k[0] + t2 * (cal.k[1] + t2 * (cal.k[2] + t2 * cal.k[3]))));
                const double scale = td / r;
                dx *= scale;
                dy *= scale;
            } else if (cal.model == Calibration::Model::RadialTangential) {
                if (r2 > mono_limit)
                    return false;
                const double radial = 1.0 + r2 * (cal.k[0] + r2 * (cal.k[1] + r2 * cal.k[2]));
                const double tx = 2.0 * cal.p1 * dx * dy + cal.p2 * (r2 + 2.0 * dx * dx);
                const double ty = cal.p1 * (r2 + 2.0 * dy * dy) + 2.0 * cal.p2 * dx * dy;
                dx = dx * radial + tx;
                dy = dy * radial + ty;
            }
            uv.x() = dx * cal.fx + cal.cx;
            uv.y() = dy * cal.fy + cal.cy;
            if (!uv.allFinite())
                return false;
            if (check_bounds) {
                return uv.x() >= margin && uv.x() <= double(cal.width) - 1.0 - margin &&
                       uv.y() >= margin && uv.y() <= double(cal.height) - 1.0 - margin;
            }
            return true;
        }

        static bool projectCalibrationWithJacobian(const Calibration& cal, const double mono_limit,
                                                   const Eigen::Vector3d& p_s,
                                                   Eigen::Vector2d& uv, Eigen::Matrix<double, 2, 3>& J_s,
                                                   bool check_bounds) {
            if (cal.supportsWideHemisphere()) {
                const double x = p_s.x(), y = p_s.y(), z = p_s.z();
                const double r_xy2 = x * x + y * y;
                const double norm2 = r_xy2 + z * z;
                if (!std::isfinite(norm2) || !(norm2 > 1e-12))
                    return false;
                const double norm = std::sqrt(norm2);
                const double r_xy = std::sqrt(r_xy2);
                const double theta = std::atan2(r_xy, z);
                if (!std::isfinite(theta) || theta > mono_limit)
                    return false;
                Eigen::Matrix<double, 2, 3> J_n;
                if (r_xy < 1e-8 * norm) {
                    if (!(z > 1e-8))
                        return false;
                    const double inv_z = 1.0 / z;
                    const double inv_z2 = inv_z * inv_z;
                    uv.x() = cal.fx * (x * inv_z) + cal.cx;
                    uv.y() = cal.fy * (y * inv_z) + cal.cy;
                    J_n << inv_z, 0.0, -x * inv_z2,
                        0.0, inv_z, -y * inv_z2;
                } else {
                    const double t2 = theta * theta;
                    const double td =
                        theta * (1.0 + t2 * (cal.k[0] + t2 * (cal.k[1] + t2 * (cal.k[2] + t2 * cal.k[3]))));
                    const double dtd_dth =
                        1.0 + t2 * (3.0 * cal.k[0] + t2 * (5.0 * cal.k[1] + t2 * (7.0 * cal.k[2] + t2 * 9.0 * cal.k[3])));
                    const double inv_r_xy = 1.0 / r_xy;
                    const double ux = x * inv_r_xy;
                    const double uy = y * inv_r_xy;
                    uv.x() = cal.fx * (td * ux) + cal.cx;
                    uv.y() = cal.fy * (td * uy) + cal.cy;
                    const double inv_norm2 = 1.0 / norm2;
                    const Eigen::RowVector3d dth_dp(z * ux * inv_norm2, z * uy * inv_norm2, -r_xy * inv_norm2);
                    const Eigen::RowVector3d dux_dp((uy * uy) * inv_r_xy, -(ux * uy) * inv_r_xy, 0.0);
                    const Eigen::RowVector3d duy_dp(-(ux * uy) * inv_r_xy, (ux * ux) * inv_r_xy, 0.0);
                    J_n.row(0) = (ux * dtd_dth) * dth_dp + td * dux_dp;
                    J_n.row(1) = (uy * dtd_dth) * dth_dp + td * duy_dp;
                }
                J_s.row(0) = cal.fx * J_n.row(0);
                J_s.row(1) = cal.fy * J_n.row(1);
                if (!uv.allFinite() || !J_s.allFinite())
                    return false;
                if (check_bounds) {
                    return uv.x() >= 0.0 && uv.x() <= double(cal.width) - 1.0 &&
                           uv.y() >= 0.0 && uv.y() <= double(cal.height) - 1.0;
                }
                return true;
            }
            if (p_s.z() <= 1e-6)
                return false;
            const double x = p_s.x(), y = p_s.y(), z = p_s.z();
            const double inv_z = 1.0 / z;
            const double inv_z2 = inv_z * inv_z;
            const double a = x * inv_z;
            const double b = y * inv_z;

            Eigen::Matrix<double, 2, 3> J_ab;
            J_ab << inv_z, 0.0, -x * inv_z2,
                0.0, inv_z, -y * inv_z2;

            if (cal.model == Calibration::Model::Pinhole) {
                uv.x() = cal.fx * a + cal.cx;
                uv.y() = cal.fy * b + cal.cy;
                J_s.row(0) = cal.fx * J_ab.row(0);
                J_s.row(1) = cal.fy * J_ab.row(1);
            } else if (cal.model == Calibration::Model::Fisheye) {
                const double r2 = a * a + b * b;
                if (r2 < 1e-14) {
                    uv.x() = cal.fx * a + cal.cx;
                    uv.y() = cal.fy * b + cal.cy;
                    J_s.row(0) = cal.fx * J_ab.row(0);
                    J_s.row(1) = cal.fy * J_ab.row(1);
                } else {
                    const double r = std::sqrt(r2);
                    const double theta = std::atan(r);
                    if (theta > mono_limit)
                        return false;
                    const double t2 = theta * theta;
                    const double td = theta * (1.0 + t2 * (cal.k[0] + t2 * (cal.k[1] + t2 * (cal.k[2] + t2 * cal.k[3]))));
                    const double dtd_dtheta = 1.0 + t2 * (3.0 * cal.k[0] + t2 * (5.0 * cal.k[1] + t2 * (7.0 * cal.k[2] + t2 * 9.0 * cal.k[3])));
                    const double dtheta_dr = 1.0 / (1.0 + r2);
                    const double scale = td / r;
                    const double dscale_dr = (dtd_dtheta * dtheta_dr * r - td) / r2;
                    const double c = dscale_dr / r;
                    uv.x() = cal.fx * (scale * a) + cal.cx;
                    uv.y() = cal.fy * (scale * b) + cal.cy;
                    Eigen::Matrix2d J_dist;
                    J_dist(0, 0) = scale + c * a * a;
                    J_dist(0, 1) = c * a * b;
                    J_dist(1, 0) = c * a * b;
                    J_dist(1, 1) = scale + c * b * b;
                    Eigen::Matrix<double, 2, 3> J_d = J_dist * J_ab;
                    J_s.row(0) = cal.fx * J_d.row(0);
                    J_s.row(1) = cal.fy * J_d.row(1);
                }
            } else { // RadialTangential
                const double r2 = a * a + b * b;
                if (r2 > mono_limit)
                    return false;
                const double k1 = cal.k[0], k2 = cal.k[1], k3 = cal.k[2];
                const double p1 = cal.p1, p2 = cal.p2;
                const double radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
                const double dradial_dr2 = k1 + r2 * (2.0 * k2 + 3.0 * r2 * k3);
                const double dx = a * radial + 2.0 * p1 * a * b + p2 * (r2 + 2.0 * a * a);
                const double dy = b * radial + p1 * (r2 + 2.0 * b * b) + 2.0 * p2 * a * b;
                uv.x() = cal.fx * dx + cal.cx;
                uv.y() = cal.fy * dy + cal.cy;
                Eigen::Matrix2d J_dist;
                J_dist(0, 0) = radial + 2.0 * a * a * dradial_dr2 + 2.0 * p1 * b + 6.0 * p2 * a;
                J_dist(0, 1) = 2.0 * a * b * dradial_dr2 + 2.0 * p1 * a + 2.0 * p2 * b;
                J_dist(1, 0) = 2.0 * a * b * dradial_dr2 + 2.0 * p1 * a + 2.0 * p2 * b;
                J_dist(1, 1) = radial + 2.0 * b * b * dradial_dr2 + 6.0 * p1 * b + 2.0 * p2 * a;
                Eigen::Matrix<double, 2, 3> J_d = J_dist * J_ab;
                J_s.row(0) = cal.fx * J_d.row(0);
                J_s.row(1) = cal.fy * J_d.row(1);
            }
            if (!uv.allFinite() || !J_s.allFinite())
                return false;
            if (check_bounds) {
                return uv.x() >= 0.0 && uv.x() <= double(cal.width) - 1.0 &&
                       uv.y() >= 0.0 && uv.y() <= double(cal.height) - 1.0;
            }
            return true;
        }

        struct HybridBodyDesc {
            bool is_dual_fisheye = false;
            unsigned sensor_begin = 0;
            unsigned sensor_count = 1;
            size_t rig_body_index = 0;
            size_t mono_slot = 0;
        };
        struct HybridSensorDesc {
            uint8_t body_index = 0;
            bool is_dual_fisheye = false;
            size_t rig_body_index = 0;
            unsigned rig_lens = 0;
            size_t mono_slot = 0;
        };

        bool is_rig_ = false;
        bool multi_camera_rig_ = false;
        bool hybrid_ = false;
        unsigned sensor_count_ = 1;
        Calibration mono_;
        double mono_limit_ = 16.0;
        std::vector<Calibration> mono_cameras_;
        std::vector<Calibration> mono_initial_cameras_;
        std::vector<double> mono_limits_;
        CopyableAtomicSize mono_count_;
        std::vector<HybridBodyDesc> hybrid_bodies_;
        std::vector<HybridSensorDesc> hybrid_sensors_;
        std::vector<unsigned> mono_slot_to_sensor_;
        rig::RigFrontendOptions rig_;
        std::vector<rig::RigFrontendOptions> rig_bodies_;
        std::vector<bool> rig_valid_;
        MultiCameraRigOptions multi_rig_;
        std::vector<double> multi_rig_limits_;
        std::vector<int> width_;
        std::vector<int> height_;
        std::vector<double> focal_;
        std::vector<Eigen::Matrix3d> R_sr_;
        std::vector<Eigen::Vector3d> t_sr_;
        std::vector<Eigen::Vector3d> sensor_origin_in_rig_;
        std::vector<uint8_t> sensor_active_;
    };

} // namespace lfs::slam::engine
