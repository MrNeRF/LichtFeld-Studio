/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "calibration.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "dji_wire.hpp"
#include "recording_metadata.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace lfs::slam {
    namespace {
        using namespace dji;

        bool isSupportedProjectionModel(const std::string_view model) {
            return model == "OPENCV_FISHEYE" || model == "PINHOLE" || model == "OPENCV";
        }

        // Resolve "projection_model" (strictly validated if present) with fallback to
        // "model" only when it holds a known projection model name so hardware metadata
        // fields like {"model": "ActionCam"} never break default PINHOLE parsing.
        std::string parseProjectionModelName(const nlohmann::json& j, const bool required) {
            if (const auto it = j.find("projection_model"); it != j.end()) {
                if (!it->is_string())
                    throw std::runtime_error("Calibration 'projection_model' must be a string");
                const auto model = it->get<std::string>();
                if (!isSupportedProjectionModel(model))
                    throw std::runtime_error("Supported calibration models: OPENCV_FISHEYE, PINHOLE, OPENCV");
                return model;
            }
            if (const auto it = j.find("model"); it != j.end() && it->is_string()) {
                const auto model = it->get<std::string>();
                if (isSupportedProjectionModel(model))
                    return model;
            }
            if (required)
                throw std::runtime_error("Calibration JSON requires 'projection_model' (or 'model' set to OPENCV_FISHEYE, PINHOLE, or OPENCV)");
            return "PINHOLE";
        }

        Calibration fromDji(std::string_view packet, int width, int height) {
            // DJI ProductMeta / ClipMeta wire field numbers, verified on Action 4.
            // Schema reference and supported product boundary: see README.md.
            const auto clip = field(packet, 1).bytes;
            const auto header = field(clip, 1).bytes;
            const auto product = field(header, 10).bytes;
            const auto schema = field(header, 1).bytes;
            const bool supported_action_cam =
                (schema == "dvtm_ac203.proto" && product == "DJI OsmoAction4") ||
                (schema == "dvtm_ac204.proto" && product == "DJI OsmoAction5 Pro");
            if (!supported_action_cam)
                throw std::runtime_error(
                    "Embedded calibration is supported for DJI Osmo Action 4 and Action 5 Pro. Choose a calibration file for this camera.");
            if (field(header, 7).integer || field(header, 8).integer)
                throw std::runtime_error("Encrypted or compressed DJI metadata is unsupported");
            const auto eis = field(clip, 9);
            if (!eis.number || field(eis.bytes, 1).integer != 0)
                throw std::runtime_error("Record with stabilization off to use the embedded DJI lens calibration.");
            const auto stream = field(field(packet, 2).bytes, 3).bytes;
            if (field(stream, 1).integer != static_cast<unsigned>(width) || field(stream, 2).integer != static_cast<unsigned>(height))
                throw std::runtime_error("DJI calibration dimensions do not match this video");
            const double focal = readFloat(field(field(clip, 8).bytes, 1).bytes);
            std::vector<double> distortion;
            for (const auto value : fields(field(clip, 3).bytes)) {
                if (value.number != 1)
                    continue;
                if (value.wire == 5) {
                    distortion.push_back(readFloat(value.bytes));
                } else if (value.wire == 2 && value.bytes.size() % 4 == 0) {
                    for (size_t i = 0; i < value.bytes.size(); i += 4)
                        distortion.push_back(readFloat(value.bytes.substr(i, 4)));
                }
            }
            if (distortion.size() != 4)
                throw std::runtime_error("This DJI recording has no usable fisheye calibration. Choose a calibration file or record a supported mode.");
            Calibration result;
            result.source = "Embedded DJI fisheye calibration";
            result.device_serial = parseDeviceSerial(header);
            result.centered_principal_point = true;
            result.model = Calibration::Model::Fisheye;
            result.width = width;
            result.height = height;
            result.fx = result.fy = focal;
            result.cx = width / 2.0;
            result.cy = height / 2.0;
            std::copy(distortion.begin(), distortion.end(), result.k.begin());
            if (!std::isfinite(focal) || focal <= 0 ||
                !std::all_of(result.k.begin(), result.k.end(), [](double value) { return std::isfinite(value); }))
                throw std::runtime_error("DJI calibration contains invalid focal length or distortion");
            return result;
        }
    } // namespace

    Calibration calibrationFromDjiPacket(std::string_view packet, int width, int height) {
        return fromDji(packet, width, height);
    }

    Calibration loadCalibration(const std::filesystem::path& video, const std::filesystem::path& supplied,
                                const int width, const int height, const CameraVendor vendor, const std::stop_token stop) {
        cameraVendorName(vendor);
        Calibration c;
        if (supplied.empty()) {
            const auto metadata = readRecordingMetadata(video, vendor, stop);
            if (!metadata.tracking_calibration)
                throw std::runtime_error(metadata.report.at("status").get<std::string>());
            c = *metadata.tracking_calibration;
        } else {
            // An explicit calibration file takes precedence over vendor metadata.
            std::ifstream input(lfs::core::native_fs::native_path(supplied));
            if (!input)
                throw std::runtime_error("Cannot open calibration JSON");
            const auto json = nlohmann::json::parse(input);
            const auto model = parseProjectionModelName(json, /*required=*/true);
            c.model = model == "OPENCV_FISHEYE" ? Calibration::Model::Fisheye
                      : model == "OPENCV"       ? Calibration::Model::RadialTangential
                                                : Calibration::Model::Pinhole;
            c.width = json.at("width").get<int>();
            c.height = json.at("height").get<int>();
            c.fx = json.at("fx").get<double>();
            c.fy = json.at("fy").get<double>();
            c.cx = json.at("cx").get<double>();
            c.cy = json.at("cy").get<double>();
            if (c.model == Calibration::Model::Fisheye) {
                if (json.contains("distortion_coefficients_k1_k2_k3_k4")) {
                    const auto coefficients = json.at("distortion_coefficients_k1_k2_k3_k4").get<std::vector<double>>();
                    if (coefficients.size() != 4)
                        throw std::runtime_error("Fisheye calibration requires four coefficients");
                    std::copy(coefficients.begin(), coefficients.end(), c.k.begin());
                } else if (json.contains("distortion_coeffs")) {
                    const auto coefficients = json.at("distortion_coeffs").get<std::vector<double>>();
                    if (coefficients.size() != 4)
                        throw std::runtime_error("Fisheye calibration requires four coefficients");
                    std::copy(coefficients.begin(), coefficients.end(), c.k.begin());
                } else if (json.contains("k1") || json.contains("k2") || json.contains("k3") || json.contains("k4")) {
                    for (size_t i = 0; i < 4; ++i)
                        c.k[i] = json.value("k" + std::to_string(i + 1), 0.0);
                } else {
                    throw std::runtime_error(
                        "Fisheye calibration requires distortion_coefficients_k1_k2_k3_k4, distortion_coeffs, or k1..k4");
                }
            } else if (c.model == Calibration::Model::RadialTangential) {
                for (size_t i = 0; i < 3; ++i)
                    c.k[i] = json.value("k" + std::to_string(i + 1), 0.0);
                c.p1 = json.value("p1", 0.0);
                c.p2 = json.value("p2", 0.0);
            }
            c.source = "Calibration file: " + core::path_to_utf8(supplied.filename());
            c.centered_principal_point = json.value("principal_point_source", "").find("Image center") != std::string::npos;
        }
        if (c.width != width || c.height != height)
            throw std::runtime_error("Calibration dimensions must match the original video dimensions");
        for (const double v : {c.fx, c.fy, c.cx, c.cy, c.k[0], c.k[1], c.k[2], c.k[3], c.p1, c.p2})
            if (!std::isfinite(v))
                throw std::runtime_error("Calibration contains a non-finite parameter");
        if (c.fx <= 0 || c.fy <= 0 || c.cx < 0 || c.cx > width || c.cy < 0 || c.cy > height)
            throw std::runtime_error("Invalid focal lengths or principal point in calibration");
        return c;
    }

    Calibration Calibration::scaled(const int new_width, const int new_height) const {
        auto c = *this;
        const double sx = double(new_width) / width, sy = double(new_height) / height;
        c.fx *= sx;
        c.fy *= sy;
        // swscale maps pixel centers, not the top left corner of each pixel.
        c.cx = (cx + 0.5) * sx - 0.5;
        c.cy = (cy + 0.5) * sy - 0.5;
        if (detected_cx >= 0.0 && detected_cy >= 0.0) {
            c.detected_cx = (detected_cx + 0.5) * sx - 0.5;
            c.detected_cy = (detected_cy + 0.5) * sy - 0.5;
        }
        c.width = new_width;
        c.height = new_height;
        return c;
    }

    std::optional<glm::dvec3> Calibration::bearing(const glm::dvec2 pixel) const {
        const glm::dvec2 d((pixel.x - cx) / fx, (pixel.y - cy) / fy);
        glm::dvec3 ray(d, 1.0);
        if (model == Model::Fisheye) {
            const double r = glm::length(d);
            if (r < 1e-12)
                return glm::dvec3(0, 0, 1);
            const bool wide = supportsWideHemisphere();
            const double max_theta = wide ? 1.85 : 1.56;
            double theta = std::min(r, wide ? 1.80 : 1.55);
            const int max_iters = wide ? 25 : 20;
            for (int i = 0; i < max_iters; ++i) {
                const double t2 = theta * theta;
                const double f = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - r;
                const double derivative = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
                if (derivative < 1e-6)
                    return std::nullopt;
                theta -= f / derivative;
                if (std::abs(f) < 1e-10)
                    break;
            }
            if (!std::isfinite(theta) || theta < 0.0 || theta >= max_theta)
                return std::nullopt;
            if (wide) {
                for (int step = 1; step <= 32; ++step) {
                    const double ts = theta * (double(step) / 32.0);
                    const double t2 = ts * ts;
                    const double dtd = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
                    if (!std::isfinite(dtd) || dtd <= 0.05)
                        return std::nullopt;
                }
            }
            ray = glm::dvec3(d * (std::sin(theta) / r), std::cos(theta));
        } else if (model == Model::RadialTangential) {
            glm::dvec2 u = d;
            for (int i = 0; i < 20; ++i) {
                const double r2 = glm::dot(u, u), radial = 1 + r2 * (k[0] + r2 * (k[1] + r2 * k[2]));
                if (radial < 1e-6)
                    return std::nullopt;
                const glm::dvec2 tangential(2 * p1 * u.x * u.y + p2 * (r2 + 2 * u.x * u.x),
                                            p1 * (r2 + 2 * u.y * u.y) + 2 * p2 * u.x * u.y);
                u = (d - tangential) / radial;
            }
            ray = glm::normalize(glm::dvec3(u, 1.0));
        } else {
            ray = glm::normalize(ray);
        }
        const auto check = project(ray);
        if (!check || glm::length(*check - pixel) > 0.01)
            return std::nullopt;
        return ray;
    }

    std::optional<glm::dvec2> Calibration::project(const glm::dvec3 point) const {
        if (supportsWideHemisphere()) {
            const double r_xy2 = point.x * point.x + point.y * point.y;
            const double n2 = r_xy2 + point.z * point.z;
            if (!std::isfinite(n2) || !(n2 > 1e-16))
                return std::nullopt;
            const double norm = std::sqrt(n2);
            const double r_xy = std::sqrt(r_xy2);
            const double theta = std::atan2(r_xy, point.z);
            if (!std::isfinite(theta) || theta < 0.0 || theta >= 1.85)
                return std::nullopt;
            for (int step = 1; step <= 32; ++step) {
                const double ts = theta * (double(step) / 32.0);
                const double t2 = ts * ts;
                const double dtd = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
                if (!std::isfinite(dtd) || dtd <= 0.05)
                    return std::nullopt;
            }
            glm::dvec2 d(0.0, 0.0);
            if (r_xy > 1e-8 * norm) {
                const double t2 = theta * theta;
                const double td = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
                d = glm::dvec2(point.x, point.y) * (td / r_xy);
            } else if (point.z <= 0.0) {
                return std::nullopt;
            } else {
                d = glm::dvec2(point.x, point.y) / point.z;
            }
            const glm::dvec2 pixel(d.x * fx + cx, d.y * fy + cy);
            if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y))
                return std::nullopt;
            return pixel;
        }
        if (point.z <= 1e-8)
            return std::nullopt;
        glm::dvec2 d = glm::dvec2(point) / point.z;
        const double r2 = glm::dot(d, d);
        if (model == Model::Fisheye && r2 > 1e-16) {
            const double r = std::sqrt(r2), theta = std::atan(r), t2 = theta * theta;
            d *= theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) / r;
        } else if (model == Model::RadialTangential) {
            const glm::dvec2 tangential(2 * p1 * d.x * d.y + p2 * (r2 + 2 * d.x * d.x),
                                        p1 * (r2 + 2 * d.y * d.y) + 2 * p2 * d.x * d.y);
            d = d * (1 + r2 * (k[0] + r2 * (k[1] + r2 * k[2]))) + tangential;
        }
        const glm::dvec2 pixel(d.x * fx + cx, d.y * fy + cy);
        if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y))
            return std::nullopt;
        return pixel;
    }

    namespace {
        Calibration parseSingleCalibrationJson(const nlohmann::json& j, const std::string& source_label) {
            Calibration c;
            const auto model = parseProjectionModelName(j, /*required=*/false);
            c.model = model == "OPENCV_FISHEYE" ? Calibration::Model::Fisheye
                      : model == "OPENCV"       ? Calibration::Model::RadialTangential
                                                : Calibration::Model::Pinhole;
            c.width = j.at("width").get<int>();
            c.height = j.at("height").get<int>();
            c.fx = j.at("fx").get<double>();
            c.fy = j.value("fy", c.fx);
            c.cx = j.value("cx", 0.5 * double(c.width));
            c.cy = j.value("cy", 0.5 * double(c.height));
            if (c.model == Calibration::Model::Fisheye) {
                if (j.contains("distortion_coefficients_k1_k2_k3_k4")) {
                    const auto coefficients = j.at("distortion_coefficients_k1_k2_k3_k4").get<std::vector<double>>();
                    if (coefficients.size() != 4)
                        throw std::runtime_error("Fisheye calibration requires four coefficients");
                    std::copy(coefficients.begin(), coefficients.end(), c.k.begin());
                } else {
                    for (size_t i = 0; i < 4; ++i)
                        c.k[i] = j.value("k" + std::to_string(i + 1), 0.0);
                }
            } else if (c.model == Calibration::Model::RadialTangential) {
                for (size_t i = 0; i < 3; ++i)
                    c.k[i] = j.value("k" + std::to_string(i + 1), 0.0);
                c.p1 = j.value("p1", 0.0);
                c.p2 = j.value("p2", 0.0);
            } else if (!j.contains("projection_model")) {
                const bool has_dist_fields =
                    j.contains("distortion_coefficients_k1_k2_k3_k4") ||
                    std::abs(j.value("k1", 0.0)) > 1e-12 || std::abs(j.value("k2", 0.0)) > 1e-12 ||
                    std::abs(j.value("k3", 0.0)) > 1e-12 || std::abs(j.value("k4", 0.0)) > 1e-12 ||
                    std::abs(j.value("p1", 0.0)) > 1e-12 || std::abs(j.value("p2", 0.0)) > 1e-12;
                if (has_dist_fields) {
                    LOG_WARN("Calibration '{}' defaulted to PINHOLE despite non-zero distortion fields; set \"projection_model\" to OPENCV or OPENCV_FISHEYE",
                             source_label);
                }
            }
            for (const double v : {c.fx, c.fy, c.cx, c.cy, c.k[0], c.k[1], c.k[2], c.k[3], c.p1, c.p2}) {
                if (!std::isfinite(v))
                    throw std::runtime_error("Multi-camera rig calibration contains a non-finite parameter");
            }
            if (c.width <= 0 || c.height <= 0 || c.fx <= 0.0 || c.fy <= 0.0)
                throw std::runtime_error("Multi-camera rig calibration contains invalid image dimensions or focal length");
            c.source = source_label;
            c.centered_principal_point = j.value("principal_point_source", "").find("Image center") != std::string::npos;
            return c;
        }

        Eigen::Matrix3d parseMatrix3x3(const nlohmann::json& j) {
            Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
            if (j.is_array() && j.size() == 3 && j[0].is_array() && j[0].size() == 3) {
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        R(r, c) = j[r][c].get<double>();
            } else if (j.is_array() && j.size() == 9) {
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        R(r, c) = j[r * 3 + c].get<double>();
            } else {
                throw std::runtime_error("Rotation matrix must be a 3x3 nested array or 9-element row-major array");
            }
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Eigen::Matrix3d U = svd.matrixU();
            Eigen::Matrix3d V = svd.matrixV();
            if ((U * V.transpose()).determinant() < 0.0)
                U.col(2) *= -1.0;
            return U * V.transpose();
        }

        void parseSensorExtrinsics(const nlohmann::json& j, Eigen::Matrix3d& R_sr, Eigen::Vector3d& t_sr) {
            R_sr = Eigen::Matrix3d::Identity();
            t_sr = Eigen::Vector3d::Zero();
            auto parse4x4 = [](const nlohmann::json& m, Eigen::Matrix3d& R, Eigen::Vector3d& t) {
                if (m.is_array() && m.size() == 4 && m[0].is_array() && m[0].size() == 4) {
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c)
                            R(r, c) = m[r][c].get<double>();
                        t[r] = m[r][3].get<double>();
                    }
                } else if (m.is_array() && m.size() == 16) {
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c)
                            R(r, c) = m[r * 4 + c].get<double>();
                        t[r] = m[r * 4 + 3].get<double>();
                    }
                } else {
                    throw std::runtime_error("4x4 transform matrix must be a 4x4 nested array or 16-element array");
                }
                Eigen::JacobiSVD<Eigen::Matrix3d> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
                Eigen::Matrix3d U = svd.matrixU();
                Eigen::Matrix3d V = svd.matrixV();
                if ((U * V.transpose()).determinant() < 0.0)
                    U.col(2) *= -1.0;
                R = U * V.transpose();
            };

            if (j.contains("T_sensor_from_rig")) {
                parse4x4(j.at("T_sensor_from_rig"), R_sr, t_sr);
                return;
            }
            if (j.contains("T_rig_from_sensor")) {
                Eigen::Matrix3d R_rs;
                Eigen::Vector3d t_rs;
                parse4x4(j.at("T_rig_from_sensor"), R_rs, t_rs);
                R_sr = R_rs.transpose();
                t_sr = -(R_sr * t_rs);
                return;
            }
            if (j.contains("R_sr")) {
                R_sr = parseMatrix3x3(j.at("R_sr"));
            } else if (j.contains("q_sr") && j.at("q_sr").is_array() && j.at("q_sr").size() == 4) {
                const auto& q = j.at("q_sr");
                Eigen::Quaterniond quat(q[0].get<double>(), q[1].get<double>(), q[2].get<double>(), q[3].get<double>());
                if (quat.norm() < 1e-8)
                    throw std::runtime_error("Sensor quaternion q_sr cannot be zero");
                R_sr = quat.normalized().toRotationMatrix();
            }
            if (j.contains("t_sr")) {
                const auto& t = j.at("t_sr");
                if (!t.is_array() || t.size() != 3)
                    throw std::runtime_error("Sensor translation t_sr must be a 3-element array");
                t_sr = Eigen::Vector3d(t[0].get<double>(), t[1].get<double>(), t[2].get<double>());
            } else if (j.contains("sensor_origin_in_rig")) {
                const auto& o = j.at("sensor_origin_in_rig");
                if (!o.is_array() || o.size() != 3)
                    throw std::runtime_error("sensor_origin_in_rig must be a 3-element array");
                const Eigen::Vector3d origin(o[0].get<double>(), o[1].get<double>(), o[2].get<double>());
                t_sr = -(R_sr * origin);
            }
            if (!R_sr.allFinite() || !t_sr.allFinite())
                throw std::runtime_error("Multi-camera rig extrinsics contain non-finite values");
        }
    } // namespace

    namespace {
        bool declaresCalibrationType(const nlohmann::json& json, const char* key, const char* type) {
            const auto field = json.find(key);
            return field != json.end() && *field == type;
        }

        const nlohmann::json* rigSensors(const nlohmann::json& json) {
            if (!json.is_object())
                return nullptr;
            for (const auto* key : {"cameras", "sensors"}) {
                const auto it = json.find(key);
                if (it != json.end() && it->is_array())
                    return &*it;
            }
            return nullptr;
        }

        bool isRigCalibration(const nlohmann::json* sensors) {
            if (!sensors || sensors->size() < 2)
                return false;
            const auto& first = sensors->front();
            return first.is_object() && first.contains("fx") && first.contains("width") && first.contains("height");
        }

        MultiCameraRigOptions parseRigCalibration(const nlohmann::json& j,
                                                  const nlohmann::json& sensors,
                                                  const std::filesystem::path& path) {
            MultiCameraRigOptions out;
            out.source = "Rig calibration file: " + core::path_to_utf8(path.filename());
            out.single_lens = j.value("single_lens", -1);
            out.sensors.reserve(sensors.size());
            for (size_t i = 0; i < sensors.size(); ++i) {
                const auto& cj = sensors[i];
                if (!cj.is_object())
                    throw std::runtime_error("Each camera entry in rig calibration JSON must be an object");
                MultiCameraRigSensor sensor;
                sensor.name = cj.value("name", "cam" + std::to_string(i));
                sensor.video_stream_index = cj.value("video_stream_index", int(i));
                sensor.active = cj.value("active", true);
                sensor.calibration = parseSingleCalibrationJson(cj, out.source + " [" + sensor.name + "]");
                parseSensorExtrinsics(cj, sensor.R_sr, sensor.t_sr);
                out.sensors.push_back(std::move(sensor));
            }
            return out;
        }
    } // namespace

    bool isMultiCameraRigCalibrationJson(const std::filesystem::path& path) {
        try {
            std::ifstream input(lfs::core::native_fs::native_path(path));
            if (!input)
                return false;
            const auto json = nlohmann::json::parse(input);
            return !declaresCalibrationType(json, "schema", "lichtfeld-rig-v1") &&
                   isRigCalibration(rigSensors(json));
        } catch (const std::exception& e) {
            LOG_DEBUG("JSON {} is not a multi-camera rig calibration: {}", core::path_to_utf8(path.filename()), e.what());
            return false;
        }
    }

    MultiCameraRigOptions loadMultiCameraRigCalibration(const std::filesystem::path& path) {
        std::ifstream input(lfs::core::native_fs::native_path(path));
        if (!input)
            throw std::runtime_error("Cannot open multi-camera rig calibration JSON");
        const auto json = nlohmann::json::parse(input);
        if (!json.is_object())
            throw std::runtime_error("Multi-camera rig calibration JSON must be an object");
        const auto* sensors = rigSensors(json);
        if (!sensors || sensors->empty())
            throw std::runtime_error("Multi-camera rig calibration JSON must contain a non-empty 'cameras' or 'sensors' array");
        return parseRigCalibration(json, *sensors, path);
    }

    std::optional<MultiCameraRigOptions> resolveMultiCameraRigCalibration(
        const std::filesystem::path& path, const std::vector<std::filesystem::path>& videos,
        bool* positional) {
        if (path.empty())
            return std::nullopt;
        std::ifstream input(lfs::core::native_fs::native_path(path));
        if (!input)
            throw std::runtime_error(LOCF("capture.err_rig_open", core::path_to_utf8(path)));
        const auto json = nlohmann::json::parse(input);
        // Dual-fisheye and embedded rigs have their own calibration loader.
        if (declaresCalibrationType(json, "schema", "lichtfeld-rig-v1"))
            return std::nullopt;
        const auto* sensors = rigSensors(json);
        if (!isRigCalibration(sensors)) {
            if (declaresCalibrationType(json, "rig_type", "multi_camera"))
                throw std::invalid_argument(LOC("capture.err_rig_invalid"));
            return std::nullopt;
        }
        auto rig = parseRigCalibration(json, *sensors, path);
        if (rig.sensors.size() != videos.size())
            throw std::invalid_argument(LOCF("capture.err_rig_count", rig.sensors.size(), videos.size()));

        // Keep videos in Capture order so clip indices retain their meaning.
        std::vector<size_t> clip_for_sensor;
        clip_for_sensor.reserve(videos.size());
        bool any_match = false;
        for (size_t i = 0; i < rig.sensors.size(); ++i) {
            const auto& name = rig.sensors[i].name;
            size_t match = videos.size();
            for (size_t clip = 0; clip < videos.size(); ++clip) {
                if (name != core::path_to_utf8(videos[clip].filename()) &&
                    name != core::path_to_utf8(videos[clip].stem()))
                    continue;
                if (match != videos.size())
                    throw std::invalid_argument(LOCF("capture.err_rig_duplicate", name));
                match = clip;
                any_match = true;
            }
            clip_for_sensor.push_back(match);
        }
        const bool use_position = !any_match;
        if (positional)
            *positional = use_position;
        if (use_position)
            return rig;

        auto ordered = rig;
        std::vector<bool> assigned(videos.size(), false);
        for (size_t i = 0; i < clip_for_sensor.size(); ++i) {
            const size_t clip = clip_for_sensor[i];
            if (clip == videos.size() || assigned[clip])
                throw std::invalid_argument(LOCF("capture.err_rig_match", rig.sensors[i].name));
            assigned[clip] = true;
            ordered.sensors[clip] = std::move(rig.sensors[i]);
            if (rig.single_lens == static_cast<int>(i))
                ordered.single_lens = static_cast<int>(clip);
        }
        return ordered;
    }

    CircularFisheyeDetection detectSingleLensCircularFisheye(
        const std::vector<core::Tensor>& rgb_frames) {
        CircularFisheyeDetection out;
        int w = 0;
        int h = 0;
        std::vector<core::Tensor> valid_frames;
        valid_frames.reserve(rgb_frames.size());
        for (const auto& f : rgb_frames) {
            if (!f.is_valid() || f.ndim() != 3 || f.shape()[2] != 3 || f.dtype() != core::DataType::UInt8)
                continue;
            const int fh = static_cast<int>(f.shape()[0]);
            const int fw = static_cast<int>(f.shape()[1]);
            if (fw < 64 || fh < 64)
                continue;
            if (w == 0) {
                w = fw;
                h = fh;
            } else if (fw != w || fh != h) {
                continue;
            }
            valid_frames.push_back(f.device() == core::Device::CPU ? f.contiguous() : f.cpu().contiguous());
        }
        if (valid_frames.empty() || w < 64 || h < 64)
            return out;

        const double min_dim = double(std::min(w, h));
        const double max_dim = double(std::max(w, h));
        if (max_dim / min_dim > 1.85)
            return out;

        std::vector<uint8_t> max_v(size_t(w) * size_t(h), 0);
        for (const auto& f : valid_frames) {
            const uint8_t* src = f.ptr<uint8_t>();
            for (size_t i = 0; i < max_v.size(); ++i) {
                const uint8_t m = std::max({src[3 * i], src[3 * i + 1], src[3 * i + 2]});
                if (m > max_v[i])
                    max_v[i] = m;
            }
        }

        const int patch = std::clamp(int(min_dim / 40.0), 8, 16);
        auto patch_max = [&](int x0, int y0) -> uint8_t {
            uint8_t mx = 0;
            const int x1 = std::min(w, x0 + patch);
            const int y1 = std::min(h, y0 + patch);
            for (int y = std::max(0, y0); y < y1; ++y) {
                const uint8_t* row = max_v.data() + size_t(y) * size_t(w);
                for (int x = std::max(0, x0); x < x1; ++x)
                    mx = std::max(mx, row[x]);
            }
            return mx;
        };
        constexpr uint8_t kDarkCornerThresh = 20;
        if (patch_max(0, 0) > kDarkCornerThresh ||
            patch_max(w - patch, 0) > kDarkCornerThresh ||
            patch_max(0, h - patch) > kDarkCornerThresh ||
            patch_max(w - patch, h - patch) > kDarkCornerThresh) {
            return out;
        }

        const double cx0 = 0.5 * double(w - 1);
        const double cy0 = 0.5 * double(h - 1);
        uint8_t rim_thresh = kDarkCornerThresh;
        {
            const int rx = std::max(8, int(0.30 * min_dim));
            const int cx_i = w / 2;
            const int cy_i = h / 2;
            std::vector<uint8_t> center_vals;
            center_vals.reserve(1024);
            for (int y = std::max(0, cy_i - rx); y < std::min(h, cy_i + rx); y += 2) {
                const uint8_t* row = max_v.data() + size_t(y) * size_t(w);
                for (int x = std::max(0, cx_i - rx); x < std::min(w, cx_i + rx); x += 2)
                    center_vals.push_back(row[x]);
            }
            if (center_vals.size() < 16)
                return out;
            const size_t p95_idx = (center_vals.size() * 95) / 100;
            std::nth_element(center_vals.begin(), center_vals.begin() + p95_idx, center_vals.end());
            const uint8_t p95_center = center_vals[p95_idx];
            if (p95_center < 24)
                return out;
            rim_thresh = static_cast<uint8_t>(std::clamp(std::lround(0.20 * double(p95_center)), 14L, 20L));
        }

        const double r_bound = 0.5 * std::hypot(double(w), double(h));
        const int border_margin = std::max(3, int(std::lround(min_dim / 128.0)));
        std::vector<Eigen::Vector2d> rim_pts;
        rim_pts.reserve(72);
        std::array<size_t, 4> quad_counts{0, 0, 0, 0};
        for (int ai = 0; ai < 72; ++ai) {
            const double phi = (2.0 * std::numbers::pi * double(ai)) / 72.0;
            const double dx = std::cos(phi);
            const double dy = std::sin(phi);
            for (int step = int(std::ceil(r_bound)); step >= 16; --step) {
                const int x = int(std::lround(cx0 + dx * double(step)));
                const int y = int(std::lround(cy0 + dy * double(step)));
                if (x < 0 || y < 0 || x >= w || y >= h)
                    continue;
                if (max_v[size_t(y) * size_t(w) + size_t(x)] > rim_thresh) {
                    if (x >= border_margin && x <= w - 1 - border_margin &&
                        y >= border_margin && y <= h - 1 - border_margin) {
                        rim_pts.emplace_back(double(x), double(y));
                        const size_t q = (dx >= 0.0 ? 0u : 1u) | (dy >= 0.0 ? 0u : 2u);
                        ++quad_counts[q];
                    }
                    break;
                }
            }
        }
        if (rim_pts.size() < 24)
            return out;
        for (const size_t qc : quad_counts) {
            if (qc < 3)
                return out;
        }

        auto fit_circle = [](const std::vector<Eigen::Vector2d>& pts, double& cx, double& cy, double& r) -> bool {
            if (pts.size() < 12)
                return false;
            Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
            Eigen::Vector3d b = Eigen::Vector3d::Zero();
            for (const auto& p : pts) {
                const Eigen::Vector3d row(2.0 * p.x(), 2.0 * p.y(), 1.0);
                const double rhs = p.squaredNorm();
                A.noalias() += row * row.transpose();
                b.noalias() += row * rhs;
            }
            Eigen::LDLT<Eigen::Matrix3d> ldlt(A);
            if (ldlt.info() != Eigen::Success)
                return false;
            const Eigen::Vector3d sol = ldlt.solve(b);
            if (!sol.allFinite())
                return false;
            cx = sol[0];
            cy = sol[1];
            const double r2 = sol[2] + cx * cx + cy * cy;
            if (!std::isfinite(r2) || !(r2 > 16.0))
                return false;
            r = std::sqrt(r2);
            return std::isfinite(r);
        };

        double cx = 0.0, cy = 0.0, R = 0.0;
        if (!fit_circle(rim_pts, cx, cy, R))
            return out;

        std::vector<double> res1;
        res1.reserve(rim_pts.size());
        for (const auto& p : rim_pts)
            res1.push_back(std::abs((p - Eigen::Vector2d(cx, cy)).norm() - R));
        std::nth_element(res1.begin(), res1.begin() + res1.size() / 2, res1.end());
        const double med1 = res1[res1.size() / 2];
        const double inlier_cut = std::max(6.0, 2.5 * med1);
        std::vector<Eigen::Vector2d> inlier_pts;
        inlier_pts.reserve(rim_pts.size());
        for (const auto& p : rim_pts) {
            if (std::abs((p - Eigen::Vector2d(cx, cy)).norm() - R) <= inlier_cut)
                inlier_pts.push_back(p);
        }
        if (inlier_pts.size() >= 16)
            (void)fit_circle(inlier_pts, cx, cy, R);

        std::vector<double> all_res;
        all_res.reserve(rim_pts.size());
        for (const auto& p : rim_pts)
            all_res.push_back(std::abs((p - Eigen::Vector2d(cx, cy)).norm() - R));
        std::sort(all_res.begin(), all_res.end());
        const double med_res = all_res[all_res.size() / 2];
        const double p75_res = all_res[(all_res.size() * 3) / 4];

        if (R < 0.30 * min_dim || R > 0.58 * min_dim)
            return out;
        if (std::abs(cx - cx0) > 0.10 * double(w) || std::abs(cy - cy0) > 0.10 * double(h))
            return out;
        if (med_res > std::max(2.0, 0.015 * R) || p75_res > std::max(3.5, 0.025 * R))
            return out;

        const int stride = std::max(2, int(min_dim / 128.0));
        const double r_in_sq = (0.85 * R) * (0.85 * R);
        const double r_out_sq = (1.05 * R) * (1.05 * R);
        const double r_mid_lo_sq = (0.40 * R) * (0.40 * R);
        const double r_mid_hi_sq = (0.60 * R) * (0.60 * R);
        const double r_rim_lo_sq = (0.88 * R) * (0.88 * R);
        const double r_rim_hi_sq = (0.95 * R) * (0.95 * R);
        const double r_ext_hi_sq = (1.14 * R) * (1.14 * R);
        const uint8_t ext_thresh = static_cast<uint8_t>(std::max<int>(24, int(rim_thresh) + 4));
        size_t in_total = 0, in_bright = 0;
        size_t out_total = 0, out_bright = 0;
        std::vector<uint8_t> mid_vals, near_in_vals, near_out_vals;
        mid_vals.reserve(512);
        near_in_vals.reserve(512);
        near_out_vals.reserve(512);
        for (int y = 0; y < h; y += stride) {
            const double dy = double(y) - cy;
            const uint8_t* row = max_v.data() + size_t(y) * size_t(w);
            for (int x = 0; x < w; x += stride) {
                const double dx = double(x) - cx;
                const double d2 = dx * dx + dy * dy;
                const uint8_t v = row[x];
                if (d2 <= r_in_sq) {
                    ++in_total;
                    if (v > rim_thresh)
                        ++in_bright;
                } else if (d2 >= r_out_sq) {
                    ++out_total;
                    if (v > ext_thresh)
                        ++out_bright;
                }
                if (d2 >= r_mid_lo_sq && d2 <= r_mid_hi_sq)
                    mid_vals.push_back(v);
                else if (d2 >= r_rim_lo_sq && d2 <= r_rim_hi_sq)
                    near_in_vals.push_back(v);
                else if (d2 >= r_out_sq && d2 <= r_ext_hi_sq)
                    near_out_vals.push_back(v);
            }
        }
        if (in_total < 32 || out_total < 16)
            return out;
        if (double(in_bright) / double(in_total) < 0.30)
            return out;
        if (double(out_bright) / double(out_total) > 0.025)
            return out;

        // Require a sharp brightness step across the circular rim to reject smoothly vignetted
        // rectilinear lenses whose iso-intensity contours are also circular.
        if (near_in_vals.size() >= 16 && near_out_vals.size() >= 12 && mid_vals.size() >= 16) {
            auto p75_of = [](std::vector<uint8_t>& v) -> double {
                const size_t idx = (v.size() * 3) / 4;
                std::nth_element(v.begin(), v.begin() + idx, v.end());
                return double(v[idx]);
            };
            const double p75_mid = p75_of(mid_vals);
            const double p75_in = p75_of(near_in_vals);
            const double p75_out = p75_of(near_out_vals);
            if (p75_in < 2.0 * std::max(8.0, p75_out))
                return out;
            if ((p75_in - p75_out) < std::max(12.0, 0.22 * (p75_mid - p75_out)))
                return out;
        }

        out.detected = true;
        out.cx = cx;
        out.cy = cy;
        out.radius = R;
        out.fit_median_residual_px = med_res;
        out.interior_boundary_points = rim_pts.size();
        return out;
    }

    core::Tensor buildCircularApertureMask(
        const int width, const int height,
        const double cx, const double cy, const double radius, const double inset_px) {
        if (width <= 0 || height <= 0 || !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(radius))
            return {};
        const double r_keep = std::max(0.0, radius - std::max(0.0, inset_px));
        if (!(r_keep > 1.0))
            return {};
        auto mask = core::Tensor::empty_unpinned({size_t(height), size_t(width)}, core::DataType::UInt8);
        uint8_t* dst = mask.ptr<uint8_t>();
        const double r2 = r_keep * r_keep;
        for (int y = 0; y < height; ++y) {
            const double dy = double(y) - cy;
            const double dy2 = dy * dy;
            uint8_t* row = dst + size_t(y) * size_t(width);
            for (int x = 0; x < width; ++x) {
                const double dx = double(x) - cx;
                row[x] = (dx * dx + dy2 <= r2) ? uint8_t(255) : uint8_t(0);
            }
        }
        return mask;
    }

    core::Tensor composeBinaryValidMasks(const core::Tensor& a, const core::Tensor& b) {
        if (!a.is_valid())
            return b;
        if (!b.is_valid())
            return a;
        const auto ca = a.device() == core::Device::CPU ? a.contiguous() : a.cpu().contiguous();
        const auto cb = b.device() == core::Device::CPU ? b.contiguous() : b.cpu().contiguous();
        if (ca.ndim() != 2 || cb.ndim() != 2 ||
            ca.dtype() != core::DataType::UInt8 || cb.dtype() != core::DataType::UInt8) {
            LOG_DEBUG("composeBinaryValidMasks: expected 2D UInt8 masks (got {}D and {}D)",
                      ca.ndim(), cb.ndim());
            return ca;
        }
        const size_t ha = ca.shape()[0], wa = ca.shape()[1];
        const size_t hb = cb.shape()[0], wb = cb.shape()[1];
        if (ha == 0 || wa == 0)
            return cb;
        if (hb == 0 || wb == 0)
            return ca;
        auto out = core::Tensor::empty_unpinned({ha, wa}, core::DataType::UInt8);
        const uint8_t* pa = ca.ptr<uint8_t>();
        const uint8_t* pb = cb.ptr<uint8_t>();
        uint8_t* dst = out.ptr<uint8_t>();
        if (ha == hb && wa == wb) {
            const size_t n = ha * wa;
            for (size_t i = 0; i < n; ++i)
                dst[i] = (pa[i] != 0 && pb[i] != 0) ? uint8_t(255) : uint8_t(0);
        } else {
            for (size_t y = 0; y < ha; ++y) {
                const size_t sy = std::min(hb - 1, (y * hb) / ha);
                const uint8_t* ra = pa + y * wa;
                const uint8_t* rb = pb + sy * wb;
                uint8_t* rd = dst + y * wa;
                for (size_t x = 0; x < wa; ++x) {
                    const size_t sx = std::min(wb - 1, (x * wb) / wa);
                    rd[x] = (ra[x] != 0 && rb[sx] != 0) ? uint8_t(255) : uint8_t(0);
                }
            }
        }
        return out;
    }

    Calibration makeAutoCircularFisheyeCalibration(
        const CircularFisheyeDetection& det,
        const int probe_w, const int probe_h,
        const int native_w, const int native_h) {
        if (!det.detected || probe_w <= 0 || probe_h <= 0 || native_w <= 0 || native_h <= 0)
            throw std::invalid_argument("Valid circular fisheye detection and positive dimensions required");
        const double sx = double(native_w) / double(probe_w);
        const double sy = double(native_h) / double(probe_h);
        const double scale = 0.5 * (sx + sy);
        const double cx_nat = (det.cx + 0.5) * sx - 0.5;
        const double cy_nat = (det.cy + 0.5) * sy - 0.5;
        const double r_nat = det.radius * scale;
        const double f_init = std::max(50.0, r_nat / 1.65);

        Calibration c;
        c.model = Calibration::Model::Fisheye;
        c.width = native_w;
        c.height = native_h;
        c.fx = f_init;
        c.fy = f_init;
        c.cx = std::clamp(cx_nat, 0.2 * double(native_w), 0.8 * double(native_w));
        c.cy = std::clamp(cy_nat, 0.2 * double(native_h), 0.8 * double(native_h));
        c.detected_cx = c.cx;
        c.detected_cy = c.cy;
        c.k = {0.0, 0.0, 0.0, 0.0};
        c.p1 = 0.0;
        c.p2 = 0.0;
        c.source = "Automatic circular fisheye estimate (self-calibrated)";
        c.centered_principal_point = false;
        return c;
    }
} // namespace lfs::slam
