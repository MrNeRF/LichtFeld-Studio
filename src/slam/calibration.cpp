/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "calibration.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "dji_wire.hpp"
#include "recording_metadata.hpp"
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
                const auto coefficients = json.at("distortion_coefficients_k1_k2_k3_k4").get<std::vector<double>>();
                if (coefficients.size() != 4)
                    throw std::runtime_error("Fisheye calibration requires four coefficients");
                std::copy(coefficients.begin(), coefficients.end(), c.k.begin());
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
            double theta = std::min(r, 1.55);
            for (int i = 0; i < 20; ++i) {
                const double t2 = theta * theta;
                const double f = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - r;
                const double derivative = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
                if (derivative < 1e-6)
                    return std::nullopt;
                theta -= f / derivative;
                if (std::abs(f) < 1e-10)
                    break;
            }
            if (!std::isfinite(theta) || theta < 0 || theta >= 1.56)
                return std::nullopt;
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
} // namespace lfs::slam
