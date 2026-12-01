/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "calibration.hpp"
#include "dji_wire.hpp"
#include "recording_metadata.hpp"
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace lfs::slam {
    namespace {
        using namespace dji;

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
            const auto model = json.at("projection_model").get<std::string>();
            if (model != "OPENCV_FISHEYE" && model != "PINHOLE" && model != "OPENCV")
                throw std::runtime_error("Supported calibration models: OPENCV_FISHEYE, PINHOLE, OPENCV");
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
} // namespace lfs::slam
