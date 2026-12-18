/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "recording_calibration.hpp"
#include "recording_metadata.hpp"
#include "rig_self_calibration.hpp"
#include "vi_mcap.hpp"
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <core/event_bridge/localization_manager.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace lfs::slam {
    namespace {
        using json = nlohmann::json;
        json matrix_json(const Eigen::Matrix3d& matrix) {
            return {{matrix(0, 0), matrix(0, 1), matrix(0, 2)},
                    {matrix(1, 0), matrix(1, 1), matrix(1, 2)},
                    {matrix(2, 0), matrix(2, 1), matrix(2, 2)}};
        }
        const char* model_name(const rig::LensCalibration& c) {
            switch (c.model) {
            case rig::LensModel::Insta360Unified: return "Insta360Unified";
            case rig::LensModel::ThetaPolynomial4: return "ThetaPolynomial4";
            case rig::LensModel::ThetaPolynomial5Tangential: return "ThetaPolynomial5Tangential";
            }
            return "unsupported";
        }
        json profile_json(const RecordingLensProfile& p) {
            json result{{"id", p.id}, {"profile_name", p.name}, {"role", p.role}, {"source", p.source}, {"metadata_stream_index", p.metadata_stream_index}, {"lens_index", p.lens_index}, {"model", model_name(p.calibration)}, {"width", p.calibration.width}, {"height", p.calibration.height}, {"camera_matrix", matrix_json(p.calibration.camera_matrix)}, {"supported", p.supported}, {"status", p.status}, {"image_mapping", p.mapping}, {"raw_geometry", p.raw_geometry}, {"rig_extrinsics_validated", false}};
            if (p.calibration.model == rig::LensModel::Insta360Unified)
                result["distortion_k1_k2_k3_p1_p2_xi"] = p.calibration.insta360_distortion;
            else {
                result["distortion_k1_k2_k3_k4_k5"] = p.calibration.theta_polynomial5;
                result["tangential_p1_p2"] = p.calibration.theta_tangential;
                result["numerical_theta_max"] = p.calibration.theta_max;
            }
            return result;
        }
    } // namespace

    double computeMonotonicThetaMax5(const rig::LensCalibration& c, const double physical_radius_px) {
        const auto& k = c.theta_polynomial5;
        const auto rho = [&](double th) {
            const double t2 = th * th;
            return th * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * (k[3] + t2 * k[4])))));
        };
        const auto drho = [&](double th) {
            const double t2 = th * th;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t4 * t4;
            const double t10 = t8 * t2;
            return 1.0 + 3.0 * k[0] * t2 + 5.0 * k[1] * t4 + 7.0 * k[2] * t6 + 9.0 * k[3] * t8 + 11.0 * k[4] * t10;
        };
        const auto tangent_ok = [&](double r_max) {
            const double p1 = c.theta_tangential[0];
            const double p2 = c.theta_tangential[1];
            for (int a = 0; a < 16; ++a) {
                const double phi = 2.0 * std::numbers::pi * double(a) / 16.0;
                const double x = r_max * std::cos(phi);
                const double y = r_max * std::sin(phi);
                const double d00 = 1.0 + 2.0 * p1 * y + 6.0 * p2 * x;
                const double d01 = 2.0 * p1 * x + 2.0 * p2 * y;
                const double d11 = 1.0 + 6.0 * p1 * y + 2.0 * p2 * x;
                const double det = d00 * d11 - d01 * d01;
                if (!std::isfinite(det) || det <= 1e-4)
                    return false;
            }
            return true;
        };

        constexpr double kHardCap = 2.15; // ~246 deg full FOV upper bound
        constexpr int kSteps = 1024;
        double theta_mono = 0.0;
        double prev_r = 0.0;
        for (int i = 1; i <= kSteps; ++i) {
            const double th = kHardCap * double(i) / double(kSteps);
            const double r = rho(th);
            const double dr = drho(th);
            if (!std::isfinite(r) || !std::isfinite(dr) || !(r > prev_r) || !(dr > 1e-3) || !tangent_ok(r))
                break;
            prev_r = r;
            theta_mono = th;
        }
        if (!(theta_mono > 0.2))
            return 1.5;

        const double f_min = std::min(c.camera_matrix(0, 0), c.camera_matrix(1, 1));
        if (!(f_min > 0.0) || !std::isfinite(f_min))
            return theta_mono;
        const double radius_px =
            physical_radius_px > 0.0
                ? physical_radius_px
                : (c.width > 0 && c.height > 0 ? 0.515 * double(std::min(c.width, c.height)) : 0.0);
        if (!(radius_px > 0.0))
            return theta_mono;

        const double target_rho = radius_px / f_min;
        if (rho(theta_mono) <= target_rho)
            return theta_mono;
        double lo = 0.0, hi = theta_mono;
        for (int iter = 0; iter < 48; ++iter) {
            const double mid = 0.5 * (lo + hi);
            if (rho(mid) < target_rho)
                lo = mid;
            else
                hi = mid;
        }
        return std::clamp(0.5 * (lo + hi), 0.5, theta_mono);
    }

    bool selectBestOsmoProfilePair(const RecordingMetadata& metadata,
                                   RecordingLensProfile& master_out,
                                   RecordingLensProfile& slave_out) {
        if (metadata.dji_osmo.empty())
            return false;
        const auto profiles = recordingLensProfiles(metadata);
        static constexpr std::array<std::pair<std::string_view, std::string_view>, 8> kPriority = {{
            {"native_refine_master", "native_refine_slave"},
            {"native_master", "native_slave"},
            {"native_refine_far_master", "native_refine_far_slave"},
            {"native_refine_far_07_master", "native_refine_far_07_slave"},
            {"native_refine_far_09_master", "native_refine_far_09_slave"},
            {"native_refine_far_11_master", "native_refine_far_11_slave"},
            {"native_refine_far_12_5_master", "native_refine_far_12_5_slave"},
            {"native_refine_far_14_master", "native_refine_far_14_slave"},
        }};
        for (const auto& [m_name, s_name] : kPriority) {
            const RecordingLensProfile* m = nullptr;
            const RecordingLensProfile* s = nullptr;
            for (const auto& p : profiles) {
                if (!p.supported)
                    continue;
                if (p.name == m_name && !m)
                    m = &p;
                if (p.name == s_name && !s)
                    s = &p;
            }
            if (m && s) {
                master_out = *m;
                slave_out = *s;
                return true;
            }
        }
        // Generic fallback: any supported master + slave pair.
        const RecordingLensProfile* m = nullptr;
        const RecordingLensProfile* s = nullptr;
        for (const auto& p : profiles) {
            if (!p.supported)
                continue;
            if (p.role == "master" && !m)
                m = &p;
            if (p.role == "slave" && !s)
                s = &p;
        }
        if (m && s) {
            master_out = *m;
            slave_out = *s;
            return true;
        }
        return false;
    }

    std::array<float, 2> RecordingPreviewLens::project(const std::array<float, 3>& ray) const {
        const auto& m = lens_from_view;
        const Eigen::Vector3d direction{
            m[0] * ray[0] + m[1] * ray[1] + m[2] * ray[2],
            m[3] * ray[0] + m[4] * ray[1] + m[5] * ray[2],
            m[6] * ray[0] + m[7] * ray[1] + m[8] * ray[2]};
        if (theta_calibration) {
            const rig::ImageAffine raster{.output_width = theta_calibration->width,
                                          .output_height = theta_calibration->height};
            const auto pixel = rig::project(*theta_calibration, direction, raster, /*require_output_bounds=*/true);
            if (!pixel) {
                const auto invalid = std::numeric_limits<float>::quiet_NaN();
                return {invalid, invalid};
            }
            return {static_cast<float>((pixel->x() + 0.5) / theta_calibration->width),
                    static_cast<float>((pixel->y() + 0.5) / theta_calibration->height)};
        }
        const double denominator = direction.z() + xi;
        const double x = direction.x() / denominator;
        const double y = direction.y() / denominator;
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const auto& d = distortion;
        const double radial = 1.0 + r2 * (d[0] + r2 * (d[1] + r2 * (d[2] + r2 * (d[3] + r2 * d[4]))));
        const double px = d[5] + r2 * d[7];
        const double py = d[6] + r2 * d[8];
        const double xy2 = 2.0 * x * y;
        const double u = x * radial + (r2 + 2.0 * x * x) * px + xy2 * py + r2 * d[9] + r4 * d[11];
        const double v = y * radial + (r2 + 2.0 * y * y) * py + xy2 * px + r2 * d[10] + r4 * d[12];
        return {static_cast<float>(cx + fx * u), static_cast<float>(cy + fy * v)};
    }

    namespace {
        std::shared_ptr<const RecordingPreviewCalibration> osmoPreviewCalibration(const RecordingMetadata& metadata) {
            const auto product = metadata.report.find("product");
            const auto tracks_it = metadata.report.find("video_tracks");
            if (product == metadata.report.end() || *product != "Osmo 360" ||
                tracks_it == metadata.report.end() || !tracks_it->is_array() || tracks_it->size() != 2)
                return {};
            const auto& tracks = *tracks_it;
            const auto matches_integer = [](const json& track, const char* field, const int expected) {
                const auto it = track.find(field);
                return it != track.end() && it->is_number_integer() && *it == expected;
            };
            if (!matches_integer(tracks[0], "stream_index", 0) || !matches_integer(tracks[1], "stream_index", 1))
                return {};

            RecordingLensProfile master, slave;
            if (!selectBestOsmoProfilePair(metadata, master, slave) ||
                master.name != "native_refine_master" || slave.name != "native_refine_slave" ||
                master.metadata_stream_index != slave.metadata_stream_index)
                return {};

            // The original OQ101 sample aligns stream 0 to slave and stream 1 to master.
            // Metadata alone does not establish that association. The preview
            // uses the slave as its orientation reference. Tracking verifies its
            // rig assignment and transforms independently.
            const std::array profiles{&slave, &master};
            std::array<Eigen::Quaterniond, 2> rotations;
            for (size_t i = 0; i < profiles.size(); ++i) {
                const auto& profile = *profiles[i];
                const auto& calibration = profile.calibration;
                const auto& geometry = profile.raw_geometry;
                const auto present = geometry.find("has_camera_rotation");
                const auto rotation = geometry.find("camera_rotation_wxyz");
                if (!matches_integer(tracks[i], "width", calibration.width) ||
                    !matches_integer(tracks[i], "height", calibration.height) ||
                    present == geometry.end() || *present != true ||
                    rotation == geometry.end() || !rotation->is_array() || rotation->size() != 4 ||
                    !std::ranges::all_of(*rotation, [](const json& component) { return component.is_number(); }))
                    return {};
                const auto q = rotation->get<std::array<double, 4>>();
                rotations[i] = Eigen::Quaterniond{q[0], q[1], q[2], q[3]};
                if (!rotations[i].coeffs().allFinite() || std::abs(rotations[i].norm() - 1.0) > 0.01)
                    return {};
                rotations[i].normalize();
            }

            const Eigen::Matrix3d relative = (rotations[1] * rotations[0].conjugate()).toRotationMatrix();
            const Eigen::Matrix3d opposed = Eigen::Vector3d{-1.0, 1.0, -1.0}.asDiagonal();
            const double deviation = Eigen::AngleAxisd(relative * opposed).angle();
            // The renderer clips at the nominal hemispheres with a 0.06 ray-space overlap.
            const double needed_angle = std::numbers::pi_v<double> / 2 + std::asin(static_cast<double>(kRecordingPreviewLensOverlap)) + deviation;
            if (deviation > 0.10 || slave.calibration.theta_max < needed_angle ||
                master.calibration.theta_max < needed_angle)
                return {};

            const Eigen::Matrix3d rear = Eigen::Vector3d{1.0, -1.0, -1.0}.asDiagonal();
            const std::array<Eigen::Matrix3d, 2> transform{rear, relative * rear};
            RecordingPreviewCalibration result{};
            for (size_t i = 0; i < result.size(); ++i) {
                for (int row = 0; row < 3; ++row)
                    for (int col = 0; col < 3; ++col)
                        result[i].lens_from_view[3 * row + col] = transform[i](row, col);
                result[i].theta_calibration = std::make_shared<const rig::LensCalibration>(profiles[i]->calibration);
            }
            return std::make_shared<const RecordingPreviewCalibration>(std::move(result));
        }
    } // namespace

    namespace {
        std::shared_ptr<const RecordingPreviewCalibration> splitInsvPreviewCalibration(const InsvMakerMetadata& maker,
                                                                                       const json& tracks) {
            const bool x2 = maker.camera_type == "Insta360 ONE X2";
            if ((!x2 && maker.camera_type != "Insta360 X3") || tracks.size() != 2 ||
                !tracks[0].contains("source_path") || !tracks[1].contains("source_path") ||
                tracks[0]["source_path"] == tracks[1]["source_path"])
                return {};

            const auto crop = [&](uint32_t key) {
                const auto it = maker.window_crop_info.find(key);
                return it != maker.window_crop_info.end() && it->second.size() == 1 ? it->second.front() : 0;
            };
            const auto sensor = crop(1);
            const auto window = crop(3);
            if (sensor == 0 || sensor > 65536 || sensor != crop(2) || window == 0 ||
                window != crop(4) || window > sensor || crop(5) != 0 || crop(6) != 0)
                return {};

            const auto profile = std::ranges::find(maker.calibration_profiles, 54u,
                                                   &InsvCalibrationProfile::protobuf_field);
            if (profile == maker.calibration_profiles.end() || !profile->parse_error.empty() || profile->lenses.size() != 2)
                return {};

            constexpr double deg = std::numbers::pi_v<double> / 180.0;
            const double crop_margin = (sensor - window) * 0.5;
            const double axis_sign = x2 ? 1.0 : -1.0;
            RecordingPreviewCalibration result{};
            for (size_t i = 0; i < result.size(); ++i) {
                const auto& lens = profile->lenses[i];
                const auto& track = tracks[i];
                const int width = track.value("width", 0);
                if (width <= 0 || width != track.value("height", 0) || track.value("display_rotation", 0) != 0 ||
                    static_cast<uint32_t>(width) * (x2 ? 1u : 2u) != window ||
                    lens.width != 2 * static_cast<int>(sensor) || lens.height != static_cast<int>(sensor) ||
                    lens.lens_type != (x2 ? 41 : 71) || lens.distortion_v6 || !(lens.xi > 1.0))
                    return {};

                // These split recordings already contain upright rasters. Apply
                // only the offset from each layout's factory orientation.
                const double factory_roll = x2 ? (i == 0 ? 180.0 : 0.0) : 90.0;
                const double roll = std::remainder(lens.roll - factory_roll, 360.0);
                if (!(std::abs(roll) < 5.0 && std::abs(lens.yaw) < 5.0 && std::abs(lens.pitch) < 5.0))
                    return {};
                const double sign = i == 0 ? 1.0 : -1.0;
                const Eigen::Matrix3d axes = Eigen::Vector3d{sign, -1.0, -sign}.asDiagonal();
                const Eigen::Matrix3d rotation =
                    (Eigen::AngleAxisd(axis_sign * roll * deg, Eigen::Vector3d::UnitZ()) *
                     Eigen::AngleAxisd(axis_sign * lens.yaw * deg, Eigen::Vector3d::UnitX()) *
                     Eigen::AngleAxisd(axis_sign * lens.pitch * deg, Eigen::Vector3d::UnitY()))
                        .toRotationMatrix() *
                    axes;
                auto& out = result[i];
                for (int row = 0; row < 3; ++row)
                    for (int col = 0; col < 3; ++col)
                        out.lens_from_view[3 * row + col] = rotation(row, col);

                // The normalized preview polynomial stores p2 before p1.
                out.distortion = {lens.k1, lens.k2, lens.k3, 0.0, 0.0, lens.p2, lens.p1};
                out.xi = lens.xi;
                out.fx = lens.fx / window;
                out.fy = lens.fy / window;
                out.cx = (lens.cx - static_cast<double>(i) * sensor - crop_margin) / window;
                out.cy = (lens.cy - crop_margin) / window;
                if (!(out.cx > 0.4 && out.cx < 0.6 && out.cy > 0.4 && out.cy < 0.6 &&
                      out.fx > 0.0 && out.fy > 0.0))
                    return {};

                // The renderer blends across this ring. Reject profiles whose
                // decoded crop cannot cover it without clamping the texture.
                constexpr float overlap = kRecordingPreviewLensOverlap;
                const float radial = std::sqrt(1.0f - overlap * overlap);
                for (int j = 0; j < 64; ++j) {
                    const float angle = 2.0f * std::numbers::pi_v<float> * static_cast<float>(j) / 64.0f;
                    const auto uv = out.project({radial * std::cos(angle), radial * std::sin(angle),
                                                 i == 0 ? overlap : -overlap});
                    if (!(uv[0] >= 0.0f && uv[0] <= 1.0f && uv[1] >= 0.0f && uv[1] <= 1.0f))
                        return {};
                }
            }
            return std::make_shared<const RecordingPreviewCalibration>(std::move(result));
        }
    } // namespace

    std::shared_ptr<const RecordingPreviewCalibration> recordingPreviewCalibration(const RecordingMetadata& metadata) {
        if (!metadata.dji_osmo.empty())
            return osmoPreviewCalibration(metadata);
        if (!metadata.insta360 || !metadata.insta360->maker)
            return {};
        const auto& maker = *metadata.insta360->maker;
        if (const auto tracks = metadata.report.find("video_tracks"); tracks != metadata.report.end() && tracks->is_array())
            if (auto split = splitInsvPreviewCalibration(maker, *tracks))
                return split;
        // These V6 layouts share the same opposed-lens axes and centered crop.
        int lens_type;
        if (maker.camera_type == "Insta360 X6")
            lens_type = 193;
        else if (maker.camera_type == "Insta360 X5")
            lens_type = 113;
        else
            return {};
        const auto tracks_it = metadata.report.find("video_tracks");
        if (tracks_it == metadata.report.end() || !tracks_it->is_array())
            return {};
        const auto& tracks = *tracks_it;
        if (tracks.size() != 2 || tracks[0].value("stream_index", -1) != 0 ||
            tracks[1].value("stream_index", -1) != 1)
            return {};
        const auto field = [&](const uint32_t key) {
            const auto it = maker.window_crop_info.find(key);
            return it != maker.window_crop_info.end() && it->second.size() == 1 ? it->second.front() : 0;
        };
        const auto sensor = field(1);
        const auto window = field(3);
        if (sensor == 0 || sensor != field(2) || window == 0 || window != field(4) ||
            window > sensor || sensor > 65536 || field(5) != 0 || field(6) != 0)
            return {};

        const auto profile = std::ranges::find(maker.calibration_profiles, 111u,
                                               &InsvCalibrationProfile::protobuf_field);
        if (profile == maker.calibration_profiles.end() || profile->lenses.size() != 2)
            return {};

        RecordingPreviewCalibration result;
        for (size_t i = 0; i < result.size(); ++i) {
            const auto& lens = profile->lenses[i];
            if (!lens.distortion_v6 || lens.lens_type != lens_type || lens.xi <= 1.0 ||
                lens.width != 2 * static_cast<int>(sensor) || lens.height != static_cast<int>(sensor))
                return {};
            const double sensor_size = static_cast<double>(sensor);
            const double window_size = static_cast<double>(window);
            const double crop_margin = (sensor_size - window_size) * 0.5;
            const double cx = (lens.cx - static_cast<double>(i) * sensor_size - crop_margin) / window_size;
            const double cy = (lens.cy - crop_margin) / window_size;
            if (!(cx > 0.4 && cx < 0.6 && cy > 0.4 && cy < 0.6))
                return {};

            constexpr double deg = std::numbers::pi_v<double> / 180.0;
            const double sign = i == 0 ? 1.0 : -1.0;
            const Eigen::Matrix3d axes = Eigen::Vector3d{sign, -1.0, -sign}.asDiagonal();
            const Eigen::Matrix3d rotation =
                (Eigen::AngleAxisd(-(lens.roll - 90.0) * deg, Eigen::Vector3d::UnitZ()) *
                 Eigen::AngleAxisd(-lens.yaw * deg, Eigen::Vector3d::UnitX()) *
                 Eigen::AngleAxisd(-lens.pitch * deg, Eigen::Vector3d::UnitY()))
                    .toRotationMatrix() *
                axes;
            auto& out = result[i];
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    out.lens_from_view[3 * row + col] = rotation(row, col);
            out.distortion = *lens.distortion_v6;
            out.xi = lens.xi;
            out.fx = lens.fx / window_size;
            out.fy = lens.fy / window_size;
            out.cx = cx;
            out.cy = cy;
        }
        return std::make_shared<const RecordingPreviewCalibration>(std::move(result));
    }

    std::vector<RecordingLensProfile> recordingLensProfiles(const RecordingMetadata& metadata) {
        std::vector<RecordingLensProfile> output;
        if (metadata.insta360 && metadata.insta360->maker) {
            for (const auto& profile : metadata.insta360->maker->calibration_profiles) {
                if (!profile.parse_error.empty() || profile.lenses.empty())
                    continue;
                for (size_t i = 0; i < profile.lenses.size(); ++i) {
                    const auto& lens = profile.lenses[i];
                    if (lens.distortion_v6)
                        continue; // V6 coefficients cannot enter the tracking projection.
                    RecordingLensProfile p;
                    p.id = "insta360:" + profile.field_name + ":" + std::to_string(i);
                    p.name = profile.field_name;
                    p.role = "lens_" + std::to_string(i);
                    p.lens_index = static_cast<unsigned>(i);
                    p.source = core::path_to_utf8(metadata.source) + "#maker." + profile.field_name;
                    p.raw_geometry = {{"canvas_width", lens.width}, {"canvas_height", lens.height}, {"fx", lens.fx}, {"fy", lens.fy}, {"cx", lens.cx}, {"cy", lens.cy}, {"yaw_pitch_roll", {lens.yaw, lens.pitch, lens.roll}}, {"translation", {lens.tx, lens.ty, lens.tz}}, {"lens_type", lens.lens_type}, {"protobuf_field", profile.protobuf_field}, {"translation_units_verified", false}};
                    auto& c = p.calibration;
                    c.model = rig::LensModel::Insta360Unified;
                    c.insta360_distortion = {lens.k1, lens.k2, lens.k3, lens.p1, lens.p2, lens.xi};
                    c.width = lens.width / static_cast<int>(profile.lenses.size());
                    c.height = lens.height;
                    c.camera_matrix << lens.fx, 0.0, lens.cx - static_cast<double>(i) * c.width,
                        0.0, lens.fy, lens.cy, 0.0, 0.0, 1.0;
                    c.provenance = p.source + ":" + std::to_string(i);
                    p.mapping = "horizontal calibration tiles; pixel-center resize; profile-to-stream assignment explicit";
                    std::string reason;
                    const bool tiled = profile.lenses.size() == 2 && lens.width == 2 * lens.height &&
                                       c.camera_matrix(0, 2) >= 0 && c.camera_matrix(0, 2) < c.width &&
                                       c.camera_matrix(1, 2) >= 0 && c.camera_matrix(1, 2) < c.height;
                    p.supported = tiled && c.valid(&reason);
                    p.status = p.supported ? "Lens parameters imported; tile mapping and inverse branch require physical verification"
                                           : "Unsupported calibration canvas or lens parameters: " + reason;
                    output.push_back(std::move(p));
                }
            }
        }
        for (const auto& stream : metadata.dji_osmo) {
            for (const auto& lens : stream.dewarp_profiles) {
                RecordingLensProfile p;
                p.id = "dji:" + std::to_string(stream.metadata_stream_index) + ":" + std::to_string(lens.schema_slot);
                p.name = lens.kind;
                p.metadata_stream_index = stream.metadata_stream_index;
                p.lens_index = lens.schema_slot % 2 == 0 ? 1 : 0;
                p.role = lens.kind.ends_with("_master") ? "master" : lens.kind.ends_with("_slave") ? "slave"
                                                                                                   : "unknown";
                p.source = core::path_to_utf8(metadata.source) + "#CAM" + std::to_string(stream.metadata_stream_index) + "." + lens.kind;
                p.raw_geometry = {{"schema_slot", lens.schema_slot}, {"lens_model", lens.lens_model}, {"yaw_pitch_roll", {lens.yaw, lens.pitch, lens.roll}}, {"has_camera_rotation", lens.cam_extri_q.present}, {"camera_rotation_wxyz", {lens.cam_extri_q.w, lens.cam_extri_q.x, lens.cam_extri_q.y, lens.cam_extri_q.z}}, {"camera_rotation_direction", lens.cam_extri_q.direction}, {"distortion_present", lens.distortion_present}, {"occlusion_pt_x", lens.occlusion_pt_x}, {"occlusion_pt_y", lens.occlusion_pt_y}};
                auto& c = p.calibration;
                c.model = rig::LensModel::ThetaPolynomial5Tangential;
                const bool dimensions = std::isfinite(lens.width) && std::isfinite(lens.height) &&
                                        lens.width >= 1 && lens.width <= 65536 && lens.height >= 1 && lens.height <= 65536 &&
                                        std::floor(lens.width) == lens.width && std::floor(lens.height) == lens.height;
                if (dimensions) {
                    c.width = static_cast<int>(lens.width);
                    c.height = static_cast<int>(lens.height);
                }
                c.camera_matrix << lens.fx, 0.0, lens.cx, 0.0, lens.fy, lens.cy, 0.0, 0.0, 1.0;
                c.theta_polynomial5 = {lens.k1, lens.k2, lens.k3, lens.k4, lens.k5};
                const auto& tangent = !lens.tangent_coeff.empty() ? lens.tangent_coeff : lens.p;
                if (tangent.size() == 2)
                    c.theta_tangential = {tangent[0], tangent[1]};
                // Clamp to the strictly monotonic domain covering the illuminated image circle.
                c.theta_max = computeMonotonicThetaMax5(c);
                c.provenance = p.source + "; model-8 five-term radial/tangential interpretation";
                p.mapping = "profile pixel coordinates; pixel-center resize; profile-to-stream assignment explicit";
                std::string reason;
                const bool first_five = std::all_of(lens.distortion_present.begin(), lens.distortion_present.begin() + 5, [](bool v) { return v; });
                const bool extra_terms = lens.k6 != 0 || lens.k7 != 0 || lens.k8 != 0 || lens.k9 != 0;
                const bool consistent_tangent = lens.tangent_coeff.empty() || lens.p.empty() || lens.tangent_coeff == lens.p;
                p.supported = dimensions && lens.has_intrinsics && lens.lens_model == 8 && first_five &&
                              !extra_terms && tangent.size() == 2 && consistent_tangent && c.valid(&reason);
                p.status = p.supported ? "Lens parameters imported; model interpretation and physical stream assignment require verification"
                                       : "Unsupported or incomplete lens profile: " + reason;
                output.push_back(std::move(p));
            }
        }
        return output;
    }

    rig::RigFrontendCamera recordingLensCamera(const RecordingMetadata& metadata, const std::string& id,
                                               int stream_index, int width, int height, rig::InverseBranch branch) {
        if (width <= 0 || height <= 0)
            throw std::invalid_argument("Lens processing dimensions must be positive");
        const auto profiles = recordingLensProfiles(metadata);
        const auto profile = std::find_if(profiles.begin(), profiles.end(), [&](const auto& p) { return p.id == id; });
        if (profile == profiles.end() || !profile->supported)
            throw std::invalid_argument("Selected recording lens profile is missing or unsupported");
        const auto& tracks = metadata.report.at("video_tracks");
        const auto track = std::find_if(tracks.begin(), tracks.end(), [&](const auto& t) { return t.at("stream_index") == stream_index; });
        if (track == tracks.end())
            throw std::invalid_argument("Selected calibration video stream does not exist");
        const int source_width = track->at("width"), source_height = track->at("height");
        const auto& c = profile->calibration;
        if (int64_t(source_width) * c.height != int64_t(source_height) * c.width ||
            int64_t(width) * source_height != int64_t(height) * source_width)
            throw std::invalid_argument("Calibration and video require an explicit crop; aspect ratios differ");
        rig::RigFrontendCamera result;
        result.video_stream_index = stream_index;
        result.calibration = c;
        result.image.scale_x = static_cast<double>(width) / c.width;
        result.image.scale_y = static_cast<double>(height) / c.height;
        result.image.offset_x = 0.5 * result.image.scale_x - 0.5;
        result.image.offset_y = 0.5 * result.image.scale_y - 0.5;
        result.image.output_width = width;
        result.image.output_height = height;
        result.inverse_branch = branch;
        result.provenance = profile->source + "; selected video stream " + std::to_string(stream_index) + "; " + profile->mapping;
        return result;
    }

    rig::RigFrontendOptions recordingRigFrontendOptions(const RecordingMetadata& metadata,
                                                        const std::array<RecordingLensSelection, 2>& selection, int width, int height,
                                                        const std::array<Eigen::Matrix3d, 2>& rotations, const std::array<Eigen::Vector3d, 2>& translations) {
        if (selection[0].video_stream_index == selection[1].video_stream_index || selection[0].profile_id == selection[1].profile_id)
            throw std::invalid_argument("A two-lens frontend requires two distinct video streams and profiles");
        rig::RigFrontendOptions result;
        result.processing_width_per_camera = width;
        result.processing_height_per_camera = height;
        for (size_t i = 0; i < 2; ++i) {
            result.cameras[i] = recordingLensCamera(metadata, selection[i].profile_id, selection[i].video_stream_index,
                                                    width, height, selection[i].inverse_branch);
            result.cameras[i].R_sr = rotations[i];
            result.cameras[i].t_sr = translations[i];
        }
        return result;
    }

    std::filesystem::path recordingRigSidecar(const std::filesystem::path& video) {
        auto path = video;
        path += ".rig.json";
        return path;
    }

    rig::RigFrontendOptions loadRecordingRigConfiguration(const RecordingMetadata& metadata,
                                                          const std::filesystem::path& path, int width) {
        if (metadata.vi_mcap && (path.empty() || !lfs::core::native_fs::is_regular_file(path))) {
            const auto& vi = *metadata.vi_mcap;
            if (!vi.cameras[0].has_intrinsics || !vi.cameras[1].has_intrinsics)
                throw std::invalid_argument("Visual-inertial MCAP is missing embedded dual-camera intrinsics");
            if (!vi.cameras[0].has_extrinsics || !vi.cameras[1].has_extrinsics)
                throw std::invalid_argument("Visual-inertial MCAP is missing calibrated dual-camera extrinsics (/tf)");

            auto to_mat3 = [](const std::array<double, 9>& a) {
                Eigen::Matrix3d m;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        m(r, c) = a[size_t(3 * r + c)];
                return m;
            };
            const Eigen::Matrix3d R_c0_i = to_mat3(vi.cameras[0].R_cam_imu);
            const Eigen::Matrix3d R_c1_i = to_mat3(vi.cameras[1].R_cam_imu);
            const Eigen::Vector3d t_c0_i(vi.cameras[0].t_cam_imu[0], vi.cameras[0].t_cam_imu[1], vi.cameras[0].t_cam_imu[2]);
            const Eigen::Vector3d t_c1_i(vi.cameras[1].t_cam_imu[0], vi.cameras[1].t_cam_imu[1], vi.cameras[1].t_cam_imu[2]);
            const Eigen::Matrix3d R_c1_c0 = R_c1_i * R_c0_i.transpose();
            const Eigen::Vector3d t_c1_c0 = t_c1_i - R_c1_c0 * t_c0_i;

            auto proc_size_for = [&](const ViCameraCalibration& vc) {
                const int pw = (width > 0 && width < vc.width) ? width : vc.width;
                const int ph = (pw == vc.width) ? vc.height : std::max(2, (vc.height * pw) / std::max(1, vc.width));
                return std::pair{pw, ph};
            };
            const auto [proc_w0, proc_h0] = proc_size_for(vi.cameras[0]);
            rig::RigFrontendOptions result;
            result.processing_width_per_camera = proc_w0;
            result.processing_height_per_camera = proc_h0;
            for (size_t lens = 0; lens < 2; ++lens) {
                const auto& vc = vi.cameras[lens];
                std::string dm_lower = vc.distortion_model;
                std::transform(dm_lower.begin(), dm_lower.end(), dm_lower.begin(),
                               [](unsigned char ch) { return char(std::tolower(ch)); });
                const bool supported_equidistant =
                    dm_lower.empty() || dm_lower == "equidistant" || dm_lower == "kannala_brandt" ||
                    dm_lower == "fisheye" || dm_lower == "opencv_fisheye";
                if (!supported_equidistant) {
                    throw std::invalid_argument("Unsupported VI-MCAP distortion_model '" + vc.distortion_model +
                                                "' for cam" + std::to_string(lens));
                }
                const auto [lens_w, lens_h] = proc_size_for(vc);
                rig::LensCalibration cal;
                cal.model = rig::LensModel::ThetaPolynomial4;
                cal.width = vc.width;
                cal.height = vc.height;
                cal.camera_matrix = Eigen::Matrix3d::Identity();
                cal.camera_matrix(0, 0) = vc.fx;
                cal.camera_matrix(1, 1) = vc.fy;
                cal.camera_matrix(0, 2) = vc.cx;
                cal.camera_matrix(1, 2) = vc.cy;
                cal.theta_polynomial = vc.k;
                const double f_min = std::max(1.0, std::min(vc.fx, vc.fy));
                const double r_nat = 0.5 * std::hypot(double(vc.width), double(vc.height));
                cal.theta_max = computeMonotonicThetaMax4(cal.theta_polynomial, (r_nat + 16.0) / f_min, 2.02);
                cal.provenance = "Embedded visual-inertial MCAP equidistant calibration";

                auto& cam = result.cameras[lens];
                cam.video_stream_index = int(lens);
                cam.calibration = cal;
                cam.image.scale_x = double(lens_w) / double(cal.width);
                cam.image.scale_y = double(lens_h) / double(cal.height);
                cam.image.offset_x = 0.5 * cam.image.scale_x - 0.5;
                cam.image.offset_y = 0.5 * cam.image.scale_y - 0.5;
                cam.image.output_width = lens_w;
                cam.image.output_height = lens_h;
                cam.inverse_branch = rig::InverseBranch::RejectAmbiguous;
                if (lens == 0) {
                    cam.R_sr = Eigen::Matrix3d::Identity();
                    cam.t_sr = Eigen::Vector3d::Zero();
                } else {
                    cam.R_sr = R_c1_c0;
                    cam.t_sr = t_c1_c0;
                }
                cam.provenance = cal.provenance;
            }
            return result;
        }
        if (!lfs::core::native_fs::is_regular_file(path) || lfs::core::native_fs::file_size(path) > 1024 * 1024) {
            if (metadata.packed_fisheye.has_value())
                throw std::invalid_argument("Two-lens tracking needs a valid rig calibration JSON for packed dual-fisheye video.");
            throw std::invalid_argument("Two-lens tracking needs a fixed rig calibration JSON. Lens intrinsics were imported from the video.");
        }
        if (metadata.hasPairedSplitInsvTracks())
            throw std::invalid_argument(LOC("capture.err_split_insv_calibration"));
        std::ifstream input(lfs::core::native_fs::native_path(path));
        const auto config = json::parse(input);
        if (config.at("schema") != "lichtfeld-rig-v1" || config.at("cameras").size() != 2 ||
            !config.at("provenance").is_string() || config.at("provenance").get<std::string>().empty())
            throw std::invalid_argument("Rig calibration requires schema lichtfeld-rig-v1, two cameras and provenance");
        const auto& tracks = metadata.report.at("video_tracks");
        if (tracks.size() != 2)
            throw std::invalid_argument("This rig calibration requires two raw video streams");
        std::array<RecordingLensSelection, 2> selections;
        std::array<Eigen::Matrix3d, 2> rotations;
        std::array<Eigen::Vector3d, 2> translations;
        for (size_t lens = 0; lens < 2; ++lens) {
            const auto& c = config.at("cameras").at(lens);
            selections[lens].profile_id = c.at("profile_id").get<std::string>();
            selections[lens].video_stream_index = c.at("stream_index").get<int>();
            const auto branch = c.value("inverse_branch", "reject_ambiguous");
            if (branch != "reject_ambiguous" && branch != "plus" && branch != "minus")
                throw std::invalid_argument("Unknown rig lens inverse branch");
            selections[lens].inverse_branch = branch == "plus" ? rig::InverseBranch::PlusRoot : branch == "minus" ? rig::InverseBranch::MinusRoot
                                                                                                                  : rig::InverseBranch::RejectAmbiguous;
            const auto r = c.at("sensor_from_rig_rotation").get<std::array<std::array<double, 3>, 3>>();
            const auto t = c.at("sensor_from_rig_translation").get<std::array<double, 3>>();
            for (int row = 0; row < 3; ++row) {
                translations[lens][row] = t[row];
                for (int col = 0; col < 3; ++col)
                    rotations[lens](row, col) = r[row][col];
            }
            if (!rotations[lens].allFinite() || !translations[lens].allFinite() ||
                (rotations[lens].transpose() * rotations[lens] - Eigen::Matrix3d::Identity()).norm() > 1e-8 ||
                std::abs(rotations[lens].determinant() - 1.0) > 1e-8)
                throw std::invalid_argument("Rig calibration contains an invalid sensor transform");
        }
        const bool all_inline =
            config.at("cameras").at(0).contains("lens_calibration") &&
            config.at("cameras").at(1).contains("lens_calibration");
        if (metadata.packed_fisheye && !all_inline)
            throw std::invalid_argument(LOC("capture.packed_inline_required"));
        const bool allow_zero_baseline = all_inline && config.value("allow_zero_baseline", false);
        const Eigen::Vector3d origin0 = -rotations[0].transpose() * translations[0];
        const Eigen::Vector3d origin1 = -rotations[1].transpose() * translations[1];
        if (!allow_zero_baseline && (origin1 - origin0).norm() < 1e-9)
            throw std::invalid_argument("Rig tracking requires a nonzero calibrated baseline");
        const auto track = std::find_if(tracks.begin(), tracks.end(), [&](const auto& t) {
            return t.at("stream_index") == selections[0].video_stream_index;
        });
        if (track == tracks.end())
            throw std::invalid_argument("Rig video stream does not exist");
        if (metadata.packed_fisheye)
            width = std::min(width, track->at("width").get<int>());
        const int height = width * track->at("height").get<int>() / track->at("width").get<int>();

        // Support self-calibrated rig JSONs that carry explicit inline lens calibration
        // (e.g., dual-camera image sequences without vendor metadata).
        if (all_inline) {
            if (!metadata.packed_fisheye && selections[0].video_stream_index == selections[1].video_stream_index)
                throw std::invalid_argument("A two-lens frontend requires two distinct video streams");
            rig::RigFrontendOptions result;
            result.processing_width_per_camera = width;
            result.processing_height_per_camera = height;
            for (size_t lens = 0; lens < 2; ++lens) {
                const auto& cjson = config.at("cameras").at(lens);
                const auto& ljson = cjson.at("lens_calibration");
                const auto t_it = std::find_if(tracks.begin(), tracks.end(), [&](const auto& t) {
                    return t.at("stream_index") == selections[lens].video_stream_index;
                });
                if (t_it == tracks.end())
                    throw std::invalid_argument("Rig video stream does not exist");
                const int src_w = t_it->at("width").get<int>();
                const int src_h = t_it->at("height").get<int>();
                rig::LensCalibration cal;
                const auto model_str = ljson.at("model").get<std::string>();
                if (model_str == "ThetaPolynomial4") {
                    cal.model = rig::LensModel::ThetaPolynomial4;
                    cal.theta_polynomial = ljson.at("theta_polynomial4").get<std::array<double, 4>>();
                    cal.theta_max = ljson.at("theta_max").get<double>();
                } else if (model_str == "ThetaPolynomial5Tangential") {
                    cal.model = rig::LensModel::ThetaPolynomial5Tangential;
                    cal.theta_polynomial5 = ljson.at("theta_polynomial5").get<std::array<double, 5>>();
                    cal.theta_tangential = ljson.at("tangential_p1_p2").get<std::array<double, 2>>();
                    cal.theta_max = ljson.at("theta_max").get<double>();
                } else if (model_str == "Insta360Unified") {
                    cal.model = rig::LensModel::Insta360Unified;
                    cal.insta360_distortion = ljson.at("distortion_k1_k2_k3_p1_p2_xi").get<std::array<double, 6>>();
                } else {
                    throw std::invalid_argument("Unsupported inline rig lens model: " + model_str);
                }
                cal.width = ljson.at("width").get<int>();
                cal.height = ljson.at("height").get<int>();
                const auto K = ljson.at("camera_matrix").get<std::array<std::array<double, 3>, 3>>();
                for (int row = 0; row < 3; ++row)
                    for (int col = 0; col < 3; ++col)
                        cal.camera_matrix(row, col) = K[row][col];
                cal.provenance = ljson.value("provenance", config.at("provenance").get<std::string>());
                std::string reason;
                if (!cal.valid(&reason))
                    throw std::invalid_argument("Invalid inline rig lens calibration: " + reason);
                if (int64_t(src_w) * cal.height != int64_t(src_h) * cal.width)
                    throw std::invalid_argument("Inline rig lens calibration aspect ratio does not match source");

                auto& cam = result.cameras[lens];
                cam.video_stream_index = selections[lens].video_stream_index;
                cam.calibration = cal;
                cam.image.scale_x = double(width) / double(cal.width);
                cam.image.scale_y = double(height) / double(cal.height);
                cam.image.offset_x = 0.5 * cam.image.scale_x - 0.5;
                cam.image.offset_y = 0.5 * cam.image.scale_y - 0.5;
                cam.image.output_width = width;
                cam.image.output_height = height;
                cam.R_sr = rotations[lens];
                cam.t_sr = translations[lens];
                cam.inverse_branch = selections[lens].inverse_branch;
                cam.provenance = cal.provenance + "; fixed rig: " + config.at("provenance").get<std::string>();
            }
            return result;
        }

        auto result = recordingRigFrontendOptions(metadata, selections, width, height, rotations, translations);
        // A transferred calibration can bind the exact imported lens parameters.
        // This guards against applying a device-specific fit to a different lens.
        const auto profiles = recordingLensProfiles(metadata);
        for (size_t lens = 0; lens < 2; ++lens) {
            const auto& expected = config.at("cameras").at(lens);
            const auto profile = std::find_if(profiles.begin(), profiles.end(), [&](const auto& p) {
                return p.id == selections[lens].profile_id;
            });
            if (expected.contains("expected_raw_geometry") && expected.at("expected_raw_geometry") != profile->raw_geometry)
                throw std::invalid_argument("Rig calibration does not match this recording's lens parameters");
            if (expected.contains("expected_lens_parameters")) {
                const auto actual = profile_json(*profile);
                for (const auto& [key, value] : expected.at("expected_lens_parameters").items())
                    if (!actual.contains(key) || actual.at(key) != value)
                        throw std::invalid_argument("Rig calibration does not match this recording's lens parameter: " + key);
            }
            result.cameras[lens].provenance += "; fixed rig: " + config.at("provenance").get<std::string>();
        }
        return result;
    }

    void appendRecordingLensReport(RecordingMetadata& metadata) {
        auto& report = metadata.report;
        const auto sidecar = recordingRigSidecar(metadata.source);
        if (lfs::core::native_fs::is_regular_file(sidecar))
            report["rig_calibration_path"] = core::path_to_utf8(sidecar);
        const auto profiles = recordingLensProfiles(metadata);
        report["lens_calibration_profiles"] = json::array();
        report["lenses"] = json::array();
        for (const auto& p : profiles)
            report["lens_calibration_profiles"].push_back(profile_json(p));
        std::vector<const RecordingLensProfile*> preferred;
        for (const auto& p : profiles)
            if (p.supported && (p.name == "offset_v3" || p.name == "native_slave" || p.name == "native_master"))
                preferred.push_back(&p);
        const auto& tracks = report.at("video_tracks");
        // This is a declared default ordering for inspection, not certification
        // of a physical stream assignment. Native consumers select both IDs.
        if (preferred.size() == tracks.size()) {
            for (size_t i = 0; i < preferred.size(); ++i) {
                const auto& p = *preferred[i];
                const int stream = tracks[i].at("stream_index"), width = tracks[i].at("width"), height = tracks[i].at("height");
                try {
                    const auto c = recordingLensCamera(metadata, p.id, stream, width, height);
                    auto row = profile_json(p);
                    row["profile_id"] = p.id;
                    row["stream_index"] = stream;
                    row["width"] = width;
                    row["height"] = height;
                    auto k = c.calibration.camera_matrix;
                    k.row(0) *= c.image.scale_x;
                    k.row(1) *= c.image.scale_y;
                    k(0, 2) += c.image.offset_x;
                    k(1, 2) += c.image.offset_y;
                    row["camera_matrix"] = matrix_json(k);
                    row["assignment_verified"] = false;
                    row["assignment"] = "profile order; explicit selection required for rig geometry";
                    report["lenses"].push_back(std::move(row));
                } catch (const std::invalid_argument&) { /* Keep the full named profile catalog. */
                }
            }
        }
        if (profiles.empty() && metadata.tracking_calibration && tracks.size() == 1) {
            const auto& c = *metadata.tracking_calibration;
            const std::string proj =
                report.contains("calibration")
                    ? report.at("calibration").at("projection_model").get<std::string>()
                : c.model == Calibration::Model::Fisheye          ? "OPENCV_FISHEYE"
                : c.model == Calibration::Model::RadialTangential ? "OPENCV"
                                                                  : "PINHOLE";
            report["lenses"].push_back({{"profile_id", "single:active"}, {"profile_name", "active"}, {"source", core::path_to_utf8(metadata.source)}, {"stream_index", tracks[0].at("stream_index")}, {"role", "single"}, {"model", proj}, {"width", c.width}, {"height", c.height}, {"camera_matrix", {{c.fx, 0.0, c.cx}, {0.0, c.fy, c.cy}, {0.0, 0.0, 1.0}}}, {"distortion_k1_k2_k3_k4", c.k}, {"assignment_verified", true}, {"centered_principal_point", c.centered_principal_point}, {"status", c.source}});
        }
        RecordingLensProfile osmo_master, osmo_slave;
        if (tracks.size() == 2 && selectBestOsmoProfilePair(metadata, osmo_master, osmo_slave)) {
            report["self_calibration_supported"] = true;
            report["tracking_calibration_ready"] = true;
            report["status"] = "DJI Osmo 360 lens profiles loaded. Stream assignment and extrinsics will be verified visually at startup.";
        } else if (tracks.size() == 2 && !report.value("self_calibration_supported", false)) {
            const int w0 = tracks[0].value("width", 0);
            const int h0 = tracks[0].value("height", 0);
            const int w1 = tracks[1].value("width", 0);
            const int h1 = tracks[1].value("height", 0);
            if (w0 > 0 && h0 > 0 && w1 > 0 && h1 > 0 && int64_t(w0) * h1 == int64_t(w1) * h0) {
                report["self_calibration_supported"] = true;
                report["tracking_calibration_ready"] = true;
                if (report.value("rig_calibration_path", std::string{}).empty()) {
                    report["status"] =
                        "Two-lens recording ready (automatic dual-fisheye self-calibration enabled).";
                }
            }
        }
        report["has_per_lens_calibration"] = !profiles.empty() || metadata.tracking_calibration.has_value();
        report["lens_calibration_source"] = core::path_to_utf8(metadata.source);
    }
} // namespace lfs::slam
