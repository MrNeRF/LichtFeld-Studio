/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "recording_calibration.hpp"
#include "engine/geometry.hpp"
#include "gpu_service.hpp"
#include "insv_metadata.hpp"
#include "recording_metadata.hpp"
#include "rig_self_calibration.hpp"
#include "sift_matcher.hpp"
#include "vi_mcap.hpp"
#include "video.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <core/event_bridge/localization_manager.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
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
            if (product == metadata.report.end() || !product->is_string() ||
                tracks_it == metadata.report.end() || !tracks_it->is_array() || tracks_it->size() != 2)
                return {};
            const auto& product_name = product->get_ref<const std::string&>();
            if (!product_name.starts_with("Osmo 360"))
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

            // OQ101 ("Osmo 360") maps stream 0 to slave and stream 1 to master;
            // OQ102 ("Osmo 360 II") maps stream 0 to master and stream 1 to slave.
            // Tracking still verifies its rig assignment and transforms independently.
            const bool stream0_is_master =
                product_name == "Osmo 360 II" ||
                std::ranges::any_of(metadata.dji_osmo,
                                    [](const auto& m) { return m.schema == "dvtm_OQ102.proto"; });
            const std::array profiles = stream0_is_master ? std::array{&master, &slave}
                                                          : std::array{&slave, &master};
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
                const auto is_all_zero = [](const std::vector<float>& v) {
                    return std::all_of(v.begin(), v.end(), [](float x) { return x == 0.0f; });
                };
                const auto& tangent = (!lens.tangent_coeff.empty() && !is_all_zero(lens.tangent_coeff))
                                          ? lens.tangent_coeff
                                          : (!lens.p.empty() ? lens.p : lens.tangent_coeff);
                if (tangent.size() == 2)
                    c.theta_tangential = {tangent[0], tangent[1]};
                // Clamp to the strictly monotonic domain covering the illuminated image circle.
                c.theta_max = computeMonotonicThetaMax5(c);
                c.provenance = p.source + "; model-8 five-term radial/tangential interpretation";
                p.mapping = "profile pixel coordinates; pixel-center resize; profile-to-stream assignment explicit";
                std::string reason;
                const bool first_five = std::all_of(lens.distortion_present.begin(), lens.distortion_present.begin() + 5, [](bool v) { return v; });
                const bool extra_terms = lens.k6 != 0 || lens.k7 != 0 || lens.k8 != 0 || lens.k9 != 0;
                const bool consistent_tangent = lens.tangent_coeff.empty() || lens.p.empty() ||
                                                lens.tangent_coeff == lens.p ||
                                                is_all_zero(lens.tangent_coeff) || is_all_zero(lens.p);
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
        if (report["lenses"].empty() && metadata.tracking_calibration && tracks.size() == 1) {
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

    namespace {
        bool hasInsta360TrailerMagic(const std::filesystem::path& path) {
            std::error_code ec;
            if (!core::native_fs::is_regular_file(path, ec))
                return false;
            std::ifstream input(lfs::core::native_fs::native_path(path), std::ios::binary);
            if (!input)
                return false;
            constexpr std::string_view kMagic = "8db42d694ccc418790edff439fe026bf";
            input.seekg(0, std::ios::end);
            if (input.tellg() < std::streamoff(kMagic.size()))
                return false;
            input.seekg(-std::streamoff(kMagic.size()), std::ios::end);
            std::string tail(kMagic.size(), '\0');
            input.read(tail.data(), std::streamsize(tail.size()));
            return input && tail == kMagic;
        }

        double medianOfValues(std::vector<double> vals) {
            if (vals.empty())
                return std::numeric_limits<double>::infinity();
            std::sort(vals.begin(), vals.end());
            return 0.5 * (vals[(vals.size() - 1) / 2] + vals[vals.size() / 2]);
        }

        std::optional<double> projectInsta360UnifiedRadiusPx(const InsvLensCalibration& lens, const double theta) {
            const double denom = std::cos(theta) + lens.xi;
            if (!(denom > 1e-6))
                return std::nullopt;
            const double m = std::sin(theta) / denom;
            const double r2 = m * m;
            double rad = 1.0;
            if (lens.distortion_v6) {
                const auto& dv6 = *lens.distortion_v6;
                rad = 1.0 + r2 * (dv6[0] + r2 * (dv6[1] + r2 * (dv6[2] + r2 * dv6[3])));
            } else {
                rad = 1.0 + r2 * (lens.k1 + r2 * (lens.k2 + r2 * lens.k3));
            }
            const double px = lens.fx * m * rad;
            if (!std::isfinite(px) || !(px >= 0.0))
                return std::nullopt;
            return px;
        }
    } // namespace

    std::vector<Insta360SingleLensCandidate>
    deriveInsta360SingleLensFisheyeCandidates(const InsvMetadata& metadata,
                                              const int video_width, const int video_height) {
        std::vector<Insta360SingleLensCandidate> out;
        if (!metadata.maker || video_width <= 0 || video_height <= 0)
            return out;

        const auto& maker = *metadata.maker;
        const InsvLensCalibration* chosen_lens = nullptr;
        int best_priority = -1;
        for (const auto& profile : maker.calibration_profiles) {
            if (!profile.parse_error.empty() || profile.lenses.size() != 1)
                continue;
            const auto& lens = profile.lenses.front();
            if (lens.width <= 0 || lens.height <= 0 ||
                !std::isfinite(lens.fx) || !std::isfinite(lens.fy) ||
                !(lens.fx > 0.0) || !(lens.fy > 0.0) ||
                !std::isfinite(lens.cx) || !std::isfinite(lens.cy) ||
                lens.cx <= 0.0 || lens.cx >= double(lens.width) ||
                lens.cy <= 0.0 || lens.cy >= double(lens.height) ||
                !std::isfinite(lens.xi) || lens.xi < 0.0 || lens.xi > 5.0) {
                continue;
            }
            int priority = 0;
            if (profile.field_name == "offset_v3")
                priority = 4;
            else if (profile.field_name == "original_offset_v3")
                priority = 3;
            else if (profile.field_name == "offset_v6")
                priority = 2;
            else if (profile.field_name == "original_offset_v6")
                priority = 1;
            if (priority > best_priority) {
                best_priority = priority;
                chosen_lens = &lens;
            }
        }
        if (!chosen_lens)
            return out;

        const InsvLensCalibration& lens = *chosen_lens;
        const double sensor_w = double(lens.width);
        const double sensor_h = double(lens.height);
        const double video_ar = double(video_width) / double(video_height);

        struct CropSpec {
            std::string label;
            double crop_w = 0.0;
            double crop_h = 0.0;
            double ox = 0.0;
            double oy = 0.0;
        };
        std::vector<CropSpec> crops;
        auto push_crop = [&](std::string label, double cw, double ch, double ox, double oy) {
            if (!(cw > 64.0) || !(ch > 64.0) || cw > sensor_w + 1.0 || ch > sensor_h + 1.0)
                return;
            for (const auto& existing : crops) {
                if (std::abs(existing.crop_w - cw) < 2.0 && std::abs(existing.crop_h - ch) < 2.0 &&
                    std::abs(existing.ox - ox) < 2.0 && std::abs(existing.oy - oy) < 2.0) {
                    return;
                }
            }
            crops.push_back({std::move(label), cw, ch, ox, oy});
        };

        // 1. Primary crop from maker window_crop_info (fields 1..6: src_w, src_h, dst_w, dst_h, off_x, off_y).
        const auto get_wci = [&](uint32_t field) -> std::optional<double> {
            const auto it = maker.window_crop_info.find(field);
            if (it == maker.window_crop_info.end() || it->second.empty())
                return std::nullopt;
            return static_cast<double>(it->second.front());
        };
        if (const auto src_w = get_wci(1), src_h = get_wci(2), dst_w = get_wci(3), dst_h = get_wci(4);
            src_w && src_h && dst_w && dst_h &&
            *src_w > 0.0 && *src_h > 0.0 && *dst_w > 0.0 && *dst_h > 0.0 &&
            *dst_w <= *src_w + 1.0 && *dst_h <= *src_h + 1.0) {
            const double rw = sensor_w / *src_w;
            const double rh = sensor_h / *src_h;
            const double win_w = (*dst_w) * rw;
            const double win_h = (*dst_h) * rh;
            double cw = win_w;
            double ch = win_w / video_ar;
            if (ch > win_h + 1e-3) {
                ch = win_h;
                cw = win_h * video_ar;
            }
            const double off_x = get_wci(5).value_or(0.0) * rw;
            const double off_y = get_wci(6).value_or(0.0) * rh;
            const double ox = std::clamp(0.5 * (sensor_w - cw) + off_x, 0.0, std::max(0.0, sensor_w - cw));
            const double oy = std::clamp(0.5 * (sensor_h - ch) + off_y, 0.0, std::max(0.0, sensor_h - ch));
            push_crop("window_crop", cw, ch, ox, oy);
        }

        // 2. Largest aspect-preserving full-sensor crop.
        {
            double cw = sensor_w;
            double ch = sensor_w / video_ar;
            if (ch > sensor_h + 1e-3) {
                ch = sensor_h;
                cw = sensor_h * video_ar;
            }
            push_crop("full_sensor", cw, ch, 0.5 * (sensor_w - cw), 0.5 * (sensor_h - ch));
        }

        // 3. 1:1 native pixel center crop when video fits within sensor.
        if (double(video_width) <= sensor_w + 1e-3 && double(video_height) <= sensor_h + 1e-3) {
            push_crop("native_crop", double(video_width), double(video_height),
                      0.5 * (sensor_w - double(video_width)),
                      0.5 * (sensor_h - double(video_height)));
        }

        const double diag = std::hypot(double(video_width), double(video_height));
        const double max_r_out = 0.5 * diag * 1.03;

        for (const auto& crop : crops) {
            const double sx = double(video_width) / crop.crop_w;
            const double sy = double(video_height) / crop.crop_h;

            // Sample monotonic radial curve r_out(theta) up to slightly beyond image corners
            // within the OPENCV_FISHEYE forward hemisphere (< 89 deg).
            constexpr int kGridSamples = 240;
            constexpr double kMaxSampleTheta = 1.55;
            std::vector<double> sample_thetas;
            std::vector<double> sample_radii;
            sample_thetas.reserve(kGridSamples);
            sample_radii.reserve(kGridSamples);
            double prev_r = -1.0;
            for (int i = 1; i <= kGridSamples; ++i) {
                const double theta = kMaxSampleTheta * double(i) / double(kGridSamples);
                const auto r_sensor = projectInsta360UnifiedRadiusPx(lens, theta);
                if (!r_sensor)
                    break;
                const double r_out = (*r_sensor) * sx;
                if (!(r_out > prev_r + 1e-6))
                    break;
                prev_r = r_out;
                if (r_out >= 1.0) {
                    sample_thetas.push_back(theta);
                    sample_radii.push_back(r_out);
                }
                if (r_out > max_r_out)
                    break;
            }
            const double half_long_edge = 0.5 * double(std::max(video_width, video_height));
            if (sample_thetas.size() < 20 || sample_radii.back() < 0.75 * half_long_edge)
                continue;

            // Linear least squares: r(theta) = f*theta + (f*k1)*theta^3 + (f*k2)*theta^5 + (f*k3)*theta^7 + (f*k4)*theta^9
            Eigen::Matrix<double, 5, 5> H = Eigen::Matrix<double, 5, 5>::Zero();
            Eigen::Matrix<double, 5, 1> g = Eigen::Matrix<double, 5, 1>::Zero();
            for (size_t i = 0; i < sample_thetas.size(); ++i) {
                const double t = sample_thetas[i];
                const double t2 = t * t;
                Eigen::Matrix<double, 5, 1> row;
                row << t, t * t2, t * t2 * t2, t * t2 * t2 * t2, t * t2 * t2 * t2 * t2;
                H.noalias() += row * row.transpose();
                g.noalias() += sample_radii[i] * row;
            }
            const Eigen::Matrix<double, 5, 1> coef = H.ldlt().solve(g);
            if (!coef.allFinite())
                continue;
            const double f_fit = coef[0];
            if (!(f_fit >= 0.15 * diag && f_fit <= 2.5 * diag))
                continue;
            const std::array<double, 4> k_fit = {
                coef[1] / f_fit, coef[2] / f_fit, coef[3] / f_fit, coef[4] / f_fit};
            if (!std::ranges::all_of(k_fit, [](double v) { return std::isfinite(v) && std::abs(v) <= 2.0; }))
                continue;

            double sum_sq = 0.0;
            double max_err = 0.0;
            bool monotonic = true;
            const double theta_limit = sample_thetas.back();
            for (size_t i = 0; i < sample_thetas.size(); ++i) {
                const double t = sample_thetas[i];
                const double t2 = t * t;
                const double pred =
                    f_fit * t * (1.0 + t2 * (k_fit[0] + t2 * (k_fit[1] + t2 * (k_fit[2] + t2 * k_fit[3]))));
                const double dtd =
                    1.0 + t2 * (3.0 * k_fit[0] + t2 * (5.0 * k_fit[1] + t2 * (7.0 * k_fit[2] + t2 * 9.0 * k_fit[3])));
                if (!std::isfinite(dtd) || dtd <= 0.10) {
                    monotonic = false;
                    break;
                }
                const double err = std::abs(pred - sample_radii[i]);
                sum_sq += err * err;
                max_err = std::max(max_err, err);
            }
            if (!monotonic || !(theta_limit > 0.1))
                continue;
            const double rms_err = std::sqrt(sum_sq / double(sample_thetas.size()));
            if (max_err > 1.5 || rms_err > 0.75)
                continue;

            Calibration cal;
            cal.model = Calibration::Model::Fisheye;
            cal.width = video_width;
            cal.height = video_height;
            cal.fx = f_fit;
            cal.fy = f_fit * (lens.fy / lens.fx) * (sy / sx);
            // When the sensor calibration carries a ~90 deg body roll offset, initialize at
            // image center and let Global BA's tight nominal prior refine (cx, cy) without
            // assuming the sensor-to-output 90 deg rotation sign.
            const bool rolled_sensor = std::isfinite(lens.roll) && std::abs(lens.roll) >= 45.0;
            if (rolled_sensor) {
                cal.cx = 0.5 * double(video_width);
                cal.cy = 0.5 * double(video_height);
                cal.centered_principal_point = true;
            } else {
                const double cx_out = (lens.cx - crop.ox) * sx;
                const double cy_out = (lens.cy - crop.oy) * sy;
                if (cx_out < 0.25 * double(video_width) || cx_out > 0.75 * double(video_width) ||
                    cy_out < 0.25 * double(video_height) || cy_out > 0.75 * double(video_height)) {
                    cal.cx = 0.5 * double(video_width);
                    cal.cy = 0.5 * double(video_height);
                    cal.centered_principal_point = true;
                } else {
                    cal.cx = cx_out;
                    cal.cy = cy_out;
                    cal.centered_principal_point = false;
                }
            }
            cal.k = k_fit;
            cal.source = "Embedded Insta360 single-lens fisheye (" + crop.label + ")";

            // Verify interior cardinal and diagonal points within the fitted forward-hemisphere
            // domain round-trip cleanly through OPENCV_FISHEYE bearing().
            const double check_rx = std::min(0.45 * double(video_width), 0.85 * sample_radii.back());
            const double check_ry = std::min(0.45 * double(video_height), 0.85 * sample_radii.back());
            const double check_d = std::min(std::min(check_rx, check_ry), 0.60 * sample_radii.back());
            bool domain_ok = true;
            for (const glm::dvec2 pt : {
                     glm::dvec2(cal.cx - check_rx, cal.cy),
                     glm::dvec2(cal.cx + check_rx, cal.cy),
                     glm::dvec2(cal.cx, cal.cy - check_ry),
                     glm::dvec2(cal.cx, cal.cy + check_ry),
                     glm::dvec2(cal.cx - check_d, cal.cy - check_d),
                     glm::dvec2(cal.cx + check_d, cal.cy - check_d),
                     glm::dvec2(cal.cx - check_d, cal.cy + check_d),
                     glm::dvec2(cal.cx + check_d, cal.cy + check_d),
                 }) {
                if (!cal.bearing(pt)) {
                    domain_ok = false;
                    break;
                }
            }
            if (!domain_ok)
                continue;

            out.push_back(Insta360SingleLensCandidate{std::move(cal), crop.label, rms_err, max_err});
        }

        return out;
    }

    std::vector<Insta360SingleLensCandidate>
    deriveInsta360SingleLensFisheyeCandidatesForVideo(const std::filesystem::path& video_path,
                                                      const int video_width, const int video_height,
                                                      const std::stop_token stop) {
        if (video_width <= 0 || video_height <= 0 || !hasInsta360TrailerMagic(video_path))
            return {};
        try {
            const auto insv = readInsvMetadata(video_path, {.stop = stop, .maker_only = true});
            return deriveInsta360SingleLensFisheyeCandidates(insv, video_width, video_height);
        } catch (const std::exception& e) {
            LOG_DEBUG("Insta360 single-lens fisheye candidate derivation skipped for '{}': {}",
                      core::path_to_utf8(video_path.filename()), e.what());
            return {};
        }
    }

    namespace {
        // Exact 3x2 local pixel-to-bearing Jacobian J = [db/du, db/dv] at pixel px.
        Eigen::Matrix<double, 3, 2> bearingPixelJacobian(
            const Calibration& cal, const glm::dvec2& px, const Eigen::Vector3d& b) {
            Eigen::Matrix<double, 3, 2> J = Eigen::Matrix<double, 3, 2>::Zero();
            const double inv_f = 1.0 / std::max(1.0, 0.5 * (cal.fx + cal.fy));

            const auto b_xp = cal.bearing(glm::dvec2(px.x + 0.5, px.y));
            const auto b_xm = cal.bearing(glm::dvec2(px.x - 0.5, px.y));
            if (b_xp && b_xm) {
                J.col(0) = Eigen::Vector3d(b_xp->x - b_xm->x, b_xp->y - b_xm->y, b_xp->z - b_xm->z);
            } else if (b_xp) {
                J.col(0) = 2.0 * Eigen::Vector3d(b_xp->x - b.x(), b_xp->y - b.y(), b_xp->z - b.z());
            } else if (b_xm) {
                J.col(0) = 2.0 * Eigen::Vector3d(b.x() - b_xm->x, b.y() - b_xm->y, b.z() - b_xm->z);
            } else {
                J.col(0) = Eigen::Vector3d(inv_f, 0.0, 0.0);
            }

            const auto b_yp = cal.bearing(glm::dvec2(px.x, px.y + 0.5));
            const auto b_ym = cal.bearing(glm::dvec2(px.x, px.y - 0.5));
            if (b_yp && b_ym) {
                J.col(1) = Eigen::Vector3d(b_yp->x - b_ym->x, b_yp->y - b_ym->y, b_yp->z - b_ym->z);
            } else if (b_yp) {
                J.col(1) = 2.0 * Eigen::Vector3d(b_yp->x - b.x(), b_yp->y - b.y(), b_yp->z - b.z());
            } else if (b_ym) {
                J.col(1) = 2.0 * Eigen::Vector3d(b.x() - b_ym->x, b.y() - b_ym->y, b.z() - b_ym->z);
            } else {
                J.col(1) = Eigen::Vector3d(0.0, inv_f, 0.0);
            }
            return J;
        }
    } // namespace

    EpipolarModelScore scoreCalibrationOnMatchPairs(
        const Calibration& cal_at_probe,
        const std::vector<MotionMatchPair>& pairs,
        const std::stop_token stop) {
        EpipolarModelScore out;
        if (stop.stop_requested() || cal_at_probe.width <= 0 || cal_at_probe.height <= 0 || pairs.empty())
            return out;

        constexpr double kMsacCapPx = 3.0;
        constexpr double kMsacCapSq = kMsacCapPx * kMsacCapPx;
        constexpr double kInlierPx = 2.0;
        constexpr int kRansacIters = 180;
        const double img_cx = 0.5 * double(cal_at_probe.width);
        const double img_cy = 0.5 * double(cal_at_probe.height);
        const double half_diag = std::hypot(img_cx, img_cy);
        const double periph_r_sq = (0.45 * half_diag) * (0.45 * half_diag);

        double total_msac_sq = 0.0;
        size_t total_matches = 0;
        double periph_msac_sq = 0.0;
        size_t periph_matches = 0;
        size_t total_inliers_2px = 0;
        std::vector<double> all_inlier_px;

        for (size_t pi = 0; pi < pairs.size(); ++pi) {
            if (stop.stop_requested())
                return EpipolarModelScore{};
            const auto& mp = pairs[pi];
            const size_t n_raw = std::min(mp.pts1.size(), mp.pts2.size());
            if (n_raw < 20)
                continue;

            // Subsample deterministically to <= 400 matches identically across all models so every
            // candidate and the pinhole baseline are evaluated on the exact same match population.
            std::vector<size_t> sel;
            if (n_raw <= 400) {
                sel.resize(n_raw);
                std::iota(sel.begin(), sel.end(), size_t{0});
            } else {
                sel.reserve(400);
                for (size_t k = 0; k < 400; ++k)
                    sel.push_back((k * n_raw) / 400u);
            }

            std::vector<Eigen::Vector3d> b1, b2;
            std::vector<Eigen::Matrix<double, 3, 2>> J1, J2;
            std::vector<bool> is_periph;
            b1.reserve(sel.size());
            b2.reserve(sel.size());
            J1.reserve(sel.size());
            J2.reserve(sel.size());
            is_periph.reserve(sel.size());

            size_t pair_periph_total = 0;
            size_t dropped_outside_domain = 0;
            size_t dropped_periph_outside_domain = 0;
            for (const size_t idx : sel) {
                const double d1_sq =
                    (mp.pts1[idx].x - img_cx) * (mp.pts1[idx].x - img_cx) +
                    (mp.pts1[idx].y - img_cy) * (mp.pts1[idx].y - img_cy);
                const double d2_sq =
                    (mp.pts2[idx].x - img_cx) * (mp.pts2[idx].x - img_cx) +
                    (mp.pts2[idx].y - img_cy) * (mp.pts2[idx].y - img_cy);
                const bool periph = std::max(d1_sq, d2_sq) >= periph_r_sq;
                if (periph)
                    ++pair_periph_total;

                const auto r1 = cal_at_probe.bearing(mp.pts1[idx]);
                const auto r2 = cal_at_probe.bearing(mp.pts2[idx]);
                if (!r1 || !r2) {
                    ++dropped_outside_domain;
                    if (periph)
                        ++dropped_periph_outside_domain;
                    continue;
                }
                const Eigen::Vector3d e1(r1->x, r1->y, r1->z);
                const Eigen::Vector3d e2(r2->x, r2->y, r2->z);
                b1.push_back(e1);
                b2.push_back(e2);
                J1.push_back(bearingPixelJacobian(cal_at_probe, mp.pts1[idx], e1));
                J2.push_back(bearingPixelJacobian(cal_at_probe, mp.pts2[idx], e2));
                is_periph.push_back(periph);
            }

            // Always include every eligible pair in the common denominator so a broken candidate
            // cannot improve its average by dropping difficult pairs.
            ++out.pairs_evaluated;
            total_matches += sel.size();
            periph_matches += pair_periph_total;

            const size_t n = b1.size();
            if (n < 20) {
                total_msac_sq += double(sel.size()) * kMsacCapSq;
                periph_msac_sq += double(pair_periph_total) * kMsacCapSq;
                continue;
            }

            auto eval_pixel_err = [&](const Eigen::Matrix3d& E, const size_t i) -> double {
                const Eigen::Vector3d l2 = E * b1[i];
                const Eigen::Vector3d l1 = E.transpose() * b2[i];
                const Eigen::Vector2d g2 = J2[i].transpose() * l2;
                const Eigen::Vector2d g1 = J1[i].transpose() * l1;
                const double g2_norm = g2.norm();
                const double g1_norm = g1.norm();
                if (!(g2_norm > 1e-12) || !(g1_norm > 1e-12))
                    return kMsacCapPx;
                const double num = std::abs(b2[i].dot(l2));
                const double px2 = num / g2_norm;
                const double px1 = num / g1_norm;
                return std::sqrt(0.5 * (px1 * px1 + px2 * px2));
            };

            std::mt19937 rng(static_cast<uint32_t>(0x5EED1234u + pi * 977u));
            std::uniform_int_distribution<size_t> dist(0, n - 1);
            Eigen::Matrix3d best_E = Eigen::Matrix3d::Zero();
            double best_cost = std::numeric_limits<double>::infinity();
            bool found_E = false;

            int iter_limit = kRansacIters;
            for (int iter = 0; iter < iter_limit; ++iter) {
                if ((iter & 15) == 0 && stop.stop_requested())
                    return EpipolarModelScore{};
                std::array<size_t, 5> idx{};
                bool dup = false;
                for (int k = 0; k < 5; ++k) {
                    idx[k] = dist(rng);
                    for (int j = 0; j < k; ++j) {
                        if (idx[j] == idx[k]) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup)
                        break;
                }
                if (dup)
                    continue;
                std::array<Eigen::Vector3d, 5> s1, s2;
                for (int k = 0; k < 5; ++k) {
                    s1[k] = b1[idx[k]];
                    s2[k] = b2[idx[k]];
                }
                const auto e_cands = engine::solveEssential5Point(s1, s2);
                for (const auto& E : e_cands) {
                    double cost = 0.0;
                    size_t inl = 0;
                    for (size_t i = 0; i < n; ++i) {
                        const double e_px = eval_pixel_err(E, i);
                        if (e_px < kMsacCapPx) {
                            cost += e_px * e_px;
                            if (e_px < kInlierPx)
                                ++inl;
                        } else {
                            cost += kMsacCapSq;
                        }
                    }
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_E = E;
                        found_E = true;
                        const double r = double(inl) / double(n);
                        const double p5 = r * r * r * r * r;
                        if (p5 > 1e-4 && p5 < 0.99999) {
                            const int needed = int(std::ceil(std::log(0.005) / std::log(1.0 - p5)));
                            iter_limit = std::min(iter_limit, std::max(30, needed));
                        }
                    }
                }
            }
            if (!found_E) {
                total_msac_sq += double(sel.size()) * kMsacCapSq;
                periph_msac_sq += double(pair_periph_total) * kMsacCapSq;
                continue;
            }

            // Matches outside the candidate's bearing domain incur the MSAC cap penalty so an
            // over-narrow fisheye domain cannot inflate its score by dropping outer matches.
            total_msac_sq += double(dropped_outside_domain) * kMsacCapSq;
            periph_msac_sq += double(dropped_periph_outside_domain) * kMsacCapSq;

            for (size_t i = 0; i < n; ++i) {
                const double e_px = eval_pixel_err(best_E, i);
                const double c_sq = (e_px < kMsacCapPx) ? (e_px * e_px) : kMsacCapSq;
                total_msac_sq += c_sq;
                if (is_periph[i]) {
                    periph_msac_sq += c_sq;
                }
                if (e_px < kInlierPx) {
                    ++total_inliers_2px;
                    all_inlier_px.push_back(e_px);
                }
            }
        }

        if (out.pairs_evaluated == 0 || total_matches == 0)
            return out;
        out.mean_msac_px = std::sqrt(total_msac_sq / double(total_matches));
        out.peripheral_msac_px =
            periph_matches > 0
                ? std::sqrt(periph_msac_sq / double(periph_matches))
                : std::numeric_limits<double>::infinity();
        out.median_inlier_px = all_inlier_px.empty() ? kMsacCapPx : medianOfValues(std::move(all_inlier_px));
        out.inliers_2px = total_inliers_2px;
        out.total_matches = total_matches;
        out.peripheral_matches = periph_matches;
        out.valid = std::isfinite(out.mean_msac_px);
        return out;
    }

    EpipolarSelectionDecision selectBestCandidateByEpipolarGeometry(
        const std::vector<Calibration>& candidates_at_probe,
        const Calibration& pinhole_at_probe,
        const std::vector<MotionMatchPair>& pairs,
        const std::stop_token stop) {
        EpipolarSelectionDecision decision;
        if (stop.stop_requested() || candidates_at_probe.empty() || pairs.empty())
            return decision;

        decision.pinhole_score = scoreCalibrationOnMatchPairs(pinhole_at_probe, pairs, stop);
        if (stop.stop_requested() || !decision.pinhole_score.valid || decision.pinhole_score.pairs_evaluated == 0)
            return decision;

        int best_idx = -1;
        EpipolarModelScore best_score;
        for (size_t ci = 0; ci < candidates_at_probe.size(); ++ci) {
            if (stop.stop_requested())
                return EpipolarSelectionDecision{};
            const auto sc = scoreCalibrationOnMatchPairs(candidates_at_probe[ci], pairs, stop);
            if (!sc.valid || sc.pairs_evaluated == 0)
                continue;
            LOG_DEBUG("Epipolar candidate[{}] '{}': msac={:.3f}px periph={:.3f}px ({}) med={:.3f}px inl2px={}/{} (pinhole: msac={:.3f}px periph={:.3f}px ({}) inl2px={}/{})",
                      ci, candidates_at_probe[ci].source, sc.mean_msac_px, sc.peripheral_msac_px,
                      sc.peripheral_matches, sc.median_inlier_px, sc.inliers_2px, sc.total_matches,
                      decision.pinhole_score.mean_msac_px, decision.pinhole_score.peripheral_msac_px,
                      decision.pinhole_score.peripheral_matches,
                      decision.pinhole_score.inliers_2px, decision.pinhole_score.total_matches);
            if (best_idx < 0 || sc.mean_msac_px < best_score.mean_msac_px) {
                best_idx = static_cast<int>(ci);
                best_score = sc;
            }
        }
        if (best_idx < 0)
            return decision;

        const auto& pin = decision.pinhole_score;
        constexpr size_t kMinPeripheralMatches = 40;
        const bool min_support =
            best_score.pairs_evaluated >= 2 && best_score.inliers_2px >= 80 &&
            best_score.median_inlier_px <= 1.25 &&
            best_score.peripheral_matches >= kMinPeripheralMatches &&
            pin.peripheral_matches >= kMinPeripheralMatches &&
            std::isfinite(best_score.peripheral_msac_px) &&
            std::isfinite(pin.peripheral_msac_px);
        const bool clearly_lower_err =
            best_score.mean_msac_px <= 0.82 * pin.mean_msac_px &&
            best_score.peripheral_msac_px <= 0.78 * pin.peripheral_msac_px;
        const bool stronger_inliers =
            best_score.inliers_2px > pin.inliers_2px &&
            (best_score.inliers_2px * 100u >= pin.inliers_2px * 105u ||
             best_score.mean_msac_px <= 0.70 * pin.mean_msac_px);

        if (min_support && clearly_lower_err && stronger_inliers) {
            decision.best_index = best_idx;
            decision.best_score = best_score;
        }
        return decision;
    }

    std::optional<Insta360SingleLensCandidate>
    verifyInsta360SingleLensFisheyeForVideo(const std::filesystem::path& video_path,
                                            const VideoOptions& base_video_opts,
                                            const Calibration& pinhole_baseline,
                                            const std::stop_token stop) {
        if (stop.stop_requested() || pinhole_baseline.width < 64 || pinhole_baseline.height < 64)
            return std::nullopt;
        const auto candidates = deriveInsta360SingleLensFisheyeCandidatesForVideo(
            video_path, pinhole_baseline.width, pinhole_baseline.height, stop);
        if (candidates.empty() || stop.stop_requested())
            return std::nullopt;

        try {
            VideoOptions probe_opts = base_video_opts;
            probe_opts.causal_replay = false;
            probe_opts.source_epoch = {};
            probe_opts.retain_cpu_preview = false;
            probe_opts.color = io::video::VideoColorOptions::original();
            probe_opts.resolved_colors.reset();
            probe_opts.resolved_color_override.reset();
            probe_opts.read_motion_metadata = false;
            probe_opts.metadata_callback = {};

            Video probe(video_path, /*max_width=*/960, stop, probe_opts);
            const int pw = probe.width();
            const int ph = probe.height();
            const double dur = probe.duration();
            if (pw < 64 || ph < 64 || !std::isfinite(dur) || dur < 0.8)
                return std::nullopt;

            auto sift_lease = SlamGpuService::instance().acquireSiftLease();
            std::vector<MotionMatchPair> pairs;
            pairs.reserve(5);

            for (const double frac : {0.10, 0.28, 0.46, 0.64, 0.82}) {
                if (stop.stop_requested())
                    return std::nullopt;
                const double t1 = std::max(0.0, std::min(dur - 0.6, dur * frac));
                VideoFrame f1, f2;
                try {
                    probe.seek(t1);
                    if (!probe.next(f1, std::max(0.0, t1 - 0.1)) || !f1.rgb.is_valid())
                        continue;
                    bool got_f2 = false;
                    for (const double dt : {0.75, 1.5, 0.35}) {
                        if (stop.stop_requested())
                            return std::nullopt;
                        const double target_t2 = f1.timestamp + dt;
                        if (target_t2 >= dur - 0.05)
                            continue;
                        if (dt < 0.75) {
                            probe.seek(target_t2);
                        }
                        while (probe.next(f2, std::max(0.0, target_t2 - 0.05))) {
                            if (f2.timestamp >= target_t2 - 0.05 && f2.rgb.is_valid()) {
                                got_f2 = true;
                                break;
                            }
                            if (stop.stop_requested())
                                return std::nullopt;
                        }
                        if (got_f2)
                            break;
                    }
                    if (!got_f2 || !f2.rgb.is_valid())
                        continue;
                } catch (const std::exception& e) {
                    LOG_DEBUG("Insta360 single-lens probe seek skipped: {}", e.what());
                    continue;
                }

                if (stop.stop_requested())
                    return std::nullopt;
                const auto s1 = SlamGpuService::instance().extractSift(
                    SiftExtractRequest{f1.rgb, false, false, false, true, std::nullopt});
                if (stop.stop_requested())
                    return std::nullopt;
                const auto s2 = SlamGpuService::instance().extractSift(
                    SiftExtractRequest{f2.rgb, false, false, false, true, std::nullopt});
                if (s1.keypoints.size() < 80 || s2.keypoints.size() < 80 ||
                    s1.descriptors.empty() || s2.descriptors.empty()) {
                    continue;
                }
                SiftMatchConfig mcfg;
                mcfg.max_ratio = 0.78f;
                mcfg.cross_check = true;
                const auto matches = matchSiftGpu(s1.descriptors, s2.descriptors, mcfg);
                if (matches.size() < 60)
                    continue;

                MotionMatchPair mp;
                mp.pts1.reserve(matches.size());
                mp.pts2.reserve(matches.size());
                std::vector<double> disp;
                disp.reserve(matches.size());
                for (const auto& [i1, i2] : matches) {
                    if (i1 < 0 || i2 < 0 || size_t(i1) >= s1.keypoints.size() || size_t(i2) >= s2.keypoints.size())
                        continue;
                    const glm::dvec2 p1(s1.keypoints[size_t(i1)].pt.x, s1.keypoints[size_t(i1)].pt.y);
                    const glm::dvec2 p2(s2.keypoints[size_t(i2)].pt.x, s2.keypoints[size_t(i2)].pt.y);
                    mp.pts1.push_back(p1);
                    mp.pts2.push_back(p2);
                    disp.push_back(glm::length(p2 - p1));
                }
                if (mp.pts1.size() < 60)
                    continue;
                // Require non-trivial motion across the pair so epipolar geometry constrains distortion.
                if (medianOfValues(std::move(disp)) < 8.0)
                    continue;
                pairs.push_back(std::move(mp));
            }
            if (stop.stop_requested() || pairs.size() < 2)
                return std::nullopt;

            std::vector<Calibration> cands_probe;
            cands_probe.reserve(candidates.size());
            for (const auto& c : candidates)
                cands_probe.push_back(c.calibration.scaled(pw, ph));
            const Calibration pin_probe = pinhole_baseline.scaled(pw, ph);

            const auto decision = selectBestCandidateByEpipolarGeometry(cands_probe, pin_probe, pairs, stop);
            if (stop.stop_requested())
                return std::nullopt;
            if (decision.best_index >= 0 && static_cast<size_t>(decision.best_index) < candidates.size()) {
                const auto& chosen = candidates[static_cast<size_t>(decision.best_index)];
                LOG_INFO("Verified embedded Insta360 single-lens fisheye ({}, {}x{}, {} pair(s)): fx={:.1f} fy={:.1f} k=[{:.4f},{:.4f},{:.4f},{:.4f}] (epipolar msac {:.2f}px / periph {:.2f}px / {} inliers vs pinhole {:.2f}px / {:.2f}px / {} inliers)",
                         chosen.crop_label, chosen.calibration.width, chosen.calibration.height,
                         decision.best_score.pairs_evaluated,
                         chosen.calibration.fx, chosen.calibration.fy,
                         chosen.calibration.k[0], chosen.calibration.k[1],
                         chosen.calibration.k[2], chosen.calibration.k[3],
                         decision.best_score.mean_msac_px, decision.best_score.peripheral_msac_px,
                         decision.best_score.inliers_2px,
                         decision.pinhole_score.mean_msac_px, decision.pinhole_score.peripheral_msac_px,
                         decision.pinhole_score.inliers_2px);
                return chosen;
            }
            LOG_INFO("Insta360 single-lens fisheye probe fell back to pinhole/AnyCalib for '{}' ({} pair(s), pinhole msac={:.2f}px periph={:.2f}px)",
                     core::path_to_utf8(video_path.filename()), decision.pinhole_score.pairs_evaluated,
                     decision.pinhole_score.mean_msac_px, decision.pinhole_score.peripheral_msac_px);
            return std::nullopt;
        } catch (const std::exception& e) {
            LOG_DEBUG("Insta360 single-lens epipolar verification skipped: {}", e.what());
            return std::nullopt;
        }
    }
} // namespace lfs::slam
