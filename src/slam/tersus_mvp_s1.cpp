/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "tersus_mvp_s1.hpp"

#include "engine/geometry.hpp"
#include "lidar/gnss_rtk.hpp"

#include <Eigen/LU>
#include <Eigen/SVD>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <io/tersus_capture_io.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace lfs::slam {
    using namespace lfs::io;
    namespace {
        struct ResolvedPaths {
            std::filesystem::path root_dir;
            std::filesystem::path mcap_path;
            std::filesystem::path calibration_path;
            std::filesystem::path device_info_path;
            bool mcap_verified = false;
        };

        std::optional<ResolvedPaths> resolvePaths(const std::filesystem::path& input) noexcept {
            std::error_code ec;
            ResolvedPaths out;
            if (lfs::core::native_fs::is_directory(input, ec)) {
                out.root_dir = input;
                const auto mcap_data = input / "data" / "data_raw.mcap";
                const auto mcap_root = input / "data_raw.mcap";
                if (lfs::core::native_fs::is_regular_file(mcap_data, ec))
                    out.mcap_path = mcap_data;
                else if (lfs::core::native_fs::is_regular_file(mcap_root, ec))
                    out.mcap_path = mcap_root;
                else
                    return std::nullopt;

                const auto cal_info = input / "info" / "calibration.json";
                const auto cal_root = input / "calibration.json";
                if (lfs::core::native_fs::is_regular_file(cal_info, ec))
                    out.calibration_path = cal_info;
                else if (lfs::core::native_fs::is_regular_file(cal_root, ec))
                    out.calibration_path = cal_root;
                else
                    return std::nullopt;

                const auto dev_info = input / "info" / "device_info.json";
                if (lfs::core::native_fs::is_regular_file(dev_info, ec))
                    out.device_info_path = dev_info;
                return out;
            }

            if (isMcapFile(input)) {
                out.mcap_path = input;
                out.mcap_verified = true;
                const auto parent = input.parent_path();
                const auto grand = parent.parent_path();
                if (lfs::core::native_fs::is_regular_file(grand / "info" / "calibration.json", ec)) {
                    out.root_dir = grand;
                    out.calibration_path = grand / "info" / "calibration.json";
                    const auto dev = grand / "info" / "device_info.json";
                    if (lfs::core::native_fs::is_regular_file(dev, ec))
                        out.device_info_path = dev;
                    return out;
                }
                if (lfs::core::native_fs::is_regular_file(parent / "info" / "calibration.json", ec)) {
                    out.root_dir = parent;
                    out.calibration_path = parent / "info" / "calibration.json";
                    const auto dev = parent / "info" / "device_info.json";
                    if (lfs::core::native_fs::is_regular_file(dev, ec))
                        out.device_info_path = dev;
                    return out;
                }
                if (lfs::core::native_fs::is_regular_file(parent / "calibration.json", ec)) {
                    out.root_dir = parent;
                    out.calibration_path = parent / "calibration.json";
                    return out;
                }
            }
            return std::nullopt;
        }

        Eigen::Matrix3d projectSO3Svd(const Eigen::Matrix3d& raw) {
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(raw, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
            if (R.determinant() < 0.0) {
                Eigen::Matrix3d U = svd.matrixU();
                U.col(2) *= -1.0;
                R = U * svd.matrixV().transpose();
            }
            return engine::orthonormalizeSO3(R);
        }

        Eigen::Matrix3d readMat3(const nlohmann::json& j) {
            Eigen::Matrix3d m;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    m(r, c) = j.at(r).at(c).get<double>();
            return projectSO3Svd(m);
        }

        Eigen::Vector3d readVec3(const nlohmann::json& j) {
            return Eigen::Vector3d(j.at(0).get<double>(), j.at(1).get<double>(), j.at(2).get<double>());
        }

        void requireRos1Encoding(const McapSummary& summary, const uint16_t channel_id, const char* role) {
            const auto it = summary.channels.find(channel_id);
            if (it == summary.channels.end())
                return;
            if (!it->second.message_encoding.empty() && it->second.message_encoding != "ros1") {
                throw std::runtime_error(std::string("Unsupported MCAP encoding '") + it->second.message_encoding +
                                         "' on " + role + " topic '" + it->second.topic + "' (expected ros1)");
            }
        }

        uint64_t computeFolderBytes(const std::filesystem::path& root) noexcept {
            std::error_code ec;
            uint64_t total = 0;
            for (const auto& entry : lfs::core::native_fs::recursive_directory_iterator(
                     root, std::filesystem::directory_options::skip_permission_denied, ec)) {
                if (ec) {
                    ec.clear();
                    continue;
                }
                if (entry.is_regular_file(ec)) {
                    const auto sz = entry.file_size(ec);
                    if (!ec)
                        total += sz;
                }
            }
            return total;
        }
    } // namespace

    rig::LensCalibration TersusCameraCalibration::toRigLensCalibration() const {
        rig::LensCalibration cal;
        cal.model = rig::LensModel::ThetaPolynomial4;
        cal.width = width;
        cal.height = height;
        cal.camera_matrix << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0;
        cal.theta_polynomial = k;
        cal.theta_max = theta_max;
        cal.provenance = "tersus_factory_calibration";
        return cal;
    }

    double computeFisheyeThetaMax(const std::array<double, 4>& k, const double f_min, const int min_dim) noexcept {
        const double max_r_norm = (0.505 * double(min_dim)) / std::max(f_min, 1.0);
        double theta_max = 1.55;
        constexpr int kSteps = 1024;
        for (int i = 1; i <= kSteps; ++i) {
            const double th = 2.0 * double(i) / double(kSteps);
            const double t2 = th * th;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t4 * t4;
            const double dr = 1.0 + 3.0 * k[0] * t2 + 5.0 * k[1] * t4 + 7.0 * k[2] * t6 + 9.0 * k[3] * t8;
            const double r = th * (1.0 + k[0] * t2 + k[1] * t4 + k[2] * t6 + k[3] * t8);
            if (!std::isfinite(dr) || !std::isfinite(r) || dr <= 0.05 || r > max_r_norm)
                break;
            theta_max = th;
        }
        return std::clamp(theta_max, 0.8, 1.95);
    }

    bool isTersusMvpS1Capture(const std::filesystem::path& path) noexcept {
        const auto resolved = resolvePaths(path);
        if (!resolved.has_value())
            return false;
        return resolved->mcap_verified || isMcapFile(resolved->mcap_path);
    }

    TersusMvpS1Capture loadTersusMvpS1Capture(const std::filesystem::path& path) {
        const auto resolved = resolvePaths(path);
        if (!resolved)
            throw std::invalid_argument("Not a Tersus MVP-S1 capture (missing data_raw.mcap or info/calibration.json)");

        TersusMvpS1Capture cap;
        cap.root_dir = resolved->root_dir;
        cap.mcap_path = resolved->mcap_path;
        cap.calibration_path = resolved->calibration_path;
        cap.device_info_path = resolved->device_info_path;

        {
            std::error_code ec;
            const auto meta_p = cap.root_dir / "metadata.yaml";
            if (lfs::core::native_fs::is_regular_file(meta_p, ec))
                cap.metadata_yaml_path = meta_p;
            const auto las_p = cap.root_dir / "colorized-realtime.las";
            const auto pcd_p = cap.root_dir / "Preview.pcd";
            if (lfs::core::native_fs::is_regular_file(las_p, ec) &&
                lfs::core::native_fs::file_size(las_p, ec) >= 227) {
                cap.preview_cloud_path = las_p;
            } else if (lfs::core::native_fs::is_regular_file(pcd_p, ec)) {
                cap.preview_cloud_path = pcd_p;
            }
            const auto jpg_p = cap.root_dir / "Preview.jpg";
            if (lfs::core::native_fs::is_regular_file(jpg_p, ec))
                cap.preview_image_path = jpg_p;
            const auto odom_p = cap.root_dir / "odom-realtime.csv";
            if (lfs::core::native_fs::is_regular_file(odom_p, ec))
                cap.odometry_path = odom_p;
        }

        if (!cap.device_info_path.empty()) {
            std::ifstream dev_in(lfs::core::native_fs::native_path(cap.device_info_path));
            if (dev_in) {
                const auto dj = nlohmann::json::parse(dev_in, nullptr, false);
                if (!dj.is_discarded()) {
                    cap.model = dj.value("model", cap.model);
                    cap.serial_number = dj.value("SN", std::string{});
                    if (dj.contains("versions") && dj.at("versions").is_object())
                        cap.firmware = dj.at("versions").value("firmware", std::string{});
                }
            }
        }

        std::ifstream cal_in(lfs::core::native_fs::native_path(cap.calibration_path));
        if (!cal_in)
            throw std::runtime_error("Cannot open Tersus calibration.json: " + core::path_to_utf8(cap.calibration_path));

        nlohmann::json cj;
        try {
            cj = nlohmann::json::parse(cal_in);
        } catch (const std::exception& err) {
            throw std::runtime_error("Failed to parse Tersus calibration file " +
                                     core::path_to_utf8(cap.calibration_path) + ": " + err.what());
        }
        cap.calibration_time = cj.value("calibration_time", std::string{});

        if (cj.contains("imu") && cj.at("imu").is_array() && !cj.at("imu").empty()) {
            const auto& imu0 = cj.at("imu").at(0);
            if (imu0.contains("is_calibrated")) {
                if (imu0.at("is_calibrated").is_boolean())
                    cap.imu_calibrated = imu0.at("is_calibrated").get<bool>();
                else if (imu0.at("is_calibrated").is_number())
                    cap.imu_calibrated = imu0.at("is_calibrated").get<int>() != 0;
            }
            if (imu0.contains("lidar_to_imu_transform")) {
                const auto& xform = imu0.at("lidar_to_imu_transform");
                cap.R_imu_lidar = readMat3(xform.at("rotation"));
                cap.t_imu_lidar = readVec3(xform.at("position"));
            }
            if (imu0.contains("gnss_to_imu_transform") && imu0.at("gnss_to_imu_transform").is_object() &&
                imu0.at("gnss_to_imu_transform").contains("position")) {
                cap.t_imu_gnss = readVec3(imu0.at("gnss_to_imu_transform").at("position"));
                cap.has_gnss_lever_arm = true;
            }
        }
        if (!cap.has_gnss_lever_arm) {
            for (const char* key : {"gnss", "rtk"}) {
                if (!cj.contains(key) || !cj.at(key).is_object())
                    continue;
                const auto& gj = cj.at(key);
                if (gj.contains("lever_arm_imu") && gj.at("lever_arm_imu").is_array() &&
                    gj.at("lever_arm_imu").size() == 3) {
                    cap.t_imu_gnss = readVec3(gj.at("lever_arm_imu"));
                    cap.has_gnss_lever_arm = true;
                    break;
                }
                if (gj.contains("transform_from_imu") && gj.at("transform_from_imu").is_object() &&
                    gj.at("transform_from_imu").contains("position")) {
                    cap.t_imu_gnss = readVec3(gj.at("transform_from_imu").at("position"));
                    cap.has_gnss_lever_arm = true;
                    break;
                }
                if (gj.contains("transform_from_lidar") && gj.at("transform_from_lidar").is_object() &&
                    gj.at("transform_from_lidar").contains("position")) {
                    const Eigen::Vector3d t_lidar_gnss = readVec3(gj.at("transform_from_lidar").at("position"));
                    cap.t_imu_gnss = cap.R_imu_lidar * t_lidar_gnss + cap.t_imu_lidar;
                    cap.has_gnss_lever_arm = true;
                    break;
                }
            }
        }

        const Eigen::Matrix3d R_lidar_imu = cap.R_imu_lidar.transpose();
        const Eigen::Vector3d t_lidar_imu = -(R_lidar_imu * cap.t_imu_lidar);

        if (!cj.contains("cameras") || !cj.at("cameras").is_array() || cj.at("cameras").empty())
            throw std::runtime_error("Tersus calibration.json contains no cameras: " +
                                     core::path_to_utf8(cap.calibration_path));

        for (const auto& cam_j : cj.at("cameras")) {
            TersusCameraCalibration cam;
            cam.name = cam_j.value("name", std::string{"cam"});
            cam.topic = "/camera/" + cam.name + "/jpeg";
            cam.width = cam_j.at("width").get<int>();
            cam.height = cam_j.at("height").get<int>();
            const auto& intr = cam_j.at("intrinsic");
            cam.fx = intr.at("fl_x").get<double>();
            cam.fy = intr.at("fl_y").get<double>();
            cam.cx = intr.at("cx").get<double>();
            cam.cy = intr.at("cy").get<double>();
            if (cam.width <= 0 || cam.height <= 0 || cam.fx <= 0.0 || cam.fy <= 0.0) {
                throw std::runtime_error("Invalid camera intrinsics in " + core::path_to_utf8(cap.calibration_path));
            }
            if (cam_j.contains("distortion") && cam_j.at("distortion").contains("params")) {
                const auto& dp = cam_j.at("distortion").at("params");
                cam.k = {
                    dp.value("k1", 0.0),
                    dp.value("k2", 0.0),
                    dp.value("k3", 0.0),
                    dp.value("k4", 0.0),
                };
            }
            cam.theta_max = computeFisheyeThetaMax(cam.k, std::min(cam.fx, cam.fy), std::min(cam.width, cam.height));
            const auto& xform = cam_j.at("transform_from_lidar");
            cam.R_cam_lidar = readMat3(xform.at("rotation"));
            cam.t_cam_lidar = readVec3(xform.at("position"));

            // p_cam = R_cam_lidar * (R_lidar_imu * p_imu + t_lidar_imu) + t_cam_lidar
            cam.R_cam_imu = engine::orthonormalizeSO3(cam.R_cam_lidar * R_lidar_imu);
            cam.t_cam_imu = cam.R_cam_lidar * t_lidar_imu + cam.t_cam_lidar;
            cap.cameras.push_back(std::move(cam));
        }

        // Canonical [left, right] ordering when both names exist.
        std::stable_sort(cap.cameras.begin(), cap.cameras.end(), [](const auto& a, const auto& b) {
            auto rank = [](const std::string& n) { return n == "left" ? 0 : (n == "right" ? 1 : 2); };
            return rank(a.name) < rank(b.name);
        });
        return cap;
    }

    RecordingMetadata readTersusMvpS1Metadata(const std::filesystem::path& path,
                                              const CameraVendor vendor,
                                              const std::stop_token stop) {
        using nlohmann::json;
        if (stop.stop_requested())
            throw std::runtime_error("Metadata inspection cancelled");
        auto cap = loadTersusMvpS1Capture(path);
        const auto summary = readMcapSummary(cap.mcap_path);
        const double duration = summary.durationSeconds();

        auto ch_imu = summary.findChannelByTopic(cap.imu_topic);
        if (!ch_imu)
            ch_imu = summary.findChannelBySchemaSuffix("/Imu");
        auto ch_lidar = summary.findChannelByTopic(cap.lidar_topic);
        if (!ch_lidar)
            ch_lidar = summary.findChannelBySchemaSuffix("/CustomMsg");

        const auto ch_rtk_nmea = summary.findChannelByTopic(cap.rtk_nmea_topic);
        const auto ch_rtk_time = summary.findChannelByTopic(cap.rtk_time_topic);
        const auto ch_sys_info = summary.findChannelByTopic(cap.system_info_topic);

        if (ch_imu)
            requireRos1Encoding(summary, *ch_imu, "IMU");
        if (ch_lidar)
            requireRos1Encoding(summary, *ch_lidar, "LiDAR");

        const uint64_t imu_count = ch_imu ? summary.channelMessageCount(*ch_imu) : 0;
        const uint64_t lidar_count = ch_lidar ? summary.channelMessageCount(*ch_lidar) : 0;
        const uint64_t rtk_nmea_count = ch_rtk_nmea ? summary.channelMessageCount(*ch_rtk_nmea) : 0;
        const uint64_t rtk_time_count = ch_rtk_time ? summary.channelMessageCount(*ch_rtk_time) : 0;
        const uint64_t sys_info_count = ch_sys_info ? summary.channelMessageCount(*ch_sys_info) : 0;
        const bool has_stats = !summary.channel_message_counts.empty();
        const bool has_imu = ch_imu.has_value() && (!has_stats || imu_count > 0);
        const bool has_lidar = ch_lidar.has_value() && (!has_stats || lidar_count > 0);
        const bool has_gnss = ch_rtk_nmea.has_value() && (!has_stats || rtk_nmea_count > 0);
        const bool has_system_info = ch_sys_info.has_value() && (!has_stats || sys_info_count > 0);
        const bool ready = has_lidar && has_imu && !cap.cameras.empty();

        RigSystemTelemetry sys_telemetry;
        if (has_system_info && !summary.chunks.empty()) {
            try {
                lidar::TersusSystemInfoParser sys_parser;
                uint64_t total_chunk_bytes = 0;
                bool all_uncompressed_indexed = true;
                for (const auto& ci : summary.chunks) {
                    total_chunk_bytes += ci.chunk_length;
                    if (!ci.compression.empty() || ci.message_index_offsets.empty())
                        all_uncompressed_indexed = false;
                }
                constexpr uint64_t kFullReadCapBytes = 32ULL * 1024ULL * 1024ULL;
                if (total_chunk_bytes <= kFullReadCapBytes) {
                    streamMcapMessages(
                        cap.mcap_path, summary, {*ch_sys_info},
                        [&](const McapMessageView& msg) {
                            std::string text;
                            if (decodeRos1String(msg.data, text))
                                sys_parser.feedJson(text, msg.log_time_ns);
                            return !stop.stop_requested();
                        },
                        stop);
                } else if (all_uncompressed_indexed) {
                    const auto idx = buildMcapChannelIndex(cap.mcap_path, summary, *ch_sys_info);
                    if (!idx.entries.empty()) {
                        McapRandomReader reader(cap.mcap_path, summary);
                        constexpr size_t kMaxSamples = 32;
                        const size_t n = idx.entries.size();
                        const size_t step = std::max<size_t>(1, n / kMaxSamples);
                        std::vector<uint8_t> payload;
                        auto sampleAt = [&](const size_t pos) {
                            uint64_t lt = idx.entries[pos].log_time_ns;
                            if (reader.readMessagePayload(idx.entries[pos], payload, &lt)) {
                                std::string text;
                                if (decodeRos1String(payload, text))
                                    sys_parser.feedJson(text, lt);
                            }
                        };
                        for (size_t pos = 0; pos < n && !stop.stop_requested(); pos += step)
                            sampleAt(pos);
                        if (!stop.stop_requested() && (n - 1) % step != 0)
                            sampleAt(n - 1);
                    }
                }
                sys_telemetry = sys_parser.summary();
            } catch (const std::exception& err) {
                LOG_WARN("Failed to sample Tersus /system_info telemetry: {}", err.what());
            }
        }

        const io::TersusMetadataYaml yaml_meta =
            !cap.metadata_yaml_path.empty() ? io::loadTersusMetadataYaml(cap.metadata_yaml_path) : io::TersusMetadataYaml{};
        const io::TersusOdometry odom =
            !cap.odometry_path.empty() ? io::loadTersusOdometry(cap.odometry_path, summary.start_time_ns) : io::TersusOdometry{};
        json at_rest_json = json::array();
        for (const auto& [t0, t1] : odom.at_rest_spans)
            at_rest_json.push_back({t0, t1});
        json ctrl_pts_json = json::array();
        for (const auto& cp : odom.control_points) {
            ctrl_pts_json.push_back({
                {"ctrl_pt_idx", cp.ctrl_pt_idx},
                {"start_time_s", cp.start_time_s},
                {"end_time_s", cp.end_time_s},
                {"sample_count", cp.sample_count},
                {"pos_world", cp.pos_world},
                {"pos_dataset", cp.pos_dataset},
            });
        }

        RecordingMetadata meta;
        meta.source = cap.root_dir;
        auto& report = meta.report;
        report = {
            {"requested_vendor", cameraVendorName(vendor)},
            {"vendor", "tersus_mvp_s1"},
            {"product", "Tersus " + cap.model + (cap.serial_number.empty() ? "" : (" (" + cap.serial_number + ")"))},
            {"model", cap.model},
            {"serial_number", cap.serial_number},
            {"firmware", cap.firmware},
            {"calibration_time", cap.calibration_time},
            {"imu_calibrated", cap.imu_calibrated},
            {"capture_time", yaml_meta.start_time},
            {"rtk_fixed_ratio", yaml_meta.rtk_fixed_ratio},
            {"input_kind", "lidar_rig_mcap"},
            {"mcap_path", core::path_to_utf8(cap.mcap_path)},
            {"mcap_start_ns", summary.start_time_ns},
            {"calibration_path", core::path_to_utf8(cap.calibration_path)},
            {"preview_cloud_path", cap.preview_cloud_path.empty() ? std::string{} : core::path_to_utf8(cap.preview_cloud_path)},
            {"preview_image_path", cap.preview_image_path.empty() ? std::string{} : core::path_to_utf8(cap.preview_image_path)},
            {"odometry_path", cap.odometry_path.empty() ? std::string{} : core::path_to_utf8(cap.odometry_path)},
            {"path_length_m", odom.path_length_m},
            {"at_rest_spans", std::move(at_rest_json)},
            {"rtk_ppk_fixed_samples", odom.rtk_ppk_fixed_samples},
            {"control_point_count", odom.control_points.size()},
            {"control_points", std::move(ctrl_pts_json)},
            {"folder_bytes", computeFolderBytes(cap.root_dir)},
            {"has_lidar", has_lidar},
            {"has_imu", has_imu},
            {"has_gnss", has_gnss},
            {"has_system_info", has_system_info},
            {"lidar_scans", lidar_count},
            {"imu_samples", imu_count},
            {"rtk_nmea_messages", rtk_nmea_count},
            {"rtk_time_messages", rtk_time_count},
            {"system_info_messages", sys_info_count},
            {"system_info", lidar::systemTelemetryToJson(sys_telemetry)},
            {"warnings", sys_telemetry.warnings},
            {"duration_seconds", duration},
            {"video_tracks", json::array()},
            {"auxiliary_video_tracks", json::array()},
            {"lenses", json::array()},
            {"lens_calibration_profiles", json::array()},
            {"calibration_profiles", int(cap.cameras.size())},
            {"has_per_lens_calibration", true},
            {"lens_calibration_source", core::path_to_utf8(cap.calibration_path)},
            {"tracking_calibration_ready", ready},
            {"self_calibration_supported", false},
            {"rig_extrinsics_validated", ready},
            {"status", ""},
        };

        uint64_t max_frames = 0;
        for (size_t i = 0; i < cap.cameras.size(); ++i) {
            const auto& cam = cap.cameras[i];
            const auto cid = summary.findChannelByTopic(cam.topic);
            if (cid)
                requireRos1Encoding(summary, *cid, "camera");
            const uint64_t count = cid ? summary.channelMessageCount(*cid) : 0;
            max_frames = std::max(max_frames, count);
            const int fps_num = duration > 0.5 && count > 0 ? std::max(1, int(std::lround(double(count) / duration))) : 2;
            report["video_tracks"].push_back({
                {"stream_index", int(i)},
                {"name", cam.name},
                {"topic", cam.topic},
                {"width", cam.width},
                {"height", cam.height},
                {"frame_count", count},
                {"has_masks", false},
                {"time_base", {1, 1000000000}},
                {"average_frame_rate", {fps_num, 1}},
                {"duration_seconds", duration},
            });
            report["lenses"].push_back({
                {"profile_id", "tersus:" + cam.name},
                {"profile_name", cam.name},
                {"source", core::path_to_utf8(cap.calibration_path)},
                {"stream_index", int(i)},
                {"role", i == 0 ? "master" : "slave"},
                {"model", "OPENCV_FISHEYE"},
                {"width", cam.width},
                {"height", cam.height},
                {"camera_matrix", {{cam.fx, 0.0, cam.cx}, {0.0, cam.fy, cam.cy}, {0.0, 0.0, 1.0}}},
                {"distortion_k1_k2_k3_k4", cam.k},
                {"status", "Factory Tersus MVP-S1 calibration loaded"},
            });
        }
        report["frame_count"] = max_frames;
        if (ready) {
            report["status"] = "Tersus MVP-S1 LiDAR-Inertial-Visual capture ready (" +
                               std::to_string(lidar_count) + " LiDAR scans, " +
                               std::to_string(imu_count) + " IMU samples, " +
                               std::to_string(max_frames) + " stereo fisheye pairs).";
        } else {
            report["status"] = "Tersus MVP-S1 capture is missing required LiDAR or IMU topics.";
        }
        return meta;
    }

} // namespace lfs::slam
