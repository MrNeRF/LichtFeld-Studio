/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "tersus_mvp_s1.hpp"

#include "engine/geometry.hpp"
#include "lidar/lio_types.hpp"

#include <Eigen/LU>
#include <Eigen/SVD>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace lfs::slam {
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

        std::string trimAscii(std::string_view sv) {
            size_t b = 0;
            while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b])))
                ++b;
            size_t e = sv.size();
            while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1])))
                --e;
            return std::string(sv.substr(b, e - b));
        }

        uint64_t computeFolderBytes(const std::filesystem::path& root) noexcept {
            std::error_code ec;
            uint64_t total = 0;
            for (const auto& entry : std::filesystem::recursive_directory_iterator(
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

    TersusMetadataYaml loadTersusMetadataYaml(const std::filesystem::path& path) {
        TersusMetadataYaml out;
        std::ifstream in(lfs::core::native_fs::native_path(path));
        if (!in)
            return out;
        std::string line;
        std::string section;
        std::unordered_map<std::string, std::string> kv;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            const std::string trimmed = trimAscii(line);
            if (trimmed.empty() || trimmed[0] == '#')
                continue;
            const size_t indent = line.find_first_not_of(" \t");
            const size_t colon = trimmed.find(':');
            if (colon == std::string::npos)
                continue;
            const std::string key = trimAscii(std::string_view(trimmed).substr(0, colon));
            std::string val = trimAscii(std::string_view(trimmed).substr(colon + 1));
            if (val.size() >= 2 && ((val.front() == '"' && val.back() == '"') ||
                                    (val.front() == '\'' && val.back() == '\''))) {
                val = val.substr(1, val.size() - 2);
            }
            if (indent == 0) {
                if (val.empty()) {
                    section = key;
                } else {
                    section.clear();
                    kv[key] = val;
                }
            } else {
                kv[section.empty() ? key : (section + "." + key)] = val;
            }
        }
        auto get = [&](const char* k) -> std::string {
            const auto it = kv.find(k);
            return it != kv.end() ? it->second : std::string{};
        };
        out.start_time = get("project.start_time");
        out.end_time = get("project.end_time");
        out.duration = get("project.duration");
        out.size = get("project.size");
        out.rtk_fixed_ratio = get("project.rtk_fixed_ratio");
        const std::string img_str = get("project.image_num");
        if (!img_str.empty()) {
            try {
                out.image_num = std::stoi(img_str);
            } catch (...) {
            }
        }
        return out;
    }

    TersusOdometry loadTersusOdometry(const std::filesystem::path& csv_path,
                                      const uint64_t mcap_start_ns,
                                      const double at_rest_speed_mps,
                                      const double at_rest_min_s) {
        TersusOdometry out;
        std::ifstream in(lfs::core::native_fs::native_path(csv_path));
        if (!in)
            return out;

        const Eigen::Matrix3d R_DW = lidar::datasetFromWorldRotation();
        std::string line;
        out.samples.reserve(4096);
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#')
                continue;
            std::stringstream ss(line);
            std::string tok;
            std::array<double, 8> vals{};
            int col = 0;
            bool ok = true;
            while (col < 8 && std::getline(ss, tok, ',')) {
                try {
                    vals[size_t(col)] = std::stod(tok);
                } catch (...) {
                    ok = false;
                    break;
                }
                ++col;
            }
            if (!ok || col < 4)
                continue;
            TersusOdometrySample s;
            s.time_s = (vals[0] - static_cast<double>(mcap_start_ns)) * 1e-9;
            s.pos_world = Eigen::Vector3d(vals[1], vals[2], vals[3]);
            if (!std::isfinite(s.time_s) || !s.pos_world.allFinite())
                continue;
            s.pos_dataset = R_DW * s.pos_world;
            if (col >= 8) {
                const double qx = vals[4], qy = vals[5], qz = vals[6], qw = vals[7];
                const double siny_cosp = 2.0 * (qw * qz + qx * qy);
                const double cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
                s.yaw_rad = std::atan2(siny_cosp, cosy_cosp);
            }
            out.samples.push_back(s);
        }

        const size_t n = out.samples.size();
        if (n < 2)
            return out;

        double path_len = 0.0;
        for (size_t i = 1; i < n; ++i)
            path_len += (out.samples[i].pos_world - out.samples[i - 1].pos_world).norm();
        out.path_length_m = path_len;

        constexpr size_t kHalfWin = 5;
        for (size_t i = 0; i < n; ++i) {
            const size_t a = i > kHalfWin ? (i - kHalfWin) : 0;
            const size_t b = std::min(n - 1, i + kHalfWin);
            const double dt = std::max(1e-6, out.samples[b].time_s - out.samples[a].time_s);
            out.samples[i].speed_mps = (out.samples[b].pos_world - out.samples[a].pos_world).norm() / dt;
        }

        std::optional<size_t> rest_start;
        for (size_t i = 0; i < n; ++i) {
            const bool is_rest = out.samples[i].speed_mps < at_rest_speed_mps;
            if (is_rest && !rest_start)
                rest_start = i;
            if (rest_start && (!is_rest || i + 1 == n)) {
                const double t0 = out.samples[*rest_start].time_s;
                const double t1 = out.samples[i].time_s;
                if (t1 - t0 >= at_rest_min_s)
                    out.at_rest_spans.emplace_back(t0, t1);
                rest_start.reset();
            }
        }
        return out;
    }

    BinaryPcdCloud loadBinaryPcd(const std::filesystem::path& path, int keep_every) {
        keep_every = std::max(1, keep_every);
        std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary);
        if (!in)
            throw std::runtime_error("Cannot open PCD file: " + core::path_to_utf8(path));

        std::unordered_map<std::string, std::string> header;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            const std::string trimmed = trimAscii(line);
            if (trimmed.empty() || trimmed[0] == '#')
                continue;
            const size_t sp = trimmed.find_first_of(" \t");
            std::string key = sp == std::string::npos ? trimmed : trimmed.substr(0, sp);
            std::string val = sp == std::string::npos ? std::string{} : trimAscii(std::string_view(trimmed).substr(sp + 1));
            std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return char(std::toupper(c)); });
            header[key] = val;
            if (key == "DATA")
                break;
        }

        if (header["DATA"] != "binary")
            throw std::runtime_error("Unsupported PCD DATA mode: " + header["DATA"]);

        std::vector<std::string> fields;
        {
            std::stringstream fs(header["FIELDS"]);
            std::string f;
            while (fs >> f)
                fields.push_back(f);
        }
        int idx_x = -1, idx_y = -1, idx_z = -1, idx_rgb = -1;
        for (size_t i = 0; i < fields.size(); ++i) {
            if (fields[i] == "x")
                idx_x = int(i);
            else if (fields[i] == "y")
                idx_y = int(i);
            else if (fields[i] == "z")
                idx_z = int(i);
            else if (fields[i] == "rgb" || fields[i] == "rgba")
                idx_rgb = int(i);
        }
        if (idx_x < 0 || idx_y < 0 || idx_z < 0)
            throw std::runtime_error("PCD missing x/y/z fields: " + header["FIELDS"]);

        std::vector<size_t> field_sizes;
        {
            std::stringstream ss(header["SIZE"]);
            size_t sz = 0;
            while (ss >> sz)
                field_sizes.push_back(sz);
        }
        if (field_sizes.size() != fields.size())
            throw std::runtime_error("PCD SIZE field count mismatch");

        std::vector<size_t> field_offsets(fields.size(), 0);
        size_t stride = 0;
        for (size_t i = 0; i < fields.size(); ++i) {
            field_offsets[i] = stride;
            stride += field_sizes[i];
        }
        if (field_sizes[size_t(idx_x)] != 4 || field_sizes[size_t(idx_y)] != 4 || field_sizes[size_t(idx_z)] != 4)
            throw std::runtime_error("PCD x/y/z must be 4-byte float32");

        size_t point_count = 0;
        if (!header["POINTS"].empty()) {
            point_count = std::stoull(header["POINTS"]);
        } else if (!header["WIDTH"].empty()) {
            const size_t w = std::stoull(header["WIDTH"]);
            const size_t h = header["HEIGHT"].empty() ? 1 : std::stoull(header["HEIGHT"]);
            point_count = w * h;
        }
        constexpr size_t kMaxPoints = 100'000'000ULL;
        if (point_count == 0 || point_count > kMaxPoints)
            throw std::runtime_error("Invalid PCD point count");

        std::vector<uint8_t> raw(point_count * stride);
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        const size_t bytes_read = static_cast<size_t>(in.gcount());
        const size_t avail_pts = bytes_read / stride;

        const size_t est = (avail_pts + size_t(keep_every) - 1) / size_t(keep_every);
        std::vector<float> xyz;
        std::vector<uint8_t> rgb;
        xyz.reserve(est * 3);
        rgb.reserve(est * 3);

        const Eigen::Matrix3f R_dw = lidar::datasetFromWorldRotation().cast<float>();
        const size_t ox = field_offsets[size_t(idx_x)];
        const size_t oy = field_offsets[size_t(idx_y)];
        const size_t oz = field_offsets[size_t(idx_z)];
        const bool has_rgb = idx_rgb >= 0 && field_sizes[size_t(idx_rgb)] == 4;
        const size_t orgb = has_rgb ? field_offsets[size_t(idx_rgb)] : 0;

        for (size_t i = 0; i < avail_pts; i += size_t(keep_every)) {
            const uint8_t* p = raw.data() + i * stride;
            float x = 0, y = 0, z = 0;
            std::memcpy(&x, p + ox, 4);
            std::memcpy(&y, p + oy, 4);
            std::memcpy(&z, p + oz, 4);
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                continue;
            const Eigen::Vector3f d = R_dw * Eigen::Vector3f(x, y, z);
            xyz.push_back(d.x());
            xyz.push_back(d.y());
            xyz.push_back(d.z());
            if (has_rgb) {
                uint32_t packed = 0;
                std::memcpy(&packed, p + orgb, 4);
                rgb.push_back(static_cast<uint8_t>((packed >> 16) & 0xFFu));
                rgb.push_back(static_cast<uint8_t>((packed >> 8) & 0xFFu));
                rgb.push_back(static_cast<uint8_t>(packed & 0xFFu));
            } else {
                rgb.push_back(180);
                rgb.push_back(180);
                rgb.push_back(180);
            }
        }

        const size_t kept = xyz.size() / 3;
        BinaryPcdCloud result;
        result.total_points_in_file = avail_pts;
        result.positions = core::Tensor::empty({kept, 3}, core::Device::CPU, core::DataType::Float32);
        result.colors = core::Tensor::empty({kept, 3}, core::Device::CPU, core::DataType::UInt8);
        if (kept > 0) {
            std::memcpy(result.positions.ptr<float>(), xyz.data(), xyz.size() * sizeof(float));
            std::memcpy(result.colors.ptr<uint8_t>(), rgb.data(), rgb.size());
        }
        return result;
    }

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
            const auto pcd_p = cap.root_dir / "Preview.pcd";
            if (lfs::core::native_fs::is_regular_file(pcd_p, ec))
                cap.preview_cloud_path = pcd_p;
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

        if (ch_imu)
            requireRos1Encoding(summary, *ch_imu, "IMU");
        if (ch_lidar)
            requireRos1Encoding(summary, *ch_lidar, "LiDAR");

        const uint64_t imu_count = ch_imu ? summary.channelMessageCount(*ch_imu) : 0;
        const uint64_t lidar_count = ch_lidar ? summary.channelMessageCount(*ch_lidar) : 0;
        const bool has_stats = !summary.channel_message_counts.empty();
        const bool has_imu = ch_imu.has_value() && (!has_stats || imu_count > 0);
        const bool has_lidar = ch_lidar.has_value() && (!has_stats || lidar_count > 0);
        const bool ready = has_lidar && has_imu && !cap.cameras.empty();

        const TersusMetadataYaml yaml_meta =
            !cap.metadata_yaml_path.empty() ? loadTersusMetadataYaml(cap.metadata_yaml_path) : TersusMetadataYaml{};
        const TersusOdometry odom =
            !cap.odometry_path.empty() ? loadTersusOdometry(cap.odometry_path, summary.start_time_ns) : TersusOdometry{};
        json at_rest_json = json::array();
        for (const auto& [t0, t1] : odom.at_rest_spans)
            at_rest_json.push_back({t0, t1});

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
            {"folder_bytes", computeFolderBytes(cap.root_dir)},
            {"has_lidar", has_lidar},
            {"has_imu", has_imu},
            {"lidar_scans", lidar_count},
            {"imu_samples", imu_count},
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
