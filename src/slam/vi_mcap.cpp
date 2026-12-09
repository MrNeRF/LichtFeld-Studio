/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "vi_mcap.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <nlohmann/json.hpp>
#include <tbb/parallel_invoke.h>
#include <tbb/task_arena.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>

namespace lfs::slam {
    namespace {

        // Minimal protobuf wire-format decoder for Foxglove messages.
        struct ProtoField {
            uint32_t field_number = 0;
            uint8_t wire_type = 0;
            uint64_t varint = 0;
            uint64_t fixed64 = 0;
            uint32_t fixed32 = 0;
            std::span<const uint8_t> bytes;
        };

        bool read_varint(std::span<const uint8_t> buf, size_t& pos, uint64_t& out) noexcept {
            out = 0;
            unsigned shift = 0;
            while (pos < buf.size() && shift < 64) {
                const uint8_t b = buf[pos++];
                out |= uint64_t(b & 0x7FU) << shift;
                if ((b & 0x80U) == 0)
                    return true;
                shift += 7;
            }
            return false;
        }

        bool next_proto_field(std::span<const uint8_t> buf, size_t& pos, ProtoField& out) noexcept {
            if (pos >= buf.size())
                return false;
            uint64_t key = 0;
            if (!read_varint(buf, pos, key))
                return false;
            out = ProtoField{};
            out.field_number = uint32_t(key >> 3);
            out.wire_type = uint8_t(key & 0x07U);
            switch (out.wire_type) {
            case 0:
                return read_varint(buf, pos, out.varint);
            case 1:
                if (pos + 8 > buf.size())
                    return false;
                std::memcpy(&out.fixed64, buf.data() + pos, 8);
                pos += 8;
                return true;
            case 2: {
                uint64_t len = 0;
                if (!read_varint(buf, pos, len) || len > buf.size() - pos)
                    return false;
                out.bytes = buf.subspan(pos, size_t(len));
                pos += size_t(len);
                return true;
            }
            case 5:
                if (pos + 4 > buf.size())
                    return false;
                std::memcpy(&out.fixed32, buf.data() + pos, 4);
                pos += 4;
                return true;
            default:
                return false;
            }
        }

        double bits_to_double(uint64_t bits) noexcept {
            double v = 0.0;
            std::memcpy(&v, &bits, sizeof(v));
            return v;
        }

        bool decode_proto_timestamp(std::span<const uint8_t> buf, uint64_t& ns_out) noexcept {
            int64_t sec = 0;
            int64_t nsec = 0;
            size_t pos = 0;
            ProtoField f;
            while (next_proto_field(buf, pos, f)) {
                if (f.field_number == 1 && f.wire_type == 0)
                    sec = int64_t(f.varint);
                else if (f.field_number == 2 && f.wire_type == 0)
                    nsec = int64_t(f.varint);
            }
            if (sec < 0 || nsec < 0)
                return false;
            ns_out = uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec);
            return true;
        }

        bool decode_proto_vec3(std::span<const uint8_t> buf, std::array<double, 3>& out) noexcept {
            out = {0.0, 0.0, 0.0};
            size_t pos = 0;
            ProtoField f;
            bool any = false;
            while (next_proto_field(buf, pos, f)) {
                if (f.wire_type == 1 && f.field_number >= 1 && f.field_number <= 3) {
                    out[f.field_number - 1] = bits_to_double(f.fixed64);
                    any = true;
                }
            }
            return any;
        }

        bool decode_proto_quat(std::span<const uint8_t> buf, std::array<double, 4>& out) noexcept {
            out = {0.0, 0.0, 0.0, 1.0};
            size_t pos = 0;
            ProtoField f;
            bool any = false;
            while (next_proto_field(buf, pos, f)) {
                if (f.wire_type == 1 && f.field_number >= 1 && f.field_number <= 4) {
                    out[f.field_number - 1] = bits_to_double(f.fixed64);
                    any = true;
                }
            }
            return any;
        }

        // foxglove.CompressedImage: 1=timestamp, 2=data, 3=format, 4=frame_id.
        bool decode_foxglove_compressed_image_proto(std::span<const uint8_t> payload,
                                                    uint64_t fallback_log_ns,
                                                    uint64_t& timestamp_ns_out,
                                                    std::span<const uint8_t>& image_bytes_out) noexcept {
            timestamp_ns_out = fallback_log_ns;
            image_bytes_out = {};
            size_t pos = 0;
            ProtoField f;
            while (next_proto_field(payload, pos, f)) {
                if (f.field_number == 1 && f.wire_type == 2) {
                    uint64_t ts = 0;
                    if (decode_proto_timestamp(f.bytes, ts) && ts > 0)
                        timestamp_ns_out = ts;
                } else if (f.field_number == 2 && f.wire_type == 2) {
                    image_bytes_out = f.bytes;
                }
            }
            return !image_bytes_out.empty();
        }

        // foxglove.CameraCalibration: 1=timestamp, 2=width(fixed32), 3=height(fixed32),
        // 4=distortion_model, 5=D, 6=K, 9=frame_id.
        bool decode_foxglove_camera_calibration_proto(std::span<const uint8_t> payload,
                                                      ViCameraCalibration& out) {
            std::vector<double> D;
            std::vector<double> K;
            size_t pos = 0;
            ProtoField f;
            while (next_proto_field(payload, pos, f)) {
                if (f.field_number == 2 && (f.wire_type == 5 || f.wire_type == 0)) {
                    out.width = int(f.wire_type == 5 ? f.fixed32 : f.varint);
                } else if (f.field_number == 3 && (f.wire_type == 5 || f.wire_type == 0)) {
                    out.height = int(f.wire_type == 5 ? f.fixed32 : f.varint);
                } else if (f.field_number == 4 && f.wire_type == 2) {
                    out.distortion_model.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
                } else if (f.field_number == 5) {
                    if (f.wire_type == 1) {
                        D.push_back(bits_to_double(f.fixed64));
                    } else if (f.wire_type == 2 && (f.bytes.size() % 8) == 0) {
                        for (size_t off = 0; off < f.bytes.size(); off += 8) {
                            uint64_t bits = 0;
                            std::memcpy(&bits, f.bytes.data() + off, 8);
                            D.push_back(bits_to_double(bits));
                        }
                    }
                } else if (f.field_number == 6) {
                    if (f.wire_type == 1) {
                        K.push_back(bits_to_double(f.fixed64));
                    } else if (f.wire_type == 2 && (f.bytes.size() % 8) == 0) {
                        for (size_t off = 0; off < f.bytes.size(); off += 8) {
                            uint64_t bits = 0;
                            std::memcpy(&bits, f.bytes.data() + off, 8);
                            K.push_back(bits_to_double(bits));
                        }
                    }
                }
            }
            if (out.width <= 0 || out.height <= 0 || K.size() < 9 ||
                !std::isfinite(K[0]) || !std::isfinite(K[4]) || !std::isfinite(K[2]) || !std::isfinite(K[5]) ||
                !(K[0] > 0.0) || !(K[4] > 0.0))
                return false;
            out.fx = K[0];
            out.fy = K[4];
            out.cx = K[2];
            out.cy = K[5];
            out.k = {0.0, 0.0, 0.0, 0.0};
            for (size_t i = 0; i < std::min<size_t>(4, D.size()); ++i) {
                if (!std::isfinite(D[i]))
                    return false;
                out.k[i] = D[i];
            }
            out.has_intrinsics = true;
            return true;
        }

        struct DecodedFrameTransform {
            std::string parent_frame;
            std::string child_frame;
            std::array<double, 3> translation{};
            std::array<double, 4> quat_xyzw{0.0, 0.0, 0.0, 1.0};
        };

        // foxglove.FrameTransform: 2=parent_frame_id, 3=child_frame_id, 4=translation, 5=rotation.
        bool decode_foxglove_frame_transform_proto(std::span<const uint8_t> payload,
                                                   DecodedFrameTransform& out) {
            size_t pos = 0;
            ProtoField f;
            bool has_t = false, has_q = false;
            while (next_proto_field(payload, pos, f)) {
                if (f.field_number == 2 && f.wire_type == 2)
                    out.parent_frame.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
                else if (f.field_number == 3 && f.wire_type == 2)
                    out.child_frame.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
                else if (f.field_number == 4 && f.wire_type == 2)
                    has_t = decode_proto_vec3(f.bytes, out.translation);
                else if (f.field_number == 5 && f.wire_type == 2)
                    has_q = decode_proto_quat(f.bytes, out.quat_xyzw);
            }
            return !out.parent_frame.empty() && !out.child_frame.empty() && has_t && has_q;
        }

        // foxglove.PoseInFrame: 1=timestamp, 2=frame_id, 3=pose (1=position, 2=orientation).
        bool decode_foxglove_pose_in_frame_proto(std::span<const uint8_t> payload,
                                                 uint64_t fallback_log_ns,
                                                 ViPoseStamped& out) {
            out = ViPoseStamped{};
            out.timestamp_ns = fallback_log_ns;
            size_t pos = 0;
            ProtoField f;
            bool has_pose = false;
            while (next_proto_field(payload, pos, f)) {
                if (f.field_number == 1 && f.wire_type == 2) {
                    uint64_t t = 0;
                    if (decode_proto_timestamp(f.bytes, t) && t > 0)
                        out.timestamp_ns = t;
                } else if (f.field_number == 2 && f.wire_type == 2) {
                    out.frame_id.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
                } else if (f.field_number == 3 && f.wire_type == 2) {
                    size_t p2 = 0;
                    ProtoField f2;
                    bool ht = false, hq = false;
                    while (next_proto_field(f.bytes, p2, f2)) {
                        if (f2.field_number == 1 && f2.wire_type == 2)
                            ht = decode_proto_vec3(f2.bytes, out.position);
                        else if (f2.field_number == 2 && f2.wire_type == 2)
                            hq = decode_proto_quat(f2.bytes, out.quat_xyzw);
                    }
                    has_pose = ht && hq;
                }
            }
            return has_pose;
        }

        // Minimal ROS 2 CDR (little-endian, 4-byte encapsulation header) reader.
        struct CdrReader {
            std::span<const uint8_t> buf;
            size_t pos = 4;
            bool align(size_t a) noexcept {
                if (pos < 4)
                    return false;
                const size_t rem = (pos - 4) % a;
                if (rem != 0)
                    pos += (a - rem);
                return pos <= buf.size();
            }
            template <typename T>
            bool read(T& out) noexcept {
                if (!align(sizeof(T)) || pos + sizeof(T) > buf.size())
                    return false;
                std::memcpy(&out, buf.data() + pos, sizeof(T));
                pos += sizeof(T);
                return true;
            }
            bool read_string(std::string& out) noexcept {
                uint32_t len = 0;
                if (!read(len) || len > buf.size() - pos)
                    return false;
                const size_t slen = (len > 0 && buf[pos + len - 1] == 0) ? (len - 1) : len;
                out.assign(reinterpret_cast<const char*>(buf.data() + pos), slen);
                pos += len;
                return true;
            }
        };

        bool decode_ros2_compressed_image_cdr(std::span<const uint8_t> payload,
                                              uint64_t fallback_log_ns,
                                              uint64_t& timestamp_ns_out,
                                              std::span<const uint8_t>& image_bytes_out) noexcept {
            // Require standard ROS 2 CDR little-endian encapsulation header (0x00, 0x01).
            if (payload.size() < 24 || payload[0] != 0x00 || payload[1] != 0x01)
                return false;
            CdrReader r{payload, 4};
            int32_t sec = 0;
            uint32_t nsec = 0;
            std::string frame_id, format;
            uint32_t data_len = 0;
            if (!r.read(sec) || !r.read(nsec) || !r.read_string(frame_id) ||
                !r.read_string(format) || !r.read(data_len))
                return false;
            if (data_len == 0 || data_len > payload.size() - r.pos)
                return false;
            timestamp_ns_out = (sec > 0 || (sec == 0 && nsec > 0))
                                   ? (uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec))
                                   : fallback_log_ns;
            image_bytes_out = payload.subspan(r.pos, data_len);
            return true;
        }

        bool decode_ros2_imu_cdr(std::span<const uint8_t> payload, uint64_t fallback_log_ns,
                                 ViImuSample& out) noexcept {
            // Require standard ROS 2 CDR little-endian encapsulation header (0x00, 0x01).
            if (payload.size() < 120 || payload[0] != 0x00 || payload[1] != 0x01)
                return false;
            CdrReader r{payload, 4};
            int32_t sec = 0;
            uint32_t nsec = 0;
            std::string frame_id;
            if (!r.read(sec) || !r.read(nsec) || !r.read_string(frame_id))
                return false;
            double skip = 0.0;
            for (int i = 0; i < 13; ++i)
                if (!r.read(skip))
                    return false;
            for (int i = 0; i < 3; ++i)
                if (!r.read(out.gyro_radps[i]))
                    return false;
            for (int i = 0; i < 9; ++i)
                if (!r.read(skip))
                    return false;
            for (int i = 0; i < 3; ++i)
                if (!r.read(out.accel_mps2[i]))
                    return false;
            out.timestamp_ns = (sec > 0 || (sec == 0 && nsec > 0))
                                   ? (uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec))
                                   : fallback_log_ns;
            return std::isfinite(out.gyro_radps[0]) && std::isfinite(out.gyro_radps[1]) &&
                   std::isfinite(out.gyro_radps[2]) && std::isfinite(out.accel_mps2[0]) &&
                   std::isfinite(out.accel_mps2[1]) && std::isfinite(out.accel_mps2[2]);
        }

        bool decode_json_imu(std::span<const uint8_t> payload, uint64_t log_ns, ViImuSample& out) noexcept {
            const auto j = nlohmann::json::parse(payload.begin(), payload.end(), nullptr, false);
            if (j.is_discarded() || !j.is_object())
                return false;
            if (!j.contains("accel_x") || !j.contains("gyro_x"))
                return false;
            out.timestamp_ns = log_ns;
            out.accel_mps2 = {
                j.value("accel_x", 0.0),
                j.value("accel_y", 0.0),
                j.value("accel_z", 0.0),
            };
            out.gyro_radps = {
                j.value("gyro_x", 0.0),
                j.value("gyro_y", 0.0),
                j.value("gyro_z", 0.0),
            };
            return std::isfinite(out.accel_mps2[0]) && std::isfinite(out.accel_mps2[1]) &&
                   std::isfinite(out.accel_mps2[2]) && std::isfinite(out.gyro_radps[0]) &&
                   std::isfinite(out.gyro_radps[1]) && std::isfinite(out.gyro_radps[2]);
        }

        struct ViChannelLayout {
            bool valid = false;
            std::array<uint16_t, 2> cam_ids{0, 0};
            std::array<bool, 2> cam_foxglove{true, true};
            uint16_t imu_id = 0;
            bool imu_json = false;
            std::optional<uint16_t> calib0_id;
            std::optional<uint16_t> calib1_id;
            std::optional<uint16_t> tf_id;
            std::optional<uint16_t> floorplan_pose_id;
        };

        ViChannelLayout detect_vi_channels(const io::McapSummary& summary) {
            ViChannelLayout out;
            // Reject LiDAR point-cloud MCAPs (handled by the LiDAR-Inertial SLAM pipeline).
            if (summary.findChannelBySchemaSuffix("CustomMsg") ||
                summary.findChannelBySchemaSuffix("PointCloud2") ||
                summary.findChannelBySchemaSuffix("PointCloud")) {
                return out;
            }
            const auto fg0 = summary.findChannelByTopic("/cam0");
            const auto fg1 = summary.findChannelByTopic("/cam1");
            const auto r0 = summary.findChannelByTopic("/cam0/image_raw/compressed");
            const auto r1 = summary.findChannelByTopic("/cam1/image_raw/compressed");
            if (fg0 && fg1) {
                out.cam_ids = {*fg0, *fg1};
                out.cam_foxglove = {true, true};
            } else if (r0 && r1) {
                out.cam_ids = {*r0, *r1};
                out.cam_foxglove = {false, false};
            } else {
                return out;
            }

            if (const auto imu_plot = summary.findChannelByTopic("/imu.plot")) {
                out.imu_id = *imu_plot;
                out.imu_json = true;
            } else if (const auto imu_ros = summary.findChannelByTopic("/imu/data_raw")) {
                out.imu_id = *imu_ros;
                out.imu_json = false;
            } else if (const auto imu_alt = summary.findChannelByTopic("/imu")) {
                out.imu_id = *imu_alt;
                out.imu_json = (summary.channels.at(*imu_alt).message_encoding == "json");
            } else {
                return out;
            }

            out.calib0_id = summary.findChannelByTopic("/cam0-calibration");
            out.calib1_id = summary.findChannelByTopic("/cam1-calibration");
            out.tf_id = summary.findChannelByTopic("/tf");
            out.floorplan_pose_id = summary.findChannelByTopic("/floorplan-pose");
            out.valid = true;
            return out;
        }

        std::array<double, 9> eigen_to_row_major(const Eigen::Matrix3d& m) noexcept {
            std::array<double, 9> a{};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    a[size_t(3 * r + c)] = m(r, c);
            return a;
        }

        core::Tensor resize_rgb_bilinear(const uint8_t* src, int sw, int sh, int dw, int dh) {
            auto out = core::Tensor::empty({size_t(dh), size_t(dw), 3}, core::Device::CPU, core::DataType::UInt8);
            uint8_t* dst = out.ptr<uint8_t>();
            if (sw == dw && sh == dh) {
                std::memcpy(dst, src, size_t(sw) * size_t(sh) * 3);
                return out;
            }
            const float sx = float(sw) / float(dw);
            const float sy = float(sh) / float(dh);
            for (int y = 0; y < dh; ++y) {
                const float fy = std::clamp((float(y) + 0.5f) * sy - 0.5f, 0.0f, float(sh - 1));
                const int y0 = int(fy);
                const int y1 = std::min(y0 + 1, sh - 1);
                const float wy = fy - float(y0);
                const uint8_t* row0 = src + size_t(y0) * size_t(sw) * 3;
                const uint8_t* row1 = src + size_t(y1) * size_t(sw) * 3;
                uint8_t* drow = dst + size_t(y) * size_t(dw) * 3;
                for (int x = 0; x < dw; ++x) {
                    const float fx = std::clamp((float(x) + 0.5f) * sx - 0.5f, 0.0f, float(sw - 1));
                    const int x0 = int(fx);
                    const int x1 = std::min(x0 + 1, sw - 1);
                    const float wx = fx - float(x0);
                    const float w00 = (1.0f - wx) * (1.0f - wy);
                    const float w10 = wx * (1.0f - wy);
                    const float w01 = (1.0f - wx) * wy;
                    const float w11 = wx * wy;
                    const uint8_t* p00 = row0 + size_t(x0) * 3;
                    const uint8_t* p10 = row0 + size_t(x1) * 3;
                    const uint8_t* p01 = row1 + size_t(x0) * 3;
                    const uint8_t* p11 = row1 + size_t(x1) * 3;
                    for (int c = 0; c < 3; ++c) {
                        const float v = w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
                        drow[size_t(x) * 3 + c] = static_cast<uint8_t>(std::clamp(int(v + 0.5f), 0, 255));
                    }
                }
            }
            return out;
        }

    } // namespace

    bool isViMcapCapture(const std::filesystem::path& path) noexcept {
        try {
            std::error_code ec;
            if (!core::native_fs::is_regular_file(path, ec) || !io::isMcapFile(path))
                return false;
            const auto summary = io::readMcapSummary(path);
            return detect_vi_channels(summary).valid;
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): noexcept format probe returns false on malformed or unreadable MCAP
            return false;
        }
    }

    RecordingMetadata readViMcapMetadata(const std::filesystem::path& path,
                                         const CameraVendor vendor,
                                         const std::stop_token stop) {
        auto vi = std::make_shared<ViMcapMetadata>();
        vi->path = path;
        vi->summary = io::readMcapSummary(path);
        const auto layout = detect_vi_channels(vi->summary);
        if (!layout.valid)
            throw std::runtime_error("MCAP file is not a supported dual-camera visual-inertial recording");
        vi->cam_is_foxglove = layout.cam_foxglove;

        // Build fast random-access channel indices for both cameras (reads MessageIndex records only).
        for (size_t lens = 0; lens < 2; ++lens)
            vi->cam_indices[lens] = io::buildMcapChannelIndex(path, vi->summary, layout.cam_ids[lens]);
        if (vi->cam_indices[0].entries.size() < 2 || vi->cam_indices[1].entries.size() < 2)
            throw std::runtime_error("Visual-inertial MCAP contains fewer than 2 frames per camera");

        // Stream calibration, TF, IMU, and optional floorplan initial pose in one pass.
        // Note: ground-truth channels are intentionally never subscribed.
        std::vector<uint16_t> wanted;
        wanted.push_back(layout.imu_id);
        if (layout.calib0_id)
            wanted.push_back(*layout.calib0_id);
        if (layout.calib1_id)
            wanted.push_back(*layout.calib1_id);
        if (layout.tf_id)
            wanted.push_back(*layout.tf_id);
        if (layout.floorplan_pose_id)
            wanted.push_back(*layout.floorplan_pose_id);

        vi->imu.reserve(size_t(vi->summary.channelMessageCount(layout.imu_id)) + 16);
        std::array<bool, 2> tf_from_imu_parent{false, false};
        io::streamMcapMessages(
            path, vi->summary, wanted,
            [&](const io::McapMessageView& msg) -> bool {
                if (stop.stop_requested())
                    return false;
                if (msg.channel_id == layout.imu_id) {
                    ViImuSample sample;
                    const bool ok = layout.imu_json
                                        ? decode_json_imu(msg.data, msg.log_time_ns, sample)
                                        : decode_ros2_imu_cdr(msg.data, msg.log_time_ns, sample);
                    if (ok)
                        vi->imu.push_back(sample);
                } else if (layout.calib0_id && msg.channel_id == *layout.calib0_id && !vi->cameras[0].has_intrinsics) {
                    decode_foxglove_camera_calibration_proto(msg.data, vi->cameras[0]);
                } else if (layout.calib1_id && msg.channel_id == *layout.calib1_id && !vi->cameras[1].has_intrinsics) {
                    decode_foxglove_camera_calibration_proto(msg.data, vi->cameras[1]);
                } else if (layout.tf_id && msg.channel_id == *layout.tf_id) {
                    DecodedFrameTransform tf;
                    if (decode_foxglove_frame_transform_proto(msg.data, tf)) {
                        const Eigen::Quaterniond q_p_c(tf.quat_xyzw[3], tf.quat_xyzw[0], tf.quat_xyzw[1], tf.quat_xyzw[2]);
                        const Eigen::Vector3d t_p_c(tf.translation[0], tf.translation[1], tf.translation[2]);
                        if (q_p_c.coeffs().allFinite() && q_p_c.squaredNorm() > 1e-12 && t_p_c.allFinite()) {
                            const Eigen::Matrix3d R_p_c = q_p_c.normalized().toRotationMatrix();
                            const Eigen::Matrix3d R_c_p = R_p_c.transpose();
                            const Eigen::Vector3d t_c_p = -R_c_p * t_p_c;
                            int lens = -1;
                            if (tf.child_frame == "cam0")
                                lens = 0;
                            else if (tf.child_frame == "cam1")
                                lens = 1;
                            if (lens >= 0) {
                                std::string parent_lower = tf.parent_frame;
                                std::transform(parent_lower.begin(), parent_lower.end(), parent_lower.begin(),
                                               [](unsigned char ch) { return char(std::tolower(ch)); });
                                const bool is_imu_parent = (parent_lower.find("imu") != std::string::npos);
                                if (is_imu_parent || !tf_from_imu_parent[size_t(lens)]) {
                                    vi->cameras[size_t(lens)].R_cam_imu = eigen_to_row_major(R_c_p);
                                    vi->cameras[size_t(lens)].t_cam_imu = {t_c_p.x(), t_c_p.y(), t_c_p.z()};
                                    vi->cameras[size_t(lens)].has_extrinsics = true;
                                    if (is_imu_parent)
                                        tf_from_imu_parent[size_t(lens)] = true;
                                }
                            }
                        }
                    }
                } else if (layout.floorplan_pose_id && msg.channel_id == *layout.floorplan_pose_id &&
                           !vi->floorplan_init_pose.has_value()) {
                    ViPoseStamped pose;
                    if (decode_foxglove_pose_in_frame_proto(msg.data, msg.log_time_ns, pose))
                        vi->floorplan_init_pose = pose;
                }
                return true;
            },
            stop);

        if (stop.stop_requested())
            throw std::runtime_error("Visual-inertial MCAP inspection cancelled");

        std::sort(vi->imu.begin(), vi->imu.end(),
                  [](const ViImuSample& a, const ViImuSample& b) { return a.timestamp_ns < b.timestamp_ns; });
        vi->imu.erase(std::unique(vi->imu.begin(), vi->imu.end(),
                                  [](const ViImuSample& a, const ViImuSample& b) {
                                      return a.timestamp_ns == b.timestamp_ns;
                                  }),
                      vi->imu.end());

        // Pair cam0 and cam1 frames by nearest timestamp (<= 15 ms tolerance) and record all cam0 timestamps.
        const auto& e0 = vi->cam_indices[0].entries;
        const auto& e1 = vi->cam_indices[1].entries;
        vi->all_cam0_timestamps_ns.reserve(e0.size());
        for (const auto& entry : e0)
            vi->all_cam0_timestamps_ns.push_back(entry.log_time_ns);
        vi->start_time_ns = e0.front().log_time_ns;

        // Probe first frame dimensions if camera calibration messages were absent.
        if (!vi->cameras[0].has_intrinsics || !vi->cameras[1].has_intrinsics) {
            io::McapRandomReader probe_reader(path, vi->summary);
            for (size_t lens = 0; lens < 2; ++lens) {
                if (vi->cameras[lens].width > 0 && vi->cameras[lens].height > 0)
                    continue;
                std::vector<uint8_t> payload;
                if (probe_reader.readMessagePayload(vi->cam_indices[lens].entries.front(), payload)) {
                    uint64_t ts = 0;
                    std::span<const uint8_t> jpeg;
                    const bool ok = vi->cam_is_foxglove[lens]
                                        ? decode_foxglove_compressed_image_proto(payload, 0, ts, jpeg)
                                        : decode_ros2_compressed_image_cdr(payload, 0, ts, jpeg);
                    if (ok) {
                        try {
                            auto [px, w, h, ch] = core::load_image_from_memory(jpeg.data(), jpeg.size());
                            if (px) {
                                if (w > 0 && h > 0) {
                                    vi->cameras[lens].width = w;
                                    vi->cameras[lens].height = h;
                                }
                                core::free_image(px);
                            }
                        } catch (const std::exception& e) {
                            LOG_WARN("Failed to probe VI-MCAP cam{} frame dimensions: {}", lens, e.what());
                        }
                    }
                }
            }
        }

        constexpr uint64_t kMaxPairSkewNs = 15'000'000ULL;
        vi->pairs.reserve(e0.size());
        size_t j = 0;
        for (size_t i = 0; i < e0.size(); ++i) {
            const uint64_t t0 = e0[i].log_time_ns;
            while (j + 1 < e1.size() && e1[j + 1].log_time_ns <= t0)
                ++j;
            size_t best_j = j;
            auto abs_diff = [](uint64_t a, uint64_t b) { return a >= b ? (a - b) : (b - a); };
            uint64_t best_d = abs_diff(e1[j].log_time_ns, t0);
            if (j + 1 < e1.size()) {
                const uint64_t d1 = abs_diff(e1[j + 1].log_time_ns, t0);
                if (d1 < best_d) {
                    best_d = d1;
                    best_j = j + 1;
                }
            }
            if (best_d <= kMaxPairSkewNs) {
                ViMcapFramePair pair;
                pair.pair_index = vi->pairs.size();
                pair.cam0_ts_ns = t0;
                pair.cam1_ts_ns = e1[best_j].log_time_ns;
                pair.cam0_entry_idx = i;
                pair.cam1_entry_idx = best_j;
                pair.timestamp_s = t0 >= vi->start_time_ns ? double(t0 - vi->start_time_ns) * 1e-9 : 0.0;
                vi->pairs.push_back(pair);
            }
        }
        if (vi->pairs.size() < 2)
            throw std::runtime_error("Visual-inertial MCAP has fewer than 2 synchronized dual-camera pairs");

        vi->duration_seconds = vi->pairs.back().timestamp_s;
        if (vi->duration_seconds > 1e-3)
            vi->native_fps = std::clamp(double(vi->pairs.size() - 1) / vi->duration_seconds, 1.0, 120.0);

        LOG_INFO("VI-MCAP metadata: {} pairs ({:.2f}s @ {:.2f} fps), {} IMU samples, calib=[{},{}], tf=[{},{}], fp_init={}",
                 vi->pairs.size(), vi->duration_seconds, vi->native_fps, vi->imu.size(),
                 vi->cameras[0].has_intrinsics, vi->cameras[1].has_intrinsics,
                 vi->cameras[0].has_extrinsics, vi->cameras[1].has_extrinsics,
                 vi->floorplan_init_pose.has_value());

        RecordingMetadata result;
        result.source = path;
        result.detected_vendor = vendor;
        result.vi_mcap = vi;
        const int fps_num = std::max(1, int(std::llround(vi->native_fps * 1000.0)));
        result.report = {
            {"requested_vendor", cameraVendorName(vendor)},
            {"vendor", "vi_mcap"},
            {"product", "Dual-Fisheye Visual-Inertial MCAP"},
            {"input_kind", "vi_rig_mcap"},
            {"frame_count", vi->pairs.size()},
            {"imu_samples", vi->imu.size()},
            {"video_tracks", nlohmann::json::array()},
            {"auxiliary_video_tracks", nlohmann::json::array()},
            {"calibration_profiles", (vi->cameras[0].has_intrinsics && vi->cameras[1].has_intrinsics) ? 2 : 0},
            {"tracking_calibration_ready", vi->cameras[0].has_intrinsics && vi->cameras[1].has_intrinsics},
            {"self_calibration_supported", !(vi->cameras[0].has_intrinsics && vi->cameras[1].has_intrinsics &&
                                             vi->cameras[0].has_extrinsics && vi->cameras[1].has_extrinsics)},
            {"rig_extrinsics_validated", vi->cameras[0].has_extrinsics && vi->cameras[1].has_extrinsics},
            {"status", "Synchronized dual-fisheye visual-inertial MCAP ready."},
        };
        for (size_t lens = 0; lens < 2; ++lens) {
            result.report["video_tracks"].push_back({
                {"stream_index", int(lens)},
                {"name", lens == 0 ? "cam0" : "cam1"},
                {"width", vi->cameras[lens].width},
                {"height", vi->cameras[lens].height},
                {"frame_count", vi->pairs.size()},
                {"time_base", {1, 1000000000}},
                {"average_frame_rate", {fps_num, 1000}},
                {"duration_seconds", vi->duration_seconds},
            });
        }
        return result;
    }

    void extractNativeViMcapFrames(
        const std::filesystem::path& source,
        const std::optional<int> video_stream_index,
        std::vector<NativeFrameRequest> requests,
        const std::function<void(uint64_t user_id, const core::Tensor& rgb_cpu)>& on_frame,
        const std::stop_token stop) {
        if (requests.empty())
            return;
        const auto summary = io::readMcapSummary(source);
        const auto layout = detect_vi_channels(summary);
        if (!layout.valid)
            throw std::runtime_error("Cannot extract native frames from non-VI MCAP file");
        const size_t lens = (video_stream_index && *video_stream_index == 1) ? 1 : 0;
        const auto index = io::buildMcapChannelIndex(source, summary, layout.cam_ids[lens]);
        if (index.entries.empty())
            return;
        const uint64_t start_ns = index.entries.front().log_time_ns;
        io::McapRandomReader reader(source, summary);

        // Sort requests by target timestamp so chunk LRU stays hot.
        std::sort(requests.begin(), requests.end(),
                  [](const NativeFrameRequest& a, const NativeFrameRequest& b) {
                      return a.timestamp < b.timestamp;
                  });
        std::vector<uint8_t> payload;
        for (const auto& req : requests) {
            if (stop.stop_requested())
                break;
            uint64_t target_ns = start_ns + uint64_t(std::max(0.0, req.timestamp) * 1e9);
            if (req.source_pts != std::numeric_limits<int64_t>::min() && req.source_pts > 0)
                target_ns = uint64_t(req.source_pts);
            auto it = std::lower_bound(index.entries.begin(), index.entries.end(), target_ns,
                                       [](const io::McapMessageLocation& loc, uint64_t t) {
                                           return loc.log_time_ns < t;
                                       });
            size_t idx = (it == index.entries.end()) ? (index.entries.size() - 1)
                                                     : size_t(it - index.entries.begin());
            if (idx > 0 && it != index.entries.end()) {
                const uint64_t d_hi = index.entries[idx].log_time_ns - target_ns;
                const uint64_t d_lo = target_ns - index.entries[idx - 1].log_time_ns;
                if (d_lo < d_hi)
                    --idx;
            }
            if (!reader.readMessagePayload(index.entries[idx], payload))
                continue;
            uint64_t ts = 0;
            std::span<const uint8_t> jpeg;
            const bool ok = layout.cam_foxglove[lens]
                                ? decode_foxglove_compressed_image_proto(payload, index.entries[idx].log_time_ns, ts, jpeg)
                                : decode_ros2_compressed_image_cdr(payload, index.entries[idx].log_time_ns, ts, jpeg);
            if (!ok)
                continue;
            unsigned char* px = nullptr;
            int w = 0, h = 0, ch = 0;
            try {
                std::tie(px, w, h, ch) = core::load_image_from_memory(jpeg.data(), jpeg.size());
            } catch (const std::exception& e) {
                LOG_WARN("Skipping corrupt native VI-MCAP frame for request {}: {}", req.user_id, e.what());
                continue;
            }
            if (!px || w <= 0 || h <= 0) {
                if (px)
                    core::free_image(px);
                continue;
            }
            auto rgb = core::Tensor::empty({size_t(h), size_t(w), 3}, core::Device::CPU, core::DataType::UInt8);
            if (ch == 3) {
                std::memcpy(rgb.ptr<uint8_t>(), px, size_t(w) * size_t(h) * 3);
            } else {
                uint8_t* dst = rgb.ptr<uint8_t>();
                for (size_t i = 0; i < size_t(w) * size_t(h); ++i) {
                    dst[3 * i + 0] = px[i * size_t(ch) + 0];
                    dst[3 * i + 1] = px[i * size_t(ch) + (ch >= 3 ? 1 : 0)];
                    dst[3 * i + 2] = px[i * size_t(ch) + (ch >= 3 ? 2 : 0)];
                }
            }
            core::free_image(px);
            on_frame(req.user_id, rgb);
        }
    }

    struct ViMcapRigReader::Impl {
        std::shared_ptr<const ViMcapMetadata> meta;
        io::McapRandomReader reader;
        int processing_width = 1920;
        std::stop_token stop;
        size_t cursor = 0;
        tbb::task_arena pair_arena{2};
        std::array<uint64_t, 2> decoded_counts{0, 0};

        Impl(std::shared_ptr<const ViMcapMetadata> m, int proc_w, std::stop_token st)
            : meta(std::move(m)),
              reader(meta->path, meta->summary),
              processing_width(proc_w),
              stop(std::move(st)) {}
    };

    ViMcapRigReader::ViMcapRigReader(std::shared_ptr<const ViMcapMetadata> metadata,
                                     const int processing_width_per_camera,
                                     std::stop_token stop)
        : impl_(std::make_unique<Impl>(std::move(metadata), processing_width_per_camera, std::move(stop))) {}

    ViMcapRigReader::~ViMcapRigReader() = default;

    void ViMcapRigReader::seek(const double timestamp) {
        auto& d = *impl_;
        const auto it = std::lower_bound(d.meta->pairs.begin(), d.meta->pairs.end(), timestamp,
                                         [](const ViMcapFramePair& p, double t) { return p.timestamp_s < t; });
        d.cursor = size_t(it - d.meta->pairs.begin());
    }

    bool ViMcapRigReader::next(RigVideoFrame& output, const double minimum_timestamp) {
        auto& d = *impl_;
        while (true) {
            output = {};
            if (d.stop.stop_requested())
                return false;
            while (d.cursor < d.meta->pairs.size() && d.meta->pairs[d.cursor].timestamp_s < minimum_timestamp)
                ++d.cursor;
            if (d.cursor >= d.meta->pairs.size())
                return false;

            const auto& pair = d.meta->pairs[d.cursor++];
            const std::array<size_t, 2> entry_indices{pair.cam0_entry_idx, pair.cam1_entry_idx};
            const std::array<uint64_t, 2> pair_ts{pair.cam0_ts_ns, pair.cam1_ts_ns};

            std::array<bool, 2> ok{false, false};
            std::array<std::exception_ptr, 2> errs{};
            d.pair_arena.execute([&] {
                tbb::parallel_invoke(
                    [&] {
                        try {
                            const auto t0 = std::chrono::steady_clock::now();
                            std::vector<uint8_t> payload;
                            const auto& loc = d.meta->cam_indices[0].entries[entry_indices[0]];
                            if (!d.reader.readMessagePayload(loc, payload))
                                return;
                            uint64_t ts = 0;
                            std::span<const uint8_t> jpeg;
                            const bool parsed = d.meta->cam_is_foxglove[0]
                                                    ? decode_foxglove_compressed_image_proto(payload, loc.log_time_ns, ts, jpeg)
                                                    : decode_ros2_compressed_image_cdr(payload, loc.log_time_ns, ts, jpeg);
                            if (!parsed)
                                return;
                            unsigned char* px = nullptr;
                            int w = 0, h = 0, ch = 0;
                            try {
                                std::tie(px, w, h, ch) = core::load_image_from_memory(jpeg.data(), jpeg.size());
                            } catch (const std::exception& e) {
                                LOG_WARN("VI-MCAP cam0 image decode failed on pair {}: {}", pair.pair_index, e.what());
                                return;
                            }
                            if (!px || w <= 0 || h <= 0) {
                                if (px)
                                    core::free_image(px);
                                return;
                            }
                            const int out_w = (d.processing_width > 0 && d.processing_width < w) ? d.processing_width : w;
                            const int out_h = (out_w == w) ? h : std::max(2, (h * out_w) / w);
                            std::vector<uint8_t> rgb_tmp;
                            const uint8_t* rgb_src = px;
                            if (ch != 3) {
                                rgb_tmp.resize(size_t(w) * size_t(h) * 3);
                                for (size_t i = 0; i < size_t(w) * size_t(h); ++i) {
                                    rgb_tmp[3 * i + 0] = px[i * size_t(ch) + 0];
                                    rgb_tmp[3 * i + 1] = px[i * size_t(ch) + (ch >= 3 ? 1 : 0)];
                                    rgb_tmp[3 * i + 2] = px[i * size_t(ch) + (ch >= 3 ? 2 : 0)];
                                }
                                rgb_src = rgb_tmp.data();
                            }
                            auto& vf = output.cameras[0];
                            vf.rgb = resize_rgb_bilinear(rgb_src, w, h, out_w, out_h);
                            const int pw = std::min(640, out_w);
                            const int ph = std::max(2, (out_h * pw) / out_w);
                            vf.preview_rgb = resize_rgb_bilinear(rgb_src, w, h, pw, ph);
                            core::free_image(px);
                            vf.timestamp = pair.timestamp_s;
                            vf.source_pts = int64_t(pair_ts[0]);
                            vf.source_time_base_num = 1;
                            vf.source_time_base_den = 1000000000;
                            vf.source_image_width = w;
                            vf.source_image_height = h;
                            vf.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                            vf.counters.decoded_frames = ++d.decoded_counts[0];
                            vf.counters.cpu_frames = d.decoded_counts[0];
                            ok[0] = true;
                        } catch (...) {
                            // LFS-CENSUS-OK(empty-catch): capture worker exception to rethrow after tbb::parallel_invoke
                            errs[0] = std::current_exception();
                        }
                    },
                    [&] {
                        try {
                            const auto t0 = std::chrono::steady_clock::now();
                            std::vector<uint8_t> payload;
                            const auto& loc = d.meta->cam_indices[1].entries[entry_indices[1]];
                            if (!d.reader.readMessagePayload(loc, payload))
                                return;
                            uint64_t ts = 0;
                            std::span<const uint8_t> jpeg;
                            const bool parsed = d.meta->cam_is_foxglove[1]
                                                    ? decode_foxglove_compressed_image_proto(payload, loc.log_time_ns, ts, jpeg)
                                                    : decode_ros2_compressed_image_cdr(payload, loc.log_time_ns, ts, jpeg);
                            if (!parsed)
                                return;
                            unsigned char* px = nullptr;
                            int w = 0, h = 0, ch = 0;
                            try {
                                std::tie(px, w, h, ch) = core::load_image_from_memory(jpeg.data(), jpeg.size());
                            } catch (const std::exception& e) {
                                LOG_WARN("VI-MCAP cam1 image decode failed on pair {}: {}", pair.pair_index, e.what());
                                return;
                            }
                            if (!px || w <= 0 || h <= 0) {
                                if (px)
                                    core::free_image(px);
                                return;
                            }
                            const int out_w = (d.processing_width > 0 && d.processing_width < w) ? d.processing_width : w;
                            const int out_h = (out_w == w) ? h : std::max(2, (h * out_w) / w);
                            std::vector<uint8_t> rgb_tmp;
                            const uint8_t* rgb_src = px;
                            if (ch != 3) {
                                rgb_tmp.resize(size_t(w) * size_t(h) * 3);
                                for (size_t i = 0; i < size_t(w) * size_t(h); ++i) {
                                    rgb_tmp[3 * i + 0] = px[i * size_t(ch) + 0];
                                    rgb_tmp[3 * i + 1] = px[i * size_t(ch) + (ch >= 3 ? 1 : 0)];
                                    rgb_tmp[3 * i + 2] = px[i * size_t(ch) + (ch >= 3 ? 2 : 0)];
                                }
                                rgb_src = rgb_tmp.data();
                            }
                            auto& vf = output.cameras[1];
                            vf.rgb = resize_rgb_bilinear(rgb_src, w, h, out_w, out_h);
                            const int pw = std::min(640, out_w);
                            const int ph = std::max(2, (out_h * pw) / out_w);
                            vf.preview_rgb = resize_rgb_bilinear(rgb_src, w, h, pw, ph);
                            core::free_image(px);
                            vf.timestamp = pair.timestamp_s;
                            vf.source_pts = int64_t(pair_ts[1]);
                            vf.source_time_base_num = 1;
                            vf.source_time_base_den = 1000000000;
                            vf.source_image_width = w;
                            vf.source_image_height = h;
                            vf.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                            vf.counters.decoded_frames = ++d.decoded_counts[1];
                            vf.counters.cpu_frames = d.decoded_counts[1];
                            ok[1] = true;
                        } catch (...) {
                            // LFS-CENSUS-OK(empty-catch): capture worker exception to rethrow after tbb::parallel_invoke
                            errs[1] = std::current_exception();
                        }
                    });
            });
            if (errs[0])
                std::rethrow_exception(errs[0]);
            if (errs[1])
                std::rethrow_exception(errs[1]);
            if (!ok[0] || !ok[1]) {
                LOG_WARN("Skipping corrupt/unreadable VI-MCAP frame pair {} at t={:.3f}s", pair.pair_index, pair.timestamp_s);
                continue;
            }

            output.pair_index = pair.pair_index;
            output.timestamp = pair.timestamp_s;
            output.source_in_rig_clock_ns = {int64_t(pair_ts[0]), int64_t(pair_ts[1])};
            output.pair_skew_ns = int64_t(pair_ts[1]) - int64_t(pair_ts[0]);
            return true;
        }
    }

} // namespace lfs::slam
