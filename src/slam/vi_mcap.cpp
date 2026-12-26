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
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <queue>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace lfs::slam {
    namespace {

        constexpr int kMaxViFrameDim = 16384;
        constexpr uint64_t kMaxViFrameBytes = 256ULL * 1024ULL * 1024ULL;

        std::string to_lower_ascii(std::string s) {
            std::transform(s.begin(), s.end(), s.begin(),
                           [](unsigned char ch) { return char(std::tolower(ch)); });
            return s;
        }

        bool ends_with(std::string_view s, std::string_view suffix) noexcept {
            return s.size() >= suffix.size() &&
                   s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
        }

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

        bool populate_camera_calibration(ViCameraCalibration& out,
                                         const int width, const int height,
                                         const std::string& distortion_model,
                                         const std::string& frame_id,
                                         const std::vector<double>& D,
                                         const std::array<double, 9>& K,
                                         const bool allow_pinhole) {
            if (width <= 0 || height <= 0 || width > kMaxViFrameDim || height > kMaxViFrameDim ||
                !std::isfinite(K[0]) || !std::isfinite(K[4]) || !std::isfinite(K[2]) || !std::isfinite(K[5]) ||
                !(K[0] > 0.0) || !(K[4] > 0.0)) {
                return false;
            }
            const std::string dm_lower = to_lower_ascii(distortion_model);
            const bool is_equidistant =
                dm_lower.empty() || dm_lower == "equidistant" || dm_lower == "kannala_brandt" ||
                dm_lower == "fisheye" || dm_lower == "opencv_fisheye";
            const bool is_pinhole =
                dm_lower == "plumb_bob" || dm_lower == "radtan" || dm_lower == "rational_polynomial" ||
                dm_lower == "pinhole" || dm_lower == "none";
            if (!is_equidistant && !(allow_pinhole && is_pinhole)) {
                LOG_WARN("Unsupported VI camera distortion_model '{}'", distortion_model);
                return false;
            }
            out.width = width;
            out.height = height;
            out.fx = K[0];
            out.fy = K[4];
            out.cx = K[2];
            out.cy = K[5];
            out.distortion_model = distortion_model;
            out.frame_id = frame_id;
            out.is_fisheye = is_equidistant && !(allow_pinhole && is_pinhole);
            out.k = {0.0, 0.0, 0.0, 0.0};
            for (size_t i = 0; i < std::min<size_t>(4, D.size()); ++i) {
                if (!std::isfinite(D[i]))
                    return false;
                out.k[i] = D[i];
            }
            out.has_intrinsics = true;
            return true;
        }

        bool decode_foxglove_camera_calibration_proto(std::span<const uint8_t> payload,
                                                      ViCameraCalibration& out,
                                                      const bool allow_pinhole) {
            int width = 0, height = 0;
            std::string dist_model, frame_id;
            std::vector<double> D;
            std::vector<double> K;
            size_t pos = 0;
            ProtoField f;
            while (next_proto_field(payload, pos, f)) {
                if (f.field_number == 2 && (f.wire_type == 5 || f.wire_type == 0)) {
                    width = int(f.wire_type == 5 ? f.fixed32 : f.varint);
                } else if (f.field_number == 3 && (f.wire_type == 5 || f.wire_type == 0)) {
                    height = int(f.wire_type == 5 ? f.fixed32 : f.varint);
                } else if (f.field_number == 4 && f.wire_type == 2) {
                    dist_model.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
                } else if (f.field_number == 9 && f.wire_type == 2) {
                    frame_id.assign(reinterpret_cast<const char*>(f.bytes.data()), f.bytes.size());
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
            if (K.size() < 9)
                return false;
            std::array<double, 9> Karr{};
            std::copy_n(K.begin(), 9, Karr.begin());
            return populate_camera_calibration(out, width, height, dist_model, frame_id, D, Karr, allow_pinhole);
        }

        struct DecodedFrameTransform {
            std::string parent_frame;
            std::string child_frame;
            std::array<double, 3> translation{};
            std::array<double, 4> quat_xyzw{0.0, 0.0, 0.0, 1.0};
        };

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
                                 ViImuSample& out, std::string* frame_id_out = nullptr) noexcept {
            if (payload.size() < 120 || payload[0] != 0x00 || payload[1] != 0x01)
                return false;
            CdrReader r{payload, 4};
            int32_t sec = 0;
            uint32_t nsec = 0;
            std::string frame_id;
            if (!r.read(sec) || !r.read(nsec) || !r.read_string(frame_id))
                return false;
            if (frame_id_out && frame_id_out->empty() && !frame_id.empty())
                *frame_id_out = frame_id;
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
            auto read_num = [&](const nlohmann::json& obj, const char* key, double& val_out) -> bool {
                const auto it = obj.find(key);
                if (it == obj.end() || !it->is_number())
                    return false;
                val_out = it->get<double>();
                return std::isfinite(val_out);
            };
            double ax = 0.0, ay = 0.0, az = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
            if (!read_num(j, "accel_x", ax) || !read_num(j, "gyro_x", gx))
                return false;
            (void)read_num(j, "accel_y", ay);
            (void)read_num(j, "accel_z", az);
            (void)read_num(j, "gyro_y", gy);
            (void)read_num(j, "gyro_z", gz);

            uint64_t header_ns = 0;
            if (const auto it = j.find("timestamp_ns"); it != j.end() && it->is_number_unsigned()) {
                header_ns = it->get<uint64_t>();
            } else if (const auto it = j.find("timestamp"); it != j.end()) {
                if (it->is_object()) {
                    const auto sec_it = it->find("sec");
                    const auto nsec_it = it->find("nsec");
                    const int64_t sec =
                        (sec_it != it->end() && sec_it->is_number_integer()) ? sec_it->get<int64_t>() : 0;
                    const uint64_t nsec =
                        (nsec_it != it->end() && nsec_it->is_number_unsigned()) ? nsec_it->get<uint64_t>() : 0ULL;
                    if ((sec > 0 || (sec == 0 && nsec > 0)) && sec < 9'000'000'000LL && nsec < 1'000'000'000ULL)
                        header_ns = uint64_t(sec) * 1'000'000'000ULL + nsec;
                } else if (it->is_number_unsigned()) {
                    const uint64_t raw = it->get<uint64_t>();
                    if (raw >= 100'000'000'000'000'000ULL)
                        header_ns = raw;
                    else if (raw >= 100'000'000'000'000ULL)
                        header_ns = raw * 1'000ULL;
                    else if (raw >= 100'000'000'000ULL)
                        header_ns = raw * 1'000'000ULL;
                    else if (raw > 0 && raw < 9'000'000'000ULL)
                        header_ns = raw * 1'000'000'000ULL;
                } else if (it->is_number_float()) {
                    const double t_val = it->get<double>();
                    if (std::isfinite(t_val) && t_val > 0.0) {
                        if (t_val >= 1e17 && t_val < 1.8e19)
                            header_ns = static_cast<uint64_t>(t_val);
                        else if (t_val >= 1e14 && t_val < 1e17)
                            header_ns = static_cast<uint64_t>(std::llround(t_val * 1e3));
                        else if (t_val >= 1e11 && t_val < 1e14)
                            header_ns = static_cast<uint64_t>(std::llround(t_val * 1e6));
                        else if (t_val < 9e9)
                            header_ns = static_cast<uint64_t>(std::llround(t_val * 1e9));
                    }
                }
            }
            const uint64_t ts_diff = header_ns >= log_ns ? (header_ns - log_ns) : (log_ns - header_ns);
            out.timestamp_ns = (header_ns > 0 && ts_diff <= 5'000'000'000ULL) ? header_ns : log_ns;
            out.accel_mps2 = {ax, ay, az};
            out.gyro_radps = {gx, gy, gz};
            return std::isfinite(out.accel_mps2[0]) && std::isfinite(out.accel_mps2[1]) &&
                   std::isfinite(out.accel_mps2[2]) && std::isfinite(out.gyro_radps[0]) &&
                   std::isfinite(out.gyro_radps[1]) && std::isfinite(out.gyro_radps[2]);
        }

        core::Tensor convert_raw_image_to_rgb(const io::RosRawImage& raw) {
            if (raw.width == 0 || raw.height == 0 || raw.width > uint32_t(kMaxViFrameDim) ||
                raw.height > uint32_t(kMaxViFrameDim) ||
                uint64_t(raw.width) * uint64_t(raw.height) * 3ULL > kMaxViFrameBytes) {
                return {};
            }
            const std::string enc = to_lower_ascii(raw.encoding);
            const uint32_t w = raw.width;
            const uint32_t h = raw.height;
            const uint32_t min_bpp = (enc == "mono8" || enc == "8uc1")                     ? 1u
                                     : (enc == "rgb8" || enc == "bgr8" || enc == "8uc3")   ? 3u
                                     : (enc == "rgba8" || enc == "bgra8" || enc == "8uc4") ? 4u
                                                                                           : 0u;
            if (min_bpp == 0 || raw.step < w * min_bpp ||
                uint64_t(raw.step) * uint64_t(h) > raw.data.size()) {
                return {};
            }
            auto rgb = core::Tensor::empty({size_t(h), size_t(w), 3}, core::Device::CPU, core::DataType::UInt8);
            uint8_t* dst = rgb.ptr<uint8_t>();
            for (uint32_t y = 0; y < h; ++y) {
                const uint8_t* srow = raw.data.data() + size_t(y) * size_t(raw.step);
                uint8_t* drow = dst + size_t(y) * size_t(w) * 3;
                if (enc == "rgb8" || enc == "8uc3") {
                    std::memcpy(drow, srow, size_t(w) * 3);
                } else if (enc == "bgr8") {
                    for (uint32_t x = 0; x < w; ++x) {
                        drow[3 * x + 0] = srow[3 * x + 2];
                        drow[3 * x + 1] = srow[3 * x + 1];
                        drow[3 * x + 2] = srow[3 * x + 0];
                    }
                } else if (enc == "mono8" || enc == "8uc1") {
                    for (uint32_t x = 0; x < w; ++x) {
                        const uint8_t g = srow[x];
                        drow[3 * x + 0] = g;
                        drow[3 * x + 1] = g;
                        drow[3 * x + 2] = g;
                    }
                } else if (enc == "rgba8" || enc == "8uc4") {
                    for (uint32_t x = 0; x < w; ++x) {
                        drow[3 * x + 0] = srow[4 * x + 0];
                        drow[3 * x + 1] = srow[4 * x + 1];
                        drow[3 * x + 2] = srow[4 * x + 2];
                    }
                } else if (enc == "bgra8") {
                    for (uint32_t x = 0; x < w; ++x) {
                        drow[3 * x + 0] = srow[4 * x + 2];
                        drow[3 * x + 1] = srow[4 * x + 1];
                        drow[3 * x + 2] = srow[4 * x + 0];
                    }
                }
            }
            return rgb;
        }

        bool extract_image_header_ts(std::span<const uint8_t> payload,
                                     const ViImageEncoding encoding,
                                     const uint64_t fallback_log_ns,
                                     uint64_t& header_ts_out) noexcept {
            header_ts_out = fallback_log_ns;
            if (encoding == ViImageEncoding::FoxgloveProto) {
                std::span<const uint8_t> jpeg;
                return decode_foxglove_compressed_image_proto(payload, fallback_log_ns, header_ts_out, jpeg);
            }
            if (encoding == ViImageEncoding::Ros2CompressedCdr) {
                std::span<const uint8_t> jpeg;
                return decode_ros2_compressed_image_cdr(payload, fallback_log_ns, header_ts_out, jpeg);
            }
            if (encoding == ViImageEncoding::Ros1Compressed) {
                io::Ros1CompressedImage img;
                if (!io::decodeRos1CompressedImage(payload, false, img))
                    return false;
                if (img.timestamp_ns > 0)
                    header_ts_out = img.timestamp_ns;
                return true;
            }
            if (encoding == ViImageEncoding::Ros2RawCdr) {
                io::RosRawImage raw;
                if (!io::decodeRos2RawImageCdr(payload, fallback_log_ns, raw))
                    return false;
                header_ts_out = raw.timestamp_ns;
                return true;
            }
            if (encoding == ViImageEncoding::Ros1Raw) {
                io::RosRawImage raw;
                if (!io::decodeRos1RawImage(payload, fallback_log_ns, raw))
                    return false;
                header_ts_out = raw.timestamp_ns;
                return true;
            }
            return false;
        }

        bool decode_vi_image_to_rgb(std::span<const uint8_t> payload,
                                    const ViImageEncoding encoding,
                                    const uint64_t fallback_log_ns,
                                    uint64_t& header_ts_out,
                                    core::Tensor& rgb_out,
                                    int& w_out,
                                    int& h_out) {
            header_ts_out = fallback_log_ns;
            if (encoding == ViImageEncoding::Ros2RawCdr || encoding == ViImageEncoding::Ros1Raw) {
                io::RosRawImage raw;
                const bool ok = encoding == ViImageEncoding::Ros2RawCdr
                                    ? io::decodeRos2RawImageCdr(payload, fallback_log_ns, raw)
                                    : io::decodeRos1RawImage(payload, fallback_log_ns, raw);
                if (!ok)
                    return false;
                header_ts_out = raw.timestamp_ns;
                rgb_out = convert_raw_image_to_rgb(raw);
                if (!rgb_out.is_valid())
                    return false;
                w_out = int(raw.width);
                h_out = int(raw.height);
                return true;
            }

            std::span<const uint8_t> encoded;
            io::Ros1CompressedImage ros1_img;
            if (encoding == ViImageEncoding::FoxgloveProto) {
                if (!decode_foxglove_compressed_image_proto(payload, fallback_log_ns, header_ts_out, encoded))
                    return false;
            } else if (encoding == ViImageEncoding::Ros2CompressedCdr) {
                if (!decode_ros2_compressed_image_cdr(payload, fallback_log_ns, header_ts_out, encoded))
                    return false;
            } else if (encoding == ViImageEncoding::Ros1Compressed) {
                if (!io::decodeRos1CompressedImage(payload, false, ros1_img))
                    return false;
                header_ts_out = ros1_img.timestamp_ns > 0 ? ros1_img.timestamp_ns : fallback_log_ns;
                encoded = ros1_img.data;
            } else {
                return false;
            }

            unsigned char* px = nullptr;
            int w = 0, h = 0, ch = 0;
            try {
                std::tie(px, w, h, ch) = core::load_image_from_memory(encoded.data(), encoded.size());
            } catch (const std::exception& e) {
                LOG_WARN("VI image decode failed: {}", e.what());
                return false;
            }
            if (!px || w <= 0 || h <= 0 || w > kMaxViFrameDim || h > kMaxViFrameDim ||
                uint64_t(w) * uint64_t(h) * 3ULL > kMaxViFrameBytes) {
                if (px)
                    core::free_image(px);
                return false;
            }
            rgb_out = core::Tensor::empty({size_t(h), size_t(w), 3}, core::Device::CPU, core::DataType::UInt8);
            if (ch == 3) {
                std::memcpy(rgb_out.ptr<uint8_t>(), px, size_t(w) * size_t(h) * 3);
            } else {
                uint8_t* dst = rgb_out.ptr<uint8_t>();
                for (size_t i = 0, n = size_t(w) * size_t(h); i < n; ++i) {
                    dst[3 * i + 0] = px[i * size_t(ch) + 0];
                    dst[3 * i + 1] = px[i * size_t(ch) + (ch >= 3 ? 1 : 0)];
                    dst[3 * i + 2] = px[i * size_t(ch) + (ch >= 3 ? 2 : 0)];
                }
            }
            core::free_image(px);
            w_out = w;
            h_out = h;
            return true;
        }

        enum class CalibEncoding : uint8_t { FoxgloveProto = 0,
                                             Ros2Cdr = 1,
                                             Ros1 = 2 };
        enum class TfEncoding : uint8_t { FoxgloveProto = 0,
                                          Ros2Cdr = 1,
                                          Ros1 = 2 };
        enum class ImuEncoding : uint8_t { Json = 0,
                                           Ros2Cdr = 1,
                                           Ros1 = 2 };
        enum class OdomEncoding : uint8_t { Ros2Cdr = 0,
                                            Ros1 = 1 };

        struct ViChannelLayout {
            bool valid = false;
            size_t camera_count = 0; // 1 or 2
            std::array<uint32_t, 2> cam_ids{0, 0};
            std::array<ViImageEncoding, 2> cam_encodings{ViImageEncoding::FoxgloveProto, ViImageEncoding::FoxgloveProto};
            std::optional<uint32_t> imu_id;
            ImuEncoding imu_encoding = ImuEncoding::Ros2Cdr;
            std::array<std::optional<uint32_t>, 2> calib_ids;
            std::array<CalibEncoding, 2> calib_encodings{CalibEncoding::FoxgloveProto, CalibEncoding::FoxgloveProto};
            std::vector<std::pair<uint32_t, TfEncoding>> tf_channels;
            std::optional<uint32_t> odom_id;
            OdomEncoding odom_encoding = OdomEncoding::Ros2Cdr;
            std::optional<uint32_t> floorplan_pose_id;
        };

        std::string topic_prefix_of(const std::string& topic) {
            const auto pos = topic.rfind('/');
            if (pos == std::string::npos || pos == 0)
                return {};
            return topic.substr(0, pos);
        }

        ViChannelLayout detect_mcap_channels(const io::McapSummary& summary) {
            ViChannelLayout out;
            if (summary.findChannelBySchemaSuffix("CustomMsg") ||
                summary.findChannelBySchemaSuffix("PointCloud2") ||
                summary.findChannelBySchemaSuffix("PointCloud")) {
                return out;
            }

            auto classify_image_encoding = [&](const uint16_t cid) -> std::optional<ViImageEncoding> {
                const auto& ch = summary.channels.at(cid);
                const std::string schema = summary.channelSchemaName(cid);
                if (ends_with(schema, "CompressedImage")) {
                    // Respect message_encoding first so foxglove_msgs/CompressedImage encoded
                    // as ROS1 or ROS2 CDR is never misclassified as protobuf.
                    if (ch.message_encoding == "protobuf")
                        return ViImageEncoding::FoxgloveProto;
                    if (ch.message_encoding == "ros1")
                        return ViImageEncoding::Ros1Compressed;
                    if (ch.message_encoding == "cdr")
                        return ViImageEncoding::Ros2CompressedCdr;
                    return std::nullopt;
                }
                if (ends_with(schema, "/Image") || schema == "sensor_msgs/Image" ||
                    schema == "sensor_msgs/msg/Image") {
                    if (ch.message_encoding == "ros1")
                        return ViImageEncoding::Ros1Raw;
                    if (ch.message_encoding == "cdr")
                        return ViImageEncoding::Ros2RawCdr;
                }
                return std::nullopt;
            };

            auto logical_camera_id = [](const std::string& topic) {
                std::string t = to_lower_ascii(topic);
                while (t.size() > 1 && t.back() == '/')
                    t.pop_back();
                bool stripped = true;
                while (stripped) {
                    stripped = false;
                    for (const std::string_view suffix : {
                             std::string_view("/compressed"),
                             std::string_view("/compresseddepth"),
                             std::string_view("/theora"),
                             std::string_view("/image_rect_color"),
                             std::string_view("/image_rect"),
                             std::string_view("/image_raw"),
                             std::string_view("/image_color"),
                             std::string_view("/image_mono"),
                             std::string_view("/image"),
                         }) {
                        if (t.size() > suffix.size() && ends_with(t, suffix)) {
                            t.resize(t.size() - suffix.size());
                            stripped = true;
                            break;
                        }
                    }
                }
                return t;
            };

            auto encoding_preference = [](const ViImageEncoding enc) -> int {
                switch (enc) {
                case ViImageEncoding::FoxgloveProto: return 4;
                case ViImageEncoding::Ros2CompressedCdr:
                case ViImageEncoding::Ros1Compressed: return 3;
                case ViImageEncoding::Ros2RawCdr:
                case ViImageEncoding::Ros1Raw: return 2;
                }
                return 0;
            };

            // Classify all image channels strictly by schema + encoding, then deduplicate transports
            // belonging to the same logical camera (e.g. /cam0/image_raw and /cam0/image_raw/compressed).
            struct CameraCandidate {
                std::string logical_id;
                std::string topic;
                uint16_t channel_id = 0;
                ViImageEncoding encoding = ViImageEncoding::FoxgloveProto;
            };
            std::map<std::string, CameraCandidate> grouped_cams;
            for (const auto& [cid, ch] : summary.channels) {
                const std::string low_topic = to_lower_ascii(ch.topic);
                if (low_topic.find("depth") != std::string::npos || low_topic.find("mask") != std::string::npos)
                    continue;
                const auto enc = classify_image_encoding(cid);
                if (!enc)
                    continue;
                const std::string lid = logical_camera_id(ch.topic);
                CameraCandidate cand{lid, ch.topic, cid, *enc};
                auto it = grouped_cams.find(lid);
                if (it == grouped_cams.end() ||
                    encoding_preference(cand.encoding) > encoding_preference(it->second.encoding) ||
                    (encoding_preference(cand.encoding) == encoding_preference(it->second.encoding) &&
                     cand.topic < it->second.topic)) {
                    grouped_cams[lid] = std::move(cand);
                }
            }

            std::vector<CameraCandidate> cams;
            cams.reserve(grouped_cams.size());
            // Prefer canonical /cam0 and /cam1 pair order when both exist.
            const auto it_cam0 = grouped_cams.find("/cam0");
            const auto it_cam1 = grouped_cams.find("/cam1");
            if (it_cam0 != grouped_cams.end() && it_cam1 != grouped_cams.end()) {
                cams.push_back(it_cam0->second);
                cams.push_back(it_cam1->second);
            } else {
                for (const auto& [_, cand] : grouped_cams)
                    cams.push_back(cand);
            }

            std::array<std::string, 2> cam_topics;
            if (cams.size() == 1) {
                out.camera_count = 1;
                out.cam_ids[0] = cams[0].channel_id;
                out.cam_encodings[0] = cams[0].encoding;
                cam_topics[0] = cams[0].topic;
            } else if (cams.size() >= 2) {
                out.camera_count = 2;
                out.cam_ids = {cams[0].channel_id, cams[1].channel_id};
                out.cam_encodings = {cams[0].encoding, cams[1].encoding};
                cam_topics = {cams[0].topic, cams[1].topic};
            } else {
                return out;
            }

            // IMU channel (optional for monocular+odometry, required when legacy dual-camera lacks odometry).
            auto pick_imu_encoding = [&](const uint16_t cid) -> ImuEncoding {
                const auto& ch = summary.channels.at(cid);
                if (ch.message_encoding == "json")
                    return ImuEncoding::Json;
                if (ch.message_encoding == "ros1")
                    return ImuEncoding::Ros1;
                return ImuEncoding::Ros2Cdr;
            };
            if (const auto imu_plot = summary.findChannelByTopic("/imu.plot")) {
                out.imu_id = *imu_plot;
                out.imu_encoding = ImuEncoding::Json;
            } else if (const auto imu_ros = summary.findChannelByTopic("/imu/data_raw")) {
                out.imu_id = *imu_ros;
                out.imu_encoding = pick_imu_encoding(*imu_ros);
            } else if (const auto imu_data = summary.findChannelByTopic("/imu/data")) {
                out.imu_id = *imu_data;
                out.imu_encoding = pick_imu_encoding(*imu_data);
            } else if (const auto imu_alt = summary.findChannelByTopic("/imu")) {
                out.imu_id = *imu_alt;
                out.imu_encoding = pick_imu_encoding(*imu_alt);
            } else if (const auto imu_schema = summary.findChannelBySchemaSuffix("/Imu")) {
                out.imu_id = *imu_schema;
                out.imu_encoding = pick_imu_encoding(*imu_schema);
            }

            // Odometry channel.
            if (const auto odom_cid = summary.findChannelBySchemaSuffix("Odometry")) {
                out.odom_id = *odom_cid;
                out.odom_encoding = summary.channels.at(*odom_cid).message_encoding == "ros1"
                                        ? OdomEncoding::Ros1
                                        : OdomEncoding::Ros2Cdr;
            }

            // Camera calibration / CameraInfo channels.
            auto classify_calib = [&](const uint16_t cid) -> CalibEncoding {
                const auto& ch = summary.channels.at(cid);
                if (ch.message_encoding == "protobuf")
                    return CalibEncoding::FoxgloveProto;
                if (ch.message_encoding == "ros1")
                    return CalibEncoding::Ros1;
                return CalibEncoding::Ros2Cdr;
            };
            if (const auto c0 = summary.findChannelByTopic("/cam0-calibration")) {
                out.calib_ids[0] = *c0;
                out.calib_encodings[0] = classify_calib(*c0);
            }
            if (out.camera_count == 2) {
                if (const auto c1 = summary.findChannelByTopic("/cam1-calibration")) {
                    out.calib_ids[1] = *c1;
                    out.calib_encodings[1] = classify_calib(*c1);
                }
            }
            std::vector<std::pair<std::string, uint16_t>> cam_infos;
            for (const auto& [cid, ch] : summary.channels) {
                const std::string schema = summary.channelSchemaName(cid);
                if (ends_with(schema, "CameraInfo") || ends_with(schema, "CameraCalibration"))
                    cam_infos.emplace_back(ch.topic, cid);
            }
            std::sort(cam_infos.begin(), cam_infos.end());
            for (size_t lens = 0; lens < out.camera_count; ++lens) {
                if (out.calib_ids[lens])
                    continue;
                const std::string pref = topic_prefix_of(cam_topics[lens]);
                for (const auto& [topic, cid] : cam_infos) {
                    if (!pref.empty() && topic.starts_with(pref)) {
                        out.calib_ids[lens] = cid;
                        out.calib_encodings[lens] = classify_calib(cid);
                        break;
                    }
                }
                if (!out.calib_ids[lens] && lens < cam_infos.size()) {
                    out.calib_ids[lens] = cam_infos[lens].second;
                    out.calib_encodings[lens] = classify_calib(cam_infos[lens].second);
                }
            }

            // TF & TF static channels.
            for (const auto& [cid, ch] : summary.channels) {
                const std::string schema = summary.channelSchemaName(cid);
                if (ch.topic == "/tf" || ch.topic == "/tf_static" ||
                    ends_with(schema, "TFMessage") || ends_with(schema, "tfMessage") ||
                    ends_with(schema, "FrameTransform")) {
                    TfEncoding enc = TfEncoding::Ros2Cdr;
                    if (ch.message_encoding == "protobuf")
                        enc = TfEncoding::FoxgloveProto;
                    else if (ch.message_encoding == "ros1")
                        enc = TfEncoding::Ros1;
                    out.tf_channels.emplace_back(cid, enc);
                }
            }
            out.floorplan_pose_id = summary.findChannelByTopic("/floorplan-pose");
            out.valid = true;
            return out;
        }

        ViChannelLayout detect_rosbag_channels(const io::RosbagSummary& summary) {
            ViChannelLayout out;
            if (summary.findConnectionByTypeSuffix("CustomMsg") ||
                summary.findConnectionByTypeSuffix("PointCloud2") ||
                summary.findConnectionByTypeSuffix("PointCloud")) {
                return out;
            }
            auto logical_camera_id = [](const std::string& topic) {
                std::string t = to_lower_ascii(topic);
                while (t.size() > 1 && t.back() == '/')
                    t.pop_back();
                bool stripped = true;
                while (stripped) {
                    stripped = false;
                    for (const std::string_view suffix : {
                             std::string_view("/compressed"),
                             std::string_view("/compresseddepth"),
                             std::string_view("/theora"),
                             std::string_view("/image_rect_color"),
                             std::string_view("/image_rect"),
                             std::string_view("/image_raw"),
                             std::string_view("/image_color"),
                             std::string_view("/image_mono"),
                             std::string_view("/image"),
                         }) {
                        if (t.size() > suffix.size() && ends_with(t, suffix)) {
                            t.resize(t.size() - suffix.size());
                            stripped = true;
                            break;
                        }
                    }
                }
                return t;
            };
            struct RosbagCamCandidate {
                std::string topic;
                uint32_t conn_id = 0;
                ViImageEncoding encoding = ViImageEncoding::Ros1Raw;
            };
            std::map<std::string, RosbagCamCandidate> grouped_cams;
            for (const auto& [cid, conn] : summary.connections) {
                const std::string low_topic = to_lower_ascii(conn.topic);
                if (low_topic.find("depth") != std::string::npos || low_topic.find("mask") != std::string::npos)
                    continue;
                std::optional<ViImageEncoding> enc;
                if (ends_with(conn.type, "CompressedImage"))
                    enc = ViImageEncoding::Ros1Compressed;
                else if (ends_with(conn.type, "/Image") || conn.type == "sensor_msgs/Image")
                    enc = ViImageEncoding::Ros1Raw;
                if (!enc)
                    continue;
                const std::string lid = logical_camera_id(conn.topic);
                const bool prefer_new = !grouped_cams.contains(lid) ||
                                        (*enc == ViImageEncoding::Ros1Compressed &&
                                         grouped_cams[lid].encoding != ViImageEncoding::Ros1Compressed);
                if (prefer_new)
                    grouped_cams[lid] = {conn.topic, cid, *enc};
            }
            std::vector<RosbagCamCandidate> cams;
            cams.reserve(grouped_cams.size());
            const auto it_c0 = grouped_cams.find("/cam0");
            const auto it_c1 = grouped_cams.find("/cam1");
            if (it_c0 != grouped_cams.end() && it_c1 != grouped_cams.end()) {
                cams.push_back(it_c0->second);
                cams.push_back(it_c1->second);
            } else {
                for (const auto& [_, cand] : grouped_cams)
                    cams.push_back(cand);
            }
            std::array<std::string, 2> cam_topics;
            if (cams.size() == 1) {
                out.camera_count = 1;
                out.cam_ids[0] = cams[0].conn_id;
                out.cam_encodings[0] = cams[0].encoding;
                cam_topics[0] = cams[0].topic;
            } else if (cams.size() >= 2) {
                out.camera_count = 2;
                out.cam_ids = {cams[0].conn_id, cams[1].conn_id};
                out.cam_encodings = {cams[0].encoding, cams[1].encoding};
                cam_topics = {cams[0].topic, cams[1].topic};
            } else {
                return out;
            }

            if (const auto imu_cid = summary.findConnectionByTypeSuffix("/Imu")) {
                out.imu_id = *imu_cid;
                out.imu_encoding = ImuEncoding::Ros1;
            }
            if (const auto odom_cid = summary.findConnectionByTypeSuffix("Odometry")) {
                out.odom_id = *odom_cid;
                out.odom_encoding = OdomEncoding::Ros1;
            }

            std::vector<std::pair<std::string, uint32_t>> cam_infos;
            for (const auto& [cid, conn] : summary.connections) {
                if (ends_with(conn.type, "CameraInfo"))
                    cam_infos.emplace_back(conn.topic, cid);
            }
            std::sort(cam_infos.begin(), cam_infos.end());
            for (size_t lens = 0; lens < out.camera_count; ++lens) {
                const std::string pref = topic_prefix_of(cam_topics[lens]);
                for (const auto& [topic, cid] : cam_infos) {
                    if (!pref.empty() && topic.starts_with(pref)) {
                        out.calib_ids[lens] = cid;
                        out.calib_encodings[lens] = CalibEncoding::Ros1;
                        break;
                    }
                }
                if (!out.calib_ids[lens] && lens < cam_infos.size()) {
                    out.calib_ids[lens] = cam_infos[lens].second;
                    out.calib_encodings[lens] = CalibEncoding::Ros1;
                }
            }
            for (const auto& [cid, conn] : summary.connections) {
                if (conn.topic == "/tf" || conn.topic == "/tf_static" ||
                    ends_with(conn.type, "TFMessage") || ends_with(conn.type, "tfMessage")) {
                    out.tf_channels.emplace_back(cid, TfEncoding::Ros1);
                }
            }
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

        // Abstraction over MCAP vs ROS1 bag random frame payload reads.
        struct UnifiedFrameReader {
            bool is_rosbag = false;
            std::unique_ptr<io::McapRandomReader> mcap;
            std::unique_ptr<io::RosbagRandomReader> rosbag;

            explicit UnifiedFrameReader(const ViMcapMetadata& meta) : is_rosbag(meta.isRosbag()) {
                if (is_rosbag)
                    rosbag = std::make_unique<io::RosbagRandomReader>(meta.path, meta.rosbag_summary);
                else
                    mcap = std::make_unique<io::McapRandomReader>(meta.path, meta.summary);
            }

            bool readPayload(const ViMcapMetadata& meta, const size_t lens, const size_t entry_idx,
                             std::vector<uint8_t>& payload_out, uint64_t& log_ts_out) const {
                if (is_rosbag) {
                    const auto& entries = meta.rosbag_cam_indices[lens].entries;
                    if (entry_idx >= entries.size())
                        return false;
                    log_ts_out = entries[entry_idx].log_time_ns;
                    return rosbag->readMessagePayload(entries[entry_idx], payload_out);
                }
                const auto& entries = meta.cam_indices[lens].entries;
                if (entry_idx >= entries.size())
                    return false;
                log_ts_out = entries[entry_idx].log_time_ns;
                return mcap->readMessagePayload(entries[entry_idx], payload_out);
            }
        };

        uint64_t resolve_frame_timestamp_ns(const uint64_t header_ts, const uint64_t log_ts) noexcept {
            const uint64_t diff = header_ts >= log_ts ? (header_ts - log_ts) : (log_ts - header_ts);
            return (header_ts > 0 && diff <= 5'000'000'000ULL) ? header_ts : log_ts;
        }

        double safe_signed_diff_seconds(const uint64_t ts_ns, const uint64_t origin_ns) noexcept {
            return ts_ns >= origin_ns
                       ? static_cast<double>(ts_ns - origin_ns) * 1e-9
                       : -static_cast<double>(origin_ns - ts_ns) * 1e-9;
        }

        int64_t safe_signed_diff_ns(const uint64_t a, const uint64_t b) noexcept {
            constexpr uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            if (a >= b) {
                const uint64_t d = a - b;
                return static_cast<int64_t>(std::min(d, kMaxI64));
            }
            const uint64_t d = b - a;
            return -static_cast<int64_t>(std::min(d, kMaxI64));
        }

        int64_t clamp_u64_to_i64(const uint64_t v) noexcept {
            constexpr uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            return static_cast<int64_t>(std::min(v, kMaxI64));
        }

    } // namespace

    bool isViMcapCapture(const std::filesystem::path& path) noexcept {
        try {
            std::error_code ec;
            if (!core::native_fs::is_regular_file(path, ec))
                return false;
            if (io::isMcapFile(path)) {
                const auto summary = io::readMcapSummary(path);
                return detect_mcap_channels(summary).valid;
            }
            if (io::isRosbagFile(path)) {
                const auto summary = io::readRosbagSummary(path);
                return detect_rosbag_channels(summary).valid;
            }
            return false;
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): noexcept format probe returns false on malformed or unreadable container
            return false;
        }
    }

    RecordingMetadata readViMcapMetadata(const std::filesystem::path& path,
                                         const CameraVendor vendor,
                                         const std::stop_token stop) {
        auto vi = std::make_shared<ViMcapMetadata>();
        vi->path = path;

        ViChannelLayout layout;
        if (io::isRosbagFile(path)) {
            vi->container_kind = ViContainerKind::Rosbag;
            vi->rosbag_summary = io::readRosbagSummary(path);
            layout = detect_rosbag_channels(vi->rosbag_summary);
        } else {
            vi->container_kind = ViContainerKind::Mcap;
            vi->summary = io::readMcapSummary(path);
            layout = detect_mcap_channels(vi->summary);
        }
        if (!layout.valid)
            throw std::runtime_error("Container is not a supported visual or visual-inertial MCAP/bag recording");

        vi->camera_count = layout.camera_count;
        vi->cam_encodings = layout.cam_encodings;
        vi->cam_is_foxglove = {layout.cam_encodings[0] == ViImageEncoding::FoxgloveProto,
                               layout.cam_encodings[1] == ViImageEncoding::FoxgloveProto};

        // Build random-access frame indices for active cameras.
        std::array<std::vector<uint64_t>, 2> cam_timestamps;
        for (size_t lens = 0; lens < vi->camera_count; ++lens) {
            if (vi->isRosbag()) {
                vi->rosbag_cam_indices[lens] =
                    io::buildRosbagChannelIndex(path, vi->rosbag_summary, layout.cam_ids[lens]);
                cam_timestamps[lens].reserve(vi->rosbag_cam_indices[lens].entries.size());
                for (const auto& e : vi->rosbag_cam_indices[lens].entries)
                    cam_timestamps[lens].push_back(e.log_time_ns);
            } else {
                vi->cam_indices[lens] =
                    io::buildMcapChannelIndex(path, vi->summary, uint16_t(layout.cam_ids[lens]));
                cam_timestamps[lens].reserve(vi->cam_indices[lens].entries.size());
                for (const auto& e : vi->cam_indices[lens].entries)
                    cam_timestamps[lens].push_back(e.log_time_ns);
            }
            if (cam_timestamps[lens].size() < 2)
                throw std::runtime_error("Visual-inertial container contains fewer than 2 frames for camera stream");
        }

        // Collect TF graph, calibration, IMU, odometry, and optional floorplan pose in one streaming pass.
        struct TfEdge {
            std::string to;
            Eigen::Matrix3d R_from_to;
            Eigen::Vector3d t_from_to;
        };
        std::unordered_map<std::string, std::vector<TfEdge>> tf_graph;
        std::unordered_map<std::string, std::string> tf_parent;
        std::unordered_set<std::string> tf_nodes;
        std::string imu_frame_id;
        const bool allow_pinhole_calib = vi->isMonocular();

        auto insert_tf = [&](const std::string& parent, const std::string& child,
                             const std::array<double, 3>& t, const std::array<double, 4>& q) {
            const Eigen::Quaterniond q_p_c(q[3], q[0], q[1], q[2]);
            const Eigen::Vector3d t_p_c(t[0], t[1], t[2]);
            if (!q_p_c.coeffs().allFinite() || q_p_c.squaredNorm() <= 1e-12 || !t_p_c.allFinite())
                return;
            const Eigen::Matrix3d R_p_c = q_p_c.normalized().toRotationMatrix();
            const Eigen::Matrix3d R_c_p = R_p_c.transpose();
            const Eigen::Vector3d t_c_p = -R_c_p * t_p_c;
            auto upsert_edge = [&](const std::string& from, const std::string& to,
                                   const Eigen::Matrix3d& R, const Eigen::Vector3d& tr) {
                auto& adj = tf_graph[from];
                for (auto& e : adj) {
                    if (e.to == to) {
                        e.R_from_to = R;
                        e.t_from_to = tr;
                        return;
                    }
                }
                adj.push_back({to, R, tr});
            };
            upsert_edge(parent, child, R_p_c, t_p_c);
            upsert_edge(child, parent, R_c_p, t_c_p);
            tf_parent[child] = parent;
            tf_nodes.insert(parent);
            tf_nodes.insert(child);
        };

        std::unordered_map<uint32_t, TfEncoding> tf_channel_map;
        for (const auto& [cid, enc] : layout.tf_channels)
            tf_channel_map.emplace(cid, enc);

        std::array<std::unordered_map<uint64_t, std::deque<uint64_t>>, 2> streamed_ts_by_log;

        auto handle_aux_message = [&](const uint32_t cid, const uint64_t log_ns,
                                      std::span<const uint8_t> data) -> bool {
            if (stop.stop_requested())
                return false;
            for (size_t lens = 0; lens < vi->camera_count; ++lens) {
                if (cid == layout.cam_ids[lens]) {
                    uint64_t hdr_ts = 0;
                    const bool has_hdr = extract_image_header_ts(data, vi->cam_encodings[lens], log_ns, hdr_ts);
                    streamed_ts_by_log[lens][log_ns].push_back(
                        has_hdr ? resolve_frame_timestamp_ns(hdr_ts, log_ns) : log_ns);
                    return true;
                }
            }
            if (layout.imu_id && cid == *layout.imu_id) {
                ViImuSample sample;
                bool ok = false;
                if (layout.imu_encoding == ImuEncoding::Json) {
                    ok = decode_json_imu(data, log_ns, sample);
                } else if (layout.imu_encoding == ImuEncoding::Ros2Cdr) {
                    ok = decode_ros2_imu_cdr(data, log_ns, sample, &imu_frame_id);
                } else {
                    io::Ros1ImuSample r1;
                    ok = io::decodeRos1Imu(data, r1, &imu_frame_id);
                    if (ok) {
                        sample.timestamp_ns = r1.timestamp_ns > 0 ? r1.timestamp_ns : log_ns;
                        sample.gyro_radps = r1.gyro;
                        sample.accel_mps2 = r1.accel;
                    }
                }
                if (ok)
                    vi->imu.push_back(sample);
            } else if (layout.odom_id && cid == *layout.odom_id) {
                io::RosOdometrySample odom;
                const bool ok = layout.odom_encoding == OdomEncoding::Ros1
                                    ? io::decodeRos1Odometry(data, log_ns, odom)
                                    : io::decodeRos2OdometryCdr(data, log_ns, odom);
                if (ok) {
                    ViOdometrySample s;
                    s.timestamp_ns = odom.timestamp_ns;
                    s.frame_id = std::move(odom.frame_id);
                    s.child_frame_id = std::move(odom.child_frame_id);
                    s.position = odom.position;
                    s.quat_xyzw = odom.quat_xyzw;
                    s.linear_vel = odom.linear_vel;
                    s.angular_vel = odom.angular_vel;
                    vi->odometry.push_back(std::move(s));
                }
            } else if (layout.floorplan_pose_id && cid == *layout.floorplan_pose_id &&
                       !vi->floorplan_init_pose.has_value()) {
                ViPoseStamped pose;
                if (decode_foxglove_pose_in_frame_proto(data, log_ns, pose))
                    vi->floorplan_init_pose = pose;
            } else {
                for (size_t lens = 0; lens < vi->camera_count; ++lens) {
                    if (layout.calib_ids[lens] && cid == *layout.calib_ids[lens] &&
                        !vi->cameras[lens].has_intrinsics) {
                        const auto enc = layout.calib_encodings[lens];
                        if (enc == CalibEncoding::FoxgloveProto) {
                            decode_foxglove_camera_calibration_proto(data, vi->cameras[lens], allow_pinhole_calib);
                        } else {
                            io::RosCameraInfo info;
                            const bool ok = enc == CalibEncoding::Ros1
                                                ? io::decodeRos1CameraInfo(data, log_ns, info)
                                                : io::decodeRos2CameraInfoCdr(data, log_ns, info);
                            if (ok) {
                                populate_camera_calibration(vi->cameras[lens], int(info.width), int(info.height),
                                                            info.distortion_model, info.frame_id, info.D, info.K,
                                                            allow_pinhole_calib);
                            }
                        }
                    }
                }
                if (const auto tf_it = tf_channel_map.find(cid); tf_it != tf_channel_map.end()) {
                    if (tf_it->second == TfEncoding::FoxgloveProto) {
                        DecodedFrameTransform tf;
                        if (decode_foxglove_frame_transform_proto(data, tf))
                            insert_tf(tf.parent_frame, tf.child_frame, tf.translation, tf.quat_xyzw);
                    } else {
                        std::vector<io::RosTransformStamped> tfs;
                        const bool ok = tf_it->second == TfEncoding::Ros1
                                            ? io::decodeRos1TfMessage(data, log_ns, tfs)
                                            : io::decodeRos2TfMessageCdr(data, log_ns, tfs);
                        if (ok) {
                            for (const auto& tf : tfs)
                                insert_tf(tf.parent_frame, tf.child_frame, tf.translation, tf.quat_xyzw);
                        }
                    }
                }
            }
            return true;
        };

        if (vi->isRosbag()) {
            std::vector<uint32_t> wanted;
            for (size_t l = 0; l < vi->camera_count; ++l)
                wanted.push_back(layout.cam_ids[l]);
            if (layout.imu_id)
                wanted.push_back(*layout.imu_id);
            if (layout.odom_id)
                wanted.push_back(*layout.odom_id);
            for (size_t l = 0; l < vi->camera_count; ++l) {
                if (layout.calib_ids[l])
                    wanted.push_back(*layout.calib_ids[l]);
            }
            for (const auto& [cid, _] : layout.tf_channels)
                wanted.push_back(cid);
            if (!wanted.empty()) {
                io::streamRosbagMessages(
                    path, vi->rosbag_summary, wanted,
                    [&](const io::RosbagMessageView& msg) {
                        return handle_aux_message(msg.conn_id, msg.log_time_ns, msg.data);
                    },
                    stop);
            }
        } else {
            std::vector<uint16_t> wanted;
            for (size_t l = 0; l < vi->camera_count; ++l)
                wanted.push_back(uint16_t(layout.cam_ids[l]));
            if (layout.imu_id) {
                wanted.push_back(uint16_t(*layout.imu_id));
                vi->imu.reserve(size_t(vi->summary.channelMessageCount(uint16_t(*layout.imu_id))) + 16);
            }
            if (layout.odom_id)
                wanted.push_back(uint16_t(*layout.odom_id));
            for (size_t l = 0; l < vi->camera_count; ++l) {
                if (layout.calib_ids[l])
                    wanted.push_back(uint16_t(*layout.calib_ids[l]));
            }
            for (const auto& [cid, _] : layout.tf_channels)
                wanted.push_back(uint16_t(cid));
            if (layout.floorplan_pose_id)
                wanted.push_back(uint16_t(*layout.floorplan_pose_id));
            if (!wanted.empty()) {
                io::streamMcapMessages(
                    path, vi->summary, wanted,
                    [&](const io::McapMessageView& msg) {
                        return handle_aux_message(msg.channel_id, msg.log_time_ns, msg.data);
                    },
                    stop);
            }
        }

        // Associate resolved header-vs-log timestamps with each index entry by exact log_time_ns
        // key (never by position alone) and persist them on ViMcapMetadata so pairing, indexing,
        // seeking, decoding, and native frame extraction all share one consistent clock.
        for (size_t lens = 0; lens < vi->camera_count; ++lens) {
            auto& resolved_vec = vi->cam_resolved_timestamps_ns[lens];
            resolved_vec.clear();
            resolved_vec.reserve(cam_timestamps[lens].size());
            auto& by_log = streamed_ts_by_log[lens];
            for (const uint64_t log_ts : cam_timestamps[lens]) {
                uint64_t resolved = log_ts;
                if (const auto it = by_log.find(log_ts); it != by_log.end() && !it->second.empty()) {
                    resolved = it->second.front();
                    it->second.pop_front();
                }
                resolved_vec.push_back(resolved);
            }
            cam_timestamps[lens] = resolved_vec;
        }

        if (stop.stop_requested())
            throw std::runtime_error("Visual-inertial container inspection cancelled");

        // Resolve camera<-IMU extrinsics via shortest-path BFS across the /tf graph.
        if (!tf_graph.empty()) {
            auto find_frame = [&](const std::string& exact, const std::vector<std::string>& prefixes) -> std::string {
                if (!exact.empty() && tf_nodes.contains(exact))
                    return exact;
                const std::string exact_l = to_lower_ascii(exact);
                if (!exact_l.empty()) {
                    for (const auto& n : tf_nodes) {
                        if (to_lower_ascii(n) == exact_l)
                            return n;
                    }
                }
                for (const auto& pref : prefixes) {
                    if (tf_nodes.contains(pref))
                        return pref;
                }
                for (const auto& pref : prefixes) {
                    for (const auto& n : tf_nodes) {
                        const std::string nl = to_lower_ascii(n);
                        if (nl == pref || nl.starts_with(pref + "_") || nl.starts_with(pref + "/") ||
                            nl.ends_with("/" + pref))
                            return n;
                    }
                }
                for (const auto& pref : prefixes) {
                    for (const auto& n : tf_nodes) {
                        if (to_lower_ascii(n).find(pref) != std::string::npos)
                            return n;
                    }
                }
                return {};
            };
            std::array<std::string, 2> cam_nodes;
            for (size_t lens = 0; lens < vi->camera_count; ++lens) {
                const std::vector<std::string> prefixes =
                    lens == 0 ? std::vector<std::string>{"cam0", "camera0", "cam_0", "camera", "cam"}
                              : std::vector<std::string>{"cam1", "camera1", "cam_1"};
                cam_nodes[lens] = find_frame(vi->cameras[lens].frame_id, prefixes);
            }
            std::string imu_node = find_frame(imu_frame_id, {"imu", "imu_link", "imu0"});
            if (imu_node.empty() && vi->camera_count == 2 && !cam_nodes[0].empty() && !cam_nodes[1].empty()) {
                std::unordered_set<std::string> ancestors0;
                std::string cur = cam_nodes[0];
                for (size_t depth = 0; depth < tf_nodes.size(); ++depth) {
                    const auto it = tf_parent.find(cur);
                    if (it == tf_parent.end())
                        break;
                    ancestors0.insert(it->second);
                    cur = it->second;
                }
                cur = cam_nodes[1];
                for (size_t depth = 0; depth < tf_nodes.size(); ++depth) {
                    const auto it = tf_parent.find(cur);
                    if (it == tf_parent.end())
                        break;
                    if (ancestors0.contains(it->second)) {
                        imu_node = it->second;
                        break;
                    }
                    cur = it->second;
                }
                if (imu_node.empty()) {
                    const auto it0 = tf_graph.find(cam_nodes[0]);
                    const auto it1 = tf_graph.find(cam_nodes[1]);
                    if (it0 != tf_graph.end() && it1 != tf_graph.end()) {
                        for (const auto& e0 : it0->second) {
                            for (const auto& e1 : it1->second) {
                                if (e0.to == e1.to && e0.to != cam_nodes[0] && e0.to != cam_nodes[1]) {
                                    imu_node = e0.to;
                                    break;
                                }
                            }
                            if (!imu_node.empty())
                                break;
                        }
                    }
                }
            }
            auto compose_tf = [&](const std::string& src, const std::string& dst,
                                  Eigen::Matrix3d& R_src_dst, Eigen::Vector3d& t_src_dst) -> bool {
                if (src.empty() || dst.empty())
                    return false;
                if (src == dst) {
                    R_src_dst = Eigen::Matrix3d::Identity();
                    t_src_dst = Eigen::Vector3d::Zero();
                    return true;
                }
                std::queue<std::string> q;
                std::unordered_map<std::string, std::pair<Eigen::Matrix3d, Eigen::Vector3d>> visited;
                visited.emplace(src, std::make_pair(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero()));
                q.push(src);
                while (!q.empty()) {
                    const std::string cur = std::move(q.front());
                    q.pop();
                    const auto [R_src_cur, t_src_cur] = visited.at(cur);
                    const auto adj_it = tf_graph.find(cur);
                    if (adj_it == tf_graph.end())
                        continue;
                    for (const auto& e : adj_it->second) {
                        if (visited.contains(e.to))
                            continue;
                        const Eigen::Matrix3d R_next = R_src_cur * e.R_from_to;
                        const Eigen::Vector3d t_next = R_src_cur * e.t_from_to + t_src_cur;
                        if (e.to == dst) {
                            R_src_dst = R_next;
                            t_src_dst = t_next;
                            return true;
                        }
                        visited.emplace(e.to, std::make_pair(R_next, t_next));
                        q.push(e.to);
                    }
                }
                return false;
            };
            for (size_t lens = 0; lens < vi->camera_count; ++lens) {
                Eigen::Matrix3d R_cam_imu = Eigen::Matrix3d::Identity();
                Eigen::Vector3d t_cam_imu = Eigen::Vector3d::Zero();
                if (compose_tf(cam_nodes[lens], imu_node, R_cam_imu, t_cam_imu)) {
                    vi->cameras[lens].R_cam_imu = eigen_to_row_major(R_cam_imu);
                    vi->cameras[lens].t_cam_imu = {t_cam_imu.x(), t_cam_imu.y(), t_cam_imu.z()};
                    vi->cameras[lens].has_extrinsics = true;
                }
            }
        }

        std::sort(vi->imu.begin(), vi->imu.end(),
                  [](const ViImuSample& a, const ViImuSample& b) { return a.timestamp_ns < b.timestamp_ns; });
        vi->imu.erase(std::unique(vi->imu.begin(), vi->imu.end(),
                                  [](const ViImuSample& a, const ViImuSample& b) {
                                      return a.timestamp_ns == b.timestamp_ns;
                                  }),
                      vi->imu.end());

        std::sort(vi->odometry.begin(), vi->odometry.end(),
                  [](const ViOdometrySample& a, const ViOdometrySample& b) { return a.timestamp_ns < b.timestamp_ns; });
        vi->odometry.erase(std::unique(vi->odometry.begin(), vi->odometry.end(),
                                       [](const ViOdometrySample& a, const ViOdometrySample& b) {
                                           return a.timestamp_ns == b.timestamp_ns;
                                       }),
                           vi->odometry.end());

        // Sort each camera stream by resolved timestamp (with stable log-time tie-breaking)
        // BEFORE stereo pairing so out-of-order header timestamps never discard valid synchronized pairs.
        struct IndexedCamFrame {
            uint64_t resolved_ts_ns = 0;
            uint64_t log_ts_ns = 0;
            size_t entry_idx = 0;
        };
        std::array<std::vector<IndexedCamFrame>, 2> sorted_cams;
        for (size_t lens = 0; lens < vi->camera_count; ++lens) {
            const size_t n = cam_timestamps[lens].size();
            sorted_cams[lens].reserve(n);
            for (size_t k = 0; k < n; ++k) {
                const uint64_t raw_log = vi->isRosbag()
                                             ? vi->rosbag_cam_indices[lens].entries[k].log_time_ns
                                             : vi->cam_indices[lens].entries[k].log_time_ns;
                sorted_cams[lens].push_back({cam_timestamps[lens][k], raw_log, k});
            }
            std::stable_sort(sorted_cams[lens].begin(), sorted_cams[lens].end(),
                             [](const IndexedCamFrame& a, const IndexedCamFrame& b) {
                                 if (a.resolved_ts_ns != b.resolved_ts_ns)
                                     return a.resolved_ts_ns < b.resolved_ts_ns;
                                 return a.log_ts_ns < b.log_ts_ns;
                             });
        }

        const auto& sc0 = sorted_cams[0];
        vi->all_cam0_timestamps_ns.clear();
        vi->all_cam0_timestamps_ns.reserve(sc0.size());
        for (const auto& f : sc0)
            vi->all_cam0_timestamps_ns.push_back(f.resolved_ts_ns);

        auto abs_diff = [](uint64_t a, uint64_t b) { return a >= b ? (a - b) : (b - a); };
        if (vi->camera_count == 1) {
            vi->pairs.reserve(sc0.size());
            for (size_t i = 0; i < sc0.size(); ++i) {
                ViMcapFramePair pair;
                pair.pair_index = i;
                pair.cam0_ts_ns = sc0[i].resolved_ts_ns;
                pair.cam1_ts_ns = sc0[i].resolved_ts_ns;
                pair.cam0_entry_idx = sc0[i].entry_idx;
                pair.cam1_entry_idx = 0;
                vi->pairs.push_back(pair);
            }
        } else {
            const auto& sc1 = sorted_cams[1];
            constexpr uint64_t kMaxPairSkewNs = 15'000'000ULL;
            vi->pairs.reserve(std::min(sc0.size(), sc1.size()));
            size_t i = 0, j = 0;
            while (i < sc0.size() && j < sc1.size()) {
                const uint64_t t0 = sc0[i].resolved_ts_ns;
                const uint64_t t1 = sc1[j].resolved_ts_ns;
                const uint64_t d = abs_diff(t0, t1);
                if (d <= kMaxPairSkewNs) {
                    if (j + 1 < sc1.size() && abs_diff(t0, sc1[j + 1].resolved_ts_ns) < d) {
                        ++j;
                        continue;
                    }
                    if (i + 1 < sc0.size() && abs_diff(sc0[i + 1].resolved_ts_ns, t1) < d) {
                        ++i;
                        continue;
                    }
                    ViMcapFramePair pair;
                    pair.pair_index = vi->pairs.size();
                    pair.cam0_ts_ns = t0;
                    pair.cam1_ts_ns = t1;
                    pair.cam0_entry_idx = sc0[i].entry_idx;
                    pair.cam1_entry_idx = sc1[j].entry_idx;
                    vi->pairs.push_back(pair);
                    ++i;
                    ++j;
                } else if (t0 < t1) {
                    ++i;
                } else {
                    ++j;
                }
            }
            if (vi->pairs.size() < 2)
                throw std::runtime_error("Visual-inertial container has fewer than 2 synchronized dual-camera pairs");
        }

        // Sort pairs by resolved cam0 timestamp so seek() binary search and sequential playback agree.
        std::stable_sort(vi->pairs.begin(), vi->pairs.end(),
                         [](const ViMcapFramePair& a, const ViMcapFramePair& b) {
                             return a.cam0_ts_ns < b.cam0_ts_ns;
                         });
        vi->start_time_ns = vi->pairs.front().cam0_ts_ns;
        for (size_t idx = 0; idx < vi->pairs.size(); ++idx) {
            vi->pairs[idx].pair_index = idx;
            vi->pairs[idx].timestamp_s =
                std::max(0.0, safe_signed_diff_seconds(vi->pairs[idx].cam0_ts_ns, vi->start_time_ns));
        }

        {
            UnifiedFrameReader probe_reader(*vi);
            std::vector<uint8_t> payload;
            for (size_t lens = 0; lens < vi->camera_count; ++lens) {
                if (vi->cameras[lens].width > 0 && vi->cameras[lens].height > 0)
                    continue;
                payload.clear();
                uint64_t log_ts = 0;
                if (probe_reader.readPayload(*vi, lens, 0, payload, log_ts)) {
                    uint64_t ts = 0;
                    core::Tensor rgb;
                    int w = 0, h = 0;
                    if (decode_vi_image_to_rgb(payload, vi->cam_encodings[lens], log_ts, ts, rgb, w, h)) {
                        vi->cameras[lens].width = w;
                        vi->cameras[lens].height = h;
                    }
                }
            }
        }

        for (auto& o : vi->odometry) {
            o.timestamp_s = safe_signed_diff_seconds(o.timestamp_ns, vi->start_time_ns);
        }

        vi->duration_seconds = vi->pairs.back().timestamp_s;
        if (vi->duration_seconds > 1e-3)
            vi->native_fps = std::clamp(double(vi->pairs.size() - 1) / vi->duration_seconds, 1.0, 120.0);

        LOG_INFO("VI {} metadata: {} cams, {} frames ({:.2f}s @ {:.2f} fps), {} IMU, {} odometry",
                 vi->isRosbag() ? "ROSBAG" : "MCAP",
                 vi->camera_count, vi->pairs.size(), vi->duration_seconds, vi->native_fps,
                 vi->imu.size(), vi->odometry.size());

        RecordingMetadata result;
        result.source = path;
        result.detected_vendor = vendor;
        result.vi_mcap = vi;
        const int fps_num = std::max(1, int(std::llround(vi->native_fps * 1000.0)));
        const bool dual = vi->isDualCamera();
        const bool dual_calib_ready = dual && vi->cameras[0].has_intrinsics && vi->cameras[1].has_intrinsics;
        const bool dual_tf_ready = dual && vi->cameras[0].has_extrinsics && vi->cameras[1].has_extrinsics;
        result.report = {
            {"requested_vendor", cameraVendorName(vendor)},
            {"vendor", vi->isRosbag() ? "vi_rosbag" : "vi_mcap"},
            {"product", dual ? (vi->isRosbag() ? "Dual-Camera Visual-Inertial ROS1 Bag"
                                               : "Dual-Fisheye Visual-Inertial MCAP")
                             : (vi->isRosbag() ? "Monocular Visual-Inertial ROS1 Bag"
                                               : "Monocular Visual-Inertial MCAP")},
            {"input_kind", dual ? (vi->isRosbag() ? "vi_rig_rosbag" : "vi_rig_mcap")
                                : (vi->isRosbag() ? "vi_mono_rosbag" : "vi_mono_mcap")},
            {"frame_count", vi->pairs.size()},
            {"imu_samples", vi->imu.size()},
            {"has_odometry", !vi->odometry.empty()},
            {"odometry_samples", vi->odometry.size()},
            {"video_tracks", nlohmann::json::array()},
            {"auxiliary_video_tracks", nlohmann::json::array()},
            {"calibration_profiles", dual ? (dual_calib_ready ? 2 : 0) : (vi->cameras[0].has_intrinsics ? 1 : 0)},
            {"tracking_calibration_ready", dual ? dual_calib_ready : (vi->cameras[0].width > 0 && vi->cameras[0].height > 0)},
            {"self_calibration_supported", dual ? !(dual_calib_ready && dual_tf_ready) : false},
            {"rig_extrinsics_validated", dual ? dual_tf_ready : vi->cameras[0].has_extrinsics},
            {"status", dual ? "Synchronized dual-camera visual-inertial container ready."
                            : "Monocular visual-inertial container ready."},
        };
        for (size_t lens = 0; lens < vi->camera_count; ++lens) {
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
        if (!dual && vi->cameras[0].width > 0 && vi->cameras[0].height > 0) {
            const auto& c0 = vi->cameras[0];
            Calibration cal;
            cal.width = c0.width;
            cal.height = c0.height;
            if (c0.has_intrinsics) {
                const bool has_radial = (std::abs(c0.k[0]) > 1e-12 || std::abs(c0.k[1]) > 1e-12 ||
                                         std::abs(c0.k[2]) > 1e-12 || std::abs(c0.k[3]) > 1e-12);
                cal.model = c0.is_fisheye ? Calibration::Model::Fisheye
                                          : (has_radial ? Calibration::Model::RadialTangential
                                                        : Calibration::Model::Pinhole);
                cal.fx = c0.fx;
                cal.fy = c0.fy;
                cal.cx = c0.cx;
                cal.cy = c0.cy;
                if (c0.is_fisheye) {
                    cal.k = c0.k;
                } else {
                    cal.k = {c0.k[0], c0.k[1], 0.0, 0.0};
                    cal.p1 = c0.k[2];
                    cal.p2 = c0.k[3];
                }
                cal.source = "Embedded CameraInfo calibration";
            } else {
                cal.model = Calibration::Model::Pinhole;
                const double focal = 0.60 * std::hypot(double(c0.width), double(c0.height));
                cal.fx = focal;
                cal.fy = focal;
                cal.cx = 0.5 * double(c0.width);
                cal.cy = 0.5 * double(c0.height);
                cal.centered_principal_point = true;
                cal.source = "Automatic pinhole estimate";
            }
            result.tracking_calibration = cal;
        }
        return result;
    }

    core::Tensor decodeViMcapPreviewFrame(const ViMcapMetadata& metadata,
                                          const size_t lens,
                                          const size_t frame_index,
                                          const int max_dim) {
        if (lens >= metadata.camera_count || frame_index >= metadata.pairs.size())
            return {};
        UnifiedFrameReader reader(metadata);
        const size_t entry_idx = lens == 0 ? metadata.pairs[frame_index].cam0_entry_idx
                                           : metadata.pairs[frame_index].cam1_entry_idx;
        std::vector<uint8_t> payload;
        uint64_t log_ts = 0;
        if (!reader.readPayload(metadata, lens, entry_idx, payload, log_ts))
            return {};
        uint64_t hdr_ts = 0;
        core::Tensor rgb;
        int w = 0, h = 0;
        if (!decode_vi_image_to_rgb(payload, metadata.cam_encodings[lens], log_ts, hdr_ts, rgb, w, h))
            return {};
        const int dim = std::max(32, max_dim);
        if (std::max(w, h) <= dim)
            return rgb;
        int dw = w, dh = h;
        if (w >= h) {
            dw = dim;
            dh = std::max(2, int(std::lround(double(h) * double(dim) / double(w))));
        } else {
            dh = dim;
            dw = std::max(2, int(std::lround(double(w) * double(dim) / double(h))));
        }
        return resize_rgb_bilinear(rgb.ptr<uint8_t>(), w, h, dw, dh);
    }

    void extractNativeViMcapFrames(
        const std::filesystem::path& source,
        const std::optional<int> video_stream_index,
        std::vector<NativeFrameRequest> requests,
        const std::function<void(uint64_t user_id, const core::Tensor& rgb_cpu)>& on_frame,
        const std::stop_token stop) {
        if (requests.empty())
            return;
        const auto meta_rec = readViMcapMetadata(source, CameraVendor::Auto, stop);
        if (!meta_rec.vi_mcap)
            throw std::runtime_error("Cannot extract native frames from non-VI container");
        const auto& vi = *meta_rec.vi_mcap;
        const size_t lens = (video_stream_index && *video_stream_index == 1 && vi.camera_count == 2) ? 1 : 0;

        std::vector<uint64_t> entry_ts;
        const size_t index_count = vi.isRosbag() ? vi.rosbag_cam_indices[lens].entries.size()
                                                 : vi.cam_indices[lens].entries.size();
        if (vi.cam_resolved_timestamps_ns[lens].size() == index_count) {
            entry_ts = vi.cam_resolved_timestamps_ns[lens];
        } else if (vi.isRosbag()) {
            entry_ts.reserve(index_count);
            for (const auto& e : vi.rosbag_cam_indices[lens].entries)
                entry_ts.push_back(e.log_time_ns);
        } else {
            entry_ts.reserve(index_count);
            for (const auto& e : vi.cam_indices[lens].entries)
                entry_ts.push_back(e.log_time_ns);
        }
        if (entry_ts.empty())
            return;
        const bool entry_ts_sorted = std::is_sorted(entry_ts.begin(), entry_ts.end());
        const uint64_t start_ns = vi.start_time_ns > 0
                                      ? vi.start_time_ns
                                      : (vi.pairs.empty() ? entry_ts.front() : vi.pairs.front().cam0_ts_ns);
        UnifiedFrameReader reader(vi);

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
            size_t idx = 0;
            if (entry_ts_sorted) {
                auto it = std::lower_bound(entry_ts.begin(), entry_ts.end(), target_ns);
                idx = (it == entry_ts.end()) ? (entry_ts.size() - 1) : size_t(it - entry_ts.begin());
                if (idx > 0 && it != entry_ts.end()) {
                    const uint64_t d_hi = entry_ts[idx] - target_ns;
                    const uint64_t d_lo = target_ns - entry_ts[idx - 1];
                    if (d_lo < d_hi)
                        --idx;
                }
            } else {
                uint64_t best_diff = std::numeric_limits<uint64_t>::max();
                for (size_t i = 0; i < entry_ts.size(); ++i) {
                    const uint64_t diff = entry_ts[i] >= target_ns
                                              ? (entry_ts[i] - target_ns)
                                              : (target_ns - entry_ts[i]);
                    if (diff < best_diff) {
                        best_diff = diff;
                        idx = i;
                        if (diff == 0)
                            break;
                    }
                }
            }
            uint64_t log_ts = 0;
            if (!reader.readPayload(vi, lens, idx, payload, log_ts))
                continue;
            uint64_t ts = 0;
            core::Tensor rgb;
            int w = 0, h = 0;
            if (!decode_vi_image_to_rgb(payload, vi.cam_encodings[lens], log_ts, ts, rgb, w, h))
                continue;
            on_frame(req.user_id, rgb);
        }
    }

    struct ViMcapRigReader::Impl {
        static constexpr size_t kPrefetchSlots = 4;

        struct PrefetchedPair {
            size_t pair_cursor = 0;
            double pair_timestamp_s = 0.0;
            RigVideoFrame frame;
        };

        std::shared_ptr<const ViMcapMetadata> meta;
        UnifiedFrameReader reader;
        int processing_width = 1920;
        std::stop_token stop;
        tbb::task_arena pair_arena{2};
        std::array<uint64_t, 2> decoded_counts{0, 0};

        std::mutex queue_mutex;
        std::condition_variable queue_cv;
        std::deque<PrefetchedPair> queue;
        size_t next_cursor = 0;
        uint64_t seek_epoch = 0;
        bool worker_started = false;
        bool worker_stop = false;
        bool eof = false;
        std::exception_ptr worker_error;
        std::jthread prefetch_thread;

        Impl(std::shared_ptr<const ViMcapMetadata> m, int proc_w, std::stop_token st)
            : meta(std::move(m)),
              reader(*meta),
              processing_width(proc_w),
              stop(std::move(st)) {}

        ~Impl() {
            stopWorker();
        }

        void stopWorker() noexcept {
            {
                std::lock_guard lock(queue_mutex);
                worker_stop = true;
            }
            queue_cv.notify_all();
            if (prefetch_thread.joinable())
                prefetch_thread.join();
        }

        bool decodePairAt(const size_t pair_idx, RigVideoFrame& output) {
            output = {};
            const auto& pair = meta->pairs[pair_idx];
            const std::array<size_t, 2> entry_indices{pair.cam0_entry_idx, pair.cam1_entry_idx};
            const std::array<uint64_t, 2> pair_ts{pair.cam0_ts_ns, pair.cam1_ts_ns};
            std::array<uint64_t, 2> resolved_ts{pair.cam0_ts_ns, pair.cam1_ts_ns};

            std::array<bool, 2> ok{false, false};
            std::array<std::exception_ptr, 2> errs{};
            auto decode_lens = [&](const size_t lens) {
                try {
                    const auto t0 = std::chrono::steady_clock::now();
                    std::vector<uint8_t> payload;
                    uint64_t log_ts_actual = 0;
                    if (!reader.readPayload(*meta, lens, entry_indices[lens], payload, log_ts_actual))
                        return;
                    uint64_t header_ts = 0;
                    core::Tensor full_rgb;
                    int w = 0, h = 0;
                    if (!decode_vi_image_to_rgb(payload, meta->cam_encodings[lens], log_ts_actual,
                                                header_ts, full_rgb, w, h)) {
                        return;
                    }
                    resolved_ts[lens] = resolve_frame_timestamp_ns(header_ts, log_ts_actual);

                    const int out_w = (processing_width > 0 && processing_width < w) ? processing_width : w;
                    const int out_h = (out_w == w) ? h : std::max(2, (h * out_w) / w);
                    auto& vf = output.cameras[lens];
                    vf.rgb = (out_w == w && out_h == h)
                                 ? std::move(full_rgb)
                                 : resize_rgb_bilinear(full_rgb.ptr<uint8_t>(), w, h, out_w, out_h);
                    const int pw = std::min(640, out_w);
                    const int ph = std::max(2, (out_h * pw) / out_w);
                    vf.preview_rgb = (pw == out_w && ph == out_h)
                                         ? vf.rgb
                                         : resize_rgb_bilinear(vf.rgb.ptr<uint8_t>(), out_w, out_h, pw, ph);
                    const uint64_t ts_use = resolved_ts[lens];
                    vf.timestamp = std::max(0.0, safe_signed_diff_seconds(ts_use, meta->start_time_ns));
                    vf.source_pts = clamp_u64_to_i64(ts_use);
                    vf.source_time_base_num = 1;
                    vf.source_time_base_den = 1000000000;
                    vf.source_image_width = w;
                    vf.source_image_height = h;
                    vf.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    vf.counters.decoded_frames = ++decoded_counts[lens];
                    vf.counters.cpu_frames = decoded_counts[lens];
                    ok[lens] = true;
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): capture worker exception to rethrow after tbb::parallel_invoke
                    errs[lens] = std::current_exception();
                }
            };
            pair_arena.execute([&] {
                tbb::parallel_invoke([&] { decode_lens(0); }, [&] { decode_lens(1); });
            });
            if (errs[0])
                std::rethrow_exception(errs[0]);
            if (errs[1])
                std::rethrow_exception(errs[1]);
            if (!ok[0] || !ok[1]) {
                LOG_WARN("Skipping corrupt/unreadable VI frame pair {} at t={:.3f}s", pair.pair_index, pair.timestamp_s);
                return false;
            }

            output.pair_index = pair.pair_index;
            output.reader_source_frame_index = pair.pair_index;
            output.timestamp = output.cameras[0].timestamp;
            output.source_in_rig_clock_ns = {clamp_u64_to_i64(resolved_ts[0]), clamp_u64_to_i64(resolved_ts[1])};
            output.pair_skew_ns = safe_signed_diff_ns(resolved_ts[1], resolved_ts[0]);
            return true;
        }

        void prefetchLoop() {
            std::stop_callback wake_on_stop(stop, [this] {
                std::lock_guard lock(queue_mutex);
                queue_cv.notify_all();
            });
            try {
                for (;;) {
                    size_t idx = 0;
                    uint64_t epoch = 0;
                    {
                        std::unique_lock lock(queue_mutex);
                        queue_cv.wait(lock, [this] {
                            return worker_stop || stop.stop_requested() ||
                                   (queue.size() < kPrefetchSlots && next_cursor < meta->pairs.size());
                        });
                        if (worker_stop || stop.stop_requested())
                            break;
                        if (next_cursor >= meta->pairs.size()) {
                            eof = true;
                            queue_cv.notify_all();
                            continue;
                        }
                        idx = next_cursor++;
                        epoch = seek_epoch;
                    }

                    RigVideoFrame decoded;
                    if (!decodePairAt(idx, decoded)) {
                        std::lock_guard lock(queue_mutex);
                        if (epoch == seek_epoch && next_cursor >= meta->pairs.size()) {
                            eof = true;
                            queue_cv.notify_all();
                        }
                        continue;
                    }

                    {
                        std::lock_guard lock(queue_mutex);
                        if (epoch == seek_epoch) {
                            queue.push_back(PrefetchedPair{idx, meta->pairs[idx].timestamp_s, std::move(decoded)});
                            if (next_cursor >= meta->pairs.size())
                                eof = true;
                            queue_cv.notify_all();
                        }
                    }
                }
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): propagate background prefetch exception cleanly to consumer next()
                std::lock_guard lock(queue_mutex);
                worker_error = std::current_exception();
                worker_stop = true;
                queue_cv.notify_all();
            }
        }

        void ensureWorkerStartedLocked() {
            if (worker_started)
                return;
            worker_started = true;
            if (next_cursor >= meta->pairs.size()) {
                eof = true;
                return;
            }
            prefetch_thread = std::jthread([this] { prefetchLoop(); });
        }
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
        const size_t target = size_t(it - d.meta->pairs.begin());
        {
            std::lock_guard lock(d.queue_mutex);
            ++d.seek_epoch;
            d.queue.clear();
            d.next_cursor = target;
            d.eof = (target >= d.meta->pairs.size());
        }
        d.queue_cv.notify_all();
    }

    bool ViMcapRigReader::next(RigVideoFrame& output, const double minimum_timestamp) {
        auto& d = *impl_;
        std::stop_callback wake_on_stop(d.stop, [&d] {
            std::lock_guard lock(d.queue_mutex);
            d.queue_cv.notify_all();
        });

        for (;;) {
            output = {};
            if (d.stop.stop_requested())
                return false;
            std::unique_lock lock(d.queue_mutex);
            if (!d.worker_started) {
                while (d.next_cursor < d.meta->pairs.size() &&
                       d.meta->pairs[d.next_cursor].timestamp_s < minimum_timestamp) {
                    ++d.next_cursor;
                }
                d.ensureWorkerStartedLocked();
            } else if (d.queue.empty() && d.next_cursor < d.meta->pairs.size() &&
                       d.meta->pairs[d.next_cursor].timestamp_s < minimum_timestamp) {
                while (d.next_cursor < d.meta->pairs.size() &&
                       d.meta->pairs[d.next_cursor].timestamp_s < minimum_timestamp) {
                    ++d.next_cursor;
                }
                if (d.next_cursor >= d.meta->pairs.size())
                    d.eof = true;
                d.queue_cv.notify_all();
            }

            d.queue_cv.wait(lock, [&d] {
                return d.stop.stop_requested() || d.worker_error != nullptr || !d.queue.empty() || d.eof ||
                       d.worker_stop;
            });
            if (d.stop.stop_requested())
                return false;
            if (d.worker_error) {
                auto err = d.worker_error;
                d.worker_error = nullptr;
                std::rethrow_exception(err);
            }
            if (d.queue.empty())
                return false;

            auto item = std::move(d.queue.front());
            d.queue.pop_front();
            if (item.pair_timestamp_s < minimum_timestamp) {
                while (!d.queue.empty() && d.queue.front().pair_timestamp_s < minimum_timestamp)
                    d.queue.pop_front();
                if (d.queue.empty() && d.next_cursor < d.meta->pairs.size() &&
                    d.meta->pairs[d.next_cursor].timestamp_s < minimum_timestamp) {
                    while (d.next_cursor < d.meta->pairs.size() &&
                           d.meta->pairs[d.next_cursor].timestamp_s < minimum_timestamp) {
                        ++d.next_cursor;
                    }
                    if (d.next_cursor >= d.meta->pairs.size())
                        d.eof = true;
                }
                d.queue_cv.notify_all();
                continue;
            }
            d.queue_cv.notify_all();
            output = std::move(item.frame);
            return true;
        }
    }

    struct ViMcapMonoReader::Impl {
        std::shared_ptr<const ViMcapMetadata> meta;
        UnifiedFrameReader reader;
        size_t lens = 0;
        int out_width = 0;
        int out_height = 0;
        int preview_max_width = 640;
        bool retain_cpu_preview = true;
        std::stop_token stop;
        size_t cursor = 0;
        uint64_t decoded_count = 0;

        Impl(std::shared_ptr<const ViMcapMetadata> m, const size_t l, const int max_w,
             const int preview_w, const bool retain_preview, std::stop_token st)
            : meta(std::move(m)),
              reader(*meta),
              lens(l < meta->camera_count ? l : 0),
              preview_max_width(std::max(32, preview_w)),
              retain_cpu_preview(retain_preview),
              stop(std::move(st)) {
            const int src_w = meta->cameras[lens].width;
            const int src_h = meta->cameras[lens].height;
            out_width = (max_w > 0 && src_w > max_w) ? max_w : src_w;
            out_height = (out_width == src_w || src_w <= 0)
                             ? src_h
                             : std::max(2, int(std::lround(double(src_h) * double(out_width) / double(src_w))));
        }
    };

    ViMcapMonoReader::ViMcapMonoReader(std::shared_ptr<const ViMcapMetadata> metadata,
                                       const size_t lens,
                                       const int max_width,
                                       const int preview_max_width,
                                       const bool retain_cpu_preview,
                                       std::stop_token stop)
        : impl_(std::make_unique<Impl>(std::move(metadata), lens, max_width,
                                       preview_max_width, retain_cpu_preview, std::move(stop))) {}

    ViMcapMonoReader::~ViMcapMonoReader() = default;

    void ViMcapMonoReader::seek(const double timestamp) {
        auto& d = *impl_;
        const auto it = std::lower_bound(d.meta->pairs.begin(), d.meta->pairs.end(), timestamp,
                                         [](const ViMcapFramePair& p, double t) { return p.timestamp_s < t; });
        d.cursor = size_t(it - d.meta->pairs.begin());
    }

    bool ViMcapMonoReader::next(VideoFrame& output, const double minimum_timestamp) {
        auto& d = *impl_;
        output = {};
        std::vector<uint8_t> payload;
        while (!d.stop.stop_requested() && d.cursor < d.meta->pairs.size()) {
            const size_t idx = d.cursor++;
            const auto& pair = d.meta->pairs[idx];
            if (pair.timestamp_s + 1e-6 < minimum_timestamp)
                continue;
            const auto t0 = std::chrono::steady_clock::now();
            const size_t entry_idx = d.lens == 0 ? pair.cam0_entry_idx : pair.cam1_entry_idx;
            uint64_t log_ts = 0;
            if (!d.reader.readPayload(*d.meta, d.lens, entry_idx, payload, log_ts))
                continue;
            uint64_t header_ts = 0;
            core::Tensor full_rgb;
            int w = 0, h = 0;
            if (!decode_vi_image_to_rgb(payload, d.meta->cam_encodings[d.lens], log_ts,
                                        header_ts, full_rgb, w, h)) {
                continue;
            }
            const int target_w = d.out_width > 0 ? d.out_width : w;
            const int target_h = d.out_height > 0 ? d.out_height : h;
            output.rgb = (target_w == w && target_h == h)
                             ? std::move(full_rgb)
                             : resize_rgb_bilinear(full_rgb.ptr<uint8_t>(), w, h, target_w, target_h);
            if (d.retain_cpu_preview) {
                const int pw = std::min(d.preview_max_width, target_w);
                const int ph = std::max(2, (target_h * pw) / std::max(1, target_w));
                output.preview_rgb = (pw == target_w && ph == target_h)
                                         ? output.rgb
                                         : resize_rgb_bilinear(output.rgb.ptr<uint8_t>(), target_w, target_h, pw, ph);
            }
            const uint64_t resolved = resolve_frame_timestamp_ns(header_ts, log_ts);
            output.timestamp = std::max(0.0, safe_signed_diff_seconds(resolved, d.meta->start_time_ns));
            if (output.timestamp + 1e-6 < minimum_timestamp)
                continue;
            const int64_t pts_i64 = clamp_u64_to_i64(resolved);
            output.source_pts = pts_i64;
            output.source_best_effort_pts = pts_i64;
            output.source_dts = pts_i64;
            output.source_time_base_num = 1;
            output.source_time_base_den = 1000000000;
            output.source_stream_index = int(d.lens);
            output.source_image_width = w;
            output.source_image_height = h;
            output.reader_source_frame_index = pair.pair_index;
            output.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            output.counters.decoded_frames = ++d.decoded_count;
            output.counters.cpu_frames = d.decoded_count;
            return true;
        }
        return false;
    }

    int ViMcapMonoReader::width() const noexcept { return impl_->out_width; }
    int ViMcapMonoReader::height() const noexcept { return impl_->out_height; }
    double ViMcapMonoReader::fps() const noexcept { return impl_->meta->native_fps; }
    double ViMcapMonoReader::duration() const noexcept { return impl_->meta->duration_seconds; }

} // namespace lfs::slam
