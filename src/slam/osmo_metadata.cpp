/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "osmo_metadata.hpp"
#include "dji_wire.hpp"
#include "io/video/ffmpeg_logging.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
}
namespace lfs::slam::osmo {
    using dji::Field;
    using dji::field;
    using dji::fields;
    using dji::readFloat;
    static std::vector<Field> fs(std::string_view x, unsigned n) {
        std::vector<Field> r;
        for (auto f : fields(x))
            if (f.number == n)
                r.push_back(f);
        return r;
    }
    static std::string str(std::string_view x, unsigned n) {
        auto value = field(x, n);
        if (value.number && value.wire != 2)
            throw std::runtime_error("Osmo metadata string has wrong wire type");
        return std::string(value.bytes);
    }
    static uint64_t u(std::string_view x, unsigned n) {
        auto value = field(x, n);
        if (value.number && value.wire != 0)
            throw std::runtime_error("Osmo metadata integer has wrong wire type");
        return value.integer;
    }
    static float f(std::string_view x, unsigned n) {
        auto q = field(x, n);
        if (!q.number)
            return 0;
        if (q.wire != 5)
            throw std::runtime_error("Osmo metadata float has wrong wire type");
        const float value = static_cast<float>(readFloat(q.bytes));
        if (!std::isfinite(value))
            throw std::runtime_error("non-finite Osmo metadata float");
        return value;
    }
    static float f32(std::string_view bytes) {
        const float value = static_cast<float>(readFloat(bytes));
        if (!std::isfinite(value))
            throw std::runtime_error("non-finite Osmo metadata float");
        return value;
    }
    static std::vector<float> packed(std::string_view x, unsigned n) {
        std::vector<float> result;
        for (auto q : fs(x, n)) {
            if (q.wire == 5) {
                result.push_back(f32(q.bytes));
            } else if (q.wire == 2) {
                if (q.bytes.size() % 4 != 0)
                    throw std::runtime_error("Osmo metadata packed float length is not divisible by four");
                for (size_t i = 0; i < q.bytes.size(); i += 4)
                    result.push_back(f32(q.bytes.substr(i, 4)));
            } else {
                throw std::runtime_error("Osmo metadata packed float has wrong wire type");
            }
        }
        return result;
    }
    bool is_supported_schema(const std::string_view schema) {
        return schema == "dvtm_oq101.proto" || schema == "dvtm_OQ102.proto";
    }

    static Quaternion quat(std::string_view x) {
        Quaternion result;
        bool any = false;
        for (auto q : fields(x)) {
            if (q.number < 1 || q.number > 4)
                continue;
            if (q.wire != 5)
                throw std::runtime_error("Osmo quaternion component has wrong wire type");
            any = true;
        }
        if (!any)
            return result;
        result.w = f(x, 1);
        result.x = f(x, 2);
        result.y = f(x, 3);
        result.z = f(x, 4);
        // Proto3 omits default 0.0f fields (e.g., identity quaternion (1,0,0,0) encodes only w=1).
        const double norm_sq = double(result.w) * result.w + double(result.x) * result.x +
                               double(result.y) * result.y + double(result.z) * result.z;
        result.present = std::isfinite(norm_sq) && norm_sq > 0.25 && norm_sq < 2.25;
        return result;
    }
    static const char* kind(unsigned n) {
        static const char* k[] = {"", "native_refine_slave", "native_refine_master", "native_refine_far_slave", "native_refine_far_master", "lens_guards_slave", "lens_guards_master", "water_proof_above_water_slave", "water_proof_above_water_master", "water_proof_under_water_slave", "water_proof_under_water_master", "native_slave", "native_master", "native_refine_far_07_slave", "native_refine_far_07_master", "native_refine_far_09_slave", "native_refine_far_09_master", "native_refine_far_11_slave", "native_refine_far_11_master", "native_refine_far_12_5_slave", "native_refine_far_12_5_master", "native_refine_far_14_slave", "native_refine_far_14_master", "native_refine_far_16_slave", "native_refine_far_16_master"};
        return n < 25 ? k[n] : "unknown";
    }
    static DewarpProfile dewarp(unsigned slot, std::string_view x) {
        DewarpProfile d;
        d.schema_slot = slot;
        d.kind = kind(slot);
        d.present = true;
        d.fx = f(x, 1);
        d.fy = f(x, 2);
        d.cx = f(x, 3);
        d.cy = f(x, 4);
        d.has_intrinsics = field(x, 1).number && field(x, 2).number && field(x, 3).number && field(x, 4).number;
        d.k1 = f(x, 5);
        d.k2 = f(x, 6);
        d.k3 = f(x, 7);
        d.k4 = f(x, 8);
        d.k5 = f(x, 15);
        d.k6 = f(x, 16);
        d.k7 = f(x, 17);
        d.k8 = f(x, 18);
        d.k9 = f(x, 19);
        for (unsigned i = 0; i < d.distortion_present.size(); ++i)
            d.distortion_present[i] = field(x, i < 4 ? i + 5 : i + 11).number != 0;
        d.has_distortion = std::any_of(d.distortion_present.begin(), d.distortion_present.end(), [](bool present) { return present; });
        d.xi = f(x, 9);
        d.width = f(x, 10);
        d.height = f(x, 11);
        d.yaw = f(x, 12);
        d.pitch = f(x, 13);
        d.roll = f(x, 14);
        d.lens_model = f(x, 24);
        d.temperature = f(x, 25);
        d.p = packed(x, 20);
        d.q = packed(x, 21);
        d.occlusion_pt_x = packed(x, 22);
        d.occlusion_pt_y = packed(x, 23);
        auto a = field(x, 26);
        if (a.number) {
            d.cam_imu_extri_q = quat(a.bytes);
            d.has_cam_imu_extri_q = d.cam_imu_extri_q.present;
        }
        a = field(x, 28);
        if (a.number) {
            d.cam_extri_q = quat(a.bytes);
            d.has_cam_extri_q = d.cam_extri_q.present;
        }
        d.tangent_coeff = packed(x, 27);
        d.cam_imu_cali_enable = u(x, 29) != 0;
        return d;
    }
    static bool parseRationalPair(std::string_view msg, uint32_t& num_out, uint32_t& den_out) {
        std::vector<uint64_t> values;
        for (const auto& fld : fields(msg)) {
            if (fld.number != 1)
                continue;
            if (fld.wire == 0) {
                values.push_back(fld.integer);
            } else if (fld.wire == 2) {
                size_t offset = 0;
                while (offset < fld.bytes.size() && values.size() < 4)
                    values.push_back(dji::varint(fld.bytes, offset));
            }
        }
        if (values.size() < 2 || values[0] == 0 || values[1] == 0)
            return false;
        uint64_t num = values[0];
        uint64_t den = values[1];
        while ((num > std::numeric_limits<uint32_t>::max() || den > std::numeric_limits<uint32_t>::max()) &&
               num > 1 && den > 1) {
            num >>= 1;
            den >>= 1;
        }
        if (num == 0 || den == 0 ||
            num > std::numeric_limits<uint32_t>::max() ||
            den > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        num_out = static_cast<uint32_t>(num);
        den_out = static_cast<uint32_t>(den);
        return true;
    }
    static std::optional<OsmoFrameExposure> parseCameraExposure(std::string_view cam,
                                                                const double time_s,
                                                                const int64_t pts) {
        OsmoFrameExposure exp;
        exp.time_s = time_s;
        exp.pts = pts;

        // cam.f3.f1: discrete ISO (float32).
        const auto iso_msg = field(cam, 3);
        if (iso_msg.number && iso_msg.wire == 2 && !iso_msg.bytes.empty()) {
            const auto iso_f = field(iso_msg.bytes, 1);
            if (iso_f.number && iso_f.wire == 5) {
                const double v = dji::readFloat(iso_f.bytes);
                if (std::isfinite(v) && v > 0.0 && v < 1e7)
                    exp.discrete_iso = v;
            }
        }

        // cam.f19.f3.f5: exact continuous sensor gain relative to base ISO 100.
        const auto gain_msg = field(cam, 19);
        if (gain_msg.number && gain_msg.wire == 2 && !gain_msg.bytes.empty()) {
            const auto sub3 = field(gain_msg.bytes, 3);
            if (sub3.number && sub3.wire == 2 && !sub3.bytes.empty()) {
                const auto g_f = field(sub3.bytes, 5);
                if (g_f.number && g_f.wire == 5) {
                    const double g = dji::readFloat(g_f.bytes);
                    if (std::isfinite(g) && g > 0.0 && g < 1e5)
                        exp.sensor_gain = g;
                }
            }
        }
        if (exp.sensor_gain > 0.0) {
            const double cont_iso = exp.sensor_gain * 100.0;
            if (exp.discrete_iso > 0.0) {
                exp.iso = (cont_iso >= 0.5 * exp.discrete_iso && cont_iso <= 2.0 * exp.discrete_iso)
                              ? cont_iso
                              : exp.discrete_iso;
            } else {
                exp.iso = cont_iso;
            }
        } else {
            exp.iso = exp.discrete_iso;
        }

        // cam.f4.f1: shutter exposure rational [num, den].
        const auto shutter_msg = field(cam, 4);
        if (shutter_msg.number && shutter_msg.wire == 2 && !shutter_msg.bytes.empty()) {
            if (parseRationalPair(shutter_msg.bytes, exp.exposure_num, exp.exposure_den)) {
                const double t_s = double(exp.exposure_num) / double(exp.exposure_den);
                if (std::isfinite(t_s) && t_s > 0.0 && t_s <= 60.0) {
                    exp.exposure_time_s = t_s;
                } else {
                    exp.exposure_num = 0;
                    exp.exposure_den = 0;
                }
            }
        }

        // cam.f10.f1: aperture f-number rational [num, den].
        const auto aperture_msg = field(cam, 10);
        if (aperture_msg.number && aperture_msg.wire == 2 && !aperture_msg.bytes.empty()) {
            if (parseRationalPair(aperture_msg.bytes, exp.f_number_num, exp.f_number_den)) {
                const double fno = double(exp.f_number_num) / double(exp.f_number_den);
                if (std::isfinite(fno) && fno >= 0.5 && fno <= 64.0) {
                    exp.f_number = fno;
                } else {
                    exp.f_number_num = 0;
                    exp.f_number_den = 0;
                }
            }
        }

        // cam.f8.f1: AE exposure bias (EV steps).
        const auto bias_msg = field(cam, 8);
        if (bias_msg.number && bias_msg.wire == 2 && !bias_msg.bytes.empty()) {
            const auto bias_f = field(bias_msg.bytes, 1);
            if (bias_f.number && bias_f.wire == 5) {
                const double b = dji::readFloat(bias_f.bytes);
                if (std::isfinite(b) && std::abs(b) <= 16.0) {
                    exp.exposure_bias_ev = b;
                    exp.has_exposure_bias = true;
                }
            }
        }

        // cam.f6.f1: white-balance color temperature (Kelvin).
        const auto ct_msg = field(cam, 6);
        if (ct_msg.number && ct_msg.wire == 2 && !ct_msg.bytes.empty()) {
            const auto ct_f = field(ct_msg.bytes, 1);
            if (ct_f.number && ct_f.wire == 0 && ct_f.integer >= 1000 && ct_f.integer <= 30000)
                exp.color_temp_k = static_cast<uint32_t>(ct_f.integer);
        }

        return exp.hasExposure() ? std::optional<OsmoFrameExposure>(exp) : std::nullopt;
    }
    OsmoMetadata parse(std::string_view packet, int stream_index, const OsmoMetadata* context) {
        OsmoMetadata o;
        o.metadata_stream_index = stream_index;
        auto top = fields(packet);
        const auto clip_field = field(packet, 1);
        if (clip_field.number) {
            if (clip_field.wire != 2)
                throw std::runtime_error("Osmo ProductMeta clip has wrong wire type");
            const auto clip = clip_field.bytes;
            const auto header_field = field(clip, 1);
            if (!header_field.number || header_field.wire != 2)
                throw std::runtime_error("Osmo ProductMeta clip header is missing or malformed");
            const auto head = header_field.bytes;
            o.schema = str(head, 1);
            if (!is_supported_schema(o.schema))
                throw std::runtime_error("unsupported Osmo metadata schema");
            o.library_version = str(head, 2);
            o.product_version = str(head, 3);
            o.serial = str(head, 5);
            o.firmware = str(head, 6);
            o.product = str(head, 10);
            o.clip_timestamp_us = u(head, 9);
            o.has_clip_timestamp = field(head, 9).number;
            if (o.schema == "dvtm_OQ102.proto") {
                const auto readout_f = field(clip, 4);
                if (readout_f.number && readout_f.wire == 2 && !readout_f.bytes.empty() &&
                    field(readout_f.bytes, 1).number) {
                    o.sensor_readout_time = u(readout_f.bytes, 1);
                    o.has_sensor_readout = o.sensor_readout_time > 0;
                }
                const auto dir_f = field(clip, 5);
                if (dir_f.number && dir_f.wire == 2 && !dir_f.bytes.empty() &&
                    field(dir_f.bytes, 1).number) {
                    const uint64_t dir = u(dir_f.bytes, 1);
                    if (dir < 8) {
                        o.sensor_read_direction = static_cast<unsigned>(dir);
                        o.has_sensor_read_direction = true;
                    }
                }
                o.imu_sampling_rate_hz = unsigned(u(field(clip, 8).bytes, 1));
                o.has_sensor_fps = field(field(clip, 9).bytes, 1).number != 0;
                if (o.has_sensor_fps)
                    o.sensor_fps = f(field(clip, 9).bytes, 1);
                const auto offset_f = field(clip, 10);
                if (offset_f.number && offset_f.wire == 2 && !offset_f.bytes.empty() &&
                    field(offset_f.bytes, 1).number) {
                    o.sensor_timestamp_offset_us = static_cast<int64_t>(u(offset_f.bytes, 1));
                    o.has_sensor_timestamp_offset = true;
                }
                const auto line_f = field(clip, 11);
                if (line_f.number && line_f.wire == 2 && !line_f.bytes.empty() &&
                    field(line_f.bytes, 1).number) {
                    o.sensor_line_time_ns = u(line_f.bytes, 1);
                    o.has_sensor_line_time = o.sensor_line_time_ns > 0;
                }
                o.sensor_width = unsigned(u(field(clip, 12).bytes, 1));
                o.sensor_height = unsigned(u(field(clip, 12).bytes, 2));
            } else {
                const auto readout_f = field(clip, 4);
                o.has_sensor_readout =
                    readout_f.number && readout_f.wire == 2 && !readout_f.bytes.empty() &&
                    field(readout_f.bytes, 1).number;
                const auto dir_f = field(clip, 5);
                if (dir_f.number && dir_f.wire == 2 && !dir_f.bytes.empty() &&
                    field(dir_f.bytes, 1).number) {
                    const uint64_t dir = u(dir_f.bytes, 1);
                    if (dir < 8) {
                        o.sensor_read_direction = static_cast<unsigned>(dir);
                        o.has_sensor_read_direction = true;
                    }
                }
                o.has_focal_length = field(field(clip, 8).bytes, 1).number;
                o.has_sensor_fps = field(field(clip, 11).bytes, 1).number;
                o.digital_focal_length = f(field(clip, 8).bytes, 1);
                o.sensor_fps = f(field(clip, 11).bytes, 1);
                o.sensor_width = unsigned(u(field(clip, 14).bytes, 1));
                o.sensor_height = unsigned(u(field(clip, 14).bytes, 2));
                if (o.has_sensor_readout)
                    o.sensor_readout_time = u(readout_f.bytes, 1);
                o.eis_status = unsigned(u(field(clip, 9).bytes, 1));
                o.imu_sampling_rate_hz = unsigned(u(field(clip, 10).bytes, 1));
                const auto coefficients = packed(field(clip, 3).bytes, 1);
                o.has_clip_distortion = coefficients.size() == 4;
                if (o.has_clip_distortion)
                    for (size_t i = 0; i < 4; ++i)
                        o.clip_distortion[i] = coefficients[i];
            }
            const double max_readout_s =
                (o.has_sensor_fps && std::isfinite(o.sensor_fps) && o.sensor_fps > 1.0f)
                    ? (1.0 / double(o.sensor_fps))
                    : 0.25;
            const double from_line_s =
                (o.has_sensor_line_time && o.sensor_height > 0)
                    ? double(o.sensor_line_time_ns) * double(o.sensor_height) * 1e-9
                    : 0.0;
            const double from_readout_s =
                (o.has_sensor_readout && o.sensor_readout_time > 0)
                    ? double(o.sensor_readout_time) * 1e-9
                    : 0.0;
            for (const double sec : {from_line_s, from_readout_s}) {
                if (std::isfinite(sec) && sec > 0.0 && sec <= max_readout_s) {
                    o.sensor_readout_seconds = sec;
                    o.has_sensor_readout_seconds = true;
                    break;
                }
            }
        } else {
            if (!context || !is_supported_schema(context->schema))
                throw std::runtime_error("Osmo frame metadata requires validated stream context");
            if (stream_index >= 0 && context->metadata_stream_index >= 0 &&
                stream_index != context->metadata_stream_index)
                throw std::runtime_error("Osmo metadata context belongs to a different container stream");
            o = *context;
            o.metadata_stream_index = stream_index;
            o.unknown_top_fields.clear();
            o.has_frame_sequence = false;
            o.has_frame_timestamp = false;
            o.frame_sequence = 0;
            o.frame_timestamp_us = 0;
            o.stream_id = 0;
            o.camera_attitude = Quaternion{};
            o.camera_acc = {};
            o.has_camera_attitude = false;
            o.has_camera_acc = false;
            o.frame_exposure.reset();
        }
        if (context && clip_field.number && o.schema != context->schema)
            throw std::runtime_error("Osmo metadata schema disagrees with stream context");
        const auto stream_field = field(packet, 2);
        if (stream_field.number) {
            if (stream_field.wire != 2)
                throw std::runtime_error("Osmo ProductMeta stream has wrong wire type");
            auto pano = field(stream_field.bytes, o.schema == "dvtm_OQ102.proto" ? 5u : 6u);
            if ((!pano.number || pano.bytes.empty()) && o.schema == "dvtm_OQ102.proto")
                pano = field(stream_field.bytes, 6u);
            if (pano.number && pano.wire != 2)
                throw std::runtime_error("Osmo dewarp container has wrong wire type");
            if (pano.number && !pano.bytes.empty()) {
                std::vector<unsigned> packet_slots;
                for (auto q : fields(pano.bytes)) {
                    if (q.wire != 2)
                        throw std::runtime_error("Osmo dewarp profile has wrong wire type");
                    if (std::find(packet_slots.begin(), packet_slots.end(), q.number) != packet_slots.end())
                        throw std::runtime_error("Osmo dewarp profile schema slot is duplicated in one packet");
                    packet_slots.push_back(q.number);
                    auto profile = dewarp(q.number, q.bytes);
                    const auto existing = std::find_if(o.dewarp_profiles.begin(), o.dewarp_profiles.end(),
                                                       [&](const auto& value) { return value.schema_slot == profile.schema_slot; });
                    if (existing != o.dewarp_profiles.end())
                        *existing = std::move(profile);
                    else
                        o.dewarp_profiles.push_back(std::move(profile));
                }
            }
        }
        const auto frame_field = field(packet, 3);
        if (frame_field.number) {
            if (frame_field.wire != 2)
                throw std::runtime_error("Osmo ProductMeta frame has wrong wire type");
            const auto frame = frame_field.bytes;
            const auto header = field(frame, 1);
            if (header.number && header.wire != 2)
                throw std::runtime_error("Osmo frame header has wrong wire type");
            const auto fh = header.bytes;
            o.has_frame_sequence = field(fh, 1).number;
            o.has_frame_timestamp = field(fh, 2).number;
            o.frame_sequence = u(fh, 1);
            o.frame_timestamp_us = u(fh, 2);
            o.stream_id = unsigned(u(fh, 3));
            const auto camera = field(frame, 2);
            if (camera.number && camera.wire != 2)
                throw std::runtime_error("Osmo camera frame has wrong wire type");
            const auto cam = camera.bytes;
            const unsigned att_field = (o.schema == "dvtm_OQ102.proto") ? 22u : 9u;
            const unsigned acc_field = (o.schema == "dvtm_OQ102.proto") ? 23u : 10u;
            const auto attitude = field(cam, att_field);
            if (attitude.number) {
                if (attitude.wire != 2)
                    throw std::runtime_error("Osmo attitude has wrong wire type");
                o.camera_attitude = quat(attitude.bytes);
                o.has_camera_attitude = o.camera_attitude.present;
            }
            const auto acceleration = field(cam, acc_field);
            if (acceleration.number) {
                if (acceleration.wire != 2)
                    throw std::runtime_error("Osmo accelerometer has wrong wire type");
                const auto a = acceleration.bytes;
                for (int i = 0; i < 3; ++i)
                    o.camera_acc[i] = f(a, unsigned(i + 2));
                o.has_camera_acc = field(a, 2).number && field(a, 3).number && field(a, 4).number;
            }
            if (camera.number && !cam.empty()) {
                try {
                    o.frame_exposure = parseCameraExposure(cam, 0.0, std::numeric_limits<int64_t>::min());
                } catch (const std::exception& e) {
                    LOG_DEBUG("Osmo metadata: skipping malformed frame exposure: {}", e.what());
                    o.frame_exposure.reset();
                }
            }
        }
        for (auto q : top)
            if (q.number != 1 && q.number != 2 && q.number != 3)
                o.unknown_top_fields.push_back(q.number);
        for (const auto& d : o.dewarp_profiles)
            if (d.has_intrinsics && (!std::isfinite(d.fx) || !std::isfinite(d.fy) || !std::isfinite(d.cx) || !std::isfinite(d.cy)))
                throw std::runtime_error("non-finite Osmo dewarp calibration");
        return o;
    }

    std::string diagnostic_json(const OsmoMetadata& o) {
        nlohmann::json value = {
            {"stream_index", o.metadata_stream_index},
            {"schema", o.schema},
            {"product", o.product},
            {"profiles", o.dewarp_profiles.size()},
            {"has_frame_timestamp", o.has_frame_timestamp},
            {"frame_sequence", o.has_frame_sequence ? nlohmann::json(o.frame_sequence) : nlohmann::json(nullptr)},
            {"frame_timestamp_us", o.has_frame_timestamp ? nlohmann::json(o.frame_timestamp_us) : nlohmann::json(nullptr)},
            {"has_attitude", o.has_camera_attitude},
            {"has_accelerometer", o.has_camera_acc},
            {"quaternion_direction", "unknown"}};
        return value.dump();
    }

    std::string calibration_json(const OsmoMetadata& o) {
        using nlohmann::json;
        auto result = json::parse(diagnostic_json(o));
        result["dewarp_profiles"] = json::array();
        const auto quaternion = [](const Quaternion& q) -> json {
            if (!q.present)
                return nullptr;
            return {{"wxyz", {q.w, q.x, q.y, q.z}}, {"direction", q.direction}};
        };
        for (const auto& d : o.dewarp_profiles) {
            result["dewarp_profiles"].push_back({{"schema_slot", d.schema_slot}, {"kind", d.kind}, {"has_intrinsics", d.has_intrinsics}, {"fx", d.fx}, {"fy", d.fy}, {"cx", d.cx}, {"cy", d.cy}, {"width", d.width}, {"height", d.height}, {"lens_model", d.lens_model}, {"xi", d.xi}, {"k1_k2_k3_k4_k5_k6_k7_k8_k9", {d.k1, d.k2, d.k3, d.k4, d.k5, d.k6, d.k7, d.k8, d.k9}}, {"distortion_present", d.distortion_present}, {"p", d.p}, {"q", d.q}, {"occlusion_pt_x", d.occlusion_pt_x}, {"occlusion_pt_y", d.occlusion_pt_y}, {"tangent_coeff", d.tangent_coeff}, {"yaw_pitch_roll", {d.yaw, d.pitch, d.roll}}, {"temperature", d.temperature}, {"cam_extri_q", quaternion(d.cam_extri_q)}, {"cam_imu_extri_q", quaternion(d.cam_imu_extri_q)}, {"cam_imu_cali_enable", d.cam_imu_cali_enable}});
        }
        result["sensor_readout_time_raw"] = o.has_sensor_readout ? json(o.sensor_readout_time) : json(nullptr);
        result["sensor_line_time_ns"] = o.has_sensor_line_time ? json(o.sensor_line_time_ns) : json(nullptr);
        result["sensor_read_direction"] = o.has_sensor_read_direction ? json(o.sensor_read_direction) : json(nullptr);
        result["sensor_timestamp_offset_us"] =
            o.has_sensor_timestamp_offset ? json(o.sensor_timestamp_offset_us) : json(nullptr);
        result["sensor_readout_seconds"] =
            o.has_sensor_readout_seconds ? json(o.sensor_readout_seconds) : json(nullptr);
        result["sensor_fps"] = o.has_sensor_fps ? json(o.sensor_fps) : json(nullptr);
        result["sensor_dimensions"] = {o.sensor_width, o.sensor_height};
        result["imu_sampling_rate_hz"] = o.imu_sampling_rate_hz;
        result["camera_attitude"] = quaternion(o.camera_attitude);
        result["camera_acc_raw"] = o.has_camera_acc ? json(o.camera_acc) : json(nullptr);
        result["eis_status"] = o.eis_status;
        result["projection_validated"] = false;
        result["rig_extrinsics_validated"] = false;
        return result.dump();
    }

    namespace {
        constexpr double kStandardGravity = 9.80665;
        constexpr size_t kMaxTelemetryPackets = 500'000;
        constexpr size_t kMaxTelemetryPacketBytes = 16u * 1024u * 1024u;

        struct RawImuPoint {
            std::array<double, 3> gyro_radps{};
            std::array<double, 3> accel_mps2{};
        };

        struct RawImuBatch {
            double first_time_s = 0.0;
            std::vector<RawImuPoint> samples;
        };

        struct QuatBatch {
            double start_time_s = 0.0;
            std::vector<Eigen::Quaterniond> quats;
        };

        struct FrameAccelSample {
            double time_s = 0.0;
            Eigen::Vector3d accel_mps2 = Eigen::Vector3d::Zero();
        };

        double medianOf(std::vector<double> vals, const double fallback) {
            if (vals.empty())
                return fallback;
            const size_t mid = vals.size() / 2;
            std::nth_element(vals.begin(), vals.begin() + std::ptrdiff_t(mid), vals.end());
            return vals[mid];
        }

        std::optional<Eigen::Quaterniond> parseOptionalQuat(std::string_view bytes) {
            double w = 0.0, x = 0.0, y = 0.0, z = 0.0;
            bool any = false;
            for (const auto& fld : fields(bytes)) {
                if (fld.number < 1 || fld.number > 4 || fld.wire != 5)
                    continue;
                const double v = readFloat(fld.bytes);
                if (!std::isfinite(v))
                    return std::nullopt;
                if (fld.number == 1)
                    w = v;
                else if (fld.number == 2)
                    x = v;
                else if (fld.number == 3)
                    y = v;
                else if (fld.number == 4)
                    z = v;
                any = true;
            }
            if (!any)
                return std::nullopt;
            const double norm = std::sqrt(w * w + x * x + y * y + z * z);
            if (!std::isfinite(norm) || norm < 0.5 || norm > 1.5)
                return std::nullopt;
            return Eigen::Quaterniond(w / norm, x / norm, y / norm, z / norm);
        }

        std::optional<Eigen::Vector3d> interpolateFrameAccel(const std::vector<FrameAccelSample>& samples,
                                                             const double t_s,
                                                             const double max_gap_s) {
            if (samples.empty())
                return std::nullopt;
            const auto it = std::lower_bound(
                samples.begin(), samples.end(), t_s,
                [](const FrameAccelSample& s, const double t) { return s.time_s < t; });
            if (it == samples.begin()) {
                if (it->time_s - t_s > max_gap_s)
                    return std::nullopt;
                return it->accel_mps2;
            }
            if (it == samples.end()) {
                const auto& back = samples.back();
                if (t_s - back.time_s > max_gap_s)
                    return std::nullopt;
                return back.accel_mps2;
            }
            const auto prev = std::prev(it);
            const double span = it->time_s - prev->time_s;
            if (!(span > 1e-9))
                return it->accel_mps2;
            if (span > max_gap_s) {
                if (t_s - prev->time_s <= max_gap_s)
                    return prev->accel_mps2;
                if (it->time_s - t_s <= max_gap_s)
                    return it->accel_mps2;
                return std::nullopt;
            }
            const double u = std::clamp((t_s - prev->time_s) / span, 0.0, 1.0);
            return (1.0 - u) * prev->accel_mps2 + u * it->accel_mps2;
        }

        struct TelemetryAccumulator {
            std::string schema;
            std::string product;
            int metadata_stream_index = -1;
            unsigned nominal_imu_rate_hz = 0;
            bool has_clock_anchor = false;
            double anchor_pts_s = 0.0;
            uint64_t anchor_fts_us = 0;
            OsmoCamImuExtrinsics cam_imu_extrinsics{};
            double sensor_readout_seconds = 0.0;
            unsigned sensor_read_direction = 0;
            std::vector<RawImuBatch> raw_batches;
            std::vector<QuatBatch> quat_batches;
            std::vector<FrameAccelSample> frame_accels;
            std::vector<OsmoGpsSample> gps;
            std::vector<OsmoFrameExposure> exposures;

            double resolveHardwareTimeS(const uint64_t hw_ts_us, const double fallback_pts_s) const {
                if (!has_clock_anchor || hw_ts_us == 0)
                    return fallback_pts_s;
                const int64_t diff_us = static_cast<int64_t>(hw_ts_us) - static_cast<int64_t>(anchor_fts_us);
                const double t = anchor_pts_s + double(diff_us) * 1e-6;
                if (!std::isfinite(t) || std::abs(t - fallback_pts_s) > 10.0)
                    return fallback_pts_s;
                return t;
            }

            void ingest(const double pts_s, const std::string_view bytes,
                        const int64_t raw_pts = std::numeric_limits<int64_t>::min()) {
                if (bytes.empty() || !std::isfinite(pts_s))
                    return;
                try {
                    const auto top_clip = field(bytes, 1);
                    if (top_clip.number && top_clip.wire == 2) {
                        const auto head = field(top_clip.bytes, 1);
                        if (head.number && head.wire == 2) {
                            const auto s = str(head.bytes, 1);
                            if (is_supported_schema(s)) {
                                schema = s;
                                if (product.empty())
                                    product = str(head.bytes, 10);
                            }
                        }
                    }
                    if (!is_supported_schema(schema))
                        return;

                    if (!cam_imu_extrinsics.master_valid || !cam_imu_extrinsics.slave_valid) {
                        const auto stream_field = field(bytes, 2);
                        if (stream_field.number && stream_field.wire == 2) {
                            auto pano = field(stream_field.bytes, schema == "dvtm_OQ102.proto" ? 5u : 6u);
                            if ((!pano.number || pano.bytes.empty()) && schema == "dvtm_OQ102.proto")
                                pano = field(stream_field.bytes, 6u);
                            if (pano.number && pano.wire == 2 && !pano.bytes.empty()) {
                                std::vector<DewarpProfile> profiles;
                                for (const auto& q : fields(pano.bytes)) {
                                    if (q.wire == 2 && !q.bytes.empty())
                                        profiles.push_back(dewarp(q.number, q.bytes));
                                }
                                const auto extracted = extract_cam_imu_extrinsics(profiles);
                                if (extracted.master_valid && !cam_imu_extrinsics.master_valid) {
                                    cam_imu_extrinsics.master_valid = true;
                                    cam_imu_extrinsics.master_q = extracted.master_q;
                                }
                                if (extracted.slave_valid && !cam_imu_extrinsics.slave_valid) {
                                    cam_imu_extrinsics.slave_valid = true;
                                    cam_imu_extrinsics.slave_q = extracted.slave_q;
                                }
                            }
                        }
                    }

                    if (nominal_imu_rate_hz == 0 && top_clip.number && top_clip.wire == 2) {
                        const auto imu_meta =
                            (schema == "dvtm_OQ102.proto") ? field(top_clip.bytes, 8) : field(top_clip.bytes, 10);
                        if (imu_meta.number && imu_meta.wire == 2) {
                            const auto hz_f = field(imu_meta.bytes, 1);
                            if (hz_f.number && hz_f.wire == 0 && hz_f.integer >= 50 && hz_f.integer <= 5000)
                                nominal_imu_rate_hz = static_cast<unsigned>(hz_f.integer);
                        }
                    }
                    if (!(sensor_readout_seconds > 0.0) && top_clip.number && top_clip.wire == 2) {
                        const auto clip = top_clip.bytes;
                        const bool is_oq102 = (schema == "dvtm_OQ102.proto");
                        const auto dir_f = field(clip, 5);
                        if (dir_f.number && dir_f.wire == 2 && !dir_f.bytes.empty() &&
                            field(dir_f.bytes, 1).number) {
                            const uint64_t dir = u(dir_f.bytes, 1);
                            if (dir < 8)
                                sensor_read_direction = static_cast<unsigned>(dir);
                        }
                        const auto readout_f = field(clip, 4);
                        const uint64_t readout_ns =
                            (readout_f.number && readout_f.wire == 2 && !readout_f.bytes.empty() &&
                             field(readout_f.bytes, 1).number)
                                ? u(readout_f.bytes, 1)
                                : 0;
                        const auto fps_f = field(clip, is_oq102 ? 9u : 11u);
                        const float sensor_fps =
                            (fps_f.number && fps_f.wire == 2 && !fps_f.bytes.empty() &&
                             field(fps_f.bytes, 1).number)
                                ? f(fps_f.bytes, 1)
                                : 0.0f;
                        const double max_readout_s =
                            (std::isfinite(sensor_fps) && sensor_fps > 1.0f) ? (1.0 / double(sensor_fps)) : 0.25;
                        double from_line_s = 0.0;
                        if (is_oq102) {
                            const auto line_f = field(clip, 11);
                            const uint64_t line_ns =
                                (line_f.number && line_f.wire == 2 && !line_f.bytes.empty() &&
                                 field(line_f.bytes, 1).number)
                                    ? u(line_f.bytes, 1)
                                    : 0;
                            const unsigned rows = unsigned(u(field(clip, 12).bytes, 2));
                            if (line_ns > 0 && rows > 0)
                                from_line_s = double(line_ns) * double(rows) * 1e-9;
                        }
                        const double from_readout_s = readout_ns > 0 ? double(readout_ns) * 1e-9 : 0.0;
                        for (const double sec : {from_line_s, from_readout_s}) {
                            if (std::isfinite(sec) && sec > 0.0 && sec <= max_readout_s) {
                                sensor_readout_seconds = sec;
                                break;
                            }
                        }
                    }

                    const auto frame_field = field(bytes, 3);
                    if (!frame_field.number || frame_field.wire != 2)
                        return;
                    const auto frame = frame_field.bytes;

                    uint64_t fts_us = 0;
                    const auto fh_field = field(frame, 1);
                    if (fh_field.number && fh_field.wire == 2) {
                        const auto ts_f = field(fh_field.bytes, 2);
                        if (ts_f.number && ts_f.wire == 0 && ts_f.integer > 0)
                            fts_us = ts_f.integer;
                    }
                    if (!has_clock_anchor && fts_us > 0) {
                        has_clock_anchor = true;
                        anchor_pts_s = pts_s;
                        anchor_fts_us = fts_us;
                    }
                    const double frame_t_s = resolveHardwareTimeS(fts_us, pts_s);

                    // 1. Frame accelerometer (cam.10 on oq101, cam.23 on OQ102) in g -> m/s^2,
                    //    and per-frame camera exposure (ISO / continuous gain, shutter rational, aperture, AE bias).
                    const auto cam_field = field(frame, 2);
                    if (cam_field.number && cam_field.wire == 2) {
                        if (auto exp = parseCameraExposure(cam_field.bytes, pts_s, raw_pts)) {
                            if (exposures.empty() ||
                                exp->time_s > exposures.back().time_s + 1e-6 ||
                                (raw_pts != std::numeric_limits<int64_t>::min() &&
                                 raw_pts != exposures.back().pts)) {
                                exposures.push_back(*exp);
                            }
                        }
                        const unsigned acc_num = (schema == "dvtm_OQ102.proto") ? 23u : 10u;
                        const auto acc_field = field(cam_field.bytes, acc_num);
                        if (acc_field.number && acc_field.wire == 2) {
                            const auto ax_f = field(acc_field.bytes, 2);
                            const auto ay_f = field(acc_field.bytes, 3);
                            const auto az_f = field(acc_field.bytes, 4);
                            if (ax_f.number && ax_f.wire == 5 &&
                                ay_f.number && ay_f.wire == 5 &&
                                az_f.number && az_f.wire == 5) {
                                const double ax = readFloat(ax_f.bytes) * kStandardGravity;
                                const double ay = readFloat(ay_f.bytes) * kStandardGravity;
                                const double az = readFloat(az_f.bytes) * kStandardGravity;
                                if (std::isfinite(ax) && std::isfinite(ay) && std::isfinite(az)) {
                                    if (frame_accels.empty() || frame_t_s > frame_accels.back().time_s + 1e-6)
                                        frame_accels.push_back({frame_t_s, Eigen::Vector3d(ax, ay, az)});
                                }
                            }
                        }
                    }

                    // 2. Frame sensor block (frame.3): raw 1000 Hz IMU (f3.5), high-rate attitude (f3.2.1), GPS (f3.4).
                    const auto sensor_field = field(frame, 3);
                    if (sensor_field.number && sensor_field.wire == 2) {
                        const auto sensor = sensor_field.bytes;

                        // 2a. Raw 1000 Hz gyro + accel batch (dvtm_OQ102.proto: frame.3.5).
                        const auto raw_imu_field = field(sensor, 5);
                        if (raw_imu_field.number && raw_imu_field.wire == 2) {
                            const auto ts_f = field(raw_imu_field.bytes, 1);
                            const double batch_t_s =
                                (ts_f.number && ts_f.wire == 0 && ts_f.integer > 0)
                                    ? resolveHardwareTimeS(ts_f.integer, frame_t_s)
                                    : frame_t_s;
                            RawImuBatch batch;
                            batch.first_time_s = batch_t_s;
                            for (const auto& sf : fields(raw_imu_field.bytes)) {
                                if (sf.number != 2 || sf.wire != 2)
                                    continue;
                                double gx = 0.0, gy = 0.0, gz = 0.0;
                                double ax = 0.0, ay = 0.0, az = 0.0;
                                int mask = 0;
                                for (const auto& cf : fields(sf.bytes)) {
                                    if (cf.wire != 5 || cf.number < 1 || cf.number > 6)
                                        continue;
                                    const double val = readFloat(cf.bytes);
                                    if (!std::isfinite(val)) {
                                        mask = -1;
                                        break;
                                    }
                                    if (cf.number == 1)
                                        gx = val;
                                    else if (cf.number == 2)
                                        gy = val;
                                    else if (cf.number == 3)
                                        gz = val;
                                    else if (cf.number == 4)
                                        ax = val * kStandardGravity;
                                    else if (cf.number == 5)
                                        ay = val * kStandardGravity;
                                    else if (cf.number == 6)
                                        az = val * kStandardGravity;
                                    mask |= (1 << (cf.number - 1));
                                }
                                // Require at least one valid finite gyro/accel field; proto3 omits exact 0.0f.
                                if (mask > 0 && (mask & 0x38) != 0) {
                                    batch.samples.push_back({{gx, gy, gz}, {ax, ay, az}});
                                }
                            }
                            if (!batch.samples.empty())
                                raw_batches.push_back(std::move(batch));
                        }

                        // 2b. High-rate 1000 Hz fused attitude batch (dvtm_oq101.proto: frame.3.2.1).
                        if (raw_batches.empty()) {
                            const auto att_group = field(sensor, 2);
                            if (att_group.number && att_group.wire == 2) {
                                const auto att_main = field(att_group.bytes, 1);
                                if (att_main.number && att_main.wire == 2) {
                                    const auto ts_f = field(att_main.bytes, 1);
                                    const double batch_t_s =
                                        (ts_f.number && ts_f.wire == 0 && ts_f.integer > 0)
                                            ? resolveHardwareTimeS(ts_f.integer, frame_t_s)
                                            : frame_t_s;
                                    QuatBatch batch;
                                    batch.start_time_s = batch_t_s;
                                    for (const auto& qf : fields(att_main.bytes)) {
                                        if (qf.number != 3 || qf.wire != 2)
                                            continue;
                                        if (const auto q = parseOptionalQuat(qf.bytes))
                                            batch.quats.push_back(*q);
                                    }
                                    if (!batch.quats.empty())
                                        quat_batches.push_back(std::move(batch));
                                }
                            }
                        }

                        // 2c. Embedded DJI GPS (frame.3.4): lat_lon(1 -> double 2, double 3), alt_mm(2).
                        const auto gps_field = field(sensor, 4);
                        if (gps_field.number && gps_field.wire == 2) {
                            const auto lat_lon = field(gps_field.bytes, 1);
                            if (lat_lon.number && lat_lon.wire == 2) {
                                const auto lat_f = field(lat_lon.bytes, 2);
                                const auto lon_f = field(lat_lon.bytes, 3);
                                if (lat_f.number == 2 && lat_f.wire == 1 &&
                                    lon_f.number == 3 && lon_f.wire == 1) {
                                    const double lat_deg = dji::readDouble(lat_f.bytes);
                                    const double lon_deg = dji::readDouble(lon_f.bytes);
                                    if (std::isfinite(lat_deg) && std::isfinite(lon_deg) &&
                                        std::abs(lat_deg) <= 90.0 && std::abs(lon_deg) <= 180.0 &&
                                        (std::abs(lat_deg) > 1e-6 || std::abs(lon_deg) > 1e-6)) {
                                        const auto alt_f = field(gps_field.bytes, 2);
                                        const double alt_m =
                                            (alt_f.number == 2 && alt_f.wire == 0)
                                                ? double(dji::readSigned64(alt_f.integer)) * 1e-3
                                                : 0.0;
                                        if (std::isfinite(alt_m) &&
                                            (gps.empty() || frame_t_s > gps.back().time_s + 1e-6)) {
                                            gps.push_back({frame_t_s, lat_deg, lon_deg, alt_m});
                                        }
                                    }
                                }
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    LOG_DEBUG("Skipping malformed Osmo telemetry packet at {:.3f}s: {}", pts_s, e.what());
                }
            }

            std::optional<OsmoTelemetry> finalize() {
                if (!is_supported_schema(schema))
                    return std::nullopt;
                OsmoTelemetry out;
                out.schema = schema;
                out.product = product;
                out.metadata_stream_index = metadata_stream_index;
                out.sensor_readout_seconds = sensor_readout_seconds;
                out.sensor_read_direction = sensor_read_direction;
                out.cam_imu_extrinsics = cam_imu_extrinsics;
                out.gps = std::move(gps);
                out.exposure = std::move(exposures);

                if (frame_accels.size() >= 2) {
                    std::vector<double> frame_dts;
                    frame_dts.reserve(frame_accels.size());
                    for (size_t i = 1; i < frame_accels.size(); ++i) {
                        const double dt = frame_accels[i].time_s - frame_accels[i - 1].time_s;
                        if (dt > 1e-4 && dt < 0.5)
                            frame_dts.push_back(dt);
                    }
                    const double med_fdt = medianOf(std::move(frame_dts), 0.0);
                    if (med_fdt > 1e-4)
                        out.frame_accel_rate_hz = 1.0 / med_fdt;
                }

                // Prefer native 1000 Hz raw gyro + accel (Osmo 360 II: frame.3.5).
                // Per DJI dvtm_library.proto, frame.3.5.1 is the hardware timestamp of sample 0
                // (start of the buffered ~33 ms batch), so sample i lies at first_time_s + i * dt.
                if (!raw_batches.empty()) {
                    double default_dt = (nominal_imu_rate_hz >= 50 && nominal_imu_rate_hz <= 5000)
                                            ? (1.0 / double(nominal_imu_rate_hz))
                                            : 0.0;
                    if (!(default_dt > 0.0)) {
                        std::vector<double> dts;
                        dts.reserve(raw_batches.size());
                        for (size_t b = 0; b + 1 < raw_batches.size(); ++b) {
                            const double span = raw_batches[b + 1].first_time_s - raw_batches[b].first_time_s;
                            const size_t n = raw_batches[b].samples.size();
                            if (n > 0 && span > 1e-4 && span < 0.25) {
                                const double sample_dt = span / double(n);
                                if (sample_dt >= 0.0002 && sample_dt <= 0.003)
                                    dts.push_back(sample_dt);
                            }
                        }
                        if (!dts.empty()) {
                            std::sort(dts.begin(), dts.end());
                            // Lower quartile resists upward bias even under repeated dropped batches.
                            default_dt = dts[dts.size() / 4];
                        } else {
                            default_dt = 0.001;
                        }
                    }
                    size_t total = 0;
                    for (const auto& b : raw_batches)
                        total += b.samples.size();
                    out.imu.reserve(total);
                    for (size_t b = 0; b < raw_batches.size(); ++b) {
                        const auto& batch = raw_batches[b];
                        const size_t n = batch.samples.size();
                        double dt = default_dt;
                        if (b + 1 < raw_batches.size()) {
                            const double span = raw_batches[b + 1].first_time_s - batch.first_time_s;
                            if (n > 0 && span > 1e-4 && span < 0.25) {
                                const double sample_dt = span / double(n);
                                if (sample_dt >= 0.75 * default_dt && sample_dt <= 1.25 * default_dt)
                                    dt = sample_dt;
                            }
                        }
                        for (size_t i = 0; i < n; ++i) {
                            const double t = batch.first_time_s + double(i) * dt;
                            if (!std::isfinite(t))
                                continue;
                            if (!out.imu.empty() && t <= out.imu.back().time_s + 1e-7)
                                continue;
                            out.imu.push_back({t, batch.samples[i].gyro_radps, batch.samples[i].accel_mps2});
                        }
                    }
                    if (out.imu.size() >= 100) {
                        out.has_raw_imu = true;
                        out.imu_rate_hz = default_dt > 1e-6 ? (1.0 / default_dt) : 0.0;
                    } else {
                        out.imu.clear();
                    }
                }

                // Fallback for Osmo 360 v1 (dvtm_oq101.proto): derive 1000 Hz body angular velocity
                // from consecutive frame.3.2.1 attitude quaternions paired with cam.10 frame accelerometer.
                if (out.imu.empty() && !quat_batches.empty() && frame_accels.size() >= 10) {
                    double default_dt = (nominal_imu_rate_hz >= 50 && nominal_imu_rate_hz <= 5000)
                                            ? (1.0 / double(nominal_imu_rate_hz))
                                            : 0.0;
                    if (!(default_dt > 0.0)) {
                        std::vector<double> dts;
                        dts.reserve(quat_batches.size());
                        for (size_t b = 0; b + 1 < quat_batches.size(); ++b) {
                            const double span = quat_batches[b + 1].start_time_s - quat_batches[b].start_time_s;
                            const size_t n = quat_batches[b].quats.size();
                            if (n > 0 && span > 1e-4 && span < 0.25) {
                                const double sample_dt = span / double(n);
                                if (sample_dt >= 0.0002 && sample_dt <= 0.003)
                                    dts.push_back(sample_dt);
                            }
                        }
                        if (!dts.empty()) {
                            std::sort(dts.begin(), dts.end());
                            default_dt = dts[dts.size() / 4];
                        } else {
                            default_dt = 0.001;
                        }
                    }
                    const double max_acc_gap =
                        out.frame_accel_rate_hz > 1.0 ? std::clamp(2.5 / out.frame_accel_rate_hz, 0.06, 0.15) : 0.10;

                    struct TimedQuat {
                        double t_s = 0.0;
                        Eigen::Quaterniond q;
                    };
                    size_t total_q = 0;
                    for (const auto& b : quat_batches)
                        total_q += b.quats.size();
                    std::vector<TimedQuat> timed_quats;
                    timed_quats.reserve(total_q);
                    for (size_t b = 0; b < quat_batches.size(); ++b) {
                        const auto& batch = quat_batches[b];
                        const size_t n = batch.quats.size();
                        double dt = default_dt;
                        if (b + 1 < quat_batches.size()) {
                            const double span = quat_batches[b + 1].start_time_s - batch.start_time_s;
                            if (n > 0 && span > 1e-4 && span < 0.25) {
                                const double sample_dt = span / double(n);
                                if (sample_dt >= 0.75 * default_dt && sample_dt <= 1.25 * default_dt)
                                    dt = sample_dt;
                            }
                        }
                        for (size_t i = 0; i < n; ++i) {
                            const double t = batch.start_time_s + double(i) * dt;
                            if (!std::isfinite(t))
                                continue;
                            if (!timed_quats.empty() && t <= timed_quats.back().t_s + 1e-7)
                                continue;
                            timed_quats.push_back({t, batch.quats[i]});
                        }
                    }

                    const double max_diff_dt = std::min(0.05, 5.0 * default_dt);
                    out.imu.reserve(timed_quats.size());
                    for (size_t i = 1; i < timed_quats.size(); ++i) {
                        const double dt = timed_quats[i].t_s - timed_quats[i - 1].t_s;
                        if (!(dt > 1e-5 && dt <= max_diff_dt))
                            continue;
                        Eigen::Quaterniond q0 = timed_quats[i - 1].q;
                        Eigen::Quaterniond q1 = timed_quats[i].q;
                        if (q0.coeffs().dot(q1.coeffs()) < 0.0)
                            q1.coeffs() = -q1.coeffs();
                        const Eigen::Quaterniond dq = (q0.conjugate() * q1).normalized();
                        const Eigen::Vector3d v = dq.vec();
                        const double nv = v.norm();
                        const double theta = 2.0 * std::atan2(nv, std::abs(dq.w()));
                        const double sign = dq.w() < 0.0 ? -1.0 : 1.0;
                        const Eigen::Vector3d omega =
                            nv > 1e-12 ? ((sign * theta / (nv * dt)) * v) : ((sign * 2.0 / dt) * v);
                        if (!omega.allFinite() || omega.norm() > 35.0)
                            continue;
                        const double t_mid = 0.5 * (timed_quats[i - 1].t_s + timed_quats[i].t_s);
                        const auto acc = interpolateFrameAccel(frame_accels, t_mid, max_acc_gap);
                        if (!acc || !acc->allFinite())
                            continue;
                        if (!out.imu.empty() && t_mid <= out.imu.back().time_s + 1e-7)
                            continue;
                        out.imu.push_back({t_mid,
                                           {omega.x(), omega.y(), omega.z()},
                                           {acc->x(), acc->y(), acc->z()}});
                    }
                    if (out.imu.size() >= 100) {
                        out.has_attitude_imu = true;
                        out.imu_rate_hz = default_dt > 1e-6 ? (1.0 / default_dt) : 0.0;
                    } else {
                        out.imu.clear();
                    }
                }

                if (!out.usableImu() && !out.usableGps() && !out.usableExposure())
                    return std::nullopt;
                return out;
            }
        };

        int avioInterruptCb(void* opaque) {
            const auto* stop = static_cast<const std::stop_token*>(opaque);
            return (stop && stop->stop_requested()) ? 1 : 0;
        }

        void putLe16(std::vector<uint8_t>& out, const uint16_t value) {
            out.push_back(static_cast<uint8_t>(value & 0xFFu));
            out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
        }

        void putLe32(std::vector<uint8_t>& out, const uint32_t value) {
            out.push_back(static_cast<uint8_t>(value & 0xFFu));
            out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
        }
    } // namespace

    std::optional<OsmoDbgiFrame> parse_dbgi_packet(const std::string_view packet) {
        if (packet.empty())
            return std::nullopt;
        try {
            const auto outer = field(packet, 2);
            if (!outer.number || outer.wire != 2 || outer.bytes.empty())
                return std::nullopt;
            const auto inner = field(outer.bytes, 1);
            if (!inner.number || inner.wire != 2 || inner.bytes.empty())
                return std::nullopt;
            OsmoDbgiFrame out;
            const auto hdr = field(inner.bytes, 1);
            if (hdr.number && hdr.wire == 2) {
                const auto ts = field(hdr.bytes, 2);
                if (ts.number && ts.wire == 0)
                    out.frame_timestamp_us = ts.integer;
            }
            // f12.f1.f1[1]: per-lens metered scene LV (little-endian float32 at byte offset 4).
            const auto f12 = field(inner.bytes, 12);
            if (f12.number && f12.wire == 2 && !f12.bytes.empty()) {
                const auto sub1 = field(f12.bytes, 1);
                if (sub1.number && sub1.wire == 2 && !sub1.bytes.empty()) {
                    const auto blob = field(sub1.bytes, 1);
                    if (blob.number && blob.wire == 2 && blob.bytes.size() >= 8) {
                        const double lv = dji::readFloat(blob.bytes.substr(4, 4));
                        if (std::isfinite(lv) && lv >= -10.0 && lv <= 30.0) {
                            out.metered_lv = static_cast<float>(lv);
                            out.has_metered_lv = true;
                        }
                    }
                }
            }
            // f14.f12: per-lens ISP exposure/stitch ratio.
            const auto f14 = field(inner.bytes, 14);
            if (f14.number && f14.wire == 2 && !f14.bytes.empty()) {
                const auto ratio_f = field(f14.bytes, 12);
                if (ratio_f.number && ratio_f.wire == 5) {
                    const double r = dji::readFloat(ratio_f.bytes);
                    if (std::isfinite(r) && r > 0.0 && r < 1000.0) {
                        out.exposure_ratio = static_cast<float>(r);
                        out.has_exposure_ratio = true;
                    }
                }
            }
            if (!out.has_metered_lv && !out.has_exposure_ratio)
                return std::nullopt;
            return out;
        } catch (const std::exception& e) {
            LOG_DEBUG("Osmo metadata: skipping malformed dbgi packet: {}", e.what());
            return std::nullopt;
        }
    }

    OsmoCamImuExtrinsics extract_cam_imu_extrinsics(const std::span<const DewarpProfile> profiles) {
        OsmoCamImuExtrinsics result;
        int master_priority = -1;
        int slave_priority = -1;
        for (const auto& p : profiles) {
            if (!p.cam_imu_cali_enable || !p.has_cam_imu_extri_q || !p.cam_imu_extri_q.present)
                continue;
            const bool is_master = p.kind.ends_with("_master") || (p.kind.empty() && p.schema_slot % 2 == 0);
            const bool is_slave = p.kind.ends_with("_slave") || (p.kind.empty() && p.schema_slot % 2 == 1);
            const bool is_far = p.kind == "native_refine_far_master" || p.kind == "native_refine_far_slave" ||
                                p.schema_slot == 3 || p.schema_slot == 4;
            const int prio = is_far ? 2 : 1;
            if (is_master && prio > master_priority) {
                master_priority = prio;
                result.master_valid = true;
                result.master_q = p.cam_imu_extri_q;
            } else if (is_slave && prio > slave_priority) {
                slave_priority = prio;
                result.slave_valid = true;
                result.slave_q = p.cam_imu_extri_q;
            }
        }
        return result;
    }

    std::array<double, 9> calibrated_stream0_from_imu(const OsmoTelemetry& telemetry) {
        // Canonical IMU-to-master-camera permutation: +X_cam = +Y_imu, +Y_cam = +Z_imu (down), +Z_cam = +X_imu.
        Eigen::Matrix3d P_base;
        P_base << 0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            1.0, 0.0, 0.0;
        const bool is_oq102 = (telemetry.schema == "dvtm_OQ102.proto");
        Eigen::Matrix3d P_nom = P_base;
        if (!is_oq102) {
            P_nom << 0.0, -1.0, 0.0,
                0.0, 0.0, 1.0,
                -1.0, 0.0, 0.0;
        }
        const Quaternion* q_src = nullptr;
        if (is_oq102 && telemetry.cam_imu_extrinsics.master_valid && telemetry.cam_imu_extrinsics.master_q.present) {
            q_src = &telemetry.cam_imu_extrinsics.master_q;
        } else if (!is_oq102 && telemetry.cam_imu_extrinsics.slave_valid && telemetry.cam_imu_extrinsics.slave_q.present) {
            q_src = &telemetry.cam_imu_extrinsics.slave_q;
        }
        Eigen::Matrix3d R_out = P_nom;
        if (q_src) {
            Eigen::Quaterniond q(q_src->w, q_src->x, q_src->y, q_src->z);
            const double norm = q.norm();
            if (std::isfinite(norm) && norm > 0.5 && norm < 1.5) {
                q.normalize();
                // cam_imu_extri_q expresses camera-body-to-IMU rotation in DJI IMU axes,
                // so R_cam_from_imu = P_base * R(q)^T maps both master (q ~ I) and slave (q ~ Rz(pi)).
                const Eigen::Matrix3d R_cand = P_base * q.toRotationMatrix().transpose();
                const double dev_rad = Eigen::AngleAxisd(R_cand * P_nom.transpose()).angle();
                constexpr double kMaxFactoryImuMisalignmentRad = 5.0 * std::numbers::pi / 180.0;
                if (std::isfinite(dev_rad) && dev_rad <= kMaxFactoryImuMisalignmentRad && R_cand.allFinite())
                    R_out = R_cand;
            }
        }
        std::array<double, 9> flat{};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                flat[size_t(3 * r + c)] = R_out(r, c);
        return flat;
    }

    std::optional<OsmoTelemetry> parse_telemetry_packets(const std::span<const OsmoTelemetryPacket> packets,
                                                         const int metadata_stream_index) {
        TelemetryAccumulator acc;
        acc.metadata_stream_index = metadata_stream_index;
        for (const auto& pkt : packets)
            acc.ingest(pkt.pts_s, pkt.bytes, pkt.raw_pts);
        return acc.finalize();
    }

    std::optional<OsmoTelemetry> read_telemetry(const std::filesystem::path& video,
                                                const int metadata_stream_index,
                                                std::stop_token stop) {
        io::video::install_ffmpeg_log_callback();
        if (stop.stop_requested())
            return std::nullopt;
        AVFormatContext* raw = avformat_alloc_context();
        if (!raw)
            return std::nullopt;
        raw->interrupt_callback.callback = avioInterruptCb;
        raw->interrupt_callback.opaque = &stop;

        const std::string utf8 = core::path_to_utf8(video);
        if (avformat_open_input(&raw, utf8.c_str(), nullptr, nullptr) < 0) {
            avformat_free_context(raw);
            return std::nullopt;
        }
        const auto close_fmt = [](AVFormatContext* ctx) { avformat_close_input(&ctx); };
        std::unique_ptr<AVFormatContext, decltype(close_fmt)> fmt(raw, close_fmt);
        if (avformat_find_stream_info(fmt.get(), nullptr) < 0)
            return std::nullopt;

        double video_start_s = 0.0;
        bool has_video_start = false;
        std::vector<int> djmd_streams;
        for (unsigned i = 0; i < fmt->nb_streams; ++i) {
            AVStream* s = fmt->streams[i];
            if (!s || !s->codecpar)
                continue;
            if (!has_video_start && s->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
                !(s->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
                if (s->start_time != AV_NOPTS_VALUE)
                    video_start_s = double(s->start_time) * av_q2d(s->time_base);
                has_video_start = true;
            }
            if (s->codecpar->codec_type == AVMEDIA_TYPE_DATA &&
                s->codecpar->codec_tag == MKTAG('d', 'j', 'm', 'd')) {
                djmd_streams.push_back(int(i));
            }
        }
        if (djmd_streams.empty())
            return std::nullopt;

        int target_stream = metadata_stream_index;
        if (target_stream >= 0) {
            if (std::find(djmd_streams.begin(), djmd_streams.end(), target_stream) == djmd_streams.end())
                return std::nullopt;
        } else {
            target_stream = djmd_streams.front();
        }

        // Discard every stream except the target djmd stream so demuxing reads only metadata packets (~50 ms).
        for (unsigned i = 0; i < fmt->nb_streams; ++i) {
            if (int(i) != target_stream)
                fmt->streams[i]->discard = AVDISCARD_ALL;
        }

        const AVStream* meta_stream = fmt->streams[target_stream];
        const double tb = av_q2d(meta_stream->time_base);
        const auto free_pkt = [](AVPacket* p) { av_packet_free(&p); };
        std::unique_ptr<AVPacket, decltype(free_pkt)> pkt(av_packet_alloc(), free_pkt);
        if (!pkt)
            return std::nullopt;

        TelemetryAccumulator acc;
        acc.metadata_stream_index = target_stream;
        size_t pkt_count = 0;
        while (!stop.stop_requested() && pkt_count < kMaxTelemetryPackets &&
               av_read_frame(fmt.get(), pkt.get()) >= 0) {
            if (pkt->stream_index == target_stream && pkt->size > 0 &&
                static_cast<size_t>(pkt->size) <= kMaxTelemetryPacketBytes) {
                const int64_t raw_ts = pkt->pts != AV_NOPTS_VALUE ? pkt->pts : pkt->dts;
                if (raw_ts != AV_NOPTS_VALUE) {
                    const double pts_s = double(raw_ts) * tb - video_start_s;
                    const std::string_view bytes(reinterpret_cast<const char*>(pkt->data), size_t(pkt->size));
                    acc.ingest(pts_s, bytes, raw_ts);
                }
                ++pkt_count;
            }
            av_packet_unref(pkt.get());
        }
        if (stop.stop_requested())
            return std::nullopt;
        return acc.finalize();
    }

    std::vector<OsmoFrameExposure> read_exposure_track(const std::filesystem::path& video,
                                                       const int djmd_stream_index,
                                                       std::stop_token stop) {
        if (stop.stop_requested() || video.empty())
            return {};
        int chosen_stream = djmd_stream_index;
        if (chosen_stream < 0) {
            // Fast header probe to skip non-DJI videos immediately and pick the richest djmd track.
            AVFormatContext* raw = avformat_alloc_context();
            if (!raw)
                return {};
            raw->interrupt_callback.callback = avioInterruptCb;
            raw->interrupt_callback.opaque = &stop;
            const std::string utf8 = core::path_to_utf8(video);
            if (avformat_open_input(&raw, utf8.c_str(), nullptr, nullptr) < 0) {
                avformat_free_context(raw);
                return {};
            }
            const auto close_fmt = [](AVFormatContext* ctx) { avformat_close_input(&ctx); };
            std::unique_ptr<AVFormatContext, decltype(close_fmt)> fmt(raw, close_fmt);
            std::vector<int> djmd_streams;
            for (unsigned i = 0; i < fmt->nb_streams; ++i) {
                const AVStream* s = fmt->streams[i];
                if (s && s->codecpar && s->codecpar->codec_type == AVMEDIA_TYPE_DATA &&
                    s->codecpar->codec_tag == MKTAG('d', 'j', 'm', 'd')) {
                    djmd_streams.push_back(int(i));
                }
            }
            if (djmd_streams.empty())
                return {};
            std::ifstream file;
            int best_score = -1;
            if (core::open_file_for_read(video, std::ios::binary, file)) {
                for (const int sidx : djmd_streams) {
                    const AVIndexEntry* entry = avformat_index_get_entry(fmt->streams[sidx], 0);
                    if (!entry || entry->pos < 0 || entry->size <= 0 ||
                        static_cast<size_t>(entry->size) > kMaxTelemetryPacketBytes) {
                        continue;
                    }
                    std::string buf(static_cast<size_t>(entry->size), '\0');
                    file.clear();
                    file.seekg(static_cast<std::streamoff>(entry->pos));
                    if (!file.read(buf.data(), static_cast<std::streamsize>(buf.size())))
                        continue;
                    try {
                        const auto parsed = parse(buf, sidx);
                        int score = 1;
                        if (parsed.frame_exposure) {
                            score += 4;
                            if (parsed.frame_exposure->exposure_num > 0)
                                score += 4;
                            if (parsed.frame_exposure->f_number > 0.0)
                                score += 2;
                        }
                        if (!parsed.dewarp_profiles.empty())
                            score += 2;
                        if (score > best_score) {
                            best_score = score;
                            chosen_stream = sidx;
                        }
                    } catch (const std::exception& e) {
                        LOG_DEBUG("Osmo metadata: skipping unreadable djmd stream {}: {}", sidx, e.what());
                        continue;
                    }
                }
            }
            if (chosen_stream < 0)
                chosen_stream = djmd_streams.front();
        }
        auto tel = read_telemetry(video, chosen_stream, stop);
        if (!tel || tel->exposure.empty())
            return {};
        return std::move(tel->exposure);
    }

    void enrich_exposure_with_dbgi(const std::filesystem::path& video,
                                   const std::span<const int64_t> target_pts,
                                   std::vector<OsmoFrameExposure>& exposures,
                                   std::stop_token stop) {
        if (stop.stop_requested() || video.empty() || target_pts.empty() || exposures.empty())
            return;
        AVFormatContext* raw = avformat_alloc_context();
        if (!raw)
            return;
        raw->interrupt_callback.callback = avioInterruptCb;
        raw->interrupt_callback.opaque = &stop;
        const std::string utf8 = core::path_to_utf8(video);
        if (avformat_open_input(&raw, utf8.c_str(), nullptr, nullptr) < 0) {
            avformat_free_context(raw);
            return;
        }
        const auto close_fmt = [](AVFormatContext* ctx) { avformat_close_input(&ctx); };
        std::unique_ptr<AVFormatContext, decltype(close_fmt)> fmt(raw, close_fmt);

        std::vector<int> dbgi_streams;
        for (unsigned i = 0; i < fmt->nb_streams && dbgi_streams.size() < 2; ++i) {
            const AVStream* s = fmt->streams[i];
            if (s && s->codecpar && s->codecpar->codec_type == AVMEDIA_TYPE_DATA &&
                s->codecpar->codec_tag == MKTAG('d', 'b', 'g', 'i')) {
                dbgi_streams.push_back(int(i));
            }
        }
        if (dbgi_streams.empty())
            return;

        std::unordered_map<int64_t, size_t> pts_to_idx;
        pts_to_idx.reserve(exposures.size());
        for (size_t i = 0; i < exposures.size(); ++i) {
            if (exposures[i].pts != std::numeric_limits<int64_t>::min())
                pts_to_idx.try_emplace(exposures[i].pts, i);
        }

        std::ifstream file;
        if (!core::open_file_for_read(video, std::ios::binary, file))
            return;

        std::string buf;
        for (size_t lens = 0; lens < dbgi_streams.size(); ++lens) {
            AVStream* s = fmt->streams[dbgi_streams[lens]];
            for (const int64_t pts : target_pts) {
                if (stop.stop_requested())
                    return;
                const auto it = pts_to_idx.find(pts);
                if (it == pts_to_idx.end() || exposures[it->second].has_per_lens_lv[lens])
                    continue;
                const AVIndexEntry* entry = avformat_index_get_entry_from_timestamp(s, pts, AVSEEK_FLAG_ANY);
                if (!entry)
                    entry = avformat_index_get_entry_from_timestamp(s, pts, AVSEEK_FLAG_BACKWARD);
                if (!entry || entry->pos < 0 || entry->size <= 0 ||
                    static_cast<size_t>(entry->size) > kMaxTelemetryPacketBytes) {
                    continue;
                }
                if (std::abs(entry->timestamp - pts) > 2000)
                    continue;
                buf.resize(static_cast<size_t>(entry->size));
                file.clear();
                file.seekg(static_cast<std::streamoff>(entry->pos));
                if (!file.read(buf.data(), static_cast<std::streamsize>(buf.size())))
                    continue;
                if (const auto parsed = parse_dbgi_packet(buf); parsed && parsed->has_metered_lv) {
                    exposures[it->second].per_lens_lv[lens] = parsed->metered_lv;
                    exposures[it->second].has_per_lens_lv[lens] = true;
                }
            }
        }
    }

    std::optional<OsmoFrameExposure> lookup_exposure(const std::span<const OsmoFrameExposure> track,
                                                     const double time_s,
                                                     const int64_t pts,
                                                     const double max_dt_s) {
        if (track.empty())
            return std::nullopt;
        if (pts != std::numeric_limits<int64_t>::min()) {
            const auto it = std::lower_bound(
                track.begin(), track.end(), pts,
                [](const OsmoFrameExposure& e, const int64_t target) { return e.pts < target; });
            if (it != track.end() && it->pts == pts)
                return *it;
        }
        if (!std::isfinite(time_s))
            return std::nullopt;
        const auto it = std::lower_bound(
            track.begin(), track.end(), time_s,
            [](const OsmoFrameExposure& e, const double t) { return e.time_s < t; });
        const OsmoFrameExposure* best = nullptr;
        double best_dt = max_dt_s;
        if (it != track.end()) {
            const double dt = std::abs(it->time_s - time_s);
            if (dt <= best_dt) {
                best_dt = dt;
                best = &(*it);
            }
        }
        if (it != track.begin()) {
            const auto prev = std::prev(it);
            const double dt = std::abs(prev->time_s - time_s);
            if (dt < best_dt)
                best = &(*prev);
        }
        return best ? std::optional<OsmoFrameExposure>(*best) : std::nullopt;
    }

    std::vector<uint8_t> build_exif_app1_segment(const OsmoFrameExposure& exposure, const int lens_index) {
        struct Tag {
            uint16_t id = 0;
            uint16_t type = 0;
            uint32_t a = 0;
            uint32_t b = 0;
        };
        constexpr uint16_t kTypeShort = 3;
        constexpr uint16_t kTypeLong = 4;
        constexpr uint16_t kTypeRational = 5;
        constexpr uint16_t kTypeSRational = 10;
        constexpr uint16_t kTagExifIfd = 0x8769;
        constexpr uint16_t kTagExposureTime = 0x829A;
        constexpr uint16_t kTagFNumber = 0x829D;
        constexpr uint16_t kTagIso = 0x8827;
        constexpr uint16_t kTagIsoSpeed = 0x8833;
        constexpr uint16_t kTagExposureBias = 0x9204;

        uint32_t exp_num = exposure.exposure_num;
        uint32_t exp_den = exposure.exposure_den;
        const double exp_s = exposure.exposure_time_s;
        if ((exp_num == 0 || exp_den == 0) && std::isfinite(exp_s) && exp_s > 0.0) {
            constexpr double kScale = 1'000'000.0;
            exp_den = 1'000'000u;
            exp_num = static_cast<uint32_t>(std::clamp(std::llround(exp_s * kScale), 1LL,
                                                       static_cast<long long>(std::numeric_limits<uint32_t>::max())));
        }
        if (lens_index >= 0 && lens_index < 2 &&
            exposure.has_per_lens_ev_delta[size_t(lens_index)] &&
            std::isfinite(exposure.per_lens_ev_delta[size_t(lens_index)]) &&
            std::abs(exposure.per_lens_ev_delta[size_t(lens_index)]) > 1e-6f &&
            exp_num > 0 && exp_den > 0) {
            const double base_t = double(exp_num) / double(exp_den);
            const double adj_t = std::clamp(
                base_t * std::exp2(double(exposure.per_lens_ev_delta[size_t(lens_index)])), 1e-6, 30.0);
            const uint32_t den = adj_t >= 4.0 ? 100'000'000u : 1'000'000'000u;
            const long long num = std::clamp(
                std::llround(adj_t * double(den)), 1LL,
                static_cast<long long>(std::numeric_limits<uint32_t>::max()));
            exp_num = static_cast<uint32_t>(num);
            exp_den = den;
        }

        uint32_t fn_num = exposure.f_number_num;
        uint32_t fn_den = exposure.f_number_den;
        if ((fn_num == 0 || fn_den == 0) && std::isfinite(exposure.f_number) && exposure.f_number > 0.0) {
            fn_den = 1000u;
            fn_num = static_cast<uint32_t>(std::clamp(std::llround(exposure.f_number * 1000.0), 1LL, 64000LL));
        }

        std::vector<Tag> tags;
        tags.reserve(5);
        if (exp_num > 0 && exp_den > 0)
            tags.push_back({kTagExposureTime, kTypeRational, exp_num, exp_den});
        if (fn_num > 0 && fn_den > 0)
            tags.push_back({kTagFNumber, kTypeRational, fn_num, fn_den});
        if (std::isfinite(exposure.iso) && exposure.iso > 0.0) {
            const long long rounded = std::clamp(
                std::llround(exposure.iso), 1LL,
                static_cast<long long>(std::numeric_limits<uint32_t>::max()));
            if (rounded <= 65535LL) {
                tags.push_back({kTagIso, kTypeShort, static_cast<uint32_t>(rounded), 0});
            } else {
                tags.push_back({kTagIso, kTypeShort, 65535u, 0});
                tags.push_back({kTagIsoSpeed, kTypeLong, static_cast<uint32_t>(rounded), 0});
            }
        }
        if (exposure.has_exposure_bias && std::isfinite(exposure.exposure_bias_ev)) {
            const int32_t bias_num = static_cast<int32_t>(
                std::clamp(std::llround(exposure.exposure_bias_ev * 1000.0), -100000LL, 100000LL));
            tags.push_back({kTagExposureBias, kTypeSRational, static_cast<uint32_t>(bias_num), 1000u});
        }
        if (tags.empty())
            return {};

        constexpr uint32_t kIfd0Offset = 8;
        constexpr uint32_t kExifIfdOffset = 26;
        const uint32_t extra_offset = kExifIfdOffset + 2u + 12u * static_cast<uint32_t>(tags.size()) + 4u;

        std::vector<uint8_t> tiff;
        tiff.reserve(extra_offset + 32u);
        tiff.push_back('I');
        tiff.push_back('I');
        putLe16(tiff, 42);
        putLe32(tiff, kIfd0Offset);

        // IFD0: single ExifIFD pointer.
        putLe16(tiff, 1);
        putLe16(tiff, kTagExifIfd);
        putLe16(tiff, kTypeLong);
        putLe32(tiff, 1);
        putLe32(tiff, kExifIfdOffset);
        putLe32(tiff, 0);

        // ExifIFD entries (strictly ascending tag IDs).
        putLe16(tiff, static_cast<uint16_t>(tags.size()));
        uint32_t extra_cursor = extra_offset;
        std::vector<uint8_t> extra;
        for (const auto& t : tags) {
            putLe16(tiff, t.id);
            putLe16(tiff, t.type);
            putLe32(tiff, 1);
            if (t.type == kTypeRational || t.type == kTypeSRational) {
                putLe32(tiff, extra_cursor);
                putLe32(extra, t.a);
                putLe32(extra, t.b);
                extra_cursor += 8;
            } else if (t.type == kTypeShort) {
                putLe16(tiff, static_cast<uint16_t>(t.a));
                putLe16(tiff, 0);
            } else {
                putLe32(tiff, t.a);
            }
        }
        putLe32(tiff, 0);
        tiff.insert(tiff.end(), extra.begin(), extra.end());

        const size_t segment_len = 2u + 6u + tiff.size();
        if (segment_len > 65535u)
            return {};
        std::vector<uint8_t> app1;
        app1.reserve(2u + segment_len);
        app1.push_back(0xFF);
        app1.push_back(0xE1);
        app1.push_back(static_cast<uint8_t>((segment_len >> 8) & 0xFFu));
        app1.push_back(static_cast<uint8_t>(segment_len & 0xFFu));
        app1.push_back('E');
        app1.push_back('x');
        app1.push_back('i');
        app1.push_back('f');
        app1.push_back(0x00);
        app1.push_back(0x00);
        app1.insert(app1.end(), tiff.begin(), tiff.end());
        return app1;
    }

    bool inject_jpeg_exif_app1(const std::filesystem::path& jpeg_path,
                               const std::span<const uint8_t> app1_segment) {
        if (jpeg_path.empty() || app1_segment.size() < 12 ||
            app1_segment[0] != 0xFF || app1_segment[1] != 0xE1) {
            return false;
        }
        const uint16_t seg_len =
            static_cast<uint16_t>((uint16_t(app1_segment[2]) << 8) | uint16_t(app1_segment[3]));
        if (size_t(seg_len) + 2u != app1_segment.size())
            return false;

        std::ifstream in;
        if (!core::open_file_for_read(jpeg_path, std::ios::binary | std::ios::ate, in))
            return false;
        const std::streamoff file_size = in.tellg();
        if (file_size < 4 || file_size > 256 * 1024 * 1024)
            return false;
        std::vector<uint8_t> jpeg(static_cast<size_t>(file_size));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(jpeg.data()), file_size))
            return false;
        in.close();
        if (jpeg[0] != 0xFF || jpeg[1] != 0xD8)
            return false;

        // Preserve leading APP0 (JFIF) right after SOI; replace any existing Exif APP1 segment.
        std::vector<uint8_t> out;
        out.reserve(jpeg.size() + app1_segment.size());
        out.push_back(0xFF);
        out.push_back(0xD8);

        size_t pos = 2;
        bool inserted = false;
        while (pos + 4 <= jpeg.size() && jpeg[pos] == 0xFF) {
            size_t mpos = pos;
            while (mpos < jpeg.size() && jpeg[mpos] == 0xFF)
                ++mpos;
            if (mpos >= jpeg.size())
                break;
            const uint8_t marker = jpeg[mpos];
            if (marker == 0xD9 || marker == 0xDA || marker == 0x01 ||
                (marker >= 0xD0 && marker <= 0xD7)) {
                break;
            }
            if (mpos + 2 >= jpeg.size())
                break;
            const uint16_t len =
                static_cast<uint16_t>((uint16_t(jpeg[mpos + 1]) << 8) | uint16_t(jpeg[mpos + 2]));
            const size_t next_pos = mpos + 1 + size_t(len);
            if (len < 2 || next_pos > jpeg.size())
                break;
            if (marker == 0xE0) {
                out.insert(out.end(), jpeg.begin() + std::ptrdiff_t(pos),
                           jpeg.begin() + std::ptrdiff_t(next_pos));
                pos = next_pos;
                continue;
            }
            if (marker == 0xE1 && len >= 8 &&
                std::memcmp(jpeg.data() + mpos + 3, "Exif\0\0", 6) == 0) {
                if (!inserted) {
                    out.insert(out.end(), app1_segment.begin(), app1_segment.end());
                    inserted = true;
                }
                pos = next_pos;
                continue;
            }
            break;
        }
        if (!inserted)
            out.insert(out.end(), app1_segment.begin(), app1_segment.end());
        out.insert(out.end(), jpeg.begin() + std::ptrdiff_t(pos), jpeg.end());

        static std::atomic<uint64_t> serial{0};
        auto temp_path = jpeg_path;
        temp_path += ".exif_" + std::to_string(serial.fetch_add(1, std::memory_order_relaxed)) + ".tmp";
        {
            std::ofstream ofs;
            if (!core::open_file_for_write(temp_path, std::ios::binary | std::ios::trunc, ofs))
                return false;
            ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
            if (!ofs.good()) {
                ofs.close();
                std::error_code rm_ec;
                core::native_fs::remove(temp_path, rm_ec);
                return false;
            }
        }
        std::error_code ec;
        core::native_fs::rename(temp_path, jpeg_path, ec);
        if (ec) {
            std::error_code rm_ec;
            core::native_fs::remove(jpeg_path, rm_ec);
            ec.clear();
            core::native_fs::rename(temp_path, jpeg_path, ec);
            if (ec) {
                core::native_fs::remove(temp_path, rm_ec);
                return false;
            }
        }
        return true;
    }
} // namespace lfs::slam::osmo
