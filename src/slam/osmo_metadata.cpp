/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "osmo_metadata.hpp"
#include "dji_wire.hpp"
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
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
        result.present = field(x, 1).number && field(x, 2).number && field(x, 3).number && field(x, 4).number;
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
            if (o.schema != "dvtm_oq101.proto")
                throw std::runtime_error("unsupported Osmo metadata schema");
            o.library_version = str(head, 2);
            o.product_version = str(head, 3);
            o.serial = str(head, 5);
            o.firmware = str(head, 6);
            o.product = str(head, 10);
            o.clip_timestamp_us = u(head, 9);
            o.has_clip_timestamp = field(head, 9).number;
            o.has_sensor_readout = field(clip, 4).number;
            o.has_focal_length = field(field(clip, 8).bytes, 1).number;
            o.has_sensor_fps = field(field(clip, 11).bytes, 1).number;
            o.digital_focal_length = f(field(clip, 8).bytes, 1);
            o.sensor_fps = f(field(clip, 11).bytes, 1);
            o.sensor_width = unsigned(u(field(clip, 14).bytes, 1));
            o.sensor_height = unsigned(u(field(clip, 14).bytes, 2));
            o.sensor_readout_time = u(field(clip, 4).bytes, 1);
            o.eis_status = unsigned(u(field(clip, 9).bytes, 1));
            o.imu_sampling_rate_hz = unsigned(u(field(clip, 10).bytes, 1));
            const auto coefficients = packed(field(clip, 3).bytes, 1);
            o.has_clip_distortion = coefficients.size() == 4;
            if (o.has_clip_distortion)
                for (size_t i = 0; i < 4; ++i)
                    o.clip_distortion[i] = coefficients[i];
        } else {
            if (!context || context->schema != "dvtm_oq101.proto")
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
        }
        if (context && clip_field.number && o.schema != context->schema)
            throw std::runtime_error("Osmo metadata schema disagrees with stream context");
        const auto stream_field = field(packet, 2);
        if (stream_field.number) {
            if (stream_field.wire != 2)
                throw std::runtime_error("Osmo ProductMeta stream has wrong wire type");
            const auto pano = field(stream_field.bytes, 6);
            if (pano.number && pano.wire != 2)
                throw std::runtime_error("Osmo dewarp container has wrong wire type");
            if (pano.number) {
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
            const auto attitude = field(cam, 9);
            if (attitude.number) {
                if (attitude.wire != 2)
                    throw std::runtime_error("Osmo attitude has wrong wire type");
                o.camera_attitude = quat(attitude.bytes);
                o.has_camera_attitude = o.camera_attitude.present;
            }
            const auto acceleration = field(cam, 10);
            if (acceleration.number) {
                if (acceleration.wire != 2)
                    throw std::runtime_error("Osmo accelerometer has wrong wire type");
                const auto a = acceleration.bytes;
                for (int i = 0; i < 3; ++i)
                    o.camera_acc[i] = f(a, unsigned(i + 2));
                o.has_camera_acc = field(a, 2).number && field(a, 3).number && field(a, 4).number;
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
} // namespace lfs::slam::osmo
