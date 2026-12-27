/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "osmo_metadata.hpp"
#include "dji_wire.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <core/logger.hpp>
#include <core/path_utils.hpp>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>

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
                o.imu_sampling_rate_hz = unsigned(u(field(clip, 8).bytes, 1));
                o.has_sensor_fps = field(field(clip, 9).bytes, 1).number != 0;
                if (o.has_sensor_fps)
                    o.sensor_fps = f(field(clip, 9).bytes, 1);
                o.sensor_width = unsigned(u(field(clip, 12).bytes, 1));
                o.sensor_height = unsigned(u(field(clip, 12).bytes, 2));
            } else {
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
            std::vector<RawImuBatch> raw_batches;
            std::vector<QuatBatch> quat_batches;
            std::vector<FrameAccelSample> frame_accels;
            std::vector<OsmoGpsSample> gps;

            double resolveHardwareTimeS(const uint64_t hw_ts_us, const double fallback_pts_s) const {
                if (!has_clock_anchor || hw_ts_us == 0)
                    return fallback_pts_s;
                const int64_t diff_us = static_cast<int64_t>(hw_ts_us) - static_cast<int64_t>(anchor_fts_us);
                const double t = anchor_pts_s + double(diff_us) * 1e-6;
                if (!std::isfinite(t) || std::abs(t - fallback_pts_s) > 10.0)
                    return fallback_pts_s;
                return t;
            }

            void ingest(const double pts_s, const std::string_view bytes) {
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

                    if (nominal_imu_rate_hz == 0 && top_clip.number && top_clip.wire == 2) {
                        const auto imu_meta =
                            (schema == "dvtm_OQ102.proto") ? field(top_clip.bytes, 8) : field(top_clip.bytes, 10);
                        if (imu_meta.number && imu_meta.wire == 2) {
                            const auto hz_f = field(imu_meta.bytes, 1);
                            if (hz_f.number && hz_f.wire == 0 && hz_f.integer >= 50 && hz_f.integer <= 5000)
                                nominal_imu_rate_hz = static_cast<unsigned>(hz_f.integer);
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

                    // 1. Frame accelerometer (cam.10 on oq101, cam.23 on OQ102) in g -> m/s^2.
                    const auto cam_field = field(frame, 2);
                    if (cam_field.number && cam_field.wire == 2) {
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
                out.gps = std::move(gps);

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

                if (!out.usableImu() && !out.usableGps())
                    return std::nullopt;
                return out;
            }
        };

        int avioInterruptCb(void* opaque) {
            const auto* stop = static_cast<const std::stop_token*>(opaque);
            return (stop && stop->stop_requested()) ? 1 : 0;
        }
    } // namespace

    std::optional<OsmoTelemetry> parse_telemetry_packets(const std::span<const OsmoTelemetryPacket> packets,
                                                         const int metadata_stream_index) {
        TelemetryAccumulator acc;
        acc.metadata_stream_index = metadata_stream_index;
        for (const auto& pkt : packets)
            acc.ingest(pkt.pts_s, pkt.bytes);
        return acc.finalize();
    }

    std::optional<OsmoTelemetry> read_telemetry(const std::filesystem::path& video,
                                                const int metadata_stream_index,
                                                std::stop_token stop) {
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
                    acc.ingest(pts_s, bytes);
                }
                ++pkt_count;
            }
            av_packet_unref(pkt.get());
        }
        if (stop.stop_requested())
            return std::nullopt;
        return acc.finalize();
    }
} // namespace lfs::slam::osmo
