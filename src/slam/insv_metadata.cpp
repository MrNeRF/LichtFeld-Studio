/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "insv_metadata.hpp"

#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace lfs::slam {
    namespace {
        using json = nlohmann::json;
        constexpr size_t footer_size = 78;
        constexpr std::string_view trailer_magic = "8db42d694ccc418790edff439fe026bf";

        struct ProtoField {
            uint32_t number = 0;
            uint8_t wire = 0;
            uint64_t integer = 0;
            std::vector<uint8_t> bytes;
        };

        [[noreturn]] void fail(const std::string& message) {
            throw std::runtime_error("INSV metadata: " + message);
        }

        void check_stop(const std::stop_token stop) {
            if (stop.stop_requested())
                throw std::runtime_error("INSV metadata read cancelled");
        }

        uint16_t read_u16(const std::span<const uint8_t> data, const size_t pos) {
            if (pos > data.size() || data.size() - pos < 2)
                fail("truncated uint16");
            return uint16_t(data[pos]) | uint16_t(data[pos + 1]) << 8;
        }

        uint32_t read_u32(const std::span<const uint8_t> data, const size_t pos) {
            if (pos > data.size() || data.size() - pos < 4)
                fail("truncated uint32");
            return uint32_t(data[pos]) | uint32_t(data[pos + 1]) << 8 |
                   uint32_t(data[pos + 2]) << 16 | uint32_t(data[pos + 3]) << 24;
        }

        uint64_t read_u64(const std::span<const uint8_t> data, const size_t pos) {
            if (pos > data.size() || data.size() - pos < 8)
                fail("truncated uint64");
            uint64_t result = 0;
            for (unsigned i = 0; i < 8; ++i)
                result |= uint64_t(data[pos + i]) << (8 * i);
            return result;
        }

        double read_double(const std::span<const uint8_t> data, const size_t pos) {
            return std::bit_cast<double>(read_u64(data, pos));
        }

        std::vector<uint8_t> read_at(std::ifstream& input, const uint64_t offset,
                                     const uint64_t size, const InsvReadOptions& options,
                                     const uint64_t file_size, const uint64_t allowed_size) {
            check_stop(options.stop);
            if (offset > file_size || size > file_size - offset)
                fail(std::format("read range [{}, {}) exceeds file size {}", offset, size, file_size));
            if (size > allowed_size)
                fail(std::format("requested read of {} bytes exceeds configured bound {}", size, allowed_size));
            if (size > std::numeric_limits<size_t>::max())
                fail("requested read is too large for the host address space");
            if (offset > uint64_t(std::numeric_limits<std::streamoff>::max()))
                fail("file offset cannot be represented by the platform stream");
            input.clear();
            input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!input)
                fail(std::format("cannot seek to file offset {}", offset));
            std::vector<uint8_t> result(static_cast<size_t>(size));
            size_t done = 0;
            constexpr size_t chunk = 1u << 20;
            while (done < result.size()) {
                check_stop(options.stop);
                const auto amount = std::min(chunk, result.size() - done);
                input.read(reinterpret_cast<char*>(result.data() + done), static_cast<std::streamsize>(amount));
                if (input.gcount() != static_cast<std::streamsize>(amount))
                    fail(std::format("truncated file while reading offset {}", offset + done));
                done += amount;
            }
            return result;
        }

        std::string hex(const std::span<const uint8_t> data) {
            static constexpr char digits[] = "0123456789abcdef";
            std::string result;
            result.reserve(data.size() * 2);
            for (const auto byte : data) {
                result.push_back(digits[byte >> 4]);
                result.push_back(digits[byte & 15]);
            }
            return result;
        }

        uint64_t varint(const std::span<const uint8_t> data, size_t& pos) {
            uint64_t result = 0;
            for (unsigned shift = 0; shift < 64; shift += 7) {
                if (pos >= data.size())
                    fail("truncated maker protobuf varint");
                const uint8_t byte = data[pos++];
                if (shift == 63 && (byte & 0xfe))
                    fail("maker protobuf varint overflow");
                result |= uint64_t(byte & 0x7f) << shift;
                if (!(byte & 0x80))
                    return result;
            }
            fail("maker protobuf varint overflow");
        }

        std::vector<ProtoField> protobuf_fields(const std::span<const uint8_t> data) {
            std::vector<ProtoField> result;
            size_t pos = 0;
            while (pos < data.size()) {
                const uint64_t key = varint(data, pos);
                const uint32_t number = static_cast<uint32_t>(key >> 3);
                const uint8_t wire = static_cast<uint8_t>(key & 7);
                if (!number || number > 0x1fffffffu)
                    fail("invalid maker protobuf field number");
                ProtoField field;
                field.number = number;
                field.wire = wire;
                switch (wire) {
                case 0:
                    field.integer = varint(data, pos);
                    break;
                case 1:
                    if (data.size() - pos < 8)
                        fail("truncated maker protobuf fixed64");
                    field.bytes.assign(data.begin() + static_cast<ptrdiff_t>(pos),
                                       data.begin() + static_cast<ptrdiff_t>(pos + 8));
                    pos += 8;
                    break;
                case 2: {
                    const uint64_t length = varint(data, pos);
                    if (length > data.size() - pos)
                        fail("truncated maker protobuf bytes");
                    field.bytes.assign(data.begin() + static_cast<ptrdiff_t>(pos),
                                       data.begin() + static_cast<ptrdiff_t>(pos + length));
                    pos += static_cast<size_t>(length);
                    break;
                }
                case 5:
                    if (data.size() - pos < 4)
                        fail("truncated maker protobuf fixed32");
                    field.bytes.assign(data.begin() + static_cast<ptrdiff_t>(pos),
                                       data.begin() + static_cast<ptrdiff_t>(pos + 4));
                    pos += 4;
                    break;
                default:
                    fail(std::format("unsupported maker protobuf wire type {}", wire));
                }
                result.push_back(std::move(field));
            }
            return result;
        }

        const ProtoField* first(const std::vector<ProtoField>& fields, const uint32_t number) {
            const auto it = std::find_if(fields.begin(), fields.end(),
                                         [number](const auto& field) { return field.number == number; });
            return it == fields.end() ? nullptr : &*it;
        }

        std::optional<std::string> text(const std::vector<ProtoField>& fields, const uint32_t number) {
            const auto* field = first(fields, number);
            if (!field || field->wire != 2)
                return std::nullopt;
            return std::string(field->bytes.begin(), field->bytes.end());
        }

        std::optional<uint64_t> integer(const std::vector<ProtoField>& fields, const uint32_t number) {
            const auto* field = first(fields, number);
            if (!field || field->wire != 0)
                return std::nullopt;
            return field->integer;
        }

        std::optional<double> fixed_double(const std::vector<ProtoField>& fields, const uint32_t number) {
            const auto* field = first(fields, number);
            if (!field || field->wire != 1 || field->bytes.size() != 8)
                return std::nullopt;
            const double value = read_double(field->bytes, 0);
            if (!std::isfinite(value))
                fail(std::format("maker protobuf field {} is non-finite", number));
            return value;
        }

        std::map<uint32_t, std::vector<uint64_t>> nested_varints(const std::vector<ProtoField>& fields,
                                                                 const uint32_t number) {
            std::map<uint32_t, std::vector<uint64_t>> result;
            const auto* field = first(fields, number);
            if (!field || field->wire != 2)
                return result;
            for (const auto& nested : protobuf_fields(field->bytes))
                if (nested.wire == 0)
                    result[nested.number].push_back(nested.integer);
            return result;
        }

        std::vector<std::string> split(const std::string& value) {
            std::vector<std::string> result;
            std::stringstream stream(value);
            std::string part;
            while (std::getline(stream, part, '_'))
                result.push_back(std::move(part));
            return result;
        }

        InsvCalibrationProfile calibration_profile(const uint32_t field_number,
                                                   std::string field_name, const std::string& raw) {
            InsvCalibrationProfile profile;
            profile.protobuf_field = field_number;
            profile.field_name = std::move(field_name);
            profile.raw = raw;
            const auto parts = split(raw);
            try {
                if (parts.size() < 3)
                    throw std::runtime_error("too few fields");
                const int count = std::stoi(parts.front());
                if (count <= 0 || count > 8)
                    throw std::runtime_error("invalid lens count");
                const bool v6 = field_number == 111 || field_number == 112;
                const size_t fields_per_lens = v6 ? 27 : 19;
                if (parts.size() != 2 + static_cast<size_t>(count) * fields_per_lens)
                    throw std::runtime_error("unexpected field count");
                if (v6) {
                    size_t consumed = 0;
                    const auto packed = std::stoul(parts.back(), &consumed);
                    if (consumed != parts.back().size() || packed > std::numeric_limits<uint32_t>::max() ||
                        (packed >> 16) != 6)
                        throw std::runtime_error("unexpected V6 calibration generation");
                }
                for (int i = 0; i < count; ++i) {
                    const size_t at = 1 + static_cast<size_t>(i) * fields_per_lens;
                    auto number = [&](const size_t index) {
                        size_t consumed = 0;
                        const auto& token = parts[at + index];
                        const double value = std::stod(token, &consumed);
                        if (!std::isfinite(value) || (v6 && consumed != token.size()))
                            throw std::runtime_error("invalid numeric calibration value");
                        return value;
                    };
                    InsvLensCalibration lens;
                    lens.xi = number(0);
                    lens.fx = number(1);
                    lens.fy = number(2);
                    lens.cx = number(3);
                    lens.cy = number(4);
                    lens.yaw = number(5);
                    lens.pitch = number(6);
                    lens.roll = number(7);
                    lens.tx = number(8);
                    lens.ty = number(9);
                    lens.tz = number(10);
                    if (v6) {
                        auto& coefficients = lens.distortion_v6.emplace();
                        for (size_t j = 0; j < coefficients.size(); ++j)
                            coefficients[j] = number(11 + j);
                        if (lens.fx <= 0.0 || lens.fy <= 0.0)
                            throw std::runtime_error("non-positive V6 focal length");
                    } else {
                        lens.k1 = number(11);
                        lens.k2 = number(12);
                        lens.k3 = number(13);
                        lens.p1 = number(14);
                        lens.p2 = number(15);
                    }
                    const auto integer = [&](size_t index) {
                        const double value = number(index);
                        if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max() ||
                            (v6 && std::trunc(value) != value))
                            throw std::runtime_error("invalid integer calibration value");
                        return static_cast<int>(value);
                    };
                    lens.width = integer(fields_per_lens - 3);
                    lens.height = integer(fields_per_lens - 2);
                    lens.lens_type = integer(fields_per_lens - 1);
                    if (lens.width <= 0 || lens.height <= 0)
                        throw std::runtime_error("non-positive calibration dimensions");
                    profile.lenses.push_back(lens);
                }
            } catch (const std::exception& error) {
                LOG_DEBUG("Failed to parse INSV calibration profile: {}", error.what());
                profile.parse_error = error.what();
                profile.lenses.clear();
            }
            return profile;
        }

        InsvMakerMetadata parse_maker(const std::span<const uint8_t> payload) {
            InsvMakerMetadata result;
            const auto fields = protobuf_fields(payload);
            uint64_t body_hash = 14695981039346656037ULL;
            auto mix_byte = [&](const uint8_t byte) {
                body_hash ^= byte;
                body_hash *= 1099511628211ULL;
            };
            auto mix_u64 = [&](const uint64_t value) {
                for (unsigned shift = 0; shift < 64; shift += 8)
                    mix_byte(static_cast<uint8_t>((value >> shift) & 0xffu));
            };
            auto mix_bytes = [&](const std::span<const uint8_t> bytes) {
                mix_u64(bytes.size());
                for (const uint8_t b : bytes)
                    mix_byte(b);
            };
            auto mix_string = [&](const std::string_view text_val) {
                mix_u64(text_val.size());
                for (const char ch : text_val)
                    mix_byte(static_cast<uint8_t>(ch));
            };
            bool has_serial_identity = false;
            for (const auto& field : fields) {
                if (field.number == 1) {
                    result.serial_number_present = true;
                    mix_u64(1u);
                    mix_u64(field.wire);
                    if (field.wire == 2 && !field.bytes.empty()) {
                        mix_bytes(field.bytes);
                        has_serial_identity = true;
                    } else if (field.wire == 0) {
                        mix_u64(field.integer);
                        has_serial_identity = true;
                    }
                    continue; // Do not retain or emit serial data.
                }
                InsvRawProtobufField raw{field.number, field.wire, field.integer, field.bytes};
                result.raw_fields[field.number].push_back(std::move(raw));
            }
            result.serial_number_present = result.serial_number_present || first(fields, 1) != nullptr;
            result.camera_type = text(fields, 2).value_or("");
            result.firmware_version = text(fields, 3).value_or("");
            result.creation_time_raw = integer(fields, 7);
            result.file_size_raw = integer(fields, 9);
            result.total_time_raw = integer(fields, 10);
            result.dimensions = nested_varints(fields, 19);
            result.frame_rate_raw = integer(fields, 20);
            result.first_frame_timestamp_raw = integer(fields, 24);
            result.rolling_shutter_time_raw = fixed_double(fields, 25);
            result.window_crop_info = nested_varints(fields, 27);
            result.gyro_timestamp_raw = fixed_double(fields, 28);
            if (const auto value = integer(fields, 29))
                result.has_gyro_timestamp = *value != 0;
            if (const auto* field = first(fields, 31); field && field->wire == 2)
                result.gyro_calibration_raw = field->bytes;
            result.first_gps_timestamp_raw = integer(fields, 36);
            result.is_raw_gyro = integer(fields, 62).transform([](const auto value) { return value != 0; });
            result.pts_type_raw = integer(fields, 64);
            result.gyro_config = nested_varints(fields, 65);
            constexpr std::array<std::pair<uint32_t, std::string_view>, 7> profiles = {{{5, "offset"}, {53, "offset_v2"}, {54, "offset_v3"}, {55, "original_offset_v2"}, {56, "original_offset_v3"}, {111, "offset_v6"}, {112, "original_offset_v6"}}};
            for (const auto& [number, name] : profiles)
                if (const auto value = text(fields, number))
                    result.calibration_profiles.push_back(calibration_profile(number, std::string(name), *value));
            if (has_serial_identity || !result.calibration_profiles.empty()) {
                mix_u64(2u);
                mix_string(result.camera_type);
                mix_u64(result.calibration_profiles.size());
                for (const auto& profile : result.calibration_profiles) {
                    mix_u64(profile.protobuf_field);
                    mix_string(profile.raw);
                }
                result.body_fingerprint = body_hash;
            }
            return result;
        }

        std::string record_name(const uint16_t id) {
            switch (id) {
            case 0x000: return "OffsetsDirectory";
            case 0x002: return "Thumbnail";
            case 0x003: return "Gyro";
            case 0x004: return "Exposure";
            case 0x005: return "ThumbnailExt";
            case 0x006: return "TimelapseTimestamp";
            case 0x007: return "Gps";
            case 0x008: return "StarNum";
            case 0x009: return "AAAData";
            case 0x00b: return "AAASimulation";
            case 0x00e: return "Euler";
            case 0x017: return "TBox";
            case 0x020: return "Unknown20";
            case 0x021: return "Unknown21";
            case 0x025: return "Unknown25";
            case 0x026: return "Unknown26";
            case 0x101: return "MakerMetadataProtobuf";
            default: return "Unknown";
            }
        }

        bool known_layout(const uint16_t id) {
            return id == 0x003 || id == 0x004 || id == 0x007 || id == 0x009 || id == 0x101;
        }

        constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

        uint16_t canonical_chained_id(const uint8_t format, const uint8_t type) {
            // Chained v3 descriptors store [format, type, size], whereas
            // directory entries store [type, format, size, offset]. Normalize
            // both to the canonical little-endian u16 form (format << 8 | type).
            return static_cast<uint16_t>((static_cast<uint16_t>(format) << 8) | static_cast<uint16_t>(type));
        }

        void parse_imu(const std::span<const uint8_t> payload, InsvImuData& result,
                       const std::optional<double> accel_range, const std::optional<double> gyro_range,
                       const std::optional<bool> is_raw_gyro) {
            if (payload.empty())
                return;
            bool raw_layout = is_raw_gyro.value_or(false);
            if (!is_raw_gyro.has_value() && payload.size() % 56 != 0 && payload.size() % 20 == 0) {
                raw_layout = true;
            }
            if (raw_layout) {
                if (payload.size() % 20)
                    fail("gyro record size is not a positive multiple of 20 bytes");
                result.samples.reserve(result.samples.size() + payload.size() / 20);
                result.accelerometer_range_g = accel_range;
                result.gyroscope_range_deg_per_second = gyro_range;
                for (size_t pos = 0; pos < payload.size(); pos += 20) {
                    InsvImuSample sample;
                    sample.timestamp_raw = read_u64(payload, pos);
                    sample.timestamp_seconds = double(sample.timestamp_raw) / 1e6;
                    for (size_t c = 0; c < 3; ++c)
                        sample.accelerometer_raw[c] = read_u16(payload, pos + 8 + c * 2);
                    for (size_t c = 0; c < 3; ++c)
                        sample.gyroscope_raw[c] = read_u16(payload, pos + 14 + c * 2);
                    for (size_t c = 0; c < 3; ++c) {
                        sample.accelerometer_g[c] =
                            accel_range ? (double(sample.accelerometer_raw[c]) - 32768.0) / 32768.0 * *accel_range : 0.0;
                        sample.gyroscope_deg_per_second[c] =
                            gyro_range ? (double(sample.gyroscope_raw[c]) - 32768.0) / 32768.0 * *gyro_range : 0.0;
                    }
                    result.samples.push_back(sample);
                }
                return;
            }

            if (payload.size() % 56)
                fail("calibrated gyro record size is not a positive multiple of 56 bytes");
            result.samples.reserve(result.samples.size() + payload.size() / 56);
            result.timestamp_units = "milliseconds (parser-derived)";
            result.accelerometer_units = "g (float64)";
            result.gyroscope_units = "degrees/second (converted from float64 rad/s)";
            for (size_t pos = 0; pos < payload.size(); pos += 56) {
                InsvImuSample sample;
                sample.timestamp_raw = read_u64(payload, pos);
                sample.timestamp_seconds = double(sample.timestamp_raw) / 1e3;
                for (size_t c = 0; c < 3; ++c) {
                    const double accel = read_double(payload, pos + 8 + c * 8);
                    const double gyro_rad = read_double(payload, pos + 32 + c * 8);
                    if (!std::isfinite(accel) || !std::isfinite(gyro_rad))
                        fail("calibrated gyro record contains a non-finite value");
                    sample.accelerometer_g[c] = accel;
                    sample.gyroscope_deg_per_second[c] = gyro_rad * kRadToDeg;
                }
                result.samples.push_back(sample);
            }
        }

        void parse_exposure(const std::span<const uint8_t> payload, InsvExposureData& result,
                            const std::optional<bool> is_raw_gyro) {
            if (payload.empty())
                return;
            if (payload.size() % 16)
                fail("exposure record size is not a positive multiple of 16 bytes");
            const bool millisecond_clock = !is_raw_gyro.value_or(false);
            const double timestamp_scale = millisecond_clock ? 1e3 : 1e6;
            if (millisecond_clock)
                result.timestamp_units = "milliseconds (parser-derived)";
            result.samples.reserve(result.samples.size() + payload.size() / 16);
            for (size_t pos = 0; pos < payload.size(); pos += 16) {
                InsvExposureSample sample;
                sample.timestamp_raw = read_u64(payload, pos);
                sample.timestamp_seconds = double(sample.timestamp_raw) / timestamp_scale;
                sample.value = read_double(payload, pos + 8);
                if (!std::isfinite(sample.value))
                    fail("exposure record contains a non-finite value");
                result.samples.push_back(sample);
            }
        }

        void parse_gps(const std::span<const uint8_t> payload, InsvGpsData& result) {
            if (payload.empty())
                return;
            if (payload.size() % 53)
                fail("GPS record size is not a positive multiple of 53 bytes");
            result.samples.reserve(result.samples.size() + payload.size() / 53);
            for (size_t pos = 0; pos < payload.size(); pos += 53) {
                InsvGpsSample sample;
                const auto seconds = read_u64(payload, pos);
                const auto millis = read_u16(payload, pos + 8);
                sample.unix_timestamp = double(seconds) + double(millis) / 1000.0;
                sample.fix = static_cast<char>(payload[pos + 10]);
                if (sample.unix_timestamp <= 0.0 && sample.fix == '\0')
                    continue;
                sample.latitude_degrees = read_double(payload, pos + 11);
                const char lat_dir = static_cast<char>(payload[pos + 19]);
                sample.longitude_degrees = read_double(payload, pos + 20);
                const char lon_dir = static_cast<char>(payload[pos + 28]);
                sample.speed_m_per_second = read_double(payload, pos + 29);
                sample.track_degrees = read_double(payload, pos + 37);
                sample.altitude_m = read_double(payload, pos + 45);
                if (lat_dir == 'S')
                    sample.latitude_degrees = -std::abs(sample.latitude_degrees);
                if (lon_dir == 'W')
                    sample.longitude_degrees = -std::abs(sample.longitude_degrees);
                if (!std::isfinite(sample.unix_timestamp) || !std::isfinite(sample.latitude_degrees) ||
                    !std::isfinite(sample.longitude_degrees) || !std::isfinite(sample.speed_m_per_second) ||
                    !std::isfinite(sample.track_degrees) || !std::isfinite(sample.altitude_m))
                    fail("GPS record contains a non-finite value");
                result.acquired_count += sample.fix == 'A';
                result.samples.push_back(sample);
            }
            result.usable_fix_present = result.acquired_count != 0;
        }

        template <typename T>
        json samples_json(const std::vector<T>& samples, const auto& encode) {
            json result = json::array();
            if (samples.empty())
                return result;
            for (const size_t index : std::array<size_t, 3>{0, samples.size() / 2, samples.size() - 1}) {
                if (std::find_if(result.begin(), result.end(), [index](const auto& row) { return row.value("index", size_t(-1)) == index; }) != result.end())
                    continue;
                auto row = encode(samples[index]);
                row["index"] = index;
                result.push_back(std::move(row));
            }
            return result;
        }

        json uint_map_json(const std::map<uint32_t, std::vector<uint64_t>>& values) {
            json result = json::object();
            for (const auto& [key, list] : values)
                result[std::to_string(key)] = list;
            return result;
        }

        json lens_json(const InsvLensCalibration& lens) {
            json result = {{"xi", lens.xi}, {"fx", lens.fx}, {"fy", lens.fy}, {"cx", lens.cx}, {"cy", lens.cy}, {"yaw", lens.yaw}, {"pitch", lens.pitch}, {"roll", lens.roll}, {"tx", lens.tx}, {"ty", lens.ty}, {"tz", lens.tz}, {"k1", lens.k1}, {"k2", lens.k2}, {"k3", lens.k3}, {"p1", lens.p1}, {"p2", lens.p2}, {"width", lens.width}, {"height", lens.height}, {"lens_type", lens.lens_type}};
            if (lens.distortion_v6) {
                for (const char* key : {"k1", "k2", "k3", "p1", "p2"})
                    result.erase(key);
                result["distortion_v6"] = *lens.distortion_v6;
            }
            return result;
        }

        json maker_json(const InsvMakerMetadata& maker) {
            json raw = json::object();
            for (const auto& [number, fields] : maker.raw_fields) {
                auto& output = raw[std::to_string(number)] = json::array();
                for (const auto& field : fields) {
                    json row = {{"wire", field.wire}};
                    if (field.wire == 0)
                        row["value"] = field.varint;
                    else
                        row["hex"] = hex(field.bytes);
                    output.push_back(std::move(row));
                }
            }
            json profiles = json::array();
            for (const auto& profile : maker.calibration_profiles) {
                json row = {{"protobuf_field", profile.protobuf_field}, {"field_name", profile.field_name}, {"raw", profile.raw}, {"lenses", json::array()}, {"parse_error", profile.parse_error}};
                for (const auto& lens : profile.lenses)
                    row["lenses"].push_back(lens_json(lens));
                profiles.push_back(std::move(row));
            }
            json result = {{"serial_number_present", maker.serial_number_present}, {"camera_type", maker.camera_type}, {"firmware_version", maker.firmware_version}, {"dimensions", uint_map_json(maker.dimensions)}, {"window_crop_info", uint_map_json(maker.window_crop_info)}, {"calibration_profiles", profiles}, {"gyro_calibration_raw_hex", hex(maker.gyro_calibration_raw)}, {"raw_protobuf_fields", raw}};
            auto optional_integer = [&result](const char* name, const auto& value) {
                result[name] = value ? json(*value) : json(nullptr);
            };
            optional_integer("creation_time_raw", maker.creation_time_raw);
            optional_integer("file_size_raw", maker.file_size_raw);
            optional_integer("total_time_raw", maker.total_time_raw);
            optional_integer("frame_rate_raw", maker.frame_rate_raw);
            optional_integer("first_frame_timestamp_raw", maker.first_frame_timestamp_raw);
            optional_integer("first_gps_timestamp_raw", maker.first_gps_timestamp_raw);
            optional_integer("pts_type_raw", maker.pts_type_raw);
            optional_integer("rolling_shutter_time_raw", maker.rolling_shutter_time_raw);
            optional_integer("gyro_timestamp_raw", maker.gyro_timestamp_raw);
            optional_integer("has_gyro_timestamp", maker.has_gyro_timestamp);
            optional_integer("is_raw_gyro", maker.is_raw_gyro);
            result["gyro_config"] = uint_map_json(maker.gyro_config);
            return result;
        }
    } // namespace

    InsvMetadata readInsvMetadata(const std::filesystem::path& path, const InsvReadOptions options) {
        check_stop(options.stop);
        if (options.max_trailer_bytes < footer_size || options.max_directory_bytes < 10 || options.max_record_bytes < 64)
            fail("configured read bounds are too small");
        std::error_code error;
        const uintmax_t size_raw = lfs::core::native_fs::file_size(path, error);
        if (error)
            fail("cannot stat input " + path.string() + ": " + error.message());
        if (size_raw < footer_size)
            fail("file is smaller than the terminal trailer footer");
        const uint64_t file_size = static_cast<uint64_t>(size_raw);
        std::ifstream input(lfs::core::native_fs::native_path(path), std::ios::binary);
        if (!input)
            fail("cannot open input " + path.string());
        const auto footer = read_at(input, file_size - footer_size, footer_size, options, file_size, footer_size);
        const auto magic_bytes = std::string(reinterpret_cast<const char*>(footer.data() + footer_size - trailer_magic.size()),
                                             trailer_magic.size());
        if (magic_bytes != trailer_magic)
            fail("terminal trailer magic is missing or invalid");
        const uint8_t footer_format = footer[0];
        const uint8_t footer_type = footer[1];
        const uint16_t footer_id = canonical_chained_id(footer_format, footer_type);
        const uint32_t directory_length = read_u32(footer, 2);
        const uint32_t trailer_length = read_u32(footer, 38);
        const uint32_t trailer_version = read_u32(footer, 42);
        const bool has_root_directory = footer_id == 0;
        const bool legacy_records = trailer_version == 3 && !has_root_directory && footer_type != 0;
        if (!has_root_directory && !legacy_records)
            fail(std::format("unexpected footer id 0x{:x} for trailer version {}", footer_id, trailer_version));
        if (trailer_length < footer_size || trailer_length > options.max_trailer_bytes || trailer_length > file_size)
            fail(std::format("invalid trailer length {}", trailer_length));
        const uint64_t trailer_start = file_size - trailer_length;
        const uint64_t payload_limit = trailer_length - footer_size;

        InsvMetadata result;
        result.input = path;
        result.file_size = file_size;
        result.terminal_magic = std::string(trailer_magic);
        result.trailer_version = trailer_version;
        result.trailer_length = trailer_length;
        result.trailer_start = trailer_start;
        result.directory_length = legacy_records ? 0 : directory_length;
        struct Entry {
            uint16_t id;
            uint32_t size;
            uint32_t offset;
        };
        std::vector<Entry> entries;
        auto parse_directory_table = [&](const uint64_t dir_offset, const uint32_t dir_length,
                                         const uint64_t record_limit) {
            if (!dir_length || dir_length > options.max_directory_bytes || dir_offset + dir_length > payload_limit ||
                dir_length % 10)
                fail(std::format("invalid directory length {}", dir_length));
            const auto directory = read_at(input, trailer_start + dir_offset, dir_length, options, file_size,
                                           options.max_directory_bytes);
            uint64_t total_record_bytes = 0;
            for (size_t pos = 0; pos < directory.size(); pos += 10) {
                check_stop(options.stop);
                const Entry entry{read_u16(directory, pos), read_u32(directory, pos + 2), read_u32(directory, pos + 6)};
                if (!entry.id && !entry.size && !entry.offset)
                    continue;
                if (uint64_t(entry.offset) + uint64_t(entry.size) > record_limit)
                    fail(std::format("record 0x{:x} overlaps directory/footer or exceeds trailer payload", entry.id));
                if (entry.size > options.max_record_bytes)
                    fail(std::format("record 0x{:x} size {} exceeds configured bound {}", entry.id, entry.size,
                                     options.max_record_bytes));
                const bool exact_duplicate = std::any_of(entries.begin(), entries.end(), [&](const Entry& existing) {
                    return existing.id == entry.id && existing.offset == entry.offset && existing.size == entry.size;
                });
                if (exact_duplicate)
                    continue;
                if (entry.size > record_limit - total_record_bytes)
                    fail("record directory total exceeds bounded trailer payload");
                total_record_bytes += entry.size;
                entries.push_back(entry);
            }
        };
        if (legacy_records) {
            // Version 3 chained trailers place a six-byte [format, type, size]
            // descriptor after each payload; the final descriptor occupies the
            // first six bytes of the 78-byte footer.
            constexpr uint32_t descriptor_size = 6;
            uint32_t end = uint32_t(payload_limit);
            uint8_t format = footer_format;
            uint8_t type = footer_type;
            uint32_t size = directory_length;
            bool saw_maker = false;
            while (true) {
                check_stop(options.stop);
                const uint16_t id = canonical_chained_id(format, type);
                if (id == 0) {
                    if (size > 0 && size <= end && size <= options.max_directory_bytes && (size % 10) == 0) {
                        const uint32_t dir_offset = end - size;
                        result.directory_length = size;
                        parse_directory_table(dir_offset, size, dir_offset);
                        break;
                    }
                    if (size == 0 && !entries.empty()) {
                        // Tolerate zero-filled padding prefix after valid records.
                        const auto prefix = read_at(input, trailer_start, end, options, file_size,
                                                    options.max_trailer_bytes);
                        if (std::all_of(prefix.begin(), prefix.end(), [](const uint8_t b) { return b == 0; }))
                            break;
                    }
                    fail(std::format("legacy record 0x{:x} size {} exceeds bounded trailer payload (remaining {})",
                                     id, size, end));
                }
                if (type == 0 || size > end || size > options.max_record_bytes) {
                    // Some v3 recordings retain an untagged raw block at the
                    // start of the trailer before the earliest framed record.
                    // Always fail closed if the terminal footer record itself is
                    // invalid or if no maker metadata has been recovered yet.
                    if (!entries.empty() && saw_maker)
                        break;
                    fail(std::format("legacy record 0x{:x} size {} exceeds bounded trailer payload (remaining {}, max {})",
                                     id, size, end, options.max_record_bytes));
                }
                if (entries.size() >= options.max_directory_bytes / descriptor_size)
                    fail("legacy record descriptors exceed configured bound");
                const uint32_t start = end - size;
                entries.push_back({id, size, start});
                if (id == 0x101)
                    saw_maker = true;
                if (start == 0)
                    break;
                if (start < descriptor_size)
                    fail("legacy record descriptor is truncated");
                end = start - descriptor_size;
                const auto descriptor = read_at(input, trailer_start + end, descriptor_size, options, file_size, descriptor_size);
                format = descriptor[0];
                type = descriptor[1];
                size = read_u32(descriptor, 2);
            }
        } else {
            if (!directory_length || directory_length > options.max_directory_bytes || directory_length > payload_limit ||
                directory_length % 10)
                fail(std::format("invalid directory length {}", directory_length));
            const uint64_t record_limit = payload_limit - directory_length;
            parse_directory_table(record_limit, directory_length, record_limit);
        }
        auto ordered_entries = entries;
        std::sort(ordered_entries.begin(), ordered_entries.end(),
                  [](const Entry& a, const Entry& b) { return a.offset < b.offset; });
        for (size_t i = 1; i < ordered_entries.size(); ++i) {
            const auto& previous = ordered_entries[i - 1];
            const auto& current = ordered_entries[i];
            if (previous.size > 0 && current.size > 0 &&
                uint64_t(previous.offset) + previous.size > current.offset)
                fail(std::format("records 0x{:x} and 0x{:x} overlap", previous.id, current.id));
        }
        // Parse maker metadata before sensor records.  Directory order is a
        // file detail; scaling must not depend on the maker record preceding
        // record 0x003.
        for (const auto entry : ordered_entries) {
            if (entry.id != 0x101 || entry.size == 0)
                continue;
            if (result.maker)
                fail("duplicate maker metadata records are ambiguous");
            const auto payload = read_at(input, trailer_start + entry.offset, entry.size, options, file_size,
                                         options.max_record_bytes);
            result.maker = parse_maker(payload);
        }
        if (options.maker_only)
            return result;
        const std::optional<bool> is_raw_gyro = result.maker ? result.maker->is_raw_gyro : std::nullopt;
        for (const auto entry : ordered_entries) {
            check_stop(options.stop);
            InsvRecordDescriptor descriptor;
            descriptor.id = entry.id;
            descriptor.name = record_name(entry.id);
            descriptor.size = entry.size;
            descriptor.trailer_offset = entry.offset;
            descriptor.known_layout = known_layout(entry.id);
            if (entry.id == 0x101 || entry.id == 0x003 || entry.id == 0x004 || entry.id == 0x007 || entry.id == 0x009) {
                const auto payload = entry.size > 0
                                         ? read_at(input, trailer_start + entry.offset, entry.size, options, file_size,
                                                   options.max_record_bytes)
                                         : std::vector<uint8_t>{};
                descriptor.decoded = true;
                descriptor.payload_retained = false;
                if (entry.id == 0x101) {
                    // Parsed in the first pass so sensor scaling is
                    // independent of directory ordering.
                } else if (entry.id == 0x003) {
                    if (!payload.empty()) {
                        result.has_imu_record = true;
                        std::optional<double> accel_range, gyro_range;
                        if (result.maker) {
                            if (const auto it = result.maker->gyro_config.find(1);
                                it != result.maker->gyro_config.end() && !it->second.empty())
                                accel_range = double(it->second.front());
                            if (const auto it = result.maker->gyro_config.find(2);
                                it != result.maker->gyro_config.end() && !it->second.empty())
                                gyro_range = double(it->second.front());
                        }
                        parse_imu(payload, result.imu, accel_range, gyro_range, is_raw_gyro);
                    }
                } else if (entry.id == 0x004) {
                    if (!payload.empty()) {
                        result.has_exposure_record = true;
                        parse_exposure(payload, result.exposure, is_raw_gyro);
                    }
                } else if (entry.id == 0x007) {
                    if (!payload.empty()) {
                        result.has_gps_record = true;
                        parse_gps(payload, result.gps);
                    }
                }
            } else {
                const auto opaque = entry.size > 0
                                        ? read_at(input, trailer_start + entry.offset, entry.size, options, file_size,
                                                  options.max_record_bytes)
                                        : std::vector<uint8_t>{};
                descriptor.payload_retained = !opaque.empty();
                descriptor.opaque_payload = opaque;
                const auto prefix_size = std::min<uint32_t>(entry.size, 64);
                const auto prefix = std::span<const uint8_t>(opaque).first(prefix_size);
                descriptor.first_bytes_hex = hex(prefix);
                descriptor.interpretation = "opaque: public parser layout not established; bytes retained but not decoded";
            }
            result.records.push_back(std::move(descriptor));
        }
        if (std::any_of(entries.begin(), entries.end(), [](const auto& e) { return e.id == 0x101; }) && !result.maker)
            fail("maker metadata record could not be decoded");
        return result;
    }

    nlohmann::json insvMetadataToJson(const InsvMetadata& metadata) {
        json records = json::array();
        for (const auto& record : metadata.records)
            records.push_back({{"id", record.id}, {"name", record.name}, {"size", record.size}, {"trailer_offset", record.trailer_offset}, {"known_layout", record.known_layout}, {"decoded", record.decoded}, {"payload_retained", record.payload_retained}, {"first_bytes_hex", record.first_bytes_hex}, {"interpretation", record.interpretation}});
        json result = {{"input", metadata.input.string()}, {"file_size", metadata.file_size}, {"terminal_magic", metadata.terminal_magic}, {"trailer_version", metadata.trailer_version}, {"trailer_length", metadata.trailer_length}, {"trailer_start", metadata.trailer_start}, {"directory_length", metadata.directory_length}, {"records", records}, {"has_imu_record", metadata.has_imu_record}, {"has_exposure_record", metadata.has_exposure_record}, {"has_gps_record", metadata.has_gps_record}, {"has_rig_extrinsics", metadata.has_rig_extrinsics}, {"rig_extrinsics_status", metadata.rig_extrinsics_status}, {"video_clock_status", metadata.video_clock_status}, {"provenance_trailer", metadata.provenance_trailer}, {"provenance_records", metadata.provenance_records}, {"provenance_trailer_url", metadata.provenance_trailer_url}, {"provenance_record_url", metadata.provenance_record_url}, {"provenance_maker_url", metadata.provenance_maker_url}};
        const bool has_lens_parameters = metadata.maker && std::any_of(
                                                               metadata.maker->calibration_profiles.begin(), metadata.maker->calibration_profiles.end(),
                                                               [](const auto& profile) { return profile.parse_error.empty() && !profile.lenses.empty(); });
        result["has_per_lens_calibration"] = has_lens_parameters;
        result["has_raw_lens_orientation_translation"] = has_lens_parameters;
        // The legacy flag describes a validated rigid transform, not absence
        // of the vendor's raw per-lens orientation/translation fields.
        result["rig_extrinsics_validated"] = metadata.has_rig_extrinsics;
        if (metadata.maker)
            result["maker"] = maker_json(*metadata.maker);
        result["imu"] = {{"sample_count", metadata.imu.samples.size()}, {"timestamp_units", metadata.imu.timestamp_units}, {"accelerometer_units", metadata.imu.accelerometer_units}, {"gyroscope_units", metadata.imu.gyroscope_units}, {"channel_order", metadata.imu.channel_order}, {"timestamp_units_verified_by_public_parser", metadata.imu.timestamp_units_verified_by_public_parser}, {"scale_units_verified_by_public_parser", metadata.imu.scale_units_verified_by_public_parser}, {"accelerometer_range_g", metadata.imu.accelerometer_range_g ? json(*metadata.imu.accelerometer_range_g) : json(nullptr)}, {"gyroscope_range_deg_per_second", metadata.imu.gyroscope_range_deg_per_second ? json(*metadata.imu.gyroscope_range_deg_per_second) : json(nullptr)}, {"samples", samples_json(metadata.imu.samples, [](const auto& sample) { return json{
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           {"timestamp_raw", sample.timestamp_raw},
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           {"timestamp_seconds", sample.timestamp_seconds},
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           {"accelerometer_raw", sample.accelerometer_raw},
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           {"gyroscope_raw", sample.gyroscope_raw},
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           {"accelerometer_g", sample.accelerometer_g},
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           {"gyroscope_deg_per_second", sample.gyroscope_deg_per_second}}; })}};
        result["exposure"] = {{"sample_count", metadata.exposure.samples.size()}, {"timestamp_units", metadata.exposure.timestamp_units}, {"value_units", metadata.exposure.value_units}, {"value_units_verified", metadata.exposure.value_units_verified}, {"samples", samples_json(metadata.exposure.samples, [](const auto& sample) { return json{
                                                                                                                                                                                                                                                                                                                                             {"timestamp_raw", sample.timestamp_raw},
                                                                                                                                                                                                                                                                                                                                             {"timestamp_seconds", sample.timestamp_seconds},
                                                                                                                                                                                                                                                                                                                                             {"value", sample.value}}; })}};
        result["gps"] = {{"sample_count", metadata.gps.samples.size()}, {"acquired_count", metadata.gps.acquired_count}, {"units", metadata.gps.units}, {"usable_fix_present", metadata.gps.usable_fix_present}, {"samples", samples_json(metadata.gps.samples, [](const auto& sample) { return json{
                                                                                                                                                                                                                                                                                             {"unix_timestamp", sample.unix_timestamp},
                                                                                                                                                                                                                                                                                             {"fix", std::string(1, sample.fix)},
                                                                                                                                                                                                                                                                                             {"latitude_degrees", sample.latitude_degrees},
                                                                                                                                                                                                                                                                                             {"longitude_degrees", sample.longitude_degrees},
                                                                                                                                                                                                                                                                                             {"speed_m_per_second", sample.speed_m_per_second},
                                                                                                                                                                                                                                                                                             {"track_degrees", sample.track_degrees},
                                                                                                                                                                                                                                                                                             {"altitude_m", sample.altitude_m}}; })}};
        return result;
    }
} // namespace lfs::slam
