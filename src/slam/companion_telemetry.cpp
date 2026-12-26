/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "companion_telemetry.hpp"

#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numbers>
#include <span>
#include <string_view>

namespace lfs::slam {
    namespace {
        constexpr size_t kMaxTelemetryFileBytes = 64u * 1024u * 1024u;
        constexpr size_t kMaxSamplesPerStream = 2'000'000u;
        constexpr size_t kMaxLineBytes = 64u * 1024u;
        constexpr size_t kMaxColumns = 64u;

        std::string toLowerAscii(std::string_view s) {
            std::string out;
            out.reserve(s.size());
            for (const unsigned char c : s)
                out.push_back(static_cast<char>(std::tolower(c)));
            return out;
        }

        std::string_view trimAscii(std::string_view s) {
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
                s.remove_prefix(1);
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
                s.remove_suffix(1);
            return s;
        }

        bool parseDoubleStrict(std::string_view s, double& out) noexcept {
            s = trimAscii(s);
            if (s.empty())
                return false;
            const char* begin = s.data();
            const char* end = begin + s.size();
            const auto res = std::from_chars(begin, end, out);
            return res.ec == std::errc{} && res.ptr == end && std::isfinite(out);
        }

        bool parseDoublePrefix(std::string_view s, double& out) noexcept {
            s = trimAscii(s);
            if (s.empty())
                return false;
            const char* begin = s.data();
            const char* end = begin + s.size();
            const auto res = std::from_chars(begin, end, out);
            return res.ec == std::errc{} && std::isfinite(out);
        }

        bool readBoundedFile(const std::filesystem::path& path, std::vector<uint8_t>& out) {
            std::error_code ec;
            if (!core::native_fs::is_regular_file(path, ec))
                return false;
            const auto sz = core::native_fs::file_size(path, ec);
            if (ec || sz == 0 || sz > kMaxTelemetryFileBytes)
                return false;
            std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary);
            if (!in)
                return false;
            out.resize(static_cast<size_t>(sz));
            in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
            return static_cast<size_t>(in.gcount()) == out.size();
        }

        bool readBoundedText(const std::filesystem::path& path, std::string& out) {
            std::error_code ec;
            if (!core::native_fs::is_regular_file(path, ec))
                return false;
            const auto sz = core::native_fs::file_size(path, ec);
            if (ec || sz == 0 || sz > kMaxTelemetryFileBytes)
                return false;
            std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary);
            if (!in)
                return false;
            out.resize(static_cast<size_t>(sz));
            in.read(out.data(), static_cast<std::streamsize>(out.size()));
            return static_cast<size_t>(in.gcount()) == out.size();
        }

        std::vector<std::string_view> splitCsvLine(std::string_view line, char delim) {
            std::vector<std::string_view> cols;
            if (line.size() > kMaxLineBytes)
                return cols;
            if (!line.empty() && line.back() == '\r')
                line.remove_suffix(1);
            if (delim == ' ') {
                size_t i = 0;
                while (i < line.size() && cols.size() < kMaxColumns) {
                    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i])))
                        ++i;
                    if (i >= line.size())
                        break;
                    const size_t start = i;
                    while (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i])))
                        ++i;
                    cols.push_back(line.substr(start, i - start));
                }
                return cols;
            }
            size_t start = 0;
            while (start <= line.size() && cols.size() < kMaxColumns) {
                const size_t pos = line.find(delim, start);
                if (pos == std::string_view::npos) {
                    cols.push_back(trimAscii(line.substr(start)));
                    break;
                }
                cols.push_back(trimAscii(line.substr(start, pos - start)));
                start = pos + 1;
            }
            return cols;
        }

        char detectDelimiter(std::string_view line) noexcept {
            const size_t commas = static_cast<size_t>(std::count(line.begin(), line.end(), ','));
            const size_t semis = static_cast<size_t>(std::count(line.begin(), line.end(), ';'));
            const size_t tabs = static_cast<size_t>(std::count(line.begin(), line.end(), '\t'));
            if (commas >= semis && commas >= tabs && commas > 0)
                return ',';
            if (semis >= tabs && semis > 0)
                return ';';
            if (tabs > 0)
                return '\t';
            return ' ';
        }

        enum class TimeUnit { Unknown,
                              Seconds,
                              Milliseconds,
                              Microseconds,
                              Nanoseconds };

        double unitScaleSeconds(const TimeUnit unit) noexcept {
            switch (unit) {
            case TimeUnit::Seconds: return 1.0;
            case TimeUnit::Milliseconds: return 1e-3;
            case TimeUnit::Microseconds: return 1e-6;
            case TimeUnit::Nanoseconds: return 1e-9;
            case TimeUnit::Unknown: return 1.0;
            }
            return 1.0;
        }

        TimeUnit inferHeaderTimeUnit(std::string_view col_lower) noexcept {
            if (col_lower.find("_ns") != std::string_view::npos || col_lower.find("nano") != std::string_view::npos)
                return TimeUnit::Nanoseconds;
            if (col_lower.find("_us") != std::string_view::npos || col_lower.find("micro") != std::string_view::npos)
                return TimeUnit::Microseconds;
            if (col_lower.find("_ms") != std::string_view::npos || col_lower.find("milli") != std::string_view::npos)
                return TimeUnit::Milliseconds;
            if (col_lower == "t_s" || col_lower == "time_s" || col_lower == "seconds" || col_lower == "sec" ||
                col_lower.ends_with("_s") || col_lower.ends_with("_sec"))
                return TimeUnit::Seconds;
            return TimeUnit::Unknown;
        }

        // Infers timestamp unit from median sample interval (typical IMU 10-2000 Hz) and total span.
        TimeUnit inferTimeUnitFromValues(const std::vector<double>& raw_times, const double duration_seconds) {
            if (raw_times.size() < 2) {
                if (raw_times.empty())
                    return TimeUnit::Seconds;
                const double v = std::abs(raw_times.front());
                if (v >= 1e14)
                    return TimeUnit::Nanoseconds;
                if (v >= 1e11)
                    return TimeUnit::Microseconds;
                if (v >= 1e8)
                    return TimeUnit::Milliseconds;
                return TimeUnit::Seconds;
            }
            std::vector<double> dts;
            dts.reserve(std::min<size_t>(raw_times.size() - 1, 2048));
            for (size_t i = 1; i < raw_times.size() && dts.size() < 2048; ++i) {
                const double dt = raw_times[i] - raw_times[i - 1];
                if (dt > 0.0 && std::isfinite(dt))
                    dts.push_back(dt);
            }
            if (dts.empty())
                return TimeUnit::Seconds;
            const size_t mid = dts.size() / 2;
            std::nth_element(dts.begin(), dts.begin() + mid, dts.end());
            const double med_dt = dts[mid];
            const double span = raw_times.back() - raw_times.front();
            if (duration_seconds > 0.5 && span > 0.0) {
                // Compare implied duration against video duration for each candidate unit.
                constexpr std::array<std::pair<TimeUnit, double>, 4> kUnits = {{
                    {TimeUnit::Seconds, 1.0},
                    {TimeUnit::Milliseconds, 1e-3},
                    {TimeUnit::Microseconds, 1e-6},
                    {TimeUnit::Nanoseconds, 1e-9},
                }};
                TimeUnit best_unit = TimeUnit::Unknown;
                double best_log_err = std::numeric_limits<double>::infinity();
                for (const auto& [unit, scale] : kUnits) {
                    const double dt_s = med_dt * scale;
                    const double dur_s = span * scale;
                    if (dt_s < 1e-5 || dt_s > 2.0)
                        continue;
                    const double ratio = dur_s / duration_seconds;
                    if (ratio >= 0.1 && ratio <= 10.0) {
                        const double err = std::abs(std::log(ratio));
                        if (err < best_log_err) {
                            best_log_err = err;
                            best_unit = unit;
                        }
                    }
                }
                if (best_unit != TimeUnit::Unknown)
                    return best_unit;
            }
            if (med_dt >= 1e5)
                return TimeUnit::Nanoseconds;
            if (med_dt >= 1e2)
                return TimeUnit::Microseconds;
            if (med_dt >= 0.5)
                return TimeUnit::Milliseconds;
            return TimeUnit::Seconds;
        }

        struct RawVec3 {
            double raw_t = 0.0;
            Eigen::Vector3d value = Eigen::Vector3d::Zero();
        };

        struct RawGps {
            double raw_t = 0.0;
            double lat_deg = 0.0;
            double lon_deg = 0.0;
            double alt_m = 0.0;
            double dop = 1.0;
        };

        bool validLatLon(const double lat, const double lon) noexcept {
            return std::isfinite(lat) && std::isfinite(lon) &&
                   std::abs(lat) <= 90.0 && std::abs(lon) <= 180.0 &&
                   (std::abs(lat) > 1e-6 || std::abs(lon) > 1e-6);
        }

        std::optional<double> parseFirstFrameTimestampCsv(const std::filesystem::path& path,
                                                          TimeUnit& unit_out) {
            std::string text;
            if (!readBoundedText(path, text))
                return std::nullopt;
            std::vector<double> values;
            values.reserve(1024);
            size_t pos = 0;
            bool checked_header = false;
            int ts_col = -1;
            char delim = ',';
            while (pos < text.size() && values.size() < 4096) {
                size_t nl = text.find('\n', pos);
                if (nl == std::string::npos)
                    nl = text.size();
                const std::string_view line = trimAscii(std::string_view(text).substr(pos, nl - pos));
                pos = nl + 1;
                if (line.empty() || line[0] == '#')
                    continue;
                if (!checked_header) {
                    checked_header = true;
                    delim = detectDelimiter(line);
                    const auto cols = splitCsvLine(line, delim);
                    bool any_alpha = false;
                    for (size_t i = 0; i < cols.size(); ++i) {
                        const std::string low = toLowerAscii(cols[i]);
                        if (std::ranges::any_of(low, [](unsigned char c) { return std::isalpha(c); }))
                            any_alpha = true;
                        if (low.find("time") != std::string::npos || low == "ts" || low == "t" || low == "t_s") {
                            ts_col = static_cast<int>(i);
                            const auto u = inferHeaderTimeUnit(low);
                            if (u != TimeUnit::Unknown)
                                unit_out = u;
                        }
                    }
                    if (any_alpha)
                        continue;
                }
                const auto cols = splitCsvLine(line, delim);
                if (cols.empty())
                    continue;
                const size_t col_idx = ts_col >= 0 ? static_cast<size_t>(ts_col) : (cols.size() >= 2 ? cols.size() - 1 : 0);
                if (col_idx >= cols.size())
                    continue;
                double v = 0.0;
                if (parseDoubleStrict(cols[col_idx], v))
                    values.push_back(v);
            }
            if (values.empty())
                return std::nullopt;
            if (unit_out == TimeUnit::Unknown)
                unit_out = inferTimeUnitFromValues(values, 0.0);
            return values.front();
        }

        // Parses a 3-axis OpenCamera Sensors CSV (*_gyro.csv / *_accel.csv).
        // Handles both `x,y,z,timestamp` (OpenCamera default) and `timestamp,x,y,z` with or without headers.
        bool parseOpenCameraAxisCsv(const std::filesystem::path& path,
                                    std::vector<RawVec3>& out,
                                    TimeUnit& unit_out,
                                    const std::stop_token stop) {
            std::string text;
            if (!readBoundedText(path, text))
                return false;

            std::vector<std::array<double, 4>> rows;
            rows.reserve(4096);
            int t_col = -1, x_col = -1, y_col = -1, z_col = -1;
            bool checked_header = false;
            char delim = ',';
            size_t pos = 0;

            while (pos < text.size() && out.size() < kMaxSamplesPerStream && rows.size() < kMaxSamplesPerStream) {
                if (stop.stop_requested())
                    return false;
                size_t nl = text.find('\n', pos);
                if (nl == std::string::npos)
                    nl = text.size();
                const std::string_view line = trimAscii(std::string_view(text).substr(pos, nl - pos));
                pos = nl + 1;
                if (line.empty() || line[0] == '#' || line.size() > kMaxLineBytes)
                    continue;
                if (!checked_header) {
                    checked_header = true;
                    delim = detectDelimiter(line);
                    const auto cols = splitCsvLine(line, delim);
                    bool any_alpha = false;
                    for (size_t i = 0; i < cols.size(); ++i) {
                        const std::string low = toLowerAscii(cols[i]);
                        if (std::ranges::any_of(low, [](unsigned char c) { return std::isalpha(c); }))
                            any_alpha = true;
                        if (low.find("time") != std::string::npos || low == "t" || low == "ts" || low == "t_s") {
                            t_col = static_cast<int>(i);
                            const auto u = inferHeaderTimeUnit(low);
                            if (u != TimeUnit::Unknown)
                                unit_out = u;
                        } else if (low == "x" || low.ends_with("_x") || low == "gx" || low == "ax" || low == "wx") {
                            x_col = static_cast<int>(i);
                        } else if (low == "y" || low.ends_with("_y") || low == "gy" || low == "ay" || low == "wy") {
                            y_col = static_cast<int>(i);
                        } else if (low == "z" || low.ends_with("_z") || low == "gz" || low == "az" || low == "wz") {
                            z_col = static_cast<int>(i);
                        }
                    }
                    if (any_alpha)
                        continue;
                }
                const auto cols = splitCsvLine(line, delim);
                if (cols.size() < 4)
                    continue;
                if (t_col >= 0 && x_col >= 0 && y_col >= 0 && z_col >= 0) {
                    const size_t max_c = static_cast<size_t>(std::max({t_col, x_col, y_col, z_col}));
                    if (max_c >= cols.size())
                        continue;
                    double t = 0.0, x = 0.0, y = 0.0, z = 0.0;
                    if (parseDoubleStrict(cols[static_cast<size_t>(t_col)], t) &&
                        parseDoubleStrict(cols[static_cast<size_t>(x_col)], x) &&
                        parseDoubleStrict(cols[static_cast<size_t>(y_col)], y) &&
                        parseDoubleStrict(cols[static_cast<size_t>(z_col)], z)) {
                        if (out.size() < kMaxSamplesPerStream)
                            out.push_back({t, Eigen::Vector3d(x, y, z)});
                    }
                } else {
                    std::array<double, 4> vals{};
                    if (parseDoubleStrict(cols[0], vals[0]) &&
                        parseDoubleStrict(cols[1], vals[1]) &&
                        parseDoubleStrict(cols[2], vals[2]) &&
                        parseDoubleStrict(cols[3], vals[3])) {
                        rows.push_back(vals);
                    }
                }
            }

            if (!rows.empty()) {
                // Determine whether timestamp is column 3 (OpenCamera: x,y,z,ts) or column 0 (ts,x,y,z).
                auto is_monotonic_col = [&](const size_t c) {
                    size_t inc = 0, dec = 0;
                    const size_t check_n = std::min<size_t>(rows.size(), 64);
                    for (size_t i = 1; i < check_n; ++i) {
                        if (rows[i][c] > rows[i - 1][c])
                            ++inc;
                        else if (rows[i][c] < rows[i - 1][c])
                            ++dec;
                    }
                    return inc > 0 && dec == 0;
                };
                const bool col3_mono = is_monotonic_col(3);
                const bool col0_mono = is_monotonic_col(0);
                const bool ts_last = col3_mono && (!col0_mono || std::abs(rows.front()[3]) >= std::abs(rows.front()[0]));
                out.reserve(std::min(kMaxSamplesPerStream, out.size() + rows.size()));
                for (const auto& r : rows) {
                    if (out.size() >= kMaxSamplesPerStream)
                        break;
                    if (ts_last)
                        out.push_back({r[3], Eigen::Vector3d(r[0], r[1], r[2])});
                    else
                        out.push_back({r[0], Eigen::Vector3d(r[1], r[2], r[3])});
                }
            }
            return !out.empty();
        }

        bool parseOpenCameraGpsCsv(const std::filesystem::path& path,
                                   std::vector<RawGps>& out,
                                   TimeUnit& unit_out,
                                   const std::stop_token stop) {
            std::string text;
            if (!readBoundedText(path, text))
                return false;
            int t_col = -1, lat_col = -1, lon_col = -1, alt_col = -1, dop_col = -1;
            bool checked_header = false;
            char delim = ',';
            size_t pos = 0;
            while (pos < text.size() && out.size() < kMaxSamplesPerStream) {
                if (stop.stop_requested())
                    return false;
                size_t nl = text.find('\n', pos);
                if (nl == std::string::npos)
                    nl = text.size();
                const std::string_view line = trimAscii(std::string_view(text).substr(pos, nl - pos));
                pos = nl + 1;
                if (line.empty() || line[0] == '#')
                    continue;
                if (!checked_header) {
                    checked_header = true;
                    delim = detectDelimiter(line);
                    const auto cols = splitCsvLine(line, delim);
                    bool any_alpha = false;
                    for (size_t i = 0; i < cols.size(); ++i) {
                        const std::string low = toLowerAscii(cols[i]);
                        if (std::ranges::any_of(low, [](unsigned char c) { return std::isalpha(c); }))
                            any_alpha = true;
                        if (low.find("time") != std::string::npos || low == "t" || low == "ts") {
                            t_col = static_cast<int>(i);
                            const auto u = inferHeaderTimeUnit(low);
                            if (u != TimeUnit::Unknown)
                                unit_out = u;
                        } else if (low == "lat" || low == "latitude") {
                            lat_col = static_cast<int>(i);
                        } else if (low == "lon" || low == "lng" || low == "longitude") {
                            lon_col = static_cast<int>(i);
                        } else if (low == "alt" || low == "altitude" || low == "ele") {
                            alt_col = static_cast<int>(i);
                        } else if (low == "dop" || low == "hdop" || low == "accuracy") {
                            dop_col = static_cast<int>(i);
                        }
                    }
                    if (any_alpha)
                        continue;
                }
                const auto cols = splitCsvLine(line, delim);
                if (cols.size() < 3)
                    continue;
                double t = 0.0, lat = 0.0, lon = 0.0, alt = 0.0, dop = 1.0;
                if (lat_col >= 0 && lon_col >= 0) {
                    const size_t tc = t_col >= 0 ? static_cast<size_t>(t_col) : cols.size() - 1;
                    if (tc >= cols.size() || static_cast<size_t>(lat_col) >= cols.size() ||
                        static_cast<size_t>(lon_col) >= cols.size())
                        continue;
                    if (!parseDoubleStrict(cols[tc], t) ||
                        !parseDoubleStrict(cols[static_cast<size_t>(lat_col)], lat) ||
                        !parseDoubleStrict(cols[static_cast<size_t>(lon_col)], lon))
                        continue;
                    if (alt_col >= 0 && static_cast<size_t>(alt_col) < cols.size())
                        (void)parseDoubleStrict(cols[static_cast<size_t>(alt_col)], alt);
                    if (dop_col >= 0 && static_cast<size_t>(dop_col) < cols.size())
                        (void)parseDoubleStrict(cols[static_cast<size_t>(dop_col)], dop);
                } else if (cols.size() >= 4) {
                    // OpenCamera Sensors GPS format: lat, lon, alt, ..., timestamp_ns
                    if (!parseDoubleStrict(cols[0], lat) || !parseDoubleStrict(cols[1], lon) ||
                        !parseDoubleStrict(cols[2], alt) || !parseDoubleStrict(cols.back(), t))
                        continue;
                } else {
                    continue;
                }
                if (validLatLon(lat, lon))
                    out.push_back({t, lat, lon, alt, dop > 0.0 ? std::min(dop, 10.0) : 1.0});
            }
            return !out.empty();
        }

        // Minimal bounded wire-format protobuf reader for VideoIMUCapture .pb files.
        struct PbField {
            uint32_t number = 0;
            uint8_t wire_type = 0;
            uint64_t varint = 0;
            uint64_t fixed64 = 0;
            uint32_t fixed32 = 0;
            std::span<const uint8_t> bytes;
        };

        bool readVarint(std::span<const uint8_t> buf, size_t& pos, uint64_t& out) noexcept {
            out = 0;
            unsigned shift = 0;
            while (pos < buf.size() && shift < 64) {
                const uint8_t b = buf[pos++];
                // On the 10th byte (shift == 63), only bit 0 fits in uint64_t and continuation must be 0.
                if (shift == 63 && (b & 0xFEU) != 0)
                    return false;
                out |= uint64_t(b & 0x7FU) << shift;
                if ((b & 0x80U) == 0)
                    return true;
                shift += 7;
            }
            return false;
        }

        bool nextPbField(std::span<const uint8_t> buf, size_t& pos, PbField& out) noexcept {
            if (pos >= buf.size())
                return false;
            uint64_t key = 0;
            if (!readVarint(buf, pos, key))
                return false;
            out = PbField{};
            out.number = static_cast<uint32_t>(key >> 3);
            out.wire_type = static_cast<uint8_t>(key & 0x07U);
            if (out.number == 0)
                return false;
            switch (out.wire_type) {
            case 0:
                return readVarint(buf, pos, out.varint);
            case 1:
                if (pos + 8 > buf.size())
                    return false;
                std::memcpy(&out.fixed64, buf.data() + pos, 8);
                pos += 8;
                return true;
            case 2: {
                uint64_t len = 0;
                if (!readVarint(buf, pos, len) || len > buf.size() - pos)
                    return false;
                out.bytes = buf.subspan(pos, static_cast<size_t>(len));
                pos += static_cast<size_t>(len);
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

        double u64ToDouble(uint64_t bits) noexcept {
            double v = 0.0;
            std::memcpy(&v, &bits, sizeof(v));
            return v;
        }

        float u32ToFloat(uint32_t bits) noexcept {
            float v = 0.0f;
            std::memcpy(&v, &bits, sizeof(v));
            return v;
        }

        bool decodePbVec3(std::span<const uint8_t> bytes, Eigen::Vector3d& out) noexcept {
            if (bytes.size() == 12) {
                float v[3] = {};
                std::memcpy(v, bytes.data(), 12);
                out = Eigen::Vector3d(v[0], v[1], v[2]);
                return out.allFinite();
            }
            if (bytes.size() == 24) {
                double v[3] = {};
                std::memcpy(v, bytes.data(), 24);
                out = Eigen::Vector3d(v[0], v[1], v[2]);
                return out.allFinite();
            }
            // Submessage with fields 1=x, 2=y, 3=z (float or double).
            size_t pos = 0;
            PbField f;
            int mask = 0;
            out = Eigen::Vector3d::Zero();
            while (nextPbField(bytes, pos, f)) {
                if (f.number >= 1 && f.number <= 3) {
                    if (f.wire_type == 5) {
                        out[int(f.number - 1)] = double(u32ToFloat(f.fixed32));
                        mask |= (1 << (f.number - 1));
                    } else if (f.wire_type == 1) {
                        out[int(f.number - 1)] = u64ToDouble(f.fixed64);
                        mask |= (1 << (f.number - 1));
                    }
                }
            }
            return mask == 7 && out.allFinite();
        }

        bool decodeVideoImuPbSample(std::span<const uint8_t> bytes,
                                    std::optional<RawVec3>& gyro_out,
                                    std::optional<RawVec3>& accel_out) noexcept {
            size_t pos = 0;
            PbField f;
            bool has_t = false;
            double raw_t = 0.0;
            std::vector<double> gyro_vals, accel_vals;
            Eigen::Vector3d g_vec = Eigen::Vector3d::Zero();
            Eigen::Vector3d a_vec = Eigen::Vector3d::Zero();
            bool has_g = false, has_a = false;
            std::array<double, 6> flat{};
            int flat_mask = 0;

            while (nextPbField(bytes, pos, f)) {
                if (f.number == 1 && f.wire_type == 0) {
                    raw_t = static_cast<double>(static_cast<int64_t>(f.varint));
                    has_t = true;
                } else if (f.number == 1 && f.wire_type == 1) {
                    raw_t = u64ToDouble(f.fixed64);
                    has_t = std::isfinite(raw_t);
                } else if (f.number == 2 && f.wire_type == 2) {
                    has_g = decodePbVec3(f.bytes, g_vec);
                } else if (f.number == 3 && f.wire_type == 2) {
                    has_a = decodePbVec3(f.bytes, a_vec);
                } else if (f.number == 2 && (f.wire_type == 5 || f.wire_type == 1)) {
                    const double val = f.wire_type == 5 ? double(u32ToFloat(f.fixed32)) : u64ToDouble(f.fixed64);
                    gyro_vals.push_back(val);
                    flat[0] = val;
                    flat_mask |= (1 << 0);
                } else if (f.number == 3 && (f.wire_type == 5 || f.wire_type == 1)) {
                    const double val = f.wire_type == 5 ? double(u32ToFloat(f.fixed32)) : u64ToDouble(f.fixed64);
                    accel_vals.push_back(val);
                    flat[1] = val;
                    flat_mask |= (1 << 1);
                } else if (f.number >= 4 && f.number <= 7 && (f.wire_type == 5 || f.wire_type == 1)) {
                    const double val = f.wire_type == 5 ? double(u32ToFloat(f.fixed32)) : u64ToDouble(f.fixed64);
                    flat[f.number - 2] = val;
                    flat_mask |= (1 << (f.number - 2));
                }
            }
            if (!has_t)
                return false;
            if (!has_g && gyro_vals.size() == 3) {
                g_vec = Eigen::Vector3d(gyro_vals[0], gyro_vals[1], gyro_vals[2]);
                has_g = g_vec.allFinite();
            }
            if (!has_a && accel_vals.size() == 3) {
                a_vec = Eigen::Vector3d(accel_vals[0], accel_vals[1], accel_vals[2]);
                has_a = a_vec.allFinite();
            }
            if (!has_g && !has_a && flat_mask == 0x3F) {
                g_vec = Eigen::Vector3d(flat[0], flat[1], flat[2]);
                a_vec = Eigen::Vector3d(flat[3], flat[4], flat[5]);
                has_g = g_vec.allFinite();
                has_a = a_vec.allFinite();
            }
            if (has_g)
                gyro_out = RawVec3{raw_t, g_vec};
            if (has_a)
                accel_out = RawVec3{raw_t, a_vec};
            return has_g || has_a;
        }

        bool parseVideoImuCapturePb(const std::filesystem::path& path,
                                    std::vector<RawVec3>& gyro_out,
                                    std::vector<RawVec3>& accel_out,
                                    std::optional<double>& frame0_raw_out,
                                    const std::stop_token stop) {
            std::vector<uint8_t> data;
            if (!readBoundedFile(path, data))
                return false;

            const std::span<const uint8_t> buf(data);
            size_t pos = 0;
            PbField f;
            while (pos < buf.size() &&
                   (gyro_out.size() < kMaxSamplesPerStream || accel_out.size() < kMaxSamplesPerStream)) {
                if (stop.stop_requested())
                    return false;
                if (!nextPbField(buf, pos, f)) {
                    gyro_out.clear();
                    accel_out.clear();
                    frame0_raw_out.reset();
                    return false;
                }
                if (f.wire_type != 2)
                    continue;
                // Field 1: repeated IMU sample; Field 2/3: repeated frame metadata or nested IMU samples.
                std::optional<RawVec3> g, a;
                if (decodeVideoImuPbSample(f.bytes, g, a)) {
                    if (g && gyro_out.size() < kMaxSamplesPerStream)
                        gyro_out.push_back(*g);
                    if (a && accel_out.size() < kMaxSamplesPerStream)
                        accel_out.push_back(*a);
                } else if (!frame0_raw_out) {
                    // Check for frame timestamp submessage (field 1 = time_ns varint).
                    size_t fpos = 0;
                    PbField sub;
                    while (nextPbField(f.bytes, fpos, sub)) {
                        if (sub.number == 1 && sub.wire_type == 0 && sub.varint > 0) {
                            frame0_raw_out = static_cast<double>(static_cast<int64_t>(sub.varint));
                            break;
                        }
                    }
                }
            }
            return gyro_out.size() >= 20;
        }

        bool parseCombinedCsv(const std::filesystem::path& path,
                              std::vector<RawVec3>& gyro_out,
                              std::vector<RawVec3>& accel_out,
                              std::vector<RawGps>& gps_out,
                              TimeUnit& unit_out,
                              const std::stop_token stop) {
            std::string text;
            if (!readBoundedText(path, text))
                return false;

            int t_col = -1, type_col = -1;
            int gx_col = -1, gy_col = -1, gz_col = -1;
            int ax_col = -1, ay_col = -1, az_col = -1;
            int x_col = -1, y_col = -1, z_col = -1;
            int lat_col = -1, lon_col = -1, alt_col = -1, dop_col = -1;
            bool checked_header = false;
            bool headerless_7col = false;
            char delim = ',';
            size_t pos = 0;

            size_t processed_lines = 0;
            while (pos < text.size() && processed_lines < kMaxSamplesPerStream * 3) {
                if (stop.stop_requested())
                    return false;
                if (gyro_out.size() >= kMaxSamplesPerStream &&
                    accel_out.size() >= kMaxSamplesPerStream &&
                    gps_out.size() >= kMaxSamplesPerStream) {
                    break;
                }
                size_t nl = text.find('\n', pos);
                if (nl == std::string::npos)
                    nl = text.size();
                const std::string_view line = trimAscii(std::string_view(text).substr(pos, nl - pos));
                pos = nl + 1;
                ++processed_lines;
                if (line.empty() || line[0] == '#' || line.size() > kMaxLineBytes)
                    continue;
                if (!checked_header) {
                    checked_header = true;
                    delim = detectDelimiter(line);
                    const auto cols = splitCsvLine(line, delim);
                    bool any_alpha = false;
                    for (size_t i = 0; i < cols.size(); ++i) {
                        const std::string low = toLowerAscii(cols[i]);
                        if (std::ranges::any_of(low, [](unsigned char c) { return std::isalpha(c); }))
                            any_alpha = true;
                        if (low.find("time") != std::string::npos || low == "t" || low == "ts" || low == "t_s" ||
                            low == "elapsed_s" || low == "seconds_elapsed") {
                            if (t_col < 0)
                                t_col = static_cast<int>(i);
                            const auto u = inferHeaderTimeUnit(low);
                            if (u != TimeUnit::Unknown)
                                unit_out = u;
                        } else if (low == "type" || low == "sensor" || low == "sensor_type") {
                            type_col = static_cast<int>(i);
                        } else if (low == "gx" || low == "wx" || low == "gyro_x" || low == "gyrox" ||
                                   low == "angular_velocity_x" || low == "omega_x") {
                            gx_col = static_cast<int>(i);
                        } else if (low == "gy" || low == "wy" || low == "gyro_y" || low == "gyroy" ||
                                   low == "angular_velocity_y" || low == "omega_y") {
                            gy_col = static_cast<int>(i);
                        } else if (low == "gz" || low == "wz" || low == "gyro_z" || low == "gyroz" ||
                                   low == "angular_velocity_z" || low == "omega_z") {
                            gz_col = static_cast<int>(i);
                        } else if (low == "ax" || low == "accel_x" || low == "acc_x" || low == "accelx" ||
                                   low == "linear_acceleration_x") {
                            ax_col = static_cast<int>(i);
                        } else if (low == "ay" || low == "accel_y" || low == "acc_y" || low == "accely" ||
                                   low == "linear_acceleration_y") {
                            ay_col = static_cast<int>(i);
                        } else if (low == "az" || low == "accel_z" || low == "acc_z" || low == "accelz" ||
                                   low == "linear_acceleration_z") {
                            az_col = static_cast<int>(i);
                        } else if (low == "x") {
                            x_col = static_cast<int>(i);
                        } else if (low == "y") {
                            y_col = static_cast<int>(i);
                        } else if (low == "z") {
                            z_col = static_cast<int>(i);
                        } else if (low == "lat" || low == "latitude") {
                            lat_col = static_cast<int>(i);
                        } else if (low == "lon" || low == "lng" || low == "longitude") {
                            lon_col = static_cast<int>(i);
                        } else if (low == "alt" || low == "altitude" || low == "ele") {
                            alt_col = static_cast<int>(i);
                        } else if (low == "dop" || low == "hdop" || low == "accuracy") {
                            dop_col = static_cast<int>(i);
                        }
                    }
                    if (any_alpha) {
                        const bool has_direct_gyro = gx_col >= 0 && gy_col >= 0 && gz_col >= 0;
                        const bool has_typed_xyz = type_col >= 0 && x_col >= 0 && y_col >= 0 && z_col >= 0;
                        if (t_col < 0 || (!has_direct_gyro && !has_typed_xyz))
                            return false;
                        continue;
                    }
                    if (cols.size() == 7) {
                        // Headerless VideoIMUCapture / standard IMU CSV: timestamp, gx, gy, gz, ax, ay, az
                        headerless_7col = true;
                        t_col = 0;
                        gx_col = 1;
                        gy_col = 2;
                        gz_col = 3;
                        ax_col = 4;
                        ay_col = 5;
                        az_col = 6;
                    } else {
                        return false;
                    }
                }
                const auto cols = splitCsvLine(line, delim);
                if (t_col < 0 || static_cast<size_t>(t_col) >= cols.size())
                    continue;
                double t = 0.0;
                if (!parseDoubleStrict(cols[static_cast<size_t>(t_col)], t))
                    continue;

                if (type_col >= 0 && static_cast<size_t>(type_col) < cols.size() &&
                    x_col >= 0 && y_col >= 0 && z_col >= 0 &&
                    static_cast<size_t>(std::max({x_col, y_col, z_col})) < cols.size()) {
                    const std::string kind = toLowerAscii(cols[static_cast<size_t>(type_col)]);
                    double x = 0.0, y = 0.0, z = 0.0;
                    if (parseDoubleStrict(cols[static_cast<size_t>(x_col)], x) &&
                        parseDoubleStrict(cols[static_cast<size_t>(y_col)], y) &&
                        parseDoubleStrict(cols[static_cast<size_t>(z_col)], z)) {
                        if (kind.find("gyro") != std::string::npos) {
                            if (gyro_out.size() < kMaxSamplesPerStream)
                                gyro_out.push_back({t, Eigen::Vector3d(x, y, z)});
                        } else if (kind.find("accel") != std::string::npos || kind.find("acc") != std::string::npos) {
                            if (accel_out.size() < kMaxSamplesPerStream)
                                accel_out.push_back({t, Eigen::Vector3d(x, y, z)});
                        }
                    }
                    continue;
                }

                if (gx_col >= 0 && gy_col >= 0 && gz_col >= 0 &&
                    static_cast<size_t>(std::max({gx_col, gy_col, gz_col})) < cols.size()) {
                    double gx = 0.0, gy = 0.0, gz = 0.0;
                    if (parseDoubleStrict(cols[static_cast<size_t>(gx_col)], gx) &&
                        parseDoubleStrict(cols[static_cast<size_t>(gy_col)], gy) &&
                        parseDoubleStrict(cols[static_cast<size_t>(gz_col)], gz) &&
                        gyro_out.size() < kMaxSamplesPerStream) {
                        gyro_out.push_back({t, Eigen::Vector3d(gx, gy, gz)});
                    }
                }
                if (ax_col >= 0 && ay_col >= 0 && az_col >= 0 &&
                    static_cast<size_t>(std::max({ax_col, ay_col, az_col})) < cols.size()) {
                    double ax = 0.0, ay = 0.0, az = 0.0;
                    if (parseDoubleStrict(cols[static_cast<size_t>(ax_col)], ax) &&
                        parseDoubleStrict(cols[static_cast<size_t>(ay_col)], ay) &&
                        parseDoubleStrict(cols[static_cast<size_t>(az_col)], az) &&
                        accel_out.size() < kMaxSamplesPerStream) {
                        accel_out.push_back({t, Eigen::Vector3d(ax, ay, az)});
                    }
                }
                if (lat_col >= 0 && lon_col >= 0 &&
                    static_cast<size_t>(std::max(lat_col, lon_col)) < cols.size()) {
                    double lat = 0.0, lon = 0.0, alt = 0.0, dop = 1.0;
                    if (parseDoubleStrict(cols[static_cast<size_t>(lat_col)], lat) &&
                        parseDoubleStrict(cols[static_cast<size_t>(lon_col)], lon) &&
                        validLatLon(lat, lon)) {
                        if (alt_col >= 0 && static_cast<size_t>(alt_col) < cols.size())
                            (void)parseDoubleStrict(cols[static_cast<size_t>(alt_col)], alt);
                        if (dop_col >= 0 && static_cast<size_t>(dop_col) < cols.size())
                            (void)parseDoubleStrict(cols[static_cast<size_t>(dop_col)], dop);
                        if (gps_out.size() < kMaxSamplesPerStream)
                            gps_out.push_back({t, lat, lon, alt, dop > 0.0 ? std::min(dop, 10.0) : 1.0});
                    }
                }
            }
            (void)headerless_7col;
            return gyro_out.size() >= 20;
        }

        bool parseSrtTimestamp(std::string_view token, double& out_s) noexcept {
            token = trimAscii(token);
            int h = 0, m = 0, s = 0, frac = 0;
            const char* p = token.data();
            const char* end = p + token.size();
            auto read_i = [&](int& v) {
                const auto r = std::from_chars(p, end, v);
                if (r.ec != std::errc{} || v < 0)
                    return false;
                p = r.ptr;
                return true;
            };
            if (!read_i(h) || p >= end || *p != ':')
                return false;
            ++p;
            if (!read_i(m) || p >= end || *p != ':')
                return false;
            ++p;
            if (!read_i(s))
                return false;
            double sub = 0.0;
            if (p < end && (*p == ',' || *p == '.')) {
                ++p;
                const char* fs = p;
                if (!read_i(frac))
                    return false;
                sub = double(frac);
                for (size_t i = 0; i < static_cast<size_t>(p - fs); ++i)
                    sub *= 0.1;
            }
            out_s = double(h) * 3600.0 + double(m) * 60.0 + double(s) + sub;
            return std::isfinite(out_s);
        }

        std::optional<double> findLabeled(std::string_view lower_body, std::string_view key) noexcept {
            size_t pos = 0;
            while ((pos = lower_body.find(key, pos)) != std::string_view::npos) {
                const bool left_ok = pos == 0 ||
                                     (!std::isalnum(static_cast<unsigned char>(lower_body[pos - 1])) &&
                                      lower_body[pos - 1] != '_');
                size_t after = pos + key.size();
                if (left_ok && after < lower_body.size()) {
                    while (after < lower_body.size() && std::isspace(static_cast<unsigned char>(lower_body[after])))
                        ++after;
                    if (after < lower_body.size() && (lower_body[after] == ':' || lower_body[after] == '=')) {
                        ++after;
                        double v = 0.0;
                        if (parseDoublePrefix(lower_body.substr(after), v))
                            return v;
                    }
                }
                pos += key.size();
            }
            return std::nullopt;
        }

        bool parseSrtImu(const std::filesystem::path& path,
                         std::vector<RawVec3>& gyro_out,
                         std::vector<RawVec3>& accel_out,
                         std::vector<RawGps>& gps_out,
                         const std::stop_token stop) {
            std::string text;
            if (!readBoundedText(path, text))
                return false;
            size_t pos = 0;
            double cur_t = -1.0;
            while (pos < text.size()) {
                if (stop.stop_requested())
                    return false;
                if (gyro_out.size() >= kMaxSamplesPerStream &&
                    accel_out.size() >= kMaxSamplesPerStream &&
                    gps_out.size() >= kMaxSamplesPerStream) {
                    break;
                }
                size_t nl = text.find('\n', pos);
                if (nl == std::string::npos)
                    nl = text.size();
                const std::string_view line = trimAscii(std::string_view(text).substr(pos, nl - pos));
                pos = nl + 1;
                if (line.empty() || line.size() > kMaxLineBytes)
                    continue;
                if (const size_t arrow = line.find("-->"); arrow != std::string_view::npos) {
                    double t0 = 0.0, t1 = 0.0;
                    if (parseSrtTimestamp(line.substr(0, arrow), t0) &&
                        parseSrtTimestamp(line.substr(arrow + 3), t1)) {
                        cur_t = 0.5 * (t0 + t1);
                    }
                    continue;
                }
                if (cur_t < 0.0)
                    continue;
                const std::string low = toLowerAscii(line);
                const auto gx = findLabeled(low, "gx").value_or(findLabeled(low, "gyro_x").value_or(std::numeric_limits<double>::quiet_NaN()));
                const auto gy = findLabeled(low, "gy").value_or(findLabeled(low, "gyro_y").value_or(std::numeric_limits<double>::quiet_NaN()));
                const auto gz = findLabeled(low, "gz").value_or(findLabeled(low, "gyro_z").value_or(std::numeric_limits<double>::quiet_NaN()));
                if (std::isfinite(gx) && std::isfinite(gy) && std::isfinite(gz) &&
                    gyro_out.size() < kMaxSamplesPerStream)
                    gyro_out.push_back({cur_t, Eigen::Vector3d(gx, gy, gz)});

                const auto ax = findLabeled(low, "ax").value_or(findLabeled(low, "accel_x").value_or(std::numeric_limits<double>::quiet_NaN()));
                const auto ay = findLabeled(low, "ay").value_or(findLabeled(low, "accel_y").value_or(std::numeric_limits<double>::quiet_NaN()));
                const auto az = findLabeled(low, "az").value_or(findLabeled(low, "accel_z").value_or(std::numeric_limits<double>::quiet_NaN()));
                if (std::isfinite(ax) && std::isfinite(ay) && std::isfinite(az) &&
                    accel_out.size() < kMaxSamplesPerStream)
                    accel_out.push_back({cur_t, Eigen::Vector3d(ax, ay, az)});

                const auto lat = findLabeled(low, "lat").value_or(findLabeled(low, "latitude").value_or(std::numeric_limits<double>::quiet_NaN()));
                const auto lon = findLabeled(low, "lon").value_or(findLabeled(low, "longitude").value_or(std::numeric_limits<double>::quiet_NaN()));
                if (validLatLon(lat, lon) && gps_out.size() < kMaxSamplesPerStream) {
                    const double alt = findLabeled(low, "alt").value_or(findLabeled(low, "altitude").value_or(0.0));
                    gps_out.push_back({cur_t, lat, lon, alt, 1.0});
                }
            }
            return gyro_out.size() >= 20;
        }

        // Case-insensitive lookup for sibling files matching exact target filename in parent directory.
        std::filesystem::path findSiblingCaseInsensitive(const std::filesystem::path& dir,
                                                         std::string_view lower_name) {
            std::error_code ec;
            const auto direct = dir / core::utf8_to_path(std::string(lower_name));
            if (core::native_fs::is_regular_file(direct, ec))
                return direct;
            auto it = core::native_fs::directory_iterator(dir, ec);
            for (; !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
                std::error_code f_ec;
                if (!it->is_regular_file(f_ec) || f_ec)
                    continue;
                if (toLowerAscii(core::path_to_utf8(it->path().filename())) == lower_name)
                    return core::native_fs::entry_path(dir, it->path());
            }
            return {};
        }

        CompanionTelemetryResult finalizeResult(std::string format,
                                                std::vector<std::filesystem::path> source_paths,
                                                std::vector<RawVec3> raw_gyro,
                                                std::vector<RawVec3> raw_accel,
                                                std::vector<RawGps> raw_gps,
                                                TimeUnit gyro_unit,
                                                TimeUnit accel_unit,
                                                TimeUnit gps_unit,
                                                std::optional<double> frame0_raw,
                                                TimeUnit frame0_unit,
                                                const int display_rotation_degrees,
                                                const int video_width,
                                                const int video_height,
                                                const double video_fps,
                                                const double duration_seconds) {
            std::stable_sort(raw_gyro.begin(), raw_gyro.end(),
                             [](const RawVec3& a, const RawVec3& b) { return a.raw_t < b.raw_t; });
            std::stable_sort(raw_accel.begin(), raw_accel.end(),
                             [](const RawVec3& a, const RawVec3& b) { return a.raw_t < b.raw_t; });
            std::stable_sort(raw_gps.begin(), raw_gps.end(),
                             [](const RawGps& a, const RawGps& b) { return a.raw_t < b.raw_t; });

            auto resolve_vec_unit = [duration_seconds](const std::vector<RawVec3>& samples, TimeUnit u) {
                if (u != TimeUnit::Unknown || samples.empty())
                    return u == TimeUnit::Unknown ? TimeUnit::Seconds : u;
                std::vector<double> ts;
                ts.reserve(samples.size());
                for (const auto& s : samples)
                    ts.push_back(s.raw_t);
                return inferTimeUnitFromValues(ts, duration_seconds);
            };
            auto resolve_gps_unit = [duration_seconds](const std::vector<RawGps>& samples, TimeUnit u) {
                if (u != TimeUnit::Unknown || samples.empty())
                    return u == TimeUnit::Unknown ? TimeUnit::Seconds : u;
                std::vector<double> ts;
                ts.reserve(samples.size());
                for (const auto& s : samples)
                    ts.push_back(s.raw_t);
                return inferTimeUnitFromValues(ts, duration_seconds);
            };

            gyro_unit = resolve_vec_unit(raw_gyro, gyro_unit);
            accel_unit = resolve_vec_unit(raw_accel, accel_unit);
            gps_unit = resolve_gps_unit(raw_gps, gps_unit);
            if (frame0_unit == TimeUnit::Unknown)
                frame0_unit = gyro_unit;

            const double gyro_scale = unitScaleSeconds(gyro_unit);
            const double accel_scale = unitScaleSeconds(accel_unit);
            const double gps_scale = unitScaleSeconds(gps_unit);
            const double frame0_scale = unitScaleSeconds(frame0_unit);

            const double gyro_start_s = raw_gyro.front().raw_t * gyro_scale;
            const double gyro_span_s = std::max(0.0, (raw_gyro.back().raw_t - raw_gyro.front().raw_t) * gyro_scale);
            const double domain_tol_s = std::max(10.0, gyro_span_s + 5.0);

            // Anchor to frame[0] in seconds when in the same clock domain; otherwise anchor to gyro[0].
            double origin_s = gyro_start_s;
            if (frame0_raw && std::isfinite(*frame0_raw)) {
                const double frame0_s = (*frame0_raw) * frame0_scale;
                if (std::isfinite(frame0_s) && std::abs(frame0_s - gyro_start_s) <= domain_tol_s)
                    origin_s = frame0_s;
            }

            const Eigen::Matrix3d R_cv_from_android =
                androidSensorToUprightOpenCV(display_rotation_degrees, video_width, video_height);

            CompanionTelemetryResult result;
            result.format = std::move(format);
            result.source_paths = std::move(source_paths);
            auto& g = result.gpmf;
            g.recognized = true;
            g.device_name = "Android Companion Telemetry (" + result.format + ")";
            g.display_rotation_degrees = ((display_rotation_degrees % 360) + 360) % 360;
            g.video_fps = video_fps;
            g.duration_seconds = duration_seconds;
            g.stabilization_known = false;
            g.stabilization_off = true;

            g.gyroscope.reserve(raw_gyro.size());
            for (const auto& s : raw_gyro) {
                const double t_s = s.raw_t * gyro_scale - origin_s;
                if (!std::isfinite(t_s) || !s.value.allFinite())
                    continue;
                if (!g.gyroscope.empty() && t_s <= g.gyroscope.back().time_s)
                    continue;
                g.gyroscope.push_back({t_s, R_cv_from_android * s.value});
            }

            // Only retain auxiliary accelerometer/GPS streams whose normalized timeline is compatible with gyro.
            const double aux_tol_s = std::max(30.0, gyro_span_s + 15.0);
            if (!raw_accel.empty()) {
                const double accel_start_s = raw_accel.front().raw_t * accel_scale;
                const double accel_end_s = raw_accel.back().raw_t * accel_scale;
                const bool compatible = std::isfinite(accel_start_s) && std::isfinite(accel_end_s) &&
                                        std::abs(accel_start_s - gyro_start_s) <= aux_tol_s &&
                                        std::abs(accel_end_s - (gyro_start_s + gyro_span_s)) <= aux_tol_s;
                if (compatible) {
                    g.accelerometer.reserve(raw_accel.size());
                    for (const auto& s : raw_accel) {
                        const double t_s = s.raw_t * accel_scale - origin_s;
                        if (!std::isfinite(t_s) || !s.value.allFinite())
                            continue;
                        if (!g.accelerometer.empty() && t_s <= g.accelerometer.back().time_s)
                            continue;
                        g.accelerometer.push_back({t_s, R_cv_from_android * s.value});
                    }
                } else {
                    LOG_WARN("Discarding companion accelerometer stream with incompatible time domain");
                }
            }

            if (!raw_gps.empty()) {
                const double gps_start_s = raw_gps.front().raw_t * gps_scale;
                const bool compatible = std::isfinite(gps_start_s) &&
                                        std::abs(gps_start_s - gyro_start_s) <= aux_tol_s;
                if (compatible) {
                    g.gps.reserve(raw_gps.size());
                    for (const auto& s : raw_gps) {
                        const double t_s = s.raw_t * gps_scale - origin_s;
                        if (!std::isfinite(t_s))
                            continue;
                        if (!g.gps.empty() && t_s <= g.gps.back().time_s)
                            continue;
                        g.gps.push_back({t_s, s.lat_deg, s.lon_deg, s.alt_m, s.dop, 3});
                    }
                } else {
                    LOG_WARN("Discarding companion GPS stream with incompatible time domain");
                }
            }

            return result;
        }
    } // namespace

    Eigen::Matrix3d androidSensorToUprightOpenCV(const int display_rotation_degrees,
                                                 const int video_width,
                                                 const int video_height) noexcept {
        // Android rear camera native sensor is mounted landscape-left relative to the portrait
        // hardware sensor frame (+X_and right, +Y_and up, +Z_and out of screen):
        //   raw landscape-left OpenCV camera (+X right, +Y down, +Z forward):
        //     +X_raw = -Y_and, +Y_raw = -X_and, +Z_raw = -Z_and  (det = +1).
        // Rotating raw video clockwise by display_rotation_degrees maps portrait (90 deg) directly to
        // diag(1, -1, -1). If a video has baked portrait dimensions (height > width) with rotation 0,
        // apply the 90 deg portrait mapping directly.
        Eigen::Matrix3d cv_raw_from_android;
        cv_raw_from_android << 0.0, -1.0, 0.0,
            -1.0, 0.0, 0.0,
            0.0, 0.0, -1.0;
        int rot = ((display_rotation_degrees % 360) + 360) % 360;
        if (rot == 0 && video_width > 0 && video_height > 0 && video_height > video_width)
            rot = 90;
        if (rot == 0)
            return cv_raw_from_android;
        const double rad = double(rot) * (std::numbers::pi / 180.0);
        return Eigen::AngleAxisd(rad, Eigen::Vector3d::UnitZ()).toRotationMatrix() * cv_raw_from_android;
    }

    std::optional<CompanionTelemetryResult> readCompanionTelemetry(
        const std::filesystem::path& video_path,
        const int display_rotation_degrees,
        const int video_width,
        const int video_height,
        const double video_fps,
        const double duration_seconds,
        const std::stop_token stop) {
        if (video_path.empty() || stop.stop_requested())
            return std::nullopt;
        const auto dir = video_path.parent_path();
        if (dir.empty())
            return std::nullopt;
        const std::string stem_lower = toLowerAscii(core::path_to_utf8(video_path.stem()));
        if (stem_lower.empty())
            return std::nullopt;

        // 1. OpenCamera Sensors (*_gyro.csv, *_accel.csv, *_timestamps.csv, *_gps.csv).
        {
            auto gyro_path = findSiblingCaseInsensitive(dir, stem_lower + "_gyro.csv");
            if (gyro_path.empty())
                gyro_path = findSiblingCaseInsensitive(dir, stem_lower + ".gyro.csv");
            if (!gyro_path.empty()) {
                std::vector<RawVec3> gyro, accel;
                std::vector<RawGps> gps;
                TimeUnit unit = TimeUnit::Unknown;
                if (parseOpenCameraAxisCsv(gyro_path, gyro, unit, stop) && gyro.size() >= 20) {
                    std::vector<std::filesystem::path> sources = {gyro_path};
                    TimeUnit accel_unit = TimeUnit::Unknown;
                    auto accel_path = findSiblingCaseInsensitive(dir, stem_lower + "_accel.csv");
                    if (accel_path.empty())
                        accel_path = findSiblingCaseInsensitive(dir, stem_lower + ".accel.csv");
                    if (!accel_path.empty()) {
                        if (parseOpenCameraAxisCsv(accel_path, accel, accel_unit, stop))
                            sources.push_back(accel_path);
                    }
                    std::optional<double> frame0;
                    TimeUnit ts_unit = TimeUnit::Unknown;
                    auto ts_path = findSiblingCaseInsensitive(dir, stem_lower + "_timestamps.csv");
                    if (ts_path.empty())
                        ts_path = findSiblingCaseInsensitive(dir, stem_lower + "_frames.csv");
                    if (!ts_path.empty()) {
                        frame0 = parseFirstFrameTimestampCsv(ts_path, ts_unit);
                        if (frame0) {
                            sources.push_back(ts_path);
                        }
                    }
                    TimeUnit gps_unit = TimeUnit::Unknown;
                    auto gps_path = findSiblingCaseInsensitive(dir, stem_lower + "_gps.csv");
                    if (!gps_path.empty()) {
                        if (parseOpenCameraGpsCsv(gps_path, gps, gps_unit, stop))
                            sources.push_back(gps_path);
                    }
                    auto res = finalizeResult("opencamera_sensors", std::move(sources),
                                              std::move(gyro), std::move(accel), std::move(gps),
                                              unit, accel_unit, gps_unit, frame0, ts_unit,
                                              display_rotation_degrees,
                                              video_width, video_height, video_fps, duration_seconds);
                    if (res.gpmf.usableGyro()) {
                        LOG_INFO("Loaded OpenCamera Sensors companion telemetry for '{}': {} gyro, {} accel, {} gps",
                                 core::path_to_utf8(video_path.filename()),
                                 res.gpmf.gyroscope.size(), res.gpmf.accelerometer.size(), res.gpmf.gps.size());
                        return res;
                    }
                }
            }
        }

        // 2. VideoIMUCapture protobuf (.pb / _imu.pb).
        for (const std::string& suffix : {std::string(".pb"), std::string("_imu.pb"), std::string("_sensors.pb")}) {
            const auto pb_path = findSiblingCaseInsensitive(dir, stem_lower + suffix);
            if (pb_path.empty())
                continue;
            std::vector<RawVec3> gyro, accel;
            std::optional<double> frame0;
            if (parseVideoImuCapturePb(pb_path, gyro, accel, frame0, stop)) {
                auto res = finalizeResult("videoimucapture_pb", {pb_path},
                                          std::move(gyro), std::move(accel), {},
                                          TimeUnit::Unknown, TimeUnit::Unknown, TimeUnit::Unknown,
                                          frame0, TimeUnit::Unknown, display_rotation_degrees,
                                          video_width, video_height, video_fps, duration_seconds);
                if (res.gpmf.usableGyro()) {
                    LOG_INFO("Loaded VideoIMUCapture protobuf telemetry for '{}': {} gyro, {} accel",
                             core::path_to_utf8(video_path.filename()),
                             res.gpmf.gyroscope.size(), res.gpmf.accelerometer.size());
                    return res;
                }
            }
        }

        // 3. Generic companion CSV / TXT IMU+GPS logs (including VideoIMUCapture CSV).
        for (const std::string& suffix : {std::string(".csv"), std::string("_imu.csv"),
                                          std::string("_sensors.csv"), std::string("_telemetry.csv"),
                                          std::string(".txt"), std::string("_imu.txt")}) {
            const auto csv_path = findSiblingCaseInsensitive(dir, stem_lower + suffix);
            if (csv_path.empty())
                continue;
            std::vector<RawVec3> gyro, accel;
            std::vector<RawGps> gps;
            TimeUnit unit = TimeUnit::Unknown;
            if (parseCombinedCsv(csv_path, gyro, accel, gps, unit, stop)) {
                auto res = finalizeResult("companion_csv", {csv_path},
                                          std::move(gyro), std::move(accel), std::move(gps),
                                          unit, unit, unit, std::nullopt, unit, display_rotation_degrees,
                                          video_width, video_height, video_fps, duration_seconds);
                if (res.gpmf.usableGyro()) {
                    LOG_INFO("Loaded companion CSV telemetry for '{}': {} gyro, {} accel, {} gps",
                             core::path_to_utf8(video_path.filename()),
                             res.gpmf.gyroscope.size(), res.gpmf.accelerometer.size(), res.gpmf.gps.size());
                    return res;
                }
            }
        }

        // 4. Generic companion .srt containing IMU+GPS samples.
        if (const auto srt_path = findSiblingCaseInsensitive(dir, stem_lower + ".srt"); !srt_path.empty()) {
            std::vector<RawVec3> gyro, accel;
            std::vector<RawGps> gps;
            if (parseSrtImu(srt_path, gyro, accel, gps, stop)) {
                auto res = finalizeResult("companion_srt", {srt_path},
                                          std::move(gyro), std::move(accel), std::move(gps),
                                          TimeUnit::Seconds, TimeUnit::Seconds, TimeUnit::Seconds,
                                          0.0, TimeUnit::Seconds, display_rotation_degrees,
                                          video_width, video_height, video_fps, duration_seconds);
                if (res.gpmf.usableGyro()) {
                    LOG_INFO("Loaded companion SRT IMU telemetry for '{}': {} gyro, {} accel, {} gps",
                             core::path_to_utf8(video_path.filename()),
                             res.gpmf.gyroscope.size(), res.gpmf.accelerometer.size(), res.gpmf.gps.size());
                    return res;
                }
            }
        }

        return std::nullopt;
    }

} // namespace lfs::slam
