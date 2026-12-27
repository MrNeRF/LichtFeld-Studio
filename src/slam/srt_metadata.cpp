/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "srt_metadata.hpp"

#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>

namespace lfs::slam {
    namespace {
        constexpr size_t kMaxSrtFileBytes = 64u * 1024u * 1024u;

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

        bool parseDoublePrefix(std::string_view s, double& out, size_t* consumed = nullptr) {
            s = trimAscii(s);
            if (s.empty())
                return false;
            const char* begin = s.data();
            const char* end = s.data() + s.size();
            const auto res = std::from_chars(begin, end, out);
            if (res.ec != std::errc{} || !std::isfinite(out))
                return false;
            if (consumed)
                *consumed = static_cast<size_t>(res.ptr - begin);
            return true;
        }

        bool parseSrtTimestamp(std::string_view token, double& out_seconds) {
            token = trimAscii(token);
            // Format: HH:MM:SS,mmm or HH:MM:SS.mmm (also tolerate H:MM:SS,mmm)
            int h = 0, m = 0, s = 0, ms = 0;
            const char* p = token.data();
            const char* end = p + token.size();
            auto read_int = [&](int& v) -> bool {
                const auto r = std::from_chars(p, end, v);
                if (r.ec != std::errc{} || v < 0)
                    return false;
                p = r.ptr;
                return true;
            };
            if (!read_int(h) || p >= end || *p != ':')
                return false;
            ++p;
            if (!read_int(m) || p >= end || *p != ':')
                return false;
            ++p;
            if (!read_int(s))
                return false;
            if (p < end && (*p == ',' || *p == '.')) {
                ++p;
                const char* frac_start = p;
                if (!read_int(ms))
                    return false;
                const size_t digits = static_cast<size_t>(p - frac_start);
                double frac = static_cast<double>(ms);
                for (size_t i = 0; i < digits; ++i)
                    frac *= 0.1;
                out_seconds = double(h) * 3600.0 + double(m) * 60.0 + double(s) + frac;
                return std::isfinite(out_seconds);
            }
            out_seconds = double(h) * 3600.0 + double(m) * 60.0 + double(s);
            return std::isfinite(out_seconds);
        }

        bool parseTimeRangeLine(std::string_view line, double& t0, double& t1) {
            const size_t arrow = line.find("-->");
            if (arrow == std::string_view::npos)
                return false;
            const std::string_view left = trimAscii(line.substr(0, arrow));
            const std::string_view right = trimAscii(line.substr(arrow + 3));
            if (!parseSrtTimestamp(left, t0) || !parseSrtTimestamp(right, t1))
                return false;
            if (t1 < t0)
                std::swap(t0, t1);
            return true;
        }

        bool validLatLon(double lat, double lon) {
            if (!std::isfinite(lat) || !std::isfinite(lon))
                return false;
            if (std::abs(lat) > 90.0 || std::abs(lon) > 180.0)
                return false;
            if (std::abs(lat) <= 1e-6 && std::abs(lon) <= 1e-6)
                return false;
            return true;
        }

        // Legacy flight readouts also allow a space separator, with a mandatory unit.
        std::optional<double> findLabeledNumber(std::string_view lower_body, std::string_view key,
                                                std::string_view unit = {}) {
            size_t pos = 0;
            std::optional<double> measured;
            while ((pos = lower_body.find(key, pos)) != std::string_view::npos) {
                const bool left_ok = pos == 0 ||
                                     (!std::isalnum(static_cast<unsigned char>(lower_body[pos - 1])) &&
                                      lower_body[pos - 1] != '_');
                size_t after = pos + key.size();
                if (left_ok && after < lower_body.size()) {
                    while (after < lower_body.size() &&
                           std::isspace(static_cast<unsigned char>(lower_body[after]))) {
                        ++after;
                    }
                    if (after < lower_body.size() && (lower_body[after] == ':' || lower_body[after] == '='))
                        ++after;
                    else if (unit.empty() || after == pos + key.size()) {
                        pos += key.size();
                        continue;
                    }
                    auto value = trimAscii(lower_body.substr(after));
                    if (!unit.empty() && value.starts_with('+') && !value.starts_with("+-"))
                        value.remove_prefix(1);
                    double val = 0.0;
                    size_t consumed = 0;
                    if (parseDoublePrefix(value, val, &consumed)) {
                        if (unit.empty())
                            return val;
                        const auto rest = value.substr(consumed);
                        if (trimAscii(rest.substr(0, rest.find_first_of(",\r\n"))) == unit) {
                            if (measured)
                                return std::nullopt;
                            measured = val;
                        }
                    }
                }
                pos += key.size();
            }
            return measured;
        }

        // Parses Potensic/DJI-style `GPS:(a,b)` or `GPS (a, b, c)` tuples.
        struct ParsedBlock {
            bool valid = false;
            std::string format;
            double lat_deg = 0.0;
            double lon_deg = 0.0;
            double alt_m = 0.0;
            double relative_alt_m = 0.0;
            bool has_absolute_alt = false;
            bool has_relative_alt = false;
        };

        ParsedBlock parseTelemetryBody(std::string_view body) {
            ParsedBlock out;
            const std::string lower = toLowerAscii(body);

            // 1. DJI modern bracketed format: [latitude: 43.73] [longitude: -81.70] [rel_alt: 122.0 abs_alt: 310.0]
            if (const auto lat = findLabeledNumber(lower, "latitude")) {
                const auto lon = findLabeledNumber(lower, "longitude");
                if (lon && validLatLon(*lat, *lon)) {
                    out.valid = true;
                    out.format = "dji";
                    out.lat_deg = *lat;
                    out.lon_deg = *lon;
                    if (const auto abs_alt = findLabeledNumber(lower, "abs_alt")) {
                        out.alt_m = *abs_alt;
                        out.has_absolute_alt = true;
                    } else if (const auto alt = findLabeledNumber(lower, "altitude")) {
                        out.alt_m = *alt;
                        out.has_absolute_alt = true;
                    }
                    if (const auto rel_alt = findLabeledNumber(lower, "rel_alt")) {
                        out.relative_alt_m = *rel_alt;
                        out.has_relative_alt = true;
                        if (!out.has_absolute_alt)
                            out.alt_m = *rel_alt;
                    }
                    return out;
                }
            }

            // 2. Potensic & legacy DJI parenthesized GPS: `GPS:(-81.707985,43.733658)` or `GPS (-81.7, 43.7, 120)`
            // Both Potensic and legacy DJI Phantom/Mavic write longitude first, latitude second!
            size_t gps_pos = lower.find("gps");
            while (gps_pos != std::string::npos) {
                const bool left_ok = gps_pos == 0 ||
                                     !std::isalnum(static_cast<unsigned char>(lower[gps_pos - 1]));
                size_t p = gps_pos + 3;
                if (left_ok) {
                    while (p < lower.size() && (lower[p] == ' ' || lower[p] == ':' || lower[p] == '='))
                        ++p;
                    if (p < lower.size() && lower[p] == '(') {
                        const size_t close = lower.find(')', p + 1);
                        if (close != std::string::npos) {
                            const std::string_view inside(lower.data() + p + 1, close - (p + 1));
                            std::vector<double> vals;
                            size_t cur = 0;
                            while (cur < inside.size()) {
                                size_t comma = inside.find(',', cur);
                                if (comma == std::string_view::npos)
                                    comma = inside.size();
                                double v = 0.0;
                                if (parseDoublePrefix(inside.substr(cur, comma - cur), v))
                                    vals.push_back(v);
                                cur = comma + 1;
                            }
                            if (vals.size() >= 2) {
                                // Potensic & legacy DJI order: (longitude, latitude[, altitude])
                                double lon = vals[0];
                                double lat = vals[1];
                                // Guard against obvious inverted lat/lon if first is in [-90,90] and second is outside [-90,90].
                                if (std::abs(lat) > 90.0 && std::abs(lon) <= 90.0 && std::abs(lat) <= 180.0)
                                    std::swap(lat, lon);
                                if (validLatLon(lat, lon)) {
                                    out.valid = true;
                                    out.lat_deg = lat;
                                    out.lon_deg = lon;
                                    const bool has_potensic_tags =
                                        lower.find("hs:") != std::string::npos ||
                                        lower.find("ds:") != std::string::npos ||
                                        lower.find("zoom:") != std::string::npos ||
                                        lower.find("ss:") != std::string::npos;
                                    out.format = has_potensic_tags ? "potensic" : "dji_legacy";
                                    if (vals.size() >= 3 && std::isfinite(vals[2])) {
                                        out.alt_m = vals[2];
                                        out.has_absolute_alt = true;
                                    }
                                    if (const auto rel_h = findLabeledNumber(lower, "h")) {
                                        out.relative_alt_m = *rel_h;
                                        out.has_relative_alt = true;
                                        if (!out.has_absolute_alt)
                                            out.alt_m = *rel_h;
                                    } else if (const auto baro = findLabeledNumber(lower, "barometer")) {
                                        out.relative_alt_m = *baro;
                                        out.has_relative_alt = true;
                                        if (!out.has_absolute_alt)
                                            out.alt_m = *baro;
                                    }
                                    return out;
                                }
                            }
                        }
                    }
                }
                gps_pos = lower.find("gps", gps_pos + 3);
            }

            // 3. Generic lat/lon key-value pairs (`lat: ... lon: ...` or `lat=... lng=...`)
            if (const auto lat = findLabeledNumber(lower, "lat")) {
                auto lon = findLabeledNumber(lower, "lon");
                if (!lon)
                    lon = findLabeledNumber(lower, "lng");
                if (lon && validLatLon(*lat, *lon)) {
                    out.valid = true;
                    out.format = "generic";
                    out.lat_deg = *lat;
                    out.lon_deg = *lon;
                    if (const auto abs_alt = findLabeledNumber(lower, "abs_alt")) {
                        out.alt_m = *abs_alt;
                        out.has_absolute_alt = true;
                    } else if (const auto alt = findLabeledNumber(lower, "alt")) {
                        out.alt_m = *alt;
                        out.has_absolute_alt = true;
                    }
                    if (const auto rel_alt = findLabeledNumber(lower, "rel_alt")) {
                        out.relative_alt_m = *rel_alt;
                        out.has_relative_alt = true;
                        if (!out.has_absolute_alt)
                            out.alt_m = *rel_alt;
                    } else if (const auto rel_h = findLabeledNumber(lower, "h")) {
                        out.relative_alt_m = *rel_h;
                        out.has_relative_alt = true;
                        if (!out.has_absolute_alt)
                            out.alt_m = *rel_h;
                    }
                    return out;
                }
            }

            return out;
        }
    } // namespace

    std::optional<DjiFlightSample> parseDjiFlightSample(const std::string_view body) {
        const auto lower = toLowerAscii(body);
        if (lower.find("gps (") == std::string::npos && lower.find("dzoom ") == std::string::npos)
            return std::nullopt;
        // The third GPS tuple component is not a reliable altitude on these recordings.
        DjiFlightSample sample;
        sample.distance_m = findLabeledNumber(lower, "d", "m");
        sample.relative_height_m = findLabeledNumber(lower, "h", "m");
        sample.horizontal_speed_mps = findLabeledNumber(lower, "h.s", "m/s");
        sample.vertical_speed_mps = findLabeledNumber(lower, "v.s", "m/s");
        if (sample.distance_m && *sample.distance_m < 0)
            sample.distance_m.reset();
        if (sample.horizontal_speed_mps && *sample.horizontal_speed_mps < 0)
            sample.horizontal_speed_mps.reset();
        if (!sample.horizontal_speed_mps && !sample.vertical_speed_mps)
            return std::nullopt;
        return sample;
    }

    std::optional<std::filesystem::path> findCompanionSrtPath(const std::filesystem::path& video_path) {
        if (video_path.empty())
            return std::nullopt;
        std::error_code ec;
        const std::string ext = toLowerAscii(core::path_to_utf8(video_path.extension()));
        if (ext == ".srt") {
            if (core::native_fs::is_regular_file(video_path, ec))
                return video_path;
            return std::nullopt;
        }
        const std::filesystem::path parent = video_path.parent_path();
        const std::string target_stem = toLowerAscii(core::path_to_utf8(video_path.stem()));
        if (target_stem.empty())
            return std::nullopt;

        // Fast direct checks before directory scan.
        for (const char* suffix : {".SRT", ".srt"}) {
            std::filesystem::path candidate = video_path;
            candidate.replace_extension(suffix);
            if (core::native_fs::is_regular_file(candidate, ec))
                return candidate;
        }

        const std::filesystem::path scan_dir = parent.empty() ? std::filesystem::path(".") : parent;
        if (!core::native_fs::is_directory(scan_dir, ec))
            return std::nullopt;
        for (const auto& entry : lfs::core::native_fs::directory_iterator(scan_dir, ec)) {
            if (ec)
                break;
            std::error_code file_ec;
            if (!entry.is_regular_file(file_ec))
                continue;
            const auto& p = entry.path();
            if (toLowerAscii(core::path_to_utf8(p.extension())) != ".srt")
                continue;
            if (toLowerAscii(core::path_to_utf8(p.stem())) == target_stem)
                return p;
        }
        return std::nullopt;
    }

    std::optional<SrtMetadata> readSrtMetadataFromText(std::string_view text,
                                                       const std::filesystem::path& source_path) {
        // Strip UTF-8 BOM if present.
        if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
            static_cast<unsigned char>(text[1]) == 0xBB &&
            static_cast<unsigned char>(text[2]) == 0xBF) {
            text.remove_prefix(3);
        }

        struct RawEntry {
            double t0 = 0.0;
            double t1 = 0.0;
            ParsedBlock block;
        };
        std::vector<RawEntry> raw;

        size_t pos = 0;
        const size_t n = text.size();
        auto next_line = [&](std::string_view& line) -> bool {
            if (pos >= n)
                return false;
            size_t nl = text.find('\n', pos);
            if (nl == std::string_view::npos)
                nl = n;
            line = text.substr(pos, nl - pos);
            if (!line.empty() && line.back() == '\r')
                line.remove_suffix(1);
            pos = nl < n ? nl + 1 : n;
            return true;
        };

        std::string_view line;
        while (pos < n) {
            // Find next SRT time-range line.
            double t0 = 0.0, t1 = 0.0;
            bool found_time = false;
            while (next_line(line)) {
                if (parseTimeRangeLine(line, t0, t1)) {
                    found_time = true;
                    break;
                }
            }
            if (!found_time)
                break;

            std::string body;
            while (next_line(line)) {
                const std::string_view trimmed = trimAscii(line);
                if (trimmed.empty())
                    break;
                if (!body.empty())
                    body.push_back(' ');
                body.append(trimmed);
            }
            if (body.empty())
                continue;

            ParsedBlock parsed = parseTelemetryBody(body);
            if (parsed.valid)
                raw.push_back({t0, t1, std::move(parsed)});
        }

        if (raw.size() < 2)
            return std::nullopt;

        std::stable_sort(raw.begin(), raw.end(), [](const RawEntry& a, const RawEntry& b) {
            return a.t0 < b.t0;
        });

        // Collapse consecutive identical (lat, lon, alt) runs to their midpoint timestamp
        // so 1 Hz GPS updates repeated across sub-second subtitle cues interpolate smoothly
        // without stair-stepping.
        SrtMetadata meta;
        meta.recognized = true;
        meta.source_path = source_path;
        meta.format = raw.front().block.format;
        meta.gps.reserve(raw.size());

        size_t i = 0;
        while (i < raw.size()) {
            size_t j = i + 1;
            const auto& first = raw[i].block;
            double run_start = raw[i].t0;
            double run_end = raw[i].t1;
            while (j < raw.size()) {
                const auto& next = raw[j].block;
                const bool same_pos =
                    std::abs(next.lat_deg - first.lat_deg) <= 1e-8 &&
                    std::abs(next.lon_deg - first.lon_deg) <= 1e-8 &&
                    std::abs(next.alt_m - first.alt_m) <= 1e-4 &&
                    next.has_absolute_alt == first.has_absolute_alt &&
                    next.has_relative_alt == first.has_relative_alt &&
                    std::abs(next.relative_alt_m - first.relative_alt_m) <= 1e-4;
                // Keep separate fixes if there is a multi-second gap (stationary hover).
                if (!same_pos || (raw[j].t0 - run_end) > 1.5)
                    break;
                run_end = std::max(run_end, raw[j].t1);
                ++j;
            }
            const double run_duration = run_end - run_start;
            if (run_duration > 2.5 && j - i >= 2) {
                // Prolonged stationary hover with identical coordinates: preserve start & end anchors
                // so interpolation stays pinned during the hover instead of drifting.
                meta.gps.push_back({0.5 * (raw[i].t0 + raw[i].t1), first.lat_deg, first.lon_deg,
                                    first.alt_m, first.relative_alt_m,
                                    first.has_absolute_alt, first.has_relative_alt});
                meta.gps.push_back({0.5 * (raw[j - 1].t0 + raw[j - 1].t1), first.lat_deg, first.lon_deg,
                                    first.alt_m, first.relative_alt_m,
                                    first.has_absolute_alt, first.has_relative_alt});
            } else {
                const double t_mid = 0.5 * (run_start + run_end);
                meta.gps.push_back({t_mid, first.lat_deg, first.lon_deg,
                                    first.alt_m, first.relative_alt_m,
                                    first.has_absolute_alt, first.has_relative_alt});
            }
            i = j;
        }

        if (meta.gps.size() < 2)
            return std::nullopt;
        return meta;
    }

    std::optional<SrtMetadata> readSrtMetadata(const std::filesystem::path& video_or_srt_path,
                                               std::stop_token stop) {
        if (stop.stop_requested())
            return std::nullopt;
        const auto srt_path = findCompanionSrtPath(video_or_srt_path);
        if (!srt_path)
            return std::nullopt;
        std::error_code ec;
        const auto sz = core::native_fs::file_size(*srt_path, ec);
        if (ec || sz == 0 || sz > kMaxSrtFileBytes)
            return std::nullopt;
        std::ifstream ifs(lfs::core::native_fs::native_path(*srt_path), std::ios::binary);
        if (!ifs)
            return std::nullopt;
        std::string content(static_cast<size_t>(sz), '\0');
        if (!ifs.read(content.data(), static_cast<std::streamsize>(sz)))
            return std::nullopt;
        if (stop.stop_requested())
            return std::nullopt;
        return readSrtMetadataFromText(content, *srt_path);
    }

} // namespace lfs::slam
