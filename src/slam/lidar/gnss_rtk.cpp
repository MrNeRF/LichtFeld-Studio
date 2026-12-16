/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar/gnss_rtk.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>

namespace lfs::slam::lidar {

    namespace {
        constexpr int64_t kDayNs = 86400LL * 1'000'000'000LL;
        constexpr int64_t kHalfDayNs = kDayNs / 2;
        constexpr double kDegToRad = std::numbers::pi / 180.0;
        constexpr double kRadToDeg = 180.0 / std::numbers::pi;
        constexpr double kKnotsToMps = 0.514444;

        bool isHexDigit(const char c) noexcept {
            return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f');
        }

        uint8_t hexValue(const char c) noexcept {
            if (c >= '0' && c <= '9')
                return static_cast<uint8_t>(c - '0');
            if (c >= 'A' && c <= 'F')
                return static_cast<uint8_t>(10 + (c - 'A'));
            return static_cast<uint8_t>(10 + (c - 'a'));
        }

        std::string_view trimView(std::string_view s) noexcept {
            while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
                s.remove_prefix(1);
            while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
                s.remove_suffix(1);
            return s;
        }

        bool parseDoubleStrict(std::string_view s, double& out) noexcept {
            s = trimView(s);
            if (s.empty())
                return false;
            const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
            return ec == std::errc{} && ptr == s.data() + s.size() && std::isfinite(out);
        }

        bool parseIntStrict(std::string_view s, int& out) noexcept {
            s = trimView(s);
            if (s.empty())
                return false;
            const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
            return ec == std::errc{} && ptr == s.data() + s.size();
        }

        bool parseNmeaUtcMs(const std::string_view field, int64_t& out) noexcept {
            if (field.size() < 6)
                return false;
            int hh = 0;
            int mm = 0;
            double ss = 0.0;
            if (!parseIntStrict(field.substr(0, 2), hh) ||
                !parseIntStrict(field.substr(2, 2), mm) ||
                !parseDoubleStrict(field.substr(4), ss)) {
                return false;
            }
            if (hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0.0 || ss >= 61.0)
                return false;
            out = std::llround((double(hh * 3600 + mm * 60) + ss) * 1000.0);
            return true;
        }

        bool parseNmeaCoord(const std::string_view field, const std::string_view hemi,
                            const int deg_digits, double& deg_out) noexcept {
            if (int(field.size()) <= deg_digits || hemi.size() != 1)
                return false;
            int deg = 0;
            double mins = 0.0;
            if (!parseIntStrict(field.substr(0, size_t(deg_digits)), deg) ||
                !parseDoubleStrict(field.substr(size_t(deg_digits)), mins)) {
                return false;
            }
            if (deg < 0 || mins < 0.0 || mins >= 60.0)
                return false;
            double val = double(deg) + mins / 60.0;
            const char h = hemi[0];
            if (h == 'S' || h == 'W')
                val = -val;
            else if (h != 'N' && h != 'E')
                return false;
            deg_out = val;
            return true;
        }

        bool parseNmeaDate(const std::string_view field, int& year_out, int& month_out, int& day_out) noexcept {
            if (field.size() != 6)
                return false;
            int dd = 0;
            int mm = 0;
            int yy = 0;
            if (!parseIntStrict(field.substr(0, 2), dd) ||
                !parseIntStrict(field.substr(2, 2), mm) ||
                !parseIntStrict(field.substr(4, 2), yy)) {
                return false;
            }
            if (dd < 1 || dd > 31 || mm < 1 || mm > 12 || yy < 0 || yy > 99)
                return false;
            day_out = dd;
            month_out = mm;
            year_out = 2000 + yy;
            return true;
        }

        std::vector<std::string_view> splitNmeaFields(const std::string_view line) {
            const size_t dollar = line.find('$');
            const size_t star = line.rfind('*');
            const std::string_view body =
                (dollar != std::string_view::npos && star != std::string_view::npos && star > dollar)
                    ? line.substr(dollar + 1, star - dollar - 1)
                    : line;
            std::vector<std::string_view> fields;
            fields.reserve(20);
            size_t start = 0;
            while (start <= body.size()) {
                const size_t comma = body.find(',', start);
                if (comma == std::string_view::npos) {
                    fields.push_back(body.substr(start));
                    break;
                }
                fields.push_back(body.substr(start, comma - start));
                start = comma + 1;
            }
            return fields;
        }

        double medianOf(std::vector<double> vals) {
            if (vals.empty())
                return 0.0;
            const size_t mid = vals.size() / 2;
            std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
            return vals[mid];
        }

        bool readJsonInt(const nlohmann::json& obj, const char* key, int& out) noexcept {
            const auto it = obj.find(key);
            if (it == obj.end())
                return false;
            if (it->is_number_integer()) {
                const int64_t v = it->get<int64_t>();
                if (v >= std::numeric_limits<int>::min() && v <= std::numeric_limits<int>::max()) {
                    out = static_cast<int>(v);
                    return true;
                }
                return false;
            }
            if (it->is_number_float()) {
                const double v = it->get<double>();
                if (std::isfinite(v) && v >= std::numeric_limits<int>::min() &&
                    v <= std::numeric_limits<int>::max()) {
                    out = static_cast<int>(std::llround(v));
                    return true;
                }
                return false;
            }
            if (it->is_string())
                return parseIntStrict(it->get_ref<const std::string&>(), out);
            return false;
        }

        bool readJsonDouble(const nlohmann::json& obj, const char* key, double& out) noexcept {
            const auto it = obj.find(key);
            if (it == obj.end())
                return false;
            if (it->is_number()) {
                const double v = it->get<double>();
                if (std::isfinite(v)) {
                    out = v;
                    return true;
                }
                return false;
            }
            if (it->is_string())
                return parseDoubleStrict(it->get_ref<const std::string&>(), out);
            return false;
        }

        bool readJsonBool(const nlohmann::json& obj, const char* key, bool& out) noexcept {
            const auto it = obj.find(key);
            if (it == obj.end())
                return false;
            if (it->is_boolean()) {
                out = it->get<bool>();
                return true;
            }
            if (it->is_number_integer()) {
                out = (it->get<int64_t>() != 0);
                return true;
            }
            return false;
        }

        bool readJsonInt64(const nlohmann::json& obj, const char* key, int64_t& out) noexcept {
            const auto it = obj.find(key);
            if (it == obj.end())
                return false;
            if (it->is_number_integer()) {
                out = it->get<int64_t>();
                return true;
            }
            if (it->is_number_unsigned()) {
                const uint64_t u = it->get<uint64_t>();
                if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    out = static_cast<int64_t>(u);
                    return true;
                }
                return false;
            }
            return false;
        }

        bool epochPassesRtkGate(const GnssEpoch& e) noexcept {
            const double sh = std::hypot(e.sigma_lon_m, e.sigma_lat_m);
            if (!(sh > 0.0) || !std::isfinite(sh))
                return false;
            if (e.fix_quality == 4 || e.fix_quality == 5)
                return sh <= 0.50;
            return e.has_gst && e.fix_quality >= 1 && sh <= 0.25;
        }

        bool epochPassesFilter(const GnssEpoch& e, const bool rtk_only) noexcept {
            if (e.fix_quality <= 0)
                return false;
            return rtk_only ? epochPassesRtkGate(e) : true;
        }

        struct InterpolatedGnss {
            double lat_deg = 0.0;
            double lon_deg = 0.0;
            double alt_m = 0.0;
            double sigma_h_m = 0.0;
            double sigma_v_m = 0.0;
            bool has_altitude = false;
        };

        std::optional<InterpolatedGnss> sampleGnssAtTime(
            const std::vector<GnssEpoch>& gnss,
            const uint64_t t_ns,
            const uint64_t max_time_diff_ns,
            const bool rtk_only) noexcept {
            if (gnss.empty())
                return std::nullopt;
            const auto it = std::lower_bound(
                gnss.begin(), gnss.end(), t_ns,
                [](const GnssEpoch& e, const uint64_t t) { return e.timestamp_ns < t; });

            const GnssEpoch* prev = (it != gnss.begin()) ? &(*(it - 1)) : nullptr;
            const GnssEpoch* next = (it != gnss.end()) ? &(*it) : nullptr;
            if (prev && !epochPassesFilter(*prev, rtk_only))
                prev = nullptr;
            if (next && !epochPassesFilter(*next, rtk_only))
                next = nullptr;

            const uint64_t dt_prev =
                prev ? (t_ns >= prev->timestamp_ns ? (t_ns - prev->timestamp_ns) : (prev->timestamp_ns - t_ns))
                     : std::numeric_limits<uint64_t>::max();
            const uint64_t dt_next =
                next ? (next->timestamp_ns >= t_ns ? (next->timestamp_ns - t_ns) : (t_ns - next->timestamp_ns))
                     : std::numeric_limits<uint64_t>::max();

            const bool prev_ok = (prev != nullptr && dt_prev <= max_time_diff_ns);
            const bool next_ok = (next != nullptr && dt_next <= max_time_diff_ns);
            if (!prev_ok && !next_ok)
                return std::nullopt;

            if (prev_ok && next_ok && next->timestamp_ns > prev->timestamp_ns &&
                (next->timestamp_ns - prev->timestamp_ns) <= 2 * max_time_diff_ns) {
                const double alpha = std::clamp(
                    double(t_ns - prev->timestamp_ns) / double(next->timestamp_ns - prev->timestamp_ns),
                    0.0, 1.0);
                InterpolatedGnss out;
                out.lat_deg = (1.0 - alpha) * prev->latitude_deg + alpha * next->latitude_deg;
                // Handle antimeridian wrap cleanly.
                double dlon = next->longitude_deg - prev->longitude_deg;
                if (dlon > 180.0)
                    dlon -= 360.0;
                else if (dlon < -180.0)
                    dlon += 360.0;
                out.lon_deg = prev->longitude_deg + alpha * dlon;
                out.has_altitude = prev->has_altitude && next->has_altitude;
                if (out.has_altitude)
                    out.alt_m = (1.0 - alpha) * prev->altitude_ellipsoid_m + alpha * next->altitude_ellipsoid_m;
                else if (prev->has_altitude)
                    out.alt_m = prev->altitude_ellipsoid_m;
                else if (next->has_altitude)
                    out.alt_m = next->altitude_ellipsoid_m;
                const double sh_prev = std::hypot(prev->sigma_lon_m, prev->sigma_lat_m);
                const double sh_next = std::hypot(next->sigma_lon_m, next->sigma_lat_m);
                out.sigma_h_m = std::max(sh_prev, sh_next);
                out.sigma_v_m = std::max(prev->sigma_alt_m, next->sigma_alt_m);
                return out;
            }

            const GnssEpoch* best = prev_ok ? prev : next;
            if (prev_ok && next_ok && dt_next < dt_prev)
                best = next;
            InterpolatedGnss out;
            out.lat_deg = best->latitude_deg;
            out.lon_deg = best->longitude_deg;
            out.alt_m = best->altitude_ellipsoid_m;
            out.has_altitude = best->has_altitude;
            out.sigma_h_m = std::hypot(best->sigma_lon_m, best->sigma_lat_m);
            out.sigma_v_m = best->sigma_alt_m;
            return out;
        }
    } // namespace

    // --- TersusGnssParser ---

    bool TersusGnssParser::verifyNmeaChecksum(const std::string_view line) noexcept {
        const size_t dollar = line.find('$');
        const size_t star = line.rfind('*');
        if (dollar == std::string_view::npos || star == std::string_view::npos ||
            star <= dollar + 1 || star + 3 > line.size()) {
            return false;
        }
        const char h0 = line[star + 1];
        const char h1 = line[star + 2];
        if (!isHexDigit(h0) || !isHexDigit(h1))
            return false;
        uint8_t xor_sum = 0;
        for (size_t i = dollar + 1; i < star; ++i)
            xor_sum ^= static_cast<uint8_t>(line[i]);
        const uint8_t expected = static_cast<uint8_t>((hexValue(h0) << 4) | hexValue(h1));
        return xor_sum == expected;
    }

    void TersusGnssParser::feedRtkTime(const std::string_view json_text, const uint64_t log_time_ns) {
        ++stats_.rtk_time_messages;
        const auto j = nlohmann::json::parse(json_text, nullptr, false);
        if (j.is_discarded() || !j.is_object())
            return;
        int64_t utc_ns = 0;
        int64_t local_ns = 0;
        if (!readJsonInt64(j, "utc_time", utc_ns) || !readJsonInt64(j, "local_time", local_ns))
            return;
        if (utc_ns <= 0 || local_ns <= 0)
            return;
        if (log_time_ns > 0) {
            const int64_t diff_log = std::abs(local_ns - static_cast<int64_t>(log_time_ns));
            if (diff_log > 5'000'000'000LL)
                return;
        }
        const int64_t utc_day_ns = ((utc_ns % kDayNs) + kDayNs) % kDayNs;
        time_syncs_.push_back({
            .local_minus_utc_day_ns = local_ns - utc_day_ns,
            .local_time_ns = static_cast<uint64_t>(local_ns),
        });
        ++stats_.valid_time_syncs;
    }

    void TersusGnssParser::feedNmea(const std::string_view text, const uint64_t log_time_ns) {
        ++stats_.nmea_messages;
        size_t start = 0;
        while (start < text.size()) {
            size_t end = text.find_first_of("\r\n", start);
            if (end == std::string_view::npos)
                end = text.size();
            const std::string_view line = trimView(text.substr(start, end - start));
            start = end + 1;
            if (line.size() < 10 || line.find('$') == std::string_view::npos)
                continue;
            if (!verifyNmeaChecksum(line)) {
                ++stats_.checksum_failed_sentences;
                continue;
            }
            ++stats_.checksum_valid_sentences;
            const auto fields = splitNmeaFields(line);
            if (fields.size() < 6 || fields[0].size() < 5)
                continue;
            const std::string_view type = fields[0].substr(fields[0].size() - 3);

            if (type == "GGA" && fields.size() >= 12) {
                int64_t utc_ms = -1;
                int quality = 0;
                int sats = 0;
                double lat = 0.0;
                double lon = 0.0;
                double hdop = 0.0;
                double msl = 0.0;
                double geoid = 0.0;
                if (!parseNmeaUtcMs(fields[1], utc_ms))
                    continue;
                if (!parseIntStrict(fields[6], quality) || quality <= 0)
                    continue;
                if (!parseNmeaCoord(fields[2], fields[3], 2, lat) ||
                    !parseNmeaCoord(fields[4], fields[5], 3, lon)) {
                    continue;
                }
                (void)parseIntStrict(fields[7], sats);
                (void)parseDoubleStrict(fields[8], hdop);
                const bool has_msl = parseDoubleStrict(fields[9], msl);
                const bool has_geoid = parseDoubleStrict(fields[11], geoid);

                GnssEpoch gga;
                gga.log_time_ns = log_time_ns;
                gga.timestamp_ns = log_time_ns;
                gga.utc_ms_of_day = utc_ms;
                gga.latitude_deg = lat;
                gga.longitude_deg = lon;
                gga.fix_quality = quality;
                gga.num_sats = sats;
                gga.hdop = hdop;
                if (has_msl) {
                    gga.geoid_sep_m = has_geoid ? geoid : 0.0;
                    gga.altitude_ellipsoid_m = msl + gga.geoid_sep_m;
                    gga.has_altitude = true;
                }
                // Sensible default 1-sigma priors when GST is absent.
                if (quality == 4) {
                    gga.sigma_lat_m = gga.sigma_lon_m = 0.05;
                    gga.sigma_alt_m = 0.10;
                } else if (quality == 5) {
                    gga.sigma_lat_m = gga.sigma_lon_m = 0.30;
                    gga.sigma_alt_m = 0.60;
                } else if (quality == 2) {
                    gga.sigma_lat_m = gga.sigma_lon_m = 1.50;
                    gga.sigma_alt_m = 3.00;
                } else {
                    const double h = hdop > 0.0 ? std::clamp(hdop * 1.5, 2.0, 25.0) : 5.0;
                    gga.sigma_lat_m = gga.sigma_lon_m = h;
                    gga.sigma_alt_m = h * 2.0;
                }
                ggas_.push_back(gga);
                ++stats_.gga_parsed;
            } else if (type == "GST" && fields.size() >= 9) {
                int64_t utc_ms = -1;
                double s_lat = 0.0;
                double s_lon = 0.0;
                double s_alt = 0.0;
                if (!parseNmeaUtcMs(fields[1], utc_ms))
                    continue;
                if (!parseDoubleStrict(fields[6], s_lat) || !parseDoubleStrict(fields[7], s_lon))
                    continue;
                if (!(s_lat > 0.0 && s_lat < 500.0 && s_lon > 0.0 && s_lon < 500.0))
                    continue;
                const bool has_alt = parseDoubleStrict(fields[8], s_alt) && s_alt > 0.0 && s_alt < 500.0;

                bool paired = false;
                for (auto it = ggas_.rbegin(); it != ggas_.rend(); ++it) {
                    if (it->utc_ms_of_day == utc_ms) {
                        const uint64_t dt = log_time_ns >= it->log_time_ns ? (log_time_ns - it->log_time_ns)
                                                                           : (it->log_time_ns - log_time_ns);
                        if (log_time_ns == 0 || it->log_time_ns == 0 || dt <= 2'000'000'000ULL) {
                            it->sigma_lat_m = s_lat;
                            it->sigma_lon_m = s_lon;
                            if (has_alt)
                                it->sigma_alt_m = s_alt;
                            it->has_gst = true;
                            ++stats_.gst_paired;
                            paired = true;
                            break;
                        }
                    }
                    if (log_time_ns > it->log_time_ns && (log_time_ns - it->log_time_ns) > 2'000'000'000ULL)
                        break;
                }
                if (!paired) {
                    pending_gsts_.push_back({
                        .log_time_ns = log_time_ns,
                        .utc_ms = utc_ms,
                        .sigma_lat_m = s_lat,
                        .sigma_lon_m = s_lon,
                        .sigma_alt_m = s_alt,
                        .has_alt = has_alt,
                    });
                }
            } else if (type == "RMC" && fields.size() >= 10) {
                if (fields[2] != "A")
                    continue;
                int64_t utc_ms = -1;
                if (!parseNmeaUtcMs(fields[1], utc_ms))
                    continue;
                RawRmc rmc;
                rmc.log_time_ns = log_time_ns;
                rmc.utc_ms = utc_ms;
                double knots = 0.0;
                if (parseDoubleStrict(fields[7], knots) && knots >= 0.0) {
                    rmc.speed_mps = knots * kKnotsToMps;
                    rmc.has_speed = true;
                }
                double cog = 0.0;
                if (parseDoubleStrict(fields[8], cog)) {
                    rmc.course_deg = cog;
                    rmc.has_course = true;
                }
                rmc.has_date = parseNmeaDate(fields[9], rmc.year, rmc.month, rmc.day);
                rmcs_.push_back(rmc);
                ++stats_.rmc_parsed;
            } else if (type == "GSA" && fields.size() >= 18) {
                double pdop = 0.0;
                double hdop = 0.0;
                double vdop = 0.0;
                if (!parseDoubleStrict(fields[15], pdop) ||
                    !parseDoubleStrict(fields[16], hdop) ||
                    !parseDoubleStrict(fields[17], vdop)) {
                    continue;
                }
                gsas_.push_back({
                    .log_time_ns = log_time_ns,
                    .pdop = pdop,
                    .hdop = hdop,
                    .vdop = vdop,
                });
                ++stats_.gsa_parsed;
            }
        }
    }

    std::vector<GnssEpoch> TersusGnssParser::finalize(GnssParserStats* stats_out) const {
        std::vector<GnssEpoch> out = ggas_;
        GnssParserStats final_stats = stats_;

        // Pair any GST sentences that arrived prior to their matching GGA epoch.
        if (!pending_gsts_.empty() && !out.empty()) {
            for (const auto& gst : pending_gsts_) {
                for (auto& g : out) {
                    if (g.has_gst || g.utc_ms_of_day != gst.utc_ms)
                        continue;
                    const uint64_t dt = gst.log_time_ns >= g.log_time_ns ? (gst.log_time_ns - g.log_time_ns)
                                                                         : (g.log_time_ns - gst.log_time_ns);
                    if (gst.log_time_ns == 0 || g.log_time_ns == 0 || dt <= 2'000'000'000ULL) {
                        g.sigma_lat_m = gst.sigma_lat_m;
                        g.sigma_lon_m = gst.sigma_lon_m;
                        if (gst.has_alt)
                            g.sigma_alt_m = gst.sigma_alt_m;
                        g.has_gst = true;
                        ++final_stats.gst_paired;
                        break;
                    }
                }
            }
        }

        // Attach RMC metadata (UTC date + ground speed + course over ground).
        if (!rmcs_.empty() && !out.empty()) {
            size_t rmc_idx = 0;
            int last_year = 0;
            int last_month = 0;
            int last_day = 0;
            for (const auto& r : rmcs_) {
                if (r.has_date) {
                    last_year = r.year;
                    last_month = r.month;
                    last_day = r.day;
                    break;
                }
            }
            for (auto& g : out) {
                while (rmc_idx + 1 < rmcs_.size() &&
                       rmcs_[rmc_idx].log_time_ns > 0 && g.log_time_ns > 0 &&
                       rmcs_[rmc_idx + 1].log_time_ns <= g.log_time_ns + 250'000'000ULL) {
                    if (rmcs_[rmc_idx].has_date) {
                        last_year = rmcs_[rmc_idx].year;
                        last_month = rmcs_[rmc_idx].month;
                        last_day = rmcs_[rmc_idx].day;
                    }
                    ++rmc_idx;
                }
                const RawRmc* matched = nullptr;
                for (size_t k = (rmc_idx > 2 ? rmc_idx - 2 : 0);
                     k < std::min(rmcs_.size(), rmc_idx + 3); ++k) {
                    if (rmcs_[k].utc_ms == g.utc_ms_of_day) {
                        matched = &rmcs_[k];
                        break;
                    }
                }
                if (matched) {
                    g.has_rmc = true;
                    if (matched->has_date) {
                        g.utc_year = matched->year;
                        g.utc_month = matched->month;
                        g.utc_day = matched->day;
                        last_year = matched->year;
                        last_month = matched->month;
                        last_day = matched->day;
                    }
                    if (matched->has_speed)
                        g.speed_mps = matched->speed_mps;
                    if (matched->has_course)
                        g.course_deg = matched->course_deg;
                } else if (last_year > 0) {
                    g.utc_year = last_year;
                    g.utc_month = last_month;
                    g.utc_day = last_day;
                }
            }
        }

        // Attach GSA DOP values by closest log_time_ns within 250 ms (or fallback to latest when log_time_ns == 0).
        if (!gsas_.empty() && !out.empty()) {
            size_t gsa_idx = 0;
            for (auto& g : out) {
                if (g.log_time_ns == 0) {
                    g.pdop = gsas_.front().pdop;
                    g.vdop = gsas_.front().vdop;
                    if (g.hdop <= 0.0)
                        g.hdop = gsas_.front().hdop;
                    g.has_gsa_dop = true;
                    continue;
                }
                while (gsa_idx + 1 < gsas_.size() && gsas_[gsa_idx + 1].log_time_ns <= g.log_time_ns)
                    ++gsa_idx;
                const RawGsa* best = nullptr;
                uint64_t best_dt = 250'000'000ULL;
                for (const size_t cand : {gsa_idx, gsa_idx + 1}) {
                    if (cand >= gsas_.size())
                        continue;
                    const uint64_t dt = gsas_[cand].log_time_ns >= g.log_time_ns
                                            ? (gsas_[cand].log_time_ns - g.log_time_ns)
                                            : (g.log_time_ns - gsas_[cand].log_time_ns);
                    if (dt <= best_dt) {
                        best_dt = dt;
                        best = &gsas_[cand];
                    }
                }
                if (best) {
                    g.pdop = best->pdop;
                    g.vdop = best->vdop;
                    if (g.hdop <= 0.0)
                        g.hdop = best->hdop;
                    g.has_gsa_dop = true;
                }
            }
        }

        // Compute robust unwrapped median local_time_ns - utc_day_ns across /rtk/time messages.
        std::optional<int64_t> base_offset;
        if (!time_syncs_.empty()) {
            const int64_t ref = time_syncs_[time_syncs_.size() / 2].local_minus_utc_day_ns;
            std::vector<int64_t> offsets;
            offsets.reserve(time_syncs_.size());
            for (const auto& s : time_syncs_) {
                int64_t d = s.local_minus_utc_day_ns - ref;
                while (d > kHalfDayNs)
                    d -= kDayNs;
                while (d < -kHalfDayNs)
                    d += kDayNs;
                offsets.push_back(ref + d);
            }
            const auto mid = offsets.begin() + static_cast<std::ptrdiff_t>(offsets.size() / 2);
            std::nth_element(offsets.begin(), mid, offsets.end());
            base_offset = *mid;
            final_stats.time_sync_applied = true;
            final_stats.median_local_minus_utc_day_ns = *base_offset;
        }

        for (auto& g : out) {
            uint64_t ts_ns = g.log_time_ns;
            if (base_offset.has_value() && g.utc_ms_of_day >= 0) {
                const int64_t utc_day_ns = g.utc_ms_of_day * 1'000'000LL;
                int64_t est = utc_day_ns + *base_offset;
                if (g.log_time_ns > 0) {
                    const int64_t log_i = static_cast<int64_t>(g.log_time_ns);
                    while (est - log_i > kHalfDayNs)
                        est -= kDayNs;
                    while (log_i - est > kHalfDayNs)
                        est += kDayNs;
                    if (est > 0 && std::abs(est - log_i) <= 1'000'000'000LL)
                        ts_ns = static_cast<uint64_t>(est);
                } else if (est > 0) {
                    ts_ns = static_cast<uint64_t>(est);
                }
            }
            g.timestamp_ns = ts_ns;
        }

        std::stable_sort(out.begin(), out.end(), [](const GnssEpoch& a, const GnssEpoch& b) {
            return a.timestamp_ns < b.timestamp_ns;
        });

        if (stats_out)
            *stats_out = final_stats;
        return out;
    }

    // --- WGS84 Geodetic <-> ECEF <-> ENU ---

    Eigen::Vector3d geodeticToEcef(
        const double lat_deg,
        const double lon_deg,
        const double alt_ellipsoid_m) noexcept {
        const double lat = lat_deg * kDegToRad;
        const double lon = lon_deg * kDegToRad;
        const double sl = std::sin(lat);
        const double cl = std::cos(lat);
        const double sn = std::sin(lon);
        const double cn = std::cos(lon);
        const double N = kWgs84SemiMajorM / std::sqrt(1.0 - kWgs84EccentricitySq * sl * sl);
        return Eigen::Vector3d(
            (N + alt_ellipsoid_m) * cl * cn,
            (N + alt_ellipsoid_m) * cl * sn,
            (N * (1.0 - kWgs84EccentricitySq) + alt_ellipsoid_m) * sl);
    }

    void ecefToGeodetic(
        const Eigen::Vector3d& ecef,
        double& lat_deg_out,
        double& lon_deg_out,
        double& alt_ellipsoid_m_out) noexcept {
        const double x = ecef.x();
        const double y = ecef.y();
        const double z = ecef.z();
        const double p = std::hypot(x, y);
        const double lon = std::atan2(y, x);
        if (p < 1e-9) {
            constexpr double b = kWgs84SemiMajorM * (1.0 - kWgs84Flattening);
            lat_deg_out = (z >= 0.0) ? 90.0 : -90.0;
            lon_deg_out = 0.0;
            alt_ellipsoid_m_out = std::abs(z) - b;
            return;
        }
        double lat = std::atan2(z, p * (1.0 - kWgs84EccentricitySq));
        double N = kWgs84SemiMajorM;
        for (int iter = 0; iter < 6; ++iter) {
            const double sl = std::sin(lat);
            N = kWgs84SemiMajorM / std::sqrt(1.0 - kWgs84EccentricitySq * sl * sl);
            const double lat_next = std::atan2(z + kWgs84EccentricitySq * N * sl, p);
            if (std::abs(lat_next - lat) < 1e-13) {
                lat = lat_next;
                break;
            }
            lat = lat_next;
        }
        const double sl = std::sin(lat);
        const double cl = std::cos(lat);
        N = kWgs84SemiMajorM / std::sqrt(1.0 - kWgs84EccentricitySq * sl * sl);
        const double alt = (std::abs(cl) > 1e-6) ? (p / cl - N) : (z / sl - N * (1.0 - kWgs84EccentricitySq));
        lat_deg_out = lat * kRadToDeg;
        lon_deg_out = lon * kRadToDeg;
        alt_ellipsoid_m_out = alt;
    }

    LocalEnuFrame LocalEnuFrame::fromOrigin(
        const double lat_deg,
        const double lon_deg,
        const double alt_ellipsoid_m) noexcept {
        LocalEnuFrame frame;
        frame.origin_lat_deg = lat_deg;
        frame.origin_lon_deg = lon_deg;
        frame.origin_alt_m = alt_ellipsoid_m;
        frame.origin_ecef = geodeticToEcef(lat_deg, lon_deg, alt_ellipsoid_m);
        const double lat = lat_deg * kDegToRad;
        const double lon = lon_deg * kDegToRad;
        const double sl = std::sin(lat);
        const double cl = std::cos(lat);
        const double sn = std::sin(lon);
        const double cn = std::cos(lon);
        frame.R_enu_from_ecef << -sn, cn, 0.0,
            -sl * cn, -sl * sn, cl,
            cl * cn, cl * sn, sl;
        return frame;
    }

    Eigen::Vector3d LocalEnuFrame::geodeticToEnu(
        const double lat_deg,
        const double lon_deg,
        const double alt_ellipsoid_m) const noexcept {
        return R_enu_from_ecef * (geodeticToEcef(lat_deg, lon_deg, alt_ellipsoid_m) - origin_ecef);
    }

    void LocalEnuFrame::enuToGeodetic(
        const Eigen::Vector3d& enu,
        double& lat_deg_out,
        double& lon_deg_out,
        double& alt_ellipsoid_m_out) const noexcept {
        const Eigen::Vector3d ecef = origin_ecef + R_enu_from_ecef.transpose() * enu;
        ecefToGeodetic(ecef, lat_deg_out, lon_deg_out, alt_ellipsoid_m_out);
    }

    // --- Trajectory-to-ENU Alignment & RTK Pose Graph Factors ---

    EnuAlignmentResult alignTrajectoryToEnu(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const std::vector<GnssEpoch>& gnss_epochs,
        const EnuAlignmentConfig& config) {
        EnuAlignmentResult res;
        if (lidar_kfs.size() < config.min_matches || gnss_epochs.size() < config.min_matches)
            return res;

        struct RawMatch {
            size_t kf_id = 0;
            Eigen::Vector3d p_world = Eigen::Vector3d::Zero();
            double lat = 0.0;
            double lon = 0.0;
            double alt = 0.0;
            double sigma_h = 0.0;
            double sigma_v = 0.0;
            bool has_alt = false;
        };
        std::vector<RawMatch> raw;
        raw.reserve(lidar_kfs.size());

        for (const auto& kf : lidar_kfs) {
            const auto g = sampleGnssAtTime(gnss_epochs, kf.t_ns, config.max_time_diff_ns, config.rtk_only);
            if (!g)
                continue;
            const double sh = std::max(config.rtk_only ? 0.05 : 0.50, g->sigma_h_m);
            const double sv = std::max(config.rtk_only ? 0.10 : 1.00, g->sigma_v_m);
            raw.push_back({
                .kf_id = kf.id,
                .p_world = kf.p_WI,
                .lat = g->lat_deg,
                .lon = g->lon_deg,
                .alt = g->alt_m,
                .sigma_h = sh,
                .sigma_v = sv,
                .has_alt = g->has_altitude,
            });
        }
        res.matched_keyframes = raw.size();
        if (raw.size() < config.min_matches)
            return res;

        std::vector<double> lats, lons, alts;
        lats.reserve(raw.size());
        lons.reserve(raw.size());
        alts.reserve(raw.size());
        for (const auto& m : raw) {
            lats.push_back(m.lat);
            lons.push_back(m.lon);
            if (m.has_alt)
                alts.push_back(m.alt);
        }
        const double lat0 = medianOf(std::move(lats));
        const double lon0 = medianOf(std::move(lons));
        const double alt0 = alts.empty() ? 0.0 : medianOf(std::move(alts));
        res.enu_frame = LocalEnuFrame::fromOrigin(lat0, lon0, alt0);

        std::vector<Eigen::Vector3d> enus(raw.size());
        double max_baseline = 0.0;
        for (size_t i = 0; i < raw.size(); ++i) {
            enus[i] = res.enu_frame.geodeticToEnu(raw[i].lat, raw[i].lon, raw[i].has_alt ? raw[i].alt : alt0);
            for (size_t j = 0; j < i; ++j) {
                max_baseline = std::max(max_baseline, (raw[i].p_world.head<2>() - raw[j].p_world.head<2>()).norm());
            }
        }
        res.baseline_m = max_baseline;
        if (max_baseline < config.min_baseline_m)
            return res;

        // Deterministic 2-point RANSAC initialization for (yaw, t_enu).
        double yaw = 0.0;
        Eigen::Vector3d t_enu = Eigen::Vector3d::Zero();
        const double ransac_clamp = config.rtk_only ? 1.5 : 6.0;
        const double min_pair_sep = config.rtk_only ? 1.5 : 3.0;
        const double abs_len_tol = config.rtk_only ? 0.75 : 4.0;
        const double rel_len_tol = config.rtk_only ? 0.25 : 0.40;
        bool found_ransac = false;
        {
            const size_t n = raw.size();
            const size_t step = std::max<size_t>(1, n / 24);
            double best_score = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < n; i += step) {
                for (size_t j = i + step; j < n; j += step) {
                    const Eigen::Vector2d dp = raw[j].p_world.head<2>() - raw[i].p_world.head<2>();
                    const Eigen::Vector2d dq = enus[j].head<2>() - enus[i].head<2>();
                    const double lp = dp.norm();
                    const double lq = dq.norm();
                    if (lp < min_pair_sep || lq < 0.5 || std::abs(lp - lq) > std::max(abs_len_tol, rel_len_tol * lp))
                        continue;
                    const double cand_yaw = std::atan2(dq.y(), dq.x()) - std::atan2(dp.y(), dp.x());
                    const double cy = std::cos(cand_yaw);
                    const double sy = std::sin(cand_yaw);
                    const Eigen::Vector2d ri(
                        cy * raw[i].p_world.x() - sy * raw[i].p_world.y(),
                        sy * raw[i].p_world.x() + cy * raw[i].p_world.y());
                    const Eigen::Vector2d cand_t = enus[i].head<2>() - ri;
                    double score = 0.0;
                    for (size_t k = 0; k < n; ++k) {
                        const Eigen::Vector2d pred(
                            cy * raw[k].p_world.x() - sy * raw[k].p_world.y() + cand_t.x(),
                            sy * raw[k].p_world.x() + cy * raw[k].p_world.y() + cand_t.y());
                        score += std::min((pred - enus[k].head<2>()).norm(), ransac_clamp);
                    }
                    if (score < best_score) {
                        best_score = score;
                        yaw = cand_yaw;
                        t_enu.head<2>() = cand_t;
                        found_ransac = true;
                    }
                }
            }
        }
        if (!found_ransac)
            return res;

        // 4-DOF gravity-leveled Huber IRLS (scale = 1.0, Z-up fixed): enu ~ Rz(yaw) * p_world + t_enu.
        const double huber_delta = config.rtk_only ? 0.30 : 1.50;
        std::vector<double> w(raw.size(), 1.0);
        {
            const double cy0 = std::cos(yaw);
            const double sy0 = std::sin(yaw);
            for (size_t i = 0; i < raw.size(); ++i) {
                const Eigen::Vector2d pred(
                    cy0 * raw[i].p_world.x() - sy0 * raw[i].p_world.y() + t_enu.x(),
                    sy0 * raw[i].p_world.x() + cy0 * raw[i].p_world.y() + t_enu.y());
                const double err = (pred - enus[i].head<2>()).norm();
                w[i] = err <= huber_delta ? 1.0 : (huber_delta / err);
            }
        }
        for (int iter = 0; iter < 12; ++iter) {
            double wsum = 0.0;
            Eigen::Vector2d mp = Eigen::Vector2d::Zero();
            Eigen::Vector2d mq = Eigen::Vector2d::Zero();
            for (size_t i = 0; i < raw.size(); ++i) {
                const double wi = w[i] / (raw[i].sigma_h * raw[i].sigma_h);
                wsum += wi;
                mp += wi * raw[i].p_world.head<2>();
                mq += wi * enus[i].head<2>();
            }
            if (!(wsum > 0.0))
                return res;
            mp /= wsum;
            mq /= wsum;

            double dot = 0.0;
            double cross = 0.0;
            for (size_t i = 0; i < raw.size(); ++i) {
                const double wi = w[i] / (raw[i].sigma_h * raw[i].sigma_h);
                const Eigen::Vector2d dp = raw[i].p_world.head<2>() - mp;
                const Eigen::Vector2d dq = enus[i].head<2>() - mq;
                dot += wi * (dp.x() * dq.x() + dp.y() * dq.y());
                cross += wi * (dp.x() * dq.y() - dp.y() * dq.x());
            }
            if (std::hypot(dot, cross) < 1e-9)
                return res;
            yaw = std::atan2(cross, dot);
            const double cy = std::cos(yaw);
            const double sy = std::sin(yaw);
            const Eigen::Vector2d rmp(cy * mp.x() - sy * mp.y(), sy * mp.x() + cy * mp.y());
            t_enu.head<2>() = mq - rmp;

            std::vector<double> dz;
            dz.reserve(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) {
                if (raw[i].has_alt)
                    dz.push_back(enus[i].z() - raw[i].p_world.z());
            }
            t_enu.z() = dz.empty() ? 0.0 : medianOf(std::move(dz));

            for (size_t i = 0; i < raw.size(); ++i) {
                const Eigen::Vector2d pred(
                    cy * raw[i].p_world.x() - sy * raw[i].p_world.y() + t_enu.x(),
                    sy * raw[i].p_world.x() + cy * raw[i].p_world.y() + t_enu.y());
                const double err = (pred - enus[i].head<2>()).norm();
                w[i] = err <= huber_delta ? 1.0 : (huber_delta / err);
            }
        }

        const double cy = std::cos(yaw);
        const double sy = std::sin(yaw);
        Eigen::Matrix3d R_enu;
        R_enu << cy, -sy, 0.0,
            sy, cy, 0.0,
            0.0, 0.0, 1.0;

        std::vector<double> horiz_errs;
        horiz_errs.reserve(raw.size());
        res.matches.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            const Eigen::Vector3d pred = R_enu * raw[i].p_world + t_enu;
            const double err = (pred.head<2>() - enus[i].head<2>()).norm();
            horiz_errs.push_back(err);
            res.matches.push_back({
                .kf_id = raw[i].kf_id,
                .p_world = raw[i].p_world,
                .p_enu = enus[i],
                .sigma_h_m = raw[i].sigma_h,
                .sigma_v_m = raw[i].sigma_v,
                .horiz_residual_m = err,
                .has_altitude = raw[i].has_alt,
            });
        }

        // Check consecutive step-length consistency between SLAM world and ENU.
        std::vector<double> step_errs;
        step_errs.reserve(raw.size());
        size_t step_inliers = 0;
        const double step_inlier_tol = config.rtk_only ? 0.60 : 4.0;
        const double step_med_tol = config.rtk_only ? 0.35 : 2.5;
        for (size_t i = 1; i < raw.size(); ++i) {
            const double d_world = (raw[i].p_world.head<2>() - raw[i - 1].p_world.head<2>()).norm();
            const double d_enu = (enus[i].head<2>() - enus[i - 1].head<2>()).norm();
            if (std::max(d_world, d_enu) < 0.5)
                continue;
            const double se = std::abs(d_world - d_enu);
            step_errs.push_back(se);
            if (se <= step_inlier_tol)
                ++step_inliers;
        }
        res.step_consistent = true;
        if (!step_errs.empty()) {
            const double med_step = medianOf(step_errs);
            res.step_consistent = (med_step <= step_med_tol && step_inliers * 10 >= step_errs.size() * 7);
        }

        auto sorted_errs = horiz_errs;
        std::sort(sorted_errs.begin(), sorted_errs.end());
        res.median_residual_m = sorted_errs[sorted_errs.size() / 2];
        res.p90_residual_m = sorted_errs[std::min(sorted_errs.size() - 1, (sorted_errs.size() * 9) / 10)];
        res.yaw_rad = yaw;
        res.R_enu_from_world = R_enu;
        res.t_enu_from_world = t_enu;
        res.valid = std::isfinite(res.median_residual_m) &&
                    R_enu.allFinite() && t_enu.allFinite() &&
                    res.median_residual_m <= config.max_median_residual_m;
        return res;
    }

    std::vector<GnssPriorFactor> buildRtkPoseGraphFactors(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const std::vector<GnssEpoch>& gnss_epochs,
        EnuAlignmentResult* alignment_out) {
        EnuAlignmentConfig cfg;
        cfg.max_time_diff_ns = 250'000'000ULL;
        cfg.rtk_only = true;
        cfg.min_matches = 6;
        cfg.min_baseline_m = 5.0;
        cfg.max_median_residual_m = 0.50;

        const EnuAlignmentResult align = alignTrajectoryToEnu(lidar_kfs, gnss_epochs, cfg);
        if (alignment_out)
            *alignment_out = align;

        // Strict safety gate: require >= 6 genuine cm/dm RTK matches, step consistency,
        // and post-fit median residual strictly < 0.50 m.
        if (!align.valid || align.matched_keyframes < 6 || !align.step_consistent ||
            !(align.median_residual_m < 0.50)) {
            return {};
        }

        const double outlier_gate = std::max(1.0, 4.0 * align.median_residual_m);
        const Eigen::Matrix3d R_world_from_enu = align.R_enu_from_world.transpose();

        std::vector<GnssPriorFactor> factors;
        factors.reserve(align.matches.size());
        for (const auto& m : align.matches) {
            if (m.horiz_residual_m > outlier_gate)
                continue;
            GnssPriorFactor f;
            f.kf_id = m.kf_id;
            f.p_world_target = R_world_from_enu * (m.p_enu - align.t_enu_from_world);
            f.R_enu_from_world = align.R_enu_from_world;
            f.sigma_h_m = std::max(0.05, m.sigma_h_m);
            f.sigma_v_m = std::max(0.10, m.sigma_v_m);
            f.use_vertical = m.has_altitude;
            factors.push_back(f);
        }
        if (factors.size() < 6)
            return {};
        return factors;
    }

    GeoReferenceInfo buildGeoReferenceInfo(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const std::vector<GnssEpoch>& gnss_epochs,
        const bool rtk_pgo_applied,
        const size_t rtk_factors_used) {
        GeoReferenceInfo info;
        info.gnss_samples_parsed = gnss_epochs.size();
        info.rtk_pgo_applied = rtk_pgo_applied;
        info.rtk_factors_used = rtk_factors_used;

        if (gnss_epochs.empty())
            return info;

        size_t rtk_fixed_count = 0;
        std::vector<double> hrms_vals;
        hrms_vals.reserve(gnss_epochs.size());
        for (const auto& e : gnss_epochs) {
            info.max_fix_quality = std::max(info.max_fix_quality, e.fix_quality);
            if (e.fix_quality == 4)
                ++rtk_fixed_count;
            const double sh = std::hypot(e.sigma_lon_m, e.sigma_lat_m);
            if (sh > 0.0 && std::isfinite(sh))
                hrms_vals.push_back(sh);
        }
        info.rtk_fixed_fraction = double(rtk_fixed_count) / double(gnss_epochs.size());
        if (!hrms_vals.empty())
            info.median_hrms_m = medianOf(std::move(hrms_vals));

        EnuAlignmentResult align;
        if (rtk_pgo_applied) {
            EnuAlignmentConfig rtk_cfg;
            rtk_cfg.rtk_only = true;
            rtk_cfg.min_matches = 6;
            rtk_cfg.min_baseline_m = 5.0;
            rtk_cfg.max_median_residual_m = 1.0;
            align = alignTrajectoryToEnu(lidar_kfs, gnss_epochs, rtk_cfg);
        }
        if (!align.valid) {
            EnuAlignmentConfig general_cfg;
            general_cfg.rtk_only = false;
            general_cfg.min_matches = 6;
            general_cfg.min_baseline_m = 10.0;
            general_cfg.max_median_residual_m = 25.0;
            align = alignTrajectoryToEnu(lidar_kfs, gnss_epochs, general_cfg);
        }
        if (!align.valid)
            return info;

        info.valid = true;
        info.origin_lat_deg = align.enu_frame.origin_lat_deg;
        info.origin_lon_deg = align.enu_frame.origin_lon_deg;
        info.origin_alt_m = align.enu_frame.origin_alt_m;
        info.R_enu_from_world = toGlmMat3(align.R_enu_from_world);
        info.t_enu_from_world = toGlmVec3(align.t_enu_from_world);
        info.gnss_matched_keyframes = align.matched_keyframes;
        info.alignment_residual_m = align.median_residual_m;
        return info;
    }

    // --- TersusSystemInfoParser ---

    void TersusSystemInfoParser::feedJson(const std::string_view json_text, const uint64_t log_time_ns) {
        const auto j = nlohmann::json::parse(json_text, nullptr, false);
        if (j.is_discarded() || !j.is_object())
            return;

        state_.available = true;
        ++state_.message_count;

        uint64_t msg_ts_ns = log_time_ns;
        if (msg_ts_ns == 0 && j.contains("header") && j.at("header").is_object()) {
            const auto& hdr = j.at("header");
            if (hdr.contains("stamp") && hdr.at("stamp").is_object()) {
                int64_t secs = 0;
                int64_t nsecs = 0;
                if (readJsonInt64(hdr.at("stamp"), "secs", secs) &&
                    readJsonInt64(hdr.at("stamp"), "nsecs", nsecs) &&
                    secs > 0 && nsecs >= 0) {
                    msg_ts_ns = static_cast<uint64_t>(secs) * 1'000'000'000ULL + static_cast<uint64_t>(nsecs);
                }
            }
        }

        if (j.contains("controller") && j.at("controller").is_object()) {
            const auto& ctrl = j.at("controller");
            if (state_.project_name.empty() && ctrl.contains("project_name") && ctrl.at("project_name").is_string()) {
                state_.project_name = ctrl.at("project_name").get<std::string>();
            }
            int tz_min = 0;
            if (readJsonInt(ctrl, "timezone_offset", tz_min)) {
                state_.timezone_offset_min = tz_min;
                state_.has_timezone_offset = true;
            }
            if (ctrl.contains("status") && ctrl.at("status").is_object()) {
                const auto& st = ctrl.at("status");
                if (st.contains("name") && st.at("name").is_string() &&
                    st.at("name").get_ref<const std::string&>() == "StateInit") {
                    if (msg_ts_ns > 0) {
                        if (state_.state_init_start_ns == 0 || msg_ts_ns < state_.state_init_start_ns)
                            state_.state_init_start_ns = msg_ts_ns;
                        if (msg_ts_ns > state_.state_init_end_ns)
                            state_.state_init_end_ns = msg_ts_ns;
                    }
                }
            }
        }

        if (j.contains("module") && j.at("module").is_object()) {
            const auto& mod = j.at("module");
            if (mod.contains("status") && mod.at("status").is_object()) {
                const auto& mstat = mod.at("status");
                if (mstat.contains("LiDAR") && mstat.at("LiDAR").is_object() &&
                    mstat.at("LiDAR").contains("data") && mstat.at("LiDAR").at("data").is_object()) {
                    const auto& ldata = mstat.at("LiDAR").at("data");
                    if (state_.lidar_model.empty() && ldata.contains("model") && ldata.at("model").is_string())
                        state_.lidar_model = ldata.at("model").get<std::string>();
                    double temp_c = 0.0;
                    if (readJsonDouble(ldata, "temperature", temp_c)) {
                        if (!state_.has_lidar_temp) {
                            state_.lidar_temp_min_c = temp_c;
                            state_.lidar_temp_max_c = temp_c;
                            state_.has_lidar_temp = true;
                        } else {
                            state_.lidar_temp_min_c = std::min(state_.lidar_temp_min_c, temp_c);
                            state_.lidar_temp_max_c = std::max(state_.lidar_temp_max_c, temp_c);
                        }
                    }
                    bool time_sync = true;
                    if (readJsonBool(ldata, "time_sync", time_sync)) {
                        state_.lidar_time_sync_seen = true;
                        if (!time_sync) {
                            state_.lidar_time_sync_all_ok = false;
                            ++state_.lidar_time_sync_false_count;
                        }
                    }
                }

                if (mstat.contains("RTK") && mstat.at("RTK").is_object() &&
                    mstat.at("RTK").contains("data") && mstat.at("RTK").at("data").is_object()) {
                    const auto& rdata = mstat.at("RTK").at("data");
                    if (rdata.contains("rtcm") && rdata.at("rtcm").is_object()) {
                        bool rtcm_rx = false;
                        if (readJsonBool(rdata.at("rtcm"), "received", rtcm_rx) && rtcm_rx)
                            state_.rtk_rtcm_ever_received = true;
                    }
                    int sats = 0;
                    if (readJsonInt(rdata, "num_sats", sats) && sats > state_.rtk_max_sats)
                        state_.rtk_max_sats = sats;
                    double hrms = 0.0;
                    if (readJsonDouble(rdata, "hrms", hrms) && hrms > 0.0) {
                        if (!state_.has_rtk_hrms || hrms < state_.rtk_min_hrms_m) {
                            state_.rtk_min_hrms_m = hrms;
                            state_.has_rtk_hrms = true;
                        }
                    }
                }
            }
        }
    }

    RigSystemTelemetry TersusSystemInfoParser::summary() const {
        RigSystemTelemetry out = state_;
        out.warnings.clear();
        if (out.lidar_time_sync_seen && !out.lidar_time_sync_all_ok) {
            out.warnings.push_back(
                "LiDAR hardware time_sync reported unlocked on " +
                std::to_string(out.lidar_time_sync_false_count) +
                " /system_info sample(s); LiDAR-IMU-camera timestamp alignment may be degraded.");
        }
        return out;
    }

    nlohmann::json systemTelemetryToJson(const RigSystemTelemetry& telemetry) {
        nlohmann::json j = {
            {"available", telemetry.available},
            {"message_count", telemetry.message_count},
            {"lidar_time_sync_seen", telemetry.lidar_time_sync_seen},
            {"lidar_time_sync_all_ok", telemetry.lidar_time_sync_all_ok},
            {"lidar_time_sync_false_count", telemetry.lidar_time_sync_false_count},
            {"lidar_model", telemetry.lidar_model},
            {"has_lidar_temp", telemetry.has_lidar_temp},
            {"lidar_temp_min_c", telemetry.lidar_temp_min_c},
            {"lidar_temp_max_c", telemetry.lidar_temp_max_c},
            {"project_name", telemetry.project_name},
            {"has_timezone_offset", telemetry.has_timezone_offset},
            {"timezone_offset_min", telemetry.timezone_offset_min},
            {"state_init_start_ns", telemetry.state_init_start_ns},
            {"state_init_end_ns", telemetry.state_init_end_ns},
            {"rtk_rtcm_ever_received", telemetry.rtk_rtcm_ever_received},
            {"rtk_max_sats", telemetry.rtk_max_sats},
            {"has_rtk_hrms", telemetry.has_rtk_hrms},
            {"rtk_min_hrms_m", telemetry.rtk_min_hrms_m},
            {"warnings", telemetry.warnings},
        };
        return j;
    }

} // namespace lfs::slam::lidar
