/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/tersus_capture_io.hpp"

#include <core/native_fs.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string_view>
#include <unordered_map>

namespace lfs::io {
    namespace {
        constexpr std::string_view kAsciiWhitespace = " \t\r\n";

        std::string trimAscii(std::string_view sv) {
            while (!sv.empty() && kAsciiWhitespace.find(sv.front()) != std::string_view::npos)
                sv.remove_prefix(1);
            while (!sv.empty() && kAsciiWhitespace.find(sv.back()) != std::string_view::npos)
                sv.remove_suffix(1);
            return std::string(sv);
        }

        double dist3(const std::array<double, 3>& a, const std::array<double, 3>& b) noexcept {
            const double dx = a[0] - b[0];
            const double dy = a[1] - b[1];
            const double dz = a[2] - b[2];
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        }

        bool parseStrictDouble(const std::string& tok, double& out) noexcept {
            char* end = nullptr;
            errno = 0;
            const double v = std::strtod(tok.c_str(), &end);
            if (end == tok.c_str() || errno == ERANGE || !std::isfinite(v) ||
                tok.find_first_not_of(kAsciiWhitespace, static_cast<size_t>(end - tok.c_str())) != std::string::npos) {
                return false;
            }
            out = v;
            return true;
        }

        bool parseStrictInt(const std::string& tok, int& out) noexcept {
            char* end = nullptr;
            errno = 0;
            const long v = std::strtol(tok.c_str(), &end, 10);
            if (end == tok.c_str() || errno == ERANGE ||
                v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max() ||
                tok.find_first_not_of(kAsciiWhitespace, static_cast<size_t>(end - tok.c_str())) != std::string::npos) {
                return false;
            }
            out = static_cast<int>(v);
            return true;
        }

        double exactMedian(std::vector<double>& vals) noexcept {
            if (vals.empty())
                return 0.0;
            const size_t mid = vals.size() / 2;
            std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
            const double hi = vals[mid];
            if ((vals.size() & 1u) != 0u)
                return hi;
            const double lo = *std::max_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid));
            return 0.5 * (lo + hi);
        }

        // Locale-independent exact parser for non-negative decimal seconds -> nanoseconds (uint64_t).
        bool parseDecimalSecondsToNs(std::string_view sv, uint64_t& ns_out) noexcept {
            while (!sv.empty() && kAsciiWhitespace.find(sv.front()) != std::string_view::npos)
                sv.remove_prefix(1);
            while (!sv.empty() && kAsciiWhitespace.find(sv.back()) != std::string_view::npos)
                sv.remove_suffix(1);
            if (sv.empty())
                return false;
            if (sv.front() == '+')
                sv.remove_prefix(1);
            if (sv.empty() || sv.front() == '-')
                return false;

            const size_t dot = sv.find('.');
            const std::string_view int_part = (dot == std::string_view::npos) ? sv : sv.substr(0, dot);
            const std::string_view frac_part = (dot == std::string_view::npos) ? std::string_view{} : sv.substr(dot + 1);
            if (int_part.empty() && frac_part.empty())
                return false;

            uint64_t sec = 0;
            for (const char c : int_part) {
                if (c < '0' || c > '9')
                    return false;
                const uint64_t d = static_cast<uint64_t>(c - '0');
                if (sec > (std::numeric_limits<uint64_t>::max() / 1'000'000'000ULL - 1ULL) / 10ULL)
                    return false;
                sec = sec * 10ULL + d;
            }
            uint64_t nsec = 0;
            uint64_t scale = 100'000'000ULL;
            bool round_up = false;
            for (size_t i = 0; i < frac_part.size(); ++i) {
                const char c = frac_part[i];
                if (c < '0' || c > '9')
                    return false;
                const uint64_t d = static_cast<uint64_t>(c - '0');
                if (i < 9) {
                    nsec += d * scale;
                    scale /= 10ULL;
                } else if (i == 9 && d >= 5) {
                    round_up = true;
                }
            }
            if (round_up) {
                ++nsec;
                if (nsec >= 1'000'000'000ULL) {
                    nsec -= 1'000'000'000ULL;
                    ++sec;
                }
            }
            if (sec > (std::numeric_limits<uint64_t>::max() - nsec) / 1'000'000'000ULL)
                return false;
            ns_out = sec * 1'000'000'000ULL + nsec;
            return true;
        }

        void finalizeOdometryMetrics(TersusOdometry& out,
                                     const double at_rest_speed_mps,
                                     const double at_rest_min_s,
                                     const bool use_time_window) {
            const size_t n = out.samples.size();
            if (n < 2)
                return;

            constexpr double kGapSplitS = 1.5;
            double path_len = 0.0;
            for (size_t i = 1; i < n; ++i) {
                const double dt = out.samples[i].time_s - out.samples[i - 1].time_s;
                if (!use_time_window || (dt > 0.0 && dt <= kGapSplitS))
                    path_len += dist3(out.samples[i].pos_world, out.samples[i - 1].pos_world);
            }
            out.path_length_m = path_len;

            std::vector<uint8_t> has_speed(n, 0);
            if (!use_time_window) {
                constexpr size_t kHalfWin = 5;
                for (size_t i = 0; i < n; ++i) {
                    const size_t a = i > kHalfWin ? (i - kHalfWin) : 0;
                    const size_t b = std::min(n - 1, i + kHalfWin);
                    const double dt = out.samples[b].time_s - out.samples[a].time_s;
                    out.samples[i].speed_mps =
                        dt > 1e-3 ? (dist3(out.samples[b].pos_world, out.samples[a].pos_world) / dt) : 0.0;
                    has_speed[i] = 1;
                }
            } else {
                // Time-based window (+/- 0.5 s) bounded within contiguous non-gap segments,
                // falling back to immediate neighbor within the segment for sparse (e.g. 1 Hz) odometry.
                constexpr double kHalfWinS = 0.5;
                size_t seg_start = 0;
                while (seg_start < n) {
                    size_t seg_end = seg_start;
                    while (seg_end + 1 < n &&
                           (out.samples[seg_end + 1].time_s - out.samples[seg_end].time_s) <= kGapSplitS) {
                        ++seg_end;
                    }
                    size_t a = seg_start;
                    size_t b = seg_start;
                    for (size_t i = seg_start; i <= seg_end; ++i) {
                        const double ti = out.samples[i].time_s;
                        while (a < i && (ti - out.samples[a].time_s) > kHalfWinS)
                            ++a;
                        if (b < i)
                            b = i;
                        while (b + 1 <= seg_end && (out.samples[b + 1].time_s - ti) <= kHalfWinS)
                            ++b;
                        size_t wa = a;
                        size_t wb = b;
                        if (wa == wb) {
                            if (i > seg_start)
                                wa = i - 1;
                            if (i < seg_end)
                                wb = i + 1;
                        }
                        const double dt = out.samples[wb].time_s - out.samples[wa].time_s;
                        if (dt > 1e-3) {
                            out.samples[i].speed_mps =
                                dist3(out.samples[wb].pos_world, out.samples[wa].pos_world) / dt;
                            has_speed[i] = 1;
                        } else {
                            out.samples[i].speed_mps = 0.0;
                            has_speed[i] = 0;
                        }
                    }
                    seg_start = seg_end + 1;
                }
            }

            bool in_rest = false;
            double rest_start = 0.0;
            for (size_t i = 0; i < n; ++i) {
                if (use_time_window && i > 0 && in_rest &&
                    (out.samples[i].time_s - out.samples[i - 1].time_s) > kGapSplitS) {
                    const double rest_end = out.samples[i - 1].time_s;
                    if (rest_end - rest_start >= at_rest_min_s)
                        out.at_rest_spans.emplace_back(rest_start, rest_end);
                    in_rest = false;
                }
                const bool slow = has_speed[i] != 0 && (out.samples[i].speed_mps < at_rest_speed_mps);
                if (slow && !in_rest) {
                    in_rest = true;
                    rest_start = out.samples[i].time_s;
                } else if (!slow && in_rest) {
                    const double rest_end = out.samples[i - 1].time_s;
                    if (rest_end - rest_start >= at_rest_min_s)
                        out.at_rest_spans.emplace_back(rest_start, rest_end);
                    in_rest = false;
                }
            }
            if (in_rest) {
                const double rest_end = out.samples.back().time_s;
                if (rest_end - rest_start >= at_rest_min_s)
                    out.at_rest_spans.emplace_back(rest_start, rest_end);
            }
        }
    } // namespace

    TersusMetadataYaml loadTersusMetadataYaml(const std::filesystem::path& path) {
        TersusMetadataYaml out;
        std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary);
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
            char* end = nullptr;
            errno = 0;
            const long count = std::strtol(img_str.c_str(), &end, 10);
            if (end != img_str.c_str() && errno != ERANGE &&
                img_str.find_first_not_of(kAsciiWhitespace, end - img_str.c_str()) == std::string::npos &&
                count >= std::numeric_limits<int>::min() && count <= std::numeric_limits<int>::max()) {
                out.image_num = static_cast<int>(count);
            }
        }
        return out;
    }

    TersusOdometry loadTersusOdometry(const std::filesystem::path& csv_path,
                                      const uint64_t mcap_start_ns,
                                      const double at_rest_speed_mps,
                                      const double at_rest_min_s) {
        TersusOdometry out;
        std::ifstream in(lfs::core::native_fs::native_path(csv_path), std::ios::binary);
        if (!in)
            return out;

        std::string line;
        out.samples.reserve(4096);
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#')
                continue;
            std::stringstream ss(line);
            std::string tok;
            std::array<double, 8> vals{};
            std::array<int, 3> extra{};
            bool has_u64_ts = false;
            uint64_t ts_u64 = 0;
            int col = 0;
            bool ok = true;
            while (col < 11 && std::getline(ss, tok, ',')) {
                if (col == 0) {
                    const std::string trimmed = trimAscii(tok);
                    if (!trimmed.empty() && trimmed[0] != '-') {
                        char* end = nullptr;
                        errno = 0;
                        const unsigned long long v = std::strtoull(trimmed.c_str(), &end, 10);
                        if (end != trimmed.c_str() && errno != ERANGE && *end == '\0') {
                            ts_u64 = static_cast<uint64_t>(v);
                            has_u64_ts = true;
                            vals[0] = static_cast<double>(ts_u64);
                            ++col;
                            continue;
                        }
                    }
                    if (!parseStrictDouble(tok, vals[0])) {
                        ok = false;
                        break;
                    }
                } else if (col < 8) {
                    if (!parseStrictDouble(tok, vals[static_cast<size_t>(col)])) {
                        ok = false;
                        break;
                    }
                } else {
                    if (!parseStrictInt(tok, extra[static_cast<size_t>(col - 8)])) {
                        ok = false;
                        break;
                    }
                }
                ++col;
            }
            if (!ok || col < 4)
                continue;
            TersusOdometrySample s;
            if (has_u64_ts) {
                const double dt_ns = ts_u64 >= mcap_start_ns
                                         ? static_cast<double>(ts_u64 - mcap_start_ns)
                                         : -static_cast<double>(mcap_start_ns - ts_u64);
                s.time_s = dt_ns * 1e-9;
            } else {
                s.time_s = (vals[0] - static_cast<double>(mcap_start_ns)) * 1e-9;
            }
            s.pos_world = {vals[1], vals[2], vals[3]};
            if (!std::isfinite(s.time_s) || !std::isfinite(s.pos_world[0]) || !std::isfinite(s.pos_world[1]) ||
                !std::isfinite(s.pos_world[2])) {
                continue;
            }
            s.pos_dataset = {-s.pos_world[1], -s.pos_world[2], s.pos_world[0]};
            if (col >= 8) {
                double qx = vals[4], qy = vals[5], qz = vals[6], qw = vals[7];
                const double qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
                if (qn > 1e-9 && std::isfinite(qn)) {
                    qx /= qn;
                    qy /= qn;
                    qz /= qn;
                    qw /= qn;
                    s.quat_xyzw = {qx, qy, qz, qw};
                }
                const double siny_cosp = 2.0 * (s.quat_xyzw[3] * s.quat_xyzw[2] + s.quat_xyzw[0] * s.quat_xyzw[1]);
                const double cosy_cosp = 1.0 - 2.0 * (s.quat_xyzw[1] * s.quat_xyzw[1] + s.quat_xyzw[2] * s.quat_xyzw[2]);
                s.yaw_rad = std::atan2(siny_cosp, cosy_cosp);
            }
            if (col >= 9)
                s.points = extra[0];
            if (col >= 10)
                s.rtk_ppk_fix = extra[1];
            if (col >= 11)
                s.ctrl_pt_idx = extra[2];
            out.samples.push_back(s);
        }

        const size_t n = out.samples.size();
        for (const auto& s : out.samples) {
            if (s.rtk_ppk_fix > 0)
                ++out.rtk_ppk_fixed_samples;
        }

        // Coalesce contiguous control-point visits where ctrl_pt_idx > 0.
        size_t cp_i = 0;
        while (cp_i < n) {
            const int cp_id = out.samples[cp_i].ctrl_pt_idx;
            if (cp_id <= 0) {
                ++cp_i;
                continue;
            }
            size_t cp_end = cp_i;
            while (cp_end + 1 < n && out.samples[cp_end + 1].ctrl_pt_idx == cp_id)
                ++cp_end;
            const size_t cnt = cp_end - cp_i + 1;
            std::vector<double> xs, ys, zs;
            xs.reserve(cnt);
            ys.reserve(cnt);
            zs.reserve(cnt);
            for (size_t k = cp_i; k <= cp_end; ++k) {
                xs.push_back(out.samples[k].pos_world[0]);
                ys.push_back(out.samples[k].pos_world[1]);
                zs.push_back(out.samples[k].pos_world[2]);
            }
            TersusControlPointVisit visit;
            visit.ctrl_pt_idx = cp_id;
            visit.start_time_s = out.samples[cp_i].time_s;
            visit.end_time_s = out.samples[cp_end].time_s;
            visit.pos_world = {exactMedian(xs), exactMedian(ys), exactMedian(zs)};
            visit.pos_dataset = {-visit.pos_world[1], -visit.pos_world[2], visit.pos_world[0]};
            visit.sample_count = cnt;
            out.control_points.push_back(visit);
            cp_i = cp_end + 1;
        }

        finalizeOdometryMetrics(out, at_rest_speed_mps, at_rest_min_s, /*use_time_window=*/false);
        return out;
    }

    TersusOdometry loadShareOdometry(const std::filesystem::path& txt_path,
                                     const uint64_t start_ns,
                                     const double at_rest_speed_mps,
                                     const double at_rest_min_s) {
        TersusOdometry out;
        std::ifstream in(lfs::core::native_fs::native_path(txt_path), std::ios::binary);
        if (!in)
            return out;

        std::string line;
        out.samples.reserve(4096);
        uint64_t prev_ts_ns = 0;
        bool has_prev_ts = false;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            const std::string trimmed = trimAscii(line);
            if (trimmed.empty() || trimmed[0] == '#')
                continue;

            std::istringstream ss(trimmed);
            std::string ts_tok;
            if (!(ss >> ts_tok))
                continue;
            uint64_t ts_ns = 0;
            if (!parseDecimalSecondsToNs(ts_tok, ts_ns))
                continue;

            std::array<double, 7> vals{};
            bool ok = true;
            for (size_t k = 0; k < 7; ++k) {
                std::string tok;
                if (!(ss >> tok) || !parseStrictDouble(tok, vals[k])) {
                    ok = false;
                    break;
                }
            }
            if (!ok)
                continue;

            int raw_rtk_status = 0;
            std::string rtk_tok;
            if (ss >> rtk_tok) {
                if (!parseStrictInt(rtk_tok, raw_rtk_status))
                    continue;
            }
            std::string extra_tok;
            if (ss >> extra_tok)
                continue;

            // Enforce monotonic non-decreasing timestamps; check before validating rest of row,
            // and only advance prev_ts_ns after the entire sample is accepted.
            if (has_prev_ts && ts_ns < prev_ts_ns)
                continue;

            TersusOdometrySample s;
            const double dt_ns = ts_ns >= start_ns
                                     ? static_cast<double>(ts_ns - start_ns)
                                     : -static_cast<double>(start_ns - ts_ns);
            s.time_s = dt_ns * 1e-9;
            s.pos_world = {vals[0], vals[1], vals[2]};
            if (!std::isfinite(s.time_s) || !std::isfinite(s.pos_world[0]) || !std::isfinite(s.pos_world[1]) ||
                !std::isfinite(s.pos_world[2])) {
                continue;
            }
            s.pos_dataset = {-s.pos_world[1], -s.pos_world[2], s.pos_world[0]};

            double qx = vals[3], qy = vals[4], qz = vals[5], qw = vals[6];
            const double qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
            if (!(qn > 1e-9) || !std::isfinite(qn))
                continue;
            qx /= qn;
            qy /= qn;
            qz /= qn;
            qw /= qn;
            s.quat_xyzw = {qx, qy, qz, qw};
            const double siny_cosp = 2.0 * (qw * qz + qx * qy);
            const double cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
            s.yaw_rad = std::atan2(siny_cosp, cosy_cosp);
            // Preserve raw rtk_status without assuming every positive value is fixed RTK.
            s.rtk_ppk_fix = raw_rtk_status;
            prev_ts_ns = ts_ns;
            has_prev_ts = true;
            out.samples.push_back(s);
        }

        finalizeOdometryMetrics(out, at_rest_speed_mps, at_rest_min_s, /*use_time_window=*/true);
        return out;
    }

} // namespace lfs::io
