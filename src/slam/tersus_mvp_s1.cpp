/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "tersus_mvp_s1.hpp"

#include "engine/geometry.hpp"
#include "lidar/gnss_rtk.hpp"

#include <Eigen/LU>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <io/tersus_capture_io.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace lfs::slam {
    using namespace lfs::io;
    namespace {
        constexpr std::string_view kAsciiWs = " \t\r\n";

        std::string trimAscii(std::string_view sv) {
            while (!sv.empty() && kAsciiWs.find(sv.front()) != std::string_view::npos)
                sv.remove_prefix(1);
            while (!sv.empty() && kAsciiWs.find(sv.back()) != std::string_view::npos)
                sv.remove_suffix(1);
            return std::string(sv);
        }

        std::string toLowerAscii(std::string s) {
            for (char& c : s) {
                if (c >= 'A' && c <= 'Z')
                    c = static_cast<char>(c - 'A' + 'a');
            }
            return s;
        }

        bool startsWithIgnoreCase(std::string_view s, std::string_view prefix) noexcept {
            if (s.size() < prefix.size())
                return false;
            for (size_t i = 0; i < prefix.size(); ++i) {
                char a = s[i];
                char b = prefix[i];
                if (a >= 'A' && a <= 'Z')
                    a = static_cast<char>(a - 'A' + 'a');
                if (b >= 'A' && b <= 'Z')
                    b = static_cast<char>(b - 'A' + 'a');
                if (a != b)
                    return false;
            }
            return true;
        }

        bool endsWithIgnoreCase(std::string_view s, std::string_view suffix) noexcept {
            if (s.size() < suffix.size())
                return false;
            return startsWithIgnoreCase(s.substr(s.size() - suffix.size()), suffix);
        }

        // Locale-independent strict floating-point and integer parsers via std::from_chars.
        bool parseStrictDouble(std::string_view tok, double& out) noexcept {
            const std::string t = trimAscii(tok);
            if (t.empty())
                return false;
            std::string_view sv(t);
            if (sv.front() == '+') {
                sv.remove_prefix(1);
                if (sv.empty())
                    return false;
            }
            double v = 0.0;
            const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
            if (ec != std::errc{} || ptr != sv.data() + sv.size() || !std::isfinite(v))
                return false;
            out = v;
            return true;
        }

        bool parseStrictInt(std::string_view tok, int& out) noexcept {
            const std::string t = trimAscii(tok);
            if (t.empty())
                return false;
            std::string_view sv(t);
            if (sv.front() == '+') {
                sv.remove_prefix(1);
                if (sv.empty())
                    return false;
            }
            int v = 0;
            const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
            if (ec != std::errc{} || ptr != sv.data() + sv.size())
                return false;
            out = v;
            return true;
        }

        struct ResolvedPaths {
            std::filesystem::path root_dir;
            std::filesystem::path mcap_path;
            std::filesystem::path calibration_path;
            std::filesystem::path device_info_path;
            bool mcap_verified = false;
        };

        std::optional<ResolvedPaths> resolvePaths(const std::filesystem::path& input) noexcept {
            std::error_code ec;
            ResolvedPaths out;
            if (lfs::core::native_fs::is_directory(input, ec)) {
                out.root_dir = input;
                const auto mcap_data = input / "data" / "data_raw.mcap";
                const auto mcap_root = input / "data_raw.mcap";
                if (lfs::core::native_fs::is_regular_file(mcap_data, ec))
                    out.mcap_path = mcap_data;
                else if (lfs::core::native_fs::is_regular_file(mcap_root, ec))
                    out.mcap_path = mcap_root;
                else
                    return std::nullopt;

                const auto cal_info = input / "info" / "calibration.json";
                const auto cal_root = input / "calibration.json";
                if (lfs::core::native_fs::is_regular_file(cal_info, ec))
                    out.calibration_path = cal_info;
                else if (lfs::core::native_fs::is_regular_file(cal_root, ec))
                    out.calibration_path = cal_root;
                else
                    return std::nullopt;

                const auto dev_info = input / "info" / "device_info.json";
                if (lfs::core::native_fs::is_regular_file(dev_info, ec))
                    out.device_info_path = dev_info;
                return out;
            }

            if (isMcapFile(input)) {
                out.mcap_path = input;
                out.mcap_verified = true;
                const auto parent = input.parent_path();
                const auto grand = parent.parent_path();
                if (lfs::core::native_fs::is_regular_file(grand / "info" / "calibration.json", ec)) {
                    out.root_dir = grand;
                    out.calibration_path = grand / "info" / "calibration.json";
                    const auto dev = grand / "info" / "device_info.json";
                    if (lfs::core::native_fs::is_regular_file(dev, ec))
                        out.device_info_path = dev;
                    return out;
                }
                if (lfs::core::native_fs::is_regular_file(parent / "info" / "calibration.json", ec)) {
                    out.root_dir = parent;
                    out.calibration_path = parent / "info" / "calibration.json";
                    const auto dev = parent / "info" / "device_info.json";
                    if (lfs::core::native_fs::is_regular_file(dev, ec))
                        out.device_info_path = dev;
                    return out;
                }
                if (lfs::core::native_fs::is_regular_file(parent / "calibration.json", ec)) {
                    out.root_dir = parent;
                    out.calibration_path = parent / "calibration.json";
                    return out;
                }
            }
            return std::nullopt;
        }

        struct ResolvedSharePaths {
            std::filesystem::path root_dir;
            std::filesystem::path main_bag_path;
            std::filesystem::path info_bag_path;
            std::filesystem::path calibration_path;
            std::filesystem::path project_info_path;
            bool bag_verified = false;
            bool info_bag_exact_match = false;
            size_t ambiguous_main_bags = 0;
        };

        std::filesystem::path findShareInfoBag(const std::filesystem::path& root_dir,
                                               const std::filesystem::path& main_bag_path,
                                               bool& exact_match_out) noexcept {
            exact_match_out = false;
            std::error_code ec;
            const auto info_dir = root_dir / "info";
            if (!lfs::core::native_fs::is_directory(info_dir, ec))
                return {};

            const std::string stem = core::path_to_utf8(main_bag_path.stem());
            if (startsWithIgnoreCase(stem, "all_") && stem.size() > 4) {
                const auto exact = info_dir / core::utf8_to_path("info_" + stem.substr(4) + ".bag");
                if (isRosbagFile(exact)) {
                    exact_match_out = true;
                    return exact;
                }
            }

            std::vector<std::filesystem::path> info_bags;
            auto it = lfs::core::native_fs::directory_iterator(info_dir, ec);
            for (; !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
                std::error_code f_ec;
                if (!it->is_regular_file(f_ec) || f_ec)
                    continue;
                const auto p = lfs::core::native_fs::entry_path(info_dir, it->path());
                const std::string fname = core::path_to_utf8(p.filename());
                if (startsWithIgnoreCase(fname, "info_") && endsWithIgnoreCase(fname, ".bag") && isRosbagFile(p))
                    info_bags.push_back(p);
            }
            if (!ec && info_bags.size() == 1)
                return info_bags.front();
            return {};
        }

        std::optional<ResolvedSharePaths> resolveSharePaths(const std::filesystem::path& input) noexcept {
            std::error_code ec;
            ResolvedSharePaths out;
            if (lfs::core::native_fs::is_directory(input, ec)) {
                const auto cal_info = input / "info" / "calibration.yaml";
                if (!lfs::core::native_fs::is_regular_file(cal_info, ec))
                    return std::nullopt;

                std::vector<std::filesystem::path> all_bags;
                std::vector<std::filesystem::path> other_root_bags;
                auto it = lfs::core::native_fs::directory_iterator(input, ec);
                for (; !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
                    std::error_code f_ec;
                    if (!it->is_regular_file(f_ec) || f_ec)
                        continue;
                    const auto p = lfs::core::native_fs::entry_path(input, it->path());
                    const std::string fname = core::path_to_utf8(p.filename());
                    if (!endsWithIgnoreCase(fname, ".bag"))
                        continue;
                    if (!isRosbagFile(p))
                        continue;
                    if (startsWithIgnoreCase(fname, "all_"))
                        all_bags.push_back(p);
                    else if (!startsWithIgnoreCase(fname, "info_"))
                        other_root_bags.push_back(p);
                }
                if (ec)
                    return std::nullopt;

                const auto& candidates = !all_bags.empty() ? all_bags : other_root_bags;
                if (candidates.empty())
                    return std::nullopt;

                out.root_dir = input;
                out.calibration_path = cal_info;
                const auto pinfo = input / "project_info.json";
                if (lfs::core::native_fs::is_regular_file(pinfo, ec))
                    out.project_info_path = pinfo;

                if (candidates.size() > 1) {
                    out.ambiguous_main_bags = candidates.size();
                    return out;
                }
                out.main_bag_path = candidates.front();
                out.bag_verified = true;
                out.info_bag_path = findShareInfoBag(out.root_dir, out.main_bag_path, out.info_bag_exact_match);
                return out;
            }

            if (isRosbagFile(input)) {
                const auto parent = input.parent_path();
                const std::string fname = core::path_to_utf8(input.filename());
                const std::string parent_name = toLowerAscii(core::path_to_utf8(parent.filename()));
                // Never treat auxiliary info/info_*.bag as a main capture recording.
                if (parent_name == "info" && startsWithIgnoreCase(fname, "info_"))
                    return std::nullopt;
                const auto cal_info = parent / "info" / "calibration.yaml";
                if (!lfs::core::native_fs::is_regular_file(cal_info, ec))
                    return std::nullopt;
                out.root_dir = parent;
                out.main_bag_path = input;
                out.bag_verified = true;
                out.calibration_path = cal_info;
                const auto pinfo = parent / "project_info.json";
                if (lfs::core::native_fs::is_regular_file(pinfo, ec))
                    out.project_info_path = pinfo;
                out.info_bag_path = findShareInfoBag(out.root_dir, out.main_bag_path, out.info_bag_exact_match);
                return out;
            }
            return std::nullopt;
        }

        Eigen::Matrix3d projectSO3Svd(const Eigen::Matrix3d& raw) {
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(raw, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
            if (R.determinant() < 0.0) {
                Eigen::Matrix3d U = svd.matrixU();
                U.col(2) *= -1.0;
                R = U * svd.matrixV().transpose();
            }
            return engine::orthonormalizeSO3(R);
        }

        Eigen::Matrix3d validateAndProjectSO3(const Eigen::Matrix3d& raw, const char* label) {
            if (!raw.allFinite())
                throw std::runtime_error(std::string("Non-finite rotation matrix in ") + label);
            const double det = raw.determinant();
            if (!(det > 0.5 && det < 1.5))
                throw std::runtime_error(std::string("Invalid rotation determinant (reflection or singular) in ") + label);
            const double ortho_err = (raw.transpose() * raw - Eigen::Matrix3d::Identity()).norm();
            if (ortho_err > 0.05)
                throw std::runtime_error(std::string("Non-orthogonal rotation matrix in ") + label);
            return projectSO3Svd(raw);
        }

        Eigen::Matrix3d readMat3(const nlohmann::json& j) {
            Eigen::Matrix3d m;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    m(r, c) = j.at(r).at(c).get<double>();
            return projectSO3Svd(m);
        }

        Eigen::Vector3d readVec3(const nlohmann::json& j) {
            return Eigen::Vector3d(j.at(0).get<double>(), j.at(1).get<double>(), j.at(2).get<double>());
        }

        void requireRos1Encoding(const McapSummary& summary, const uint16_t channel_id, const char* role) {
            const auto it = summary.channels.find(channel_id);
            if (it == summary.channels.end())
                return;
            if (!it->second.message_encoding.empty() && it->second.message_encoding != "ros1") {
                throw std::runtime_error(std::string("Unsupported MCAP encoding '") + it->second.message_encoding +
                                         "' on " + role + " topic '" + it->second.topic + "' (expected ros1)");
            }
        }

        uint64_t computeFolderBytes(const std::filesystem::path& root) noexcept {
            std::error_code ec;
            uint64_t total = 0;
            auto it = lfs::core::native_fs::recursive_directory_iterator(
                root, std::filesystem::directory_options::skip_permission_denied, ec);
            for (; !ec && it != std::filesystem::recursive_directory_iterator{}; it.increment(ec)) {
                std::error_code f_ec;
                if (it->is_regular_file(f_ec) && !f_ec) {
                    const auto sz = it->file_size(f_ec);
                    if (!f_ec)
                        total += sz;
                }
            }
            return total;
        }

        // Strict, bounded, indentation-scoped parser for OpenCV YAML calibration files
        // (%YAML:1.0, !!opencv-matrix, multiline bracket arrays, CRLF, scoped keys).
        struct OpenCvYamlDoc {
            std::map<std::string, std::string> scalars;
            std::map<std::string, std::vector<double>> arrays;
            std::map<std::string, std::string> tags;

            [[nodiscard]] std::string getString(const std::string& path) const {
                const auto it = scalars.find(path);
                return it != scalars.end() ? it->second : std::string{};
            }

            [[nodiscard]] std::string getTag(const std::string& path) const {
                const auto it = tags.find(path);
                return it != tags.end() ? it->second : std::string{};
            }

            [[nodiscard]] double requireDouble(const std::string& path) const {
                const auto it = scalars.find(path);
                if (it == scalars.end())
                    throw std::runtime_error("Missing required YAML scalar '" + path + "'");
                double v = 0.0;
                if (!parseStrictDouble(it->second, v))
                    throw std::runtime_error("Invalid numeric YAML scalar '" + path + "': " + it->second);
                return v;
            }

            [[nodiscard]] double optionalDouble(const std::string& path, const double fallback) const {
                const auto it = scalars.find(path);
                if (it == scalars.end())
                    return fallback;
                double v = 0.0;
                if (!parseStrictDouble(it->second, v))
                    throw std::runtime_error("Invalid numeric YAML scalar '" + path + "': " + it->second);
                return v;
            }

            [[nodiscard]] int requireInt(const std::string& path) const {
                const auto it = scalars.find(path);
                if (it == scalars.end())
                    throw std::runtime_error("Missing required YAML integer '" + path + "'");
                int v = 0;
                if (!parseStrictInt(it->second, v))
                    throw std::runtime_error("Invalid integer YAML scalar '" + path + "': " + it->second);
                return v;
            }

            [[nodiscard]] const std::vector<double>& requireArray(const std::string& path,
                                                                  const size_t expected_len) const {
                const auto it = arrays.find(path);
                if (it == arrays.end())
                    throw std::runtime_error("Missing required YAML numeric array '" + path + "'");
                if (it->second.size() != expected_len) {
                    throw std::runtime_error("YAML array '" + path + "' has " + std::to_string(it->second.size()) +
                                             " elements, expected " + std::to_string(expected_len));
                }
                return it->second;
            }
        };

        std::string stripYamlComment(std::string_view line) {
            bool in_single = false;
            bool in_double = false;
            bool escaped = false;
            for (size_t i = 0; i < line.size(); ++i) {
                const char c = line[i];
                if (in_double) {
                    if (escaped)
                        escaped = false;
                    else if (c == '\\')
                        escaped = true;
                    else if (c == '"')
                        in_double = false;
                    continue;
                }
                if (in_single) {
                    if (c == '\'')
                        in_single = false;
                    continue;
                }
                if (c == '"')
                    in_double = true;
                else if (c == '\'')
                    in_single = true;
                else if (c == '#')
                    return std::string(line.substr(0, i));
            }
            return std::string(line);
        }

        std::vector<double> parseBracketedNumbers(std::string_view content, const std::string& key_path) {
            constexpr size_t kMaxArrayElements = 4096u;
            std::vector<double> out;
            size_t pos = 0;
            while (pos < content.size()) {
                while (pos < content.size() &&
                       (kAsciiWs.find(content[pos]) != std::string_view::npos || content[pos] == ',')) {
                    ++pos;
                }
                if (pos >= content.size())
                    break;
                size_t end = pos;
                while (end < content.size() &&
                       kAsciiWs.find(content[end]) == std::string_view::npos && content[end] != ',') {
                    ++end;
                }
                if (out.size() >= kMaxArrayElements)
                    throw std::runtime_error("YAML array '" + key_path + "' exceeds maximum element limit");
                double v = 0.0;
                if (!parseStrictDouble(content.substr(pos, end - pos), v)) {
                    throw std::runtime_error("Non-numeric entry in YAML array '" + key_path + "'");
                }
                out.push_back(v);
                pos = end;
            }
            return out;
        }

        OpenCvYamlDoc parseOpenCvYaml(const std::filesystem::path& path) {
            constexpr uint64_t kMaxYamlBytes = 2ULL * 1024ULL * 1024ULL;
            constexpr size_t kMaxYamlLines = 20'000u;
            constexpr size_t kMaxLineLength = 16'384u;
            constexpr size_t kMaxNestingDepth = 16u;

            std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
            if (!in)
                throw std::runtime_error("Cannot open OpenCV calibration YAML: " + core::path_to_utf8(path));
            const auto sz = in.tellg();
            if (sz < 0 || static_cast<uint64_t>(sz) > kMaxYamlBytes)
                throw std::runtime_error("OpenCV calibration YAML exceeds 2 MiB safety limit: " + core::path_to_utf8(path));
            in.seekg(0, std::ios::beg);

            OpenCvYamlDoc doc;
            std::unordered_set<std::string> seen_mappings;
            std::vector<std::pair<size_t, std::string>> scope;
            std::string line;
            size_t total_lines = 0;

            bool collecting_array = false;
            std::string array_path;
            std::string array_buf;

            auto makeScopedKey = [&](const std::string& key) -> std::string {
                std::string full;
                for (const auto& [_, name] : scope) {
                    if (!full.empty())
                        full += '.';
                    full += name;
                }
                if (!full.empty())
                    full += '.';
                full += key;
                return full;
            };

            auto insertUniqueScalar = [&](const std::string& full_key, std::string val) {
                if (seen_mappings.contains(full_key) || doc.scalars.contains(full_key) || doc.arrays.contains(full_key))
                    throw std::runtime_error("Duplicate YAML key '" + full_key + "' in " + core::path_to_utf8(path));
                doc.scalars.emplace(full_key, std::move(val));
            };

            auto insertUniqueArray = [&](const std::string& full_key, std::vector<double> vals) {
                if (seen_mappings.contains(full_key) || doc.scalars.contains(full_key) || doc.arrays.contains(full_key))
                    throw std::runtime_error("Duplicate YAML key '" + full_key + "' in " + core::path_to_utf8(path));
                doc.arrays.emplace(full_key, std::move(vals));
            };

            while (std::getline(in, line)) {
                if (++total_lines > kMaxYamlLines || line.size() > kMaxLineLength)
                    throw std::runtime_error("OpenCV calibration YAML exceeds line safety limit: " + core::path_to_utf8(path));
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();

                const std::string no_comment = stripYamlComment(line);
                const std::string trimmed = trimAscii(no_comment);
                if (trimmed.empty())
                    continue;
                if (trimmed[0] == '%' || trimmed == "---" || trimmed == "...")
                    continue;

                if (collecting_array) {
                    const size_t close_pos = trimmed.find(']');
                    if (close_pos == std::string::npos) {
                        array_buf.push_back(' ');
                        array_buf += trimmed;
                        continue;
                    }
                    const std::string trailing = trimAscii(std::string_view(trimmed).substr(close_pos + 1));
                    if (!trailing.empty()) {
                        throw std::runtime_error("Unexpected trailing content after ']' in YAML array '" +
                                                 array_path + "'");
                    }
                    array_buf.push_back(' ');
                    array_buf += trimmed.substr(0, close_pos);
                    insertUniqueArray(array_path, parseBracketedNumbers(array_buf, array_path));
                    collecting_array = false;
                    array_path.clear();
                    array_buf.clear();
                    continue;
                }

                size_t indent = 0;
                while (indent < no_comment.size() && (no_comment[indent] == ' ' || no_comment[indent] == '\t'))
                    ++indent;

                const size_t colon = trimmed.find(':');
                if (colon == std::string::npos)
                    throw std::runtime_error("Malformed YAML line without ':' in " + core::path_to_utf8(path));

                const std::string key = trimAscii(std::string_view(trimmed).substr(0, colon));
                if (key.empty())
                    throw std::runtime_error("Empty YAML key in " + core::path_to_utf8(path));
                std::string val = trimAscii(std::string_view(trimmed).substr(colon + 1));

                while (!scope.empty() && scope.back().first >= indent)
                    scope.pop_back();

                const std::string full_key = makeScopedKey(key);
                if (val.empty() || startsWithIgnoreCase(val, "!!")) {
                    if (seen_mappings.contains(full_key) || doc.scalars.contains(full_key) || doc.arrays.contains(full_key))
                        throw std::runtime_error("Duplicate YAML mapping key '" + full_key + "' in " + core::path_to_utf8(path));
                    if (scope.size() >= kMaxNestingDepth)
                        throw std::runtime_error("YAML nesting depth exceeded in " + core::path_to_utf8(path));
                    seen_mappings.insert(full_key);
                    scope.emplace_back(indent, key);
                    if (!val.empty())
                        doc.tags.emplace(full_key, std::move(val));
                    continue;
                }

                if (val.front() == '[') {
                    const size_t close_pos = val.find(']');
                    if (close_pos != std::string::npos) {
                        const std::string trailing = trimAscii(std::string_view(val).substr(close_pos + 1));
                        if (!trailing.empty()) {
                            throw std::runtime_error("Unexpected trailing content after ']' in YAML array '" +
                                                     full_key + "'");
                        }
                        insertUniqueArray(full_key, parseBracketedNumbers(
                                                        std::string_view(val).substr(1, close_pos - 1), full_key));
                    } else {
                        collecting_array = true;
                        array_path = full_key;
                        array_buf = val.substr(1);
                    }
                    continue;
                }

                if (val.size() >= 2 && val.front() == '"' && val.back() == '"') {
                    std::string unescaped;
                    unescaped.reserve(val.size() - 2);
                    for (size_t i = 1; i + 1 < val.size(); ++i) {
                        if (val[i] == '\\' && i + 2 < val.size()) {
                            const char nxt = val[++i];
                            if (nxt == '"' || nxt == '\\')
                                unescaped.push_back(nxt);
                            else {
                                unescaped.push_back('\\');
                                unescaped.push_back(nxt);
                            }
                        } else {
                            unescaped.push_back(val[i]);
                        }
                    }
                    val = std::move(unescaped);
                } else if (val.size() >= 2 && val.front() == '\'' && val.back() == '\'') {
                    std::string unescaped;
                    unescaped.reserve(val.size() - 2);
                    for (size_t i = 1; i + 1 < val.size(); ++i) {
                        if (val[i] == '\'' && i + 2 < val.size() && val[i + 1] == '\'')
                            ++i;
                        unescaped.push_back(val[i]);
                    }
                    val = std::move(unescaped);
                }
                insertUniqueScalar(full_key, std::move(val));
            }

            if (collecting_array)
                throw std::runtime_error("Unterminated YAML array '" + array_path + "' in " + core::path_to_utf8(path));

            return doc;
        }

        void validateOpenCvMatrixHeader(const OpenCvYamlDoc& doc, const std::string& prefix,
                                        const int expected_rows, const int expected_cols) {
            const std::string tag = doc.getTag(prefix);
            if (tag != "!!opencv-matrix") {
                throw std::runtime_error("Missing or unexpected YAML matrix tag '" + tag + "' at '" + prefix +
                                         "' (expected !!opencv-matrix)");
            }
            const std::string dt = doc.getString(prefix + ".dt");
            if (dt != "d" && dt != "f")
                throw std::runtime_error("Missing or unsupported OpenCV matrix dtype '" + dt + "' at '" + prefix + "'");
            const int rows = doc.requireInt(prefix + ".rows");
            const int cols = doc.requireInt(prefix + ".cols");
            if (rows != expected_rows || cols != expected_cols) {
                throw std::runtime_error("Expected " + std::to_string(expected_rows) + "x" +
                                         std::to_string(expected_cols) + " opencv-matrix at '" + prefix + "'");
            }
        }

        void parseOpenCvTransform4x4(const OpenCvYamlDoc& doc, const std::string& prefix,
                                     Eigen::Matrix3d& R_out, Eigen::Vector3d& t_out) {
            validateOpenCvMatrixHeader(doc, prefix, 4, 4);
            const auto& d = doc.requireArray(prefix + ".data", 16);
            Eigen::Matrix<double, 4, 4, Eigen::RowMajor> T;
            for (int i = 0; i < 16; ++i)
                T(i / 4, i % 4) = d[size_t(i)];
            if (!T.allFinite())
                throw std::runtime_error("Non-finite 4x4 transform at '" + prefix + "'");
            if (std::abs(T(3, 0)) > 1e-4 || std::abs(T(3, 1)) > 1e-4 ||
                std::abs(T(3, 2)) > 1e-4 || std::abs(T(3, 3) - 1.0) > 1e-4) {
                throw std::runtime_error("Invalid homogeneous bottom row in 4x4 transform at '" + prefix + "'");
            }
            const Eigen::Matrix3d R_raw = T.topLeftCorner<3, 3>();
            R_out = validateAndProjectSO3(R_raw, prefix.c_str());
            t_out = T.topRightCorner<3, 1>();
        }

        Eigen::Matrix3d parseOpenCvMatrix3x3(const OpenCvYamlDoc& doc, const std::string& prefix) {
            validateOpenCvMatrixHeader(doc, prefix, 3, 3);
            const auto& d = doc.requireArray(prefix + ".data", 9);
            Eigen::Matrix<double, 3, 3, Eigen::RowMajor> M;
            for (int i = 0; i < 9; ++i)
                M(i / 3, i % 3) = d[size_t(i)];
            return validateAndProjectSO3(M, prefix.c_str());
        }

        double evalPolyFisheyeRho(const std::array<double, 6>& k2_to_k7, const double theta) noexcept {
            const double t2 = theta * theta;
            const double t3 = t2 * theta;
            const double t4 = t2 * t2;
            const double t5 = t4 * theta;
            const double t6 = t3 * t3;
            const double t7 = t6 * theta;
            return theta + k2_to_k7[0] * t2 + k2_to_k7[1] * t3 + k2_to_k7[2] * t4 +
                   k2_to_k7[3] * t5 + k2_to_k7[4] * t6 + k2_to_k7[5] * t7;
        }

        double evalPolyFisheyeDrho(const std::array<double, 6>& k2_to_k7, const double theta) noexcept {
            const double t2 = theta * theta;
            const double t3 = t2 * theta;
            const double t4 = t2 * t2;
            const double t5 = t4 * theta;
            const double t6 = t3 * t3;
            return 1.0 + 2.0 * k2_to_k7[0] * theta + 3.0 * k2_to_k7[1] * t2 + 4.0 * k2_to_k7[2] * t3 +
                   5.0 * k2_to_k7[3] * t4 + 6.0 * k2_to_k7[4] * t5 + 7.0 * k2_to_k7[5] * t6;
        }

        // Binary ROS 1 cursor helpers (bounds-checked, little-endian via memcpy, MSVC-safe).
        struct Ros1Cursor {
            std::span<const uint8_t> buf;
            size_t pos = 0;

            [[nodiscard]] bool has(const size_t n) const noexcept {
                return pos <= buf.size() && n <= (buf.size() - pos);
            }

            template <typename T>
            [[nodiscard]] bool readLe(T& out) noexcept {
                if (!has(sizeof(T)))
                    return false;
                std::memcpy(&out, buf.data() + pos, sizeof(T));
                pos += sizeof(T);
                return true;
            }

            [[nodiscard]] bool readTimeNs(uint64_t& ns_out) noexcept {
                uint32_t sec = 0, nsec = 0;
                if (!readLe(sec) || !readLe(nsec))
                    return false;
                ns_out = uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec);
                return true;
            }

            [[nodiscard]] bool readString(std::string& out, const size_t max_len = 16384u) {
                uint32_t len = 0;
                if (!readLe(len) || len > max_len || !has(len))
                    return false;
                out.assign(reinterpret_cast<const char*>(buf.data() + pos), len);
                pos += len;
                return true;
            }

            [[nodiscard]] bool skipString(const size_t max_len = 16384u) noexcept {
                uint32_t len = 0;
                if (!readLe(len) || len > max_len || !has(len))
                    return false;
                pos += len;
                return true;
            }

            [[nodiscard]] bool readHeader(uint64_t* stamp_ns_out = nullptr, std::string* frame_id_out = nullptr) {
                uint32_t seq = 0;
                uint64_t stamp = 0;
                if (!readLe(seq) || !readTimeNs(stamp))
                    return false;
                if (stamp_ns_out)
                    *stamp_ns_out = stamp;
                if (frame_id_out)
                    return readString(*frame_id_out);
                return skipString();
            }
        };

        [[nodiscard]] bool isCompressedImageType(std::string_view type_name) noexcept {
            return endsWithIgnoreCase(type_name, "/CompressedImage") ||
                   endsWithIgnoreCase(type_name, ".CompressedImage");
        }

        [[nodiscard]] bool checkedAnchorOffset(const ClockAnchor& a, int64_t& out) noexcept {
            return checkedSubNs(a.host_ns, a.sensor_ns, out);
        }

        [[nodiscard]] bool checkedDiffI64(const int64_t b, const int64_t a, int64_t& out) noexcept {
            if ((a > 0 && b < std::numeric_limits<int64_t>::min() + a) ||
                (a < 0 && b > std::numeric_limits<int64_t>::max() + a)) {
                return false;
            }
            out = b - a;
            return true;
        }

        [[nodiscard]] bool checkedAddI64(const int64_t a, const int64_t b, int64_t& out) noexcept {
            if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) ||
                (b < 0 && a < std::numeric_limits<int64_t>::min() - b)) {
                return false;
            }
            out = a + b;
            return true;
        }
    } // namespace

    // --- LidarRigClock ---

    double LidarRigClock::logSeconds(const uint64_t log_ns) const noexcept {
        return log_ns > first_log_ns ? double(log_ns - first_log_ns) * 1e-9 : 0.0;
    }

    std::optional<uint64_t> LidarRigClock::sensorToHostNs(const uint64_t sensor_ns) const noexcept {
        if (!has_split_clock)
            return sensor_ns;
        if (pps_anchors.empty())
            return std::nullopt;

        auto mapWithOffset = [](const uint64_t s_ns, const int64_t offset_ns) noexcept -> std::optional<uint64_t> {
            uint64_t out = 0;
            if (!checkedAddSignedNs(s_ns, offset_ns, out))
                return std::nullopt;
            return out;
        };

        if (pps_anchors.size() == 1 || sensor_ns <= pps_anchors.front().sensor_ns) {
            int64_t off = 0;
            if (!checkedAnchorOffset(pps_anchors.front(), off))
                return std::nullopt;
            return mapWithOffset(sensor_ns, off);
        }
        if (sensor_ns >= pps_anchors.back().sensor_ns) {
            int64_t off = 0;
            if (!checkedAnchorOffset(pps_anchors.back(), off))
                return std::nullopt;
            return mapWithOffset(sensor_ns, off);
        }

        const auto it = std::lower_bound(
            pps_anchors.begin(), pps_anchors.end(), sensor_ns,
            [](const ClockAnchor& a, const uint64_t t) { return a.sensor_ns < t; });
        if (it == pps_anchors.begin()) {
            int64_t off = 0;
            if (!checkedAnchorOffset(*it, off))
                return std::nullopt;
            return mapWithOffset(sensor_ns, off);
        }
        const auto& a = *(it - 1);
        const auto& b = *it;
        int64_t off_a = 0, off_b = 0;
        if (!checkedAnchorOffset(a, off_a) || !checkedAnchorOffset(b, off_b))
            return std::nullopt;
        if (b.sensor_ns <= a.sensor_ns)
            return mapWithOffset(sensor_ns, off_a);

        int64_t off_diff = 0;
        if (!checkedDiffI64(off_b, off_a, off_diff))
            return std::nullopt;
        const double alpha = double(sensor_ns - a.sensor_ns) / double(b.sensor_ns - a.sensor_ns);
        const double scaled = alpha * double(off_diff);
        if (!std::isfinite(scaled) ||
            scaled < double(std::numeric_limits<int64_t>::min() / 2) ||
            scaled > double(std::numeric_limits<int64_t>::max() / 2)) {
            return std::nullopt;
        }
        int64_t eff_off = 0;
        if (!checkedAddI64(off_a, static_cast<int64_t>(std::llround(scaled)), eff_off))
            return std::nullopt;
        return mapWithOffset(sensor_ns, eff_off);
    }

    std::optional<uint64_t> LidarRigClock::hostToSensorNs(const uint64_t host_ns) const noexcept {
        if (!has_split_clock)
            return host_ns;
        if (pps_anchors.empty())
            return std::nullopt;

        auto mapWithNegOffset = [](const uint64_t h_ns, const int64_t host_minus_sensor_ns) noexcept
            -> std::optional<uint64_t> {
            if (host_minus_sensor_ns == std::numeric_limits<int64_t>::min())
                return std::nullopt;
            uint64_t out = 0;
            if (!checkedAddSignedNs(h_ns, -host_minus_sensor_ns, out))
                return std::nullopt;
            return out;
        };

        if (pps_anchors.size() == 1 || host_ns <= pps_anchors.front().host_ns) {
            int64_t off = 0;
            if (!checkedAnchorOffset(pps_anchors.front(), off))
                return std::nullopt;
            return mapWithNegOffset(host_ns, off);
        }
        if (host_ns >= pps_anchors.back().host_ns) {
            int64_t off = 0;
            if (!checkedAnchorOffset(pps_anchors.back(), off))
                return std::nullopt;
            return mapWithNegOffset(host_ns, off);
        }

        const auto it = std::lower_bound(
            pps_anchors.begin(), pps_anchors.end(), host_ns,
            [](const ClockAnchor& a, const uint64_t t) { return a.host_ns < t; });
        if (it == pps_anchors.begin()) {
            int64_t off = 0;
            if (!checkedAnchorOffset(*it, off))
                return std::nullopt;
            return mapWithNegOffset(host_ns, off);
        }
        const auto& a = *(it - 1);
        const auto& b = *it;
        int64_t off_a = 0, off_b = 0;
        if (!checkedAnchorOffset(a, off_a) || !checkedAnchorOffset(b, off_b))
            return std::nullopt;
        if (b.host_ns <= a.host_ns)
            return mapWithNegOffset(host_ns, off_a);
        int64_t off_diff = 0;
        if (!checkedDiffI64(off_b, off_a, off_diff))
            return std::nullopt;
        const double alpha = double(host_ns - a.host_ns) / double(b.host_ns - a.host_ns);
        const double scaled = alpha * double(off_diff);
        if (!std::isfinite(scaled) ||
            scaled < double(std::numeric_limits<int64_t>::min() / 2) ||
            scaled > double(std::numeric_limits<int64_t>::max() / 2)) {
            return std::nullopt;
        }
        int64_t eff_off = 0;
        if (!checkedAddI64(off_a, static_cast<int64_t>(std::llround(scaled)), eff_off))
            return std::nullopt;
        return mapWithNegOffset(host_ns, eff_off);
    }

    double LidarRigClock::sensorSeconds(const uint64_t sensor_ns) const noexcept {
        if (!has_split_clock)
            return logSeconds(sensor_ns);
        if (const auto mapped_host = sensorToHostNs(sensor_ns))
            return logSeconds(*mapped_host);
        if (first_sensor_ns > 0)
            return sensor_ns > first_sensor_ns ? double(sensor_ns - first_sensor_ns) * 1e-9 : 0.0;
        return 0.0;
    }

    void LidarRigClock::setFallbackAnchorIfEmpty(const uint64_t sensor_ns, const uint64_t host_ns) noexcept {
        if (first_sensor_ns == 0 && sensor_ns > 0)
            first_sensor_ns = sensor_ns;
        if (has_split_clock && pps_anchors.empty() && sensor_ns > 0 && host_ns > 0) {
            int64_t off = 0;
            if (checkedSubNs(host_ns, sensor_ns, off)) {
                pps_anchors.push_back({sensor_ns, host_ns});
                using_fallback_anchor = true;
            }
        }
    }

    void LidarRigClock::recordFallbackImuSample(const uint64_t sensor_ns, const uint64_t host_ns) noexcept {
        if (first_sensor_ns == 0 && sensor_ns > 0)
            first_sensor_ns = sensor_ns;
        if (!has_split_clock || sensor_ns == 0 || host_ns == 0)
            return;
        // Never overwrite real PPS anchors from info_*.bag.
        if (!pps_anchors.empty() && !using_fallback_anchor)
            return;
        constexpr size_t kMaxFallbackSamples = 16;
        if (fallback_imu_offsets_.size() >= kMaxFallbackSamples)
            return;
        int64_t off = 0;
        if (!checkedSubNs(host_ns, sensor_ns, off))
            return;
        fallback_imu_offsets_.push_back(off);
        std::vector<int64_t> sorted = fallback_imu_offsets_;
        const size_t mid = sorted.size() / 2;
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(mid), sorted.end());
        const int64_t med_off = sorted[mid];
        uint64_t med_host = 0;
        if (checkedAddSignedNs(sensor_ns, med_off, med_host)) {
            pps_anchors.assign(1, {sensor_ns, med_host});
            using_fallback_anchor = true;
        }
    }

    // --- Unified Channel Resolution ---

    ResolvedLidarChannels resolveLidarRigChannels(const TersusMvpS1Capture& cap,
                                                  const io::McapSummary& summary) {
        ResolvedLidarChannels out;
        out.has_stats = !summary.channel_message_counts.empty();
        auto toU32 = [](const std::optional<uint16_t> id) -> std::optional<uint32_t> {
            return id ? std::optional<uint32_t>(*id) : std::nullopt;
        };

        auto ch_imu = summary.findChannelByTopic(cap.imu_topic);
        if (!ch_imu)
            ch_imu = summary.findChannelBySchemaSuffix("/Imu");
        auto ch_lidar = summary.findChannelByTopic(cap.lidar_topic);
        if (!ch_lidar)
            ch_lidar = summary.findChannelBySchemaSuffix("/CustomMsg");

        if (ch_imu) {
            requireRos1Encoding(summary, *ch_imu, "IMU");
            out.imu = *ch_imu;
            out.imu_count = summary.channelMessageCount(*ch_imu);
        }
        if (ch_lidar) {
            requireRos1Encoding(summary, *ch_lidar, "LiDAR");
            out.lidar = *ch_lidar;
            out.lidar_count = summary.channelMessageCount(*ch_lidar);
        }

        if (!cap.rtk_nmea_topic.empty()) {
            if (const auto ch = summary.findChannelByTopic(cap.rtk_nmea_topic)) {
                out.rtk_nmea = *ch;
                out.rtk_nmea_count = summary.channelMessageCount(*ch);
            }
        }
        if (!cap.rtk_time_topic.empty()) {
            if (const auto ch = summary.findChannelByTopic(cap.rtk_time_topic)) {
                out.rtk_time = *ch;
                out.rtk_time_count = summary.channelMessageCount(*ch);
            }
        }
        if (!cap.system_info_topic.empty()) {
            if (const auto ch = summary.findChannelByTopic(cap.system_info_topic)) {
                out.system_info = *ch;
                out.system_info_count = summary.channelMessageCount(*ch);
            }
        }

        std::unordered_set<uint32_t> used_cam_ids;
        out.cameras.reserve(cap.cameras.size());
        out.camera_topics.reserve(cap.cameras.size());
        out.camera_counts.reserve(cap.cameras.size());
        out.camera_foxglove.reserve(cap.cameras.size());
        for (const auto& cam : cap.cameras) {
            auto cid = summary.findChannelByTopic(cam.topic);
            if (cid) {
                const std::string schema = summary.channelSchemaName(*cid);
                if (!schema.empty() && !isCompressedImageType(schema))
                    cid.reset();
            }
            if (cid && !used_cam_ids.insert(*cid).second)
                cid.reset();
            if (cid)
                requireRos1Encoding(summary, *cid, "camera");
            out.cameras.push_back(toU32(cid));
            if (cid) {
                const auto it = summary.channels.find(*cid);
                out.camera_topics.push_back(it != summary.channels.end() ? it->second.topic : cam.topic);
                out.camera_counts.push_back(summary.channelMessageCount(*cid));
                const std::string schema = summary.channelSchemaName(*cid);
                out.camera_foxglove.push_back(schema.find("foxglove") != std::string::npos || schema.empty());
            } else {
                out.camera_topics.push_back(cam.topic);
                out.camera_counts.push_back(0);
                out.camera_foxglove.push_back(true);
            }
        }
        return out;
    }

    ResolvedLidarChannels resolveLidarRigChannels(const TersusMvpS1Capture& cap,
                                                  const io::RosbagSummary& summary) {
        ResolvedLidarChannels out;
        out.has_stats = !summary.connection_message_counts.empty();

        auto ch_imu = summary.findConnectionByTopic(cap.imu_topic);
        if (ch_imu && !endsWithIgnoreCase(summary.connectionType(*ch_imu), "/Imu"))
            ch_imu.reset();
        if (!ch_imu)
            ch_imu = summary.findConnectionByTypeSuffix("/Imu");

        auto ch_lidar = summary.findConnectionByTopic(cap.lidar_topic);
        if (ch_lidar && !endsWithIgnoreCase(summary.connectionType(*ch_lidar), "/CustomMsg"))
            ch_lidar.reset();
        if (!ch_lidar)
            ch_lidar = summary.findConnectionByTypeSuffix("/CustomMsg");

        if (ch_imu) {
            out.imu = *ch_imu;
            out.imu_count = summary.connectionMessageCount(*ch_imu);
        }
        if (ch_lidar) {
            out.lidar = *ch_lidar;
            out.lidar_count = summary.connectionMessageCount(*ch_lidar);
        }

        std::unordered_set<uint32_t> used_cam_ids;
        out.cameras.reserve(cap.cameras.size());
        out.camera_topics.reserve(cap.cameras.size());
        out.camera_counts.reserve(cap.cameras.size());
        out.camera_foxglove.reserve(cap.cameras.size());
        for (const auto& cam : cap.cameras) {
            std::optional<uint32_t> cid = summary.findConnectionByTopic(cam.topic);
            if (cid && !isCompressedImageType(summary.connectionType(*cid)))
                cid.reset();
            if (cid && used_cam_ids.contains(*cid))
                cid.reset();
            if (!cid) {
                const std::string want = toLowerAscii(cam.name);
                for (const auto& [id, conn] : summary.connections) {
                    if (used_cam_ids.contains(id) || !isCompressedImageType(conn.type))
                        continue;
                    if (!want.empty() && toLowerAscii(conn.topic).find(want) != std::string::npos) {
                        cid = id;
                        break;
                    }
                }
            }
            if (cid) {
                used_cam_ids.insert(*cid);
                const auto it = summary.connections.find(*cid);
                out.cameras.push_back(*cid);
                out.camera_topics.push_back(it != summary.connections.end() ? it->second.topic : cam.topic);
                out.camera_counts.push_back(summary.connectionMessageCount(*cid));
                out.camera_foxglove.push_back(false);
            } else {
                out.cameras.push_back(std::nullopt);
                out.camera_topics.push_back(cam.topic);
                out.camera_counts.push_back(0);
                out.camera_foxglove.push_back(false);
            }
        }
        return out;
    }

    // --- TersusCameraCalibration ---

    rig::LensCalibration TersusCameraCalibration::toRigLensCalibration() const {
        rig::LensCalibration cal;
        cal.model = rig::LensModel::ThetaPolynomial4;
        cal.width = width;
        cal.height = height;
        cal.camera_matrix << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0;
        cal.theta_polynomial = k;
        cal.theta_max = theta_max;
        cal.provenance = provenance.empty()
                             ? (cropped_rectangular_fisheye ? "share_c1_factory_calibration"
                                                            : "tersus_factory_calibration")
                             : provenance;
        return cal;
    }

    double TersusCameraCalibration::computeDomainThetaMax(const std::array<double, 4>& k_cand,
                                                          const double f_min) const noexcept {
        if (!(native_theta_max >= 0.8) || !std::isfinite(native_theta_max))
            return 0.0;
        const double max_r_norm = cropped_rectangular_fisheye
                                      ? (std::max(validCircleRadiusPx() * 1.08,
                                                  0.52 * double(std::max(width, height))) /
                                         std::max(f_min, 1.0))
                                      : ((0.505 * double(std::min(width, height))) / std::max(f_min, 1.0));
        const double upper_th = std::min(native_theta_max, cropped_rectangular_fisheye ? 2.15 : 1.95);
        const double min_dr = cropped_rectangular_fisheye ? 0.08 : 0.05;
        double best_th = 0.0;
        constexpr int kSteps = 1024;
        for (int i = 1; i <= kSteps; ++i) {
            const double th = upper_th * double(i) / double(kSteps);
            const double t2 = th * th;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t4 * t4;
            const double dr = 1.0 + 3.0 * k_cand[0] * t2 + 5.0 * k_cand[1] * t4 +
                              7.0 * k_cand[2] * t6 + 9.0 * k_cand[3] * t8;
            const double r = th * (1.0 + k_cand[0] * t2 + k_cand[1] * t4 + k_cand[2] * t6 + k_cand[3] * t8);
            if (!std::isfinite(dr) || !std::isfinite(r) || dr <= min_dr || r > max_r_norm)
                break;
            best_th = th;
        }
        // Never inflate a failed/collapsed domain via a lower clamp; return 0.0 to signal rejection.
        return best_th >= 0.8 ? std::min(best_th, native_theta_max) : 0.0;
    }

    double computeFisheyeThetaMax(const std::array<double, 4>& k, const double f_min, const int min_dim) noexcept {
        const double max_r_norm = (0.505 * double(min_dim)) / std::max(f_min, 1.0);
        double theta_max = 1.55;
        constexpr int kSteps = 1024;
        for (int i = 1; i <= kSteps; ++i) {
            const double th = 2.0 * double(i) / double(kSteps);
            const double t2 = th * th;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t4 * t4;
            const double dr = 1.0 + 3.0 * k[0] * t2 + 5.0 * k[1] * t4 + 7.0 * k[2] * t6 + 9.0 * k[3] * t8;
            const double r = th * (1.0 + k[0] * t2 + k[1] * t4 + k[2] * t6 + k[3] * t8);
            if (!std::isfinite(dr) || !std::isfinite(r) || dr <= 0.05 || r > max_r_norm)
                break;
            theta_max = th;
        }
        return std::clamp(theta_max, 0.8, 1.95);
    }

    bool fitPolyFisheyeToOpenCvFisheye(
        const std::array<double, 6>& k2_to_k7,
        const double a11,
        const double a12,
        const double a22,
        const double u0,
        const double v0,
        const int width,
        const int height,
        const double max_incident_deg,
        TersusCameraCalibration& cam_out,
        const double p1,
        const double p2) {
        if (width <= 0 || height <= 0 || !(a11 > 0.0) || !(a22 > 0.0) ||
            !std::isfinite(a11) || !std::isfinite(a12) || !std::isfinite(a22) ||
            !std::isfinite(u0) || !std::isfinite(v0) || !std::isfinite(p1) || !std::isfinite(p2)) {
            return false;
        }
        for (const double kv : k2_to_k7) {
            if (!std::isfinite(kv))
                return false;
        }

        const double max_inc_rad = (std::isfinite(max_incident_deg) && max_incident_deg > 10.0)
                                       ? std::min(max_incident_deg * (std::numbers::pi / 180.0), 2.20)
                                       : 2.10;
        const double f_scale = std::min(a11, a22);

        // 1. Find native monotonic angular limit (dr_poly/dtheta > 0.08).
        double theta_native_mono = 0.0;
        constexpr int kScanSteps = 2048;
        for (int i = 1; i <= kScanSteps; ++i) {
            const double th = max_inc_rad * double(i) / double(kScanSteps);
            const double rho = evalPolyFisheyeRho(k2_to_k7, th);
            const double drho = evalPolyFisheyeDrho(k2_to_k7, th);
            if (!std::isfinite(rho) || !std::isfinite(drho) || drho <= 0.08 || rho <= 0.0)
                break;
            theta_native_mono = th;
        }
        if (theta_native_mono < 0.85)
            return false;

        // Fit strictly inside the native monotonic domain up to the usable circular image radius (+2% margin).
        const double corner_r_px = std::max({
            std::hypot(u0, v0),
            std::hypot(double(width) - u0, v0),
            std::hypot(u0, double(height) - v0),
            std::hypot(double(width) - u0, double(height) - v0),
        });
        const double fit_r_cap_px = std::min(corner_r_px, 0.52 * double(std::max(width, height)));
        double theta_fit_max = theta_native_mono;
        for (int i = 1; i <= kScanSteps; ++i) {
            const double th = theta_native_mono * double(i) / double(kScanSteps);
            if (f_scale * evalPolyFisheyeRho(k2_to_k7, th) >= fit_r_cap_px) {
                theta_fit_max = th;
                break;
            }
        }
        theta_fit_max = std::clamp(theta_fit_max, 0.8, std::max(0.8, theta_native_mono - 0.015));

        // 2. Linear QR least-squares fit: rho(theta) ~= a1*t + a3*t^3 + a5*t^5 + a7*t^7 + a9*t^9.
        constexpr int kFitSamples = 256;
        Eigen::Matrix<double, Eigen::Dynamic, 5> A(kFitSamples, 5);
        Eigen::VectorXd b(kFitSamples);
        for (int i = 0; i < kFitSamples; ++i) {
            const double th = theta_fit_max * double(i + 1) / double(kFitSamples);
            const double t2 = th * th;
            const double t3 = th * t2;
            const double t5 = t3 * t2;
            const double t7 = t5 * t2;
            const double t9 = t7 * t2;
            A(i, 0) = th;
            A(i, 1) = t3;
            A(i, 2) = t5;
            A(i, 3) = t7;
            A(i, 4) = t9;
            b(i) = evalPolyFisheyeRho(k2_to_k7, th);
        }
        const Eigen::Matrix<double, 5, 1> coeffs = A.colPivHouseholderQr().solve(b);
        if (!coeffs.allFinite() || !(coeffs(0) > 0.5 && coeffs(0) < 2.0))
            return false;

        const double a1 = coeffs(0);
        const std::array<double, 4> k_fit = {
            coeffs(1) / a1,
            coeffs(2) / a1,
            coeffs(3) / a1,
            coeffs(4) / a1,
        };
        const double fx = a11 * a1;
        const double fy = a22 * a1;

        // 3. Find fitted polynomial monotonic limit (dr_fit/dtheta > 0.08) so BOTH native and fitted models
        //    are strictly injective over [0, theta_max], and cap BA permanently at the native limit.
        double theta_fit_mono = 0.0;
        for (int i = 1; i <= kScanSteps; ++i) {
            const double th = theta_native_mono * double(i) / double(kScanSteps);
            const double t2 = th * th;
            const double t4 = t2 * t2;
            const double t6 = t4 * t2;
            const double t8 = t4 * t4;
            const double dr = 1.0 + 3.0 * k_fit[0] * t2 + 5.0 * k_fit[1] * t4 +
                              7.0 * k_fit[2] * t6 + 9.0 * k_fit[3] * t8;
            const double r = th * (1.0 + k_fit[0] * t2 + k_fit[1] * t4 + k_fit[2] * t6 + k_fit[3] * t8);
            if (!std::isfinite(dr) || !std::isfinite(r) || dr <= 0.08 || r <= 0.0)
                break;
            theta_fit_mono = th;
        }
        const double safe_native_limit = std::min(theta_native_mono - 0.01, 2.05);
        const double safe_theta_max = std::min(safe_native_limit, theta_fit_mono - 0.01);
        if (!(safe_theta_max >= 0.8))
            return false;

        const double t2 = safe_theta_max * safe_theta_max;
        const double t4 = t2 * t2;
        const double t6 = t4 * t2;
        const double t8 = t4 * t4;
        const double r_at_theta_max =
            std::min(fx, fy) * safe_theta_max *
            (1.0 + k_fit[0] * t2 + k_fit[1] * t4 + k_fit[2] * t6 + k_fit[3] * t8);

        const int min_dim = std::min(width, height);
        const int max_dim = std::max(width, height);
        const bool is_rect_cropped = (double(max_dim) > 1.05 * double(min_dim)) &&
                                     (r_at_theta_max > 0.55 * double(min_dim));
        const double valid_r_px = is_rect_cropped
                                      ? std::min(0.965 * r_at_theta_max, 0.505 * double(max_dim))
                                      : (0.455 * double(min_dim));

        cam_out.width = width;
        cam_out.height = height;
        cam_out.fx = fx;
        cam_out.fy = fy;
        cam_out.cx = u0;
        cam_out.cy = v0;
        cam_out.k = k_fit;
        cam_out.theta_max = safe_theta_max;
        cam_out.native_theta_max = safe_native_limit;
        cam_out.cropped_rectangular_fisheye = is_rect_cropped;
        cam_out.circle_radius_fraction = valid_r_px / double(min_dim);

        // Verify rig::unproject injectivity on center and valid cardinal points.
        const rig::LensCalibration rcal = cam_out.toRigLensCalibration();
        if (!rig::unproject(rcal, Eigen::Vector2d(u0, v0)).has_value())
            return false;
        const std::array<Eigen::Vector2d, 4> probes = {
            Eigen::Vector2d(std::clamp(u0 + 0.85 * valid_r_px, 1.0, double(width - 2)), v0),
            Eigen::Vector2d(std::clamp(u0 - 0.85 * valid_r_px, 1.0, double(width - 2)), v0),
            Eigen::Vector2d(u0, std::clamp(v0 + 0.85 * std::min(valid_r_px, 0.45 * double(height)), 1.0, double(height - 2))),
            Eigen::Vector2d(u0, std::clamp(v0 - 0.85 * std::min(valid_r_px, 0.45 * double(height)), 1.0, double(height - 2))),
        };
        for (const auto& p : probes) {
            if (!rig::unproject(rcal, p).has_value())
                return false;
        }

        // 4. Measure full 2D pixel reprojection error (including A12 skew AND p1/p2 tangential terms)
        //    over usable in-image coverage, and enforce explicit fit accuracy bounds.
        double sq_err_sum = 0.0;
        double max_err = 0.0;
        size_t err_cnt = 0;
        constexpr int kThetaGrid = 64;
        constexpr int kPhiGrid = 48;
        for (int it = 1; it <= kThetaGrid; ++it) {
            const double th = safe_theta_max * double(it) / double(kThetaGrid);
            const double rho_nat = evalPolyFisheyeRho(k2_to_k7, th);
            const double tt2 = th * th;
            const double tt4 = tt2 * tt2;
            const double tt6 = tt4 * tt2;
            const double tt8 = tt4 * tt4;
            const double td_fit = th * (1.0 + k_fit[0] * tt2 + k_fit[1] * tt4 + k_fit[2] * tt6 + k_fit[3] * tt8);
            for (int ip = 0; ip < kPhiGrid; ++ip) {
                const double phi = (2.0 * std::numbers::pi * double(ip)) / double(kPhiGrid);
                const double cphi = std::cos(phi);
                const double sphi = std::sin(phi);
                const double xr = rho_nat * cphi;
                const double yr = rho_nat * sphi;
                const double r2 = xr * xr + yr * yr;
                const double xd_nat = xr + 2.0 * p1 * xr * yr + p2 * (r2 + 2.0 * xr * xr);
                const double yd_nat = yr + p1 * (r2 + 2.0 * yr * yr) + 2.0 * p2 * xr * yr;
                const double u_nat = a11 * xd_nat + a12 * yd_nat + u0;
                const double v_nat = a22 * yd_nat + v0;
                if (u_nat < 0.0 || u_nat >= double(width) || v_nat < 0.0 || v_nat >= double(height))
                    continue;
                if (std::hypot(u_nat - u0, v_nat - v0) > valid_r_px)
                    continue;
                const double u_cv = fx * td_fit * cphi + u0;
                const double v_cv = fy * td_fit * sphi + v0;
                const double e = std::hypot(u_cv - u_nat, v_cv - v_nat);
                if (!std::isfinite(e))
                    return false;
                sq_err_sum += e * e;
                max_err = std::max(max_err, e);
                ++err_cnt;
            }
        }
        if (err_cnt < 64)
            return false;
        cam_out.poly_fit_rms_px = std::sqrt(sq_err_sum / double(err_cnt));
        cam_out.poly_fit_max_px = max_err;
        constexpr double kMaxAllowedRmsPx = 0.50;
        constexpr double kMaxAllowedMaxPx = 2.00;
        if (!std::isfinite(cam_out.poly_fit_rms_px) || !std::isfinite(cam_out.poly_fit_max_px) ||
            cam_out.poly_fit_rms_px > kMaxAllowedRmsPx || cam_out.poly_fit_max_px > kMaxAllowedMaxPx) {
            return false;
        }
        return true;
    }

    ShareInfoBagTelemetry readShareInfoBag(
        const std::filesystem::path& info_bag_path,
        const std::string& lidar_model_hint,
        const std::string& project_name_hint,
        const std::stop_token stop) {
        ShareInfoBagTelemetry out;
        out.telemetry.lidar_model = lidar_model_hint;
        out.telemetry.project_name = project_name_hint;
        if (info_bag_path.empty() || !isRosbagFile(info_bag_path))
            return out;

        const RosbagSummary summary = readRosbagSummary(info_bag_path);
        const auto cid_sync = summary.findConnectionByTopic("/ssync/sync_time");
        const auto cid_base = summary.findConnectionByTopic("/livox/base_info");
        const auto cid_sys = summary.findConnectionByTopic("/app_osd/sys_info");
        const auto cid_shot = summary.findConnectionByTopic("/camera_agent/shot_trigger");

        std::vector<uint32_t> wanted;
        if (cid_sync)
            wanted.push_back(*cid_sync);
        if (cid_base)
            wanted.push_back(*cid_base);
        if (cid_sys)
            wanted.push_back(*cid_sys);
        if (cid_shot)
            wanted.push_back(*cid_shot);
        if (wanted.empty())
            return out;

        size_t lidar_diag_or_hms_samples = 0;
        size_t dropped_pps_anchors = 0;

        streamRosbagMessages(
            info_bag_path, summary, wanted,
            [&](const RosbagMessageView& msg) -> bool {
                if (stop.stop_requested())
                    return false;
                Ros1Cursor cur{msg.data, 0};

                if (cid_sync && msg.conn_id == *cid_sync) {
                    ++out.sync_time_messages;
                    uint16_t cmd = 0, type = 0;
                    uint64_t sync_ns = 0, rtk_ns = 0, pps_ns = 0;
                    if (cur.readHeader() && cur.readLe(cmd) && cur.readLe(type) &&
                        cur.readTimeNs(sync_ns) && cur.skipString() &&
                        cur.readTimeNs(rtk_ns) && cur.skipString() &&
                        cur.readTimeNs(pps_ns) && cur.skipString()) {
                        (void)cmd;
                        (void)type;
                        (void)rtk_ns;
                        int64_t off_cur = 0;
                        if (sync_ns > 0 && pps_ns > 0 && checkedSubNs(pps_ns, sync_ns, off_cur)) {
                            bool accept = true;
                            if (!out.pps_anchors.empty()) {
                                const auto& prev = out.pps_anchors.back();
                                int64_t off_prev = 0;
                                int64_t off_delta = 0;
                                if (sync_ns <= prev.sensor_ns || pps_ns <= prev.host_ns ||
                                    !checkedSubNs(prev.host_ns, prev.sensor_ns, off_prev) ||
                                    !checkedDiffI64(off_cur, off_prev, off_delta)) {
                                    accept = false;
                                } else {
                                    const uint64_t dt_sensor = sync_ns - prev.sensor_ns;
                                    // Reject clock steps (> 1 s) and implausible clock-rate drift (> 1% + 50 ms jitter).
                                    const uint64_t max_drift = std::min<uint64_t>(
                                        1'000'000'000ULL, dt_sensor / 100ULL + 50'000'000ULL);
                                    const uint64_t abs_delta = off_delta >= 0
                                                                   ? static_cast<uint64_t>(off_delta)
                                                                   : static_cast<uint64_t>(-(off_delta + 1)) + 1ULL;
                                    if (abs_delta > max_drift)
                                        accept = false;
                                }
                            }
                            if (accept)
                                out.pps_anchors.push_back({sync_ns, pps_ns});
                            else
                                ++dropped_pps_anchors;
                        }
                    }
                } else if (cid_base && msg.conn_id == *cid_base) {
                    ++out.lidar_base_info_messages;
                    int16_t work_state = 0;
                    int16_t core_temp_raw = 0;
                    int64_t last_sync_time = 0;
                    int64_t local_time_now = 0;
                    int64_t time_offset = 0;
                    int16_t time_sync_type = 0;
                    uint16_t diag_status = 0;
                    std::array<uint32_t, 8> hms{};
                    bool ok = cur.readHeader() && cur.readLe(work_state) && cur.readLe(core_temp_raw) &&
                              cur.readLe(last_sync_time) && cur.readLe(local_time_now) &&
                              cur.readLe(time_offset) && cur.readLe(time_sync_type) && cur.readLe(diag_status);
                    for (size_t i = 0; ok && i < 8; ++i)
                        ok = cur.readLe(hms[i]);
                    if (ok) {
                        (void)work_state;
                        (void)last_sync_time;
                        (void)local_time_now;
                        (void)time_offset;
                        out.telemetry.available = true;
                        ++out.telemetry.message_count;
                        out.telemetry.lidar_time_sync_seen = true;
                        if (time_sync_type == 0) {
                            out.telemetry.lidar_time_sync_all_ok = false;
                            ++out.telemetry.lidar_time_sync_false_count;
                        }
                        const double temp_c = std::abs(int(core_temp_raw)) > 200
                                                  ? (double(core_temp_raw) * 0.01)
                                                  : double(core_temp_raw);
                        if (std::isfinite(temp_c) && temp_c >= -40.0 && temp_c <= 125.0) {
                            if (!out.telemetry.has_lidar_temp) {
                                out.telemetry.lidar_temp_min_c = temp_c;
                                out.telemetry.lidar_temp_max_c = temp_c;
                                out.telemetry.has_lidar_temp = true;
                            } else {
                                out.telemetry.lidar_temp_min_c = std::min(out.telemetry.lidar_temp_min_c, temp_c);
                                out.telemetry.lidar_temp_max_c = std::max(out.telemetry.lidar_temp_max_c, temp_c);
                            }
                        }
                        bool sample_has_fault = (diag_status != 0);
                        for (const uint32_t code : hms) {
                            if (code != 0) {
                                sample_has_fault = true;
                                break;
                            }
                        }
                        if (sample_has_fault)
                            ++lidar_diag_or_hms_samples;
                    }
                } else if (cid_sys && msg.conn_id == *cid_sys) {
                    ++out.sys_info_messages;
                    out.telemetry.available = true;
                    ++out.telemetry.message_count;
                } else if (cid_shot && msg.conn_id == *cid_shot) {
                    ++out.shot_trigger_messages;
                }
                return !stop.stop_requested();
            },
            stop);

        if (out.telemetry.lidar_time_sync_seen && !out.telemetry.lidar_time_sync_all_ok) {
            out.telemetry.warnings.push_back(
                "LiDAR hardware time_sync reported unlocked on " +
                std::to_string(out.telemetry.lidar_time_sync_false_count) +
                " /livox/base_info sample(s); LiDAR-IMU-camera timestamp alignment may be degraded.");
        }
        if (lidar_diag_or_hms_samples > 0) {
            out.telemetry.warnings.push_back(
                "LiDAR reported non-zero diagnostic/HMS status on " +
                std::to_string(lidar_diag_or_hms_samples) + " sample(s).");
        }
        if (dropped_pps_anchors > 0) {
            LOG_WARN("SHARE info bag: rejected {} non-monotonic or implausible-drift PPS sync anchors",
                     dropped_pps_anchors);
        }
        return out;
    }

    // --- Detection & Loading ---

    bool isTersusMvpS1Capture(const std::filesystem::path& path) noexcept {
        const auto resolved = resolvePaths(path);
        if (!resolved.has_value())
            return false;
        return resolved->mcap_verified || isMcapFile(resolved->mcap_path);
    }

    bool isShareC1Capture(const std::filesystem::path& path) noexcept {
        const auto resolved = resolveSharePaths(path);
        if (!resolved.has_value())
            return false;
        return resolved->bag_verified || resolved->ambiguous_main_bags > 1;
    }

    bool isLidarRigCapture(const std::filesystem::path& path) noexcept {
        return isTersusMvpS1Capture(path) || isShareC1Capture(path);
    }

    TersusMvpS1Capture loadTersusMvpS1Capture(const std::filesystem::path& path) {
        const auto resolved = resolvePaths(path);
        if (!resolved)
            throw std::invalid_argument("Not a Tersus MVP-S1 capture (missing data_raw.mcap or info/calibration.json)");

        TersusMvpS1Capture cap;
        cap.vendor = LidarRigVendor::TersusMvpS1;
        cap.container_kind = LidarContainerKind::Mcap;
        cap.root_dir = resolved->root_dir;
        cap.mcap_path = resolved->mcap_path;
        cap.calibration_path = resolved->calibration_path;
        cap.device_info_path = resolved->device_info_path;

        {
            std::error_code ec;
            const auto meta_p = cap.root_dir / "metadata.yaml";
            if (lfs::core::native_fs::is_regular_file(meta_p, ec))
                cap.metadata_yaml_path = meta_p;
            const auto las_p = cap.root_dir / "colorized-realtime.las";
            const auto pcd_p = cap.root_dir / "Preview.pcd";
            if (lfs::core::native_fs::is_regular_file(las_p, ec) &&
                lfs::core::native_fs::file_size(las_p, ec) >= 227) {
                cap.preview_cloud_path = las_p;
            } else if (lfs::core::native_fs::is_regular_file(pcd_p, ec)) {
                cap.preview_cloud_path = pcd_p;
            }
            const auto jpg_p = cap.root_dir / "Preview.jpg";
            if (lfs::core::native_fs::is_regular_file(jpg_p, ec))
                cap.preview_image_path = jpg_p;
            const auto odom_p = cap.root_dir / "odom-realtime.csv";
            if (lfs::core::native_fs::is_regular_file(odom_p, ec))
                cap.odometry_path = odom_p;
        }

        if (!cap.device_info_path.empty()) {
            std::ifstream dev_in(lfs::core::native_fs::native_path(cap.device_info_path), std::ios::binary);
            if (dev_in) {
                const auto dj = nlohmann::json::parse(dev_in, nullptr, false);
                if (!dj.is_discarded() && dj.is_object()) {
                    auto readStr = [](const nlohmann::json& obj, const char* key) -> std::string {
                        const auto it = obj.find(key);
                        return (it != obj.end() && it->is_string()) ? it->get<std::string>() : std::string{};
                    };
                    if (const std::string m = readStr(dj, "model"); !m.empty())
                        cap.model = m;
                    cap.serial_number = readStr(dj, "SN");
                    if (const auto vit = dj.find("versions"); vit != dj.end() && vit->is_object())
                        cap.firmware = readStr(*vit, "firmware");
                }
            }
        }

        std::ifstream cal_in(lfs::core::native_fs::native_path(cap.calibration_path), std::ios::binary);
        if (!cal_in)
            throw std::runtime_error("Cannot open Tersus calibration.json: " + core::path_to_utf8(cap.calibration_path));

        nlohmann::json cj;
        try {
            cj = nlohmann::json::parse(cal_in);
        } catch (const std::exception& err) {
            throw std::runtime_error("Failed to parse Tersus calibration file " +
                                     core::path_to_utf8(cap.calibration_path) + ": " + err.what());
        }
        cap.calibration_time = cj.value("calibration_time", std::string{});

        if (cj.contains("imu") && cj.at("imu").is_array() && !cj.at("imu").empty()) {
            const auto& imu0 = cj.at("imu").at(0);
            if (imu0.contains("is_calibrated")) {
                if (imu0.at("is_calibrated").is_boolean())
                    cap.imu_calibrated = imu0.at("is_calibrated").get<bool>();
                else if (imu0.at("is_calibrated").is_number())
                    cap.imu_calibrated = imu0.at("is_calibrated").get<int>() != 0;
            }
            if (imu0.contains("lidar_to_imu_transform")) {
                const auto& xform = imu0.at("lidar_to_imu_transform");
                cap.R_imu_lidar = readMat3(xform.at("rotation"));
                cap.t_imu_lidar = readVec3(xform.at("position"));
            }
            if (imu0.contains("gnss_to_imu_transform") && imu0.at("gnss_to_imu_transform").is_object() &&
                imu0.at("gnss_to_imu_transform").contains("position")) {
                cap.t_imu_gnss = readVec3(imu0.at("gnss_to_imu_transform").at("position"));
                cap.has_gnss_lever_arm = true;
            }
        }
        if (!cap.has_gnss_lever_arm) {
            for (const char* key : {"gnss", "rtk"}) {
                if (!cj.contains(key) || !cj.at(key).is_object())
                    continue;
                const auto& gj = cj.at(key);
                if (gj.contains("lever_arm_imu") && gj.at("lever_arm_imu").is_array() &&
                    gj.at("lever_arm_imu").size() == 3) {
                    cap.t_imu_gnss = readVec3(gj.at("lever_arm_imu"));
                    cap.has_gnss_lever_arm = true;
                    break;
                }
                if (gj.contains("transform_from_imu") && gj.at("transform_from_imu").is_object() &&
                    gj.at("transform_from_imu").contains("position")) {
                    cap.t_imu_gnss = readVec3(gj.at("transform_from_imu").at("position"));
                    cap.has_gnss_lever_arm = true;
                    break;
                }
                if (gj.contains("transform_from_lidar") && gj.at("transform_from_lidar").is_object() &&
                    gj.at("transform_from_lidar").contains("position")) {
                    const Eigen::Vector3d t_lidar_gnss = readVec3(gj.at("transform_from_lidar").at("position"));
                    cap.t_imu_gnss = cap.R_imu_lidar * t_lidar_gnss + cap.t_imu_lidar;
                    cap.has_gnss_lever_arm = true;
                    break;
                }
            }
        }

        const Eigen::Matrix3d R_lidar_imu = cap.R_imu_lidar.transpose();
        const Eigen::Vector3d t_lidar_imu = -(R_lidar_imu * cap.t_imu_lidar);

        if (!cj.contains("cameras") || !cj.at("cameras").is_array() || cj.at("cameras").empty())
            throw std::runtime_error("Tersus calibration.json contains no cameras: " +
                                     core::path_to_utf8(cap.calibration_path));

        for (const auto& cam_j : cj.at("cameras")) {
            TersusCameraCalibration cam;
            cam.name = cam_j.value("name", std::string{"cam"});
            cam.topic = "/camera/" + cam.name + "/jpeg";
            cam.provenance = "tersus_factory_calibration";
            cam.width = cam_j.at("width").get<int>();
            cam.height = cam_j.at("height").get<int>();
            const auto& intr = cam_j.at("intrinsic");
            cam.fx = intr.at("fl_x").get<double>();
            cam.fy = intr.at("fl_y").get<double>();
            cam.cx = intr.at("cx").get<double>();
            cam.cy = intr.at("cy").get<double>();
            if (cam.width <= 0 || cam.height <= 0 || cam.fx <= 0.0 || cam.fy <= 0.0) {
                throw std::runtime_error("Invalid camera intrinsics in " + core::path_to_utf8(cap.calibration_path));
            }
            if (cam_j.contains("distortion") && cam_j.at("distortion").contains("params")) {
                const auto& dp = cam_j.at("distortion").at("params");
                cam.k = {
                    dp.value("k1", 0.0),
                    dp.value("k2", 0.0),
                    dp.value("k3", 0.0),
                    dp.value("k4", 0.0),
                };
            }
            cam.theta_max = computeFisheyeThetaMax(cam.k, std::min(cam.fx, cam.fy), std::min(cam.width, cam.height));
            cam.native_theta_max = 1.95;
            const auto& xform = cam_j.at("transform_from_lidar");
            cam.R_cam_lidar = readMat3(xform.at("rotation"));
            cam.t_cam_lidar = readVec3(xform.at("position"));

            // p_cam = R_cam_lidar * (R_lidar_imu * p_imu + t_lidar_imu) + t_cam_lidar
            cam.R_cam_imu = engine::orthonormalizeSO3(cam.R_cam_lidar * R_lidar_imu);
            cam.t_cam_imu = cam.R_cam_lidar * t_lidar_imu + cam.t_cam_lidar;
            cap.cameras.push_back(std::move(cam));
        }

        // Canonical [left, right] ordering when both names exist.
        std::stable_sort(cap.cameras.begin(), cap.cameras.end(), [](const auto& a, const auto& b) {
            auto rank = [](const std::string& n) { return n == "left" ? 0 : (n == "right" ? 1 : 2); };
            return rank(a.name) < rank(b.name);
        });
        return cap;
    }

    TersusMvpS1Capture loadShareC1Capture(const std::filesystem::path& path) {
        const auto resolved = resolveSharePaths(path);
        if (!resolved)
            throw std::invalid_argument("Not a SHARE C1 capture (missing all_*.bag or info/calibration.yaml)");
        if (resolved->ambiguous_main_bags > 1) {
            throw std::runtime_error("Multiple main SHARE C1 .bag recordings (" +
                                     std::to_string(resolved->ambiguous_main_bags) +
                                     ") found in " + core::path_to_utf8(resolved->root_dir) +
                                     "; open a specific .bag file directly");
        }

        TersusMvpS1Capture cap;
        cap.vendor = LidarRigVendor::ShareC1;
        cap.container_kind = LidarContainerKind::Ros1Bag;
        cap.root_dir = resolved->root_dir;
        cap.mcap_path = resolved->main_bag_path;
        cap.info_bag_path = resolved->info_bag_path;
        cap.calibration_path = resolved->calibration_path;
        cap.device_info_path = resolved->project_info_path;
        cap.model = "SHARE C1";
        cap.imu_topic = "/livox/imu";
        cap.lidar_topic = "/livox/lidar";
        cap.rtk_nmea_topic.clear();
        cap.rtk_time_topic.clear();
        cap.system_info_topic = "/livox/base_info";

        // Optional sidecar artifacts (preview point cloud directory/file, preview image, frame_pose.txt).
        {
            std::error_code ec;
            const auto pcd_dir = cap.root_dir / "pointcloud.pcd";
            if (lfs::core::native_fs::is_directory(pcd_dir, ec) ||
                lfs::core::native_fs::is_regular_file(pcd_dir, ec)) {
                cap.preview_cloud_path = pcd_dir;
            }
            const auto prev_img = cap.root_dir / "preview_image.jpg";
            if (lfs::core::native_fs::is_regular_file(prev_img, ec))
                cap.preview_image_path = prev_img;
            const auto odom_p = cap.root_dir / "frame_pose.txt";
            if (lfs::core::native_fs::is_regular_file(odom_p, ec))
                cap.odometry_path = odom_p;
        }

        // Parse optional project_info.json metadata (type-safe against numeric/null vendor fields).
        if (!cap.device_info_path.empty()) {
            std::ifstream pinfo_in(lfs::core::native_fs::native_path(cap.device_info_path), std::ios::binary);
            if (pinfo_in) {
                const auto pj = nlohmann::json::parse(pinfo_in, nullptr, false);
                if (!pj.is_discarded() && pj.is_object()) {
                    auto readStr = [](const nlohmann::json& obj, const char* key) -> std::string {
                        const auto it = obj.find(key);
                        if (it == obj.end())
                            return {};
                        if (it->is_string())
                            return it->get<std::string>();
                        if (it->is_number_unsigned())
                            return std::to_string(it->get<uint64_t>());
                        if (it->is_number_integer())
                            return std::to_string(it->get<int64_t>());
                        return {};
                    };
                    if (const std::string dm = readStr(pj, "device_model"); !dm.empty())
                        cap.model = dm;
                    cap.serial_number = readStr(pj, "device_sn");
                    cap.lidar_model = readStr(pj, "lidar_model");
                    cap.project_name = readStr(pj, "project_name");
                    if (const auto hr = pj.find("human-readable"); hr != pj.end() && hr->is_object())
                        cap.create_time = readStr(*hr, "create_time");
                    if (cap.create_time.empty())
                        cap.create_time = readStr(pj, "create_time");
                    const std::string fw_app = readStr(pj, "rk_app_ver");
                    const std::string fw_sys = readStr(pj, "rk_sys_ver");
                    const std::string fw_main = readStr(pj, "app_ver");
                    if (!fw_app.empty())
                        cap.firmware = fw_app;
                    else if (!fw_sys.empty())
                        cap.firmware = fw_sys;
                    else if (!fw_main.empty())
                        cap.firmware = fw_main;
                }
            }
        }

        // Parse OpenCV YAML info/calibration.yaml.
        const OpenCvYamlDoc ydoc = parseOpenCvYaml(cap.calibration_path);

        const bool has_imu_t = ydoc.arrays.contains("LIDAR_IMU_T");
        const bool has_imu_r = ydoc.arrays.contains("LIDAR_IMU_R.data");
        if (has_imu_t != has_imu_r) {
            throw std::runtime_error("Incomplete LiDAR-IMU extrinsics (both LIDAR_IMU_T and LIDAR_IMU_R are required) in " +
                                     core::path_to_utf8(cap.calibration_path));
        }
        if (has_imu_t && has_imu_r) {
            const auto& t = ydoc.requireArray("LIDAR_IMU_T", 3);
            cap.t_imu_lidar = Eigen::Vector3d(t[0], t[1], t[2]);
            cap.R_imu_lidar = parseOpenCvMatrix3x3(ydoc, "LIDAR_IMU_R");
            cap.imu_calibrated = true;
        }
        if (ydoc.arrays.contains("RTK_offset")) {
            const auto& rtk = ydoc.requireArray("RTK_offset", 3);
            cap.rtk_offset_raw = Eigen::Vector3d(rtk[0], rtk[1], rtk[2]);
        }
        if (ydoc.arrays.contains("LIDAR_BASE_offset")) {
            const auto& base = ydoc.requireArray("LIDAR_BASE_offset", 3);
            cap.lidar_base_offset_raw = Eigen::Vector3d(base[0], base[1], base[2]);
        }
        if (ydoc.scalars.contains("IMU_time_offset")) {
            const double off_s = ydoc.requireDouble("IMU_time_offset");
            if (!std::isfinite(off_s) || std::abs(off_s) > 0.25) {
                throw std::runtime_error("Implausible IMU_time_offset (" + std::to_string(off_s) +
                                         " s) in " + core::path_to_utf8(cap.calibration_path));
            }
            cap.imu_time_offset_ns = static_cast<int64_t>(std::llround(off_s * 1e9));
        }

        const Eigen::Matrix3d R_lidar_imu = cap.R_imu_lidar.transpose();
        const Eigen::Vector3d t_lidar_imu = -(R_lidar_imu * cap.t_imu_lidar);

        struct ShareLensSpec {
            const char* intr_key;
            const char* ext_key;
            const char* default_name;
            const char* default_topic;
        };
        constexpr std::array<ShareLensSpec, 2> kSpecs = {{
            {"intrinsic.fisheye_left", "extrinsic.lidar_leftcamera", "left", "/camera_agent/img_left/compressed"},
            {"intrinsic.fisheye_right", "extrinsic.lidar_rightcamera", "right", "/camera_agent/img_right/compressed"},
        }};

        for (const auto& sp : kSpecs) {
            const std::string pfx = sp.intr_key;
            if (!ydoc.scalars.contains(pfx + ".image_width"))
                continue;
            const std::string model_type = ydoc.getString(pfx + ".model_type");
            if (!model_type.empty() && toLowerAscii(model_type) != "polyfisheye") {
                throw std::runtime_error("Unsupported SHARE camera model_type '" + model_type + "' at " + pfx);
            }
            const int w = ydoc.requireInt(pfx + ".image_width");
            const int h = ydoc.requireInt(pfx + ".image_height");
            const std::string pp = pfx + ".projection_parameters";
            const std::array<double, 6> k2_to_k7 = {
                ydoc.requireDouble(pp + ".k2"),
                ydoc.requireDouble(pp + ".k3"),
                ydoc.requireDouble(pp + ".k4"),
                ydoc.requireDouble(pp + ".k5"),
                ydoc.requireDouble(pp + ".k6"),
                ydoc.requireDouble(pp + ".k7"),
            };
            const double p1 = ydoc.optionalDouble(pp + ".p1", 0.0);
            const double p2 = ydoc.optionalDouble(pp + ".p2", 0.0);
            if (std::abs(p1) > 1e-4 || std::abs(p2) > 1e-4) {
                LOG_WARN("SHARE calibration '{}' has non-zero tangential terms (p1={}, p2={}); validating fit residual",
                         pfx, p1, p2);
            }
            const double a11 = ydoc.requireDouble(pp + ".A11");
            const double a12 = ydoc.optionalDouble(pp + ".A12", 0.0);
            const double a22 = ydoc.requireDouble(pp + ".A22");
            const double u0 = ydoc.requireDouble(pp + ".u0");
            const double v0 = ydoc.requireDouble(pp + ".v0");
            const double max_inc = ydoc.optionalDouble(pp + ".maxIncidentAngle", 120.0);

            TersusCameraCalibration cam;
            cam.name = ydoc.getString(pfx + ".camera_name");
            if (cam.name.empty())
                cam.name = sp.default_name;
            cam.topic = sp.default_topic;
            cam.provenance = "share_c1_factory_calibration";
            if (!fitPolyFisheyeToOpenCvFisheye(k2_to_k7, a11, a12, a22, u0, v0, w, h, max_inc, cam, p1, p2)) {
                throw std::runtime_error("Failed converting POLYFISHEYE calibration for '" + pfx +
                                         "' in " + core::path_to_utf8(cap.calibration_path));
            }

            parseOpenCvTransform4x4(ydoc, sp.ext_key, cam.R_cam_lidar, cam.t_cam_lidar);
            // p_cam = R_cam_lidar * (R_lidar_imu * p_imu + t_lidar_imu) + t_cam_lidar
            cam.R_cam_imu = engine::orthonormalizeSO3(cam.R_cam_lidar * R_lidar_imu);
            cam.t_cam_imu = cam.R_cam_lidar * t_lidar_imu + cam.t_cam_lidar;

            LOG_DEBUG("SHARE C1 {} lens: {}x{}, fx={:.2f} fy={:.2f} c=({:.2f},{:.2f}), theta_max={:.2f}deg, "
                      "valid_r={:.1f}px (frac={:.3f}), poly_fit rms={:.4f}px max={:.4f}px",
                      cam.name, cam.width, cam.height, cam.fx, cam.fy, cam.cx, cam.cy,
                      cam.theta_max * (180.0 / std::numbers::pi), cam.validCircleRadiusPx(),
                      cam.circle_radius_fraction, cam.poly_fit_rms_px, cam.poly_fit_max_px);
            cap.cameras.push_back(std::move(cam));
        }

        if (cap.cameras.empty()) {
            throw std::runtime_error("SHARE calibration.yaml contains no fisheye cameras: " +
                                     core::path_to_utf8(cap.calibration_path));
        }
        return cap;
    }

    TersusMvpS1Capture loadLidarRigCapture(const std::filesystem::path& path) {
        if (isTersusMvpS1Capture(path))
            return loadTersusMvpS1Capture(path);
        if (isShareC1Capture(path))
            return loadShareC1Capture(path);
        throw std::invalid_argument("Not a supported LiDAR rig capture (Tersus MVP-S1 or SHARE C1): " +
                                    core::path_to_utf8(path));
    }

    bool validateSharePpsOverlap(const std::vector<ClockAnchor>& anchors,
                                 const uint64_t rec_start_ns,
                                 const uint64_t rec_end_ns) noexcept {
        if (anchors.empty())
            return false;
        if (rec_start_ns == 0 || rec_end_ns == 0)
            return true;
        const uint64_t a0 = anchors.front().host_ns;
        const uint64_t a1 = anchors.back().host_ns;
        constexpr uint64_t kMarginNs = 30'000'000'000ULL;
        const uint64_t a1_plus = (a1 > std::numeric_limits<uint64_t>::max() - kMarginNs)
                                     ? std::numeric_limits<uint64_t>::max()
                                     : (a1 + kMarginNs);
        const uint64_t rec_end_plus = (rec_end_ns > std::numeric_limits<uint64_t>::max() - kMarginNs)
                                          ? std::numeric_limits<uint64_t>::max()
                                          : (rec_end_ns + kMarginNs);
        return (a1_plus >= rec_start_ns) && (rec_end_plus >= a0);
    }

    RecordingMetadata buildTersusMvpS1Metadata(const TersusMvpS1Capture& cap,
                                               const io::McapSummary& summary,
                                               const ResolvedLidarChannels& channels,
                                               const io::TersusOdometry& odom,
                                               const CameraVendor vendor,
                                               const std::stop_token stop) {
        using nlohmann::json;
        if (stop.stop_requested())
            throw std::runtime_error("Metadata inspection cancelled");
        const double duration = summary.durationSeconds();

        const bool has_imu = channels.imu.has_value() && (!channels.has_stats || channels.imu_count > 0);
        const bool has_lidar = channels.lidar.has_value() && (!channels.has_stats || channels.lidar_count > 0);
        const bool has_gnss = channels.rtk_nmea.has_value() && (!channels.has_stats || channels.rtk_nmea_count > 0);
        const bool has_system_info = channels.system_info.has_value() && (!channels.has_stats || channels.system_info_count > 0);

        size_t active_camera_streams = 0;
        uint64_t max_frames = 0;
        uint64_t min_active_frames = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < channels.cameras.size(); ++i) {
            if (channels.cameras[i].has_value() && (!channels.has_stats || channels.camera_counts[i] > 0)) {
                ++active_camera_streams;
                max_frames = std::max(max_frames, channels.camera_counts[i]);
                min_active_frames = std::min(min_active_frames, channels.camera_counts[i]);
            }
        }
        if (min_active_frames == std::numeric_limits<uint64_t>::max())
            min_active_frames = 0;

        const bool ready = has_lidar && has_imu;
        const bool has_visual = active_camera_streams > 0;

        RigSystemTelemetry sys_telemetry;
        if (has_system_info && !summary.chunks.empty() && channels.system_info &&
            *channels.system_info <= std::numeric_limits<uint16_t>::max()) {
            const uint16_t sys_ch = static_cast<uint16_t>(*channels.system_info);
            try {
                lidar::TersusSystemInfoParser sys_parser;
                uint64_t total_chunk_bytes = 0;
                bool all_uncompressed_indexed = true;
                for (const auto& ci : summary.chunks) {
                    total_chunk_bytes += ci.chunk_length;
                    if (!ci.compression.empty() || ci.message_index_offsets.empty())
                        all_uncompressed_indexed = false;
                }
                constexpr uint64_t kFullReadCapBytes = 32ULL * 1024ULL * 1024ULL;
                if (total_chunk_bytes <= kFullReadCapBytes) {
                    streamMcapMessages(
                        cap.mcap_path, summary, {sys_ch},
                        [&](const McapMessageView& msg) {
                            std::string text;
                            if (decodeRos1String(msg.data, text))
                                sys_parser.feedJson(text, msg.log_time_ns);
                            return !stop.stop_requested();
                        },
                        stop);
                } else if (all_uncompressed_indexed) {
                    const auto idx = buildMcapChannelIndex(cap.mcap_path, summary, sys_ch);
                    if (!idx.entries.empty()) {
                        McapRandomReader reader(cap.mcap_path, summary);
                        constexpr size_t kMaxSamples = 32;
                        const size_t n = idx.entries.size();
                        const size_t step = std::max<size_t>(1, n / kMaxSamples);
                        std::vector<uint8_t> payload;
                        auto sampleAt = [&](const size_t pos) {
                            uint64_t lt = idx.entries[pos].log_time_ns;
                            if (reader.readMessagePayload(idx.entries[pos], payload, &lt)) {
                                std::string text;
                                if (decodeRos1String(payload, text))
                                    sys_parser.feedJson(text, lt);
                            }
                        };
                        for (size_t pos = 0; pos < n && !stop.stop_requested(); pos += step)
                            sampleAt(pos);
                        if (!stop.stop_requested() && (n - 1) % step != 0)
                            sampleAt(n - 1);
                    }
                }
                sys_telemetry = sys_parser.summary();
            } catch (const std::exception& err) {
                LOG_WARN("Failed to sample Tersus /system_info telemetry: {}", err.what());
            }
        }

        const io::TersusMetadataYaml yaml_meta =
            !cap.metadata_yaml_path.empty() ? io::loadTersusMetadataYaml(cap.metadata_yaml_path) : io::TersusMetadataYaml{};
        json at_rest_json = json::array();
        for (const auto& [t0, t1] : odom.at_rest_spans)
            at_rest_json.push_back({t0, t1});
        json ctrl_pts_json = json::array();
        for (const auto& cp : odom.control_points) {
            ctrl_pts_json.push_back({
                {"ctrl_pt_idx", cp.ctrl_pt_idx},
                {"start_time_s", cp.start_time_s},
                {"end_time_s", cp.end_time_s},
                {"sample_count", cp.sample_count},
                {"pos_world", cp.pos_world},
                {"pos_dataset", cp.pos_dataset},
            });
        }

        RecordingMetadata meta;
        meta.source = cap.root_dir;
        auto& report = meta.report;
        report = {
            {"requested_vendor", cameraVendorName(vendor)},
            {"vendor", "tersus_mvp_s1"},
            {"container_kind", "mcap"},
            {"product", "Tersus " + cap.model + (cap.serial_number.empty() ? "" : (" (" + cap.serial_number + ")"))},
            {"device_model", cap.model},
            {"model", cap.model},
            {"serial_number", cap.serial_number},
            {"firmware", cap.firmware},
            {"calibration_time", cap.calibration_time},
            {"imu_calibrated", cap.imu_calibrated},
            {"capture_time", yaml_meta.start_time},
            {"rtk_fixed_ratio", yaml_meta.rtk_fixed_ratio},
            {"input_kind", "lidar_rig_mcap"},
            {"mcap_path", core::path_to_utf8(cap.mcap_path)},
            {"mcap_start_ns", summary.start_time_ns},
            {"calibration_path", core::path_to_utf8(cap.calibration_path)},
            {"preview_cloud_path", cap.preview_cloud_path.empty() ? std::string{} : core::path_to_utf8(cap.preview_cloud_path)},
            {"preview_image_path", cap.preview_image_path.empty() ? std::string{} : core::path_to_utf8(cap.preview_image_path)},
            {"odometry_path", cap.odometry_path.empty() ? std::string{} : core::path_to_utf8(cap.odometry_path)},
            {"path_length_m", odom.path_length_m},
            {"at_rest_spans", std::move(at_rest_json)},
            {"rtk_ppk_fixed_samples", odom.rtk_ppk_fixed_samples},
            {"control_point_count", odom.control_points.size()},
            {"control_points", std::move(ctrl_pts_json)},
            {"folder_bytes", computeFolderBytes(cap.root_dir)},
            {"has_lidar", has_lidar},
            {"has_imu", has_imu},
            {"has_gnss", has_gnss},
            {"has_system_info", has_system_info},
            {"active_camera_streams", active_camera_streams},
            {"lidar_scans", channels.lidar_count},
            {"imu_samples", channels.imu_count},
            {"rtk_nmea_messages", channels.rtk_nmea_count},
            {"rtk_time_messages", channels.rtk_time_count},
            {"system_info_messages", channels.system_info_count},
            {"system_info", lidar::systemTelemetryToJson(sys_telemetry)},
            {"warnings", sys_telemetry.warnings},
            {"duration_seconds", duration},
            {"video_tracks", json::array()},
            {"auxiliary_video_tracks", json::array()},
            {"lenses", json::array()},
            {"lens_calibration_profiles", json::array()},
            {"calibration_profiles", int(cap.cameras.size())},
            {"has_per_lens_calibration", true},
            {"lens_calibration_source", core::path_to_utf8(cap.calibration_path)},
            {"tracking_calibration_ready", ready},
            {"self_calibration_supported", false},
            {"rig_extrinsics_validated", ready && has_visual},
            {"status", ""},
        };

        for (size_t i = 0; i < cap.cameras.size(); ++i) {
            const auto& cam = cap.cameras[i];
            const uint64_t count = i < channels.camera_counts.size() ? channels.camera_counts[i] : 0;
            const std::string& topic = i < channels.camera_topics.size() ? channels.camera_topics[i] : cam.topic;
            const int fps_num = duration > 0.5 && count > 0 ? std::max(1, int(std::lround(double(count) / duration))) : 2;
            report["video_tracks"].push_back({
                {"stream_index", int(i)},
                {"name", cam.name},
                {"topic", topic},
                {"width", cam.width},
                {"height", cam.height},
                {"frame_count", count},
                {"has_masks", false},
                {"time_base", {1, 1000000000}},
                {"average_frame_rate", {fps_num, 1}},
                {"duration_seconds", duration},
            });
            report["lenses"].push_back({
                {"profile_id", "tersus:" + cam.name},
                {"profile_name", cam.name},
                {"source", core::path_to_utf8(cap.calibration_path)},
                {"stream_index", int(i)},
                {"role", i == 0 ? "master" : "slave"},
                {"model", "OPENCV_FISHEYE"},
                {"width", cam.width},
                {"height", cam.height},
                {"camera_matrix", {{cam.fx, 0.0, cam.cx}, {0.0, cam.fy, cam.cy}, {0.0, 0.0, 1.0}}},
                {"distortion_k1_k2_k3_k4", cam.k},
                {"circle_radius_fraction", cam.circle_radius_fraction},
                {"theta_max_rad", cam.theta_max},
                {"status", "Factory Tersus MVP-S1 calibration loaded"},
            });
        }
        report["frame_count"] = max_frames;
        if (ready && active_camera_streams >= 2) {
            report["status"] = "Tersus MVP-S1 LiDAR-Inertial-Visual capture ready (" +
                               std::to_string(channels.lidar_count) + " LiDAR scans, " +
                               std::to_string(channels.imu_count) + " IMU samples, " +
                               std::to_string(min_active_frames) + "/" + std::to_string(max_frames) +
                               " stereo fisheye frames).";
        } else if (ready && active_camera_streams == 1) {
            report["status"] = "Tersus MVP-S1 LiDAR-Inertial-Monocular capture ready (" +
                               std::to_string(channels.lidar_count) + " LiDAR scans, " +
                               std::to_string(channels.imu_count) + " IMU samples, " +
                               std::to_string(max_frames) + " fisheye frames).";
        } else if (ready) {
            report["status"] = "Tersus MVP-S1 LiDAR-Inertial capture ready (no active camera topics; " +
                               std::to_string(channels.lidar_count) + " LiDAR scans, " +
                               std::to_string(channels.imu_count) + " IMU samples).";
        } else {
            report["status"] = "Tersus MVP-S1 capture is missing required LiDAR or IMU topics.";
        }
        return meta;
    }

    RecordingMetadata readTersusMvpS1Metadata(const std::filesystem::path& path,
                                              const CameraVendor vendor,
                                              const std::stop_token stop) {
        if (stop.stop_requested())
            throw std::runtime_error("Metadata inspection cancelled");
        const auto cap = loadTersusMvpS1Capture(path);
        const auto summary = readMcapSummary(cap.mcap_path);
        const auto channels = resolveLidarRigChannels(cap, summary);
        const io::TersusOdometry odom =
            !cap.odometry_path.empty() ? io::loadTersusOdometry(cap.odometry_path, summary.start_time_ns)
                                       : io::TersusOdometry{};
        return buildTersusMvpS1Metadata(cap, summary, channels, odom, vendor, stop);
    }

    RecordingMetadata buildShareC1Metadata(const TersusMvpS1Capture& cap,
                                           const io::RosbagSummary& summary,
                                           const ResolvedLidarChannels& channels,
                                           const io::TersusOdometry& odom,
                                           const CameraVendor vendor,
                                           const std::stop_token stop) {
        using nlohmann::json;
        if (stop.stop_requested())
            throw std::runtime_error("Metadata inspection cancelled");

        const double duration = summary.durationSeconds();

        const bool has_imu = channels.imu.has_value() && (!channels.has_stats || channels.imu_count > 0);
        const bool has_lidar = channels.lidar.has_value() && (!channels.has_stats || channels.lidar_count > 0);

        size_t active_camera_streams = 0;
        uint64_t max_frames = 0;
        uint64_t min_active_frames = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < channels.cameras.size(); ++i) {
            if (channels.cameras[i].has_value() && (!channels.has_stats || channels.camera_counts[i] > 0)) {
                ++active_camera_streams;
                max_frames = std::max(max_frames, channels.camera_counts[i]);
                min_active_frames = std::min(min_active_frames, channels.camera_counts[i]);
            }
        }
        if (min_active_frames == std::numeric_limits<uint64_t>::max())
            min_active_frames = 0;

        const bool ready = has_lidar && has_imu && cap.imu_calibrated;
        const bool has_visual = active_camera_streams > 0;

        ShareInfoBagTelemetry info_tel;
        std::string clock_source = "imu_fallback";
        if (!cap.info_bag_path.empty()) {
            try {
                info_tel = readShareInfoBag(cap.info_bag_path, cap.lidar_model, cap.project_name, stop);
                if (!info_tel.pps_anchors.empty()) {
                    if (!validateSharePpsOverlap(info_tel.pps_anchors, summary.start_time_ns, summary.end_time_ns)) {
                        LOG_WARN("SHARE auxiliary info bag PPS anchors do not overlap main bag host range; ignoring PPS anchors");
                        info_tel.pps_anchors.clear();
                    } else {
                        clock_source = "pps_sync";
                    }
                }
            } catch (const std::exception& err) {
                LOG_WARN("Failed to read SHARE auxiliary info bag '{}': {}",
                         core::path_to_utf8(cap.info_bag_path), err.what());
            }
        }

        double clipped_path_len = 0.0;
        if (!odom.samples.empty()) {
            bool has_prev = false;
            double prev_t = 0.0;
            std::array<double, 3> prev_p{0.0, 0.0, 0.0};
            for (const auto& s : odom.samples) {
                if (s.time_s < -0.05 || s.time_s > duration + 0.05)
                    continue;
                const double clamped_t = std::clamp(s.time_s, 0.0, duration);
                if (has_prev) {
                    const double dt = clamped_t - prev_t;
                    if (dt > 0.0 && dt <= 1.5) {
                        const double dx = s.pos_world[0] - prev_p[0];
                        const double dy = s.pos_world[1] - prev_p[1];
                        const double dz = s.pos_world[2] - prev_p[2];
                        clipped_path_len += std::sqrt(dx * dx + dy * dy + dz * dz);
                    }
                }
                prev_t = clamped_t;
                prev_p = s.pos_world;
                has_prev = true;
            }
        }

        json at_rest_json = json::array();
        for (const auto& [t0, t1] : odom.at_rest_spans) {
            const double c0 = std::clamp(t0, 0.0, duration);
            const double c1 = std::clamp(t1, 0.0, duration);
            if (c1 - c0 >= 2.0)
                at_rest_json.push_back({c0, c1});
        }

        const std::string display_product =
            (startsWithIgnoreCase(cap.model, "share") ? cap.model : ("SHARE " + cap.model)) +
            (cap.serial_number.empty() ? "" : (" (" + cap.serial_number + ")"));

        RecordingMetadata meta;
        meta.source = cap.root_dir;
        auto& report = meta.report;
        report = {
            {"requested_vendor", cameraVendorName(vendor)},
            {"vendor", "share_c1"},
            {"container_kind", "ros1_bag"},
            {"clock_source", clock_source},
            {"product", display_product},
            {"device_model", cap.model},
            {"model", cap.model},
            {"serial_number", cap.serial_number},
            {"firmware", cap.firmware},
            {"lidar_model", cap.lidar_model},
            {"project_name", cap.project_name},
            {"calibration_time", cap.calibration_time},
            {"imu_calibrated", cap.imu_calibrated},
            {"imu_time_offset_ms", double(cap.imu_time_offset_ns) * 1e-6},
            {"pps_anchor_count", info_tel.pps_anchors.size()},
            {"capture_time", cap.create_time},
            {"rtk_fixed_ratio", ""},
            {"input_kind", "lidar_rig_mcap"},
            {"mcap_path", core::path_to_utf8(cap.mcap_path)},
            {"info_bag_path", cap.info_bag_path.empty() ? std::string{} : core::path_to_utf8(cap.info_bag_path)},
            {"mcap_start_ns", summary.start_time_ns},
            {"calibration_path", core::path_to_utf8(cap.calibration_path)},
            {"preview_cloud_path", cap.preview_cloud_path.empty() ? std::string{} : core::path_to_utf8(cap.preview_cloud_path)},
            {"preview_image_path", cap.preview_image_path.empty() ? std::string{} : core::path_to_utf8(cap.preview_image_path)},
            {"odometry_path", cap.odometry_path.empty() ? std::string{} : core::path_to_utf8(cap.odometry_path)},
            {"path_length_m", clipped_path_len},
            {"at_rest_spans", std::move(at_rest_json)},
            {"rtk_ppk_fixed_samples", size_t{0}},
            {"control_point_count", size_t{0}},
            {"control_points", json::array()},
            {"folder_bytes", computeFolderBytes(cap.root_dir)},
            {"has_lidar", has_lidar},
            {"has_imu", has_imu},
            {"has_gnss", false},
            {"has_system_info", info_tel.telemetry.available},
            {"active_camera_streams", active_camera_streams},
            {"lidar_scans", channels.lidar_count},
            {"imu_samples", channels.imu_count},
            {"rtk_nmea_messages", uint64_t{0}},
            {"rtk_time_messages", uint64_t{0}},
            {"system_info_messages", info_tel.telemetry.message_count},
            {"system_info", lidar::systemTelemetryToJson(info_tel.telemetry)},
            {"warnings", info_tel.telemetry.warnings},
            {"duration_seconds", duration},
            {"video_tracks", json::array()},
            {"auxiliary_video_tracks", json::array()},
            {"lenses", json::array()},
            {"lens_calibration_profiles", json::array()},
            {"calibration_profiles", int(cap.cameras.size())},
            {"has_per_lens_calibration", true},
            {"lens_calibration_source", core::path_to_utf8(cap.calibration_path)},
            {"tracking_calibration_ready", ready},
            {"self_calibration_supported", false},
            {"rig_extrinsics_validated", ready && has_visual},
            {"status", ""},
        };

        for (size_t i = 0; i < cap.cameras.size(); ++i) {
            const auto& cam = cap.cameras[i];
            const uint64_t count = i < channels.camera_counts.size() ? channels.camera_counts[i] : 0;
            const std::string& topic = i < channels.camera_topics.size() ? channels.camera_topics[i] : cam.topic;
            const int fps_num = duration > 0.5 && count > 0 ? std::max(1, int(std::lround(double(count) / duration))) : 2;
            report["video_tracks"].push_back({
                {"stream_index", int(i)},
                {"name", cam.name},
                {"topic", topic},
                {"width", cam.width},
                {"height", cam.height},
                {"frame_count", count},
                {"has_masks", false},
                {"time_base", {1, 1000000000}},
                {"average_frame_rate", {fps_num, 1}},
                {"duration_seconds", duration},
            });
            report["lenses"].push_back({
                {"profile_id", "share_c1:" + cam.name},
                {"profile_name", cam.name},
                {"source", core::path_to_utf8(cap.calibration_path)},
                {"stream_index", int(i)},
                {"role", i == 0 ? "master" : "slave"},
                {"model", "OPENCV_FISHEYE"},
                {"native_model", "POLYFISHEYE"},
                {"width", cam.width},
                {"height", cam.height},
                {"camera_matrix", {{cam.fx, 0.0, cam.cx}, {0.0, cam.fy, cam.cy}, {0.0, 0.0, 1.0}}},
                {"distortion_k1_k2_k3_k4", cam.k},
                {"circle_radius_fraction", cam.circle_radius_fraction},
                {"theta_max_rad", cam.theta_max},
                {"poly_fit_rms_px", cam.poly_fit_rms_px},
                {"poly_fit_max_px", cam.poly_fit_max_px},
                {"status", "Factory SHARE C1 calibration loaded"},
            });
        }
        report["frame_count"] = max_frames;
        if (ready && active_camera_streams >= 2) {
            report["status"] = display_product + " LiDAR-Inertial-Visual capture ready (" +
                               std::to_string(channels.lidar_count) + " LiDAR scans, " +
                               std::to_string(channels.imu_count) + " IMU samples, " +
                               std::to_string(min_active_frames) + "/" + std::to_string(max_frames) +
                               " stereo fisheye frames).";
        } else if (ready && active_camera_streams == 1) {
            report["status"] = display_product + " LiDAR-Inertial-Monocular capture ready (" +
                               std::to_string(channels.lidar_count) + " LiDAR scans, " +
                               std::to_string(channels.imu_count) + " IMU samples, " +
                               std::to_string(max_frames) + " fisheye frames).";
        } else if (ready) {
            report["status"] = display_product + " LiDAR-Inertial capture ready (no active camera topics; " +
                               std::to_string(channels.lidar_count) + " LiDAR scans, " +
                               std::to_string(channels.imu_count) + " IMU samples).";
        } else if (!cap.imu_calibrated) {
            report["status"] = display_product + " capture is missing calibrated LiDAR-IMU extrinsics.";
        } else {
            report["status"] = display_product + " capture is missing required LiDAR or IMU topics.";
        }
        return meta;
    }

    RecordingMetadata readLidarRigMetadata(const std::filesystem::path& path,
                                           const CameraVendor vendor,
                                           const std::stop_token stop) {
        if (isTersusMvpS1Capture(path))
            return readTersusMvpS1Metadata(path, vendor, stop);
        if (stop.stop_requested())
            throw std::runtime_error("Metadata inspection cancelled");
        const auto cap = loadShareC1Capture(path);
        const RosbagSummary summary = readRosbagSummary(cap.mcap_path);
        const auto channels = resolveLidarRigChannels(cap, summary);
        const io::TersusOdometry odom =
            !cap.odometry_path.empty() ? io::loadShareOdometry(cap.odometry_path, summary.start_time_ns)
                                       : io::TersusOdometry{};
        return buildShareC1Metadata(cap, summary, channels, odom, vendor, stop);
    }

} // namespace lfs::slam
