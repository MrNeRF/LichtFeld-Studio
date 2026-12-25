/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "opf.hpp"

#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "io/filesystem_utils.hpp"
#include "io/loaders/missing_dataset_images.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <nlohmann/json.hpp>
#include <numbers>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace lfs::io::opf {

    namespace {
        using json = nlohmann::json;
        using lfs::core::CameraModelType;
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::PointCloud;
        using lfs::core::Tensor;

        constexpr uintmax_t MAX_OPF_JSON_BYTES = 256ULL * 1024ULL * 1024ULL;
        constexpr size_t MAX_OPF_POINTS = 500'000'000ULL;
        constexpr size_t CANCEL_POLL_INTERVAL = 256;
        constexpr double MAX_DISTORTION_MAGNITUDE = 1.0e8;
        constexpr double MAX_INTRINSIC_DIMENSION_MULTIPLIER = 1.0e6;

        constexpr int GLTF_COMPONENT_BYTE = 5120;
        constexpr int GLTF_COMPONENT_UNSIGNED_BYTE = 5121;
        constexpr int GLTF_COMPONENT_SHORT = 5122;
        constexpr int GLTF_COMPONENT_UNSIGNED_SHORT = 5123;
        constexpr int GLTF_COMPONENT_UNSIGNED_INT = 5125;
        constexpr int GLTF_COMPONENT_FLOAT = 5126;
        constexpr int GLTF_MODE_POINTS = 0;
        constexpr int GLTF_MODE_TRIANGLES = 4; // glTF 2.0 spec §3.7.2.1 default

        [[nodiscard]] std::unexpected<Error> invalid(const std::filesystem::path& path, std::string msg) {
            return make_error(ErrorCode::INVALID_DATASET, std::move(msg), path);
        }

        [[nodiscard]] std::filesystem::path parent_dir_or_dot(const std::filesystem::path& file_path) {
            auto parent = file_path.parent_path().lexically_normal();
            return parent.empty() ? std::filesystem::path(".") : parent;
        }

        [[nodiscard]] std::optional<size_t> checked_add(const size_t a, const size_t b) noexcept {
            if (a > std::numeric_limits<size_t>::max() - b)
                return std::nullopt;
            return a + b;
        }

        [[nodiscard]] std::optional<size_t> checked_mul(const size_t a, const size_t b) noexcept {
            if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
                return std::nullopt;
            return a * b;
        }

        [[nodiscard]] int hex_digit(const char ch) noexcept {
            if (ch >= '0' && ch <= '9')
                return ch - '0';
            if (ch >= 'a' && ch <= 'f')
                return 10 + (ch - 'a');
            if (ch >= 'A' && ch <= 'F')
                return 10 + (ch - 'A');
            return -1;
        }

        [[nodiscard]] bool iequals_prefix(const std::string_view text, const std::string_view prefix) noexcept {
            if (text.size() < prefix.size())
                return false;
            for (size_t i = 0; i < prefix.size(); ++i) {
                const auto a = static_cast<unsigned char>(text[i]);
                const auto b = static_cast<unsigned char>(prefix[i]);
                if (std::tolower(a) != std::tolower(b))
                    return false;
            }
            return true;
        }

        [[nodiscard]] std::string percent_decode(const std::string_view text) {
            std::string decoded;
            decoded.reserve(text.size());
            for (size_t i = 0; i < text.size(); ++i) {
                if (text[i] == '%' && i + 2 < text.size()) {
                    const int hi = hex_digit(text[i + 1]);
                    const int lo = hex_digit(text[i + 2]);
                    if (hi >= 0 && lo >= 0) {
                        decoded.push_back(static_cast<char>((hi << 4) | lo));
                        i += 2;
                        continue;
                    }
                }
                decoded.push_back(text[i]);
            }
            return decoded;
        }

        [[nodiscard]] bool has_windows_drive_prefix(const std::string_view p) noexcept {
            return p.size() >= 2 && std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':';
        }

        // Decode RFC 3986 percent-encoding, strip optional #fragment (and ?query on file:// URIs),
        // and convert local/UNC file:// URIs.
        [[nodiscard]] std::string decode_uri_path(std::string_view uri) {
            if (const size_t hash = uri.find('#'); hash != std::string_view::npos)
                uri = uri.substr(0, hash);

            if (iequals_prefix(uri, "file://")) {
                if (const size_t query = uri.find('?'); query != std::string_view::npos)
                    uri = uri.substr(0, query);
                uri.remove_prefix(7);
                if (iequals_prefix(uri, "localhost/")) {
                    uri.remove_prefix(9); // keep leading '/'
                } else if (!uri.empty() && uri[0] != '/') {
                    // UNC path: file://server/share/file -> //server/share/file
                    return "//" + percent_decode(uri);
                }
                std::string decoded = percent_decode(uri);
                // Strip leading '/' before Windows drive letter (e.g. /C:/... or /C%3A/... -> C:/...).
                if (decoded.size() >= 3 && decoded[0] == '/' &&
                    has_windows_drive_prefix(std::string_view(decoded).substr(1))) {
                    decoded.erase(0, 1);
                }
                return decoded;
            }
            return percent_decode(uri);
        }

        // Resolve a relative manifest URI strictly inside base_dir. Works for absolute dirs,
        // relative dirs ("."), bare parent dirs, and trailing slashes alike.
        [[nodiscard]] Result<std::filesystem::path> resolve_manifest_uri(
            const std::filesystem::path& base_dir,
            const std::string_view uri,
            const std::filesystem::path& owner_path) {
            const std::string decoded = decode_uri_path(uri);
            if (decoded.empty() || decoded.find('\0') != std::string::npos)
                return invalid(owner_path, std::format("OPF resource URI '{}' is empty or invalid.", uri));

            std::string normalized = decoded;
            std::replace(normalized.begin(), normalized.end(), '\\', '/');
            const auto rel = lfs::core::utf8_to_path(normalized).lexically_normal();
            if (rel.empty() || rel.is_absolute() || rel.has_root_name() ||
                rel.has_root_directory() || has_windows_drive_prefix(normalized) ||
                rel == "." || *rel.begin() == "..") {
                return invalid(owner_path,
                               std::format("OPF resource URI '{}' must be relative within the project directory.", uri));
            }
            return (base_dir / rel).lexically_normal();
        }

        // Typed JSON helpers (never throw nlohmann::json::type_error).
        [[nodiscard]] Result<json> read_opf_json(const std::filesystem::path& path,
                                                 const std::string_view expected_format,
                                                 const std::string_view label) {
            std::error_code ec;
            if (!lfs::core::native_fs::exists(path, ec))
                return make_error(ErrorCode::PATH_NOT_FOUND, std::format("OPF {} file does not exist.", label), path);
            if (!lfs::core::native_fs::is_regular_file(path, ec))
                return make_error(ErrorCode::NOT_A_FILE, std::format("OPF {} path is not a regular file.", label), path);
            const auto file_size = lfs::core::native_fs::file_size(path, ec);
            if (ec || file_size == 0 || file_size > MAX_OPF_JSON_BYTES)
                return invalid(path, std::format("OPF {} JSON is empty or exceeds the 256 MiB budget.", label));

            std::ifstream input;
            if (!lfs::core::open_file_for_read(path, std::ios::in | std::ios::binary, input))
                return make_error(ErrorCode::READ_FAILURE, std::format("Cannot open OPF {} file.", label), path);

            json root;
            try {
                root = json::parse(input);
            } catch (const json::parse_error& err) {
                return make_error(ErrorCode::MALFORMED_JSON,
                                  std::format("Malformed OPF {} JSON: {}", label, err.what()), path);
            }
            if (!root.is_object())
                return invalid(path, std::format("OPF {} root must be a JSON object.", label));

            if (!expected_format.empty()) {
                const auto fmt = root.find("format");
                if (fmt == root.end() || !fmt->is_string() || fmt->get<std::string>().empty())
                    return invalid(path, std::format("OPF {} requires non-empty string 'format'.", label));
                if (fmt->get<std::string>() != expected_format) {
                    return make_error(ErrorCode::UNSUPPORTED_FORMAT,
                                      std::format("Unsupported OPF {} format '{}'.", label, fmt->get<std::string>()),
                                      path);
                }
            }
            return root;
        }

        [[nodiscard]] Result<std::string> required_string(const json& obj,
                                                          const char* key,
                                                          const std::filesystem::path& path,
                                                          const std::string_view ctx) {
            const auto it = obj.find(key);
            if (it == obj.end() || !it->is_string() || it->get<std::string>().empty())
                return invalid(path, std::format("OPF {} requires non-empty string '{}'.", ctx, key));
            return it->get<std::string>();
        }

        [[nodiscard]] Result<std::uint64_t> required_uint64(const json& obj,
                                                            const char* key,
                                                            const std::filesystem::path& path,
                                                            const std::string_view ctx) {
            const auto it = obj.find(key);
            if (it == obj.end() || !it->is_number_unsigned())
                return invalid(path, std::format("OPF {} requires unsigned integer '{}'.", ctx, key));
            return it->get<std::uint64_t>();
        }

        [[nodiscard]] Result<size_t> optional_size_t(const json& obj,
                                                     const char* key,
                                                     const size_t fallback,
                                                     const std::filesystem::path& path,
                                                     const std::string_view ctx) {
            const auto it = obj.find(key);
            if (it == obj.end() || it->is_null())
                return fallback;
            if (!it->is_number_unsigned())
                return invalid(path, std::format("OPF {} '{}' must be an unsigned integer.", ctx, key));
            const auto val = it->get<std::uint64_t>();
            if (val > std::numeric_limits<size_t>::max())
                return invalid(path, std::format("OPF {} '{}' exceeds size_t range.", ctx, key));
            return static_cast<size_t>(val);
        }

        [[nodiscard]] Result<int> optional_int(const json& obj,
                                               const char* key,
                                               const int fallback,
                                               const std::filesystem::path& path,
                                               const std::string_view ctx) {
            const auto it = obj.find(key);
            if (it == obj.end() || it->is_null())
                return fallback;
            if (it->is_number_unsigned()) {
                const auto val = it->get<std::uint64_t>();
                if (val > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
                    return invalid(path, std::format("OPF {} '{}' is out of integer range.", ctx, key));
                return static_cast<int>(val);
            }
            if (!it->is_number_integer())
                return invalid(path, std::format("OPF {} '{}' must be an integer.", ctx, key));
            const auto val = it->get<std::int64_t>();
            if (val < std::numeric_limits<int>::min() || val > std::numeric_limits<int>::max())
                return invalid(path, std::format("OPF {} '{}' is out of integer range.", ctx, key));
            return static_cast<int>(val);
        }

        [[nodiscard]] Result<bool> optional_bool(const json& obj,
                                                 const char* key,
                                                 const bool fallback,
                                                 const std::filesystem::path& path,
                                                 const std::string_view ctx) {
            const auto it = obj.find(key);
            if (it == obj.end() || it->is_null())
                return fallback;
            if (!it->is_boolean())
                return invalid(path, std::format("OPF {} '{}' must be a boolean.", ctx, key));
            return it->get<bool>();
        }

        [[nodiscard]] Result<double> required_finite(const json& value,
                                                     const std::filesystem::path& path,
                                                     const std::string_view ctx) {
            if (!value.is_number())
                return invalid(path, std::format("OPF {} must be numeric.", ctx));
            const double num = value.get<double>();
            if (!std::isfinite(num))
                return invalid(path, std::format("OPF {} must be finite.", ctx));
            return num;
        }

        template <size_t N>
        [[nodiscard]] Result<std::array<double, N>> required_finite_array(const json& obj,
                                                                          const char* key,
                                                                          const std::filesystem::path& path,
                                                                          const std::string_view ctx) {
            const auto it = obj.find(key);
            if (it == obj.end() || !it->is_array() || it->size() != N)
                return invalid(path, std::format("OPF {} requires '{}'[{}].", ctx, key, N));
            std::array<double, N> out{};
            for (size_t i = 0; i < N; ++i) {
                auto val = required_finite((*it)[i], path, key);
                if (!val)
                    return std::unexpected(val.error());
                out[i] = *val;
            }
            return out;
        }

        [[nodiscard]] Result<std::array<int, 2>> parse_image_size_px(const json& obj,
                                                                     const std::filesystem::path& path,
                                                                     const std::string_view ctx) {
            const auto it = obj.find("image_size_px");
            if (it == obj.end() || !it->is_array() || it->size() != 2 ||
                !(*it)[0].is_number_unsigned() || !(*it)[1].is_number_unsigned()) {
                return invalid(path, std::format("OPF {} requires unsigned image_size_px [width, height].", ctx));
            }
            const auto w = (*it)[0].get<std::uint64_t>();
            const auto h = (*it)[1].get<std::uint64_t>();
            constexpr auto kMaxInt = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
            if (w == 0 || h == 0 || w > kMaxInt || h > kMaxInt || w > kMaxInt / h) {
                return invalid(path, std::format("OPF {} image_size_px dimensions are invalid or exceed pixel budget.", ctx));
            }
            return std::array<int, 2>{static_cast<int>(w), static_cast<int>(h)};
        }

        [[nodiscard]] bool is_known_core_item_type(const std::string_view type) noexcept {
            return type == "scene_reference_frame" || type == "camera_list" ||
                   type == "input_cameras" || type == "projected_input_cameras" ||
                   type == "input_control_points" || type == "projected_control_points" ||
                   type == "calibrated_control_points" || type == "constraints" ||
                   type == "calibration" || type == "point_cloud";
        }

        struct ResourceRef {
            std::string uri;
            std::filesystem::path resolved_path;
        };

        struct ProjectResources {
            std::filesystem::path root_dir;
            std::optional<ResourceRef> camera_list;
            std::optional<ResourceRef> input_cameras;
            std::optional<ResourceRef> calibrated_cameras;
            std::optional<ResourceRef> scene_reference_frame;
            std::optional<ResourceRef> point_cloud;
            bool point_cloud_is_sparse = false;
            std::vector<std::string> warnings;
        };

        [[nodiscard]] Result<ProjectResources> read_project_resources(const std::filesystem::path& path) {
            auto root_res = read_opf_json(path, "application/opf-project+json", "project");
            if (!root_res)
                return std::unexpected(root_res.error());
            const auto& root = *root_res;

            for (const char* opt_str : {"version", "id", "name", "description"}) {
                if (const auto it = root.find(opt_str); it != root.end() && !it->is_null() && !it->is_string())
                    return invalid(path, std::format("OPF project '{}' must be a string when present.", opt_str));
            }
            if (!root.contains("items") || !root["items"].is_array() || root["items"].empty())
                return invalid(path, "OPF project requires a non-empty 'items' array.");

            ProjectResources res;
            res.root_dir = parent_dir_or_dot(path);

            std::unordered_set<std::string> item_ids;
            std::set<std::string> ignored_extensions;
            std::optional<ResourceRef> fallback_point_cloud;

            for (size_t idx = 0; idx < root["items"].size(); ++idx) {
                const auto& entry = root["items"][idx];
                const auto ctx = std::format("item {}", idx);
                if (!entry.is_object())
                    return invalid(path, std::format("OPF {} must be a JSON object.", ctx));

                auto item_id = required_string(entry, "id", path, ctx);
                auto item_type = required_string(entry, "type", path, ctx);
                if (!item_id)
                    return std::unexpected(item_id.error());
                if (!item_type)
                    return std::unexpected(item_type.error());
                if (!item_ids.insert(*item_id).second)
                    return invalid(path, std::format("OPF item id '{}' is duplicated.", *item_id));
                if (!entry.contains("resources") || !entry["resources"].is_array())
                    return invalid(path, std::format("OPF {} requires a 'resources' array.", ctx));

                if (!is_known_core_item_type(*item_type)) {
                    ignored_extensions.insert(*item_type);
                    continue;
                }

                for (const auto& r : entry["resources"]) {
                    if (!r.is_object())
                        return invalid(path, std::format("OPF {} contains a non-object resource.", ctx));
                    auto uri = required_string(r, "uri", path, "resource");
                    auto fmt = required_string(r, "format", path, "resource");
                    if (!uri)
                        return std::unexpected(uri.error());
                    if (!fmt)
                        return std::unexpected(fmt.error());

                    // Select target slot BEFORE resolving URI so external URIs on unused core items never fail.
                    std::optional<ResourceRef>* target = nullptr;
                    bool mark_sparse = false;
                    if (*item_type == "camera_list" && *fmt == "application/opf-camera-list+json" && !res.camera_list) {
                        target = &res.camera_list;
                    } else if (*item_type == "input_cameras" && *fmt == "application/opf-input-cameras+json" && !res.input_cameras) {
                        target = &res.input_cameras;
                    } else if (*item_type == "calibration" && *fmt == "application/opf-calibrated-cameras+json" && !res.calibrated_cameras) {
                        target = &res.calibrated_cameras;
                    } else if (*item_type == "scene_reference_frame" && *fmt == "application/opf-scene-reference-frame+json" && !res.scene_reference_frame) {
                        target = &res.scene_reference_frame;
                    } else if (*item_type == "calibration" && *fmt == "model/gltf+json" && !res.point_cloud) {
                        target = &res.point_cloud;
                        mark_sparse = true;
                    } else if (*item_type == "point_cloud" && *fmt == "model/gltf+json" && !fallback_point_cloud) {
                        target = &fallback_point_cloud;
                    }

                    if (!target)
                        continue;

                    auto resolved = resolve_manifest_uri(res.root_dir, *uri, path);
                    if (!resolved)
                        return std::unexpected(resolved.error());
                    *target = ResourceRef{std::move(*uri), std::move(*resolved)};
                    if (mark_sparse)
                        res.point_cloud_is_sparse = true;
                }
            }

            if (!res.point_cloud && fallback_point_cloud) {
                res.point_cloud = std::move(fallback_point_cloud);
                res.point_cloud_is_sparse = false;
            }
            if (!ignored_extensions.empty()) {
                std::string joined;
                for (const auto& t : ignored_extensions) {
                    if (!joined.empty())
                        joined += ", ";
                    joined += t;
                }
                const auto msg = std::format("Ignored OPF extension item type(s): {}", joined);
                LOG_INFO("{}", msg);
                res.warnings.push_back(msg);
            }
            return res;
        }

        struct ParsedInternals {
            float focal_px = 0.0f;
            float cx = 0.0f;
            float cy = 0.0f;
            std::array<float, 3> radial{0.0f, 0.0f, 0.0f};
            std::array<float, 2> tangential{0.0f, 0.0f};
            bool has_distortion = false;
        };

        [[nodiscard]] Result<ParsedInternals> parse_sensor_internals(const json& internals_obj,
                                                                     const int width,
                                                                     const int height,
                                                                     const std::filesystem::path& path) {
            if (!internals_obj.is_object())
                return invalid(path, "OPF sensor internals must be a JSON object.");

            auto model = required_string(internals_obj, "type", path, "sensor internals");
            if (!model)
                return std::unexpected(model.error());
            if (*model != "perspective") {
                return make_error(
                    ErrorCode::UNSUPPORTED_FORMAT,
                    std::format("Unsupported OPF camera model '{}' (only 'perspective' with Brown-Conrady "
                                "radial3_tangential2 distortion is supported without approximation).",
                                *model),
                    path);
            }

            bool ignore_distortion = false;
            if (const auto dt = internals_obj.find("distortion_type"); dt != internals_obj.end() && !dt->is_null()) {
                if (!dt->is_string())
                    return invalid(path, "OPF sensor internals 'distortion_type' must be a string.");
                const auto dist_type = dt->get<std::string>();
                if (!dist_type.empty() && dist_type != "radial3_tangential2" && dist_type != "none") {
                    return make_error(
                        ErrorCode::UNSUPPORTED_FORMAT,
                        std::format("Unsupported OPF distortion model '{}' for perspective camera.", dist_type),
                        path);
                }
                ignore_distortion = (dist_type == "none");
            }

            const auto focal_it = internals_obj.find("focal_length_px");
            if (focal_it == internals_obj.end())
                return invalid(path, "OPF perspective sensor internals missing 'focal_length_px'.");
            auto focal = required_finite(*focal_it, path, "focal_length_px");
            if (!focal)
                return std::unexpected(focal.error());

            const double max_intrinsic = static_cast<double>(std::max(width, height)) * MAX_INTRINSIC_DIMENSION_MULTIPLIER;
            if (*focal <= 0.0 || *focal > max_intrinsic)
                return invalid(path, "OPF perspective focal_length_px must be a positive bounded finite value.");

            auto pp = required_finite_array<2>(internals_obj, "principal_point_px", path, "sensor internals");
            if (!pp)
                return std::unexpected(pp.error());
            if (std::abs((*pp)[0]) > max_intrinsic || std::abs((*pp)[1]) > max_intrinsic)
                return invalid(path, "OPF perspective principal_point_px exceeds bounded range.");

            ParsedInternals out;
            out.focal_px = static_cast<float>(*focal);
            out.cx = static_cast<float>((*pp)[0]);
            out.cy = static_cast<float>((*pp)[1]);

            if (!ignore_distortion) {
                if (const auto rad_it = internals_obj.find("radial_distortion");
                    rad_it != internals_obj.end() && !rad_it->is_null()) {
                    if (!rad_it->is_array())
                        return invalid(path, "OPF radial_distortion must be an array.");
                    if (rad_it->size() > 3) {
                        return make_error(
                            ErrorCode::UNSUPPORTED_FORMAT,
                            std::format("Unsupported OPF radial distortion with {} coefficients (expected at most 3).",
                                        rad_it->size()),
                            path);
                    }
                    for (size_t i = 0; i < rad_it->size(); ++i) {
                        auto c = required_finite((*rad_it)[i], path, "radial_distortion");
                        if (!c)
                            return std::unexpected(c.error());
                        if (std::abs(*c) > MAX_DISTORTION_MAGNITUDE)
                            return invalid(path, "OPF radial_distortion coefficient exceeds supported range.");
                        out.radial[i] = static_cast<float>(*c);
                    }
                }

                if (const auto tan_it = internals_obj.find("tangential_distortion");
                    tan_it != internals_obj.end() && !tan_it->is_null()) {
                    if (!tan_it->is_array())
                        return invalid(path, "OPF tangential_distortion must be an array.");
                    if (!tan_it->empty() && tan_it->size() != 2) {
                        return make_error(
                            ErrorCode::UNSUPPORTED_FORMAT,
                            std::format("Unsupported OPF tangential distortion with {} coefficients (expected 0 or 2).",
                                        tan_it->size()),
                            path);
                    }
                    for (size_t i = 0; i < tan_it->size(); ++i) {
                        auto c = required_finite((*tan_it)[i], path, "tangential_distortion");
                        if (!c)
                            return std::unexpected(c.error());
                        if (std::abs(*c) > MAX_DISTORTION_MAGNITUDE)
                            return invalid(path, "OPF tangential_distortion coefficient exceeds supported range.");
                        out.tangential[i] = static_cast<float>(*c);
                    }
                }
            }

            out.has_distortion =
                out.radial[0] != 0.0f || out.radial[1] != 0.0f || out.radial[2] != 0.0f ||
                out.tangential[0] != 0.0f || out.tangential[1] != 0.0f;
            return out;
        }

        [[nodiscard]] Result<ImportGeoreference> read_scene_reference_frame(const std::filesystem::path& path) {
            auto root_res = read_opf_json(path, "application/opf-scene-reference-frame+json", "scene_reference_frame");
            if (!root_res)
                return std::unexpected(root_res.error());
            const auto& root = *root_res;

            const auto b2c = root.find("base_to_canonical");
            if (b2c == root.end() || !b2c->is_object())
                return invalid(path, "OPF scene_reference_frame requires 'base_to_canonical' object.");

            auto scale = required_finite_array<3>(*b2c, "scale", path, "base_to_canonical");
            auto shift = required_finite_array<3>(*b2c, "shift", path, "base_to_canonical");
            auto swap_xy = optional_bool(*b2c, "swap_xy", false, path, "base_to_canonical");
            if (!scale)
                return std::unexpected(scale.error());
            if (!shift)
                return std::unexpected(shift.error());
            if (!swap_xy)
                return std::unexpected(swap_xy.error());
            for (double s : *scale) {
                if (s == 0.0)
                    return invalid(path, "OPF scene_reference_frame scale must be non-zero.");
            }

            // OPF base_to_canonical applies: (1) scale -> (2) swap_xy -> (3) + shift.
            // Inverse at canonical (0,0,0) must undo swap_xy BEFORE dividing by scale.
            std::array<double, 3> unshifted{-(*shift)[0], -(*shift)[1], -(*shift)[2]};
            if (*swap_xy)
                std::swap(unshifted[0], unshifted[1]);
            std::array<double, 3> base_origin{
                unshifted[0] / (*scale)[0],
                unshifted[1] / (*scale)[1],
                unshifted[2] / (*scale)[2],
            };
            for (double& v : base_origin) {
                if (!std::isfinite(v))
                    return invalid(path, "OPF scene_reference_frame inverse origin overflows finite double.");
                if (v == -0.0)
                    v = 0.0;
            }

            std::optional<std::string> crs_def;
            if (const auto crs = root.find("crs"); crs != root.end() && crs->is_object()) {
                if (const auto def = crs->find("definition"); def != crs->end() && !def->is_null()) {
                    if (!def->is_string())
                        return invalid(path, "OPF scene_reference_frame crs.definition must be a string.");
                    if (!def->get<std::string>().empty())
                        crs_def = def->get<std::string>();
                }
            }

            return ImportGeoreference{
                .crs = std::move(crs_def),
                .world_origin = base_origin,
                .world_unit_scale = 1.0,
                .world_origin_provenance = ImportWorldOriginProvenance::Import,
            };
        }

        [[nodiscard]] glm::dmat4 gltf_to_data_world_matrix() noexcept {
            glm::dmat4 m(1.0);
            m[1][1] = -1.0;
            m[2][2] = -1.0;
            return m;
        }

        [[nodiscard]] glm::dmat4 opf_canonical_to_data_world_matrix() noexcept {
            glm::dmat4 m(0.0);
            m[0][0] = 1.0;
            m[1][2] = 1.0;
            m[2][1] = -1.0;
            m[3][3] = 1.0;
            return m;
        }

        [[nodiscard]] Result<glm::dmat4> parse_gltf_node_matrix(const json& node,
                                                                const std::filesystem::path& gltf_path) {
            if (node.contains("matrix")) {
                auto vals = required_finite_array<16>(node, "matrix", gltf_path, "glTF node");
                if (!vals)
                    return std::unexpected(vals.error());
                glm::dmat4 m(1.0);
                for (int col = 0; col < 4; ++col)
                    for (int row = 0; row < 4; ++row)
                        m[col][row] = (*vals)[static_cast<size_t>(col) * 4 + static_cast<size_t>(row)];
                return m;
            }

            glm::dvec3 t(0.0);
            glm::dquat q(1.0, 0.0, 0.0, 0.0);
            glm::dvec3 s(1.0);

            if (node.contains("translation")) {
                auto tv = required_finite_array<3>(node, "translation", gltf_path, "glTF node");
                if (!tv)
                    return std::unexpected(tv.error());
                t = {(*tv)[0], (*tv)[1], (*tv)[2]};
            }
            if (node.contains("rotation")) {
                auto rv = required_finite_array<4>(node, "rotation", gltf_path, "glTF node");
                if (!rv)
                    return std::unexpected(rv.error());
                const double norm = std::sqrt((*rv)[0] * (*rv)[0] + (*rv)[1] * (*rv)[1] +
                                              (*rv)[2] * (*rv)[2] + (*rv)[3] * (*rv)[3]);
                if (!std::isfinite(norm) || norm <= 1e-12)
                    return invalid(gltf_path, "glTF node 'rotation' quaternion has invalid norm.");
                q = glm::dquat((*rv)[3] / norm, (*rv)[0] / norm, (*rv)[1] / norm, (*rv)[2] / norm);
            }
            if (node.contains("scale")) {
                auto sv = required_finite_array<3>(node, "scale", gltf_path, "glTF node");
                if (!sv)
                    return std::unexpected(sv.error());
                s = {(*sv)[0], (*sv)[1], (*sv)[2]};
            }

            glm::dmat4 m = glm::mat4_cast(q);
            m[0] *= s.x;
            m[1] *= s.y;
            m[2] *= s.z;
            m[3] = glm::dvec4(t, 1.0);
            return m;
        }

        [[nodiscard]] Result<std::vector<std::pair<size_t, glm::dmat4>>> collect_gltf_mesh_instances(
            const json& root,
            const std::filesystem::path& gltf_path,
            const LoadOptions& options) {
            std::vector<std::pair<size_t, glm::dmat4>> mesh_instances;
            const auto& meshes = root["meshes"];
            const bool has_nodes = root.contains("nodes") && root["nodes"].is_array() && !root["nodes"].empty();
            if (!has_nodes) {
                const glm::dmat4 opf_to_data = opf_canonical_to_data_world_matrix();
                for (size_t i = 0; i < meshes.size(); ++i)
                    mesh_instances.emplace_back(i, opf_to_data);
                return mesh_instances;
            }

            const auto& nodes = root["nodes"];
            std::vector<size_t> root_nodes;

            if (root.contains("scenes") && root["scenes"].is_array() && !root["scenes"].empty()) {
                auto scene_idx = optional_size_t(root, "scene", 0, gltf_path, "glTF");
                if (!scene_idx)
                    return std::unexpected(scene_idx.error());
                if (*scene_idx >= root["scenes"].size() || !root["scenes"][*scene_idx].is_object())
                    return invalid(gltf_path, "OPF point cloud glTF specifies an invalid default scene.");
                const auto& scene = root["scenes"][*scene_idx];
                if (scene.contains("nodes")) {
                    if (!scene["nodes"].is_array())
                        return invalid(gltf_path, "OPF point cloud glTF scene 'nodes' must be an array.");
                    for (const auto& n : scene["nodes"]) {
                        if (!n.is_number_unsigned() || n.get<size_t>() >= nodes.size())
                            return invalid(gltf_path, "OPF point cloud glTF scene references an invalid node.");
                        root_nodes.push_back(n.get<size_t>());
                    }
                }
            } else {
                std::unordered_set<size_t> child_nodes;
                for (const auto& node : nodes) {
                    if (node.is_object() && node.contains("children") && node["children"].is_array()) {
                        for (const auto& c : node["children"]) {
                            if (c.is_number_unsigned())
                                child_nodes.insert(c.get<size_t>());
                        }
                    }
                }
                for (size_t i = 0; i < nodes.size(); ++i) {
                    if (!child_nodes.contains(i))
                        root_nodes.push_back(i);
                }
                if (root_nodes.empty()) {
                    return invalid(gltf_path, "OPF point cloud glTF node hierarchy contains a cycle.");
                }
            }

            // Per glTF 2.0 §3.7.3.1, nodes must form a disjoint forest of strict trees (each node visited at most once).
            // Use an explicit stack to prevent stack overflow on deeply nested linear node chains.
            std::vector<bool> visited(nodes.size(), false);
            const glm::dmat4 gltf_to_data = gltf_to_data_world_matrix();
            std::vector<std::pair<size_t, glm::dmat4>> stack;
            stack.reserve(root_nodes.size());
            for (auto it = root_nodes.rbegin(); it != root_nodes.rend(); ++it)
                stack.emplace_back(*it, glm::dmat4(1.0));

            size_t visit_count = 0;
            while (!stack.empty()) {
                const auto [idx, parent] = stack.back();
                stack.pop_back();

                if ((visit_count++ % CANCEL_POLL_INTERVAL) == 0)
                    throw_if_load_cancel_requested(options, "OPF glTF hierarchy walk cancelled");
                if (idx >= nodes.size() || !nodes[idx].is_object())
                    return invalid(gltf_path, "OPF point cloud glTF references an invalid node.");
                if (visited[idx])
                    return invalid(gltf_path, "OPF point cloud glTF node hierarchy must be a strict tree (no cycles or shared nodes).");
                visited[idx] = true;

                auto local = parse_gltf_node_matrix(nodes[idx], gltf_path);
                if (!local)
                    return std::unexpected(local.error());
                const glm::dmat4 world_gltf = parent * (*local);

                if (const auto m = nodes[idx].find("mesh"); m != nodes[idx].end() && !m->is_null()) {
                    if (!m->is_number_unsigned() || m->get<size_t>() >= meshes.size())
                        return invalid(gltf_path, "OPF point cloud glTF node references an invalid mesh.");
                    mesh_instances.emplace_back(m->get<size_t>(), gltf_to_data * world_gltf);
                }
                if (const auto ch = nodes[idx].find("children"); ch != nodes[idx].end() && !ch->is_null()) {
                    if (!ch->is_array())
                        return invalid(gltf_path, "OPF point cloud glTF node 'children' must be an array.");
                    for (auto cit = ch->rbegin(); cit != ch->rend(); ++cit) {
                        if (!cit->is_number_unsigned())
                            return invalid(gltf_path, "OPF point cloud glTF node child index must be unsigned.");
                        stack.emplace_back(cit->get<size_t>(), world_gltf);
                    }
                }
            }
            return mesh_instances;
        }

        [[nodiscard]] size_t gltf_component_byte_size(const int component_type) noexcept {
            switch (component_type) {
            case GLTF_COMPONENT_BYTE:
            case GLTF_COMPONENT_UNSIGNED_BYTE:
                return 1;
            case GLTF_COMPONENT_SHORT:
            case GLTF_COMPONENT_UNSIGNED_SHORT:
                return 2;
            case GLTF_COMPONENT_UNSIGNED_INT:
            case GLTF_COMPONENT_FLOAT:
                return 4;
            default:
                return 0;
            }
        }

        [[nodiscard]] size_t gltf_type_component_count(const std::string_view type) noexcept {
            if (type == "SCALAR")
                return 1;
            if (type == "VEC2")
                return 2;
            if (type == "VEC3")
                return 3;
            if (type == "VEC4")
                return 4;
            return 0;
        }

        struct GltfAccessorSlice {
            size_t buffer_index = 0;
            size_t byte_offset = 0;
            size_t byte_stride = 0;
            size_t read_length = 0;
            size_t count = 0;
            int component_type = 0;
            size_t component_count = 0;
        };

        [[nodiscard]] Result<GltfAccessorSlice> resolve_gltf_accessor(const json& root,
                                                                      const size_t accessor_index,
                                                                      const std::vector<size_t>& buf_lengths,
                                                                      const std::filesystem::path& gltf_path,
                                                                      const std::string_view attr_name) {
            const auto& accessors = root["accessors"];
            const auto& buffer_views = root["bufferViews"];

            if (accessor_index >= accessors.size() || !accessors[accessor_index].is_object())
                return invalid(gltf_path, std::format("glTF {} references invalid accessor {}.", attr_name, accessor_index));
            const auto& acc = accessors[accessor_index];

            if (acc.contains("sparse") && !acc["sparse"].is_null()) {
                return make_error(ErrorCode::UNSUPPORTED_FORMAT,
                                  std::format("Unsupported glTF sparse accessor for {}.", attr_name), gltf_path);
            }

            auto bv_idx = optional_size_t(acc, "bufferView", std::numeric_limits<size_t>::max(), gltf_path, "accessor");
            auto comp_type = optional_int(acc, "componentType", 0, gltf_path, "accessor");
            auto count = optional_size_t(acc, "count", std::numeric_limits<size_t>::max(), gltf_path, "accessor");
            auto acc_offset = optional_size_t(acc, "byteOffset", 0, gltf_path, "accessor");
            if (!bv_idx)
                return std::unexpected(bv_idx.error());
            if (!comp_type)
                return std::unexpected(comp_type.error());
            if (!count)
                return std::unexpected(count.error());
            if (!acc_offset)
                return std::unexpected(acc_offset.error());
            if (*bv_idx >= buffer_views.size() || !buffer_views[*bv_idx].is_object() ||
                *count == std::numeric_limits<size_t>::max() ||
                !acc.contains("type") || !acc["type"].is_string()) {
                return invalid(gltf_path, std::format("glTF {} accessor {} is incomplete.", attr_name, accessor_index));
            }

            const auto& bv = buffer_views[*bv_idx];
            auto buf_idx = optional_size_t(bv, "buffer", std::numeric_limits<size_t>::max(), gltf_path, "bufferView");
            auto bv_offset = optional_size_t(bv, "byteOffset", 0, gltf_path, "bufferView");
            auto bv_length = optional_size_t(bv, "byteLength", std::numeric_limits<size_t>::max(), gltf_path, "bufferView");
            auto bv_stride = optional_size_t(bv, "byteStride", 0, gltf_path, "bufferView");
            if (!buf_idx)
                return std::unexpected(buf_idx.error());
            if (!bv_offset)
                return std::unexpected(bv_offset.error());
            if (!bv_length)
                return std::unexpected(bv_length.error());
            if (!bv_stride)
                return std::unexpected(bv_stride.error());
            if (*buf_idx >= buf_lengths.size() || *bv_length == std::numeric_limits<size_t>::max())
                return invalid(gltf_path, std::format("glTF bufferView {} is incomplete.", *bv_idx));

            const size_t comp_size = gltf_component_byte_size(*comp_type);
            const size_t comp_count = gltf_type_component_count(acc["type"].get<std::string>());
            if (comp_size == 0 || comp_count == 0)
                return make_error(ErrorCode::UNSUPPORTED_FORMAT,
                                  std::format("Unsupported glTF {} accessor format.", attr_name), gltf_path);

            const size_t element_size = comp_size * comp_count;
            const size_t effective_stride = *bv_stride == 0 ? element_size : *bv_stride;
            if (effective_stride < element_size)
                return invalid(gltf_path, std::format("glTF bufferView {} byteStride is smaller than element size.", *bv_idx));

            const auto bv_end = checked_add(*bv_offset, *bv_length);
            if (!bv_end || *bv_end > buf_lengths[*buf_idx])
                return invalid(gltf_path, std::format("glTF bufferView {} exceeds buffer {} byteLength.", *bv_idx, *buf_idx));

            size_t read_length = 0;
            if (*count > 0) {
                const auto span = checked_mul(*count - 1, effective_stride);
                const auto len = span ? checked_add(*span, element_size) : std::nullopt;
                const auto view_end = len ? checked_add(*acc_offset, *len) : std::nullopt;
                if (!len || !view_end || *view_end > *bv_length) {
                    return invalid(gltf_path, std::format("glTF {} accessor {} exceeds bufferView bounds.",
                                                          attr_name, accessor_index));
                }
                read_length = *len;
            }

            const auto total_offset = checked_add(*bv_offset, *acc_offset);
            constexpr auto kMaxStreamOff = static_cast<size_t>(std::numeric_limits<std::streamoff>::max());
            constexpr auto kMaxStreamSize = static_cast<size_t>(std::numeric_limits<std::streamsize>::max());
            if (!total_offset || *total_offset > kMaxStreamOff || read_length > kMaxStreamSize)
                return invalid(gltf_path, std::format("glTF {} accessor {} byte range overflows stream limits.",
                                                      attr_name, accessor_index));

            return GltfAccessorSlice{
                .buffer_index = *buf_idx,
                .byte_offset = *total_offset,
                .byte_stride = effective_stride,
                .read_length = read_length,
                .count = *count,
                .component_type = *comp_type,
                .component_count = comp_count,
            };
        }

        struct ResolvedGltfPrimitive {
            glm::dmat4 to_data_world{1.0};
            GltfAccessorSlice position;
            std::optional<GltfAccessorSlice> color;
        };

        struct ParsedGltfCloud {
            std::vector<std::filesystem::path> buffer_paths;
            std::vector<size_t> buffer_byte_lengths;
            std::unordered_set<size_t> used_buffers;
            std::vector<ResolvedGltfPrimitive> primitives;
        };

        [[nodiscard]] Result<ParsedGltfCloud> parse_gltf_manifest(const std::filesystem::path& gltf_path,
                                                                  const LoadOptions& options,
                                                                  std::vector<std::string>* warnings) {
            throw_if_load_cancel_requested(options, "OPF glTF manifest parse cancelled");
            auto root_res = read_opf_json(gltf_path, "", "point cloud glTF");
            if (!root_res)
                return std::unexpected(root_res.error());
            const auto& root = *root_res;

            if (!root.contains("asset") || !root["asset"].is_object() ||
                !root["asset"].contains("version") || !root["asset"]["version"].is_string() ||
                root["asset"]["version"].get<std::string>() != "2.0") {
                return invalid(gltf_path, "OPF point cloud requires glTF asset version 2.0.");
            }
            if (!root.contains("buffers") || !root["buffers"].is_array() ||
                !root.contains("bufferViews") || !root["bufferViews"].is_array() ||
                !root.contains("accessors") || !root["accessors"].is_array() ||
                !root.contains("meshes") || !root["meshes"].is_array()) {
                return invalid(gltf_path, "OPF point cloud glTF is missing required arrays.");
            }

            ParsedGltfCloud parsed;
            const auto gltf_dir = parent_dir_or_dot(gltf_path);
            for (const auto& buf : root["buffers"]) {
                if (!buf.is_object())
                    return invalid(gltf_path, "OPF point cloud glTF buffer entry must be an object.");
                auto uri = required_string(buf, "uri", gltf_path, "glTF buffer");
                auto byte_len = optional_size_t(buf, "byteLength", std::numeric_limits<size_t>::max(), gltf_path, "glTF buffer");
                if (!uri)
                    return std::unexpected(uri.error());
                if (!byte_len)
                    return std::unexpected(byte_len.error());
                if (*byte_len == std::numeric_limits<size_t>::max())
                    return invalid(gltf_path, "OPF point cloud glTF buffer requires 'byteLength'.");

                auto resolved = resolve_manifest_uri(gltf_dir, *uri, gltf_path);
                if (!resolved)
                    return std::unexpected(resolved.error());
                parsed.buffer_paths.push_back(std::move(*resolved));
                parsed.buffer_byte_lengths.push_back(*byte_len);
            }

            auto mesh_instances = collect_gltf_mesh_instances(root, gltf_path, options);
            if (!mesh_instances)
                return std::unexpected(mesh_instances.error());

            const auto& meshes = root["meshes"];
            size_t total_points = 0;

            for (const auto& [mesh_idx, to_data_world] : *mesh_instances) {
                const auto& mesh = meshes[mesh_idx];
                if (!mesh.is_object() || !mesh.contains("primitives") || !mesh["primitives"].is_array())
                    continue;
                for (const auto& prim : mesh["primitives"]) {
                    if (!prim.is_object() || !prim.contains("attributes") || !prim["attributes"].is_object())
                        continue;

                    auto mode = optional_int(prim, "mode", GLTF_MODE_TRIANGLES, gltf_path, "glTF primitive");
                    if (!mode)
                        return std::unexpected(mode.error());
                    if (*mode != GLTF_MODE_POINTS && warnings) {
                        warnings->push_back(std::format(
                            "OPF glTF mesh {} primitive has mode {} (expected 0/POINTS); reading vertex positions.",
                            mesh_idx, *mode));
                    }

                    const auto& attrs = prim["attributes"];
                    if (!attrs.contains("POSITION") || !attrs["POSITION"].is_number_unsigned())
                        return invalid(gltf_path, "OPF point cloud primitive is missing POSITION attribute.");

                    auto pos = resolve_gltf_accessor(
                        root, attrs["POSITION"].get<size_t>(), parsed.buffer_byte_lengths, gltf_path, "POSITION");
                    if (!pos)
                        return std::unexpected(pos.error());
                    if (pos->component_type != GLTF_COMPONENT_FLOAT || pos->component_count != 3)
                        return make_error(ErrorCode::UNSUPPORTED_FORMAT,
                                          "OPF point cloud POSITION accessor must be VEC3 FLOAT.", gltf_path);

                    const auto next_total = checked_add(total_points, pos->count);
                    if (!next_total || *next_total > MAX_OPF_POINTS)
                        return invalid(gltf_path, "OPF point cloud exceeds maximum point count budget.");
                    total_points = *next_total;
                    parsed.used_buffers.insert(pos->buffer_index);

                    std::optional<GltfAccessorSlice> col;
                    if (const auto c_it = attrs.find("COLOR_0"); c_it != attrs.end() && !c_it->is_null()) {
                        if (!c_it->is_number_unsigned())
                            return invalid(gltf_path, "OPF point cloud COLOR_0 accessor index must be unsigned.");
                        auto c = resolve_gltf_accessor(
                            root, c_it->get<size_t>(), parsed.buffer_byte_lengths, gltf_path, "COLOR_0");
                        if (!c)
                            return std::unexpected(c.error());
                        if (c->count != pos->count)
                            return invalid(gltf_path, "OPF point cloud COLOR_0 count does not match POSITION count.");
                        if ((c->component_count != 3 && c->component_count != 4) ||
                            (c->component_type != GLTF_COMPONENT_UNSIGNED_BYTE &&
                             c->component_type != GLTF_COMPONENT_UNSIGNED_SHORT &&
                             c->component_type != GLTF_COMPONENT_FLOAT)) {
                            return make_error(ErrorCode::UNSUPPORTED_FORMAT,
                                              "OPF point cloud COLOR_0 accessor format is unsupported.", gltf_path);
                        }
                        parsed.used_buffers.insert(c->buffer_index);
                        col = *c;
                    }

                    parsed.primitives.push_back(ResolvedGltfPrimitive{
                        .to_data_world = to_data_world,
                        .position = *pos,
                        .color = col,
                    });
                }
            }

            for (const size_t buf_idx : parsed.used_buffers) {
                const auto& buf_path = parsed.buffer_paths[buf_idx];
                std::error_code ec;
                if (!lfs::core::native_fs::is_regular_file(buf_path, ec)) {
                    return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                                      std::format("OPF point cloud buffer '{}' was not found.",
                                                  lfs::core::path_to_utf8(buf_path.filename())),
                                      buf_path);
                }
                const auto actual_size = lfs::core::native_fs::file_size(buf_path, ec);
                if (ec || actual_size < parsed.buffer_byte_lengths[buf_idx]) {
                    return make_error(ErrorCode::CORRUPTED_DATA,
                                      std::format("OPF point cloud buffer '{}' is truncated.",
                                                  lfs::core::path_to_utf8(buf_path.filename())),
                                      buf_path);
                }
            }
            return parsed;
        }

        [[nodiscard]] std::uint8_t float_color_to_u8(const float v) noexcept {
            return std::isfinite(v)
                       ? static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f))
                       : std::uint8_t{255};
        }

        void read_gltf_rgb(const std::byte* src,
                           const int component_type,
                           std::uint8_t& r,
                           std::uint8_t& g,
                           std::uint8_t& b) noexcept {
            switch (component_type) {
            case GLTF_COMPONENT_UNSIGNED_BYTE: {
                std::uint8_t v[3];
                std::memcpy(v, src, 3);
                r = v[0];
                g = v[1];
                b = v[2];
                return;
            }
            case GLTF_COMPONENT_UNSIGNED_SHORT: {
                std::uint16_t v[3];
                std::memcpy(v, src, sizeof(v));
                r = static_cast<std::uint8_t>((static_cast<std::uint32_t>(v[0]) * 255u + 32767u) / 65535u);
                g = static_cast<std::uint8_t>((static_cast<std::uint32_t>(v[1]) * 255u + 32767u) / 65535u);
                b = static_cast<std::uint8_t>((static_cast<std::uint32_t>(v[2]) * 255u + 32767u) / 65535u);
                return;
            }
            case GLTF_COMPONENT_FLOAT: {
                float v[3];
                std::memcpy(v, src, sizeof(v));
                r = float_color_to_u8(v[0]);
                g = float_color_to_u8(v[1]);
                b = float_color_to_u8(v[2]);
                return;
            }
            default:
                r = g = b = 255;
                return;
            }
        }

        [[nodiscard]] Result<std::vector<std::byte>> read_binary_slice(const std::filesystem::path& file_path,
                                                                       const size_t offset,
                                                                       const size_t byte_length) {
            std::ifstream stream;
            if (!lfs::core::open_file_for_read(file_path, std::ios::in | std::ios::binary, stream))
                return make_error(ErrorCode::READ_FAILURE, "Cannot open OPF point cloud binary buffer.", file_path);
            stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!stream)
                return make_error(ErrorCode::CORRUPTED_DATA, "Failed to seek inside OPF point cloud buffer.", file_path);
            std::vector<std::byte> bytes(byte_length);
            if (byte_length > 0) {
                stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(byte_length));
                if (static_cast<size_t>(stream.gcount()) != byte_length)
                    return make_error(ErrorCode::CORRUPTED_DATA, "OPF point cloud binary buffer is truncated.", file_path);
            }
            return bytes;
        }

        [[nodiscard]] bool has_distinguishing_subpath(const std::filesystem::path& rel) {
            const auto parent = rel.parent_path();
            if (parent.empty() || parent == ".")
                return false;
            std::vector<std::string> parts;
            for (const auto& part : parent) {
                const auto s = detail::normalize_lookup_key(part);
                if (s == "." || s == "..")
                    continue;
                parts.push_back(s);
            }
            return !(parts.empty() || (parts.size() == 1 && parts[0] == "images"));
        }

        [[nodiscard]] std::filesystem::path strip_leading_dots(const std::filesystem::path& rel) {
            std::filesystem::path clean;
            bool started = false;
            for (const auto& part : rel) {
                if (!started && (part == "." || part == ".."))
                    continue;
                started = true;
                clean /= part;
            }
            return clean;
        }

        [[nodiscard]] std::string make_camera_image_name(const std::filesystem::path& resolved_path,
                                                         const std::string& raw_uri,
                                                         const std::filesystem::path& norm_root,
                                                         const std::filesystem::path& norm_images_dir) {
            if (!resolved_path.empty()) {
                const auto norm_img = detail::normalize_absolute_file_path(resolved_path);
                if (!norm_images_dir.empty()) {
                    if (auto rel = detail::strictly_relative_to(norm_img, norm_images_dir); !rel.empty())
                        return lfs::core::path_to_generic_utf8(rel);
                }
                if (!norm_root.empty()) {
                    if (auto rel = detail::strictly_relative_to(norm_img, norm_root); !rel.empty()) {
                        if (detail::normalize_lookup_key(*rel.begin()) == "images") {
                            const auto stripped = rel.lexically_relative(*rel.begin());
                            if (!stripped.empty())
                                return lfs::core::path_to_generic_utf8(stripped);
                        }
                        return lfs::core::path_to_generic_utf8(rel);
                    }
                }
                return lfs::core::path_to_utf8(resolved_path.filename());
            }
            return raw_uri;
        }

        struct CalibratedCameraEntry {
            std::uint64_t id = 0;
            std::uint64_t sensor_id = 0;
            std::array<double, 3> position{0.0, 0.0, 0.0};
            std::array<double, 3> orientation_deg{0.0, 0.0, 0.0};
        };

        struct ParsedCalibratedCameras {
            json document;
            std::unordered_map<std::uint64_t, const json*> sensors_by_id;
            std::vector<CalibratedCameraEntry> cameras;
        };

        [[nodiscard]] Result<ParsedCalibratedCameras> parse_calibrated_cameras(
            const std::filesystem::path& cal_path,
            const LoadOptions& options) {
            auto doc_res = read_opf_json(cal_path, "application/opf-calibrated-cameras+json", "calibrated_cameras");
            if (!doc_res)
                return std::unexpected(doc_res.error());

            ParsedCalibratedCameras parsed;
            parsed.document = std::move(*doc_res);
            const auto& cal_json = parsed.document;

            if (!cal_json.contains("sensors") || !cal_json["sensors"].is_array() ||
                !cal_json.contains("cameras") || !cal_json["cameras"].is_array()) {
                return invalid(cal_path, "OPF calibrated_cameras requires 'sensors' and 'cameras' arrays.");
            }

            for (const auto& s : cal_json["sensors"]) {
                if (!s.is_object())
                    return invalid(cal_path, "OPF calibrated sensor entry must be an object.");
                auto id = required_uint64(s, "id", cal_path, "calibrated sensor");
                if (!id)
                    return std::unexpected(id.error());
                if (!parsed.sensors_by_id.emplace(*id, &s).second)
                    return invalid(cal_path, std::format("OPF calibrated_cameras has duplicate sensor id '{}'.", *id));
            }

            parsed.cameras.reserve(cal_json["cameras"].size());
            std::unordered_set<std::uint64_t> cam_ids;
            for (size_t i = 0; i < cal_json["cameras"].size(); ++i) {
                if ((i % CANCEL_POLL_INTERVAL) == 0)
                    throw_if_load_cancel_requested(options, "OPF calibrated cameras parse cancelled");
                const auto& c = cal_json["cameras"][i];
                if (!c.is_object())
                    return invalid(cal_path, "OPF calibrated camera entry must be an object.");
                auto id = required_uint64(c, "id", cal_path, "calibrated camera");
                auto sid = required_uint64(c, "sensor_id", cal_path, "calibrated camera");
                auto pos = required_finite_array<3>(c, "position", cal_path, "calibrated camera");
                auto ori = required_finite_array<3>(c, "orientation_deg", cal_path, "calibrated camera");
                if (!id)
                    return std::unexpected(id.error());
                if (!sid)
                    return std::unexpected(sid.error());
                if (!pos)
                    return std::unexpected(pos.error());
                if (!ori)
                    return std::unexpected(ori.error());
                if (!cam_ids.insert(*id).second)
                    return invalid(cal_path, std::format("OPF calibrated_cameras has duplicate camera id '{}'.", *id));
                if (!parsed.sensors_by_id.contains(*sid)) {
                    return invalid(cal_path,
                                   std::format("OPF calibrated camera '{}' references unknown sensor '{}'.", *id, *sid));
                }
                parsed.cameras.push_back(CalibratedCameraEntry{*id, *sid, *pos, *ori});
            }
            if (parsed.cameras.empty()) {
                return make_error(ErrorCode::EMPTY_DATASET,
                                  "OPF calibrated_cameras contains no calibrated cameras.", cal_path);
            }
            return parsed;
        }

        struct ParsedInputSensors {
            json document;
            std::unordered_map<std::uint64_t, const json*> sensors_by_id;
        };

        [[nodiscard]] Result<ParsedInputSensors> parse_input_sensors(const std::filesystem::path& input_path) {
            auto doc_res = read_opf_json(input_path, "application/opf-input-cameras+json", "input_cameras");
            if (!doc_res)
                return std::unexpected(doc_res.error());

            ParsedInputSensors parsed;
            parsed.document = std::move(*doc_res);
            const auto& in_json = parsed.document;
            if (!in_json.contains("sensors") || !in_json["sensors"].is_array())
                return invalid(input_path, "OPF input_cameras requires a 'sensors' array.");
            for (const auto& s : in_json["sensors"]) {
                if (!s.is_object())
                    return invalid(input_path, "OPF input sensor entry must be an object.");
                auto id = required_uint64(s, "id", input_path, "input sensor");
                if (!id)
                    return std::unexpected(id.error());
                if (!parsed.sensors_by_id.emplace(*id, &s).second)
                    return invalid(input_path, std::format("OPF input_cameras has duplicate sensor id '{}'.", *id));
            }
            return parsed;
        }

        [[nodiscard]] Result<std::unordered_map<std::uint64_t, std::string>> parse_camera_list_uris(
            const std::filesystem::path& list_path) {
            auto list_json_res = read_opf_json(list_path, "application/opf-camera-list+json", "camera_list");
            if (!list_json_res)
                return std::unexpected(list_json_res.error());
            const auto& list_json = *list_json_res;
            if (!list_json.contains("cameras") || !list_json["cameras"].is_array())
                return invalid(list_path, "OPF camera_list requires a 'cameras' array.");

            std::unordered_map<std::uint64_t, std::string> uri_by_id;
            uri_by_id.reserve(list_json["cameras"].size());
            for (const auto& entry : list_json["cameras"]) {
                if (!entry.is_object())
                    return invalid(list_path, "OPF camera_list entry must be a JSON object.");
                auto id = required_uint64(entry, "id", list_path, "camera_list entry");
                auto uri = required_string(entry, "uri", list_path, "camera_list entry");
                if (!id)
                    return std::unexpected(id.error());
                if (!uri)
                    return std::unexpected(uri.error());
                if (!uri_by_id.emplace(*id, std::move(*uri)).second)
                    return invalid(list_path, std::format("OPF camera_list has duplicate camera id '{}'.", *id));
            }
            return uri_by_id;
        }

        struct ResolvedImage {
            std::string uri;
            std::filesystem::path path;
            bool has_image = false;
        };

        struct ResolvedSensor {
            std::uint32_t compact_id = 0;
            int width = 0;
            int height = 0;
            ParsedInternals internals;
        };

        [[nodiscard]] Result<std::unordered_map<std::uint64_t, ResolvedSensor>> resolve_used_sensors(
            const std::vector<CalibratedCameraEntry>& cal_cameras,
            const std::vector<ResolvedImage>& resolved_images,
            const std::unordered_map<std::uint64_t, const json*>& cal_sensor_json,
            const std::unordered_map<std::uint64_t, const json*>& input_sensor_json,
            const std::filesystem::path& project_path,
            const std::filesystem::path& cal_path,
            const std::filesystem::path& input_path,
            std::vector<std::string>& warnings) {

            std::unordered_map<std::uint64_t, std::vector<size_t>> image_indices_by_sensor;
            for (size_t i = 0; i < cal_cameras.size(); ++i) {
                if (resolved_images[i].has_image)
                    image_indices_by_sensor[cal_cameras[i].sensor_id].push_back(i);
            }

            std::unordered_map<std::uint64_t, ResolvedSensor> resolved_sensors;
            std::uint32_t next_compact_id = 0;
            bool warned_input_fallback = false;

            for (const auto& cam : cal_cameras) {
                if (resolved_sensors.contains(cam.sensor_id))
                    continue;
                const json* cal_s = cal_sensor_json.at(cam.sensor_id);
                const auto in_it = input_sensor_json.find(cam.sensor_id);
                const json* in_s = in_it != input_sensor_json.end() ? in_it->second : nullptr;

                int width = 0;
                int height = 0;
                if (cal_s->contains("image_size_px") && !(*cal_s)["image_size_px"].is_null()) {
                    auto sz = parse_image_size_px(*cal_s, cal_path, "calibrated sensor");
                    if (!sz)
                        return std::unexpected(sz.error());
                    width = (*sz)[0];
                    height = (*sz)[1];
                } else if (in_s && in_s->contains("image_size_px") && !(*in_s)["image_size_px"].is_null()) {
                    auto sz = parse_image_size_px(*in_s, input_path, "input sensor");
                    if (!sz)
                        return std::unexpected(sz.error());
                    width = (*sz)[0];
                    height = (*sz)[1];
                } else if (const auto img_list_it = image_indices_by_sensor.find(cam.sensor_id);
                           img_list_it != image_indices_by_sensor.end()) {
                    for (const size_t img_idx : img_list_it->second) {
                        try {
                            auto [iw, ih, ic] = lfs::core::get_image_info(resolved_images[img_idx].path);
                            if (iw > 0 && ih > 0 &&
                                static_cast<std::uint64_t>(iw) * static_cast<std::uint64_t>(ih) <=
                                    static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
                                width = iw;
                                height = ih;
                                break;
                            }
                        } catch (const std::exception& e) {
                            LOG_DEBUG("OPF sensor {} dimension probe failed for '{}': {}",
                                      cam.sensor_id, lfs::core::path_to_utf8(resolved_images[img_idx].path), e.what());
                        }
                    }
                }
                if (width <= 0 || height <= 0) {
                    return invalid(project_path,
                                   std::format("OPF sensor '{}' image dimensions could not be determined.", cam.sensor_id));
                }

                const json* intr_json = nullptr;
                std::filesystem::path intr_source_path = cal_path;
                if (const auto cal_intr = cal_s->find("internals");
                    cal_intr != cal_s->end() && !cal_intr->is_null()) {
                    intr_json = &*cal_intr;
                } else if (in_s) {
                    if (const auto in_intr = in_s->find("internals");
                        in_intr != in_s->end() && !in_intr->is_null()) {
                        intr_json = &*in_intr;
                        intr_source_path = input_path;
                        if (!warned_input_fallback) {
                            warned_input_fallback = true;
                            warnings.emplace_back(
                                "OPF calibrated_cameras sensor omitted internals; fell back to input_cameras intrinsics.");
                        }
                    }
                }
                if (!intr_json) {
                    return invalid(project_path,
                                   std::format("OPF sensor '{}' has no camera internals.", cam.sensor_id));
                }

                auto parsed_intr = parse_sensor_internals(*intr_json, width, height, intr_source_path);
                if (!parsed_intr)
                    return std::unexpected(parsed_intr.error());

                resolved_sensors.emplace(cam.sensor_id, ResolvedSensor{
                                                            .compact_id = next_compact_id++,
                                                            .width = width,
                                                            .height = height,
                                                            .internals = *parsed_intr,
                                                        });
            }
            return resolved_sensors;
        }

        struct ConvertedExtrinsics {
            std::array<float, 9> r_w2c{};
            std::array<float, 3> t_w2c{};
            std::array<double, 3> center_data{};
        };

        [[nodiscard]] Result<ConvertedExtrinsics> convert_extrinsics(const CalibratedCameraEntry& cam,
                                                                     const std::filesystem::path& err_path) {
            constexpr double d2r = std::numbers::pi / 180.0;
            const double w = cam.orientation_deg[0] * d2r;
            const double p = cam.orientation_deg[1] * d2r;
            const double k = cam.orientation_deg[2] * d2r;
            const double co = std::cos(w), so = std::sin(w);
            const double cp = std::cos(p), sp = std::sin(p);
            const double ck = std::cos(k), sk = std::sin(k);

            // OPF R_opk = Rx(omega) * Ry(phi) * Rz(kappa) (OPF camera-to-canonical, +X right/+Y up/-Z fwd).
            const double r00 = cp * ck, r01 = -cp * sk, r02 = sp;
            const double r10 = co * sk + so * sp * ck, r11 = co * ck - so * sp * sk, r12 = -so * cp;
            const double r20 = so * sk - co * sp * ck, r21 = so * ck + co * sp * sk, r22 = co * cp;

            // COLMAP/LichtFeld camera axes (+X right/+Y down/+Z fwd): R_w2c_opf = diag(1,-1,-1) * R_opk^T.
            const double w00 = r00, w01 = r10, w02 = r20;
            const double w10 = -r01, w11 = -r11, w12 = -r21;
            const double w20 = -r02, w21 = -r12, w22 = -r22;

            // World basis OPF Z-up -> LichtFeld data-world Y-down: X_data = (x, -z, +y), so R_w2c_data = R_w2c_opf * M^T.
            const std::array<double, 9> r_data = {
                w00,
                -w02,
                w01,
                w10,
                -w12,
                w11,
                w20,
                -w22,
                w21,
            };
            const std::array<double, 3> c_data = {cam.position[0], -cam.position[2], cam.position[1]};
            const std::array<double, 3> t_data = {
                -(r_data[0] * c_data[0] + r_data[1] * c_data[1] + r_data[2] * c_data[2]),
                -(r_data[3] * c_data[0] + r_data[4] * c_data[1] + r_data[5] * c_data[2]),
                -(r_data[6] * c_data[0] + r_data[7] * c_data[1] + r_data[8] * c_data[2]),
            };

            ConvertedExtrinsics out;
            out.center_data = c_data;
            for (size_t i = 0; i < 9; ++i) {
                if (!std::isfinite(r_data[i]))
                    return invalid(err_path, std::format("OPF camera '{}' produced non-finite rotation.", cam.id));
                out.r_w2c[i] = static_cast<float>(r_data[i]);
            }
            for (size_t i = 0; i < 3; ++i) {
                if (!std::isfinite(t_data[i]) || std::abs(t_data[i]) > std::numeric_limits<float>::max())
                    return invalid(err_path, std::format("OPF camera '{}' produced non-finite translation.", cam.id));
                out.t_w2c[i] = static_cast<float>(t_data[i]);
            }
            return out;
        }

        // Resolve OPF camera_list image URIs, supporting --images overrides and relocated absolute URIs
        // while preventing cross-subfolder basename misbinding on relative paths.
        struct ImageResolver {
            std::filesystem::path list_dir;
            std::filesystem::path root_dir;
            std::filesystem::path custom_images_dir;
            CancelCallback cancel_requested;
            std::optional<RecursiveFileCache> root_cache;
            std::optional<RecursiveFileCache> custom_cache;

            ImageResolver(std::filesystem::path list_d,
                          std::filesystem::path root_d,
                          const LoadOptions& options)
                : list_dir(std::move(list_d)),
                  root_dir(std::move(root_d)),
                  cancel_requested(options.cancel_requested) {
                if (!options.images_folder.empty() && options.images_folder != "images") {
                    const auto cfg = lfs::core::utf8_to_path(options.images_folder);
                    if (cfg.is_absolute()) {
                        custom_images_dir = cfg.lexically_normal();
                    } else if (safe_is_directory(root_dir / cfg)) {
                        custom_images_dir = (root_dir / cfg).lexically_normal();
                    } else if (safe_is_directory(cfg)) {
                        custom_images_dir = cfg.lexically_normal();
                    } else {
                        custom_images_dir = (root_dir / cfg).lexically_normal();
                    }
                }
            }

            [[nodiscard]] std::pair<std::filesystem::path, bool> resolve(const std::string& raw_uri) {
                const std::string decoded = decode_uri_path(raw_uri);
                if (decoded.empty() || decoded.find('\0') != std::string::npos)
                    return {{}, false};

                std::string normalized = decoded;
                std::replace(normalized.begin(), normalized.end(), '\\', '/');
                const auto rel_path = lfs::core::utf8_to_path(normalized);
                const bool is_abs = rel_path.is_absolute() || rel_path.has_root_directory() ||
                                    rel_path.has_root_name() || has_windows_drive_prefix(normalized) ||
                                    iequals_prefix(raw_uri, "file://");
                const auto rel_norm = is_abs ? std::filesystem::path{} : rel_path.lexically_normal();
                const auto clean_suffix = is_abs ? std::filesystem::path{} : strip_leading_dots(rel_norm);
                const bool has_subpath = !is_abs && has_distinguishing_subpath(rel_norm);

                // 1. Explicit custom --images folder override (works for both relative and absolute URIs).
                if (!custom_images_dir.empty()) {
                    const auto stripped_images =
                        !clean_suffix.empty() && detail::normalize_lookup_key(*clean_suffix.begin()) == "images"
                            ? clean_suffix.lexically_relative(*clean_suffix.begin())
                            : std::filesystem::path{};
                    for (const auto& candidate : {clean_suffix, stripped_images}) {
                        if (candidate.empty())
                            continue;
                        const auto by_rel = (custom_images_dir / candidate).lexically_normal();
                        if (safe_is_regular_file(by_rel))
                            return {by_rel, true};
                    }
                    if (!custom_cache && safe_is_directory(custom_images_dir))
                        custom_cache.emplace(custom_images_dir, cancel_requested);
                    if (custom_cache) {
                        for (const auto& candidate : {clean_suffix, stripped_images}) {
                            if (candidate.empty())
                                continue;
                            if (auto hit = custom_cache->lookup_exact(candidate); hit.found())
                                return {std::move(hit.path), true};
                        }
                        // Unique basename lookup inside explicit --images override (rejects ambiguous basenames).
                        if (auto hit = custom_cache->lookup(rel_path.filename()); hit.found())
                            return {std::move(hit.path), true};
                    }
                }

                // 2. Absolute local URI: check exact path first, then relocated images/ fallback.
                if (is_abs) {
                    const auto abs_norm = rel_path.lexically_normal();
                    if (safe_is_regular_file(abs_norm))
                        return {abs_norm, true};
                    const auto relocated = (root_dir / "images" / rel_path.filename()).lexically_normal();
                    if (safe_is_regular_file(relocated))
                        return {relocated, true};
                    if (!root_cache && safe_is_directory(root_dir))
                        root_cache.emplace(root_dir, cancel_requested);
                    if (root_cache) {
                        if (auto hit = root_cache->lookup(rel_path.filename()); hit.found())
                            return {std::move(hit.path), true};
                    }
                    return {abs_norm, false};
                }

                // 3. Relative to camera_list.json's parent directory (per OPF spec)
                const auto from_list = (list_dir / rel_path).lexically_normal();
                if (safe_is_regular_file(from_list))
                    return {from_list, true};

                // 4. Relative to project.opf's parent directory
                const auto from_root = (root_dir / rel_path).lexically_normal();
                if (safe_is_regular_file(from_root))
                    return {from_root, true};

                // 5. Flat images/ folder when URI has no distinguishing subfolder
                if (!has_subpath) {
                    const auto from_images = (root_dir / "images" / rel_path.filename()).lexically_normal();
                    if (safe_is_regular_file(from_images))
                        return {from_images, true};
                }

                // 6. Lazy case-insensitive recursive cache (exact subpath match; bare filename only if flat)
                if (!root_cache && safe_is_directory(root_dir))
                    root_cache.emplace(root_dir, cancel_requested);
                if (root_cache) {
                    if (!clean_suffix.empty()) {
                        if (auto hit = root_cache->lookup_exact(clean_suffix); hit.found())
                            return {std::move(hit.path), true};
                    }
                    if (!has_subpath) {
                        if (auto hit = root_cache->lookup(rel_path.filename()); hit.found())
                            return {std::move(hit.path), true};
                    }
                }

                return {from_list, false};
            }
        };

    } // namespace

    Result<OpfDataset> read_opf_dataset(const std::filesystem::path& project_path,
                                        const LoadOptions& options) {
        throw_if_load_cancel_requested(options, "OPF project load cancelled");

        auto project_res = read_project_resources(project_path);
        if (!project_res)
            return std::unexpected(project_res.error());
        auto& proj = *project_res;

        if (!proj.camera_list || !proj.calibrated_cameras) {
            return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                              "OPF project requires 'camera_list' and 'calibration' (calibrated_cameras) items.",
                              project_path);
        }

        for (const auto* req : {&*proj.camera_list, &*proj.calibrated_cameras}) {
            if (!safe_is_regular_file(req->resolved_path)) {
                return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                                  std::format("OPF resource '{}' was not found.", req->uri),
                                  req->resolved_path);
            }
        }
        if (proj.input_cameras && !safe_is_regular_file(proj.input_cameras->resolved_path)) {
            return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                              std::format("OPF input_cameras resource '{}' was not found.", proj.input_cameras->uri),
                              proj.input_cameras->resolved_path);
        }
        if (proj.scene_reference_frame && !safe_is_regular_file(proj.scene_reference_frame->resolved_path)) {
            return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                              std::format("OPF scene_reference_frame resource '{}' was not found.",
                                          proj.scene_reference_frame->uri),
                              proj.scene_reference_frame->resolved_path);
        }

        // 1. Parse calibrated cameras first so we only resolve images & sensors actually referenced.
        const auto& cal_path = proj.calibrated_cameras->resolved_path;
        auto cal_res = parse_calibrated_cameras(cal_path, options);
        if (!cal_res)
            return std::unexpected(cal_res.error());
        const auto& cal = *cal_res;

        // 2. Parse optional input_cameras.json for sensor dimensions and fallback internals.
        std::optional<ParsedInputSensors> input_sensors;
        std::filesystem::path input_path;
        if (proj.input_cameras) {
            input_path = proj.input_cameras->resolved_path;
            auto in_res = parse_input_sensors(input_path);
            if (!in_res)
                return std::unexpected(in_res.error());
            input_sensors = std::move(*in_res);
        }

        // 3. Parse camera_list.json and resolve image paths only for calibrated cameras.
        const auto& list_path = proj.camera_list->resolved_path;
        auto uri_map_res = parse_camera_list_uris(list_path);
        if (!uri_map_res)
            return std::unexpected(uri_map_res.error());
        const auto& uri_by_id = *uri_map_res;

        OpfDataset dataset;
        dataset.warnings = std::move(proj.warnings);
        if (uri_by_id.size() > cal.cameras.size()) {
            const auto msg = std::format("OPF project has {} uncalibrated camera(s); importing {} calibrated camera(s).",
                                         uri_by_id.size() - cal.cameras.size(), cal.cameras.size());
            LOG_INFO("{}", msg);
            dataset.warnings.push_back(msg);
        }

        ImageResolver resolver(parent_dir_or_dot(list_path), proj.root_dir, options);
        std::vector<ResolvedImage> resolved_images(cal.cameras.size());
        std::vector<std::string> missing_images;

        for (size_t i = 0; i < cal.cameras.size(); ++i) {
            if ((i % CANCEL_POLL_INTERVAL) == 0)
                throw_if_load_cancel_requested(options, "OPF image URI resolution cancelled");
            const auto it = uri_by_id.find(cal.cameras[i].id);
            if (it == uri_by_id.end()) {
                return invalid(project_path,
                               std::format("OPF calibrated camera '{}' is missing from camera_list.", cal.cameras[i].id));
            }
            auto [resolved_path, has_image] = resolver.resolve(it->second);
            if (!has_image)
                missing_images.push_back(it->second);
            resolved_images[i] = ResolvedImage{it->second, std::move(resolved_path), has_image};
        }

        if (missing_images.size() == cal.cameras.size()) {
            return make_error(ErrorCode::EMPTY_DATASET,
                              format_all_dataset_images_missing_message(
                                  missing_images, lfs::core::path_to_utf8(proj.root_dir)),
                              proj.root_dir);
        }

        // 4. Resolve and validate ONLY sensors referenced by calibrated cameras.
        static const std::unordered_map<std::uint64_t, const json*> kEmptySensors;
        auto sensors_res = resolve_used_sensors(
            cal.cameras, resolved_images, cal.sensors_by_id,
            input_sensors ? input_sensors->sensors_by_id : kEmptySensors,
            project_path, cal_path, input_path, dataset.warnings);
        if (!sensors_res)
            return std::unexpected(sensors_res.error());
        const auto& resolved_sensors = *sensors_res;

        // 5. Parse optional georeference and validate optional point-cloud manifest.
        if (proj.scene_reference_frame) {
            auto georef = read_scene_reference_frame(proj.scene_reference_frame->resolved_path);
            if (!georef)
                return std::unexpected(georef.error());
            dataset.georeference = std::move(*georef);
        }

        if (proj.point_cloud) {
            if (!safe_is_regular_file(proj.point_cloud->resolved_path)) {
                return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                                  std::format("OPF point cloud '{}' was not found.", proj.point_cloud->uri),
                                  proj.point_cloud->resolved_path);
            }
            dataset.point_cloud_path = proj.point_cloud->resolved_path;
            dataset.point_cloud_is_sparse = proj.point_cloud_is_sparse;
            if (options.validate_only) {
                auto valid_pc = parse_gltf_manifest(proj.point_cloud->resolved_path, options, nullptr);
                if (!valid_pc)
                    return std::unexpected(valid_pc.error());
            }
        }

        // 6. Convert extrinsics (and allocate CameraData tensors unless validate_only).
        const auto norm_root = normalize_absolute_dir_path(proj.root_dir);
        const auto norm_images = resolver.custom_images_dir.empty()
                                     ? normalize_absolute_dir_path(proj.root_dir / "images")
                                     : normalize_absolute_dir_path(resolver.custom_images_dir);

        if (!options.validate_only)
            dataset.cameras.reserve(cal.cameras.size());

        double center_sum[3] = {0.0, 0.0, 0.0};
        for (size_t i = 0; i < cal.cameras.size(); ++i) {
            if ((i % CANCEL_POLL_INTERVAL) == 0)
                throw_if_load_cancel_requested(options, "OPF camera assembly cancelled");

            auto extr = convert_extrinsics(cal.cameras[i], cal_path);
            if (!extr)
                return std::unexpected(extr.error());
            center_sum[0] += extr->center_data[0];
            center_sum[1] += extr->center_data[1];
            center_sum[2] += extr->center_data[2];

            if (options.validate_only)
                continue;

            const auto& sensor = resolved_sensors.at(cal.cameras[i].sensor_id);
            const auto& img = resolved_images[i];

            CameraData data;
            data._camera_ID = sensor.compact_id;
            data._R = Tensor::from_vector(
                std::vector<float>(extr->r_w2c.begin(), extr->r_w2c.end()), {3, 3}, Device::CPU);
            data._T = Tensor::from_vector(
                std::vector<float>(extr->t_w2c.begin(), extr->t_w2c.end()), {3}, Device::CPU);
            data._focal_x = sensor.internals.focal_px;
            data._focal_y = sensor.internals.focal_px;
            data._center_x = sensor.internals.cx;
            data._center_y = sensor.internals.cy;
            data._width = sensor.width;
            data._height = sensor.height;
            data._camera_model_type = CameraModelType::PINHOLE;
            data._image_path = img.path;
            data._has_image = img.has_image;
            data._image_name = make_camera_image_name(img.path, img.uri, norm_root, norm_images);

            if (sensor.internals.has_distortion) {
                data._radial_distortion = Tensor::from_vector(
                    std::vector<float>(sensor.internals.radial.begin(), sensor.internals.radial.end()),
                    {3}, Device::CPU);
                data._tangential_distortion = Tensor::from_vector(
                    std::vector<float>(sensor.internals.tangential.begin(), sensor.internals.tangential.end()),
                    {2}, Device::CPU);
            } else {
                data._radial_distortion = Tensor::empty({0}, Device::CPU, DataType::Float32);
                data._tangential_distortion = Tensor::empty({0}, Device::CPU, DataType::Float32);
            }

            dataset.cameras.push_back(std::move(data));
        }

        const double inv_n = 1.0 / static_cast<double>(cal.cameras.size());
        dataset.scene_center = Tensor::from_vector(
            std::vector<float>{
                static_cast<float>(center_sum[0] * inv_n),
                static_cast<float>(center_sum[1] * inv_n),
                static_cast<float>(center_sum[2] * inv_n)},
            {3}, Device::CPU);

        return dataset;
    }

    Result<PointCloud> read_opf_point_cloud(const std::filesystem::path& gltf_path,
                                            const LoadOptions& options,
                                            std::vector<std::string>* warnings) {
        auto parsed_res = parse_gltf_manifest(gltf_path, options, warnings);
        if (!parsed_res)
            return std::unexpected(parsed_res.error());
        const auto& parsed = *parsed_res;

        size_t total_points = 0;
        for (const auto& prim : parsed.primitives)
            total_points += prim.position.count;
        if (total_points == 0)
            return PointCloud{};

        std::vector<float> positions;
        std::vector<std::uint8_t> colors;
        positions.reserve(total_points * 3);
        colors.reserve(total_points * 3);

        size_t dropped_non_finite = 0;
        for (const auto& prim : parsed.primitives) {
            throw_if_load_cancel_requested(options, "OPF point cloud read cancelled");
            const size_t count = prim.position.count;
            if (count == 0)
                continue;

            std::vector<std::byte> pos_bytes;
            std::vector<std::byte> col_bytes;
            const std::byte* pos_base = nullptr;
            const std::byte* col_base = nullptr;

            // Read once when POSITION and COLOR_0 are interleaved in the same buffer.
            const bool share_buffer = prim.color && prim.color->buffer_index == prim.position.buffer_index;
            bool read_combined = false;
            if (share_buffer) {
                const size_t pos_end = prim.position.byte_offset + prim.position.read_length;
                const size_t col_end = prim.color->byte_offset + prim.color->read_length;
                const size_t min_off = std::min(prim.position.byte_offset, prim.color->byte_offset);
                const size_t max_end = std::max(pos_end, col_end);
                const size_t combined_len = max_end - min_off;
                if (combined_len <= prim.position.read_length + prim.color->read_length) {
                    auto combined = read_binary_slice(
                        parsed.buffer_paths[prim.position.buffer_index], min_off, combined_len);
                    if (!combined)
                        return std::unexpected(combined.error());
                    pos_bytes = std::move(*combined);
                    pos_base = pos_bytes.data() + (prim.position.byte_offset - min_off);
                    col_base = pos_bytes.data() + (prim.color->byte_offset - min_off);
                    read_combined = true;
                }
            }
            if (!read_combined) {
                auto pos_res = read_binary_slice(
                    parsed.buffer_paths[prim.position.buffer_index],
                    prim.position.byte_offset,
                    prim.position.read_length);
                if (!pos_res)
                    return std::unexpected(pos_res.error());
                pos_bytes = std::move(*pos_res);
                pos_base = pos_bytes.data();

                if (prim.color) {
                    auto col_res = read_binary_slice(
                        parsed.buffer_paths[prim.color->buffer_index],
                        prim.color->byte_offset,
                        prim.color->read_length);
                    if (!col_res)
                        return std::unexpected(col_res.error());
                    col_bytes = std::move(*col_res);
                    col_base = col_bytes.data();
                }
            }

            for (size_t i = 0; i < count; ++i) {
                if ((i & 65535u) == 0)
                    throw_if_load_cancel_requested(options, "OPF point cloud transform cancelled");

                float raw_xyz[3];
                std::memcpy(raw_xyz, pos_base + i * prim.position.byte_stride, sizeof(raw_xyz));
                if (!std::isfinite(raw_xyz[0]) || !std::isfinite(raw_xyz[1]) || !std::isfinite(raw_xyz[2])) {
                    ++dropped_non_finite;
                    continue;
                }

                const glm::dvec4 p = prim.to_data_world * glm::dvec4(raw_xyz[0], raw_xyz[1], raw_xyz[2], 1.0);
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
                    std::abs(p.x) > std::numeric_limits<float>::max() ||
                    std::abs(p.y) > std::numeric_limits<float>::max() ||
                    std::abs(p.z) > std::numeric_limits<float>::max()) {
                    ++dropped_non_finite;
                    continue;
                }

                positions.push_back(static_cast<float>(p.x));
                positions.push_back(static_cast<float>(p.y));
                positions.push_back(static_cast<float>(p.z));

                std::uint8_t r = 255, g = 255, b = 255;
                if (prim.color && col_base) {
                    read_gltf_rgb(col_base + i * prim.color->byte_stride, prim.color->component_type, r, g, b);
                }
                colors.push_back(r);
                colors.push_back(g);
                colors.push_back(b);
            }
        }

        if (dropped_non_finite > 0) {
            const auto msg = std::format("OPF point cloud skipped {} point(s) with non-finite coordinates.",
                                         dropped_non_finite);
            LOG_WARN("{}", msg);
            if (warnings)
                warnings->push_back(msg);
        }

        const size_t valid_count = positions.size() / 3;
        if (valid_count == 0)
            return PointCloud{};

        Tensor means = Tensor::from_vector(positions, {valid_count, size_t{3}}, Device::CPU);
        Tensor colors_tensor = Tensor::empty({valid_count, size_t{3}}, Device::CPU, DataType::UInt8);
        std::memcpy(colors_tensor.data_ptr(), colors.data(), colors.size());
        PointCloud cloud(std::move(means), std::move(colors_tensor));
        cloud.render_cache_revision = 1;
        return cloud;
    }

    std::vector<std::pair<std::filesystem::path, std::string>>
    collect_embeddable_files(const std::filesystem::path& project_or_dir,
                             const std::string& images_folder) {
        std::vector<std::pair<std::filesystem::path, std::string>> files;
        try {
            std::vector<std::filesystem::path> project_files;
            if (safe_is_regular_file(project_or_dir)) {
                if (!detail::has_opf_extension(project_or_dir))
                    return files;
                project_files.push_back(project_or_dir);
            } else if (safe_is_directory(project_or_dir)) {
                std::error_code ec;
                for (std::filesystem::directory_iterator it(lfs::core::native_fs::traversal_path(project_or_dir), ec), end;
                     !ec && it != end; it.increment(ec)) {
                    std::error_code file_ec;
                    if (!it->is_regular_file(file_ec) || file_ec)
                        continue;
                    const auto entry = lfs::core::native_fs::entry_path(project_or_dir, it->path());
                    if (lfs::core::path_to_utf8(entry.filename()).starts_with("._"))
                        continue;
                    if (detail::has_opf_extension(entry))
                        project_files.push_back(entry);
                }
                std::ranges::sort(project_files);
            }
            if (project_files.empty())
                return files;

            // Anchor returned paths to the caller's root directory spelling so lexically_relative(root)
            // always produces a clean relative path without ".." or empty segments.
            const auto anchor_root =
                safe_is_directory(project_or_dir) ? project_or_dir : parent_dir_or_dot(project_or_dir);
            const auto norm_root = normalize_absolute_dir_path(anchor_root);
            size_t skipped_outside = 0;

            const auto add_contained = [&](const std::filesystem::path& p, const char* kind) {
                if (p.empty() || !safe_is_regular_file(p))
                    return;
                const auto rel = detail::strictly_relative_to(detail::normalize_absolute_file_path(p), norm_root);
                if (!rel.empty()) {
                    files.emplace_back((anchor_root / rel).lexically_normal(), kind);
                } else {
                    ++skipped_outside;
                }
            };

            LoadOptions resolve_opts;
            if (!images_folder.empty() && images_folder != ".")
                resolve_opts.images_folder = images_folder;

            for (const auto& opf_path : project_files) {
                auto proj = read_project_resources(opf_path);
                if (!proj)
                    continue;

                add_contained(opf_path, "meta");
                if (proj->scene_reference_frame)
                    add_contained(proj->scene_reference_frame->resolved_path, "meta");
                if (proj->camera_list)
                    add_contained(proj->camera_list->resolved_path, "meta");
                if (proj->input_cameras)
                    add_contained(proj->input_cameras->resolved_path, "meta");
                if (proj->calibrated_cameras)
                    add_contained(proj->calibrated_cameras->resolved_path, "sparse");

                if (proj->point_cloud && safe_is_regular_file(proj->point_cloud->resolved_path)) {
                    add_contained(proj->point_cloud->resolved_path, "sparse");
                    if (auto gltf = parse_gltf_manifest(proj->point_cloud->resolved_path, {}, nullptr)) {
                        for (const size_t buf_idx : gltf->used_buffers)
                            add_contained(gltf->buffer_paths[buf_idx], "sparse");
                    }
                }

                // Embed only calibrated camera images (not uncalibrated shots).
                if (proj->camera_list && proj->calibrated_cameras) {
                    auto cal = parse_calibrated_cameras(proj->calibrated_cameras->resolved_path, {});
                    auto uris = parse_camera_list_uris(proj->camera_list->resolved_path);
                    if (cal && uris) {
                        ImageResolver resolver(parent_dir_or_dot(proj->camera_list->resolved_path), proj->root_dir,
                                               resolve_opts);
                        for (const auto& cam : cal->cameras) {
                            const auto it = uris->find(cam.id);
                            if (it == uris->end())
                                continue;
                            if (auto [img_path, has_img] = resolver.resolve(it->second); has_img)
                                add_contained(img_path, "image");
                        }
                    }
                }
            }

            if (skipped_outside > 0) {
                LOG_WARN("Skipped {} OPF asset(s) outside '{}' during dataset embedding.",
                         skipped_outside, lfs::core::path_to_utf8(norm_root));
            }
        } catch (const std::exception& e) {
            LOG_WARN("Failed to collect embeddable OPF files for '{}': {}",
                     lfs::core::path_to_utf8(project_or_dir), e.what());
        }
        return files;
    }

} // namespace lfs::io::opf
