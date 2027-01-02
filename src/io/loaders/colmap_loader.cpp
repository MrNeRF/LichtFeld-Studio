/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/loaders/colmap_loader.hpp"
#include "core/camera.hpp"
#include "core/error_reporter.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "formats/colmap.hpp"
#include "formats/ply.hpp"
#include "io/error.hpp"
#include "io/filesystem_utils.hpp"
#include "io/loaders/loader_utils.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace lfs::io {

    // Import types from lfs::core for convenience
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::PointCloud;
    using lfs::core::Tensor;

    namespace {
        Tensor to_cpu_u8_colors(const Tensor& colors, const size_t count) {
            if (!colors.is_valid() || colors.ndim() != 2 || colors.size(0) != count || colors.size(1) != 3) {
                return Tensor::full({count, 3}, uint8_t{255}, Device::CPU, DataType::UInt8);
            }
            if (colors.device() == Device::CPU && colors.dtype() == DataType::UInt8 && colors.is_contiguous()) {
                return colors;
            }
            Tensor cpu = colors.device() == Device::CPU ? colors : colors.cpu();
            if (cpu.dtype() == DataType::UInt8) {
                return cpu.contiguous();
            }
            return (cpu.to(DataType::Float32) * 255.0f).clamp(0.0f, 255.0f).to(DataType::UInt8).contiguous();
        }

        std::string to_lower_ascii(std::string value) {
            for (char& ch : value) {
                if (ch >= 'A' && ch <= 'Z')
                    ch = static_cast<char>(ch - 'A' + 'a');
            }
            return value;
        }

        std::optional<std::string> sha256_file_hex(const std::filesystem::path& path) {
            std::ifstream stream;
            if (!lfs::core::open_file_for_read(path, std::ios::binary, stream))
                return std::nullopt;
            EVP_MD_CTX* ctx = EVP_MD_CTX_new();
            if (!ctx)
                return std::nullopt;
            struct CtxGuard {
                EVP_MD_CTX* p;
                ~CtxGuard() { EVP_MD_CTX_free(p); }
            } guard{ctx};
            if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1)
                return std::nullopt;
            std::array<char, 65536> buf{};
            while (stream) {
                stream.read(buf.data(), static_cast<std::streamsize>(buf.size()));
                const std::streamsize got = stream.gcount();
                if (got > 0 && EVP_DigestUpdate(ctx, buf.data(), static_cast<size_t>(got)) != 1)
                    return std::nullopt;
            }
            if (!stream.eof() && stream.fail())
                return std::nullopt;
            std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
            unsigned int digest_len = 0;
            if (EVP_DigestFinal_ex(ctx, digest.data(), &digest_len) != 1 || digest_len != 32)
                return std::nullopt;
            constexpr char kHex[] = "0123456789abcdef";
            std::string hex;
            hex.reserve(64);
            for (unsigned int i = 0; i < digest_len; ++i) {
                hex.push_back(kHex[digest[i] >> 4]);
                hex.push_back(kHex[digest[i] & 0x0f]);
            }
            return hex;
        }

        struct SeedSidecarValidation {
            bool ok = true;
            std::string reject_reason;
            std::vector<std::string> warnings;
        };

        SeedSidecarValidation validate_surface_seeds_sidecar(
            const std::filesystem::path& seeds_ply_path,
            const size_t ply_vertex_count,
            const size_t loaded_camera_count) {
            SeedSidecarValidation out;
            const auto json_path = seeds_ply_path.parent_path() / "surface_seeds.json";
            if (!lfs::core::native_fs::exists(json_path))
                return out;

            std::ifstream file;
            if (!lfs::core::open_file_for_read(json_path, std::ios::binary, file)) {
                out.ok = false;
                out.reject_reason = "surface_seeds.json exists but cannot be opened (fail-closed)";
                return out;
            }
            const nlohmann::json doc = nlohmann::json::parse(file, nullptr, /*allow_exceptions=*/false);
            if (doc.is_discarded() || !doc.is_object()) {
                out.ok = false;
                out.reject_reason = "surface_seeds.json is malformed or not a JSON object (fail-closed)";
                return out;
            }

            const nlohmann::json* prov =
                (doc.contains("provenance") && doc["provenance"].is_object()) ? &doc["provenance"] : nullptr;
            const nlohmann::json* stats =
                (doc.contains("stats") && doc["stats"].is_object())
                    ? &doc["stats"]
                    : ((doc.contains("counts") && doc["counts"].is_object()) ? &doc["counts"] : nullptr);
            const nlohmann::json* opts_j =
                (doc.contains("options") && doc["options"].is_object()) ? &doc["options"] : nullptr;

            // 1. Reject already-merged seed payloads to avoid double-merging sparse clouds.
            auto bool_true = [](const nlohmann::json* obj, const char* key) -> bool {
                return obj && obj->contains(key) && (*obj)[key].is_boolean() && (*obj)[key].get<bool>();
            };
            if (bool_true(&doc, "already_merged") || bool_true(&doc, "merged") ||
                bool_true(prov, "already_merged") || bool_true(opts_j, "merged")) {
                out.ok = false;
                out.reject_reason = "surface_seeds.json marks payload as already merged with sparse cloud";
                return out;
            }

            // 2. Validate explicit vertex / fused / accepted counts (catches stale 0-accepted JSON vs non-empty PLY!).
            auto read_u64 = [](const nlohmann::json* obj, const char* key) -> std::optional<uint64_t> {
                if (!obj || !obj->contains(key) || !(*obj)[key].is_number_integer())
                    return std::nullopt;
                const int64_t v = (*obj)[key].get<int64_t>();
                if (v < 0)
                    return std::nullopt;
                return static_cast<uint64_t>(v);
            };
            const std::array<std::optional<uint64_t>, 5> expected_vertices = {
                read_u64(&doc, "seed_ply_vertices"),
                read_u64(prov, "seed_ply_vertices"),
                read_u64(stats, "seeds_fused"),
                read_u64(&doc, "seeds_fused"),
                read_u64(&doc, "fused"),
            };
            for (const auto& expected : expected_vertices) {
                if (expected && *expected != ply_vertex_count) {
                    out.ok = false;
                    out.reject_reason = std::format(
                        "surface_seeds.json vertex/fused count ({}) disagrees with surface_seeds.ply ({}) (stale sidecar)",
                        *expected, ply_vertex_count);
                    return out;
                }
            }
            const std::array<std::optional<uint64_t>, 3> accepted_counts = {
                read_u64(stats, "seeds_accepted"),
                read_u64(&doc, "seeds_accepted"),
                read_u64(&doc, "accepted"),
            };
            for (const auto& accepted : accepted_counts) {
                if (accepted && ((*accepted == 0 && ply_vertex_count > 0) || *accepted < ply_vertex_count)) {
                    out.ok = false;
                    out.reject_reason = std::format(
                        "surface_seeds.json accepted count ({}) is incompatible with surface_seeds.ply ({} vertices)",
                        *accepted, ply_vertex_count);
                    return out;
                }
            }

            // 3. Validate SHA-256 payload fingerprint and byte length when declared.
            std::optional<std::string> expected_sha;
            if (doc.contains("seed_ply_sha256") && doc["seed_ply_sha256"].is_string())
                expected_sha = doc["seed_ply_sha256"].get<std::string>();
            else if (prov && prov->contains("seed_ply_sha256") && (*prov)["seed_ply_sha256"].is_string())
                expected_sha = (*prov)["seed_ply_sha256"].get<std::string>();
            if (expected_sha && !expected_sha->empty()) {
                const auto actual_sha = sha256_file_hex(seeds_ply_path);
                if (!actual_sha || to_lower_ascii(*actual_sha) != to_lower_ascii(*expected_sha)) {
                    out.ok = false;
                    out.reject_reason = std::format(
                        "surface_seeds.ply SHA-256 mismatch against surface_seeds.json (expected {}, got {})",
                        *expected_sha, actual_sha.value_or("<unreadable>"));
                    return out;
                }
            }
            const auto expected_bytes =
                read_u64(prov, "seed_ply_bytes").has_value()
                    ? read_u64(prov, "seed_ply_bytes")
                    : read_u64(&doc, "seed_ply_bytes");
            if (expected_bytes) {
                std::error_code ec;
                const uintmax_t actual_bytes = std::filesystem::file_size(
                    lfs::core::native_fs::native_path(seeds_ply_path), ec);
                if (ec || actual_bytes != *expected_bytes) {
                    out.ok = false;
                    out.reject_reason = std::format(
                        "surface_seeds.ply byte size ({}) disagrees with surface_seeds.json ({})",
                        ec ? 0u : actual_bytes, *expected_bytes);
                    return out;
                }
            }

            // 4. Validate dataset view count compatibility when provenance records total_views_count.
            if (loaded_camera_count > 0) {
                if (const auto total_views = read_u64(prov, "total_views_count")) {
                    const auto enabled_views = read_u64(prov, "enabled_views_count");
                    if (*total_views != loaded_camera_count &&
                        (!enabled_views || *enabled_views != loaded_camera_count)) {
                        out.ok = false;
                        out.reject_reason = std::format(
                            "surface_seeds.json view count ({}) disagrees with COLMAP dataset ({})",
                            *total_views, loaded_camera_count);
                        return out;
                    }
                }
            }

            // 5. Reject unapplied non-identity coordinate transforms or malformed unit metadata.
            auto check_transform = [&](const nlohmann::json* obj) -> bool {
                if (!obj || !obj->contains("coordinate_transform"))
                    return true;
                if (bool_true(obj, "coordinate_transform_applied"))
                    return true;
                const auto& m = (*obj)["coordinate_transform"];
                if (!m.is_array() || m.size() != 16)
                    return false;
                constexpr std::array<double, 16> kEye = {
                    1,
                    0,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    1,
                };
                for (size_t i = 0; i < 16; ++i) {
                    if (!m[i].is_number())
                        return false;
                    const double v = m[i].get<double>();
                    if (!std::isfinite(v) || std::abs(v - kEye[i]) > 1e-5)
                        return false;
                }
                return true;
            };
            if (!check_transform(&doc) || !check_transform(prov)) {
                out.ok = false;
                out.reject_reason = "surface_seeds.json declares an unapplied non-identity coordinate_transform";
                return out;
            }

            // 6. Emit a non-blocking audit warning if provenance explicitly records non-train-only seeding.
            if (prov && prov->contains("train_only") && (*prov)["train_only"].is_boolean() &&
                !(*prov)["train_only"].get<bool>()) {
                out.warnings.push_back(
                    "surface_seeds.json provenance reports train_only=false (evaluation views were not excluded)");
            }
            return out;
        }

        struct QuantizedPointKey {
            int64_t x = 0;
            int64_t y = 0;
            int64_t z = 0;
            bool operator==(const QuantizedPointKey&) const = default;
        };

        struct QuantizedPointKeyHash {
            size_t operator()(const QuantizedPointKey& k) const noexcept {
                size_t h = std::hash<int64_t>{}(k.x);
                h ^= std::hash<int64_t>{}(k.y) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                h ^= std::hash<int64_t>{}(k.z) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                return h;
            }
        };

        size_t merge_point_clouds_deduplicated(PointCloud& base, const PointCloud& extra,
                                               size_t* out_duplicates_skipped = nullptr) {
            if (out_duplicates_skipped)
                *out_duplicates_skipped = 0;
            const size_t n_extra = extra.size();
            if (n_extra == 0 || !extra.means.is_valid() || extra.means.ndim() != 2 || extra.means.size(1) != 3) {
                return 0;
            }

            Tensor extra_means = (extra.means.device() == Device::CPU && extra.means.dtype() == DataType::Float32)
                                     ? extra.means.contiguous()
                                     : extra.means.to(DataType::Float32).cpu().contiguous();
            const float* em = extra_means.ptr<float>();

            const size_t n_base = (base.means.is_valid() && base.means.ndim() == 2 && base.means.size(1) == 3)
                                      ? base.size()
                                      : 0;
            Tensor base_means;
            const float* bm = nullptr;
            if (n_base > 0) {
                base_means = (base.means.device() == Device::CPU && base.means.dtype() == DataType::Float32)
                                 ? base.means.contiguous()
                                 : base.means.to(DataType::Float32).cpu().contiguous();
                bm = base_means.ptr<float>();
            }

            // Similarity-equivariant duplicate tolerance derived from combined cloud diagonal.
            double min_c[3] = {std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::infinity()};
            double max_c[3] = {-std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()};
            auto expand_bounds = [&](const float* ptr, const size_t count) {
                for (size_t i = 0; i < count; ++i) {
                    const double x = ptr[3 * i + 0], y = ptr[3 * i + 1], z = ptr[3 * i + 2];
                    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                        continue;
                    min_c[0] = std::min(min_c[0], x);
                    min_c[1] = std::min(min_c[1], y);
                    min_c[2] = std::min(min_c[2], z);
                    max_c[0] = std::max(max_c[0], x);
                    max_c[1] = std::max(max_c[1], y);
                    max_c[2] = std::max(max_c[2], z);
                }
            };
            if (bm != nullptr)
                expand_bounds(bm, n_base);
            expand_bounds(em, n_extra);
            double diag = 0.0;
            if (std::isfinite(min_c[0]) && std::isfinite(max_c[0])) {
                const double dx = max_c[0] - min_c[0];
                const double dy = max_c[1] - min_c[1];
                const double dz = max_c[2] - min_c[2];
                diag = std::sqrt(dx * dx + dy * dy + dz * dz);
            }
            const bool has_extent = std::isfinite(diag) && diag > 0.0;
            const double dup_tol = has_extent ? (1e-6 * diag) : 0.0;
            const double inv_cell = has_extent ? (1.0 / dup_tol) : 0.0;
            const double dup_tol_sq = dup_tol * dup_tol;
            std::unordered_map<QuantizedPointKey, std::vector<std::array<float, 3>>, QuantizedPointKeyHash> spatial;
            auto quantize = [has_extent, inv_cell](const float x, const float y, const float z) -> QuantizedPointKey {
                if (!has_extent)
                    return {0, 0, 0};
                return {
                    static_cast<int64_t>(std::floor(double(x) * inv_cell)),
                    static_cast<int64_t>(std::floor(double(y) * inv_cell)),
                    static_cast<int64_t>(std::floor(double(z) * inv_cell)),
                };
            };
            auto is_duplicate = [&](const float x, const float y, const float z) -> bool {
                const auto q = quantize(x, y, z);
                for (int64_t dz = -1; dz <= 1; ++dz) {
                    for (int64_t dy = -1; dy <= 1; ++dy) {
                        for (int64_t dx = -1; dx <= 1; ++dx) {
                            const auto it = spatial.find({q.x + dx, q.y + dy, q.z + dz});
                            if (it == spatial.end())
                                continue;
                            for (const auto& p : it->second) {
                                const double ddx = double(x) - double(p[0]);
                                const double ddy = double(y) - double(p[1]);
                                const double ddz = double(z) - double(p[2]);
                                if (ddx * ddx + ddy * ddy + ddz * ddz <= dup_tol_sq)
                                    return true;
                            }
                        }
                    }
                }
                return false;
            };

            if (bm != nullptr) {
                spatial.reserve(n_base + n_extra);
                for (size_t i = 0; i < n_base; ++i) {
                    const float x = bm[3 * i + 0], y = bm[3 * i + 1], z = bm[3 * i + 2];
                    if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
                        spatial[quantize(x, y, z)].push_back({x, y, z});
                }
            } else {
                spatial.reserve(n_extra);
            }

            std::vector<size_t> keep_extra;
            keep_extra.reserve(n_extra);
            size_t skipped = 0;
            for (size_t i = 0; i < n_extra; ++i) {
                const float x = em[3 * i + 0], y = em[3 * i + 1], z = em[3 * i + 2];
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                    ++skipped;
                    continue;
                }
                if (is_duplicate(x, y, z)) {
                    ++skipped;
                    continue;
                }
                spatial[quantize(x, y, z)].push_back({x, y, z});
                keep_extra.push_back(i);
            }
            if (out_duplicates_skipped)
                *out_duplicates_skipped = skipped;
            const size_t n_keep = keep_extra.size();
            if (n_keep == 0)
                return 0;

            const size_t total = n_base + n_keep;
            Tensor merged_means = Tensor::empty({total, 3}, Device::CPU, DataType::Float32);
            float* dst_m = merged_means.ptr<float>();
            if (n_base > 0)
                std::memcpy(dst_m, base_means.ptr<float>(), n_base * 3 * sizeof(float));
            for (size_t k = 0; k < n_keep; ++k) {
                const size_t src = keep_extra[k];
                dst_m[(n_base + k) * 3 + 0] = em[src * 3 + 0];
                dst_m[(n_base + k) * 3 + 1] = em[src * 3 + 1];
                dst_m[(n_base + k) * 3 + 2] = em[src * 3 + 2];
            }

            Tensor extra_colors = to_cpu_u8_colors(extra.colors, n_extra);
            const uint8_t* ec = extra_colors.ptr<uint8_t>();
            Tensor merged_colors = Tensor::empty({total, 3}, Device::CPU, DataType::UInt8);
            uint8_t* dst_c = merged_colors.ptr<uint8_t>();
            if (n_base > 0) {
                Tensor base_colors = to_cpu_u8_colors(base.colors, n_base);
                std::memcpy(dst_c, base_colors.ptr<uint8_t>(), n_base * 3);
            }
            for (size_t k = 0; k < n_keep; ++k) {
                const size_t src = keep_extra[k];
                dst_c[(n_base + k) * 3 + 0] = ec[src * 3 + 0];
                dst_c[(n_base + k) * 3 + 1] = ec[src * 3 + 1];
                dst_c[(n_base + k) * 3 + 2] = ec[src * 3 + 2];
            }

            const bool base_has_normals =
                n_base > 0 && base.normals.is_valid() && base.normals.ndim() == 2 &&
                base.normals.size(0) == n_base && base.normals.size(1) == 3;
            const bool extra_has_normals =
                extra.normals.is_valid() && extra.normals.ndim() == 2 &&
                extra.normals.size(0) == n_extra && extra.normals.size(1) == 3;

            Tensor merged_normals;
            if (base_has_normals || extra_has_normals) {
                merged_normals = Tensor::zeros({total, 3}, Device::CPU, DataType::Float32);
                float* dst_n = merged_normals.ptr<float>();
                if (base_has_normals) {
                    Tensor bn = (base.normals.device() == Device::CPU && base.normals.dtype() == DataType::Float32)
                                    ? base.normals.contiguous()
                                    : base.normals.to(DataType::Float32).cpu().contiguous();
                    std::memcpy(dst_n, bn.ptr<float>(), n_base * 3 * sizeof(float));
                }
                if (extra_has_normals) {
                    Tensor en = (extra.normals.device() == Device::CPU && extra.normals.dtype() == DataType::Float32)
                                    ? extra.normals.contiguous()
                                    : extra.normals.to(DataType::Float32).cpu().contiguous();
                    const float* enp = en.ptr<float>();
                    for (size_t k = 0; k < n_keep; ++k) {
                        const size_t src = keep_extra[k];
                        const float nx = enp[src * 3 + 0];
                        const float ny = enp[src * 3 + 1];
                        const float nz = enp[src * 3 + 2];
                        if (std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz)) {
                            const double len = std::hypot(double(nx), std::hypot(double(ny), double(nz)));
                            if (len > 1e-4) {
                                dst_n[(n_base + k) * 3 + 0] = static_cast<float>(double(nx) / len);
                                dst_n[(n_base + k) * 3 + 1] = static_cast<float>(double(ny) / len);
                                dst_n[(n_base + k) * 3 + 2] = static_cast<float>(double(nz) / len);
                            }
                        }
                    }
                }
            }

            PointCloud merged(std::move(merged_means), std::move(merged_colors));
            merged.normals = std::move(merged_normals);
            merged.render_cache_revision = std::max<uint64_t>(1, base.render_cache_revision);
            base = std::move(merged);
            return n_keep;
        }
    } // namespace

    Result<LoadResult> ColmapLoader::load(
        const std::filesystem::path& path,
        const LoadOptions& options) {

        LOG_TIMER("COLMAP Loading");
        auto start_time = std::chrono::high_resolution_clock::now();

        // Validate directory exists
        if (!lfs::core::native_fs::exists(path)) {
            return make_error(ErrorCode::PATH_NOT_FOUND,
                              "COLMAP dataset path does not exist", path);
        }

        if (!lfs::core::native_fs::is_directory(path)) {
            return make_error(ErrorCode::NOT_A_DIRECTORY,
                              "COLMAP dataset must be a directory", path);
        }

        if (is_load_cancel_requested(options)) {
            return make_error(ErrorCode::CANCELLED, "COLMAP dataset load cancelled", path);
        }

        // Report initial progress
        if (options.progress) {
            options.progress(0.0f, "Loading COLMAP dataset...");
        }

        // Get search paths for COLMAP files
        auto search_paths = get_colmap_search_paths(path);

        // Check for required COLMAP files in any of the search paths
        auto cameras_bin = find_file_in_paths(search_paths, "cameras.bin");
        auto images_bin = find_file_in_paths(search_paths, "images.bin");
        const auto points_bin = options.load_seed_points ? find_file_in_paths(search_paths, "points3D.bin") : std::filesystem::path{};

        auto cameras_txt = find_file_in_paths(search_paths, "cameras.txt");
        auto images_txt = find_file_in_paths(search_paths, "images.txt");
        const auto points_txt = options.load_seed_points ? find_file_in_paths(search_paths, "points3D.txt") : std::filesystem::path{};

        const auto points_ply = options.load_seed_points ? find_file_in_paths(search_paths, "points3D.ply") : std::filesystem::path{};

        bool has_cameras = !cameras_bin.empty();
        bool has_images = !images_bin.empty();
        bool has_points = !points_bin.empty();

        bool has_cameras_text = !cameras_txt.empty();
        bool has_images_text = !images_txt.empty();
        bool has_points_text = !points_txt.empty();

        bool has_points_ply = !points_ply.empty();

        const auto model_dir = (has_cameras && has_images)
                                   ? cameras_bin.parent_path()
                                   : ((has_cameras_text && has_images_text) ? cameras_txt.parent_path()
                                                                            : std::filesystem::path{});
        const auto surface_seeds_ply =
            (options.load_seed_points && !model_dir.empty() &&
             lfs::core::native_fs::exists(model_dir / "surface_seeds.ply"))
                ? (model_dir / "surface_seeds.ply")
                : std::filesystem::path{};
        const bool has_surface_seeds = !surface_seeds_ply.empty();

        if ((has_cameras || has_images || has_points) &&
            (has_cameras_text || has_images_text || has_points_text)) {
            LOG_WARN("Found both binary and text COLMAP files. Prioritizing binary files.");
        }

        bool trying_text = !(has_cameras && has_images) && (has_cameras_text && has_images_text);

        // Validate we have required files
        if ((!has_cameras || !has_images) && !trying_text) {
            return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                              std::format("Missing required COLMAP files. cameras.bin: {}, images.bin: {}",
                                          has_cameras ? "found" : "missing",
                                          has_images ? "found" : "missing"),
                              path);
        }

        if ((!has_cameras_text || !has_images_text) && trying_text) {
            return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                              std::format("Missing required COLMAP text files. cameras.txt: {}, images.txt: {}",
                                          has_cameras_text ? "found" : "missing",
                                          has_images_text ? "found" : "missing"),
                              path);
        }

        const auto images_folder = resolve_colmap_images_folder(path, options.images_folder);
        if (!images_folder) {
            return std::unexpected(images_folder.error());
        }
        const std::string& actual_images_folder = *images_folder;

        try {
            if (options.progress) {
                options.progress(10.0f, "Validating COLMAP dataset layout...");
            }

            throw_if_load_cancel_requested(options, "COLMAP dataset validation cancelled");

            // Validation only mode
            if (options.validate_only) {
                LOG_TIMER_DEBUG("COLMAP validate_only dataset layout");
                if (auto validation_result = validate_colmap_dataset_layout(path, actual_images_folder, options); !validation_result) {
                    return std::unexpected(validation_result.error());
                }

                if (options.progress) {
                    options.progress(100.0f, "COLMAP validation complete");
                }

                LOG_DEBUG("COLMAP validation successful");

                auto end_time = std::chrono::high_resolution_clock::now();
                return LoadResult{
                    .data = LoadedScene{
                        .cameras = {},
                        .point_cloud = nullptr},
                    .scene_center = Tensor::zeros({3}, Device::CPU),
                    .loader_used = name(),
                    .load_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time),
                    .warnings = (!options.allow_random_seed || has_points || has_points_text || has_points_ply || has_surface_seeds) ? std::vector<std::string>{} : std::vector<std::string>{"No sparse point cloud found (points3D.bin|txt|ply) - will use random initialization"},
                    .georeference = std::nullopt};
            }

            // Load cameras and images
            if (options.progress) {
                options.progress(20.0f, "Reading camera parameters...");
            }

            std::vector<std::shared_ptr<Camera>> cameras;
            Tensor scene_center;
            std::vector<std::string> warnings;
            ColmapPointCloudRecords binary_point_records;

            if (has_cameras && has_images) {
                LOG_DEBUG("Reading binary COLMAP data");
                LOG_TIMER_DEBUG("COLMAP read binary cameras and images");
                auto result = read_colmap_cameras_and_images(
                    path, actual_images_folder, options, &binary_point_records);
                if (!result) {
                    return std::unexpected(result.error());
                }
                std::tie(cameras, scene_center) = std::move(result->value);
                for (auto& diagnostic : result->warnings) {
                    warnings.push_back(diagnostic.message);
                }
            } else if (has_cameras_text && has_images_text) {
                LOG_DEBUG("Reading text COLMAP data");
                LOG_TIMER_DEBUG("COLMAP read text cameras and images");
                auto result = read_colmap_cameras_and_images_text(path, actual_images_folder, options,
                                                                  &binary_point_records);
                if (!result) {
                    return std::unexpected(result.error());
                }
                std::tie(cameras, scene_center) = std::move(result->value);
                for (auto& diagnostic : result->warnings) {
                    warnings.push_back(diagnostic.message);
                }
            } else {
                return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                                  "No valid COLMAP camera and image data found", path);
            }

            if (options.progress) {
                options.progress(40.0f, std::format("Creating {} cameras...", cameras.size()));
            }

            LOG_DEBUG("Creating {} camera objects", cameras.size());

            bool images_have_alpha = false;
            {
                LOG_TIMER_DEBUG("COLMAP detect image alpha");
                images_have_alpha = detect_camera_alpha(cameras, options.cancel_requested);
            }

            if (options.progress) {
                options.progress(60.0f, "Loading point cloud...");
            }

            std::shared_ptr<PointCloud> point_cloud;
            if (options.load_seed_points) {
                throw_if_load_cancel_requested(options, "COLMAP point cloud load cancelled");

                // Load point cloud: points3D.ply > points3D.bin > points3D.txt.
                // Track filtering requires COLMAP sparse records, so prefer .bin/.txt when enabled.
                const bool use_colmap_track_filter = options.min_track_length > 0;
                bool loaded_custom_points_ply = false;

                // Record the multi-view tracked-only landmark subset whenever COLMAP sparse records
                // mix multi-view triangulated landmarks (track_count >= 2) with untracked or
                // single-view points (track_count < 2). The primary point_cloud and centralization
                // stay unchanged, while Step-0 volumetric TSDF can transactionally seed from
                // multi-view tracked landmarks.
                std::shared_ptr<PointCloud> mixed_tracked_sfm_cloud;
                if (!use_colmap_track_filter && (has_points || has_points_text)) {
                    LoadOptions tracked_options = options;
                    tracked_options.min_track_length = 2;
                    if (has_points) {
                        if (!binary_point_records.loaded) {
                            auto rec_result = read_colmap_point3D_binary_records(points_bin, options);
                            if (!rec_result) {
                                if (is_load_cancel_requested(options))
                                    return std::unexpected(rec_result.error());
                            } else {
                                binary_point_records.records = std::move(rec_result->value);
                                binary_point_records.warnings = std::move(rec_result->warnings);
                                binary_point_records.loaded = true;
                            }
                        }
                        if (binary_point_records.loaded) {
                            size_t tracked_count = 0;
                            size_t untracked_count = 0;
                            for (size_t ri = 0; ri < binary_point_records.records.size(); ++ri) {
                                if ((ri & 4095u) == 0u)
                                    throw_if_load_cancel_requested(options, "COLMAP point cloud load cancelled");
                                if (binary_point_records.records[ri].track_count >= 2)
                                    ++tracked_count;
                                else
                                    ++untracked_count;
                            }
                            if (tracked_count > 0 && untracked_count > 0) {
                                ColmapPointCloudRecords tracked_records;
                                tracked_records.loaded = true;
                                tracked_records.views = binary_point_records.views;
                                tracked_records.records.reserve(tracked_count);
                                for (size_t ri = 0; ri < binary_point_records.records.size(); ++ri) {
                                    if ((ri & 4095u) == 0u)
                                        throw_if_load_cancel_requested(options, "COLMAP point cloud load cancelled");
                                    if (binary_point_records.records[ri].track_count >= 2)
                                        tracked_records.records.push_back(binary_point_records.records[ri]);
                                }
                                auto pc_result = read_colmap_point_cloud_with_stats(
                                    path, tracked_options, &tracked_records);
                                if (!pc_result)
                                    return std::unexpected(pc_result.error());
                                mixed_tracked_sfm_cloud =
                                    std::make_shared<PointCloud>(std::move(pc_result->value.point_cloud));
                                LOG_INFO("COLMAP mixed cloud ({} tracked + {} untracked): retained {} tracked landmarks "
                                         "for transactional volumetric TSDF seeding",
                                         tracked_count, untracked_count, mixed_tracked_sfm_cloud->size());
                            }
                        }
                    } else if (has_points_text) {
                        auto pc_result = read_colmap_point_cloud_text_with_stats(
                            path, tracked_options, &binary_point_records);
                        if (!pc_result) {
                            if (is_load_cancel_requested(options))
                                return std::unexpected(pc_result.error());
                        } else if (pc_result->value.track_filter_applied &&
                                   pc_result->value.points_after_filtering > 0 &&
                                   pc_result->value.points_after_filtering < pc_result->value.total_points) {
                            const size_t untracked_count =
                                pc_result->value.total_points - pc_result->value.points_after_filtering;
                            mixed_tracked_sfm_cloud =
                                std::make_shared<PointCloud>(std::move(pc_result->value.point_cloud));
                            LOG_INFO("COLMAP text mixed cloud ({} tracked + {} untracked): retained {} tracked landmarks "
                                     "for transactional volumetric TSDF seeding",
                                     mixed_tracked_sfm_cloud->size(), untracked_count, mixed_tracked_sfm_cloud->size());
                        }
                    }
                }

                if (has_points_ply && !use_colmap_track_filter) {
                    LOG_INFO("Loading custom point cloud from points3D.ply");
                    LOG_TIMER_DEBUG("COLMAP load points3D.ply");
                    auto pc_result = load_ply_point_cloud(points_ply, options);
                    if (pc_result) {
                        point_cloud = std::make_shared<PointCloud>(std::move(*pc_result));
                        loaded_custom_points_ply = true;
                        LOG_INFO("Loaded {} points from points3D.ply", point_cloud->size());
                    } else {
                        if (is_load_cancel_requested(options)) {
                            return std::unexpected(make_error(ErrorCode::CANCELLED, pc_result.error(), points_ply));
                        }
                        LOG_WARN("Failed to load points3D.ply: {}, falling back", pc_result.error());
                    }
                } else if (has_points_ply && use_colmap_track_filter) {
                    if (has_points || has_points_text) {
                        LOG_INFO("Skipping points3D.ply because COLMAP min track length filter is enabled");
                    } else {
                        LOG_WARN("COLMAP min track length filter requested, but only points3D.ply is available; loading unfiltered PLY");
                        LOG_TIMER_DEBUG("COLMAP load points3D.ply");
                        auto pc_result = load_ply_point_cloud(points_ply, options);
                        if (pc_result) {
                            point_cloud = std::make_shared<PointCloud>(std::move(*pc_result));
                            loaded_custom_points_ply = true;
                            LOG_INFO("Loaded {} points from points3D.ply", point_cloud->size());
                        } else {
                            if (is_load_cancel_requested(options)) {
                                return std::unexpected(make_error(ErrorCode::CANCELLED, pc_result.error(), points_ply));
                            }
                            LOG_WARN("Failed to load points3D.ply: {}, falling back", pc_result.error());
                        }
                    }
                }
                auto finalize_track_filtered_cloud =
                    [&](ColmapPointCloudLoadStats loaded_pc) -> Result<void> {
                    if (loaded_pc.track_filter_applied) {
                        point_cloud = std::make_shared<PointCloud>(std::move(loaded_pc.point_cloud));
                        const std::string message = std::format(
                            "COLMAP min track length filter: min track length {}, total points {}, after filtering {}",
                            options.min_track_length,
                            loaded_pc.total_points,
                            loaded_pc.points_after_filtering);
                        LOG_INFO("{}", message);
                        warnings.push_back(message);
                        return {};
                    }
                    if (loaded_pc.total_points > 0) {
                        if (has_points_ply) {
                            auto ply_result = load_ply_point_cloud(points_ply, options);
                            if (ply_result) {
                                point_cloud = std::make_shared<PointCloud>(std::move(*ply_result));
                                loaded_custom_points_ply = true;
                            } else if (is_load_cancel_requested(options)) {
                                return std::unexpected(make_error(ErrorCode::CANCELLED, ply_result.error(), points_ply));
                            } else {
                                LOG_WARN("Failed to load points3D.ply after skipping min track length filter: {}",
                                         ply_result.error());
                            }
                        }
                        if (!point_cloud) {
                            point_cloud = std::make_shared<PointCloud>(std::move(loaded_pc.point_cloud));
                        }
                        const std::string message = std::format(
                            "COLMAP min track length filter skipped (points3D contains no track data; min track length {}): keeping all {} points",
                            options.min_track_length,
                            point_cloud->size());
                        LOG_INFO("{}", message);
                        warnings.push_back(message);
                        return {};
                    }
                    point_cloud = std::make_shared<PointCloud>(std::move(loaded_pc.point_cloud));
                    const std::string message = std::format(
                        "COLMAP min track length filter: min track length {}, total points 0, after filtering 0",
                        options.min_track_length);
                    LOG_INFO("{}", message);
                    warnings.push_back(message);
                    return {};
                };

                if (!point_cloud && has_points) {
                    LOG_DEBUG("Loading binary point cloud");
                    LOG_TIMER_DEBUG("COLMAP load binary point cloud");
                    if (use_colmap_track_filter) {
                        auto pc_result = read_colmap_point_cloud_with_stats(
                            path, options, &binary_point_records);
                        if (!pc_result) {
                            return std::unexpected(pc_result.error());
                        }
                        if (auto finalized = finalize_track_filtered_cloud(std::move(pc_result->value)); !finalized) {
                            return std::unexpected(finalized.error());
                        }
                        for (auto& diagnostic : pc_result->warnings) {
                            warnings.push_back(diagnostic.message);
                        }
                    } else {
                        auto pc_result = read_colmap_point_cloud(path, options, &binary_point_records);
                        if (!pc_result) {
                            return std::unexpected(pc_result.error());
                        }
                        point_cloud = std::make_shared<PointCloud>(std::move(pc_result->value));
                        for (auto& diagnostic : pc_result->warnings) {
                            warnings.push_back(diagnostic.message);
                        }
                    }
                    LOG_INFO("Loaded {} points from COLMAP", point_cloud->size());
                } else if (!point_cloud && has_points_text) {
                    LOG_DEBUG("Loading text point cloud");
                    LOG_TIMER_DEBUG("COLMAP load text point cloud");
                    if (use_colmap_track_filter) {
                        auto pc_result = read_colmap_point_cloud_text_with_stats(path, options, &binary_point_records);
                        if (!pc_result) {
                            return std::unexpected(pc_result.error());
                        }
                        if (auto finalized = finalize_track_filtered_cloud(std::move(pc_result->value)); !finalized) {
                            return std::unexpected(finalized.error());
                        }
                        for (auto& diagnostic : pc_result->warnings) {
                            warnings.push_back(diagnostic.message);
                        }
                    } else {
                        auto pc_result = read_colmap_point_cloud_text(path, options, &binary_point_records);
                        if (!pc_result) {
                            return std::unexpected(pc_result.error());
                        }
                        point_cloud = std::make_shared<PointCloud>(std::move(pc_result->value));
                        for (auto& diagnostic : pc_result->warnings) {
                            warnings.push_back(diagnostic.message);
                        }
                    }
                    LOG_INFO("Loaded {} points from COLMAP text file", point_cloud->size());
                }

                // Merge sibling LSFM surface_seeds.ply into sparse COLMAP points when present.
                // Validate sibling surface_seeds.json provenance/fingerprint fail-closed and reject
                // duplicates/already-merged payloads before combining.
                if (!loaded_custom_points_ply && !use_colmap_track_filter && has_surface_seeds) {
                    LOG_TIMER_DEBUG("COLMAP load sibling surface_seeds.ply");
                    auto seeds_result = load_ply_point_cloud(surface_seeds_ply, options);
                    if (seeds_result) {
                        const size_t seed_count = seeds_result->size();
                        const auto validation = validate_surface_seeds_sidecar(
                            surface_seeds_ply, seed_count, cameras.size());
                        for (const auto& w : validation.warnings) {
                            LOG_WARN("COLMAP surface_seeds: {}", w);
                            warnings.push_back(w);
                        }
                        if (!validation.ok) {
                            LOG_WARN("Rejecting sibling surface_seeds.ply (fail-closed): {}",
                                     validation.reject_reason);
                            warnings.push_back("Rejected surface_seeds.ply: " + validation.reject_reason);
                        } else if (seed_count > 0) {
                            if (!point_cloud)
                                point_cloud = std::make_shared<PointCloud>();
                            size_t duplicates_skipped = 0;
                            const size_t merged_count = merge_point_clouds_deduplicated(
                                *point_cloud, *seeds_result, &duplicates_skipped);
                            point_cloud->has_surface_seeds = true;
                            LOG_INFO("Merged {} unique surface seeds from {} ({} duplicates skipped; total {} points, normals={})",
                                     merged_count,
                                     lfs::core::path_to_utf8(surface_seeds_ply.filename()),
                                     duplicates_skipped,
                                     point_cloud->size(),
                                     point_cloud->normals.is_valid() ? "yes" : "no");
                        }
                    } else if (is_load_cancel_requested(options)) {
                        return std::unexpected(make_error(ErrorCode::CANCELLED, seeds_result.error(), surface_seeds_ply));
                    } else {
                        LOG_WARN("Failed to load sibling surface_seeds.ply: {}", seeds_result.error());
                    }
                }

                if (point_cloud && !point_cloud->has_surface_seeds && mixed_tracked_sfm_cloud) {
                    point_cloud->tracked_sfm_cloud = std::move(mixed_tracked_sfm_cloud);
                }

                if (!point_cloud && options.allow_random_seed) {
                    LOG_WARN("No point cloud found - will use random initialization");
                    point_cloud = std::make_shared<PointCloud>();
                }

                if (options.allow_random_seed && point_cloud && point_cloud->size() == 0) {
                    warnings.push_back("No sparse points available - using random initialization");
                }
            }

            // Centralize scene
            std::optional<ImportGeoreference> import_georeference;
            {
                LOG_TIMER_DEBUG("COLMAP centralize scene");
                auto centralization =
                    centralize_scene(cameras, point_cloud, options.centralize, scene_center);
                scene_center = std::move(centralization.scene_center);
                import_georeference = std::move(centralization.georeference);
            }

            if (options.progress) {
                options.progress(100.0f, "COLMAP loading complete");
            }

            auto end_time = std::chrono::high_resolution_clock::now();
            auto load_time = std::chrono::duration_cast<std::chrono::milliseconds>(
                end_time - start_time);

            auto scene_center_cpu = scene_center.cpu();
            const float* sc_ptr = scene_center_cpu.ptr<float>();

            LoadResult result{
                .data = LoadedScene{
                    .cameras = std::move(cameras),
                    .point_cloud = std::move(point_cloud)},
                .scene_center = scene_center,
                .images_have_alpha = images_have_alpha,
                .loader_used = name(),
                .load_time = load_time,
                .warnings = std::move(warnings),
                .georeference = std::move(import_georeference)};

            LOG_DEBUG("  - Scene center: [{:.3f}, {:.3f}, {:.3f}]",
                      sc_ptr[0], sc_ptr[1], sc_ptr[2]);

            throw_if_load_cancel_requested(options, "COLMAP dataset load cancelled");
            return result;

        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), path);
        } catch (const lfs::Exception& e) {
            lfs::Error error = lfs::Error(e.error())
                                   .with_context("load COLMAP dataset", LFS_SOURCE_SITE_CURRENT(),
                                                 lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(path)));
            lfs::core::ErrorReporter::get().report(error, lfs::core::ReportChannel::OwnerLog);
            return std::unexpected(from_lfs_error(error));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to load COLMAP dataset: {}", e.what()), path);
        }
    }

    bool ColmapLoader::canLoad(const std::filesystem::path& path) const {
        if (!safe_exists(path) || !safe_is_directory(path)) {
            return false;
        }

        auto search_paths = get_colmap_search_paths(path);

        // Check for COLMAP files in any location
        const std::vector<std::string> colmap_files = {
            "cameras.bin", "cameras.txt",
            "images.bin", "images.txt"};

        for (const auto& filename : colmap_files) {
            if (!find_file_in_paths(search_paths, filename).empty()) {
                return true;
            }
        }

        return false;
    }

    std::string ColmapLoader::name() const {
        return "COLMAP";
    }

    std::vector<std::string> ColmapLoader::supportedExtensions() const {
        return {}; // Directory-based, no file extensions
    }

    int ColmapLoader::priority() const {
        return 5; // Medium priority
    }

} // namespace lfs::io
