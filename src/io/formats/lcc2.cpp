/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
// Field handling, legacy protocol mapping and chunk accounting follow PlayCanvas
// splat-transform's LCC2 reader (MIT, Copyright (c) 2011-2026 PlayCanvas Ltd.).
#include "lcc2.hpp"
#include "core/file_extensions.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/scene.hpp"
#include "ply.hpp"
#include "sogs.hpp"
#include "spz.hpp"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <glm/glm.hpp>
#include <iterator>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace lfs::io {
    namespace {
        namespace fs = std::filesystem;
        using Json = nlohmann::json;

        constexpr int kMaxTreeDepth = 64;
        constexpr std::uintmax_t kMaxManifestBytes = 256ull << 20;

        // LCC is right-handed and Z-up; LichtFeld keeps 3DGS/COLMAP axes (Y down, Z forward).
        // (x, y, z) -> (x, -z, y), a +90 degree turn about X. Checked against a PortalCam export with .sog chunks.
        glm::mat4 lcc_to_lichtfeld() {
            glm::mat4 m(1.0f);
            m[1] = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
            m[2] = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
            return m;
        }

        // Chunks are read raw in the LCC frame, as splat-transform reads them. LichtFeld's PLY and
        // SOG readers return raw values; its SPZ reader converts RUB to RDF, negating y and z, so
        // that is undone (a 180 degree turn about X) before the LCC turn.
        glm::mat4 chunk_to_lichtfeld(const std::string& type) {
            if (type != ".spz")
                return lcc_to_lichtfeld();
            glm::mat4 undo_spz(1.0f);
            undo_spz[1][1] = -1.0f;
            undo_spz[2][2] = -1.0f;
            return lcc_to_lichtfeld() * undo_spz;
        }

        std::string read_text(const fs::path& path) {
            std::error_code ec;
            const auto size = core::native_fs::file_size(path, ec);
            if (ec)
                throw std::runtime_error("Cannot read " + core::path_to_utf8(path));
            if (size > kMaxManifestBytes)
                throw std::runtime_error("Manifest is too large");
            std::ifstream in(core::native_fs::native_path(path), std::ios::binary);
            if (!in)
                throw std::runtime_error("Cannot open " + core::path_to_utf8(path));
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (text.starts_with("\xEF\xBB\xBF"))
                text.erase(0, 3);
            return text;
        }

        // Some exporters leave a comma before } or ]; drop it outside strings.
        std::string strip_trailing_commas(const std::string& text) {
            std::string out;
            out.reserve(text.size());
            bool in_string = false, escaped = false;
            for (size_t i = 0; i < text.size(); ++i) {
                const char c = text[i];
                if (in_string) {
                    if (escaped)
                        escaped = false;
                    else if (c == '\\')
                        escaped = true;
                    else if (c == '"')
                        in_string = false;
                } else if (c == '"') {
                    in_string = true;
                } else if (c == ',') {
                    size_t j = i + 1;
                    while (j < text.size() && std::isspace(static_cast<unsigned char>(text[j])))
                        ++j;
                    if (j < text.size() && (text[j] == '}' || text[j] == ']'))
                        continue;
                }
                out.push_back(c);
            }
            return out;
        }

        Json parse_json(const std::string& text) {
            auto json = Json::parse(text, nullptr, false);
            if (json.is_discarded())
                json = Json::parse(strip_trailing_commas(text), nullptr, false);
            if (json.is_discarded() || !json.is_object())
                throw std::runtime_error("Manifest is not a JSON object");
            return json;
        }

        std::optional<int64_t> integer(const Json& object, const char* key) {
            const auto it = object.find(key);
            if (it == object.end() || !it->is_number_integer())
                return std::nullopt;
            return it->get<int64_t>();
        }

        std::vector<const Json*> children(const Json& node) {
            std::vector<const Json*> out;
            const auto it = node.find("child");
            if (it == node.end() || !(it->is_array() || it->is_object()))
                return out;
            for (const auto& child : *it)
                if (child.is_object())
                    out.push_back(&child);
            return out;
        }

        // Chunk paths stay strictly relative inside the scene folder.
        fs::path chunk_path(const fs::path& base, std::string name) {
            if (name.empty() || name.front() == '/' || name.front() == '\\' ||
                (name.size() >= 2 && std::isalpha(static_cast<unsigned char>(name[0])) && name[1] == ':'))
                throw std::runtime_error("Invalid chunk path '" + name + "'");
            std::ranges::replace(name, '\\', '/');
            const auto relative = core::utf8_to_path(name).lexically_normal();
            if (relative.empty() || relative.has_root_name() || relative.has_root_directory())
                throw std::runtime_error("Invalid chunk path '" + name + "'");
            for (const auto& part : relative)
                if (part == "..")
                    throw std::runtime_error("Chunk path '" + name + "' leaves the scene folder");
            return base / relative;
        }

        std::string normalized_type(std::string type) {
            std::ranges::transform(type, type.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (!type.empty() && type.front() != '.')
                type.insert(type.begin(), '.');
            return type;
        }

        // The file's own extension wins; the manifest's splatType covers extensionless names.
        std::string chunk_type(const fs::path& path, const std::string& fallback) {
            for (const char* ext : {".sog", ".spz", ".ply"})
                if (core::has_extension(path, ext))
                    return ext;
            return fallback;
        }

        Lcc2Manifest parse_manifest(const fs::path& input) {
            const auto manifest_path = lcc2_manifest_path(input);
            if (!manifest_path)
                throw std::runtime_error("Not an LCC2 scene (expected a .lcc2 file or a folder with exactly one)");
            auto json = parse_json(read_text(*manifest_path));
            const auto base = manifest_path->parent_path();

            Lcc2Manifest m;
            m.manifest = *manifest_path;
            if (const auto it = json.find("version"); it != json.end() && it->is_string())
                m.version = it->get<std::string>();

            auto root_it = json.find("root");
            if (root_it == json.end() || !root_it->is_object())
                throw std::runtime_error("Missing root node");
            Json& root = *root_it;

            // Legacy protocol: total_splats / lod_3dgs_info / lod_level, with root.files naming .sog chunks.
            const bool legacy = json.contains("total_splats") && json.contains("lod_3dgs_info") && json.contains("lod_level");
            std::vector<std::string> files;
            if (legacy) {
                m.total_levels = static_cast<int>(integer(json, "lod_level").value_or(-1));
                if (const auto it = root.find("files"); it != root.end() && it->is_array())
                    for (const auto& f : *it) {
                        if (!f.is_string())
                            throw std::runtime_error("root.files holds a non-string entry");
                        auto name = f.get<std::string>();
                        if (name.starts_with('/'))
                            name.erase(0, 1);
                        if (!name.ends_with(".sog"))
                            name += ".sog";
                        files.push_back(std::move(name));
                    }
                else
                    throw std::runtime_error("Missing root.files");
            } else {
                m.total_levels = static_cast<int>(integer(json, "totalLevels").value_or(-1));
                const auto it = root.find("splatFiles");
                if (it == root.end() || !it->is_array())
                    throw std::runtime_error("Missing root.splatFiles");
                for (const auto& f : *it) {
                    if (!f.is_string())
                        throw std::runtime_error("root.splatFiles holds a non-string entry");
                    files.push_back(f.get<std::string>());
                }
            }
            if (m.total_levels <= 0 || m.total_levels > kMaxTreeDepth)
                throw std::runtime_error("Missing or invalid level count");

            m.splat_type = normalized_type(json.value("splatType", std::string(".sog")));
            if (m.splat_type != ".sog" && m.splat_type != ".spz" && m.splat_type != ".ply")
                throw std::runtime_error("Unsupported splatType '" + m.splat_type + "'");

            std::optional<int64_t> env_index;
            if (const auto data = root.find("data"); data != root.end() && data->is_object())
                if (const auto env = data->find("env"); env != data->end() && env->is_object())
                    env_index = integer(*env, "name");
            const auto file_at = [&](int64_t index) {
                if (index < 0 || index >= static_cast<int64_t>(files.size()) || files[index].empty())
                    throw std::runtime_error("Chunk index " + std::to_string(index) + " is out of range");
                return chunk_path(base, files[index]);
            };

            // A node's level is total_levels - depth, counting the root's children as depth 1.
            // Nodes of one level may share a file, each owning a row range of it.
            std::vector<std::map<int64_t, std::optional<size_t>>> by_level(m.total_levels);
            const auto visit = [&](const auto& self, const Json& node, int depth) -> void {
                if (depth > kMaxTreeDepth)
                    throw std::runtime_error("Tree is too deep");
                for (const Json* child : children(node)) {
                    const Json* gs = nullptr;
                    if (const auto data = child->find("data"); data != child->end() && data->is_object())
                        if (const auto it = data->find("3dgs"); it != data->end() && it->is_object())
                            gs = &*it;
                    if (gs) {
                        const auto name = integer(*gs, "name");
                        if (!name)
                            throw std::runtime_error("A node's 3dgs entry has no file index");
                        if (*name != env_index) {
                            const int level = m.total_levels - depth;
                            if (level < 0)
                                throw std::runtime_error("Tree is deeper than its level count");
                            auto& files_at_level = by_level[level];
                            const auto count = integer(*gs, "count");
                            const std::optional<size_t> node_count =
                                count && *count >= 0 ? std::optional<size_t>(static_cast<size_t>(*count)) : std::nullopt;
                            auto [it, inserted] = files_at_level.try_emplace(*name, node_count);
                            if (!inserted)
                                it->second = it->second && node_count ? std::optional(*it->second + *node_count) : std::nullopt;
                        }
                    }
                    self(self, *child, depth + 1);
                }
            };
            visit(visit, root, 1);

            m.levels.resize(m.total_levels);
            for (int level = 0; level < m.total_levels; ++level)
                for (const auto& [index, count] : by_level[level])
                    m.levels[level].push_back({file_at(index), count});
            if (env_index)
                m.environment = file_at(*env_index);
            // Georeferenced scans fill these; they are not applied yet.
            const auto non_default = [&](const char* key, const double identity) {
                const auto it = json.find(key);
                return it != json.end() && it->is_array() &&
                       std::ranges::any_of(*it, [&](const Json& v) { return v.is_number() && v.get<double>() != identity; });
            };
            if (integer(json, "epsg").value_or(0) != 0 || non_default("offset", 0.0) || non_default("shift", 0.0) ||
                non_default("scale", 1.0))
                LOG_WARN("LCC2: the manifest's epsg/offset/shift/scale are not applied; the scene loads in its local frame");
            if (!m.version.empty() && !m.version.starts_with("0."))
                LOG_WARN("LCC2: manifest version {} is newer than the 0.x format supported by this reader", m.version);
            return m;
        }

        SplatData decode(const fs::path& path, const std::string& type) {
            if (type == ".ply") {
                auto result = load_ply(path);
                if (!result)
                    throw std::runtime_error(from_lfs_error(result.error()).message);
                return std::move(result->value);
            }
            if (type == ".spz") {
                auto result = load_spz(path);
                if (!result)
                    throw std::runtime_error(result.error());
                return std::move(*result);
            }
            auto result = load_sog(path);
            if (!result)
                throw std::runtime_error(result.error().message);
            return std::move(*result);
        }

        SplatData merge(const std::vector<SplatData>& parts, const std::vector<glm::mat4>& transforms) {
            std::vector<std::pair<const SplatData*, glm::mat4>> inputs;
            inputs.reserve(parts.size());
            for (size_t i = 0; i < parts.size(); ++i)
                inputs.emplace_back(&parts[i], transforms[i]);
            auto merged = core::Scene::mergeSplatsWithTransforms(inputs, core::Scene::MergeStorageMode::Clone);
            if (!merged)
                throw std::runtime_error("Cannot merge the LCC2 chunks");
            return std::move(*merged);
        }
    } // namespace

    Result<Lcc2Manifest> parse_lcc2(const std::filesystem::path& path) {
        try {
            return parse_manifest(path);
        } catch (const std::exception& e) {
            return make_error(ErrorCode::INVALID_HEADER, std::string("Invalid LCC2: ") + e.what(), path);
        }
    }

    Result<void> validate_lcc2(const std::filesystem::path& path) {
        auto manifest = parse_lcc2(path);
        if (!manifest)
            return std::unexpected(manifest.error());
        for (const auto& level : manifest->levels)
            for (const auto& chunk : level) {
                std::error_code ec;
                if (!core::native_fs::is_regular_file(chunk.path, ec))
                    return make_error(ErrorCode::MISSING_REQUIRED_FILES, "LCC2 chunk is missing", chunk.path);
            }
        return {};
    }

    Result<SplatData> load_lcc2(const std::filesystem::path& path, const Lcc2LoadOptions& options) {
        try {
            const auto m = parse_manifest(path);
            const int level = options.lod_level < 0 ? m.total_levels + options.lod_level : options.lod_level;
            if (level < 0 || level >= m.total_levels)
                throw std::runtime_error("Requested LOD level out of range");
            const auto& chunks = m.levels[level];
            if (chunks.empty())
                throw std::runtime_error("LOD level " + std::to_string(level) + " has no chunks");

            // Decoding keeps every chunk until the merge; tensors stay on this thread.
            std::vector<SplatData> parts;
            std::vector<glm::mat4> transforms;
            parts.reserve(chunks.size());
            for (const auto& chunk : chunks) {
                const auto type = chunk_type(chunk.path, m.splat_type);
                auto part = decode(chunk.path, type);
                if (chunk.count && part.size() != *chunk.count)
                    throw std::runtime_error("Chunk " + core::path_to_utf8(chunk.path.filename()) + " holds " +
                                             std::to_string(part.size()) + " splats, the manifest says " +
                                             std::to_string(*chunk.count));
                parts.push_back(std::move(part));
                transforms.push_back(chunk_to_lichtfeld(type));
            }
            return merge(parts, transforms);
        } catch (const std::exception& e) {
            return make_error(ErrorCode::DECODING_FAILED, std::string("Failed to load LCC2: ") + e.what(), path);
        }
    }

    std::optional<SplatData> load_lcc2_environment(const std::filesystem::path& path) {
        try {
            const auto m = parse_manifest(path);
            if (!m.environment)
                return std::nullopt;
            std::error_code ec;
            if (!core::native_fs::is_regular_file(*m.environment, ec)) {
                LOG_DEBUG("LCC2: no environment file at {}", core::path_to_utf8(*m.environment));
                return std::nullopt;
            }
            const auto type = chunk_type(*m.environment, m.splat_type);
            std::vector<SplatData> parts;
            parts.push_back(decode(*m.environment, type));
            return merge(parts, {chunk_to_lichtfeld(type)});
        } catch (const std::exception& e) {
            LOG_WARN("LCC2: environment not loaded: {}", e.what());
            return std::nullopt;
        }
    }
} // namespace lfs::io
