/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "ssog.hpp"
#include "core/file_extensions.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/tensor_backend.hpp"
#include "formats/archive_member_names.hpp"
#include "io/atomic_output.hpp"
#include "io/splat_decimate.hpp"
#include "sogs.hpp"
#include "ssog_morton.hpp"
#include <algorithm>
#include <archive.h>
#include <archive_entry.h>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <deque>
#include <external/fast_float/include/fast_float/fast_float.h>
#include <format>
#include <fstream>
#include <future>
#include <list>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <regex>
#include <set>
#include <tbb/parallel_for.h>
#include <tbb/parallel_invoke.h>
#include <thread>
#include <zlib.h>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace lfs::io {
    namespace {
        namespace fs = lfs::core::native_fs;
        using Json = nlohmann::json;
        using core::Device;
        using core::Tensor;
        using Clock = std::chrono::steady_clock;
        // The streamed-SOG spec fixes the root manifest name.
        constexpr std::string_view SSOG_MANIFEST = "lod-meta.json";
        struct Cancelled {};
        void progress(const SsogSaveOptions& o, float p, const std::string& stage) {
            if (o.progress_callback && !o.progress_callback(p, stage))
                throw Cancelled{};
        }
        fs::path manifest_path(const fs::path& p) {
            return lfs::core::native_fs::is_directory(p) ? p / SSOG_MANIFEST : p;
        }
        size_t integer(const Json& j, const char* name) {
            if (!j.is_number_integer() || j.get<double>() < 0 ||
                j.get<double>() > static_cast<double>(INT_MAX))
                throw std::runtime_error(std::string("Invalid lod-meta.json ") + name);
            return j.get<size_t>();
        }
        fs::path related(const fs::path& base, const std::string& name) {
            const auto p = core::utf8_to_path(name);
            std::error_code error;
            const auto root = lfs::core::native_fs::weakly_canonical(base, error);
            const auto resolved = error ? fs::path{} : lfs::core::native_fs::weakly_canonical(base / p, error);
            if (error)
                throw std::runtime_error("Cannot resolve SSOG unit path: " + error.message());
            const auto rel = resolved.lexically_relative(root);
            if (rel.empty() || *rel.begin() == "..")
                throw std::runtime_error("Unit path escapes SSOG directory");
            return base / p;
        }
        // One provider owns either a directory root or bounded in-memory ZIP entries.
        class EntryProvider {
            fs::path base_;
            std::map<std::string, std::vector<uint8_t>> entries_;
            bool bundled_;
            std::string root_prefix_;
            uint64_t expansion_limit_ = MAX_ARCHIVE_BYTES;
            std::optional<std::vector<uint8_t>> license_bytes_;

            static std::string safe_name(const std::string& name) {
                const auto p = core::utf8_to_path(name);
                if (p.empty() || p.is_absolute() || p.has_root_name() || name.find('\\') != std::string::npos || name.find(':') != std::string::npos || name.find('\0') != std::string::npos)
                    throw std::runtime_error("Invalid SSOG entry path");
                for (const auto& part : p)
                    if (part == "..")
                        throw std::runtime_error("SSOG entry escapes archive root");
                const auto generic = p.lexically_normal().generic_u8string();
                return {reinterpret_cast<const char*>(generic.data()), generic.size()};
            }

            static std::string extension_of(const fs::path& path) {
                auto extension = lfs::core::path_to_utf8(path.extension());
                std::transform(extension.begin(), extension.end(), extension.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                return extension;
            }

        public:
            explicit EntryProvider(const fs::path& path) : bundled_(extension_of(path) == ".ssog" && !lfs::core::native_fs::is_directory(path)) {
                if (!bundled_) {
                    base_ = fs::absolute(manifest_path(path)).parent_path();
                    std::vector<fs::path> candidates;
                    for (const auto& entry : lfs::core::native_fs::directory_iterator(base_)) {
                        if (is_sog_license_member(core::path_to_utf8(entry.path().filename())) &&
                            lfs::core::native_fs::is_regular_file(lfs::core::native_fs::entry_symlink_status(base_, entry)))
                            candidates.push_back(lfs::core::native_fs::entry_path(base_, entry.path()));
                    }
                    std::sort(candidates.begin(), candidates.end());
                    for (const auto& candidate : candidates) {
                        const auto size = lfs::core::native_fs::file_size(candidate);
                        if (size > 64 * 1024)
                            continue;
                        std::vector<uint8_t> bytes(static_cast<size_t>(size));
                        std::ifstream file(lfs::core::native_fs::native_path(candidate), std::ios::binary);
                        if (size && !file.read(reinterpret_cast<char*>(bytes.data()),
                                               static_cast<std::streamsize>(size)))
                            throw std::runtime_error("Cannot read SSOG license");
                        license_bytes_ = std::move(bytes);
                        break;
                    }
                    return;
                }
                const auto size = lfs::core::native_fs::file_size(path);
                if (size < 4 || size > MAX_ARCHIVE_BYTES || size > std::numeric_limits<size_t>::max())
                    throw std::runtime_error("Invalid SSOG archive size (limit 4 GiB)");
                std::ifstream file(lfs::core::native_fs::native_path(path), std::ios::binary);
                std::vector<uint8_t> bytes(static_cast<size_t>(size));
                if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size)))
                    throw std::runtime_error("Cannot read complete SSOG archive");
                read_archive(bytes, std::string(SSOG_MANIFEST));
            }

            EntryProvider(const std::vector<uint8_t>& bytes, const std::string& manifest, uint64_t expansion_limit)
                : bundled_(true), expansion_limit_(expansion_limit) {
                read_archive(bytes, manifest);
            }

        private:
            void read_archive(const std::vector<uint8_t>& bytes, const std::string& manifest) {
                if (bytes.size() < 4 || bytes.size() > MAX_ARCHIVE_BYTES)
                    throw std::runtime_error("Invalid SOG/SSOG archive size");
                if (bytes[0] != 'P' || bytes[1] != 'K' || bytes[2] != 3 || bytes[3] != 4)
                    throw std::runtime_error("Invalid SSOG ZIP magic");
                std::unique_ptr<archive, decltype(&archive_read_free)> reader(archive_read_new(), archive_read_free);
                if (!reader || archive_read_support_format_zip(reader.get()) != ARCHIVE_OK ||
                    archive_read_open_memory(reader.get(), bytes.data(), bytes.size()) != ARCHIVE_OK)
                    throw std::runtime_error("Cannot open SSOG ZIP archive");
                archive_entry* entry = nullptr;
                std::vector<std::string> license_names;
                uint64_t total = 0;
                // Inner SOG chunks inherit the outer allowance; nested ZIP
                // compression must not multiply the original expansion limit.
                expansion_limit_ = std::min<uint64_t>(expansion_limit_,
                                                      std::max<uint64_t>(MAX_METADATA_BYTES, uint64_t(bytes.size()) * 20));
                size_t count = 0;
                int status;
                while ((status = archive_read_next_header(reader.get(), &entry)) == ARCHIVE_OK) {
                    if (++count > 1000000)
                        throw std::runtime_error("Too many SSOG archive entries");
                    const auto* raw_name = archive_member_name(entry);
                    if (!raw_name)
                        throw std::runtime_error("Missing SSOG archive entry name");
                    const auto name = safe_name(raw_name);
                    if (archive_entry_filetype(entry) == AE_IFDIR) {
                        if (archive_read_data_skip(reader.get()) != ARCHIVE_OK)
                            throw std::runtime_error("Invalid SSOG directory entry");
                        continue;
                    }
                    if (archive_entry_filetype(entry) != AE_IFREG || archive_entry_symlink(entry) || archive_entry_hardlink(entry) || archive_entry_is_encrypted(entry))
                        throw std::runtime_error("SSOG archive entries must be regular files");
                    const auto n = archive_entry_size(entry);
                    const auto basename = std::string_view(name).substr(name.find_last_of('/') + 1);
                    const bool is_license = is_sog_license_member(basename);
                    const auto dot = basename.rfind('.');
                    auto extension = dot == std::string_view::npos ? std::string{} : std::string(basename.substr(dot));
                    lfs::io::detail::ascii_lower_inplace(extension);
                    // A bundled unit contains several textures and uses the
                    // archive allowance, rather than a single image's limit.
                    // A streamed-SOG manifest scales with leaf count; a unit's
                    // meta.json (nested SOG archives) does not.
                    const bool is_ssog_manifest = manifest == SSOG_MANIFEST && basename == manifest;
                    const uint64_t limit = is_ssog_manifest       ? MAX_SSOG_MANIFEST_BYTES
                                           : extension == ".json" ? MAX_METADATA_BYTES
                                           : extension == ".sog"  ? MAX_ARCHIVE_BYTES
                                                                  : MAX_ENCODED_IMAGE_BYTES;
                    if (!archive_entry_size_is_set(entry) || n < 0 || (n == 0 && !is_license) || uint64_t(n) > limit || uint64_t(n) > expansion_limit_ - total)
                        throw std::runtime_error("SSOG archive entry exceeds size limit");
                    total += uint64_t(n);
                    auto [it, inserted] = entries_.try_emplace(name);
                    if (!inserted)
                        throw std::runtime_error("Duplicate SSOG archive entry");
                    if (is_license && n <= 64 * 1024)
                        license_names.push_back(name);
                    auto& data = it->second;
                    data.resize(static_cast<size_t>(n));
                    size_t offset = 0;
                    while (offset < data.size()) {
                        const auto got = archive_read_data(reader.get(), data.data() + offset, data.size() - offset);
                        if (got <= 0)
                            throw std::runtime_error("Truncated SSOG archive entry");
                        offset += static_cast<size_t>(got);
                    }
                }
                if (status != ARCHIVE_EOF)
                    throw std::runtime_error("Invalid SSOG archive headers");
                size_t manifests = 0;
                for (const auto& [name, unused] : entries_) {
                    const auto slash = name.rfind('/');
                    if (std::string_view(name).substr(slash == std::string::npos ? 0 : slash + 1) == manifest) {
                        ++manifests;
                        root_prefix_ = slash == std::string::npos ? std::string{} : name.substr(0, slash);
                    }
                }
                if (manifests != 1)
                    throw std::runtime_error("Archive must contain exactly one " + manifest);
                if (!root_prefix_.empty())
                    root_prefix_ += '/';
                for (const auto& name : license_names) {
                    const bool root_license = name.starts_with(root_prefix_) &&
                                              is_sog_license_member(std::string_view(name).substr(root_prefix_.size()));
                    if (entries_.at(name).empty() && !root_license)
                        throw std::runtime_error("Empty SSOG entry is not a root license");
                    if (root_license && !license_bytes_)
                        license_bytes_ = entries_.at(name);
                }
            }

        public:
            const std::optional<std::vector<uint8_t>>& license_bytes() const {
                return license_bytes_;
            }

            Result<std::vector<uint8_t>> read(const std::string& raw_name, size_t limit) const {
                try {
                    const auto name = safe_name(raw_name);
                    if (bundled_) {
                        const auto it = entries_.find(root_prefix_ + name);
                        if (it == entries_.end())
                            return make_error(ErrorCode::MISSING_REQUIRED_FILES, "Missing SSOG entry: " + name);
                        if (it->second.size() > limit)
                            return make_error(ErrorCode::CORRUPTED_DATA, "Invalid SSOG entry size: " + name);
                        return it->second;
                    }
                    const auto path = related(base_, name);
                    const auto size = lfs::core::native_fs::file_size(path);
                    if (!size || size > limit)
                        return make_error(ErrorCode::CORRUPTED_DATA, "Invalid SSOG entry size", path);
                    std::vector<uint8_t> data(static_cast<size_t>(size));
                    std::ifstream file(lfs::core::native_fs::native_path(path), std::ios::binary);
                    if (!file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size)))
                        return make_error(ErrorCode::READ_FAILURE, "Cannot read complete SSOG entry", path);
                    return data;
                } catch (const std::exception& e) { return make_error(ErrorCode::READ_FAILURE, e.what()); }
            }
            Json json(const std::string& name, const size_t limit = MAX_METADATA_BYTES) const {
                auto bytes = read(name, limit);
                if (!bytes)
                    throw std::runtime_error(bytes.error().message);
                return Json::parse(bytes->begin(), bytes->end());
            }
            Json unit_metadata(const std::string& manifest) const {
                if (extension_of(fs::path(manifest)) != ".sog")
                    return json(manifest);
                auto bytes = read(manifest, MAX_ARCHIVE_BYTES);
                if (!bytes)
                    throw std::runtime_error(bytes.error().message);
                return EntryProvider(*bytes, "meta.json", expansion_limit_).json("meta.json");
            }
            Result<SogDirectoryReconstruct> prepare(const std::string& manifest) const {
                if (extension_of(fs::path(manifest)) == ".sog") {
                    auto bytes = read(manifest, MAX_ARCHIVE_BYTES);
                    if (!bytes)
                        return std::unexpected(bytes.error());
                    return EntryProvider(*bytes, "meta.json", expansion_limit_).prepare("meta.json");
                }
                auto prefix = lfs::core::path_to_generic_utf8(fs::path(manifest).parent_path());
                if (!prefix.empty())
                    prefix += '/';
                return prepare_sog_entries([this](const std::string& name, size_t limit) { return read(name, limit); }, prefix);
            }
        };

        // Unit workers encode concurrently; only complete entry writes share a lock.
        class UnitArchiveSink final : public SogSink {
            SogSink& archive_;
            std::mutex& mutex_;
            std::string prefix_;

        public:
            UnitArchiveSink(SogSink& archive, std::mutex& mutex, std::string prefix)
                : archive_(archive), mutex_(mutex), prefix_(std::move(prefix)) {}
            Result<void> add_file(const std::string& name, const void* data, size_t size) override {
                std::lock_guard lock(mutex_);
                return archive_.add_file(prefix_ + name, data, size);
            }
        };
        struct Manifest {
            Json json;
            std::shared_ptr<EntryProvider> entries;
            std::vector<std::map<size_t, size_t>> files;
            std::vector<int> sh_degrees; // per unit file
        };
        // SH degree a SOG unit's meta.json declares (bands, or the coefficient count).
        int unit_sh_degree(const Json& meta) {
            if (!meta.is_object() || !meta.contains("shN"))
                return 0;
            const auto& shN = meta["shN"];
            if (shN.contains("bands") && shN["bands"].is_number_integer())
                return std::clamp(shN["bands"].get<int>(), 0, 3);
            const int coeffs = shN.value("coeffs", 0);
            return coeffs >= 15 ? 3 : coeffs >= 8 ? 2
                                  : coeffs >= 3   ? 1
                                                  : 0;
        }
        Manifest parse_manifest(const fs::path& path) {
            auto entries = std::make_shared<EntryProvider>(path);
            Manifest m{entries->json(std::string(SSOG_MANIFEST), MAX_SSOG_MANIFEST_BYTES), entries, {}};
            const auto& j = m.json;
            if (!j.is_object())
                throw std::runtime_error("Invalid lod-meta.json object");
            if (j.contains("version") && j.at("version") != 1)
                throw std::runtime_error("Unsupported lod-meta.json version");
            const auto levels = integer(j.at("lodLevels"), "lodLevels");
            if (!levels || levels > 1024)
                throw std::runtime_error("Invalid lod-meta.json lodLevels");
            if (!j.at("filenames").is_array())
                throw std::runtime_error("Invalid lod-meta.json filenames");
            std::vector<size_t> unit_counts;
            std::set<fs::path> unique;
            for (const auto& name : j.at("filenames")) {
                const auto unit = core::utf8_to_path(name.get<std::string>()).lexically_normal();
                if (!unique.insert(unit).second)
                    throw std::runtime_error("Duplicate SOG unit filename");
                const auto meta = m.entries->unit_metadata(lfs::core::path_to_generic_utf8(unit));
                unit_counts.push_back(integer(meta.at("count"), "unit count"));
                m.sh_degrees.push_back(unit_sh_degree(meta));
            }
            m.files.resize(levels);
            std::vector<size_t> counts(levels);
            using Range = std::pair<size_t, size_t>;
            std::vector<std::vector<Range>> ranges(unit_counts.size());
            std::vector<int> owner(unit_counts.size(), -1);
            const auto visit = [&](auto&& self, const Json& node, int depth) -> void {
                if (depth > 64 || !node.is_object())
                    throw std::runtime_error("Invalid lod-meta.json tree");
                const auto& bound = node.at("bound");
                for (const char* side : {"min", "max"}) {
                    if (!bound.at(side).is_array() || bound.at(side).size() != 3)
                        throw std::runtime_error("Invalid tree bound");
                    for (const auto& v : bound.at(side))
                        if (!v.is_number() || !std::isfinite(v.get<double>()))
                            throw std::runtime_error("Invalid tree bound");
                }
                for (int a = 0; a < 3; ++a)
                    if (bound["min"][a].get<double>() > bound["max"][a].get<double>())
                        throw std::runtime_error("Inverted tree bound");
                if (node.contains("errors")) {
                    const auto& errors = node["errors"];
                    if (!errors.is_array() || errors.size() != levels)
                        throw std::runtime_error("Invalid LOD errors");
                    for (const auto& e : errors)
                        if (!e.is_number() || !std::isfinite(e.get<double>()) || e.get<double>() < 0)
                            throw std::runtime_error("Invalid LOD errors");
                }
                if (node.contains("children")) {
                    if (node.contains("lods") || !node["children"].is_array() || node["children"].size() != 2)
                        throw std::runtime_error("Invalid tree children");
                    for (const auto& child : node["children"])
                        self(self, child, depth + 1);
                } else {
                    if (!node.at("lods").is_object())
                        throw std::runtime_error("Invalid tree lods");
                    for (const auto& [key, ref] : node["lods"].items()) {
                        size_t l = 0;
                        const auto [end, ec] = std::from_chars(key.data(), key.data() + key.size(), l);
                        if (ec != std::errc{} || end != key.data() + key.size() || l >= levels)
                            throw std::runtime_error("Invalid LOD level reference");
                        const size_t f = integer(ref.at("file"), "file index");
                        const size_t off = integer(ref.at("offset"), "offset");
                        const size_t n = integer(ref.at("count"), "count");
                        if (f >= unit_counts.size())
                            throw std::runtime_error("LOD file index out of range");
                        if (off > unit_counts[f] || n > unit_counts[f] - off)
                            throw std::runtime_error("LOD offset/count beyond unit count");
                        if (owner[f] != -1 && owner[f] != static_cast<int>(l))
                            throw std::runtime_error("SOG unit shared by different LODs");
                        owner[f] = static_cast<int>(l);
                        ranges[f].emplace_back(off, n);
                        m.files[l][f] += n;
                        counts[l] += n;
                    }
                }
            };
            visit(visit, j.at("tree"), 0);
            for (size_t f = 0; f < ranges.size(); ++f) {
                if (ranges[f].empty())
                    continue;
                std::sort(ranges[f].begin(), ranges[f].end());
                size_t end = 0;
                for (auto [off, n] : ranges[f]) {
                    if (off != end)
                        throw std::runtime_error("LOD unit ranges overlap or contain gaps");
                    end += n;
                }
                if (end != unit_counts[f])
                    throw std::runtime_error("LOD unit count mismatch");
            }
            if (j.contains("counts")) {
                if (!j["counts"].is_array() || j["counts"].size() != levels)
                    throw std::runtime_error("Invalid lod-meta.json counts");
                for (size_t l = 0; l < levels; ++l)
                    if (integer(j["counts"][l], "counts") != counts[l])
                        throw std::runtime_error("LOD count mismatch");
            }
            if (j.contains("count") && integer(j["count"], "count") != std::accumulate(counts.begin(), counts.end(), size_t{0}))
                throw std::runtime_error("Total LOD count mismatch");
            if (j.contains("environment"))
                (void)m.entries->json(j["environment"].get<std::string>());
            return m;
        }

        // Keep partition attributes on the host. Memory-budgeted exports also
        // retain immutable CUDA attributes for device row gathers.
        struct HostSplats {
            int degree = 0;
            float scale = 1;
            bool antialiased = false;
            Tensor means, sh0, shN, scaling, rotation, opacity, opacity_linear;
            Tensor device_means, device_sh0, device_shN, device_scaling, device_rotation, device_opacity, device_opacity_linear;
            size_t size() const { return means.is_valid() ? means.size(0) : 0; }
            explicit HostSplats(const SplatData& s, bool resident = false)
                : degree(s.get_max_sh_degree()),
                  scale(s.get_scene_scale()),
                  antialiased(s.is_antialiased()),
                  means(s.means().to_pageable_host()),
                  sh0(resident ? Tensor{} : s.sh0().to_pageable_host()),
                  shN(resident ? Tensor{} : s.shN_canonical_cpu()),
                  scaling(s.scaling_raw().to_pageable_host()),
                  rotation(s.rotation_raw().to_pageable_host()),
                  opacity(resident ? Tensor{} : s.opacity_raw().to_pageable_host()),
                  opacity_linear((!resident && s.has_linear_opacity())
                                     ? s.opacity_linear_raw().to_pageable_host()
                                     : Tensor{}) {
                if (resident) {
                    const auto borrow_gpu = [](const Tensor& t) {
                        return t.device() == Device::GPU ? t : t.gpu();
                    };
                    device_means = borrow_gpu(s.means());
                    device_sh0 = borrow_gpu(s.sh0());
                    device_shN = borrow_gpu(s.shN_raw().device() == Device::CPU
                                                ? s.shN_canonical_cpu()
                                                : s.shN_canonical());
                    device_scaling = borrow_gpu(s.scaling_raw());
                    device_rotation = borrow_gpu(s.rotation_raw());
                    device_opacity = borrow_gpu(s.opacity_raw());
                    if (s.has_linear_opacity())
                        device_opacity_linear = borrow_gpu(s.opacity_linear_raw());
                }
            }
            HostSplats() = default;
            SplatData materialize(const std::vector<int>& rows) const {
                const bool resident = device_means.is_valid();
                const auto indices = Tensor::from_vector(rows, {rows.size()}, resident ? Device::GPU : Device::CPU);
                const auto gather = [&](const Tensor& host, const Tensor& device) {
                    auto selected = (resident ? device : host).index_select(0, indices);
                    return resident ? selected : selected.gpu();
                };
                auto rest = degree ? gather(shN, device_shN) : Tensor::empty({rows.size(), 0, 3}, Device::GPU);
                SplatData out(degree, gather(means, device_means), gather(sh0, device_sh0), std::move(rest), gather(scaling, device_scaling), gather(rotation, device_rotation), gather(opacity, device_opacity), scale);
                out.set_antialiased(antialiased);
                if (resident ? device_opacity_linear.is_valid() : opacity_linear.is_valid())
                    out.set_opacity_linear(gather(opacity_linear, device_opacity_linear));
                return out;
            }
            void filter(const Tensor& keep) {
                for (auto* t : {&means, &sh0, &scaling, &rotation, &opacity, &opacity_linear})
                    if (t->is_valid())
                        *t = t->index_select(0, keep);
                if (degree && shN.is_valid())
                    shN = shN.index_select(0, keep);
                if (device_means.is_valid()) {
                    const auto ids = keep.gpu();
                    for (auto* t : {&device_means, &device_sh0, &device_scaling, &device_rotation, &device_opacity, &device_opacity_linear})
                        if (t->is_valid())
                            *t = t->index_select(0, ids);
                    if (degree)
                        device_shN = device_shN.index_select(0, ids);
                }
            }
        };
        SplatData concatenate(std::vector<HostSplats>& parts, const size_t metadata_part_count = SIZE_MAX) {
            int degree = 0;
            size_t count = 0;
            bool all_antialiased = false;
            bool saw_nonempty = false;
            bool any_linear_opacity = false;
            const size_t meta_limit = std::min(parts.size(), metadata_part_count);
            for (size_t idx = 0; idx < parts.size(); ++idx) {
                const auto& p = parts[idx];
                degree = std::max(degree, p.degree);
                count += p.size();
                any_linear_opacity = any_linear_opacity || p.opacity_linear.is_valid();
                if (idx < meta_limit && p.size() > 0) {
                    all_antialiased = saw_nonempty ? (all_antialiased && p.antialiased) : p.antialiased;
                    saw_nonempty = true;
                }
            }
            const size_t k = (degree + 1) * (degree + 1) - 1;
            std::vector<Tensor> means, sh0, scaling, rotation, opacity, opacity_linear;
            auto shN = Tensor::zeros({count, k, 3}, Device::CPU);
            size_t offset = 0;
            auto* rest = shN.ptr<float>();
            for (const auto& p : parts) {
                means.push_back(p.means);
                sh0.push_back(p.sh0.reshape({static_cast<int>(p.size()), 1, 3}));
                scaling.push_back(p.scaling);
                rotation.push_back(p.rotation);
                opacity.push_back(p.opacity.reshape({static_cast<int>(p.size()), 1}));
                if (any_linear_opacity) {
                    opacity_linear.push_back(
                        p.opacity_linear.is_valid()
                            ? p.opacity_linear.reshape({static_cast<int>(p.size()), 1})
                            : p.opacity.reshape({static_cast<int>(p.size()), 1}).sigmoid());
                }
                const size_t pk = (p.degree + 1) * (p.degree + 1) - 1;
                if (pk) {
                    const auto* source = p.shN.ptr<float>();
                    for (size_t i = 0; i < p.size(); ++i)
                        std::copy_n(source + i * pk * 3, pk * 3, rest + (offset + i) * k * 3);
                }
                offset += p.size();
            }
            if (!count)
                return SplatData(0, Tensor::empty({0, 3}, Device::GPU), Tensor::empty({0, 1, 3}, Device::GPU), Tensor::empty({0, 0, 3}, Device::GPU), Tensor::empty({0, 3}, Device::GPU), Tensor::empty({0, 4}, Device::GPU), Tensor::empty({0, 1}, Device::GPU), 1);
            SplatData out(degree, Tensor::cat(means).gpu(), Tensor::cat(sh0).gpu(), shN.gpu(), Tensor::cat(scaling).gpu(), Tensor::cat(rotation).gpu(), Tensor::cat(opacity).gpu(), 1);
            out.set_antialiased(all_antialiased);
            if (any_linear_opacity && !opacity_linear.empty())
                out.set_opacity_linear(Tensor::cat(opacity_linear).cuda());
            return out;
        }
        struct Bound {
            std::array<double, 3> min{INFINITY, INFINITY, INFINITY}, max{-INFINITY, -INFINITY, -INFINITY};
            void add(const Bound& b) {
                for (int a = 0; a < 3; ++a) {
                    min[a] = std::min(min[a], b.min[a]);
                    max[a] = std::max(max[a], b.max[a]);
                }
            }
            Json json() const { return {{"min", min}, {"max", max}}; }
            int axis() const {
                int a = 0;
                for (int b = 1; b < 3; ++b)
                    if (max[b] - min[b] > max[a] - min[a])
                        a = b;
                return a;
            }
        };
        Bound splat_bound(const float* means, const float* rotation, const float* scaling, size_t i) {
            const float* q = rotation + i * 4;
            const double len = std::sqrt(double(q[0]) * q[0] + double(q[1]) * q[1] + double(q[2]) * q[2] + double(q[3]) * q[3]);
            if (!std::isfinite(len) || len == 0)
                throw std::runtime_error("Invalid quaternion in SSOG input");
            const double w = q[0] / len, x = q[1] / len, y = q[2] / len, z = q[3] / len;
            const double r[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)}, {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)}, {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}};
            std::array<double, 3> scales;
            for (int c = 0; c < 3; ++c)
                scales[c] = std::exp(double(scaling[i * 3 + c]));
            Bound b;
            for (int a = 0; a < 3; ++a) {
                double extent = 0;
                for (int c = 0; c < 3; ++c)
                    extent += std::abs(r[a][c]) * scales[c];
                const double p = means[i * 3 + a];
                b.min[a] = p - extent;
                b.max[a] = p + extent;
                if (!std::isfinite(b.min[a]) || !std::isfinite(b.max[a]))
                    throw std::runtime_error("Non-finite geometry in SSOG input");
            }
            return b;
        }
        struct TreeNode {
            size_t begin, end;
            Bound centroids;
            int left = -1, right = -1;
        };
        struct Unit {
            int level, index;
            std::vector<int> rows;
            std::vector<size_t> bins;
        };
        struct TempDirectory {
            fs::path path;
            ~TempDirectory() {
                std::error_code ec;
                lfs::core::native_fs::remove_all(path, ec);
            }
        };
        // Match the reference's JSON number rounding without altering provenance strings.
        void round_numbers(Json& j) {
            if (j.is_number_float()) {
                const double v = j.get<double>();
                if (std::trunc(v) == v && std::abs(v) < 9e18) {
                    j = static_cast<int64_t>(v);
                    return;
                }
                char buf[64];
                const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::general, 7);
                if (ec != std::errc{})
                    throw std::runtime_error("Cannot encode manifest number");
                double rounded;
                fast_float::from_chars(buf, end, rounded);
                if (std::trunc(rounded) == rounded && std::abs(rounded) < 9e18)
                    j = static_cast<int64_t>(rounded);
                else
                    j = rounded;
            } else if (j.is_structured())
                for (auto& value : j)
                    round_numbers(value);
        }
    } // namespace

    Result<void> validate_ssog(const std::filesystem::path& p) {
        try {
            (void)parse_manifest(p);
            return {};
        } catch (const std::exception& e) { return make_error(ErrorCode::INVALID_HEADER, std::string("Invalid SSOG: ") + e.what(), p); }
    }
    Result<SplatData> load_ssog(const std::filesystem::path& p, const SsogLoadOptions& options,
                                std::optional<std::vector<uint8_t>>* license_bytes) {
        try {
            if (license_bytes)
                license_bytes->reset();
            const auto m = parse_manifest(p);
            if (license_bytes)
                *license_bytes = m.entries->license_bytes();
            const int level = options.lod_level < 0 ? static_cast<int>(m.files.size()) + options.lod_level : options.lod_level;
            if (level < 0 || level >= static_cast<int>(m.files.size()))
                throw std::runtime_error("Requested LOD level out of range");
            std::vector<HostSplats> parts;
            // Read and WebP-decode one unit ahead, but reconstruct CUDA tensors only
            // on this thread. The queued work owns CPU buffers and uses no CUDA state.
            std::vector<std::pair<std::string, size_t>> files;
            for (auto [file, expected] : m.files[level])
                files.emplace_back(m.json["filenames"][file].get<std::string>(), expected);
            const auto prepare = [&](size_t i) {
                return std::async(std::launch::async, [entries = m.entries, name = files[i].first] { return entries->prepare(name); });
            };
            std::future<Result<SogDirectoryReconstruct>> next;
            if (!files.empty())
                next = prepare(0);
            for (size_t i = 0; i < files.size(); ++i) {
                auto ready = next.get();
                if (!ready)
                    throw std::runtime_error(ready.error().message);
                if (i + 1 < files.size())
                    next = prepare(i + 1);
                auto unit = (*ready)();
                if (!unit)
                    throw std::runtime_error(unit.error().message);
                if (unit->size() != files[i].second)
                    throw std::runtime_error("Decoded SOG unit count mismatch");
                parts.emplace_back(*unit);
            }
            const size_t scene_part_count = parts.size();
            if (m.json.contains("environment")) {
                auto ready = m.entries->prepare(m.json["environment"].get<std::string>());
                if (!ready)
                    throw std::runtime_error(ready.error().message);
                auto env = (*ready)();
                if (!env)
                    throw std::runtime_error(env.error().message);
                parts.emplace_back(*env);
            }
            return concatenate(parts, scene_part_count);
        } catch (const std::exception& e) { return make_error(ErrorCode::DECODING_FAILED, std::string("Failed to load SSOG: ") + e.what(), p); }
    }

    namespace {
        // Host memory for decoded units kept for the tiles that share them: a unit holds the
        // ranges of many tiles of one level, which the view asks for together. A unit of
        // ~512K SH3 splats takes ~120 MB, so this keeps about eight; the newest unit stays
        // even when it alone exceeds the limit.
        constexpr std::uint64_t kUnitCacheBytes = 1ull << 30;
        // Leaves are small (the format chunks for its own streaming), so a tile of level L
        // covers the smallest tree node holding at most this many level-L splats: coarse
        // levels span large regions and finer levels split them, as in 3D Tiles. Per-tile
        // overhead then stays negligible next to the content.
        constexpr std::uint64_t kTileSplats = 65'536;
        // Environment splats surround the scene: a box no frustum or distance test rejects.
        constexpr float kUnboundedHalfExtent = 1e18f;

        lfs::Error ssog_tile_error(std::string detail, const fs::path& path) {
            lfs::SmallFields fields;
            fields.add("path", core::path_to_utf8(path));
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::DataLoss,
                .domain = lfs::ErrorDomain::IO,
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = std::move(fields),
            });
        }

        struct UnitRange {
            std::size_t unit = 0; // index into the source's unit names
            std::size_t offset = 0;
            std::size_t count = 0;
        };
        using TileContent = std::vector<UnitRange>;

        // Streamed SOG as a tile tree of REPLACE tiles, one level per tile: a tile of
        // level L holds that level's rows for a tree node and refines into the level L-1
        // tiles of the nodes below it. The environment, when present, is a sibling of the
        // tree under a content-less root and always draws.
        class SsogTileSource final : public SplatTileSource {
        public:
            std::vector<SplatTile> tiles_;
            std::vector<TileContent> contents_;
            std::shared_ptr<EntryProvider> entries_;
            std::vector<std::string> units_;
            fs::path path_;

            std::span<const SplatTile> tiles() const override { return tiles_; }

            lfs::Result<core::SplatData> load_tile(const std::uint32_t tile) const override {
                try {
                    if (tile >= tiles_.size() || tiles_[tile].splat_count == 0)
                        throw std::runtime_error(std::format("SSOG tile {} has no content", tile));
                    // Ranges are grouped by unit, so each unit is gathered once.
                    std::vector<SplatData> parts;
                    const auto& ranges = contents_[tile];
                    for (std::size_t begin = 0; begin < ranges.size();) {
                        std::size_t end = begin;
                        std::vector<int> rows;
                        const auto unit = decoded(ranges[begin].unit);
                        for (; end < ranges.size() && ranges[end].unit == ranges[begin].unit; ++end) {
                            const auto& range = ranges[end];
                            if (unit->size() < range.offset + range.count)
                                throw std::runtime_error("Decoded SOG unit count mismatch");
                            for (std::size_t row = range.offset; row < range.offset + range.count; ++row)
                                rows.push_back(static_cast<int>(row));
                        }
                        parts.push_back(unit->materialize(rows));
                        begin = end;
                    }
                    if (parts.size() == 1)
                        return std::move(parts.front());
                    std::vector<std::uint32_t> indices(parts.size());
                    std::iota(indices.begin(), indices.end(), 0u);
                    auto merged = merge_splat_tiles(*this, indices, [&](const std::uint32_t i) { return &parts[i]; });
                    if (!merged)
                        throw std::runtime_error("tile has no splats");
                    return std::move(*merged);
                } catch (const std::exception& e) {
                    // LFS-CENSUS-OK(empty-catch): tile decode failures become structured per-tile IO errors.
                    return ssog_tile_error(std::format("SSOG tile {}: {}", tile, e.what()), path_);
                }
            }

        private:
            using Decoded = std::shared_ptr<const HostSplats>;

            // One decode per unit at a time; concurrent requests wait for the same result.
            Decoded decoded(const std::size_t unit) const {
                std::promise<Decoded> promise;
                std::shared_future<Decoded> future;
                bool decode = false;
                {
                    std::lock_guard lock(mutex_);
                    const auto it = std::ranges::find(lru_, unit, &CachedUnit::unit);
                    if (it != lru_.end()) {
                        lru_.splice(lru_.begin(), lru_, it);
                        future = it->future;
                    } else {
                        future = promise.get_future().share();
                        lru_.push_front({unit, future, 0});
                        decode = true;
                    }
                }
                if (decode) {
                    std::uint64_t bytes = 0;
                    bool decoded_ok = false;
                    try {
                        auto ready = entries_->prepare(units_[unit]);
                        if (!ready)
                            throw std::runtime_error(ready.error().message);
                        auto data = (*ready)();
                        if (!data)
                            throw std::runtime_error(data.error().message);
                        auto host = std::make_shared<const HostSplats>(*data);
                        for (const auto* tensor : {&host->means, &host->sh0, &host->shN, &host->scaling, &host->rotation,
                                                   &host->opacity})
                            if (tensor->is_valid())
                                bytes += tensor->numel() * sizeof(float);
                        promise.set_value(std::move(host));
                        decoded_ok = true;
                    } catch (const std::exception&) {
                        // LFS-CENSUS-OK(empty-catch): the failure reaches every waiter through the future; a later request retries.
                        {
                            std::lock_guard lock(mutex_);
                            std::erase_if(lru_, [unit](const CachedUnit& entry) { return entry.unit == unit; });
                        }
                        promise.set_exception(std::current_exception());
                    }
                    if (decoded_ok) {
                        std::lock_guard lock(mutex_);
                        if (const auto it = std::ranges::find(lru_, unit, &CachedUnit::unit); it != lru_.end()) {
                            it->bytes = bytes;
                            cached_bytes_ += bytes;
                        }
                        // Evict least recently used units; units still decoding count nothing yet.
                        while (cached_bytes_ > kUnitCacheBytes && lru_.size() > 1) {
                            cached_bytes_ -= lru_.back().bytes;
                            lru_.pop_back();
                        }
                    }
                }
                return future.get();
            }

            struct CachedUnit {
                std::size_t unit = 0;
                std::shared_future<Decoded> future;
                std::uint64_t bytes = 0; // host memory once decoded
            };
            mutable std::mutex mutex_;
            mutable std::list<CachedUnit> lru_; // most recent first
            mutable std::uint64_t cached_bytes_ = 0;
        };

        // The manifest's spatial tree, with per-level splat counts summed over subtrees.
        struct LodNode {
            glm::vec3 center{0.0f};
            glm::vec3 half{0.0f};
            std::vector<std::uint32_t> children;
            std::vector<std::uint64_t> counts;          // splats per level in the subtree
            std::vector<std::vector<UnitRange>> ranges; // leaves only: rows per level
        };

        std::uint32_t read_tree(const Json& node, const std::size_t levels, std::vector<LodNode>& nodes) {
            const auto index = static_cast<std::uint32_t>(nodes.size());
            nodes.emplace_back();
            glm::vec3 lo, hi;
            for (int a = 0; a < 3; ++a) {
                lo[a] = node["bound"]["min"][a].get<float>();
                hi[a] = node["bound"]["max"][a].get<float>();
            }
            nodes[index].center = (lo + hi) * 0.5f;
            nodes[index].half = (hi - lo) * 0.5f;
            nodes[index].counts.assign(levels, 0);
            if (node.contains("children")) {
                for (const auto& child : node["children"]) {
                    const auto c = read_tree(child, levels, nodes);
                    nodes[index].children.push_back(c);
                    for (std::size_t l = 0; l < levels; ++l)
                        nodes[index].counts[l] += nodes[c].counts[l];
                }
                return index;
            }
            nodes[index].ranges.resize(levels);
            for (const auto& [key, ref] : node["lods"].items()) {
                std::size_t level = 0;
                std::from_chars(key.data(), key.data() + key.size(), level);
                const UnitRange range{.unit = ref.at("file").get<std::size_t>(),
                                      .offset = ref.at("offset").get<std::size_t>(),
                                      .count = ref.at("count").get<std::size_t>()};
                if (range.count == 0)
                    continue;
                nodes[index].ranges[level].push_back(range);
                nodes[index].counts[level] += range.count;
            }
            return index;
        }

        struct TileBuilder {
            const std::vector<LodNode>& nodes;
            const std::vector<int>& sh_degrees;

            struct Built {
                SplatTile tile;
                TileContent content;
                std::vector<Built> children;
            };

            // Topmost nodes under `node` whose level-`level` content fits one tile.
            void cut(const std::uint32_t node, const std::size_t level, std::vector<std::uint32_t>& out) const {
                if (nodes[node].children.empty() || nodes[node].counts[level] <= kTileSplats) {
                    out.push_back(node);
                    return;
                }
                for (const auto child : nodes[node].children)
                    cut(child, level, out);
            }

            void gather(const std::uint32_t node, const std::size_t level, TileContent& out) const {
                if (nodes[node].counts[level] == 0)
                    return;
                if (nodes[node].children.empty()) {
                    out.insert(out.end(), nodes[node].ranges[level].begin(), nodes[node].ranges[level].end());
                    return;
                }
                for (const auto child : nodes[node].children)
                    gather(child, level, out);
            }

            Built make(const std::uint32_t node, const std::size_t level) const {
                Built built;
                const auto& n = nodes[node];
                built.tile.center = n.center;
                built.tile.half_axes = glm::mat3(n.half.x, 0, 0, 0, n.half.y, 0, 0, 0, n.half.z);
                // Levels are chosen by distance, as PlayCanvas does; geometric_error holds the
                // value at the default LOD distances.
                built.tile.lod_level = static_cast<int>(level);
                built.tile.geometric_error = distance_lod_error(built.tile.lod_level, {});
                built.tile.splat_count = n.counts[level];
                // Ranges sorted by unit and joined where contiguous, so a load gathers each
                // unit once.
                TileContent ranges;
                gather(node, level, ranges);
                std::ranges::sort(ranges, {}, [](const UnitRange& r) { return std::pair(r.unit, r.offset); });
                for (const auto& range : ranges) {
                    built.tile.sh_degree = std::max(built.tile.sh_degree, sh_degrees[range.unit]);
                    if (!built.content.empty() && built.content.back().unit == range.unit &&
                        built.content.back().offset + built.content.back().count == range.offset)
                        built.content.back().count += range.count;
                    else
                        built.content.push_back(range);
                }
                if (level > 0) {
                    std::vector<std::uint32_t> finer;
                    cut(node, level - 1, finer);
                    for (const auto child : finer)
                        built.children.push_back(make(child, level - 1));
                }
                return built;
            }
        };
        using BuiltTile = TileBuilder::Built;

        // Breadth-first so every tile's children are contiguous.
        void flatten(BuiltTile& root, SsogTileSource& source) {
            std::deque<std::pair<BuiltTile*, std::uint32_t>> queue{{&root, 0u}};
            source.tiles_.push_back(root.tile);
            source.contents_.push_back(root.content);
            while (!queue.empty()) {
                auto [built, self] = queue.front();
                queue.pop_front();
                source.tiles_[self].first_child = static_cast<std::uint32_t>(source.tiles_.size());
                source.tiles_[self].child_count = static_cast<std::uint32_t>(built->children.size());
                for (auto& child : built->children) {
                    child.tile.parent = self;
                    const auto index = static_cast<std::uint32_t>(source.tiles_.size());
                    source.tiles_.push_back(child.tile);
                    source.contents_.push_back(child.content);
                    queue.emplace_back(&child, index);
                }
            }
        }
    } // namespace

    lfs::Result<std::shared_ptr<SplatTileSource>> open_ssog_tiles(const std::filesystem::path& p,
                                                                  std::optional<std::vector<uint8_t>>* license_bytes) {
        try {
            if (license_bytes)
                license_bytes->reset();
            const auto m = parse_manifest(p);
            if (license_bytes)
                *license_bytes = m.entries->license_bytes();
            auto source = std::make_shared<SsogTileSource>();
            source->entries_ = m.entries;
            source->path_ = p;
            source->distance_lod = true;
            for (const auto& name : m.json["filenames"])
                source->units_.push_back(name.get<std::string>());
            const std::size_t levels = m.files.size();
            std::vector<LodNode> nodes;
            read_tree(m.json.at("tree"), levels, nodes);
            const TileBuilder builder{nodes, m.sh_degrees};
            std::vector<std::uint32_t> coarsest;
            builder.cut(0, levels - 1, coarsest);
            BuiltTile root;
            if (coarsest.size() == 1) {
                root = builder.make(coarsest.front(), levels - 1);
            } else {
                root.tile.center = nodes[0].center;
                root.tile.half_axes = glm::mat3(nodes[0].half.x, 0, 0, 0, nodes[0].half.y, 0, 0, 0, nodes[0].half.z);
                for (const auto node : coarsest)
                    root.children.push_back(builder.make(node, levels - 1));
            }
            if (m.json.contains("environment")) {
                const auto unit = source->units_.size();
                source->units_.push_back(m.json["environment"].get<std::string>());
                const auto meta = m.entries->unit_metadata(source->units_.back());
                const auto count = integer(meta.at("count"), "environment count");
                BuiltTile environment;
                environment.tile.half_axes = glm::mat3(kUnboundedHalfExtent);
                environment.tile.splat_count = count;
                environment.tile.sh_degree = unit_sh_degree(meta);
                environment.content = {UnitRange{.unit = unit, .offset = 0, .count = count}};
                BuiltTile top;
                top.tile.half_axes = glm::mat3(kUnboundedHalfExtent);
                top.children.push_back(std::move(root));
                top.children.push_back(std::move(environment));
                root = std::move(top);
            }
            flatten(root, *source);
            std::uint64_t splats = 0;
            for (const auto& tile : source->tiles_)
                splats += tile.splat_count;
            LOG_INFO("SSOG '{}': {} tiles, {} splats over {} levels", core::path_to_utf8(p), source->tiles_.size(),
                     splats, m.files.size());
            return source;
        } catch (const std::exception& e) {
            // LFS-CENSUS-OK(empty-catch): the public parser boundary returns a structured IO error.
            return ssog_tile_error(std::format("Failed to load SSOG: {}", e.what()), p);
        }
    }

    Result<void> save_ssog(const SplatData& input, const SsogSaveOptions& o) {
        if (input.temporal_time_range.has_value())
            return make_error(ErrorCode::UNSUPPORTED_FORMAT, "This format cannot preserve temporal splat motion", o.output_path);
        try {
            const auto started = Clock::now();
            if (o.output_path.empty() || !o.validate())
                return make_error(ErrorCode::INVALID_DATASET, "Invalid SSOG export options", o.output_path);
            if (!input.size())
                return make_error(ErrorCode::EMPTY_DATASET, "No splats to write", o.output_path);
            auto requested = o.output_path.filename() == "lod-meta.json" ? o.output_path.parent_path() : o.output_path;
            auto out = fs::absolute(requested.empty() ? fs::path(".") : requested).lexically_normal();
            if (out != out.root_path() && out.filename().empty())
                out = out.parent_path();
            if (out == out.root_path())
                return make_error(ErrorCode::PATH_NOT_WRITABLE, "Cannot export to filesystem root", out);
            lfs::core::native_fs::create_directories(out.parent_path());
            const bool bundled = core::has_extension(out, ".ssog");
            std::unique_ptr<ScopedAtomicOutputFile> atomic_output;
            std::unique_ptr<SogSink> archive;
            std::mutex archive_mutex;
            if (bundled) {
                atomic_output = std::make_unique<ScopedAtomicOutputFile>(out);
                archive = make_sog_archive(atomic_output->temp_path(), true);
                if (auto opened = archive->open(); !opened)
                    return opened;
            }
            TempDirectory temp{bundled ? fs::path{} : make_atomic_temp_output_path(out)};
            if (!bundled && !lfs::core::native_fs::create_directory(temp.path))
                throw std::runtime_error("Temporary export directory already exists");
            progress(o, 0, "Preparing SSOG");
            std::vector<HostSplats> levels;
            const auto memory = lfs::core::gpu_backend_memory_info(
                lfs::core::default_gpu_backend());
            const size_t free_gpu = memory.free_bytes;
            const bool memory_known = memory.total_bytes != 0;
            const double level_rows = input.size() * (1.0 - std::pow(double(o.lod_ratio), o.lod_levels)) / (1.0 - o.lod_ratio);
            const double resident_bytes = level_rows * (14 + 3 * input.max_sh_coeffs_rest()) * sizeof(float);
            // Leave most free VRAM for decimation and bounded unit workspaces.
            // Larger resident exports avoid full SH downloads and host gathers.
            const bool resident = memory_known && resident_bytes < std::min<double>(6.0 * 1024 * 1024 * 1024, free_gpu * 0.45);
            LOG_DEBUG("SSOG level storage: resident={} estimated_bytes={:.0f} free_gpu={}", resident, resident_bytes, free_gpu);
            levels.emplace_back(input, resident);
            if (input.has_deleted_mask())
                levels[0].filter(input.deleted().logical_not().to_pageable_host());
            const auto n0 = levels[0].size();
            if (!n0)
                return make_error(ErrorCode::EMPTY_DATASET, "No visible splats to write", out);
            if (n0 > INT_MAX)
                return make_error(ErrorCode::INVALID_DATASET, "Too many splats", out);
            const auto prepared = Clock::now();
            std::optional<SplatData> previous_level;
            for (int l = 1; l < o.lod_levels; ++l) {
                const size_t target = static_cast<size_t>(std::round(n0 * std::pow(double(o.lod_ratio), l)));
                progress(o, 0.05f + 0.25f * (l - 1) / o.lod_levels, "Decimating LOD " + std::to_string(l));
                if (!target) {
                    levels.emplace_back();
                    continue;
                }
                const auto& previous = previous_level ? *previous_level : input;
                DecimateOptions decimate;
                decimate.target_count = target;
                decimate.use_gpu = o.use_gpu;
                bool cancelled = false;
                decimate.progress = [&](float p, const std::string& stage) {
                    if (o.progress_callback && !o.progress_callback(0.05f + 0.25f * (l - 1 + p) / o.lod_levels, stage))
                        cancelled = true;
                    return !cancelled;
                };
                auto result = decimate_splats(previous, decimate);
                if (cancelled)
                    throw Cancelled{};
                if (!result)
                    return std::unexpected(result.error());
                previous_level.emplace(std::move(*result));
                levels.emplace_back(*previous_level, resident);
            }
            previous_level.reset();
            const auto decimated = Clock::now();
            progress(o, 0.30f, "Partitioning SSOG");
            std::vector<size_t> cum{0}, counts;
            std::vector<std::array<float, 3>> positions;
            std::vector<Bound> bounds;
            const auto total = std::accumulate(levels.begin(), levels.end(), size_t{0}, [](size_t n, const auto& l) { return n + l.size(); });
            if (total > INT_MAX)
                throw std::runtime_error("Too many total LOD rows");
            positions.resize(total);
            bounds.resize(total);
            for (const auto& l : levels) {
                const auto base = cum.back();
                counts.push_back(l.size());
                cum.push_back(base + l.size());
                if (!l.size())
                    continue;
                const auto* means = l.means.ptr<float>();
                const auto* rotation = l.rotation.ptr<float>();
                const auto* scaling = l.scaling.ptr<float>();
                tbb::parallel_for(size_t{0}, l.size(), [&](size_t i) {
                    const auto* p = means + i * 3;
                    positions[base + i] = {p[0], p[1], p[2]};
                    bounds[base + i] = splat_bound(means, rotation, scaling, i);
                });
            }
            std::vector<int> indices(cum.back());
            std::iota(indices.begin(), indices.end(), 0);
            size_t tree_leaves = 1;
            while ((total + tree_leaves - 1) / tree_leaves > 256)
                tree_leaves *= 2;
            // Fixed heap slots let disjoint median partitions run concurrently.
            // Each partition retains the same nth_element input and tie order.
            std::vector<TreeNode> tree(tree_leaves * 2 - 1);
            const auto split = [&](auto&& self, size_t begin, size_t end, int node) -> void {
                Bound box;
                for (size_t i = begin; i < end; ++i)
                    for (int a = 0; a < 3; ++a) {
                        box.min[a] = std::min(box.min[a], double(positions[indices[i]][a]));
                        box.max[a] = std::max(box.max[a], double(positions[indices[i]][a]));
                    }
                tree[node] = {begin, end, box};
                if (end - begin > 256) {
                    const auto mid = begin + (end - begin) / 2;
                    const int a = box.axis();
                    std::nth_element(indices.begin() + begin, indices.begin() + mid, indices.begin() + end, [&](int i, int j) { return positions[i][a] < positions[j][a]; });
                    const int left = node * 2 + 1, right = left + 1;
                    tree[node].left = left;
                    tree[node].right = right;
                    if (end - begin >= 16384) {
                        tbb::parallel_invoke([&] { self(self, begin, mid, left); },
                                             [&] { self(self, mid, end, right); });
                    } else {
                        self(self, begin, mid, left);
                        self(self, mid, end, right);
                    }
                }
            };
            split(split, 0, indices.size(), 0);
            const size_t bin_size = size_t(o.chunk_count_k) * 1024, bin_min = size_t(o.chunk_min_k) * 1024;
            std::vector<Unit> units;
            std::vector<int> current(o.lod_levels, -1), next(o.lod_levels, 0);
            std::vector<std::string> filenames;
            const auto splits_node = [&](const TreeNode& node) {
                const int a = node.centroids.axis();
                return node.left >= 0 && (node.end - node.begin > bin_size ||
                                          (node.centroids.max[a] - node.centroids.min[a] > o.chunk_extent && node.end - node.begin > bin_min));
            };
            std::vector<int> leaf_ids;
            const auto collect_leaves = [&](auto&& self, int id) -> void {
                if (splits_node(tree[id])) {
                    self(self, tree[id].left);
                    self(self, tree[id].right);
                } else {
                    leaf_ids.push_back(id);
                }
            };
            collect_leaves(collect_leaves, 0);
            struct LeafData {
                std::vector<std::vector<int>> bins;
                Bound bound;
            };
            std::vector<LeafData> leaf_data(leaf_ids.size());
            // Row membership and bounds are independent per leaf. Preserve the
            // original row traversal within each leaf and assemble files below
            // in depth-first order so offsets, ties and filenames stay exact.
            tbb::parallel_for(size_t{0}, leaf_ids.size(), [&](size_t leaf) {
                const auto& node = tree[leaf_ids[leaf]];
                auto& data = leaf_data[leaf];
                data.bins.resize(o.lod_levels);
                for (size_t i = node.begin; i < node.end; ++i) {
                    const int flat = indices[i];
                    const int l = static_cast<int>(std::upper_bound(cum.begin(), cum.end(), flat) - cum.begin() - 1);
                    data.bins[l].push_back(static_cast<int>(flat - cum[l]));
                    data.bound.add(bounds[flat]);
                }
            });
            size_t next_leaf = 0;
            const auto build = [&](auto&& self, int id) -> std::pair<Json, Bound> {
                const auto& node = tree[id];
                if (splits_node(node)) {
                    auto [left, lb] = self(self, node.left);
                    auto [right, rb] = self(self, node.right);
                    lb.add(rb);
                    return {Json{{"bound", lb.json()}, {"children", Json::array({std::move(left), std::move(right)})}}, lb};
                }
                auto& data = leaf_data[next_leaf++];
                const auto bound = data.bound;
                Json lods = Json::object();
                for (int l = 0; l < o.lod_levels; ++l) {
                    const auto& rows = data.bins[l];
                    if (rows.empty())
                        continue;
                    if (current[l] < 0) {
                        current[l] = static_cast<int>(units.size());
                        const int index = next[l]++;
                        units.push_back({l, index, {}, {}});
                        filenames.push_back(std::format("{}_{}/meta.json", l, index));
                    }
                    const int f = current[l];
                    auto& unit = units[f];
                    lods[std::to_string(l)] = {{"file", f}, {"offset", unit.rows.size()}, {"count", rows.size()}};
                    unit.rows.insert(unit.rows.end(), rows.begin(), rows.end());
                    unit.bins.push_back(rows.size());
                    if (unit.rows.size() > bin_size)
                        current[l] = -1;
                }
                return {Json{{"bound", bound.json()}, {"lods", std::move(lods)}}, bound};
            };
            auto [root, bound] = build(build, 0);
            leaf_data.clear();
            leaf_data.shrink_to_fit();
            tree.clear();
            tree.shrink_to_fit();
            positions.clear();
            positions.shrink_to_fit();
            bounds.clear();
            bounds.shrink_to_fit();
            indices.clear();
            indices.shrink_to_fit();
            const auto partitioned = Clock::now();
            double morton_ms = 0, encode_ms = 0;
            auto stamp = o.provenance.value_or(core::make_minimal_provenance_stamp());
            // Pageable scenes retain two workspaces. Resident scenes may overlap
            // more units within the budget for gathers, SH, prepared half inputs,
            // labels and palettes in addition to retained LODs.
            const auto largest_unit = std::max_element(units.begin(), units.end(), [](const auto& a, const auto& b) {
                return a.rows.size() < b.rows.size();
            });
            const double workspace_bytes = largest_unit->rows.size() *
                                               (56.0 + 6 * input.max_sh_coeffs_rest()) * sizeof(float) +
                                           128.0 * 1024 * 1024;
            const size_t resident_workers = resident
                                                ? std::max<size_t>(1, static_cast<size_t>((free_gpu - resident_bytes) / workspace_bytes))
                                                : 1;
            const size_t cpu_workers = units.size() > 6
                                           ? std::clamp<size_t>(std::thread::hardware_concurrency() / 4, 1, 6)
                                           : std::clamp<size_t>(std::thread::hardware_concurrency() / 6, 1, 4);
            const size_t workers = std::min(units.size(), resident
                                                              ? std::min(resident_workers, cpu_workers)
                                                              : size_t{2});
            struct UnitTiming {
                double morton, encode;
            };
            std::mutex progress_mutex;
            std::vector<float> unit_progress(units.size());
            bool cancelled = false;
            const auto encode_unit = [&](size_t f) -> Result<UnitTiming> {
                auto& u = units[f];
                const auto& l = levels[u.level];
                const auto sort_start = Clock::now();
                std::vector<size_t> offsets{0};
                for (const auto n : u.bins)
                    offsets.push_back(offsets.back() + n);
                const auto* positions = l.means.ptr<float>();
                tbb::parallel_for(size_t{0}, u.bins.size(), [&](size_t bin) {
                    sort_ssog_leaf(positions, std::span<int>(u.rows).subspan(offsets[bin], u.bins[bin]));
                });
                const double sort_ms = std::chrono::duration<double, std::milli>(Clock::now() - sort_start).count();
                const auto encode_start = Clock::now();
                auto data = l.materialize(u.rows);
                const auto gathered = Clock::now();
                SogEncodeOptions encode;
                encode.output_path = temp.path / fs::path(filenames[f]).parent_path();
                encode.version = o.version;
                encode.kmeans_iterations = o.kmeans_iterations;
                encode.use_gpu = o.use_gpu;
                encode.provenance = stamp;
                encode.presorted = true;
                encode.fast_webp = true;
                encode.progress_callback = [&](float p, const std::string& stage) {
                    std::lock_guard lock(progress_mutex);
                    if (cancelled)
                        return false;
                    unit_progress[f] = std::max(unit_progress[f], p);
                    const float total = std::accumulate(unit_progress.begin(), unit_progress.end(), 0.0f);
                    if (o.progress_callback && !o.progress_callback(0.4f + 0.59f * total / units.size(), stage))
                        cancelled = true;
                    return !cancelled;
                };
                Result<void> result;
                if (bundled) {
                    UnitArchiveSink sink(*archive, archive_mutex, std::format("{}_{}/", u.level, u.index));
                    result = encode_sog(data, encode, sink);
                } else {
                    result = encode_sog_directory(data, encode);
                }
                if (!result)
                    return std::unexpected(result.error());
                LOG_DEBUG("SSOG unit: file={} level={} rows={} leaves={} morton_ms={:.3f} gather_ms={:.3f} encode_ms={:.3f}", filenames[f], u.level, u.rows.size(), u.bins.size(), sort_ms, std::chrono::duration<double, std::milli>(gathered - encode_start).count(), std::chrono::duration<double, std::milli>(Clock::now() - gathered).count());
                return UnitTiming{sort_ms, std::chrono::duration<double, std::milli>(Clock::now() - encode_start).count()};
            };
            std::atomic_size_t next_unit{0};
            std::atomic_bool failed{false};
            std::vector<std::future<Result<UnitTiming>>> pending;
            for (size_t worker = 0; worker < std::min(workers, units.size()); ++worker) {
                pending.push_back(std::async(std::launch::async, [&]() -> Result<UnitTiming> {
                    UnitTiming timing{};
                    while (!failed.load()) {
                        const size_t task = next_unit.fetch_add(1);
                        if (task >= units.size())
                            break;
                        auto result = encode_unit(task);
                        if (!result) {
                            failed.store(true);
                            return std::unexpected(result.error());
                        }
                        timing.morton += result->morton;
                        timing.encode += result->encode;
                    }
                    return timing;
                }));
            }
            for (auto& worker : pending) {
                auto result = worker.get();
                if (!result)
                    return std::unexpected(result.error());
                morton_ms += result->morton;
                encode_ms += result->encode;
            }
            Json manifest{{"version", 1}, {"asset", {{"generator", "LichtFeld Studio"}, {"chunkGaussians", bin_size}, {"chunkExtent", o.chunk_extent}, {"chunkMinGaussians", bin_min}}}, {"count", cum.back()}, {"counts", counts}, {"lodLevels", o.lod_levels}, {"lodErrors", false}, {"filenames", filenames}, {"tree", std::move(root)}};
            round_numbers(manifest);
            manifest["asset"]["lichtfeld_provenance"] = Json::parse(core::provenance_to_json(stamp));
            if (bundled) {
                const auto json = manifest.dump();
                if (auto added = archive->add_file("lod-meta.json", json.data(), json.size()); !added)
                    return added;
                if (auto closed = archive->close(); !closed)
                    return closed;
            } else {
                std::ofstream file(lfs::core::native_fs::native_path(temp.path / "lod-meta.json"), std::ios::binary);
                file << manifest.dump();
                file.close();
                if (!file)
                    throw std::runtime_error("Failed to write lod-meta.json");
            }
            progress(o, 1, "Complete");
            const auto encoded = Clock::now();
            // Preserve unrelated user files. Move all format-owned old paths to a rollback
            // directory before installing units, then publish the completed manifest last.
            if (bundled) {
                if (auto committed = atomic_output->commit(); !committed)
                    return committed;
            } else {
                lfs::core::native_fs::create_directories(out);
                TempDirectory backup{make_atomic_temp_output_path(out)};
                lfs::core::native_fs::create_directory(backup.path);
                std::vector<fs::path> old_paths, installed;
                const bool replacing = lfs::core::native_fs::exists(out / "lod-meta.json");
                const std::regex unit_name("[0-9]+_[0-9]+");
                for (const auto& e : lfs::core::native_fs::directory_iterator(out)) {
                    const auto name = e.path().filename();
                    const bool owned = name == "lod-meta.json" || name == "env" || std::regex_match(lfs::core::path_to_utf8(name), unit_name);
                    if (owned && replacing)
                        old_paths.push_back(name);
                }
                for (const auto& u : units) {
                    const auto name = fs::path(std::format("{}_{}", u.level, u.index));
                    if (lfs::core::native_fs::exists(out / name) && !replacing)
                        throw std::runtime_error("Output unit already exists in unrelated directory");
                }
                std::vector<fs::path> moved;
                try {
                    for (const auto& name : old_paths) {
                        lfs::core::native_fs::rename(out / name, backup.path / name);
                        moved.push_back(name);
                    }
                    for (const auto& u : units) {
                        const auto name = fs::path(std::format("{}_{}", u.level, u.index));
                        lfs::core::native_fs::rename(temp.path / name, out / name);
                        installed.push_back(name);
                    }
                    lfs::core::native_fs::rename(temp.path / "lod-meta.json", out / "lod-meta.json");
                } catch (...) {
                    std::error_code ec;
                    for (const auto& name : installed)
                        lfs::core::native_fs::remove_all(out / name, ec);
                    for (const auto& name : moved)
                        lfs::core::native_fs::rename(backup.path / name, out / name, ec);
                    // Retain a backup if rollback itself fails, rather than deleting recoverable data.
                    if (!lfs::core::native_fs::is_empty(backup.path))
                        backup.path.clear();
                    throw;
                }
            }
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            LOG_DEBUG("SSOG export stages: prepare_ms={:.3f} decimate_ms={:.3f} partition_ms={:.3f} morton_ms={:.3f} encode_ms={:.3f} unit_wall_ms={:.3f} commit_ms={:.3f} total_ms={:.3f} units={} workers={}", ms(started, prepared), ms(prepared, decimated), ms(decimated, partitioned), morton_ms, encode_ms, ms(partitioned, encoded), ms(encoded, Clock::now()), ms(started, Clock::now()), units.size(), workers);
            return {};
        } catch (const Cancelled&) { return make_error(ErrorCode::CANCELLED, "Export cancelled by user", o.output_path); } catch (const std::exception& e) {
            return make_error(ErrorCode::ENCODING_FAILED, std::string("Failed to save SSOG: ") + e.what(), o.output_path);
        }
    }

    namespace {
        struct ZipMemberRecord {
            std::uint64_t uncompressed = 0, compressed = 0, offset = 0;
            std::uint64_t method = 0;
        };

        Result<std::map<std::string, ZipMemberRecord>> read_zip_directory(
            const std::uint64_t size,
            const ByteRangeReader& read_at,
            bool* webp_stored_out = nullptr) {
            const auto invalid = [](const char* what) {
                return make_error(ErrorCode::INVALID_DATASET, std::string("Invalid SOG/SSOG archive: ") + what);
            };
            const auto read = [&](const std::uint64_t offset, const std::uint64_t length, std::vector<std::byte>& out) {
                if (offset > size || length > size - offset)
                    return false;
                out.resize(static_cast<std::size_t>(length));
                return read_at(offset, out);
            };
            const auto le = [](const std::byte* p, const int bytes) {
                std::uint64_t value = 0;
                for (int i = bytes - 1; i >= 0; --i)
                    value = value << 8 | std::to_integer<std::uint64_t>(p[i]);
                return value;
            };
            constexpr std::uint64_t kEndRecord = 22, kLocator = 20, kMaxDirectory = 64ull << 20;
            if (size < kEndRecord)
                return invalid("too small");
            std::vector<std::byte> tail;
            const auto tail_size = std::min<std::uint64_t>(size, kEndRecord + 0xFFFF + kLocator);
            if (!read(size - tail_size, tail_size, tail))
                return invalid("unreadable");
            std::optional<std::size_t> end;
            for (std::size_t i = tail.size() - kEndRecord + 1; i-- > 0;)
                if (le(&tail[i], 4) == 0x06054b50) {
                    end = i;
                    break;
                }
            if (!end)
                return invalid("no central directory");
            std::uint64_t entries = le(&tail[*end + 10], 2), directory_size = le(&tail[*end + 12], 4),
                          directory_offset = le(&tail[*end + 16], 4);
            if (entries == 0xFFFF || directory_size == 0xFFFFFFFF || directory_offset == 0xFFFFFFFF) {
                std::vector<std::byte> record;
                if (*end < kLocator || le(&tail[*end - kLocator], 4) != 0x07064b50 ||
                    !read(le(&tail[*end - kLocator + 8], 8), 56, record) || le(record.data(), 4) != 0x06064b50)
                    return invalid("no ZIP64 directory");
                entries = le(&record[32], 8);
                directory_size = le(&record[40], 8);
                directory_offset = le(&record[48], 8);
            }
            if (entries > 100'000u)
                return invalid("too many entries");
            std::vector<std::byte> directory;
            if (directory_size > kMaxDirectory || !read(directory_offset, directory_size, directory))
                return invalid("central directory out of range");

            std::map<std::string, ZipMemberRecord> members;
            std::size_t at = 0;
            for (std::uint64_t entry = 0; entry < entries; ++entry) {
                if (at + 46 > directory.size() || le(&directory[at], 4) != 0x02014b50)
                    return invalid("damaged central directory");
                const auto* header = &directory[at];
                const auto name_length = le(header + 28, 2), extra_length = le(header + 30, 2),
                           comment_length = le(header + 32, 2);
                if (name_length + extra_length + comment_length > directory.size() - (at + 46))
                    return invalid("damaged central directory");
                ZipMemberRecord member{le(header + 24, 4), le(header + 20, 4), le(header + 42, 4), le(header + 10, 2)};
                const auto extra_end = 46 + name_length + extra_length;
                for (std::uint64_t x = 46 + name_length; x + 4 <= extra_end;) {
                    const auto id = le(header + x, 2), length = le(header + x + 2, 2);
                    if (length > extra_end - (x + 4))
                        break;
                    if (id == 0x0001) {
                        auto field = x + 4;
                        for (auto* value : {&member.uncompressed, &member.compressed, &member.offset})
                            if (*value == 0xFFFFFFFF && field + 8 <= x + 4 + length) {
                                *value = le(header + field, 8);
                                field += 8;
                            }
                    }
                    x += 4 + length;
                }
                std::string name(reinterpret_cast<const char*>(header + 46), static_cast<std::size_t>(name_length));
                at += static_cast<std::size_t>(46 + name_length + extra_length + comment_length);
                if (webp_stored_out && name.ends_with(".webp") && member.method != 0)
                    *webp_stored_out = false;
                members.insert_or_assign(std::move(name), member);
            }
            return members;
        }

        Result<nlohmann::json> read_zip_json_member(
            const std::uint64_t size,
            const ByteRangeReader& read_at,
            const ZipMemberRecord& member,
            const char* label) {
            constexpr std::uint64_t kMaxMeta = 16ull << 20;
            const auto invalid = [&](const char* what) {
                return make_error(ErrorCode::INVALID_DATASET, std::string(label) + ": " + what);
            };
            const auto read = [&](const std::uint64_t offset, const std::uint64_t length, std::vector<std::byte>& out) {
                if (offset > size || length > size - offset)
                    return false;
                out.resize(static_cast<std::size_t>(length));
                return read_at(offset, out);
            };
            const auto le = [](const std::byte* p, const int bytes) {
                std::uint64_t value = 0;
                for (int i = bytes - 1; i >= 0; --i)
                    value = value << 8 | std::to_integer<std::uint64_t>(p[i]);
                return value;
            };
            std::vector<std::byte> local, packed;
            if (member.uncompressed > kMaxMeta || member.compressed > kMaxMeta ||
                !read(member.offset, 30, local) || le(local.data(), 4) != 0x04034b50)
                return invalid("unreadable");
            const std::uint64_t local_skip = 30u + le(&local[26], 2) + le(&local[28], 2);
            if (local_skip > size - member.offset ||
                !read(member.offset + local_skip, member.compressed, packed))
                return invalid("unreadable");

            std::string text(static_cast<std::size_t>(member.uncompressed), '\0');
            if (member.method == 0) {
                if (member.compressed != member.uncompressed)
                    return invalid("size mismatch");
                if (!packed.empty())
                    std::memcpy(text.data(), packed.data(), packed.size());
            } else if (member.method == 8) {
                z_stream stream{};
                if (inflateInit2(&stream, -MAX_WBITS) != Z_OK)
                    return invalid("does not inflate");
                stream.next_in = reinterpret_cast<Bytef*>(packed.data());
                stream.avail_in = static_cast<uInt>(packed.size());
                stream.next_out = reinterpret_cast<Bytef*>(text.data());
                stream.avail_out = static_cast<uInt>(text.size());
                const bool complete = inflate(&stream, Z_FINISH) == Z_STREAM_END && stream.total_out == text.size();
                inflateEnd(&stream);
                if (!complete)
                    return invalid("does not inflate");
            } else {
                return invalid("unsupported compression");
            }
            const auto json = nlohmann::json::parse(text, nullptr, false);
            if (json.is_discarded() || !json.is_object())
                return invalid("not a JSON object");
            return json;
        }

        std::optional<int> parse_sog_meta_version(const nlohmann::json& json) {
            const auto it = json.find("version");
            if (it == json.end())
                return 1; // legacy v1 omits version
            if (!it->is_number_integer())
                return std::nullopt;
            const auto v = it->get<std::int64_t>();
            if (v < 1 || v > 3)
                return std::nullopt;
            return static_cast<int>(v);
        }
    } // namespace

    Result<int> summarize_sog_archive_version(const std::uint64_t size, const ByteRangeReader& read_at) {
        auto members = read_zip_directory(size, read_at);
        if (!members)
            return std::unexpected(members.error());
        const auto it = members->find("meta.json");
        if (it == members->end())
            return make_error(ErrorCode::INVALID_DATASET, "Invalid SOG archive: missing meta.json");
        auto json = read_zip_json_member(size, read_at, it->second, "meta.json");
        if (!json)
            return std::unexpected(json.error());
        const auto version = parse_sog_meta_version(*json);
        if (!version)
            return make_error(ErrorCode::INVALID_DATASET, "Invalid SOG archive: unsupported meta.json version");
        return *version;
    }

    Result<SsogArchiveSummary> summarize_ssog_archive(const std::uint64_t size, const ByteRangeReader& read_at) {
        const auto invalid = [](const char* what) {
            return make_error(ErrorCode::INVALID_DATASET, std::string("Invalid SSOG archive: ") + what);
        };
        SsogArchiveSummary summary;
        auto members_res = read_zip_directory(size, read_at, &summary.webp_stored);
        if (!members_res)
            return std::unexpected(members_res.error());
        const auto& members = *members_res;

        constexpr std::string_view kMeta = "lod-meta.json";
        const std::string* meta_name = nullptr;
        for (const auto& [name, member] : members)
            if ((name == kMeta || name.ends_with(std::string("/").append(kMeta))) &&
                (!meta_name || name.size() < meta_name->size()))
                meta_name = &name;
        if (!meta_name)
            return invalid("no lod-meta.json");
        const auto root = meta_name->substr(0, meta_name->size() - kMeta.size());
        for (const auto& [name, member] : members)
            if (name.starts_with(root) && name.find('/', root.size()) == std::string::npos &&
                is_sog_license_member(std::string_view(name).substr(root.size())) && member.uncompressed == 0)
                summary.empty_license = true;

        auto json_res = read_zip_json_member(size, read_at, members.at(*meta_name), "lod-meta.json");
        if (!json_res)
            return std::unexpected(json_res.error());
        const auto& json = *json_res;
        if (const auto counts = json.find("counts"); counts != json.end()) {
            if (!counts->is_array())
                return invalid("lod-meta.json counts");
            for (const auto& count : *counts) {
                if (!count.is_number_unsigned())
                    return invalid("lod-meta.json counts");
                summary.counts.push_back(count.get<std::size_t>());
            }
        }
        // Structurally verify every unit meta.json version in the SSOG archive.
        if (const auto filenames = json.find("filenames"); filenames != json.end()) {
            if (!filenames->is_array() || filenames->empty() || filenames->size() > 10'000u)
                return invalid("lod-meta.json filenames");
            constexpr std::uint64_t kMaxTotalUnitMetaBytes = 64ull << 20;
            std::uint64_t total_meta_bytes = 0;
            for (const auto& item : *filenames) {
                if (!item.is_string())
                    return invalid("lod-meta.json filenames entry");
                const std::string unit_path = root + item.get<std::string>();
                const auto unit_it = members.find(unit_path);
                if (unit_it == members.end())
                    return invalid("missing unit meta.json");
                if (unit_it->second.uncompressed > kMaxTotalUnitMetaBytes - total_meta_bytes)
                    return invalid("unit meta.json total size exceeds limit");
                total_meta_bytes += unit_it->second.uncompressed;
                auto unit_json = read_zip_json_member(size, read_at, unit_it->second, "unit meta.json");
                if (!unit_json)
                    return std::unexpected(unit_json.error());
                const auto version = parse_sog_meta_version(*unit_json);
                if (!version)
                    return invalid("unsupported unit meta.json version");
                summary.min_unit_sog_version =
                    summary.min_unit_sog_version ? std::min(*summary.min_unit_sog_version, *version) : *version;
                summary.max_unit_sog_version =
                    summary.max_unit_sog_version ? std::max(*summary.max_unit_sog_version, *version) : *version;
            }
        }
        return summary;
    }
} // namespace lfs::io
