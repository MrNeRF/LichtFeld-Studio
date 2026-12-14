/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/file_extensions.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include <filesystem>
#include <optional>
#include <string>

namespace lfs::io {
    inline bool is_ssog_path(const std::filesystem::path& p) {
        std::error_code ec;
        return (core::has_extension(p, ".ssog") && lfs::core::native_fs::is_regular_file(p, ec)) ||
               (p.filename() == "lod-meta.json" && lfs::core::native_fs::is_regular_file(p, ec)) ||
               (lfs::core::native_fs::is_directory(p, ec) && lfs::core::native_fs::is_regular_file(p / "lod-meta.json", ec));
    }

    // An XGRIDS LCC2 scene: its .lcc2 manifest, or a folder holding exactly one.
    inline std::optional<std::filesystem::path> lcc2_manifest_path(const std::filesystem::path& p) {
        namespace fs = lfs::core::native_fs;
        std::error_code ec;
        if (core::has_extension(p, ".lcc2"))
            return fs::is_regular_file(p, ec) ? std::optional{p} : std::nullopt;
        if (!fs::is_directory(p, ec))
            return std::nullopt;
        std::optional<std::filesystem::path> manifest;
        for (std::filesystem::directory_iterator it(fs::native_path(p), ec), end; !ec && it != end; it.increment(ec)) {
            const auto entry = p / it->path().filename();
            if (!core::has_extension(entry, ".lcc2") || !fs::is_regular_file(entry, ec))
                continue;
            if (manifest)
                return std::nullopt; // ambiguous
            manifest = entry;
        }
        return manifest;
    }
    inline bool is_lcc2_path(const std::filesystem::path& p) { return lcc2_manifest_path(p).has_value(); }

    // Use the asset folder, rather than its generic JSON manifest, in the scene.
    inline std::string splat_import_name(const std::filesystem::path& source) {
        namespace fs = lfs::core::native_fs;
        auto path = fs::absolute(source).lexically_normal();
        if (path.filename().empty())
            path = path.parent_path();
        const bool manifest = path.filename() == "lod-meta.json" || path.filename() == "meta.json";
        std::error_code error;
        if (!manifest && !fs::is_directory(path, error))
            return core::path_to_utf8(source.stem());
        const auto folder = manifest ? path.parent_path() : path;
        if ((path.filename() == "meta.json" || fs::exists(folder / "meta.json", error)) &&
            fs::exists(folder.parent_path() / "lod-meta.json", error))
            return core::path_to_utf8(folder.parent_path().filename()) + "_" + core::path_to_utf8(folder.filename());
        return core::path_to_utf8(folder.filename());
    }
} // namespace lfs::io
