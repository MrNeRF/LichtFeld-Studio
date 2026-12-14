/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "io/exporter.hpp"
#include "io/splat_path.hpp"
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace lfs::io {
    // XGRIDS LCC2 (Lixel CyberColor 2): a .lcc2 JSON manifest describing an LOD tree whose
    // nodes point into standard .sog/.spz/.ply splat files, usually under data/3dgs/.
    // Reading follows the XGRIDS LCC2 white paper (version 0.0.3) and the behaviour of
    // PlayCanvas splat-transform's reader (MIT), including its legacy field names.

    struct Lcc2Chunk {
        std::filesystem::path path;
        // Sum of the node counts that share this file; empty when a node gave none.
        std::optional<size_t> count;
    };

    struct Lcc2Manifest {
        std::filesystem::path manifest;
        std::string version;
        std::string splat_type; // ".sog", ".spz" or ".ply"
        int total_levels = 0;
        // levels[0] is the finest level (the deepest tree nodes); each level is ordered by file index.
        std::vector<std::vector<Lcc2Chunk>> levels;
        std::optional<std::filesystem::path> environment;
    };

    struct Lcc2LoadOptions {
        int lod_level = 0; // 0 is the finest; negative levels count from the coarsest (-1).
        // The environment is a distant skybox shell (hundreds of metres around a room-sized
        // PortalCam scan), so merging it into the scene would swamp its bounds. Off by default.
        bool include_environment = false;
    };

    // Accepts the .lcc2 file or a folder holding exactly one. Reads only the manifest.
    Result<Lcc2Manifest> parse_lcc2(const std::filesystem::path&);
    Result<void> validate_lcc2(const std::filesystem::path&);
    // Decodes one LOD level, and the environment when asked, into the LichtFeld frame.
    Result<SplatData> load_lcc2(const std::filesystem::path&, const Lcc2LoadOptions& = {});
} // namespace lfs::io
