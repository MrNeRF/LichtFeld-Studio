/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/colored_voxels.hpp"
#include <filesystem>
#include <span>

namespace lfs::io {
    struct SchematicStats {
        glm::ivec3 dimensions;
        size_t occupied, materials;
        float voxel_size;
    };
    struct BlockMaterial {
        std::string_view state;
        uint32_t srgb;
        bool textured = false;
        std::string_view slab{};
    };
    namespace detail {
        inline void appendSchematicVarInt(std::vector<uint8_t>& data, uint32_t id) {
            while (id >= 128) {
                data.push_back(uint8_t((id & 127) | 128));
                id >>= 7;
            }
            data.push_back(uint8_t(id));
        }
    } // namespace detail
    LFS_IO_API std::span<const BlockMaterial> architecturalPalette();
    LFS_IO_API SchematicStats writeSchematic(const core::ColoredVoxels&, const std::filesystem::path&, core::CollisionSettings,
                                             std::stop_token = {}, core::ProgressCallback = {}, core::SurfaceOptions options = {});
    LFS_IO_API SchematicStats exportSchematic(const std::filesystem::path& input, const std::filesystem::path& output, core::CollisionSettings,
                                              std::stop_token = {}, core::ProgressCallback = {}, core::SurfaceOptions options = {});
} // namespace lfs::io
