/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "io/error.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace lfs::core {
    class Camera;
}

namespace lfs::io {

    struct ColmapBinaryCameraRecord {
        uint32_t camera_id = 0;
        int32_t model_id = 1;
        uint64_t width = 0;
        uint64_t height = 0;
        std::vector<double> params;
    };

    struct ColmapBinaryPoint2D {
        double x = 0.0;
        double y = 0.0;
        uint64_t point3D_id = std::numeric_limits<uint64_t>::max();
    };

    struct ColmapBinaryImageRecord {
        uint32_t image_id = 0;
        uint32_t camera_id = 0;
        std::array<double, 4> qvec{1.0, 0.0, 0.0, 0.0};
        std::array<double, 3> tvec{0.0, 0.0, 0.0};
        std::string name;
        std::vector<ColmapBinaryPoint2D> points2D;
    };

    struct ColmapBinaryTrackElement {
        uint32_t image_id = 0;
        uint32_t point2D_idx = 0;
    };

    struct ColmapBinaryPoint3DRecord {
        uint64_t point3D_id = 0;
        std::array<double, 3> xyz{0.0, 0.0, 0.0};
        std::array<uint8_t, 3> rgb{255, 255, 255};
        double error = 0.0;
        std::vector<ColmapBinaryTrackElement> track;
    };

    [[nodiscard]] LFS_IO_API ColmapBinaryCameraRecord make_colmap_binary_camera_record(
        const core::Camera& camera, uint32_t camera_id);

    [[nodiscard]] LFS_IO_API Result<void> write_colmap_cameras_binary(
        const std::filesystem::path& path,
        std::span<const ColmapBinaryCameraRecord> cameras);

    [[nodiscard]] LFS_IO_API Result<void> write_colmap_images_binary(
        const std::filesystem::path& path,
        std::span<const ColmapBinaryImageRecord> images);

    [[nodiscard]] LFS_IO_API Result<void> write_colmap_points3D_binary(
        const std::filesystem::path& path,
        std::span<const ColmapBinaryPoint3DRecord> points);

    [[nodiscard]] LFS_IO_API Result<void> write_colmap_points3D_binary(
        const std::filesystem::path& path, size_t count,
        const std::function<ColmapBinaryPoint3DRecord(size_t)>& point_at);

    // Write COLMAP text metadata into an existing sparse-model directory.
    LFS_IO_API void write_colmap_sparse_text(
        const std::filesystem::path& directory,
        std::span<const ColmapBinaryCameraRecord> cameras,
        std::span<const ColmapBinaryImageRecord> images,
        std::span<const ColmapBinaryPoint3DRecord> points);

    LFS_IO_API void write_colmap_sparse_text(
        const std::filesystem::path& directory,
        std::span<const ColmapBinaryCameraRecord> cameras,
        std::span<const ColmapBinaryImageRecord> images,
        size_t point_count,
        const std::function<ColmapBinaryPoint3DRecord(size_t)>& point_at);

} // namespace lfs::io
