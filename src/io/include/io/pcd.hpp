/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <array>
#include <core/tensor.hpp>
#include <cstddef>
#include <filesystem>

namespace lfs::io {

    struct BinaryPcdCloud {
        core::Tensor positions; // CPU float32 [N, 3].
        core::Tensor colors;    // CPU uint8 [N, 3] RGB.
        size_t total_points_in_file = 0;
    };

    // Loads a binary PCD file with float32 x/y/z fields and optional packed 4-byte rgb/rgba.
    // Applies optional row-major 3x3 rotation to each finite point (default: identity).
    [[nodiscard]] BinaryPcdCloud loadBinaryPcd(
        const std::filesystem::path& path,
        int keep_every = 1,
        const std::array<float, 9>& rotation_row_major = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f});

    // Loads and concatenates all binary *.pcd files in a directory in natural filename order
    // (e.g. 0.pcd, 1.pcd, ..., 10.pcd), applying keep_every uniformly across the combined stream.
    [[nodiscard]] BinaryPcdCloud loadBinaryPcdDirectory(
        const std::filesystem::path& dir,
        int keep_every = 1,
        const std::array<float, 9>& rotation_row_major = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f});

    // Loads an uncompressed binary LAS (v1.0-1.4) point cloud using chunked streaming I/O.
    // Applies optional row-major 3x3 rotation to each finite point (default: identity).
    [[nodiscard]] BinaryPcdCloud loadBinaryLas(
        const std::filesystem::path& path,
        int keep_every = 1,
        const std::array<float, 9>& rotation_row_major = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f});

} // namespace lfs::io
