/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <chrono>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace lfs::core {

    struct PhotoExif {
        std::optional<double> exposure_ev;
        std::optional<std::chrono::local_time<std::chrono::milliseconds>> capture_time;
        bool complete_exposure = false; // Shutter time, aperture and ISO are all available.
        std::optional<int> orientation; // The Exif value, 1 to 8. The stored pixels are not turned by it.
    };

    /// Tags of this file alone.
    [[nodiscard]] LFS_CORE_API PhotoExif read_photo_exif(const std::filesystem::path& image);

    /// Exif orientation of many images, read in parallel; results follow the input order.
    [[nodiscard]] LFS_CORE_API std::vector<std::optional<int>>
    photo_orientations(std::span<const std::filesystem::path> images);

    /// Exposure and local capture time from the photograph or its full-resolution copy.
    [[nodiscard]] LFS_CORE_API PhotoExif photo_exif_for_training_image(
        const std::filesystem::path& image, const std::filesystem::path& dataset_root,
        const std::filesystem::path& relative_image_name);

    /// Photographic EV = log2(t / N^2 * ISO) from JPEG APP1 Exif, or nullopt.
    [[nodiscard]] LFS_CORE_API std::optional<double>
    exif_exposure_ev(const std::filesystem::path& image);

    /// Like exif_exposure_ev, then the same filename under dataset_root/images/.
    /// COLMAP images_N/ copies strip APP1; the full-resolution images/ folder keeps it.
    [[nodiscard]] LFS_CORE_API std::optional<double>
    exif_exposure_ev_for_training_image(const std::filesystem::path& image_path,
                                        const std::filesystem::path& dataset_root);

    /// exif_exposure_ev_for_training_image for many images, read in parallel; results follow the input order.
    [[nodiscard]] LFS_CORE_API std::vector<std::optional<double>>
    exif_exposure_ev_for_training_images(std::span<const std::filesystem::path> image_paths,
                                         const std::filesystem::path& dataset_root);

} // namespace lfs::core
