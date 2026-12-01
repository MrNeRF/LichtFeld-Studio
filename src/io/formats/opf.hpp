/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/point_cloud.hpp"
#include "io/error.hpp"
#include "io/formats/colmap.hpp"
#include "io/loader.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace lfs::io::opf {

    struct OpfDataset {
        std::vector<CameraData> cameras;
        lfs::core::Tensor scene_center;
        std::optional<ImportGeoreference> georeference;
        std::optional<std::filesystem::path> point_cloud_path;
        bool point_cloud_is_sparse = false;
        std::vector<std::string> warnings;
    };

    // Parse an OPF project (.opf), calibrated cameras, sensor intrinsics, georeference,
    // and point-cloud manifest. When options.validate_only is true, validates metadata,
    // image availability, and glTF manifest without allocating camera tensors or reading
    // point-cloud binary buffers.
    [[nodiscard]] Result<OpfDataset> read_opf_dataset(
        const std::filesystem::path& project_path,
        const LoadOptions& options = {});

    // Read a glTF 2.0 point cloud (.gltf + .glbin buffers) into LichtFeld data-world
    // coordinates (CPU float32 means + uint8 RGB).
    [[nodiscard]] Result<lfs::core::PointCloud> read_opf_point_cloud(
        const std::filesystem::path& gltf_path,
        const LoadOptions& options = {},
        std::vector<std::string>* warnings = nullptr);

    // Collect core files strictly inside the OPF project directory (manifest, core JSONs,
    // selected point cloud glTF + buffers, and camera images) for .licht dataset embedding.
    [[nodiscard]] std::vector<std::pair<std::filesystem::path, std::string>>
    collect_embeddable_files(const std::filesystem::path& project_or_dir,
                             const std::string& images_folder = {});

} // namespace lfs::io::opf
