/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/parameters.hpp"
#include "core/tensor.hpp"
#include "io/error.hpp"
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

// Forward declarations only - hide implementation details
namespace lfs::core {
    class Camera;
    class SplatData;
    struct PointCloud;
    struct MeshData;
} // namespace lfs::core

namespace lfs::io {

    class SplatTileSource;

    // Import types from lfs::core for convenience
    using lfs::core::MeshData;
    using lfs::core::PointCloud;
    using lfs::core::SplatData;
    using lfs::core::Tensor;
    using SplatTensorAllocator = std::function<Tensor(lfs::core::TensorShape shape,
                                                      size_t capacity,
                                                      lfs::core::DataType dtype,
                                                      std::string_view name)>;

    // Progress callback type
    using ProgressCallback = std::function<void(float percentage, const std::string& message)>;

    // Dataset type enum
    enum class DatasetType {
        Unknown,
        COLMAP,
        Transforms,
        OPF
    };

    // Centralize dataset enum
    enum class CentralizeDataset {
        Off,
        ByPointCloud,
        ByCameras
    };

    struct ColmapTimedObservation {
        std::string camera_name;
        std::string relative_image;
        double seconds;
    };

    // Public types that clients need
    struct LoadOptions {
        int resize_factor = -1;
        int max_width = 0;
        std::string images_folder = "images";
        int min_track_length = 0;
        bool validate_only = false;
        // Sidecars are opt-in so dataset loading does not inspect or cache
        // auxiliary folders that the active training configuration will not use.
        bool load_masks = false;
        bool load_depths = false;
        bool load_normals = false;
        bool mesh_geometry_only = false;
        // Export needs every splat, including the leaves of a streamed RAD.
        // Other formats already load their complete payload.
        bool full_detail = false;
        // When true, a normal map that fails the size contract is ignored (one
        // warning naming the file) so auto-generate can overwrite it. When false,
        // the load fails with NORMAL_SIZE_MISMATCH as before.
        bool normal_auto_generate = false;
        // Same contract for depth maps when depth auto-generate is on.
        bool depth_auto_generate = false;
        CentralizeDataset centralize = CentralizeDataset::Off;
        ProgressCallback progress = nullptr;
        CancelCallback cancel_requested = nullptr;
        SplatTensorAllocator splat_tensor_allocator = {};
        // When true, and splat_tensor_allocator is set, PLY SH-rest is encoded to
        // q16 on the way in (no float32 SplatData.shN GPU workspace).
        bool shN_q16 = false;
        // A temporal initializer needs observed seed points or an explicit
        // external seed. Synthetic fallback points do not belong to a capture.
        bool allow_random_seed = true;
        bool load_seed_points = true;
        std::vector<ColmapTimedObservation> colmap_timed_observations = {};
        std::vector<lfs::core::param::CameraMaskSpec> camera_masks = {};
    };

    // Re-home a splat's tensors into renderer storage: Vulkan-backend tensors, or CUDA-exportable
    // VMM tagged vulkan_external_buffer. No-op if already renderer-ready or the allocator is empty.
    // The loader runs this for file imports; in-memory callers (e.g. the Python API) must too.
    [[nodiscard]] LFS_IO_API bool splatTensorsRendererReady(const SplatData& model);

    // trim_pool returns the replaced storage to the driver; repeated callers keep it pooled.
    // propagate_out_of_memory rethrows core::MemoryAllocationError for callers that free memory and retry.
    [[nodiscard]] LFS_IO_API Result<void> migrateSplatTensorsToAllocator(
        SplatData& model, const SplatTensorAllocator& allocator, bool trim_pool = true,
        bool propagate_out_of_memory = false);

    [[nodiscard]] inline bool is_load_cancel_requested(const LoadOptions& options) {
        return options.cancel_requested && options.cancel_requested();
    }

    inline void throw_if_load_cancel_requested(const LoadOptions& options,
                                               std::string_view message = "Load cancelled") {
        if (is_load_cancel_requested(options)) {
            throw LoadCancelledError(std::string(message));
        }
    }

    struct LoadedScene {
        std::vector<std::shared_ptr<lfs::core::Camera>> cameras;
        std::shared_ptr<PointCloud> point_cloud;
    };

    enum class ImportWorldOriginProvenance : std::uint8_t {
        None,
        CentralizeByPointCloud,
        CentralizeByCameras,
        User,
        Import,
    };

    struct ImportGeoreference {
        std::optional<std::string> crs;
        std::array<double, 3> world_origin{};
        double world_unit_scale = 1.0;
        ImportWorldOriginProvenance world_origin_provenance =
            ImportWorldOriginProvenance::None;
    };

    struct PhotoReconstructionView {
        float source_aspect = 1.0f;
        std::array<float, 3> bounds_min{-1.0f, -1.0f, 0.0f};
        std::array<float, 3> bounds_max{1.0f, 1.0f, 2.0f};
    };

    struct LoadResult {
        std::variant<std::shared_ptr<SplatData>, LoadedScene, std::shared_ptr<MeshData>> data;
        // A distant skybox that came with the splats; the viewer adds it as its own hidden node.
        std::shared_ptr<SplatData> environment;
        Tensor scene_center;
        bool images_have_alpha = false;
        std::string loader_used;
        std::chrono::milliseconds load_time{0};
        std::vector<std::string> warnings;
        std::optional<ImportGeoreference> georeference;
        std::optional<std::vector<std::uint8_t>> license_bytes;
        // Set when `data` is only the current cut of a view-dependent LOD source.
        std::shared_ptr<SplatTileSource> tile_source;
        // Set when the source is a 3D Tiles tileset, whether it streams or loaded flat.
        bool is_tileset = false;
        std::optional<PhotoReconstructionView> photo_view;
        // Keep legacy editable SplatData storage; comparisons draw these as points.
        bool point_cloud_source = false;
    };

    /**
     * @brief Main loader interface - the ONLY public API for the loader module
     *
     * This class provides a clean facade over all loading functionality.
     * All implementation details are hidden behind this interface.
     */
    class LFS_IO_API Loader {
    public:
        /**
         * @brief Create a loader instance
         */
        static std::unique_ptr<Loader> create();

        /**
         * @brief Quick check if path contains a dataset (vs single file like PLY)
         * @param path Directory or file to check
         * @return true if dataset, false if single file or not loadable
         */
        static bool isDatasetPath(const std::filesystem::path& path);

        /**
         * @brief Check if path is a COLMAP sparse reconstruction folder
         * @param path Directory to check
         * @return true if directory contains cameras.bin/txt and images.bin/txt
         *
         * This can detect sparse COLMAP folders for camera-only imports
         * (where images folder may not exist).
         */
        static bool isColmapSparsePath(const std::filesystem::path& path);

        /**
         * @brief Determine the type of dataset at the given path
         * @param path Directory or file to check
         * @return DatasetType enum value
         */
        static DatasetType getDatasetType(const std::filesystem::path& path);

        /**
         * @brief Load data from any supported format
         * @param path File or directory to load
         * @param options Loading options
         * @return LoadResult on success, Error on failure (path not found, invalid dataset, etc.)
         */
        [[nodiscard]] virtual Result<LoadResult> load(
            const std::filesystem::path& path,
            const LoadOptions& options = {}) = 0;

        /**
         * @brief Check if a path can be loaded
         * @param path File or directory to check
         * @return true if the path can be loaded
         */
        virtual bool canLoad(const std::filesystem::path& path) const = 0;

        /**
         * @brief Get list of supported formats
         * @return Human-readable list of supported formats
         */
        virtual std::vector<std::string> getSupportedFormats() const = 0;

        /**
         * @brief Get list of supported file extensions
         * @return List of extensions (e.g., ".ply", ".json")
         */
        virtual std::vector<std::string> getSupportedExtensions() const = 0;

        virtual ~Loader() = default;
    };

    // PLY point cloud utilities

    /// Check if PLY contains Gaussian splat properties (opacity, scaling, rotation)
    /// Returns false for simple point clouds (xyz + colors only)
    LFS_IO_API bool is_gaussian_splat_ply(const std::filesystem::path& filepath);

    /// Check if the loader reads this file as a triangle mesh: a mesh format, a PLY with faces,
    /// or a GLB without splat data
    LFS_IO_API bool is_mesh_file(const std::filesystem::path& filepath);

    /// Load PLY as simple point cloud (xyz + optional colors and normals)
    /// Use this for PLY files that are NOT Gaussian splats
    LFS_IO_API std::expected<PointCloud, std::string> load_ply_point_cloud(const std::filesystem::path& filepath,
                                                                           const LoadOptions& options = {});

    /// Collect core files referenced by an OPF dataset (manifest, OPF JSONs,
    /// selected point cloud glTF + buffers, and images) for dataset embedding.
    [[nodiscard]] LFS_IO_API std::vector<std::pair<std::filesystem::path, std::string>>
    collect_opf_embeddable_files(const std::filesystem::path& path,
                                 const std::string& images_folder = {});

} // namespace lfs::io
