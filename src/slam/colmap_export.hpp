/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <io/loader.hpp>
#include <slam/session.hpp>
#include <span>
#include <stop_token>
#include <unordered_map>
#include <vector>

namespace lfs::slam {
    // Legacy compatibility constants (kept for existing callers/tests; geometry/confidence-aware
    // pruning with target_max_points = 0 adapts naturally without an artificial flat point cap).
    inline constexpr size_t kDefaultColmapExportMaxPoints = 4'000'000;
    inline constexpr size_t kHardColmapExportMaxPoints = 4'000'000;

    enum class ExportPointSource { Sparse,
                                   VisualDepth,
                                   Lidar };
    [[nodiscard]] ExportPointSource exportPointSource(const Snapshot& state);

    // Geometry- and confidence-aware point-cloud pruning options replacing blind uniform striding.
    struct PointCloudPruneOptions {
        size_t target_max_points = 0;               // 0 = geometry-driven (no flat cap); > 0 = soft importance-ranked budget.
        double flat_redundancy_voxel_ratio = 0.012; // Coarse voxel ratio (vs scene p98 radius) for flat planar patches.
        double detail_voxel_ratio = 0.003;          // Fine detail voxel ratio preserved on corners/edges/high-texture regions.
        float flat_normal_cos_threshold = 0.96f;    // Mean normal coherence above which a voxel is treated as planar.
        float flat_color_std_threshold = 0.045f;    // RGB std below which a planar voxel is treated as uniform.
        bool enable_geometry_pruning = true;
        bool visual_seed_only = false;
    };

    struct PrunedPointCloud {
        core::Tensor means;   // [M, 3] Float32 CPU
        core::Tensor colors;  // [M, 3] UInt8 CPU
        core::Tensor normals; // [M, 3] Float32 CPU (invalid if input has no normals)
        size_t input_points = 0;
        size_t output_points = 0;
        size_t flat_points_pruned = 0;
        size_t budget_points_pruned = 0;
    };

    // Prunes redundant low-curvature flat-surface points while preserving high-curvature edges,
    // textured detail, and high-parallax / long-track landmarks.
    [[nodiscard]] PrunedPointCloud prunePointCloudGeometryAware(
        const core::Tensor& points_f32,
        const core::Tensor& colors,
        const core::Tensor& normals_f32 = {},
        const core::Tensor& track_lengths_i32 = {},
        const core::Tensor& parallax_deg_f32 = {},
        const PointCloudPruneOptions& options = {});

    // Unsaturated optical Laplacian-variance sharpness score on packed RGB8 (0 on flat images).
    // Uses 2px-strided Laplacian on high-res frames (>=960px) to reject sensor noise while
    // strongly separating motion-blurred frames from sharp frames across textured outdoor scenes.
    [[nodiscard]] float computeOpticalSharpness(const uint8_t* rgb, int w, int h);
    // Device-aware overload: evaluates CUDA HWC uint8 tensors directly on GPU without D2H copy.
    [[nodiscard]] float computeOpticalSharpness(const core::Tensor& rgb);

    // User-adjustable pre-dataset keyframe curation: rejects motion-blurred frames via optical
    // Laplacian sharpness scoring and selects spatially & angularly distinct views (sharpest-first).
    [[nodiscard]] DatasetFrameProposal proposeDatasetKeyframes(
        const Snapshot& state,
        const DatasetFrameSelectionOptions& options,
        std::unordered_map<uint32_t, float>* sharpness_cache = nullptr,
        const DatasetExportProgress& progress = {},
        std::stop_token stop = {});

    // Collects the eligible dataset candidate cameras in the exact ID space returned by
    // proposeDatasetKeyframes().selected_camera_ids.
    [[nodiscard]] std::vector<CameraSample> collectDatasetCandidateCameras(
        const Snapshot& state,
        bool use_tracked_trajectory = true);

    void validateDatasetExportDestination(
        const Snapshot& state,
        const std::filesystem::path& output_dir,
        std::span<const std::filesystem::path> extra_protected_sources = {});

    void exportColmapDataset(const Snapshot& state,
                             const std::filesystem::path& output_dir,
                             size_t max_points = kDefaultColmapExportMaxPoints,
                             const DatasetFrameSelectionOptions& frame_selection = {},
                             std::unordered_map<uint32_t, float>* sharpness_cache = nullptr,
                             const DatasetExportOptions& options = {},
                             std::vector<core::param::CameraMaskSpec>* out_camera_masks = nullptr);

    // Zero-copy in-memory SLAM -> 3DGS handoff payload ready for SceneManager::applyLoadedDataset(),
    // skipping disk COLMAP cameras.bin/images.bin/points3D.bin/points3D.ply round-trip.
    struct InMemoryHandoffResult {
        io::LoadResult load_result;
        size_t camera_count = 0;
        size_t point_count = 0;
        size_t mask_count = 0;
        std::filesystem::path staging_root;
        std::vector<core::param::CameraMaskSpec> camera_masks;
    };

    [[nodiscard]] InMemoryHandoffResult buildLoadedSceneFromSnapshot(
        const Snapshot& state,
        const std::filesystem::path& image_cache_dir = {},
        const PointCloudPruneOptions& prune_options = {},
        const DatasetFrameSelectionOptions& frame_selection = {},
        std::unordered_map<uint32_t, float>* sharpness_cache = nullptr,
        const DatasetExportProgress& progress = {},
        bool persist_dataset = false,
        const std::optional<glm::dmat4>& output_transform = std::nullopt,
        std::stop_token stop = {});
} // namespace lfs::slam
