/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/point_cloud.hpp"
#include "core/provenance.hpp"
#include "core/splat_data.hpp"
#include "core/temporal_export_options.hpp"
#include "core/temporal_splat_row.hpp"
#include "io/error.hpp"
#include "io/export_progress.hpp"
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <glm/vec3.hpp>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace lfs::io {

    using lfs::core::PointCloud;
    using lfs::core::SplatData;

    // ============================================================================
    // PLY Export
    // ============================================================================

    struct PlyAttributeBlock {
        // Per-vertex data shaped [N] or [N,C]. The leading dimension must match the exported
        // vertex count. When saving SplatData with a deleted mask, exporters accept either
        // raw-count rows or already-filtered visible-count rows. Values are exported as float32.
        lfs::core::Tensor values;
        // Final PLY property names, one per exported column after [N,C] expansion.
        // names.size() must match the exported column count. Names must be non-empty tokens
        // without whitespace/control characters, must be unique within the block and across the
        // final vertex schema, and must not collide with built-in Gaussian/color property ids.
        std::vector<std::string> names;
    };

    struct PlySaveOptions {
        std::filesystem::path output_path;
        bool binary = true;
        bool async = false;
        ExportProgressCallback progress_callback = nullptr;
        // Additional per-vertex float properties appended after the built-in PLY schema.
        std::vector<PlyAttributeBlock> extra_attributes = {};
        std::optional<core::TemporalSplatTimeRange> temporal_time_range;
        std::optional<core::ProvenanceStamp> provenance{}; // always written to the format's metadata slot; caller chooses full vs minimal, writers fall back to minimal
        // When true, writes `comment SplatRenderMode: mip` in the PLY header.
        // Defaults to splat_data.is_antialiased() in save_ply(const SplatData&, ...).
        std::optional<bool> antialiased{};
    };

    /**
     * @brief Save SplatData to PLY file
     * @return Result<void> - success or Error with details
     * @note When async=true, returns immediately. Use returned future to check result.
     */
    [[nodiscard]] LFS_IO_API Result<void> save_ply(const SplatData& splat_data, const PlySaveOptions& options);
    [[nodiscard]] LFS_IO_API Result<void> save_asog(const SplatData& splat_data, const std::filesystem::path& output,
                                                    std::optional<double> fps = {}, const ExportProgressCallback& progress = {},
                                                    const core::TemporalExportOptions& precision = {},
                                                    const std::function<bool()>& cancelled = {});
    [[nodiscard]] LFS_IO_API Result<void> save_trigsbin(const SplatData& splat_data, const std::filesystem::path& output,
                                                        std::optional<double> fps = {}, const ExportProgressCallback& progress = {});
    [[nodiscard]] LFS_IO_API Result<void> save_ply(const PointCloud& point_cloud, const PlySaveOptions& options);

    LFS_IO_API std::vector<std::string> get_ply_attribute_names(const SplatData& splat_data);

    // ============================================================================
    // SOG Export (SuperSplat format)
    // ============================================================================

    struct SogSaveOptions {
        std::filesystem::path output_path;
        int version = 3; // SOG format version: 3 (default, exp-map quats + quadratic opacity + 24-bit SH labels) or 2 (legacy)
        int kmeans_iterations = 10;
        bool use_gpu = true;
        ExportProgressCallback progress_callback = nullptr;
        std::optional<core::ProvenanceStamp> provenance{}; // always written to the format's metadata slot; caller chooses full vs minimal, writers fall back to minimal
    };

    struct SsogSaveOptions {
        std::filesystem::path output_path;
        int version = 3; // SOG unit format version: 3 (default) or 2 (legacy)
        int lod_levels = 4;
        float lod_ratio = 0.5f;
        int chunk_count_k = 512;
        float chunk_extent = 16.0f;
        int chunk_min_k = 8;
        int kmeans_iterations = 10;
        bool use_gpu = true;
        ExportProgressCallback progress_callback = nullptr;
        std::optional<core::ProvenanceStamp> provenance{};

        [[nodiscard]] bool validate() const {
            return (version == 2 || version == 3) &&
                   lod_levels >= 1 && lod_levels <= 8 &&
                   std::isfinite(lod_ratio) && lod_ratio > 0 && lod_ratio < 1 &&
                   chunk_count_k > 0 && chunk_min_k >= 0 &&
                   std::isfinite(chunk_extent) && chunk_extent > 0 && kmeans_iterations >= 1;
        }
    };

    [[nodiscard]] LFS_IO_API Result<void> save_ssog(const SplatData&, const SsogSaveOptions&);

    // What a streaming viewer relies on in an SSOG archive, from its ZIP central directory and lod-meta.json alone.
    struct SsogArchiveSummary {
        std::vector<std::size_t> counts; // lod-meta.json counts, level 0 finest; empty when the file has none
        bool webp_stored = true;         // every .webp member is stored uncompressed
        bool empty_license = false;      // a license member beside lod-meta.json holds no bytes
        std::optional<int> min_unit_sog_version;
        std::optional<int> max_unit_sog_version;
    };
    using ByteRangeReader = std::function<bool(std::uint64_t offset, std::span<std::byte> destination)>;
    [[nodiscard]] LFS_IO_API Result<SsogArchiveSummary> summarize_ssog_archive(std::uint64_t size,
                                                                               const ByteRangeReader& read_at);
    // Structurally parse meta.json from a single SOG ZIP archive and return its exact integer version (1, 2, or 3).
    [[nodiscard]] LFS_IO_API Result<int> summarize_sog_archive_version(std::uint64_t size,
                                                                       const ByteRangeReader& read_at);

    struct SsogLoadOptions {
        int lod_level = 0; // Negative levels count from the coarsest (-1).
    };

    /**
     * @brief Save SplatData to SOG (SuperSplat) format
     * @return Result<void> - success or Error with details (disk space, encoding, archive errors)
     */
    [[nodiscard]] LFS_IO_API Result<void> save_sog(const SplatData& splat_data, const SogSaveOptions& options);

    // ============================================================================
    // HTML Viewer Export
    // ============================================================================

    struct HtmlExportOptions {
        std::filesystem::path output_path;
        int kmeans_iterations = 10;
        ExportProgressCallback progress_callback = nullptr;
        std::optional<core::ProvenanceStamp> provenance{}; // always written to the format's metadata slot; caller chooses full vs minimal, writers fall back to minimal
        std::optional<glm::vec3> background_color{};
    };

    /**
     * @brief Export SplatData as standalone HTML viewer
     * @return Result<void> - success or Error with details
     */
    [[nodiscard]] LFS_IO_API Result<void> export_html(const SplatData& splat_data, const HtmlExportOptions& options);

    // ============================================================================
    // SPZ Export (Niantic compressed format)
    // ============================================================================

    inline constexpr int kSpzExportZstdLevel = 9;

    struct SpzSaveOptions {
        std::filesystem::path output_path;
        int version = 4;                             // SPZ container version: 4 (zstd, current) or 3 (legacy gzip)
        int compression_level = kSpzExportZstdLevel; // zstd compression level for SPZ v4
        ExportProgressCallback progress_callback = nullptr;
        std::optional<core::ProvenanceStamp> provenance{}; // always written to the format's metadata slot; caller chooses full vs minimal, writers fall back to minimal
        bool glb = false;                                  // wrap an SPZ v3 payload in a glTF binary (KHR_gaussian_splatting_compression_spz_2)
    };

    /**
     * @brief Save SplatData to SPZ (Niantic compressed gaussian splat) format
     * @return Result<void> - success or Error with details
     */
    [[nodiscard]] LFS_IO_API Result<void> save_spz(const SplatData& splat_data, const SpzSaveOptions& options);

    // ============================================================================
    // USD Export (OpenUSD Gaussian ParticleField)
    // ============================================================================

    struct UsdSaveOptions {
        std::filesystem::path output_path;
        ExportProgressCallback progress_callback = nullptr;
        std::optional<core::ProvenanceStamp> provenance{}; // always written to the format's metadata slot; caller chooses full vs minimal, writers fall back to minimal
    };

    /**
     * @brief Save SplatData to OpenUSD Gaussian ParticleField format
     * @return Result<void> - success or Error with details
     */
    [[nodiscard]] LFS_IO_API Result<void> save_usd(const SplatData& splat_data, const UsdSaveOptions& options);

    // ============================================================================
    // USDZ Export (NuRec / Omniverse-compatible package)
    // ============================================================================

    struct NurecUsdzSaveOptions {
        std::filesystem::path output_path;
        ExportProgressCallback progress_callback = nullptr;
        std::optional<core::ProvenanceStamp> provenance{}; // always written to the format's metadata slot; caller chooses full vs minimal, writers fall back to minimal
    };

    /**
     * @brief Save SplatData to NuRec-in-USDZ format compatible with PLY_to_USD / Omniverse
     * @return Result<void> - success or Error with details
     */
    [[nodiscard]] LFS_IO_API Result<void> save_nurec_usdz(const SplatData& splat_data, const NurecUsdzSaveOptions& options);

    // ============================================================================
    // RAD Export (Random Access Dataset format)
    // ============================================================================

    inline constexpr std::uint32_t kRadNativeChunkSplats =
        static_cast<std::uint32_t>(lfs::core::SplatLodTree::kChunkSplats);
    inline constexpr std::uint32_t kRadStreamableChunkSplats = 65'536;

    struct RadSaveOptions {
        std::filesystem::path output_path;
        int compression_level = 6;                            // gzip compression level (0-9, default 6)
        bool flip_y = false;                                  // Flip Y axis on export
        std::uint32_t chunk_size = kRadStreamableChunkSplats; // RAD splats per file chunk
        ExportProgressCallback progress_callback = nullptr;   // Progress callback
        std::optional<core::ProvenanceStamp> provenance{};    // always written to the format's metadata slot; caller chooses full vs minimal, writers fall back to minimal
    };

    /**
     * @brief Save SplatData to RAD (Random Access Dataset) format
     * @return Result<void> - success or Error with details
     */
    [[nodiscard]] LFS_IO_API Result<void> save_rad(const SplatData& splat_data, const RadSaveOptions& options);

} // namespace lfs::io
