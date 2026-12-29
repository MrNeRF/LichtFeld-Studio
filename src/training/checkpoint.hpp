/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

/**
 * @file checkpoint.hpp
 * @brief Embedded checkpoint serialization and legacy .resume import
 *
 * Format types and read-only functions live in core/checkpoint_format.hpp.
 * This header provides embedded serialization and import-only loading that
 * depend on training types (IStrategy, BilateralGrid, PPISP).
 */

#include "core/checkpoint_format.hpp"
#include "core/error.hpp"
#include "core/parameters.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include <cstdint>
#include <expected>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace lfs::training {

    class IStrategy;
    class BilateralGrid;
    class PPISP;
    class PPISPControllerPool;
    class POPSpaController;
    class AdamOptimizer;
    class CalibrationCorrection;
    class BackgroundSH;
    class CameraPoseRefinement;
    struct CameraPoseSharedCheckpointState;

    struct CheckpointAppearance {
        std::unique_ptr<PPISP> ppisp;
        std::unique_ptr<PPISPControllerPool> controller;
    };

    // Read appearance from an existing CKPT stream without restoring the model,
    // optimizer or live trainer. No checkpoint bytes are changed.
    [[nodiscard]] lfs::Result<CheckpointAppearance> load_checkpoint_appearance(
        std::istream& source, std::uint64_t source_bytes);

    struct CheckpointStreamResult {
        lfs::core::CheckpointHeader header;
        std::uint64_t bytes = 0;
    };

    // Serialize the exact LFKP stream to a seekable destination for embedding
    // in a .licht CKPT chapter.
    // An initialized POPSpa controller requires its dedicated Adam optimizer;
    // the two form one v4 payload.
    [[nodiscard]] lfs::Result<CheckpointStreamResult>
    serialize_checkpoint(
        std::ostream& destination,
        int iteration,
        const IStrategy& strategy,
        const lfs::core::param::TrainingParameters& params,
        const BilateralGrid* bilateral_grid,
        const PPISP* ppisp,
        const PPISPControllerPool* ppisp_controller_pool,
        const POPSpaController* popspa_controller = nullptr,
        const AdamOptimizer* popspa_optimizer = nullptr,
        const CalibrationCorrection* calibration_correction = nullptr,
        const BackgroundSH* skybox = nullptr,
        std::optional<core::TemporalSplatTimeRange> capture_range = {},
        const CameraPoseSharedCheckpointState* pose_shared_state = nullptr);

    /// True when the checkpoint carries a calibration correction field. Moves the read position of `source`.
    [[nodiscard]] bool checkpoint_has_calibration_correction(
        std::istream& source, std::uint64_t source_bytes, const lfs::core::CheckpointHeader& header);

    /// True when the checkpoint carries shared per-lens calibration metadata (LFSC). Moves `source`.
    [[nodiscard]] bool checkpoint_has_shared_calibration_meta(
        std::istream& source, std::uint64_t source_bytes, const lfs::core::CheckpointHeader& header);

    /// True when the checkpoint carries a learned skybox trailing block. Moves the read position of `source`.
    [[nodiscard]] bool checkpoint_has_skybox(
        std::istream& source, std::uint64_t source_bytes, const lfs::core::CheckpointHeader& header);

    /// Reads the learned skybox coefficients from a checkpoint stream without loading the model or optimizer.
    /// Returns std::nullopt when the checkpoint has no skybox block or the block is damaged.
    [[nodiscard]] std::optional<lfs::core::SkyboxSHSnapshot> load_checkpoint_skybox(
        std::istream& source, std::uint64_t source_bytes, const lfs::core::CheckpointHeader& header);

    [[nodiscard]] std::string validate_checkpoint_training_mode(
        const core::CheckpointHeader& header, const IStrategy& strategy, bool temporal_training);

    /// Import a standalone legacy checkpoint.
    std::expected<int, std::string> load_checkpoint(
        const std::filesystem::path& path,
        IStrategy& strategy,
        lfs::core::param::TrainingParameters& params,
        BilateralGrid* bilateral_grid,
        PPISP* ppisp,
        PPISPControllerPool* ppisp_controller_pool,
        lfs::core::SplatTensorAllocator tensor_allocator = {},
        POPSpaController* popspa_controller = nullptr,
        AdamOptimizer* popspa_optimizer = nullptr,
        CalibrationCorrection* calibration_correction = nullptr,
        BackgroundSH* skybox = nullptr,
        CameraPoseRefinement* pose_refinement = nullptr,
        bool scene_poses_from_checkpoint = false);
    using CheckpointLoadResult = decltype(load_checkpoint(
        std::filesystem::path{},
        std::declval<IStrategy&>(),
        std::declval<
            lfs::core::param::TrainingParameters&>(),
        nullptr, nullptr, nullptr));

    /// Load a complete checkpoint from a bounded, seekable CKPT stream.
    /// When `preloaded_model` is non-null it must already match the CKPT splat
    /// (count, SH degree). The loader seeks past the serialized model instead of
    /// decoding it a second time and moves `preloaded_model` into the isolated
    /// load graph so training tensors stay identical to a cold deserialize.
    /// POPSpa destinations must both be supplied or both null. The supplied Adam
    /// must reference strategy.get_model(); only its owned state is adopted.
    /// Null destinations still consume and validate the complete POPSpa payload.
    /// A checkpoint without a calibration correction, or with a damaged one, leaves `calibration_correction` at
    /// its zero field. Likewise a checkpoint without a sky background, or with a damaged one, resets `skybox` to
    /// its grey start.
    CheckpointLoadResult load_checkpoint(
        std::istream& source,
        std::uint64_t source_bytes,
        IStrategy& strategy,
        lfs::core::param::TrainingParameters& params,
        BilateralGrid* bilateral_grid,
        PPISP* ppisp,
        PPISPControllerPool* ppisp_controller_pool,
        lfs::core::SplatTensorAllocator tensor_allocator = {},
        std::string_view source_name = "embedded CKPT",
        lfs::core::SplatData* preloaded_model = nullptr,
        POPSpaController* popspa_controller = nullptr,
        AdamOptimizer* popspa_optimizer = nullptr,
        CalibrationCorrection* calibration_correction = nullptr,
        BackgroundSH* skybox = nullptr,
        CameraPoseRefinement* pose_refinement = nullptr,
        bool scene_poses_from_checkpoint = false);

} // namespace lfs::training
