/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/temporal_splat_row.hpp"
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <span>
#include <string>
#include <string_view>

namespace lfs::core {

    constexpr uint32_t CHECKPOINT_MAGIC = 0x4C464B50; // "LFKP"
    constexpr uint32_t CHECKPOINT_MIN_SUPPORTED_VERSION = 1;
    constexpr uint32_t CHECKPOINT_VERSION_HAS_SPARSITY = 2;
    constexpr uint32_t CHECKPOINT_VERSION_FIELDWISE_CONFIGS = 3;
    constexpr uint32_t CHECKPOINT_VERSION_HAS_POPSPA = 4;
    constexpr uint32_t CHECKPOINT_VERSION_HAS_TEMPORAL_MOTION = 5;
    constexpr uint32_t CHECKPOINT_VERSION_PORTABLE_TEMPORAL_ROWS = 6;
    constexpr uint32_t CHECKPOINT_VERSION = CHECKPOINT_VERSION_PORTABLE_TEMPORAL_ROWS;
    constexpr uint64_t MAX_CHECKPOINT_FILE_BYTES = 256ULL * 1024ULL * 1024ULL * 1024ULL;
    constexpr uint64_t MAX_CHECKPOINT_JSON_BYTES = 16ULL * 1024ULL * 1024ULL;
    constexpr uint32_t MAX_CHECKPOINT_STRATEGY_NAME_BYTES = 64;
    constexpr uint32_t MAX_CHECKPOINT_GAUSSIANS = 1'000'000'000;

    enum class CheckpointFlags : uint32_t {
        NONE = 0,
        HAS_BILATERAL_GRID = 1 << 0,
        HAS_PPISP = 1 << 1,
        HAS_PPISP_CONTROLLER = 1 << 2,
        HAS_SPARSITY = 1 << 3,
        HAS_POPSPA = 1 << 4,
        // Per-photo alignment warp stored as a bare tensor before the parameter JSON. Readers accept
        // it; writers never set it, because builds that do not know the bit refuse the whole file.
        // Writers store the field as an optional tagged block after the JSON (training/checkpoint.cpp).
        HAS_CALIBRATION_CORRECTION = 1 << 5,
        HAS_TEMPORAL_MOTION = 1 << 6,
    };

    constexpr CheckpointFlags operator|(const CheckpointFlags a, const CheckpointFlags b) {
        return static_cast<CheckpointFlags>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
    }

    constexpr bool has_flag(const CheckpointFlags flags, const CheckpointFlags flag) {
        return (static_cast<uint32_t>(flags) & static_cast<uint32_t>(flag)) != 0;
    }

    struct CheckpointHeader {
        uint32_t magic = CHECKPOINT_MAGIC;
        uint32_t version = CHECKPOINT_VERSION;
        int32_t iteration = 0;
        uint32_t num_gaussians = 0;
        int32_t sh_degree = 0;
        CheckpointFlags flags = CheckpointFlags::NONE;
        uint64_t params_json_offset = 0;
        uint64_t params_json_size = 0;
    };

    LFS_CORE_API std::expected<void, std::string> validate_checkpoint_header(
        const CheckpointHeader& header,
        uint64_t file_size);

    LFS_CORE_API std::expected<CheckpointHeader, std::string> load_checkpoint_header(
        const std::filesystem::path& path);
    using CheckpointHeaderLoadResult =
        decltype(load_checkpoint_header(std::filesystem::path{}));

    // Stream overloads are the bounded-window entry points used by CKPT
    // chapters. The stream must be seekable, positioned at byte zero, and
    // expose exactly file_size bytes.
    LFS_CORE_API CheckpointHeaderLoadResult load_checkpoint_header(
        std::istream& stream,
        uint64_t file_size);

    // Only a trainer restoring the motion block can use the canonical component on its own.
    enum class CheckpointModelUse { StaticAsset,
                                    RestoreTraining };

    LFS_CORE_API std::expected<SplatData, std::string> load_checkpoint_splat_data(
        const std::filesystem::path& path,
        SplatTensorAllocator tensor_allocator = {},
        CheckpointModelUse use = CheckpointModelUse::StaticAsset);
    using CheckpointSplatDataLoadResult =
        decltype(load_checkpoint_splat_data(std::filesystem::path{}));

    // Reads one motion or Adam block at the current cursor, validating its wire
    // format before handing bounded batches of canonical rows to the consumer.
    LFS_CORE_API void read_temporal_checkpoint_block(std::istream& stream, size_t count, uint32_t version,
                                                     const std::function<void(size_t, std::span<const TemporalSplatRow>)>& consume);

    LFS_CORE_API CheckpointSplatDataLoadResult load_checkpoint_splat_data(
        std::istream& stream,
        uint64_t file_size,
        SplatTensorAllocator tensor_allocator = {},
        CheckpointModelUse use = CheckpointModelUse::StaticAsset,
        std::vector<TemporalSplatRow>* playback_rows = nullptr,
        std::optional<TemporalSplatTimeRange>* playback_range = nullptr);

    LFS_CORE_API std::expected<param::TrainingParameters, std::string> load_checkpoint_params(
        const std::filesystem::path& path);
    using CheckpointParametersLoadResult =
        decltype(load_checkpoint_params(std::filesystem::path{}));

    LFS_CORE_API CheckpointParametersLoadResult load_checkpoint_params(
        std::istream& stream,
        uint64_t file_size);

    LFS_CORE_API param::TrainingParameters parse_checkpoint_params_json(
        std::string_view json_text,
        param::TrainingParameters base_params = {});

    LFS_CORE_API bool parse_checkpoint_antialiased_json(std::string_view json_text);

} // namespace lfs::core
