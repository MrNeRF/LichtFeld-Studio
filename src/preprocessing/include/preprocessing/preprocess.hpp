/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/nn/weight_file.hpp"
#include "core/parameters.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::preprocessing {

    enum class CachedModel : unsigned char {
        Sam2,
        Da3Metric,
        AnyCalib,
        Lpips,
        LlmDet
    };

    struct ModelDescriptor {
        CachedModel id;
        std::string_view name;
        std::string_view category_key;
        std::string_view filename;
        std::string_view url;
        std::string_view sha256;
    };

    struct ModelCacheState {
        std::filesystem::path path;
        std::uintmax_t bytes = 0;
        bool present = false;
        bool busy = false;
    };

    [[nodiscard]] std::span<const ModelDescriptor> model_catalog();
    [[nodiscard]] lfs::Result<ModelCacheState> inspect_cached_model(CachedModel model);
    enum class ModelPreparationPhase { Waiting,
                                       Downloading,
                                       Verifying };
    // Invoked synchronously on the acquisition worker. A zero total is unknown;
    // bytes describe the current phase, not overall operation completion.
    using ModelPreparationCallback = std::function<void(ModelPreparationPhase, std::uintmax_t, std::uintmax_t)>;
    // Verification reads only the managed archive; acquisition may migrate it.
    enum class ModelPreparationMode { Acquire,
                                      Verify };
    [[nodiscard]] lfs::Result<core::nn::WeightFile> prepare_cached_model(
        CachedModel model, bool allow_download, const std::function<bool()>& cancel_requested = {},
        const ModelPreparationCallback& progress = {}, ModelPreparationMode mode = ModelPreparationMode::Acquire);
    [[nodiscard]] lfs::Result<bool> remove_cached_model(CachedModel model);

    [[nodiscard]] lfs::Result<core::nn::WeightFile> ensure_da3_weights(
        bool allow_download,
        const std::function<bool()>& cancel_requested = {},
        const ModelPreparationCallback& progress = {});

    [[nodiscard]] lfs::Result<core::nn::WeightFile> ensure_anycalib_weights(
        bool allow_download,
        const std::function<bool()>& cancel_requested = {},
        const ModelPreparationCallback& progress = {});

    [[nodiscard]] lfs::Result<core::nn::WeightFile> ensure_lpips_weights(bool allow_download);

    // The SAM 2 archive with the memory encoder that video masking tracks with.
    [[nodiscard]] lfs::Result<core::nn::WeightFile> ensure_sam2_video_weights(
        bool allow_download,
        const std::function<bool()>& cancel_requested = {},
        const ModelPreparationCallback& progress = {});

    [[nodiscard]] lfs::Result<core::nn::WeightFile> ensure_llmdet_weights(
        bool allow_download,
        const std::function<bool()>& cancel_requested = {},
        const ModelPreparationCallback& progress = {});

    using PreprocessProgressCallback = std::function<void(
        std::size_t done, std::size_t total, std::string_view filename)>;

    struct PreprocessJob {
        std::filesystem::path image_path;
        std::filesystem::path depth_path;
        std::filesystem::path normals_path;
        bool write_depth = false;
        bool write_normals = false;
    };

    struct PreprocessPlan {
        std::filesystem::path dataset_root;
        std::filesystem::path images_dir;
        std::vector<std::filesystem::path> images;
        std::vector<PreprocessJob> jobs;
        std::size_t skipped = 0;
    };

    struct PreprocessRunResult {
        bool ok = true;
        std::string error;
        std::size_t processed = 0;
        std::size_t skipped = 0;
    };

    [[nodiscard]] PreprocessPlan build_preprocess_plan(
        const lfs::core::param::PreprocessParameters& params);

    int run_preprocess(const lfs::core::param::PreprocessParameters& params);

    PreprocessRunResult run_preprocess_ex(
        const lfs::core::param::PreprocessParameters& params,
        const PreprocessProgressCallback& progress = {});

    std::filesystem::path ensure_sam2_weights(bool no_download = false);

    // Downloads on first use, like the other cached models.
    std::filesystem::path ensure_romav1_weights(bool no_download = false);

    // Where those weights are cached, whether or not they are there yet.
    std::filesystem::path romav1_weights_cache_path();

} // namespace lfs::preprocessing
