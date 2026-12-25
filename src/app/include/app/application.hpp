/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/nn/weight_file.hpp"
#include <filesystem>
#include <memory>
#include <optional>

namespace lfs::core::param {
    struct TrainingParameters;
}

namespace lfs::app {

    // Refuses drivers and GPUs this build cannot run on. Returns false after reporting the
    // reason; callers must not continue. show_dialog is for the interactive GUI path only. viewer_only
    // lets the GUI continue on the Vulkan tensor backend when CUDA is unusable.
    bool preflightGpu(bool show_dialog, bool viewer_only = false);

#if LFS_HAS_CUDA
    // Initializes the primary CUDA context, lowers the per-thread stack limit, and records
    // baseline driver reservations in VramProfiler.
    void analyzeCudaContextDistribution();
#endif

    // Routes core image loads (masks, depth and normal sidecars) through the cache loader.
    void install_image_loader(bool use_cpu_memory);

    // LFS_LPIPS_WEIGHTS, else the downloaded weights; nullopt with a warning when neither is available.
    [[nodiscard]] std::optional<core::nn::WeightFile> prepare_lpips_weights(bool allow_download);

    class Application {
    public:
        int run(std::unique_ptr<lfs::core::param::TrainingParameters> params);
    };

} // namespace lfs::app
