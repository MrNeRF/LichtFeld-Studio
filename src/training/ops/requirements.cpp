/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/registry.hpp"

#include "core/gpu_backend_fwd.hpp"
#include "core/parameters.hpp"
#include "io/pipelined_image_loader.hpp"

#include <format>

namespace lfs::training {
    namespace {

        using core::param::BackgroundMode;
        using core::param::MaskMode;
        using core::param::RasterBackendId;

    } // namespace

    FamilySet training_loader_dependencies(const core::param::TrainingParameters&) {
        FamilySet dependencies;
        // Training images go through the shared image conversion kernels.
        dependencies.set(static_cast<size_t>(Family::SharedImage));
        return dependencies;
    }

    FamilySet required_training_families(
        const core::param::TrainingParameters& resolved,
        const FamilySet input_dependencies) {
        FamilySet required = input_dependencies;
        const auto& opt = resolved.optimization;

        required.set(static_cast<size_t>(Family::Photometric));
        required.set(static_cast<size_t>(Family::Adam));
        required.set(static_cast<size_t>(Family::Sh));
        // The trainer updates the camera-loss heatmap on every step.
        required.set(static_cast<size_t>(Family::TrainingImage));

        if (opt.raster_backend() == RasterBackendId::ThreeDGUT) {
            required.set(static_cast<size_t>(Family::Gsplat));
        } else {
            required.set(static_cast<size_t>(Family::Fast));
        }

        const auto strategy = core::param::canonical_strategy_name(opt.strategy);
        const bool mcmc = strategy == core::param::kStrategyMCMC;
        const bool mrnf = strategy == core::param::kStrategyMRNF;
        const bool igs = strategy == core::param::kStrategyIGSPlus;
        if (opt.thin_structure_weight > 0.f || opt.gradient_loss_weight > 0.f || opt.densify_structure_weight > 0.f)
            required.set(static_cast<size_t>(Family::Structure));
        if (mrnf)
            required.set(static_cast<size_t>(Family::Blob));
        if (mcmc || igs) {
            required.set(static_cast<size_t>(Family::Mcmc));
        }
        if (mrnf || igs) {
            required.set(static_cast<size_t>(Family::Mrnf));
        }
        if (mcmc || mrnf || igs || opt.use_edge_map) {
            required.set(static_cast<size_t>(Family::Refine));
        }
        if (opt.morton_reorder_interval > 0) {
            required.set(static_cast<size_t>(Family::Morton));
        }
        if (opt.mask_mode != MaskMode::None) {
            required.set(static_cast<size_t>(Family::Masks));
            required.set(static_cast<size_t>(Family::SharedImage));
        }
        if (opt.use_depth_loss || opt.use_normal_loss) {
            required.set(static_cast<size_t>(Family::Geometry));
            required.set(static_cast<size_t>(Family::SharedImage));
        }
        if (opt.scale_reg > 0.f || opt.opacity_reg > 0.f) {
            required.set(static_cast<size_t>(Family::ExtraLoss));
        }
        if (opt.enable_sparsity) {
            required.set(static_cast<size_t>(Family::Popspa));
        }
        if (opt.bilateral_grid_active()) {
            required.set(static_cast<size_t>(Family::Bilateral));
        }
        if (opt.ppisp_active()) {
            required.set(static_cast<size_t>(Family::PPISP));
        }
        if (opt.ppisp_active() && opt.ppisp_use_controller) {
            required.set(static_cast<size_t>(Family::Controller));
        }
        if (opt.use_error_map || opt.use_edge_map || opt.bg_modulation ||
            opt.bg_mode == BackgroundMode::Image || opt.bg_mode == BackgroundMode::Random) {
            required.set(static_cast<size_t>(Family::TrainingImage));
        }
        if (opt.undistort || resolved.dataset.resize_factor > 0) {
            required.set(static_cast<size_t>(Family::SharedImage));
        }
        if (opt.bg_mode == BackgroundMode::Skysphere) {
            required.set(static_cast<size_t>(Family::Background));
        }
        if (opt.use_lidar_priors) {
            required.set(static_cast<size_t>(Family::Lidar));
        }
        if (resolved.temporal_training) {
            required.set(static_cast<size_t>(Family::Temporal));
        }
        if (opt.enable_eval) {
            required.set(static_cast<size_t>(Family::Lpips));
        }
        if (opt.perf_bench || opt.profile_start_iter >= 0) {
            required.set(static_cast<size_t>(Family::Session));
        }
        return required;
    }

    std::optional<std::string> unavailable_training_reason(
        const core::param::TrainingParameters& resolved,
        const core::GpuBackend backend,
        const FamilySet input_dependencies) {
        const TrainingOps& ops = training_ops(backend);
        const auto& opt = resolved.optimization;
        const auto name = core::gpu_backend_name(backend);
        // Options with one switch of their own are named by it, before the list of missing families. The default
        // MRNF regularizers a backend lacks are not refused: the trainer warns and runs without them.
        struct Option {
            bool wanted, supported;
            std::string_view does, instead;
        };
        const bool gut = opt.raster_backend() == RasterBackendId::ThreeDGUT;
        const auto* const fast = ops.fast;
        for (const auto& option : {
                 Option{opt.bg_mode == BackgroundMode::Skysphere, ops.background != nullptr,
                        "the learned skysphere background", "Choose another background mode"},
                 Option{opt.use_lidar_priors, ops.lidar != nullptr, "LiDAR priors", "Turn LiDAR priors off"},
                 Option{resolved.temporal_training, ops.temporal != nullptr, "captures that change over time",
                        "Turn temporal training off"},
                 Option{opt.color_variance_weight > 0.f && !gut, fast && fast->color_variance,
                        "the color variance loss", "Set the color variance weight to 0"},
                 Option{opt.surface_consistent_depth,
                        gut ? ops.gsplat && ops.gsplat->surface_depth : fast && fast->surface_depth,
                        "surface-consistent depth", "Turn it off"},
             }) {
            if (option.wanted && !option.supported)
                return std::format("{} training does not support {}. {} or train with the CUDA backend.", name,
                                   option.does, option.instead);
        }
        const FamilySet required = required_training_families(resolved, input_dependencies);
        const auto missing = missing_training_families(ops, required);
        if (!missing.empty()) {
            return training_unavailable_message(backend, missing);
        }
        if (resolved.dataset.loading_params.sharpen.enabled() &&
            !lfs::io::PipelinedImageLoader::supports_sharpening(backend)) {
            return std::format("{} training does not support sharpening training images. "
                               "Set the sharpen amount to 0 or train with the CUDA backend.",
                               name);
        }
        return std::nullopt;
    }

} // namespace lfs::training
