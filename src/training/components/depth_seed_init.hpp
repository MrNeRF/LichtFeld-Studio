/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "kernels/depth_loss.hpp"
#include "kernels/depth_seed_init.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace lfs::training {

    class BackgroundSH;
    class CalibrationCorrection;

    struct DepthSeedApertureGuard {
        float cx_norm = 0.5f;
        float cy_norm = 0.5f;
        float r_norm = 0.0f;
    };

    struct DepthSeedStats {
        size_t original_sfm_count = 0;
        size_t seed_budget = 0;
        size_t eligible_photographs = 0;
        float median_sfm_spacing = 0.0f;
        float final_seed_spacing = 0.0f;
        float tangent_sigma = 0.0f;
        float normal_sigma = 0.0f;
        size_t post_gap_candidates = 0;
        size_t accepted_seeds = 0;
        double wall_ms = 0.0;
    };

    struct DepthSeedInputs {
        // Optional uncapped original SfM reference positions [N_ref, 3] used for reference spacing h
        // and gap occupancy hash (invariant to Gaussian max_cap).
        core::Tensor sfm_reference_means;
        std::vector<std::shared_ptr<core::Camera>> train_cameras;
        const std::unordered_map<int, kernels::DepthAnchor>* depth_anchors = nullptr;
        const CalibrationCorrection* calibration = nullptr;
        const BackgroundSH* skybox = nullptr;
        std::unordered_map<int, DepthSeedApertureGuard> aperture_guards;
        core::Camera::NormalPriorDecode normal_decode{};
        core::param::MaskMode mask_mode = core::param::MaskMode::None;
        bool use_alpha_as_mask = false;
        bool invert_masks = false;
        float mask_threshold = 0.5f;
        bool binarize_masks = true;
        core::MaskSampling mask_sampling = core::MaskSampling::Continuous;
        bool apply_undistortion = false;
        bool metric_depth_mode = false;
        int resize_factor = -1;
        int dataset_max_width = 0;
        int max_seed_long_side = 512;
        size_t max_cap = 0;
        float flat_init_ratio = 0.12f;
        float tangent_spacing_factor = 0.55f;
        float init_opacity = 0.50f;
    };

    struct DepthSeedResult {
        bool ok = false;
        size_t added_seeds = 0;
        DepthSeedStats stats{};
        std::unique_ptr<core::SplatData> merged_model;
        std::string error;
    };

    // Step-0 multi-view-verified DA3 depth+normal gap-filling initializer.
    // Does NOT mutate `model` in place: constructs and returns `merged_model` containing the
    // original SfM rows followed by compact, flat, normal-aligned Gaussian disks only where
    // original SfM has genuine spatial gaps (>= median SfM spacing h). The caller performs the
    // live-model swap under its exclusive mutation lock protocol.
    DepthSeedResult build_depth_seeded_model(
        const core::SplatData& model,
        const DepthSeedInputs& inputs,
        cudaStream_t stream);

} // namespace lfs::training
