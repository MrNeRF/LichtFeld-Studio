/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "training/camera_outlier_detector.hpp"

#include <cstddef>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // The losses of one training view, kept on the GPU. Negative losses: not visited yet.
    struct CameraLossRecord {
        float latest_loss = -1.0f;
        float ema_loss = -1.0f;       // colors the camera frustums
        CameraLossSample photometric; // without priors and mask penalties, for the outlier detector
    };
    static_assert(sizeof(CameraLossRecord) == 20u);

    // The weight of a new visit in each running mean.
    struct CameraLossAlphas {
        float ema = 0.2f;
        float fast = 0.35f;
        float slow = 0.08f;
    };

    // Adds one visit to `record`. All losses are device scalars. `image_loss` is null when only the total is known;
    // `mask_penalty` is the share of `image_loss` that is no photometric loss, or null.
    void launch_update_camera_loss(
        const float* total_loss,
        const float* image_loss,
        const float* mask_penalty,
        CameraLossRecord* record,
        cudaStream_t stream,
        CameraLossAlphas alphas = {});

    // Starts the photometric trends of all views over and keeps the losses of the heatmap.
    void reset_camera_loss_trends(CameraLossRecord* records, std::size_t count, cudaStream_t stream);

} // namespace lfs::training::kernels
