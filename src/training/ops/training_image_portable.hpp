/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/training_image.hpp"

namespace lfs::training {
    // TrainingImageOps::downsample, camera_loss and reset_camera_loss_trends for every backend that runs
    // GpuKernelModule programs.
    void portable_downsample(gpu_ops::In source, gpu_ops::Out destination, gpu_ops::DownsampleKind kind);
    void portable_camera_loss(gpu_ops::In total_loss, gpu_ops::In image_loss, gpu_ops::In mask_penalty,
                              gpu_ops::Out records, const gpu_ops::CameraLossUpdate& update);
    void portable_reset_camera_loss_trends(gpu_ops::Out records);
} // namespace lfs::training
