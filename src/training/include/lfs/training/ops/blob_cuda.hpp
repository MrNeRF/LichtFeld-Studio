/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "lfs/training/ops/blob.hpp"
namespace lfs::training {
    const gpu_ops::BlobOps& cuda_blob_ops();
}
namespace lfs::training::kernels::blob_seeding {
    ViewPeaks cuda_detect_peaks(const core::Tensor&, int, DetectionWorkspace&, const core::UndistortParams* lens);
    core::Tensor cuda_downsample_rgb(const core::Tensor&, int, DetectionWorkspace&);
    core::Tensor cuda_sweep_peaks(const core::Tensor&, const core::Tensor&, const core::Tensor&, const core::Tensor&);
    std::vector<std::pair<int, int>> cuda_collect_void_seed_cells(const core::Tensor& seal_mask, const core::Tensor& alpha,
                                                                  const core::Tensor& mask_tile, const core::Tensor& roi_weight,
                                                                  int width, int height, int pitch, bool mask_is_seg_ignore,
                                                                  float mask_keep_min, int min_cells);
} // namespace lfs::training::kernels::blob_seeding
