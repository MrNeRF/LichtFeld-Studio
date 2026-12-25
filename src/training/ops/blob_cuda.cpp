/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/blob_cuda.hpp"
namespace lfs::training {
    namespace {
        namespace bs = kernels::blob_seeding;

        bs::ViewPeaks detect(gpu_ops::In image, const int view, bs::DetectionWorkspace& workspace) {
            return bs::cuda_detect_peaks(image, view, workspace, nullptr);
        }

        bs::ViewPeaks detect_lens(gpu_ops::In image, const int view, bs::DetectionWorkspace& workspace,
                                  const core::UndistortParams& lens) {
            return bs::cuda_detect_peaks(image, view, workspace, &lens);
        }

        std::vector<std::pair<int, int>> void_cells(gpu_ops::In seal, gpu_ops::In alpha, gpu_ops::In mask, gpu_ops::In roi,
                                                    const bs::VoidCellQuery& query) {
            return bs::cuda_collect_void_seed_cells(seal, alpha, mask, roi, query.width, query.height, query.pitch,
                                                    query.mask_is_seg_ignore, query.mask_keep_min, query.min_cells);
        }
    } // namespace

    const gpu_ops::BlobOps& cuda_blob_ops() {
        static const gpu_ops::BlobOps result{.detect = detect,
                                             .downsample = bs::cuda_downsample_rgb,
                                             .sweep = bs::cuda_sweep_peaks,
                                             .void_cells = void_cells,
                                             .detect_lens = detect_lens};
        return result;
    }
} // namespace lfs::training
