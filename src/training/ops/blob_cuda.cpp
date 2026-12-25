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
    } // namespace

    const gpu_ops::BlobOps& cuda_blob_ops() {
        static const gpu_ops::BlobOps result{.detect = detect,
                                             .downsample = bs::cuda_downsample_rgb,
                                             .sweep = bs::cuda_sweep_peaks,
                                             .detect_lens = detect_lens};
        return result;
    }
} // namespace lfs::training
