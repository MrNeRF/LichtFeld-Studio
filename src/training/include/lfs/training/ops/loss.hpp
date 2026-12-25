/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/types.hpp"

#include <cstddef>
#include <functional>

namespace lfs::gpu_ops {

    enum class PhotoPath {
        L1,
        SSIM,
        Fused,
        Decoupled,
        MaskedFused,
        MaskedDecoupled
    };

    // Which per-pixel maps of PhotoSaved the caller reads after evaluate.
    enum class PhotoMaps { None,
                           Ssim,
                           ContrastStructure,
                           Both };

    struct PhotoParams {
        PhotoPath path = PhotoPath::Fused;
        float ssim_weight = 0.f;
        bool valid_padding = true;
        float denominator = 0.f;
        float blur_sigma = 0.f;
        bool calibration_fit = false;

        // Float32 [H, W] densification error, max(0, 1 - map), written by the same pass that computes the loss.
        // The map is the SSIM or, with error_map_contrast, its contrast-structure part.
        // Needs PhotometricOps::fused_error_map.
        Tensor error_map;
        bool error_map_contrast = false;
        bool error_map_square = false;
        // Float32 [1] on the GPU in place of `denominator`. Needs PhotometricOps::gpu_denominator.
        Tensor gpu_denominator;
        // Pixels the blurred windows may read, apart from the mask that weights them.
        // Needs PhotometricOps::window_validity.
        Tensor window_validity;
        // Hint: a backend may skip maps the caller does not read.
        PhotoMaps maps = PhotoMaps::Both;
    };

    struct PhotoSaved {
        Tensor ssim_map, cs_map;
        // Diagnostic from an already available host normalization, without a new readback.
        bool empty_mask = false;
        float mask_denominator = 0.f;
        State backend;
    };

    struct PhotoWorkspaceBytes {
        size_t required = 0;
        size_t allocated = 0;
        size_t error_map = 0;
    };

    struct PhotometricOps {
        State (*create)();

        // Binds the caller's outputs to the workspace views this pass produces.
        void (*evaluate)(
            PhotoSaved&, In corrected, In raw, In target, In mask,
            const PhotoParams&, Out loss, Out grad_corrected, Out grad_raw);

        // Allocating metric reduction. maps publishes the per-pixel maps on PhotoSaved.
        Tensor (*metric)(
            PhotoSaved&, In predicted, In target,
            bool maps, bool valid_padding);

        // Map of normalized masked SSIM windows, with no backward workspace.
        Tensor (*masked_metric_map)(In predicted, In target, In mask);

        void (*error_map)(
            PhotoSaved&, In predicted, In target,
            Out error, bool contrast_structure_only);

        void (*map_to_error)(In map, Out error);

        PhotoWorkspaceBytes (*workspace_bytes)(const PhotoSaved&);
        void (*shrink_to_required)(PhotoSaved&);
        void (*reset)(PhotoSaved&);

        // Null when evaluate writes grad_raw. Otherwise the decoupled paths leave grad_raw empty, and this adds the
        // raw-render gradient of the last evaluate into grad_image after the appearance backward, then releases it;
        // an empty grad_image only releases it.
        void (*add_raw_gradient)(PhotoSaved&, Out grad_image) = nullptr;
        void (*bind_step_scratch)(PhotoSaved&, const StepScratchAllocator&) = nullptr;

        // What evaluate implements. Callers must not set the PhotoParams field of a false flag.
        bool fused_error_map = false;
        bool gpu_denominator = false;
        bool window_validity = false;

        // The loss evaluate returns for the masked paths, without gradients and without touching the state of the
        // last evaluate, for reporting it over part of an image. An invalid `raw` is the plain masked loss.
        void (*masked_value)(PhotoSaved&, In corrected, In raw, In target, In mask, const PhotoParams&, Out loss) = nullptr;
    };

} // namespace lfs::gpu_ops
