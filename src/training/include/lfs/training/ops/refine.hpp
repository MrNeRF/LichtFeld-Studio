/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/types.hpp"

namespace lfs::gpu_ops {

    // SH-rest rows use their own packed-storage path.
    struct RefineInputs {
        In means, rotations, scales, sh0, opacity;
    };

    struct RefineOutputs {
        Out means, rotations, scales, sh0, opacity;
    };

    struct SplitParams {
        // 0: split's scales and opacity. Above 0: conserving_split's scale.
        float conserve_scale = 0.f;
        bool preserve_opacity = false;
        // Optional Bool [N]: parents split along their plane, as flat surfels.
        Tensor surfels;
    };

    struct RefineOps {
        void (*split)(const RefineOutputs& parents, const RefineOutputs& children, In indices);
        void (*fill_slots)(In indices, const RefineInputs& source, const RefineOutputs& destination, Out free_mask);
        void (*counts)(In bool0, In bool1, In float0, In float1, Out counts4);
        void (*normalize_positive_median)(Out values);
        void (*clip_scales)(Out log_scales, In shares, In frozen, float limit);
        void (*oversize_scores)(In error, In shares, In frozen, Out scores, float limit);
        void (*dead_mask)(In opacity, In rotations, Out mask, float minimum_opacity);
        void (*rotation_mask)(In rotations, Out mask);
        void (*conserving_split)(const RefineOutputs& parents, const RefineOutputs& children, In indices, float scale) = nullptr;
        void (*shaped_split)(const RefineOutputs& parents, const RefineOutputs& children, In indices, const SplitParams&) = nullptr;
        // Divides one view's edge scores by their positive median, adds them to score_sum and clears them, for the
        // UInt32 rows `visible` only. frozen is optional.
        void (*normalize_and_accumulate_edge_scores_sparse)(In visible, Out view_scores, Out score_sum, In frozen) = nullptr;
        // The same for every row. Leaves the median on the GPU and does not wait for it.
        void (*normalize_and_accumulate_edge_scores)(Out view_scores, Out score_sum, In frozen) = nullptr;
        // The median normalize_positive_median divides by, 0 when no value is positive. Waits for the GPU.
        float (*select_positive_median)(In values) = nullptr;
        // UInt8 [N]: rows with a value that is not finite, a degenerate rotation, or an opacity or largest scale
        // below the limit.
        void (*hard_invalid_mask)(In means, In log_scales, In rotations, In raw_opacity, Out mask,
                                  float min_raw_opacity, float min_log_scale) = nullptr;
    };

} // namespace lfs::gpu_ops
