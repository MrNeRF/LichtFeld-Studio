/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/types.hpp"

#include <span>

namespace lfs::gpu_ops {

    enum class JointLayout { Rows,
                             SwizzledSH };

    struct AdamHyper {
        float beta1 = 0.9f;
        float beta2 = 0.999f;
        float eps = 1e-15f;
    };

    // Invalid bindings are absent.
    struct AdamMasks {
        In frozen, crop_damping, screen_share;
        Tensor mean_step_scales, mean_step_far;
    };

    struct AdamModifiers {
        float frozen_lr_scale = 0.f;
        float cropbox_lr_scale = 1.f;
        float screen_share_limit = 0.f;
        float screen_share_penalty = 0.f;
        float mean_step_median_extent = 0.f;
    };

    // One contiguous [primitives, attributes] parameter with its packed joint
    // moments and per-block bounds.
    struct JointStep {
        Out parameter, packed, bounds;
        In gradient;
        int primitives = 0;
        int attributes = 0;
        int bits = 0;
        float lr = 0.f;
        float bc1_rcp = 1.f;
        float bc2_sqrt_rcp = 1.f;
        bool apply_screen_share = false;
        bool apply_mean_step = false;
    };

    // value_bits is 0 for float32 values and 16 for half or block-quantized
    // values; block-quantized values bind value_bounds.
    struct ShStepParams {
        int primitives = 0;
        int layout_slots = 0;
        int active_bases = 0;
        int value_bits = 0;
        int value_cells = 0;
        float step_size = 0.f;
        float bc2_sqrt_rcp = 1.f;
    };

    // attributes_or_slots counts cells per row for Rows and float4 slots per
    // primitive for SwizzledSH.
    struct JointCodecParams {
        JointLayout layout = JointLayout::Rows;
        int primitives = 0;
        int attributes_or_slots = 0;
        int bits = 0;
    };

    // Color gradients an SH-rest step expands itself instead of reading a dense SH-rest gradient.
    struct ShColorGradient {
        Tensor color_gradient; // Float32 [N, channels >= 3], RGB first
        Tensor means;          // Float32 [N, 3], the positions the colors were evaluated at
        Tensor view;           // Float32 [4, 4], row-major world to camera
    };

    struct AdamOps {

        // One update over every present step. A step whose parameter binding is
        // invalid is absent.
        void (*step_batch)(
            std::span<const JointStep>, const AdamMasks&,
            const AdamHyper&, const AdamModifiers&);

        void (*step_sh)(
            Out parameter, Out packed, Out bounds, Out value_bounds, In gradient,
            const AdamMasks&, const AdamHyper&, const AdamModifiers&,
            const ShStepParams&);

        // Encodes zero moments at int64 indices. Block bounds may widen.
        void (*encode_zero)(
            Out packed, Out bounds, In indices, const JointCodecParams&);

        // step_batch and step_sh clear the gradients they read, so the caller need not.
        bool clears_gradients = false;

        // The backend implements every function below. While this is false they are null and callers take the
        // dense path.
        bool lazy = false;

        // step_batch for sh0 and rotation, which share one LazyRows. Only rows with a gradient are caught up
        // and stepped, and their gradients are cleared.
        void (*step_lazy)(
            const JointStep& sh0, const JointStep& rotation, const LazyRows&,
            const AdamMasks&, const AdamHyper&, const AdamModifiers&) = nullptr;

        // Catches every row up to current_step. Gradients are not read and block bounds are not changed.
        void (*settle)(
            const JointStep& sh0, const JointStep& rotation, const LazyRows&,
            const AdamMasks&, const AdamHyper&, const AdamModifiers&) = nullptr;

        // step_sh with lazy rows. A valid LazyRows::last_step skips rows without a gradient, an invalid one is
        // a dense step. A non-null ShColorGradient replaces `gradient`, which may then be invalid. Otherwise the
        // active slots of `gradient` are cleared.
        void (*step_sh_lazy)(
            Out parameter, Out packed, Out bounds, Out value_bounds, In gradient,
            const ShColorGradient*, const LazyRows&, const AdamMasks&, const AdamHyper&,
            const AdamModifiers&, const ShStepParams&) = nullptr;

        void (*settle_sh)(
            Out parameter, Out packed, Out bounds, Out value_bounds, const LazyRows&,
            const AdamMasks&, const AdamHyper&, const AdamModifiers&, const ShStepParams&) = nullptr;

        // Shrinks the block bounds of the SH-rest moments to the values they hold and re-encodes. With lazy rows
        // callers run it every 128 steps, so that a single spike does not cost precision for good.
        void (*tighten_sh_bounds)(Out packed, Out bounds, int primitives, int layout_slots) = nullptr;
    };

} // namespace lfs::gpu_ops
