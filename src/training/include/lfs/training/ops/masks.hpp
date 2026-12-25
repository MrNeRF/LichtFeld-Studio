/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"
#include "core/tensor_image.hpp"
#include "lfs/training/ops/domain_types.hpp"
#include "lfs/training/ops/types.hpp"
#include <array>

namespace lfs::training::kernels {
    /// SegmentAndIgnore band bounds for Float32 masks in [0,1].
    /// Midpoints between adjacent eight-bit levels preserve their classification
    /// despite floating-point error in the normalization by 255.
    inline constexpr float kMaskKeepMin = 250.5f / 255.0f;
    inline constexpr float kMaskSegmentMin = 127.5f / 255.0f;
} // namespace lfs::training::kernels

namespace lfs::gpu_ops {
    struct MeshMaskCamera {
        std::array<float, 12> world_to_camera{
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f};
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        int width = 0;
        int height = 0;
    };

    struct MaskOps {
        core::Tensor (*point_coverage)(In means, const MeshMaskCamera&, int radius, const core::UndistortParams*) = nullptr;
        void (*photometric_weight)(In mask, In roi, Out weight, MaskPhotoMode);
        void (*opacity_penalty)(In alpha, In mask, In roi, Out grad_alpha,
                                Out reduction_temp, Out loss, MaskOpacityMode, float power, float scale);
        void (*alpha_consistency)(In alpha, In mask, In roi, Out grad_alpha,
                                  Out reduction_temp, Out loss, float weight);
        core::Tensor (*mesh_coverage)(In vertices, In indices, const MeshMaskCamera&,
                                      In samples, const core::UndistortParams*, float z_near) = nullptr;

        // Entries below are null where a backend does not have them.

        // Zeroes values [H, W] wherever photometric_weight gives the mask no weight.
        void (*zero_unweighted)(Out values, In mask, MaskPhotoMode) = nullptr;
        // Writes weight [H, W] with every pixel zeroed that has a masked-out one (ignored for SegmentAndIgnore) within
        // radius pixels in a square around it. Image borders do not count as masked out. temp holds H * W floats;
        // out must not alias weight.
        void (*erode_ignore_halo)(In weight, In mask, Out temp, Out out, int radius, MaskPhotoMode) = nullptr;
        // Writes base_weight (optional; Float32, UInt8 or Bool [H, W]) times a smooth weight that fades out where the
        // [3, H, W] image (Float32 or UInt8) is clipped to black.
        void (*censored_clipping_weight)(In base_weight, In image, Out weight) = nullptr;
        // Adds the gradient of the one-sided hinge max(0, corrected - image) on those pixels to grad_corrected
        // and writes the weighted loss.
        void (*censored_clipping_hinge)(In corrected, In image, In base_weight, Out grad_corrected,
                                        Out reduction_temp, Out loss, float weight) = nullptr;
        // Alpha gradient that closes see-through pixels whose image matches the solid background. Adds to
        // grad_alpha, or overwrites it when accumulate is false. support is an optional Float32 weight.
        void (*solid_color_transmittance_penalty)(In image, In alpha, In support, Out grad_alpha,
                                                  std::array<float, 3> background, float weight, bool accumulate) = nullptr;
        // point_coverage for a camera FastGS renders through its calibrated lens. close fills gaps of that many
        // pixels between neighbouring points.
        core::Tensor (*native_point_coverage)(In means, const MeshMaskCamera&, int radius, int close,
                                              const core::NativeLens&) = nullptr;
    };
} // namespace lfs::gpu_ops
