/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"
#include "lfs/training/ops/types.hpp"

#include <array>
#include <optional>

namespace lfs::gpu_ops {

    // The rays of one render of image.w x image.h pixels.
    struct SkyCamera {
        Tensor view; // Float32 [4, 4], row-major world to camera
        Intrinsics intrinsics;
        HW image;
        core::CameraModelType model = core::CameraModelType::PINHOLE;
        // Calibrated lenses only: the packed coefficients of FastNativeLens and the limit of its rays. With
        // native_lens_domain that is the FastGS lens limit, otherwise the 3DGUT fold clamped to gut_max_angle.
        std::array<float, 12> distortion{};
        int num_distortion = 0;
        float radial_limit = 0.f;
        double gut_max_angle = 0.0;
        bool calibrated = false;
        bool native_lens_domain = false;
    };

    struct SkyMask {
        Tensor mask;          // optional Float32 or UInt8 [H, W]
        Tensor backward_mask; // optional UInt8 [H, W]: 0 open sky, anything else takes no sky gradient
        bool segment_and_ignore = false;
        std::optional<std::array<float, 3>> kept_color; // behind the kept pixels, instead of kept_background
    };

    // Azimuth is measured from e1 towards e2, elevation towards up.
    struct SkyFrame {
        std::array<float, 3> e1{1.f, 0.f, 0.f};
        std::array<float, 3> e2{0.f, 0.f, 1.f};
        std::array<float, 3> up{0.f, -1.f, 0.f};
    };

    // Directional sky evidence from the photos' parallax.
    struct SkyPrior {
        Tensor probability; // Float32 [elevations, azimuths]
        Tensor color;       // Float32 [elevations, azimuths, 3]
        SkyFrame frame;
    };

    // Directional color on top of the spherical harmonics. Null where a function takes a pointer to it: none.
    struct SkyResidual {
        Tensor color;       // Float32 [H, W, 3]
        Tensor probability; // optional SkyPrior::probability that gates it
        SkyFrame frame;
        float min_elevation = -0.04f;
        float strength = 0.f; // 0 during warmup, up to 1
    };

    struct SkyAdam {
        float lr_dc = 0.f, lr_rest = 0.f;
        float beta1 = 0.f, beta2 = 0.f, eps = 0.f;
        float bc1_rcp = 1.f, bc2_sqrt_rcp = 1.f;
        float anchor_weight = 0.f;
        float laplacian_weight = 0.f;
        float floor_weight = 0.f, floor_minimum = 0.05f;
        float lower_weight = 0.f, lower_target = 0.2f;
    };

    struct SkyResidualAdam {
        float lr = 0.008f;
        float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
        float bc1_rcp = 1.f, bc2_sqrt_rcp = 1.f;
        float tv_weight = 1.5e-4f, tv_eps = 2e-3f;
        float l2_weight = 1e-4f;
        float min_hits = 2.f;
        float unhit_decay = 0.9995f;
        float min_elevation = -0.04f;
        Tensor confidence, consensus; // optional; confidence is updated
        float repeat = 0.f;
        float view_count = 0.f;
    };

    // Fixed landmarks and what is known about the sky, for sfm_ray_labels.
    struct SfmSkyScene {
        Tensor points; // Float32 [M, 3]
        std::array<float, 3> up{0.f, -1.f, 0.f};
        bool enclosed = false;
        bool refine = false;
        float max_finite_depth = 0.f; // 0: no limit
        Tensor coefficients;          // optional Float32 [K, 3]
        int degree = 0;
        const SkyPrior* prior = nullptr;
        // Optional thumbnails of other photos: Int32 [count, 20], one 80-byte camera each (row-major rotation,
        // center, fx, fy, cx, cy, width, height, byte offset into thumbnails, photo id + 1), and UInt8 RGBA
        // whose alpha is 255 where the photo covers the texel.
        Tensor thumbnail_cameras, thumbnails;
    };

    // Per-splat votes of the views so far, Int32 [N].
    struct SkyVoteCounts {
        Out visible, sky, foreground;
    };
    struct SkyVoteCountsIn {
        In visible, sky, foreground;
    };

    // One view of the model, for the votes. Maps are [H, W] of the camera's image.
    struct SkyView {
        SkyCamera camera;
        Tensor camera_center; // Float32 [3], world
        Tensor alpha, depth;  // Float32, rendered
        Tensor seal_depth;    // Float32, the labels of the sfm functions
        Tensor backward_mask; // UInt8, SkyMask::backward_mask
    };

    // coefficients are Float32 [K, 3] with K = (degree + 1)^2. Photos are CHW, Float32 or UInt8.
    struct BackgroundOps {
        // Holds scratch for the sfm functions and cached camera rays.
        State (*create)() = nullptr;

        // image [3, H, W] = max(0.5 + spherical harmonics + residual, 0). Pixels the mask keeps blend in
        // kept_background [3, H, W], which is optional.
        void (*render)(BackendState&, In coefficients, int degree, const SkyCamera&, const SkyMask&,
                       In kept_background, const SkyResidual*, Out image) = nullptr;

        // Adds the gradients of a render composited as color + (1 - alpha) * sky. The residual outputs are bound
        // together with the residual.
        void (*backward)(BackendState&, In coefficients, int degree, const SkyCamera&, const SkyMask&,
                         In grad_image, In alpha, const SkyResidual*, Out grad_coefficients,
                         Out grad_residual, Out residual_hits, bool allow_negative_recovery) = nullptr;

        // state is [3, K, 3]: values and both moments. Clears the gradient. sphere_basis is Float32 [64, K].
        void (*step)(Out state, Out gradient, In initial, In sphere_basis, const SkyAdam&) = nullptr;
        // state is [3, H, W, 3]. Clears the gradient and the hits.
        void (*step_residual)(Out state, Out gradient, Out hits, const SkyResidualAdam&) = nullptr;

        // The gated residual color as [H, W, 3].
        void (*bake_residual)(const SkyResidual&, Out baked) = nullptr;
        // Fills directions no photo showed from their neighbors.
        void (*complete_sphere)(const SkyResidual&, In coefficients, int degree, In confidence,
                                Out scratch, Out output, bool bake) = nullptr;

        // Which pixels are sky: seal and backward_mask are UInt8 [H, W], labels Float32 [H, W] with -1 surface of
        // unknown depth, -2 open sky, -1.25 and -0.25 the surface and the gap side of a mixed edge, 0 none. valid
        // is an optional UInt8 [H, W]. The first uses landmarks and needs an uncalibrated pinhole, the second only
        // the prior.
        void (*sfm_ray_labels)(BackendState&, const SkyCamera&, const SfmSkyScene&, In photo, In valid,
                               Out seal, Out backward_mask, Out labels) = nullptr;
        void (*sfm_sky_masks)(BackendState&, const SkyCamera&, In coefficients, int degree, const SkyPrior&,
                              const SkyResidual*, In photo, In valid,
                              Out seal, Out backward_mask, Out labels) = nullptr;
        // Adds the coverage loss of the labels to the raster gradients. error and support are optional.
        void (*sfm_ray_gradients)(In labels, In alpha, Out grad_image, Out grad_alpha, Out error,
                                  float repeat, In support, float carve_weight) = nullptr;

        // Votes for removing splats that float in front of the sky. zone_flags and core_mask are optional.
        void (*vote_floaters)(BackendState&, const SkyView&, In means, In raw_opacity, In zone_flags,
                              In core_mask, std::array<float, 3> capture_center, float min_capture_radius,
                              std::array<float, 3> up, const SkyVoteCounts&) = nullptr;
        // Both suppress functions write the number of splats they turned off to killed, UInt32 [1] on the GPU.
        void (*suppress_floaters)(In means, In sh0, Out raw_opacity, const SkyVoteCountsIn&,
                                  In coefficients, int degree, const SkyResidual*,
                                  std::array<float, 3> capture_center, int min_visible, float min_sky_ratio,
                                  float far_radius, Out killed) = nullptr;

        // The same from the photos: raw_render is the render before the appearance model and corrected_render
        // after it. valid is an optional Float32 [H, W].
        void (*vote_sfm_sky)(BackendState&, const SkyView&, In means, In raw_opacity,
                             In coefficients, int degree, const SkyResidual*, In raw_render,
                             In corrected_render, In photo, In valid, std::array<float, 3> up,
                             const SkyVoteCounts&) = nullptr;
        void (*suppress_sfm_sky)(Out raw_opacity, const SkyVoteCountsIn&, int min_visible, int min_sky,
                                 int min_sky_to_foreground, In frozen, Out killed) = nullptr;
    };

} // namespace lfs::gpu_ops
