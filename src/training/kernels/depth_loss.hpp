/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <vector>

namespace lfs::core {
    class Camera;
}

namespace lfs::training::kernels {

    // Host bridge for CUDA translation units compiled without std::expected.
    [[nodiscard]] core::NativeLens resolve_depth_lens(const core::Camera& camera);

    enum class DepthPriorType : int {
        Auto = 0,
        Disparity = 1,
        Depth = 2,
    };

    // Final/diagnostic slots at the front of the partials buffer.
    namespace depth_loss_slots {
        constexpr int kValid = 0;
        constexpr int kModel = 1; // 0 = disparity-space anchor, 1 = depth-space anchor
        constexpr int kScale = 2;
        constexpr int kShift = 3;
        constexpr int kFloor = 4;
        constexpr int kInvNorm = 5;
        constexpr int kSumAlpha = 6;
        constexpr int kCount = 7;
        constexpr int kMeanExpectedDepth = 8;
        constexpr int kSigmaP = 9;
        constexpr int kMeanP = 10;
        constexpr int kMeanD = 11;
        constexpr int kSigmaFloor = 12;
        constexpr int kSlotCount = 14;
    } // namespace depth_loss_slots

    // Softening floor for depth inversion, as a fraction of the weighted mean
    // expected depth. Bounds the leverage of near-camera floaters in both the
    // alignment fit and the gradients.
    constexpr float kDepthLossFloorFraction = 0.05f;
    constexpr float kDepthLossMinAlpha = 1.0e-3f;
    // Geman-McClure influence peaks at |r| ~ 1.15*sigma and decays beyond; bounded influence replaces validity gates.
    constexpr float kDepthLossResidualScale = 2.0f;
    // Minimum sigma bounds preventing flat-render gradient collapse (P1).
    constexpr float kDepthLossTargetSigmaFraction = 0.5f;
    constexpr float kDepthLossMinRelSigma = 0.02f;
    constexpr float kDepthLossMetricSigmaAbs = 0.05f;
    constexpr float kDepthLossMetricSigmaRel = 0.01f;
    constexpr int kDepthAnchorMinSamples = 256;
    // Minimum guaranteed-visible per-camera SfM observations for a direct 2-DoF affine anchor fit
    // without falling back to unverified full-cloud projection.
    constexpr int kDepthAnchorMinObservedSamples = 16;
    // Ridge term on the prior variance in the affine fits. Near the 8-bit
    // quantization noise floor the slope shrinks toward zero.
    constexpr float kDepthLossTargetVarRidge = 1.5e-5f;
    // Below this prior variance the prior is considered flat and is rejected for
    // anchored supervision. A constant target has no geometry signal.
    constexpr float kDepthLossFlatPriorVar = 4.0f * kDepthLossTargetVarRidge;
    struct DepthAnchorCandidate {
        bool valid = false;
        float scale = 0.0f;
        float shift = 0.0f;
        float corr = 0.0f;
        int samples = 0;
    };

    // Per-camera alignment of the depth prior against sparse anchor points
    // (COLMAP / init point cloud), fitted once at startup. Keeps the target
    // depth absolute and multi-view consistent instead of chasing the render.
    struct DepthAnchor {
        bool valid = false;
        int model = 0; // 0 = disparity-space fit, 1 = depth-space fit
        float scale = 0.0f;
        float shift = 0.0f;
        float floor = 0.0f;
        float corr = 0.0f;
        int samples = 0;
        DepthAnchorCandidate disparity;
        DepthAnchorCandidate depth;
        // Trainer-only flag (not serialized in anchor sidecar JSON): when true,
        // uses a physically calibrated metric inverse-depth sigma floor instead of
        // the relative SSI dispersion floor.
        bool metric = false;
    };

    // Projects sparse points into the camera, samples the prior, and fits both
    // affine models (prior -> inverse depth, prior -> depth) with one trimmed
    // refit. Synchronizes the stream; startup use only.
    // aabb_lo/aabb_hi: world-space bounds gating the anchor points (robust
    // scene bbox); pass -inf/+inf to disable.
    [[nodiscard]] DepthAnchor fit_depth_anchor(
        const float* points_xyz, // [N,3] CUDA
        size_t num_points,
        const float* w2c, // [16] CUDA row-major world-to-camera
        float fx,
        float fy,
        float cx,
        float cy,
        const float* prior, // [H,W] CUDA
        int width,
        int height,
        float near_plane,
        const float aabb_lo[3],
        const float aabb_hi[3],
        cudaStream_t stream = nullptr);

    // GPU half of fit_depth_anchor: projects the anchor cloud into the prior and
    // returns the raw (prior value, camera-space depth) sample pairs. Empty when
    // too few samples land in view. Synchronizes the stream; startup use only.
    struct DepthCameraProjection {
        int model = 0; // CameraModelType: pinhole=0, fisheye=2, equi=3, thin-prism=4
        float radial[6] = {};
        float tangential[2] = {};
        float thin_prism[4] = {};
        bool pinhole_ray_distance = false;
        core::NativeLens native{};
    };

    struct DepthAnchorCollectOptions {
        bool visibility = false;
        int min_samples = kDepthAnchorMinSamples;
    };

    [[nodiscard]] std::vector<float2> collect_depth_anchor_samples(
        const float* points_xyz, // [N,3] CUDA
        size_t num_points,
        const float* w2c, // [16] CUDA row-major world-to-camera
        float fx,
        float fy,
        float cx,
        float cy,
        const float* prior, // [H,W] CUDA
        int width,
        int height,
        float near_plane,
        const float aabb_lo[3],
        const float aabb_hi[3],
        cudaStream_t stream = nullptr,
        const DepthCameraProjection& projection = {},
        DepthAnchorCollectOptions options = {});

    // CPU half of fit_depth_anchor: robust affine fits over collected samples.
    // Pure host work — safe to run across a worker thread pool.
    [[nodiscard]] DepthAnchor fit_depth_anchor_from_samples(const std::vector<float2>& pairs,
                                                            std::size_t min_samples = 256);

    [[nodiscard]] size_t depth_loss_partial_count(size_t num_pixels);

    struct DepthRayGrid {
        float fx, fy, cx, cy;

        __host__ __device__ float ray_length(const int x, const int y) const {
            const float nx = (static_cast<float>(x) + 0.5f - cx) / fx;
            const float ny = (static_cast<float>(y) + 0.5f - cy) / fy;
            return sqrtf(nx * nx + ny * ny + 1.0f);
        }
    };

    // Scale-and-shift-invariant depth supervision on alpha-normalized expected
    // depth in inverse-depth space using a fixed per-camera anchor alignment.
    // The loss is alpha-weighted Geman-McClure plus a gradient-alignment term.
    // Emits gradients w.r.t. both the accumulated depth map and the alpha map.
    // anchor: fixed per-camera alignment; invalid or null anchors disable the
    // loss for the image.
    // prior_quantization_step: quantization step of the prior in target units
    // (1/255 for 8-bit priors, 1/65535 for 16-bit, 0 for float). Residuals and
    // gradient-alignment differences inside the quantizer's half-step corridor
    // carry no loss and no gradient; without this, sign gradients drag smooth
    // surfaces onto the prior's staircase (terracing on coarse 8-bit priors).
    void launch_depth_loss(
        const float* rendered_depth_accum,
        const float* rendered_alpha_accum,
        const float* target_depth,
        float* grad_depth,
        float* grad_alpha,
        float* loss_out,
        float* partial_sums,
        int width,
        int height,
        float weight,
        float gradient_term_weight,
        float prior_quantization_step = 0.0f,
        const DepthAnchor* anchor = nullptr,
        cudaStream_t stream = nullptr,
        const float* pixel_weight = nullptr,
        const DepthRayGrid* ray_grid = nullptr,
        const float* confidence = nullptr,
        bool wrap_horizontal = false);

    struct MetricDepthLossOptions {
        float deadband_m = 0.02f;
        float sigma_abs_m = 0.02f;
        float sigma_rel = 0.015f;
        float mono_sigma_abs_m = 0.05f;
        float mono_sigma_rel = 0.05f;
        float mono_confidence_threshold = 0.99f;
        float huber_k = 1.345f;
        float outlier_taper_start = 0.0f; // Optional C1 cosine redescending taper start (in sigma units; <= huber_k disables -> pure Huber)
        float outlier_taper_end = 0.0f;   // Optional C1 cosine redescending taper end where gradient reaches 0
        float gradient_term_weight = 0.0f;
        float grad_jump_rel = 0.05f;
        bool wrap_horizontal = false;
        const std::uint8_t* mono_source_mask = nullptr;
    };

    // Physically calibrated metric Huber depth supervision in linear depth (meters)
    // with per-pixel noise scale sigma(Z) = sigma_abs + sigma_rel * Z and deadband.
    // Reuses depth_loss_partial_count(num_pixels) for `partial_sums`.
    void launch_metric_depth_loss(
        const float* rendered_depth_accum,
        const float* rendered_alpha_accum,
        const float* target_depth,
        float* grad_depth,
        float* grad_alpha,
        float* loss_out,
        float* partial_sums,
        int width,
        int height,
        float weight,
        const MetricDepthLossOptions& options = {},
        cudaStream_t stream = nullptr,
        const float* pixel_weight = nullptr,
        const DepthRayGrid* ray_grid = nullptr,
        const float* confidence = nullptr);

} // namespace lfs::training::kernels
