/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "components/temporal_motion_state.hpp"
#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/error.hpp"
#include "core/splat_data.hpp"
#include "gsplat/Common.h"
#include "gsplat/TileBatch.h"
#include "optimizer/adam_optimizer.hpp"
#include "optimizer/render_output.hpp"
#include <cstdint>
#include <cuda_runtime.h>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace lfs::training {

    // Render modes for gsplat rasterizer
    enum class GsplatRenderMode {
        RGB = 0,    // RGB only
        D = 1,      // Depth only
        ED = 2,     // Expected depth
        RGB_D = 3,  // RGB + depth
        RGB_ED = 4, // RGB + expected depth
        RGB_D_N = 5 // RGB + accumulated depth + camera-space normals
    };

    // Forward pass context - holds raw pointers needed for backward (arena allocated)
    struct GsplatRasterizeContext {
        std::optional<GsplatTemporalSample> temporal;
        TemporalRasterTensors canonical;
        // Raw pointers to arena-allocated intermediate buffers
        lfs::core::Tensor camera_rays;       // [H,W,3], depth-to-camera-position multiplier
        float* render_colors_ptr = nullptr;  // [C, channels, H, W]
        float* render_alphas_ptr = nullptr;  // [C, 1, H, W]
        int32_t* radii_ptr = nullptr;        // [C, N, 2]
        float* means2d_ptr = nullptr;        // [C, N, 2]
        float* depths_ptr = nullptr;         // [C, N]
        float* colors_ptr = nullptr;         // [C, N, channels]
        float* dirs_ptr = nullptr;           // [C, N, 3]
        int32_t* tile_offsets_ptr = nullptr; // [C, tile_height, tile_width]
        int32_t* last_ids_ptr = nullptr;     // [C, H, W]
        float* compensations_ptr = nullptr;  // [C, N] or nullptr
        float* dilations_ptr = nullptr;      // [C, N] or nullptr
        float* conics_ptr = nullptr;         // [C, N, 3] footprint slabs for batched replay

        // Borrowed from the gsplat TLS VMM intersection cache (do NOT free).
        // Valid from forward through backward on this thread; released by the
        // cache release hook or at thread shutdown.
        int64_t* isect_ids_ptr = nullptr;
        int32_t* flatten_ids_ptr = nullptr;
        int64_t n_isects = 0;
        std::vector<gsplat_lfs::TileBatch> batches;
        int32_t* tiles_per_gauss_ptr = nullptr;
        int32_t n_sort = 0;

        // Saved input tensors (references, not copies)
        lfs::core::Tensor means;               // [N, 3]
        lfs::core::Tensor quats;               // [N, 4]
        lfs::core::Tensor scales;              // [N, 3]
        lfs::core::Tensor opacities;           // [N]
        lfs::core::Tensor sh0;                 // [N, 1, 3]
        lfs::core::Tensor shN;                 // Resident FP32 or q16 SH-rest buffer
        lfs::core::Tensor shN_value_bounds;    // [ceil(N/256)] q16 bounds; empty for FP32
        const float* shN_ptr = nullptr;        // what the SH kernels read (kept alive by shN)
        const float* shN_bounds_ptr = nullptr; // null for FP32 (kept alive by shN_value_bounds)
        lfs::core::Tensor bg_color;            // [3] or [C, 3]

        // Camera pointers (kept alive by K_tensor)
        const float* viewmat_ptr = nullptr;      // [C, 4, 4]
        const float* cam_position_ptr = nullptr; // [3], world; owned by the camera
        const float* K_ptr = nullptr;            // [C, 3, 3]
        lfs::core::Tensor K_tensor;              // Keeps K_ptr alive

        // Distortion coefficients
        const float* radial_ptr = nullptr;
        const float* tangential_ptr = nullptr;
        const float* thin_prism_ptr = nullptr;
        lfs::core::Tensor radial_cuda;
        lfs::core::Tensor tangential_cuda;
        lfs::core::Tensor thin_prism_cuda;
        // Cached camera-space rays the forward used; null when it computed its own. Keeps them
        // alive for the backward and PopScores even if the cache evicts them meanwhile.
        std::shared_ptr<const gsplat_lfs::CameraRayOctEntry> camera_rays_oct_ref;

        // Dimensions
        uint32_t N = 0;
        uint32_t K_sh = 0;
        uint32_t channels = 0;
        uint32_t tile_width = 0;
        uint32_t tile_height = 0;

        // Settings
        uint32_t sh_degree = 0;
        uint32_t sh_layout_degree = 0;
        uint32_t image_width = 0;
        uint32_t image_height = 0;
        uint32_t tile_size = 0;
        float eps2d = 0.0f;
        float near_plane = 0.0f;
        float far_plane = 0.0f;
        float radius_clip = 0.0f;
        float scaling_modifier = 1.0f;
        bool calc_compensations = false;
        bool surface_depth = false;
        GsplatRenderMode render_mode = GsplatRenderMode::RGB;
        CameraModelType camera_model = PINHOLE;

        // Memory arena frame ID (for releasing arena memory in backward)
        uint64_t frame_id = 0;
        // Stream the forward chained the arena frame on; release/backward match.
        cudaStream_t stream = nullptr;
        // Adaptive macro-bin tuner correlation token (0 = not tracked).
        uint64_t tuner_token = 0;
        uint32_t tuner_requested_tile_size = 0;
        bool tuner_exact_sort_capacity = false;

        // Tile-based training (0 = full image)
        int render_tile_x_offset = 0;
        int render_tile_y_offset = 0;
        int render_tile_width = 0;
        int render_tile_height = 0;

        // Background image for per-pixel blending (optional, empty = use bg_color)
        lfs::core::Tensor bg_image;
    };

    // Accumulates FP64 removal energy into aligned CUDA UInt8 [N, sizeof(double)] storage.
    // The caller zeros these bytes once; each call adds a view without clearing them.
    lfs::Status gsplat_accumulate_pop_scores(const GsplatRasterizeContext& ctx, lfs::core::Tensor& scores);

    // Exposes dead forward sort scratch (committed TLS VMM key & inactive value buffers,
    // with frame-arena overflow fallback) as a bump allocator for the loss phase between
    // forward and backward, matching fast_lfs::rasterization::begin_loss_phase. Calling
    // again rewinds the scratch cursors so photometric_loss_ can reuse space freed by
    // intermediate loss workspaces.
    std::function<char*(size_t)> gsplat_begin_loss_phase(const GsplatRasterizeContext& ctx);
    [[nodiscard]] size_t gsplat_loss_phase_available_bytes(const GsplatRasterizeContext& ctx) noexcept;

    // Forward pass with optional tiling (tile_width/height=0 = full image)
    // mip_filter: optimization.mip_filter, the smaller dilation plus opacity compensation
    // bg_image is optional - if provided, uses per-pixel background blending instead of solid color
    // render_width/render_height: optional coarse-resolution override (0 = camera full size;
    // scales intrinsics proportionally without mutating viewpoint_camera).
    std::expected<std::pair<RenderOutput, GsplatRasterizeContext>, std::string> gsplat_rasterize_forward(
        lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        int tile_x_offset = 0,
        int tile_y_offset = 0,
        int tile_width = 0,
        int tile_height = 0,
        float scaling_modifier = 1.0f,
        bool mip_filter = false,
        GsplatRenderMode render_mode = GsplatRenderMode::RGB,
        bool use_gut = false,
        const lfs::core::Tensor& bg_image = {},
        const GsplatTemporalSample* temporal = nullptr,
        bool surface_depth = false,
        int render_width = 0,
        int render_height = 0);

    // The SH-rest optimizer step an armed 3DGUT backward leaves to its caller, so that the backward itself never
    // writes the model. The color gradients stay in this thread's workspace and the pose stays the camera's: take
    // the step on the same thread, before its next gsplat backward, and before anything moves, adds or removes
    // splats, changes the active SH degree or changes the camera.
    struct GsplatPendingShNStep {
        const float* color_grad = nullptr; // [N, channels] dL/dcolor, RGB first
        uint32_t channels = 0;
        lfs::core::Tensor means;        // [N, 3] positions the colors were evaluated at
        const float* viewmat = nullptr; // row-major world-to-camera
        cudaStream_t stream = nullptr;

        // Writes the model's SH-rest and its moments: the caller holds the lock the optimizer step needs.
        void take(AdamOptimizer& optimizer) const {
            optimizer.step_shN_from_color_grad(color_grad, channels, means.ptr<float>(), viewmat, stream);
        }
    };

    // Explicit backward pass - computes gradients and accumulates into optimizer.
    // After AdamOptimizer::arm_fused_shN_step it writes no SH-rest gradient if the optimizer can step from the color
    // gradients, and returns that step instead. The caller must take it before AdamOptimizer::step of the iteration.
    // discard_shN_grad: no optimizer step follows, so the SH-rest gradient is neither allocated nor written.
    std::optional<GsplatPendingShNStep> gsplat_rasterize_backward(
        const GsplatRasterizeContext& ctx,
        const lfs::core::Tensor& grad_image,
        const lfs::core::Tensor& grad_alpha,
        lfs::core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const lfs::core::Tensor& pixel_error_map = {},
        const lfs::core::Tensor& edge_weight_map = {},
        lfs::core::Tensor edge_score_out = {},
        const lfs::core::Tensor& grad_depth = {},
        const lfs::core::Tensor& grad_normal = {},
        float flatten_weight = 0.f,
        TemporalRasterTensors* temporal_gradient_scratch = nullptr,
        bool value_only_geometry_grad = false,
        bool discard_shN_grad = false);

    // Release per-thread renderer caches before the owning CUDA stream is torn down.
    bool release_gsplat_rasterizer_thread_local_caches() noexcept;

    // Query or reset the thread-local adaptive macro-bin tuner (diagnostics / tests).
    struct GsplatMacroBinTunerStats {
        uint32_t active_bin = 16u;
        uint64_t completed_steps = 0;
        uint64_t completed_probes = 0;
        uint64_t rollbacks = 0;
        uint64_t pair_trims = 0;
        int32_t last_n_sort = 0;
        bool probe_active = false;
    };
    uint32_t gsplat_active_macro_bin_size() noexcept;
    GsplatMacroBinTunerStats gsplat_macro_bin_tuner_stats() noexcept;
    void gsplat_reset_macro_bin_tuner() noexcept;

    // Convenience wrapper for inference (no backward needed)
    inline RenderOutput gsplat_rasterize(
        lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        float scaling_modifier = 1.0f,
        bool mip_filter = false,
        GsplatRenderMode render_mode = GsplatRenderMode::RGB,
        bool use_gut = false,
        const lfs::core::Tensor& bg_image = {},
        bool surface_depth = false) {
        auto result = gsplat_rasterize_forward(
            viewpoint_camera, gaussian_model, bg_color, 0, 0, 0, 0,
            scaling_modifier, mip_filter, render_mode, use_gut, bg_image, nullptr, surface_depth);
        if (!result) {
            throw std::runtime_error(result.error());
        }
        // Isect/flatten ids are owned by the TLS VMM cache, not this context.
        // Stream-ordered arena end_frame keeps the frame chain intact (a
        // streamless end_frame would force a device sync on the calling — often
        // UI — thread every inference render).
        const cudaStream_t stream = result->second.stream;
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        arena.end_frame(result->second.frame_id, stream);
        return result->first;
    }

    // Inference-only rasterization does not mutate the camera; this overload avoids
    // forcing callers with const camera handles to cast away constness at the call site.
    inline RenderOutput gsplat_rasterize(
        const lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        float scaling_modifier = 1.0f,
        bool mip_filter = false,
        GsplatRenderMode render_mode = GsplatRenderMode::RGB,
        bool use_gut = false,
        const lfs::core::Tensor& bg_image = {}) {
        return gsplat_rasterize(
            const_cast<lfs::core::Camera&>(viewpoint_camera),
            gaussian_model,
            bg_color,
            scaling_modifier,
            mip_filter,
            render_mode,
            use_gut,
            bg_image);
    }

} // namespace lfs::training
