/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // The rays of one render: a row-major world-to-camera matrix on the device and the intrinsics of the rendered
    // image, which is width x height pixels.
    struct BackgroundShCamera {
        const float* world_to_camera = nullptr;
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        int width = 0;
        int height = 0;
        int model = 0; // lfs::core::CameraModelType
    };

    // A photometric mask [H, W]: pixels it keeps show the kept background instead of the sky, and the sky learns only
    // from the others. Segment reads the mask value as the kept share; SegmentAndIgnore keeps its keep band.
    struct BackgroundShMask {
        const float* mask_f32 = nullptr;
        const uint8_t* mask_u8 = nullptr;
        const uint8_t* sky_fg_bwd_mask = nullptr; // optional [H, W] UInt8: 0 = verified open sky, != 0 = FG/HOLD
        bool segment_and_ignore = false;
    };

    inline constexpr int kBackgroundShFloorSamples = 64;
    // Lower-hemisphere cap (el < -20 deg) slice inside the 64-point Fibonacci sphere:
    // build_sphere_floor_basis generates z_m = -1 + (2m + 1) / 64 along +up, so m in [0, 21)
    // spans z in [-0.9844, -0.3594] (sin(-21.1 deg)).
    inline constexpr int kBackgroundShLowerCapStart = 0;
    inline constexpr int kBackgroundShLowerCapCount = 21;

    struct BackgroundShAdam {
        float lr_dc = 0.0f;
        float lr_rest = 0.0f;
        float beta1 = 0.0f;
        float beta2 = 0.0f;
        float eps = 0.0f;
        float bias_correction1_rcp = 1.0f;
        float bias_correction2_sqrt_rcp = 1.0f;
        float lambda_anc = 0.0f;
        float lambda_lap = 0.0f;
        float lambda_floor = 0.0f;
        float floor_min = 0.05f;
        float lambda_lower_soft = 0.0f;
        float lower_target = 0.20f;
    };

    struct SkyResidualGrid {
        const float* res_rgb = nullptr; // [height, width, 3] CUDA Float32
        const float* prior_p = nullptr; // optional [prior_el_bins, prior_az_bins] CUDA Float32 (SfM support gate)
        int width = 0;
        int height = 0;
        float el_min = -0.04f;
        int prior_az_bins = 0;
        int prior_el_bins = 0;
        float e1[3] = {1.0f, 0.0f, 0.0f};
        float e2[3] = {0.0f, 0.0f, 1.0f};
        float u[3] = {0.0f, -1.0f, 0.0f};
        float strength = 0.0f; // 0 during warmup, ramps to 1.0
    };

    struct SkyResidualAdam {
        float lr = 0.008f;
        float beta1 = 0.9f;
        float beta2 = 0.999f;
        float eps = 1e-8f;
        float bias_correction1_rcp = 1.0f;
        float bias_correction2_sqrt_rcp = 1.0f;
        float lambda_tv = 1.5e-4f;
        float tv_eps = 2.0e-3f;
        float lambda_l2 = 1.0e-4f;
        float min_hits = 2.0f;
        float unhit_decay = 0.9995f;
        float* confidence = nullptr;
        const float* consensus = nullptr;
        float repeat = 0.f;
        float view_count = 0.f;
        float el_min = -0.04f;
    };

    // out [3, H, W] = max(0.5 + sum_k coeffs[k] Y_k + G(d)*R_sky(d), 0) per channel, coeffs [K, 3] for degree 0..3.
    // With a mask, kept pixels blend in kept_background [3, H, W] by their kept share.
    void launch_background_sh_forward(
        const float* coeffs,
        int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* kept_background,
        float* out,
        cudaStream_t stream = nullptr,
        const SkyResidualGrid* residual = nullptr);

    // Adds dL/d(coeffs) [K, 3] (and optionally dL/d(R_sky) [H, W, 3] + hit weights [H, W]) for a render composited
    // as image = colour + (1 - alpha) * background, from grad_image [3, H, W] = dL/d(image) and alpha [H, W].
    void launch_background_sh_backward(
        const float* coeffs,
        int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* grad_image,
        const float* alpha,
        float* grad_coeffs,
        bool allow_negative_recovery = true,
        cudaStream_t stream = nullptr,
        const SkyResidualGrid* residual = nullptr,
        float* grad_residual = nullptr,
        float* residual_hits = nullptr);

    // One Adam step on state [3, K, 3] (coefficients, first and second moments) from grad [K, 3], which it clears.
    // Adds exact gradients of the convex anchor, Dirichlet l(l+1) smoothness, and 4pi positive-floor hinge regularizers
    // before moment updates. The DC row learns at lr_dc, higher degrees (l >= 1) at lr_rest.
    void launch_background_sh_adam(
        float* state,
        float* grad,
        const float* c_init,
        const float* y_sphere,
        int num_coeffs,
        const BackgroundShAdam& adam,
        cudaStream_t stream = nullptr);

    // One hit-gated Adam + cosine-weighted edge-preserving spherical TV step on residual [3, H, W, 3].
    void launch_background_sh_res_adam(
        float* state,
        float* grad,
        float* hits,
        int width,
        int height,
        const SkyResidualAdam& adam,
        cudaStream_t stream = nullptr);

    // Bakes gated effective residual G(d) * R_sky(d) into out_baked [H, W, 3] for snapshots & shell export.
    void launch_bake_sky_residual(
        const SkyResidualGrid& residual,
        float* out_baked,
        cudaStream_t stream = nullptr);

    struct SfmSkyPriorGrid {
        const float* p_sky = nullptr;   // [el_bins, az_bins] float32 in [0, 1]
        const float* rgb_sky = nullptr; // [el_bins, az_bins, 3] float32 in [0, 1]
        float e1[3] = {1.0f, 0.0f, 0.0f};
        float e2[3] = {0.0f, 0.0f, 1.0f};
        float u[3] = {0.0f, -1.0f, 0.0f};
        int az_bins = 64;
        int el_bins = 32;
    };

    void launch_complete_sphere(const SkyResidualGrid& grid, const float* coefficients, int degree,
                                const float* confidence, float* scratch, float* output, bool bake, cudaStream_t stream);

    inline constexpr int kSupportPatch = 16;

    inline constexpr int kSfmThumbChannels = 4;
    inline constexpr uint8_t kSfmThumbValid = 255; // alpha of texels the source photograph covers; others are 0
    inline constexpr int kMaxSfmThumbCount = 256;

    struct SfmThumbCamera {
        float r[9]; // row-major R_w2c
        float c[3]; // camera center C_world
        float fx, fy, cx, cy;
        int width, height;
        uint32_t rgb_offset; // byte offset into uint8_t HWC RGBA buffer
        uint32_t pad;        // photograph uid + 1; zero means unknown
    };
    static_assert(sizeof(SfmThumbCamera) == 80, "SfmThumbCamera must be 80 bytes");

    struct SfmMultiViewThumbs {
        const SfmThumbCamera* cams = nullptr;
        const uint8_t* rgb = nullptr;
        int count = 0;
    };

    // Optional geometry-aware workspace for launch_sfm_ray_labels. When provided, enables
    // resolution-scaled 2x-frustum depth-buffered support, planar finite-interior detection F,
    // multi-view plane consistency to separate solid walls from open apertures (lattices/arches),
    // self-calibrated per-photo sky gain, and topological open-sky flood O from verified anchors.
    struct SfmSupportGeometry {
        int sup_scale = 1;                 // support cell size = kSupportPatch * sup_scale
        int scols = 0;                     // ceil(cols / sup_scale)
        int srows = 0;                     // ceil(rows / sup_scale)
        int off_x = 0;                     // scols / 2
        int off_y = 0;                     // srows / 2
        float max_finite_depth = 0.f;      // <= 0 disables distance cap for F / overhead support
        uint32_t* sup_count = nullptr;     // [srows_ex * scols_ex]
        uint32_t* sup_zmin_bits = nullptr; // [srows_ex * scols_ex]
        uint32_t* edge_hits = nullptr;     // [2 * scols]: [0..scols) top off-frame, [scols..2*scols) bottom off-frame
        uint8_t* cell_flags = nullptr;     // [srows * scols]: bit0=sup, bit1=overhead, bit2=F, bit3=open_aperture
        float* cell_plane_z = nullptr;     // [srows * scols]: fitted plane depth (>0 where bit2=F)
        float4* patch_dome = nullptr;      // [rows * cols]: (sr, sg, sb, packed p_max / chroma_ok)
        uint32_t* gain_hist = nullptr;     // [128]: [0..63] unclipped dome-matching, [64..127] clipped fallback
        float* photo_gain = nullptr;       // [2]: [0]=k80 (80th pct), [1]=k50 median (>=0.70 when valid, else 0)
        uint16_t* flood_links = nullptr;   // [rows * cols]: 4 bits/dir (L,R,U,D) step in [0..15]
        uint8_t* flood_a = nullptr;        // [rows * cols]
        uint8_t* flood_b = nullptr;        // [rows * cols]
        SfmMultiViewThumbs mv_thumbs{};    // optional compact multi-view thumbnail bank for F verification
    };

    void launch_sfm_ray_labels(const BackgroundShCamera& camera, float3 up,
                               const float* points, int count, bool enclosed, float* scratch,
                               const float* photo, uint8_t* raw, uint8_t* clear,
                               uint8_t* seal, uint8_t* blocked, float* labels, cudaStream_t stream,
                               bool refine = false, const float* sh_coeffs = nullptr, int sh_degree = 0,
                               const SfmSkyPriorGrid* prior = nullptr,
                               const SfmSupportGeometry* geom = nullptr,
                               const uint8_t* valid = nullptr);

    void launch_sfm_ray_gradients(const float* labels, const float* alpha, float* rgb_grad,
                                  float* alpha_grad, float* error, int pixels, float repeat, cudaStream_t stream,
                                  const float* support = nullptr, float carve_weight = 1.0f);

    // Builds 3-state per-pixel SfM foreground/sky masks directly on GPU using the multi-view
    // parallax sky prior + SH3 (+ optional R_sky) radiance + smoothness + mountain-occlusion column scan.
    void launch_build_sfm_sky_masks(
        const float* coeffs,
        int degree,
        const BackgroundShCamera& camera,
        const SfmSkyPriorGrid& prior,
        const float* photo_chw,
        uint8_t* raw_scratch,
        uint8_t* clear_scratch,
        uint8_t* fg_seal_out,
        uint8_t* fg_bwd_out,
        float* seal_depth_out,
        cudaStream_t stream = nullptr,
        const SkyResidualGrid* residual = nullptr,
        const uint8_t* valid = nullptr);

    // Accumulates per-splat multi-view sky/FG visibility votes for sky-floater pruning.
    void launch_accumulate_sky_floater_votes(
        const float* means,
        const float* raw_opacities,
        const uint8_t* zone_flags,
        int zone_flags_n,
        const bool* core_mask,
        int core_mask_n,
        size_t num_splats,
        const BackgroundShCamera& camera,
        const float* seal_depth,
        const uint8_t* fg_bwd,
        const float* rendered_alpha,
        const float* rendered_depth,
        const float* cam_center, // Device pointer to 3 floats (world-space camera center)
        const float cap_center[3],
        float min_cap_radius,
        const float up_axis[3],
        uint32_t* vis_cnt,
        uint32_t* sky_cnt,
        uint32_t* fg_cnt,
        cudaStream_t stream = nullptr);

    // Suppresses splats unanimously observed inside eroded OPEN_SKY whose DC color matches sky/clouds.
    void launch_suppress_sky_floaters(
        const float* means,
        const float* sh0,
        float* raw_opacities,
        const uint32_t* vis_cnt,
        const uint32_t* sky_cnt,
        const uint32_t* fg_cnt,
        size_t num_splats,
        const float* coeffs,
        int degree,
        const SkyResidualGrid* residual,
        const float cap_center[3],
        int min_vis,
        float min_sky_ratio,
        float far_uncond_radius,
        uint32_t* out_killed_count,
        cudaStream_t stream = nullptr);

    // Accumulates occlusion-culled multi-view free-space sky vs verified-surface evidence:
    // - Sky ray (above horizon, eroded OPEN_SKY): counted only when the pre-PPISP 3DGS render
    //   does not beat the unsealed skysphere S(w) by more than 5% RMS (exposure-invariant).
    // - Surface support (above or below horizon): counted only when the splat lies on the
    //   rendered surface (|z - rd| <= 0.25*rd + 0.5) and the post-PPISP render matches the photo.
    // Universal occlusion culling behind nearer opaque surfaces prevents misclassified walls
    // from voting against real geometry behind them.
    void launch_accumulate_sfm_sky_evidence(
        const float* means,
        const float* raw_opacities,
        size_t num_splats,
        const BackgroundShCamera& camera,
        const float* coeffs,
        int degree,
        const SkyResidualGrid* residual,
        const float* raw_render_chw,
        const float* corr_render_chw,
        const float* photo_chw,
        const float* seal_depth,
        const uint8_t* fg_bwd_mask,
        const float* valid_mask,
        const float* rendered_alpha,
        const float* rendered_depth,
        const float* cam_center, // Device pointer to 3 floats (world-space camera center)
        const float up_axis[3],
        uint32_t* vis_cnt,
        uint32_t* sky_cnt,
        uint32_t* fg_cnt,
        cudaStream_t stream = nullptr);

    // Suppresses SfM splats whose multi-view free-space evidence decisively outweighs verified
    // surface support (vis_cnt >= min_vis && sky_cnt >= min_sky_hits && sky_cnt >= min_sky_to_fg_ratio * fg_cnt).
    void launch_suppress_sfm_sky_redundant(
        float* raw_opacities,
        const uint32_t* vis_cnt,
        const uint32_t* sky_cnt,
        const uint32_t* fg_cnt,
        size_t num_splats,
        int min_vis,
        int min_sky_hits,
        int min_sky_to_fg_ratio,
        uint32_t* out_killed_count,
        cudaStream_t stream = nullptr,
        const bool* frozen_mask = nullptr,
        size_t frozen_n = 0);

} // namespace lfs::training::kernels
