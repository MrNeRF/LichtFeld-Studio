/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "background_sh_math.hpp"
#include "camera_ray_cache.hpp"
#include "parent_projection.cuh"

#include <cfloat>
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
        // Calibration of a native fisheye or thin-prism fisheye: the packed lens coefficients and the angle below
        // which its rasterizer sees rays. Under GUT that is the physical fold clamped to GUT's max_angle, and pixels
        // also pass GUT's own inverse for exact parity; under FastGS it is the native lens limit, and nothing more.
        // Under FastGS a pinhole with an OpenCV lens is calibrated too: the NativeLens coefficients and its radius
        // limit of (x / z, y / z).
        float distortion[12]{};
        int num_distortion = 0;
        float radial_limit = 0.0f;
        float gut_max_angle = 0.0f;
        bool calibrated = false;
        bool native_lens_domain = false;
        const uint32_t* ray_lut = nullptr;
        int ray_stride = 0;
    };

    // Whether the intrinsics give finite rays. Models that divide by the focal lengths need them positive and finite.
    __host__ __device__ inline bool finite_intrinsics(const BackgroundShCamera& camera) {
        if (camera.model == background_sh::kModelOrtho || camera.model == background_sh::kModelEquirectangular)
            return true;
        return camera.fx > 0.0f && camera.fx <= FLT_MAX && camera.fy > 0.0f && camera.fy <= FLT_MAX &&
               fabsf(camera.cx) <= FLT_MAX && fabsf(camera.cy) <= FLT_MAX;
    }

    __host__ __device__ inline core::UndistortParams calibrated_lens(const BackgroundShCamera& camera) {
        core::UndistortParams lens{};
        lens.src_fx = camera.fx;
        lens.src_fy = camera.fy;
        lens.src_cx = camera.cx;
        lens.src_cy = camera.cy;
        lens.src_width = camera.width;
        lens.src_height = camera.height;
        lens.model_type = static_cast<core::CameraModelType>(camera.model);
        lens.num_distortion = camera.num_distortion;
        for (int i = 0; i < 12; ++i)
            lens.distortion[i] = camera.distortion[i];
        return lens;
    }

    // Exact mirror of image_point_to_camera_ray's validity in gsplat Cameras.cuh (OpenCVFisheyeCameraModel and
    // ThinPrismFisheyeCameraModel) so BackgroundSH never accepts a pixel center that GUT rejects (including nonzero
    // thin-prism terms and k4 fallback behavior). Change both together.
    __host__ __device__ inline bool gut_fisheye_unproject_valid(const BackgroundShCamera& camera, const int px,
                                                                const int py) {
        const float max_angle = camera.gut_max_angle;
        if (!(max_angle > 0.0f) || !(camera.fx > 0.0f) || !(camera.fy > 0.0f) ||
            camera.width <= 0 || camera.height <= 0)
            return false;
        const float k1 = camera.distortion[0];
        const float k2 = camera.distortion[1];
        const float k3 = camera.distortion[2];
        const float k4 = camera.distortion[3];
        const auto eval_odd = [&](const float x) {
            const float x2 = x * x;
            return x * (1.0f + x2 * (k1 + x2 * (k2 + x2 * (k3 + x2 * k4))));
        };
        const auto eval_even_deriv = [&](const float x) {
            const float x2 = x * x;
            return 1.0f + x2 * (3.0f * k1 + x2 * (5.0f * k2 + x2 * (7.0f * k3 + x2 * (9.0f * k4))));
        };
        const bool is_prism = camera.model == background_sh::kModelThinPrismFisheye;
        float max_norm_dist = 0.0f;
        if (is_prism) {
            const float nx = 0.5f * static_cast<float>(camera.width) / camera.fx;
            const float ny = 0.5f * static_cast<float>(camera.height) / camera.fy;
            max_norm_dist = nx > ny ? nx : ny;
        } else {
            max_norm_dist = eval_odd(max_angle);
        }
        if (!(max_norm_dist > 0.0f) || !(max_norm_dist <= FLT_MAX))
            return false;
        const float approx_slope = max_angle / max_norm_dist;
        const auto invert_radial = [&](const float y, bool& converged) {
            float x = approx_slope * y;
            converged = false;
            for (int j = 0; j < 20; ++j) {
                const float dfdx = eval_even_deriv(x);
                const float dx = (eval_odd(x) - y) / dfdx;
                x -= dx;
                if (fabsf(dx) < 1e-6f) {
                    converged = true;
                    break;
                }
            }
            return x;
        };

        const float u = (static_cast<float>(px) + 0.5f - camera.cx) / camera.fx;
        const float v = (static_cast<float>(py) + 0.5f - camera.cy) / camera.fy;
        if (!is_prism) {
            bool converged = false;
            const float theta = invert_radial(hypotf(u, v), converged);
            return converged && theta >= 0.0f && theta < max_angle;
        }
        const float p1 = camera.distortion[4];
        const float p2 = camera.distortion[5];
        const float sx1 = camera.distortion[6];
        const float sy1 = camera.distortion[8];
        float rx = u;
        float ry = v;
        float tx = 0.0f;
        float ty = 0.0f;
        for (int i = 0; i <= 5; ++i) {
            if (i > 0) {
                const float r2 = tx * tx + ty * ty;
                const float px_t = 2.0f * p1 * tx * ty + p2 * (r2 + 2.0f * tx * tx) + sx1 * r2;
                const float py_t = p1 * (r2 + 2.0f * ty * ty) + 2.0f * p2 * tx * ty + sy1 * r2;
                rx = u - px_t;
                ry = v - py_t;
            }
            const float thetad = hypotf(rx, ry);
            bool converged = false;
            const float theta = invert_radial(thetad, converged);
            if (!converged || theta < 0.0f || theta >= max_angle)
                return false;
            if (thetad >= 1e-6f) {
                const float scale = theta / thetad;
                tx = rx * scale;
                ty = ry * scale;
            } else {
                tx = 0.0f;
                ty = 0.0f;
            }
        }
        return true;
    }

    // Camera-axis direction through the centre of pixel (px, py) and whether the lens sees it. A calibrated lens
    // inverts itself and rejects pixels off its unfolded branch or past its limit, which still get the ideal ray, so
    // renders stay finite; every other camera keeps the ideal ray of camera_ray. Degenerate intrinsics give the axis.
    __host__ __device__ inline bool calibrated_camera_ray(const BackgroundShCamera& camera, const int px, const int py,
                                                          float dir[3]) {
        if (camera.ray_lut) {
            float3 ray;
            const int stride = camera.ray_stride ? camera.ray_stride : camera.width;
            if (decode_oct_ray(camera.ray_lut[static_cast<size_t>(py) * stride + px], ray)) {
                dir[0] = ray.x;
                dir[1] = ray.y;
                dir[2] = ray.z;
                return true;
            }
            // The sky forward also shades invalid pixels with the ideal fallback direction.
            background_sh::camera_ray<float>(camera.model, px, py, camera.width, camera.height, camera.fx, camera.fy,
                                             camera.cx, camera.cy, dir);
            return false;
        }
        if (!finite_intrinsics(camera)) {
            dir[0] = 0.0f;
            dir[1] = 0.0f;
            dir[2] = 1.0f;
            return false;
        }
        background_sh::camera_ray<float>(camera.model, px, py, camera.width, camera.height, camera.fx, camera.fy,
                                         camera.cx, camera.cy, dir);
        if (!camera.calibrated)
            return true;
        float3 d;
        if (!(camera.radial_limit > 0.0f) ||
            (!camera.native_lens_domain && !gut_fisheye_unproject_valid(camera, px, py)) ||
            !parent::unproject(calibrated_lens(camera), static_cast<float>(px) + 0.5f, static_cast<float>(py) + 0.5f,
                               camera.radial_limit, d))
            return false;
        dir[0] = d.x;
        dir[1] = d.y;
        dir[2] = d.z;
        return true;
    }

    // Continuous pixel position (pixel centres at +0.5) and depth of a camera-space point, the inverse of
    // calibrated_camera_ray. A pinhole needs finite positive z and gives z as depth; a calibrated one also rejects
    // points past its radial limit or on a fold of its lens. A calibrated fisheye gives the ray distance and accepts
    // points behind its optical plane, which lenses beyond 180 degrees see, but rejects the rear axis, directions
    // past its limit and directions with a degenerate Jacobian.
    __host__ __device__ inline bool project_camera_point(const BackgroundShCamera& camera, const float3 p,
                                                         float2& pixel, float& depth) {
        if (!finite_intrinsics(camera))
            return false;
        if (camera.calibrated && camera.model == background_sh::kModelPinhole) {
            depth = p.z;
            if (!(p.z > 0.0f && p.z <= FLT_MAX))
                return false;
            const float a = p.x / p.z, b = p.y / p.z;
            float x, y, xx, xy, yy;
            if (!(a * a + b * b < camera.radial_limit * camera.radial_limit) ||
                !core::detail::opencv_lens(camera.distortion, a, b, x, y, xx, xy, yy))
                return false;
            pixel = {camera.fx * x + camera.cx, camera.fy * y + camera.cy};
        } else if (camera.calibrated) {
            depth = sqrtf(p.x * p.x + p.y * p.y + p.z * p.z);
            if (!(depth > 0.0f && depth <= FLT_MAX))
                return false;
            const float3 d{p.x / depth, p.y / depth, p.z / depth};
            const auto lens = calibrated_lens(camera);
            if (!(parent::density(lens, d, camera.radial_limit) > 0.0f))
                return false;
            float x, y;
            core::detail::project_fisheye_ray(d.x, d.y, d.z, lens.model_type, lens.distortion, lens.num_distortion, x, y);
            pixel = {camera.fx * x + camera.cx, camera.fy * y + camera.cy};
        } else {
            depth = p.z;
            if (camera.model != background_sh::kModelPinhole || !(p.z > 0.0f && p.z <= FLT_MAX))
                return false;
            const float inv_z = 1.0f / p.z;
            pixel = {camera.fx * p.x * inv_z + camera.cx, camera.fy * p.y * inv_z + camera.cy};
        }
        return fabsf(pixel.x) <= FLT_MAX && fabsf(pixel.y) <= FLT_MAX;
    }

    // A photometric mask [H, W]: pixels it keeps show the kept background instead of the sky, and the sky learns only
    // from the others. Segment reads the mask value as the kept share; SegmentAndIgnore keeps its keep band.
    struct BackgroundShMask {
        const float* mask_f32 = nullptr;
        const uint8_t* mask_u8 = nullptr;
        const uint8_t* sky_fg_bwd_mask = nullptr; // optional [H, W] UInt8: 0 = verified open sky, != 0 = FG/HOLD
        bool segment_and_ignore = false;
        bool has_kept_solid = false;
        float kept_solid[3]{};
    };

    // Non-owning contiguous RGB view. Byte samples use the same rounding as the float conversion.
    struct PhotoCHW {
        const float* f32 = nullptr;
        const uint8_t* u8 = nullptr;

        PhotoCHW(const float* p = nullptr) : f32(p) {}
        PhotoCHW(const void* p, bool bytes)
            : f32(bytes ? nullptr : static_cast<const float*>(p)), u8(bytes ? static_cast<const uint8_t*>(p) : nullptr) {}

        __host__ __device__ explicit operator bool() const { return f32 || u8; }
        __host__ __device__ float operator[](size_t i) const {
            return u8 ? static_cast<float>(u8[i]) * (1.f / 255.f) : f32[i];
        }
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
        uint8_t* cell_flags = nullptr;     // [srows * scols]: bit0=sup, bit1=overhead, bit2=F, bit3=open_aperture, bit4=landscape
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
                               PhotoCHW photo, uint8_t* raw, uint8_t* clear,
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
        PhotoCHW photo_chw,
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
        PhotoCHW photo_chw,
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
