/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <array>
#include <cstdint>
#include <iosfwd>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace lfs::core {
    class Camera;
    struct SkyboxSHSnapshot;
} // namespace lfs::core

namespace lfs::training::kernels {
    struct BackgroundShCamera;
    struct SkyResidualGrid;
} // namespace lfs::training::kernels

namespace lfs::training {

    struct FastRasterizeContext;

    // The rays a background is seen along: the camera's intrinsics, and the calibration of a lens it renders through
    // in GUT's (gut_lens_domain) or FastGS's lens domain. Shared by the skysphere and the equirectangular background.
    [[nodiscard]] kernels::BackgroundShCamera background_ray_camera(const lfs::core::Camera& camera, bool gut_lens_domain);
    // The same view at another resolution. Lens limits are angles or normalized radii, so they stay.
    void scale_background_ray_camera(kernels::BackgroundShCamera& view, int width, int height);

    struct BackgroundSHConfig {
        float lr_dc = 0.005f;
        float lr_rest = 0.0015f;
        float beta1 = 0.9f;
        float beta2 = 0.999f;
        float eps = 1e-8f;
        // Convex regularizers folded into the Adam step: anchor to c_init, spherical Laplacian,
        // 64-sample 4pi positivity floor, and soft lower-cap neutral anchor.
        float lambda_anc = 1.0e-4f;
        float lambda_lap = 2.0e-5f;
        float lambda_floor = 5.0e-3f;
        float floor_min = 0.05f;
        float lambda_lower_soft = 0.0f;
        float lower_target = 0.20f;
    };

    struct BackgroundSHMask {
        lfs::core::Tensor mask;            // [H, W] or [1, H, W]: Float32 in [0, 1] or UInt8
        lfs::core::Tensor sky_fg_bwd_mask; // optional [H, W] UInt8: 0 = verified open sky, != 0 = FG/HOLD (backward only)
        bool segment_and_ignore = false;
        // Optional active aperture circle {cx_norm, cy_norm, r_norm_min_side} for forward-only
        // dead-corner skipping: pixels strictly outside write finite zeros without SH3 / RS evaluation.
        std::optional<std::array<float, 3>> skip_outside_circle;
    };

    // Source-mask pixels whose kept value (after `invert`) is below `ignored_below` are ignored by training and
    // never count as sky or foreground evidence. Zero loads no mask.
    // Optional per-camera_id circular optical aperture overrides: {cx_norm, cy_norm, r_norm_min_side}.
    struct SourceMaskPolicy {
        float ignored_below = 0.0f;
        bool invert = false;
        bool use_alpha = false;
        std::unordered_map<int, std::array<float, 3>> aperture_circles;
    };

    // Per-splat multi-view sky-floater evidence of the open vote window, spent at refinement.
    struct SkyVotes {
        lfs::core::Tensor vis; // [N] CUDA Int32
        lfs::core::Tensor sky; // [N] CUDA Int32
        lfs::core::Tensor fg;  // [N] CUDA Int32
        int views = 0;
        int render_factor = 1; // Resolution that produced this window.
    };

    struct ParallaxThumbnailFace {
        std::array<double, 9> rotation_w2c{};
        std::array<double, 3> cam_center{};
        std::array<float, 9> source_from_face{1.0f, 0.0f, 0.0f,
                                              0.0f, 1.0f, 0.0f,
                                              0.0f, 0.0f, 1.0f};
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        int width = 0;
        int height = 0;
    };

    struct ParallaxViewInput {
        std::array<double, 9> rotation_w2c{};
        std::array<double, 3> cam_center{};
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        int model = 0; // lfs::core::CameraModelType
        bool has_distortion = false;
        int width = 0;
        int height = 0;
        std::vector<float> rgb_hwc; // [height * width * 3] float32 in [0, 1]
        std::vector<uint8_t> valid; // [height * width]: 0 where training ignores the pixel; empty when all count
        std::array<float, 12> distortion{};
        int num_distortion = 0;
        float fisheye_radial_limit = 0.0f;
        // The view renders through the lens FastGS resolved: distortion and fisheye_radial_limit are its packed
        // calibration and domain_limit, an angle for a fisheye and a radius of (x / z, y / z) for a distorted
        // pinhole, and its pixels take calibrated rays even without coefficients.
        bool native_lens_domain = false;
        bool has_rolling_shutter = false;
        // True when a rolling-shutter view has verified sub-pixel motion at 96x96 thumbnail scale
        // so midpoint-pose multiview aperture verification stays geometrically valid.
        bool rs_thumbnail_safe = false;
        int photograph_uid = -1;
        std::vector<ParallaxThumbnailFace> thumbnail_faces;
    };

    struct ParallaxFitSummary {
        int views_used = 0;
        int stage1_bins = 0;
        int stage2_bins = 0;
        float stage1_sky_fraction = 0.0f;
        float stage2_sky_fraction = 0.0f;
        bool closed_scene = true;
        bool narrow_sky = false;
    };

    struct SfmSeedRejection {
        size_t unresolved = 0;
        size_t sky = 0;
    };

    // Real spherical-harmonics skybox up to degree 3 (16 RGB coefficients) fitted with Adam.
    class BackgroundSH {
    public:
        static constexpr int kMaxDegree = 3;

        struct DecodedRecord {
            int degree = kMaxDegree;
            std::int64_t step = 0;
            lfs::core::Tensor values_cpu; // [3, K, 3] CPU Float32 contiguous
            lfs::core::Tensor c_init_cpu; // [K, 3] CPU Float32 contiguous
            std::array<float, 3> up_axis{0.0f, -1.0f, 0.0f};
            // Optional directional sky residual map & parallax sky prior fields.
            std::int64_t res_step = 0;
            std::int64_t res_warmup_start = 0;
            std::int64_t res_warmup_ramp = 0;
            int res_width = 0;
            int res_height = 0;
            float res_el_min = -0.04f;
            bool res_use_prior_gate = false;
            std::array<float, 3> res_e1{1.0f, 0.0f, 0.0f};
            std::array<float, 3> res_e2{0.0f, 0.0f, 1.0f};
            std::array<float, 3> res_u{0.0f, -1.0f, 0.0f};
            lfs::core::Tensor confidence_cpu;
            lfs::core::Tensor res_state_cpu;     // optional [3, H, W, 3] CPU Float32
            lfs::core::Tensor res_baked_cpu;     // optional [H, W, 3] CPU Float32 (for fast snapshot load)
            lfs::core::Tensor sky_prior_p_cpu;   // optional [el_bins, az_bins] CPU Float32
            lfs::core::Tensor sky_prior_rgb_cpu; // optional [el_bins, az_bins, 3] CPU Float32
        };

        struct State {
            int degree = kMaxDegree;
            std::int64_t step = 0;
            lfs::core::Tensor values;   // [3, K, 3] CUDA: coeffs, exp_avg, exp_avg_sq
            lfs::core::Tensor grad;     // [K, 3] CUDA
            lfs::core::Tensor c_init;   // [K, 3] CUDA warm-start anchor
            lfs::core::Tensor y_sphere; // [64, K] CUDA uniform 4pi Fibonacci SH basis
            std::array<float, 3> up_axis{0.0f, -1.0f, 0.0f};
            bool closed_black = false;
            std::int64_t res_step = 0;
            std::int64_t res_warmup_start = 0;
            std::int64_t res_warmup_ramp = 0;
            int res_width = 0;
            int res_height = 0;
            float res_el_min = -0.04f;
            bool res_use_prior_gate = false;
            std::array<float, 3> res_e1{1.0f, 0.0f, 0.0f};
            std::array<float, 3> res_e2{0.0f, 0.0f, 1.0f};
            std::array<float, 3> res_u{0.0f, -1.0f, 0.0f};
            lfs::core::Tensor confidence;
            lfs::core::Tensor res_state; // optional [3, H, W, 3] CUDA
            lfs::core::Tensor sky_prior_p;
            lfs::core::Tensor sky_prior_rgb;
            std::vector<float> sky_prior_p_cpu;
            std::vector<float> sky_prior_rgb_cpu;
            SkyVotes sky_votes;
        };

        explicit BackgroundSH(int degree = kMaxDegree, BackgroundSHConfig config = {});

        ParallaxFitSummary fit_parallax_prior(
            const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
            bool retain_mv_thumbs = true,
            const SourceMaskPolicy& masks = {});
        ParallaxFitSummary fit_parallax_prior_from_views(
            const std::vector<ParallaxViewInput>& views,
            bool retain_mv_thumbs = true);

        void render(const lfs::core::Camera& camera, lfs::core::Tensor& out,
                    const BackgroundSHMask* mask = nullptr,
                    const lfs::core::Tensor& kept_background = {},
                    std::optional<std::array<float, 3>> kept_solid_rgb = std::nullopt,
                    int render_width = 0, int render_height = 0) const;

        void backward(const lfs::core::Camera& camera, const lfs::core::Tensor& grad_image,
                      const lfs::core::Tensor& alpha, const BackgroundSHMask* mask = nullptr,
                      const lfs::core::Tensor* direct_target = nullptr,
                      const float* direct_exposure_ev = nullptr,
                      const lfs::core::Tensor* direct_valid_mask = nullptr);

        void step();
        void zero_grad();
        void reset();
        // Calibrated fisheyes see the lens domain of the rasterizer that renders them: GUT's own inverse domain, the
        // default, or under FastGS the native lens domain of resolve_fastgs_lens. Under FastGS a distorted pinhole is
        // calibrated too; GUT keeps its ideal rays.
        void set_gut_lens_domain(const bool gut) noexcept { gut_lens_domain_ = gut; }
        // Initializes an active, learnable uniform SH prior above the black-lock threshold
        // (used when the user explicitly requests a skybox on a scene with weak/undetected sky).
        void initialize_neutral_learnable(const std::array<float, 3>& rgb = {0.5f, 0.5f, 0.5f});

        [[nodiscard]] int degree() const noexcept { return degree_; }
        [[nodiscard]] int num_coeffs() const noexcept { return (degree_ + 1) * (degree_ + 1); }
        [[nodiscard]] std::int64_t step_count() const noexcept { return step_; }
        [[nodiscard]] const BackgroundSHConfig& config() const noexcept { return config_; }
        [[nodiscard]] const lfs::core::Tensor& values() const noexcept { return values_; }
        [[nodiscard]] const lfs::core::Tensor& grad() const noexcept { return grad_; }
        [[nodiscard]] const lfs::core::Tensor& c_init() const noexcept { return c_init_; }
        [[nodiscard]] const lfs::core::Tensor& y_sphere() const noexcept { return y_sphere_; }
        [[nodiscard]] const std::array<float, 3>& up_axis() const noexcept { return up_axis_; }
        [[nodiscard]] bool is_closed_black() const noexcept { return closed_black_; }
        [[nodiscard]] bool has_sky_prior() const noexcept {
            return !closed_black_ && sky_prior_p_.is_valid() && sky_prior_rgb_.is_valid();
        }
        [[nodiscard]] bool has_residual_map() const noexcept {
            return res_enabled_ && !closed_black_ && res_state_.is_valid() && res_width_ > 0 && res_height_ > 0;
        }
        [[nodiscard]] float residual_strength() const noexcept;

        // Enables the directional infinity sky residual map on top of SH3.
        void enable_residual_map(bool use_prior_gate, int width = 1024, int height = 256,
                                 std::int64_t warmup_start_step = 2000, std::int64_t warmup_ramp_steps = 1000);

        // Bakes gated residual G(d) * R_sky(d) into `snapshot` when active.
        void bake_residual_to_snapshot(lfs::core::SkyboxSHSnapshot& snapshot) const;

        // Suppresses far sky/cloud-triangulated COLMAP init points (sets raw_opacity = -10) using
        // the parallax sky prior while keeping distant mountains, spires, and foreground untouched.
        [[nodiscard]] size_t filter_sfm_sky_init_points(
            const lfs::core::Tensor& means,
            const lfs::core::Tensor& sh0,
            lfs::core::Tensor& raw_opacities,
            std::span<const std::array<float, 3>> centers,
            float capture_radius) const;

        // Returns true if a distant 3D point (e.g. visual Zone-B landmark) sits in parallax-verified sky
        // with sky/cloud color so it should be excluded from foreground support.
        [[nodiscard]] bool is_sky_prior_point(
            const float pos[3],
            const float rgb[3],
            const std::array<float, 3>& origin,
            float min_dist,
            bool require_prior_agreement = false) const;

        void set_sfm_support(const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                             const lfs::core::Tensor& means,
                             size_t refinement_horizon = 0);
        // Refreshes the bootstrap horizon after a live schedule edit so uninterrupted
        // training and checkpoint resume compute identical refinement_weight().
        void update_sfm_refinement_horizon(size_t refinement_horizon) noexcept;
        // Removes landmarks whose raw opacity was suppressed (e.g. isolated sky seeds) so they never
        // contribute false support or distort planar finite-surface enclosure.
        void prune_sfm_support_by_opacity(
            const lfs::core::Tensor& opacity_raw,
            const std::vector<std::shared_ptr<lfs::core::Camera>>* cameras = nullptr);
        // Rejects isolated (mean kNN spacing above `unresolved_radius`) and sky-triangulated seeds on a neutral
        // copy (0 kept, -10 rejected) and prunes the support with it, so a fresh start and a resume rebuild the
        // same support whatever the model logits are. A fresh start passes its logits to receive the rejections, and
        // leaves the support alone when its seeds are a sample of the landmarks the support was built from.
        SfmSeedRejection reject_sfm_seeds(const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                                          const lfs::core::Tensor& means,
                                          const lfs::core::Tensor& sh0,
                                          std::span<const std::array<float, 3>> centers,
                                          float unresolved_radius,
                                          lfs::core::Tensor* model_opacity = nullptr,
                                          bool prune_support = true);
        void build_multiview_thumbs(const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
                                    const SourceMaskPolicy& masks = {});
        void clear_multiview_thumbs() noexcept {
            mv_thumb_cams_ = {};
            mv_thumb_rgb_ = {};
            mv_thumb_count_ = 0;
        }
        // Bootstrap from visibility before refining occupancy. Small split scenes
        // wait one pass over all faces; large split scenes whose face count exceeds
        // half the refinement horizon cap bootstrap at min(photographs, horizon / 2)
        // so sealing and sky carving still engage before refinement ends.
        [[nodiscard]] float refinement_weight() const noexcept {
            const size_t bootstrap = sfm_bootstrap_steps_ ? sfm_bootstrap_steps_ : sfm_view_count_;
            if (!confidence_.is_valid() || !bootstrap || step_ <= 0)
                return 0.f;
            const float passes = static_cast<float>(step_) / static_cast<float>(bootstrap);
            return passes > 1.f ? 1.f - 1.f / passes : 0.f;
        }
        [[nodiscard]] bool has_sfm_support() const noexcept { return sfm_points_.is_valid(); }
        [[nodiscard]] bool is_sfm_enclosed() const noexcept { return sfm_enclosed_; }

        // Label finite, ambiguous and clear rays through the unified geometric SfM sky
        // pipeline across all pinhole and calibrated lens models.
        bool build_sfm_sky_masks(const lfs::core::Camera& camera,
                                 const lfs::core::Tensor& photo_chw,
                                 lfs::core::Tensor& fg_seal_out,
                                 lfs::core::Tensor& fg_bwd_out,
                                 lfs::core::Tensor& seal_depth_out,
                                 const lfs::core::Tensor& validity = {}) const;

        // Accumulates per-splat multi-view sky/FG visibility votes for sky-floater pruning.
        void accumulate_sky_floater_votes(
            const lfs::core::Tensor& means,
            const lfs::core::Tensor& raw_opacities,
            const lfs::core::Tensor& zone_flags,
            const lfs::core::Tensor& core_mask,
            const lfs::core::Camera& camera,
            const lfs::core::Tensor& seal_depth,
            const lfs::core::Tensor& fg_bwd,
            const lfs::core::Tensor& rendered_alpha,
            const lfs::core::Tensor& rendered_depth,
            const std::array<float, 3>& cap_center,
            float min_cap_radius,
            lfs::core::Tensor& vis_cnt,
            lfs::core::Tensor& sky_cnt,
            lfs::core::Tensor& fg_cnt) const;

        // Suppresses splats unanimously observed inside eroded OPEN_SKY whose color matches the sky model.
        [[nodiscard]] size_t suppress_sky_floaters(
            const lfs::core::Tensor& means,
            const lfs::core::Tensor& sh0,
            lfs::core::Tensor& raw_opacities,
            const lfs::core::Tensor& vis_cnt,
            const lfs::core::Tensor& sky_cnt,
            const lfs::core::Tensor& fg_cnt,
            const std::array<float, 3>& cap_center,
            int min_vis = 3,
            float min_sky_ratio = 0.85f,
            float far_uncond_radius = 0.0f) const;

        // Accumulates occlusion-culled multi-view free-space sky vs verified physical surface evidence.
        // Returns false and abstains without mutating counters if rendered alpha/depth or inputs are invalid.
        [[nodiscard]] bool accumulate_sfm_sky_evidence(
            const lfs::core::Tensor& means,
            const lfs::core::Tensor& raw_opacities,
            const lfs::core::Camera& camera,
            const lfs::core::Tensor& raw_render_chw,
            const lfs::core::Tensor& corr_render_chw,
            const lfs::core::Tensor& photo_chw,
            const lfs::core::Tensor& seal_depth,
            const lfs::core::Tensor& valid_mask,
            const lfs::core::Tensor& rendered_alpha,
            const lfs::core::Tensor& rendered_depth,
            lfs::core::Tensor& vis_cnt,
            lfs::core::Tensor& sky_cnt,
            lfs::core::Tensor& fg_cnt,
            const lfs::core::Tensor& fg_bwd_mask = {},
            const lfs::core::Tensor& corrected_sky = {},
            const FastRasterizeContext* render = nullptr,
            const lfs::core::Tensor& log_scales = {},
            const lfs::core::Tensor& rotations = {}) const;

        // Suppresses SfM splats whose multi-view free-space evidence decisively outweighs verified surface support.
        [[nodiscard]] size_t suppress_sfm_sky_redundant(
            lfs::core::Tensor& raw_opacities,
            const lfs::core::Tensor& vis_cnt,
            const lfs::core::Tensor& sky_cnt,
            const lfs::core::Tensor& fg_cnt,
            int min_vis = 4,
            int min_sky_hits = 3,
            int min_sky_to_fg_ratio = 3,
            const lfs::core::Tensor& frozen_mask = {}) const;

        [[nodiscard]] std::vector<float> coefficient_values() const;
        void set_coefficient_values(const std::vector<float>& coefficients);
        void set_prior_anchor(const std::vector<float>& c_init, const std::array<float, 3>& up_axis);

        [[nodiscard]] SkyVotes& sky_votes() noexcept { return sky_votes_; }
        [[nodiscard]] const SkyVotes& sky_votes() const noexcept { return sky_votes_; }
        // Votes depend on the projected footprint. Start a new window on scale transitions.
        void set_render_factor(int factor) noexcept {
            if (factor != sky_votes_.render_factor) {
                sky_votes_.views = 0;
                sky_votes_.render_factor = factor;
            }
        }
        SkyVotes& prepare_sky_votes(size_t splat_count);
        // The open vote window has its own checkpoint block, so builds without it still read the sky.
        void serialize_sky_votes(std::ostream& os) const;
        [[nodiscard]] static SkyVotes deserialize_sky_votes(std::istream& is, size_t splat_count);

        void serialize(std::ostream& os) const;
        [[nodiscard]] static DecodedRecord deserialize_record(std::istream& is);
        [[nodiscard]] static State state_from_record(DecodedRecord&& record);
        [[nodiscard]] static State deserialize(std::istream& is);
        void adopt(State&& state) noexcept;

    private:
        friend struct BackgroundSHTestAccess;
        // Fold angle of each distinct native fisheye k1..k4. Keyed by the values, so an entry cannot go stale when a
        // camera's coefficient tensors change in place.
        mutable std::mutex lens_fold_mutex_;
        mutable std::map<std::array<float, 4>, float> lens_folds_;
        bool gut_lens_domain_ = true;
        [[nodiscard]] kernels::BackgroundShCamera sky_camera(const lfs::core::Camera& camera) const;
        [[nodiscard]] std::vector<ParallaxViewInput> decode_parallax_views(
            const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
            const SourceMaskPolicy& masks = {}) const;
        void populate_multiview_thumbs(const std::vector<ParallaxViewInput>& views);
        [[nodiscard]] bool residual_domain_complete(bool use_prior_gate, int width, int height) const noexcept;
        void allocate_residual_domain(bool use_prior_gate, int width, int height);
        int degree_ = kMaxDegree;
        std::int64_t step_ = 0;
        BackgroundSHConfig config_{};
        lfs::core::Tensor values_;
        lfs::core::Tensor grad_;
        lfs::core::Tensor c_init_;
        lfs::core::Tensor y_sphere_;
        lfs::core::Tensor sky_prior_p_;
        lfs::core::Tensor sky_prior_rgb_;
        std::vector<float> sky_prior_p_cpu_;
        std::vector<float> sky_prior_rgb_cpu_;
        SkyVotes sky_votes_;
        // Immutable SfM evidence, independent of the opacity and position optimizer.
        size_t sfm_view_count_ = 0;
        size_t sfm_photo_count_ = 0;
        size_t sfm_bootstrap_steps_ = 0;
        size_t sfm_refinement_horizon_ = 0;
        lfs::core::Tensor sfm_points_;
        float sfm_capture_radius_ = 0.0f;
        bool sfm_enclosed_ = false;
        mutable lfs::core::Tensor sfm_patch_scratch_;
        mutable lfs::core::Tensor sfm_geom_u32_;
        mutable lfs::core::Tensor sfm_geom_u8_;
        mutable lfs::core::Tensor sfm_geom_plane_z_;
        mutable lfs::core::Tensor sfm_geom_dome_;
        mutable lfs::core::Tensor sfm_geom_gain_;
        lfs::core::Tensor mv_thumb_cams_;
        lfs::core::Tensor mv_thumb_rgb_;
        int mv_thumb_count_ = 0;
        mutable lfs::core::Tensor sfm_raw_scratch_;
        mutable lfs::core::Tensor sfm_clear_scratch_;
        std::array<float, 3> sky_frame_e1_{1.0f, 0.0f, 0.0f};
        std::array<float, 3> sky_frame_e2_{0.0f, 0.0f, 1.0f};
        std::array<float, 3> sky_frame_u_{0.0f, -1.0f, 0.0f};
        std::array<float, 3> up_axis_{0.0f, -1.0f, 0.0f};
        bool closed_black_ = false;
        // High-resolution directional sky residual map (optional).
        bool res_enabled_ = false;
        bool res_use_prior_gate_ = false;
        int res_width_ = 0;
        int res_height_ = 0;
        float res_el_min_ = -0.04f;
        std::int64_t res_step_ = 0;
        std::int64_t res_warmup_start_ = 2000;
        std::int64_t res_warmup_ramp_ = 1000;
        lfs::core::Tensor res_state_; // [3, H, W, 3] CUDA: params, exp_avg, exp_avg_sq
        lfs::core::Tensor res_grad_;  // [H, W, 3] CUDA
        lfs::core::Tensor res_hits_;  // [H, W] CUDA
        // Independent observation weight, not optimizer state. Keep the
        // interpolated radiance separate from the trainable control values.
        lfs::core::Tensor confidence_;
        mutable lfs::core::Tensor completion_scratch_;
        lfs::core::Tensor completed_residual_;
        lfs::core::Tensor render_residual_;
        mutable lfs::core::Tensor res_baked_scratch_;
        void complete_sphere();
        void refresh_render_residual();
        [[nodiscard]] kernels::SkyResidualGrid residual_grid(cudaStream_t stream) const;
        [[nodiscard]] const lfs::core::Tensor& render_residual() const {
            return render_residual_.is_valid()
                       ? render_residual_
                       : (completed_residual_.is_valid() ? completed_residual_ : res_state_);
        }
    };

    // Computes the conservative forward-only skybox skip circle {cx_norm, cy_norm, r_norm_min_side}
    // from a certified fisheye aperture guard, accounting for optional calibration warp reach,
    // per-slot loaded checkpoint displacement (in render pixels), and neighborhood margin (e.g.
    // +9 px for nearest-neighbor mask rounding + unmasked 11x11 SSIM densification windows).
    // Returns std::nullopt when inputs are invalid/non-finite or when the expanded circle reaches
    // every image corner.
    [[nodiscard]] std::optional<std::array<float, 3>> compute_fisheye_skybox_skip_circle(
        const std::array<float, 3>& guard_circle,
        int render_width,
        int render_height,
        bool calibration_active,
        float solver_reach_frac,
        float loaded_displacement_px,
        float safety_margin_px = 9.0f) noexcept;

} // namespace lfs::training
