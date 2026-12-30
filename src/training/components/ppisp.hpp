/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/tensor.hpp"
#include "lfs/kernels/ppisp.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <expected>
#include <functional>
#include <istream>
#include <optional>
#include <ostream>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::core {
    class Camera;
} // namespace lfs::core

namespace lfs::training {

    /// User-controllable overrides for PPISP rendering (matches paper Section 4 / Supplementary D)
    struct PPISPRenderOverrides {
        // Exposure (Section 4.1)
        float exposure_offset = 0.0f; // EV stops

        // Vignetting (Section 4.2)
        bool vignette_enabled = true;
        float vignette_strength = 1.0f;

        // Color Correction (Section 4.3) - 4 chromaticity control points
        // RGB primary offsets (Δc_R, Δc_G, Δc_B)
        float color_blue_x = 0.0f;
        float color_blue_y = 0.0f;
        float color_red_x = 0.0f;
        float color_red_y = 0.0f;
        float color_green_x = 0.0f;
        float color_green_y = 0.0f;
        // White/neutral point offset (Δc_W) - exposed as temperature/tint
        float wb_temperature = 0.0f;
        float wb_tint = 0.0f;

        // CRF (Section 4.4) - piecewise power curve
        float gamma_multiplier = 1.0f; // Overall gamma
        float gamma_red = 0.0f;        // Per-channel gamma offsets
        float gamma_green = 0.0f;
        float gamma_blue = 0.0f;
        float crf_toe = 0.0f;      // Shadow compression (τ adjustment)
        float crf_shoulder = 0.0f; // Highlight roll-off (η adjustment)
    };

    struct PPISPConfig {
        double lr = 2e-3;
        double beta1 = 0.9;
        double beta2 = 0.999;
        double eps = 1e-15;
        int warmup_steps = 500;
        double warmup_start_factor = 0.01;
        double final_lr_factor = 0.01;

        // Regularization weights (matching Python PPISP)
        float exposure_mean = 1.0f;              // Encourage exposure mean ~ 0 (resolve SH ambiguity)
        float vig_center = 0.02f;                // Encourage vignetting optical center near image center
        float vig_channel = 0.1f;                // Encourage similar vignetting across RGB channels
        float vig_non_pos = 0.01f;               // Penalize positive vignetting alpha coefficients
        float color_mean = 1.0f;                 // Encourage color correction mean ~ 0
        float crf_channel = 0.1f;                // Encourage similar CRF across RGB channels
        bool train_crf = true;                   // When false, CRF stays at identity and is not stepped
        bool sparse_frame_adam = false;          // Only step active per-frame params with per-param step bias correction
        double exposure_lr_scale = 1.0;          // Multiplier on current_lr_ for per-frame exposure
        double color_lr_scale = 1.0;             // Multiplier on current_lr_ for per-frame color
        bool visited_exposure_centering = false; // Periodically center only stepped exposures (exposure_steps > 0)
        uint32_t visited_center_period = 256;    // Committed PPISP optimizer steps between visited projections
    };

    /// Full-width row band of a larger image: vignetting is evaluated in full-image
    /// coordinates so banded application matches a single full-image pass exactly.
    /// full_height == 0 means the input covers the whole image.
    struct PPISPRegion {
        int y_offset = 0;
        int full_height = 0;
    };

    /// Physically-Plausible Image Signal Processing for per-camera/per-frame appearance modeling
    class PPISP {
    public:
        using Config = PPISPConfig;

        explicit PPISP(int total_iterations, Config config = {});

        /// Register a frame with its camera assignment (call before finalize)
        void register_frame(int uid, int camera_id);

        /// Finalize registration and allocate tensors (must call after all register_frame calls)
        void finalize();

        static constexpr int kLargeCaptureFrames = 500;
        // Runtime mapping rebuilt from the training split after loading a checkpoint.
        void set_rig_pairs(const std::vector<std::pair<int, int>>& frame_uids);

        /// Write 0.5 * (ev - mean) into exposure_params_ for known UIDs. Moments unchanged.
        void seed_exposure(const std::vector<std::pair<int, float>>& uid_ev);

        void set_exif_exposure_mean(std::optional<float> mean) { exif_exposure_mean_ = mean; }
        [[nodiscard]] std::optional<float> exif_exposure_mean() const { return exif_exposure_mean_; }
        void set_train_crf(bool train) { config_.train_crf = train; }
        [[nodiscard]] bool train_crf() const { return config_.train_crf; }
        void set_train_vignetting(bool train) { train_vignetting_ = train; }
        [[nodiscard]] bool train_vignetting() const { return train_vignetting_; }
        void set_vignetting_bounds(float bound_r2, float min_falloff, bool radius_weighted_reg = false,
                                   bool include_center_offset = false) {
            vig_bound_r2_ = std::clamp(bound_r2, 1e-4f, 2.0f);
            vig_min_falloff_ = std::clamp(min_falloff, 0.05f, 1.0f);
            vig_radius_weighted_reg_ = radius_weighted_reg;
            vig_include_center_offset_ = include_center_offset;
        }
        /// Project existing vignetting parameters onto the currently configured bounds in-place
        /// without advancing Adam or modifying optimizer moments.
        void project_vignetting_bounds();
        [[nodiscard]] float vignetting_bound_r2() const { return vig_bound_r2_; }
        [[nodiscard]] float vignetting_min_falloff() const { return vig_min_falloff_; }

        /// L2 pull of the vignetting alphas toward identity, as a multiple of vig_non_pos: a mild real
        /// falloff stays cheap, a runaway radial darkening does not.
        static constexpr float kVignettingMagnitudeRatio = 5.0f;
        /// After each step the alphas satisfy alpha <= 0 and falloff >= kVignettingMinFalloff at
        /// r^2 = kVignettingBoundR2, the corner of a 3:2 frame.
        static constexpr float kVignettingBoundR2 = 0.35f;
        static constexpr float kVignettingMinFalloff = 0.80f;
        static constexpr int64_t kMaxOptimizerSteps = 1'000'000'000LL;
        /// Vignetting holds its value until this step, so it cannot explain the photometric error of
        /// a scene whose geometry has not formed yet. Exposure and colour train from step 0.
        [[nodiscard]] int64_t vignetting_start_step() const {
            return std::min<int64_t>(2000, total_iterations_ / 10);
        }
        void set_sparse_frame_adam(bool enabled) { config_.sparse_frame_adam = enabled; }
        [[nodiscard]] bool sparse_frame_adam() const { return config_.sparse_frame_adam; }
        void set_exposure_lr_scale(double scale) { config_.exposure_lr_scale = scale; }
        [[nodiscard]] double exposure_lr_scale() const { return config_.exposure_lr_scale; }
        void set_color_lr_scale(double scale) { config_.color_lr_scale = scale; }
        [[nodiscard]] double color_lr_scale() const { return config_.color_lr_scale; }
        void set_visited_exposure_centering(bool enabled, uint32_t period = 256) {
            config_.visited_exposure_centering = enabled;
            config_.visited_center_period = std::clamp<uint32_t>(period, 1u, 1'000'000u);
        }
        [[nodiscard]] bool visited_exposure_centering() const { return config_.visited_exposure_centering; }
        [[nodiscard]] uint32_t visited_center_period() const { return config_.visited_center_period; }
        [[nodiscard]] bool exact_sparse_steps_restored() const noexcept { return exact_sparse_steps_restored_; }
        [[nodiscard]] bool has_projection_error() const;
        void restore_large_capture_policy();
        [[nodiscard]] const lfs::core::Tensor& exposure_steps() const { return exposure_steps_; }
        [[nodiscard]] const lfs::core::Tensor& color_steps() const { return color_steps_; }

        /// One-shot analytical GPU warm-start of exposure_params_ from unclipped opaque pixels on early draws.
        /// No-op if the frame was seeded from EXIF, resumed from checkpoint/sidecar, or already initialized.
        void warm_start_exposure_from_render(int uid, const lfs::core::Tensor& raw_rgb, const lfs::core::Tensor& gt_rgb,
                                             const lfs::core::Tensor& alpha = {}, const lfs::core::Tensor& mask = {},
                                             const lfs::core::Tensor& roi_weight = {}, bool segment_and_ignore = false,
                                             kernels::AppearanceGradientGate gate = {}, float damping = 0.80f,
                                             float max_abs_ev = 3.5f, bool allow_after_steps = false);

        /// Re-enables analytical render-based exposure warm-start once on frames that were NOT
        /// seeded from EXIF or restored from a checkpoint (warm_start_attempts_ < 200).
        void reset_unseeded_warm_starts();

        /// Per-frame exposure in EV (same units as the optimiser).
        [[nodiscard]] lfs::core::Tensor& exposure_params() { return exposure_params_; }
        [[nodiscard]] const lfs::core::Tensor& exposure_params() const { return exposure_params_; }
        /// Device pointer to a single frame's exposure EV scalar (nullptr if unknown/unallocated).
        [[nodiscard]] const float* frame_exposure_ev_ptr(const int uid) const {
            const auto it = uid_to_frame_idx_.find(uid);
            if (it == uid_to_frame_idx_.end() || !exposure_params_.is_valid() ||
                it->second < 0 || static_cast<size_t>(it->second) >= exposure_params_.numel()) {
                return nullptr;
            }
            return exposure_params_.ptr<float>() + it->second;
        }
        [[nodiscard]] lfs::core::Tensor& color_params() { return color_params_; }
        [[nodiscard]] const lfs::core::Tensor& color_params() const { return color_params_; }
        [[nodiscard]] const lfs::core::Tensor& vignetting_params() const { return vignetting_params_; }
        [[nodiscard]] const lfs::core::Tensor& crf_params() const { return crf_params_; }

        /// Check if a frame UID is registered
        bool is_known_frame(int uid) const;

        /// Gives frames new uids (old -> new; others keep theirs). False, and nothing changes, if two frames would
        /// share a uid.
        [[nodiscard]] bool rename_frames(const std::unordered_map<int, int>& renamed);

        /// Check if a camera ID is registered
        bool is_known_camera(int camera_id) const;

        /// Get the camera ID for a registered frame
        int camera_for_frame(int uid) const;

        // Legacy weights-only files do not encode which physical lens took a photograph.
        [[nodiscard]] bool has_viewport_frame(int uid) const {
            return uid >= 0 && frame_cameras_known_ && is_known_frame(uid);
        }

        /// Get contiguous camera index (for controller pool integration)
        int camera_index(int camera_id) const;

        /// Get contiguous frame index (for fused appearance kernels)
        int frame_index(int uid) const { return translate_frame(uid); }

        /// Forward pass: apply ISP pipeline (exposure, vignetting, color correction, CRF)
        /// @param camera_id Original COLMAP camera_id (translated internally)
        /// @param uid Original frame UID (translated internally)
        lfs::core::Tensor apply(const lfs::core::Tensor& rgb, int camera_id, int uid,
                                const PPISPRegion& region = {},
                                lfs::core::DataType output_dtype = lfs::core::DataType::Float32,
                                bool clamp_01 = false);

        /// In-place forward pass on contiguous CHW Float32 or Float16 tensor.
        void apply_in_place(lfs::core::Tensor& rgb, int camera_id, int uid,
                            const PPISPRegion& region = {}, bool clamp_01 = false);

        lfs::core::Tensor apply_interpolated_frames(const lfs::core::Tensor& rgb, int camera_id,
                                                    int left_uid, int right_uid, float fraction);

        lfs::core::Tensor apply_interpolated_frames(const lfs::core::Tensor& rgb, int camera_id,
                                                    int left_uid, int right_uid, float fraction, float exposure_delta);
        [[nodiscard]] std::vector<std::pair<int, float>> frame_exposures_by_uid() const;

        /// Same as apply(), but exposure comes from the argument instead of
        /// exposure_params_[frame]. Camera-level vignetting/CRF come from camera_id;
        /// per-frame colour is identity (held-out frames have no colour latent).
        lfs::core::Tensor apply_with_exposure(const lfs::core::Tensor& rgb, int camera_id,
                                              float exposure_ev, const PPISPRegion& region = {});

        /// Identity colour, given EV, camera vig/CRF, then user overrides on top.
        lfs::core::Tensor apply_with_exposure_and_overrides(const lfs::core::Tensor& rgb, int camera_id,
                                                            float exposure_ev,
                                                            const PPISPRenderOverrides& overrides,
                                                            const PPISPRegion& region = {});

        /// Apply ISP with controller-predicted params (for novel view synthesis)
        /// @param rgb input image [C,H,W]
        /// @param controller_params [1,9] = [exposure, color_params[0:8]]
        /// @param camera_idx camera index for vignetting/CRF (use 0 or averaged if unknown)
        lfs::core::Tensor apply_with_controller_params(
            const lfs::core::Tensor& rgb,
            const lfs::core::Tensor& controller_params,
            int camera_idx = 0,
            const PPISPRegion& region = {},
            lfs::core::DataType output_dtype = lfs::core::DataType::Float32);

        /// Apply ISP with controller-predicted params + user overrides (for novel view with adjustments)
        lfs::core::Tensor apply_with_controller_params_and_overrides(const lfs::core::Tensor& rgb,
                                                                     const lfs::core::Tensor& controller_params,
                                                                     int camera_idx,
                                                                     const PPISPRenderOverrides& overrides,
                                                                     const PPISPRegion& region = {});

        /// Apply ISP with user-controlled overrides (for viewport preview)
        /// Full control over all PPISP parameters as described in paper Section 4 and Supplementary D
        /// @param camera_id Original COLMAP camera_id (translated internally)
        /// @param uid Original frame UID (translated internally)
        lfs::core::Tensor apply_with_overrides(const lfs::core::Tensor& rgb, int camera_id, int uid,
                                               const PPISPRenderOverrides& overrides,
                                               const PPISPRegion& region = {});

        /// Backward pass: accumulate gradients (call optimizer_step after all backward calls)
        /// @param camera_id Original COLMAP camera_id (translated internally)
        /// @param uid Original frame UID (translated internally)
        lfs::core::Tensor backward(const lfs::core::Tensor& rgb, const lfs::core::Tensor& grad_output, int camera_id,
                                   int uid);
        /// Backward pass that overwrites the contiguous grad with the gradient with respect to rgb.
        /// When add_grad is valid, fuses grad_out += add_grad into the writeback epilogue (zero extra pass).
        void backward_in_place(const lfs::core::Tensor& rgb, lfs::core::Tensor& grad, int camera_id, int uid,
                               kernels::AppearanceGradientGate gate = {},
                               const lfs::core::Tensor& add_grad = {});

        /// Backward pass through ISP using controller-predicted params.
        /// Returns gradient w.r.t. controller_params [1,9] for controller backward.
        /// Does NOT accumulate into base PPISP gradients (base params frozen during controller phase).
        /// @param rgb input image [C,H,W] (same as forward)
        /// @param grad_output gradient from photometric loss [C,H,W]
        /// @param controller_params [1,9] = [exposure, color_params[0:8]]
        /// @param camera_idx contiguous camera index for vignetting/CRF
        lfs::core::Tensor backward_with_controller_params(const lfs::core::Tensor& rgb,
                                                          const lfs::core::Tensor& grad_output,
                                                          const lfs::core::Tensor& controller_params,
                                                          int camera_idx);

        /// Accumulates the regularization gradients. With need_loss, also returns the loss as a shared GPU
        /// scalar (no host sync) that the next call overwrites; otherwise the returned tensor is invalid.
        lfs::core::Tensor reg_forward_and_backward(bool need_loss = true, std::optional<int> active_uid = std::nullopt);

        /// Apply Adam with all accumulated gradients.
        /// When zero_grad_after is true, clears stepped parameter gradients in-register (skipping separate memsets).
        void optimizer_step(bool zero_grad_after = false);

        /// Clear gradients for next iteration
        void zero_grad();

        /// Update learning rate schedule
        void scheduler_step();

        /// Subtract the mean over frames from exposure and colour latents.
        void project_mean();
        /// Center only stepped exposures (exposure_steps > 0) in FP64 without touching unvisited frames.
        void project_visited_exposure();
        /// Run project_visited_exposure() on deterministic committed PPISP update boundaries (step_ + 1).
        void project_visited_exposure_if_due();

        /// Mean per-frame exposure EV (CPU; for eval diagnostics).
        [[nodiscard]] float mean_exposure_ev() const;
        /// Max absolute mean of the 8 colour offsets after ZCA (CPU; for eval diagnostics).
        [[nodiscard]] float max_abs_color_offset_mean() const;
        void log_eval_diagnostics() const;

        // Accessors
        int num_cameras() const { return num_cameras_; }
        int num_frames() const { return num_frames_; }
        double get_lr() const { return current_lr_; }
        int64_t get_step() const { return step_; }
        const Config& get_config() const { return config_; }
        bool isFinalized() const { return finalized_; }

        /// Manual adjustments on an identity camera and frame for an unpaired viewport.
        lfs::core::Tensor apply_neutral_overrides(const lfs::core::Tensor& rgb, const PPISPRenderOverrides& ov,
                                                  const PPISPRegion& region = {});

        /// Physical camera with the most registered frames (ties: smallest id).
        [[nodiscard]] int majority_camera_id() const;

        /// Return camera ids ordered by the contiguous camera index used by internal tensors.
        [[nodiscard]] std::vector<int> ordered_camera_ids() const;

        /// Copy inference weights from another PPISP into this finalized instance using explicit
        /// source indices for each target frame and camera. Optimizer state is reset.
        [[nodiscard]] std::expected<void, std::string> copy_inference_weights_from(
            const PPISP& source,
            const std::vector<int>& source_frame_indices,
            const std::vector<int>& source_camera_indices);

        // Serialization (full state for checkpoints)
        void serialize(std::ostream& os) const;
        void deserialize(std::istream& is);
        [[nodiscard]] bool has_sparse_step_state() const noexcept;
        void serialize_sparse_steps(std::ostream& os) const;
        void deserialize_sparse_steps(std::istream& is);
        [[nodiscard]] int64_t vignetting_update_count() const noexcept { return vignetting_update_count_; }
        [[nodiscard]] bool has_vignetting_step_state() const noexcept;
        void serialize_vignetting_steps(std::ostream& os) const;
        void deserialize_vignetting_steps(std::istream& is);
        void adopt_checkpoint_state(PPISP& loaded) noexcept;

        [[nodiscard]] bool uses_visit_schedule() const noexcept;

        // Inference-only serialization (weights only, no Adam state)
        void serialize_inference(std::ostream& os) const;
        void deserialize_inference(std::istream& is);

    private:
        void compute_bias_corrections(float& bc1_rcp, float& bc2_sqrt_rcp) const {
            const double bc1 = 1.0 - std::pow(config_.beta1, step_ + 1);
            const double bc2 = 1.0 - std::pow(config_.beta2, step_ + 1);
            bc1_rcp = static_cast<float>(1.0 / bc1);
            bc2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(bc2));
        }

        [[nodiscard]] bool vignetting_steps() const {
            return train_vignetting_ && step_ >= vignetting_start_step();
        }

        void configure_large_capture();
        std::vector<int> rig_partner_;
        bool frame_cameras_known_ = true;
        int translate_camera(int camera_id) const;
        int translate_frame(int uid) const;

        struct ForwardParams {
            const lfs::core::Tensor& exposure;
            const lfs::core::Tensor& vignetting;
            const lfs::core::Tensor& color;
            const lfs::core::Tensor& crf;
            int camera_idx; // Into vignetting and crf
            int frame_idx;  // Into exposure and color
        };
        // rgb must be contiguous; output may be rgb itself.
        void forward_into(const lfs::core::Tensor& rgb, lfs::core::Tensor& output, const ForwardParams& params,
                          const PPISPRegion& region, bool clamp_01) const;
        [[nodiscard]] lfs::core::Tensor forward(const lfs::core::Tensor& rgb, const ForwardParams& params,
                                                const PPISPRegion& region = {},
                                                lfs::core::DataType output_dtype = lfs::core::DataType::Float32,
                                                bool clamp_01 = false) const;
        // The user's adjustments on top of an exposure (its offset already added) and a frame's eight color values.
        [[nodiscard]] lfs::core::Tensor apply_overridden(const lfs::core::Tensor& rgb, int camera_idx,
                                                         float exposure_ev, const lfs::core::Tensor& frame_color,
                                                         const PPISPRenderOverrides& overrides,
                                                         const PPISPRegion& region);
        void set_override_exposure(float exposure_ev);
        void validate_controller_params(const lfs::core::Tensor& controller_params, int camera_idx) const;

        void allocate_tensors();
        void init_runtime_tensors();

        // Parameter tensors (all on GPU)
        // Exposure: [num_frames] - per-frame exposure in log-space
        lfs::core::Tensor exposure_params_;
        lfs::core::Tensor exposure_exp_avg_;
        lfs::core::Tensor exposure_exp_avg_sq_;
        lfs::core::Tensor exposure_grad_;

        // Vignetting: [num_cameras, 3, 5] - per-camera per-channel vignetting
        // 5 params: cx, cy, alpha0, alpha1, alpha2
        lfs::core::Tensor vignetting_params_;
        lfs::core::Tensor vignetting_exp_avg_;
        lfs::core::Tensor vignetting_exp_avg_sq_;
        lfs::core::Tensor vignetting_grad_;

        // Color: [num_frames, 8] - per-frame color latent offsets
        // 8 params: 4 color points x 2D offsets
        lfs::core::Tensor color_params_;
        lfs::core::Tensor color_exp_avg_;
        lfs::core::Tensor color_exp_avg_sq_;
        lfs::core::Tensor color_grad_;

        // CRF: [num_cameras, 3, 4] - per-camera per-channel CRF
        // 4 params: toe, shoulder, gamma, center
        lfs::core::Tensor crf_params_;
        lfs::core::Tensor crf_exp_avg_;
        lfs::core::Tensor crf_exp_avg_sq_;
        lfs::core::Tensor crf_grad_;

        lfs::core::Tensor override_exposure_;
        lfs::core::Tensor identity_color_, identity_vignette_, identity_crf_;

        // Scratch buffers for backward_with_controller_params (preallocated)
        lfs::core::Tensor ctrl_bwd_exposure_;
        lfs::core::Tensor ctrl_bwd_color_;
        lfs::core::Tensor ctrl_bwd_output_;

        // Persistent GPU scalar accumulating every active regulariser.
        lfs::core::Tensor vig_reg_loss_;

        // Per-block partials of the exposure warm-start reduction.
        lfs::core::Tensor warm_start_partials_;

        // Per-parameter step counts for sparse per-frame Adam + one-shot warm-start tracking (runtime only).
        lfs::core::Tensor exposure_steps_;
        lfs::core::Tensor color_steps_;
        lfs::core::Tensor exposure_warm_started_;
        lfs::core::Tensor projection_error_;
        std::vector<uint8_t> warm_start_attempts_;
        bool exact_sparse_steps_restored_ = false;

        Config config_;
        int64_t step_ = 0;
        int64_t vignetting_update_count_ = 0;
        double current_lr_;
        double initial_lr_;
        int total_iterations_;
        int num_cameras_ = 0;
        int num_frames_ = 0;

        // ID translation maps
        std::unordered_map<int, int> camera_id_to_idx_;
        std::unordered_map<int, int> uid_to_frame_idx_;
        std::unordered_map<int, int> uid_to_camera_id_;
        bool finalized_ = false;
        bool train_vignetting_ = true;
        float vig_bound_r2_ = kVignettingBoundR2;
        float vig_min_falloff_ = kVignettingMinFalloff;
        bool vig_radius_weighted_reg_ = false;
        bool vig_include_center_offset_ = false;
        std::optional<float> exif_exposure_mean_;

        // ZCA pinv block-diagonal matrix for color mean regularization [8x8]
        lfs::core::Tensor color_pinv_block_diag_;
    };

    struct FisheyeMaskAperturePolicy;

    struct ResolvedFisheyeDimensions {
        int width = 0;
        int height = 0;
        bool certain = false;
    };

    // Resolves the effective training (width, height) that a camera will use after deferred
    // load_image_size(resize_factor, max_width). Sets certain=false whenever source or resize
    // dimensions cannot be determined reliably so callers fall back to conservative rectangular bounds.
    [[nodiscard]] ResolvedFisheyeDimensions resolve_fisheye_training_dimensions(
        const lfs::core::Camera& cam, int resize_factor, int max_width);

    // Measures the conservative maximum normalized r^2 (in max(cam_w, cam_h) units around image
    // center) covered by active pixels of a binary/grayscale mask. Falls back to the full
    // rectangular corner r^2 = 0.25 * (1 + (min/max)^2) if the mask is invalid or empty.
    [[nodiscard]] float measure_mask_aperture_bound_r2(const lfs::core::Tensor& mask,
                                                       int cam_w, int cam_h,
                                                       bool invert_mask = false,
                                                       float active_threshold = 0.0f,
                                                       bool assume_resized = false);

    struct FisheyeCalibrationMargin {
        // 4-level (up to 8x downsampled) bicubic pyramid + central-difference gradient stencil
        // allowance for aligned evaluation: sqrt(2)*8 + sqrt(8)*8 + sqrt(2)*3.5 = 38.89 px <= 40.0 px.
        static constexpr float kAlignedEvalPyramidAllowancePx = 40.0f;

        float solver_reach_frac = 0.0f; // Max solver displacement as a fraction of min(w, h)
        float loaded_max_mrad = 0.0f;   // Fallback isotropic loaded field norm in milliradians
        float tap_allowance_px = 1.5f;  // Sampling support (1.5 px NN, kAlignedEvalPyramidAllowancePx for aligned eval)
        // Optional exact per-camera loaded max displacement in render pixels at (w, h)
        // (overrides loaded_max_mrad when set and accounts for anisotropic focal lengths).
        std::function<float(const lfs::core::Camera&, int, int)> per_camera_loaded_px;
    };

    // Computes the conservative vignetting r^2 bound across native fisheye cameras using resolved
    // training dimensions, active mask aperture policy, optional certified per-camera aperture guards
    // ({cx_norm, cy_norm, r_norm_min_side}), and optional calibration-warp displacement margin.
    [[nodiscard]] float compute_fisheye_aperture_bound_r2(
        const std::vector<const lfs::core::Camera*>& cams,
        const FisheyeMaskAperturePolicy& mask_policy,
        int resize_factor, int max_width,
        const std::unordered_map<int, std::array<float, 3>>* aperture_guards = nullptr,
        FisheyeCalibrationMargin calib_margin = {});

} // namespace lfs::training
