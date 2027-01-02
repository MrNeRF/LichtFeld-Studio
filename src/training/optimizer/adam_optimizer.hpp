/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/splat_data.hpp"
#include "lfs/training/camera_clearance.cuh"
#include "lfs/training/support_envelope.cuh"
#include "lfs/training/fastgs_phase_memory.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>

/**
 * LibTorch-free Adam Optimizer for Gaussian Splatting
 *
 * Owns all training state: gradients and joint packed Adam moments.
 * SplatData stores only model parameters; gradients are managed here.
 *
 * Usage:
 *   AdamOptimizer optimizer(splat_data, config);
 *   optimizer.allocate_gradients(max_capacity);  // Pre-allocate for MCMC
 *   // ... backward pass writes to optimizer.get_grad(ParamType::*)
 *   optimizer.step(iter);
 *   optimizer.zero_grad(iter);
 *
 * Uses capacity-based growth (like std::vector) to minimize GPU allocations.
 * Set initial_capacity to max Gaussians to avoid reallocations during MCMC.
 */

namespace fast_lfs::optimizer {
    struct JointZeroBatchEntry;
    struct ShNColorGradSource;
} // namespace fast_lfs::optimizer

namespace lfs::training {

    struct AdamConfig {
        float lr = 1e-3f;
        double beta1 = 0.9; // Must be double to match legacy precision
        double beta2 = 0.999;
        double eps = 1e-15; // Tuned for 3DGS (PyTorch default is 1e-8)

        std::unordered_map<std::string, double> param_lrs; // Per-parameter LRs (double for precision)

        float growth_factor = 1.5f;  // Capacity growth factor
        size_t initial_capacity = 0; // Pre-allocation size (0 = auto)

        // The higher SH coefficients take no step during the first 1,000 iterations. MRNF trains them from
        // the first step. A property of the strategy, not stored in checkpoints.
        bool sh_warmup = true;

        // Colors-only runs: positions, scales, rotations and opacities hold no moments and take no step.
        bool fixed_geometry = false;
    };

    struct AdamParamState {
        lfs::core::Tensor grad; // Gradient (transient, fp32)
        // Joint codec: exp_avg holds packed (u,log_s) bytes;
        //   joint_bounds holds float4 per 256-splat block.
        lfs::core::Tensor exp_avg;
        lfs::core::Tensor joint_bounds; // [n_bounds, 4] fp32; joint codec only
        int joint_bits = 0;             // 0=legacy, 8=SH, 16=non-SH
        int64_t step_count = 0;
        size_t capacity = 0; // Primitive rows, or float-layout cells for SH-rest (never packed bytes)
        size_t size = 0;     // Used size in the same units as capacity
        [[nodiscard]] bool is_joint() const noexcept { return joint_bits != 0; }
    };

    /// grow-only joint (u,log_s) bounds table. Reuses capacity via append_zeros
    /// when possible; only driver-allocates when nb exceeds current capacity.
    /// When @p zero_all is true (compact path), existing storage is zeroed in place.
    void ensure_joint_bounds_capacity(lfs::core::Tensor& joint_bounds,
                                      size_t n_prims,
                                      size_t capacity_prims,
                                      lfs::core::Device device,
                                      bool zero_all = false);

    enum class ParamType {
        Means,
        Sh0,
        ShN,
        Scaling,
        Rotation,
        Opacity
    };

    struct FastGSFusedAdamParam {
        float* param = nullptr;
        uint8_t* joint_packed = nullptr;
        float* joint_bounds = nullptr;
        int joint_bits = 0;
        // SH value quant (shN only)
        float* sh_value_bounds = nullptr;
        int sh_value_bits = 0;
        int sh_value_n_cells = 0;
        int n_primitives = 0;
        const bool* frozen_mask = nullptr;
        int frozen_mask_size = 0;
        float frozen_lr_scale = 0.0f;
        const bool* crop_damping_mask = nullptr;
        int crop_damping_mask_size = 0;
        float cropbox_lr_scale = 1.0f;
        int n_elements = 0;
        int n_attributes = 0;
        float step_size = 0.0f;
        float bias_correction2_sqrt_rcp = 1.0f;
        bool enabled = false;
        const float* screen_share_max = nullptr;
        int screen_share_n = 0;
        float screen_share_limit = 0.0f;
        float screen_share_penalty = 0.0f;
    };

    struct FastGSFusedAdamState {
        bool enabled = false;
        std::uint32_t step_seed = 0u;
        std::uint16_t* lazy_last_step = nullptr;
        int lazy_last_step_n = 0;
        std::uint16_t* geom_last_step = nullptr;
        int geom_last_step_n = 0;
        std::uint32_t last_geom_committed_step = 0u;
        float beta1 = 0.9f;
        float beta2 = 0.999f;
        float eps = 1e-15f;
        float scale_reg_weight = 0.0f;
        float opacity_reg_weight = 0.0f;
        bool per_splat_mean_step = false;
        float mean_step_median_extent = 0.0f;
        FastGSFusedAdamParam means;
        FastGSFusedAdamParam sh0;
        FastGSFusedAdamParam shN;
        FastGSFusedAdamParam scaling;
        FastGSFusedAdamParam rotation;
        FastGSFusedAdamParam opacity;
        const bool* mean_step_far_mask = nullptr;
        int mean_step_far_mask_n = 0;
        // Ray-depth rows (lfs/training/ray_depth_step.cuh); null when the coordinate is off.
        float* ray_depth_state = nullptr;
        int ray_depth_n = 0;
        float ray_depth_lr = 0.0f;
        float ray_depth_mean_lr = 0.0f;
        bool ray_depth_symmetric = false;
        mrnf_strategy::CameraClearanceParams camera_clearance{};
        mrnf_strategy::SupportEnvelopeParams support_envelope{};
        // SERV-inspired signed multiview opacity-gradient evidence [N, kStateStride]; null when off.
        float* signed_evidence = nullptr;
        int signed_evidence_n = 0;
    };

    class AdamOptimizer {
    public:
        explicit AdamOptimizer(lfs::core::SplatData& splat_data, const AdamConfig& config);

        // Extra headroom learned from memory pressure over this optimizer's lifetime.
        void raise_vram_growth_reserve(size_t bytes);
        [[nodiscard]] size_t vram_growth_reserve() const { return vram_growth_reserve_.load(std::memory_order_relaxed); }

        FastGSPhaseEnvelope phase_memory{};

        // Post-training refinement can update resident SH coefficients immediately.
        void step(int iteration, bool apply_sh_warmup = true);
        FastGSFusedAdamState prepare_fastgs_fused_adam(int iteration, cudaStream_t execution_stream = nullptr);
        void commit_fastgs_fused_adam(int iteration);
        // Catch up any pending standalone lazy Adam moments/params (shN and sh0+rotation)
        // before full-model reads or topology mutations. Leaves FastGS-owned lazy state untouched.
        void flush_lazy_adam(cudaStream_t stream = nullptr);
        [[nodiscard]] bool has_standalone_lazy_adam() const noexcept {
            return lazy_shn_standalone_ || lazy_geom_standalone_;
        }
        // True while rows still owe lazy steps, so their sh0, rotation and SH-rest lag behind the last step.
        [[nodiscard]] bool has_unsettled_rows() const noexcept {
            return rows_unsettled_ && (lazy_last_step_.is_valid() || geom_last_step_.is_valid());
        }
        // Iteration of the last committed FastGS step.
        [[nodiscard]] int fused_step_iteration() const noexcept { return static_cast<int>(fused_step_iteration_); }
        void mark_rows_settled() noexcept { rows_unsettled_ = false; }
        [[nodiscard]] cudaStream_t last_execution_stream() const noexcept { return last_execution_stream_; }
        void set_frozen_mask(lfs::core::Tensor mask);
        [[nodiscard]] const lfs::core::Tensor& frozen_mask() const { return frozen_mask_; }
        void set_frozen_lr_scale(float scale);
        void set_crop_damping_mask(lfs::core::Tensor mask);
        // Rows whose refine, sampling and keep scores are scaled by cropbox_lr_scale.
        void set_crop_score_mask(lfs::core::Tensor mask);
        // Rows inside the crop box ROI and the share of new splats they receive.
        void set_crop_roi_rows(lfs::core::Tensor rows, float growth_inside);
        void set_cropbox_lr_scale(float scale);
        void set_per_splat_mean_step(bool enabled, float median_extent);
        // Retain the allocation for both explicit and fused Adam; CPU inputs are uploaded.
        void set_mean_step_far_mask(lfs::core::Tensor mask);
        // Ray-depth coordinate (lfs/training/ray_depth_step.cuh): CUDA float32 [N, kStateStride] rows that
        // follow the splats, and the coordinate's step bound; an empty tensor or a negative/non-finite bound
        // turns it off, while lr == 0 keeps observer anchors live in observe-only mode without moment updates.
        void set_ray_depth(lfs::core::Tensor state, float lr);
        // Optional symmetric observability gate, camera free-space clearance, ground support
        // envelope guard (with retained grid storage for device lifetime and stream sync), and
        // optional scene-grounded ray-depth far horizon limit (0 = use rasterizer far plane).
        void set_ray_depth_guard(bool symmetric_observability,
                                 const mrnf_strategy::CameraClearanceParams& clearance,
                                 const mrnf_strategy::SupportEnvelopeParams& support_envelope,
                                 lfs::core::Tensor support_envelope_grid,
                                 float scene_far_limit = 0.0f) noexcept;
        [[nodiscard]] float ray_depth_scene_far_limit() const noexcept { return ray_depth_scene_far_limit_; }
        // SERV-inspired signed multiview opacity-gradient evidence [N, kStateStride] float32; empty disables.
        void set_signed_evidence(lfs::core::Tensor state);
        [[nodiscard]] const lfs::core::Tensor& signed_evidence() const noexcept { return signed_evidence_state_; }
        // Immutable per-camera physical observer buckets precomputed from initial camera centers.
        void set_signed_evidence_observer_buckets(std::vector<std::pair<int, int>> uid_buckets);
        [[nodiscard]] int signed_evidence_observer_bucket(int camera_uid) const noexcept;
        [[nodiscard]] bool has_signed_evidence_observer_buckets() const noexcept {
            return !signed_evidence_observer_buckets_.empty();
        }
        // Non-allocating transient binding used by noexcept checkpoint adoption.
        void rebind_transient_serv_state_noexcept(
            lfs::core::Tensor ray_depth, float ray_depth_lr,
            bool symmetric_observability, const mrnf_strategy::CameraClearanceParams& clearance,
            lfs::core::Tensor signed_evidence,
            const mrnf_strategy::SupportEnvelopeParams& support_envelope,
            lfs::core::Tensor support_envelope_grid,
            float scene_far_limit = 0.0f) noexcept;
        // Camera centre (CUDA float[3]) and far plane of the view whose gradients the next unfused step applies.
        void set_ray_depth_view(const float* camera_position, float far_limit) noexcept;
        // The next step's loss compares rendered depth with an external depth target or rolling-shutter view,
        // which a move along the coordinate changes: runs observe-only (lr=0, updating only observer anchors
        // without touching Adam moments or moving geometry).
        void skip_ray_depth_step() noexcept { ray_depth_skip_ = true; }
        [[nodiscard]] const lfs::core::Tensor& ray_depth_state() const noexcept { return ray_depth_state_; }
        void set_screen_share_cap(const float* max_share, int n, float limit, float penalty);
        void refresh_screen_share_buffer();
        // Collection is independent of the hinge: refinement can still consume
        // projected sizes while the strategy defers scale shrinkage.
        void set_collect_projected_screen_share(bool enabled) noexcept { collect_projected_screen_share_ = enabled; }
        [[nodiscard]] bool collect_projected_screen_share() const noexcept { return collect_projected_screen_share_; }
        [[nodiscard]] bool per_splat_mean_step() const noexcept { return per_splat_mean_step_; }
        [[nodiscard]] const bool* mean_step_far_mask() const noexcept {
            return mean_step_far_mask_;
        }
        [[nodiscard]] int mean_step_far_mask_n() const noexcept { return mean_step_far_mask_n_; }
        [[nodiscard]] const lfs::core::Tensor& crop_damping_mask() const noexcept {
            return crop_damping_mask_;
        }
        [[nodiscard]] const lfs::core::Tensor& crop_score_mask() const noexcept {
            return crop_score_mask_;
        }
        [[nodiscard]] const lfs::core::Tensor& crop_roi_rows() const noexcept {
            return crop_roi_rows_;
        }
        [[nodiscard]] float cropbox_growth_inside() const noexcept { return cropbox_growth_inside_; }
        [[nodiscard]] float cropbox_lr_scale() const noexcept { return cropbox_lr_scale_; }

        // Gradient management
        void allocate_gradients();
        void allocate_gradients(size_t capacity);
        void zero_grad(int iteration);
        lfs::core::Tensor& get_grad(ParamType type);

        // SH-rest step fused into the 3DGUT backward. Normally the backward writes the SH-rest gradient (192 bytes
        // per splat at degree 3) and step() reads it back. When the caller knows that one backward supplies this
        // iteration's whole gradient and that step(iteration) follows, it can arm the optimizer: the backward then
        // steps SH-rest straight from its color gradients, no gradient buffer is allocated, and step() leaves
        // SH-rest alone. The backward writes the model, so the caller must hold the lock step() needs.
        // Without arming, or if the optimizer cannot serve the request, the gradient path runs as usual.
        void arm_fused_shN_step(int iteration) noexcept { armed_shN_iteration_ = iteration; }
        // For the backward: consumes the arming. True means it must not write an SH-rest gradient and must call
        // step_shN_from_color_grad once its color gradients are complete.
        [[nodiscard]] bool begin_fused_shN_step(const lfs::core::SplatData& model, std::uint32_t sh_degree);
        // color_grad is [N, color_stride] dL/dcolor with RGB first, means the positions the colors were evaluated
        // at, viewmat the row-major world-to-camera matrix; all on the device and current on stream.
        void step_shN_from_color_grad(const float* color_grad, std::uint32_t color_stride,
                                      const float* means, const float* viewmat, cudaStream_t stream);

        // Learning rate
        void set_lr(float lr) { config_.lr = lr; }
        float get_lr() const { return config_.lr; }
        void set_param_lr(ParamType type, double lr) {
            const size_t idx = param_index(type);
            param_lr_values_[idx] = lr;
            param_lr_set_[idx] = true;
            config_.param_lrs[param_name(type)] = lr;
        }
        bool has_param_lr(ParamType type) const noexcept { return param_lr_set_[param_index(type)]; }

        double get_param_lr(ParamType type) const noexcept {
            const size_t idx = param_index(type);
            return param_lr_set_[idx] ? param_lr_values_[idx] : static_cast<double>(config_.lr);
        }

        static constexpr std::array<ParamType, 6> all_param_types() {
            return {ParamType::Means, ParamType::Sh0, ParamType::ShN,
                    ParamType::Scaling, ParamType::Rotation, ParamType::Opacity};
        }

        // MCMC operations (atomically update params + optimizer state)
        void add_new_params(ParamType type, const lfs::core::Tensor& new_values, bool validate = false);
        void add_new_params_gather(ParamType type, const lfs::core::Tensor& indices);

        // preflight exportable capacity for a densify grow of
        /// `n_new` rows BEFORE any free_mask / param mutation. Returns false when
        /// capacity-ensure fails so callers can abort with zero torn state.
        [[nodiscard]] bool preflight_grow_capacity(size_t n_new);
        void relocate_params_at_indices_gpu(ParamType type, const int64_t* indices_device, size_t n_indices);
        // Batched reset across all parameter groups sharing one device index scan/flags buffer.
        void relocate_rows_all_groups_gpu(const int64_t* indices_device, size_t n_indices);
        void reset_rows_all_groups(const lfs::core::Tensor& indices);

        // Low-level state manipulation
        void reset_state_at_indices(ParamType type, const std::vector<int64_t>& indices);
        // Keeps CUDA-resident indices on device; accepts int32 or int64 tensors.
        void reset_state_at_indices(ParamType type, const lfs::core::Tensor& indices);
        void extend_state_for_new_params(ParamType type, size_t n_new);
        void extend_state_by_gather(ParamType type, const lfs::core::Tensor& indices);

        // State access
        const AdamParamState* get_state(ParamType type) const;
        AdamParamState* get_state_mutable(ParamType type);
        int64_t get_step_count(ParamType type) const;
        const AdamConfig& get_config() const { return config_; }

        // Serialization
        void serialize(std::ostream& os) const;
        void deserialize(std::istream& is);
        void adopt_checkpoint_state(AdamOptimizer& loaded) noexcept;
        void reserve_capacity(size_t capacity);
        // A finished run keeps its moments for a later project save, but nothing reads them on the device until
        // then: the moments move and come back byte for byte, and the transient gradients are dropped. Returns the
        // bytes moved. A failure part way leaves each moment whole on one device or the other.
        size_t move_moments_to(lfs::core::Device device);
        [[nodiscard]] bool moments_on_host() const noexcept;
        // Makes the next moves to `to` fail after this many moments, as an allocation that fails there would.
        static void fail_moment_moves_for_testing(lfs::core::Device to, std::optional<size_t> after_moments);

        // Control notifications for external mutations
        void reset_state(ParamType type);
        [[nodiscard]] lfs::core::Tensor& lazy_last_step_mutable() noexcept { return lazy_last_step_; }
        [[nodiscard]] lfs::core::Tensor& geom_last_step_mutable() noexcept { return geom_last_step_; }

        /// Telemetry: times the capacity=0 / no-headroom slow grow path has fired
        /// (process-wide). Loud LOG_WARN is emitted at each site; tests assert this counter.
        [[nodiscard]] static uint64_t slow_path_grow_count() noexcept;
        static void reset_slow_path_grow_count() noexcept;

    private:
        static constexpr size_t kNumParamTypes = 6;
        static constexpr size_t param_index(const ParamType type) noexcept {
            return static_cast<size_t>(type);
        }
        [[nodiscard]] bool is_fixed(ParamType type) const noexcept {
            return config_.fixed_geometry && type != ParamType::Sh0 && type != ParamType::ShN;
        }
        void sync_param_lr_cache() noexcept;
        void flush_lazy_geom_internal(cudaStream_t stream, std::uint32_t target_step);
        void flush_lazy_shn_internal(cudaStream_t stream, std::uint32_t target_step);
        // The joint moments of one group as a reset target; empty when the group has none.
        [[nodiscard]] std::optional<fast_lfs::optimizer::JointZeroBatchEntry> joint_zero_entry(ParamType type) const;
        void zero_moment_rows(std::span<const ParamType> types, const int64_t* indices_device, size_t n_indices);
        static void note_slow_path_grow(const char* site, const std::string& name);
        std::atomic<size_t> vram_growth_reserve_{0};
        AdamConfig config_;
        std::array<double, kNumParamTypes> param_lr_values_{};
        std::array<bool, kNumParamTypes> param_lr_set_{};
        lfs::core::SplatData& splat_data_;
        std::array<std::unique_ptr<AdamParamState>, kNumParamTypes> states_{};
        lfs::core::Tensor frozen_mask_;
        float frozen_lr_scale_ = 0.0f;
        lfs::core::Tensor crop_damping_mask_;
        lfs::core::Tensor crop_score_mask_;
        lfs::core::Tensor crop_roi_rows_;
        float cropbox_growth_inside_ = 1.0f;
        float cropbox_lr_scale_ = 1.0f;
        bool per_splat_mean_step_ = false;
        float mean_step_median_extent_ = 0.0f;
        lfs::core::Tensor mean_step_far_mask_storage_;
        const bool* mean_step_far_mask_ = nullptr;
        int mean_step_far_mask_n_ = 0;
        lfs::core::Tensor ray_depth_state_;
        float ray_depth_lr_ = 0.0f;
        const float* ray_depth_camera_ = nullptr;
        float ray_depth_far_limit_ = 0.0f;
        float ray_depth_scene_far_limit_ = 0.0f;
        bool ray_depth_skip_ = false;
        bool ray_depth_symmetric_ = false;
        mrnf_strategy::CameraClearanceParams ray_depth_clearance_{};
        mrnf_strategy::SupportEnvelopeParams ray_depth_support_envelope_{};
        lfs::core::Tensor ray_depth_support_grid_;
        lfs::core::Tensor signed_evidence_state_;
        std::vector<std::pair<int, int>> signed_evidence_observer_buckets_;
        const float* screen_share_max_ = nullptr;
        int screen_share_n_ = 0;
        float screen_share_limit_ = 0.0f;
        float screen_share_penalty_ = 0.0f;
        bool collect_projected_screen_share_ = false;
        int64_t fused_step_iteration_ = -1;
        int armed_shN_iteration_ = -1;   // arm_fused_shN_step, until a backward or step() consumes it
        int pending_shN_iteration_ = -1; // between begin_fused_shN_step and step_shN_from_color_grad
        int fused_shN_iteration_ = -1;   // last iteration whose SH-rest step the backward took
        bool shN_grad_dirty_ = false;    // the SH-rest gradient was handed out since it was last zeroed
        std::uint8_t zeroed_grad_mask_ = 0u;
        cudaStream_t last_execution_stream_ = nullptr;
        // Per-primitive [N, 2] uint8 storage holding uint16_t last-update step
        // for exact closed-form lazy Adam catch-up on sparse updates.
        lfs::core::Tensor lazy_last_step_;
        lfs::core::Tensor geom_last_step_;
        size_t lazy_reserved_capacity_ = 0;
        std::uint32_t last_shn_committed_step_ = 0u;
        std::uint32_t last_geom_committed_step_ = 0u;
        bool lazy_shn_standalone_ = false;
        bool lazy_geom_standalone_ = false;
        bool rows_unsettled_ = false;

        std::uint16_t* ensure_lazy_step_buffer(
            lfs::core::Tensor& buf, size_t n_live, std::uint32_t init_committed_step, cudaStream_t stream);
        std::uint16_t* ensure_lazy_last_step(size_t n_live, cudaStream_t stream);
        std::uint16_t* ensure_geom_last_step(size_t n_live, cudaStream_t stream);

        lfs::core::Tensor& get_param(ParamType type);
        std::string param_name(ParamType type) const;
        void init_state(ParamType type, bool allocate_grad = false);
        void ensure_grad(ParamType type);
        // A color source replaces the SH-rest gradient buffer; execution_stream is then required.
        void step_param(ParamType type, int iteration, bool apply_sh_warmup,
                        const fast_lfs::optimizer::ShNColorGradSource* shN_color = nullptr,
                        cudaStream_t execution_stream = nullptr);
        void validate_mean_step_far_mask();
        [[nodiscard]] bool ray_depth_bound();
        size_t compute_new_capacity(size_t current_capacity, size_t required_size) const;

        // Quantized-moment helpers. Moments are uint8 (m signed @ zero-point 128, v as
        // quantised sqrt(v)) with per-primitive fp32 scales. shN moments are swizzled, so the
        // byte buffer length is the swizzled float count while the scale count is per-primitive.
        // A zero scale dequantises to a zero moment regardless of the stored byte, so fresh /
        // reset rows only need their scale zeroed.
        void alloc_quantized_state(ParamType type, AdamParamState& state, const lfs::core::Tensor& param,
                                   size_t moment_capacity, size_t prim_capacity);
        size_t scale_row_count(ParamType type) const;
        const bool* frozen_mask_ptr() const;
        int frozen_mask_size() const;
        const bool* crop_damping_mask_ptr() const;
        int crop_damping_mask_size() const;

        // Translate a primitive-row delta into the actual tensor growth along dim 0.
        // shN (1D swizzled): delta = swizzled_float_count(N + n_new) - swizzled_float_count(N).
        // Others: delta = n_new.
        size_t compute_state_growth(ParamType type, size_t n_new) const;
    };

} // namespace lfs::training
