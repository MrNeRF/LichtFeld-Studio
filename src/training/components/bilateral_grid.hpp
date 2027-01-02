/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/tensor.hpp"
#include "lfs/kernels/bilateral_grid.cuh"
#include <array>
#include <cmath>
#include <cstdint>
#include <istream>
#include <mutex>
#include <optional>
#include <ostream>
#include <vector>

namespace lfs::training {

    enum class BilateralGridParameterization {
        Affine = 0,
        ExposureChroma = 1,
    };

    [[nodiscard]] constexpr int bilateral_grid_channel_count(
        const BilateralGridParameterization parameterization) noexcept {
        return parameterization == BilateralGridParameterization::ExposureChroma ? 9 : 12;
    }

    [[nodiscard]] constexpr const char* bilateral_grid_parameterization_name(
        const BilateralGridParameterization parameterization) noexcept {
        return parameterization == BilateralGridParameterization::ExposureChroma
                   ? "ExposureChroma"
                   : "Affine";
    }

    struct BilateralGridConfig {
        double lr = 2e-3;
        double beta1 = 0.9;
        double beta2 = 0.999;
        double eps = 1e-15;
        int warmup_steps = 1000;
        double warmup_start_factor = 0.01;
        double final_lr_factor = 0.01;
        double lr_scale = 1.0;
    };

    /// Bilateral grid for per-image appearance modeling with fused Adam optimizer
    class BilateralGrid {
    public:
        using Config = BilateralGridConfig;

        BilateralGrid(int num_images, int grid_W, int grid_H, int grid_L,
                      int total_iterations, Config config = {},
                      BilateralGridParameterization parameterization =
                          BilateralGridParameterization::Affine);
        ~BilateralGrid();
        BilateralGrid(const BilateralGrid&) = delete;
        BilateralGrid& operator=(const BilateralGrid&) = delete;
        BilateralGrid(BilateralGrid&& other) noexcept;
        BilateralGrid& operator=(BilateralGrid&& other) noexcept;

        /// Forward pass: apply color correction
        lfs::core::Tensor apply(const lfs::core::Tensor& rgb, int image_idx, kernels::GridCoordinates coords = {},
                                lfs::core::DataType output_dtype = lfs::core::DataType::Float32,
                                bool clamp_01 = false, kernels::GridRegion region = {});
        /// Forward pass for held-out views: linearly blends two bracketing training-frame
        /// grid slices with per-channel Wiener MMSE agreement shrinkage (collapsing to identity
        /// when temporal neighbors disagree).
        lfs::core::Tensor apply_interpolated(const lfs::core::Tensor& rgb, int left_idx, int right_idx,
                                             float fraction, kernels::GridCoordinates coords = {},
                                             lfs::core::DataType output_dtype = lfs::core::DataType::Float32,
                                             bool clamp_01 = false, kernels::GridRegion region = {});
        /// Fused CHW PPISP -> BilateralGrid forward pass (eliminates intermediate FP16 image write/read).
        void apply_after_ppisp(const lfs::core::Tensor& raw_rgb, lfs::core::Tensor& output,
                               const kernels::PPISPParamsView& ppisp, int image_idx,
                               kernels::GridCoordinates coords = {}, bool clamp_01 = false);

        /// Backward pass: accumulate gradients (call optimizer_step after all backward calls)
        lfs::core::Tensor backward(const lfs::core::Tensor& rgb,
                                   const lfs::core::Tensor& grad_output,
                                   int image_idx, kernels::GridCoordinates coords = {});
        /// Backward pass that overwrites the contiguous grad with the gradient with respect to rgb.
        /// Optional add_grad is added into grad in the rgbgrad epilogue (saving an extra add kernel).
        void backward_in_place(const lfs::core::Tensor& rgb, lfs::core::Tensor& grad, int image_idx,
                               kernels::GridCoordinates coords = {}, kernels::AppearanceGradientGate gate = {},
                               const lfs::core::Tensor& add_grad = {});
        /// Fused CHW PPISP_fwd -> BilateralGrid backward pass (eliminates 2nd ppisp_fwd replay and buffer).
        /// Overwrites grad with dL/d(ppisp_output) for feeding into PPISP::backward_in_place.
        void backward_after_ppisp_in_place(const lfs::core::Tensor& raw_rgb, lfs::core::Tensor& grad,
                                           const kernels::PPISPParamsView& ppisp, int image_idx,
                                           kernels::GridCoordinates coords = {},
                                           kernels::AppearanceGradientGate gate = {});

        /// Compute TV loss for regularization (returns GPU tensor for async accumulation)
        lfs::core::Tensor tv_loss_gpu();
        lfs::core::Tensor tv_loss_gpu(int image_idx, int normalization = 0, bool periodic = false);

        /// Accumulate TV loss gradients into the current image slice (+=).
        void tv_backward(float tv_weight);
        void tv_backward(float tv_weight, int image_idx, int normalization = 0, bool periodic = false);

        /// Adam + projection + scheduler for the image trained this iteration.
        void step_image(int image_idx, float tv_weight, int normalization = 0, bool periodic = false);

        /// Apply Adam with all accumulated gradients
        void optimizer_step();
        void optimizer_step(int image_idx, bool zero_grad_after = false);

        /// Clear gradients for next iteration
        void zero_grad();

        /// Update learning rate schedule
        void scheduler_step();

        /// Subtract the mean of each channel so the mean equals the identity.
        /// per_image==false: dataset mean over (N, L, H, W) via shared_offset.
        /// per_image==true: mean over (L, H, W) written in place.
        void project_mean(bool per_image);
        void project_image(int image_idx);

        [[nodiscard]] float max_abs_channel_mean_deviation() const;
        void log_eval_diagnostics() const;

        // Accessors
        int grid_width() const { return grid_width_; }
        int grid_height() const { return grid_height_; }
        int grid_guidance() const { return grid_guidance_; }
        int num_images() const { return num_images_; }
        int channels() const { return channels_; }
        BilateralGridParameterization parameterization() const { return parameterization_; }
        double get_lr() const { return current_lr_; }
        int64_t get_step() const { return step_; }
        const Config& get_config() const { return config_; }
        /// Host-resident grids [N, C, L, H, W]. The mutable overload drops the device
        /// copies so edits through the returned tensor are seen by the next apply.
        lfs::core::Tensor& grids();
        const lfs::core::Tensor& grids() const;
        lfs::core::Tensor& grad_slice() { return slice_grad_; }
        const lfs::core::Tensor& grad_slice() const { return slice_grad_; }
        const lfs::core::Tensor& shared_offset() const { return shared_offset_; }
        const lfs::core::Tensor& channel_sum() const { return channel_sum_; }

        // Serialization
        void serialize(std::ostream& os) const;
        void deserialize(std::istream& is);
        void adopt_checkpoint_state(BilateralGrid& loaded);

    private:
        // Hold across slot selection, CUDA submission and stream ownership changes.
        // Private helpers run under the caller's lock, including flush and readback.
        mutable std::mutex resident_mutex_;
        lfs::core::Tensor tv_loss_gpu_locked(int image_idx, int normalization, bool periodic);
        void tv_backward_locked(float tv_weight, int image_idx, int normalization, bool periodic);
        void optimizer_step_locked(int image_idx, bool zero_grad_after);
        void scheduler_step_locked();
        void project_image_locked(int image_idx);
        void backward_into(const lfs::core::Tensor& rgb,
                           const lfs::core::Tensor& grad_output,
                           lfs::core::Tensor& grad_rgb,
                           int image_idx, kernels::GridCoordinates coords = {},
                           kernels::AppearanceGradientGate gate = {},
                           const lfs::core::Tensor& add_grad = {});
        void compute_bias_corrections(float& bc1_rcp, float& bc2_sqrt_rcp) const {
            const double bc1 = 1.0 - std::pow(config_.beta1, step_ + 1);
            const double bc2 = 1.0 - std::pow(config_.beta2, step_ + 1);
            bc1_rcp = static_cast<float>(1.0 / bc1);
            bc2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(bc2));
        }

        void rebuild_identity_mean();
        void rebuild_projection_state();
        void set_projection_state(const lfs::core::Tensor& mean);
        [[nodiscard]] size_t slice_elements() const;
        void allocate_resident_slots();
        void destroy_dma_events() noexcept;
        void finalize_writeback_memcpy(int d2h_row) const;
        void reap_completed_dma() const;
        void commit_pending_writeback(int d2h_row) const;
        void materialize_all_host_grids() const;
        [[nodiscard]] float* staging_h2d_slice(int row, int component) const;
        [[nodiscard]] float* staging_d2h_slice(int row, int component) const;
        // Device slot holding image_idx, uploading its grid and Adam moments on a miss.
        [[nodiscard]] int resident_slot(int image_idx);
        [[nodiscard]] float* device_slice(int slot, int component) const;
        void write_back(int slot) const;
        // Makes the host tensors current (waits for pending write-backs).
        void flush_resident() const;
        // Forgets device copies after the host tensors were changed directly.
        void drop_resident();
        lfs::core::Tensor channel_mean_of_image(int image_idx);
        // Shifts the image's channel means to the identity; returns the means it had.
        lfs::core::Tensor project_slice(int image_idx);
        void project_slice_discard_mean(int image_idx);

        // Per-image grids and Adam moments [N, C, L, H, W] live in demand-paged
        // pageable host memory. Small datasets (<= 4 MiB total across [grid, m, v])
        // stay fully GPU-resident; larger datasets page through up to 8 packed GPU
        // slots with pinned staging strictly bounded below 3.5 MiB (< 4 MiB).
        struct ResidentSlot {
            int image = -1;
            bool dirty = false;
            uint64_t last_use = 0;
        };
        struct H2dDmaState {
            cudaEvent_t done = nullptr;
            bool pending = false;
        };
        struct D2hDmaState {
            cudaEvent_t done = nullptr;
            int pending_image = -1;
        };
        lfs::core::Tensor grids_;
        lfs::core::Tensor exp_avg_;
        lfs::core::Tensor exp_avg_sq_;
        mutable std::vector<uint8_t> grid_materialized_;
        mutable std::vector<uint8_t> moments_materialized_;
        lfs::core::Tensor staging_h2d_;            // pinned [upload_rows_ * 3, slice_elements]
        lfs::core::Tensor staging_d2h_;            // pinned [d2h_rows_ * 3, slice_elements]
        lfs::core::Tensor identity_grid_template_; // CUDA [C, L, H, W] for Affine untouched slots
        lfs::core::Tensor resident_all_;           // CUDA [resident_slots_, 3, C, L, H, W]
        int resident_slots_ = 0;
        int d2h_rows_ = 0;
        int upload_rows_ = 0;
        int upload_cursor_ = 0;
        mutable std::vector<ResidentSlot> slots_;
        mutable std::vector<D2hDmaState> d2h_dma_;
        mutable std::vector<H2dDmaState> h2d_dma_;
        uint64_t slot_clock_ = 0;
        // Stream of the latest slice copy; the legacy default stream is a null handle.
        mutable std::optional<cudaStream_t> copy_stream_;
        lfs::core::Tensor slice_grad_;       // [C, L, H, W]
        lfs::core::Tensor interp_slice_dev_; // scratch [C, L, H, W] for eval neighbor interpolation
        lfs::core::Tensor tv_temp_buffer_;
        lfs::core::Tensor tv_loss_scalar_; // persistent [1], reused by tv_loss_gpu
        lfs::core::Tensor identity_mean_;  // [C]
        lfs::core::Tensor shared_offset_;  // [C]
        lfs::core::Tensor channel_sum_;    // [C]

        Config config_;
        int64_t step_ = 0;
        std::vector<int64_t> last_step_;
        double current_lr_;
        double initial_lr_;
        int total_iterations_;
        int num_images_;
        int grid_width_;
        int grid_height_;
        int grid_guidance_;
        int channels_ = 12;
        BilateralGridParameterization parameterization_ = BilateralGridParameterization::Affine;
    };

} // namespace lfs::training
