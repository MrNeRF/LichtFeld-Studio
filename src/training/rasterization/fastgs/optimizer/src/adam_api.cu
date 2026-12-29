/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "adam_api.h"
#include "adam_kernels.cuh"
#include "optimizer_config.h"
#include "utils.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace fast_lfs::optimizer {

    void adam_step_joint_contiguous_raw(
        float* param,
        std::uint8_t* packed,
        float* bounds,
        const float* param_grad,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int n_attr,
        const int bits,
        const float lr,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_correction1_rcp,
        const float bias_correction2_sqrt_rcp,
        cudaStream_t stream,
        const float* screen_share_max,
        const int screen_share_n,
        const float screen_share_limit,
        const float screen_share_penalty,
        const bool zero_grad,
        const lfs::training::mrnf_strategy::SupportEnvelopeParams support_envelope) {
#ifndef NDEBUG
        LFS_VALIDATE_CUDA_DEVICE_POINTER(param, "param");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(packed, "joint_packed");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(bounds, "joint_bounds");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(param_grad, "param_grad");
        if (screen_share_max != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(screen_share_max, "screen_share_max");
        }
#endif
        if (n_prims <= 0 || n_attr <= 0) {
            throw std::runtime_error("adam_step_joint_contiguous: n_prims and n_attr must be positive");
        }
        constexpr int kBS = 256;
        const int n_blocks = (n_prims + kBS - 1) / kBS;
        auto* const grad_mut = const_cast<float*>(param_grad);

        auto launch = [&]<int BITS, int FIXED_ATTR, bool ZERO_GRAD>() {
            kernels::adam::adam_step_joint_contiguous_cu<BITS, FIXED_ATTR, ZERO_GRAD><<<n_blocks, kBS, 0, stream>>>(
                param, packed, bounds, grad_mut,
                frozen_mask, frozen_mask_size, frozen_lr_scale,
                crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                n_prims, n_attr, lr, beta1, beta2, eps,
                bias_correction1_rcp, bias_correction2_sqrt_rcp,
                screen_share_max, screen_share_n, screen_share_limit, screen_share_penalty,
                support_envelope);
            LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_joint_contiguous_raw");
        };
        auto dispatch_attr = [&]<int BITS, bool ZERO_GRAD>() {
            if (n_attr == 3)
                launch.template operator()<BITS, 3, ZERO_GRAD>();
            else if (n_attr == 4)
                launch.template operator()<BITS, 4, ZERO_GRAD>();
            else if (n_attr == 1)
                launch.template operator()<BITS, 1, ZERO_GRAD>();
            else
                launch.template operator()<BITS, 0, ZERO_GRAD>();
        };

        if (bits == 16) {
            if (zero_grad)
                dispatch_attr.template operator()<16, true>();
            else
                dispatch_attr.template operator()<16, false>();
        } else if (bits == 8) {
            if (zero_grad)
                dispatch_attr.template operator()<8, true>();
            else
                dispatch_attr.template operator()<8, false>();
        } else {
            throw std::runtime_error("adam_step_joint_contiguous: bits must be 8 or 16");
        }
    }

    void adam_step_joint_contiguous_batched(
        const JointContiguousBatchEntry* host_entries,
        const int n_entries,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const float beta1,
        const float beta2,
        const float eps,
        cudaStream_t stream,
        const float* mean_step_scale_raw,
        const int mean_step_scale_n,
        const float mean_step_median_extent,
        const bool* mean_step_far_mask,
        const int mean_step_far_mask_n,
        const float* screen_share_max,
        const int screen_share_n,
        const float screen_share_limit,
        const float screen_share_penalty,
        const bool zero_grad,
        const lfs::training::mrnf_strategy::SupportEnvelopeParams support_envelope) {
        if (n_entries <= 0) {
            return;
        }
        if (n_entries > kernels::adam::kMaxContiguousBatch) {
            throw std::runtime_error("adam_step_joint_contiguous_batched: too many entries");
        }
        int max_prims = 0;
        bool mean_step_enabled = false;
        bool fixed_attrs = true;
        for (int i = 0; i < n_entries; ++i) {
            if (!host_entries[i].param || !host_entries[i].packed ||
                !host_entries[i].bounds || !host_entries[i].grad) {
                throw std::runtime_error("adam_step_joint_contiguous_batched: null entry");
            }
            if (host_entries[i].n_prims <= 0 || host_entries[i].n_attr <= 0) {
                throw std::runtime_error("adam_step_joint_contiguous_batched: n_prims/n_attr");
            }
            max_prims = std::max(max_prims, host_entries[i].n_prims);
            mean_step_enabled = mean_step_enabled || host_entries[i].apply_mean_step != 0;
            const int na = host_entries[i].n_attr;
            if (na != 1 && na != 3 && na != 4) {
                fixed_attrs = false;
            }
        }
#ifndef NDEBUG
        if (mean_step_scale_raw != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(mean_step_scale_raw, "mean_step_scale_raw");
        }
        if (mean_step_far_mask != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(mean_step_far_mask, "mean_step_far_mask");
        }
        if (screen_share_max != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(screen_share_max, "screen_share_max");
        }
#endif
        kernels::adam::JointContiguousBatch batch{};
        std::copy_n(host_entries, n_entries, batch.entries);
        constexpr int kBS = 256;
        const int n_blocks = (max_prims + kBS - 1) / kBS;
        const dim3 grid(n_blocks, n_entries);
        auto launch = [&]<bool FIXED_ATTRS, bool MEAN_STEP_ENABLED, bool ZERO_GRAD>() {
            kernels::adam::adam_step_joint_contiguous_batched_cu<16, FIXED_ATTRS, MEAN_STEP_ENABLED, ZERO_GRAD>
                <<<grid, kBS, 0, stream>>>(
                    batch,
                    frozen_mask, frozen_mask_size, frozen_lr_scale,
                    crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                    beta1, beta2, eps,
                    mean_step_scale_raw, mean_step_scale_n, mean_step_median_extent,
                    mean_step_far_mask, mean_step_far_mask_n,
                    screen_share_max, screen_share_n, screen_share_limit, screen_share_penalty,
                    support_envelope);
            LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_joint_contiguous_batched");
        };
        auto dispatch_grad = [&]<bool FIXED_ATTRS, bool MEAN_STEP_ENABLED>() {
            if (zero_grad)
                launch.template operator()<FIXED_ATTRS, MEAN_STEP_ENABLED, true>();
            else
                launch.template operator()<FIXED_ATTRS, MEAN_STEP_ENABLED, false>();
        };
        auto dispatch_mean_step = [&]<bool FIXED_ATTRS>() {
            if (mean_step_enabled)
                dispatch_grad.template operator()<FIXED_ATTRS, true>();
            else
                dispatch_grad.template operator()<FIXED_ATTRS, false>();
        };
        if (fixed_attrs)
            dispatch_mean_step.template operator()<true>();
        else
            dispatch_mean_step.template operator()<false>();
    }

    void adam_step_lazy_sh0_rot(
        const JointContiguousBatchEntry& sh0,
        const JointContiguousBatchEntry& rotation,
        std::uint16_t* geom_last_step,
        const int geom_last_step_n,
        const std::uint32_t current_step,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const float beta1,
        const float beta2,
        const float eps,
        const bool zero_grad,
        cudaStream_t stream) {
        if (sh0.n_prims <= 0 || rotation.n_prims != sh0.n_prims ||
            sh0.n_attr != 3 || rotation.n_attr != 4) {
            throw std::runtime_error("adam_step_lazy_sh0_rot: invalid sh0/rotation entry");
        }
        constexpr int kBS = 256;
        const int n_blocks = (sh0.n_prims + kBS - 1) / kBS;
        auto launch = [&]<bool ZERO_GRAD>() {
            kernels::adam::adam_step_lazy_sh0_rot_cu<ZERO_GRAD><<<n_blocks, kBS, 0, stream>>>(
                sh0, rotation, geom_last_step, geom_last_step_n, current_step,
                frozen_mask, frozen_mask_size, frozen_lr_scale,
                crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                beta1, beta2, eps);
            LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_lazy_sh0_rot");
        };
        if (zero_grad)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    }

    void flush_lazy_geom_raw(
        float* sh0_param,
        std::uint8_t* sh0_packed,
        const float* sh0_bounds,
        const float sh0_step_size,
        const float sh0_bc2_sqrt_rcp,
        float* rot_param,
        std::uint8_t* rot_packed,
        const float* rot_bounds,
        const float rot_step_size,
        const float rot_bc2_sqrt_rcp,
        std::uint16_t* geom_last_step,
        const int geom_last_step_n,
        const std::uint32_t current_step,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const float beta1,
        const float beta2,
        const float eps,
        cudaStream_t stream) {
        if (n_prims <= 0 || geom_last_step == nullptr || geom_last_step_n <= 0 || current_step == 0u)
            return;
        constexpr int kBS = 256;
        const int n_blocks = (n_prims + kBS - 1) / kBS;
        kernels::adam::flush_lazy_geom_standalone_cu<<<n_blocks, kBS, 0, stream>>>(
            sh0_param, sh0_packed, sh0_bounds, sh0_step_size, sh0_bc2_sqrt_rcp,
            rot_param, rot_packed, rot_bounds, rot_step_size, rot_bc2_sqrt_rcp,
            geom_last_step, geom_last_step_n, current_step,
            frozen_mask, frozen_mask_size, frozen_lr_scale,
            crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
            n_prims, beta1, beta2, eps);
        LFS_CUDA_LAUNCH_CHECK(stream, "flush_lazy_geom_raw");
    }

    void ray_depth_propose(const RayDepthStepArgs& args, cudaStream_t stream) {
        if (args.n <= 0)
            return;
#ifndef NDEBUG
        LFS_VALIDATE_CUDA_DEVICE_POINTER(args.state, "ray_depth_state");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(args.means_grad, "means_grad");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(args.camera, "ray_depth_camera");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(args.proposals, "ray_depth_proposals");
#endif
        constexpr int kBS = 256;
        kernels::adam::ray_depth_propose_cu<<<(args.n + kBS - 1) / kBS, kBS, 0, stream>>>(args);
        LFS_CUDA_LAUNCH_CHECK(stream, "ray_depth_propose");
    }

    void ray_depth_commit(const RayDepthStepArgs& args, cudaStream_t stream) {
        if (args.n <= 0)
            return;
        constexpr int kBS = 256;
        kernels::adam::ray_depth_commit_cu<<<(args.n + kBS - 1) / kBS, kBS, 0, stream>>>(args);
        LFS_CUDA_LAUNCH_CHECK(stream, "ray_depth_commit");
    }

    namespace {
        void validate_joint_zero_entry(const JointZeroBatchEntry& entry) {
            if (!entry.packed || !entry.bounds || entry.cells_per_row <= 0)
                throw std::runtime_error("joint_encode_zero: incomplete entry");
            if (entry.bits != 8 && entry.bits != 16)
                throw std::runtime_error("joint_encode_zero: bits must be 8 or 16");
#ifndef NDEBUG
            LFS_VALIDATE_CUDA_DEVICE_POINTER(entry.packed, "packed");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(entry.bounds, "bounds");
#endif
        }

        template <typename Rows>
        void launch_joint_encode_zero(
            const JointZeroBatchEntry* entries,
            const int n_entries,
            const Rows& rows,
            const int n_blocks,
            const int n_prims,
            cudaStream_t stream) {
            auto launch = [&]<int BITS, bool SWIZZLED_SH>() {
                kernels::adam::JointZeroBatch batch{};
                const auto* const end = std::copy_if(
                    entries, entries + n_entries, batch.entries, [](const JointZeroBatchEntry& entry) {
                        return entry.bits == BITS && entry.swizzled_sh == SWIZZLED_SH;
                    });
                if (end == batch.entries)
                    return;
                const dim3 grid(n_blocks, static_cast<unsigned int>(end - batch.entries));
                kernels::adam::joint_encode_zero_cu<BITS, SWIZZLED_SH, Rows>
                    <<<grid, lfs::training::joint_adam::kBlockSizeDevice, 0, stream>>>(batch, rows, n_prims);
                LFS_CUDA_LAUNCH_CHECK(stream, "joint_encode_zero");
            };
            launch.template operator()<16, false>();
            launch.template operator()<8, false>();
            launch.template operator()<16, true>();
            launch.template operator()<8, true>();
        }
    } // namespace

    void joint_encode_zero_at_indices(
        const JointZeroBatchEntry* entries,
        const int n_entries,
        const int64_t* indices_device,
        const int n_indices,
        const int n_prims,
        cudaStream_t stream) {
        if (n_entries <= 0 || n_indices <= 0)
            return;
        if (n_prims <= 0)
            throw std::runtime_error("joint_encode_zero: n_prims must be positive");
        if (n_entries > kernels::adam::kMaxContiguousBatch)
            throw std::runtime_error("joint_encode_zero: too many entries");
        std::for_each_n(entries, n_entries, validate_joint_zero_entry);
#ifndef NDEBUG
        LFS_VALIDATE_CUDA_DEVICE_POINTER(indices_device, "indices_device");
#endif

        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        const int n_blocks = (n_prims + kBS - 1) / kBS;
        const auto flag_bytes = static_cast<std::size_t>(n_prims);
        // The mark kernel ORs whole words.
        const std::size_t touched_bytes =
            (static_cast<std::size_t>(n_blocks) + 3u) & ~static_cast<std::size_t>(3u);
        std::uint8_t* flags = nullptr;
        std::uint8_t* block_touched = nullptr;
        LFS_CUDA_CHECK(cudaMallocAsync(&flags, flag_bytes, stream));
        LFS_CUDA_CHECK(cudaMallocAsync(&block_touched, touched_bytes, stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(flags, 0, flag_bytes, stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(block_touched, 0, touched_bytes, stream));

        const dim3 mark_grid(div_round_up(n_indices, config::block_size_adam_step));
        const dim3 mark_block(config::block_size_adam_step);
        kernels::adam::joint_encode_zero_mark_cu<<<mark_grid, mark_block, 0, stream>>>(
            flags, block_touched, indices_device, n_indices, n_prims);
        LFS_CUDA_LAUNCH_CHECK(stream, "joint_encode_zero_mark");

        launch_joint_encode_zero(
            entries, n_entries, kernels::adam::FlaggedRows{flags, block_touched}, n_blocks, n_prims, stream);

        LFS_CUDA_CHECK(cudaFreeAsync(flags, stream));
        LFS_CUDA_CHECK(cudaFreeAsync(block_touched, stream));
    }

    void joint_encode_zero_range(
        const JointZeroBatchEntry& entry,
        const int start_prim,
        const int count,
        const int n_prims,
        cudaStream_t stream) {
        validate_joint_zero_entry(entry);
        const int start = std::max(0, start_prim);
        const int end = std::min(n_prims, start_prim + count);
        if (start >= end)
            return;
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        const int first_block = start / kBS;
        const int n_blocks = (end - 1) / kBS - first_block + 1;
        launch_joint_encode_zero(
            &entry, 1, kernels::adam::RowRange{first_block, start, end}, n_blocks, n_prims, stream);
    }

    namespace {
        __global__ void fill_u16_at_indices_cu(
            std::uint16_t* __restrict__ data,
            const int64_t* __restrict__ indices,
            const int n_indices,
            const int n_prims,
            const std::uint16_t value) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n_indices)
                return;
            const int64_t row = indices[i];
            if (row >= 0 && row < static_cast<int64_t>(n_prims))
                data[row] = value;
        }

        __global__ void fill_u16_range_cu(
            std::uint16_t* __restrict__ data,
            const int start,
            const int count,
            const std::uint16_t value) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < count)
                data[start + i] = value;
        }
    } // namespace

    void fill_u16_at_indices(
        std::uint16_t* data,
        const int64_t* indices_device,
        const int n_indices,
        const int n_prims,
        const std::uint16_t value,
        cudaStream_t stream) {
        if (!data || !indices_device || n_indices <= 0 || n_prims <= 0)
            return;
        const dim3 grid(div_round_up(n_indices, config::block_size_adam_step));
        const dim3 block(config::block_size_adam_step);
        fill_u16_at_indices_cu<<<grid, block, 0, stream>>>(data, indices_device, n_indices, n_prims, value);
        LFS_CUDA_LAUNCH_CHECK(stream, "fill_u16_at_indices");
    }

    void fill_u16_range(
        std::uint16_t* data,
        const int start,
        const int count,
        const std::uint16_t value,
        cudaStream_t stream) {
        if (!data || count <= 0 || start < 0)
            return;
        if (value == 0u) {
            LFS_CUDA_CHECK(cudaMemsetAsync(
                data + start, 0, static_cast<size_t>(count) * sizeof(std::uint16_t), stream));
            return;
        }
        const dim3 grid(div_round_up(count, config::block_size_adam_step));
        const dim3 block(config::block_size_adam_step);
        fill_u16_range_cu<<<grid, block, 0, stream>>>(data, start, count, value);
        LFS_CUDA_LAUNCH_CHECK(stream, "fill_u16_range");
    }

    void joint_transcode_gathered_rows_at_indices(
        std::uint8_t* packed,
        const float* bounds,
        const int64_t* indices_device,
        const int n_new,
        const int old_N,
        const int n_attr,
        const int bits,
        cudaStream_t stream) {
#ifndef NDEBUG
        LFS_VALIDATE_CUDA_DEVICE_POINTER(packed, "packed");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(bounds, "bounds");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(indices_device, "indices_device");
#endif
        if (n_new <= 0)
            return;
        if (n_attr <= 0)
            throw std::runtime_error("n_attr must be positive");
        const dim3 grid(div_round_up(n_new, config::block_size_adam_step));
        const dim3 block(config::block_size_adam_step);
        if (bits == 16) {
            kernels::adam::joint_transcode_gathered_rows_cu<16><<<grid, block, 0, stream>>>(
                packed, bounds, indices_device, n_new, old_N, n_attr);
            LFS_CUDA_LAUNCH_CHECK(stream, "joint_transcode_gathered_rows_at_indices");
        } else if (bits == 8) {
            kernels::adam::joint_transcode_gathered_rows_cu<8><<<grid, block, 0, stream>>>(
                packed, bounds, indices_device, n_new, old_N, n_attr);
            LFS_CUDA_LAUNCH_CHECK(stream, "joint_transcode_gathered_rows_at_indices");
        } else {
            throw std::runtime_error("joint_transcode_gathered_rows: bits must be 8 or 16");
        }
    }

} // namespace fast_lfs::optimizer
