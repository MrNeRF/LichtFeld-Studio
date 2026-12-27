/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"
#include "core/tensor_spatial_ops_cuda.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <span>
#include <vector>

namespace lfs::core {

    // GPU/CPU strided XYZ quantile & min/max bounds over finite [N, 3] Float32 rows.
    // On CUDA, sorts sampled finite coordinates on-device with CUB and downloads only
    // the compact summary statistics (no full-cloud host transfer).
    LFS_CORE_API SampledXyzBounds compute_sampled_xyz_bounds(
        const Tensor& xyz,
        size_t max_samples = 400000,
        float low_quantile = 0.01f,
        float high_quantile = 0.99f);

    // GPU/CPU exact min/max over all finite [N, 3] Float32 rows.
    LFS_CORE_API FiniteXyzMinMax compute_finite_xyz_minmax(const Tensor& xyz);

    // GPU/CPU open-addressed spatial voxel occupancy hash set backed by lfs::core::Tensor.
    // Supports full build, incremental point append, and 1-cell or (2r+1)^3 neighborhood queries
    // entirely on the tensor's resident device.
    class LFS_CORE_API TensorVoxelOccupancy {
    public:
        TensorVoxelOccupancy() = default;

        void clear();
        void reset(size_t expected_entries, float cell_inv, Device device = Device::CUDA,
                   cudaStream_t stream = nullptr, size_t max_capacity = 0);

        // Inserts finite [N, 3] Float32 points into the current occupancy table.
        void insert_points(const Tensor& xyz, cudaStream_t stream = nullptr);

        // Queries [M, 3] Float32 points against the occupancy table with optional
        // Chebyshev neighborhood radius (0 = exact cell, 1 = 3x3x3 27-neighbor).
        // Returns a [M] Bool tensor on the same device as the table.
        [[nodiscard]] Tensor query_occupied(const Tensor& xyz,
                                            int neighbor_radius = 0,
                                            cudaStream_t stream = nullptr) const;

        [[nodiscard]] bool empty() const noexcept { return inserted_points_ == 0 || capacity_ == 0; }
        [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
        [[nodiscard]] size_t inserted_points() const noexcept { return inserted_points_; }
        [[nodiscard]] float cell_inv() const noexcept { return cell_inv_; }
        [[nodiscard]] Device device() const noexcept { return table_.is_valid() ? table_.device() : Device::CUDA; }
        // Returns true if any key could not be inserted after exhausting capacity.
        [[nodiscard]] bool had_overflow() const;

    private:
        void ensure_capacity_for(size_t additional_points, cudaStream_t stream);

        Tensor table_;    // [capacity] Int64 storing uint64_t voxel keys (~0ULL = empty)
        Tensor overflow_; // [1] Int32 atomic overflow counter
        size_t capacity_ = 0;
        size_t max_capacity_ = 0;
        size_t inserted_points_ = 0;
        float cell_inv_ = 0.0f;
    };

    // Device-count flagged index selection with zero host synchronization.
    // mask: [N] Bool or UInt8 tensor.
    // out_indices_i32: preallocated [>= N] Int32 tensor on same device.
    // out_count_i32: preallocated [1] Int32 tensor on same device.
    LFS_CORE_API void flagged_indices_async(
        const Tensor& mask,
        Tensor& out_indices_i32,
        Tensor& out_count_i32,
        cudaStream_t stream = nullptr);

    // Compacts rows of data ([N] or [N, C]) where mask ([N] Bool/UInt8) is non-zero.
    // On CUDA uses CUB DeviceSelect::Flagged + direct row gather (no Thrust host allocation).
    LFS_CORE_API Tensor compact_rows_by_mask(
        const Tensor& data,
        const Tensor& mask,
        cudaStream_t stream = nullptr);

    // Compacts multiple parallel row tensors ([N] or [N, C_k]) using the same [N] Bool/UInt8
    // mask with a single flagged-index scan and count readback.
    LFS_CORE_API std::vector<Tensor> compact_rows_multi_by_mask(
        std::span<const Tensor> inputs,
        const Tensor& mask,
        cudaStream_t stream = nullptr);

    struct QuantilesSummary {
        std::vector<float> values;
        size_t valid_count = 0;
        bool valid = false;
    };

    // GPU/CPU strided finite 1D quantiles over a Float32 tensor.
    // Quantiles use rank index clamp(floor(q * (valid_count - 1)), 0, valid_count - 1).
    LFS_CORE_API QuantilesSummary compute_1d_quantiles(
        const Tensor& values,
        std::span<const float> quantiles,
        size_t max_samples = 0,
        cudaStream_t stream = nullptr);

    // GPU/CPU strided quantiles of dot(xyz[i], axis) over finite [N, 3] Float32 points
    // without materializing a full [N] projection tensor.
    LFS_CORE_API QuantilesSummary compute_projected_quantiles(
        const Tensor& xyz,
        std::array<float, 3> axis,
        size_t max_samples,
        std::span<const float> quantiles,
        cudaStream_t stream = nullptr);

    // Separable min-filter binary erosion on a [H, W] UInt8/Bool mask with clipped borders
    // (radius <= 0 returns a contiguous UInt8 0/255 copy).
    LFS_CORE_API Tensor erode_binary_mask_u8(
        const Tensor& mask_u8,
        int radius,
        cudaStream_t stream = nullptr);

    // Applies 1 or 2 packed [ceil(side*side/8)] UInt8 automatic masks onto a [H, W] UInt8
    // keep-mask in-place using exact box-footprint OR semantics.
    LFS_CORE_API void apply_packed_bitmask_footprint_u8_(
        Tensor& dst_u8,
        const Tensor& bits_a,
        const Tensor& bits_b,
        int side,
        cudaStream_t stream = nullptr);

} // namespace lfs::core
