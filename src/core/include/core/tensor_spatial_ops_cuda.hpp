/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::core {

    struct SampledXyzBounds {
        std::array<float, 3> min{0.0f, 0.0f, 0.0f};
        std::array<float, 3> max{0.0f, 0.0f, 0.0f};
        std::array<float, 3> q_low{0.0f, 0.0f, 0.0f};
        std::array<float, 3> q_high{0.0f, 0.0f, 0.0f};
        size_t valid_count = 0;
        bool valid = false;
    };

    struct FiniteXyzMinMax {
        std::array<float, 3> min{0.0f, 0.0f, 0.0f};
        std::array<float, 3> max{0.0f, 0.0f, 0.0f};
        size_t valid_count = 0;
        bool valid = false;
    };

    namespace tensor_ops {
        LFS_CORE_API void launch_sampled_xyz_bounds_cuda(
            const float* xyz,
            size_t n,
            size_t step,
            float low_quantile,
            float high_quantile,
            SampledXyzBounds* out_host,
            cudaStream_t stream);

        LFS_CORE_API void launch_finite_xyz_minmax_cuda(
            const float* xyz,
            size_t n,
            FiniteXyzMinMax* out_host,
            cudaStream_t stream);

        LFS_CORE_API void launch_voxel_occupancy_insert_cuda(
            uint64_t* table,
            size_t capacity_mask,
            const float* xyz,
            size_t n,
            float cell_inv,
            int32_t* out_overflow,
            cudaStream_t stream);

        LFS_CORE_API void launch_voxel_occupancy_rehash_cuda(
            const uint64_t* old_table,
            size_t old_capacity,
            uint64_t* new_table,
            size_t new_capacity_mask,
            int32_t* out_overflow,
            cudaStream_t stream);

        LFS_CORE_API void launch_voxel_occupancy_query_cuda(
            const uint64_t* table,
            size_t capacity_mask,
            const float* xyz,
            size_t n,
            float cell_inv,
            int neighbor_radius,
            uint8_t* out_occupied,
            cudaStream_t stream);

        LFS_CORE_API void launch_flagged_indices_cuda(
            const uint8_t* mask,
            size_t n,
            int32_t* out_indices,
            int32_t* out_count,
            cudaStream_t stream);

        LFS_CORE_API void launch_gather_rows_bytes_cuda(
            const void* src,
            const int32_t* indices,
            void* dst,
            size_t out_rows,
            size_t row_bytes,
            cudaStream_t stream);

        LFS_CORE_API void launch_erode_binary_mask_u8_cuda(
            const uint8_t* src,
            uint8_t* tmp,
            uint8_t* dst,
            int width,
            int height,
            int radius,
            cudaStream_t stream);

        LFS_CORE_API void launch_apply_packed_bitmask_footprint_u8_cuda(
            uint8_t* dst,
            int width,
            int height,
            const uint8_t* bits_a,
            const uint8_t* bits_b,
            int side,
            cudaStream_t stream);

        LFS_CORE_API void launch_indexed_extreme_cuda(
            const float* input,
            float* out_values,
            int64_t* out_indices,
            size_t outer_size,
            size_t dim_size,
            size_t inner_size,
            bool find_maximum,
            cudaStream_t stream);

        LFS_CORE_API void launch_1d_quantiles_cuda(
            const float* values,
            size_t n,
            size_t step,
            const float* host_quantiles,
            size_t num_quantiles,
            float* host_out_values,
            size_t* host_valid_count,
            cudaStream_t stream);

        LFS_CORE_API void launch_projected_quantiles_cuda(
            const float* xyz,
            size_t n,
            size_t step,
            float ax,
            float ay,
            float az,
            const float* host_quantiles,
            size_t num_quantiles,
            float* host_out_values,
            size_t* host_valid_count,
            cudaStream_t stream);
    } // namespace tensor_ops

} // namespace lfs::core
