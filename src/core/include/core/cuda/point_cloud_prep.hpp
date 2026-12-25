/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda_types.hpp"
#include "core/export.hpp"
#include "core/tensor.hpp"

#include <cstddef>
#include <cstdint>

namespace lfs::core::cuda {

    inline constexpr std::uint32_t kPointCloudChunkSize = 4096;
    inline constexpr std::size_t kPointCloudChunkThreshold = 131072;

    // 32-byte std430-compatible metadata for one spatial point-cloud chunk.
    struct alignas(16) PointCloudChunkMeta {
        float min_x = 0.0f;
        float min_y = 0.0f;
        float min_z = 0.0f;
        std::uint32_t count = 0;
        float max_x = 0.0f;
        float max_y = 0.0f;
        float max_z = 0.0f;
        std::int32_t node_id = -1; // >= 0 if all points share one transform index, else -1
    };
    static_assert(sizeof(PointCloudChunkMeta) == 32);

    /// Packs [count, 3] UInt8 ([0..255]) or Float32 ([0..1]) colors from CPU or CUDA
    /// into packed RGBA8 uint32_t (alpha = 255) at `dst_rgba8` on `stream`.
    /// When `src` is CPU UInt8, streams in bounded chunks so PCIe traffic is 3 B/pt
    /// with zero full-size Float32 host temporaries.
    LFS_CUDA_API void pack_point_cloud_colors_rgba8_cuda(
        const Tensor& src,
        std::uint32_t* dst_rgba8,
        std::size_t row_begin,
        std::size_t row_count,
        cudaStream_t stream);

    /// Host-side OpenMP parallel pack of [row_count, 3] UInt8 or Float32 CPU colors
    /// into packed RGBA8 uint32_t (alpha = 255) for host-staging fallbacks.
    LFS_CUDA_API void pack_point_cloud_colors_rgba8_host(
        const Tensor& src,
        std::uint32_t* dst_rgba8,
        std::size_t row_begin,
        std::size_t row_count);

    /// Spatially sorts `positions` [N, 3] Float32 into 4096-point Morton chunks with
    /// intra-chunk 12-bit bit-reversal progressive ordering, packs `colors` to RGBA8,
    /// and writes per-chunk AABBs into `dst_chunks` [ceil(N / 4096)].
    /// Returns false without modifying output buffers if transient VRAM is insufficient.
    LFS_CUDA_API bool build_spatial_point_chunks(
        const Tensor& positions,
        const Tensor& colors,
        const Tensor* transform_indices,
        float* dst_positions,
        std::uint32_t* dst_colors_rgba8,
        std::int32_t* dst_transform_indices,
        std::uint32_t* dst_point_order,
        PointCloudChunkMeta* dst_chunks,
        std::size_t n_points,
        cudaStream_t stream);

} // namespace lfs::core::cuda
