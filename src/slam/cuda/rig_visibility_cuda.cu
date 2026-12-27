/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "cuda/rig_visibility_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <core/logger.hpp>
#include <core/tensor.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <cuda_runtime.h>
#include <limits>

namespace lfs::slam {
    namespace {
        struct GpuViewSlot {
            RigVisibilityViewParam cam;
            uint64_t buffer_offset = 0;
        };

        struct GpuLocalQuery {
            uint32_t local_view = 0;
            uint32_t pixel = 0;
            float z_threshold = 0.0f;
            uint32_t orig_index = 0;
        };

        // Projects all landmarks into the active chunk of views and records exact minimum
        // positive FP32 depth + lowest landmark ID per pixel via 64-bit unsigned atomicMin.
        // IEEE-754 positive finite float bits preserve exact numeric ordering.
        __global__ void projectLandmarksToViewsKernel(
            const double* __restrict__ point_xyz,
            const uint32_t* __restrict__ point_ids,
            const size_t num_points,
            const GpuViewSlot* __restrict__ slots,
            const uint32_t num_views,
            unsigned long long* __restrict__ depth_buf) {
            const uint32_t v_idx = blockIdx.y;
            if (v_idx >= num_views)
                return;
            const size_t p_idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (p_idx >= num_points)
                return;

            const GpuViewSlot slot = slots[v_idx];
            const auto& c = slot.cam;
            const double dx = point_xyz[3u * p_idx + 0u] - c.cx_w;
            const double dy = point_xyz[3u * p_idx + 1u] - c.cy_w;
            const double dz = point_xyz[3u * p_idx + 2u] - c.cz_w;
            const double pz = c.r20 * dx + c.r21 * dy + c.r22 * dz;
            if (!(pz > 0.0) || !isfinite(pz))
                return;
            const double inv_z = 1.0 / pz;
            const double px = c.r00 * dx + c.r01 * dy + c.r02 * dz;
            const double py = c.r10 * dx + c.r11 * dy + c.r12 * dz;
            const double u = c.fx * (px * inv_z) + c.cx;
            const double v = c.fy * (py * inv_z) + c.cy;
            const double max_u = double(c.width - 1);
            const double max_v = double(c.height - 1);
            if (!(u >= 0.0) || !(v >= 0.0) || u >= max_u || v >= max_v)
                return;

            const long long iu = llround(u);
            const long long iv = llround(v);
            if (iu < 0 || iv < 0 || iu >= c.width || iv >= c.height)
                return;
            const uint64_t pixel = uint64_t(iv) * uint64_t(c.width) + uint64_t(iu);
            const float zf = float(pz);
            if (!isfinite(zf) || !(zf > 0.0f))
                return;
            const unsigned long long packed =
                (static_cast<unsigned long long>(__float_as_uint(zf)) << 32) |
                static_cast<unsigned long long>(point_ids[p_idx]);
            atomicMin(&depth_buf[slot.buffer_offset + pixel], packed);
        }

        __global__ void evaluateOcclusionQueriesKernel(
            const GpuViewSlot* __restrict__ slots,
            const unsigned long long* __restrict__ depth_buf,
            const GpuLocalQuery* __restrict__ queries,
            const size_t num_queries,
            uint8_t* __restrict__ out_occluded) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_queries)
                return;
            const GpuLocalQuery q = queries[i];
            const unsigned long long packed = depth_buf[slots[q.local_view].buffer_offset + q.pixel];
            if (packed == 0xFFFFFFFFFFFFFFFFULL) {
                out_occluded[q.orig_index] = 0;
                return;
            }
            const float nearest_z = __uint_as_float(static_cast<uint32_t>(packed >> 32));
            out_occluded[q.orig_index] = (nearest_z < q.z_threshold) ? 1 : 0;
        }
    } // namespace

    bool evaluateRigOcclusionBatchCuda(
        const std::span<const double> point_xyz_d,
        const std::span<const uint32_t> point_ids,
        const std::span<const RigVisibilityViewParam> views,
        const std::span<const RigOcclusionQuery> queries,
        std::vector<uint8_t>& out_occluded) {
        out_occluded.assign(queries.size(), uint8_t{0});
        if (queries.empty() || views.empty() || point_ids.empty())
            return true;
        if (point_xyz_d.size() != point_ids.size() * 3u)
            return false;

        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0)
            return false;

        const size_t num_points = point_ids.size();
        const size_t pts_bytes = point_xyz_d.size() * sizeof(double);
        const size_t ids_bytes = point_ids.size() * sizeof(uint32_t);
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess)
            return false;
        const bool large_chunks = free_bytes > (2ull << 30);
        const size_t max_chunk_bytes = (large_chunks ? 256ull : 64ull) << 20;
        const size_t max_chunk_views = large_chunks ? 128 : 32;
        if (free_bytes < pts_bytes + ids_bytes + queries.size() + max_chunk_bytes + (128ull << 20)) {
            return false;
        }

        if (queries.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
            return false;

        // Group query indices by view so each chunk only launches its active queries,
        // validating that every query pixel lies strictly inside its view depth buffer.
        std::vector<std::vector<uint32_t>> queries_by_view(views.size());
        for (size_t qi = 0; qi < queries.size(); ++qi) {
            const uint32_t vi = queries[qi].view_idx;
            if (vi >= views.size())
                continue;
            const auto& v = views[vi];
            if (v.width <= 0 || v.height <= 0)
                return false;
            const uint64_t view_elems = uint64_t(v.width) * uint64_t(v.height);
            if (uint64_t(queries[qi].pixel) >= view_elems)
                return false;
            queries_by_view[vi].push_back(static_cast<uint32_t>(qi));
        }

        const cudaStream_t stream = core::getCurrentCUDAStream();
        core::CUDAStreamGuard guard(stream);

        try {
            auto d_pts = core::Tensor::empty({pts_bytes}, core::Device::CUDA, core::DataType::UInt8);
            auto d_ids = core::Tensor::empty({ids_bytes}, core::Device::CUDA, core::DataType::UInt8);
            auto d_out = core::Tensor::zeros({queries.size()}, core::Device::CUDA, core::DataType::UInt8);
            if (!d_pts.is_valid() || !d_ids.is_valid() || !d_out.is_valid())
                return false;
            d_pts.set_stream(stream);
            d_ids.set_stream(stream);
            d_out.set_stream(stream);

            if (cudaMemcpyAsync(d_pts.data_ptr(), point_xyz_d.data(), pts_bytes, cudaMemcpyHostToDevice, stream) !=
                    cudaSuccess ||
                cudaMemcpyAsync(d_ids.data_ptr(), point_ids.data(), ids_bytes, cudaMemcpyHostToDevice, stream) !=
                    cudaSuccess) {
                return false;
            }

            core::Tensor d_depth_buf;
            core::Tensor d_slots;
            core::Tensor d_queries;
            std::vector<GpuViewSlot> chunk_slots;
            std::vector<GpuLocalQuery> chunk_queries;

            size_t vi = 0;
            while (vi < views.size()) {
                chunk_slots.clear();
                chunk_queries.clear();
                uint64_t buf_elems = 0;
                while (vi < views.size()) {
                    if (queries_by_view[vi].empty() || views[vi].width <= 0 || views[vi].height <= 0) {
                        ++vi;
                        continue;
                    }
                    const uint64_t view_elems = uint64_t(views[vi].width) * uint64_t(views[vi].height);
                    if (view_elems > max_chunk_bytes / sizeof(unsigned long long))
                        return false;
                    const uint64_t next_bytes = (buf_elems + view_elems) * sizeof(unsigned long long);
                    if (!chunk_slots.empty() && (next_bytes > max_chunk_bytes || chunk_slots.size() >= max_chunk_views))
                        break;
                    const uint32_t local_v = uint32_t(chunk_slots.size());
                    chunk_slots.push_back({views[vi], buf_elems});
                    for (const uint32_t qi : queries_by_view[vi]) {
                        chunk_queries.push_back({local_v, queries[qi].pixel, queries[qi].z_threshold, qi});
                    }
                    buf_elems += view_elems;
                    ++vi;
                }
                if (chunk_slots.empty() || chunk_queries.empty())
                    continue;

                const size_t buf_bytes = size_t(buf_elems) * sizeof(unsigned long long);
                const size_t slots_bytes = chunk_slots.size() * sizeof(GpuViewSlot);
                const size_t q_bytes = chunk_queries.size() * sizeof(GpuLocalQuery);

                if (!d_depth_buf.is_valid() || d_depth_buf.numel() < buf_bytes) {
                    d_depth_buf = core::Tensor::empty({buf_bytes}, core::Device::CUDA, core::DataType::UInt8);
                    d_depth_buf.set_stream(stream);
                }
                if (!d_slots.is_valid() || d_slots.numel() < slots_bytes) {
                    d_slots = core::Tensor::empty({slots_bytes}, core::Device::CUDA, core::DataType::UInt8);
                    d_slots.set_stream(stream);
                }
                if (!d_queries.is_valid() || d_queries.numel() < q_bytes) {
                    d_queries = core::Tensor::empty({q_bytes}, core::Device::CUDA, core::DataType::UInt8);
                    d_queries.set_stream(stream);
                }

                if (cudaMemsetAsync(d_depth_buf.data_ptr(), 0xFF, buf_bytes, stream) != cudaSuccess ||
                    cudaMemcpyAsync(d_slots.data_ptr(), chunk_slots.data(), slots_bytes, cudaMemcpyHostToDevice, stream) !=
                        cudaSuccess ||
                    cudaMemcpyAsync(d_queries.data_ptr(), chunk_queries.data(), q_bytes, cudaMemcpyHostToDevice, stream) !=
                        cudaSuccess) {
                    return false;
                }

                constexpr uint32_t kThreads = 256;
                const dim3 grid_proj(uint32_t((num_points + kThreads - 1) / kThreads), uint32_t(chunk_slots.size()));
                projectLandmarksToViewsKernel<<<grid_proj, kThreads, 0, stream>>>(
                    reinterpret_cast<const double*>(d_pts.data_ptr()),
                    reinterpret_cast<const uint32_t*>(d_ids.data_ptr()),
                    num_points,
                    reinterpret_cast<const GpuViewSlot*>(d_slots.data_ptr()),
                    uint32_t(chunk_slots.size()),
                    reinterpret_cast<unsigned long long*>(d_depth_buf.data_ptr()));
                if (cudaGetLastError() != cudaSuccess)
                    return false;

                const uint32_t grid_q = uint32_t((chunk_queries.size() + kThreads - 1) / kThreads);
                evaluateOcclusionQueriesKernel<<<grid_q, kThreads, 0, stream>>>(
                    reinterpret_cast<const GpuViewSlot*>(d_slots.data_ptr()),
                    reinterpret_cast<const unsigned long long*>(d_depth_buf.data_ptr()),
                    reinterpret_cast<const GpuLocalQuery*>(d_queries.data_ptr()),
                    chunk_queries.size(),
                    d_out.ptr<uint8_t>());
                if (cudaGetLastError() != cudaSuccess)
                    return false;
            }

            if (cudaMemcpyAsync(out_occluded.data(), d_out.data_ptr(), queries.size(), cudaMemcpyDeviceToHost, stream) !=
                    cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                return false;
            }
            return true;
        } catch (const std::exception& e) {
            LOG_WARN("GPU rig occlusion batch fell back to CPU: %s", e.what());
            return false;
        }
    }
} // namespace lfs::slam
