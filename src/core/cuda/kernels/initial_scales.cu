/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda/initial_scales.hpp"
#include "core/cuda/morton.cuh"
#include "core/cuda/radix_sort.cuh"
#include "core/cuda_error.hpp"
#include "core/tensor/internal/cub_workspace.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include <algorithm>
#include <cub/device/device_select.cuh>
#include <cuda_runtime.h>
#include <limits>
#include <nvtx3/nvToolsExt.h>

namespace lfs::core::cuda {

    namespace {

        constexpr int kThreads = 256;
        constexpr uint32_t kLeafSize = 8;
        constexpr uint32_t kMaxLeaves = uint32_t{1} << 28;
        // Rows on each side of a point in Morton order that bound its neighbours before the tree walk.
        constexpr uint32_t kSeedRadius = 16;
        constexpr float kPercentile = 0.75f;
        // Morton grid bounds; far outliers clamp to its border so the dense region keeps its resolution.
        constexpr float kGridQuantile = 0.001f;

        struct Box {
            float low[3];
            float high[3];
        };

        unsigned blocks_for(const size_t count) {
            return static_cast<unsigned>((count + kThreads - 1) / kThreads);
        }

        // nanoflann's L2_Simple_Adaptor accumulation under FMA contraction. box_distance shares the
        // shape, and rounding is monotone, so a box never reports more than the distance to a point in it.
        __device__ __forceinline__ float squared_norm(const float dx, const float dy, const float dz) {
            return __fmaf_rn(dz, dz, __fmaf_rn(dy, dy, __fmul_rn(dx, dx)));
        }

        __device__ __forceinline__ float point_distance(const float4 p, const float4 q) {
            return squared_norm(__fsub_rn(p.x, q.x), __fsub_rn(p.y, q.y), __fsub_rn(p.z, q.z));
        }

        __device__ __forceinline__ float axis_gap(const float x, const float low, const float high) {
            return fmaxf(fmaxf(__fsub_rn(low, x), __fsub_rn(x, high)), 0.0f);
        }

        __device__ __forceinline__ float box_distance(const float4 p, const Box& b) {
            return squared_norm(axis_gap(p.x, b.low[0], b.high[0]),
                                axis_gap(p.y, b.low[1], b.high[1]),
                                axis_gap(p.z, b.low[2], b.high[2]));
        }

        struct IsFinite {
            __device__ bool operator()(const float x) const { return isfinite(x); }
        };

        __global__ void column_kernel(const float* __restrict__ means, float* __restrict__ column,
                                      const uint32_t n, const int axis) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n)
                column[i] = means[size_t{i} * 3 + axis];
        }

        __global__ void morton_kernel(const float* __restrict__ means, uint64_t* __restrict__ keys,
                                      uint32_t* __restrict__ rows, const uint32_t n,
                                      const float3 low, const float3 multiplier) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const float* p = means + size_t{i} * 3;
            keys[i] = morton_encode(morton_coordinate(p[0], low.x, multiplier.x),
                                    morton_coordinate(p[1], low.y, multiplier.y),
                                    morton_coordinate(p[2], low.z, multiplier.z));
            rows[i] = i;
        }

        __global__ void gather_kernel(const float* __restrict__ means, const uint32_t* __restrict__ order,
                                      float4* __restrict__ points, const uint32_t n) {
            const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n)
                return;
            const float* p = means + size_t{order[t]} * 3;
            points[t] = make_float4(p[0], p[1], p[2], 0.0f);
        }

        __global__ void leaf_boxes_kernel(const float4* __restrict__ points, Box* __restrict__ boxes,
                                          const uint32_t n, const uint32_t leaves) {
            const uint32_t leaf = blockIdx.x * blockDim.x + threadIdx.x;
            if (leaf >= leaves)
                return;
            Box box{{INFINITY, INFINITY, INFINITY}, {-INFINITY, -INFINITY, -INFINITY}};
            const uint32_t begin = leaf * kLeafSize;
            const uint32_t end = min(n, begin + kLeafSize);
            for (uint32_t row = begin; row < end; ++row) {
                const float4 p = points[row];
                box.low[0] = fminf(box.low[0], p.x);
                box.low[1] = fminf(box.low[1], p.y);
                box.low[2] = fminf(box.low[2], p.z);
                box.high[0] = fmaxf(box.high[0], p.x);
                box.high[1] = fmaxf(box.high[1], p.y);
                box.high[2] = fmaxf(box.high[2], p.z);
            }
            boxes[leaves + leaf] = box;
        }

        __global__ void parent_boxes_kernel(Box* __restrict__ boxes, const uint32_t first) {
            const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= first)
                return;
            const uint32_t node = first + t;
            Box box = boxes[node * 2];
            const Box right = boxes[node * 2 + 1];
            for (int axis = 0; axis < 3; ++axis) {
                box.low[axis] = fminf(box.low[axis], right.low[axis]);
                box.high[axis] = fmaxf(box.high[axis], right.high[axis]);
            }
            boxes[node] = box;
        }

        // Heap-ordered boxes: node 1 is the root, node k has children 2k and 2k + 1, and node
        // leaves + l bounds Morton rows [l * kLeafSize, (l + 1) * kLeafSize).
        __global__ void log_scale_kernel(const float4* __restrict__ points, const Box* __restrict__ boxes,
                                         const uint32_t* __restrict__ order, const uint32_t n,
                                         const uint32_t leaves, const float max_scale,
                                         float* __restrict__ scaling) {
            const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n)
                return;
            const float4 p = points[t];
            // Three smallest squared distances, the point itself included, ascending.
            float best[3] = {INFINITY, INFINITY, INFINITY};
            const auto consider = [&](const uint32_t row) {
                const float d = point_distance(p, points[row]);
                if (!(d < best[2]))
                    return;
                if (d < best[1]) {
                    best[2] = best[1];
                    if (d < best[0]) {
                        best[1] = best[0];
                        best[0] = d;
                    } else {
                        best[1] = d;
                    }
                } else {
                    best[2] = d;
                }
            };
            const uint32_t seed_begin = t > kSeedRadius ? t - kSeedRadius : 0;
            const uint32_t seed_end = min(n, t + kSeedRadius + 1);
            for (uint32_t row = seed_begin; row < seed_end; ++row)
                consider(row);

            // Depth-first with at most one deferred sibling per level; leaves sit at depth <= 28.
            uint32_t stack_nodes[32];
            float stack_distances[32];
            int top = 0;
            stack_nodes[top] = 1;
            stack_distances[top++] = 0.0f;
            while (top > 0) {
                --top;
                const uint32_t node = stack_nodes[top];
                if (!(stack_distances[top] < best[2]))
                    continue;
                if (node >= leaves) {
                    const uint32_t begin = (node - leaves) * kLeafSize;
                    const uint32_t end = min(n, begin + kLeafSize);
                    for (uint32_t row = begin; row < end; ++row) {
                        if (row < seed_begin || row >= seed_end)
                            consider(row);
                    }
                    continue;
                }
                const uint32_t left = node * 2;
                const float left_distance = box_distance(p, boxes[left]);
                const float right_distance = box_distance(p, boxes[left + 1]);
                const bool left_nearer = left_distance <= right_distance;
                const float near_distance = left_nearer ? left_distance : right_distance;
                const float far_distance = left_nearer ? right_distance : left_distance;
                if (far_distance < best[2]) {
                    stack_nodes[top] = left_nearer ? left + 1 : left;
                    stack_distances[top++] = far_distance;
                }
                if (near_distance < best[2]) {
                    stack_nodes[top] = left_nearer ? left : left + 1;
                    stack_distances[top++] = near_distance;
                }
            }

            const float dist = __fmul_rn(__fadd_rn(__fsqrt_rn(best[1]), __fsqrt_rn(best[2])), 0.25f);
            const float clamped = dist < 1e-3f ? 1e-3f : (max_scale < dist ? max_scale : dist);
            const float log_scale = static_cast<float>(log(static_cast<double>(clamped)));
            float* out = scaling + size_t{order[t]} * 3;
            out[0] = log_scale;
            out[1] = log_scale;
            out[2] = log_scale;
        }

        __global__ void mean_knn_kernel(const float4* __restrict__ points, const Box* __restrict__ boxes,
                                        const uint32_t* __restrict__ order, const uint32_t n,
                                        const uint32_t leaves, float* __restrict__ out_distances) {
            const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n)
                return;
            const float4 p = points[t];
            // Four smallest squared distances, the point itself included, ascending.
            float best[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
            const auto consider = [&](const uint32_t row) {
                const float d = point_distance(p, points[row]);
                if (!(d < best[3]))
                    return;
                if (d < best[2]) {
                    best[3] = best[2];
                    if (d < best[1]) {
                        best[2] = best[1];
                        if (d < best[0]) {
                            best[1] = best[0];
                            best[0] = d;
                        } else {
                            best[1] = d;
                        }
                    } else {
                        best[2] = d;
                    }
                } else {
                    best[3] = d;
                }
            };
            const uint32_t seed_begin = t > kSeedRadius ? t - kSeedRadius : 0;
            const uint32_t seed_end = min(n, t + kSeedRadius + 1);
            for (uint32_t row = seed_begin; row < seed_end; ++row)
                consider(row);

            uint32_t stack_nodes[32];
            float stack_distances[32];
            int top = 0;
            stack_nodes[top] = 1;
            stack_distances[top++] = 0.0f;
            while (top > 0) {
                --top;
                const uint32_t node = stack_nodes[top];
                if (!(stack_distances[top] < best[3]))
                    continue;
                if (node >= leaves) {
                    const uint32_t begin = (node - leaves) * kLeafSize;
                    const uint32_t end = min(n, begin + kLeafSize);
                    for (uint32_t row = begin; row < end; ++row) {
                        if (row < seed_begin || row >= seed_end)
                            consider(row);
                    }
                    continue;
                }
                const uint32_t left = node * 2;
                const float left_distance = box_distance(p, boxes[left]);
                const float right_distance = box_distance(p, boxes[left + 1]);
                const bool left_nearer = left_distance <= right_distance;
                const float near_distance = left_nearer ? left_distance : right_distance;
                const float far_distance = left_nearer ? right_distance : left_distance;
                if (far_distance < best[3]) {
                    stack_nodes[top] = left_nearer ? left + 1 : left;
                    stack_distances[top++] = far_distance;
                }
                if (near_distance < best[3]) {
                    stack_nodes[top] = left_nearer ? left : left + 1;
                    stack_distances[top++] = near_distance;
                }
            }

            float sum_dist = 0.0f;
            int valid_neighbors = 0;
            const uint32_t limit = min(n, 4u);
            for (uint32_t j = 0; j < limit && valid_neighbors < 3; ++j) {
                if (isfinite(best[j]) && best[j] > 1e-8f) {
                    sum_dist += __fsqrt_rn(best[j]);
                    ++valid_neighbors;
                }
            }
            out_distances[order[t]] = valid_neighbors > 0 ? (sum_dist / static_cast<float>(valid_neighbors)) : 0.01f;
        }

        struct FiniteAxes {
            bool complete = true;
            float grid_low[3]{};
            float grid_high[3]{};
            float half_extent[3]{};
        };

        // Morton grid bounds and half the central kPercentile range of every finite axis.
        FiniteAxes finite_axes(const float* means, const uint32_t n, const cudaStream_t stream) {
            const size_t count = n;
            auto column = Tensor::empty({count}, Device::CUDA);
            auto finite = Tensor::empty({count}, Device::CUDA);
            auto sorted = Tensor::empty({count}, Device::CUDA);
            auto selected = Tensor::empty({1}, Device::CUDA, DataType::Int32);
            FiniteAxes axes;
            for (int axis = 0; axis < 3; ++axis) {
                column_kernel<<<blocks_for(count), kThreads, 0, stream>>>(means, column.ptr<float>(), n, axis);
                LFS_CUDA_CHECK_MSG(cudaGetLastError(), "initial scale axis extraction");
                tensor_ops::run_cub_operation("cub::DeviceSelect::If", stream, [&](void* workspace, size_t& bytes) {
                    return cub::DeviceSelect::If(workspace, bytes, column.ptr<float>(), finite.ptr<float>(),
                                                 selected.ptr<int>(), static_cast<int>(n), IsFinite{}, stream);
                });
                int len = 0;
                LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(&len, selected.ptr<int>(), sizeof(int), cudaMemcpyDeviceToHost, stream),
                                   "initial scale finite count readback");
                LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "initial scale finite count sync");
                if (len == 0) {
                    axes.complete = false;
                    return axes;
                }
                tensor_ops::run_cub_operation("cub::DeviceRadixSort::SortKeys", stream, [&](void* workspace, size_t& bytes) {
                    return lfs::core::cuda::DeviceRadixSort::SortKeys(workspace, bytes, finite.ptr<float>(), sorted.ptr<float>(),
                                                                      len, 0, 32, stream);
                });
                const auto size = static_cast<size_t>(len);
                const auto quantile = [size](const float fraction) {
                    return std::min(size - 1, static_cast<size_t>(fraction * static_cast<float>(size)));
                };
                const size_t picks[4] = {quantile((1.0f - kPercentile) / 2.0f), quantile((1.0f + kPercentile) / 2.0f),
                                         quantile(kGridQuantile), quantile(1.0f - kGridQuantile)};
                float picked[4];
                for (int k = 0; k < 4; ++k) {
                    LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(&picked[k], sorted.ptr<float>() + picks[k], sizeof(float),
                                                       cudaMemcpyDeviceToHost, stream),
                                       "initial scale quantile readback");
                }
                LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "initial scale quantile sync");
                axes.half_extent[axis] = (picked[1] - picked[0]) * 0.5f;
                axes.grid_low[axis] = picked[2];
                axes.grid_high[axis] = picked[3];
            }
            return axes;
        }

        // Rows of `means` in Morton order over the grid bounds.
        Tensor morton_order(const float* means, const uint32_t n, const FiniteAxes& axes, const cudaStream_t stream) {
            const size_t count = n;
            auto keys = Tensor::empty({count}, Device::CUDA, DataType::Int64);
            auto sorted_keys = Tensor::empty({count}, Device::CUDA, DataType::Int64);
            auto rows = Tensor::empty({count}, Device::CUDA, DataType::Int32);
            auto order = Tensor::empty({count}, Device::CUDA, DataType::Int32);
            const float3 low = make_float3(axes.grid_low[0], axes.grid_low[1], axes.grid_low[2]);
            const float3 multiplier = make_float3(morton_multiplier(axes.grid_high[0] - axes.grid_low[0]),
                                                  morton_multiplier(axes.grid_high[1] - axes.grid_low[1]),
                                                  morton_multiplier(axes.grid_high[2] - axes.grid_low[2]));
            auto* const key_in = reinterpret_cast<uint64_t*>(keys.ptr<int64_t>());
            auto* const key_out = reinterpret_cast<uint64_t*>(sorted_keys.ptr<int64_t>());
            auto* const row_in = reinterpret_cast<uint32_t*>(rows.ptr<int32_t>());
            auto* const row_out = reinterpret_cast<uint32_t*>(order.ptr<int32_t>());
            morton_kernel<<<blocks_for(count), kThreads, 0, stream>>>(means, key_in, row_in, n, low, multiplier);
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "initial scale Morton keys");
            tensor_ops::run_cub_operation("cub::DeviceRadixSort::SortPairs", stream, [&](void* workspace, size_t& bytes) {
                return lfs::core::cuda::DeviceRadixSort::SortPairs(workspace, bytes, key_in, key_out, row_in, row_out,
                                                                   static_cast<int>(n), 0, 63, stream);
            });
            return order;
        }

        void knn_log_scales(const float* means, const uint32_t n, const FiniteAxes& axes,
                            float* scaling, const cudaStream_t stream) {
            float extents[3] = {axes.half_extent[0], axes.half_extent[1], axes.half_extent[2]};
            std::sort(extents, extents + 3);
            const float median_size = std::max(extents[1] * 2.0f, 0.01f);
            const float max_scale = median_size * 0.1f;

            const auto order = morton_order(means, n, axes, stream);
            const auto* const rows = reinterpret_cast<const uint32_t*>(order.ptr<int32_t>());
            uint32_t leaves = 1;
            while (leaves < (n + kLeafSize - 1) / kLeafSize)
                leaves *= 2;
            LFS_ASSERT(leaves <= kMaxLeaves);

            const size_t count = n;
            auto points_storage = Tensor::empty({count * 4}, Device::CUDA);
            auto boxes_storage = Tensor::empty({size_t{leaves} * 2 * sizeof(Box) / sizeof(float)}, Device::CUDA);
            auto* const points = reinterpret_cast<float4*>(points_storage.ptr<float>());
            auto* const boxes = reinterpret_cast<Box*>(boxes_storage.ptr<float>());

            gather_kernel<<<blocks_for(count), kThreads, 0, stream>>>(means, rows, points, n);
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "initial scale gather");
            leaf_boxes_kernel<<<blocks_for(leaves), kThreads, 0, stream>>>(points, boxes, n, leaves);
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "initial scale leaf boxes");
            for (uint32_t first = leaves / 2; first > 0; first /= 2) {
                parent_boxes_kernel<<<blocks_for(first), kThreads, 0, stream>>>(boxes, first);
                LFS_CUDA_CHECK_MSG(cudaGetLastError(), "initial scale parent boxes");
            }
            log_scale_kernel<<<blocks_for(count), kThreads, 0, stream>>>(points, boxes, rows, n, leaves, max_scale, scaling);
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "initial scale nearest neighbours");
        }

    } // namespace

    void mrnf_knn_log_scales(const Tensor& means, Tensor& scaling) {
        LFS_ASSERT(means.device() == Device::CUDA && means.dtype() == DataType::Float32);
        LFS_ASSERT(means.ndim() == 2 && means.size(1) == 3 && means.is_contiguous());
        LFS_ASSERT(scaling.device() == Device::CUDA && scaling.dtype() == DataType::Float32);
        LFS_ASSERT(scaling.ndim() == 2 && scaling.size(0) == means.size(0) && scaling.size(1) == 3 && scaling.is_contiguous());
        LFS_ASSERT_MSG(means.size(0) >= 3 && means.size(0) <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "initial scales need between 3 and INT_MAX points");

        nvtxRangePush("mrnf_knn_log_scales");
        const cudaStream_t stream = scaling.stream();
        const CUDAStreamGuard stream_guard(stream);
        means.sync_to_stream(stream);
        const auto n = static_cast<uint32_t>(means.size(0));
        const auto axes = finite_axes(means.ptr<float>(), n, stream);
        if (axes.complete)
            knn_log_scales(means.ptr<float>(), n, axes, scaling.ptr<float>(), stream);
        else
            scaling.zero_();
        nvtxRangePop();
    }

    void mean_knn_distances(const Tensor& means, Tensor& out_distances) {
        LFS_ASSERT(means.device() == Device::CUDA && means.dtype() == DataType::Float32);
        LFS_ASSERT(means.ndim() == 2 && means.size(1) == 3 && means.is_contiguous());
        LFS_ASSERT(out_distances.device() == Device::CUDA && out_distances.dtype() == DataType::Float32);
        LFS_ASSERT(out_distances.ndim() == 1 && out_distances.size(0) == means.size(0) &&
                   out_distances.is_contiguous());
        const size_t count = means.size(0);
        if (count <= 1) {
            out_distances.fill_(0.01f);
            return;
        }
        LFS_ASSERT_MSG(count <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "mean_knn_distances supports up to INT_MAX points");

        nvtxRangePush("mean_knn_distances");
        const cudaStream_t stream = out_distances.stream();
        const CUDAStreamGuard stream_guard(stream);
        means.sync_to_stream(stream);
        const auto n = static_cast<uint32_t>(count);
        const auto axes = finite_axes(means.ptr<float>(), n, stream);
        if (!axes.complete) {
            out_distances.fill_(0.01f);
            nvtxRangePop();
            return;
        }

        const auto order = morton_order(means.ptr<float>(), n, axes, stream);
        const auto* const rows = reinterpret_cast<const uint32_t*>(order.ptr<int32_t>());
        uint32_t leaves = 1;
        while (leaves < (n + kLeafSize - 1) / kLeafSize)
            leaves *= 2;
        LFS_ASSERT(leaves <= kMaxLeaves);

        auto points_storage = Tensor::empty({count * 4}, Device::CUDA);
        auto boxes_storage = Tensor::empty({size_t{leaves} * 2 * sizeof(Box) / sizeof(float)}, Device::CUDA);
        auto* const points = reinterpret_cast<float4*>(points_storage.ptr<float>());
        auto* const boxes = reinterpret_cast<Box*>(boxes_storage.ptr<float>());

        gather_kernel<<<blocks_for(count), kThreads, 0, stream>>>(means.ptr<float>(), rows, points, n);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "mean_knn gather");
        leaf_boxes_kernel<<<blocks_for(leaves), kThreads, 0, stream>>>(points, boxes, n, leaves);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "mean_knn leaf boxes");
        for (uint32_t first = leaves / 2; first > 0; first /= 2) {
            parent_boxes_kernel<<<blocks_for(first), kThreads, 0, stream>>>(boxes, first);
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "mean_knn parent boxes");
        }
        mean_knn_kernel<<<blocks_for(count), kThreads, 0, stream>>>(
            points, boxes, rows, n, leaves, out_distances.ptr<float>());
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "mean_knn nearest neighbours");
        nvtxRangePop();
    }

    namespace {

        // Smallest eigenvector + local planarity/linearity + principal axis of a 3x3 symmetric matrix via cyclic Jacobi.
        __device__ float3 smallest_eigenvector_sym3x3(
            float a00, float a01, float a02,
            float a11, float a12, float a22,
            float& out_planarity,
            float& out_linearity,
            float3& out_major_axis) {
            float A[3][3] = {
                {a00, a01, a02},
                {a01, a11, a12},
                {a02, a12, a22},
            };
            float V[3][3] = {
                {1.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0.0f},
                {0.0f, 0.0f, 1.0f},
            };
            constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
            for (int sweep = 0; sweep < 6; ++sweep) {
                for (int pair = 0; pair < 3; ++pair) {
                    const int p = pairs[pair][0];
                    const int q = pairs[pair][1];
                    const float apq = A[p][q];
                    if (fabsf(apq) <= 1e-12f)
                        continue;
                    const float tau = (A[q][q] - A[p][p]) / (2.0f * apq);
                    const float t = (tau >= 0.0f ? 1.0f : -1.0f) / (fabsf(tau) + sqrtf(1.0f + tau * tau));
                    const float c = rsqrtf(1.0f + t * t);
                    const float s = t * c;
                    const float app = A[p][p];
                    const float aqq = A[q][q];
                    A[p][p] = app - t * apq;
                    A[q][q] = aqq + t * apq;
                    A[p][q] = A[q][p] = 0.0f;
                    const int r = 3 - p - q;
                    const float arp = A[r][p];
                    const float arq = A[r][q];
                    A[r][p] = A[p][r] = c * arp - s * arq;
                    A[r][q] = A[q][r] = s * arp + c * arq;
                    for (int k = 0; k < 3; ++k) {
                        const float vkp = V[k][p];
                        const float vkq = V[k][q];
                        V[k][p] = c * vkp - s * vkq;
                        V[k][q] = s * vkp + c * vkq;
                    }
                }
            }
            const float d0 = fmaxf(A[0][0], 0.0f);
            const float d1 = fmaxf(A[1][1], 0.0f);
            const float d2 = fmaxf(A[2][2], 0.0f);
            int min_col = 0;
            float lam0 = d0;
            if (d1 < lam0) {
                min_col = 1;
                lam0 = d1;
            }
            if (d2 < lam0) {
                min_col = 2;
                lam0 = d2;
            }
            int max_col = (min_col == 0) ? 1 : 0;
            float lam2 = (max_col == 0) ? d0 : d1;
            for (int c = 0; c < 3; ++c) {
                if (c == min_col)
                    continue;
                const float dc = (c == 0) ? d0 : ((c == 1) ? d1 : d2);
                if (dc > lam2) {
                    max_col = c;
                    lam2 = dc;
                }
            }
            const int mid_col = 3 - min_col - max_col;
            const float lam1 = (mid_col == 0) ? d0 : ((mid_col == 1) ? d1 : d2);
            const float lam_sum = lam0 + lam1 + lam2;
            const float s0 = sqrtf(lam0);
            const float s1 = sqrtf(lam1);
            const float s2 = sqrtf(lam2);
            // Livox-calibrated Demantke planarity gate (K=32): require a2D > a3D (non-volumetric),
            // s1 >= 0.25*s2 (non-1D while allowing wall corners/border strips), and surface
            // variation lam0 / sum(lam) < 0.065 (rejects 30%-thick foliage whose local K=32 sv p10
            // is ~0.14 while accepting real Livox Mid-360 walls/asphalt with ~1.8cm range noise).
            float score = 0.0f;
            if (s2 > 1e-6f && s1 > 1e-6f && lam_sum > 1e-12f) {
                const float inv_s2 = 1.0f / s2;
                const float a2D = (s1 - s0) * inv_s2;
                const float a3D = s0 * inv_s2;
                const float sv = lam0 / lam_sum;
                if (a2D > a3D && s1 >= 0.25f * s2 && sv < 0.065f) {
                    score = fminf(fmaxf(1.0f - lam0 / fmaxf(lam1, 1e-10f), 0.0f), 1.0f);
                }
            }
            out_planarity = score;
            out_linearity = (lam2 > 1e-10f)
                                ? fminf(fmaxf((lam2 - lam1) / lam2, 0.0f), 1.0f)
                                : 0.0f;
            const float mx = V[0][max_col];
            const float my = V[1][max_col];
            const float mz = V[2][max_col];
            const float inv_m = rsqrtf(fmaxf(mx * mx + my * my + mz * mz, 1e-12f));
            out_major_axis = make_float3(mx * inv_m, my * inv_m, mz * inv_m);
            const float nx = V[0][min_col];
            const float ny = V[1][min_col];
            const float nz = V[2][min_col];
            const float inv = rsqrtf(fmaxf(nx * nx + ny * ny + nz * nz, 1e-12f));
            return make_float3(nx * inv, ny * inv, nz * inv);
        }

        __global__ void knn_pca_normals_kernel(
            const float4* __restrict__ points,
            const Box* __restrict__ boxes,
            const uint32_t* __restrict__ order,
            const uint32_t n,
            const uint32_t leaves,
            float* __restrict__ out_normals,
            float* __restrict__ out_planarity,
            float* __restrict__ out_linearity,
            float* __restrict__ out_major_axis) {
            const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= n)
                return;
            constexpr int K = 32; // self + 31 nearest neighbors: halves Livox range-noise sv on flat walls while rejecting 3D foliage
            const float4 p = points[t];
            float best_d[K];
            uint32_t best_row[K];
            for (int k = 0; k < K; ++k) {
                best_d[k] = INFINITY;
                best_row[k] = t;
            }
            const auto consider = [&](const uint32_t row) {
                const float d = point_distance(p, points[row]);
                if (!(d < best_d[K - 1]))
                    return;
                int pos = K - 1;
                while (pos > 0 && d < best_d[pos - 1]) {
                    best_d[pos] = best_d[pos - 1];
                    best_row[pos] = best_row[pos - 1];
                    --pos;
                }
                best_d[pos] = d;
                best_row[pos] = row;
            };

            const uint32_t seed_begin = t > kSeedRadius ? t - kSeedRadius : 0;
            const uint32_t seed_end = min(n, t + kSeedRadius + 1);
            for (uint32_t row = seed_begin; row < seed_end; ++row)
                consider(row);

            uint32_t stack_nodes[32];
            float stack_distances[32];
            int top = 0;
            stack_nodes[top] = 1;
            stack_distances[top++] = 0.0f;
            while (top > 0) {
                --top;
                const uint32_t node = stack_nodes[top];
                if (!(stack_distances[top] < best_d[K - 1]))
                    continue;
                if (node >= leaves) {
                    const uint32_t begin = (node - leaves) * kLeafSize;
                    const uint32_t end = min(n, begin + kLeafSize);
                    for (uint32_t row = begin; row < end; ++row) {
                        if (row < seed_begin || row >= seed_end)
                            consider(row);
                    }
                    continue;
                }
                const uint32_t left = node * 2;
                const float left_distance = box_distance(p, boxes[left]);
                const float right_distance = box_distance(p, boxes[left + 1]);
                const bool left_nearer = left_distance <= right_distance;
                const float near_distance = left_nearer ? left_distance : right_distance;
                const float far_distance = left_nearer ? right_distance : left_distance;
                if (far_distance < best_d[K - 1]) {
                    stack_nodes[top] = left_nearer ? left + 1 : left;
                    stack_distances[top++] = far_distance;
                }
                if (near_distance < best_d[K - 1]) {
                    stack_nodes[top] = left_nearer ? left : left + 1;
                    stack_distances[top++] = near_distance;
                }
            }

            float mx = 0.0f, my = 0.0f, mz = 0.0f;
            int cnt = 0;
            for (int k = 0; k < K; ++k) {
                if (!isfinite(best_d[k]))
                    continue;
                const float4 q = points[best_row[k]];
                mx += q.x;
                my += q.y;
                mz += q.z;
                ++cnt;
            }
            float3 normal = make_float3(0.0f, 1.0f, 0.0f);
            float3 major_axis = make_float3(0.0f, 0.0f, 1.0f);
            float planarity = 0.0f;
            float linearity = 0.0f;
            if (cnt >= 3) {
                const float inv_c = 1.0f / static_cast<float>(cnt);
                mx *= inv_c;
                my *= inv_c;
                mz *= inv_c;
                float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f;
                float c11 = 0.0f, c12 = 0.0f, c22 = 0.0f;
                for (int k = 0; k < K; ++k) {
                    if (!isfinite(best_d[k]))
                        continue;
                    const float4 q = points[best_row[k]];
                    const float dx = q.x - mx;
                    const float dy = q.y - my;
                    const float dz = q.z - mz;
                    c00 += dx * dx;
                    c01 += dx * dy;
                    c02 += dx * dz;
                    c11 += dy * dy;
                    c12 += dy * dz;
                    c22 += dz * dz;
                }
                if (c00 + c11 + c22 > 1e-12f) {
                    normal = smallest_eigenvector_sym3x3(
                        c00, c01, c02, c11, c12, c22, planarity, linearity, major_axis);
                }
            }
            const size_t dst = static_cast<size_t>(order[t]);
            float* out = out_normals + dst * 3;
            out[0] = normal.x;
            out[1] = normal.y;
            out[2] = normal.z;
            if (out_planarity != nullptr) {
                out_planarity[dst] = planarity;
            }
            if (out_linearity != nullptr) {
                out_linearity[dst] = linearity;
            }
            if (out_major_axis != nullptr) {
                float* mout = out_major_axis + dst * 3;
                mout[0] = major_axis.x;
                mout[1] = major_axis.y;
                mout[2] = major_axis.z;
            }
        }

        __device__ __forceinline__ float4 shortest_arc_z_to_unit(const float ux, const float uy, const float uz) {
            if (uz > -0.99999f) {
                const float one_plus_z = 1.0f + uz;
                const float q_inv = rsqrtf(2.0f * one_plus_z);
                return make_float4(one_plus_z * q_inv, -uy * q_inv, ux * q_inv, 0.0f);
            }
            return make_float4(0.0f, 1.0f, 0.0f, 0.0f);
        }

        __global__ void init_flat_surfels_kernel(
            const float* __restrict__ normals,
            const float* __restrict__ fallback_normals,
            const float* __restrict__ planarity,
            const float* __restrict__ linearity,
            const float* __restrict__ major_axis,
            float* __restrict__ scaling,
            float* __restrict__ rotation,
            const uint32_t n,
            const float log_tangent_mult,
            const float log_flat_ratio,
            const float min_log_scale,
            const bool prefer_planar_over_rod) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;

            const float s_base = scaling[size_t{i} * 3 + 0];
            const float s_tan = fmaxf(s_base + log_tangent_mult, min_log_scale);

            if (planarity != nullptr && linearity != nullptr && major_axis != nullptr) {
                const float lin = linearity[i];
                const float plan = planarity[i];
                // In non-LiDAR SfM mode (prefer_planar_over_rod=true), avoid misclassifying
                // anisotropically sampled planar surfaces (planarity >= 0.75) as 1D rods;
                // LiDAR preserves its existing linearity precedence.
                const bool suppress_rod_for_plane =
                    prefer_planar_over_rod && isfinite(plan) && plan >= 0.75f;
                if (isfinite(lin) && lin >= 0.60f && !suppress_rod_for_plane) {
                    // 1D linear structure (wrought-iron bar, pole, cable): needle aligned to major axis (+Z).
                    const float s_perp = fminf(s_tan, fmaxf(s_tan + logf(0.25f), min_log_scale));
                    scaling[size_t{i} * 3 + 0] = s_perp;
                    scaling[size_t{i} * 3 + 1] = s_perp;
                    scaling[size_t{i} * 3 + 2] = s_tan;
                    float4 q = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
                    const float ax = major_axis[size_t{i} * 3 + 0];
                    const float ay = major_axis[size_t{i} * 3 + 1];
                    const float az = major_axis[size_t{i} * 3 + 2];
                    const float a2 = ax * ax + ay * ay + az * az;
                    if (isfinite(a2) && a2 > 0.0625f) {
                        const float inv = rsqrtf(a2);
                        q = shortest_arc_z_to_unit(ax * inv, ay * inv, az * inv);
                    }
                    rotation[size_t{i} * 4 + 0] = q.x;
                    rotation[size_t{i} * 4 + 1] = q.y;
                    rotation[size_t{i} * 4 + 2] = q.z;
                    rotation[size_t{i} * 4 + 3] = q.w;
                    return;
                }
                if (!(isfinite(plan) && plan >= 0.65f)) {
                    // Non-planar, non-linear (foliage, ornament, corners): isotropic MRNF-native init.
                    scaling[size_t{i} * 3 + 0] = s_tan;
                    scaling[size_t{i} * 3 + 1] = s_tan;
                    scaling[size_t{i} * 3 + 2] = s_tan;
                    rotation[size_t{i} * 4 + 0] = 1.0f;
                    rotation[size_t{i} * 4 + 1] = 0.0f;
                    rotation[size_t{i} * 4 + 2] = 0.0f;
                    rotation[size_t{i} * 4 + 3] = 0.0f;
                    return;
                }
            }

            const float s_nrm = fmaxf(s_tan + log_flat_ratio, min_log_scale);
            scaling[size_t{i} * 3 + 0] = s_tan;
            scaling[size_t{i} * 3 + 1] = s_tan;
            scaling[size_t{i} * 3 + 2] = s_nrm;

            float4 q = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
            auto align_from = [&](const float* src) -> bool {
                if (src == nullptr)
                    return false;
                const float nx = src[size_t{i} * 3 + 0];
                const float ny = src[size_t{i} * 3 + 1];
                const float nz = src[size_t{i} * 3 + 2];
                const float norm2 = nx * nx + ny * ny + nz * nz;
                if (isfinite(norm2) && norm2 > 0.0625f) {
                    const float inv = rsqrtf(norm2);
                    // Shortest-arc quaternion mapping local +Z = (0, 0, 1) to unit normal u:
                    // R(q)[:, 2] == u exactly under wxyz convention.
                    q = shortest_arc_z_to_unit(nx * inv, ny * inv, nz * inv);
                    return true;
                }
                return false;
            };
            if (!align_from(normals)) {
                (void)align_from(fallback_normals);
            }
            rotation[size_t{i} * 4 + 0] = q.x;
            rotation[size_t{i} * 4 + 1] = q.y;
            rotation[size_t{i} * 4 + 2] = q.z;
            rotation[size_t{i} * 4 + 3] = q.w;
        }

        __global__ void enforce_flat_scales_kernel(
            float* __restrict__ scaling,
            const bool* __restrict__ frozen_mask,
            const size_t frozen_size,
            const bool* __restrict__ active_mask,
            const size_t active_size,
            const size_t n,
            const float log_max_ratio,
            const float min_log_scale,
            const bool skip_rods_and_isotropic) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            if (frozen_mask != nullptr && i < frozen_size && frozen_mask[i])
                return;
            if (active_mask != nullptr && (i >= active_size || !active_mask[i]))
                return;

            float* s = scaling + i * 3;
            const float s0 = s[0];
            const float s1 = s[1];
            const float s2 = s[2];
            if (!isfinite(s0) || !isfinite(s1) || !isfinite(s2))
                return;

            int min_ax = 0;
            float s_min = s0;
            float s_a = s1;
            float s_b = s2;
            if (s1 < s_min) {
                min_ax = 1;
                s_min = s1;
                s_a = s0;
                s_b = s2;
            }
            if (s2 < s_min) {
                min_ax = 2;
                s_min = s2;
                s_a = s0;
                s_b = s1;
            }
            const float s_mid = fminf(s_a, s_b);
            if (skip_rods_and_isotropic) {
                const float s_max = fmaxf(s_a, s_b);
                // Spare 1D rods/needles (s_max / s_mid >= 2.5) and any isotropic or prolate
                // Gaussian whose two minor axes are nearly equal (s_mid / s_min < 1.25, e.g.
                // spheres (1,1,1) and prolate rods (2,1,1)) so flattening never picks an
                // arbitrary minor axis and only constrains genuine oblate surface disks.
                constexpr float kLogRodRatio = 0.91629073f; // log(2.5f)
                constexpr float kLogIsoRatio = 0.22314355f; // log(1.25f)
                if ((s_max - s_mid) >= kLogRodRatio || (s_mid - s_min) < kLogIsoRatio)
                    return;
            }
            const float cap = fmaxf(s_mid + log_max_ratio, min_log_scale);
            if (s_min > cap) {
                s[min_ax] = cap;
            }
        }

        __global__ void sanitize_live_rotations_kernel(
            float* __restrict__ rotation,
            const bool* __restrict__ frozen_mask,
            const size_t frozen_size,
            const bool* __restrict__ deleted_mask,
            const size_t deleted_size,
            const size_t count) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            if (frozen_mask != nullptr && i < frozen_size && frozen_mask[i])
                return;
            if (deleted_mask != nullptr && i < deleted_size && deleted_mask[i])
                return;

            float* q = rotation + i * 4;
            const float q0 = q[0];
            const float q1 = q[1];
            const float q2 = q[2];
            const float q3 = q[3];
            const float qmax = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
            if (!isfinite(q0) || !isfinite(q1) || !isfinite(q2) || !isfinite(q3) || qmax <= 1e-6f) {
                q[0] = 1.0f;
                q[1] = 0.0f;
                q[2] = 0.0f;
                q[3] = 0.0f;
                return;
            }
            if (qmax > 4.0f || qmax < 0.25f) {
                const float inv_max = 1.0f / qmax;
                const float s0 = q0 * inv_max;
                const float s1 = q1 * inv_max;
                const float s2 = q2 * inv_max;
                const float s3 = q3 * inv_max;
                const float inv_norm = rsqrtf(fmaxf(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3, 1e-12f));
                q[0] = s0 * inv_norm;
                q[1] = s1 * inv_norm;
                q[2] = s2 * inv_norm;
                q[3] = s3 * inv_norm;
            }
        }

    } // namespace

    void estimate_knn_normals(
        const Tensor& means,
        Tensor& out_normals,
        Tensor* out_planarity,
        Tensor* out_linearity,
        Tensor* out_major_axis) {
        LFS_ASSERT(means.device() == Device::CUDA && means.dtype() == DataType::Float32);
        LFS_ASSERT(means.ndim() == 2 && means.size(1) == 3 && means.is_contiguous());
        LFS_ASSERT(out_normals.device() == Device::CUDA && out_normals.dtype() == DataType::Float32);
        LFS_ASSERT(out_normals.ndim() == 2 && out_normals.size(0) == means.size(0) &&
                   out_normals.size(1) == 3 && out_normals.is_contiguous());
        float* planarity_ptr = nullptr;
        if (out_planarity != nullptr) {
            LFS_ASSERT(out_planarity->device() == Device::CUDA && out_planarity->dtype() == DataType::Float32);
            LFS_ASSERT(out_planarity->ndim() == 1 && out_planarity->size(0) == means.size(0) &&
                       out_planarity->is_contiguous());
            planarity_ptr = out_planarity->ptr<float>();
        }
        float* linearity_ptr = nullptr;
        if (out_linearity != nullptr) {
            LFS_ASSERT(out_linearity->device() == Device::CUDA && out_linearity->dtype() == DataType::Float32);
            LFS_ASSERT(out_linearity->ndim() == 1 && out_linearity->size(0) == means.size(0) &&
                       out_linearity->is_contiguous());
            linearity_ptr = out_linearity->ptr<float>();
        }
        float* major_axis_ptr = nullptr;
        if (out_major_axis != nullptr) {
            LFS_ASSERT(out_major_axis->device() == Device::CUDA && out_major_axis->dtype() == DataType::Float32);
            LFS_ASSERT(out_major_axis->ndim() == 2 && out_major_axis->size(0) == means.size(0) &&
                       out_major_axis->size(1) == 3 && out_major_axis->is_contiguous());
            major_axis_ptr = out_major_axis->ptr<float>();
        }
        const size_t count = means.size(0);
        if (count < 3) {
            out_normals.zero_();
            if (count > 0)
                out_normals.slice(1, 1, 2).fill_(1.0f);
            if (out_planarity != nullptr)
                out_planarity->zero_();
            if (out_linearity != nullptr)
                out_linearity->zero_();
            if (out_major_axis != nullptr) {
                out_major_axis->zero_();
                if (count > 0)
                    out_major_axis->slice(1, 2, 3).fill_(1.0f);
            }
            return;
        }
        LFS_ASSERT_MSG(count <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "estimate_knn_normals supports up to INT_MAX points");

        nvtxRangePush("estimate_knn_normals");
        const cudaStream_t stream = out_normals.stream();
        const CUDAStreamGuard stream_guard(stream);
        means.sync_to_stream(stream);
        if (out_planarity != nullptr)
            out_planarity->set_stream(stream);
        if (out_linearity != nullptr)
            out_linearity->set_stream(stream);
        if (out_major_axis != nullptr)
            out_major_axis->set_stream(stream);
        const auto n = static_cast<uint32_t>(count);
        const auto axes = finite_axes(means.ptr<float>(), n, stream);
        if (!axes.complete) {
            out_normals.zero_();
            out_normals.slice(1, 1, 2).fill_(1.0f);
            if (out_planarity != nullptr)
                out_planarity->zero_();
            if (out_linearity != nullptr)
                out_linearity->zero_();
            if (out_major_axis != nullptr) {
                out_major_axis->zero_();
                out_major_axis->slice(1, 2, 3).fill_(1.0f);
            }
            nvtxRangePop();
            return;
        }

        const auto order = morton_order(means.ptr<float>(), n, axes, stream);
        const auto* const rows = reinterpret_cast<const uint32_t*>(order.ptr<int32_t>());
        uint32_t leaves = 1;
        while (leaves < (n + kLeafSize - 1) / kLeafSize)
            leaves *= 2;
        LFS_ASSERT(leaves <= kMaxLeaves);

        auto points_storage = Tensor::empty({count * 4}, Device::CUDA);
        auto boxes_storage = Tensor::empty({size_t{leaves} * 2 * sizeof(Box) / sizeof(float)}, Device::CUDA);
        auto* const points = reinterpret_cast<float4*>(points_storage.ptr<float>());
        auto* const boxes = reinterpret_cast<Box*>(boxes_storage.ptr<float>());

        gather_kernel<<<blocks_for(count), kThreads, 0, stream>>>(means.ptr<float>(), rows, points, n);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "knn normals gather");
        leaf_boxes_kernel<<<blocks_for(leaves), kThreads, 0, stream>>>(points, boxes, n, leaves);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "knn normals leaf boxes");
        for (uint32_t first = leaves / 2; first > 0; first /= 2) {
            parent_boxes_kernel<<<blocks_for(first), kThreads, 0, stream>>>(boxes, first);
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "knn normals parent boxes");
        }
        knn_pca_normals_kernel<<<blocks_for(count), kThreads, 0, stream>>>(
            points, boxes, rows, n, leaves, out_normals.ptr<float>(), planarity_ptr, linearity_ptr, major_axis_ptr);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "knn pca normals");
        nvtxRangePop();
    }

    void init_flat_surfel_rotations_and_scales(
        const Tensor& means,
        const Tensor& normals,
        Tensor& scaling,
        Tensor& rotation,
        const float flat_ratio,
        const float tangent_scale_mult,
        const float min_scale,
        const bool geometry_adaptive,
        const bool prefer_planar_over_rod) {
        LFS_ASSERT(scaling.device() == Device::CUDA && scaling.dtype() == DataType::Float32);
        LFS_ASSERT(scaling.ndim() == 2 && scaling.size(1) == 3 && scaling.is_contiguous());
        LFS_ASSERT(rotation.device() == Device::CUDA && rotation.dtype() == DataType::Float32);
        LFS_ASSERT(rotation.ndim() == 2 && rotation.size(0) == scaling.size(0) &&
                   rotation.size(1) == 4 && rotation.is_contiguous());
        const size_t count = scaling.size(0);
        if (count == 0)
            return;

        nvtxRangePush("init_flat_surfel_rotations_and_scales");
        const cudaStream_t stream = scaling.stream();
        const CUDAStreamGuard stream_guard(stream);
        rotation.sync_to_stream(stream);

        const bool has_valid_means =
            means.is_valid() && means.ndim() == 2 && means.size(0) == count && means.size(1) == 3;
        const bool has_supplied_normals =
            normals.is_valid() && normals.ndim() == 2 && normals.size(0) == count && normals.size(1) == 3;
        const bool run_adaptive = geometry_adaptive && has_valid_means && count >= 32;

        Tensor resolved_normals;
        Tensor fallback_normals;
        Tensor pca_planarity;
        Tensor pca_linearity;
        Tensor pca_major_axis;
        if (has_supplied_normals) {
            resolved_normals = (normals.device() == Device::CUDA && normals.dtype() == DataType::Float32)
                                   ? (normals.is_contiguous() ? normals : normals.contiguous())
                                   : normals.to(DataType::Float32).cuda().contiguous();
            resolved_normals.sync_to_stream(stream);
        }
        if (run_adaptive || ((!has_supplied_normals || prefer_planar_over_rod) && has_valid_means && count >= 3)) {
            Tensor means_cuda = (means.device() == Device::CUDA && means.dtype() == DataType::Float32)
                                    ? (means.is_contiguous() ? means : means.contiguous())
                                    : means.to(DataType::Float32).cuda().contiguous();
            Tensor pca_normals = Tensor::empty({count, 3}, Device::CUDA, DataType::Float32);
            pca_normals.set_stream(stream);
            if (run_adaptive) {
                pca_planarity = Tensor::empty({count}, Device::CUDA, DataType::Float32);
                pca_linearity = Tensor::empty({count}, Device::CUDA, DataType::Float32);
                pca_major_axis = Tensor::empty({count, 3}, Device::CUDA, DataType::Float32);
                pca_planarity.set_stream(stream);
                pca_linearity.set_stream(stream);
                pca_major_axis.set_stream(stream);
                estimate_knn_normals(means_cuda, pca_normals, &pca_planarity, &pca_linearity, &pca_major_axis);
            } else {
                estimate_knn_normals(means_cuda, pca_normals);
            }
            if (!has_supplied_normals) {
                resolved_normals = std::move(pca_normals);
            } else if (prefer_planar_over_rod) {
                fallback_normals = std::move(pca_normals);
            }
        }

        const float clamped_ratio = std::clamp(flat_ratio, 1e-4f, 1.0f);
        const float clamped_mult = std::clamp(tangent_scale_mult, 0.05f, 10.0f);
        const float clamped_min = std::max(min_scale, 1e-6f);
        init_flat_surfels_kernel<<<blocks_for(count), kThreads, 0, stream>>>(
            resolved_normals.is_valid() ? resolved_normals.ptr<float>() : nullptr,
            fallback_normals.is_valid() ? fallback_normals.ptr<float>() : nullptr,
            pca_planarity.is_valid() ? pca_planarity.ptr<float>() : nullptr,
            pca_linearity.is_valid() ? pca_linearity.ptr<float>() : nullptr,
            pca_major_axis.is_valid() ? pca_major_axis.ptr<float>() : nullptr,
            scaling.ptr<float>(),
            rotation.ptr<float>(),
            static_cast<uint32_t>(count),
            std::log(clamped_mult),
            std::log(clamped_ratio),
            std::log(clamped_min),
            prefer_planar_over_rod);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "init flat surfels");
        nvtxRangePop();
    }

    void enforce_flat_scales(
        Tensor& scaling,
        const Tensor& frozen_mask,
        const float max_flatness_ratio,
        const float min_log_scale,
        const Tensor& active_mask,
        const bool skip_rods_and_isotropic) {
        if (!(max_flatness_ratio > 0.0f && max_flatness_ratio < 1.0f))
            return;
        if (!scaling.is_valid() || scaling.ndim() != 2 || scaling.size(1) != 3)
            return;
        const size_t count = scaling.size(0);
        if (count == 0)
            return;
        LFS_ASSERT(scaling.device() == Device::CUDA && scaling.dtype() == DataType::Float32 && scaling.is_contiguous());

        const cudaStream_t stream = scaling.stream();
        const CUDAStreamGuard stream_guard(stream);
        const bool* frozen_ptr = nullptr;
        size_t frozen_size = 0;
        if (frozen_mask.is_valid() && frozen_mask.numel() > 0) {
            LFS_ASSERT(frozen_mask.device() == Device::CUDA && frozen_mask.dtype() == DataType::Bool &&
                       frozen_mask.is_contiguous());
            frozen_mask.sync_to_stream(stream);
            frozen_ptr = frozen_mask.ptr<bool>();
            frozen_size = frozen_mask.numel();
        }
        const bool* active_ptr = nullptr;
        size_t active_size = 0;
        if (active_mask.is_valid() && active_mask.numel() > 0) {
            LFS_ASSERT(active_mask.device() == Device::CUDA && active_mask.dtype() == DataType::Bool &&
                       active_mask.is_contiguous());
            active_mask.sync_to_stream(stream);
            active_ptr = active_mask.ptr<bool>();
            active_size = active_mask.numel();
        }

        enforce_flat_scales_kernel<<<blocks_for(count), kThreads, 0, stream>>>(
            scaling.ptr<float>(),
            frozen_ptr,
            frozen_size,
            active_ptr,
            active_size,
            count,
            std::log(max_flatness_ratio),
            min_log_scale,
            skip_rods_and_isotropic);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "enforce flat scales");
    }

    void sanitize_live_rotations(
        Tensor& rotation,
        const Tensor& frozen_mask,
        const Tensor& deleted_mask) {
        if (!rotation.is_valid() || rotation.ndim() != 2 || rotation.size(1) != 4)
            return;
        const size_t count = rotation.size(0);
        if (count == 0)
            return;
        LFS_ASSERT(rotation.device() == Device::CUDA && rotation.dtype() == DataType::Float32 &&
                   rotation.is_contiguous());

        const cudaStream_t stream = getCurrentCUDAStream();
        rotation.sync_to_stream(stream);
        const bool* frozen_ptr = nullptr;
        size_t frozen_size = 0;
        if (frozen_mask.is_valid() && frozen_mask.numel() > 0) {
            LFS_ASSERT(frozen_mask.device() == Device::CUDA && frozen_mask.dtype() == DataType::Bool &&
                       frozen_mask.is_contiguous());
            frozen_mask.sync_to_stream(stream);
            frozen_ptr = frozen_mask.ptr<bool>();
            frozen_size = frozen_mask.numel();
        }
        const bool* deleted_ptr = nullptr;
        size_t deleted_size = 0;
        if (deleted_mask.is_valid() && deleted_mask.numel() > 0) {
            LFS_ASSERT(deleted_mask.device() == Device::CUDA && deleted_mask.dtype() == DataType::Bool &&
                       deleted_mask.is_contiguous());
            deleted_mask.sync_to_stream(stream);
            deleted_ptr = deleted_mask.ptr<bool>();
            deleted_size = deleted_mask.numel();
        }

        sanitize_live_rotations_kernel<<<blocks_for(count), kThreads, 0, stream>>>(
            rotation.ptr<float>(),
            frozen_ptr,
            frozen_size,
            deleted_ptr,
            deleted_size,
            count);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "sanitize live rotations");
    }

} // namespace lfs::core::cuda
