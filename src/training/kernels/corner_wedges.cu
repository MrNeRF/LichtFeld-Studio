/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "corner_wedges.hpp"

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"

#include <algorithm>
#include <cstddef>

namespace lfs::training::kernels {
    namespace {

        constexpr int kThreadsPerBlock = 256;
        constexpr size_t kMaxBlocks = 65535;
        constexpr float kBlackLevel = 0.5f / 255.0f;

        __device__ bool black(const float* image, const size_t plane, const int channels, const size_t pixel) {
            for (int c = 0; c < channels; ++c) {
                if (image[c * plane + pixel] > kBlackLevel)
                    return false;
            }
            return true;
        }

        // Lines of `length` pixels `step` apart, line i starting at pixel i * stride: the black run in from each end.
        // A line black all along has both runs the whole line.
        __global__ void edge_black_runs_kernel(const float* image, const int channels, const size_t plane,
                                               const int lines, const size_t stride, const int length,
                                               const size_t step, int* first, int* last) {
            for (int line = blockIdx.x * blockDim.x + threadIdx.x; line < lines; line += blockDim.x * gridDim.x) {
                const size_t start = static_cast<size_t>(line) * stride;
                int from_first = 0;
                while (from_first < length && black(image, plane, channels, start + from_first * step))
                    ++from_first;
                int from_last = 0;
                while (from_last < length - from_first &&
                       black(image, plane, channels, start + (length - 1 - from_last) * step))
                    ++from_last;
                first[line] = from_first;
                last[line] = from_first == length ? length : from_last;
            }
        }

        __global__ void corner_wedge_weight_kernel(const EdgeRuns<const int> runs, const int full_height,
                                                   const int full_width, const int x0, const int y0,
                                                   const int width, const int height, float* weight) {
            const size_t count = static_cast<size_t>(width) * height;
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
                 i += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const int row = y0 + static_cast<int>(i / width);
                const int column = x0 + static_cast<int>(i % width);
                const bool wedge = column < runs.left[row] || column >= full_width - runs.right[row] ||
                                   row < runs.top[column] || row >= full_height - runs.bottom[column];
                weight[i] = wedge ? 0.0f : 1.0f;
            }
        }

        [[nodiscard]] int blocks_for(const size_t items) {
            return static_cast<int>(std::max<size_t>(
                1, std::min((items + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks)));
        }

    } // namespace

    void launch_edge_black_runs(const float* image, const int channels, const int height, const int width,
                                const EdgeRuns<int> runs, cudaStream_t stream) {
        LFS_ASSERT_MSG(image != nullptr && runs.left != nullptr && runs.right != nullptr && runs.top != nullptr &&
                           runs.bottom != nullptr,
                       "edge black runs need buffers");
        LFS_ASSERT_MSG(channels > 0 && height > 0 && width > 0, "edge black runs need a non-empty image");
        stream = resolve_stream(stream);
        const size_t plane = static_cast<size_t>(height) * width;
        edge_black_runs_kernel<<<blocks_for(static_cast<size_t>(height)), kThreadsPerBlock, 0, stream>>>(
            image, channels, plane, height, static_cast<size_t>(width), width, 1, runs.left, runs.right);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.edge_black_runs.rows");
        edge_black_runs_kernel<<<blocks_for(static_cast<size_t>(width)), kThreadsPerBlock, 0, stream>>>(
            image, channels, plane, width, 1, height, static_cast<size_t>(width), runs.top, runs.bottom);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.edge_black_runs.columns");
    }

    void launch_corner_wedge_weight(const EdgeRuns<const int> runs, const int full_height, const int full_width,
                                    const int x0, const int y0, const int width, const int height, float* weight,
                                    cudaStream_t stream) {
        LFS_ASSERT_MSG(runs.left != nullptr && runs.right != nullptr && runs.top != nullptr &&
                           runs.bottom != nullptr && weight != nullptr,
                       "corner wedge weight needs buffers");
        LFS_ASSERT_MSG(width > 0 && height > 0, "corner wedge weight needs a non-empty window");
        LFS_ASSERT_MSG(x0 >= 0 && y0 >= 0 && x0 + width <= full_width && y0 + height <= full_height,
                       "corner wedge window must lie inside the image");
        stream = resolve_stream(stream);
        corner_wedge_weight_kernel<<<blocks_for(static_cast<size_t>(width) * height), kThreadsPerBlock, 0,
                                     stream>>>(runs, full_height, full_width, x0, y0, width, height, weight);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.corner_wedge_weight");
    }

} // namespace lfs::training::kernels
