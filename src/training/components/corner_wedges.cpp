/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "corner_wedges.hpp"
#include "core/assert.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "kernels/corner_wedges.hpp"

#include <algorithm>
#include <vector>

namespace lfs::training {
    namespace {

        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        constexpr float kMinWedgeShare = 0.001f;
        constexpr float kMaxWedgeShare = 0.1f;

        // Clears the runs outside the unbroken spans of lines with a run that start at the first or the last line.
        void keep_corner_spans(std::vector<int>& runs) {
            const auto lines = static_cast<std::ptrdiff_t>(runs.size());
            std::ptrdiff_t first = 0;
            while (first < lines && runs[first] > 0)
                ++first;
            std::ptrdiff_t last = lines;
            while (last > first && runs[last - 1] > 0)
                --last;
            std::fill(runs.begin() + first, runs.begin() + last, 0);
        }

        [[nodiscard]] std::vector<int> kept_runs(const Tensor& runs) {
            auto values = runs.to_vector_int();
            keep_corner_spans(values);
            return values;
        }

        [[nodiscard]] bool any_run(const std::vector<int>& runs) {
            return std::ranges::any_of(runs, [](const int run) { return run > 0; });
        }

        [[nodiscard]] Tensor grown_on_device(std::vector<int> runs, const int reach, const int length) {
            for (int& run : runs)
                if (run > 0)
                    run = std::min(run + reach, length);
            return Tensor::from_vector(runs, {runs.size()});
        }

        [[nodiscard]] kernels::EdgeRuns<const int> runs_of(const CornerWedges& wedges) {
            return {.left = wedges.left.ptr<int>(),
                    .right = wedges.right.ptr<int>(),
                    .top = wedges.top.ptr<int>(),
                    .bottom = wedges.bottom.ptr<int>()};
        }

    } // namespace

    std::optional<CornerWedges> find_corner_wedges(const Tensor& image, const int reach) {
        LFS_ASSERT_MSG(image.ndim() == 3 && image.device() == Device::CUDA,
                       "corner wedges need a [channels, height, width] CUDA image");
        LFS_ASSERT_MSG(reach >= 0, "corner wedge reach must not be negative");
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        const auto source = image.dtype() == DataType::Float32 ? image.contiguous() : image.to(DataType::Float32);
        source.sync_to_stream(stream);
        const int channels = static_cast<int>(source.shape()[0]);
        const int height = static_cast<int>(source.shape()[1]);
        const int width = static_cast<int>(source.shape()[2]);
        const auto line_runs = [](const int lines) {
            return Tensor::empty({static_cast<size_t>(lines)}, Device::CUDA, DataType::Int32);
        };
        auto left = line_runs(height);
        auto right = line_runs(height);
        auto top = line_runs(width);
        auto bottom = line_runs(width);
        kernels::launch_edge_black_runs(
            source.ptr<float>(), channels, height, width,
            {.left = left.ptr<int>(), .right = right.ptr<int>(), .top = top.ptr<int>(), .bottom = bottom.ptr<int>()},
            stream);
        const auto left_runs = kept_runs(left);
        const auto right_runs = kept_runs(right);
        const auto top_runs = kept_runs(top);
        const auto bottom_runs = kept_runs(bottom);
        if (!any_run(left_runs) && !any_run(right_runs) && !any_run(top_runs) && !any_run(bottom_runs))
            return std::nullopt;
        const auto with_reach = [&](const int grow) {
            return CornerWedges{
                .height = height,
                .width = width,
                .left = grown_on_device(left_runs, grow, width),
                .right = grown_on_device(right_runs, grow, width),
                .top = grown_on_device(top_runs, grow, height),
                .bottom = grown_on_device(bottom_runs, grow, height),
            };
        };
        const float share = 1.0f - corner_wedge_weight(with_reach(0), 0, 0, width, height).mean().item<float>();
        if (share < kMinWedgeShare || share > kMaxWedgeShare)
            return std::nullopt;
        return with_reach(reach);
    }

    Tensor corner_wedge_weight(const CornerWedges& wedges, const int x0, const int y0, const int width,
                               const int height) {
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        for (const auto* runs : {&wedges.left, &wedges.right, &wedges.top, &wedges.bottom})
            runs->sync_to_stream(stream);
        auto weight = Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CUDA,
                                    DataType::Float32);
        kernels::launch_corner_wedge_weight(runs_of(wedges), wedges.height, wedges.width, x0, y0, width, height,
                                            weight.ptr<float>(), stream);
        return weight;
    }

} // namespace lfs::training
