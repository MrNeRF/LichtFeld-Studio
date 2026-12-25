/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "corner_wedges.hpp"
#include "core/assert.hpp"
#include "core/tensor.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace lfs::training {
    namespace {

        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        constexpr float kMinWedgeShare = 0.001f;
        constexpr float kMaxWedgeShare = 0.1f;
        // Half of 1/255, below 0 included, where a resampled photo rings inside black.
        constexpr float kBlackLevel = 0.5f / 255.0f;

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

        // How many black pixels run in from the start and from the end of each line along `dim` of the [height, width]
        // map. A line black all along has both its runs the whole line.
        [[nodiscard]] std::pair<Tensor, Tensor> edge_black_runs(const Tensor& lit, const int dim) {
            const auto length = static_cast<int64_t>(lit.shape()[dim]);
            const auto along = Tensor::arange(int64_t{0}, length, int64_t{1}, lit.device(), DataType::Int32)
                                   .to(DataType::Float32)
                                   .unsqueeze(1 - dim);
            const auto last = static_cast<float>(length - 1);
            const auto side = [&](const Tensor& distance) {
                return Tensor::where(lit, distance, Tensor::full({1, 1}, static_cast<float>(length), lit.device()))
                    .min(dim)
                    .to(DataType::Int32);
            };
            return {side(along), side(along.neg() + last)};
        }

    } // namespace

    std::optional<CornerWedges> find_corner_wedges(const Tensor& image, const int reach) {
        LFS_ASSERT_MSG(image.ndim() == 3 && image.device() == Device::GPU,
                       "corner wedges need a [channels, height, width] GPU image");
        LFS_ASSERT_MSG(reach >= 0, "corner wedge reach must not be negative");
        const auto source = image.dtype() == DataType::Float32 ? image.contiguous() : image.to(DataType::Float32);
        const int height = static_cast<int>(source.shape()[1]);
        const int width = static_cast<int>(source.shape()[2]);
        // Black is at most kBlackLevel in every channel.
        const auto lit = source.gt(kBlackLevel).any(0);
        const auto [left, right] = edge_black_runs(lit, 1);
        const auto [top, bottom] = edge_black_runs(lit, 0);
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
        LFS_ASSERT_MSG(width > 0 && height > 0, "corner wedge weight needs a non-empty window");
        LFS_ASSERT_MSG(x0 >= 0 && y0 >= 0 && x0 + width <= wedges.width && y0 + height <= wedges.height,
                       "corner wedge window must lie inside the image");
        const auto positions = [&](const int start, const int count) {
            return Tensor::arange(int64_t{start}, int64_t{start} + count, int64_t{1}, wedges.left.device(),
                                  DataType::Int32);
        };
        const auto columns = positions(x0, width).unsqueeze(0);
        const auto rows = positions(y0, height).unsqueeze(1);
        const auto of_rows = [&](const Tensor& runs) { return runs.slice(0, y0, y0 + height).unsqueeze(1); };
        const auto of_columns = [&](const Tensor& runs) { return runs.slice(0, x0, x0 + width).unsqueeze(0); };
        return columns.ge(of_rows(wedges.left))
            .logical_and((columns + of_rows(wedges.right)).lt(wedges.width))
            .logical_and(rows.ge(of_columns(wedges.top)))
            .logical_and((rows + of_columns(wedges.bottom)).lt(wedges.height))
            .to(DataType::Float32);
    }

} // namespace lfs::training
