/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "radix_select_portable.hpp"

#include "core/assert.hpp"
#include "core/tensor_backend.hpp"
#include "program_portable.hpp"
#include "radix_select_program.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace lfs::training::portable {
    namespace {
        using core::DataType;
        using core::Device;
        using gpu_ops::Tensor;

        const Program program(radix_select_program_entries);

        // Parameters in radix_select.slang.
        struct Parameters {
            uint64_t values = 0, include = 0, state = 0, histogram = 0;
            uint32_t rows = 0, columns = 0, queries_per_column = 0, shift = 0, groups = 0, excluded_first = 0;
        };
        static_assert(sizeof(Parameters) == 56 && offsetof(Parameters, rows) == 32);

        // The values at `ranks`, `columns` runs of equal length, one run per column.
        std::vector<float> select(const Tensor& values, const uint32_t columns, const Tensor& include,
                                  const bool excluded_first, const std::span<const size_t> ranks) {
            const size_t rows = values.numel() / columns;
            require(values, rows * columns, DataType::Float32, "Selection values");
            require_optional(include, rows, DataType::Bool, "Selection rows");
            const core::GpuBackendScope scope(backend_of(values));
            std::vector<int> initial;
            for (const size_t rank : ranks) {
                initial.push_back(0);
                initial.push_back(std::bit_cast<int>(rows32(rank, "Selection rank")));
            }
            const auto state = Tensor::from_vector(initial, {initial.size()}, Device::GPU);
            const auto histogram = Tensor::zeros({ranks.size() * 256}, Device::GPU, DataType::UInt32);
            Call<Parameters, 4> call;
            auto& p = call.values;
            p.rows = rows32(rows, "Selection rows");
            p.columns = columns;
            p.queries_per_column = static_cast<uint32_t>(ranks.size() / columns);
            p.groups = std::min<uint32_t>(core::GpuKernelModule::groups_for(rows, 256), 1024);
            p.excluded_first = excluded_first;
            call.read(offsetof(Parameters, values), values);
            call.read(offsetof(Parameters, include), include);
            call.write(offsetof(Parameters, state), state);
            call.write(offsetof(Parameters, histogram), histogram);
            for (int shift = 24; shift >= 0; shift -= 8) {
                p.shift = static_cast<uint32_t>(shift);
                call.run(program, "count_bins", values, {p.groups, 1, 1});
                call.run(program, "pick_bin", values, {1, 1, 1}, {6, 1, 1});
            }
            const auto found = state.cpu();
            std::vector<float> result;
            for (size_t i = 0; i < ranks.size(); ++i) {
                const uint32_t key = std::bit_cast<uint32_t>(found.ptr<int>()[2 * i]);
                result.push_back(std::bit_cast<float>((key & 0x80000000u) != 0 ? key & 0x7fffffffu : ~key));
            }
            return result;
        }
    } // namespace

    gpu_ops::Bounds included_percentile_bounds(const Tensor& means, const Tensor& include, const float percentile) {
        LFS_ASSERT_MSG(std::isfinite(percentile) && percentile >= 0.0f && percentile <= 1.0f,
                       "MRNF bounds percentile must be finite and within [0, 1]");
        const size_t rows = include.is_valid() ? include.count_nonzero() : means.numel() / 3;
        LFS_ASSERT_MSG(rows > 0, "MRNF bounds need at least one row");
        const auto [low, high] = gpu_ops::percentile_bound_ranks(rows, percentile);
        const std::array<size_t, 6> ranks{low, high, low, high, low, high};
        const auto values = select(means, 3, include, false, ranks);
        gpu_ops::Bounds bounds;
        std::array<float, 3> extents{};
        for (size_t axis = 0; axis < 3; ++axis) {
            bounds.center[axis] = (values[2 * axis] + values[2 * axis + 1]) * 0.5f;
            extents[axis] = bounds.extent[axis] = (values[2 * axis + 1] - values[2 * axis]) * 0.5f;
        }
        std::ranges::sort(extents);
        bounds.median_size = extents[1] * 2.0f;
        bounds.max_extent = extents[2];
        return bounds;
    }

    gpu_ops::Bounds percentile_bounds(const Tensor& means, const float percentile) {
        return included_percentile_bounds(means, {}, percentile);
    }

    float kth_largest(const Tensor& values, const Tensor& include, const size_t k) {
        const size_t rows = values.numel();
        if (k == 0 || k > rows)
            throw std::invalid_argument("k-th largest needs 0 < k <= the rows");
        const std::array<size_t, 1> rank{rows - k};
        return select(values, 1, include, true, rank).front();
    }
} // namespace lfs::training::portable
