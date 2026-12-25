/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/tensor.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace lfs::training {
    struct PairSortBuffers {
        core::Tensor* keys_a;
        core::Tensor* keys_b;
        core::Tensor* values_a;
        core::Tensor* values_b;
    };

    struct PairSortPassTimings {
        float histogram_ms = 0.0f;
        float partition_scan_ms = 0.0f;
        float histogram_reduce_ms = 0.0f;
        float digit_base_scan_ms = 0.0f;
        float scatter_ms = 0.0f;
    };

    // Width of a packed key. Tensors have no 16-bit integers, so 16-bit keys lie in buffers of any type.
    enum class PairSortKeys : uint32_t { Bits16 = 16,
                                         Bits32 = 32,
                                         Bits64 = 64 };

    // Returns true when the sorted pairs occupy the A buffers. Values are uint32
    // and equal keys retain input order.
    // With indirect control, element_count is the allocated capacity. The
    // Fast forward control pass supplies the actual count and dispatch arguments
    // in a contiguous UInt32 tensor of at least 32 elements.
    [[nodiscard]] bool vulkan_pair_sort(PairSortBuffers buffers, uint32_t element_count,
                                        uint32_t begin_bit, uint32_t end_bit,
                                        PairSortKeys key_width,
                                        std::vector<PairSortPassTimings>* pass_timings = nullptr,
                                        const core::Tensor* indirect = nullptr);
    [[nodiscard]] inline bool vulkan_pair_sort(const PairSortBuffers buffers, const uint32_t element_count,
                                               const uint32_t begin_bit, const uint32_t end_bit,
                                               const bool wide_keys,
                                               std::vector<PairSortPassTimings>* pass_timings = nullptr,
                                               const core::Tensor* indirect = nullptr) {
        return vulkan_pair_sort(buffers, element_count, begin_bit, end_bit,
                                wide_keys ? PairSortKeys::Bits64 : PairSortKeys::Bits32, pass_timings, indirect);
    }
} // namespace lfs::training
