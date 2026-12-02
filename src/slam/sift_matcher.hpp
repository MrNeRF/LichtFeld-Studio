/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "features.hpp"

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace lfs::slam {

    struct SiftMatchConfig {
        float max_ratio = 0.80f;
        float max_distance = 0.70f;
        uint32_t max_num_matches = 16384;
        uint32_t min_num_matches = 1;
        bool cross_check = true;
    };

    // GPU-accelerated RootSIFT matching via LichtFeld's Tensor-Core CUDA matcher.
    [[nodiscard]] std::vector<std::pair<int, int>> matchSiftGpu(
        const DescriptorMatrix& first,
        const DescriptorMatrix& second,
        const SiftMatchConfig& config = {});

    [[nodiscard]] std::vector<std::pair<int, int>> matchSiftGpuBytes(
        std::span<const uint8_t> first_bytes, uint32_t first_rows,
        std::span<const uint8_t> second_bytes, uint32_t second_rows,
        const SiftMatchConfig& config = {});

    struct DescriptorBatchItem {
        std::span<const uint8_t> bytes;
        uint32_t rows = 0;
    };

    struct DescriptorBatchPair {
        uint32_t first = 0;
        uint32_t second = 0;
    };

    // Match multiple descriptor pairs in a single GPU upload + Tensor-Core batch.
    [[nodiscard]] std::vector<std::vector<std::pair<int, int>>> matchSiftGpuBatch(
        std::span<const DescriptorBatchItem> descriptors,
        std::span<const DescriptorBatchPair> pairs,
        const SiftMatchConfig& config = {});

    // Release persistent matcher GPU allocations between sessions (e.g. before 3DGS training).
    void releaseSiftMatcherGpuCache() noexcept;

} // namespace lfs::slam
