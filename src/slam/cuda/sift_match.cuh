/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace lfs::sfm::cuda {
    inline constexpr std::uint32_t kSiftDescriptorDimension = 128;
    inline constexpr std::uint32_t kDescriptorRowBucket = 256;
    inline constexpr std::uint32_t kMaximumDescriptorRows = 262143;
    // 24-byte gather/scatter record plus one compact int32 reverse result.
    inline constexpr std::size_t kSelectiveReverseBytesPerCandidate =
        6 * sizeof(std::uint32_t) + sizeof(std::int32_t);

    inline std::uint32_t padded_descriptor_rows(const std::uint32_t rows) {
        if (rows == 0)
            return 0;
        const std::uint64_t rounded =
            ((static_cast<std::uint64_t>(rows) + kDescriptorRowBucket - 1) /
             kDescriptorRowBucket) *
            kDescriptorRowBucket;
        if (rounded > static_cast<std::uint64_t>(
                          std::numeric_limits<std::int32_t>::max())) {
            throw std::overflow_error(
                "Padded descriptor row count exceeds tensor-core int32 limits");
        }
        return static_cast<std::uint32_t>(rounded);
    }

    inline std::size_t selective_reverse_workspace_bytes(
        const std::uint32_t candidate_rows) {
        return static_cast<std::size_t>(
                   padded_descriptor_rows(candidate_rows)) *
                   (kSiftDescriptorDimension + sizeof(std::int32_t)) +
               static_cast<std::size_t>(candidate_rows) *
                   kSelectiveReverseBytesPerCandidate;
    }

    inline std::size_t match_temporary_workspace_bytes(
        const std::uint32_t source_rows,
        const std::uint32_t candidate_rows,
        const std::uint32_t max_num_matches,
        const bool cross_check) {
        const std::uint32_t compact_capacity = std::min(
            std::min(source_rows, max_num_matches),
            cross_check ? candidate_rows : source_rows);
        const std::size_t compact_output_bytes =
            static_cast<std::size_t>(compact_capacity) *
            2 * sizeof(std::uint32_t);
        const std::size_t reverse_bytes =
            cross_check
                ? selective_reverse_workspace_bytes(candidate_rows)
                : 0;
        // Reverse matching and final output packing are separate phases, so
        // the larger phase is the actual peak rather than their sum.
        return std::max(reverse_bytes, compact_output_bytes);
    }

    struct DescriptorInput {
        std::span<const std::uint8_t> bytes;
        std::uint32_t rows = 0;
    };

    struct DeviceDescriptorInput {
        const std::uint8_t* bytes = nullptr;
        std::size_t byte_count = 0;
        std::uint32_t rows = 0;
    };

    struct PackedDescriptorSlot {
        std::int64_t image_id = 0;
        std::uint32_t rows = 0;
        std::size_t packed_row_offset = 0;
    };

    struct PackedDescriptorBatch {
        std::span<const std::uint8_t> pinned_capacity;
        std::size_t used_bytes = 0;
        std::span<const PackedDescriptorSlot> slots;
    };

    struct PairRequest {
        std::uint32_t descriptor1 = 0;
        std::uint32_t descriptor2 = 0;
    };

    struct MatchOptions {
        float max_ratio = 0.8f;
        float max_distance = 0.7f;
        std::uint32_t max_num_matches = 32768;
        std::uint32_t min_num_matches = 15;
        bool cross_check = true;
    };

    struct FeatureMatch {
        std::uint32_t index1 = 0;
        std::uint32_t index2 = 0;

        bool operator==(const FeatureMatch&) const = default;
    };

    struct PairResult {
        std::vector<FeatureMatch> matches;
        std::uint64_t forward_accepted = 0;
        std::uint64_t cross_check_dropped = 0;
        std::uint64_t max_count_dropped = 0;
        std::uint64_t min_count_dropped = 0;
    };

    struct BatchResult {
        std::vector<PairResult> pairs;
        std::size_t temporary_workspace_bytes = 0;
        std::uint64_t tensor_core_launches = 0;
        std::uint64_t selective_reverse_launches = 0;
        std::uint64_t device_direction_bytes = 0;
        std::uint64_t device_source_rows_compacted = 0;
        std::uint64_t compacted_match_bytes_downloaded = 0;
        double gpu_milliseconds = 0.0;
        double compaction_gpu_milliseconds = 0.0;
    };

    struct DeviceMemoryInfo {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
    };

    class BatchedSiftMatcher {
    public:
        explicit BatchedSiftMatcher(int device);
        ~BatchedSiftMatcher();

        BatchedSiftMatcher(const BatchedSiftMatcher&) = delete;
        BatchedSiftMatcher& operator=(const BatchedSiftMatcher&) = delete;
        BatchedSiftMatcher(BatchedSiftMatcher&&) noexcept;
        BatchedSiftMatcher& operator=(BatchedSiftMatcher&&) noexcept;

        [[nodiscard]] DeviceMemoryInfo memory_info() const;
        [[nodiscard]] std::size_t resident_bytes() const;

        double upload_descriptors(std::span<const DescriptorInput> descriptors);
        double upload_descriptors_packed(
            const PackedDescriptorBatch& batch,
            cudaStream_t transfer_stream);
        double upload_descriptors_device(
            std::span<const DeviceDescriptorInput> descriptors);
        BatchResult match(
            std::span<const PairRequest> pairs,
            const MatchOptions& options);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lfs::sfm::cuda
