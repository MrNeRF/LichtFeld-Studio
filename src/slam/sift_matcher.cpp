/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "sift_matcher.hpp"
#include "cuda/sift_match.cuh"

#include <core/crash_handler.hpp>
#include <cuda_runtime.h>
#include <mutex>
#include <stdexcept>

namespace lfs::slam {
    namespace {
        std::mutex g_matcher_mutex;
        std::unique_ptr<sfm::cuda::BatchedSiftMatcher> g_matcher;

        void teardownSiftMatcher() noexcept {
            std::lock_guard lock(g_matcher_mutex);
            g_matcher.reset();
        }

        const bool g_sift_matcher_teardown_registered = [] {
            core::register_gpu_pre_shutdown_hook(teardownSiftMatcher);
            return true;
        }();

        sfm::cuda::BatchedSiftMatcher& acquireMatcherLocked() {
            (void)g_sift_matcher_teardown_registered;
            if (!g_matcher) {
                int device = 0;
                if (const cudaError_t err = cudaGetDevice(&device); err != cudaSuccess)
                    throw std::runtime_error(std::string("cudaGetDevice failed: ") + cudaGetErrorString(err));
                g_matcher = std::make_unique<sfm::cuda::BatchedSiftMatcher>(device);
            }
            return *g_matcher;
        }

        sfm::cuda::MatchOptions toCudaOptions(const SiftMatchConfig& cfg) {
            sfm::cuda::MatchOptions opts;
            opts.max_ratio = cfg.max_ratio;
            opts.max_distance = cfg.max_distance;
            opts.max_num_matches = cfg.max_num_matches;
            opts.min_num_matches = cfg.min_num_matches;
            opts.cross_check = cfg.cross_check;
            return opts;
        }
    } // namespace

    std::vector<std::vector<std::pair<int, int>>> matchSiftGpuBatch(
        const std::span<const DescriptorBatchItem> descriptors,
        const std::span<const DescriptorBatchPair> pairs,
        const SiftMatchConfig& config) {
        std::vector<std::vector<std::pair<int, int>>> output(pairs.size());
        if (descriptors.empty() || pairs.empty())
            return output;

        std::vector<sfm::cuda::DescriptorInput> inputs;
        inputs.reserve(descriptors.size());
        for (const auto& item : descriptors) {
            inputs.push_back({item.bytes, item.rows});
        }

        std::vector<sfm::cuda::PairRequest> requests;
        requests.reserve(pairs.size());
        std::vector<size_t> request_to_output;
        request_to_output.reserve(pairs.size());
        for (size_t i = 0; i < pairs.size(); ++i) {
            const auto& p = pairs[i];
            if (p.first >= descriptors.size() || p.second >= descriptors.size())
                continue;
            if (descriptors[p.first].rows == 0 || descriptors[p.second].rows == 0)
                continue;
            requests.push_back({p.first, p.second});
            request_to_output.push_back(i);
        }
        if (requests.empty())
            return output;

        std::lock_guard lock(g_matcher_mutex);
        auto& matcher = acquireMatcherLocked();
        matcher.upload_descriptors(inputs);
        const auto batch = matcher.match(requests, toCudaOptions(config));
        for (size_t i = 0; i < batch.pairs.size(); ++i) {
            auto& dst = output[request_to_output[i]];
            const auto& src = batch.pairs[i].matches;
            dst.reserve(src.size());
            for (const auto& m : src) {
                dst.emplace_back(static_cast<int>(m.index1), static_cast<int>(m.index2));
            }
        }
        return output;
    }

    std::vector<std::pair<int, int>> matchSiftGpuBytes(
        const std::span<const uint8_t> first_bytes, const uint32_t first_rows,
        const std::span<const uint8_t> second_bytes, const uint32_t second_rows,
        const SiftMatchConfig& config) {
        if (first_rows == 0 || second_rows == 0)
            return {};
        const std::array<DescriptorBatchItem, 2> items = {{
            {first_bytes, first_rows},
            {second_bytes, second_rows},
        }};
        const std::array<DescriptorBatchPair, 1> pairs = {{{0, 1}}};
        auto batch = matchSiftGpuBatch(items, pairs, config);
        return std::move(batch[0]);
    }

    std::vector<std::pair<int, int>> matchSiftGpu(
        const DescriptorMatrix& first,
        const DescriptorMatrix& second,
        const SiftMatchConfig& config) {
        if (first.empty() || second.empty())
            return {};
        return matchSiftGpuBytes(
            first.uint8Bytes(), static_cast<uint32_t>(first.rows),
            second.uint8Bytes(), static_cast<uint32_t>(second.rows),
            config);
    }

    void releaseSiftMatcherGpuCache() noexcept {
        teardownSiftMatcher();
    }

} // namespace lfs::slam
