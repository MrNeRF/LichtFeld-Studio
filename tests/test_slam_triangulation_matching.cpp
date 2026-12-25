/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "cuda_backend_test.hpp"
#include "features.hpp"
#include "sift_matcher.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

    std::vector<std::pair<int, int>> cpu_matches(const lfs::slam::DescriptorMatrix& first,
                                                 const lfs::slam::DescriptorMatrix& second,
                                                 const float ratio = 0.95f) {
        constexpr float kMaxDistance = 0.7f;
        constexpr float kScale = 512.0f;
        constexpr float kSquaredScale = kScale * kScale;
        const auto first_q = first.uint8Bytes();
        const auto second_q = second.uint8Bytes();
        const auto directed_matches = [&](const int src_rows, const std::span<const uint8_t> src_q,
                                          const int dst_rows, const std::span<const uint8_t> dst_q) {
            std::vector<int> directed(static_cast<size_t>(src_rows), -1);
            for (int row = 0; row < src_rows; ++row) {
                int best_index = -1, second_index = -1;
                int best_score = 0, second_score = 0;
                for (int cand = 0; cand < dst_rows; ++cand) {
                    const int score = lfs::slam::dotUint8x128(
                        src_q.data() + size_t(row) * 128,
                        dst_q.data() + size_t(cand) * 128);
                    if (score <= 0)
                        continue;
                    if (score > best_score || (score == best_score && (best_index < 0 || cand < best_index))) {
                        second_score = best_score;
                        second_index = best_index;
                        best_score = score;
                        best_index = cand;
                    } else if (cand != best_index &&
                               (score > second_score || (score == second_score && (second_index < 0 || cand < second_index)))) {
                        second_score = score;
                        second_index = cand;
                    }
                }
                if (best_index < 0)
                    continue;
                const auto distance = [](int score) {
                    const double cosine = std::clamp(static_cast<double>(score) / kSquaredScale, -1.0, 1.0);
                    return static_cast<float>(std::acos(cosine));
                };
                if (!(distance(best_score) < kMaxDistance && distance(best_score) < ratio * distance(second_score)))
                    continue;
                directed[static_cast<size_t>(row)] = best_index;
            }
            return directed;
        };
        const auto forward = directed_matches(first.rows, first_q, second.rows, second_q);
        const auto reverse = directed_matches(second.rows, second_q, first.rows, first_q);
        std::vector<std::pair<int, int>> matches;
        for (int row = 0; row < first.rows; ++row) {
            const int cand = forward[static_cast<size_t>(row)];
            if (cand >= 0 && reverse[static_cast<size_t>(cand)] == row)
                matches.emplace_back(row, cand);
        }
        return matches;
    }

} // namespace

TEST(SlamTriangulationMatchingTest, GpuAndCpuAcceptTheSameSyntheticRootSiftMatches) {
    LFS_CUDA_CASE_OR_SKIP();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.015f);

    constexpr size_t N = 256;
    lfs::slam::DescriptorMatrix first(N, 128), second(N, 128);
    for (size_t r = 0; r < N; ++r) {
        float n1 = 0.0f, n2 = 0.0f;
        for (size_t d = 0; d < 128; ++d) {
            const float v = dist(rng);
            first.floatRow(r)[d] = v;
            n1 += v * v;
            const float v2 = std::max(0.0f, (r < 180 ? v + noise(rng) : dist(rng)));
            second.floatRow(r)[d] = v2;
            n2 += v2 * v2;
        }
        const float inv1 = 1.0f / std::sqrt(n1);
        const float inv2 = 1.0f / std::sqrt(n2);
        for (size_t d = 0; d < 128; ++d) {
            first.floatRow(r)[d] *= inv1;
            second.floatRow(r)[d] *= inv2;
        }
    }
    first.quantize();
    second.quantize();

    lfs::slam::SiftMatchConfig cfg;
    cfg.max_ratio = 0.90f;
    cfg.max_distance = 0.70f;
    cfg.cross_check = true;
    const auto gpu = lfs::slam::matchSiftGpu(first, second, cfg);
    const auto cpu = cpu_matches(first, second, 0.90f);
    EXPECT_EQ(gpu, cpu);
    EXPECT_GT(gpu.size(), 150u);
}
