/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <core/tensor.hpp>
#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <span>
#include <stop_token>
#include <vector>

namespace lfs::slam {
    // One calibrated depth map of the final surface, in CPU memory.
    struct SparseCheckView {
        int width = 0, height = 0;
        double fx = 0, fy = 0, cx = 0, cy = 0;
        glm::dmat3 rotation{1}; // Camera-to-world; +Z forward.
        glm::dvec3 center{0};
        std::function<core::Tensor()> depth;         // Float32 [H, W], zero where unknown.
        std::function<core::Tensor()> learned_depth; // Optional pre-MVS learned depth [H, W] Float32.
        core::Tensor confidence;                     // Optional MVS support [H, W] Float32 (> 0 = MVS-refined).
    };

    // Compares learned depth with the triangulated landmarks.
    //
    // A learned depth map can place a whole region behind its true surface: the ground then
    // appears twice, once where the landmarks are and once below. A camera cannot see through
    // the surface its landmarks lie on, so a region is contradicted when the landmarks around
    // it agree that the depth map runs behind them. The depth is compared at the landmarks' own
    // pixels, so an opening in a wall is not mistaken for a wrong wall.
    class SparseDepthCheck {
    public:
        SparseDepthCheck(std::vector<SparseCheckView> views, std::span<const glm::dvec3> landmarks,
                         std::stop_token stop);

        [[nodiscard]] size_t contradictedViews() const;
        [[nodiscard]] bool contradicted(size_t view) const {
            const auto& e = evidence_.at(view);
            return e.contradicted_cells > 0 || e.learned_contradicted_cells > 0;
        }

        // Copy of `depth` with the contradicted pixels of `view` set to zero.
        [[nodiscard]] core::Tensor maskDepth(size_t view, const core::Tensor& depth) const;

        // One flag per xyz point: 1 where the landmarks contradict the views that placed it.
        // Views whose own depth lies elsewhere have no say, so the far side of a wall survives.
        [[nodiscard]] std::vector<uint8_t> contradictedPoints(std::span<const float> xyz, std::stop_token stop) const;

    private:
        enum class Verdict : uint8_t { Unknown,
                                       Agrees,
                                       Contradicted };
        struct GridEvidence {
            int cols = 0, rows = 0;
            size_t contradicted_cells = 0;
            std::vector<Verdict> verdict;
            std::vector<float> nearest_contradiction; // Depth of the closest contradicting landmark.
            std::vector<float> median_log_bias;       // Median log(predicted / landmark) in contradicted cells.
        };
        struct Evidence {
            int cols = 0, rows = 0;
            size_t contradicted_cells = 0;
            size_t learned_contradicted_cells = 0;
            GridEvidence final_grid;
            GridEvidence learned_grid;
        };

        [[nodiscard]] static GridEvidence examineDepth(const SparseCheckView& view,
                                                       const core::Tensor& depth,
                                                       std::span<const glm::dvec3> landmarks);
        [[nodiscard]] Evidence examine(const SparseCheckView& view, std::span<const glm::dvec3> landmarks) const;
        [[nodiscard]] static Verdict verdictAt(const GridEvidence& grid, int x, int y, float depth);
        [[nodiscard]] static Verdict learnedVerdictAt(const GridEvidence& grid, int x, int y,
                                                      float depth, float learned_depth, float confidence);

        std::vector<SparseCheckView> views_;
        std::vector<Evidence> evidence_;
    };
} // namespace lfs::slam
