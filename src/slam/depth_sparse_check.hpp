/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <core/tensor.hpp>
#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <limits>
#include <span>
#include <stop_token>
#include <vector>

namespace lfs::slam {
    // Four-state geometric/photometric surface vote comparing dense depth against triangulated landmarks.
    enum class SparseDepthVote : uint8_t {
        Unknown,
        SupportedSurface,
        BehindSurface,
        InFrontOfSurface,
    };

    // One calibrated depth map of the final surface, in CPU memory.
    struct SparseCheckView {
        int width = 0, height = 0;
        double fx = 0, fy = 0, cx = 0, cy = 0;
        glm::dmat3 rotation{1}; // Camera-to-world; +Z forward.
        glm::dvec3 center{0};
        std::function<core::Tensor()> depth;         // Float32 [H, W], zero where unknown.
        std::function<core::Tensor()> learned_depth; // Optional pre-MVS learned depth [H, W] Float32.
        core::Tensor confidence;                     // Optional MVS support [H, W] Float32 (> 0 = MVS-refined).
        std::function<core::Tensor()> rgb;           // Optional CPU [H, W, 3] UInt8/Float32 (or [H, W]) for photometric verification.
        core::Tensor valid_mask;                     // Optional CPU [H, W] UInt8 (> 0 valid) or Float32 (> 0.5 valid).
        double timestamp = std::numeric_limits<double>::quiet_NaN();
        uint32_t observer_group = 0; // Optional pass/lens group identifier for baseline diversity.
        // Authoritative LiDAR-supported views are explicitly excluded from dense-depth contradiction
        // rejection and act as support vetoes against learned-depth deletion.
        bool authoritative_lidar = false;
    };

    // Two-sided comparison of dense/learned depth against independently triangulated landmarks.
    //
    // Detects both:
    // 1. BehindSurface: learned depth placed behind the triangulated landmark surface.
    // 2. InFrontOfSurface: learned depth placed significantly in front of a well-supported local
    //    landmark plane when independent multi-view photometric patch ZNCC confirms the lower
    //    landmark plane over the closer dense hypothesis across independent baselines.
    // Genuine foreground occluders without multi-view photometric confirmation of the landmark
    // plane remain Unknown and are preserved.
    class SparseDepthCheck {
    public:
        SparseDepthCheck(std::vector<SparseCheckView> views, std::span<const glm::dvec3> landmarks,
                         std::stop_token stop);

        [[nodiscard]] size_t contradictedViews() const;
        [[nodiscard]] bool contradicted(size_t view) const {
            const auto& e = evidence_.at(view);
            return e.contradicted_cells > 0 || e.learned_contradicted_cells > 0;
        }

        // Four-state vote at pixel (x, y) of `view` for surface depth `depth`.
        [[nodiscard]] SparseDepthVote pixelVote(size_t view, int x, int y, float depth) const;

        // Copy of `depth` with the contradicted pixels of `view` set to zero.
        [[nodiscard]] core::Tensor maskDepth(size_t view, const core::Tensor& depth) const;

        // One flag per xyz point: 1 where the landmarks contradict the views that placed it.
        // Views whose own depth lies elsewhere have no say, so the far side of a wall survives.
        [[nodiscard]] std::vector<uint8_t> contradictedPoints(std::span<const float> xyz, std::stop_token stop) const;

    private:
        struct FrontCandidate {
            size_t cell = 0;
            double cx_px = 0.0;
            double cy_px = 0.0;
            glm::dvec3 plane_point{0.0};
            glm::dvec3 plane_normal{0.0};
            double plane_depth = 0.0;
            double dense_depth = 0.0;
            double sigma_total = 0.0;
        };
        struct GridEvidence {
            int cols = 0, rows = 0;
            size_t contradicted_cells = 0;
            std::vector<SparseDepthVote> verdict;
            std::vector<float> nearest_contradiction; // Depth of the closest behind-contradicting landmark.
            std::vector<float> median_log_bias;       // Median log(predicted / landmark) in contradicted cells.
            std::vector<float> front_cutoff;          // Upper bound of verified InFrontOfSurface band (plane - margin).
            std::vector<float> front_band_min;        // Lower bound of verified InFrontOfSurface band (preserves closer foreground).
            std::vector<FrontCandidate> front_candidates;
        };
        struct Evidence {
            int cols = 0, rows = 0;
            size_t contradicted_cells = 0;
            size_t learned_contradicted_cells = 0;
            GridEvidence final_grid;
            GridEvidence learned_grid;
        };

        [[nodiscard]] static bool isContradictedVote(SparseDepthVote v) noexcept {
            return v == SparseDepthVote::BehindSurface || v == SparseDepthVote::InFrontOfSurface;
        }
        [[nodiscard]] static GridEvidence examineDepth(const SparseCheckView& view,
                                                       const core::Tensor& depth,
                                                       std::span<const glm::dvec3> landmarks);
        [[nodiscard]] Evidence examine(const SparseCheckView& view, std::span<const glm::dvec3> landmarks) const;
        void verifyFrontCandidates(std::stop_token stop);
        [[nodiscard]] static SparseDepthVote verdictAt(const GridEvidence& grid, int x, int y, float depth);
        [[nodiscard]] static SparseDepthVote learnedVerdictAt(const GridEvidence& grid, int x, int y,
                                                              float depth, float learned_depth, float confidence);

        std::vector<SparseCheckView> views_;
        std::vector<Evidence> evidence_;
    };
} // namespace lfs::slam
