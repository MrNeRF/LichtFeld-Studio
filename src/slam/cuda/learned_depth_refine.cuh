/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <core/tensor.hpp>
#include <cstdint>
#include <glm/glm.hpp>
#include <limits>
#include <span>
#include <vector>

namespace lfs::slam {

    struct LearnedDepthRefineSource {
        core::Tensor rgb;
        int width = 0, height = 0;
        float fx = 0, fy = 0, cx = 0, cy = 0;
        glm::mat3 rotation{1};
        glm::vec3 center{0};
        uint32_t keyframe_id = 0;
        double timestamp = std::numeric_limits<double>::quiet_NaN();
        unsigned lens_index = 0;
        uint64_t rgb_revision = 0;
        uint64_t rgb_hash = 0;
        uint64_t mask_hash = 0;
        // Optional immutable uint8 [H,W]. Invalid/omitted means every pixel is measured.
        // Zero is unmeasured; nonzero is real image support. Never infer this from RGB.
        core::Tensor valid_mask;
    };

    struct LearnedDepthRefineSelection {
        size_t source_index = 0;
        float baseline = 0, baseline_fraction = 0, overlap = 0, score = 0;
    };

    struct LearnedDepthRefineSelectionStats {
        size_t candidates = 0, physical_candidates = 0, eligible = 0, eligible_legacy_baseline = 0;
        float median_seed_depth = 0, stereo_baseline = 0;
        size_t pool_faces = 0, pool_physical_images = 0, pool_rgb_resident = 0;
        size_t rejected_same_physical = 0, rejected_baseline_small = 0, rejected_baseline_large = 0;
        size_t rejected_overlap = 0, eligible_candidates = 0;
    };

    struct LearnedDepthRefineSeedChange {
        bool revise = false;
        bool changed = false, pure_scale = false;
        double rescale = 1;
    };

    LearnedDepthRefineSeedChange learnedDepthRefineSeedChange(
        std::span<const float> revision_depth, std::span<const float> seed_depth,
        std::span<const float> accepted_depth, int width, int height);

    bool learnedDepthRefineCameraMatches(const LearnedDepthRefineSource& witness,
                                         const LearnedDepthRefineSource& current, float median_depth);
    bool learnedDepthRefineRelativeCameraMatches(const LearnedDepthRefineSource& reference_witness,
                                                 const LearnedDepthRefineSource& source_witness, const LearnedDepthRefineSource& reference,
                                                 const LearnedDepthRefineSource& source, float median_depth);
    bool learnedDepthRefineImageMatches(const LearnedDepthRefineSource& witness,
                                        const LearnedDepthRefineSource& current);
    glm::vec4 learnedDepthRefineScaleIntrinsics(const LearnedDepthRefineSource& source, float scale_x, float scale_y);

    struct LearnedDepthRefineSelectionCache {
        struct Pair {
            uint32_t id = 0;
            glm::mat3 rotation{1};
            glm::vec3 translation{0};
            glm::vec4 intrinsics{0};
            float overlap = 0;
        };
        uint64_t seed_revision = 0;
        float median = 0;
        glm::vec4 reference_intrinsics{0};
        std::vector<Pair> pairs;
    };

    std::vector<LearnedDepthRefineSelection> selectLearnedDepthSources(
        const LearnedDepthRefineSource& reference, std::span<const float> seed_depth,
        std::span<const LearnedDepthRefineSource> sources, LearnedDepthRefineSelectionStats* stats = nullptr,
        LearnedDepthRefineSelectionCache* cache = nullptr, int maximum_sources = 5,
        bool timestamp_diverse = true);

    struct LearnedDepthRefineOptions {
        float depth_band_min = .92f, depth_band_max = 1.08f;
        int candidate_count = 33;
        int patch_size = 11;
        float agreement_ratio = 1.015f;
        float cost_gate = .5f;
        float curve_margin = .1f;
        int minimum_agreeing_sources = 2;
        float sigma_spatial = 5.f, sigma_color = .2f;
        float variance_floor = 1e-5f;
        bool pyramid = false;
    };

    struct LearnedDepthRefineResult {
        core::Tensor depth, normal, confidence;
        size_t supported = 0, evaluated = 0;
        // Unbracketed winning search candidates returned as exact seed with confidence zero.
        size_t censored_band_edge = 0;
        double seconds = 0;
        std::vector<uint32_t> witness_pairs;
        std::vector<float> summed_costs;
    };

    LearnedDepthRefineResult refineLearnedDepth(
        const LearnedDepthRefineSource& reference, std::span<const float> seed_depth,
        std::span<const float> seed_normal, std::span<const LearnedDepthRefineSource> sources,
        const LearnedDepthRefineOptions& options, cudaStream_t stream);

    // Release cached layered CUDA textures between SLAM sessions (e.g. before 3DGS training).
    void releaseLearnedDepthRefineGpuCache() noexcept;

} // namespace lfs::slam
