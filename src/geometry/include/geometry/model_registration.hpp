/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <span>
#include <stop_token>
#include <vector>

namespace lfs::geometry {

    // One Gaussian reduced to what registration needs, in the frame the result should map from or to.
    struct RegistrationSplat {
        glm::vec3 position{0.0f};
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 scale{0.0f}; // Standard deviation along each local axis.
        glm::vec3 color{0.5f};
        float opacity = 1.0f;
    };

    // Moves splats by any affine map, including nonuniform scale, shear and reflection. False when the map
    // is singular or not finite, or once a stop is requested; the splats are then in no defined state.
    [[nodiscard]] bool transformSplats(std::vector<RegistrationSplat>& splats, const glm::mat4& transform,
                                       const std::stop_token& stop = {});

    struct RegistrationCloud {
        std::vector<glm::vec3> points;
        std::vector<glm::vec3> colors; // Empty, or one entry per point.
        // Optional. Flat opaque splats that sharpen the final pose to the size of the splats themselves.
        std::vector<RegistrationSplat> details;
    };

    inline constexpr std::size_t DEFAULT_SAMPLE_COUNT = 300'000;

    // Spreads samples over the disks of opaque Gaussians in proportion to their area, so that a wall
    // made of a few large Gaussians weighs as much as the same wall made of many small ones. Splats with
    // values that are not finite are skipped. Returns an empty cloud once a stop is requested.
    [[nodiscard]] RegistrationCloud sampleRegistrationCloud(std::span<const RegistrationSplat> splats,
                                                            std::size_t sample_count = DEFAULT_SAMPLE_COUNT,
                                                            std::uint32_t seed = 1,
                                                            std::stop_token stop = {});

    enum class RegistrationError : std::uint8_t {
        TooFewPoints,
        NoMatch,
        Cancelled,
    };

    struct RegistrationOptions {
        // Moving-to-reference poses to refine next to the ones the search finds.
        std::vector<glm::dmat4> initial_guesses;
        // Searches every rotation, position and scale. Off refines the initial guesses only.
        bool global_search = true;
        std::function<void(float)> progress; // 0..1, called from the calling thread.
        std::stop_token stop;
    };

    struct RegistrationResult {
        glm::dmat4 transform{1.0}; // Moving to reference: uniform scale, rotation, translation.
        double scale = 1.0;
        double overlap = 0.0;    // Shared surface relative to the smaller model, 0..1.
        double rms = 0.0;        // Residual over the shared surface, in reference units.
        double similarity = 0.0; // Shared surface over the union of both models, 0..1.
        double runner_up = 0.0;  // Similarity of the best clearly different pose.
        // How firmly the shared surface holds the pose, 0 when it can slide, turn or grow freely.
        double observability = 0.0;
        bool sharpened = false; // The splats themselves refined the pose, see RegistrationCloud::details.
        // Enough shared surface that determines the pose, and clearly more than any other pose. Do not apply the rest unseen.
        bool reliable = false;
    };

    // Estimates the similarity transform between two models of the same place without an initial pose.
    //
    // Local shape descriptors (FPFH with the support radii of KISS-Matcher, Lim et al. 2025) are matched
    // over a ladder of scales. Matches vote through edge length ratios that must agree in log scale, and
    // 3-cliques of that graph give pose hypotheses (after Sim(3)-TurboReg, Zhou et al. 2026). Hypotheses
    // are ranked by shared surface over the union, which a collapsing scale cannot inflate, and refined
    // with a symmetric point-to-plane ICP (Rusinkiewicz, SIGGRAPH 2019) extended by scale.
    [[nodiscard]] std::expected<RegistrationResult, RegistrationError> registerModels(
        const RegistrationCloud& moving, const RegistrationCloud& reference, const RegistrationOptions& options = {});

} // namespace lfs::geometry
