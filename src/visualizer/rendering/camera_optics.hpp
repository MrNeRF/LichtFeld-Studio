/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "rendering/render_constants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>

namespace lfs::vis {

    // One cell of the aperture grid, clipped to the unit pupil. Its rectangle
    // keeps the area, centroid and per-axis second moment of the clipped cell.
    struct ApertureSample {
        glm::vec2 position{0.0f}; // Camera right and up, in pupil radii.
        glm::vec2 half_extent{0.0f};
        float weight = 0.0f;
    };

    struct ApertureCamera {
        glm::vec3 translation{0.0f};
        rendering::CameraIntrinsics intrinsics;
    };

    // Thin lens shared by the viewport and export. The field of view does not
    // change with focus.
    struct CameraOptics {
        float focus_distance = 0.0f;              // Along the view axis, scene units.
        float pupil_radius = 0.0f;                // Scene units, 0 = off.
        rendering::CameraIntrinsics intrinsics{}; // Pixels of the composed target.
        float output_scale = 1.0f;                // Target pixels per output pixel.

        // An ellipse would need its own blur kernels.
        [[nodiscard]] bool hasSquarePixels() const {
            return std::abs(intrinsics.focal_x / intrinsics.focal_y - 1.0f) <= 1e-3f;
        }

        // Signed radius in target pixels: negative in front of the focus plane.
        [[nodiscard]] float circleOfConfusion(const float depth) const {
            return pupil_radius * intrinsics.focal_y * (1.0f / focus_distance - 1.0f / depth);
        }

        // Moves the camera within the pupil without rotating it. The principal
        // point follows, so the focus plane stays on the same pixels.
        [[nodiscard]] ApertureCamera apertureCamera(const glm::mat3& rotation, const glm::vec3& translation,
                                                    const glm::vec2 position) const {
            const glm::vec2 offset = pupil_radius * position;
            ApertureCamera camera{translation + rotation * glm::vec3(offset, 0.0f), intrinsics};
            camera.intrinsics.center_x += intrinsics.focal_x * offset.x / focus_distance;
            camera.intrinsics.center_y -= intrinsics.focal_y * offset.y / focus_distance;
            return camera;
        }
    };

    // An 8x8 grid over the pupil's bounding square. The four corner cells miss
    // the pupil. The order is fixed, so repeated exports are identical.
    [[nodiscard]] inline const std::array<ApertureSample, 60>& apertureLattice() {
        static const auto lattice = [] {
            constexpr int grid = 8;
            constexpr int points = 400; // Per axis and cell.
            std::array<ApertureSample, 60> samples{};
            std::size_t count = 0;
            double total = 0.0;
            for (int cell = 0; cell < grid * grid; ++cell) {
                const glm::dvec2 corner(cell % grid, cell / grid);
                double inside = 0.0;
                glm::dvec2 sum{0.0};
                glm::dvec2 squares{0.0};
                for (int point = 0; point < points * points; ++point) {
                    const glm::dvec2 local = (glm::dvec2(point % points, point / points) + 0.5) / double(points);
                    const glm::dvec2 p = (corner + local) * (2.0 / grid) - 1.0;
                    if (glm::dot(p, p) < 1.0) {
                        inside += 1.0;
                        sum += p;
                        squares += p * p;
                    }
                }
                if (inside == 0.0)
                    continue;
                const glm::dvec2 centroid = sum / inside;
                samples[count++] = {centroid, glm::sqrt(3.0 * (squares / inside - centroid * centroid)),
                                    static_cast<float>(inside)};
                total += inside;
            }
            for (auto& sample : samples)
                sample.weight = static_cast<float>(sample.weight / total);
            return samples;
        }();
        return lattice;
    }

    // Scratch images of depth of field, in the order of DofSchedule::layers().
    enum class DofImage : std::uint8_t { Near,
                                         Far,
                                         Radii,
                                         Background,
                                         NearResult,
                                         FarResult,
                                         Tiles,
                                         TilesSwap,
                                         Count };

    // Level counts and image sizes of depth of field. They follow the output
    // height, so supersampling changes neither. The tests match camera_dof.comp.
    struct DofSchedule {
        struct Layer {
            const char* name;
            std::uint32_t divisor; // Output pixels per texel of level 0.
            std::uint32_t levels;
        };

        float radius_limit = 0.0f; // Largest blur radius, output pixels.
        std::uint32_t near_levels = 1;
        std::uint32_t layer_levels = 1;
        std::uint32_t background_levels = 1;

        explicit DofSchedule(const std::uint32_t output_height)
            : radius_limit(0.06f * static_cast<float>(output_height)) {
            const auto count = [this](const float reach) {
                std::uint32_t levels = 1;
                while (reach * static_cast<float>(1u << (levels - 1)) < radius_limit)
                    ++levels;
                return levels;
            };
            near_levels = count(15.0f);
            layer_levels = count(11.0f);
            background_levels = count(5.0f);
        }

        [[nodiscard]] bool sameLevels(const DofSchedule& other) const {
            return near_levels == other.near_levels && layer_levels == other.layer_levels &&
                   background_levels == other.background_levels;
        }

        // setup, down, tiles and two dilates, near, far, resolve.
        [[nodiscard]] std::uint32_t passes() const { return background_levels + near_levels + 6; }

        [[nodiscard]] std::array<Layer, static_cast<std::size_t>(DofImage::Count)> layers() const {
            return {{{"near", 2, layer_levels},
                     {"far", 2, layer_levels},
                     {"radii", 2, layer_levels},
                     {"background", 4, background_levels},
                     {"near_result", 2, near_levels},
                     {"far_result", 2, 1},
                     {"tiles", 16, 1},
                     {"tiles_swap", 16, 1}}};
        }

        // The coarsest background texel is a whole texel, so all levels align.
        [[nodiscard]] std::uint32_t paddedSize(const std::uint32_t output_size) const {
            const std::uint32_t bucket = std::max(128u, 2u << background_levels);
            return (output_size + bucket - 1) / bucket * bucket;
        }

        [[nodiscard]] std::uint64_t scratchBytes(const std::uint32_t output_width, const std::uint32_t output_height) const {
            std::uint64_t texels = 0;
            for (const auto& layer : layers()) {
                const std::uint64_t base = static_cast<std::uint64_t>(paddedSize(output_width) / layer.divisor) *
                                           (paddedSize(output_height) / layer.divisor);
                for (std::uint32_t level = 0; level < layer.levels; ++level)
                    texels += base >> (2 * level);
            }
            return texels * 8; // RGBA16F
        }
    };

} // namespace lfs::vis
