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
#include <limits>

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
        glm::vec2 ortho_shear{0.0f}; // Camera right and up per unit axial depth offset.
    };

    // Entrance pupil radius in scene units for a perspective thin lens.
    [[nodiscard]] inline float depthOfFieldPupilRadius(const float focal_length_mm, const float aperture_fstop,
                                                       const float scene_units_per_meter) {
        return focal_length_mm * scene_units_per_meter / (2000.0f * aperture_fstop);
    }

    // Object-space ray slope tan(theta) = M / (2 * fstop) for an orthographic thin lens.
    // Matches the perspective CoC slope at the equivalent framing distance d_eq = f_y / ortho_scale.
    [[nodiscard]] inline float depthOfFieldOrthoSlope(const float aperture_fstop, const float scene_units_per_meter,
                                                      const float vertical_world_extent) {
        if (!std::isfinite(vertical_world_extent) || vertical_world_extent <= 0.0f)
            return 0.0f;
        return rendering::SENSOR_HEIGHT_35MM * scene_units_per_meter /
               (2000.0f * aperture_fstop * vertical_world_extent);
    }

    // Thin lens shared by the viewport and export. The field of view does not
    // change with focus.
    struct CameraOptics {
        float focus_distance = 0.0f;              // Signed axial depth along the view axis, scene units.
        float pupil_radius = 0.0f;                // Perspective: scene units; orthographic: ray slope tan(theta). 0 = off.
        rendering::CameraIntrinsics intrinsics{}; // Pixels of the composed target (orthographic: focal = ortho_scale).
        float output_scale = 1.0f;                // Target pixels per output pixel.
        bool orthographic = false;

        // An ellipse would need its own blur kernels.
        [[nodiscard]] bool hasSquarePixels() const {
            return intrinsics.focal_y > 0.0f &&
                   std::abs(intrinsics.focal_x / intrinsics.focal_y - 1.0f) <= 1e-3f;
        }

        // Signed radius in target pixels: negative in front of the focus plane.
        [[nodiscard]] float circleOfConfusion(const float depth) const {
            if (orthographic) {
                if (!std::isfinite(depth))
                    return std::numeric_limits<float>::infinity();
                return pupil_radius * intrinsics.focal_y * (depth - focus_distance);
            }
            return pupil_radius * intrinsics.focal_y * (1.0f / focus_distance - 1.0f / depth);
        }

        // Perspective: moves the camera within the pupil without rotating it, shifting
        // the principal point so the focus plane stays on the same pixels.
        // Orthographic: keeps the eye fixed and shears parallel rays around the focus plane.
        [[nodiscard]] ApertureCamera apertureCamera(const glm::mat3& rotation, const glm::vec3& translation,
                                                    const glm::vec2 position) const {
            if (orthographic)
                return {translation, intrinsics, pupil_radius * position};
            const glm::vec2 offset = pupil_radius * position;
            ApertureCamera camera{translation + rotation * glm::vec3(offset, 0.0f), intrinsics};
            camera.intrinsics.center_x += intrinsics.focal_x * offset.x / focus_distance;
            camera.intrinsics.center_y -= intrinsics.focal_y * offset.y / focus_distance;
            return camera;
        }
    };

    // Camera effects over a composed scene: depth of field, haze and chromatic aberration.
    struct CameraDepthOfField {
        CameraOptics lens; // Without intrinsics, the pass derives them from its target size.
        float focal_length_mm = 0.0f;
        float ortho_extent_world = 0.0f; // Vertical world extent (scene units) when deriving orthographic intrinsics.
        glm::vec2 ortho_shear{0.0f};     // Oblique orthographic ray tilt (right, up per unit axial depth offset).
        float near_plane = 0.0f;
        float far_plane = 0.0f;
        glm::vec2 chromatic{0.0f};
        glm::vec4 air{0.0f};
        glm::vec4 atmosphere{0.0f};
        glm::vec4 camera_rotation{0.0f};
        glm::vec4 atmosphere_origin{0.0f};
        glm::vec2 half_extent{0.0f}; // Aperture cell of this render, in pupil radii. 0 = the whole pupil.

        [[nodiscard]] bool needsDepth() const { return lens.pupil_radius > 0.0f || air.w > 0.0f; }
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

        // setup, far_bin (layer_levels - 1), down, tiles and two dilates, near, far (layer_levels), resolve.
        [[nodiscard]] std::uint32_t passes() const { return background_levels + near_levels + 2 * layer_levels + 4; }

        [[nodiscard]] std::array<Layer, static_cast<std::size_t>(DofImage::Count)> layers() const {
            return {{{"near", 2, layer_levels},
                     {"far", 2, layer_levels},
                     {"radii", 2, layer_levels},
                     {"background", 4, background_levels},
                     {"near_result", 2, near_levels},
                     {"far_result", 2, layer_levels},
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
