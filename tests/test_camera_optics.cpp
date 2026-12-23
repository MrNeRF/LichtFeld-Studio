/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "rendering/camera_optics.hpp"
#include "rendering/frame_contract.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace {
    using lfs::rendering::FrameView;
    using lfs::vis::CameraOptics;

    glm::vec2 projectToPixels(const FrameView& view, const glm::vec3& point) {
        const glm::vec4 clip = view.getProjectionMatrix() * view.getViewMatrix() * glm::vec4(point, 1.0f);
        return (glm::vec2(clip.x, -clip.y) / clip.w * 0.5f + 0.5f) * glm::vec2(view.size);
    }

    TEST(CameraOptics, ApertureShiftMatchesThinLens) {
        FrameView base;
        base.size = {1920, 1080};
        base.focal_length_mm = 35.0f;
        CameraOptics optics{.focus_distance = 4.0f, .pupil_radius = 0.05f, .intrinsics = base.getCameraIntrinsics()};
        optics.intrinsics.center_x += 37.0f; // The base camera may be off-centre too.
        optics.intrinsics.center_y -= 21.0f;

        base.rotation = glm::mat3(glm::rotate(glm::mat4(1.0f), 0.7f, glm::normalize(glm::vec3(1.0f, 2.0f, -0.5f))));
        base.translation = {0.3f, -0.2f, 0.5f};
        base.intrinsics_override = optics.intrinsics;

        for (const float depth : {0.5f, 4.0f, 40.0f, 1.0e6f}) {
            const glm::vec3 point = base.rotation * (depth * glm::vec3(0.2f, -0.1f, -1.0f)) + base.translation;
            const glm::vec2 center = projectToPixels(base, point);
            for (const glm::vec2 position : {glm::vec2(0.6f, 0.7f), glm::vec2(-0.6f, 0.7f),
                                             glm::vec2(0.6f, -0.7f), glm::vec2(-0.6f, -0.7f)}) {
                SCOPED_TRACE(testing::Message() << "depth " << depth << ", pupil " << position.x << ' ' << position.y);
                const auto camera = optics.apertureCamera(base.rotation, base.translation, position);
                FrameView shifted = base;
                shifted.translation = camera.translation;
                shifted.intrinsics_override = camera.intrinsics;

                const glm::vec2 moved = projectToPixels(shifted, point) - center;
                const glm::vec2 image_offset = 0.05f * glm::vec2(position.x, -position.y);
                const glm::vec2 expected = glm::vec2(optics.intrinsics.focal_x, optics.intrinsics.focal_y) *
                                           image_offset * (1.0f / 4.0f - 1.0f / depth);
                EXPECT_NEAR(moved.x, expected.x, 5e-3f);
                EXPECT_NEAR(moved.y, expected.y, 5e-3f);
                EXPECT_NEAR(optics.circleOfConfusion(depth) * position.x, expected.x, 1e-3f);
            }
        }
        EXPECT_LT(optics.circleOfConfusion(0.5f), 0.0f);
        EXPECT_EQ(optics.circleOfConfusion(4.0f), 0.0f);
    }

    TEST(CameraOptics, OrthographicApertureShearMatchesThinLens) {
        FrameView base;
        base.size = {1920, 1080};
        base.orthographic = true;
        base.ortho_scale = 320.0f;
        base.rotation = glm::mat3(glm::rotate(glm::mat4(1.0f), 0.7f, glm::normalize(glm::vec3(1.0f, 2.0f, -0.5f))));
        base.translation = {0.3f, -0.2f, 0.5f};

        for (const float focus : {-2.5f, 0.0f, 4.0f}) {
            CameraOptics optics{.focus_distance = focus,
                                .pupil_radius = 0.04f,
                                .intrinsics = base.getCameraIntrinsics(),
                                .orthographic = true};
            for (const float depth : {-6.0f, -2.5f, 0.0f, 2.0f, 4.0f, 12.0f}) {
                const glm::vec3 point = base.rotation * glm::vec3(0.4f, -0.3f, -depth) + base.translation;
                const glm::vec2 center = projectToPixels(base, point);
                for (const glm::vec2 position : {glm::vec2(0.6f, 0.7f), glm::vec2(-0.6f, 0.7f),
                                                 glm::vec2(0.6f, -0.7f), glm::vec2(-0.6f, -0.7f)}) {
                    SCOPED_TRACE(testing::Message() << "focus " << focus << ", depth " << depth
                                                    << ", pupil " << position.x << ' ' << position.y);
                    const auto camera = optics.apertureCamera(base.rotation, base.translation, position);
                    FrameView shifted = base;
                    shifted.translation = camera.translation;
                    shifted.ortho_shear = camera.ortho_shear;
                    shifted.ortho_focus_distance = focus;
                    ASSERT_TRUE(lfs::rendering::isOrthographicProjection(shifted.getProjectionMatrix()));

                    const glm::vec2 moved = projectToPixels(shifted, point) - center;
                    const float coc = optics.circleOfConfusion(depth);
                    const glm::vec2 expected{coc * position.x, -coc * position.y};
                    EXPECT_NEAR(moved.x, expected.x, 1e-3f);
                    EXPECT_NEAR(moved.y, expected.y, 1e-3f);
                }
            }
            EXPECT_LT(optics.circleOfConfusion(focus - 1.0f), 0.0f);
            EXPECT_EQ(optics.circleOfConfusion(focus), 0.0f);
            EXPECT_GT(optics.circleOfConfusion(focus + 1.0f), 0.0f);
            EXPECT_TRUE(std::isinf(optics.circleOfConfusion(std::numeric_limits<float>::infinity())));
        }
    }

    TEST(CameraOptics, OrthographicMatchesPerspectiveSlopeAtEquivalentDistance) {
        constexpr float focal_length_mm = 50.0f;
        constexpr float aperture_fstop = 2.0f;
        constexpr float scene_units_per_meter = 3.0f;

        FrameView persp;
        persp.size = {1920, 1080};
        persp.focal_length_mm = focal_length_mm;
        const float focus = 5.0f;
        const auto persp_intr = persp.getCameraIntrinsics();
        const float ortho_scale = persp_intr.focal_y / focus;
        const float vertical_extent = static_cast<float>(persp.size.y) / ortho_scale;

        CameraOptics persp_optics{.focus_distance = focus,
                                  .pupil_radius = lfs::vis::depthOfFieldPupilRadius(focal_length_mm, aperture_fstop, scene_units_per_meter),
                                  .intrinsics = persp_intr};
        FrameView ortho = persp;
        ortho.orthographic = true;
        ortho.ortho_scale = ortho_scale;
        CameraOptics ortho_optics{.focus_distance = focus,
                                  .pupil_radius = lfs::vis::depthOfFieldOrthoSlope(aperture_fstop, scene_units_per_meter, vertical_extent),
                                  .intrinsics = ortho.getCameraIntrinsics(),
                                  .orthographic = true};

        const float persp_analytical = persp_optics.pupil_radius * persp_intr.focal_y / (focus * focus);
        const float ortho_analytical = ortho_optics.pupil_radius * ortho_scale;
        EXPECT_NEAR(ortho_analytical, persp_analytical, 1e-5f);

        constexpr float dz = 1e-2f;
        const float persp_slope = (persp_optics.circleOfConfusion(focus + dz) - persp_optics.circleOfConfusion(focus - dz)) / (2.0f * dz);
        const float ortho_slope = (ortho_optics.circleOfConfusion(focus + dz) - ortho_optics.circleOfConfusion(focus - dz)) / (2.0f * dz);
        EXPECT_NEAR(ortho_slope, persp_slope, 1e-3f);
    }

    TEST(CameraOptics, ApertureLatticeKeepsDiskMoments) {
        const auto& samples = lfs::vis::apertureLattice();
        ASSERT_EQ(samples.size(), 60u);
        double weight = 0.0;
        double second_moment = 0.0;
        glm::dvec2 centroid{0.0};
        for (const auto& sample : samples) {
            EXPECT_GT(sample.weight, 0.0f);
            EXPECT_LT(glm::length(sample.position), 1.0f);
            EXPECT_GT(glm::min(sample.half_extent.x, sample.half_extent.y), 0.0f);
            EXPECT_LE(glm::max(sample.half_extent.x, sample.half_extent.y), 0.125f);
            weight += sample.weight;
            centroid += glm::dvec2(sample.position) * double(sample.weight);
            second_moment += sample.weight * (glm::dot(sample.position, sample.position) +
                                              glm::dot(sample.half_extent, sample.half_extent) / 3.0f);
        }
        EXPECT_NEAR(weight, 1.0, 1e-6);
        EXPECT_NEAR(centroid.x, 0.0, 1e-7);
        EXPECT_NEAR(centroid.y, 0.0, 1e-7);
        EXPECT_NEAR(second_moment, 0.5, 1e-5);
    }

    TEST(CameraOptics, RejectsNonSquarePixels) {
        CameraOptics optics{.intrinsics = {1000.0f, 1000.0f, 960.0f, 540.0f}};
        EXPECT_TRUE(optics.hasSquarePixels());
        optics.intrinsics.focal_x = 1000.5f;
        EXPECT_TRUE(optics.hasSquarePixels());
        optics.intrinsics.focal_x = 1002.0f;
        EXPECT_FALSE(optics.hasSquarePixels());
        optics.intrinsics.focal_x = 998.0f;
        EXPECT_FALSE(optics.hasSquarePixels());
        EXPECT_FALSE(CameraOptics{}.hasSquarePixels());
    }

    TEST(DofSchedule, LevelsAndMemoryFollowTheOutputHeight) {
        using lfs::vis::DofSchedule;
        constexpr double mib = 1024.0 * 1024.0;
        const DofSchedule hd(1080);
        EXPECT_EQ(hd.passes(), 15u);
        EXPECT_EQ(hd.near_levels, 4u);
        EXPECT_EQ(hd.layer_levels, 4u);
        EXPECT_EQ(hd.background_levels, 5u); // 4 to 64 output pixels.
        EXPECT_EQ(hd.paddedSize(1080), 1152u);
        EXPECT_NEAR(hd.scratchBytes(1920, 1080) / mib, 28.2, 0.1);

        const DofSchedule uhd(2160);
        EXPECT_EQ(uhd.passes(), 17u);
        EXPECT_EQ(uhd.near_levels, 5u);
        EXPECT_EQ(uhd.layer_levels, 5u);
        EXPECT_EQ(uhd.background_levels, 6u); // 4 to 128 output pixels.
        EXPECT_EQ(uhd.paddedSize(2160), 2176u);
        EXPECT_NEAR(uhd.scratchBytes(3840, 2160) / mib, 106.6, 0.1);
    }

    TEST(DofSchedule, EveryHeightCoversItsLargestRadiusWithWholeTexels) {
        for (std::uint32_t height = 1; height <= 16384; ++height) {
            SCOPED_TRACE(height);
            const lfs::vis::DofSchedule schedule(height);
            // The last level of each pyramid, as camera_dof.comp and camera_dof_resolve.frag test it.
            ASSERT_GE(7.5f * static_cast<float>(1u << schedule.near_levels), schedule.radius_limit);
            ASSERT_GE(5.5f * static_cast<float>(1u << schedule.layer_levels), schedule.radius_limit);
            ASSERT_GE(3.0f * static_cast<float>(1u << schedule.background_levels), 1.2f * schedule.radius_limit * 0.999999f);
            // down() reads the near level that it writes to, and the background has the most levels.
            ASSERT_GE(schedule.layer_levels, schedule.near_levels);
            ASSERT_GE(schedule.background_levels, schedule.layer_levels);
            for (const auto& layer : schedule.layers())
                ASSERT_EQ(schedule.paddedSize(height) % (layer.divisor << (layer.levels - 1)), 0u) << layer.name;
        }
    }

    // The shader divides by these sums, so a wrong entry changes the exposure of every blur.
    TEST(DofShader, DiskMassTableMatchesItsKernels) {
        std::ifstream file(PROJECT_ROOT_PATH "/src/visualizer/rendering/resources/viewport/camera_optics.glsl");
        ASSERT_TRUE(file);
        const std::string source{std::istreambuf_iterator<char>(file), {}};
        const auto start = source.find("DISK_MASS[139] = float[](");
        ASSERT_NE(start, std::string::npos);
        std::istringstream lines(source.substr(source.find('(', start) + 1, source.find(';', start) - source.find('(', start) - 1));
        std::vector<double> table;
        for (std::string line; std::getline(lines, line);) {
            line.resize(std::min(line.size(), line.find("//")));
            std::ranges::replace_if(line, [](const char c) { return c == ',' || c == ')'; }, ' ');
            std::istringstream values(line);
            for (double value; values >> value;)
                table.push_back(value);
        }
        ASSERT_EQ(table.size(), 139u);

        struct Kernel {
            double shrink, lift;
            int first, count, reach;
        };
        for (const Kernel& kernel : {Kernel{0.0, 0.0, 0, 25, 4}, Kernel{2.0, 6.0, 25, 57, 8}, Kernel{3.0, 6.0, 82, 57, 8}}) {
            for (int i = 0; i < kernel.count; ++i) {
                const double q = (i + 4) / 8.0; // Entry 0 is half a texel.
                const double size = std::max(q * q + kernel.shrink, 1.0);
                double mass = 0.0;
                for (int y = -kernel.reach; y <= kernel.reach; ++y)
                    for (int x = -kernel.reach; x <= kernel.reach; ++x)
                        if (const double d2 = x * x + y * y; d2 < kernel.reach * kernel.reach)
                            mass += std::clamp(q - std::sqrt(d2) + 0.5, 0.0, 1.0) * (1.0 + kernel.lift * d2 / (size * size));
                EXPECT_NEAR(table[kernel.first + i] / mass, 1.0, 1e-6) << "kernel at " << kernel.first << ", entry " << i;
            }
        }
    }
} // namespace
