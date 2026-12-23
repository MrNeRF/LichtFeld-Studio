/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "rendering/camera_optics.hpp"
#include "rendering/frame_contract.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>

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

    TEST(CameraOptics, ApertureLatticeKeepsDiskMoments) {
        const auto samples = lfs::vis::apertureLattice();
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
} // namespace
