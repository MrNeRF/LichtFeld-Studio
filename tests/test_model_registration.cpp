/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "geometry/model_registration.hpp"

#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <random>

namespace {
    using namespace lfs::geometry;

    struct Box {
        glm::vec3 low, high, color;
    };

    // A furnished floor of 12 x 8 units. The seed decides the furniture.
    std::vector<Box> makeRoom(const unsigned seed) {
        std::mt19937 random(seed);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        std::vector<Box> boxes{
            {{0, 0, 0}, {12, 8, 0.02f}, {0.5f, 0.4f, 0.3f}},
            {{0, 0, 0}, {12, 0.02f, 2.6f}, {0.9f, 0.9f, 0.85f}},
            {{0, 7.98f, 0}, {12, 8, 2.6f}, {0.8f, 0.9f, 0.9f}},
        };
        for (int i = 0; i < 26; ++i) {
            const glm::vec3 low(unit(random) * 11.0f, unit(random) * 7.0f, unit(random) < 0.7f ? 0.0f : unit(random) * 1.5f);
            const glm::vec3 size(0.2f + unit(random), 0.2f + unit(random), 0.2f + 1.4f * unit(random));
            boxes.push_back({low, low + size, {unit(random), unit(random), unit(random)}});
        }
        return boxes;
    }

    // One capture: its own samples, noise, floaters and exposure, over part of the room.
    RegistrationCloud capture(const std::vector<Box>& room, const unsigned seed, const float from, const float to,
                              const glm::dmat4& pose, const std::size_t count, const float exposure) {
        std::mt19937 random(seed);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        std::normal_distribution<float> noise(0.0f, 0.008f);
        std::vector<double> areas;
        for (const auto& box : room) {
            const auto s = box.high - box.low;
            for (const double area : {s.y * s.z, s.x * s.z, s.x * s.y})
                areas.insert(areas.end(), 2, area);
        }
        std::discrete_distribution<std::size_t> face(areas.begin(), areas.end());
        RegistrationCloud out;
        const auto add = [&](const glm::vec3& p, const glm::vec3& color) {
            out.points.emplace_back(pose * glm::dvec4(p, 1.0));
            out.colors.push_back(glm::min(color * exposure, 1.0f));
        };
        while (out.points.size() < count) {
            const auto f = face(random);
            const auto& box = room[f / 6];
            const int axis = static_cast<int>(f % 6 / 2);
            glm::vec3 t(unit(random), unit(random), unit(random));
            t[axis] = static_cast<float>(f % 2);
            const glm::vec3 p = box.low + t * (box.high - box.low);
            if (p.x >= from && p.x <= to)
                add(p + glm::vec3(noise(random), noise(random), noise(random)), box.color);
        }
        for (std::size_t i = 0; i < count / 50; ++i)
            add({from + unit(random) * (to - from), unit(random) * 8.0f, unit(random) * 3.0f}, glm::vec3(unit(random)));
        return out;
    }

    glm::dmat4 similarity(const double scale, const double degrees, const glm::dvec3& axis, const glm::dvec3& offset) {
        return glm::scale(glm::rotate(glm::translate(glm::dmat4(1.0), offset), glm::radians(degrees), glm::normalize(axis)), glm::dvec3(scale));
    }

    // Largest distance between where the estimate and the truth place the corners of the room.
    double cornerError(const glm::dmat4& estimate, const glm::dmat4& pose) {
        double worst = 0.0;
        for (int i = 0; i < 8; ++i) {
            const glm::dvec4 corner(i & 1 ? 12.0 : 0.0, i & 2 ? 8.0 : 0.0, i & 4 ? 2.6 : 0.0, 1.0);
            worst = std::max(worst, glm::length(glm::dvec3(estimate * pose * corner - corner)));
        }
        return worst;
    }

    constexpr std::size_t SAMPLES = 120'000;
} // namespace

TEST(ModelRegistration, RecoversRotationScaleAndPositionFromPartialOverlap) {
    const auto room = makeRoom(3);
    const auto pose = similarity(0.37, 147.0, {0.4, -1.0, 0.7}, {31.0, -8.0, 5.0});
    const auto moving = capture(room, 11, 0.0f, 8.5f, pose, SAMPLES, 0.75f);
    const auto reference = capture(room, 12, 3.5f, 12.0f, glm::dmat4(1.0), SAMPLES / 2, 1.0f);
    const auto result = registerModels(moving, reference);
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->reliable) << result->similarity << ' ' << result->overlap << ' ' << result->runner_up;
    EXPECT_NEAR(result->scale * 0.37, 1.0, 0.01);
    EXPECT_LT(cornerError(result->transform, pose), 0.12);
}

TEST(ModelRegistration, RecoversLargeScaleGapInBothDirections) {
    const auto room = makeRoom(5);
    for (const double scale : {0.02, 50.0}) {
        SCOPED_TRACE(scale);
        const auto pose = similarity(scale, 80.0, {1.0, 0.2, 0.1}, {2.0, 4.0, -900.0});
        const auto result = registerModels(capture(room, 21, 0.0f, 12.0f, pose, SAMPLES, 1.0f),
                                           capture(room, 22, 0.0f, 12.0f, glm::dmat4(1.0), SAMPLES, 1.0f));
        ASSERT_TRUE(result);
        EXPECT_TRUE(result->reliable);
        EXPECT_LT(cornerError(result->transform, pose), 0.12);
    }
}

TEST(ModelRegistration, RejectsDifferentPlaces) {
    const auto result = registerModels(capture(makeRoom(7), 31, 0.0f, 12.0f, similarity(1.7, 40.0, {0, 0, 1}, {1, 2, 3}), SAMPLES, 1.0f),
                                       capture(makeRoom(8), 32, 0.0f, 12.0f, glm::dmat4(1.0), SAMPLES, 1.0f));
    EXPECT_TRUE(!result || !result->reliable) << result->similarity << ' ' << result->overlap << ' ' << result->runner_up;
}

TEST(ModelRegistration, RefinesAGuessWithoutSearching) {
    const auto room = makeRoom(3);
    const auto pose = similarity(2.5, 200.0, {0.1, 0.3, 1.0}, {-4.0, 0.0, 1.0});
    RegistrationOptions options;
    options.global_search = false;
    options.initial_guesses.push_back(similarity(1.03, 3.0, {1.0, 1.0, 0.0}, {0.1, -0.08, 0.05}) * glm::inverse(pose));
    const auto result = registerModels(capture(room, 41, 0.0f, 7.5f, pose, SAMPLES, 1.0f),
                                       capture(room, 42, 4.5f, 12.0f, glm::dmat4(1.0), SAMPLES, 1.0f), options);
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->reliable);
    EXPECT_LT(cornerError(result->transform, pose), 0.15);
}

TEST(ModelRegistration, ReportsTooFewPointsAndCancellation) {
    const auto cloud = capture(makeRoom(3), 51, 0.0f, 12.0f, glm::dmat4(1.0), SAMPLES, 1.0f);
    const auto empty = registerModels({}, cloud);
    ASSERT_FALSE(empty);
    EXPECT_EQ(empty.error(), RegistrationError::TooFewPoints);

    std::stop_source stop;
    RegistrationOptions options;
    options.stop = stop.get_token();
    options.progress = [&](const float progress) {
        if (progress > 0.1f)
            stop.request_stop();
    };
    const auto cancelled = registerModels(cloud, cloud, options);
    ASSERT_FALSE(cancelled);
    EXPECT_EQ(cancelled.error(), RegistrationError::Cancelled);
}

TEST(ModelRegistration, SamplesSurfaceAreaInsteadOfSplatCount) {
    // The left half of a wall is one large Gaussian per unit, the right half a hundred small ones.
    std::vector<RegistrationSplat> splats;
    for (int x = 0; x < 20; ++x) {
        for (int y = 0; y < 20; ++y) {
            if (x < 10) {
                splats.push_back({.position = {x + 0.5f, y + 0.5f, 0.0f}, .scale = {0.4f, 0.4f, 0.001f}});
                continue;
            }
            for (int k = 0; k < 100; ++k)
                splats.push_back({.position = {x + (k % 10) * 0.1f + 0.05f, y + (k / 10) * 0.1f + 0.05f, 0.0f}, .scale = {0.04f, 0.04f, 0.0001f}});
        }
    }
    splats.push_back({.position = {5.0f, 5.0f, 40.0f}, .scale = glm::vec3(30.0f)});                 // Sky
    splats.push_back({.position = {5.0f, 5.0f, 9.0f}, .scale = glm::vec3(0.4f), .opacity = 0.01f}); // Haze
    const auto cloud = sampleRegistrationCloud(splats, 20'000);
    ASSERT_EQ(cloud.points.size(), 20'000u);
    std::size_t left = 0;
    for (const auto& p : cloud.points) {
        EXPECT_LT(std::abs(p.z), 0.1f);
        left += p.x < 10.0f;
    }
    EXPECT_NEAR(static_cast<double>(left) / 20'000.0, 0.5, 0.05);
}
