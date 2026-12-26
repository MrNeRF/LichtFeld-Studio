/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "geometry/model_registration.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <thread>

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

// Surfaces that slide along themselves agree perfectly wherever they end up. Identity is among the
// guesses, as in the align tool, so a pose always comes out and only the evidence can reject it.
TEST(ModelRegistration, RejectsSurfacesThatDoNotDetermineThePose) {
    const auto cloud = [](const bool corridor, const float shift, const unsigned seed) {
        std::mt19937 random(seed);
        std::uniform_real_distribution<float> along(-100.0f, 100.0f), across(-10.0f, 10.0f);
        std::normal_distribution<float> noise(0.0f, 0.05f);
        RegistrationCloud out;
        for (int i = 0; i < 60'000; ++i) {
            if (!corridor) {
                out.points.emplace_back(along(random) + shift, 0.0f, along(random));
                continue;
            }
            const float side = i & 1 ? 10.0f : -10.0f;
            const float a = across(random);
            out.points.emplace_back((i & 2 ? glm::vec3(side, a, along(random) + shift) : glm::vec3(a, side, along(random) + shift)) +
                                    glm::vec3(noise(random), noise(random), noise(random)));
        }
        return out;
    };
    RegistrationOptions options;
    options.initial_guesses.emplace_back(1.0);
    for (const bool search : {true, false}) {
        options.global_search = search;
        for (const float shift : {50.0f, 100.0f, 180.0f}) {
            SCOPED_TRACE(shift);
            const auto plane = registerModels(cloud(false, shift, 1), cloud(false, 0.0f, 1), options);
            EXPECT_TRUE(!plane || !plane->reliable) << plane->similarity << ' ' << plane->observability;
        }
        const auto corridor = registerModels(cloud(true, 40.0f, 1), cloud(true, 0.0f, 2), options);
        EXPECT_TRUE(!corridor || !corridor->reliable) << corridor->similarity << ' ' << corridor->observability;
    }
}

TEST(ModelRegistration, ReportsEvidenceForTheReturnedPose) {
    const auto room = makeRoom(3);
    const auto pose = similarity(0.5, 30.0, {0, 0, 1}, {3, 0, 0});
    const auto moving = capture(room, 61, 0.0f, 12.0f, pose, SAMPLES, 1.0f);
    const auto reference = capture(room, 62, 0.0f, 12.0f, glm::dmat4(1.0), SAMPLES, 1.0f);
    const auto result = registerModels(moving, reference);
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->reliable);
    EXPECT_GT(result->rms, 0.001); // The captures carry 0.008 of noise.
    EXPECT_LT(result->rms, 0.03);
    EXPECT_GT(result->observability, 0.02);

    // A pose that was still moving when it was returned would move on from here.
    RegistrationOptions again;
    again.global_search = false;
    again.initial_guesses.push_back(result->transform);
    const auto repeated = registerModels(moving, reference, again);
    ASSERT_TRUE(repeated);
    EXPECT_LT(cornerError(repeated->transform * glm::inverse(result->transform), glm::dmat4(1.0)), 0.02);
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

// Two captures as splats, small ones on one side of the room as if the camera stood there. The details have
// to bring the pose below the size of the voxels that the search works with, despite another exposure.
TEST(ModelRegistration, SharpensThePoseWithTheSplatsThemselves) {
    const auto room = makeRoom(3);
    const auto scan = [&](const unsigned seed, const glm::dmat4& pose, const float exposure) {
        std::mt19937 random(seed);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        std::normal_distribution<float> noise(0.0f, 0.001f);
        std::vector<double> areas;
        for (const auto& box : room) {
            const auto s = box.high - box.low;
            for (const double area : {s.y * s.z, s.x * s.z, s.x * s.y})
                areas.insert(areas.end(), 2, area);
        }
        std::discrete_distribution<std::size_t> face(areas.begin(), areas.end());
        std::vector<RegistrationSplat> splats(150'000);
        for (auto& splat : splats) {
            const auto f = face(random);
            const auto& box = room[f / 6];
            const int axis = static_cast<int>(f % 6 / 2);
            glm::vec3 t(unit(random), unit(random), unit(random));
            t[axis] = static_cast<float>(f % 2);
            const glm::vec3 p = box.low + t * (box.high - box.low);
            const float size = 0.006f + 0.004f * p.x;
            splat.position = p + glm::vec3(noise(random), noise(random), noise(random));
            splat.scale = glm::vec3(size);
            splat.scale[axis] = 0.05f * size;
            const float pattern = 0.5f + 0.25f * (std::sin(9.0f * p.x + 4.0f * p.z) + std::sin(11.0f * p.y - 5.0f * p.z));
            splat.color = exposure * glm::mix(box.color, glm::vec3(pattern), 0.7f);
        }
        EXPECT_TRUE(transformSplats(splats, glm::mat4(pose)));
        return sampleRegistrationCloud(splats, SAMPLES, seed);
    };
    const auto pose = similarity(1.6, 65.0, {0.2, 0.3, 1.0}, {2.0, -1.0, 0.5});
    auto moving = scan(81, pose, 0.7f);
    auto reference = scan(82, glm::dmat4(1.0), 1.0f);
    ASSERT_GT(moving.details.size(), 50'000u);
    const auto sharp = registerModels(moving, reference);
    ASSERT_TRUE(sharp);
    EXPECT_TRUE(sharp->reliable);
    EXPECT_TRUE(sharp->sharpened);
    moving.details.clear();
    reference.details.clear();
    const auto coarse = registerModels(moving, reference);
    ASSERT_TRUE(coarse);
    EXPECT_FALSE(coarse->sharpened);
    const double sharp_error = cornerError(sharp->transform, pose);
    const double coarse_error = cornerError(coarse->transform, pose);
    EXPECT_LT(sharp_error, 0.004) << "without details " << coarse_error;
    EXPECT_LT(sharp_error, coarse_error);
}

// Such splats agree perfectly and ask for no further step, which says nothing about the pose. They must not
// vouch for what the surfaces found.
TEST(ModelRegistration, IgnoresDetailsThatDoNotDetermineThePose) {
    const auto room = makeRoom(3);
    auto moving = capture(room, 91, 0.0f, 12.0f, glm::dmat4(1.0), SAMPLES, 1.0f);
    auto reference = capture(room, 92, 0.0f, 12.0f, glm::dmat4(1.0), SAMPLES, 1.0f);
    RegistrationOptions options;
    options.global_search = false;
    options.initial_guesses.emplace_back(1.0);
    const auto plain = registerModels(moving, reference, options);
    ASSERT_TRUE(plain);
    enum class Layout { Spot,
                        SpotInAllDirections,
                        Plane };
    for (const auto layout : {Layout::Spot, Layout::SpotInAllDirections, Layout::Plane}) {
        SCOPED_TRACE(static_cast<int>(layout));
        std::mt19937 random(93);
        std::normal_distribution<float> gaussian;
        std::vector<RegistrationSplat> details(4'000, {.position = {6.0f, 4.0f, 0.5f}, .scale = {0.05f, 0.05f, 0.001f}});
        for (std::size_t i = 0; i < details.size(); ++i) {
            if (layout == Layout::SpotInAllDirections)
                details[i].rotation = glm::normalize(glm::quat(gaussian(random), gaussian(random), gaussian(random), gaussian(random)));
            else if (layout == Layout::Plane)
                details[i].position = {1.0f + 0.1f * static_cast<float>(i % 80), 1.0f + 0.1f * static_cast<float>(i / 80), 0.5f};
        }
        moving.details = reference.details = details;
        const auto result = registerModels(moving, reference, options);
        ASSERT_TRUE(result);
        EXPECT_FALSE(result->sharpened);
        EXPECT_EQ(result->reliable, plain->reliable);
        EXPECT_LT(cornerError(result->transform * glm::inverse(plain->transform), glm::dmat4(1.0)), 1e-3);
    }
}

TEST(ModelRegistration, StopsFromAnotherThread) {
    const auto cloud = capture(makeRoom(3), 71, 0.0f, 12.0f, glm::dmat4(1.0), SAMPLES, 1.0f);
    std::stop_source stop;
    RegistrationOptions options;
    options.stop = stop.get_token();
    const std::jthread stopper([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        stop.request_stop();
    });
    const auto result = registerModels(cloud, cloud, options);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error(), RegistrationError::Cancelled);
    EXPECT_TRUE(sampleRegistrationCloud(std::vector<RegistrationSplat>(10, {.scale = glm::vec3(1.0f)}), 100, 1, stop.get_token()).points.empty());
}

TEST(ModelRegistration, TransformsSplatsByAnyInvertibleMap) {
    const RegistrationSplat splat{.position = {1, 2, 3}, .rotation = glm::normalize(glm::quat(0.9f, 0.1f, -0.3f, 0.2f)), .scale = {0.5f, 0.2f, 0.01f}};
    const auto shape = [](const RegistrationSplat& s) {
        const auto axes = glm::mat3_cast(s.rotation) * glm::mat3(glm::scale(glm::mat4(1.0f), s.scale));
        return axes * glm::transpose(axes);
    };
    const auto turn = glm::rotate(glm::translate(glm::mat4(1.0f), {4.0f, 5.0f, 6.0f}), 0.7f, glm::normalize(glm::vec3(1, 2, 3)));
    for (const glm::vec3 scale : {glm::vec3(2.0f), glm::vec3(-2.0f, 2.0f, 2.0f), glm::vec3(3.0f, 0.5f, 1.0f), glm::vec3(3.0f, 0.5f, -1.0f)}) {
        const auto map = glm::scale(turn, scale);
        std::vector splats(100, splat);
        ASSERT_TRUE(transformSplats(splats, map));
        const glm::mat3 linear(map);
        const auto expected = linear * shape(splat) * glm::transpose(linear);
        const auto actual = shape(splats[99]);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(splats[99].position[c], glm::vec3(map * glm::vec4(splat.position, 1.0f))[c], 1e-4f);
            for (int row = 0; row < 3; ++row)
                EXPECT_NEAR(actual[c][row], expected[c][row], 1e-4f);
        }
    }
    std::vector splats(100, splat);
    EXPECT_FALSE(transformSplats(splats, glm::scale(turn, {1.0f, 0.0f, 1.0f})));
    EXPECT_FALSE(transformSplats(splats, glm::mat4(std::numeric_limits<float>::quiet_NaN())));

    // A nonuniform map has to decompose each splat. Those without a valid rotation are left to the sampler to skip.
    splats.assign(3, splat);
    splats[0].rotation = glm::quat(0.0f, 0.0f, 0.0f, 0.0f);
    splats[1].rotation.x = std::numeric_limits<float>::quiet_NaN();
    ASSERT_TRUE(transformSplats(splats, glm::scale(turn, {3.0f, 0.5f, 1.0f})));
    EXPECT_EQ(splats[0].opacity, 0.0f);
    EXPECT_EQ(splats[1].opacity, 0.0f);
    EXPECT_EQ(splats[2].opacity, 1.0f);
}

TEST(ModelRegistration, SkipsBrokenSplats) {
    constexpr float NAN_VALUE = std::numeric_limits<float>::quiet_NaN();
    std::vector<RegistrationSplat> splats;
    for (int i = 0; i < 1000; ++i)
        splats.push_back({.position = {static_cast<float>(i % 40), static_cast<float>(i / 40), 0.0f}, .scale = {0.4f, 0.4f, 0.001f}});
    const RegistrationSplat good{.position = {500.0f, 0.0f, 0.0f}, .scale = {0.4f, 0.4f, 0.001f}};
    for (const auto breaks : {+[](RegistrationSplat& s) { s.opacity = NAN_VALUE; },
                              +[](RegistrationSplat& s) { s.rotation = glm::quat(0.0f, 0.0f, 0.0f, 0.0f); },
                              +[](RegistrationSplat& s) { s.rotation.x = NAN_VALUE; },
                              +[](RegistrationSplat& s) { s.scale.y = NAN_VALUE; },
                              +[](RegistrationSplat& s) { s.position.z = NAN_VALUE; },
                              +[](RegistrationSplat& s) { s.color.x = NAN_VALUE; }}) {
        auto broken = good;
        breaks(broken);
        splats.insert(splats.begin(), broken);
    }
    const auto cloud = sampleRegistrationCloud(splats, 10'000);
    ASSERT_EQ(cloud.points.size(), 10'000u);
    double mean = 0.0;
    for (const auto& p : cloud.points) {
        ASSERT_TRUE(std::isfinite(p.x + p.y + p.z));
        ASSERT_LT(p.x, 100.0f);
        mean += p.x / 10'000.0;
    }
    EXPECT_NEAR(mean, 19.5, 0.5); // Spread over all good splats instead of stuck on the first one.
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
