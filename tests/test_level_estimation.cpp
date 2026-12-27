/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "geometry/level_estimation.hpp"

#include <algorithm>
#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <random>

namespace {
    using namespace lfs::geometry;

    constexpr glm::vec3 DOWN{0.0f, 1.0f, 0.0f};

    float degreesBetween(const glm::vec3& a, const glm::vec3& b) {
        return glm::degrees(std::acos(glm::clamp(glm::dot(glm::normalize(a), glm::normalize(b)), -1.0f, 1.0f)));
    }

    // A 5 x 4 m room, 2.5 m high, floor at y = 0 and +Y down. The walls carry far more points than the floor.
    class LevelEstimation : public ::testing::Test {
    protected:
        void rectangle(const glm::vec3& corner, const glm::vec3& a, const glm::vec3& b, const int count) {
            std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
            std::normal_distribution<float> noise(0.0f, 0.003f);
            const glm::vec3 normal = glm::normalize(glm::cross(a, b));
            for (int i = 0; i < count; ++i)
                points_.push_back(corner + uniform(random_) * a + uniform(random_) * b + noise(random_) * normal);
        }
        void walls() {
            rectangle({0, 0, 0}, {5, 0, 0}, {0, -2.5f, 0}, 30000);
            rectangle({0, 0, 4}, {5, 0, 0}, {0, -2.5f, 0}, 20000);
            rectangle({0, 0, 0}, {0, 0, 4}, {0, -2.5f, 0}, 20000);
            rectangle({5, 0, 0}, {0, 0, 4}, {0, -2.5f, 0}, 20000);
        }
        void room() {
            walls();
            rectangle({0, 0, 0}, {5, 0, 0}, {0, 0, 4}, 4000);
            rectangle({0, -2.5f, 0}, {5, 0, 0}, {0, 0, 4}, 3000);
            rectangle({1, -0.75f, 1}, {1.6f, 0, 0}, {0, 0, 1}, 6000); // A table with more detail than the floor.
        }
        void photos(const int count, const float pitch_degrees = 15.0f, const float turn_degrees = 360.0f) {
            std::normal_distribution<float> tilt(0.0f, 3.0f);
            for (int i = 0; i < count; ++i) {
                const float yaw = glm::radians(turn_degrees) * static_cast<float>(i) / static_cast<float>(count);
                glm::mat4 pose = glm::rotate(glm::mat4(1.0f), yaw, glm::vec3(0, 1, 0));
                pose = glm::rotate(pose, glm::radians(-pitch_degrees + tilt(random_)), glm::vec3(1, 0, 0));
                pose = glm::rotate(pose, glm::radians(tilt(random_)), glm::vec3(0, 0, 1));
                views_.push_back({.center = {2.5f, -1.5f, 2.0f}, .right = glm::vec3(pose[0]), .down = glm::vec3(pose[1])});
            }
        }
        glm::mat3 turnEverything(const float degrees, const glm::vec3& axis) {
            const glm::mat3 turn(glm::rotate(glm::mat4(1.0f), glm::radians(degrees), glm::normalize(axis)));
            for (auto& point : points_)
                point = turn * point;
            for (auto& view : views_)
                view = {turn * view.center, turn * view.right, turn * view.down, view.orientation_known};
            return turn;
        }
        std::mt19937 random_{7};
        std::vector<glm::vec3> points_;
        std::vector<LevelView> views_;
    };

    TEST_F(LevelEstimation, FindsTheFloorOfATurnedRoomWhoseWallsHaveMorePoints) {
        room();
        photos(40);
        for (const float degrees : {0.0f, 37.0f, 142.0f}) {
            const auto down = turnEverything(degrees, {1.0f, 0.4f, -0.7f}) * DOWN;
            const auto level = estimateLevel(points_, views_);
            ASSERT_TRUE(level);
            EXPECT_LT(degreesBetween(level->down.front(), down), 0.5f);
            EXPECT_EQ(level->confidence, LevelConfidence::Reliable);
            // Undo, so that every pass starts from the same room.
            (void)turnEverything(-degrees, {1.0f, 0.4f, -0.7f});
        }
    }

    TEST_F(LevelEstimation, OffersEveryRoomDirectionOnce) {
        room();
        photos(40);
        const auto level = estimateLevel(points_, views_);
        ASSERT_TRUE(level);
        ASSERT_EQ(level->down.size(), 6u);
        for (size_t i = 0; i < level->down.size(); ++i) {
            const auto a = glm::abs(level->down[i]);
            EXPECT_GT(std::max({a.x, a.y, a.z}), 0.999f);
            for (size_t j = 0; j < i; ++j)
                EXPECT_GT(degreesBetween(level->down[i], level->down[j]), 89.0f);
        }
        EXPECT_GT(degreesBetween(level->down.front(), level->down.back()), 179.0f);
    }

    TEST_F(LevelEstimation, FindsTheRoomDirectionsWithoutPhotosButNeverClaimsTheFloor) {
        room();
        const auto down = turnEverything(63.0f, {0.3f, 1.0f, 0.5f}) * DOWN;
        const auto level = estimateLevel(points_, {});
        ASSERT_TRUE(level);
        EXPECT_EQ(level->confidence, LevelConfidence::Uncertain);
        EXPECT_TRUE(std::ranges::any_of(level->down, [&](const glm::vec3& d) { return degreesBetween(d, down) < 1.0f; }));
    }

    TEST_F(LevelEstimation, UpsideDownPhotosAreReported) {
        room();
        photos(40);
        for (size_t i = 0; i < 14; ++i) {
            views_[i].right = -views_[i].right;
            views_[i].down = -views_[i].down;
        }
        const auto level = estimateLevel(points_, views_);
        ASSERT_TRUE(level);
        EXPECT_EQ(level->confidence, LevelConfidence::PhotosDisagree);
    }

    TEST_F(LevelEstimation, UnknownPhotoOrientationIsNeverReliable) {
        room();
        photos(40);
        for (auto& view : views_) { // Phone photos: the floor is on the right of the stored image.
            view = {view.center, view.down, -view.right, false};
        }
        const auto level = estimateLevel(points_, views_);
        ASSERT_TRUE(level);
        EXPECT_EQ(level->confidence, LevelConfidence::Uncertain);
        EXPECT_LT(degreesBetween(level->down[1], DOWN), 1.0f); // One step away from the first guess.
    }

    TEST_F(LevelEstimation, ParallelWallsAloneAreUncertain) {
        rectangle({0, 0, 0}, {5, 0, 0}, {0, -2.5f, 0}, 20000);
        rectangle({0, 0, 4}, {5, 0, 0}, {0, -2.5f, 0}, 20000);
        photos(40, 10.0f, 40.0f);
        const auto level = estimateLevel(points_, views_);
        ASSERT_TRUE(level);
        EXPECT_EQ(level->confidence, LevelConfidence::Uncertain);
        EXPECT_LT(degreesBetween(level->down.front(), DOWN), 15.0f);
    }

    TEST_F(LevelEstimation, SteepPhotosAreUncertain) {
        room();
        photos(40, 45.0f, 30.0f);
        const auto level = estimateLevel(points_, views_);
        ASSERT_TRUE(level);
        EXPECT_NE(level->confidence, LevelConfidence::Reliable);
    }

    TEST_F(LevelEstimation, FloorHeightSkipsTheTableTheCeilingAndStrayPoints) {
        room();
        photos(40);
        rectangle({-3, 1.5f, -3}, {9, 0, 0}, {0, 1.0f, 9}, 60); // Reflections below the floor.
        const auto floor = estimateFloorHeight(points_, views_, DOWN);
        ASSERT_TRUE(floor);
        EXPECT_NEAR(*floor, 0.0f, 0.03f);
    }

    TEST_F(LevelEstimation, FloorHeightNeedsAFloor) {
        walls();
        photos(40);
        EXPECT_FALSE(estimateFloorHeight(points_, views_, DOWN));
    }

    TEST_F(LevelEstimation, RejectsTooLittleOrBrokenInput) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        EXPECT_FALSE(estimateLevel({}, {}));
        EXPECT_FALSE(estimateLevel(std::vector(1000, glm::vec3(1.0f)), {}));
        EXPECT_FALSE(estimateLevel(std::vector(1000, glm::vec3(nan)), std::vector(9, LevelView{.right = glm::vec3(nan)})));
        room();
        photos(40);
        points_.emplace_back(nan, 0.0f, 0.0f);
        points_.emplace_back(std::numeric_limits<float>::infinity(), 0.0f, 0.0f);
        points_.emplace_back(1e9f, 1e9f, 1e9f);
        const auto level = estimateLevel(points_, views_);
        ASSERT_TRUE(level);
        EXPECT_LT(degreesBetween(level->down.front(), DOWN), 0.5f);
    }
} // namespace
