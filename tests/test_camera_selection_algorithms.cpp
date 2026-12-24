/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "gui/camera_selection_algorithms.hpp"
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <random>

namespace selection = lfs::vis::gui::camera_selection;
namespace {
    struct Camera {
        bool pose_valid = true;
        glm::vec3 center{0.0F};
        glm::vec3 forward{0.0F, 0.0F, 1.0F};
        float fov = 0.8F;
        glm::mat4 world_to_camera{1.0F};
        float focal_x = 50.0F, focal_y = 50.0F;
        float center_x = 50.0F, center_y = 50.0F;
        float width = 100.0F, height = 100.0F;
    };

    std::vector<glm::vec3> corners(const glm::vec3 min, const glm::vec3 max) {
        std::vector<glm::vec3> points;
        for (float x : {min.x, max.x})
            for (float y : {min.y, max.y})
                for (float z : {min.z, max.z})
                    points.emplace_back(x, y, z);
        return points;
    }
} // namespace

TEST(CameraSelectionAlgorithms, EveryNIncludesFirstAndClampsStep) {
    const auto active = [] { return false; };
    EXPECT_EQ(selection::every_n(8, 3, active), (std::vector<size_t>{0, 3, 6}));
    EXPECT_EQ(selection::every_n(3, 0, active), (std::vector<size_t>{0, 1, 2}));
    EXPECT_TRUE(selection::every_n(0, 2, active).empty());
}

TEST(CameraSelectionAlgorithms, EveryNGroupedThinsEachLensOfARig) {
    const auto active = [] { return false; };
    const std::vector<int> two_lenses{1, 2, 1, 2, 1, 2, 1, 2};
    EXPECT_EQ(selection::every_n_grouped(two_lenses, 2, active), (std::vector<size_t>{0, 1, 4, 5}));

    const std::vector<std::string> three_cameras{
        "a", "b", "c", "a", "b", "c", "a", "b", "c", "a", "b", "c"};
    EXPECT_EQ(selection::every_n_grouped(three_cameras, 3, active),
              (std::vector<size_t>{0, 1, 2, 9, 10, 11}));

    // One lens after the other, with an uneven number of images.
    const std::vector<int> blocks{7, 7, 7, 3, 3};
    EXPECT_EQ(selection::every_n_grouped(blocks, 2, active), (std::vector<size_t>{0, 2, 3}));
    EXPECT_EQ(selection::every_n_grouped(two_lenses, 0, active),
              (std::vector<size_t>{0, 1, 2, 3, 4, 5, 6, 7}));
}

TEST(CameraSelectionAlgorithms, EveryNGroupedCountsAllImagesWithoutSeparateCameras) {
    const auto active = [] { return false; };
    const std::vector<int> one_camera(8, 1);
    EXPECT_EQ(selection::every_n_grouped(one_camera, 3, active), selection::every_n(8, 3, active));

    std::vector<int> camera_per_image(8);
    std::iota(camera_per_image.begin(), camera_per_image.end(), 1);
    EXPECT_EQ(selection::every_n_grouped(camera_per_image, 3, active), selection::every_n(8, 3, active));

    EXPECT_TRUE(selection::every_n_grouped(std::vector<int>{}, 2, active).empty());
}

TEST(CameraSelectionAlgorithms, EveryNGroupedStopsWhenCancelled) {
    int checks = 0;
    const std::vector<int> two_lenses{1, 2, 1, 2, 1, 2};
    EXPECT_EQ(selection::every_n_grouped(two_lenses, 1, [&] { return ++checks > 3; }),
              (std::vector<size_t>{0, 1, 2}));
}

TEST(CameraSelectionAlgorithms, RandomRoundsAndSelectsUniqueIndices) {
    std::mt19937 rng(42);
    auto indices = selection::random(10, 35.0F, rng);
    ASSERT_EQ(indices.size(), 4u);
    std::sort(indices.begin(), indices.end());
    EXPECT_EQ(std::unique(indices.begin(), indices.end()), indices.end());
    EXPECT_LT(indices.back(), 10u);
    EXPECT_TRUE(selection::random(10, -1.0F, rng).empty());
    EXPECT_EQ(selection::random(10, 101.0F, rng).size(), 10u);
}

TEST(CameraSelectionAlgorithms, DistinctSuppressesDuplicateViewsAndInvalidPoses) {
    std::vector<Camera> cameras(4);
    cameras[2].center.x = 10.0F;
    cameras[3].pose_valid = false;
    const auto active = [] { return false; };
    const auto report = [](float) {};
    EXPECT_EQ(selection::distinct(cameras, 100.0F, active, report), (std::vector<size_t>{0, 2}));
    EXPECT_EQ(selection::distinct(cameras, 0.0F, active, report), (std::vector<size_t>{0}));
}

TEST(CameraSelectionAlgorithms, DistinctPrunesAlternatingDualLens360Trajectory) {
    // 20 frames along +X with 0.20 m step; each frame has a front (+Z) and back (-Z)
    // fisheye lens separated by 0.03 m (camera body thickness).
    std::vector<Camera> cameras;
    for (int i = 0; i < 20; ++i) {
        const float x = 0.20F * static_cast<float>(i);
        Camera front;
        front.center = {x, 0.0F, 0.015F};
        front.forward = {0.0F, 0.0F, 1.0F};
        front.fov = 1.5707963F; // 90 deg half-FOV (180 deg fisheye)
        Camera back;
        back.center = {x, 0.0F, -0.015F};
        back.forward = {0.0F, 0.0F, -1.0F};
        back.fov = 1.5707963F;
        cameras.push_back(front);
        cameras.push_back(back);
    }

    const auto active = [] { return false; };
    const auto report = [](float) {};
    const auto selected_65 = selection::distinct(cameras, 65.0F, active, report);
    // Previously, 1-NN spacing collapsed to 0.03 m and all 40 cameras were kept.
    EXPECT_LT(selected_65.size(), cameras.size());
    EXPECT_EQ(selected_65.size(), 20u); // Keeps front+back pair every 2nd timestamp.
    EXPECT_EQ(selected_65[0], 0u);
    EXPECT_EQ(selected_65[1], 1u);
    EXPECT_EQ(selected_65[2], 4u);
    EXPECT_EQ(selected_65[3], 5u);

    const auto selected_30 = selection::distinct(cameras, 30.0F, active, report);
    EXPECT_LT(selected_30.size(), selected_65.size());
    EXPECT_GE(selected_30.size(), 4u);
}

TEST(CameraSelectionAlgorithms, DistinctHandlesColocatedDualLens360AtAnyScale) {
    // Co-located front/back lenses (0 offset) with a large 5.0-unit trajectory step.
    // Previously, squared[1] == 0 made distances empty and fell back to spacing = 1.0.
    std::vector<Camera> cameras;
    for (int i = 0; i < 12; ++i) {
        const float x = 5.0F * static_cast<float>(i);
        Camera front;
        front.center = {x, 0.0F, 0.0F};
        front.forward = {0.0F, 0.0F, 1.0F};
        front.fov = 1.5707963F;
        Camera back = front;
        back.forward = {0.0F, 0.0F, -1.0F};
        cameras.push_back(front);
        cameras.push_back(back);
    }

    const auto active = [] { return false; };
    const auto report = [](float) {};
    const auto selected = selection::distinct(cameras, 65.0F, active, report);
    EXPECT_EQ(selected.size(), 12u); // Keeps front+back pair every 2nd timestamp.
}

TEST(CameraSelectionAlgorithms, DistinctHandlesFourCameraRingRigAndSparseTurntable) {
    const auto active = [] { return false; };
    const auto report = [](float) {};

    // 4-camera rig (90 deg apart, 0.03 m radius) moving along +Y in 0.25 m steps.
    std::vector<Camera> rig;
    const std::array<glm::vec3, 4> dirs{
        glm::vec3{1.0F, 0.0F, 0.0F},
        glm::vec3{0.0F, 0.0F, 1.0F},
        glm::vec3{-1.0F, 0.0F, 0.0F},
        glm::vec3{0.0F, 0.0F, -1.0F},
    };
    for (int i = 0; i < 10; ++i) {
        const float y = 0.25F * static_cast<float>(i);
        for (const auto& dir : dirs) {
            Camera cam;
            cam.center = glm::vec3{0.0F, y, 0.0F} + 0.03F * dir;
            cam.forward = dir;
            cam.fov = 0.8F;
            rig.push_back(cam);
        }
    }
    const auto rig_selected = selection::distinct(rig, 65.0F, active, report);
    EXPECT_EQ(rig_selected.size(), 20u); // Keeps all 4 rig lenses every 2nd timestamp.

    // Sparse 6-camera turntable (60 deg apart, no neighbor within 45 deg): fallback keeps all 6 at 65%.
    std::vector<Camera> turntable;
    for (int i = 0; i < 6; ++i) {
        const float angle = static_cast<float>(i) * 1.04719755F; // 60 deg
        Camera cam;
        cam.center = {2.0F * std::cos(angle), 0.0F, 2.0F * std::sin(angle)};
        cam.forward = glm::normalize(-cam.center);
        cam.fov = 0.6F;
        turntable.push_back(cam);
    }
    const auto turntable_selected = selection::distinct(turntable, 65.0F, active, report);
    EXPECT_EQ(turntable_selected.size(), 6u);
}

TEST(CameraSelectionAlgorithms, DistinctIgnoresTheHeadingOfFullSphereCameras) {
    const auto active = [] { return false; };
    const auto report = [](float) {};

    // A 360 capture walks a path and returns along it facing the other way. Every panorama of the way back repeats one
    // of the way out, whatever its heading.
    std::vector<Camera> panoramas;
    for (int i = 0; i < 40; ++i) {
        Camera camera;
        camera.center.x = 0.20F * static_cast<float>(i < 20 ? i : 39 - i);
        camera.forward.z = i < 20 ? 1.0F : -1.0F;
        camera.fov = std::numbers::pi_v<float>;
        panoramas.push_back(camera);
    }
    const auto selected = selection::distinct(panoramas, 65.0F, active, report);
    EXPECT_EQ(selected, (std::vector<size_t>{0, 2, 4, 6, 8, 10, 12, 14, 16, 18}));

    // The heading of consecutive panoramas does not change the spacing either.
    for (size_t i = 0; i < panoramas.size(); ++i) {
        const float heading = 2.0F * static_cast<float>(i);
        panoramas[i].forward = {std::sin(heading), 0.0F, std::cos(heading)};
    }
    EXPECT_EQ(selection::distinct(panoramas, 65.0F, active, report), selected);

    // Any narrower lens still sees something else when it faces the other way.
    for (size_t i = 0; i < panoramas.size(); ++i) {
        panoramas[i].forward = {0.0F, 0.0F, i < 20 ? 1.0F : -1.0F};
        panoramas[i].fov = 0.5F * std::numbers::pi_v<float>;
    }
    EXPECT_EQ(selection::distinct(panoramas, 65.0F, active, report).size(), 2 * selected.size());
}

TEST(CameraSelectionAlgorithms, DistinctFindsTheSpacingPastAnyNumberOfColocatedCameras) {
    const auto active = [] { return false; };
    const auto report = [](float) {};
    // Six tripod stations 5 cm apart. The distance to the next station sets the spacing however many shots each has.
    for (const int shots : {2, 16, 255, 256, 300}) {
        std::vector<Camera> cameras;
        for (int station = 0; station < 6; ++station) {
            Camera camera;
            camera.center.x = 0.05F * static_cast<float>(station);
            cameras.insert(cameras.end(), static_cast<size_t>(shots), camera);
        }
        const auto per_station = static_cast<size_t>(shots);
        EXPECT_EQ(selection::distinct(cameras, 65.0F, active, report),
                  (std::vector<size_t>{0, 2 * per_station, 4 * per_station}))
            << shots << " shots";
    }
}

TEST(CameraSelectionAlgorithms, SpacingSearchMatchesExhaustiveSearch) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> coordinate(-1.0F, 1.0F);
    std::vector<Camera> cameras;
    std::vector<size_t> pose_indices;
    std::vector<float> positions;
    for (size_t i = 0; i < 400; ++i) {
        Camera camera;
        camera.center = {coordinate(rng), coordinate(rng), coordinate(rng)};
        if (i % 5 == 4)
            camera.center = cameras.back().center;
        if (i % 40 == 0)
            camera.forward = glm::normalize(glm::vec3{coordinate(rng), coordinate(rng), 1.0F});
        else
            camera.forward = {0.0F, -1.0F, 0.0F};
        cameras.push_back(camera);
        pose_indices.push_back(i);
        positions.insert(positions.end(), {camera.center.x, camera.center.y, camera.center.z});
    }
    cameras[13].forward = {0.0F, 0.0F, -1.0F}; // nobody in its hemisphere
    cameras[14].forward = {-1.0F, 0.0F, 0.0F}; // nobody within 45 degrees

    const selection::CameraSelectionPointCloud cloud{positions.data(), cameras.size()};
    selection::CameraSelectionKDTree tree(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));
    tree.buildIndex();
    std::array<int, 3> used{};
    for (size_t point = 0; point < cameras.size(); ++point) {
        constexpr float none = std::numeric_limits<float>::infinity();
        std::array<float, 3> nearest{none, none, none}; // similar direction, same hemisphere, any
        for (const auto& other : cameras) {
            const glm::vec3 offset = other.center - cameras[point].center;
            const float squared = glm::dot(offset, offset);
            if (squared == 0.0F)
                continue;
            const float dot = glm::dot(cameras[point].forward, other.forward);
            for (const size_t rank : {size_t{0}, size_t{1}, size_t{2}})
                if (rank == 2 || dot > (rank == 0 ? 0.70710678F : 0.0F))
                    nearest[rank] = std::min(nearest[rank], squared);
        }
        const auto expected = std::ranges::find_if(nearest, [](const float squared) { return std::isfinite(squared); });
        ASSERT_NE(expected, nearest.end());
        ++used[static_cast<size_t>(expected - nearest.begin())];
        selection::CameraSelectionSpacingResult result(cameras, pose_indices, point);
        tree.findNeighbors(result, positions.data() + point * 3, nanoflann::SearchParameters(0));
        EXPECT_FLOAT_EQ(result.squared_distance(), *expected) << "camera " << point;
    }
    for (const int cameras_using : used)
        EXPECT_GT(cameras_using, 0);
}

TEST(CameraSelectionAlgorithms, DistinctDoesNotDependOnTheDistanceToTheOrigin) {
    const auto active = [] { return false; };
    const auto report = [](float) {};
    // Half a unit apart, exactly representable at projected map coordinates in the millions.
    std::vector<Camera> cameras(60);
    for (size_t i = 0; i < cameras.size(); ++i)
        cameras[i].center.x = 0.5F * static_cast<float>(i / 2);
    auto far_cameras = cameras;
    for (auto& camera : far_cameras)
        camera.center += glm::vec3{500000.0F, 4000000.0F, 100.0F};
    for (const float overlap : {30.0F, 65.0F, 99.0F, 100.0F})
        EXPECT_EQ(selection::distinct(far_cameras, overlap, active, report),
                  selection::distinct(cameras, overlap, active, report))
            << overlap;
    EXPECT_EQ(selection::distinct(far_cameras, 100.0F, active, report).size(), 30u);
}

TEST(CameraSelectionAlgorithms, DistinctOrderedHandlesSmallAndUnusableInput) {
    const auto active = [] { return false; };
    const auto report = [](float) {};
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();

    EXPECT_TRUE(selection::distinct(std::vector<Camera>{}, 65.0F, active, report).empty());
    EXPECT_EQ(selection::distinct(std::vector<Camera>(1), 65.0F, active, report), (std::vector<size_t>{0}));
    // Without a distance between any two cameras only their directions tell them apart.
    std::vector<Camera> colocated(3);
    colocated[1].forward = {0.0F, 0.0F, -1.0F};
    EXPECT_EQ(selection::distinct(colocated, 65.0F, active, report), (std::vector<size_t>{0, 1}));

    std::vector<Camera> cameras(6);
    for (size_t i = 0; i < cameras.size(); ++i)
        cameras[i].center.x = static_cast<float>(i);
    // An unusable pose carries NaN and must reach neither the search tree nor the result.
    cameras[3].pose_valid = false;
    cameras[3].center = glm::vec3{nan};
    cameras[3].forward = glm::vec3{nan};
    cameras[3].fov = nan;
    // The caller's order decides which of two overlapping cameras stays; unknown indices are skipped.
    const std::vector<size_t> order{5, 3, 99, 4, 2, 1, 0};
    const auto selected = selection::distinct_ordered(cameras, order, 65.0F, active, report);
    EXPECT_EQ(selected, (std::vector<size_t>{5, 2, 0}));
    for (int repeat = 0; repeat < 3; ++repeat)
        EXPECT_EQ(selection::distinct_ordered(cameras, order, 65.0F, active, report), selected);
    EXPECT_EQ(selection::distinct_ordered(cameras, {3, 99, 4, 5}, 0.0F, active, report), (std::vector<size_t>{4}));

    for (auto& camera : cameras)
        camera.pose_valid = false;
    EXPECT_TRUE(selection::distinct(cameras, 65.0F, active, report).empty());
}

TEST(CameraSelectionAlgorithms, CropCoverageHandlesContainingAndClippedBoxes) {
    const Camera camera;
    const glm::mat4 identity(1.0F);
    const glm::vec3 contain_min(-1.0F), contain_max(1.0F);
    EXPECT_FLOAT_EQ(selection::crop_coverage(camera, corners(contain_min, contain_max), identity, contain_min, contain_max), 100.0F);
    const glm::vec3 front_min(-0.5F, -0.5F, 2.0F), front_max(0.5F, 0.5F, 3.0F);
    EXPECT_NEAR(selection::crop_coverage(camera, corners(front_min, front_max), identity, front_min, front_max), 6.25F, 0.01F);
    const glm::vec3 clip_min(0.25F, -0.25F, -1.0F), clip_max(1.0F, 0.25F, 2.0F);
    EXPECT_NEAR(selection::crop_coverage(camera, corners(clip_min, clip_max), identity, clip_min, clip_max), 43.75F, 0.01F);
    const glm::vec3 behind_min(-1.0F, -1.0F, -3.0F), behind_max(1.0F, 1.0F, -1.0F);
    EXPECT_FLOAT_EQ(selection::crop_coverage(camera, corners(behind_min, behind_max), identity, behind_min, behind_max), 0.0F);
}

TEST(CameraSelectionAlgorithms, CancellationDoesNotPublishPartialSelection) {
    std::vector<size_t> installed{1, 3};
    int checks = 0;
    auto partial = selection::every_n(10, 1, [&] { return ++checks > 3; });
    ASSERT_EQ(partial.size(), 3u);
    EXPECT_FALSE(selection::apply_if_ready(true, false, [&] { installed = partial; }));
    EXPECT_EQ(installed, (std::vector<size_t>{1, 3}));
    EXPECT_TRUE(selection::apply_if_ready(false, false, [&] { installed = partial; }));
    EXPECT_EQ(installed, partial);
}
