/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/scene.hpp"
#include "core/skybox_shell.hpp"
#include "cuda_backend_test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

    constexpr float kShC0 = 0.28209479177387814f;

    lfs::core::SkyboxSHSnapshot make_skybox(const bool black) {
        lfs::core::SkyboxSHSnapshot snap{.degree = 3, .revision = black ? 1u : 7u};
        if (black) {
            const float dc = -lfs::core::kSkyboxShColorOffset / kShC0;
            snap.coeffs[0] = snap.coeffs[1] = snap.coeffs[2] = dc;
        } else {
            snap.coeffs[0] = (0.55f - lfs::core::kSkyboxShColorOffset) / kShC0;
            snap.coeffs[1] = (0.68f - lfs::core::kSkyboxShColorOffset) / kShC0;
            snap.coeffs[2] = (0.85f - lfs::core::kSkyboxShColorOffset) / kShC0;
            snap.coeffs[3] = 0.08f;
            snap.coeffs[4] = 0.10f;
            snap.coeffs[5] = 0.12f;
        }
        return snap;
    }

    std::unique_ptr<lfs::core::SplatData> make_ref_model() {
        using namespace lfs::core;
        constexpr size_t N = 64;
        std::vector<float> means(N * 3), rot(N * 4, 0.0f);
        for (size_t i = 0; i < N; ++i) {
            const float a = static_cast<float>(i) * 0.2f;
            means[i * 3 + 0] = 2.0f + 3.0f * std::cos(a);
            means[i * 3 + 1] = -1.0f + 0.5f * std::sin(a);
            means[i * 3 + 2] = 4.0f + 3.0f * std::sin(a);
            rot[i * 4 + 0] = 1.0f;
        }
        return std::make_unique<SplatData>(
            3, Tensor::from_vector(means, {N, 3}, Device::CUDA), Tensor::zeros({N, 1, 3}, Device::CUDA),
            Tensor::zeros({N, 15, 3}, Device::CUDA), Tensor::full({N, 3}, -4.0f, Device::CUDA),
            Tensor::from_vector(rot, {N, 4}, Device::CUDA), Tensor::zeros({N, 1}, Device::CUDA), 5.0f,
            SplatData::ShNLayout::Canonical);
    }

    TEST(SkyboxShellTest, CompatibilityExportEnclosesEveryForegroundRowWithoutMutation) {
        LFS_CUDA_CASE_OR_SKIP();
        using namespace lfs::core;
        auto model = make_ref_model();
        model->means().slice(0, 0, 1).fill_(20000.f);
        model->scaling_raw().slice(0, 0, 1).fill_(std::log(100.f));
        const auto snapshot = [&] {
            std::vector<Tensor> result;
            for (const auto* t : {&model->means(), &model->scaling_raw(), &model->rotation_raw(),
                                  &model->opacity_raw(), &model->sh0(), &model->shN()})
                result.push_back(t->cpu().contiguous());
            return result;
        };
        const auto before = snapshot();
        const auto visible = model->visible_count();
        const auto had_deleted = model->has_deleted_mask();
        auto sky = make_skybox(false);
        sky.shell_radius = 10.f;
        SkyboxShellOptions opts{.subdivisions = 3, .auto_center = false};
        const auto automatic = build_skybox_shell_splat_data(sky, model.get(), opts);
        ASSERT_TRUE(automatic);
        const auto robust = compute_skybox_shell_bounds_from_shell(*automatic);
        ASSERT_TRUE(robust);
        EXPECT_NEAR(robust->radius, opts.min_auto_radius, .01f);
        // Explicitly requested reach must still enclose every row, even the outlier.
        opts.radius = 50000.f;
        auto shell = build_skybox_shell_splat_data(sky, model.get(), opts);
        ASSERT_TRUE(shell);
        const auto m = shell->means().cpu();
        const auto* p = m.ptr<float>();
        const float r = std::hypot(p[0], p[1], p[2]);
        const float thickness = std::exp(shell->scaling_raw().cpu().ptr<float>()[2]);
        EXPECT_GE(r - 3 * thickness, 1.1f * (std::sqrt(3.f) * 20000.f + 300.f) - .01f);
        EXPECT_NEAR(r, opts.radius, .01f);
        // An automatic radius stops at the auto limit however far one camera was registered.
        opts.radius = 0.f;
        opts.camera_extent = 50000.f;
        auto camera_shell = build_skybox_shell_splat_data(sky, model.get(), opts);
        ASSERT_TRUE(camera_shell);
        const auto camera_means = camera_shell->means().cpu();
        const auto* c = camera_means.ptr<float>();
        EXPECT_NEAR(std::hypot(c[0], c[1], c[2]), 15000.f, 1.f);
        opts.normal_thickness = 1.f;
        opts.overlap_scale = 10.f;
        EXPECT_FALSE(build_skybox_shell_splat_data(sky, model.get(), opts));
        EXPECT_EQ(model->visible_count(), visible);
        EXPECT_EQ(model->has_deleted_mask(), had_deleted);
        const auto after = snapshot();
        for (size_t i = 0; i < before.size(); i++) {
            ASSERT_EQ(before[i].bytes(), after[i].bytes());
            EXPECT_EQ(std::memcmp(before[i].data_ptr(), after[i].data_ptr(), before[i].bytes()), 0);
        }
    }

    TEST(SkyboxShellTest, ClosedBlackSkyboxProducesNoShellOrNode) {
        LFS_CUDA_CASE_OR_SKIP();
        const auto black = make_skybox(true);
        EXPECT_FALSE(lfs::core::skybox_snapshot_is_non_black(black));
        auto ref = make_ref_model();
        EXPECT_EQ(lfs::core::build_skybox_shell_splat_data(black, ref.get()), nullptr);

        lfs::core::Scene scene;
        const auto model_id = scene.addSplat("Model", std::move(ref));
        ASSERT_NE(model_id, lfs::core::NULL_NODE);
        scene.setTrainingModelNode(model_id);
        EXPECT_EQ(lfs::core::upsert_skybox_background_node(scene, black), lfs::core::NULL_NODE);
        EXPECT_EQ(scene.getNode(std::string(lfs::core::kSkyboxBackgroundNodeName)), nullptr);
    }

    TEST(SkyboxShellTest, BuildsSeamlessOrientedSphereMatchingSHRadiance) {
        LFS_CUDA_CASE_OR_SKIP();
        const auto sky = make_skybox(false);
        EXPECT_TRUE(lfs::core::skybox_snapshot_is_non_black(sky));
        auto ref = make_ref_model();
        lfs::core::SkyboxShellOptions opts{.subdivisions = 4};
        auto shell = lfs::core::build_skybox_shell_splat_data(sky, ref.get(), opts);
        ASSERT_NE(shell, nullptr);
        ASSERT_EQ(shell->size(), 2562u);

        const auto means = shell->means().cpu().contiguous();
        const auto sh0 = shell->sh0().cpu().contiguous();
        const auto scaling = shell->scaling_raw().cpu().contiguous();
        const auto rotation = shell->rotation_raw().cpu().contiguous();
        const auto opacity = shell->opacity_raw().cpu().contiguous();
        const float *m = means.ptr<float>(), *c = sh0.ptr<float>(), *s = scaling.ptr<float>();
        const float *q = rotation.ptr<float>(), *o = opacity.ptr<float>();

        glm::vec3 avg(0.0f);
        for (size_t i = 0; i < shell->size(); ++i)
            avg += glm::vec3(m[i * 3], m[i * 3 + 1], m[i * 3 + 2]);
        avg /= static_cast<float>(shell->size());
        const float radius = glm::length(glm::vec3(m[0], m[1], m[2]) - avg);
        EXPECT_GE(radius, 24.9f);
        EXPECT_LE(radius, 15000.1f);

        for (size_t i = 0; i < shell->size(); i += 17) {
            const glm::vec3 rel = glm::vec3(m[i * 3], m[i * 3 + 1], m[i * 3 + 2]) - avg;
            EXPECT_NEAR(glm::length(rel), radius, 1e-2f);
            const glm::vec3 u = glm::normalize(rel);
            const auto expected_rgb = lfs::core::eval_skybox_sh_rgb(sky, u.x, u.y, u.z);
            for (int ch = 0; ch < 3; ++ch)
                EXPECT_NEAR(c[i * 3 + ch] * kShC0 + lfs::core::kSkyboxShColorOffset, expected_rgb[ch], 1e-4f);
            EXPECT_NEAR(s[i * 3 + 0], s[i * 3 + 1], 1e-5f);
            EXPECT_GT(s[i * 3 + 0], s[i * 3 + 2] + 2.0f);
            const glm::quat quat(q[i * 4 + 0], q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3]);
            EXPECT_NEAR(std::abs(glm::dot(glm::mat3_cast(quat)[2], u)), 1.0f, 1e-4f);
            EXPECT_NEAR(1.0f / (1.0f + std::exp(-o[i])), opts.opacity, 1e-4f);
        }
    }

    TEST(SkyboxShellTest, UpsertCreatesSeparateSiblingNodeAndPreservesVisibility) {
        LFS_CUDA_CASE_OR_SKIP();
        const auto sky = make_skybox(false);
        lfs::core::Scene scene;
        const auto group_id = scene.addGroup("data");
        const auto model_id = scene.addSplat("Model", make_ref_model(), group_id);
        scene.setNodeTransform(model_id, glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)));
        scene.setTrainingModelNode(model_id);

        const auto bg1 = lfs::core::upsert_skybox_background_node(scene, sky, {.subdivisions = 3});
        ASSERT_NE(bg1, lfs::core::NULL_NODE);
        const auto* node = scene.getNode(std::string(lfs::core::kSkyboxBackgroundNodeName));
        ASSERT_NE(node, nullptr);
        EXPECT_EQ(node->parent_id, group_id);
        EXPECT_EQ(node->model->size(), 642u);

        scene.setNodeVisibility(bg1, false);
        ASSERT_NE(lfs::core::upsert_skybox_background_node(scene, sky, {.subdivisions = 4}), lfs::core::NULL_NODE);
        int bg_count = 0;
        for (const auto* n : scene.getNodes()) {
            if (n && n->name == lfs::core::kSkyboxBackgroundNodeName) {
                ++bg_count;
                EXPECT_FALSE(n->visible);
                EXPECT_EQ(n->model->size(), 2562u);
            }
        }
        EXPECT_EQ(bg_count, 1);
    }

    TEST(SkyboxShellTest, UpperHemisphereFilterOmitsLowerCapAndHonorsMinRadius) {
        LFS_CUDA_CASE_OR_SKIP();
        auto sky = make_skybox(false);
        sky.up_axis = {0.0f, 0.0f, 1.0f};
        auto ref = make_ref_model();
        lfs::core::SkyboxShellOptions opts{
            .subdivisions = 4,
            .min_elevation_sin = -0.02f,
            .min_auto_radius = 150.0f};
        auto shell = lfs::core::build_skybox_shell_splat_data(sky, ref.get(), opts);
        ASSERT_NE(shell, nullptr);
        EXPECT_GT(shell->size(), 1000u);
        EXPECT_LT(shell->size(), 1600u);

        const auto means = shell->means().cpu().contiguous();
        const float* m = means.ptr<float>();
        const auto ref_means = ref->means().cpu().contiguous();
        const float* rm = ref_means.ptr<float>();
        glm::vec3 center(0.0f);
        for (size_t i = 0; i < ref->size(); ++i)
            center += glm::vec3(rm[i * 3], rm[i * 3 + 1], rm[i * 3 + 2]);
        center /= static_cast<float>(ref->size());

        for (size_t i = 0; i < shell->size(); ++i) {
            const glm::vec3 rel = glm::vec3(m[i * 3], m[i * 3 + 1], m[i * 3 + 2]) - center;
            const float dist = glm::length(rel);
            EXPECT_GE(dist, 149.0f);
            const glm::vec3 u = rel / dist;
            EXPECT_GE(u.z, -0.021f);
        }
    }

    TEST(SkyboxShellTest, LidarShellOptionsProduceValidUpperHemisphereAndUnitQuaternions) {
        LFS_CUDA_CASE_OR_SKIP();
        auto sky = make_skybox(false);
        sky.up_axis = {0.0f, -1.0f, 0.0f};
        auto ref = make_ref_model();

        const auto opts = lfs::core::make_lidar_skybox_shell_options();
        EXPECT_EQ(opts.subdivisions, 5);
        EXPECT_FLOAT_EQ(opts.min_elevation_sin, -1.0f);
        auto shell = lfs::core::build_skybox_shell_splat_data(sky, ref.get(), opts);
        ASSERT_NE(shell, nullptr);
        EXPECT_EQ(shell->size(), 10242u);
        EXPECT_EQ(shell->get_max_sh_degree(), 3);
        EXPECT_GE(shell->shN().numel(), shell->size() * 45u);

        const auto q_cpu = shell->rotation_raw().cpu().contiguous();
        const float* qp = q_cpu.ptr<float>();
        size_t zero_q = 0, nan_q = 0;
        for (size_t i = 0; i < shell->size(); ++i) {
            const float q0 = qp[i * 4 + 0], q1 = qp[i * 4 + 1], q2 = qp[i * 4 + 2], q3 = qp[i * 4 + 3];
            const float n2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
            if (!std::isfinite(n2))
                ++nan_q;
            else if (n2 < 1e-12f)
                ++zero_q;
        }
        EXPECT_EQ(zero_q, 0u);
        EXPECT_EQ(nan_q, 0u);
    }

    TEST(SkyboxShellTest, ComputeBoundsFromShellRecoversFullSphereAndHemisphere) {
        LFS_CUDA_CASE_OR_SKIP();
        // Full sphere (SfM default) with off-origin center.
        const auto sfm_sky = make_skybox(false);
        auto ref = make_ref_model();
        lfs::core::SkyboxShellOptions full_opts{
            .subdivisions = 3,
            .radius = 85.0f,
            .center = {12.5f, -7.25f, 3.75f},
            .auto_center = false,
        };
        auto full_shell = lfs::core::build_skybox_shell_splat_data(sfm_sky, ref.get(), full_opts);
        ASSERT_NE(full_shell, nullptr);
        const auto full_fit = lfs::core::compute_skybox_shell_bounds_from_shell(*full_shell);
        ASSERT_TRUE(full_fit.has_value());
        EXPECT_NEAR(full_fit->center[0], 12.5f, 1e-2f);
        EXPECT_NEAR(full_fit->center[1], -7.25f, 1e-2f);
        EXPECT_NEAR(full_fit->center[2], 3.75f, 1e-2f);
        EXPECT_NEAR(full_fit->radius, 85.0f, 1e-2f);

        // Upper hemisphere dome with off-origin center — centroid != sphere center.
        auto lidar_sky = make_skybox(false);
        lidar_sky.up_axis = {0.0f, -1.0f, 0.0f};
        lfs::core::SkyboxShellOptions hemi_opts = lfs::core::make_lidar_skybox_shell_options();
        hemi_opts.min_elevation_sin = 0.0f;
        hemi_opts.subdivisions = 4;
        hemi_opts.radius = 240.0f;
        hemi_opts.center = {-18.0f, 5.5f, 42.0f};
        hemi_opts.auto_center = false;
        auto hemi_shell = lfs::core::build_skybox_shell_splat_data(lidar_sky, ref.get(), hemi_opts);
        ASSERT_NE(hemi_shell, nullptr);
        const auto hemi_fit = lfs::core::compute_skybox_shell_bounds_from_shell(*hemi_shell);
        ASSERT_TRUE(hemi_fit.has_value());
        EXPECT_NEAR(hemi_fit->center[0], -18.0f, 5e-2f);
        EXPECT_NEAR(hemi_fit->center[1], 5.5f, 5e-2f);
        EXPECT_NEAR(hemi_fit->center[2], 42.0f, 5e-2f);
        EXPECT_NEAR(hemi_fit->radius, 240.0f, 5e-2f);

        // Non-spherical small cloud must be rejected.
        EXPECT_FALSE(lfs::core::compute_skybox_shell_bounds_from_shell(*ref).has_value());
    }

    TEST(SkyboxShellTest, WithoutSplatsOutsideSkyboxPrunesOutliersNonFiniteAndHonorsTransform) {
        LFS_CUDA_CASE_OR_SKIP();
        using namespace lfs::core;
        constexpr size_t N = 7;
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        // Sphere centered at (10, 0, 0), radius = 25.0:
        // 0: (10, 0, 0)       -> inside (dist 0) -> KEEP
        // 1: (35, 0, 0)       -> exact boundary (dist 25) -> KEEP (<= r^2)
        // 2: (35.1, 0, 0)     -> outside (dist 25.1) -> PRUNE
        // 3: (-100, 50, 200)  -> far outlier -> PRUNE
        // 4: (nan, 0, 0)      -> non-finite -> PRUNE
        // 5: (inf, 0, 0)      -> non-finite -> PRUNE
        // 6: (12, 1, -1)      -> inside, soft-deleted beforehand -> DROPPED by without_splats_outside_skybox
        const std::vector<float> means = {
            10.0f,
            0.0f,
            0.0f,
            35.0f,
            0.0f,
            0.0f,
            35.1f,
            0.0f,
            0.0f,
            -100.0f,
            50.0f,
            200.0f,
            nan_v,
            0.0f,
            0.0f,
            inf_v,
            0.0f,
            0.0f,
            12.0f,
            1.0f,
            -1.0f,
        };
        std::vector<float> rot(N * 4, 0.0f);
        for (size_t i = 0; i < N; ++i)
            rot[i * 4] = 1.0f;
        SplatData model(
            0, Tensor::from_vector(means, {N, 3}, Device::CUDA), Tensor::zeros({N, 1, 3}, Device::CUDA),
            Tensor::empty({N, 0, 3}, Device::CUDA), Tensor::full({N, 3}, -3.0f, Device::CUDA),
            Tensor::from_vector(rot, {N, 4}, Device::CUDA), Tensor::zeros({N, 1}, Device::CUDA), 5.0f,
            SplatData::ShNLayout::Canonical);
        model.soft_delete(Tensor::from_vector(
            std::vector<bool>{false, false, false, false, false, false, true}, {N}, Device::CUDA));

        const SkyboxShellBounds bounds{.center = {10.0f, 0.0f, 0.0f}, .radius = 25.0f};
        const auto mask = skybox_outside_mask(model, bounds).cpu();
        const bool* mp = mask.ptr<bool>();
        EXPECT_FALSE(mp[0]);
        EXPECT_FALSE(mp[1]);
        EXPECT_TRUE(mp[2]);
        EXPECT_TRUE(mp[3]);
        EXPECT_TRUE(mp[4]);
        EXPECT_TRUE(mp[5]);
        EXPECT_FALSE(mp[6]); // already soft-deleted rows are excluded from outside mask

        const auto pruned = without_splats_outside_skybox(model, bounds);
        ASSERT_TRUE(pruned.has_value());
        EXPECT_EQ(pruned->size(), 2u);
        const auto kept_m = pruned->means().cpu().contiguous();
        EXPECT_FLOAT_EQ(kept_m.ptr<float>()[0], 10.0f);
        EXPECT_FLOAT_EQ(kept_m.ptr<float>()[3], 35.0f);

        // With all remaining splats already inside, returns std::nullopt (no-op).
        EXPECT_FALSE(without_splats_outside_skybox(*pruned, bounds).has_value());

        // Never deletes all remaining live splats when a huge transform puts every point outside.
        const glm::mat4 far_shift = glm::translate(glm::mat4{1.0f}, glm::vec3{500.0f, 0.0f, 0.0f});
        EXPECT_FALSE(without_splats_outside_skybox(*pruned, bounds, far_shift).has_value());

        // Divergent transform that shifts only row 1 outside while keeping row 0 inside:
        const glm::mat4 small_shift = glm::translate(glm::mat4{1.0f}, glm::vec3{2.0f, 0.0f, 0.0f});
        const auto shifted_pruned = without_splats_outside_skybox(*pruned, bounds, small_shift);
        ASSERT_TRUE(shifted_pruned.has_value());
        EXPECT_EQ(shifted_pruned->size(), 1u);
        EXPECT_FLOAT_EQ(shifted_pruned->means().cpu().ptr<float>()[0], 10.0f);
    }

    TEST(SkyboxShellTest, UpsertSkyboxBackgroundNodePreservesAnchorModelAndPinsBounds) {
        LFS_CUDA_CASE_OR_SKIP();
        using namespace lfs::core;
        // Build an SfM-like model: 2500 core splats near origin + 2 far outliers (<0.1% tail)
        // that lie outside the p99.5/p99.9 auto-fit skybox dome.
        constexpr size_t kCore = 2500;
        constexpr size_t kOutliers = 2;
        constexpr size_t N = kCore + kOutliers;
        std::vector<float> means(N * 3, 0.0f);
        std::vector<float> rot(N * 4, 0.0f);
        for (size_t i = 0; i < kCore; ++i) {
            const float a = static_cast<float>(i) * 0.105f;
            means[i * 3 + 0] = 2.0f * std::cos(a);
            means[i * 3 + 1] = 0.5f * std::sin(a);
            means[i * 3 + 2] = 2.0f * std::sin(a);
            rot[i * 4] = 1.0f;
        }
        for (size_t i = 0; i < kOutliers; ++i) {
            const size_t idx = kCore + i;
            means[idx * 3 + 0] = 500.0f + static_cast<float>(i) * 50.0f;
            means[idx * 3 + 1] = 0.0f;
            means[idx * 3 + 2] = 0.0f;
            rot[idx * 4] = 1.0f;
        }
        auto model = std::make_unique<SplatData>(
            3, Tensor::from_vector(means, {N, 3}, Device::CUDA), Tensor::zeros({N, 1, 3}, Device::CUDA),
            Tensor::zeros({N, 15, 3}, Device::CUDA), Tensor::full({N, 3}, -4.0f, Device::CUDA),
            Tensor::from_vector(rot, {N, 4}, Device::CUDA), Tensor::zeros({N, 1}, Device::CUDA), 5.0f,
            SplatData::ShNLayout::Canonical);

        const auto sfm_sky = make_skybox(false);
        const SkyboxShellOptions sfm_opts{.subdivisions = 3};
        const auto expected_bounds = compute_skybox_shell_bounds(model.get(), sfm_opts, &sfm_sky);
        ASSERT_LT(expected_bounds.radius, 400.0f);

        Scene scene;
        const auto model_id = scene.addSplat("Model", std::move(model));
        ASSERT_NE(model_id, NULL_NODE);
        scene.setTrainingModelNode(model_id);

        const auto bg_id = upsert_skybox_background_node(scene, sfm_sky, sfm_opts);
        ASSERT_NE(bg_id, NULL_NODE);

        // Upsert must NOT silently mutate the anchor model (preserves resumable user-stopped runs).
        const auto* anchor = scene.getNodeById(model_id);
        ASSERT_NE(anchor, nullptr);
        ASSERT_NE(anchor->model, nullptr);
        EXPECT_EQ(anchor->model->size(), N);
        EXPECT_EQ(anchor->model->visible_count(), N);

        // Explicit pruning via without_splats_outside_skybox drops exactly the 2 far outliers.
        const auto pruned = without_splats_outside_skybox(*anchor->model, expected_bounds);
        ASSERT_TRUE(pruned.has_value());
        EXPECT_EQ(pruned->size(), kCore);

        // Verify pinned snapshot bounds prevent radius drift if recomputed after pruning.
        auto pinned_sky = sfm_sky;
        pinned_sky.shell_center = expected_bounds.center;
        pinned_sky.shell_radius = expected_bounds.radius;
        const auto pinned_bounds = compute_skybox_shell_bounds(&(*pruned), sfm_opts, &pinned_sky);
        EXPECT_FLOAT_EQ(pinned_bounds.center[0], expected_bounds.center[0]);
        EXPECT_FLOAT_EQ(pinned_bounds.center[1], expected_bounds.center[1]);
        EXPECT_FLOAT_EQ(pinned_bounds.center[2], expected_bounds.center[2]);
        EXPECT_FLOAT_EQ(pinned_bounds.radius, expected_bounds.radius);
    }

    TEST(SkyboxShellTest, ContractSplatsIntoSkyboxPreservesOrderIsIdempotentAndMatchesCpuCuda) {
        LFS_CUDA_CASE_OR_SKIP();
        using namespace lfs::core;
        constexpr float R = 100.0f;
        constexpr float r0 = kSkyboxContractionInnerRatio * R;
        constexpr float R_c = kSkyboxContractionRadiusRatio * R;
        constexpr float delta = R_c - r0;
        const SkyboxShellBounds bounds{.center = {5.0f, -2.0f, 3.0f}, .radius = R};

        // 0: core (r=10 < r0) -> untouched
        // 1: r=70 (r0 < r < R_c) -> contracted smoothly
        // 2: r=120 (> R) -> contracted
        // 3: r=5000 (>> R) -> contracted, strictly behind #2
        // 4: r=200000 (extreme far mountain) -> contracted, strictly behind #3, strictly < R_c
        const std::vector<float> radii = {10.0f, 70.0f, 120.0f, 5000.0f, 200000.0f};
        const size_t N = radii.size();
        std::vector<float> means(N * 3), scales(N * 3), rots(N * 4, 0.0f);
        for (size_t i = 0; i < N; ++i) {
            means[i * 3 + 0] = bounds.center[0] + radii[i];
            means[i * 3 + 1] = bounds.center[1];
            means[i * 3 + 2] = bounds.center[2];
            scales[i * 3 + 0] = std::log(2.0f);
            scales[i * 3 + 1] = std::log(2.0f);
            scales[i * 3 + 2] = std::log(2.0f);
            rots[i * 4 + 0] = 1.0f;
        }

        auto make_model = [&](const Device dev) {
            return SplatData(
                0, Tensor::from_vector(means, {N, 3}, dev), Tensor::zeros({N, 1, 3}, dev),
                Tensor::empty({N, 0, 3}, dev), Tensor::from_vector(scales, {N, 3}, dev),
                Tensor::from_vector(rots, {N, 4}, dev), Tensor::zeros({N, 1}, dev), 5.0f,
                SplatData::ShNLayout::Canonical);
        };

        SplatData gpu_model = make_model(Device::CUDA);
        SplatData cpu_model = make_model(Device::CPU);
        ASSERT_TRUE(skybox_contraction_is_safe(gpu_model, bounds));

        const auto moved_gpu = contract_splats_into_skybox(gpu_model, bounds).cpu();
        const auto moved_cpu = contract_splats_into_skybox(cpu_model, bounds).cpu();
        ASSERT_TRUE(moved_gpu.is_valid());
        ASSERT_TRUE(moved_cpu.is_valid());
        EXPECT_FALSE(moved_gpu.ptr<bool>()[0]);
        for (size_t i = 1; i < N; ++i) {
            EXPECT_TRUE(moved_gpu.ptr<bool>()[i]);
            EXPECT_TRUE(moved_cpu.ptr<bool>()[i]);
        }

        const auto gm = gpu_model.means().cpu().contiguous();
        const auto cm = cpu_model.means().cpu().contiguous();
        const auto gs = gpu_model.scaling_raw().cpu().contiguous();
        const auto cs = cpu_model.scaling_raw().cpu().contiguous();
        float prev_r = 0.0f;
        for (size_t i = 0; i < N; ++i) {
            const float gx = gm.ptr<float>()[i * 3 + 0] - bounds.center[0];
            const float cx = cm.ptr<float>()[i * 3 + 0] - bounds.center[0];
            EXPECT_NEAR(gx, cx, 1e-4f);
            EXPECT_GT(gx, prev_r);
            EXPECT_LT(gx, R_c);
            prev_r = gx;
            if (i == 0) {
                EXPECT_FLOAT_EQ(gx, radii[0]);
            } else {
                const float denom = (radii[i] - r0) + delta;
                const float expected = std::min(R_c - (delta * delta) / denom, R_c * (1.0f - 1e-6f));
                EXPECT_NEAR(gx, expected, 1e-3f);
            }
            for (int c = 0; c < 3; ++c) {
                EXPECT_NEAR(gs.ptr<float>()[i * 3 + c], cs.ptr<float>()[i * 3 + c], 1e-3f);
            }
        }

        // Strict idempotency: a second contraction pass moves zero splats and with_splats_inside_skybox returns nullopt.
        const auto moved_pass2 = contract_splats_into_skybox(gpu_model, bounds);
        EXPECT_FALSE(moved_pass2.is_valid() && moved_pass2.count_nonzero() > 0);
        EXPECT_FALSE(with_splats_inside_skybox(gpu_model, bounds).has_value());

        // Continue-training stray protection: if an already-contracted model has many mountains
        // in (r0, R_c) and one stray splat escapes past trigger, pass 2 moves ONLY the stray
        // into (R_c, kSkyboxContractionStrayCapRatio * R) without double-contracting the mountains.
        std::vector<float> resumed_radii = {10.0f, 70.0f, 72.0f, 74.0f, 75.0f, 76.0f, 77.0f, 500.0f};
        const size_t M = resumed_radii.size();
        std::vector<float> rm(M * 3), rs(M * 3, std::log(2.0f)), rq(M * 4, 0.0f);
        for (size_t i = 0; i < M; ++i) {
            rm[i * 3 + 0] = bounds.center[0] + resumed_radii[i];
            rm[i * 3 + 1] = bounds.center[1];
            rm[i * 3 + 2] = bounds.center[2];
            rq[i * 4 + 0] = 1.0f;
        }
        SplatData resumed(
            0, Tensor::from_vector(rm, {M, 3}, Device::CUDA), Tensor::zeros({M, 1, 3}, Device::CUDA),
            Tensor::empty({M, 0, 3}, Device::CUDA), Tensor::from_vector(rs, {M, 3}, Device::CUDA),
            Tensor::from_vector(rq, {M, 4}, Device::CUDA), Tensor::zeros({M, 1}, Device::CUDA), 5.0f,
            SplatData::ShNLayout::Canonical);
        const auto moved_resumed = contract_splats_into_skybox(resumed, bounds).cpu();
        ASSERT_TRUE(moved_resumed.is_valid());
        const auto rm_after = resumed.means().cpu().contiguous();
        for (size_t i = 0; i < M - 1; ++i) {
            EXPECT_FALSE(moved_resumed.ptr<bool>()[i]);
            EXPECT_FLOAT_EQ(rm_after.ptr<float>()[i * 3 + 0] - bounds.center[0], resumed_radii[i]);
        }
        EXPECT_TRUE(moved_resumed.ptr<bool>()[M - 1]);
        const float stray_r = rm_after.ptr<float>()[(M - 1) * 3 + 0] - bounds.center[0];
        EXPECT_GT(stray_r, R_c);
        EXPECT_LT(stray_r, kSkyboxContractionStrayCapRatio * R);
    }

    TEST(SkyboxShellTest, SkysphereHandleUpsertPreservesVisibilityDemotesShellAndIgnoredByModelQueries) {
        LFS_CUDA_CASE_OR_SKIP();
        using namespace lfs::core;
        Scene scene;
        const auto group_id = scene.addGroup("dataset");
        const auto model_id = scene.addSplat("Model", make_ref_model(), group_id);
        ASSERT_NE(model_id, NULL_NODE);
        scene.setTrainingModelNode(model_id);

        // Start with a materialized shell hidden and locked.
        const auto sky = make_skybox(false);
        const auto shell_id = upsert_skybox_background_node(scene, sky, {.subdivisions = 3});
        ASSERT_NE(shell_id, NULL_NODE);
        scene.setNodeVisibility(shell_id, false);
        scene.setNodeLocked(std::string(kSkysphereNodeName), true);

        // Demoting to handle preserves visible/locked and drops the shell model.
        const auto handle_id = upsert_skybox_handle_node(scene);
        ASSERT_NE(handle_id, NULL_NODE);
        const auto* handle = scene.getNodeById(handle_id);
        ASSERT_NE(handle, nullptr);
        EXPECT_TRUE(is_skybox_handle(*handle));
        EXPECT_EQ(handle->name, kSkysphereNodeName);
        EXPECT_EQ(handle->parent_id, group_id);
        EXPECT_TRUE(handle->transient);
        EXPECT_EQ(handle->model, nullptr);
        EXPECT_FALSE(handle->visible);
        EXPECT_TRUE(handle->locked);

        // Model queries only see the training model, never the model-less handle.
        EXPECT_EQ(scene.getVisibleSplatNodeSlots().size(), 1u);
        const auto* combined = scene.getCombinedModel();
        ASSERT_NE(combined, nullptr);
        EXPECT_EQ(combined->size(), 64u);
    }

} // namespace

namespace {

    using lfs::core::SkyboxShellOptions;
    using lfs::core::SkyboxSHSnapshot;
    using lfs::core::SplatData;

    namespace cube_math {
        struct Dir {
            float x, y, z;
        };
        struct Face {
            int f;
            float u, v;
        };
        Dir direction(const int f, const float s, const float t) noexcept {
            switch (f) {
            case 0: return {1.0f, -t, -s};
            case 1: return {-1.0f, -t, s};
            case 2: return {s, 1.0f, t};
            case 3: return {s, -1.0f, -t};
            case 4: return {s, -t, 1.0f};
            default: return {-s, -t, -1.0f};
            }
        }
        float st(const int x, const int n) noexcept {
            return (2.0f * static_cast<float>(x) + 1.0f) / static_cast<float>(n) - 1.0f;
        }
        Face project_on(const Dir d, const int f) noexcept {
            float s = 0.0f, t = 0.0f, a = 0.0f;
            switch (f) {
            case 0:
                s = -d.z;
                t = -d.y;
                a = d.x;
                break;
            case 1:
                s = d.z;
                t = -d.y;
                a = -d.x;
                break;
            case 2:
                s = d.x;
                t = d.z;
                a = d.y;
                break;
            case 3:
                s = d.x;
                t = -d.z;
                a = -d.y;
                break;
            case 4:
                s = d.x;
                t = -d.y;
                a = d.z;
                break;
            default:
                s = -d.x;
                t = -d.y;
                a = -d.z;
                break;
            }
            const float k = 0.5f / std::max(1.0e-12f, a);
            return {f, 0.5f + k * s, 0.5f + k * t};
        }
        Face project(const Dir d) noexcept {
            const float x = std::fabs(d.x), y = std::fabs(d.y), z = std::fabs(d.z);
            return project_on(d, x >= y && x >= z ? (d.x < 0.0f) : y >= z ? 2 + (d.y < 0.0f)
                                                                          : 4 + (d.z < 0.0f));
        }
        int coord(const float u, const int n) noexcept {
            return u <= 0.0f ? 0 : (u >= 1.0f ? n - 1 : static_cast<int>(u * static_cast<float>(n)));
        }
        int nearest(const Face p, const int n) noexcept {
            return (p.f * n + coord(p.v, n)) * n + coord(p.u, n);
        }
    } // namespace cube_math

    template <typename Fn>
    SkyboxSHSnapshot make_residual_sky(const int side, Fn&& radiance, const float base_grey = 0.5f) {
        SkyboxSHSnapshot snapshot;
        snapshot.degree = 3;
        snapshot.revision = 1;
        const float dc = (base_grey - lfs::core::kSkyboxShColorOffset) / kShC0;
        snapshot.coeffs[0] = snapshot.coeffs[1] = snapshot.coeffs[2] = dc;
        snapshot.up_axis = {0.0f, -1.0f, 0.0f};
        snapshot.res_width = 4 * side;
        snapshot.res_height = side;
        snapshot.res_el_min = -0.04f;
        snapshot.res_e1 = {1.0f, 0.0f, 0.0f};
        snapshot.res_e2 = {0.0f, 0.0f, 1.0f};
        snapshot.res_u = {0.0f, -1.0f, 0.0f};
        snapshot.res_rgb.resize(static_cast<size_t>(snapshot.res_width) * static_cast<size_t>(snapshot.res_height) * 3u);
        constexpr float kPi = 3.14159265358979323846f;
        const float el_span = 0.5f * kPi - snapshot.res_el_min;
        for (int y = 0; y < snapshot.res_height; ++y) {
            const float el = snapshot.res_el_min +
                             el_span * static_cast<float>(y) / static_cast<float>(std::max(snapshot.res_height - 1, 1));
            const float ce = std::cos(el), se = std::sin(el);
            for (int x = 0; x < snapshot.res_width; ++x) {
                const float az = ((static_cast<float>(x) + 0.5f) / static_cast<float>(snapshot.res_width)) * 2.0f * kPi - kPi;
                const glm::vec3 d(ce * std::cos(az), -se, ce * std::sin(az));
                const glm::vec3 rgb = radiance(d);
                const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(snapshot.res_width) + static_cast<size_t>(x)) * 3u;
                for (int c = 0; c < 3; ++c)
                    snapshot.res_rgb[idx + c] = rgb[c] - base_grey;
            }
        }
        return snapshot;
    }

    const glm::vec3 kFlatSky(0.20f, 0.20f, 0.20f);
    constexpr float kGroundGray = 0.2f;

    // Daylight sky with the features that expose a blurry shell: a hard horizon, a small sun
    // disc and cloud edges, over a flat gray ground.
    glm::vec3 daylight_sky(const glm::vec3& d) {
        const float elevation = -d.y;
        if (elevation < 0.0f)
            return glm::vec3(kGroundGray);
        const float t = std::clamp(elevation / 0.9f, 0.0f, 1.0f);
        glm::vec3 rgb = glm::mix(glm::vec3(0.78f, 0.84f, 0.92f), glm::vec3(0.22f, 0.42f, 0.86f), t);
        const float field = std::sin(9.0f * d.x + 1.3f) * std::sin(7.0f * d.z - 0.4f) +
                            0.5f * std::sin(23.0f * d.x - 11.0f * d.z) * std::sin(17.0f * d.y + 0.8f) +
                            0.25f * std::sin(41.0f * d.z + 29.0f * d.x);
        rgb = glm::mix(rgb, glm::vec3(0.97f), 0.85f * glm::smoothstep(0.42f, 0.48f, field));
        const glm::vec3 sun = glm::normalize(glm::vec3(0.45f, -0.6f, 0.66f));
        if (glm::dot(d, sun) > std::cos(glm::radians(1.6f)))
            rgb = glm::vec3(1.0f, 0.98f, 0.9f);
        return rgb;
    }

    struct ShellView {
        std::vector<float> means, scales, rotations, sh0, opacity;
        size_t count = 0;

        explicit ShellView(const SplatData& shell)
            : count(shell.size()) {
            const auto copy = [](const lfs::core::Tensor& t) {
                const auto host = t.cpu().contiguous();
                return std::vector<float>(host.ptr<float>(), host.ptr<float>() + host.numel());
            };
            means = copy(shell.means());
            scales = copy(shell.scaling_raw());
            rotations = copy(shell.rotation_raw());
            sh0 = copy(shell.sh0());
            opacity = copy(shell.opacity_raw());
        }

        [[nodiscard]] glm::dvec3 mean(const size_t i) const { return {means[3 * i], means[3 * i + 1], means[3 * i + 2]}; }
        [[nodiscard]] glm::dvec3 sigma(const size_t i) const {
            return {std::exp(scales[3 * i]), std::exp(scales[3 * i + 1]), std::exp(scales[3 * i + 2])};
        }
        [[nodiscard]] glm::dmat3 frame(const size_t i) const {
            return glm::dmat3(glm::mat3_cast(glm::quat(rotations[4 * i], rotations[4 * i + 1],
                                                       rotations[4 * i + 2], rotations[4 * i + 3])));
        }
        [[nodiscard]] glm::dvec3 rgb(const size_t i) const {
            return glm::dvec3(sh0[3 * i], sh0[3 * i + 1], sh0[3 * i + 2]) * double(kShC0) +
                   double(lfs::core::kSkyboxShColorOffset);
        }
    };

    // Reference compositor. A splat contributes its peak response along the ray, which is the
    // footprint an EWA rasterizer draws, under the limits rasterizers apply: alpha capped at
    // 0.99, nothing beyond 3 sigma, nothing below 1/255. Splats blend front to back by view depth.
    class ShellCompositor {
    public:
        enum class Layers { All,
                            Leaves,
                            Backing };

        struct Sample {
            glm::dvec3 rgb{0.0};
            double transmittance = 1.0;
        };

        ShellCompositor(const SplatData& shell, const glm::dvec3& center, const double radius,
                        const Layers selection = Layers::All)
            : view_(shell),
              center_(center) {
            splats_.resize(view_.count);
            for (size_t i = 0; i < view_.count; ++i) {
                auto& s = splats_[i];
                s.mean = view_.mean(i);
                const double layer_radius = glm::length(s.mean - center_);
                if (selection != Layers::All && (selection == Layers::Backing) != is_backing(layer_radius, radius))
                    continue;
                const glm::dvec3 sigma = view_.sigma(i);
                const glm::dmat3 frame = view_.frame(i);
                s.whiten = glm::transpose(frame);
                for (int row = 0; row < 3; ++row)
                    for (int col = 0; col < 3; ++col)
                        s.whiten[col][row] /= sigma[row];
                s.rgb = view_.rgb(i);
                s.opacity = 1.0 / (1.0 + std::exp(-double(view_.opacity[i])));
                const glm::dvec3 u = glm::normalize(s.mean - center_);

                auto layer = std::ranges::find_if(layers_, [&](const Layer& l) {
                    return std::abs(l.radius - layer_radius) < 1e-3 * radius;
                });
                if (layer == layers_.end())
                    layer = layers_.insert(layers_.end(), Layer{layer_radius, std::vector<std::vector<uint32_t>>(6 * kGrid * kGrid)});
                auto& bins_ = layer->bins;
                const double reach = std::tan(3.05 * std::max(sigma.x, sigma.y) / layer_radius + kBinRadius);
                const glm::dvec3 t1 = glm::normalize(glm::cross(u, std::abs(u.y) < 0.9 ? glm::dvec3(0, 1, 0) : glm::dvec3(1, 0, 0)));
                const glm::dvec3 t2 = glm::cross(u, t1);
                const int steps = int(std::ceil(reach / (0.4 / kGrid)));
                for (int a = -steps; a <= steps; ++a) {
                    for (int b = -steps; b <= steps; ++b) {
                        const glm::dvec3 p = u + (reach * a / steps) * t1 + (reach * b / steps) * t2;
                        auto& bin = bins_[bin_of(p)];
                        if (bin.empty() || bin.back() != uint32_t(i))
                            bin.push_back(uint32_t(i));
                    }
                }
            }
        }

        [[nodiscard]] const ShellView& view() const { return view_; }

        [[nodiscard]] Sample render(const glm::dvec3& origin, const glm::dvec3& dir, const glm::dvec3& view_axis) const {
            const glm::dvec3 oc = origin - center_;
            const double b = glm::dot(oc, dir);
            struct Hit {
                double depth, alpha;
                uint32_t index;
            };
            std::vector<Hit> hits;
            for (const auto& layer : layers_) {
                const double t = -b + std::sqrt(std::max(b * b - glm::dot(oc, oc) + layer.radius * layer.radius, 0.0));
                for (const uint32_t i : layer.bins[bin_of(oc + t * dir)]) {
                    const auto& s = splats_[i];
                    const glm::dvec3 q = s.whiten * (origin - s.mean);
                    const glm::dvec3 w = s.whiten * dir;
                    const glm::dvec3 perp = glm::cross(q, w);
                    const double m2 = glm::dot(perp, perp) / glm::dot(w, w);
                    if (m2 > 9.0)
                        continue;
                    const double alpha = std::min(0.99, s.opacity * std::exp(-0.5 * m2));
                    if (alpha < 1.0 / 255.0)
                        continue;
                    hits.push_back({glm::dot(s.mean - origin, view_axis), alpha, i});
                }
            }
            std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
                return a.depth != b.depth ? a.depth < b.depth : a.index < b.index;
            });
            Sample out;
            for (const auto& hit : hits) {
                out.rgb += out.transmittance * hit.alpha * splats_[hit.index].rgb;
                out.transmittance *= 1.0 - hit.alpha;
            }
            return out;
        }

        [[nodiscard]] static bool is_backing(const double layer_radius, const double radius) {
            return layer_radius > 1.01 * radius;
        }

    private:
        static constexpr int kGrid = 48;
        static constexpr double kBinRadius = 0.031;

        struct Splat {
            glm::dvec3 mean;
            glm::dmat3 whiten;
            glm::dvec3 rgb;
            double opacity;
        };

        [[nodiscard]] static size_t bin_of(const glm::dvec3& p) {
            return size_t(cube_math::nearest(cube_math::project({float(p.x), float(p.y), float(p.z)}), kGrid));
        }

        // Splats of one radius share a direction grid, so an off-center ray finds each layer's hits.
        struct Layer {
            double radius;
            std::vector<std::vector<uint32_t>> bins;
        };

        ShellView view_;
        glm::dvec3 center_;
        std::vector<Splat> splats_;
        std::vector<Layer> layers_;
    };

    std::vector<glm::dvec3> uniform_directions(const size_t count, const uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        std::vector<glm::dvec3> out;
        out.reserve(count);
        while (out.size() < count) {
            const glm::dvec3 p(unit(rng), unit(rng), unit(rng));
            const double len = glm::length(p);
            if (len > 1e-3 && len <= 1.0)
                out.push_back(p / len);
        }
        return out;
    }

    // Tangent sigma of a leaf and of a backing cell, in half-cell units.
    constexpr double kShellOverlap = 1.3;
    constexpr double kShellBackingOverlap = 2.1;

    // Directions on the places a cube quadtree can leak: along all 12 seams and around all 8
    // corners, plus every cell corner and edge midpoint of each splat's own footprint.
    std::vector<glm::dvec3> stress_directions(const ShellView& view, const glm::dvec3& center, const double radius,
                                              const size_t stride) {
        std::vector<glm::dvec3> out;
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        for (int axis = 0; axis < 3; ++axis) {
            for (int i = 0; i < 12000; ++i) {
                glm::dvec3 p(unit(rng), unit(rng), unit(rng));
                p[axis] = unit(rng);
                p[(axis + 1) % 3] = (i & 1) ? 1.0 : -1.0;
                p[(axis + 2) % 3] = ((i & 2) ? 1.0 : -1.0) * (1.0 - 0.02 * std::abs(unit(rng)));
                out.push_back(glm::normalize(p));
            }
        }
        for (int corner = 0; corner < 8; ++corner) {
            const glm::dvec3 c((corner & 1) ? 1.0 : -1.0, (corner & 2) ? 1.0 : -1.0, (corner & 4) ? 1.0 : -1.0);
            out.push_back(glm::normalize(c));
            for (int i = 0; i < 4000; ++i)
                out.push_back(glm::normalize(c + 0.03 * std::pow(std::abs(unit(rng)), 2.0) * glm::dvec3(unit(rng), unit(rng), unit(rng))));
        }
        for (size_t i = 0; i < view.count; i += stride) {
            const glm::dmat3 frame = view.frame(i);
            const glm::dvec3 mean = view.mean(i) - center;
            const bool backing = ShellCompositor::is_backing(glm::length(mean), radius);
            const glm::dvec3 sigma = view.sigma(i) / (backing ? kShellBackingOverlap : kShellOverlap);
            for (int a = -2; a <= 2; ++a) {
                for (int b = -2; b <= 2; ++b)
                    out.push_back(glm::normalize(mean + 0.5 * a * sigma.x * frame[0] + 0.5 * b * sigma.y * frame[1]));
            }
            for (const double sign : {-1.0, 1.0}) {
                out.push_back(glm::normalize(mean + sign * std::sqrt(2.0) * sigma.x * frame[0]));
                out.push_back(glm::normalize(mean + sign * std::sqrt(2.0) * sigma.y * frame[1]));
            }
        }
        return out;
    }

    const std::array<float, 3> kShellCenter{12.5f, -7.25f, 3.75f};

    SkyboxShellOptions shell_options(const float radius = 120.0f) {
        return {.radius = radius, .center = kShellCenter, .auto_center = false, .device = lfs::core::Device::CPU};
    }

    double max_transmittance(const ShellCompositor& compositor, const glm::dvec3& origin,
                             const std::vector<glm::dvec3>& targets, const glm::dvec3& center, const double radius) {
        double out = 0.0;
        for (const auto& target : targets) {
            const glm::dvec3 dir = glm::normalize(center + radius * target - origin);
            out = std::max(out, compositor.render(origin, dir, dir).transmittance);
        }
        return out;
    }

    // Largest color change from the backing layer showing between the leaves: the amplitude of any
    // dot pattern the two layers could produce.
    double max_show_through(const ShellCompositor& shell, const ShellCompositor& leaves, const glm::dvec3& origin,
                            const std::vector<glm::dvec3>& targets, const glm::dvec3& center, const double radius) {
        double out = 0.0;
        for (const auto& target : targets) {
            const glm::dvec3 dir = glm::normalize(center + radius * target - origin);
            const auto both = shell.render(origin, dir, dir);
            const auto front = leaves.render(origin, dir, dir);
            const glm::dvec3 leaf_color = front.rgb / (1.0 - front.transmittance);
            for (int c = 0; c < 3; ++c)
                out = std::max(out, std::abs(both.rgb[c] - leaf_color[c]));
        }
        return out;
    }

    // Catches: a backing lattice too narrow to close by itself, a missing cube-corner cap, cells
    // that do not line up across a cube seam, a backing layer that is skipped where leaves exist,
    // and leaves so tight that the backing color shows through as dots.
    TEST(SkyboxShellTest, AdaptiveShellIsWatertightOnFacesSeamsCornersAndLevelTransitions) {
        const glm::dvec3 center(kShellCenter[0], kShellCenter[1], kShellCenter[2]);
        const double radius = 120.0;

        const auto flat = make_residual_sky(64, [](const glm::vec3&) { return kFlatSky; }, kGroundGray);
        const auto flat_shell = lfs::core::build_skybox_shell_splat_data(flat, nullptr, shell_options());
        ASSERT_NE(flat_shell, nullptr);
        ASSERT_EQ(flat_shell->size(), 2u * 6u * 32u * 32u + 8u);
        const ShellCompositor flat_compositor(*flat_shell, center, radius);
        auto flat_targets = uniform_directions(200000, 11);
        const auto flat_stress = stress_directions(flat_compositor.view(), center, radius, 1);
        flat_targets.insert(flat_targets.end(), flat_stress.begin(), flat_stress.end());
        for (const glm::dvec3 offset : {glm::dvec3(0.0), glm::dvec3(40.0, -25.0, 30.0)}) {
            const double leak = max_transmittance(flat_compositor, center + offset, flat_targets, center, radius);
            EXPECT_LT(leak, 1e-4) << "offset " << offset.x;
            RecordProperty(offset.x == 0.0 ? "flat_transmittance_center" : "flat_transmittance_offset",
                           std::to_string(leak));
        }

        const auto detailed = make_residual_sky(256, daylight_sky);
        const auto shell = lfs::core::build_skybox_shell_splat_data(detailed, nullptr, shell_options());
        ASSERT_NE(shell, nullptr);
        const ShellCompositor compositor(*shell, center, radius);
        double smallest = std::numeric_limits<double>::max(), largest = 0.0;
        for (size_t i = 0; i < compositor.view().count; ++i) {
            const auto sigma = compositor.view().sigma(i);
            smallest = std::min(smallest, sigma.x);
            largest = std::max(largest, sigma.x);
        }
        ASSERT_GT(largest / smallest, 6.0) << "the sky must exercise several quadtree levels";
        auto targets = uniform_directions(300000, 13);
        const auto stress = stress_directions(compositor.view(), center, radius, 3);
        targets.insert(targets.end(), stress.begin(), stress.end());
        const ShellCompositor leaves(*shell, center, radius, ShellCompositor::Layers::Leaves);
        const ShellCompositor backing(*shell, center, radius, ShellCompositor::Layers::Backing);
        // Only three leaves meet at a cube corner, so more of the backing cap shows there.
        std::vector<glm::dvec3> corner_targets, lattice_targets;
        for (const auto& target : targets) {
            const bool corner = glm::dot(glm::abs(target), glm::dvec3(1.0)) > std::sqrt(3.0) * std::cos(0.03);
            (corner ? corner_targets : lattice_targets).push_back(target);
        }
        for (const glm::dvec3 offset : {glm::dvec3(0.0), glm::dvec3(-30.0, 45.0, 20.0)}) {
            const std::string suffix = offset.x == 0.0 ? "_center" : "_offset";
            const double leak = max_transmittance(compositor, center + offset, targets, center, radius);
            const double backing_leak = max_transmittance(backing, center + offset, targets, center, radius);
            const double leaf_leak = max_transmittance(leaves, center + offset, lattice_targets, center, radius);
            const double corner_leak = max_transmittance(leaves, center + offset, corner_targets, center, radius);
            EXPECT_LT(leak, 1e-4) << "offset " << offset.x;
            EXPECT_LT(backing_leak, 1e-4) << "offset " << offset.x;
            const double show_through = max_show_through(compositor, leaves, center + offset, targets, center, radius);
            EXPECT_LT(leaf_leak, 0.07) << "offset " << offset.x;
            EXPECT_LT(corner_leak, 0.10) << "offset " << offset.x;
            EXPECT_LT(show_through, 0.035) << "offset " << offset.x;
            RecordProperty("detailed_show_through" + suffix, std::to_string(show_through));
            RecordProperty("detailed_transmittance" + suffix, std::to_string(leak));
            RecordProperty("detailed_backing_transmittance" + suffix, std::to_string(backing_leak));
            RecordProperty("detailed_leaf_transmittance" + suffix, std::to_string(leaf_leak));
            RecordProperty("detailed_leaf_corner_transmittance" + suffix, std::to_string(corner_leak));
        }
        RecordProperty("detailed_splats", std::to_string(shell->size()));
    }

    // Catches a refinement that leaves a hole or covers a cell twice, and leaves more than one
    // level apart on a face, across a cube seam or around a corner.
    TEST(SkyboxShellTest, AdaptiveShellLeavesPartitionTheCubeWithBalancedLevels) {
        constexpr int kFinest = 256;
        const glm::dvec3 center(kShellCenter[0], kShellCenter[1], kShellCenter[2]);
        const double radius = 120.0;
        const auto shell = lfs::core::build_skybox_shell_splat_data(make_residual_sky(kFinest, daylight_sky), nullptr,
                                                                    shell_options());
        ASSERT_NE(shell, nullptr);
        const ShellView view(*shell);

        std::vector<int> leaf_side(6 * kFinest * kFinest, 0);
        std::array<size_t, 4> leaves_per_level{};
        for (size_t i = 0; i < view.count; ++i) {
            const glm::dvec3 rel = view.mean(i) - center;
            if (ShellCompositor::is_backing(glm::length(rel), radius))
                continue;
            const auto uv = cube_math::project({float(rel.x), float(rel.y), float(rel.z)});
            // A leaf of side n is centered on (j + 0.5) / n, which no coarser side can produce.
            int n = 32;
            double x = 0.0, y = 0.0;
            for (; n <= kFinest; n *= 2) {
                x = double(uv.u) * n - 0.5;
                y = double(uv.v) * n - 0.5;
                if (std::abs(x - std::round(x)) < 0.02 && std::abs(y - std::round(y)) < 0.02)
                    break;
            }
            ASSERT_LE(n, kFinest) << "row " << i << " is not a cell center";
            ++leaves_per_level[size_t(std::countr_zero(unsigned(n / 32)))];
            const int span = kFinest / n;
            for (int dy = 0; dy < span; ++dy) {
                for (int dx = 0; dx < span; ++dx) {
                    int& cell = leaf_side[(size_t(uv.f) * kFinest + size_t(std::lround(y)) * span + dy) * kFinest +
                                          size_t(std::lround(x)) * span + dx];
                    ASSERT_EQ(cell, 0) << "cell covered twice";
                    cell = n;
                }
            }
        }
        for (const size_t count : leaves_per_level)
            EXPECT_GT(count, 0u);

        for (int f = 0; f < 6; ++f) {
            for (int y = 0; y < kFinest; ++y) {
                for (int x = 0; x < kFinest; ++x) {
                    const int own = leaf_side[(size_t(f) * kFinest + y) * kFinest + x];
                    ASSERT_NE(own, 0) << "hole at face " << f << " " << x << " " << y;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int nx = x + dx, ny = y + dy;
                            const bool out_x = nx < 0 || nx >= kFinest, out_y = ny < 0 || ny >= kFinest;
                            if (out_x && out_y)
                                continue;
                            const int other = leaf_side[size_t(cube_math::nearest(
                                cube_math::project(cube_math::direction(f, cube_math::st(nx, kFinest), cube_math::st(ny, kFinest))), kFinest))];
                            ASSERT_LE(std::max(own, other), 2 * std::min(own, other))
                                << "face " << f << " " << x << " " << y << " next to " << nx << " " << ny;
                        }
                    }
                }
            }
        }
    }

    struct ColorError {
        double max = 0.0;
        double rms = 0.0;
    };

    ColorError measure_color(const ShellCompositor& compositor, const SkyboxSHSnapshot& sky, const glm::dvec3& origin,
                             const std::vector<glm::dvec3>& dirs) {
        ColorError out;
        double sum = 0.0;
        const glm::dvec3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        for (const auto& dir : dirs) {
            // A fixed camera axis, so depth order varies across the view like in a real frame.
            glm::dvec3 axis = axes[0];
            for (const auto& candidate : axes)
                if (std::abs(glm::dot(candidate, dir)) > std::abs(glm::dot(axis, dir)))
                    axis = candidate;
            axis *= glm::dot(axis, dir) < 0.0 ? -1.0 : 1.0;
            const auto sample = compositor.render(origin, dir, axis);
            const auto truth = lfs::core::eval_skybox_sh_rgb(sky, float(dir.x), float(dir.y), float(dir.z));
            for (int c = 0; c < 3; ++c) {
                const double error = std::clamp(sample.rgb[c], 0.0, 1.0) - std::clamp(double(truth[c]), 0.0, 1.0);
                out.max = std::max(out.max, std::abs(error));
                sum += error * error;
            }
        }
        out.rms = std::sqrt(sum / (3.0 * double(dirs.size())));
        return out;
    }

    // Catches polka dots and honeycomb: a lattice whose blobs do not sum to a flat field shows the
    // cell pattern on a uniform sky, and one that under-refines shows steps on a smooth gradient.
    TEST(SkyboxShellTest, AdaptiveShellRendersUniformAndSmoothSkyWithoutRipple) {
        const glm::dvec3 center(kShellCenter[0], kShellCenter[1], kShellCenter[2]);
        const auto dirs = uniform_directions(200000, 17);

        const auto flat = make_residual_sky(64, [](const glm::vec3&) { return kFlatSky; }, kGroundGray);
        const auto flat_shell = lfs::core::build_skybox_shell_splat_data(flat, nullptr, shell_options());
        ASSERT_NE(flat_shell, nullptr);
        auto flat_dirs = dirs;
        const ShellCompositor flat_compositor(*flat_shell, center, 120.0);
        const auto flat_stress = stress_directions(flat_compositor.view(), center, 120.0, 1);
        flat_dirs.insert(flat_dirs.end(), flat_stress.begin(), flat_stress.end());
        const auto flat_error = measure_color(flat_compositor, flat, center, flat_dirs);
        EXPECT_LT(flat_error.max, 1e-5);
        RecordProperty("flat_ripple_max", std::to_string(flat_error.max));

        const auto smooth = make_residual_sky(256, [](const glm::vec3& d) {
            const float e = std::clamp(-d.y, 0.0f, 1.0f);
            const float t = e * e * (3.0f - 2.0f * e);
            return glm::mix(glm::vec3(kGroundGray), glm::vec3(0.25f, 0.45f, 0.85f), t) +
                   0.04f * t * glm::vec3(d.x, d.z, d.x * d.z);
        });
        const auto smooth_shell = lfs::core::build_skybox_shell_splat_data(smooth, nullptr, shell_options());
        ASSERT_NE(smooth_shell, nullptr);
        EXPECT_LT(smooth_shell->size(), 40000u);
        const auto smooth_error = measure_color(ShellCompositor(*smooth_shell, center, 120.0), smooth, center, dirs);
        EXPECT_LT(smooth_error.max, 0.010);
        EXPECT_LT(smooth_error.rms, 0.003);
        RecordProperty("smooth_error_max", std::to_string(smooth_error.max));
        RecordProperty("smooth_error_rms", std::to_string(smooth_error.rms));
        RecordProperty("smooth_splats", std::to_string(smooth_shell->size()));
    }

    // Catches a shell that is no sharper than the uniform icosphere it replaces, one that spends
    // its budget on the flat ground, and one that exceeds the splat budget.
    TEST(SkyboxShellTest, AdaptiveShellIsSharperThanLegacyIcosphereWithinBudget) {
        const glm::dvec3 center(kShellCenter[0], kShellCenter[1], kShellCenter[2]);
        const auto sky = make_residual_sky(256, daylight_sky);
        const auto dirs = uniform_directions(200000, 19);

        const auto shell = lfs::core::build_skybox_shell_splat_data(sky, nullptr, shell_options());
        ASSERT_NE(shell, nullptr);
        EXPECT_GT(shell->size(), 40000u);
        EXPECT_LE(shell->size(), 150000u);
        const auto adaptive = measure_color(ShellCompositor(*shell, center, 120.0), sky, center, dirs);

        auto legacy_options = shell_options();
        legacy_options.adaptive = false;
        legacy_options.subdivisions = 6;
        const auto legacy_shell = lfs::core::build_skybox_shell_splat_data(sky, nullptr, legacy_options);
        ASSERT_NE(legacy_shell, nullptr);
        ASSERT_EQ(legacy_shell->size(), 40962u);
        const auto legacy = measure_color(ShellCompositor(*legacy_shell, center, 120.0), sky, center, dirs);

        EXPECT_LT(2.5 * adaptive.rms, legacy.rms) << "adaptive " << adaptive.rms << " legacy " << legacy.rms;
        RecordProperty("adaptive_rms", std::to_string(adaptive.rms));
        RecordProperty("legacy_rms", std::to_string(legacy.rms));
        RecordProperty("adaptive_splats", std::to_string(shell->size()));

        // The flat ground keeps its base cells, in both layers, and its neutral 0.20 nadir: no bright nadir.
        const ShellView view(*shell);
        size_t ground = 0;
        for (size_t i = 0; i < view.count; ++i) {
            const glm::dvec3 u = glm::normalize(view.mean(i) - center);
            if (-u.y > -0.36)
                continue;
            ++ground;
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(view.rgb(i)[c], kGroundGray, 1e-3);
        }
        EXPECT_GT(ground, 2000u);
        EXPECT_LT(ground, 7000u);
    }

    // Catches a sphere fit that the backing layer or the uneven leaf density pulls off the shell,
    // for a full sphere and for a dome whose centroid is not its center.
    TEST(SkyboxShellTest, AdaptiveShellBoundsRoundTrip) {
        const auto sky = make_residual_sky(256, daylight_sky);
        for (const float min_elevation_sin : {-1.0f, 0.0f}) {
            auto options = shell_options(240.0f);
            options.min_elevation_sin = min_elevation_sin;
            const auto shell = lfs::core::build_skybox_shell_splat_data(sky, nullptr, options);
            ASSERT_NE(shell, nullptr);
            const auto bounds = lfs::core::compute_skybox_shell_bounds_from_shell(*shell);
            ASSERT_TRUE(bounds.has_value());
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(bounds->center[c], kShellCenter[c], 0.05f);
            EXPECT_NEAR(bounds->radius, 240.0f, 0.24f);
            if (min_elevation_sin > -1.0f) {
                const ShellView view(*shell);
                for (size_t i = 0; i < view.count; ++i) {
                    const glm::dvec3 rel = view.mean(i) - glm::dvec3(kShellCenter[0], kShellCenter[1], kShellCenter[2]);
                    EXPECT_GT(-rel.y / glm::length(rel), -0.08);
                }
            }
        }
    }

    // Catches a radius that ignores the capture path (parallax), one that leaves the viewer's
    // far range, and an automatic radius that overrides an explicit request.
    TEST(SkyboxShellTest, AutomaticRadiusKeepsParallaxLowAndRespectsExplicitRadius) {
        const auto sky = make_residual_sky(64, [](const glm::vec3&) { return kFlatSky; }, kGroundGray);
        const auto radius_of = [&](SkyboxShellOptions options) {
            options.device = lfs::core::Device::CPU;
            options.auto_center = false;
            const auto shell = lfs::core::build_skybox_shell_splat_data(sky, nullptr, options);
            EXPECT_NE(shell, nullptr);
            const auto bounds = shell ? lfs::core::compute_skybox_shell_bounds_from_shell(*shell) : std::nullopt;
            EXPECT_TRUE(bounds.has_value());
            return bounds ? bounds->radius : 0.0f;
        };
        EXPECT_NEAR(radius_of({.camera_extent = 10.0f}), 200.0f, 0.2f);
        EXPECT_NEAR(radius_of({.camera_extent = 1000.0f}), 2500.0f, 2.5f);
        EXPECT_GT(radius_of({.camera_extent = 5000.0f}), 5500.0f);
        // One misregistered camera must not push the sky past the viewer's far plane (1e5).
        EXPECT_NEAR(radius_of({.camera_extent = 1.0e5f}), 15000.0f, 15.0f);
        EXPECT_NEAR(radius_of({.radius = 80.0f, .camera_extent = 10.0f}), 80.0f, 0.08f);
        EXPECT_NEAR(radius_of({.subdivisions = 4, .camera_extent = 10.0f}), 200.0f, 0.2f);
    }

    // Catches a foreground that the shell export moves, prunes or leaves outside the shell.
    TEST(SkyboxShellTest, AdaptiveShellEnclosesForegroundWithoutMutation) {
        LFS_CUDA_CASE_OR_SKIP();
        using namespace lfs::core;
        auto model = make_ref_model();
        std::vector<Tensor> before;
        for (const auto* t : {&model->means(), &model->scaling_raw(), &model->rotation_raw(),
                              &model->opacity_raw(), &model->sh0(), &model->shN()})
            before.push_back(t->cpu().contiguous());
        const auto sky = make_residual_sky(64, daylight_sky);
        SkyboxShellOptions options{.auto_center = false, .device = Device::CPU, .camera_extent = 4.0f};
        const auto shell = build_skybox_shell_splat_data(sky, model.get(), options);
        ASSERT_NE(shell, nullptr);
        EXPECT_EQ(shell->get_max_sh_degree(), model->get_max_sh_degree());

        const ShellView view(*shell);
        double innermost = std::numeric_limits<double>::max();
        for (size_t i = 0; i < view.count; ++i)
            innermost = std::min(innermost, glm::length(view.mean(i)) - 3.0 * view.sigma(i).z);
        const auto means = model->means().cpu().contiguous();
        double reach = 0.0;
        for (size_t i = 0; i < size_t(model->size()); ++i) {
            const float* p = means.ptr<float>() + 3 * i;
            reach = std::max(reach, double(std::hypot(p[0], p[1], p[2])) + 3.0 * std::exp(-4.0));
        }
        EXPECT_GT(innermost, 1.1 * reach);
        EXPECT_GT(innermost, 1.1 * options.camera_extent);

        EXPECT_EQ(model->visible_count(), 64u);
        EXPECT_FALSE(model->has_deleted_mask());
        size_t index = 0;
        for (const auto* t : {&model->means(), &model->scaling_raw(), &model->rotation_raw(),
                              &model->opacity_raw(), &model->sh0(), &model->shN()}) {
            const auto after = t->cpu().contiguous();
            ASSERT_EQ(before[index].bytes(), after.bytes());
            EXPECT_EQ(std::memcmp(before[index].data_ptr(), after.data_ptr(), after.bytes()), 0);
            ++index;
        }
    }

    // Catches an export that leaves far outliers outside the shell it writes, a fit that moves the
    // interior foreground, and a second fit or a rebuilt shell that drifts from the first sphere.
    TEST(SkyboxShellTest, ExportFitProjectsEveryFarOutlierInsideTheShellAndLeavesTheInteriorUntouched) {
        LFS_CUDA_CASE_OR_SKIP();
        using namespace lfs::core;
        constexpr size_t kCore = 60000, kOutliers = 30, N = kCore + kOutliers;
        constexpr float kCameraExtent = 23.0f;
        std::mt19937 rng(11);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        std::vector<float> means(N * 3), rotation(N * 4, 0.0f);
        for (size_t i = 0; i < N; ++i) {
            glm::vec3 d(normal(rng), normal(rng), normal(rng));
            d = glm::normalize(d);
            const float r = i < kCore ? 30.0f * std::cbrt(uniform(rng))
                                      : 600.0f + 1815.0f * static_cast<float>(i - kCore) / (kOutliers - 1);
            for (int k = 0; k < 3; ++k)
                means[i * 3 + k] = r * d[k];
            rotation[i * 4] = 1.0f;
        }
        const SplatData model(
            3, Tensor::from_vector(means, {N, 3}, Device::CUDA), Tensor::zeros({N, 1, 3}, Device::CUDA),
            Tensor::zeros({N, 15, 3}, Device::CUDA), Tensor::full({N, 3}, -3.0f, Device::CUDA),
            Tensor::from_vector(rotation, {N, 4}, Device::CUDA), Tensor::zeros({N, 1}, Device::CUDA), 20.0f,
            SplatData::ShNLayout::Canonical);

        const auto sky = make_residual_sky(64, daylight_sky);
        SkyboxShellOptions options{.auto_center = false, .device = Device::CPU, .camera_extent = kCameraExtent};
        const auto shell = build_skybox_shell_splat_data(sky, &model, options);
        ASSERT_NE(shell, nullptr);
        const auto bounds = compute_skybox_shell_bounds_from_shell(*shell);
        ASSERT_TRUE(bounds.has_value());
        const float R = bounds->radius;
        EXPECT_NEAR(R, 20.0f * kCameraExtent, 0.5f);
        const auto outside_before = skybox_outside_mask(model, *bounds);
        ASSERT_EQ(outside_before.count_nonzero(), kOutliers);
        ASSERT_TRUE(skybox_contraction_is_safe(model, *bounds));

        const auto fitted = with_splats_inside_skybox(model, *bounds);
        ASSERT_TRUE(fitted.has_value());
        ASSERT_EQ(static_cast<size_t>(fitted->size()), N);
        EXPECT_EQ(skybox_outside_mask(*fitted, *bounds).count_nonzero(), 0u);

        const auto after = fitted->means().cpu().contiguous();
        const auto scale_after = fitted->scaling_raw().cpu().contiguous();
        const auto rotation_after = fitted->rotation_raw().cpu().contiguous();
        const float inner = kSkyboxContractionInnerRatio * R, cap = kSkyboxContractionRadiusRatio * R;
        size_t interior = 0;
        for (size_t i = 0; i < N; ++i) {
            const glm::vec3 before(means[i * 3], means[i * 3 + 1], means[i * 3 + 2]);
            const glm::vec3 now(after.ptr<float>()[i * 3], after.ptr<float>()[i * 3 + 1], after.ptr<float>()[i * 3 + 2]);
            const float r = glm::length(glm::dvec3(now) - glm::dvec3(bounds->center[0], bounds->center[1], bounds->center[2]));
            ASSERT_LT(r, cap + 0.01f) << i;
            if (i < kCore) {
                ++interior;
                ASSERT_EQ(std::memcmp(&now, &before, sizeof(now)), 0) << i;
                for (int k = 0; k < 3; ++k)
                    ASSERT_EQ(scale_after.ptr<float>()[i * 3 + k], -3.0f) << i;
                ASSERT_EQ(std::memcmp(rotation_after.ptr<float>() + i * 4, rotation.data() + i * 4, 4 * sizeof(float)), 0) << i;
            } else {
                EXPECT_GT(r, inner) << i;
                EXPECT_GT(glm::dot(glm::normalize(now), glm::normalize(before)), 0.9999f) << i;
                EXPECT_LT(std::exp(scale_after.ptr<float>()[i * 3]), std::exp(-3.0f)) << i;
            }
        }
        EXPECT_EQ(interior, kCore);

        EXPECT_FALSE(with_splats_inside_skybox(*fitted, *bounds).has_value());
        options.radius = R;
        const auto pinned = build_skybox_shell_splat_data(sky, &*fitted, options);
        ASSERT_NE(pinned, nullptr);
        const auto pinned_bounds = compute_skybox_shell_bounds_from_shell(*pinned);
        ASSERT_TRUE(pinned_bounds.has_value());
        EXPECT_NEAR(pinned_bounds->radius, R, 0.002f * R);
    }

    // Catches a change that reroutes the small icospheres other callers and tests ask for, and a
    // residual sky that still bakes onto the blurry icosphere.
    TEST(SkyboxShellTest, IcosphereStaysForSmallRequestsAndResidualSkyBakesAdaptively) {
        const auto residual_sky = make_residual_sky(64, daylight_sky);
        auto options = shell_options();
        options.subdivisions = 4;
        const auto small = lfs::core::build_skybox_shell_splat_data(residual_sky, nullptr, options);
        ASSERT_NE(small, nullptr);
        EXPECT_EQ(small->size(), 2562u);
        options.subdivisions = 5;
        options.adaptive = false;
        const auto legacy = lfs::core::build_skybox_shell_splat_data(residual_sky, nullptr, options);
        ASSERT_NE(legacy, nullptr);
        EXPECT_EQ(legacy->size(), 40962u);
        const auto sh_only_legacy = lfs::core::build_skybox_shell_splat_data(make_skybox(false), nullptr, options);
        ASSERT_NE(sh_only_legacy, nullptr);
        EXPECT_EQ(sh_only_legacy->size(), 10242u);

        auto residual = make_skybox(false);
        residual.res_width = 512;
        residual.res_height = 128;
        residual.res_rgb.assign(size_t(residual.res_width) * residual.res_height * 3, 0.0f);
        for (int y = 40; y < 60; ++y)
            for (int x = 100; x < 140; ++x)
                for (int c = 0; c < 3; ++c)
                    residual.res_rgb[(size_t(y) * residual.res_width + x) * 3 + c] = 0.3f;
        const auto shell = lfs::core::build_skybox_shell_splat_data(residual, nullptr, shell_options());
        ASSERT_NE(shell, nullptr);
        EXPECT_GT(shell->size(), 2u * 6152u);
        EXPECT_LE(shell->size(), 200000u);
        const glm::dvec3 center(kShellCenter[0], kShellCenter[1], kShellCenter[2]);
        const ShellCompositor compositor(*shell, center, 120.0);
        EXPECT_LT(max_transmittance(compositor, center, uniform_directions(100000, 23), center, 120.0), 0.002);
        const auto error = measure_color(compositor, residual, center, uniform_directions(100000, 29));
        EXPECT_LT(error.rms, 0.01);
    }

} // namespace

TEST(SkyboxShellTest, AutoFitRejectsIsolatedAndNonfiniteReach) {
    LFS_CUDA_CASE_OR_SKIP();
    using namespace lfs::core;
    auto model = make_ref_model();
    const auto sky = make_skybox(false);
    SkyboxShellOptions opts{.subdivisions = 3};
    model->means().slice(0, 0, 1).fill_(1.e9f);
    model->scaling_raw().slice(0, 1, 2).fill_(std::numeric_limits<float>::infinity());
    const auto shell = build_skybox_shell_splat_data(sky, model.get(), opts);
    ASSERT_TRUE(shell);
    const auto bounds = compute_skybox_shell_bounds_from_shell(*shell);
    ASSERT_TRUE(bounds);
    EXPECT_NEAR(bounds->radius, opts.min_auto_radius, .01f);
    model->deleted() = Tensor::zeros({size_t(model->size())}, Device::CUDA, DataType::Float32);
    EXPECT_FALSE(build_skybox_shell_splat_data(sky, model.get(), opts));
}

TEST(SkyboxShellTest, ResidualSkyFadesNadirToNeutralGrayWithoutAlteringUpperOrShOnly) {
    using namespace lfs::core;
    // Daylight residual sky: upper hemisphere stays exact, nadir fades to neutral 0.20.
    const auto daylight = make_residual_sky(64, [](const glm::vec3&) { return glm::vec3(0.75f, 0.82f, 0.94f); }, 0.80f);
    const auto zenith = eval_skybox_sh_rgb(daylight, 0.0f, -1.0f, 0.0f);
    const auto nadir = eval_skybox_sh_rgb(daylight, 0.0f, 1.0f, 0.0f);
    EXPECT_NEAR(zenith[0], 0.75f, 1e-3f);
    EXPECT_NEAR(zenith[1], 0.82f, 1e-3f);
    EXPECT_NEAR(zenith[2], 0.94f, 1e-3f);
    for (int c = 0; c < 3; ++c)
        EXPECT_NEAR(nadir[c], 0.20f, 1e-5f);

    // Closed/black sky with an all-zero residual stays strictly black everywhere.
    auto black_res = make_skybox(true);
    black_res.res_width = 64;
    black_res.res_height = 16;
    black_res.res_rgb.assign(64u * 16u * 3u, 0.0f);
    EXPECT_FALSE(skybox_snapshot_is_non_black(black_res));
    const auto black_nadir = eval_skybox_sh_rgb(black_res, 0.0f, 1.0f, 0.0f);
    for (int c = 0; c < 3; ++c)
        EXPECT_EQ(black_nadir[c], 0.0f);

    // Night sky below 0.20 DC keeps a capped dark neutral nadir rather than brightening to 0.20.
    const auto night = make_residual_sky(64, [](const glm::vec3&) { return glm::vec3(0.05f, 0.06f, 0.09f); }, 0.08f);
    const auto night_nadir = eval_skybox_sh_rgb(night, 0.0f, 1.0f, 0.0f);
    for (int c = 0; c < 3; ++c)
        EXPECT_NEAR(night_nadir[c], 0.08f, 1e-4f);

    // SH-only snapshot (no residual map) keeps raw SH evaluation at nadir untouched.
    const auto sh_only = make_skybox(false);
    float raw_nadir[3];
    eval_skybox_sh_rgb_raw(sh_only.coeffs.data(), sh_only.degree, 0.0f, 1.0f, 0.0f, raw_nadir);
    const auto eval_nadir = eval_skybox_sh_rgb(sh_only, 0.0f, 1.0f, 0.0f);
    for (int c = 0; c < 3; ++c)
        EXPECT_NEAR(eval_nadir[c], raw_nadir[c], 1e-6f);
}

// Catches a large-extent scene (reach past the 2500 low-parallax cap) dropping to 1.10 * reach
// and putting the 0.82 R contraction trigger inside ordinary far geometry.
TEST(SkyboxShellTest, LargeExtentScenePreservesOrdinaryFarGeometryOutsideContractionTrigger) {
    LFS_CUDA_CASE_OR_SKIP();
    using namespace lfs::core;
    constexpr size_t kOrdinary = 4000;
    constexpr size_t kOutliers = 2;
    constexpr size_t N = kOrdinary + kOutliers;
    std::mt19937 rng(37);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> means(N * 3), rot(N * 4, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        glm::vec3 d(normal(rng), normal(rng), normal(rng));
        d = glm::normalize(d);
        const float r = i < kOrdinary ? 3000.0f * (0.2f + 0.8f * static_cast<float>(i) / (kOrdinary - 1))
                                      : 6500.0f + 1000.0f * static_cast<float>(i - kOrdinary);
        for (int c = 0; c < 3; ++c)
            means[i * 3 + c] = r * d[c];
        rot[i * 4] = 1.0f;
    }
    const SplatData ordinary_only(
        0, Tensor::from_vector(std::vector<float>(means.begin(), means.begin() + kOrdinary * 3), {kOrdinary, 3}, Device::CUDA),
        Tensor::zeros({kOrdinary, 1, 3}, Device::CUDA), Tensor::empty({kOrdinary, 0, 3}, Device::CUDA),
        Tensor::full({kOrdinary, 3}, -3.0f, Device::CUDA),
        Tensor::from_vector(std::vector<float>(rot.begin(), rot.begin() + kOrdinary * 4), {kOrdinary, 4}, Device::CUDA),
        Tensor::zeros({kOrdinary, 1}, Device::CUDA), 200.0f, SplatData::ShNLayout::Canonical);
    const SplatData with_outliers(
        0, Tensor::from_vector(means, {N, 3}, Device::CUDA), Tensor::zeros({N, 1, 3}, Device::CUDA),
        Tensor::empty({N, 0, 3}, Device::CUDA), Tensor::full({N, 3}, -3.0f, Device::CUDA),
        Tensor::from_vector(rot, {N, 4}, Device::CUDA), Tensor::zeros({N, 1}, Device::CUDA), 200.0f,
        SplatData::ShNLayout::Canonical);

    const auto sky = make_residual_sky(64, daylight_sky);
    const SkyboxShellOptions opts{.auto_center = false, .device = Device::CPU, .camera_extent = 100.0f};
    const auto analytic = compute_skybox_shell_bounds(&ordinary_only, opts, &sky);
    ASSERT_TRUE(analytic.valid());
    EXPECT_GE(analytic.radius, 1.35f * 2995.0f);
    EXPECT_GT(analytic.radius * kSkyboxContractionTriggerRatio, 3000.0f);

    const auto shell = build_skybox_shell_splat_data(sky, &ordinary_only, opts);
    ASSERT_NE(shell, nullptr);
    const auto fitted_bounds = compute_skybox_shell_bounds_from_shell(*shell);
    ASSERT_TRUE(fitted_bounds.has_value());
    EXPECT_NEAR(fitted_bounds->radius, analytic.radius, 0.005f * analytic.radius);
    EXPECT_FALSE(with_splats_inside_skybox(ordinary_only, *fitted_bounds).has_value());

    // With true far outliers past the shell, contraction keeps all ordinary rows untouched.
    const auto analytic_out = compute_skybox_shell_bounds(&with_outliers, opts, &sky);
    ASSERT_TRUE(analytic_out.valid());
    const auto contracted = with_splats_inside_skybox(with_outliers, analytic_out);
    ASSERT_TRUE(contracted.has_value());
    EXPECT_EQ(skybox_outside_mask(*contracted, analytic_out).count_nonzero(), 0u);
    const auto after = contracted->means().cpu().contiguous();
    for (size_t i = 0; i < kOrdinary; ++i) {
        const float* p = after.ptr<float>() + 3 * i;
        const float r = std::hypot(p[0], p[1], p[2]);
        if (r <= analytic_out.radius * kSkyboxContractionInnerRatio) {
            EXPECT_FLOAT_EQ(p[0], means[3 * i + 0]);
            EXPECT_FLOAT_EQ(p[1], means[3 * i + 1]);
            EXPECT_FLOAT_EQ(p[2], means[3 * i + 2]);
        }
    }
}

// Catches foreground_reach rejecting valid CPU soft-delete masks because deleted_mask_matches_size
// requires Device::CUDA.
TEST(SkyboxShellTest, CpuModelWithSoftDeleteMaskBuildsShellAndIgnoresDeletedOutlier) {
    using namespace lfs::core;
    constexpr size_t N = 64;
    std::vector<float> means(N * 3, 0.0f), rot(N * 4, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        const float a = static_cast<float>(i) * 0.2f;
        means[i * 3 + 0] = 3.0f * std::cos(a);
        means[i * 3 + 1] = 0.5f * std::sin(a);
        means[i * 3 + 2] = 3.0f * std::sin(a);
        rot[i * 4] = 1.0f;
    }
    means[0] = 5000.0f;
    SplatData cpu_model(
        0, Tensor::from_vector(means, {N, 3}, Device::CPU), Tensor::zeros({N, 1, 3}, Device::CPU),
        Tensor::empty({N, 0, 3}, Device::CPU), Tensor::full({N, 3}, -4.0f, Device::CPU),
        Tensor::from_vector(rot, {N, 4}, Device::CPU), Tensor::zeros({N, 1}, Device::CPU), 5.0f,
        SplatData::ShNLayout::Canonical);
    std::vector<bool> del(N, false);
    del[0] = true;
    cpu_model.deleted() = Tensor::from_vector(del, {N}, Device::CPU);

    const auto sky = make_skybox(false);
    const SkyboxShellOptions opts{.subdivisions = 3, .auto_center = false, .device = Device::CPU};
    const auto bounds = compute_skybox_shell_bounds(&cpu_model, opts, &sky);
    ASSERT_TRUE(bounds.valid());
    EXPECT_NEAR(bounds.radius, opts.min_auto_radius, 0.01f);
    const auto shell = build_skybox_shell_splat_data(sky, &cpu_model, opts);
    ASSERT_NE(shell, nullptr);
    const auto recovered = compute_skybox_shell_bounds_from_shell(*shell);
    ASSERT_TRUE(recovered.has_value());
    EXPECT_NEAR(recovered->radius, opts.min_auto_radius, 0.05f);
}
