/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/scene.hpp"
#include "core/skybox_shell.hpp"

#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <gtest/gtest.h>
#include <limits>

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

    TEST(SkyboxShellTest, ClosedBlackSkyboxProducesNoShellOrNode) {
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
        auto sky = make_skybox(false);
        sky.up_axis = {0.0f, -1.0f, 0.0f};
        auto ref = make_ref_model();

        const auto opts = lfs::core::make_lidar_skybox_shell_options();
        EXPECT_EQ(opts.subdivisions, 5);
        EXPECT_FLOAT_EQ(opts.min_elevation_sin, 0.0f);
        auto shell = lfs::core::build_skybox_shell_splat_data(sky, ref.get(), opts);
        ASSERT_NE(shell, nullptr);
        EXPECT_GT(shell->size(), 4500u);
        EXPECT_LT(shell->size(), 6000u);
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

        // Upper hemisphere (LiDAR dome) with off-origin center — centroid != sphere center.
        auto lidar_sky = make_skybox(false);
        lidar_sky.up_axis = {0.0f, -1.0f, 0.0f};
        lfs::core::SkyboxShellOptions hemi_opts = lfs::core::make_lidar_skybox_shell_options();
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
