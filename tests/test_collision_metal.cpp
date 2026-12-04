/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/collision.hpp"
#include "core/error.hpp"
#include "core/tensor_backend.hpp"

#include <algorithm>
#include <cmath>
#include <glm/gtc/quaternion.hpp>
#include <gtest/gtest.h>
#include <random>
#include <ranges>
#include <string_view>
#include <vector>

namespace {
    using namespace lfs::core;

    std::vector<glm::ivec3> cells(glm::ivec3 count) {
        std::vector<glm::ivec3> out;
        out.reserve(static_cast<size_t>(count.x) * static_cast<size_t>(count.y) * static_cast<size_t>(count.z));
        for (int z = 0; z < count.z; ++z)
            for (int y = 0; y < count.y; ++y)
                for (int x = 0; x < count.x; ++x)
                    out.emplace_back(x, y, z);
        return out;
    }

    template <class Fn>
    void expect_error(Fn&& fn, std::string_view key) {
        try {
            fn();
            FAIL() << "Expected error with key: " << key;
        } catch (const lfs::Exception& error) {
            EXPECT_EQ(collisionErrorField(error.error(), "message_key"), key);
        }
    }

    struct Gaussian {
        glm::vec3 center, scale;
        glm::quat rotation{1, 0, 0, 0};
        float alpha = 0.6f;
    };

    CollisionSource make_source(const std::vector<Gaussian>& gs, Device device = Device::CPU) {
        std::vector<float> means, scales, rotations, opacity;
        for (const auto& g : gs) {
            means.insert(means.end(), {g.center.x, g.center.y, g.center.z});
            scales.insert(scales.end(), {g.scale.x, g.scale.y, g.scale.z});
            rotations.insert(rotations.end(), {g.rotation.w, g.rotation.x, g.rotation.y, g.rotation.z});
            opacity.push_back(g.alpha);
        }
        return {
            Tensor::from_vector(means, {gs.size(), 3}, device),
            Tensor::from_vector(scales, {gs.size(), 3}, device),
            Tensor::from_vector(rotations, {gs.size(), 4}, device),
            Tensor::from_vector(opacity, {gs.size()}, device),
            {},
            glm::mat4(1.0f)};
    }

    // Independent clamped-center density oracle without BVH or uniform-region proofs.
    bool reference_occupied(const std::vector<Gaussian>& gs, glm::vec3 center, float size, float opacity) {
        double density = 0.0;
        for (const auto& g : gs) {
            auto axes = glm::mat3_cast(g.rotation);
            for (int a = 0; a < 3; ++a)
                axes[a] *= g.scale[a];
            glm::vec3 extent;
            for (int a = 0; a < 3; ++a)
                extent[a] = 3.0f * glm::length(glm::vec3(axes[0][a], axes[1][a], axes[2][a]));
            if (glm::any(glm::greaterThan(glm::abs(center - g.center), extent + size * 0.5f)))
                continue;
            const auto delta = glm::clamp(g.center, center - size * 0.5f, center + size * 0.5f) - g.center;
            const auto q = glm::inverse(glm::dmat3(axes)) * glm::dvec3(delta);
            density += g.alpha * std::exp(-0.5 * glm::dot(q, q));
        }
        return density > 0.0 && density >= -std::log1p(-double(opacity));
    }

    class CollisionMetalTest : public ::testing::Test {
    protected:
        void SetUp() override {
            if (default_gpu_backend() != GpuBackend::Metal) {
                GTEST_SKIP() << "Metal GPU tensor backend is not active";
            }
        }
    };

    TEST_F(CollisionMetalTest, MatchesReferenceOracleForRotatedThinOverlappingGaussians) {
        std::mt19937 rng(791);
        std::uniform_real_distribution<float> p(-0.3f, 0.3f);
        std::vector<Gaussian> gs;
        for (int i = 0; i < 33; ++i) {
            gs.push_back({{p(rng), p(rng), p(rng)},
                          {0.12f, 0.06f, 0.003f},
                          glm::angleAxis(p(rng) * 8.0f, glm::normalize(glm::vec3(1, 2, 3))),
                          0.4f});
        }
        for (int i = 0; i < 20; ++i) {
            gs.push_back({{0.8f, 0.1f, 0.0f}, {0.04f, 0.04f, 0.04f}, {1, 0, 0, 0}, 0.01f});
        }

        const auto input = make_source(gs);
        const CollisionSettings settings{.voxel_size = 0.04f, .opacity = 0.1f, .max_gaussian_area = 0.0f, .auto_resolution = false, .cleanup = false};

        uint64_t mixed = 0;
        const auto volume = generateCollision(input, settings, {}, {}, {}, [&](uint64_t value) {
            EXPECT_GE(value, mixed);
            mixed = value;
        });

        uint64_t expected_mixed = 0;
        for (const auto block : cells((volume.dimensions + 3) / 4)) {
            const auto count = std::ranges::count_if(cells(glm::ivec3(4)), [&](auto q) {
                return volume.occupied(block * 4 + q);
            });
            expected_mixed += (count > 0 && count < 64);
        }
        EXPECT_GT(expected_mixed, 0u);
        EXPECT_EQ(mixed, expected_mixed);

        EXPECT_THROW(
            generateCollision(input, settings, {}, {}, {}, [](uint64_t value) {
                if (value)
                    throw OperationCancelled();
            }),
            OperationCancelled);

        uint64_t count = 0;
        for (const auto cell : cells(volume.dimensions)) {
            glm::vec3 center;
            for (int a = 0; a < 3; ++a)
                center[a] = std::fma(float(cell[a]) + 0.5f, settings.voxel_size, volume.origin[a]);
            const bool expected = reference_occupied(gs, center, settings.voxel_size, settings.opacity);
            ASSERT_EQ(volume.occupied(cell), expected) << cell.x << ',' << cell.y << ',' << cell.z;
            count += expected ? 1u : 0u;
        }
        EXPECT_EQ(volume.occupied_count, count);
    }

    TEST_F(CollisionMetalTest, NearCutoffDistantSupportAndBoundedFaintProof) {
        const float alpha = 0.003192742820829153f;
        std::vector<Gaussian> gs(33, {{0, 0, 0}, {0.01f, 0.01f, 0.01f}, {1, 0, 0, 0}, alpha});
        gs.insert(gs.end(), 33, {{100, 0, 0}, {0.01f, 0.01f, 0.01f}, {1, 0, 0, 0}, alpha});
        const auto v = generateCollision(make_source(gs), {.voxel_size = 0.1f, .opacity = 0.1f, .max_gaussian_area = 0.0f, .auto_resolution = false, .cleanup = false});
        for (const float x : {0.0f, 100.0f}) {
            EXPECT_TRUE(v.occupied(glm::ivec3(glm::floor((glm::vec3(x, 0.0f, 0.0f) - v.origin) / 0.1f))));
        }

        const auto faint = make_source(std::vector<Gaussian>(8192, {{0, 0, 0}, {0.01f, 0.01f, 0.01f}, {1, 0, 0, 0}, 1e-6f}));
        EXPECT_THROW(
            generateCollision(faint, {.voxel_size = 0.1f, .opacity = 0.1f, .max_gaussian_area = 0.0f, .auto_resolution = false, .cleanup = false}),
            lfs::Exception);
    }

    TEST_F(CollisionMetalTest, InvalidGeometryErrorsAndDeletedMask) {
        const auto valid = make_source({{{0, 0, 0}, {0.1f, 0.1f, 0.1f}}});
        for (const auto& means : {Tensor{}, Tensor::zeros({1, 2}), Tensor::zeros({0, 3})}) {
            auto input = valid;
            input.means = means;
            expect_error([&] { generateCollision(input, {}); }, "collision.geometry_invalid");
        }
        for (auto field : {&CollisionSource::means, &CollisionSource::scales, &CollisionSource::rotations,
                           &CollisionSource::opacity, &CollisionSource::deleted}) {
            auto input = valid;
            input.*field = Tensor::zeros({1, 3}, Device::CPU, DataType::Bool);
            expect_error([&] { generateCollision(input, {}); }, "collision.geometry_invalid");
        }
        auto nonfinite = make_source({{{0, 0, 0}, {INFINITY, 0.1f, 0.1f}}});
        expect_error([&] { generateCollision(nonfinite, {}); }, "collision.geometry_nonfinite");

        auto zero_opacity = make_source({{{0, 0, 0}, {0.1f, 0.2f, 0.3f}}});
        zero_opacity.opacity = Tensor::zeros({1});
        EXPECT_THROW(generateCollision(zero_opacity, {}), lfs::Exception);

        EXPECT_THROW(
            generateCollision(valid, {}, {}, [](float, const auto&) { return false; }),
            std::runtime_error);

        // Deleted Gaussians must not contribute to occupancy.
        auto two = make_source({
            {{0.0f, 0.0f, 0.0f}, {0.1f, 0.1f, 0.1f}},
            {{5.0f, 0.0f, 0.0f}, {0.1f, 0.1f, 0.1f}},
        });
        two.deleted = Tensor::from_vector(std::vector<bool>{false, true}, {2}, Device::CPU);
        const auto filtered = generateCollision(two, {.voxel_size = 0.05f, .opacity = 0.1f, .max_gaussian_area = 0.0f, .auto_resolution = false, .cleanup = false});
        const auto single = generateCollision(make_source({{{0.0f, 0.0f, 0.0f}, {0.1f, 0.1f, 0.1f}}}),
                                              {.voxel_size = 0.05f, .opacity = 0.1f, .max_gaussian_area = 0.0f, .auto_resolution = false, .cleanup = false});
        EXPECT_EQ(filtered.occupied_count, single.occupied_count);
        EXPECT_EQ(filtered.words, single.words);
    }

    TEST_F(CollisionMetalTest, AutoResolutionIsRelativeForBakedAndNodeScale) {
        const std::vector<Gaussian> gs{
            {{-0.13f, 0.07f, 0.11f}, {0.1f, 0.2f, 0.3f}},
            {{0.31f, -0.09f, -0.21f}, {0.2f, 0.1f, 0.15f}}};
        const CollisionSettings settings{.voxel_size = 0.05f, .opacity = 0.1f, .max_gaussian_area = 0.0f, .auto_resolution = true, .cleanup = true};
        float resolved = 0.0f;
        const auto base = generateCollision(make_source(gs), settings, {}, {}, [&](float size) { resolved = size; });
        EXPECT_FLOAT_EQ(resolved, base.settings.voxel_size);

        auto explicit_settings = base.settings;
        explicit_settings.auto_resolution = false;
        const auto explicit_vol = generateCollision(make_source(gs), explicit_settings);
        EXPECT_EQ(base.words, explicit_vol.words);
        EXPECT_EQ(base.origin, explicit_vol.origin);
        EXPECT_EQ(base.dimensions, explicit_vol.dimensions);
        EXPECT_EQ(base.occupied_count, explicit_vol.occupied_count);

        for (const float scale : {0.01f, 10.0f}) {
            for (const bool baked : {false, true}) {
                auto scaled = gs;
                for (auto& g : scaled) {
                    g.center *= baked ? scale : 1.0f;
                    g.scale *= baked ? scale : 1.0f;
                }
                auto input = make_source(scaled);
                input.transform = glm::mat4(baked ? 1.0f : scale);
                input.transform[3][3] = 1.0f;
                const auto volume = generateCollision(input, settings);
                EXPECT_NEAR(volume.settings.voxel_size / base.settings.voxel_size, scale, scale * 1e-5);
                EXPECT_NEAR(double(volume.occupied_count) / double(base.occupied_count), 1.0, 0.02);
                for (const auto probe : cells(glm::ivec3(17))) {
                    const auto cell = glm::ivec3(glm::floor((glm::vec3(probe - 8) * 0.1f - base.origin) / base.settings.voxel_size));
                    const auto p = base.origin + (glm::vec3(cell) + 0.5f) * base.settings.voxel_size;
                    EXPECT_EQ(base.occupied(cell), volume.occupied(glm::ivec3(glm::floor((p * scale - volume.origin) / volume.settings.voxel_size))));
                }
            }
        }
    }

    TEST_F(CollisionMetalTest, GpuInputTensorsMatchCpuInputTensors) {
        const std::vector<Gaussian> gs{
            {{0.0f, 0.0f, 0.0f}, {0.15f, 0.1f, 0.08f}, glm::angleAxis(0.6f, glm::normalize(glm::vec3(1, 1, 0))), 0.8f},
            {{0.25f, 0.05f, -0.05f}, {0.1f, 0.12f, 0.02f}, glm::angleAxis(-0.9f, glm::normalize(glm::vec3(0, 1, 2))), 0.7f},
        };
        const CollisionSettings settings{.voxel_size = 0.04f, .opacity = 0.1f, .max_gaussian_area = 0.0f, .auto_resolution = false, .cleanup = false};
        const auto from_cpu = generateCollision(make_source(gs, Device::CPU), settings);
        const auto from_gpu = generateCollision(make_source(gs, Device::GPU), settings);
        EXPECT_EQ(from_gpu.origin, from_cpu.origin);
        EXPECT_EQ(from_gpu.dimensions, from_cpu.dimensions);
        EXPECT_EQ(from_gpu.occupied_count, from_cpu.occupied_count);
        EXPECT_EQ(from_gpu.words, from_cpu.words);
    }

} // namespace
