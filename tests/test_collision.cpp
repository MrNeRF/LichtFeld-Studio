/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "app/converter.hpp"
#include "core/argument_parser.hpp"
#include "core/collision.hpp"
#include "core/cuda/collision_voxelization_kernels.hpp"
#include "core/native_fs.hpp"
#include "core/splat_data.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "io/collision_export.hpp"
#include "io/project/collision_serialization.hpp"
#include "licht_test_support.hpp"
#include <array>
#include <chrono>
#include <cuda_runtime.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>

using namespace lfs::core;

TEST(Collision, MalformedTopologyAndSettings) {
    CollisionVolume volume{.dimensions = {5, 5, 5}, .edge = 8, .words = {3, 0, 0, 0, 0, 0, 0, 0, 0}};
    ASSERT_NO_THROW(volume.validate());
    for (const auto pointer : {2u, 4u, CollisionVolume::brick_tag, UINT32_MAX}) {
        SCOPED_TRACE(pointer);
        volume.words[1] = pointer;
        collision_test::expectError([&] { volume.validate(); }, "collision.data_invalid");
    }
    volume.words = {1};
    volume.occupied_count = 125;
    ASSERT_NO_THROW(volume.validate());
    for (const uint64_t count : {uint64_t(126), UINT64_MAX}) {
        volume.occupied_count = count;
        collision_test::expectError([&] { volume.validate(); }, "collision.data_invalid");
    }
    for (const float invalid : {-1.f, INFINITY, NAN})
        for (const auto field : {&CollisionSettings::voxel_size, &CollisionSettings::opacity, &CollisionSettings::max_gaussian_area}) {
            CollisionSettings settings;
            settings.*field = invalid;
            collision_test::expectError([&] { settings.validate(); }, "collision.settings_invalid");
        }
    for (const auto settings : {CollisionSettings{.voxel_size = 0}, CollisionSettings{.opacity = 1},
                                CollisionSettings{.max_gaussian_area = 1, .cleanup = false}})
        collision_test::expectError([&] { settings.validate(); }, "collision.settings_invalid");
    volume.occupied_count = 125;
    for (const auto settings : {CollisionSettings{}, CollisionSettings{.opacity = 0},
                                CollisionSettings{.max_gaussian_area = 1}, CollisionSettings{.cleanup = false}}) {
        volume.settings = settings;
        EXPECT_NO_THROW(volume.validate());
    }
}

TEST(Collision, InvalidVolumeAndPayloadErrorsKeepKeysAndDiagnostics) {
    const CollisionVolume valid{.dimensions = {4, 4, 4}, .edge = 4, .words = {0}};
    for (const auto words : {std::vector<uint32_t>{}, {2}, {CollisionVolume::brick_tag}, {CollisionVolume::brick_tag | 1, 0}, {0, 0}}) {
        auto volume = valid;
        volume.words = words;
        collision_test::expectError([&] { volume.validate(); }, "collision.data_invalid");
    }
    auto padded = valid;
    padded.dimensions = {1, 1, 1};
    padded.words = {CollisionVolume::brick_tag | 1, 2, 0};
    collision_test::expectError([&] { padded.validate(); }, "collision.data_invalid");
    using namespace lfs::io::project;
    const auto bytes = encodeCollision(valid);
    ASSERT_NO_THROW(decodeCollision(bytes));
    collision_test::expectError([&] { decodeCollision(std::span(bytes).first(3)); }, "collision.data_invalid");
    for (const auto [offset, value] : {std::pair{0u, 0u}, {4u, 2u}, {56u, 2u}, {60u, 2u}, {64u, 2u}, {68u, 2u}}) {
        auto damaged = bytes;
        chapter_binary::write_u32(damaged, offset, value);
        collision_test::expectError([&] { decodeCollision(damaged); }, "collision.data_invalid");
    }
}

TEST(Collision, PresentationTranslatesKeysAndHidesUnexpectedDiagnostics) {
    auto& locale = lfs::event::LocalizationManager::getInstance();
    const auto language = locale.getCurrentLanguage();
    ASSERT_TRUE(locale.initialize(PROJECT_ROOT_PATH "/src/visualizer/gui/resources/locales"));
    ASSERT_TRUE(locale.setLanguage("de"));
    const auto failure = collisionError("collision.data_invalid", "Invalid collision pointer or shared subtree", lfs::ErrorCode::DataLoss, "37 / 17");
    EXPECT_EQ(localizedCollisionError(failure), std::string(LOC("collision.data_invalid")) + "\n37 / 17");
    EXPECT_NE(std::string(failure.what()).find("Invalid collision pointer"), std::string::npos);
    EXPECT_EQ(localizedCollisionError(std::runtime_error("unexpected diagnostic")), LOC("selection.operation_failed_generic"));
    ASSERT_TRUE(locale.setLanguage(language.empty() ? "en" : language));
}

namespace {
    using collision_test::cells;
    struct Gaussian {
        glm::vec3 center, scale;
        glm::quat rotation{1, 0, 0, 0};
        float alpha = .6f;
    };
    CollisionSource source(const std::vector<Gaussian>& gs) {
        std::vector<float> means, scales, rotations, opacity;
        for (const auto& g : gs) {
            means.insert(means.end(), {g.center.x, g.center.y, g.center.z});
            scales.insert(scales.end(), {g.scale.x, g.scale.y, g.scale.z});
            rotations.insert(rotations.end(), {g.rotation.w, g.rotation.x, g.rotation.y, g.rotation.z});
            opacity.push_back(g.alpha);
        }
        return {Tensor::from_vector(means, {gs.size(), 3}), Tensor::from_vector(scales, {gs.size(), 3}), Tensor::from_vector(rotations, {gs.size(), 4}), Tensor::from_vector(opacity, {gs.size()}), {}, glm::mat4(1)};
    }
    // Independent clamped-centre density oracle, without BVH or uniform proofs.
    bool reference(const std::vector<Gaussian>& gs, glm::vec3 center, float size, float opacity) {
        double density = 0;
        for (const auto& g : gs) {
            auto axes = glm::mat3_cast(g.rotation);
            for (int a = 0; a < 3; ++a)
                axes[a] *= g.scale[a];
            glm::vec3 extent;
            for (int a = 0; a < 3; ++a)
                extent[a] = 3 * glm::length(glm::vec3(axes[0][a], axes[1][a], axes[2][a]));
            if (glm::any(glm::greaterThan(glm::abs(center - g.center), extent + size * .5f)))
                continue;
            const auto delta = glm::clamp(g.center, center - size * .5f, center + size * .5f) - g.center;
            const auto q = glm::inverse(glm::dmat3(axes)) * glm::dvec3(delta);
            density += g.alpha * std::exp(-.5 * glm::dot(q, q));
        }
        return density > 0 && density >= -std::log1p(-double(opacity));
    }
    class CollisionGpu : public ::testing::Test {
        void SetUp() override {
            int n = 0;
            if (cudaGetDeviceCount(&n) != cudaSuccess || !n)
                GTEST_SKIP() << "CUDA device unavailable";
        }
    };
    TEST_F(CollisionGpu, InvalidGeometryErrorsCarryLocaleKeys) {
        const auto valid = source({{{0, 0, 0}, {.1f, .1f, .1f}}});
        for (const auto means : {Tensor{}, Tensor::zeros({1, 2}), Tensor::zeros({0, 3})}) {
            auto input = valid;
            input.means = means;
            collision_test::expectError([&] { generateCollision(input, {}); }, "collision.geometry_invalid");
        }
        for (auto field : {&CollisionSource::means, &CollisionSource::scales, &CollisionSource::rotations, &CollisionSource::opacity, &CollisionSource::deleted}) {
            auto input = valid;
            input.*field = Tensor::zeros({1, 3}, Device::CPU, DataType::Bool);
            collision_test::expectError([&] { generateCollision(input, {}); }, "collision.geometry_invalid");
        }
    }
    TEST_F(CollisionGpu, RotatedThinFaintOverlapAndDuplicateMortonKeys) {
        std::mt19937 rng(791);
        std::uniform_real_distribution<float> p(-.3f, .3f);
        std::vector<Gaussian> gs;
        for (int i = 0; i < 33; ++i)
            gs.push_back({{p(rng), p(rng), p(rng)}, {.12f, .06f, .003f}, glm::angleAxis(p(rng) * 8, glm::normalize(glm::vec3(1, 2, 3))), .4f});
        for (int i = 0; i < 20; ++i)
            gs.push_back({{.8f, .1f, 0}, {.04f, .04f, .04f}, {1, 0, 0, 0}, .01f});
        auto input = source(gs);
        CollisionSettings settings{.04f, .1f, 0, false, false};
        uint64_t mixed = 0;
        const auto volume = generateCollision(input, settings, {}, {}, {}, [&](uint64_t value) {
            EXPECT_GE(value, mixed);
            mixed = value;
        });
        uint64_t expected_mixed = 0;
        for (const auto block : cells((volume.dimensions + 3) / 4)) {
            const auto count = std::ranges::count_if(cells(glm::ivec3(4)), [&](auto p) { return volume.occupied(block * 4 + p); });
            expected_mixed += count > 0 && count < 64;
        }
        EXPECT_GT(expected_mixed, 0);
        EXPECT_EQ(mixed, expected_mixed);
        EXPECT_THROW(generateCollision(input, settings, {}, {}, {}, [](uint64_t value) {
                         if (value)
                             throw OperationCancelled();
                     }),
                     OperationCancelled);
        uint64_t count = 0;
        for (const auto cell : cells(volume.dimensions)) {
            glm::vec3 center;
            for (int a = 0; a < 3; ++a)
                center[a] = std::fma(float(cell[a]) + .5f, settings.voxel_size, volume.origin[a]);
            const auto expected = reference(gs, center, settings.voxel_size, settings.opacity);
            ASSERT_EQ(volume.occupied(cell), expected) << cell.x << ',' << cell.y << ',' << cell.z;
            count += expected;
        }
        EXPECT_EQ(volume.occupied_count, count);
    }
    TEST_F(CollisionGpu, NearCutoffDistantSupportAndBoundedFaintProof) {
        const float alpha = .003192742820829153f;
        std::vector<Gaussian> gs(33, {{0, 0, 0}, {.01f, .01f, .01f}, {1, 0, 0, 0}, alpha});
        gs.insert(gs.end(), 33, {{100, 0, 0}, {.01f, .01f, .01f}, {1, 0, 0, 0}, alpha});
        auto input = source(gs);
        const auto v = generateCollision(input, {.1f, .1f, 0, false, false});
        for (const float x : {0.f, 100.f})
            EXPECT_TRUE(v.occupied(glm::ivec3(glm::floor((glm::vec3(x, 0, 0) - v.origin) / .1f))));
        input = source(std::vector<Gaussian>(8192, {{0, 0, 0}, {.01f, .01f, .01f}, {1, 0, 0, 0}, 1e-6f}));
        EXPECT_THROW(generateCollision(input, {.1f, .1f, 0, false, false}), lfs::Exception);
    }
    struct FailingRead : TensorExpr<FailingRead> {
        Tensor input;
        Tensor* copy;
        const TensorShape& shape_impl() const { return input.shape(); }
        Device device_impl() const { return input.device(); }
        DataType dtype_impl() const { return input.dtype(); }
        cudaStream_t stream_hint_impl() const { return input.stream(); }
        FailingRead snapshot_impl() const { return *this; }
        Tensor eval_impl() const {
            CUDAStreamGuard home(input.stream());
            const auto delay = [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); };
            LFS_ENSURE_CUDA_SUCCESS(cudaLaunchHostFunc(input.stream(), delay, nullptr), "delay partial snapshot read");
            *copy = input.clone();
            throw std::runtime_error("injected snapshot failure");
        }
    };
    struct ForceDeferred {
        ForceDeferred() { internal::lazy_executor_set_size_heuristic_override_for_testing(false); }
        ~ForceDeferred() { internal::lazy_executor_set_size_heuristic_override_for_testing(std::nullopt); }
    };
    struct CaptureCase {
        static constexpr size_t n = 100000, begin = 37, count = 17;
        Tensor raw_rotation = Tensor::full({n, 4}, 2.f, Device::CUDA), partial_copy;
        SplatData model{0, Tensor::arange(0, n * 3, 1, Device::CUDA).reshape({n, 3}), Tensor::zeros({n, 1, 3}, Device::CUDA), {}, Tensor::full({n, 3}, std::log(2.f), Device::CUDA), raw_rotation, Tensor::zeros({n, 1}, Device::CUDA), 1};
        CollisionSource captured;
        explicit CaptureCase(bool fail) {
            model.deleted() = Tensor::zeros({n}, Device::CUDA, DataType::Bool);
            if (fail)
                model.rotation_raw() = FailingRead{{}, raw_rotation, &partial_copy};
        }
        void mutate(cudaStream_t writer) {
            for (auto* tensor : {&model.means_raw(), &model.scaling_raw(), &raw_rotation, &model.opacity_raw()})
                ASSERT_EQ(cudaMemsetAsync(tensor->data_ptr(), 0, tensor->bytes(), writer), cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(model.deleted().data_ptr(), 1, model.deleted().bytes(), writer), cudaSuccess);
        }
        void expectOwnedRange() const {
            for (const auto& [tensor, columns, expected, step] : {
                     std::tuple{captured.means, 3u, float(begin * 3), 1.f},
                     {captured.scales, 3u, 2.f, 0.f},
                     {captured.rotations, 4u, .5f, 0.f},
                     {captured.opacity, 1u, .5f, 0.f},
                     {captured.deleted, 1u, 0.f, 0.f}}) {
                EXPECT_EQ(tensor.size(0), count);
                EXPECT_EQ(tensor.numel(), count * columns);
                const auto cpu = tensor.to(DataType::Float32).cpu();
                for (size_t i = 0; i < cpu.numel(); ++i)
                    EXPECT_FLOAT_EQ(cpu.ptr<float>()[i], expected + step * i);
            }
        }
    };
    TEST_F(CollisionGpu, CaptureSuccessAndExceptionFenceReadsBeforeCrossStreamMutation) {
        ForceDeferred force_deferred;
        cudaStream_t writer, reader;
        ASSERT_EQ(cudaStreamCreateWithFlags(&writer, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking), cudaSuccess);
        for (const auto capture_stream : {reader, cudaStream_t{nullptr}})
            for (bool fail : {false, true}) {
                SCOPED_TRACE(fail);
                CUDAStreamGuard writing(writer);
                CaptureCase sample(fail);
                {
                    CUDAStreamGuard reading(capture_stream);
                    if (fail) {
                        ASSERT_TRUE(sample.model.rotation_raw().is_deferred());
                        EXPECT_THROW(captureCollisionSource(sample.model), std::runtime_error);
                    } else
                        sample.captured = captureCollisionSource(sample.model, glm::mat4(1), CaptureCase::begin, CaptureCase::count);
                }
                EXPECT_EQ(cudaStreamQuery(capture_stream), cudaSuccess);
                EXPECT_EQ(cudaStreamQuery(writer), cudaSuccess);
                ASSERT_NO_FATAL_FAILURE(sample.mutate(writer));
                if (fail)
                    EXPECT_FLOAT_EQ(sample.partial_copy.to(Device::CPU).ptr<float>()[0], 2);
                else
                    sample.expectOwnedRange();
                ASSERT_EQ(cudaStreamSynchronize(writer), cudaSuccess);
            }
        EXPECT_EQ(cudaStreamDestroy(reader), cudaSuccess);
        EXPECT_EQ(cudaStreamDestroy(writer), cudaSuccess);
    }
    TEST_F(CollisionGpu, AutoResolutionIsRelativeForBakedAndNodeScaleAndRejectsInvalidSources) {
        const std::vector<Gaussian> gs{{{-.13f, .07f, .11f}, {.1f, .2f, .3f}},
                                       {{.31f, -.09f, -.21f}, {.2f, .1f, .15f}}};
        const CollisionSettings settings{.05f, .1f, 0, true, true};
        float resolved = 0;
        const auto base = generateCollision(source(gs), settings, {}, {}, [&](float size) { resolved = size; });
        EXPECT_FLOAT_EQ(resolved, base.settings.voxel_size);
        auto explicit_settings = base.settings;
        explicit_settings.auto_resolution = false;
        const auto explicit_volume = generateCollision(source(gs), explicit_settings);
        EXPECT_EQ(base.words, explicit_volume.words);
        EXPECT_EQ(base.origin, explicit_volume.origin);
        EXPECT_EQ(base.dimensions, explicit_volume.dimensions);
        EXPECT_EQ(base.occupied_count, explicit_volume.occupied_count);
        for (float scale : {.01f, 10.f})
            for (bool baked : {false, true}) {
                auto scaled = gs;
                for (auto& g : scaled) {
                    g.center *= baked ? scale : 1;
                    g.scale *= baked ? scale : 1;
                }
                auto input = source(scaled);
                input.transform = glm::mat4(baked ? 1.f : scale);
                input.transform[3][3] = 1;
                const auto volume = generateCollision(input, settings);
                EXPECT_NEAR(volume.settings.voxel_size / base.settings.voxel_size, scale, scale * 1e-5);
                EXPECT_NEAR(double(volume.occupied_count) / base.occupied_count, 1., .02);
                for (const auto probe : cells(glm::ivec3(17))) {
                    const auto cell = glm::ivec3(glm::floor((glm::vec3(probe - 8) * .1f - base.origin) / base.settings.voxel_size));
                    const auto p = base.origin + (glm::vec3(cell) + .5f) * base.settings.voxel_size;
                    EXPECT_EQ(base.occupied(cell), volume.occupied(glm::ivec3(glm::floor((p * scale - volume.origin) / volume.settings.voxel_size))));
                }
            }
        auto input = source({{{0, 0, 0}, {.1f, .2f, .3f}}});
        input.opacity = Tensor::zeros({1});
        EXPECT_THROW(generateCollision(input, settings), lfs::Exception);
        input = source({{{0, 0, 0}, {INFINITY, .1f, .1f}}});
        collision_test::expectError([&] { generateCollision(input, settings); }, "collision.geometry_nonfinite");
        input = source({{{0, 0, 0}, {.1f, .1f, .1f}}});
        EXPECT_THROW(generateCollision(input, settings, {}, [](float, const auto&) { return false; }), std::runtime_error);
    }
    using collision_test::box;
    CapsuleQuery queryVolumes(std::vector<std::shared_ptr<const CollisionVolume>> volumes, glm::mat4 transform = glm::mat4(1)) {
        return [volumes = std::move(volumes), transform](auto feet, auto up, float height, float radius) {
            return std::ranges::any_of(volumes, [&](const auto& v) { return collisionCapsuleIntersects(*v, transform, feet, up, height, radius); });
        };
    }
    void advanceFrames(WalkState& state, const WalkSettings& settings, const CapsuleQuery& query, glm::vec3 up,
                       glm::vec3 velocity, int frames, float dt, bool hold_position = false) {
        const auto grounded = state.feet;
        for (int frame = 0; frame < frames; ++frame) {
            ASSERT_NO_THROW(advanceWalk(state, settings, up, velocity, dt, query));
            ASSERT_FALSE(query(state.feet, up, settings.height, settings.radius));
            ASSERT_TRUE(state.grounded);
            if (hold_position)
                ASSERT_EQ(state.feet, grounded);
        }
    }
    TEST(CollisionWalk, AnalyticalClearanceAndTransformedSegment) {
        const auto v = box({}, glm::ivec3(1));
        for (const auto [feet, up, height, radius, hit] : {
                 std::tuple{glm::vec3(-.25f, 0, .5f), glm::vec3(0, 1, 0), 2.f, .25f, false},
                 {{-.249f, 0, .5f}, {0, 1, 0}, 2.f, .25f, true},
                 {{1.2f, 1.2f, .5f}, {0, 0, 1}, .4f, .2f, false}})
            EXPECT_EQ(collisionCapsuleIntersects(*v, glm::mat4(1), feet, up, height, radius), hit);
        EXPECT_TRUE(collisionCapsuleIntersects(*v, glm::rotate(glm::mat4(1), .5f, {0, 0, 1}), {.3f, .3f, .5f}, {0, 1, 0}, 1, .1f));
    }
    TEST(CollisionWalk, WallSweepLedgeAndEditedGeometryAreSafe) {
        const auto floor = box({-2, -1, -2}, {4, 1, 4});
        auto transform = glm::mat4(1);
        const auto wall = box({.5f, 0, -2}, {1, 400, 400}, .01f);
        const auto ceiling = box({-2, 2, -2}, {4, 1, 4});
        const auto obstacles = queryVolumes({wall, ceiling});
        const CapsuleQuery query = [&](auto feet, auto up, float height, float radius) {
            return collisionCapsuleIntersects(*floor, transform, feet, up, height, radius) ||
                   obstacles(feet, up, height, radius);
        };
        WalkSettings settings;
        WalkState state{.eye = {0, 1.8f, -1.99f}};
        EXPECT_THROW(advanceWalk(state, settings, {0, 1, 0}, {}, .016f, query), lfs::Exception);
        settleWalk(state, settings, {0, 1, 0}, query);
        EXPECT_NEAR(state.eye.y, settings.height, .001f);
        advanceFrames(state, settings, query, {0, 1, 0}, {10, 0, 0}, 500, .1f);
        EXPECT_LE(state.eye.x, .251f);
        const auto grounded = state.feet;
        advanceFrames(state, settings, query, {0, 1, 0}, {0, 0, 100}, 500, .1f, true);
        for (bool edit_geometry : {false, true}) {
            settings.height = edit_geometry ? 1.7f : 2.1f;
            transform[3].y = edit_geometry ? .1f : 0;
            EXPECT_THROW(advanceWalk(state, settings, {0, 1, 0}, {}, .016f, query), lfs::Exception);
            EXPECT_EQ(state.feet, grounded);
        }
        transform[3].y = 0;
        EXPECT_NO_THROW(advanceWalk(state, settings, {0, 1, 0}, {}, .016f, query));
        WalkState unsupported{.eye = {100, 100, 100}};
        EXPECT_THROW(settleWalk(unsupported, settings, {0, 1, 0}, query), lfs::Exception);
        EXPECT_THROW(advanceWalk(state, settings, {0, 1, 0}, {}, .016f, [](auto, auto, float, float) { return false; }), lfs::Exception);
    }
    TEST(CollisionWalk, MinimumStepFitsButLowerCeilingBlocksLift) {
        for (float height : {1.85f, 1.75f}) {
            const auto query = queryVolumes({box({-2, -1, -2}, {4, 1, 4}), box({.5f, 0, -2}, {100, 10, 400}, .01f),
                                             box({-2, height, -2}, {400, 10, 400}, .01f)});
            WalkSettings settings;
            WalkState state{.eye = {0, 1.7f, 0}, .presentation = {0, 1.7f, 0}};
            settleWalk(state, settings, {0, 1, 0}, query);
            advanceFrames(state, settings, query, {0, 1, 0}, {.5f, 0, 0}, 50, .05f);
            advanceFrames(state, settings, query, {0, 1, 0}, {}, 500, .016f);
            EXPECT_EQ(state.eye.x > 1, height == 1.85f);
            if (height == 1.85f)
                EXPECT_NEAR(state.eye.y, 1.8f, .001f);
            EXPECT_LE(state.presentation.y, height);
        }
    }
    TEST(CollisionWalk, RepeatedIdleAndMovementAcrossTransformsAndPrecisionBoundaries) {
        auto exercise = [](const auto& query, WalkSettings settings, glm::vec3 up, glm::vec3 eye, glm::vec3 velocity) {
            WalkState state{.eye = eye};
            ASSERT_NO_THROW(settleWalk(state, settings, up, query));
            advanceFrames(state, settings, query, up, {}, 500, .016f, velocity == glm::vec3(0));
            advanceFrames(state, settings, query, up, velocity, 200, .016f, velocity == glm::vec3(0));
        };
        for (float translation : {0.f, 100.f, 1000.f, -10000.f})
            for (float scale : {.01f, 1.f, 100.f})
                for (float angle : {0.f, .37f, 1.1f}) {
                    auto t = glm::scale(glm::rotate(glm::translate(glm::mat4(1), glm::vec3(translation)), angle, glm::normalize(glm::vec3(1, 2, 3))), glm::vec3(scale));
                    exercise(queryVolumes({box({-20, -1, -20}, {40, 1, 40})}, t), {1.7f * scale, .25f * scale, .3f * scale, 2 * scale},
                             glm::normalize(glm::vec3(t * glm::vec4(0, 1, 0, 0))), glm::vec3(t * glm::vec4(0, 2, 0, 1)), glm::vec3(t * glm::vec4(.2f, 0, 0, 0)));
                }
        for (float altitude : {.1234567f, 1.99999f, 15.9999f, 127.999f, 1023.9999f, -1024.0001f, 8191.9995f})
            for (float height : {.7f, 1.7f, 3.14159f, 17.f})
                for (float radius : {.025f, .25f})
                    exercise(queryVolumes({box({-20, altitude - 1, -20}, {40, 1, 40})}), {height, radius, .3f, 2}, {0, 1, 0}, {0, altitude + height + radius, 0}, {});
    }
    TEST(CollisionWalk, SettleSnapsFromLowEyeHighDropHeadObstructionAndWallEdge) {
        const WalkSettings settings{};
        const auto floor = box({-4, -1, -4}, {8, 1, 8});
        const auto floor_only = queryVolumes({floor});

        // Camera below standing height lifts cleanly onto the floor instead of rejecting.
        for (const float eye_y : {.08f, .4f, 1.0f, 1.65f, 1.695f}) {
            SCOPED_TRACE(eye_y);
            WalkState state{.eye = {0, eye_y, 0}};
            ASSERT_NO_THROW(settleWalk(state, settings, {0, 1, 0}, floor_only));
            EXPECT_NEAR(state.feet.y, 0.f, .002f);
            EXPECT_NEAR(state.eye.y, settings.height, .002f);
            EXPECT_NEAR(state.eye.x, 0.f, 1e-4f);
            EXPECT_NEAR(state.eye.z, 0.f, 1e-4f);
            advanceFrames(state, settings, floor_only, {0, 1, 0}, {}, 10, .016f, true);
        }

        // Camera close to an upper floor lifts onto that floor rather than dropping through it.
        const auto two_story = queryVolumes({box({-4, -.2f, -4}, {40, 2, 40}, .1f), box({-4, -4, -4}, {8, 1, 8})});
        {
            WalkState state{.eye = {0, .15f, 0}};
            ASSERT_NO_THROW(settleWalk(state, settings, {0, 1, 0}, two_story));
            EXPECT_NEAR(state.feet.y, 0.f, .002f);
            EXPECT_NEAR(state.eye.y, settings.height, .002f);
        }

        // Camera hovering several stories up drops cleanly to the floor; far above still rejects.
        {
            WalkState state{.eye = {0, 10.f, 0}};
            ASSERT_NO_THROW(settleWalk(state, settings, {0, 1, 0}, floor_only));
            EXPECT_NEAR(state.eye.y, settings.height, .002f);
            WalkState too_high{.eye = {0, 20.f, 0}};
            collision_test::expectError([&] { settleWalk(too_high, settings, {0, 1, 0}, floor_only); }, "collision.walk_no_support");
        }

        // Overhead ceiling or mid-air floater near head height drops onto the clear floor below.
        const auto floater_overhead = queryVolumes({floor, box({.18f, 1.80f, 0}, {1, 1, 1}, .05f)});
        {
            WalkState state{.eye = {0, 1.95f, 0}};
            ASSERT_NO_THROW(settleWalk(state, settings, {0, 1, 0}, floater_overhead));
            EXPECT_NEAR(state.feet.y, 0.f, .002f);
            EXPECT_NEAR(state.eye.y, settings.height, .002f);
            advanceFrames(state, settings, floater_overhead, {0, 1, 0}, {}, 10, .016f, true);
        }

        // Uneven bump inside the capsule radius lifts onto the local surface (exact hemisphere contact).
        const auto uneven_floor = queryVolumes({floor, box({.12f, 0, -1}, {20, 2, 40}, .05f)});
        {
            WalkState state{.eye = {0, 1.2f, 0}};
            ASSERT_NO_THROW(settleWalk(state, settings, {0, 1, 0}, uneven_floor));
            const float expected_feet_y =
                .1f - (settings.radius - std::sqrt(settings.radius * settings.radius - .12f * .12f));
            EXPECT_NEAR(state.feet.y, expected_feet_y, .002f);
            EXPECT_NEAR(state.eye.y, settings.height + expected_feet_y, .002f);
            advanceFrames(state, settings, uneven_floor, {0, 1, 0}, {}, 10, .016f, true);
        }

        // Hugging a wall nudges back onto the same side of the wall and never crosses through it.
        const auto walled = queryVolumes({floor, box({.5f, 0, -4}, {1, 400, 800}, .01f)});
        {
            WalkState state{.eye = {.4f, 1.7f, 0}};
            ASSERT_NO_THROW(settleWalk(state, settings, {0, 1, 0}, walled));
            EXPECT_LE(state.eye.x, .251f);
            EXPECT_NEAR(state.feet.y, 0.f, .002f);
            advanceFrames(state, settings, walled, {0, 1, 0}, {}, 10, .016f, true);
        }

        // Genuinely cramped spaces and embedded cameras still reject cleanly.
        const auto crawlspace = queryVolumes({floor, box({-4, 1.4f, -4}, {8, 1, 8})});
        {
            WalkState cramped{.eye = {0, .8f, 0}};
            collision_test::expectError([&] { settleWalk(cramped, settings, {0, 1, 0}, crawlspace); }, "collision.walk_blocked");
            WalkState underground{.eye = {0, -.5f, 0}};
            collision_test::expectError([&] { settleWalk(underground, settings, {0, 1, 0}, floor_only); }, "collision.walk_blocked");
        }
    }
    auto parse(std::initializer_list<const char*> args) {
        return lfs::core::args::parse_args(int(args.size()), args.begin());
    }
    TEST(VoxelizeCli, ParsesControlsAndRejectsDeferredOrInvalidOptions) {
        const auto source = PROJECT_ROOT_PATH "/tests/test_collision.cpp";
        auto result = parse({"lfs", "voxelize", source, "out.voxel.json", "--auto", "--filter", "none", "--max-gaussian-area", "0"});
        ASSERT_TRUE(result) << result.error();
        const auto& mode = std::get<lfs::core::args::VoxelizeMode>(*result);
        EXPECT_TRUE(mode.settings.auto_resolution);
        EXPECT_FALSE(mode.settings.cleanup);
        EXPECT_FALSE(parse({"lfs", "voxelize", source, "out.voxel.json", "--filter", "none", "--max-gaussian-area", "1"}));
        EXPECT_FALSE(parse({"lfs", "voxelize", source, "out.voxel.json", "--filter", "connected"}));
        EXPECT_FALSE(parse({"lfs", "voxelize", source, "out.voxel.json", "--voxel-size", "nan"}));
        EXPECT_FALSE(parse({"lfs", "voxelize", source, "out.voxel.json", "--auto", "--voxel-size", ".01"}));
        EXPECT_FALSE(parse({"lfs", "voxelize", source, "out.bin"}));
        const auto mesh = parse({"lfs", "voxelize", source, "out.OBJ"});
        ASSERT_TRUE(mesh) << mesh.error();
        EXPECT_FLOAT_EQ(std::get<lfs::core::args::VoxelizeMode>(*mesh).settings.voxel_size, .05f);
        EXPECT_FALSE(parse({"lfs", "voxelize", source, "out.obj", "--reject-white"}));
        EXPECT_FALSE(std::get<lfs::core::args::VoxelizeMode>(*mesh).low_poly);
        const auto low_poly = parse({"lfs", "voxelize", source, "out.obj", "--low-poly", "--tolerance", "1.5", "--min-piece", ".2", "--target-triangles", "5000", "--allow-thin-loss"});
        ASSERT_TRUE(low_poly) << low_poly.error();
        EXPECT_EQ(std::get<lfs::core::args::VoxelizeMode>(*low_poly).low_poly, (CollisionMeshSettings{1.5f, false, .2f, 5000}));
        EXPECT_EQ(std::get<lfs::core::args::VoxelizeMode>(*parse({"lfs", "voxelize", source, "out.obj", "--low-poly"})).low_poly, CollisionMeshSettings{});
        EXPECT_FALSE(parse({"lfs", "voxelize", source, "out.voxel.json", "--low-poly"}));
        EXPECT_FALSE(parse({"lfs", "voxelize", source, "out.obj", "--tolerance", "1"}));
        EXPECT_FALSE(parse({"lfs", "voxelize", source, "out.obj", "--low-poly", "--tolerance", "-1"}));
    }
    namespace fs = lfs::core::native_fs;
    using namespace lfs::test::licht;
    struct CollisionExportTest : testing::Test {
        TemporaryDirectory temporary{"voxel_test"};
        const fs::path& directory = temporary.path;
        fs::path path = directory / "scene.voxel.json", binary = directory / "scene.voxel.bin";
        static std::string read(const fs::path& p) {
            const auto bytes = read_file_bytes(fs::native_path(p));
            return bytes.empty() ? std::string{} : std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        }
        static void write(const fs::path& p, std::string_view text) { write_file_bytes(fs::native_path(p), std::as_bytes(std::span(text))); }
        static CollisionVolume volume(glm::ivec3 dims = {5, 3, 2}) {
            return *collision_test::box({2, 4, 6}, dims, .25f);
        }
        // Independent little-endian v1.1 decoder, with bounds checks on both pointer spaces.
        std::vector<bool> decode() {
            const auto j = nlohmann::json::parse(read(path));
            EXPECT_EQ(j.at("version"), "1.1");
            EXPECT_EQ(j.at("leafSize"), 4);
            const auto bytes = read(binary);
            const size_t nodes = j.at("nodeCount"), leaves = j.at("leafDataCount");
            EXPECT_EQ(bytes.size(), 4 * (nodes + leaves));
            EXPECT_EQ(leaves, 2 * j.at("numMixedLeaves").get<size_t>());
            auto word = [&](size_t i) {
                if (i >= bytes.size() / 4)
                    throw std::runtime_error("Decoder pointer exceeds binary");
                uint32_t value = 0;
                for (int b = 0; b < 4; ++b)
                    value |= uint32_t(uint8_t(bytes[4 * i + b])) << (8 * b);
                return value;
            };
            const int edge = 4 << j.at("treeDepth").get<int>();
            std::vector<bool> result(size_t(edge) * edge * edge);
            auto visit = [&](auto&& self, size_t index, glm::ivec3 origin, int size) -> void {
                if (index >= nodes || size < 4)
                    throw std::runtime_error("Decoder node exceeds topology bounds");
                const auto value = word(index), mask = value >> 24, pointer = value & 0xffffff;
                if (value == 0xff000000 || size == 4) {
                    if (value != 0xff000000 && size_t(pointer) * 2 + 1 >= leaves)
                        throw std::runtime_error("Decoder leaf exceeds leafDataCount");
                    for (const auto p : cells(glm::ivec3(size))) {
                        const auto cell = origin + p;
                        const int bit = p.x + 4 * p.y + 16 * p.z;
                        result[cell.x + edge * (cell.y + edge * cell.z)] = value == 0xff000000 ||
                                                                           ((word(nodes + 2 * pointer + bit / 32) >> (bit % 32)) & 1);
                    }
                } else {
                    size_t child_index = pointer;
                    for (const auto p : cells(glm::ivec3(2)))
                        if (mask & (1u << (p.x + 2 * p.y + 4 * p.z)))
                            self(self, child_index++, origin + p * (size / 2), size / 2);
                }
            };
            if (nodes)
                visit(visit, 0, {}, edge);
            return result;
        }
    };
    TEST(CollisionExportLimits, MixedLeafBoundary) {
        EXPECT_EQ(lfs::core::cuda::collisionOutputBytes(64'000'000), 64'000'000 * sizeof(lfs::core::cuda::CollisionBrick));
        for (const auto count : {size_t(64'000'000), SIZE_MAX})
            EXPECT_THROW(lfs::core::cuda::collisionOutputBytes(count, 1), lfs::Exception);
        EXPECT_NO_THROW(lfs::io::checkCollisionExportMixedBlocks(14'680'064));
        for (uint64_t count : {uint64_t(14'680'065), UINT64_MAX})
            collision_test::expectError([&] { lfs::io::checkCollisionExportMixedBlocks(count); }, "collision.output_limit");
    }
    TEST_F(CollisionExportTest, EverySignedPermutationPreservesCellsAndLogicalBlockBounds) {
        for (const auto [dims, kind] : {std::tuple{glm::ivec3(4), 0}, {glm::ivec3(4), 1}, {glm::ivec3(4), 2}, {glm::ivec3(8), 1}, {glm::ivec3(24, 16, 12), 1}, {glm::ivec3(21, 13, 9), 1}, {glm::ivec3(5, 3, 2), 2}}) {
            auto v = volume(dims);
            const auto padded = ((dims + 3) / 4) * 4;
            if (kind == 0) {
                v.words = {0};
                v.occupied_count = 0;
            } else if (kind == 2) {
                const auto q = (dims - 1) % 4;
                const uint64_t bit = uint64_t(1) << (q.x + 4 * q.y + 16 * q.z);
                // A minimum native brick, or an interior with only its +X child populated.
                v.words = dims.x == 4 ? std::vector<uint32_t>{CollisionVolume::brick_tag | 1, uint32_t(bit), uint32_t(bit >> 32)} : std::vector<uint32_t>{3, 0, CollisionVolume::brick_tag | 9, 0, 0, 0, 0, 0, 0, uint32_t(bit), uint32_t(bit >> 32)};
                v.occupied_count = 1;
            }
            auto occupied = [&](glm::ivec3 p) {
                return glm::all(glm::greaterThanEqual(p, glm::ivec3(0))) && glm::all(glm::lessThan(p, dims)) &&
                       (kind == 1 || (kind == 2 && p == dims - 1));
            };
            v.validate();
            std::array axes{0, 1, 2};
            do {
                for (int signs = 0; signs < 8; ++signs) {
                    SCOPED_TRACE(::testing::Message() << dims.x << ":" << axes[0] << axes[1] << axes[2] << ":" << signs);
                    glm::mat4 world(0);
                    world[3] = {3, 4, 5, 1};
                    for (int s = 0; s < 3; ++s)
                        world[s][axes[s]] = 2.f * ((signs & (1 << s)) ? -1 : 1) * (axes[s] < 2 ? -1 : 1);
                    lfs::io::exportCollision(v, path, world);
                    if (dims == glm::ivec3(4) && axes == std::array{0, 1, 2} && signs == 0) {
                        const std::array<std::string, 3> expected{"", std::string("\1\0\0\1\0\0\0\xff", 8),
                                                                  std::string("\1\0\0\1\0\0\0\0\0\0\0\0\0\0\0\x80", 16)};
                        EXPECT_EQ(read(binary), expected[kind]);
                    }
                    const auto decoded = decode();
                    const int edge = std::max(8, v.edge);
                    ASSERT_EQ(decoded.size(), size_t(edge) * edge * edge);
                    for (const auto p : cells(glm::ivec3(edge))) {
                        glm::ivec3 source;
                        for (int s = 0; s < 3; ++s)
                            source[s] = signs & (1 << s) ? padded[s] - 1 - p[axes[s]] : p[axes[s]];
                        ASSERT_EQ(decoded[p.x + edge * (p.y + edge * p.z)], occupied(source));
                    }
                    auto bounds = [&](glm::ivec3 size) {
                        const auto a = glm::vec3(world * glm::vec4(v.origin, 1)) * glm::vec3(-1, -1, 1);
                        const auto corner = v.origin + v.settings.voxel_size * glm::vec3(size);
                        const auto b = glm::vec3(world * glm::vec4(corner, 1)) * glm::vec3(-1, -1, 1);
                        const auto lo = glm::min(a, b), hi = glm::max(a, b);
                        return nlohmann::json{{"min", {lo.x, lo.y, lo.z}}, {"max", {hi.x, hi.y, hi.z}}};
                    };
                    const auto j = nlohmann::json::parse(read(path));
                    EXPECT_EQ(j["gridBounds"], bounds(padded));
                    EXPECT_EQ(j["sceneBounds"], bounds(dims));
                    EXPECT_EQ(j["voxelResolution"], .5);
                }
            } while (std::next_permutation(axes.begin(), axes.end()));
        }
    }
    TEST_F(CollisionExportTest, InvalidTransformAndPairInstallFailuresPreserveDestinations) {
        for (bool previous : {false, true}) {
            if (previous) {
                write(path, "old-json");
                write(binary, "old-bin");
            }
            auto preserved = [&] {
                EXPECT_EQ(fs::exists(path), previous);
                EXPECT_EQ(fs::exists(binary), previous);
                if (previous) {
                    EXPECT_EQ(read(path), "old-json");
                    EXPECT_EQ(read(binary), "old-bin");
                }
                EXPECT_EQ(std::distance(fs::directory_iterator(directory), std::filesystem::directory_iterator{}), previous ? 2 : 0);
            };
            for (const auto [column, row, value] : {std::tuple{0, 0, 2.f}, {0, 1, .2f}, {0, 3, .1f}, {3, 0, INFINITY}}) {
                glm::mat4 transform(1);
                transform[column][row] = value;
                EXPECT_THROW(lfs::io::exportCollision(volume(), path, transform), lfs::Exception);
                preserved();
            }
            for (bool cancel : {false, true}) {
                auto inject = [&](float p, const std::string&) {
                    if (p != .95f)
                        return true;
                    if (cancel)
                        return false;
                    for (const auto& entry : fs::directory_iterator(directory))
                        if (entry.path() != path && read(entry.path()).starts_with('{'))
                            fs::remove(entry.path());
                    return true;
                };
                if (cancel)
                    EXPECT_THROW(lfs::io::exportCollision(volume(), path, glm::mat4(1), {}, inject), lfs::core::OperationCancelled);
                else
                    collision_test::expectError([&] { lfs::io::exportCollision(volume(), path, glm::mat4(1), {}, inject); }, "collision.export_publish");
                preserved();
            }
        }
    }
    struct ObjMesh {
        std::vector<glm::dvec3> vertices, normals;
        std::vector<std::array<size_t, 4>> quads;
        std::vector<size_t> quad_normals;
        explicit ObjMesh(const std::string& text) {
            std::istringstream input(text);
            for (std::string line; std::getline(input, line);) {
                std::istringstream fields(line);
                std::string kind;
                fields >> kind;
                if (kind == "v" || kind == "vn") {
                    auto& p = (kind == "v" ? vertices : normals).emplace_back();
                    fields >> p.x >> p.y >> p.z;
                } else if (kind == "f") {
                    quad_normals.push_back(0);
                    for (auto& index : quads.emplace_back()) {
                        char slash = 0, second_slash = 0;
                        size_t normal = 0;
                        fields >> index >> slash >> second_slash >> normal;
                        if (slash != '/' || second_slash != '/')
                            throw std::runtime_error("Malformed OBJ line: " + line);
                        if (!index || index > vertices.size() || !normal || normal > normals.size())
                            throw std::runtime_error("OBJ index out of range");
                        if (quad_normals.back() && quad_normals.back() != normal)
                            throw std::runtime_error("OBJ face is not flat: " + line);
                        quad_normals.back() = normal;
                        --index;
                    }
                    --quad_normals.back();
                } else {
                    continue;
                }
                if (!fields)
                    throw std::runtime_error("Malformed OBJ line: " + line);
            }
        }
        // Enclosed volume by the divergence theorem; negative if the faces point inward.
        double volume() const {
            double sum = 0;
            const auto o = vertices.at(0);
            for (const auto& q : quads)
                for (int k = 1; k < 3; ++k)
                    sum += glm::dot(vertices[q[0]] - o, glm::cross(vertices[q[k]] - o, vertices[q[k + 1]] - o)) / 6;
            return sum;
        }
    };
    // A sparse octree built from a dense predicate, with solid nodes that may overhang the grid.
    CollisionVolume octree(glm::ivec3 dims, const std::function<bool(glm::ivec3)>& filled) {
        CollisionVolume v{.settings = {.voxel_size = .25f}, .origin = {2, 4, 6}, .dimensions = dims, .edge = 4, .words = {0}};
        while (v.edge < std::max({dims.x, dims.y, dims.z}))
            v.edge *= 2;
        auto build = [&](auto&& self, uint32_t index, glm::ivec3 lo, int size) -> void {
            bool any = false, all = true;
            for (const auto p : collision_test::cells(glm::ivec3(size)))
                if (glm::all(glm::lessThan(lo + p, dims)))
                    (filled(lo + p) ? any : all) = filled(lo + p);
            if (!any || all) {
                v.words[index] = any;
                return;
            }
            const auto base = uint32_t(v.words.size());
            if (size == 4) {
                uint64_t mask = 0;
                for (int b = 0; b < 64; ++b) {
                    const auto p = lo + glm::ivec3(b & 3, (b >> 2) & 3, b >> 4);
                    if (glm::all(glm::lessThan(p, dims)) && filled(p))
                        mask |= uint64_t(1) << b;
                }
                v.words[index] = CollisionVolume::brick_tag | base;
                v.words.insert(v.words.end(), {uint32_t(mask), uint32_t(mask >> 32)});
                return;
            }
            v.words[index] = base + 2;
            v.words.resize(base + 8);
            for (int c = 0; c < 8; ++c)
                self(self, base + c, lo + glm::ivec3(c & 1, (c >> 1) & 1, c >> 2) * (size / 2), size / 2);
        };
        build(build, 0, {}, v.edge);
        for (const auto p : collision_test::cells(dims))
            v.occupied_count += filled(p);
        v.validate();
        return v;
    }
    TEST_F(CollisionExportTest, ObjCoversEveryExposedFaceOnceForAnyAffineTransform) {
        std::mt19937 random(7);
        std::vector<bool> noise(21 * 13 * 9);
        for (size_t i = 0; i < noise.size(); ++i)
            noise[i] = random() % 2;
        const std::vector<CollisionVolume> volumes{
            volume(),
            volume({21, 13, 9}),
            octree({21, 13, 9}, [&](glm::ivec3 p) { return bool(noise[p.x + 21 * (p.y + 13 * p.z)]); }),
            // A thick hollow shell keeps large solid nodes next to a cavity.
            octree({37, 32, 33}, [](glm::ivec3 p) { return glm::any(glm::lessThan(p, glm::ivec3(8))) || glm::any(glm::greaterThan(p, glm::ivec3(20))); }),
        };
        glm::mat4 mirrored = glm::translate(glm::mat4(1), {-3, 2, 1});
        mirrored = glm::scale(mirrored, {-2, 1, 1});
        auto sheared = glm::rotate(glm::translate(glm::mat4(1), {3, 4, 5}), .7f, glm::normalize(glm::vec3(1, 2, 3)));
        sheared = glm::scale(sheared, {1, 2, .5f});
        sheared[1] += .3f * sheared[0];
        const auto distant = glm::translate(glm::mat4(1), {500000, 0, -4500000});
        path = directory / "scene.obj";
        for (const auto& v : volumes)
            for (const auto& world : {glm::mat4(1), mirrored, sheared, distant}) {
                SCOPED_TRACE(::testing::Message() << v.dimensions.x << " " << v.occupied_count << " " << world[3].x);
                lfs::io::exportCollision(v, path, world);
                const ObjMesh mesh(read(path));
                const auto inverse = glm::inverse(glm::dmat4(world));
                std::set<std::array<int, 5>> covered; // Axis, side and the empty cell's position.
                size_t repeated = 0;
                EXPECT_EQ(mesh.normals.size(), 6);
                for (size_t i = 0; i < mesh.quads.size(); ++i) {
                    const auto& quad = mesh.quads[i];
                    const auto& origin = mesh.vertices[quad[0]];
                    const auto facing = glm::normalize(glm::cross(mesh.vertices[quad[1]] - origin, mesh.vertices[quad[3]] - origin));
                    ASSERT_LT(glm::length(mesh.normals[mesh.quad_normals[i]] - facing), .02);
                    std::array<glm::ivec3, 4> corner;
                    for (int k = 0; k < 4; ++k) {
                        const auto local = (glm::dvec3(inverse * glm::dvec4(mesh.vertices[quad[k]], 1)) - glm::dvec3(v.origin)) / double(v.settings.voxel_size);
                        corner[k] = glm::ivec3(glm::round(local));
                        ASSERT_LT(glm::length(local - glm::dvec3(corner[k])), .02);
                    }
                    const auto a = corner[1] - corner[0], b = corner[3] - corner[0];
                    ASSERT_EQ(corner[2], corner[0] + a + b);
                    auto normal = glm::cross(glm::dvec3(a), glm::dvec3(b));
                    if (glm::determinant(glm::dmat3(world)) < 0)
                        normal = -normal; // Mirroring reverses the winding seen from the grid.
                    int axis = 0;
                    while (axis < 2 && normal[axis] == 0)
                        ++axis;
                    ASSERT_NE(normal[axis], 0);
                    const int side = normal[axis] > 0 ? 1 : -1;
                    auto lo = glm::min(corner[0], corner[2]), hi = glm::max(corner[0], corner[2]);
                    hi[axis] = lo[axis] + 1;
                    for (const auto p : cells(hi - lo)) {
                        auto outside = lo + p;
                        outside[axis] -= side < 0;
                        auto inside = outside;
                        inside[axis] -= side;
                        ASSERT_TRUE(v.occupied(inside) && !v.occupied(outside));
                        repeated += !covered.insert({axis, side, outside.x, outside.y, outside.z}).second;
                    }
                }
                size_t exposed = 0;
                for (const auto p : cells(v.dimensions))
                    for (int side = 0; side < 6; ++side) {
                        auto next = p;
                        next[side / 2] += side % 2 ? 1 : -1;
                        exposed += v.occupied(p) && !v.occupied(next);
                    }
                EXPECT_EQ(covered.size(), exposed);
                EXPECT_EQ(repeated, 0);
                const double expected = double(v.occupied_count) * std::pow(double(v.settings.voxel_size), 3) * std::abs(glm::determinant(glm::dmat3(world)));
                EXPECT_NEAR(mesh.volume(), expected, expected * 1e-3);
            }
        lfs::io::exportCollision(volume(), path);
        const ObjMesh box(read(path));
        EXPECT_EQ(box.quads.size(), 6);
        EXPECT_EQ(box.vertices.size(), 8);
        EXPECT_EQ(box.vertices.front(), glm::dvec3(2, 4, 6));
        EXPECT_EQ(box.normals.front(), glm::dvec3(-1, 0, 0));
    }
    TEST_F(CollisionExportTest, ObjFailuresPreserveTheDestinationAndNeighbors) {
        path = directory / "scene.OBJ";
        binary = directory / "scene.bin";
        write(path, "old-obj");
        write(binary, "unrelated");
        auto preserved = [&] {
            EXPECT_EQ(read(path), "old-obj");
            EXPECT_EQ(read(binary), "unrelated");
            EXPECT_EQ(std::distance(fs::directory_iterator(directory), std::filesystem::directory_iterator{}), 2);
        };
        EXPECT_EQ(lfs::io::collisionOutputFiles(path), std::vector{path});
        EXPECT_EQ(lfs::io::collisionOutputFiles(directory / "a.voxel.json").size(), 2);
        for (const auto [column, row, value] : {std::tuple{0, 0, 0.f}, {0, 3, .1f}, {3, 0, INFINITY}}) {
            glm::mat4 transform(1);
            transform[column][row] = value;
            collision_test::expectError([&] { lfs::io::exportCollision(volume(), path, transform); }, "collision.source_transform_invalid");
            preserved();
        }
        auto empty = volume();
        empty.words = {0};
        empty.occupied_count = 0;
        collision_test::expectError([&] { lfs::io::exportCollision(empty, path); }, "collision.empty");
        preserved();
        for (const float limit : {.3f, .7f, .9f}) {
            EXPECT_THROW(lfs::io::exportCollision(volume(), path, glm::mat4(1), {}, [&](float p, const std::string&) { return p < limit; }), OperationCancelled);
            preserved();
        }
        lfs::io::exportCollision(volume(), path);
        EXPECT_EQ(ObjMesh(read(path)).quads.size(), 6);
        EXPECT_EQ(read(binary), "unrelated");
    }
    // Crossings of a ray along +x, slightly off the cell centers so that it misses every edge:
    // 1 inside a closed, outward-facing mesh and 0 outside.
    std::vector<int> centerWindings(const CollisionVolume& v, const lfs::io::CollisionMesh& mesh) {
        const auto dims = v.dimensions;
        std::vector<int> winding(size_t(dims.x) * dims.y * dims.z);
        const glm::dvec2 offset(1e-7, 1.7e-7);
        for (const auto& t : mesh.triangles) {
            const glm::dvec3 a(mesh.vertices[t[0]]), b(mesh.vertices[t[1]]), c(mesh.vertices[t[2]]);
            const auto lo = glm::min(a, glm::min(b, c)), hi = glm::max(a, glm::max(b, c));
            const auto normal = glm::cross(b - a, c - a);
            if (normal.x == 0)
                continue;
            for (int z = std::max(0, int(lo.z) / 2 - 1); z < std::min<int>(dims.z, int(hi.z) / 2 + 1); ++z)
                for (int y = std::max(0, int(lo.y) / 2 - 1); y < std::min<int>(dims.y, int(hi.y) / 2 + 1); ++y) {
                    const glm::dvec2 p(2 * y + 1 + offset.x, 2 * z + 1 + offset.y);
                    const auto side = [&](const glm::dvec3& u, const glm::dvec3& w) { return ((w.y - u.y) * (p.y - u.z) - (w.z - u.z) * (p.x - u.y)) * normal.x > 0; };
                    if (!side(a, b) || !side(b, c) || !side(c, a))
                        continue;
                    const double x = a.x - (normal.y * (p.x - a.y) + normal.z * (p.y - a.z)) / normal.x;
                    for (int i = 0; i < dims.x && 2 * i + 1 < x; ++i)
                        winding[i + size_t(dims.x) * (y + size_t(dims.y) * z)] += normal.x > 0 ? 1 : -1;
                }
        }
        return winding;
    }
    void expectClosed(const lfs::io::CollisionMesh& mesh) {
        std::set<std::pair<uint32_t, uint32_t>> edges;
        size_t repeated = 0;
        for (const auto& t : mesh.triangles) {
            const auto a = mesh.vertices.at(t[0]);
            EXPECT_NE(glm::cross(glm::dvec3(mesh.vertices.at(t[1]) - a), glm::dvec3(mesh.vertices.at(t[2]) - a)), glm::dvec3(0));
            for (int i = 0; i < 3; ++i)
                repeated += !edges.insert({t[i], t[(i + 1) % 3]}).second;
        }
        EXPECT_EQ(repeated, 0) << "An edge has more than two faces";
        EXPECT_TRUE(std::ranges::all_of(edges, [&](const auto& edge) { return edges.contains({edge.second, edge.first}); })) << "The mesh has an open edge";
    }
    // Noise, diagonal contacts, one-cell walls and gaps, cavities, and cells on every side of the grid.
    std::vector<CollisionVolume> lowPolyVolumes() {
        std::mt19937 random(11);
        std::vector<bool> noise(21 * 13 * 9);
        for (size_t i = 0; i < noise.size(); ++i)
            noise[i] = random() % 2;
        return {
            octree({5, 6, 7}, [](glm::ivec3) { return true; }),
            octree({21, 13, 9}, [&](glm::ivec3 p) { return bool(noise[p.x + 21 * (p.y + 13 * p.z)]); }),
            octree({8, 8, 8}, [](glm::ivec3 p) { return (p.x + p.y + p.z) % 2 == 0; }),
            octree({90, 70, 20}, [](glm::ivec3 p) { return p.z == p.x / 9 || p.z == p.x / 9 + 2 || (p.y == 35 && p.z > 3) || p.x == 64; }),
            octree({37, 32, 33}, [](glm::ivec3 p) { return glm::any(glm::lessThan(p, glm::ivec3(8))) || glm::any(glm::greaterThan(p, glm::ivec3(20))); }),
            octree({140, 40, 40}, [](glm::ivec3 p) { return glm::length(glm::vec3(p) - glm::vec3(66, 20, 20)) < 18 || p.y < 2 || (p.x + 3 * p.z) % 47 == 0; }),
        };
    }
    TEST(CollisionMesh, StaysClosedAndKeepsEveryCellOnItsSide) {
        size_t index = 0;
        for (const auto& v : lowPolyVolumes()) {
            size_t exact = 0;
            for (const float tolerance : {0.f, .5f, 100.f}) {
                SCOPED_TRACE(::testing::Message() << index << " " << tolerance);
                const auto mesh = lfs::io::buildCollisionMesh(v, {.tolerance = tolerance});
                expectClosed(mesh);
                const auto winding = centerWindings(v, mesh);
                size_t wrong = 0;
                for (const auto p : cells(v.dimensions))
                    wrong += winding[p.x + size_t(v.dimensions.x) * (p.y + size_t(v.dimensions.y) * p.z)] != int(v.occupied(p));
                EXPECT_EQ(wrong, 0);
                if (tolerance == 0)
                    exact = mesh.triangles.size();
                EXPECT_LE(mesh.triangles.size(), exact);
            }
            // Without the guard the mesh is smaller and still closed.
            const auto loose = lfs::io::buildCollisionMesh(v, {.tolerance = 1, .keep_cells = false});
            expectClosed(loose);
            ++index;
        }
    }
    TEST(CollisionMesh, IsTheSameOnEveryRun) {
        const auto v = lowPolyVolumes().back();
        const auto first = lfs::io::buildCollisionMesh(v, {}), second = lfs::io::buildCollisionMesh(v, {});
        EXPECT_EQ(first.vertices, second.vertices);
        EXPECT_EQ(first.triangles, second.triangles);
        // Spans chunks and exceeds the single-pass threshold (100k triangles) to exercise parallel group passes.
        const auto multi_group = octree({72, 48, 8}, [](glm::ivec3 p) { return (p.x + p.y + p.z) % 2 == 0; });
        const auto a = lfs::io::buildCollisionMesh(multi_group, {}), b = lfs::io::buildCollisionMesh(multi_group, {});
        EXPECT_GT(a.triangles.size(), 100000u);
        EXPECT_EQ(a.vertices, b.vertices);
        EXPECT_EQ(a.triangles, b.triangles);
        expectClosed(a);
    }
    TEST(CollisionMesh, PieceAndTriangleLimits) {
        // A 20-cell slab, a 3-cell cube and a single cell; cells are .25 units wide.
        const auto v = octree({40, 24, 8}, [](glm::ivec3 p) {
            return (p.x < 20 && p.y < 20 && p.z < 2) || (glm::all(glm::greaterThanEqual(p, glm::ivec3(30, 4, 2))) && glm::all(glm::lessThan(p, glm::ivec3(33, 7, 5)))) || p == glm::ivec3(36, 20, 6);
        });
        const auto inside = [&](const lfs::io::CollisionMeshSettings& settings) {
            const auto winding = centerWindings(v, lfs::io::buildCollisionMesh(v, settings));
            return std::ranges::count(winding, 1);
        };
        EXPECT_EQ(inside({}), 800 + 27 + 1);
        EXPECT_EQ(inside({.min_piece = .5f}), 800 + 27);
        EXPECT_EQ(inside({.min_piece = .75f}), 800 + 27); // Exactly as long as the limit: kept.
        EXPECT_EQ(inside({.min_piece = 1}), 800);
        collision_test::expectError([&] { lfs::io::buildCollisionMesh(v, {.min_piece = 6}); }, "collision.pieces_empty");
        const auto ball = octree({40, 40, 40}, [](glm::ivec3 p) { return glm::length(glm::vec3(p) - 19.5f) < 18; });
        EXPECT_GT(lfs::io::buildCollisionMesh(ball, {}).triangles.size(), 100);
        const auto limited = lfs::io::buildCollisionMesh(ball, {.target_triangles = 100});
        EXPECT_LE(limited.triangles.size(), 100);
        expectClosed(limited);
        for (const auto settings : {CollisionMeshSettings{.tolerance = -1}, {.tolerance = NAN}, {.min_piece = -1}, {.min_piece = INFINITY}, {.target_triangles = UINT64_MAX}})
            collision_test::expectError([&] { lfs::io::buildCollisionMesh(v, settings); }, "collision.mesh_settings_invalid");
    }
    TEST(CollisionMesh, RejectsAHugeSolidBeforeListingItsBlocks) {
        CollisionVolume v;
        v.edge = 1 << 21;
        v.dimensions = glm::ivec3(v.edge);
        v.words = {1};
        v.occupied_count = uint64_t(1) << 63;
        collision_test::expectError([&] { lfs::io::buildCollisionMesh(v, {}); }, "collision.output_limit");
    }
    TEST_F(CollisionExportTest, LowPolyObjFacesOutwardForAnyAffineTransform) {
        path = directory / "low.obj";
        glm::mat4 mirrored = glm::scale(glm::translate(glm::mat4(1), {-3, 2, 1}), {-2, 1, 1});
        auto sheared = glm::rotate(glm::translate(glm::mat4(1), {3, 4, 5}), .7f, glm::normalize(glm::vec3(1, 2, 3)));
        sheared = glm::scale(sheared, {1, 2, .5f});
        sheared[1] += .3f * sheared[0];
        const auto v = volume({21, 13, 9});
        const auto mesh = lfs::io::buildCollisionMesh(v, {});
        for (const auto& world : {glm::mat4(1), mirrored, sheared}) {
            lfs::io::exportCollision(v, path, world, {}, {}, CollisionMeshSettings{});
            std::istringstream lines(read(path));
            std::vector<glm::dvec3> vertices;
            double volume = 0;
            size_t faces = 0;
            for (std::string line; std::getline(lines, line);) {
                std::istringstream fields(line);
                std::string kind;
                fields >> kind;
                if (kind == "v") {
                    auto& p = vertices.emplace_back();
                    fields >> p.x >> p.y >> p.z;
                } else if (kind == "f") {
                    std::array<size_t, 3> t{};
                    fields >> t[0] >> t[1] >> t[2];
                    volume += glm::dot(vertices.at(t[0] - 1), glm::cross(vertices.at(t[1] - 1), vertices.at(t[2] - 1))) / 6;
                    ++faces;
                }
                ASSERT_TRUE(fields);
            }
            EXPECT_EQ(vertices.size(), mesh.vertices.size());
            EXPECT_EQ(faces, mesh.triangles.size());
            const auto expected = glm::dvec3(glm::dmat4(world) * glm::dvec4(lfs::io::collisionMeshPosition(v, mesh.vertices[0]), 1));
            EXPECT_LT(glm::length(vertices.at(0) - expected), 1e-6);
            // Cut corners make the mesh slightly smaller than the voxels.
            const double cells = double(v.occupied_count) * std::pow(double(v.settings.voxel_size), 3) * std::abs(glm::determinant(glm::dmat3(world)));
            EXPECT_GT(volume, .85 * cells);
            EXPECT_LE(volume, 1.0001 * cells);
        }
    }
    TEST_F(CollisionExportTest, LowPolyFailuresPreserveTheDestination) {
        path = directory / "scene.obj";
        write(path, "old-obj");
        const auto pair = directory / "scene.voxel.json";
        collision_test::expectError([&] { lfs::io::exportCollision(volume(), pair, glm::mat4(1), {}, {}, CollisionMeshSettings{}); }, "collision.low_poly_obj");
        EXPECT_FALSE(fs::exists(pair));
        const auto v = lowPolyVolumes().back();
        for (const float limit : {0.f, .3f, .6f, .95f}) {
            EXPECT_THROW(lfs::io::exportCollision(v, path, glm::mat4(1), {}, [&](float p, const std::string&) { return p < limit; }, CollisionMeshSettings{}), OperationCancelled);
            EXPECT_EQ(read(path), "old-obj");
        }
        std::stop_source stop;
        stop.request_stop();
        EXPECT_THROW(lfs::io::buildCollisionMesh(v, {}, stop.get_token()), OperationCancelled);
        EXPECT_EQ(std::distance(fs::directory_iterator(directory), std::filesystem::directory_iterator{}), 1);
    }
    TEST_F(CollisionExportTest, DatasetSourceCarriesLocaleKey) {
        const auto dataset = directory / "transforms.json";
        write(dataset, "{}");
        collision_test::expectError([&] { lfs::io::loadCollisionSource(dataset); }, "collision.source_unsupported");
    }
    TEST_F(CollisionGpu, PointCloudSourceCarriesLocaleKey) {
        TemporaryDirectory temporary{"collision_source"};
        const auto points = temporary.path / "points.ply";
        CollisionExportTest::write(points, "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n");
        collision_test::expectError([&] { lfs::io::loadCollisionSource(points); }, "collision.source_unsupported");
    }
    TEST_F(CollisionExportTest, SourceProtectionLongNamesAndBlockedPaths) {
        path = directory / (std::string(240, 'a') + ".voxel.json");
        lfs::io::exportCollision(volume(), path);
        lfs::io::exportCollision(volume(), path);
        const auto blocked = directory / "file";
        write(blocked, "source-preserved");
        collision_test::expectError([&] { lfs::io::loadCollisionSource(directory / "missing.ply"); }, "collision.source_load_failed");
        EXPECT_EQ(lfs::app::run_voxelizer({.input_path = blocked, .output_path = blocked, .overwrite = true}), 1);
        try {
            lfs::io::exportCollision(volume(), blocked / "out.voxel.json");
            FAIL();
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find("file"), std::string::npos);
        }
        EXPECT_EQ(read(blocked), "source-preserved");
    }
} // namespace
