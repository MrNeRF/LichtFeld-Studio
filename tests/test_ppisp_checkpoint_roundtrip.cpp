/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/bilateral_grid.hpp"
#include "components/ppisp.hpp"
#include "core/tensor.hpp"
#include "licht_test_support.hpp"
#include "tensor_hardening_test_utils.hpp"
#include "training/checkpoint.hpp"
#include "training/components/ppisp_controller_pool.hpp"
#include "training/strategies/strategy_factory.hpp"

#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::training::PPISP;
    using lfs::training::PPISPConfig;

    Tensor make_input(float base) {
        std::vector<float> values(3 * 4 * 4);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = base + 0.01f * static_cast<float>(i);
        }
        return Tensor::from_vector(values, {3, 4, 4}, Device::CUDA);
    }

    Tensor make_grad(float value) {
        std::vector<float> values(3 * 4 * 4, value);
        return Tensor::from_vector(values, {3, 4, 4}, Device::CUDA);
    }

    void register_test_frames(PPISP& ppisp) {
        ppisp.register_frame(101, 20);
        ppisp.register_frame(102, 20);
        ppisp.register_frame(201, 30);
        ppisp.finalize();
    }

    void update_ppisp(PPISP& ppisp, int camera_id, int uid, float input_base, float grad_value, int steps) {
        for (int i = 0; i < steps; ++i) {
            const auto input = make_input(input_base + static_cast<float>(i) * 0.05f);
            const auto grad = make_grad(grad_value + static_cast<float>(i) * 0.01f);
            (void)ppisp.apply(input, camera_id, uid);
            (void)ppisp.backward(input, grad, camera_id, uid);
            ppisp.optimizer_step();
            ppisp.zero_grad();
            ppisp.scheduler_step();
        }
    }

    void train_nontrivial_state(PPISP& ppisp) {
        update_ppisp(ppisp, 20, 101, 0.10f, 0.03f, 2);
        update_ppisp(ppisp, 20, 102, 0.20f, 0.05f, 2);
        update_ppisp(ppisp, 30, 201, 0.30f, 0.07f, 2);
    }

    float expect_loss_contract(PPISP& ppisp) {
        const auto loss = ppisp.reg_loss_gpu();
        EXPECT_TRUE(loss.is_valid());
        EXPECT_EQ(loss.device(), Device::CUDA);
        EXPECT_EQ(loss.ndim(), 1u);
        EXPECT_EQ(loss.numel(), 1u);
        return loss.cpu().item<float>();
    }

    class PPISPCheckpointRoundtripTest : public tensor_hardening::CudaTest {};

    TEST_F(PPISPCheckpointRoundtripTest, AppearanceOnlyLoadPreservesAllStrategiesAndOptionalComponents) {
        using namespace lfs::training;
        for (const std::string strategy_name : {"mcmc", "mrnf", "igs+"}) {
            for (const bool with_grid : {false, true}) {
                for (const bool with_controller : {false, true}) {
                    SCOPED_TRACE(strategy_name + " grid=" + std::to_string(with_grid) + " controller=" + std::to_string(with_controller));
                    auto model = lfs::test::licht::make_splat(8);
                    for (auto* tensor : {&model->means(), &model->sh0(), &model->scaling_raw(),
                                         &model->rotation_raw(), &model->opacity_raw()}) {
                        *tensor = tensor->cuda();
                    }
                    auto strategy = StrategyFactory::instance().create(strategy_name, *model);
                    ASSERT_TRUE(strategy);
                    lfs::core::param::TrainingParameters params;
                    params.optimization = strategy_name == "mcmc"   ? lfs::core::param::OptimizationParameters::mcmc_defaults()
                                          : strategy_name == "mrnf" ? lfs::core::param::OptimizationParameters::mrnf_defaults()
                                                                    : lfs::core::param::OptimizationParameters::igs_plus_defaults();
                    params.optimization.iterations = 100;
                    params.optimization.max_cap = 16;
                    params.optimization.sh_degree = 0;
                    params.optimization.use_ppisp = true;
                    (*strategy)->initialize(params.optimization);
                    PPISP ppisp(100);
                    register_test_frames(ppisp);
                    train_nontrivial_state(ppisp);
                    BilateralGrid grid(3, 2, 2, 2, 100);
                    PPISPControllerPool controller(2, 100);
                    std::stringstream source;
                    auto saved = serialize_checkpoint(source, 11, **strategy, params,
                                                      with_grid ? &grid : nullptr, &ppisp,
                                                      with_controller ? &controller : nullptr);
                    ASSERT_TRUE(saved);
                    const auto bytes = source.str();
                    source.seekg(0);
                    auto loaded = load_checkpoint_appearance(source, bytes.size());
                    ASSERT_TRUE(loaded) << lfs::format_for_developer(loaded.error());
                    ASSERT_TRUE(loaded->ppisp);
                    EXPECT_EQ(static_cast<bool>(loaded->controller), with_controller);
                    std::stringstream original, expected, actual;
                    ppisp.serialize(original);
                    original.seekg(0);
                    PPISP reference(1);
                    reference.deserialize(original);
                    // Compare against the existing reader; unordered-map insertion
                    // order can differ from the original registration order.
                    reference.serialize(expected);
                    loaded->ppisp->serialize(actual);
                    EXPECT_EQ(actual.str(), expected.str());
                    for (const int uid : {101, 102, 201}) {
                        const auto input = make_input(0.15f);
                        const int camera = ppisp.camera_for_frame(uid);
                        EXPECT_EQ(ppisp.apply(input, camera, uid).cpu().to_vector(),
                                  loaded->ppisp->apply(input, camera, uid).cpu().to_vector());
                    }
                    if (with_controller) {
                        std::stringstream expected_controller, actual_controller;
                        controller.serialize_inference(expected_controller);
                        loaded->controller->serialize_inference(actual_controller);
                        EXPECT_EQ(actual_controller.str(), expected_controller.str());
                        const auto input = Tensor::full({1, 3, 32, 32}, 0.25f, Device::CUDA);
                        controller.allocate_buffers(32, 32);
                        loaded->controller->allocate_buffers(32, 32);
                        EXPECT_EQ(controller.predict(0, input).cpu().to_vector(),
                                  loaded->controller->predict(0, input).cpu().to_vector());
                    }
                    EXPECT_EQ(source.str(), bytes);
                    std::stringstream plain;
                    auto plain_saved = serialize_checkpoint(plain, 11, **strategy, params,
                                                            with_grid ? &grid : nullptr, nullptr, nullptr);
                    ASSERT_TRUE(plain_saved);
                    const auto plain_bytes = plain.str();
                    plain.seekg(0);
                    auto no_appearance = load_checkpoint_appearance(plain, plain_bytes.size());
                    ASSERT_TRUE(no_appearance) << lfs::format_for_developer(no_appearance.error());
                    EXPECT_FALSE(no_appearance->ppisp);
                    EXPECT_FALSE(no_appearance->controller);
                    std::stringstream truncated(bytes.substr(0, bytes.size() / 2));
                    EXPECT_FALSE(load_checkpoint_appearance(truncated, bytes.size() / 2));
                }
            }
        }
    }

    TEST_F(PPISPCheckpointRoundtripTest, AdoptCheckpointStatePreservesColorMeanRegularizer) {
        PPISPConfig config;
        config.lr = 1e-2;
        config.warmup_steps = 0;
        config.color_mean = 1.0f;

        PPISP source(1000, config);
        register_test_frames(source);
        train_nontrivial_state(source);
        const float expected = expect_loss_contract(source);
        ASSERT_TRUE(std::isfinite(expected));

        std::stringstream checkpoint;
        source.serialize(checkpoint);
        checkpoint.seekg(0);

        PPISP live(1000, config);
        register_test_frames(live);

        PPISP loaded(1);
        loaded.deserialize(checkpoint);
        live.adopt_checkpoint_state(loaded);

        EXPECT_TRUE(live.isFinalized());
        EXPECT_EQ(live.get_step(), source.get_step());

        float restored = 0.0f;
        EXPECT_NO_THROW(restored = expect_loss_contract(live));
        EXPECT_NEAR(restored, expected, 1e-5f);

        EXPECT_NO_THROW(live.reg_backward());
        live.optimizer_step();
        const float after_step = expect_loss_contract(live);
        EXPECT_TRUE(std::isfinite(after_step));
        EXPECT_GT(std::abs(after_step - restored), 1e-9f);
    }

    TEST_F(PPISPCheckpointRoundtripTest, DeserializeInferencePreservesColorMeanRegularizer) {
        PPISPConfig config;
        config.lr = 1e-2;
        config.warmup_steps = 0;
        config.color_mean = 1.0f;

        PPISP source(1000, config);
        register_test_frames(source);
        train_nontrivial_state(source);

        std::stringstream inference_weights;
        source.serialize_inference(inference_weights);
        inference_weights.seekg(0);

        PPISP restored(1);
        restored.deserialize_inference(inference_weights);

        float loss = 0.0f;
        EXPECT_NO_THROW(loss = expect_loss_contract(restored));
        EXPECT_TRUE(std::isfinite(loss));
    }

    TEST_F(PPISPCheckpointRoundtripTest, ExposureChromaGridRoundTripAndMismatch) {
        using lfs::training::BilateralGrid;
        using lfs::training::BilateralGridParameterization;

        BilateralGrid source(2, 2, 2, 2, 40, {}, BilateralGridParameterization::ExposureChroma);
        std::stringstream checkpoint;
        source.serialize(checkpoint);
        checkpoint.seekg(0);

        BilateralGrid loaded(1, 1, 1, 1, 1);
        loaded.deserialize(checkpoint);
        EXPECT_EQ(loaded.parameterization(), BilateralGridParameterization::ExposureChroma);
        EXPECT_EQ(loaded.channels(), 9);

        BilateralGrid live(2, 2, 2, 2, 40, {}, BilateralGridParameterization::ExposureChroma);
        EXPECT_NO_THROW(live.adopt_checkpoint_state(loaded));
        EXPECT_EQ(live.parameterization(), BilateralGridParameterization::ExposureChroma);

        BilateralGrid affine(2, 2, 2, 2, 40);
        std::stringstream affine_checkpoint;
        affine.serialize(affine_checkpoint);
        affine_checkpoint.seekg(0);
        BilateralGrid affine_loaded(1, 1, 1, 1, 1);
        affine_loaded.deserialize(affine_checkpoint);
        BilateralGrid chroma_live(2, 2, 2, 2, 40, {}, BilateralGridParameterization::ExposureChroma);
        EXPECT_THROW(chroma_live.adopt_checkpoint_state(affine_loaded), std::runtime_error);
    }

    TEST_F(PPISPCheckpointRoundtripTest, ExifExposureMeanRoundTripAndOldFilesDefaultAbsent) {
        PPISPConfig config;
        PPISP source(1000, config);
        register_test_frames(source);
        source.set_exif_exposure_mean(2.5f);

        std::stringstream checkpoint;
        source.serialize(checkpoint);
        checkpoint.seekg(0);

        PPISP loaded(1);
        loaded.deserialize(checkpoint);
        ASSERT_TRUE(loaded.exif_exposure_mean().has_value());
        EXPECT_FLOAT_EQ(*loaded.exif_exposure_mean(), 2.5f);

        PPISP live(1000, config);
        register_test_frames(live);
        live.adopt_checkpoint_state(loaded);
        ASSERT_TRUE(live.exif_exposure_mean().has_value());
        EXPECT_FLOAT_EQ(*live.exif_exposure_mean(), 2.5f);

        PPISP absent_source(1000, config);
        register_test_frames(absent_source);
        std::stringstream absent_blob;
        absent_source.serialize(absent_blob);
        absent_blob.seekg(0);
        PPISP absent_loaded(1);
        absent_loaded.deserialize(absent_blob);
        EXPECT_FALSE(absent_loaded.exif_exposure_mean().has_value());
    }

    TEST_F(PPISPCheckpointRoundtripTest, LateEnabledVignettingStepCountRoundTripsThroughCheckpoint) {
        using namespace lfs::training;
        auto make_env = [&]() {
            auto model = lfs::test::licht::make_splat(8);
            for (auto* tensor : {&model->means(), &model->sh0(), &model->scaling_raw(),
                                 &model->rotation_raw(), &model->opacity_raw()}) {
                *tensor = tensor->cuda();
            }
            auto strategy = StrategyFactory::instance().create("mcmc", *model);
            lfs::core::param::TrainingParameters params;
            params.optimization = lfs::core::param::OptimizationParameters::mcmc_defaults();
            params.optimization.iterations = 1000;
            params.optimization.max_cap = 16;
            params.optimization.sh_degree = 0;
            params.optimization.use_ppisp = true;
            (*strategy)->initialize(params.optimization);
            return std::tuple{std::move(model), std::move(strategy), params};
        };

        auto [src_model, src_strategy, src_params] = make_env();
        ASSERT_TRUE(src_strategy);
        PPISPConfig config;
        config.train_crf = false;
        config.warmup_steps = 0;
        config.final_lr_factor = 1.0;
        config.exposure_lr_scale = 0.0;
        config.color_lr_scale = 0.0;
        config.lr = 0.01;

        PPISP source(1000, config);
        register_test_frames(source);
        source.set_train_vignetting(false);
        for (int64_t i = 0; i < source.vignetting_start_step() + 200; ++i)
            source.scheduler_step();
        ASSERT_EQ(source.vignetting_update_count(), 0);

        source.set_train_vignetting(true);
        update_ppisp(source, 20, 101, 0.25f, 0.50f, 1);
        ASSERT_EQ(source.vignetting_update_count(), 1);
        ASSERT_EQ(source.get_step(), source.vignetting_start_step() + 201);

        std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
        auto saved = serialize_checkpoint(
            stream, static_cast<int>(source.get_step()), **src_strategy, src_params, nullptr, &source, nullptr);
        ASSERT_TRUE(saved) << lfs::format_for_developer(saved.error());

        const auto bytes = stream.str();
        std::istringstream input(bytes, std::ios::binary);
        auto [dst_model, dst_strategy, dst_params] = make_env();
        ASSERT_TRUE(dst_strategy);
        PPISP restored(1000, config);
        register_test_frames(restored);
        auto loaded = load_checkpoint(
            input, bytes.size(), **dst_strategy, dst_params, nullptr, &restored, nullptr);
        ASSERT_TRUE(loaded) << loaded.error();
        EXPECT_EQ(restored.vignetting_update_count(), 1);
        EXPECT_EQ(restored.get_step(), source.get_step());

        restored.set_train_vignetting(true);
        update_ppisp(source, 20, 101, 0.30f, 0.40f, 1);
        update_ppisp(restored, 20, 101, 0.30f, 0.40f, 1);
        EXPECT_EQ(restored.vignetting_update_count(), 2);
        const auto expected = source.vignetting_params().cpu().contiguous().to_vector();
        const auto actual = restored.vignetting_params().cpu().contiguous().to_vector();
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-6f) << i;
        }
    }

    TEST_F(PPISPCheckpointRoundtripTest, DeserializeVignettingStepsRejectsOverflowAndNegativeCounts) {
        PPISP source(100);
        register_test_frames(source);
        std::stringstream valid_block(std::ios::in | std::ios::out | std::ios::binary);
        source.serialize_vignetting_steps(valid_block);
        const std::string base = valid_block.str();
        ASSERT_EQ(base.size(), sizeof(uint32_t) * 2 + sizeof(int64_t));

        for (const int64_t bad_count : {
                 int64_t{-1},
                 PPISP::kMaxOptimizerSteps + 1,
                 std::numeric_limits<int64_t>::max(),
             }) {
            std::string corrupted = base;
            std::memcpy(corrupted.data() + sizeof(uint32_t) * 2, &bad_count, sizeof(bad_count));
            std::istringstream in(corrupted, std::ios::binary);
            PPISP target(100);
            register_test_frames(target);
            EXPECT_THROW(target.deserialize_vignetting_steps(in), std::runtime_error) << bad_count;
        }

        // Main PPISP checkpoint step_ must enforce the same upper bound to prevent step_ + 1 overflow.
        std::stringstream full_ckpt(std::ios::in | std::ios::out | std::ios::binary);
        source.serialize(full_ckpt);
        const std::string full_bytes = full_ckpt.str();
        // Header: magic(4) + version(4) + num_cameras(4) + num_frames(4) + config_schema(4) + config_size(4) + config_v3(100)
        constexpr size_t kStepOffset = 4 * 6 + 100;
        ASSERT_GT(full_bytes.size(), kStepOffset + sizeof(int64_t));
        for (const int64_t bad_step : {
                 int64_t{-1},
                 PPISP::kMaxOptimizerSteps + 1,
                 std::numeric_limits<int64_t>::max(),
             }) {
            std::string corrupted = full_bytes;
            std::memcpy(corrupted.data() + kStepOffset, &bad_step, sizeof(bad_step));
            std::istringstream in(corrupted, std::ios::binary);
            PPISP target(100);
            EXPECT_THROW(target.deserialize(in), std::runtime_error) << bad_step;
        }
    }

} // namespace
