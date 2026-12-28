/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "core/argument_parser.hpp"
#include "core/optimization_step_schedule.hpp"
#include "core/parameter_manager.hpp"
#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "core/schedule_policy.hpp"
#include "core/services.hpp"
#include "io/project_chapters.hpp"
#include "python/lfs/py_params.hpp"
#include "training/auto_schedule_policy.hpp"
#include "training/training_manager.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>
#include <span>
#include <string_view>

namespace {

    std::shared_ptr<lfs::core::Camera> make_auto_schedule_camera(
        const int uid, const std::optional<double> capture_seconds = std::nullopt,
        const bool has_image = true,
        const lfs::core::CameraModelType model = lfs::core::CameraModelType::PINHOLE) {
        auto camera = std::make_shared<lfs::core::Camera>(
            lfs::core::Tensor::eye(3, lfs::core::Device::CPU),
            lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU),
            100.0f, 100.0f, 32.0f, 32.0f,
            lfs::core::Tensor(), lfs::core::Tensor(),
            model,
            std::format("camera_{}.png", uid), std::filesystem::path{},
            std::filesystem::path{}, 64, 64, uid);
        if (capture_seconds)
            camera->set_capture_seconds(*capture_seconds);
        camera->set_has_image(has_image);
        return camera;
    }

    lfs::vis::AutoSchedulePolicy::Result apply_auto_schedule(
        lfs::vis::AutoSchedulePolicy& policy,
        lfs::vis::ParameterManager& parameters, const lfs::core::Scene& scene,
        const bool temporal = false,
        const std::span<const lfs::core::Scene::CameraTrainingFlag> mask = {},
        const bool mask_will_change = false) {
        auto prepared = policy.prepare(
            parameters, scene,
            {.eligible = true,
             .temporal = temporal,
             .mask_will_change = mask_will_change,
             .mask_overrides = mask});
        if (prepared.outcome() == lfs::vis::AutoSchedulePolicy::Outcome::Failed)
            return policy.recordFailure(std::move(prepared));
        return policy.commit(parameters, std::move(prepared));
    }

    std::filesystem::path unique_temp_config_path() {
        const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
        return std::filesystem::temp_directory_path() /
               std::format("lfs_{}_{}.json", test->name(), std::random_device{}());
    }

    TEST(DatasetParamsValidationTest, ResizeFactorRegistrySetterRejectsBelowMinimum) {
        lfs::python::register_dataset_properties();
        const auto meta = lfs::core::prop::PropertyRegistry::instance().get_property("dataset", "resize_factor");
        ASSERT_TRUE(meta.has_value());
        ASSERT_TRUE(meta->setter);

        lfs::core::param::DatasetConfig config;
        auto ref = lfs::core::prop::PropertyObjectRef::cpp(&config);
        EXPECT_THROW(meta->setter(ref, std::any(-2)), std::invalid_argument);
        EXPECT_EQ(config.resize_factor, -1);
        EXPECT_THROW(meta->setter(ref, std::any(0)), std::invalid_argument);
        EXPECT_EQ(config.resize_factor, -1);

        meta->setter(ref, std::any(-1));
        EXPECT_EQ(config.resize_factor, -1);
        meta->setter(ref, std::any(4));
        EXPECT_EQ(config.resize_factor, 4);
    }

    TEST(ParameterManagerTest, RejectedEditsRestoreAcceptedValuesAndPreserveNewerEdits) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        const auto accepted = manager.copyActiveParams();
        manager.modifyActiveParams([&](auto& opt) { opt.enable_eval = !accepted.enable_eval; });
        const auto rejected_serial = manager.dirtySerial();
        manager.restoreActiveParamsIfUnchanged(rejected_serial, accepted);
        EXPECT_EQ(manager.copyActiveParams().enable_eval, accepted.enable_eval);
        manager.modifyActiveParams([](auto& opt) { opt.iterations = 321; });
        manager.restoreActiveParamsIfUnchanged(rejected_serial, accepted);
        EXPECT_EQ(manager.copyActiveParams().iterations, 321u);
    }

    TEST(ParameterManagerTest, DatasetMaskDefaultPublishesValidDirtyState) {
        using lfs::core::param::MaskMode;
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::None);
        EXPECT_FALSE(manager.isDirty());

        EXPECT_TRUE(manager.applyDatasetMaskDefault(true));
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::Ignore);
        EXPECT_TRUE(manager.isDirty());
        EXPECT_FALSE(manager.applyDatasetMaskDefault(true));
    }

    TEST(ParameterManagerTest, ExplicitMaskChoicesSurviveDatasetCreation) {
        using lfs::core::param::MaskMode;
        const char* argv[]{"LichtFeld-Studio", "--mask-mode", "none"};
        const auto parsed = lfs::core::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        ASSERT_TRUE((*parsed)->overrides.has_optimization_key("mask_mode"));

        lfs::vis::ParameterManager manager;
        manager.setSessionDefaults(**parsed);
        EXPECT_FALSE(manager.applyDatasetMaskDefault(true));
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::None);

        manager.modifyActiveParams([](auto& params) {
            params.mask_mode = MaskMode::Ignore;
        });
        manager.modifyActiveParams([](auto& params) {
            params.mask_mode = MaskMode::None;
        });
        const auto recreated = manager.createForDataset("dataset", "output");
        EXPECT_EQ(recreated.optimization.mask_mode, MaskMode::None);
        EXPECT_FALSE(manager.applyDatasetMaskDefault(true));
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::None);
    }

    TEST(ParameterManagerTest, MaskDefaultEligibilityReturnsAfterResetAndClear) {
        using lfs::core::param::MaskMode;
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.modifyActiveParams([](auto& params) {
            params.mask_mode = MaskMode::Ignore;
        });
        manager.modifyActiveParams([](auto& params) {
            params.mask_mode = MaskMode::None;
        });
        EXPECT_FALSE(manager.applyDatasetMaskDefault(true));

        manager.resetToDefaults();
        EXPECT_TRUE(manager.applyDatasetMaskDefault(true));
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::Ignore);

        manager.clearSession();
        EXPECT_TRUE(manager.applyDatasetMaskDefault(true));
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::Ignore);
    }

    TEST(ParameterManagerTest, MaskDefaultValidationKeepsCompatibleNoneMode) {
        using lfs::core::param::MaskMode;
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.modifyActiveParams([](auto& params) {
            params.color_variance_weight = 1.0f;
            params.color_variance_warmup_iters = 0;
            params.gut = false;
            params.mip_filter = false;
            params.enable_sparsity = false;
        });
        ASSERT_TRUE(manager.copyActiveParams().validate().empty());
        EXPECT_TRUE(manager.consumeDirty());

        EXPECT_FALSE(manager.applyDatasetMaskDefault(true));
        const auto active = manager.copyActiveParams();
        EXPECT_EQ(active.mask_mode, MaskMode::None);
        EXPECT_TRUE(active.validate().empty());
        EXPECT_FALSE(manager.isDirty());
    }

    TEST(ParameterManagerTest, ReplaceLoadSnapshotPreservesAutomaticMaskDefaultEligibility) {
        using lfs::core::param::MaskMode;
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        const auto snapshot = manager.capturePendingProjectState();
        ASSERT_TRUE(snapshot);
        EXPECT_EQ(snapshot->mask_mode_explicit, (std::array{false, false, false}));

        manager.clearSession();
        manager.installValidatedPendingProjectState(*snapshot);
        EXPECT_TRUE(manager.applyDatasetMaskDefault(true));
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::Ignore);
    }

    TEST(ParameterManagerTest, ReplaceLoadSnapshotPreservesExplicitNoneMaskChoice) {
        using lfs::core::param::MaskMode;
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.modifyActiveParams([](auto& params) {
            params.mask_mode = MaskMode::Ignore;
        });
        manager.modifyActiveParams([](auto& params) {
            params.mask_mode = MaskMode::None;
        });
        const auto snapshot = manager.capturePendingProjectState();
        ASSERT_TRUE(snapshot);
        EXPECT_EQ(snapshot->mask_mode_explicit, (std::array{false, true, false}));

        manager.clearSession();
        manager.installValidatedPendingProjectState(*snapshot);
        EXPECT_FALSE(manager.applyDatasetMaskDefault(true));
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::None);
    }

    TEST(ParameterManagerTest, ImportedAndRestoredMaskModesRemainExplicit) {
        using lfs::core::param::MaskMode;
        const auto path = unique_temp_config_path();
        auto config = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
        config["mask_mode"] = "none";
        std::ofstream(path) << config.dump();

        lfs::vis::ParameterManager imported;
        ASSERT_TRUE(imported.ensureLoaded());
        ASSERT_TRUE(imported.importConfigFile(path));
        EXPECT_EQ(imported.copyActiveParams().mask_mode, MaskMode::None);
        EXPECT_FALSE(imported.applyDatasetMaskDefault(true));
        std::filesystem::remove(path);

        lfs::vis::ParameterManager source;
        ASSERT_TRUE(source.ensureLoaded());
        auto snapshot = source.capturePendingProjectState();
        ASSERT_TRUE(snapshot);
        EXPECT_EQ(snapshot->mask_mode_explicit, (std::array{false, false, false}));
        const lfs::io::project::ParameterManagerSnapshot file_snapshot_defaults;
        ASSERT_EQ(file_snapshot_defaults.mask_mode_explicit, (std::array{true, true, true}));
        snapshot->mask_mode_explicit = file_snapshot_defaults.mask_mode_explicit;
        ASSERT_EQ(snapshot->mask_mode_explicit, (std::array{true, true, true}));
        lfs::vis::ParameterManager restored;
        ASSERT_TRUE(restored.ensureLoaded());
        ASSERT_TRUE(restored.restorePendingProjectState(*snapshot));
        EXPECT_EQ(restored.copyActiveParams().mask_mode, MaskMode::None);
        EXPECT_FALSE(restored.applyDatasetMaskDefault(true));
    }

    TEST(ParameterManagerTest, MaskModeProvenanceIsTrackedPerStrategy) {
        using lfs::core::param::MaskMode;
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.setActiveStrategy("mcmc");
        manager.modifyActiveParams([](auto& params) {
            params.mask_mode = MaskMode::Ignore;
        });
        manager.modifyActiveParams([](auto& params) {
            params.mask_mode = MaskMode::None;
        });
        EXPECT_FALSE(manager.applyDatasetMaskDefault(true));

        // An explicit None in one strategy leaves the untouched strategy eligible.
        manager.setActiveStrategy("mrnf");
        EXPECT_TRUE(manager.applyDatasetMaskDefault(true));
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::Ignore);

        // Resetting one strategy keeps the explicit choice of another.
        manager.resetToDefaults("mrnf");
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::None);
        manager.setActiveStrategy("mcmc");
        EXPECT_FALSE(manager.applyDatasetMaskDefault(true));
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::None);
        const auto snapshot = manager.capturePendingProjectState();
        ASSERT_TRUE(snapshot);
        EXPECT_EQ(snapshot->mask_mode_explicit, (std::array{true, false, false}));
    }

    TEST(ParameterManagerTest, PartialConfigWithoutMaskModeKeepsAutomaticMaskDefault) {
        using lfs::core::param::MaskMode;
        const auto path = unique_temp_config_path();
        std::ofstream(path) << nlohmann::json{{"optimization", {{"iterations", 4321}}}}.dump();

        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        ASSERT_TRUE(manager.importConfigFile(path));
        std::filesystem::remove(path);
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::None);
        EXPECT_TRUE(manager.applyDatasetMaskDefault(true));
        EXPECT_EQ(manager.copyActiveParams().mask_mode, MaskMode::Ignore);
    }

    TEST(ParameterManagerTest, EditableDatasetUsesConfigurationAuthorityWithHeadlessFallback) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        lfs::vis::TrainerManager trainer_manager;
        auto* previous = lfs::vis::services().paramsOrNull();
        struct RestoreService {
            lfs::vis::ParameterManager* previous;
            ~RestoreService() { lfs::vis::services().set(previous); }
        } restore{previous};
        lfs::vis::services().set(&manager);
        trainer_manager.getEditableDatasetParams().max_width = 800;
        EXPECT_EQ(manager.getDatasetConfig().max_width, 800);
        manager.getDatasetConfig().max_width = 1600;
        EXPECT_EQ(std::as_const(trainer_manager).getEditableDatasetParams().max_width, 1600);
        EXPECT_EQ(&trainer_manager.getEditableDatasetParams(), &manager.getDatasetConfig());
        EXPECT_EQ(trainer_manager.getEditableTrainingParams(manager).dataset.max_width, 1600);
        manager.modifyActiveParams([](auto& params) { params.iterations = 1234; });
        EXPECT_EQ(trainer_manager.getEditableTrainingParams(manager).optimization.iterations, 1234u);

        lfs::vis::services().set(static_cast<lfs::vis::ParameterManager*>(nullptr));
        trainer_manager.getEditableDatasetParams().max_width = 1024;
        EXPECT_EQ(std::as_const(trainer_manager).getEditableDatasetParams().max_width, 1024);
        EXPECT_EQ(manager.getDatasetConfig().max_width, 1600);
    }

    TEST(ParameterManagerTest, ConfigRoundTripRestoresEditedDatasetAndOptimization) {
        lfs::vis::ParameterManager source;
        ASSERT_TRUE(source.ensureLoaded());
        source.getDatasetConfig().max_width = 800;
        source.getDatasetConfig().resize_factor = 2;
        source.getDatasetConfig().invert_masks = true;
        source.getDatasetConfig().loading_params.use_cpu_memory = false;
        source.modifyActiveParams([](auto& params) { params.steps_scaler = 2.f; params.iterations = 1200; });
        const auto path = unique_temp_config_path();
        const auto exported = source.createForDataset("dataset", "output");
        ASSERT_TRUE(lfs::core::param::save_training_parameters_to_json(exported, path));

        lfs::vis::ParameterManager target;
        ASSERT_TRUE(target.ensureLoaded());
        ASSERT_TRUE(target.importConfigFile(path));
        EXPECT_EQ(target.getDatasetConfig().max_width, 800);
        EXPECT_EQ(target.getDatasetConfig().resize_factor, 2);
        EXPECT_TRUE(target.getDatasetConfig().invert_masks);
        EXPECT_FALSE(target.getDatasetConfig().loading_params.use_cpu_memory);
        EXPECT_EQ(target.copyActiveParams().iterations, 1200);
        EXPECT_TRUE(target.isDirty());
        std::filesystem::remove(path);
    }

    TEST(ParameterManagerTest, ConfigImportRejectsInvalidScaledSchedule) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        const auto before = manager.copyActiveParams().to_json();
        const auto path = unique_temp_config_path();
        for (const float factor : {100000.0f, 1e20f}) {
            auto config = lfs::core::param::OptimizationParameters::mcmc_defaults();
            config.steps_scaler = factor;
            std::ofstream(path) << config.to_json().dump();
            const auto result = manager.importConfigFile(path);
            EXPECT_FALSE(result);
            if (!result) {
                EXPECT_EQ(result.error().code(), lfs::ErrorCode::InvalidArgument);
                EXPECT_NE(result.error().detail().find("iterations"), std::string::npos);
            }
            EXPECT_EQ(manager.copyActiveParams().to_json(), before);
            EXPECT_FALSE(manager.isDirty());
        }
        std::filesystem::remove(path);
    }

    TEST(ParameterManagerTest, ConfigImportRefusesUnrepresentableLockedMaximum) {
        lfs::vis::ParameterManager source, target;
        ASSERT_TRUE(source.ensureLoaded());
        ASSERT_TRUE(target.ensureLoaded());
        const auto before = target.copyActiveParams().to_json();
        source.modifyActiveParams([](auto& params) {
            params = params.scaled_to_iterations(std::numeric_limits<int>::max());
        });
        const auto path = unique_temp_config_path();
        ASSERT_TRUE(lfs::core::param::save_training_parameters_to_json(source.createForDataset({}, {}), path));
        const auto result = target.importConfigFile(path);
        std::filesystem::remove(path);
        ASSERT_FALSE(result);
        EXPECT_NE(result.error().detail().find("iterations"), std::string::npos);
        EXPECT_EQ(target.copyActiveParams().to_json(), before);
        EXPECT_FALSE(target.isDirty());
    }

    TEST(ParameterManagerTest, ImageScalingValidatesAllPresetsBeforePublishing) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        auto& mrnf = manager.getCurrentParams("mrnf");
        mrnf.iterations = std::numeric_limits<int>::max();
        const auto snapshot = [&] {
            return std::array{manager.getCurrentParams("mcmc").to_json(), mrnf.to_json(),
                              manager.getCurrentParams("igs+").to_json()};
        };
        const auto before = snapshot();
        const auto serial = manager.dirtySerial();
        EXPECT_THROW(manager.autoScaleSteps(600), std::invalid_argument);
        EXPECT_EQ(snapshot(), before);
        EXPECT_FALSE(manager.isDirty());
        EXPECT_EQ(manager.dirtySerial(), serial);
        mrnf.iterations = 30000;
        manager.autoScaleSteps(600);
        EXPECT_TRUE(mrnf.fast_schedule);
        EXPECT_EQ(mrnf.iterations, 24'300u);
        EXPECT_EQ(manager.getCurrentParams("mcmc").iterations, 60000u);
        EXPECT_EQ(manager.getCurrentParams("igs+").iterations, 60000u);
        EXPECT_EQ(manager.dirtySerial(), serial + 1);
    }

    TEST(ParameterManagerTest, CameraScalingRejectsWarmupRoundedToFinalIteration) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.autoScaleSteps(1'000);
        auto& p = manager.getCurrentParams("mrnf");
        ASSERT_EQ(p.iterations, 32'900u);
        p.color_variance_weight = 1.0f;
        p.color_variance_warmup_iters = 32'899;
        ASSERT_TRUE(p.validate().empty()) << p.validate();
        const auto serial = manager.dirtySerial();
        EXPECT_THROW(manager.autoScaleSteps(300), std::invalid_argument);
        EXPECT_EQ(p.iterations, 32'900u);
        EXPECT_EQ(p.color_variance_warmup_iters, 32'899u);
        EXPECT_EQ(manager.dirtySerial(), serial);
    }

    TEST(ParameterManagerTest, ImageScalingPreservesOrdinaryRefineInterval) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.autoScaleSteps(480);
        manager.autoScaleSteps(560);
        EXPECT_EQ(manager.getCurrentParams("mcmc").refine_every, 187u);
        EXPECT_EQ(manager.getCurrentParams("mrnf").iterations, 23'300u);
        EXPECT_EQ(manager.getCurrentParams("mrnf").refine_every, 143u);
    }

    TEST(ParameterManagerTest, PartialConfigPreservesOmittedDatasetFields) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.getDatasetConfig().images = "images_4";
        manager.getDatasetConfig().loading_params.use_cpu_memory = false;
        const auto path = unique_temp_config_path();
        nlohmann::json config{
            {"optimization", lfs::core::param::OptimizationParameters::mrnf_defaults().to_json()},
            {"dataset", {{"max_width", 800}}}};
        std::ofstream(path) << config.dump();
        ASSERT_TRUE(manager.importConfigFile(path));
        EXPECT_EQ(manager.getDatasetConfig().max_width, 800);
        EXPECT_EQ(manager.getDatasetConfig().images, "images_4");
        EXPECT_FALSE(manager.getDatasetConfig().loading_params.use_cpu_memory);
        auto mcmc_config = lfs::core::param::OptimizationParameters::mcmc_defaults();
        mcmc_config.use_exposure_correction = true;
        std::ofstream(path) << mcmc_config.to_json().dump();
        ASSERT_TRUE(manager.importConfigFile(path));
        EXPECT_EQ(manager.getDatasetConfig().max_width, 800);
        EXPECT_EQ(manager.getActiveStrategy(), "mcmc");
        EXPECT_TRUE(manager.getActiveParams().use_exposure_correction);
        std::filesystem::remove(path);
    }

    TEST(ParameterManagerTest, ConfigImportFromAnotherDatasetPreservesLoadedPaths) {
        lfs::vis::ParameterManager source;
        ASSERT_TRUE(source.ensureLoaded());
        source.getDatasetConfig().max_width = 800;
        source.modifyActiveParams([](auto& params) { params.iterations = 1200; });
        const auto path = unique_temp_config_path();
        const auto exported = source.createForDataset("dataset_a", "output_a");
        ASSERT_TRUE(lfs::core::param::save_training_parameters_to_json(exported, path));

        for (const bool import_dataset : {false, true}) {
            for (const bool output_explicit : {false, true}) {
                SCOPED_TRACE(std::format("import_dataset={}, output_explicit={}", import_dataset, output_explicit));
                lfs::vis::ParameterManager target;
                ASSERT_TRUE(target.ensureLoaded());
                auto* previous = lfs::vis::services().paramsOrNull();
                struct RestoreService {
                    lfs::vis::ParameterManager* previous;
                    ~RestoreService() { lfs::vis::services().set(previous); }
                } restore{previous};
                lfs::vis::services().set(&target);
                auto& dataset = target.getDatasetConfig();
                dataset.data_path = "dataset_b";
                dataset.output_path = "output_b";
                dataset.output_path_explicit = output_explicit;
                dataset.max_width = 1600;
                ASSERT_TRUE(target.importConfigFile(path, import_dataset));
                EXPECT_EQ(dataset.data_path, std::filesystem::path("dataset_b"));
                EXPECT_EQ(dataset.output_path, std::filesystem::path("output_b"));
                EXPECT_EQ(dataset.output_path_explicit, output_explicit);
                EXPECT_EQ(dataset.max_width, import_dataset ? 800 : 1600);
                EXPECT_EQ(target.copyActiveParams().iterations, 1200u);

                lfs::vis::TrainerManager trainer_manager;
                const auto training_params = trainer_manager.getEditableTrainingParams(target);
                EXPECT_EQ(training_params.dataset.data_path, dataset.data_path);
                EXPECT_EQ(training_params.dataset.output_path, dataset.output_path);
                EXPECT_EQ(training_params.dataset.output_path_explicit, output_explicit);
                EXPECT_EQ(training_params.dataset.max_width, dataset.max_width);
                const auto saved_dataset = training_params.dataset.to_json();
                EXPECT_EQ(saved_dataset.at("data_path"), "dataset_b");
                EXPECT_EQ(saved_dataset.at("output_folder"), "output_b");
            }
        }
        std::filesystem::remove(path);
    }

    TEST(ParameterManagerTest, InvalidDatasetImportDoesNotPartiallyChangeParameters) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.getDatasetConfig().max_width = 800;
        const auto path = unique_temp_config_path();
        for (const auto* value : {"-1", "\"invalid\""}) {
            nlohmann::json config{
                {"optimization", lfs::core::param::OptimizationParameters::mcmc_defaults().to_json()},
                {"dataset", {{"max_width", nlohmann::json::parse(value)}}}};
            std::ofstream(path) << config.dump();
            const auto result = manager.importConfigFile(path);
            ASSERT_FALSE(result);
            EXPECT_EQ(result.error().code(), lfs::ErrorCode::InvalidArgument);
            EXPECT_EQ(result.error().domain(), lfs::ErrorDomain::IO);
            EXPECT_FALSE(result.error().detail().empty());
            EXPECT_EQ(manager.getDatasetConfig().max_width, 800);
            EXPECT_EQ(manager.getActiveStrategy(), "mrnf");
        }
        std::filesystem::remove(path);
    }

    TEST(ParameterManagerTest, ConfigImportCanKeepActiveDatasetLocked) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.getDatasetConfig().max_width = 800;
        const auto path = unique_temp_config_path();
        nlohmann::json config{
            {"optimization", lfs::core::param::OptimizationParameters::mcmc_defaults().to_json()},
            {"dataset", {{"max_width", 1600}}}};
        std::ofstream(path) << config.dump();
        ASSERT_TRUE(manager.importConfigFile(path, false));
        EXPECT_EQ(manager.getDatasetConfig().max_width, 800);
        EXPECT_EQ(manager.getActiveStrategy(), "mcmc");
        std::filesystem::remove(path);
    }

    TEST(ParameterManagerTest, DefaultStrategyIsMrnf) {
        lfs::vis::ParameterManager manager;
        const auto load_result = manager.ensureLoaded();
        ASSERT_TRUE(load_result.has_value()) << load_result.error();

        EXPECT_EQ(manager.getActiveStrategy(), "mrnf");
        EXPECT_EQ(manager.getActiveParams().strategy, "mrnf");
        EXPECT_EQ(lfs::core::param::OptimizationParameters{}.strategy, "mrnf");
        EXPECT_EQ(lfs::core::param::OptimizationParameters::mcmc_defaults().strategy, "mcmc");
    }

    TEST(ParameterManagerTest, StrategySwitchUsesExposureCorrectionPresetAndKeepsSlotEdits) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());

        EXPECT_EQ(manager.getActiveStrategy(), "mrnf");
        EXPECT_TRUE(manager.getActiveParams().use_exposure_correction);

        manager.setActiveStrategy("mcmc");
        EXPECT_FALSE(manager.getActiveParams().use_exposure_correction);
        manager.getActiveParams().use_exposure_correction = true;
        manager.setActiveStrategy("mrnf");
        EXPECT_TRUE(manager.getActiveParams().use_exposure_correction);

        manager.getActiveParams().use_exposure_correction = false;
        manager.setActiveStrategy("mcmc");
        EXPECT_TRUE(manager.getActiveParams().use_exposure_correction);
        manager.getActiveParams().use_exposure_correction = false;
        manager.setActiveStrategy("mrnf");
        EXPECT_FALSE(manager.getActiveParams().use_exposure_correction);
    }

    TEST(ParameterManagerTest, SessionCopyTracksExplicitSourcesAndResetBaseline) {
        lfs::vis::ParameterManager manager;
        const auto load_result = manager.ensureLoaded();
        ASSERT_TRUE(load_result.has_value()) << load_result.error();

        const auto factory_defaults = lfs::core::param::OptimizationParameters::mrnf_defaults();
        const auto initial_session = manager.copySessionParams();
        EXPECT_EQ(initial_session.strategy, factory_defaults.strategy);
        EXPECT_FLOAT_EQ(initial_session.opacity_lr, factory_defaults.opacity_lr);
        EXPECT_EQ(initial_session.max_cap, factory_defaults.max_cap);

        lfs::core::param::TrainingParameters cli_params;
        cli_params.optimization = factory_defaults;
        cli_params.optimization.opacity_lr = 0.123f;
        cli_params.optimization.max_cap = 1'234'567;
        manager.setSessionDefaults(cli_params);

        const auto cli_session = manager.copySessionParams();
        EXPECT_FLOAT_EQ(cli_session.opacity_lr, 0.123f);
        EXPECT_EQ(cli_session.max_cap, 1'234'567);

        manager.modifyActiveParams([](auto& params) {
            params.opacity_lr = 0.75f;
            params.max_cap = 42;
        });
        manager.resetToDefaults("mrnf");
        const auto reset_current = manager.copyActiveParams();
        EXPECT_FLOAT_EQ(reset_current.opacity_lr, 0.123f);
        EXPECT_EQ(reset_current.max_cap, 1'234'567);

        lfs::core::param::TrainingParameters checkpoint_params;
        checkpoint_params.optimization = lfs::core::param::OptimizationParameters::igs_plus_defaults();
        checkpoint_params.optimization.opacity_lr = 0.321f;
        checkpoint_params.optimization.max_cap = 765'432;
        manager.importTrainingParams(checkpoint_params);

        const auto checkpoint_session = manager.copySessionParams();
        EXPECT_EQ(checkpoint_session.strategy, "igs+");
        EXPECT_FLOAT_EQ(checkpoint_session.opacity_lr, 0.321f);
        EXPECT_EQ(checkpoint_session.max_cap, 765'432);
    }

    TEST(ParameterManagerTest, ImportTrainingParamsRestoresResolvedCheckpointState) {
        lfs::vis::ParameterManager manager;
        const auto load_result = manager.ensureLoaded();
        ASSERT_TRUE(load_result.has_value()) << load_result.error();

        lfs::core::param::TrainingParameters startup_params;
        startup_params.optimization.strategy = "mcmc";
        startup_params.optimization.iterations = 1000;
        startup_params.dataset.data_path = "/tmp/startup_dataset";
        startup_params.dataset.output_path = "/tmp/startup_output";
        startup_params.dataset.images = "images";
        startup_params.dataset.resize_factor = 2;
        startup_params.dataset.max_width = 2048;
        manager.setSessionDefaults(startup_params);

        lfs::core::param::TrainingParameters checkpoint_params;
        checkpoint_params.optimization = lfs::core::param::OptimizationParameters::igs_plus_defaults();
        checkpoint_params.optimization.strategy = "igs+";
        checkpoint_params.optimization.iterations = 600;
        checkpoint_params.optimization.max_cap = 123456;
        checkpoint_params.optimization.save_steps = {500};
        checkpoint_params.optimization.use_exposure_correction = true;
        checkpoint_params.dataset.data_path = "/tmp/checkpoint_dataset";
        checkpoint_params.dataset.output_path = "/tmp/checkpoint_output";
        checkpoint_params.dataset.images = "images_4";
        checkpoint_params.dataset.resize_factor = -1;
        checkpoint_params.dataset.max_width = 1536;
        checkpoint_params.dataset.test_every = 4;
        checkpoint_params.dataset.loading_params.use_cpu_memory = false;
        checkpoint_params.dataset.invert_masks = true;
        checkpoint_params.dataset.mask_threshold = 0.75f;

        manager.importTrainingParams(checkpoint_params);

        EXPECT_EQ(manager.getActiveStrategy(), "igs+");
        EXPECT_FALSE(manager.consumeDirty());

        const auto& active = manager.getActiveParams();
        EXPECT_EQ(active.strategy, "igs+");
        EXPECT_EQ(active.iterations, 600u);
        EXPECT_EQ(active.max_cap, 123456);
        EXPECT_EQ(active.save_steps, std::vector<size_t>({500}));
        EXPECT_TRUE(active.use_exposure_correction);

        const auto& igs_params = manager.getCurrentParams("igs+");
        EXPECT_EQ(igs_params.iterations, 600u);
        EXPECT_EQ(manager.getCurrentParams("mcmc").iterations, 1000u);

        const auto& dataset = manager.getDatasetConfig();
        EXPECT_EQ(dataset.data_path, checkpoint_params.dataset.data_path);
        EXPECT_EQ(dataset.output_path, checkpoint_params.dataset.output_path);
        EXPECT_EQ(dataset.images, "images_4");
        EXPECT_EQ(dataset.resize_factor, -1);
        EXPECT_EQ(dataset.max_width, 1536);
        EXPECT_EQ(dataset.test_every, 4);
        EXPECT_FALSE(dataset.loading_params.use_cpu_memory);
        EXPECT_TRUE(dataset.invert_masks);
        EXPECT_FLOAT_EQ(dataset.mask_threshold, 0.75f);

        const auto recreated = manager.createForDataset("/tmp/override_dataset", "/tmp/override_output");
        EXPECT_EQ(recreated.optimization.strategy, "igs+");
        EXPECT_EQ(recreated.optimization.iterations, 600u);
        EXPECT_TRUE(recreated.optimization.use_exposure_correction);
        EXPECT_EQ(recreated.dataset.data_path, "/tmp/override_dataset");
        EXPECT_EQ(recreated.dataset.output_path, "/tmp/override_output");
        EXPECT_EQ(recreated.dataset.images, "images_4");
    }

    TEST(ParameterManagerTest, TrainingConfigRoundTripsDatasetAndTrainingValues) {
        const auto config_path =
            std::filesystem::temp_directory_path() / "lfs_training_config_roundtrip_test.json";
        lfs::core::param::TrainingParameters source;
        source.dataset.data_path = "/tmp/config_dataset";
        source.dataset.output_path = "/tmp/config_output";
        source.dataset.images = "images_2";
        source.dataset.resize_factor = 2;
        source.dataset.max_width = 800;
        source.dataset.test_every = 5;
        source.dataset.invert_masks = true;
        source.dataset.mask_threshold = 0.7f;
        source.dataset.centralize_dataset = "by_cameras";
        source.dataset.loading_params.use_cpu_memory = false;
        source.dataset.loading_params.use_16bit_color = false;
        source.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
        source.optimization.iterations = 1234;
        source.optimization.undistort = true;

        lfs::vis::ParameterManager parameter_manager;
        ASSERT_TRUE(parameter_manager.ensureLoaded());
        lfs::vis::TrainerManager trainer_manager;
        trainer_manager.getEditableDatasetParams() = source.dataset;
        lfs::core::param::TrainingParameters session_defaults;
        session_defaults.optimization.iterations = 1234;
        session_defaults.optimization.undistort = true;
        session_defaults.server.tcp_connection = true;
        session_defaults.server.tcp_server_connection_port = 12345;
        parameter_manager.setSessionDefaults(session_defaults);
        const auto edited_params = trainer_manager.getEditableTrainingParams(parameter_manager);
        ASSERT_EQ(parameter_manager.getDatasetConfig().max_width, 3840);
        ASSERT_EQ(edited_params.dataset.max_width, 800);
        ASSERT_TRUE(edited_params.server.tcp_connection);
        ASSERT_EQ(edited_params.server.tcp_server_connection_port, 12345);
        ASSERT_TRUE(lfs::core::param::save_training_parameters_to_json(edited_params, config_path));
        const auto imported = lfs::core::param::read_training_parameters_from_json(config_path);
        std::error_code ec;
        std::filesystem::remove(config_path, ec);
        ASSERT_TRUE(imported) << imported.error().detail();

        EXPECT_EQ(imported->dataset.data_path, source.dataset.data_path);
        EXPECT_EQ(imported->dataset.output_path, source.dataset.output_path);
        EXPECT_EQ(imported->dataset.images, "images_2");
        EXPECT_EQ(imported->dataset.resize_factor, 2);
        EXPECT_EQ(imported->dataset.max_width, 800);
        EXPECT_EQ(imported->dataset.test_every, 5);
        EXPECT_TRUE(imported->dataset.invert_masks);
        EXPECT_FLOAT_EQ(imported->dataset.mask_threshold, 0.7f);
        EXPECT_EQ(imported->dataset.centralize_dataset, "by_cameras");
        EXPECT_FALSE(imported->dataset.loading_params.use_cpu_memory);
        EXPECT_FALSE(imported->dataset.loading_params.use_16bit_color);
        EXPECT_EQ(imported->optimization.iterations, 1234u);
        EXPECT_TRUE(imported->optimization.undistort);
        EXPECT_TRUE(imported->server.tcp_connection);
        EXPECT_EQ(imported->server.tcp_server_connection_port, 12345);

        parameter_manager.importTrainingParams(*imported);
        const auto training_params = trainer_manager.getEditableTrainingParams(parameter_manager);
        EXPECT_EQ(training_params.dataset.max_width, 800);
        EXPECT_EQ(training_params.dataset.resize_factor, 2);
        EXPECT_EQ(training_params.dataset.images, "images_2");
        EXPECT_EQ(training_params.dataset.test_every, 5);
        EXPECT_EQ(training_params.optimization.iterations, 1234u);
        EXPECT_TRUE(training_params.optimization.undistort);
        EXPECT_TRUE(training_params.server.tcp_connection);
        EXPECT_EQ(training_params.server.tcp_server_connection_port, 12345);

        const auto partial_path =
            std::filesystem::temp_directory_path() / "lfs_training_config_partial_test.json";
        std::ofstream(partial_path)
            << nlohmann::json{{"optimization", {{"iterations", 4321}}}}.dump();
        auto defaults = training_params;
        defaults.dataset.max_width = 640;
        defaults.server.tcp_server_connection_port = 23456;
        const auto partial = lfs::core::param::read_training_parameters_from_json(partial_path, defaults);
        std::filesystem::remove(partial_path, ec);
        ASSERT_TRUE(partial) << partial.error().detail();
        EXPECT_EQ(partial->dataset.max_width, 640);
        EXPECT_EQ(partial->server.tcp_server_connection_port, 23456);
        EXPECT_EQ(partial->optimization.iterations, 4321u);
    }

    TEST(ParameterManagerTest, ConfigImportRejectsUnknownOptimizationEnums) {
        const auto config_path = unique_temp_config_path();
        const std::array<std::pair<std::string_view, std::string_view>, 2> cases = {{
            {"bg_mode", "solid_color"},
            {"eval_space", "distorted"},
        }};

        for (const auto& [field, accepted_value] : cases) {
            SCOPED_TRACE(field);
            std::ofstream(config_path)
                << nlohmann::json{{"optimization", {{field, "unknown-value"}}}}.dump();
            const auto imported =
                lfs::core::param::read_training_parameters_from_json(config_path);
            ASSERT_FALSE(imported.has_value());
            const auto detail = imported.error().detail();
            EXPECT_NE(detail.find(field), std::string::npos);
            EXPECT_NE(detail.find(accepted_value), std::string::npos);
        }

        std::error_code ec;
        std::filesystem::remove(config_path, ec);
    }

    TEST(ParameterManagerTest, ConfigImportRejectsWrongJsonTypesWithFieldAndExpectedType) {
        const auto config_path = unique_temp_config_path();
        const std::array<std::pair<nlohmann::json, std::string_view>, 7> cases = {{
            {nlohmann::json{{"dataset", {{"max_width", "160"}}}}, "max_width"},
            {nlohmann::json{{"optimization", {{"max_cap", 100.5}}}}, "max_cap"},
            {nlohmann::json{{"dataset", {{"images", 123}}}}, "images"},
            {nlohmann::json{{"optimization", {{"bg_color", "black"}}}}, "bg_color"},
            {nlohmann::json{{"optimization", {{"eval_steps", {1, 2.5}}}}}, "eval_steps"},
            {nlohmann::json{{"dataset", {{"loading_params", {{"use_cpu_memory", "yes"}}}}}}, "loading_params.use_cpu_memory"},
            {nlohmann::json{{"server", {{"tcp_connection", "yes"}}}}, "tcp_connection"},
        }};

        for (const auto& [config, field] : cases) {
            SCOPED_TRACE(field);
            std::ofstream(config_path) << config.dump();
            const auto imported = lfs::core::param::read_training_parameters_from_json(config_path);
            ASSERT_FALSE(imported.has_value());
            const auto detail = imported.error().detail();
            EXPECT_NE(detail.find(field), std::string::npos);
            EXPECT_NE(detail.find("expected"), std::string::npos);
        }

        std::error_code ec;
        std::filesystem::remove(config_path, ec);
    }

    TEST(ParameterManagerTest, SessionDefaultsCanReplaceCheckpointImportState) {
        lfs::vis::ParameterManager manager;
        const auto load_result = manager.ensureLoaded();
        ASSERT_TRUE(load_result.has_value()) << load_result.error();

        lfs::core::param::TrainingParameters checkpoint_params;
        checkpoint_params.optimization = lfs::core::param::OptimizationParameters::igs_plus_defaults();
        checkpoint_params.optimization.strategy = "igs+";
        checkpoint_params.optimization.iterations = 600;
        checkpoint_params.dataset.images = "images_4";
        checkpoint_params.dataset.data_path = "/tmp/checkpoint_dataset";
        checkpoint_params.dataset.output_path = "/tmp/checkpoint_output";
        checkpoint_params.dataset.max_width = 1536;

        manager.importTrainingParams(checkpoint_params);

        lfs::core::param::TrainingParameters dataset_params;
        dataset_params.optimization = lfs::core::param::OptimizationParameters::mcmc_defaults();
        dataset_params.optimization.strategy = "mcmc";
        dataset_params.optimization.iterations = 900;
        dataset_params.dataset.images = "images_8";
        dataset_params.dataset.resize_factor = 4;
        dataset_params.dataset.max_width = 0;
        dataset_params.dataset.data_path = "/tmp/new_dataset";
        dataset_params.dataset.output_path = "/tmp/new_output";

        manager.setSessionDefaults(dataset_params);

        EXPECT_EQ(manager.getActiveStrategy(), "mcmc");
        EXPECT_EQ(manager.getActiveParams().strategy, "mcmc");
        EXPECT_EQ(manager.getActiveParams().iterations, 900u);

        const auto& dataset = manager.getDatasetConfig();
        EXPECT_EQ(dataset.images, "images_8");
        EXPECT_EQ(dataset.resize_factor, 4);
        EXPECT_EQ(dataset.max_width, 0);
        const auto recreated = manager.createForDataset("/tmp/override_dataset", "/tmp/override_output");
        EXPECT_EQ(recreated.optimization.strategy, "mcmc");
        EXPECT_EQ(recreated.optimization.iterations, 900u);
        EXPECT_EQ(recreated.dataset.images, "images_8");
        EXPECT_EQ(recreated.dataset.data_path, "/tmp/override_dataset");
        EXPECT_EQ(recreated.dataset.output_path, "/tmp/override_output");
    }

    TEST(ParameterManagerTest, ClearSessionRestoresBuiltinsAndClearsDatasetConfig) {
        lfs::vis::ParameterManager manager;
        const auto load_result = manager.ensureLoaded();
        ASSERT_TRUE(load_result.has_value()) << load_result.error();

        lfs::core::param::TrainingParameters params;
        params.optimization = lfs::core::param::OptimizationParameters::mcmc_defaults();
        params.optimization.strategy = "mcmc";
        params.optimization.iterations = 900;
        params.dataset.data_path = "/tmp/dataset";
        params.dataset.output_path = "/tmp/output";
        params.dataset.images = "images_8";
        params.dataset.resize_factor = 4;
        params.dataset.loading_params.use_cpu_memory = false;

        manager.setSessionDefaults(params);
        manager.clearSession();

        EXPECT_EQ(manager.getActiveStrategy(), "mrnf");
        EXPECT_EQ(manager.getActiveParams().strategy, "mrnf");
        EXPECT_EQ(manager.getActiveParams().iterations,
                  lfs::core::param::OptimizationParameters::mrnf_defaults().iterations);

        const auto& dataset = manager.getDatasetConfig();
        EXPECT_TRUE(dataset.data_path.empty());
        EXPECT_TRUE(dataset.output_path.empty());
        EXPECT_EQ(dataset.images, "images");
        EXPECT_EQ(dataset.resize_factor, -1);
        EXPECT_EQ(dataset.max_width, 3840);
        EXPECT_TRUE(dataset.loading_params.use_cpu_memory);
    }

    TEST(ParameterManagerTest, PpispAutoControllerUsesPlannedTotalIterations) {
        auto params = lfs::core::param::OptimizationParameters::mrnf_defaults();
        params.ppisp_use_controller = true;
        params.iterations = 10'000;
        params.enable_sparsity = true;
        params.popspa_sparsify_steps = 10'000;
        params.popspa_refine_steps = 5'000;

        EXPECT_EQ(params.resolved_total_iterations(), 25'000);
        EXPECT_EQ(lfs::core::param::SchedulePolicy(params).ppisp_controller_start, 20'000);
    }

    TEST(ParameterManagerTest, PpispAutoControllerTracksImageScaledSchedule) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        const auto check = [&](const std::string_view strategy, const size_t iterations, const int activation) {
            SCOPED_TRACE(strategy);
            const auto& params = manager.getCurrentParams(strategy);
            EXPECT_EQ(params.iterations, iterations);
            EXPECT_EQ(params.ppisp_controller_activation_step, -1);
            EXPECT_EQ(lfs::core::param::SchedulePolicy(params).ppisp_controller_start, activation);
        };
        manager.autoScaleSteps(300);
        check("mrnf", 16'000, 13'600);
        check("mcmc", 30'000, 25'000);
        manager.autoScaleSteps(600);
        check("mrnf", 24'300, 20'655);
        check("mcmc", 60'000, 50'000);
        manager.autoScaleSteps(900);
        check("mrnf", 30'900, 26'265);
        check("mcmc", 90'000, 75'000);
    }

    TEST(ParameterManagerTest,
         PendingProjectRestoreChangesOnlyRoleQualifiedManagerState) {
        lfs::vis::ParameterManager source;
        ASSERT_TRUE(source.ensureLoaded());
        auto captured = source.capturePendingProjectState();
        ASSERT_TRUE(captured) << captured.error().user_message();
        captured->active_strategy = "igs+";
        captured->mcmc_current.iterations = 101;
        captured->mrnf_current.iterations = 202;
        captured->igs_current.iterations = 303;
        captured->dataset.images = "images_project";
        captured->dataset.centralize_dataset = "pointcloud";

        lfs::vis::ParameterManager target;
        ASSERT_TRUE(target.ensureLoaded());
        target.markDirty();
        auto restored = target.restorePendingProjectState(*captured);
        ASSERT_TRUE(restored) << restored.error().user_message();
        EXPECT_EQ(target.getActiveStrategy(), "igs+");
        EXPECT_EQ(target.getCurrentParams("mcmc").iterations, 101u);
        EXPECT_EQ(target.getCurrentParams("mrnf").iterations, 202u);
        EXPECT_EQ(target.getCurrentParams("igs+").iterations, 303u);
        EXPECT_EQ(target.getDatasetConfig().images, "images_project");
        EXPECT_FALSE(target.consumeDirty());

        auto invalid = *captured;
        invalid.mcmc_current =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        auto rejected = target.restorePendingProjectState(invalid);
        EXPECT_FALSE(rejected);
        EXPECT_EQ(target.getCurrentParams("mcmc").iterations, 101u);
    }

    TEST(ParameterManagerTest, ProjectResumeRetainsAutomaticCapacityValues) {
        lfs::vis::ParameterManager source;
        ASSERT_TRUE(source.ensureLoaded());
        source.modifyActiveParams([](auto& params) {
            params.max_cap = 1'000'000;
            params.grow_fraction = -1.0f;
            params.shs_lr = -1.0f;
        });
        auto captured = source.capturePendingProjectState();
        ASSERT_TRUE(captured) << captured.error().user_message();

        lfs::vis::ParameterManager resumed;
        ASSERT_TRUE(resumed.ensureLoaded());
        auto restored = resumed.restorePendingProjectState(*captured);
        ASSERT_TRUE(restored) << restored.error().user_message();
        auto params = resumed.copyActiveParams();
        EXPECT_FLOAT_EQ(params.grow_fraction, -1.0f);
        EXPECT_FLOAT_EQ(params.shs_lr, -1.0f);

        params.resolve_mrnf_capacity_defaults();
        EXPECT_NEAR(params.grow_fraction, 0.0758f, 1.0e-7f);
        EXPECT_FLOAT_EQ(params.shs_lr, 0.005f);
    }

    TEST(ParameterValidationTest, RejectsCrashProneIterationAndNumericValues) {
        lfs::core::param::OptimizationParameters params;
        EXPECT_TRUE(params.validate().empty());
        EXPECT_TRUE(lfs::core::param::OptimizationParameters::mcmc_defaults().validate().empty());
        EXPECT_TRUE(lfs::core::param::OptimizationParameters::mrnf_defaults().validate().empty());
        EXPECT_TRUE(lfs::core::param::OptimizationParameters::igs_plus_defaults().validate().empty());

        params.refine_every = 0;
        EXPECT_NE(params.validate().find("refine_every"), std::string::npos);
        params = {};
        params.reset_every = 0;
        EXPECT_NE(params.validate().find("reset_every"), std::string::npos);
        params = {};
        params.sh_degree_interval = 0;
        EXPECT_NE(params.validate().find("sh_degree_interval"), std::string::npos);
        params = {};
        params.morton_reorder_interval = 0;
        EXPECT_TRUE(params.validate().empty());
        params.morton_reorder_interval = 5000;
        EXPECT_TRUE(params.validate().empty());
        params = {};
        params.start_refine = 10;
        params.stop_refine = 9;
        EXPECT_NE(params.validate().find("start_refine"), std::string::npos);
        params = {};
        params.bounds_percentile = std::numeric_limits<float>::quiet_NaN();
        EXPECT_NE(params.validate().find("bounds_percentile"), std::string::npos);
        params = {};
        params.means_lr = std::numeric_limits<float>::infinity();
        EXPECT_NE(params.validate().find("means_lr"), std::string::npos);
        params = {};
        params.cropbox_lr_scale = std::numeric_limits<float>::quiet_NaN();
        EXPECT_NE(params.validate().find("cropbox_lr_scale"), std::string::npos);
        params.cropbox_lr_scale = -0.1f;
        EXPECT_NE(params.validate().find("cropbox_lr_scale"), std::string::npos);
        params.cropbox_lr_scale = 1.1f;
        EXPECT_NE(params.validate().find("cropbox_lr_scale"), std::string::npos);
        params = {};
        params.cropbox_loss_weight = std::numeric_limits<float>::quiet_NaN();
        EXPECT_NE(params.validate().find("cropbox_loss_weight"), std::string::npos);
        params.cropbox_loss_weight = -0.1f;
        EXPECT_NE(params.validate().find("cropbox_loss_weight"), std::string::npos);
        params.cropbox_loss_weight = 1.1f;
        EXPECT_NE(params.validate().find("cropbox_loss_weight"), std::string::npos);
    }

    // Catches a short schedule (e.g. --iter 30) rounding an interval to zero, which validation rejects.
    TEST(ParameterValidationTest, ShortScheduleKeepsIntervalsAtLeastOneStep) {
        for (auto params : {lfs::core::param::OptimizationParameters::mcmc_defaults(),
                            lfs::core::param::OptimizationParameters::mrnf_defaults(),
                            lfs::core::param::OptimizationParameters::igs_plus_defaults()}) {
            params.scale_steps(3.0f / static_cast<float>(params.iterations));
            EXPECT_EQ(params.iterations, 3u);
            EXPECT_EQ(params.refine_every, 1u);
            EXPECT_EQ(params.reset_every, 1u);
            EXPECT_EQ(params.sh_degree_interval, 1u);
            EXPECT_TRUE(params.validate().empty()) << params.validate();
        }
    }

    TEST(ParameterValidationTest, CropBoxLrScaleJsonIsBackwardCompatible) {
        lfs::core::param::OptimizationParameters params;
        params.cropbox_lr_scale = 0.35f;
        auto json = params.to_json();

        EXPECT_FLOAT_EQ(json.at("cropbox_lr_scale").get<float>(), 0.35f);
        EXPECT_FLOAT_EQ(
            lfs::core::param::OptimizationParameters::from_json(json).cropbox_lr_scale,
            0.35f);

        json.erase("cropbox_lr_scale");
        EXPECT_FLOAT_EQ(
            lfs::core::param::OptimizationParameters::from_json(json).cropbox_lr_scale,
            0.1f);
    }

    TEST(ParameterValidationTest, CropBoxLossWeightJsonIsBackwardCompatible) {
        lfs::core::param::OptimizationParameters params;
        params.cropbox_loss_weight = 0.45f;
        auto json = params.to_json();

        EXPECT_FLOAT_EQ(json.at("cropbox_loss_weight").get<float>(), 0.45f);
        EXPECT_FLOAT_EQ(
            lfs::core::param::OptimizationParameters::from_json(json).cropbox_loss_weight,
            0.45f);

        json.erase("cropbox_loss_weight");
        EXPECT_FLOAT_EQ(
            lfs::core::param::OptimizationParameters::from_json(json).cropbox_loss_weight,
            0.1f);
    }

    TEST(ParameterValidationTest, RejectsDatasetCadenceAndOddVideoDimensions) {
        lfs::core::param::TrainingParameters params;
        params.dataset.test_every = 0;
        EXPECT_NE(params.validate().find("test_every"), std::string::npos);

        params.dataset.test_every = 8;
        params.dataset.timelapse_every = 0;
        EXPECT_NE(params.validate().find("timelapse_every"), std::string::npos);

        params.dataset.timelapse_every = 50;
        params.render_path = lfs::core::param::RenderPathConfig{
            .width = 1919,
            .height = 1080};
        EXPECT_NE(params.validate().find("render dimensions"), std::string::npos);
    }

    TEST(ParameterManagerTest, ImageScalingMatchesPreviousValuesAcrossStrategies) {
        const auto reference = [](auto& params, const size_t count) {
            const float scaler = count <= 300 ? 1.0f : static_cast<float>(count) / 300.0f;
            const bool enabled = params.steps_scaler > 0.0f;
            const float user_scaler = enabled ? params.steps_scaler / params.image_count_scaler : 1.0f;
            const float ratio = enabled ? scaler / params.image_count_scaler : scaler;
            params.image_count_scaler = scaler;
            params.steps_scaler = user_scaler * scaler;
            if (ratio != 1.0f)
                params.scale_steps(ratio);
        };
        // MRNF too: none of these starts from the default steps, so the user chose them and they scale as before.
        for (const auto strategy : {"mcmc", "mrnf", "igs+"}) {
            for (const float factor : {-1.0f, 0.0f, 0.5f, 1.0f, 1.1f, 2.0f}) {
                for (const size_t count : {185u, 301u, 600u, 901u}) {
                    SCOPED_TRACE(std::format("{} {} {}", strategy, factor, count));
                    lfs::vis::ParameterManager manager;
                    ASSERT_TRUE(manager.ensureLoaded());
                    manager.setActiveStrategy(strategy);
                    auto& params = manager.getActiveParams();
                    params.steps_scaler = factor;
                    params.image_count_scaler = 2.0f;
                    auto expected = params;
                    for (const size_t next : {count, count, size_t{300}, count}) {
                        reference(expected, next);
                        manager.autoScaleSteps(next);
                        EXPECT_EQ(params.to_json(), expected.to_json());
                        EXPECT_EQ(params.image_count_scaler, expected.image_count_scaler);
                        EXPECT_EQ(params.steps_scaler, expected.steps_scaler);
                    }
                }
            }
        }
    }

    TEST(ParameterManagerTest, IncrementalCameraReductionsDoNotAccumulateScalingDrift) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.autoScaleSteps(1200);

        const auto& mrnf = manager.getCurrentParams("mrnf");
        const auto& mcmc = manager.getCurrentParams("mcmc");
        const float user_scaler = mcmc.steps_scaler / mcmc.image_count_scaler;
        EXPECT_EQ(mrnf.iterations, 36'800u);
        for (size_t count = 1199; count >= 1000; --count) {
            manager.autoScaleSteps(count);
            EXPECT_EQ(mcmc.iterations, 100 * count) << count;
            EXPECT_EQ(mrnf.iterations, lfs::core::param::automatic_mrnf_target_iterations(count)) << count;
        }

        manager.autoScaleSteps(500);
        EXPECT_EQ(mcmc.iterations, 50'000u);
        EXPECT_FLOAT_EQ(mcmc.image_count_scaler, 500.0f / 300.0f);
        EXPECT_FLOAT_EQ(mcmc.steps_scaler, user_scaler * mcmc.image_count_scaler);
        auto fresh = lfs::core::param::OptimizationParameters::mrnf_defaults();
        fresh.apply_automatic_schedule(500);
        EXPECT_EQ(mrnf.to_json(), fresh.to_json());
    }

    TEST(ParameterManagerTest, EditedStepsMoveWithTheAutomaticSchedule) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.autoScaleSteps(300);
        manager.modifyActiveParams([](auto& params) { params.stop_refine = 10'000; });
        EXPECT_TRUE(manager.copyActiveParams().fast_schedule);
        manager.autoScaleSteps(600);
        auto params = manager.copyActiveParams();
        EXPECT_TRUE(params.fast_schedule);
        EXPECT_EQ(params.iterations, 24'300u);
        EXPECT_EQ(params.stop_refine, 15'188u); // 10,000 of 16,000 steps
        EXPECT_EQ(params.refine_every, 145u);

        // A typed iteration count is kept and takes the run back to the classic schedule for good.
        manager.modifyActiveParams([](auto& active) { active.iterations = 24'000; });
        params = manager.copyActiveParams();
        EXPECT_FALSE(params.fast_schedule);
        EXPECT_EQ(params.iterations, 24'000u);
        EXPECT_EQ(params.refine_every, 326u);
        manager.autoScaleSteps(300);
        params = manager.copyActiveParams();
        EXPECT_FALSE(params.fast_schedule);
        EXPECT_EQ(params.iterations, 12'000u);
        EXPECT_EQ(params.refine_every, 163u);
    }

    TEST(ParameterManagerTest, TypingTheClassicCountKeepsTheClassicSchedule) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.autoScaleSteps(300);
        ASSERT_EQ(manager.copyActiveParams().iterations, 16'000u);
        manager.modifyActiveParams([](auto& params) { params.iterations = 30'000; });
        manager.autoScaleSteps(300); // what starting a run does
        auto params = manager.copyActiveParams();
        EXPECT_FALSE(params.fast_schedule);
        EXPECT_EQ(params.iterations, 30'000u);
        manager.autoScaleSteps(302);
        params = manager.copyActiveParams();
        EXPECT_FALSE(params.fast_schedule);
        EXPECT_EQ(params.training_schedule, "linear");
        EXPECT_EQ(params.iterations, 30'200u);

        // The typed count chose the linear schedule, so only choosing the fast one ends it.
        manager.releaseImportedSteps();
        manager.autoScaleSteps(300);
        params = manager.copyActiveParams();
        EXPECT_FALSE(params.fast_schedule);
        EXPECT_EQ(params.iterations, 30'000u);
        manager.setTrainingSchedule("fast");
        params = manager.copyActiveParams();
        EXPECT_TRUE(params.fast_schedule);
        EXPECT_EQ(params.iterations, 16'000u);
    }

    TEST(ParameterManagerTest, SettingTheScheduleSwitchesTheStepsBothWays) {
        for (const auto [views, fast_iterations, linear_iterations] :
             {std::array<size_t, 3>{300, 16'000, 30'000}, std::array<size_t, 3>{600, 24'300, 60'000}}) {
            SCOPED_TRACE(views);
            lfs::vis::ParameterManager manager;
            ASSERT_TRUE(manager.ensureLoaded());
            manager.autoScaleSteps(views);
            const auto fast = manager.copyActiveParams();
            ASSERT_TRUE(fast.fast_schedule);
            EXPECT_EQ(fast.training_schedule, "fast");
            EXPECT_EQ(fast.iterations, fast_iterations);

            auto linear = lfs::core::param::OptimizationParameters::mrnf_defaults();
            linear.apply_classic_mrnf_schedule_defaults(static_cast<float>(views) / 300.0f);
            linear.training_schedule = "linear";
            for (const std::string_view name : {"linear", "classic"}) {
                SCOPED_TRACE(name);
                manager.setTrainingSchedule(name);
                EXPECT_EQ(manager.copyActiveParams().to_json(), linear.to_json());
                EXPECT_EQ(manager.copyActiveParams().iterations, linear_iterations);
                manager.autoScaleSteps(views); // what starting a run does
                EXPECT_EQ(manager.copyActiveParams().to_json(), linear.to_json());
                manager.setTrainingSchedule("fast");
                EXPECT_EQ(manager.copyActiveParams().to_json(), fast.to_json());
                manager.autoScaleSteps(views);
                EXPECT_EQ(manager.copyActiveParams().to_json(), fast.to_json());
            }
        }
    }

    TEST(ParameterManagerTest, TheLinearScheduleFollowsTheViewCount) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.setTrainingSchedule("linear"); // also before a dataset is open
        for (const size_t views : {300u, 600u, 1'200u, 100u, 900u, 300u}) {
            SCOPED_TRACE(views);
            manager.autoScaleSteps(views);
            const auto params = manager.copyActiveParams();
            EXPECT_EQ(params.training_schedule, "linear");
            EXPECT_FALSE(params.fast_schedule);
            EXPECT_EQ(params.iterations, 100 * std::max<size_t>(views, 300));
        }

        // The choice also outlives a time on MCMC, which never leaves its own schedule.
        manager.setActiveStrategy("mcmc");
        const auto mcmc = manager.copyActiveParams().to_json();
        manager.setTrainingSchedule("fast");
        EXPECT_EQ(manager.copyActiveParams().to_json(), mcmc);
        manager.setActiveStrategy("mrnf");
        EXPECT_EQ(manager.copyActiveParams().training_schedule, "linear");
    }

    TEST(ParameterManagerTest, SettingTheScheduleCarriesStepEditsButNoTypedCount) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.autoScaleSteps(300);
        manager.modifyActiveParams([](auto& params) { params.stop_refine = 8'000; });
        manager.setTrainingSchedule("linear");
        EXPECT_EQ(manager.copyActiveParams().iterations, 30'000u);
        EXPECT_EQ(manager.copyActiveParams().stop_refine, 15'000u);
        manager.setTrainingSchedule("fast");
        EXPECT_EQ(manager.copyActiveParams().iterations, 16'000u);
        EXPECT_EQ(manager.copyActiveParams().stop_refine, 8'000u);

        // A typed count chooses the linear schedule. Choosing the fast one drops the count.
        for (const size_t typed : {20'000u, 30'000u}) {
            SCOPED_TRACE(typed);
            manager.modifyActiveParams([typed](auto& params) { params.iterations = typed; });
            auto params = manager.copyActiveParams();
            EXPECT_EQ(params.training_schedule, "linear");
            EXPECT_FALSE(params.fast_schedule);
            EXPECT_EQ(params.iterations, typed);
            manager.autoScaleSteps(300);
            EXPECT_EQ(manager.copyActiveParams().iterations, typed);
            manager.setTrainingSchedule("fast");
            manager.autoScaleSteps(300);
            params = manager.copyActiveParams();
            EXPECT_EQ(params.training_schedule, "fast");
            EXPECT_TRUE(params.fast_schedule);
            EXPECT_EQ(params.iterations, 16'000u);
        }

        // The defaults of the session bring the fast schedule back too.
        manager.modifyActiveParams([](auto& params) { params.iterations = 20'000; });
        manager.resetToDefaults();
        manager.autoScaleSteps(300);
        EXPECT_EQ(manager.copyActiveParams().training_schedule, "fast");
        EXPECT_EQ(manager.copyActiveParams().iterations, 16'000u);
    }

    TEST(ParameterManagerTest, LidarAndSfmShareTheSelectedScheduleAndCarryStepEdits) {
        using lfs::core::param::OptimizationParameters;
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.autoScaleSteps(600);
        const auto sfm = manager.copyActiveParams();
        const auto profile = [&](const std::string_view name) {
            manager.modifyActiveParams([&](auto& p) { p.apply_training_profile(name); });
            manager.autoScaleSteps(600);
        };
        profile("lidar");
        auto lidar = OptimizationParameters::lidar_defaults();
        lidar.apply_automatic_schedule(600);
        EXPECT_EQ(manager.copyActiveParams().to_json(), lidar.to_json());
        profile("sfm");
        EXPECT_EQ(manager.copyActiveParams().to_json(), sfm.to_json());
        manager.setTrainingSchedule("linear");
        const auto linear = manager.copyActiveParams();
        profile("lidar");
        lidar.apply_training_schedule("linear");
        EXPECT_EQ(manager.copyActiveParams().to_json(), lidar.to_json());
        profile("sfm");
        EXPECT_EQ(manager.copyActiveParams().to_json(), linear.to_json());

        profile("lidar");
        manager.modifyActiveParams([](auto& p) {
            p.lidar_depth_weight = 0.002f;
            p.lidar_solid_field = false;
            p.stop_refine = 40'000;
        });
        const auto edited = manager.copyActiveParams();
        manager.setTrainingSchedule("fast");
        const auto fast = manager.copyActiveParams();
        EXPECT_EQ(fast.iterations, 24'300u);
        EXPECT_EQ(fast.stop_refine, 16'200u);
        EXPECT_FALSE(fast.lidar_solid_field);
        EXPECT_FLOAT_EQ(fast.lidar_depth_weight, 0.002f);
        manager.setTrainingSchedule("linear");
        EXPECT_EQ(manager.copyActiveParams().to_json(), edited.to_json());
    }

    TEST(ParameterManagerTest, TheFastChoiceSurvivesModesThatNeedTheLinearSteps) {
        const auto toggle = [](lfs::vis::ParameterManager& manager, const std::string_view mode, const bool on) {
            manager.modifyActiveParams([&](auto& params) {
                if (mode == "gut")
                    params.gut = on;
                else
                    params.colors_only = on;
            });
        };
        for (const std::string_view mode : {"gut", "colors only"}) {
            for (const bool fast : {true, false}) {
                SCOPED_TRACE(std::format("{} {}", mode, fast));
                lfs::vis::ParameterManager manager;
                ASSERT_TRUE(manager.ensureLoaded());
                manager.autoScaleSteps(600);
                manager.setTrainingSchedule(fast ? "fast" : "linear");
                const auto before = manager.copyActiveParams();
                const std::string label = fast ? "fast" : "linear";
                ASSERT_EQ(before.fast_schedule, fast);

                toggle(manager, mode, true);
                manager.autoScaleSteps(600);
                EXPECT_EQ(manager.copyActiveParams().training_schedule, label);
                EXPECT_FALSE(manager.copyActiveParams().fast_schedule);
                EXPECT_EQ(manager.copyActiveParams().iterations, 60'000u);
                // Another view count in between must not lose the choice either.
                manager.autoScaleSteps(300);
                EXPECT_EQ(manager.copyActiveParams().training_schedule, label);
                EXPECT_EQ(manager.copyActiveParams().iterations, 30'000u);

                toggle(manager, mode, false);
                manager.autoScaleSteps(600);
                EXPECT_EQ(manager.copyActiveParams().to_json(), before.to_json());
            }
        }

        // Chosen while GUT is on, the fast schedule starts once GUT is off.
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.autoScaleSteps(300);
        manager.setTrainingSchedule("linear");
        toggle(manager, "gut", true);
        manager.setTrainingSchedule("fast");
        EXPECT_FALSE(manager.copyActiveParams().fast_schedule);
        EXPECT_EQ(manager.copyActiveParams().iterations, 30'000u);
        toggle(manager, "gut", false);
        manager.autoScaleSteps(300);
        EXPECT_TRUE(manager.copyActiveParams().fast_schedule);
        EXPECT_EQ(manager.copyActiveParams().iterations, 16'000u);
    }

    TEST(ParameterManagerTest, SettingTheFastScheduleReleasesStepsFromOutside) {
        lfs::core::param::TrainingParameters started;
        started.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
        started.optimization.iterations = 2'500;
        started.optimization.training_schedule = "linear";
        started.cli_iterations_set = true;
        lfs::vis::ParameterManager manager;
        manager.setSessionDefaults(started);
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.copyActiveParams().iterations, 2'500u);
        EXPECT_TRUE(manager.isCliStepLocked("mrnf"));
        manager.setTrainingSchedule("linear");
        EXPECT_TRUE(manager.isCliStepLocked("mrnf"));
        EXPECT_EQ(manager.copyActiveParams().iterations, 2'500u);
        manager.setTrainingSchedule("fast");
        EXPECT_FALSE(manager.isCliStepLocked("mrnf"));
        manager.autoScaleSteps(600);
        EXPECT_TRUE(manager.copyActiveParams().fast_schedule);
        EXPECT_EQ(manager.copyActiveParams().iterations, 24'300u);

        // The steps of a config file are the user's until the user chooses a schedule.
        started.cli_iterations_set = false;
        started.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
        started.overrides.optimization_json = R"({"iterations": 30000})";
        manager.setSessionDefaults(started);
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.copyActiveParams().iterations, 60'000u);
        manager.setTrainingSchedule("fast");
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.copyActiveParams().iterations, 24'300u);
    }

    TEST(ParameterManagerTest, SettingTheScheduleAsksForReconciliation) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.autoScaleSteps(600);
        int callbacks = 0;
        manager.setAutoScheduleReconcileCallback([&] { ++callbacks; });
        auto revision = manager.scheduleRevision();
        const auto expect_reconciled = [&] {
            EXPECT_EQ(callbacks, 1);
            EXPECT_GT(manager.scheduleRevision(), revision);
            callbacks = 0;
            revision = manager.scheduleRevision();
        };
        manager.setTrainingSchedule("linear");
        expect_reconciled();
        manager.setTrainingSchedule("fast");
        expect_reconciled();

        // Setting the parameter itself moves the steps in the same way.
        manager.modifyActiveParams([](auto& params) { params.training_schedule = "linear"; });
        expect_reconciled();
        EXPECT_FALSE(manager.copyActiveParams().fast_schedule);
        EXPECT_EQ(manager.copyActiveParams().iterations, 60'000u);
        manager.modifyActiveParams([](auto& params) { params.training_schedule = "fast"; });
        expect_reconciled();
        EXPECT_TRUE(manager.copyActiveParams().fast_schedule);
        EXPECT_EQ(manager.copyActiveParams().iterations, 24'300u);

        // A name that is no schedule changes nothing.
        const auto before = manager.copyActiveParams().to_json();
        const auto serial = manager.dirtySerial();
        manager.setTrainingSchedule("quick");
        EXPECT_EQ(manager.copyActiveParams().to_json(), before);
        EXPECT_EQ(manager.dirtySerial(), serial);
        EXPECT_EQ(callbacks, 0);
    }

    TEST(ParameterManagerTest, StepScheduleUndoRestoresTheScheduleChoice) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        manager.autoScaleSteps(600);
        const auto fast = manager.copyActiveParams().to_json();
        const auto fast_state = manager.captureStepScheduleState();
        manager.setTrainingSchedule("linear");
        const auto linear = manager.copyActiveParams().to_json();
        const auto linear_state = manager.captureStepScheduleState();

        ASSERT_TRUE(manager.restoreStepScheduleStateIfMatching(linear_state, fast_state));
        EXPECT_EQ(manager.copyActiveParams().to_json(), fast);
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.copyActiveParams().to_json(), fast);
        ASSERT_TRUE(manager.restoreStepScheduleStateIfMatching(fast_state, linear_state));
        EXPECT_EQ(manager.copyActiveParams().to_json(), linear);
        EXPECT_FALSE(manager.restoreStepScheduleStateIfMatching(fast_state, linear_state));
    }

    // A project saved before the automatic schedule existed has no marker.
    TEST(ParameterManagerTest, OlderProjectWithADatasetKeepsTheClassicSchedule) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        const auto captured = manager.capturePendingProjectState();
        ASSERT_TRUE(captured);
        ASSERT_FALSE(captured->mrnf_current.fast_schedule);
        for (const bool has_dataset : {true, false}) {
            SCOPED_TRACE(has_dataset);
            auto snapshot = *captured;
            snapshot.dataset.data_path = has_dataset ? "/tmp/older-project" : "";
            ASSERT_TRUE(manager.restorePendingProjectState(snapshot));
            manager.autoScaleSteps(600);
            const auto params = manager.copyActiveParams();
            EXPECT_EQ(params.fast_schedule, !has_dataset);
            EXPECT_EQ(params.iterations, has_dataset ? 60'000u : 24'300u);
        }
    }

    TEST(AutoSchedulePolicyTest, ClipsTrainOnTheClassicSchedule) {
        lfs::core::Scene scene;
        const auto dataset = scene.addDataset("Temporal");
        const auto group = scene.addCameraGroup("Training", dataset, 100);
        for (int index = 0; index < 100; ++index)
            scene.addCamera(std::format("Observation {}", index), group,
                            make_auto_schedule_camera(index, static_cast<double>(index)));

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        lfs::vis::AutoSchedulePolicy policy;
        for (int repeat = 0; repeat < 2; ++repeat) {
            SCOPED_TRACE(repeat);
            ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene).failed());
            EXPECT_TRUE(parameters.copyActiveParams().fast_schedule);
            EXPECT_EQ(parameters.copyActiveParams().iterations, 16'000u);
            ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene, true).failed());
            EXPECT_FALSE(parameters.copyActiveParams().fast_schedule);
            EXPECT_EQ(parameters.copyActiveParams().iterations, 10'000u);
        }
    }

    TEST(AutoSchedulePolicyTest, AScheduleChosenOnAClipWaitsForAStillDataset) {
        lfs::core::Scene scene;
        const auto dataset_id = scene.addDataset("Temporal");
        const auto group = scene.addCameraGroup("Training", dataset_id, 100);
        for (int index = 0; index < 100; ++index)
            scene.addCamera(std::format("Observation {}", index), group,
                            make_auto_schedule_camera(index, static_cast<double>(index)));

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        parameters.setTrainingSchedule("linear");
        lfs::core::param::DatasetConfig dataset;
        dataset.data_path = "/tmp/schedule-on-a-clip";
        parameters.bindTrainingDataset(dataset, true);
        lfs::vis::AutoSchedulePolicy policy;
        policy.bindDataset(dataset.data_path);
        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene, true).failed());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 10'000u);

        parameters.setTrainingSchedule("fast");
        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene, true).failed());
        EXPECT_EQ(parameters.copyActiveParams().training_schedule, "fast");
        EXPECT_FALSE(parameters.copyActiveParams().fast_schedule);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 10'000u);

        dataset.data_path = "/tmp/schedule-on-still-images";
        parameters.bindTrainingDataset(dataset, false);
        policy.bindDataset(dataset.data_path);
        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene).failed());
        EXPECT_TRUE(parameters.copyActiveParams().fast_schedule);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 16'000u);
    }

    TEST(AutoSchedulePolicyTest, ProspectiveEveryThirdCameraUsesSingleScalingPath) {
        lfs::core::Scene scene;
        const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 900);
        std::vector<lfs::core::NodeId> camera_ids;
        camera_ids.reserve(900);
        for (int index = 0; index < 900; ++index) {
            camera_ids.push_back(scene.addCamera(
                std::format("Camera {}", index), group,
                make_auto_schedule_camera(index)));
        }

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        lfs::vis::AutoSchedulePolicy policy;
        ASSERT_TRUE(apply_auto_schedule(policy, parameters, scene).applied());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 30'900u);
        EXPECT_EQ(parameters.getCurrentParams("mcmc").iterations, 90'000u);
        EXPECT_EQ(parameters.copyActiveParams().ppisp_controller_activation_step, -1);
        EXPECT_EQ(lfs::core::param::SchedulePolicy(parameters.copyActiveParams()).ppisp_controller_start,
                  26'265);

        std::vector<lfs::core::Scene::CameraTrainingFlag> every_third;
        every_third.reserve(camera_ids.size());
        for (size_t index = 0; index < camera_ids.size(); ++index) {
            every_third.push_back({
                .camera_id = camera_ids[index],
                .enabled = index % 3 == 0,
            });
        }
        const auto scheduled = apply_auto_schedule(
            policy, parameters, scene, false, every_third, true);
        ASSERT_TRUE(scheduled.applied());
        ASSERT_TRUE(scene.setCameraTrainingFlags(every_third));
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 300u);

        lfs::vis::ParameterManager reference;
        ASSERT_TRUE(reference.ensureLoaded());
        reference.autoScaleSteps(300);
        for (const auto role : {"mcmc", "mrnf", "igs+"}) {
            const auto& actual = parameters.getCurrentParams(role);
            const auto& expected = reference.getCurrentParams(role);
            for (const auto& field : lfs::core::param::step_counts)
                EXPECT_EQ(actual.*field.member, expected.*field.member) << role << ':' << field.name;
            for (const auto& field : lfs::core::param::step_lists)
                EXPECT_EQ(actual.*field.member, expected.*field.member) << role << ':' << field.name;
        }
        const auto active = parameters.copyActiveParams();
        EXPECT_EQ(active.iterations, 16'000u);
        EXPECT_EQ(parameters.getCurrentParams("mcmc").iterations, 30'000u);
        EXPECT_EQ(active.ppisp_controller_activation_step, -1);
        EXPECT_EQ(lfs::core::param::SchedulePolicy(active).ppisp_controller_start, 13'600);
    }

    TEST(AutoSchedulePolicyTest, ProspectiveMaskComposesWithUserScaler) {
        lfs::core::Scene scene;
        const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 600);
        std::vector<lfs::core::Scene::CameraTrainingFlag> every_second;
        every_second.reserve(600);
        for (int index = 0; index < 600; ++index) {
            const auto id = scene.addCamera(
                std::format("Camera {}", index), group,
                make_auto_schedule_camera(index));
            every_second.push_back({.camera_id = id, .enabled = index % 2 == 0});
        }

        for (const auto [user_scaler, expected_iterations] :
             {std::pair{0.5f, size_t{15'000}}, std::pair{2.0f, size_t{60'000}}}) {
            SCOPED_TRACE(user_scaler);
            lfs::core::param::TrainingParameters source;
            source.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
            source.optimization.steps_scaler = user_scaler;
            source.optimization.apply_step_scaling();
            lfs::vis::ParameterManager parameters;
            parameters.setSessionDefaults(source);
            lfs::vis::AutoSchedulePolicy policy;
            ASSERT_TRUE(apply_auto_schedule(policy, parameters, scene).applied());
            ASSERT_TRUE(apply_auto_schedule(
                            policy, parameters, scene, false, every_second, true)
                            .applied());
            const auto active = parameters.copyActiveParams();
            EXPECT_EQ(active.iterations, expected_iterations);
            EXPECT_FLOAT_EQ(active.steps_scaler, user_scaler);
            EXPECT_FLOAT_EQ(active.image_count_scaler, 1.0f);
        }
    }

    TEST(AutoSchedulePolicyTest, UndistortedPanoramaViewsDriveTheEffectiveCount) {
        lfs::core::Scene scene;
        const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 100);
        for (int index = 0; index < 100; ++index) {
            scene.addCamera(
                std::format("Panorama {}", index), group,
                make_auto_schedule_camera(
                    index, std::nullopt, true,
                    lfs::core::CameraModelType::EQUIRECTANGULAR));
        }

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        lfs::vis::AutoSchedulePolicy policy;

        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene).failed());
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 100u);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 16'000u);

        parameters.modifyActiveParams([](auto& params) { params.undistort = true; });
        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene).failed());
        EXPECT_EQ(scene.getActiveTrainingViewCount(true), 600u);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 24'300u);
    }

    TEST(AutoSchedulePolicyTest, FailedProspectiveCommitIsAtomicAndSingleFailureResolvesLater) {
        lfs::core::Scene scene;
        const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 600);
        std::vector<lfs::core::Scene::CameraTrainingFlag> all_enabled;
        all_enabled.reserve(600);
        for (int index = 0; index < 600; ++index) {
            const auto id = scene.addCamera(
                std::format("Camera {}", index), group,
                make_auto_schedule_camera(index), index < 300);
            all_enabled.push_back({.camera_id = id, .enabled = true});
        }

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        lfs::vis::AutoSchedulePolicy policy;
        ASSERT_EQ(scene.getActiveTrainingViewCount(false), 300u);
        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene).failed());
        parameters.getCurrentParams("mrnf").iterations =
            static_cast<size_t>(std::numeric_limits<int>::max());
        const auto before = parameters.getCurrentParams("mrnf").to_json();
        const auto policy_generation = policy.generation();

        auto failed = policy.prepare(
            parameters, scene,
            {.eligible = true,
             .mask_will_change = true,
             .mask_overrides = all_enabled});
        ASSERT_EQ(failed.outcome(), lfs::vis::AutoSchedulePolicy::Outcome::Failed);
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 300u);
        EXPECT_EQ(parameters.getCurrentParams("mrnf").to_json(), before);
        EXPECT_EQ(policy.generation(), policy_generation);
        EXPECT_TRUE(policy.unresolvedError().empty());

        ASSERT_TRUE(scene.setCameraTrainingFlags(all_enabled));
        auto unresolved = policy.recordFailure(std::move(failed));
        EXPECT_TRUE(unresolved.failed());
        EXPECT_FALSE(policy.unresolvedError().empty());
        parameters.getCurrentParams("mrnf").iterations = 16'000;
        const auto repaired = apply_auto_schedule(policy, parameters, scene);
        EXPECT_FALSE(repaired.failed()) << repaired.error;
        EXPECT_TRUE(policy.unresolvedError().empty());
        EXPECT_EQ(parameters.getCurrentParams("mrnf").iterations, 24'300u);
    }

    TEST(AutoSchedulePolicyTest, EligibilityLocksPreserveTheSchedule) {
        lfs::core::Scene scene;
        const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 600);
        for (int index = 0; index < 600; ++index)
            scene.addCamera(std::format("Camera {}", index), group,
                            make_auto_schedule_camera(index));

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        lfs::vis::AutoSchedulePolicy policy;

        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene).failed());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 24'300u);
        const auto eligible_params = parameters.copyActiveParams().to_json();
        const auto eligible_generation = policy.generation();
        // TrainerManager maps Running, Paused, and Finished to eligible=false.
        for (const auto state : {"running", "paused", "finished"}) {
            SCOPED_TRACE(state);
            const auto ineligible = policy.prepare(
                parameters, scene,
                {.eligible = false});
            EXPECT_EQ(ineligible.outcome(),
                      lfs::vis::AutoSchedulePolicy::Outcome::Skipped);
            EXPECT_EQ(parameters.copyActiveParams().to_json(), eligible_params);
            EXPECT_EQ(policy.generation(), eligible_generation);
        }

        policy.setLocked(false);
        EXPECT_EQ(apply_auto_schedule(policy, parameters, scene).outcome,
                  lfs::vis::AutoSchedulePolicy::Outcome::Skipped);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 24'300u);

        policy.setLocked(true);
        policy.setStaticManualOverride(true);
        EXPECT_EQ(apply_auto_schedule(policy, parameters, scene).outcome,
                  lfs::vis::AutoSchedulePolicy::Outcome::Skipped);
        policy.setStaticManualOverride(false);
        auto ineligible = policy.prepare(
            parameters, scene,
            {.eligible = false});
        EXPECT_EQ(ineligible.outcome(), lfs::vis::AutoSchedulePolicy::Outcome::Skipped);

        lfs::core::param::DatasetConfig dataset;
        dataset.data_path = "/tmp/temporal-auto";
        parameters.bindTrainingDataset(dataset, true);
        parameters.modifyActiveParams(
            [](auto& params) { params.iterations = 12'345; },
            std::string_view(parameters.getActiveStrategy()));
        auto temporal_camera = make_auto_schedule_camera(1000, 1.0);
        scene.addCamera("Temporal", group, std::move(temporal_camera));
        auto temporal = policy.prepare(
            parameters, scene,
            {.eligible = true,
             .temporal = true});
        EXPECT_EQ(temporal.outcome(), lfs::vis::AutoSchedulePolicy::Outcome::Skipped);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 12'345u);
    }

    TEST(AutoSchedulePolicyTest, MarkerAndStaticOverrideFollowDatasetIdentity) {
        lfs::core::Scene scene;
        const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 600);
        for (int index = 0; index < 600; ++index)
            scene.addCamera(std::format("Camera {}", index), group,
                            make_auto_schedule_camera(index));

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        lfs::vis::AutoSchedulePolicy policy;
        policy.bindDataset("/tmp/dataset-a");
        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene).failed());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 24'300u);

        policy.setStaticManualOverride(true);
        const auto same_dataset_generation = policy.generation();
        policy.bindDataset("/tmp/dataset-a");
        EXPECT_EQ(policy.generation(), same_dataset_generation);
        EXPECT_TRUE(policy.staticManualOverride());
        EXPECT_EQ(apply_auto_schedule(policy, parameters, scene).outcome,
                  lfs::vis::AutoSchedulePolicy::Outcome::Skipped);

        policy.setStaticManualOverride(false);
        EXPECT_EQ(apply_auto_schedule(policy, parameters, scene).outcome,
                  lfs::vis::AutoSchedulePolicy::Outcome::Unchanged);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 24'300u);

        // Replacing presets at the same camera count invalidates the cached marker.
        parameters.resetToDefaults();
        EXPECT_EQ(parameters.copyActiveParams().iterations, 30'000u);
        ASSERT_TRUE(apply_auto_schedule(policy, parameters, scene).applied());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 24'300u);

        policy.setStaticManualOverride(true);
        const auto before_dataset_change = policy.generation();
        policy.bindDataset("/tmp/dataset-b");
        EXPECT_GT(policy.generation(), before_dataset_change);
        EXPECT_FALSE(policy.staticManualOverride());
        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene).failed());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 24'300u);

        parameters.resetToDefaults();
        policy.setStaticManualOverride(true);
        policy.clearSession();
        EXPECT_FALSE(policy.staticManualOverride());
        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene).failed());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 24'300u);
    }

    TEST(AutoSchedulePolicyTest, ConfigImportAndPresetReplacementInvalidateCachedMarker) {
        lfs::core::Scene scene;
        const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 900);
        for (int index = 0; index < 900; ++index)
            scene.addCamera(std::format("Camera {}", index), group,
                            make_auto_schedule_camera(index));

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        lfs::vis::AutoSchedulePolicy policy;
        ASSERT_TRUE(apply_auto_schedule(policy, parameters, scene).applied());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 30'900u);
        EXPECT_EQ(apply_auto_schedule(policy, parameters, scene).outcome,
                  lfs::vis::AutoSchedulePolicy::Outcome::Unchanged);

        const auto temp_dir = std::filesystem::temp_directory_path() /
                              std::format("lfs-auto-schedule-config-{}", std::chrono::steady_clock::now().time_since_epoch().count());
        std::filesystem::create_directories(temp_dir);
        const auto config_path = temp_dir / "config.json";
        {
            auto fresh = lfs::core::param::OptimizationParameters::mrnf_defaults();
            fresh.iterations = 30'000;
            fresh.steps_scaler = 1.0f;
            fresh.image_count_scaler = 1.0f;
            std::ofstream out(config_path);
            out << fresh.to_json().dump(2);
        }
        const auto imported = parameters.importConfigFile(config_path, false, false);
        std::filesystem::remove_all(temp_dir);
        ASSERT_TRUE(imported) << imported.error().detail();
        EXPECT_EQ(parameters.copyActiveParams().iterations, 30'000u);

        // The file spells the steps out, so they count as the user's.
        const auto after_import = apply_auto_schedule(policy, parameters, scene);
        EXPECT_TRUE(after_import.applied());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 90'000u);
        EXPECT_FLOAT_EQ(parameters.copyActiveParams().image_count_scaler, 3.0f);

        auto fresh_mcmc = lfs::core::param::OptimizationParameters::mcmc_defaults();
        parameters.importParams(fresh_mcmc);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 30'000u);
        const auto after_import_params = apply_auto_schedule(policy, parameters, scene);
        EXPECT_TRUE(after_import_params.applied());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 90'000u);
    }

    TEST(ParameterManagerTest, StrategySwitchWithDifferentUndistortTriggersReconcileCallback) {
        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        parameters.setActiveStrategy("mrnf");
        parameters.getCurrentParams("mrnf").undistort = false;
        parameters.getCurrentParams("mcmc").undistort = true;

        int callback_count = 0;
        parameters.setAutoScheduleReconcileCallback([&] { ++callback_count; });
        const auto before_rev = parameters.scheduleRevision();

        parameters.modifyActiveParams([&](auto&) {
            parameters.setActiveStrategy("mcmc");
        });

        EXPECT_EQ(parameters.getActiveStrategy(), "mcmc");
        EXPECT_GT(parameters.scheduleRevision(), before_rev);
        EXPECT_EQ(callback_count, 1);
    }

    TEST(AutoSchedulePolicyTest, UnlockingAutoClearsObsoleteAutomaticValidationError) {
        lfs::core::Scene scene;
        const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 600);
        for (int index = 0; index < 600; ++index)
            scene.addCamera(std::format("Camera {}", index), group,
                            make_auto_schedule_camera(index));

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        parameters.getCurrentParams("mrnf").iterations =
            static_cast<size_t>(std::numeric_limits<int>::max());
        lfs::vis::AutoSchedulePolicy policy;
        const auto failed = apply_auto_schedule(policy, parameters, scene);
        ASSERT_TRUE(failed.failed());
        ASSERT_FALSE(policy.unresolvedError().empty());

        policy.setLocked(false);
        EXPECT_FALSE(policy.clearUnresolvedErrorIfObsolete(true, false));
        EXPECT_FALSE(policy.unresolvedError().empty());

        EXPECT_TRUE(policy.clearUnresolvedErrorIfObsolete(true, true));
        EXPECT_TRUE(policy.unresolvedError().empty());
    }

    TEST(AutoSchedulePolicyTest, StaticManualOverrideBlocksCountChangesUntilRelock) {
        lfs::core::Scene scene;
        const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 600);
        for (int index = 0; index < 300; ++index)
            scene.addCamera(std::format("Camera {}", index), group,
                            make_auto_schedule_camera(index));

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        lfs::vis::AutoSchedulePolicy policy;
        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene).failed());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 16'000u);

        policy.setStaticManualOverride(true);
        for (int index = 300; index < 600; ++index)
            scene.addCamera(std::format("Camera {}", index), group,
                            make_auto_schedule_camera(index));
        EXPECT_EQ(apply_auto_schedule(policy, parameters, scene).outcome,
                  lfs::vis::AutoSchedulePolicy::Outcome::Skipped);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 16'000u);

        auto relock = policy.prepare(
            parameters, scene,
            {.eligible = true,
             .force = true});
        ASSERT_EQ(relock.outcome(), lfs::vis::AutoSchedulePolicy::Outcome::Applied);
        const auto committed = policy.commit(parameters, std::move(relock));
        ASSERT_FALSE(committed.failed());
        policy.finishRelock();
        EXPECT_TRUE(policy.locked());
        EXPECT_FALSE(policy.staticManualOverride());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 24'300u);
    }

    TEST(AutoSchedulePolicyTest, TemporalManualStateIsPerStrategyAndRelockIsAtomic) {
        lfs::core::Scene scene;
        const auto dataset_id = scene.addDataset("Temporal");
        const auto group = scene.addCameraGroup("Training", dataset_id, 100);
        for (int index = 0; index < 100; ++index) {
            scene.addCamera(
                std::format("Observation {}", index), group,
                make_auto_schedule_camera(index, static_cast<double>(index)));
        }

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        lfs::core::param::DatasetConfig dataset;
        dataset.data_path = "/tmp/temporal-strategies";
        parameters.bindTrainingDataset(dataset, true);
        lfs::vis::AutoSchedulePolicy policy;
        policy.bindDataset(dataset.data_path);
        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene, true).failed());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 10'000u);

        parameters.modifyActiveParams(
            [](auto& params) { params.iterations = 12'345; },
            std::string_view("mrnf"));
        EXPECT_TRUE(parameters.temporalAutoManual());
        parameters.setActiveStrategy("mcmc");
        EXPECT_FALSE(parameters.temporalAutoManual());
        parameters.modifyActiveParams(
            [](auto& params) { params.iterations = 7'777; },
            std::string_view("mcmc"));
        EXPECT_TRUE(parameters.temporalAutoManual());
        parameters.setActiveStrategy("mrnf");
        EXPECT_TRUE(parameters.temporalAutoManual());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 12'345u);

        policy.setLocked(false);
        parameters.modifyActiveParams([](auto& params) { params.max_cap = -1; });
        auto failed = policy.prepare(
            parameters, scene,
            {.eligible = true,
             .temporal = true,
             .resume_manual = true,
             .force = true});
        ASSERT_EQ(failed.outcome(), lfs::vis::AutoSchedulePolicy::Outcome::Failed);
        ASSERT_TRUE(policy.recordFailure(std::move(failed)).failed());
        EXPECT_FALSE(policy.locked());
        EXPECT_TRUE(parameters.temporalAutoManual());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 12'345u);

        parameters.modifyActiveParams(
            [](auto& params) { params.max_cap = 1'000'000; });
        auto relock = policy.prepare(
            parameters, scene,
            {.eligible = true,
             .temporal = true,
             .resume_manual = true,
             .force = true});
        ASSERT_EQ(relock.outcome(), lfs::vis::AutoSchedulePolicy::Outcome::Applied);
        ASSERT_FALSE(policy.commit(parameters, std::move(relock)).failed());
        policy.finishRelock();
        EXPECT_TRUE(policy.locked());
        EXPECT_FALSE(parameters.temporalAutoManual());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 10'000u);

        parameters.setActiveStrategy("mcmc");
        EXPECT_TRUE(parameters.temporalAutoManual());
        EXPECT_EQ(parameters.copyActiveParams().iterations, 7'777u);
    }

    TEST(AutoSchedulePolicyTest, TemporalMarkerUsesTrainingGenerationAtEqualCameraCount) {
        lfs::core::Scene scene;
        const auto dataset = scene.addDataset("Temporal");
        const auto group = scene.addCameraGroup("Training", dataset, 101);
        std::vector<lfs::core::NodeId> camera_ids;
        camera_ids.reserve(101);
        for (int index = 0; index < 101; ++index) {
            const double capture_time = index == 100 ? 0.0 : static_cast<double>(index);
            camera_ids.push_back(scene.addCamera(
                std::format("Observation {}", index), group,
                make_auto_schedule_camera(index, capture_time), index != 99));
        }

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        lfs::vis::AutoSchedulePolicy policy;
        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene, true).failed());
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 100u);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 9'900u);

        const auto marker_generation = policy.generation();
        const auto training_generation = scene.cameraTrainingGeneration();
        scene.syncTrainingModelTopology(17);
        EXPECT_EQ(scene.cameraTrainingGeneration(), training_generation);
        EXPECT_EQ(apply_auto_schedule(policy, parameters, scene, true).outcome,
                  lfs::vis::AutoSchedulePolicy::Outcome::Unchanged);
        EXPECT_EQ(policy.generation(), marker_generation);

        const std::array swapped{
            lfs::core::Scene::CameraTrainingFlag{
                .camera_id = camera_ids[99],
                .enabled = true},
            lfs::core::Scene::CameraTrainingFlag{
                .camera_id = camera_ids[100],
                .enabled = false},
        };
        ASSERT_FALSE(apply_auto_schedule(
                         policy, parameters, scene, true, swapped, true)
                         .failed());
        ASSERT_TRUE(scene.setCameraTrainingFlags(swapped));
        EXPECT_EQ(scene.getActiveTrainingViewCount(false), 100u);
        EXPECT_EQ(scene.cameraTrainingGeneration(), training_generation + 1);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 10'000u);
    }

    TEST(AutoSchedulePolicyTest, CliAbsoluteStepLockSurvivesPolicyReconciliation) {
        lfs::core::Scene scene;
        const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 600);
        for (int index = 0; index < 600; ++index)
            scene.addCamera(std::format("Camera {}", index), group,
                            make_auto_schedule_camera(index));

        lfs::core::param::TrainingParameters cli;
        cli.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
        cli.optimization.iterations = 12'345;
        cli.cli_step_values_set = true;
        lfs::vis::ParameterManager parameters;
        parameters.setSessionDefaults(cli);
        const auto before = parameters.copyActiveParams().to_json();
        lfs::vis::AutoSchedulePolicy policy;

        ASSERT_FALSE(apply_auto_schedule(policy, parameters, scene).failed());
        EXPECT_EQ(parameters.copyActiveParams().to_json(), before);
    }

    TEST(AutoSchedulePolicyTest, TemporalPartialMaskUsesRemainingDistinctCaptureTimes) {
        lfs::core::Scene scene;
        const auto dataset = scene.addDataset("Temporal");
        const auto group = scene.addCameraGroup("Training", dataset, 100);
        std::vector<lfs::core::Scene::CameraTrainingFlag> first_half;
        first_half.reserve(100);
        for (int index = 0; index < 100; ++index) {
            const auto id = scene.addCamera(
                std::format("Observation {}", index), group,
                make_auto_schedule_camera(index, static_cast<double>(index)));
            first_half.push_back({.camera_id = id, .enabled = index < 50});
        }

        lfs::vis::ParameterManager parameters;
        ASSERT_TRUE(parameters.ensureLoaded());
        lfs::vis::AutoSchedulePolicy policy;
        auto initial = apply_auto_schedule(policy, parameters, scene, true);
        ASSERT_FALSE(initial.failed()) << initial.error;
        EXPECT_EQ(parameters.copyActiveParams().iterations, 10'000u);

        auto reduced = apply_auto_schedule(
            policy, parameters, scene, true, first_half, true);
        ASSERT_FALSE(reduced.failed()) << reduced.error;
        ASSERT_TRUE(scene.setCameraTrainingFlags(first_half));
        const auto times = scene.getProspectiveTrainingCaptureTimes();
        ASSERT_TRUE(times);
        EXPECT_EQ(times->size(), 50u);
        EXPECT_EQ(parameters.copyActiveParams().iterations, 6'000u);
    }

    TEST(ParameterManagerTest, RestoredImageScalingKeepsCleanBaselineAndRealChangesDirty) {
        for (const size_t camera_count : {185u, 300u, 600u, 901u}) {
            SCOPED_TRACE(camera_count);
            lfs::vis::ParameterManager source;
            ASSERT_TRUE(source.ensureLoaded());
            source.autoScaleSteps(camera_count);
            const auto snapshot = source.capturePendingProjectState();
            ASSERT_TRUE(snapshot);
            lfs::vis::ParameterManager restored;
            ASSERT_TRUE(restored.ensureLoaded());
            ASSERT_TRUE(restored.restorePendingProjectState(*snapshot));
            const auto serial = restored.dirtySerial();
            const auto before = restored.getActiveParams().to_json();
            restored.autoScaleSteps(camera_count);
            EXPECT_EQ(restored.getActiveParams().to_json(), before);
            EXPECT_FALSE(restored.isDirty());
            EXPECT_EQ(restored.dirtySerial(), serial);

            restored.modifyActiveParams([](auto& params) { ++params.iterations; });
            EXPECT_TRUE(restored.isDirty());
            const auto edited_serial = restored.dirtySerial();
            restored.autoScaleSteps(camera_count);
            EXPECT_TRUE(restored.isDirty());
            EXPECT_EQ(restored.dirtySerial(), edited_serial);

            ASSERT_TRUE(restored.restorePendingProjectState(*snapshot));
            restored.autoScaleSteps(camera_count + 600);
            EXPECT_TRUE(restored.isDirty());
            EXPECT_GT(restored.dirtySerial(), edited_serial);
        }
    }

    // Catches auto-scale replacing the user's factor instead of multiplying it.
    TEST(ParameterManagerTest, ImageScalingComposesWithUserScaling) {
        lfs::vis::ParameterManager manager;
        lfs::core::param::TrainingParameters params;
        params.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
        params.optimization.steps_scaler = 0.5f;
        params.optimization.apply_step_scaling();
        manager.setSessionDefaults(params);
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.getActiveParams().iterations, 30000u);
        EXPECT_FLOAT_EQ(manager.getActiveParams().steps_scaler, 1.f);
        EXPECT_FLOAT_EQ(manager.getActiveParams().image_count_scaler, 2.f);
        const auto scaled = manager.getActiveParams().to_json();
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.getActiveParams().to_json(), scaled);
        manager.autoScaleSteps(300);
        EXPECT_EQ(manager.getActiveParams().iterations, 15000u);
        EXPECT_FLOAT_EQ(manager.getActiveParams().steps_scaler, 0.5f);
        EXPECT_FLOAT_EQ(manager.getActiveParams().image_count_scaler, 1.f);
    }

    // Catches the command-line lock being lost on reset or replace-load, or never released.
    TEST(ParameterManagerTest, CliIterationLockSurvivesResetAndReplaceLoad) {
        lfs::vis::ParameterManager manager;
        lfs::core::param::TrainingParameters params;
        params.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
        params.optimization.strategy = "mnrf";
        params.optimization.iterations = 2500;
        params.cli_iterations_set = true;
        manager.setSessionDefaults(params);
        const auto seeded = manager.getActiveParams().to_json();
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.getActiveParams().to_json(), seeded);
        EXPECT_EQ(manager.getCurrentParams("mcmc").iterations,
                  2 * lfs::core::param::OptimizationParameters::mcmc_defaults().iterations);
        manager.modifyActiveParams([](auto& opt) { opt.iterations = 999; });
        manager.resetToDefaults();
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.getActiveParams().to_json(), seeded);
        const auto captured = manager.capturePendingProjectState();
        ASSERT_TRUE(captured);
        manager.clearSession();
        manager.installValidatedPendingProjectState(*captured);
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.getActiveParams().to_json(), seeded);
        manager.clearSession();
        manager.autoScaleSteps(600);
        EXPECT_TRUE(manager.getActiveParams().fast_schedule);
        EXPECT_EQ(manager.getActiveParams().iterations, 24'300u);
    }

    // Catches a lock that outlives imports or is read back from a project file.
    TEST(ParameterManagerTest, ImportsAndParsedProjectClearCliStepLock) {
        lfs::vis::ParameterManager manager;
        lfs::core::param::TrainingParameters params;
        params.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
        params.optimization.iterations = 2500;
        params.cli_iterations_set = true;
        manager.setSessionDefaults(params);
        manager.importParams(params.optimization);
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.getActiveParams().iterations, 5000u);
        manager.setSessionDefaults(params);
        manager.importTrainingParams(params);
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.getActiveParams().iterations, 5000u);
        manager.setSessionDefaults(params);
        const auto captured = manager.capturePendingProjectState();
        ASSERT_TRUE(captured);
        ASSERT_TRUE(captured->cli_step_locked_strategy);
        lfs::io::project::ParametersChapter chapter;
        ASSERT_TRUE(chapter.set_snapshot(*captured));
        const auto parsed = lfs::io::project::ParametersChapter::from_bytes(chapter.to_bytes());
        ASSERT_TRUE(parsed);
        const auto snapshot = parsed->snapshot();
        ASSERT_TRUE(snapshot);
        EXPECT_FALSE(snapshot->cli_step_locked_strategy);
        manager.installValidatedPendingProjectState(*snapshot);
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.getActiveParams().iterations, 5000u);
    }

    // Catches a disabled factor (<= 0) diverging from the previous auto-scale outcome.
    TEST(ParameterManagerTest, DisabledScalingUsesImageFactorRegardlessOfPreviousImageScaling) {
        for (const float disabled : {0.f, -1.f}) {
            lfs::vis::ParameterManager manager;
            lfs::core::param::TrainingParameters params;
            params.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
            params.optimization.steps_scaler = disabled;
            params.optimization.image_count_scaler = 2.f;
            manager.setSessionDefaults(params);
            manager.autoScaleSteps(600);
            EXPECT_EQ(manager.getActiveParams().iterations, 60000u);
            EXPECT_FLOAT_EQ(manager.getActiveParams().steps_scaler, 2.f);
            EXPECT_FLOAT_EQ(manager.getActiveParams().image_count_scaler, 2.f);
        }
    }

    // Catches old projects being auto-scaled a second time on reopen.
    TEST(ParameterManagerTest, LegacyProjectImageFactorIsNotAppliedTwice) {
        lfs::vis::ParameterManager manager;
        ASSERT_TRUE(manager.ensureLoaded());
        auto captured = manager.capturePendingProjectState();
        ASSERT_TRUE(captured);
        captured->mrnf_current.scale_steps(2.f);
        captured->mrnf_current.steps_scaler = 2.f;
        lfs::io::project::ParametersChapter chapter;
        ASSERT_TRUE(chapter.set_snapshot(*captured));
        auto bytes = nlohmann::json::parse(chapter.dom().dump());
        for (auto& strategy : bytes["presets"].items()) {
            for (auto& role : strategy.value().items()) {
                role.value().erase("image_count_scaler");
                role.value().erase("image_count_scaler_total");
            }
        }
        const auto parsed = lfs::io::project::ParametersChapter::parse(bytes.dump());
        ASSERT_TRUE(parsed);
        const auto snapshot = parsed->snapshot();
        ASSERT_TRUE(snapshot);
        manager.installValidatedPendingProjectState(*snapshot);
        EXPECT_FLOAT_EQ(manager.getActiveParams().image_count_scaler, 2.f);
        const auto before = manager.getActiveParams().to_json();
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.getActiveParams().to_json(), before);
    }

    // Catches an absolute CLI step flag that auto-scale still rescales.
    TEST(ParameterManagerTest, EveryAbsoluteCliStepFlagLocksSeededStrategy) {
        const std::vector<std::vector<std::string>> cases{
            {"--sh-degree-interval", "1000"},
            {"--morton-reorder-interval", "3000"},
            {"--eval", "--eval-steps", "1000"},
        };
        for (const auto& flags : cases) {
            SCOPED_TRACE(nlohmann::json(flags).dump());
            for (const char* strategy : {"mrnf", "mcmc", "igs+"}) {
                SCOPED_TRACE(strategy);
                std::vector<const char*> argv{"LichtFeld-Studio", "--strategy", strategy, "--steps-scaler", "0.5"};
                for (const auto& flag : flags)
                    argv.push_back(flag.c_str());
                const auto parsed = lfs::core::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
                ASSERT_TRUE(parsed) << parsed.error();
                ASSERT_TRUE((*parsed)->cli_step_values_set);
                lfs::vis::ParameterManager manager;
                manager.setSessionDefaults(**parsed);
                const auto before = manager.getActiveParams().to_json();
                manager.autoScaleSteps(600);
                EXPECT_EQ(manager.getActiveParams().to_json(), before);
                manager.setActiveStrategy(strategy == std::string_view("mrnf") ? "mcmc" : "mrnf");
                EXPECT_FLOAT_EQ(manager.getActiveParams().steps_scaler, 2.f);
            }
        }
    }

    // Catches config keys being mistaken for typed CLI values.
    TEST(ParameterManagerTest, ConfigStepKeysDoNotCountAsAbsoluteCliOverrides) {
        const auto path = unique_temp_config_path();
        auto json = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
        json["steps_scaler"] = 0.5f;
        json["image_count_scaler_total"] = 0.5f;
        const auto path_text = path.string();
        for (const bool legacy : {false, true}) {
            SCOPED_TRACE(legacy);
            if (legacy) {
                json.erase("image_count_scaler");
                json.erase("image_count_scaler_total");
            }
            std::ofstream(path) << json.dump();
            const char* argv[]{"LichtFeld-Studio", "--config", path_text.c_str()};
            const auto parsed = lfs::core::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
            ASSERT_TRUE(parsed) << parsed.error();
            EXPECT_FALSE((*parsed)->cli_step_values_set);
            EXPECT_TRUE((*parsed)->overrides.has_optimization_key("iterations"));
            lfs::vis::ParameterManager manager;
            manager.setSessionDefaults(**parsed);
            manager.autoScaleSteps(600);
            EXPECT_EQ(manager.getActiveParams().iterations, legacy ? 60000u : 30000u);
            EXPECT_FLOAT_EQ(manager.getActiveParams().steps_scaler, legacy ? 2.f : 1.f);
        }
        const char* argv[]{"LichtFeld-Studio", "--config", path_text.c_str(), "--sh-degree-interval", "1000"};
        const auto parsed = lfs::core::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        lfs::vis::ParameterManager manager;
        manager.setSessionDefaults(**parsed);
        const auto before = manager.getActiveParams().to_json();
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.getActiveParams().to_json(), before);
        std::filesystem::remove(path);
    }

    // Catches --steps-scaler keeping a config's image share that its timetable no longer contains.
    TEST(ParameterManagerTest, CliStepsScalerDropsConfigImageFactor) {
        const auto path = unique_temp_config_path();
        auto json = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
        json["steps_scaler"] = 2.f;
        json["image_count_scaler"] = 2.f;
        json["image_count_scaler_total"] = 2.f;
        std::ofstream(path) << json.dump();
        const auto path_text = path.string();
        const char* argv[]{"LichtFeld-Studio", "--config", path_text.c_str(), "--steps-scaler", "0.5"};
        const auto parsed = lfs::core::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        std::filesystem::remove(path);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->optimization.iterations, 15000u);
        EXPECT_FLOAT_EQ((*parsed)->optimization.image_count_scaler, 1.f);

        lfs::vis::ParameterManager manager;
        manager.setSessionDefaults(**parsed);
        manager.autoScaleSteps(600);
        EXPECT_EQ(manager.getActiveParams().iterations, 30000u);
        EXPECT_FLOAT_EQ(manager.getActiveParams().steps_scaler, 1.f);
    }

    TEST(ParameterManagerTest, CliDataloaderSeedPropagatesToDatasetConfig) {
        for (const int seed : {0, 42, 2026}) {
            const auto seed_str = std::to_string(seed);
            const char* argv[]{"LichtFeld-Studio", "--seed", seed_str.c_str()};
            const auto parsed = lfs::core::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
            ASSERT_TRUE(parsed) << parsed.error();

            lfs::vis::ParameterManager manager;
            manager.setSessionDefaults(**parsed);
            EXPECT_EQ(manager.getDatasetConfig().dataloader_seed, seed);
            EXPECT_EQ(manager.createForDataset("/tmp/scene", "/tmp/out").dataset.dataloader_seed, seed);
        }
    }

    TEST(ParameterManagerTest, ReopenedProjectRevertsAutoIgnoreWhenLastCameraMaskRemoved) {
        lfs::vis::ParameterManager writer;
        ASSERT_TRUE(writer.ensureLoaded());
        writer.setDatasetCameraMasks({{.camera = "cam0", .file = "/tmp/mask.png"}});
        writer.syncCameraMaskAutoMode(/*has_camera_masks=*/true,
                                      /*any_dataset_file_mask=*/false,
                                      /*any_camera_has_alpha=*/false);
        ASSERT_EQ(writer.getActiveParams().mask_mode, lfs::core::param::MaskMode::Ignore);

        const auto snapshot = writer.capturePendingProjectState();
        ASSERT_TRUE(snapshot);

        // 1. Reopen on a maskless dataset and remove the last camera mask -> reverts to None.
        lfs::vis::ParameterManager reopened;
        ASSERT_TRUE(reopened.ensureLoaded());
        reopened.installValidatedPendingProjectState(*snapshot);
        ASSERT_EQ(reopened.getActiveParams().mask_mode, lfs::core::param::MaskMode::Ignore);
        reopened.setDatasetCameraMasks({});
        reopened.syncCameraMaskAutoMode(/*has_camera_masks=*/false,
                                        /*any_dataset_file_mask=*/false,
                                        /*any_camera_has_alpha=*/false);
        EXPECT_EQ(reopened.getActiveParams().mask_mode, lfs::core::param::MaskMode::None);

        // 2. Reopen on a dataset that still has dataset masks -> stays Ignore after camera mask removal.
        lfs::vis::ParameterManager reopened_with_ds_masks;
        ASSERT_TRUE(reopened_with_ds_masks.ensureLoaded());
        reopened_with_ds_masks.installValidatedPendingProjectState(*snapshot);
        reopened_with_ds_masks.setDatasetCameraMasks({});
        reopened_with_ds_masks.syncCameraMaskAutoMode(/*has_camera_masks=*/false,
                                                      /*any_dataset_file_mask=*/true,
                                                      /*any_camera_has_alpha=*/false);
        EXPECT_EQ(reopened_with_ds_masks.getActiveParams().mask_mode,
                  lfs::core::param::MaskMode::Ignore);

        // 3. Reopen when the user explicitly set Ignore -> stays Ignore after camera mask removal.
        auto explicit_snapshot = *snapshot;
        explicit_snapshot.mask_mode_explicit.fill(true);
        lfs::vis::ParameterManager reopened_explicit;
        ASSERT_TRUE(reopened_explicit.ensureLoaded());
        reopened_explicit.installValidatedPendingProjectState(explicit_snapshot);
        reopened_explicit.setDatasetCameraMasks({});
        reopened_explicit.syncCameraMaskAutoMode(/*has_camera_masks=*/false,
                                                 /*any_dataset_file_mask=*/false,
                                                 /*any_camera_has_alpha=*/false);
        EXPECT_EQ(reopened_explicit.getActiveParams().mask_mode,
                  lfs::core::param::MaskMode::Ignore);
    }

    TEST(ParameterManagerTest, MaskModeOfALoadedDatasetGoesOffWithItsLastCameraMask) {
        using lfs::core::param::MaskMode;
        lfs::core::param::DatasetConfig dataset;
        dataset.data_path = "/tmp/capture-export";
        dataset.camera_masks = {{.camera = "1", .file = "/tmp/lens1.png"}};
        for (const bool from_camera_masks : {true, false}) {
            SCOPED_TRACE(from_camera_masks ? "masked by camera masks only" : "images have masks too");
            lfs::vis::ParameterManager manager;
            ASSERT_TRUE(manager.ensureLoaded());
            manager.bindTrainingDataset(dataset, /*temporal=*/false, /*restoring_project=*/false,
                                        /*default_mask=*/true, from_camera_masks);
            ASSERT_EQ(manager.copyActiveParams().mask_mode, MaskMode::Ignore);
            manager.setDatasetCameraMasks({});
            manager.syncCameraMaskAutoMode(/*has_camera_masks=*/false, /*any_dataset_file_mask=*/!from_camera_masks,
                                           /*any_camera_has_alpha=*/false);
            EXPECT_EQ(manager.copyActiveParams().mask_mode, from_camera_masks ? MaskMode::None : MaskMode::Ignore);
        }
    }

} // namespace
