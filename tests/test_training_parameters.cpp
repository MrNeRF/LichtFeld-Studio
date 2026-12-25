/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/checkpoint_format.hpp"
#include "core/logger.hpp"
#include "core/optimization_properties.hpp"
#include "core/optimization_step_schedule.hpp"
#include "core/parameters.hpp"
#include "core/property_registry.hpp"
#include "core/schedule_policy.hpp"
#include "python/lfs/py_params.hpp"
#include "training/progress.hpp"

#include "core/checkpoint_format.hpp"
#include <algorithm>
#include <any>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using lfs::core::param::apply_explicit_training_overrides;
using lfs::core::param::OptimizationParameters;
using lfs::core::prop::PropertyMeta;
using lfs::core::prop::PropertyObjectRef;
using lfs::core::prop::PropertyRegistry;
using lfs::core::prop::PropType;

TEST(TrainingScheduleTest, ExplicitIterationLimitReportsTheResolvedMrnfCutoffs) {
    lfs::core::param::TrainingParameters params;
    params.optimization = OptimizationParameters::mrnf_defaults();
    params.optimization.headless = true;
    params.optimization.iterations = 15000;
    EXPECT_FALSE(params.mrnf_iteration_warning());
    params.cli_iterations_set = true;
    const auto message = params.mrnf_iteration_warning();
    ASSERT_TRUE(message);
    for (const char* word : {"--iter 15000", "27500", "28500", "--steps-scaler"})
        EXPECT_NE(message->find(word), std::string::npos);
    EXPECT_EQ(params.optimization.stop_refine, 28500u);
    params.optimization.iterations = 28000;
    EXPECT_TRUE(params.mrnf_iteration_warning());
    params.optimization.iterations = params.optimization.stop_refine;
    EXPECT_FALSE(params.mrnf_iteration_warning());
    params.optimization.iterations = 15000;
    params.optimization.stop_refine = 14000;
    EXPECT_FALSE(params.mrnf_iteration_warning());
    params.optimization.stop_refine = 28500;
    params.optimization.headless = false;
    EXPECT_TRUE(params.mrnf_iteration_warning());
    params.optimization = OptimizationParameters::mrnf_defaults();
    params.optimization.steps_scaler = .5f;
    params.optimization.apply_step_scaling();
    EXPECT_EQ(params.optimization.iterations, 15000u);
    EXPECT_EQ(params.optimization.stop_refine, 14250u);
    EXPECT_FALSE(params.mrnf_iteration_warning());
    params.optimization.iterations = 4000;
    params.optimization.strategy = "mcmc";
    EXPECT_FALSE(params.mrnf_iteration_warning());
}

namespace {

    PropertyMeta optimization_meta(const std::string& id) {
        auto meta = PropertyRegistry::instance().get_property("optimization", id);
        if (!meta)
            throw std::runtime_error("Missing registered optimization property: " + id);
        return *meta;
    }

    template <typename T>
    T resolved(const OptimizationParameters& source, const std::string& id) {
        return std::any_cast<T>(lfs::python::resolve_optimization_default(optimization_meta(id), source));
    }

    std::filesystem::path eval_config_path(const std::string_view filename) {
        return std::filesystem::path(PROJECT_ROOT_PATH) / "eval" / filename;
    }

    std::uint64_t frozen_config_fingerprint(const std::filesystem::path& path) {
        std::ifstream input(path, std::ios::binary);
        if (!input)
            throw std::runtime_error("Cannot read frozen config: " + path.string());

        std::uint64_t hash = 0xcbf29ce484222325ULL;
        char byte = 0;
        while (input.get(byte)) {
            if (byte == '\r')
                continue;
            hash ^= static_cast<unsigned char>(byte);
            hash *= 0x100000001b3ULL;
        }
        return hash;
    }

    std::string read_file_bytes(const std::filesystem::path& path) {
        std::ifstream input(path, std::ios::binary);
        if (!input)
            throw std::runtime_error("Cannot read fixture: " + path.string());
        return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    }

    void expect_same_value(const PropertyMeta& meta, const std::any& actual, const std::any& expected) {
        switch (meta.type) {
        case PropType::Float:
            EXPECT_FLOAT_EQ(std::any_cast<float>(actual), std::any_cast<float>(expected));
            break;
        case PropType::Int:
            EXPECT_EQ(std::any_cast<int>(actual), std::any_cast<int>(expected));
            break;
        case PropType::SizeT:
            EXPECT_EQ(std::any_cast<size_t>(actual), std::any_cast<size_t>(expected));
            break;
        case PropType::Bool:
            EXPECT_EQ(std::any_cast<bool>(actual), std::any_cast<bool>(expected));
            break;
        case PropType::String:
            EXPECT_EQ(std::any_cast<std::string>(actual), std::any_cast<std::string>(expected));
            break;
        case PropType::Enum:
            EXPECT_EQ(std::any_cast<int>(actual), std::any_cast<int>(expected));
            break;
        default:
            ADD_FAILURE() << "unsupported registered property type";
            break;
        }
    }

    class TrainingParametersTest : public ::testing::Test {
    protected:
        void SetUp() override {
            lfs::core::param::register_optimization_properties();
        }

        void TearDown() override {
            PropertyRegistry::instance().unregister_group("optimization");
        }
    };

    // The MRNF sentinels cross several member types and factory overrides, catching wrong-member
    // getter wiring, MRNF factory drift, and a resolver that falls back to stored constants.
    TEST_F(TrainingParametersTest, ResolvesMrnfFactorySentinels) {
        const auto defaults = OptimizationParameters::defaults_for_strategy("mrnf");

        EXPECT_FLOAT_EQ(resolved<float>(defaults, "opacity_lr"), 0.025f);
        EXPECT_EQ(resolved<int>(defaults, "max_cap"), 5'000'000);
        EXPECT_FLOAT_EQ(resolved<float>(defaults, "min_opacity"), 1.0f / 255.0f);
        EXPECT_FLOAT_EQ(resolved<float>(defaults, "opacity_reg"), 0.0f);
        auto cap_adjusted = defaults;
        cap_adjusted.max_cap = 1'000'000;
        EXPECT_NEAR(resolved<float>(cap_adjusted, "grow_fraction"), 0.0758f, 1.0e-7f);
        EXPECT_FLOAT_EQ(resolved<float>(cap_adjusted, "shs_lr"), 0.005f);
        EXPECT_EQ(resolved<size_t>(defaults, "refine_every"), 163u);
    }

    TEST_F(TrainingParametersTest, StrategyApplicabilityTagsAreCanonicalAndKnown) {
        const std::set<std::string> canonical = {"mcmc", "mrnf", "igs+"};
        const std::map<std::string, std::vector<std::string>> expected = {
            {"means_lr_end", {"mrnf"}},
            {"ray_depth_lr", {"mrnf"}},
            {"scaling_lr_end", {"mrnf"}},
            {"late_lr_anneal", {"mrnf"}},
            {"grow_fraction", {"mrnf"}},
            {"grow_until_iter", {"mrnf"}},
            {"opacity_decay", {"mrnf"}},
            {"scale_decay", {"mrnf"}},
            {"means_noise_weight", {"mrnf"}},
            {"bounds_percentile", {"mrnf"}},
            {"use_error_map", {"mrnf"}},
            {"use_edge_map", {"mrnf"}},
            {"scale_reg_decay_power", {"mrnf"}},
            {"erank_reg", {"mrnf"}},
            {"dc_reg", {"mrnf"}},
            {"sh_rest_reg", {"mrnf"}},
            {"prune_opacity", {"igs+"}},
            {"reset_every", {"igs+"}},
            {"min_opacity", {"mcmc"}},
        };

        const auto group = PropertyRegistry::instance().get_group_snapshot("optimization");
        ASSERT_TRUE(group.has_value());
        std::set<std::string> tagged;
        for (const auto& meta : group->properties) {
            EXPECT_TRUE(meta.strategy_applicability_explicit) << meta.id;
            for (const auto& strategy : meta.strategies) {
                EXPECT_TRUE(canonical.contains(strategy)) << meta.id << ": " << strategy;
                tagged.insert(meta.id);
            }
            const auto expected_it = expected.find(meta.id);
            if (expected_it == expected.end())
                EXPECT_TRUE(meta.strategies.empty()) << meta.id;
            else
                EXPECT_EQ(meta.strategies, expected_it->second);
        }
        for (const auto& [prop_id, strategies] : expected) {
            const auto meta = optimization_meta(prop_id);
            EXPECT_EQ(meta.strategies, strategies);
            EXPECT_TRUE(tagged.contains(prop_id));
        }
    }

    // These values discriminate MCMC from MRNF and pin both strategy dispatch and MCMC factory
    // values while continuing to exercise the production resolver seam.
    TEST_F(TrainingParametersTest, ResolvesMcmcFactorySentinels) {
        const auto defaults = OptimizationParameters::defaults_for_strategy("mcmc");

        EXPECT_FALSE(defaults.use_exposure_correction);
        EXPECT_FLOAT_EQ(resolved<float>(defaults, "opacity_lr"), 0.025f);
        EXPECT_EQ(resolved<int>(defaults, "max_cap"), 1'000'000);
        EXPECT_EQ(resolved<size_t>(defaults, "refine_every"), 100u);
    }

    TEST_F(TrainingParametersTest, ExposureCorrectionIsEnabledOnlyByMrnfDefaults) {
        EXPECT_FALSE(OptimizationParameters::defaults_for_strategy("mcmc").use_exposure_correction);
        EXPECT_FALSE(OptimizationParameters::defaults_for_strategy("igs+").use_exposure_correction);
        for (const auto strategy : {"mrnf", "mnrf", "lfs"}) {
            EXPECT_TRUE(OptimizationParameters::defaults_for_strategy(strategy).use_exposure_correction)
                << strategy;
        }
    }

    // The IGS+ block pins its distinct override set, catching IGS+ factory drift and resolution
    // that incorrectly uses either the bare struct or another strategy's source instance.
    TEST_F(TrainingParametersTest, ResolvesIgsPlusFactorySentinels) {
        const auto defaults = OptimizationParameters::defaults_for_strategy("igs+");

        EXPECT_FLOAT_EQ(resolved<float>(defaults, "scaling_lr"), 0.02f);
        EXPECT_FLOAT_EQ(resolved<float>(defaults, "shs_lr"), 0.005f);
        EXPECT_EQ(resolved<int>(defaults, "max_cap"), 4'000'000);
        EXPECT_FLOAT_EQ(resolved<float>(defaults, "tv_loss_weight"), 5.0f);
        EXPECT_FLOAT_EQ(resolved<float>(defaults, "init_opacity"), 0.1f);
        EXPECT_EQ(resolved<size_t>(defaults, "stop_refine"), 15'000u);
    }

    TEST_F(TrainingParametersTest, ResolvesEveryRegisteredPropertyFromStrategySource) {
        const auto group = PropertyRegistry::instance().get_group_snapshot("optimization");
        ASSERT_TRUE(group.has_value());
        ASSERT_FALSE(group->properties.empty());

        std::array<std::pair<std::string_view, OptimizationParameters>, 3> direct_factories = {{
            {"mcmc", OptimizationParameters::mcmc_defaults()},
            {"mrnf", OptimizationParameters::mrnf_defaults()},
            {"igs+", OptimizationParameters::igs_plus_defaults()},
        }};

        for (auto& [strategy, direct_factory] : direct_factories) {
            const auto dispatched = OptimizationParameters::defaults_for_strategy(strategy);
            if (strategy == "mrnf") {
                direct_factory.strategy = std::string(strategy);
                direct_factory.resolve_mrnf_capacity_defaults();
            }
            for (const auto& meta : group->properties) {
                SCOPED_TRACE(std::string(strategy) + ":" + meta.id);
                ASSERT_TRUE(meta.getter);

                const auto actual = lfs::python::resolve_optimization_default(meta, dispatched);
                auto direct_ref = PropertyObjectRef::cpp(&direct_factory);
                const auto expected = meta.getter(direct_ref);
                expect_same_value(meta, actual, expected);
            }
        }
    }

    TEST_F(TrainingParametersTest, DefaultsForStrategyCanonicalizesAliasesAndFallbacks) {
        // refine_every 163 is MRNF's alone (MCMC 100, IGS+ 500).
        EXPECT_EQ(OptimizationParameters::defaults_for_strategy("mnrf").refine_every, 163u);
        EXPECT_EQ(OptimizationParameters::defaults_for_strategy("lfs").refine_every, 163u);
        EXPECT_EQ(OptimizationParameters::defaults_for_strategy("").refine_every, 163u);
        EXPECT_EQ(OptimizationParameters::defaults_for_strategy("garbage").refine_every, 163u);
    }

    // This checks the serialized surface, not C++ struct completeness: a member absent from both
    // serialization and registration is intentionally out of scope. bg_image_path is emitted only
    // when non-empty, so the probe sets it explicitly before enumerating JSON keys.
    TEST_F(TrainingParametersTest, SerializedSurfaceHasRegistryCoverage) {
        OptimizationParameters serialization_probe{};
        serialization_probe.bg_image_path = "coverage-background.png";
        serialization_probe.thin_structure_weight = 1.0f;
        const auto serialized = serialization_probe.to_json();

        const auto group = PropertyRegistry::instance().get_group_snapshot("optimization");
        ASSERT_TRUE(group.has_value());

        std::set<std::string> registered_ids;
        std::map<std::string, std::string> json_to_property;
        for (const auto& meta : group->properties) {
            ASSERT_TRUE(registered_ids.insert(meta.id).second) << "duplicate property id: " << meta.id;
            const auto& json_key = meta.json_key.empty() ? meta.id : meta.json_key;
            ASSERT_TRUE(json_to_property.emplace(json_key, meta.id).second)
                << "duplicate optimization JSON key: " << json_key;
        }

        const std::map<std::string, std::string> allowlist = {
            {"bg_color", "background color uses its dedicated Python binding"},
            {"bg_image_path", "background image path uses its dedicated Python binding"},
            {"enable_save_eval_images", "evaluation image output is not a registry property"},
            {"eval_steps", "vector-valued evaluation schedule is managed separately"},
            {"image_count_scaler", "image-count scaling bookkeeping is not a registry property"},
            {"image_count_scaler_total", "steps_scaler the image-count share was written with"},
            {"ppisp_sidecar_path", "PPISP sidecar path uses its dedicated Python binding"},
            {"raster_backend", "explicit backend name is an adapter over the legacy gut property"},
            {"save_steps", "vector-valued save schedule is managed separately"},
        };

        for (const auto& [json_key, reason] : allowlist) {
            SCOPED_TRACE(json_key);
            EXPECT_TRUE(serialized.contains(json_key));
            EXPECT_FALSE(reason.empty());
            EXPECT_FALSE(registered_ids.contains(json_key));
            EXPECT_FALSE(json_to_property.contains(json_key));
        }

        for (auto it = serialized.begin(); it != serialized.end(); ++it) {
            const std::string& json_key = it.key();
            EXPECT_TRUE(json_to_property.contains(json_key) || allowlist.contains(json_key))
                << "serialized key has no declaration-carried property mapping or allow-list reason: " << json_key;
        }

        for (const auto& [json_key, property_id] : json_to_property) {
            EXPECT_TRUE(serialized.contains(json_key))
                << "registered property has no serialized key: " << property_id;
        }
    }

    TEST_F(TrainingParametersTest, DeclarationPinsRequiredJsonKeys) {
        const auto group = PropertyRegistry::instance().get_group_snapshot("optimization");
        ASSERT_TRUE(group.has_value());

        std::set<std::string> required;
        for (const auto& meta : group->properties) {
            if (meta.json_required)
                required.insert(meta.json_key.empty() ? meta.id : meta.json_key);
        }

        EXPECT_EQ(required, (std::set<std::string>{
                                "iterations",
                                "means_lr",
                                "shs_lr",
                                "opacity_lr",
                                "scaling_lr",
                                "rotation_lr",
                                "lambda_dssim",
                                "min_opacity",
                                "refine_every",
                                "start_refine",
                                "stop_refine",
                                "sh_degree"}));
    }

    TEST_F(TrainingParametersTest, CoreSerializationEnsuresOptimizationRegistration) {
        PropertyRegistry::instance().unregister_group("optimization");
        ASSERT_FALSE(PropertyRegistry::instance().get_group_snapshot("optimization"));

        const auto json = OptimizationParameters::mrnf_defaults().to_json();

        EXPECT_TRUE(json.contains("iterations"));
        EXPECT_TRUE(PropertyRegistry::instance().get_group_snapshot("optimization"));
    }

    TEST_F(TrainingParametersTest, IterationsRegistryRangeIsTheTrainerLimit) {
        const auto meta = optimization_meta("iterations");
        ASSERT_TRUE(meta.min_value.has_value() && meta.max_value.has_value());
        const auto maximum = static_cast<size_t>(*meta.max_value);
        ASSERT_EQ(static_cast<double>(maximum), *meta.max_value);

        auto params = OptimizationParameters::mrnf_defaults();
        params.iterations = maximum;
        EXPECT_TRUE(params.validate().empty()) << params.validate();
        params.iterations = maximum + 1;
        EXPECT_FALSE(params.validate().empty());
        params.iterations = static_cast<size_t>(*meta.min_value);
        EXPECT_TRUE(params.validate().empty()) << params.validate();
        params.iterations = static_cast<size_t>(*meta.min_value) - 1;
        EXPECT_FALSE(params.validate().empty());
    }

    TEST_F(TrainingParametersTest, NormalSupervisionAtTheLastSignedIteration) {
        auto p = OptimizationParameters::mrnf_defaults();
        constexpr int last = std::numeric_limits<int>::max();
        p.iterations = last;
        p.use_normal_loss = true;
        p.normal_start_fraction = p.normal_end_fraction = 1.0f;
        EXPECT_FALSE(p.normal_supervision_active(1));
        EXPECT_FALSE(p.normal_supervision_active(last - 1));
        EXPECT_TRUE(p.normal_supervision_active(last));
    }

    TEST_F(TrainingParametersTest, CompletedIterationHasAWideSuccessor) {
        constexpr int last = std::numeric_limits<int>::max();
        EXPECT_EQ(lfs::training::next_training_iteration(0), 1);
        EXPECT_EQ(lfs::training::next_training_iteration(last - 1), last);
        EXPECT_EQ(lfs::training::next_training_iteration(last), int64_t{last} + 1);
    }

    TEST_F(TrainingParametersTest, LargeControllerTailStartsAtZero) {
        auto p = OptimizationParameters::mrnf_defaults();
        p.ppisp_controller_activation_step = -1;
        p.steps_scaler = 1'000'000.0f;
        p.iterations = std::numeric_limits<int>::max();
        EXPECT_EQ(lfs::core::param::SchedulePolicy(p).ppisp_controller_start, 0);
    }

    TEST_F(TrainingParametersTest, ControllerTailKeepsFloat32Rounding) {
        auto p = OptimizationParameters::mrnf_defaults();
        p.ppisp_controller_activation_step = -1;
        p.steps_scaler = 1.0005f;
        ASSERT_EQ(p.iterations, 30'000u);
        EXPECT_EQ(lfs::core::param::SchedulePolicy(p).ppisp_controller_start, 24'997);
    }

    TEST_F(TrainingParametersTest, GenericScalingKeepsFloat32ScheduleRounding) {
        auto p = OptimizationParameters::mrnf_defaults();
        p.scale_steps(0.66665f);
        EXPECT_EQ(p.iterations, 20000u);
        EXPECT_EQ(p.eval_steps.back(), 20000u);
        EXPECT_EQ(p.save_steps.back(), 20000u);
        p = OptimizationParameters::mrnf_defaults();
        p.scale_steps(1.005f);
        EXPECT_EQ(p.stop_refine, 28643u);
        p = OptimizationParameters::mrnf_defaults();
        p.scale_steps(1.0005f);
        EXPECT_EQ(p.eval_steps.front(), 7003u);
        EXPECT_EQ(p.iterations, 30015u);
        p.iterations = std::numeric_limits<int>::max();
        p.scale_steps(1.0f);
        EXPECT_EQ(p.iterations, uint64_t{1} << 31);
    }

    TEST_F(TrainingParametersTest, StepScalingSaturatesOutOfDomainProducts) {
        constexpr size_t saturated = std::numeric_limits<size_t>::max();
        for (const float ratio : {1e20f, 0x1p63f, std::numeric_limits<float>::infinity(),
                                  std::numeric_limits<float>::quiet_NaN()}) {
            auto p = OptimizationParameters::mrnf_defaults();
            p.iterations = 1;
            p.scale_steps(ratio);
            EXPECT_EQ(p.iterations, saturated);
            EXPECT_FALSE(p.validate().empty());
        }
        for (const bool eval : {true, false}) {
            auto p = OptimizationParameters::mrnf_defaults();
            auto& steps = eval ? p.eval_steps : p.save_steps;
            steps = {saturated / 2};
            p.scale_steps(2.0f);
            EXPECT_EQ(p.iterations, 60000u);
            EXPECT_EQ(steps, (std::vector<size_t>{saturated}));
            EXPECT_FALSE(p.validate().empty());
        }
    }

    TEST_F(TrainingParametersTest, MissingRequiredJsonKeyStillThrows) {
        auto json = OptimizationParameters::mrnf_defaults().to_json();
        json.erase("iterations");
        EXPECT_THROW((void)OptimizationParameters::from_json(json), nlohmann::json::out_of_range);
    }

    TEST_F(TrainingParametersTest, BackendConflictsPreserve3DGSAndRejectUnsupportedGutFeatures) {
        using Conflict = lfs::core::param::TrainingBackendConflict;
        struct Case {
            bool OptimizationParameters::*flag;
            Conflict conflict;
            const char* label;
        };
        const std::array cases{
            Case{&OptimizationParameters::mip_filter, Conflict::MipFilter, "Mip Filter"},
            Case{&OptimizationParameters::use_depth_loss, Conflict::None, "Depth Loss"},
            Case{&OptimizationParameters::use_normal_loss, Conflict::None, "Normal Loss"},
        };
        for (const auto* strategy : {"mrnf", "mcmc", "igs+"}) {
            for (const auto& item : cases) {
                SCOPED_TRACE(std::string(strategy) + ": " + item.label);
                auto params = OptimizationParameters::defaults_for_strategy(strategy);
                params.*item.flag = true;
                EXPECT_EQ(params.backend_conflict(), Conflict::None);
                EXPECT_TRUE(params.validate().empty());
                params.gut = true;
                const auto expected = std::string_view(strategy) == "igs+" ? Conflict::IGSPlus : item.conflict;
                EXPECT_EQ(params.backend_conflict(), expected);
                if (expected == Conflict::None) {
                    EXPECT_TRUE(params.backend_conflict_message().empty());
                    EXPECT_TRUE(params.validate().empty());
                    continue;
                }
                const auto descriptor =
                    lfs::core::param::training_backend_conflict_descriptor(expected);
                ASSERT_FALSE(descriptor.id.empty());
                EXPECT_EQ(descriptor.backend_name, "3DGUT");
                EXPECT_EQ(descriptor.fallback_backend_name, "3DGS");
                EXPECT_EQ(
                    params.backend_conflict_message(),
                    std::string(descriptor.backend_name) + " cannot be used with " +
                        std::string(descriptor.feature_name) +
                        ". Change this setting or select " +
                        std::string(descriptor.fallback_backend_name) + ".");
                EXPECT_EQ(params.validate(), params.backend_conflict_message());
                if (expected != Conflict::IGSPlus)
                    EXPECT_NE(params.validate().find(item.label), std::string::npos);
                const auto restored = OptimizationParameters::from_json(params.to_json());
                EXPECT_EQ(restored.backend_conflict(), expected);
                EXPECT_EQ(restored.validate(), params.validate());
                lfs::core::param::TrainingParameters training;
                training.optimization = params;
                EXPECT_EQ(training.validate(), params.validate());
            }
        }
        EXPECT_TRUE(lfs::core::param::training_backend_conflict_descriptor(
                        Conflict::None)
                        .id.empty());
    }

    TEST_F(TrainingParametersTest, GutDepthSupervisionAllowsUndistortAndPreservesSettings) {
        using Conflict = lfs::core::param::TrainingBackendConflict;
        auto params = OptimizationParameters::mrnf_defaults();
        params.gut = true;
        EXPECT_EQ(params.backend_conflict(), Conflict::None);
        EXPECT_TRUE(params.validate().empty());
        params.undistort = true;
        params.use_depth_loss = true;
        const auto before = params.to_json();
        EXPECT_EQ(params.backend_conflict(), Conflict::None);
        EXPECT_TRUE(params.validate().empty());
        EXPECT_EQ(params.to_json(), before);
        params.use_depth_loss = false;
        EXPECT_EQ(params.backend_conflict(), Conflict::None);
        EXPECT_TRUE(params.validate().empty());
        params.gut = false;
        EXPECT_TRUE(params.validate().empty());
    }

    TEST_F(TrainingParametersTest, BackendConflictRejectsWithoutChangingSettings) {
        auto params = OptimizationParameters::mrnf_defaults();
        params.gut = true;
        params.mip_filter = true;
        const auto before = params.to_json();
        EXPECT_FALSE(params.validate().empty());
        EXPECT_EQ(params.to_json(), before);
        lfs::core::param::TrainingParameters training;
        training.optimization = params;
        EXPECT_FALSE(training.validate().empty());
        params.refine_every = 0;
        EXPECT_NE(params.validate().find("refine_every"), std::string::npos);
    }

    TEST_F(TrainingParametersTest, StoredIgsPlusGutConflictRemainsInvalid) {
        auto params = OptimizationParameters::igs_plus_defaults();
        params.gut = true;

        EXPECT_EQ(params.backend_conflict(), lfs::core::param::TrainingBackendConflict::IGSPlus);
        EXPECT_NE(params.validate().find("IGS+"), std::string::npos);
    }

    TEST_F(TrainingParametersTest, ExposureCorrectionJsonRoundTripAndConflicts) {
        auto params = OptimizationParameters::mcmc_defaults();
        EXPECT_FALSE(params.use_exposure_correction);
        EXPECT_EQ(params.exposure_correction_grid_start_iter, 1000);
        EXPECT_FALSE(params.bilateral_grid_active());
        EXPECT_FALSE(params.ppisp_active());
        EXPECT_FALSE(params.use_bilateral_grid);
        EXPECT_FALSE(params.use_ppisp);
        EXPECT_TRUE(params.validate().empty());

        params.use_exposure_correction = true;
        EXPECT_TRUE(params.bilateral_grid_active());
        EXPECT_TRUE(params.ppisp_active());
        EXPECT_TRUE(params.validate().empty());

        const auto json = params.to_json();
        EXPECT_TRUE(json.at("use_exposure_correction").get<bool>());
        EXPECT_EQ(json.at("exposure_correction_grid_start_iter").get<int>(), 1000);
        const auto restored = OptimizationParameters::from_json(json);
        EXPECT_TRUE(restored.use_exposure_correction);
        EXPECT_EQ(restored.exposure_correction_grid_start_iter, 1000);

        const auto conflict_message =
            "exposure correction replaces the standalone bilateral grid and PPISP options";
        auto conflict = params;
        conflict.use_bilateral_grid = true;
        EXPECT_NE(conflict.validate().find(conflict_message), std::string::npos);
        conflict = params;
        conflict.use_ppisp = true;
        EXPECT_NE(conflict.validate().find(conflict_message), std::string::npos);
        conflict = params;
        conflict.ppisp_use_controller = true;
        EXPECT_NE(conflict.validate().find(conflict_message), std::string::npos);
        conflict = params;
        conflict.ppisp_freeze_from_sidecar = true;
        EXPECT_NE(conflict.validate().find(conflict_message), std::string::npos);

        params.use_exposure_correction = false;
        const auto opted_out_json = params.to_json();
        EXPECT_FALSE(opted_out_json.at("use_exposure_correction").get<bool>());
        EXPECT_FALSE(OptimizationParameters::from_json(opted_out_json).use_exposure_correction);
    }

    TEST_F(TrainingParametersTest, ResumeAcceptsAppliedSplatCompositionOnly) {
        lfs::core::param::TrainingParameters params;
        params.add_splat_paths = {"no-longer-required.ply"};
        params.add_splat_freeze = {true};
        params.resume_checkpoint = "training.resume";

        EXPECT_NE(params.validate().find("--add-splat cannot be used together with --resume"),
                  std::string::npos);

        params.add_splats_applied = true;
        EXPECT_TRUE(params.validate().empty());
    }

    TEST_F(TrainingParametersTest, PpispExposureFromExifRoundTripsThroughJson) {
        auto params = OptimizationParameters::mrnf_defaults();
        EXPECT_TRUE(params.ppisp_exposure_from_exif);
        EXPECT_TRUE(params.to_json().at("ppisp_exposure_from_exif").get<bool>());

        params.ppisp_exposure_from_exif = false;
        const auto json = params.to_json();
        EXPECT_FALSE(json.at("ppisp_exposure_from_exif").get<bool>());
        EXPECT_FALSE(OptimizationParameters::from_json(json).ppisp_exposure_from_exif);
    }

    TEST_F(TrainingParametersTest, CheckpointRetentionDefaultsAndJsonRoundTrip) {
        for (auto params : {OptimizationParameters::mcmc_defaults(), OptimizationParameters::mrnf_defaults()}) {
            EXPECT_FALSE(params.keep_all_checkpoints);
            params.keep_all_checkpoints = true;
            EXPECT_TRUE(OptimizationParameters::from_json(params.to_json()).keep_all_checkpoints);
            auto old_json = params.to_json();
            old_json.erase("keep_all_checkpoints");
            EXPECT_FALSE(OptimizationParameters::from_json(old_json).keep_all_checkpoints);
        }
    }

    // Catches a run saved before calibration correction existed picking it up on resume, or a parameter file
    // without the key missing the default.
    TEST_F(TrainingParametersTest, CalibrationCorrectionStaysOffForRunsSavedWithoutIt) {
        for (const auto& defaults : {OptimizationParameters::mcmc_defaults(), OptimizationParameters::mrnf_defaults(),
                                     OptimizationParameters::igs_plus_defaults()}) {
            SCOPED_TRACE(defaults.strategy);
            ASSERT_TRUE(defaults.calibration_correction);
            auto stored = defaults.to_json();
            EXPECT_TRUE(OptimizationParameters::from_json(stored).calibration_correction);
            stored["calibration_correction"] = false;
            EXPECT_FALSE(OptimizationParameters::from_json(stored).calibration_correction);
            stored.erase("calibration_correction");
            EXPECT_FALSE(OptimizationParameters::from_json(stored).calibration_correction);

            // The parameters of a .resume checkpoint and of a project's embedded checkpoint.
            const auto checkpoint = nlohmann::json{{"optimization", stored}}.dump();
            EXPECT_FALSE(lfs::core::parse_checkpoint_params_json(checkpoint).optimization.calibration_correction);
            EXPECT_FALSE(lfs::core::parse_checkpoint_params_json(stored.dump()).optimization.calibration_correction);

            // A parameter file is no saved run.
            const auto path = std::filesystem::temp_directory_path() /
                              ("lfs_calibration_correction_" + defaults.strategy + ".json");
            std::ofstream(path) << nlohmann::json{{"optimization", stored}}.dump();
            const auto config = lfs::core::param::read_optim_params_from_json(path);
            ASSERT_TRUE(config) << config.error();
            EXPECT_TRUE(config->calibration_correction);
            const auto imported = lfs::core::param::read_training_parameters_from_json(path);
            ASSERT_TRUE(imported) << imported.error().detail();
            EXPECT_TRUE(imported->optimization.calibration_correction);
            std::filesystem::remove(path);
        }
    }

    TEST_F(TrainingParametersTest, MissingOptionalJsonValuesUseStrategyDefaults) {
        auto mrnf_json = OptimizationParameters::mrnf_defaults().to_json();
        mrnf_json.erase("max_cap");
        EXPECT_EQ(OptimizationParameters::from_json(mrnf_json).max_cap, 5'000'000);

        auto mcmc_json = OptimizationParameters::mcmc_defaults().to_json();
        mcmc_json.erase("use_exposure_correction");
        EXPECT_FALSE(OptimizationParameters::from_json(mcmc_json).use_exposure_correction);
        mcmc_json["use_exposure_correction"] = true;
        EXPECT_TRUE(OptimizationParameters::from_json(mcmc_json).use_exposure_correction);

        auto igs_json = OptimizationParameters::igs_plus_defaults().to_json();
        igs_json.erase("tv_loss_weight");
        EXPECT_FLOAT_EQ(OptimizationParameters::from_json(igs_json).tv_loss_weight, 5.0f);
    }

    TEST_F(TrainingParametersTest, RemovedOptimizationJsonKeysAreIgnored) {
        auto json = OptimizationParameters::mrnf_defaults().to_json();
        json["grad_threshold"] = 0.003f;
        json["grow_scale3d"] = 0.01f;
        json["grow_scale2d"] = 0.05f;
        json["prune_scale3d"] = 0.1f;
        json["prune_scale2d"] = 0.15f;
        json["pause_refine_after_reset"] = 100u;
        json["revised_opacity"] = true;

        const auto parsed = OptimizationParameters::from_json(json);
        EXPECT_EQ(parsed.strategy, "mrnf");
        EXPECT_TRUE(parsed.validate().empty());
    }

    TEST_F(TrainingParametersTest, NormalLossSpaceKeepsStringWireFormat) {
        using lfs::core::param::NormalLossSpace;
        const std::array<std::pair<NormalLossSpace, std::string_view>, 4> values = {{
            {NormalLossSpace::Auto, "auto"},
            {NormalLossSpace::CameraOpenCV, "camera-opencv"},
            {NormalLossSpace::CameraOpenGL, "camera-opengl"},
            {NormalLossSpace::World, "world"},
        }};

        for (const auto& [space, wire] : values) {
            auto params = OptimizationParameters::mrnf_defaults();
            params.normal_loss_space = space;
            const auto json = params.to_json();
            EXPECT_EQ(json.at("normal_loss_space").get<std::string>(), wire);

            auto old_json = json;
            old_json["normal_loss_space"] = wire;
            EXPECT_EQ(OptimizationParameters::from_json(old_json).normal_loss_space, space);
        }
    }

    TEST_F(TrainingParametersTest, BackgroundModeSkyboxKeepsItsWireNameAndDefaultStaysSolidColor) {
        using lfs::core::param::BackgroundMode;
        EXPECT_EQ(OptimizationParameters::mrnf_defaults().bg_mode, BackgroundMode::SolidColor);
        EXPECT_EQ(OptimizationParameters::mrnf_defaults().to_json().at("bg_mode").get<std::string>(), "solid_color");

        auto params = OptimizationParameters::mrnf_defaults();
        params.bg_mode = BackgroundMode::Skysphere;
        const auto json = params.to_json();
        EXPECT_EQ(json.at("bg_mode").get<std::string>(), "skysphere");
        EXPECT_EQ(OptimizationParameters::from_json(json).bg_mode, BackgroundMode::Skysphere);

        // Legacy checkpoints saved with "bg_mode": "skybox" still load cleanly as Skysphere.
        auto legacy_json = json;
        legacy_json["bg_mode"] = "skybox";
        EXPECT_EQ(OptimizationParameters::from_json(legacy_json).bg_mode, BackgroundMode::Skysphere);
    }

    TEST_F(TrainingParametersTest, MrnfFloaterRegularizerDefaultsAndNonMrnfZero) {
        const auto mrnf = OptimizationParameters::mrnf_defaults();
        EXPECT_FLOAT_EQ(mrnf.vis_opacity_entropy_reg, 0.9f);
        EXPECT_FLOAT_EQ(mrnf.sky_nullspace_reg, 0.025f);
        EXPECT_FLOAT_EQ(mrnf.depth_coherence_reg, 0.05f);

        const OptimizationParameters base{};
        EXPECT_FLOAT_EQ(base.vis_opacity_entropy_reg, 0.0f);
        EXPECT_FLOAT_EQ(base.sky_nullspace_reg, 0.0f);
        EXPECT_FLOAT_EQ(base.depth_coherence_reg, 0.0f);

        const auto mcmc = OptimizationParameters::mcmc_defaults();
        EXPECT_FLOAT_EQ(mcmc.vis_opacity_entropy_reg, 0.0f);
        EXPECT_FLOAT_EQ(mcmc.sky_nullspace_reg, 0.0f);
        EXPECT_FLOAT_EQ(mcmc.depth_coherence_reg, 0.0f);

        const auto igs = OptimizationParameters::igs_plus_defaults();
        EXPECT_FLOAT_EQ(igs.vis_opacity_entropy_reg, 0.0f);
        EXPECT_FLOAT_EQ(igs.sky_nullspace_reg, 0.0f);
        EXPECT_FLOAT_EQ(igs.depth_coherence_reg, 0.0f);
    }

    TEST_F(TrainingParametersTest, UnknownRegisteredEnumsKeepCurrentDefaultsWhenLoading) {
        const auto defaults = OptimizationParameters::mrnf_defaults();
        auto json = defaults.to_json();
        json["bg_mode"] = "future-background";
        json["normal_loss_space"] = "future-normal-space";

        const auto restored = OptimizationParameters::from_json(json);

        EXPECT_EQ(restored.bg_mode, defaults.bg_mode);
        EXPECT_EQ(restored.normal_loss_space, defaults.normal_loss_space);
    }

    TEST_F(TrainingParametersTest, NormalAutoGenerateRoundTripAndDefault) {
        auto params = OptimizationParameters::mrnf_defaults();
        EXPECT_TRUE(params.normal_auto_generate);
        EXPECT_TRUE(params.validate().empty());

        params.normal_auto_generate = false;
        const auto json = params.to_json();
        EXPECT_FALSE(json.at("normal_auto_generate").get<bool>());

        const auto restored = OptimizationParameters::from_json(json);
        EXPECT_FALSE(restored.normal_auto_generate);

        auto missing = json;
        missing.erase("normal_auto_generate");
        const auto defaults = OptimizationParameters::from_json(missing);
        EXPECT_TRUE(defaults.normal_auto_generate);
    }

    TEST_F(TrainingParametersTest, DepthAutoGenerateRoundTripAndDefault) {
        auto params = OptimizationParameters::mrnf_defaults();
        EXPECT_TRUE(params.depth_auto_generate);

        params.depth_auto_generate = false;
        const auto json = params.to_json();
        EXPECT_FALSE(json.at("depth_auto_generate").get<bool>());
        EXPECT_FALSE(OptimizationParameters::from_json(json).depth_auto_generate);

        auto missing = json;
        missing.erase("depth_auto_generate");
        EXPECT_TRUE(OptimizationParameters::from_json(missing).depth_auto_generate);
    }

    TEST_F(TrainingParametersTest, NormalSupervisionScheduleRoundTripAndValidation) {
        auto params = OptimizationParameters::mrnf_defaults();
        EXPECT_FLOAT_EQ(params.normal_start_fraction, 0.08f);
        EXPECT_FLOAT_EQ(params.normal_end_fraction, 1.0f);
        EXPECT_TRUE(params.validate().empty());

        params.normal_start_fraction = 0.3f;
        params.normal_end_fraction = 0.9f;
        const auto json = params.to_json();
        EXPECT_FLOAT_EQ(json.at("normal_start_fraction").get<float>(), 0.3f);
        EXPECT_FLOAT_EQ(json.at("normal_end_fraction").get<float>(), 0.9f);

        const auto restored = OptimizationParameters::from_json(json);
        EXPECT_FLOAT_EQ(restored.normal_start_fraction, 0.3f);
        EXPECT_FLOAT_EQ(restored.normal_end_fraction, 0.9f);
        EXPECT_TRUE(restored.validate().empty());

        auto missing = json;
        missing.erase("normal_start_fraction");
        missing.erase("normal_end_fraction");
        const auto defaults = OptimizationParameters::from_json(missing);
        EXPECT_FLOAT_EQ(defaults.normal_start_fraction, 0.08f);
        EXPECT_FLOAT_EQ(defaults.normal_end_fraction, 1.0f);

        params.normal_start_fraction = 0.8f;
        params.normal_end_fraction = 0.4f;
        const auto order_error = params.validate();
        EXPECT_NE(order_error.find("normal_start_fraction must not exceed normal_end_fraction"),
                  std::string::npos)
            << order_error;

        params.normal_start_fraction = 0.4f;
        params.normal_end_fraction = 0.4f;
        EXPECT_TRUE(params.validate().empty());

        params.normal_start_fraction = 1.1f;
        params.normal_end_fraction = 1.0f;
        EXPECT_NE(params.validate().find("normal_start_fraction"), std::string::npos);
        params.normal_start_fraction = 0.2f;
        params.normal_end_fraction = -0.1f;
        EXPECT_NE(params.validate().find("normal_end_fraction"), std::string::npos);
    }

    TEST_F(TrainingParametersTest, NormalSupervisionActiveRespectsStartEndAndStepsScaler) {
        OptimizationParameters params;
        params.use_normal_loss = true;
        params.iterations = 30'000;
        params.normal_start_fraction = 0.2f;
        params.normal_end_fraction = 1.0f;

        const int total = params.resolved_total_iterations();
        ASSERT_EQ(total, 30'000);
        const int start_iter = static_cast<int>(
            params.normal_start_fraction * static_cast<float>(std::max(1, total)));
        EXPECT_EQ(start_iter, 6'000);

        EXPECT_FALSE(params.normal_supervision_active(start_iter - 1));
        EXPECT_TRUE(params.normal_supervision_active(start_iter));
        EXPECT_TRUE(params.normal_supervision_active(total));

        params.use_normal_loss = false;
        EXPECT_FALSE(params.normal_supervision_active(start_iter));
        params.use_normal_loss = true;

        params.normal_end_fraction = 0.8f;
        EXPECT_TRUE(params.normal_supervision_active(start_iter));
        EXPECT_TRUE(params.normal_supervision_active(23'999));
        EXPECT_FALSE(params.normal_supervision_active(24'000));
        EXPECT_FALSE(params.normal_supervision_active(total));

        params.normal_end_fraction = 1.0f;
        params.steps_scaler = 0.5f;
        params.apply_step_scaling();
        const int scaled_total = params.resolved_total_iterations();
        EXPECT_EQ(scaled_total, 15'000);
        const int scaled_start = static_cast<int>(
            params.normal_start_fraction * static_cast<float>(std::max(1, scaled_total)));
        EXPECT_EQ(scaled_start, 3'000);
        EXPECT_FALSE(params.normal_supervision_active(scaled_start - 1));
        EXPECT_TRUE(params.normal_supervision_active(scaled_start));
        EXPECT_TRUE(params.normal_supervision_active(scaled_total));
    }

    TEST_F(TrainingParametersTest, BackendIdentityCompatibility) {
        using namespace lfs::core::param;
        for (const bool gut : {false, true}) {
            auto params = OptimizationParameters::mrnf_defaults();
            params.gut = gut;
            const auto json = params.to_json();
            EXPECT_EQ(json.at("raster_backend"), gut ? "3dgut" : "3dgs");
            EXPECT_EQ(OptimizationParameters::from_json(json).gut, gut);
            auto legacy = json;
            legacy.erase("raster_backend");
            EXPECT_EQ(OptimizationParameters::from_json(legacy).gut, gut);
            const auto checkpoint = lfs::core::parse_checkpoint_params_json(
                nlohmann::json{{"optimization", legacy}}.dump());
            EXPECT_EQ(checkpoint.optimization.gut, gut);
            EXPECT_EQ(lfs::core::parse_checkpoint_params_json(
                          nlohmann::json{{"optimization", json}}.dump())
                          .optimization.gut,
                      gut);
            auto explicit_only = json;
            explicit_only.erase("gut");
            EXPECT_EQ(OptimizationParameters::from_json(explicit_only).gut, gut);
            auto conflict = json;
            conflict["gut"] = !gut;
            EXPECT_THROW((void)OptimizationParameters::from_json(conflict), std::invalid_argument);
            EXPECT_THROW((void)lfs::core::parse_checkpoint_params_json(
                             nlohmann::json{{"optimization", conflict}}.dump()),
                         std::invalid_argument);

            TrainingParameters target;
            target.optimization = params;
            ExplicitTrainingOverrides overrides;
            overrides.optimization_json = nlohmann::json{{"gut", !gut}}.dump();
            apply_explicit_training_overrides(target, overrides);
            EXPECT_EQ(target.optimization.gut, !gut);
            overrides.optimization_json = nlohmann::json{{"raster_backend", gut ? "3dgut" : "3dgs"}}.dump();
            apply_explicit_training_overrides(target, overrides);
            EXPECT_EQ(target.optimization.gut, gut);
        }
        auto json = OptimizationParameters::mrnf_defaults().to_json();
        auto without_backend_selection = json;
        without_backend_selection.erase("raster_backend");
        without_backend_selection.erase("gut");
        const auto default_backend = OptimizationParameters::from_json(without_backend_selection);
        EXPECT_FALSE(default_backend.gut);
        EXPECT_EQ(default_backend.raster_backend(), RasterBackendId::ThreeDGS);
        json["raster_backend"] = "future_backend";
        EXPECT_THROW((void)OptimizationParameters::from_json(json), std::invalid_argument);
        for (const auto& invalid : {nlohmann::json(nullptr), nlohmann::json(true),
                                    nlohmann::json(7), nlohmann::json(1.5),
                                    nlohmann::json::array(), nlohmann::json::object()}) {
            SCOPED_TRACE(invalid.dump());
            json["raster_backend"] = invalid;
            EXPECT_THROW((void)OptimizationParameters::from_json(json), nlohmann::json::type_error);
        }
        EXPECT_EQ(parse_training_backend("3dgs"), RasterBackendId::ThreeDGS);
        EXPECT_EQ(parse_training_backend("3dgut"), RasterBackendId::ThreeDGUT);
        EXPECT_FALSE(parse_training_backend("future_backend").has_value());
        ASSERT_EQ(kTrainingBackends.size(), 2);
        EXPECT_EQ(training_backend_descriptor(RasterBackendId::ThreeDGS).viewer_name, "3dgs");
        EXPECT_NE(training_backend_descriptor(RasterBackendId::ThreeDGS).description.find("EWA projection"),
                  std::string_view::npos);
        EXPECT_EQ(training_backend_descriptor(RasterBackendId::ThreeDGUT).viewer_name, "3dgut");
        EXPECT_NE(training_backend_descriptor(RasterBackendId::ThreeDGUT).description.find("Unscented Transform"),
                  std::string_view::npos);
        EXPECT_NE(training_backend_descriptor(RasterBackendId::ThreeDGUT).description.find("distorted camera models"),
                  std::string_view::npos);
        const auto& gut_capabilities = training_backend_descriptor(RasterBackendId::ThreeDGUT).capabilities;
        EXPECT_EQ(gut_capabilities.mcmc, TrainingFeatureSupport::Supported);
        EXPECT_EQ(gut_capabilities.mrnf, TrainingFeatureSupport::Supported);
        EXPECT_EQ(gut_capabilities.igs_plus, TrainingFeatureSupport::Unsupported);
        EXPECT_EQ(gut_capabilities.undistort, TrainingFeatureSupport::Supported);
        EXPECT_EQ(gut_capabilities.mip_filter, TrainingFeatureSupport::Unsupported);
        EXPECT_EQ(gut_capabilities.depth_supervision, TrainingFeatureSupport::Supported);
        EXPECT_EQ(gut_capabilities.normal_supervision, TrainingFeatureSupport::Supported);
        EXPECT_EQ(gut_capabilities.masking, TrainingFeatureSupport::Supported);
        EXPECT_EQ(gut_capabilities.segmentation, TrainingFeatureSupport::Supported);
        EXPECT_EQ(gut_capabilities.background_modes, TrainingFeatureSupport::Supported);
        EXPECT_EQ(gut_capabilities.exposure_correction, TrainingFeatureSupport::Supported);
        EXPECT_EQ(gut_capabilities.bilateral_grid, TrainingFeatureSupport::Supported);
        EXPECT_EQ(gut_capabilities.ppisp, TrainingFeatureSupport::Supported);
        EXPECT_EQ(gut_capabilities.sparsity, TrainingFeatureSupport::Supported);
        EXPECT_EQ(training_feature_support_name(TrainingFeatureSupport::Supported), "supported");
        EXPECT_EQ(training_feature_support_name(TrainingFeatureSupport::Unsupported), "unsupported");
    }

    TEST_F(TrainingParametersTest, SupportedThreeDGUTCapabilitiesRemainNonBlocking) {
        using namespace lfs::core::param;
        auto baseline = OptimizationParameters::mrnf_defaults();
        baseline.set_raster_backend(RasterBackendId::ThreeDGUT);

        const auto expect_non_blocking = [](const std::string_view feature,
                                            const OptimizationParameters& params) {
            SCOPED_TRACE(feature);
            EXPECT_EQ(params.backend_conflict(), TrainingBackendConflict::None);
            const auto error = params.validate();
            EXPECT_TRUE(error.empty()) << error;
        };

        auto params = baseline;
        params.undistort = true;
        expect_non_blocking("undistortion", params);

        params = baseline;
        params.mask_mode = MaskMode::Segment;
        expect_non_blocking("masking and segmentation", params);

        params = baseline;
        params.use_exposure_correction = true;
        expect_non_blocking("exposure correction", params);

        params = baseline;
        params.use_exposure_correction = false;
        params.use_bilateral_grid = true;
        expect_non_blocking("bilateral grid", params);

        params = baseline;
        params.use_exposure_correction = false;
        params.use_ppisp = true;
        expect_non_blocking("PPISP", params);

        params = baseline;
        params.enable_sparsity = true;
        expect_non_blocking("sparsity", params);
    }

    TEST_F(TrainingParametersTest, OldNewToJsonParity) {
        const std::array<std::pair<std::string_view, OptimizationParameters>, 3> factories = {{
            {"mcmc", OptimizationParameters::mcmc_defaults()},
            {"mrnf", OptimizationParameters::mrnf_defaults()},
            {"igs_plus", OptimizationParameters::igs_plus_defaults()},
        }};

        for (const auto& [name, params] : factories) {
            SCOPED_TRACE(name);
            const auto fixture_path = std::filesystem::path(PROJECT_ROOT_PATH) /
                                      "tests" / "data" / "param_json_golden" /
                                      (std::string(name) + ".json");
            auto fixture_bytes = read_file_bytes(fixture_path);
            // Git may check out the golden files with CRLF on Windows. Keep
            // the exact formatting comparison independent of checkout EOLs.
            for (size_t pos = 0; (pos = fixture_bytes.find("\r\n", pos)) != std::string::npos;) {
                fixture_bytes.erase(pos, 1);
                ++pos;
            }
            const auto expected = nlohmann::json::parse(fixture_bytes);
            const auto actual = params.to_json();

            EXPECT_TRUE(actual == expected);
            EXPECT_EQ(actual.dump(2), expected.dump(2));
            EXPECT_EQ(actual.dump(2) + '\n', fixture_bytes);

            auto mutated = params;
            auto mutated_expected = expected;
            if (name == "mcmc") {
                mutated.opacity_lr = 0.03125f;
                mutated_expected["opacity_lr"] = mutated.opacity_lr;
            } else if (name == "mrnf") {
                mutated.max_cap = 123'456'789;
                mutated_expected["max_cap"] = mutated.max_cap;
            } else {
                mutated.init_extent = 4.25f;
                mutated_expected["init_extent"] = mutated.init_extent;
            }

            const auto mutated_actual = mutated.to_json();
            EXPECT_TRUE(mutated_actual == mutated_expected);
            EXPECT_EQ(mutated_actual.dump(2), mutated_expected.dump(2));
        }
    }

    TEST_F(TrainingParametersTest, EvalBenchmarkConfigsParseAsIs) {
        const auto mcmc_path = eval_config_path("mcmc_optimization_params.json");
        EXPECT_EQ(frozen_config_fingerprint(mcmc_path), 0x627939cba4bdc0bbULL);
        const auto mcmc_result = lfs::core::param::read_optim_params_from_json(mcmc_path);
        ASSERT_TRUE(mcmc_result.has_value()) << mcmc_result.error();
        EXPECT_FLOAT_EQ(mcmc_result->opacity_lr, 0.0335f);
        EXPECT_FLOAT_EQ(mcmc_result->shs_lr, 0.0024f);
        EXPECT_FLOAT_EQ(mcmc_result->opacity_reg, 0.0042f);
        EXPECT_EQ(mcmc_result->strategy, "mcmc");
        EXPECT_EQ(mcmc_result->max_cap, 1'000'000);

        const auto mrnf_path = eval_config_path("mrnf_optimization_params.json");
        EXPECT_EQ(frozen_config_fingerprint(mrnf_path), 0xc7841d999e460d68ULL);
        const auto mrnf_result = lfs::core::param::read_optim_params_from_json(mrnf_path);
        ASSERT_TRUE(mrnf_result.has_value()) << mrnf_result.error();
        EXPECT_FLOAT_EQ(mrnf_result->means_lr, 2e-05f);
        EXPECT_FLOAT_EQ(mrnf_result->means_lr_end, 2e-07f);
        EXPECT_EQ(mrnf_result->start_refine, 0u);
        EXPECT_EQ(mrnf_result->stop_refine, 28'500u);
        EXPECT_FLOAT_EQ(mrnf_result->min_opacity, 0.0039215689f);
        EXPECT_FLOAT_EQ(mrnf_result->opacity_reg, 0.0f);

        const auto igs_path = eval_config_path("improvedGSplus_optimization_params.json");
        EXPECT_EQ(frozen_config_fingerprint(igs_path), 0xf86e40494df20d22ULL);
        const auto igs_result = lfs::core::param::read_optim_params_from_json(igs_path);
        ASSERT_TRUE(igs_result.has_value()) << igs_result.error();
        EXPECT_FLOAT_EQ(igs_result->init_opacity, 0.3f);
        EXPECT_FLOAT_EQ(igs_result->init_scaling, 0.2f);
        EXPECT_EQ(igs_result->refine_every, 500u);
        EXPECT_FLOAT_EQ(igs_result->tv_loss_weight, 5.0f);
        EXPECT_EQ(igs_result->strategy, "igs+");
    }

    TEST_F(TrainingParametersTest, MrnfRegularizationDefaultsAndSchedule) {
        const auto params = OptimizationParameters::mrnf_defaults();
        EXPECT_TRUE(resolved<bool>(params, "use_exposure_correction"));
        EXPECT_FALSE(params.use_bilateral_grid);
        EXPECT_FALSE(params.use_ppisp);
        EXPECT_FLOAT_EQ(params.scale_reg, 0.01f);
        EXPECT_FLOAT_EQ(params.scale_reg_decay_power, 0.4f);
        EXPECT_FLOAT_EQ(params.erank_reg, 0.001f);
        EXPECT_FLOAT_EQ(params.dc_reg, 0.001f);
        EXPECT_FLOAT_EQ(params.sh_rest_reg, 0.375f);
        EXPECT_FLOAT_EQ(params.lambda_dssim, 0.22f);
        EXPECT_FLOAT_EQ(params.max_screen_share, 0.586511f);
        EXPECT_FLOAT_EQ(params.screen_share_penalty, 0.847085f);
        EXPECT_FLOAT_EQ(params.means_lr, 2.17871e-5f);
        EXPECT_EQ(params.refine_every, 163u);
        EXPECT_FLOAT_EQ(params.scaling_lr, 0.00828016f);
        EXPECT_EQ(params.grow_until_iter, 27'500u);
        EXPECT_FLOAT_EQ(params.rotation_lr, 0.0015f);
        EXPECT_FLOAT_EQ(params.opacity_lr, 0.025f);
        EXPECT_NEAR(params.scale_reg_at(0), 0.014f, 1.0e-7f);
        EXPECT_FLOAT_EQ(params.scale_reg_at(static_cast<int>(params.iterations)), 0.0f);
        EXPECT_TRUE(params.validate().empty()) << params.validate();
        for (const auto* key : {"scale_reg_decay_power", "erank_reg", "dc_reg", "sh_rest_reg"})
            EXPECT_TRUE(PropertyRegistry::instance().get_property("optimization", key)) << key;

        const auto roundtrip = OptimizationParameters::from_json(params.to_json());
        EXPECT_FLOAT_EQ(roundtrip.scale_reg_decay_power, 0.4f);
        EXPECT_FLOAT_EQ(roundtrip.erank_reg, 0.001f);
        EXPECT_FLOAT_EQ(roundtrip.dc_reg, 0.001f);
        EXPECT_FLOAT_EQ(roundtrip.sh_rest_reg, 0.375f);
    }

    // Files written before growth_exchange and growth_grad_threshold were removed still load; the keys are ignored.
    TEST_F(TrainingParametersTest, RemovedGrowthKeysAreIgnoredOnLoad) {
        auto expected = OptimizationParameters::mrnf_defaults();
        expected.max_cap = 1234;
        auto old_json = expected.to_json();
        old_json["growth_exchange"] = true;
        old_json["growth_grad_threshold"] = 0.5;
        EXPECT_EQ(OptimizationParameters::from_json(old_json).to_json(), expected.to_json());

        const auto path = std::filesystem::temp_directory_path() / "lfs_training_parameters_removed_keys.json";
        std::ofstream(path) << old_json.dump();
        const auto loaded = lfs::core::param::read_optim_params_from_json(path);
        std::error_code ec;
        std::filesystem::remove(path, ec);
        ASSERT_TRUE(loaded.has_value()) << loaded.error();
        EXPECT_EQ(loaded->to_json(), expected.to_json());
    }

    TEST_F(TrainingParametersTest, CapacityDefaultsRespectExplicitValues) {
        const auto factory_defaults = OptimizationParameters::mrnf_defaults();
        EXPECT_FLOAT_EQ(factory_defaults.grow_fraction, -1.0f);
        EXPECT_FLOAT_EQ(factory_defaults.shs_lr, -1.0f);

        auto for_capacity = [](int cap) {
            auto params = OptimizationParameters::mrnf_defaults();
            params.max_cap = cap;
            params.resolve_mrnf_capacity_defaults();
            return params;
        };

        const auto below_reference = for_capacity(500'000);
        EXPECT_NEAR(below_reference.grow_fraction, 0.0758f, 1.0e-7f);
        EXPECT_FLOAT_EQ(below_reference.shs_lr, 0.005f);

        const auto reference = for_capacity(1'000'000);
        EXPECT_NEAR(reference.grow_fraction, 0.0758f, 1.0e-7f);
        EXPECT_FLOAT_EQ(reference.shs_lr, 0.005f);

        const auto middle = for_capacity(2'236'068);
        EXPECT_NEAR(middle.grow_fraction, 0.0979f, 1.0e-4f);
        EXPECT_NEAR(middle.shs_lr, 0.0033437f, 1.0e-7f);

        const auto saturation = for_capacity(5'000'000);
        EXPECT_NEAR(saturation.grow_fraction, 0.12f, 1.0e-7f);
        EXPECT_NEAR(saturation.shs_lr, 0.002236068f, 1.0e-9f);

        const auto above_saturation = for_capacity(20'000'000);
        EXPECT_NEAR(above_saturation.grow_fraction, 0.12f, 1.0e-7f);
        EXPECT_NEAR(above_saturation.shs_lr, 0.001118034f, 1.0e-9f);

        auto explicit_values = OptimizationParameters::mrnf_defaults();
        explicit_values.max_cap = 5'000'000;
        explicit_values.grow_fraction = 0.2f;
        explicit_values.shs_lr = 0.004f;
        explicit_values.resolve_mrnf_capacity_defaults();
        EXPECT_FLOAT_EQ(explicit_values.grow_fraction, 0.2f);
        EXPECT_FLOAT_EQ(explicit_values.shs_lr, 0.004f);
    }

    TEST_F(TrainingParametersTest, ConfigCapacityDefaultsResolveAtTrainingStart) {
        auto config = OptimizationParameters::mrnf_defaults().to_json();
        config["max_cap"] = 1'000'000;
        auto params = OptimizationParameters::from_json(config);
        EXPECT_FLOAT_EQ(params.grow_fraction, -1.0f);
        EXPECT_FLOAT_EQ(params.shs_lr, -1.0f);
        EXPECT_TRUE(params.validate().empty()) << params.validate();

        params.resolve_mrnf_capacity_defaults();
        EXPECT_NEAR(params.grow_fraction, 0.0758f, 1.0e-7f);
        EXPECT_FLOAT_EQ(params.shs_lr, 0.005f);

        auto explicit_config = OptimizationParameters::mrnf_defaults().to_json();
        explicit_config["max_cap"] = 5'000'000;
        explicit_config["grow_fraction"] = 0.2f;
        explicit_config["shs_lr"] = 0.004f;
        auto explicit_params = OptimizationParameters::from_json(explicit_config);
        explicit_params.resolve_mrnf_capacity_defaults();
        EXPECT_FLOAT_EQ(explicit_params.grow_fraction, 0.2f);
        EXPECT_FLOAT_EQ(explicit_params.shs_lr, 0.004f);
    }

    TEST_F(TrainingParametersTest, SaveLoadRoundTripPreservesParameters) {
        std::array<std::pair<std::string_view, OptimizationParameters>, 3> factories = {{
            {"mcmc", OptimizationParameters::mcmc_defaults()},
            {"mrnf", OptimizationParameters::mrnf_defaults()},
            {"igs_plus", OptimizationParameters::igs_plus_defaults()},
        }};
        factories[0].second.opacity_lr = 0.03125f;
        factories[1].second.max_cap = 123'456'789;
        factories[2].second.init_extent = 4.25f;

        const auto group = PropertyRegistry::instance().get_group_snapshot("optimization");
        ASSERT_TRUE(group.has_value());

        for (auto& [strategy, expected] : factories) {
            SCOPED_TRACE(strategy);
            const auto path = std::filesystem::temp_directory_path() /
                              ("lfs_training_parameters_roundtrip_" + std::string(strategy) + ".json");
            std::error_code ec;
            std::filesystem::remove(path, ec);

            lfs::core::param::TrainingParameters training;
            training.optimization = expected;
            const auto save_result = lfs::core::param::save_training_parameters_to_json(training, path);
            ASSERT_TRUE(save_result.has_value()) << save_result.error();

            auto load_result = lfs::core::param::read_optim_params_from_json(path);
            std::filesystem::remove(path, ec);
            ASSERT_TRUE(load_result.has_value()) << load_result.error();

            auto actual_ref = PropertyObjectRef::cpp(&*load_result);
            auto expected_ref = PropertyObjectRef::cpp(&expected);
            for (const auto& meta : group->properties) {
                SCOPED_TRACE(meta.id);
                ASSERT_TRUE(meta.getter);
                expect_same_value(meta, meta.getter(actual_ref), meta.getter(expected_ref));
            }
        }
    }

    TEST(ExplicitTrainingOverridesTest, ResumeKeepsRestoredUnlessKeyPresent) {
        lfs::core::param::TrainingParameters restored;
        restored.optimization.iterations = 30'000;
        restored.optimization.enable_eval = false;
        restored.optimization.enable_save_eval_images = false;
        restored.optimization.eval_steps = {7'000, 30'000};
        restored.optimization.save_steps = {7'000, 30'000};
        restored.optimization.max_cap = 1'234'567;
        restored.dataset.test_every = 8;

        lfs::core::param::ExplicitTrainingOverrides overrides;
        apply_explicit_training_overrides(restored, overrides);
        EXPECT_EQ(restored.optimization.iterations, 30'000u);
        EXPECT_FALSE(restored.optimization.enable_eval);
        EXPECT_EQ(restored.dataset.test_every, 8);
        EXPECT_EQ(restored.optimization.max_cap, 1'234'567);

        overrides.optimization_json = nlohmann::json{
            {"iterations", 30100},
            {"enable_eval", true},
            {"enable_save_eval_images", true},
            {"eval_steps", {30100}},
            {"save_steps", {30100}},
        }
                                          .dump();
        overrides.dataset_json = nlohmann::json{{"test_every", 64}}.dump();
        apply_explicit_training_overrides(restored, overrides);

        EXPECT_EQ(restored.optimization.iterations, 30100u);
        EXPECT_TRUE(restored.optimization.enable_eval);
        EXPECT_TRUE(restored.optimization.enable_save_eval_images);
        EXPECT_EQ(restored.optimization.eval_steps, std::vector<size_t>({30100}));
        EXPECT_EQ(restored.optimization.save_steps, std::vector<size_t>({30100}));
        EXPECT_EQ(restored.dataset.test_every, 64);
        EXPECT_EQ(restored.optimization.max_cap, 1'234'567);
        EXPECT_TRUE(overrides.has_optimization_key("iterations"));
        EXPECT_TRUE(overrides.has_optimization_key("eval_steps"));
        EXPECT_TRUE(overrides.has_dataset_key("test_every"));
        EXPECT_FALSE(overrides.has_optimization_key("max_cap"));
    }

    TEST(ExplicitTrainingOverridesTest, CliKeysWinOverConfigKeys) {
        lfs::core::param::TrainingParameters restored;
        restored.optimization.iterations = 30'000;
        restored.optimization.eval_steps = {7'000, 30'000};
        restored.dataset.test_every = 8;

        lfs::core::param::ExplicitTrainingOverrides overrides;
        lfs::core::param::merge_explicit_json_overlay(
            overrides.optimization_json,
            nlohmann::json{{"iterations", 30100}, {"eval_steps", {30100}}}.dump());
        lfs::core::param::merge_explicit_json_overlay(
            overrides.dataset_json, nlohmann::json{{"test_every", 32}}.dump());
        lfs::core::param::merge_explicit_json_overlay(
            overrides.optimization_json, nlohmann::json{{"iterations", 40000}}.dump());
        lfs::core::param::merge_explicit_json_overlay(
            overrides.dataset_json, nlohmann::json{{"test_every", 64}}.dump());

        apply_explicit_training_overrides(restored, overrides);
        EXPECT_EQ(restored.optimization.iterations, 40000u);
        EXPECT_EQ(restored.optimization.eval_steps, std::vector<size_t>({30100}));
        EXPECT_EQ(restored.dataset.test_every, 64);
    }

    // Catches lost round trips, missing legacy seeding, and trusting an image share whose total an older build rewrote.
    TEST_F(TrainingParametersTest, ImageCountScalerRoundTripsAndSeedsLegacyFullDecodes) {
        auto params = OptimizationParameters::mrnf_defaults();
        params.steps_scaler = 0.5f;
        params.image_count_scaler = 2.f;
        EXPECT_EQ(OptimizationParameters::from_json(params.to_json()).to_json(), params.to_json());
        auto legacy = params.to_json();
        legacy.erase("image_count_scaler");
        legacy["steps_scaler"] = 2.f;
        EXPECT_FLOAT_EQ(OptimizationParameters::from_json(legacy).image_count_scaler, 2.f);
        legacy["steps_scaler"] = 0.f;
        EXPECT_FLOAT_EQ(OptimizationParameters::from_json(legacy).image_count_scaler, 1.f);

        auto resaved_by_older_build = params.to_json();
        resaved_by_older_build["steps_scaler"] = 1.5f;
        EXPECT_FLOAT_EQ(OptimizationParameters::from_json(resaved_by_older_build).image_count_scaler, 1.5f);
    }

    // Catches sparse overlays seeding or dropping the image share.
    TEST_F(TrainingParametersTest, SparseImageScalerOverlaysNeverSeedMissingKeys) {
        lfs::core::param::TrainingParameters target;
        target.optimization.image_count_scaler = 2.f;
        lfs::core::param::ExplicitTrainingOverrides overrides;
        overrides.optimization_json = R"({"steps_scaler":0.5})";
        apply_explicit_training_overrides(target, overrides);
        EXPECT_FLOAT_EQ(target.optimization.image_count_scaler, 2.f);
        overrides.optimization_json = R"({"steps_scaler":1.5,"image_count_scaler":3,"image_count_scaler_total":1.5})";
        apply_explicit_training_overrides(target, overrides);
        EXPECT_FLOAT_EQ(target.optimization.steps_scaler, 1.5f);
        EXPECT_FLOAT_EQ(target.optimization.image_count_scaler, 3.f);
    }

    // Catches a decoder that rejects keys it does not know, which would break opening newer files.
    TEST_F(TrainingParametersTest, FullOptimizationDecoderIgnoresUnknownKeys) {
        const auto params = OptimizationParameters::mrnf_defaults();
        auto json = params.to_json();
        json["future_bookkeeping"] = {{"arbitrary", true}};
        EXPECT_EQ(OptimizationParameters::from_json(json).to_json(), params.to_json());
    }

    // Catches warning on every file saved before the removal, which all carry the old 0.15 default.
    TEST_F(TrainingParametersTest, RemovedOversizeSplitWarnsOnlyForChangedValues) {
        std::vector<std::string> warnings;
        const auto token = lfs::core::Logger::get().add_log_handler(
            [&warnings](const lfs::core::LogLevel level, const lfs::core::SourceSite&, const std::string_view message) {
                if (level == lfs::core::LogLevel::Warn && message.find("oversize_split_fraction") != std::string_view::npos)
                    warnings.emplace_back(message);
            });
        auto json = OptimizationParameters::mrnf_defaults().to_json();
        for (const float fraction : {0.15f, 0.0f, 0.3f}) {
            json["oversize_split_fraction"] = fraction;
            (void)OptimizationParameters::from_json(json);
        }
        lfs::core::Logger::get().remove_log_handler(token);
        EXPECT_EQ(warnings.size(), 1u);
    }

    // Catches validation accepting a zero, negative or non-finite image share.
    TEST_F(TrainingParametersTest, ImageCountScalerMustBeFiniteAndPositive) {
        for (const float invalid : {0.f, -1.f, std::numeric_limits<float>::infinity(),
                                    std::numeric_limits<float>::quiet_NaN()}) {
            auto params = OptimizationParameters::mrnf_defaults();
            params.image_count_scaler = invalid;
            EXPECT_NE(params.validate().find("image_count_scaler must be finite and positive"), std::string::npos);
        }
    }

    TEST_F(TrainingParametersTest, POPSpaRoundTripsAndLegacyAdmmKeysAreIgnored) {
        OptimizationParameters params;
        EXPECT_FALSE(params.enable_sparsity);
        params.enable_sparsity = true;
        params.popspa_target_count = 12345;
        const auto json = params.to_json();
        for (const auto* key : {"sparsity_method", "sparsify_steps", "init_rho", "prune_ratio"})
            EXPECT_FALSE(json.contains(key)) << key;
        const auto restored = OptimizationParameters::from_json(json);
        EXPECT_TRUE(restored.enable_sparsity);
        EXPECT_EQ(restored.popspa_target_count, 12345);
        EXPECT_EQ(restored.resolved_total_iterations(), static_cast<int>(params.iterations) + 10000);
        EXPECT_TRUE(restored.validate().empty()) << restored.validate();

        // Files written while opacity ADMM existed still load: the ADMM keys are
        // ignored and their sparsity flag now runs POPSpa.
        auto legacy = json;
        legacy["sparsity_method"] = "opacity_admm";
        legacy["sparsify_steps"] = 15000;
        legacy["init_rho"] = 0.0005f;
        legacy["prune_ratio"] = 0.6f;
        const auto from_legacy = OptimizationParameters::from_json(legacy);
        EXPECT_TRUE(from_legacy.enable_sparsity);
        EXPECT_EQ(from_legacy.popspa_target_count, 12345);
        EXPECT_EQ(from_legacy.resolved_total_iterations(), restored.resolved_total_iterations());
        EXPECT_TRUE(from_legacy.validate().empty()) << from_legacy.validate();
    }

    TEST_F(TrainingParametersTest, POPSpaSnapshotMayTargetPostprocessingIterations) {
        lfs::core::param::TrainingParameters params;
        params.optimization.enable_sparsity = true;
        params.save_project_at_iteration = {params.optimization.iterations + 1};
        EXPECT_TRUE(params.validate().empty()) << params.validate();
        params.save_project_at_iteration = {static_cast<size_t>(params.optimization.resolved_total_iterations())};
        EXPECT_TRUE(params.validate().empty()) << params.validate();
        params.save_project_at_iteration = {static_cast<size_t>(params.optimization.resolved_total_iterations()) + 1};
        EXPECT_FALSE(params.validate().empty());
        params.optimization.enable_sparsity = false;
        params.save_project_at_iteration = {params.optimization.iterations + 1};
        EXPECT_FALSE(params.validate().empty());
        params.save_project_at_iteration = {params.optimization.iterations};
        EXPECT_TRUE(params.validate().empty()) << params.validate();
    }

    TEST_F(TrainingParametersTest, POPSpaRejectsInvalidConfigurationAndOverflow) {
        OptimizationParameters baseline;
        baseline.enable_sparsity = true;
        auto params = baseline;
        for (const auto member : {&OptimizationParameters::popspa_target_count,
                                  &OptimizationParameters::popspa_projection_interval}) {
            params = baseline;
            params.*member = 0;
            EXPECT_FALSE(params.validate().empty());
        }
        params = baseline;
        params.popspa_first_prune_count = params.popspa_target_count - 1;
        EXPECT_FALSE(params.validate().empty());
        params = baseline;
        params.popspa_sparsify_steps = std::numeric_limits<int>::max();
        EXPECT_FALSE(params.validate().empty());
        EXPECT_EQ(params.resolved_total_iterations(), std::numeric_limits<int>::max());
        for (const auto member : {
                 &OptimizationParameters::popspa_rho,
                 &OptimizationParameters::popspa_erank_weight,
                 &OptimizationParameters::popspa_thin_scale_weight,
                 &OptimizationParameters::popspa_erank_epsilon,
                 &OptimizationParameters::popspa_means_lr,
                 &OptimizationParameters::popspa_scales_lr,
                 &OptimizationParameters::popspa_opacities_lr,
                 &OptimizationParameters::popspa_quaternions_lr,
                 &OptimizationParameters::popspa_sh0_lr,
                 &OptimizationParameters::popspa_shn_lr,
                 &OptimizationParameters::popspa_ssim_weight,
             }) {
            for (const float value : {-1.0f, std::numeric_limits<float>::infinity(),
                                      std::numeric_limits<float>::quiet_NaN()}) {
                params = baseline;
                params.*member = value;
                EXPECT_FALSE(params.validate().empty());
            }
        }
        params = baseline;
        params.popspa_ssim_weight = 1.1f;
        EXPECT_FALSE(params.validate().empty());
    }

} // namespace

TEST_F(TrainingParametersTest, BuiltinLabelResetIgnoresSessionEdits) {
    for (const auto* strategy : {"mrnf", "mcmc", "igs+"}) {
        auto active = OptimizationParameters::defaults_for_strategy(strategy);
        const auto original = active.means_lr;
        active.means_lr = 0.0009f;
        const auto value = lfs::python::resolve_optimization_builtin_default(optimization_meta("means_lr"), active);
        EXPECT_FLOAT_EQ(std::any_cast<float>(value), original);
        EXPECT_FLOAT_EQ(active.means_lr, 0.0009f);
    }
}

TEST_F(TrainingParametersTest, BuiltinLabelResetPreservesDatasetAndStepScaling) {
    auto active = OptimizationParameters::defaults_for_strategy("mrnf");
    const auto baseline = active;
    active.steps_scaler = 3.0f;
    active.image_count_scaler = 2.0f;
    EXPECT_EQ(std::any_cast<size_t>(lfs::python::resolve_optimization_builtin_default(
                  optimization_meta("iterations"), active)),
              baseline.iterations * 2);
    EXPECT_EQ(std::any_cast<size_t>(lfs::python::resolve_optimization_builtin_default(
                  optimization_meta("refine_every"), active)),
              baseline.refine_every * 3);
}

TEST_F(TrainingParametersTest, BuiltinCapacityResetDoesNotReuseEditedCapacity) {
    auto active = OptimizationParameters::defaults_for_strategy("mrnf");
    const auto original = active.max_cap;
    active.max_cap = original * 2;
    EXPECT_EQ(std::any_cast<int>(lfs::python::resolve_optimization_builtin_default(
                  optimization_meta("max_cap"), active)),
              original);
}

TEST_F(TrainingParametersTest, DatasetConfigFromJsonRejectsMissingRequiredKeys) {
    const auto complete = lfs::core::param::DatasetConfig{}.to_json();
    const auto restored = lfs::core::param::DatasetConfig::from_json(complete);
    EXPECT_EQ(restored.to_json(), complete);

    for (const auto* key : {"data_path", "images", "resize_factor", "max_width", "test_every", "output_folder"}) {
        auto json = complete;
        json.erase(key);
        EXPECT_THROW((void)lfs::core::param::DatasetConfig::from_json(json), nlohmann::json::exception) << key;
    }
}

TEST_F(TrainingParametersTest, SessionChildSettingsAreNeverWritten) {
    using namespace std::chrono;
    auto optimization = OptimizationParameters::mrnf_defaults();
    optimization.colors_only = true;
    EXPECT_EQ(optimization.to_json(), OptimizationParameters::mrnf_defaults().to_json());
    lfs::core::param::DatasetConfig dataset;
    const auto unset = dataset.to_json();
    dataset.capture_day = local_days{year{2020} / March / 5};
    EXPECT_EQ(dataset.to_json(), unset);
}

TEST_F(TrainingParametersTest, ColorsOnlyFreezesGeometryAndKeepsTheColorSchedule) {
    auto params = OptimizationParameters::mrnf_defaults();
    params.enable_sparsity = true;
    params.iterations = 1500;
    const auto shs_lr = params.shs_lr;
    const auto late_lr_anneal = params.late_lr_anneal;
    params.freeze_all_but_colors();

    EXPECT_FALSE(params.enable_sparsity);
    EXPECT_EQ(params.resolved_total_iterations(), 1500);
    for (const float rate : {params.means_lr, params.means_lr_end, params.scaling_lr, params.scaling_lr_end,
                             params.rotation_lr, params.opacity_lr, params.opacity_decay, params.scale_decay,
                             params.max_flatness_ratio, params.max_elongation_ratio})
        EXPECT_EQ(rate, 0.0f);
    EXPECT_EQ(params.start_refine, 0u);
    EXPECT_EQ(params.stop_refine, 0u);
    EXPECT_EQ(params.grow_until_iter, 0u);
    EXPECT_GT(params.reset_every, params.iterations);
    EXPECT_EQ(params.ppisp_warmup_steps, 500);
    EXPECT_EQ(params.exposure_correction_grid_start_iter, 1000);
    EXPECT_EQ(params.shs_lr, shs_lr);
    EXPECT_EQ(params.late_lr_anneal, late_lr_anneal);
    EXPECT_TRUE(params.validate().empty()) << params.validate();
}

TEST_F(TrainingParametersTest, MaxElongationRatioJsonLegacyFallbackValidationAndProfiles) {
    // Projects saved before max_elongation_ratio existed omit the key; deserializing must keep it off
    // so older MRNF checkpoints/projects are not silently altered on resume.
    auto legacy_json = OptimizationParameters::mrnf_defaults().to_json();
    ASSERT_TRUE(legacy_json.contains("max_elongation_ratio"));
    EXPECT_FLOAT_EQ(legacy_json.at("max_elongation_ratio").get<float>(), 25.0f);
    legacy_json.erase("max_elongation_ratio");
    const auto restored_legacy = OptimizationParameters::from_json(legacy_json);
    EXPECT_FLOAT_EQ(restored_legacy.max_elongation_ratio, 0.0f);
    EXPECT_TRUE(restored_legacy.validate().empty()) << restored_legacy.validate();

    // Explicit values in [0, 100] (including <= 1 disabled values) round-trip and validate cleanly.
    for (const float ok : {0.0f, 0.5f, 1.0f, 5.0f, 25.0f, 100.0f}) {
        auto p = OptimizationParameters::mrnf_defaults();
        p.max_elongation_ratio = ok;
        EXPECT_TRUE(p.validate().empty()) << ok << ": " << p.validate();
        const auto rt = OptimizationParameters::from_json(p.to_json());
        EXPECT_FLOAT_EQ(rt.max_elongation_ratio, ok);
    }
    for (const float bad : {-0.1f, 100.1f, std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()}) {
        auto p = OptimizationParameters::mrnf_defaults();
        p.max_elongation_ratio = bad;
        EXPECT_FALSE(p.validate().empty()) << bad;
    }

    // LiDAR MRNF keeps a tight 5.0 cap while SfM MRNF uses the relaxed 25.0 default; MCMC/IGS+ stay 0.0.
    for (const auto* profile : {"lidar", "sfm"}) {
        const bool is_lidar = std::string_view(profile) == "lidar";
        auto mrnf = OptimizationParameters::mrnf_defaults();
        mrnf.apply_training_profile(profile);
        EXPECT_FLOAT_EQ(mrnf.max_elongation_ratio,
                        is_lidar ? 5.0f : OptimizationParameters::mrnf_defaults().max_elongation_ratio)
            << profile;

        auto mcmc = OptimizationParameters::mcmc_defaults();
        mcmc.apply_training_profile(profile);
        EXPECT_FLOAT_EQ(mcmc.max_elongation_ratio, 0.0f) << profile;

        auto igs = OptimizationParameters::igs_plus_defaults();
        igs.apply_training_profile(profile);
        EXPECT_FLOAT_EQ(igs.max_elongation_ratio, 0.0f) << profile;
    }

    // colors-only geometry freeze must disable both flatness and elongation caps even on LiDAR defaults.
    auto lidar_frozen = OptimizationParameters::lidar_defaults();
    ASSERT_GT(lidar_frozen.max_flatness_ratio, 0.0f);
    ASSERT_GT(lidar_frozen.max_elongation_ratio, 1.0f);
    lidar_frozen.freeze_all_but_colors();
    EXPECT_FLOAT_EQ(lidar_frozen.max_flatness_ratio, 0.0f);
    EXPECT_FLOAT_EQ(lidar_frozen.max_elongation_ratio, 0.0f);
}

TEST(TrainingScheduleTest, ScheduleNamesAreCanonical) {
    using lfs::core::param::canonical_training_schedule_name;
    using lfs::core::param::is_valid_training_schedule_name;
    for (const auto* const name : {"", "fast", "default", "auto"})
        EXPECT_EQ(canonical_training_schedule_name(name), "fast") << name;
    for (const auto* const name : {"linear", "classic"})
        EXPECT_EQ(canonical_training_schedule_name(name), "linear") << name;
    for (const auto* const name : {"quick", "Fast", "LINEAR", "fast ", "30000"}) {
        EXPECT_EQ(canonical_training_schedule_name(name), "") << name;
        EXPECT_FALSE(is_valid_training_schedule_name(name)) << name;
        auto params = OptimizationParameters::mrnf_defaults();
        params.training_schedule = name;
        const auto error = params.validate();
        EXPECT_NE(error.find("training_schedule must be 'fast' or 'linear'"), std::string::npos) << error;
    }

    // Only MRNF has a fast schedule.
    EXPECT_EQ(OptimizationParameters::mrnf_defaults().training_schedule, "fast");
    EXPECT_EQ(OptimizationParameters::lidar_defaults().training_schedule, "fast");
    EXPECT_EQ(OptimizationParameters::mcmc_defaults().training_schedule, "linear");
    EXPECT_EQ(OptimizationParameters::igs_plus_defaults().training_schedule, "linear");
}

// Versions up to 0.5.5 store neither the choice nor a marker. Their runs are linear and must stay so.
TEST_F(TrainingParametersTest, StoredRunsWithoutAScheduleStayLinear) {
    for (const auto* const strategy : {"mrnf", "mcmc", "igs+"}) {
        SCOPED_TRACE(strategy);
        const auto saved = OptimizationParameters::defaults_for_strategy(strategy);
        auto json = saved.to_json();
        ASSERT_EQ(json.erase("training_schedule"), 1u);
        ASSERT_FALSE(json.contains("fast_schedule"));
        const auto restored = OptimizationParameters::from_json(json);
        EXPECT_EQ(restored.training_schedule, "linear");
        EXPECT_FALSE(restored.fast_schedule);
        for (const auto& field : lfs::core::param::step_counts)
            EXPECT_EQ(restored.*field.member, saved.*field.member) << field.name;
        EXPECT_TRUE(restored.validate().empty()) << restored.validate();
        EXPECT_EQ(restored.to_json().at("training_schedule"), "linear");
    }

    // Runs with the marker but no choice are automatic ones.
    auto automatic = OptimizationParameters::mrnf_defaults();
    automatic.apply_automatic_schedule(600);
    auto json = automatic.to_json();
    json.erase("training_schedule");
    EXPECT_EQ(OptimizationParameters::from_json(json).to_json(), automatic.to_json());
}

TEST_F(TrainingParametersTest, StoredScheduleNamesAreCanonicalOrRejected) {
    auto json = OptimizationParameters::mrnf_defaults().to_json();
    for (const auto& [stored, expected] : std::vector<std::pair<std::string, std::string>>{
             {"fast", "fast"},
             {"auto", "fast"},
             {"linear", "linear"},
             {"classic", "linear"}}) {
        json["training_schedule"] = stored;
        EXPECT_EQ(OptimizationParameters::from_json(json).training_schedule, expected) << stored;
    }

    // A run saved with an unknown name still opens, on the schedule of its steps.
    json["training_schedule"] = "quick";
    EXPECT_EQ(OptimizationParameters::from_json(json).training_schedule, "linear");
    auto automatic = OptimizationParameters::mrnf_defaults();
    automatic.apply_automatic_schedule(600);
    auto automatic_json = automatic.to_json();
    automatic_json["training_schedule"] = "quick";
    EXPECT_EQ(OptimizationParameters::from_json(automatic_json).to_json(), automatic.to_json());

    // A parameter file with that name is a mistake to report.
    const auto path = std::filesystem::temp_directory_path() / "lfs_training_parameters_unknown_schedule.json";
    std::ofstream(path) << json.dump();
    const auto rejected = lfs::core::param::read_optim_params_from_json(path);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    ASSERT_FALSE(rejected.has_value());
    EXPECT_NE(rejected.error().find("training_schedule"), std::string::npos) << rejected.error();
}

TEST_F(TrainingParametersTest, ApplyTrainingScheduleSetsTheStepsForTheDataset) {
    for (const float scaler : {1.0f, 2.0f}) {
        SCOPED_TRACE(scaler);
        auto fast = OptimizationParameters::mrnf_defaults();
        fast.apply_automatic_schedule(static_cast<size_t>(300.0f * scaler));
        auto linear = OptimizationParameters::mrnf_defaults();
        linear.apply_classic_mrnf_schedule_defaults(scaler);
        linear.training_schedule = "linear";

        auto params = fast;
        params.apply_training_schedule("linear");
        EXPECT_EQ(params.to_json(), linear.to_json());
        params.apply_training_schedule("quick");
        EXPECT_EQ(params.to_json(), linear.to_json());
        params.apply_training_schedule("fast");
        EXPECT_EQ(params.to_json(), fast.to_json());
    }

    // A run length the user chose is linear already and stays.
    auto typed = OptimizationParameters::mrnf_defaults();
    typed.iterations = 12'000;
    typed.apply_training_schedule("linear");
    EXPECT_EQ(typed.iterations, 12'000u);

    // Runs that cannot be automatic keep their steps and remember the choice.
    auto gut = OptimizationParameters::mrnf_defaults();
    gut.gut = true;
    gut.apply_training_schedule("fast");
    EXPECT_EQ(gut.training_schedule, "fast");
    EXPECT_FALSE(gut.fast_schedule);
    EXPECT_EQ(gut.iterations, 30'000u);
    auto mcmc = OptimizationParameters::mcmc_defaults();
    mcmc.apply_training_schedule("fast");
    EXPECT_FALSE(mcmc.fast_schedule);
    EXPECT_EQ(mcmc.iterations, OptimizationParameters::mcmc_defaults().iterations);
}
