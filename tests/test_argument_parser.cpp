/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "app/slam_cli_progress.hpp"
#include "core/image_io.hpp"
#include "core/optimization_properties.hpp"
#include "core/parameter_manager.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/project_path.hpp"
#include "core/property_registry.hpp"
#include "core/schedule_policy.hpp"
#include "io/argument_parser.hpp"
#include "io/video/video_color.hpp"
#include "licht_test_support.hpp"

using lfs::core::param::apply_explicit_training_overrides;

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

    std::string make_test_path(const char* name) {
        const auto path = std::filesystem::temp_directory_path() / name;
        std::filesystem::create_directories(path);
        return path.string();
    }

} // namespace

TEST(ArgumentParserTest, HeadlessScriptsWithoutDatasetPreserveOrderAndUtf8Paths) {
    const char* argv[]{"LichtFeld-Studio", "--headless", "--python-script", "local check.py",
                       "--python-script", "caf\xc3\xa9.py"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.headless);
    EXPECT_TRUE((*parsed)->dataset.data_path.empty());
    ASSERT_EQ((*parsed)->python_scripts.size(), 2);
    EXPECT_EQ(lfs::core::path_to_utf8((*parsed)->python_scripts[0]), "local check.py");
    EXPECT_EQ(lfs::core::path_to_utf8((*parsed)->python_scripts[1]), "caf\xc3\xa9.py");
}

TEST(ArgumentParserTest, HeadlessStillRequiresSourceWithoutScriptsOrWithTcp) {
    const auto initial = (std::filesystem::path(make_test_path("lfs_headless_script_init")) / "initial.ply").string();
    std::ofstream(initial).put('\n');
    for (const std::vector<const char*> argv : {
             std::vector<const char*>{"LichtFeld-Studio", "--headless"},
             {"LichtFeld-Studio", "--headless", "--python-script", "check.py", "--tcp-connection"},
             {"LichtFeld-Studio", "--headless", "--python-script", "check.py", "--init", initial.c_str()}}) {
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
        ASSERT_FALSE(parsed);
        EXPECT_NE(parsed.error().find("requires --data-path or --resume"), std::string::npos) << parsed.error();
    }
}

TEST(ArgumentParserTest, TemporalTrainingRequiresAnExplicitHeadlessManifest) {
    const lfs::test::licht::TemporaryDirectory temp("lfs-temporal-cli");
    const auto directory = temp.path.string();
    const auto manifest = (std::filesystem::path(directory) / "sequence.json").string();
    std::ofstream(manifest) << "{}";
    const char* argv[]{"LichtFeld-Studio", "--headless", "--temporal", "-d", manifest.c_str(),
                       "-o", directory.c_str(), "--strategy", "mrnf", "--no-download"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_TRUE((*parsed)->temporal_training);
    EXPECT_FALSE((*parsed)->optimization.calibration_correction);
    EXPECT_FALSE((*parsed)->optimization.use_exposure_correction);

    auto skybox = **parsed;
    skybox.optimization.bg_mode = lfs::core::param::BackgroundMode::Skysphere;
    EXPECT_NE(skybox.validate().find("skysphere"), std::string::npos);

    auto per_day = **parsed;
    per_day.optimization.session_colors = true;
    EXPECT_NE(per_day.validate().find("all capture times"), std::string::npos);

    auto incompatible = **parsed;
    incompatible.optimization.use_exposure_correction = true;
    EXPECT_NE(incompatible.validate().find("fixed calibration and appearance"), std::string::npos);
    incompatible.optimization.use_exposure_correction = false;
    incompatible.optimization.enable_eval = true;
    EXPECT_NE(incompatible.validate().find("evaluation"), std::string::npos);

    auto gut = **parsed;
    gut.optimization.gut = true;
    EXPECT_EQ(gut.validate(), "");
    for (const char* strategy : {"mcmc", "igs+"}) {
        argv[8] = strategy;
        const auto supported = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(supported) << supported.error();
        EXPECT_EQ((*supported)->optimization.strategy, strategy);
        EXPECT_EQ((*supported)->validate(), "");
    }
    const auto output = (std::filesystem::path(directory) / "after-validation").string();
    argv[6] = output.c_str();
    argv[8] = "igs+";
    argv[9] = "--gut";
    const auto rejected = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(rejected);
    EXPECT_NE(rejected.error().find("GUT"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(output));
    argv[8] = "mcmc";
    ASSERT_TRUE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv));
    EXPECT_TRUE(std::filesystem::is_directory(output));

    argv[1] = "--no-download";
    const auto without_headless = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(without_headless);
    EXPECT_NE(without_headless.error().find("--temporal requires --headless"), std::string::npos);
}

TEST(ArgumentParserTest, TemporalTrainingAcceptsOnlyPlyExport) {
    const auto directory = make_test_path("lfs_temporal_export_format");
    const auto manifest = (std::filesystem::path(directory) / "sequence.json").string();
    std::ofstream(manifest) << "{}";
    const char* argv[]{"LichtFeld-Studio", "--headless", "--temporal", "-d", manifest.c_str(),
                       "-o", directory.c_str(), "--strategy", "mrnf", "--no-download", "--export", "ply"};
    const auto parse = [&] {
        return lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    };
    const auto ply = parse();
    ASSERT_TRUE(ply) << ply.error();
    for (const char* formats : {"spz", "ply,spz"}) {
        argv[std::size(argv) - 1] = formats;
        const auto result = parse();
        ASSERT_FALSE(result) << formats;
        EXPECT_NE(result.error().find("Temporal training supports PLY as its optional splat export format"), std::string::npos);
    }
}

// An untrained .licht on --data-path is its own destination, so
// --output-path is optional and the project stays bound for the run.
TEST(ArgumentParserTest, DataPathLichtWithoutOutputPathBindsProject) {
    const auto directory =
        make_test_path("lfs_arg_parser_dataset_project");
    const auto project =
        std::filesystem::path(directory) / "project.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "-d",
        project_text.c_str(),
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_EQ((*parsed)->dataset_project, project);
    EXPECT_TRUE((*parsed)->dataset.data_path.empty());
    EXPECT_TRUE((*parsed)->dataset.output_path.empty());
    EXPECT_FALSE((*parsed)->dataset.output_path_explicit);
}

TEST(ArgumentParserTest, GutValidatesFeatureCapabilitiesWithoutChanging3DGS) {
    const auto data_path = make_test_path("lfs_backend_validation_data");
    const auto output_path = make_test_path("lfs_backend_validation_output");
    struct Case {
        const char* flag;
        const char* label;
        const char* field;
        bool supported_by_gut;
    };
    const Case cases[] = {
        {"--enable-mip", "Mip Filter", "mip_filter", false},
        {"--use-depth-loss", "Depth Loss", "use_depth_loss", true},
        {"--use-normal-loss", "Normal Loss", "use_normal_loss", true},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.flag);
        const char* argv[] = {
            "LichtFeld-Studio",
            "-d",
            data_path.c_str(),
            "-o",
            output_path.c_str(),
            "--strategy",
            "mcmc",
            test.flag,
            "--gut",
        };
        const auto gut = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        if (test.supported_by_gut) {
            ASSERT_TRUE(gut.has_value()) << gut.error();
            EXPECT_TRUE((*gut)->optimization.gut);
            EXPECT_TRUE((*gut)->optimization.to_json().at(test.field).get<bool>());
        } else {
            ASSERT_FALSE(gut.has_value());
            EXPECT_NE(gut.error().find("3DGUT"), std::string::npos);
            EXPECT_NE(gut.error().find("3DGS"), std::string::npos);
            EXPECT_EQ(gut.error().find("FastGS"), std::string::npos);
            EXPECT_NE(gut.error().find(test.label), std::string::npos);
        }

        const auto standard_3dgs = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)) - 1, argv);
        ASSERT_TRUE(standard_3dgs.has_value()) << standard_3dgs.error();
        EXPECT_FALSE((*standard_3dgs)->optimization.gut);
        EXPECT_TRUE((*standard_3dgs)->optimization.to_json().at(test.field).get<bool>());
    }
}

TEST(ArgumentParserTest, GutAcceptsUndistort) {
    const auto data_path = make_test_path("lfs_gut_undistort_data");
    const auto output_path = make_test_path("lfs_gut_undistort_output");
    const char* argv[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--strategy",
        "mcmc",
        "--gut",
        "--undistort",
    };

    const auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.gut);
    EXPECT_TRUE((*parsed)->optimization.undistort);
}

TEST(ArgumentParserTest, ExplicitBackendSelectionAndLegacyAlias) {
    const auto data = make_test_path("lfs_backend_identity_data");
    const auto output = make_test_path("lfs_backend_identity_output");
    for (const auto* name : {"3dgs", "3dgut", "unknown"}) {
        SCOPED_TRACE(name);
        const char* argv[] = {"LichtFeld-Studio", "-d", data.c_str(), "-o", output.c_str(),
                              "--strategy", "mcmc", "--raster-backend", name, "--gut"};
        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)) - 1, argv);
        if (std::string_view(name) == "unknown") {
            ASSERT_FALSE(parsed.has_value());
            EXPECT_NE(parsed.error().find("--raster-backend"), std::string::npos);
            continue;
        }
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        const bool gut = std::string_view(name) == "3dgut";
        EXPECT_EQ((*parsed)->optimization.gut, gut);
        // The explicit CLI selection must also survive checkpoint overrides.
        lfs::core::param::TrainingParameters restored;
        restored.optimization.gut = !gut;
        apply_explicit_training_overrides(restored, (*parsed)->overrides);
        EXPECT_EQ(restored.optimization.gut, gut);
        const auto combined = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_EQ(combined.has_value(), gut);
        const char* reversed_argv[] = {"LichtFeld-Studio", "-d", data.c_str(), "-o", output.c_str(),
                                       "--strategy", "mcmc", "--gut", "--raster-backend", name};
        const auto reversed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(reversed_argv)), reversed_argv);
        ASSERT_EQ(reversed.has_value(), gut);
        if (gut) {
            EXPECT_TRUE((*reversed)->optimization.gut);
        } else {
            EXPECT_NE(combined.error().find("Conflicting --gut"), std::string::npos);
            EXPECT_NE(reversed.error().find("Conflicting --gut"), std::string::npos);
        }
    }
}

TEST(ArgumentParserTest, ExplicitGutBackendAcceptsUndistort) {
    const auto data = make_test_path("lfs_explicit_gut_undistort_data");
    const auto output = make_test_path("lfs_explicit_gut_undistort_output");
    const char* argv[] = {"LichtFeld-Studio", "-d", data.c_str(), "-o", output.c_str(),
                          "--strategy", "mcmc", "--raster-backend", "3dgut", "--undistort"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.gut);
    EXPECT_TRUE((*parsed)->optimization.undistort);
}

TEST(ArgumentParserTest, BackendCliOverrideReplacesConfigAliasesTogether) {
    const auto data = make_test_path("lfs_backend_config_data");
    const auto output = make_test_path("lfs_backend_config_output");
    const auto config = std::filesystem::path(output) / "backend.json";
    auto params = lfs::core::param::OptimizationParameters::mcmc_defaults();
    params.gut = true;
    {
        std::ofstream file(config);
        file << params.to_json();
    }
    const auto config_text = config.string();
    const char* argv[] = {"LichtFeld-Studio", "-d", data.c_str(), "-o", output.c_str(),
                          "--config", config_text.c_str(), "--raster-backend", "3dgs"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_FALSE((*parsed)->optimization.gut);
    lfs::core::param::TrainingParameters restored;
    restored.optimization.gut = true;
    apply_explicit_training_overrides(restored, (*parsed)->overrides);
    EXPECT_FALSE(restored.optimization.gut);
}

TEST(ArgumentParserTest, ConfigBackendDisagreementIsRejected) {
    const auto data = make_test_path("lfs_backend_legacy_config_data");
    const auto output = make_test_path("lfs_backend_legacy_config_output");
    const auto config = std::filesystem::path(output) / "backend.json";
    auto params = lfs::core::param::OptimizationParameters::mcmc_defaults();
    params.gut = true;
    auto json = params.to_json();
    json["raster_backend"] = "3dgs";
    {
        std::ofstream file(config);
        file << json;
    }
    const auto config_text = config.string();
    const char* argv[] = {"LichtFeld-Studio", "-d", data.c_str(), "-o", output.c_str(),
                          "--config", config_text.c_str()};
    const auto conflict = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(conflict.has_value());
    EXPECT_NE(conflict.error().find("Conflicting raster_backend"), std::string::npos);

    json.erase("gut");
    {
        std::ofstream file(config);
        file << json;
    }
    const auto named = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(named.has_value()) << named.error();
    EXPECT_FALSE((*named)->optimization.gut);
}

TEST(ArgumentParserTest, ViewerBackendSelectionSurvivesParameterDefaults) {
    const auto directory = make_test_path("lfs_view_backend_identity");
    const auto path = std::filesystem::path(directory) / "session.licht";
    std::ofstream(path).put('\n');
    const auto path_text = path.string();
    for (const bool legacy : {false, true}) {
        const char* argv[] = {"LichtFeld-Studio", "-v", path_text.c_str(),
                              legacy ? "--gut" : "--raster-backend", "3dgut"};
        const auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)) - (legacy ? 1 : 0), argv);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        EXPECT_TRUE((*parsed)->optimization.gut);
        lfs::core::param::TrainingParameters restored;
        apply_explicit_training_overrides(restored, (*parsed)->overrides);
        EXPECT_TRUE(restored.optimization.gut);
    }
}

// Catches input paths stored as typed: a project trained from paths relative to the launch folder could not find its
// images or initial splats when evaluated or resumed from another folder.
TEST(ArgumentParserTest, RelativeInputPathsAreStoredAbsolute) {
    const auto launch = std::filesystem::path(make_test_path("lfs_arg_parser_relative_inputs"));
    std::filesystem::create_directories(launch / "scene");
    std::ofstream(launch / "scene" / "init.ply").put('\n');
    std::ofstream(launch / "scene" / "extra.ply").put('\n');
    std::ofstream(launch / "scene" / "scan.obj").put('\n');
    const auto output = make_test_path("lfs_arg_parser_relative_inputs_output");

    const auto previous = std::filesystem::current_path();
    std::filesystem::current_path(launch);
    const auto cwd = std::filesystem::current_path();
    const char* argv[] = {
        "LichtFeld-Studio", "--headless", "-d", "scene", "-o", output.c_str(),
        "--init", "./scene/init.ply", "--add-splat", "scene/../scene/extra.ply",
        "--noise-infill-mesh", "./scene/scan.obj"};
    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    std::filesystem::current_path(previous);

    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_EQ((*parsed)->dataset.data_path, cwd / "scene");
    ASSERT_TRUE((*parsed)->init_path);
    EXPECT_EQ(lfs::core::utf8_to_path(*(*parsed)->init_path), cwd / "scene" / "init.ply");
    ASSERT_EQ((*parsed)->add_splat_paths.size(), 1u);
    EXPECT_EQ((*parsed)->add_splat_paths[0], cwd / "scene" / "extra.ply");
    EXPECT_EQ(lfs::core::utf8_to_path((*parsed)->optimization.noise_infill_mesh), cwd / "scene" / "scan.obj");
}

// Catches the flag not reaching the optimization parameters or values the converter cannot allocate passing parse.
TEST(ArgumentParserTest, InitMeshResolutionIsParsedAndBounded) {
    const auto data_path = make_test_path("lfs_arg_parser_mesh_resolution_data");
    const auto output_path = make_test_path("lfs_arg_parser_mesh_resolution_output");
    for (const auto& [value, accepted] : {std::pair{"512", true}, std::pair{"15", false}, std::pair{"2049", false}}) {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
            "--output-path", output_path.c_str(), "--init-mesh-resolution", value};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_EQ(parsed.has_value(), accepted) << value;
        if (accepted)
            EXPECT_EQ((*parsed)->optimization.init_mesh_resolution, 512);
        else
            EXPECT_NE(parsed.error().find("init_mesh_resolution"), std::string::npos) << parsed.error();
    }
}

// Catches the flag not reaching the optimization parameters, or a missing mesh passing parse.
TEST(ArgumentParserTest, NoiseInfillMeshIsParsedAndMustExist) {
    const auto data_path = make_test_path("lfs_arg_parser_noise_infill_data");
    const auto output_path = make_test_path("lfs_arg_parser_noise_infill_output");
    const auto mesh_path = (std::filesystem::path(make_test_path("lfs_arg_parser_noise_infill_mesh")) / "scan.obj").string();
    std::filesystem::remove(mesh_path);
    const char* argv[] = {
        "LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
        "--output-path", output_path.c_str(), "--noise-infill-mesh", mesh_path.c_str()};
    const auto missing = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(missing);
    EXPECT_NE(missing.error().find("Noise infill mesh does not exist"), std::string::npos) << missing.error();

    std::ofstream(mesh_path).put('\n');
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_EQ((*parsed)->optimization.noise_infill_mesh, mesh_path);
    std::filesystem::remove(mesh_path);
}

// Catches an evaluation that would run without the mesh the green infill needs and only warn at its end, or a stop whose
// message does not name the flags to add.
TEST(ArgumentParserTest, EvalGreenInfillWithoutAMeshStopsNamingTheFlagsToAdd) {
    const auto data_path = make_test_path("lfs_arg_parser_green_infill_data");
    const auto output_path = make_test_path("lfs_arg_parser_green_infill_output");
    {
        const char* argv[] = {"LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
                              "--output-path", output_path.c_str(), "--eval-green-infill"};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed);
        EXPECT_NE(parsed.error().find("--noise-infill-mesh"), std::string::npos) << parsed.error();
        EXPECT_NE(parsed.error().find("--eval-mask mesh:"), std::string::npos) << parsed.error();
    }
    {
        const char* argv[] = {"LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
                              "--output-path", output_path.c_str(), "--eval-green-infill", "--eval-mask", "bbox:0,0,0,1,1,1"};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed) << "a box is no mesh";
        EXPECT_NE(parsed.error().find("needs a mesh"), std::string::npos) << parsed.error();
    }
}

// Catches the mesh check running before the config file is read, which rejects a mesh only the config names, and a config
// that turns the option on without a mesh passing the check.
TEST(ArgumentParserTest, EvalGreenInfillTakesItsMeshFromTheConfigFile) {
    const auto dir = std::filesystem::path(make_test_path("lfs_arg_parser_green_infill_config"));
    const auto data_path = (dir / "data").string();
    const auto output_path = (dir / "output").string();
    const auto config_path = (dir / "optimization.json").string();
    const auto mesh_path = (dir / "scan.obj").string();
    std::filesystem::create_directories(data_path);
    std::filesystem::create_directories(output_path);
    std::ofstream(mesh_path).put('\n');
    const auto parse_with = [&](const nlohmann::json& fields) {
        auto config = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
        config.update(fields);
        std::ofstream(config_path) << config.dump(2);
        const char* argv[] = {"LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
                              "--output-path", output_path.c_str(), "--config", config_path.c_str(), "--eval-green-infill"};
        return lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    };
    for (const nlohmann::json& fields : {nlohmann::json{{"noise_infill_mesh", mesh_path}},
                                         nlohmann::json{{"enable_eval", true}, {"eval_mask", "mesh:" + mesh_path}}}) {
        SCOPED_TRACE(fields.dump());
        const auto parsed = parse_with(fields);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_TRUE((*parsed)->optimization.eval_green_infill);
    }
    const auto without_mesh = parse_with(nlohmann::json::object());
    ASSERT_FALSE(without_mesh);
    EXPECT_NE(without_mesh.error().find("needs a mesh"), std::string::npos) << without_mesh.error();
}

// Catches the flag not turning the evaluation on, or one of the two meshes not being taken.
TEST(ArgumentParserTest, EvalGreenInfillTakesEitherMesh) {
    const auto data_path = make_test_path("lfs_arg_parser_green_infill_data");
    const auto output_path = make_test_path("lfs_arg_parser_green_infill_output");
    const auto mesh_path = (std::filesystem::path(make_test_path("lfs_arg_parser_green_infill_mesh")) / "scan.obj").string();
    std::ofstream(mesh_path).put('\n');
    const auto eval_mask = "mesh:" + mesh_path;
    for (const std::array<const char*, 2> mesh : {std::array<const char*, 2>{"--noise-infill-mesh", mesh_path.c_str()},
                                                  std::array<const char*, 2>{"--eval-mask", eval_mask.c_str()}}) {
        SCOPED_TRACE(mesh[0]);
        const char* argv[] = {"LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
                              "--output-path", output_path.c_str(), "--eval-green-infill", mesh[0], mesh[1]};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_TRUE((*parsed)->optimization.eval_green_infill);
        EXPECT_TRUE((*parsed)->optimization.enable_eval);
        const auto found = lfs::core::param::eval_green_infill_mesh((*parsed)->optimization);
        ASSERT_TRUE(found);
        EXPECT_EQ(lfs::core::utf8_to_path(std::string(*found)), std::filesystem::path(mesh_path));
    }
    std::filesystem::remove(mesh_path);
}

// Catches an evaluation option missing from the eval command's help, or one without its description.
TEST(ArgumentParserTest, EvalHelpDescribesTheEvaluationOptions) {
    const char* argv[] = {"LichtFeld-Studio", "eval", "--help"};
    testing::internal::CaptureStdout();
    const auto parsed = lfs::io::args::parse_args(static_cast<int>(std::size(argv)), argv);
    std::fflush(stdout);
    const std::string help = testing::internal::GetCapturedStdout();
    ASSERT_TRUE(parsed);
    EXPECT_TRUE(std::holds_alternative<lfs::io::args::HelpMode>(*parsed));
    for (const char* flag : {"--eval-all", "--eval-mask", "--eval-mask-report", "--eval-mask-opacity", "--eval-flip",
                             "--eval-green-infill", "--noise-infill-mesh", "--no-save-eval-images",
                             "--no-calibration-correction"})
        EXPECT_NE(help.find(flag), std::string::npos) << flag;
    EXPECT_NE(help.find("opaque green filling the inside of a mesh"), std::string::npos) << help;
}

TEST(ArgumentParserTest, RejectsUnknownLogLevels) {
    const auto data_path = make_test_path("lfs_arg_parser_log_level_data");
    const auto output_path = make_test_path("lfs_arg_parser_log_level_output");
    for (const std::string level : {"nonsense", "5", "", "fatal"}) {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
            "--output-path", output_path.c_str(), "--log-level", level.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed) << level;
        EXPECT_NE(parsed.error().find("log level"), std::string::npos) << parsed.error();
        EXPECT_NE(parsed.error().find(level), std::string::npos) << parsed.error();
    }
}

TEST(ArgumentParserTest, LogLevelsAreCaseInsensitiveAndKeepAliases) {
    const auto data_path = make_test_path("lfs_arg_parser_log_alias_data");
    const auto output_path = make_test_path("lfs_arg_parser_log_alias_output");
    for (const std::string level : {"TRACE", "performance", "WARNING"}) {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
            "--output-path", output_path.c_str(), "--log-level", level.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
    }
}

TEST(ArgumentParserTest,
     GuiProjectAndResumeLichtSelectProjectOpenFlow) {
    const auto directory =
        make_test_path("lfs_arg_parser_project");
    const auto project =
        std::filesystem::path(directory) /
        "session.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();

    const char* project_argv[] = {
        "LichtFeld-Studio",
        "-v",
        project_text.c_str(),
    };
    auto project_parsed =
        lfs::io::args::parse_args_and_params(
            static_cast<int>(
                std::size(project_argv)),
            project_argv);
    ASSERT_TRUE(project_parsed)
        << project_parsed.error();
    EXPECT_EQ(
        (*project_parsed)->project_path,
        project);
    EXPECT_FALSE(
        (*project_parsed)->resume_project);

    const char* resume_argv[] = {
        "LichtFeld-Studio",
        "--resume",
        project_text.c_str(),
    };
    auto resume_parsed =
        lfs::io::args::parse_args_and_params(
            static_cast<int>(
                std::size(resume_argv)),
            resume_argv);
    ASSERT_TRUE(resume_parsed)
        << resume_parsed.error();
    EXPECT_EQ(
        (*resume_parsed)->resume_project,
        project);
    EXPECT_FALSE(
        (*resume_parsed)->resume_checkpoint);
}

// Catches the compare subcommand falling through to training, losing its flags, or accepting masks it cannot
// build without a trained model.
TEST(ArgumentParserTest, CompareSubcommandParsesAndRejectsTrainedModelMasks) {
    const auto directory = std::filesystem::path(make_test_path("lfs_arg_parser_compare"));
    std::filesystem::create_directories(directory / "reference");
    std::filesystem::create_directories(directory / "test");
    const auto reference = (directory / "reference").string();
    const auto test = (directory / "test").string();
    const auto splat = (directory / "init.ply").string();
    std::ofstream(splat).put('\n');
    const auto splat_spec = "splat:" + splat;

    const char* argv[] = {"LichtFeld-Studio", "compare", reference.c_str(), test.c_str(), "--eval-mask",
                          splat_spec.c_str(), "--eval-mask-opacity", "0.5", "--eval-space", "undistorted",
                          "--eval-flip", "--eval-bit-depth", "16", "--save-images"};
    const auto parsed = lfs::io::args::parse_args(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    const auto* mode = std::get_if<lfs::io::args::CompareMode>(&*parsed);
    ASSERT_NE(mode, nullptr);
    const auto& evaluation = mode->params.evaluation;
    EXPECT_EQ(evaluation.eval_mask, "splat:" + lfs::core::path_to_utf8(std::filesystem::weakly_canonical(splat)));
    EXPECT_FLOAT_EQ(evaluation.eval_mask_opacity, 0.5f);
    EXPECT_EQ(evaluation.eval_space, lfs::core::param::EvalSpace::Undistorted);
    EXPECT_TRUE(evaluation.eval_flip);
    EXPECT_TRUE(evaluation.enable_save_eval_images);
    EXPECT_EQ(evaluation.eval_bit_depth, lfs::core::param::EvalBitDepth::Sixteen);
    EXPECT_FALSE(evaluation.calibration_correction);
    EXPECT_EQ(mode->params.output_path, std::filesystem::weakly_canonical(directory) / "test_compare");

    for (const std::vector<const char*>& bad : std::vector<std::vector<const char*>>{
             {"LichtFeld-Studio", "compare", reference.c_str(), test.c_str(), "--eval-mask", "cropbox"},
             {"LichtFeld-Studio", "compare", reference.c_str(), test.c_str(), "--eval-mask", "depth:1,2"},
             {"LichtFeld-Studio", "compare", reference.c_str(), test.c_str(), "--eval-mask", "points:2,3"},
             {"LichtFeld-Studio", "compare", reference.c_str(), test.c_str(), "--eval-mask", splat_spec.c_str(),
              "--eval-mask-opacity", "1.5"},
             {"LichtFeld-Studio", "compare", reference.c_str(), splat.c_str()}}) {
        EXPECT_FALSE(lfs::io::args::parse_args(static_cast<int>(bad.size()), bad.data())) << bad.back();
    }
}

// Catches rejecting --eval-space on a resume, where --undistort comes from the project.
TEST(ArgumentParserTest, EvalSpaceOnResumeTrustsTheProjectsUndistort) {
    const auto project = std::filesystem::path(make_test_path("lfs_arg_parser_resume_eval_space")) / "session.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();
    const char* resume[] = {"LichtFeld-Studio", "--headless", "--resume", project_text.c_str(),
                            "--eval", "--eval-space", "undistorted"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(resume)), resume);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_EQ((*parsed)->optimization.eval_space, lfs::core::param::EvalSpace::Undistorted);

    const char* fresh[] = {"LichtFeld-Studio", "--eval", "--eval-space", "undistorted"};
    EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(fresh)), fresh));
}

// Catches the eval subcommand training the model, resuming without evaluation,
// or capping the splat count of a loaded splat file.
TEST(ArgumentParserTest, EvalSubcommandEvaluatesTheModelWithoutTraining) {
    const auto directory = std::filesystem::path(make_test_path("lfs_arg_parser_eval_subcommand"));
    const auto project = directory / "session.licht";
    const auto splat = directory / "model.ply";
    std::ofstream(project).put('\n');
    std::ofstream(splat).put('\n');
    const auto project_text = project.string();
    const auto splat_text = splat.string();
    const auto output_text = (directory / "eval").string();
    const auto data_text = directory.string();

    const char* project_argv[] = {"LichtFeld-Studio", "eval", project_text.c_str(), "-o", output_text.c_str(),
                                  "--eval-mask", "depth:1,2", "--eval-flip"};
    auto parsed = lfs::io::args::parse_args(static_cast<int>(std::size(project_argv)), project_argv);
    ASSERT_TRUE(parsed) << parsed.error();
    auto* mode = std::get_if<lfs::io::args::TrainingMode>(&*parsed);
    ASSERT_NE(mode, nullptr);
    EXPECT_TRUE(mode->params->evaluate_only);
    EXPECT_TRUE(mode->params->optimization.headless);
    EXPECT_TRUE(mode->params->optimization.enable_eval);
    EXPECT_TRUE(mode->params->optimization.eval_flip);
    EXPECT_EQ(mode->params->resume_project, project);

    const char* splat_argv[] = {"LichtFeld-Studio", "eval", splat_text.c_str(), "-d", data_text.c_str(),
                                "-o", output_text.c_str(), "--eval-all", "--enable-mip", "--max-cap", "1000"};
    parsed = lfs::io::args::parse_args(static_cast<int>(std::size(splat_argv)), splat_argv);
    ASSERT_TRUE(parsed) << parsed.error();
    mode = std::get_if<lfs::io::args::TrainingMode>(&*parsed);
    ASSERT_NE(mode, nullptr);
    EXPECT_TRUE(mode->params->evaluate_only);
    EXPECT_TRUE(mode->params->optimization.eval_all);
    EXPECT_TRUE(mode->params->optimization.mip_filter);
    EXPECT_EQ(mode->params->optimization.max_cap, 0);
    ASSERT_TRUE(mode->params->init_path);
    EXPECT_EQ(lfs::core::utf8_to_path(*mode->params->init_path), splat);
}

TEST(ArgumentParserTest, EvalSubcommandRejectsTrainingOptionsAndMissingInputs) {
    const auto directory = std::filesystem::path(make_test_path("lfs_arg_parser_eval_subcommand_errors"));
    const auto project = directory / "session.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();
    const auto splat_text = (directory / "model.ply").string();
    const auto output_text = (directory / "eval").string();

    const auto fails = [](std::vector<const char*> argv) {
        return !lfs::io::args::parse_args(static_cast<int>(argv.size()), argv.data());
    };
    EXPECT_TRUE(fails({"LichtFeld-Studio", "eval", project_text.c_str()}));
    EXPECT_TRUE(fails({"LichtFeld-Studio", "eval", project_text.c_str(), "-o", output_text.c_str(), "-i", "100"}));
    EXPECT_TRUE(fails({"LichtFeld-Studio", "eval", project_text.c_str(), "-o", output_text.c_str(),
                       "--eval-steps", "100"}));
    EXPECT_TRUE(fails({"LichtFeld-Studio", "eval", splat_text.c_str(), "-o", output_text.c_str()}));
    EXPECT_TRUE(fails({"LichtFeld-Studio", "eval", "-o", output_text.c_str()}));
}

TEST(ArgumentParserTest, HeadlessResumeSelectsEmbeddedCheckpointFlow) {
    const auto directory =
        make_test_path(
            "lfs_arg_parser_headless_project");
    const auto project =
        std::filesystem::path(directory) /
        "session.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--resume",
        project_text.c_str(),
    };

    auto parsed =
        lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)),
            argv);
    ASSERT_TRUE(parsed)
        << parsed.error();
    EXPECT_EQ((*parsed)->resume_project, project);
    EXPECT_FALSE((*parsed)->project_path);
}

TEST(ArgumentParserTest, RejectsOutputNamePathComponents) {
    const auto data_path = make_test_path("lfs_arg_parser_output_name_data");
    const auto output_path = make_test_path("lfs_arg_parser_output_name_output");
    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--train",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--output-name",
        "../outside",
    };

    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed);
    EXPECT_NE(parsed.error().find("output-name"), std::string::npos);
}

TEST(ArgumentParserTest, OutputNameNamesProjectFileWithoutFileExtension) {
    lfs::core::param::DatasetConfig dataset;
    dataset.output_path = "out";
    EXPECT_EQ(dataset.project_file(), std::filesystem::path("out") / "project.licht");

    for (const auto& [name, stem] : std::vector<std::pair<std::string, std::string>>{
             {"scene.ply", "scene"},
             {"scene.PLY", "scene"},
             {"scene.sog", "scene"},
             {"scene.licht", "scene"},
             {"scene", "scene"},
             {"scene.v2", "scene.v2"},
         }) {
        dataset.output_name = name;
        EXPECT_EQ(dataset.output_stem(), stem) << name;
        EXPECT_EQ(dataset.project_file(), std::filesystem::path("out") / (stem + ".licht")) << name;
    }
}

TEST(ArgumentParserTest,
     TrainingSaveProjectAtIterLeavesPathEmptyWithoutSaveProjectPath) {
    const auto data_path =
        make_test_path("lfs_arg_parser_save_project_data");
    const auto output_path =
        make_test_path("lfs_arg_parser_save_project_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--save-project-at-iter",
        "7000",
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_EQ(
        (*parsed)->save_project_at_iteration,
        std::vector<size_t>{7000});
    EXPECT_TRUE((*parsed)->save_project_path.empty());
}

TEST(ArgumentParserTest,
     ResumeSaveProjectAtIterLeavesPathEmptyWithoutOutput) {
    const auto directory = make_test_path(
        "lfs_arg_parser_resume_save_project");
    const auto project =
        std::filesystem::path(directory) / "x.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();

    const char* argv[] = {
        "LichtFeld-Studio",
        "--resume",
        project_text.c_str(),
        "--headless",
        "--save-project-at-iter",
        "7000",
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_EQ(
        (*parsed)->save_project_at_iteration,
        std::vector<size_t>{7000});
    EXPECT_TRUE((*parsed)->save_project_path.empty());
    EXPECT_NE(
        (*parsed)->save_project_path,
        std::filesystem::path("project.licht"));
}

TEST(ArgumentParserTest, RemovedProjectAndRecoverFlagsAreUnknown) {
    const auto directory =
        make_test_path(
            "lfs_arg_parser_recover_project");
    const auto project =
        std::filesystem::path(directory) /
        "session.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();
    const char* project_flag[] = {
        "LichtFeld-Studio",
        "--project",
        project_text.c_str(),
    };
    auto project_parsed =
        lfs::io::args::parse_args_and_params(
            static_cast<int>(
                std::size(project_flag)),
            project_flag);
    EXPECT_FALSE(project_parsed);

    const char* recover_flag[] = {
        "LichtFeld-Studio",
        "--recover",
    };
    auto recover_parsed =
        lfs::io::args::parse_args_and_params(
            static_cast<int>(
                std::size(recover_flag)),
            recover_flag);
    EXPECT_FALSE(recover_parsed);
}

TEST(ArgumentParserTest, BarePositionalPlyAndLichtFollowViewFlag) {
    const auto directory =
        make_test_path("lfs_arg_parser_bare_positional");
    const auto ply =
        std::filesystem::path(directory) / "model.ply";
    const auto project =
        std::filesystem::path(directory) / "session.licht";
    std::ofstream(ply).put('\n');
    std::ofstream(project).put('\n');
    const auto ply_text = ply.string();
    const auto project_text = project.string();

    const char* ply_argv[] = {
        "LichtFeld-Studio",
        ply_text.c_str(),
    };
    auto ply_parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(ply_argv)), ply_argv);
    ASSERT_TRUE(ply_parsed) << ply_parsed.error();
    ASSERT_EQ((*ply_parsed)->view_paths.size(), 1u);
    EXPECT_EQ((*ply_parsed)->view_paths.front(), ply);
    EXPECT_FALSE((*ply_parsed)->project_path);

    const char* project_argv[] = {
        "LichtFeld-Studio",
        project_text.c_str(),
    };
    auto project_parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(project_argv)), project_argv);
    ASSERT_TRUE(project_parsed) << project_parsed.error();
    EXPECT_EQ((*project_parsed)->project_path, project);
    EXPECT_TRUE((*project_parsed)->view_paths.empty());

    const auto unpublished =
        std::filesystem::path(directory) /
        "session.project-write.1.tmp.licht";
    std::ofstream(unpublished).put('\n');
    const auto unpublished_text = unpublished.string();
    const char* unpublished_argv[] = {
        "LichtFeld-Studio",
        unpublished_text.c_str(),
    };
    auto unpublished_parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(unpublished_argv)), unpublished_argv);
    ASSERT_FALSE(unpublished_parsed);
    EXPECT_EQ(
        unpublished_parsed.error(),
        lfs::core::project::unpublishedLichtUserMessage(unpublished));
}

TEST(ArgumentParserTest, UsdFilesAcceptExplicitAndBareViewPaths) {
    const auto directory = std::filesystem::temp_directory_path() / "lfs_arg_parser_usd" /
                           std::filesystem::path(u8"splat \u00e8 \u6d4b\u8bd5");
    std::filesystem::create_directories(directory);

    // Parsing only routes paths; USD decoding is covered by UsdFormatTest.
    for (const auto* extension : {".usd", ".usda", ".usdc", ".usdz",
                                  ".USD", ".USDA", ".USDC", ".USDZ",
                                  ".Usd", ".UsdA", ".UsdC", ".UsdZ"}) {
        const auto path = directory / (std::string("model with spaces") + extension);
        std::ofstream file(path);
        file.put('\n');
        file.close();
        ASSERT_TRUE(file.good());
        const auto path_text = lfs::core::path_to_utf8(path);

        for (const auto* flag : {"-v", "--view", ""}) {
            SCOPED_TRACE(path_text + " via " + (flag[0] ? flag : "bare path"));
            std::vector<const char*> argv = {"LichtFeld-Studio"};
            if (flag[0])
                argv.push_back(flag);
            argv.push_back(path_text.c_str());

            auto parsed = lfs::io::args::parse_args_and_params(
                static_cast<int>(argv.size()), argv.data());
            ASSERT_TRUE(parsed) << parsed.error();
            EXPECT_EQ((*parsed)->view_paths, std::vector<std::filesystem::path>{path});
            EXPECT_FALSE((*parsed)->project_path);
            EXPECT_FALSE((*parsed)->resume_checkpoint);
            EXPECT_FALSE((*parsed)->resume_project);
        }
    }
}

TEST(ArgumentParserTest, ViewDirectoryIncludesUsdAndPreservesFiltering) {
    const auto directory = std::filesystem::temp_directory_path() / "lfs_arg_parser_usd_directory";
    std::filesystem::create_directories(directory);
    std::vector<std::filesystem::path> expected;
    for (const auto* name : {"d.usdz", "b.USDA", "c.UsdC", "a.usd", "f.ply", "e.obj"}) {
        const auto path = directory / name;
        std::ofstream file(path);
        file.put('\n');
        file.close();
        ASSERT_TRUE(file.good());
        expected.push_back(path);
    }
    const auto ignored_directory = directory / "nested.usd";
    std::filesystem::create_directories(ignored_directory);
    for (const auto& path : {directory / "notes.txt", directory / "project.licht",
                             ignored_directory / "nested.usda"}) {
        std::ofstream file(path);
        file.put('\n');
        file.close();
        ASSERT_TRUE(file.good());
    }
    std::sort(expected.begin(), expected.end());
    const auto path_text = lfs::core::path_to_utf8(directory);

    for (const auto* flag : {"-v", "--view", ""}) {
        SCOPED_TRACE(flag[0] ? flag : "bare directory");
        std::vector<const char*> argv = {"LichtFeld-Studio"};
        if (flag[0])
            argv.push_back(flag);
        argv.push_back(path_text.c_str());
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(argv.size()), argv.data());
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->view_paths, expected);
        EXPECT_FALSE((*parsed)->project_path);
    }
}

TEST(ArgumentParserTest, GuiViewAcceptsMultipleSpaceSeparatedRepeatedAndBarePaths) {
    const auto directory = make_test_path("lfs_arg_parser_view_multi");
    const auto first = std::filesystem::path(directory) / "z_classic.ply";
    const auto second = std::filesystem::path(directory) / "a_fast.ply";
    const auto third = std::filesystem::path(directory) / "m_third.sog";
    const auto project = std::filesystem::path(directory) / "scene.licht";
    for (const auto& path : {first, second, third, project}) {
        std::ofstream(path).put('\n');
    }

    const auto first_text = first.string();
    const auto second_text = second.string();
    const auto third_text = third.string();
    const auto project_text = project.string();

    // Space-separated paths after -v preserve exact argument order and accept trailing flags.
    {
        const char* argv[] = {
            "LichtFeld-Studio",
            "-v",
            first_text.c_str(),
            second_text.c_str(),
            third_text.c_str(),
            "--no-splash",
        };
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->view_paths, (std::vector<std::filesystem::path>{first, second, third}));
        EXPECT_FALSE((*parsed)->project_path);
    }

    // Repeated -v / --view and --view=<path> followed by another path work too.
    {
        const auto joined = "--view=" + first_text;
        const char* argv[] = {
            "LichtFeld-Studio",
            joined.c_str(),
            second_text.c_str(),
            "-v",
            third_text.c_str(),
        };
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->view_paths, (std::vector<std::filesystem::path>{first, second, third}));
    }

    // Multiple bare positional paths load as view paths.
    {
        const char* argv[] = {
            "LichtFeld-Studio",
            first_text.c_str(),
            second_text.c_str(),
        };
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->view_paths, (std::vector<std::filesystem::path>{first, second}));
    }

    // Mixing a .licht project with another view file fails cleanly.
    {
        const char* argv[] = {
            "LichtFeld-Studio",
            "-v",
            project_text.c_str(),
            first_text.c_str(),
        };
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        EXPECT_FALSE(parsed);
    }
    {
        const char* argv[] = {
            "LichtFeld-Studio",
            "-v",
            first_text.c_str(),
            project_text.c_str(),
        };
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        EXPECT_FALSE(parsed);
    }
}

TEST(ArgumentParserTest, GuiViewProjectExtensionIsCaseInsensitive) {
    const auto directory = make_test_path("lfs_arg_parser_view_project");
    const auto project = std::filesystem::path(directory) / "session.LICHT";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();
    const char* argv[] = {"LichtFeld-Studio", "-v", project_text.c_str()};
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_EQ((*parsed)->project_path, project);
    EXPECT_TRUE((*parsed)->view_paths.empty());
}

TEST(ArgumentParserTest,
     ViewAndResumeRejectUnpublishedWriteTempLicht) {
    // Would fail if -v / --resume still accepted
    // *.project-write.*.tmp.licht as a published project.
    const auto directory =
        make_test_path("lfs_arg_parser_unpublished");
    const auto temp_project =
        std::filesystem::path(directory) /
        "project.project-write.1.2.3.tmp.licht";
    std::ofstream(temp_project).put('\n');
    const auto temp_text = temp_project.string();

    const char* view_argv[] = {
        "LichtFeld-Studio",
        "-v",
        temp_text.c_str(),
    };
    auto view_parsed =
        lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(view_argv)),
            view_argv);
    ASSERT_FALSE(view_parsed);
    EXPECT_NE(
        view_parsed.error().find("project.licht"),
        std::string::npos);

    const char* resume_argv[] = {
        "LichtFeld-Studio",
        "--resume",
        temp_text.c_str(),
    };
    auto resume_parsed =
        lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(resume_argv)),
            resume_argv);
    ASSERT_FALSE(resume_parsed);
    EXPECT_NE(
        resume_parsed.error().find("project.licht"),
        std::string::npos);
}

TEST(ArgumentParserMetadataTest, OptimizationFlagBindingsResolveWithCompatibleTypes) {
    using lfs::core::prop::PropType;
    using lfs::io::args::OptimizationCliParseType;

    lfs::core::param::ensure_optimization_properties_registered();
    std::set<std::string_view> flags;
    for (const auto& binding : lfs::io::args::optimization_cli_bindings()) {
        SCOPED_TRACE(binding.flag);
        EXPECT_TRUE(flags.insert(binding.flag).second);

        const auto meta = lfs::core::prop::PropertyRegistry::instance().get_property(
            "optimization", std::string(binding.property_id));
        ASSERT_TRUE(meta.has_value());

        switch (binding.parse_type) {
        case OptimizationCliParseType::Bool:
            EXPECT_EQ(meta->type, PropType::Bool);
            break;
        case OptimizationCliParseType::Integer:
            EXPECT_TRUE(meta->type == PropType::Int || meta->type == PropType::SizeT);
            break;
        case OptimizationCliParseType::Float:
            EXPECT_EQ(meta->type, PropType::Float);
            break;
        case OptimizationCliParseType::String:
            EXPECT_EQ(meta->type, PropType::String);
            break;
        case OptimizationCliParseType::Enum:
            EXPECT_EQ(meta->type, PropType::Enum);
            break;
        }
    }
}

TEST(ArgumentParserMetadataTest, BuiltHelpContainsRegistryDescriptionsAndDefaults) {
    lfs::core::param::ensure_optimization_properties_registered();
    for (const std::string_view flag : {"--iter", "--strategy", "--depth-loss-weight"}) {
        SCOPED_TRACE(flag);
        const auto binding = std::ranges::find(
            lfs::io::args::optimization_cli_bindings(), flag,
            &lfs::io::args::OptimizationCliBinding::flag);
        ASSERT_NE(binding, lfs::io::args::optimization_cli_bindings().end());
        const auto meta = lfs::core::prop::PropertyRegistry::instance().get_property(
            "optimization", std::string(binding->property_id));
        ASSERT_TRUE(meta.has_value());

        const auto help = lfs::io::args::optimization_cli_help(flag);
        EXPECT_NE(help.find(meta->description), std::string::npos);
        EXPECT_NE(help.find("(default: "), std::string::npos);
    }
}

TEST(ArgumentParserTest, RandomInitializationOriginIsParsedAndCapturedAsOverrides) {
    const char* argv[] = {
        "LichtFeld-Studio",
        "--random",
        "--init-num-pts",
        "125000",
        "--init-origin-x",
        "1.25",
        "--init-origin-y",
        "-2.5",
        "--init-origin-z",
        "3.75",
    };
    const auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.random);
    EXPECT_EQ((*parsed)->optimization.init_num_pts, 125000);
    EXPECT_FLOAT_EQ((*parsed)->optimization.init_origin_x, 1.25f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.init_origin_y, -2.5f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.init_origin_z, 3.75f);
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("init_origin_x"));
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("init_origin_y"));
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("init_origin_z"));
}

TEST(ArgumentParserTest, CliOutputPathSetsExplicitAndSurvivesCreateForDataset) {
    const auto data_path = make_test_path("lfs_arg_parser_cli_output_data");
    const auto output_path = make_test_path("lfs_arg_parser_cli_output_out");

    const char* argv[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--export",
        "ply",
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->dataset.output_path_explicit);
    EXPECT_EQ((*parsed)->dataset.output_path, std::filesystem::path(output_path));
    ASSERT_EQ((*parsed)->export_formats.size(), 1u);
    EXPECT_EQ((*parsed)->export_formats.front(), lfs::core::param::OutputFormat::PLY);

    lfs::vis::ParameterManager manager;
    const auto load_result = manager.ensureLoaded();
    ASSERT_TRUE(load_result.has_value()) << load_result.error();
    manager.setSessionDefaults(**parsed);
    const auto recreated = manager.createForDataset(
        "/tmp/override_dataset", "/tmp/override_output");
    EXPECT_TRUE(recreated.dataset.output_path_explicit);
    EXPECT_EQ(recreated.dataset.output_path, std::filesystem::path("/tmp/override_output"));
    ASSERT_EQ(recreated.export_formats.size(), 1u);
    EXPECT_EQ(recreated.export_formats.front(), lfs::core::param::OutputFormat::PLY);
}

TEST(ArgumentParserTest, TrainingDefaultsApplyMaxWidthCap) {
    const auto data_path = make_test_path("lfs_arg_parser_default_data");
    const auto output_path = make_test_path("lfs_arg_parser_default_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str()};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_FALSE((*parsed)->cli_bg_color_set);
    EXPECT_EQ((*parsed)->dataset.max_width, 3840);
    EXPECT_EQ((*parsed)->dataset.resize_factor, 1);
    EXPECT_EQ((*parsed)->optimization.depth_loss_mode, "ssi");
    EXPECT_FLOAT_EQ((*parsed)->optimization.cropbox_lr_scale, 0.1f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.cropbox_loss_weight, 0.1f);
    EXPECT_FLOAT_EQ((*parsed)->freeze_lr_scale, 0.0f);
    EXPECT_EQ((*parsed)->optimization.morton_reorder_interval, 5000u);
}

TEST(ArgumentParserTest, ExposureCorrectionDefaultsOnAndCanBeDisabled) {
    const auto data_path = make_test_path("lfs_arg_parser_exposure_correction_data");
    const auto output_path = make_test_path("lfs_arg_parser_exposure_correction_output");

    const char* default_argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str()};
    auto default_parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(default_argv)), default_argv);
    ASSERT_TRUE(default_parsed.has_value()) << default_parsed.error();
    EXPECT_TRUE((*default_parsed)->optimization.use_exposure_correction);
    EXPECT_FALSE((*default_parsed)->optimization.use_bilateral_grid);
    EXPECT_FALSE((*default_parsed)->optimization.use_ppisp);

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--no-exposure-correction"};
    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_FALSE((*parsed)->optimization.use_exposure_correction);
    EXPECT_FALSE((*parsed)->optimization.use_bilateral_grid);
    EXPECT_FALSE((*parsed)->optimization.use_ppisp);
    EXPECT_EQ((*parsed)->optimization.exposure_correction_grid_start_iter, 1000);
}

TEST(ArgumentParserTest, McmcStrategyDisablesExposureCorrectionUnlessExplicitlyEnabled) {
    const auto data_path = make_test_path("lfs_arg_parser_mcmc_exposure_data");
    const auto output_path = make_test_path("lfs_arg_parser_mcmc_exposure_output");
    const std::vector<std::string> base_args = {
        "LichtFeld-Studio", "--headless", "--data-path", data_path,
        "--output-path", output_path, "--strategy", "mcmc"};

    auto parse = [](const std::vector<std::string>& strings) {
        std::vector<const char*> argv;
        argv.reserve(strings.size());
        for (const auto& arg : strings)
            argv.push_back(arg.c_str());
        return lfs::io::args::parse_args_and_params(
            static_cast<int>(argv.size()), argv.data());
    };

    auto defaults = parse(base_args);
    ASSERT_TRUE(defaults.has_value()) << defaults.error();
    EXPECT_FALSE((*defaults)->optimization.use_exposure_correction);

    auto explicit_on_args = base_args;
    explicit_on_args.emplace_back("--exposure-correction");
    auto explicit_on = parse(explicit_on_args);
    ASSERT_TRUE(explicit_on.has_value()) << explicit_on.error();
    EXPECT_TRUE((*explicit_on)->optimization.use_exposure_correction);

    auto explicit_off_args = base_args;
    explicit_off_args.emplace_back("--no-exposure-correction");
    auto explicit_off = parse(explicit_off_args);
    ASSERT_TRUE(explicit_off.has_value()) << explicit_off.error();
    EXPECT_FALSE((*explicit_off)->optimization.use_exposure_correction);
}

TEST(ArgumentParserTest, NoPpispExifExposureDisablesSeed) {
    const auto data_path = make_test_path("lfs_arg_parser_ppisp_exif_data");
    const auto output_path = make_test_path("lfs_arg_parser_ppisp_exif_output");

    const char* default_argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str()};
    auto default_parsed =
        lfs::io::args::parse_args_and_params(static_cast<int>(std::size(default_argv)), default_argv);
    ASSERT_TRUE(default_parsed.has_value()) << default_parsed.error();
    EXPECT_TRUE((*default_parsed)->optimization.ppisp_exposure_from_exif);

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--no-ppisp-exif-exposure"};
    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_FALSE((*parsed)->optimization.ppisp_exposure_from_exif);
}

TEST(ArgumentParserTest, MortonReorderIntervalFlag) {
    const auto data_path = make_test_path("lfs_arg_parser_morton_data");
    const auto output_path = make_test_path("lfs_arg_parser_morton_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--morton-reorder-interval",
        "0"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_EQ((*parsed)->optimization.morton_reorder_interval, 0u);

    const char* argv_1000[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--morton-reorder-interval=1000"};
    auto parsed_1000 = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv_1000)), argv_1000);
    ASSERT_TRUE(parsed_1000.has_value()) << parsed_1000.error();
    EXPECT_EQ((*parsed_1000)->optimization.morton_reorder_interval, 1000u);
}

TEST(ArgumentParserTest, MrnfCapacityDefaultsResolveAfterCliOverrides) {
    const auto data_path = make_test_path("lfs_arg_parser_mrnf_capacity_data");
    const auto output_path = make_test_path("lfs_arg_parser_mrnf_capacity_output");
    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--strategy",
        "mrnf",
        "--max-cap",
        "1000000"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_FLOAT_EQ((*parsed)->optimization.grow_fraction, -1.0f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.shs_lr, -1.0f);

    (*parsed)->optimization.resolve_mrnf_capacity_defaults();
    EXPECT_NEAR((*parsed)->optimization.grow_fraction, 0.0758f, 1.0e-7f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.shs_lr, 0.005f);
}

TEST(ArgumentParserTest, SafeModeIsProcessLocalAndNotATrainingConfigurationOption) {
    const auto data_path = make_test_path("lfs_arg_parser_safe_mode_data");
    const auto output_path = make_test_path("lfs_arg_parser_safe_mode_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--safe-mode",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str()};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->safe_mode);
}

TEST(ArgumentParserTest, ResetAllSettingsIsProcessLocalAndExplicit) {
    const auto data_path = make_test_path("lfs_arg_parser_reset_all_data");
    const auto output_path = make_test_path("lfs_arg_parser_reset_all_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--reset-all-settings",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str()};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->reset_all_settings);
    EXPECT_FALSE((*parsed)->reset_preferences);
    EXPECT_FALSE((*parsed)->reset_layout);
}

TEST(ArgumentParserTest, MaxWidthCanBeExplicitlySet) {
    const auto data_path = make_test_path("lfs_arg_parser_explicit_data");
    const auto output_path = make_test_path("lfs_arg_parser_explicit_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--max-width",
        "8192"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_EQ((*parsed)->dataset.max_width, 8192);
}

TEST(ArgumentParserTest, MaxWidthZeroDisablesCapExplicitly) {
    const auto data_path = make_test_path("lfs_arg_parser_zero_data");
    const auto output_path = make_test_path("lfs_arg_parser_zero_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--max-width",
        "0"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_EQ((*parsed)->dataset.max_width, 0);
}

TEST(ArgumentParserTest, CommandLineOverridesConfigAfterLoading) {
    const auto dir = std::filesystem::path(make_test_path("lfs_arg_parser_config_precedence"));
    const auto data_path = dir / "data";
    const auto output_path = dir / "output";
    const auto config_path = dir / "optimization.json";
    std::filesystem::create_directories(data_path);
    std::filesystem::create_directories(output_path);

    auto config = lfs::core::param::OptimizationParameters::mcmc_defaults().to_json();
    config["iterations"] = 12'345;
    config["opacity_lr"] = 0.0375f;
    std::ofstream(config_path) << config.dump(2);

    const auto data_str = data_path.string();
    const auto output_str = output_path.string();
    const auto config_str = config_path.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_str.c_str(),
        "--output-path",
        output_str.c_str(),
        "--config",
        config_str.c_str(),
        "-i",
        "777"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    std::error_code ec;
    std::filesystem::remove(config_path, ec);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_EQ((*parsed)->optimization.iterations, 777u);
    EXPECT_FLOAT_EQ((*parsed)->optimization.opacity_lr, 0.0375f);
}

TEST(ArgumentParserTest, ConfigRejectsWrongDatasetJsonTypeBeforeApplyingOverrides) {
    const auto dir = std::filesystem::path(make_test_path("lfs_arg_parser_config_wrong_dataset_type"));
    const auto config_path = dir / "config.json";
    std::filesystem::create_directories(dir);
    const auto config = nlohmann::json{
        {"optimization", lfs::core::param::OptimizationParameters::mrnf_defaults().to_json()},
        {"dataset", {{"max_width", "160"}}},
    };
    std::ofstream(config_path) << config.dump();

    const auto data_path = (dir / "data").string();
    const auto output_path = (dir / "output").string();
    const auto config_text = config_path.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--config",
        config_text.c_str()};

    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("dataset.max_width"), std::string::npos) << parsed.error();
    EXPECT_NE(parsed.error().find("integer"), std::string::npos) << parsed.error();
}

TEST(ArgumentParserTest, Mesh2SplatParsesOutputPathAndOptions) {
    const auto dir = make_test_path("lfs_mesh2splat_arg_parser");
    const auto input = std::filesystem::path(dir) / "input.obj";
    const auto output = std::filesystem::path(dir) / "output.spz";
    std::ofstream(input).put('\n');

    const std::string input_str = input.string();
    const std::string output_str = output.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "mesh2splat",
        input_str.c_str(),
        "--output",
        output_str.c_str(),
        "--resolution",
        "512",
        "--sigma",
        "0.5"};

    auto parsed = lfs::io::args::parse_args(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    auto* mode = std::get_if<lfs::io::args::Mesh2SplatMode>(&*parsed);
    ASSERT_NE(mode, nullptr);
    EXPECT_EQ(mode->params.input_path, input);
    EXPECT_EQ(mode->params.output_path, output);
    EXPECT_EQ(mode->params.format, lfs::core::param::OutputFormat::SPZ);
    ASSERT_EQ(mode->params.formats.size(), 1u);
    EXPECT_EQ(mode->params.formats[0], lfs::core::param::OutputFormat::SPZ);
    EXPECT_EQ(mode->params.options.resolution_target, 512);
    EXPECT_FLOAT_EQ(mode->params.options.sigma, 0.5f);
}

TEST(ArgumentParserTest, ConvertRejectsOutputSuffixThatConflictsWithFormat) {
    const auto directory = std::filesystem::path(
        make_test_path("lfs_arg_parser_convert_suffix"));
    const auto input = directory / "input.ply";
    std::ofstream(input).put('\n');
    const auto output = (directory / "output.ply").string();
    const auto input_text = input.string();
    const char* argv[] = {
        "LichtFeld-Studio", "convert", input_text.c_str(),
        "--format", "spz", "--output", output.c_str()};

    const auto parsed = lfs::io::args::parse_args(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed);
    EXPECT_NE(parsed.error().find("extension"), std::string::npos);
    EXPECT_NE(parsed.error().find(".ply"), std::string::npos);
}

TEST(ArgumentParserTest, LichtParsesExistingAndOverrideDatasetPaths) {
    const auto root = std::filesystem::path(
        make_test_path("lfs_arg_parser_licht"));
    const auto project = root / "project.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();
    {
        const char* argv[] = {"LichtFeld-Studio", "licht", project_text.c_str(), "--embed"};
        const auto parsed = lfs::io::args::parse_args(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        const auto* mode = std::get_if<lfs::io::args::LichtMode>(&*parsed);
        ASSERT_NE(mode, nullptr);
        EXPECT_EQ(mode->project_path, project);
        EXPECT_FALSE(mode->dataset_path);
    }
    const auto absolute_dataset = (root / "dataset").string();
    {
        const char* argv[] = {"LichtFeld-Studio", "licht", project_text.c_str(),
                              "--embed", absolute_dataset.c_str()};
        const auto parsed = lfs::io::args::parse_args(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        const auto* mode = std::get_if<lfs::io::args::LichtMode>(&*parsed);
        ASSERT_NE(mode, nullptr);
        ASSERT_TRUE(mode->dataset_path);
        EXPECT_EQ(*mode->dataset_path, std::filesystem::path(absolute_dataset));
    }
    {
        const char* argv[] = {"LichtFeld-Studio", "licht", project_text.c_str(),
                              "--embed", "dataset"};
        const auto parsed = lfs::io::args::parse_args(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        const auto* mode = std::get_if<lfs::io::args::LichtMode>(&*parsed);
        ASSERT_NE(mode, nullptr);
        ASSERT_TRUE(mode->dataset_path);
        EXPECT_EQ(*mode->dataset_path,
                  std::filesystem::current_path() / "dataset");
    }
}

TEST(ArgumentParserTest, LichtRejectsMissingArgumentsAndAcceptsHelp) {
    const auto root = std::filesystem::path(
        make_test_path("lfs_arg_parser_licht_errors"));
    const auto project = root / "project.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();
    {
        const char* argv[] = {"LichtFeld-Studio", "licht", project_text.c_str()};
        const auto parsed = lfs::io::args::parse_args(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed);
        EXPECT_NE(parsed.error().find("--embed"), std::string::npos);
    }
    {
        const char* argv[] = {"LichtFeld-Studio", "licht", project_text.c_str(),
                              "--embed", "--unknown"};
        const auto parsed = lfs::io::args::parse_args(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed);
        EXPECT_NE(parsed.error().find("Unknown licht argument"), std::string::npos);
    }
    {
        const char* argv[] = {"LichtFeld-Studio", "licht", "--help"};
        const auto parsed = lfs::io::args::parse_args(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed);
        EXPECT_TRUE(std::holds_alternative<lfs::io::args::HelpMode>(*parsed));
    }
    {
        const char* argv[] = {"LichtFeld-Studio", "licht", "missing.licht", "--embed"};
        const auto parsed = lfs::io::args::parse_args(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed);
        EXPECT_NE(parsed.error().find("could not be found"), std::string::npos);
    }
}

TEST(ArgumentParserTest, LichtParsesCheckpointActions) {
    const auto root = std::filesystem::path(
        make_test_path("lfs_arg_parser_licht_checkpoints"));
    const auto project = root / "project.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();
    using Action = lfs::io::args::LichtMode::Action;
    const auto parse = [&](std::vector<const char*> arguments) {
        arguments.insert(arguments.begin(), {"LichtFeld-Studio", "licht", project_text.c_str()});
        return lfs::io::args::parse_args(static_cast<int>(arguments.size()), arguments.data());
    };
    const auto mode = [](const auto& parsed) {
        return std::get_if<lfs::io::args::LichtMode>(&*parsed);
    };
    {
        const auto parsed = parse({"--checkpoints"});
        ASSERT_TRUE(parsed) << parsed.error();
        ASSERT_NE(mode(parsed), nullptr);
        EXPECT_EQ(mode(parsed)->action, Action::LIST_CHECKPOINTS);
    }
    {
        const auto parsed = parse({"--prune-checkpoints"});
        ASSERT_TRUE(parsed) << parsed.error();
        ASSERT_NE(mode(parsed), nullptr);
        EXPECT_EQ(mode(parsed)->action, Action::PRUNE_CHECKPOINTS);
        EXPECT_EQ(mode(parsed)->keep_checkpoints, 0u);
    }
    {
        const auto parsed = parse({"--prune-checkpoints", "--keep", "2"});
        ASSERT_TRUE(parsed) << parsed.error();
        ASSERT_NE(mode(parsed), nullptr);
        EXPECT_EQ(mode(parsed)->keep_checkpoints, 2u);
    }
    {
        const auto parsed = parse({"--remove-checkpoints", "15000,7000,15000"});
        ASSERT_TRUE(parsed) << parsed.error();
        ASSERT_NE(mode(parsed), nullptr);
        EXPECT_EQ(mode(parsed)->action, Action::REMOVE_CHECKPOINTS);
        EXPECT_EQ(mode(parsed)->checkpoint_iterations, (std::vector<std::int32_t>{7000, 15000}));
    }
    for (const auto& arguments : std::vector<std::vector<const char*>>{
             {"--prune-checkpoints", "--keep"},
             {"--prune-checkpoints", "--keep", "-1"},
             {"--prune-checkpoints", "--keep", "two"},
             {"--prune-checkpoints", "--keep", "1", "extra"},
             {"--prune-checkpoints", "7000"},
             {"--remove-checkpoints"},
             {"--remove-checkpoints", "7000,,15000"},
             {"--remove-checkpoints", "7000x"},
             {"--checkpoints", "extra"},
             {"--compact"},
         }) {
        const auto parsed = parse(arguments);
        EXPECT_FALSE(parsed) << arguments.front();
    }
}

TEST(ArgumentParserTest, Mesh2SplatRejectsOutputSuffixThatConflictsWithFormat) {
    const auto directory = std::filesystem::path(
        make_test_path("lfs_arg_parser_mesh2splat_suffix"));
    const auto input = directory / "input.obj";
    std::ofstream(input) << "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    const auto output = (directory / "output.ply").string();
    const auto input_text = input.string();
    const char* argv[] = {
        "LichtFeld-Studio", "mesh2splat", input_text.c_str(),
        "--format", "spz", "--output", output.c_str()};

    const auto parsed = lfs::io::args::parse_args(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed);
    EXPECT_NE(parsed.error().find("extension"), std::string::npos);
    EXPECT_NE(parsed.error().find(".ply"), std::string::npos);
}

TEST(ArgumentParserTest, Mesh2SplatParsesMultipleOutputFormats) {
    const auto dir = make_test_path("lfs_mesh2splat_multi_format_arg_parser");
    const auto input = std::filesystem::path(dir) / "input.obj";
    const auto output = std::filesystem::path(dir) / "output";
    std::ofstream(input).put('\n');

    const std::string input_str = input.string();
    const std::string output_str = output.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "mesh2splat",
        input_str.c_str(),
        "--output",
        output_str.c_str(),
        "--format",
        ".ply,.spz,.html,.ssog"};

    auto parsed = lfs::io::args::parse_args(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    auto* mode = std::get_if<lfs::io::args::Mesh2SplatMode>(&*parsed);
    ASSERT_NE(mode, nullptr);
    ASSERT_EQ(mode->params.formats.size(), 4u);
    EXPECT_EQ(mode->params.formats[0], lfs::core::param::OutputFormat::PLY);
    EXPECT_EQ(mode->params.formats[1], lfs::core::param::OutputFormat::SPZ);
    EXPECT_EQ(mode->params.formats[2], lfs::core::param::OutputFormat::HTML);
    EXPECT_EQ(mode->params.formats[3], lfs::core::param::OutputFormat::SSOG);
}

TEST(ArgumentParserTest, ConvertDefaultsIncludeProvenance) {
    const auto dir = make_test_path("lfs_convert_arg_parser_provenance_default");
    const auto input = std::filesystem::path(dir) / "input.ply";
    std::ofstream(input).put('\n');

    const std::string input_str = input.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "convert",
        input_str.c_str(),
        "-f",
        "ply"};

    auto parsed = lfs::io::args::parse_args(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    auto* mode = std::get_if<lfs::io::args::ConvertMode>(&*parsed);
    ASSERT_NE(mode, nullptr);
    EXPECT_TRUE(mode->params.include_provenance);
}

TEST(ArgumentParserTest, ConvertNoProvenanceDisablesStamp) {
    const auto dir = make_test_path("lfs_convert_arg_parser_no_provenance");
    const auto input = std::filesystem::path(dir) / "input.ply";
    std::ofstream(input).put('\n');

    const std::string input_str = input.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "convert",
        input_str.c_str(),
        "-f",
        "ply",
        "--no-provenance"};

    auto parsed = lfs::io::args::parse_args(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    auto* mode = std::get_if<lfs::io::args::ConvertMode>(&*parsed);
    ASSERT_NE(mode, nullptr);
    EXPECT_FALSE(mode->params.include_provenance);
}

TEST(ArgumentParserTest, ConvertHelpListsLichtProjectAndTrigsFormats) {
    const char* argv[] = {"LichtFeld-Studio", "convert", "--help"};
    testing::internal::CaptureStdout();
    auto parsed = lfs::io::args::parse_args(static_cast<int>(std::size(argv)), argv);
    const auto help = testing::internal::GetCapturedStdout();

    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE(std::holds_alternative<lfs::io::args::HelpMode>(*parsed));
    EXPECT_NE(help.find(".licht (visible splat nodes of a project"), std::string::npos);
    EXPECT_NE(help.find("LichtFeld-Studio convert project.licht output.ply"), std::string::npos);
    const auto formats = help.find("SUPPORTED FORMATS:");
    ASSERT_NE(formats, std::string::npos);
    const auto input = help.find("Input:", formats);
    const auto output = help.find("Output:", formats);
    const auto spz = help.find("SPZ:", formats);
    ASSERT_LT(input, output);
    ASSERT_LT(output, spz);
    ASSERT_NE(spz, std::string::npos);
    EXPECT_NE(help.substr(input, output - input).find(".trigsbin"), std::string::npos);
    EXPECT_NE(help.substr(output, spz - output).find(".trigsbin"), std::string::npos);
}

TEST(ArgumentParserTest, ConvertSuggestsTrigsWhenAnExplicitFormatIsInvalid) {
    const auto dir = make_test_path("lfs_convert_arg_parser_invalid_format");
    const auto input = std::filesystem::path(dir) / "input.ply";
    const auto output = std::filesystem::path(dir) / "output.trigsbin";
    std::ofstream(input).put('\n');

    const auto input_str = input.string();
    const auto output_str = output.string();
    const char* argv[] = {"LichtFeld-Studio", "convert", input_str.c_str(), output_str.c_str(), "--format", "typo"};
    const auto parsed = lfs::io::args::parse_args(static_cast<int>(std::size(argv)), argv);

    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("Invalid format 'typo'"), std::string::npos);
    EXPECT_NE(parsed.error().find("trigsbin"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(output));
}

TEST(ArgumentParserTest, ConvertCapabilitiesPrintsStableIdentifiersWithoutInput) {
    // The Blender plugin matches this line exactly before downloading a Portal project.
    const char* argv[] = {"LichtFeld-Studio", "convert", "--capabilities"};
    testing::internal::CaptureStdout();
    auto parsed = lfs::io::args::parse_args(static_cast<int>(std::size(argv)), argv);
    const auto output = testing::internal::GetCapturedStdout();

    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE(std::holds_alternative<lfs::io::args::HelpMode>(*parsed));
    EXPECT_EQ(output, "visible-project-splats-v1\ntemporal-training-v1\ntemporal-ply-sequence-v1\ntrigsbin-v1\n");
}

TEST(ArgumentParserTest, TrainingParsesAddSplats) {
    const auto dir = make_test_path("lfs_arg_parser_add_splat");
    const auto data_path = std::filesystem::path(dir) / "data";
    const auto output_path = std::filesystem::path(dir) / "output";
    const auto splat_a = std::filesystem::path(dir) / "background.ply";
    const auto splat_b = std::filesystem::path(dir) / "sky.sog";
    std::filesystem::create_directories(data_path);
    std::filesystem::create_directories(output_path);
    std::ofstream(splat_a).put('\n');
    std::ofstream(splat_b).put('\n');

    const std::string data_str = data_path.string();
    const std::string output_str = output_path.string();
    const std::string splat_a_str = splat_a.string();
    const std::string splat_b_str = splat_b.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_str.c_str(),
        "--output-path",
        output_str.c_str(),
        "--add-splat",
        splat_a_str.c_str(),
        "--add-splat",
        splat_b_str.c_str()};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    ASSERT_EQ((*parsed)->add_splat_paths.size(), 2u);
    EXPECT_EQ((*parsed)->add_splat_paths[0], splat_a);
    EXPECT_EQ((*parsed)->add_splat_paths[1], splat_b);
    EXPECT_EQ((*parsed)->add_splat_freeze, (std::vector<bool>{false, false}));
    EXPECT_FALSE((*parsed)->exclude_frozen_add_splats_from_export);
}

TEST(ArgumentParserTest, TrainingParsesFrozenAddSplatExcludeExport) {
    const auto dir = make_test_path("lfs_arg_parser_add_splat_exclude");
    const auto data_path = std::filesystem::path(dir) / "data";
    const auto output_path = std::filesystem::path(dir) / "output";
    const auto splat = std::filesystem::path(dir) / "background.ply";
    std::filesystem::create_directories(data_path);
    std::filesystem::create_directories(output_path);
    std::ofstream(splat).put('\n');

    const std::string data_str = data_path.string();
    const std::string output_str = output_path.string();
    const std::string splat_str = splat.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_str.c_str(),
        "--output-path",
        output_str.c_str(),
        "--add-splat",
        splat_str.c_str(),
        "--freeze",
        "--exclude-export"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    ASSERT_EQ((*parsed)->add_splat_paths.size(), 1u);
    EXPECT_EQ((*parsed)->add_splat_paths[0], splat);
    EXPECT_EQ((*parsed)->add_splat_freeze, (std::vector<bool>{true}));
    EXPECT_TRUE((*parsed)->exclude_frozen_add_splats_from_export);
}

TEST(ArgumentParserTest, TrainingParsesFrozenLrScale) {
    const auto data_path = make_test_path("lfs_arg_parser_freeze_lr_scale_data");
    const auto output_path = make_test_path("lfs_arg_parser_freeze_lr_scale_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--freeze-lr-scale",
        "0.05"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_FLOAT_EQ((*parsed)->freeze_lr_scale, 0.05f);
}

TEST(ArgumentParserTest, TrainingRejectsFrozenLrScaleOutsideUnitInterval) {
    const auto data_path = make_test_path("lfs_arg_parser_invalid_freeze_lr_scale_data");
    const auto output_path = make_test_path("lfs_arg_parser_invalid_freeze_lr_scale_output");

    for (const char* scale : {"1.5", "-0.1"}) {
        SCOPED_TRACE(scale);
        const char* argv[] = {
            "LichtFeld-Studio",
            "--headless",
            "--data-path",
            data_path.c_str(),
            "--output-path",
            output_path.c_str(),
            "--freeze-lr-scale",
            scale};

        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed.has_value());
        EXPECT_NE(parsed.error().find("freeze_lr_scale must be within [0, 1]"), std::string::npos)
            << parsed.error();
    }
}

TEST(ArgumentParserTest, TrainingParsesCropBoxLrScale) {
    const auto data_path = make_test_path("lfs_arg_parser_cropbox_lr_scale_data");
    const auto output_path = make_test_path("lfs_arg_parser_cropbox_lr_scale_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--cropbox-lr-scale",
        "0.25"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_FLOAT_EQ((*parsed)->optimization.cropbox_lr_scale, 0.25f);
}

TEST(ArgumentParserTest, TrainingRejectsCropBoxLrScaleOutsideUnitInterval) {
    const auto data_path = make_test_path("lfs_arg_parser_invalid_cropbox_lr_scale_data");
    const auto output_path = make_test_path("lfs_arg_parser_invalid_cropbox_lr_scale_output");

    for (const char* scale : {"1.5", "-0.1"}) {
        SCOPED_TRACE(scale);
        const char* argv[] = {
            "LichtFeld-Studio",
            "--headless",
            "--data-path",
            data_path.c_str(),
            "--output-path",
            output_path.c_str(),
            "--cropbox-lr-scale",
            scale};

        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed.has_value());
        EXPECT_NE(parsed.error().find("cropbox_lr_scale must be finite and within [0, 1]"), std::string::npos)
            << parsed.error();
    }
}

TEST(ArgumentParserTest, TrainingParsesCropBoxLossWeight) {
    const auto data_path = make_test_path("lfs_arg_parser_cropbox_loss_weight_data");
    const auto output_path = make_test_path("lfs_arg_parser_cropbox_loss_weight_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--cropbox-loss-weight",
        "0.4"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_FLOAT_EQ((*parsed)->optimization.cropbox_loss_weight, 0.4f);
}

// Catches the color variance flags not reaching the training parameters, also beside the
// exposure correction MRNF turns on by default.
TEST(ArgumentParserTest, TrainingParsesColorVarianceLoss) {
    const auto data_path = make_test_path("lfs_arg_parser_color_variance_data");
    const auto output_path = make_test_path("lfs_arg_parser_color_variance_output");
    const auto parse = [&](const char* warmup) {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(), "--output-path", output_path.c_str(),
            "--color-variance-weight", "0.5", warmup};
        return lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    };

    auto parsed = parse("--color-variance-warmup-iters=15000");
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.use_exposure_correction);
    EXPECT_FLOAT_EQ((*parsed)->optimization.color_variance_weight, 0.5f);
    EXPECT_EQ((*parsed)->optimization.color_variance_warmup_iters, 15000u);
    EXPECT_TRUE((*parsed)->cli_step_values_set);
    EXPECT_FALSE(parse("--color-variance-warmup-iters=-1").has_value());
}

TEST(ArgumentParserTest, TrainingParsesCropBoxRegionOfInterest) {
    const auto data_path = make_test_path("lfs_arg_parser_cropbox_data");
    const auto output_path = make_test_path("lfs_arg_parser_cropbox_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--cropbox",
        "-0.5, -0.25,0,0.5,0.25 ,1.75",
        "--cropbox-loss-weight",
        "0"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    ASSERT_TRUE((*parsed)->cropbox.has_value());
    EXPECT_EQ(*(*parsed)->cropbox, (std::array<float, 6>{-0.5f, -0.25f, 0.f, 0.5f, 0.25f, 1.75f}));
    EXPECT_FLOAT_EQ((*parsed)->optimization.cropbox_loss_weight, 0.f);
}

// Catches --crop not reaching the training parameters, or being on without the flag.
TEST(ArgumentParserTest, TrainingParsesCropAtTheEnd) {
    const auto data_path = make_test_path("lfs_arg_parser_crop_data");
    const auto output_path = make_test_path("lfs_arg_parser_crop_output");
    const auto parse = [&](const bool crop) {
        std::vector<const char*> argv{"LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
                                      "--output-path", output_path.c_str(), "--cropbox", "-1,-1,-1,1,1,1"};
        if (crop)
            argv.push_back("--crop");
        return lfs::io::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
    };

    const auto cropped = parse(true);
    ASSERT_TRUE(cropped.has_value()) << cropped.error();
    EXPECT_TRUE((*cropped)->optimization.crop_to_cropbox);

    const auto kept = parse(false);
    ASSERT_TRUE(kept.has_value()) << kept.error();
    EXPECT_FALSE((*kept)->optimization.crop_to_cropbox);
}

// Catches --crop accepted without a region of interest to crop to.
TEST(ArgumentParserTest, TrainingRejectsCropWithoutCropBox) {
    const auto data_path = make_test_path("lfs_arg_parser_crop_without_box_data");
    const auto output_path = make_test_path("lfs_arg_parser_crop_without_box_output");
    const char* argv[] = {"LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
                          "--output-path", output_path.c_str(), "--crop"};

    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("--cropbox"), std::string::npos);
}

TEST(ArgumentParserTest, TrainingRejectsCropBoxWithoutVolume) {
    const auto data_path = make_test_path("lfs_arg_parser_invalid_cropbox_data");
    const auto output_path = make_test_path("lfs_arg_parser_invalid_cropbox_output");

    for (const char* box : {"0,0,0,1,1", "0,0,0,1,1,1,1", "0,0,1,1,1,1", "a,0,0,1,1,1"}) {
        SCOPED_TRACE(box);
        const char* argv[] = {
            "LichtFeld-Studio",
            "--headless",
            "--data-path",
            data_path.c_str(),
            "--output-path",
            output_path.c_str(),
            "--cropbox",
            box};

        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed.has_value());
        EXPECT_NE(parsed.error().find("Invalid --cropbox"), std::string::npos) << parsed.error();
    }
}

// Catches --cropbox-rotation not reaching the parameters or training_config.json, or set without the flag.
TEST(ArgumentParserTest, TrainingParsesCropBoxRotation) {
    const auto data_path = make_test_path("lfs_arg_parser_cropbox_rotation_data");
    const auto output_path = make_test_path("lfs_arg_parser_cropbox_rotation_output");
    const auto parse = [&](const char* rotation) {
        std::vector<const char*> argv{"LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
                                      "--output-path", output_path.c_str(), "--cropbox", "-1,-2,-3,1,2,3"};
        if (rotation) {
            argv.push_back("--cropbox-rotation");
            argv.push_back(rotation);
        }
        return lfs::io::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
    };

    const auto rotated = parse("-30, 45.5 ,400");
    ASSERT_TRUE(rotated.has_value()) << rotated.error();
    ASSERT_TRUE((*rotated)->cropbox_rotation.has_value());
    EXPECT_EQ(*(*rotated)->cropbox_rotation, (std::array<float, 3>{-30.f, 45.5f, 400.f}));

    const auto config_path = std::filesystem::path(make_test_path("lfs_arg_parser_cropbox_rotation_config")) /
                             "training_config.json";
    const auto saved = lfs::core::param::save_training_parameters_to_json(**rotated, config_path);
    ASSERT_TRUE(saved.has_value()) << saved.error();
    std::ifstream config_file(config_path);
    const auto config = nlohmann::json::parse(config_file);
    EXPECT_EQ(config.at("cropbox"), nlohmann::json::parse("[-1, -2, -3, 1, 2, 3]"));
    EXPECT_EQ(config.at("cropbox_rotation"), nlohmann::json::parse("[-30, 45.5, 400]"));

    const auto unrotated = parse(nullptr);
    ASSERT_TRUE(unrotated.has_value()) << unrotated.error();
    EXPECT_FALSE((*unrotated)->cropbox_rotation.has_value());
}

TEST(ArgumentParserTest, TrainingRejectsCropBoxRotationWithoutCropBox) {
    const auto data_path = make_test_path("lfs_arg_parser_cropbox_rotation_without_box_data");
    const auto output_path = make_test_path("lfs_arg_parser_cropbox_rotation_without_box_output");
    const char* argv[] = {"LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
                          "--output-path", output_path.c_str(), "--cropbox-rotation", "0,0,30"};

    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("--cropbox-rotation"), std::string::npos) << parsed.error();
    EXPECT_NE(parsed.error().find("needs --cropbox"), std::string::npos) << parsed.error();
}

TEST(ArgumentParserTest, TrainingRejectsCropBoxRotationWithoutThreeFiniteNumbers) {
    const auto data_path = make_test_path("lfs_arg_parser_invalid_cropbox_rotation_data");
    const auto output_path = make_test_path("lfs_arg_parser_invalid_cropbox_rotation_output");

    for (const char* rotation : {"0,30", "0,0,30,0", "0,,30", "a,0,0", "nan,0,0", "0,inf,0", "0,0,1e40"}) {
        SCOPED_TRACE(rotation);
        const char* argv[] = {"LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
                              "--output-path", output_path.c_str(), "--cropbox", "-1,-1,-1,1,1,1",
                              "--cropbox-rotation", rotation};

        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed.has_value());
        EXPECT_NE(parsed.error().find("Invalid --cropbox-rotation"), std::string::npos) << parsed.error();
    }
}

TEST(ArgumentParserTest, TrainingRejectsCropBoxLossWeightOutsideUnitInterval) {
    const auto data_path = make_test_path("lfs_arg_parser_invalid_cropbox_loss_weight_data");
    const auto output_path = make_test_path("lfs_arg_parser_invalid_cropbox_loss_weight_output");

    for (const char* weight : {"1.5", "-0.1"}) {
        SCOPED_TRACE(weight);
        const char* argv[] = {
            "LichtFeld-Studio",
            "--headless",
            "--data-path",
            data_path.c_str(),
            "--output-path",
            output_path.c_str(),
            "--cropbox-loss-weight",
            weight};

        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed.has_value());
        EXPECT_NE(parsed.error().find("cropbox_loss_weight must be finite and within [0, 1]"), std::string::npos)
            << parsed.error();
    }
}

TEST(ArgumentParserTest, FreezeMustImmediatelyFollowAddedSplat) {
    const auto dir = make_test_path("lfs_arg_parser_freeze_order");
    const auto data_path = std::filesystem::path(dir) / "data";
    const auto output_path = std::filesystem::path(dir) / "output";
    const auto splat = std::filesystem::path(dir) / "background.ply";
    std::filesystem::create_directories(data_path);
    std::filesystem::create_directories(output_path);
    std::ofstream(splat).put('\n');

    const std::string data_str = data_path.string();
    const std::string output_str = output_path.string();
    const std::string splat_str = splat.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_str.c_str(),
        "--output-path",
        output_str.c_str(),
        "--add-splat",
        splat_str.c_str(),
        "--freeze-lr-scale",
        "0.05",
        "--freeze"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("--freeze must immediately follow --add-splat <path>"),
              std::string::npos)
        << parsed.error();
}

TEST(ArgumentParserTest, TrainingParsesExplicitDepthLossOptions) {
    const auto data_path = make_test_path("lfs_arg_parser_depth_loss_data");
    const auto output_path = make_test_path("lfs_arg_parser_depth_loss_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--use-depth-loss",
        "--depth-loss-weight",
        "3.25",
        "--depth-loss-mode",
        "ssi-disparity"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_TRUE((*parsed)->optimization.use_depth_loss);
    EXPECT_FLOAT_EQ((*parsed)->optimization.depth_loss_weight, 3.25f);
    EXPECT_EQ((*parsed)->optimization.depth_loss_mode, "ssi-disparity");
}

TEST(ArgumentParserTest, TrainingRejectsLegacyDepthLossAlias) {
    const auto data_path = make_test_path("lfs_arg_parser_depth_invalid_data");
    const auto output_path = make_test_path("lfs_arg_parser_depth_invalid_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--use-depth-loss",
        "--depth-loss-mode",
        "lod"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("depth_loss_mode must be 'ssi', 'ssi-disparity', 'ssi-depth', or 'metric'"),
              std::string::npos);
}

TEST(ArgumentParserTest, TrainingParsesExplicitNormalLossOptions) {
    const auto data_path = make_test_path("lfs_arg_parser_normal_loss_data");
    const auto output_path = make_test_path("lfs_arg_parser_normal_loss_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--use-normal-loss",
        "--normal-loss-weight",
        "0.75",
        "--normal-consistency-weight",
        "0.25",
        "--normal-flatten-weight",
        "5.0",
        "--normal-start-fraction",
        "0.3",
        "--normal-end-fraction",
        "0.9",
        "--normal-loss-space",
        "world"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_TRUE((*parsed)->optimization.use_normal_loss);
    EXPECT_TRUE((*parsed)->optimization.normal_auto_generate);
    EXPECT_FLOAT_EQ((*parsed)->optimization.normal_loss_weight, 0.75f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.normal_consistency_weight, 0.25f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.normal_flatten_weight, 5.0f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.normal_start_fraction, 0.3f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.normal_end_fraction, 0.9f);
    EXPECT_EQ((*parsed)->optimization.normal_loss_space, lfs::core::param::NormalLossSpace::World);
}

TEST(ArgumentParserTest, TrainingRejectsOutOfRangeNumericFlags) {
    const auto data_path = make_test_path("lfs_arg_parser_numeric_data");
    const auto output_path = make_test_path("lfs_arg_parser_numeric_output");
    const std::vector<std::pair<std::vector<std::string>, std::string>> cases{
        {{"--normal-loss-weight", "-1"}, "normal_loss_weight"},
        {{"--normal-consistency-weight", "-1"}, "normal_consistency_weight"},
        {{"--normal-flatten-weight", "-1"}, "normal_flatten_weight"},
        {{"--perf-bench-warmup", "-1"}, "perf_bench_warmup"},
        {{"--max-screen-share", "-1"}, "max_screen_share"},
        {{"--max-screen-share", "2"}, "max_screen_share"},
    };

    for (const auto& [extra, expected_error] : cases) {
        std::vector<std::string> args{
            "LichtFeld-Studio", "--headless", "--data-path", data_path,
            "--output-path", output_path};
        args.insert(args.end(), extra.begin(), extra.end());
        std::vector<const char*> argv;
        argv.reserve(args.size());
        for (const auto& arg : args)
            argv.push_back(arg.c_str());

        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(argv.size()), argv.data());
        ASSERT_FALSE(parsed.has_value()) << extra.front();
        EXPECT_NE(parsed.error().find(expected_error), std::string::npos)
            << extra.front() << " " << extra.back();
    }

    std::vector<std::string> zero_warmup_args{
        "LichtFeld-Studio", "--headless", "--data-path", data_path,
        "--output-path", output_path, "--perf-bench-warmup", "0"};
    std::vector<const char*> zero_warmup_argv;
    zero_warmup_argv.reserve(zero_warmup_args.size());
    for (const auto& arg : zero_warmup_args)
        zero_warmup_argv.push_back(arg.c_str());
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(zero_warmup_argv.size()), zero_warmup_argv.data());
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_EQ((*parsed)->optimization.perf_bench_warmup, 0);
}

// Sharpen flags reach LoadingParams and the --resume overlay; out-of-range values and unknown kernels are rejected.
TEST(ArgumentParserTest, SharpenFlagsLandInLoadingParamsAndRejectOutOfRangeValues) {
    const auto data_path = make_test_path("lfs_arg_parser_sharpen_data");
    const auto output_path = make_test_path("lfs_arg_parser_sharpen_output");
    const auto parse = [&](const std::vector<std::string>& extra) {
        std::vector<std::string> args{"LichtFeld-Studio", "--headless", "--data-path", data_path, "--output-path", output_path};
        args.insert(args.end(), extra.begin(), extra.end());
        std::vector<const char*> argv;
        for (const auto& arg : args)
            argv.push_back(arg.c_str());
        return lfs::io::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
    };

    auto parsed = parse({"--sharpen-kernel", "laplacian8", "--sharpen-amount", "1.5", "--sharpen-threshold", "0.02"});
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    const auto& sharpen = (*parsed)->dataset.loading_params.sharpen;
    EXPECT_EQ(sharpen.kernel, lfs::core::SharpenKernel::Laplacian8);
    EXPECT_FLOAT_EQ(sharpen.amount, 1.5f);
    EXPECT_FLOAT_EQ(sharpen.radius, 1.0f);
    EXPECT_FLOAT_EQ(sharpen.threshold, 0.02f);
    const auto overlay = nlohmann::json::parse((*parsed)->overrides.dataset_json);
    EXPECT_EQ(overlay["loading_params"]["sharpen_kernel"], "laplacian8");
    EXPECT_FLOAT_EQ(overlay["loading_params"]["sharpen_amount"].get<float>(), 1.5f);
    EXPECT_FALSE(overlay["loading_params"].contains("sharpen_radius"));

    for (const auto& [flag, value, field] : {std::array<std::string, 3>{"--sharpen-amount", "5.5", "sharpen_amount"},
                                             std::array<std::string, 3>{"--sharpen-radius", "0.1", "sharpen_radius"},
                                             std::array<std::string, 3>{"--sharpen-threshold", "1.5", "sharpen_threshold"},
                                             std::array<std::string, 3>{"--sharpen-kernel", "box", "'box'"}}) {
        const auto rejected = parse({flag, value});
        ASSERT_FALSE(rejected.has_value()) << flag;
        EXPECT_NE(rejected.error().find(field), std::string::npos) << rejected.error();
    }
}

TEST(ArgumentParserTest, InputLutIsCheckedAndStored) {
    const auto data_path = make_test_path("lfs_arg_parser_input_lut_data");
    const auto output_path = make_test_path("lfs_arg_parser_input_lut_output");
    const auto lut_path = std::filesystem::temp_directory_path() / "lfs_arg_parser_input_lut.cube";
    const auto broken_path = std::filesystem::temp_directory_path() / "lfs_arg_parser_input_lut_broken.cube";
    std::ofstream(lut_path) << "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
    std::ofstream(broken_path) << "LUT_3D_SIZE 2\n0 0 0\n";
    lfs::core::param::set_input_lut_check(&lfs::io::video::inputLutProblem);
    const auto parse = [&](const std::string& value) {
        const std::vector<std::string> args{"LichtFeld-Studio", "--headless", "--data-path", data_path,
                                            "--output-path", output_path, "--input-lut", value};
        std::vector<const char*> argv;
        for (const auto& arg : args)
            argv.push_back(arg.c_str());
        return lfs::io::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
    };

    // Stored absolute, so that a run resumed from another directory finds the file.
    const auto relative = lfs::core::path_to_utf8(std::filesystem::proximate(lut_path));
    for (const auto& [value, stored] : {std::pair<std::string, std::string>{"builtin:dji-dlog-m", "builtin:dji-dlog-m"},
                                        std::pair<std::string, std::string>{relative, lfs::core::path_to_utf8(lut_path)}}) {
        const auto parsed = parse(value);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        EXPECT_EQ((*parsed)->dataset.loading_params.input_lut, stored);
        const auto overlay = nlohmann::json::parse((*parsed)->overrides.dataset_json);
        EXPECT_EQ(overlay["loading_params"]["input_lut"], stored);
    }

    for (const auto& [value, expected] : {std::pair<std::string, std::string>{"builtin:no-such-log", "sony-slog3"},
                                          std::pair<std::string, std::string>{"/no/such/look.cube", "look.cube"},
                                          std::pair<std::string, std::string>{lfs::core::path_to_utf8(broken_path), "broken.cube"},
                                          std::pair<std::string, std::string>{"photo.png", "photo.png"},
                                          std::pair<std::string, std::string>{"", "requires"}}) {
        const auto rejected = parse(value);
        ASSERT_FALSE(rejected.has_value()) << value;
        EXPECT_NE(rejected.error().find("--input-lut"), std::string::npos) << rejected.error();
        EXPECT_NE(rejected.error().find(expected), std::string::npos) << rejected.error();
    }
    lfs::core::param::set_input_lut_check({});
    std::error_code ec;
    std::filesystem::remove(lut_path, ec);
    std::filesystem::remove(broken_path, ec);
}

TEST(ArgumentParserTest, LoadingFlagsAloneReachAResumedRun) {
    const auto data_path = make_test_path("lfs_arg_parser_loading_flags_data");
    const auto output_path = make_test_path("lfs_arg_parser_loading_flags_output");
    const char* argv[] = {"LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
                          "--output-path", output_path.c_str(), "--no-cpu-cache"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    const auto overlay = nlohmann::json::parse((*parsed)->overrides.dataset_json);
    EXPECT_EQ(overlay["loading_params"]["use_cpu_memory"], false);
}

TEST(ArgumentParserTest, NegativeShDegreeIntervalReportsSuppliedValue) {
    const auto data_path = make_test_path("lfs_arg_parser_sh_interval_data");
    const auto output_path = make_test_path("lfs_arg_parser_sh_interval_output");
    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--sh-degree-interval",
        "-1",
    };

    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("-1"), std::string::npos);
    EXPECT_EQ(parsed.error().find("18446744073709551615"), std::string::npos);
}

TEST(ArgumentParserTest, TrainingRejectsInvalidNormalLossSpace) {
    const auto data_path = make_test_path("lfs_arg_parser_invalid_normal_space_data");
    const auto output_path = make_test_path("lfs_arg_parser_invalid_normal_space_output");

    for (const auto& value : {"bogus", "WORLD", "", "42"}) {
        SCOPED_TRACE(std::string("--normal-loss-space=") + value);
        const char* argv[] = {
            "LichtFeld-Studio",
            "--headless",
            "--data-path",
            data_path.c_str(),
            "--output-path",
            output_path.c_str(),
            "--normal-loss-space",
            value};

        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed.has_value());
        EXPECT_NE(parsed.error().find("--normal-loss-space must be one of"), std::string::npos) << parsed.error();
    }
}

TEST(ArgumentParserTest, TrainingConfigRejectsUnknownNormalLossSpace) {
    const auto config_path = std::filesystem::path(make_test_path("lfs_invalid_normal_space_config")) / "config.json";
    {
        auto config_json = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
        config_json["normal_loss_space"] = "bogus";
        std::ofstream config_file(config_path);
        config_file << config_json.dump(2);
    }

    auto parsed = lfs::core::param::read_optim_params_from_json(config_path);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("normal_loss_space"), std::string::npos) << parsed.error();
    EXPECT_NE(parsed.error().find("bogus"), std::string::npos) << parsed.error();
    EXPECT_NE(parsed.error().find("camera-opencv"), std::string::npos) << parsed.error();
    EXPECT_NE(parsed.error().find("world"), std::string::npos) << parsed.error();
}

TEST(ArgumentParserTest, TrainingConfigRejectsUnknownBackgroundMode) {
    const auto config_path = std::filesystem::path(make_test_path("lfs_invalid_bg_mode_config")) / "config.json";
    {
        auto config_json = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
        config_json["bg_mode"] = "future-mode";
        std::ofstream config_file(config_path);
        config_file << config_json.dump(2);
    }

    auto parsed = lfs::core::param::read_optim_params_from_json(config_path);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("bg_mode"), std::string::npos) << parsed.error();
    EXPECT_NE(parsed.error().find("future-mode"), std::string::npos) << parsed.error();
    EXPECT_NE(parsed.error().find("solid_color"), std::string::npos) << parsed.error();
    EXPECT_NE(parsed.error().find("modulation"), std::string::npos) << parsed.error();
}

TEST(ArgumentParserTest, TrainingParsesNoDepthAutoGenerate) {
    const auto data_path = make_test_path("lfs_arg_parser_no_depth_auto_data");
    const auto output_path = make_test_path("lfs_arg_parser_no_depth_auto_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--use-depth-loss",
        "--no-depth-auto-generate"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.use_depth_loss);
    EXPECT_FALSE((*parsed)->optimization.depth_auto_generate);
    EXPECT_TRUE((*parsed)->optimization.normal_auto_generate);
}

TEST(ArgumentParserTest, TrainingParsesNoNormalAutoGenerate) {
    const auto data_path = make_test_path("lfs_arg_parser_no_normal_auto_data");
    const auto output_path = make_test_path("lfs_arg_parser_no_normal_auto_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--use-normal-loss",
        "--no-normal-auto-generate"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.use_normal_loss);
    EXPECT_FALSE((*parsed)->optimization.normal_auto_generate);
}

TEST(ArgumentParserTest, TrainingRejectsNormalStartAfterEnd) {
    const auto data_path = make_test_path("lfs_arg_parser_normal_schedule_order_data");
    const auto output_path = make_test_path("lfs_arg_parser_normal_schedule_order_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--use-normal-loss",
        "--normal-start-fraction",
        "0.8",
        "--normal-end-fraction",
        "0.4"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("normal_start_fraction must not exceed normal_end_fraction"),
              std::string::npos)
        << parsed.error();
}

TEST(ArgumentParserTest, TrainingRejectsNormalScheduleOutsideUnitInterval) {
    const auto data_path = make_test_path("lfs_arg_parser_normal_schedule_range_data");
    const auto output_path = make_test_path("lfs_arg_parser_normal_schedule_range_output");

    for (const auto& [flag, value] : {
             std::pair{"--normal-start-fraction", "1.5"},
             std::pair{"--normal-start-fraction", "-0.1"},
             std::pair{"--normal-end-fraction", "1.5"},
             std::pair{"--normal-end-fraction", "-0.1"}}) {
        SCOPED_TRACE(std::string(flag) + "=" + value);
        const char* argv[] = {
            "LichtFeld-Studio",
            "--headless",
            "--data-path",
            data_path.c_str(),
            "--output-path",
            output_path.c_str(),
            flag,
            value};

        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed.has_value());
        EXPECT_NE(parsed.error().find("must be finite and within [0, 1]"), std::string::npos)
            << parsed.error();
    }
}

TEST(ArgumentParserTest, TrainingParsesBackgroundModeModulation) {
    const auto data_path = make_test_path("lfs_arg_parser_bg_mode_modulation_data");
    const auto output_path = make_test_path("lfs_arg_parser_bg_mode_modulation_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "modulation"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_EQ((*parsed)->optimization.bg_mode, lfs::core::param::BackgroundMode::Modulation);
    EXPECT_TRUE((*parsed)->optimization.bg_modulation);
}

TEST(ArgumentParserTest, TrainingParsesBackgroundModeSkybox) {
    const auto data_path = make_test_path("lfs_arg_parser_bg_mode_skybox_data");
    const auto output_path = make_test_path("lfs_arg_parser_bg_mode_skybox_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "skysphere"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_EQ((*parsed)->optimization.bg_mode, lfs::core::param::BackgroundMode::Skysphere);
    EXPECT_FALSE((*parsed)->optimization.bg_modulation);
    EXPECT_NE(lfs::io::args::optimization_cli_help("--bg-mode").find("skysphere"), std::string::npos);

    const char* removed_argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "skybox"};
    auto parsed_removed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(removed_argv)), removed_argv);
    EXPECT_FALSE(parsed_removed.has_value());
}

// Catches a default that drops the exported sky shell, an opt-out that does not reach the
// trained parameters or their serialized form, and a parser that accepts both flags at once.
TEST(ArgumentParserTest, ExportSkyShellDefaultsOnAndOptOutSurvivesSerialization) {
    const auto data = make_test_path("lfs_arg_parser_export_shell_data");
    const auto out = make_test_path("lfs_arg_parser_export_shell_output");
    EXPECT_TRUE(lfs::core::param::OptimizationParameters{}.export_sky_shell);
    const auto parse = [&](const std::vector<const char*>& flags) {
        std::vector<const char*> argv = {"LichtFeld-Studio", "--headless", "--data-path", data.c_str(),
                                         "--output-path", out.c_str(), "--bg-mode", "skysphere"};
        argv.insert(argv.end(), flags.begin(), flags.end());
        return lfs::io::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
    };
    const std::pair<std::vector<const char*>, bool> cases[] = {
        {{}, true},
        {{"--export-sky-shell"}, true},
        {{"--no-export-sky-shell"}, false}};
    for (const auto& [flags, expected] : cases) {
        const auto parsed = parse(flags);
        ASSERT_TRUE(parsed) << parsed.error();
        const auto& opt = (*parsed)->optimization;
        EXPECT_EQ(opt.export_sky_shell, expected);
        EXPECT_EQ(opt.to_json().at("export_sky_shell"), expected);
    }
    const auto conflict = parse({"--export-sky-shell", "--no-export-sky-shell"});
    ASSERT_FALSE(conflict);
    EXPECT_NE(conflict.error().find("mutually exclusive"), std::string::npos);
    EXPECT_NE(lfs::io::args::optimization_cli_help("--no-export-sky-shell").find("Disable"), std::string::npos);
}

TEST(ArgumentParserTest, MaxElongationRatioFlagDefaultsValidationAndJson) {
    const auto data = make_test_path("lfs_arg_parser_elongation_data");
    const auto out = make_test_path("lfs_arg_parser_elongation_output");
    EXPECT_FLOAT_EQ(lfs::core::param::OptimizationParameters::mcmc_defaults().max_elongation_ratio, 0.0f);
    EXPECT_FLOAT_EQ(lfs::core::param::OptimizationParameters::igs_plus_defaults().max_elongation_ratio, 0.0f);
    EXPECT_FLOAT_EQ(lfs::core::param::OptimizationParameters::mrnf_defaults().max_elongation_ratio, 25.0f);
    EXPECT_FLOAT_EQ(lfs::core::param::OptimizationParameters::lidar_defaults().max_elongation_ratio, 5.0f);
    EXPECT_FLOAT_EQ(lfs::core::param::OptimizationParameters::lidar_defaults("mcmc").max_elongation_ratio, 0.0f);
    EXPECT_FLOAT_EQ(lfs::core::param::OptimizationParameters::lidar_defaults("igs+").max_elongation_ratio, 0.0f);

    const auto parse = [&](const std::vector<const char*>& flags) {
        std::vector<const char*> argv = {"LichtFeld-Studio", "--headless", "--data-path", data.c_str(),
                                         "--output-path", out.c_str()};
        argv.insert(argv.end(), flags.begin(), flags.end());
        return lfs::io::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
    };

    {
        const auto parsed = parse({"--max-elongation-ratio", "6.0"});
        ASSERT_TRUE(parsed) << parsed.error();
        const auto& opt = (*parsed)->optimization;
        EXPECT_FLOAT_EQ(opt.max_elongation_ratio, 6.0f);
        EXPECT_NEAR(opt.to_json().at("max_elongation_ratio").get<float>(), 6.0f, 1e-6f);
    }
    for (const char* disabled : {"0", "0.5", "1.0"}) {
        const auto parsed = parse({"--max-elongation-ratio", disabled});
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_FLOAT_EQ((*parsed)->optimization.max_elongation_ratio, std::stof(disabled));
    }
    {
        const auto parsed = parse({"--max-elongation-ratio", "100.0"});
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_FLOAT_EQ((*parsed)->optimization.max_elongation_ratio, 100.0f);
    }
    for (const char* bad : {"-2.0", "150.0"}) {
        const auto parsed = parse({"--max-elongation-ratio", bad});
        EXPECT_FALSE(parsed) << "expected rejection for max_elongation_ratio=" << bad;
    }
}

TEST(ArgumentParserTest, TrainingDepthCoherenceRegDefaultOverrideAndValidation) {
    const auto data_path = make_test_path("lfs_arg_parser_depth_coh_data");
    const auto output_path = make_test_path("lfs_arg_parser_depth_coh_output");

    // MRNF default is 0.05
    {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless",
            "--data-path", data_path.c_str(),
            "--output-path", output_path.c_str(),
            "--strategy", "mrnf"};
        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        EXPECT_FLOAT_EQ((*parsed)->optimization.depth_coherence_reg, 0.05f);
        EXPECT_FLOAT_EQ((*parsed)->optimization.vis_opacity_entropy_reg, 0.9f);
        EXPECT_FLOAT_EQ((*parsed)->optimization.sky_nullspace_reg, 0.025f);
    }
    // Explicit 0 disables
    {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless",
            "--data-path", data_path.c_str(),
            "--output-path", output_path.c_str(),
            "--strategy", "mrnf",
            "--depth-coherence-reg", "0"};
        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        EXPECT_FLOAT_EQ((*parsed)->optimization.depth_coherence_reg, 0.0f);
    }
    // Non-MRNF default stays 0
    {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless",
            "--data-path", data_path.c_str(),
            "--output-path", output_path.c_str(),
            "--strategy", "mcmc"};
        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        EXPECT_FLOAT_EQ((*parsed)->optimization.depth_coherence_reg, 0.0f);
    }
    // Negative rejected
    {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless",
            "--data-path", data_path.c_str(),
            "--output-path", output_path.c_str(),
            "--depth-coherence-reg", "-0.01"};
        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        EXPECT_FALSE(parsed.has_value());
    }
}

TEST(ArgumentParserTest, TrainingRejectsFloatBackgroundColor) {
    const auto data_path = make_test_path("lfs_arg_parser_bg_color_data");
    const auto output_path = make_test_path("lfs_arg_parser_bg_color_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "solidcolor",
        "--bg-color",
        "0.1,0.2,0.3"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("--bg-color must be #RRGGBB"), std::string::npos);
}

TEST(ArgumentParserTest, TrainingParsesHexBackgroundColor) {
    const auto data_path = make_test_path("lfs_arg_parser_bg_hex_color_data");
    const auto output_path = make_test_path("lfs_arg_parser_bg_hex_color_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "solidcolor",
        "--bg-color",
        "#FF8040"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_TRUE((*parsed)->cli_bg_color_set);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[0], 1.0f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[1], 128.0f / 255.0f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[2], 64.0f / 255.0f);
}

TEST(ArgumentParserTest, TrainingParsesLowercaseHexBackgroundColor) {
    const auto data_path = make_test_path("lfs_arg_parser_bg_lower_hex_color_data");
    const auto output_path = make_test_path("lfs_arg_parser_bg_lower_hex_color_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "solidcolor",
        "--bg-color",
        "#ff8040"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_TRUE((*parsed)->cli_bg_color_set);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[0], 1.0f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[1], 128.0f / 255.0f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[2], 64.0f / 255.0f);
}

TEST(ArgumentParserTest, TrainingParsesIntegerRgbBackgroundColorWithSpaces) {
    const auto data_path = make_test_path("lfs_arg_parser_bg_rgb_color_data");
    const auto output_path = make_test_path("lfs_arg_parser_bg_rgb_color_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "solidcolor",
        "--bg-color",
        "(255, 64, 32)"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_TRUE((*parsed)->cli_bg_color_set);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[0], 1.0f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[1], 64.0f / 255.0f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[2], 32.0f / 255.0f);
}

TEST(ArgumentParserTest, TrainingParsesIntegerRgbBackgroundColorWithoutSpaces) {
    const auto data_path = make_test_path("lfs_arg_parser_bg_rgb_compact_color_data");
    const auto output_path = make_test_path("lfs_arg_parser_bg_rgb_compact_color_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "solidcolor",
        "--bg-color",
        "(255,64,32)"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_TRUE((*parsed)->cli_bg_color_set);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[0], 1.0f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[1], 64.0f / 255.0f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.bg_color[2], 32.0f / 255.0f);
}

TEST(ArgumentParserTest, TrainingRejectsHexBackgroundColorWithoutHash) {
    const auto data_path = make_test_path("lfs_arg_parser_bg_hex_no_hash_data");
    const auto output_path = make_test_path("lfs_arg_parser_bg_hex_no_hash_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "solidcolor",
        "--bg-color",
        "FF8040"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("--bg-color must be #RRGGBB"), std::string::npos);
}

TEST(ArgumentParserTest, TrainingRejectsRgbBackgroundColorOutOfRange) {
    const auto data_path = make_test_path("lfs_arg_parser_bg_rgb_out_of_range_data");
    const auto output_path = make_test_path("lfs_arg_parser_bg_rgb_out_of_range_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "solidcolor",
        "--bg-color",
        "(256,64,32)"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("--bg-color must be #RRGGBB"), std::string::npos);
}

TEST(ArgumentParserTest, TrainingParsesImageBackgroundPath) {
    const auto dir = make_test_path("lfs_arg_parser_bg_image");
    const auto data_path = std::filesystem::path(dir) / "data";
    const auto output_path = std::filesystem::path(dir) / "output";
    const auto image_path = std::filesystem::path(dir) / "bg.png";
    std::filesystem::create_directories(data_path);
    std::filesystem::create_directories(output_path);
    std::ofstream(image_path).put('\n');

    const std::string data_str = data_path.string();
    const std::string output_str = output_path.string();
    const std::string image_str = image_path.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_str.c_str(),
        "--output-path",
        output_str.c_str(),
        "--bg-mode",
        "image",
        "--bg-image-path",
        image_str.c_str()};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_EQ((*parsed)->optimization.bg_mode, lfs::core::param::BackgroundMode::Image);
    EXPECT_EQ((*parsed)->optimization.bg_image_path, image_path);
}

TEST(ArgumentParserTest, TrainingRejectsImageBackgroundWithoutPath) {
    const auto data_path = make_test_path("lfs_arg_parser_bg_image_missing_data");
    const auto output_path = make_test_path("lfs_arg_parser_bg_image_missing_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "image"};

    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("--bg-image-path is required"), std::string::npos);
}

TEST(ArgumentParserTest, TrainingParsesMissingImageBackgroundForRuntimeValidation) {
    const auto data_path = make_test_path("lfs_arg_parser_bg_image_missing_file_data");
    const auto output_path = make_test_path("lfs_arg_parser_bg_image_missing_file_output");
    const auto image_path =
        std::filesystem::path(output_path) / "missing-background.png";
    const auto image_text = image_path.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--bg-mode",
        "image",
        "--bg-image-path",
        image_text.c_str(),
    };

    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_EQ((*parsed)->optimization.bg_image_path, image_path);
}

TEST(ArgumentParserTest, ResumeCliFlagsPopulateExplicitOverrides) {
    const auto directory = make_test_path("lfs_arg_parser_resume_overrides");
    const auto project = std::filesystem::path(directory) / "session.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();
    const auto output_path = make_test_path("lfs_arg_parser_resume_overrides_out");
    const auto output_text = output_path;

    const char* argv[] = {
        "LichtFeld-Studio",
        "--resume",
        project_text.c_str(),
        "--headless",
        "--train",
        "--eval",
        "--eval-steps",
        "30100",
        "-i",
        "30100",
        "--test-every",
        "64",
        "-o",
        output_text.c_str(),
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_TRUE((*parsed)->cli_iterations_set);
    EXPECT_EQ((*parsed)->optimization.iterations, 30100u);
    EXPECT_TRUE((*parsed)->optimization.enable_eval);
    EXPECT_EQ((*parsed)->optimization.eval_steps, std::vector<size_t>({30100}));
    EXPECT_EQ((*parsed)->dataset.test_every, 64);
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("iterations"));
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("enable_eval"));
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("eval_steps"));
    EXPECT_TRUE((*parsed)->overrides.has_dataset_key("test_every"));
    EXPECT_FALSE((*parsed)->overrides.has_optimization_key("max_cap"));

    lfs::core::param::TrainingParameters restored;
    restored.optimization.iterations = 30'000;
    restored.optimization.enable_eval = false;
    restored.optimization.eval_steps = {7'000, 30'000};
    restored.optimization.save_steps = {7'000, 30'000};
    restored.dataset.test_every = 8;
    restored.optimization.max_cap = 42;
    apply_explicit_training_overrides(restored, (*parsed)->overrides);
    EXPECT_EQ(restored.optimization.iterations, 30100u);
    EXPECT_TRUE(restored.optimization.enable_eval);
    EXPECT_EQ(restored.optimization.eval_steps, std::vector<size_t>({30100}));
    EXPECT_EQ(restored.dataset.test_every, 64);
    EXPECT_EQ(restored.optimization.max_cap, 42);
}

TEST(ArgumentParserTest, ResumeCliDepthAndNormalFlagsPopulateAndClearOverrides) {
    const auto directory = make_test_path("lfs_arg_parser_resume_depth_normal");
    const auto project = std::filesystem::path(directory) / "session.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();

    // 1. Metric depth mode + auto-generate + normal window flags are captured into resume overrides.
    {
        const char* argv[] = {
            "LichtFeld-Studio",
            "--resume",
            project_text.c_str(),
            "--depth-loss-mode",
            "metric",
            "--no-depth-auto-generate",
            "--no-normal-auto-generate",
            "--normal-start-fraction",
            "0.10",
            "--normal-end-fraction",
            "0.60",
        };
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        EXPECT_TRUE((*parsed)->overrides.has_optimization_key("depth_loss_mode_v2"));
        EXPECT_TRUE((*parsed)->overrides.has_optimization_key("depth_auto_generate"));
        EXPECT_TRUE((*parsed)->overrides.has_optimization_key("normal_auto_generate"));
        EXPECT_TRUE((*parsed)->overrides.has_optimization_key("normal_start_fraction"));
        EXPECT_TRUE((*parsed)->overrides.has_optimization_key("normal_end_fraction"));

        lfs::core::param::TrainingParameters restored;
        restored.optimization.depth_loss_mode = "ssi";
        restored.optimization.depth_auto_generate = true;
        restored.optimization.normal_auto_generate = true;
        apply_explicit_training_overrides(restored, (*parsed)->overrides);
        EXPECT_EQ(restored.optimization.depth_loss_mode, "metric");
        EXPECT_FALSE(restored.optimization.depth_auto_generate);
        EXPECT_FALSE(restored.optimization.normal_auto_generate);
        EXPECT_FLOAT_EQ(restored.optimization.normal_start_fraction, 0.10f);
        EXPECT_FLOAT_EQ(restored.optimization.normal_end_fraction, 0.60f);
    }

    // 2. Switching back to a non-metric depth mode clears a previously saved metric overlay.
    {
        const char* argv[] = {
            "LichtFeld-Studio",
            "--resume",
            project_text.c_str(),
            "--depth-loss-mode",
            "ssi-depth",
        };
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        EXPECT_TRUE((*parsed)->overrides.has_optimization_key("depth_loss_mode_v2"));

        lfs::core::param::TrainingParameters restored;
        restored.optimization.depth_loss_mode = "metric";
        apply_explicit_training_overrides(restored, (*parsed)->overrides);
        EXPECT_EQ(restored.optimization.depth_loss_mode, "ssi-depth");
    }
}

TEST(ArgumentParserTest, ResumeRejectsExplicitInitFile) {
    const auto directory = make_test_path("lfs_arg_parser_resume_init_conflict");
    const auto project = std::filesystem::path(directory) / "session.licht";
    const auto init = std::filesystem::path(directory) / "init.ply";
    std::ofstream(project).put('\n');
    std::ofstream(init).put('\n');
    const auto project_text = project.string();
    const auto init_text = init.string();

    const char* argv[] = {
        "LichtFeld-Studio",
        "--resume",
        project_text.c_str(),
        "--headless",
        "--train",
        "--init",
        init_text.c_str(),
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);

    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("--init"), std::string::npos);
    EXPECT_NE(parsed.error().find("--resume"), std::string::npos);
}

TEST(ArgumentParserTest, ResumeConfigKeysPopulateExplicitOverrides) {
    const auto directory = make_test_path("lfs_arg_parser_resume_config_overrides");
    const auto project = std::filesystem::path(directory) / "session.licht";
    std::ofstream(project).put('\n');
    const auto config_path = std::filesystem::path(directory) / "resume.json";
    auto config = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
    config["iterations"] = 30100;
    config["enable_eval"] = true;
    config["enable_save_eval_images"] = true;
    config["eval_steps"] = {30100};
    config["save_steps"] = {30100};
    std::ofstream(config_path) << config.dump(2);
    const auto project_text = project.string();
    const auto config_text = config_path.string();
    const auto output_path = make_test_path("lfs_arg_parser_resume_config_overrides_out");

    const char* argv[] = {
        "LichtFeld-Studio",
        "--resume",
        project_text.c_str(),
        "--headless",
        "--config",
        config_text.c_str(),
        "--test-every",
        "64",
        "-o",
        output_path.c_str(),
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    std::error_code ec;
    std::filesystem::remove(config_path, ec);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("iterations"));
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("eval_steps"));
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("save_steps"));
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("enable_eval"));
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("enable_save_eval_images"));
    EXPECT_TRUE((*parsed)->overrides.has_dataset_key("test_every"));

    lfs::core::param::TrainingParameters restored;
    restored.optimization.iterations = 30'000;
    restored.optimization.enable_eval = false;
    restored.optimization.enable_save_eval_images = false;
    restored.optimization.eval_steps = {7'000, 30'000};
    restored.optimization.save_steps = {7'000, 30'000};
    restored.dataset.test_every = 8;
    apply_explicit_training_overrides(restored, (*parsed)->overrides);
    EXPECT_EQ(restored.optimization.iterations, 30100u);
    EXPECT_TRUE(restored.optimization.enable_eval);
    EXPECT_TRUE(restored.optimization.enable_save_eval_images);
    EXPECT_EQ(restored.optimization.eval_steps, std::vector<size_t>({30100}));
    EXPECT_EQ(restored.optimization.save_steps, std::vector<size_t>({30100}));
    EXPECT_EQ(restored.dataset.test_every, 64);
}

TEST(ArgumentParserTest, InitFileConflictsWithRandomInitialization) {
    const auto data_path = make_test_path("lfs_arg_parser_random_init_data");
    const auto output_path = make_test_path("lfs_arg_parser_random_init_output");
    const auto init_path = std::filesystem::path(
                               make_test_path("lfs_arg_parser_random_init_input")) /
                           "init.ply";
    std::ofstream(init_path).put('\n');
    const auto init_text = init_path.string();

    const char* argv[] = {
        "LichtFeld-Studio",
        "--headless",
        "--data-path",
        data_path.c_str(),
        "--output-path",
        output_path.c_str(),
        "--random",
        "--init",
        init_text.c_str(),
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);

    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("--init"), std::string::npos);
    EXPECT_NE(parsed.error().find("--random"), std::string::npos);
}

TEST(ArgumentParserTest, ViewModeHonorsMcpPortOverride) {
    const auto directory = make_test_path("lfs_arg_parser_view_mcp_port");
    const auto ply = std::filesystem::path(directory) / "some.ply";
    std::ofstream(ply).put('\n');
    const auto ply_text = ply.string();

    const char* argv[] = {
        "LichtFeld-Studio",
        "-v",
        ply_text.c_str(),
        "--mcp-port",
        "45690",
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_EQ((*parsed)->mcp_port, std::optional<int>(45690));
}

TEST(ArgumentParserTest, HeadlessModeRejectsMcpPortOverride) {
    const auto data_path = make_test_path("lfs_arg_parser_headless_mcp_data");
    const auto output_path = make_test_path("lfs_arg_parser_headless_mcp_output");

    const char* argv[] = {
        "LichtFeld-Studio", "--headless", "--data-path", data_path.c_str(),
        "--output-path", output_path.c_str(), "--mcp-port", "45690"};
    const auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed);
    EXPECT_NE(parsed.error().find("headless"), std::string::npos);
    EXPECT_NE(parsed.error().find("--mcp-port"), std::string::npos);
}

#ifndef LFS_BUILD_PORTABLE
TEST(ArgumentParserTest, ViewModeHonorsNoSplash) {
    const auto directory = make_test_path("lfs_arg_parser_view_no_splash");
    const auto ply = std::filesystem::path(directory) / "some.ply";
    std::ofstream(ply).put('\n');
    const auto ply_text = ply.string();

    const char* argv[] = {
        "LichtFeld-Studio",
        "-v",
        ply_text.c_str(),
        "--no-splash",
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.no_splash);
}
#endif

TEST(ArgumentParserTest, ViewModeRejectsOutOfRangeMcpPort) {
    const auto directory = make_test_path("lfs_arg_parser_view_mcp_port_invalid");
    const auto ply = std::filesystem::path(directory) / "some.ply";
    std::ofstream(ply).put('\n');
    const auto ply_text = ply.string();

    const char* argv[] = {
        "LichtFeld-Studio",
        "-v",
        ply_text.c_str(),
        "--mcp-port",
        "70000",
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("must be between 1 and 65535"),
              std::string::npos);
}

TEST(ArgumentParserTest, EvalStepsAcceptCommaListsAndRepeats) {
    const auto data_path = make_test_path("lfs_arg_parser_eval_steps_data");
    const auto output_path = make_test_path("lfs_arg_parser_eval_steps_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--eval",
        "--eval-steps",
        "7000, 1000,7000",
        "--eval-steps",
        "30000",
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();

    EXPECT_TRUE((*parsed)->optimization.enable_eval);
    EXPECT_EQ((*parsed)->optimization.eval_steps, (std::vector<size_t>{1000, 7000, 30000}));
}

// Catches --save-project-at-iter dropping a value of its comma list or accepting something that is not
// an iteration of the run or several iterations without --save-project-path, and --save-project-path being
// accepted without it or without .licht.
TEST(ArgumentParserTest, SaveProjectAtIterAcceptsCommaListsAndRejectsBadValues) {
    const auto data_path = make_test_path("lfs_arg_parser_save_project_list_data");
    const auto output_path = make_test_path("lfs_arg_parser_save_project_list_output");
    const auto parse = [&](std::vector<const char*> extra) {
        std::vector<const char*> argv = {"LichtFeld-Studio", "-d", data_path.c_str(), "-o", output_path.c_str()};
        argv.insert(argv.end(), extra.begin(), extra.end());
        return lfs::io::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
    };

    auto parsed = parse({"--save-project-at-iter", "15000, 7000,15000", "--save-project-path", "out.licht"});
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_EQ((*parsed)->save_project_at_iteration, (std::vector<size_t>{7000, 15000}));
    EXPECT_EQ((*parsed)->save_project_path, std::filesystem::path("out.licht"));

    for (const auto& bad : std::vector<std::vector<const char*>>{
             {"--save-project-at-iter", "0"},
             {"--save-project-at-iter", "7000,"},
             {"--save-project-at-iter", "abc"},
             {"--save-project-at-iter", "7000,999999999", "--save-project-path", "out.licht"},
             {"--save-project-at-iter", "7000,15000"},
             {"--save-project-path", "out.licht"},
             {"--save-project-at-iter", "7000", "--save-project-path", "out"},
         }) {
        auto rejected = parse(bad);
        ASSERT_FALSE(rejected.has_value()) << bad.back();
        EXPECT_NE(rejected.error().find("--save-project-"), std::string::npos) << rejected.error();
    }
}

// Catches a parser that accepts only one spelling or fails to store the selected enum value.
TEST(ArgumentParserTest, EvalSpaceAcceptsBothRegisteredValues) {
    const auto data_path = make_test_path("lfs_arg_parser_eval_space_data");
    const auto output_path = make_test_path("lfs_arg_parser_eval_space_output");
    const std::vector<std::pair<const char*, lfs::core::param::EvalSpace>> cases = {
        {"distorted", lfs::core::param::EvalSpace::Distorted},
        {"undistorted", lfs::core::param::EvalSpace::Undistorted},
    };

    for (const auto& [value, expected] : cases) {
        const char* argv[] = {
            "LichtFeld-Studio",
            "-d",
            data_path.c_str(),
            "-o",
            output_path.c_str(),
            "--undistort",
            "--eval-space",
            value,
        };
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed.has_value()) << value << ": " << parsed.error();
        EXPECT_EQ((*parsed)->optimization.eval_space, expected) << value;
        EXPECT_TRUE((*parsed)->overrides.has_optimization_key("eval_space")) << value;
    }
}

// Catches an unvalidated CLI map or JSON enum that silently falls back to distorted evaluation.
TEST(ArgumentParserTest, EvalSpaceRejectsInvalidCliAndConfigValues) {
    const auto data_path = make_test_path("lfs_arg_parser_bad_eval_space_data");
    const auto output_path = make_test_path("lfs_arg_parser_bad_eval_space_output");

    const char* cli_argv[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--undistort",
        "--eval-space",
        "source",
    };
    auto from_cli = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(cli_argv)), cli_argv);
    ASSERT_FALSE(from_cli.has_value());
    EXPECT_NE(from_cli.error().find("eval_space"), std::string::npos) << from_cli.error();

    const auto config_path =
        std::filesystem::path(make_test_path("lfs_arg_parser_bad_eval_space_config")) /
        "config.json";
    auto optimization = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
    optimization["undistort"] = true;
    optimization["eval_space"] = "source";
    std::ofstream(config_path) << nlohmann::json{{"optimization", optimization}}.dump();
    const auto config_text = config_path.string();
    const char* config_argv[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--config",
        config_text.c_str(),
    };
    auto from_config = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(config_argv)), config_argv);
    ASSERT_FALSE(from_config.has_value());
    EXPECT_NE(from_config.error().find("eval_space"), std::string::npos)
        << from_config.error();
}

// Catches an explicit CLI selection being accepted when there is no undistorted render space.
TEST(ArgumentParserTest, EvalSpaceCliWithoutUndistortStopsTheRun) {
    const auto data_path = make_test_path("lfs_arg_parser_eval_space_no_undistort_data");
    const auto output_path = make_test_path("lfs_arg_parser_eval_space_no_undistort_output");

    for (const auto& args : std::vector<std::vector<const char*>>{
             {"LichtFeld-Studio", "-d", data_path.c_str(), "-o", output_path.c_str(),
              "--eval-space", "distorted"},
             {"LichtFeld-Studio", "-d", data_path.c_str(), "-o", output_path.c_str(),
              "--eval-space=undistorted"}}) {
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(args.size()), args.data());
        ASSERT_FALSE(parsed.has_value());
        EXPECT_NE(parsed.error().find("--eval-space needs --undistort"), std::string::npos)
            << parsed.error();
    }
}

// Every saved training config carries eval_space; reusing one without --undistort must still
// load, the value simply has no effect there.
TEST(ArgumentParserTest, EvalSpaceConfigWithoutUndistortIsAccepted) {
    const auto directory = make_test_path("lfs_arg_parser_eval_space_config_rule");
    const auto data_path = make_test_path("lfs_arg_parser_eval_space_config_rule_data");
    const auto output_path = make_test_path("lfs_arg_parser_eval_space_config_rule_output");
    const auto config_path = std::filesystem::path(directory) / "config.json";
    auto optimization = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
    optimization["undistort"] = false;
    const auto config_text = config_path.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--config",
        config_text.c_str(),
    };

    for (const char* value : {"distorted", "undistorted"}) {
        optimization["eval_space"] = value;
        std::ofstream(config_path) << nlohmann::json{{"optimization", optimization}}.dump();
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        EXPECT_TRUE(parsed.has_value()) << value << ": " << parsed.error();
    }
}

// Catches missing serialization, config loading, or explicit override replay during resume.
TEST(ArgumentParserTest, EvalSpaceConfigRoundTripAndResumeKeepTheValue) {
    const auto directory = make_test_path("lfs_arg_parser_eval_space_round_trip");
    const auto data_path = make_test_path("lfs_arg_parser_eval_space_round_trip_data");
    const auto output_path = make_test_path("lfs_arg_parser_eval_space_round_trip_output");
    const auto config_path = std::filesystem::path(directory) / "training_config.json";
    lfs::core::param::TrainingParameters written;
    written.optimization.undistort = true;
    written.optimization.eval_space = lfs::core::param::EvalSpace::Undistorted;
    const auto saved = lfs::core::param::save_training_parameters_to_json(written, config_path);
    ASSERT_TRUE(saved.has_value()) << saved.error();

    const auto config_text = config_path.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--config",
        config_text.c_str(),
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.undistort);
    EXPECT_EQ((*parsed)->optimization.eval_space,
              lfs::core::param::EvalSpace::Undistorted);
    EXPECT_EQ((*parsed)->optimization.to_json().at("eval_space"), "undistorted");
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("eval_space"));

    lfs::core::param::TrainingParameters restored;
    restored.optimization.undistort = false;
    restored.optimization.eval_space = lfs::core::param::EvalSpace::Distorted;
    apply_explicit_training_overrides(restored, (*parsed)->overrides);
    EXPECT_TRUE(restored.optimization.undistort);
    EXPECT_EQ(restored.optimization.eval_space,
              lfs::core::param::EvalSpace::Undistorted);
}

TEST(ArgumentParserTest, EvalStepsRejectNonPositiveOrMalformedValues) {
    const auto data_path = make_test_path("lfs_arg_parser_bad_eval_steps_data");
    const auto output_path = make_test_path("lfs_arg_parser_bad_eval_steps_output");

    for (const char* value : {"1000,abc", "0", "1000,,2000", "-5", "7000x"}) {
        const char* argv[] = {
            "LichtFeld-Studio",
            "-d",
            data_path.c_str(),
            "-o",
            output_path.c_str(),
            "--eval-steps",
            value,
        };
        auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed.has_value()) << value;
        EXPECT_NE(parsed.error().find("--eval-steps"), std::string::npos) << parsed.error();
    }
}

TEST(ArgumentParserTest, EvaluationFlagsOverrideTheConfigFile) {
    const auto data_path = make_test_path("lfs_arg_parser_eval_config_data");
    const auto output_path = make_test_path("lfs_arg_parser_eval_config_output");
    const auto config_path = std::filesystem::path(make_test_path("lfs_arg_parser_eval_config")) / "config.json";
    auto optimization = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
    optimization["enable_eval"] = false;
    optimization["eval_steps"] = {100};
    std::ofstream(config_path) << nlohmann::json{{"dataset", {{"test_every", 4}}}, {"optimization", optimization}}.dump();
    const auto config_text = config_path.string();

    const char* config_only[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--config",
        config_text.c_str(),
    };
    auto from_config = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(config_only)), config_only);
    ASSERT_TRUE(from_config.has_value()) << from_config.error();
    EXPECT_FALSE((*from_config)->optimization.enable_eval);
    EXPECT_EQ((*from_config)->optimization.eval_steps, (std::vector<size_t>{100}));

    const char* with_cli[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--config",
        config_text.c_str(),
        "--eval",
        "--eval-steps",
        "5,10",
        "--test-every",
        "2",
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(with_cli)), with_cli);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    const auto& params = **parsed;
    EXPECT_TRUE(params.optimization.enable_eval);
    EXPECT_EQ(params.optimization.eval_steps, (std::vector<size_t>{5, 10}));
    EXPECT_EQ(params.dataset.test_every, 2);

    // Resume and project flows re-apply the recorded overrides; the CLI still wins there.
    lfs::core::param::TrainingParameters restored;
    apply_explicit_training_overrides(restored, params.overrides);
    EXPECT_TRUE(restored.optimization.enable_eval);
    EXPECT_EQ(restored.optimization.eval_steps, (std::vector<size_t>{5, 10}));
    EXPECT_EQ(restored.dataset.test_every, 2);
}

TEST(ArgumentParserTest, EvalStepsWithoutEvaluationStopTheRun) {
    const auto data_path = make_test_path("lfs_arg_parser_eval_steps_no_eval_data");
    const auto output_path = make_test_path("lfs_arg_parser_eval_steps_no_eval_output");

    for (const char* flag : {"--eval-steps", "--eval-steps=7000,20000"}) {
        std::vector<const char*> argv = {"LichtFeld-Studio", "-d", data_path.c_str(), "-o", output_path.c_str(), flag};
        if (std::string_view(flag) == "--eval-steps")
            argv.push_back("7000,20000");
        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
        ASSERT_FALSE(parsed.has_value()) << flag;
        EXPECT_NE(parsed.error().find("--eval-steps needs --eval"), std::string::npos) << parsed.error();
    }

    const char* with_eval[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--eval-steps",
        "7000,20000",
        "--eval",
    };
    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(with_eval)), with_eval);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_EQ((*parsed)->optimization.eval_steps, (std::vector<size_t>{7000, 20000}));
}

TEST(ArgumentParserTest, EvalStepsAcceptEvaluationEnabledByTheConfigFile) {
    const auto data_path = make_test_path("lfs_arg_parser_eval_steps_config_data");
    const auto output_path = make_test_path("lfs_arg_parser_eval_steps_config_output");
    const auto config_path =
        std::filesystem::path(make_test_path("lfs_arg_parser_eval_steps_config")) / "config.json";
    auto optimization = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
    optimization["enable_eval"] = true;
    std::ofstream(config_path) << nlohmann::json{{"optimization", optimization}}.dump();
    const auto config_text = config_path.string();

    const char* argv[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--config",
        config_text.c_str(),
        "--eval-steps",
        "500",
    };
    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.enable_eval);
    EXPECT_EQ((*parsed)->optimization.eval_steps, (std::vector<size_t>{500}));
}

// Catches working-directory-dependent persistence or lost explicit resume overrides.
TEST(ArgumentParserTest, EvalMeshMaskStoresAbsolutePathAndSurvivesResume) {
    const auto directory = std::filesystem::path(
        make_test_path("lfs_arg_parser_eval_mesh"));
    const auto mesh = directory / "mask.obj";
    std::ofstream(mesh) << "v 0 0 1\nv 1 0 1\nv 0 1 1\nf 1 2 3\n";
    const auto spec = "mesh:" + mesh.string();
    const char* argv[] = {
        "LichtFeld-Studio",
        "--eval",
        "--eval-mask",
        spec.c_str(),
    };
    const auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    const auto expected = lfs::core::path_to_utf8(
        std::filesystem::weakly_canonical(mesh));
    EXPECT_EQ((*parsed)->optimization.eval_mask, expected);
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("eval_mask"));

    const auto round_trip = lfs::core::param::OptimizationParameters::from_json(
        (*parsed)->optimization.to_json());
    EXPECT_EQ(round_trip.eval_mask, expected);

    lfs::core::param::TrainingParameters restored;
    restored.optimization.eval_mask.clear();
    apply_explicit_training_overrides(restored, (*parsed)->overrides);
    EXPECT_EQ(restored.optimization.eval_mask, expected);
}

// Catches a box spec that is stored unnormalized, lost on resume, or accepted when malformed.
TEST(ArgumentParserTest, EvalBoxMaskNormalizesSurvivesResumeAndRejectsMalformedBoxes) {
    const char* argv[] = {"LichtFeld-Studio", "--eval", "--eval-mask", "bbox: -1, -2,0.5 ,1,2,3"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_EQ((*parsed)->optimization.eval_mask, "bbox:-1,-2,0.5,1,2,3");
    EXPECT_EQ(lfs::core::param::OptimizationParameters::from_json((*parsed)->optimization.to_json()).eval_mask,
              "bbox:-1,-2,0.5,1,2,3");
    lfs::core::param::TrainingParameters restored;
    apply_explicit_training_overrides(restored, (*parsed)->overrides);
    EXPECT_EQ(restored.optimization.eval_mask, "bbox:-1,-2,0.5,1,2,3");

    for (const char* spec : {"bbox:1,0,0,0,1,1", "bbox:0,0,0,1,1", "bbox:0,0,0,1,1,1,1", "bbox:0,0,0,1,x,1", "bbox:"}) {
        const char* bad[] = {"LichtFeld-Studio", "--eval", "--eval-mask", spec};
        EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(bad)), bad)) << spec;
        lfs::core::param::OptimizationParameters params;
        params.enable_eval = true;
        params.eval_mask = spec;
        EXPECT_FALSE(params.validate().empty()) << spec;
    }
}

// Catches report lists that lose their order, are not stored in the project and the explicit overrides, accept an
// entry they cannot score or turn on without an evaluation or a mask; and compare ignoring the option.
TEST(ArgumentParserTest, EvalMaskReportKeepsTheOrderSurvivesResumeAndRejectsBadLists) {
    const auto parse = [](const char* report) {
        const char* argv[] = {"LichtFeld-Studio", "--eval", "--eval-mask", "bbox:-1,-1,-1,1,1,1", report};
        return lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    };
    for (const auto& [report, stored] : {std::pair{"--eval-mask-report=mask", "mask"},
                                         std::pair{"--eval-mask-report=inverted, mask", "inverted,mask"},
                                         std::pair{"--eval-mask-report=unmasked,inverted,mask", "unmasked,inverted,mask"}}) {
        SCOPED_TRACE(report);
        const auto parsed = parse(report);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->optimization.eval_mask_report, stored);
        EXPECT_EQ(lfs::core::param::OptimizationParameters::from_json((*parsed)->optimization.to_json()).eval_mask_report,
                  stored);
        lfs::core::param::TrainingParameters restored;
        apply_explicit_training_overrides(restored, (*parsed)->overrides);
        EXPECT_EQ(restored.optimization.eval_mask_report, stored);
    }

    for (const char* bad : {"--eval-mask-report=mask,background", "--eval-mask-report=mask,mask",
                            "--eval-mask-report=mask,", "--eval-mask-report="}) {
        const auto parsed = parse(bad);
        ASSERT_FALSE(parsed) << bad;
        EXPECT_NE(parsed.error().find("--eval-mask-report"), std::string::npos) << parsed.error();
    }
    const char* without_eval[] = {"LichtFeld-Studio", "--eval-mask-report=mask,unmasked"};
    EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(without_eval)), without_eval));
    const char* without_mask[] = {"LichtFeld-Studio", "--eval", "--eval-mask-report=inverted"};
    const auto unmasked_run = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(without_mask)), without_mask);
    ASSERT_FALSE(unmasked_run);
    EXPECT_NE(unmasked_run.error().find("needs --eval-mask"), std::string::npos) << unmasked_run.error();

    const auto directory = std::filesystem::path(make_test_path("lfs_arg_parser_compare_report"));
    std::filesystem::create_directories(directory / "reference");
    std::filesystem::create_directories(directory / "test");
    std::filesystem::create_directories(directory / "masks");
    const auto reference = (directory / "reference").string();
    const auto test = (directory / "test").string();
    const auto masks = "masks:" + (directory / "masks").string();
    const char* compare_argv[] = {"LichtFeld-Studio", "compare", reference.c_str(), test.c_str(),
                                  "--eval-mask", masks.c_str(), "--eval-mask-report=inverted,unmasked"};
    const auto compared = lfs::io::args::parse_args(static_cast<int>(std::size(compare_argv)), compare_argv);
    ASSERT_TRUE(compared) << compared.error();
    const auto* mode = std::get_if<lfs::io::args::CompareMode>(&*compared);
    ASSERT_NE(mode, nullptr);
    EXPECT_EQ(mode->params.evaluation.eval_mask_report, "inverted,unmasked");
    const char* compare_bad[] = {"LichtFeld-Studio", "compare", reference.c_str(), test.c_str(),
                                 "--eval-mask-report=inverted"};
    EXPECT_FALSE(lfs::io::args::parse_args(static_cast<int>(std::size(compare_bad)), compare_bad));
}

// Catches a folder, depth or crop box source that is stored unnormalized or accepted when malformed, and
// "none" failing to clear the mask a resumed project carries.
TEST(ArgumentParserTest, EvalFolderDepthAndCropBoxMasksParseAndValidate) {
    const auto directory = std::filesystem::path(make_test_path("lfs_arg_parser_eval_folder"));
    std::filesystem::create_directories(directory / "masks");
    const auto spec = "masks:" + (directory / "masks" / "..").string() + "/masks";
    const char* argv[] = {"LichtFeld-Studio", "--eval", "--eval-mask", spec.c_str()};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    const auto expected = "masks:" + lfs::core::path_to_utf8(std::filesystem::weakly_canonical(directory / "masks"));
    EXPECT_EQ((*parsed)->optimization.eval_mask, expected);
    EXPECT_EQ(lfs::core::param::OptimizationParameters::from_json((*parsed)->optimization.to_json()).eval_mask, expected);

    const char* depth[] = {"LichtFeld-Studio", "--eval", "--eval-mask", "depth: 0.5 ,12"};
    const auto parsed_depth = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(depth)), depth);
    ASSERT_TRUE(parsed_depth) << parsed_depth.error();
    EXPECT_EQ((*parsed_depth)->optimization.eval_mask, "depth:0.5,12");
    for (const char* spec : {"depth:3,2", "depth:-1,2", "depth:1,2,3", "depth:"}) {
        const char* bad_depth[] = {"LichtFeld-Studio", "--eval", "--eval-mask", spec};
        EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(bad_depth)), bad_depth)) << spec;
    }

    const char* none[] = {"LichtFeld-Studio", "--eval", "--eval-mask", "none"};
    const auto parsed_none = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(none)), none);
    ASSERT_TRUE(parsed_none) << parsed_none.error();
    lfs::core::param::TrainingParameters resumed;
    resumed.optimization.eval_mask = "points:2,3";
    resumed.optimization.eval_mask_report = "inverted";
    apply_explicit_training_overrides(resumed, (*parsed_none)->overrides);
    EXPECT_TRUE(resumed.optimization.eval_mask.empty());
    EXPECT_TRUE(resumed.optimization.eval_mask_report.empty());

    const char* cropbox[] = {"LichtFeld-Studio", "--eval", "--eval-mask", "cropbox"};
    const auto parsed_cropbox = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(cropbox)), cropbox);
    ASSERT_TRUE(parsed_cropbox) << parsed_cropbox.error();
    EXPECT_EQ((*parsed_cropbox)->optimization.eval_mask, "cropbox");

    // A missing folder stops a command line, but stored settings stay valid so the project still opens;
    // training reports the folder when it sets up evaluation.
    const auto missing = "masks:" + (directory / "absent").string();
    const char* bad[] = {"LichtFeld-Studio", "--eval", "--eval-mask", missing.c_str()};
    EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(bad)), bad));
    lfs::core::param::OptimizationParameters params;
    params.enable_eval = true;
    params.eval_mask = missing;
    EXPECT_TRUE(params.validate().empty()) << params.validate();
    params.eval_mask = "masks:relative/masks";
    EXPECT_FALSE(params.validate().empty());
}

// Catches a points file mistaken for radius,close, stored relative, accepted when missing, or lost on resume.
TEST(ArgumentParserTest, EvalPointsFileMaskParsesValidatesAndSurvivesResume) {
    const auto directory = std::filesystem::path(make_test_path("lfs_arg_parser_eval_points"));
    std::filesystem::create_directories(directory);
    std::ofstream(directory / "subject.ply") << "ply\n";
    const auto spec = "points:" + (directory / "." / "subject.ply").string();
    const char* argv[] = {"LichtFeld-Studio", "--eval", "--eval-mask", spec.c_str()};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    const auto expected = "points:" + lfs::core::path_to_utf8(std::filesystem::weakly_canonical(directory / "subject.ply"));
    EXPECT_EQ((*parsed)->optimization.eval_mask, expected);
    EXPECT_EQ(lfs::core::param::eval_mask_points_file(expected), expected.substr(7));
    EXPECT_EQ(lfs::core::param::OptimizationParameters::from_json((*parsed)->optimization.to_json()).eval_mask, expected);
    EXPECT_TRUE((*parsed)->optimization.validate().empty());

    EXPECT_FALSE(lfs::core::param::eval_mask_points_file("points:3,4"));
    EXPECT_FALSE(lfs::core::param::eval_mask_splat_file(spec));

    const auto splat_spec = "splat:" + (directory / "." / "subject.ply").string();
    const char* splat_argv[] = {"LichtFeld-Studio", "--eval", "--eval-mask", splat_spec.c_str()};
    const auto parsed_splat = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(splat_argv)), splat_argv);
    ASSERT_TRUE(parsed_splat) << parsed_splat.error();
    const auto splat_expected =
        "splat:" + lfs::core::path_to_utf8(std::filesystem::weakly_canonical(directory / "subject.ply"));
    EXPECT_EQ((*parsed_splat)->optimization.eval_mask, splat_expected);
    EXPECT_EQ(lfs::core::param::eval_mask_splat_file(splat_expected), splat_expected.substr(6));
    EXPECT_FALSE(lfs::core::param::eval_mask_points_file(splat_expected));
    const auto absent_splat = "splat:" + (directory / "absent.ply").string();
    const char* missing_splat[] = {"LichtFeld-Studio", "--eval", "--eval-mask", absent_splat.c_str()};
    EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(missing_splat)), missing_splat));
    EXPECT_FLOAT_EQ((*parsed_splat)->optimization.eval_mask_opacity, 0.85f);
    const char* opacity_argv[] = {"LichtFeld-Studio", "--eval", "--eval-mask", splat_spec.c_str(), "--eval-mask-opacity", "0.6"};
    const auto parsed_opacity = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(opacity_argv)), opacity_argv);
    ASSERT_TRUE(parsed_opacity) << parsed_opacity.error();
    EXPECT_FLOAT_EQ((*parsed_opacity)->optimization.eval_mask_opacity, 0.6f);
    EXPECT_FLOAT_EQ(lfs::core::param::OptimizationParameters::from_json((*parsed_opacity)->optimization.to_json()).eval_mask_opacity, 0.6f);
    for (const char* bad : {"0", "1.5"}) {
        const char* bad_argv[] = {"LichtFeld-Studio", "--eval", "--eval-mask", splat_spec.c_str(), "--eval-mask-opacity", bad};
        EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(bad_argv)), bad_argv)) << bad;
    }
    lfs::core::param::OptimizationParameters relative_splat;
    relative_splat.enable_eval = true;
    relative_splat.eval_mask = "splat:subject.ply";
    EXPECT_FALSE(relative_splat.validate().empty());
    EXPECT_FALSE(lfs::core::param::eval_mask_points_file("points"));

    const auto absent = "points:" + (directory / "absent.ply").string();
    const char* missing[] = {"LichtFeld-Studio", "--eval", "--eval-mask", absent.c_str()};
    EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(missing)), missing));

    lfs::core::param::OptimizationParameters relative;
    relative.enable_eval = true;
    relative.eval_mask = "points:subject.ply";
    EXPECT_FALSE(relative.validate().empty());
}

// Catches accepting an unknown source, missing file, or ineffective evaluation flags.
TEST(ArgumentParserTest, EvalMeshMaskRejectsInvalidSourceFileAndFlagCombinations) {
    const auto directory = std::filesystem::path(
        make_test_path("lfs_arg_parser_bad_eval_mesh"));
    const auto mesh = directory / "mask.obj";
    std::ofstream(mesh).put('\n');
    const auto mesh_spec = "mesh:" + mesh.string();
    const auto missing_spec = "mesh:" + (directory / "missing.obj").string();
    const auto unknown_spec = "image:" + mesh.string();

    const std::vector<std::pair<std::vector<const char*>, std::string_view>> cases{
        {{"LichtFeld-Studio", "--eval", "--eval-mask", unknown_spec.c_str()},
         "Invalid --eval-mask source"},
        {{"LichtFeld-Studio", "--eval", "--eval-mask", missing_spec.c_str()},
         "does not exist"},
        {{"LichtFeld-Studio", "--eval-mask", mesh_spec.c_str()},
         "needs --eval"},
    };
    for (const auto& [arguments, expected] : cases) {
        const auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(arguments.size()), arguments.data());
        ASSERT_FALSE(parsed) << expected;
        EXPECT_NE(parsed.error().find(expected), std::string::npos)
            << parsed.error();
    }
}

TEST(ArgumentParserTest, EvalAllTrainsOnEveryImageAndEnablesEvaluation) {
    const auto data_path = make_test_path("lfs_arg_parser_eval_all_data");
    const auto output_path = make_test_path("lfs_arg_parser_eval_all_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--eval-all",
        "--eval-steps",
        "500,1000",
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed.has_value()) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.enable_eval);
    EXPECT_TRUE((*parsed)->optimization.eval_all);
    EXPECT_FALSE((*parsed)->optimization.holds_out_eval_images());
    EXPECT_EQ((*parsed)->optimization.eval_steps, (std::vector<size_t>{500, 1000}));
}

TEST(ArgumentParserTest, EvalAllRejectsTestEvery) {
    const auto data_path = make_test_path("lfs_arg_parser_eval_all_bad_data");
    const auto output_path = make_test_path("lfs_arg_parser_eval_all_bad_output");

    const char* argv[] = {
        "LichtFeld-Studio",
        "-d",
        data_path.c_str(),
        "-o",
        output_path.c_str(),
        "--eval-all",
        "--test-every",
        "4",
    };
    auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed.has_value());
    EXPECT_NE(parsed.error().find("--test-every"), std::string::npos) << parsed.error();
}

// Catches a conflict check placed after a mode's early return or blind to -i, joined or = spellings.
TEST(ArgumentParserTest, IterationsAndStepsScalerConflictBeforeModeChecks) {
    const std::vector<std::vector<std::string>> cases{
        {"--iter", "2500", "--steps-scaler", "0.5"},
        {"-i", "2500", "--steps-scaler", "0.5"},
        {"--steps-scaler", "0.5", "--iter", "2500"},
        {"--iter=2500", "--steps-scaler=0.5"},
        {"-i2500", "--steps-scaler", "0.5"},
        {"--headless", "--iter", "2500", "--steps-scaler", "0.5"},
        {"--resume", "missing.resume", "-i", "2500", "--steps-scaler", "2"},
        {"-v", "missing.ply", "--iter", "2500", "--steps-scaler", "0.5"},
        {"--render-camera-path", "missing.json", "--iter", "2500", "--steps-scaler", "0.5"},
        {"--import-cameras", "missing", "--iter", "2500", "--steps-scaler", "0.5"},
    };
    for (const auto& values : cases) {
        SCOPED_TRACE(nlohmann::json(values).dump());
        std::vector<const char*> argv{"LichtFeld-Studio"};
        for (const auto& value : values)
            argv.push_back(value.c_str());
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(argv.size()), argv.data());
        ASSERT_FALSE(parsed);
        EXPECT_EQ(parsed.error(), "--iter and --steps-scaler are mutually exclusive: --iter sets the iteration count exactly, --steps-scaler rescales the default schedule");
    }
}

// Catches --iter failing to rescale the timetable.
TEST(ArgumentParserTest, IterationsAloneRescalesTimetable) {
    const char* argv[]{"LichtFeld-Studio", "--iter", "7000"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    const auto& opt = (*parsed)->optimization;
    const std::vector<size_t> expected_steps{1'633, 7'000};
    EXPECT_EQ(opt.iterations, 7'000u);
    EXPECT_FLOAT_EQ(opt.steps_scaler, 7'000.f / 30'000.f);
    EXPECT_FLOAT_EQ(opt.image_count_scaler, 1.f);
    EXPECT_EQ(opt.stop_refine, 6'650u);
    EXPECT_EQ(opt.refine_every, 38u);
    EXPECT_EQ(opt.sh_degree_interval, 1u); // MRNF raises the SH degree every step.
    EXPECT_EQ(opt.eval_steps, expected_steps);
    EXPECT_EQ(opt.save_steps, expected_steps);
}

// Catches step scaling applied after explicit CLI step values.
TEST(ArgumentParserTest, ScalingPrecedesAbsoluteStepOverrides) {
    const char* argv[]{"LichtFeld-Studio", "--steps-scaler", "0.5", "--sh-degree-interval", "1000",
                       "--morton-reorder-interval", "3000", "--eval", "--eval-steps", "1000"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    const auto& opt = (*parsed)->optimization;
    EXPECT_EQ(opt.sh_degree_interval, 1000u);
    EXPECT_EQ(opt.morton_reorder_interval, 3000u);
    EXPECT_EQ(opt.eval_steps, std::vector<size_t>{1000});
    EXPECT_EQ(opt.iterations, 15000u);
    EXPECT_EQ(opt.stop_refine, 14250u);
    EXPECT_EQ(opt.refine_every, 82u);
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("morton_reorder_interval"));
    lfs::core::param::TrainingParameters restored;
    apply_explicit_training_overrides(restored, (*parsed)->overrides);
    EXPECT_EQ(restored.optimization.morton_reorder_interval, 3000u);
    EXPECT_EQ(restored.optimization.eval_steps, std::vector<size_t>{1000});
}

// Catches a config steps_scaler taking precedence over an explicit --iter instead of being replaced.
TEST(ArgumentParserTest, ExplicitIterationsReplaceConfigScaling) {
    const auto path = std::filesystem::path(make_test_path("lfs_arg_parser_step_scaling")) / "config.json";
    auto json = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
    json["steps_scaler"] = 0.5f;
    std::ofstream(path) << json.dump();
    const auto path_text = path.string();
    const char* argv[]{"LichtFeld-Studio", "--config", path_text.c_str(), "--iter", "2500"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    std::filesystem::remove(path);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_EQ((*parsed)->optimization.iterations, 2500u);
    EXPECT_EQ((*parsed)->optimization.stop_refine, 2375u);
    EXPECT_FLOAT_EQ((*parsed)->optimization.steps_scaler, 2500.f / 30'000.f);
}

// Catches --iter overriding a config that explicitly disables step scaling.
TEST(ArgumentParserTest, ExplicitIterationsRespectDisabledConfigScaling) {
    const auto path = std::filesystem::path(make_test_path("lfs_arg_parser_disabled_step_scaling")) / "config.json";
    const auto path_text = path.string();
    const char* argv[]{"LichtFeld-Studio", "--config", path_text.c_str(), "--iter", "2500"};

    for (const float disabled_scaler : {0.f, -1.f}) {
        SCOPED_TRACE(disabled_scaler);
        auto json = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
        json["steps_scaler"] = disabled_scaler;
        std::ofstream(path) << json.dump();

        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->optimization.iterations, 2500u);
        EXPECT_EQ((*parsed)->optimization.stop_refine, 28'500u);
        EXPECT_EQ((*parsed)->optimization.refine_every, 163u);
        EXPECT_FLOAT_EQ((*parsed)->optimization.steps_scaler, disabled_scaler);
    }
    std::filesystem::remove(path);
}

// Catches --iter retaining the image-count share from a previously auto-scaled config.
TEST(ArgumentParserTest, ExplicitIterationsResetConfigImageCountScaling) {
    const auto path = std::filesystem::path(make_test_path("lfs_arg_parser_image_count_scaling")) / "config.json";
    auto json = lfs::core::param::OptimizationParameters::mrnf_defaults().to_json();
    json["steps_scaler"] = 2.f;
    json["image_count_scaler"] = 2.f;
    json["image_count_scaler_total"] = 2.f;
    std::ofstream(path) << json.dump();
    const auto path_text = path.string();
    const char* argv[]{"LichtFeld-Studio", "--config", path_text.c_str(), "--iter", "2500"};

    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    std::filesystem::remove(path);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_EQ((*parsed)->optimization.iterations, 2500u);
    EXPECT_EQ((*parsed)->optimization.stop_refine, 2375u);
    EXPECT_FLOAT_EQ((*parsed)->optimization.steps_scaler, 2500.f / 30'000.f);
    EXPECT_FLOAT_EQ((*parsed)->optimization.image_count_scaler, 1.f);
}

// Catches help text that hides the --iter scaling behavior or --steps-scaler conflict.
TEST(ArgumentParserTest, StepScalingHelpDescribesIterationScalingAndMutualExclusion) {
    EXPECT_NE(lfs::io::args::optimization_cli_help("--iter").find("proportionally rescales the training timetable"), std::string::npos);
    EXPECT_NE(lfs::io::args::optimization_cli_help("--iter").find("; cannot be combined with --steps-scaler"), std::string::npos);
    EXPECT_NE(lfs::io::args::optimization_cli_help("--steps-scaler").find("; cannot be combined with --iter"), std::string::npos);
}

// Catches a joined short value such as -i2500 being parsed but then ignored.
TEST(ArgumentParserTest, JoinedShortIterationValueIsUsed) {
    const char* argv[]{"LichtFeld-Studio", "-i2500"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_EQ((*parsed)->optimization.iterations, 2500u);
    EXPECT_TRUE((*parsed)->cli_iterations_set);
}

// Catches calibration correction losing its default, its off switch for training and eval, or the recorded
// override that makes the switch win over a resumed run's own setting.
TEST(ArgumentParserTest, CalibrationCorrectionIsOnByDefaultAndTurnsOff) {
    using lfs::core::param::OptimizationParameters;
    for (const auto& defaults : {OptimizationParameters{}, OptimizationParameters::mrnf_defaults(),
                                 OptimizationParameters::mcmc_defaults(), OptimizationParameters::igs_plus_defaults()})
        EXPECT_TRUE(defaults.calibration_correction);
    OptimizationParameters defaults;
    EXPECT_EQ(lfs::core::param::SchedulePolicy(defaults).calibration_correction_start, 1000);
    defaults.steps_scaler = .7506f;
    EXPECT_EQ(lfs::core::param::SchedulePolicy(defaults).calibration_correction_start, 751);
    // Zero or below means no step scaling, and the correction never starts on the untrained scene.
    for (const float unscaled : {0.f, -1.f}) {
        defaults.steps_scaler = unscaled;
        EXPECT_EQ(lfs::core::param::SchedulePolicy(defaults).calibration_correction_start, 1000) << unscaled;
    }
    defaults.steps_scaler = 1e-4f;
    EXPECT_EQ(lfs::core::param::SchedulePolicy(defaults).calibration_correction_start, 1);

    const auto data = make_test_path("calibration_args");
    const char* plain[]{"trainer", "--headless", "-d", data.c_str(), "-o", data.c_str()};
    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(plain)), plain);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.calibration_correction);
    EXPECT_FALSE((*parsed)->overrides.has_optimization_key("calibration_correction"));

    const char* off[]{"trainer", "--headless", "-d", data.c_str(), "-o", data.c_str(), "--no-calibration-correction"};
    parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(off)), off);
    ASSERT_TRUE(parsed) << parsed.error();
    const auto& opt = (*parsed)->optimization;
    EXPECT_FALSE(opt.calibration_correction);
    EXPECT_FALSE(OptimizationParameters::from_json(opt.to_json()).calibration_correction);
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("calibration_correction"));

    const char* removed[]{"trainer", "--headless", "-d", data.c_str(), "-o", data.c_str(), "--calibration-correction"};
    EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(removed)), removed));

    const auto project = std::filesystem::path(data) / "session.licht";
    std::ofstream(project).put('\n');
    const auto project_text = project.string();
    const auto output_text = (std::filesystem::path(data) / "eval").string();
    const char* eval[]{"LichtFeld-Studio", "eval", project_text.c_str(), "-o", output_text.c_str(),
                       "--no-calibration-correction"};
    const auto evaluated = lfs::io::args::parse_args(static_cast<int>(std::size(eval)), eval);
    ASSERT_TRUE(evaluated) << evaluated.error();
    const auto* mode = std::get_if<lfs::io::args::TrainingMode>(&*evaluated);
    ASSERT_NE(mode, nullptr);
    EXPECT_FALSE(mode->params->optimization.calibration_correction);
    EXPECT_TRUE(mode->params->overrides.has_optimization_key("calibration_correction"));
}

TEST(ArgumentParserTest, SessionColorsIsOffByDefaultAndTurnsOn) {
    const auto data = make_test_path("session_colors_args");
    const char* plain[]{"trainer", "--headless", "-d", data.c_str(), "-o", data.c_str()};
    auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(plain)), plain);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_FALSE((*parsed)->optimization.session_colors);
    EXPECT_FALSE((*parsed)->overrides.has_optimization_key("session_colors"));

    const char* on[]{"trainer", "--headless", "-d", data.c_str(), "-o", data.c_str(), "--session-colors"};
    parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(on)), on);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_TRUE((*parsed)->optimization.session_colors);
    EXPECT_TRUE((*parsed)->overrides.has_optimization_key("session_colors"));
}

TEST(ArgumentParserTest, SlamCapturesUseDataPathAndStartFlagWithoutStealingDatasets) {
    // 1. Direct capture files (.insv, .osv, .mp4, .mcap) work with -d alone and honor --start.
    for (const char* name : {"clip.insv", "clip.osv", "clip.mp4", "scan.mcap"}) {
        const auto file = (std::filesystem::path(make_test_path("slam_file_case")) / name).string();
        const char* argv_load[]{"LichtFeld-Studio", "-d", file.c_str()};
        auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv_load)), argv_load);
        ASSERT_TRUE(parsed) << name << ": " << parsed.error();
        ASSERT_TRUE((*parsed)->slam_capture_path.has_value()) << name;
        EXPECT_TRUE((*parsed)->dataset.data_path.empty()) << name;
        EXPECT_FALSE((*parsed)->optimization.auto_train) << name;

        const char* argv_start[]{"LichtFeld-Studio", "-d", file.c_str(), "--start"};
        auto started = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv_start)), argv_start);
        ASSERT_TRUE(started) << name << ": " << started.error();
        ASSERT_TRUE((*started)->slam_capture_path.has_value()) << name;
        EXPECT_TRUE((*started)->optimization.auto_train) << name;
    }

    // 2. Tersus MCAP folder with optional -o and --headless.
    const auto tersus_dir = std::filesystem::path(make_test_path("slam_tersus_dir"));
    std::filesystem::create_directories(tersus_dir / "data");
    std::ofstream(tersus_dir / "data" / "capture.mcap").put('\0');
    const auto tersus_out = std::filesystem::path(make_test_path("slam_tersus_out"));
    const auto tersus_str = tersus_dir.string();
    const auto tersus_out_str = tersus_out.string();
    const char* tersus_argv[]{"LichtFeld-Studio", "--headless", "-d", tersus_str.c_str(), "-o", tersus_out_str.c_str()};
    auto tersus_parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(tersus_argv)), tersus_argv);
    ASSERT_TRUE(tersus_parsed) << tersus_parsed.error();
    ASSERT_TRUE((*tersus_parsed)->slam_capture_path.has_value());
    EXPECT_EQ(*(*tersus_parsed)->slam_capture_path, std::filesystem::absolute(tersus_dir));
    EXPECT_EQ((*tersus_parsed)->dataset.output_path, tersus_out);

    // 3. Video folder resolves to the primary .insv/.osv/.mp4 file.
    const auto video_dir = std::filesystem::path(make_test_path("slam_video_dir"));
    std::filesystem::create_directories(video_dir);
    std::ofstream(video_dir / "VID_001.insv").put('\0');
    const auto video_dir_str = video_dir.string();
    const char* vdir_argv[]{"LichtFeld-Studio", "-d", video_dir_str.c_str()};
    auto vdir_parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(vdir_argv)), vdir_argv);
    ASSERT_TRUE(vdir_parsed) << vdir_parsed.error();
    ASSERT_TRUE((*vdir_parsed)->slam_capture_path.has_value());
    EXPECT_EQ((*vdir_parsed)->slam_capture_path->filename(), "VID_001.insv");

    // 4. Raw image sequence folder (no COLMAP/transforms) resolves as SLAM capture.
    const auto seq_dir = std::filesystem::path(make_test_path("slam_seq_dir"));
    std::filesystem::create_directories(seq_dir);
    std::ofstream(seq_dir / "0001.jpg").put('\0');
    std::ofstream(seq_dir / "0002.jpg").put('\0');
    const auto seq_str = seq_dir.string();
    const char* seq_argv[]{"LichtFeld-Studio", "-d", seq_str.c_str()};
    auto seq_parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(seq_argv)), seq_argv);
    ASSERT_TRUE(seq_parsed) << seq_parsed.error();
    ASSERT_TRUE((*seq_parsed)->slam_capture_path.has_value());
    EXPECT_EQ(*(*seq_parsed)->slam_capture_path, std::filesystem::absolute(seq_dir));

    // 5. COLMAP and Blender training datasets are NEVER hijacked as SLAM captures, and --start maps to auto_train.
    const auto colmap_dir = std::filesystem::path(make_test_path("slam_not_colmap"));
    std::filesystem::create_directories(colmap_dir / "sparse" / "0");
    std::filesystem::create_directories(colmap_dir / "images");
    std::ofstream(colmap_dir / "sparse" / "0" / "cameras.bin").put('\0');
    std::ofstream(colmap_dir / "images" / "0001.jpg").put('\0');
    std::ofstream(colmap_dir / "images" / "0002.jpg").put('\0');
    const auto colmap_str = colmap_dir.string();
    const auto colmap_out_str = make_test_path("slam_not_colmap_out");
    const char* colmap_argv[]{"LichtFeld-Studio", "-d", colmap_str.c_str(), "-o", colmap_out_str.c_str(), "--start"};
    auto colmap_parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(colmap_argv)), colmap_argv);
    ASSERT_TRUE(colmap_parsed) << colmap_parsed.error();
    EXPECT_FALSE((*colmap_parsed)->slam_capture_path.has_value());
    EXPECT_EQ((*colmap_parsed)->dataset.data_path, std::filesystem::absolute(colmap_dir));
    EXPECT_TRUE((*colmap_parsed)->optimization.auto_train);

    const auto blender_dir = std::filesystem::path(make_test_path("slam_not_blender"));
    std::filesystem::create_directories(blender_dir);
    std::ofstream(blender_dir / "transforms.json").put('{');
    std::ofstream(blender_dir / "0001.png").put('\0');
    std::ofstream(blender_dir / "0002.png").put('\0');
    const auto blender_str = blender_dir.string();
    const auto blender_out_str = make_test_path("slam_not_blender_out");
    const char* blender_argv[]{"LichtFeld-Studio", "-d", blender_str.c_str(), "-o", blender_out_str.c_str()};
    auto blender_parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(blender_argv)), blender_argv);
    ASSERT_TRUE(blender_parsed) << blender_parsed.error();
    EXPECT_FALSE((*blender_parsed)->slam_capture_path.has_value());
    EXPECT_EQ((*blender_parsed)->dataset.data_path, std::filesystem::absolute(blender_dir));
}

TEST(ArgumentParserTest, MultiVideoFoldersWorkWithDataPathHeadlessAndGui) {
    namespace fs = std::filesystem;

    // 1. Flat 5-video directory (GUI without -o AND headless with -o).
    const auto flat_dir = fs::path(make_test_path("slam_multi_flat_dir"));
    fs::remove_all(flat_dir);
    fs::create_directories(flat_dir);
    for (int i = 0; i < 5; ++i)
        std::ofstream(flat_dir / ("clip_" + std::to_string(i) + ".mp4")).put('\0');
    const auto flat_str = flat_dir.string();
    const auto flat_out = make_test_path("slam_multi_flat_out");
    {
        const char* argv[]{"LichtFeld-Studio", "-d", flat_str.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        ASSERT_TRUE((*parsed)->slam_capture_path.has_value());
        EXPECT_EQ(*(*parsed)->slam_capture_path, fs::absolute(flat_dir));
        EXPECT_TRUE((*parsed)->dataset.data_path.empty());
    }
    {
        const char* argv[]{"LichtFeld-Studio", "--headless", "-d", flat_str.c_str(), "-o", flat_out.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        ASSERT_TRUE((*parsed)->slam_capture_path.has_value());
        EXPECT_EQ(*(*parsed)->slam_capture_path, fs::absolute(flat_dir));
        EXPECT_EQ((*parsed)->dataset.output_path, fs::path(flat_out));
    }

    // 2. Wrapper folder (cave/videos/video_0..4/*.MP4) resolves to the wrapper folder.
    const auto cave_dir = fs::path(make_test_path("slam_multi_cave_dir"));
    fs::remove_all(cave_dir);
    for (int i = 0; i < 5; ++i) {
        const auto sub = cave_dir / "videos" / ("video_" + std::to_string(i));
        fs::create_directories(sub);
        std::ofstream(sub / ("DJI_" + std::to_string(i) + ".MP4")).put('\0');
    }
    const auto cave_str = cave_dir.string();
    {
        const char* argv[]{"LichtFeld-Studio", "-d", cave_str.c_str(), "--start"};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        ASSERT_TRUE((*parsed)->slam_capture_path.has_value());
        EXPECT_EQ(*(*parsed)->slam_capture_path, fs::absolute(cave_dir));
        EXPECT_TRUE((*parsed)->optimization.auto_train);
    }

    // 3. COLMAP dataset containing video files is NOT hijacked as a multi-video SLAM capture.
    const auto colmap_vid = fs::path(make_test_path("slam_multi_not_colmap"));
    fs::remove_all(colmap_vid);
    fs::create_directories(colmap_vid / "sparse" / "0");
    std::ofstream(colmap_vid / "sparse" / "0" / "cameras.bin").put('\0');
    std::ofstream(colmap_vid / "a.mp4").put('\0');
    std::ofstream(colmap_vid / "b.mp4").put('\0');
    const auto colmap_vid_str = colmap_vid.string();
    const auto colmap_vid_out = make_test_path("slam_multi_not_colmap_out");
    {
        const char* argv[]{"LichtFeld-Studio", "-d", colmap_vid_str.c_str(), "-o", colmap_vid_out.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_FALSE((*parsed)->slam_capture_path.has_value());
        EXPECT_EQ((*parsed)->dataset.data_path, fs::absolute(colmap_vid));
    }

    fs::remove_all(flat_dir);
    fs::remove_all(cave_dir);
    fs::remove_all(colmap_vid);
}

TEST(ArgumentParserTest, SlamFlagRunsHeadlessColmapOnlyModeAndRejectsInvalidCombinations) {
    namespace fs = std::filesystem;

    const auto capture_dir = fs::path(make_test_path("slam_only_capture"));
    fs::remove_all(capture_dir);
    fs::create_directories(capture_dir / "data");
    std::ofstream(capture_dir / "data" / "capture.mcap").put('\0');
    const auto out_dir = fs::path(make_test_path("slam_only_out"));
    const auto cap_str = capture_dir.string();
    const auto out_str = out_dir.string();

    // 1. --slam without --headless sets slam_only + headless + slam_capture_path + output_path.
    {
        const char* argv[]{"LichtFeld-Studio", "--slam", "-d", cap_str.c_str(), "-o", out_str.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_TRUE((*parsed)->slam_only);
        EXPECT_TRUE((*parsed)->optimization.headless);
        ASSERT_TRUE((*parsed)->slam_capture_path.has_value());
        EXPECT_EQ(*(*parsed)->slam_capture_path, fs::absolute(capture_dir));
        EXPECT_EQ((*parsed)->dataset.output_path, out_dir);
        EXPECT_TRUE((*parsed)->dataset.output_path_explicit);
        EXPECT_TRUE((*parsed)->dataset.data_path.empty());
    }

    // 2. --slam combined with --headless works identically.
    {
        const char* argv[]{"LichtFeld-Studio", "--slam", "--headless", "-d", cap_str.c_str(), "-o", out_str.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_TRUE((*parsed)->slam_only);
        EXPECT_TRUE((*parsed)->optimization.headless);
        ASSERT_TRUE((*parsed)->slam_capture_path.has_value());
    }

    // 3. --slam works with direct video files (.mp4 / .insv) and image sequences.
    {
        const auto clip = (fs::path(make_test_path("slam_only_clip")) / "walk.insv").string();
        const char* argv[]{"LichtFeld-Studio", "--slam", "-d", clip.c_str(), "-o", out_str.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_TRUE((*parsed)->slam_only);
        ASSERT_TRUE((*parsed)->slam_capture_path.has_value());
        EXPECT_EQ((*parsed)->slam_capture_path->filename(), "walk.insv");
    }

    // 4. --slam rejects missing --data-path or missing --output-path.
    {
        const char* missing_out[]{"LichtFeld-Studio", "--slam", "-d", cap_str.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(missing_out)), missing_out);
        EXPECT_FALSE(parsed);
    }
    {
        const char* missing_in[]{"LichtFeld-Studio", "--slam", "-o", out_str.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(missing_in)), missing_in);
        EXPECT_FALSE(parsed);
    }

    // 5. --slam rejects non-SLAM datasets (e.g. existing COLMAP dataset) instead of silently training 3DGS.
    const auto colmap_dir = fs::path(make_test_path("slam_only_not_colmap"));
    fs::remove_all(colmap_dir);
    fs::create_directories(colmap_dir / "sparse" / "0");
    std::ofstream(colmap_dir / "sparse" / "0" / "cameras.bin").put('\0');
    const auto colmap_str = colmap_dir.string();
    {
        const char* argv[]{"LichtFeld-Studio", "--slam", "-d", colmap_str.c_str(), "-o", out_str.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        EXPECT_FALSE(parsed);
    }

    // 6. --slam rejects incompatible flags (--mcp-port, --tcp-connection, --temporal).
    {
        const char* mcp_argv[]{"LichtFeld-Studio", "--slam", "-d", cap_str.c_str(), "-o", out_str.c_str(), "--mcp-port", "45678"};
        EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(mcp_argv)), mcp_argv));

        const char* tcp_argv[]{"LichtFeld-Studio", "--slam", "-d", cap_str.c_str(), "-o", out_str.c_str(), "--tcp-connection"};
        EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(tcp_argv)), tcp_argv));

        const char* temp_argv[]{"LichtFeld-Studio", "--slam", "-d", cap_str.c_str(), "-o", out_str.c_str(), "--temporal"};
        EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(temp_argv)), temp_argv));
    }

    // 7. --slam-packed-fisheye, --slam-reverse-packed-lenses, and --slam-equirectangular parsing & validation.
    {
        const std::string clip = (capture_dir / "packed_360.mp4").string();
        std::ofstream(clip) << "stub";

        const char* sbs_argv[]{"LichtFeld-Studio", "--slam", "-d", clip.c_str(), "-o", out_str.c_str(),
                               "--slam-packed-fisheye", "side-by-side", "--slam-reverse-packed-lenses"};
        const auto sbs = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(sbs_argv)), sbs_argv);
        ASSERT_TRUE(sbs.has_value()) << sbs.error();
        EXPECT_EQ((*sbs)->slam_packed_fisheye, "side_by_side");
        EXPECT_TRUE((*sbs)->slam_reverse_packed_lenses);
        EXPECT_FALSE((*sbs)->slam_equirectangular);

        const char* tb_argv[]{"LichtFeld-Studio", "--slam", "-d", clip.c_str(), "-o", out_str.c_str(),
                              "--slam-packed-fisheye", "top_bottom"};
        const auto tb = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(tb_argv)), tb_argv);
        ASSERT_TRUE(tb.has_value()) << tb.error();
        EXPECT_EQ((*tb)->slam_packed_fisheye, "top_bottom");
        EXPECT_FALSE((*tb)->slam_reverse_packed_lenses);

        const char* eq_argv[]{"LichtFeld-Studio", "--slam", "-d", clip.c_str(), "-o", out_str.c_str(),
                              "--slam-equirectangular"};
        const auto eq = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(eq_argv)), eq_argv);
        ASSERT_TRUE(eq.has_value()) << eq.error();
        EXPECT_TRUE((*eq)->slam_equirectangular);
        EXPECT_TRUE((*eq)->slam_packed_fisheye.empty());

        EXPECT_TRUE((*eq)->slam_color.empty());
        const char* color_argv[]{"LichtFeld-Studio", "--slam", "-d", clip.c_str(), "-o", out_str.c_str(),
                                 "--slam-color", "Looks/My Look.cube"};
        const auto color = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(color_argv)), color_argv);
        ASSERT_TRUE(color.has_value()) << color.error();
        EXPECT_EQ((*color)->slam_color, "Looks/My Look.cube");
        const char* no_color[]{"LichtFeld-Studio", "--slam", "-d", clip.c_str(), "-o", out_str.c_str(),
                               "--slam-color", ""};
        EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(no_color)), no_color));

        const char* bad_layout[]{"LichtFeld-Studio", "--slam", "-d", clip.c_str(), "-o", out_str.c_str(),
                                 "--slam-packed-fisheye", "diagonal"};
        EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(bad_layout)), bad_layout));

        const char* both_argv[]{"LichtFeld-Studio", "--slam", "-d", clip.c_str(), "-o", out_str.c_str(),
                                "--slam-packed-fisheye", "side-by-side", "--slam-equirectangular"};
        EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(both_argv)), both_argv));

        const char* rev_only[]{"LichtFeld-Studio", "--slam", "-d", clip.c_str(), "-o", out_str.c_str(),
                               "--slam-reverse-packed-lenses"};
        EXPECT_FALSE(lfs::io::args::parse_args_and_params(static_cast<int>(std::size(rev_only)), rev_only));
    }

    fs::remove_all(capture_dir);
    fs::remove_all(out_dir);
    fs::remove_all(colmap_dir);
}

TEST(SlamCliProgressTest, ComputesMonotonicPhaseProgressAndFormatsStages) {
    lfs::app::SlamCliProgressSample snap;

    snap.phase = lfs::app::SlamCliPhase::Opening;
    snap.startup_progress = 0.5;
    float p = lfs::app::computeSlamCliProgress(snap, 0.0f, true);
    EXPECT_NEAR(p, 0.025f, 1e-4f);
    EXPECT_EQ(lfs::app::formatSlamCliStage(snap), "Opening capture...");

    snap.state = "Self-calibrating";
    EXPECT_EQ(lfs::app::formatSlamCliStage(snap), "Calibrating...");

    snap.phase = lfs::app::SlamCliPhase::Tracking;
    snap.state = "Tracking";
    snap.duration = 100.0;
    snap.timestamp = 50.0;
    snap.tracked_frames = 1500;
    snap.keyframes = 210;
    snap.map_points = 85200;
    p = lfs::app::computeSlamCliProgress(snap, p, true);
    EXPECT_NEAR(p, 0.475f, 1e-4f);
    EXPECT_EQ(lfs::app::formatSlamCliStage(snap), "Tracking | 1.5kf 210kf 85.2k pts");

    // Monotonicity: timestamp jitter backwards never decreases progress.
    snap.timestamp = 30.0;
    const float p_jitter = lfs::app::computeSlamCliProgress(snap, p, true);
    EXPECT_FLOAT_EQ(p_jitter, p);

    // Captures without duration still advance smoothly with frame count.
    lfs::app::SlamCliProgressSample no_dur;
    no_dur.phase = lfs::app::SlamCliPhase::Tracking;
    no_dur.frames = 250;
    const float p_nodur = lfs::app::computeSlamCliProgress(no_dur, 0.05f, false);
    EXPECT_GT(p_nodur, 0.40f);
    EXPECT_LT(p_nodur, 0.85f);

    snap.phase = lfs::app::SlamCliPhase::LoopClosure;
    snap.loop_closures = 7;
    p = lfs::app::computeSlamCliProgress(snap, p, true);
    EXPECT_NEAR(p, 0.91f, 1e-4f);
    EXPECT_EQ(lfs::app::formatSlamCliStage(snap), "Loop closure | 210kf 7 loops");

    snap.phase = lfs::app::SlamCliPhase::Refining;
    snap.depth_views = 20;
    snap.depth_total = 40;
    p = lfs::app::computeSlamCliProgress(snap, p, true);
    EXPECT_NEAR(p, 0.945f, 1e-4f);
    EXPECT_EQ(lfs::app::formatSlamCliStage(snap), "Refining | 20/40 depth");

    snap.phase = lfs::app::SlamCliPhase::Colorizing;
    snap.depth_point_count = 1'470'000;
    p = lfs::app::computeSlamCliProgress(snap, p, true);
    EXPECT_NEAR(p, 0.97f, 1e-4f);
    EXPECT_EQ(lfs::app::formatSlamCliStage(snap), "Colorizing | 1.47M pts");

    snap.phase = lfs::app::SlamCliPhase::Finished;
    EXPECT_NEAR(lfs::app::computeSlamCliProgress(snap, p, true), 0.98f, 1e-4f);
    EXPECT_FLOAT_EQ(lfs::app::computeSlamCliProgress(snap, p, false), 1.0f);
}

TEST(ArgumentParserTest, DataloaderSeedParsedValidatedAndSerialized) {
    {
        const char* argv[]{"LichtFeld-Studio"};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->dataset.dataloader_seed, 42);
        EXPECT_FALSE((*parsed)->overrides.has_dataset_key("dataloader_seed"));
    }

    {
        const char* argv[]{"LichtFeld-Studio", "--seed", "0"};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->dataset.dataloader_seed, 0);
        EXPECT_TRUE((*parsed)->overrides.has_dataset_key("dataloader_seed"));
    }

    {
        const char* argv[]{"LichtFeld-Studio", "--seed", "1337"};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->dataset.dataloader_seed, 1337);
        EXPECT_TRUE((*parsed)->overrides.has_dataset_key("dataloader_seed"));
    }

    {
        const char* argv[]{"LichtFeld-Studio", "--seed", "-5"};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        EXPECT_FALSE(parsed);
    }

    // DatasetConfig JSON round-trip and legacy default fallback.
    lfs::core::param::DatasetConfig cfg;
    cfg.dataloader_seed = 777;
    auto json = cfg.to_json();
    EXPECT_EQ(json.at("dataloader_seed").get<int>(), 777);
    EXPECT_EQ(lfs::core::param::DatasetConfig::from_json(json).dataloader_seed, 777);
    json.erase("dataloader_seed");
    EXPECT_EQ(lfs::core::param::DatasetConfig::from_json(json).dataloader_seed, 42);
}

TEST(ArgumentParserTest, SlamCalibrationFlagValidatesJsonAndRequiresSlamCapture) {
    const auto dir = std::filesystem::path(make_test_path("lfs_arg_parser_slam_calib"));
    const auto video_path = dir / "clip.mp4";
    const auto out_dir = dir / "out";
    const auto rig_json = dir / "rig.json";
    const auto bad_json = dir / "transforms.json";
    const auto missing_json = dir / "missing.json";
    const auto non_slam_dir = dir / "non_slam_dataset";
    std::filesystem::create_directories(non_slam_dir);
    std::ofstream(video_path).put('\n');
    std::ofstream(rig_json) << R"({
        "cameras": [
            {"name":"c0","model":"PINHOLE","width":640,"height":480,"fx":400,"fy":400,"cx":320,"cy":240,"R_sr":[[1,0,0],[0,1,0],[0,0,1]],"t_sr":[0,0,0]},
            {"name":"c1","model":"PINHOLE","width":640,"height":480,"fx":400,"fy":400,"cx":320,"cy":240,"R_sr":[[1,0,0],[0,1,0],[0,0,1]],"t_sr":[0.5,0,0]}
        ]
    })";
    std::ofstream(bad_json) << R"({"frames":[]})";
    std::filesystem::remove(missing_json);

    const std::string video_s = video_path.string();
    const std::string out_s = out_dir.string();
    const std::string rig_s = rig_json.string();
    const std::string bad_s = bad_json.string();
    const std::string missing_s = missing_json.string();
    const std::string non_slam_s = non_slam_dir.string();

    // 1. Accepts valid rig JSON in --slam mode and stores absolute path.
    {
        const char* argv[] = {"LichtFeld-Studio", "--slam", "-d", video_s.c_str(),
                              "-o", out_s.c_str(), "--slam-calibration", rig_s.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_TRUE((*parsed)->slam_only);
        EXPECT_EQ((*parsed)->slam_calibration, std::filesystem::absolute(rig_json).lexically_normal());
    }

    // 2. Rejects missing JSON file.
    {
        const char* argv[] = {"LichtFeld-Studio", "--slam", "-d", video_s.c_str(),
                              "-o", out_s.c_str(), "--slam-calibration", missing_s.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed);
        EXPECT_NE(parsed.error().find("--slam-calibration"), std::string::npos) << parsed.error();
    }

    // 3. Rejects non-calibration JSON (transforms.json).
    {
        const char* argv[] = {"LichtFeld-Studio", "--slam", "-d", video_s.c_str(),
                              "-o", out_s.c_str(), "--slam-calibration", bad_s.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed);
        EXPECT_NE(parsed.error().find("--slam-calibration"), std::string::npos) << parsed.error();
    }

    // 4. Rejects --slam-calibration when -d is not a SLAM capture.
    {
        const char* argv[] = {"LichtFeld-Studio", "-d", non_slam_s.c_str(),
                              "-o", out_s.c_str(), "--slam-calibration", rig_s.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed);
        EXPECT_NE(parsed.error().find("SLAM capture"), std::string::npos) << parsed.error();
    }

    // 5. Stores path in GUI mode when -d is a SLAM capture.
    {
        const char* argv[] = {"LichtFeld-Studio", "-d", video_s.c_str(),
                              "--slam-calibration", rig_s.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_FALSE((*parsed)->slam_only);
        EXPECT_EQ((*parsed)->slam_calibration, std::filesystem::absolute(rig_json).lexically_normal());
    }

    // 6. Accepts single-camera calibration JSON using "model" alias.
    const auto single_model_json = dir / "single_model.json";
    std::ofstream(single_model_json) << R"({
        "model": "OPENCV", "width": 1280, "height": 720,
        "fx": 800, "fy": 800, "cx": 640, "cy": 360, "k1": -0.1, "k2": 0.02
    })";
    const std::string single_model_s = single_model_json.string();
    {
        const char* argv[] = {"LichtFeld-Studio", "--slam", "-d", video_s.c_str(),
                              "-o", out_s.c_str(), "--slam-calibration", single_model_s.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->slam_calibration, std::filesystem::absolute(single_model_json).lexically_normal());
    }

    // 7. Rejects --slam-calibration in viewer (-v) mode.
    const auto dummy_ply = dir / "scene.ply";
    std::ofstream(dummy_ply) << "ply\n";
    const std::string dummy_ply_s = dummy_ply.string();
    {
        const char* argv[] = {"LichtFeld-Studio", "-v", dummy_ply_s.c_str(),
                              "--slam-calibration", rig_s.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_FALSE(parsed);
        EXPECT_NE(parsed.error().find("SLAM capture"), std::string::npos) << parsed.error();
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
TEST(ArgumentParserTest, RejectsCameraImportCombinedWithResume) {
    const char* argv[] = {"lichtfeld-studio", "--import-cameras", "cameras", "--resume", "checkpoint.resume"};
    const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
    ASSERT_FALSE(parsed);
    EXPECT_EQ(parsed.error(), "--import-cameras cannot be used together with --resume");
}

TEST(ArgumentParserTest, SurfaceDepthAndMetricLidarParamsCliJsonAndResumeOverrides) {
    const auto data_path = make_test_path("lfs_surface_depth_params_data");
    const auto output_path = make_test_path("lfs_surface_depth_params_output");
    {
        const char* argv[] = {
            "LichtFeld-Studio",
            "--headless",
            "--data-path",
            data_path.c_str(),
            "--output-path",
            output_path.c_str(),
            "--surface-depth",
            "--lidar-depth-weight",
            "0.0012",
            "--lidar-depth-late-floor",
            "0.15",
            "--normal-prior-depth-weight",
            "0.0",
        };
        const auto parsed = lfs::io::args::parse_args_and_params(static_cast<int>(std::size(argv)), argv);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        const auto& opt = (*parsed)->optimization;
        EXPECT_TRUE(opt.surface_consistent_depth);
        EXPECT_FLOAT_EQ(opt.lidar_depth_weight, 0.0012f);
        EXPECT_FLOAT_EQ(opt.lidar_depth_late_floor, 0.15f);
        EXPECT_FLOAT_EQ(opt.normal_prior_depth_weight, 0.0f);

        // Resume overrides JSON captures all 4 flags.
        const auto ov = nlohmann::json::parse((*parsed)->overrides.optimization_json);
        EXPECT_TRUE(ov.at("surface_consistent_depth").get<bool>());
        EXPECT_FLOAT_EQ(ov.at("lidar_depth_weight").get<float>(), 0.0012f);
        EXPECT_FLOAT_EQ(ov.at("lidar_depth_late_floor").get<float>(), 0.15f);
        EXPECT_FLOAT_EQ(ov.at("normal_prior_depth_weight").get<float>(), 0.0f);

        // JSON roundtrip preserves values.
        const auto cfg_path = std::filesystem::path(output_path) / "surface_depth_roundtrip.json";
        std::filesystem::create_directories(cfg_path.parent_path());
        std::ofstream(cfg_path) << opt.to_json().dump(2);
        const auto reloaded = lfs::core::param::read_optim_params_from_json(cfg_path);
        ASSERT_TRUE(reloaded.has_value()) << reloaded.error();
        EXPECT_TRUE(reloaded->surface_consistent_depth);
        EXPECT_FLOAT_EQ(reloaded->lidar_depth_weight, 0.0012f);
        EXPECT_FLOAT_EQ(reloaded->lidar_depth_late_floor, 0.15f);
        EXPECT_FLOAT_EQ(reloaded->normal_prior_depth_weight, 0.0f);
    }

    // Profile defaults: SfM leaves surface_consistent_depth off and lidar_depth_weight at 0;
    // LiDAR enables surface_consistent_depth and calibrated metric Huber depth (4e-4, 0.15 floor).
    {
        auto sfm_opt = lfs::core::param::OptimizationParameters::mrnf_defaults();
        EXPECT_FALSE(sfm_opt.surface_consistent_depth);
        EXPECT_FLOAT_EQ(sfm_opt.lidar_depth_weight, 0.0f);
        EXPECT_FLOAT_EQ(sfm_opt.lidar_depth_late_floor, 0.0f);
        EXPECT_FLOAT_EQ(sfm_opt.normal_prior_depth_weight, -1.0f);

        auto lidar_opt = sfm_opt;
        lidar_opt.apply_training_profile(lfs::core::param::kTrainingProfileLidar);
        EXPECT_TRUE(lidar_opt.surface_consistent_depth);
        EXPECT_FLOAT_EQ(lidar_opt.lidar_depth_weight, 4.0e-4f);
        EXPECT_FLOAT_EQ(lidar_opt.lidar_depth_late_floor, 0.15f);
        EXPECT_FLOAT_EQ(lidar_opt.normal_prior_depth_weight, -1.0f);
    }

    // Validation rejects out-of-range values while accepting -1 sentinel on normal_prior_depth_weight.
    {
        auto opt = lfs::core::param::OptimizationParameters::mrnf_defaults();
        opt.normal_prior_depth_weight = -1.0f;
        EXPECT_TRUE(opt.validate().empty());
        opt.normal_prior_depth_weight = -0.5f;
        EXPECT_FALSE(opt.validate().empty());
        opt.normal_prior_depth_weight = 0.0f;
        opt.lidar_depth_late_floor = 1.5f;
        EXPECT_FALSE(opt.validate().empty());
        opt.lidar_depth_late_floor = 0.0f;
        opt.lidar_depth_weight = -1e-4f;
        EXPECT_FALSE(opt.validate().empty());
    }
}

TEST(ArgumentParserTest, PpispAutomaticActivationSentinelSurvivesParsing) {
    const char* argv[] = {
        "lichtfeld-studio", "--ppisp-controller", "--no-exposure-correction",
        "--steps-scaler", "2"};
    const auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    ASSERT_TRUE(parsed) << parsed.error();
    const auto& optimization = (*parsed)->optimization;
    EXPECT_TRUE(optimization.ppisp_use_controller);
    EXPECT_EQ(optimization.ppisp_controller_activation_step, -1);
    EXPECT_EQ(optimization.iterations, 60'000u);
    EXPECT_EQ(lfs::core::param::SchedulePolicy(optimization).ppisp_controller_start,
              50'000);
}

TEST(ArgumentParserTest, PpispExplicitActivationRemainsAbsolute) {
    auto optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
    optimization.use_exposure_correction = false;
    optimization.ppisp_use_controller = true;
    optimization.ppisp_controller_activation_step = 1'234;
    const auto path = std::filesystem::temp_directory_path() /
                      "lfs_ppisp_explicit_activation.json";
    std::ofstream(path) << optimization.to_json().dump();
    const auto path_text = path.string();
    const char* argv[] = {"lichtfeld-studio", "--config", path_text.c_str()};
    const auto parsed = lfs::io::args::parse_args_and_params(
        static_cast<int>(std::size(argv)), argv);
    std::filesystem::remove(path);
    ASSERT_TRUE(parsed) << parsed.error();
    EXPECT_EQ((*parsed)->optimization.ppisp_controller_activation_step, 1'234);
    EXPECT_EQ(lfs::core::param::SchedulePolicy((*parsed)->optimization).ppisp_controller_start,
              1'234);
}

TEST(ArgumentParserTest, CameraMaskSpecParserHandlesWindowsDrivesAndInvalidSpecs) {
    using lfs::core::param::parse_camera_mask_spec;
    {
        const auto s = parse_camera_mask_spec("outline.png");
        ASSERT_TRUE(s.has_value());
        EXPECT_TRUE(s->camera.empty());
        EXPECT_EQ(lfs::core::path_to_utf8(s->file), "outline.png");
    }
    {
        const auto s = parse_camera_mask_spec("cam0:/tmp/cam0_mask.png");
        ASSERT_TRUE(s.has_value());
        EXPECT_EQ(s->camera, "cam0");
        EXPECT_EQ(lfs::core::path_to_utf8(s->file), "/tmp/cam0_mask.png");
    }
    {
        const auto win_bs = parse_camera_mask_spec("C:\\masks\\rim.png");
        ASSERT_TRUE(win_bs.has_value());
        EXPECT_TRUE(win_bs->camera.empty());
        EXPECT_EQ(lfs::core::path_to_utf8(win_bs->file), "C:\\masks\\rim.png");
    }
    {
        const auto win_fs = parse_camera_mask_spec("D:/masks/rim.png");
        ASSERT_TRUE(win_fs.has_value());
        EXPECT_TRUE(win_fs->camera.empty());
        EXPECT_EQ(lfs::core::path_to_utf8(win_fs->file), "D:/masks/rim.png");
    }
    for (const char* bad : {"", ":mask.png", "cam0:", ".:mask.png", "..:mask.png", "a/b:mask.png", "a\\b:mask.png"}) {
        EXPECT_FALSE(parse_camera_mask_spec(bad).has_value()) << bad;
    }
}

TEST(ArgumentParserTest, CameraMaskFlagRepeatableDefaultsOverridesAndJsonRoundTrip) {
    lfs::test::licht::TemporaryDirectory temp("arg-parser-camera-mask");
    const auto data_path = temp.path / "data";
    const auto out_path = temp.path / "out";
    std::filesystem::create_directories(data_path);
    std::filesystem::create_directories(out_path);

    const std::vector<uint8_t> pixels(16 * 16, 255);
    const auto mask_a = temp.path / "cam0_mask.png";
    const auto mask_b = temp.path / "cam1_mask.png";
    const auto mask_g = temp.path / "global_mask.png";
    ASSERT_TRUE(lfs::core::save_png(mask_a, pixels.data(), 16, 16, 1, 8, 0));
    ASSERT_TRUE(lfs::core::save_png(mask_b, pixels.data(), 16, 16, 1, 8, 0));
    ASSERT_TRUE(lfs::core::save_png(mask_g, pixels.data(), 16, 16, 1, 8, 0));

    const std::string data_s = lfs::core::path_to_utf8(data_path);
    const std::string out_s = lfs::core::path_to_utf8(out_path);
    const std::string spec_a = "cam0:" + lfs::core::path_to_utf8(mask_a);
    const std::string spec_b = "cam1:" + lfs::core::path_to_utf8(mask_b);
    const std::string spec_g = lfs::core::path_to_utf8(mask_g);

    // Repeatable --camera-mask auto-enables MaskMode::Ignore when --mask-mode is omitted.
    {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless",
            "-d", data_s.c_str(), "-o", out_s.c_str(),
            "--camera-mask", spec_a.c_str(),
            "--camera-mask", spec_b.c_str(),
            "--camera-mask", spec_g.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv, false, true);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->optimization.mask_mode, lfs::core::param::MaskMode::Ignore);
        ASSERT_EQ((*parsed)->dataset.camera_masks.size(), 3u);
        EXPECT_EQ((*parsed)->dataset.camera_masks[0].camera, "cam0");
        EXPECT_EQ((*parsed)->dataset.camera_masks[0].file, mask_a);
        EXPECT_EQ((*parsed)->dataset.camera_masks[1].camera, "cam1");
        EXPECT_EQ((*parsed)->dataset.camera_masks[1].file, mask_b);
        EXPECT_TRUE((*parsed)->dataset.camera_masks[2].camera.empty());
        EXPECT_EQ((*parsed)->dataset.camera_masks[2].file, mask_g);
        EXPECT_TRUE((*parsed)->overrides.has_dataset_key("camera_masks"));
        EXPECT_FALSE((*parsed)->overrides.has_optimization_key("mask_mode"));

        // JSON round-trip preserves camera_masks, while default DatasetConfig omits the key (v0.5.4 compat).
        const auto default_json = lfs::core::param::DatasetConfig{}.to_json();
        EXPECT_FALSE(default_json.contains("camera_masks"));
        const auto serialized = (*parsed)->dataset.to_json();
        ASSERT_TRUE(serialized.contains("camera_masks"));
        const auto restored = lfs::core::param::DatasetConfig::from_json(serialized);
        EXPECT_EQ(restored.camera_masks, (*parsed)->dataset.camera_masks);
    }

    // Explicit --mask-mode segment is preserved.
    {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless",
            "-d", data_s.c_str(), "-o", out_s.c_str(),
            "--mask-mode", "segment",
            "--camera-mask", spec_a.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv, false, true);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_EQ((*parsed)->optimization.mask_mode, lfs::core::param::MaskMode::Segment);
        ASSERT_EQ((*parsed)->dataset.camera_masks.size(), 1u);
    }

    // Explicit --mask-mode none conflicts with non-empty --camera-mask.
    {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless",
            "-d", data_s.c_str(), "-o", out_s.c_str(),
            "--mask-mode", "none",
            "--camera-mask", spec_a.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv, false, true);
        ASSERT_FALSE(parsed);
        EXPECT_NE(parsed.error().find("--mask-mode none"), std::string::npos);
    }

    // --camera-mask=none clears earlier entries and clears remembered camera_masks on overlay apply.
    {
        const char* argv[] = {
            "LichtFeld-Studio", "--headless",
            "-d", data_s.c_str(), "-o", out_s.c_str(),
            "--camera-mask", spec_a.c_str(),
            "--camera-mask=none"};
        const auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv, false, true);
        ASSERT_TRUE(parsed) << parsed.error();
        EXPECT_TRUE((*parsed)->dataset.camera_masks.empty());
        EXPECT_TRUE((*parsed)->overrides.has_dataset_key("camera_masks"));

        lfs::core::param::TrainingParameters target;
        target.dataset.camera_masks = {{.camera = "cam0", .file = mask_a}};
        apply_explicit_training_overrides(target, (*parsed)->overrides);
        EXPECT_TRUE(target.dataset.camera_masks.empty());
    }

    // Missing file and non-image file are rejected.
    {
        const std::string missing = "cam0:" + lfs::core::path_to_utf8(temp.path / "missing.png");
        const char* argv[] = {
            "LichtFeld-Studio", "--headless",
            "-d", data_s.c_str(), "-o", out_s.c_str(),
            "--camera-mask", missing.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv, false, true);
        ASSERT_FALSE(parsed);
        EXPECT_NE(parsed.error().find("does not exist"), std::string::npos);
    }
    {
        const auto not_img = temp.path / "not_an_image.txt";
        std::ofstream(not_img) << "not an image";
        const std::string spec = "cam0:" + lfs::core::path_to_utf8(not_img);
        const char* argv[] = {
            "LichtFeld-Studio", "--headless",
            "-d", data_s.c_str(), "-o", out_s.c_str(),
            "--camera-mask", spec.c_str()};
        const auto parsed = lfs::io::args::parse_args_and_params(
            static_cast<int>(std::size(argv)), argv, false, true);
        ASSERT_FALSE(parsed);
    }
}
