/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "control/control_boundary.hpp"
#include "core/event_bridge/command_api.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/events.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "cuda_backend_test.hpp"
#include "io/cache_image_loader.hpp"
#include "licht_test_support.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/session_colors.hpp"
#include "training/strategies/istrategy.hpp"
#include "training/trainer.hpp"
#include "training/training_setup.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stop_token>
#include <string>
#include <thread>
#include <typeindex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
    using namespace std::chrono;
    using lfs::core::param::OutputFormat;
    using lfs::core::param::TrainingParameters;
    using lfs::training::format_capture_day;
    using lfs::training::SessionRefit;

    constexpr local_days kFirstDay{year{2018} / January / 1};
    constexpr local_days kSecondDay{year{2018} / January / 2};

    std::string read_bytes(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }

    struct PlyColumns {
        std::vector<std::string> names;
        size_t rows = 0;
        std::string body;
    };

    PlyColumns read_float_ply(const std::filesystem::path& path) {
        const auto bytes = read_bytes(path);
        const auto end = bytes.find("end_header\n");
        if (end == std::string::npos)
            throw std::runtime_error("no PLY header in " + path.string());
        PlyColumns ply;
        std::istringstream header(bytes.substr(0, end));
        for (std::string line; std::getline(header, line);) {
            std::istringstream words(line);
            std::string word, type, name;
            words >> word;
            if (word == "element") {
                words >> type >> ply.rows;
            } else if (word == "property") {
                words >> type >> name;
                if (type != "float")
                    throw std::runtime_error("non-float property " + name);
                ply.names.push_back(name);
            }
        }
        ply.body = bytes.substr(end + std::string("end_header\n").size());
        return ply;
    }

    bool is_color_column(const std::string& name) { return name.starts_with("f_dc_") || name.starts_with("f_rest_"); }

    // Every float of the columns the predicate picks, row after row.
    std::string columns(const PlyColumns& ply, const bool colors) {
        std::string picked;
        const size_t stride = ply.names.size() * sizeof(float);
        for (size_t row = 0; row < ply.rows; ++row)
            for (size_t column = 0; column < ply.names.size(); ++column)
                if (is_color_column(ply.names[column]) == colors)
                    picked.append(ply.body, row * stride + column * sizeof(float), sizeof(float));
        return picked;
    }

    TrainingParameters main_run_parameters() {
        TrainingParameters params;
        params.dataset.data_path = "data";
        params.dataset.output_path = "output";
        params.dataset.test_every = 4;
        params.dataset.timelapse_images = {"0.jpg"};
        params.import_cameras_path = "cameras";
        params.disabled_camera_uids = {3};
        params.init_path = "init.ply";
        params.save_project_path = "keep.licht";
        params.save_project_at_iteration = {10};
        params.export_formats = {OutputFormat::PLY};
        params.python_scripts = {"script.py"};
        params.no_download = true;
        auto& opt = params.optimization;
        opt = lfs::core::param::OptimizationParameters::mrnf_defaults();
        opt.iterations = 30000;
        opt.enable_eval = true;
        opt.eval_flip = true;
        opt.session_colors = true;
        opt.crop_to_cropbox = true;
        opt.noise_infill_mesh = "inside.ply";
        opt.perf_bench = true;
        return params;
    }
} // namespace

TEST(SessionColors, ChildTrainsTheDaysColorsAtTheRunsScheduleAndWritesNothing) {
    const auto main = main_run_parameters();
    const auto child =
        lfs::training::session_child_parameters(main, {.day = kFirstDay, .steps = 1500, .held_out_images = 2}, 4096);
    EXPECT_EQ(child.dataset.capture_day, kFirstDay);
    EXPECT_EQ(child.dataset.data_path, main.dataset.data_path);
    EXPECT_EQ(child.dataset.test_every, main.dataset.test_every);
    EXPECT_TRUE(child.dataset.output_path.empty()) << "Evaluation reports and run files stay unwritten";
    EXPECT_TRUE(child.dataset.timelapse_images.empty());
    EXPECT_EQ(child.import_cameras_path, main.import_cameras_path);
    EXPECT_EQ(child.disabled_camera_uids, main.disabled_camera_uids);
    EXPECT_FALSE(child.init_path);
    EXPECT_TRUE(child.save_project_path.empty());
    EXPECT_TRUE(child.save_project_at_iteration.empty());
    EXPECT_TRUE(child.export_formats.empty());
    EXPECT_TRUE(child.python_scripts.empty());

    const auto& opt = child.optimization;
    const auto scaled = main.optimization.scaled_to_iterations(1500);
    EXPECT_EQ(opt.iterations, 1500u);
    EXPECT_EQ(opt.steps_scaler, scaled.steps_scaler);
    EXPECT_EQ(opt.sh_degree_interval, scaled.sh_degree_interval);
    EXPECT_EQ(opt.shs_lr, lfs::training::kSessionRefitShRate);
    EXPECT_EQ(opt.late_lr_anneal, lfs::training::kSessionRefitLateAnneal);
    EXPECT_TRUE(opt.colors_only);
    EXPECT_FALSE(opt.session_colors);
    EXPECT_FALSE(opt.pose_opt);
    EXPECT_TRUE(opt.enable_eval);
    EXPECT_FALSE(opt.enable_save_eval_images);
    EXPECT_FALSE(opt.eval_flip);
    EXPECT_TRUE(opt.save_steps.empty());
    EXPECT_TRUE(opt.eval_steps.empty());
    EXPECT_FALSE(opt.crop_to_cropbox);
    EXPECT_TRUE(opt.noise_infill_mesh.empty());
    EXPECT_FALSE(opt.perf_bench);
    EXPECT_EQ(opt.max_cap, 4096);
}

TEST(SessionColors, ADayShipsOnlyWhereTheLowerBoundOfItsGainsOverTheMainModelIsAboveZero) {
    using lfs::training::ViewMetrics;
    const std::unordered_map<std::string, float> main{
        {"a.jpg", 20.0f},
        {"b.jpg", 20.0f},
        {"c.jpg", 20.0f},
        {"d.jpg", 20.0f},
        {"e.jpg", 20.0f}};
    const auto view = [](std::string name, std::optional<float> psnr) {
        ViewMetrics metrics;
        metrics.image_name = std::move(name);
        metrics.psnr = psnr;
        return metrics;
    };

    const auto gate = lfs::training::gate_session(std::vector{view("a.jpg", 21.0f), view("b.jpg", 23.0f)}, main);
    EXPECT_EQ(gate.views, 2);
    EXPECT_DOUBLE_EQ(gate.mean_gain, 2.0);
    EXPECT_NEAR(gate.lower_bound, 2.0 - 12.706, 1e-9) << "Gains 1 and 3: standard error 1, t at 1 degree 12.706";
    EXPECT_FALSE(gate.ships()) << "Two views gaining 1 and 3 dB do not bound the gain above 0";

    const auto steady = lfs::training::gate_session(
        std::vector{view("a.jpg", 21.0f), view("b.jpg", 21.2f), view("c.jpg", 20.8f), view("d.jpg", 21.1f),
                    view("e.jpg", 20.9f)},
        main);
    EXPECT_EQ(steady.views, 5);
    EXPECT_NEAR(steady.mean_gain, 1.0, 1e-5);
    EXPECT_NEAR(steady.lower_bound, 1.0 - 2.776 * std::sqrt(0.025 / 5.0), 1e-5) << "t at 4 degrees 2.776";
    EXPECT_TRUE(steady.ships());

    EXPECT_FALSE(lfs::training::gate_session(std::vector{view("a.jpg", 30.0f)}, main).ships())
        << "One view, however far ahead, has no t bound";
    EXPECT_FALSE(lfs::training::gate_session(std::vector{view("a.jpg", 19.0f), view("b.jpg", 19.5f)}, main).ships());

    const auto partly = lfs::training::gate_session(
        std::vector{view("a.jpg", 22.0f), view("z.jpg", 40.0f), view("b.jpg", std::nullopt),
                    view("c.jpg", std::numeric_limits<float>::infinity()), view("d.jpg", 22.0f)},
        main);
    EXPECT_EQ(partly.views, 2)
        << "A view the main model did not score, or the day scored no finite PSNR on, is left out";
    EXPECT_DOUBLE_EQ(partly.lower_bound, 2.0) << "Equal gains bound the gain at their value";
    EXPECT_TRUE(partly.ships());

    EXPECT_FALSE(lfs::training::gate_session(std::vector{view("a.jpg", 20.0f), view("b.jpg", 20.0f)}, main).ships())
        << "No gain stays on the main model";
    EXPECT_FALSE(lfs::training::gate_session(std::vector<ViewMetrics>{}, main).ships());
}

TEST(SessionColors, BetweenTabulatedDegreesTheBoundTakesTheNextSmallerOnesQuantile) {
    using lfs::training::ViewMetrics;
    std::unordered_map<std::string, float> main;
    std::vector<ViewMetrics> views;
    for (int i = 0; i < 36; ++i) {
        const auto name = std::to_string(i) + ".jpg";
        main[name] = 20.0f;
        ViewMetrics metrics;
        metrics.image_name = name;
        metrics.psnr = i % 2 == 0 ? 21.0f : 23.0f;
        views.push_back(std::move(metrics));
    }
    const auto gate = lfs::training::gate_session(views, main);
    EXPECT_EQ(gate.views, 36);
    EXPECT_NEAR(gate.lower_bound, 2.0 - 2.042 * std::sqrt(36.0 / 35.0 / 36.0), 1e-9) << "35 degrees take 30's 2.042";
}

namespace {
    // The fixture's four photographs were taken a second apart on 2018-01-01, and the copy adds a second
    // photograph of each moment. Test Every 2 holds out each moment's first one.
    class SessionColorsRun : public lfs::test::CudaBackendTest {
    protected:
        lfs::test::licht::TemporaryDirectory temp{"lfs-session-colors"};
        TrainingParameters params;

        void SetUp() override {
            LFS_CUDA_BACKEND_OR_RETURN();
            const auto fixture = std::filesystem::path(PROJECT_ROOT_PATH) / "tests/fixtures/holdout_exposure";
            params.dataset.data_path = temp.path / "dataset";
            params.dataset.output_path = temp.path / "output";
            std::filesystem::copy(fixture, params.dataset.data_path, std::filesystem::copy_options::recursive);
            {
                std::ofstream images(params.dataset.data_path / "images.txt", std::ios::trunc);
                int id = 1;
                for (const std::string moment : {"00", "01", "02", "03"}) {
                    const auto photos = params.dataset.data_path / "images";
                    std::filesystem::copy_file(photos / (moment + ".jpg"), photos / (moment + "b.jpg"));
                    for (const auto& name : {moment, moment + "b"}) {
                        images << id << " 1 0 0 0 " << 0.01 * (id - 1) << " 0 0 1 " << name << ".jpg\n\n";
                        ++id;
                    }
                }
            }
            std::filesystem::create_directories(params.dataset.output_path);
            params.dataset.test_every = 2;
            params.export_formats = {OutputFormat::PLY};
            params.no_download = true;
            auto& opt = params.optimization;
            opt = lfs::core::param::OptimizationParameters::mcmc_defaults();
            opt.iterations = 20;
            opt.enable_eval = true;
            opt.eval_steps.clear();
            opt.save_steps.clear();
            opt.use_ppisp = true;
            opt.calibration_correction = false;
            opt.headless = true;
            opt.max_cap = 64;
            opt.sh_degree = 1;
            opt.session_colors = true;
        }

        void move_to_second_day(const std::string& moment) {
            for (const auto& name : {moment, moment + "b"}) {
                const auto photo = params.dataset.data_path / "images" / (name + ".jpg");
                auto bytes = read_bytes(photo);
                const std::string taken = "2018:01:01 10:00:" + moment;
                const auto at = bytes.find(taken);
                ASSERT_NE(at, std::string::npos);
                bytes.replace(at, taken.size(), "2018:01:02 10:00:" + moment);
                std::ofstream(photo, std::ios::binary) << bytes;
            }
        }

        // Trains the main run, writes its export and returns the session plan made before the trainer shuts down.
        lfs::Result<std::optional<lfs::training::SessionColors>> train_main_run() {
            lfs::core::Scene scene;
            lfs::training::loadTrainingDataIntoScene(params, scene).value();
            lfs::training::initializeTrainingModel(params, scene).value();
            lfs::training::Trainer trainer(scene);
            if (const auto initialized = trainer.initialize(params); !initialized)
                throw std::runtime_error(initialized.error());
            if (const auto trained = trainer.train(); !trained)
                throw std::runtime_error(lfs::format_for_developer(trained.error()));
            if (const auto exported = lfs::training::export_final_splats(trainer, params); !exported)
                throw std::runtime_error(lfs::format_for_developer(exported.error()));
            auto plan = lfs::training::prepare_session_colors(trainer, params);
            trainer.shutdown();
            return plan;
        }

        std::filesystem::path main_export() const {
            for (const auto& entry : std::filesystem::directory_iterator(params.dataset.output_path))
                if (entry.path().extension() == ".ply")
                    return entry.path();
            throw std::runtime_error("no main export");
        }

        // PSNR on images in [0, 1] is never below 0 dB, so with the main model scored 1000 dB below that every
        // trained day's gains lie far above their spread, and every day ships.
        static void ship_every_day(lfs::training::SessionColors& plan) {
            ASSERT_FALSE(plan.main_view_psnr.empty());
            for (auto& [name, psnr] : plan.main_view_psnr)
                psnr = -1000.0f;
        }

        std::vector<std::string> session_files() const {
            std::vector<std::string> names;
            const auto folder = params.dataset.output_path / "sessions";
            if (std::filesystem::exists(folder))
                for (const auto& entry : std::filesystem::directory_iterator(folder))
                    names.push_back(entry.path().filename().string());
            std::ranges::sort(names);
            return names;
        }
    };
} // namespace

TEST_F(SessionColorsRun, WritesOneFilePerDayThatDiffersFromTheExportOnlyInColors) {
    move_to_second_day("02");
    move_to_second_day("03");
    auto plan = train_main_run();
    ASSERT_TRUE(plan) << lfs::format_for_developer(plan.error());
    ASSERT_TRUE(*plan);
    const auto& refits = (*plan)->refits;
    ASSERT_EQ(refits.size(), 2u);
    std::map<local_days, SessionRefit> by_day;
    for (const auto& refit : refits)
        by_day[refit.day] = refit;
    EXPECT_EQ(by_day.at(kFirstDay).steps, 38);
    EXPECT_EQ(by_day.at(kFirstDay).held_out_images, 2);
    EXPECT_EQ(by_day.at(kSecondDay).steps, 38);
    EXPECT_EQ(by_day.at(kSecondDay).held_out_images, 2);
    EXPECT_EQ((*plan)->main_view_psnr.size(), 4u) << "The main model's score on each held-out view";
    ship_every_day(**plan);

    const auto main_file = main_export();
    const auto main_bytes = read_bytes(main_file);
    const auto refit = lfs::training::run_session_colors(**plan);
    ASSERT_TRUE(refit) << lfs::format_for_developer(refit.error());

    EXPECT_EQ(read_bytes(main_file), main_bytes) << "The main export is left as it was";
    EXPECT_EQ(session_files(), (std::vector<std::string>{"2018-01-01.ply", "2018-01-02.ply"}));
    const auto main_ply = read_float_ply(main_file);
    for (const auto& name : session_files()) {
        SCOPED_TRACE(name);
        const auto day = read_float_ply(params.dataset.output_path / "sessions" / name);
        ASSERT_EQ(day.names, main_ply.names);
        ASSERT_EQ(day.rows, main_ply.rows);
        EXPECT_EQ(columns(day, false), columns(main_ply, false)) << "Positions, scales, rotations and opacities";
        EXPECT_NE(columns(day, true), columns(main_ply, true)) << "The day's colors are trained";
    }
}

TEST_F(SessionColorsRun, ADayThatDoesNotBeatTheMainModelOnItsHeldOutViewsWritesNoFile) {
    move_to_second_day("02");
    move_to_second_day("03");
    auto plan = train_main_run();
    ASSERT_TRUE(plan && *plan);
    ASSERT_EQ((*plan)->refits.size(), 2u);
    for (auto& [name, psnr] : (*plan)->main_view_psnr)
        psnr = std::numeric_limits<float>::max();
    const auto refit = lfs::training::run_session_colors(**plan);
    ASSERT_TRUE(refit) << lfs::format_for_developer(refit.error());
    EXPECT_TRUE(session_files().empty()) << "Both days trained and stay on the main model";
}

TEST_F(SessionColorsRun, ADayWithFewerThanTwoHeldOutPhotosStaysOnTheMainModel) {
    move_to_second_day("03");
    auto plan = train_main_run();
    ASSERT_TRUE(plan && *plan);
    ASSERT_EQ((*plan)->refits.size(), 1u) << "The second day holds one held-out photo, too few for a t bound";
    EXPECT_EQ((*plan)->refits.front().day, kFirstDay);
    ship_every_day(**plan);
    const auto refit = lfs::training::run_session_colors(**plan);
    ASSERT_TRUE(refit) << lfs::format_for_developer(refit.error());
    EXPECT_EQ(session_files(), std::vector<std::string>{"2018-01-01.ply"});

    params.optimization.enable_eval = false;
    const auto unscored = train_main_run();
    ASSERT_TRUE(unscored) << lfs::format_for_developer(unscored.error());
    EXPECT_FALSE(*unscored) << "Without held-out photos no day can show it beats the main model";
}

TEST_F(SessionColorsRun, ShortDiskWritesNothing) {
    move_to_second_day("02");
    move_to_second_day("03");
    auto plan = train_main_run();
    ASSERT_TRUE(plan && *plan);
    const auto needed = lfs::training::session_file_bytes((*plan)->final_model) * (*plan)->refits.size();
    const auto refit = lfs::training::run_session_colors(**plan, {}, {}, needed - 1);
    ASSERT_FALSE(refit);
    EXPECT_EQ(refit.error().code(), lfs::ErrorCode::ResourceExhausted);
    EXPECT_TRUE(session_files().empty());
}

TEST_F(SessionColorsRun, ADayWithoutMasksTrainsUnmaskedAsInTheRun) {
    // Mask files decode through the core image loader, which the application installs at startup.
    lfs::io::CacheLoader::getInstance(false);
    lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
        return lfs::io::CacheLoader::getInstance().load_cached_image(p.path, {.resize_factor = p.resize_factor,
                                                                              .max_width = p.max_width,
                                                                              .cuda_stream = p.stream,
                                                                              .output_uint8 = p.output_uint8,
                                                                              .mask_grayscale = p.mask_grayscale});
    });
    move_to_second_day("02");
    move_to_second_day("03");
    const auto masks = params.dataset.data_path / "masks";
    std::filesystem::create_directories(masks);
    const std::vector<unsigned char> keep(64 * 64, 255);
    for (const std::string first_day_photo : {"00", "00b", "01", "01b"})
        ASSERT_TRUE(lfs::core::save_png(masks / (first_day_photo + ".png"), keep.data(), 64, 64, 1, 8, 6));
    params.optimization.mask_mode = lfs::core::param::MaskMode::Ignore;
    auto plan = train_main_run();
    ASSERT_TRUE(plan && *plan);
    ship_every_day(**plan);
    const auto refit = lfs::training::run_session_colors(**plan);
    ASSERT_TRUE(refit) << lfs::format_for_developer(refit.error());
    EXPECT_EQ(session_files(), (std::vector<std::string>{"2018-01-01.ply", "2018-01-02.ply"}));
}

TEST_F(SessionColorsRun, OneDayOrSettingOffPlansNothing) {
    auto one_day = train_main_run();
    ASSERT_TRUE(one_day);
    EXPECT_FALSE(*one_day);

    move_to_second_day("02");
    move_to_second_day("03");
    params.optimization.session_colors = false;
    auto off = train_main_run();
    ASSERT_TRUE(off);
    EXPECT_FALSE(*off);
    EXPECT_TRUE(session_files().empty());
}

namespace {
    // Counts what reaches the application from any thread: every control hook, and every event type the dataset
    // load, training, evaluation and scene code emits.
    class ApplicationProbe {
    public:
        ApplicationProbe() {
            auto& boundary = lfs::training::ControlBoundary::instance();
            for (const auto hook : kHooks)
                hooks_.emplace_back(hook, boundary.register_callback(hook, [this](const auto&) { ++hook_calls; }));
            listen<lfs::core::events::state::TrainingProgress>();
            listen<lfs::core::events::state::EvaluationCompleted>();
            listen<lfs::core::events::state::EvaluationProgress>();
            listen<lfs::core::events::state::SceneChanged>();
            listen<lfs::core::events::state::SceneReplacing>();
            listen<lfs::core::events::state::DatasetLoadStarted>();
            listen<lfs::core::events::state::DatasetLoadProgress>();
            listen<lfs::core::events::state::DatasetLoadCompleted>();
            listen<lfs::core::events::state::SelectionChanged>();
            listen<lfs::core::events::state::VramPressure>();
            listen<lfs::core::events::state::CombinedModelBuildReady>();
            listen<lfs::core::events::state::CombinedModelBuildFailed>();
        }

        ~ApplicationProbe() {
            for (const auto& [hook, handle] : hooks_)
                lfs::training::ControlBoundary::instance().unregister_callback(hook, handle);
            for (const auto& [type, handle] : events_)
                lfs::event::EventBridge::instance().unsubscribe(type, handle);
        }

        int hook_calls = 0;
        int events = 0;

    private:
        static constexpr std::array kHooks{lfs::training::ControlHook::TrainingStart,
                                           lfs::training::ControlHook::IterationStart,
                                           lfs::training::ControlHook::PreOptimizerStep,
                                           lfs::training::ControlHook::PostStep,
                                           lfs::training::ControlHook::TrainingEnd};

        template <typename Event>
        void listen() {
            events_.emplace_back(typeid(Event), lfs::event::when<Event>([this](const Event&) { ++events; }));
        }

        std::vector<std::pair<lfs::training::ControlHook, size_t>> hooks_;
        std::vector<std::pair<std::type_index, lfs::event::HandlerId>> events_;
    };
} // namespace

TEST_F(SessionColorsRun, ChildrenReachNoHookEventSnapshotOrQueuedCommand) {
    using lfs::training::CommandCenter;
    using lfs::training::TrainingPhase;
    move_to_second_day("02");
    move_to_second_day("03");
    auto plan = train_main_run();
    ASSERT_TRUE(plan && *plan);

    // The finished main run as the application sees it, with a command queued for it.
    lfs::core::Scene stand_in_scene;
    lfs::training::loadTrainingDataIntoScene(params, stand_in_scene).value();
    lfs::training::Trainer main_stand_in(stand_in_scene);
    auto& center = CommandCenter::instance();
    center.update_snapshot({.iteration = 20, .loss = 0.25f, .num_gaussians = 64, .trainer = &main_stand_in}, 20, false,
                           false, false, TrainingPhase::SafeControl);
    center.set_phase(TrainingPhase::SafeControl);
    struct ResetCenter {
        CommandCenter& center;
        ~ResetCenter() { center.reset_snapshot(); }
    } reset_center{center};
    ASSERT_TRUE(center.execute({.target = lfs::training::CommandTarget::Model,
                                .op = "scale_attribute",
                                .args = {{"attribute", std::string("sh0")}, {"factor", 0.0}}}));
    ASSERT_EQ(center.queued_command_count(), 1u);
    const auto before = center.snapshot();
    const auto history = center.loss_history().size();

    ApplicationProbe probe;
    lfs::training::ControlBoundary::instance().notify(lfs::training::ControlHook::PostStep, {.trainer = &main_stand_in});
    lfs::training::ControlBoundary::instance().drain_callbacks();
    lfs::core::events::state::TrainingProgress{.iteration = 20}.emit();
    ASSERT_EQ(probe.hook_calls, 1) << "The probe hears the application's own hooks";
    ASSERT_EQ(probe.events, 1) << "The probe hears the application's own events";

    std::vector<std::pair<size_t, size_t>> day_lines;
    ship_every_day(**plan);
    const auto refit = lfs::training::run_session_colors(
        **plan, {}, [&](const SessionRefit&, const size_t day, const size_t days) { day_lines.emplace_back(day, days); });
    ASSERT_TRUE(refit) << lfs::format_for_developer(refit.error());

    EXPECT_EQ(probe.hook_calls, 1) << "No child step reached a plugin hook";
    EXPECT_EQ(probe.events, 1) << "No child step reached the GUI or a plugin";
    EXPECT_EQ(center.queued_command_count(), 1u) << "The command queued for the main run is still queued";
    const auto after = center.snapshot();
    EXPECT_EQ(after.trainer, before.trainer);
    EXPECT_EQ(after.iteration, before.iteration);
    EXPECT_EQ(after.max_iterations, before.max_iterations);
    EXPECT_EQ(after.loss, before.loss);
    EXPECT_EQ(after.phase, before.phase);
    EXPECT_EQ(center.loss_history().size(), history);
    EXPECT_EQ(day_lines, (std::vector<std::pair<size_t, size_t>>{{1, 2}, {2, 2}})) << "One line per day, from the parent";
    EXPECT_EQ(session_files(), (std::vector<std::string>{"2018-01-01.ply", "2018-01-02.ply"}));
}

TEST_F(SessionColorsRun, StopReachesTheChildAndLeavesNoPartialFile) {
    move_to_second_day("02");
    move_to_second_day("03");
    auto plan = train_main_run();
    ASSERT_TRUE(plan && *plan);
    const auto main_file = main_export();
    const auto main_bytes = read_bytes(main_file);
    const auto first_day = format_capture_day((*plan)->refits.front().day) + ".ply";

    std::stop_source stop;
    ship_every_day(**plan);
    const auto refit = lfs::training::run_session_colors(
        **plan, stop.get_token(), [&](const SessionRefit&, const size_t day, const size_t days) {
            if (day == days)
                stop.request_stop();
        });
    ASSERT_FALSE(refit);
    EXPECT_EQ(refit.error().code(), lfs::ErrorCode::Cancelled);
    EXPECT_EQ(session_files(), std::vector<std::string>{first_day}) << "The stopped day writes nothing";
    const auto written = read_float_ply(params.dataset.output_path / "sessions" / first_day);
    EXPECT_EQ(written.body.size(), written.rows * written.names.size() * sizeof(float)) << "The finished day is whole";
    EXPECT_EQ(read_bytes(main_file), main_bytes) << "The main export is left as it was";
}

namespace {
    auto saved_checkpoint(lfs::training::Trainer& trainer, const std::filesystem::path& path) {
        const auto saved = trainer.save_project_to(path, trainer.get_current_iteration());
        if (!saved)
            throw std::runtime_error(saved.error());
        const auto reader = lfs::test::licht::require_result(lfs::io::project::ProjectReader::open(path));
        for (const auto& chunk : reader.chunks())
            if (chunk.is_live() && chunk.key.fourcc == lfs::io::project::FOURCC_CKPT)
                return lfs::test::licht::require_result(reader.read_chunk(chunk));
        throw std::runtime_error("the project holds no checkpoint");
    }

    struct MomentPlaces {
        int on_host = 0;
        int all = 0;
        bool operator==(const MomentPlaces&) const = default;
    };

    MomentPlaces moment_places(lfs::training::Trainer& trainer) {
        using lfs::training::ParamType;
        MomentPlaces places;
        auto& optimizer = trainer.get_strategy().get_optimizer();
        for (const auto type : {ParamType::Means, ParamType::Sh0, ParamType::ShN, ParamType::Scaling,
                                ParamType::Rotation, ParamType::Opacity})
            if (const auto* state = optimizer.get_state(type))
                for (const auto* moments : {&state->exp_avg, &state->joint_bounds})
                    if (moments->is_valid()) {
                        ++places.all;
                        places.on_host += moments->device() == lfs::core::Device::CPU;
                    }
        if (places.all == 0)
            throw std::runtime_error("the main run holds no moments");
        return places;
    }
} // namespace

TEST_F(SessionColorsRun, BesideTheMainTrainerAStopOnDayOneLeavesItsProjectSaveAsBeforeTheDays) {
    move_to_second_day("02");
    move_to_second_day("03");
    lfs::core::Scene scene;
    lfs::training::loadTrainingDataIntoScene(params, scene).value();
    lfs::training::initializeTrainingModel(params, scene).value();
    lfs::training::Trainer trainer(scene);
    ASSERT_TRUE(trainer.initialize(params));
    ASSERT_TRUE(trainer.train());
    lfs::training::grant_headless_project_saves(trainer, params);
    auto plan = lfs::training::prepare_session_colors(trainer, params);
    ASSERT_TRUE(plan && *plan);
    const auto before = saved_checkpoint(trainer, temp.path / "before.licht");
    const auto on_device = moment_places(trainer);
    ASSERT_EQ(on_device.on_host, 0);

    std::stop_source stop;
    std::optional<MomentPlaces> during_day;
    const auto refit = lfs::training::run_session_colors_beside(
        trainer, **plan, stop.get_token(), [&](const SessionRefit&, const size_t day, const size_t) {
            during_day = moment_places(trainer);
            if (day == 1)
                stop.request_stop();
        });
    ASSERT_FALSE(refit);
    EXPECT_EQ(refit.error().code(), lfs::ErrorCode::Cancelled);
    EXPECT_TRUE(session_files().empty());
    EXPECT_EQ(during_day, (MomentPlaces{on_device.all, on_device.all}))
        << "The main run's moments stay on the device through the days";
    EXPECT_EQ(moment_places(trainer), on_device) << "The stop leaves moments on the host";
    EXPECT_TRUE(saved_checkpoint(trainer, temp.path / "after.licht") == before)
        << "A project saved after the days holds another checkpoint than one saved before them";
    trainer.shutdown();
}

TEST_F(SessionColorsRun, BesideTheMainTrainerAFailedMoveToTheHostRunsTheDaysWithTheMomentsOnTheDevice) {
    move_to_second_day("02");
    move_to_second_day("03");
    lfs::core::Scene scene;
    lfs::training::loadTrainingDataIntoScene(params, scene).value();
    lfs::training::initializeTrainingModel(params, scene).value();
    lfs::training::Trainer trainer(scene);
    ASSERT_TRUE(trainer.initialize(params));
    ASSERT_TRUE(trainer.train());
    lfs::training::grant_headless_project_saves(trainer, params);
    auto plan = lfs::training::prepare_session_colors(trainer, params);
    ASSERT_TRUE(plan && *plan);
    const auto before = saved_checkpoint(trainer, temp.path / "before.licht");
    const auto on_device = moment_places(trainer);
    ASSERT_EQ(on_device.on_host, 0);

    struct Restore {
        ~Restore() {
            lfs::training::AdamOptimizer::fail_moment_moves_for_testing(lfs::core::Device::CPU, std::nullopt);
        }
    } restore;
    lfs::training::AdamOptimizer::fail_moment_moves_for_testing(lfs::core::Device::CPU, 1);
    std::vector<MomentPlaces> during_days;
    ship_every_day(**plan);
    const auto refit = lfs::training::run_session_colors_beside(
        trainer, **plan, {}, [&](const SessionRefit&, size_t, size_t) { during_days.push_back(moment_places(trainer)); });
    ASSERT_TRUE(refit) << lfs::format_for_developer(refit.error());
    EXPECT_EQ(session_files().size(), (*plan)->refits.size()) << "Every day is written";
    EXPECT_EQ(during_days, std::vector<MomentPlaces>((*plan)->refits.size(), on_device))
        << "After a failed move to the host the days run with every moment on the device";
    EXPECT_EQ(moment_places(trainer), on_device);
    EXPECT_TRUE(saved_checkpoint(trainer, temp.path / "after.licht") == before)
        << "A failed move to the host changed the main run's checkpoint";
    trainer.shutdown();
}

TEST_F(SessionColorsRun, BesideTheMainTrainerAFailedReturnKeepsTheMomentsOnTheHostAndTrainingUploadsThemFirst) {
    using lfs::training::AdamOptimizer;
    move_to_second_day("02");
    move_to_second_day("03");
    lfs::core::Scene scene;
    lfs::training::loadTrainingDataIntoScene(params, scene).value();
    lfs::training::initializeTrainingModel(params, scene).value();
    lfs::training::Trainer trainer(scene);
    ASSERT_TRUE(trainer.initialize(params));
    ASSERT_TRUE(trainer.train());
    lfs::training::grant_headless_project_saves(trainer, params);
    auto plan = lfs::training::prepare_session_colors(trainer, params);
    ASSERT_TRUE(plan && *plan);
    const auto before = saved_checkpoint(trainer, temp.path / "before.licht");
    const auto on_device = moment_places(trainer);
    ASSERT_EQ(on_device.on_host, 0);
    const MomentPlaces on_host{on_device.all, on_device.all};

    struct Restore {
        ~Restore() { AdamOptimizer::fail_moment_moves_for_testing(lfs::core::Device::CUDA, std::nullopt); }
    } restore;
    AdamOptimizer::fail_moment_moves_for_testing(lfs::core::Device::CUDA, 0);
    ship_every_day(**plan);
    const auto refit = lfs::training::run_session_colors_beside(trainer, **plan, {});
    ASSERT_TRUE(refit) << lfs::format_for_developer(refit.error());
    EXPECT_EQ(session_files().size(), (*plan)->refits.size()) << "Every day is written";
    EXPECT_EQ(moment_places(trainer), on_host) << "A failed return lost or split the moments";

    const auto resumed = trainer.train();
    ASSERT_FALSE(resumed) << "The run trained with its moments on the host";
    EXPECT_EQ(resumed.error().code(), lfs::ErrorCode::ResourceExhausted);
    EXPECT_NE(std::string(resumed.error().user_message()).find("moments are on the host"), std::string::npos)
        << lfs::format_for_developer(resumed.error());
    EXPECT_EQ(moment_places(trainer), on_host) << "A refused upload lost or split the moments";

    AdamOptimizer::fail_moment_moves_for_testing(lfs::core::Device::CUDA, std::nullopt);
    trainer.get_strategy_mutable().get_optimizer().move_moments_to(lfs::core::Device::CUDA);
    EXPECT_EQ(moment_places(trainer), on_device);
    EXPECT_TRUE(saved_checkpoint(trainer, temp.path / "after.licht") == before)
        << "Moments that waited on the host after a failed return came back changed";
    trainer.shutdown();
}

TEST_F(SessionColorsRun, BesideTheMainTrainerAFailedDayLeavesItsProjectSaveAsBeforeTheDays) {
    move_to_second_day("02");
    move_to_second_day("03");
    lfs::core::Scene scene;
    lfs::training::loadTrainingDataIntoScene(params, scene).value();
    lfs::training::initializeTrainingModel(params, scene).value();
    lfs::training::Trainer trainer(scene);
    ASSERT_TRUE(trainer.initialize(params));
    ASSERT_TRUE(trainer.train());
    lfs::training::grant_headless_project_saves(trainer, params);
    auto plan = lfs::training::prepare_session_colors(trainer, params);
    ASSERT_TRUE(plan && *plan);
    const auto before = saved_checkpoint(trainer, temp.path / "before.licht");
    const auto on_device = moment_places(trainer);
    ASSERT_EQ(on_device.on_host, 0);

    // The second day's photos keep their capture date but lose their image data, so that day fails as it loads
    // them, as a day that runs out of device memory does.
    for (const auto* name : {"02", "03"}) {
        const auto photo = params.dataset.data_path / "images" / (std::string(name) + ".jpg");
        auto bytes = read_bytes(photo);
        size_t at = 2;
        while (at + 4 <= bytes.size() && static_cast<unsigned char>(bytes[at]) == 0xFF) {
            const unsigned marker = static_cast<unsigned char>(bytes[at + 1]);
            at += 2 + (static_cast<size_t>(static_cast<unsigned char>(bytes[at + 2])) << 8 |
                       static_cast<unsigned char>(bytes[at + 3]));
            if (marker == 0xE1)
                break;
        }
        ASSERT_LT(at, bytes.size());
        bytes.resize(at);
        ASSERT_NE(bytes.find("2018:01:02 10:00:"), std::string::npos);
        bytes += "\xFF\xD9";
        std::ofstream(photo, std::ios::binary | std::ios::trunc) << bytes;
    }

    std::vector<MomentPlaces> during_days;
    ship_every_day(**plan);
    const auto refit = lfs::training::run_session_colors_beside(
        trainer, **plan, {}, [&](const SessionRefit&, size_t, size_t) { during_days.push_back(moment_places(trainer)); });
    ASSERT_FALSE(refit) << "A day without image data trained";
    EXPECT_NE(refit.error().code(), lfs::ErrorCode::Cancelled) << lfs::format_for_developer(refit.error());
    EXPECT_FALSE(std::filesystem::exists(params.dataset.output_path / "sessions" / "2018-01-02.ply"));
    EXPECT_FALSE(during_days.empty());
    for (const auto& during : during_days)
        EXPECT_EQ(during, (MomentPlaces{on_device.all, on_device.all})) << "The moments left the host during a day";
    EXPECT_EQ(moment_places(trainer), on_device) << "A failed day leaves moments on the host";
    EXPECT_TRUE(saved_checkpoint(trainer, temp.path / "after.licht") == before)
        << "A failed day changed the main run's checkpoint";
    trainer.shutdown();
}

TEST_F(SessionColorsRun, CommandsForTheEndedRunAreRefusedAndTheApplicationPausesResumesAndStopsTheDay) {
    using lfs::training::Command;
    using lfs::training::CommandCenter;
    using lfs::training::CommandTarget;
    move_to_second_day("02");
    move_to_second_day("03");
    auto plan = train_main_run();
    ASSERT_TRUE(plan && *plan);
    const auto first_day = format_capture_day((*plan)->refits.front().day) + ".ply";

    lfs::core::Scene stand_in_scene;
    lfs::training::loadTrainingDataIntoScene(params, stand_in_scene).value();
    lfs::training::Trainer main_stand_in(stand_in_scene);
    auto& center = CommandCenter::instance();
    center.update_snapshot({.iteration = 20, .loss = 0.25f, .num_gaussians = 64, .trainer = &main_stand_in}, 20, false,
                           false, false, lfs::training::TrainingPhase::SafeControl);
    struct ResetCenter {
        CommandCenter& center;
        ~ResetCenter() { center.reset_snapshot(); }
    } reset_center{center};
    const Command model_command{.target = CommandTarget::Model,
                                .op = "scale_attribute",
                                .args = {{"attribute", std::string("sh0")}, {"factor", 0.0}}};
    const auto session = [](std::string op) { return Command{.target = CommandTarget::Session, .op = std::move(op)}; };

    std::vector<std::string> refused;
    bool written_while_paused = true;
    std::jthread resumer;
    ship_every_day(**plan);
    const auto refit = lfs::training::run_session_colors(
        **plan, {}, [&](const SessionRefit&, const size_t day, const size_t) {
            for (const auto& command : {model_command, session("pause"), session("resume")})
                if (!center.execute(command))
                    refused.push_back(command.op);
            if (day == 1) {
                ASSERT_TRUE(center.control_session_colors(CommandCenter::SessionControl::Pause));
                resumer = std::jthread([&] {
                    std::this_thread::sleep_for(seconds{2});
                    written_while_paused = !session_files().empty();
                    center.control_session_colors(CommandCenter::SessionControl::Resume);
                });
                return;
            }
            if (resumer.joinable())
                resumer.join();
            ASSERT_TRUE(center.execute(session("request_stop")));
        });
    ASSERT_FALSE(refit);
    EXPECT_EQ(refit.error().code(), lfs::ErrorCode::Cancelled);
    EXPECT_EQ(refused, (std::vector<std::string>{"scale_attribute", "pause", "resume", "scale_attribute", "pause",
                                                 "resume"}))
        << "Commands meant for the ended run reach neither it nor the day";
    EXPECT_EQ(center.queued_command_count(), 0u);
    EXPECT_FALSE(written_while_paused) << "The paused day waits";
    EXPECT_EQ(session_files(), std::vector<std::string>{first_day}) << "Resumed, the first day finishes; stopped, the second writes nothing";
    EXPECT_FALSE(center.control_session_colors(CommandCenter::SessionControl::Pause)) << "No day trains after the run";
    EXPECT_TRUE(center.execute(model_command)) << "After the days, commands reach the application's trainer again";
}
