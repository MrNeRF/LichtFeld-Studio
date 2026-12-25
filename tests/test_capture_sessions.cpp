/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/capture_sessions.hpp"
#include "components/ppisp.hpp"
#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "licht_test_support.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/trainer.hpp"
#include "training/training_setup.hpp"
#include "training_snapshot_test_helpers.hpp"

#include <array>
#include <chrono>
#include <expected>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace {
    using namespace std::chrono;
    using lfs::training::CaptureSession;
    using lfs::training::SessionImage;

    constexpr local_days kNovember{year{2019} / November / 2};
    constexpr local_days kMarch{year{2020} / March / 5};
    constexpr local_days kApril{year{2020} / April / 20};
    constexpr local_days kMay{year{2020} / May / 1};

    std::string read_text(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }

    void write_text(const std::filesystem::path& path, const std::string& text) {
        std::ofstream(path, std::ios::binary) << text;
    }
} // namespace

TEST(CaptureSessions, NeedIsTheMeanTrainingLossOverTheMedianSession) {
    const std::vector<SessionImage> images{
        {kNovember, true, .02f},
        {kNovember, true, .04f},
        {kNovember, true, std::nullopt},
        {kNovember, false, std::nullopt},
        {kMarch, true, .09f},
        {kMarch, true, .07f},
        {kMarch, false, std::nullopt},
        {kApril, true, .05f},
        {kMay, false, std::nullopt},
    };
    const auto sessions = lfs::training::rank_capture_sessions(images);
    ASSERT_EQ(sessions.size(), 4u);

    const std::array days{kMarch, kApril, kNovember, kMay};
    const std::array training{2, 1, 3, 0};
    const std::array held_out{1, 0, 1, 1};
    const std::array need{1.6, 1.0, 0.6};
    for (size_t i = 0; i < sessions.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(sessions[i].day, days[i]);
        EXPECT_EQ(sessions[i].training_images, training[i]);
        EXPECT_EQ(sessions[i].held_out_images, held_out[i]);
        if (i < need.size()) {
            ASSERT_TRUE(sessions[i].need);
            EXPECT_NEAR(*sessions[i].need, need[i], 1e-6);
        }
    }
    EXPECT_FALSE(sessions[3].mean_loss);
    EXPECT_FALSE(sessions[3].need);

    const std::vector<SessionImage> two{{kNovember, true, .02f}, {kMarch, true, .06f}};
    const auto even = lfs::training::rank_capture_sessions(two);
    ASSERT_EQ(even.size(), 2u);
    EXPECT_NEAR(*even[0].need, 1.5, 1e-6);
    EXPECT_NEAR(*even[1].need, .5, 1e-6);
}

TEST(CaptureSessions, TableIsWrittenOnlyForTwoOrMoreSessions) {
    const lfs::test::licht::TemporaryDirectory directory("capture-sessions");
    const auto path = directory.path / "sessions.tsv";
    const auto one = lfs::training::rank_capture_sessions(std::vector<SessionImage>{{kMarch, true, .05f}});
    ASSERT_TRUE(lfs::training::write_capture_sessions(path, one));
    EXPECT_FALSE(std::filesystem::exists(path));

    const auto two = lfs::training::rank_capture_sessions(
        std::vector<SessionImage>{{kNovember, true, .02f}, {kMarch, true, .06f}, {kMarch, false, std::nullopt}});
    ASSERT_TRUE(lfs::training::write_capture_sessions(path, two));
    EXPECT_EQ(read_text(path),
              "day\ttraining_images\theld_out_images\tmean_loss\tneed\n"
              "2020-03-05\t1\t1\t0.060000\t1.5000\n"
              "2019-11-02\t1\t0\t0.020000\t0.5000\n");
}

TEST(CaptureSessions, TableRefusesRowsOutOfRankOrRepeatedDays) {
    const lfs::test::licht::TemporaryDirectory directory("capture-sessions-order");
    const auto path = directory.path / "sessions.tsv";
    auto ranked = lfs::training::rank_capture_sessions(
        std::vector<SessionImage>{{kNovember, true, .02f}, {kMarch, true, .06f}});
    std::swap(ranked[0], ranked[1]);
    EXPECT_ANY_THROW((void)lfs::training::write_capture_sessions(path, ranked));
    ranked[1].day = ranked[0].day;
    std::swap(ranked[0], ranked[1]);
    EXPECT_ANY_THROW((void)lfs::training::write_capture_sessions(path, ranked));
    EXPECT_FALSE(std::filesystem::exists(path));
}

TEST(CaptureSessions, NoCamerasReadNoExif) {
    EXPECT_TRUE(lfs::training::read_photograph_exif(std::span<const std::shared_ptr<lfs::core::Camera>>{},
                                                    std::filesystem::path(PROJECT_ROOT_PATH))
                    .empty());
}

TEST(CaptureSessions, EveryDayWithTrainingAndTwoHeldOutImagesIsRefitNeediestFirst) {
    constexpr local_days kJune{year{2020} / June / 9};
    constexpr local_days kJuly{year{2020} / July / 9};
    const std::vector<CaptureSession> ranked{
        {.day = kMarch, .training_images = 10, .held_out_images = 2, .mean_loss = .06, .need = 2.0},
        {.day = kJune, .training_images = 8, .mean_loss = .05, .need = 1.5},
        {.day = kJuly, .training_images = 12, .held_out_images = 1, .mean_loss = .05, .need = 1.2},
        {.day = kApril, .training_images = 30, .held_out_images = 4, .mean_loss = .04, .need = 1.0},
        {.day = kMay, .held_out_images = 3},
        {.day = kNovember, .training_images = 2, .held_out_images = 2},
    };
    const auto plan = lfs::training::plan_session_refits(ranked, 19);
    ASSERT_EQ(plan.size(), 3u) << "A day with fewer than two held-out images stays on the main model; one without "
                                  "training images has nothing to refit";
    EXPECT_EQ(plan[0].day, kMarch);
    EXPECT_EQ(plan[0].steps, 190);
    EXPECT_EQ(plan[0].held_out_images, 2);
    EXPECT_EQ(plan[1].day, kApril);
    EXPECT_EQ(plan[1].steps, 570);
    EXPECT_EQ(plan[1].held_out_images, 4);
    EXPECT_EQ(plan[2].day, kNovember) << "A day without a training loss is still refit";
    EXPECT_EQ(plan[2].steps, 38);
    EXPECT_EQ(plan[2].held_out_images, 2);

    EXPECT_TRUE(lfs::training::plan_session_refits(std::span(ranked).first(1), 19).empty())
        << "One day has nothing to refit against";
    EXPECT_ANY_THROW((void)lfs::training::plan_session_refits(ranked, 0));
}

namespace {
    // The fixture's four photographs were taken a second apart on 2018-01-01; the copy moves the last two to the
    // next day. Test Every 4 holds out the first, so the second day has training photos only.
    class CaptureDayTraining : public ::testing::Test {
    protected:
        lfs::test::licht::TemporaryDirectory temp{"lfs-capture-day"};
        lfs::core::param::TrainingParameters params;

        void SetUp() override {
            const auto fixture = std::filesystem::path(PROJECT_ROOT_PATH) / "tests/fixtures/holdout_exposure";
            params.dataset.data_path = temp.path / "dataset";
            params.dataset.output_path = temp.path / "output";
            std::filesystem::copy(fixture, params.dataset.data_path, std::filesystem::copy_options::recursive);
            std::filesystem::create_directories(params.dataset.output_path);
            for (const std::string second : {"02", "03"}) {
                const auto photo = params.dataset.data_path / "images" / (second + ".jpg");
                auto bytes = read_text(photo);
                const std::string taken = "2018:01:01 10:00:" + second;
                const auto at = bytes.find(taken);
                ASSERT_NE(at, std::string::npos);
                bytes.replace(at, taken.size(), "2018:01:02 10:00:" + second);
                ASSERT_EQ(bytes.find(taken), std::string::npos);
                write_text(photo, bytes);
            }
            params.dataset.test_every = 4;
            params.optimization = lfs::core::param::OptimizationParameters::mcmc_defaults();
            params.optimization.enable_eval = true;
            params.optimization.use_ppisp = true;
            params.optimization.calibration_correction = false;
            params.optimization.headless = true;
            params.optimization.max_cap = 64;
            params.no_download = true;
        }

        std::expected<int, std::string> training_frames(const std::optional<local_days> day) {
            params.dataset.capture_day = day;
            lfs::core::Scene scene;
            lfs::training::loadTrainingDataIntoScene(params, scene).value();
            lfs::training::initializeTrainingModel(params, scene).value();
            lfs::training::Trainer trainer(scene);
            const auto initialized = trainer.initialize(params);
            std::expected<int, std::string> frames = std::unexpected(initialized ? "" : initialized.error());
            if (initialized)
                frames = trainer.getPPISP()->num_frames();
            trainer.shutdown();
            return frames;
        }
    };

    constexpr local_days kFirstDay{year{2018} / January / 1};
    constexpr local_days kSecondDay{year{2018} / January / 2};
} // namespace

TEST_F(CaptureDayTraining, KeepsTheDaysPhotosWithTheFullRunsHeldOutSplit) {
    EXPECT_EQ(training_frames(std::nullopt), 3);
    EXPECT_EQ(training_frames(kFirstDay), 1);

    const auto no_photo = training_frames(local_days{year{2018} / January / 3});
    ASSERT_FALSE(no_photo);
    EXPECT_NE(no_photo.error().find("None of the 4 photos was taken on 2018-01-03"), std::string::npos)
        << no_photo.error();

    params.optimization.enable_eval = false;
    EXPECT_EQ(training_frames(kSecondDay), 2);
}

namespace {
    using lfs::training::test::capture_tensor_bytes;
    using lfs::training::test::expect_tensor_bytes_equal;

    class ColorsOnlyTraining : public testing::TestWithParam<bool> {};
} // namespace

TEST_P(ColorsOnlyTraining, KeepsGeometryAndRowOrderAndTrainsColors) {
    const bool colors_only = GetParam();
    const lfs::test::licht::TemporaryDirectory temp("colors-only");

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = temp.path / "dataset";
    std::filesystem::copy(std::filesystem::path(PROJECT_ROOT_PATH) / "tests/fixtures/holdout_exposure",
                          params.dataset.data_path, std::filesystem::copy_options::recursive);
    params.dataset.output_path = temp.path / "output";
    params.no_download = true;
    auto& opt = params.optimization;
    opt = lfs::core::param::OptimizationParameters::mrnf_defaults();
    opt.iterations = 30;
    opt.start_refine = 0;
    opt.stop_refine = 30;
    opt.refine_every = 5;
    opt.reset_every = 10;
    opt.morton_reorder_interval = 5;
    opt.max_cap = 64;
    opt.sh_degree = 1;
    opt.sh_degree_interval = 10;
    opt.headless = true;
    opt.enable_eval = false;
    opt.save_steps.clear();
    opt.colors_only = colors_only;

    lfs::core::Scene scene;
    ASSERT_TRUE(lfs::training::loadTrainingDataIntoScene(params, scene));
    ASSERT_TRUE(lfs::training::initializeTrainingModel(params, scene));
    lfs::training::Trainer trainer(scene);
    const auto initialized = trainer.initialize(params);
    ASSERT_TRUE(initialized) << initialized.error();
    const auto& initial = trainer.get_strategy().get_model();
    const auto rows = initial.size();
    const std::array geometry{capture_tensor_bytes(initial.means()), capture_tensor_bytes(initial.scaling_raw()),
                              capture_tensor_bytes(initial.rotation_raw()), capture_tensor_bytes(initial.opacity_raw())};
    const auto sh0 = capture_tensor_bytes(initial.sh0());
    const auto trained = trainer.train();
    ASSERT_TRUE(trained) << lfs::format_for_developer(trained.error());

    const auto& model_after = trainer.get_strategy().get_model();
    if (colors_only) {
        ASSERT_EQ(model_after.size(), rows);
        const std::array tensors{&model_after.means(), &model_after.scaling_raw(), &model_after.rotation_raw(),
                                 &model_after.opacity_raw()};
        for (size_t i = 0; i < tensors.size(); ++i)
            expect_tensor_bytes_equal(geometry[i], *tensors[i], "Colors-only geometry");
        using lfs::training::ParamType;
        const auto& optimizer = trainer.get_strategy().get_optimizer();
        for (const auto type : {ParamType::Means, ParamType::Scaling, ParamType::Rotation, ParamType::Opacity}) {
            const auto* state = optimizer.get_state(type);
            EXPECT_TRUE(!state || !state->exp_avg.is_valid()) << "geometry " << static_cast<int>(type) << " holds moments";
        }
        const auto* colors = optimizer.get_state(ParamType::Sh0);
        EXPECT_TRUE(colors && colors->exp_avg.is_valid());
        EXPECT_FALSE(model_after._densification_info.is_valid()) << "A run that never refines keeps no statistics";
    } else {
        EXPECT_TRUE(model_after.size() != rows || capture_tensor_bytes(model_after.means()).bytes != geometry[0].bytes)
            << "Without colors only the same run moves or adds splats";
    }
    EXPECT_NE(capture_tensor_bytes(model_after.sh0()).bytes, sh0.bytes) << "Colors must train";
    trainer.shutdown();
}

INSTANTIATE_TEST_SUITE_P(ColorsOnly, ColorsOnlyTraining, testing::Bool());

TEST(ColorsOnlyElongation, PreservesElongatedScalesBitForBitUnderMrnfDefaults) {
    const lfs::test::licht::TemporaryDirectory temp("colors-only-elongated");

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = temp.path / "dataset";
    std::filesystem::copy(std::filesystem::path(PROJECT_ROOT_PATH) / "tests/fixtures/holdout_exposure",
                          params.dataset.data_path, std::filesystem::copy_options::recursive);
    params.dataset.output_path = temp.path / "output";
    params.no_download = true;
    auto& opt = params.optimization;
    opt = lfs::core::param::OptimizationParameters::mrnf_defaults();
    ASSERT_GT(opt.max_elongation_ratio, 1.0f);
    opt.iterations = 10;
    opt.max_cap = 64;
    opt.sh_degree = 1;
    opt.headless = true;
    opt.enable_eval = false;
    opt.save_steps.clear();
    opt.colors_only = true;

    lfs::core::Scene scene;
    ASSERT_TRUE(lfs::training::loadTrainingDataIntoScene(params, scene));
    ASSERT_TRUE(lfs::training::initializeTrainingModel(params, scene));
    auto* init_model = scene.getTrainingModel();
    ASSERT_NE(init_model, nullptr);
    ASSERT_GE(init_model->size(), 2);
    // Inject a 40:1 needle splat (row 0, exceeding the 25:1 SfM default) and a paper-wafer splat (row 1);
    // colors-only must preserve both bit-for-bit.
    auto sc_cpu = init_model->scaling_raw().cpu().contiguous();
    sc_cpu.ptr<float>()[0] = std::log(0.80f);
    sc_cpu.ptr<float>()[1] = std::log(0.02f);
    sc_cpu.ptr<float>()[2] = std::log(0.02f);
    sc_cpu.ptr<float>()[3] = std::log(0.10f);
    sc_cpu.ptr<float>()[4] = std::log(0.10f);
    sc_cpu.ptr<float>()[5] = std::log(1e-12f);
    init_model->scaling_raw() = sc_cpu.to(init_model->scaling_raw().device()).contiguous();

    lfs::training::Trainer trainer(scene);
    ASSERT_TRUE(trainer.initialize(params));

    const auto& model = trainer.get_strategy().get_model();
    const auto scales_before = capture_tensor_bytes(model.scaling_raw());
    const auto sh0_before = capture_tensor_bytes(model.sh0());
    const auto trained = trainer.train();
    ASSERT_TRUE(trained) << lfs::format_for_developer(trained.error());

    expect_tensor_bytes_equal(scales_before, trainer.get_strategy().get_model().scaling_raw(),
                              "Colors-only must preserve elongated scales bit-for-bit");
    EXPECT_NE(capture_tensor_bytes(trainer.get_strategy().get_model().sh0()).bytes, sh0_before.bytes);
    trainer.shutdown();
}
