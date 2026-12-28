/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/argument_parser.hpp"
#include "core/event_bridge/telemetry_sink_bridge.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/uuid.hpp"
#include "io/session_chapters.hpp"
#include "training/telemetry_sink.hpp"
#include <gtest/gtest.h>

#include <future>

namespace {
    using namespace lfs::training;
    namespace fs = lfs::core::native_fs;

    class TrainingTelemetrySinkTest : public testing::Test {
    protected:
        TrainingTelemetryConfig cfg;
        void SetUp() override {
            cfg.output_dir = fs::temp_directory_path() / lfs::core::generate_uuid_v4().to_string();
        }
        void TearDown() override {
            std::error_code ec;
            fs::remove_all(cfg.output_dir, ec);
        }
        static std::vector<nlohmann::json> read(const TrainingTelemetrySink& sink) {
            std::ifstream input(lfs::core::native_fs::native_path(sink.wal_path()));
            std::vector<nlohmann::json> records;
            for (std::string line; std::getline(input, line);)
                records.push_back(nlohmann::json::parse(line));
            return records;
        }
    };

    TEST_F(TrainingTelemetrySinkTest, WritesBatchedScalarsAndHistogramToWal) {
        cfg.portal_sync = true;
        TrainingTelemetrySink sink(cfg);
        ASSERT_TRUE(sink.start());
        ASSERT_TRUE(sink.record_meta({{"nan", NAN}}, {}));
        ASSERT_TRUE(sink.record_scalars(150, {{"train/loss_total", .25}, {"bad", INFINITY}, {"count", 42}}));
        // Out-of-order custom loss_total must not corrupt monotonic project history.
        ASSERT_TRUE(sink.record_scalar("train/loss_total", 10, 0.99));
        sink.record_histogram({"scale", 151, 5000, 1, 3, 6, 14, 3, {1, 2}, {1, 1.5, 3}});
        sink.finish("completed");
        const auto hist = sink.metrics_history();
        ASSERT_EQ(hist.loss_history.size(), 1u);
        EXPECT_EQ(hist.loss_history[0].first, 150);
        const auto records = read(sink);
        ASSERT_EQ(records.size(), 5);
        EXPECT_TRUE(records[0]["hparams"]["nan"].is_null());
        EXPECT_EQ(records[1]["values"]["train/loss_total"], .25);
        EXPECT_EQ(records[1]["values"]["count"], 42);
        EXPECT_FALSE(records[1]["values"].contains("bad"));
        EXPECT_EQ(records[2]["values"]["train/loss_total"], 0.99);
        EXPECT_EQ(records[3]["type"], "histogram");
        EXPECT_EQ(records[3]["tag"], "scale");
        EXPECT_EQ(records[3]["min"], 1);
        EXPECT_EQ(records[3]["max"], 3);
        EXPECT_EQ(records[3]["mean"], 2);
        EXPECT_EQ(records[3]["count"], 3);
        EXPECT_EQ(records[3]["bins"], nlohmann::json::array({1, 2}));
        EXPECT_EQ(records[3]["edges"], nlohmann::json::array({1.0, 1.5, 3.0}));
        EXPECT_EQ(records.back()["status"], "completed");
    }

    TEST_F(TrainingTelemetrySinkTest, StandbyReplaysBoundedHistoryAndRejectsLateRecords) {
        TrainingTelemetrySink sink(cfg);
        ASSERT_TRUE(sink.start());
        sink.record_meta({{"strategy", "mrnf"}}, {});
        sink.set_origin_project_identity("rebound");
        for (int i = 1; i <= 500; ++i)
            sink.record_loss(i, 0.125f, i);
        sink.record_eval(500, {{"psnr", 28.4}}, {{{"camera", "cam"}}});
        EXPECT_TRUE(sink.snapshot().active);
        EXPECT_FALSE(sink.snapshot().recording);
        EXPECT_FALSE(fs::exists(cfg.output_dir));
        ASSERT_TRUE(sink.activate_recording());
        ASSERT_TRUE(sink.is_recording());
        ASSERT_TRUE(sink.record_hparams_patch({{"quality", 1}}));
        sink.finish("interrupted");
        EXPECT_FALSE(sink.activate_recording());
        EXPECT_FALSE(sink.record_scalar("late", 501, 1));
        EXPECT_FALSE(sink.record_event(501, "late", "event"));
        EXPECT_FALSE(sink.record_media("custom", 501, "", "late", "test.png"));
        EXPECT_FALSE(sink.record_hparams_patch({{"late", 1}}));
        const auto records = read(sink);
        ASSERT_EQ(records.size(), 260);
        EXPECT_EQ(records.front()["type"], "meta");
        EXPECT_EQ(records.front()["originProjectUuid"], "rebound");
        EXPECT_EQ(records[1]["step"], 245);
        EXPECT_EQ(records[256]["values"]["train/loss_total"], 0.125);
        EXPECT_EQ(records[257]["perView"][0]["camera"], "cam");
        EXPECT_EQ(records.back()["type"], "finish");
        EXPECT_EQ(records.size(), sink.snapshot().records_written);
    }

    TEST_F(TrainingTelemetrySinkTest, IsolatesRunsAndClearsOnlyMatchingRegistration) {
        cfg.portal_sync = true;
        auto first = std::make_shared<TrainingTelemetrySink>(cfg);
        auto second = std::make_shared<TrainingTelemetrySink>(cfg);
        ASSERT_TRUE(first->start() && second->start());
        auto& bridge = lfs::event::TelemetrySinkBridge::instance();
        bridge.set(first);
        bridge.set(second);
        bridge.clear_if_same(first);
        EXPECT_EQ(get_active_telemetry_sink(), second);
        bridge.clear_if_same(second);
        EXPECT_FALSE(get_active_telemetry_sink());
        EXPECT_NE(first->wal_path(), second->wal_path());
        for (const auto& sink : {first, second}) {
            const auto run = cfg.output_dir / "runs" / sink->run_uuid();
            EXPECT_EQ(sink->wal_path(), run / "telemetry.wal");
            EXPECT_EQ(sink->media_dir(), run / "media");
            sink->finish("completed");
            const auto records = read(*sink);
            ASSERT_EQ(records.size(), 1);
            EXPECT_EQ(records.front()["runUuid"], sink->run_uuid());
        }
    }

    TEST_F(TrainingTelemetrySinkTest, SavedMediaSurvivesReusedOutput) {
        TrainingTelemetrySink sink(cfg);
        ASSERT_TRUE(sink.activate_recording());
        const auto path = cfg.output_dir / "eval.png";
        const auto save = [&](const char* bytes) {
            TrainingTelemetrySink::prepare_image_output(path);
            std::ofstream output(lfs::core::native_fs::native_path(path));
            output << bytes;
        };
        save("original");
        ASSERT_TRUE(sink.record_media("eval_render", 1, "camera", "view", path));
        sink.finish("completed");
        save("later");
        const auto records = read(sink);
        ASSERT_EQ(records.size(), 2);
        const auto saved = lfs::core::utf8_to_path(records.front().at("path").get<std::string>());
        EXPECT_EQ(saved.parent_path(), sink.media_dir());
        std::ifstream input(lfs::core::native_fs::native_path(saved));
        std::string value;
        input >> value;
        EXPECT_EQ(value, "original");
    }

    TEST_F(TrainingTelemetrySinkTest, CriticalPressureReservesFinishAndFlushTimesOut) {
        std::promise<void> release, entered;
        cfg.system_info = [&] {
            entered.set_value();
            release.get_future().wait_for(std::chrono::seconds(5));
            return nlohmann::json::object();
        };
        cfg.max_queue_size = 3;
        cfg.max_queue_bytes = 4096;
        TrainingTelemetrySink sink(cfg);
        sink.record_meta({}, {});
        ASSERT_TRUE(sink.activate_recording());
        ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
        EXPECT_FALSE(sink.record_event(1, "large", std::string(8192, 'x')));
        EXPECT_TRUE(sink.record_event(2, "ok", "a"));
        EXPECT_TRUE(sink.record_event(3, "ok", "b"));
        EXPECT_FALSE(sink.record_event(4, "full", "c"));
        EXPECT_FALSE(sink.flush(std::chrono::milliseconds(5)));
        release.set_value();
        sink.finish("failed");
        const auto records = read(sink);
        ASSERT_EQ(records.size(), 4);
        EXPECT_EQ(records[1]["kind"], "ok");
        EXPECT_EQ(records.back()["status"], "failed");
        EXPECT_EQ(sink.snapshot().dropped_records, 2);
        EXPECT_TRUE(sink.snapshot().degraded);
    }

    TEST_F(TrainingTelemetrySinkTest, WriterExceptionStopsAcceptanceWithoutCountingFailure) {
        cfg.system_info = []() -> nlohmann::json { throw std::runtime_error("writer error"); };
        TrainingTelemetrySink sink(cfg);
        sink.record_meta({}, {});
        ASSERT_TRUE(sink.activate_recording());
        EXPECT_FALSE(sink.flush());
        sink.stop();
        EXPECT_FALSE(sink.is_recording());
        EXPECT_TRUE(sink.snapshot().degraded);
        EXPECT_EQ(sink.snapshot().records_written, 0);
    }

    TEST_F(TrainingTelemetrySinkTest, PatchesOriginAndPreservesFingerprintFormat) {
        EXPECT_EQ(TrainingTelemetrySink::compute_dataset_fingerprint({{"cam_b.jpg", 1920, 1080}, {"cam_a.jpg", 1920, 1080}}),
                  "9e5d2456a10c0a35ccae9afa64c24005b586a11574a8f12948757b174b893c35");
        cfg.origin_project_uuid = "first";
        cfg.portal_sync = true;
        TrainingTelemetrySink sink(cfg);
        ASSERT_TRUE(sink.start());
        sink.record_meta({}, {});
        sink.set_origin_project_identity("source", "commit");
        ASSERT_TRUE(sink.flush());
        const auto records = read(sink);
        ASSERT_EQ(records.size(), 2);
        EXPECT_EQ(records[0]["originProjectUuid"], "first");
        EXPECT_EQ(records[1]["originProjectUuid"], "source");
        EXPECT_EQ(records[1]["originCommitUuid"], sink.snapshot().origin_commit_uuid);
    }
} // namespace

TEST(PortalCliArgsTest, ParsesPortalTrainingFlagsAndPortalSubcommands) {
    using namespace lfs::core::args;
    const auto parse = [](std::initializer_list<const char*> flags) {
        std::vector<const char*> args{"LichtFeld-Studio"};
        args.insert(args.end(), flags);
        return parse_args(static_cast<int>(args.size()), args.data());
    };
    constexpr auto id = "11111111-2222-4333-8444-555555555555";
    EXPECT_FALSE(parse({"--headless", "--portal-sync"})); // No dataset
    EXPECT_FALSE(parse({"--portal-sync", "--tensorboard"}));
    EXPECT_FALSE(parse({"--portal-resume-mode", "invalid_mode"}));
    auto training = parse({"--portal-sync", "--portal-training", "Bonsai Sweep", "--portal-training-id", id,
                           "--portal-run-name", "mrnf-30k", "--portal-resume-mode", "fork"});
    ASSERT_TRUE(training) << training.error();
    const auto& params = *std::get<TrainingMode>(*training).params;
    EXPECT_TRUE(params.portal_sync);
    EXPECT_EQ(params.portal_training, "Bonsai Sweep");
    EXPECT_EQ(params.portal_training_id, id);
    EXPECT_EQ(params.portal_run_name, "mrnf-30k");
    EXPECT_EQ(params.portal_resume_mode, "fork");

    auto sync = parse({"portal", "sync-run", "/tmp/run.wal", "--training=My Study", "--run-name=retro-1", "--format=wal"});
    ASSERT_TRUE(sync) << sync.error();
    const auto& run = std::get<PortalMode>(*sync);
    EXPECT_EQ(run.action, PortalMode::Action::SYNC_RUN);
    EXPECT_EQ(run.training, "My Study");
    EXPECT_EQ(run.run_name, "retro-1");
    EXPECT_EQ(run.format, "wal");
    const auto tfevents_import = parse({"portal", "sync-run", "/tmp/events.out.tfevents.1", "--format=tfevents"});
    ASSERT_TRUE(tfevents_import) << tfevents_import.error();
    EXPECT_EQ(std::get<PortalMode>(*tfevents_import).format, "tfevents");
    for (const auto* flag : {"--training", "-t", "--run-name", "--format"})
        EXPECT_FALSE(parse({"portal", "sync-run", "run.wal", flag, "--help"})) << flag;
    EXPECT_FALSE(parse({"portal", "sync-run", "run.wal", "--format=binary"}));
    EXPECT_FALSE(parse({"portal", "sync-run", "run.wal", "--run-name", "-t"}));
    const auto folder = parse({"portal", "sync-run", "run", "--format", "folder"});
    ASSERT_TRUE(folder) << folder.error();
    EXPECT_EQ(std::get<PortalMode>(*folder).format, "folder_zip");
    EXPECT_FALSE(parse({"portal", "resolve-training", "--title=--help"}));
    EXPECT_FALSE(parse({"portal", "resolve-training", "--origin-project-uuid", "--training", "x"}));
    EXPECT_FALSE(parse({"--portal-training", "--help"}));
    auto help = parse({"portal", "resolve-training", "--help"});
    ASSERT_TRUE(help) << help.error();
    EXPECT_TRUE(std::holds_alternative<HelpMode>(*help));
    auto resolve = parse({"portal", "resolve-training", "--training=Batch Study",
                          "--origin-project-uuid=11111111-2222-4333-8444-555555555555"});
    ASSERT_TRUE(resolve) << resolve.error();
    const auto& mode = std::get<PortalMode>(*resolve);
    EXPECT_EQ(mode.action, PortalMode::Action::RESOLVE_TRAINING);
    EXPECT_EQ(mode.training, "Batch Study");
    EXPECT_EQ(mode.origin_project_uuid, id);
}

TEST(LichtMetrRoundtripTest, MetricsChapterBinaryFormatMatchesExpectedByteLayout) {
    lfs::io::project::MetricsChapter metr;
    metr.loss_history = {{10, 0.25f}, {100, 0.09f}};
    metr.psnr_history = {{100, 27.5f}};
    metr.accumulated_training_seconds = 18.25;
    metr.last_evaluation = lfs::io::project::LastEvaluationMetrics{100, 27.5f, 0.89f};
    metr.finish_reason = lfs::io::project::TrainingFinishReason::Completed;

    auto bytes = metr.to_bytes();
    ASSERT_TRUE(bytes.has_value());
    // 52-byte header + (2 + 1) * 8 history bytes + 4-byte finish_reason trailer = 80 bytes
    EXPECT_EQ(bytes->size(), 80u);
    auto decoded = lfs::io::project::MetricsChapter::from_bytes(*bytes);
    ASSERT_TRUE(decoded.has_value());
    EXPECT_EQ(*decoded, metr);
}
