/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace lfs::training {
    using TelemetryScalars = std::vector<std::pair<std::string, double>>;

    struct TelemetryHistogramSample {
        std::string tag;
        int step = 0;
        std::int64_t wall_ms = -1;
        double min_val = 0, max_val = 0, sum = 0, sum_squares = 0;
        std::uint64_t count = 0;
        std::vector<std::uint64_t> bins;
        std::vector<double> edges;
    };

    struct TrainingTelemetryConfig {
        std::filesystem::path output_dir;
        std::string origin_project_uuid, origin_commit_uuid, dataset_fingerprint;
        std::string run_name, training_title, dataset_name;
        bool portal_sync = false;
        size_t max_queue_size = 4096, max_queue_bytes = 8 << 20;
        std::function<nlohmann::json()> system_info;
    };

    struct TelemetrySinkSnapshot {
        bool active = false;
        bool recording = false;
        bool degraded = false;
        std::string wal_path, media_dir, output_dir, run_uuid;
        std::string origin_project_uuid, origin_commit_uuid, dataset_fingerprint;
        std::string run_name, training_title, dataset_name;
        int last_step = 0;
        std::uint64_t records_written = 0, dropped_records = 0;
    };
    using TelemetryStateSnapshot = TelemetrySinkSnapshot;

    struct TelemetryMetricsHistory {
        std::vector<std::pair<int, float>> loss_history;
        std::vector<std::pair<int, float>> psnr_history;
        bool has_last_eval = false;
        int last_eval_iter = 0;
        float last_eval_psnr = 0.0f;
        float last_eval_ssim = 0.0f;
        double wall_seconds = 0.0;
    };

    class TrainingTelemetrySink {
        using Json = nlohmann::json;
        using Clock = std::chrono::steady_clock;

    public:
        explicit TrainingTelemetrySink(TrainingTelemetryConfig config);
        ~TrainingTelemetrySink();
        [[nodiscard]] bool start();
        [[nodiscard]] bool activate_recording();
        [[nodiscard]] bool is_recording() const noexcept { return recording_.load(); }
        bool flush(std::chrono::milliseconds timeout = std::chrono::seconds(3));
        void finish(std::string_view status);
        void stop() { finish("interrupted"); }

        bool record_meta(Json hparams, Json dataset, Json system = Json::object());
        bool record_hparams_patch(Json patch);
        bool record_scalar(std::string tag, int step, double value, int64_t ms = -1);
        bool record_scalars(int step, TelemetryScalars values, int64_t ms = -1, bool sample_host = false);
        bool record_event(int step, std::string kind, std::string label, std::string severity = "milestone",
                          Json metadata = Json::object(), int64_t ms = -1);
        bool record_media(std::string kind, int step, std::string camera, std::string tag,
                          const std::filesystem::path& path, Json metrics = Json::object(), int64_t ms = -1);
        // Preserve an earlier run's hard link before the image saver overwrites a shared output.
        static void prepare_image_output(const std::filesystem::path& path);
        void record_loss(int step, float loss, int64_t ms);
        void record_eval(int step, Json metrics, Json views = Json::array(), int64_t ms = -1);
        void record_histogram(TelemetryHistogramSample sample);
        void record_camera_diagnostics(int step, Json diagnostics, int64_t ms);
        void set_origin_project_identity(std::string project, std::string commit = {});

        [[nodiscard]] int64_t elapsed_wall_ms() const noexcept;
        [[nodiscard]] TelemetrySinkSnapshot snapshot() const;
        [[nodiscard]] TelemetryMetricsHistory metrics_history(bool advance_wall_cursor = false);
        [[nodiscard]] const auto& wal_path() const noexcept { return wal_path_; }
        [[nodiscard]] const auto& media_dir() const noexcept { return media_dir_; }
        [[nodiscard]] const auto& run_uuid() const noexcept { return state_.run_uuid; }
        static std::string compute_dataset_fingerprint(std::vector<std::tuple<std::string, int, int>> cameras);

    private:
        struct Loss { int step; float value; int64_t ms; double epoch; };
        struct ScalarBatch { TelemetryScalars values; bool sample_host; };
        struct Metadata { Json fields; };
        struct Evaluation { Json metrics, views; };
        struct Event { std::string kind, label, severity; Json metadata; };
        struct Media { std::string kind, camera, tag, path; Json metrics; };
        struct Diagnostics { Json data; };
        struct Finish { std::string status; };
        using Payload = std::variant<Loss, ScalarBatch, Metadata, Evaluation, Event, Media,
                                     TelemetryHistogramSample, Diagnostics, Finish>;
        struct Record {
            int step;
            int64_t ms;
            double epoch;
            size_t bytes;
            Payload payload;
        };

        bool enqueue(int step, int64_t ms, Payload payload, size_t bytes);
        bool push_locked(int step, int64_t ms, Payload payload, size_t bytes);
        bool metadata_locked(Json params, Json dataset, Json system);
        void writer_loop() noexcept;
        bool write(Record& record, uint64_t sequence);

        const TrainingTelemetryConfig config_;
        const Clock::time_point start_ = Clock::now();
        std::filesystem::path wal_path_, media_dir_;
        mutable std::mutex mutex_;
        std::mutex lifecycle_;
        std::condition_variable ready_, drained_;
        TelemetrySinkSnapshot state_;
        std::atomic<bool> recording_{false};
        std::array<Loss, 256> history_{};
        size_t losses_ = 0;
        int last_history_step_ = -1;
        std::deque<std::pair<int, float>> psnr_history_;
        bool has_last_eval_ = false;
        int last_eval_iter_ = 0;
        float last_eval_psnr_ = 0.0f;
        float last_eval_ssim_ = 0.0f;
        double saved_wall_seconds_ = 0.0;
        std::deque<Record> queue_;
        size_t bytes_ = 0;
        uint64_t submitted_ = 0, processed_ = 0;
        bool started_ = false, failed_ = false;
        std::thread writer_;
        std::ofstream wal_;
    };

    using TelemetrySink = TrainingTelemetrySink;
    [[nodiscard]] std::shared_ptr<TrainingTelemetrySink> get_active_telemetry_sink();
} // namespace lfs::training
