/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "telemetry_sink.hpp"
#include "core/event_bridge/telemetry_sink_bridge.hpp"
#include "core/native_fs.hpp"
#include "core/host_metrics.hpp"
#include "core/image_io.hpp"
#include "core/path_utils.hpp"
#include "core/user_paths.hpp"
#include "core/uuid.hpp"
#include <algorithm>
#include <cmath>
#include <format>
#include <openssl/sha.h>

namespace lfs::training {
    namespace {
        using Json = nlohmann::json;
        namespace fs = core::native_fs;

        double epoch() {
            return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        }

        size_t footprint(const Json& value) {
            if (value.is_string())
                return value.get_ref<const std::string&>().capacity();
            if (value.is_binary())
                return value.get_binary().capacity();
            if (value.is_primitive())
                return 0;
            size_t bytes = value.is_array() ? value.get_ref<const Json::array_t&>().capacity() * sizeof(Json) : 0;
            for (auto it = value.begin(); it != value.end(); ++it) {
                if (value.is_object())
                    bytes += 96 + it.key().capacity();
                bytes += footprint(*it);
            }
            return bytes;
        }
    } // namespace

    std::shared_ptr<TrainingTelemetrySink> get_active_telemetry_sink() {
        return std::static_pointer_cast<TrainingTelemetrySink>(event::TelemetrySinkBridge::instance().get());
    }

    std::string TrainingTelemetrySink::compute_dataset_fingerprint(std::vector<std::tuple<std::string, int, int>> cameras) {
        if (cameras.empty())
            return {};
        std::ranges::sort(cameras);
        auto data = std::format("lfs-dataset-v1:{}\n", cameras.size());
        for (const auto& [name, w, h] : cameras)
            std::format_to(std::back_inserter(data), "{}:{}x{}\n", name, w, h);
        unsigned char digest[SHA256_DIGEST_LENGTH];
        if (!SHA256(reinterpret_cast<const unsigned char*>(data.data()), data.size(), digest))
            return {};
        std::string hex;
        for (auto b : digest)
            std::format_to(std::back_inserter(hex), "{:02x}", b);
        return hex;
    }

    TrainingTelemetrySink::TrainingTelemetrySink(TrainingTelemetryConfig config) : config_(std::move(config)) {
        auto base = config_.output_dir;
        if (base.empty()) {
            const auto paths = core::UserPaths::resolve();
            base = paths ? paths->dataDir() / "training_sync" : fs::temp_directory_path() / "lichtfeld_telemetry";
        }
        const auto uuid = core::generate_uuid_v4().to_string();
        const auto run = base / "runs" / uuid;
        wal_path_ = run / "telemetry.wal";
        media_dir_ = run / "media";
        state_ = {.active = true,
                  .wal_path = core::path_to_utf8(wal_path_),
                  .media_dir = core::path_to_utf8(media_dir_), .output_dir = core::path_to_utf8(config_.output_dir),
                  .run_uuid = uuid, .origin_project_uuid = config_.origin_project_uuid,
                  .origin_commit_uuid = config_.origin_commit_uuid, .dataset_fingerprint = config_.dataset_fingerprint,
                  .run_name = config_.run_name, .training_title = config_.training_title, .dataset_name = config_.dataset_name};
    }

    TrainingTelemetrySink::~TrainingTelemetrySink() { stop(); }

    bool TrainingTelemetrySink::start() {
        return config_.portal_sync ? activate_recording() : snapshot().active;
    }

    bool TrainingTelemetrySink::activate_recording() {
        if (is_recording())
            return true;
        std::lock_guard lifecycle(lifecycle_);
        std::lock_guard lock(mutex_);
        if (!state_.active || is_recording())
            return is_recording();
        try {
            if (!config_.max_queue_size || config_.max_queue_bytes < sizeof(Record) + 128)
                throw std::invalid_argument("Telemetry queue cannot hold the terminal record");
            fs::create_directories(media_dir_);
            wal_.open(fs::native_path(wal_path_), std::ios::binary | std::ios::noreplace);
            if (!wal_)
                throw std::ios_base::failure("Cannot create telemetry WAL");
            // Merge the fixed loss ring with infrequent eval records only once, on attachment.
            if (!queue_.empty()) {
                if (auto* meta = std::get_if<Metadata>(&queue_.front().payload)) {
                    if (!state_.origin_project_uuid.empty())
                        meta->fields["originProjectUuid"] = state_.origin_project_uuid;
                    if (!state_.origin_commit_uuid.empty())
                        meta->fields["originCommitUuid"] = state_.origin_commit_uuid;
                    bytes_ -= queue_.front().bytes;
                    queue_.front().bytes = sizeof(Record) + footprint(meta->fields);
                    bytes_ += queue_.front().bytes;
                    if (bytes_ + sizeof(Record) + 128 > config_.max_queue_bytes)
                        throw std::length_error("Telemetry metadata exceeds queue capacity");
                }
            }
            started_ = true;
            for (size_t i = losses_ - std::min(losses_, history_.size()); i < losses_; ++i) {
                const auto& loss = history_[i % history_.size()];
                if (push_locked(loss.step, loss.ms, loss, 0))
                    queue_.back().epoch = loss.epoch;
            }
            if (losses_)
                std::ranges::stable_sort(queue_, {}, &Record::epoch);
            writer_ = std::thread(&TrainingTelemetrySink::writer_loop, this);
            recording_ = true;
            return true;
        } catch (...) {
            started_ = state_.active = false;
            state_.degraded = true;
            return false;
        }
    }

    int64_t TrainingTelemetrySink::elapsed_wall_ms() const noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_).count();
    }

    TelemetrySinkSnapshot TrainingTelemetrySink::snapshot() const {
        std::lock_guard lock(mutex_);
        auto result = state_;
        result.recording = is_recording();
        return result;
    }

    bool TrainingTelemetrySink::flush(std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex_);
        if (!started_)
            return !state_.degraded;
        const auto target = submitted_;
        if (!drained_.wait_for(lock, timeout, [&] { return failed_ || processed_ >= target; }))
            state_.degraded = true;
        return !state_.degraded;
    }

    void TrainingTelemetrySink::finish(std::string_view status) {
        std::lock_guard lifecycle(lifecycle_);
        {
            std::lock_guard lock(mutex_);
            state_.active = false;
            if (recording_.exchange(false)) {
                queue_.push_back({state_.last_step, elapsed_wall_ms(), epoch(), 0, Finish{std::string(status.substr(0, 64))}});
                ++submitted_;
                ready_.notify_one();
            }
        }
        if (writer_.joinable()) {
            if (!flush()) {
                std::lock_guard lock(mutex_);
                // On timeout, drain only the terminal slot after the current I/O returns.
                while (!failed_ && queue_.size() > 1) {
                    bytes_ -= queue_.front().bytes;
                    queue_.pop_front();
                    ++state_.dropped_records;
                    ++processed_;
                }
            }
            writer_.join();
        }
    }

    bool TrainingTelemetrySink::enqueue(int step, int64_t ms, Payload payload, size_t bytes) {
        std::lock_guard lock(mutex_);
        return push_locked(step, ms, std::move(payload), bytes);
    }

    bool TrainingTelemetrySink::push_locked(int step, int64_t ms, Payload payload, size_t bytes) {
        if (!state_.active)
            return false;
        step = std::max(0, step);
        state_.last_step = std::max(state_.last_step, step);
        // Reserve the terminal record and leave room for an event during a scalar burst.
        const bool scalar = std::holds_alternative<ScalarBatch>(payload);
        const size_t reserve = 1 + scalar;
        bytes += sizeof(Record);
        const auto full = [&] {
            return queue_.size() + reserve >= config_.max_queue_size ||
                   bytes + reserve * (sizeof(Record) + 128) > config_.max_queue_bytes - bytes_;
        };
        if (!started_) {
            if (!std::holds_alternative<Evaluation>(payload) &&
                !std::holds_alternative<Metadata>(payload))
                return false;
            // Keep the initial metadata at the front of the standby ring.
            while (!queue_.empty() && (queue_.size() >= 17 || full())) {
                auto it = queue_.begin();
                if (std::holds_alternative<Metadata>(it->payload) && ++it == queue_.end())
                    break;
                bytes_ -= it->bytes;
                queue_.erase(it);
                --submitted_;
            }
        }
        if (full()) {
            ++state_.dropped_records;
            return false;
        }
        queue_.push_back({step, ms < 0 ? elapsed_wall_ms() : ms, epoch(), bytes, std::move(payload)});
        bytes_ += bytes;
        ++submitted_;
        if (is_recording())
            ready_.notify_one();
        return true;
    }

    bool TrainingTelemetrySink::metadata_locked(Json params, Json dataset, Json system) {
        Json fields = {{"runName", state_.run_name}, {"trainingTitle", state_.training_title},
                       {"originProjectUuid", state_.origin_project_uuid}, {"originCommitUuid", state_.origin_commit_uuid},
                       {"datasetFingerprint", state_.dataset_fingerprint}};
        std::erase_if(fields.get_ref<Json::object_t&>(), [](const auto& pair) { return pair.second == ""; });
        fields["hparams"] = std::move(params);
        fields["datasetInfo"] = std::move(dataset);
        fields["systemInfo"] = std::move(system);
        const auto bytes = footprint(fields);
        return push_locked(0, -1, Metadata{std::move(fields)}, bytes);
    }

    bool TrainingTelemetrySink::record_meta(Json params, Json dataset, Json system) {
        std::lock_guard lock(mutex_);
        return metadata_locked(std::move(params), std::move(dataset), std::move(system));
    }

    void TrainingTelemetrySink::set_origin_project_identity(std::string project, std::string commit) {
        std::lock_guard lock(mutex_);
        if (!state_.active || (project == state_.origin_project_uuid && commit == state_.origin_commit_uuid))
            return;
        state_.origin_project_uuid = std::move(project);
        state_.origin_commit_uuid = std::move(commit);
        if (!started_)
            return; // The writer uses the latest identity at activation.
        metadata_locked(Json::object(), Json::object(), Json::object());
    }

    bool TrainingTelemetrySink::record_hparams_patch(Json patch) {
        return patch.is_object() && !patch.empty() && activate_recording() &&
               record_meta(std::move(patch), Json::object());
    }

    bool TrainingTelemetrySink::record_scalar(std::string tag, int step, double value, int64_t ms) {
        return !tag.empty() && std::isfinite(value) && activate_recording() &&
               record_scalars(step, {{std::move(tag), value}}, ms);
    }

    bool TrainingTelemetrySink::record_scalars(int step, TelemetryScalars values, int64_t ms, bool sample_host) {
        std::erase_if(values, [](const auto& v) { return v.first.empty() || !std::isfinite(v.second); });
        std::optional<float> total_loss;
        size_t bytes = values.capacity() * sizeof(TelemetryScalars::value_type);
        for (const auto& [tag, val] : values) {
            bytes += tag.capacity();
            if (tag == "train/loss_total")
                total_loss = static_cast<float>(val);
        }
        if (total_loss) {
            std::lock_guard lock(mutex_);
            if (state_.active && step > last_history_step_) {
                last_history_step_ = step;
                history_[losses_++ % history_.size()] = Loss{step, *total_loss, ms < 0 ? elapsed_wall_ms() : ms, epoch()};
            }
        }
        return !values.empty() && enqueue(step, ms, ScalarBatch{std::move(values), sample_host}, bytes);
    }

    bool TrainingTelemetrySink::record_event(int step, std::string kind, std::string label,
                                              std::string severity, Json metadata, int64_t ms) {
        if (kind.empty() || !activate_recording())
            return false;
        if (!metadata.is_object())
            metadata = Json::object();
        const auto bytes = kind.capacity() + label.capacity() + severity.capacity() + footprint(metadata);
        return enqueue(step, ms, Event{std::move(kind), std::move(label), std::move(severity), std::move(metadata)}, bytes);
    }

    void TrainingTelemetrySink::prepare_image_output(const std::filesystem::path& path) {
        std::error_code ec;
        if (fs::hard_link_count(path, ec) > 1 && !ec)
            fs::remove(path);
    }

    bool TrainingTelemetrySink::record_media(std::string kind, int step, std::string camera, std::string tag,
                                              const std::filesystem::path& path, Json metrics, int64_t ms) {
        if (path.empty() || !activate_recording())
            return false;
        auto file = core::path_to_utf8(path);
        const auto bytes = kind.capacity() + camera.capacity() + tag.capacity() + file.capacity() + footprint(metrics);
        return enqueue(step, ms, Media{std::move(kind), std::move(camera), std::move(tag), std::move(file), std::move(metrics)}, bytes);
    }

    void TrainingTelemetrySink::record_loss(int step, float value, int64_t ms) {
        std::lock_guard lock(mutex_);
        if (!state_.active)
            return;
        const Loss sample{step, value, ms, epoch()};
        if (step > last_history_step_) {
            last_history_step_ = step;
            history_[losses_++ % history_.size()] = sample;
        }
        if (started_)
            push_locked(step, ms, sample, 0);
        else
            state_.last_step = std::max(step, state_.last_step);
    }

    void TrainingTelemetrySink::record_eval(int step, Json metrics, Json views, int64_t ms) {
        if (metrics.is_object()) {
            const auto get_f = [&](const char* key) -> std::optional<float> {
                auto it = metrics.find(key);
                if (it != metrics.end() && it->is_number()) {
                    const float v = it->get<float>();
                    if (std::isfinite(v))
                        return v;
                }
                return std::nullopt;
            };
            if (const auto psnr = get_f("psnr")) {
                std::lock_guard lock(mutex_);
                if (psnr_history_.empty() || step > psnr_history_.back().first) {
                    if (psnr_history_.size() >= 256)
                        psnr_history_.pop_front();
                    psnr_history_.emplace_back(step, *psnr);
                }
                if (!has_last_eval_ || step >= last_eval_iter_) {
                    has_last_eval_ = true;
                    last_eval_iter_ = step;
                    last_eval_psnr_ = *psnr;
                    last_eval_ssim_ = get_f("ssim").value_or(0.0f);
                }
            }
        }
        const auto bytes = footprint(metrics) + footprint(views);
        enqueue(step, ms, Evaluation{std::move(metrics), std::move(views)}, bytes);
    }

    TelemetryMetricsHistory TrainingTelemetrySink::metrics_history(bool advance_wall_cursor) {
        std::lock_guard lock(mutex_);
        TelemetryMetricsHistory out;
        const size_t n = std::min(losses_, history_.size());
        const size_t start = losses_ > n ? losses_ - n : 0;
        out.loss_history.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& s = history_[(start + i) % history_.size()];
            out.loss_history.emplace_back(s.step, s.value);
        }
        out.psnr_history.assign(psnr_history_.begin(), psnr_history_.end());
        out.has_last_eval = has_last_eval_;
        out.last_eval_iter = last_eval_iter_;
        out.last_eval_psnr = last_eval_psnr_;
        out.last_eval_ssim = last_eval_ssim_;
        const double now_s = static_cast<double>(elapsed_wall_ms()) / 1000.0;
        if (advance_wall_cursor) {
            out.wall_seconds = std::max(0.0, now_s - saved_wall_seconds_);
            saved_wall_seconds_ = std::max(saved_wall_seconds_, now_s);
        } else {
            out.wall_seconds = now_s;
        }
        return out;
    }

    void TrainingTelemetrySink::record_camera_diagnostics(int step, Json data, int64_t ms) {
        const auto bytes = footprint(data);
        enqueue(step, ms, Diagnostics{std::move(data)}, bytes);
    }

    void TrainingTelemetrySink::record_histogram(TelemetryHistogramSample h) {
        if (h.tag.empty() || !h.count || h.bins.empty() || h.edges.size() != h.bins.size() + 1)
            return;
        const auto bytes = h.tag.capacity() + (h.bins.capacity() + h.edges.capacity()) * 8;
        const auto step = h.step;
        const auto ms = h.wall_ms;
        enqueue(step, ms, std::move(h), bytes);
    }

    void TrainingTelemetrySink::writer_loop() noexcept {
        try {
            for (;;) {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [&] { return !queue_.empty(); });
                auto record = std::move(queue_.front());
                queue_.pop_front();
                bytes_ -= record.bytes;
                const auto sequence = processed_;
                lock.unlock();
                const bool done = std::holds_alternative<Finish>(record.payload);
                const bool ok = write(record, sequence);
                lock.lock();
                ++processed_;
                if (ok)
                    ++state_.records_written;
                else {
                    ++state_.dropped_records;
                    state_.degraded = true;
                }
                drained_.notify_all();
                if (done)
                    break;
            }
            wal_.close();
        } catch (...) {
            std::lock_guard lock(mutex_);
            failed_ = state_.degraded = true;
            state_.active = recording_ = false;
            state_.dropped_records += submitted_ - processed_;
            drained_.notify_all();
        }
    }

    bool TrainingTelemetrySink::write(Record& r, uint64_t sequence) {
        Json obj = {{"runUuid", run_uuid()}, {"step", r.step}, {"wallMs", r.ms}};
        if (auto* loss = std::get_if<Loss>(&r.payload))
            r.payload = ScalarBatch{{{"train/loss_total", loss->value}}, false};
        if (auto* batch = std::get_if<ScalarBatch>(&r.payload)) {
            auto& values = batch->values;
            if (batch->sample_host) {
                const auto host = core::host_metrics::sample();
                if (host.ram_valid)
                    values.emplace_back("sys/ram_process_mb", host.process_rss_bytes / 1048576.);
                if (host.cpu_valid)
                    values.emplace_back("sys/cpu_pct", host.process_cpu_percent);
            }
            obj["type"] = "scalars";
            for (const auto& [name, value] : values)
                obj["values"][name] = value;
        } else if (auto* m = std::get_if<Metadata>(&r.payload)) {
            obj["type"] = "meta";
            obj.update(m->fields);
            if (config_.system_info && !sequence)
                obj["systemInfo"] = config_.system_info();
        } else if (auto* e = std::get_if<Event>(&r.payload)) {
            obj.update({{"type", "event"}, {"kind", e->kind}, {"label", e->label},
                        {"severity", e->severity}, {"metadata", e->metadata}});
        } else if (auto* v = std::get_if<Evaluation>(&r.payload)) {
            obj.update({{"type", "eval"}, {"metrics", v->metrics}, {"perView", v->views}});
        } else if (auto* h = std::get_if<TelemetryHistogramSample>(&r.payload)) {
            obj.update({{"type", "histogram"}, {"tag", h->tag}, {"min", h->min_val}, {"max", h->max_val},
                        {"mean", h->sum / h->count}, {"count", h->count}, {"bins", h->bins}, {"edges", h->edges}});
        } else if (auto* d = std::get_if<Diagnostics>(&r.payload)) {
            obj.update({{"type", "camera_diagnostics"}, {"diagnostics", d->data}});
        } else if (auto* m = std::get_if<Media>(&r.payload)) {
            const auto source = core::utf8_to_path(m->path);
            if (m->kind != "custom" && source.parent_path() != media_dir_) {
                if (m->kind == "timelapse")
                    core::image_io::wait_for_pending_saves();
                const auto file = media_dir_ / (std::to_string(sequence) + core::path_to_utf8(source.extension()));
                std::error_code ec;
                fs::create_hard_link(source, file, ec);
                if (ec && !fs::copy_file(source, file, ec))
                    return false;
                m->path = core::path_to_utf8(file);
            }
            obj.update({{"type", "media"}, {"kind", m->kind}, {"cameraName", m->camera},
                        {"tag", m->tag}, {"path", m->path}, {"metrics", m->metrics}});
        } else {
            obj.update({{"type", "finish"}, {"status", std::get<Finish>(r.payload).status}});
        }
        wal_ << obj.dump(-1, ' ', false, Json::error_handler_t::replace) << '\n';
        if (!wal_.flush())
            throw std::ios_base::failure("Telemetry WAL write failed");
        return true;
    }
} // namespace lfs::training
