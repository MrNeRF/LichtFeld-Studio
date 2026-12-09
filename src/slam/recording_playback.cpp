/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "preview.hpp"
#include "recording_metadata.hpp"
#include "rig_video.hpp"
#include "video.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/slam_capture_path.hpp>
#include <mutex>
#include <optional>
#include <slam/recording_playback.hpp>
#include <stdexcept>
#include <thread>

namespace lfs::slam {
    struct RecordingPlayback::Impl {
        using Clock = std::chrono::steady_clock;
        struct Input {
            std::filesystem::path path;
            CameraVendor vendor;
            int width;
            uint64_t generation, timeline;
        };
        mutable std::mutex mutex;
        std::mutex close_mutex;
        std::condition_variable_any condition;
        std::shared_ptr<const RecordingPlaybackSnapshot> latest = std::make_shared<RecordingPlaybackSnapshot>();
        std::optional<Input> requested_input;
        std::optional<double> requested_seek;
        uint64_t generation = 0, timeline = 0;
        uint64_t settled_timeline = 0, settled_seek_revision = 0;
        bool closed = false, requested_play = false;
        std::function<void()> on_update;
        // Start in the constructor body, after every field is initialized.
        std::jthread worker;

        explicit Impl(std::function<void()> callback) : on_update(std::move(callback)) {
            worker = std::jthread([this](std::stop_token stop) { run(stop); });
        }
        ~Impl() { close(); }
        void notify() noexcept {
            condition.notify_all();
            if (on_update) {
                try {
                    on_update();
                } catch (const std::exception& error) {
                    LOG_WARN("Recording playback redraw callback failed: {}", error.what());
                } catch (...) {
                    LOG_WARN("Recording playback redraw callback failed with unknown exception");
                }
            }
        }
        // The caller owns mutex. No callback or nested lock occurs here.
        void publish_locked(RecordingPlaybackSnapshot state) {
            state.revision = latest->revision + 1;
            latest = std::make_shared<const RecordingPlaybackSnapshot>(std::move(state));
        }
        static void fill(const VideoFrame& frame, size_t lens, RecordingPlaybackSnapshot& state, int rotation = 0) {
            const auto& rgb = frame.preview_rgb.is_valid() ? frame.preview_rgb : frame.rgb;
            if (!rgb.is_valid())
                throw std::runtime_error("Decoded camera image is unavailable");
            state.preview[lens] = orientPlaybackPreview(rgb, rotation);
            state.source_pts[lens] = frame.source_pts;
            state.source_time_base_num[lens] = frame.source_time_base_num;
            state.source_time_base_den[lens] = frame.source_time_base_den;
        }
        static bool next(std::unique_ptr<Video>& video, std::unique_ptr<RigVideo>& rig,
                         double minimum, RecordingPlaybackSnapshot& state) {
            if (rig) {
                RigVideoFrame frame;
                if (!rig->next(frame, minimum))
                    return false;
                fill(frame.cameras[0], 0, state);
                fill(frame.cameras[1], 1, state);
                state.timestamp = frame.timestamp;
                state.pair_skew_ns = frame.pair_skew_ns;
            } else if (video) {
                VideoFrame frame;
                if (!video->next(frame, minimum))
                    return false;
                fill(frame, 0, state, frame.display_rotation);
                state.timestamp = frame.timestamp;
            } else
                return false;
            state.error.clear();
            state.loading = false;
            state.finished = false;
            state.running = true;
            return true;
        }
        void run(std::stop_token stop) {
            std::unique_ptr<Video> video;
            std::unique_ptr<RigVideo> rig;
            RecordingPlaybackSnapshot current;
            std::optional<RecordingPlaybackSnapshot> pending;
            uint64_t input_generation = 0, input_timeline = 0;
            bool ready = false, playing = false, finished = false;
            Clock::time_point epoch{};
            double source_epoch = 0;
            for (;;) {
                std::optional<Input> input;
                std::optional<double> seek;
                bool transition = false;
                {
                    std::unique_lock lock(mutex);
                    condition.wait(lock, stop, [&] {
                        return closed || requested_input || requested_seek || requested_play != playing ||
                               (playing && ready && !finished);
                    });
                    if (closed || stop.stop_requested())
                        return;
                    if (requested_input) {
                        input = std::move(requested_input);
                        requested_input.reset();
                    } else if (requested_seek) {
                        seek = requested_seek;
                        requested_seek.reset();
                        input_timeline = timeline;
                    } else if (requested_play != playing) {
                        playing = requested_play;
                        transition = true;
                    }
                }
                if (input) {
                    video.reset();
                    rig.reset();
                    pending.reset();
                    ready = false;
                    playing = false;
                    finished = false;
                    input_generation = input->generation;
                    input_timeline = input->timeline;
                    current = {};
                    try {
                        std::filesystem::path playback_path = input->path;
                        std::error_code dir_ec;
                        if (lfs::core::native_fs::is_directory(playback_path, dir_ec)) {
                            const auto discovered = lfs::core::discover_slam_video_files(playback_path);
                            if (!discovered.empty())
                                playback_path = discovered.front();
                        }
                        const auto metadata = readRecordingMetadata(playback_path, input->vendor, stop);
                        const auto& tracks = metadata.report.at("video_tracks");
                        const bool dual_image_sequence =
                            metadata.report.value("input_kind", "") == "dual_image_sequence";
                        const bool dual_self_calib =
                            metadata.report.value("self_calibration_supported", false);
                        if (tracks.empty() || tracks.size() > 2 ||
                            (tracks.size() == 2 && metadata.detected_vendor == CameraVendor::Auto &&
                             !dual_image_sequence && !dual_self_calib))
                            throw std::runtime_error("Recording does not identify one camera or a supported two-lens input");
                        current.lens_count = tracks.size();
                        for (size_t i = 0; i < tracks.size(); ++i)
                            current.stream_indices[i] = tracks[i].at("stream_index").get<int>();
                        VideoOptions decode;
                        decode.decoder = VideoDecoder::Auto;
                        decode.allow_cpu_fallback = true;
                        decode.retain_cpu_preview = true;
                        decode.preview_max_width = input->width;
                        if (tracks.size() == 1) {
                            decode.video_stream_index = current.stream_indices[0];
                            video = std::make_unique<Video>(playback_path, input->width, stop, decode);
                            current.duration = video->duration();
                        } else {
                            RigVideoOptions options;
                            options.processing_width_per_camera = input->width;
                            options.decoding = decode;
                            for (size_t i = 0; i < 2; ++i) {
                                options.cameras[i].path = playback_path;
                                options.cameras[i].video_stream_index = current.stream_indices[i];
                                // Metadata has already been inspected. Display only needs the
                                // original container clocks; it never consumes IMU data.
                                options.cameras[i].metadata_format = RigMetadataFormat::None;
                            }
                            rig = std::make_unique<RigVideo>(std::move(options), stop);
                            current.duration = std::min(tracks[0].value("duration_seconds", 0.0), tracks[1].value("duration_seconds", 0.0));
                        }
                        if (!std::isfinite(current.duration) || current.duration < 0)
                            current.duration = 0;
                        if (!next(video, rig, 0.0, current))
                            throw std::runtime_error("Recording has no decodable camera frame");
                        current.paused = true;
                        ready = true;
                    } catch (const std::exception& error) {
                        LOG_WARN("Failed to open recording playback: {}", error.what());
                        video.reset();
                        rig.reset();
                        current = {};
                        current.error = error.what();
                        current.finished = true;
                    }
                    {
                        std::lock_guard lock(mutex);
                        if (generation != input_generation || timeline != input_timeline || closed)
                            continue;
                        if (!ready)
                            requested_play = false;
                        publish_locked(current);
                    }
                    notify();
                    continue;
                }
                if (seek) {
                    const bool had_prefetched_frame = pending.has_value();
                    pending.reset();
                    playing = false;
                    finished = false;
                    try {
                        if (!ready)
                            throw std::runtime_error("Open a recording before seeking");
                        const double target = current.duration > 0 ? std::min(*seek, current.duration) : *seek;
                        auto selected = current;
                        const bool current_frame_matches = current.error.empty() &&
                                                           std::abs(target - current.timestamp) <= 1e-6;
                        // Reuse the decoder for nearby forward requests; jumps and
                        // backward requests still need a container seek.
                        const double advance = target - current.timestamp;
                        const bool decode_forward = !had_prefetched_frame && current.error.empty() && !current.finished &&
                                                    advance > 0.0 && advance <= 0.25;
                        if (!current_frame_matches && !decode_forward) {
                            if (rig)
                                rig->seek(target);
                            else
                                video->seek(target);
                        }
                        if (!current_frame_matches && !next(video, rig, target, selected)) {
                            // The duration is the end of the final frame, not
                            // its presentation timestamp. At the slider's end
                            // retain that last frame rather than report an error.
                            const double tail = std::max(0.0, target - 1.0);
                            if (rig)
                                rig->seek(tail);
                            else
                                video->seek(tail);
                            bool found = false;
                            auto candidate = current;
                            while (!stop.stop_requested() && next(video, rig, 0.0, candidate)) {
                                selected = candidate;
                                found = true;
                            }
                            if (!found)
                                throw std::runtime_error("Seek target has no decodable camera frame");
                            selected.finished = true;
                            selected.running = false;
                            finished = true;
                        }
                        selected.error.clear();
                        current = std::move(selected);
                        current.paused = true;
                    } catch (const std::exception& error) {
                        LOG_WARN("Recording playback seek failed: {}", error.what());
                        current.error = error.what();
                        current.paused = true;
                        std::lock_guard lock(mutex);
                        if (generation == input_generation && timeline == input_timeline)
                            requested_play = false;
                    }
                    {
                        std::lock_guard lock(mutex);
                        if (generation != input_generation || timeline != input_timeline || closed)
                            continue;
                        if (finished)
                            requested_play = false;
                        publish_locked(current);
                        settled_timeline = timeline;
                        settled_seek_revision = latest->revision;
                    }
                    notify();
                    continue;
                }
                if (transition) {
                    if (playing) {
                        epoch = Clock::now();
                        source_epoch = current.timestamp;
                    }
                    current.paused = !playing;
                    {
                        std::lock_guard lock(mutex);
                        if (generation != input_generation || timeline != input_timeline || closed)
                            continue;
                        if (!ready) {
                            playing = requested_play = false;
                            current.paused = true;
                        }
                        publish_locked(current);
                    }
                    notify();
                    continue;
                }
                if (!pending) {
                    auto decoded = current;
                    bool ok = false;
                    try {
                        ok = next(video, rig, current.timestamp + 1e-9, decoded);
                    } catch (const std::exception& error) {
                        LOG_WARN("Recording playback decode failed: {}", error.what());
                        decoded.error = error.what();
                    }
                    {
                        std::lock_guard lock(mutex);
                        if (generation != input_generation || timeline != input_timeline || closed)
                            continue;
                        if (!ok) {
                            playing = requested_play = false;
                            finished = true;
                            decoded.running = false;
                            decoded.paused = true;
                            decoded.finished = true;
                            current = std::move(decoded);
                            publish_locked(current);
                        }
                    }
                    if (!ok) {
                        notify();
                        continue;
                    }
                    pending = std::move(decoded);
                }
                // One decoded frame/pair can wait here. Publish it only at its
                // source timestamp, and let pause/open/seek interrupt the wait.
                const auto due = epoch + std::chrono::duration_cast<Clock::duration>(
                                             std::chrono::duration<double>(std::max(0.0, pending->timestamp - source_epoch)));
                {
                    std::unique_lock lock(mutex);
                    condition.wait_until(lock, stop, due, [&] {
                        return closed || generation != input_generation || timeline != input_timeline || !requested_play;
                    });
                    if (closed || stop.stop_requested())
                        return;
                    if (generation != input_generation || timeline != input_timeline) {
                        pending.reset();
                        continue;
                    }
                    if (!requested_play)
                        continue;
                    current = std::move(*pending);
                    pending.reset();
                    current.paused = false;
                    publish_locked(current);
                }
                notify();
            }
        }
        void close() {
            std::lock_guard closing(close_mutex);
            {
                std::lock_guard lock(mutex);
                if (closed)
                    return;
                closed = true;
                requested_play = false;
                requested_input.reset();
                requested_seek.reset();
            }
            worker.request_stop();
            condition.notify_all();
            if (worker.joinable())
                worker.join();
            std::lock_guard lock(mutex);
            auto state = *latest;
            state.running = false;
            state.loading = false;
            state.paused = true;
            publish_locked(std::move(state));
        }
    };

    RecordingPlayback::RecordingPlayback(std::function<void()> callback) : impl_(std::make_unique<Impl>(std::move(callback))) {}
    RecordingPlayback::~RecordingPlayback() = default;
    void RecordingPlayback::open(const std::filesystem::path& requested_video, CameraVendor vendor, int width) {
        if (requested_video.empty() || width <= 0 || width > 4096)
            throw std::invalid_argument("Invalid playback input");
        cameraVendorName(vendor);
        std::filesystem::path video = requested_video;
        std::error_code resolve_ec;
        if (lfs::core::native_fs::is_directory(video, resolve_ec)) {
            if (const auto resolved = lfs::core::resolve_slam_capture_path(video); resolved && *resolved != video)
                video = *resolved;
        }
        auto& d = *impl_;
        {
            std::lock_guard lock(d.mutex);
            if (d.closed)
                throw std::runtime_error("Playback object is closed");
            ++d.generation;
            ++d.timeline;
            d.requested_input = Impl::Input{video, vendor, width, d.generation, d.timeline};
            d.settled_timeline = d.timeline;
            d.settled_seek_revision = 0;
            d.requested_seek.reset();
            d.requested_play = false;
            RecordingPlaybackSnapshot state;
            state.loading = true;
            d.publish_locked(std::move(state));
        }
        d.notify();
    }
    void RecordingPlayback::play() {
        auto& d = *impl_;
        {
            std::lock_guard lock(d.mutex);
            if (d.closed)
                throw std::runtime_error("Playback object is closed");
            if (!d.latest->loading && !d.latest->lens_count)
                throw std::runtime_error("Open a recording before playback");
            if (d.latest->finished && d.latest->lens_count) {
                d.requested_seek = 0.0;
                ++d.timeline;
            }
            d.requested_play = true;
        }
        d.notify();
    }
    void RecordingPlayback::pause() {
        auto& d = *impl_;
        {
            std::lock_guard lock(d.mutex);
            if (d.closed)
                return;
            d.requested_play = false;
            auto state = *d.latest;
            state.paused = true;
            d.publish_locked(std::move(state));
        }
        d.notify();
    }
    void RecordingPlayback::seek(double timestamp) {
        if (!std::isfinite(timestamp) || timestamp < 0)
            throw std::invalid_argument("Invalid playback timestamp");
        auto& d = *impl_;
        {
            std::lock_guard lock(d.mutex);
            if (d.closed || (!d.latest->loading && !d.latest->lens_count))
                throw std::runtime_error("Open a recording before seeking");
            d.requested_seek = timestamp;
            ++d.timeline;
        }
        d.notify();
    }
    void RecordingPlayback::stop() { close(); }
    void RecordingPlayback::close() { impl_->close(); }
    bool RecordingPlayback::hasPendingSeek(const uint64_t displayed_revision) const {
        std::lock_guard lock(impl_->mutex);
        return !impl_->closed &&
               (impl_->timeline != impl_->settled_timeline || displayed_revision < impl_->settled_seek_revision);
    }
    std::shared_ptr<const RecordingPlaybackSnapshot> RecordingPlayback::snapshot() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->latest;
    }
} // namespace lfs::slam
