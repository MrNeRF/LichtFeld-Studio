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
            bool allow_proxy;
            std::optional<PackedFisheyeSource> packed;
            bool assume_equirectangular;
            io::video::VideoColorOptions color;
            std::shared_ptr<const io::video::VideoStreamColorTable> resolved_colors;
            bool exact_video_times;
            uint64_t generation, timeline;
        };
        mutable std::mutex mutex;
        std::mutex close_mutex;
        std::condition_variable_any condition;
        std::shared_ptr<const RecordingPlaybackSnapshot> latest = std::make_shared<RecordingPlaybackSnapshot>();
        std::optional<Input> requested_input;
        struct Seek {
            double timestamp;
            bool approximate;
        };
        std::optional<Seek> requested_seek;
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
            state.preview[lens] = rotation == 0 ? rgb : orientPlaybackPreview(rgb, rotation);
            state.source_pts[lens] = frame.source_pts;
            state.source_time_base_num[lens] = frame.source_time_base_num;
            state.source_time_base_den[lens] = frame.source_time_base_den;
        }
        static bool next(std::unique_ptr<Video>& video, std::unique_ptr<RigVideo>& rig,
                         double minimum, RecordingPlaybackSnapshot& state,
                         Clock::time_point deadline = Clock::time_point::max()) {
            if (rig) {
                RigVideoFrame frame;
                if (!rig->next(frame, minimum, deadline))
                    return false;
                fill(frame.cameras[0], 0, state);
                fill(frame.cameras[1], 1, state);
                state.timestamp = frame.timestamp;
                state.pair_skew_ns = frame.pair_skew_ns;
            } else if (video) {
                VideoFrame frame;
                if (!video->next(frame, minimum, deadline))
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
        static std::unique_ptr<Video> openProxyVideo(const std::filesystem::path& path, int width,
                                                     int stream, std::stop_token stop) {
            VideoOptions decode;
            decode.video_stream_index = stream;
            decode.allow_cpu_fallback = true;
            decode.retain_cpu_preview = false;
            return std::make_unique<Video>(path, 2 * width, stop, decode);
        }

        static std::unique_ptr<Video> openDjiScrubProxy(const RecordingMetadata& source, const int width,
                                                        std::stop_token stop) {
            // Validate the side-by-side Avata layout and recording identity.
            if (!source.dji_identity)
                return {};
            auto path = source.source;
            path.replace_extension(".LRF");
            std::error_code ec;
            if (!core::native_fs::is_regular_file(path, ec)) {
                path.replace_extension(".lrf");
                if (!core::native_fs::is_regular_file(path, ec))
                    return {};
            }
            const auto proxy = readRecordingMetadata(path, CameraVendor::DJI, stop);
            if (!proxy.dji_identity || proxy.dji_identity->serial != source.dji_identity->serial)
                return {};
            const auto original_clock = source.dji_identity->clip_timestamp_us;
            const auto proxy_clock = proxy.dji_identity->clip_timestamp_us;
            // This proxy starts one original frame later on verified 50 fps clips.
            if (proxy_clock < original_clock || proxy_clock - original_clock > 40'000)
                return {};
            const auto& tracks = proxy.report.at("video_tracks");
            if (tracks.size() != 1)
                return {};
            const auto& track = tracks[0];
            const int height = track.at("height").get<int>();
            const double duration = track.at("duration_seconds").get<double>();
            if (height <= 0 || height > 1024 || track.at("width").get<int>() != 2 * height ||
                duration <= 0.0 || track.value("hdr", false) ||
                !std::ranges::all_of(source.report.at("video_tracks"), [&](const auto& reference) {
                    return std::abs(duration - reference.at("duration_seconds").template get<double>()) <= 0.04;
                }))
                return {};
            return openProxyVideo(path, width, track.at("stream_index").get<int>(), stop);
        }

        // X6 LRV uses a single side-by-side stream, with the original second
        // lens on the left. Only use it when the embedded recording identity
        // and timing agree. An arbitrary neighbouring movie is not a proxy.
        static std::unique_ptr<Video> openPlaybackProxy(const RecordingMetadata& source,
                                                        const int width, std::stop_token stop) {
            if (source.detected_vendor == CameraVendor::DJI) {
                try {
                    return openDjiScrubProxy(source, width, stop);
                } catch (const std::exception& error) {
                    LOG_DEBUG("DJI recording playback proxy unavailable: {}", error.what());
                    return {};
                }
            }
            if (!source.insta360 || !source.insta360->maker)
                return {};
            const auto& original = *source.insta360->maker;
            if (original.camera_type != "Insta360 X6" ||
                !original.creation_time_raw || !original.first_frame_timestamp_raw)
                return {};
            const auto filename = core::path_to_utf8(source.source.filename());
            const auto lens_tag = filename.rfind("_00_");
            if (!filename.starts_with("VID_") || lens_tag == std::string::npos)
                return {};
            auto proxy_name = filename.substr(4, lens_tag - 4) + "_01_" + filename.substr(lens_tag + 4);
            const auto path = source.source.parent_path() / core::utf8_to_path("LRV_" + proxy_name).replace_extension(".lrv");
            std::error_code ec;
            if (!core::native_fs::is_regular_file(path, ec))
                return {};
            try {
                const auto proxy = readRecordingMetadata(path, CameraVendor::Insta360, stop);
                if (!proxy.insta360 || !proxy.insta360->maker)
                    return {};
                const auto& maker = *proxy.insta360->maker;
                if (maker.camera_type != original.camera_type ||
                    maker.creation_time_raw != original.creation_time_raw ||
                    maker.first_frame_timestamp_raw != original.first_frame_timestamp_raw)
                    return {};
                const auto& tracks = proxy.report.at("video_tracks");
                if (tracks.size() != 1)
                    return {};
                const auto& track = tracks[0];
                const auto& original_tracks = source.report.at("video_tracks");
                if (track.at("width") != 2048 || track.at("height") != 1024 ||
                    !std::ranges::all_of(original_tracks, [&](const auto& reference) {
                        return track.at("time_base") == reference.at("time_base") &&
                               track.at("average_frame_rate") == reference.at("average_frame_rate") &&
                               track.at("duration_seconds") == reference.at("duration_seconds");
                    }))
                    return {};

                return openProxyVideo(path, width, track.at("stream_index").get<int>(), stop);
            } catch (const std::exception& error) {
                LOG_DEBUG("Recording playback proxy unavailable: {}", error.what());
                return {};
            }
        }

        static bool nextProxy(Video& video, const double minimum, RecordingPlaybackSnapshot& state, bool reverse_lenses,
                              Clock::time_point deadline = Clock::time_point::max()) {
            VideoFrame frame;
            if (!video.next(frame, minimum, deadline))
                return false;
            if (frame.rgb.ndim() != 3 || frame.rgb.shape()[2] != 3 ||
                frame.rgb.shape()[0] == 0 || frame.rgb.shape()[1] != frame.rgb.shape()[0] * 2) {
                throw std::runtime_error("Recording playback proxy frame dimensions are invalid");
            }
            auto views = splitPackedFisheye(frame.rgb, PackedFisheyeLayout::SideBySide, reverse_lenses);
            for (size_t lens = 0; lens < 2; ++lens) {
                auto image = views[lens].contiguous();
                state.preview[lens] = frame.display_rotation == 0 ? std::move(image)
                                                                  : orientPlaybackPreview(image, frame.display_rotation);
                state.source_pts[lens] = frame.source_pts;
                state.source_time_base_num[lens] = frame.source_time_base_num;
                state.source_time_base_den[lens] = frame.source_time_base_den;
            }
            state.timestamp = frame.timestamp;
            state.pair_skew_ns = 0;
            state.error.clear();
            state.loading = false;
            state.finished = false;
            state.running = true;
            return true;
        }

        void run(std::stop_token stop) {
            std::unique_ptr<Video> video;
            std::unique_ptr<RigVideo> rig;
            std::unique_ptr<Video> proxy;
            bool proxy_scrub_only = false;
            bool panorama = false;
            bool current_from_proxy = false;
            RecordingPlaybackSnapshot current;
            std::optional<RecordingPlaybackSnapshot> pending;
            uint64_t input_generation = 0, input_timeline = 0;
            bool ready = false, playing = false, finished = false;
            bool interactive_preview = false;
            Clock::time_point epoch{};
            double source_epoch = 0;
            for (;;) {
                std::optional<Input> input;
                std::optional<Seek> seek;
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
                    proxy.reset();
                    proxy_scrub_only = current_from_proxy = false;
                    panorama = false;
                    pending.reset();
                    ready = false;
                    playing = false;
                    finished = false;
                    input_generation = input->generation;
                    interactive_preview = input->allow_proxy;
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
                        const auto metadata = readRecordingMetadata(playback_path, input->vendor, stop, input->packed,
                                                                    input->assume_equirectangular);
                        const auto& tracks = metadata.report.at("video_tracks");
                        const bool dual_image_sequence =
                            metadata.report.value("input_kind", "") == "dual_image_sequence";
                        const bool dual_self_calib =
                            metadata.report.value("self_calibration_supported", false);
                        if (tracks.empty() || tracks.size() > 2 ||
                            (tracks.size() == 2 && metadata.detected_vendor == CameraVendor::Auto &&
                             !dual_image_sequence && !dual_self_calib && !metadata.packed_fisheye))
                            throw std::runtime_error("Recording does not identify one camera or a supported two-lens input");
                        current.lens_count = tracks.size();
                        for (size_t i = 0; i < current.lens_count; ++i)
                            current.stream_indices[i] = tracks[i].at("stream_index").get<int>();
                        VideoOptions decode;
                        decode.decoder = VideoDecoder::Auto;
                        decode.allow_cpu_fallback = true;
                        decode.color = input->color;
                        decode.resolved_colors =
                            input->resolved_colors
                                ? input->resolved_colors
                                : std::make_shared<const io::video::VideoStreamColorTable>(
                                      io::video::buildVideoStreamColorTable(metadata.stream_hdr_formats, input->color));
                        decode.retain_cpu_preview = !interactive_preview;
                        decode.preview_max_width = input->width;
                        if (current.lens_count == 1) {
                            decode.video_stream_index = current.stream_indices[0];
                            panorama = metadata.report.value("equirectangular_tracking", false);
                            decode.use_demux_timeline = panorama || input->exact_video_times;
                            video = std::make_unique<Video>(playback_path, input->width, stop, decode);
                            current.duration = video->duration();
                        } else {
                            const bool any_hdr_or_transformed = std::ranges::any_of(tracks, [&](const auto& track) {
                                if (track.value("hdr", false))
                                    return true;
                                const auto track_path = recordingTrackPath(track, playback_path);
                                const int stream_idx = track.value("stream_index", -1);
                                const auto it = metadata.stream_hdr_formats.find(
                                    io::video::VideoColorStreamKey::make(track_path, stream_idx));
                                const auto source_color = it != metadata.stream_hdr_formats.end()
                                                              ? it->second
                                                              : io::video::VideoSourceColor{};
                                return io::video::resolveVideoColor(input->color, source_color).operation !=
                                       io::video::ResolvedVideoColor::Operation::Identity;
                            });
                            if (!input->packed && input->allow_proxy && !any_hdr_or_transformed)
                                proxy = openPlaybackProxy(metadata, input->width, stop);
                            proxy_scrub_only = proxy && metadata.detected_vendor == CameraVendor::DJI;
                            RigVideoOptions options;
                            options.processing_width_per_camera = input->width;
                            options.decoding = decode;
                            if (input->packed) {
                                options.packed_layout = input->packed->layout;
                                options.reverse_packed_lenses = input->packed->reverse_lenses;
                            }
                            configureRecordingRigInputs(options, metadata, playback_path);
                            rig = std::make_unique<RigVideo>(std::move(options), stop);
                            current.duration = std::min(tracks[0].value("duration_seconds", 0.0), tracks[1].value("duration_seconds", 0.0));
                        }
                        if (!std::isfinite(current.duration) || current.duration < 0)
                            current.duration = 0;
                        if (proxy && !proxy_scrub_only) {
                            try {
                                if (!nextProxy(*proxy, 0.0, current, true))
                                    proxy.reset();
                            } catch (const std::exception& error) {
                                LOG_DEBUG("Recording playback proxy unavailable: {}", error.what());
                                proxy.reset();
                            }
                        }
                        current_from_proxy = proxy && !proxy_scrub_only;
                        if (!current_from_proxy && !next(video, rig, 0.0, current))
                            throw std::runtime_error("Recording has no decodable camera frame");
                        current.paused = true;
                        ready = true;
                    } catch (const std::exception& error) {
                        LOG_WARN("Failed to open recording playback: {}", error.what());
                        video.reset();
                        rig.reset();
                        proxy.reset();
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
                        const double target = !panorama && current.duration > 0
                                                  ? std::min(seek->timestamp, current.duration)
                                                  : seek->timestamp;
                        const auto deadline = seek->approximate ? Clock::now() + std::chrono::milliseconds(25)
                                                                : Clock::time_point::max();
                        auto selected = current;
                        // Nearby forward requests can consume the open decoder's
                        // frames. Backward requests and jumps reposition it.
                        const double advance = target - current.timestamp;
                        const bool decode_forward = !had_prefetched_frame && current.error.empty() &&
                                                    !current.finished && advance > 0.0 && advance <= 0.25;
                        bool use_proxy = false;
                        if (proxy && (!proxy_scrub_only || seek->approximate)) {
                            try {
                                if (!current_from_proxy || !decode_forward)
                                    proxy->seek(target);
                                use_proxy = nextProxy(*proxy, target, selected, !proxy_scrub_only, deadline);
                            } catch (const std::exception& error) {
                                LOG_DEBUG("Recording playback proxy seek failed: {}", error.what());
                                proxy.reset();
                            }
                        }
                        const bool current_frame_matches = !current_from_proxy && current.error.empty() &&
                                                           std::abs(target - current.timestamp) <= 1e-6;
                        if (!use_proxy && !current_frame_matches && (current_from_proxy || !decode_forward)) {
                            if (rig)
                                rig->seek(target);
                            else if (panorama)
                                video->seekForTarget(std::numeric_limits<double>::infinity(), target);
                            else
                                video->seek(target);
                        }
                        if (!use_proxy && !current_frame_matches && !next(video, rig, target, selected, deadline)) {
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
                        current_from_proxy = use_proxy;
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
                        if (generation != input_generation || closed)
                            continue;
                        const bool current_seek = timeline == input_timeline;
                        if (!current_seek && !(seek->approximate && requested_seek &&
                                               requested_seek->approximate && current.error.empty()))
                            continue;
                        if (finished && current_seek)
                            requested_play = false;
                        publish_locked(current);
                        if (current_seek) {
                            settled_timeline = timeline;
                            settled_seek_revision = latest->revision;
                        }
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
                    bool used_proxy = false;
                    try {
                        double minimum = current.timestamp + 1e-9;
                        auto decode_deadline = Clock::time_point::max();
                        if (interactive_preview) {
                            // Drop stale presentation frames before converting pixels,
                            // but bound catch-up and decode wait so slow decoders stay
                            // responsive to pause and seek requests.
                            constexpr double max_preview_delay = 0.08;
                            constexpr double max_catchup_step = 0.5;
                            const auto now = Clock::now();
                            const double wall_time = std::chrono::duration<double>(now - epoch).count();
                            const double target_time = source_epoch + wall_time - max_preview_delay;
                            if (target_time > current.timestamp + max_catchup_step) {
                                epoch = now;
                                source_epoch = current.timestamp;
                                minimum = current.timestamp + 1e-9;
                            } else {
                                minimum = std::max(minimum, target_time);
                            }
                            if (!panorama && current.duration > 0.0 && minimum >= current.duration - max_preview_delay)
                                minimum = current.timestamp + 1e-9;
                            decode_deadline = now + std::chrono::milliseconds(100);
                        }
                        if (proxy && !proxy_scrub_only) {
                            try {
                                if (!current_from_proxy)
                                    proxy->seek(current.timestamp);
                                used_proxy = nextProxy(*proxy, minimum, decoded, true, decode_deadline);
                            } catch (const std::exception& error) {
                                LOG_DEBUG("Recording playback proxy decode failed: {}", error.what());
                                proxy.reset();
                            }
                        }
                        ok = used_proxy;
                        if (!ok) {
                            if (current_from_proxy)
                                rig->seek(current.timestamp);
                            ok = next(video, rig, minimum, decoded, decode_deadline);
                        }
                        current_from_proxy = used_proxy;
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
    void RecordingPlayback::open(const std::filesystem::path& requested_video, CameraVendor vendor, int width, const bool allow_proxy) {
        open(requested_video, vendor, width, allow_proxy, std::nullopt);
    }

    void RecordingPlayback::open(const std::filesystem::path& requested_video, CameraVendor vendor, int width, const bool allow_proxy,
                                 std::optional<PackedFisheyeSource> packed, const bool assume_equirectangular,
                                 io::video::VideoColorOptions color,
                                 std::shared_ptr<const io::video::VideoStreamColorTable> resolved_colors,
                                 const bool exact_video_times) {
        if (requested_video.empty() || width <= 0 || width > 4096)
            throw std::invalid_argument("Invalid playback input");
        cameraVendorName(vendor);
        io::video::validateVideoColorOptions(color);
        std::filesystem::path video = requested_video;
        std::error_code resolve_ec;
        if (lfs::core::native_fs::is_directory(video, resolve_ec)) {
            if (const auto resolved = lfs::core::resolve_slam_capture_path(video); resolved && *resolved != video)
                video = *resolved;
        }
        color = color.forPath(video);
        auto& d = *impl_;
        {
            std::lock_guard lock(d.mutex);
            if (d.closed)
                throw std::runtime_error("Playback object is closed");
            ++d.generation;
            ++d.timeline;
            d.requested_input = Impl::Input{
                video, vendor, width, allow_proxy, packed, assume_equirectangular, std::move(color),
                std::move(resolved_colors), exact_video_times, d.generation, d.timeline};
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
                d.requested_seek = Impl::Seek{0.0, false};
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
    void RecordingPlayback::seek(double timestamp, const bool approximate) {
        if (!std::isfinite(timestamp) || timestamp < 0)
            throw std::invalid_argument("Invalid playback timestamp");
        auto& d = *impl_;
        {
            std::lock_guard lock(d.mutex);
            if (d.closed || (!d.latest->loading && !d.latest->lens_count))
                throw std::runtime_error("Open a recording before seeking");
            d.requested_seek = Impl::Seek{timestamp, approximate};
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
