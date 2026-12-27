/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "rig_video.hpp"
#include "dji_wire.hpp"
#include "io/video/ffmpeg_logging.hpp"
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/mathematics.h>
}

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <semaphore>
#include <stdexcept>
#include <tbb/parallel_invoke.h>
#include <tbb/task_arena.h>
#include <thread>
#include <utility>

namespace lfs::slam {
    namespace {
        constexpr int64_t unknown_timestamp = std::numeric_limits<int64_t>::min();

        int64_t checked_add(const int64_t a, const int64_t b) {
            if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) ||
                (b < 0 && a < std::numeric_limits<int64_t>::min() - b))
                throw std::runtime_error("Rig video source clock overflows nanosecond range");
            return a + b;
        }

        int64_t checked_difference(const int64_t a, const int64_t b) {
            if ((b < 0 && a > std::numeric_limits<int64_t>::max() + b) ||
                (b > 0 && a < std::numeric_limits<int64_t>::min() + b))
                throw std::runtime_error("Rig video clock difference overflows nanosecond range");
            return a - b;
        }

        int64_t to_nanoseconds(const int64_t pts, const int32_t numerator,
                               const int32_t denominator) {
            if (pts == unknown_timestamp || numerator <= 0 || denominator <= 0)
                throw std::runtime_error("Rig video requires an original presentation timestamp and valid time base");
            const auto result = av_rescale_q(pts, {numerator, denominator}, {1, 1000000000});
            if (result == unknown_timestamp)
                throw std::runtime_error("Rig video presentation timestamp is outside nanosecond range");
            return result;
        }

        void validate_time(const double timestamp) {
            if (!std::isfinite(timestamp) || timestamp < 0)
                throw std::invalid_argument("Rig video timestamp must be finite and nonnegative");
        }

        uint64_t probe_osmo_djmd_streams(const std::filesystem::path& path) {
            io::video::install_ffmpeg_log_callback();
            std::error_code ec;
            if (path.empty() || !lfs::core::native_fs::is_regular_file(path, ec) || ec)
                return 0;
            AVFormatContext* raw = nullptr;
            if (avformat_open_input(&raw, core::path_to_utf8(path).c_str(), nullptr, nullptr) < 0)
                return 0;
            const auto close_fmt = [](AVFormatContext* ctx) { avformat_close_input(&ctx); };
            const std::unique_ptr<AVFormatContext, decltype(close_fmt)> fmt(raw, close_fmt);

            std::vector<int> djmd_streams;
            for (unsigned i = 0; i < fmt->nb_streams; ++i) {
                const AVStream* s = fmt->streams[i];
                if (s && s->codecpar && s->codecpar->codec_type == AVMEDIA_TYPE_DATA &&
                    s->codecpar->codec_tag == MKTAG('d', 'j', 'm', 'd')) {
                    djmd_streams.push_back(int(i));
                }
            }
            if (djmd_streams.empty())
                return 0;
            std::ifstream file;
            if (!core::open_file_for_read(path, std::ios::binary, file))
                return 0;
            uint64_t valid_count = 0;
            for (const int sidx : djmd_streams) {
                const AVIndexEntry* entry = avformat_index_get_entry(fmt->streams[sidx], 0);
                if (!entry || entry->pos < 0 || entry->size <= 0 || entry->size > 16 * 1024 * 1024)
                    continue;
                std::string buf(static_cast<size_t>(entry->size), '\0');
                file.clear();
                file.seekg(static_cast<std::streamoff>(entry->pos));
                if (!file.read(buf.data(), static_cast<std::streamsize>(buf.size())))
                    continue;
                try {
                    const auto header = dji::field(dji::field(buf, 1).bytes, 1).bytes;
                    const auto schema = dji::field(header, 1).bytes;
                    if (osmo::is_supported_schema(schema))
                        ++valid_count;
                } catch (const std::exception& e) {
                    LOG_DEBUG("Rig video: skipping non-Osmo djmd stream {}: {}", sidx, e.what());
                    continue;
                }
            }
            return valid_count;
        }

        RigMetadataFormat metadata_format(const RigVideoInput& input) {
            if (input.metadata_format != RigMetadataFormat::Auto)
                return input.metadata_format;
            auto extension = input.path.extension().string();
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char c) { return char(std::tolower(c)); });
            if (extension == ".insv")
                return RigMetadataFormat::Insv;
            if (extension == ".osv")
                return RigMetadataFormat::Osmo360;
            if ((extension == ".mp4" || extension == ".mov") && probe_osmo_djmd_streams(input.path) > 0)
                return RigMetadataFormat::Osmo360;
            return RigMetadataFormat::None;
        }

    } // namespace

    std::array<core::Tensor, 2> splitPackedFisheye(
        const core::Tensor& frame, const PackedFisheyeLayout layout, const bool reverse_lenses) {
        const int axis = layout == PackedFisheyeLayout::SideBySide ? 1 : 0;
        if (!frame.is_valid() || (frame.ndim() != 2 && frame.ndim() != 3))
            throw std::invalid_argument("Packed fisheye image must use HW or HWC layout");
        const auto lens_size = packedFisheyeLensSize(frame.size(1), frame.size(0), layout);
        const auto first = reverse_lenses ? lens_size : 0;
        const auto second = reverse_lenses ? 0 : lens_size;
        return {frame.slice(axis, first, first + lens_size), frame.slice(axis, second, second + lens_size)};
    }

    struct RigVideo::Impl {
        RigVideoOptions options;
        std::stop_token stop;
        std::array<std::unique_ptr<Video>, 2> videos;
        RigVideoDiagnostics counters;
        RigRecordingMetadata metadata;
        std::array<int64_t, 2> stream_start_ns{};
        std::array<std::optional<int64_t>, 2> previous_pts_ns;
        std::array<uint64_t, 2> expected_osmo_streams{};
        bool resync_after_seek = false;
        std::chrono::steady_clock::time_point source_epoch{};
        std::mutex metadata_mutex;
        tbb::task_arena pair_decode_arena{2};

        // One outstanding pair at a time. The caller waits for lens 1 even
        // when lens 0 fails, so a seek can never race a previous read.
        std::binary_semaphore start_lens1{0}, done_lens1{0};
        std::function<void()> read_lens1;
        std::jthread lens1_worker;

        ~Impl() {
            if (lens1_worker.joinable()) {
                lens1_worker.request_stop();
                start_lens1.release();
                lens1_worker.join();
            }
        }

        void start_keyframe_worker() {
            lens1_worker = std::jthread([this](std::stop_token shutdown) {
                for (;;) {
                    start_lens1.acquire();
                    if (shutdown.stop_requested())
                        return;
                    read_lens1();
                    read_lens1 = {};
                    done_lens1.release();
                }
            });
        }

        template <typename Read>
        void read_pair(const Read& read) {
            std::array<std::exception_ptr, 2> errors{};
            int device = -1;
            const bool has_cuda = cudaGetDevice(&device) == cudaSuccess && device >= 0;
            const auto read_one = [&](const size_t i) {
                try {
                    if (has_cuda && cudaSetDevice(device) != cudaSuccess)
                        throw std::runtime_error("Cannot select CUDA device for rig video decode");
                    read(i);
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): Captured via std::current_exception() and rethrown after join.
                    errors[i] = std::current_exception();
                }
            };
            if (lens1_worker.joinable()) {
                read_lens1 = [&] { read_one(1); };
                start_lens1.release();
                read_one(0);
                done_lens1.acquire();
            } else {
                pair_decode_arena.execute([&] {
                    tbb::parallel_invoke([&] { read_one(0); }, [&] { read_one(1); });
                });
            }
            for (const auto& error : errors)
                if (error)
                    std::rethrow_exception(error);
        }

        size_t stream_count() const { return options.packed_layout ? 1 : videos.size(); }

        void ingest_metadata(const size_t camera, const VideoMetadataPacket& packet) {
            const std::lock_guard lock(metadata_mutex);
            const auto started = std::chrono::steady_clock::now();
            auto it = std::find_if(metadata.osmo_streams.begin(), metadata.osmo_streams.end(),
                                   [&](const auto& stream) {
                                       return stream.input_camera_index == camera &&
                                              stream.metadata_stream_index == packet.container_stream_index;
                                   });
            auto parsed = osmo::parse(packet.bytes, packet.container_stream_index,
                                      it == metadata.osmo_streams.end() ? nullptr : &it->current_context);
            if (it == metadata.osmo_streams.end()) {
                RigOsmoStream stream;
                stream.input_camera_index = camera;
                stream.metadata_stream_index = packet.container_stream_index;
                stream.first_packet = parsed;
                metadata.osmo_streams.push_back(std::move(stream));
                it = std::prev(metadata.osmo_streams.end());
            }
            it->current_context = parsed;
            if (!parsed.dewarp_profiles.empty())
                it->latest_calibration = parsed;
            ++it->packets_seen;
            it->history.push_back({packet.pts, packet.time_base_num, packet.time_base_den,
                                   std::move(parsed)});
            while (it->history.size() > options.metadata_history_limit) {
                it->history.pop_front();
                ++it->history_evictions;
            }
            it->parse_seconds += std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - started)
                                     .count();
        }

        double camera_offset(const size_t camera) const {
            const auto offset = checked_difference(
                counters.rig_time_origin_ns,
                checked_add(stream_start_ns[camera], counters.source_to_rig_offsets_ns[camera]));
            return double(offset) * 1e-9;
        }

        double camera_timestamp(const size_t camera, const double timestamp) const {
            return std::max(0.0, timestamp + camera_offset(camera));
        }

        void reset_after_seek() {
            previous_pts_ns = {};
            resync_after_seek = true;
            counters.finished = false;
            counters.unequal_end_of_stream = false;
        }
    };

    RigVideo::RigVideo(RigVideoOptions options, const std::stop_token stop)
        : impl_(std::make_unique<Impl>()) {
        auto& d = *impl_;
        d.options = std::move(options);
        d.stop = stop;
        if (stop.stop_requested())
            throw std::runtime_error("Rig video opening cancelled");
        if (d.options.maximum_pair_skew_ns < 0)
            throw std::invalid_argument("Rig video pair tolerance cannot be negative");
        if (d.options.processing_width_per_camera < 0)
            throw std::invalid_argument("Rig video processing width cannot be negative");
        if (d.options.metadata_history_limit == 0 || d.options.metadata_history_limit > 8192)
            throw std::invalid_argument("Rig metadata history requires a bounded limit from 1 to 8192 packets per stream");
        for (const auto& input : d.options.cameras) {
            if (input.path.empty() || input.video_stream_index < 0)
                throw std::invalid_argument("Each rig camera requires a video path and explicit stream index");
        }
        std::error_code ec;
        d.counters.shared_container_clock = lfs::core::native_fs::equivalent(
            d.options.cameras[0].path, d.options.cameras[1].path, ec);
        if (ec)
            throw std::runtime_error("Cannot inspect rig video input paths: " + ec.message());
        const bool same_track = d.counters.shared_container_clock &&
                                d.options.cameras[0].video_stream_index == d.options.cameras[1].video_stream_index;
        if (d.options.packed_layout &&
            (!same_track ||
             d.options.cameras[0].source_to_rig_offset_ns.value_or(0) !=
                 d.options.cameras[1].source_to_rig_offset_ns.value_or(0) ||
             d.options.cameras[0].attitude_stream_index != d.options.cameras[1].attitude_stream_index))
            throw std::invalid_argument("Packed rig lenses require the same video track and clock");
        if (same_track && !d.options.packed_layout)
            throw std::invalid_argument("A rig requires two distinct video tracks, not two copies of the same track");
        if (!d.counters.shared_container_clock &&
            (!d.options.cameras[0].source_to_rig_offset_ns ||
             !d.options.cameras[1].source_to_rig_offset_ns))
            throw std::invalid_argument("Separate rig video files require explicit source-to-rig clock offsets");

        std::array<int64_t, 2> starts_in_rig_clock{};
        for (size_t i = 0; i < d.stream_count(); ++i) {
            const auto& input = d.options.cameras[i];
            d.metadata.formats[i] = metadata_format(input);
            if (d.metadata.formats[i] == RigMetadataFormat::Insv) {
                if (i == 1 && d.counters.shared_container_clock && d.metadata.insv[0])
                    d.metadata.insv[i] = d.metadata.insv[0];
                else
                    d.metadata.insv[i] = std::make_shared<const InsvMetadata>(
                        readInsvMetadata(input.path, {.stop = stop}));
            }
            auto decoding = d.options.decoding;
            decoding.video_stream_index = input.video_stream_index;
            decoding.attitude_stream_index = input.attitude_stream_index;
            if (decoding.keyframes_only && decoding.metadata_callback) {
                decoding.metadata_callback = [this](const VideoMetadataPacket& packet) {
                    const std::lock_guard lock(impl_->metadata_mutex);
                    impl_->options.decoding.metadata_callback(packet);
                };
            }
            const bool metadata_owned_by_first_input = i == 1 && d.counters.shared_container_clock &&
                                                       d.metadata.formats[0] == RigMetadataFormat::Osmo360;
            if (d.metadata.formats[i] == RigMetadataFormat::Osmo360 && !metadata_owned_by_first_input) {
                d.expected_osmo_streams[i] = probe_osmo_djmd_streams(input.path);
                const auto user_callback = decoding.metadata_callback;
                decoding.metadata_callback = [this, i, user_callback](const VideoMetadataPacket& packet) {
                    impl_->ingest_metadata(i, packet);
                    if (user_callback)
                        user_callback(packet);
                };
            }
            // Establish both stream starts before mapping the common epoch.
            decoding.source_epoch = {};
            int processing_width = d.options.processing_width_per_camera;
            if (d.options.packed_layout == PackedFisheyeLayout::SideBySide) {
                if (processing_width > std::numeric_limits<int>::max() / 2)
                    throw std::invalid_argument("Packed rig processing width is too large");
                processing_width *= 2;
                if (decoding.preview_max_width > std::numeric_limits<int>::max() / 2)
                    throw std::invalid_argument("Packed rig preview width is too large");
                decoding.preview_max_width *= 2;
            }
            d.videos[i] = std::make_unique<Video>(input.path, processing_width, stop, decoding);
            const auto video = d.videos[i]->diagnostics();
            d.counters.source_to_rig_offsets_ns[i] = input.source_to_rig_offset_ns.value_or(0);
            if (video.video_start_pts == unknown_timestamp) {
                if (!d.options.rig_time_origin_ns)
                    throw std::runtime_error("Rig video with unknown stream start requires an explicit clock origin");
                // Video uses a zero normalization offset for an absent start.
                // The caller's explicit common origin still binds raw PTS.
                d.stream_start_ns[i] = 0;
            } else {
                d.stream_start_ns[i] = to_nanoseconds(video.video_start_pts,
                                                      video.video_time_base_num, video.video_time_base_den);
            }
            starts_in_rig_clock[i] = checked_add(d.stream_start_ns[i],
                                                 d.counters.source_to_rig_offsets_ns[i]);
            d.counters.source_widths[i] = d.videos[i]->sourceWidth();
            d.counters.source_heights[i] = d.videos[i]->sourceHeight();
            d.counters.processing_widths[i] = d.videos[i]->width();
            d.counters.processing_heights[i] = d.videos[i]->height();
            if (d.options.packed_layout) {
                const auto source_size = packedFisheyeLensSize(d.counters.source_widths[i], d.counters.source_heights[i],
                                                               *d.options.packed_layout);
                const auto processing_size = packedFisheyeLensSize(d.counters.processing_widths[i], d.counters.processing_heights[i],
                                                                   *d.options.packed_layout);
                d.counters.source_widths[i] = d.counters.source_heights[i] = int(source_size);
                d.counters.processing_widths[i] = d.counters.processing_heights[i] = int(processing_size);
            }
        }
        if (d.options.packed_layout) {
            if (metadata_format(d.options.cameras[1]) != d.metadata.formats[0])
                throw std::invalid_argument("Packed rig lenses require the same metadata format");
            d.metadata.formats[1] = d.metadata.formats[0];
            d.metadata.insv[1] = d.metadata.insv[0];
            d.stream_start_ns[1] = d.stream_start_ns[0];
            starts_in_rig_clock[1] = starts_in_rig_clock[0];
            d.counters.source_to_rig_offsets_ns[1] = d.counters.source_to_rig_offsets_ns[0];
            d.counters.source_widths[1] = d.counters.source_widths[0];
            d.counters.source_heights[1] = d.counters.source_heights[0];
            d.counters.processing_widths[1] = d.counters.processing_widths[0];
            d.counters.processing_heights[1] = d.counters.processing_heights[0];
        }
        d.counters.rig_time_origin_ns = d.options.rig_time_origin_ns.value_or(
            std::min(starts_in_rig_clock[0], starts_in_rig_clock[1]));
        if (d.options.decoding.source_epoch.time_since_epoch().count() != 0)
            setSourceEpoch(d.options.decoding.source_epoch);
        if (d.options.decoding.keyframes_only && d.stream_count() == 2 && !d.options.decoding.causal_replay &&
            !d.videos[0]->isImageSequence() && !d.videos[1]->isImageSequence())
            d.start_keyframe_worker();
    }

    RigVideo::~RigVideo() = default;

    bool RigVideo::next(RigVideoFrame& output, const double minimum_timestamp,
                        const std::chrono::steady_clock::time_point preview_deadline) {
        output = {};
        auto& d = *impl_;
        validate_time(minimum_timestamp);
        if (d.counters.failed)
            throw std::runtime_error("Rig video pairing previously failed; reopen the input before continuing");
        if (d.stop.stop_requested() || d.counters.finished)
            return false;
        const auto past_end = [&](const double time) {
            return d.options.common_end_time && time + 1e-8 >= *d.options.common_end_time;
        };
        if (d.options.common_end_time && past_end(d.camera_timestamp(0, minimum_timestamp)) &&
            past_end(d.camera_timestamp(1, minimum_timestamp))) {
            d.counters.finished = true;
            return false;
        }
        if (d.options.decoding.causal_replay && d.source_epoch.time_since_epoch().count() == 0)
            throw std::runtime_error("Set the common rig source epoch before causal decoding");
        try {
            RigVideoFrame candidate;
            std::array<bool, 2> have_frame{};
            if (d.options.packed_layout) {
                VideoFrame packed;
                if (d.videos[0]->next(packed, d.camera_timestamp(0, minimum_timestamp), preview_deadline)) {
                    if (packed.display_rotation != 0)
                        throw std::invalid_argument("Packed fisheye video requires unrotated source frames");
                    auto rgb = splitPackedFisheye(packed.rgb, *d.options.packed_layout, d.options.reverse_packed_lenses);
                    std::array<core::Tensor, 2> preview;
                    std::array<core::Tensor, 2> masks;
                    if (packed.preview_rgb.is_valid())
                        preview = splitPackedFisheye(packed.preview_rgb, *d.options.packed_layout, d.options.reverse_packed_lenses);
                    if (packed.mask.is_valid())
                        masks = splitPackedFisheye(packed.mask, *d.options.packed_layout, d.options.reverse_packed_lenses);
                    for (size_t i = 0; i < candidate.cameras.size(); ++i) {
                        auto& camera = candidate.cameras[i];
                        camera = packed;
                        if (i > 0) {
                            // Packed lenses share one physical Video decoder; keep per-decoder frame
                            // counts and conversion timings on camera 0 only so aggregation never double-counts.
                            camera.decode_seconds = 0.0;
                            camera.convert_seconds = 0.0;
                            camera.preview_seconds = 0.0;
                            camera.counters = {};
                            camera.counters.hardware_active = packed.counters.hardware_active;
                            camera.counters.cpu_fallback = packed.counters.cpu_fallback;
                            camera.counters.video_stream_index = packed.counters.video_stream_index;
                            camera.counters.resolved_color = packed.counters.resolved_color;
                            camera.counters.color_conversion_backend = packed.counters.color_conversion_backend;
                        }
                        camera.rgb = rgb[i].contiguous();
                        camera.preview_rgb = preview[i].is_valid() ? preview[i].contiguous() : core::Tensor{};
                        camera.mask = masks[i].is_valid() ? masks[i].contiguous() : core::Tensor{};
                        camera.source_image_path.clear();
                        camera.source_mask_path.clear();
                        camera.source_image_width = d.counters.source_widths[i];
                        camera.source_image_height = d.counters.source_heights[i];
                    }
                    have_frame.fill(true);
                }
            } else {
                d.read_pair([&](const size_t i) {
                    have_frame[i] = d.videos[i]->next(candidate.cameras[i], d.camera_timestamp(i, minimum_timestamp),
                                                      preview_deadline);
                });
                if (d.stop.stop_requested())
                    return false;
            }
            for (size_t i = 0; i < have_frame.size(); ++i)
                if (have_frame[i] && past_end(candidate.cameras[i].timestamp))
                    have_frame[i] = false;
            if (!have_frame[0] && !have_frame[1]) {
                d.counters.finished = true;
                return false;
            }
            if (have_frame[0] != have_frame[1]) {
                d.counters.unequal_end_of_stream = true;
                d.counters.failed = true;
                throw std::runtime_error("Rig camera streams ended at different selected frames");
            }
            for (size_t i = 0; i < d.videos.size(); ++i) {
                const auto& camera = candidate.cameras[i];
                const auto source_ns = to_nanoseconds(camera.source_pts,
                                                      camera.source_time_base_num, camera.source_time_base_den);
                if (d.previous_pts_ns[i] && source_ns <= *d.previous_pts_ns[i]) {
                    d.counters.failed = true;
                    throw std::runtime_error("Rig video presentation timestamps must increase strictly");
                }
                candidate.source_in_rig_clock_ns[i] = checked_add(source_ns,
                                                                  d.counters.source_to_rig_offsets_ns[i]);
            }
            candidate.pair_skew_ns = checked_difference(candidate.source_in_rig_clock_ns[1],
                                                        candidate.source_in_rig_clock_ns[0]);
            const auto magnitude = candidate.pair_skew_ns == std::numeric_limits<int64_t>::min()
                                       ? std::numeric_limits<int64_t>::max()
                                       : std::abs(candidate.pair_skew_ns);
            d.counters.maximum_pair_skew_ns = std::max(d.counters.maximum_pair_skew_ns, magnitude);
            if (candidate.pair_skew_ns == std::numeric_limits<int64_t>::min() ||
                magnitude > d.options.maximum_pair_skew_ns) {
                ++d.counters.timestamp_mismatches;
                d.counters.failed = true;
                throw std::runtime_error("Rig camera presentation timestamps disagree by " +
                                         std::to_string(candidate.pair_skew_ns) + " ns; no frame was paired or reused");
            }
            const auto rig_ns = checked_difference(
                std::max(candidate.source_in_rig_clock_ns[0], candidate.source_in_rig_clock_ns[1]),
                d.counters.rig_time_origin_ns);
            if (rig_ns < 0)
                throw std::runtime_error("Rig frame precedes the declared common clock origin");
            candidate.timestamp = double(rig_ns) * 1e-9;
            candidate.pair_index = d.counters.emitted_pairs;
            if (candidate.cameras[0].reader_source_frame_index)
                candidate.reader_source_frame_index = candidate.cameras[0].reader_source_frame_index;
            if (d.stop.stop_requested())
                return false;
            for (size_t i = 0; i < d.videos.size(); ++i) {
                const auto& camera = candidate.cameras[i];
                d.previous_pts_ns[i] = to_nanoseconds(camera.source_pts,
                                                      camera.source_time_base_num, camera.source_time_base_den);
            }
            d.resync_after_seek = false;
            ++d.counters.emitted_pairs;
            output = std::move(candidate);
            return true;
        } catch (...) {
            d.counters.failed = true;
            throw;
        }
    }

    bool RigVideo::nextAtOrAfter(RigVideoFrame& output, const double target_timestamp) {
        output = {};
        auto& d = *impl_;
        validate_time(target_timestamp);
        if (d.counters.failed)
            throw std::runtime_error("Rig video pairing previously failed; reopen the input before continuing");
        if (d.options.decoding.causal_replay)
            throw std::runtime_error("Rig video target-timestamp stepping is unavailable during causal replay");
        if (d.stop.stop_requested() || d.counters.finished)
            return false;

        const int64_t target_ns = static_cast<int64_t>(std::llround(target_timestamp * 1e9));
        if (d.options.packed_layout || (d.videos[0]->isImageSequence() && d.videos[1]->isImageSequence())) {
            // Packed lenses have one presentation clock and cannot straddle the cutoff.
            while (next(output, d.options.packed_layout ? target_timestamp : 0.0)) {
                if (static_cast<int64_t>(std::llround(output.timestamp * 1e9)) >= target_ns)
                    return true;
            }
            return false;
        }

        const auto past_end = [&](const double time) {
            return d.options.common_end_time && time + 1e-8 >= *d.options.common_end_time;
        };
        const std::array<double, 2> origin_min = {d.camera_timestamp(0, 0.0), d.camera_timestamp(1, 0.0)};
        // The later PTS defines rig time. Keep its earliest permitted partner
        // through conversion, then make the final decision in integer nanoseconds.
        const double skew_margin = double(d.options.maximum_pair_skew_ns) * 1e-9;
        std::array<double, 2> target_min{};
        for (size_t i = 0; i < target_min.size(); ++i)
            target_min[i] = std::max(origin_min[i], d.camera_timestamp(i, target_timestamp) - skew_margin);
        if (d.options.common_end_time && past_end(origin_min[0]) && past_end(origin_min[1])) {
            d.counters.finished = true;
            return false;
        }

        try {
            std::array<VideoFrame, 2> cam;
            std::array<bool, 2> have{};
            std::array<std::optional<int64_t>, 2> seen_pts_ns = d.previous_pts_ns;
            std::array<int64_t, 2> source_ns{};
            std::array<int64_t, 2> in_rig_ns{};

            const auto read_stream = [&](const size_t i) -> bool {
                VideoFrame next_frame;
                if (!d.videos[i]->next(next_frame, target_min[i]) || d.stop.stop_requested())
                    return false;
                if (past_end(next_frame.timestamp))
                    return false;
                const int64_t pts_ns = to_nanoseconds(
                    next_frame.source_pts, next_frame.source_time_base_num, next_frame.source_time_base_den);
                if (seen_pts_ns[i] && pts_ns <= *seen_pts_ns[i])
                    throw std::runtime_error("Rig video presentation timestamps must increase strictly");
                seen_pts_ns[i] = pts_ns;
                source_ns[i] = pts_ns;
                in_rig_ns[i] = checked_add(pts_ns, d.counters.source_to_rig_offsets_ns[i]);
                cam[i] = std::move(next_frame);
                return true;
            };

            const auto read_both_streams = [&] {
                d.read_pair([&](const size_t i) { have[i] = read_stream(i); });
            };

            // A discarded pair can itself straddle target_min. Only its
            // pre-target tail may be advanced outside post-seek resync.
            bool aligning_cutoff = true;
            const auto cutoff_tail = [&](const size_t i) {
                return aligning_cutoff && target_min[1 - i] > origin_min[1 - i] &&
                       checked_difference(in_rig_ns[i], d.counters.rig_time_origin_ns) < target_ns;
            };
            read_both_streams();
            if (d.stop.stop_requested())
                return false;
            if (!have[0] && !have[1]) {
                d.counters.finished = true;
                return false;
            }
            if (have[0] != have[1]) {
                if (!d.resync_after_seek && !cutoff_tail(have[0] ? 0 : 1)) {
                    d.counters.unequal_end_of_stream = true;
                    throw std::runtime_error("Rig camera streams ended at different selected frames");
                }
                d.counters.finished = true;
                return false;
            }

            while (!d.stop.stop_requested()) {
                const int64_t skew_ns = checked_difference(in_rig_ns[1], in_rig_ns[0]);
                const int64_t magnitude = skew_ns == std::numeric_limits<int64_t>::min()
                                              ? std::numeric_limits<int64_t>::max()
                                              : std::abs(skew_ns);
                if (skew_ns == std::numeric_limits<int64_t>::min() || magnitude > d.options.maximum_pair_skew_ns) {
                    const size_t lagging = (in_rig_ns[0] < in_rig_ns[1]) ? 0 : 1;
                    if (d.resync_after_seek || cutoff_tail(lagging)) {
                        if (!read_stream(lagging)) {
                            if (!d.stop.stop_requested() && !d.resync_after_seek && !cutoff_tail(1 - lagging)) {
                                d.counters.unequal_end_of_stream = true;
                                throw std::runtime_error("Rig camera streams ended at different selected frames");
                            }
                            if (!d.stop.stop_requested())
                                d.counters.finished = true;
                            return false;
                        }
                        continue;
                    }
                    ++d.counters.timestamp_mismatches;
                    throw std::runtime_error("Rig camera presentation timestamps disagree by " +
                                             std::to_string(skew_ns) + " ns; no frame was paired or reused");
                }

                aligning_cutoff = false;
                d.resync_after_seek = false;
                d.counters.maximum_pair_skew_ns = std::max(d.counters.maximum_pair_skew_ns, magnitude);
                const int64_t rig_ns = checked_difference(
                    std::max(in_rig_ns[0], in_rig_ns[1]), d.counters.rig_time_origin_ns);
                if (rig_ns < 0)
                    throw std::runtime_error("Rig frame precedes the declared common clock origin");
                d.previous_pts_ns[0] = source_ns[0];
                d.previous_pts_ns[1] = source_ns[1];

                if (rig_ns >= target_ns) {
                    RigVideoFrame candidate;
                    candidate.cameras = std::move(cam);
                    candidate.source_in_rig_clock_ns = in_rig_ns;
                    candidate.pair_skew_ns = skew_ns;
                    candidate.timestamp = double(rig_ns) * 1e-9;
                    candidate.pair_index = d.counters.emitted_pairs++;
                    if (candidate.cameras[0].reader_source_frame_index)
                        candidate.reader_source_frame_index = candidate.cameras[0].reader_source_frame_index;
                    output = std::move(candidate);
                    return true;
                }

                read_both_streams();
                if (d.stop.stop_requested())
                    return false;
                if (!have[0] && !have[1]) {
                    d.counters.finished = true;
                    return false;
                }
                if (have[0] != have[1]) {
                    d.counters.unequal_end_of_stream = true;
                    throw std::runtime_error("Rig camera streams ended at different selected frames");
                }
            }
            return false;
        } catch (...) {
            d.counters.failed = true;
            throw;
        }
    }

    void RigVideo::seek(const double timestamp) {
        auto& d = *impl_;
        validate_time(timestamp);
        if (d.counters.failed)
            throw std::runtime_error("Rig video pairing previously failed; reopen the input before seeking");
        if (d.options.decoding.causal_replay)
            throw std::runtime_error("Rig video seek is unavailable during causal replay");
        try {
            // Osmo stores the schema and static clip calibration in its first
            // metadata packets. Later packets cannot be parsed independently.
            // For offline seeking only, read a bounded prefix before moving the
            // demuxer past those headers. These decoded frames remain counted
            // by Video; none is emitted as a rig pair or used by tracking.
            for (size_t i = 0; i < d.stream_count(); ++i) {
                if (d.metadata.formats[i] != RigMetadataFormat::Osmo360 ||
                    (i == 1 && d.counters.shared_container_clock &&
                     d.metadata.formats[0] == RigMetadataFormat::Osmo360))
                    continue;
                const auto expected = d.expected_osmo_streams[i] > 0
                                          ? d.expected_osmo_streams[i]
                                          : d.videos[i]->diagnostics().attitude_stream_candidates;
                const auto known = [&] {
                    return std::count_if(d.metadata.osmo_streams.begin(), d.metadata.osmo_streams.end(),
                                         [i](const auto& stream) { return stream.input_camera_index == i; });
                };
                if (expected == 0)
                    throw std::runtime_error("Osmo seeking requires source metadata tracks; select metadata format none for a video-only remux");
                for (unsigned prefix = 0; uint64_t(known()) < expected && prefix < 8; ++prefix) {
                    VideoFrame header_frame;
                    if (!d.videos[i]->next(header_frame, 0))
                        throw std::runtime_error("Cannot read initial Osmo metadata before seeking");
                }
                if (uint64_t(known()) != expected)
                    throw std::runtime_error("Initial Osmo metadata was unavailable within the bounded seek prefix");
            }
            for (size_t i = 0; i < d.stream_count(); ++i)
                d.videos[i]->seek(d.camera_timestamp(i, timestamp));
            // Keep the validated static headers, but do not expose pre-seek
            // dynamic history as observations from the new playback position.
            for (auto& stream : d.metadata.osmo_streams) {
                stream.history_evictions += stream.history.size();
                stream.history.clear();
                stream.current_context = stream.first_packet;
                stream.latest_calibration.reset();
                if (!stream.first_packet.dewarp_profiles.empty())
                    stream.latest_calibration = stream.first_packet;
            }
        } catch (...) {
            d.counters.failed = true;
            throw;
        }
        d.reset_after_seek();
    }

    std::vector<double> RigVideo::keyframeTimestamps(const size_t camera) const {
        const auto& d = *impl_;
        if (camera >= d.videos.size())
            throw std::out_of_range("Invalid rig camera index");
        auto times = d.videos[d.options.packed_layout ? 0 : camera]->keyframeTimestamps();
        const double offset = d.camera_offset(camera);
        for (double& time : times)
            time -= offset;
        return times;
    }

    bool RigVideo::seekForTarget(const double current_timestamp, const double target_timestamp) {
        auto& d = *impl_;
        validate_time(target_timestamp);
        if (d.counters.failed)
            throw std::runtime_error("Rig video pairing previously failed; reopen the input before seeking");
        if (d.options.decoding.causal_replay || d.stop.stop_requested())
            return false;
        bool sought = false;
        try {
            for (size_t i = 0; i < d.stream_count(); ++i) {
                if (d.metadata.formats[i] != RigMetadataFormat::None || d.videos[i]->isImageSequence())
                    continue;
                const double current = current_timestamp < 0.0 ? -1.0 : d.camera_timestamp(i, current_timestamp);
                if (d.videos[i]->seekForTarget(current, d.camera_timestamp(i, target_timestamp)))
                    sought = true;
            }
        } catch (...) {
            d.counters.failed = true;
            throw;
        }
        if (sought)
            d.reset_after_seek();
        return sought;
    }

    void RigVideo::setSourceEpoch(const std::chrono::steady_clock::time_point epoch) {
        auto& d = *impl_;
        for (size_t i = 0; i < d.stream_count(); ++i) {
            const auto offset = checked_difference(
                checked_add(d.stream_start_ns[i], d.counters.source_to_rig_offsets_ns[i]),
                d.counters.rig_time_origin_ns);
            d.videos[i]->setSourceEpoch(epoch + std::chrono::nanoseconds(offset));
        }
        d.source_epoch = epoch;
    }

    void RigVideo::shiftSourceEpoch(const std::chrono::steady_clock::duration delta) {
        auto& d = *impl_;
        for (size_t i = 0; i < d.stream_count(); ++i)
            d.videos[i]->shiftSourceEpoch(delta);
        if (d.source_epoch.time_since_epoch().count() != 0)
            d.source_epoch += delta;
    }

    RigVideoDiagnostics RigVideo::diagnostics() const {
        auto result = impl_->counters;
        for (size_t i = 0; i < impl_->stream_count(); ++i)
            result.cameras[i] = impl_->videos[i]->diagnostics();
        return result;
    }

    const RigRecordingMetadata& RigVideo::metadata() const {
        return impl_->metadata;
    }

    std::vector<double> readRigPresentationTimes(const RigVideoOptions& options, std::stop_token stop) {
        if (stop.stop_requested())
            return {};
        if (options.maximum_pair_skew_ns < 0)
            return {};
        for (const auto& input : options.cameras) {
            if (input.path.empty() || input.video_stream_index < 0)
                return {};
        }
        std::error_code ec;
        if (lfs::core::native_fs::is_directory(options.cameras[0].path, ec) || ec)
            return {};
        const bool shared_container =
            lfs::core::native_fs::equivalent(options.cameras[0].path, options.cameras[1].path, ec);
        if (ec)
            return {};
        const bool same_track =
            shared_container && options.cameras[0].video_stream_index == options.cameras[1].video_stream_index;
        if (options.packed_layout &&
            (!same_track ||
             options.cameras[0].source_to_rig_offset_ns.value_or(0) !=
                 options.cameras[1].source_to_rig_offset_ns.value_or(0)))
            return {};
        if (same_track && !options.packed_layout)
            return {};
        if (!shared_container &&
            (!options.cameras[0].source_to_rig_offset_ns || !options.cameras[1].source_to_rig_offset_ns))
            return {};

        struct TrackPackets {
            int64_t start_pts = AV_NOPTS_VALUE;
            AVRational time_base{0, 1};
            std::vector<int64_t> pts;
        };

        auto demux_tracks = [&](const std::filesystem::path& path,
                                const std::vector<int>& stream_indices,
                                std::vector<TrackPackets>& out_tracks) -> bool {
            out_tracks.assign(stream_indices.size(), {});
            AVFormatContext* raw = avformat_alloc_context();
            if (!raw)
                return false;
            raw->interrupt_callback = {
                [](void* opaque) { return int(static_cast<std::stop_token*>(opaque)->stop_requested()); },
                &stop};
            if (avformat_open_input(&raw, core::path_to_utf8(path).c_str(), nullptr, nullptr) < 0)
                return false;
            const auto close_fmt = [](AVFormatContext* ctx) { avformat_close_input(&ctx); };
            const std::unique_ptr<AVFormatContext, decltype(close_fmt)> fmt(raw, close_fmt);
            std::vector<int64_t> header_start_pts;
            if (options.decoding.use_demux_timeline) {
                header_start_pts.reserve(raw->nb_streams);
                for (unsigned s = 0; s < raw->nb_streams; ++s)
                    header_start_pts.push_back(raw->streams[s]->start_time);
            }
            if (!options.decoding.causal_replay && avformat_find_stream_info(raw, nullptr) < 0)
                return false;
            for (size_t ti = 0; ti < stream_indices.size(); ++ti) {
                const int idx = stream_indices[ti];
                if (idx < 0 || static_cast<unsigned>(idx) >= raw->nb_streams)
                    return false;
                const AVStream* stream = raw->streams[idx];
                if (!stream || !stream->codecpar ||
                    stream->codecpar->codec_type != AVMEDIA_TYPE_VIDEO ||
                    (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0 ||
                    stream->attached_pic.size > 0 ||
                    stream->time_base.num <= 0 || stream->time_base.den <= 0)
                    return false;
                out_tracks[ti].time_base = stream->time_base;
                out_tracks[ti].start_pts =
                    (options.decoding.use_demux_timeline && static_cast<size_t>(idx) < header_start_pts.size())
                        ? header_start_pts[static_cast<size_t>(idx)]
                        : stream->start_time;
            }
            for (unsigned s = 0; s < raw->nb_streams; ++s) {
                const bool keep = std::ranges::find(stream_indices, static_cast<int>(s)) != stream_indices.end();
                if (!keep && raw->streams[s])
                    raw->streams[s]->discard = AVDISCARD_ALL;
            }
            const auto free_pkt = [](AVPacket* pkt) { av_packet_free(&pkt); };
            const std::unique_ptr<AVPacket, decltype(free_pkt)> packet(av_packet_alloc(), free_pkt);
            if (!packet)
                return false;
            int status = AVERROR_EOF;
            while (!stop.stop_requested() && (status = av_read_frame(raw, packet.get())) >= 0) {
                for (size_t ti = 0; ti < stream_indices.size(); ++ti) {
                    if (packet->stream_index != stream_indices[ti])
                        continue;
                    if (packet->flags & AV_PKT_FLAG_DISCARD)
                        break;
                    if (packet->pts == AV_NOPTS_VALUE) {
                        av_packet_unref(packet.get());
                        return false;
                    }
                    out_tracks[ti].pts.push_back(packet->pts);
                    break;
                }
                av_packet_unref(packet.get());
            }
            if (stop.stop_requested() || status != AVERROR_EOF)
                return false;
            for (auto& track : out_tracks) {
                if (track.pts.empty())
                    return false;
                std::ranges::sort(track.pts);
                if (std::ranges::adjacent_find(track.pts) != track.pts.end())
                    return false;
            }
            return true;
        };

        try {
            std::array<TrackPackets, 2> tracks;
            if (options.packed_layout) {
                std::vector<TrackPackets> single;
                if (!demux_tracks(options.cameras[0].path, {options.cameras[0].video_stream_index}, single))
                    return {};
                tracks[0] = std::move(single[0]);
                tracks[1] = tracks[0];
            } else if (shared_container) {
                std::vector<TrackPackets> dual;
                if (!demux_tracks(options.cameras[0].path,
                                  {options.cameras[0].video_stream_index, options.cameras[1].video_stream_index},
                                  dual))
                    return {};
                tracks[0] = std::move(dual[0]);
                tracks[1] = std::move(dual[1]);
            } else {
                for (size_t i = 0; i < 2; ++i) {
                    std::vector<TrackPackets> single;
                    if (!demux_tracks(options.cameras[i].path, {options.cameras[i].video_stream_index}, single))
                        return {};
                    tracks[i] = std::move(single[0]);
                }
            }

            std::array<int64_t, 2> offsets_ns{};
            std::array<int64_t, 2> stream_start_ns{};
            std::array<int64_t, 2> starts_in_rig{};
            for (size_t i = 0; i < 2; ++i) {
                offsets_ns[i] = options.cameras[i].source_to_rig_offset_ns.value_or(0);
                if (tracks[i].start_pts == AV_NOPTS_VALUE) {
                    if (!options.rig_time_origin_ns)
                        return {};
                    stream_start_ns[i] = 0;
                } else {
                    stream_start_ns[i] =
                        to_nanoseconds(tracks[i].start_pts, tracks[i].time_base.num, tracks[i].time_base.den);
                }
                starts_in_rig[i] = checked_add(stream_start_ns[i], offsets_ns[i]);
            }
            const int64_t rig_origin_ns = options.rig_time_origin_ns.value_or(
                std::min(starts_in_rig[0], starts_in_rig[1]));

            const auto camera_timestamp = [&](const size_t cam, const double timestamp) {
                const auto offset = checked_difference(
                    rig_origin_ns, checked_add(stream_start_ns[cam], offsets_ns[cam]));
                return std::max(0.0, timestamp + double(offset) * 1e-9);
            };
            const auto past_end = [&](const double timestamp) {
                return options.common_end_time && timestamp + 1e-8 >= *options.common_end_time;
            };

            std::array<std::vector<int64_t>, 2> active_in_rig;
            for (size_t i = 0; i < 2; ++i) {
                const double tb = av_q2d(tracks[i].time_base);
                const double start_sec = tracks[i].start_pts == AV_NOPTS_VALUE ? 0.0 : tracks[i].start_pts * tb;
                const double min_t = camera_timestamp(i, 0.0);
                active_in_rig[i].reserve(tracks[i].pts.size());
                for (const int64_t pts : tracks[i].pts) {
                    const double video_time = pts * tb - start_sec;
                    if (video_time + 1e-6 < min_t)
                        continue;
                    if (past_end(std::max(0.0, video_time)))
                        break;
                    const int64_t src_ns =
                        to_nanoseconds(pts, tracks[i].time_base.num, tracks[i].time_base.den);
                    active_in_rig[i].push_back(checked_add(src_ns, offsets_ns[i]));
                }
            }

            const size_t pair_count = std::min(active_in_rig[0].size(), active_in_rig[1].size());
            if (pair_count == 0)
                return {};
            std::vector<double> times;
            times.reserve(pair_count);
            for (size_t k = 0; k < pair_count; ++k) {
                const int64_t skew = checked_difference(active_in_rig[1][k], active_in_rig[0][k]);
                const int64_t mag = skew == std::numeric_limits<int64_t>::min()
                                        ? std::numeric_limits<int64_t>::max()
                                        : std::abs(skew);
                if (skew == std::numeric_limits<int64_t>::min() || mag > options.maximum_pair_skew_ns)
                    return {};
                const int64_t rig_ns = checked_difference(
                    std::max(active_in_rig[0][k], active_in_rig[1][k]), rig_origin_ns);
                if (rig_ns < 0)
                    return {};
                times.push_back(double(rig_ns) * 1e-9);
            }
            return times;
        } catch (const std::exception& e) {
            LOG_DEBUG("Rig presentation timeline scan fell back to nominal timing: {}", e.what());
            return {};
        }
    }
} // namespace lfs::slam
