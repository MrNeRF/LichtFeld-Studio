/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "video.hpp"
#include "cuda/video_preprocess.cuh"
#include "cuda_scope.hpp"
#include "image_sequence.hpp"
#include "io/video/cube_lut.cuh"
#include "media/hdr_renderer.hpp"
#include "media/video_decode_session.hpp"
#include "motion.hpp"
#include "vi_mcap.hpp"

#include <core/event_bridge/localization_manager.hpp>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <core/tensor_cuda_interop.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace lfs::slam {
    namespace {
        media::VideoColorMatrixMode toMatrixMode(const VideoColorMatrix choice) {
            switch (choice) {
            case VideoColorMatrix::BT709: return media::VideoColorMatrixMode::BT709;
            case VideoColorMatrix::BT601: return media::VideoColorMatrixMode::BT601;
            case VideoColorMatrix::SoftwareDefault:
            default: return media::VideoColorMatrixMode::SoftwareDefault;
            }
        }

        double elapsed(const std::chrono::steady_clock::time_point start) {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }

        int configured_matrix(const VideoColorMatrix choice) {
            switch (choice) {
            case VideoColorMatrix::BT709: return 2;
            case VideoColorMatrix::BT601: return 1;
            case VideoColorMatrix::SoftwareDefault:
            default: return 1; // SWS_CS_DEFAULT: BT.601/470BG for YUV video.
            }
        }

        const char* configured_matrix_name(const VideoColorMatrix choice) {
            return choice == VideoColorMatrix::BT709 ? "bt709" : "bt601";
        }

        struct ChromaDecision {
            int frame = 0;    // AVCHROMA_LOC_UNSPECIFIED
            int codec = 0;    // AVCHROMA_LOC_UNSPECIFIED
            int declared = 0; // AVCHROMA_LOC_UNSPECIFIED
            cuda::VideoChromaLocation selected = cuda::VideoChromaLocation::Center;
            bool from_frame = false;
            bool unspecified = true;
            bool legacy_forced = false;
        };

        // Frame chroma location wins; codec is the fallback.  SoftwareDefault
        // keeps centred siting for byte-stable legacy conversion.  Unspecified
        // non-legacy input also selects Center: that matches historical NVDEC
        // and FFmpeg 4.4 swscale's 4:2:0 default, and is not a claim that the
        // source was JPEG-sited.  Locations outside the FFmpeg enum are errors.
        ChromaDecision resolve_chroma_location(const media::VideoDecodeFrameInfo& frame,
                                               const VideoColorMatrix choice) {
            ChromaDecision decision;
            decision.frame = frame.frame_chroma_location;
            decision.codec = frame.codec_chroma_location;
            decision.from_frame = decision.frame != 0;
            decision.declared = frame.declared_chroma_location;
            decision.unspecified = decision.declared == 0;
            if (choice == VideoColorMatrix::SoftwareDefault) {
                decision.selected = cuda::VideoChromaLocation::Center;
                decision.legacy_forced = true;
                return decision;
            }
            if (decision.unspecified) {
                decision.selected = cuda::VideoChromaLocation::Center;
                return decision;
            }
            const auto candidate = static_cast<cuda::VideoChromaLocation>(decision.declared);
            float ox = 0.0f;
            float oy = 0.0f;
            if (!cuda::chroma_location_luma_offsets(candidate, ox, oy))
                throw std::runtime_error("Unsupported video chroma sample location");
            decision.selected = candidate;
            return decision;
        }

        void record_color_diagnostics(VideoDiagnostics& diagnostics, const VideoOptions& options,
                                      const media::VideoDecodeFrameInfo& frame,
                                      const ChromaDecision& chroma,
                                      const bool conversion_range_applied) {
            diagnostics.frame_color_space = frame.frame_color_space;
            diagnostics.frame_color_range = frame.frame_color_range;
            diagnostics.frame_chroma_location = chroma.frame;
            diagnostics.codec_color_space = frame.codec_color_space;
            diagnostics.codec_color_range = frame.codec_color_range;
            diagnostics.codec_chroma_location = chroma.codec;
            diagnostics.declared_color_space = frame.declared_color_space;
            diagnostics.declared_color_primaries = frame.declared_color_primaries;
            diagnostics.declared_color_trc = frame.declared_color_trc;
            diagnostics.declared_color_range = frame.declared_color_range;
            diagnostics.declared_chroma_location = chroma.declared;
            diagnostics.selected_color_matrix = configured_matrix(options.color_matrix);
            diagnostics.selected_chroma_location = static_cast<int>(chroma.selected);
            diagnostics.source_full_range = frame.full_range;
            diagnostics.chroma_location_from_frame = chroma.from_frame;
            diagnostics.chroma_location_unspecified = chroma.unspecified;
            diagnostics.chroma_location_legacy_forced = chroma.legacy_forced;
            diagnostics.declared_color_space_name = frame.declared_color_space_name;
            diagnostics.declared_color_primaries_name = frame.declared_color_primaries_name;
            diagnostics.declared_color_trc_name = frame.declared_color_trc_name;
            diagnostics.declared_color_range_name = frame.declared_color_range_name;
            diagnostics.declared_chroma_location_name = frame.declared_chroma_location_name;
            diagnostics.selected_color_matrix_name = configured_matrix_name(options.color_matrix);
            diagnostics.selected_color_range_name = conversion_range_applied
                                                        ? (frame.full_range ? "full" : "limited")
                                                        : "swscale_default";
            diagnostics.selected_chroma_location_name =
                media::VideoDecodeSession::chromaLocationName(static_cast<int>(chroma.selected));
        }

        int preview_height(const int width, const int height, const int max_width) {
            const int target_width = std::max(1, std::min(width, max_width));
            return std::max(1, height * target_width / width);
        }

        core::Tensor nearest_preview(const core::Tensor& rgb, const int width) {
            const int source_width = static_cast<int>(rgb.shape()[1]);
            const int source_height = static_cast<int>(rgb.shape()[0]);
            const int target_width = std::max(1, std::min(source_width, width));
            const int target_height = std::max(1, source_height * target_width / source_width);
            auto preview = core::Tensor::empty({static_cast<size_t>(target_height),
                                                static_cast<size_t>(target_width), 3},
                                               core::Device::CPU, core::DataType::UInt8);
            const auto* source = rgb.ptr<const uint8_t>();
            auto* destination = preview.ptr<uint8_t>();
            for (int y = 0; y < target_height; ++y) {
                const int source_y = y * source_height / target_height;
                for (int x = 0; x < target_width; ++x) {
                    const int source_x = x * source_width / target_width;
                    std::copy_n(source + (static_cast<size_t>(source_y) * source_width + source_x) * 3,
                                3, destination + (static_cast<size_t>(y) * target_width + x) * 3);
                }
            }
            return preview;
        }
    } // namespace

    struct Video::Impl {
        media::VideoDecodeSession session;
        io::video::ResolvedVideoColor resolved_color{};
        std::unique_ptr<io::HdrLibplaceboRenderer> hdr_renderer;
        std::vector<unsigned char> hdr_rgb;
        cudaStream_t cuda_stream = nullptr;
        cudaEvent_t convert_begin = nullptr;
        cudaEvent_t convert_end = nullptr;
        cudaEvent_t preview_begin = nullptr;
        cudaEvent_t preview_end = nullptr;
        std::stop_token stop;
        VideoOptions options;
        VideoDiagnostics diagnostics;
        int stream = -1, width = 0, height = 0;
        int display_rotation = 0;
        int attitude_stream = -1;
        double time_base = 0, start = 0, duration = 0, fps = 30;
        int64_t decoded = 0;
        double pending_decode_seconds = 0.0;
        bool flushing = false;
        bool using_hw_decode = false;
        Motion motion;
        bool is_image_sequence = false;
        std::unique_ptr<ViMcapMonoReader> vi_mono_reader;
        int source_width = 0;
        int source_height = 0;
        std::vector<std::filesystem::path> seq_images;
        std::vector<std::filesystem::path> seq_masks;
        size_t seq_index = 0;
        CachedMaskLoader mask_loader;

        static constexpr size_t kSeqPrefetchDepth = 12;
        static constexpr size_t kSeqPrefetchWorkers = 4;

        struct PrefetchSlot {
            VideoFrame frame;
            std::exception_ptr error;
        };

        std::mutex seq_pf_mutex;
        std::condition_variable_any seq_pf_cv;
        std::unordered_map<size_t, PrefetchSlot> seq_pf_done;
        size_t seq_pf_next_claim = 0;
        size_t seq_pf_min_index = 0;
        uint64_t seq_pf_generation = 0;
        bool seq_pf_stop = false;
        std::vector<std::jthread> seq_pf_workers;

        VideoFrame decodeSeqFrame(const size_t idx, CachedMaskLoader& loader) const {
            VideoFrame out;
            const double time = double(idx) / fps;
            const auto decode_started = std::chrono::steady_clock::now();
            const bool exact_size = (width == source_width && height == source_height);
            const int decode_max_dim = exact_size ? 0 : std::max(width, height);
            auto [raw_ptr, decoded_w, decoded_h, decoded_ch] =
                core::load_image(seq_images[idx], -1, decode_max_dim);
            if (!raw_ptr || decoded_w <= 0 || decoded_h <= 0 || decoded_ch != 3) {
                if (raw_ptr)
                    core::free_image(raw_ptr);
                throw std::runtime_error("Cannot decode image-sequence frame: " +
                                         core::path_to_utf8(seq_images[idx]));
            }
            const double decode_sec = elapsed(decode_started);
            const auto convert_started = std::chrono::steady_clock::now();
            if (decoded_w == width && decoded_h == height) {
                std::shared_ptr<void> owner(raw_ptr, [](void* p) {
                    core::free_image(static_cast<unsigned char*>(p));
                });
                out.rgb = core::Tensor::from_external_owner(
                    raw_ptr,
                    {static_cast<size_t>(height), static_cast<size_t>(width), size_t{3}},
                    core::Device::CPU, core::DataType::UInt8, std::move(owner),
                    static_cast<size_t>(height), nullptr, "slam.seq_image");
            } else {
                out.rgb = core::Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width), 3},
                                              core::Device::CPU, core::DataType::UInt8);
                uint8_t* dst = out.rgb.ptr<uint8_t>();
                for (int y = 0; y < height; ++y) {
                    const float sy = (float(y) + 0.5f) * float(decoded_h) / float(height) - 0.5f;
                    const int y0 = std::clamp(int(std::floor(sy)), 0, decoded_h - 1);
                    const int y1 = std::min(y0 + 1, decoded_h - 1);
                    const float fy = sy - std::floor(sy);
                    for (int x = 0; x < width; ++x) {
                        const float sx = (float(x) + 0.5f) * float(decoded_w) / float(width) - 0.5f;
                        const int x0 = std::clamp(int(std::floor(sx)), 0, decoded_w - 1);
                        const int x1 = std::min(x0 + 1, decoded_w - 1);
                        const float fx = sx - std::floor(sx);
                        const uint8_t* p00 = raw_ptr + (static_cast<size_t>(y0) * decoded_w + x0) * 3;
                        const uint8_t* p10 = raw_ptr + (static_cast<size_t>(y0) * decoded_w + x1) * 3;
                        const uint8_t* p01 = raw_ptr + (static_cast<size_t>(y1) * decoded_w + x0) * 3;
                        const uint8_t* p11 = raw_ptr + (static_cast<size_t>(y1) * decoded_w + x1) * 3;
                        uint8_t* out_px = dst + (static_cast<size_t>(y) * width + x) * 3;
                        for (int c = 0; c < 3; ++c) {
                            const float top = p00[c] * (1.0f - fx) + p10[c] * fx;
                            const float bot = p01[c] * (1.0f - fx) + p11[c] * fx;
                            out_px[c] = static_cast<uint8_t>(std::clamp(std::lround(top * (1.0f - fy) + bot * fy), 0L, 255L));
                        }
                    }
                }
                core::free_image(raw_ptr);
            }
            out.source_image_path = seq_images[idx];
            out.reader_source_frame_index = static_cast<uint64_t>(idx);
            if (idx < seq_masks.size() && !seq_masks[idx].empty()) {
                out.source_mask_path = seq_masks[idx];
                out.mask = loader.load(seq_masks[idx], width, height);
            }
            const double convert_sec = elapsed(convert_started);

            const int64_t pts_ns = static_cast<int64_t>(std::llround(time * 1e9));
            out.timestamp = time;
            out.source_pts = pts_ns;
            out.source_best_effort_pts = pts_ns;
            out.source_dts = pts_ns;
            out.source_time_base_num = 1;
            out.source_time_base_den = 1000000000;
            out.source_start_pts = 0;
            out.source_start_offset = 0.0;
            out.hardware = false;
            out.decode_seconds = decode_sec;
            out.convert_seconds = convert_sec;

            if (options.retain_cpu_preview) {
                const auto preview_started = std::chrono::steady_clock::now();
                const int pw = std::max(1, std::min(width, options.preview_max_width));
                out.preview_rgb = nearest_preview(out.rgb, pw);
                out.preview_seconds = elapsed(preview_started);
            }
            return out;
        }

        void startSeqPrefetch() {
            if (!is_image_sequence || options.causal_replay || seq_images.size() < 4)
                return;
            const size_t n_workers = std::min<size_t>(kSeqPrefetchWorkers, seq_images.size());
            seq_pf_workers.reserve(n_workers);
            for (size_t w = 0; w < n_workers; ++w) {
                seq_pf_workers.emplace_back([this] {
                    CachedMaskLoader local_loader;
                    for (;;) {
                        size_t idx = 0;
                        uint64_t gen = 0;
                        {
                            std::unique_lock lock(seq_pf_mutex);
                            seq_pf_cv.wait(lock, stop, [&] {
                                return seq_pf_stop ||
                                       (seq_pf_next_claim < seq_images.size() &&
                                        seq_pf_next_claim < seq_pf_min_index + kSeqPrefetchDepth);
                            });
                            if (seq_pf_stop || stop.stop_requested())
                                break;
                            idx = seq_pf_next_claim++;
                            gen = seq_pf_generation;
                        }
                        PrefetchSlot slot;
                        try {
                            slot.frame = decodeSeqFrame(idx, local_loader);
                        } catch (...) {
                            // LFS-CENSUS-OK(empty-catch): exception captured and rethrown on consumer thread
                            slot.error = std::current_exception();
                        }
                        {
                            std::lock_guard lock(seq_pf_mutex);
                            if (!seq_pf_stop && gen == seq_pf_generation && idx >= seq_pf_min_index) {
                                seq_pf_done.emplace(idx, std::move(slot));
                            }
                        }
                        seq_pf_cv.notify_all();
                    }
                });
            }
        }

        void stopSeqPrefetch() noexcept {
            {
                std::lock_guard lock(seq_pf_mutex);
                seq_pf_stop = true;
            }
            seq_pf_cv.notify_all();
            seq_pf_workers.clear();
            {
                std::lock_guard lock(seq_pf_mutex);
                seq_pf_done.clear();
            }
        }

        ~Impl() {
            stopSeqPrefetch();
            if (convert_begin)
                cudaEventDestroy(convert_begin);
            if (convert_end)
                cudaEventDestroy(convert_end);
            if (preview_begin)
                cudaEventDestroy(preview_begin);
            if (preview_end)
                cudaEventDestroy(preview_end);
            if (cuda_stream) {
                // Tensor's pooled allocations retain the stream as their home
                // or as a recorded use.  Release those allocator references
                // while the handle is still valid; destroying the raw handle
                // first leaves a dangling stream in the cache and the next
                // Tensor allocation can crash while probing it.
                core::release_cuda_stream(cuda_stream);
                (void)cudaStreamDestroy(cuda_stream);
            }
        }
    };

    Video::Video(const std::filesystem::path& path, const int max_width,
                 const std::stop_token stop, VideoOptions options)
        : impl_(std::make_unique<Impl>()) {
        const CudaScope cuda_scope;
        auto& d = *impl_;
        d.stop = stop;
        d.options = options;
        if (isViMcapCapture(path)) {
            const auto meta = readViMcapMetadata(path, CameraVendor::Auto, stop);
            if (!meta.vi_mcap)
                throw std::runtime_error("Cannot open visual-inertial container");
            const size_t lens = (options.video_stream_index && *options.video_stream_index == 1 &&
                                 meta.vi_mcap->camera_count == 2)
                                    ? 1
                                    : 0;
            d.vi_mono_reader = std::make_unique<ViMcapMonoReader>(
                meta.vi_mcap, lens, max_width, options.preview_max_width, options.retain_cpu_preview, stop);
            d.stream = int(lens);
            d.width = d.vi_mono_reader->width();
            d.height = d.vi_mono_reader->height();
            d.source_width = meta.vi_mcap->cameras[lens].width > 0
                                 ? meta.vi_mcap->cameras[lens].width
                                 : d.width;
            d.source_height = meta.vi_mcap->cameras[lens].height > 0
                                  ? meta.vi_mcap->cameras[lens].height
                                  : d.height;
            d.fps = d.vi_mono_reader->fps();
            d.duration = d.vi_mono_reader->duration();
            if (d.width <= 0 || d.height <= 0 || d.width > 16384 || d.height > 16384 ||
                uint64_t(d.width) * uint64_t(d.height) * 3ULL > 256ULL * 1024ULL * 1024ULL) {
                throw std::runtime_error("Invalid container video dimensions");
            }
            d.diagnostics.hardware_requested = false;
            d.diagnostics.hardware_active = false;
            d.diagnostics.cpu_fallback = false;
            d.diagnostics.video_stream_index = int(lens);
            d.diagnostics.video_time_base_num = 1;
            d.diagnostics.video_time_base_den = 1000000000;
            d.diagnostics.video_start_pts = 0;
            d.diagnostics.video_start_offset = 0.0;
            d.resolved_color = io::video::resolveVideoColor(io::video::VideoColorOptions::original(), io::HdrFormat::SDR);
            d.diagnostics.resolved_color = d.resolved_color;
            return;
        }
        std::error_code dir_ec;
        if (core::native_fs::is_directory(path, dir_ec)) {
            const auto seq = discoverImageSequence(path);
            int selected = 0;
            if (options.video_stream_index) {
                selected = *options.video_stream_index;
                if (selected < 0 || selected >= static_cast<int>(seq.tracks.size()))
                    throw std::runtime_error("Requested image-sequence stream index is out of range");
                d.diagnostics.video_stream_explicit = true;
            }
            const auto& track = seq.tracks[static_cast<size_t>(selected)];
            if (track.width <= 0 || track.height <= 0 || track.width > 16384 || track.height > 16384 ||
                uint64_t(track.width) * uint64_t(track.height) * 3ULL > 256ULL * 1024ULL * 1024ULL) {
                throw std::runtime_error("Invalid image-sequence frame dimensions");
            }
            d.is_image_sequence = true;
            d.stream = selected;
            d.source_width = track.width;
            d.source_height = track.height;
            d.width = std::min(d.source_width, max_width > 0 ? max_width : d.source_width);
            d.height = std::max(1, static_cast<int>(std::lround(
                                       double(d.source_height) * d.width / d.source_width)));
            d.fps = (std::isfinite(options.sequence_fps) && options.sequence_fps > 0.0)
                        ? options.sequence_fps
                        : 30.0;
            d.duration = double(track.image_paths.size()) / d.fps;
            d.seq_images = track.image_paths;
            d.seq_masks = track.mask_paths;
            d.diagnostics.hardware_requested = false;
            d.diagnostics.hardware_active = false;
            d.diagnostics.cpu_fallback = false;
            d.diagnostics.video_stream_index = selected;
            d.diagnostics.video_time_base_num = 1;
            d.diagnostics.video_time_base_den = 1000000000;
            d.diagnostics.video_start_pts = 0;
            d.diagnostics.video_start_offset = 0.0;
            d.resolved_color = io::video::resolveVideoColor(io::video::VideoColorOptions::original(), io::HdrFormat::SDR);
            d.diagnostics.resolved_color = d.resolved_color;
            d.startSeqPrefetch();
            return;
        }
        d.diagnostics.hardware_requested = options.decoder != VideoDecoder::Software;
        // Causal construction deliberately skips avformat_find_stream_info;
        // this remains false unless the header validation below has to reject
        // an incomplete stream.
        d.diagnostics.causal_stream_probe_uncontrolled = false;
        bool cuda_runtime_ready = false;
        if (options.decoder != VideoDecoder::Software) {
            // Attach this worker to the runtime's primary context and let
            // FFmpeg use it with its existing flags. Asking FFmpeg to create
            // a primary context requests blocking scheduling and fails when
            // the GUI renderer has already activated it with different flags.
            int device = 0;
            cuda_runtime_ready = cudaGetDevice(&device) == cudaSuccess &&
                                 cudaSetDevice(device) == cudaSuccess && cudaFree(nullptr) == cudaSuccess;
        }
        const media::VideoDecodeOpenOptions open_options{
            .video_stream_index = options.video_stream_index,
            .attitude_stream_index = options.attitude_stream_index,
            .read_motion_metadata = options.read_motion_metadata,
            .has_metadata_callback = bool(options.metadata_callback),
            .causal_replay = options.causal_replay,
            .use_demux_timeline = options.use_demux_timeline,
            .request_hardware = options.decoder != VideoDecoder::Software,
            .require_hardware = options.decoder == VideoDecoder::NVDEC,
            .allow_cpu_fallback = options.allow_cpu_fallback,
            .cuda_runtime_ready = cuda_runtime_ready,
            .software_decode_threads = options.software_decode_threads,
            .color = options.color,
            .resolved_colors = options.resolved_colors,
            .resolved_color_override = options.resolved_color_override,
        };
        const auto info = d.session.open(path, stop, open_options, d.diagnostics.causal_stream_probe_uncontrolled);
        d.stream = info.video_stream_index;
        d.display_rotation = info.display_rotation;
        d.resolved_color = info.resolved_color;
        d.diagnostics.resolved_color = d.resolved_color;
        if (d.resolved_color.operation == io::video::ResolvedVideoColor::Operation::HdrToSdr) {
            const auto init_started = std::chrono::steady_clock::now();
            d.hdr_renderer = std::make_unique<io::HdrLibplaceboRenderer>();
            std::string error;
            if (!d.hdr_renderer->isAvailable(error))
                throw std::runtime_error(LOCF("runtime.conversion_failed", error));
            d.diagnostics.hdr_tonemap_init_seconds += elapsed(init_started);
            d.diagnostics.color_conversion_backend = "libplacebo_vulkan";
        }
        d.diagnostics.video_stream_index = info.video_stream_index;
        d.diagnostics.video_stream_explicit = info.video_stream_explicit;
        d.attitude_stream = info.attitude_stream_index;
        d.diagnostics.attitude_stream_index = info.attitude_stream_index;
        d.diagnostics.attitude_stream_explicit = info.attitude_stream_explicit;
        d.diagnostics.attitude_stream_candidates = info.attitude_stream_candidates;
        d.diagnostics.attitude_stream_ambiguous = info.attitude_stream_ambiguous;
        d.using_hw_decode = info.using_hw_decode;
        d.diagnostics.hardware_active = info.hardware_active;
        d.diagnostics.cpu_fallback = info.cpu_fallback;

        if (d.using_hw_decode && cudaStreamCreateWithFlags(&d.cuda_stream, cudaStreamNonBlocking) != cudaSuccess) {
            if (!options.allow_cpu_fallback)
                throw std::runtime_error("Cannot create CUDA video stream");
            d.session.fallbackToSoftware();
            d.using_hw_decode = false;
            d.diagnostics.hardware_active = false;
            d.diagnostics.cpu_fallback = true;
        }
        if (d.using_hw_decode &&
            (cudaEventCreate(&d.convert_begin) != cudaSuccess ||
             cudaEventCreate(&d.convert_end) != cudaSuccess ||
             cudaEventCreate(&d.preview_begin) != cudaSuccess ||
             cudaEventCreate(&d.preview_end) != cudaSuccess)) {
            if (!options.allow_cpu_fallback)
                throw std::runtime_error("Cannot create CUDA video timing events");
            if (d.convert_begin)
                cudaEventDestroy(d.convert_begin);
            if (d.convert_end)
                cudaEventDestroy(d.convert_end);
            if (d.preview_begin)
                cudaEventDestroy(d.preview_begin);
            if (d.preview_end)
                cudaEventDestroy(d.preview_end);
            d.convert_begin = d.convert_end = d.preview_begin = d.preview_end = nullptr;
            core::release_cuda_stream(d.cuda_stream);
            (void)cudaStreamDestroy(d.cuda_stream);
            d.cuda_stream = nullptr;
            d.session.fallbackToSoftware();
            d.using_hw_decode = false;
            d.diagnostics.hardware_active = false;
            d.diagnostics.cpu_fallback = true;
        }
        if (info.codec_width <= 0 || info.codec_height <= 0 || info.codec_width > 16384 ||
            info.codec_height > 16384 ||
            uint64_t(info.codec_width) * uint64_t(info.codec_height) * 3ULL > 256ULL * 1024ULL * 1024ULL)
            throw std::runtime_error("Invalid video dimensions");
        d.source_width = info.codec_width;
        d.source_height = info.codec_height;
        d.width = std::min(d.source_width, max_width > 0 ? max_width : d.source_width);
        d.height = std::max(1, static_cast<int>(std::lround(
                                   double(d.source_height) * d.width / d.source_width)));
        if (d.width <= 0 || d.height <= 0 || d.width > 16384 || d.height > 16384 ||
            uint64_t(d.width) * uint64_t(d.height) * 3ULL > 256ULL * 1024ULL * 1024ULL)
            throw std::runtime_error("Invalid video frame buffer dimensions");
        d.time_base = info.time_base;
        d.start = info.start_offset;
        d.diagnostics.video_time_base_num = info.time_base_num;
        d.diagnostics.video_time_base_den = info.time_base_den;
        d.diagnostics.video_start_pts = info.start_pts;
        d.diagnostics.video_start_offset = info.start_offset;
        d.duration = info.duration;
        d.fps = info.fps;
    }

    Video::~Video() = default;

    void Video::seek(const double timestamp) {
        auto& d = *impl_;
        if (d.options.causal_replay)
            throw std::runtime_error("Video::seek is unavailable during causal replay");
        if (d.vi_mono_reader) {
            d.vi_mono_reader->seek(timestamp);
            return;
        }
        if (d.is_image_sequence) {
            const int64_t target_idx = std::max<int64_t>(0, static_cast<int64_t>(std::llround(timestamp * d.fps)));
            d.seq_index = std::min(d.seq_images.size(), static_cast<size_t>(target_idx));
            d.decoded = static_cast<int64_t>(d.seq_index);
            if (!d.seq_pf_workers.empty()) {
                {
                    std::lock_guard lock(d.seq_pf_mutex);
                    ++d.seq_pf_generation;
                    d.seq_pf_done.clear();
                    d.seq_pf_min_index = d.seq_index;
                    d.seq_pf_next_claim = d.seq_index;
                }
                d.seq_pf_cv.notify_all();
            }
            return;
        }
        d.session.seek(timestamp);
        if (d.hdr_renderer)
            d.hdr_renderer->reset();
        d.flushing = false;
        d.decoded = static_cast<int64_t>(std::llround(timestamp * d.fps));
        d.motion = Motion{};
    }

    bool Video::seekForTarget(const double current_timestamp, const double target_timestamp) {
        auto& d = *impl_;
        if (d.options.causal_replay || d.is_image_sequence || d.vi_mono_reader || d.stream < 0 ||
            !(d.time_base > 0.0)) {
            if (d.vi_mono_reader && !d.options.causal_replay && current_timestamp >= 0.0 &&
                (current_timestamp > target_timestamp + 0.015 || target_timestamp - current_timestamp > 2.0)) {
                d.vi_mono_reader->seek(target_timestamp);
                return true;
            }
            return false;
        }
        double seek_ts = 0.0;
        if (!d.session.seekForTarget(current_timestamp, target_timestamp, seek_ts))
            return false;
        if (d.hdr_renderer)
            d.hdr_renderer->reset();
        d.flushing = false;
        d.decoded = static_cast<int64_t>(std::llround(std::max(0.0, seek_ts) * d.fps));
        d.motion = Motion{};
        return true;
    }

    bool Video::next(VideoFrame& output, const double minimum_timestamp,
                     const std::chrono::steady_clock::time_point preview_deadline) {
        pinVideoWorkerIfConfigured();
        const CudaScope cuda_scope;
        auto& d = *impl_;
        output = VideoFrame{};
        if (d.vi_mono_reader) {
            if (!d.vi_mono_reader->next(output, minimum_timestamp))
                return false;
            ++d.decoded;
            ++d.diagnostics.decoded_frames;
            ++d.diagnostics.converted_frames;
            ++d.diagnostics.cpu_frames;
            d.diagnostics.decode_seconds += output.decode_seconds;
            output.counters = d.diagnostics;
            return true;
        }
        if (d.is_image_sequence) {
            while (!d.stop.stop_requested() && d.seq_index < d.seq_images.size()) {
                const size_t idx = d.seq_index++;
                const double time = double(idx) / d.fps;
                if (time + 1e-6 < minimum_timestamp)
                    continue;
                if (d.options.causal_replay && d.options.source_epoch.time_since_epoch().count() != 0) {
                    const auto due = d.options.source_epoch +
                                     std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                         std::chrono::duration<double>(std::max(0.0, time)));
                    const auto wait_started = std::chrono::steady_clock::now();
                    while (!d.stop.stop_requested()) {
                        const auto now = std::chrono::steady_clock::now();
                        if (now >= due)
                            break;
                        std::this_thread::sleep_for(std::min(
                            due - now, std::chrono::steady_clock::duration(std::chrono::milliseconds(2))));
                    }
                    d.diagnostics.causal_wait_seconds += elapsed(wait_started);
                    if (d.stop.stop_requested())
                        return false;
                }
                if (!d.seq_pf_workers.empty()) {
                    Impl::PrefetchSlot slot;
                    {
                        std::unique_lock lock(d.seq_pf_mutex);
                        if (idx > d.seq_pf_min_index) {
                            for (auto it = d.seq_pf_done.begin(); it != d.seq_pf_done.end();) {
                                if (it->first < idx)
                                    it = d.seq_pf_done.erase(it);
                                else
                                    ++it;
                            }
                            d.seq_pf_min_index = idx;
                            if (d.seq_pf_next_claim < idx)
                                d.seq_pf_next_claim = idx;
                            d.seq_pf_cv.notify_all();
                        }
                        d.seq_pf_cv.wait(lock, d.stop, [&] {
                            return d.seq_pf_done.contains(idx);
                        });
                        if (d.stop.stop_requested() && !d.seq_pf_done.contains(idx))
                            return false;
                        auto node = d.seq_pf_done.extract(idx);
                        slot = std::move(node.mapped());
                        d.seq_pf_min_index = d.seq_index;
                    }
                    d.seq_pf_cv.notify_all();
                    if (slot.error)
                        std::rethrow_exception(slot.error);
                    output = std::move(slot.frame);
                } else {
                    output = d.decodeSeqFrame(idx, d.mask_loader);
                }

                ++d.decoded;
                ++d.diagnostics.decoded_frames;
                ++d.diagnostics.converted_frames;
                ++d.diagnostics.cpu_frames;
                output.source_stream_index = d.stream;
                d.diagnostics.decode_seconds += output.decode_seconds;
                d.diagnostics.convert_seconds += output.convert_seconds;
                if (d.options.retain_cpu_preview) {
                    d.diagnostics.preview_seconds += output.preview_seconds;
                    ++d.diagnostics.preview_frames;
                }
                output.counters = d.diagnostics;
                return true;
            }
            return false;
        }
        while (!d.stop.stop_requested()) {
            const auto receive_started = std::chrono::steady_clock::now();
            const media::VideoDecodeFrameInfo received = d.session.receiveFrame();
            if (received.status == media::VideoDecodeReceiveStatus::Frame) {
                if (d.decoded == 0 && d.display_rotation == 0)
                    d.display_rotation = received.frame_display_rotation;
                const double time = received.best_effort_pts == media::kVideoNoPts
                                        ? d.decoded / d.fps
                                        : received.best_effort_pts * d.time_base - d.start;
                ++d.decoded;
                ++d.diagnostics.decoded_frames;
                const double frame_decode_seconds = d.pending_decode_seconds + elapsed(receive_started);
                d.pending_decode_seconds = 0.0;
                // This aggregate includes every decoded source frame,
                // including the 120-fps frames skipped before conversion.
                d.diagnostics.decode_seconds += frame_decode_seconds;
                if (time + 1e-6 < minimum_timestamp && std::chrono::steady_clock::now() < preview_deadline)
                    continue;
                if (d.options.causal_replay &&
                    d.options.source_epoch.time_since_epoch().count() != 0 &&
                    received.best_effort_pts != media::kVideoNoPts) {
                    const auto frame_due = d.options.source_epoch +
                                           std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                               std::chrono::duration<double>(std::max(0.0, time)));
                    const auto access_now = std::chrono::steady_clock::now();
                    if (access_now < frame_due) {
                        ++d.diagnostics.causal_early_accesses;
                        const auto early = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               frame_due - access_now)
                                               .count();
                        d.diagnostics.causal_max_early_access_ns = std::max(
                            d.diagnostics.causal_max_early_access_ns, static_cast<int64_t>(early));
                    }
                }
                if (received.width <= 0 || received.height <= 0 ||
                    received.width != d.source_width || received.height != d.source_height)
                    throw std::runtime_error("Video dimensions changed during tracking");
                output.display_rotation = d.display_rotation;
                output.source_stream_index = d.stream;
                output.timestamp = std::max(0.0, time);
                output.source_pts = received.pts;
                output.source_best_effort_pts = received.best_effort_pts;
                output.source_dts = received.pkt_dts;
                output.source_time_base_num = d.diagnostics.video_time_base_num;
                output.source_time_base_den = d.diagnostics.video_time_base_den;
                output.source_start_pts = d.diagnostics.video_start_pts;
                output.source_start_offset = d.start;
                output.orientation = d.motion.orientation(output.timestamp);
                output.gravity_down_optical = d.motion.downOptical(output.timestamp);
                output.gps_position_enu = d.motion.positionEnu(output.timestamp);
                output.attitude_is_gimbal = d.motion.isGimbalAttitude();
                output.attitude_is_stabilized = d.motion.isStabilizedAttitude();
                output.orientation_samples = d.motion.sampleCount();
                output.decode_seconds = frame_decode_seconds;
                const auto conversion_started = std::chrono::steady_clock::now();
                const bool decoded_on_hw = received.is_cuda_hw;
                bool converted_on_gpu = false;
                bool use_transfer_frame = false;
                media::VideoDecodeFrameInfo source_info = received;
                const io::video::CubeLut* const lut = d.resolved_color.lut.get();
                if (decoded_on_hw) {
                    const bool p010 = received.hw_is_p010;
                    d.diagnostics.source_is_p010 = p010;
                    if (!d.hdr_renderer && (received.hw_is_nv12 || p010) &&
                        received.hw_data[0] && received.hw_data[1]) {
                        const ChromaDecision chroma = resolve_chroma_location(received, d.options.color_matrix);
                        record_color_diagnostics(d.diagnostics, d.options, received, chroma, true);
                        output.rgb = core::Tensor::empty({size_t(d.height), size_t(d.width), 3},
                                                         core::Device::CUDA, core::DataType::UInt8);
                        output.rgb.set_stream(d.cuda_stream);
                        if (cudaEventRecord(d.convert_begin, d.cuda_stream) != cudaSuccess)
                            throw std::runtime_error("Cannot record video CUDA conversion timing");
                        std::optional<io::video::YuvSurface> lut_surface;
                        if (lut) {
                            lut_surface = d.session.currentYuvSurface(false, true, d.resolved_color.default_full_range);
                            io::video::yuvToRgbLutCuda(*lut_surface, lut, output.rgb.ptr<uint8_t>(),
                                                       d.width, d.height, d.cuda_stream);
                        } else {
                            cuda::yuv_to_rgb_resize({received.hw_data[0], received.hw_data[1],
                                                     received.hw_linesize[0], received.hw_linesize[1],
                                                     received.width, received.height, p010,
                                                     received.full_range, chroma.selected},
                                                    output.rgb,
                                                    configured_matrix(d.options.color_matrix),
                                                    d.cuda_stream);
                        }
                        // Optional high-res luma capture on GPU (~18us) for keyframe-only final BA refinement.
                        if (d.options.native_luma_max_width > d.width &&
                            received.width * 4 >= d.width * 5) {
                            const int lw = std::min(received.width, d.options.native_luma_max_width) & ~1;
                            const int lh = std::max(2, (received.height * lw / received.width) & ~1);
                            if (lw > d.width && lh > d.height) {
                                output.highres_luma = core::Tensor::empty(
                                    {size_t(lh), size_t(lw)}, core::Device::CUDA, core::DataType::UInt8);
                                output.highres_luma.set_stream(d.cuda_stream);
                                if (lut_surface) {
                                    // Features must see the same transformed picture as the RGB image.
                                    io::video::yuvToLumaLutCuda(*lut_surface, lut, output.highres_luma.ptr<uint8_t>(),
                                                                lw, lh, d.cuda_stream);
                                } else {
                                    cuda::extract_luma_u8_resize({received.hw_data[0], nullptr,
                                                                  received.hw_linesize[0], 0,
                                                                  received.width, received.height, p010,
                                                                  received.full_range, chroma.selected},
                                                                 output.highres_luma, d.cuda_stream);
                                }
                            }
                        }
                        // The conversion kernel was queued above. Record its
                        // end marker after it, before any preview work.
                        if (cudaEventRecord(d.convert_end, d.cuda_stream) != cudaSuccess)
                            throw std::runtime_error("Cannot record video CUDA conversion timing");
                        converted_on_gpu = true;
                        d.diagnostics.color_conversion_backend = lut ? "cuda_lut3d" : "cuda";
                    } else {
                        source_info = d.session.transferHwFrameToCpu();
                        use_transfer_frame = true;
                        ++d.diagnostics.hw_to_cpu_transfers;
                    }
                }
                if (d.hdr_renderer) {
                    std::string error;
                    io::HdrTonemapTiming timing{};
                    const auto described =
                        d.session.describeCurrentFrameForHdr(use_transfer_frame, d.resolved_color.hdr_format);
                    if (!described)
                        throw std::runtime_error(LOCF("runtime.conversion_failed", described.error().detail()));
                    if (!d.hdr_renderer->tonemapToSdr(&*described, d.resolved_color.hdr_format,
                                                      d.width, d.height, d.hdr_rgb, error, &timing))
                        throw std::runtime_error(LOCF("runtime.conversion_failed", error));
                    const auto bytes = static_cast<std::size_t>(d.height) * d.width * 3;
                    if (d.hdr_rgb.size() != bytes)
                        throw std::runtime_error(LOCF("runtime.conversion_failed", LOC("video_extractor.convert_hdr_to_sdr")));
                    output.rgb = core::Tensor::empty({size_t(d.height), size_t(d.width), 3},
                                                     core::Device::CPU, core::DataType::UInt8);
                    std::memcpy(output.rgb.ptr<uint8_t>(), d.hdr_rgb.data(), bytes);
                    ++d.diagnostics.color_converted_frames;
                    d.diagnostics.color_conversion_backend = "libplacebo_vulkan";
                    d.diagnostics.hdr_tonemap_init_seconds += timing.initialization_seconds;
                    d.diagnostics.hdr_tonemap_seconds +=
                        timing.render_seconds + timing.readback_seconds + timing.rgba_to_rgb_seconds;
                    d.diagnostics.hdr_tonemap_readback_seconds += timing.readback_seconds;
                } else if (!converted_on_gpu && lut) {
                    d.diagnostics.color_conversion_backend = "cpu_lut3d";
                    record_color_diagnostics(d.diagnostics, d.options, source_info,
                                             resolve_chroma_location(source_info, d.options.color_matrix), true);
                    output.rgb = core::Tensor::empty({size_t(d.height), size_t(d.width), 3},
                                                     core::Device::CPU, core::DataType::UInt8);
                    d.session.convertCurrentFrameLutCpu(use_transfer_frame, *lut,
                                                        d.resolved_color.default_full_range,
                                                        output.rgb.ptr<uint8_t>(), d.width, d.height);
                } else if (!converted_on_gpu) {
                    d.diagnostics.color_conversion_backend = "swscale";
                    d.diagnostics.source_is_p010 = source_info.sw_is_p010;
                    const ChromaDecision chroma = resolve_chroma_location(source_info, d.options.color_matrix);
                    record_color_diagnostics(d.diagnostics, d.options, source_info, chroma,
                                             d.options.color_matrix != VideoColorMatrix::SoftwareDefault);
                    output.rgb = core::Tensor::empty({size_t(d.height), size_t(d.width), 3},
                                                     core::Device::CPU, core::DataType::UInt8);
                    d.session.scaleCurrentFrameToRgb24(use_transfer_frame, toMatrixMode(d.options.color_matrix),
                                                       static_cast<int>(chroma.selected),
                                                       d.width, d.height, output.rgb.ptr<uint8_t>());
                }
                if (lut) {
                    // The LUT path follows the stream's own colorimetry, not options.color_matrix.
                    const auto used =
                        d.session.currentFrameLutColorimetry(use_transfer_frame, d.resolved_color.default_full_range);
                    d.diagnostics.selected_color_matrix = used.matrix_code;
                    d.diagnostics.selected_color_matrix_name = used.matrix_name;
                    d.diagnostics.selected_chroma_location = used.chroma_location;
                    d.diagnostics.selected_chroma_location_name = used.chroma_name;
                    d.diagnostics.source_full_range = used.full_range;
                    d.diagnostics.selected_color_range_name = used.full_range ? "full" : "limited";
                    d.diagnostics.chroma_location_legacy_forced = false;
                    ++d.diagnostics.color_converted_frames;
                }
                output.hardware = decoded_on_hw;
                output.convert_seconds = elapsed(conversion_started);
                ++d.diagnostics.converted_frames;
                if (decoded_on_hw)
                    ++d.diagnostics.hardware_frames;
                else
                    ++d.diagnostics.cpu_frames;

                if (d.options.retain_cpu_preview) {
                    const auto preview_started = std::chrono::steady_clock::now();
                    const int pw = std::max(1, std::min(d.width, d.options.preview_max_width));
                    const int ph = preview_height(d.width, d.height, d.options.preview_max_width);
                    if (converted_on_gpu) {
                        auto preview_gpu = core::Tensor::empty({size_t(ph), size_t(pw), 3},
                                                               core::Device::CUDA, core::DataType::UInt8);
                        preview_gpu.set_stream(d.cuda_stream);
                        if (cudaEventRecord(d.preview_begin, d.cuda_stream) != cudaSuccess)
                            throw std::runtime_error("Cannot record video CUDA preview timing");
                        cuda::resize_rgb_u8(output.rgb, preview_gpu, d.cuda_stream);
                        if (cudaEventRecord(d.preview_end, d.cuda_stream) != cudaSuccess)
                            throw std::runtime_error("Cannot record video CUDA preview timing");
                        output.preview_rgb = preview_gpu.to(core::Device::CPU, d.cuda_stream);
                        if (cudaStreamSynchronize(d.cuda_stream) != cudaSuccess)
                            throw std::runtime_error("Video CUDA conversion failed");
                        float milliseconds = 0.0f;
                        if (cudaEventElapsedTime(&milliseconds, d.convert_begin, d.convert_end) != cudaSuccess)
                            throw std::runtime_error("Cannot read video CUDA conversion timing");
                        output.convert_seconds = milliseconds * 1e-3;
                        if (cudaEventElapsedTime(&milliseconds, d.preview_begin, d.preview_end) != cudaSuccess)
                            throw std::runtime_error("Cannot read video CUDA preview timing");
                        output.preview_seconds = milliseconds * 1e-3;
                    } else {
                        // Keep the preview contract identical for CPU and
                        // hardware decode: floor-sample the canonical resized
                        // RGB image, as cameraThumbnail/renderPreview do.
                        output.preview_rgb = nearest_preview(output.rgb, pw);
                    }
                    if (!converted_on_gpu)
                        output.preview_seconds = elapsed(preview_started);
                    ++d.diagnostics.preview_frames;
                } else if (converted_on_gpu) {
                    if (cudaStreamSynchronize(d.cuda_stream) != cudaSuccess)
                        throw std::runtime_error("Video CUDA conversion failed");
                    float milliseconds = 0.0f;
                    if (cudaEventElapsedTime(&milliseconds, d.convert_begin, d.convert_end) != cudaSuccess)
                        throw std::runtime_error("Cannot read video CUDA conversion timing");
                    output.convert_seconds = milliseconds * 1e-3;
                }
                if (converted_on_gpu) {
                    // The frame escapes Video::next, while the decoder stream
                    // is owned by Video.  Conversion and any CPU download are
                    // complete above, so detach the returned Tensors before
                    // Video can destroy the stream.  This keeps downstream
                    // Tensor operations ordered on the default stream and
                    // prevents a later allocator bridge from probing a dead
                    // handle.
                    output.rgb.set_stream(nullptr);
                    if (output.highres_luma.is_valid())
                        output.highres_luma.set_stream(nullptr);
                }
                d.diagnostics.convert_seconds += output.convert_seconds;
                d.diagnostics.preview_seconds += output.preview_seconds;
                output.counters = d.diagnostics;
                return true;
            }
            if (received.status == media::VideoDecodeReceiveStatus::Eof)
                return false;
            if (received.status != media::VideoDecodeReceiveStatus::Again)
                throw std::runtime_error("Video decode failed");
            if (d.flushing)
                throw std::runtime_error("Video decoder stalled at end of stream");
            media::VideoDecodePacketInfo pkt{};
            for (;;) {
                pkt = d.session.readNextPacket();
                if (d.stop.stop_requested())
                    return false;
                if (pkt.kind != media::VideoDecodePacketKind::Metadata)
                    break;
                if (pkt.is_callback_stream) {
                    const bool callback_has_pts = pkt.pts != media::kVideoNoPts;
                    const double callback_tb = pkt.time_base;
                    const bool callback_timed = callback_has_pts &&
                                                std::isfinite(callback_tb) && callback_tb > 0.0 && d.time_base > 0.0;
                    if (d.options.causal_replay && !callback_timed) {
                        d.diagnostics.metadata_callback_timing_missing = true;
                        throw std::runtime_error("Causal metadata callback requires original packet PTS and time base");
                    }
                    if (d.options.causal_replay) {
                        if (d.options.source_epoch.time_since_epoch().count() == 0)
                            throw std::runtime_error("Causal metadata callback requires a source epoch");
                        const double callback_time = pkt.pts * callback_tb - d.start;
                        if (!std::isfinite(callback_time))
                            throw std::runtime_error("Invalid metadata presentation timestamp");
                        const auto due = d.options.source_epoch +
                                         std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                             std::chrono::duration<double>(std::max(0.0, callback_time)));
                        const auto wait_started = std::chrono::steady_clock::now();
                        while (!d.stop.stop_requested()) {
                            const auto now = std::chrono::steady_clock::now();
                            if (now >= due)
                                break;
                            std::this_thread::sleep_for(std::min(due - now,
                                                                 std::chrono::steady_clock::duration(std::chrono::milliseconds(2))));
                        }
                        d.diagnostics.metadata_callback_wait_seconds += elapsed(wait_started);
                    }
                    if (d.stop.stop_requested())
                        return false;
                    const VideoMetadataPacket callback_packet{
                        .bytes = std::string_view(reinterpret_cast<const char*>(pkt.data),
                                                  static_cast<size_t>(pkt.size)),
                        .container_stream_index = pkt.stream_index,
                        .pts = pkt.pts,
                        .dts = pkt.dts,
                        .start_pts = pkt.start_pts,
                        .selected_video_start_pts = d.diagnostics.video_start_pts,
                        .time_base_num = pkt.time_base_num,
                        .time_base_den = pkt.time_base_den,
                        .selected_video_time_base_num = d.diagnostics.video_time_base_num,
                        .selected_video_time_base_den = d.diagnostics.video_time_base_den};
                    d.options.metadata_callback(callback_packet);
                    ++d.diagnostics.metadata_callback_packets;
                }
                if (!pkt.is_attitude_stream || pkt.size <= 0)
                    continue;
                bool release_metadata = true;
                const bool has_metadata_pts = pkt.pts != media::kVideoNoPts;
                const int64_t metadata_timestamp = has_metadata_pts ? pkt.pts : pkt.dts;
                const double metadata_time_base = pkt.time_base;
                const double metadata_start = pkt.start_pts == media::kVideoNoPts
                                                  ? 0.0
                                                  : pkt.start_pts * metadata_time_base;
                std::optional<double> packet_time;
                if (metadata_timestamp != media::kVideoNoPts && std::isfinite(metadata_time_base) &&
                    metadata_time_base > 0.0) {
                    const double t = metadata_timestamp * metadata_time_base - metadata_start;
                    if (std::isfinite(t))
                        packet_time = std::max(0.0, t);
                }
                if (d.options.causal_replay &&
                    d.options.source_epoch.time_since_epoch().count() != 0 &&
                    packet_time.has_value()) {
                    const auto due = d.options.source_epoch +
                                     std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                         std::chrono::duration<double>(*packet_time));
                    while (!d.stop.stop_requested()) {
                        const auto now = std::chrono::steady_clock::now();
                        if (now >= due)
                            break;
                        std::this_thread::sleep_for(std::min(
                            due - now, std::chrono::steady_clock::duration(std::chrono::milliseconds(2))));
                    }
                    release_metadata = !d.stop.stop_requested();
                }
                if (release_metadata) {
                    const size_t before = d.motion.sampleCount();
                    d.motion.ingest({reinterpret_cast<const char*>(pkt.data),
                                     static_cast<size_t>(pkt.size)},
                                    packet_time);
                    const size_t added = d.motion.sampleCount() >= before
                                             ? d.motion.sampleCount() - before
                                             : 0;
                    ++d.diagnostics.metadata_packets;
                    d.diagnostics.metadata_samples += added;
                    if (d.options.causal_replay && added > 1) {
                        // Motion::ingest decodes a batch atomically. We
                        // gate the metadata packet itself by PTS, but
                        // cannot inspect each private sample timestamp.
                        // Qualified attitude can enter tracking; this
                        // flag records the separate, still unverified
                        // sample-arrival timing in causal replay.
                        ++d.diagnostics.metadata_future_batch_packets;
                        d.diagnostics.metadata_future_batch_unverified = true;
                    }
                }
            }
            if (d.stop.stop_requested())
                return false;
            if (pkt.kind == media::VideoDecodePacketKind::Error)
                throw std::runtime_error("Cannot read video packet");
            if (pkt.kind == media::VideoDecodePacketKind::Video) {
                if (d.options.causal_replay)
                    ++d.diagnostics.causal_packets_seen;
                const bool has_pts = pkt.pts != media::kVideoNoPts;
                if (d.options.causal_replay && has_pts)
                    ++d.diagnostics.causal_packets_with_pts;
                if (d.options.causal_replay &&
                    d.options.source_epoch.time_since_epoch().count() != 0 && d.time_base > 0.0) {
                    // Gate by PTS whenever available. DTS can be earlier than
                    // a B-frame's presentation timestamp and would expose
                    // future pixels during a causal replay.
                    const int64_t packet_timestamp = has_pts ? pkt.pts : pkt.dts;
                    if (packet_timestamp != media::kVideoNoPts) {
                        const double packet_time = packet_timestamp * d.time_base - d.start;
                        const auto due = d.options.source_epoch +
                                         std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                             std::chrono::duration<double>(std::max(0.0, packet_time)));
                        const auto observed = std::chrono::steady_clock::now();
                        if (due > observed) {
                            ++d.diagnostics.causal_future_pts_packets;
                            d.diagnostics.causal_max_future_pts_ns = std::max(
                                d.diagnostics.causal_max_future_pts_ns,
                                static_cast<int64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                         due - observed)
                                                         .count()));
                        }
                        const auto wait_started = observed;
                        while (!d.stop.stop_requested()) {
                            const auto now = std::chrono::steady_clock::now();
                            if (now >= due)
                                break;
                            const auto remaining = due - now;
                            std::this_thread::sleep_for(std::min(remaining,
                                                                 std::chrono::steady_clock::duration(std::chrono::milliseconds(2))));
                        }
                        d.diagnostics.causal_wait_seconds += elapsed(wait_started);
                        const auto released = std::chrono::steady_clock::now();
                        if (released < due) {
                            ++d.diagnostics.causal_early_accesses;
                            d.diagnostics.causal_max_early_access_ns = std::max(
                                d.diagnostics.causal_max_early_access_ns,
                                static_cast<int64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                         due - released)
                                                         .count()));
                        }
                    }
                }
            }
            d.flushing = pkt.kind == media::VideoDecodePacketKind::Eof;
            const auto submit_started = std::chrono::steady_clock::now();
            d.session.submitCurrentVideoPacket(d.flushing);
            // Packet gating/pacing is source scheduling time, not decoder
            // time. Keep it out of the selected-frame decode counter.
            d.pending_decode_seconds += elapsed(submit_started);
        }
        return false;
    }

    int Video::width() const { return impl_->width; }
    int Video::height() const { return impl_->height; }
    int Video::sourceWidth() const {
        if (impl_->source_width > 0)
            return impl_->source_width;
        const int codec_w = impl_->session.codecWidth();
        return codec_w > 0 ? codec_w : impl_->width;
    }
    int Video::sourceHeight() const {
        if (impl_->source_height > 0)
            return impl_->source_height;
        const int codec_h = impl_->session.codecHeight();
        return codec_h > 0 ? codec_h : impl_->height;
    }
    double Video::duration() const { return impl_->duration; }
    bool Video::isImageSequence() const { return impl_->is_image_sequence; }
    VideoDiagnostics Video::diagnostics() const { return impl_->diagnostics; }

    void Video::setSourceEpoch(const std::chrono::steady_clock::time_point epoch) {
        impl_->options.source_epoch = epoch;
    }

    void Video::shiftSourceEpoch(const std::chrono::steady_clock::duration delta) {
        if (impl_->options.source_epoch.time_since_epoch().count() != 0)
            impl_->options.source_epoch += delta;
    }

    void recordResolvedVideoStream(
        std::shared_ptr<const io::video::VideoStreamColorTable>& table,
        const std::filesystem::path& source_path,
        const int stream_index,
        const io::video::ResolvedVideoColor& resolved) {
        if (source_path.empty() || stream_index < 0)
            return;
        const auto key = io::video::VideoColorStreamKey::make(source_path, stream_index);
        if (table) {
            if (const auto it = table->entries().find(key);
                it != table->entries().end() && it->second == resolved) {
                return;
            }
        }
        std::map<io::video::VideoColorStreamKey, io::video::ResolvedVideoColor> entries;
        if (table) {
            for (const auto& [k, v] : table->entries()) {
                if (k.stream_index >= 0)
                    entries.emplace(k, v);
            }
        }
        entries.insert_or_assign(key, resolved);
        table = std::make_shared<const io::video::VideoStreamColorTable>(
            io::video::VideoStreamColorTable::fromResolved(entries));
    }

    namespace {
        void preflightSingleHdrStream(
            const std::filesystem::path& source,
            const std::optional<int> video_stream_index,
            const io::video::ResolvedVideoColor& resolved,
            const std::stop_token stop,
            const VideoDecoder decoder,
            const bool allow_cpu_fallback) {
            if (stop.stop_requested() ||
                resolved.operation != io::video::ResolvedVideoColor::Operation::HdrToSdr)
                return;
            std::error_code ec;
            if (source.empty() || !core::native_fs::is_regular_file(source, ec))
                return;
            std::string runtime_error;
            if (!io::video::isHdrToSdrAvailable(resolved.hdr_format, &runtime_error))
                throw std::runtime_error(LOCF("runtime.conversion_failed", runtime_error));
            VideoOptions probe_opts;
            probe_opts.decoder = decoder;
            probe_opts.allow_cpu_fallback = allow_cpu_fallback;
            probe_opts.retain_cpu_preview = false;
            probe_opts.read_motion_metadata = false;
            probe_opts.causal_replay = false;
            probe_opts.video_stream_index = video_stream_index;
            probe_opts.color = io::video::VideoColorOptions::hdrToSdr();
            probe_opts.resolved_color_override = resolved;
            Video probe(source, /*max_width=*/128, stop, probe_opts);
            VideoFrame sample;
            if (!probe.next(sample, 0.0) && !stop.stop_requested())
                throw std::runtime_error(LOCF("runtime.conversion_failed", LOC("video_extractor.convert_hdr_to_sdr")));
        }
    } // namespace

    void preflightVideoColorStreams(
        const io::video::VideoStreamColorTable& resolved_colors,
        const std::stop_token stop,
        const VideoDecoder decoder,
        const bool allow_cpu_fallback) {
        for (const auto& [key, resolved] : resolved_colors.entries()) {
            if (stop.stop_requested())
                break;
            if (key.stream_index < 0 ||
                resolved.operation != io::video::ResolvedVideoColor::Operation::HdrToSdr)
                continue;
            preflightSingleHdrStream(key.path, key.stream_index, resolved, stop, decoder, allow_cpu_fallback);
        }
    }

    void preflightVideoColorStream(
        const std::filesystem::path& source,
        const std::optional<int> video_stream_index,
        const io::video::VideoColorOptions& color,
        const std::shared_ptr<const io::video::VideoStreamColorTable>& resolved_colors,
        const std::stop_token stop,
        const VideoDecoder decoder,
        const bool allow_cpu_fallback) {
        if (stop.stop_requested())
            return;
        if (source.empty())
            throw std::runtime_error("Cannot open video source: empty path");
        if (isViMcapCapture(source))
            return;
        std::error_code ec;
        if (!core::native_fs::is_regular_file(source, ec))
            throw std::runtime_error("Cannot open video source '" + core::path_to_utf8(source) + "'");

        const auto probe = media::probeVideoStreamForPreflight(source, video_stream_index, color, resolved_colors);
        preflightSingleHdrStream(source, probe.stream_index, probe.resolved, stop, decoder, allow_cpu_fallback);
    }

    void extractNativeVideoFrames(
        const std::filesystem::path& source,
        std::optional<int> video_stream_index,
        VideoColorMatrix color_matrix,
        std::vector<NativeFrameRequest> requests,
        const std::function<void(uint64_t user_id, const core::Tensor& rgb_cpu)>& on_frame,
        std::stop_token stop, const bool reuse_identical_requests, const bool keep_decoded_device,
        const io::video::VideoColorOptions& color,
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_colors) {
        if (requests.empty() || !on_frame || stop.stop_requested())
            return;
        const CudaScope cuda_scope;
        if (isViMcapCapture(source)) {
            extractNativeViMcapFrames(source, video_stream_index, std::move(requests), on_frame, stop);
            return;
        }
        VideoOptions vopts;
        vopts.decoder = VideoDecoder::Auto;
        vopts.color_matrix = color_matrix;
        vopts.allow_cpu_fallback = true;
        vopts.retain_cpu_preview = false;
        vopts.read_motion_metadata = false;
        vopts.video_stream_index = video_stream_index;
        vopts.color = color;
        vopts.resolved_colors = std::move(resolved_colors);
        vopts.use_demux_timeline = std::ranges::any_of(requests, &NativeFrameRequest::exact_timestamp);
        Video video(source, /*max_width=*/0, stop, vopts);

        const auto diagnostics = video.diagnostics();
        const auto exactSourcePts = [](const NativeFrameRequest& request) {
            return request.exact_timestamp && request.source_pts != media::kVideoNoPts;
        };
        const auto targetTime = [&](const NativeFrameRequest& request) {
            if (!exactSourcePts(request))
                return request.timestamp;
            const double seconds_per_tick = double(diagnostics.video_time_base_num) / diagnostics.video_time_base_den;
            return request.source_pts * seconds_per_tick - diagnostics.video_start_offset;
        };
        std::sort(requests.begin(), requests.end(), [&](const NativeFrameRequest& a, const NativeFrameRequest& b) {
            const double ta = targetTime(a), tb = targetTime(b);
            return ta != tb ? ta < tb : a.source_pts < b.source_pts;
        });
        double current_ts = -1.0;
        VideoFrame frame;
        std::optional<NativeFrameRequest> previous;
        core::Tensor previous_rgb;
        for (const auto& req : requests) {
            if (stop.stop_requested())
                break;
            if (previous && req.timestamp == previous->timestamp && req.source_pts == previous->source_pts &&
                req.exact_timestamp == previous->exact_timestamp) {
                on_frame(req.user_id, previous_rgb);
                continue;
            }
            previous.reset();
            const bool exact_pts = exactSourcePts(req);
            const double target_ts = targetTime(req);
            try {
                video.seekForTarget(current_ts, target_ts);
            } catch (const std::exception& e) {
                LOG_DEBUG("Native frame seek fallback to linear decode at t={:.3f}s: {}", req.timestamp, e.what());
            }
            const double min_ts = req.exact_timestamp ? target_ts : std::max(0.0, target_ts - 0.002);
            if (!video.next(frame, min_ts)) {
                if (req.exact_timestamp && !stop.stop_requested())
                    throw std::runtime_error(LOC("capture.err_panorama_timeline"));
                break;
            }
            current_ts = frame.timestamp;
            if (req.exact_timestamp) {
                if (exact_pts ? frame.source_pts != req.source_pts : std::abs(frame.timestamp - req.timestamp) > 1e-6)
                    throw std::runtime_error(LOC("capture.err_panorama_timeline"));
            }
            if (frame.rgb.is_valid()) {
                auto rgb = keep_decoded_device || frame.rgb.device() == core::Device::CPU
                               ? frame.rgb.contiguous()
                               : frame.rgb.to(core::Device::CPU).contiguous();
                if (reuse_identical_requests) {
                    previous = req;
                    previous_rgb = rgb;
                }
                on_frame(req.user_id, rgb);
            }
        }
    }

    void extractNativeVideoBatches(
        std::vector<NativeVideoExtractBatch> batches,
        const VideoColorMatrix color_matrix,
        const std::function<void(uint64_t user_id, const core::Tensor& rgb)>& on_frame,
        std::stop_token stop,
        const bool reuse_identical_requests,
        const bool keep_decoded_device,
        const size_t reserved_cpu_threads,
        const io::video::VideoColorOptions& color,
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_colors) {
        if (batches.empty() || !on_frame || stop.stop_requested())
            return;

        // Remove empty batches and check whether any batch requires special handling.
        batches.erase(std::remove_if(batches.begin(), batches.end(),
                                     [](const NativeVideoExtractBatch& b) { return b.requests.empty(); }),
                      batches.end());
        if (batches.empty())
            return;

        size_t total_requests = 0;
        bool has_mcap = false;
        bool has_exact_ts = false;
        for (const auto& b : batches) {
            total_requests += b.requests.size();
            if (isViMcapCapture(b.source))
                has_mcap = true;
            if (!has_exact_ts && std::ranges::any_of(b.requests, &NativeFrameRequest::exact_timestamp))
                has_exact_ts = true;
        }

        // Small batches or VI-MCAP / exact-timestamp streams use direct per-batch extraction.
        if (has_mcap || has_exact_ts || total_requests < 48) {
            std::mutex err_mutex;
            std::exception_ptr first_error;
            std::stop_source local_stop;
            std::stop_callback forward_stop(stop, [&] { local_stop.request_stop(); });
            const size_t num_workers = std::min<size_t>(batches.size(), 3);
            std::atomic<size_t> next_batch{0};
            std::vector<std::jthread> workers;
            workers.reserve(num_workers);
            for (size_t w = 0; w < num_workers; ++w) {
                workers.emplace_back([&] {
                    while (!local_stop.stop_requested()) {
                        const size_t bi = next_batch.fetch_add(1, std::memory_order_relaxed);
                        if (bi >= batches.size())
                            break;
                        try {
                            auto& b = batches[bi];
                            extractNativeVideoFrames(
                                b.source, b.video_stream_index, color_matrix, std::move(b.requests),
                                on_frame, local_stop.get_token(), reuse_identical_requests, keep_decoded_device,
                                color, resolved_colors);
                        } catch (...) {
                            // LFS-CENSUS-OK(empty-catch): Captured via std::current_exception() and rethrown after join.
                            {
                                std::lock_guard lock(err_mutex);
                                if (!first_error)
                                    first_error = std::current_exception();
                            }
                            local_stop.request_stop();
                            break;
                        }
                    }
                });
            }
            workers.clear();
            if (first_error)
                std::rethrow_exception(first_error);
            return;
        }

        // Partition each stream's sorted requests into sequential chunks (~32 frames each)
        // without splitting identical (timestamp, source_pts) pairs (packed dual-fisheye).
        struct GroupQueue {
            std::filesystem::path source;
            std::optional<int> stream_index;
            std::vector<std::vector<NativeFrameRequest>> chunks;
            std::atomic<size_t> next_chunk{0};
        };

        std::vector<std::unique_ptr<GroupQueue>> queues;
        queues.reserve(batches.size());
        constexpr size_t kChunkTarget = 32;
        size_t total_chunks = 0;
        for (auto& b : batches) {
            std::sort(b.requests.begin(), b.requests.end(),
                      [](const NativeFrameRequest& a, const NativeFrameRequest& c) {
                          return a.timestamp != c.timestamp ? a.timestamp < c.timestamp : a.source_pts < c.source_pts;
                      });
            auto q = std::make_unique<GroupQueue>();
            q->source = std::move(b.source);
            q->stream_index = b.video_stream_index;
            size_t pos = 0;
            while (pos < b.requests.size()) {
                size_t end = std::min(b.requests.size(), pos + kChunkTarget);
                if (reuse_identical_requests) {
                    while (end < b.requests.size() &&
                           b.requests[end].timestamp == b.requests[end - 1].timestamp &&
                           b.requests[end].source_pts == b.requests[end - 1].source_pts) {
                        ++end;
                    }
                }
                std::vector<NativeFrameRequest> chunk;
                chunk.reserve(end - pos);
                for (size_t i = pos; i < end; ++i)
                    chunk.push_back(b.requests[i]);
                q->chunks.push_back(std::move(chunk));
                pos = end;
            }
            total_chunks += q->chunks.size();
            queues.push_back(std::move(q));
        }

        const size_t num_groups = queues.size();
        const size_t num_hw_workers = std::min<size_t>(std::max<size_t>(num_groups, size_t(2)), total_chunks);
        const size_t hw_cores = std::max<size_t>(1, std::thread::hardware_concurrency());
        const size_t avail_cpu = hw_cores > reserved_cpu_threads + num_hw_workers + 2
                                     ? (hw_cores - reserved_cpu_threads - num_hw_workers - 2)
                                     : 0;
        size_t num_cpu_helpers = 0;
        int cpu_threads_each = 4;
        if (total_requests >= 96 && total_chunks > num_hw_workers && avail_cpu >= 6) {
            num_cpu_helpers = (avail_cpu >= 16 && total_chunks >= num_hw_workers + 4) ? 2 : 1;
            cpu_threads_each = std::clamp<int>(static_cast<int>(avail_cpu / num_cpu_helpers), 4, 12);
        }

        std::mutex err_mutex;
        std::exception_ptr first_error;
        std::stop_source local_stop;
        std::stop_callback forward_stop(stop, [&] { local_stop.request_stop(); });

        // Track whether the Auto decoder actually activated hardware NVDEC so CPU helper
        // workers only engage alongside hardware decode and never oversubscribe software-only runs.
        std::mutex hw_state_mutex;
        std::condition_variable hw_state_cv;
        int hw_state = 0; // 0 = probing, 1 = hardware NVDEC active, -1 = software only / aborted

        auto signal_hw_state = [&](const int state_val) {
            {
                std::lock_guard lock(hw_state_mutex);
                if (hw_state == 0)
                    hw_state = state_val;
            }
            hw_state_cv.notify_all();
        };

        auto run_worker = [&](const size_t pref_group, const VideoDecoder decoder_mode, const int sw_threads) {
            const CudaScope cuda_scope;
            try {
                if (decoder_mode == VideoDecoder::Software) {
                    std::unique_lock lock(hw_state_mutex);
                    hw_state_cv.wait(lock, [&] { return hw_state != 0 || local_stop.stop_requested(); });
                    if (hw_state != 1 || local_stop.stop_requested())
                        return;
                }

                size_t open_group = SIZE_MAX;
                std::unique_ptr<Video> video;
                double current_ts = -1.0;

                auto claim_chunk = [&]() -> std::pair<size_t, size_t> {
                    for (size_t offset = 0; offset < num_groups; ++offset) {
                        const size_t gi = (pref_group + offset) % num_groups;
                        const size_t ci = queues[gi]->next_chunk.fetch_add(1, std::memory_order_relaxed);
                        if (ci < queues[gi]->chunks.size())
                            return {gi, ci};
                    }
                    return {SIZE_MAX, SIZE_MAX};
                };

                while (!local_stop.stop_requested()) {
                    const auto [gi, ci] = claim_chunk();
                    if (gi == SIZE_MAX)
                        break;

                    if (gi != open_group || !video) {
                        video.reset();
                        VideoOptions vopts;
                        vopts.decoder = decoder_mode;
                        vopts.color_matrix = color_matrix;
                        vopts.allow_cpu_fallback = (decoder_mode != VideoDecoder::NVDEC);
                        vopts.retain_cpu_preview = false;
                        vopts.read_motion_metadata = false;
                        vopts.video_stream_index = queues[gi]->stream_index;
                        vopts.color = color;
                        vopts.resolved_colors = resolved_colors;
                        vopts.software_decode_threads = sw_threads;
                        video = std::make_unique<Video>(queues[gi]->source, /*max_width=*/0,
                                                        local_stop.get_token(), vopts);
                        open_group = gi;
                        current_ts = -1.0;
                        if (decoder_mode == VideoDecoder::Auto) {
                            signal_hw_state(video->diagnostics().hardware_active ? 1 : -1);
                        }
                    }

                    const auto& chunk = queues[gi]->chunks[ci];
                    VideoFrame frame;
                    std::optional<NativeFrameRequest> previous;
                    core::Tensor previous_rgb;
                    for (const auto& req : chunk) {
                        if (local_stop.stop_requested())
                            break;
                        if (previous && req.timestamp == previous->timestamp && req.source_pts == previous->source_pts) {
                            on_frame(req.user_id, previous_rgb);
                            continue;
                        }
                        previous.reset();
                        try {
                            video->seekForTarget(current_ts, req.timestamp);
                        } catch (const std::exception& e) {
                            LOG_DEBUG("Native frame seek fallback to linear decode at t={:.3f}s: {}",
                                      req.timestamp, e.what());
                        }
                        const double min_ts = std::max(0.0, req.timestamp - 0.002);
                        if (!video->next(frame, min_ts))
                            break;
                        current_ts = frame.timestamp;
                        if (frame.rgb.is_valid()) {
                            auto rgb = keep_decoded_device || frame.rgb.device() == core::Device::CPU
                                           ? frame.rgb.contiguous()
                                           : frame.rgb.to(core::Device::CPU).contiguous();
                            if (reuse_identical_requests) {
                                previous = req;
                                previous_rgb = rgb;
                            }
                            on_frame(req.user_id, rgb);
                        }
                    }
                }
                if (decoder_mode == VideoDecoder::Auto)
                    signal_hw_state(-1);
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): Captured via std::current_exception() and rethrown after join.
                signal_hw_state(-1);
                {
                    std::lock_guard lock(err_mutex);
                    if (!first_error)
                        first_error = std::current_exception();
                }
                local_stop.request_stop();
            }
        };

        std::vector<std::jthread> workers;
        workers.reserve(num_hw_workers + num_cpu_helpers);
        for (size_t w = 0; w < num_hw_workers; ++w)
            workers.emplace_back(run_worker, w % num_groups, VideoDecoder::Auto, 0);
        for (size_t w = 0; w < num_cpu_helpers; ++w)
            workers.emplace_back(run_worker, w % num_groups, VideoDecoder::Software, cpu_threads_each);
        workers.clear();
        if (first_error)
            std::rethrow_exception(first_error);
    }

    std::optional<AutoCircularFisheyeProbeResult> probeVideoAutoCircularFisheye(
        const std::filesystem::path& path,
        const VideoOptions& video_options,
        const Calibration& fallback_cal,
        const int tracking_width,
        const int tracking_height,
        const std::stop_token stop) {
        if (stop.stop_requested())
            return std::nullopt;
        if (!fallback_cal.source.starts_with("Automatic pinhole"))
            return std::nullopt;
        const int nat_w = fallback_cal.width;
        const int nat_h = fallback_cal.height;
        if (nat_w < 64 || nat_h < 64 || tracking_width < 32 || tracking_height < 32)
            return std::nullopt;
        const double aspect = double(std::max(nat_w, nat_h)) / double(std::min(nat_w, nat_h));
        if (aspect > 1.85)
            return std::nullopt;

        try {
            VideoOptions probe_opts = video_options;
            probe_opts.causal_replay = false;
            probe_opts.source_epoch = {};
            probe_opts.retain_cpu_preview = false;
            probe_opts.color = io::video::VideoColorOptions::original();
            probe_opts.resolved_colors.reset();
            probe_opts.resolved_color_override.reset();
            probe_opts.read_motion_metadata = false;
            probe_opts.metadata_callback = {};

            Video probe(path, /*max_width=*/512, stop, probe_opts);
            const int probe_w = probe.width();
            const int probe_h = probe.height();
            if (probe_w < 64 || probe_h < 64)
                return std::nullopt;

            std::vector<core::Tensor> frames;
            frames.reserve(3);
            VideoFrame vf;
            if (probe.next(vf, 0.0) && vf.rgb.is_valid()) {
                frames.push_back(vf.rgb.device() == core::Device::CPU
                                     ? vf.rgb.contiguous()
                                     : vf.rgb.to(core::Device::CPU).contiguous());
            }
            const double dur = probe.duration();
            if (!stop.stop_requested() && std::isfinite(dur) && dur > 2.0) {
                for (const double frac : {0.20, 0.40}) {
                    if (stop.stop_requested())
                        break;
                    try {
                        const double target_t = dur * frac;
                        probe.seek(target_t);
                        if (probe.next(vf, std::max(0.0, target_t - 0.1)) && vf.rgb.is_valid()) {
                            frames.push_back(vf.rgb.device() == core::Device::CPU
                                                 ? vf.rgb.contiguous()
                                                 : vf.rgb.to(core::Device::CPU).contiguous());
                        }
                    } catch (const std::exception& e) {
                        LOG_DEBUG("Circular fisheye probe seek skipped: {}", e.what());
                        break;
                    }
                }
            }
            if (frames.empty())
                return std::nullopt;

            const CircularFisheyeDetection det = detectSingleLensCircularFisheye(frames);
            if (!det.detected)
                return std::nullopt;

            AutoCircularFisheyeProbeResult result;
            result.detection = det;
            result.calibration = makeAutoCircularFisheyeCalibration(det, probe_w, probe_h, nat_w, nat_h);

            const double sx_trk = double(tracking_width) / double(probe_w);
            const double sy_trk = double(tracking_height) / double(probe_h);
            const double cx_trk = (det.cx + 0.5) * sx_trk - 0.5;
            const double cy_trk = (det.cy + 0.5) * sy_trk - 0.5;
            const double r_trk = det.radius * 0.5 * (sx_trk + sy_trk);
            const double trk_inset = std::max(4.0, 0.015 * double(std::min(tracking_width, tracking_height)));
            result.tracking_mask =
                buildCircularApertureMask(tracking_width, tracking_height, cx_trk, cy_trk, r_trk, trk_inset);

            const double sx_nat = double(nat_w) / double(probe_w);
            const double sy_nat = double(nat_h) / double(probe_h);
            const double cx_nat = (det.cx + 0.5) * sx_nat - 0.5;
            const double cy_nat = (det.cy + 0.5) * sy_nat - 0.5;
            const double r_nat = det.radius * 0.5 * (sx_nat + sy_nat);
            const double nat_inset = std::max(4.0, 0.008 * double(std::min(nat_w, nat_h)));
            result.native_mask = buildCircularApertureMask(nat_w, nat_h, cx_nat, cy_nat, r_nat, nat_inset);

            LOG_INFO("Detected single-lens circular fisheye ({}x{}): center=({:.1f},{:.1f}) R={:.1f} px "
                     "(fit_med={:.2f}px on {} rim pts, init f={:.1f}px)",
                     nat_w, nat_h, cx_nat, cy_nat, r_nat,
                     det.fit_median_residual_px * 0.5 * (sx_nat + sy_nat),
                     det.interior_boundary_points, result.calibration.fx);
            return result;
        } catch (const std::exception& e) {
            LOG_DEBUG("Circular fisheye probe skipped: {}", e.what());
            return std::nullopt;
        }
    }
} // namespace lfs::slam
