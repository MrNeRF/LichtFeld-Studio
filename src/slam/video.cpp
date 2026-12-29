/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "video.hpp"
#include "cuda/video_preprocess.cuh"
#include "image_sequence.hpp"
#include "io/hdr_libplacebo.hpp"
#include "io/video/cube_lut.cuh"
#include "io/video/ffmpeg_logging.hpp"
#include "io/video/frame_color_range.hpp"
#include "io/video/log_detection.hpp"
#include "io/video/stream_display_rotation.hpp"
#include "io/video/video_decoder_utils.hpp"
#include "io/video/video_metadata.hpp"
#include "motion.hpp"
#include "vi_mcap.hpp"

#include <core/event_bridge/localization_manager.hpp>
#include <core/image_io.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <core/tensor/internal/cuda_event_pool.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <core/tensor/internal/memory_pool.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <format>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace lfs::slam {
    namespace {
        std::atomic<bool> g_video_worker_affinity{false};

        void pin_calling_thread(int cpu_begin, int cpu_end) {
#if defined(_WIN32)
            DWORD_PTR process_mask = 0;
            DWORD_PTR system_mask = 0;
            if (!GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask))
                return;
            DWORD_PTR requested_mask = 0;
            for (int cpu = cpu_begin; cpu < cpu_end && cpu < static_cast<int>(sizeof(DWORD_PTR) * 8); ++cpu)
                requested_mask |= DWORD_PTR{1} << cpu;
            requested_mask &= process_mask;
            if (requested_mask != 0)
                SetThreadAffinityMask(GetCurrentThread(), requested_mask);
#elif defined(__linux__)
            cpu_set_t set;
            CPU_ZERO(&set);
            for (int cpu = cpu_begin; cpu < cpu_end; ++cpu)
                CPU_SET(cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
            (void)cpu_begin;
            (void)cpu_end;
#endif
        }
    } // namespace

    void setVideoWorkerAffinity(bool enabled) { g_video_worker_affinity.store(enabled, std::memory_order_relaxed); }
    bool videoWorkerAffinityEnabled() { return g_video_worker_affinity.load(std::memory_order_relaxed); }
    void pinVideoWorkerIfConfigured() {
        if (!g_video_worker_affinity.load(std::memory_order_relaxed))
            return;
        thread_local bool pinned = false;
        if (pinned)
            return;
        // First four P-cores (SMT pairs 0-7) on this 13900KF.
        pin_calling_thread(0, 8);
        pinned = true;
    }
    void pinTrackerThreadIfConfigured() {
        if (!g_video_worker_affinity.load(std::memory_order_relaxed))
            return;
        thread_local bool pinned = false;
        if (pinned)
            return;
        // Remaining four P-cores (SMT pairs 8-15). Mapping keeps the E-cores.
        pin_calling_thread(8, 16);
        pinned = true;
    }

    namespace {
        io::HdrFormat probeStreamHdrFormat(const AVCodecParameters* const codecpar) {
            if (!codecpar)
                return io::HdrFormat::UNKNOWN;
            io::video::VideoMetadata color;
            io::video::readVideoHdrMetadata(codecpar, color);
            const bool color_known = color.is_hdr || codecpar->color_trc != AVCOL_TRC_UNSPECIFIED;
            return color_known ? color.hdr_format : io::HdrFormat::UNKNOWN;
        }

        io::video::ResolvedVideoColor resolveStreamColor(const io::video::VideoColorOptions& options,
                                                         const AVFormatContext& format, const int stream,
                                                         const std::filesystem::path& path) {
            const auto color = options.forPath(path);
            io::video::VideoSourceColor source(probeStreamHdrFormat(format.streams[stream]->codecpar));
            if (color.mode == io::video::VideoColorMode::Auto)
                source.log_profile = io::video::detectLogProfile(&format, path);
            return io::video::resolveVideoColor(color, source);
        }

        const char* hw_decoder_name(const AVCodecID id) {
            switch (id) {
            case AV_CODEC_ID_H264: return "h264_cuvid";
            case AV_CODEC_ID_HEVC: return "hevc_cuvid";
            case AV_CODEC_ID_VP8: return "vp8_cuvid";
            case AV_CODEC_ID_VP9: return "vp9_cuvid";
            case AV_CODEC_ID_AV1: return "av1_cuvid";
            default: return nullptr;
            }
        }

        AVPixelFormat choose_cuda_format(AVCodecContext*, const AVPixelFormat* formats) {
            for (const AVPixelFormat* p = formats; *p != AV_PIX_FMT_NONE; ++p)
                if (*p == AV_PIX_FMT_CUDA)
                    return *p;
            return AV_PIX_FMT_NONE;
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

        // VideoDiagnostics::selected_color_matrix of an AVColorSpace the LUT path converts with.
        int matrix_code(const int matrix) {
            switch (matrix) {
            case AVCOL_SPC_RGB: return 0;
            case AVCOL_SPC_BT709: return 2;
            case AVCOL_SPC_BT2020_NCL:
            case AVCOL_SPC_BT2020_CL: return 3;
            default: return 1;
            }
        }

        const char* configured_matrix_name(const VideoColorMatrix choice) {
            return choice == VideoColorMatrix::BT709 ? "bt709" : "bt601";
        }

        const char* ffmpeg_enum_name(const char* name) {
            return name && name[0] ? name : "unspecified";
        }

        template <typename T>
        T first_specified(const T frame_value, const T codec_value, const T unspecified) {
            return frame_value != unspecified ? frame_value : codec_value;
        }

        struct ChromaDecision {
            AVChromaLocation frame = AVCHROMA_LOC_UNSPECIFIED;
            AVChromaLocation codec = AVCHROMA_LOC_UNSPECIFIED;
            AVChromaLocation declared = AVCHROMA_LOC_UNSPECIFIED;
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
        ChromaDecision resolve_chroma_location(const AVFrame* frame, const AVCodecContext* codec,
                                               const VideoColorMatrix choice) {
            ChromaDecision decision;
            decision.frame = frame ? frame->chroma_location : AVCHROMA_LOC_UNSPECIFIED;
            decision.codec = codec ? codec->chroma_sample_location : AVCHROMA_LOC_UNSPECIFIED;
            decision.from_frame = decision.frame != AVCHROMA_LOC_UNSPECIFIED;
            decision.declared = first_specified(decision.frame, decision.codec, AVCHROMA_LOC_UNSPECIFIED);
            decision.unspecified = decision.declared == AVCHROMA_LOC_UNSPECIFIED;
            if (choice == VideoColorMatrix::SoftwareDefault) {
                decision.selected = cuda::VideoChromaLocation::Center;
                decision.legacy_forced = true;
                return decision;
            }
            if (decision.unspecified) {
                decision.selected = cuda::VideoChromaLocation::Center;
                return decision;
            }
            const auto candidate =
                static_cast<cuda::VideoChromaLocation>(static_cast<int>(decision.declared));
            float ox = 0.0f;
            float oy = 0.0f;
            if (!cuda::chroma_location_luma_offsets(candidate, ox, oy))
                throw std::runtime_error("Unsupported video chroma sample location");
            decision.selected = candidate;
            return decision;
        }

        bool frame_full_range(const AVFrame* frame, const AVCodecContext* codec) {
            const AVColorRange range = frame && frame->color_range != AVCOL_RANGE_UNSPECIFIED
                                           ? frame->color_range
                                           : (codec ? codec->color_range : AVCOL_RANGE_UNSPECIFIED);
            return range == AVCOL_RANGE_JPEG;
        }

        void record_color_diagnostics(VideoDiagnostics& diagnostics, const VideoOptions& options,
                                      const AVFrame* frame, const AVCodecContext* codec,
                                      const bool full_range, const ChromaDecision& chroma,
                                      const bool conversion_range_applied) {
            diagnostics.frame_color_space = frame ? static_cast<int>(frame->colorspace)
                                                  : static_cast<int>(AVCOL_SPC_UNSPECIFIED);
            diagnostics.frame_color_range = frame ? static_cast<int>(frame->color_range)
                                                  : static_cast<int>(AVCOL_RANGE_UNSPECIFIED);
            diagnostics.frame_chroma_location = static_cast<int>(chroma.frame);
            diagnostics.codec_color_space = codec ? static_cast<int>(codec->colorspace)
                                                  : static_cast<int>(AVCOL_SPC_UNSPECIFIED);
            diagnostics.codec_color_range = codec ? static_cast<int>(codec->color_range)
                                                  : static_cast<int>(AVCOL_RANGE_UNSPECIFIED);
            diagnostics.codec_chroma_location = static_cast<int>(chroma.codec);
            const AVColorSpace declared_space = first_specified(
                frame ? frame->colorspace : AVCOL_SPC_UNSPECIFIED,
                codec ? codec->colorspace : AVCOL_SPC_UNSPECIFIED,
                AVCOL_SPC_UNSPECIFIED);
            const AVColorPrimaries declared_primaries = first_specified(
                frame ? frame->color_primaries : AVCOL_PRI_UNSPECIFIED,
                codec ? codec->color_primaries : AVCOL_PRI_UNSPECIFIED,
                AVCOL_PRI_UNSPECIFIED);
            const AVColorTransferCharacteristic declared_trc = first_specified(
                frame ? frame->color_trc : AVCOL_TRC_UNSPECIFIED,
                codec ? codec->color_trc : AVCOL_TRC_UNSPECIFIED,
                AVCOL_TRC_UNSPECIFIED);
            const AVColorRange declared_range = first_specified(
                frame ? frame->color_range : AVCOL_RANGE_UNSPECIFIED,
                codec ? codec->color_range : AVCOL_RANGE_UNSPECIFIED,
                AVCOL_RANGE_UNSPECIFIED);
            diagnostics.declared_color_space = static_cast<int>(declared_space);
            diagnostics.declared_color_primaries = static_cast<int>(declared_primaries);
            diagnostics.declared_color_trc = static_cast<int>(declared_trc);
            diagnostics.declared_color_range = static_cast<int>(declared_range);
            diagnostics.declared_chroma_location = static_cast<int>(chroma.declared);
            diagnostics.selected_color_matrix = configured_matrix(options.color_matrix);
            diagnostics.selected_chroma_location = static_cast<int>(chroma.selected);
            diagnostics.source_full_range = full_range;
            diagnostics.chroma_location_from_frame = chroma.from_frame;
            diagnostics.chroma_location_unspecified = chroma.unspecified;
            diagnostics.chroma_location_legacy_forced = chroma.legacy_forced;
            diagnostics.declared_color_space_name = ffmpeg_enum_name(av_color_space_name(declared_space));
            diagnostics.declared_color_primaries_name =
                ffmpeg_enum_name(av_color_primaries_name(declared_primaries));
            diagnostics.declared_color_trc_name = ffmpeg_enum_name(av_color_transfer_name(declared_trc));
            diagnostics.declared_color_range_name = ffmpeg_enum_name(av_color_range_name(declared_range));
            diagnostics.declared_chroma_location_name =
                ffmpeg_enum_name(av_chroma_location_name(chroma.declared));
            diagnostics.selected_color_matrix_name = configured_matrix_name(options.color_matrix);
            diagnostics.selected_color_range_name = conversion_range_applied
                                                        ? (full_range ? "full" : "limited")
                                                        : "swscale_default";
            diagnostics.selected_chroma_location_name = ffmpeg_enum_name(
                av_chroma_location_name(static_cast<AVChromaLocation>(chroma.selected)));
        }

        int preview_height(const int width, const int height, const int max_width) {
            const int target_width = std::max(1, std::min(width, max_width));
            return std::max(1, height * target_width / width);
        }

        void set_explicit_sws_matrix(SwsContext* scaler, const VideoColorMatrix choice,
                                     const AVFrame* source, const AVColorRange fallback_range) {
            if (!scaler || choice == VideoColorMatrix::SoftwareDefault)
                return;
            const int source_matrix = choice == VideoColorMatrix::BT709 ? SWS_CS_ITU709 : SWS_CS_DEFAULT;
            const AVColorRange range = source && source->color_range != AVCOL_RANGE_UNSPECIFIED
                                           ? source->color_range
                                           : fallback_range;
            const int source_range = range == AVCOL_RANGE_JPEG ? 1 : 0;
            if (sws_setColorspaceDetails(scaler, sws_getCoefficients(source_matrix), source_range,
                                         sws_getCoefficients(SWS_CS_ITU709), 1,
                                         0, 1 << 16, 1 << 16) < 0)
                throw std::runtime_error("Cannot configure video color matrix");
        }

        struct SwsContextFree {
            void operator()(SwsContext* context) const noexcept { sws_freeContext(context); }
        };

        SwsContext* make_explicit_scaler(const int src_w, const int src_h,
                                         const AVPixelFormat src_fmt,
                                         const int dst_w, const int dst_h,
                                         const cuda::VideoChromaLocation chroma) {
            std::unique_ptr<SwsContext, SwsContextFree> scaler(sws_alloc_context());
            if (!scaler)
                throw std::bad_alloc();
            const auto set_int = [&](const char* name, const int64_t value) {
                if (av_opt_set_int(scaler.get(), name, value, 0) < 0)
                    throw std::runtime_error(std::string("Cannot set software scaler option ") + name);
            };
            set_int("srcw", src_w);
            set_int("srch", src_h);
            set_int("src_format", src_fmt);
            set_int("dstw", dst_w);
            set_int("dsth", dst_h);
            set_int("dst_format", AV_PIX_FMT_RGB24);
            set_int("sws_flags", SWS_BILINEAR);
            int xpos = 0;
            int ypos = 0;
            if (av_chroma_location_enum_to_pos(&xpos, &ypos,
                                               static_cast<AVChromaLocation>(chroma)) < 0)
                throw std::runtime_error("Cannot map chroma location for software conversion");
            set_int("src_h_chr_pos", xpos);
            set_int("src_v_chr_pos", ypos);
            if (sws_init_context(scaler.get(), nullptr, nullptr) < 0)
                throw std::runtime_error("Cannot convert video pixels");
            return scaler.release();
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
        AVFormatContext* format = nullptr;
        AVCodecContext* codec = nullptr;
        AVFrame* frame = nullptr;
        AVFrame* transfer_frame = nullptr;
        AVPacket* packet = nullptr;
        SwsContext* scaler = nullptr;
        io::video::ResolvedVideoColor resolved_color{};
        std::unique_ptr<io::HdrLibplaceboRenderer> hdr_renderer;
        std::vector<unsigned char> hdr_rgb;
        int scaler_src_w = 0;
        int scaler_src_h = 0;
        int scaler_dst_w = 0;
        int scaler_dst_h = 0;
        AVPixelFormat scaler_src_fmt = AV_PIX_FMT_NONE;
        int scaler_chroma = -1;
        bool scaler_explicit = false;
        AVBufferRef* hw_device = nullptr;
        cudaStream_t cuda_stream = nullptr;
        core::Tensor download_staging;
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
            // A single-thread batch decoder reads the sequence in next() itself.
            if (options.software_decode_threads == 1)
                return;
            const size_t limit = options.software_decode_threads > 0
                                     ? std::min<size_t>(kSeqPrefetchWorkers, options.software_decode_threads)
                                     : kSeqPrefetchWorkers;
            const size_t n_workers = std::min(limit, seq_images.size());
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
                download_staging = {};
                // Tensor's pooled allocations retain the stream as their home
                // or as a recorded use.  Release those allocator references
                // while the handle is still valid; destroying the raw handle
                // first leaves a dangling stream in the cache and the next
                // Tensor allocation can crash while probing it.
                core::CudaMemoryPool::instance().release_stream(cuda_stream);
                (void)cudaStreamDestroy(cuda_stream);
            }
            sws_freeContext(scaler);
            av_packet_free(&packet);
            av_frame_free(&transfer_frame);
            av_frame_free(&frame);
            avcodec_free_context(&codec);
            av_buffer_unref(&hw_device);
            avformat_close_input(&format);
        }
    };

    Video::Video(const std::filesystem::path& path, const int max_width,
                 const std::stop_token stop, VideoOptions options)
        : impl_(std::make_unique<Impl>()) {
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
        io::video::install_ffmpeg_log_callback();
        d.format = avformat_alloc_context();
        if (!d.format)
            throw std::bad_alloc();
        d.format->interrupt_callback = {[](void* opaque) {
                                            return static_cast<Impl*>(opaque)->stop.stop_requested() ? 1 : 0;
                                        },
                                        &d};
        const int open_err = avformat_open_input(&d.format, core::path_to_utf8(path).c_str(), nullptr, nullptr);
        if (open_err < 0) {
            char err_buf[AV_ERROR_MAX_STRING_SIZE] = {};
            av_strerror(open_err, err_buf, sizeof(err_buf));
            throw std::runtime_error(std::string("Cannot open video (") + err_buf + ")");
        }
        // Demux-only timeline readers and causal decoders see the header origin.
        // Stream probing can discover a different start time on the same input.
        std::vector<int64_t> header_start_pts;
        if (options.use_demux_timeline) {
            header_start_pts.reserve(d.format->nb_streams);
            for (unsigned i = 0; i < d.format->nb_streams; ++i)
                header_start_pts.push_back(d.format->streams[i]->start_time);
        }
        if (!options.causal_replay && avformat_find_stream_info(d.format, nullptr) < 0)
            throw std::runtime_error("Cannot read video stream information");
        if (options.video_stream_index) {
            const int selected = *options.video_stream_index;
            if (selected < 0 || selected >= static_cast<int>(d.format->nb_streams))
                throw std::runtime_error("Requested video stream index is out of range");
            const AVStream* selected_stream = d.format->streams[selected];
            if (!io::video::isNonAttachedVideoStream(selected_stream))
                throw std::runtime_error(
                    "Requested video stream is not a non-attached video stream");
            d.stream = selected;
            d.diagnostics.video_stream_explicit = true;
        } else {
            const bool allow_sw =
                options.decoder == VideoDecoder::Software || options.allow_cpu_fallback;
            const bool allow_hw = options.decoder != VideoDecoder::Software;
            d.stream = io::video::selectDecodableVideoStream(
                d.format, allow_sw, allow_hw, [](const AVCodecID id) noexcept {
                    const char* const name = hw_decoder_name(id);
                    return name && avcodec_find_decoder_by_name(name) != nullptr;
                });
            if (d.stream < 0) {
                // Report a codec-specific actionable error if a video track exists but has no supported decoder.
                const int fallback = av_find_best_stream(d.format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
                if (fallback >= 0 && io::video::isNonAttachedVideoStream(d.format->streams[fallback])) {
                    const AVCodecID fallback_id = d.format->streams[fallback]->codecpar->codec_id;
                    throw std::runtime_error(
                        io::video::unsupportedVideoDecoderMessage(fallback_id, allow_hw));
                }
            }
        }
        if (d.stream < 0)
            throw std::runtime_error(options.video_stream_index
                                         ? "Requested video stream has no supported decoder"
                                         : "No supported video stream");
        auto* stream = d.format->streams[d.stream];
        const AVCodecID codec_id = stream->codecpar->codec_id;
        const AVCodec* const software_decoder = io::video::findSoftwareVideoDecoder(codec_id);
        const char* const hw_name = hw_decoder_name(codec_id);
        const AVCodec* const hw_decoder = hw_name ? avcodec_find_decoder_by_name(hw_name) : nullptr;
        d.diagnostics.software_decoder_available = (software_decoder != nullptr);
        if (options.decoder == VideoDecoder::Software && !software_decoder)
            throw std::runtime_error(io::video::unsupportedVideoDecoderMessage(codec_id, false));
        if (!software_decoder && !hw_decoder)
            throw std::runtime_error(io::video::unsupportedVideoDecoderMessage(codec_id, true));
        d.display_rotation = io::video::streamDisplayRotation(*stream);
        {
            std::optional<io::video::ResolvedVideoColor> authoritative = options.resolved_color_override;
            if (!authoritative && options.resolved_colors) {
                if (const auto found = options.resolved_colors->find(path, d.stream);
                    found && found->settled()) {
                    authoritative = found;
                }
            }
            if (authoritative) {
                d.resolved_color = *authoritative;
            } else {
                d.resolved_color = resolveStreamColor(options.color, *d.format, d.stream, path);
            }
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
        }

        d.diagnostics.video_stream_index = d.stream;

        // A DJI ``djmd`` packet contains the fused attitude batch parsed by
        // Motion.  Select exactly one stream: automatically only when the
        // container has one candidate, and never concatenate independent lens
        // streams when discovery is ambiguous.
        std::vector<int> attitude_candidates;
        if (options.read_motion_metadata || options.attitude_stream_index) {
            attitude_candidates.reserve(d.format->nb_streams);
            for (unsigned i = 0; i < d.format->nb_streams; ++i) {
                const AVStream* candidate = d.format->streams[i];
                if (candidate && candidate->codecpar &&
                    candidate->codecpar->codec_tag == MKTAG('d', 'j', 'm', 'd'))
                    attitude_candidates.push_back(static_cast<int>(i));
            }
        }
        d.diagnostics.attitude_stream_candidates = attitude_candidates.size();
        if (options.attitude_stream_index) {
            const int selected = *options.attitude_stream_index;
            if (selected < 0 || selected >= static_cast<int>(d.format->nb_streams))
                throw std::runtime_error("Requested attitude stream index is out of range");
            const AVStream* selected_stream = d.format->streams[selected];
            if (!selected_stream || !selected_stream->codecpar ||
                selected_stream->codecpar->codec_tag != MKTAG('d', 'j', 'm', 'd'))
                throw std::runtime_error(
                    "Requested attitude stream is not a DJI djmd data stream");
            d.attitude_stream = selected;
            d.diagnostics.attitude_stream_explicit = true;
        } else if (options.read_motion_metadata && attitude_candidates.size() == 1) {
            d.attitude_stream = attitude_candidates.front();
        } else if (attitude_candidates.size() > 1) {
            d.diagnostics.attitude_stream_ambiguous = true;
        }
        d.diagnostics.attitude_stream_index = d.attitude_stream;
        // Skip demuxing every container stream this decoder will never read (for example the
        // opposing lens track in dual-fisheye containers, audio, debug/timecode tracks, and
        // telemetry when motion parsing is disabled) so libavformat avoids wasted disk I/O.
        for (unsigned i = 0; i < d.format->nb_streams; ++i) {
            AVStream* candidate = d.format->streams[i];
            if (!candidate)
                continue;
            const bool keep_video = static_cast<int>(i) == d.stream;
            const bool keep_attitude = d.attitude_stream >= 0 && static_cast<int>(i) == d.attitude_stream;
            const bool keep_callback =
                bool(options.metadata_callback) && candidate->codecpar &&
                candidate->codecpar->codec_tag == MKTAG('d', 'j', 'm', 'd');
            if (!keep_video && !keep_attitude && !keep_callback)
                candidate->discard = AVDISCARD_ALL;
        }
        if (options.causal_replay &&
            (!stream->codecpar || stream->codecpar->codec_id == AV_CODEC_ID_NONE ||
             stream->codecpar->width <= 0 || stream->codecpar->height <= 0 ||
             stream->time_base.num <= 0 || stream->time_base.den <= 0)) {
            // avformat_find_stream_info() may consume future packets while it
            // estimates codec parameters.  Causal replay cannot establish an
            // epoch after that read, so refuse an incomplete demux header
            // rather than silently probing an uncontrolled prefix.
            d.diagnostics.causal_stream_probe_uncontrolled = true;
            throw std::runtime_error(
                "Causal replay requires complete video headers; refusing avformat stream probing");
        }
        const bool avoid_cuvid_for_dolby_vision =
            d.resolved_color.operation == io::video::ResolvedVideoColor::Operation::HdrToSdr &&
            io::isDolbyVisionFormat(d.resolved_color.hdr_format);
        if (avoid_cuvid_for_dolby_vision && options.decoder == VideoDecoder::NVDEC &&
            !options.allow_cpu_fallback) {
            throw std::runtime_error(
                "NVDEC was requested without CPU fallback, but Dolby Vision HDR-to-SDR requires software decoding to preserve RPU metadata");
        }
        const AVCodec* decoder = software_decoder;
        if (options.decoder != VideoDecoder::Software && !avoid_cuvid_for_dolby_vision) {
            decoder = hw_decoder;
            // Attach this worker to the runtime's primary context and let
            // FFmpeg use it with its existing flags. Asking FFmpeg to create
            // a primary context requests blocking scheduling and fails when
            // the GUI renderer has already activated it with different flags.
            int device = 0;
            const bool runtime_ready = cudaGetDevice(&device) == cudaSuccess &&
                                       cudaSetDevice(device) == cudaSuccess && cudaFree(nullptr) == cudaSuccess;
            if (decoder && runtime_ready && av_hwdevice_ctx_create(&d.hw_device, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr, AV_CUDA_USE_CURRENT_CONTEXT) == 0) {
                d.using_hw_decode = true;
                d.diagnostics.hardware_active = true;
            } else {
                decoder = nullptr;
            }
        }
        if (avoid_cuvid_for_dolby_vision) {
            d.diagnostics.cpu_fallback = options.decoder != VideoDecoder::Software;
            d.using_hw_decode = false;
            decoder = software_decoder;
            if (!decoder)
                throw std::runtime_error(io::video::unsupportedVideoDecoderMessage(codec_id, false));
        } else if (!decoder) {
            if (options.decoder == VideoDecoder::NVDEC && !options.allow_cpu_fallback)
                throw std::runtime_error("NVDEC was requested but CUDA/NVDEC is unavailable");
            d.diagnostics.cpu_fallback = options.decoder != VideoDecoder::Software;
            d.using_hw_decode = false;
            decoder = software_decoder;
            if (!decoder) {
                if (!options.video_stream_index && options.allow_cpu_fallback) {
                    const int sw_stream = io::video::selectDecodableVideoStream(
                        d.format, /*allow_software=*/true, /*allow_hardware=*/false,
                        [](const AVCodecID) noexcept { return false; });
                    if (sw_stream >= 0 && sw_stream != d.stream) {
                        auto fallback_opts = options;
                        fallback_opts.video_stream_index = sw_stream;
                        fallback_opts.decoder = VideoDecoder::Software;
                        Video fallback(path, max_width, stop, std::move(fallback_opts));
                        impl_ = std::move(fallback.impl_);
                        return;
                    }
                }
                throw std::runtime_error(io::video::unsupportedVideoDecoderMessage(
                    codec_id, options.decoder != VideoDecoder::Software));
            }
        }

        auto open_codec = [&](const AVCodec* candidate, const bool hardware) {
            d.codec = avcodec_alloc_context3(candidate);
            if (!d.codec)
                throw std::bad_alloc();
            if (avcodec_parameters_to_context(d.codec, stream->codecpar) < 0)
                throw std::runtime_error("Invalid video parameters");
            d.codec->pkt_timebase = stream->time_base;
            if (hardware) {
                // FFmpeg's CUVID backend maps this flag to
                // cuparseinfo.ulMaxDisplayDelay = 0.  The DJI clip reports
                // no codec reordering (video_delay/has_b_frames == 0), so
                // the parser does not need a display reorder queue and can
                // expose each decoded PTS without CUVID's default delay.
                // Keep the default for streams that advertise reordering.
                if (d.codec->has_b_frames == 0)
                    d.codec->flags |= AV_CODEC_FLAG_LOW_DELAY;
                d.codec->hw_device_ctx = av_buffer_ref(d.hw_device);
                d.codec->get_format = choose_cuda_format;
            } else {
                d.codec->thread_count = options.software_decode_threads > 0 ? options.software_decode_threads : 4;
            }
            if (avcodec_open2(d.codec, candidate, nullptr) < 0) {
                avcodec_free_context(&d.codec);
                return false;
            }
            return true;
        };
        if (!open_codec(decoder, d.using_hw_decode)) {
            if (!d.using_hw_decode || !options.allow_cpu_fallback)
                throw std::runtime_error("Cannot start video decoder");
            av_buffer_unref(&d.hw_device);
            d.using_hw_decode = false;
            d.diagnostics.hardware_active = false;
            d.diagnostics.cpu_fallback = true;
            if (!software_decoder) {
                // Mixed-codec container fallback: if auto-selected stream had only a hardware decoder
                // that failed to open (e.g. av1_cuvid on a GPU without AV1 HW decode and no SW AV1
                // decoder), retry a remaining software-decodable video track (e.g. H.264) before failing.
                if (!options.video_stream_index) {
                    const int sw_stream = io::video::selectDecodableVideoStream(
                        d.format, /*allow_software=*/true, /*allow_hardware=*/false,
                        [](const AVCodecID) noexcept { return false; });
                    if (sw_stream >= 0 && sw_stream != d.stream) {
                        auto fallback_opts = options;
                        fallback_opts.video_stream_index = sw_stream;
                        fallback_opts.decoder = VideoDecoder::Software;
                        Video fallback(path, max_width, stop, std::move(fallback_opts));
                        impl_ = std::move(fallback.impl_);
                        return;
                    }
                }
                throw std::runtime_error(io::video::unsupportedVideoDecoderMessage(codec_id, true));
            }
            if (!open_codec(software_decoder, false))
                throw std::runtime_error("Cannot start software video decoder");
        }
        if (d.using_hw_decode && cudaStreamCreateWithFlags(&d.cuda_stream, cudaStreamNonBlocking) != cudaSuccess) {
            if (!options.allow_cpu_fallback)
                throw std::runtime_error("Cannot create CUDA video stream");
            avcodec_free_context(&d.codec);
            av_buffer_unref(&d.hw_device);
            d.using_hw_decode = false;
            d.diagnostics.hardware_active = false;
            d.diagnostics.cpu_fallback = true;
            if (!software_decoder)
                throw std::runtime_error(io::video::unsupportedVideoDecoderMessage(codec_id, true));
            if (!open_codec(software_decoder, false))
                throw std::runtime_error("Cannot start software video decoder");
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
            core::CudaMemoryPool::instance().release_stream(d.cuda_stream);
            (void)cudaStreamDestroy(d.cuda_stream);
            d.cuda_stream = nullptr;
            avcodec_free_context(&d.codec);
            av_buffer_unref(&d.hw_device);
            d.using_hw_decode = false;
            d.diagnostics.hardware_active = false;
            d.diagnostics.cpu_fallback = true;
            if (!software_decoder)
                throw std::runtime_error(io::video::unsupportedVideoDecoderMessage(codec_id, true));
            if (!open_codec(software_decoder, false))
                throw std::runtime_error("Cannot start software video decoder");
        }
        if (d.codec->width <= 0 || d.codec->height <= 0 || d.codec->width > 16384 ||
            d.codec->height > 16384 ||
            uint64_t(d.codec->width) * uint64_t(d.codec->height) * 3ULL > 256ULL * 1024ULL * 1024ULL)
            throw std::runtime_error("Invalid video dimensions");
        d.source_width = d.codec->width;
        d.source_height = d.codec->height;
        d.width = std::min(d.source_width, max_width > 0 ? max_width : d.source_width);
        d.height = std::max(1, static_cast<int>(std::lround(
                                   double(d.source_height) * d.width / d.source_width)));
        if (d.width <= 0 || d.height <= 0 || d.width > 16384 || d.height > 16384 ||
            uint64_t(d.width) * uint64_t(d.height) * 3ULL > 256ULL * 1024ULL * 1024ULL)
            throw std::runtime_error("Invalid video frame buffer dimensions");
        d.time_base = av_q2d(stream->time_base);
        const auto start_pts = size_t(d.stream) < header_start_pts.size()
                                   ? header_start_pts[d.stream]
                                   : stream->start_time;
        d.start = start_pts == AV_NOPTS_VALUE ? 0 : start_pts * d.time_base;
        d.diagnostics.video_time_base_num = stream->time_base.num;
        d.diagnostics.video_time_base_den = stream->time_base.den;
        d.diagnostics.video_start_pts = start_pts;
        d.diagnostics.video_start_offset = d.start;
        d.duration = stream->duration == AV_NOPTS_VALUE ? double(d.format->duration) / AV_TIME_BASE
                                                        : stream->duration * d.time_base;
        if (options.use_demux_timeline && stream->duration != AV_NOPTS_VALUE && stream->start_time != AV_NOPTS_VALUE)
            d.duration += std::max(0.0, stream->start_time * d.time_base - d.start);
        if (!std::isfinite(d.duration) || d.duration < 0)
            d.duration = 0;
        const double stream_fps = av_q2d(stream->avg_frame_rate);
        if (std::isfinite(stream_fps) && stream_fps > 0)
            d.fps = stream_fps;
        d.frame = av_frame_alloc();
        d.transfer_frame = av_frame_alloc();
        d.packet = av_packet_alloc();
        if (!d.frame || !d.transfer_frame || !d.packet)
            throw std::bad_alloc();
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
        const auto target = static_cast<int64_t>(std::llround((timestamp + d.start) / d.time_base));
        if (av_seek_frame(d.format, d.stream, target, AVSEEK_FLAG_BACKWARD) < 0)
            throw std::runtime_error("Cannot seek video for vocabulary sampling");
        d.codec->skip_frame = AVDISCARD_DEFAULT;
        avcodec_flush_buffers(d.codec);
        if (d.hdr_renderer)
            d.hdr_renderer->reset();
        av_frame_unref(d.frame);
        av_frame_unref(d.transfer_frame);
        av_packet_unref(d.packet);
        d.flushing = false;
        d.decoded = static_cast<int64_t>(std::llround(timestamp * d.fps));
        d.motion = Motion{};
    }

    std::vector<double> Video::keyframeTimestamps() const {
        const auto& d = *impl_;
        std::vector<double> times;
        if (d.options.causal_replay || d.is_image_sequence || d.vi_mono_reader || !d.format || d.stream < 0 ||
            !(d.time_base > 0.0))
            return times;
        auto* stream = d.format->streams[d.stream];
        const int count = avformat_index_get_entries_count(stream);
        for (int i = 0; i < count; ++i) {
            const auto* entry = avformat_index_get_entry(stream, i);
            if (entry && (entry->flags & AVINDEX_KEYFRAME) && entry->timestamp != AV_NOPTS_VALUE)
                times.push_back(entry->timestamp * d.time_base - d.start);
        }
        return times;
    }

    bool Video::seekForTarget(const double current_timestamp, const double target_timestamp) {
        auto& d = *impl_;
        if (d.options.causal_replay || d.is_image_sequence || d.vi_mono_reader || !d.format || d.stream < 0 ||
            !(d.time_base > 0.0)) {
            if (d.vi_mono_reader && !d.options.causal_replay && current_timestamp >= 0.0 &&
                (current_timestamp > target_timestamp + 0.015 || target_timestamp - current_timestamp > 2.0)) {
                d.vi_mono_reader->seek(target_timestamp);
                return true;
            }
            return false;
        }
        const bool need_backward = current_timestamp >= 0.0 && current_timestamp > target_timestamp + 0.015;
        auto* stream = d.format->streams[d.stream];
        const bool fast = d.options.fast_keyframe_seek;
        const bool is_hevc = stream->codecpar->codec_id == AV_CODEC_ID_HEVC;
        // HEVC CRA leading pictures can only exist when picture reordering is active.
        const bool reordered_hevc =
            is_hevc && (stream->codecpar->video_delay > 0 || d.codec->has_b_frames > 0);
        const bool preserve_hevc_leading_pictures =
            !fast && d.options.use_demux_timeline && reordered_hevc;
        const bool exact_keyframe_search = fast || is_hevc;
        const double search_ts = std::max(0.0, target_timestamp - (exact_keyframe_search ? 0.0 : 0.002));
        int64_t search_pts = static_cast<int64_t>(std::llround((search_ts + d.start) / d.time_base));
        // Allow the rig clock's nanosecond rounding, but never round up to a later frame.
        if (exact_keyframe_search && search_pts * d.time_base - d.start > search_ts + 0.5e-9)
            --search_pts;
        const int idx = av_index_search_timestamp(stream, search_pts, AVSEEK_FLAG_BACKWARD);
        if (idx >= 0) {
            const AVIndexEntry* entry = avformat_index_get_entry(stream, idx);
            // The index may contain the CRA's DTS, which comes before the PTS
            // of its leading pictures. Decode from the previous keyframe so
            // these pictures survive regardless of frame rate or reorder depth.
            if (preserve_hevc_leading_pictures && entry && idx > 0) {
                const int previous = av_index_search_timestamp(stream, entry->timestamp - 1, AVSEEK_FLAG_BACKWARD);
                if (previous >= 0)
                    entry = avformat_index_get_entry(stream, previous);
            }
            if (entry && (entry->flags & AVINDEX_KEYFRAME) != 0) {
                const double kf_ts = entry->timestamp * d.time_base - d.start;
                if (std::isfinite(kf_ts)) {
                    // HEVC may need subsequent pictures to drain the reorder queue.
                    d.codec->skip_frame = AVDISCARD_DEFAULT;
                    const double min_skip = fast ? 0.15 : (!preserve_hevc_leading_pictures ? 0.10 : 0.35);
                    const bool initial_skip = current_timestamp < 0.0 && kf_ts > min_skip;
                    const bool forward_skip = current_timestamp >= 0.0 && kf_ts > current_timestamp + min_skip;
                    if (need_backward || initial_skip || forward_skip) {
                        if (av_seek_frame(d.format, d.stream, entry->timestamp, AVSEEK_FLAG_BACKWARD) >= 0) {
                            avcodec_flush_buffers(d.codec);
                            if (d.hdr_renderer)
                                d.hdr_renderer->reset();
                            av_frame_unref(d.frame);
                            av_frame_unref(d.transfer_frame);
                            av_packet_unref(d.packet);
                            d.flushing = false;
                            d.decoded = static_cast<int64_t>(std::llround(std::max(0.0, kf_ts) * d.fps));
                            d.motion = Motion{};
                            return true;
                        }
                    }
                    return false;
                }
            }
        }
        d.codec->skip_frame = AVDISCARD_DEFAULT;
        // Fallback when container lacks a keyframe index.
        if (fast)
            return false;
        if (preserve_hevc_leading_pictures) {
            if (!need_backward)
                return false;
            seek(0.0);
            return true;
        }
        if (need_backward || (current_timestamp < 0.0 && target_timestamp > 2.0) ||
            (current_timestamp >= 0.0 && target_timestamp - current_timestamp > 3.5)) {
            seek(std::max(0.0, target_timestamp - 0.5));
            return true;
        }
        return false;
    }

    bool Video::next(VideoFrame& output, const double minimum_timestamp,
                     const std::chrono::steady_clock::time_point preview_deadline) {
        pinVideoWorkerIfConfigured();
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
            const int received = avcodec_receive_frame(d.codec, d.frame);
            if (received == 0) {
                if (d.decoded == 0 && d.display_rotation == 0)
                    d.display_rotation = io::video::frameDisplayRotation(*d.frame);
                const double time = d.frame->best_effort_timestamp == AV_NOPTS_VALUE
                                        ? d.decoded / d.fps
                                        : d.frame->best_effort_timestamp * d.time_base - d.start;
                ++d.decoded;
                ++d.diagnostics.decoded_frames;
                const double frame_decode_seconds = d.pending_decode_seconds + elapsed(receive_started);
                d.pending_decode_seconds = 0.0;
                // This aggregate includes every decoded source frame,
                // including the 120-fps frames skipped before conversion.
                d.diagnostics.decode_seconds += frame_decode_seconds;
                if (time + 1e-6 < minimum_timestamp &&
                    (preview_deadline == std::chrono::steady_clock::time_point::max() ||
                     std::chrono::steady_clock::now() < preview_deadline))
                    continue;
                io::video::restoreCuvidFullRange(d.frame, d.codec, d.format->streams[d.stream]->codecpar);
                if (d.options.causal_replay &&
                    d.options.source_epoch.time_since_epoch().count() != 0 &&
                    d.frame->best_effort_timestamp != AV_NOPTS_VALUE) {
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
                if (d.frame->width <= 0 || d.frame->height <= 0 ||
                    d.frame->width != d.source_width || d.frame->height != d.source_height)
                    throw std::runtime_error("Video dimensions changed during tracking");
                output.display_rotation = d.display_rotation;
                output.source_stream_index = d.stream;
                output.timestamp = std::max(0.0, time);
                output.source_pts = d.frame->pts;
                output.source_best_effort_pts = d.frame->best_effort_timestamp;
                output.source_dts = d.frame->pkt_dts;
                output.source_time_base_num = d.format->streams[d.stream]->time_base.num;
                output.source_time_base_den = d.format->streams[d.stream]->time_base.den;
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
                const bool decoded_on_hw = d.using_hw_decode && d.frame->format == AV_PIX_FMT_CUDA;
                const bool download_rgb = d.options.download_rgb && !d.options.retain_cpu_preview;
                bool converted_on_gpu = false;
                AVFrame* source = d.frame;
                const io::video::CubeLut* const lut = d.resolved_color.lut.get();
                if (decoded_on_hw) {
                    const auto* frames = d.frame->hw_frames_ctx
                                             ? reinterpret_cast<const AVHWFramesContext*>(d.frame->hw_frames_ctx->data)
                                             : nullptr;
                    const AVPixelFormat sw_format = frames
                                                        ? static_cast<AVPixelFormat>(frames->sw_format)
                                                        : AV_PIX_FMT_NONE;
                    const bool p010 = sw_format == AV_PIX_FMT_P010LE;
                    d.diagnostics.source_is_p010 = p010;
                    if (!d.hdr_renderer && (sw_format == AV_PIX_FMT_NV12 || p010) &&
                        d.frame->data[0] && d.frame->data[1]) {
                        const bool full_range = frame_full_range(d.frame, d.codec);
                        const ChromaDecision chroma =
                            resolve_chroma_location(d.frame, d.codec, d.options.color_matrix);
                        record_color_diagnostics(d.diagnostics, d.options, d.frame, d.codec,
                                                 full_range, chroma, true);
                        // Only host consumers can reuse the conversion buffer. Device
                        // consumers may retain each returned tensor across calls to next().
                        auto& rgb = download_rgb ? d.download_staging : output.rgb;
                        if (!rgb.is_valid()) {
                            const core::CUDAStreamGuard guard(d.cuda_stream);
                            rgb = core::Tensor::empty({size_t(d.height), size_t(d.width), 3},
                                                      core::Device::CUDA, core::DataType::UInt8);
                            rgb.set_stream(d.cuda_stream);
                        }
                        // Order non-blocking conversion after FFmpeg's NVDEC stream on every frame,
                        // including reused download_staging and stream-matched pool hits.
                        cudaStream_t nvdec_stream = nullptr;
                        if (frames && frames->device_ctx && frames->device_ctx->hwctx) {
                            const auto* cuda_hw = static_cast<const AVCUDADeviceContext*>(frames->device_ctx->hwctx);
                            nvdec_stream = reinterpret_cast<cudaStream_t>(cuda_hw->stream);
                        } else if (d.hw_device && d.hw_device->data) {
                            const auto* hw_dev = reinterpret_cast<const AVHWDeviceContext*>(d.hw_device->data);
                            if (hw_dev->hwctx) {
                                const auto* cuda_hw = static_cast<const AVCUDADeviceContext*>(hw_dev->hwctx);
                                nvdec_stream = reinterpret_cast<cudaStream_t>(cuda_hw->stream);
                            }
                        }
                        if (!core::bridgeStreams(nvdec_stream, d.cuda_stream))
                            throw std::runtime_error("Cannot synchronize NVDEC surface with CUDA conversion stream");
                        if (cudaEventRecord(d.convert_begin, d.cuda_stream) != cudaSuccess)
                            throw std::runtime_error("Cannot record video CUDA conversion timing");
                        std::optional<io::video::YuvSurface> lut_surface;
                        if (lut) {
                            lut_surface = io::video::yuvSurfaceFromFrame(
                                *d.frame, d.format->streams[d.stream]->codecpar, true,
                                d.resolved_color.default_full_range);
                            io::video::yuvToRgbLutCuda(*lut_surface, lut, rgb.ptr<uint8_t>(),
                                                       d.width, d.height, d.cuda_stream);
                        } else {
                            cuda::yuv_to_rgb_resize({d.frame->data[0], d.frame->data[1],
                                                     static_cast<size_t>(d.frame->linesize[0]),
                                                     static_cast<size_t>(d.frame->linesize[1]),
                                                     d.frame->width, d.frame->height, p010,
                                                     full_range, chroma.selected},
                                                    rgb,
                                                    configured_matrix(d.options.color_matrix),
                                                    d.cuda_stream);
                        }
                        // Optional high-res luma capture on GPU (~18us) for keyframe-only final BA refinement.
                        if (d.options.native_luma_max_width > d.width &&
                            d.frame->width * 4 >= d.width * 5) {
                            const int lw = std::min(d.frame->width, d.options.native_luma_max_width) & ~1;
                            const int lh = std::max(2, (d.frame->height * lw / d.frame->width) & ~1);
                            if (lw > d.width && lh > d.height) {
                                output.highres_luma = core::Tensor::empty(
                                    {size_t(lh), size_t(lw)}, core::Device::CUDA, core::DataType::UInt8);
                                output.highres_luma.set_stream(d.cuda_stream);
                                if (lut_surface) {
                                    // Features must see the same transformed picture as the RGB image.
                                    io::video::yuvToLumaLutCuda(*lut_surface, lut, output.highres_luma.ptr<uint8_t>(),
                                                                lw, lh, d.cuda_stream);
                                } else {
                                    cuda::extract_luma_u8_resize({d.frame->data[0], nullptr,
                                                                  static_cast<size_t>(d.frame->linesize[0]), 0,
                                                                  d.frame->width, d.frame->height, p010,
                                                                  full_range, chroma.selected},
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
                        av_frame_unref(d.transfer_frame);
                        if (av_hwframe_transfer_data(d.transfer_frame, d.frame, 0) < 0)
                            throw std::runtime_error("Cannot transfer NVDEC frame to CPU");
                        if (av_frame_copy_props(d.transfer_frame, d.frame) < 0)
                            throw std::runtime_error("Cannot copy NVDEC frame color metadata");
                        if (d.transfer_frame->width <= 0 || d.transfer_frame->height <= 0 ||
                            d.transfer_frame->width != d.source_width ||
                            d.transfer_frame->height != d.source_height ||
                            !d.transfer_frame->data[0] || d.transfer_frame->linesize[0] == 0) {
                            throw std::runtime_error("Transferred NVDEC frame dimensions or layout invalid");
                        }
                        ++d.diagnostics.hw_to_cpu_transfers;
                        source = d.transfer_frame;
                    }
                }
                if (d.hdr_renderer) {
                    const auto* stream = d.format->streams[d.stream];
                    io::video::inheritHdrStreamColorimetry(source, stream->codecpar, d.resolved_color.hdr_format);
                    std::string error;
                    io::HdrTonemapTiming timing{};
                    if (!d.hdr_renderer->tonemapToSdr(source, stream, d.resolved_color.hdr_format,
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
                    record_color_diagnostics(d.diagnostics, d.options, source, d.codec,
                                             frame_full_range(source, d.codec),
                                             resolve_chroma_location(source, d.codec, d.options.color_matrix), true);
                    output.rgb = core::Tensor::empty({size_t(d.height), size_t(d.width), 3},
                                                     core::Device::CPU, core::DataType::UInt8);
                    io::video::frameToRgbLutCpu(*source, d.format->streams[d.stream]->codecpar, *lut,
                                                d.resolved_color.default_full_range, output.rgb.ptr<uint8_t>(),
                                                d.width, d.height);
                } else if (!converted_on_gpu) {
                    d.diagnostics.color_conversion_backend = "swscale";
                    d.diagnostics.source_is_p010 =
                        static_cast<AVPixelFormat>(source->format) == AV_PIX_FMT_P010LE;
                    const bool full_range = frame_full_range(source, d.codec);
                    const ChromaDecision chroma =
                        resolve_chroma_location(source, d.codec, d.options.color_matrix);
                    record_color_diagnostics(d.diagnostics, d.options, source, d.codec,
                                             full_range, chroma,
                                             d.options.color_matrix != VideoColorMatrix::SoftwareDefault);
                    const AVPixelFormat src_fmt = static_cast<AVPixelFormat>(source->format);
                    if (d.options.color_matrix == VideoColorMatrix::SoftwareDefault) {
                        d.scaler = sws_getCachedContext(d.scaler, source->width, source->height,
                                                        src_fmt, d.width, d.height, AV_PIX_FMT_RGB24,
                                                        SWS_BILINEAR, nullptr, nullptr, nullptr);
                        d.scaler_explicit = false;
                    } else if (!d.scaler || !d.scaler_explicit ||
                               d.scaler_src_w != source->width || d.scaler_src_h != source->height ||
                               d.scaler_dst_w != d.width || d.scaler_dst_h != d.height ||
                               d.scaler_src_fmt != src_fmt ||
                               d.scaler_chroma != static_cast<int>(chroma.selected)) {
                        SwsContext* replacement = make_explicit_scaler(
                            source->width, source->height, src_fmt, d.width, d.height, chroma.selected);
                        sws_freeContext(d.scaler);
                        d.scaler = replacement;
                        d.scaler_src_w = source->width;
                        d.scaler_src_h = source->height;
                        d.scaler_dst_w = d.width;
                        d.scaler_dst_h = d.height;
                        d.scaler_src_fmt = src_fmt;
                        d.scaler_chroma = static_cast<int>(chroma.selected);
                        d.scaler_explicit = true;
                    }
                    if (!d.scaler)
                        throw std::runtime_error("Cannot convert video pixels");
                    set_explicit_sws_matrix(d.scaler, d.options.color_matrix, source,
                                            d.codec->color_range);
                    output.rgb = core::Tensor::empty({size_t(d.height), size_t(d.width), 3},
                                                     core::Device::CPU, core::DataType::UInt8);
                    uint8_t* destination[] = {output.rgb.ptr<uint8_t>(), nullptr, nullptr, nullptr};
                    int strides[] = {d.width * 3, 0, 0, 0};
                    if (sws_scale(d.scaler, source->data, source->linesize, 0, source->height,
                                  destination, strides) != d.height)
                        throw std::runtime_error("Video conversion failed");
                }
                if (lut) {
                    // The LUT path follows the stream's own colorimetry, not options.color_matrix.
                    const auto used = io::video::frameColorimetry(*source, d.format->streams[d.stream]->codecpar,
                                                                  true, d.resolved_color.default_full_range);
                    d.diagnostics.selected_color_matrix = matrix_code(used.matrix);
                    d.diagnostics.selected_color_matrix_name =
                        ffmpeg_enum_name(av_color_space_name(static_cast<AVColorSpace>(used.matrix)));
                    d.diagnostics.selected_chroma_location = used.chroma_location;
                    d.diagnostics.selected_chroma_location_name =
                        ffmpeg_enum_name(av_chroma_location_name(static_cast<AVChromaLocation>(used.chroma_location)));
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
                    // Queue the copy before the one wait that also protects the NVDEC surface.
                    if (download_rgb)
                        output.rgb = d.download_staging.to(core::Device::CPU, d.cuda_stream);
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
            if (received == AVERROR_EOF)
                return false;
            if (received != AVERROR(EAGAIN))
                throw std::runtime_error("Video decode failed");
            if (d.flushing)
                throw std::runtime_error("Video decoder stalled at end of stream");
            int read = 0;
            while (!d.stop.stop_requested()) {
                av_packet_unref(d.packet);
                read = av_read_frame(d.format, d.packet);
                if (read < 0)
                    break;
                if (d.packet->stream_index == d.stream) {
                    if (d.options.keyframes_only && !(d.packet->flags & AV_PKT_FLAG_KEY)) {
                        av_packet_unref(d.packet);
                        continue;
                    }
                    break;
                }
                if (d.packet->stream_index >= 0 &&
                    d.packet->stream_index < static_cast<int>(d.format->nb_streams)) {
                    AVStream* packet_stream = d.format->streams[d.packet->stream_index];
                    const bool is_dji_metadata = d.attitude_stream >= 0 &&
                                                 d.packet->stream_index == d.attitude_stream;
                    const bool has_callback_metadata = d.options.metadata_callback &&
                                                       packet_stream->codecpar &&
                                                       packet_stream->codecpar->codec_tag == MKTAG('d', 'j', 'm', 'd');
                    if (((is_dji_metadata && d.packet->size > 0) || has_callback_metadata) && d.packet->size >= 0 &&
                        d.packet->size <= 16 * 1024 * 1024) {
                        if (has_callback_metadata) {
                            const bool callback_has_pts = d.packet->pts != AV_NOPTS_VALUE;
                            const double callback_tb = av_q2d(packet_stream->time_base);
                            const bool callback_timed = callback_has_pts &&
                                                        std::isfinite(callback_tb) && callback_tb > 0.0 && d.time_base > 0.0;
                            if (d.options.causal_replay && !callback_timed) {
                                d.diagnostics.metadata_callback_timing_missing = true;
                                throw std::runtime_error("Causal metadata callback requires original packet PTS and time base");
                            }
                            if (d.options.causal_replay) {
                                if (d.options.source_epoch.time_since_epoch().count() == 0)
                                    throw std::runtime_error("Causal metadata callback requires a source epoch");
                                const double callback_time = d.packet->pts * callback_tb - d.start;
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
                                .bytes = std::string_view(reinterpret_cast<const char*>(d.packet->data),
                                                          static_cast<size_t>(d.packet->size)),
                                .container_stream_index = d.packet->stream_index,
                                .pts = d.packet->pts,
                                .dts = d.packet->dts,
                                .start_pts = packet_stream->start_time,
                                .selected_video_start_pts = d.diagnostics.video_start_pts,
                                .time_base_num = packet_stream->time_base.num,
                                .time_base_den = packet_stream->time_base.den,
                                .selected_video_time_base_num = d.diagnostics.video_time_base_num,
                                .selected_video_time_base_den = d.diagnostics.video_time_base_den};
                            d.options.metadata_callback(callback_packet);
                            ++d.diagnostics.metadata_callback_packets;
                        }
                        if (!is_dji_metadata || d.packet->size <= 0)
                            continue;
                        bool release_metadata = true;
                        const bool has_metadata_pts = d.packet->pts != AV_NOPTS_VALUE;
                        const int64_t metadata_timestamp = has_metadata_pts ? d.packet->pts : d.packet->dts;
                        const double metadata_time_base = av_q2d(packet_stream->time_base);
                        const double metadata_start = packet_stream->start_time == AV_NOPTS_VALUE
                                                          ? 0.0
                                                          : packet_stream->start_time * metadata_time_base;
                        std::optional<double> packet_time;
                        if (metadata_timestamp != AV_NOPTS_VALUE && std::isfinite(metadata_time_base) &&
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
                            d.motion.ingest({reinterpret_cast<const char*>(d.packet->data),
                                             static_cast<size_t>(d.packet->size)},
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
                }
            }
            if (d.stop.stop_requested())
                return false;
            if (read < 0 && read != AVERROR_EOF)
                throw std::runtime_error("Cannot read video packet");
            if (read >= 0 && d.packet->stream_index == d.stream) {
                if (d.options.causal_replay)
                    ++d.diagnostics.causal_packets_seen;
                const bool has_pts = d.packet->pts != AV_NOPTS_VALUE;
                if (d.options.causal_replay && has_pts)
                    ++d.diagnostics.causal_packets_with_pts;
                if (d.options.causal_replay &&
                    d.options.source_epoch.time_since_epoch().count() != 0 && d.time_base > 0.0) {
                    // Gate by PTS whenever available. DTS can be earlier than
                    // a B-frame's presentation timestamp and would expose
                    // future pixels during a causal replay.
                    const int64_t packet_timestamp = has_pts ? d.packet->pts : d.packet->dts;
                    if (packet_timestamp != AV_NOPTS_VALUE) {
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
            d.flushing = read == AVERROR_EOF;
            const auto submit_started = std::chrono::steady_clock::now();
            if (avcodec_send_packet(d.codec, d.flushing ? nullptr : d.packet) < 0)
                throw std::runtime_error("Cannot submit video packet");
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
        return impl_->codec ? impl_->codec->width : impl_->width;
    }
    int Video::sourceHeight() const {
        if (impl_->source_height > 0)
            return impl_->source_height;
        return impl_->codec ? impl_->codec->height : impl_->height;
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

        AVFormatContext* raw = nullptr;
        if (avformat_open_input(&raw, core::path_to_utf8(source).c_str(), nullptr, nullptr) < 0)
            throw std::runtime_error("Cannot open video file '" + core::path_to_utf8(source) + "'");
        const auto close_fmt = [](AVFormatContext* ctx) { avformat_close_input(&ctx); };
        std::unique_ptr<AVFormatContext, decltype(close_fmt)> fmt(raw, close_fmt);
        if (avformat_find_stream_info(fmt.get(), nullptr) < 0)
            throw std::runtime_error("Cannot read video stream information from '" + core::path_to_utf8(source) + "'");

        int stream_idx = -1;
        const bool allow_sw = (decoder == VideoDecoder::Software) || allow_cpu_fallback;
        const bool allow_hw = (decoder != VideoDecoder::Software);
        if (video_stream_index) {
            const int selected = *video_stream_index;
            if (selected < 0 || selected >= static_cast<int>(fmt->nb_streams))
                throw std::runtime_error("Requested video stream index is out of range");
            const AVStream* selected_stream = fmt->streams[selected];
            if (!io::video::isNonAttachedVideoStream(selected_stream))
                throw std::runtime_error("Requested video stream is not a non-attached video stream");
            stream_idx = selected;
        } else {
            stream_idx = io::video::selectDecodableVideoStream(
                fmt.get(), allow_sw, allow_hw, [](const AVCodecID id) noexcept {
                    const char* const name = hw_decoder_name(id);
                    return name && avcodec_find_decoder_by_name(name) != nullptr;
                });
            if (stream_idx < 0) {
                const int fallback = av_find_best_stream(fmt.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
                if (fallback >= 0 && io::video::isNonAttachedVideoStream(fmt->streams[fallback])) {
                    throw std::runtime_error(io::video::unsupportedVideoDecoderMessage(
                        fmt->streams[fallback]->codecpar->codec_id, allow_hw));
                }
            }
        }
        if (stream_idx < 0)
            throw std::runtime_error(video_stream_index
                                         ? "Requested video stream has no supported decoder"
                                         : "No supported video stream");
        const AVCodecID preflight_codec_id = fmt->streams[stream_idx]->codecpar->codec_id;
        const bool has_sw = io::video::findSoftwareVideoDecoder(preflight_codec_id) != nullptr;
        const char* const preflight_hw = hw_decoder_name(preflight_codec_id);
        const bool has_hw = preflight_hw && avcodec_find_decoder_by_name(preflight_hw) != nullptr;
        if (decoder == VideoDecoder::Software && !has_sw)
            throw std::runtime_error(io::video::unsupportedVideoDecoderMessage(preflight_codec_id, false));
        if (!has_sw && !has_hw)
            throw std::runtime_error(io::video::unsupportedVideoDecoderMessage(preflight_codec_id, true));

        std::optional<io::video::ResolvedVideoColor> resolved;
        if (resolved_colors) {
            if (const auto found = resolved_colors->find(source, stream_idx);
                found && found->settled()) {
                resolved = found;
            }
        }
        if (!resolved)
            resolved = resolveStreamColor(color, *fmt, stream_idx, source);
        fmt.reset();
        preflightSingleHdrStream(source, stream_idx, *resolved, stop, decoder, allow_cpu_fallback);
    }

    static void extractNativeVideoFramesImpl(
        const std::filesystem::path& source,
        std::optional<int> video_stream_index,
        VideoColorMatrix color_matrix,
        std::vector<NativeFrameRequest> requests,
        const std::function<void(uint64_t user_id, const core::Tensor& rgb_cpu)>& on_frame,
        std::stop_token stop, const bool reuse_identical_requests, const bool keep_decoded_device,
        const io::video::VideoColorOptions& color,
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_colors,
        const int software_decode_threads) {
        if (requests.empty() || !on_frame || stop.stop_requested())
            return;
        if (isViMcapCapture(source)) {
            extractNativeViMcapFrames(source, video_stream_index, std::move(requests), on_frame, stop);
            return;
        }
        VideoOptions vopts;
        vopts.decoder = VideoDecoder::Auto;
        vopts.color_matrix = color_matrix;
        vopts.allow_cpu_fallback = true;
        vopts.retain_cpu_preview = false;
        vopts.download_rgb = !keep_decoded_device;
        vopts.software_decode_threads = software_decode_threads;
        vopts.read_motion_metadata = false;
        vopts.video_stream_index = video_stream_index;
        vopts.color = color;
        vopts.resolved_colors = std::move(resolved_colors);
        vopts.use_demux_timeline = std::ranges::any_of(requests, &NativeFrameRequest::exact_timestamp);
        auto video = std::make_unique<Video>(source, /*max_width=*/0, stop, vopts);

        const auto diagnostics = video->diagnostics();
        const auto exactSourcePts = [](const NativeFrameRequest& request) {
            return request.exact_timestamp && request.source_pts != AV_NOPTS_VALUE;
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
        size_t delivered = 0;
        for (const auto& req : requests) {
            if (stop.stop_requested())
                break;
            if (previous && req.timestamp == previous->timestamp && req.source_pts == previous->source_pts &&
                req.exact_timestamp == previous->exact_timestamp) {
                on_frame(req.user_id, previous_rgb);
                ++delivered;
                continue;
            }
            previous.reset();
            const bool exact_pts = exactSourcePts(req);
            const double target_ts = targetTime(req);
            const bool need_rewind = current_ts >= 0.0 && target_ts <= current_ts + 1e-4;
            bool seek_ok = false;
            try {
                seek_ok = video->seekForTarget(current_ts, target_ts);
            } catch (const std::exception& e) {
                LOG_DEBUG("Native frame seek fallback to linear decode at t={:.3f}s: {}", req.timestamp, e.what());
                seek_ok = false;
            }
            if (need_rewind && !seek_ok) {
                LOG_DEBUG("Backward seek to t={:.3f}s (from {:.3f}s) did not rewind; reopening '{}'",
                          target_ts, current_ts, core::path_to_utf8(source));
                video = std::make_unique<Video>(source, /*max_width=*/0, stop, vopts);
                try {
                    video->seekForTarget(-1.0, target_ts);
                } catch (const std::exception& e) {
                    LOG_DEBUG("Fresh-open forward seek fallback at t={:.3f}s: {}", req.timestamp, e.what());
                }
            }
            const double min_ts = req.exact_timestamp ? target_ts : std::max(0.0, target_ts - 0.002);
            if (!video->next(frame, min_ts)) {
                if (stop.stop_requested())
                    break;
                if (req.exact_timestamp)
                    throw std::runtime_error(LOC("capture.err_panorama_timeline"));
                throw std::runtime_error(std::format(
                    "Native video extraction from '{}' reached unexpected EOF at t={:.3f}s "
                    "(delivered {}/{} frames)",
                    core::path_to_utf8(source), req.timestamp, delivered, requests.size()));
            }
            current_ts = frame.timestamp;
            if (req.exact_timestamp) {
                if (exact_pts ? frame.source_pts != req.source_pts : std::abs(frame.timestamp - req.timestamp) > 1e-6)
                    throw std::runtime_error(LOC("capture.err_panorama_timeline"));
            }
            if (!frame.rgb.is_valid()) {
                throw std::runtime_error(std::format(
                    "Native video extraction from '{}' decoded an empty frame at t={:.3f}s "
                    "(delivered {}/{} frames)",
                    core::path_to_utf8(source), req.timestamp, delivered, requests.size()));
            }
            const auto rgb = frame.rgb.contiguous();
            if (reuse_identical_requests) {
                previous = req;
                previous_rgb = rgb;
            }
            on_frame(req.user_id, rgb);
            ++delivered;
        }
    }

    void extractNativeVideoFrames(
        const std::filesystem::path& source,
        std::optional<int> video_stream_index,
        VideoColorMatrix color_matrix,
        std::vector<NativeFrameRequest> requests,
        const std::function<void(uint64_t, const core::Tensor&)>& on_frame,
        std::stop_token stop, const bool reuse_identical_requests, const bool keep_decoded_device,
        const io::video::VideoColorOptions& color,
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_colors) {
        extractNativeVideoFramesImpl(source, video_stream_index, color_matrix, std::move(requests), on_frame,
                                     stop, reuse_identical_requests, keep_decoded_device, color,
                                     std::move(resolved_colors), 0);
    }

    NativeVideoExtractWorkerPlan planNativeVideoExtractWorkers(
        const size_t num_groups,
        const size_t total_chunks,
        const size_t total_requests,
        const size_t hw_cores,
        const size_t reserved_cpu_threads) {
        NativeVideoExtractWorkerPlan plan;
        if (num_groups == 0 || total_chunks == 0)
            return plan;

        // Bound full-resolution decoder memory independently of capture length.
        // Long dual-stream captures saturate dual NVDEC engines with up to 4 HW workers.
        const size_t min_hw_workers =
            (total_chunks >= 16 && total_requests >= 512)
                ? NativeVideoExtractWorkerPlan::kMaxHwDecodeWorkers
                : size_t(2);
        plan.num_hw_workers = std::min<size_t>({
            std::max<size_t>(num_groups, min_hw_workers),
            total_chunks,
            NativeVideoExtractWorkerPlan::kMaxHwDecodeWorkers,
        });
        const size_t budget = NativeVideoExtractWorkerPlan::cpuBudget(hw_cores, reserved_cpu_threads);
        const size_t avail_cpu = budget > plan.num_hw_workers ? budget - plan.num_hw_workers : 0;
        if (total_requests >= 96 && total_chunks > plan.num_hw_workers && avail_cpu >= 6) {
            // Keep the two-helper cap when three or four hardware decoders are active.
            if (plan.num_hw_workers <= 2 && avail_cpu >= 20 && total_chunks >= plan.num_hw_workers + 6)
                plan.num_cpu_helpers = 3;
            else
                plan.num_cpu_helpers = (avail_cpu >= 12 && total_chunks >= plan.num_hw_workers + 4) ? 2 : 1;
            // Each helper also has a calling thread doing demux, conversion and callbacks.
            const size_t max_threads_each = plan.num_hw_workers >= 4 ? size_t(8) : size_t(10);
            plan.cpu_threads_each = static_cast<int>(std::min<size_t>(max_threads_each, avail_cpu / plan.num_cpu_helpers - 1));
        }
        return plan;
    }

    size_t nativeVideoExtractStartGroup(
        const size_t worker_index,
        const size_t worker_count,
        const size_t num_groups,
        const size_t phase_offset) {
        if (num_groups == 0 || worker_count == 0)
            return 0;
        return ((worker_index * num_groups) / worker_count + phase_offset) % num_groups;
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

        const size_t hw_cores = std::thread::hardware_concurrency();
        const size_t budget = NativeVideoExtractWorkerPlan::cpuBudget(hw_cores, reserved_cpu_threads);
        // Small batches or VI-MCAP / exact-timestamp streams use direct per-batch extraction.
        if (has_mcap || has_exact_ts || total_requests < 48) {
            std::mutex err_mutex;
            std::exception_ptr first_error;
            std::stop_source local_stop;
            std::stop_callback forward_stop(stop, [&] { local_stop.request_stop(); });
            const size_t num_workers = std::max<size_t>(1, std::min({batches.size(), size_t{3}, budget}));
            const size_t per_worker = budget / num_workers;
            const int sw_threads = static_cast<int>(std::clamp<size_t>(per_worker > 1 ? per_worker - 1 : 1, 1, 4));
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
                            extractNativeVideoFramesImpl(
                                b.source, b.video_stream_index, color_matrix, std::move(b.requests),
                                on_frame, local_stop.get_token(), reuse_identical_requests, keep_decoded_device,
                                color, resolved_colors, sw_threads);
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

        // Partition each stream's sorted requests into sequential chunks
        // without splitting identical (timestamp, source_pts) pairs (packed dual-fisheye).
        enum class GroupReadiness : uint8_t {
            Unprobed,
            Probing,
            HardwareOnly,
            SoftwareOnly,
            HardwareAndSoftware,
        };
        struct TrackedRequest {
            NativeFrameRequest request;
            size_t ordinal = 0;
        };
        struct GroupQueue {
            std::filesystem::path source;
            std::optional<int> stream_index;
            std::vector<std::vector<TrackedRequest>> chunks;
            std::deque<size_t> pending_chunks;
            GroupReadiness readiness = GroupReadiness::Unprobed;
            bool helpers_disabled = false;
            size_t in_flight = 0;
        };

        std::vector<std::unique_ptr<GroupQueue>> queues;
        queues.reserve(batches.size());
        // Keep the last chunks short when hardware and software workers share a stream.
        constexpr size_t chunk_target = 32;
        size_t total_chunks = 0;
        size_t next_ordinal = 0;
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
                size_t end = std::min(b.requests.size(), pos + chunk_target);
                if (reuse_identical_requests) {
                    while (end < b.requests.size() &&
                           b.requests[end].timestamp == b.requests[end - 1].timestamp &&
                           b.requests[end].source_pts == b.requests[end - 1].source_pts) {
                        ++end;
                    }
                }
                std::vector<TrackedRequest> chunk;
                chunk.reserve(end - pos);
                for (size_t i = pos; i < end; ++i)
                    chunk.push_back(TrackedRequest{b.requests[i], next_ordinal++});
                q->pending_chunks.push_back(q->chunks.size());
                q->chunks.push_back(std::move(chunk));
                pos = end;
            }
            total_chunks += q->chunks.size();
            queues.push_back(std::move(q));
        }

        const size_t num_groups = queues.size();
        const auto worker_plan = planNativeVideoExtractWorkers(
            num_groups, total_chunks, total_requests, hw_cores, reserved_cpu_threads);
        const size_t num_hw_workers = worker_plan.num_hw_workers;
        const size_t num_cpu_helpers = worker_plan.num_cpu_helpers;
        const int cpu_threads_each = worker_plan.cpu_threads_each;
        // Mixed hardware/software streams can fall back while helpers are active.
        const size_t helper_threads = num_cpu_helpers * (1 + static_cast<size_t>(std::max(0, cpu_threads_each)));
        const size_t auto_budget = budget > helper_threads ? budget - helper_threads : 0;
        const size_t per_hw = num_hw_workers > 0 ? auto_budget / num_hw_workers : 0;
        const int fallback_threads = static_cast<int>(std::clamp<size_t>(per_hw > 1 ? per_hw - 1 : 1, 1, 4));

        std::mutex err_mutex;
        std::exception_ptr first_error;
        std::stop_source local_stop;
        std::stop_callback forward_stop(stop, [&] { local_stop.request_stop(); });

        // Per-group readiness and stop-aware condition variable scheduling:
        // avoids startup-order races across mixed-codec groups, keeps CPU helpers off
        // hardware-only streams (e.g. AV1 without dav1d) and software-only streams, and
        // gracefully returns helper chunks to Auto workers if a software decoder fails.
        std::mutex sched_mutex;
        std::condition_variable_any sched_cv;
        std::vector<uint8_t> delivered(next_ordinal, 0u);
        size_t delivered_count = 0;

        auto has_pending_or_inflight_locked = [&]() -> bool {
            for (const auto& q : queues) {
                if (!q->pending_chunks.empty() || q->in_flight > 0)
                    return true;
            }
            return false;
        };

        auto helper_can_ever_claim_locked = [&]() -> bool {
            const size_t reserve = num_hw_workers > 0 ? size_t{2} : size_t{0};
            for (const auto& q : queues) {
                if (q->helpers_disabled)
                    continue;
                if (q->readiness == GroupReadiness::HardwareAndSoftware && q->pending_chunks.size() > reserve)
                    return true;
                if ((q->readiness == GroupReadiness::Unprobed || q->readiness == GroupReadiness::Probing) &&
                    (q->pending_chunks.size() > reserve || q->in_flight > 0))
                    return true;
            }
            return false;
        };

        auto run_worker = [&](const size_t pref_group, const VideoDecoder decoder_mode, const int sw_threads) {
            const bool is_helper = (decoder_mode == VideoDecoder::Software);
            const size_t reserve_for_hw = (is_helper && num_hw_workers > 0) ? size_t{2} : size_t{0};

            auto record_fatal = [&](std::exception_ptr ex) {
                {
                    std::lock_guard lock(err_mutex);
                    if (!first_error)
                        first_error = std::move(ex);
                }
                local_stop.request_stop();
                sched_cv.notify_all();
            };

            size_t open_group = SIZE_MAX;
            std::unique_ptr<Video> video;
            double current_ts = -1.0;

            auto open_group_video = [&](const size_t target_gi, const std::optional<int> target_stream) {
                video.reset();
                VideoOptions vopts;
                vopts.decoder = decoder_mode;
                vopts.color_matrix = color_matrix;
                vopts.allow_cpu_fallback = (decoder_mode != VideoDecoder::NVDEC);
                vopts.retain_cpu_preview = false;
                vopts.download_rgb = !keep_decoded_device;
                vopts.read_motion_metadata = false;
                vopts.video_stream_index = target_stream;
                vopts.color = color;
                vopts.resolved_colors = resolved_colors;
                vopts.software_decode_threads = sw_threads;
                video = std::make_unique<Video>(queues[target_gi]->source, /*max_width=*/0,
                                                local_stop.get_token(), vopts);
                open_group = target_gi;
                current_ts = -1.0;
            };

            try {
                while (!local_stop.stop_requested()) {
                    size_t gi = SIZE_MAX;
                    std::vector<TrackedRequest> chunk_copy;
                    std::optional<int> claimed_stream_index;
                    {
                        std::unique_lock lock(sched_mutex);
                        auto try_claim = [&]() -> bool {
                            for (size_t offset = 0; offset < num_groups; ++offset) {
                                const size_t idx = (pref_group + offset) % num_groups;
                                auto& q = *queues[idx];
                                if (is_helper) {
                                    if (q.helpers_disabled ||
                                        q.readiness != GroupReadiness::HardwareAndSoftware ||
                                        q.pending_chunks.size() <= reserve_for_hw) {
                                        continue;
                                    }
                                    gi = idx;
                                    const size_t ci = q.pending_chunks.front();
                                    q.pending_chunks.pop_front();
                                    chunk_copy = q.chunks[ci];
                                    claimed_stream_index = q.stream_index;
                                    ++q.in_flight;
                                    return true;
                                }
                                if (q.readiness == GroupReadiness::Probing)
                                    continue;
                                if (!q.pending_chunks.empty()) {
                                    gi = idx;
                                    const size_t ci = q.pending_chunks.front();
                                    q.pending_chunks.pop_front();
                                    chunk_copy = q.chunks[ci];
                                    claimed_stream_index = q.stream_index;
                                    if (q.readiness == GroupReadiness::Unprobed)
                                        q.readiness = GroupReadiness::Probing;
                                    ++q.in_flight;
                                    return true;
                                }
                            }
                            return false;
                        };

                        sched_cv.wait(lock, local_stop.get_token(), [&]() {
                            if (local_stop.stop_requested())
                                return true;
                            if (try_claim())
                                return true;
                            if (is_helper)
                                return !helper_can_ever_claim_locked();
                            return !has_pending_or_inflight_locked();
                        });
                        if (gi == SIZE_MAX || local_stop.stop_requested())
                            break;
                    }

                    size_t req_pos = 0;
                    auto finish_chunk = [&](const bool requeue_remaining, const bool disable_helpers) {
                        std::lock_guard lock(sched_mutex);
                        auto& q = *queues[gi];
                        if (!is_helper && q.readiness == GroupReadiness::Probing)
                            q.readiness = GroupReadiness::Unprobed;
                        if (disable_helpers)
                            q.helpers_disabled = true;
                        if (requeue_remaining && req_pos < chunk_copy.size()) {
                            std::vector<TrackedRequest> rem(chunk_copy.begin() + static_cast<std::ptrdiff_t>(req_pos),
                                                            chunk_copy.end());
                            const size_t new_ci = q.chunks.size();
                            q.chunks.push_back(std::move(rem));
                            q.pending_chunks.push_front(new_ci);
                        }
                        if (q.in_flight > 0)
                            --q.in_flight;
                        sched_cv.notify_all();
                    };

                    if (gi != open_group || !video) {
                        try {
                            open_group_video(gi, claimed_stream_index);
                            if (!is_helper) {
                                const auto diag = video->diagnostics();
                                std::lock_guard lock(sched_mutex);
                                auto& q = *queues[gi];
                                if (!q.stream_index && diag.video_stream_index >= 0) {
                                    q.stream_index = diag.video_stream_index;
                                    claimed_stream_index = q.stream_index;
                                }
                                if (diag.hardware_active && diag.software_decoder_available) {
                                    q.readiness = GroupReadiness::HardwareAndSoftware;
                                } else if (diag.hardware_active) {
                                    q.readiness = GroupReadiness::HardwareOnly;
                                } else {
                                    q.readiness = GroupReadiness::SoftwareOnly;
                                }
                                sched_cv.notify_all();
                            }
                        } catch (const std::exception& e) {
                            if (is_helper && num_hw_workers > 0) {
                                LOG_WARN("CPU helper decoder disabled for '{}': {} (handing chunk back to Auto workers)",
                                         core::path_to_utf8(queues[gi]->source), e.what());
                                video.reset();
                                open_group = SIZE_MAX;
                                finish_chunk(/*requeue_remaining=*/true, /*disable_helpers=*/true);
                                continue;
                            }
                            finish_chunk(/*requeue_remaining=*/false, /*disable_helpers=*/false);
                            throw;
                        }
                    }

                    VideoFrame frame;
                    std::optional<NativeFrameRequest> previous;
                    core::Tensor previous_rgb;
                    bool helper_fallback = false;
                    for (; req_pos < chunk_copy.size(); ++req_pos) {
                        if (local_stop.stop_requested())
                            break;
                        const auto& tracked = chunk_copy[req_pos];
                        const auto& req = tracked.request;
                        if (previous && req.timestamp == previous->timestamp && req.source_pts == previous->source_pts) {
                            on_frame(req.user_id, previous_rgb);
                            std::lock_guard lock(sched_mutex);
                            if (!delivered[tracked.ordinal]) {
                                delivered[tracked.ordinal] = 1u;
                                ++delivered_count;
                            }
                            continue;
                        }
                        previous.reset();
                        const bool need_rewind = current_ts >= 0.0 && req.timestamp <= current_ts + 1e-4;
                        bool seek_ok = false;
                        try {
                            seek_ok = video->seekForTarget(current_ts, req.timestamp);
                        } catch (const std::exception& e) {
                            LOG_DEBUG("Native frame seek fallback to linear decode at t={:.3f}s: {}",
                                      req.timestamp, e.what());
                            seek_ok = false;
                        }
                        if (need_rewind && !seek_ok) {
                            // Never satisfy an earlier/requeued request from a decoder already at or past
                            // req.timestamp: reopen fresh from 0.0 so minimum-timestamp decode cannot return
                            // a later frame under the earlier frame's ID.
                            LOG_DEBUG("Backward seek to t={:.3f}s (from {:.3f}s) did not rewind; reopening '{}'",
                                      req.timestamp, current_ts, core::path_to_utf8(queues[gi]->source));
                            try {
                                open_group_video(gi, claimed_stream_index);
                                try {
                                    video->seekForTarget(-1.0, req.timestamp);
                                } catch (const std::exception& e) {
                                    LOG_DEBUG("Fresh-open forward seek fallback at t={:.3f}s: {}",
                                              req.timestamp, e.what());
                                }
                            } catch (const std::exception& e) {
                                if (is_helper && num_hw_workers > 0) {
                                    LOG_WARN("CPU helper reopen failed on '{}': {} (returning remaining frames to Auto workers)",
                                             core::path_to_utf8(queues[gi]->source), e.what());
                                    video.reset();
                                    open_group = SIZE_MAX;
                                    helper_fallback = true;
                                    break;
                                }
                                finish_chunk(/*requeue_remaining=*/false, /*disable_helpers=*/false);
                                throw;
                            }
                        }
                        const double min_ts = std::max(0.0, req.timestamp - 0.002);
                        bool got_frame = false;
                        try {
                            got_frame = video->next(frame, min_ts);
                        } catch (const std::exception& e) {
                            if (is_helper && num_hw_workers > 0) {
                                LOG_WARN("CPU helper decode error on '{}': {} (returning remaining frames to Auto workers)",
                                         core::path_to_utf8(queues[gi]->source), e.what());
                                video.reset();
                                open_group = SIZE_MAX;
                                helper_fallback = true;
                                break;
                            }
                            finish_chunk(/*requeue_remaining=*/false, /*disable_helpers=*/false);
                            throw;
                        }
                        if (!got_frame) {
                            if (local_stop.stop_requested())
                                break;
                            if (is_helper && num_hw_workers > 0) {
                                video.reset();
                                open_group = SIZE_MAX;
                                helper_fallback = true;
                                break;
                            }
                            finish_chunk(/*requeue_remaining=*/false, /*disable_helpers=*/false);
                            throw std::runtime_error(std::format(
                                "Native video extraction from '{}' reached unexpected EOF at t={:.3f}s",
                                core::path_to_utf8(queues[gi]->source), req.timestamp));
                        }
                        current_ts = frame.timestamp;
                        if (!frame.rgb.is_valid()) {
                            if (is_helper && num_hw_workers > 0) {
                                video.reset();
                                open_group = SIZE_MAX;
                                helper_fallback = true;
                                break;
                            }
                            finish_chunk(/*requeue_remaining=*/false, /*disable_helpers=*/false);
                            throw std::runtime_error(std::format(
                                "Native video extraction from '{}' decoded an empty frame at t={:.3f}s",
                                core::path_to_utf8(queues[gi]->source), req.timestamp));
                        }
                        const auto rgb = frame.rgb.contiguous();
                        if (reuse_identical_requests) {
                            previous = req;
                            previous_rgb = rgb;
                        }
                        try {
                            on_frame(req.user_id, rgb);
                        } catch (...) {
                            finish_chunk(/*requeue_remaining=*/false, /*disable_helpers=*/false);
                            throw;
                        }
                        {
                            std::lock_guard lock(sched_mutex);
                            if (!delivered[tracked.ordinal]) {
                                delivered[tracked.ordinal] = 1u;
                                ++delivered_count;
                            }
                        }
                    }
                    finish_chunk(/*requeue_remaining=*/helper_fallback, /*disable_helpers=*/helper_fallback);
                }
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): Captured via std::current_exception() and rethrown after join.
                record_fatal(std::current_exception());
            }
        };

        std::vector<std::jthread> workers;
        workers.reserve(num_hw_workers + num_cpu_helpers);
        for (size_t w = 0; w < num_hw_workers; ++w) {
            const size_t start_group = nativeVideoExtractStartGroup(w, num_hw_workers, num_groups);
            workers.emplace_back(run_worker, start_group, VideoDecoder::Auto, fallback_threads);
        }
        const size_t cpu_phase_offset =
            num_hw_workers > 0 ? std::max<size_t>(size_t(1), num_groups / (2 * num_hw_workers)) : 0;
        for (size_t w = 0; w < num_cpu_helpers; ++w) {
            const size_t start_group =
                nativeVideoExtractStartGroup(w, num_cpu_helpers, num_groups, cpu_phase_offset);
            workers.emplace_back(run_worker, start_group, VideoDecoder::Software, cpu_threads_each);
        }
        workers.clear();
        if (first_error)
            std::rethrow_exception(first_error);
        if (!stop.stop_requested() && delivered_count != next_ordinal) {
            throw std::runtime_error(std::format(
                "Incomplete native video extraction: delivered {}/{} requested frame(s)",
                delivered_count, next_ordinal));
        }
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
