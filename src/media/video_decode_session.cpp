/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "media/video_decode_session.hpp"

#include "core/path_utils.hpp"
#include "io/video/log_detection.hpp"
#include "io/video/stream_display_rotation.hpp"
#include "io/video/video_metadata.hpp"
#include "media/decoded_video_frame_ffmpeg.hpp"
#include "media/frame_color_range.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}
#if LFS_HAS_CUDA
extern "C" {
#include <libavutil/hwcontext_cuda.h>
}
#endif

#include <algorithm>
#include <cmath>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace lfs::media {
    static_assert(kVideoNoPts == AV_NOPTS_VALUE);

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

#if LFS_HAS_CUDA
        const char* hwDecoderName(const AVCodecID id) {
            switch (id) {
            case AV_CODEC_ID_H264: return "h264_cuvid";
            case AV_CODEC_ID_HEVC: return "hevc_cuvid";
            case AV_CODEC_ID_VP8: return "vp8_cuvid";
            case AV_CODEC_ID_VP9: return "vp9_cuvid";
            case AV_CODEC_ID_AV1: return "av1_cuvid";
            default: return nullptr;
            }
        }
#endif

        AVPixelFormat chooseCudaFormat(AVCodecContext*, const AVPixelFormat* formats) {
            for (const AVPixelFormat* p = formats; *p != AV_PIX_FMT_NONE; ++p)
                if (*p == AV_PIX_FMT_CUDA)
                    return *p;
            return AV_PIX_FMT_NONE;
        }

        const char* ffmpegEnumName(const char* name) noexcept {
            return name && name[0] ? name : "unspecified";
        }

        template <typename T>
        T firstSpecified(const T frame_value, const T codec_value, const T unspecified) {
            return frame_value != unspecified ? frame_value : codec_value;
        }

        int matrixCode(const int matrix) {
            switch (matrix) {
            case AVCOL_SPC_RGB: return 0;
            case AVCOL_SPC_BT709: return 2;
            case AVCOL_SPC_BT2020_NCL:
            case AVCOL_SPC_BT2020_CL: return 3;
            default: return 1;
            }
        }

        void setExplicitSwsMatrix(SwsContext* const scaler, const VideoColorMatrixMode choice,
                                  const AVFrame* const source, const AVColorRange fallback_range) {
            if (!scaler || choice == VideoColorMatrixMode::SoftwareDefault)
                return;
            const int source_matrix = choice == VideoColorMatrixMode::BT709 ? SWS_CS_ITU709 : SWS_CS_DEFAULT;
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

        SwsContext* makeExplicitScaler(const int src_w, const int src_h,
                                       const AVPixelFormat src_fmt,
                                       const int dst_w, const int dst_h,
                                       const int chroma_location) {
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
                                               static_cast<AVChromaLocation>(chroma_location)) < 0)
                throw std::runtime_error("Cannot map chroma location for software conversion");
            set_int("src_h_chr_pos", xpos);
            set_int("src_v_chr_pos", ypos);
            if (sws_init_context(scaler.get(), nullptr, nullptr) < 0)
                throw std::runtime_error("Cannot convert video pixels");
            return scaler.release();
        }

        VideoDecodeFrameInfo describeFrame(const AVFrame* const frame, const AVCodecContext* const codec,
                                           const bool using_hw_decode) {
            VideoDecodeFrameInfo info;
            info.status = VideoDecodeReceiveStatus::Frame;
            info.width = frame->width;
            info.height = frame->height;
            info.pts = frame->pts;
            info.best_effort_pts = frame->best_effort_timestamp;
            info.pkt_dts = frame->pkt_dts;
            info.frame_display_rotation = io::video::frameDisplayRotation(*frame);
            info.is_cuda_hw = using_hw_decode && frame->format == AV_PIX_FMT_CUDA;
            info.sw_is_p010 = static_cast<AVPixelFormat>(frame->format) == AV_PIX_FMT_P010LE;
            if (info.is_cuda_hw) {
                const auto* const frames = frame->hw_frames_ctx
                                               ? reinterpret_cast<const AVHWFramesContext*>(frame->hw_frames_ctx->data)
                                               : nullptr;
                const AVPixelFormat sw_format = frames
                                                    ? static_cast<AVPixelFormat>(frames->sw_format)
                                                    : AV_PIX_FMT_NONE;
                info.hw_is_nv12 = sw_format == AV_PIX_FMT_NV12;
                info.hw_is_p010 = sw_format == AV_PIX_FMT_P010LE;
                info.hw_data[0] = frame->data[0];
                info.hw_data[1] = frame->data[1];
                info.hw_linesize[0] = frame->linesize[0] > 0 ? static_cast<size_t>(frame->linesize[0]) : 0;
                info.hw_linesize[1] = frame->linesize[1] > 0 ? static_cast<size_t>(frame->linesize[1]) : 0;
            }
            info.frame_color_space = static_cast<int>(frame->colorspace);
            info.frame_color_primaries = static_cast<int>(frame->color_primaries);
            info.frame_color_trc = static_cast<int>(frame->color_trc);
            info.frame_color_range = static_cast<int>(frame->color_range);
            info.frame_chroma_location = static_cast<int>(frame->chroma_location);
            info.codec_color_space = codec ? static_cast<int>(codec->colorspace) : static_cast<int>(AVCOL_SPC_UNSPECIFIED);
            info.codec_color_primaries = codec ? static_cast<int>(codec->color_primaries) : static_cast<int>(AVCOL_PRI_UNSPECIFIED);
            info.codec_color_trc = codec ? static_cast<int>(codec->color_trc) : static_cast<int>(AVCOL_TRC_UNSPECIFIED);
            info.codec_color_range = codec ? static_cast<int>(codec->color_range) : static_cast<int>(AVCOL_RANGE_UNSPECIFIED);
            info.codec_chroma_location = codec ? static_cast<int>(codec->chroma_sample_location) : static_cast<int>(AVCHROMA_LOC_UNSPECIFIED);

            const AVColorSpace declared_space = firstSpecified(
                frame->colorspace, codec ? codec->colorspace : AVCOL_SPC_UNSPECIFIED, AVCOL_SPC_UNSPECIFIED);
            const AVColorPrimaries declared_primaries = firstSpecified(
                frame->color_primaries, codec ? codec->color_primaries : AVCOL_PRI_UNSPECIFIED, AVCOL_PRI_UNSPECIFIED);
            const AVColorTransferCharacteristic declared_trc = firstSpecified(
                frame->color_trc, codec ? codec->color_trc : AVCOL_TRC_UNSPECIFIED, AVCOL_TRC_UNSPECIFIED);
            const AVColorRange declared_range = firstSpecified(
                frame->color_range, codec ? codec->color_range : AVCOL_RANGE_UNSPECIFIED, AVCOL_RANGE_UNSPECIFIED);
            const AVChromaLocation declared_chroma = firstSpecified(
                frame->chroma_location, codec ? codec->chroma_sample_location : AVCHROMA_LOC_UNSPECIFIED,
                AVCHROMA_LOC_UNSPECIFIED);

            info.declared_color_space = static_cast<int>(declared_space);
            info.declared_color_primaries = static_cast<int>(declared_primaries);
            info.declared_color_trc = static_cast<int>(declared_trc);
            info.declared_color_range = static_cast<int>(declared_range);
            info.declared_chroma_location = static_cast<int>(declared_chroma);
            info.full_range = declared_range == AVCOL_RANGE_JPEG;
            info.declared_color_space_name = ffmpegEnumName(av_color_space_name(declared_space));
            info.declared_color_primaries_name = ffmpegEnumName(av_color_primaries_name(declared_primaries));
            info.declared_color_trc_name = ffmpegEnumName(av_color_transfer_name(declared_trc));
            info.declared_color_range_name = ffmpegEnumName(av_color_range_name(declared_range));
            info.declared_chroma_location_name = ffmpegEnumName(av_chroma_location_name(declared_chroma));
            return info;
        }

    } // namespace

    PreflightStreamProbe probeVideoStreamForPreflight(
        const std::filesystem::path& source,
        const std::optional<int> video_stream_index,
        const io::video::VideoColorOptions& color,
        const std::shared_ptr<const io::video::VideoStreamColorTable>& resolved_colors) {
        const std::string utf8 = core::path_to_utf8(source);
        AVFormatContext* raw = nullptr;
        if (avformat_open_input(&raw, utf8.c_str(), nullptr, nullptr) < 0)
            throw std::runtime_error("Cannot open video file '" + utf8 + "'");
        const auto close_fmt = [](AVFormatContext* ctx) { avformat_close_input(&ctx); };
        const std::unique_ptr<AVFormatContext, decltype(close_fmt)> fmt(raw, close_fmt);
        if (avformat_find_stream_info(fmt.get(), nullptr) < 0)
            throw std::runtime_error("Cannot read video stream information from '" + utf8 + "'");

        int stream_idx = -1;
        const AVCodec* software_decoder = nullptr;
        if (video_stream_index) {
            const int selected = *video_stream_index;
            if (selected < 0 || static_cast<unsigned>(selected) >= fmt->nb_streams)
                throw std::runtime_error("Requested video stream index is out of range");
            const AVStream* const selected_stream = fmt->streams[selected];
            if (!selected_stream || !selected_stream->codecpar ||
                selected_stream->codecpar->codec_type != AVMEDIA_TYPE_VIDEO ||
                (selected_stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0 ||
                selected_stream->attached_pic.size > 0)
                throw std::runtime_error("Requested video stream is not a non-attached video stream");
            stream_idx = selected;
            software_decoder = avcodec_find_decoder(selected_stream->codecpar->codec_id);
        } else {
            stream_idx = av_find_best_stream(fmt.get(), AVMEDIA_TYPE_VIDEO, -1, -1, &software_decoder, 0);
        }
        if (stream_idx < 0 || !software_decoder)
            throw std::runtime_error(video_stream_index
                                         ? "Requested video stream has no supported decoder"
                                         : "No supported video stream");

        std::optional<io::video::ResolvedVideoColor> resolved;
        if (resolved_colors) {
            if (const auto found = resolved_colors->find(source, stream_idx);
                found && found->settled()) {
                resolved = found;
            }
        }
        if (!resolved)
            resolved = resolveStreamColor(color, *fmt, stream_idx, source);
        return PreflightStreamProbe{stream_idx, *resolved};
    }

    struct VideoDecodeSession::Impl {
        AVFormatContext* format = nullptr;
        AVCodecContext* codec = nullptr;
        AVFrame* frame = nullptr;
        AVFrame* transfer_frame = nullptr;
        AVPacket* packet = nullptr;
        SwsContext* scaler = nullptr;
        AVBufferRef* hw_device = nullptr;
        const AVCodec* software_decoder = nullptr;
        std::stop_token stop;
        bool using_hw_decode = false;
        bool causal_replay = false;
        bool use_demux_timeline = false;
        bool has_metadata_callback = false;
        int software_decode_threads = 0;
        int stream = -1;
        int attitude_stream = -1;
        double time_base = 0.0;
        double start = 0.0;
        double fps = 30.0;
        int scaler_src_w = 0;
        int scaler_src_h = 0;
        int scaler_dst_w = 0;
        int scaler_dst_h = 0;
        AVPixelFormat scaler_src_fmt = AV_PIX_FMT_NONE;
        int scaler_chroma = -1;
        bool scaler_explicit = false;

        ~Impl() { reset(); }

        void reset() noexcept {
            sws_freeContext(scaler);
            scaler = nullptr;
            av_packet_free(&packet);
            av_frame_free(&transfer_frame);
            av_frame_free(&frame);
            avcodec_free_context(&codec);
            av_buffer_unref(&hw_device);
            avformat_close_input(&format);
            software_decoder = nullptr;
            using_hw_decode = false;
            stream = -1;
            attitude_stream = -1;
            scaler_explicit = false;
        }

        bool openCodec(const AVCodec* const candidate, const bool hardware) {
            AVStream* const st = format->streams[stream];
            codec = avcodec_alloc_context3(candidate);
            if (!codec)
                throw std::bad_alloc();
            if (avcodec_parameters_to_context(codec, st->codecpar) < 0)
                throw std::runtime_error("Invalid video parameters");
            codec->pkt_timebase = st->time_base;
            if (hardware) {
                if (codec->has_b_frames == 0)
                    codec->flags |= AV_CODEC_FLAG_LOW_DELAY;
                codec->hw_device_ctx = av_buffer_ref(hw_device);
                codec->get_format = chooseCudaFormat;
            } else {
                codec->thread_count = software_decode_threads > 0 ? software_decode_threads : 4;
            }
            if (avcodec_open2(codec, candidate, nullptr) < 0) {
                avcodec_free_context(&codec);
                return false;
            }
            return true;
        }

        const AVFrame* selectFrame(const bool use_transfer_frame) const noexcept {
            return use_transfer_frame ? transfer_frame : frame;
        }
        AVFrame* selectFrame(const bool use_transfer_frame) noexcept {
            return use_transfer_frame ? transfer_frame : frame;
        }
    };

    VideoDecodeSession::VideoDecodeSession() : impl_(std::make_unique<Impl>()) {}
    VideoDecodeSession::~VideoDecodeSession() = default;

    VideoDecodeStreamInfo VideoDecodeSession::open(
        const std::filesystem::path& path,
        const std::stop_token stop,
        const VideoDecodeOpenOptions& options,
        bool& causal_probe_uncontrolled) {
        auto& d = *impl_;
        d.reset();
        struct OpenRollback {
            Impl& impl;
            bool committed = false;
            ~OpenRollback() {
                if (!committed)
                    impl.reset();
            }
        } rollback{d};
        d.stop = stop;
        d.causal_replay = options.causal_replay;
        d.use_demux_timeline = options.use_demux_timeline;
        d.has_metadata_callback = options.has_metadata_callback;
        d.software_decode_threads = options.software_decode_threads;
        causal_probe_uncontrolled = false;

        const std::string utf8 = core::path_to_utf8(path);
        d.format = avformat_alloc_context();
        if (!d.format)
            throw std::bad_alloc();
        d.format->interrupt_callback = {
            [](void* const opaque) { return static_cast<Impl*>(opaque)->stop.stop_requested() ? 1 : 0; },
            &d};
        const int open_err = avformat_open_input(&d.format, utf8.c_str(), nullptr, nullptr);
        if (open_err < 0) {
            avformat_free_context(d.format);
            d.format = nullptr;
            char err_buf[AV_ERROR_MAX_STRING_SIZE] = {};
            av_strerror(open_err, err_buf, sizeof(err_buf));
            throw std::runtime_error(std::string("Cannot open video (") + err_buf + ")");
        }

        std::vector<int64_t> header_start_pts;
        if (options.use_demux_timeline) {
            header_start_pts.reserve(d.format->nb_streams);
            for (unsigned i = 0; i < d.format->nb_streams; ++i)
                header_start_pts.push_back(d.format->streams[i]->start_time);
        }
        if (!options.causal_replay && avformat_find_stream_info(d.format, nullptr) < 0)
            throw std::runtime_error("Cannot read video stream information");

        VideoDecodeStreamInfo info;
        const AVCodec* software_decoder = nullptr;
        if (options.video_stream_index) {
            const int selected = *options.video_stream_index;
            if (selected < 0 || static_cast<unsigned>(selected) >= d.format->nb_streams)
                throw std::runtime_error("Requested video stream index is out of range");
            const AVStream* const selected_stream = d.format->streams[selected];
            if (!selected_stream || !selected_stream->codecpar ||
                selected_stream->codecpar->codec_type != AVMEDIA_TYPE_VIDEO ||
                (selected_stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0 ||
                selected_stream->attached_pic.size > 0)
                throw std::runtime_error("Requested video stream is not a non-attached video stream");
            d.stream = selected;
            software_decoder = avcodec_find_decoder(selected_stream->codecpar->codec_id);
            info.video_stream_explicit = true;
        } else {
            d.stream = av_find_best_stream(d.format, AVMEDIA_TYPE_VIDEO, -1, -1, &software_decoder, 0);
        }
        if (d.stream < 0 || !software_decoder)
            throw std::runtime_error(options.video_stream_index
                                         ? "Requested video stream has no supported decoder"
                                         : "No supported video stream");
        d.software_decoder = software_decoder;
        auto* const stream = d.format->streams[d.stream];
        info.video_stream_index = d.stream;
        info.display_rotation = io::video::streamDisplayRotation(*stream);

        {
            std::optional<io::video::ResolvedVideoColor> authoritative = options.resolved_color_override;
            if (!authoritative && options.resolved_colors) {
                if (const auto found = options.resolved_colors->find(path, d.stream);
                    found && found->settled()) {
                    authoritative = found;
                }
            }
            info.resolved_color =
                authoritative ? *authoritative : resolveStreamColor(options.color, *d.format, d.stream, path);
        }

        std::vector<int> attitude_candidates;
        if (options.read_motion_metadata || options.attitude_stream_index) {
            attitude_candidates.reserve(d.format->nb_streams);
            for (unsigned i = 0; i < d.format->nb_streams; ++i) {
                const AVStream* const candidate = d.format->streams[i];
                if (candidate && candidate->codecpar &&
                    candidate->codecpar->codec_tag == MKTAG('d', 'j', 'm', 'd'))
                    attitude_candidates.push_back(static_cast<int>(i));
            }
        }
        info.attitude_stream_candidates = attitude_candidates.size();
        if (options.attitude_stream_index) {
            const int selected = *options.attitude_stream_index;
            if (selected < 0 || static_cast<unsigned>(selected) >= d.format->nb_streams)
                throw std::runtime_error("Requested attitude stream index is out of range");
            const AVStream* const selected_stream = d.format->streams[selected];
            if (!selected_stream || !selected_stream->codecpar ||
                selected_stream->codecpar->codec_tag != MKTAG('d', 'j', 'm', 'd'))
                throw std::runtime_error("Requested attitude stream is not a DJI djmd data stream");
            d.attitude_stream = selected;
            info.attitude_stream_explicit = true;
        } else if (options.read_motion_metadata && attitude_candidates.size() == 1) {
            d.attitude_stream = attitude_candidates.front();
        } else if (attitude_candidates.size() > 1) {
            info.attitude_stream_ambiguous = true;
        }
        info.attitude_stream_index = d.attitude_stream;

        for (unsigned i = 0; i < d.format->nb_streams; ++i) {
            AVStream* const candidate = d.format->streams[i];
            if (!candidate)
                continue;
            const bool keep_video = static_cast<int>(i) == d.stream;
            const bool keep_attitude = d.attitude_stream >= 0 && static_cast<int>(i) == d.attitude_stream;
            const bool keep_callback =
                options.has_metadata_callback && candidate->codecpar &&
                candidate->codecpar->codec_tag == MKTAG('d', 'j', 'm', 'd');
            if (!keep_video && !keep_attitude && !keep_callback)
                candidate->discard = AVDISCARD_ALL;
        }

        if (options.causal_replay &&
            (!stream->codecpar || stream->codecpar->codec_id == AV_CODEC_ID_NONE ||
             stream->codecpar->width <= 0 || stream->codecpar->height <= 0 ||
             stream->time_base.num <= 0 || stream->time_base.den <= 0)) {
            causal_probe_uncontrolled = true;
            throw std::runtime_error(
                "Causal replay requires complete video headers; refusing avformat stream probing");
        }

        const bool avoid_cuvid_for_dolby_vision =
            info.resolved_color.operation == io::video::ResolvedVideoColor::Operation::HdrToSdr &&
            io::isDolbyVisionFormat(info.resolved_color.hdr_format);
        if (avoid_cuvid_for_dolby_vision && options.require_hardware && !options.allow_cpu_fallback) {
            throw std::runtime_error(
                "NVDEC was requested without CPU fallback, but Dolby Vision HDR-to-SDR requires software decoding to preserve RPU metadata");
        }

        const AVCodec* decoder = software_decoder;
        if (options.request_hardware && !avoid_cuvid_for_dolby_vision) {
#if LFS_HAS_CUDA
            const char* const name = hwDecoderName(stream->codecpar->codec_id);
            decoder = name ? avcodec_find_decoder_by_name(name) : nullptr;
            if (decoder && options.cuda_runtime_ready &&
                av_hwdevice_ctx_create(&d.hw_device, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr,
                                       AV_CUDA_USE_CURRENT_CONTEXT) == 0) {
                d.using_hw_decode = true;
                info.hardware_active = true;
            } else {
                decoder = nullptr;
            }
#else
            decoder = nullptr;
#endif
        }
        if (avoid_cuvid_for_dolby_vision) {
            info.cpu_fallback = options.request_hardware;
            d.using_hw_decode = false;
            decoder = software_decoder;
            if (!decoder)
                throw std::runtime_error("No software video decoder available");
        } else if (!decoder) {
            if (options.require_hardware && !options.allow_cpu_fallback)
                throw std::runtime_error("NVDEC was requested but CUDA/NVDEC is unavailable");
            info.cpu_fallback = options.request_hardware;
            d.using_hw_decode = false;
            decoder = software_decoder;
            if (!decoder)
                throw std::runtime_error("No software video decoder available");
        }

        if (!d.openCodec(decoder, d.using_hw_decode)) {
            if (!d.using_hw_decode || !options.allow_cpu_fallback)
                throw std::runtime_error("Cannot start video decoder");
            av_buffer_unref(&d.hw_device);
            d.using_hw_decode = false;
            info.hardware_active = false;
            info.cpu_fallback = true;
            if (!d.openCodec(software_decoder, false))
                throw std::runtime_error("Cannot start software video decoder");
        }

        if (d.codec->width <= 0 || d.codec->height <= 0 || d.codec->width > 16384 || d.codec->height > 16384 ||
            static_cast<uint64_t>(d.codec->width) * static_cast<uint64_t>(d.codec->height) * 3ULL >
                256ULL * 1024ULL * 1024ULL)
            throw std::runtime_error("Invalid video dimensions");

        info.using_hw_decode = d.using_hw_decode;
        info.codec_width = d.codec->width;
        info.codec_height = d.codec->height;
        d.time_base = av_q2d(stream->time_base);
        const int64_t start_pts = static_cast<size_t>(d.stream) < header_start_pts.size()
                                      ? header_start_pts[static_cast<size_t>(d.stream)]
                                      : stream->start_time;
        d.start = start_pts == AV_NOPTS_VALUE ? 0.0 : static_cast<double>(start_pts) * d.time_base;
        info.time_base_num = stream->time_base.num;
        info.time_base_den = stream->time_base.den;
        info.time_base = d.time_base;
        info.start_pts = start_pts;
        info.start_offset = d.start;
        info.duration = stream->duration == AV_NOPTS_VALUE
                            ? static_cast<double>(d.format->duration) / AV_TIME_BASE
                            : static_cast<double>(stream->duration) * d.time_base;
        if (options.use_demux_timeline && stream->duration != AV_NOPTS_VALUE && stream->start_time != AV_NOPTS_VALUE)
            info.duration += std::max(0.0, static_cast<double>(stream->start_time) * d.time_base - d.start);
        if (!std::isfinite(info.duration) || info.duration < 0.0)
            info.duration = 0.0;
        const double stream_fps = av_q2d(stream->avg_frame_rate);
        if (std::isfinite(stream_fps) && stream_fps > 0.0)
            d.fps = stream_fps;
        info.fps = d.fps;

        d.frame = av_frame_alloc();
        d.transfer_frame = av_frame_alloc();
        d.packet = av_packet_alloc();
        if (!d.frame || !d.transfer_frame || !d.packet)
            throw std::bad_alloc();

        rollback.committed = true;
        return info;
    }

    void VideoDecodeSession::fallbackToSoftware() {
        auto& d = *impl_;
        avcodec_free_context(&d.codec);
        av_buffer_unref(&d.hw_device);
        d.using_hw_decode = false;
        if (!d.software_decoder || !d.openCodec(d.software_decoder, false))
            throw std::runtime_error("Cannot start software video decoder");
    }

    void VideoDecodeSession::seek(const double timestamp) {
        auto& d = *impl_;
        const auto target = static_cast<int64_t>(std::llround((timestamp + d.start) / d.time_base));
        if (av_seek_frame(d.format, d.stream, target, AVSEEK_FLAG_BACKWARD) < 0)
            throw std::runtime_error("Cannot seek video for vocabulary sampling");
        avcodec_flush_buffers(d.codec);
        av_frame_unref(d.frame);
        av_frame_unref(d.transfer_frame);
        av_packet_unref(d.packet);
    }

    bool VideoDecodeSession::seekForTarget(const double current_timestamp, const double target_timestamp,
                                           double& out_seek_timestamp) {
        auto& d = *impl_;
        if (d.causal_replay || !d.format || d.stream < 0 || !(d.time_base > 0.0))
            return false;
        const bool need_backward = current_timestamp >= 0.0 && current_timestamp > target_timestamp + 0.015;
        auto* const stream = d.format->streams[d.stream];
        const bool preserve_hevc_leading_pictures =
            d.use_demux_timeline && stream->codecpar->codec_id == AV_CODEC_ID_HEVC;
        const double search_ts = std::max(0.0, target_timestamp - (preserve_hevc_leading_pictures ? 0.0 : 0.002));
        const int64_t search_pts = static_cast<int64_t>(std::llround((search_ts + d.start) / d.time_base));
        const int idx = av_index_search_timestamp(stream, search_pts, AVSEEK_FLAG_BACKWARD);
        if (idx >= 0) {
            const AVIndexEntry* entry = avformat_index_get_entry(stream, idx);
            if (preserve_hevc_leading_pictures && entry && idx > 0) {
                const int previous = av_index_search_timestamp(stream, entry->timestamp - 1, AVSEEK_FLAG_BACKWARD);
                if (previous >= 0)
                    entry = avformat_index_get_entry(stream, previous);
            }
            if (entry && (entry->flags & AVINDEX_KEYFRAME) != 0) {
                const double kf_ts = static_cast<double>(entry->timestamp) * d.time_base - d.start;
                if (std::isfinite(kf_ts)) {
                    const bool initial_skip = current_timestamp < 0.0 && kf_ts > 0.35;
                    const bool forward_skip = current_timestamp >= 0.0 && kf_ts > current_timestamp + 0.35;
                    if (need_backward || initial_skip || forward_skip) {
                        if (av_seek_frame(d.format, d.stream, entry->timestamp, AVSEEK_FLAG_BACKWARD) >= 0) {
                            avcodec_flush_buffers(d.codec);
                            av_frame_unref(d.frame);
                            av_frame_unref(d.transfer_frame);
                            av_packet_unref(d.packet);
                            out_seek_timestamp = std::max(0.0, kf_ts);
                            return true;
                        }
                    }
                    return false;
                }
            }
        }
        if (preserve_hevc_leading_pictures) {
            if (!need_backward)
                return false;
            seek(0.0);
            out_seek_timestamp = 0.0;
            return true;
        }
        if (need_backward || (current_timestamp < 0.0 && target_timestamp > 2.0) ||
            (current_timestamp >= 0.0 && target_timestamp - current_timestamp > 3.5)) {
            const double target = std::max(0.0, target_timestamp - 0.5);
            seek(target);
            out_seek_timestamp = target;
            return true;
        }
        return false;
    }

    VideoDecodeFrameInfo VideoDecodeSession::receiveFrame() {
        auto& d = *impl_;
        const int received = avcodec_receive_frame(d.codec, d.frame);
        if (received == 0) {
            io::video::restoreCuvidFullRange(d.frame, d.codec, d.format->streams[d.stream]->codecpar);
            return describeFrame(d.frame, d.codec, d.using_hw_decode);
        }
        VideoDecodeFrameInfo info;
        if (received == AVERROR_EOF)
            info.status = VideoDecodeReceiveStatus::Eof;
        else if (received == AVERROR(EAGAIN))
            info.status = VideoDecodeReceiveStatus::Again;
        else
            info.status = VideoDecodeReceiveStatus::Error;
        return info;
    }

    VideoDecodePacketInfo VideoDecodeSession::readNextPacket() {
        auto& d = *impl_;
        while (!d.stop.stop_requested()) {
            av_packet_unref(d.packet);
            const int read = av_read_frame(d.format, d.packet);
            if (read == AVERROR_EOF) {
                VideoDecodePacketInfo info;
                info.kind = VideoDecodePacketKind::Eof;
                return info;
            }
            if (read < 0) {
                VideoDecodePacketInfo info;
                info.kind = VideoDecodePacketKind::Error;
                return info;
            }
            if (d.packet->stream_index == d.stream) {
                VideoDecodePacketInfo info;
                info.kind = VideoDecodePacketKind::Video;
                info.stream_index = d.packet->stream_index;
                info.pts = d.packet->pts;
                info.dts = d.packet->dts;
                return info;
            }
            if (d.packet->stream_index >= 0 &&
                static_cast<unsigned>(d.packet->stream_index) < d.format->nb_streams) {
                AVStream* const packet_stream = d.format->streams[d.packet->stream_index];
                const bool is_dji_metadata =
                    d.attitude_stream >= 0 && d.packet->stream_index == d.attitude_stream;
                const bool has_callback_metadata =
                    d.has_metadata_callback && packet_stream && packet_stream->codecpar &&
                    packet_stream->codecpar->codec_tag == MKTAG('d', 'j', 'm', 'd');
                if (((is_dji_metadata && d.packet->size > 0) || has_callback_metadata) &&
                    d.packet->size >= 0 && d.packet->size <= 16 * 1024 * 1024) {
                    VideoDecodePacketInfo info;
                    info.kind = VideoDecodePacketKind::Metadata;
                    info.stream_index = d.packet->stream_index;
                    info.is_attitude_stream = is_dji_metadata;
                    info.is_callback_stream = has_callback_metadata;
                    info.data = d.packet->data;
                    info.size = d.packet->size;
                    info.pts = d.packet->pts;
                    info.dts = d.packet->dts;
                    info.start_pts = packet_stream->start_time;
                    info.time_base_num = packet_stream->time_base.num;
                    info.time_base_den = packet_stream->time_base.den;
                    info.time_base = av_q2d(packet_stream->time_base);
                    return info;
                }
            }
        }
        VideoDecodePacketInfo info;
        info.kind = VideoDecodePacketKind::Eof;
        return info;
    }

    void VideoDecodeSession::submitCurrentVideoPacket(const bool flush) {
        auto& d = *impl_;
        if (avcodec_send_packet(d.codec, flush ? nullptr : d.packet) < 0)
            throw std::runtime_error("Cannot submit video packet");
    }

    VideoDecodeFrameInfo VideoDecodeSession::transferHwFrameToCpu() {
        auto& d = *impl_;
        av_frame_unref(d.transfer_frame);
        if (av_hwframe_transfer_data(d.transfer_frame, d.frame, 0) < 0)
            throw std::runtime_error("Cannot transfer NVDEC frame to CPU");
        if (av_frame_copy_props(d.transfer_frame, d.frame) < 0)
            throw std::runtime_error("Cannot copy NVDEC frame color metadata");
        if (d.transfer_frame->width <= 0 || d.transfer_frame->height <= 0 ||
            d.transfer_frame->width != d.codec->width ||
            d.transfer_frame->height != d.codec->height ||
            !d.transfer_frame->data[0] || d.transfer_frame->linesize[0] == 0) {
            throw std::runtime_error("Transferred NVDEC frame dimensions or layout invalid");
        }
        return describeFrame(d.transfer_frame, d.codec, false);
    }

    io::video::YuvSurface VideoDecodeSession::currentYuvSurface(
        const bool use_transfer_frame, const bool transformed, const bool default_full_range) const {
        const auto& d = *impl_;
        return io::video::yuvSurfaceFromFrame(*d.selectFrame(use_transfer_frame),
                                              d.format->streams[d.stream]->codecpar,
                                              transformed, default_full_range);
    }

    Result<DecodedVideoFrame> VideoDecodeSession::describeCurrentFrameForHdr(
        const bool use_transfer_frame, const io::HdrFormat hdr_format) {
        auto& d = *impl_;
        auto* const source = d.selectFrame(use_transfer_frame);
        const auto* const stream = d.format->streams[d.stream];
        io::video::inheritHdrStreamColorimetry(source, stream->codecpar, hdr_format);
        return detail::describeDecodedVideoFrame(source, stream);
    }

    void VideoDecodeSession::convertCurrentFrameLutCpu(
        const bool use_transfer_frame, const io::video::CubeLut& lut,
        const bool default_full_range, uint8_t* const rgb_out, const int dst_w, const int dst_h) const {
        const auto& d = *impl_;
        io::video::frameToRgbLutCpu(*d.selectFrame(use_transfer_frame),
                                    d.format->streams[d.stream]->codecpar,
                                    lut, default_full_range, rgb_out, dst_w, dst_h);
    }

    VideoDecodeLutColorimetry VideoDecodeSession::currentFrameLutColorimetry(
        const bool use_transfer_frame, const bool default_full_range) const {
        const auto& d = *impl_;
        const auto used = io::video::frameColorimetry(*d.selectFrame(use_transfer_frame),
                                                      d.format->streams[d.stream]->codecpar,
                                                      true, default_full_range);
        return VideoDecodeLutColorimetry{
            .matrix_code = matrixCode(used.matrix),
            .matrix_name = ffmpegEnumName(av_color_space_name(static_cast<AVColorSpace>(used.matrix))),
            .chroma_location = used.chroma_location,
            .chroma_name = ffmpegEnumName(av_chroma_location_name(static_cast<AVChromaLocation>(used.chroma_location))),
            .full_range = used.full_range,
        };
    }

    void VideoDecodeSession::scaleCurrentFrameToRgb24(
        const bool use_transfer_frame, const VideoColorMatrixMode choice,
        const int chroma_location, const int dst_w, const int dst_h, uint8_t* const rgb_out) {
        auto& d = *impl_;
        const AVFrame* const source = d.selectFrame(use_transfer_frame);
        const AVPixelFormat src_fmt = static_cast<AVPixelFormat>(source->format);
        if (choice == VideoColorMatrixMode::SoftwareDefault) {
            d.scaler = sws_getCachedContext(d.scaler, source->width, source->height,
                                            src_fmt, dst_w, dst_h, AV_PIX_FMT_RGB24,
                                            SWS_BILINEAR, nullptr, nullptr, nullptr);
            d.scaler_explicit = false;
        } else if (!d.scaler || !d.scaler_explicit ||
                   d.scaler_src_w != source->width || d.scaler_src_h != source->height ||
                   d.scaler_dst_w != dst_w || d.scaler_dst_h != dst_h ||
                   d.scaler_src_fmt != src_fmt || d.scaler_chroma != chroma_location) {
            SwsContext* const replacement =
                makeExplicitScaler(source->width, source->height, src_fmt, dst_w, dst_h, chroma_location);
            sws_freeContext(d.scaler);
            d.scaler = replacement;
            d.scaler_src_w = source->width;
            d.scaler_src_h = source->height;
            d.scaler_dst_w = dst_w;
            d.scaler_dst_h = dst_h;
            d.scaler_src_fmt = src_fmt;
            d.scaler_chroma = chroma_location;
            d.scaler_explicit = true;
        }
        if (!d.scaler)
            throw std::runtime_error("Cannot convert video pixels");
        setExplicitSwsMatrix(d.scaler, choice, source, d.codec->color_range);
        uint8_t* destination[] = {rgb_out, nullptr, nullptr, nullptr};
        int strides[] = {dst_w * 3, 0, 0, 0};
        if (sws_scale(d.scaler, source->data, source->linesize, 0, source->height,
                      destination, strides) != dst_h)
            throw std::runtime_error("Video conversion failed");
    }

    int VideoDecodeSession::codecWidth() const noexcept {
        return impl_->codec ? impl_->codec->width : 0;
    }

    int VideoDecodeSession::codecHeight() const noexcept {
        return impl_->codec ? impl_->codec->height : 0;
    }

    const char* VideoDecodeSession::chromaLocationName(const int chroma_location) noexcept {
        return ffmpegEnumName(av_chroma_location_name(static_cast<AVChromaLocation>(chroma_location)));
    }

} // namespace lfs::media
