/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "media/video_player.hpp"
#include "core/include/core/logger.hpp"
#include "core/path_utils.hpp"
#include "decoded_video_frame_ffmpeg.hpp"
#include "io/video/cube_lut.cuh"
#include "io/video/log_detection.hpp"
#include "io/video/probed_stream_rewind.hpp"
#include "io/video/video_metadata.hpp"
#include "media/frame_color_range.hpp"
#include "media/hdr_renderer.hpp"
#include "media/hdr_tonemap.hpp"
#include "media/media_probe_ffmpeg.hpp"
#include "media/sws_packed_rgb.hpp"
#include "media_backends.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <thread>

namespace lfs::io {

    namespace {

        constexpr size_t FRAME_QUEUE_SIZE = 16;
        constexpr int MAX_PREVIEW_HEIGHT = 720;
        constexpr int MAX_SW_DECODE_THREADS = 8;
        constexpr int MAX_VIDEO_DIMENSION = 16384;
        constexpr uint64_t MAX_FRAME_BUFFER_BYTES = 256ULL * 1024ULL * 1024ULL;

        [[nodiscard]] bool validVideoDimensions(const int w, const int h, const size_t channels = 4) noexcept {
            if (w <= 0 || h <= 0 || w > MAX_VIDEO_DIMENSION || h > MAX_VIDEO_DIMENSION)
                return false;
            return uint64_t(w) * uint64_t(h) * uint64_t(channels) <= MAX_FRAME_BUFFER_BYTES;
        }

        [[nodiscard]] double monotonicSeconds() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        }

        [[nodiscard]] bool configureVideoToRgbColorimetry(
            SwsContext* context, const AVFrame* source,
            const AVColorSpace fallback_colorspace,
            const AVColorRange fallback_range) {
            if (!context || !source)
                return false;
            const AVColorSpace colorspace = source->colorspace != AVCOL_SPC_UNSPECIFIED
                                                ? source->colorspace
                                                : fallback_colorspace;
            const AVColorRange color_range = source->color_range != AVCOL_RANGE_UNSPECIFIED
                                                 ? source->color_range
                                                 : fallback_range;
            const int source_matrix = colorspace == AVCOL_SPC_BT2020_NCL ||
                                              colorspace == AVCOL_SPC_BT2020_CL
                                          ? SWS_CS_BT2020
                                      : colorspace == AVCOL_SPC_BT709 ? SWS_CS_ITU709
                                                                      : SWS_CS_DEFAULT;
            const int source_range = color_range == AVCOL_RANGE_JPEG ? 1 : 0;
            return sws_setColorspaceDetails(
                       context, sws_getCoefficients(source_matrix), source_range,
                       sws_getCoefficients(SWS_CS_ITU709), 1, 0, 1 << 16,
                       1 << 16) >= 0;
        }

        const char* getHwDecoderName(const AVCodecID codec_id) {
            switch (codec_id) {
            case AV_CODEC_ID_H264:
                return "h264_cuvid";
            case AV_CODEC_ID_HEVC:
                return "hevc_cuvid";
            case AV_CODEC_ID_VP8:
                return "vp8_cuvid";
            case AV_CODEC_ID_VP9:
                return "vp9_cuvid";
            case AV_CODEC_ID_AV1:
                return "av1_cuvid";
            case AV_CODEC_ID_MPEG1VIDEO:
                return "mpeg1_cuvid";
            case AV_CODEC_ID_MPEG2VIDEO:
                return "mpeg2_cuvid";
            case AV_CODEC_ID_MPEG4:
                return "mpeg4_cuvid";
            case AV_CODEC_ID_VC1:
                return "vc1_cuvid";
            default:
                return nullptr;
            }
        }

        AVPixelFormat getHwFormat(AVCodecContext*, const AVPixelFormat* pix_fmts) {
            for (const AVPixelFormat* p = pix_fmts; *p != -1; p++) {
                if (*p == AV_PIX_FMT_CUDA) {
                    return *p;
                }
            }
            return AV_PIX_FMT_NONE;
        }

        [[nodiscard]] std::string ffmpegError(const int result) {
            char buffer[AV_ERROR_MAX_STRING_SIZE]{};
            av_strerror(result, buffer, sizeof(buffer));
            return buffer;
        }

    } // namespace

    struct DecodedFrame {
        std::vector<uint8_t> data;
        int channels = 3;
        int width = 0;
        int height = 0;
        bool gpu_rotation = false;
        double pts = 0;
        int64_t frame_number = 0;
        int64_t raw_timestamp = AV_NOPTS_VALUE;
    };

    class VideoPlayer::Impl {
    public:
        enum class DecodeResult {
            Frame,
            EndOfStream,
            Error,
        };

        ~Impl() { close(); }

        bool open(const std::filesystem::path& path, const bool allow_dolby_nvdec = true) {
            close();
            clearError();

            const std::string path_utf8 = lfs::core::path_to_native_utf8(path);

            const int open_result = avformat_open_input(&fmt_ctx_, path_utf8.c_str(), nullptr, nullptr);
            if (open_result < 0) {
                setError("Failed to open video: " + ffmpegError(open_result));
                LOG_WARN("VideoPlayer: Failed to open {}", lfs::core::path_to_utf8(path));
                return false;
            }

            video::VideoMetadata metadata;
            std::string metadata_error;
            if (!video::probeVideoMetadata(fmt_ctx_, metadata, metadata_error)) {
                setError(metadata_error);
                close();
                return false;
            }
            video_stream_idx_ = metadata.stream_index;
            (void)video::rewindProbedVideoStream(fmt_ctx_, video_stream_idx_);
            untimed_stream_ = metadata.untimed_stream;

            AVStream* const stream = fmt_ctx_->streams[video_stream_idx_];
            const AVCodecID codec_id = stream->codecpar->codec_id;
            rotation_ = metadata.rotation;
            is_hdr_ = metadata.is_hdr;
            hdr_format_ = metadata.hdr_format;
            hdr_info_ = hdrFormatLabel(hdr_format_);
            log_profile_ = video::detectLogProfile(fmt_ctx_, path);
            path_ = path;
            const bool has_dolby_vision = metadata.has_dolby_vision;
            if (is_hdr_) {
                LOG_INFO("VideoPlayer: detected HDR format {} (transfer={}, primaries={}, matrix={}, pixel_format={})",
                         hdr_info_, static_cast<int>(stream->codecpar->color_trc),
                         static_cast<int>(stream->codecpar->color_primaries),
                         static_cast<int>(stream->codecpar->color_space),
                         av_get_pix_fmt_name(static_cast<AVPixelFormat>(stream->codecpar->format)));
            }

            // Supply BT.2020 NCL limited-range defaults when NVDEC omits tags.
            source_colorspace_ = stream->codecpar->color_space;
            source_range_ = stream->codecpar->color_range;
            if (is_hdr_ && source_colorspace_ == AVCOL_SPC_UNSPECIFIED)
                source_colorspace_ = AVCOL_SPC_BT2020_NCL;
            if (is_hdr_ && source_range_ == AVCOL_RANGE_UNSPECIFIED)
                source_range_ = AVCOL_RANGE_MPEG;

            // The native HEVC parser preserves RPU side data while NVDEC decodes
            // the base layer. CUVID's parser does not provide that contract.
            bool native_dolby_nvdec = false;
            const char* hw_decoder_name = nullptr;
#if LFS_HAS_CUDA
            // A GPU host registers native media capabilities. CPU hosts do not
            // initialize or probe a driver merely to show a preview.
            if (media::detail::hasCudaVideoDecodeBackend()) {
                native_dolby_nvdec = allow_dolby_nvdec && codec_id == AV_CODEC_ID_HEVC &&
                                     hdr_format_ == HdrFormat::DOLBY_VISION_HLG &&
                                     metadata.dolby_vision_single_layer;
                hw_decoder_name = native_dolby_nvdec ? "hevc"
                                  : has_dolby_vision ? nullptr
                                                     : getHwDecoderName(codec_id);
            }
#endif
            const AVCodec* codec = nullptr;

            if (hw_decoder_name) {
                codec = avcodec_find_decoder_by_name(hw_decoder_name);
                if (codec &&
                    av_hwdevice_ctx_create(&hw_device_ctx_, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr, 0) ==
                        0) {
                    using_hw_decode_ = true;
                    LOG_INFO("VideoPlayer: NVDEC decoder: {}{}", hw_decoder_name,
                             native_dolby_nvdec ? " (native Dolby Vision parser)" : "");
                } else {
                    codec = nullptr;
                }
            }

            if (!codec) {
                codec = media::detail::softwareVideoDecoder(codec_id);
                if (!codec) {
                    setError(std::string("No video decoder available for codec: ") +
                             avcodec_get_name(codec_id));
                    close();
                    return false;
                }
                using_hw_decode_ = false;
                LOG_INFO("VideoPlayer: {} decoder", has_dolby_vision
                                                        ? "FFmpeg Dolby Vision metadata-preserving"
                                                        : "CPU");
            }

            for (;;) {
                codec_ctx_ = avcodec_alloc_context3(codec);
                if (!codec_ctx_) {
                    setError("Failed to allocate video decoder context");
                    close();
                    return false;
                }
                const int parameters_result =
                    avcodec_parameters_to_context(codec_ctx_, stream->codecpar);
                if (parameters_result < 0) {
                    setError("Failed to configure video decoder: " +
                             ffmpegError(parameters_result));
                    close();
                    return false;
                }
#ifdef AV_CODEC_EXPORT_DATA_DOVI_RPU
                // Export Dolby Vision RPU side data for libplacebo.
                codec_ctx_->export_side_data |= AV_CODEC_EXPORT_DATA_DOVI_RPU;
#endif

                if (using_hw_decode_) {
                    codec_ctx_->hw_device_ctx = av_buffer_ref(hw_device_ctx_);
                    if (!codec_ctx_->hw_device_ctx) {
                        setError("Failed to retain CUDA video decoder context");
                        close();
                        return false;
                    }
                    codec_ctx_->get_format = getHwFormat;
                } else {
                    const unsigned int hardware_threads = std::max(1U, std::thread::hardware_concurrency());
                    codec_ctx_->thread_count = std::min(MAX_SW_DECODE_THREADS,
                                                        static_cast<int>(hardware_threads));
                    codec_ctx_->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
                    LOG_INFO("VideoPlayer: FFmpeg software decoder threads: {}", codec_ctx_->thread_count);
                }

                const int codec_open_result =
                    avcodec_open2(codec_ctx_, codec, nullptr);
                if (codec_open_result >= 0)
                    break;

                if (using_hw_decode_) {
                    LOG_WARN("VideoPlayer: failed to open NVDEC decoder {}: {}; falling back to CPU",
                             hw_decoder_name, ffmpegError(codec_open_result));
                    avcodec_free_context(&codec_ctx_);
                    av_buffer_unref(&hw_device_ctx_);
                    using_hw_decode_ = false;
                    codec = media::detail::softwareVideoDecoder(codec_id);
                    if (codec)
                        continue;
                }

                setError("Failed to open video decoder: " + ffmpegError(codec_open_result));
                close();
                return false;
            }

            const int init_src_w = codec_ctx_->width;
            const int init_src_h = codec_ctx_->height;
            src_width_.store(init_src_w, std::memory_order_release);
            src_height_.store(init_src_h, std::memory_order_release);
            if (!validVideoDimensions(init_src_w, init_src_h, 4)) {
                setError("Invalid video dimensions: out of safe bounds");
                close();
                return false;
            }
            fps_ = metadata.fps;
            time_base_ = av_q2d(stream->time_base);
            if (!std::isfinite(time_base_) || time_base_ <= 0.0)
                time_base_ = 1.0 / fps_;
            stream_start_timestamp_ =
                stream->start_time == AV_NOPTS_VALUE ? 0 : stream->start_time;
            frame_duration_timestamp_ = std::max<int64_t>(
                1, static_cast<int64_t>(std::llround(1.0 / (fps_ * time_base_))));
            next_fallback_timestamp_ = stream_start_timestamp_;

            int init_w = init_src_w;
            int init_h = init_src_h;
            if (init_src_h > MAX_PREVIEW_HEIGHT) {
                const float scale = static_cast<float>(MAX_PREVIEW_HEIGHT) / init_src_h;
                init_w = std::max(2, static_cast<int>(init_src_w * scale) & ~1);
                init_h = MAX_PREVIEW_HEIGHT;
            }
            if (!validVideoDimensions(init_w, init_h, 4)) {
                setError("Invalid preview frame dimensions: out of safe bounds");
                close();
                return false;
            }
            width_.store(init_w, std::memory_order_release);
            height_.store(init_h, std::memory_order_release);
            frame_size_ = static_cast<size_t>(init_w) * init_h * 3;

            total_frames_.store(metadata.total_frames);
            duration_.store(metadata.duration);

            frame_ = av_frame_alloc();
            sw_frame_ = av_frame_alloc();
            packet_ = av_packet_alloc();
            if (!frame_ || !sw_frame_ || !packet_) {
                setError("Failed to allocate video decoder frames");
                close();
                return false;
            }
            display_buffer_.resize(frame_size_);

            seek_requested_ = false;
            seek_approximate_ = false;
            seek_in_progress_ = false;
            preview_seek_pending_ = false;
            pending_step_ = PreviewStep::None;
            scrub_exact_target_.reset();
            resetDecoderPumpState();
            const DecodeResult first_frame_result = decodeNextFrame();
            if (native_dolby_nvdec && using_hw_decode_ &&
                (first_frame_result != DecodeResult::Frame || frame_->format != AV_PIX_FMT_CUDA ||
                 !av_frame_get_side_data(sw_frame_, AV_FRAME_DATA_DOVI_RPU_BUFFER) ||
                 !av_frame_get_side_data(sw_frame_, AV_FRAME_DATA_DOVI_METADATA))) {
                LOG_WARN("VideoPlayer: native Dolby Vision NVDEC preview unavailable; retrying with software decoding");
                return open(path, false);
            }
            if (first_frame_result == DecodeResult::Frame) {
                display_buffer_ = std::move(decoded_frame_.data);
                display_channels_ = decoded_frame_.channels;
                display_width_ = decoded_frame_.width;
                display_height_ = decoded_frame_.height;
                display_gpu_rotation_ = decoded_frame_.gpu_rotation;
                current_time_ = decoded_frame_.pts;
                current_frame_ = decoded_frame_.frame_number;
                current_raw_timestamp_ = decoded_frame_.raw_timestamp;

                // Fallback: check decoded frame for display matrix
                if (rotation_ == 0 && frame_) {
                    for (int i = 0; i < frame_->nb_side_data; i++) {
                        if (frame_->side_data[i]->type == AV_FRAME_DATA_DISPLAYMATRIX) {
                            rotation_ = media::legacyQuarterTurn(media::detail::describeDisplayMatrix(
                                frame_->side_data[i]->data, frame_->side_data[i]->size));
                            break;
                        }
                    }
                    rotation_ = ((rotation_ % 360) + 360) % 360;
                    if (rotation_ != 0 && rotation_ != 90 && rotation_ != 180 && rotation_ != 270)
                        rotation_ = 0;
                }
            } else {
                if (first_frame_result == DecodeResult::EndOfStream)
                    setError("Video contains no decodable frames");
                close();
                return false;
            }

            is_open_ = true;
            eof_reached_ = false;
            playback_start_time_ = -1.0;
            stop_decode_thread_ = false;
            decode_thread_ = std::thread(&Impl::decodeThreadFunc, this);

            return true;
        }

        void close() {
            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                stop_decode_thread_ = true;
            }
            queue_cv_.notify_all();

            if (decode_thread_.joinable()) {
                decode_thread_.join();
            }

            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                preview_seek_pending_ = false;
                pending_step_ = PreviewStep::None;
                while (!frame_queue_.empty()) {
                    frame_queue_.pop();
                }
            }

            if (sws_ctx_) {
                sws_freeContext(sws_ctx_);
                sws_ctx_ = nullptr;
            }
            hdr_renderer_.reset();
            resetDecoderPumpState();
            if (frame_) {
                av_frame_free(&frame_);
                frame_ = nullptr;
            }
            if (sw_frame_) {
                av_frame_free(&sw_frame_);
                sw_frame_ = nullptr;
            }
            if (packet_) {
                av_packet_free(&packet_);
                packet_ = nullptr;
            }
            if (codec_ctx_) {
                avcodec_free_context(&codec_ctx_);
                codec_ctx_ = nullptr;
            }
            if (hw_device_ctx_) {
                av_buffer_unref(&hw_device_ctx_);
                hw_device_ctx_ = nullptr;
            }
            if (fmt_ctx_) {
                avformat_close_input(&fmt_ctx_);
                fmt_ctx_ = nullptr;
            }

            video_stream_idx_ = -1;
            is_open_ = false;
            is_playing_ = false;
            using_hw_decode_ = false;
            is_hdr_ = false;
            hdr_to_sdr_ = false;
            {
                std::lock_guard lock(lut_mutex_);
                lut_.reset();
            }
            preview_rotation_ = 0;
            logged_hdr_rgba_preview_path_ = false;
            hdr_capability_error_reported_ = false;
            hdr_format_ = HdrFormat::SDR;
            log_profile_.clear();
            source_colorspace_ = AVCOL_SPC_UNSPECIFIED;
            source_range_ = AVCOL_RANGE_UNSPECIFIED;
            current_time_ = 0;
            current_frame_ = 0;
            current_raw_timestamp_ = AV_NOPTS_VALUE;
            stream_start_timestamp_ = 0;
            next_fallback_timestamp_ = 0;
            frame_duration_timestamp_ = 1;
            duration_.store(0.0);
            total_frames_.store(0);
            untimed_stream_ = false;
            display_width_ = 0;
            display_height_ = 0;
            display_buffer_.clear();
            display_gpu_rotation_ = false;
            playback_start_time_ = -1.0;
            eof_reached_ = false;
            decode_failed_ = false;
        }

        [[nodiscard]] bool isOpen() const { return is_open_; }

        void play() {
            if (!is_open_) {
                return;
            }

            {
                std::lock_guard lock(queue_mutex_);
                seek_approximate_ = false;
                pending_step_ = PreviewStep::None;
                is_playing_ = true;
                playback_start_time_ = -1;
            }
            queue_cv_.notify_all();
        }

        void pause() { is_playing_ = false; }

        void pauseAndRestorePreview() {
            pause();
            const int target_w = width_.load(std::memory_order_acquire);
            const int target_h = height_.load(std::memory_order_acquire);
            if (current_raw_timestamp_ != AV_NOPTS_VALUE &&
                static_cast<int64_t>(display_width_) * display_height_ <
                    static_cast<int64_t>(target_w) * target_h) {
                seekTimestamp(current_raw_timestamp_, true);
            }
        }

        void togglePlayPause() {
            if (is_playing_)
                pauseAndRestorePreview();
            else
                play();
        }

        [[nodiscard]] bool isPlaying() const { return is_playing_; }

        void seek(double seconds, const bool interactive = false, const bool approximate = false) {
            if (!is_open_) {
                return;
            }

            pause();
            const double current_duration = duration_.load();
            seconds = current_duration > 0.0 ? std::clamp(seconds, 0.0, current_duration)
                                             : std::max(seconds, 0.0);
            const long double timestamp_value =
                static_cast<long double>(stream_start_timestamp_) +
                std::round(static_cast<long double>(seconds) / time_base_);
            const int64_t timestamp =
                timestamp_value <=
                        static_cast<long double>(std::numeric_limits<int64_t>::min())
                    ? std::numeric_limits<int64_t>::min()
                : timestamp_value >=
                        static_cast<long double>(std::numeric_limits<int64_t>::max())
                    ? std::numeric_limits<int64_t>::max()
                    : static_cast<int64_t>(timestamp_value);
            seekTimestamp(timestamp, interactive, approximate);
        }

        bool rerenderCurrentFrame() {
            if (!is_open_ || current_raw_timestamp_ == AV_NOPTS_VALUE)
                return false;

            const bool resume_playback = is_playing_;
            pause();
            seekTimestamp(current_raw_timestamp_);
            const bool rendered = !decode_failed_ && current_raw_timestamp_ != AV_NOPTS_VALUE;
            if (resume_playback && rendered)
                play();
            return rendered;
        }

        void seekTimestamp(const int64_t timestamp, const bool interactive = false, const bool approximate = false) {
            if (!is_open_)
                return;

            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                // Keep a finished scrub frame available to the UI while the
                // decoder works on the next position. Drop normal play-ahead.
                if (!approximate || !seek_approximate_)
                    frame_queue_ = {};
                preview_seek_pending_ = interactive;
                pending_step_ = PreviewStep::None;
                seek_target_ = timestamp;
                seek_approximate_ = approximate;
                seek_requested_.store(true);
            }
            queue_cv_.notify_all();
            if (interactive)
                return;

            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                queue_cv_.wait(lock, [this] {
                    return stop_decode_thread_ ||
                           (!seek_requested_ && !seek_in_progress_ &&
                            (!frame_queue_.empty() || eof_reached_ || decode_failed_));
                });

                if (!frame_queue_.empty()) {
                    auto frame = std::move(frame_queue_.front());
                    frame_queue_.pop();
                    displayFrame(std::move(frame));
                }
            }
        }

        void seekFrame(const int64_t frame_number) { seek(static_cast<double>(frame_number) / fps_); }

        void stepForward() {
            if (!is_open_) {
                return;
            }
            pause();

            std::unique_lock<std::mutex> lock(queue_mutex_);
            seek_approximate_ = false;
            pending_step_ = PreviewStep::Forward;
            if (!preview_seek_pending_)
                presentPendingStep(lock);
            queue_cv_.notify_all();
        }

        bool presentPendingStep(std::unique_lock<std::mutex>& lock) {
            if (pending_step_ == PreviewStep::Backward) {
                pending_step_ = PreviewStep::None;
                if (!decode_failed_) {
                    lock.unlock();
                    seekPreviousFrame(true);
                }
                return false;
            }
            if (frame_queue_.empty()) {
                if (eof_reached_ || decode_failed_)
                    pending_step_ = PreviewStep::None;
                return false;
            }
            pending_step_ = PreviewStep::None;
            auto frame = std::move(frame_queue_.front());
            frame_queue_.pop();
            const int target_w = width_.load(std::memory_order_acquire);
            const int target_h = height_.load(std::memory_order_acquire);
            if (static_cast<int64_t>(frame.width) * frame.height <
                static_cast<int64_t>(target_w) * target_h) {
                lock.unlock();
                seekTimestamp(frame.raw_timestamp, true);
                return false;
            }
            displayFrame(std::move(frame));
            queue_cv_.notify_all();
            return true;
        }

        void stepBackward() {
            if (!is_open_) {
                return;
            }
            pause();
            {
                std::lock_guard lock(queue_mutex_);
                if (preview_seek_pending_) {
                    seek_approximate_ = false;
                    pending_step_ = PreviewStep::Backward;
                    return;
                }
            }
            seekPreviousFrame(false);
        }

        void seekPreviousFrame(const bool interactive) {
            const int64_t target = std::max<int64_t>(0, current_frame_ - 1);
            seek(static_cast<double>(target) / fps_, interactive);
        }

        [[nodiscard]] bool hasPendingPreviewUpdate() const {
            std::lock_guard lock(queue_mutex_);
            return preview_seek_pending_ || pending_step_ != PreviewStep::None;
        }

        bool update(double /*current_wall_time*/) {
            if (!is_open_) {
                return false;
            }

            std::unique_lock<std::mutex> lock(queue_mutex_);
            if (preview_seek_pending_) {
                const bool settled = !seek_requested_ && !seek_in_progress_;
                preview_seek_pending_ = !settled;
                if (!frame_queue_.empty()) {
                    auto frame = std::move(frame_queue_.front());
                    frame_queue_.pop();
                    displayFrame(std::move(frame));
                    playback_start_time_ = -1.0;
                    lock.unlock();
                    queue_cv_.notify_all();
                    return true;
                }
                if (!settled)
                    return false;
                queue_cv_.notify_all();
            }
            if (pending_step_ != PreviewStep::None)
                return presentPendingStep(lock);
            if (!is_playing_)
                return false;

            const double now = monotonicSeconds();
            if (playback_start_time_ < 0.0 && !frame_queue_.empty())
                playback_start_time_ = now - frame_queue_.front().pts;
            const double target_pts = now - playback_start_time_;
            const double frame_period = 1.0 / std::max(fps_, 1.0);
            const double presentation_slack = frame_period * 0.5;

            if (frame_queue_.empty()) {
                lock.unlock();
                if (eof_reached_ && (playback_start_time_ < 0.0 || target_pts >= duration_.load() - presentation_slack))
                    pauseAndRestorePreview();
                return false;
            }

            // Present the newest frame whose PTS is due. When decode/render
            // falls behind, discard older queued frames rather than slowing
            // playback below the source time base.
            bool presented = false;
            while (!frame_queue_.empty() && frame_queue_.front().pts <= target_pts + presentation_slack) {
                auto frame = std::move(frame_queue_.front());
                frame_queue_.pop();
                displayFrame(std::move(frame));
                presented = true;
            }

            lock.unlock();
            queue_cv_.notify_all();

            return presented;
        }

        [[nodiscard]] const uint8_t* currentFrameData() const {
            return display_buffer_.empty() ? nullptr : display_buffer_.data();
        }
        [[nodiscard]] int currentFrameChannels() const { return display_channels_; }
        [[nodiscard]] bool currentFrameHasGpuRotation() const { return display_gpu_rotation_; }

        [[nodiscard]] int width() const { return display_width_; }
        [[nodiscard]] int height() const { return display_height_; }
        [[nodiscard]] int sourceWidth() const { return src_width_.load(std::memory_order_acquire); }
        [[nodiscard]] int sourceHeight() const { return src_height_.load(std::memory_order_acquire); }
        [[nodiscard]] int rotation() const { return rotation_; }
        [[nodiscard]] bool isHdr() const { return is_hdr_; }
        [[nodiscard]] bool isHdrConversionSupported() {
            if (!is_hdr_ || !isHdrTonemapSupported(hdr_format_))
                return false;
            if (!hdr_renderer_)
                hdr_renderer_ = std::make_unique<HdrLibplaceboRenderer>();
            std::string renderer_error;
            if (hdr_renderer_->isAvailable(renderer_error))
                return true;
            if (!hdr_capability_error_reported_) {
                setError("HDR-to-SDR preview unavailable: " + renderer_error);
                hdr_capability_error_reported_ = true;
            }
            return false;
        }
        [[nodiscard]] std::string hdrInfo() const { return hdr_info_; }
        [[nodiscard]] video::VideoSourceColor sourceColor() const { return {hdr_format_, log_profile_}; }
        void setHdrToSdr(const bool enabled) {
            const bool value = enabled && isHdrConversionSupported();
            if (hdr_to_sdr_.exchange(value) != value && hdr_renderer_)
                hdr_renderer_->reset();
        }
        void setColorOptions(const video::VideoColorOptions& options) {
            const auto resolved = video::resolveVideoColor(options.forPath(path_), sourceColor());
            {
                std::lock_guard lock(lut_mutex_);
                lut_ = resolved.lut;
                lut_full_range_ = resolved.default_full_range;
            }
            setHdrToSdr(resolved.operation == video::ResolvedVideoColor::Operation::HdrToSdr);
        }
        void setPreviewRotation(const int degrees) {
            const int normalized = ((degrees % 360) + 360) % 360;
            const int rotation = normalized - normalized % 90;
            if (preview_rotation_.exchange(rotation) != rotation && hdr_renderer_)
                hdr_renderer_->reset();
        }
        std::string takeError() {
            std::lock_guard lock(error_mutex_);
            std::string error = std::move(last_error_);
            last_error_.clear();
            return error;
        }
        [[nodiscard]] double currentTime() const { return current_time_; }
        [[nodiscard]] double duration() const { return duration_.load(); }
        [[nodiscard]] double fps() const { return fps_; }

    private:
        void displayFrame(DecodedFrame&& frame) {
            display_buffer_ = std::move(frame.data);
            display_channels_ = frame.channels;
            display_width_ = frame.width;
            display_height_ = frame.height;
            display_gpu_rotation_ = frame.gpu_rotation;
            current_time_ = frame.pts;
            current_frame_ = frame.frame_number;
            current_raw_timestamp_ = frame.raw_timestamp;
        }

        void setError(std::string error) {
            std::lock_guard lock(error_mutex_);
            last_error_ = std::move(error);
            decode_failed_.store(true);
        }

        void clearError() {
            std::lock_guard lock(error_mutex_);
            last_error_.clear();
            decode_failed_.store(false);
        }

        void resetDecoderPumpState() {
            if (packet_)
                av_packet_unref(packet_);
            packet_pending_ = false;
            demux_eof_ = false;
            decoder_drain_sent_ = false;
            skip_video_conversion_ = false;
        }

        [[nodiscard]] int64_t decodedFrameTimestamp() {
            int64_t timestamp = untimed_stream_ ? AV_NOPTS_VALUE : frame_->best_effort_timestamp;
            if (timestamp == AV_NOPTS_VALUE && !untimed_stream_)
                timestamp = frame_->pts;
            if (timestamp == AV_NOPTS_VALUE)
                timestamp = next_fallback_timestamp_;

            const int64_t duration = !untimed_stream_ && frame_->duration > 0
                                         ? frame_->duration
                                         : frame_duration_timestamp_;
            const int64_t positive_duration = std::max<int64_t>(duration, 1);
            next_fallback_timestamp_ =
                timestamp > std::numeric_limits<int64_t>::max() - positive_duration
                    ? std::numeric_limits<int64_t>::max()
                    : timestamp + positive_duration;
            return timestamp;
        }

        void setDecodedFrameTiming() {
            decoded_frame_.raw_timestamp = decodedFrameTimestamp();
            const long double relative_timestamp =
                static_cast<long double>(decoded_frame_.raw_timestamp) -
                static_cast<long double>(stream_start_timestamp_);
            const long double presentation_time =
                relative_timestamp * static_cast<long double>(time_base_);
            decoded_frame_.pts = static_cast<double>(presentation_time);
            if (!std::isfinite(decoded_frame_.pts)) {
                decoded_frame_.pts = 0.0;
            }
            const long double frame_number =
                std::round(static_cast<long double>(decoded_frame_.pts) * fps_);
            decoded_frame_.frame_number =
                frame_number <= 0.0L
                    ? 0
                : frame_number >=
                        static_cast<long double>(std::numeric_limits<int64_t>::max())
                    ? std::numeric_limits<int64_t>::max()
                    : static_cast<int64_t>(frame_number);
        }

        void decodeThreadFunc() {
            while (true) {
                std::unique_lock<std::mutex> lock(queue_mutex_);

                queue_cv_.wait(lock, [this] {
                    return stop_decode_thread_ || seek_requested_ ||
                           (!preview_seek_pending_ && !seek_approximate_ && !eof_reached_ && !decode_failed_ &&
                            frame_queue_.size() < FRAME_QUEUE_SIZE);
                });

                if (stop_decode_thread_) {
                    break;
                }

                if (seek_requested_) {
                    const int64_t target_timestamp = seek_target_;
                    const bool approximate = seek_approximate_;
                    seek_requested_ = false;
                    seek_in_progress_ = true;
                    lock.unlock();
                    performSeek(target_timestamp, approximate);
                    lock.lock();
                    seek_in_progress_ = false;
                    lock.unlock();
                    queue_cv_.notify_all();
                    continue;
                }

                lock.unlock();

                scrub_exact_target_.reset();
                const DecodeResult result = decodeNextFrame();
                if (result == DecodeResult::Frame) {
                    std::lock_guard<std::mutex> qlock(queue_mutex_);
                    if (!seek_requested_)
                        frame_queue_.push(std::move(decoded_frame_));
                } else if (result == DecodeResult::EndOfStream) {
                    eof_reached_ = true;
                    queue_cv_.notify_all();
                } else {
                    decode_failed_ = true;
                    queue_cv_.notify_all();
                }
            }
        }

        void performSeek(const int64_t timestamp, const bool approximate) {
            const bool reuse = !approximate && scrub_exact_target_ == timestamp;
            scrub_exact_target_.reset();
            if (reuse) {
                if (hdr_renderer_)
                    hdr_renderer_->reset();
                publishSeekFrame(false);
                return;
            }

            const int64_t last = decoded_frame_.raw_timestamp;
            // Small forward steps can keep decoding the current GOP, including
            // an exact release just ahead of the last decoded scrub frame.
            const bool sequential = !untimed_stream_ && !eof_reached_ && !demux_eof_ && !decode_failed_ &&
                                    last != AV_NOPTS_VALUE && timestamp > last &&
                                    (static_cast<long double>(timestamp) - last) * time_base_ <= 0.25;
            if (!sequential) {
                const int seek_result = untimed_stream_
                                            ? av_seek_frame(fmt_ctx_, -1, 0, AVSEEK_FLAG_BYTE)
                                            : av_seek_frame(fmt_ctx_, video_stream_idx_, timestamp,
                                                            AVSEEK_FLAG_BACKWARD);
                if (seek_result < 0) {
                    setError("Video seek failed: " + ffmpegError(seek_result));
                    resetDecoderPumpState();
                    return;
                }

                avcodec_flush_buffers(codec_ctx_);
                resetDecoderPumpState();
                eof_reached_ = false;
                decode_failed_ = false;
                next_fallback_timestamp_ = untimed_stream_ ? stream_start_timestamp_ : timestamp;
            }
            // Scrub has no temporal peak history. Reset it before an exact
            // frame so output cannot inherit peaks from an unrelated scene.
            if (!approximate && hdr_renderer_)
                hdr_renderer_->reset();

            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(45);
            bool coarse_frame_shown = false;
            skip_video_conversion_ = true;
            while (!stop_decode_thread_) {
                const DecodeResult result = decodeNextFrame();
                if (result != DecodeResult::Frame) {
                    if (result == DecodeResult::EndOfStream) {
                        eof_reached_ = true;
                        if (!coarse_frame_shown)
                            setError("No decoded frame was available at the requested timestamp");
                    } else {
                        decode_failed_ = true;
                    }
                    break;
                }

                const bool at_target = decoded_frame_.raw_timestamp >= timestamp;
                if (approximate) {
                    std::lock_guard lock(queue_mutex_);
                    if (seek_requested_ && !seek_approximate_ && seek_target_ == timestamp && !at_target)
                        continue;
                    if (seek_requested_ && (!seek_approximate_ || coarse_frame_shown)) {
                        if (at_target)
                            scrub_exact_target_ = timestamp;
                        break;
                    }
                }
                if (!at_target && (!approximate || coarse_frame_shown || std::chrono::steady_clock::now() < deadline))
                    continue;

                if (!publishSeekFrame(approximate))
                    break;
                if (at_target) {
                    if (approximate)
                        scrub_exact_target_ = timestamp;
                    break;
                }
                // Refine toward the requested frame while the pointer holds
                // still. A new request takes priority over this extra work.
                coarse_frame_shown = true;
                skip_video_conversion_ = true;
            }
            skip_video_conversion_ = false;
        }

        bool publishSeekFrame(const bool approximate) {
            skip_video_conversion_ = false;
            if (!convertFrameToBuffer(true, approximate)) {
                decode_failed_ = true;
                return false;
            }
            {
                std::lock_guard lock(queue_mutex_);
                if (!seek_requested_ || (approximate && seek_approximate_)) {
                    frame_queue_ = {};
                    frame_queue_.push(std::move(decoded_frame_));
                }
            }
            queue_cv_.notify_all();
            return true;
        }

        DecodeResult decodeNextFrame() {
            while (true) {
                av_frame_unref(frame_);
                const int receive_result = avcodec_receive_frame(codec_ctx_, frame_);
                if (receive_result == 0) {
                    video::restoreCuvidFullRange(frame_, codec_ctx_,
                                                 fmt_ctx_->streams[video_stream_idx_]->codecpar);
                    return convertFrameToBuffer() ? DecodeResult::Frame : DecodeResult::Error;
                }
                if (receive_result == AVERROR_EOF)
                    return DecodeResult::EndOfStream;
                if (receive_result != AVERROR(EAGAIN)) {
                    setError("Video decoder receive failed: " + ffmpegError(receive_result));
                    return DecodeResult::Error;
                }

                if (packet_pending_) {
                    const int send_result = avcodec_send_packet(codec_ctx_, packet_);
                    if (send_result == 0) {
                        av_packet_unref(packet_);
                        packet_pending_ = false;
                        continue;
                    }
                    if (send_result == AVERROR(EAGAIN))
                        continue;

                    av_packet_unref(packet_);
                    packet_pending_ = false;
                    setError("Video decoder packet submission failed: " + ffmpegError(send_result));
                    return DecodeResult::Error;
                }

                if (demux_eof_) {
                    if (decoder_drain_sent_)
                        return DecodeResult::EndOfStream;

                    const int flush_result = avcodec_send_packet(codec_ctx_, nullptr);
                    if (flush_result == 0) {
                        decoder_drain_sent_ = true;
                        continue;
                    }
                    if (flush_result == AVERROR_EOF)
                        return DecodeResult::EndOfStream;
                    if (flush_result == AVERROR(EAGAIN))
                        continue;

                    setError("Video decoder drain failed: " + ffmpegError(flush_result));
                    return DecodeResult::Error;
                }

                while (true) {
                    const int read_result = av_read_frame(fmt_ctx_, packet_);
                    if (read_result == AVERROR_EOF) {
                        demux_eof_ = true;
                        break;
                    }
                    if (read_result < 0) {
                        setError("Video demux failed: " + ffmpegError(read_result));
                        return DecodeResult::Error;
                    }
                    if (packet_->stream_index == video_stream_idx_) {
                        packet_pending_ = true;
                        break;
                    }
                    av_packet_unref(packet_);
                }
            }
        }

        bool convertFrameToBuffer(const bool preserve_timing = false, const bool interactive_preview = false) {
            AVFrame* src_frame = frame_;
            if (!preserve_timing)
                setDecodedFrameTiming();

            if (skip_video_conversion_) {
                decoded_frame_.data.clear();
                decoded_frame_.channels = 3;
                decoded_frame_.width = width_.load(std::memory_order_acquire);
                decoded_frame_.height = height_.load(std::memory_order_acquire);
                decoded_frame_.gpu_rotation = false;
                return true;
            }

            if (!src_frame || !validVideoDimensions(src_frame->width, src_frame->height, 4)) {
                setError("Decoded video frame dimensions exceed safe bounds");
                return false;
            }

            if (using_hw_decode_ && frame_->format == AV_PIX_FMT_CUDA) {
                av_frame_unref(sw_frame_);
                const int transfer_result = av_hwframe_transfer_data(sw_frame_, frame_, 0);
                if (transfer_result < 0) {
                    setError("Hardware video frame transfer failed: " + ffmpegError(transfer_result));
                    return false;
                }
                const int props_result = av_frame_copy_props(sw_frame_, frame_);
                if (props_result < 0) {
                    av_frame_unref(sw_frame_);
                    setError("Hardware video frame metadata copy failed: " + ffmpegError(props_result));
                    return false;
                }
                src_frame = sw_frame_;
                if (!validVideoDimensions(src_frame->width, src_frame->height, 4)) {
                    setError("Transferred hardware video frame dimensions exceed safe bounds");
                    return false;
                }
            }

            if (src_frame->format == AV_PIX_FMT_NONE || !src_frame->data[0] || src_frame->linesize[0] == 0) {
                setError("Decoded video frame has invalid pixel format or plane layout");
                return false;
            }

            const int frame_w = src_frame->width;
            const int frame_h = src_frame->height;
            int cur_w = width_.load(std::memory_order_acquire);
            int cur_h = height_.load(std::memory_order_acquire);
            if (frame_w != src_width_.load(std::memory_order_acquire) ||
                frame_h != src_height_.load(std::memory_order_acquire)) {
                int next_w = frame_w;
                int next_h = frame_h;
                if (frame_h > MAX_PREVIEW_HEIGHT) {
                    const float preview_scale = static_cast<float>(MAX_PREVIEW_HEIGHT) / frame_h;
                    next_w = std::max(2, static_cast<int>(frame_w * preview_scale) & ~1);
                    next_h = MAX_PREVIEW_HEIGHT;
                }
                if (!validVideoDimensions(next_w, next_h, 4)) {
                    setError("Updated preview frame dimensions exceed safe bounds");
                    return false;
                }
                src_width_.store(frame_w, std::memory_order_release);
                src_height_.store(frame_h, std::memory_order_release);
                width_.store(next_w, std::memory_order_release);
                height_.store(next_h, std::memory_order_release);
                cur_w = next_w;
                cur_h = next_h;
                frame_size_ = static_cast<size_t>(cur_w) * cur_h * 3;
            }

            // Decode from the original in both modes. During transport, limit
            // conversion and upload cost, then restore the normal preview size
            // on an exact seek or pause.
            const int transport_long_edge = interactive_preview ? 640 : 960;
            const bool reduced = interactive_preview || (!preserve_timing && is_playing_);
            const int longest = std::max(cur_w, cur_h);
            const double scale = reduced && longest > transport_long_edge
                                     ? static_cast<double>(transport_long_edge) / longest
                                     : 1.0;
            const int output_width = std::max(1, static_cast<int>(cur_w * scale));
            const int output_height = std::max(1, static_cast<int>(cur_h * scale));
            const auto [lut, default_full_range] = [this] {
                std::lock_guard lock(lut_mutex_);
                return std::pair(lut_, lut_full_range_);
            }();
            if (lut) {
                try {
                    decoded_frame_.data.resize(static_cast<size_t>(output_width) * output_height * 3);
                    video::frameToRgbLutCpu(*src_frame, fmt_ctx_->streams[video_stream_idx_]->codecpar, *lut,
                                            default_full_range, decoded_frame_.data.data(),
                                            output_width, output_height);
                } catch (const std::exception& error) {
                    // LFS-CENSUS-OK(empty-catch): reported as the player's error
                    decoded_frame_.data.clear();
                    setError(error.what());
                    return false;
                }
                decoded_frame_.channels = 3;
                decoded_frame_.width = output_width;
                decoded_frame_.height = output_height;
                decoded_frame_.gpu_rotation = false;
            } else if (is_hdr_ && hdr_to_sdr_) {
                video::inheritHdrStreamColorimetry(src_frame, fmt_ctx_->streams[video_stream_idx_]->codecpar, hdr_format_);
                if (!hdr_renderer_)
                    hdr_renderer_ = std::make_unique<HdrLibplaceboRenderer>();
                std::string renderer_error;
                const int rotation = preview_rotation_.load();
                const bool swapped_dimensions = rotation == 90 || rotation == 270;
                const int rotated_width = swapped_dimensions ? output_height : output_width;
                const int rotated_height = swapped_dimensions ? output_width : output_height;
                const auto mode = interactive_preview ? HdrPreviewMode::Scrub
                                  : reduced           ? HdrPreviewMode::Playback
                                                      : HdrPreviewMode::Still;
                auto described = media::detail::describeDecodedVideoFrame(src_frame, fmt_ctx_->streams[video_stream_idx_]);
                if (!described) {
                    setError(std::string(described.error().detail()));
                    return false;
                }
                if (!hdr_renderer_->tonemapToSdrRgba(&*described,
                                                     hdr_format_,
                                                     rotated_width, rotated_height, rotation,
                                                     decoded_frame_.data, renderer_error, mode)) {
                    LOG_ERROR("HDR preview renderer failed: {}", renderer_error);
                    decoded_frame_.data.clear();
                    setError("HDR preview renderer failed: " + renderer_error);
                    return false;
                }
                decoded_frame_.channels = 4;
                decoded_frame_.width = rotated_width;
                decoded_frame_.height = rotated_height;
                decoded_frame_.gpu_rotation = true;
                if (!logged_hdr_rgba_preview_path_) {
                    LOG_INFO("HDR preview: GPU tonemap RGBA8 readback -> UI upload "
                             "(CPU RGB/RGBA conversion bypassed, GPU rotation={} deg)",
                             rotation);
                    logged_hdr_rgba_preview_path_ = true;
                }
            } else {
                // Preserve conversion precision at native size without slowing capped previews.
                const int sws_flags = frame_w == output_width && frame_h == output_height
                                          ? SWS_BILINEAR
                                          : SWS_FAST_BILINEAR;
                sws_ctx_ = sws_getCachedContext(
                    sws_ctx_, frame_w, frame_h,
                    static_cast<AVPixelFormat>(src_frame->format), output_width, output_height,
                    AV_PIX_FMT_RGB24, sws_flags, nullptr, nullptr, nullptr);
                if (!sws_ctx_) {
                    setError("Failed to create video color conversion context");
                    return false;
                }
                if (!configureVideoToRgbColorimetry(
                        sws_ctx_, src_frame, source_colorspace_, source_range_)) {
                    setError("Failed to configure video color conversion");
                    return false;
                }
                decoded_frame_.data.resize(static_cast<size_t>(output_width) * output_height * 3);
                if (scaleToPackedRgb24(sws_ctx_, src_frame->data, src_frame->linesize, frame_h,
                                       decoded_frame_.data.data(), output_width, output_height, rgb_scratch_) <= 0) {
                    setError("Video color conversion failed");
                    decoded_frame_.data.clear();
                    return false;
                }
                decoded_frame_.channels = 3;
                decoded_frame_.width = output_width;
                decoded_frame_.height = output_height;
                decoded_frame_.gpu_rotation = false;
            }
            return true;
        }

        AVFormatContext* fmt_ctx_ = nullptr;
        AVCodecContext* codec_ctx_ = nullptr;
        AVBufferRef* hw_device_ctx_ = nullptr;
        SwsContext* sws_ctx_ = nullptr;
        std::vector<uint8_t> rgb_scratch_;
        AVFrame* frame_ = nullptr;
        AVFrame* sw_frame_ = nullptr;
        AVPacket* packet_ = nullptr;
        bool packet_pending_ = false;
        bool demux_eof_ = false;
        bool decoder_drain_sent_ = false;
        bool using_hw_decode_ = false;

        int video_stream_idx_ = -1;
        std::atomic<int> src_width_{0};
        std::atomic<int> src_height_{0};
        std::atomic<int> width_{0};
        std::atomic<int> height_{0};
        double fps_ = 0;
        double time_base_ = 0;
        mutable std::atomic<double> duration_{0.0};
        mutable std::atomic<int64_t> total_frames_{0};
        bool untimed_stream_ = false;
        size_t frame_size_ = 0;
        int rotation_ = 0;
        bool is_hdr_ = false;
        std::string hdr_info_;
        HdrFormat hdr_format_ = HdrFormat::SDR;
        AVColorSpace source_colorspace_ = AVCOL_SPC_UNSPECIFIED;
        AVColorRange source_range_ = AVCOL_RANGE_UNSPECIFIED;
        std::atomic<bool> hdr_to_sdr_{false};
        std::string log_profile_;
        std::filesystem::path path_;
        std::mutex lut_mutex_;
        std::shared_ptr<const video::CubeLut> lut_;
        bool lut_full_range_ = false; // ResolvedVideoColor::default_full_range
        std::atomic<int> preview_rotation_{0};
        bool skip_video_conversion_ = false;
        bool logged_hdr_rgba_preview_path_ = false;
        bool hdr_capability_error_reported_ = false;
        std::unique_ptr<HdrLibplaceboRenderer> hdr_renderer_;

        std::vector<uint8_t> display_buffer_;
        int display_channels_ = 3;
        int display_width_ = 0;
        int display_height_ = 0;
        bool display_gpu_rotation_ = false;
        double current_time_ = 0;
        int64_t current_frame_ = 0;
        int64_t current_raw_timestamp_ = AV_NOPTS_VALUE;
        int64_t stream_start_timestamp_ = 0;
        int64_t next_fallback_timestamp_ = 0;
        int64_t frame_duration_timestamp_ = 1;

        double playback_start_time_ = -1;

        bool is_open_ = false;
        std::atomic<bool> is_playing_{false};

        std::thread decode_thread_;
        mutable std::mutex queue_mutex_;
        std::condition_variable queue_cv_;
        std::queue<DecodedFrame> frame_queue_;
        DecodedFrame decoded_frame_;
        std::atomic<bool> stop_decode_thread_{false};
        std::atomic<bool> eof_reached_{false};
        std::atomic<bool> decode_failed_{false};
        std::atomic<bool> seek_requested_{false};
        int64_t seek_target_ = AV_NOPTS_VALUE;
        std::optional<int64_t> scrub_exact_target_;
        bool seek_approximate_ = false;
        bool seek_in_progress_ = false;
        bool preview_seek_pending_ = false;
        enum class PreviewStep { None,
                                 Forward,
                                 Backward };
        PreviewStep pending_step_ = PreviewStep::None;
        std::mutex error_mutex_;
        std::string last_error_;
    };

    VideoPlayer::VideoPlayer() : impl_(std::make_unique<Impl>()) {}
    VideoPlayer::~VideoPlayer() = default;

    bool VideoPlayer::open(const std::filesystem::path& path) { return impl_->open(path); }
    void VideoPlayer::close() { impl_->close(); }
    bool VideoPlayer::isOpen() const { return impl_->isOpen(); }

    void VideoPlayer::togglePlayPause() { impl_->togglePlayPause(); }
    bool VideoPlayer::isPlaying() const { return impl_->isPlaying(); }

    void VideoPlayer::seek(const double seconds) { impl_->seek(seconds); }
    void VideoPlayer::seekPreview(const double seconds, const bool approximate) { impl_->seek(seconds, true, approximate); }
    bool VideoPlayer::hasPendingPreviewUpdate() const { return impl_->hasPendingPreviewUpdate(); }
    bool VideoPlayer::rerenderCurrentFrame() { return impl_->rerenderCurrentFrame(); }
    void VideoPlayer::stepForward() { impl_->stepForward(); }
    void VideoPlayer::stepBackward() { impl_->stepBackward(); }

    bool VideoPlayer::update(const double current_wall_time) { return impl_->update(current_wall_time); }

    const uint8_t* VideoPlayer::currentFrameData() const { return impl_->currentFrameData(); }
    int VideoPlayer::currentFrameChannels() const { return impl_->currentFrameChannels(); }
    bool VideoPlayer::currentFrameHasGpuRotation() const { return impl_->currentFrameHasGpuRotation(); }
    int VideoPlayer::width() const { return impl_->width(); }
    int VideoPlayer::height() const { return impl_->height(); }
    int VideoPlayer::sourceWidth() const { return impl_->sourceWidth(); }
    int VideoPlayer::sourceHeight() const { return impl_->sourceHeight(); }
    int VideoPlayer::rotation() const { return impl_->rotation(); }
    bool VideoPlayer::isHdr() const { return impl_->isHdr(); }
    bool VideoPlayer::isHdrConversionSupported() { return impl_->isHdrConversionSupported(); }
    std::string VideoPlayer::hdrInfo() const { return impl_->hdrInfo(); }
    video::VideoSourceColor VideoPlayer::sourceColor() const { return impl_->sourceColor(); }
    void VideoPlayer::setHdrToSdr(const bool enabled) { impl_->setHdrToSdr(enabled); }
    void VideoPlayer::setColorOptions(const video::VideoColorOptions& options) { impl_->setColorOptions(options); }
    void VideoPlayer::setPreviewRotation(const int degrees) { impl_->setPreviewRotation(degrees); }
    std::string VideoPlayer::takeError() { return impl_->takeError(); }

    double VideoPlayer::currentTime() const { return impl_->currentTime(); }
    double VideoPlayer::duration() const { return impl_->duration(); }
    double VideoPlayer::fps() const { return impl_->fps(); }

} // namespace lfs::io
