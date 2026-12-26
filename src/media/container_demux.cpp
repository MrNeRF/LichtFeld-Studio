/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "media/container_demux.hpp"

#include "core/path_utils.hpp"
#include "io/video/log_detection.hpp"
#include "io/video/stream_display_rotation.hpp"
#include "io/video/video_metadata.hpp"

extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/display.h>
#include <libavutil/mathematics.h>
#include <libavutil/spherical.h>
#include <libavutil/stereo3d.h>
}

#include <algorithm>
#include <cmath>
#include <memory>
#include <new>
#include <stdexcept>

namespace lfs::media {
    namespace {

        struct ReadBudget {
            std::stop_token stop;
            std::chrono::steady_clock::time_point deadline;
            bool interrupted() const { return stop.stop_requested() || std::chrono::steady_clock::now() >= deadline; }
        };

        bool isGpmd(const AVStream* const stream) {
            return stream && stream->codecpar && stream->codecpar->codec_type == AVMEDIA_TYPE_DATA &&
                   stream->codecpar->codec_tag == MKTAG('g', 'p', 'm', 'd');
        }

        int gpmfDisplayRotationDegrees(const AVStream* const stream) {
            if (!stream || !stream->codecpar)
                return 0;
            const AVPacketSideData* const sd = av_packet_side_data_get(
                stream->codecpar->coded_side_data, stream->codecpar->nb_coded_side_data,
                AV_PKT_DATA_DISPLAYMATRIX);
            if (!sd || sd->size < 9 * sizeof(int32_t))
                return 0;
            const double rot = -av_display_rotation_get(reinterpret_cast<const int32_t*>(sd->data));
            if (!std::isfinite(rot))
                return 0;
            return ((static_cast<int>(std::lround(rot / 90.0)) * 90) % 360 + 360) % 360;
        }

    } // namespace

    int64_t rescalePtsToNanoseconds(const int64_t pts, const int32_t numerator,
                                    const int32_t denominator) noexcept {
        return av_rescale_q(pts, {numerator, denominator}, {1, 1000000000});
    }

    std::vector<std::string> probeContainerCreationTimes(const std::filesystem::path& path) {
        std::vector<std::string> tags;
        const std::string utf8 = core::path_to_utf8(path);
        AVFormatContext* fmt = nullptr;
        if (avformat_open_input(&fmt, utf8.c_str(), nullptr, nullptr) != 0 || !fmt)
            return tags;
        const auto close_fmt = [](AVFormatContext* ctx) { avformat_close_input(&ctx); };
        const std::unique_ptr<AVFormatContext, decltype(close_fmt)> guard(fmt, close_fmt);

        if (const AVDictionaryEntry* const tag = av_dict_get(fmt->metadata, "creation_time", nullptr, 0);
            tag && tag->value && tag->value[0] != '\0') {
            tags.emplace_back(tag->value);
        }
        for (unsigned i = 0; i < fmt->nb_streams; ++i) {
            if (!fmt->streams[i] || !fmt->streams[i]->metadata)
                continue;
            if (const AVDictionaryEntry* const tag =
                    av_dict_get(fmt->streams[i]->metadata, "creation_time", nullptr, 0);
                tag && tag->value && tag->value[0] != '\0') {
                tags.emplace_back(tag->value);
            }
        }
        return tags;
    }

    bool readContainerVideoTrackPts(
        const std::filesystem::path& path,
        const std::span<const int> stream_indices,
        const ContainerTrackPtsOptions& options,
        std::stop_token stop,
        std::vector<ContainerTrackPts>& out_tracks) {
        out_tracks.assign(stream_indices.size(), {});
        if (stop.stop_requested())
            return false;
        const std::string utf8 = core::path_to_utf8(path);
        AVFormatContext* raw = avformat_alloc_context();
        if (!raw)
            throw std::bad_alloc();
        raw->interrupt_callback = {
            [](void* const opaque) { return static_cast<int>(static_cast<std::stop_token*>(opaque)->stop_requested()); },
            &stop};
        if (avformat_open_input(&raw, utf8.c_str(), nullptr, nullptr) < 0) {
            avformat_free_context(raw);
            return false;
        }
        const auto close_fmt = [](AVFormatContext* ctx) { avformat_close_input(&ctx); };
        const std::unique_ptr<AVFormatContext, decltype(close_fmt)> fmt(raw, close_fmt);

        std::vector<int64_t> header_start_pts;
        if (options.use_header_start_pts) {
            header_start_pts.reserve(raw->nb_streams);
            for (unsigned s = 0; s < raw->nb_streams; ++s)
                header_start_pts.push_back(raw->streams[s]->start_time);
        }
        if (options.probe_stream_info && avformat_find_stream_info(raw, nullptr) < 0)
            return false;

        for (size_t ti = 0; ti < stream_indices.size(); ++ti) {
            const int idx = stream_indices[ti];
            if (idx < 0 || static_cast<unsigned>(idx) >= raw->nb_streams)
                return false;
            const AVStream* const stream = raw->streams[idx];
            if (!stream || !stream->codecpar ||
                stream->codecpar->codec_type != AVMEDIA_TYPE_VIDEO ||
                stream->time_base.num <= 0 || stream->time_base.den <= 0)
                return false;
            if (options.reject_attached_pic &&
                ((stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0 || stream->attached_pic.size > 0))
                return false;
            out_tracks[ti].time_base_num = stream->time_base.num;
            out_tracks[ti].time_base_den = stream->time_base.den;
            const int64_t start =
                (options.use_header_start_pts && static_cast<size_t>(idx) < header_start_pts.size())
                    ? header_start_pts[static_cast<size_t>(idx)]
                    : stream->start_time;
            if (start != AV_NOPTS_VALUE)
                out_tracks[ti].start_pts = start;
        }

        for (unsigned s = 0; s < raw->nb_streams; ++s) {
            const bool keep = std::ranges::find(stream_indices, static_cast<int>(s)) != stream_indices.end();
            if (!keep && raw->streams[s])
                raw->streams[s]->discard = AVDISCARD_ALL;
        }

        const auto free_pkt = [](AVPacket* pkt) { av_packet_free(&pkt); };
        const std::unique_ptr<AVPacket, decltype(free_pkt)> packet(av_packet_alloc(), free_pkt);
        if (!packet)
            throw std::bad_alloc();

        int status = AVERROR_EOF;
        while (!stop.stop_requested() && (status = av_read_frame(raw, packet.get())) >= 0) {
            for (size_t ti = 0; ti < stream_indices.size(); ++ti) {
                if (packet->stream_index != stream_indices[ti])
                    continue;
                if (packet->flags & AV_PKT_FLAG_DISCARD)
                    break;
                if (packet->pts == AV_NOPTS_VALUE ||
                    (options.max_packets > 0 && out_tracks[ti].pts.size() >= options.max_packets)) {
                    av_packet_unref(packet.get());
                    return false;
                }
                out_tracks[ti].pts.push_back(packet->pts);
                break;
            }
            av_packet_unref(packet.get());
        }
        return !stop.stop_requested() && status == AVERROR_EOF;
    }

    std::optional<ContainerGpmfStreamInfo> readContainerGpmfStreamRaw(
        const std::filesystem::path& path,
        const size_t max_packets,
        const size_t max_packet_bytes,
        const std::stop_token stop,
        const ContainerGpmfPacketCallback callback,
        void* const user_data) {
        if (stop.stop_requested())
            return std::nullopt;
        const std::string utf8 = core::path_to_utf8(path);
        AVFormatContext* raw = nullptr;
        if (avformat_open_input(&raw, utf8.c_str(), nullptr, nullptr) < 0)
            return std::nullopt;
        const auto close = [](AVFormatContext* ctx) { avformat_close_input(&ctx); };
        const std::unique_ptr<AVFormatContext, decltype(close)> context(raw, close);

        int video_idx = -1;
        int data_idx = -1;
        const auto scan_streams = [&] {
            video_idx = -1;
            data_idx = -1;
            int64_t max_px = 0;
            for (unsigned i = 0; i < context->nb_streams; ++i) {
                const AVStream* const s = context->streams[i];
                if (!s || !s->codecpar)
                    continue;
                if (s->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
                    !(s->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
                    const int64_t px = static_cast<int64_t>(s->codecpar->width) * s->codecpar->height;
                    if (px > max_px) {
                        max_px = px;
                        video_idx = static_cast<int>(i);
                    }
                }
                if (isGpmd(s) && data_idx < 0)
                    data_idx = static_cast<int>(i);
            }
        };
        scan_streams();
        if (data_idx < 0)
            return std::nullopt;

        if (video_idx < 0 || av_guess_frame_rate(context.get(), context->streams[video_idx], nullptr).num <= 0) {
            if (avformat_find_stream_info(context.get(), nullptr) < 0)
                return std::nullopt;
            scan_streams();
        }
        if (video_idx < 0 || data_idx < 0)
            return std::nullopt;

        ContainerGpmfStreamInfo result;
        const AVStream* const video = context->streams[video_idx];
        result.display_rotation_degrees = gpmfDisplayRotationDegrees(video);
        const AVRational rate = av_guess_frame_rate(context.get(), const_cast<AVStream*>(video), nullptr);
        if (rate.num > 0 && rate.den > 0)
            result.video_fps = av_q2d(rate);
        if (video->duration != AV_NOPTS_VALUE && video->duration > 0)
            result.duration_seconds = static_cast<double>(video->duration) * av_q2d(video->time_base);
        else if (context->duration != AV_NOPTS_VALUE && context->duration > 0)
            result.duration_seconds = static_cast<double>(context->duration) / static_cast<double>(AV_TIME_BASE);

        AVStream* const data = context->streams[data_idx];
        const double data_tb = av_q2d(data->time_base);
        const int indexed = avformat_index_get_entries_count(data);
        if (indexed > 0 && static_cast<size_t>(indexed) > max_packets) {
            result.exceeded_packet_limit = true;
            return result;
        }

        if (indexed > 0 && context->pb) {
            std::vector<uint8_t> buffer;
            for (int i = 0; i < indexed && !stop.stop_requested(); ++i) {
                const AVIndexEntry* const entry = avformat_index_get_entry(data, i);
                if (!entry || entry->pos < 0 || entry->size <= 0 ||
                    static_cast<size_t>(entry->size) > max_packet_bytes)
                    continue;
                buffer.resize(static_cast<size_t>(entry->size));
                if (avio_seek(context->pb, entry->pos, SEEK_SET) < 0 ||
                    avio_read(context->pb, buffer.data(), entry->size) != entry->size) {
                    result.io_error = true;
                    break;
                }
                const double pts_s = static_cast<double>(entry->timestamp) * data_tb;
                double duration_s = 0.0;
                if (i + 1 < indexed) {
                    if (const AVIndexEntry* const next = avformat_index_get_entry(data, i + 1);
                        next && next->timestamp > entry->timestamp) {
                        duration_s = static_cast<double>(next->timestamp - entry->timestamp) * data_tb;
                    }
                }
                ++result.packet_count;
                if (callback && !callback(pts_s, duration_s, buffer.data(), buffer.size(), user_data))
                    break;
            }
        } else {
            AVPacket* const avpkt = av_packet_alloc();
            if (!avpkt)
                return std::nullopt;
            const auto free_pkt = [](AVPacket* p) { av_packet_free(&p); };
            const std::unique_ptr<AVPacket, decltype(free_pkt)> pkt_guard(avpkt, free_pkt);
            int read_status = AVERROR_EOF;
            while (!stop.stop_requested() && (read_status = av_read_frame(context.get(), avpkt)) >= 0) {
                bool keep_reading = true;
                if (avpkt->stream_index == data_idx && avpkt->size > 0 &&
                    static_cast<size_t>(avpkt->size) <= max_packet_bytes) {
                    if (result.packet_count >= max_packets) {
                        result.exceeded_packet_limit = true;
                        av_packet_unref(avpkt);
                        break;
                    }
                    const double pts_s = avpkt->pts != AV_NOPTS_VALUE ? static_cast<double>(avpkt->pts) * data_tb : 0.0;
                    const double duration_s = avpkt->duration > 0 ? static_cast<double>(avpkt->duration) * data_tb : 0.0;
                    ++result.packet_count;
                    if (callback && !callback(pts_s, duration_s, avpkt->data,
                                              static_cast<size_t>(avpkt->size), user_data)) {
                        keep_reading = false;
                    }
                }
                av_packet_unref(avpkt);
                if (!keep_reading)
                    break;
            }
            if (!stop.stop_requested() && !result.exceeded_packet_limit &&
                read_status < 0 && read_status != AVERROR_EOF) {
                result.io_error = true;
            }
        }
        return result;
    }

    ContainerRecordingProbe inspectRecordingContainer(
        const std::filesystem::path& path,
        const std::chrono::steady_clock::time_point deadline,
        const std::stop_token stop) {
        ReadBudget budget{stop, deadline};
        if (budget.interrupted())
            throw std::runtime_error("Camera metadata inspection cancelled");
        const std::string utf8 = core::path_to_utf8(path);
        AVFormatContext* raw = avformat_alloc_context();
        if (!raw)
            throw std::bad_alloc();
        raw->interrupt_callback = {
            [](void* const opaque) { return static_cast<int>(static_cast<ReadBudget*>(opaque)->interrupted()); },
            &budget};
        const int open_err = avformat_open_input(&raw, utf8.c_str(), nullptr, nullptr);
        if (open_err < 0) {
            avformat_free_context(raw);
            char err_buf[AV_ERROR_MAX_STRING_SIZE] = {};
            av_strerror(open_err, err_buf, sizeof(err_buf));
            throw std::runtime_error(std::string("Cannot open video container (") + err_buf +
                                     "): file may be corrupt, truncated, or unsupported");
        }
        const auto close = [](AVFormatContext* context) { avformat_close_input(&context); };
        const std::unique_ptr<AVFormatContext, decltype(close)> context(raw, close);

        {
            bool needs_color_probe = false;
            for (unsigned i = 0; i < raw->nb_streams; ++i) {
                const auto* const stream = raw->streams[i];
                if (!stream || !stream->codecpar || stream->codecpar->codec_type != AVMEDIA_TYPE_VIDEO ||
                    (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0 || stream->attached_pic.size > 0)
                    continue;
                io::video::VideoMetadata header_color;
                io::video::readVideoHdrMetadata(stream->codecpar, header_color);
                if (!header_color.is_hdr && stream->codecpar->color_trc == AVCOL_TRC_UNSPECIFIED) {
                    needs_color_probe = true;
                    break;
                }
            }
            if (needs_color_probe && !budget.interrupted()) {
                // Container headers omitted transfer characteristics (e.g. bitstream-only PQ/HLG VUI).
                // Probe stream info so bitstream HDR is not misclassified as SDR.
                (void)avformat_find_stream_info(raw, nullptr);
            }
        }

        ContainerRecordingProbe result;
        result.log_profile = io::video::detectLogProfile(raw, path);
        if (raw->metadata) {
            if (const AVDictionaryEntry* const tag = av_dict_get(raw->metadata, "creation_time", nullptr, 0);
                tag && tag->value && tag->value[0] != '\0') {
                result.creation_times.emplace_back(tag->value);
            }
        }
        for (unsigned i = 0; i < raw->nb_streams; ++i) {
            const auto* const stream = raw->streams[i];
            if (!stream || !stream->metadata || !stream->codecpar ||
                stream->codecpar->codec_type != AVMEDIA_TYPE_VIDEO)
                continue;
            if (const AVDictionaryEntry* const tag = av_dict_get(stream->metadata, "creation_time", nullptr, 0);
                tag && tag->value && tag->value[0] != '\0') {
                result.creation_times.emplace_back(tag->value);
            }
        }

        for (unsigned i = 0; i < raw->nb_streams; ++i) {
            const auto* const stream = raw->streams[i];
            if (!stream || !stream->codecpar)
                continue;
            if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
                const bool camera_image = stream->codecpar->width > 0 && stream->codecpar->height > 0 &&
                                          !(stream->disposition & AV_DISPOSITION_ATTACHED_PIC);
                if (camera_image && result.spherical_projection.empty()) {
                    const auto* const stereo = av_packet_side_data_get(
                        stream->codecpar->coded_side_data, stream->codecpar->nb_coded_side_data,
                        AV_PKT_DATA_STEREO3D);
                    result.spherical_stereo = stereo && stereo->size >= sizeof(AVStereo3D) &&
                                              reinterpret_cast<const AVStereo3D*>(stereo->data)->type != AV_STEREO3D_2D;
                    const AVPacketSideData* const sd = av_packet_side_data_get(
                        stream->codecpar->coded_side_data, stream->codecpar->nb_coded_side_data,
                        AV_PKT_DATA_SPHERICAL);
                    if (sd && sd->size >= sizeof(AVSphericalMapping)) {
                        const auto* const sm = reinterpret_cast<const AVSphericalMapping*>(sd->data);
                        if (sm->projection == AV_SPHERICAL_EQUIRECTANGULAR) {
                            result.spherical_projection = "equirectangular";
                            result.spherical_cropped =
                                sm->bound_left || sm->bound_top || sm->bound_right || sm->bound_bottom;
                        } else if (sm->projection == AV_SPHERICAL_EQUIRECTANGULAR_TILE) {
                            result.spherical_projection = "equirectangular_tile";
                        } else if (sm->projection == AV_SPHERICAL_CUBEMAP) {
                            result.spherical_projection = "cubemap";
                        }
                    }
                }
                const double duration = stream->duration != AV_NOPTS_VALUE
                                            ? static_cast<double>(stream->duration) * av_q2d(stream->time_base)
                                        : raw->duration != AV_NOPTS_VALUE
                                            ? static_cast<double>(raw->duration) / AV_TIME_BASE
                                            : 0.0;
                io::video::VideoMetadata color;
                io::video::readVideoHdrMetadata(stream->codecpar, color);
                const bool color_known = color.is_hdr || stream->codecpar->color_trc != AVCOL_TRC_UNSPECIFIED;

                ContainerVideoStreamInfo info;
                info.stream_index = static_cast<int>(i);
                info.camera_image = camera_image;
                info.is_hdr = color.is_hdr;
                info.hdr_format = color.hdr_format;
                info.color_known = color_known;
                info.width = stream->codecpar->width;
                info.height = stream->codecpar->height;
                info.time_base_num = stream->time_base.num;
                info.time_base_den = stream->time_base.den;
                info.avg_frame_rate_num = stream->avg_frame_rate.num;
                info.avg_frame_rate_den = stream->avg_frame_rate.den;
                info.duration_seconds = std::isfinite(duration) && duration > 0 ? duration : 0.0;
                if (camera_image && stream->start_time != AV_NOPTS_VALUE)
                    info.start_pts = stream->start_time;
                info.display_rotation = io::video::streamDisplayRotation(*stream);
                result.video_streams.push_back(info);
            }
            if (stream->codecpar->codec_tag == MKTAG('d', 'j', 'm', 'd'))
                result.dji_tracks.push_back(static_cast<int>(i));
            if (stream->codecpar->codec_tag == MKTAG('g', 'p', 'm', 'd'))
                result.has_gpmd_track = true;
        }

        return result;
    }

    void scanContainerTrackPacketsRaw(
        const std::filesystem::path& path,
        const std::span<const int> target_streams,
        const size_t max_packets,
        const uint64_t max_scanned_bytes,
        const size_t max_packet_bytes,
        const std::string_view oversize_error_message,
        const std::chrono::steady_clock::time_point deadline,
        const std::stop_token stop,
        uint64_t& out_scanned_bytes,
        const ContainerPacketCallback callback,
        void* const user_data) {
        out_scanned_bytes = 0;
        ReadBudget budget{stop, deadline};
        if (budget.interrupted())
            throw std::runtime_error("Camera metadata inspection cancelled or exceeded its read budget");

        const std::string utf8 = core::path_to_utf8(path);
        AVFormatContext* raw = avformat_alloc_context();
        if (!raw)
            throw std::bad_alloc();
        raw->interrupt_callback = {
            [](void* const opaque) { return static_cast<int>(static_cast<ReadBudget*>(opaque)->interrupted()); },
            &budget};
        const int open_err = avformat_open_input(&raw, utf8.c_str(), nullptr, nullptr);
        if (open_err < 0) {
            avformat_free_context(raw);
            char err_buf[AV_ERROR_MAX_STRING_SIZE] = {};
            av_strerror(open_err, err_buf, sizeof(err_buf));
            throw std::runtime_error(std::string("Cannot open video container (") + err_buf +
                                     "): file may be corrupt, truncated, or unsupported");
        }
        const auto close = [](AVFormatContext* context) { avformat_close_input(&context); };
        const std::unique_ptr<AVFormatContext, decltype(close)> context(raw, close);

        const auto free_packet = [](AVPacket* pkt) { av_packet_free(&pkt); };
        const std::unique_ptr<AVPacket, decltype(free_packet)> packet(av_packet_alloc(), free_packet);
        if (!packet)
            throw std::bad_alloc();

        uint64_t scanned_bytes = 0;
        for (size_t count = 0; count < max_packets && scanned_bytes <= max_scanned_bytes; ++count) {
            if (budget.interrupted())
                throw std::runtime_error("Camera metadata inspection cancelled or exceeded its read budget");
            const int read_status = av_read_frame(raw, packet.get());
            if (read_status < 0) {
                if (budget.interrupted())
                    throw std::runtime_error("Camera metadata inspection cancelled or exceeded its read budget");
                break;
            }
            if (packet->size < 0) {
                av_packet_unref(packet.get());
                throw std::runtime_error("Invalid recording packet size");
            }
            scanned_bytes += static_cast<uint64_t>(packet->size);
            out_scanned_bytes = scanned_bytes;
            const int stream = packet->stream_index;
            if (std::ranges::find(target_streams, stream) != target_streams.end()) {
                if (static_cast<size_t>(packet->size) > max_packet_bytes) {
                    av_packet_unref(packet.get());
                    throw std::runtime_error(std::string(oversize_error_message));
                }
                const bool done = callback &&
                                  callback(stream, packet->data, static_cast<size_t>(packet->size), user_data);
                av_packet_unref(packet.get());
                if (done)
                    break;
                continue;
            }
            av_packet_unref(packet.get());
        }
    }

} // namespace lfs::media
