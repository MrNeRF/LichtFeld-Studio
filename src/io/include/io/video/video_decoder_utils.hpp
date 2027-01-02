/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstring>
#include <string>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

namespace lfs::io::video {

    // Pure property predicate (testable without touching private FFmpeg FFCodec layout).
    inline bool isSoftwareVideoDecoderProps(const char* const name,
                                            const AVMediaType type,
                                            const AVCodecID id,
                                            const int capabilities,
                                            const AVCodecID expected) noexcept {
        if (!name || type != AVMEDIA_TYPE_VIDEO || id != expected)
            return false;
        constexpr int kExcludedCaps = AV_CODEC_CAP_HARDWARE | AV_CODEC_CAP_HYBRID;
        if ((capabilities & kExcludedCaps) != 0)
            return false;
        if (expected == AV_CODEC_ID_AV1) {
            return std::strcmp(name, "libdav1d") == 0 ||
                   std::strcmp(name, "libaom-av1") == 0;
        }
        return true;
    }

    // Positive software-decoder eligibility predicate: rejects hardware-only decoders,
    // hybrid wrappers (e.g. av1_qsv), and FFmpeg's built-in "av1" hwaccel-only parser stub.
    // For AV1, fails closed to explicitly verified CPU software implementations only.
    inline bool isSoftwareVideoDecoder(const AVCodec* const codec, const AVCodecID expected) noexcept {
        if (!codec || !av_codec_is_decoder(codec))
            return false;
        return isSoftwareVideoDecoderProps(codec->name, codec->type, codec->id, codec->capabilities, expected);
    }

    inline bool isHardwareOnlyVideoDecoder(const AVCodec* const codec) noexcept {
        if (!codec)
            return true;
        return !isSoftwareVideoDecoder(codec, codec->id);
    }

    // Finds a true CPU software decoder for codec_id, failing closed for AV1 to libdav1d /
    // libaom-av1 and never returning FFmpeg's hardware-only "av1" stub, *_cuvid, or *_qsv wrappers.
    inline const AVCodec* findSoftwareVideoDecoder(const AVCodecID codec_id) noexcept {
        if (codec_id == AV_CODEC_ID_AV1) {
            for (const char* name : {"libdav1d", "libaom-av1"}) {
                if (const AVCodec* codec = avcodec_find_decoder_by_name(name);
                    isSoftwareVideoDecoder(codec, codec_id)) {
                    return codec;
                }
            }
            return nullptr;
        }
        if (const AVCodec* def = avcodec_find_decoder(codec_id);
            isSoftwareVideoDecoder(def, codec_id)) {
            return def;
        }
        void* opaque = nullptr;
        while (const AVCodec* candidate = av_codec_iterate(&opaque)) {
            if (isSoftwareVideoDecoder(candidate, codec_id)) {
                return candidate;
            }
        }
        return nullptr;
    }

    inline bool isNonAttachedVideoStream(const AVStream* const stream) noexcept {
        if (!stream || !stream->codecpar || stream->codecpar->codec_type != AVMEDIA_TYPE_VIDEO)
            return false;
        if ((stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0 || stream->attached_pic.size > 0)
            return false;
        return stream->codecpar->codec_id != AV_CODEC_ID_NONE;
    }

    // Selects the best non-attached video stream decodable under the requested backend policy.
    // Prefers FFmpeg's best-stream choice when eligible, falling back deterministically across
    // remaining decodable video tracks so mixed-codec containers never fail on an unsupported track.
    template <typename HasHardwareFn>
    inline int selectDecodableVideoStream(AVFormatContext* const fmt,
                                          const bool allow_software,
                                          const bool allow_hardware,
                                          HasHardwareFn&& has_hardware_decoder) noexcept {
        if (!fmt)
            return -1;
        auto stream_decodable = [&](const int idx) -> bool {
            if (idx < 0 || idx >= static_cast<int>(fmt->nb_streams))
                return false;
            const AVStream* s = fmt->streams[idx];
            if (!isNonAttachedVideoStream(s))
                return false;
            const AVCodecID id = s->codecpar->codec_id;
            const bool sw_ok = allow_software && (findSoftwareVideoDecoder(id) != nullptr);
            const bool hw_ok = allow_hardware && has_hardware_decoder(id);
            return sw_ok || hw_ok;
        };

        const int ffmpeg_best = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (stream_decodable(ffmpeg_best))
            return ffmpeg_best;

        int best_idx = -1;
        bool best_default = false;
        int64_t best_pixels = -1;
        int64_t best_bitrate = -1;
        for (unsigned i = 0; i < fmt->nb_streams; ++i) {
            const int idx = static_cast<int>(i);
            if (!stream_decodable(idx))
                continue;
            const AVStream* s = fmt->streams[idx];
            const bool is_default = (s->disposition & AV_DISPOSITION_DEFAULT) != 0;
            const int64_t pixels =
                static_cast<int64_t>(s->codecpar->width) * static_cast<int64_t>(s->codecpar->height);
            const int64_t bitrate = s->codecpar->bit_rate;
            const bool better =
                (best_idx < 0) ||
                (is_default != best_default ? is_default : pixels != best_pixels ? pixels > best_pixels
                                                                                 : bitrate > best_bitrate);
            if (better) {
                best_idx = idx;
                best_default = is_default;
                best_pixels = pixels;
                best_bitrate = bitrate;
            }
        }
        return best_idx;
    }

    inline std::string unsupportedVideoDecoderMessage(const AVCodecID codec_id,
                                                      const bool hardware_unavailable) {
        const char* const name = avcodec_get_name(codec_id);
        const std::string codec_name = (name && name[0]) ? std::string(name) : std::string("unknown");
        if (codec_id == AV_CODEC_ID_AV1) {
            if (hardware_unavailable) {
                return "AV1 video decoding is unavailable: hardware AV1 decoding (NVIDIA RTX 30-series "
                       "or newer NVDEC) could not be initialized and this build does not include a "
                       "software AV1 decoder (libdav1d). Convert the video to H.264/HEVC or rebuild "
                       "with FFmpeg dav1d support.";
            }
            return "AV1 software decoding is not available in this build (libdav1d not enabled). "
                   "Use hardware AV1 decoding or convert the video to H.264/HEVC.";
        }
        if (hardware_unavailable) {
            return "No supported software decoder for video codec '" + codec_name +
                   "' and hardware decoding is unavailable.";
        }
        return "No supported software decoder for video codec '" + codec_name + "'.";
    }

} // namespace lfs::io::video
