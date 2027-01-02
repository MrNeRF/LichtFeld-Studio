/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "recording_metadata.hpp"
#include "companion_telemetry.hpp"
#include "dji_wire.hpp"
#include "image_sequence.hpp"
#include "io/video/ffmpeg_logging.hpp"
#include "io/video/log_detection.hpp"
#include "io/video/split_insv.hpp"
#include "io/video/stream_display_rotation.hpp"
#include "io/video/video_metadata.hpp"
#include "recording_calibration.hpp"
#include "rig_video.hpp"
#include "submap_merge.hpp"
#include "tersus_mvp_s1.hpp"
#include "vi_mcap.hpp"
#include <core/event_bridge/localization_manager.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <core/slam_capture_path.hpp>

extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/common.h>
#include <libavutil/intreadwrite.h>
#include <libavutil/mathematics.h>
#include <libavutil/spherical.h>
#include <libavutil/stereo3d.h>
}

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>

namespace lfs::slam {
    PackedFisheyeSource packedFisheyeFromString(const std::string_view layout, const bool reverse_lenses) {
        if (layout == "side_by_side")
            return {PackedFisheyeLayout::SideBySide, reverse_lenses};
        if (layout == "top_bottom")
            return {PackedFisheyeLayout::TopBottom, reverse_lenses};
        throw std::invalid_argument("Unknown packed fisheye layout");
    }

    size_t packedFisheyeLensSize(const size_t width, const size_t height, const PackedFisheyeLayout layout) {
        const bool horizontal = layout == PackedFisheyeLayout::SideBySide;
        const size_t lens_size = horizontal ? height : width;
        const size_t packed_size = horizontal ? width : height;
        if (lens_size == 0 || packed_size % 2 != 0 || packed_size / 2 != lens_size)
            throw std::invalid_argument(LOC("capture.packed_bad_dimensions"));
        return lens_size;
    }

    CameraVendor cameraVendorFromString(const std::string_view value) {
        if (value == "auto")
            return CameraVendor::Auto;
        if (value == "dji")
            return CameraVendor::DJI;
        if (value == "insta360")
            return CameraVendor::Insta360;
        throw std::invalid_argument("Camera vendor must be auto, dji or insta360");
    }

    const char* cameraVendorName(const CameraVendor vendor) {
        switch (vendor) {
        case CameraVendor::Auto: return "auto";
        case CameraVendor::DJI: return "dji";
        case CameraVendor::Insta360: return "insta360";
        }
        throw std::invalid_argument("Invalid camera vendor");
    }

    namespace {
        bool has_insta_trailer(const std::filesystem::path& path) {
            constexpr std::string_view magic = "8db42d694ccc418790edff439fe026bf";
            std::ifstream input(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
            if (!input || input.tellg() < std::streamoff(magic.size()))
                return false;
            input.seekg(-std::streamoff(magic.size()), std::ios::end);
            std::string tail(magic.size(), '\0');
            input.read(tail.data(), std::streamsize(tail.size()));
            return input && tail == magic;
        }

        bool isSupportedSplitInsv(const InsvMetadata& metadata) {
            return metadata.trailer_version == 3 && metadata.maker.has_value();
        }

        struct ReadBudget {
            std::stop_token stop;
            std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            bool interrupted() const { return stop.stop_requested() || std::chrono::steady_clock::now() >= deadline; }
        };

        // The legacy DJI text track is independent of the GPS fixes used by the mapper.
        // Use the existing container index at the end of inspection. Never scan video
        // packets looking for optional subtitles or guess between multiple text tracks.
        void readDjiFlightTrack(AVFormatContext& input, RecordingMetadata& metadata, const ReadBudget& budget) {
            auto& report = metadata.report;
            if (!input.pb || !(input.pb->seekable & AVIO_SEEKABLE_NORMAL) || report.at("video_tracks").size() != 1)
                return;
            AVStream* text = nullptr;
            for (unsigned i = 0; i < input.nb_streams; ++i) {
                auto* stream = input.streams[i];
                if (stream->codecpar->codec_id != AV_CODEC_ID_MOV_TEXT)
                    continue;
                if (text)
                    return;
                text = stream;
            }
            if (!text || text->time_base.num <= 0 || text->time_base.den <= 0)
                return;
            constexpr int kMaxFlightSamples = 8192;
            const int count = avformat_index_get_entries_count(text);
            if (count < 2 || count > kMaxFlightSamples || budget.interrupted())
                return;
            const auto* video = input.streams[report.at("video_tracks").front().at("stream_index").get<unsigned>()];
            if (video->time_base.num <= 0 || video->time_base.den <= 0)
                return;
            const int64_t start = video->start_time == AV_NOPTS_VALUE ? 0 : video->start_time;
            const int64_t end = av_sat_add64(start, std::max<int64_t>(0, video->duration));
            const auto file_size = avio_size(input.pb);
            // This is the last read on this private context. Avoid filling a full
            // read-ahead buffer for each tiny sample interleaved with video data.
            input.pb->direct = 1;
            nlohmann::json samples = nlohmann::json::array();
            std::vector<DjiFlightSample> track;
            std::array<uint8_t, 1024> packet{};
            int64_t previous_pts = AV_NOPTS_VALUE;
            for (int i = 0; i < count; ++i) {
                if (budget.interrupted() || (i >= 4 && previous_pts == AV_NOPTS_VALUE))
                    return;
                const auto* entry = avformat_index_get_entry(text, i);
                if (!entry || entry->pos < 0 || entry->pos > file_size || entry->size > file_size - entry->pos ||
                    entry->timestamp == AV_NOPTS_VALUE || (entry->flags & AVINDEX_DISCARD_FRAME) ||
                    entry->size < 2 || size_t(entry->size) > packet.size())
                    return;
                if (avio_seek(input.pb, entry->pos, SEEK_SET) != entry->pos ||
                    avio_read(input.pb, packet.data(), entry->size) != entry->size)
                    return;
                const size_t size = AV_RB16(packet.data());
                if (size + 2 > size_t(entry->size))
                    return;
                const std::string_view body(reinterpret_cast<const char*>(packet.data() + 2), size);
                auto sample = parseDjiFlightSample(body.substr(0, body.find('\0')));
                if (!sample)
                    continue;
                if (entry->timestamp <= previous_pts)
                    return;
                previous_pts = entry->timestamp;
                // Edited clips may retain cues outside the video presentation interval.
                if (av_compare_ts(previous_pts, text->time_base, start, video->time_base) < 0)
                    continue;
                if (video->duration > 0 && av_compare_ts(previous_pts, text->time_base, end, video->time_base) >= 0)
                    break;
                sample->time_s = std::max(0.0, previous_pts * av_q2d(text->time_base) - start * av_q2d(video->time_base));
                track.push_back(*sample);
                auto& row = samples.emplace_back(nlohmann::json{{"time_s", sample->time_s}});
                if (sample->distance_m)
                    row["distance_m"] = *sample->distance_m;
                if (sample->relative_height_m)
                    row["relative_height_m"] = *sample->relative_height_m;
                if (sample->horizontal_speed_mps)
                    row["horizontal_speed_mps"] = *sample->horizontal_speed_mps;
                if (sample->vertical_speed_mps)
                    row["vertical_speed_mps"] = *sample->vertical_speed_mps;
            }
            if (samples.size() >= 2 && !budget.interrupted()) {
                report["dji_flight_samples"] = std::move(samples);
                if (!metadata.srt && !metadata.gpmf)
                    metadata.flight_tracks.push_back(std::move(track));
            }
        }

        std::optional<double> parseIso8601EpochSeconds(const std::string_view text) {
            if (text.size() < 19)
                return std::nullopt;
            auto parse_digits = [&](const size_t pos, const size_t len) -> int {
                if (pos + len > text.size())
                    return -1;
                int v = 0;
                for (size_t i = 0; i < len; ++i) {
                    const char ch = text[pos + i];
                    if (ch < '0' || ch > '9')
                        return -1;
                    v = v * 10 + (ch - '0');
                }
                return v;
            };
            const int year = parse_digits(0, 4);
            const int month = parse_digits(5, 2);
            const int day = parse_digits(8, 2);
            const int hour = parse_digits(11, 2);
            const int minute = parse_digits(14, 2);
            const int second = parse_digits(17, 2);
            if (year < 1970 || month < 1 || month > 12 || day < 1 || day > 31 ||
                hour < 0 || hour > 23 || minute < 0 || minute > 59 || second < 0 || second > 60)
                return std::nullopt;
            if (text[4] != '-' || text[7] != '-' || (text[10] != 'T' && text[10] != ' ') ||
                text[13] != ':' || text[16] != ':')
                return std::nullopt;

            size_t pos = 19;
            double frac = 0.0;
            if (pos < text.size() && text[pos] == '.') {
                ++pos;
                double scale = 0.1;
                while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
                    frac += (text[pos] - '0') * scale;
                    scale *= 0.1;
                    ++pos;
                }
            }
            int tz_offset_sec = 0;
            if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) {
                const int sign = text[pos] == '+' ? 1 : -1;
                ++pos;
                const int tzh = parse_digits(pos, 2);
                int tzm = 0;
                if (pos + 2 < text.size() && text[pos + 2] == ':')
                    tzm = parse_digits(pos + 3, 2);
                else if (pos + 4 <= text.size())
                    tzm = parse_digits(pos + 2, 2);
                if (tzh >= 0 && tzh <= 23 && tzm >= 0 && tzm <= 59)
                    tz_offset_sec = sign * (tzh * 3600 + tzm * 60);
            }

            // Howard Hinnant's civil-from-days inverse (UTC epoch days since 1970-01-01).
            int y = year - (month <= 2 ? 1 : 0);
            const int era = (y >= 0 ? y : y - 399) / 400;
            const unsigned yoe = static_cast<unsigned>(y - era * 400);
            const unsigned doy = (153u * static_cast<unsigned>(month + (month > 2 ? -3 : 9)) + 2u) / 5u +
                                 static_cast<unsigned>(day) - 1u;
            const unsigned doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
            const int64_t days = static_cast<int64_t>(era) * 146097LL + static_cast<int64_t>(doe) - 719468LL;
            const double epoch = static_cast<double>(days) * 86400.0 +
                                 static_cast<double>(hour * 3600 + minute * 60 + second - tz_offset_sec) + frac;
            return (std::isfinite(epoch) && epoch > 0.0) ? std::optional<double>(epoch) : std::nullopt;
        }

        std::optional<double> extractContainerCreationEpoch(const AVFormatContext* raw) {
            if (!raw)
                return std::nullopt;
            if (raw->metadata) {
                if (const AVDictionaryEntry* e = av_dict_get(raw->metadata, "creation_time", nullptr, 0);
                    e && e->value && e->value[0] != '\0') {
                    if (const auto parsed = parseIso8601EpochSeconds(e->value))
                        return parsed;
                }
            }
            for (unsigned i = 0; i < raw->nb_streams; ++i) {
                const auto* st = raw->streams[i];
                if (!st || !st->metadata || !st->codecpar || st->codecpar->codec_type != AVMEDIA_TYPE_VIDEO)
                    continue;
                if (const AVDictionaryEntry* e = av_dict_get(st->metadata, "creation_time", nullptr, 0);
                    e && e->value && e->value[0] != '\0') {
                    if (const auto parsed = parseIso8601EpochSeconds(e->value))
                        return parsed;
                }
            }
            return std::nullopt;
        }

        void populateAutoPinholeCalibration(RecordingMetadata& result) {
            auto& report = result.report;
            if (!report.contains("video_tracks") || report["video_tracks"].size() != 1)
                return;
            const auto& track = report["video_tracks"][0];
            const int w = track.at("width").get<int>();
            const int h = track.at("height").get<int>();
            if (w <= 0 || h <= 0)
                return;
            if (track.value("display_rotation", 0) == 0) {
                if (w % 2 == 0 && w / 2 == h)
                    report["packed_fisheye_candidate"] = "side_by_side";
                else if (h % 2 == 0 && h / 2 == w)
                    report["packed_fisheye_candidate"] = "top_bottom";
            }
            Calibration est;
            est.model = Calibration::Model::Pinhole;
            est.width = w;
            est.height = h;
            const double focal = 0.60 * std::hypot(double(w), double(h));
            est.fx = focal;
            est.fy = focal;
            est.cx = 0.5 * double(w);
            est.cy = 0.5 * double(h);
            est.source = "Automatic pinhole estimate (provide calibration JSON for exact intrinsics)";
            est.centered_principal_point = true;
            result.tracking_calibration = est;
            report["tracking_calibration_ready"] = true;
            report["status"] = est.source;
        }

        void annotateClipHealthReport(RecordingMetadata& result) {
            auto& report = result.report;
            int eis_status = -1;
            bool has_attitude = false;
            bool has_gps = report.value("has_gps", false);

            if (report.contains("metadata_streams") && report["metadata_streams"].is_array()) {
                for (const auto& ms : report["metadata_streams"]) {
                    if (!ms.is_object())
                        continue;
                    if (ms.contains("eis_status") && ms["eis_status"].is_number_integer()) {
                        const int st = ms["eis_status"].get<int>();
                        eis_status = (eis_status < 0) ? st : std::max(eis_status, st);
                    }
                    if (ms.value("has_attitude", false))
                        has_attitude = true;
                }
            }
            if (report.contains("stabilization_off") && report["stabilization_off"].is_boolean()) {
                if (eis_status < 0)
                    eis_status = report["stabilization_off"].get<bool>() ? 0 : 1;
            }
            if (report.value("has_gyroscope", false))
                has_attitude = true;
            if (result.insta360) {
                if (result.insta360->has_imu_record || !result.insta360->imu.samples.empty())
                    has_attitude = true;
                if (result.insta360->gps.usable_fix_present)
                    has_gps = true;
                if (!report.contains("creation_epoch_s") && result.insta360->maker &&
                    result.insta360->maker->creation_time_raw && *result.insta360->maker->creation_time_raw > 0) {
                    report["creation_epoch_s"] = static_cast<double>(*result.insta360->maker->creation_time_raw);
                }
            }
            for (const auto& om : result.dji_osmo) {
                if (om.has_camera_attitude)
                    has_attitude = true;
            }
            if (result.dji_osmo_telemetry) {
                if (result.dji_osmo_telemetry->usableImu())
                    has_attitude = true;
                if (result.dji_osmo_telemetry->usableGps())
                    has_gps = true;
            }

            std::string calib_kind = "unknown";
            const size_t track_count =
                (report.contains("video_tracks") && report["video_tracks"].is_array())
                    ? report["video_tracks"].size()
                    : 0;
            const bool has_embedded_dual_cal =
                result.tracking_calibration.has_value() ||
                report.value("has_per_lens_calibration", false) ||
                report.value("calibration_profiles", size_t(0)) > 0 ||
                result.packed_fisheye.has_value();
            if (track_count == 2 && has_embedded_dual_cal) {
                calib_kind = "dual_fisheye";
            } else if (result.tracking_calibration) {
                const auto& cal = *result.tracking_calibration;
                const bool is_auto = cal.source.find("Automatic pinhole") != std::string::npos;
                if (is_auto)
                    calib_kind = "auto_pinhole";
                else if (cal.model == Calibration::Model::Fisheye)
                    calib_kind = "embedded_fisheye";
                else
                    calib_kind = "embedded_pinhole";
            } else if (report.value("calibration_profiles", size_t(0)) > 0) {
                calib_kind = "embedded_fisheye";
            }

            report["eis_status"] = eis_status;
            report["has_attitude"] = has_attitude;
            report["has_gps"] = has_gps;
            report["tracking_calibration_kind"] = calib_kind;
        }

        bool compatibleInsvTracks(const nlohmann::json& primary, const nlohmann::json& secondary, bool check_duration = true) {
            const auto rate = primary.at("average_frame_rate").get<std::array<int, 2>>();
            const double primary_duration = primary.at("duration_seconds").get<double>();
            const double secondary_duration = secondary.at("duration_seconds").get<double>();
            // Split files may omit both start timestamps, but never just one.
            const bool has_primary_pts = primary.contains("start_pts");
            const bool has_secondary_pts = secondary.contains("start_pts");
            const int64_t primary_start_pts = primary.value("start_pts", int64_t{0});
            const int64_t secondary_start_pts = secondary.value("start_pts", int64_t{0});
            return rate[0] > 0 && rate[1] > 0 &&
                   primary.at("average_frame_rate") == secondary.at("average_frame_rate") &&
                   primary.at("time_base") == secondary.at("time_base") &&
                   has_primary_pts == has_secondary_pts &&
                   (!has_primary_pts || primary_start_pts == secondary_start_pts) &&
                   primary.at("width") == secondary.at("width") &&
                   primary.at("height") == secondary.at("height") &&
                   primary.value("display_rotation", 0) == secondary.value("display_rotation", 0) &&
                   primary_duration > 0 && secondary_duration > 0 &&
                   (!check_duration || std::abs(primary_duration - secondary_duration) <= 2.0 * rate[1] / rate[0]);
        }

        // Some dual-track INSV recordings end one or two samples apart. Only shorten
        // the timeline when both track clocks and declared sample counts agree.
        void alignInsvTail(nlohmann::json& report, const AVFormatContext& container) {
            auto& tracks = report.at("video_tracks");
            auto& first = tracks[0];
            auto& second = tracks[1];
            const auto& a = *container.streams[first.at("stream_index").get<unsigned>()];
            const auto& b = *container.streams[second.at("stream_index").get<unsigned>()];
            if (a.nb_frames <= 0 || b.nb_frames <= 0 || a.nb_frames == b.nb_frames ||
                std::abs(a.nb_frames - b.nb_frames) > 2 || a.start_time == AV_NOPTS_VALUE || b.start_time == AV_NOPTS_VALUE ||
                a.duration <= 0 || b.duration <= 0 || !compatibleInsvTracks(first, second, false))
                return;
            for (const auto* stream : {&a, &b}) {
                if (av_rescale_q(stream->nb_frames, av_inv_q(stream->avg_frame_rate), stream->time_base) != stream->duration)
                    return;
            }
            if (a.duration == b.duration)
                return;
            const double end = std::min(a.duration, b.duration) * av_q2d(a.time_base);
            first["duration_seconds"] = end;
            second["duration_seconds"] = end;
            report["insv_common_end_time"] = end;
        }
    } // namespace

    static RecordingMetadata readRecordingMetadataImpl(const std::filesystem::path& requested_video,
                                                       const CameraVendor vendor, const std::stop_token stop,
                                                       const bool assume_equirectangular,
                                                       const bool probe_companion = false) {
        using nlohmann::json;
        cameraVendorName(vendor); // Validate before any media reads.
        std::filesystem::path video = requested_video;
        std::error_code resolve_ec;
        if (lfs::core::native_fs::is_directory(video, resolve_ec)) {
            if (const auto resolved = lfs::core::resolve_slam_capture_path(video); resolved && *resolved != video)
                video = *resolved;
        }
        if (isLidarRigCapture(video))
            return readLidarRigMetadata(video, vendor, stop);
        if (isViMcapCapture(video))
            return readViMcapMetadata(video, vendor, stop);
        std::error_code dir_ec;
        if (lfs::core::native_fs::is_directory(video, dir_ec)) {
            if (stop.stop_requested())
                throw std::runtime_error("Camera metadata inspection cancelled");
            const auto multi_videos = lfs::core::discover_slam_video_files(video);
            if (multi_videos.size() == 1)
                return readRecordingMetadata(multi_videos.front(), vendor, stop);
            if (multi_videos.size() >= 2) {
                auto result = readMultiVideoMetadata(multi_videos, vendor, stop);
                if (result.report.value("video_count", size_t(0)) >= 2)
                    result.source = video;
                result.report["source_directory"] = core::path_to_utf8(video);
                return result;
            }
            const auto seq = discoverImageSequence(video);
            RecordingMetadata result;
            result.source = video;
            auto& report = result.report;
            constexpr double kDefaultSeqFps = 30.0;
            const double duration = double(seq.frame_count) / kDefaultSeqFps;
            report = {{"requested_vendor", cameraVendorName(vendor)},
                      {"vendor", "image_sequence"},
                      {"product", ""},
                      {"input_kind", seq.isDual() ? "dual_image_sequence" : "image_sequence"},
                      {"frame_count", seq.frame_count},
                      {"has_masks", seq.hasMasks()},
                      {"video_tracks", json::array()},
                      {"auxiliary_video_tracks", json::array()},
                      {"calibration_profiles", 0},
                      {"tracking_calibration_ready", false},
                      {"self_calibration_supported", false},
                      {"rig_extrinsics_validated", false},
                      {"status", ""}};
            for (size_t i = 0; i < seq.tracks.size(); ++i) {
                const auto& t = seq.tracks[i];
                report["video_tracks"].push_back({{"stream_index", int(i)},
                                                  {"name", t.name},
                                                  {"width", t.width},
                                                  {"height", t.height},
                                                  {"frame_count", t.image_paths.size()},
                                                  {"has_masks", t.has_masks},
                                                  {"time_base", {1, 1000000000}},
                                                  {"average_frame_rate", {30, 1}},
                                                  {"duration_seconds", duration}});
            }
            if (seq.isDual()) {
                const auto dir_sidecar = video / "rig.json";
                const auto sibling_sidecar = recordingRigSidecar(video);
                if (lfs::core::native_fs::is_regular_file(dir_sidecar, dir_ec))
                    report["rig_calibration_path"] = core::path_to_utf8(dir_sidecar);
                else if (lfs::core::native_fs::is_regular_file(sibling_sidecar, dir_ec))
                    report["rig_calibration_path"] = core::path_to_utf8(sibling_sidecar);
                report["self_calibration_supported"] = true;
                report["tracking_calibration_ready"] = true;
                report["status"] = "Synchronized dual-camera image sequence ready (automatic rig self-calibration enabled).";
            } else {
                const auto& t = seq.tracks[0];
                Calibration est;
                est.model = Calibration::Model::Pinhole;
                est.width = t.width;
                est.height = t.height;
                const double focal = 0.60 * std::hypot(double(t.width), double(t.height));
                est.fx = focal;
                est.fy = focal;
                est.cx = 0.5 * double(t.width);
                est.cy = 0.5 * double(t.height);
                est.source = "Automatic pinhole estimate for image sequence (provide calibration JSON for exact intrinsics)";
                est.centered_principal_point = true;
                result.tracking_calibration = est;
                report["tracking_calibration_ready"] = true;
                report["status"] = est.source;
            }
            appendRecordingLensReport(result);
            return result;
        }
        if (!lfs::core::native_fs::is_regular_file(video))
            throw std::invalid_argument("Choose an existing video file or image-sequence directory");
        ReadBudget budget{stop};
        if (budget.interrupted())
            throw std::runtime_error("Camera metadata inspection cancelled");
        io::video::install_ffmpeg_log_callback();
        AVFormatContext* raw = avformat_alloc_context();
        if (!raw)
            throw std::bad_alloc();
        raw->interrupt_callback = {[](void* opaque) { return int(static_cast<ReadBudget*>(opaque)->interrupted()); }, &budget};
        const int open_err = avformat_open_input(&raw, core::path_to_utf8(video).c_str(), nullptr, nullptr);
        if (open_err < 0) {
            avformat_free_context(raw);
            char err_buf[AV_ERROR_MAX_STRING_SIZE] = {};
            av_strerror(open_err, err_buf, sizeof(err_buf));
            throw std::runtime_error(std::string("Cannot open video container (") + err_buf +
                                     "): file may be corrupt, truncated, or unsupported");
        }
        const auto close = [](AVFormatContext* context) { avformat_close_input(&context); };
        std::unique_ptr<AVFormatContext, decltype(close)> context(raw, close);
        {
            bool needs_color_probe = false;
            for (unsigned i = 0; i < raw->nb_streams; ++i) {
                const auto* stream = raw->streams[i];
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
        const std::string log_profile = io::video::detectLogProfile(raw, video);
        RecordingMetadata result;
        result.source = video;
        auto& report = result.report;
        report = {{"requested_vendor", cameraVendorName(vendor)}, {"vendor", "unknown"}, {"product", ""}, {"video_tracks", json::array()}, {"auxiliary_video_tracks", json::array()}, {"calibration_profiles", 0}, {"tracking_calibration_ready", false}, {"rig_extrinsics_validated", false}, {"status", "No supported embedded calibration found. Choose a calibration JSON."}};
        if (const auto creation_epoch = extractContainerCreationEpoch(raw))
            report["creation_epoch_s"] = *creation_epoch;
        std::set<int> dji_tracks;
        bool has_gpmd_track = false;
        std::string spherical_projection;
        bool spherical_stereo = false;
        bool spherical_cropped = false;
        for (unsigned i = 0; i < raw->nb_streams; ++i) {
            const auto* stream = raw->streams[i];
            if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
                const bool camera_image = stream->codecpar->width > 0 && stream->codecpar->height > 0 &&
                                          !(stream->disposition & AV_DISPOSITION_ATTACHED_PIC);
                if (camera_image && spherical_projection.empty()) {
                    const auto* stereo = av_packet_side_data_get(
                        stream->codecpar->coded_side_data, stream->codecpar->nb_coded_side_data,
                        AV_PKT_DATA_STEREO3D);
                    spherical_stereo = stereo && stereo->size >= sizeof(AVStereo3D) &&
                                       reinterpret_cast<const AVStereo3D*>(stereo->data)->type != AV_STEREO3D_2D;
                    const AVPacketSideData* sd = av_packet_side_data_get(
                        stream->codecpar->coded_side_data, stream->codecpar->nb_coded_side_data,
                        AV_PKT_DATA_SPHERICAL);
                    if (sd && sd->size >= sizeof(AVSphericalMapping)) {
                        const auto* sm = reinterpret_cast<const AVSphericalMapping*>(sd->data);
                        if (sm->projection == AV_SPHERICAL_EQUIRECTANGULAR) {
                            spherical_projection = "equirectangular";
                            spherical_cropped = sm->bound_left || sm->bound_top || sm->bound_right || sm->bound_bottom;
                        } else if (sm->projection == AV_SPHERICAL_EQUIRECTANGULAR_TILE) {
                            spherical_projection = "equirectangular_tile";
                        } else if (sm->projection == AV_SPHERICAL_CUBEMAP) {
                            spherical_projection = "cubemap";
                        }
                    }
                }
                const double duration = stream->duration != AV_NOPTS_VALUE
                                            ? stream->duration * av_q2d(stream->time_base)
                                        : raw->duration != AV_NOPTS_VALUE ? double(raw->duration) / AV_TIME_BASE
                                                                          : 0.0;
                io::video::VideoMetadata color;
                io::video::readVideoHdrMetadata(stream->codecpar, color);
                const bool color_known = color.is_hdr || stream->codecpar->color_trc != AVCOL_TRC_UNSPECIFIED;
                // Record UNKNOWN for untagged camera tracks so mixed containers never look uniform
                // and downstream decoders can still probe them independently.
                if (camera_image) {
                    result.stream_hdr_formats[io::video::VideoColorStreamKey::make(video, int(i))] = {
                        color_known ? color.hdr_format : io::HdrFormat::UNKNOWN, log_profile};
                }
                report[camera_image ? "video_tracks" : "auxiliary_video_tracks"].push_back({{"stream_index", i}, {"hdr", color.is_hdr}, {"hdr_to_sdr_supported", io::isHdrTonemapSupported(color.hdr_format)}, {"hdr_type", io::hdrFormatLabel(color.hdr_format)}, {"color_known", color_known}, {"log_profile", camera_image ? log_profile : std::string{}}, {"width", stream->codecpar->width}, {"height", stream->codecpar->height}, {"time_base", {stream->time_base.num, stream->time_base.den}}, {"average_frame_rate", {stream->avg_frame_rate.num, stream->avg_frame_rate.den}}, {"variable_frame_rate_hint", stream->nb_frames <= 0 || (stream->avg_frame_rate.num > 0 && stream->r_frame_rate.num > 0 && av_cmp_q(stream->avg_frame_rate, stream->r_frame_rate) != 0)}, {"duration_seconds", std::isfinite(duration) && duration > 0 ? duration : 0.0}});
                if (camera_image && stream->start_time != AV_NOPTS_VALUE)
                    report["video_tracks"].back()["start_pts"] = stream->start_time;
                if (const int rotation = io::video::streamDisplayRotation(*stream); rotation != 0)
                    report[camera_image ? "video_tracks" : "auxiliary_video_tracks"].back()["display_rotation"] = rotation;
            }
            if (stream->codecpar->codec_tag == MKTAG('d', 'j', 'm', 'd'))
                dji_tracks.insert(int(i));
            if (stream->codecpar->codec_tag == MKTAG('g', 'p', 'm', 'd'))
                has_gpmd_track = true;
        }
        auto extension = video.extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        // Stitched exports can retain camera metadata from the original recording.
        // Confirm (or explicitly select) the output projection before vendor decoding.
        if (vendor == CameraVendor::Auto && extension != ".insv" && extension != ".osv" &&
            report["video_tracks"].size() == 1 && (!spherical_projection.empty() || assume_equirectangular)) {
            const auto& track = report["video_tracks"][0];
            const int width = track.at("width").get<int>();
            const int height = track.at("height").get<int>();
            const bool compatible = width > 0 && height > 0 && width % 2 == 0 && width / 2 == height &&
                                    track.value("display_rotation", 0) == 0;
            const bool tagged = !spherical_projection.empty();
            const bool tracking = compatible && !spherical_stereo && !spherical_cropped &&
                                  (!tagged || spherical_projection == "equirectangular");
            if (assume_equirectangular && !tracking)
                throw std::invalid_argument(LOC("capture.err_panorama_source"));
            report["spherical_projection"] = tagged ? spherical_projection : "equirectangular";
            report["equirectangular_tracking"] = tracking;
            report["tracking_calibration_ready"] = tracking;
            if (!tagged)
                report["assume_equirectangular"] = true;
            if (tracking)
                report["status"] = LOC("status.ready");
            else
                report["status"] = "Stitched spherical video (" + spherical_projection +
                                   ") is not supported for pinhole tracking. Use raw dual-fisheye recordings (.insv / .osv) or perspective video.";
            appendRecordingLensReport(result);
            return result;
        }
        if (assume_equirectangular)
            throw std::invalid_argument(LOC("capture.err_panorama_source"));
        if (probe_companion)
            return result;
        const bool insta = has_insta_trailer(video);
        if (insta && !dji_tracks.empty())
            throw std::runtime_error("Recording contains conflicting DJI and Insta360 metadata");
        if (vendor == CameraVendor::Insta360 || (vendor == CameraVendor::Auto && (insta || extension == ".insv"))) {
            if (!dji_tracks.empty())
                throw std::runtime_error("DJI metadata found. Select DJI or Auto.");
            result.insta360 = std::make_shared<const InsvMetadata>(readInsvMetadata(video, {.stop = stop}));
            result.detected_vendor = CameraVendor::Insta360;
            report["vendor"] = "insta360";
            report["metadata"] = insvMetadataToJson(*result.insta360);
            if (result.insta360->maker) {
                report["product"] = result.insta360->maker->camera_type;
                report["calibration_profiles"] = result.insta360->maker->calibration_profiles.size();
                if (extension == ".insv" && report["video_tracks"].size() == 2)
                    alignInsvTail(report, *raw);
                if (extension == ".insv" && isSupportedSplitInsv(*result.insta360) &&
                    report["video_tracks"].size() == 1) {
                    const auto& companion_path = result.split_insv_companion = potentialSplitInsvCompanionPath(video);
                    std::error_code companion_ec;
                    if (!companion_path.empty() && core::native_fs::is_regular_file(companion_path, companion_ec)) {
                        auto companion = readRecordingMetadataImpl(companion_path, CameraVendor::Auto, stop, false, true);
                        const auto& tracks = companion.report.at("video_tracks");
                        if (tracks.size() != 1)
                            throw std::invalid_argument(LOC("capture.err_split_insv_mismatch"));
                        auto& primary = report["video_tracks"].front();
                        auto secondary = tracks.front();
                        if (!compatibleInsvTracks(primary, secondary))
                            throw std::invalid_argument(LOC("capture.err_split_insv_mismatch"));
                        const auto shared_duration = std::min(primary.at("duration_seconds").get<double>(), secondary.at("duration_seconds").get<double>());
                        primary["duration_seconds"] = shared_duration;
                        secondary["duration_seconds"] = shared_duration;
                        primary["source_path"] = core::path_to_utf8(video);
                        secondary["source_path"] = core::path_to_utf8(companion_path);
                        // The synchronized INSV pair shares an identical media start timestamp.
                        primary["source_to_rig_offset_ns"] = 0;
                        secondary["source_to_rig_offset_ns"] = 0;
                        report["video_tracks"].push_back(std::move(secondary));
                        for (const auto& [key, fmt] : companion.stream_hdr_formats)
                            result.stream_hdr_formats[key] = fmt;
                    }
                }
            }
            report["status"] = "Insta360 lens profiles and sensor metadata loaded. Inter-lens calibration still needs validation before shared-rig tracking.";
            if (extension != ".insv" && report["video_tracks"].size() == 1) {
                populateAutoPinholeCalibration(result);
            }
            annotateClipHealthReport(result);
            appendRecordingLensReport(result);
            return result;
        }
        if (vendor == CameraVendor::DJI && insta)
            throw std::runtime_error("Insta360 metadata found. Select Insta360 or Auto.");
        if (dji_tracks.empty()) {
            if (vendor == CameraVendor::DJI || extension == ".osv")
                throw std::runtime_error("No embedded DJI metadata found. Use the original recording or choose a calibration JSON with Auto selected.");
            if (has_gpmd_track) {
                if (auto gpmf = readGpmfMetadata(video, stop)) {
                    report["telemetry_format"] = "gpmf";
                    report["has_gyroscope"] = gpmf->usableGyro();
                    report["has_accelerometer"] = gpmf->accelerometer.size() >= 20;
                    report["has_gravity"] = !gpmf->gravity.empty() || gpmf->accelerometer.size() >= 20;
                    report["has_gps"] = gpmf->gps.size() >= 2;
                    report["stabilization_off"] = gpmf->stabilization_off;
                    if (report["product"].get<std::string>().empty() && !gpmf->device_name.empty())
                        report["product"] = gpmf->device_name;
                    result.gpmf = std::make_shared<const GpmfMetadata>(std::move(*gpmf));
                }
            }
            if (!result.gpmf || !result.gpmf->usableGyro()) {
                int disp_rot = 0;
                int track_w = 0;
                int track_h = 0;
                double track_fps = 0.0;
                double track_dur = 0.0;
                if (!report["video_tracks"].empty()) {
                    const auto& t0 = report["video_tracks"][0];
                    disp_rot = t0.value("display_rotation", 0);
                    track_w = t0.value("width", 0);
                    track_h = t0.value("height", 0);
                    track_dur = t0.value("duration_seconds", 0.0);
                    if (t0.contains("average_frame_rate") && t0["average_frame_rate"].is_array() &&
                        t0["average_frame_rate"].size() == 2) {
                        const double num = t0["average_frame_rate"][0].get<double>();
                        const double den = t0["average_frame_rate"][1].get<double>();
                        if (num > 0.0 && den > 0.0)
                            track_fps = num / den;
                    }
                }
                if (auto comp = readCompanionTelemetry(video, disp_rot, track_w, track_h, track_fps, track_dur, stop)) {
                    report["telemetry_format"] = comp->format;
                    report["has_gyroscope"] = comp->gpmf.usableGyro();
                    report["has_accelerometer"] = comp->gpmf.accelerometer.size() >= 20;
                    report["has_gravity"] = !comp->gpmf.gravity.empty() || comp->gpmf.accelerometer.size() >= 20;
                    report["has_gps"] = comp->gpmf.gps.size() >= 2;
                    report["stabilization_off"] = comp->gpmf.stabilization_off;
                    nlohmann::json comp_paths = nlohmann::json::array();
                    for (const auto& sp : comp->source_paths)
                        comp_paths.push_back(core::path_to_utf8(sp));
                    report["companion_telemetry_paths"] = std::move(comp_paths);
                    result.gpmf = std::make_shared<const GpmfMetadata>(std::move(comp->gpmf));
                }
            }
            if (!result.gpmf || result.gpmf->gps.size() < 2) {
                if (auto srt = readSrtMetadata(video, stop)) {
                    if (!report.contains("telemetry_format"))
                        report["telemetry_format"] = "srt";
                    report["has_gps"] = true;
                    report["srt_format"] = srt->format;
                    report["srt_gps_samples"] = srt->gps.size();
                    if (!srt->source_path.empty())
                        report["srt_path"] = core::path_to_utf8(srt->source_path);
                    result.srt = std::make_shared<const SrtMetadata>(std::move(*srt));
                }
            }
            readDjiFlightTrack(*raw, result, budget);
            populateAutoPinholeCalibration(result);
            annotateClipHealthReport(result);
            appendRecordingLensReport(result);
            return result;
        }
        result.detected_vendor = CameraVendor::DJI;
        report["vendor"] = "dji";
        report["metadata_streams"] = json::array();
        const auto free_packet = [](AVPacket* packet) { av_packet_free(&packet); };
        std::unique_ptr<AVPacket, decltype(free_packet)> packet(av_packet_alloc(), free_packet);
        if (!packet)
            throw std::bad_alloc();
        std::set<int> inspected;
        uint64_t scanned_bytes = 0;
        for (unsigned count = 0; count < 4096 && scanned_bytes <= 64ull * 1024 * 1024; ++count) {
            if (budget.interrupted())
                throw std::runtime_error("Camera metadata inspection cancelled or exceeded its read budget");
            if (av_read_frame(raw, packet.get()) < 0)
                break;
            if (packet->size < 0)
                throw std::runtime_error("Invalid recording packet size");
            scanned_bytes += uint64_t(packet->size);
            const int stream = packet->stream_index;
            if (dji_tracks.contains(stream) && !inspected.contains(stream)) {
                if (packet->size > 16 * 1024 * 1024)
                    throw std::runtime_error("DJI metadata packet is too large");
                const std::string_view bytes(reinterpret_cast<const char*>(packet->data), size_t(packet->size));
                const auto header = dji::field(dji::field(bytes, 1).bytes, 1).bytes;
                const auto schema = dji::field(header, 1).bytes;
                if (!schema.empty()) {
                    if (dji::field(header, 7).integer || dji::field(header, 8).integer)
                        throw std::runtime_error("Encrypted or compressed DJI metadata is unsupported");
                    const std::string product(dji::field(header, 10).bytes);
                    if (schema == "dvtm_AVATA360.proto" && !result.dji_identity) {
                        const auto serial = dji::field(header, 5).bytes;
                        const auto timestamp = dji::field(header, 9);
                        if (!serial.empty() && timestamp.number)
                            result.dji_identity = DjiRecordingIdentity{std::string(serial), timestamp.integer};
                    }
                    if (!report["product"].get<std::string>().empty() && report["product"] != product)
                        throw std::runtime_error("DJI metadata streams disagree about camera product");
                    report["product"] = product;
                    if (osmo::is_supported_schema(schema)) {
                        result.dji_osmo.push_back(osmo::parse(bytes, stream));
                        report["metadata_streams"].push_back(json::parse(osmo::calibration_json(result.dji_osmo.back())));
                        report["calibration_profiles"] = report["calibration_profiles"].get<size_t>() + result.dji_osmo.back().dewarp_profiles.size();
                        report["status"] = "DJI Osmo 360 lens profiles and module rotations loaded. Lens projection, track assignment and baseline still need validation before shared-rig tracking.";
                    } else {
                        const auto clip_bytes = dji::field(bytes, 1).bytes;
                        const auto eis_field = dji::field(clip_bytes, 9);
                        const bool eis_known = eis_field.number != 0;
                        const uint64_t eis_status = eis_known ? dji::field(eis_field.bytes, 1).integer : 0;
                        const auto frame_bytes = dji::field(bytes, 3).bytes;
                        const auto cam_bytes = dji::field(frame_bytes, 2).bytes;
                        const bool has_attitude =
                            !dji::field(cam_bytes, 9).bytes.empty() ||
                            !dji::field(dji::field(frame_bytes, 3).bytes, 2).bytes.empty() ||
                            !dji::field(dji::field(frame_bytes, 4).bytes, 4).bytes.empty();
                        const bool has_accelerometer = !dji::field(cam_bytes, 10).bytes.empty();
                        const auto zoom_bytes = dji::field(dji::field(cam_bytes, 5).bytes, 1).bytes;
                        const bool has_digital_zoom = zoom_bytes.size() == 4;
                        const double raw_zoom = has_digital_zoom ? double(dji::readFloat(zoom_bytes)) : 1.0;
                        const double digital_zoom =
                            (std::isfinite(raw_zoom) && raw_zoom >= 0.5 && raw_zoom <= 8.0) ? raw_zoom : 1.0;
                        const bool is_action_cam =
                            (schema == "dvtm_ac203.proto" && product == "DJI OsmoAction4") ||
                            (schema == "dvtm_ac204.proto" && product == "DJI OsmoAction5 Pro");
                        nlohmann::json stream_info = {
                            {"stream_index", stream},
                            {"schema", schema},
                            {"product", product},
                            {"has_attitude", has_attitude},
                            {"has_accelerometer", has_accelerometer}};
                        if (eis_known)
                            stream_info["eis_status"] = eis_status;
                        if (has_digital_zoom)
                            stream_info["digital_zoom"] = digital_zoom;
                        report["metadata_streams"].push_back(std::move(stream_info));
                        try {
                            if (report["video_tracks"].size() != 1 || dji_tracks.size() != 1)
                                throw std::runtime_error("Multiple camera tracks require a validated rig calibration");
                            const auto& track = report["video_tracks"][0];
                            result.tracking_calibration = calibrationFromDjiPacket(bytes, track["width"], track["height"]);
                            const auto& c = *result.tracking_calibration;
                            report["calibration"] = {{"projection_model", "OPENCV_FISHEYE"}, {"width", c.width}, {"height", c.height}, {"fx", c.fx}, {"fy", c.fy}, {"cx", c.cx}, {"cy", c.cy}, {"distortion_coefficients_k1_k2_k3_k4", c.k}, {"centered_principal_point", c.centered_principal_point}};
                            report["calibration_profiles"] = 1;
                            report["tracking_calibration_ready"] = true;
                            report["status"] = "DJI embedded fisheye calibration ready. Principal point assumed at image center.";
                        } catch (const std::exception& error) {
                            LOG_DEBUG("DJI calibration packet unavailable: {}", error.what());
                            if (vendor == CameraVendor::Auto && report["video_tracks"].size() == 1) {
                                const auto& track = report["video_tracks"][0];
                                const int w = track.at("width").get<int>();
                                const int h = track.at("height").get<int>();
                                if (w > 0 && h > 0) {
                                    Calibration est;
                                    est.model = Calibration::Model::Pinhole;
                                    est.width = w;
                                    est.height = h;
                                    // Action cameras falling back to pinhole (either EIS active or
                                    // in-camera dewarp without an embedded fisheye polynomial)
                                    // crop/dewarp an ultra-wide sensor to a ~95-115 deg rectilinear
                                    // FOV scaled by digital zoom, rather than a generic 72 deg
                                    // smartphone/DSLR FOV (0.60 * diag).
                                    const double diag_factor =
                                        is_action_cam
                                            ? std::clamp(0.38 * digital_zoom, 0.30, 1.50)
                                            : 0.60;
                                    const double focal = diag_factor * std::hypot(double(w), double(h));
                                    est.fx = focal;
                                    est.fy = focal;
                                    est.cx = 0.5 * double(w);
                                    est.cy = 0.5 * double(h);
                                    if (eis_known && eis_status != 0 && has_attitude) {
                                        est.source = "Automatic pinhole estimate (DJI stabilization active; embedded attitude available for calibration)";
                                    } else {
                                        est.source = "Automatic pinhole estimate (provide calibration JSON for exact intrinsics)";
                                    }
                                    est.centered_principal_point = true;
                                    est.device_serial = dji::parseDeviceSerial(header);
                                    result.tracking_calibration = est;
                                    report["tracking_calibration_ready"] = true;
                                    report["status"] = est.source;
                                } else {
                                    report["status"] = error.what();
                                }
                            } else {
                                report["status"] = error.what();
                            }
                        }
                    }
                    inspected.insert(stream);
                }
            }
            av_packet_unref(packet.get());
            if (inspected == dji_tracks)
                break;
        }
        if (inspected != dji_tracks)
            throw std::runtime_error("DJI calibration headers were unavailable within the bounded metadata prefix");
        if (!result.dji_osmo.empty()) {
            int best_osmo_stream = -1;
            int best_score = -1;
            for (const auto& om : result.dji_osmo) {
                const int score = (om.has_camera_acc ? 4 : 0) +
                                  (om.has_camera_attitude ? 2 : 0) +
                                  (!om.dewarp_profiles.empty() ? 1 : 0);
                if (score > best_score && om.metadata_stream_index >= 0) {
                    best_score = score;
                    best_osmo_stream = om.metadata_stream_index;
                }
            }
            if (auto tel = osmo::read_telemetry(video, best_osmo_stream, stop)) {
                if (!tel->cam_imu_extrinsics.master_valid || !tel->cam_imu_extrinsics.slave_valid) {
                    for (const auto& om : result.dji_osmo) {
                        const auto extracted = osmo::extract_cam_imu_extrinsics(om.dewarp_profiles);
                        if (extracted.master_valid && !tel->cam_imu_extrinsics.master_valid) {
                            tel->cam_imu_extrinsics.master_valid = true;
                            tel->cam_imu_extrinsics.master_q = extracted.master_q;
                        }
                        if (extracted.slave_valid && !tel->cam_imu_extrinsics.slave_valid) {
                            tel->cam_imu_extrinsics.slave_valid = true;
                            tel->cam_imu_extrinsics.slave_q = extracted.slave_q;
                        }
                    }
                }
                if (tel->usableImu()) {
                    report["telemetry_format"] = tel->has_raw_imu ? "dji_osmo_imu" : "dji_osmo_attitude_imu";
                } else if (tel->usableExposure()) {
                    report["telemetry_format"] = "dji_osmo_exposure";
                }
                report["has_gyroscope"] = tel->usableImu();
                report["has_accelerometer"] = tel->usableImu();
                report["has_gravity"] = tel->usableImu();
                if (tel->usableGps())
                    report["has_gps"] = true;
                report["osmo_imu_samples"] = tel->imu.size();
                report["osmo_gps_samples"] = tel->gps.size();
                report["osmo_exposure_samples"] = tel->exposure.size();
                result.dji_osmo_telemetry = std::make_shared<const osmo::OsmoTelemetry>(std::move(*tel));
            }
        }
        const bool have_embedded_gps =
            (result.gpmf && result.gpmf->gps.size() >= 2) ||
            (result.dji_osmo_telemetry && result.dji_osmo_telemetry->usableGps());
        if (!have_embedded_gps) {
            if (auto srt = readSrtMetadata(video, stop)) {
                report["has_gps"] = true;
                report["srt_format"] = srt->format;
                report["srt_gps_samples"] = srt->gps.size();
                if (!srt->source_path.empty())
                    report["srt_path"] = core::path_to_utf8(srt->source_path);
                result.srt = std::make_shared<const SrtMetadata>(std::move(*srt));
            }
        }
        report["scanned_packet_bytes"] = scanned_bytes;
        annotateClipHealthReport(result);
        appendRecordingLensReport(result);
        return result;
    }

    std::filesystem::path potentialSplitInsvCompanionPath(const std::filesystem::path& primary) {
        return io::video::splitInsvPairedPath(primary, "_00_", "_10_");
    }

    std::vector<std::filesystem::path> resolveRecordingVideoPaths(const std::vector<std::filesystem::path>& paths,
                                                                  const CameraVendor vendor, const std::stop_token stop) {
        if (vendor != CameraVendor::Auto && vendor != CameraVendor::Insta360)
            return paths;
        auto split_tracks_compatible = [](const nlohmann::json& primary_tracks,
                                          const nlohmann::json& secondary_tracks) -> bool {
            if (!primary_tracks.is_array() || !secondary_tracks.is_array() ||
                primary_tracks.size() != 1 || secondary_tracks.size() != 1) {
                return false;
            }
            const auto& primary = primary_tracks.front();
            const auto& secondary = secondary_tracks.front();
            return compatibleInsvTracks(primary, secondary);
        };
        auto resolved = paths;
        bool changed = false;
        for (auto& path : resolved) {
            const auto primary = io::video::splitInsvPairedPath(path, "_10_", "_00_");
            std::error_code ec;
            if (primary.empty() || !core::native_fs::is_regular_file(path, ec) ||
                !has_insta_trailer(primary))
                continue;
            try {
                if (!isSupportedSplitInsv(readInsvMetadata(primary, {.stop = stop, .maker_only = true})))
                    continue;
                // Complete pair validation before rewriting/deduplicating any companion path.
                std::optional<RecordingMetadata> primary_probe;
                std::optional<RecordingMetadata> secondary_probe;
                try {
                    primary_probe = readRecordingMetadataImpl(primary, CameraVendor::Auto, stop, false, true);
                } catch (const std::exception& probe_err) {
                    if (stop.stop_requested())
                        throw;
                    LOG_DEBUG("Split INSV primary container probe skipped for '{}': {}",
                              core::path_to_utf8(primary), probe_err.what());
                }
                try {
                    secondary_probe = readRecordingMetadataImpl(path, CameraVendor::Auto, stop, false, true);
                } catch (const std::exception& probe_err) {
                    if (stop.stop_requested())
                        throw;
                    LOG_DEBUG("Split INSV companion container probe skipped for '{}': {}",
                              core::path_to_utf8(path), probe_err.what());
                }
                if (!primary_probe.has_value() || !secondary_probe.has_value()) {
                    // Fail closed when container metadata cannot be verified for both files:
                    // never rewrite or deduplicate an unverified companion path.
                    continue;
                }
                if (!split_tracks_compatible(primary_probe->report.at("video_tracks"),
                                             secondary_probe->report.at("video_tracks"))) {
                    continue;
                }
                path = primary;
                changed = true;
            } catch (const std::runtime_error& error) {
                if (stop.stop_requested())
                    throw;
                LOG_DEBUG("Cannot identify split INSV primary '{}': {}", core::path_to_utf8(primary), error.what());
            }
        }
        if (changed) {
            std::set<std::filesystem::path> seen;
            std::erase_if(resolved, [&](const auto& path) {
                std::error_code ec;
                const auto canonical = core::native_fs::weakly_canonical(path, ec);
                return !seen.insert(ec ? path.lexically_normal() : canonical).second;
            });
        }
        return resolved;
    }

    std::filesystem::path recordingTrackPath(const nlohmann::json& track, const std::filesystem::path& default_path) {
        const auto path = track.find("source_path");
        return path == track.end() ? default_path : core::utf8_to_path(path->get<std::string>());
    }

    std::array<size_t, 2> recordingRigTrackIndices(
        const RecordingMetadata& metadata, const std::array<int, 2>& stream_indices) {
        std::array<size_t, 2> indices{0, 1};
        // Packed and split recordings can share a stream number across both lenses.
        if (metadata.packed_fisheye || metadata.hasPairedSplitInsvTracks())
            return indices;
        const auto& tracks = metadata.report.at("video_tracks");
        for (size_t lens = 0; lens < indices.size(); ++lens) {
            const auto matched = std::find_if(tracks.begin(), tracks.end(), [&](const auto& track) {
                return track.at("stream_index") == stream_indices[lens];
            });
            if (matched != tracks.end())
                indices[lens] = static_cast<size_t>(std::distance(tracks.begin(), matched));
        }
        return indices;
    }

    void configureRecordingRigInputs(RigVideoOptions& options, const RecordingMetadata& metadata,
                                     const std::filesystem::path& default_path,
                                     const std::array<size_t, 2>& track_indices) {
        const auto& tracks = metadata.report.at("video_tracks");
        const bool is_osmo_rig = !metadata.dji_osmo.empty() && !metadata.packed_fisheye;
        for (size_t lens = 0; lens < options.cameras.size(); ++lens) {
            const auto& track = tracks.at(track_indices[lens]);
            auto& camera = options.cameras[lens];
            camera.path = recordingTrackPath(track, default_path);
            camera.video_stream_index = track.at("stream_index").get<int>();
            camera.metadata_format = is_osmo_rig ? RigMetadataFormat::Osmo360 : RigMetadataFormat::None;
            if (const auto offset = track.find("source_to_rig_offset_ns"); offset != track.end())
                camera.source_to_rig_offset_ns = offset->get<int64_t>();
        }
        // Use the same exclusive limit for calibration, tracking and mask readers.
        if (metadata.hasPairedSplitInsvTracks())
            options.common_end_time = tracks[0].at("duration_seconds").get<double>();
        else if (metadata.report.contains("insv_common_end_time"))
            options.common_end_time = metadata.report.at("insv_common_end_time").get<double>();
    }

    RecordingMetadata readRecordingMetadata(const std::filesystem::path& video, const CameraVendor vendor,
                                            const std::stop_token stop) {
        return readRecordingMetadata(video, vendor, stop, std::nullopt, false);
    }

    RecordingMetadata readRecordingMetadata(const std::filesystem::path& video, const CameraVendor vendor,
                                            const std::stop_token stop, const std::optional<PackedFisheyeSource> packed,
                                            const bool assume_equirectangular) {
        if (assume_equirectangular && (packed || vendor != CameraVendor::Auto || !core::native_fs::is_regular_file(video)))
            throw std::invalid_argument(LOC("capture.err_panorama_source"));
        const auto source = !packed && !assume_equirectangular
                                ? resolveRecordingVideoPaths({video}, vendor, stop).front()
                                : video;
        auto metadata = readRecordingMetadataImpl(source, vendor, stop, assume_equirectangular);
        if (!packed)
            return metadata;

        auto& report = metadata.report;
        auto& tracks = report.at("video_tracks");
        if (tracks.size() != 1 || vendor != CameraVendor::Auto ||
            metadata.detected_vendor != CameraVendor::Auto ||
            !report.value("spherical_projection", std::string{}).empty() ||
            report.value("input_kind", std::string{}) == "image_sequence")
            throw std::invalid_argument(LOC("capture.packed_bad_source"));

        auto lens_track = tracks.front();
        if (lens_track.value("display_rotation", 0) != 0 || !core::native_fs::is_regular_file(metadata.source))
            throw std::invalid_argument(LOC("capture.packed_bad_source"));
        const bool horizontal = packed->layout == PackedFisheyeLayout::SideBySide;
        const int width = lens_track.at("width").get<int>();
        const int height = lens_track.at("height").get<int>();
        if (width <= 0 || height <= 0)
            throw std::invalid_argument(LOC("capture.packed_bad_dimensions"));
        const auto lens_size = packedFisheyeLensSize(static_cast<size_t>(width), static_cast<size_t>(height), packed->layout);
        lens_track["width"] = lens_size;
        lens_track["height"] = lens_size;
        tracks = nlohmann::json::array({lens_track, lens_track});
        metadata.packed_fisheye = packed;
        report["packed_fisheye_layout"] = horizontal ? "side_by_side" : "top_bottom";
        report["reverse_packed_lenses"] = packed->reverse_lenses;
        metadata.tracking_calibration.reset();
        report["lenses"] = nlohmann::json::array();
        report["has_per_lens_calibration"] = false;
        report["self_calibration_supported"] = true;
        report["tracking_calibration_ready"] = true;
        report["status"] = LOC("capture.packed_calibrate_automatically");
        return metadata;
    }

    RecordingPreviewInfo recordingPreviewInfo(const RecordingMetadata& metadata) {
        RecordingPreviewInfo info;
        const auto tracks_it = metadata.report.find("video_tracks");
        if (tracks_it == metadata.report.end() || !tracks_it->is_array() || tracks_it->empty() ||
            !std::ranges::all_of(*tracks_it, [](const auto& track) { return track.is_object(); }))
            return info;
        const auto& tracks = *tracks_it;
        const auto all = [&](const auto predicate) { return std::ranges::all_of(tracks, predicate); };
        info.hdr_to_sdr_supported = std::ranges::any_of(tracks, [](const auto& track) {
            return track.value("hdr_to_sdr_supported", false);
        });
        const auto hdr = [](const auto& track) { return track.value("hdr", false); };
        if (std::ranges::any_of(tracks, hdr)) {
            info.color = "HDR";
            const auto type = tracks.front().value("hdr_type", std::string{});
            if (all([&](const auto& track) { return track.value("hdr_type", std::string{}) == type; }))
                info.hdr_type = type;
        } else {
            // The preview decoder uses the SDR path when it detects no HDR transfer.
            info.color = "SDR";
            info.assumed_sdr = !all([](const auto& track) { return track.value("color_known", false); });
        }
        const auto log_profile = tracks.front().value("log_profile", std::string{});
        if (all([&](const auto& track) { return track.value("log_profile", std::string{}) == log_profile; }))
            info.log_profile = log_profile;
        info.projection = metadata.report.value("spherical_projection", std::string{});
        if (tracks.size() == 2 && (metadata.detected_vendor != CameraVendor::Auto || metadata.packed_fisheye.has_value()) &&
            all([](const auto& track) {
                const auto width = track.find("width");
                const auto height = track.find("height");
                return width != track.end() && width->is_number_integer() && *width > 0 &&
                       height != track.end() && height->is_number_integer() && *width == *height;
            })) {
            info.projection = "dual_fisheye";
            info.calibration = recordingPreviewCalibration(metadata);
        }
        return info;
    }

    RecordingMetadata readMultiVideoMetadata(
        const std::vector<std::filesystem::path>& requested_videos, const CameraVendor vendor, const std::stop_token stop,
        const std::function<RecordingMetadata(const std::filesystem::path&)>& read_clip) {
        using nlohmann::json;
        cameraVendorName(vendor);
        const auto videos = read_clip ? requested_videos : resolveRecordingVideoPaths(requested_videos, vendor, stop);
        if (videos.empty())
            throw std::invalid_argument("Choose at least one video file");
        const auto read = [&](const std::filesystem::path& path) {
            return read_clip ? read_clip(path) : readRecordingMetadata(path, vendor, stop);
        };
        if (videos.size() == 1)
            return read(videos.front());

        std::vector<RecordingMetadata> per_clip;
        std::vector<std::filesystem::path> valid_paths;
        per_clip.reserve(videos.size());
        valid_paths.reserve(videos.size());
        size_t expected_tracks = 0;
        double total_duration = 0.0;
        bool all_ready = true;
        json clips_json = json::array();
        json video_paths_json = json::array();
        json skipped_clips_json = json::array();
        std::string first_skip_error;

        for (size_t i = 0; i < videos.size(); ++i) {
            if (stop.stop_requested())
                throw std::runtime_error("Camera metadata inspection cancelled");
            const std::string utf8_path = core::path_to_utf8(videos[i]);
            const std::string filename = core::path_to_utf8(videos[i].filename());
            RecordingMetadata clip;
            try {
                clip = read(videos[i]);
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const std::exception& error) {
                if (stop.stop_requested())
                    throw;
                LOG_WARN("Skipping unreadable video '{}' in multi-video capture: {}", filename, error.what());
                skipped_clips_json.push_back({{"path", utf8_path}, {"filename", filename}, {"reason", error.what()}});
                if (first_skip_error.empty())
                    first_skip_error = error.what();
                continue;
            }
            if (!clip.report.value("spherical_projection", std::string{}).empty())
                throw std::invalid_argument(LOC("capture.err_panorama_source"));
            const auto& tracks = clip.report.contains("video_tracks") && clip.report["video_tracks"].is_array()
                                     ? clip.report["video_tracks"]
                                     : json::array();
            const size_t track_count = tracks.size();
            if (track_count == 0) {
                const std::string reason = "Video has no camera video stream";
                LOG_WARN("Skipping video '{}' in multi-video capture: {}", filename, reason);
                skipped_clips_json.push_back({{"path", utf8_path}, {"filename", filename}, {"reason", reason}});
                if (first_skip_error.empty()) {
                    first_skip_error =
                        "Multi-video SLAM requires 1-track or 2-track camera videos (unsupported track count in '" +
                        filename + "')";
                }
                continue;
            }
            if (track_count != 1 && track_count != 2) {
                throw std::runtime_error(
                    "Multi-video SLAM requires 1-track or 2-track camera videos (unsupported track count in '" +
                    filename + "')");
            }
            if (expected_tracks == 0) {
                expected_tracks = track_count;
            } else if (track_count != expected_tracks) {
                throw std::runtime_error(
                    "Cannot mix single-camera videos and dual-fisheye rig recordings in one SLAM session");
            }

            const auto& t0 = tracks[0];
            const int width = t0.value("width", 0);
            const int height = t0.value("height", 0);
            double fps = 0.0;
            if (t0.contains("average_frame_rate") && t0["average_frame_rate"].is_array() &&
                t0["average_frame_rate"].size() == 2) {
                const double num = t0["average_frame_rate"][0].get<double>();
                const double den = t0["average_frame_rate"][1].get<double>();
                if (den > 0.0 && num > 0.0)
                    fps = num / den;
            }
            const double clip_duration = std::max(
                0.0, t0.value("duration_seconds", 0.0) > 0.0
                         ? t0.value("duration_seconds", 0.0)
                         : clip.report.value("duration_seconds", 0.0));
            const size_t clip_frame_count = t0.value("frame_count", size_t(0));
            json clip_streams = json::array();
            for (const auto& tr : tracks)
                clip_streams.push_back(tr.value("stream_index", -1));
            total_duration += clip_duration;
            all_ready = all_ready && clip.report.value("tracking_calibration_ready", false);

            const size_t valid_index = valid_paths.size();
            valid_paths.push_back(videos[i]);
            video_paths_json.push_back(utf8_path);
            clips_json.push_back({{"index", valid_index},
                                  {"path", utf8_path},
                                  {"filename", filename},
                                  {"width", width},
                                  {"height", height},
                                  {"fps", fps},
                                  {"duration_seconds", clip_duration},
                                  {"frame_count", clip_frame_count},
                                  {"stream_indices", std::move(clip_streams)},
                                  {"track_count", track_count},
                                  {"variable_frame_rate_hint", track_count == 1 && clip.report.at("video_tracks").front().value("variable_frame_rate_hint", false)},
                                  {"vendor", clip.report.value("vendor", std::string("unknown"))},
                                  {"product", clip.report.value("product", std::string())},
                                  {"creation_epoch_s", clip.report.value("creation_epoch_s", 0.0)},
                                  {"eis_status", clip.report.value("eis_status", -1)},
                                  {"has_attitude", clip.report.value("has_attitude", false)},
                                  {"has_gps", clip.report.value("has_gps", false)},
                                  {"tracking_calibration_kind",
                                   clip.report.value("tracking_calibration_kind", std::string("unknown"))}});
            per_clip.push_back(std::move(clip));
        }

        if (per_clip.empty()) {
            throw std::runtime_error(
                !first_skip_error.empty() ? first_skip_error : "No usable camera videos found in multi-video capture");
        }

        if (per_clip.size() == 1) {
            RecordingMetadata result = std::move(per_clip.front());
            result.clip_previews = {
                result.clip_previews.empty() ? recordingPreviewInfo(result) : result.clip_previews.front()};
            result.source = valid_paths.front();
            result.report["video_count"] = size_t(1);
            result.report["video_paths"] = std::move(video_paths_json);
            if (!skipped_clips_json.empty())
                result.report["skipped_clips"] = std::move(skipped_clips_json);
            return result;
        }

        std::vector<TakeGroupClipInput> group_inputs;
        group_inputs.reserve(clips_json.size());
        for (size_t ci = 0; ci < clips_json.size(); ++ci) {
            const auto& cj = clips_json[ci];
            group_inputs.push_back({
                cj.value("creation_epoch_s", 0.0),
                cj.value("duration_seconds", 0.0),
                cj.value("filename", std::string{}),
            });
        }
        std::vector<std::string> sources;
        sources.reserve(per_clip.size());
        const bool use_serials =
            !per_clip.empty() &&
            std::all_of(per_clip.begin(), per_clip.end(), [](const auto& clip) {
                return clip.tracking_calibration && !clip.tracking_calibration->device_serial.empty();
            });
        for (size_t i = 0; i < per_clip.size(); ++i) {
            const auto& cal = per_clip[i].tracking_calibration;
            sources.push_back(use_serials
                                  ? (cal ? cal->device_serial : std::string{})
                                  : core::path_to_utf8(valid_paths[i].parent_path()));
        }
        const auto shifts = takeClockShifts(group_inputs, sources);
        for (size_t i = 0; i < shifts.size(); ++i) {
            if (shifts[i] != 0.0) {
                group_inputs[i].start_epoch_s += shifts[i];
                clips_json[i]["take_clock_shift_s"] = shifts[i];
            }
        }
        const auto take_grouping = computeSimultaneousTakeGroups(group_inputs);
        json take_groups_json = json::array();
        if (take_grouping.has_simultaneous_groups) {
            for (size_t ci = 0; ci < clips_json.size(); ++ci) {
                const int gidx =
                    ci < take_grouping.clip_group_index.size() ? take_grouping.clip_group_index[ci] : -1;
                clips_json[ci]["take_group_index"] = gidx;
                if (gidx >= 0 && static_cast<size_t>(gidx) < take_grouping.groups.size())
                    clips_json[ci]["take_start_label"] = take_grouping.groups[static_cast<size_t>(gidx)].start_label;
                else
                    clips_json[ci]["take_start_label"] = "";
            }
            for (const auto& grp : take_grouping.groups) {
                take_groups_json.push_back({
                    {"group_index", grp.group_index},
                    {"start_epoch_s", grp.start_epoch_s},
                    {"end_epoch_s", grp.end_epoch_s},
                    {"start_label", grp.start_label},
                    {"clip_indices", grp.clip_indices},
                });
            }
        } else {
            for (size_t ci = 0; ci < clips_json.size(); ++ci) {
                clips_json[ci]["take_group_index"] = -1;
                clips_json[ci]["take_start_label"] = "";
            }
        }

        std::vector<RecordingPreviewInfo> clip_previews;
        clip_previews.reserve(per_clip.size());
        for (size_t i = 0; i < per_clip.size(); ++i) {
            auto& clip = per_clip[i];
            clip_previews.push_back(clip.clip_previews.empty() ? recordingPreviewInfo(clip) : clip.clip_previews.front());
            // Flight sample timestamps are relative to each clip's first video frame.
            if (auto it = clip.report.find("dji_flight_samples"); it != clip.report.end()) {
                clips_json[i]["dji_flight_samples"] = std::move(*it);
                clip.report.erase(it);
            }
        }
        RecordingMetadata result = std::move(per_clip.front());
        result.clip_previews = std::move(clip_previews);
        for (size_t i = 1; i < per_clip.size(); ++i) {
            if (per_clip[i].flight_tracks.empty())
                result.flight_tracks.clear();
            else if (!result.flight_tracks.empty())
                result.flight_tracks.push_back(std::move(per_clip[i].flight_tracks.front()));
            for (const auto& [key, fmt] : per_clip[i].stream_hdr_formats)
                result.stream_hdr_formats.insert_or_assign(key, fmt);
        }
        result.source = valid_paths.front();
        auto& report = result.report;
        report["input_kind"] = expected_tracks == 2 ? "multi_video_rig" : "multi_video";
        report["video_count"] = valid_paths.size();
        report["video_paths"] = std::move(video_paths_json);
        report["clips"] = std::move(clips_json);
        if (!take_groups_json.empty())
            report["take_groups"] = std::move(take_groups_json);
        if (!skipped_clips_json.empty())
            report["skipped_clips"] = std::move(skipped_clips_json);
        report["duration_seconds"] = total_duration;
        if (report.contains("video_tracks") && report["video_tracks"].is_array()) {
            for (auto& track : report["video_tracks"]) {
                if (track.is_object())
                    track["duration_seconds"] = total_duration;
            }
        }
        report["tracking_calibration_ready"] = all_ready;
        const std::string base_status = report.value("status", std::string());
        report["status"] = std::to_string(valid_paths.size()) + " videos (" +
                           (expected_tracks == 2 ? "dual-fisheye rig" : "camera") +
                           ") ready for unified SLAM" +
                           (base_status.empty() ? "" : ": " + base_status);
        return result;
    }

    namespace {
        std::vector<double> readPresentationFrameTimes(const std::filesystem::path& path,
                                                       const int video_stream,
                                                       std::stop_token stop, const bool panorama) {
            const auto fail = [panorama] {
                return std::runtime_error(panorama ? LOC("capture.err_panorama_timeline") : LOC("capture.err_video_timeline"));
            };
            auto* raw = avformat_alloc_context();
            if (!raw)
                throw std::bad_alloc();
            raw->interrupt_callback = {[](void* opaque) {
                                           return int(static_cast<std::stop_token*>(opaque)->stop_requested());
                                       },
                                       &stop};
            if (avformat_open_input(&raw, core::path_to_utf8(path).c_str(), nullptr, nullptr) < 0)
                throw fail();
            const auto close = [](AVFormatContext* context) { avformat_close_input(&context); };
            const std::unique_ptr<AVFormatContext, decltype(close)> context(raw, close);
            const auto free_packet = [](AVPacket* packet) { av_packet_free(&packet); };
            const std::unique_ptr<AVPacket, decltype(free_packet)> packet(av_packet_alloc(), free_packet);
            if (!packet)
                throw std::bad_alloc();
            if (video_stream < 0 || static_cast<unsigned>(video_stream) >= raw->nb_streams)
                throw fail();
            for (unsigned i = 0; i < raw->nb_streams; ++i) {
                if (i != static_cast<unsigned>(video_stream))
                    raw->streams[i]->discard = AVDISCARD_ALL;
            }
            const auto* stream = raw->streams[video_stream];
            if (stream->codecpar->codec_type != AVMEDIA_TYPE_VIDEO || stream->time_base.num <= 0 ||
                stream->time_base.den <= 0)
                throw fail();
            const double time_base = av_q2d(stream->time_base);
            const double start_time = stream->start_time == AV_NOPTS_VALUE ? 0.0 : stream->start_time * time_base;

            constexpr size_t kMaxPanoramaFrames = 1'000'000u;
            std::vector<double> times;
            int result = AVERROR_EOF;
            while (!stop.stop_requested() && (result = av_read_frame(raw, packet.get())) >= 0) {
                if (packet->stream_index == video_stream && !(packet->flags & AV_PKT_FLAG_DISCARD)) {
                    if (packet->pts == AV_NOPTS_VALUE || times.size() >= kMaxPanoramaFrames)
                        throw fail();
                    const double time = packet->pts * time_base - start_time;
                    if (time >= -1e-6)
                        times.push_back(std::max(0.0, time));
                }
                av_packet_unref(packet.get());
            }
            if (stop.stop_requested() || result != AVERROR_EOF || times.empty())
                throw fail();
            // The demuxer emits packets in decode order, including reordered B frames.
            std::ranges::sort(times);
            if (std::ranges::adjacent_find(times) != times.end())
                throw fail();
            return times;
        }
    } // namespace

    std::vector<ClipTimelineEntry> resolveClipTimeline(
        const nlohmann::json& report,
        const std::vector<std::filesystem::path>& clip_paths,
        const double fallback_fps,
        const std::stop_token stop,
        const std::span<const double> panorama_frame_times,
        const bool index_variable_rate,
        const std::function<std::optional<std::vector<double>>(const std::filesystem::path&)>& cached_times) {
        std::vector<ClipTimelineEntry> entries;
        entries.reserve(clip_paths.size());
        const double safe_fallback_fps = (std::isfinite(fallback_fps) && fallback_fps > 0.0) ? fallback_fps : 30.0;
        const bool has_clips = report.contains("clips") && report.at("clips").is_array() &&
                               report.at("clips").size() == clip_paths.size();
        double running_time = 0.0;
        size_t running_frames = 0;
        for (size_t ci = 0; ci < clip_paths.size(); ++ci) {
            ClipTimelineEntry entry;
            entry.path = clip_paths[ci];
            entry.start_time = running_time;
            entry.start_frame = running_frames;
            double clip_dur = 0.0;
            double clip_fps = safe_fallback_fps;
            size_t clip_frames = 0;
            bool variable_rate = false;
            if (has_clips) {
                const auto& cj = report.at("clips")[ci];
                entry.width = cj.value("width", 0);
                entry.height = cj.value("height", 0);
                clip_dur = std::max(0.0, cj.value("duration_seconds", 0.0));
                const double cfps = cj.value("fps", 0.0);
                if (std::isfinite(cfps) && cfps > 0.0)
                    clip_fps = cfps;
                clip_frames = cj.value("frame_count", size_t(0));
                variable_rate = cj.value("variable_frame_rate_hint", false);
                if (cj.contains("stream_indices") && cj.at("stream_indices").is_array()) {
                    for (const auto& sidx : cj.at("stream_indices"))
                        entry.stream_indices.push_back(sidx.get<int>());
                }
            } else if (report.contains("video_tracks") && report.at("video_tracks").is_array() &&
                       !report.at("video_tracks").empty()) {
                const auto& tr = report.at("video_tracks")[0];
                entry.width = tr.value("width", 0);
                entry.height = tr.value("height", 0);
                clip_dur = std::max(0.0, tr.value("duration_seconds", report.value("duration_seconds", 0.0)));
                if (tr.contains("average_frame_rate") && tr.at("average_frame_rate").is_array() &&
                    tr.at("average_frame_rate").size() == 2) {
                    const double num = tr.at("average_frame_rate").at(0).get<double>();
                    const double den = tr.at("average_frame_rate").at(1).get<double>();
                    if (den > 0.0 && num > 0.0)
                        clip_fps = num / den;
                }
                clip_frames = tr.value("frame_count", size_t(0));
                variable_rate = tr.value("variable_frame_rate_hint", false);
                for (const auto& t : report.at("video_tracks"))
                    entry.stream_indices.push_back(t.value("stream_index", -1));
            }
            const bool panorama = report.value("equirectangular_tracking", false);
            if (panorama || (index_variable_rate && variable_rate && entry.stream_indices.size() == 1)) {
                if (entry.stream_indices.size() != 1)
                    throw std::runtime_error(LOC("capture.err_panorama_timeline"));
                try {
                    if (panorama && !panorama_frame_times.empty()) {
                        entry.frame_times.assign(panorama_frame_times.begin(), panorama_frame_times.end());
                    } else if (auto cached = !panorama && cached_times ? cached_times(entry.path) : std::nullopt) {
                        entry.frame_times = std::move(*cached);
                        entry.frame_times_unavailable = entry.frame_times.empty();
                    } else {
                        entry.frame_times = readPresentationFrameTimes(entry.path, entry.stream_indices.front(), stop, panorama);
                    }
                } catch (const std::runtime_error& error) {
                    if (panorama || stop.stop_requested())
                        throw;
                    entry.frame_times_unavailable = true;
                    LOG_WARN("Cannot index video presentation times for '{}': {}", core::path_to_utf8(entry.path), error.what());
                }
                if (!entry.frame_times.empty()) {
                    clip_frames = entry.frame_times.size();
                    clip_dur = std::max(clip_dur, entry.frame_times.back());
                }
            }
            if (clip_frames == 0 && clip_dur > 0.0 && clip_fps > 0.0)
                clip_frames = static_cast<size_t>(std::max<double>(1.0, std::round(clip_dur * clip_fps)));
            if (clip_frames == 0)
                clip_frames = 1;
            entry.fps = clip_fps;
            entry.duration = clip_dur;
            entry.frame_count = clip_frames;
            running_time += clip_dur;
            running_frames += clip_frames;
            entries.push_back(std::move(entry));
        }
        return entries;
    }

    std::string inspectRecordingMetadata(const std::filesystem::path& video, const CameraVendor vendor, const std::stop_token stop) {
        return readRecordingMetadata(video, vendor, stop).report.dump();
    }

    std::string inspectMultiVideoMetadata(const std::vector<std::filesystem::path>& videos,
                                          const CameraVendor vendor, const std::stop_token stop) {
        return readMultiVideoMetadata(videos, vendor, stop).report.dump();
    }
} // namespace lfs::slam
