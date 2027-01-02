/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "slam/capture_source.hpp"

#include "image_sequence.hpp"
#include "operator_mask.hpp"
#include "preview.hpp"
#include "recording_calibration.hpp"
#include "recording_metadata.hpp"
#include "rig_video.hpp"
#include "slam/recording_playback.hpp"
#include "tersus_mvp_s1.hpp"
#include "vi_mcap.hpp"
#include "video.hpp"
#include <core/event_bridge/localization_manager.hpp>

#include <core/cuda_error.hpp>
#include <core/cuda_error_typed.hpp>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <core/slam_capture_path.hpp>
#include <core/tensor/internal/cuda_stream_context.hpp>
#include <core/tensor/internal/memory_pool.hpp>
#include <core/user_paths.hpp>
#include <core/uuid.hpp>
#include <cuda_runtime.h>
#include <io/mcap_reader.hpp>
#include <io/rosbag_reader.hpp>
#include <io/sharpness_score.hpp>
#include <io/tersus_capture_io.hpp>
#include <nlohmann/json.hpp>
#include <preprocessing/video_mask_output_paths.hpp>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <unordered_set>

namespace lfs::slam {
    using namespace lfs::io;
    namespace {
        using Clock = std::chrono::steady_clock;

        const char* videoMaskStageName(const preprocessing::VideoMaskStage stage) noexcept {
            switch (stage) {
            case preprocessing::VideoMaskStage::Patches:
                return "patches";
            case preprocessing::VideoMaskStage::Motion:
                return "motion";
            case preprocessing::VideoMaskStage::Seed:
                return "seed";
            case preprocessing::VideoMaskStage::Forward:
                return "forward";
            case preprocessing::VideoMaskStage::Reverse:
                return "reverse";
            case preprocessing::VideoMaskStage::Writing:
                return "writing";
            }
            return "running";
        }

        double frameSharpnessScore(const core::Tensor& rgb_cpu) noexcept {
            if (!rgb_cpu.is_valid() || rgb_cpu.ndim() != 3 || rgb_cpu.shape()[2] != 3 ||
                rgb_cpu.dtype() != core::DataType::UInt8) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            const int h = static_cast<int>(rgb_cpu.shape()[0]);
            const int w = static_cast<int>(rgb_cpu.shape()[1]);
            if (h < 3 || w < 3)
                return std::numeric_limits<double>::quiet_NaN();
            return io::computeSharpnessScore(rgb_cpu.ptr<uint8_t>(), w, h, io::SharpnessAlgorithm::LAPLACIAN);
        }

        core::Tensor downsampleMaskNearest(const core::Tensor& src_u8, const int target_size) {
            if (!src_u8.is_valid() || src_u8.ndim() != 2 || src_u8.dtype() != core::DataType::UInt8)
                return {};
            const auto cpu = src_u8.device() == core::Device::CPU ? src_u8.contiguous() : src_u8.cpu().contiguous();
            const int sh = static_cast<int>(cpu.shape()[0]);
            const int sw = static_cast<int>(cpu.shape()[1]);
            if (sh <= 0 || sw <= 0)
                return {};

            int dw = sw;
            int dh = sh;
            if (target_size > 0 && std::max(sw, sh) > target_size) {
                if (sw >= sh) {
                    dw = target_size;
                    dh = std::max(1, int(std::lround(double(sh) * double(target_size) / double(sw))));
                } else {
                    dh = target_size;
                    dw = std::max(1, int(std::lround(double(sw) * double(target_size) / double(sh))));
                }
            }
            auto dst = core::Tensor::empty({size_t(dh), size_t(dw)}, core::Device::CPU, core::DataType::UInt8);
            const uint8_t* sp = cpu.ptr<uint8_t>();
            uint8_t* dp = dst.ptr<uint8_t>();
            if (dw == sw && dh == sh) {
                std::memcpy(dp, sp, size_t(dw) * size_t(dh));
                return dst;
            }
            const double sx = double(sw) / double(dw);
            const double sy = double(sh) / double(dh);
            for (int y = 0; y < dh; ++y) {
                const int sy_i = std::clamp(int(y * sy), 0, sh - 1);
                const uint8_t* srow = sp + size_t(sy_i) * size_t(sw);
                uint8_t* drow = dp + size_t(y) * size_t(dw);
                for (int x = 0; x < dw; ++x) {
                    const int sx_i = std::clamp(int(x * sx), 0, sw - 1);
                    drow[x] = srow[sx_i] > 127 ? 255 : 0;
                }
            }
            return dst;
        }

        float computeMaskedFractionInCircle(const core::Tensor& keep_mask_u8,
                                            const double cx_norm,
                                            const double cy_norm,
                                            const double rad_x,
                                            const double rad_y) noexcept {
            if (!keep_mask_u8.is_valid() || keep_mask_u8.ndim() != 2 ||
                keep_mask_u8.dtype() != core::DataType::UInt8) {
                return 0.0f;
            }
            const int h = static_cast<int>(keep_mask_u8.shape()[0]);
            const int w = static_cast<int>(keep_mask_u8.shape()[1]);
            const uint8_t* p = keep_mask_u8.ptr<uint8_t>();
            const bool use_circle = rad_x > 0.0 && rad_y > 0.0;
            size_t inside = 0;
            size_t masked = 0;
            for (int y = 0; y < h; ++y) {
                const double dy = use_circle ? ((double(y) + 0.5) / double(h) - cy_norm) / rad_y : 0.0;
                const uint8_t* row = p + size_t(y) * size_t(w);
                for (int x = 0; x < w; ++x) {
                    if (use_circle) {
                        const double dx = ((double(x) + 0.5) / double(w) - cx_norm) / rad_x;
                        if (dx * dx + dy * dy > 1.0)
                            continue;
                    }
                    ++inside;
                    if (row[x] == 0)
                        ++masked;
                }
            }
            return inside > 0 ? float(double(masked) / double(inside)) : 0.0f;
        }

        void removeDirQuietly(const std::filesystem::path& dir) noexcept {
            if (dir.empty())
                return;
            std::error_code ec;
            core::native_fs::remove_all(dir, ec);
        }
    } // namespace

    const char* captureSourceKindName(const CaptureSourceKind kind) noexcept {
        switch (kind) {
        case CaptureSourceKind::TersusMcap:
            return "lidar_rig_mcap";
        case CaptureSourceKind::Video:
            return "video";
        case CaptureSourceKind::ImageFolder:
            return "image_folder";
        }
        return "video";
    }

    struct CaptureSource::Impl {
        CaptureSourceKind kind = CaptureSourceKind::Video;
        std::filesystem::path path;
        std::string metadata_json;
        double duration_s = 0.0;
        uint64_t start_time_ns = 0;
        std::vector<CaptureLensInfo> lenses;
        std::vector<std::vector<double>> frame_times;
        std::optional<CaptureOdometryData> odometry;
        std::filesystem::path preview_cloud_path;

        // LiDAR rig MCAP / ROS 1 bag backend (Tersus MVP-S1 & SHARE C1)
        std::optional<TersusMvpS1Capture> tersus_cap;
        std::unique_ptr<McapRandomReader> mcap_reader;
        std::vector<McapChannelIndex> mcap_channels;
        std::unique_ptr<RosbagRandomReader> rosbag_reader;
        std::vector<RosbagChannelIndex> rosbag_channels;

        // Visual-inertial MCAP / ROS1 bag backend
        std::shared_ptr<const ViMcapMetadata> vi_mcap;

        // Image folder backend
        std::optional<ImageSequenceInfo> image_seq;

        // Video backend (single or multi-clip)
        std::vector<CaptureClipInfo> clips;
        CameraVendor video_vendor = CameraVendor::Auto;
        mutable std::mutex video_mutex;
        mutable std::unique_ptr<RecordingPlayback> playback;
        mutable size_t playback_clip_index = std::numeric_limits<size_t>::max();
        io::video::VideoColorOptions color_options = io::video::VideoColorOptions::hdrToSdr();
        mutable io::video::VideoColorOptions playback_color = io::video::VideoColorOptions::hdrToSdr();
        io::video::VideoStreamSourceColors stream_hdr_formats;
        int video_playback_width = 0;

        [[nodiscard]] std::shared_ptr<const io::video::VideoStreamColorTable> resolvedColorTable(
            const io::video::VideoColorOptions& color) const {
            if (stream_hdr_formats.empty())
                return nullptr;
            return std::make_shared<const io::video::VideoStreamColorTable>(
                io::video::buildVideoStreamColorTable(stream_hdr_formats, color));
        }
        std::optional<size_t> playback_preview_frame;
        std::vector<int> video_stream_indices;
        double video_fps = 30.0;

        struct VideoStamp {
            uintmax_t bytes;
            std::filesystem::file_time_type modified;
            bool operator==(const VideoStamp&) const = default;
        };
        struct VideoProbe {
            VideoStamp stamp;
            std::optional<VideoStamp> companion_stamp;
            RecordingMetadata metadata;
            std::string telemetry_json;
        };
        std::map<std::filesystem::path, std::shared_ptr<const VideoProbe>> video_probes;
        struct SplitVideoTracks {
            std::array<std::filesystem::path, 2> paths;
            std::array<std::optional<VideoStamp>, 2> stamps;
            std::shared_ptr<const VideoProbe> paired_probe;
        };
        std::map<std::filesystem::path, SplitVideoTracks> split_video_tracks;

        static void validateSplitVideoSource(const SplitVideoTracks& split) {
            for (size_t lens = 0; lens < split.paths.size(); ++lens) {
                const auto stamp = videoStamp(split.paths[lens]);
                if (stamp != split.stamps[lens])
                    throw std::runtime_error(LOC("capture.err_rig_source_changed"));
            }
        }

        static std::optional<VideoStamp> videoStamp(const std::filesystem::path& input) {
            std::error_code error;
            const auto bytes = core::native_fs::file_size(input, error);
            if (error)
                return std::nullopt;
            const auto modified = core::native_fs::last_write_time(input, error);
            if (error)
                return std::nullopt;
            return VideoStamp{bytes, modified};
        }

        std::optional<PackedFisheyeSource> packed_fisheye;
        bool assume_equirectangular = false;
        bool index_variable_rate = false;

        void initVideos(const std::vector<std::filesystem::path>& video_paths,
                        const std::filesystem::path& source_path,
                        const CameraVendor vendor, const Impl* previous = nullptr,
                        const std::stop_token stop = {}) {
            kind = CaptureSourceKind::Video;
            path = source_path;
            video_vendor = vendor;
            if (previous)
                index_variable_rate = previous->index_variable_rate;

            std::map<std::filesystem::path, std::shared_ptr<const VideoProbe>> probed_by_path;
            const auto read_clip = [&](const std::filesystem::path& input) {
                const auto stamp = videoStamp(input);
                const auto companion = vendor == CameraVendor::Auto || vendor == CameraVendor::Insta360
                                           ? potentialSplitInsvCompanionPath(input)
                                           : std::filesystem::path{};
                const auto companion_stamp = companion.empty() ? std::nullopt : videoStamp(companion);
                std::shared_ptr<const VideoProbe> probe;
                if (previous && stamp) {
                    const auto cached = previous->video_probes.find(input);
                    if (cached != previous->video_probes.end() && cached->second->stamp == *stamp &&
                        cached->second->companion_stamp == companion_stamp)
                        probe = cached->second;
                }
                if (!probe) {
                    auto raw = readRecordingMetadata(input, vendor, stop, packed_fisheye, assume_equirectangular);
                    RecordingMetadata clip;
                    clip.source = std::move(raw.source);
                    clip.detected_vendor = raw.detected_vendor;
                    clip.tracking_calibration = std::move(raw.tracking_calibration);
                    clip.vi_mcap = std::move(raw.vi_mcap);
                    clip.split_insv_companion = std::move(raw.split_insv_companion);
                    clip.dji_identity = std::move(raw.dji_identity);
                    clip.clip_previews.push_back(recordingPreviewInfo(raw));
                    clip.stream_hdr_formats = std::move(raw.stream_hdr_formats);
                    clip.report = std::move(raw.report);
                    // The timeline uses track summaries. Keep the larger vendor
                    // payload serialized until its clip supplies the public report.
                    std::string telemetry;
                    if (const auto it = clip.report.find("metadata"); it != clip.report.end()) {
                        telemetry = it->dump();
                        clip.report.erase(it);
                    }
                    probe = std::make_shared<const VideoProbe>(
                        VideoProbe{stamp.value_or(VideoStamp{}), companion_stamp, std::move(clip), std::move(telemetry)});
                }
                if (stamp && stamp == videoStamp(input) &&
                    (companion.empty() || companion_stamp == videoStamp(companion)))
                    video_probes.emplace(input, probe);
                probed_by_path.emplace(input, probe);
                return probe->metadata;
            };
            auto meta = readMultiVideoMetadata(video_paths, vendor, stop, read_clip);
            stream_hdr_formats = std::move(meta.stream_hdr_formats);
            for (const auto& [probe_path, probe] : probed_by_path) {
                (void)probe_path;
                if (!probe)
                    continue;
                for (const auto& [key, fmt] : probe->metadata.stream_hdr_formats)
                    stream_hdr_formats.try_emplace(key, fmt);
            }
            auto& report = meta.report;
            std::vector<std::filesystem::path> active_video_paths;
            if (report.contains("video_paths") && report.at("video_paths").is_array()) {
                active_video_paths.reserve(report.at("video_paths").size());
                for (const auto& entry : report.at("video_paths")) {
                    if (entry.is_string())
                        active_video_paths.push_back(core::utf8_to_path(entry.get<std::string>()));
                }
            }
            if (active_video_paths.empty())
                active_video_paths = video_paths;
            std::shared_ptr<const VideoProbe> primary;
            if (const auto it = probed_by_path.find(meta.source); it != probed_by_path.end())
                primary = it->second;
            else if (!active_video_paths.empty()) {
                if (const auto it = probed_by_path.find(active_video_paths.front()); it != probed_by_path.end())
                    primary = it->second;
            }
            if (primary && !primary->telemetry_json.empty())
                report["metadata"] = nlohmann::json::parse(primary->telemetry_json);
            if (active_video_paths.size() > 1 && lfs::core::native_fs::is_directory(source_path))
                report["source_directory"] = core::path_to_utf8(source_path);

            size_t nlenses = 1;
            if (report.contains("video_tracks") && report.at("video_tracks").is_array() &&
                !report.at("video_tracks").empty()) {
                nlenses = report.at("video_tracks").size();
                for (const auto& tr : report.at("video_tracks")) {
                    CaptureLensInfo li;
                    li.name = tr.value("name", std::string{"lens"});
                    li.width = tr.value("width", 0);
                    li.height = tr.value("height", 0);
                    li.cx = 0.5 * double(li.width);
                    li.cy = 0.5 * double(li.height);
                    li.is_fisheye = nlenses == 2;
                    lenses.push_back(std::move(li));
                    video_stream_indices.push_back(tr.value("stream_index", -1));
                }
            }
            frame_times.assign(lenses.size(), {});

            uint64_t total_bytes = 0;
            double total_duration = 0.0;
            const auto reused_times = [&](const std::filesystem::path& input) -> std::optional<std::vector<double>> {
                if (!previous)
                    return std::nullopt;
                const auto old_probe = previous->video_probes.find(input);
                const auto new_probe = video_probes.find(input);
                if (old_probe == previous->video_probes.end() || new_probe == video_probes.end() ||
                    old_probe->second != new_probe->second)
                    return std::nullopt;

                const auto clip = std::ranges::find(previous->clips, input, &CaptureClipInfo::path);
                if (clip == previous->clips.end())
                    return std::nullopt;
                if (clip->frame_times_unavailable)
                    return std::vector<double>{};
                if (!clip->exact_video_times)
                    return std::nullopt;

                std::vector<double> times;
                times.reserve(clip->frame_count);
                const auto& previous_times = previous->frame_times.front();
                for (size_t i = 0; i < clip->frame_count; ++i)
                    times.push_back(previous_times[clip->start_frame + i] - clip->start_time);
                return times;
            };
            auto timeline = resolveClipTimeline(report, active_video_paths, 30.0, stop, {}, index_variable_rate, reused_times);

            for (size_t ci = 0; ci < active_video_paths.size(); ++ci) {
                auto& tl = timeline[ci];
                CaptureClipInfo clip;
                clip.path = active_video_paths[ci];
                clip.display_name = core::path_to_utf8(active_video_paths[ci].filename());
                clip.start_time = tl.start_time;
                clip.start_frame = tl.start_frame;
                clip.width = tl.width;
                clip.height = tl.height;
                clip.stream_indices = tl.stream_indices;
                clip.preview = ci < meta.clip_previews.size() ? std::move(meta.clip_previews[ci]) : recordingPreviewInfo(meta);
                const nlohmann::json* clip_meta_json = nullptr;
                if (report.contains("clips") && report.at("clips").is_array() && ci < report.at("clips").size() &&
                    report.at("clips")[ci].is_object()) {
                    clip_meta_json = &report.at("clips")[ci];
                } else if (active_video_paths.size() == 1 && report.is_object()) {
                    clip_meta_json = &report;
                }
                if (clip_meta_json) {
                    clip.creation_epoch_s = clip_meta_json->value("creation_epoch_s", 0.0);
                    clip.take_group_index = clip_meta_json->value("take_group_index", -1);
                    clip.take_start_label = clip_meta_json->value("take_start_label", std::string{});
                    clip.eis_status = clip_meta_json->value("eis_status", -1);
                    clip.has_attitude = clip_meta_json->value("has_attitude", false);
                    clip.has_gps = clip_meta_json->value("has_gps", false);
                    clip.tracking_calibration_kind =
                        clip_meta_json->value("tracking_calibration_kind", std::string{});
                }

                std::error_code sz_ec;
                const auto fsz = lfs::core::native_fs::file_size(active_video_paths[ci], sz_ec);
                if (!sz_ec)
                    clip.size_bytes = static_cast<uint64_t>(fsz);
                if (const auto probe = probed_by_path.find(clip.path); probe != probed_by_path.end()) {
                    const auto& companion = probe->second->metadata.split_insv_companion;
                    if (!companion.empty()) {
                        const bool paired = probe->second->metadata.hasPairedSplitInsvTracks();
                        const auto companion_stamp = probe->second->companion_stamp;
                        split_video_tracks.emplace(clip.path, SplitVideoTracks{
                                                                  {clip.path, companion},
                                                                  {probe->second->stamp, companion_stamp},
                                                                  paired ? probe->second : nullptr});
                        if (paired && companion_stamp)
                            clip.size_bytes += companion_stamp->bytes;
                    }
                }
                total_bytes += clip.size_bytes;

                double clip_dur = tl.duration;
                const double clip_fps = tl.fps;
                const size_t clip_frames = tl.frame_count;
                if (clip.stream_indices.empty())
                    clip.stream_indices = video_stream_indices;
                if (ci == 0)
                    video_fps = clip_fps;
                clip.fps = clip_fps;
                clip.duration = clip_dur;
                clip.frame_count = clip_frames;
                clip.frame_times_unavailable = tl.frame_times_unavailable;

                if (!tl.frame_times.empty()) {
                    clip.exact_video_times = true;
                    auto& times = frame_times.front();
                    for (const double time : tl.frame_times)
                        times.push_back(tl.start_time + time);
                } else if (active_video_paths.size() == 1 && report.contains("video_tracks") &&
                           report.at("video_tracks").is_array() && report.at("video_tracks").size() == frame_times.size()) {
                    double max_dur = clip_dur;
                    for (size_t l = 0; l < frame_times.size(); ++l) {
                        const auto& tr = report.at("video_tracks")[l];
                        double lfps = clip_fps;
                        if (tr.contains("average_frame_rate") && tr.at("average_frame_rate").is_array() &&
                            tr.at("average_frame_rate").size() == 2) {
                            const double num = tr.at("average_frame_rate").at(0).get<double>();
                            const double den = tr.at("average_frame_rate").at(1).get<double>();
                            if (den > 0.0 && num > 0.0)
                                lfps = num / den;
                        }
                        const double ldur = std::max(0.0, tr.value("duration_seconds", clip_dur));
                        max_dur = std::max(max_dur, ldur);
                        size_t lframes = tr.value("frame_count", size_t(0));
                        if (lframes == 0 && ldur > 0.0 && lfps > 0.0)
                            lframes = static_cast<size_t>(std::max<double>(1.0, std::round(ldur * lfps)));
                        if (lframes == 0)
                            lframes = clip_frames;
                        auto& times = frame_times[l];
                        times.reserve(lframes);
                        for (size_t i = 0; i < lframes; ++i)
                            times.push_back(double(i) / std::max(1e-3, lfps));
                    }
                    clip_dur = max_dur;
                    clip.duration = max_dur;
                } else {
                    for (size_t l = 0; l < frame_times.size(); ++l) {
                        auto& times = frame_times[l];
                        times.reserve(times.size() + clip_frames);
                        for (size_t i = 0; i < clip_frames; ++i)
                            times.push_back(tl.start_time + double(i) / std::max(1e-3, clip_fps));
                    }
                }

                total_duration = std::max(total_duration, tl.start_time + clip_dur);
                clips.push_back(std::move(clip));
            }

            report["folder_bytes"] = total_bytes;
            duration_s = total_duration;
            if (meta.vi_mcap) {
                vi_mcap = meta.vi_mcap;
                start_time_ns = meta.vi_mcap->start_time_ns;
                if (meta.vi_mcap->odometry.size() >= 2) {
                    CaptureOdometryData od;
                    const auto& samples = meta.vi_mcap->odometry;
                    od.times_s.reserve(samples.size());
                    od.positions_world.reserve(samples.size());
                    od.positions_dataset.reserve(samples.size());
                    od.yaws_rad.reserve(samples.size());
                    od.speeds_mps.reserve(samples.size());
                    const auto& p0 = samples.front().position;
                    bool in_rest = false;
                    double rest_start = 0.0;
                    for (size_t i = 0; i < samples.size(); ++i) {
                        const auto& s = samples[i];
                        const double t = s.timestamp_s;
                        const std::array<double, 3> pw = s.position;
                        const std::array<double, 3> pd = {pw[0] - p0[0], pw[1] - p0[1], pw[2] - p0[2]};
                        const double qx = s.quat_xyzw[0], qy = s.quat_xyzw[1];
                        const double qz = s.quat_xyzw[2], qw = s.quat_xyzw[3];
                        const double yaw = std::atan2(2.0 * (qw * qz + qx * qy),
                                                      1.0 - 2.0 * (qy * qy + qz * qz));
                        double speed = std::hypot(s.linear_vel[0], s.linear_vel[1], s.linear_vel[2]);
                        if (i > 0) {
                            const double dx = pw[0] - samples[i - 1].position[0];
                            const double dy = pw[1] - samples[i - 1].position[1];
                            const double dz = pw[2] - samples[i - 1].position[2];
                            const double step = std::hypot(dx, dy, dz);
                            if (std::isfinite(step))
                                od.path_length_m += step;
                            const double dt = t - samples[i - 1].timestamp_s;
                            if (!(speed > 0.0) && dt > 1e-6)
                                speed = step / dt;
                        }
                        if (!std::isfinite(speed))
                            speed = 0.0;
                        if (speed < 0.05) {
                            if (!in_rest) {
                                in_rest = true;
                                rest_start = t;
                            }
                        } else if (in_rest) {
                            if (t - rest_start >= 0.5)
                                od.at_rest_spans.emplace_back(rest_start, t);
                            in_rest = false;
                        }
                        od.times_s.push_back(t);
                        od.positions_world.push_back(pw);
                        od.positions_dataset.push_back(pd);
                        od.yaws_rad.push_back(std::isfinite(yaw) ? yaw : 0.0);
                        od.speeds_mps.push_back(speed);
                    }
                    if (in_rest && !od.times_s.empty() && od.times_s.back() - rest_start >= 0.5)
                        od.at_rest_spans.emplace_back(rest_start, od.times_s.back());
                    odometry = std::move(od);
                }
            }
            metadata_json = report.dump();
        }
    };

    namespace {

        std::vector<std::filesystem::path> expandVideoPaths(const std::vector<std::filesystem::path>& paths,
                                                            const CameraVendor vendor, const std::stop_token stop) {
            if (paths.empty())
                throw std::invalid_argument("CaptureSource::open requires at least one path");
            std::vector<std::filesystem::path> expanded;
            std::unordered_set<std::string> seen_canonical;
            auto push_unique = [&](const std::filesystem::path& file) {
                if (!lfs::core::is_slam_video_file_extension(core::path_to_utf8(file.extension()))) {
                    throw std::invalid_argument("Unsupported video file in multi-video capture: " + core::path_to_utf8(file));
                }
                std::error_code can_ec;
                const auto canon = lfs::core::native_fs::weakly_canonical(file, can_ec);
                const std::string key = core::path_to_utf8(can_ec ? file : canon);
                if (seen_canonical.insert(key).second)
                    expanded.push_back(file);
            };
            for (const auto& entry : paths) {
                std::error_code ec;
                if (lfs::core::native_fs::is_directory(entry, ec)) {
                    for (const auto& v : lfs::core::discover_slam_video_files(entry))
                        push_unique(v);
                } else if (lfs::core::native_fs::is_regular_file(entry, ec)) {
                    push_unique(entry);
                } else {
                    throw std::invalid_argument("Capture path does not exist: " + core::path_to_utf8(entry));
                }
            }
            if (expanded.empty())
                throw std::invalid_argument("No supported video files found in the selected paths");
            return resolveRecordingVideoPaths(expanded, vendor, stop);
        }

    } // namespace

    CaptureSource::CaptureSource(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

    std::shared_ptr<CaptureSource> CaptureSource::withoutVideo(const size_t index, const std::stop_token stop) const {
        auto paths = videoPaths();
        if (paths.size() < 2 || index >= paths.size())
            throw std::invalid_argument("Removing a video requires a valid clip in a multi-video source");
        paths.erase(paths.begin() + index);
        auto next = std::make_unique<Impl>();
        next->color_options = colorOptions();
        next->initVideos(paths, paths.front(), impl_->video_vendor, impl_.get(), stop);
        return std::shared_ptr<CaptureSource>(new CaptureSource(std::move(next)));
    }

    std::shared_ptr<CaptureSource> CaptureSource::withVideos(
        const std::vector<std::filesystem::path>& paths, const std::stop_token stop) const {
        if (impl_->packed_fisheye)
            throw std::invalid_argument(LOC("capture.packed_bad_source"));
        if (impl_->assume_equirectangular)
            throw std::invalid_argument(LOC("capture.err_panorama_source"));
        if (impl_->kind != CaptureSourceKind::Video)
            throw std::invalid_argument("Rebuilding a video source requires a video CaptureSource");
        auto expanded = expandVideoPaths(paths, impl_->video_vendor, stop);
        auto next = std::make_unique<Impl>();
        next->color_options = colorOptions();
        next->initVideos(expanded, expanded.front(), impl_->video_vendor, impl_.get(), stop);
        return std::shared_ptr<CaptureSource>(new CaptureSource(std::move(next)));
    }

    CaptureSource::~CaptureSource() {
        if (impl_ && impl_->playback)
            impl_->playback->close();
    }

    std::shared_ptr<CaptureSource> CaptureSource::open(const std::filesystem::path& path, PackedFisheyeSource packed) {
        if (!core::native_fs::is_regular_file(path))
            throw std::invalid_argument(LOC("capture.packed_bad_source"));
        auto impl = std::make_unique<Impl>();
        impl->packed_fisheye = packed;
        impl->initVideos({path}, path, CameraVendor::Auto);
        return std::shared_ptr<CaptureSource>(new CaptureSource(std::move(impl)));
    }

    std::shared_ptr<CaptureSource> CaptureSource::openEquirectangular(const std::filesystem::path& path, const std::stop_token stop) {
        auto impl = std::make_unique<Impl>();
        impl->assume_equirectangular = true;
        impl->initVideos({path}, path, CameraVendor::Auto, nullptr, stop);
        return std::shared_ptr<CaptureSource>(new CaptureSource(std::move(impl)));
    }

    std::shared_ptr<CaptureSource> CaptureSource::open(const std::filesystem::path& path,
                                                       const CameraVendor vendor, const std::stop_token stop,
                                                       const bool index_variable_rate) {
        auto impl = std::make_unique<Impl>();
        impl->path = path;
        impl->index_variable_rate = index_variable_rate;

        if (isLidarRigCapture(path)) {
            impl->kind = CaptureSourceKind::TersusMcap;
            auto cap = loadLidarRigCapture(path);
            impl->preview_cloud_path = cap.preview_cloud_path;

            if (cap.isRos1Bag()) {
                const auto summary = readRosbagSummary(cap.mcap_path);
                const auto channels = resolveLidarRigChannels(cap, summary);
                impl->start_time_ns = summary.start_time_ns;
                impl->duration_s = summary.durationSeconds();

                const io::TersusOdometry odo =
                    !cap.odometry_path.empty() ? loadShareOdometry(cap.odometry_path, summary.start_time_ns)
                                               : io::TersusOdometry{};
                auto meta = buildShareC1Metadata(cap, summary, channels, odo, vendor, stop);
                impl->metadata_json = meta.report.dump();

                if (!odo.samples.empty()) {
                    CaptureOdometryData od;
                    for (const auto& [t0, t1] : odo.at_rest_spans) {
                        const double c0 = std::clamp(t0, 0.0, impl->duration_s);
                        const double c1 = std::clamp(t1, 0.0, impl->duration_s);
                        if (c1 - c0 >= 2.0)
                            od.at_rest_spans.emplace_back(c0, c1);
                    }
                    od.times_s.reserve(odo.samples.size());
                    od.positions_world.reserve(odo.samples.size());
                    od.positions_dataset.reserve(odo.samples.size());
                    od.yaws_rad.reserve(odo.samples.size());
                    od.speeds_mps.reserve(odo.samples.size());
                    double clipped_path_len = 0.0;
                    for (const auto& s : odo.samples) {
                        if (s.time_s < -0.05 || s.time_s > impl->duration_s + 0.05)
                            continue;
                        const double clamped_t = std::clamp(s.time_s, 0.0, impl->duration_s);
                        if (!od.times_s.empty()) {
                            const double dt = clamped_t - od.times_s.back();
                            if (dt > 0.0 && dt <= 1.5) {
                                const auto& prev_p = od.positions_world.back();
                                const double dx = s.pos_world[0] - prev_p[0];
                                const double dy = s.pos_world[1] - prev_p[1];
                                const double dz = s.pos_world[2] - prev_p[2];
                                clipped_path_len += std::sqrt(dx * dx + dy * dy + dz * dz);
                            }
                        }
                        od.times_s.push_back(clamped_t);
                        od.positions_world.push_back(s.pos_world);
                        od.positions_dataset.push_back(s.pos_dataset);
                        od.yaws_rad.push_back(s.yaw_rad);
                        od.speeds_mps.push_back(s.speed_mps);
                    }
                    od.path_length_m = clipped_path_len;
                    if (!od.times_s.empty())
                        impl->odometry = std::move(od);
                }

                impl->rosbag_channels.reserve(cap.cameras.size());
                impl->lenses.reserve(cap.cameras.size());
                impl->frame_times.reserve(cap.cameras.size());
                for (size_t i = 0; i < cap.cameras.size(); ++i) {
                    const auto& cam = cap.cameras[i];
                    CaptureLensInfo li;
                    li.name = cam.name;
                    li.width = cam.width;
                    li.height = cam.height;
                    li.fx = cam.fx;
                    li.fy = cam.fy;
                    li.cx = cam.cx;
                    li.cy = cam.cy;
                    li.k = cam.k;
                    li.is_fisheye = true;
                    li.circle_radius_fraction = cam.circle_radius_fraction;
                    impl->lenses.push_back(std::move(li));

                    const auto cid = i < channels.cameras.size() ? channels.cameras[i] : std::nullopt;
                    RosbagChannelIndex idx;
                    if (cid)
                        idx = buildRosbagChannelIndex(cap.mcap_path, summary, *cid);
                    std::vector<double> times;
                    times.reserve(idx.size());
                    for (size_t j = 0; j < idx.size(); ++j)
                        times.push_back(idx.entryTimeSeconds(j));
                    impl->frame_times.push_back(std::move(times));
                    impl->rosbag_channels.push_back(std::move(idx));
                }
                impl->rosbag_reader = std::make_unique<RosbagRandomReader>(cap.mcap_path, summary);
            } else {
                const auto summary = readMcapSummary(cap.mcap_path);
                const auto channels = resolveLidarRigChannels(cap, summary);
                impl->start_time_ns = summary.start_time_ns;
                impl->duration_s = summary.durationSeconds();

                const io::TersusOdometry odo =
                    !cap.odometry_path.empty() ? loadTersusOdometry(cap.odometry_path, summary.start_time_ns)
                                               : io::TersusOdometry{};
                auto meta = buildTersusMvpS1Metadata(cap, summary, channels, odo, vendor, stop);
                impl->metadata_json = meta.report.dump();

                if (!odo.samples.empty()) {
                    CaptureOdometryData od;
                    od.path_length_m = odo.path_length_m;
                    od.at_rest_spans = odo.at_rest_spans;
                    od.times_s.reserve(odo.samples.size());
                    od.positions_world.reserve(odo.samples.size());
                    od.positions_dataset.reserve(odo.samples.size());
                    od.yaws_rad.reserve(odo.samples.size());
                    od.speeds_mps.reserve(odo.samples.size());
                    for (const auto& s : odo.samples) {
                        od.times_s.push_back(s.time_s);
                        od.positions_world.push_back(s.pos_world);
                        od.positions_dataset.push_back(s.pos_dataset);
                        od.yaws_rad.push_back(s.yaw_rad);
                        od.speeds_mps.push_back(s.speed_mps);
                    }
                    impl->odometry = std::move(od);
                }

                impl->mcap_channels.reserve(cap.cameras.size());
                impl->lenses.reserve(cap.cameras.size());
                impl->frame_times.reserve(cap.cameras.size());
                for (size_t i = 0; i < cap.cameras.size(); ++i) {
                    const auto& cam = cap.cameras[i];
                    CaptureLensInfo li;
                    li.name = cam.name;
                    li.width = cam.width;
                    li.height = cam.height;
                    li.fx = cam.fx;
                    li.fy = cam.fy;
                    li.cx = cam.cx;
                    li.cy = cam.cy;
                    li.k = cam.k;
                    li.is_fisheye = true;
                    li.circle_radius_fraction = cam.circle_radius_fraction;
                    impl->lenses.push_back(std::move(li));

                    const auto cid = i < channels.cameras.size() ? channels.cameras[i] : std::nullopt;
                    McapChannelIndex idx;
                    if (cid && *cid <= std::numeric_limits<uint16_t>::max())
                        idx = buildMcapChannelIndex(cap.mcap_path, summary, static_cast<uint16_t>(*cid));
                    std::vector<double> times;
                    times.reserve(idx.size());
                    for (size_t j = 0; j < idx.size(); ++j)
                        times.push_back(idx.entryTimeSeconds(j));
                    impl->frame_times.push_back(std::move(times));
                    impl->mcap_channels.push_back(std::move(idx));
                }
                impl->mcap_reader = std::make_unique<McapRandomReader>(cap.mcap_path, summary);
            }
            impl->tersus_cap = std::move(cap);
            return std::shared_ptr<CaptureSource>(new CaptureSource(std::move(impl)));
        }

        std::error_code dir_ec;
        if (lfs::core::native_fs::is_directory(path, dir_ec)) {
            const auto discovered = resolveRecordingVideoPaths(lfs::core::discover_slam_video_files(path), vendor, stop);
            if (!discovered.empty()) {
                impl->initVideos(discovered, discovered.size() == 1 ? discovered.front() : path, vendor, nullptr, stop);
                return std::shared_ptr<CaptureSource>(new CaptureSource(std::move(impl)));
            }
        }

        if (isImageSequenceDirectory(path)) {
            impl->kind = CaptureSourceKind::ImageFolder;
            auto seq = discoverImageSequence(path);
            impl->metadata_json = inspectRecordingMetadata(path, vendor);
            constexpr double kDefaultSeqFps = 2.0;
            impl->duration_s = seq.frame_count > 1 ? double(seq.frame_count - 1) / kDefaultSeqFps : 0.0;
            for (const auto& tr : seq.tracks) {
                CaptureLensInfo li;
                li.name = tr.name;
                li.width = tr.width;
                li.height = tr.height;
                li.cx = 0.5 * double(tr.width);
                li.cy = 0.5 * double(tr.height);
                impl->lenses.push_back(std::move(li));

                std::vector<double> times(tr.image_paths.size(), 0.0);
                for (size_t i = 0; i < tr.image_paths.size(); ++i)
                    times[i] = double(i) / kDefaultSeqFps;
                impl->frame_times.push_back(std::move(times));
            }
            impl->image_seq = std::move(seq);
            return std::shared_ptr<CaptureSource>(new CaptureSource(std::move(impl)));
        }

        // Video (monocular or dual-fisheye recording such as .mp4/.mov/.insv/.osv).
        const auto videos = resolveRecordingVideoPaths({path}, vendor, stop);
        impl->initVideos(videos, videos.front(), vendor, nullptr, stop);
        return std::shared_ptr<CaptureSource>(new CaptureSource(std::move(impl)));
    }

    std::shared_ptr<CaptureSource> CaptureSource::open(const std::vector<std::filesystem::path>& paths,
                                                       const CameraVendor vendor, const std::stop_token stop,
                                                       const bool index_variable_rate) {
        if (paths.empty())
            throw std::invalid_argument("CaptureSource::open requires at least one path");
        if (paths.size() == 1)
            return CaptureSource::open(paths.front(), vendor, stop, index_variable_rate);

        const auto expanded = expandVideoPaths(paths, vendor, stop);
        if (expanded.size() == 1)
            return CaptureSource::open(expanded.front(), vendor, stop, index_variable_rate);

        auto impl = std::make_unique<Impl>();
        impl->index_variable_rate = index_variable_rate;
        impl->initVideos(expanded, expanded.front(), vendor, nullptr, stop);
        return std::shared_ptr<CaptureSource>(new CaptureSource(std::move(impl)));
    }

    CaptureSourceKind CaptureSource::kind() const noexcept { return impl_->kind; }
    const std::filesystem::path& CaptureSource::path() const noexcept { return impl_->path; }
    const std::string& CaptureSource::metadataJson() const noexcept { return impl_->metadata_json; }

    void CaptureSource::validatePackedCalibration(const std::filesystem::path& path) const {
        if (!impl_->packed_fisheye)
            throw std::invalid_argument(LOC("capture.packed_bad_source"));
        RecordingMetadata metadata;
        metadata.report = nlohmann::json::parse(impl_->metadata_json);
        metadata.packed_fisheye = impl_->packed_fisheye;
        const int lens_width = metadata.report.at("video_tracks").front().at("width").get<int>();
        (void)loadRecordingRigConfiguration(metadata, path, lens_width);
    }
    void CaptureSource::validateSplitVideoSources() const {
        for (const auto& [path, split] : impl_->split_video_tracks)
            Impl::validateSplitVideoSource(split);
    }

    double CaptureSource::duration() const noexcept { return impl_->duration_s; }
    size_t CaptureSource::lensCount() const noexcept { return impl_->lenses.size(); }
    const std::vector<CaptureLensInfo>& CaptureSource::lenses() const noexcept { return impl_->lenses; }
    size_t CaptureSource::clipCount() const noexcept { return impl_->clips.size(); }
    const std::vector<CaptureClipInfo>& CaptureSource::clips() const noexcept { return impl_->clips; }
    std::vector<std::filesystem::path> CaptureSource::videoPaths() const {
        std::vector<std::filesystem::path> out;
        out.reserve(impl_->clips.size());
        for (const auto& c : impl_->clips)
            out.push_back(c.path);
        return out;
    }
    size_t CaptureSource::clipIndexForFrame(const size_t frame_index) const noexcept {
        if (impl_->clips.size() <= 1)
            return 0;
        for (size_t i = 0; i < impl_->clips.size(); ++i) {
            const auto& c = impl_->clips[i];
            if (frame_index < c.start_frame + c.frame_count)
                return i;
        }
        return impl_->clips.size() - 1;
    }
    size_t CaptureSource::clipIndexForTime(const double time_s) const noexcept {
        if (impl_->clips.size() <= 1)
            return 0;
        for (size_t i = 0; i + 1 < impl_->clips.size(); ++i) {
            if (time_s < impl_->clips[i + 1].start_time)
                return i;
        }
        return impl_->clips.size() - 1;
    }
    uint64_t CaptureSource::startTimeNs() const noexcept { return impl_->start_time_ns; }

    size_t CaptureSource::frameCount(const size_t lens) const noexcept {
        return lens < impl_->frame_times.size() ? impl_->frame_times[lens].size() : 0;
    }

    double CaptureSource::frameTime(const size_t lens, const size_t frame_index) const noexcept {
        if (lens >= impl_->frame_times.size() || frame_index >= impl_->frame_times[lens].size())
            return 0.0;
        return impl_->frame_times[lens][frame_index];
    }

    const std::vector<double>& CaptureSource::frameTimes(const size_t lens) const noexcept {
        static const std::vector<double> kEmpty;
        return lens < impl_->frame_times.size() ? impl_->frame_times[lens] : kEmpty;
    }

    std::span<const double> CaptureSource::panoramaFrameTimes(const std::filesystem::path& path,
                                                              const int stream_index) const {
        if (impl_->clips.size() != 1 || !impl_->clips.front().exact_video_times)
            return {};
        const auto& clip = impl_->clips.front();
        if (clip.stream_indices.size() != 1 || clip.stream_indices.front() != stream_index)
            return {};
        const auto cached = impl_->video_probes.find(clip.path);
        std::error_code ec;
        if (cached == impl_->video_probes.end() || !core::native_fs::equivalent(path, clip.path, ec) ||
            Impl::videoStamp(path) != std::optional{cached->second->stamp})
            return {};
        return frameTimes();
    }

    size_t CaptureSource::nearestFrame(const size_t lens, const double time_s) const noexcept {
        return io::nearestCaptureFrame(frameTimes(lens), time_s);
    }

    double CaptureSource::captureTime(const uint64_t raw_timestamp_ns) const noexcept {
        if (raw_timestamp_ns <= impl_->start_time_ns)
            return 0.0;
        return double(raw_timestamp_ns - impl_->start_time_ns) * 1e-9;
    }

    std::filesystem::path CaptureSource::imageFramePath(const size_t lens, const size_t frame_index) const {
        if (!impl_->image_seq || lens >= impl_->image_seq->tracks.size())
            return {};
        const auto& paths = impl_->image_seq->tracks[lens].image_paths;
        return frame_index < paths.size() ? paths[frame_index] : std::filesystem::path{};
    }

    std::vector<uint8_t> CaptureSource::readEncoded(const size_t lens, const size_t frame_index) const {
        if (impl_->kind == CaptureSourceKind::TersusMcap) {
            if (impl_->rosbag_reader && lens < impl_->rosbag_channels.size()) {
                Ros1CompressedImage img;
                if (!impl_->rosbag_reader->readCompressedImage(impl_->rosbag_channels[lens], frame_index, img))
                    return {};
                return std::move(img.data);
            }
            if (!impl_->mcap_reader || lens >= impl_->mcap_channels.size())
                return {};
            Ros1CompressedImage img;
            if (!impl_->mcap_reader->readCompressedImage(impl_->mcap_channels[lens], frame_index, img))
                return {};
            return std::move(img.data);
        }
        if (const auto path = imageFramePath(lens, frame_index); !path.empty()) {
            std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
            if (!in)
                return {};
            const auto sz = in.tellg();
            if (sz <= 0)
                return {};
            std::vector<uint8_t> buf(static_cast<size_t>(sz));
            in.seekg(0, std::ios::beg);
            in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            if (!in)
                return {};
            return buf;
        }
        return {};
    }

    void CaptureSource::setColorOptions(io::video::VideoColorOptions color) {
        io::video::validateVideoColorOptions(color);
        std::lock_guard lock(impl_->video_mutex);
        if (impl_->color_options == color)
            return;
        impl_->color_options = std::move(color);
        // Changing another clip's colors keeps the open preview.
        if (impl_->playback && impl_->playback_clip_index < impl_->clips.size() &&
            impl_->color_options.forPath(impl_->clips[impl_->playback_clip_index].path) == impl_->playback_color)
            return;
        impl_->playback.reset();
        impl_->playback_clip_index = std::numeric_limits<size_t>::max();
        impl_->playback_preview_frame.reset();
    }

    io::video::VideoColorOptions CaptureSource::colorOptions() const {
        std::lock_guard lock(impl_->video_mutex);
        return impl_->color_options;
    }

    core::Tensor CaptureSource::readPreview(const size_t lens, const size_t frame_index, const int max_dim,
                                            const std::optional<io::video::VideoColorOptions> color) const {
        const int dim = std::max(32, max_dim);
        if (impl_->kind == CaptureSourceKind::TersusMcap) {
            const auto bytes = readEncoded(lens, frame_index);
            if (bytes.empty())
                return {};
            auto [ptr, w, h, c] = core::load_image_dct_preview_from_memory(bytes.data(), bytes.size(), dim);
            if (!ptr || w <= 0 || h <= 0 || c < 3) {
                if (ptr)
                    core::free_image(ptr);
                return {};
            }
            auto out = core::Tensor::empty({size_t(h), size_t(w), 3}, core::Device::CPU, core::DataType::UInt8);
            if (c == 3) {
                std::memcpy(out.ptr<uint8_t>(), ptr, size_t(w) * size_t(h) * 3);
            } else {
                uint8_t* dst = out.ptr<uint8_t>();
                for (size_t i = 0, n = size_t(w) * size_t(h); i < n; ++i) {
                    dst[3 * i + 0] = ptr[size_t(c) * i + 0];
                    dst[3 * i + 1] = ptr[size_t(c) * i + 1];
                    dst[3 * i + 2] = ptr[size_t(c) * i + 2];
                }
            }
            core::free_image(ptr);
            return out;
        }

        if (const auto path = imageFramePath(lens, frame_index); !path.empty()) {
            auto [ptr, w, h, c] = core::load_image_dct_preview(path, dim);
            if (!ptr || w <= 0 || h <= 0 || c < 3) {
                if (ptr)
                    core::free_image(ptr);
                return {};
            }
            auto out = core::Tensor::empty({size_t(h), size_t(w), 3}, core::Device::CPU, core::DataType::UInt8);
            std::memcpy(out.ptr<uint8_t>(), ptr, size_t(w) * size_t(h) * 3);
            core::free_image(ptr);
            return out;
        }

        if (impl_->vi_mcap && lens < impl_->vi_mcap->camera_count) {
            return decodeViMcapPreviewFrame(*impl_->vi_mcap, lens, frame_index, dim);
        }

        // Video random seek via RecordingPlayback (reused lazily across scrubs, switching clip on demand).
        if (impl_->kind == CaptureSourceKind::Video && lens < 2 && !impl_->clips.empty()) {
            const size_t clip_idx = clipIndexForFrame(frame_index);
            const auto& clip = impl_->clips[clip_idx];
            const size_t local_frame = frame_index >= clip.start_frame ? (frame_index - clip.start_frame) : 0;
            const double target_t = clip.exact_video_times ? frameTime(lens, frame_index) - clip.start_time
                                                           : double(local_frame) / std::max(1e-3, clip.fps);
            std::lock_guard lock(impl_->video_mutex);
            const auto effective_color = color.value_or(impl_->color_options).forPath(clip.path);
            if (!impl_->playback || impl_->video_playback_width != dim || impl_->playback_clip_index != clip_idx ||
                impl_->playback_color != effective_color) {
                impl_->playback = std::make_unique<RecordingPlayback>();
                impl_->playback->open(clip.path, impl_->video_vendor, dim, false, impl_->packed_fisheye,
                                      impl_->assume_equirectangular, effective_color,
                                      impl_->resolvedColorTable(effective_color), clip.exact_video_times);
                impl_->video_playback_width = dim;
                impl_->playback_clip_index = clip_idx;
                impl_->playback_color = effective_color;
                impl_->playback_preview_frame.reset();
            }
            if (impl_->playback_preview_frame == local_frame)
                return impl_->playback->snapshot()->preview[lens];
            impl_->playback_preview_frame.reset();
            const uint64_t before_rev = impl_->playback->snapshot()->revision;
            impl_->playback->seek(target_t);
            // An exact preview near the end can require decoding a full GOP.
            const auto deadline = Clock::now() + std::chrono::seconds(2);
            while (Clock::now() < deadline) {
                const auto snap = impl_->playback->snapshot();
                if (snap->revision != before_rev && !snap->loading &&
                    !impl_->playback->hasPendingSeek(snap->revision)) {
                    if (!snap->error.empty())
                        return {};
                    if (snap->preview[lens].is_valid()) {
                        impl_->playback_preview_frame = local_frame;
                        return snap->preview[lens];
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        return {};
    }

    const std::optional<CaptureOdometryData>& CaptureSource::odometry() const noexcept {
        return impl_->odometry;
    }

    bool CaptureSource::hasPreviewPointCloud() const noexcept {
        return !impl_->preview_cloud_path.empty();
    }

    std::filesystem::path CaptureSource::previewPointCloudPath() const noexcept {
        return impl_->preview_cloud_path;
    }

    std::pair<core::Tensor, core::Tensor> CaptureSource::loadPreviewPointCloud(const int keep_every) const {
        if (impl_->preview_cloud_path.empty())
            return {};
        auto cloud = io::loadTersusPreviewCloud(impl_->preview_cloud_path, keep_every);
        return {std::move(cloud.positions), std::move(cloud.colors)};
    }

    std::vector<double> CaptureSource::computeSharpness(const size_t lens, const int max_dim, int stride,
                                                        size_t first, size_t stop) const {
        stride = std::max(1, stride);
        stop = std::min(stop, frameCount(lens));
        first = std::min(first, stop);
        const size_t n = stop - first;
        std::vector<double> scores(n, std::numeric_limits<double>::quiet_NaN());
        if (n == 0)
            return scores;
        if (impl_->kind == CaptureSourceKind::Video) {
            for (size_t i = 0; i < n; i += size_t(stride))
                scores[i] = frameSharpnessScore(readPreview(lens, first + i, max_dim));
            return scores;
        }
        std::vector<size_t> indices;
        indices.reserve((n + size_t(stride) - 1) / size_t(stride));
        for (size_t i = 0; i < n; i += size_t(stride))
            indices.push_back(i);
        tbb::parallel_for(size_t(0), indices.size(), [&](const size_t k) {
            const size_t idx = indices[k];
            scores[idx] = frameSharpnessScore(readPreview(lens, first + idx, max_dim));
        });
        return scores;
    }

    std::array<core::Tensor, 2> CaptureSource::estimateRimOccluders(const int max_dim, const int num_samples) const {
        std::array<core::Tensor, 2> masks;
        const size_t lc = std::min<size_t>(2, impl_->lenses.size());
        size_t max_fc = 0;
        for (size_t l = 0; l < lc; ++l)
            max_fc = std::max(max_fc, frameCount(l));
        if (lc == 0 || max_fc < 10)
            return masks;

        const int count = std::min<int>(std::max(1, num_samples), static_cast<int>(max_fc));
        std::array<std::vector<core::Tensor>, 2> previews;
        for (size_t l = 0; l < lc; ++l)
            previews[l].reserve(size_t(count));
        // Read active lenses at each sample step together so dual-lens MCAP/bag frames share chunk cache hits.
        for (int k = 0; k < count; ++k) {
            for (size_t l = 0; l < lc; ++l) {
                const size_t lfc = frameCount(l);
                if (lfc < 10)
                    continue;
                const size_t l_count = std::min<size_t>(size_t(count), lfc);
                if (size_t(k) >= l_count)
                    continue;
                const size_t idx =
                    l_count > 1 ? static_cast<size_t>(std::llround(double(k) * double(lfc - 1) / double(l_count - 1)))
                                : 0;
                auto img = readPreview(l, std::min(idx, lfc - 1), max_dim);
                if (img.is_valid() && img.ndim() == 3 && img.shape()[2] >= 3)
                    previews[l].push_back(img.cpu().contiguous());
            }
        }

        for (size_t l = 0; l < lc; ++l) {
            const auto& L = impl_->lenses[l];
            if (previews[l].size() < 10 || L.width <= 0 || L.height <= 0)
                continue;
            const int lh = static_cast<int>(previews[l][0].shape()[0]);
            const int lw = static_cast<int>(previews[l][0].shape()[1]);
            const size_t n_px = static_cast<size_t>(lh) * size_t(lw);
            const size_t m = previews[l].size();
            const double cxl = L.cx * double(lw) / double(L.width);
            const double cyl = L.cy * double(lh) / double(L.height);
            const double max_r = L.circle_radius_fraction * double(std::min(lw, lh));
            const double min_r = 0.28 * double(std::min(lw, lh));

            std::vector<uint8_t> occ(n_px, 0);
            std::vector<uint8_t> keep(n_px, 0);
            std::vector<float> lums(m);
            const int y_min = static_cast<int>(0.32 * lh);
            const int y_mid = static_cast<int>(0.45 * lh);
            const int x_lo = static_cast<int>(0.16 * lw);
            const int x_hi = static_cast<int>(0.84 * lw);

            for (int y = y_min; y < lh; ++y) {
                for (int x = 0; x < lw; ++x) {
                    if (y < y_mid && x >= x_lo && x < x_hi)
                        continue;
                    const double r = std::hypot(double(x) - cxl, double(y) - cyl);
                    if (r > max_r || r < min_r)
                        continue;
                    double sum = 0.0;
                    for (size_t s = 0; s < m; ++s) {
                        const uint8_t* p = previews[l][s].ptr<uint8_t>() + (static_cast<size_t>(y) * lw + x) * 3;
                        const float lum = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
                        lums[s] = lum;
                        sum += lum;
                    }
                    const double mean = sum / double(m);
                    double var = 0.0;
                    for (const float lum : lums)
                        var += (lum - mean) * (lum - mean);
                    const double sd = std::sqrt(var / double(m));
                    const size_t p75_idx = (m * 3) / 4;
                    std::nth_element(lums.begin(), lums.begin() + p75_idx, lums.end());
                    if (lums[p75_idx] < 32.0f && sd < 14.0) {
                        const size_t idx = static_cast<size_t>(y) * lw + x;
                        occ[idx] = 1;
                        if (r >= max_r - 8.0)
                            keep[idx] = 1;
                    }
                }
            }

            std::vector<size_t> queue;
            queue.reserve(n_px / 8);
            for (size_t i = 0; i < n_px; ++i) {
                if (keep[i])
                    queue.push_back(i);
            }
            for (size_t head = 0; head < queue.size(); ++head) {
                const size_t cur = queue[head];
                const int cx_i = static_cast<int>(cur % lw);
                const int cy_i = static_cast<int>(cur / lw);
                constexpr int kDx[4] = {-1, 1, 0, 0};
                constexpr int kDy[4] = {0, 0, -1, 1};
                for (int k = 0; k < 4; ++k) {
                    const int nx = cx_i + kDx[k];
                    const int ny = cy_i + kDy[k];
                    if (nx < 0 || nx >= lw || ny < y_min || ny >= lh)
                        continue;
                    const size_t nidx = static_cast<size_t>(ny) * lw + nx;
                    if (occ[nidx] && !keep[nidx]) {
                        keep[nidx] = 1;
                        queue.push_back(nidx);
                    }
                }
            }

            auto out_mask = core::Tensor::zeros({size_t(lh), size_t(lw)}, core::Device::CPU, core::DataType::UInt8);
            uint8_t* dst = out_mask.ptr<uint8_t>();
            for (int y = 0; y < lh; ++y) {
                for (int x = 0; x < lw; ++x) {
                    if (!keep[static_cast<size_t>(y) * lw + x])
                        continue;
                    for (int dy = -3; dy <= 3; ++dy) {
                        const int ny = y + dy;
                        if (ny < 0 || ny >= lh)
                            continue;
                        for (int dx = -3; dx <= 3; ++dx) {
                            const int nx = x + dx;
                            if (nx >= 0 && nx < lw)
                                dst[static_cast<size_t>(ny) * lw + nx] = 255;
                        }
                    }
                }
            }
            masks[l] = std::move(out_mask);
        }
        return masks;
    }

    std::vector<size_t> CaptureSource::selectFrames(const io::CaptureRange& range, const size_t lens) const {
        const auto& times = frameTimes(lens);
        std::vector<std::array<double, 3>> interp_pos;
        std::vector<double> interp_yaw;
        if (impl_->odometry && !impl_->odometry->times_s.empty() &&
            range.density == io::CaptureDensityMode::ByDistance) {
            const auto& od = *impl_->odometry;
            interp_pos.resize(times.size());
            interp_yaw.resize(times.size(), 0.0);
            for (size_t i = 0; i < times.size(); ++i) {
                const auto it = std::lower_bound(od.times_s.begin(), od.times_s.end(), times[i]);
                const size_t idx = it == od.times_s.end() ? (od.times_s.size() - 1)
                                                          : static_cast<size_t>(it - od.times_s.begin());
                interp_pos[i] = od.positions_world[idx];
                interp_yaw[i] = od.yaws_rad[idx];
            }
        }

        if (range.clip_density.empty())
            return range.selectFrameIndices(times, interp_pos, interp_yaw);

        const auto isSupportedClipDensityMode = [](const io::CaptureDensityMode mode) noexcept {
            return mode == io::CaptureDensityMode::All ||
                   mode == io::CaptureDensityMode::EveryNth ||
                   mode == io::CaptureDensityMode::Fps;
        };
        if (impl_->kind != CaptureSourceKind::Video || clips().empty() ||
            !isSupportedClipDensityMode(range.density)) {
            throw std::invalid_argument("Clip density requires a video capture with interval or FPS sampling");
        }
        size_t previous = SIZE_MAX;
        for (const auto& [first, mode] : range.clip_density) {
            if (first >= frameCount(0) ||
                clips()[clipIndexForFrame(first)].start_frame != first ||
                (previous != SIZE_MAX && first <= previous) ||
                !isSupportedClipDensityMode(mode)) {
                throw std::invalid_argument("Invalid clip density override");
            }
            previous = first;
        }

        auto clip_range = range;
        clip_range.clip_density.clear();
        clip_range.clip_density_param.clear();
        std::vector<size_t> selected;
        for (const auto& clip : clips()) {
            const size_t first = std::min(clip.start_frame, times.size());
            const size_t count = std::min(clip.frame_count, times.size() - first);
            const auto [clip_mode, clip_param] = range.resolvedClipDensity(first);
            clip_range.density = clip_mode;
            if (clip_mode == io::CaptureDensityMode::EveryNth)
                clip_range.every_n = std::max(1, static_cast<int>(std::llround(clip_param)));
            else if (clip_mode == io::CaptureDensityMode::Fps)
                clip_range.target_fps = std::max(1e-3, clip_param);
            for (const size_t index : clip_range.selectFrameIndices(std::span(times).subspan(first, count)))
                selected.push_back(first + index);
        }
        return selected;
    }

    CaptureExportResult CaptureSource::exportFrames(
        const io::CaptureRange& range,
        const std::filesystem::path& output_dir,
        const std::string& format,
        const int jpeg_quality,
        const std::function<void(size_t, size_t)>& progress,
        const std::function<bool()>& cancel,
        const std::optional<io::video::VideoColorOptions> color,
        const bool require_complete,
        const CaptureMaskSpec* masks) const {
        const io::video::VideoColorOptions resolved_color = color.value_or(colorOptions());
        io::video::validateVideoColorOptions(resolved_color);
        CaptureExportResult res;
        res.output_dir = output_dir;

        const size_t nlenses = std::max<size_t>(1, lensCount());
        size_t done = 0;
        const auto images = preprocessing::video_frames_directory(output_dir, masks != nullptr);
        const auto make_output_directories = [&] {
            core::native_fs::create_directories(images);
            if (masks)
                core::native_fs::create_directories(preprocessing::video_mask_path(output_dir, {}).parent_path());
        };
        std::vector<core::Tensor> circles(masks ? nlenses : 0);
        const auto write_mask = [&](const size_t lens, const uint64_t frame,
                                    const std::filesystem::path& path, const int w, const int h) {
            auto& base = circles.at(lens);
            if (masks->enable_lens_circle && lens < lenses().size() && lenses()[lens].is_fisheye &&
                (!base.is_valid() || base.shape()[0] != h || base.shape()[1] != w)) {
                const auto& optics = lenses()[lens];
                const double cx = optics.width > 0 ? optics.cx * w / optics.width : w * 0.5;
                const double cy = optics.height > 0 ? optics.cy * h / optics.height : h * 0.5;
                base = buildFisheyeCircleMask(w, h, cx, cy, masks->effectiveCircleRadiusFraction(lens, optics.circle_radius_fraction));
            }
            auto valid = masks->composeNativeValidMask(lens, frame, w, h, base);
            if (!valid.is_valid())
                valid = core::Tensor::full({static_cast<size_t>(h), static_cast<size_t>(w)},
                                           255.0f, core::Device::CPU, core::DataType::UInt8);
            if (!core::save_png(path, valid.ptr<uint8_t>(), w, h, 1, 8, 1))
                throw std::runtime_error(std::format("{} {}", LOC("image_preview.sam_write_failed"), core::path_to_utf8(path)));
        };

        const auto write_pair = [&](const std::filesystem::path& image, const auto& write_image,
                                    const auto& write_sidecar) {
            if (!masks) {
                write_image();
                return;
            }
            const auto mask = preprocessing::video_mask_path(output_dir, image.filename());
            if (core::native_fs::exists(image) || core::native_fs::exists(mask))
                throw std::runtime_error(std::string(LOC("video_extractor.batch_existing_output")) + ": " + core::path_to_utf8(image));
            try {
                write_image();
                write_sidecar(mask);
            } catch (...) {
                std::error_code cleanup_error;
                core::native_fs::remove(mask, cleanup_error);
                if (cleanup_error)
                    LOG_WARN("Cannot remove partial mask '{}': {}", core::path_to_utf8(mask), cleanup_error.message());
                core::native_fs::remove(image, cleanup_error);
                if (cleanup_error)
                    LOG_WARN("Cannot remove partial image '{}': {}", core::path_to_utf8(image), cleanup_error.message());
                throw;
            }
        };

        if (impl_->kind == CaptureSourceKind::Video && !impl_->clips.empty()) {
            const auto selected = selectFrames(range, 0);
            if (require_complete && selected.empty())
                return res;
            const auto& times = frameTimes(0);
            if (times.empty()) {
                core::native_fs::create_directories(output_dir);
                return res;
            }
            if (require_complete) {
                for (size_t l = 0; l < nlenses; ++l) {
                    if (selected.back() >= frameCount(l))
                        throw std::runtime_error(std::format("{} ({}/{})", LOC("capture.err_export_read_frame"), selected.back(), l + 1));
                }
            }
            const size_t total = selected.size() * nlenses;
            const bool multi_clip = impl_->clips.size() > 1;
            const std::string ext = (format == "png" || format == "PNG") ? ".png" : ".jpg";
            std::vector<std::vector<size_t>> by_clip(impl_->clips.size());
            for (const size_t fi : selected)
                by_clip[clipIndexForFrame(fi)].push_back(fi);

            // Validate every selected split recording before creating any output.
            for (size_t ci = 0; ci < impl_->clips.size(); ++ci) {
                if (cancel && cancel())
                    return res;
                if (by_clip[ci].empty())
                    continue;
                const auto split = impl_->split_video_tracks.find(impl_->clips[ci].path);
                if (split != impl_->split_video_tracks.end())
                    Impl::validateSplitVideoSource(split->second);
            }
            make_output_directories();
            const auto export_resolved_colors = impl_->resolvedColorTable(resolved_color);

            for (size_t ci = 0; ci < impl_->clips.size(); ++ci) {
                if (by_clip[ci].empty() || (cancel && cancel()))
                    continue;
                const auto& clip = impl_->clips[ci];
                const auto write_frame = [&](const uint64_t fid, const size_t lens, const core::Tensor& rgb) {
                    std::string fname;
                    if (multi_clip) {
                        fname = nlenses > 1
                                    ? std::format("clip{:02}_frame_{:06}_lens{}{}", ci, fid, lens + 1, ext)
                                    : std::format("clip{:02}_frame_{:06}{}", ci, fid, ext);
                    } else {
                        fname = nlenses > 1
                                    ? std::format("frame_{:06}_lens{}{}", fid, lens + 1, ext)
                                    : std::format("frame_{:06}{}", fid, ext);
                    }
                    const auto image = images / fname;
                    write_pair(image, [&] { core::save_image_u8(image, rgb, jpeg_quality); }, [&](const auto& mask) { write_mask(lens, fid, mask, static_cast<int>(rgb.shape()[1]), static_cast<int>(rgb.shape()[0])); });
                    ++res.written_frames;
                    ++done;
                    if (progress)
                        progress(done, total);
                };
                const auto split = impl_->split_video_tracks.find(clip.path);
                if (split != impl_->split_video_tracks.end() && split->second.paired_probe) {
                    RigVideoOptions options;
                    options.processing_width_per_camera = 0;
                    options.decoding.retain_cpu_preview = false;
                    options.decoding.read_motion_metadata = false;
                    options.decoding.color = resolved_color;
                    options.decoding.resolved_colors = export_resolved_colors;
                    configureRecordingRigInputs(options, split->second.paired_probe->metadata, clip.path);
                    RigVideo reader(std::move(options));
                    RigVideoFrame pair;
                    double previous_time = 0.0;
                    const double half_period = 0.5 / std::max(1e-3, clip.fps);
                    for (const size_t frame : by_clip[ci]) {
                        if (cancel && cancel())
                            break;
                        const double target = frameTime(0, frame) - clip.start_time;
                        const double minimum = std::max(0.0, target - std::min(0.002, half_period));
                        if (minimum - previous_time > 1.5)
                            reader.seek(minimum);
                        if (!reader.next(pair, minimum) || std::abs(pair.timestamp - target) >= half_period)
                            throw std::runtime_error(LOC("capture.err_insv_frame_pair"));
                        previous_time = pair.timestamp;
                        for (size_t lens = 0; lens < pair.cameras.size(); ++lens)
                            write_frame(frame, lens, pair.cameras[lens].rgb);
                    }
                    continue;
                }
                const auto probe = impl_->video_probes.find(clip.path);
                const bool panorama = impl_->assume_equirectangular ||
                                      (probe != impl_->video_probes.end() &&
                                       probe->second->metadata.report.value("equirectangular_tracking", false));
                const size_t stream_count = impl_->packed_fisheye ? 1 : nlenses;
                for (size_t l = 0; l < stream_count; ++l) {
                    if (cancel && cancel())
                        return res;
                    std::vector<NativeFrameRequest> reqs;
                    reqs.reserve(by_clip[ci].size());
                    for (const size_t fi : by_clip[ci]) {
                        if (fi < frameCount(l)) {
                            const size_t local_frame = fi >= clip.start_frame ? (fi - clip.start_frame) : 0;
                            const double local_t = clip.exact_video_times ? frameTime(l, fi) - clip.start_time
                                                                          : double(local_frame) / std::max(1e-3, clip.fps);
                            reqs.push_back({uint64_t(fi), local_t, std::numeric_limits<int64_t>::min(),
                                            clip.exact_video_times, panorama});
                        }
                    }
                    const int clip_stream =
                        l < clip.stream_indices.size() ? clip.stream_indices[l]
                                                       : (l < impl_->video_stream_indices.size() ? impl_->video_stream_indices[l] : -1);
                    const std::optional<int> stream_opt =
                        clip_stream >= 0 ? std::optional<int>(clip_stream) : std::nullopt;
                    if (reqs.empty())
                        continue;
                    const size_t expected = done + reqs.size() * (impl_->packed_fisheye ? nlenses : 1);
                    std::stop_source stop;
                    extractNativeVideoFrames(
                        clip.path, stream_opt, VideoColorMatrix::SoftwareDefault, std::move(reqs),
                        [&](uint64_t fid, const core::Tensor& rgb) {
                            if (cancel && cancel()) {
                                stop.request_stop();
                                return;
                            }
                            if (!impl_->packed_fisheye) {
                                write_frame(fid, l, rgb);
                                return;
                            }
                            const auto& packed = *impl_->packed_fisheye;
                            const auto views = splitPackedFisheye(rgb, packed.layout, packed.reverse_lenses);
                            for (size_t lens = 0; lens < nlenses; ++lens)
                                write_frame(fid, lens, views[lens].contiguous());
                        },
                        stop.get_token(), false, false, resolved_color, export_resolved_colors);
                    if (require_complete && done != expected && !(cancel && cancel()))
                        throw std::runtime_error(std::format("{} ({})", LOC("capture.err_export_incomplete"), l + 1));
                }
            }
            return res;
        }

        std::vector<std::vector<size_t>> selected_per_lens(nlenses);
        size_t total = 0;
        size_t max_selected_len = 0;
        for (size_t l = 0; l < nlenses; ++l) {
            if (frameCount(l) == 0)
                continue;
            selected_per_lens[l] = selectFrames(range, l);
            total += selected_per_lens[l].size();
            max_selected_len = std::max(max_selected_len, selected_per_lens[l].size());
        }
        if (require_complete && total == 0)
            return res;
        make_output_directories();
        const bool want_png = (format == "png" || format == "PNG");
        for (size_t k = 0; k < max_selected_len; ++k) {
            if (cancel && cancel())
                break;
            for (size_t l = 0; l < nlenses; ++l) {
                if (k >= selected_per_lens[l].size())
                    continue;
                const size_t fi = selected_per_lens[l][k];
                if (fi >= frameCount(l))
                    continue;
                const auto encoded = readEncoded(l, fi);
                if (encoded.empty()) {
                    if (require_complete)
                        throw std::runtime_error(std::format("{} ({}/{})", LOC("capture.err_export_read_frame"), fi, l + 1));
                    continue;
                }
                const auto fname = nlenses > 1
                                       ? std::format("rig_{:06}_lens{}{}", fi, l + 1, want_png ? ".png" : ".jpg")
                                       : std::format("frame_{:06}{}", fi, want_png ? ".png" : ".jpg");
                const auto out_path = images / fname;
                const bool is_raw_jpeg = encoded.size() >= 2 && encoded[0] == 0xFF && encoded[1] == 0xD8;
                if (!want_png && impl_->kind == CaptureSourceKind::TersusMcap && is_raw_jpeg) {
                    write_pair(out_path, [&] {
                        std::ofstream out(lfs::core::native_fs::native_path(out_path), std::ios::binary);
                        out.write(reinterpret_cast<const char*>(encoded.data()),
                                  static_cast<std::streamsize>(encoded.size()));
                        out.close();
                        if (!out)
                            throw std::runtime_error("Cannot write exported frame: " + core::path_to_utf8(out_path)); }, [&](const auto& mask) {
                        const auto [w, h, channels] = core::probe_image_info(out_path);
                        write_mask(l, fi, mask, w, h); });
                } else {
                    auto [ptr, w, h, c] = core::load_image_from_memory(encoded.data(), encoded.size());
                    if (ptr && w > 0 && h > 0 && c >= 3) {
                        auto t = core::Tensor::empty({size_t(h), size_t(w), 3}, core::Device::CPU, core::DataType::UInt8);
                        if (c == 3) {
                            std::memcpy(t.ptr<uint8_t>(), ptr, size_t(w) * size_t(h) * 3);
                        } else {
                            uint8_t* dst = t.ptr<uint8_t>();
                            for (size_t i = 0, n = size_t(w) * size_t(h); i < n; ++i) {
                                dst[3 * i + 0] = ptr[size_t(c) * i + 0];
                                dst[3 * i + 1] = ptr[size_t(c) * i + 1];
                                dst[3 * i + 2] = ptr[size_t(c) * i + 2];
                            }
                        }
                        core::free_image(ptr);
                        write_pair(out_path, [&] { core::save_image_u8(out_path, t, jpeg_quality); }, [&](const auto& mask) { write_mask(l, fi, mask, w, h); });
                    } else {
                        if (ptr)
                            core::free_image(ptr);
                        if (require_complete)
                            throw std::runtime_error(std::format("{} ({}/{})", LOC("capture.err_export_read_frame"), fi, l + 1));
                        continue;
                    }
                }
                ++res.written_frames;
                ++done;
                if (progress)
                    progress(done, total);
            }
        }
        return res;
    }

    // ------------------------------------------------------------------ CaptureMaskRangeJob

    struct CaptureMaskRangeJob::Impl {
        mutable std::mutex mutex;
        std::atomic<bool> cancel_flag{false};
        std::stop_source video_stop;
        std::thread worker;

        size_t lens = 0;
        CaptureMaskJobStatus status;
        std::vector<CaptureMaskFrameCoverage> coverage;
        std::unordered_map<uint64_t, core::Tensor> preview_masks;
        std::unordered_map<uint64_t, std::filesystem::path> mask_paths;
        std::filesystem::path staging_frames_dir;
        std::filesystem::path owned_work_root;
        bool discard_cancelled_masks = false;
    };

    CaptureMaskRangeJob::CaptureMaskRangeJob() : impl_(std::make_unique<Impl>()) {}
    CaptureMaskRangeJob::~CaptureMaskRangeJob() {
        const bool discarded = impl_->cancel_flag.exchange(true, std::memory_order_acq_rel);
        impl_->video_stop.request_stop();
        wait();
        // Keep the worker's owner alive through join, then use its final status.
        if (impl_->discard_cancelled_masks &&
            (discarded || impl_->status.cancelled || !impl_->status.error.empty()))
            removeDirQuietly(impl_->owned_work_root);
        else
            removeDirQuietly(impl_->staging_frames_dir);
    }

    void CaptureMaskRangeJob::cancel() {
        impl_->cancel_flag.store(true, std::memory_order_release);
        impl_->video_stop.request_stop();
    }

    void CaptureMaskRangeJob::wait() {
        if (impl_->worker.joinable())
            impl_->worker.join();
    }

    size_t CaptureMaskRangeJob::lens() const noexcept { return impl_->lens; }

    CaptureMaskJobStatus CaptureMaskRangeJob::status() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->status;
    }

    std::vector<CaptureMaskFrameCoverage> CaptureMaskRangeJob::coverage() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->coverage;
    }

    core::Tensor CaptureMaskRangeJob::previewMask(const uint64_t source_frame) const {
        std::lock_guard lock(impl_->mutex);
        const auto it = impl_->preview_masks.find(source_frame);
        return it != impl_->preview_masks.end() ? it->second : core::Tensor{};
    }

    std::unordered_map<uint64_t, core::Tensor> CaptureMaskRangeJob::allPreviewMasks() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->preview_masks;
    }

    std::unordered_map<uint64_t, std::filesystem::path> CaptureMaskRangeJob::allMaskPaths() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->mask_paths;
    }

    void CaptureMaskRangeJob::populateMaskSpec(CaptureMaskSpec& spec) const {
        std::lock_guard lock(impl_->mutex);
        if (impl_->lens >= 2)
            return;
        for (const auto& [src_idx, t] : impl_->preview_masks) {
            if (t.is_valid())
                spec.frame_valid_masks[impl_->lens][src_idx] = {t};
        }
        for (const auto& [src_idx, p] : impl_->mask_paths) {
            if (!p.empty())
                spec.frame_mask_paths[impl_->lens][src_idx] = p;
        }
    }

    void CaptureMaskRangeJob::start(std::shared_ptr<const CaptureSource> source,
                                    io::CaptureRange range,
                                    CaptureMaskRangeRequest request) {
        if (!source)
            throw std::invalid_argument("CaptureMaskRangeJob: null source");
        if (request.lens >= source->lensCount())
            throw std::invalid_argument("CaptureMaskRangeJob: invalid lens index");
        const io::video::VideoColorOptions effective_color =
            request.color.value_or(source->colorOptions());
        io::video::validateVideoColorOptions(effective_color);
        request.color = effective_color;
        const auto resolved_colors = source->impl_->resolvedColorTable(effective_color);

        if (request.reviewed_border_offset &&
            (!request.seed_mask.is_valid() || request.seed_mask.ndim() != 4 ||
             request.seed_mask.size(0) != 1 || request.seed_mask.size(1) != 1 ||
             request.seed_mask.size(2) == 0 || request.seed_mask.size(3) == 0 ||
             *request.reviewed_border_offset < -6 || *request.reviewed_border_offset > 6))
            throw std::invalid_argument("CaptureMaskRangeJob: invalid reviewed mask seed or border");

        impl_->lens = request.lens;
        impl_->discard_cancelled_masks = request.reviewed_border_offset.has_value();
        impl_->cancel_flag.store(false, std::memory_order_release);
        impl_->video_stop = std::stop_source{};
        {
            std::lock_guard lock(impl_->mutex);
            impl_->status = {};
            impl_->status.running = true;
            impl_->status.stage = "preparing";
            impl_->coverage.clear();
            impl_->preview_masks.clear();
            impl_->mask_paths.clear();
        }

        impl_->worker = std::thread([this, source = std::move(source), range = std::move(range),
                                     req = std::move(request),
                                     resolved_colors = std::move(resolved_colors)]() mutable {
            const auto t_start = Clock::now();
            std::filesystem::path work_root;
            std::filesystem::path frames_dir;
            std::filesystem::path masks_dir;

            auto fail = [&](const std::string& msg) {
                std::lock_guard lock(impl_->mutex);
                impl_->status.running = false;
                impl_->status.done = true;
                impl_->status.cancelled = impl_->cancel_flag.load(std::memory_order_acquire);
                impl_->status.stage = impl_->status.cancelled ? "cancelled" : "error";
                impl_->status.error = msg;
                impl_->status.wall_seconds = std::chrono::duration<double>(Clock::now() - t_start).count();
            };

            try {
                const auto& times = source->frameTimes(req.lens);
                if (times.empty()) {
                    fail("Capture source has no frames for the requested lens");
                    return;
                }

                if (req.reviewed_border_offset &&
                    (req.seed_source_frame >= times.size() || !range.isTimeKept(times[req.seed_source_frame], 1e-3) ||
                     (req.frame_window && (req.seed_source_frame < req.frame_window->first ||
                                           req.seed_source_frame > req.frame_window->second)))) {
                    fail("Reviewed mask seed is outside the selected capture range");
                    return;
                }
                auto selected = source->selectFrames(range, req.lens);
                if (req.frame_window) {
                    const auto [lo, hi] = *req.frame_window;
                    std::erase_if(selected, [&](const size_t idx) { return idx < lo || idx > hi; });
                }
                const bool emit_seed = !req.reviewed_border_offset ||
                                       std::find(selected.begin(), selected.end(), req.seed_source_frame) != selected.end();
                if (req.reviewed_border_offset && selected.empty()) {
                    fail("No frames selected in capture range for masking");
                    return;
                }
                // Always include the seed frame in the tracked sequence so the prompt index is valid.
                if (req.seed_source_frame < times.size() &&
                    std::find(selected.begin(), selected.end(), size_t(req.seed_source_frame)) == selected.end()) {
                    selected.push_back(size_t(req.seed_source_frame));
                    std::sort(selected.begin(), selected.end());
                }
                if (selected.empty()) {
                    fail("No frames selected in capture range for masking");
                    return;
                }

                if (!req.cache_dir.empty()) {
                    work_root = req.cache_dir / core::generate_uuid_v4().to_string();
                } else if (const auto paths = core::UserPaths::resolve()) {
                    work_root = paths->cacheDir() / "capture_masks" / core::generate_uuid_v4().to_string();
                } else {
                    work_root = core::native_fs::temp_directory_path() /
                                ("lfs_capture_masks_" + core::generate_uuid_v4().to_string());
                }
                impl_->owned_work_root = work_root;
                frames_dir = work_root / "frames";
                masks_dir = work_root / "masks";
                core::native_fs::create_directories(frames_dir);
                core::native_fs::create_directories(masks_dir);
                {
                    std::lock_guard lock(impl_->mutex);
                    impl_->staging_frames_dir = frames_dir;
                    impl_->status.stage = "staging";
                    impl_->status.total = selected.size();
                    impl_->status.completed = 0;
                    impl_->coverage.resize(selected.size());
                    for (size_t i = 0; i < selected.size(); ++i) {
                        impl_->coverage[i].source_frame = selected[i];
                        impl_->coverage[i].time_s = source->frameTime(req.lens, selected[i]);
                    }
                }

                const auto& lens_info = source->lenses()[req.lens];
                const int frame_w = lens_info.width;
                const int frame_h = lens_info.height;
                std::vector<preprocessing::VideoMaskFrame> vm_frames(selected.size());
                std::vector<core::Tensor> staged_rgb_cpu;
                bool use_in_memory_frames = false;

                int seed_seq_idx = 0;
                for (size_t seq_i = 0; seq_i < selected.size(); ++seq_i) {
                    if (selected[seq_i] == size_t(req.seed_source_frame))
                        seed_seq_idx = static_cast<int>(seq_i);
                }

                if (source->kind() == CaptureSourceKind::Video && !source->impl_->clips.empty() &&
                    req.lens < 2) {
                    constexpr size_t kInMemoryFrameBudgetBytes = size_t(384) << 20;
                    constexpr int kCaptureMaskStageMaxDim = 1024;
                    staged_rgb_cpu.resize(selected.size());
                    use_in_memory_frames = true;
                    size_t in_memory_bytes = 0;
                    size_t staged_done = 0;

                    auto store_video_frame = [&](const size_t seq_i, const size_t src_idx, core::Tensor prev) {
                        if (!prev.is_valid())
                            throw std::runtime_error("Failed decoding video frame " + std::to_string(src_idx));
                        prev = prev.device() == core::Device::CPU ? prev.contiguous()
                                                                  : prev.to(core::Device::CPU).contiguous();
                        const int fw = static_cast<int>(prev.shape()[1]);
                        const int fh = static_cast<int>(prev.shape()[0]);
                        std::filesystem::path img_path;
                        if (use_in_memory_frames && in_memory_bytes + prev.bytes() > kInMemoryFrameBudgetBytes) {
                            // Spill cached frames to disk once the sequence exceeds the RAM budget.
                            for (size_t k = 0; k < staged_rgb_cpu.size(); ++k) {
                                if (!staged_rgb_cpu[k].is_valid())
                                    continue;
                                const auto path = frames_dir / std::format("f_{:06}.jpg", selected[k]);
                                core::save_image_u8(path, staged_rgb_cpu[k], 95);
                                vm_frames[k].image_path = path;
                                staged_rgb_cpu[k] = {};
                            }
                            staged_rgb_cpu.clear();
                            use_in_memory_frames = false;
                            in_memory_bytes = 0;
                        }
                        if (use_in_memory_frames) {
                            in_memory_bytes += prev.bytes();
                            staged_rgb_cpu[seq_i] = std::move(prev);
                        } else {
                            img_path = frames_dir / std::format("f_{:06}.jpg", src_idx);
                            core::save_image_u8(img_path, prev, 95);
                        }
                        preprocessing::VideoMaskFrame vf;
                        vf.image_path = std::move(img_path);
                        vf.width = fw;
                        vf.height = fh;
                        vf.time_seconds = source->frameTime(req.lens, src_idx);
                        vm_frames[seq_i] = std::move(vf);
                        ++staged_done;
                        if ((staged_done % 16 == 0) || (staged_done == selected.size())) {
                            std::lock_guard lock(impl_->mutex);
                            impl_->status.completed = staged_done;
                            impl_->status.progress = 0.15 * double(staged_done) / double(selected.size());
                        }
                    };

                    const auto& impl = *source->impl_;
                    const bool apply_rotation = (source->lensCount() == 1 || impl.packed_fisheye.has_value());
                    std::vector<std::vector<std::pair<size_t, size_t>>> by_clip(impl.clips.size());
                    for (size_t seq_i = 0; seq_i < selected.size(); ++seq_i)
                        by_clip[source->clipIndexForFrame(selected[seq_i])].emplace_back(seq_i, selected[seq_i]);

                    const auto stop_token = impl_->video_stop.get_token();
                    for (size_t ci = 0; ci < impl.clips.size(); ++ci) {
                        if (by_clip[ci].empty())
                            continue;
                        if (impl_->cancel_flag.load(std::memory_order_acquire)) {
                            removeDirQuietly(frames_dir);
                            fail("Mask tracking cancelled");
                            return;
                        }
                        const auto& clip = impl.clips[ci];
                        int decode_width = kCaptureMaskStageMaxDim;
                        if (impl.packed_fisheye && impl.packed_fisheye->layout == PackedFisheyeLayout::SideBySide)
                            decode_width *= 2;

                        VideoOptions vopts;
                        vopts.decoder = VideoDecoder::Auto;
                        vopts.allow_cpu_fallback = true;
                        vopts.retain_cpu_preview = true;
                        vopts.color = *req.color;
                        vopts.resolved_colors = resolved_colors;
                        vopts.preview_max_width = decode_width;
                        vopts.read_motion_metadata = false;
                        vopts.use_demux_timeline = clip.exact_video_times;
                        const size_t stream_slot = impl.packed_fisheye ? 0 : req.lens;
                        const int clip_stream =
                            stream_slot < clip.stream_indices.size()
                                ? clip.stream_indices[stream_slot]
                                : (stream_slot < impl.video_stream_indices.size() ? impl.video_stream_indices[stream_slot] : -1);
                        if (clip_stream >= 0)
                            vopts.video_stream_index = clip_stream;

                        auto video_path = clip.path;
                        const auto split = impl.split_video_tracks.find(clip.path);
                        if (split != impl.split_video_tracks.end() && split->second.paired_probe) {
                            CaptureSource::Impl::validateSplitVideoSource(split->second);
                            const auto& tracks = split->second.paired_probe->metadata.report.at("video_tracks");
                            video_path = recordingTrackPath(tracks.at(stream_slot), clip.path);
                        }
                        Video video(video_path, decode_width, stop_token, vopts);
                        double current_ts = -1.0;
                        double last_frame_ts = -1.0;
                        core::Tensor last_frame_rgb;
                        VideoFrame vframe;

                        for (const auto& [seq_i, src_idx] : by_clip[ci]) {
                            if (impl_->cancel_flag.load(std::memory_order_acquire)) {
                                removeDirQuietly(frames_dir);
                                fail("Mask tracking cancelled");
                                return;
                            }
                            const size_t local_frame = src_idx >= clip.start_frame ? (src_idx - clip.start_frame) : 0;
                            const double target_t = clip.exact_video_times
                                                        ? source->frameTime(req.lens, src_idx) - clip.start_time
                                                        : double(local_frame) / std::max(1e-3, clip.fps);

                            core::Tensor prev;
                            if (last_frame_rgb.is_valid() && std::abs(target_t - last_frame_ts) <= 1e-6) {
                                prev = last_frame_rgb;
                            } else {
                                try {
                                    video.seekForTarget(current_ts, target_t);
                                } catch (const std::exception& e) {
                                    LOG_DEBUG("Capture mask staging seek fallback to linear decode at t={:.3f}s: {}",
                                              target_t, e.what());
                                }
                                const double min_ts =
                                    clip.exact_video_times ? target_t : std::max(0.0, target_t - 0.002);
                                if (video.next(vframe, min_ts)) {
                                    current_ts = vframe.timestamp;
                                    auto rgb = vframe.preview_rgb.is_valid() ? vframe.preview_rgb : vframe.rgb;
                                    if (rgb.is_valid()) {
                                        if (rgb.device() != core::Device::CPU)
                                            rgb = rgb.to(core::Device::CPU).contiguous();
                                        if (impl.packed_fisheye) {
                                            const auto& packed = *impl.packed_fisheye;
                                            auto views = splitPackedFisheye(rgb, packed.layout, packed.reverse_lenses);
                                            rgb = views.at(req.lens).contiguous();
                                        }
                                        if (apply_rotation && vframe.display_rotation != 0)
                                            rgb = orientPlaybackPreview(rgb, vframe.display_rotation);
                                        last_frame_ts = vframe.timestamp;
                                        last_frame_rgb = rgb;
                                        prev = std::move(rgb);
                                    }
                                } else if (impl_->cancel_flag.load(std::memory_order_acquire)) {
                                    removeDirQuietly(frames_dir);
                                    fail("Mask tracking cancelled");
                                    return;
                                } else {
                                    prev = source->readPreview(req.lens, src_idx, kCaptureMaskStageMaxDim, vopts.color);
                                }
                            }
                            store_video_frame(seq_i, src_idx, std::move(prev));
                        }
                    }
                } else {
                    for (size_t seq_i = 0; seq_i < selected.size(); ++seq_i) {
                        if (impl_->cancel_flag.load(std::memory_order_acquire)) {
                            removeDirQuietly(frames_dir);
                            fail("Mask tracking cancelled");
                            return;
                        }
                        const size_t src_idx = selected[seq_i];

                        std::filesystem::path img_path;
                        int fw = frame_w;
                        int fh = frame_h;
                        if (source->kind() == CaptureSourceKind::TersusMcap) {
                            const auto bytes = source->readEncoded(req.lens, src_idx);
                            if (bytes.empty())
                                throw std::runtime_error("Failed reading capture frame " + std::to_string(src_idx));
                            img_path = frames_dir / std::format("f_{:06}.jpg", src_idx);
                            std::ofstream out(lfs::core::native_fs::native_path(img_path), std::ios::binary);
                            if (!out)
                                throw std::runtime_error("Cannot stage frame for SAM 2 tracking: " +
                                                         core::path_to_utf8(img_path));
                            out.write(reinterpret_cast<const char*>(bytes.data()),
                                      static_cast<std::streamsize>(bytes.size()));
                            if (fw <= 0 || fh <= 0) {
                                const auto [pw, ph, pc] = core::probe_image_info(img_path);
                                (void)pc;
                                fw = pw;
                                fh = ph;
                            }
                        } else if (source->kind() == CaptureSourceKind::ImageFolder) {
                            img_path = source->imageFramePath(req.lens, src_idx);
                            if (img_path.empty())
                                throw std::runtime_error("Missing image path for frame " + std::to_string(src_idx));
                            if (fw <= 0 || fh <= 0) {
                                const auto [pw, ph, pc] = core::probe_image_info(img_path);
                                (void)pc;
                                fw = pw;
                                fh = ph;
                            }
                        } else {
                            const auto prev = source->readPreview(req.lens, src_idx, 1024, *req.color);
                            if (!prev.is_valid())
                                throw std::runtime_error("Failed decoding video frame " + std::to_string(src_idx));
                            fw = static_cast<int>(prev.shape()[1]);
                            fh = static_cast<int>(prev.shape()[0]);
                            img_path = frames_dir / std::format("f_{:06}.jpg", src_idx);
                            core::save_image_u8(img_path, prev, 95);
                        }

                        preprocessing::VideoMaskFrame vf;
                        vf.image_path = std::move(img_path);
                        vf.width = fw;
                        vf.height = fh;
                        vf.time_seconds = source->frameTime(req.lens, src_idx);
                        vm_frames[seq_i] = std::move(vf);

                        if ((seq_i % 16 == 0) || (seq_i + 1 == selected.size())) {
                            std::lock_guard lock(impl_->mutex);
                            impl_->status.completed = seq_i + 1;
                            impl_->status.progress = 0.15 * double(seq_i + 1) / double(selected.size());
                        }
                    }
                }

                preprocessing::ImageCircle circle{};
                if (req.apply_lens_circle && lens_info.is_fisheye && frame_w > 0 && frame_h > 0) {
                    const double min_d = double(std::min(frame_w, frame_h));
                    const double eff_frac = (req.circle_radius_fraction && *req.circle_radius_fraction > 0.0)
                                                ? *req.circle_radius_fraction
                                                : lens_info.circle_radius_fraction;
                    circle.center_x = lens_info.cx > 0.0 ? (lens_info.cx / double(frame_w)) : 0.5;
                    circle.center_y = lens_info.cy > 0.0 ? (lens_info.cy / double(frame_h)) : 0.5;
                    circle.radius_x = eff_frac * min_d / double(frame_w);
                    circle.radius_y = eff_frac * min_d / double(frame_h);
                }

                preprocessing::VideoMaskOptions vm_opts;
                vm_opts.enabled = true;
                vm_opts.weights = req.weights;
                vm_opts.allow_download = false;
                vm_opts.recenter_fisheye = false;
                vm_opts.dilation_radius = std::clamp(req.dilation_radius, 0, 64);
                vm_opts.reviewed_border_offset = req.reviewed_border_offset;
                vm_opts.profile = req.keep_subject || req.reviewed_border_offset
                                      ? preprocessing::VideoMaskProfile::Subject
                                      : preprocessing::VideoMaskProfile::Operator;
                vm_opts.direction = req.direction;
                vm_opts.keep_subject = req.keep_subject;
                vm_opts.cancel_requested = [this]() { return impl_->cancel_flag.load(std::memory_order_acquire); };
                vm_opts.progress = [this, t_start](const preprocessing::VideoMaskProgress& p) {
                    std::lock_guard lock(impl_->mutex);
                    impl_->status.stage = videoMaskStageName(p.stage);
                    impl_->status.completed = p.completed;
                    impl_->status.total = p.total;
                    if (p.total > 0)
                        impl_->status.progress = 0.15 + 0.85 * (double(p.completed) / double(p.total));
                    impl_->status.wall_seconds = std::chrono::duration<double>(Clock::now() - t_start).count();
                };

                if (!req.points.empty() || req.box.has_value() || req.seed_mask.is_valid()) {
                    preprocessing::VideoMaskSeedPrompt prompt;
                    prompt.frame = seed_seq_idx;
                    prompt.points = req.points;
                    prompt.box = req.box;
                    prompt.mask = req.seed_mask;
                    vm_opts.prompt = std::move(prompt);
                }

                if (use_in_memory_frames) {
                    vm_opts.load_frame = [&staged_rgb_cpu](const size_t seq_idx,
                                                           const cudaStream_t stream) -> core::Tensor {
                        if (seq_idx >= staged_rgb_cpu.size() || !staged_rgb_cpu[seq_idx].is_valid())
                            throw std::runtime_error("Missing staged video frame " + std::to_string(seq_idx));
                        const auto& cpu_hwc = staged_rgb_cpu[seq_idx];
                        auto gpu_chw = cpu_hwc.to(core::Device::CUDA, stream)
                                           .to(core::DataType::Float32)
                                           .div(255.0f)
                                           .permute({2, 0, 1})
                                           .contiguous();
                        gpu_chw.set_stream(stream);
                        return gpu_chw;
                    };
                }

                vm_opts.mask_ready = [this, &selected, &masks_dir, req_lens = req.lens,
                                      prev_sz = req.preview_mask_size, circle, emit_seed, seed_seq_idx,
                                      reviewed = req.reviewed_border_offset.has_value()](
                                         const size_t seq_idx,
                                         const core::Tensor& keep_mask_u8,
                                         const float score,
                                         const bool found) {
                    if (seq_idx >= selected.size() || (!emit_seed && seq_idx == seed_seq_idx) || !keep_mask_u8.is_valid())
                        return;
                    const uint64_t src_idx = selected[seq_idx];
                    const auto cpu_keep = keep_mask_u8.device() == core::Device::CPU
                                              ? keep_mask_u8.contiguous()
                                              : keep_mask_u8.cpu().contiguous();
                    const int mh = static_cast<int>(cpu_keep.shape()[0]);
                    const int mw = static_cast<int>(cpu_keep.shape()[1]);
                    const auto mask_path = masks_dir / std::format("lens{}_{:06}.png", req_lens + 1, src_idx);
                    if (mw > 0 && mh > 0) {
                        const bool saved = core::save_png(mask_path, cpu_keep.ptr<uint8_t>(), mw, mh, 1, 8, 1);
                        if (!saved && reviewed)
                            throw std::runtime_error("Failed to write capture mask for frame " + std::to_string(src_idx));
                    }
                    auto prev_mask = downsampleMaskNearest(cpu_keep, prev_sz);
                    const float masked_frac = computeMaskedFractionInCircle(
                        prev_mask, circle.center_x, circle.center_y, circle.radius_x, circle.radius_y);

                    std::lock_guard lock(impl_->mutex);
                    impl_->preview_masks[src_idx] = std::move(prev_mask);
                    impl_->mask_paths[src_idx] = mask_path;
                    if (seq_idx < impl_->coverage.size()) {
                        impl_->coverage[seq_idx].found = found;
                        impl_->coverage[seq_idx].score = score;
                        impl_->coverage[seq_idx].masked_fraction = masked_frac;
                    }
                };

                auto report = [&]() {
                    struct Stream {
                        cudaStream_t value = nullptr;
                        Stream() {
                            const cudaError_t err = cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking);
                            if (err != cudaSuccess) {
                                value = nullptr;
                                throw std::runtime_error(std::string("cudaStreamCreate failed: ") +
                                                         cudaGetErrorString(err));
                            }
                        }
                        ~Stream() {
                            if (value) {
                                LFS_CUDA_LOG_TEARDOWN(cudaStreamSynchronize(value), value,
                                                      "capture mask range stream drain");
                                core::CudaMemoryPool::instance().release_stream(value);
                                LFS_CUDA_LOG_STREAM_DESTROY(value, "capture mask range stream teardown");
                            }
                        }
                    } stream;
                    const core::CUDAStreamGuard guard(stream.value);
                    return preprocessing::mask_video_sequence(vm_frames, circle, vm_opts, stream.value);
                }();

                // Clean up temporary staged source JPEGs immediately; keep compact masks/*.png.
                removeDirQuietly(frames_dir);
                {
                    std::lock_guard lock(impl_->mutex);
                    impl_->staging_frames_dir.clear();
                }

                if (!report) {
                    const auto msg = report.error().user_message().empty()
                                         ? report.error().detail()
                                         : report.error().user_message();
                    fail(std::string(msg));
                    return;
                }

                std::lock_guard lock(impl_->mutex);
                impl_->status.running = false;
                impl_->status.done = true;
                impl_->status.cancelled = impl_->cancel_flag.load(std::memory_order_acquire);
                impl_->status.stage = impl_->status.cancelled ? "cancelled" : "done";
                if (!emit_seed)
                    impl_->coverage.erase(impl_->coverage.begin() + seed_seq_idx);
                impl_->status.completed = impl_->coverage.size();
                impl_->status.total = impl_->coverage.size();
                impl_->status.progress = 1.0;
                impl_->status.warning = report->warning;
                impl_->status.wall_seconds = std::chrono::duration<double>(Clock::now() - t_start).count();
                LOG_INFO("CaptureMaskRangeJob completed: lens={} frames={} wall={:.2f}s warning='{}'",
                         req.lens + 1, selected.size(), impl_->status.wall_seconds, report->warning);
            } catch (const std::exception& e) {
                // LFS-CENSUS-OK(empty-catch): publish the exception in the job status after cleaning up.
                removeDirQuietly(frames_dir);
                fail(e.what());
            }
        });
    }

    std::shared_ptr<CaptureMaskRangeJob> CaptureSource::maskRange(
        const io::CaptureRange& range,
        CaptureMaskRangeRequest request) const {
        auto job = std::make_shared<CaptureMaskRangeJob>();
        job->start(shared_from_this(), range, std::move(request));
        return job;
    }

    // ------------------------------------------------------------------ CaptureOperatorMaskJob

    struct CaptureOperatorMaskJob::Impl {
        mutable std::mutex mutex;
        std::mutex join_mutex;
        std::atomic<bool> started{false};
        CaptureOperatorMaskStatus status;
        CaptureOperatorLivePreview preview;
        CaptureMaskSpec result_spec;
        std::array<double, 2> masked_fractions{0.0, 0.0};
        std::array<size_t, 2> masked_frame_counts{0, 0};
        size_t masked_pair_count = 0;
        std::stop_source stop_source;
        std::thread worker;
    };

    CaptureOperatorMaskJob::CaptureOperatorMaskJob() : impl_(std::make_unique<Impl>()) {}

    CaptureOperatorMaskJob::~CaptureOperatorMaskJob() {
        cancel();
        wait();
    }

    void CaptureOperatorMaskJob::cancel() {
        impl_->stop_source.request_stop();
    }

    void CaptureOperatorMaskJob::wait() {
        std::lock_guard lock(impl_->join_mutex);
        if (impl_->worker.joinable())
            impl_->worker.join();
    }

    CaptureOperatorMaskStatus CaptureOperatorMaskJob::status() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->status;
    }

    CaptureOperatorLivePreview CaptureOperatorMaskJob::livePreview() const {
        std::lock_guard lock(impl_->mutex);
        return impl_->preview;
    }

    core::Tensor CaptureOperatorMaskJob::previewMask(
        const size_t lens, const uint64_t source_frame, const int width, const int height) const {
        std::lock_guard lock(impl_->mutex);
        if (!impl_->status.done || impl_->status.cancelled)
            return {};
        return impl_->result_spec.renderAutomaticMask(lens, source_frame, width, height);
    }

    double CaptureOperatorMaskJob::maskedFraction(const size_t lens) const {
        std::lock_guard lock(impl_->mutex);
        return lens < 2 ? impl_->masked_fractions[lens] : 0.0;
    }

    size_t CaptureOperatorMaskJob::frameCount(const size_t lens) const {
        std::lock_guard lock(impl_->mutex);
        if (!impl_->status.done || impl_->status.cancelled || lens >= impl_->masked_frame_counts.size())
            return 0;
        return impl_->masked_frame_counts[lens];
    }

    size_t CaptureOperatorMaskJob::maskedPairCount() const {
        std::lock_guard lock(impl_->mutex);
        if (!impl_->status.done || impl_->status.cancelled)
            return 0;
        return impl_->masked_pair_count;
    }

    std::vector<uint64_t> CaptureOperatorMaskJob::maskedFrameIndices(const size_t lens) const {
        std::lock_guard lock(impl_->mutex);
        std::vector<uint64_t> out;
        if (!impl_->status.done || impl_->status.cancelled || lens >= impl_->result_spec.automatic_masks.size())
            return out;
        const auto& entries = impl_->result_spec.automatic_masks[lens];
        out.reserve(entries.size());
        for (const auto& entry : entries) {
            if (std::ranges::any_of(entry.masked, [](const uint64_t w) { return w != 0; }))
                out.push_back(entry.frame);
        }
        return out;
    }

    std::vector<std::pair<uint64_t, bool>> CaptureOperatorMaskJob::coverage(const size_t lens) const {
        std::lock_guard lock(impl_->mutex);
        std::vector<std::pair<uint64_t, bool>> out;
        if (!impl_->status.done || impl_->status.cancelled || lens >= impl_->result_spec.automatic_masks.size())
            return out;
        const auto& entries = impl_->result_spec.automatic_masks[lens];
        out.reserve(entries.size());
        for (const auto& entry : entries) {
            const bool has_bits = std::ranges::any_of(entry.masked, [](const uint64_t w) { return w != 0; });
            out.emplace_back(entry.frame, has_bits);
        }
        return out;
    }

    void CaptureOperatorMaskJob::populateMaskSpec(CaptureMaskSpec& spec) const {
        std::lock_guard lock(impl_->mutex);
        if (!impl_->status.done || impl_->status.cancelled || !impl_->result_spec.hasAutomaticMasks())
            return;
        spec.ensureLensCount(2);
        for (size_t lens = 0; lens < 2; ++lens) {
            const auto& src = impl_->result_spec.automatic_masks[lens];
            auto& dst = spec.automatic_masks[lens];
            dst.insert(dst.end(), src.begin(), src.end());
            std::ranges::stable_sort(dst, {}, &CaptureMaskSpec::AutomaticMask::frame);
        }
        if (impl_->status.operator_status == OperatorMaskStatus::Partial)
            spec.automatic_masks_partial = true;
    }

    void CaptureOperatorMaskJob::start(std::shared_ptr<const CaptureSource> source,
                                       io::CaptureRange range,
                                       const double target_fps,
                                       std::optional<io::video::VideoColorOptions> color) {
        if (!source)
            throw std::invalid_argument("CaptureOperatorMaskJob: null source");
        if (source->kind() != CaptureSourceKind::Video || source->lensCount() != 2)
            throw std::invalid_argument("CaptureOperatorMaskJob: requires a dual-fisheye video source");
        if (impl_->started.exchange(true))
            throw std::logic_error("CaptureOperatorMaskJob can only be started once");
        const double fps_eff = (std::isfinite(target_fps) && target_fps > 0.0) ? target_fps : 30.0;
        const io::video::VideoColorOptions effective_color = color.value_or(source->colorOptions());
        io::video::validateVideoColorOptions(effective_color);
        const auto resolved_colors = source->impl_->resolvedColorTable(effective_color);

        impl_->stop_source = std::stop_source{};
        {
            std::lock_guard lock(impl_->mutex);
            impl_->status = {};
            impl_->status.running = true;
            impl_->status.phase = "loading";
            impl_->preview = {};
            impl_->result_spec = {};
            impl_->masked_fractions = {0.0, 0.0};
        }

        impl_->worker = std::thread([this, source = std::move(source), range = std::move(range),
                                     fps_eff, effective_color,
                                     resolved_colors = std::move(resolved_colors)]() mutable {
            const auto t_start = Clock::now();
            const std::stop_token stop = impl_->stop_source.get_token();
            try {
                const auto& clips = source->impl_->clips;
                const auto& src_times = source->frameTimes(0);
                std::vector<RigClipTimelineInfo> timeline_infos;
                timeline_infos.reserve(clips.size());
                std::vector<RigVideoOptions> clip_readers(clips.size());

                double max_clip_fps = 0.0;
                for (size_t i = 0; i < clips.size() && !stop.stop_requested(); ++i) {
                    const auto& clip = clips[i];
                    if (std::isfinite(clip.fps) && clip.fps > max_clip_fps)
                        max_clip_fps = clip.fps;
                    RigVideoOptions reader;
                    reader.decoding.retain_cpu_preview = false;
                    reader.decoding.read_motion_metadata = false;
                    reader.decoding.color = effective_color;
                    reader.decoding.resolved_colors = resolved_colors;
                    if (source->impl_->packed_fisheye) {
                        reader.packed_layout = source->impl_->packed_fisheye->layout;
                        reader.reverse_packed_lenses = source->impl_->packed_fisheye->reverse_lenses;
                    }
                    const RecordingMetadata* clip_meta = nullptr;
                    if (const auto sp = source->impl_->split_video_tracks.find(clip.path);
                        sp != source->impl_->split_video_tracks.end() && sp->second.paired_probe) {
                        clip_meta = &sp->second.paired_probe->metadata;
                    } else if (const auto vp = source->impl_->video_probes.find(clip.path);
                               vp != source->impl_->video_probes.end() && vp->second) {
                        clip_meta = &vp->second->metadata;
                    }
                    if (clip_meta) {
                        const std::array<size_t, 2> track_indices =
                            clip.stream_indices.size() >= 2
                                ? recordingRigTrackIndices(*clip_meta, {clip.stream_indices[0], clip.stream_indices[1]})
                                : std::array<size_t, 2>{0, 1};
                        configureRecordingRigInputs(reader, *clip_meta, clip.path, track_indices);
                    } else {
                        for (size_t lens = 0; lens < 2; ++lens) {
                            reader.cameras[lens].path = clip.path;
                            reader.cameras[lens].video_stream_index =
                                lens < clip.stream_indices.size() ? clip.stream_indices[lens] : int(lens);
                        }
                    }
                    clip_readers[i] = reader;
                    RigClipTimelineInfo info;
                    info.start_offset = clip.start_time;
                    info.start_frame = clip.start_frame;
                    info.duration = clip.duration;
                    info.fps = clip.fps > 0.0 ? clip.fps : fps_eff;
                    info.frame_count = clip.frame_count;
                    if (clip.duration > 0.0)
                        info.frame_times = readRigPresentationTimes(reader, stop);
                    timeline_infos.push_back(std::move(info));
                }

                if (stop.stop_requested()) {
                    std::lock_guard lock(impl_->mutex);
                    impl_->status.running = false;
                    impl_->status.done = true;
                    impl_->status.cancelled = true;
                    impl_->status.phase = "cancelled";
                    impl_->status.operator_status = OperatorMaskStatus::Cancelled;
                    impl_->status.wall_seconds = std::chrono::duration<double>(Clock::now() - t_start).count();
                    impl_->preview = {};
                    return;
                }

                constexpr double kMinOperatorMaskPlanFps = 4.0;
                const double plan_fps = std::max(
                    kMinOperatorMaskPlanFps,
                    max_clip_fps > 0.0 ? max_clip_fps : fps_eff);
                const double begin_t = std::max(0.0, range.in_time);
                const auto planned_spans = planOperatorMaskSpans(
                    timeline_infos, range, source->duration(), begin_t,
                    plan_fps, 0, src_times.empty() ? nullptr : &src_times);

                size_t total_active_clips = 0;
                for (size_t i = 0; i < clips.size(); ++i) {
                    if (clips[i].duration > 0.0 && !planned_spans[i].eligible_frames.empty())
                        ++total_active_clips;
                }

                std::array<std::vector<CaptureMaskSpec::AutomaticMask>, 2> collected;
                size_t masked_clips = 0;
                size_t partial_clips = 0;
                size_t failed_clips = 0;
                size_t missing_clips = 0;
                size_t attempted_clips = 0;
                bool any_cancelled = false;

                for (size_t i = 0; i < clips.size() && !stop.stop_requested(); ++i) {
                    const auto& clip = clips[i];
                    const auto& span = planned_spans[i];
                    if (clip.duration <= 0.0 || span.eligible_frames.empty())
                        continue;
                    const double src_fps = clip.fps > 0.0 ? clip.fps : fps_eff;
                    const size_t active_idx = attempted_clips;
                    ++attempted_clips;
                    auto found = lfs::slam::findOperatorMasks(
                        clip_readers[i], {clip.start_frame, src_fps}, span, {true, true}, stop,
                        [&](const OperatorMaskProgress& update) {
                            const double denom = double(std::max<size_t>(1, total_active_clips));
                            const double overall = std::clamp((double(active_idx) + update.fraction) / denom, 0.0, 1.0);
                            std::lock_guard lock(impl_->mutex);
                            impl_->status.phase =
                                update.phase == OperatorMaskPhase::LoadingWeights
                                    ? "loading"
                                    : (update.phase == OperatorMaskPhase::Locating ? "locating" : "tracking");
                            impl_->status.completed = update.completed;
                            impl_->status.total = update.total;
                            impl_->status.clip_index = active_idx;
                            impl_->status.clip_count = total_active_clips;
                            impl_->status.lens = update.lens;
                            impl_->status.source_frame = update.source_frame;
                            impl_->status.progress = overall;
                            impl_->status.wall_seconds = std::chrono::duration<double>(Clock::now() - t_start).count();
                            if (mergeOperatorPreviewUpdate(impl_->preview.left, impl_->preview.right,
                                                           impl_->preview.mask_left, impl_->preview.mask_right,
                                                           update)) {
                                ++impl_->preview.revision;
                            }
                        });
                    if (found.status == OperatorMaskStatus::Masked || found.status == OperatorMaskStatus::Partial) {
                        ++masked_clips;
                        if (found.status == OperatorMaskStatus::Partial)
                            ++partial_clips;
                        for (size_t lens = 0; lens < 2; ++lens)
                            std::ranges::move(found.lenses[lens], std::back_inserter(collected[lens]));
                    } else if (found.status == OperatorMaskStatus::Cancelled) {
                        any_cancelled = true;
                    } else if (found.status == OperatorMaskStatus::MissingWeights) {
                        ++missing_clips;
                        break;
                    } else if (found.status == OperatorMaskStatus::Failed) {
                        ++failed_clips;
                    }
                }

                OperatorMaskStatus final_status = OperatorMaskStatus::NotFound;
                if (stop.stop_requested() || any_cancelled)
                    final_status = OperatorMaskStatus::Cancelled;
                else if (attempted_clips == 0)
                    final_status = OperatorMaskStatus::Failed;
                else if (masked_clips > 0 && (failed_clips > 0 || missing_clips > 0 || partial_clips > 0))
                    final_status = OperatorMaskStatus::Partial;
                else if (failed_clips > 0)
                    final_status = OperatorMaskStatus::Failed;
                else if (masked_clips > 0)
                    final_status = OperatorMaskStatus::Masked;
                else if (missing_clips > 0)
                    final_status = OperatorMaskStatus::MissingWeights;

                constexpr double kCircleBits =
                    0.25 * 3.14159265358979323846 * double(CaptureMaskSpec::kAutomaticSide) * double(CaptureMaskSpec::kAutomaticSide);
                std::array<double, 2> fracs{0.0, 0.0};
                std::array<size_t, 2> counts{0, 0};
                std::unordered_set<uint64_t> pair_frames;
                if (final_status == OperatorMaskStatus::Masked || final_status == OperatorMaskStatus::Partial) {
                    for (size_t lens = 0; lens < 2; ++lens) {
                        std::ranges::stable_sort(collected[lens], {}, &CaptureMaskSpec::AutomaticMask::frame);
                        if (!collected[lens].empty()) {
                            double sum = 0.0;
                            for (const auto& entry : collected[lens]) {
                                size_t bits = 0;
                                for (const uint64_t w : entry.masked)
                                    bits += static_cast<size_t>(std::popcount(w));
                                if (bits > 0) {
                                    ++counts[lens];
                                    pair_frames.insert(entry.frame);
                                }
                                sum += std::clamp(double(bits) / kCircleBits, 0.0, 1.0);
                            }
                            fracs[lens] = sum / double(collected[lens].size());
                        }
                    }
                } else {
                    collected = {};
                }

                std::lock_guard lock(impl_->mutex);
                impl_->result_spec = {};
                impl_->result_spec.ensureLensCount(2);
                impl_->result_spec.automatic_masks[0] = std::move(collected[0]);
                impl_->result_spec.automatic_masks[1] = std::move(collected[1]);
                impl_->masked_fractions = fracs;
                impl_->masked_frame_counts = counts;
                impl_->masked_pair_count = pair_frames.size();
                impl_->preview = {};
                impl_->status.running = false;
                impl_->status.done = true;
                impl_->status.cancelled = (final_status == OperatorMaskStatus::Cancelled);
                impl_->status.phase = impl_->status.cancelled ? "cancelled" : "done";
                impl_->status.operator_status = final_status;
                impl_->status.progress = impl_->status.cancelled ? impl_->status.progress : 1.0;
                impl_->status.wall_seconds = std::chrono::duration<double>(Clock::now() - t_start).count();
                LOG_INFO("CaptureOperatorMaskJob finished: status={} lens1={} lens2={} wall={:.2f}s",
                         operatorMaskStatusName(final_status),
                         impl_->result_spec.automatic_masks[0].size(),
                         impl_->result_spec.automatic_masks[1].size(),
                         impl_->status.wall_seconds);
            } catch (const std::exception& e) {
                LOG_WARN("CaptureOperatorMaskJob failed: {}", e.what());
                std::lock_guard lock(impl_->mutex);
                impl_->preview = {};
                impl_->status.running = false;
                impl_->status.done = true;
                impl_->status.cancelled = stop.stop_requested();
                impl_->status.phase = impl_->status.cancelled ? "cancelled" : "error";
                impl_->status.operator_status =
                    impl_->status.cancelled ? OperatorMaskStatus::Cancelled : OperatorMaskStatus::Failed;
                impl_->status.error = e.what();
                impl_->status.wall_seconds = std::chrono::duration<double>(Clock::now() - t_start).count();
            }
        });
    }

    std::shared_ptr<CaptureOperatorMaskJob> CaptureSource::findOperatorMasks(
        const io::CaptureRange& range,
        const double target_fps,
        std::optional<io::video::VideoColorOptions> color) const {
        auto job = std::make_shared<CaptureOperatorMaskJob>();
        job->start(shared_from_this(), range, target_fps, std::move(color));
        return job;
    }

} // namespace lfs::slam
