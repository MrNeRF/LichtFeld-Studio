/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "slam/capture_clip_export.hpp"

#include "core/event_bridge/localization_manager.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "io/capture_range.hpp"
#include "io/video/video_metadata.hpp"
#include "slam/display_orientation.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <format>
#include <mutex>
#include <stdexcept>

namespace lfs::slam {
    namespace {
        core::Tensor orientExportMask(const CaptureMaskSpec& masks, const size_t frame,
                                      const int w, const int h, const int rotation) {
            const DisplayOrientation orientation(rotation);
            const auto before = orientation.size(w, h);
            auto valid = masks.composeNativeValidMask(0, frame, before.x, before.y, {}, nullptr, true);
            if (!valid.is_valid())
                throw std::runtime_error(LOC("capture.mask_status_missing"));
            if (rotation == 0)
                return valid;
            auto result = core::Tensor::empty({size_t(h), size_t(w)}, core::Device::CPU, core::DataType::UInt8);
            const auto origin = orientation.origin(before.x, before.y);
            const auto* src = valid.ptr<uint8_t>();
            auto* dst = result.ptr<uint8_t>();
            for (int y = 0; y < before.y; ++y) {
                for (int x = 0; x < before.x; ++x) {
                    const auto pixel = origin + orientation.x * x + orientation.y * y;
                    dst[size_t(pixel.y) * w + pixel.x] = src[size_t(y) * before.x + x];
                }
            }
            return result;
        }

    } // namespace

    PreparedCaptureClipExport prepareCaptureClipExport(PreparedCaptureClipExport job) {
        auto& p = job.params;
        const auto& options = job.masking;
        const auto& masks = job.masks;
        const auto& frame_times = job.frame_times;
        const auto first_frame = job.first_frame;
        const bool sparse_masks = job.sparse_masks;
        if (p.segments.empty())
            throw std::invalid_argument(LOC("video_extractor.err_empty_selection"));
        if (const char* key = preprocessing::video_mask_extraction_error(options))
            throw std::invalid_argument(LOC(key));
        if (masks && (options.enabled || frame_times.empty()))
            throw std::invalid_argument(LOC("video_extractor.err_reviewed_mask_options"));
        if (!std::ranges::is_sorted(frame_times) || std::ranges::adjacent_find(frame_times) != frame_times.end() ||
            std::ranges::any_of(frame_times, [](const double time) { return !std::isfinite(time); }))
            throw std::invalid_argument(LOC("capture.err_video_timeline"));
        io::video::VideoMetadata metadata;
        std::string probe_error;
        {
            // Any kept frame can win sampling or sharpness selection.
            if (masks && !sparse_masks) {
                for (const auto& [start, end, sample_time] : p.segments) {
                    if (sample_time >= 0.0) {
                        const auto index = io::nearestCaptureFrame(frame_times, sample_time);
                        if (!masks->hasFrameMask(0, first_frame + index))
                            throw std::runtime_error(LOC("capture.mask_apply_range_hint"));
                        continue;
                    }
                    const auto first = std::ranges::lower_bound(frame_times, start);
                    const auto stop = end < 0.0 ? frame_times.end() : std::ranges::partition_point(first, frame_times.end(), [&](const double time) { return !io::extractionEndReached(p.mode, time, end); });
                    for (auto it = first; it < stop; ++it) {
                        if (!masks->hasFrameMask(0, first_frame + (it - frame_times.begin())))
                            throw std::runtime_error(LOC("capture.mask_apply_range_hint"));
                    }
                }
            }
            if (!io::video::probeVideoFileMetadata(p.video_path, metadata, probe_error))
                throw std::runtime_error(probe_error);
        }
        p.rotation = ((metadata.rotation % 360 + p.rotation % 360) % 360 + 360) % 360;
        // Reviewed masks already include the display orientation applied by RecordingPlayback.
        job.mask_rotation = (p.rotation - metadata.rotation % 360 + 360) % 360;
        if (p.resolution_mode == io::ResolutionMode::Custom && (p.rotation == 90 || p.rotation == 270))
            std::swap(p.custom_width, p.custom_height);
        using io::video::VideoColorMode;
        const bool requests_tonemap = p.convert_hdr_to_sdr &&
                                      (!p.color || p.color->mode == VideoColorMode::Auto ||
                                       p.color->mode == VideoColorMode::HdrToSdr);
        const bool tonemap_unavailable = requests_tonemap && metadata.is_hdr &&
                                         !io::video::isHdrToSdrAvailable(metadata.hdr_format);
        p.convert_hdr_to_sdr = requests_tonemap && metadata.is_hdr && !tonemap_unavailable;
        if (p.color && (p.color->mode == VideoColorMode::Auto || p.color->mode == VideoColorMode::HdrToSdr) &&
            metadata.is_hdr && !p.convert_hdr_to_sdr)
            p.color = io::video::VideoColorOptions::original();
        if (metadata.fps > 0)
            p.fps = std::min(p.fps, metadata.fps);

        job.tonemap_unavailable = tonemap_unavailable;
        return job;
    }

    Result<CaptureClipExportResult> runCaptureClipExport(
        const PreparedCaptureClipExport& prepared,
        const std::filesystem::path& output,
        const std::function<bool()>& should_cancel,
        const std::function<void(size_t, size_t)>& progress) {
        const auto& [params, masking, masks, frame_times, first_frame, sparse_masks, mask_rotation, tonemap_unavailable] = prepared;
        auto job = params;
        job.source_frame_times = frame_times;
        auto job_options = masking;
        auto& job_mask = job_options.masking;
        job.output_dir = preprocessing::video_frames_directory(output, masks.has_value());
        std::vector<core::ExtractedFrame> frames;
        size_t written_masks = 0;
        std::mutex mutex;
        std::atomic<bool> mask_failed{false};
        std::string mask_error;
        job.frame_written = [&](const core::ExtractedFrame& frame) {
            std::lock_guard lock(mutex);
            if (masks.has_value()) {
                const auto sidecar = preprocessing::video_mask_path(output, frame.path.filename());
                if (!mask_failed.load()) {
                    try {
                        // WrittenFrame carries the decoded frame timestamp, including
                        // the winner selected by the sharpness window.
                        if (!std::isfinite(frame.timestamp) || frame.source_frame < 1 ||
                            static_cast<size_t>(frame.source_frame) > frame_times.size())
                            throw std::runtime_error(LOC("capture.err_video_timeline"));
                        const size_t index = static_cast<size_t>(frame.source_frame - 1);
                        const double distance = std::abs(frame_times[index] - frame.timestamp);
                        if (distance > 0.005 ||
                            (index > 0 && distance > 0.0 && distance >= (frame_times[index] - frame_times[index - 1]) / 2) ||
                            (index + 1 < frame_times.size() && distance > 0.0 && distance >= (frame_times[index + 1] - frame_times[index]) / 2)) {
                            LOG_WARN("Cannot match reviewed mask for exported timestamp {:.6f} s", frame.timestamp);
                            throw std::runtime_error(LOC("capture.err_video_timeline"));
                        }
                        const auto source_frame = first_frame + index;
                        if (!sparse_masks || masks->hasFrameMask(0, source_frame)) {
                            const auto valid = orientExportMask(*masks, source_frame, frame.width, frame.height, mask_rotation);
                            if (!core::save_png(sidecar, valid.ptr<uint8_t>(), frame.width, frame.height, 1, 8, 1))
                                throw std::runtime_error(LOC("image_preview.sam_write_failed"));
                            ++written_masks;
                        }
                    } catch (const std::exception& e) {
                        std::error_code cleanup_error;
                        core::native_fs::remove(sidecar, cleanup_error);
                        if (cleanup_error)
                            LOG_WARN("Cannot remove partial mask '{}': {}", core::path_to_utf8(sidecar), cleanup_error.message());
                        mask_error = e.what();
                        LOG_ERROR("Reviewed mask export failed for '{}': {}", core::path_to_utf8(frame.path), mask_error);
                        mask_failed.store(true);
                    }
                }
                if (mask_failed.load()) {
                    std::error_code cleanup_error;
                    core::native_fs::remove(frame.path, cleanup_error);
                    return;
                }
            }
            frames.push_back(frame);
        };
        job.cancel_requested = [&] { return (should_cancel && should_cancel()) || mask_failed.load(); };
        job.progress_callback = [&](int current, int total, int) {
            if (progress && current >= 0 && total > 0)
                progress(current, static_cast<size_t>(total) * (job_options.enabled ? 2 : 1));
        };
        job_mask.progress = [&](const preprocessing::VideoMaskProgress& status) {
            if (progress)
                progress(status.total + status.completed, status.total * 2);
        };
        std::string error, warning;
        bool reviewed_destination = false;
        const auto remove_output = [](const std::filesystem::path& path) {
            std::error_code error;
            core::native_fs::remove(path, error);
            if (error)
                LOG_WARN("Cannot clean up reviewed export path '{}': {}", core::path_to_utf8(path), error.message());
        };
        const auto remove_empty_output = [&] {
            if (job.generate_metadata)
                remove_output(job.output_dir / "extraction_metadata.json");
            remove_output(job.output_dir);
            remove_output(preprocessing::video_mask_path(output, {}).parent_path());
        };
        try {
            if (masks.has_value()) {
                if (core::native_fs::exists(output) && !core::native_fs::is_empty(output))
                    throw std::runtime_error(LOC("video_extractor.empty_destination"));
                reviewed_destination = true;
                core::native_fs::create_directories(preprocessing::video_mask_path(output, {}).parent_path());
            }
            const auto result = preprocessing::extract_video_frames(job, job_options, error, &warning);
            if (mask_failed.load())
                throw std::runtime_error(mask_error);
            if (result == io::ExtractionOutcome::Failed)
                throw std::runtime_error(error);
            if (reviewed_destination && result == io::ExtractionOutcome::Cancelled && frames.empty())
                remove_empty_output();
        } catch (const std::exception& e) {
            if (reviewed_destination) {
                if (frames.empty())
                    remove_empty_output();
                else if (mask_failed.load() && job.generate_metadata)
                    remove_output(job.output_dir / "extraction_metadata.json");
            }
            return make_error({
                .code = ErrorCode::Internal,
                .domain = ErrorDomain::IO,
                .user_message = e.what(),
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = SmallFields{}.add("written_frames", static_cast<std::uint64_t>(frames.size())),
            });
        }
        std::ranges::stable_sort(frames, [](const auto& a, const auto& b) {
            return a.timestamp != b.timestamp ? a.timestamp < b.timestamp : a.source_frame < b.source_frame;
        });
        if (tonemap_unavailable) {
            if (!warning.empty())
                warning += " · ";
            warning += LOC("video_extractor.hdr_conversion_unavailable");
        }
        if (masks.has_value()) {
            if (sparse_masks) {
                if (!warning.empty())
                    warning += " · ";
                warning += std::vformat(LOC("video_extractor.reviewed_masks_written"), std::make_format_args(written_masks));
            }
        }
        return CaptureClipExportResult{std::move(frames), std::move(warning)};
    }
} // namespace lfs::slam
