/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "io/video_frame_extractor.hpp"
#include "preprocessing/video_mask_extraction.hpp"
#include "slam/capture_mask.hpp"

namespace lfs::slam {

    struct PreparedCaptureClipExport {
        io::VideoFrameExtractor::Params params;
        preprocessing::VideoMaskExtractionOptions masking;
        std::optional<CaptureMaskSpec> masks;
        std::vector<double> frame_times;
        size_t first_frame = 0;
        bool sparse_masks = false;
        int mask_rotation = 0;
        bool tonemap_unavailable = false;
    };

    struct CaptureClipExportResult {
        std::vector<core::ExtractedFrame> frames;
        std::string warning;
    };

    PreparedCaptureClipExport prepareCaptureClipExport(PreparedCaptureClipExport job);

    Result<CaptureClipExportResult> runCaptureClipExport(
        const PreparedCaptureClipExport& prepared,
        const std::filesystem::path& output,
        const std::function<bool()>& should_cancel,
        const std::function<void(size_t, size_t)>& progress);

} // namespace lfs::slam
