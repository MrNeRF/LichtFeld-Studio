/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/hdr_tonemap.hpp"
#include "io/video/video_color.hpp"
#include "io/video/video_decoder_utils.hpp"
#include "io/video_frame_extractor.hpp"

extern "C" {
#include <libavutil/pixfmt.h>
}

#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace {

    using lfs::io::ExtractionMode;
    using lfs::io::HdrFormat;
    using lfs::io::ResolutionMode;
    using lfs::io::VideoFrameExtractor;

    VideoFrameExtractor::Params validParams() {
        VideoFrameExtractor::Params params;
        params.mode = ExtractionMode::FPS;
        params.fps = 1.0;
        params.start_time = 0.0;
        params.end_time = 10.0;
        return params;
    }

} // namespace

TEST(SparseExtractionContract, TargetCountUsesHalfOpenTrimRange) {
    EXPECT_EQ(lfs::io::calculateFpsSampleCount(0.0, 10.0, 1.0), 10u);
    EXPECT_EQ(lfs::io::calculateFpsSampleCount(2.25, 2.26, 1.0), 1u);
    EXPECT_EQ(lfs::io::calculateFpsSampleCount(0.0, 1.0001, 2.0), 3u);
    EXPECT_EQ(lfs::io::calculateFpsSampleCount(0.0, 1.0, 0.0), 0u);

    const std::size_t target_count =
        lfs::io::calculateFpsSampleCount(2.0, 10.0, 1.0);
    ASSERT_EQ(target_count, 8u);
    EXPECT_DOUBLE_EQ(
        lfs::io::fpsSampleTime(2.0, 10.0, 1.0, target_count - 1), 9.0);
    EXPECT_LT(lfs::io::fpsSampleTime(2.0, 10.0, 1.0, 8), 10.0);
}

TEST(SparseExtractionContract, FinalFrameMaySatisfyCoveredTailTarget) {
    EXPECT_TRUE(lfs::io::frameCoversSampleTime(9.0, 1.0, 9.75));
    EXPECT_FALSE(lfs::io::frameCoversSampleTime(9.0, 1.0, 10.0));
    EXPECT_FALSE(lfs::io::frameCoversSampleTime(9.0, 0.5, 9.75));
}

TEST(SparseExtractionContract, PastEndFillsCoveredRetainedTail) {
    constexpr double start_time = 0.0;
    constexpr double end_time = 10.0;
    constexpr double target_fps = 1.0;
    constexpr double frame_duration = 2.0;
    constexpr std::array frame_times{0.0, 2.0, 4.0, 8.0};
    constexpr double next_decoded_frame_time = 10.5;

    const std::size_t target_count =
        lfs::io::calculateFpsSampleCount(start_time, end_time, target_fps);
    std::size_t next_target_index = 8;
    const bool reached_eof = false;
    const bool reached_end = next_decoded_frame_time >= end_time;

    ASSERT_EQ(target_count, 10u);
    EXPECT_TRUE(lfs::io::frameCoversSampleTime(
        frame_times.back(), frame_duration,
        lfs::io::fpsSampleTime(start_time, end_time, target_fps, 8)));
    EXPECT_TRUE(lfs::io::frameCoversSampleTime(
        frame_times.back(), frame_duration,
        lfs::io::fpsSampleTime(start_time, end_time, target_fps, 9)));
    ASSERT_TRUE(lfs::io::shouldFillRetainedFpsTail(reached_eof, reached_end));
    while (lfs::io::shouldFillRetainedFpsTail(reached_eof, reached_end) &&
           next_target_index < target_count) {
        const double target_time = lfs::io::fpsSampleTime(
            start_time, end_time, target_fps, next_target_index);
        if (!lfs::io::frameCoversSampleTime(
                frame_times.back(), frame_duration, target_time)) {
            break;
        }
        ++next_target_index;
    }

    EXPECT_EQ(next_target_index, target_count);
}

TEST(HdrFormatClassification, NativeProfileFivePrecedesCompatibilityMetadata) {
    EXPECT_EQ(
        lfs::io::detectDolbyVisionFormat(AVCOL_TRC_SMPTE2084, 5, 1),
        HdrFormat::DOLBY_VISION_NATIVE);
    EXPECT_EQ(
        lfs::io::detectDolbyVisionFormat(AVCOL_TRC_SMPTE2084, 8, 1),
        HdrFormat::DOLBY_VISION_HDR10);
    EXPECT_EQ(
        lfs::io::detectDolbyVisionFormat(AVCOL_TRC_UNSPECIFIED, 8, 4),
        HdrFormat::DOLBY_VISION_HLG);
    EXPECT_EQ(
        lfs::io::detectDolbyVisionFormat(AVCOL_TRC_SMPTE2084, 7, 1),
        HdrFormat::DOLBY_VISION_NATIVE);
}

TEST(HdrFormatClassification, StaticHdrMetadataRequiresTenBitSource) {
    EXPECT_EQ(
        lfs::io::detectHdrFormat(AVCOL_TRC_UNSPECIFIED, 10, true, false),
        HdrFormat::HDR10);
    EXPECT_EQ(
        lfs::io::detectHdrFormat(AVCOL_TRC_UNSPECIFIED, 10, false, true),
        HdrFormat::HDR10);
    EXPECT_EQ(
        lfs::io::detectHdrFormat(AVCOL_TRC_UNSPECIFIED, 8, true, true),
        HdrFormat::SDR);
    EXPECT_EQ(
        lfs::io::detectHdrFormat(AVCOL_TRC_UNSPECIFIED, 10, false, false),
        HdrFormat::SDR);
    EXPECT_EQ(
        lfs::io::detectHdrFormat(AVCOL_TRC_SMPTE2084, 8),
        HdrFormat::HDR10);
    EXPECT_EQ(
        lfs::io::detectHdrFormat(AVCOL_TRC_ARIB_STD_B67, 8),
        HdrFormat::HLG);
}

TEST(VideoFrameExtractorParams, ComputesCheckedOutputLayout) {
    auto params = validParams();
    params.resolution_mode = ResolutionMode::Scale;
    params.scale = 0.5f;

    VideoFrameExtractor::ValidatedLayout layout;
    std::string error;
    ASSERT_TRUE(VideoFrameExtractor::validateParams(
        params, 1920, 1080, 1.0 / 90000.0, layout, error))
        << error;
    EXPECT_EQ(layout.width, 960);
    EXPECT_EQ(layout.height, 540);
    EXPECT_EQ(layout.rgb_bytes, 960u * 540u * 3u);
}

TEST(VideoFrameExtractorParams, RejectsInvalidRangesAndDimensions) {
    VideoFrameExtractor::ValidatedLayout layout;
    std::string error;

    auto params = validParams();
    EXPECT_FALSE(VideoFrameExtractor::validateParams(
        params, 0, 1080, 1.0 / 90000.0, layout, error));
    EXPECT_FALSE(VideoFrameExtractor::validateParams(
        params, 1920, 1080, 0.0, layout, error));

    params.start_time = 10.0;
    params.end_time = 10.0;
    EXPECT_FALSE(VideoFrameExtractor::validateParams(
        params, 1920, 1080, 1.0 / 90000.0, layout, error));

    params = validParams();
    params.rotation = 45;
    EXPECT_FALSE(VideoFrameExtractor::validateParams(
        params, 1920, 1080, 1.0 / 90000.0, layout, error));

    params = validParams();
    params.fps = std::numeric_limits<double>::max();
    EXPECT_FALSE(VideoFrameExtractor::validateParams(
        params, 1920, 1080, 1.0 / 90000.0, layout, error));

    params = validParams();
    params.end_time = 1.0e9;
    params.fps = 3.0;
    EXPECT_FALSE(VideoFrameExtractor::validateParams(
        params, 1920, 1080, 1.0 / 90000.0, layout, error));

    params = validParams();
    params.resolution_mode = ResolutionMode::Scale;
    params.scale = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(VideoFrameExtractor::validateParams(
        params, 1920, 1080, 1.0 / 90000.0, layout, error));

    params = validParams();
    params.resolution_mode = ResolutionMode::Custom;
    params.custom_width = std::numeric_limits<int>::max() / 2;
    params.custom_height = 1;
    EXPECT_FALSE(VideoFrameExtractor::validateParams(
        params, 1920, 1080, 1.0 / 90000.0, layout, error));
}

TEST(VideoTrimRange, EndAtThePlayerDurationExtractsToTheEnd) {
    constexpr double player_duration = 61.0 / 29.97;
    EXPECT_EQ(lfs::io::extractionEndTime(static_cast<float>(player_duration), player_duration), -1.0);
    EXPECT_EQ(lfs::io::extractionEndTime(-1.0f, player_duration), -1.0);
    EXPECT_DOUBLE_EQ(lfs::io::extractionEndTime(1.5f, player_duration), 1.5);
    const float end = static_cast<float>(player_duration);
    EXPECT_DOUBLE_EQ(lfs::io::extractionEndTime(end, player_duration, false), static_cast<double>(end));
    EXPECT_DOUBLE_EQ(lfs::io::extractionEndTime(1.5f, player_duration, false), 1.5);
}

TEST(VideoColorResolution, SdrStreamsShareIdenticalIdentityFingerprintAcrossModes) {
    using namespace lfs::io::video;

    const auto orig = resolveVideoColor(VideoColorOptions::original(), HdrFormat::SDR);
    const auto auto_opt = resolveVideoColor(VideoColorOptions::autoMode(), HdrFormat::SDR);
    const auto hdr_opt = resolveVideoColor(VideoColorOptions::hdrToSdr(), HdrFormat::SDR);

    EXPECT_EQ(orig.operation, ResolvedVideoColor::Operation::Identity);
    EXPECT_EQ(auto_opt.operation, ResolvedVideoColor::Operation::Identity);
    EXPECT_EQ(hdr_opt.operation, ResolvedVideoColor::Operation::Identity);
    EXPECT_NE(orig.fingerprint, 0u);
    EXPECT_EQ(orig.fingerprint, auto_opt.fingerprint);
    EXPECT_EQ(orig.fingerprint, hdr_opt.fingerprint);

    const auto unknown_hdr = resolveVideoColor(VideoColorOptions::hdrToSdr(), HdrFormat::UNKNOWN);
    EXPECT_EQ(unknown_hdr.operation, ResolvedVideoColor::Operation::Identity);
    EXPECT_EQ(unknown_hdr.fingerprint, orig.fingerprint);
}

TEST(VideoColorResolution, SupportedHdrResolvesDistinctFromIdentityAndMatchesAuto) {
    using namespace lfs::io::video;

    const auto identity = resolveVideoColor(VideoColorOptions::original(), HdrFormat::HDR10);
    const auto hdr10_auto = resolveVideoColor(VideoColorOptions::autoMode(), HdrFormat::HDR10);
    const auto hdr10_explicit = resolveVideoColor(VideoColorOptions::hdrToSdr(), HdrFormat::HDR10);
    const auto hlg = resolveVideoColor(VideoColorOptions::hdrToSdr(), HdrFormat::HLG);

    EXPECT_EQ(identity.operation, ResolvedVideoColor::Operation::Identity);
    EXPECT_EQ(identity.hdr_format, HdrFormat::HDR10);
    EXPECT_EQ(hdr10_auto, hdr10_explicit);
    EXPECT_EQ(hdr10_explicit.operation, ResolvedVideoColor::Operation::HdrToSdr);
    EXPECT_NE(hdr10_explicit.fingerprint, identity.fingerprint);
    EXPECT_NE(hdr10_explicit.fingerprint, hlg.fingerprint);
}

TEST(VideoColorResolution, ParsesModesAndRejectsUnusableLuts) {
    using namespace lfs::io::video;

    EXPECT_EQ(parseVideoColorOptions(""), VideoColorOptions::original());
    EXPECT_EQ(parseVideoColorOptions("original"), VideoColorOptions::original());
    EXPECT_EQ(parseVideoColorOptions("AUTO"), VideoColorOptions::autoMode());
    EXPECT_EQ(parseVideoColorOptions("hdr-to-sdr"), VideoColorOptions::hdrToSdr());
    EXPECT_EQ(parseVideoColorOptions("hdr_to_sdr"), VideoColorOptions::hdrToSdr());

    EXPECT_EQ(parseVideoColorOptions("builtin:GoPro-GPLog2"), VideoColorOptions::builtin("gopro-gplog2"));
    EXPECT_THROW((void)parseVideoColorOptions("builtin:unknown"), std::invalid_argument);
    EXPECT_THROW((void)parseVideoColorOptions("/nonexistent/look.cube"), std::runtime_error);
    EXPECT_THROW((void)parseVideoColorOptions("unknown_mode"), std::invalid_argument);
    EXPECT_THROW((void)resolveVideoColor({VideoColorMode::Builtin, "unknown", {}, {}}, HdrFormat::SDR),
                 std::invalid_argument);
    EXPECT_THROW((void)resolveVideoColor({VideoColorMode::Cube, {}, "/tmp/look.cube", {}}, HdrFormat::SDR),
                 std::invalid_argument);
}

TEST(VideoColorResolution, StreamTableCreatesFileFallbackOnlyWhenAllStreamsMatch) {
    using namespace lfs::io::video;

    VideoStreamSourceColors formats;
    formats[VideoColorStreamKey::make("/tmp/uniform.mp4", 0)] = HdrFormat::SDR;
    formats[VideoColorStreamKey::make("/tmp/uniform.mp4", 1)] = HdrFormat::SDR;
    formats[VideoColorStreamKey::make("/tmp/mixed.mp4", 0)] = HdrFormat::SDR;
    formats[VideoColorStreamKey::make("/tmp/mixed.mp4", 1)] = HdrFormat::HDR10;

    const auto table = buildVideoStreamColorTable(formats, VideoColorOptions::original());

    const auto uniform_fallback = table.find("/tmp/./sub/../uniform.mp4", -1);
    ASSERT_TRUE(uniform_fallback.has_value());
    EXPECT_EQ(uniform_fallback->hdr_format, HdrFormat::SDR);
    EXPECT_EQ(uniform_fallback->operation, ResolvedVideoColor::Operation::Identity);

    EXPECT_FALSE(table.find("/tmp/mixed.mp4", -1).has_value());
    const auto mixed_s0 = table.find("/tmp/mixed.mp4", 0);
    const auto mixed_s1 = table.find("/tmp/mixed.mp4", 1);
    ASSERT_TRUE(mixed_s0.has_value());
    ASSERT_TRUE(mixed_s1.has_value());
    EXPECT_EQ(mixed_s0->hdr_format, HdrFormat::SDR);
    EXPECT_EQ(mixed_s1->hdr_format, HdrFormat::HDR10);
    // Explicit stream lookup must never fall back to a file-level uniform entry for an unlisted stream.
    EXPECT_FALSE(table.find("/tmp/uniform.mp4", 2).has_value());
}

TEST(VideoColorResolution, MixedHdrAndUntaggedContainerNeverLeaksHdrToUntaggedStream) {
    using namespace lfs::io::video;

    // Container with stream 0 = HDR10 and stream 1 = UNKNOWN (untagged).
    VideoStreamSourceColors mixed_unknown;
    mixed_unknown[VideoColorStreamKey::make("/tmp/mixed_untagged.mp4", 0)] = HdrFormat::HDR10;
    mixed_unknown[VideoColorStreamKey::make("/tmp/mixed_untagged.mp4", 1)] = HdrFormat::UNKNOWN;

    const auto table = buildVideoStreamColorTable(mixed_unknown, VideoColorOptions::hdrToSdr());
    EXPECT_FALSE(table.find("/tmp/mixed_untagged.mp4", -1).has_value());
    const auto s0 = table.find("/tmp/mixed_untagged.mp4", 0);
    const auto s1 = table.find("/tmp/mixed_untagged.mp4", 1);
    ASSERT_TRUE(s0.has_value());
    ASSERT_TRUE(s1.has_value());
    EXPECT_EQ(s0->operation, ResolvedVideoColor::Operation::HdrToSdr);
    EXPECT_EQ(s0->hdr_format, HdrFormat::HDR10);
    EXPECT_EQ(s1->operation, ResolvedVideoColor::Operation::Identity);
    EXPECT_EQ(s1->hdr_format, HdrFormat::UNKNOWN);

    // Even if only stream 0 is recorded, explicit lookup for stream 1 must return nullopt (no HDR leak).
    VideoStreamSourceColors partial;
    partial[VideoColorStreamKey::make("/tmp/partial.mp4", 0)] = HdrFormat::HDR10;
    const auto partial_table = buildVideoStreamColorTable(partial, VideoColorOptions::hdrToSdr());
    ASSERT_TRUE(partial_table.find("/tmp/partial.mp4", 0).has_value());
    EXPECT_FALSE(partial_table.find("/tmp/partial.mp4", 1).has_value());
    ASSERT_TRUE(partial_table.find("/tmp/partial.mp4", -1).has_value());

    // Single UNKNOWN stream must not produce a file-level fallback entry.
    VideoStreamSourceColors only_unknown;
    only_unknown[VideoColorStreamKey::make("/tmp/unknown_only.mp4", 0)] = HdrFormat::UNKNOWN;
    const auto unknown_table = buildVideoStreamColorTable(only_unknown, VideoColorOptions::hdrToSdr());
    EXPECT_FALSE(unknown_table.find("/tmp/unknown_only.mp4", -1).has_value());
}

TEST(VideoColorResolution, StreamTableNormalizesRelativeAndAbsoluteAliases) {
    using namespace lfs::io::video;

    const auto cwd = std::filesystem::current_path();
    const std::filesystem::path abs_path = cwd / "capture_alias_test.mp4";
    const std::filesystem::path rel_path = std::filesystem::path(".") / "capture_alias_test.mp4";

    std::map<VideoColorStreamKey, ResolvedVideoColor> resolved;
    resolved[VideoColorStreamKey::make(rel_path, 0)] =
        resolveVideoColor(VideoColorOptions::hdrToSdr(), HdrFormat::HDR10);
    const auto table = VideoStreamColorTable::fromResolved(resolved);

    const auto by_abs = table.find(abs_path, 0);
    const auto by_rel = table.find(rel_path, 0);
    const auto by_fallback = table.find(abs_path, -1);
    ASSERT_TRUE(by_abs.has_value());
    ASSERT_TRUE(by_rel.has_value());
    ASSERT_TRUE(by_fallback.has_value());
    EXPECT_EQ(*by_abs, *by_rel);
    EXPECT_EQ(*by_abs, *by_fallback);
    EXPECT_EQ(by_abs->operation, ResolvedVideoColor::Operation::HdrToSdr);
    EXPECT_EQ(by_abs->hdr_format, HdrFormat::HDR10);
}

TEST(VideoColorResolution, RuntimeAvailabilityPreflightGatesHdrWithoutProbingSdr) {
    using namespace lfs::io::video;

    int probe_calls = 0;
    const HdrTonemapAvailabilityProbe unavailable_probe = [&](std::string& err) {
        ++probe_calls;
        err = "Vulkan unavailable";
        return false;
    };
    const HdrTonemapAvailabilityProbe available_probe = [&](std::string&) {
        ++probe_calls;
        return true;
    };

    EXPECT_FALSE(isHdrToSdrAvailable(HdrFormat::SDR, nullptr, unavailable_probe));
    EXPECT_EQ(probe_calls, 0);

    std::string err;
    EXPECT_FALSE(isHdrToSdrAvailable(HdrFormat::HDR10, &err, unavailable_probe));
    EXPECT_EQ(probe_calls, 1);
    EXPECT_EQ(err, "Vulkan unavailable");

    EXPECT_TRUE(isHdrToSdrAvailable(HdrFormat::HLG, nullptr, available_probe));
    EXPECT_EQ(probe_calls, 2);
}

TEST(VideoDecoderUtils, SoftwareAv1LookupRejectsHardwareHybridAndStubDecoders) {
    using namespace lfs::io::video;

    // Independent property checks without passing stack-allocated fake AVCodec structs to
    // av_codec_is_decoder() (which accesses FFmpeg's larger private FFCodec layout).
    EXPECT_FALSE(isSoftwareVideoDecoderProps("av1", AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1,
                                             AV_CODEC_CAP_DR1, AV_CODEC_ID_AV1));
    EXPECT_FALSE(isSoftwareVideoDecoderProps("av1_qsv", AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1,
                                             AV_CODEC_CAP_HYBRID, AV_CODEC_ID_AV1));
    EXPECT_FALSE(isSoftwareVideoDecoderProps("av1_cuvid", AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1,
                                             AV_CODEC_CAP_HARDWARE, AV_CODEC_ID_AV1));
    EXPECT_FALSE(isSoftwareVideoDecoderProps("av1_unknown_hw", AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1,
                                             0, AV_CODEC_ID_AV1));
    EXPECT_TRUE(isSoftwareVideoDecoderProps("libdav1d", AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1,
                                            AV_CODEC_CAP_DR1, AV_CODEC_ID_AV1));
    EXPECT_TRUE(isSoftwareVideoDecoderProps("libaom-av1", AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1,
                                            AV_CODEC_CAP_DR1, AV_CODEC_ID_AV1));
    if (const AVCodec* real_av1_stub = avcodec_find_decoder_by_name("av1")) {
        EXPECT_FALSE(isSoftwareVideoDecoder(real_av1_stub, AV_CODEC_ID_AV1));
        EXPECT_TRUE(isHardwareOnlyVideoDecoder(real_av1_stub));
    }

    const AVCodec* av1_sw = findSoftwareVideoDecoder(AV_CODEC_ID_AV1);
    ASSERT_NE(av1_sw, nullptr) << "FFmpeg must ship a software AV1 decoder (libdav1d)";
    EXPECT_TRUE(std::strcmp(av1_sw->name, "libdav1d") == 0 ||
                std::strcmp(av1_sw->name, "libaom-av1") == 0);
    EXPECT_FALSE(isHardwareOnlyVideoDecoder(av1_sw));

    const AVCodec* h264_sw = findSoftwareVideoDecoder(AV_CODEC_ID_H264);
    ASSERT_NE(h264_sw, nullptr);
    EXPECT_FALSE(isHardwareOnlyVideoDecoder(h264_sw));

    const std::string msg = unsupportedVideoDecoderMessage(AV_CODEC_ID_AV1, true);
    EXPECT_NE(msg.find("AV1"), std::string::npos);
    EXPECT_NE(msg.find("libdav1d"), std::string::npos);
}
