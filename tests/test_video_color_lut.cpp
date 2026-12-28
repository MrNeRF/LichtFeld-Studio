/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/logger.hpp"
#include "io/video/cube_lut.cuh"
#include "io/video/cube_lut.hpp"
#include "io/video/ffmpeg_logging.hpp"
#include "io/video/log_detection.hpp"
#include "io/video/log_luts.hpp"
#include "io/video/video_color.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/frame.h>
#include <libavutil/log.h>
}

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
    namespace fs = std::filesystem;
    using namespace lfs::io::video;
    using lfs::io::HdrFormat;

    class ScratchDir {
    public:
        ScratchDir() : path_(fs::temp_directory_path() / std::format("lfs_color_lut_{:08x}", std::random_device{}())) {
            fs::create_directories(path_);
        }
        ~ScratchDir() {
            std::error_code ec;
            fs::remove_all(path_, ec);
        }
        [[nodiscard]] fs::path operator/(const std::string_view name) const { return path_ / name; }

    private:
        fs::path path_;
    };

    void writeFile(const fs::path& path, const std::string_view bytes) {
        std::ofstream(path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    // A size^3 lattice of color(r, g, b), with each coordinate in 0..1.
    std::vector<float> lattice(const int size, const std::function<RgbF(float, float, float)>& color) {
        std::vector<float> rgb;
        const auto unit = [&](const int i) { return static_cast<float>(i) / static_cast<float>(size - 1); };
        for (int b = 0; b < size; ++b)
            for (int g = 0; g < size; ++g)
                for (int r = 0; r < size; ++r) {
                    const RgbF value = color(unit(r), unit(g), unit(b));
                    rgb.insert(rgb.end(), {value.r, value.g, value.b});
                }
        return rgb;
    }

    std::string cubeText(const std::string_view header, const std::vector<float>& rgb) {
        std::string text(header);
        for (size_t i = 0; i < rgb.size(); i += 3)
            text += std::format("{} {} {}\n", rgb[i], rgb[i + 1], rgb[i + 2]);
        return text;
    }

    std::string identityCube(const std::string_view header = "LUT_3D_SIZE 2\n") {
        return cubeText(header, lattice(2, [](float r, float g, float b) { return RgbF{r, g, b}; }));
    }

    // Warm, contrasty and not separable, so channel or axis mix-ups are visible.
    std::shared_ptr<const CubeLut> testLut(const int size = 17) {
        return CubeLut::create(size, lattice(size, [](const float r, const float g, const float b) {
                                   return RgbF{std::sqrt(r) * (0.7f + 0.3f * g), g * g * (0.5f + 0.5f * b), 0.9f * b + 0.1f * r * g};
                               }));
    }

    void expectNear(const RgbF& actual, const RgbF& expected, const float tolerance = 1e-5f) {
        EXPECT_NEAR(actual.r, expected.r, tolerance);
        EXPECT_NEAR(actual.g, expected.g, tolerance);
        EXPECT_NEAR(actual.b, expected.b, tolerance);
    }

    struct FrameDeleter {
        void operator()(AVFrame* frame) const { av_frame_free(&frame); }
    };
    using FramePtr = std::unique_ptr<AVFrame, FrameDeleter>;

    FramePtr makeFrame(const AVPixelFormat format, const int width, const int height,
                       const AVColorSpace matrix = AVCOL_SPC_BT709) {
        FramePtr frame(av_frame_alloc());
        frame->format = format;
        frame->width = width;
        frame->height = height;
        frame->colorspace = matrix;
        frame->color_range = AVCOL_RANGE_MPEG;
        frame->chroma_location = AVCHROMA_LOC_LEFT;
        EXPECT_GE(av_frame_get_buffer(frame.get(), 64), 0);
        return frame;
    }

    // Fills NV12 or P010 with smooth, colorful limited-range content plus noise.
    FramePtr makeTestPicture(const AVPixelFormat format, const int width, const int height) {
        auto frame = makeFrame(format, width, height);
        const bool wide = format == AV_PIX_FMT_P010LE;
        std::mt19937 random(7);
        const auto put = [&](const int plane, const int x, const int y, const double normalized, const int low, const int high) {
            const double code = std::clamp(low + normalized * (high - low) + static_cast<double>(random() % 5) - 2.0,
                                           static_cast<double>(low), static_cast<double>(high));
            uint8_t* const row = frame->data[plane] + static_cast<ptrdiff_t>(y) * frame->linesize[plane];
            if (wide)
                reinterpret_cast<uint16_t*>(row)[x] = static_cast<uint16_t>(static_cast<int>(code * 4.0) << 6);
            else
                row[x] = static_cast<uint8_t>(code);
        };
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                put(0, x, y, 0.5 + 0.5 * std::sin(x * 0.05) * std::cos(y * 0.03), 16, 235);
        for (int y = 0; y < (height + 1) / 2; ++y)
            for (int x = 0; x < (width + 1) / 2; ++x) {
                put(1, 2 * x, y, 0.5 + 0.4 * std::sin(x * 0.07 + y * 0.02), 16, 240);
                put(1, 2 * x + 1, y, 0.5 + 0.4 * std::cos(x * 0.04 - y * 0.05), 16, 240);
            }
        return frame;
    }

    std::vector<uint8_t> convertCpu(const AVFrame& frame, const CubeLut* const lut, const int width, const int height) {
        std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);
        yuvToRgbLutCpu(yuvSurfaceFromFrame(frame, nullptr, true), lut, rgb.data(), width, height);
        return rgb;
    }
} // namespace

TEST(CubeLutParser, ReadsRedFastestLatticeWithCommentsAndWindowsLineEndings) {
    const auto rgb = lattice(3, [](float r, float g, float b) { return RgbF{r, g * 0.5f, b * 0.25f}; });
    std::string text = cubeText("# made by a test\nTITLE \"My look\"\n\nLUT_3D_SIZE 3\n", rgb);
    const auto lut = parseCubeLut(text);
    ASSERT_EQ(lut->size(), 3);
    ASSERT_EQ(lut->lattice().size(), 27u);
    EXPECT_FLOAT_EQ(lut->lattice()[1].r, 0.5f);
    EXPECT_FLOAT_EQ(lut->lattice()[3].g, 0.25f);
    EXPECT_FLOAT_EQ(lut->lattice()[9].b, 0.125f);

    std::string windows = "\xEF\xBB\xBF";
    for (const char c : text) {
        if (c == '\n')
            windows += '\r';
        windows += c;
    }
    EXPECT_EQ(parseCubeLut(windows)->contentHash(), lut->contentHash());
}

TEST(CubeLutParser, ContentHashIgnoresTextAndCoversDomainAndColors) {
    const auto plain = parseCubeLut(identityCube())->contentHash();
    EXPECT_EQ(parseCubeLut(identityCube("# other\nTITLE \"x\"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n"))->contentHash(), plain);
    EXPECT_EQ(parseCubeLut(identityCube("LUT_3D_SIZE 2\nLUT_3D_INPUT_RANGE 0.0 1.0\n"))->contentHash(), plain);
    EXPECT_NE(parseCubeLut(identityCube("LUT_3D_SIZE 2\nDOMAIN_MAX 1 1 2\n"))->contentHash(), plain);
    EXPECT_NE(testLut(2)->contentHash(), plain);
}

TEST(CubeLutParser, RejectsMalformedAndUnsupportedFiles) {
    const std::string body = identityCube("");
    const std::string lines[] = {
        "",
        body,                                                  // no size
        "LUT_3D_SIZE 1\n0 0 0\n",                              // too small
        "LUT_3D_SIZE 66\n",                                    // too large
        "LUT_3D_SIZE two\n" + body,                            // not a number
        "LUT_3D_SIZE 2.5\n" + body,                            // not an integer
        "LUT_3D_SIZE 2 2\n" + body,                            // trailing value
        "LUT_3D_SIZE 2\nLUT_3D_SIZE 2\n" + body,               // duplicate
        "LUT_3D_SIZE 2\n0 0 0\n",                              // truncated
        "LUT_3D_SIZE 2\n" + body + "1 1 1\n",                  // too many
        "LUT_3D_SIZE 2\n0 0\n",                                // short row
        "LUT_3D_SIZE 2\n0 0 0 0\n",                            // long row
        "LUT_3D_SIZE 2\n0 0 0x1\n",                            // garbage suffix
        "LUT_3D_SIZE 2\n0 0 1e99\n",                           // out of float range
        "LUT_3D_SIZE 2\n" + body + "TITLE \"late\"\n",         // keyword after colors
        "LUT_1D_SIZE 2\n0 0 0\n1 1 1\n",                       // 1D
        "LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n0 0 0\n1 1 1\n" + body, // shaper
        "LUT_1D_INPUT_RANGE 0 1\nLUT_3D_SIZE 2\n" + body,      // shaper range
        "LUT_3D_SIZE 2\nLUT_IN_VIDEO_RANGE\n" + body,          // changes the meaning of the input
        "LUT_3D_SIZE 2\nDOMAIN_MIN 0 0\n" + body,
        "LUT_3D_SIZE 2\nDOMAIN_MIN 1 0 0\n" + body, // empty domain
        "LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nLUT_3D_INPUT_RANGE 0 1\n" + body,
        "LUT_3D_SIZE 2\nLUT_3D_INPUT_RANGE 1 0\n" + body,
    };
    for (const auto& text : lines)
        EXPECT_THROW((void)parseCubeLut(text), std::invalid_argument) << text;
    for (const std::string_view value : {"nan", "inf", "-inf"})
        EXPECT_THROW((void)parseCubeLut(std::format("LUT_3D_SIZE 2\n{} 0 0\n", value)), std::invalid_argument) << value;

    auto colors = lattice(2, [](float r, float g, float b) { return RgbF{r, g, b}; });
    colors[5] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW((void)CubeLut::create(2, colors), std::invalid_argument);
}

TEST(CubeLutParser, EditingTheFileDoesNotChangeLoadedOptions) {
    const ScratchDir dir;
    const auto path = dir / "My Look.CUBE";
    writeFile(path, identityCube());
    const auto options = parseVideoColorOptions(path.string());
    EXPECT_EQ(options.mode, VideoColorMode::Cube);
    EXPECT_EQ(options.cube_path, path); // the case of the path is kept
    EXPECT_EQ(videoColorSpec(options), path.string());
    EXPECT_EQ(loadCubeLut(path), options.lut);
    const auto before = resolveVideoColor(options, HdrFormat::SDR);

    writeFile(path, identityCube("LUT_3D_SIZE 2\nDOMAIN_MAX 2 2 2\n"));
    EXPECT_EQ(resolveVideoColor(options, HdrFormat::SDR), before);
    const auto reloaded = VideoColorOptions::cube(path);
    EXPECT_NE(reloaded, options);
    EXPECT_NE(resolveVideoColor(reloaded, HdrFormat::SDR).fingerprint, before.fingerprint);

    fs::remove(path);
    EXPECT_EQ(resolveVideoColor(options, HdrFormat::SDR), before);
    EXPECT_THROW((void)loadCubeLut(path), std::runtime_error);
}

TEST(CubeLutSampling, InterpolatesEachOfTheSixTetrahedra) {
    // Distinct corner colors make every wrong corner or weight visible.
    std::vector<float> corners;
    for (int i = 0; i < 8; ++i)
        for (const float value : {0.11f * static_cast<float>(i * i), 1.0f - 0.07f * static_cast<float>(i * i), 0.3f * static_cast<float>(i % 3)})
            corners.push_back(value);
    const auto lut = CubeLut::create(2, corners);
    const auto view = cubeLutView(*lut);
    const auto corner = [&](const int index) { return lut->lattice()[static_cast<size_t>(index)]; };

    std::array<float, 3> fractions{0.2f, 0.5f, 0.9f};
    int regions = 0;
    do {
        // Reference: visit the axes from the largest fraction to the smallest.
        std::array axes{0, 1, 2};
        std::ranges::sort(axes, [&](const int a, const int b) { return fractions[a] > fractions[b]; });
        const std::array path{0, 1 << axes[0], (1 << axes[0]) | (1 << axes[1]), 7};
        const std::array weights{1.0f - fractions[axes[0]], fractions[axes[0]] - fractions[axes[1]],
                                 fractions[axes[1]] - fractions[axes[2]], fractions[axes[2]]};
        RgbF expected;
        for (int i = 0; i < 4; ++i) {
            expected.r += weights[i] * corner(path[i]).r;
            expected.g += weights[i] * corner(path[i]).g;
            expected.b += weights[i] * corner(path[i]).b;
        }
        expectNear(sampleCubeLut(view, {fractions[0], fractions[1], fractions[2]}), expected);
        ++regions;
    } while (std::ranges::next_permutation(fractions).found);
    EXPECT_EQ(regions, 6);

    for (int i = 0; i < 8; ++i)
        expectNear(sampleCubeLut(view, {float(i & 1), float((i >> 1) & 1), float(i >> 2)}), {corner(i).r, corner(i).g, corner(i).b});
}

TEST(CubeLutSampling, NormalizesTheInputByTheDomainAndClampsOutsideIt) {
    const auto rgb = lattice(5, [](float r, float g, float b) { return RgbF{r, g, b}; });
    const auto lut = CubeLut::create(5, rgb, {-1.0f, 0.0f, 0.25f}, {1.0f, 2.0f, 0.75f});
    const auto view = cubeLutView(*lut);
    expectNear(sampleCubeLut(view, {0.0f, 0.5f, 0.5f}), {0.5f, 0.25f, 0.5f});
    expectNear(sampleCubeLut(view, {-7.0f, -1.0f, 0.1f}), {0.0f, 0.0f, 0.0f});
    expectNear(sampleCubeLut(view, {7.0f, 9.0f, 0.9f}), {1.0f, 1.0f, 1.0f});

    const auto ranged = parseCubeLut(cubeText("LUT_3D_SIZE 5\nLUT_3D_INPUT_RANGE 0.0 4.0\n", rgb));
    expectNear(sampleCubeLut(cubeLutView(*ranged), {1.0f, 2.0f, 3.0f}), {0.25f, 0.5f, 0.75f});
}

TEST(LogProfiles, CurvesMatchThePublishedCodeValues) {
    // 10-bit code values of 18% grey and 90% white from each vendor's documentation.
    const auto expect_code = [](const std::string_view id, const double code, const double linear) {
        EXPECT_NEAR(decodeLogValue(id, code / 1023.0), linear, linear * 0.01) << id;
    };
    expect_code("sony-slog3", 420, 0.18);
    expect_code("sony-slog3", 598, 0.90);
    expect_code("panasonic-vlog", 433, 0.18);
    expect_code("panasonic-vlog", 602, 0.90);
    expect_code("dji-dlog", 408, 0.18);
    expect_code("dji-dlog", 586, 0.90);
    expect_code("gopro-gplog2", 554, 0.18);
    expect_code("apple-log", 0.488272 * 1023.0, 0.18);
    EXPECT_NEAR(decodeLogValue("sony-slog3", 95.0 / 1023.0), 0.0, 1e-9);
    EXPECT_NEAR(decodeLogValue("panasonic-vlog", 0.125), 0.0, 1e-9);
    EXPECT_NEAR(decodeLogValue("dji-dlog", 0.0929), 0.0, 1e-9);
    EXPECT_NEAR(decodeLogValue("gopro-gplog", 0.0), 0.0, 1e-9);
    EXPECT_NEAR(decodeLogValue("gopro-gplog", 1.0), std::exp2(1.8), 1e-9);
}

TEST(LogProfiles, DLogMFollowsTheMeasuredExposureSeries) {
    // Stops relative to 18% grey, averaged over the two measured cameras.
    EXPECT_NEAR(decodeLogValue("dji-dlog-m", 0.0), 0.0, 1e-9);
    EXPECT_NEAR(decodeLogValue("dji-dlog-m", 0.414), 0.18, 1e-9);
    for (const auto& [code, stops] : {std::pair{0.2, -2.1}, std::pair{0.6, 1.2}, std::pair{0.8, 2.65}, std::pair{1.0, 4.25}})
        EXPECT_NEAR(std::log2(decodeLogValue("dji-dlog-m", code) / 0.18), stops, 0.35) << code;
}

TEST(LogProfiles, CurvesAreContinuousAndIncreasing) {
    for (const LogProfile& profile : logProfiles()) {
        double previous = decodeLogValue(profile.id, 0.0);
        for (int i = 1; i <= 4096; ++i) {
            const double value = decodeLogValue(profile.id, i / 4096.0);
            EXPECT_GE(value, previous) << profile.id << " at " << i;
            EXPECT_LT(value - previous, 0.004 + 0.004 * std::abs(value)) << profile.id << " at " << i;
            previous = value;
        }
    }
}

TEST(LogProfiles, BakedConversionsKeepNeutralsAndMiddleGrey) {
    ASSERT_EQ(logProfiles().size(), 7u);
    for (const LogProfile& profile : logProfiles()) {
        SCOPED_TRACE(profile.id);
        const auto lut = logProfileLut(profile.id);
        EXPECT_EQ(lut->size(), 33);
        EXPECT_EQ(lut, logProfileLut(profile.id)); // baked once
        const auto view = cubeLutView(*lut);
        float previous = -1.0f;
        for (int i = 0; i <= 1023; ++i) {
            const float code = static_cast<float>(i) / 1023.0f;
            const RgbF out = sampleCubeLut(view, {code, code, code});
            EXPECT_NEAR(out.r, out.g, 1e-3f);
            EXPECT_NEAR(out.b, out.g, 1e-3f);
            EXPECT_GE(out.g, previous - 1e-6f);
            previous = out.g;
            if (std::abs(decodeLogValue(profile.id, code) - 0.18) < 5e-4) {
                EXPECT_NEAR(out.g, 0.409f, 0.004f); // Rec.709 encodes 18% grey as 0.409
            }
        }
        EXPECT_GT(previous, 0.97f);
        EXPECT_LE(previous, 1.0f);
    }
    EXPECT_NE(logProfileLut("gopro-gplog")->contentHash(), logProfileLut("gopro-gplog2")->contentHash());
}

TEST(LogProfiles, OnlyTheUndocumentedCurveIsMarkedApproximate) {
    for (const LogProfile& profile : logProfiles())
        EXPECT_EQ(profile.approximate, profile.id == "dji-dlog-m") << profile.id;
    EXPECT_EQ(findLogProfile("sony-slog2"), nullptr);
    EXPECT_THROW((void)logProfileLut("sony-slog2"), std::invalid_argument);
}

TEST(VideoColorLutResolution, AutoFollowsHdrThenRecordedLogThenOriginal) {
    using Operation = ResolvedVideoColor::Operation;
    const auto automatic = VideoColorOptions::autoMode();
    const auto log = resolveVideoColor(automatic, {HdrFormat::SDR, "dji-dlog"});
    EXPECT_EQ(log.operation, Operation::Lut3D);
    EXPECT_EQ(log.lut, logProfileLut("dji-dlog"));
    EXPECT_EQ(resolveVideoColor(automatic, {HdrFormat::HLG, "dji-dlog"}).operation, Operation::HdrToSdr);
    EXPECT_EQ(resolveVideoColor(automatic, HdrFormat::SDR).operation, Operation::Identity);
    // The other modes never pick up a recorded Log profile on their own.
    EXPECT_EQ(resolveVideoColor(VideoColorOptions::original(), {HdrFormat::SDR, "dji-dlog"}).operation, Operation::Identity);
    EXPECT_EQ(resolveVideoColor(VideoColorOptions::hdrToSdr(), {HdrFormat::SDR, "dji-dlog"}).operation, Operation::Identity);

    // Same pixels, same fingerprint: staged images survive a switch from Automatic to the profile.
    const auto chosen = resolveVideoColor(VideoColorOptions::builtin("dji-dlog"), log.source());
    EXPECT_EQ(chosen.fingerprint, log.fingerprint);
    EXPECT_EQ(resolveVideoColor(automatic, log.source()), log);
    EXPECT_NE(resolveVideoColor(VideoColorOptions::builtin("sony-slog3"), log.source()).fingerprint, log.fingerprint);
}

TEST(VideoColorLutResolution, LutSettlesStreamsWithUnknownTransfer) {
    VideoStreamSourceColors sources;
    sources[VideoColorStreamKey::make("/tmp/untagged.mp4", 0)] = {HdrFormat::UNKNOWN, "dji-dlog-m"};
    const auto automatic = VideoStreamColorTable::build(sources, VideoColorOptions::autoMode()).find("/tmp/untagged.mp4", -1);
    ASSERT_TRUE(automatic);
    EXPECT_TRUE(automatic->settled());
    EXPECT_EQ(automatic->operation, ResolvedVideoColor::Operation::Lut3D);
    const auto original = VideoStreamColorTable::build(sources, VideoColorOptions::original());
    EXPECT_FALSE(original.find("/tmp/untagged.mp4", -1));
    EXPECT_FALSE(original.find("/tmp/untagged.mp4", 0)->settled());
}

TEST(VideoColorPathOverrides, ForPathReturnsTheFlatSettingsOfOneFile) {
    const ScratchDir dir;
    writeFile(dir / "a.mp4", "a");
    writeFile(dir / "b.mp4", "b");
    auto options = VideoColorOptions::autoMode();
    auto nested = VideoColorOptions::builtin("sony-slog3");
    nested.setPathOverride(dir / "b.mp4", VideoColorOptions::original());
    options.setPathOverride(dir / "a.mp4", nested);

    // Any spelling of the path finds the override, which never carries overrides of its own.
    for (const auto& path : {dir / "a.mp4", dir / "." / "a.mp4", dir / "missing" / ".." / "a.mp4"}) {
        const auto color = options.forPath(path);
        EXPECT_EQ(videoColorSpec(color), "builtin:sony-slog3") << path;
        EXPECT_TRUE(color.per_path_overrides.empty());
    }
    EXPECT_EQ(options.forPath(dir / "b.mp4"), VideoColorOptions::autoMode());
    EXPECT_THROW(options.setPathOverride({}, VideoColorOptions::original()), std::invalid_argument);

    EXPECT_NE(options, VideoColorOptions::autoMode());
    auto same = VideoColorOptions::autoMode();
    same.setPathOverride(dir / "a.mp4", VideoColorOptions::builtin("sony-slog3"));
    EXPECT_EQ(options, same);
    same.setPathOverride(dir / "a.mp4", VideoColorOptions::builtin("apple-log"));
    EXPECT_NE(options, same);
}

TEST(VideoColorPathOverrides, SecondLensOfASplitRecordingFollowsTheFirst) {
    auto options = VideoColorOptions::autoMode();
    options.setPathOverride("/rec/VID_20260101_120000_00_001.insv", VideoColorOptions::original());
    EXPECT_EQ(options.forPath("/rec/VID_20260101_120000_10_001.insv").mode, VideoColorMode::Original);
    options.setPathOverride("/rec/VID_20260101_120000_10_001.insv", VideoColorOptions::hdrToSdr());
    EXPECT_EQ(options.forPath("/rec/VID_20260101_120000_10_001.insv").mode, VideoColorMode::HdrToSdr);
    EXPECT_EQ(options.forPath("/rec/VID_20260101_120000_00_001.insv").mode, VideoColorMode::Original);
}

TEST(VideoColorPathOverrides, StreamTableResolvesEveryFileByItsOwnSettings) {
    const auto lut = testLut();
    auto options = VideoColorOptions::autoMode();
    options.setPathOverride("/clips/original.mp4", VideoColorOptions::original());
    options.setPathOverride("/clips/custom.mp4", {VideoColorMode::Cube, {}, "look.cube", lut, {}});
    const VideoStreamSourceColors sources{
        {{"/clips/auto.mp4", 0}, {HdrFormat::SDR, "dji-dlog-m"}},
        {{"/clips/plain.mp4", 0}, {HdrFormat::SDR}},
        {{"/clips/original.mp4", 0}, {HdrFormat::SDR, "dji-dlog-m"}},
        {{"/clips/custom.mp4", 0}, {HdrFormat::HDR10}},
        {{"/clips/custom.mp4", 1}, {HdrFormat::HDR10}}};
    const auto table = VideoStreamColorTable::build(sources, options);

    using Operation = ResolvedVideoColor::Operation;
    const auto find = [&](const char* path, const int stream = -1) { return table.find(path, stream).value(); };
    EXPECT_EQ(find("/clips/auto.mp4").lut, logProfileLut("dji-dlog-m"));
    EXPECT_EQ(find("/clips/plain.mp4").operation, Operation::Identity);
    EXPECT_EQ(find("/clips/original.mp4").operation, Operation::Identity);
    EXPECT_EQ(find("/clips/custom.mp4").lut, lut);
    EXPECT_EQ(find("/clips/custom.mp4", 1).lut, lut);

    // The fingerprints keep caches of differently converted files apart.
    EXPECT_NE(find("/clips/auto.mp4").fingerprint, find("/clips/original.mp4").fingerprint);
    EXPECT_NE(find("/clips/auto.mp4").fingerprint, find("/clips/custom.mp4").fingerprint);
    EXPECT_EQ(find("/clips/plain.mp4").fingerprint, find("/clips/original.mp4").fingerprint);
    EXPECT_NE(table, VideoStreamColorTable::build(sources, VideoColorOptions::autoMode()));
}

TEST(InputLut, NamesALogProfileOrACubeFile) {
    EXPECT_EQ(loadInputLut(""), nullptr);
    EXPECT_EQ(loadInputLut("builtin:sony-slog3"), logProfileLut("sony-slog3"));
    EXPECT_FALSE(inputLutProblem("builtin:sony-slog3").has_value());
    for (const std::string spec : {"auto", "original", "hdr_to_sdr", "builtin:nope", "look.png", "/no/such/look.cube"})
        EXPECT_TRUE(inputLutProblem(spec).has_value()) << spec;
}

TEST(InputLut, LoadedColorsOutliveTheirFile) {
    const ScratchDir dir;
    const auto path = dir / "look.cube";
    writeFile(path, identityCube());
    const auto lut = loadInputLut(path.string());
    const auto hash = lut->contentHash();
    writeFile(path, cubeText("LUT_3D_SIZE 2\n", std::vector<float>(24, 0.5f)));
    EXPECT_FALSE(inputLutProblem(path.string()).has_value());
    EXPECT_EQ(lut->contentHash(), hash);
    EXPECT_FLOAT_EQ(lut->lattice().front().r, 0.0f);
    EXPECT_NE(loadInputLut(path.string())->contentHash(), hash);
    fs::remove(path);
    EXPECT_TRUE(inputLutProblem(path.string()).has_value());
    EXPECT_FLOAT_EQ(lut->lattice().back().r, 1.0f);
}

TEST(CubeLutParser, ReloadsAnEditThatKeepsSizeAndModificationTime) {
    const ScratchDir dir;
    const auto path = dir / "look.cube";
    writeFile(path, cubeText("LUT_3D_SIZE 2\n", std::vector<float>(24, 0.25f)));
    const auto size = fs::file_size(path);
    const auto modified = fs::last_write_time(path);
    const auto before = loadCubeLut(path);
    EXPECT_EQ(loadCubeLut(path), before);
    writeFile(path, cubeText("LUT_3D_SIZE 2\n", std::vector<float>(24, 0.75f)));
    fs::last_write_time(path, modified);
    ASSERT_EQ(fs::file_size(path), size);
    ASSERT_EQ(fs::last_write_time(path), modified);
    EXPECT_FLOAT_EQ(loadCubeLut(path)->lattice().front().r, 0.75f);
}

TEST(ChwLutCuda, MatchesTheCpuSamplerInPlaceAndOutOfPlace) {
    constexpr size_t width = 131, height = 47; // not a multiple of the kernel's block
    constexpr size_t pixels = width * height;
    std::mt19937 random(11);
    std::uniform_real_distribution<float> value(-0.2f, 1.2f);
    std::vector<float> input(pixels * 3);
    std::ranges::generate(input, [&] { return value(random); });

    const size_t bytes = input.size() * sizeof(float);
    void* memory = nullptr;
    ASSERT_EQ(cudaMalloc(&memory, 2 * bytes), cudaSuccess);
    const std::unique_ptr<void, decltype(&cudaFree)> owner(memory, &cudaFree);
    auto* const source = static_cast<float*>(memory);
    float* const target = source + input.size();
    const auto domain_lut = CubeLut::create(
        5, lattice(5, [](const float r, const float g, const float b) { return RgbF{1.2f * r - 0.1f, g * b, 1.0f - b}; }),
        {-0.1f, 0.0f, 0.1f}, {1.1f, 1.0f, 0.9f});
    for (const auto& lut : {testLut(), domain_lut, logProfileLut("dji-dlog-m")}) {
        const auto view = cubeLutView(*lut);
        for (float* const output : {target, source}) {
            ASSERT_EQ(cudaMemcpy(source, input.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
            applyCubeLutChwCuda(source, output, width, height, *lut, nullptr);
            std::vector<float> actual(input.size());
            ASSERT_EQ(cudaMemcpy(actual.data(), output, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
            float difference = 0.0f;
            for (size_t i = 0; i < pixels; ++i) {
                const RgbF rgb = sampleCubeLut(view, {input[i], input[pixels + i], input[2 * pixels + i]});
                const std::array expected{rgb.r, rgb.g, rgb.b};
                for (size_t c = 0; c < 3; ++c)
                    difference = std::max(difference, std::abs(actual[c * pixels + i] - std::clamp(expected[c], 0.0f, 1.0f)));
            }
            EXPECT_LE(difference, 2e-5f);
        }
    }
    EXPECT_THROW(applyCubeLutChwCuda(nullptr, target, width, height, *domain_lut, nullptr), std::invalid_argument);
}

// Each LUT is new to the device, so a kernel that overtakes its upload reads unfinished samples.
TEST(ChwLutCuda, FirstUseOnANonBlockingStreamWaitsForTheUpload) {
    constexpr size_t width = 64, height = 64;
    constexpr size_t pixels = width * height;
    std::mt19937 random(5);
    std::uniform_real_distribution<float> value(0.0f, 1.0f);
    std::vector<float> input(pixels * 3);
    std::ranges::generate(input, [&] { return value(random); });
    const size_t bytes = input.size() * sizeof(float);
    void* memory = nullptr;
    ASSERT_EQ(cudaMalloc(&memory, 2 * bytes), cudaSuccess);
    const std::unique_ptr<void, decltype(&cudaFree)> owner(memory, &cudaFree);
    auto* const source = static_cast<float*>(memory);
    ASSERT_EQ(cudaMemcpy(source, input.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    // More LUTs than the device cache holds, so evicted ones are freed right after their kernel was enqueued.
    for (int i = 0; i < 12; ++i) {
        const float gain = 1.0f - 0.05f * static_cast<float>(i);
        const auto lut = CubeLut::create(CubeLut::kMaxSize, lattice(CubeLut::kMaxSize, [&](const float r, const float g, const float b) {
                                             return RgbF{gain * r, gain * g * g, gain * (1.0f - b)};
                                         }));
        applyCubeLutChwCuda(source, source + input.size(), width, height, *lut, stream);
        std::vector<float> actual(input.size());
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(actual.data(), source + input.size(), bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        const auto view = cubeLutView(*lut);
        float difference = 0.0f;
        for (size_t p = 0; p < pixels; ++p) {
            const RgbF rgb = sampleCubeLut(view, {input[p], input[pixels + p], input[2 * pixels + p]});
            difference = std::max({difference, std::abs(actual[p] - rgb.r), std::abs(actual[pixels + p] - rgb.g),
                                   std::abs(actual[2 * pixels + p] - rgb.b)});
        }
        EXPECT_LE(difference, 2e-5f) << i;
    }
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(YuvSurface, DescribesTheDecodersPixelFormats) {
    const auto p010 = yuvSurfaceFromFrame(*makeFrame(AV_PIX_FMT_P010LE, 7, 5), nullptr, true);
    EXPECT_TRUE(p010.wide);
    EXPECT_EQ(p010.sample_shift, 6);
    EXPECT_EQ(p010.u.step, 2);
    EXPECT_EQ(p010.v.data - p010.u.data, 2);
    EXPECT_EQ(p010.chroma_width, 4);
    EXPECT_EQ(p010.chroma_height, 3);
    EXPECT_FLOAT_EQ(p010.chroma_offset_x, 0.0f);
    EXPECT_FLOAT_EQ(p010.chroma_offset_y, 0.5f);

    const auto planar = yuvSurfaceFromFrame(*makeFrame(AV_PIX_FMT_YUV422P10LE, 8, 6), nullptr, true);
    EXPECT_EQ(planar.sample_shift, 0);
    EXPECT_EQ(planar.u.step, 1);
    EXPECT_EQ(planar.chroma_height, 6);
    EXPECT_FLOAT_EQ(planar.chroma_scale_y, 1.0f);
    EXPECT_FLOAT_EQ(planar.chroma_offset_y, 0.0f);

    for (const auto format : {AV_PIX_FMT_RGB24, AV_PIX_FMT_GBRP10LE, AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV420P10BE})
        EXPECT_THROW((void)yuvSurfaceFromFrame(*makeFrame(format, 8, 6), nullptr, true), std::invalid_argument);
}

TEST(YuvSurface, UsesTheDeclaredMatrixAndSensibleDefaults) {
    const auto red_gain = [](const AVColorSpace matrix, const int height, const bool transformed) {
        return yuvSurfaceFromFrame(*makeFrame(AV_PIX_FMT_NV12, 8, height, matrix), nullptr, transformed).r_v;
    };
    EXPECT_NEAR(red_gain(AVCOL_SPC_BT709, 8, true), 1.5748f, 1e-4f);
    EXPECT_NEAR(red_gain(AVCOL_SPC_SMPTE170M, 1080, true), 1.402f, 1e-4f);
    EXPECT_NEAR(red_gain(AVCOL_SPC_BT2020_NCL, 8, true), 1.4746f, 1e-4f);
    EXPECT_NEAR(red_gain(AVCOL_SPC_UNSPECIFIED, 1080, true), 1.5748f, 1e-4f);
    EXPECT_NEAR(red_gain(AVCOL_SPC_UNSPECIFIED, 480, true), 1.402f, 1e-4f);
    EXPECT_NEAR(red_gain(AVCOL_SPC_UNSPECIFIED, 1080, false), 1.402f, 1e-4f);

    auto frame = makeFrame(AV_PIX_FMT_NV12, 8, 8);
    frame->chroma_location = AVCHROMA_LOC_UNSPECIFIED;
    EXPECT_FLOAT_EQ(yuvSurfaceFromFrame(*frame, nullptr, true).chroma_offset_x, 0.0f);
    EXPECT_FLOAT_EQ(yuvSurfaceFromFrame(*frame, nullptr, false).chroma_offset_x, 0.5f);
}

TEST(YuvSurface, ConvertsLimitedAndFullRangeReferenceColors) {
    struct Case {
        int y, u, v;
        std::array<int, 3> rgb;
        AVColorRange range;
    };
    // 10-bit BT.709.
    for (const Case& c : {Case{64, 512, 512, {0, 0, 0}, AVCOL_RANGE_MPEG}, Case{940, 512, 512, {255, 255, 255}, AVCOL_RANGE_MPEG},
                          Case{250, 409, 960, {255, 0, 0}, AVCOL_RANGE_MPEG}, Case{691, 167, 105, {0, 255, 0}, AVCOL_RANGE_MPEG},
                          Case{127, 960, 471, {0, 0, 255}, AVCOL_RANGE_MPEG}, Case{1023, 512, 512, {255, 255, 255}, AVCOL_RANGE_JPEG},
                          Case{512, 512, 512, {128, 128, 128}, AVCOL_RANGE_JPEG}}) {
        auto frame = makeFrame(AV_PIX_FMT_YUV420P10LE, 4, 4);
        frame->color_range = c.range;
        for (int plane = 0; plane < 3; ++plane)
            for (int y = 0; y < (plane ? 2 : 4); ++y)
                std::fill_n(reinterpret_cast<uint16_t*>(frame->data[plane] + static_cast<ptrdiff_t>(y) * frame->linesize[plane]),
                            plane ? 2 : 4, static_cast<uint16_t>(plane == 0 ? c.y : plane == 1 ? c.u
                                                                                               : c.v));
        const auto rgb = convertCpu(*frame, nullptr, 4, 4);
        for (int channel = 0; channel < 3; ++channel)
            EXPECT_NEAR(rgb[channel], c.rgb[channel], 1) << c.y << " " << c.u << " " << c.v;
    }
}

TEST(FrameColorimetry, SonyLogIsFullRangeUnlessTheVideoSaysOtherwise) {
    const auto slog3 = resolveVideoColor(VideoColorOptions::autoMode(), {HdrFormat::SDR, "sony-slog3"});
    EXPECT_TRUE(slog3.default_full_range);
    EXPECT_TRUE(resolveVideoColor(VideoColorOptions::builtin("sony-slog3"), HdrFormat::SDR).default_full_range);
    EXPECT_FALSE(resolveVideoColor(VideoColorOptions::builtin("dji-dlog"), HdrFormat::SDR).default_full_range);
    EXPECT_FALSE(resolveVideoColor(VideoColorOptions::original(), {HdrFormat::SDR, "sony-slog3"}).default_full_range);

    auto frame = makeTestPicture(AV_PIX_FMT_P010LE, 32, 16);
    const auto convert = [&](const AVColorRange range, const AVCodecParameters* const stream = nullptr) {
        frame->color_range = range;
        std::vector<uint8_t> rgb(32 * 16 * 3);
        frameToRgbLutCpu(*frame, stream, *slog3.lut, slog3.default_full_range, rgb.data(), 32, 16);
        return rgb;
    };
    const auto full = convert(AVCOL_RANGE_JPEG);
    const auto limited = convert(AVCOL_RANGE_MPEG);
    ASSERT_NE(full, limited);
    EXPECT_EQ(convert(AVCOL_RANGE_UNSPECIFIED), full);

    const std::unique_ptr<AVCodecParameters, void (*)(AVCodecParameters*)> stream(
        avcodec_parameters_alloc(), [](AVCodecParameters* parameters) { avcodec_parameters_free(&parameters); });
    stream->color_range = AVCOL_RANGE_MPEG;
    EXPECT_EQ(convert(AVCOL_RANGE_UNSPECIFIED, stream.get()), limited);
    EXPECT_FALSE(frameColorimetry(*frame, stream.get(), true, true).full_range);
    EXPECT_TRUE(frameColorimetry(*frame, nullptr, true, true).full_range);
    EXPECT_FALSE(frameColorimetry(*frame, nullptr, true).full_range);
}

TEST(FrameColorimetry, ReportsTheFallbackMatrixAndSiting) {
    auto frame = makeFrame(AV_PIX_FMT_NV12, 8, 1080, AVCOL_SPC_UNSPECIFIED);
    frame->chroma_location = AVCHROMA_LOC_UNSPECIFIED;
    EXPECT_EQ(frameColorimetry(*frame, nullptr, true).matrix, AVCOL_SPC_BT709);
    EXPECT_EQ(frameColorimetry(*frame, nullptr, true).chroma_location, AVCHROMA_LOC_LEFT);
    EXPECT_EQ(frameColorimetry(*frame, nullptr, false).matrix, AVCOL_SPC_SMPTE170M);
    EXPECT_EQ(frameColorimetry(*frame, nullptr, false).chroma_location, AVCHROMA_LOC_CENTER);
    EXPECT_EQ(frameColorimetry(*makeFrame(AV_PIX_FMT_GBRP10LE, 8, 8), nullptr, true).matrix, AVCOL_SPC_RGB);
}

TEST(FrameToRgbLut, ConvertsRgbAndOtherFormatsAtSixteenBits) {
    constexpr int width = 64, height = 8;
    const auto lut = testLut();
    const auto view = cubeLutView(*lut);
    const auto value = [](const int x, const int c) { return static_cast<float>(c == 0 ? x : c == 1 ? 63 - x
                                                                                                    : (x * 5) % 64) /
                                                             63.0f; };
    for (const auto format : {AV_PIX_FMT_RGB24, AV_PIX_FMT_GBRP10LE, AV_PIX_FMT_GBRPF32LE, AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV420P10BE}) {
        SCOPED_TRACE(static_cast<int>(format));
        auto frame = makeFrame(format, width, height);
        std::array<std::array<float, 3>, width> colors{};
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < 3; ++c) {
                    const auto row = [&](const int plane) { return frame->data[plane] + static_cast<ptrdiff_t>(y) * frame->linesize[plane]; };
                    const int plane = c == 0 ? 2 : c - 1; // planar RGB is stored as G, B, R
                    float& color = colors[x][c];
                    color = value(x, format == AV_PIX_FMT_GRAY8 || format == AV_PIX_FMT_YUV420P10BE ? 0 : c);
                    if (format == AV_PIX_FMT_RGB24) {
                        const auto code = static_cast<uint8_t>(std::lround(color * 255.0f));
                        row(0)[x * 3 + c] = code;
                        color = code / 255.0f;
                    } else if (format == AV_PIX_FMT_GBRP10LE) {
                        const auto code = static_cast<uint16_t>(std::lround(color * 1023.0f));
                        reinterpret_cast<uint16_t*>(row(plane))[x] = code;
                        color = code / 1023.0f;
                    } else if (format == AV_PIX_FMT_GBRPF32LE) {
                        reinterpret_cast<float*>(row(plane))[x] = color;
                    } else if (format == AV_PIX_FMT_GRAY8) {
                        const auto code = static_cast<uint8_t>(std::lround(16.0f + color * 219.0f));
                        row(0)[x] = code;
                        color = static_cast<float>(code - 16) / 219.0f;
                    } else {
                        const auto code = static_cast<uint16_t>(std::lround(64.0f + color * 876.0f));
                        const auto big_endian = [](const uint16_t word) { return static_cast<uint16_t>(word << 8 | word >> 8); };
                        reinterpret_cast<uint16_t*>(row(0))[x] = big_endian(code);
                        if (c > 0 && x < width / 2 && y < height / 2)
                            reinterpret_cast<uint16_t*>(row(c))[x] = big_endian(512);
                        color = static_cast<float>(code - 64) / 876.0f;
                    }
                }
        std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);
        frameToRgbLutCpu(*frame, nullptr, *lut, false, rgb.data(), width, height);
        int worst = 0;
        for (size_t i = 0; i < rgb.size(); i += 3) {
            const auto& color = colors[i / 3 % width];
            const RgbF expected = sampleCubeLut(view, {color[0], color[1], color[2]});
            worst = std::max({worst, std::abs(rgb[i] - roundToRgb8(expected.r)), std::abs(rgb[i + 1] - roundToRgb8(expected.g)),
                              std::abs(rgb[i + 2] - roundToRgb8(expected.b))});
        }
        EXPECT_LE(worst, format == AV_PIX_FMT_RGB24 ? 2 : 1);

        std::vector<uint8_t> scaled(static_cast<size_t>(width / 2) * (height / 2) * 3);
        EXPECT_NO_THROW(frameToRgbLutCpu(*frame, nullptr, *lut, false, scaled.data(), width / 2, height / 2));
    }
    auto frame = makeTestPicture(AV_PIX_FMT_NV12, 64, 32);
    std::vector<uint8_t> direct(64 * 32 * 3);
    frameToRgbLutCpu(*frame, nullptr, *lut, false, direct.data(), 64, 32);
    EXPECT_EQ(direct, convertCpu(*frame, lut.get(), 64, 32));
}

TEST(YuvLutCuda, MatchesTheCpuWithinOneLevel) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "No CUDA device";
    const auto lut = testLut();
    for (const auto format : {AV_PIX_FMT_NV12, AV_PIX_FMT_P010LE}) {
        const auto frame = makeTestPicture(format, 321, 241);
        const auto host = yuvSurfaceFromFrame(*frame, nullptr, true);
        const size_t luma_bytes = static_cast<size_t>(frame->linesize[0]) * 241;
        const size_t chroma_bytes = static_cast<size_t>(frame->linesize[1]) * 121;
        uint8_t* device = nullptr;
        ASSERT_EQ(cudaMalloc(&device, luma_bytes + chroma_bytes), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device, frame->data[0], luma_bytes, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device + luma_bytes, frame->data[1], chroma_bytes, cudaMemcpyHostToDevice), cudaSuccess);
        auto surface = host;
        surface.y.data = device;
        surface.u.data = device + luma_bytes + (host.u.data - frame->data[1]);
        surface.v.data = device + luma_bytes + (host.v.data - frame->data[1]);

        for (const auto [width, height] : {std::pair{321, 241}, std::pair{200, 150}, std::pair{400, 300}}) {
            for (const CubeLut* const active : std::initializer_list<const CubeLut*>{nullptr, lut.get(), logProfileLut("dji-dlog").get()}) {
                const size_t pixels = static_cast<size_t>(width) * height;
                uint8_t* output = nullptr;
                ASSERT_EQ(cudaMalloc(&output, pixels * 4), cudaSuccess);
                yuvToRgbLutCuda(surface, active, output, width, height, nullptr);
                yuvToLumaLutCuda(surface, active, output + pixels * 3, width, height, nullptr);
                std::vector<uint8_t> gpu(pixels * 4);
                ASSERT_EQ(cudaMemcpy(gpu.data(), output, gpu.size(), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(cudaFree(output), cudaSuccess);

                const auto cpu = convertCpu(*frame, active, width, height);
                int worst = 0;
                int worst_luma = 0;
                for (size_t i = 0; i < pixels; ++i) {
                    for (size_t c = 0; c < 3; ++c)
                        worst = std::max(worst, std::abs(int(gpu[i * 3 + c]) - int(cpu[i * 3 + c])));
                    const float luma = 0.2126f * cpu[i * 3] + 0.7152f * cpu[i * 3 + 1] + 0.0722f * cpu[i * 3 + 2];
                    worst_luma = std::max(worst_luma, std::abs(int(gpu[pixels * 3 + i]) - int(luma + 0.5f)));
                }
                EXPECT_LE(worst, 1) << format << " " << width;
                EXPECT_LE(worst_luma, 1) << format << " " << width;
            }
        }
        ASSERT_EQ(cudaFree(device), cudaSuccess);
    }
}

namespace {
    std::string box(const std::string_view type, const std::string_view payload) {
        const auto size = static_cast<uint32_t>(payload.size() + 8);
        std::string out;
        for (int shift = 24; shift >= 0; shift -= 8)
            out += static_cast<char>(size >> shift);
        return out + std::string(type) + std::string(payload);
    }

    std::string gpmf(const std::string_view key, const char type, const uint8_t size, const uint16_t repeat, std::string payload) {
        std::string out(key);
        out += {type, static_cast<char>(size), static_cast<char>(repeat >> 8), static_cast<char>(repeat & 0xFF)};
        payload.resize((payload.size() + 3) / 4 * 4);
        return out + payload;
    }

    std::string goProSettings(const char device, const std::string& profile) {
        const auto body = gpmf("DVID", 'L', 4, 1, std::string{'\0', '\0', '\0', device}) +
                          gpmf("PTCL", 'c', 1, static_cast<uint16_t>(profile.size()), profile);
        return box("udta", box("GPMF", gpmf("DEVC", '\0', 1, static_cast<uint16_t>(body.size()), body)));
    }

    std::string sonyMeta(const std::string_view gamma, const std::string_view primaries) {
        return box("meta", std::format("<?xml version=\"1.0\"?><NonRealTimeMeta><Item name=\"CaptureGammaEquation\" value=\"{}\"/>"
                                       "<Item name=\"CaptureColorPrimaries\" value=\"{}\"/></NonRealTimeMeta>",
                                       gamma, primaries));
    }

    std::string panasonicMeta(const std::string_view gamma) {
        return box("meta", std::format("com.panasonic.Semi-Pro.metadata.xml<CaptureGamma>{}</CaptureGamma>", gamma));
    }

    std::string protobuf(const int number, const std::string& bytes) {
        return std::string{static_cast<char>(number << 3 | 2), static_cast<char>(bytes.size())} + bytes;
    }

    std::string djiSample(const std::string& schema, const std::vector<int>& path, const char mode, const bool encrypted = false) {
        std::string settings = mode ? std::string{'\x08', mode} : std::string{};
        for (auto it = path.rbegin(); it != path.rend(); ++it)
            settings = protobuf(*it, settings);
        const auto header = protobuf(1, schema) + (encrypted ? std::string{'\x38', '\x01'} : std::string{});
        return protobuf(1, protobuf(1, header)) + settings;
    }

    // Osmo 360 II (dvtm_OQ102.proto) stores clip color mode in stream.2.4.1 (empty submessage
    // for Normal 10-bit, 19 for D-Log M), matching dvtm_AVATA360.proto and dvtm_eagle4_wa530.proto.
    // Real captures also emit stream.4.1 = 1 and a constant frame.camera.14.1 = [19, 10] on
    // Stream 3 even in Normal 10-bit mode, which must not trigger Log detection.
    std::string djiOq102Sample(const std::optional<uint8_t> color_mode,
                               const bool include_frame_field14 = true,
                               const uint8_t stream_field4 = 1) {
        const auto header = protobuf(1, "dvtm_OQ102.proto");
        std::string nested;
        if (color_mode) {
            const std::string mode_payload =
                *color_mode ? std::string{'\x08', static_cast<char>(*color_mode)} : std::string{};
            nested = protobuf(4, mode_payload);
        }
        const auto stream_block = protobuf(2, protobuf(2, nested) +
                                                  protobuf(4, std::string{'\x08', static_cast<char>(stream_field4)}));
        std::string frame_block;
        if (include_frame_field14) {
            const std::string packed{'\x13', '\x0A'}; // [19, 10] constant across Normal 10-bit and D-Log M
            frame_block = protobuf(3, protobuf(2, protobuf(14, protobuf(1, packed))));
        }
        return protobuf(1, protobuf(1, header)) + stream_block + frame_block;
    }

    // A 10-bit BT.2020 HEVC track that never says Log, plus optional DJI metadata tracks.
    void writeMovie(const fs::path& path, const std::vector<std::string>& dji_samples,
                    const std::string& in_movie, const std::string& at_end) {
        AVFormatContext* output = nullptr;
        ASSERT_GE(avformat_alloc_output_context2(&output, nullptr, "mp4", path.string().c_str()), 0);
        output->flags |= AVFMT_FLAG_BITEXACT;
        AVStream* const video = avformat_new_stream(output, nullptr);
        video->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
        video->codecpar->codec_id = AV_CODEC_ID_MPEG4;
        video->codecpar->format = AV_PIX_FMT_YUV420P10LE;
        video->codecpar->width = 64;
        video->codecpar->height = 48;
        video->codecpar->color_primaries = AVCOL_PRI_BT2020;
        video->codecpar->color_space = AVCOL_SPC_BT2020_NCL;
        video->time_base = {1, 30};
        for (size_t i = 0; i < dji_samples.size(); ++i) {
            AVStream* const data = avformat_new_stream(output, nullptr);
            data->codecpar->codec_type = AVMEDIA_TYPE_DATA;
            data->codecpar->codec_id = AV_CODEC_ID_BIN_DATA;
            data->codecpar->codec_tag = MKTAG('g', 'p', 'm', 'd');
            data->time_base = {1, 30};
        }
        ASSERT_GE(avio_open(&output->pb, path.string().c_str(), AVIO_FLAG_WRITE), 0);
        ASSERT_GE(avformat_write_header(output, nullptr), 0);
        AVPacket* packet = av_packet_alloc();
        const auto write = [&](const int stream, const std::string& bytes) {
            ASSERT_GE(av_new_packet(packet, static_cast<int>(bytes.size())), 0);
            std::memcpy(packet->data, bytes.data(), bytes.size());
            packet->stream_index = stream;
            packet->pts = packet->dts = 0;
            packet->flags |= AV_PKT_FLAG_KEY;
            ASSERT_GE(av_interleaved_write_frame(output, packet), 0);
        };
        write(0, std::string(64, 'v'));
        for (size_t i = 0; i < dji_samples.size(); ++i)
            write(static_cast<int>(i) + 1, dji_samples[i]);
        ASSERT_GE(av_write_trailer(output), 0);
        av_packet_free(&packet);
        avio_closep(&output->pb);
        avformat_free_context(output);

        std::ifstream input(path, std::ios::binary);
        std::string bytes{std::istreambuf_iterator<char>(input), {}};
        input.close();
        for (size_t at = 0; (at = bytes.find("gpmd", at)) != std::string::npos;)
            bytes.replace(at, 4, "djmd");
        const size_t type = bytes.rfind("moov");
        ASSERT_NE(type, std::string::npos);
        // FFmpeg writes its own user data box; cameras write a single one.
        if (const size_t own = bytes.find("udta", type); own != std::string::npos)
            bytes.replace(own, 4, "free");
        const auto movie = box("moov", bytes.substr(type + 4) + in_movie);
        writeFile(path, bytes.substr(0, type - 4) + movie + at_end);
    }

    std::string detectIn(const std::vector<std::string>& dji_samples, const std::string& in_movie = {},
                         const std::string& at_end = {}) {
        const ScratchDir dir;
        const auto path = dir / "clip.mp4";
        writeMovie(path, dji_samples, in_movie, at_end);
        AVFormatContext* context = nullptr;
        if (avformat_open_input(&context, path.string().c_str(), nullptr, nullptr) < 0) {
            ADD_FAILURE() << "The synthetic movie cannot be opened";
            return {};
        }
        const auto profile = detectLogProfile(context, path);
        avformat_close_input(&context);
        return profile;
    }
} // namespace

TEST(LogDetection, ReadsTheDjiColorMode) {
    const std::vector<int> action{2, 4};
    const std::vector<int> avata{2, 2, 4};
    EXPECT_EQ(detectIn({djiSample("dvtm_ac204.proto", action, 2)}), "dji-dlog");
    EXPECT_EQ(detectIn({djiSample("dvtm_oq101.proto", action, 19), djiSample("dvtm_oq101.proto", action, 19)}), "dji-dlog-m");
    EXPECT_EQ(detectIn({djiSample("dvtm_AVATA360.proto", avata, 19)}), "dji-dlog-m");
    EXPECT_EQ(detectIn({djiSample("dvtm_eagle4_wa530.proto", avata, 2)}), "dji-dlog");
    // Osmo 360 II (dvtm_OQ102.proto): clip color mode is in stream.2.4.1 on both djmd streams.
    EXPECT_EQ(detectIn({djiOq102Sample(19, true), djiOq102Sample(19, false)}), "dji-dlog-m");
    EXPECT_EQ(detectIn({djiOq102Sample(2, true), djiOq102Sample(2, false)}), "dji-dlog");
    EXPECT_EQ(detectIn({djiOq102Sample(19, true), djiOq102Sample(std::nullopt, false)}), "dji-dlog-m");
    EXPECT_EQ(detectIn({djiOq102Sample(std::nullopt, false), djiOq102Sample(19, true)}), "dji-dlog-m");
}

TEST(LogDetection, IgnoresUncertainDjiMetadata) {
    const std::vector<int> action{2, 4};
    EXPECT_EQ(detectIn({djiSample("dvtm_ac204.proto", action, 0)}), "");
    EXPECT_EQ(detectIn({djiSample("dvtm_ac204.proto", action, 9)}), "");  // HLG
    EXPECT_EQ(detectIn({djiSample("dvtm_ac204.proto", action, 22)}), ""); // D-Log2
    EXPECT_EQ(detectIn({djiSample("dvtm_Mini5Pro.proto", action, 2)}), "");
    EXPECT_EQ(detectIn({djiSample("dvtm_AVATA360.proto", action, 2)}), "");
    EXPECT_EQ(detectIn({djiSample("dvtm_ac204.proto", action, 2, true)}), "");
    EXPECT_EQ(detectIn({djiSample("dvtm_oq101.proto", action, 2), djiSample("dvtm_oq101.proto", action, 19)}), "");
    EXPECT_EQ(detectIn({djiSample("dvtm_oq101.proto", action, 2), djiSample("dvtm_oq101.proto", action, 0)}), "");
    // Normal 10-bit Osmo 360 II emits empty stream.2.4 while still carrying frame.camera.14.1 = [19, 10].
    EXPECT_EQ(detectIn({djiOq102Sample(0, true), djiOq102Sample(0, false)}), "");
    EXPECT_EQ(detectIn({djiOq102Sample(1, true), djiOq102Sample(1, false)}), "");
    EXPECT_EQ(detectIn({djiOq102Sample(19, true), djiOq102Sample(2, false)}), "");
    EXPECT_EQ(detectIn({djiOq102Sample(19, true), djiOq102Sample(0, false)}), "");
    EXPECT_EQ(detectIn({djiOq102Sample(std::nullopt, true, 19), djiOq102Sample(std::nullopt, false, 19)}), "");
    EXPECT_EQ(detectIn({djiOq102Sample(std::nullopt, false), djiOq102Sample(std::nullopt, false)}), "");
    const auto malformed_oq102 = protobuf(1, protobuf(1, protobuf(1, "dvtm_OQ102.proto"))) +
                                 protobuf(2, protobuf(2, std::string{'\x20', '\x13'}));
    EXPECT_EQ(detectIn({djiOq102Sample(19, true), malformed_oq102}), "");
    EXPECT_EQ(detectIn({std::string(64, '\xFF')}), "");
}

TEST(LogDetection, ReadsGoProSonyAndPanasonicSettings) {
    EXPECT_EQ(detectIn({}, goProSettings(1, "LOG")), "gopro-gplog");
    EXPECT_EQ(detectIn({}, goProSettings(1, "FLAT")), "");
    EXPECT_EQ(detectIn({}, goProSettings(2, "LOG")), "");
    EXPECT_EQ(detectIn({}, {}, sonyMeta("s-log3-cine", "rec709")), "sony-slog3");
    EXPECT_EQ(detectIn({}, {}, sonyMeta("S-Log3", "S-Gamut3-Cine")), "sony-slog3");
    EXPECT_EQ(detectIn({}, {}, sonyMeta("s-log3", "s-gamut3")), "");
    EXPECT_EQ(detectIn({}, {}, sonyMeta("rec709", "rec709")), "");
    EXPECT_EQ(detectIn({}, panasonicMeta("V-Log")), "panasonic-vlog");
    EXPECT_EQ(detectIn({}, panasonicMeta("V-Log L")), "");
}

TEST(LogDetection, NeverInfersLogFromBitDepthOrWideGamut) {
    // Every synthetic movie here is tagged 10-bit BT.2020.
    EXPECT_EQ(detectIn({}), "");
    EXPECT_EQ(detectLogProfile(nullptr, "missing.mp4"), "");
}

TEST(LogDetection, SurvivesDamagedBoxes) {
    EXPECT_EQ(detectIn({}, std::string("\x00\x00\x00\x04meta", 8)), "");
    EXPECT_EQ(detectIn({}, {}, std::string("\x7F\xFF\xFF\xFFmeta<NonRealTimeMeta", 24)), "");
    EXPECT_EQ(detectIn({}, box("udta", box("GPMF", std::string("DEVC\0\x01\xFF\xFF", 8)))), "");
}

TEST(VideoLutFallback, HonorsChromaSitingOnSubsampledBigEndianYuv) {
    const auto identity = CubeLut::create(2, {0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0,
                                              0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1});
    const auto write_be16 = [](uint8_t* dst, const uint16_t v) {
        dst[0] = static_cast<uint8_t>(v >> 8);
        dst[1] = static_cast<uint8_t>(v & 0xFF);
    };
    const auto render = [&](const AVChromaLocation loc) {
        auto frame = makeFrame(AV_PIX_FMT_YUV420P10BE, 8, 4, AVCOL_SPC_BT709);
        frame->color_range = AVCOL_RANGE_MPEG;
        frame->chroma_location = loc;
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 8; ++x)
                write_be16(frame->data[0] + y * frame->linesize[0] + x * 2, 512);
        // Step edge in Cb between chroma columns 0..1 (neutral/low) and 2..3 (high blue).
        for (int y = 0; y < 2; ++y) {
            for (int cx = 0; cx < 4; ++cx) {
                write_be16(frame->data[1] + y * frame->linesize[1] + cx * 2, cx < 2 ? 256 : 768);
                write_be16(frame->data[2] + y * frame->linesize[2] + cx * 2, 512);
            }
        }
        std::vector<uint8_t> rgb(8 * 4 * 3, 0);
        frameToRgbLutCpu(*frame, nullptr, *identity, false, rgb.data(), 8, 4);
        return rgb;
    };

    const auto left = render(AVCHROMA_LOC_LEFT);
    const auto center = render(AVCHROMA_LOC_CENTER);
    // At the step edge (luma x=3, row 0), left-sited chroma puts x=3 halfway between cx=1 and cx=2,
    // whereas center-sited chroma puts x=3 closer to cx=1 — shifting blue significantly.
    const int blue_left = left[(0 * 8 + 3) * 3 + 2];
    const int blue_center = center[(0 * 8 + 3) * 3 + 2];
    EXPECT_GT(std::abs(blue_left - blue_center), 20)
        << "left=" << blue_left << " center=" << blue_center;

    // On 4:2:2 and 4:4:4 (full vertical chroma), AVCHROMA_LOC_LEFT must NOT shift the vertical axis.
    for (const auto fmt : {AV_PIX_FMT_YUV422P10BE, AV_PIX_FMT_YUV444P10BE}) {
        auto frame = makeFrame(fmt, 8, 6, AVCOL_SPC_BT709);
        frame->color_range = AVCOL_RANGE_MPEG;
        frame->chroma_location = AVCHROMA_LOC_LEFT;
        const int cw = fmt == AV_PIX_FMT_YUV422P10BE ? 4 : 8;
        for (int y = 0; y < 6; ++y) {
            for (int x = 0; x < 8; ++x)
                write_be16(frame->data[0] + y * frame->linesize[0] + x * 2, 512);
            for (int cx = 0; cx < cw; ++cx) {
                write_be16(frame->data[1] + y * frame->linesize[1] + cx * 2, y < 3 ? 256 : 768);
                write_be16(frame->data[2] + y * frame->linesize[2] + cx * 2, 512);
            }
        }
        std::vector<uint8_t> rgb(8 * 6 * 3, 0);
        frameToRgbLutCpu(*frame, nullptr, *identity, false, rgb.data(), 8, 6);
        // Row 2 and row 3 must remain sharp on each side of the horizontal step edge (no half-row vertical blend).
        const int b_row1 = rgb[(1 * 8 + 4) * 3 + 2];
        const int b_row2 = rgb[(2 * 8 + 4) * 3 + 2];
        const int b_row3 = rgb[(3 * 8 + 4) * 3 + 2];
        const int b_row4 = rgb[(4 * 8 + 4) * 3 + 2];
        EXPECT_EQ(b_row2, b_row1);
        EXPECT_EQ(b_row3, b_row4);
        EXPECT_GT(b_row3 - b_row2, 100);
    }
}

TEST(FfmpegLogging, ClassifiesBenignChatterAndRealErrors) {
    EXPECT_EQ(classify_ffmpeg_log(AV_LOG_WARNING, "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x7f1234567890] stream 0, timescale not set"),
              FfmpegLogRoute::Trace);
    EXPECT_EQ(classify_ffmpeg_log(AV_LOG_WARNING, "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x55abcde01234] Stream #9: not enough frames to estimate rate; consider increasing probesize"),
              FfmpegLogRoute::Trace);
    EXPECT_EQ(classify_ffmpeg_log(AV_LOG_WARNING, "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x7514e00] All samples in data stream index:id [1:2] have zero duration, stream set to be discarded by default."),
              FfmpegLogRoute::Trace);
    EXPECT_EQ(classify_ffmpeg_log(AV_LOG_INFO, "[CUDA @ 0x7fa012345678] Using current CUDA context."),
              FfmpegLogRoute::Trace);
    EXPECT_EQ(classify_ffmpeg_log(AV_LOG_WARNING, "[mov @ 0x55123456] Could not find codec parameters for stream 4"),
              FfmpegLogRoute::Debug);
    EXPECT_EQ(classify_ffmpeg_log(AV_LOG_INFO, "Input #0, mov,mp4, from 'clip.mp4'"),
              FfmpegLogRoute::Debug);
    EXPECT_EQ(classify_ffmpeg_log(AV_LOG_WARNING, "Unexpected decoder warning"),
              FfmpegLogRoute::Warn);
    EXPECT_EQ(classify_ffmpeg_log(AV_LOG_ERROR, "[mov @ 0x55123456] moov atom not found"),
              FfmpegLogRoute::Error);
    EXPECT_EQ(classify_ffmpeg_log(AV_LOG_FATAL, "Fatal FFmpeg error"),
              FfmpegLogRoute::Error);
    EXPECT_EQ(classify_ffmpeg_log(AV_LOG_DEBUG, "verbose debug detail"),
              FfmpegLogRoute::Drop);
}

TEST(FfmpegLogging, NormalizesHexPointerAddressesForDedup) {
    const std::string a = normalize_ffmpeg_log_dedup_key(
        "  [mov,mp4,m4a,3gp,3g2,mj2 @ 0x7f9a4c001230] moov atom not found  ");
    const std::string b = normalize_ffmpeg_log_dedup_key(
        "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x55b0deadbeef] moov atom not found\n");
    EXPECT_EQ(a, "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x...] moov atom not found");
    EXPECT_EQ(a, b);
}

TEST(FfmpegLogging, CallbackRoutesAndDeduplicatesWithoutRawStderrSpam) {
    auto& logger = lfs::core::Logger::get();
    if (!logger.is_ready())
        logger.init(lfs::core::LogLevel::Info);
    const auto prev_level = logger.level();
    logger.set_level(lfs::core::LogLevel::Info);

    install_ffmpeg_log_callback();

    std::vector<std::pair<lfs::core::LogLevel, std::string>> captured;
    const auto token = logger.add_log_handler(
        [&](const lfs::core::LogLevel level, const lfs::core::SourceSite&, const std::string_view msg) {
            if (msg.find("[ffmpeg]") != std::string_view::npos)
                captured.emplace_back(level, std::string(msg));
        });

    av_log(nullptr, AV_LOG_WARNING, "[mov @ 0x7f0000010000] stream 0, timescale not set\n");
    av_log(nullptr, AV_LOG_INFO, "[CUDA @ 0x7f0000020000] Using current CUDA context.\n");
    av_log(nullptr, AV_LOG_ERROR, "[mov @ 0x7f0000030000] synthetic probe failure\n");
    av_log(nullptr, AV_LOG_ERROR, "[mov @ 0x7f0000040000] synthetic probe failure\n");

    logger.remove_log_handler(token);
    logger.set_level(prev_level);

    int error_hits = 0;
    int info_or_warn_hits = 0;
    for (const auto& [lvl, msg] : captured) {
        if (lvl == lfs::core::LogLevel::Error && msg.find("synthetic probe failure") != std::string::npos)
            ++error_hits;
        if (lvl == lfs::core::LogLevel::Info || lvl == lfs::core::LogLevel::Warn)
            ++info_or_warn_hits;
    }
    EXPECT_EQ(error_hits, 1);
    EXPECT_EQ(info_or_warn_hits, 0);
}
