/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/video/cube_lut.hpp"
#include "io/video/cube_lut.cuh"

#include "core/path_utils.hpp"

extern "C" {
#include <libavcodec/codec_par.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <tbb/parallel_for.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace lfs::io::video {

    namespace {
        // A 65-point LUT with generous formatting stays far below this.
        constexpr std::uintmax_t kMaxCubeFileBytes = 64ull * 1024 * 1024;

        uint64_t mixWord(uint64_t hash, const uint32_t word) noexcept {
            for (int shift = 0; shift < 32; shift += 8)
                hash = (hash ^ ((word >> shift) & 0xFFu)) * 1099511628211ULL;
            return hash;
        }

        uint64_t mixFloat(const uint64_t hash, const float value) noexcept {
            // Adding zero folds -0 into +0, which are the same color.
            return mixWord(hash, std::bit_cast<uint32_t>(value + 0.0f));
        }

        [[noreturn]] void failLine(const size_t line, const std::string_view reason) {
            throw std::invalid_argument(std::format("Invalid .cube LUT, line {}: {}", line, reason));
        }

        std::string_view nextToken(std::string_view& text) {
            const size_t begin = text.find_first_not_of(" \t");
            if (begin == std::string_view::npos) {
                text = {};
                return {};
            }
            const size_t end = std::min(text.find_first_of(" \t", begin), text.size());
            const auto token = text.substr(begin, end - begin);
            text.remove_prefix(end);
            return token;
        }

        template <typename T, size_t N>
        std::array<T, N> readNumbers(std::string_view text, const size_t line) {
            std::array<T, N> values{};
            for (T& value : values) {
                auto token = nextToken(text);
                if (token.size() > 1 && token.front() == '+' && token[1] != '-')
                    token.remove_prefix(1);
                const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
                if (token.empty() || error != std::errc{} || end != token.data() + token.size())
                    failLine(line, std::format("expected {} numbers", N));
                if constexpr (std::is_floating_point_v<T>) {
                    if (!std::isfinite(value))
                        failLine(line, "values must be finite");
                }
            }
            if (!nextToken(text).empty())
                failLine(line, std::format("expected exactly {} numbers", N));
            return values;
        }

        struct LumaWeights {
            float kr;
            float kb;
        };

        LumaWeights lumaWeights(const int matrix) {
            switch (matrix) {
            case AVCOL_SPC_BT709:
                return {0.2126f, 0.0722f};
            case AVCOL_SPC_BT2020_NCL:
            case AVCOL_SPC_BT2020_CL:
                return {0.2627f, 0.0593f};
            default:
                return {0.299f, 0.114f};
            }
        }

        int swsMatrix(const int matrix) {
            switch (matrix) {
            case AVCOL_SPC_BT709:
                return SWS_CS_ITU709;
            case AVCOL_SPC_BT2020_NCL:
            case AVCOL_SPC_BT2020_CL:
                return SWS_CS_BT2020;
            default:
                return SWS_CS_DEFAULT;
            }
        }

        bool isDirectYuv(const AVPixFmtDescriptor& descriptor) {
            constexpr uint64_t unsupported = AV_PIX_FMT_FLAG_BE | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_BITSTREAM |
                                             AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_FLOAT |
                                             AV_PIX_FMT_FLAG_BAYER | AV_PIX_FMT_FLAG_XYZ;
            return descriptor.nb_components >= 3 && (descriptor.flags & unsupported) == 0;
        }

        [[noreturn]] void failPixelFormat(const AVPixFmtDescriptor* const descriptor) {
            throw std::invalid_argument(std::format("Video color conversion does not support pixel format {}",
                                                    descriptor ? descriptor->name : "unknown"));
        }

        // Rounds color(x, y) of every output pixel to packed RGB8.
        template <typename Color>
        void writeRgb8(std::uint8_t* const rgb, const int width, const int height, const Color& color) {
            tbb::parallel_for(0, height, [&](const int y) {
                std::uint8_t* row = rgb + static_cast<std::size_t>(y) * width * 3;
                for (int x = 0; x < width; ++x, row += 3) {
                    const RgbF value = color(x, y);
                    row[0] = roundToRgb8(value.r);
                    row[1] = roundToRgb8(value.g);
                    row[2] = roundToRgb8(value.b);
                }
            });
        }
    } // namespace

    std::shared_ptr<const CubeLut> CubeLut::create(const int size, const std::vector<float>& rgb,
                                                   const std::array<float, 3>& domain_min,
                                                   const std::array<float, 3>& domain_max) {
        if (size < kMinSize || size > kMaxSize)
            throw std::invalid_argument(
                std::format("3D LUT size must be {} to {}, got {}", kMinSize, kMaxSize, size));
        const size_t count = static_cast<size_t>(size) * size * size;
        if (rgb.size() != count * 3)
            throw std::invalid_argument(
                std::format("3D LUT of size {} needs {} colors, got {}", size, count, rgb.size() / 3));

        uint64_t hash = mixWord(14695981039346656037ULL, static_cast<uint32_t>(size));
        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(domain_min[axis]) || !std::isfinite(domain_max[axis]) ||
                !std::isfinite(static_cast<float>(size - 1) / (domain_max[axis] - domain_min[axis])) ||
                domain_max[axis] <= domain_min[axis])
                throw std::invalid_argument("3D LUT domain maximum must be greater than its minimum");
            hash = mixFloat(mixFloat(hash, domain_min[axis]), domain_max[axis]);
        }

        std::shared_ptr<CubeLut> lut(new CubeLut);
        lut->size_ = size;
        lut->domain_min_ = domain_min;
        lut->domain_max_ = domain_max;
        lut->lattice_.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const float* const color = rgb.data() + i * 3;
            if (!std::isfinite(color[0]) || !std::isfinite(color[1]) || !std::isfinite(color[2]))
                throw std::invalid_argument("3D LUT colors must be finite");
            lut->lattice_[i] = {color[0], color[1], color[2], 0.0f};
            hash = mixFloat(mixFloat(mixFloat(hash, color[0]), color[1]), color[2]);
        }
        lut->content_hash_ = hash;
        return lut;
    }

    std::shared_ptr<const CubeLut> parseCubeLut(std::string_view text) {
        if (text.starts_with("\xEF\xBB\xBF"))
            text.remove_prefix(3);

        int size = 0;
        bool has_domain_min = false;
        bool has_domain_max = false;
        bool has_input_range = false;
        std::array<float, 3> domain_min{0.0f, 0.0f, 0.0f};
        std::array<float, 3> domain_max{1.0f, 1.0f, 1.0f};
        std::vector<float> rgb;
        size_t expected = 0;

        for (size_t line = 1; !text.empty(); ++line) {
            const size_t newline = std::min(text.find('\n'), text.size());
            auto content = text.substr(0, newline);
            text.remove_prefix(std::min(newline + 1, text.size()));
            if (content.ends_with('\r'))
                content.remove_suffix(1);
            auto arguments = content;
            const auto keyword = nextToken(arguments);
            if (keyword.empty() || keyword.front() == '#')
                continue;

            const bool number = (keyword.front() >= '0' && keyword.front() <= '9') ||
                                keyword.front() == '-' || keyword.front() == '+' || keyword.front() == '.';
            if (number) {
                if (size == 0)
                    failLine(line, "LUT_3D_SIZE must come before the colors");
                if (rgb.size() == expected)
                    failLine(line, "more colors than LUT_3D_SIZE allows");
                const auto color = readNumbers<float, 3>(content, line);
                rgb.insert(rgb.end(), color.begin(), color.end());
                continue;
            }
            if (!rgb.empty())
                failLine(line, "keywords must come before the colors");
            if (keyword == "TITLE")
                continue;
            if (keyword == "LUT_3D_SIZE") {
                if (size != 0)
                    failLine(line, "duplicate LUT_3D_SIZE");
                size = readNumbers<int, 1>(arguments, line)[0];
                if (size < CubeLut::kMinSize || size > CubeLut::kMaxSize)
                    failLine(line, std::format("LUT_3D_SIZE must be {} to {}", CubeLut::kMinSize, CubeLut::kMaxSize));
                expected = static_cast<size_t>(size) * size * size * 3;
                rgb.reserve(expected);
            } else if (keyword == "DOMAIN_MIN" || keyword == "DOMAIN_MAX") {
                bool& seen = keyword == "DOMAIN_MIN" ? has_domain_min : has_domain_max;
                if (seen || has_input_range)
                    failLine(line, "the input domain is given more than once");
                seen = true;
                (keyword == "DOMAIN_MIN" ? domain_min : domain_max) = readNumbers<float, 3>(arguments, line);
            } else if (keyword == "LUT_3D_INPUT_RANGE") {
                if (has_input_range || has_domain_min || has_domain_max)
                    failLine(line, "the input domain is given more than once");
                has_input_range = true;
                const auto range = readNumbers<float, 2>(arguments, line);
                domain_min.fill(range[0]);
                domain_max.fill(range[1]);
            } else if (keyword.starts_with("LUT_1D_")) {
                failLine(line, "1D LUTs and shapers are not supported");
            } else {
                failLine(line, std::format("unsupported keyword {}", keyword.substr(0, 40)));
            }
        }
        if (size == 0)
            throw std::invalid_argument("Invalid .cube LUT: LUT_3D_SIZE is missing");
        if (rgb.size() != expected)
            throw std::invalid_argument(std::format("Invalid .cube LUT: expected {} colors, found {}",
                                                    expected / 3, rgb.size() / 3));
        return CubeLut::create(size, rgb, domain_min, domain_max);
    }

    std::shared_ptr<const CubeLut> loadCubeLut(const std::filesystem::path& path) {
        struct CachedFile {
            size_t text_hash = 0;
            size_t bytes = 0;
            std::weak_ptr<const CubeLut> lut;
        };
        static std::mutex cache_mutex;
        static std::map<std::filesystem::path, CachedFile> cache;

        const auto name = core::path_to_utf8(path.filename());
        std::ifstream file;
        if (!core::open_file_for_read(path, std::ios::binary | std::ios::ate, file))
            throw std::runtime_error("Cannot open LUT file " + name);
        const auto end = static_cast<std::streamoff>(file.tellg());
        if (end < 0 || static_cast<std::uintmax_t>(end) > kMaxCubeFileBytes)
            throw std::invalid_argument("LUT file is too large: " + name);
        std::string text(static_cast<size_t>(end), '\0');
        file.seekg(0);
        if (!file.read(text.data(), static_cast<std::streamsize>(text.size())))
            throw std::runtime_error("Cannot read LUT file " + name);
        const size_t text_hash = std::hash<std::string>{}(text);
        {
            const std::lock_guard lock(cache_mutex);
            if (const auto it = cache.find(path);
                it != cache.end() && it->second.text_hash == text_hash && it->second.bytes == text.size()) {
                if (auto lut = it->second.lut.lock())
                    return lut;
            }
        }
        try {
            auto lut = parseCubeLut(text);
            const std::lock_guard lock(cache_mutex);
            cache.insert_or_assign(path, CachedFile{text_hash, text.size(), lut});
            return lut;
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument(name + ": " + error.what());
        }
    }

    CubeLutView cubeLutView(const CubeLut& lut, const CubeLutSample* const lattice) {
        CubeLutView view;
        view.lattice = lattice ? lattice : lut.lattice().data();
        view.size = lut.size();
        for (int axis = 0; axis < 3; ++axis) {
            view.domain_min[axis] = lut.domainMin()[axis];
            view.domain_scale[axis] = static_cast<float>(lut.size() - 1) /
                                      (lut.domainMax()[axis] - lut.domainMin()[axis]);
        }
        return view;
    }

    FrameColorimetry frameColorimetry(const AVFrame& frame, const AVCodecParameters* const stream,
                                      const bool transformed, const bool default_full_range) {
        const AVPixFmtDescriptor* const descriptor = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame.format));
        if (descriptor && (descriptor->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_XYZ)) != 0)
            return {AVCOL_SPC_RGB, AVCHROMA_LOC_UNSPECIFIED, true};
        const auto declared = [](const auto frame_value, const auto stream_value, const auto unspecified) {
            return frame_value != unspecified ? frame_value : stream_value;
        };
        auto matrix = declared(frame.colorspace, stream ? stream->color_space : AVCOL_SPC_UNSPECIFIED,
                               AVCOL_SPC_UNSPECIFIED);
        const auto range = declared(frame.color_range, stream ? stream->color_range : AVCOL_RANGE_UNSPECIFIED,
                                    AVCOL_RANGE_UNSPECIFIED);
        auto siting = declared(frame.chroma_location, stream ? stream->chroma_location : AVCHROMA_LOC_UNSPECIFIED,
                               AVCHROMA_LOC_UNSPECIFIED);
        switch (matrix) {
        case AVCOL_SPC_BT709:
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL:
        case AVCOL_SPC_BT470BG:
        case AVCOL_SPC_SMPTE170M:
        case AVCOL_SPC_FCC:
            break;
        default:
            matrix = transformed && frame.height > 576 ? AVCOL_SPC_BT709 : AVCOL_SPC_SMPTE170M;
        }
        if (siting == AVCHROMA_LOC_UNSPECIFIED)
            siting = transformed ? AVCHROMA_LOC_LEFT : AVCHROMA_LOC_CENTER;
        return {matrix, siting, range == AVCOL_RANGE_UNSPECIFIED ? default_full_range : range == AVCOL_RANGE_JPEG};
    }

    YuvSurface yuvSurfaceFromFrame(const AVFrame& frame, const AVCodecParameters* const stream,
                                   const bool transformed, const bool default_full_range) {
        auto format = static_cast<AVPixelFormat>(frame.format);
        if (format == AV_PIX_FMT_CUDA && frame.hw_frames_ctx)
            format = reinterpret_cast<const AVHWFramesContext*>(frame.hw_frames_ctx->data)->sw_format;
        const AVPixFmtDescriptor* const descriptor = av_pix_fmt_desc_get(format);
        if (!descriptor || !isDirectYuv(*descriptor) || frame.width <= 0 || frame.height <= 0)
            failPixelFormat(descriptor);

        YuvSurface surface;
        surface.width = frame.width;
        surface.height = frame.height;
        surface.chroma_width = AV_CEIL_RSHIFT(frame.width, descriptor->log2_chroma_w);
        surface.chroma_height = AV_CEIL_RSHIFT(frame.height, descriptor->log2_chroma_h);
        const int depth = descriptor->comp[0].depth;
        const int sample_bytes = depth > 8 ? 2 : 1;
        surface.wide = sample_bytes == 2;
        surface.sample_shift = descriptor->comp[0].shift;
        const auto plane = [&](const int component) {
            const AVComponentDescriptor& layout = descriptor->comp[component];
            if (!frame.data[layout.plane] || frame.linesize[layout.plane] <= 0)
                throw std::invalid_argument("Video color conversion received an invalid frame");
            return YuvPlane{frame.data[layout.plane] + layout.offset,
                            static_cast<std::size_t>(frame.linesize[layout.plane]),
                            layout.step / sample_bytes};
        };
        surface.y = plane(0);
        surface.u = plane(1);
        surface.v = plane(2);

        const auto [matrix, siting, full_range] = frameColorimetry(frame, stream, transformed, default_full_range);
        int chroma_x = 0;
        int chroma_y = 0;
        if (av_chroma_location_enum_to_pos(&chroma_x, &chroma_y, static_cast<AVChromaLocation>(siting)) < 0)
            throw std::invalid_argument("Video color conversion does not support this chroma location");
        surface.chroma_scale_x = 1.0f / static_cast<float>(1 << descriptor->log2_chroma_w);
        surface.chroma_scale_y = 1.0f / static_cast<float>(1 << descriptor->log2_chroma_h);
        surface.chroma_offset_x = descriptor->log2_chroma_w ? static_cast<float>(chroma_x) / 256.0f : 0.0f;
        surface.chroma_offset_y = descriptor->log2_chroma_h ? static_cast<float>(chroma_y) / 256.0f : 0.0f;

        const auto unit = static_cast<float>(1 << (depth - 8));
        const auto max_code = static_cast<float>((1 << depth) - 1);
        surface.y_offset = full_range ? 0.0f : 16.0f * unit;
        surface.y_scale = 1.0f / (full_range ? max_code : 219.0f * unit);
        surface.c_offset = 128.0f * unit;
        surface.c_scale = 1.0f / (full_range ? max_code : 224.0f * unit);

        const auto [kr, kb] = lumaWeights(matrix);
        const float kg = 1.0f - kr - kb;
        surface.r_v = 2.0f * (1.0f - kr);
        surface.b_u = 2.0f * (1.0f - kb);
        surface.g_u = surface.b_u * kb / kg;
        surface.g_v = surface.r_v * kr / kg;
        return surface;
    }

    void yuvToRgbLutCpu(const YuvSurface& surface, const CubeLut* const lut, std::uint8_t* const rgb,
                        const int width, const int height) {
        if (!surface.y.data || !surface.u.data || !surface.v.data || !rgb || width <= 0 || height <= 0)
            throw std::invalid_argument("Video color conversion received an invalid surface");
        const CubeLutView view = lut ? cubeLutView(*lut) : CubeLutView{};
        writeRgb8(rgb, width, height,
                  [&](const int x, const int y) { return convertYuvPixel(surface, view, x, y, width, height); });
    }

    void frameToRgbLutCpu(const AVFrame& frame, const AVCodecParameters* const stream, const CubeLut& lut,
                          const bool default_full_range, std::uint8_t* const rgb, const int width, const int height) {
        const auto format = static_cast<AVPixelFormat>(frame.format);
        const AVPixFmtDescriptor* const descriptor = av_pix_fmt_desc_get(format);
        if (descriptor && isDirectYuv(*descriptor)) {
            yuvToRgbLutCpu(yuvSurfaceFromFrame(frame, stream, true, default_full_range), &lut, rgb, width, height);
            return;
        }
        if (!descriptor || !sws_isSupportedInput(format))
            failPixelFormat(descriptor);
        if (!rgb || width <= 0 || height <= 0 || frame.width <= 0 || frame.height <= 0)
            throw std::invalid_argument("Video color conversion received an invalid frame");

        const auto color = frameColorimetry(frame, stream, true, default_full_range);
        const std::unique_ptr<SwsContext, decltype(&sws_freeContext)> scaler(sws_alloc_context(), &sws_freeContext);
        const auto free_frame = [](AVFrame* owned) { av_frame_free(&owned); };
        const std::unique_ptr<AVFrame, decltype(free_frame)> wide(av_frame_alloc(), free_frame);
        if (!scaler || !wide)
            throw std::runtime_error("Cannot prepare the 16-bit video color conversion");
        const auto set_opt = [&](const char* const name, const std::int64_t value) {
            if (av_opt_set_int(scaler.get(), name, value, 0) < 0)
                throw std::runtime_error(std::string("Cannot configure the 16-bit video color conversion: ") + name);
        };
        set_opt("srcw", frame.width);
        set_opt("srch", frame.height);
        set_opt("src_format", format);
        set_opt("dstw", width);
        set_opt("dsth", height);
        set_opt("dst_format", AV_PIX_FMT_RGB48LE);
        set_opt("sws_flags", SWS_BILINEAR | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT);
        if (color.matrix != AVCOL_SPC_RGB) {
            int xpos = 0;
            int ypos = 0;
            if (av_chroma_location_enum_to_pos(&xpos, &ypos,
                                               static_cast<AVChromaLocation>(color.chroma_location)) == 0) {
                if (descriptor->log2_chroma_w)
                    set_opt("src_h_chr_pos", xpos);
                if (descriptor->log2_chroma_h)
                    set_opt("src_v_chr_pos", ypos);
            }
        }
        wide->format = AV_PIX_FMT_RGB48LE;
        wide->width = width;
        wide->height = height;
        if (sws_init_context(scaler.get(), nullptr, nullptr) < 0 ||
            av_frame_get_buffer(wide.get(), 0) < 0 ||
            (color.matrix != AVCOL_SPC_RGB && sws_setColorspaceDetails(scaler.get(), sws_getCoefficients(swsMatrix(color.matrix)),
                                                                       color.full_range, sws_getCoefficients(SWS_CS_ITU709), 1, 0,
                                                                       1 << 16, 1 << 16) < 0) ||
            sws_scale(scaler.get(), frame.data, frame.linesize, 0, frame.height, wide->data, wide->linesize) != height)
            throw std::runtime_error("The 16-bit video color conversion failed");

        // swscale widens 8-bit samples by a shift, and its YUV matrices scale to that white too.
        const float white = color.matrix == AVCOL_SPC_RGB && descriptor->comp[0].depth > 8 ? 65535.0f : 65280.0f;
        const CubeLutView view = cubeLutView(lut);
        writeRgb8(rgb, width, height, [&](const int x, const int y) {
            const auto* const pixel = reinterpret_cast<const std::uint16_t*>(
                                          wide->data[0] + static_cast<std::ptrdiff_t>(y) * wide->linesize[0]) +
                                      static_cast<std::ptrdiff_t>(x) * 3;
            return sampleCubeLut(view, {pixel[0] / white, pixel[1] / white, pixel[2] / white});
        });
    }

} // namespace lfs::io::video
