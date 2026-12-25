/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda_types.hpp"
#include "core/export.hpp"
#include "io/video/cube_lut.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

struct AVCodecParameters;
struct AVFrame;

namespace lfs::io::video {

#ifdef __CUDACC__
#define LFS_LUT_HD __host__ __device__ inline
#else
#define LFS_LUT_HD inline
#endif

    struct RgbF {
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;
    };

    struct CubeLutView {
        const CubeLutSample* lattice = nullptr; // null passes RGB through unchanged
        int size = 0;
        float domain_min[3] = {};
        float domain_scale[3] = {}; // (size - 1) / (domain_max - domain_min)
    };

    // `lattice` overrides the host samples, for a copy on a CUDA device.
    [[nodiscard]] inline CubeLutView cubeLutView(const CubeLut& lut,
                                                 const CubeLutSample* const lattice = nullptr) {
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

    // 8 to 16 bit little-endian YUV planes, planar or interleaved, in host or device memory.
    struct YuvPlane {
        const std::uint8_t* data = nullptr;
        std::size_t pitch = 0; // bytes per row
        int step = 1;          // samples between horizontal neighbours
    };

    struct YuvSurface {
        YuvPlane y, u, v;
        int width = 0;
        int height = 0;
        int chroma_width = 0;
        int chroma_height = 0;
        int sample_shift = 0; // unused low bits, 6 for P010
        bool wide = false;    // 16-bit samples
        // Chroma sample (j, k) sits at luma pixel (j / scale + offset).
        float chroma_scale_x = 0.5f;
        float chroma_scale_y = 0.5f;
        float chroma_offset_x = 0.5f;
        float chroma_offset_y = 0.5f;
        // Code values to normalized Y'CbCr, then to R'G'B'.
        float y_offset = 0.0f;
        float y_scale = 1.0f;
        float c_offset = 0.0f;
        float c_scale = 1.0f;
        float r_v = 0.0f;
        float g_u = 0.0f;
        float g_v = 0.0f;
        float b_u = 0.0f;
    };

    // The colorimetry a frame is converted with. Frame values win over the stream's. Without
    // either, a transformed frame follows the codec defaults (BT.709 for HD, BT.601 for SD,
    // left-sited chroma) and an untransformed one keeps the swscale defaults (BT.601, centred
    // chroma). An unspecified range is limited unless `default_full_range` is set. Formats that
    // are not YUV or grey have neither matrix nor range: they report AVCOL_SPC_RGB and full.
    struct FrameColorimetry {
        int matrix = 0;          // AVColorSpace
        int chroma_location = 0; // AVChromaLocation
        bool full_range = false;
    };
    [[nodiscard]] LFS_MEDIA_API FrameColorimetry frameColorimetry(const AVFrame& frame,
                                                                  const AVCodecParameters* stream,
                                                                  bool transformed, bool default_full_range = false);

    // Describes a decoded frame, including NVDEC frames, whose planes are device pointers.
    // Throws std::invalid_argument for pixel formats that are not little-endian YUV.
    [[nodiscard]] LFS_MEDIA_API YuvSurface yuvSurfaceFromFrame(const AVFrame& frame,
                                                               const AVCodecParameters* stream,
                                                               bool transformed, bool default_full_range = false);

    // Bilinear resize, YUV to RGB, LUT and 8-bit rounding in one pass. `rgb` is packed
    // width * height * 3, `luma` is width * height of BT.709-weighted transformed RGB.
    // The CUDA versions upload a LUT once per device and only enqueue work on `stream`;
    // surface and output must stay alive until the stream has been synchronized.
    void yuvToRgbLutCuda(const YuvSurface& surface, const CubeLut* lut, std::uint8_t* rgb,
                         int width, int height, cudaStream_t stream);
    void yuvToLumaLutCuda(const YuvSurface& surface, const CubeLut* lut, std::uint8_t* luma,
                          int width, int height, cudaStream_t stream);
    LFS_MEDIA_API void yuvToRgbLutCpu(const YuvSurface& surface, const CubeLut* lut, std::uint8_t* rgb,
                                      int width, int height);
    // The same for a host frame of any pixel format. What yuvSurfaceFromFrame() rejects, such as RGB,
    // planar GBR and float video, is resized to 16-bit RGB by swscale ahead of the LUT.
    LFS_MEDIA_API void frameToRgbLutCpu(const AVFrame& frame, const AVCodecParameters* stream, const CubeLut& lut,
                                        bool default_full_range, std::uint8_t* rgb, int width, int height);

    // Applies the LUT to a contiguous float32 [3, height, width] device image and clamps the result to
    // [0, 1]. `output` may be `input`. Shares the uploaded LUT and only enqueues work, like the above.
    void applyCubeLutChwCuda(const float* input, float* output, std::size_t width, std::size_t height,
                             const CubeLut& lut, cudaStream_t stream);

    LFS_LUT_HD float lutClamp(const float value, const float low, const float high) {
        return fminf(fmaxf(value, low), high);
    }

    // Tetrahedral interpolation: walks from the cell's low corner to its high corner along the
    // axes in order of decreasing fraction, which keeps the neutral axis exact.
    LFS_LUT_HD RgbF sampleCubeLut(const CubeLutView& lut, const RgbF& in) {
        if (!lut.lattice)
            return in;
        const float limit = static_cast<float>(lut.size - 1);
        const float x = lutClamp((in.r - lut.domain_min[0]) * lut.domain_scale[0], 0.0f, limit);
        const float y = lutClamp((in.g - lut.domain_min[1]) * lut.domain_scale[1], 0.0f, limit);
        const float z = lutClamp((in.b - lut.domain_min[2]) * lut.domain_scale[2], 0.0f, limit);
        const int last_cell = lut.size - 2;
        const int ix = static_cast<int>(x) < last_cell ? static_cast<int>(x) : last_cell;
        const int iy = static_cast<int>(y) < last_cell ? static_cast<int>(y) : last_cell;
        const int iz = static_cast<int>(z) < last_cell ? static_cast<int>(z) : last_cell;
        const float fx = x - static_cast<float>(ix);
        const float fy = y - static_cast<float>(iy);
        const float fz = z - static_cast<float>(iz);

        const int dx = 1;
        const int dy = lut.size;
        const int dz = lut.size * lut.size;
        int first = 0;
        int second = 0;
        float high = 0.0f;
        float mid = 0.0f;
        float low = 0.0f;
        if (fx >= fy) {
            if (fy >= fz) {
                first = dx, second = dx + dy, high = fx, mid = fy, low = fz;
            } else if (fx >= fz) {
                first = dx, second = dx + dz, high = fx, mid = fz, low = fy;
            } else {
                first = dz, second = dz + dx, high = fz, mid = fx, low = fy;
            }
        } else if (fz >= fy) {
            first = dz, second = dz + dy, high = fz, mid = fy, low = fx;
        } else if (fz >= fx) {
            first = dy, second = dy + dz, high = fy, mid = fz, low = fx;
        } else {
            first = dy, second = dy + dx, high = fy, mid = fx, low = fz;
        }

        const CubeLutSample* const cell = lut.lattice + ix + iy * dy + iz * dz;
        const CubeLutSample a = cell[0];
        const CubeLutSample b = cell[first];
        const CubeLutSample c = cell[second];
        const CubeLutSample d = cell[dx + dy + dz];
        const float wa = 1.0f - high;
        const float wb = high - mid;
        const float wc = mid - low;
        return {wa * a.r + wb * b.r + wc * c.r + low * d.r,
                wa * a.g + wb * b.g + wc * c.g + low * d.g,
                wa * a.b + wb * b.b + wc * c.b + low * d.b};
    }

    LFS_LUT_HD float readYuvSample(const YuvPlane& plane, const YuvSurface& surface,
                                   const int x, const int y) {
        const std::uint8_t* const row = plane.data + static_cast<std::size_t>(y) * plane.pitch;
        const int index = x * plane.step;
        return surface.wide
                   ? static_cast<float>(reinterpret_cast<const std::uint16_t*>(row)[index] >> surface.sample_shift)
                   : static_cast<float>(row[index]);
    }

    LFS_LUT_HD float sampleYuvPlane(const YuvPlane& plane, const YuvSurface& surface,
                                    const int width, const int height, const float x, const float y) {
        const float sx = lutClamp(x, 0.0f, static_cast<float>(width - 1));
        const float sy = lutClamp(y, 0.0f, static_cast<float>(height - 1));
        const int x0 = static_cast<int>(sx);
        const int y0 = static_cast<int>(sy);
        const int x1 = x0 + 1 < width ? x0 + 1 : x0;
        const int y1 = y0 + 1 < height ? y0 + 1 : y0;
        const float fx = sx - static_cast<float>(x0);
        const float fy = sy - static_cast<float>(y0);
        const float a = readYuvSample(plane, surface, x0, y0);
        const float b = readYuvSample(plane, surface, x1, y0);
        const float c = readYuvSample(plane, surface, x0, y1);
        const float d = readYuvSample(plane, surface, x1, y1);
        const float top = a + (b - a) * fx;
        return top + (c + (d - c) * fx - top) * fy;
    }

    // Output pixel (x, y) of the resized, converted and LUT-mapped surface, before rounding.
    LFS_LUT_HD RgbF convertYuvPixel(const YuvSurface& surface, const CubeLutView& lut,
                                    const int x, const int y, const int width, const int height) {
        const bool resize = width != surface.width || height != surface.height;
        const float sx = resize ? (static_cast<float>(x) + 0.5f) * static_cast<float>(surface.width) /
                                          static_cast<float>(width) -
                                      0.5f
                                : static_cast<float>(x);
        const float sy = resize ? (static_cast<float>(y) + 0.5f) * static_cast<float>(surface.height) /
                                          static_cast<float>(height) -
                                      0.5f
                                : static_cast<float>(y);
        const float cx = (sx - surface.chroma_offset_x) * surface.chroma_scale_x;
        const float cy = (sy - surface.chroma_offset_y) * surface.chroma_scale_y;
        const float y_code = resize ? sampleYuvPlane(surface.y, surface, surface.width, surface.height, sx, sy)
                                    : readYuvSample(surface.y, surface, x, y);
        const float u_code = sampleYuvPlane(surface.u, surface, surface.chroma_width, surface.chroma_height, cx, cy);
        const float v_code = sampleYuvPlane(surface.v, surface, surface.chroma_width, surface.chroma_height, cx, cy);
        const float luma = (y_code - surface.y_offset) * surface.y_scale;
        const float u = (u_code - surface.c_offset) * surface.c_scale;
        const float v = (v_code - surface.c_offset) * surface.c_scale;
        return sampleCubeLut(lut, {luma + surface.r_v * v,
                                   luma - surface.g_u * u - surface.g_v * v,
                                   luma + surface.b_u * u});
    }

    LFS_LUT_HD std::uint8_t roundToRgb8(const float value) {
        return static_cast<std::uint8_t>(lutClamp(value, 0.0f, 1.0f) * 255.0f + 0.5f);
    }

} // namespace lfs::io::video
