/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <core/tensor.hpp>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lfs::slam::cuda {

#ifdef __CUDACC__
#define LFS_VIDEO_HD __host__ __device__
#else
#define LFS_VIDEO_HD
#endif

    // Numeric values match FFmpeg AVChromaLocation (libavutil/pixfmt.h).
    // Unspecified is not a kernel mapping; the caller must select a concrete
    // location before launch.  Center is the historical NVDEC 4:2:0 siting.
    enum class VideoChromaLocation : int {
        Unspecified = 0,
        Left = 1,
        Center = 2,
        TopLeft = 3,
        Top = 4,
        BottomLeft = 5,
        Bottom = 6,
    };

    // FFmpeg chroma (0,0) sits in a coordinate system where luma (0,0) is the
    // origin and luma (1,1) is (256,256) (avcodec_enum_to_chroma_pos).  In
    // integer luma-centre units, chroma sample (j,k) therefore lies at
    // (2j+ox, 2k+oy) with ox = xpos/256, oy = ypos/256.
    LFS_VIDEO_HD inline bool chroma_location_luma_offsets(
        const VideoChromaLocation location, float& ox, float& oy) {
        switch (location) {
        case VideoChromaLocation::Left:
            ox = 0.0f;
            oy = 0.5f;
            return true;
        case VideoChromaLocation::Center:
            ox = 0.5f;
            oy = 0.5f;
            return true;
        case VideoChromaLocation::TopLeft:
            ox = 0.0f;
            oy = 0.0f;
            return true;
        case VideoChromaLocation::Top:
            ox = 0.5f;
            oy = 0.0f;
            return true;
        case VideoChromaLocation::BottomLeft:
            ox = 0.0f;
            oy = 1.0f;
            return true;
        case VideoChromaLocation::Bottom:
            ox = 0.5f;
            oy = 1.0f;
            return true;
        default:
            return false;
        }
    }

    // Per-axis mapping.  ox/oy == 0.5 keeps the exact historical NVDEC
    // expression; algebraic (src-0.5)*0.5 is not float32-identical for
    // arbitrary resize ratios.  Other sitings use the FFmpeg luma-centre
    // offset (src-o)*0.5.
    LFS_VIDEO_HD inline float chroma_sample_axis(const float src, const float o) {
        if (o == 0.5f)
            return (src + 0.5f) * 0.5f - 0.5f;
        return (src - o) * 0.5f;
    }

    LFS_VIDEO_HD inline void chroma_sample_coordinates(
        const float src_x, const float src_y, const float ox, const float oy,
        float& chroma_x, float& chroma_y) {
        chroma_x = chroma_sample_axis(src_x, ox);
        chroma_y = chroma_sample_axis(src_y, oy);
    }

    // Pointers refer to an AVFrame backed by an NVDEC CUDA surface.  The
    // caller must keep the AVFrame alive until the supplied stream has been
    // synchronized.  Pitches are in bytes and may differ between planes.
    struct VideoSurface {
        const void* y = nullptr;
        const void* uv = nullptr;
        std::size_t y_pitch = 0;
        std::size_t uv_pitch = 0;
        int width = 0;
        int height = 0;
        bool p010 = false;
        bool full_range = false;
        // Concrete FFmpeg location.  Unspecified is rejected at launch.
        VideoChromaLocation chroma_location = VideoChromaLocation::Center;
    };

    // matrix: 1 = BT.601, 2 = BT.709.  Range is selected by surface.full_range.
    // Chroma siting is selected by surface.chroma_location.
    void yuv_to_rgb_resize(const VideoSurface& surface,
                           lfs::core::Tensor& output,
                           int matrix,
                           cudaStream_t stream);

    void resize_rgb_u8(const lfs::core::Tensor& input,
                       lfs::core::Tensor& output,
                       cudaStream_t stream);

    // Extract bilinearly resized 8-bit full-range luma [dst_h, dst_w] from an
    // NV12 or P010 VideoSurface without touching chroma planes.
    void extract_luma_u8_resize(const VideoSurface& surface,
                                lfs::core::Tensor& output,
                                cudaStream_t stream);

    // Compute exact 4-neighbor green-channel Laplacian RMS sharpness on a
    // contiguous CUDA HWC uint8 RGB image without copying the image to CPU.
    [[nodiscard]] float optical_sharpness_rgb_u8(const lfs::core::Tensor& input,
                                                 cudaStream_t stream = nullptr);

} // namespace lfs::slam::cuda
