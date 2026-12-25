/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "core/tensor_image.hpp"
#include "lfs/training/ops/types.hpp"

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace lfs::training::kernels::blob_seeding {

    enum PeakField : int { PeakX = 0,
                           PeakY,
                           PeakView,
                           PeakPolarity,
                           PeakR,
                           PeakG,
                           PeakB,
                           PeakFieldCount };

    // SweepAccepted is 1 when enough covisible views support SweepDepth, else 0.
    enum SweepField : int { SweepDepth = 0,
                            SweepAccepted,
                            SweepFieldCount };

    struct ViewPeaks {
        lfs::core::Tensor peaks;  // [count, PeakFieldCount] float32
        lfs::core::Tensor bitmap; // ceil(H*W/16) uint32 words, 2 bits per pixel, dilated by one pixel
        std::array<float, 2> density{};
    };

    struct SweepView {
        float R[9]; // world to camera, row major
        float t[3];
        float fx, fy, cx, cy;
        int width, height;
        uint64_t bitmap_offset; // Offset in uint32 words into the packed bitmap tensor.
        float density[2];
        float z_min, z_max;
    };

    // Detects compact bright and dark blobs (local contrast maxima over a 5x5 window, contrast =
    // 0-255 luminance against its 7x7 grey opening or closing) in a GPU float32 [C, H, W] image
    // with C >= 3 and values in [0, 1].
    // Scratch buffers reused across detect_peaks calls; growing them per call fragments the memory pool
    // because every call also allocates the peaks and bitmap it returns.
    struct DetectionWorkspace {
        lfs::core::Tensor rgb, rows, a, b, c, mask, peaks, counters, bitmap;
    };

    // The returned peaks and bitmap are views into the workspace, valid until its next use.
    // A lens resamples peaks and bitmap onto its undistorted view, for a photograph that keeps its own distortion.
    ViewPeaks detect_peaks(const lfs::core::Tensor& image, int view, DetectionWorkspace& workspace,
                           const lfs::core::UndistortParams* lens = nullptr);

    // Averages factor x factor pixel blocks of a GPU [C, H, W] uint8 or float32 image (C >= 3) into a
    // float32 [3, H / factor, W / factor] image in [0, 1], stored in workspace.rgb.
    lfs::core::Tensor downsample_rgb(const lfs::core::Tensor& image, int factor,
                                     DetectionWorkspace& workspace);

    // For every peak, sweeps depth along its pixel ray and counts the neighbour views whose
    // peak bitmap of the same polarity is hit, minus the hits expected by chance. views and
    // neighbors ([V, K] int32, -1 padded) are device arrays. Returns [P, SweepFieldCount].
    lfs::core::Tensor sweep_peaks(const lfs::core::Tensor& peaks,
                                  const lfs::core::Tensor& views,
                                  const lfs::core::Tensor& neighbors,
                                  const lfs::core::Tensor& bitmaps);

    // Where to look for sealed foreground that renders empty: every `pitch` pixels of a width x height frame.
    struct VoidCellQuery {
        int width = 0;
        int height = 0;
        int pitch = 16;
        bool mask_is_seg_ignore = false; // the mask marks ignored pixels beside the segmented ones
        float mask_keep_min = 0.0f;      // smallest float mask value of a kept pixel, with mask_is_seg_ignore
        int min_cells = 1;
    };

    // Pixels (x, y) in row order whose alpha is below 0.25 although `seal` is 255 there and at the four
    // neighbours one pitch away. `mask` and `roi` narrow the choice and may be invalid. The search runs on the
    // GPU, so no full-frame map has to be read back; fewer than min_cells hits return an empty list.
    std::vector<std::pair<int, int>> collect_void_seed_cells(const lfs::core::Tensor& seal,
                                                             const lfs::core::Tensor& alpha,
                                                             const lfs::core::Tensor& mask,
                                                             const lfs::core::Tensor& roi,
                                                             const VoidCellQuery& query);

} // namespace lfs::training::kernels::blob_seeding

namespace lfs::gpu_ops {
    struct BlobOps {
        training::kernels::blob_seeding::ViewPeaks (*detect)(In, int, training::kernels::blob_seeding::DetectionWorkspace&);
        Tensor (*downsample)(In, int, training::kernels::blob_seeding::DetectionWorkspace&);
        Tensor (*sweep)(In, In, In, In);
        // seal is UInt8, alpha and roi are Float32, mask is UInt8 or Float32; all contiguous.
        std::vector<std::pair<int, int>> (*void_cells)(In seal, In alpha, In mask, In roi,
                                                       const training::kernels::blob_seeding::VoidCellQuery&);
        // detect for a photograph seen through a lens. Null: only undistorted photographs are supported.
        training::kernels::blob_seeding::ViewPeaks (*detect_lens)(In, int, training::kernels::blob_seeding::DetectionWorkspace&,
                                                                  const core::UndistortParams&) = nullptr;
    };
} // namespace lfs::gpu_ops
