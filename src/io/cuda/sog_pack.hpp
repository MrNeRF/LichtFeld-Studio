/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime.h>
#include <vector>

namespace lfs::io {

    struct SogGpuBasePackInput {
        const float* d_means = nullptr;          // [N, 3] float32
        const float* d_rotations = nullptr;      // [N, 4] float32 (w, x, y, z)
        const float* d_scales = nullptr;         // [N, 3] float32 (log scale)
        const float* d_sh0 = nullptr;            // [N, 3] float32
        const float* d_opacity = nullptr;        // [N] float32 (logit)
        const float* d_opacity_linear = nullptr; // optional [N] float32 true linear opacity (>=0, may exceed 1)
        const int32_t* d_indices = nullptr;      // [N] int32 Morton order, or nullptr if presorted
        int64_t num_rows = 0;
        int width = 0;
        int height = 0;
        int version = 3; // 2 or 3
        int kmeans_iterations = 10;
        cudaStream_t stream = nullptr;
    };

    struct SogGpuBasePackOutput {
        std::array<std::array<double, 2>, 3> means_min_max{};
        std::vector<float> scales_codebook; // 256 sorted floats
        std::vector<float> sh0_codebook;    // 256 sorted floats
        std::vector<uint8_t> means_l;       // width * height * 4
        std::vector<uint8_t> means_u;       // width * height * 4
        std::vector<uint8_t> quats;         // width * height * 4
        std::vector<uint8_t> scales;        // width * height * 4
        std::vector<uint8_t> sh0;           // width * height * 4
        uint8_t max_opacity_byte = 0;
    };

    // Fast GPU 16,384-bin weighted histogram + 1D Lloyd codebook quantization (scales + sh0),
    // GPU log-position bounds reduction, and fused RGBA8 packing for all 5 base SOG textures.
    // Copies only packed RGBA8 textures (20 B/splat) back to host instead of 56 B/splat float32.
    [[nodiscard]] bool pack_sog_base_textures_cuda(
        const SogGpuBasePackInput& input,
        SogGpuBasePackOutput& output);

    // GPU packing for shN_labels.webp (24-bit label in v3, 16-bit label in v2, opaque alpha=255).
    [[nodiscard]] bool pack_sog_sh_labels_cuda(
        const int32_t* d_sh_labels,
        const int32_t* d_indices,
        int64_t num_rows,
        int width,
        int height,
        int version,
        std::vector<uint8_t>& out_rgba,
        cudaStream_t stream = nullptr);

} // namespace lfs::io
