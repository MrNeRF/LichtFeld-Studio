/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/tensor_readback.hpp"
#include "lfs/training/ops/gsplat.hpp"

#include <array>
#include <vector>
namespace lfs::training::vulkan {
    // What backward needs from the forward it follows.
    struct GsplatFrame {
        core::Tensor mip, means, scales, quats, opacities, camera, view, camera_rays_oct, bg_color, bg_image;
        core::Tensor radii, means2d, colors, tile_offsets, alpha, last_ids, depths;
        core::Tensor visible;      // rows of the visible splats, ascending
        core::Tensor gaussian_ids; // per (tile, splat) pair, the splat's place in `visible`
        gpu_ops::GsplatRenderMode mode = gpu_ops::GsplatRenderMode::RGB;
        uint32_t count = 0, width = 0, height = 0, degree = 0, layout_rest = 0;
        uint32_t intersections = 0, visible_count = 0; // pairs, visible splats
    };

    // Everything the camera-space rays depend on. Floats are compared by their bits.
    struct GsplatRayKey {
        uint32_t model = 0, width = 0, height = 0;
        std::array<uint32_t, 4> intrinsics{};
        std::array<uint32_t, 3> coefficient_counts{};
        std::array<uint32_t, 12> coefficients{}; // radial 6, tangential 2, thin prism 4
        bool operator==(const GsplatRayKey&) const = default;
    };
    struct GsplatRayEntry {
        GsplatRayKey key;
        core::Tensor rays; // [H, W, 2], octahedral
    };

    struct VulkanGsplatState : gpu_ops::BackendState {
        GsplatFrame frame;
        bool live = false;
        // Size the pair buffers from the last frame and draw again when they were too small. Otherwise wait for the counts.
        bool indirect = true;
        core::Tensor control;
        std::string message;
        core::Tensor camera, radial, tangential, prism, image, alpha, last_ids, depth, normal, camera_rays;
        core::Tensor radii, means2d, colors, depth_keys, tile_counts, tile_offsets, block_counts, pair_counts;
        // The keys hold the depths of the visible splats first, then the tiles of the pairs.
        core::Tensor visible, keys_a, keys_b, ids_a, ids_b;
        core::Tensor rows, colour_gradient;
        std::vector<GsplatRayEntry> ray_cache; // the most recently used last
        core::TensorReadback intersection_readback;
    };

} // namespace lfs::training::vulkan
