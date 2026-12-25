/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/gpu_elapsed.hpp"
#include "core/tensor_readback.hpp"
#include "dispatch.hpp"
#include "lfs/training/ops/raster.hpp"
#include <array>
#include <vector>
namespace lfs::training::vulkan {
    struct FastPush {
        uint64_t means, scales, rotations, opacities, sh0, sh, view, camera;
        uint64_t background, background_image, screen_share;
        uint64_t projected, control, offsets, visible_words, work_to_original;
        uint64_t counts, keys, values, ranges, image, alpha, depth, normal, transmittance, last;
        uint64_t status;
        uint32_t count, visible, width, height, grid_width, grid_height, active_bases, rest;
        uint32_t deferred, mip, render_normal, render_depth, stage, instances;
        float fx, fy, cx, cy, clip_left, clip_right, clip_top, clip_bottom;
        uint64_t sh_bounds;
        uint32_t sh_format, max_groups;
        uint64_t depth_order, ordered_counts, contributors, tile_order;
    };
    inline uint32_t specialization(const FastPush& p, uint32_t stage) {
        return stage | (p.active_bases << 4) | (p.rest << 9) | (p.sh_format << 13) |
               (p.render_normal << 15) | (p.render_depth << 16) | ((p.mip & 1u) << 17);
    }
    // The bits that only stages which read or step colours need. The others leave them out and share one pipeline.
    inline constexpr uint32_t fast_colour_bits = (31u << 4) | (15u << 9) | (3u << 13);
    // Requests the quadrant blend layout (fast_common.slangh). Pipelines drop
    // it on devices that cannot require 32-lane subgroups (dispatch.cpp).
    inline constexpr uint32_t fast_quadrants = 1u << 25;
    static_assert(sizeof(FastPush) == 352);
    static_assert(offsetof(FastPush, count) == 216);
    static_assert(offsetof(FastPush, fx) == 272);
    static_assert(offsetof(FastPush, depth_order) == 320);
    static_assert(offsetof(FastPush, ordered_counts) == 328);
    static_assert(offsetof(FastPush, contributors) == 336);
    static_assert(offsetof(FastPush, tile_order) == 344);
    // Sorts a splat by its distance to the camera instead of its view depth.
    inline constexpr uint32_t fast_radial_sort = 1u << 18;
    // Bytes of one projected splat without its normal: 16 of centre and region box, 32 of conic, opacity, colour and
    // depth. fast_common.slangh splits them into two arrays in one buffer.
    struct Projected {
        float mean[2];
        uint16_t bounds[4];
        float conic[3], opacity, color[3], depth;
    };
    static_assert(sizeof(Projected) == 48);
    // Words of the control buffer, named in fast_common.slangh.
    namespace fast_control {
        inline constexpr size_t words = 64;
        inline constexpr size_t status = 1, work = 2, emit = 4, ranges = 12, raster = 20, instances = 24, visible = 32, required = 33;
        inline constexpr uint32_t too_many_instances = 1, instances_out_of_range = 2, too_many_visible = 4;
    } // namespace fast_control
    struct FastState : gpu_ops::BackendState {
        core::GpuElapsed* timer = nullptr;
        core::TensorReadback scalar_readback;
        void mark(size_t event) {
            if (timer)
                (void)timer->mark(event, core::TensorExecutionTarget::current());
        }
        std::array<core::Tensor, 48> scratch;
        // `exact` leaves out the headroom, for sizes that already include one.
        core::Tensor temporary(size_t slot, size_t count, core::DataType dtype = core::DataType::Float32,
                               bool clear = false, bool exact = false) {
            if (count == 0)
                return core::Tensor::empty({0}, core::Device::GPU, dtype);
            auto& buffer = scratch.at(slot);
            if (!buffer.is_valid() || buffer.dtype() != dtype || buffer.numel() < count) {
                const size_t capacity = (count + (exact ? 0 : (count + 3) / 4) + 255) & ~size_t{255};
                buffer = core::Tensor{};
                buffer = core::Tensor::empty({capacity}, core::Device::GPU, dtype);
            }
            auto result = buffer.slice(0, 0, count);
            if (clear)
                result.zero_();
            return result;
        }
        FastPush push{};
        uint32_t variant(uint32_t stage) const { return specialization(push, stage) | (quadrants ? fast_quadrants : 0u); }
        std::vector<core::Tensor> inputs;
        gpu_ops::ShParams sh;
        core::Tensor projected, control, offsets, visible_words, work_to_original;
        core::Tensor counts, keys_a, keys_b, values_a, values_b, ranges, transmittance, last;
        core::Tensor depth_keys_a, depth_keys_b, depth_values_a, depth_values_b, ordered_counts, contributors, tile_order;
        core::Tensor image, alpha, depth, normal;
        // The direct path is retained for bitwise overflow/retry regression tests.
        bool indirect = true;
        // Tests clear this to run the subgroup-size independent blend.
        bool quadrants = true;
        // Tests clear this to store the gradients and step the optimizer separately.
        bool fused = true;
        // Retain the synchronous submission order for exact state regressions.
        bool submit_before_status = true;
        bool live = false;
        // The next forward returns before the GPU has counted its splats and tile instances. Until the count is
        // resolved the frame may turn out cut off, and its backward then writes nothing.
        bool defer_count = false;
        bool count_pending = false;
        bool radial = false;
        // The optimizer variant whose successors are compiling or compiled.
        uint32_t prepared = 0;
        // The last resolved count: whether the frame was whole, whether it showed anything, and its splats.
        gpu_ops::RasterResult::Code count_code = gpu_ops::RasterResult::Code::Success;
        bool has_work = false;
        size_t visible_rows = 0;
        // Rows the compact buffers hold, and the instance capacity tests force; 0: not chosen.
        size_t visible_capacity = 0, forced_instances = 0;
        // Instance capacity an overflow asks of the next attempt.
        size_t grown_instances = 0;
        std::string message;
    };
    gpu_ops::RasterResult fast_forward(gpu_ops::FastSaved&, const gpu_ops::SplatInputs&,
                                       gpu_ops::In view, gpu_ops::In camera, gpu_ops::In background, gpu_ops::In background_image,
                                       const gpu_ops::FastParams&, const gpu_ops::RenderOutputs&, gpu_ops::Out screen_share);
    gpu_ops::RasterResult fast_resolve_count(gpu_ops::FastSaved&, bool wait);
    void fast_backward(gpu_ops::FastSaved&, const gpu_ops::RenderGradients&, gpu_ops::Out densification,
                       gpu_ops::In error, gpu_ops::In edge, gpu_ops::Out scores, const gpu_ops::BackwardAdam&, DensificationType);
    std::vector<StorageRef> fast_storage(const FastState&);
} // namespace lfs::training::vulkan
