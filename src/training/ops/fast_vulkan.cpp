/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/memory_pressure.hpp"
#include "core/tensor/backend/vulkan/vk_recorder.hpp"
#include "lfs/training/ops/pair_sort_vulkan.hpp"
#include "vulkan/fast_state.hpp"
#include <bit>
#include <climits>
#include <cmath>
#include <format>
#include <utility>

namespace lfs::training::vulkan {
    using namespace gpu_ops;
    using core::DataType;
    using core::Device;
    std::vector<StorageRef> fast_storage(const FastState& s) {
        std::vector<StorageRef> result;
        for (const auto& t : s.inputs)
            if (t.is_valid() && t.numel())
                result.push_back(ref(t));
        for (const auto* t : {&s.projected, &s.control, &s.offsets, &s.visible_words, &s.work_to_original,
                              &s.counts, &s.keys_a, &s.keys_b, &s.values_a, &s.values_b, &s.ranges, &s.transmittance, &s.last,
                              &s.depth_keys_a, &s.depth_keys_b, &s.depth_values_a, &s.depth_values_b, &s.ordered_counts, &s.contributors,
                              &s.tile_order, &s.image, &s.alpha, &s.depth, &s.normal})
            if (t->is_valid() && t->numel())
                result.push_back(ref(*t));
        return result;
    }
    namespace {
        // Scratch slots of the two scans; each level of a scan takes two.
        constexpr size_t kInstanceScan = 12, kVisibleScan = 34;
        Tensor inclusive_counts(FastState& s, In input, size_t slot) {
            auto output = s.temporary(slot, input.numel(), DataType::Int64);
            const size_t blocks = (input.numel() + 255) / 256;
            auto totals = s.temporary(slot + 1, blocks, DataType::Int64);
            FastPush p{};
            p.count = input.numel();
            p.stage = 6;
            p.counts = address(input);
            p.offsets = address(output);
            p.control = address(totals);
            const std::array reads{ref(input)};
            const std::array writes{ref(output), ref(totals)};
            dispatch("fast_forward", p, reads, writes, groups(input.numel()), p.stage);
            if (blocks > 1) {
                auto prefix = inclusive_counts(s, totals, slot + 2);
                p.stage = 7;
                p.control = address(prefix);
                const std::array offset_reads{ref(output), ref(prefix)};
                const std::array offset_writes{ref(output)};
                dispatch("fast_forward", p, offset_reads, offset_writes, groups(input.numel()), p.stage);
            }
            return output;
        }
        void check(In t, size_t elements) {
            LFS_ASSERT_MSG(t.is_valid() && t.is_contiguous() && t.dtype() == DataType::Float32 && t.numel() == elements,
                           "Fast input must be contiguous float with the expected size");
            if (elements)
                (void)ref(t);
        }
        void launch(FastState& s, uint32_t stage, size_t work) {
            s.push.stage = stage;
            std::vector<StorageRef> reads, writes;
            const auto append = [](auto& refs, std::initializer_list<const Tensor*> tensors) {
                for (const auto* tensor : tensors)
                    if (tensor->is_valid() && tensor->numel())
                        refs.push_back(ref(*tensor));
            };
            if (stage == 0) {
                for (const size_t i : {0, 1, 2, 3, 7})
                    append(reads, {&s.inputs[i]});
                append(writes, {&s.visible_words, &s.counts});
            } else if (stage == 1) {
                append(reads, {&s.offsets, &s.visible_words});
                append(writes, {&s.visible_words, &s.work_to_original, &s.control});
            } else if (stage == 2) {
                for (size_t i = 0; i < 9; ++i)
                    append(reads, {&s.inputs[i]});
                append(reads, {&s.inputs[11], &s.work_to_original, &s.control});
                append(writes, {&s.projected, &s.counts, &s.inputs[11], &s.depth_keys_a, &s.depth_values_a});
            } else if (stage == 3) {
                append(reads, {&s.projected, &s.offsets, &s.depth_values_a, &s.depth_values_b, &s.work_to_original,
                               &s.inputs[0], &s.inputs[8]});
                append(writes, {&s.keys_a, &s.values_a, &s.counts});
            } else if (stage == 10) {
                append(reads, {&s.counts, &s.depth_values_a, &s.depth_values_b, &s.control});
                append(writes, {&s.ordered_counts});
            } else if (stage == 4) {
                append(reads, {&s.keys_a, &s.keys_b, &s.values_a, &s.values_b});
                append(writes, {&s.ranges});
            } else if (stage == 9) {
                append(reads, {&s.ranges});
                append(writes, {&s.tile_order});
            } else {
                LFS_ASSERT_MSG(stage == 5, "Unexpected forward raster stage");
                append(reads, {&s.projected, &s.values_a, &s.values_b, &s.ranges, &s.tile_order,
                               &s.inputs[9], &s.inputs[10]});
                // fast_blend.slang flags the blended splats in the spent tile counts.
                append(writes, {&s.image, &s.alpha, &s.depth, &s.normal, &s.transmittance, &s.last,
                                &s.contributors, &s.counts});
            }
            const auto variant_of = [&](const uint32_t other) {
                return (s.variant(other) & (other == 2 ? ~0u : ~fast_colour_bits)) | (s.radial ? fast_radial_sort : 0u);
            };
            const uint32_t variant = variant_of(stage);
            if (stage == 0)
                for (const uint32_t later : {1u, 2u, 3u, 4u, 5u})
                    prepare("fast_forward", variant_of(later));
            if (s.push.max_groups != 0 && stage >= 3 && stage <= 5) {
                const size_t word = stage == 3 ? fast_control::emit : stage == 4 ? fast_control::ranges
                                                                                 : fast_control::raster;
                dispatch("fast_forward", s.push, reads, writes, 0, variant, ref(s.control), word * 4);
            } else
                dispatch("fast_forward", s.push, reads, writes, groups(work), variant);
        }
        RasterResult failure(FastState& s, RasterResult::Code code, std::string message) {
            s.message = std::move(message);
            s.live = false;
            return {code, false, s.message};
        }
        // Small models keep room for every row; above, a quarter is more than most views show.
        constexpr size_t kAlwaysVisible = 131072;
        size_t visible_capacity(const FastState& s, size_t count) {
            if (count < kAlwaysVisible)
                return count;
            return std::min(count, s.visible_capacity ? s.visible_capacity : std::max(kAlwaysVisible, count / 4));
        }
        size_t instance_capacity(FastState& s, size_t count, bool retry) {
            if (s.forced_instances && !retry)
                return s.forced_instances;
            const size_t held = s.scratch[10].is_valid() ? s.scratch[10].numel() : std::min(size_t{1} << 20, count * 8);
            return std::max({size_t{256}, held, std::exchange(s.grown_instances, 0)});
        }
        // Everything the host learns about a frame, in one copy: the control words from the status on.
        using Status = std::array<uint32_t, fast_control::required>;
        uint32_t word(const Status& status, size_t index) { return status[index - fast_control::status]; }
        uint64_t required_instances(const Status& status) {
            return word(status, fast_control::instances) | (uint64_t(word(status, fast_control::instances + 1)) << 32);
        }
        void read_status(FastState& s) {
            s.scalar_readback.enqueue_range(s.control, fast_control::status * 4, sizeof(Status));
        }
        // Makes room for what the frame needed. False: no room would do.
        bool grow(FastState& s, const Status& status) {
            const uint32_t flags = word(status, fast_control::status);
            if (flags & fast_control::instances_out_of_range)
                return false;
            if (flags & fast_control::too_many_visible) {
                const size_t required = word(status, fast_control::required);
                s.visible_capacity = std::min(size_t(s.push.count), (required + required / 8 + 255) & ~size_t{255});
            }
            if (flags & fast_control::too_many_instances) {
                // Limit speculative slack to 4 MiB per pair buffer.
                const uint64_t required = required_instances(status);
                const uint64_t capacity = required + std::min((required + 3) / 4, uint64_t{1} << 20);
                s.grown_instances = std::min(uint64_t(INT_MAX), (capacity + 255) & ~uint64_t{255});
            }
            return true;
        }
    } // namespace
    RasterResult fast_forward(FastSaved& saved, const SplatInputs& inputs,
                              In view, In camera, In background, In background_image, const FastParams& params,
                              const RenderOutputs& outputs, Out screen_share) {
        LFS_ASSERT_MSG(saved.backend != nullptr, "Fast forward requires a created state");
        auto& s = static_cast<FastState&>(*saved.backend);
        // A step that ended early may have left its count behind.
        if (s.count_pending)
            (void)fast_resolve_count(saved, true);
        s.live = false;
        s.message.clear();
        LFS_ASSERT_MSG(!params.lens && !params.surface_depth, "The Vulkan FastGS renderer has no native lens and no surface depth");
        const int width = params.tile_w > 0 ? params.tile_w : params.full_image.w;
        const int height = params.tile_h > 0 ? params.tile_h : params.full_image.h;
        LFS_ASSERT_MSG(width > 0 && height > 0 && uint64_t(width) * height <= INT_MAX, "Fast image exceeds signed indexing");
        LFS_ASSERT_MSG(params.intrinsics.fx > 0 && params.intrinsics.fy > 0 && std::isfinite(params.intrinsics.fx) && std::isfinite(params.intrinsics.fy), "Fast requires positive finite focal lengths");
        const size_t count = inputs.means.shape()[0], pixels = size_t(width) * height;
        if (count == 0)
            return failure(s, RasterResult::Code::Failed, "Fast n_primitives is 0");
        LFS_ASSERT_MSG(count <= INT_MAX, "Fast primitive count exceeds signed indexing");
        check(inputs.means, count * 3);
        check(inputs.raw_scales, count * 3);
        check(inputs.raw_rotations, count * 4);
        check(inputs.raw_opacities, count);
        check(inputs.sh0, count * 3);
        check(view, 16);
        check(camera, 3);
        if (background_image.is_valid() && background_image.numel())
            check(background_image, 3 * pixels);
        else if (background.is_valid())
            check(background, 3);
        if (screen_share.is_valid() && screen_share.numel())
            check(screen_share, count);
        LFS_ASSERT_MSG(params.sh.active_bases == 1 || params.sh.active_bases == 4 || params.sh.active_bases == 9 || params.sh.active_bases == 16, "Fast SH degree must be 0..3");
        LFS_ASSERT_MSG(params.sh.layout_bases >= params.sh.active_bases && params.sh.layout_bases <= 16, "Fast SH layout is smaller than active degree");
        s.inputs = {inputs.means, inputs.raw_scales, inputs.raw_rotations, inputs.raw_opacities, inputs.sh0, inputs.shN,
                    inputs.sh_value_bounds, view, camera, background, background_image, screen_share};
        // Drop the previous step's workspace handles so a stage this step skips
        // does not leave them in fast_storage(). The status buffer persists.
        for (auto* tensor : {&s.projected, &s.control, &s.offsets, &s.visible_words,
                             &s.work_to_original, &s.counts, &s.keys_a, &s.keys_b,
                             &s.values_a, &s.values_b, &s.ranges, &s.transmittance,
                             &s.last, &s.depth_keys_a, &s.depth_keys_b,
                             &s.depth_values_a, &s.depth_values_b, &s.ordered_counts, &s.contributors, &s.tile_order})
            *tensor = Tensor{};
        auto& p = s.push;
        p = {};
        p.count = count;
        p.width = width;
        p.height = height;
        p.grid_width = (width + 15) / 16;
        p.grid_height = (height + 15) / 16;
        const uint64_t tiles = uint64_t(p.grid_width) * p.grid_height;
        // The projection stores its boxes in regions of 8x4 pixels, 16 bits a side.
        LFS_ASSERT_MSG(p.grid_width <= 32767 && p.grid_height <= 16383 && tiles <= INT_MAX / 256, "Fast tile grid exceeds indexing capacity");
        const uint32_t tile_bits = std::bit_width(static_cast<uint32_t>(tiles - 1));
        // Small frames do not amortize a sort of the splats ahead of the one of their tiles.
        const bool depth_ordered = count >= kAlwaysVisible;
        const auto key_width = !depth_ordered ? PairSortKeys::Bits64 : tiles <= 65536 ? PairSortKeys::Bits16
                                                                                      : PairSortKeys::Bits32;
        const auto key_type = depth_ordered ? DataType::UInt32 : DataType::Int64;
        const auto key_elements = [key_width](const size_t keys) { return key_width == PairSortKeys::Bits16 ? (keys + 1) / 2 : keys; };
        const uint32_t sort_bits = tile_bits + (depth_ordered ? 0 : 32);
        s.radial = params.radial_sort;
        const bool deferred = std::exchange(s.defer_count, false) && s.indirect;
        p.deferred = deferred;
        s.sh = params.sh;
        p.active_bases = params.sh.active_bases;
        p.rest = params.sh.layout_bases - 1;
        // Keep the push block within its existing size: low bit is mip, remaining bits encode dilation.
        p.mip = (std::bit_cast<uint32_t>(params.dilation_scale) & ~1u) | uint32_t(params.mip_filter);
        p.render_normal = params.render_normal;
        p.render_depth = params.render_depth;
        p.fx = params.intrinsics.fx;
        p.fy = params.intrinsics.fy;
        p.cx = params.intrinsics.cx - params.tile_x;
        p.cy = params.intrinsics.cy - params.tile_y;
        p.clip_left = (-0.15f * width - p.cx) / p.fx;
        p.clip_right = (1.15f * width - p.cx) / p.fx;
        p.clip_top = (-0.15f * height - p.cy) / p.fy;
        p.clip_bottom = (1.15f * height - p.cy) / p.fy;
        p.means = address(inputs.means);
        p.scales = address(inputs.raw_scales);
        p.rotations = address(inputs.raw_rotations);
        p.opacities = address(inputs.raw_opacities);
        p.sh0 = address(inputs.sh0);
        p.view = address(view);
        p.camera = address(camera);
        p.background = address(background);
        p.background_image = address(background_image);
        p.screen_share = address(screen_share);
        try {
            s.mark(0);
            if (p.rest) {
                const bool q16 = params.sh.storage == ShStorage::Q16;
                const auto dtype = params.sh.storage == ShStorage::Float32 ? DataType::Float32 : DataType::Float16;
                const size_t width = q16 ? p.rest * 3 : ((p.rest * 3 + 3) / 4) * 4;
                LFS_ASSERT_MSG(inputs.shN.is_contiguous() && inputs.shN.dtype() == dtype &&
                                   inputs.shN.numel() >= ((count + 31) / 32) * 32 * width,
                               "Fast SH storage is smaller than its swizzled layout");
                if (q16)
                    LFS_ASSERT_MSG(inputs.sh_value_bounds.is_contiguous() && inputs.sh_value_bounds.dtype() == DataType::Float32 &&
                                       inputs.sh_value_bounds.numel() >= ((count + 255) / 256) * 2,
                                   "Fast SH bounds are smaller than the live block count");
                p.sh = address(inputs.shN);
                p.sh_bounds = q16 ? address(inputs.sh_value_bounds) : 0;
                p.sh_format = params.sh.storage == ShStorage::Float32 ? 1 : q16 ? 3
                                                                                : 2;
            }
            s.image = Tensor::empty({3, size_t(height), size_t(width)}, Device::GPU);
            s.alpha = Tensor::empty({1, size_t(height), size_t(width)}, Device::GPU);
            s.depth = params.render_depth ? Tensor::empty({1, size_t(height), size_t(width)}, Device::GPU) : Tensor{};
            s.normal = params.render_normal ? Tensor::empty({3, size_t(height), size_t(width)}, Device::GPU) : Tensor{};
            p.image = address(s.image);
            p.alpha = address(s.alpha);
            p.depth = address(s.depth);
            p.normal = address(s.normal);
            s.ranges = s.temporary(0, tiles * 2, DataType::Int32, true);
            p.ranges = address(s.ranges);
            s.transmittance = s.temporary(1, tiles * 256, DataType::Float32);
            s.last = s.temporary(2, tiles * 256, DataType::Int32, true);
            p.transmittance = address(s.transmittance);
            p.last = address(s.last);
            // Tile validation uses the deferred device-fault channel, which is
            // checked by the next queue/readback synchronization.
            p.status = core::internal::acquire_vulkan_context()->fault_address();
            const auto publish = [&](bool has_work) -> RasterResult {
                outputs.image = Tensor(s.image);
                outputs.alpha = Tensor(s.alpha);
                outputs.depth = Tensor(s.depth);
                outputs.normal = Tensor(s.normal);
                s.live = true;
                s.has_work = has_work;
                s.count_code = RasterResult::Code::Success;
                return {RasterResult::Code::Success, has_work, {}};
            };
            const size_t blocks = (count + 255) / 256;
            s.visible_words = s.temporary(4, (count + 31) / 32 * 2, DataType::UInt32);
            p.visible_words = address(s.visible_words);
            s.control = s.temporary(3, fast_control::words, DataType::UInt32);
            const auto block_counts = s.temporary(33, blocks, DataType::Int64);
            s.counts = block_counts;
            p.counts = address(s.counts);
            launch(s, 0, count);
            const auto block_offsets = inclusive_counts(s, block_counts, kVisibleScan);
            const auto drop_rows = [&] {
                for (auto* tensor : {&s.work_to_original, &s.projected, &s.counts, &s.depth_keys_a, &s.depth_keys_b,
                                     &s.depth_values_a, &s.depth_values_b, &s.ordered_counts, &s.contributors,
                                     &s.keys_a, &s.keys_b, &s.values_a, &s.values_b})
                    *tensor = Tensor{};
            };
            // Worth its two passes over the tiles only when many of them share the GPU.
            const auto order_tiles = [&] {
                if (!s.quadrants || tiles <= 256)
                    return;
                s.tile_order = s.temporary(44, tiles, DataType::UInt32);
                p.tile_order = address(s.tile_order);
                launch(s, 9, 1);
            };
            for (bool retry = false;; retry = true) {
                // Rows of the buffers below: the visible splats in their original order, which keeps ties in depth
                // stable. One that does not fit empties the frame, and the count below reports it.
                const size_t visible = visible_capacity(s, count);
                drop_rows();
                p.visible = visible;
                p.control = address(s.control);
                s.offsets = block_offsets;
                p.offsets = address(s.offsets);
                s.work_to_original = s.temporary(5, visible, DataType::UInt32, false, true);
                p.work_to_original = address(s.work_to_original);
                launch(s, 1, count);
                s.projected = s.temporary(6, visible * (sizeof(Projected) / 4 + (params.render_normal ? 4 : 0)), DataType::Float32, false, true);
                p.projected = address(s.projected);
                s.counts = s.temporary(7, visible, DataType::Int64, false, true);
                p.counts = address(s.counts);
                p.depth_order = 0;
                if (depth_ordered) {
                    s.depth_keys_a = s.temporary(28, visible, DataType::UInt32, false, true);
                    s.depth_keys_b = s.temporary(29, visible, DataType::UInt32, false, true);
                    s.depth_values_a = s.temporary(30, visible, DataType::UInt32, false, true);
                    s.depth_values_b = s.temporary(31, visible, DataType::UInt32, false, true);
                    p.keys = address(s.depth_keys_a);
                    p.values = address(s.depth_values_a);
                    p.depth_order = p.values;
                }
                launch(s, 2, visible);
                for (size_t event = 1; event <= 4; ++event)
                    s.mark(event);
                if (depth_ordered) {
                    const bool in_a = vulkan_pair_sort({&s.depth_keys_a, &s.depth_keys_b, &s.depth_values_a, &s.depth_values_b},
                                                       visible, 0, 32, false, nullptr, &s.control);
                    p.depth_order = address(in_a ? s.depth_values_a : s.depth_values_b);
                    s.ordered_counts = s.temporary(27, visible, DataType::Int64, false, true);
                    p.ordered_counts = address(s.ordered_counts);
                    launch(s, 10, visible);
                }
                // The rows after the visible ones count nothing, so the last offset is the total.
                s.offsets = inclusive_counts(s, depth_ordered ? s.ordered_counts : s.counts, kInstanceScan);
                p.offsets = address(s.offsets);
                s.mark(5);
                if (!s.indirect) {
                    Status status{};
                    read_status(s);
                    s.scalar_readback.wait(std::as_writable_bytes(std::span(status)));
                    if (word(status, fast_control::status) != 0) {
                        (void)grow(s, status);
                        continue;
                    }
                    int64_t instances = 0;
                    s.scalar_readback.enqueue_range(s.offsets, (p.visible - 1) * sizeof(instances), sizeof(instances));
                    s.scalar_readback.wait(std::as_writable_bytes(std::span(&instances, 1)));
                    if (instances < 0 || instances > INT_MAX)
                        return failure(s, RasterResult::Code::InstanceOverflow, "Fast instance count exceeds signed indexing");
                    p.instances = static_cast<uint32_t>(instances);
                    s.visible_rows = word(status, fast_control::visible);
                    s.mark(6);
                    s.contributors = s.temporary(32, p.instances, DataType::UInt8, true);
                    p.contributors = address(s.contributors);
                    s.keys_a = s.temporary(8, key_elements(p.instances), key_type);
                    s.keys_b = s.temporary(9, key_elements(p.instances), key_type);
                    s.values_a = s.temporary(10, p.instances, DataType::UInt32);
                    s.values_b = s.temporary(11, p.instances, DataType::UInt32);
                    p.keys = address(s.keys_a);
                    p.values = address(s.values_a);
                    launch(s, 3, p.visible);
                    const bool in_a = sort_bits == 0 || vulkan_pair_sort({&s.keys_a, &s.keys_b, &s.values_a, &s.values_b}, p.instances, 0, sort_bits, key_width);
                    p.keys = address(in_a ? s.keys_a : s.keys_b);
                    p.values = address(in_a ? s.values_a : s.values_b);
                    launch(s, 4, p.instances);
                    order_tiles();
                    s.mark(7);
                    s.mark(8);
                    launch(s, 5, tiles * 256);
                    s.mark(9);
                    return publish(p.instances != 0);
                }
                p.max_groups = core::internal::acquire_vulkan_context()->caps().max_workgroup_count[0];
                const size_t capacity = instance_capacity(s, count, retry);
                // Retained buffers already include bounded growth headroom.
                for (size_t slot = 8; slot < 12; ++slot) {
                    const auto dtype = slot < 10 ? key_type : DataType::UInt32;
                    const size_t elements = slot < 10 ? key_elements(capacity) : capacity;
                    if (!s.scratch[slot].is_valid() || s.scratch[slot].dtype() != dtype || s.scratch[slot].numel() < elements) {
                        s.scratch[slot] = Tensor{};
                        s.scratch[slot] = Tensor::empty({elements}, Device::GPU, dtype);
                    }
                }
                s.keys_a = Tensor(s.scratch[8]);
                s.keys_b = Tensor(s.scratch[9]);
                s.values_a = Tensor(s.scratch[10]);
                s.values_b = Tensor(s.scratch[11]);
                p.instances = capacity;
                s.contributors = s.temporary(32, capacity, DataType::UInt8, true, true);
                p.contributors = address(s.contributors);
                p.keys = address(s.keys_a);
                p.values = address(s.values_a);
                p.stage = 8;
                const std::array count_reads{ref(s.offsets), ref(s.control)};
                const std::array count_writes{ref(s.control)};
                dispatch("fast_forward", p, count_reads, count_writes, 1, specialization(p, 8));
                read_status(s);
                s.mark(6);
                launch(s, 3, p.visible);
                const bool in_a = sort_bits == 0 || vulkan_pair_sort({&s.keys_a, &s.keys_b, &s.values_a, &s.values_b}, p.instances, 0, sort_bits, key_width, nullptr, &s.control);
                p.keys = address(in_a ? s.keys_a : s.keys_b);
                p.values = address(in_a ? s.values_a : s.values_b);
                launch(s, 4, p.instances);
                order_tiles();
                s.mark(7);
                s.mark(8);
                launch(s, 5, tiles * 256);
                s.mark(9);
                // Keep the already-recorded indirect forward work running
                // while the host validates the earlier status copy.
                if (s.submit_before_status)
                    core::internal::acquire_vulkan_context()->recorders().flush_current();
                if (deferred) {
                    s.count_pending = true;
                    return publish(true);
                }
                Status status{};
                // Validate before exposing output or scheduling any optimizer writes.
                if (!s.scalar_readback.poll(std::as_writable_bytes(std::span(status))))
                    s.scalar_readback.wait(std::as_writable_bytes(std::span(status)));
                s.visible_rows = word(status, fast_control::visible);
                if (word(status, fast_control::status) == 0)
                    return publish(word(status, fast_control::work) != 0);
                if (!grow(s, status))
                    return failure(s, RasterResult::Code::InstanceOverflow, "Fast instance count exceeds signed indexing");
            }
        } catch (const core::MemoryAllocationError& error) {
            return failure(s, RasterResult::Code::ResourceExhausted, error.what());
        } catch (const std::bad_alloc& error) {
            return failure(s, RasterResult::Code::ResourceExhausted, error.what());
        }
    }
    RasterResult fast_resolve_count(FastSaved& saved, const bool wait) {
        LFS_ASSERT_MSG(saved.backend != nullptr, "Fast count requires a created state");
        auto& s = static_cast<FastState&>(*saved.backend);
        if (!s.count_pending)
            return {s.count_code, s.has_work && s.count_code == RasterResult::Code::Success, s.message};
        Status status{};
        const auto bytes = std::as_writable_bytes(std::span(status));
        if (!s.scalar_readback.poll(bytes)) {
            if (!wait)
                return {RasterResult::Code::Pending, false, {}};
            // The work recorded since the forward keeps the GPU busy during the wait.
            core::internal::acquire_vulkan_context()->recorders().flush_current();
            s.scalar_readback.wait(bytes);
        }
        s.count_pending = false;
        s.has_work = word(status, fast_control::work) != 0;
        s.visible_rows = word(status, fast_control::visible);
        if (word(status, fast_control::status) == 0)
            return {RasterResult::Code::Success, s.has_work, {}};
        const size_t rows = s.push.visible, instances = s.push.instances;
        const bool fits = grow(s, status);
        s.count_code = fits ? RasterResult::Code::CapacityOverflow : RasterResult::Code::InstanceOverflow;
        if (!fits)
            return failure(s, s.count_code, "Fast instance count exceeds signed indexing");
        return failure(s, s.count_code,
                       std::format("The frame needs {} splats and {} tile instances, the buffers hold {} and {}",
                                   word(status, fast_control::required), required_instances(status), rows, instances));
    }
} // namespace lfs::training::vulkan
