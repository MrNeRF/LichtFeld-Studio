/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lfs/training/ops/adam_vulkan.hpp"
#include "lfs/training/ops/fast_vulkan.hpp"
#include "lfs/training/ops/popspa_portable.hpp"
#include "lfs/training/vram_ledger.hpp"
#include "ray_depth.hpp"
#include "vulkan/fast_state.hpp"
#include "vulkan/lazy_adam.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>

namespace lfs::training::vulkan {
    namespace {
        using namespace gpu_ops;
        using core::Device;
        struct BackPush {
            FastPush forward;
            uint64_t image_gradient, alpha_gradient, depth_gradient, normal_gradient, screen_gradient, side_gradient;
            uint64_t densification, error, edge, scores;
            uint64_t mean_gradient, scale_gradient, rotation_gradient, opacity_gradient, dc_gradient, sh_gradient;
            uint32_t densify, stage, slots;
            float scale_weight, flatten_weight, opacity_weight;
            uint32_t scale_elements, opacity_elements;
            uint64_t rendered_count, erank_loss, dc_loss, sh_loss, scale_loss;
            uint32_t log_scale;
            float scale_normalizer, erank_weight, dc_weight, sh_weight;
            uint64_t impact_sum, impact_peak, grad_w2c, grad_position;
            uint32_t reg_rendered_only;
            uint64_t blend_peak;
        };
        static_assert(sizeof(BackPush) == 624);
        static_assert(offsetof(BackPush, impact_sum) == 576);
        static_assert(offsetof(BackPush, image_gradient) == 352);
        static_assert(offsetof(BackPush, densify) == 480);
        static_assert(offsetof(BackPush, scale_weight) == 492);
        static_assert(offsetof(BackPush, opacity_elements) == 508);
        // Parameters of fast_fused.slang and fast_rows.slang, which step every group while it computes its gradients.
        struct FusedPush {
            BackPush back;
            AdamGroup groups[6];
            float beta1, beta2, eps, mean_median;
            uint64_t mean_far;
            uint32_t mean_far_count, sh_stage;
            uint64_t channels;
            uint64_t ray_state;
            float ray_lr, ray_mean_lr, ray_far;
            float peak_scale;
            uint64_t refine_weight, info, coverage_views, fold_frozen, step_peak, peak, renders;
            uint64_t visibility, noise_frozen, seed;
            uint32_t fold_frozen_count, noise_frozen_count;
            float noise_weight, median_scale, max_logit;
            float log_elongation, log_thickness;
            uint32_t deleted_count, skip_count, flat_skip_count;
            uint64_t deleted, skip, flat_skip;
            uint64_t opacity_loss;
            uint64_t row_tags, sh_tags;
            uint32_t row_tag_count, row_step, sh_tag_count, sh_step;
            uint32_t lazy_slots, step_seed;
            uint32_t step_slots, padding;
        };
        static_assert(sizeof(FusedPush) == 1608);
        static_assert(offsetof(FusedPush, groups) == 624);
        static_assert(offsetof(FusedPush, ray_state) == 1384);
        static_assert(offsetof(FusedPush, fold_frozen_count) == 1488);
        static_assert(offsetof(FusedPush, row_tags) == 1560);
        // Rows the view did not use wait (kLazyRows, kLazySh of fast_fused.slang).
        constexpr uint32_t kLazyRows = 1u << 27, kLazySh = 1u << 28;
        enum FusedStage : uint32_t { kShStage = 0,
                                     kGeometryStage = 1,
                                     kFinishStage = 2 };
        uint32_t rows(In t) { return t.is_valid() ? uint32_t(t.numel()) : 0; }
        // What the trainer may only ask for when FastRasterOps says so.
        void check_supported(const BackwardAdam& adam) {
            LFS_ASSERT_MSG(!adam.sh_rest_band_weighted && !adam.value_only_geometry_grad && !adam.splat_zones.is_valid(),
                           "The Vulkan FastGS backward has no SH band weights, value-only gradients or splat zones");
            LFS_ASSERT_MSG(adam.opacity_entropy_weight == 0 && !adam.visibility_weight.is_valid() && adam.ray_depth_far_limit == 0,
                           "The Vulkan FastGS backward has no opacity entropy and a fixed far plane");
            const auto& c = adam.coherence;
            LFS_ASSERT_MSG(adam.sky.weight == 0 && c.weight == 0 && c.line_of_sight_weight == 0 && c.solid_weight == 0 && c.band_weight == 0,
                           "The Vulkan FastGS backward has no sky or depth coherence terms");
        }
        // Whether splats that the view did not use only have their moments decayed, which fast_rows.slang does apart from
        // the rest, as can_use_sparse of backward.cu.
        bool splits_rows(const BackPush& back, const BackwardAdam& adam) {
            const auto geometry = std::span(adam.groups).first(5);
            return back.reg_rendered_only && back.opacity_weight <= 0 && back.grad_w2c == 0 &&
                   geometry[static_cast<size_t>(AdamSlot::Scaling)].enabled &&
                   std::ranges::all_of(geometry, [](const auto& g) { return !g.enabled || g.joint_bits == 16; });
        }
        bool steps_colours(const BackwardAdam& adam, const uint32_t active_bases) {
            const auto& g = adam.groups[5];
            return g.enabled && g.joint_bits == 8 && active_bases > 1;
        }
        std::string_view fused_shader(const core::internal::VulkanContext& context) {
            return context.caps().shader_atomic_float ? "fast_fused_atomic" : "fast_fused";
        }
        std::string_view rows_shader(const core::internal::VulkanContext& context) {
            return context.caps().shader_atomic_float ? "fast_rows_atomic" : "fast_rows";
        }
        // Of the bits of the raster half, fast_fused.slang and fast_rows.slang know those up to 17 and the quadrants.
        constexpr uint32_t kSharedBits = 0x3fff0u | fast_quadrants;
        uint32_t colour_variant(const BackwardAdam& adam, const uint32_t count, const uint32_t variant) {
            return (variant & kSharedBits) | (lazy_tags(adam.lazy_sh_rest, count) != 0 ? kLazySh : 0u);
        }
        // The bits from 20 on are named in fast_rows.slang.
        uint32_t rows_variant(const BackPush& back, const BackwardAdam& adam, const uint32_t active_bases, const uint32_t variant) {
            const auto bit = [](const bool set, const uint32_t index) { return uint32_t(set) << index; };
            const bool losses = back.scale_loss != 0 || back.erank_loss != 0 || back.dc_loss != 0;
            return (variant & kSharedBits) | bit(rows(adam.ray_depth_state) != 0, 20) | bit(losses, 21) |
                   bit(back.erank_weight > 0, 23) | bit(adam.noise.enabled && rows(adam.noise.visibility) != 0, 24) |
                   bit(back.dc_weight > 0, 26) | bit(steps_colours(adam, active_bases) || active_bases <= 1, 27);
        }
        // Each of these pipelines takes a quarter of a second or more to compile. Early steps add colour bands one after
        // the other, and the loss values are read back only now and then, so those variants compile ahead of their step.
        void prepare_fused(FastState& s, const BackPush& back, const BackwardAdam& adam, const uint32_t variant) {
            const auto& p = s.push;
            const uint32_t current = rows_variant(back, adam, p.active_bases, variant);
            if (s.prepared == current)
                return;
            s.prepared = current;
            const auto context = core::internal::acquire_vulkan_context();
            const bool split = splits_rows(back, adam);
            for (const uint32_t bases : {1u, 4u, 9u, 16u}) {
                if (bases < p.active_bases || bases > p.rest + 1)
                    continue;
                const uint32_t next = (variant & ~(31u << 4)) | (bases << 4);
                if (steps_colours(adam, bases))
                    prepare(fused_shader(*context), colour_variant(adam, p.count, next) | kShStage);
                if (split)
                    for (const uint32_t toggled : {0u, 1u << 21})
                        for (const uint32_t half : {1u, 2u})
                            prepare(rows_shader(*context), (rows_variant(back, adam, bases, next) ^ toggled) | half);
            }
        }
        // `reads` and `writes` are what the raster half of the backward binds.
        void fused_stage(FastState& s, const BackPush& back, const BackwardAdam& adam, FusedStage stage,
                         std::vector<StorageRef> reads, std::vector<StorageRef> writes, uint32_t variant) {
            const auto& p = s.push;
            FusedPush f{};
            f.back = back;
            f.back.stage = stage;
            const auto read = [&](In t) -> uint64_t {
                if (!t.is_valid() || t.numel() == 0)
                    return 0;
                reads.push_back(ref(t));
                return address(t);
            };
            const auto write = [&](const Tensor& t) -> uint64_t {
                if (!t.is_valid() || t.numel() == 0)
                    return 0;
                reads.push_back(ref(t));
                writes.push_back(ref(t));
                return address(t);
            };
            constexpr std::array<int, 5> widths{3, 3, 4, 1, 3};
            for (size_t slot = 0; slot < adam.groups.size(); ++slot) {
                const auto& g = adam.groups[slot];
                auto& out = f.groups[slot];
                out.bits = uint32_t(g.joint_bits);
                // The limits on the shape read the frozen rows and moments of the scales whether or not they step.
                out.frozen = read(g.frozen_mask);
                out.frozen_count = rows(g.frozen_mask);
                if (slot == 1) {
                    out.parameter = write(s.inputs[1]);
                    out.packed = write(g.packed_moments);
                    out.bounds = write(g.joint_bounds);
                }
                // CUDA has no update for unsupported fused widths.
                const bool supported = slot == 5 ? g.joint_bits == 8 : g.joint_bits == 8 || g.joint_bits == 16;
                if (!g.enabled || !supported || (slot == 5 && p.active_bases <= 1))
                    continue;
                LFS_ASSERT_MSG(g.parameter.is_valid() && g.packed_moments.is_valid() && g.joint_bounds.is_valid(), "Enabled Fast Adam group is missing storage");
                if (slot < 5)
                    LFS_ASSERT_MSG(g.primitives == int(p.count) && g.attributes == widths[slot] && g.elements == int(p.count) * widths[slot], "Fast Adam row binding size mismatch");
                else
                    LFS_ASSERT_MSG(g.primitives == int(p.count) && (g.value_bits == 16) == (p.sh_format != 1) &&
                                       (p.sh_format != 3 || (g.value_bits == 16 && g.sh_value_bounds.is_valid())),
                                   "Fast SH Adam values do not have the storage the forward read");
                out.enabled = stage != kFinishStage;
                out.parameter = write(g.parameter);
                out.packed = write(g.packed_moments);
                out.bounds = write(g.joint_bounds);
                out.value_bounds = write(g.sh_value_bounds);
                out.crop = read(g.crop_damping_mask);
                out.crop_count = rows(g.crop_damping_mask);
                out.share = read(g.screen_share);
                out.share_count = rows(g.screen_share);
                out.attributes = uint32_t(g.attributes);
                out.value_bits = uint32_t(g.value_bits);
                out.value_cells = uint32_t(g.value_cells);
                out.step = g.step_size;
                out.bc2 = g.bc2_sqrt_rcp;
                out.frozen_scale = g.frozen_lr_scale;
                out.crop_scale = g.cropbox_lr_scale;
                out.share_limit = g.screen_share_limit;
                out.share_penalty = g.screen_share_penalty;
                out.hold = g.hold_invisible || (slot == 0 && adam.fold.hold_invisible_means);
            }
            f.beta1 = adam.beta1;
            f.beta2 = adam.beta2;
            f.eps = adam.eps;
            f.mean_median = adam.mean_step_median_extent;
            if (adam.per_splat_mean_step) {
                f.mean_far = read(adam.mean_step_far_mask);
                f.mean_far_count = rows(adam.mean_step_far_mask);
            }
            f.sh_stage = f.groups[5].enabled;
            f.step_seed = adam.step_seed;
            uint32_t lazy_rows = 0;
            if (stage != kFinishStage) {
                if ((f.sh_tag_count = f.sh_stage ? lazy_tags(adam.lazy_sh_rest, p.count) : 0) != 0) {
                    f.sh_tags = write(adam.lazy_sh_rest.last_step);
                    f.sh_step = adam.lazy_sh_rest.current_step;
                }
                if (stage == kGeometryStage && (f.row_tag_count = lazy_tags(adam.lazy_geometry, p.count)) != 0) {
                    for (const uint32_t slot : {0u, 2u, 4u})
                        if (f.groups[slot].enabled && (slot != 0 || adam.fold.hold_invisible_means)) {
                            LFS_ASSERT_MSG(f.groups[slot].bits == 16, "Lazy Fast Adam rows need 16-bit moments");
                            f.lazy_slots |= 1u << slot;
                        }
                    f.row_tags = write(adam.lazy_geometry.last_step);
                    f.row_step = adam.lazy_geometry.current_step;
                    lazy_rows = kLazyRows;
                }
            }
            // The lazy SH stage does not look at the rows whose colour the DC pull may act on.
            if (f.sh_stage && f.sh_tag_count == 0 && back.dc_weight > 0)
                f.channels = write(s.temporary(43, p.count, core::DataType::UInt8));
            if (stage != kShStage) {
                // Positions, scales and rotations are written through the forward's own bindings as well.
                for (const size_t i : {0, 1})
                    (void)write(s.inputs[i]);
                if (stage == kGeometryStage) {
                    f.ray_state = write(adam.ray_depth_state);
                    if (back.opacity_weight > 0 && back.opacity_elements > 0)
                        f.opacity_loss = write(adam.opacity_reg_loss);
                }
                f.ray_lr = adam.ray_depth_lr;
                f.ray_mean_lr = adam.ray_depth_mean_lr;
                f.ray_far = 1e10f;
                const auto& fold = adam.fold;
                if (fold.refine_weight.is_valid()) {
                    LFS_ASSERT_MSG(fold.densification_info.numel() >= size_t(p.count) * 4, "Fast MRNF fold needs four statistics per splat");
                    f.refine_weight = write(fold.refine_weight);
                    f.info = write(fold.densification_info);
                    f.coverage_views = write(fold.coverage_views);
                }
                if (fold.step_peak.is_valid()) {
                    f.step_peak = write(fold.step_peak);
                    f.peak = write(fold.peak);
                    f.renders = write(fold.renders);
                    LFS_ASSERT_MSG(f.peak != 0 && f.renders != 0, "Fast MRNF fold needs the window's peaks and render counts");
                }
                f.fold_frozen = read(fold.frozen);
                f.fold_frozen_count = rows(fold.frozen);
                f.peak_scale = fold.inverse_peak_scale;
                if (adam.noise.enabled) {
                    f.visibility = read(adam.noise.visibility);
                    f.noise_frozen = read(adam.noise.frozen);
                    f.noise_frozen_count = rows(adam.noise.frozen);
                    f.noise_weight = adam.noise.lr_mean_noise_weight;
                    f.median_scale = adam.noise.median_scale;
                    f.max_logit = adam.noise.max_logit;
                    f.seed = adam.noise.seed;
                    LFS_ASSERT_MSG(f.visibility != 0, "Fast MRNF noise needs the splats' visibility");
                }
                if (const auto& clamp = adam.clamp; clamp.enabled) {
                    if (std::isfinite(clamp.max_elongation) && clamp.max_elongation > 1.f)
                        f.log_elongation = std::log(clamp.max_elongation);
                    if (clamp.min_thickness > 0.f && clamp.min_thickness < 1.f)
                        f.log_thickness = std::log(clamp.min_thickness);
                    f.deleted = read(clamp.deleted);
                    f.deleted_count = rows(clamp.deleted);
                    f.skip = read(clamp.skip);
                    f.skip_count = rows(clamp.skip);
                    f.flat_skip = read(clamp.flat_skip);
                    f.flat_skip_count = rows(clamp.flat_skip);
                }
            }
            const auto context = core::internal::acquire_vulkan_context();
            const uint32_t blocks = std::min((p.count + 255) / 256, context->caps().max_workgroup_count[0]);
            if (stage == kGeometryStage && splits_rows(back, adam)) {
                for (uint32_t slot = 0; slot < 5; ++slot)
                    f.step_slots |= f.groups[slot].enabled << slot;
                const uint32_t rows = rows_variant(back, adam, p.active_bases, variant);
                for (const uint32_t half : {1u, 2u})
                    dispatch(rows_shader(*context), f, reads, writes, blocks, rows | half);
                return;
            }
            const uint32_t fused = stage == kShStage ? colour_variant(adam, p.count, variant) : (variant & kSharedBits) | lazy_rows;
            dispatch(fused_shader(*context), f, reads, writes, blocks, fused | stage);
        }
        // fast_walk.slang splits a tile between four workgroups, the walk of fast_backward.slang does not.
        uint32_t raster_groups(const FastState& s, const core::internal::VulkanContext& context) {
            return std::min(s.push.grid_width * s.push.grid_height * (s.quadrants ? 4u : 1u), context.caps().max_workgroup_count[0]);
        }
    } // namespace
    void fast_pop_scores(const FastSaved& saved, In bg_color, In bg_image, Out scores) {
        LFS_ASSERT_MSG(saved.backend != nullptr, "Fast POP scores require a created state");
        const auto& s = static_cast<const FastState&>(*saved.backend);
        LFS_ASSERT_MSG(s.live, "Fast POP scores require a live forward frame");
        if (s.push.instances == 0)
            return;
        const size_t pixels = size_t(s.push.width) * s.push.height;
        for (auto [tensor, size] : {std::pair{&bg_color, size_t(3)}, std::pair{&bg_image, pixels * 3}})
            LFS_ASSERT_MSG(!tensor->is_valid() || (tensor->dtype() == core::DataType::Float32 &&
                                                   tensor->is_contiguous() && tensor->numel() == size),
                           std::format("Fast POP background needs {} contiguous floats, got {}", size, tensor->numel()));
        Tensor scratch = Tensor::zeros({s.push.count}, Device::GPU);
        BackPush b{};
        b.forward = s.push;
        b.forward.background = address(bg_color);
        b.forward.background_image = address(bg_image);
        b.impact_sum = address(scratch);
        auto reads = fast_storage(s);
        for (const auto* t : {&bg_color, &bg_image})
            if (t->is_valid())
                reads.push_back(ref(*t));
        reads.push_back(ref(scratch));
        const auto context = core::internal::acquire_vulkan_context();
        const std::array writes{ref(scratch)};
        dispatch(context->caps().shader_atomic_float ? "fast_backward_atomic" : "fast_backward", b,
                 reads, writes, raster_groups(s, *context),
                 s.variant(0) | (1u << 23) | (1u << 24));
        accumulate_pop_view_scores(scores, scratch);
    }
    void fast_backward(FastSaved& saved, const RenderGradients& gradient, Out densification, In error,
                       In edge, Out scores, const BackwardAdam& adam, DensificationType type) {
        // Training setup rejects this before the first step (FastRasterOps::color_variance).
        if (adam.color_variance_weight != 0.f)
            throw std::invalid_argument("The Vulkan FastGS backward does not support the color variance loss");
        LFS_ASSERT_MSG(saved.backend != nullptr, "Fast backward requires a created state");
        auto& s = static_cast<FastState&>(*saved.backend);
        LFS_ASSERT_MSG(s.live, "Fast backward requires a live forward frame");
        auto& p = s.push;
        auto grad_w2c = adam.grad_w2c;
        auto grad_position = adam.grad_cam_position;
        if (grad_w2c.is_valid()) {
            LFS_ASSERT_MSG(grad_w2c.numel() == 16 && grad_position.numel() == 3, "Invalid camera gradient outputs");
            grad_w2c.zero_();
            grad_position.zero_();
        }
        if (p.count == 0)
            return;
        for (const Tensor* tensor : std::initializer_list<const Tensor*>{&gradient.image, &gradient.alpha, &gradient.depth, &gradient.normal, &error, &edge, &scores, &densification}) {
            if (tensor->is_valid() && tensor->numel()) {
                LFS_ASSERT_MSG(tensor->dtype() == core::DataType::Float32 && tensor->is_contiguous(), "Fast backward bindings must be contiguous float");
                (void)ref(*tensor);
            }
        }
        check_supported(adam);
        const size_t pixels = size_t(p.width) * p.height;
        for (const auto [tensor, expected] : {std::pair{&gradient.image, pixels * 3}, std::pair{&gradient.alpha, pixels}, std::pair{&gradient.depth, pixels}, std::pair{&gradient.normal, pixels * 3}, std::pair{&error, pixels}, std::pair{&edge, pixels}})
            LFS_ASSERT_MSG(!tensor->is_valid() || tensor->numel() == expected, "Fast image gradient shape mismatch");
        // As on CUDA and Metal, statistics that do not cover every splat (the
        // strategy stops refining) are not updated.
        const Tensor no_densification;
        const bool update_densification =
            densification.is_valid() && densification.ndim() == 2 && densification.shape()[1] >= size_t(p.count);
        const Tensor& stats = update_densification ? densification : no_densification;
        LFS_ASSERT_MSG(!scores.is_valid() || scores.numel() >= p.count, "Fast edge scores need one row");
        const bool impact = adam.impact_sum.is_valid() && adam.impact_peak.is_valid();
        LFS_ASSERT_MSG(!impact || (adam.impact_sum.dtype() == core::DataType::Float32 && adam.impact_peak.dtype() == core::DataType::Float32 &&
                                   adam.impact_sum.is_contiguous() && adam.impact_peak.is_contiguous() &&
                                   adam.impact_sum.numel() >= p.count && adam.impact_peak.numel() >= p.count),
                       std::format("Fast impact outputs need {} contiguous float values, got {} and {}", p.count,
                                   adam.impact_sum.numel(), adam.impact_peak.numel()));
        const bool peak = adam.blend_peak.is_valid();
        LFS_ASSERT_MSG(!peak || (adam.blend_peak.dtype() == core::DataType::Float32 &&
                                 adam.blend_peak.is_contiguous() && adam.blend_peak.numel() >= p.count),
                       "Fast blend peak requires one contiguous float per splat");
        // The fused pass spends each gradient in the group's Adam step at once. Only a caller that wants the
        // gradients themselves needs them stored: 248 bytes per splat at SH degree 3.
        const bool dense = !s.fused || std::ranges::any_of(adam.groups, [](const auto& g) { return g.gradient.is_valid(); });
        const bool folds = adam.fold.refine_weight.is_valid() || adam.fold.step_peak.is_valid();
        if (dense) {
            for (const auto& g : adam.groups)
                LFS_ASSERT_MSG(!g.hold_invisible, "Fast backward cannot hold rows while it stores gradients");
            // The separate optimizer steps know nothing of a frame that was cut off.
            if (p.deferred) {
                if (const auto result = fast_resolve_count(saved, true); result.code != RasterResult::Code::Success || !result.has_work)
                    return;
            }
        }
        s.mark(14);
        std::array<Tensor, 6> gradients;
        constexpr std::array<size_t, 5> widths{3, 3, 4, 1, 3};
        const uint32_t slots = (p.rest * 3 + 3) / 4;
        if (dense) {
            for (size_t i = 0; i < 5; ++i)
                gradients[i] = s.temporary(20 + i, size_t(p.count) * widths[i]).reshape(lfs::core::TensorShape{size_t(p.count), widths[i]});
            gradients[5] = s.temporary(25, size_t((p.count + 31) / 32) * 32 * slots * 4);
            // Projection writes live rows only; padded SH lanes must contribute zero to capture.
            if (adam.groups[5].gradient.is_valid())
                gradients[5].zero_();
        } else {
            for (size_t i = 20; i < 26; ++i)
                s.scratch[i] = Tensor{};
        }
        s.mark(15);
        s.mark(10);
        Tensor screen_gradient = s.temporary(26, size_t(p.visible) * 12, core::DataType::Float32, true, true);
        const auto bound = [](In t) { return t.is_valid() && t.numel() != 0; };
        Tensor side_gradient;
        if (bound(gradient.depth) || (p.render_normal && bound(gradient.normal)))
            side_gradient = s.temporary(42, size_t(p.visible) * 4, core::DataType::Float32, true, true);
        BackPush b{};
        b.forward = p;
        b.grad_w2c = address(grad_w2c);
        b.grad_position = address(grad_position);
        b.image_gradient = address(gradient.image);
        b.alpha_gradient = address(gradient.alpha);
        b.depth_gradient = address(gradient.depth);
        b.normal_gradient = address(gradient.normal);
        b.screen_gradient = address(screen_gradient);
        b.side_gradient = address(side_gradient);
        b.densification = address(stats);
        b.error = address(error);
        b.edge = address(edge);
        b.scores = address(scores);
        if (impact) {
            b.impact_sum = address(adam.impact_sum);
            b.impact_peak = address(adam.impact_peak);
        }
        b.blend_peak = address(adam.blend_peak);
        b.reg_rendered_only = adam.reg_rendered_only;
        // Match the blend dispatch contract: pixel errors request weighted
        // statistics even when the strategy supplies None (as IGS+ does).
        const auto blend_type = type == DensificationType::MRNF && b.densification != 0
                                    ? DensificationType::MRNF
                                : b.densification != 0 && b.error != 0 ? DensificationType::MCMC
                                                                       : DensificationType::None;
        b.densify = static_cast<uint32_t>(blend_type);
        // Without blend statistics, None counts visibility and screen gradients.
        const bool count_visible = b.densification != 0 && b.error == 0 && type == DensificationType::None;
        b.mean_gradient = address(gradients[0]);
        b.scale_gradient = address(gradients[1]);
        b.rotation_gradient = address(gradients[2]);
        b.opacity_gradient = address(gradients[3]);
        b.dc_gradient = address(gradients[4]);
        b.sh_gradient = address(gradients[5]);
        b.slots = slots;
        const auto& scale = adam.groups[static_cast<size_t>(AdamSlot::Scaling)];
        const auto& opacity = adam.groups[static_cast<size_t>(AdamSlot::Opacity)];
        // Losses still read disabled groups; only the optimizer dispatch below
        // gates parameter and moment updates, matching the CUDA descriptor.
        b.scale_weight = adam.scale_reg_weight;
        b.flatten_weight = adam.flatten_reg_weight;
        b.opacity_weight = adam.opacity_reg_weight;
        b.scale_elements = scale.elements;
        b.opacity_elements = opacity.elements;
        b.rendered_count = address(adam.rendered_count);
        b.erank_loss = address(adam.erank_reg_loss);
        b.dc_loss = address(adam.dc_reg_loss);
        b.sh_loss = address(adam.sh_rest_reg_loss);
        b.scale_loss = address(adam.scale_reg_loss);
        b.log_scale = adam.scale_reg_log;
        b.scale_normalizer = adam.scale_reg_normalizer;
        b.erank_weight = adam.erank_reg_weight;
        b.dc_weight = adam.dc_reg_weight;
        b.sh_weight = (adam.groups[5].enabled || adam.groups[5].gradient.is_valid()) ? adam.sh_rest_reg_weight : 0.f;
        auto reads = fast_storage(s);
        for (const Tensor* t : {&gradient.image, &gradient.alpha, &gradient.depth, &gradient.normal, &error, &edge})
            if (t->is_valid() && t->numel())
                reads.push_back(ref(*t));
        std::vector<StorageRef> writes;
        for (auto& t : gradients)
            if (t.numel())
                writes.push_back(ref(t));
        for (const Tensor* t : std::initializer_list<const Tensor*>{&screen_gradient, &side_gradient, &stats, &scores, &grad_w2c, &grad_position,
                                                                    impact ? &adam.impact_sum : &no_densification,
                                                                    impact ? &adam.impact_peak : &no_densification, &adam.blend_peak})
            if (t->is_valid() && t->numel()) {
                reads.push_back(ref(*t));
                writes.push_back(ref(*t));
            }
        const auto context = core::internal::acquire_vulkan_context();
        for (const Tensor* t : std::initializer_list<const Tensor*>{&adam.rendered_count, &adam.erank_reg_loss, &adam.dc_reg_loss,
                                                                    &adam.sh_rest_reg_loss, &adam.scale_reg_loss}) {
            if (t->is_valid() && t->numel()) {
                reads.push_back(ref(*t));
                writes.push_back(ref(*t));
            }
        }
        const std::string_view shader = context->caps().shader_atomic_float ? "fast_backward_atomic" : "fast_backward";
        const uint32_t variant = s.variant(0) |
                                 (uint32_t(b.depth_gradient != 0) << 18) | (uint32_t(b.normal_gradient != 0) << 19) |
                                 (uint32_t(b.densify != 0 && b.densification != 0) << 20) | (uint32_t(b.scores != 0) << 21) |
                                 (uint32_t(count_visible) << 22) | (uint32_t(impact) << 23) | (uint32_t(peak) << 26);
        if (!dense)
            prepare_fused(s, b, adam, variant);
        b.stage = 0;
        dispatch(shader, b, reads, writes, raster_groups(s, *context), variant & ~fast_colour_bits);
        s.mark(11);
        s.mark(12);
        const auto fused = [&](FusedStage stage) {
            fused_stage(s, b, adam, stage, reads, writes, variant);
        };
        const auto report_rows = [&] {
            if (!adam.on_visible_rows)
                return;
            // The callback takes the rows as a tensor, so the host has to know how many there are.
            const auto result = fast_resolve_count(saved, true);
            if (result.code == RasterResult::Code::Success && result.has_work)
                adam.on_visible_rows(s.work_to_original.slice(0, 0, s.visible_rows), folds || adam.noise.enabled);
        };
        if (!dense) {
            if (steps_colours(adam, p.active_bases))
                fused(kShStage);
            fused(kGeometryStage);
            report_rows();
            s.mark(13);
            return;
        }
        b.stage = 1;
        dispatch(shader, b, reads, writes, std::min((p.count + 127) / 128, context->caps().max_workgroup_count[0]), variant | b.stage);
        // Read every old-state gradient and regularizer before any optimizer write.
        if (adam.opacity_reg_loss.is_valid() && b.opacity_weight > 0 && b.opacity_elements > 0)
            adam.opacity_reg_loss.add_(s.inputs[3].sigmoid().sum().unsqueeze(0) * (b.opacity_weight / float(b.opacity_elements)));
        RayDepthStep ray;
        if (adam.ray_depth_state.is_valid()) {
            const auto& means = adam.groups[0];
            ray = {.state = adam.ray_depth_state, .means = s.inputs[0], .scales = s.inputs[1], .rotations = s.inputs[2], .gradient = gradients[0], .camera = s.inputs[8], .proposals = Tensor::empty({size_t(p.count)}, Device::GPU), .frozen = means.frozen_mask, .crop = means.crop_damping_mask, .far_mask = adam.per_splat_mean_step ? adam.mean_step_far_mask : Tensor{}, .lr = adam.ray_depth_lr, .mean_lr = adam.ray_depth_mean_lr, .far_limit = 1e10f, .frozen_scale = means.frozen_lr_scale, .crop_scale = means.cropbox_lr_scale, .median_extent = adam.mean_step_median_extent};
            ray_depth_propose(ray);
        }
        const AdamHyper hyper{adam.beta1, adam.beta2, adam.eps};
        // The dense steps below move every row, so rows that wait catch up first. A group whose gradient is only
        // captured keeps waiting.
        LazyRows lazy_rows = adam.groups[2].gradient.is_valid() || adam.groups[4].gradient.is_valid() ? LazyRows{} : adam.lazy_geometry;
        LazyRows lazy_sh = adam.groups[5].gradient.is_valid() ? LazyRows{} : adam.lazy_sh_rest;
        const auto last_step = [&](const LazyRows& lazy) { return lazy_tags(lazy, p.count) != 0 ? lazy.current_step - 1 : 0; };
        settle_lazy(adam, s.sh, last_step(lazy_rows), last_step(lazy_sh));
        for (size_t slot = 0; slot < adam.groups.size(); ++slot) {
            const auto& g = adam.groups[slot];
            if (g.gradient.is_valid()) {
                LFS_ASSERT_MSG(g.gradient.dtype() == core::DataType::Float32 && g.gradient.is_contiguous() &&
                                   g.gradient.numel() == gradients[slot].numel(),
                               std::format("Fast capture slot {} needs {} contiguous floats, got {}", slot,
                                           gradients[slot].numel(), g.gradient.numel()));
                auto target = g.gradient.reshape(core::TensorShape{gradients[slot].numel()});
                target.add_(gradients[slot].reshape(core::TensorShape{gradients[slot].numel()}));
                continue;
            }
            if (!g.enabled)
                continue;
            LFS_ASSERT_MSG(g.parameter.is_valid() && g.packed_moments.is_valid() && g.joint_bounds.is_valid(), "Enabled Fast Adam group is missing storage");
            // CUDA has no update for unsupported fused widths.
            if (slot == 5 ? g.joint_bits != 8 : (g.joint_bits != 8 && g.joint_bits != 16))
                continue;
            const AdamMasks masks{g.frozen_mask, g.crop_damping_mask, g.screen_share,
                                  s.inputs[1], adam.mean_step_far_mask};
            const AdamModifiers modifiers{g.frozen_lr_scale, g.cropbox_lr_scale,
                                          g.screen_share_limit, g.screen_share_penalty, adam.mean_step_median_extent};
            if (slot == 5) {
                if (p.active_bases > 1)
                    vulkan_fused_adam_sh(g.parameter, g.packed_moments, g.joint_bounds, g.sh_value_bounds,
                                         gradients[slot], masks, hyper, modifiers, {g.primitives, int(slots), int(p.active_bases), g.value_bits, g.value_cells, g.step_size, g.bc2_sqrt_rcp});
            } else {
                LFS_ASSERT_MSG(g.primitives == int(p.count) && g.attributes == int(widths[slot]) && g.elements == int(p.count * widths[slot]), "Fast Adam row binding size mismatch");
                const JointStep step{g.parameter, g.packed_moments, g.joint_bounds, gradients[slot], g.primitives, g.attributes, g.joint_bits,
                                     g.step_size, 1.f, g.bc2_sqrt_rcp, g.screen_share.is_valid(),
                                     slot == 0 && adam.per_splat_mean_step};
                vulkan_fused_adam_rows(step, masks, hyper, modifiers);
            }
        }
        tag_lazy(lazy_rows, lazy_sh);
        if (ray.state.is_valid())
            ray_depth_commit(ray);
        if (folds || adam.noise.enabled || adam.clamp.enabled)
            fused(kFinishStage);
        report_rows();
        s.mark(13);
    }
} // namespace lfs::training::vulkan
namespace lfs::training {
    namespace {
        using namespace gpu_ops;
        State create() { return std::make_unique<vulkan::FastState>(); }
        void release(FastSaved& saved) noexcept {
            if (saved.backend) {
                auto& state = static_cast<vulkan::FastState&>(*saved.backend);
                const bool indirect = state.indirect;
                const bool quadrants = state.quadrants;
                const bool submit_before_status = state.submit_before_status;
                const bool fused = state.fused;
                const size_t visible_capacity = state.visible_capacity, forced_instances = state.forced_instances;
                const size_t grown_instances = state.grown_instances;
                auto* timer = state.timer;
                auto scratch = std::move(state.scratch);
                auto readback = std::move(state.scalar_readback);
                state = vulkan::FastState{};
                state.timer = timer;
                state.indirect = indirect;
                state.quadrants = quadrants;
                state.submit_before_status = submit_before_status;
                state.fused = fused;
                state.visible_capacity = visible_capacity;
                state.forced_instances = forced_instances;
                state.grown_instances = grown_instances;
                state.scratch = std::move(scratch);
                state.scalar_readback = std::move(readback);
            }
        }
        void warmup() {
            // Prewarm a visible frame on the caller's tensor execution target.
            FastSaved saved{.backend = create()};
            auto means = Tensor::from_vector(std::vector<float>{0.f, 0.f, 2.f}, {1, 3}, core::Device::GPU);
            auto scales = Tensor::full({1, 3}, -2.f, core::Device::GPU);
            auto rotations = Tensor::from_vector(std::vector<float>{1.f, 0.f, 0.f, 0.f}, {1, 4}, core::Device::GPU);
            auto opacities = Tensor::zeros({1}, core::Device::GPU);
            auto dc = Tensor::zeros({1, 3}, core::Device::GPU);
            auto view = Tensor::eye(4, core::Device::GPU);
            auto camera = Tensor::zeros({3}, core::Device::GPU);
            Tensor absent, image, alpha, depth, normal, share;
            (void)vulkan::fast_forward(saved, {means, scales, rotations, opacities, dc, absent, absent}, view, camera, absent, absent,
                                       {.full_image = {16, 16}, .intrinsics = {16, 16, 8, 8}}, {image, alpha, depth, normal}, share);
            auto gradient = Tensor::zeros({3, 16, 16}, core::Device::GPU);
            const BackwardAdamParam disabled{absent, absent, absent, absent, absent, absent, absent};
            const BackwardAdam adam{.groups = {disabled, disabled, disabled, disabled, disabled, disabled},
                                    .scale_reg_loss = absent,
                                    .opacity_reg_loss = absent};
            vulkan::fast_backward(saved, {gradient, absent, absent, absent}, absent, absent, absent, absent, adam, DensificationType::None);
        }
        void record_vram(const FastSaved& saved, In image, In alpha, bool backward, size_t) {
            if (!saved.backend)
                return;
            const auto& s = static_cast<const vulkan::FastState&>(*saved.backend);
            constexpr std::string_view scope = "rasterizer.fast";
            record_vram_tensor(scope, "forward.projected", s.projected);
            record_vram_tensor(scope, "forward.tile_ranges", s.ranges);
            record_vram_tensor(scope, "forward.transmittance", s.transmittance);
            record_vram_tensor(scope, "forward.last_contributor", s.last);
            record_vram_tensor(scope, "forward.indices_a", s.values_a);
            record_vram_tensor(scope, "forward.indices_b", s.values_b);
            record_vram_tensor(scope, "forward.visible_words", s.visible_words);
            record_vram_tensor(scope, "forward.offsets", s.offsets);
            record_vram_tensor(scope, "forward.work_to_original", s.work_to_original);
            record_vram_tensor(scope, "forward.counts", s.counts);
            record_vram_tensor(scope, "forward.keys_a", s.keys_a);
            record_vram_tensor(scope, "forward.keys_b", s.keys_b);
            record_vram_tensor(scope, "forward.depth_keys_a", s.depth_keys_a);
            record_vram_tensor(scope, "forward.depth_keys_b", s.depth_keys_b);
            record_vram_tensor(scope, "forward.depth_values_a", s.depth_values_a);
            record_vram_tensor(scope, "forward.depth_values_b", s.depth_values_b);
            record_vram_tensor(scope, "forward.ordered_counts", s.ordered_counts);
            record_vram_tensor(scope, "forward.contributors", s.contributors);
            record_vram_tensor(scope, "forward.tile_order", s.tile_order);
            record_vram_tensor(scope, "output.depth", s.depth);
            record_vram_tensor(scope, "output.normal", s.normal);
            record_vram_tensor(scope, "backward.screen_gradient", backward ? s.scratch[26] : Tensor{});
            record_vram_tensor(scope, "backward.side_gradient", backward ? s.scratch[42] : Tensor{});
            size_t stored = 0;
            for (size_t slot = 20; slot < 26; ++slot)
                stored += s.scratch[slot].is_valid() ? s.scratch[slot].bytes() : 0;
            record_vram_current(scope, "backward.parameter_gradients", stored, true);
            record_vram_tensor(scope, "output.image", image);
            record_vram_tensor(scope, "output.alpha", alpha);
        }
        void release_caches(FastSaved& saved) noexcept {
            if (!saved.backend)
                return;
            auto& s = static_cast<vulkan::FastState&>(*saved.backend);
            if (!s.live) {
                auto* timer = s.timer;
                s = vulkan::FastState{};
                s.timer = timer;
            }
        }
        // Buffers without readers after the forward. Values, ranges, counts and contributors still describe the order
        // used in backward.
        std::vector<Tensor> idle_buffers(const vulkan::FastState& s) {
            std::vector<Tensor> idle;
            for (const auto* t : {&s.keys_a, &s.keys_b, &s.depth_keys_a, &s.depth_keys_b, &s.depth_values_a, &s.depth_values_b,
                                  &s.ordered_counts, &s.offsets})
                if (t->is_valid() && t->numel() != 0)
                    idle.push_back(*t);
            // The smallest that fits is lent first.
            std::ranges::sort(idle, {}, [](const Tensor& t) { return t.bytes(); });
            return idle;
        }
        StepScratchAllocator begin_loss_phase(FastSaved& saved) {
            return [buffers = idle_buffers(static_cast<vulkan::FastState&>(*saved.backend))](size_t bytes) mutable {
                for (auto& buffer : buffers) {
                    if (buffer.is_valid() && buffer.bytes() >= bytes)
                        return StepScratch{.storage = std::exchange(buffer, Tensor{})};
                }
                return StepScratch{.storage = Tensor::empty({bytes}, core::Device::GPU, core::DataType::UInt8)};
            };
        }
        size_t loss_phase_available_bytes(const FastSaved& saved) {
            if (!saved.backend || !static_cast<const vulkan::FastState&>(*saved.backend).live)
                return 0;
            const auto idle = idle_buffers(static_cast<const vulkan::FastState&>(*saved.backend));
            return idle.empty() ? 0 : idle.back().bytes();
        }
        void settle_lazy(const BackwardAdam& adam, const ShParams& sh) {
            vulkan::settle_lazy(adam, sh, adam.lazy_geometry.current_step, adam.lazy_sh_rest.current_step);
        }
        void set_deferred_count(FastSaved& saved, bool enabled) {
            static_cast<vulkan::FastState&>(*saved.backend).defer_count = enabled;
        }
        void set_instance_capacity(FastSaved& saved, uint32_t capacity) {
            auto& s = static_cast<vulkan::FastState&>(*saved.backend);
            LFS_ASSERT_MSG(!s.count_pending, "Cannot force the Fast capacity while a count is pending");
            s.forced_instances = capacity;
        }
        const FastRasterOps ops{.create = create, .camera_gradient = true, .forward = vulkan::fast_forward, .backward = vulkan::fast_backward, .release = release, .warmup = warmup, .record_vram = record_vram, .release_caches = release_caches, .set_deferred_count = set_deferred_count, .resolve_deferred_count = vulkan::fast_resolve_count, .set_instance_capacity_for_testing = set_instance_capacity, .pop_scores = vulkan::fast_pop_scores, .begin_loss_phase = begin_loss_phase, .radial_sort = true, .lazy_adam = true, .fused_mrnf = true, .shape_clamp = true, .visible_rows = true, .settle_lazy = settle_lazy, .loss_phase_available_bytes = loss_phase_available_bytes};
    } // namespace
    void vulkan_fast_set_timer(gpu_ops::FastSaved& saved, core::GpuElapsed* timer) {
        LFS_ASSERT_MSG(saved.backend != nullptr, "Fast timing requires a created state");
        static_cast<vulkan::FastState&>(*saved.backend).timer = timer;
    }
    const gpu_ops::FastRasterOps& vulkan_fast_ops() { return ops; }
} // namespace lfs::training
