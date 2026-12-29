/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/splat_shape.hpp"

#include "core/assert.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/ops/extensions.hpp"
#include "lfs/training/ops/registry.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "strategies/strategy_utils.hpp"

#include <array>
#include <limits>

namespace lfs::training {
    namespace {
        using core::DataType;
        using core::Device;
        using core::Tensor;

        [[nodiscard]] bool is_row_mask(const Tensor& mask) {
            return mask.is_valid() && mask.numel() > 0 && mask.device() == Device::GPU &&
                   mask.dtype() == DataType::Bool && mask.is_contiguous();
        }

        [[nodiscard]] Tensor frozen_rows(const core::SplatData& model) {
            const auto mask = make_frozen_mask(model, static_cast<size_t>(model.size()), Device::GPU);
            return is_row_mask(mask) ? mask : Tensor{};
        }

        [[nodiscard]] Tensor deleted_rows(const core::SplatData& model) {
            if (!model.has_deleted_mask())
                return {};
            const auto& deleted = model.deleted();
            if (!deleted.is_valid() || deleted.numel() == 0 || deleted.dtype() != DataType::Bool)
                return {};
            return is_row_mask(deleted) ? deleted : deleted.gpu().contiguous();
        }

        // Rows outside the crop box when their learning rate is zero.
        [[nodiscard]] Tensor crop_frozen_rows(const AdamOptimizer& optimizer) {
            return optimizer.cropbox_lr_scale() == 0.0f && is_row_mask(optimizer.crop_damping_mask())
                       ? optimizer.crop_damping_mask()
                       : Tensor{};
        }

        // The limits of the arguments and the rows of the flat class; disabled when nothing remains to enforce.
        [[nodiscard]] gpu_ops::ShapeClamp shape_limits(
            const core::SplatData& model, const float max_elongation_ratio, const float min_thickness_ratio,
            const Tensor* const flat_class_mask, const bool require_flat_mask) {
            gpu_ops::ShapeClamp clamp;
            const auto n = static_cast<size_t>(model.size());
            const auto& scaling = model.scaling_raw();
            if (n == 0 || !scaling.is_valid() || scaling.ndim() != 2 || scaling.size(0) != n || scaling.size(1) != 3)
                return clamp;
            if (std::isfinite(max_elongation_ratio) && max_elongation_ratio > 1.0f)
                clamp.max_elongation = max_elongation_ratio;
            if (std::isfinite(min_thickness_ratio) && min_thickness_ratio > 0.0f && min_thickness_ratio < 1.0f)
                clamp.min_thickness = min_thickness_ratio;
            if (clamp.min_thickness > 0.0f) {
                if (flat_class_mask != nullptr && is_row_mask(*flat_class_mask) && flat_class_mask->numel() == n)
                    clamp.flat_skip = *flat_class_mask;
                else if (require_flat_mask)
                    clamp.min_thickness = 0.0f;
            }
            clamp.enabled = clamp.max_elongation > 0.0f || clamp.min_thickness > 0.0f;
            return clamp;
        }

        // The first moments of one group, in the layouts SplatShapeOps and LidarOps read.
        [[nodiscard]] gpu_ops::LidarMoments joint_moments(const AdamParamState& state, const size_t rows) {
            constexpr auto kBlock = static_cast<size_t>(joint_adam::kBlockSize);
            if (!state.is_joint() || state.joint_bits != 16 || state.size < rows || !state.exp_avg.is_valid() ||
                !state.joint_bounds.is_valid() || state.exp_avg.device() != Device::GPU ||
                state.joint_bounds.device() != Device::GPU || state.exp_avg.dtype() != DataType::UInt8 ||
                state.joint_bounds.dtype() != DataType::Float32 || !state.exp_avg.is_contiguous() ||
                !state.joint_bounds.is_contiguous() || state.joint_bounds.ndim() != 2 ||
                state.joint_bounds.size(0) < (rows + kBlock - 1) / kBlock || state.joint_bounds.size(1) != 4)
                return {};
            return {.packed = state.exp_avg, .bounds = state.joint_bounds, .bits = state.joint_bits};
        }

        [[nodiscard]] gpu_ops::LidarMoments scaling_moments(AdamOptimizer* const optimizer, const size_t rows) {
            if (optimizer == nullptr || optimizer->moments_on_host())
                return {};
            const auto* const state = optimizer->get_state_mutable(ParamType::Scaling);
            if (state == nullptr || state->size != rows)
                return {};
            if (!state->is_joint() && state->exp_avg.is_valid() && state->exp_avg.device() == Device::GPU &&
                state->exp_avg.is_contiguous() && state->exp_avg.dtype() == DataType::Float32 &&
                state->exp_avg.numel() == rows * 3)
                return {.packed = state->exp_avg, .bounds = {}, .bits = 32};
            return joint_moments(*state, rows);
        }

        // SplatShapeOps on Tensor operations.

        // Bool [n, 1]; a short mask leaves the rows past its end unmarked.
        [[nodiscard]] Tensor row_flags(const Tensor& mask, const size_t rows) {
            const auto marked = std::min(mask.numel(), rows);
            auto flags = mask.flatten().slice(0, 0, marked);
            if (marked < rows)
                flags = Tensor::cat({flags, Tensor::zeros_bool({rows - marked}, Device::GPU)}, 0);
            return flags.reshape({static_cast<int>(rows), 1});
        }

        void leave_out(Tensor& rows, const Tensor& mask) {
            if (mask.is_valid() && mask.numel() > 0)
                rows = rows.logical_and(row_flags(mask, rows.size(0)).logical_not());
        }

        struct Axes {
            std::array<Tensor, 3> value;             // Float32 [n, 1]
            std::array<Tensor, 3> longest, shortest; // Bool [n, 1], the first of equal ones
            Tensor high, middle, low;                // Float32 [n, 1]
            Tensor finite;                           // Bool [n, 1]

            explicit Axes(const Tensor& log_scales) {
                for (int axis = 0; axis < 3; ++axis)
                    value[axis] = log_scales.slice(1, axis, axis + 1).contiguous();
                const auto& [x, y, z] = value;
                finite = x.isfinite().logical_and(y.isfinite()).logical_and(z.isfinite());
                longest[0] = (x >= y).logical_and(x >= z);
                longest[1] = (y > x).logical_and(y >= z);
                longest[2] = (z > x).logical_and(z > y);
                shortest[0] = (x <= y).logical_and(x <= z);
                shortest[1] = (y < x).logical_and(y <= z);
                shortest[2] = (z < x).logical_and(z < y);
                high = x.maximum(y).maximum(z);
                low = x.minimum(y).minimum(z);
                middle = x.minimum(y).maximum(x.maximum(y).minimum(z));
            }
        };

        void flatten_fallback(Tensor& log_scales, const Tensor& frozen, const Tensor& only, const float max_flatness,
                              const float min_log_scale) {
            const Axes axes(log_scales);
            const auto cap = (axes.middle + std::log(max_flatness)).clamp_min(min_log_scale);
            auto rows = axes.finite.logical_and(axes.low > cap);
            leave_out(rows, frozen);
            if (only.is_valid())
                rows = rows.logical_and(row_flags(only, rows.size(0)));
            std::vector<Tensor> limited(3);
            for (int axis = 0; axis < 3; ++axis)
                limited[axis] = Tensor::where(rows.logical_and(axes.shortest[axis]), cap, axes.value[axis]);
            log_scales.copy_from(Tensor::cat(limited, 1));
        }

        void clamp_fallback(Tensor& log_scales, const Tensor& frozen, const gpu_ops::ShapeClamp& clamp,
                            const gpu_ops::LidarMoments& moments) {
            const Axes axes(log_scales);
            auto live = axes.finite;
            for (const auto* mask : {&frozen, &clamp.deleted, &clamp.skip})
                leave_out(live, *mask);
            Tensor cap, floor, too_long, too_thin;
            if (clamp.max_elongation > 1.0f) {
                cap = axes.middle + std::log(clamp.max_elongation);
                too_long = live.logical_and(axes.high > cap);
            }
            if (clamp.min_thickness > 0.0f) {
                floor = axes.middle + std::log(clamp.min_thickness);
                too_thin = live.logical_and(axes.low < floor);
                leave_out(too_thin, clamp.flat_skip);
            }
            // Packed moments keep their value; the next pass takes back what they add.
            const bool drop_moments = moments.packed.is_valid() && moments.bits == 32;
            const auto first = drop_moments ? moments.packed.reshape({static_cast<int>(log_scales.size(0)), 3}) : Tensor{};
            std::vector<Tensor> limited(3), kept(3);
            for (int axis = 0; axis < 3; ++axis) {
                limited[axis] = axes.value[axis];
                if (drop_moments)
                    kept[axis] = first.slice(1, axis, axis + 1).contiguous();
                if (cap.is_valid()) {
                    const auto rows = too_long.logical_and(axes.longest[axis]);
                    limited[axis] = Tensor::where(rows, cap, limited[axis]);
                    if (drop_moments)
                        kept[axis] = Tensor::where(rows, kept[axis].clamp_min(0.0f), kept[axis]);
                }
                if (floor.is_valid()) {
                    const auto rows = too_thin.logical_and(axes.shortest[axis]);
                    limited[axis] = Tensor::where(rows, floor, limited[axis]);
                    if (drop_moments)
                        kept[axis] = Tensor::where(rows, kept[axis].clamp_max(0.0f), kept[axis]);
                }
            }
            log_scales.copy_from(Tensor::cat(limited, 1));
            if (drop_moments) {
                auto target = moments.packed;
                target.copy_from(Tensor::cat(kept, 1).reshape(moments.packed.shape()));
            }
        }

        void sanitize_rotations_fallback(Tensor& rotations, const Tensor& frozen, const Tensor& deleted) {
            auto live = Tensor::ones_bool({rotations.size(0), 1}, Device::GPU);
            leave_out(live, frozen);
            leave_out(live, deleted);
            const auto finite = rotations.isfinite().logical_not().to(DataType::Float32).sum(1, true) < 0.5f;
            const auto largest = rotations.abs().max(1, true);
            const auto broken = finite.logical_not().logical_or(largest <= 1e-6f).logical_and(live);
            const auto off_scale = (largest > 4.0f).logical_or(largest < 0.25f).logical_and(live);
            const auto scaled = rotations / largest.clamp_min(1e-6f);
            const auto unit = scaled / scaled.square().sum(1, true).clamp_min(1e-12f).sqrt();
            const auto identity = Tensor::cat({Tensor::ones({rotations.size(0), 1}, Device::GPU),
                                               Tensor::zeros({rotations.size(0), 3}, Device::GPU)},
                                              1);
            rotations.copy_from(Tensor::where(broken, identity, Tensor::where(off_scale, unit, rotations)));
        }

        // The kernels of the backend, with the operations above in place of those it lacks.
        gpu_ops::SplatShapeOps splat_shape_ops() {
            static const gpu_ops::SplatShapeOps fallback{
                .flatten = flatten_fallback,
                .clamp = clamp_fallback,
                .sanitize_rotations = sanitize_rotations_fallback,
            };
            const auto* const native = training_op_extensions(core::default_gpu_backend()).splat_shape;
            auto ops = native != nullptr ? *native : fallback;
            if (ops.flatten == nullptr)
                ops.flatten = fallback.flatten;
            if (ops.clamp == nullptr)
                ops.clamp = fallback.clamp;
            if (ops.sanitize_rotations == nullptr)
                ops.sanitize_rotations = fallback.sanitize_rotations;
            return ops;
        }
    } // namespace

    void enforce_model_flatness(core::SplatData& model, const float max_flatness_ratio,
                                const Tensor* const flat_class_mask, const bool require_mask) {
        if (!(max_flatness_ratio > 0.0f && max_flatness_ratio < 1.0f) || model.size() == 0)
            return;
        Tensor only;
        if (flat_class_mask != nullptr && is_row_mask(*flat_class_mask) &&
            flat_class_mask->numel() == static_cast<size_t>(model.size()))
            only = *flat_class_mask;
        else if (require_mask)
            return; // Without the mask needles, bars and other solid details would be flattened too.
        // Splats thinner than 1.5 mm stay as they are, so that spokes, railings and carvings below 1.8 cm keep
        // their thickness while walls and floors still get the full ratio.
        constexpr float kMinPlanarLogThickness = -6.5022902f; // log(0.0015)
        splat_shape_ops().flatten(model.scaling_raw(), frozen_rows(model), only, max_flatness_ratio,
                                  kMinPlanarLogThickness);
    }

    void enforce_model_elongation(core::SplatData& model, AdamOptimizer* const optimizer,
                                  const float max_elongation_ratio, const float min_thickness_ratio,
                                  const Tensor* const flat_class_mask, const bool require_flat_mask) {
        auto clamp = shape_limits(model, max_elongation_ratio, min_thickness_ratio, flat_class_mask, require_flat_mask);
        if (!clamp.enabled)
            return;
        clamp.deleted = deleted_rows(model);
        if (optimizer != nullptr)
            clamp.skip = crop_frozen_rows(*optimizer);
        splat_shape_ops().clamp(model.scaling_raw(), frozen_rows(model), clamp,
                                scaling_moments(optimizer, static_cast<size_t>(model.size())));
    }

    gpu_ops::ShapeClamp prepare_fused_elongation_clamp(
        const core::SplatData& model, const AdamOptimizer& optimizer, const float max_elongation_ratio,
        const float min_thickness_ratio, const Tensor* const flat_class_mask, const bool require_flat_mask) {
        auto clamp = shape_limits(model, max_elongation_ratio, min_thickness_ratio, flat_class_mask, require_flat_mask);
        if (!clamp.enabled || !training_ops(core::default_gpu_backend()).fast->shape_clamp)
            return {};
        // The fused update clears outward moments only in the packed layout.
        if (!optimizer.moments_on_host())
            if (const auto* const state = optimizer.get_state(ParamType::Scaling);
                state != nullptr && state->size == static_cast<size_t>(model.size()) && !state->is_joint())
                return {};
        clamp.deleted = deleted_rows(model);
        clamp.skip = crop_frozen_rows(optimizer);
        return clamp;
    }

    void sanitize_model_live_rotations(core::SplatData& model) {
        if (model.size() == 0)
            return;
        splat_shape_ops().sanitize_rotations(model.rotation_raw(), frozen_rows(model), deleted_rows(model));
    }

    void bind_lidar_moments(AdamOptimizer& optimizer, const std::size_t rows, gpu_ops::LidarShell& shell) {
        if (rows == 0 || optimizer.moments_on_host())
            return;
        const auto bind = [&](const ParamType type, gpu_ops::LidarMoments& moments) {
            if (const auto* const state = optimizer.get_state_mutable(type))
                moments = joint_moments(*state, rows);
        };
        bind(ParamType::Means, shell.means);
        bind(ParamType::Scaling, shell.scaling);
        bind(ParamType::Rotation, shell.rotation);
        bind(ParamType::Opacity, shell.opacity);
    }

} // namespace lfs::training
