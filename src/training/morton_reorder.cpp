/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/morton_reorder.hpp"

#include "core/assert.hpp"
#include "core/gpu_device_runtime.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/sh_layout.hpp"
#include "core/sh_value_quant.hpp"
#include "core/tensor_execution.hpp"
#include "lfs/training/idle_arena_scratch.hpp"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/live_model_mutation_guard.hpp"
#include "lfs/training/ops/extensions.hpp"
#include "lfs/training/ops/registry.hpp"
#include "optimizer/adam_optimizer.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>

namespace lfs::training::morton {
    namespace {
        using core::BoundaryMode;
        using core::DataType;
        using core::Tensor;
        using core::TensorExecutionTarget;

        // Morton runs between training frames, so its SH destinations borrow the
        // idle rasterizer arena: whole when they fit, otherwise in groups sized to
        // what is committed. The borrow ends after the reorder's device barrier.
        constexpr std::size_t MIN_MORTON_ARENA_BYTES = 16ull << 20;

        // The start of the scratch as `count` elements of `dtype`.
        [[nodiscard]] Tensor scratch_elements(const IdleArenaScratch& scratch, const std::size_t count, const DataType dtype) {
            const std::size_t size = core::dtype_size(dtype);
            const Tensor bytes = scratch.view(count * size);
            return size == 1 ? bytes.view_as(dtype) : bytes.reshape(core::TensorShape({count, size})).view_as(dtype);
        }

        // The start of the scratch viewed with the shape and type of `like`. A permute through it ends on the scratch
        // queue before the next one reuses it.
        [[nodiscard]] Tensor staging_like(const IdleArenaScratch& scratch, const Tensor& like) {
            LFS_ASSERT_MSG(like.is_contiguous() && scratch.capacity() >= like.bytes(),
                           "Morton reorder scratch does not cover a row tensor");
            return scratch_elements(scratch, like.numel(), like.dtype()).reshape(like.shape());
        }

        // Gathers `live` along `dim` into the scratch on the scratch queue, then
        // copies it back on the tensor's queue. The scratch queue waits for that
        // copy, so the next gather cannot overwrite the borrow while it is read.
        void permute_through_scratch(Tensor& live, const int dim, const Tensor& perm,
                                     const IdleArenaScratch& scratch, const TensorExecutionTarget stream) {
            Tensor staged = staging_like(scratch, live);
            live.index_select_into(staged, dim, perm, BoundaryMode::Assert);
            live.copy_from(staged);
            stream.wait_for(live.execution_target());
        }

        // Gathers the first perm.numel() rows into the scratch and copies them
        // back in place, keeping any tail. In place also keeps the exportable
        // allocator's fixed per-name region views pointing at the rows.
        void permute_rows_in_place(Tensor& tensor, const Tensor& perm, const IdleArenaScratch& scratch,
                                   const TensorExecutionTarget stream) {
            const std::size_t n = perm.numel();
            if (!tensor.is_valid() || tensor.numel() == 0 || n == 0 || tensor.ndim() == 0 ||
                tensor.size(0) < n) {
                return;
            }
            Tensor live = tensor.size(0) == n ? tensor : tensor.slice(0, 0, n);
            permute_through_scratch(live, 0, perm, scratch, stream);
        }

        void permute_shN_impl(core::SplatData& splat, const Tensor& perm, const TensorExecutionTarget stream,
                              const IdleArenaScratch& scratch) {
            auto& shN = splat.shN();
            const auto rest = static_cast<std::uint32_t>(splat.max_sh_coeffs_rest());
            const std::size_t n = static_cast<std::size_t>(splat.size());
            if (!shN.is_valid() || shN.numel() == 0 || rest == 0 || n == 0 ||
                !perm.is_valid() || perm.numel() != n) {
                return;
            }
            LiveModelMutationGuard mutation_guard("permute_shN");
            if (splat.shN_value_quantized() && shN.dtype() == lfs::core::DataType::Float16) {
                training_morton_ops().permute_sh_q16(splat, perm, stream, scratch);
                return;
            }
            training_morton_ops().permute_sh_fp32(splat, perm, stream, scratch);
        }
    } // namespace

    void permute_shN(core::SplatData& splat, const lfs::core::Tensor& perm, TensorExecutionTarget stream) {
        if (stream.is_default_queue()) {
            stream = TensorExecutionTarget::current();
        }
        permute_shN_impl(splat, perm, stream, IdleArenaScratch(0, 0, stream));
    }

    namespace {

        void permute_optimizer(AdamOptimizer& optimizer, const Tensor& perm, const Tensor& perm32,
                               const TensorExecutionTarget stream, const IdleArenaScratch& scratch,
                               const gpu_ops::MortonOps& morton_ops) {
            const std::size_t n = perm.numel();
            if (n == 0) {
                return;
            }

            if (optimizer.frozen_mask().is_valid() && optimizer.frozen_mask().numel() >= n) {
                Tensor frozen = optimizer.frozen_mask();
                permute_rows_in_place(frozen, perm32, scratch, stream);
                optimizer.set_frozen_mask(std::move(frozen));
            }
            if (optimizer.crop_damping_mask().is_valid() &&
                optimizer.crop_damping_mask().numel() >= n) {
                Tensor crop = optimizer.crop_damping_mask();
                permute_rows_in_place(crop, perm32, scratch, stream);
                optimizer.set_crop_damping_mask(std::move(crop));
            }

            for (const auto type : AdamOptimizer::all_param_types()) {
                if (type == ParamType::ShN) {
                    continue;
                }
                auto* state = optimizer.get_state_mutable(type);
                if (state == nullptr) {
                    continue;
                }
                if (state->grad.is_valid() && state->grad.numel() > 0 &&
                    state->grad.ndim() > 0 && state->grad.size(0) == n) {
                    permute_rows_in_place(state->grad, perm32, scratch, stream);
                }
                if (!state->is_joint() || !state->exp_avg.is_valid() ||
                    !state->joint_bounds.is_valid()) {
                    continue;
                }
                stream.wait_for(state->exp_avg.execution_target());
                stream.wait_for(state->joint_bounds.execution_target());
                stream.wait_for(perm.execution_target());

                const int bpc = joint_adam::bytes_per_cell(state->joint_bits);
                if (bpc <= 0 || state->exp_avg.ndim() != 2) {
                    continue;
                }
                const int n_attr = static_cast<int>(state->exp_avg.size(1)) / bpc;
                if (n_attr <= 0 || state->exp_avg.size(0) != n) {
                    continue;
                }
                Tensor dest_packed = staging_like(scratch, state->exp_avg);
                dest_packed.zero_();
                const std::size_t nb = joint_adam::n_bounds_for_prims(n);
                Tensor dest_bounds = scratch.take_bounds({nb, std::size_t{4}});
                dest_bounds.zero_();
                morton_ops.permute_joint(state->exp_avg, state->joint_bounds, perm, dest_packed, dest_bounds,
                                         {gpu_ops::JointLayout::Rows, static_cast<int>(n), n_attr, state->joint_bits});
                state->exp_avg.copy_from(dest_packed);
                state->joint_bounds.copy_from(dest_bounds);
                // The next use of the scratch waits for this copy-back.
                stream.wait_for(state->exp_avg.execution_target());
            }
        }

        void permute_optimizer_shN(
            AdamOptimizer& optimizer,
            const core::SplatData& splat,
            const Tensor& perm,
            const TensorExecutionTarget stream,
            const IdleArenaScratch& scratch,
            const gpu_ops::MortonOps& morton_ops) {
            auto* state = optimizer.get_state_mutable(ParamType::ShN);
            if (state == nullptr || !state->is_joint() || !state->exp_avg.is_valid() ||
                !state->joint_bounds.is_valid()) {
                return;
            }
            const auto rest = static_cast<std::uint32_t>(splat.max_sh_coeffs_rest());
            const int slots = static_cast<int>(core::sh_float4_slots_for_rest(rest));
            const std::size_t n = perm.numel();
            if (slots <= 0 || n == 0) {
                return;
            }
            if (state->grad.is_valid() && state->grad.dtype() == DataType::Float32 &&
                state->grad.numel() > 0) {
                const std::size_t logical = core::sh_swizzled_float_count(n, rest);
                LFS_ASSERT_MSG(scratch.capacity() >= logical * sizeof(float),
                               "Morton reorder scratch does not cover SH gradients");
                Tensor gathered = scratch_elements(scratch, logical, DataType::Float32);
                gathered.zero_();
                stream.wait_for(state->grad.execution_target());
                morton_ops.gather_gradient(state->grad, perm, gathered, rest, stream);
                state->grad.flatten().slice(0, 0, logical).copy_from(gathered);
                stream.wait_for(state->grad.execution_target());
            }

            stream.wait_for(state->exp_avg.execution_target());
            stream.wait_for(state->joint_bounds.execution_target());
            const std::size_t packed_bytes = state->exp_avg.bytes();
            const std::size_t nb = joint_adam::n_bounds_for_prims(n);
            Tensor dest_bounds = scratch.take_bounds({nb, std::size_t{4}});
            dest_bounds.zero_();
            const gpu_ops::JointCodecParams codec{gpu_ops::JointLayout::SwizzledSH, static_cast<int>(n), slots,
                                                  state->joint_bits};
            if (scratch.capacity() >= packed_bytes) {
                Tensor dest_packed = staging_like(scratch, state->exp_avg);
                dest_packed.zero_();
                morton_ops.permute_joint(state->exp_avg, state->joint_bounds, perm, dest_packed, dest_bounds, codec);
                state->exp_avg.copy_from(dest_packed);
            } else {
                Tensor groups = scratch.view(scratch.capacity());
                morton_ops.permute_joint_grouped(state->exp_avg, state->joint_bounds, perm, dest_bounds, groups, codec);
                if (state->exp_avg.execution_target() != stream) {
                    state->exp_avg.execution_target().wait_for(stream);
                }
            }
            state->joint_bounds.copy_from(dest_bounds);
        }
    } // namespace

    namespace {
        [[nodiscard]] std::size_t morton_scratch_bytes(const core::SplatData& splat,
                                                       const AdamOptimizer* optimizer) {
            const auto n = static_cast<std::size_t>(splat.size());
            const auto rest = static_cast<std::uint32_t>(splat.max_sh_coeffs_rest());
            std::size_t bytes = 0;
            if (rest > 0 && splat.shN().is_valid()) {
                bytes = splat.shN_value_quantized()
                            ? core::sh_value_quant::sh_value_u16_count(n, rest) * sizeof(std::uint16_t)
                            : core::sh_swizzled_float_count(n, rest) * sizeof(float);
            }
            if (optimizer != nullptr) {
                const auto* state = optimizer->get_state(ParamType::ShN);
                if (state != nullptr && state->is_joint() && state->exp_avg.is_valid()) {
                    bytes = std::max(bytes, state->exp_avg.bytes());
                }
            }
            return bytes;
        }

        // Device memory the permutation sorts in when it is handed the scratch.
        [[nodiscard]] std::size_t permutation_scratch_bytes(const std::size_t rows) {
            const auto* const sort = training_op_extensions(core::default_gpu_backend()).morton_sort;
            return sort ? sort->scratch_bytes(rows) : 0;
        }

        // Minimum scratch that guarantees zero private allocations during the
        // permutation phase. Quantized SH values and joint SH moments stream in
        // cell/slot groups when the borrowed idle arena is smaller than a full
        // copy, so they only require one group unit instead of the full SH size.
        [[nodiscard]] std::size_t morton_required_scratch_bytes(const core::SplatData& splat,
                                                                const AdamOptimizer* optimizer,
                                                                const std::size_t row_bytes) {
            const auto n = static_cast<std::size_t>(splat.size());
            const auto rest = static_cast<std::uint32_t>(splat.max_sh_coeffs_rest());
            constexpr std::size_t R = core::kShReorderSize;
            std::size_t bytes = std::max(row_bytes, permutation_scratch_bytes(n));
            if (rest > 0 && splat.shN().is_valid() && splat.shN().numel() > 0) {
                if (splat.shN_value_quantized() && splat.shN().dtype() == DataType::Float16) {
                    const std::size_t tiles = core::sh_swizzled_padded_n(n) / R;
                    bytes = std::max(bytes, tiles * R * sizeof(std::uint16_t));
                } else {
                    bytes = std::max(bytes, core::sh_swizzled_float_count(n, rest) * sizeof(float));
                }
            }
            if (optimizer != nullptr && rest > 0) {
                const auto* state = optimizer->get_state(ParamType::ShN);
                if (state != nullptr && state->is_joint() && state->exp_avg.is_valid() &&
                    state->joint_bounds.is_valid()) {
                    if (state->grad.is_valid() && state->grad.dtype() == DataType::Float32 &&
                        state->grad.numel() > 0) {
                        bytes = std::max(bytes, core::sh_swizzled_float_count(n, rest) * sizeof(float));
                    }
                    if (core::sh_float4_slots_for_rest(rest) > 0) {
                        const std::size_t tiles = (n + R - 1) / R;
                        const std::size_t slot_bytes =
                            tiles * R * 4 *
                            static_cast<std::size_t>(joint_adam::bytes_per_cell(state->joint_bits));
                        bytes = std::max(bytes, slot_bytes);
                    }
                }
            }
            return bytes;
        }

        // Applies `visit(tensor, through_borrow)` to every row tensor the
        // reorder copies whole, mirroring the permute calls below.
        template <typename Visit>
        void for_each_permuted_rows(const core::SplatData& splat, const AdamOptimizer* optimizer, Visit&& visit) {
            for (const Tensor* param : {&splat.means(), &splat.sh0(), &splat.scaling_raw(),
                                        &splat.rotation_raw(), &splat.opacity_raw()}) {
                visit(*param, true);
            }
            if (splat.has_linear_opacity() &&
                splat.opacity_linear_raw().device() == splat.means().device() &&
                splat.opacity_linear_raw().is_contiguous()) {
                visit(splat.opacity_linear_raw(), false);
            }
            visit(splat._densification_info, false);
            visit(splat._max_screen_share, false);
            if (splat.has_deleted_mask()) {
                visit(splat.deleted(), false);
            }
            if (optimizer == nullptr) {
                return;
            }
            visit(optimizer->frozen_mask(), false);
            visit(optimizer->crop_damping_mask(), false);
            for (const auto type : AdamOptimizer::all_param_types()) {
                const auto* state = optimizer->get_state(type);
                if (state == nullptr) {
                    continue;
                }
                visit(state->grad, false);
                if (type != ParamType::ShN && state->is_joint()) {
                    visit(state->exp_avg, true);
                }
            }
        }

        // Scratch every row copy fits in, or nullopt when a row tensor cannot
        // be permuted in place through it.
        [[nodiscard]] std::optional<std::size_t> row_scratch_bytes(const core::SplatData& splat,
                                                                   const AdamOptimizer* optimizer,
                                                                   const RowSource& extra_rows) {
            std::size_t bytes = 0;
            bool in_place = true;
            const auto measure = [&](const Tensor& rows) {
                if (rows.is_valid() && rows.numel() > 0) {
                    in_place = in_place && rows.is_contiguous();
                    bytes = std::max(bytes, rows.bytes());
                }
            };
            for_each_permuted_rows(splat, optimizer, [&](const Tensor& rows, bool) { measure(rows); });
            if (extra_rows) {
                extra_rows([&](Tensor& rows) { measure(rows); });
            }
            if (!in_place) {
                return std::nullopt;
            }
            return bytes;
        }

        // Dim 0 is the primitive axis unless the tensor is [C, N] with C != N
        // (densification_info). Tensors longer than N on dim 0 keep their tail.
        void permute_row_tensor(Tensor& tensor, const Tensor& perm32, const IdleArenaScratch& scratch,
                                const TensorExecutionTarget stream) {
            const std::size_t n = perm32.numel();
            if (!tensor.is_valid() || tensor.numel() == 0 || n == 0) {
                return;
            }
            if (tensor.ndim() == 2 && tensor.size(1) == n && tensor.size(0) != n) {
                permute_through_scratch(tensor, 1, perm32, scratch, stream);
                return;
            }
            permute_rows_in_place(tensor, perm32, scratch, stream);
        }
    } // namespace

    ReorderResult apply_morton_reorder(
        core::SplatData& splat,
        AdamOptimizer* optimizer,
        TensorExecutionTarget stream,
        const RowSource& extra_rows) {
        ReorderResult result;
        if (splat.has_frozen_ranges()) {
            LOG_DEBUG("Skipping Morton reorder: {} frozen-range span(s) are active",
                      splat.frozen_ranges().size());
            return result;
        }
        const auto n = static_cast<std::size_t>(splat.size());
        if (n == 0 || !splat.means().is_valid()) {
            return result;
        }

        const auto backend = core::default_gpu_backend();
        const auto* morton_ops = training_ops(backend).morton;
        if (morton_ops == nullptr) [[unlikely]] {
            throw std::runtime_error(unavailable_training_family(backend, Family::Morton)
                                         .value_or("Morton training ops are unavailable"));
        }
        LiveModelMutationGuard mutation_guard("morton_reorder");
        if (stream.is_default_queue()) {
            stream = TensorExecutionTarget::current();
        }
        const TensorExecutionTarget::Scope stream_guard(stream);
        if (splat.means().execution_target() != stream) {
            splat.means().set_stream(stream);
        }

        const auto row_bytes = row_scratch_bytes(splat, optimizer, extra_rows);
        if (!row_bytes) {
            LOG_DEBUG("Skipping Morton reorder: a row tensor is not contiguous");
            return result;
        }
        // Sort buffers and row copies live in the idle rasterizer arena when
        // it is committed, so the reorder fits beside a model at the VRAM limit.
        // Borrow up to the single-pass SH size when the arena is already large
        // enough, but only require the grouped-SH minimum before falling back
        // to a private pool allocation.
        const std::size_t required_scratch_bytes =
            morton_required_scratch_bytes(splat, optimizer, *row_bytes);
        const std::size_t wanted_scratch_bytes =
            std::max(morton_scratch_bytes(splat, optimizer), required_scratch_bytes);
        IdleArenaScratch scratch(wanted_scratch_bytes,
                                 std::min(required_scratch_bytes, MIN_MORTON_ARENA_BYTES), stream);

        // Everything the reorder needs is taken before the first row moves: one
        // that ran out of VRAM halfway would leave the model and its optimizer
        // state in different orders. It only improves memory locality, so it is
        // skipped instead.
        Tensor perm32;
        try {
            const auto* const sort = training_op_extensions(backend).morton_sort;
            result.permutation = sort && scratch.capacity() >= sort->scratch_bytes(n)
                                     ? sort->permutation(splat.means(), scratch.view(scratch.capacity()))
                                     : morton_ops->permutation(splat.means());
            if (!result.permutation.is_valid() || result.permutation.numel() != n) {
                LOG_ERROR("Morton reorder failed to produce a permutation of length {}", n);
                result.permutation = {};
                return result;
            }
            perm32 = result.permutation.to(DataType::Int32);
            const std::size_t blocks = std::max(core::sh_value_quant::n_bounds_for_prims(n),
                                                joint_adam::n_bounds_for_prims(n));
            scratch.reserve_bounds(blocks * 4 * (AdamOptimizer::all_param_types().size() + 1));
            // A device barrier, not a queue one: the last step's fused Adam reads
            // the screen-share rows through a raw pointer on its own queue.
            core::gpu_device_barrier(stream.backend());
            if (!scratch.cover(required_scratch_bytes)) {
                LOG_INFO("Skipping Morton reorder at {} Gaussians: its {} MiB scratch does not fit in VRAM",
                         n, required_scratch_bytes >> 20);
                result.permutation = {};
                return result;
            }
        } catch (const core::MemoryAllocationError& e) {
            LOG_INFO("Skipping Morton reorder at {} Gaussians: {}", n, e.what());
            result.permutation = {};
            return result;
        }

        permute_rows_in_place(splat.means(), perm32, scratch, stream);
        permute_rows_in_place(splat.sh0(), perm32, scratch, stream);
        permute_rows_in_place(splat.scaling_raw(), perm32, scratch, stream);
        permute_rows_in_place(splat.rotation_raw(), perm32, scratch, stream);
        permute_rows_in_place(splat.opacity_raw_unchecked(), perm32, scratch, stream);
        if (splat.has_linear_opacity()) {
            if (splat.opacity_linear_raw().device() == perm32.device() &&
                splat.opacity_linear_raw().is_contiguous()) {
                permute_rows_in_place(splat.opacity_linear_raw(), perm32, scratch, stream);
            } else {
                const Tensor perm_dev = perm32.to(splat.opacity_linear_raw().device());
                splat.set_opacity_linear(
                    splat.opacity_linear_raw().index_select(0, perm_dev).contiguous());
            }
        }
        permute_shN_impl(splat, result.permutation, stream, scratch);

        if (splat._densification_info.is_valid() && splat._densification_info.numel() > 0) {
            permute_row_tensor(splat._densification_info, perm32, scratch, stream);
        }
        if (splat._max_screen_share.is_valid() && splat._max_screen_share.numel() > 0) {
            permute_row_tensor(splat._max_screen_share, perm32, scratch, stream);
            if (optimizer != nullptr) {
                optimizer->refresh_screen_share_buffer();
            }
        }
        if (splat.has_deleted_mask()) {
            permute_row_tensor(splat.deleted(), perm32, scratch, stream);
            splat.notify_deleted_mask_changed();
        }

        if (optimizer != nullptr) {
            permute_optimizer(*optimizer, result.permutation, perm32, stream, scratch, *morton_ops);
            permute_optimizer_shN(*optimizer, splat, result.permutation, stream, scratch, *morton_ops);
            auto& lazy_step = optimizer->lazy_last_step_mutable();
            if (lazy_step.is_valid() && lazy_step.ndim() == 2 && lazy_step.size(0) == n) {
                permute_row_tensor(lazy_step, perm32, scratch, stream);
            }
            auto& geom_step = optimizer->geom_last_step_mutable();
            if (geom_step.is_valid() && geom_step.ndim() == 2 && geom_step.size(0) == n) {
                permute_row_tensor(geom_step, perm32, scratch, stream);
            }
        }
        if (extra_rows) {
            extra_rows([&](Tensor& rows) { permute_row_tensor(rows, perm32, scratch, stream); });
        }

        splat.note_param_layout_changed();
        core::gpu_device_barrier(stream.backend());
        // Morton's temporary permutation buffers normally return to the memory
        // pool immediately. Keep the VRAM hygiene trim when that leaves a
        // substantial reserved/unused tail, but avoid paying a device-wide
        // sync for small tails on every reorder.
        constexpr std::size_t MORTON_TRIM_UNUSED_THRESHOLD = 64ULL << 20;
        lfs::core::Tensor::trim_memory_pool_if_reserved_unused_exceeds(
            MORTON_TRIM_UNUSED_THRESHOLD);
        result.applied = true;
        return result;
    }

} // namespace lfs::training::morton
