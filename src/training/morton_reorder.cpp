/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/morton_reorder.hpp"

#include "core/assert.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/sh_value_quant.hpp"
#include "core/sh_value_quant_kernels.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "kernels/morton_reorder_kernels.hpp"
#include "lfs/training/idle_arena_scratch.hpp"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/live_model_mutation_guard.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "optimizer/adam_optimizer.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>

namespace lfs::training::morton {
    namespace {
        using core::BoundaryMode;
        using core::DataType;
        using core::Device;
        using core::Tensor;
        using core::TensorShape;

        // Morton runs between training frames, so its SH destinations borrow the
        // idle rasterizer arena: whole when they fit, otherwise in groups sized to
        // what is committed. The borrow ends after the reorder's device barrier.
        constexpr std::size_t MIN_MORTON_ARENA_BYTES = 16ull << 20;

        // Buffer for a grouped permutation whose unit is one cell (or slot)
        // across every tile: the arena block when it holds at least one unit,
        // otherwise a private allocation bounded by GROUP_BUDGET_BYTES.
        struct GroupScratch {
            void* ptr = nullptr;
            std::size_t bytes = 0;
            Tensor owner;
        };

        [[nodiscard]] GroupScratch group_scratch(const IdleArenaScratch& scratch,
                                                 const std::size_t unit_bytes,
                                                 const std::size_t units,
                                                 cudaStream_t stream) {
            constexpr std::size_t GROUP_BUDGET_BYTES = 64ull << 20;
            if (scratch.capacity() >= unit_bytes) {
                return {scratch.data(), scratch.capacity(), {}};
            }
            const std::size_t budget_units = std::max<std::size_t>(1, GROUP_BUDGET_BYTES / unit_bytes);
            const std::size_t bytes = std::min(units, budget_units) * unit_bytes;
            Tensor owner = Tensor::empty_exact({bytes}, DataType::UInt8);
            owner.set_stream(stream);
            return {owner.data_ptr(), bytes, std::move(owner)};
        }

        void copy_back(Tensor& live, const void* source, const std::size_t bytes, cudaStream_t stream) {
            LFS_CUDA_CHECK(cudaMemcpyAsync(live.data_ptr(), source, bytes, cudaMemcpyDeviceToDevice, stream));
            if (live.stream() != stream) {
                lfs::core::waitForCUDAStream(live.stream(), stream);
            }
        }

        // The start of the borrow viewed with `like`'s shape and dtype, or an
        // empty tensor when the borrow is smaller. A permute through it ends
        // on the scratch stream before the next one reuses the borrow.
        [[nodiscard]] Tensor borrowed_like(const IdleArenaScratch& scratch, const Tensor& like,
                                           cudaStream_t stream) {
            if (!like.is_contiguous() || scratch.data() == nullptr || scratch.capacity() < like.bytes()) {
                return {};
            }
            return Tensor(scratch.data(), like.shape(), like.device(), like.dtype(), stream);
        }

        // Bump allocator over block-bound buffers taken before the reorder
        // starts, so re-encoding needs no VRAM once rows move. Each buffer
        // starts on a float4 boundary: the q16 SH bounds are two floats per
        // block, and an odd block count would misalign the Adam bounds after them.
        class BoundsScratch {
        public:
            BoundsScratch() = default;
            explicit BoundsScratch(Tensor storage) : storage_(std::move(storage)) {}

            [[nodiscard]] Tensor take(TensorShape shape, cudaStream_t stream) {
                constexpr std::size_t FLOAT4 = 4;
                used_ = (used_ + FLOAT4 - 1) / FLOAT4 * FLOAT4;
                const std::size_t floats = shape.elements();
                if (!storage_.is_valid() || used_ + floats > storage_.numel()) {
                    Tensor own = Tensor::empty_exact(std::move(shape), DataType::Float32);
                    own.set_stream(stream);
                    return own;
                }
                Tensor view(storage_.ptr<float>() + used_, std::move(shape), Device::CUDA, DataType::Float32, stream);
                used_ += floats;
                return view;
            }

        private:
            Tensor storage_;
            std::size_t used_ = 0;
        };

        // Gathers `live` along `dim` into the scratch on the scratch stream, then
        // copies it back on the tensor's stream. The scratch stream waits for that
        // copy, so the next gather cannot overwrite the borrow while it is read.
        void permute_through_scratch(Tensor& live, const int dim, const Tensor& perm,
                                     const IdleArenaScratch& scratch, cudaStream_t stream) {
            Tensor staged = borrowed_like(scratch, live, stream);
            LFS_ASSERT_MSG(staged.is_valid(), "Morton reorder scratch does not cover a row tensor");
            live.index_select_into(staged, dim, perm, BoundaryMode::Assert);
            live.copy_from(staged);
            lfs::core::waitForCUDAStream(stream, live.stream());
        }

        // Gathers the first perm.numel() rows into the scratch and copies them
        // back in place, keeping any tail. In place also keeps the exportable
        // allocator's fixed per-name region views pointing at the rows.
        void permute_rows_in_place(Tensor& tensor, const Tensor& perm, const IdleArenaScratch& scratch,
                                   cudaStream_t stream) {
            const std::size_t n = perm.numel();
            if (!tensor.is_valid() || tensor.numel() == 0 || n == 0 || tensor.ndim() == 0 ||
                tensor.size(0) < n) {
                return;
            }
            Tensor live = tensor.size(0) == n ? tensor : tensor.slice(0, 0, n);
            permute_through_scratch(live, 0, perm, scratch, stream);
        }

        void permute_shN_q16(core::SplatData& splat, const Tensor& perm, cudaStream_t stream,
                             const IdleArenaScratch& scratch, BoundsScratch& bounds_scratch) {
            auto& live = splat.shN();
            auto& bounds = splat.shN_value_bounds();
            const auto rest = static_cast<std::uint32_t>(splat.max_sh_coeffs_rest());
            const std::size_t n = static_cast<std::size_t>(splat.size());
            const std::size_t n_cells = core::sh_value_quant::sh_value_u16_count(n, rest);
            const std::size_t n_bound_floats = core::sh_value_quant::n_bounds_for_prims(n) * 2;
            if (live.numel() < n_cells) {
                throw std::runtime_error("Morton reorder: q16 shN storage smaller than its logical size");
            }
            if (!bounds.is_valid() || bounds.numel() < n_bound_floats) {
                throw std::runtime_error(
                    "Morton reorder: shN_value_bounds short/missing — refusing silent SH wipe");
            }

            if (live.stream() != stream) {
                live.set_stream(stream);
            }
            if (bounds.stream() != stream) {
                bounds.set_stream(stream);
            }
            lfs::core::waitForCUDAStream(stream, live.stream());
            lfs::core::waitForCUDAStream(stream, bounds.stream());
            lfs::core::waitForCUDAStream(stream, perm.stream());

            const auto* src_u16 = reinterpret_cast<const std::uint16_t*>(
                lfs::core::resolve_exportable_device_ptr(live));
            const auto* src_bounds = static_cast<const float*>(
                lfs::core::resolve_exportable_device_ptr(bounds));
            const auto* perm_ptr = perm.ptr<std::int64_t>();

            Tensor dest_bounds = bounds_scratch.take({n_bound_floats}, stream);
            dest_bounds.zero_();
            auto* dest_mm = static_cast<float*>(
                lfs::core::resolve_exportable_device_ptr(dest_bounds));
            auto* live_codes = reinterpret_cast<std::uint16_t*>(
                lfs::core::resolve_exportable_device_ptr(live));

            if (auto* dest_codes = static_cast<std::uint16_t*>(scratch.zeroed(n_cells * sizeof(std::uint16_t)))) {
                core::sh_value_quant::encode_shN_u16_gathered(
                    src_u16, src_bounds, perm_ptr, dest_codes, dest_mm, n, n, rest, stream);
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    live_codes, dest_codes, n_cells * sizeof(std::uint16_t), cudaMemcpyDeviceToDevice, stream));
            } else {
                constexpr std::size_t R = core::kShReorderSize;
                const std::uint32_t cells_per_prim = core::sh_value_quant::n_value_cells_per_prim(rest);
                const std::size_t tiles = core::sh_swizzled_padded_n(n) / R;
                const std::size_t cell_bytes = tiles * R * sizeof(std::uint16_t);
                const auto group = group_scratch(scratch, cell_bytes, cells_per_prim, stream);
                const auto cells_per_group = static_cast<std::uint32_t>(
                    std::min<std::size_t>(group.bytes / cell_bytes, cells_per_prim));
                core::sh_value_quant::gathered_shN_u16_block_bounds(
                    src_u16, src_bounds, perm_ptr, dest_mm, n, n, rest, stream);
                for (std::uint32_t first = 0; first < cells_per_prim; first += cells_per_group) {
                    const std::uint32_t last = std::min(first + cells_per_group, cells_per_prim);
                    const std::size_t width = static_cast<std::size_t>(last - first) * R * sizeof(std::uint16_t);
                    LFS_CUDA_CHECK(cudaMemsetAsync(group.ptr, 0, width * tiles, stream));
                    core::sh_value_quant::encode_shN_u16_gathered_cells(
                        src_u16, src_bounds, perm_ptr, dest_mm, static_cast<std::uint16_t*>(group.ptr),
                        n, n, rest, first, last, stream);
                    LFS_CUDA_CHECK(cudaMemcpy2DAsync(
                        live_codes + static_cast<std::size_t>(first) * R,
                        static_cast<std::size_t>(cells_per_prim) * R * sizeof(std::uint16_t),
                        group.ptr, width, width, tiles, cudaMemcpyDeviceToDevice, stream));
                }
            }
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                lfs::core::resolve_exportable_device_ptr(bounds),
                dest_mm,
                n_bound_floats * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream));
            LFS_CUDA_CHECK_MSG(
                cudaStreamSynchronize(stream), "q16 morton permute copy-back");
        }

        void permute_shN_fp32(core::SplatData& splat, const Tensor& perm, cudaStream_t stream,
                              const IdleArenaScratch& scratch) {
            const bool expanded = sh_value::ensure_shN_fp32_for_mutation(splat);
            auto& live = splat.shN();
            const auto rest = static_cast<std::uint32_t>(splat.max_sh_coeffs_rest());
            const std::size_t n = static_cast<std::size_t>(splat.size());
            if (!live.is_valid() || live.dtype() != DataType::Float32) {
                if (expanded) {
                    (void)sh_value::commit_shN_after_mutation(splat);
                }
                return;
            }

            const std::size_t logical = core::sh_swizzled_float_count(n, rest);
            if (live.numel() < logical) {
                throw std::runtime_error("Morton reorder: shN storage smaller than its logical size");
            }
            if (live.stream() != stream) {
                live.set_stream(stream);
            }
            Tensor fallback;
            auto* gathered = static_cast<float*>(scratch.zeroed(logical * sizeof(float)));
            if (gathered == nullptr) {
                fallback = Tensor::zeros_direct(
                    TensorShape({logical}), logical, Device::CUDA, DataType::Float32);
                fallback.set_stream(stream);
                gathered = fallback.ptr<float>();
            }
            core::shN_swizzled_gather_self_i64(
                live.ptr<float>(),
                gathered,
                perm.ptr<std::int64_t>(),
                n,
                0,
                rest,
                stream);
            if (!fallback.is_valid()) {
                copy_back(live, gathered, logical * sizeof(float), stream);
            } else if (live.numel() == logical) {
                live.copy_from(fallback);
            } else {
                live.slice(0, 0, logical).copy_from(fallback);
            }
            if (expanded) {
                (void)sh_value::commit_shN_after_mutation(splat);
            }
        }

        void permute_shN_impl(core::SplatData& splat, const Tensor& perm, cudaStream_t stream,
                              const IdleArenaScratch& scratch, BoundsScratch& bounds_scratch) {
            auto& shN = splat.shN();
            const auto rest = static_cast<std::uint32_t>(splat.max_sh_coeffs_rest());
            const std::size_t n = static_cast<std::size_t>(splat.size());
            if (!shN.is_valid() || shN.numel() == 0 || rest == 0 || n == 0 ||
                !perm.is_valid() || perm.numel() != n) {
                return;
            }
            LiveModelMutationGuard mutation_guard("permute_shN");
            if (splat.shN_value_quantized() && shN.dtype() == lfs::core::DataType::Float16) {
                permute_shN_q16(splat, perm, stream, scratch, bounds_scratch);
                return;
            }
            permute_shN_fp32(splat, perm, stream, scratch);
        }
    } // namespace

    void permute_shN(core::SplatData& splat, const lfs::core::Tensor& perm, cudaStream_t stream) {
        if (stream == nullptr) {
            stream = core::getCurrentCUDAStream();
        }
        BoundsScratch bounds;
        permute_shN_impl(splat, perm, stream, IdleArenaScratch(0, 0, stream), bounds);
    }

    namespace {

        void permute_optimizer(AdamOptimizer& optimizer, const Tensor& perm, const Tensor& perm32,
                               cudaStream_t stream, const IdleArenaScratch& borrow, BoundsScratch& bounds_scratch) {
            const std::size_t n = perm.numel();
            if (n == 0) {
                return;
            }

            if (optimizer.frozen_mask().is_valid() && optimizer.frozen_mask().numel() >= n) {
                Tensor frozen = optimizer.frozen_mask();
                permute_rows_in_place(frozen, perm32, borrow, stream);
                optimizer.set_frozen_mask(std::move(frozen));
            }
            if (optimizer.crop_damping_mask().is_valid() &&
                optimizer.crop_damping_mask().numel() >= n) {
                Tensor crop = optimizer.crop_damping_mask();
                permute_rows_in_place(crop, perm32, borrow, stream);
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
                    permute_rows_in_place(state->grad, perm32, borrow, stream);
                }
                if (!state->is_joint() || !state->exp_avg.is_valid() ||
                    !state->joint_bounds.is_valid()) {
                    continue;
                }
                lfs::core::waitForCUDAStream(stream, state->exp_avg.stream());
                lfs::core::waitForCUDAStream(stream, state->joint_bounds.stream());
                lfs::core::waitForCUDAStream(stream, perm.stream());

                const int bpc = joint_adam::bytes_per_cell(state->joint_bits);
                if (bpc <= 0 || state->exp_avg.ndim() != 2) {
                    continue;
                }
                const int n_attr = static_cast<int>(state->exp_avg.size(1)) / bpc;
                if (n_attr <= 0 || state->exp_avg.size(0) != n) {
                    continue;
                }
                Tensor dest_packed = borrowed_like(borrow, state->exp_avg, stream);
                LFS_ASSERT_MSG(dest_packed.is_valid(), "Morton reorder scratch does not cover Adam moments");
                dest_packed.zero_();
                const std::size_t nb = joint_adam::n_bounds_for_prims(n);
                Tensor dest_bounds = bounds_scratch.take({nb, std::size_t{4}}, stream);
                dest_bounds.zero_();
                kernels::launch_joint_permute_contiguous(
                    state->exp_avg.ptr<std::uint8_t>(),
                    state->joint_bounds.ptr<float>(),
                    dest_packed.ptr<std::uint8_t>(),
                    dest_bounds.ptr<float>(),
                    perm.ptr<std::int64_t>(),
                    static_cast<int>(n),
                    n_attr,
                    state->joint_bits,
                    stream);
                state->exp_avg.copy_from(dest_packed);
                state->joint_bounds.copy_from(dest_bounds);
                // The next borrow waits for this copy-back.
                lfs::core::waitForCUDAStream(stream, state->exp_avg.stream());
            }
        }

        void permute_optimizer_shN(
            AdamOptimizer& optimizer,
            const core::SplatData& splat,
            const Tensor& perm,
            cudaStream_t stream,
            const IdleArenaScratch& scratch,
            BoundsScratch& bounds_scratch) {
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
                auto* gathered = static_cast<float*>(scratch.zeroed(logical * sizeof(float)));
                LFS_ASSERT_MSG(gathered != nullptr, "Morton reorder scratch does not cover SH gradients");
                core::shN_swizzled_gather_self_i64(
                    state->grad.ptr<float>(),
                    gathered,
                    perm.ptr<std::int64_t>(),
                    n,
                    0,
                    rest,
                    stream);
                copy_back(state->grad, gathered, logical * sizeof(float), stream);
                LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "morton SH gradient permute");
            }

            lfs::core::waitForCUDAStream(stream, state->exp_avg.stream());
            lfs::core::waitForCUDAStream(stream, state->joint_bounds.stream());
            const std::size_t packed_bytes = state->exp_avg.bytes();
            const std::size_t nb = joint_adam::n_bounds_for_prims(n);
            Tensor dest_bounds = bounds_scratch.take({nb, std::size_t{4}}, stream);
            dest_bounds.zero_();
            if (auto* packed = static_cast<std::uint8_t*>(scratch.zeroed(packed_bytes))) {
                kernels::launch_joint_permute_shN(
                    state->exp_avg.ptr<std::uint8_t>(),
                    state->joint_bounds.ptr<float>(),
                    packed,
                    dest_bounds.ptr<float>(),
                    perm.ptr<std::int64_t>(),
                    static_cast<int>(n),
                    slots,
                    state->joint_bits,
                    stream);
                copy_back(state->exp_avg, packed, packed_bytes, stream);
            } else {
                constexpr std::size_t R = core::kShReorderSize;
                const std::size_t tiles = (n + R - 1) / R;
                const std::size_t slot_bytes =
                    tiles * R * 4 * static_cast<std::size_t>(joint_adam::bytes_per_cell(state->joint_bits));
                const auto group = group_scratch(scratch, slot_bytes, static_cast<std::size_t>(slots), stream);
                kernels::launch_joint_permute_shN_grouped(
                    state->exp_avg.ptr<std::uint8_t>(),
                    state->joint_bounds.ptr<float>(),
                    dest_bounds.ptr<float>(),
                    perm.ptr<std::int64_t>(),
                    static_cast<int>(n),
                    slots,
                    state->joint_bits,
                    static_cast<std::uint8_t*>(group.ptr),
                    group.bytes,
                    stream);
                if (state->exp_avg.stream() != stream) {
                    lfs::core::waitForCUDAStream(state->exp_avg.stream(), stream);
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
            std::size_t bytes = std::max(row_bytes, kernels::morton_permutation_scratch_bytes(n));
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
        void for_each_permuted_rows(core::SplatData& splat, const AdamOptimizer* optimizer, Visit&& visit) {
            for (const Tensor* param : {&splat.means(), &splat.sh0(), &splat.scaling_raw(),
                                        &splat.rotation_raw(), &splat.opacity_raw()}) {
                visit(*param, true);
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
        [[nodiscard]] std::optional<std::size_t> row_scratch_bytes(core::SplatData& splat,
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
                                cudaStream_t stream) {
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
        cudaStream_t stream,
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

        LiveModelMutationGuard mutation_guard("morton_reorder");
        if (stream == nullptr) {
            stream = core::getCurrentCUDAStream();
        }
        if (splat.means().stream() != stream) {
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
        BoundsScratch bounds;
        try {
            result.permutation = kernels::launch_morton_permutation(splat.means(), stream, scratch.data(),
                                                                    scratch.capacity());
            if (!result.permutation.is_valid() || result.permutation.numel() != n) {
                LOG_ERROR("Morton reorder failed to produce a permutation of length {}", n);
                result.permutation = {};
                return result;
            }
            perm32 = result.permutation.to(DataType::Int32);
            const std::size_t blocks = std::max(core::sh_value_quant::n_bounds_for_prims(n),
                                                joint_adam::n_bounds_for_prims(n));
            bounds = BoundsScratch(Tensor::empty_exact(
                {blocks * 4 * (AdamOptimizer::all_param_types().size() + 1)}, DataType::Float32));
            // A device barrier, not a stream one: the last step's fused Adam reads
            // the screen-share rows through a raw pointer on its own stream.
            LFS_CUDA_CHECK_MSG(cudaDeviceSynchronize(), "morton permutation");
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
        permute_rows_in_place(splat.opacity_raw(), perm32, scratch, stream);
        permute_shN_impl(splat, result.permutation, stream, scratch, bounds);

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
            permute_optimizer(*optimizer, result.permutation, perm32, stream, scratch, bounds);
            permute_optimizer_shN(*optimizer, splat, result.permutation, stream, scratch, bounds);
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
        LFS_CUDA_CHECK_MSG(cudaDeviceSynchronize(), "morton reorder device barrier");
        // Morton's temporary permutation buffers normally return to the CUDA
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
