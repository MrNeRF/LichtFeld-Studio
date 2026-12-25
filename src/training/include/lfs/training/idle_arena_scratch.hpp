/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/memory_pressure.hpp"
#include "core/tensor.hpp"
#include "lfs/training/ops/registry.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace lfs::training {

    // Borrows the rasterizer arena's committed memory between training frames,
    // when no rasterizer or viewer frame owns it. Takes up to `wanted` bytes
    // without growing the arena, or nothing when a frame is active or fewer
    // than `minimum` bytes are committed. All use must be enqueued on `stream`
    // and finish before destruction, whose end_frame orders the next frame
    // after that work.
    class IdleArenaScratch {
    public:
        IdleArenaScratch(size_t wanted, size_t minimum, core::TensorExecutionTarget target)
            : ops_(training_session_ops()), target_(target), borrow_(ops_.borrow_idle_arena(wanted, minimum, target)) {}
        ~IdleArenaScratch() { ops_.release_idle_arena(borrow_, target_); }
        IdleArenaScratch(const IdleArenaScratch&) = delete;
        IdleArenaScratch& operator=(const IdleArenaScratch&) = delete;

        // Backs the scratch privately when the idle arena holds less than `bytes`. False when that allocation fails.
        [[nodiscard]] bool cover(const size_t bytes) {
            if (bytes <= borrow_.bytes) {
                return true;
            }
            try {
                owner_ = core::Tensor::empty_exact({bytes}, core::DataType::UInt8);
            } catch (const core::MemoryAllocationError&) {
                return false;
            }
            owner_.set_stream(target_);
            ops_.release_idle_arena(borrow_, target_);
            borrow_ = {.data = static_cast<char*>(owner_.data_ptr()), .bytes = bytes};
            return true;
        }

        // The address of the scratch, for the backend's own kernels.
        [[nodiscard]] char* data() const { return borrow_.data; }
        [[nodiscard]] size_t capacity() const { return borrow_.bytes; }
        [[nodiscard]] void* zeroed(size_t bytes) const { return ops_.zero_idle_arena(borrow_, bytes, target_); }
        // The first `bytes` of the scratch, UInt8 and not cleared.
        [[nodiscard]] core::Tensor view(const size_t bytes) const {
            LFS_ASSERT_MSG(bytes > 0 && bytes <= borrow_.bytes, "a scratch view must lie inside the scratch");
            return owner_.is_valid() ? owner_.slice(0, 0, bytes)
                                     : core::Tensor::from_blob(borrow_.data, {bytes}, core::Device::GPU,
                                                               core::DataType::UInt8, target_);
        }

        // Takes the memory of `floats` block bounds now, so that re-encoding quantized rows needs none later.
        void reserve_bounds(const size_t floats) {
            bounds_ = core::Tensor::empty_exact({floats}, core::DataType::Float32);
            bounds_.set_stream(target_);
            bounds_used_ = 0;
        }
        // The next block bounds of the reserve, or an own allocation past its end. Each starts on a float4 boundary:
        // the q16 SH bounds are two floats per block, and an odd block count would misalign the Adam bounds after them.
        [[nodiscard]] core::Tensor take_bounds(core::TensorShape shape) const {
            constexpr size_t FLOAT4 = 4;
            const size_t first = (bounds_used_ + FLOAT4 - 1) / FLOAT4 * FLOAT4;
            const size_t floats = shape.elements();
            if (!bounds_.is_valid() || first + floats > bounds_.numel()) {
                auto own = core::Tensor::empty_exact(std::move(shape), core::DataType::Float32);
                own.set_stream(target_);
                return own;
            }
            bounds_used_ = first + floats;
            return bounds_.slice(0, first, first + floats).reshape(std::move(shape));
        }

    private:
        const ops::SessionOps& ops_;
        core::TensorExecutionTarget target_;
        ops::IdleArenaBorrow borrow_;
        core::Tensor owner_;
        core::Tensor bounds_;
        mutable size_t bounds_used_ = 0;
    };
} // namespace lfs::training
