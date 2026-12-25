/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/gpu_backend_fwd.hpp"
#include "core/gpu_kernel_module.hpp"
#include "core/tensor.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace lfs::training::portable {

    // A program made with lfs_add_gpu_program, loaded once per backend for the process and released before the
    // backends shut down: every load compiles all entries and starts with an empty pipeline cache.
    // The callers' Parameters structs mirror the shader's: tensor addresses first, as uint64_t, then the scalars.
    class Program {
    public:
        using Entries = std::span<const core::GpuKernelModule::Entry> (*)();
        explicit constexpr Program(const Entries entries) : entries_(entries) {}

        // Runs `function` on the backend `anchor` lives on. `group` is the entry's numthreads.
        void run(const char* function, const core::Tensor& anchor, std::span<const std::byte> parameters,
                 std::span<const core::GpuKernelModule::Binding> tensors, std::array<uint32_t, 3> groups,
                 std::array<uint32_t, 3> group = {256, 1, 1}) const;

    private:
        Entries entries_;
    };

    // Parameters and the tensors behind them. The struct starts with `Pointers` tensor addresses, uint64_t each and
    // left 0 here; a tensor that is not bound, invalid or empty leaves its address 0 in the shader too.
    template <class Parameters, size_t Pointers>
    struct Call {
        static_assert(std::is_standard_layout_v<Parameters> && Pointers * 8 <= sizeof(Parameters));
        Parameters values{};
        std::array<core::GpuKernelModule::Binding, Pointers> tensors{};

        Call() {
            for (size_t i = 0; i < Pointers; ++i)
                tensors[i].parameter_offset = static_cast<uint32_t>(i * 8);
        }
        // `offset` is the offsetof of the address field.
        void read(const size_t offset, const core::Tensor& tensor) { bind(offset, tensor, core::GpuKernelModule::Access::Read); }
        void write(const size_t offset, const core::Tensor& tensor) { bind(offset, tensor, core::GpuKernelModule::Access::ReadWrite); }

        void run(const Program& program, const char* const function, const core::Tensor& anchor,
                 const std::array<uint32_t, 3> groups, const std::array<uint32_t, 3> group = {256, 1, 1}) const {
            program.run(function, anchor, std::as_bytes(std::span(&values, 1)), tensors, groups, group);
        }
        // One thread per row, 256 to a group.
        void run_rows(const Program& program, const char* const function, const core::Tensor& anchor, const size_t rows) const {
            if (rows > 0)
                run(program, function, anchor, {core::GpuKernelModule::groups_for(rows, 256), 1, 1});
        }

    private:
        void bind(const size_t offset, const core::Tensor& tensor, const core::GpuKernelModule::Access access) {
            auto& binding = tensors.at(offset / 8);
            binding.tensor = tensor.is_valid() && tensor.numel() > 0 ? &tensor : nullptr;
            binding.access = access;
        }
    };

    // The backend `tensor` lives on, for the temporaries of an operation on it.
    [[nodiscard]] core::GpuBackend backend_of(const core::Tensor& tensor);
    // The count as the shaders index it.
    [[nodiscard]] uint32_t rows32(size_t rows, const char* what);
    // A contiguous tensor of `dtype` with at least `count` elements.
    void require(const core::Tensor& tensor, size_t count, core::DataType dtype, const char* name);
    // The same, or no tensor at all.
    void require_optional(const core::Tensor& tensor, size_t count, core::DataType dtype, const char* name);

} // namespace lfs::training::portable
