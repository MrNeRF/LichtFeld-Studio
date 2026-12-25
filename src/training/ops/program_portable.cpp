/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "program_portable.hpp"

#include "core/assert.hpp"
#include "core/crash_handler.hpp"
#include "core/error.hpp"
#include "core/tensor_backend.hpp"

#include <format>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

namespace lfs::training::portable {
    namespace {
        using core::GpuKernelModule;

        std::mutex g_mutex;
        std::map<std::pair<Program::Entries, core::GpuBackend>, std::unique_ptr<GpuKernelModule>> g_modules;
        const bool g_release_registered = [] {
            core::register_gpu_pre_shutdown_hook([]() noexcept {
                std::lock_guard lock(g_mutex);
                g_modules.clear();
            });
            return true;
        }();
    } // namespace

    void Program::run(const char* const function, const core::Tensor& anchor, const std::span<const std::byte> parameters,
                      const std::span<const GpuKernelModule::Binding> tensors, const std::array<uint32_t, 3> groups,
                      const std::array<uint32_t, 3> group) const {
        if (groups[0] == 0 || groups[1] == 0 || groups[2] == 0)
            return;
        const auto backend = backend_of(anchor);
        const core::GpuBackendScope scope(backend);
        std::lock_guard lock(g_mutex);
        auto& module = g_modules[{entries_, backend}];
        if (!module) {
            auto loaded = GpuKernelModule::load(entries_(), backend);
            if (!loaded)
                throw lfs::Exception(std::move(loaded).error());
            module = std::move(*loaded);
        }
        auto result = module->dispatch({.function = function,
                                        .arguments = {parameters, tensors},
                                        .groups = groups,
                                        .group = group});
        if (!result)
            throw lfs::Exception(std::move(result).error());
    }

    core::GpuBackend backend_of(const core::Tensor& tensor) {
        return core::gpu_backend_of(tensor).value_or(core::default_gpu_backend());
    }

    uint32_t rows32(const size_t rows, const char* const what) {
        LFS_ASSERT_MSG(rows <= std::numeric_limits<uint32_t>::max(),
                       std::format("{} exceeds 32-bit indexing (rows={})", what, rows));
        return static_cast<uint32_t>(rows);
    }

    void require(const core::Tensor& tensor, const size_t count, const core::DataType dtype, const char* const name) {
        LFS_ASSERT_MSG(tensor.is_valid() && tensor.numel() >= count && tensor.dtype() == dtype && tensor.is_contiguous(),
                       std::format("{} must be a contiguous tensor of its type with {} values (shape={})", name, count,
                                   tensor.is_valid() ? tensor.shape().str() : "none"));
    }

    void require_optional(const core::Tensor& tensor, const size_t count, const core::DataType dtype, const char* const name) {
        if (tensor.is_valid())
            require(tensor, count, dtype, name);
    }
} // namespace lfs::training::portable
