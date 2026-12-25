/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <core/gpu_backend_fwd.hpp>
#include <core/tensor_backend.hpp>
#include <optional>

namespace lfs::slam {
    // SLAM's GPU work runs on CUDA, also in a process that trains on another backend.
    // Tensors made in this scope live there. Without an NVIDIA card it changes nothing.
    class CudaScope {
    public:
        CudaScope() {
            if (core::gpu_backend_available(core::GpuBackend::CUDA))
                scope_.emplace(core::GpuBackend::CUDA);
        }

    private:
        std::optional<core::GpuBackendScope> scope_;
    };
} // namespace lfs::slam
