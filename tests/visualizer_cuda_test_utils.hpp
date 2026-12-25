/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor_backend.hpp"

namespace lfs::vis::test {

    inline bool cuda_device_available() {
        return lfs::core::gpu_backend_available(lfs::core::GpuBackend::CUDA);
    }

} // namespace lfs::vis::test
