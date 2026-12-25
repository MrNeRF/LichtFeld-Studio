/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/adam.hpp"

namespace lfs::training {
    // Fast accepts 8- and 16-bit ordinary moments; standalone rows stay 16-bit.
    void vulkan_fused_adam_rows(const gpu_ops::JointStep&, const gpu_ops::AdamMasks&,
                                const gpu_ops::AdamHyper&, const gpu_ops::AdamModifiers&);
    // AdamOps::step_sh that leaves the gradient as it is.
    void vulkan_fused_adam_sh(gpu_ops::Out parameter, gpu_ops::Out packed, gpu_ops::Out bounds, gpu_ops::Out value_bounds,
                              gpu_ops::In gradient, const gpu_ops::AdamMasks&, const gpu_ops::AdamHyper&,
                              const gpu_ops::AdamModifiers&, const gpu_ops::ShStepParams&);
    const lfs::gpu_ops::AdamOps& vulkan_adam_ops();
} // namespace lfs::training
