/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

/**
 * @file vram_ledger.hpp
 * @brief Training-state bytes-per-splat ledger.
 *
 * Computes the persistent training footprint buckets from SplatData + Adam
 * state. For SH degree 3:
 *   params ≈ 248 B/splat (SH3, fp32, swizzled shN)
 *   optimizer ≈ 152 B/splat (joint moment codec at large N)
 *   densify-aux ≈ 8 B/splat (densification_info [2,N])
 *   grads-or-helpers = 0 on the fused FastGS path (no persistent world grads)
 */

#include "diagnostics/vram_profiler.hpp"

#include <cstddef>
#include <optional>
#include <string_view>

namespace lfs::core {
    class SplatData;
    class Tensor;
} // namespace lfs::core

namespace lfs::training {

    class AdamOptimizer;

    [[nodiscard]] std::size_t tensor_reserved_bytes(const core::Tensor& tensor);
    void record_vram_current(std::string_view scope, std::string_view label, std::size_t bytes,
                             bool publish_zero = false,
                             diagnostics::VramAllocationMethod method = diagnostics::VramAllocationMethod::External);
    void record_vram_tensor(std::string_view scope, std::string_view label, const core::Tensor& tensor);
    void record_rasterizer_arena_disclosure(std::string_view scope);

    /// Sum logical device bytes for params / Adam / densify aux / live grads.
    [[nodiscard]] diagnostics::TrainingStateLedger
    compute_training_state_ledger(const core::SplatData& splat,
                                  const AdamOptimizer* optimizer = nullptr);

    /// Capacity-backed footprint (row capacity × trailing dims) for peak attribution.
    [[nodiscard]] std::size_t
    compute_training_state_reserved_bytes(const core::SplatData& splat,
                                          const AdamOptimizer* optimizer = nullptr);

    /// Memory of rows past the live ones in tensors that own their whole capacity. Growing into them takes no new
    /// memory. Tensors that commit rows on demand count nothing.
    [[nodiscard]] std::size_t
    compute_training_state_spare_bytes(const core::SplatData& splat,
                                       const AdamOptimizer* optimizer = nullptr);

    /// Convenience: compute + publish into the process-wide VramProfiler.
    void publish_training_state_ledger(const core::SplatData& splat,
                                       const AdamOptimizer* optimizer = nullptr);

    /// How far densification can grow before VRAM runs out, as the VRAM growth
    /// limit last measured it (once per refine). (capacity - Gaussians) *
    /// bytes_per_gaussian is the free VRAM above the safety margins.
    struct DensificationVramRoom {
        std::size_t capacity = 0;           ///< Gaussians that fit: the model then plus the room left.
        std::size_t bytes_per_gaussian = 0; ///< VRAM a new Gaussian takes: model, optimizer state,
                                            ///< strategy buffers, rasterizer share, refine peak.
    };

    /// The current run's last measurement; empty until a refine measured one.
    [[nodiscard]] std::optional<DensificationVramRoom> densification_vram_room();

} // namespace lfs::training
