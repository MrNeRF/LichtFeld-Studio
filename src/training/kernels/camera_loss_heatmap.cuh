/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // Legacy 1-EMA heatmap update (preserved for backward compatibility).
    void launch_update_camera_loss_heatmap(
        const float* loss_scalar,
        int camera_slot,
        float ema_alpha,
        float* latest_losses,
        float* ema_losses,
        std::size_t slot_count,
        cudaStream_t stream);

    // Packed per-camera 2-timescale pure-photometric telemetry stored contiguously on GPU
    // (20 B/camera = 6 KB @ 300 cams, 100 KB @ 5,000 cams) so a single async D2H transfers
    // the full lookahead snapshot without stalling the training stream.
    struct CameraLossTelemetry {
        float latest_loss;
        float ema_fast;
        float ema_slow;
        std::uint32_t visit_count;
        std::uint32_t last_visit_iter;
    };
    static_assert(sizeof(CameraLossTelemetry) == 20u, "CameraLossTelemetry must be tightly packed");

    // Initializes packed telemetry entries to unseen sentinel state (-1.0f losses, 0 visits/iter).
    void launch_init_camera_loss_telemetry(
        CameraLossTelemetry* telemetry,
        std::size_t slot_count,
        cudaStream_t stream);

    // Single <<<1, 1>>> update of optional legacy UI heatmap arrays and packed 2-timescale
    // telemetry from a pure-photometric scalar on device.
    void launch_update_camera_loss_telemetry(
        const float* loss_scalar,
        int camera_slot,
        std::uint32_t iteration,
        float ema_ui_alpha,
        float ema_fast_alpha,
        float ema_slow_alpha,
        float* latest_losses,
        float* ema_ui_losses,
        CameraLossTelemetry* telemetry,
        std::size_t slot_count,
        cudaStream_t stream);

    // Resets fast/slow EMAs and visit_count across all slots on resolution-curriculum
    // transitions (e.g. 0.5x -> 1.0x) without erasing UI heatmap arrays or last_visit_iter.
    void launch_reset_camera_loss_telemetry_baseline(
        CameraLossTelemetry* telemetry,
        std::size_t slot_count,
        cudaStream_t stream);

} // namespace lfs::training::kernels
