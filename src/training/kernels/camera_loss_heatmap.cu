/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "camera_loss_heatmap.cuh"
#include "core/cuda_error.hpp"

#include "kernel_stream.hpp"
#include <cmath>

namespace lfs::training::kernels {

    namespace {
        __global__ void update_camera_loss_heatmap_kernel(
            const float* __restrict__ loss_scalar,
            const int camera_slot,
            const float ema_alpha,
            float* __restrict__ latest_losses,
            float* __restrict__ ema_losses,
            const std::size_t slot_count) {

            if (camera_slot < 0 || static_cast<std::size_t>(camera_slot) >= slot_count) {
                return;
            }

            const float loss = loss_scalar[0];
            latest_losses[camera_slot] = loss;

            const float prev = ema_losses[camera_slot];
            ema_losses[camera_slot] = prev >= 0.0f
                                          ? prev + ema_alpha * (loss - prev)
                                          : loss;
        }

        __global__ void init_camera_loss_telemetry_kernel(
            CameraLossTelemetry* __restrict__ telemetry,
            const std::size_t slot_count) {
            const std::size_t idx =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= slot_count) {
                return;
            }
            telemetry[idx].latest_loss = -1.0f;
            telemetry[idx].ema_fast = -1.0f;
            telemetry[idx].ema_slow = -1.0f;
            telemetry[idx].visit_count = 0u;
            telemetry[idx].last_visit_iter = 0u;
        }

        __global__ void update_camera_loss_telemetry_kernel(
            const float* __restrict__ loss_scalar,
            const int camera_slot,
            const std::uint32_t iteration,
            const float ema_ui_alpha,
            const float ema_fast_alpha,
            const float ema_slow_alpha,
            float* __restrict__ latest_losses,
            float* __restrict__ ema_ui_losses,
            CameraLossTelemetry* __restrict__ telemetry,
            const std::size_t slot_count) {

            if (camera_slot < 0 || static_cast<std::size_t>(camera_slot) >= slot_count) {
                return;
            }

            const float loss = loss_scalar[0];
            if (!isfinite(loss) || loss < 0.0f) {
                return;
            }

            if (latest_losses != nullptr) {
                latest_losses[camera_slot] = loss;
            }
            if (ema_ui_losses != nullptr) {
                const float prev_ui = ema_ui_losses[camera_slot];
                ema_ui_losses[camera_slot] = prev_ui >= 0.0f
                                                 ? prev_ui + ema_ui_alpha * (loss - prev_ui)
                                                 : loss;
            }
            if (telemetry != nullptr) {
                CameraLossTelemetry entry = telemetry[camera_slot];
                entry.latest_loss = loss;
                if (entry.visit_count > 0u && entry.ema_fast >= 0.0f) {
                    entry.ema_fast += ema_fast_alpha * (loss - entry.ema_fast);
                } else {
                    entry.ema_fast = loss;
                }
                if (entry.visit_count > 0u && entry.ema_slow >= 0.0f) {
                    entry.ema_slow += ema_slow_alpha * (loss - entry.ema_slow);
                } else {
                    entry.ema_slow = loss;
                }
                entry.visit_count += 1u;
                entry.last_visit_iter = iteration;
                telemetry[camera_slot] = entry;
            }
        }

        __global__ void reset_camera_loss_telemetry_baseline_kernel(
            CameraLossTelemetry* __restrict__ telemetry,
            const std::size_t slot_count) {
            const std::size_t idx =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= slot_count) {
                return;
            }
            telemetry[idx].ema_fast = -1.0f;
            telemetry[idx].ema_slow = -1.0f;
            telemetry[idx].visit_count = 0u;
        }
    } // namespace

    void launch_update_camera_loss_heatmap(
        const float* loss_scalar,
        const int camera_slot,
        const float ema_alpha,
        float* latest_losses,
        float* ema_losses,
        const std::size_t slot_count,
        cudaStream_t stream) {
        stream = resolve_stream(stream);

        update_camera_loss_heatmap_kernel<<<1, 1, 0, stream>>>(
            loss_scalar, camera_slot, ema_alpha, latest_losses, ema_losses, slot_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.heatmap.update_camera_loss");
    }

    void launch_init_camera_loss_telemetry(
        CameraLossTelemetry* telemetry,
        const std::size_t slot_count,
        cudaStream_t stream) {
        if (telemetry == nullptr || slot_count == 0u) {
            return;
        }
        stream = resolve_stream(stream);
        constexpr int kBlockSize = 256;
        const int grid_size = static_cast<int>((slot_count + kBlockSize - 1u) / kBlockSize);
        init_camera_loss_telemetry_kernel<<<grid_size, kBlockSize, 0, stream>>>(
            telemetry, slot_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.heatmap.init_camera_loss_telemetry");
    }

    void launch_update_camera_loss_telemetry(
        const float* loss_scalar,
        const int camera_slot,
        const std::uint32_t iteration,
        const float ema_ui_alpha,
        const float ema_fast_alpha,
        const float ema_slow_alpha,
        float* latest_losses,
        float* ema_ui_losses,
        CameraLossTelemetry* telemetry,
        const std::size_t slot_count,
        cudaStream_t stream) {
        if (loss_scalar == nullptr || slot_count == 0u) {
            return;
        }
        stream = resolve_stream(stream);
        update_camera_loss_telemetry_kernel<<<1, 1, 0, stream>>>(
            loss_scalar,
            camera_slot,
            iteration,
            ema_ui_alpha,
            ema_fast_alpha,
            ema_slow_alpha,
            latest_losses,
            ema_ui_losses,
            telemetry,
            slot_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.heatmap.update_camera_loss_telemetry");
    }

    void launch_reset_camera_loss_telemetry_baseline(
        CameraLossTelemetry* telemetry,
        const std::size_t slot_count,
        cudaStream_t stream) {
        if (telemetry == nullptr || slot_count == 0u) {
            return;
        }
        stream = resolve_stream(stream);
        constexpr int kBlockSize = 256;
        const int grid_size = static_cast<int>((slot_count + kBlockSize - 1u) / kBlockSize);
        reset_camera_loss_telemetry_baseline_kernel<<<grid_size, kBlockSize, 0, stream>>>(
            telemetry, slot_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.heatmap.reset_camera_loss_telemetry_baseline");
    }

} // namespace lfs::training::kernels
