/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "camera_loss_heatmap.cuh"
#include "core/cuda_error.hpp"

#include "kernel_stream.hpp"
#include <cmath>

namespace lfs::training::kernels {

    namespace {
        __global__ void update_camera_loss_kernel(
            const float* __restrict__ total_loss,
            const float* __restrict__ image_loss,
            const float* __restrict__ mask_penalty,
            CameraLossRecord* __restrict__ record,
            const CameraLossAlphas alphas) {
            const auto follow = [](const float average, const float alpha, const float loss) {
                return average + alpha * (loss - average);
            };

            CameraLossRecord entry = *record;
            const float total = *total_loss;
            entry.latest_loss = total;
            entry.ema_loss = entry.ema_loss >= 0.0f ? follow(entry.ema_loss, alphas.ema, total) : total;

            if (image_loss != nullptr) {
                const float loss = mask_penalty != nullptr ? *image_loss - *mask_penalty : *image_loss;
                if (isfinite(loss) && loss >= 0.0f) {
                    CameraLossSample& trend = entry.photometric;
                    const bool visited = trend.visit_count > 0u;
                    trend.ema_fast = visited ? follow(trend.ema_fast, alphas.fast, loss) : loss;
                    trend.ema_slow = visited ? follow(trend.ema_slow, alphas.slow, loss) : loss;
                    ++trend.visit_count;
                }
            }
            *record = entry;
        }
    } // namespace

    void launch_update_camera_loss(
        const float* const total_loss,
        const float* const image_loss,
        const float* const mask_penalty,
        CameraLossRecord* const record,
        cudaStream_t stream,
        const CameraLossAlphas alphas) {
        stream = resolve_stream(stream);
        update_camera_loss_kernel<<<1, 1, 0, stream>>>(total_loss, image_loss, mask_penalty, record, alphas);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.heatmap.update_camera_loss");
    }

    void reset_camera_loss_trends(CameraLossRecord* const records, const std::size_t count, cudaStream_t stream) {
        // A visit count of 0 marks the trend as unused.
        LFS_CUDA_CHECK(cudaMemset2DAsync(&records->photometric, sizeof(CameraLossRecord), 0,
                                         sizeof(CameraLossSample), count, resolve_stream(stream)));
    }

} // namespace lfs::training::kernels
