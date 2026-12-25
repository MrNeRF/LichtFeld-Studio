/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/training_image_cuda.hpp"

#include "core/tensor_cuda_interop.hpp"
#include "kernels/camera_loss_heatmap.cuh"
#include "kernels/coarse_downsample.cuh"
#include "kernels/grad_alpha.hpp"
#include "kernels/image_kernels.hpp"
#include "kernels/roi_weight_map.hpp"

#include <glm/gtc/type_ptr.hpp>

namespace lfs::training {
    core::Tensor cuda_flip_error_map(const core::Tensor&, const core::Tensor&, float);
    core::Tensor cuda_flip_error_image(const core::Tensor&);

    namespace {
        using lfs::gpu_ops::RoiParams;
        using lfs::gpu_ops::Tensor;

        // camera_loss replaces it; the two-tensor form remains for callers without loss trends.
        void heatmap(const Tensor& loss, Tensor& latest, Tensor& ema, int slot, float ema_alpha) {
            const auto value = loss.reshape({1});
            auto average = ema.slice(0, slot, slot + 1);
            average.copy_from(core::Tensor::where(average.ge(0.f), average + (value - average) * ema_alpha, value));
            latest.slice(0, slot, slot + 1).copy_from(value);
        }

        void camera_loss(const Tensor& total_loss, const Tensor& image_loss, const Tensor& mask_penalty, Tensor& records,
                         const gpu_ops::CameraLossUpdate& update) {
            using Record = kernels::CameraLossRecord;
            static_assert(sizeof(Record) == gpu_ops::CameraLossUpdate::kRecordBytes);
            const auto stream = core::getCurrentCUDAStream();
            for (const auto* loss : {&total_loss, &image_loss, &mask_penalty}) {
                if (loss->is_valid())
                    loss->sync_to_stream(stream);
            }
            kernels::launch_update_camera_loss(
                total_loss.ptr<float>(), image_loss.is_valid() ? image_loss.ptr<float>() : nullptr,
                mask_penalty.is_valid() ? mask_penalty.ptr<float>() : nullptr,
                reinterpret_cast<Record*>(records.ptr<uint8_t>()) + update.slot, stream,
                {.ema = update.ema, .fast = update.fast, .slow = update.slow});
        }

        void reset_camera_loss_trends(Tensor& records) {
            using Record = kernels::CameraLossRecord;
            kernels::reset_camera_loss_trends(reinterpret_cast<Record*>(records.ptr<uint8_t>()),
                                              records.numel() / sizeof(Record), core::getCurrentCUDAStream());
        }

        void downsample(const Tensor& source, Tensor& destination, const gpu_ops::DownsampleKind kind) {
            kernels::coarse_downsample_into(source, destination, kind, core::getCurrentCUDAStream());
        }

        void roi(const Tensor& view, const Tensor& camera_position, const Tensor& camera_rays,
                 const Tensor& surface_depth, const Tensor& surface_alpha, Tensor& weights, const RoiParams& p) {
            const auto optional = [](const Tensor& t) { return t.is_valid() && t.numel() > 0 ? t.ptr<float>() : nullptr; };
            const bool surface = optional(surface_depth) && optional(surface_alpha);
            if (!p.polygon.empty()) {
                kernels::launch_roi_weight_map(
                    view.ptr<float>(), camera_position.ptr<float>(),
                    p.intrinsics.fx, p.intrinsics.fy, p.intrinsics.cx, p.intrinsics.cy,
                    p.image.w, p.image.h, glm::make_mat4(p.world_to_cropbox.data()),
                    kernels::RoiPolygon{.vertices = reinterpret_cast<const glm::vec2*>(p.polygon.data()),
                                        .count = static_cast<int>(p.polygon.size() / 2),
                                        .half_depth = p.maximum[2]},
                    p.inverse, p.outside_weight, optional(camera_rays),
                    surface ? surface_depth.ptr<float>() : nullptr, surface ? surface_alpha.ptr<float>() : nullptr,
                    weights.ptr<float>(), core::getCurrentCUDAStream());
                return;
            }
            kernels::launch_roi_weight_map(
                view.ptr<float>(), camera_position.ptr<float>(),
                p.intrinsics.fx, p.intrinsics.fy, p.intrinsics.cx, p.intrinsics.cy,
                p.image.w, p.image.h, glm::make_mat4(p.world_to_cropbox.data()),
                glm::make_vec3(p.minimum.data()), glm::make_vec3(p.maximum.data()),
                p.inverse, p.outside_weight, optional(camera_rays),
                surface ? surface_depth.ptr<float>() : nullptr, surface ? surface_alpha.ptr<float>() : nullptr,
                weights.ptr<float>(), core::getCurrentCUDAStream());
        }

        void resize_background(const Tensor& source, Tensor& destination) {
            kernels::launch_bilinear_resize_chw(
                source.ptr<float>(), destination.ptr<float>(), source.shape()[0],
                source.shape()[1], source.shape()[2], destination.shape()[1], destination.shape()[2],
                core::getCurrentCUDAStream());
        }

        void random_background(Tensor& destination, uint64_t seed) {
            kernels::launch_random_background(destination.ptr<float>(), destination.shape()[1],
                                              destination.shape()[2], seed, core::getCurrentCUDAStream());
        }

        void canny(const Tensor& image, const Tensor& photometric_weight, Tensor& edges) {
            const int height = image.shape()[1];
            const int width = image.shape()[2];
            const auto stream = core::getCurrentCUDAStream();
            const float* mask = photometric_weight.is_valid() ? photometric_weight.ptr<float>() : nullptr;
            if (image.dtype() == core::DataType::UInt8) {
                if (mask)
                    kernels::launch_fused_canny_edge_filter_chw(image.ptr<uint8_t>(), mask, edges.ptr<float>(), height, width, stream);
                else
                    kernels::launch_fused_canny_edge_filter_chw(image.ptr<uint8_t>(), edges.ptr<float>(), height, width, stream);
            } else {
                if (mask)
                    kernels::launch_fused_canny_edge_filter_chw(image.ptr<float>(), mask, edges.ptr<float>(), height, width, stream);
                else
                    kernels::launch_fused_canny_edge_filter_chw(image.ptr<float>(), edges.ptr<float>(), height, width, stream);
            }
        }

        void normalize_scalar(Tensor& values, const Tensor& scalar, float skip_below) {
            // Preserve the launcher's current-stream fallback used by the trainer.
            kernels::launch_normalize_by_device_scalar(values.ptr<float>(), values.numel(), scalar.ptr<float>(), skip_below);
        }

        const lfs::gpu_ops::TrainingImageOps kCudaTrainingImageOps{
            .heatmap = heatmap,
            .roi = roi,
            .resize_background = resize_background,
            .random_background = random_background,
            .canny = canny,
            .normalize_scalar = normalize_scalar,
            .quantize_to_8bit_grid = kernels::quantize_to_8bit_grid,
            .quantize_to_grid = kernels::quantize_to_grid,
            .flip_error_map = cuda_flip_error_map,
            .flip_error_image = cuda_flip_error_image,
            .roi_polygon = true,
            .downsample = downsample,
            .camera_loss = camera_loss,
            .reset_camera_loss_trends = reset_camera_loss_trends,
        };
    } // namespace

    const lfs::gpu_ops::TrainingImageOps& cuda_training_image_ops() {
        return kCudaTrainingImageOps;
    }
} // namespace lfs::training
