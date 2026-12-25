/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/extensions.hpp"

#include "core/cuda/initial_scales.hpp"
#include "core/cuda_error.hpp"
#include "core/tensor/backend/cuda/runtime/size_bucketed_pool.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "lfs/training/ops/appearance_cuda.hpp"
#include "lfs/training/ops/calibration_cuda.hpp"
#include "lfs/training/ops/fast_cuda.hpp"
#include "lfs/training/ops/morton_cuda.hpp"
#include "training/kernels/camera_ray_cache.hpp"
#include "training/kernels/multiview.hpp"
#include "training/kernels/parent_projection.cuh"
#include "training/kernels/regularization.cuh"
#include "training/kernels/sky_camera.hpp"

#include <array>
#include <span>

namespace lfs::training {
    namespace {
        core::Tensor lens_validity(const gpu_ops::SkyCamera& camera) {
            const auto stream = core::getCurrentCUDAStream();
            const auto support = kernels::cache_camera_support(native_sky_camera(camera), stream);
            return core::Tensor::from_external_owner(
                support.pixel_validity.get(),
                {static_cast<size_t>(camera.image.h), static_cast<size_t>(camera.image.w)}, core::Device::GPU,
                core::DataType::UInt8, support.pixel_validity, 0, stream, "camera.support");
        }

        void lens_rays(const core::UndistortParams& lens, const float limit, const int x, const int y,
                       core::Tensor& rays) {
            LFS_ASSERT_MSG(rays.ndim() == 3 && rays.shape()[2] == 3 && rays.dtype() == core::DataType::Float32 &&
                               rays.is_contiguous(),
                           "Lens rays need a contiguous float [H, W, 3] tensor");
            const auto stream = core::getCurrentCUDAStream();
            rays.sync_to_stream(stream);
            launch_lens_rays(rays.ptr<float>(), nullptr, lens, limit, x, y, static_cast<int>(rays.shape()[1]),
                             static_cast<int>(rays.shape()[0]), stream);
            rays.record_stream(stream);
        }

        bool lens_unproject(const core::UndistortParams& lens, const float limit, const float x, const float y,
                            std::array<float, 3>& ray) {
            float3 direction;
            if (!parent::unproject(lens, x, y, limit, direction))
                return false;
            ray = {direction.x, direction.y, direction.z};
            return true;
        }

        const gpu_ops::LensOps kCudaLensOps{
            .validity = lens_validity,
            .rays = lens_rays,
            .unproject = lens_unproject,
            .face_weights = face_weights,
            .faces_area = parent_domain_area,
            .stitch_faces = [](const std::span<const FaceImage> images, const core::Tensor& evaluation_mask) {
                return stitch_faces(images, evaluation_mask);
            },
            .release_caches = kernels::clear_camera_ray_cache,
        };

        struct RowMask {
            const bool* rows = nullptr;
            size_t size = 0;

            RowMask(const core::Tensor& mask, const cudaStream_t stream) {
                if (!mask.is_valid() || mask.numel() == 0)
                    return;
                LFS_ASSERT_MSG(mask.device() == core::Device::GPU && mask.dtype() == core::DataType::Bool &&
                                   mask.is_contiguous(),
                               "Splat row masks must be contiguous Bool tensors on the GPU");
                mask.sync_to_stream(stream);
                rows = mask.ptr<bool>();
                size = mask.numel();
            }
        };

        void clamp_shapes(core::Tensor& log_scales, const core::Tensor& frozen, const gpu_ops::ShapeClamp& clamp,
                          const gpu_ops::LidarMoments& moments) {
            LFS_ASSERT_MSG(log_scales.ndim() == 2 && log_scales.size(1) == 3 &&
                               log_scales.device() == core::Device::GPU &&
                               log_scales.dtype() == core::DataType::Float32 && log_scales.is_contiguous(),
                           "Shape limits need contiguous float [N, 3] log scales on the GPU");
            const auto stream = core::getCurrentCUDAStream();
            log_scales.sync_to_stream(stream);
            const RowMask frozen_rows(frozen, stream), deleted(clamp.deleted, stream), skip(clamp.skip, stream),
                flat_skip(clamp.flat_skip, stream);
            uint8_t* packed = nullptr;
            float* bounds = nullptr;
            float* first_moments = nullptr;
            core::Tensor moment_rows = moments.packed, moment_bounds = moments.bounds;
            if (moment_rows.is_valid()) {
                moment_rows.sync_to_stream(stream);
                if (moments.bits == 32) {
                    first_moments = moment_rows.ptr<float>();
                } else {
                    LFS_ASSERT_MSG(moments.bits == 16 && moment_bounds.is_valid(),
                                   "Packed scaling moments must have 16 bits and bounds");
                    moment_bounds.sync_to_stream(stream);
                    packed = moment_rows.ptr<uint8_t>();
                    bounds = moment_bounds.ptr<float>();
                }
            }
            kernels::launch_enforce_elongation_scales(
                log_scales.ptr<float>(), frozen_rows.rows, frozen_rows.size, deleted.rows, deleted.size,
                log_scales.size(0), clamp.max_elongation, packed, bounds, first_moments, stream, skip.rows, skip.size,
                clamp.min_thickness, flat_skip.rows, flat_skip.size);
            log_scales.set_stream(stream);
            for (auto* tensor : {&moment_rows, &moment_bounds})
                if (tensor->is_valid())
                    tensor->set_stream(stream);
        }

        const gpu_ops::SplatShapeOps kCudaSplatShapeOps{
            .flatten = [](core::Tensor& log_scales, const core::Tensor& frozen, const core::Tensor& only,
                          const float max_flatness, const float min_log_scale) { core::cuda::enforce_flat_scales(log_scales, frozen, max_flatness, min_log_scale, only); },
            .clamp = clamp_shapes,
            .sanitize_rotations = [](core::Tensor& rotations, const core::Tensor& frozen,
                                     const core::Tensor& deleted) {
                core::cuda::sanitize_live_rotations(rotations, frozen, deleted);
                rotations.set_stream(core::getCurrentCUDAStream()); },
        };
    } // namespace

    const TrainingOpExtensions* cuda_training_op_extensions() {
        static const TrainingOpExtensions extensions{
            .backend = core::GpuBackend::CUDA,
            .calibration_lens = &cuda_calibration_lens_ops(),
            .lens = &kCudaLensOps,
            .appearance = &cuda_appearance_ops(),
            .morton_sort = &cuda_morton_sort_ops(),
            .splat_shape = &kCudaSplatShapeOps,
            .fast_phase_memory = cuda_fast_phase_memory,
            .release_frame_blocks = [] { core::SizeBucketedPool::instance().trim_exact_cache(); },
            .set_pool_training_budget = [](const bool active) { core::SizeBucketedPool::instance().set_training_active(active); },
            .device_lost = core::cuda_device_lost,
            .mean_neighbor_distances = [](const core::Tensor& points) {
                auto distances = core::Tensor::empty({points.shape()[0]}, core::Device::GPU);
                core::cuda::mean_knn_distances(points, distances);
                return distances; },
            .error_only_densification = true,
        };
        return &extensions;
    }
} // namespace lfs::training
