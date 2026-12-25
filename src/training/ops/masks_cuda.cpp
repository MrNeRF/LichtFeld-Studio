/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/masks_cuda.hpp"

#include "core/assert.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "kernels/borrowed_loss_view.hpp"
#include "kernels/float_image_view.hpp"
#include "kernels/grad_alpha.hpp"
#include "kernels/mask_preprocess.hpp"
#include "kernels/mesh_mask.hpp"
#include "lfs/kernels/ssim.cuh"

#include <initializer_list>

namespace lfs::training {
    namespace {
        using namespace lfs::gpu_ops;

        const float* roi_ptr(In roi) {
            return roi.is_valid() && roi.numel() > 0 ? roi.ptr<float>() : nullptr;
        }

        // The kernels run on the current stream; reused buffers may come from another one.
        void bind_outputs(const std::initializer_list<core::Tensor*> outputs) {
            const cudaStream_t stream = core::getCurrentCUDAStream();
            for (auto* output : outputs) {
                output->sync_to_stream(stream);
                if (output->stream() != stream)
                    output->set_stream(stream);
            }
        }

        void photometric_weight(In mask, In roi, Out weight, MaskPhotoMode mode) {
            bind_outputs({&weight});
            const int h = mask.shape()[0], w = mask.shape()[1];
            if (mask.dtype() == core::DataType::Float32) {
                kernels::launch_fuse_photometric_mask_weight_f32(mask.ptr<float>(), roi_ptr(roi), weight.ptr<float>(), h, w, mode);
            } else {
                kernels::launch_fuse_photometric_mask_weight_u8(mask.ptr<uint8_t>(), roi_ptr(roi), weight.ptr<float>(), h, w, mode);
            }
        }

        void opacity_penalty(In alpha, In mask, In roi, Out grad_alpha, Out reduction_temp,
                             Out loss, MaskOpacityMode mode, float power, float scale) {
            bind_outputs({&grad_alpha, &reduction_temp, &loss});
            const int h = alpha.shape()[0], w = alpha.shape()[1];
            if (mask.dtype() == core::DataType::Float32) {
                kernels::launch_fuse_mask_opacity_penalty_f32(alpha.ptr<float>(), mask.ptr<float>(), roi_ptr(roi),
                                                              grad_alpha.ptr<float>(), reduction_temp.ptr<float>(), loss.ptr<float>(), h, w, power, scale, mode);
            } else {
                LFS_ASSERT_MSG(mask.dtype() == core::DataType::UInt8 || mask.dtype() == core::DataType::Bool, "mask dtype");
                kernels::launch_fuse_mask_opacity_penalty_u8(alpha.ptr<float>(), mask.ptr<uint8_t>(), roi_ptr(roi),
                                                             grad_alpha.ptr<float>(), reduction_temp.ptr<float>(), loss.ptr<float>(), h, w, power, scale, mode);
            }
        }

        void alpha_consistency(In alpha, In mask, In roi, Out grad_alpha, Out reduction_temp,
                               Out loss, float weight) {
            bind_outputs({&grad_alpha, &reduction_temp, &loss});
            const int h = alpha.shape()[0], w = alpha.shape()[1];
            if (mask.dtype() == core::DataType::Float32) {
                kernels::launch_fuse_alpha_consistent_f32(alpha.ptr<float>(), mask.ptr<float>(), roi_ptr(roi),
                                                          grad_alpha.ptr<float>(), reduction_temp.ptr<float>(), loss.ptr<float>(), h, w, weight);
            } else {
                LFS_ASSERT_MSG(mask.dtype() == core::DataType::UInt8 || mask.dtype() == core::DataType::Bool, "mask dtype");
                kernels::launch_fuse_alpha_consistent_u8(alpha.ptr<float>(), mask.ptr<uint8_t>(), roi_ptr(roi),
                                                         grad_alpha.ptr<float>(), reduction_temp.ptr<float>(), loss.ptr<float>(), h, w, weight);
            }
        }

        core::Tensor mesh_coverage(In vertices, In indices, const MeshMaskCamera& camera,
                                   In samples, const core::UndistortParams* distortion, float z_near) {
            return distortion ? kernels::rasterize_mesh_coverage(vertices, indices, camera, samples, *distortion, z_near)
                              : kernels::rasterize_mesh_coverage(vertices, indices, camera, z_near);
        }

        core::Tensor point_coverage(In means, const MeshMaskCamera& camera, int radius,
                                    const core::UndistortParams* distortion) {
            return kernels::splat_point_coverage(means, camera, radius, 0, distortion);
        }

        core::Tensor native_point_coverage(In means, const MeshMaskCamera& camera, int radius, int close,
                                           const core::NativeLens& lens) {
            return kernels::splat_point_coverage(means, camera, radius, close, lens);
        }

        void zero_unweighted(Out values, In mask, MaskPhotoMode mode) {
            bind_outputs({&values});
            const int h = values.shape()[0], w = values.shape()[1];
            if (mask.dtype() == core::DataType::Float32) {
                kernels::launch_zero_where_photometric_weight_is_zero_f32(values.ptr<float>(), mask.ptr<float>(), h, w, mode);
            } else {
                kernels::launch_zero_where_photometric_weight_is_zero_u8(values.ptr<float>(), mask.ptr<uint8_t>(), h, w, mode);
            }
        }

        void erode_ignore_halo(In weight, In mask, Out temp, Out out, int radius, MaskPhotoMode mode) {
            const cudaStream_t stream = core::getCurrentCUDAStream();
            bind_outputs({&temp, &out});
            const auto weight_c = weight.contiguous();
            const auto mask_c = mask.contiguous();
            weight_c.sync_to_stream(stream);
            mask_c.sync_to_stream(stream);
            const int h = weight.shape()[0], w = weight.shape()[1];
            if (mask_c.dtype() == core::DataType::Float32) {
                kernels::launch_erode_normal_ignore_halo_f32(mask_c.ptr<float>(), weight_c.ptr<float>(), temp.ptr<float>(),
                                                             out.ptr<float>(), h, w, radius, mode, stream);
            } else {
                LFS_ASSERT_MSG(mask_c.dtype() == core::DataType::UInt8 || mask_c.dtype() == core::DataType::Bool, "mask dtype");
                kernels::launch_erode_normal_ignore_halo_u8(mask_c.ptr<uint8_t>(), weight_c.ptr<float>(), temp.ptr<float>(),
                                                            out.ptr<float>(), h, w, radius, mode, stream);
            }
        }

        // The kernels take the optional base weight as floats or bytes.
        struct BaseWeight {
            core::Tensor storage;
            const float* f32 = nullptr;
            const uint8_t* u8 = nullptr;
            BaseWeight(In base, cudaStream_t stream) {
                if (!base.is_valid() || base.numel() == 0)
                    return;
                storage = base.contiguous();
                storage.sync_to_stream(stream);
                if (storage.dtype() == core::DataType::Float32) {
                    f32 = storage.ptr<float>();
                } else {
                    LFS_ASSERT_MSG(storage.dtype() == core::DataType::UInt8 || storage.dtype() == core::DataType::Bool,
                                   "base_weight dtype must be Float32, UInt8, or Bool");
                    u8 = storage.ptr<uint8_t>();
                }
            }
        };

        void censored_clipping_weight(In base_weight, In image, Out weight) {
            const cudaStream_t stream = core::getCurrentCUDAStream();
            bind_outputs({&weight});
            const int h = image.shape()[1], w = image.shape()[2];
            const auto image_c = image.contiguous();
            image_c.sync_to_stream(stream);
            const BaseWeight base(base_weight, stream);
            if (image_c.dtype() == core::DataType::UInt8) {
                kernels::launch_apply_censored_clipping_weight_u8(base.f32, base.u8, image_c.ptr<uint8_t>(), weight.ptr<float>(), h, w, stream);
            } else {
                kernels::launch_apply_censored_clipping_weight_f32(base.f32, base.u8, image_c.ptr<float>(), weight.ptr<float>(), h, w, stream);
            }
        }

        void censored_clipping_hinge(In corrected, In image, In base_weight, Out grad_corrected,
                                     Out reduction_temp, Out loss, float weight) {
            const cudaStream_t stream = core::getCurrentCUDAStream();
            const int h = corrected.shape()[1], w = corrected.shape()[2];
            const auto corrected_c = corrected.contiguous();
            const auto image_c = image.contiguous();
            const auto grad_producer_stream = grad_corrected.stream();
            corrected_c.sync_to_stream(stream);
            image_c.sync_to_stream(stream);
            bind_outputs({&grad_corrected, &reduction_temp, &loss});
            const BaseWeight base(base_weight, stream);
            const kernels::FloatImageView corrected_view(corrected_c);
            if (image_c.dtype() == core::DataType::UInt8) {
                kernels::launch_add_censored_clipping_hinge_u8(corrected_view, image_c.ptr<uint8_t>(), base.f32, base.u8,
                                                               grad_corrected.ptr<float>(), reduction_temp.ptr<float>(), loss.ptr<float>(), h, w, weight, stream);
            } else {
                kernels::launch_add_censored_clipping_hinge_f32(corrected_view, image_c.ptr<float>(), base.f32, base.u8,
                                                                grad_corrected.ptr<float>(), reduction_temp.ptr<float>(), loss.ptr<float>(), h, w, weight, stream);
            }
            kernels::record_borrowed_loss_view_use(grad_corrected, stream, grad_producer_stream);
        }

        void solid_color_transmittance_penalty(In image, In alpha, In support, Out grad_alpha,
                                               const std::array<float, 3> background, float weight, bool accumulate) {
            const cudaStream_t stream = core::getCurrentCUDAStream();
            const auto image_c = image.contiguous();
            const auto alpha_c = alpha.contiguous();
            core::Tensor support_c;
            if (support.is_valid()) {
                support_c = support.contiguous();
                support_c.sync_to_stream(stream);
            }
            image_c.sync_to_stream(stream);
            alpha_c.sync_to_stream(stream);
            bind_outputs({&grad_alpha});
            kernels::launch_solid_color_transmittance_penalty(
                image_c.data_ptr(), image_c.dtype() == core::DataType::UInt8, alpha_c.ptr<float>(),
                support_c.is_valid() ? support_c.ptr<float>() : nullptr, grad_alpha.ptr<float>(), alpha_c.numel(),
                background[0], background[1], background[2], weight, accumulate, stream);
        }

        const MaskOps kCudaMaskOps{
            .point_coverage = point_coverage,
            .photometric_weight = photometric_weight,
            .opacity_penalty = opacity_penalty,
            .alpha_consistency = alpha_consistency,
            .mesh_coverage = mesh_coverage,
            .zero_unweighted = zero_unweighted,
            .erode_ignore_halo = erode_ignore_halo,
            .censored_clipping_weight = censored_clipping_weight,
            .censored_clipping_hinge = censored_clipping_hinge,
            .solid_color_transmittance_penalty = solid_color_transmittance_penalty,
            .native_point_coverage = native_point_coverage,
        };
    } // namespace

    const lfs::gpu_ops::MaskOps& cuda_masks_ops() { return kCudaMaskOps; }
} // namespace lfs::training
