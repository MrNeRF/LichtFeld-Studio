/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mask_loss.hpp"

#include "core/assert.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "lfs/kernels/ssim.cuh"
#include "training/kernels/mask_preprocess.hpp"

#include <cmath>

namespace lfs::training::losses {

    namespace {
        void ensure_plane(core::Tensor& plane, size_t height, size_t width) {
            if (!plane.is_valid() || plane.shape()[0] != height || plane.shape()[1] != width)
                plane = core::Tensor::empty({height, width}, core::Device::CUDA);
            if (plane.stream() != core::getCurrentCUDAStream())
                plane.set_stream(core::getCurrentCUDAStream());
        }

        void ensure_reduction(MaskPreprocessWorkspace& ws, core::Tensor& scalar) {
            if (!ws.reduce_temp.is_valid() || ws.reduce_temp.device() != core::Device::CUDA ||
                ws.reduce_temp.dtype() != core::DataType::Float32 || ws.reduce_temp.numel() < 1024u)
                ws.reduce_temp = core::Tensor::empty({1024}, core::Device::CUDA);
            if (ws.reduce_temp.stream() != core::getCurrentCUDAStream())
                ws.reduce_temp.set_stream(core::getCurrentCUDAStream());
            if (!scalar.is_valid())
                scalar = core::Tensor::empty({1}, core::Device::CUDA);
            if (scalar.stream() != core::getCurrentCUDAStream())
                scalar.set_stream(core::getCurrentCUDAStream());
        }

        [[nodiscard]] std::pair<size_t, size_t> hw2(const lfs::core::Tensor& t) {
            LFS_ASSERT_MSG(t.is_valid() && t.ndim() == 2, "mask preprocess expects 2D tensor");
            return {t.shape()[0], t.shape()[1]};
        }

        [[nodiscard]] const float* roi_ptr_or_null(const lfs::core::Tensor& roi) {
            if (!roi.is_valid() || roi.numel() == 0) {
                return nullptr;
            }
            LFS_ASSERT_MSG(roi.dtype() == lfs::core::DataType::Float32, "ROI must be Float32");
            return roi.ptr<float>();
        }

    } // namespace

    void MaskPreprocessWorkspace::ensure_size(size_t height, size_t width) {
        if (height && width)
            ensure_plane(photometric_weight, height, width);
    }

    lfs::core::Tensor fuse_photometric_mask_weight(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& user_mask,
        const lfs::core::Tensor& roi_weight,
        const bool segment_and_ignore,
        const bool require_float) {
        if (!user_mask.is_valid() || user_mask.numel() == 0) {
            if (require_float && roi_weight.is_valid() && roi_weight.dtype() != lfs::core::DataType::Float32) {
                return roi_weight.to(lfs::core::DataType::Float32);
            }
            return roi_weight;
        }

        LFS_ASSERT_MSG(user_mask.ndim() == 2, "photometric mask must be 2D");
        LFS_ASSERT_MSG(
            user_mask.device() == lfs::core::Device::CUDA,
            "photometric mask must be CUDA");
        LFS_ASSERT_MSG(
            user_mask.dtype() == lfs::core::DataType::Float32 ||
                user_mask.dtype() == lfs::core::DataType::UInt8 ||
                user_mask.dtype() == lfs::core::DataType::Bool,
            "photometric mask dtype must be Float32, UInt8, or Bool");

        const auto [H, W] = hw2(user_mask);
        if (roi_weight.is_valid()) {
            LFS_ASSERT_MSG(
                roi_weight.ndim() == 2 &&
                    roi_weight.shape()[0] == H &&
                    roi_weight.shape()[1] == W,
                "ROI weight shape must match mask");
            LFS_ASSERT_MSG(
                roi_weight.dtype() == lfs::core::DataType::Float32,
                "ROI weight must be Float32");
        }

        // No user remap + no ROI: return original (UInt8 ok for masked SSIM).
        if (!segment_and_ignore && !roi_weight.is_valid() &&
            (!require_float || user_mask.dtype() == lfs::core::DataType::Float32)) {
            return user_mask;
        }

        ws.ensure_size(H, W);
        const auto mode = segment_and_ignore
                              ? lfs::training::kernels::MaskPhotoMode::SegmentAndIgnore
                              : lfs::training::kernels::MaskPhotoMode::BinaryGt0;
        const float* roi = roi_ptr_or_null(roi_weight);

        if (user_mask.dtype() == lfs::core::DataType::Float32) {
            lfs::training::kernels::launch_fuse_photometric_mask_weight_f32(
                user_mask.ptr<float>(),
                roi,
                ws.photometric_weight.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                mode);
        } else {
            // Bool is stored as uint8 in this codebase for dense masks.
            lfs::training::kernels::launch_fuse_photometric_mask_weight_u8(
                user_mask.ptr<uint8_t>(),
                roi,
                ws.photometric_weight.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                mode);
        }
        return ws.photometric_weight;
    }

    lfs::core::Tensor erode_normal_ignore_halo(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& base_normal_weight,
        const lfs::core::Tensor& user_mask,
        const bool segment_and_ignore,
        const int radius) {
        if (radius <= 0 || !base_normal_weight.is_valid() || base_normal_weight.numel() == 0 ||
            !user_mask.is_valid() || user_mask.numel() == 0) {
            return base_normal_weight;
        }
        LFS_ASSERT_MSG(base_normal_weight.device() == lfs::core::Device::CUDA &&
                           base_normal_weight.dtype() == lfs::core::DataType::Float32 &&
                           base_normal_weight.ndim() == 2,
                       "base_normal_weight must be CUDA 2D Float32");
        LFS_ASSERT_MSG(user_mask.device() == lfs::core::Device::CUDA &&
                           user_mask.ndim() == 2 &&
                           user_mask.shape() == base_normal_weight.shape(),
                       "user_mask must match base_normal_weight shape on CUDA");

        const auto [H, W] = hw2(base_normal_weight);
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        ensure_plane(ws.normal_erode_temp, H, W);
        ensure_plane(ws.normal_weight, H, W);

        const auto base_contig = base_normal_weight.is_contiguous() ? base_normal_weight : base_normal_weight.contiguous();
        const auto mask_contig = user_mask.is_contiguous() ? user_mask : user_mask.contiguous();
        base_contig.sync_to_stream(stream);
        mask_contig.sync_to_stream(stream);

        const auto mode = segment_and_ignore
                              ? lfs::training::kernels::MaskPhotoMode::SegmentAndIgnore
                              : lfs::training::kernels::MaskPhotoMode::BinaryGt0;
        if (mask_contig.dtype() == lfs::core::DataType::Float32) {
            lfs::training::kernels::launch_erode_normal_ignore_halo_f32(
                mask_contig.ptr<float>(),
                base_contig.ptr<float>(),
                ws.normal_erode_temp.ptr<float>(),
                ws.normal_weight.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                radius,
                mode,
                stream);
        } else {
            LFS_ASSERT_MSG(mask_contig.dtype() == lfs::core::DataType::UInt8 ||
                               mask_contig.dtype() == lfs::core::DataType::Bool,
                           "user_mask dtype must be Float32, UInt8, or Bool");
            lfs::training::kernels::launch_erode_normal_ignore_halo_u8(
                mask_contig.ptr<uint8_t>(),
                base_contig.ptr<float>(),
                ws.normal_erode_temp.ptr<float>(),
                ws.normal_weight.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                radius,
                mode,
                stream);
        }
        return ws.normal_weight;
    }

    MaskOpacityPenalty fuse_mask_opacity_penalty(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& alpha,
        const lfs::core::Tensor& mask_raw,
        const lfs::core::Tensor& roi_weight,
        const float power,
        const float scale,
        const bool segment_and_ignore) {
        LFS_ASSERT_MSG(alpha.is_valid() && mask_raw.is_valid(), "opacity penalty inputs");
        LFS_ASSERT_MSG(alpha.dtype() == lfs::core::DataType::Float32, "alpha must be Float32");
        LFS_ASSERT_MSG(alpha.ndim() == 2 && mask_raw.ndim() == 2, "opacity penalty expects 2D");
        LFS_ASSERT_MSG(alpha.shape() == mask_raw.shape(), "alpha/mask shape mismatch");
        LFS_ASSERT_MSG(std::isfinite(scale) && scale >= 0.0f, "scale must be finite >= 0");
        LFS_ASSERT_MSG(std::isfinite(power), "power must be finite");

        const auto [H, W] = hw2(alpha);
        if (roi_weight.is_valid()) {
            LFS_ASSERT_MSG(
                roi_weight.dtype() == lfs::core::DataType::Float32 &&
                    roi_weight.shape() == alpha.shape(),
                "ROI must match alpha");
        }

        ensure_plane(ws.grad_alpha, H, W);
        ensure_reduction(ws, ws.loss_scalar);
        const auto mode = segment_and_ignore
                              ? lfs::training::kernels::MaskOpacityMode::SegmentAndIgnore
                              : lfs::training::kernels::MaskOpacityMode::BinaryGt0;
        const float* roi = roi_ptr_or_null(roi_weight);

        if (mask_raw.dtype() == lfs::core::DataType::Float32) {
            lfs::training::kernels::launch_fuse_mask_opacity_penalty_f32(
                alpha.ptr<float>(),
                mask_raw.ptr<float>(),
                roi,
                ws.grad_alpha.ptr<float>(),
                ws.reduce_temp.ptr<float>(),
                ws.loss_scalar.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                power,
                scale,
                mode);
        } else {
            LFS_ASSERT_MSG(
                mask_raw.dtype() == lfs::core::DataType::UInt8 ||
                    mask_raw.dtype() == lfs::core::DataType::Bool,
                "mask dtype");
            lfs::training::kernels::launch_fuse_mask_opacity_penalty_u8(
                alpha.ptr<float>(),
                mask_raw.ptr<uint8_t>(),
                roi,
                ws.grad_alpha.ptr<float>(),
                ws.reduce_temp.ptr<float>(),
                ws.loss_scalar.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                power,
                scale,
                mode);
        }

        return MaskOpacityPenalty{
            .loss = ws.loss_scalar,
            .grad_alpha = ws.grad_alpha};
    }

    MaskOpacityPenalty fuse_alpha_consistent(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& alpha,
        const lfs::core::Tensor& mask,
        const lfs::core::Tensor& roi_weight,
        const float weight) {
        LFS_ASSERT_MSG(alpha.is_valid() && mask.is_valid(), "alpha consistent inputs");
        LFS_ASSERT_MSG(alpha.dtype() == lfs::core::DataType::Float32, "alpha must be Float32");
        LFS_ASSERT_MSG(alpha.ndim() == 2 && mask.ndim() == 2, "alpha consistent expects 2D");
        LFS_ASSERT_MSG(alpha.shape() == mask.shape(), "alpha/mask shape mismatch");
        LFS_ASSERT_MSG(std::isfinite(weight), "weight must be finite");

        const auto [H, W] = hw2(alpha);
        if (roi_weight.is_valid()) {
            LFS_ASSERT_MSG(
                roi_weight.dtype() == lfs::core::DataType::Float32 &&
                    roi_weight.shape() == alpha.shape(),
                "ROI must match alpha");
        }

        ensure_plane(ws.grad_alpha, H, W);
        ensure_reduction(ws, ws.loss_scalar);
        const float* roi = roi_ptr_or_null(roi_weight);

        if (mask.dtype() == lfs::core::DataType::Float32) {
            lfs::training::kernels::launch_fuse_alpha_consistent_f32(
                alpha.ptr<float>(),
                mask.ptr<float>(),
                roi,
                ws.grad_alpha.ptr<float>(),
                ws.reduce_temp.ptr<float>(),
                ws.loss_scalar.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                weight);
        } else {
            LFS_ASSERT_MSG(
                mask.dtype() == lfs::core::DataType::UInt8 ||
                    mask.dtype() == lfs::core::DataType::Bool,
                "mask dtype");
            lfs::training::kernels::launch_fuse_alpha_consistent_u8(
                alpha.ptr<float>(),
                mask.ptr<uint8_t>(),
                roi,
                ws.grad_alpha.ptr<float>(),
                ws.reduce_temp.ptr<float>(),
                ws.loss_scalar.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                weight);
        }

        return MaskOpacityPenalty{
            .loss = ws.loss_scalar,
            .grad_alpha = ws.grad_alpha};
    }

    lfs::core::Tensor apply_censored_clipping_weight(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& base_weight,
        const lfs::core::Tensor& gt_image) {
        LFS_ASSERT_MSG(gt_image.is_valid() && gt_image.ndim() == 3 && gt_image.shape()[0] == 3,
                       "censored clipping weight expects [3,H,W] GT image");
        LFS_ASSERT_MSG(gt_image.device() == lfs::core::Device::CUDA, "GT image must be CUDA");
        const size_t H = gt_image.shape()[1];
        const size_t W = gt_image.shape()[2];
        ensure_plane(ws.censored_weight, H, W);

        const auto gt_contig = gt_image.is_contiguous() ? gt_image : gt_image.contiguous();
        lfs::core::Tensor base_contig;
        const float* base_f32 = nullptr;
        const uint8_t* base_u8 = nullptr;
        if (base_weight.is_valid() && base_weight.numel() > 0) {
            LFS_ASSERT_MSG(base_weight.ndim() == 2 && base_weight.shape()[0] == H && base_weight.shape()[1] == W,
                           "base_weight shape must match GT spatial dimensions");
            base_contig = base_weight.is_contiguous() ? base_weight : base_weight.contiguous();
            if (base_contig.dtype() == lfs::core::DataType::Float32) {
                base_f32 = base_contig.ptr<float>();
            } else {
                LFS_ASSERT_MSG(base_contig.dtype() == lfs::core::DataType::UInt8 ||
                                   base_contig.dtype() == lfs::core::DataType::Bool,
                               "base_weight dtype must be Float32, UInt8, or Bool");
                base_u8 = base_contig.ptr<uint8_t>();
            }
        }

        if (gt_contig.dtype() == lfs::core::DataType::UInt8) {
            lfs::training::kernels::launch_apply_censored_clipping_weight_u8(
                base_f32, base_u8, gt_contig.ptr<uint8_t>(), ws.censored_weight.ptr<float>(),
                static_cast<int>(H), static_cast<int>(W));
        } else {
            LFS_ASSERT_MSG(gt_contig.dtype() == lfs::core::DataType::Float32,
                           "GT image dtype must be Float32 or UInt8");
            lfs::training::kernels::launch_apply_censored_clipping_weight_f32(
                base_f32, base_u8, gt_contig.ptr<float>(), ws.censored_weight.ptr<float>(),
                static_cast<int>(H), static_cast<int>(W));
        }
        return ws.censored_weight;
    }

    lfs::core::Tensor add_censored_clipping_hinge(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& corrected,
        const lfs::core::Tensor& gt_image,
        const lfs::core::Tensor& base_weight,
        lfs::core::Tensor& grad_corrected,
        const float weight) {
        LFS_ASSERT_MSG(corrected.is_valid() && corrected.device() == lfs::core::Device::CUDA &&
                           corrected.ndim() == 3 && corrected.shape()[0] == 3 &&
                           (corrected.dtype() == lfs::core::DataType::Float32 ||
                            corrected.dtype() == lfs::core::DataType::Float16),
                       "censored clipping hinge expects CUDA [3,H,W] Float32 or Float16 corrected image");
        LFS_ASSERT_MSG(gt_image.is_valid() && gt_image.device() == lfs::core::Device::CUDA &&
                           gt_image.shape() == corrected.shape(),
                       "GT image must be a CUDA tensor matching corrected image shape");
        LFS_ASSERT_MSG(grad_corrected.is_valid() && grad_corrected.device() == lfs::core::Device::CUDA &&
                           grad_corrected.shape() == corrected.shape() &&
                           grad_corrected.dtype() == lfs::core::DataType::Float32,
                       "grad_corrected must be CUDA [3,H,W] Float32");
        (void)grad_corrected.data_ptr();
        LFS_ASSERT_MSG(grad_corrected.is_contiguous(), "grad_corrected must be contiguous [3,H,W] Float32");
        LFS_ASSERT_MSG(std::isfinite(weight) && weight >= 0.0f, "hinge weight must be finite >= 0");

        const size_t H = corrected.shape()[1];
        const size_t W = corrected.shape()[2];
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        ensure_reduction(ws, ws.censored_loss_scalar);

        const auto corr_contig = corrected.contiguous();
        const auto gt_contig = gt_image.contiguous();
        const auto grad_producer_stream = grad_corrected.stream();
        corr_contig.sync_to_stream(stream);
        gt_contig.sync_to_stream(stream);
        grad_corrected.sync_to_stream(stream);
        if (grad_corrected.stream() != stream)
            grad_corrected.set_stream(stream);
        ws.reduce_temp.sync_to_stream(stream);
        if (ws.reduce_temp.stream() != stream)
            ws.reduce_temp.set_stream(stream);
        ws.censored_loss_scalar.sync_to_stream(stream);
        if (ws.censored_loss_scalar.stream() != stream)
            ws.censored_loss_scalar.set_stream(stream);

        lfs::core::Tensor base_contig;
        const float* base_f32 = nullptr;
        const uint8_t* base_u8 = nullptr;
        if (base_weight.is_valid() && base_weight.numel() > 0) {
            LFS_ASSERT_MSG(base_weight.device() == lfs::core::Device::CUDA &&
                               base_weight.ndim() == 2 && base_weight.shape()[0] == H &&
                               base_weight.shape()[1] == W,
                           "base_weight must be a CUDA [H,W] tensor matching image spatial dimensions");
            base_contig = base_weight.contiguous();
            base_contig.sync_to_stream(stream);
            if (base_contig.dtype() == lfs::core::DataType::Float32) {
                base_f32 = base_contig.ptr<float>();
            } else {
                LFS_ASSERT_MSG(base_contig.dtype() == lfs::core::DataType::UInt8 ||
                                   base_contig.dtype() == lfs::core::DataType::Bool,
                               "base_weight dtype must be Float32, UInt8, or Bool");
                base_u8 = base_contig.ptr<uint8_t>();
            }
        }

        const lfs::training::kernels::FloatImageView corr_view(corr_contig);
        if (gt_contig.dtype() == lfs::core::DataType::UInt8) {
            lfs::training::kernels::launch_add_censored_clipping_hinge_u8(
                corr_view, gt_contig.ptr<uint8_t>(), base_f32, base_u8,
                grad_corrected.ptr<float>(), ws.reduce_temp.ptr<float>(), ws.censored_loss_scalar.ptr<float>(),
                static_cast<int>(H), static_cast<int>(W), weight, stream);
        } else {
            LFS_ASSERT_MSG(gt_contig.dtype() == lfs::core::DataType::Float32,
                           "GT image dtype must be Float32 or UInt8");
            lfs::training::kernels::launch_add_censored_clipping_hinge_f32(
                corr_view, gt_contig.ptr<float>(), base_f32, base_u8,
                grad_corrected.ptr<float>(), ws.reduce_temp.ptr<float>(), ws.censored_loss_scalar.ptr<float>(),
                static_cast<int>(H), static_cast<int>(W), weight, stream);
        }
        lfs::training::kernels::record_borrowed_loss_view_use(grad_corrected, stream, grad_producer_stream);
        return ws.censored_loss_scalar;
    }

} // namespace lfs::training::losses
