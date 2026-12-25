/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mask_loss.hpp"

#include "core/assert.hpp"
#include "lfs/training/ops/registry.hpp"

#include <cmath>

namespace lfs::training::losses {

    namespace {
        void ensure_plane(core::Tensor& plane, size_t height, size_t width) {
            if (!plane.is_valid() || plane.shape()[0] != height || plane.shape()[1] != width)
                plane = core::Tensor::empty({height, width}, core::Device::GPU);
        }

        void ensure_reduction(MaskPreprocessWorkspace& ws, core::Tensor& scalar) {
            if (!ws.reduce_temp.is_valid())
                ws.reduce_temp = core::Tensor::empty({1024}, core::Device::GPU);
            if (!scalar.is_valid())
                scalar = core::Tensor::empty({1}, core::Device::GPU);
        }

        void require_base_weight(const core::Tensor& base_weight, const size_t height, const size_t width) {
            if (!base_weight.is_valid() || base_weight.numel() == 0)
                return;
            LFS_ASSERT_MSG(base_weight.device() == core::Device::GPU && base_weight.ndim() == 2 &&
                               base_weight.shape()[0] == height && base_weight.shape()[1] == width,
                           "base_weight must be a GPU [H,W] tensor matching image spatial dimensions");
            LFS_ASSERT_MSG(base_weight.dtype() == core::DataType::Float32 || base_weight.dtype() == core::DataType::UInt8 ||
                               base_weight.dtype() == core::DataType::Bool,
                           "base_weight dtype must be Float32, UInt8, or Bool");
        }

        [[nodiscard]] std::pair<size_t, size_t> hw2(const lfs::core::Tensor& t) {
            LFS_ASSERT_MSG(t.is_valid() && t.ndim() == 2, "mask preprocess expects 2D tensor");
            return {t.shape()[0], t.shape()[1]};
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
            user_mask.device() == lfs::core::Device::GPU,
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
                              ? lfs::gpu_ops::MaskPhotoMode::SegmentAndIgnore
                              : lfs::gpu_ops::MaskPhotoMode::BinaryGt0;
        training_ops(core::default_gpu_backend()).masks->photometric_weight(user_mask, roi_weight, ws.photometric_weight, mode);
        return ws.photometric_weight;
    }

    void zero_where_unweighted(lfs::core::Tensor& values, const lfs::core::Tensor& mask,
                               const bool segment_and_ignore) {
        LFS_ASSERT_MSG(values.is_valid() && mask.is_valid() && values.ndim() == 2 && values.shape() == mask.shape(),
                       "photometric mask must match the zeroed map");
        const auto& ops = *training_ops(core::default_gpu_backend()).masks;
        const auto mode = segment_and_ignore ? lfs::gpu_ops::MaskPhotoMode::SegmentAndIgnore
                                             : lfs::gpu_ops::MaskPhotoMode::BinaryGt0;
        if (ops.zero_unweighted) {
            ops.zero_unweighted(values, mask, mode);
            return;
        }
        auto weight = core::Tensor::empty(mask.shape(), core::Device::GPU, core::DataType::Float32);
        ops.photometric_weight(mask, {}, weight, mode);
        values.mul_(weight.gt(0.0f).to(core::DataType::Float32));
    }

    void compute_edge_weight_map(const lfs::core::Tensor& image,
                                 const lfs::core::Tensor& mask,
                                 const bool segment_and_ignore,
                                 lfs::core::Tensor& edges,
                                 const bool normalize_median) {
        const auto& ops = training_ops(core::default_gpu_backend());
        core::Tensor photometric_weight;
        if (mask.is_valid() && mask.numel() > 0) {
            const auto mask_2d = mask.ndim() == 3 ? mask.squeeze(0) : mask;
            LFS_ASSERT_MSG(mask_2d.shape() == edges.shape(), "edge mask must match the image");
            photometric_weight = core::Tensor::empty(edges.shape(), core::Device::GPU, core::DataType::Float32);
            ops.masks->photometric_weight(mask_2d, {}, photometric_weight,
                                          segment_and_ignore ? gpu_ops::MaskPhotoMode::SegmentAndIgnore
                                                             : gpu_ops::MaskPhotoMode::BinaryGt0);
        }
        ops.training_image->canny(image, photometric_weight, edges);
        if (normalize_median)
            ops.refine->normalize_positive_median(edges);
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
        LFS_ASSERT_MSG(base_normal_weight.device() == lfs::core::Device::GPU &&
                           base_normal_weight.dtype() == lfs::core::DataType::Float32 &&
                           base_normal_weight.ndim() == 2,
                       "base_normal_weight must be a GPU 2D Float32 tensor");
        LFS_ASSERT_MSG(user_mask.device() == lfs::core::Device::GPU &&
                           user_mask.ndim() == 2 &&
                           user_mask.shape() == base_normal_weight.shape(),
                       "user_mask must match the base_normal_weight shape on the GPU");
        LFS_ASSERT_MSG(user_mask.dtype() == lfs::core::DataType::Float32 ||
                           user_mask.dtype() == lfs::core::DataType::UInt8 ||
                           user_mask.dtype() == lfs::core::DataType::Bool,
                       "user_mask dtype must be Float32, UInt8, or Bool");

        const auto [H, W] = hw2(base_normal_weight);
        ensure_plane(ws.normal_erode_temp, H, W);
        ensure_plane(ws.normal_weight, H, W);
        const auto erode = training_ops(core::default_gpu_backend()).masks->erode_ignore_halo;
        LFS_ASSERT_MSG(erode, "This backend has no ignore halo erosion");
        erode(base_normal_weight, user_mask, ws.normal_erode_temp, ws.normal_weight, radius,
              segment_and_ignore ? gpu_ops::MaskPhotoMode::SegmentAndIgnore : gpu_ops::MaskPhotoMode::BinaryGt0);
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
                              ? lfs::gpu_ops::MaskOpacityMode::SegmentAndIgnore
                              : lfs::gpu_ops::MaskOpacityMode::BinaryGt0;
        training_ops(core::default_gpu_backend()).masks->opacity_penalty(alpha, mask_raw, roi_weight, ws.grad_alpha, ws.reduce_temp, ws.loss_scalar, mode, power, scale);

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
        training_ops(core::default_gpu_backend()).masks->alpha_consistency(alpha, mask, roi_weight, ws.grad_alpha, ws.reduce_temp, ws.loss_scalar, weight);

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
        LFS_ASSERT_MSG(gt_image.device() == lfs::core::Device::GPU, "GT image must be CUDA");
        const size_t H = gt_image.shape()[1];
        const size_t W = gt_image.shape()[2];
        LFS_ASSERT_MSG(gt_image.dtype() == lfs::core::DataType::UInt8 || gt_image.dtype() == lfs::core::DataType::Float32,
                       "GT image dtype must be Float32 or UInt8");
        require_base_weight(base_weight, H, W);
        const auto apply = training_ops(core::default_gpu_backend()).masks->censored_clipping_weight;
        LFS_ASSERT_MSG(apply != nullptr, "censored clipping weights are not available on this GPU backend");
        ensure_plane(ws.censored_weight, H, W);
        apply(base_weight, gt_image, ws.censored_weight);
        return ws.censored_weight;
    }

    lfs::core::Tensor add_censored_clipping_hinge(
        MaskPreprocessWorkspace& ws,
        const lfs::core::Tensor& corrected,
        const lfs::core::Tensor& gt_image,
        const lfs::core::Tensor& base_weight,
        lfs::core::Tensor& grad_corrected,
        const float weight) {
        LFS_ASSERT_MSG(corrected.is_valid() && corrected.device() == lfs::core::Device::GPU &&
                           corrected.ndim() == 3 && corrected.shape()[0] == 3 &&
                           (corrected.dtype() == lfs::core::DataType::Float32 ||
                            corrected.dtype() == lfs::core::DataType::Float16),
                       "censored clipping hinge expects CUDA [3,H,W] Float32 or Float16 corrected image");
        LFS_ASSERT_MSG(gt_image.is_valid() && gt_image.device() == lfs::core::Device::GPU &&
                           gt_image.shape() == corrected.shape(),
                       "GT image must be a CUDA tensor matching corrected image shape");
        LFS_ASSERT_MSG(grad_corrected.is_valid() && grad_corrected.device() == lfs::core::Device::GPU &&
                           grad_corrected.shape() == corrected.shape() &&
                           grad_corrected.dtype() == lfs::core::DataType::Float32,
                       "grad_corrected must be CUDA [3,H,W] Float32");
        (void)grad_corrected.data_ptr();
        LFS_ASSERT_MSG(grad_corrected.is_contiguous(), "grad_corrected must be contiguous [3,H,W] Float32");
        LFS_ASSERT_MSG(std::isfinite(weight) && weight >= 0.0f, "hinge weight must be finite >= 0");

        const size_t H = corrected.shape()[1];
        const size_t W = corrected.shape()[2];
        LFS_ASSERT_MSG(gt_image.dtype() == lfs::core::DataType::UInt8 || gt_image.dtype() == lfs::core::DataType::Float32,
                       "GT image dtype must be Float32 or UInt8");
        require_base_weight(base_weight, H, W);
        const auto add_hinge = training_ops(core::default_gpu_backend()).masks->censored_clipping_hinge;
        LFS_ASSERT_MSG(add_hinge != nullptr, "the censored clipping hinge is not available on this GPU backend");
        ensure_reduction(ws, ws.censored_loss_scalar);
        add_hinge(corrected, gt_image, base_weight, grad_corrected, ws.reduce_temp, ws.censored_loss_scalar, weight);
        return ws.censored_loss_scalar;
    }

} // namespace lfs::training::losses
