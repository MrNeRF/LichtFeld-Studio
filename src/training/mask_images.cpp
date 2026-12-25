/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mask_images.hpp"

#include "core/shared_image_ops.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_image.hpp"

#include <stdexcept>

namespace lfs::training {
    namespace {
        [[nodiscard]] const gpu_ops::SharedImageOps& image_ops() {
            const auto* const ops = core::shared_image_ops(core::default_gpu_backend());
            if (!ops || !ops->convert || !ops->resize || !ops->mask)
                throw std::runtime_error("Mask image operations are unavailable on this backend");
            return *ops;
        }
    } // namespace

    core::Tensor normalize_mask_bytes(const core::Tensor& bytes) {
        auto normalized = core::Tensor::empty(bytes.shape(), core::Device::GPU, core::DataType::Float32);
        const std::size_t width = bytes.shape()[bytes.ndim() - 1];
        image_ops().convert(bytes.contiguous(), normalized, gpu_ops::ImageConversion::MaskU8HWToF32HW,
                            bytes.numel() / width, width, 1, {});
        return normalized;
    }

    core::Tensor resize_mask(const core::Tensor& mask, const std::size_t height, const std::size_t width,
                             const core::MaskSampling sampling) {
        const int rows = static_cast<int>(height), columns = static_cast<int>(width);
        return sampling == core::MaskSampling::ThreeClass
                   ? core::resize_three_class_mask(mask, rows, columns, mask.stream())
                   : image_ops().resize(mask, rows, columns, gpu_ops::Resample::LanczosGray, 2);
    }

    void quantize_mask_to_byte_grid(core::Tensor& mask) {
        image_ops().mask(mask, gpu_ops::MaskTransform::QuantizeByteGrid, 0.0f);
    }

} // namespace lfs::training
