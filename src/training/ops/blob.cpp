/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/blob.hpp"
#include "core/assert.hpp"
#include "lfs/training/ops/registry.hpp"
#include <stdexcept>
namespace lfs::training::kernels::blob_seeding {
    namespace {
        const gpu_ops::BlobOps& operations(const core::Tensor& tensor) {
            const auto backend = core::gpu_backend_of(tensor).value_or(core::default_gpu_backend());
            const auto* result = training_ops(backend).blob;
            if (!result)
                throw std::runtime_error(unavailable_training_family(backend, Family::Blob)
                                             .value_or("Blob training ops are unavailable"));
            return *result;
        }
    } // namespace
    ViewPeaks detect_peaks(const core::Tensor& image, int view, DetectionWorkspace& workspace, const core::UndistortParams* lens) {
        const auto& ops = operations(image);
        if (!lens)
            return ops.detect(image, view, workspace);
        if (!ops.detect_lens)
            throw std::runtime_error("Blob seeding needs pinhole cameras or --undistort on this device");
        return ops.detect_lens(image, view, workspace, *lens);
    }
    core::Tensor downsample_rgb(const core::Tensor& image, int factor, DetectionWorkspace& workspace) {
        return operations(image).downsample(image, factor, workspace);
    }
    core::Tensor sweep_peaks(const core::Tensor& peaks, const core::Tensor& views, const core::Tensor& neighbors, const core::Tensor& bitmaps) {
        return operations(peaks).sweep(peaks, views, neighbors, bitmaps);
    }
    std::vector<std::pair<int, int>> collect_void_seed_cells(const core::Tensor& seal, const core::Tensor& alpha,
                                                             const core::Tensor& mask, const core::Tensor& roi,
                                                             const VoidCellQuery& query) {
        if (query.pitch <= 0 || query.width <= 2 * query.pitch || query.height <= 2 * query.pitch)
            return {};
        const auto pixels = static_cast<size_t>(query.width) * query.height;
        const auto is_byte = [](const core::Tensor& tensor) {
            return tensor.dtype() == core::DataType::UInt8 || tensor.dtype() == core::DataType::Bool;
        };
        LFS_ASSERT_MSG(seal.is_valid() && alpha.is_valid() && seal.numel() == pixels && alpha.numel() == pixels &&
                           is_byte(seal) && alpha.dtype() == core::DataType::Float32 &&
                           (!mask.is_valid() || mask.numel() == pixels) && (!roi.is_valid() || roi.numel() == pixels),
                       "Void seeding needs a byte seal, a Float32 alpha and maps of the frame size");
        const auto dense = [](const core::Tensor& map, const core::DataType dtype) {
            return map.is_valid() ? map.to(dtype).contiguous() : core::Tensor{};
        };
        return operations(alpha).void_cells(
            seal.contiguous(), alpha.contiguous(),
            dense(mask, mask.is_valid() && is_byte(mask) ? mask.dtype() : core::DataType::Float32),
            dense(roi, core::DataType::Float32), query);
    }
} // namespace lfs::training::kernels::blob_seeding
