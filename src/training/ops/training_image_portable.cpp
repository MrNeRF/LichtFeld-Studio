/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training_image_portable.hpp"

#include "camera_loss_program.hpp"
#include "coarse_downsample_program.hpp"
#include "core/assert.hpp"
#include "program_portable.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <limits>

namespace lfs::training {
    namespace {
        using core::DataType;
        using gpu_ops::DownsampleKind;
        using gpu_ops::Tensor;

        const portable::Program downsample_program(coarse_downsample_program_entries);
        const portable::Program camera_loss_program(camera_loss_program_entries);

        // Parameters in coarse_downsample.slang.
        struct DownsampleParameters {
            uint64_t source = 0, destination = 0, source_bytes = 0, destination_bytes = 0;
            int source_height = 0, source_width = 0, height = 0, width = 0;
            float scale_y = 0, scale_x = 0;
            uint32_t exact = 0, padding = 0;
        };
        static_assert(sizeof(DownsampleParameters) == 64 && offsetof(DownsampleParameters, source_height) == 32);

        // Parameters in camera_loss.slang.
        struct CameraLossParameters {
            uint64_t total_loss = 0, image_loss = 0, mask_penalty = 0, records = 0;
            uint32_t slot = 0, count = 0;
            float ema = 0, fast = 0, slow = 0;
            uint32_t padding = 0;
        };
        static_assert(sizeof(CameraLossParameters) == 56 && offsetof(CameraLossParameters, slot) == 32);

        int extent(const size_t value) {
            LFS_ASSERT_MSG(value > 0 && value <= static_cast<size_t>(std::numeric_limits<int>::max()),
                           std::format("Image side {} is outside 1..INT_MAX", value));
            return static_cast<int>(value);
        }
    } // namespace

    void portable_downsample(const Tensor& source, Tensor& destination, const DownsampleKind kind) {
        const auto& from = source.shape();
        const auto& to = destination.shape();
        const size_t rank = from.rank();
        LFS_ASSERT_MSG(rank >= 2 && to.rank() == rank, "Downsampling needs [..., height, width] on both sides");
        for (size_t d = 0; d + 2 < rank; ++d)
            LFS_ASSERT_MSG(from[d] == to[d], "Downsampling needs the same planes on both sides");
        const auto type = source.dtype();
        LFS_ASSERT_MSG(destination.dtype() == type && destination.is_contiguous(),
                       "Downsampling needs a contiguous destination of the source's type");
        const bool bytes = type == DataType::UInt8 || type == DataType::Bool;
        LFS_ASSERT_MSG(type == DataType::Float32 ||
                           (bytes && kind == DownsampleKind::Mask) ||
                           (type == DataType::UInt8 && kind == DownsampleKind::Color),
                       "Downsampling got an unsupported type for this kind of image");

        const auto pixels = source.is_contiguous() ? source : source.contiguous();
        portable::Call<DownsampleParameters, 4> call;
        auto& p = call.values;
        p.source_height = extent(from[rank - 2]);
        p.source_width = extent(from[rank - 1]);
        p.height = extent(to[rank - 2]);
        p.width = extent(to[rank - 1]);
        p.scale_y = static_cast<float>(p.source_height) / static_cast<float>(p.height);
        p.scale_x = static_cast<float>(p.source_width) / static_cast<float>(p.width);
        for (const int factor : {2, 4})
            if (p.source_height == p.height * factor && p.source_width == p.width * factor && kind != DownsampleKind::Depth)
                p.exact = static_cast<uint32_t>(factor);
        call.read(bytes ? offsetof(DownsampleParameters, source_bytes) : offsetof(DownsampleParameters, source), pixels);
        call.write(bytes ? offsetof(DownsampleParameters, destination_bytes) : offsetof(DownsampleParameters, destination), destination);

        size_t planes = destination.numel() / (to[rank - 2] * to[rank - 1]);
        const char* function = "average_float";
        if (kind == DownsampleKind::Mask)
            function = type == DataType::Bool    ? "minimum_bool"
                       : type == DataType::UInt8 ? "minimum_bytes"
                                                 : "minimum_float";
        else if (type == DataType::UInt8)
            function = "average_bytes";
        else if (kind == DownsampleKind::Depth)
            function = "average_depth";
        else if (kind == DownsampleKind::Normal) {
            LFS_ASSERT_MSG(planes == 3, "Normals need three planes");
            function = "average_normals";
            planes = 1;
        }
        call.run(downsample_program, function, destination,
                 {core::GpuKernelModule::groups_for(to[rank - 1], 16), core::GpuKernelModule::groups_for(to[rank - 2], 16),
                  static_cast<uint32_t>(planes)},
                 {16, 16, 1});
    }

    void portable_camera_loss(const Tensor& total_loss, const Tensor& image_loss, const Tensor& mask_penalty,
                              Tensor& records, const gpu_ops::CameraLossUpdate& update) {
        constexpr size_t record = gpu_ops::CameraLossUpdate::kRecordBytes;
        portable::require(total_loss, 1, DataType::Float32, "Camera total loss");
        portable::require_optional(image_loss, 1, DataType::Float32, "Camera image loss");
        portable::require_optional(mask_penalty, 1, DataType::Float32, "Camera mask penalty");
        portable::require(records, record, DataType::UInt8, "Camera loss records");
        LFS_ASSERT_MSG(update.slot >= 0 && (static_cast<size_t>(update.slot) + 1) * record <= records.numel(),
                       std::format("Camera slot {} is outside {} bytes of loss records", update.slot, records.numel()));
        portable::Call<CameraLossParameters, 4> call;
        call.values.slot = static_cast<uint32_t>(update.slot);
        call.values.ema = update.ema;
        call.values.fast = update.fast;
        call.values.slow = update.slow;
        call.read(offsetof(CameraLossParameters, total_loss), total_loss);
        call.read(offsetof(CameraLossParameters, image_loss), image_loss);
        call.read(offsetof(CameraLossParameters, mask_penalty), mask_penalty);
        call.write(offsetof(CameraLossParameters, records), records);
        call.run(camera_loss_program, "update", records, {1, 1, 1}, {1, 1, 1});
    }

    void portable_reset_camera_loss_trends(Tensor& records) {
        if (!records.is_valid() || records.numel() == 0)
            return;
        constexpr size_t record = gpu_ops::CameraLossUpdate::kRecordBytes;
        LFS_ASSERT_MSG(records.numel() % record == 0, "Camera loss records have a partial record");
        portable::require(records, record, DataType::UInt8, "Camera loss records");
        const size_t views = records.numel() / record;
        portable::Call<CameraLossParameters, 4> call;
        call.values.count = portable::rows32(views, "Camera loss records");
        call.write(offsetof(CameraLossParameters, records), records);
        call.run_rows(camera_loss_program, "reset_trends", records, views);
    }
} // namespace lfs::training
