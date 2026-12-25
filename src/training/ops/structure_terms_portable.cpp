/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "structure_terms_portable.hpp"

#include "core/assert.hpp"
#include "program_portable.hpp"
#include "structure_terms_program.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace lfs::training {
    namespace {
        using core::DataType;
        using core::Device;
        using core::Tensor;
        using core::TensorShape;
        using Workspace = kernels::GradientResidualWorkspace;

        const portable::Program program(structure_terms_program_entries);
        constexpr uint32_t kMaxGroups = 1024; // structure_terms.slang's kMaxGroups
        constexpr int kTileX = 32, kTileY = 8;
        constexpr std::array<uint32_t, 3> kTile{kTileX, kTileY, 1}, kSquare{16, 16, 1};

        // Parameters in structure_terms.slang.
        struct Parameters {
            uint64_t image = 0, target = 0, target_bytes = 0, mask = 0, mask_bytes = 0, measure = 0, extra_gradient = 0;
            uint64_t source_p = 0, source_t = 0, source_m = 0;
            uint64_t gradient = 0, partial = 0, totals = 0, loss = 0, output_p = 0, output_t = 0, output_m = 0, average = 0;
            int width = 0, height = 0, fine_width = 0, fine_height = 0;
            uint32_t groups = 0, accumulate = 0;
            float weight = 0, terms = 0;
            uint32_t valid_padding = 0, padding = 0;
        };
        static_assert(sizeof(Parameters) == 184 && offsetof(Parameters, width) == 144);
        using Call = portable::Call<Parameters, 18>;

        // The images of a loss: float render, float or byte photo, both [3, H, W].
        void bind_images(Call& call, const Tensor& image, const Tensor& target) {
            LFS_ASSERT(image.is_valid() && target.is_valid() && image.device() == Device::GPU && image.dtype() == DataType::Float32);
            LFS_ASSERT(image.ndim() == 3 && image.shape()[0] == 3 && image.is_contiguous());
            LFS_ASSERT(target.shape() == image.shape() && target.device() == Device::GPU && target.is_contiguous());
            LFS_ASSERT(target.dtype() == DataType::Float32 || target.dtype() == DataType::UInt8);
            call.values.height = static_cast<int>(image.shape()[1]);
            call.values.width = static_cast<int>(image.shape()[2]);
            LFS_ASSERT(call.values.height > 0 && call.values.width > 0);
            call.read(offsetof(Parameters, image), image);
            call.read(target.dtype() == DataType::UInt8 ? offsetof(Parameters, target_bytes) : offsetof(Parameters, target), target);
        }
        void bind_mask(Call& call, const Tensor& mask, const TensorShape& shape) {
            if (!mask.is_valid())
                return;
            LFS_ASSERT(mask.shape() == shape && mask.device() == Device::GPU && mask.is_contiguous());
            LFS_ASSERT(mask.dtype() == DataType::Float32 || mask.dtype() == DataType::UInt8 || mask.dtype() == DataType::Bool);
            call.read(mask.dtype() == DataType::Float32 ? offsetof(Parameters, mask) : offsetof(Parameters, mask_bytes), mask);
        }
        void bind_measure(Call& call, const Tensor& measure, const TensorShape& shape) {
            if (!measure.is_valid())
                return;
            LFS_ASSERT(measure.shape() == shape && measure.device() == Device::GPU && measure.dtype() == DataType::Float32 && measure.is_contiguous());
            call.read(offsetof(Parameters, measure), measure);
        }
        void check_gradient(const Tensor& gradient, const Tensor& image) {
            LFS_ASSERT(gradient.is_valid() && gradient.shape() == image.shape() && gradient.device() == Device::GPU &&
                       gradient.dtype() == DataType::Float32 && gradient.is_contiguous());
        }
        std::array<uint32_t, 3> tiles_of(const int width, const int height, const int x, const int y) {
            return {static_cast<uint32_t>((width + x - 1) / x), static_cast<uint32_t>((height + y - 1) / y), 1};
        }
        uint32_t sum_groups(const int width, const int height) {
            const auto tiles = tiles_of(width, height, kTileX, kTileY);
            return std::min(tiles[0] * tiles[1], kMaxGroups);
        }

        void measured_photometric_weight(const Tensor& structure, const Tensor& base, const Tensor& measure, Tensor& weight,
                                         const float gain, const bool valid_padding) {
            LFS_ASSERT(structure.device() == Device::GPU && structure.ndim() == 2 && structure.dtype() == DataType::Float32 && structure.is_contiguous());
            LFS_ASSERT(std::isfinite(gain) && gain >= 0.0f && gain <= 4.0f);
            const core::GpuBackendScope scope(portable::backend_of(structure));
            if (!weight.is_valid() || weight.shape() != structure.shape())
                weight = Tensor::empty(structure.shape(), Device::GPU, DataType::Float32);
            Call call;
            call.values.height = static_cast<int>(structure.shape()[0]);
            call.values.width = static_cast<int>(structure.shape()[1]);
            call.values.terms = gain;
            call.values.valid_padding = valid_padding;
            call.read(offsetof(Parameters, image), structure);
            bind_mask(call, base, structure.shape());
            bind_measure(call, measure, structure.shape());
            call.write(offsetof(Parameters, output_m), weight);
            call.run_rows(program, "measured_weight", structure, structure.numel());
        }

        // The loss and, where a gradient is given, that gradient added to it.
        Tensor residual(const Tensor& image, const Tensor& target, const Tensor& mask, const Tensor& measure,
                        const Tensor& extra_gradient, Tensor* const gradient, const float weight, Workspace& workspace) {
            if (weight == 0.0f) {
                if (gradient && extra_gradient.is_valid())
                    gradient->add_(extra_gradient);
                return {};
            }
            LFS_ASSERT(std::isfinite(weight) && weight > 0.0f && weight <= 8.0f);
            Call forward;
            bind_images(forward, image, target);
            const TensorShape plane{image.shape()[1], image.shape()[2]};
            bind_mask(forward, mask, plane);
            bind_measure(forward, measure, plane);
            workspace.ensure_allocated();
            const int width = forward.values.width, height = forward.values.height;
            const uint32_t groups = sum_groups(width, height);
            forward.values.groups = groups;
            Call backward = forward;
            forward.write(offsetof(Parameters, partial), workspace.partial);
            forward.run(program, "residual_forward", image, {groups, 1, 1});

            Call reduce;
            reduce.values.groups = groups;
            reduce.values.weight = weight;
            reduce.values.terms = 2.0f;
            reduce.write(offsetof(Parameters, partial), workspace.partial);
            reduce.write(offsetof(Parameters, totals), workspace.totals);
            reduce.write(offsetof(Parameters, loss), workspace.loss);
            reduce.run(program, "reduce", image, {1, 1, 1});
            if (!gradient)
                return workspace.loss;

            check_gradient(*gradient, image);
            if (extra_gradient.is_valid()) {
                check_gradient(extra_gradient, image);
                backward.read(offsetof(Parameters, extra_gradient), extra_gradient);
            }
            backward.write(offsetof(Parameters, totals), workspace.totals);
            backward.write(offsetof(Parameters, gradient), *gradient);
            backward.run(program, "residual_backward", image, tiles_of(width, height, kTileX, kTileY), kTile);
            return workspace.loss;
        }
        Tensor measured_gradient_residual(const Tensor& image, const Tensor& target, const Tensor& mask, const Tensor& measure,
                                          const Tensor& extra_gradient, Tensor& gradient, const float weight, Workspace& workspace) {
            return residual(image, target, mask, measure, extra_gradient, &gradient, weight, workspace);
        }
        Tensor gradient_residual_value(const Tensor& image, const Tensor& target, const Tensor& mask, const float weight, Workspace& workspace) {
            return residual(image, target, mask, {}, {}, nullptr, weight, workspace);
        }

        Tensor haar_detail(const Tensor& image, const Tensor& target, const Tensor& mask, const Tensor& measure, Tensor& gradient,
                           const float weight, Workspace& workspace) {
            if (!(weight > 0.0f) || !image.is_valid() || !target.is_valid() || !gradient.is_valid())
                return {};
            Call first;
            bind_images(first, image, target);
            check_gradient(gradient, image);
            const int height = first.values.height, width = first.values.width;
            const int heights[2] = {height / 2, height / 4}, widths[2] = {width / 2, width / 4};
            if (heights[0] < 4 || widths[0] < 4)
                return {};
            const TensorShape plane{image.shape()[1], image.shape()[2]};
            const Tensor pixel_mask = mask.is_valid() && mask.numel() == plane.elements() ? mask.reshape(plane) : Tensor{};
            const Tensor pixel_measure = measure.is_valid() && measure.numel() == plane.elements() ? measure.reshape(plane) : Tensor{};
            bind_mask(first, pixel_mask, plane);
            bind_measure(first, pixel_measure, plane);
            const bool weighted = pixel_mask.is_valid() || pixel_measure.is_valid();
            const int levels = heights[1] >= 4 && widths[1] >= 4 ? 2 : 1;

            workspace.ensure_allocated();
            const core::GpuBackendScope scope(portable::backend_of(image));
            const auto ensure = [&](Tensor& tensor, const TensorShape& shape) {
                if (!tensor.is_valid() || tensor.shape() != shape)
                    tensor = Tensor::empty(shape, Device::GPU, DataType::Float32);
            };
            ensure(workspace.haar_loss, {1});
            for (int level = 0; level < levels; ++level) {
                const auto h = static_cast<size_t>(heights[level]), w = static_cast<size_t>(widths[level]);
                ensure(workspace.haar_p[level], {4, h, w});
                ensure(workspace.haar_t[level], {4, h, w});
                if (weighted)
                    ensure(workspace.haar_m[level], {h, w});
            }
            const auto level_call = [&](Call& call, const int level) {
                call.values.height = heights[level];
                call.values.width = widths[level];
                call.values.fine_height = level == 0 ? height : heights[level - 1];
                call.values.fine_width = level == 0 ? width : widths[level - 1];
            };
            const auto transform = [&](Call& call, const char* const function, const int level) {
                level_call(call, level);
                call.write(offsetof(Parameters, output_p), workspace.haar_p[level]);
                call.write(offsetof(Parameters, output_t), workspace.haar_t[level]);
                if (weighted)
                    call.write(offsetof(Parameters, output_m), workspace.haar_m[level]);
                call.run(program, function, image, tiles_of(widths[level], heights[level], 16, 16), kSquare);
            };
            const auto bind_level = [&](Call& call, const int level) {
                call.read(offsetof(Parameters, source_p), workspace.haar_p[level]);
                call.read(offsetof(Parameters, source_t), workspace.haar_t[level]);
                if (weighted)
                    call.read(offsetof(Parameters, source_m), workspace.haar_m[level]);
            };
            transform(first, "haar_from_image", 0);
            if (levels == 2) {
                Call second;
                bind_level(second, 0);
                transform(second, "haar_from_level", 1);
                // The coarse level leaves the last row and column of an odd size untouched.
                ensure(workspace.haar_gll, {static_cast<size_t>(heights[0]), static_cast<size_t>(widths[0])});
                workspace.haar_gll.zero_();
            }
            constexpr float kLevelWeights[2] = {1.0f, 0.6f};
            for (int level = levels - 1; level >= 0; --level) {
                const uint32_t groups = sum_groups(widths[level], heights[level]);
                Call forward;
                level_call(forward, level);
                bind_level(forward, level);
                forward.values.groups = groups;
                forward.write(offsetof(Parameters, partial), workspace.partial);
                forward.run(program, "haar_forward", image, {groups, 1, 1});

                Call reduce;
                reduce.values.groups = groups;
                reduce.values.weight = weight * kLevelWeights[level];
                reduce.values.terms = 3.0f;
                reduce.values.accumulate = level != levels - 1;
                reduce.write(offsetof(Parameters, partial), workspace.partial);
                reduce.write(offsetof(Parameters, totals), workspace.totals);
                reduce.write(offsetof(Parameters, loss), workspace.haar_loss);
                reduce.run(program, "reduce", image, {1, 1, 1});

                Call backward;
                level_call(backward, level);
                bind_level(backward, level);
                backward.write(offsetof(Parameters, totals), workspace.totals);
                if (levels == 2)
                    backward.write(offsetof(Parameters, average), workspace.haar_gll);
                if (level == 0)
                    backward.write(offsetof(Parameters, gradient), gradient);
                backward.run(program, "haar_backward", image, tiles_of(widths[level], heights[level], kTileX, kTileY), kTile);
            }
            return workspace.haar_loss;
        }

        void contrast_deficit(const Tensor& image, const Tensor& target, const Tensor& valid_mask, Tensor& error_map, const float weight) {
            if (!(weight > 0.0f) || !image.is_valid() || !target.is_valid() || !error_map.is_valid())
                return;
            if (image.ndim() != 3 || image.shape()[0] != 3 || target.shape() != image.shape())
                return;
            const TensorShape plane{image.shape()[1], image.shape()[2]};
            if (plane[0] < 10 || plane[1] < 10 || error_map.numel() != plane.elements())
                return;
            LFS_ASSERT(error_map.device() == Device::GPU && error_map.dtype() == DataType::Float32 && error_map.is_contiguous());
            const Tensor render = image.contiguous(), photo = target.contiguous();
            const Tensor mask = valid_mask.is_valid() && valid_mask.numel() == plane.elements() ? valid_mask.contiguous().reshape(plane) : Tensor{};
            Call call;
            bind_images(call, render, photo);
            bind_mask(call, mask, plane);
            call.values.weight = weight;
            call.write(offsetof(Parameters, output_m), error_map);
            call.run(program, "contrast_deficit", render, tiles_of(call.values.width, call.values.height, 16, 16), kSquare);
        }
    } // namespace

    void add_portable_structure_terms(gpu_ops::StructureOps& ops) {
        ops.measured_photometric_weight = measured_photometric_weight;
        ops.measured_gradient_residual = measured_gradient_residual;
        ops.gradient_residual_value = gradient_residual_value;
        ops.haar_detail = haar_detail;
        ops.contrast_deficit = contrast_deficit;
    }

} // namespace lfs::training
