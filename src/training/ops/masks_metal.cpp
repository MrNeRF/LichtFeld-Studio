/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Metal MaskOps; see ops/masks_cuda.cpp for the reference behaviour.

#include "metal_families.hpp"
#include "metal_kernels.hpp"

#include "core/assert.hpp"
#include "lfs/training/ops/masks.hpp"
#include "mesh_mask_camera.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>

namespace lfs::training {
    namespace {
        using namespace lfs::gpu_ops;
        namespace mk = metal;

        constexpr uint32_t kMaxGroups = 1024;

        struct MaskParams {
            uint64_t alpha, mask, roi, out, partials;
            uint32_t count, mask_bytes, has_roi, mode;
            float power, grad_scale, keep_min, segment_min;
        };

        struct ErodeParams {
            uint64_t mask, weight, temp, out;
            uint32_t width, height, radius, mask_bytes, mode;
            float segment_min;
        };
        static_assert(sizeof(ErodeParams) == 56);

        struct ImageParams {
            uint64_t image, base, corrected, out, partials;
            uint32_t count, image_bytes, base_bytes, corrected_half;
            float grad_scale;
            uint32_t unused;
        };
        static_assert(sizeof(ImageParams) == 64);

        struct TransmittanceParams {
            uint64_t image, alpha, support, out;
            uint32_t count, image_bytes, accumulate;
            float weight;
            std::array<float, 3> background;
            uint32_t unused;
        };
        static_assert(sizeof(TransmittanceParams) == 64);

        struct ReduceParams {
            uint64_t partials, result, mask_sum;
            uint32_t count, masked;
            float channels, scale, divisor, offset;
            float denominator = 0.f;
        };

        struct MeshCoverageParams {
            uint64_t vertices, indices, samples, large_faces, counters, mask;
            int32_t vertex_count, face_count;
            float z_near;
            int32_t padding;
            MeshMaskCameraBlock camera;
        };
        static_assert(offsetof(MeshCoverageParams, camera) == 64);

        bool has_roi(In roi) { return roi.is_valid() && roi.numel() > 0; }

        MaskParams params_for(In alpha, In mask, In roi, Out out, Out partials, const uint32_t mode) {
            LFS_ASSERT_MSG(mask.ndim() == 2, std::format("mask ops expect a 2D mask (shape={})", mask.shape().str()));
            const size_t count = mask.shape()[0] * mask.shape()[1];
            LFS_ASSERT_MSG(count <= UINT32_MAX, std::format("mask ops support at most 2^32-1 pixels (count={})", count));
            const bool bytes = mask.dtype() == core::DataType::UInt8 || mask.dtype() == core::DataType::Bool;
            LFS_ASSERT_MSG(bytes || mask.dtype() == core::DataType::Float32,
                           std::format("mask dtype must be Float32, UInt8 or Bool (dtype={})", static_cast<int>(mask.dtype())));
            return {.alpha = mk::address(alpha),
                    .mask = mk::address(mask),
                    .roi = has_roi(roi) ? mk::address(roi) : 0,
                    .out = mk::address(out),
                    .partials = mk::address(partials),
                    .count = static_cast<uint32_t>(count),
                    .mask_bytes = bytes ? 1u : 0u,
                    .has_roi = has_roi(roi) ? 1u : 0u,
                    .mode = mode,
                    .keep_min = kernels::kMaskKeepMin,
                    .segment_min = kernels::kMaskSegmentMin};
        }

        uint32_t reduce_groups(const uint32_t count) { return std::min<uint32_t>((count + 255) / 256, kMaxGroups); }

        // loss = scale * (sum / count)
        void finish(Out partials, const uint32_t groups, Out loss, const float scale, const uint32_t count) {
            const ReduceParams params{mk::address(partials), mk::address(loss), 0, groups, 0, 0.f, scale,
                                      static_cast<float>(count), 0.f};
            mk::launch("loss_reduce_final", params, {&partials, &loss}, 1, kMaxGroups);
        }

        void photometric_weight(In mask, In roi, Out weight, MaskPhotoMode mode) {
            const Tensor none;
            Tensor unused;
            const MaskParams params = params_for(none, mask, roi, weight, unused, static_cast<uint32_t>(mode));
            if (params.count == 0)
                return;
            mk::launch_items("mask_photometric_weight", params, {&mask, &roi, &weight}, params.count);
        }

        void opacity_penalty(In alpha, In mask, In roi, Out grad_alpha, Out reduction_temp, Out loss,
                             MaskOpacityMode mode, float power, float scale) {
            MaskParams params = params_for(alpha, mask, roi, grad_alpha, reduction_temp, static_cast<uint32_t>(mode));
            if (params.count == 0)
                return;
            if (scale == 0.0f) {
                // Still zero grads for a clean steady state.
                grad_alpha.zero_();
                loss.zero_();
                return;
            }
            const uint32_t groups = reduce_groups(params.count);
            params.power = power;
            params.grad_scale = scale / static_cast<float>(params.count);
            mk::launch("mask_opacity_penalty", params, {&alpha, &mask, &roi, &grad_alpha, &reduction_temp}, groups);
            finish(reduction_temp, groups, loss, scale, params.count);
        }

        void alpha_consistency(In alpha, In mask, In roi, Out grad_alpha, Out reduction_temp, Out loss, float weight) {
            MaskParams params = params_for(alpha, mask, roi, grad_alpha, reduction_temp, 0);
            if (params.count == 0)
                return;
            const uint32_t groups = reduce_groups(params.count);
            params.grad_scale = weight / static_cast<float>(params.count);
            mk::launch("mask_alpha_consistency", params, {&alpha, &mask, &roi, &grad_alpha, &reduction_temp}, groups);
            finish(reduction_temp, groups, loss, weight, params.count);
        }

        core::Tensor mesh_coverage(In vertices, In indices, const MeshMaskCamera& camera, In samples,
                                   const core::UndistortParams* distortion, const float z_near) {
            const core::Tensor* const sample_map = distortion ? &samples : nullptr;
            validate_mesh_coverage(vertices, indices, camera, sample_map, distortion, z_near);
            auto mask = core::Tensor::zeros({static_cast<size_t>(camera.height), static_cast<size_t>(camera.width)},
                                            core::Device::GPU, core::DataType::UInt8);
            const auto face_count = static_cast<uint32_t>(indices.shape()[0]);
            if (face_count == 0)
                return mask;
            const auto input_vertices = vertices.contiguous();
            const auto input_indices = indices.contiguous();
            const auto input_samples = sample_map ? sample_map->contiguous() : core::Tensor{};
            auto large_faces = core::Tensor::empty({face_count}, core::Device::GPU, core::DataType::Int32);
            auto counters = core::Tensor::zeros({size_t{2}}, core::Device::GPU, core::DataType::Int32);
            const MeshCoverageParams params{
                .vertices = mk::address(input_vertices),
                .indices = mk::address(input_indices),
                .samples = sample_map ? mk::address(input_samples) : 0,
                .large_faces = mk::address(large_faces),
                .counters = mk::address(counters),
                .mask = mk::address(mask),
                .vertex_count = static_cast<int32_t>(input_vertices.shape()[0]),
                .face_count = static_cast<int32_t>(face_count),
                .z_near = z_near,
                .padding = 0,
                .camera = pack_mesh_mask_camera(camera, sample_map, distortion)};
            const uint32_t prepare_groups =
                std::min(kMeshMaskMaxPrepareGroups,
                         (face_count + kMeshMaskThreads - 1) / kMeshMaskThreads);
            mk::launch("mesh_coverage_prepare", params,
                       {&input_vertices, &input_indices, &input_samples, &large_faces, &counters, &mask},
                       prepare_groups, kMeshMaskThreads);
            mk::launch("mesh_coverage_large", params,
                       {&input_vertices, &input_indices, &input_samples, &large_faces, &counters, &mask},
                       std::min(kMeshMaskMaxLargeGroups, face_count), kMeshMaskThreads);
            return mask;
        }
        core::Tensor point_coverage(In means, const MeshMaskCamera& camera, int radius,
                                    const core::UndistortParams* distortion) {
            auto mask = core::Tensor::zeros({static_cast<size_t>(camera.height), static_cast<size_t>(camera.width)}, core::Device::GPU, core::DataType::UInt8);
            if (means.shape()[0] == 0)
                return mask;
            const auto points = means.contiguous();
            const MeshCoverageParams params{.vertices = mk::address(points), .mask = mk::address(mask), .vertex_count = static_cast<int32_t>(points.shape()[0]), .padding = radius, .camera = pack_mesh_mask_camera(camera, nullptr, distortion)};
            mk::launch_items("point_coverage", params, {&points, &mask}, points.shape()[0]);
            return mask;
        }

        void zero_unweighted(Out values, In mask, const MaskPhotoMode mode) {
            const Tensor none, mask_c = mask.contiguous();
            Tensor unused;
            const MaskParams params = params_for(none, mask_c, none, values, unused, static_cast<uint32_t>(mode));
            if (params.count == 0)
                return;
            mk::launch_items("mask_zero_unweighted", params, {&mask_c, &values}, params.count);
        }

        // Bytes hold UInt8 or Bool; anything but them and floats is a caller error.
        uint32_t byte_values(In tensor, const char* const what) {
            const bool bytes = tensor.dtype() == core::DataType::UInt8 || tensor.dtype() == core::DataType::Bool;
            LFS_ASSERT_MSG(bytes || tensor.dtype() == core::DataType::Float32,
                           std::format("{} must be Float32, UInt8 or Bool (dtype={})", what, static_cast<int>(tensor.dtype())));
            return bytes ? 1u : 0u;
        }

        void erode_ignore_halo(In weight, In mask, Out temp, Out out, const int radius, const MaskPhotoMode mode) {
            LFS_ASSERT_MSG(mask.ndim() == 2, std::format("mask ops expect a 2D mask (shape={})", mask.shape().str()));
            if (mask.numel() == 0 || radius <= 0)
                return;
            const Tensor mask_c = mask.contiguous(), weight_c = weight.contiguous();
            const uint32_t pixels = mk::count32(mask.numel(), "mask pixel");
            const ErodeParams params{.mask = mk::address(mask_c),
                                     .weight = mk::address(weight_c),
                                     .temp = mk::address(temp),
                                     .out = mk::address(out),
                                     .width = static_cast<uint32_t>(mask.shape()[1]),
                                     .height = static_cast<uint32_t>(mask.shape()[0]),
                                     .radius = static_cast<uint32_t>(radius),
                                     .mask_bytes = byte_values(mask_c, "mask"),
                                     .mode = static_cast<uint32_t>(mode),
                                     .segment_min = kernels::kMaskSegmentMin};
            mk::launch_items("mask_erode_halo_rows", params, {&mask_c, &temp}, pixels);
            mk::launch_items("mask_erode_halo_columns", params, {&weight_c, &temp, &out}, pixels);
        }

        void censored_clipping_weight(In base_weight, In image, Out weight) {
            const size_t pixels = image.shape()[1] * image.shape()[2];
            if (pixels == 0)
                return;
            const Tensor image_c = image.contiguous();
            const Tensor base_c = base_weight.is_valid() && base_weight.numel() > 0 ? base_weight.contiguous() : Tensor{};
            const ImageParams params{.image = mk::address(image_c),
                                     .base = mk::address(base_c),
                                     .out = mk::address(weight),
                                     .count = mk::count32(3 * pixels, "image value") / 3,
                                     .image_bytes = byte_values(image_c, "image"),
                                     .base_bytes = base_c.is_valid() ? byte_values(base_c, "base_weight") : 0u};
            mk::launch_items("mask_censored_clipping_weight", params, {&image_c, &base_c, &weight}, pixels);
        }

        void censored_clipping_hinge(In corrected, In image, In base_weight, Out grad_corrected, Out reduction_temp,
                                     Out loss, const float weight) {
            const size_t pixels = corrected.shape()[1] * corrected.shape()[2];
            if (pixels == 0 || weight <= 0.0f) {
                loss.zero_();
                return;
            }
            const uint32_t values = mk::count32(3 * pixels, "image value");
            const Tensor corrected_c = corrected.contiguous(), image_c = image.contiguous();
            const Tensor base_c = base_weight.is_valid() && base_weight.numel() > 0 ? base_weight.contiguous() : Tensor{};
            const ImageParams params{.image = mk::address(image_c),
                                     .base = mk::address(base_c),
                                     .corrected = mk::address(corrected_c),
                                     .out = mk::address(grad_corrected),
                                     .partials = mk::address(reduction_temp),
                                     .count = values / 3,
                                     .image_bytes = byte_values(image_c, "image"),
                                     .base_bytes = base_c.is_valid() ? byte_values(base_c, "base_weight") : 0u,
                                     .corrected_half = corrected_c.dtype() == core::DataType::Float16 ? 1u : 0u,
                                     .grad_scale = weight / static_cast<float>(values)};
            const uint32_t groups = reduce_groups(params.count);
            mk::launch("mask_censored_clipping_hinge", params,
                       {&image_c, &base_c, &corrected_c, &grad_corrected, &reduction_temp}, groups);
            finish(reduction_temp, groups, loss, weight, values);
        }

        void solid_color_transmittance_penalty(In image, In alpha, In support, Out grad_alpha,
                                               const std::array<float, 3> background, const float weight,
                                               const bool accumulate) {
            if (alpha.numel() == 0 || !(weight > 0.0f) || !std::isfinite(weight))
                return;
            const Tensor image_c = image.contiguous(), alpha_c = alpha.contiguous();
            const Tensor support_c = support.is_valid() && support.numel() > 0 ? support.contiguous() : Tensor{};
            const TransmittanceParams params{.image = mk::address(image_c),
                                             .alpha = mk::address(alpha_c),
                                             .support = mk::address(support_c),
                                             .out = mk::address(grad_alpha),
                                             .count = mk::count32(3 * alpha.numel(), "image value") / 3,
                                             .image_bytes = byte_values(image_c, "image"),
                                             .accumulate = accumulate ? 1u : 0u,
                                             .weight = weight,
                                             .background = background};
            mk::launch_items("mask_solid_color_transmittance", params, {&image_c, &alpha_c, &support_c, &grad_alpha},
                             alpha.numel());
        }
    } // namespace

    const lfs::gpu_ops::MaskOps& metal_masks_ops() {
        static const lfs::gpu_ops::MaskOps ops{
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
        };
        return ops;
    }
} // namespace lfs::training
