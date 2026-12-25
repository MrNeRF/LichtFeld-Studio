/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "lfs/training/ops/domain_types.hpp"
#include "lfs/training/ops/types.hpp"

#include <unordered_map>

namespace lfs::training::kernels {

    using MaskPhotoMode = lfs::gpu_ops::MaskPhotoMode;

    // The separable passes run over row bands so the intermediate stays a few MiB at any image size.
    struct RidgeWorkspace {
        lfs::core::Tensor horizontal;
        lfs::core::Tensor reduction;
        size_t band_bytes = size_t{16} << 20;
        // Step scratch a backend may use instead of `horizontal`. It is reserved already, so its bands can be
        // larger at no cost.
        size_t borrowed_band_bytes = size_t{64} << 20;
        lfs::gpu_ops::StepScratchAllocator step_scratch;
        size_t step_scratch_bytes = 0;
        [[nodiscard]] size_t band_rows(size_t height, size_t width) const;
        void ensure_size(size_t band_rows, size_t width, bool masked = false);
        void ensure_reduction(bool masked);
    };

    float structure_base_denominator(const lfs::core::Tensor& base_weight, int height, int width, bool valid_padding);
    // The same number as a Float32 [1] on the GPU, for a base weight that changes every step.
    lfs::core::Tensor structure_base_denominator_gpu(const lfs::core::Tensor& base_weight);

    // structure_base_denominator reads its base weight's sum back from the GPU. A camera's base weight is made from
    // its mask and crop box weight, which rarely change, so this keeps each camera's denominator together with what
    // its weight was made from, Key, and reads it back again only when that changed.
    template <typename Key>
    class StructureDenominatorCache {
    public:
        float get(const int camera, const Key& inputs, const lfs::core::Tensor& base_weight, const int height,
                  const int width, const bool valid_padding) {
            const auto found = entries_.find(camera);
            if (found != entries_.end() && found->second.inputs == inputs && found->second.height == height &&
                found->second.width == width && found->second.valid_padding == valid_padding)
                return found->second.denominator;
            const float denominator = structure_base_denominator(base_weight, height, width, valid_padding);
            entries_.insert_or_assign(camera, Entry{inputs, height, width, valid_padding, denominator});
            return denominator;
        }

        void clear() { entries_.clear(); }

    private:
        struct Entry {
            Key inputs;
            int height;
            int width;
            bool valid_padding;
            float denominator;
        };
        std::unordered_map<int, Entry> entries_;
    };

    void ridge_structure_map(const lfs::core::Tensor& image,
                             lfs::core::Tensor& output,
                             RidgeWorkspace& workspace);
    void ridge_structure_map(const lfs::core::Tensor& image,
                             lfs::core::Tensor& output,
                             RidgeWorkspace& workspace,
                             const lfs::core::Tensor& photometric_mask,
                             lfs::gpu_ops::MaskPhotoMode mask_mode);

    void structure_photometric_weight(const lfs::core::Tensor& structure,
                                      const lfs::core::Tensor& base_weight,
                                      lfs::core::Tensor& output,
                                      float gain, bool valid_padding);

    void structure_densification_weight(lfs::core::Tensor& error,
                                        const lfs::core::Tensor& structure,
                                        float gain);

} // namespace lfs::training::kernels

namespace lfs::training::kernels {

    inline constexpr int GRADIENT_LOSS_START_STEP = 2000;
    inline constexpr float GRADIENT_LOSS_EPSILON = 0.001f;

    struct GradientResidualWorkspace {
        lfs::core::Tensor partial;
        lfs::core::Tensor totals;
        lfs::core::Tensor loss;
        // haar_detail only.
        lfs::core::Tensor haar_loss;
        lfs::core::Tensor haar_p[2], haar_t[2], haar_m[2];
        lfs::core::Tensor haar_gll;
        void ensure_allocated();
    };

    lfs::core::Tensor gradient_residual_loss_gradient(
        const lfs::core::Tensor& image,
        const lfs::core::Tensor& target,
        const lfs::core::Tensor& pixel_weight,
        lfs::core::Tensor& gradient,
        float weight,
        GradientResidualWorkspace& workspace);

} // namespace lfs::training::kernels

namespace lfs::gpu_ops {
    struct StructureOps {
        void (*ridge)(In, Out, training::kernels::RidgeWorkspace&, In, MaskPhotoMode);
        void (*photometric_weight)(In, In, Out, float, bool);
        void (*densification_weight)(Out, In, float);
        Tensor (*gradient_residual)(In, In, In, Out, float, training::kernels::GradientResidualWorkspace&);

        // photometric_weight and gradient_residual with an optional Float32 [H, W] solid-angle measure per pixel.
        // An optional extra_gradient is added to `gradient` in the same pass.
        void (*measured_photometric_weight)(In structure, In base_weight, In measure, Out weight, float gain,
                                            bool valid_padding) = nullptr;
        Tensor (*measured_gradient_residual)(In image, In target, In pixel_weight, In measure, In extra_gradient,
                                             Out gradient, float weight,
                                             training::kernels::GradientResidualWorkspace&) = nullptr;
        // The loss of gradient_residual without its gradient.
        Tensor (*gradient_residual_value)(In image, In target, In pixel_weight, float weight,
                                          training::kernels::GradientResidualWorkspace&) = nullptr;
        // Loss on the luminance detail of a two-level Haar transform. Adds its gradient to `gradient`; measure is
        // optional.
        Tensor (*haar_detail)(In image, In target, In pixel_weight, In measure, Out gradient, float weight,
                              training::kernels::GradientResidualWorkspace&) = nullptr;
        // Raises the [H, W] densification error where the render has less local contrast than the photo.
        // valid_mask is optional.
        void (*contrast_deficit)(In image, In target, In valid_mask, Out error_map, float weight) = nullptr;
    };
} // namespace lfs::gpu_ops
