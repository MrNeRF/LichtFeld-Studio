/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "eval_mask.hpp"

#include "core/cuda/mask_normalization.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "io/cache_image_loader.hpp"
#include "io/cuda/image_format_kernels.cuh"
#include "training/kernels/mask_preprocess.hpp"
#include "training/mask_policy.hpp"

#include <cassert>
#include <stdexcept>
#include <utility>

namespace lfs::training {
    namespace {
        [[nodiscard]] lfs::core::Tensor finalize_binary_metrics_mask(
            lfs::core::Tensor mask, const float threshold = 0.5f) {
            return lfs::core::cuda::threshold_mask(mask, threshold);
        }

        [[nodiscard]] std::expected<LoadedMetricsMask, std::string> load_rgba_metrics_inputs(
            const lfs::core::Camera& camera,
            const MetricsMaskLoadConfig& config) {
            try {
                const auto source = camera.source_state();
                const bool undistort = source.undistort_prepared && config.apply_undistortion;
                const auto sampling = mask_sampling_for(config.mask_mode);
                const bool three_class = sampling == lfs::core::MaskSampling::ThreeClass;
                const auto rgba = lfs::io::load_rgba_image_cpu_decoded(
                    source.image_path,
                    undistort ? 1 : config.resize_factor,
                    undistort ? 0 : config.max_width, nullptr, false, true, nullptr, sampling,
                    three_class && config.invert_masks);
                const auto H = rgba.shape()[1];
                const auto W = rgba.shape()[2];
                const auto rgb_float = rgba.slice(0, 0, 3).contiguous();
                auto mask = rgba.slice(0, 3, 4).squeeze(0).contiguous();
                auto rgb = lfs::core::Tensor::empty(
                    lfs::core::TensorShape({3, H, W}),
                    lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
                rgb_float.sync_to_stream(nullptr);
                mask.sync_to_stream(nullptr);
                lfs::io::cuda::launch_float32_chw_to_uint8_chw(
                    rgb_float.ptr<float>(), rgb.ptr<uint8_t>(), H, W, 3, nullptr);

                if (config.invert_masks && !three_class) {
                    lfs::io::cuda::launch_mask_invert(mask.ptr<float>(), H, W, nullptr);
                }
                if (!three_class && !undistort && config.mask_threshold > 0.0f) {
                    lfs::io::cuda::launch_mask_threshold(
                        mask.ptr<float>(), H, W, config.mask_threshold, nullptr);
                }

                if (undistort) {
                    const auto scaled = lfs::core::prepare_undistort_params(
                        source.undistort_params,
                        static_cast<int>(W), static_cast<int>(H),
                        config.resize_factor,
                        config.max_width);
                    auto rgb_float = rgb.to(lfs::core::DataType::Float32) / 255.0f;
                    rgb_float = lfs::core::undistort_image(
                        rgb_float, scaled, nullptr);
                    auto rgb_uint8 = lfs::core::Tensor::empty(
                        rgb_float.shape(), lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
                    lfs::io::cuda::launch_float32_chw_to_uint8_chw(
                        rgb_float.ptr<float>(),
                        rgb_uint8.ptr<uint8_t>(),
                        rgb_float.shape()[1],
                        rgb_float.shape()[2],
                        rgb_float.shape()[0],
                        nullptr);
                    rgb = std::move(rgb_uint8);
                    mask = lfs::core::undistort_mask_area(mask, scaled, nullptr, sampling);
                }

                if (three_class) {
                    mask = classify_keep_mask_for_metrics(mask);
                } else {
                    const float threshold = undistort && config.mask_threshold > 0.0f
                                                ? config.mask_threshold
                                                : 0.5f;
                    mask = finalize_binary_metrics_mask(std::move(mask), threshold);
                }
                return LoadedMetricsMask{.gt_image = std::move(rgb), .mask = std::move(mask)};
            } catch (const std::exception& e) {
                return std::unexpected(e.what());
            }
        }

        [[nodiscard]] lfs::core::Tensor load_sidecar_keep_mask(
            lfs::core::Camera& camera,
            const MetricsMaskLoadConfig& config) {
            const auto sampling = mask_sampling_for(config.mask_mode);
            const bool three_class = sampling == lfs::core::MaskSampling::ThreeClass;
            const bool cached_before = camera.has_cached_mask();
            auto mask = camera.load_and_get_mask(
                config.resize_factor,
                config.max_width,
                config.invert_masks,
                config.mask_threshold,
                !three_class,
                config.apply_undistortion,
                sampling);
            // The caller holds its own reference, so a mask cached only for this load does not stay on the camera.
            if (!cached_before)
                camera.release_cached_mask();
            if (!mask.is_valid()) {
                return {};
            }
            if (three_class) {
                return classify_keep_mask_for_metrics(mask);
            }
            return mask;
        }

    } // namespace

    lfs::core::Tensor classify_keep_mask_for_metrics(const lfs::core::Tensor& mask) {
        if (!mask.is_valid()) {
            return {};
        }
        if (mask.dtype() == lfs::core::DataType::UInt8 ||
            mask.dtype() == lfs::core::DataType::Bool) {
            return mask.gt(250).to(lfs::core::DataType::UInt8).contiguous();
        }
        return mask.gt(lfs::training::kernels::kMaskKeepMin)
            .to(lfs::core::DataType::UInt8)
            .contiguous();
    }

    lfs::core::Tensor load_eval_mask(
        lfs::core::Camera* cam,
        lfs::core::Tensor& gt_image,
        const bool alpha_as_mask,
        const MetricsMaskLoadConfig& config) {
        if (cam == nullptr) {
            return {};
        }
        if (cam->has_mask()) {
            return load_sidecar_keep_mask(*cam, config);
        }
        if (!alpha_as_mask) {
            return {};
        }
        auto loaded = load_rgba_metrics_inputs(*cam, config);
        if (!loaded) {
            return {};
        }
        if (config.replace_gt_image)
            gt_image = std::move(loaded->gt_image);
        return std::move(loaded->mask);
    }

    std::expected<lfs::core::Tensor, std::string> load_external_mask_for_metrics(
        const lfs::core::Camera& camera,
        const MetricsMaskLoadConfig& config) {
        try {
            // Cache population is a lazy decode; Camera::load_and_get_mask is
            // non-const only because it writes the keyed mask cache.
            auto mask = load_sidecar_keep_mask(
                const_cast<lfs::core::Camera&>(camera), config);
            if (!mask.is_valid()) {
                return std::unexpected("failed to decode mask");
            }
            return mask;
        } catch (const std::exception& e) {
            return std::unexpected(e.what());
        }
    }

    std::expected<LoadedMetricsMask, std::string> load_alpha_masked_metrics_inputs(
        const lfs::core::Camera& camera,
        const MetricsMaskLoadConfig& config) {
        return load_rgba_metrics_inputs(camera, config);
    }

    lfs::core::Tensor load_eval_alpha(
        const lfs::core::Camera& camera,
        const MetricsMaskLoadConfig& config) {
        const bool undistort = camera.is_undistort_prepared() && config.apply_undistortion;
        const auto rgba = lfs::io::load_rgba_image_cpu_decoded(
            camera.image_path(),
            undistort ? 1 : config.resize_factor,
            undistort ? 0 : config.max_width);
        assert(rgba.ndim() == 3 && rgba.shape()[0] == 4 && rgba.dtype() == lfs::core::DataType::Float32);
        auto alpha = rgba.slice(0, 3, 4).squeeze(0).contiguous();
        if (undistort) {
            const auto scaled = lfs::core::prepare_undistort_params(
                camera.undistort_params(),
                static_cast<int>(rgba.shape()[2]), static_cast<int>(rgba.shape()[1]),
                config.resize_factor,
                config.max_width);
            alpha = lfs::core::undistort_mask_area(alpha, scaled, nullptr);
        }
        return alpha;
    }

} // namespace lfs::training
