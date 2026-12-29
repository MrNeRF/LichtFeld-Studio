/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "viewport_appearance_correction.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/export_post_process.hpp"
#include "scene/scene_manager.hpp"
#include "training/components/ppisp.hpp"
#include "training/components/ppisp_controller.hpp"
#include "training/components/ppisp_controller_pool.hpp"
#include "training/trainer.hpp"
#include "training/training_manager.hpp"
#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>
#include <exception>
#include <format>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <vector>

namespace lfs::vis {

    namespace {
        [[nodiscard]] lfs::training::PPISPRenderOverrides toRenderOverrides(const PPISPOverrides& ov) {
            lfs::training::PPISPRenderOverrides r;
            r.exposure_offset = ov.exposure_offset;
            r.vignette_enabled = ov.vignette_enabled;
            r.vignette_strength = ov.vignette_strength;
            r.wb_temperature = ov.wb_temperature;
            r.wb_tint = ov.wb_tint;
            r.color_red_x = ov.color_red_x;
            r.color_red_y = ov.color_red_y;
            r.color_green_x = ov.color_green_x;
            r.color_green_y = ov.color_green_y;
            r.color_blue_x = ov.color_blue_x;
            r.color_blue_y = ov.color_blue_y;
            r.gamma_multiplier = ov.gamma_multiplier;
            r.gamma_red = ov.gamma_red;
            r.gamma_green = ov.gamma_green;
            r.gamma_blue = ov.gamma_blue;
            r.crf_toe = ov.crf_toe;
            r.crf_shoulder = ov.crf_shoulder;
            return r;
        }

        template <class Overrides>
        [[nodiscard]] Overrides trainingOverrides(const PPISPOverrides& source) {
            Overrides result{};
            result.exposure_offset = source.exposure_offset;
            result.vignette_enabled = source.vignette_enabled;
            result.vignette_strength = source.vignette_strength;
            result.wb_temperature = source.wb_temperature;
            result.wb_tint = source.wb_tint;
            result.gamma_multiplier = source.gamma_multiplier;
            return result;
        }

        [[nodiscard]] bool isImageWithAlpha(const lfs::core::Tensor& image) {
            return image.ndim() == 3 &&
                   ((image.shape()[0] == 4) || (image.shape()[2] == 4));
        }

        [[nodiscard]] lfs::core::Tensor preparePpispInput(lfs::core::Tensor input) {
            if (!input.is_valid() || input.device() == lfs::core::Device::CUDA) {
                return input;
            }
            return input.cuda();
        }

        // Applies PPISP to an image regardless of who owns the component (standalone
        // appearance model or an active trainer). A non-null pool selects the
        // controller path; controller_params (from one thumbnail prediction) keeps
        // banded application seam-free.
        [[nodiscard]] lfs::core::Tensor applyPpispAppearance(
            lfs::training::PPISP& ppisp,
            lfs::training::PPISPControllerPool* const pool,
            const lfs::core::Tensor& rgb,
            const int camera_uid,
            const PPISPOverrides& overrides,
            const lfs::training::PPISPRegion& region = {},
            const lfs::core::Tensor& controller_params = {},
            const bool prefer_chw = false) {
            const bool was_hwc = rgb.ndim() == 3 &&
                                 (prefer_chw ? rgb.shape()[0] != 3 : rgb.shape()[2] == 3);
            const auto input = was_hwc ? rgb.permute({2, 0, 1}).contiguous() : rgb;
            if (!ppisp.has_viewport_frame(camera_uid)) {
                if (overrides.isIdentity())
                    return rgb;
                auto adjusted = ppisp.apply_neutral_overrides(input, toRenderOverrides(overrides), region);
                return was_hwc ? adjusted.permute({1, 2, 0}).contiguous() : adjusted;
            }
            const int camera_id = ppisp.camera_for_frame(camera_uid);
            const int controller_idx = ppisp.camera_index(camera_id);
            lfs::core::Tensor result;
            if (pool && controller_idx >= 0 && controller_idx < pool->num_cameras()) {
                const auto params = controller_params.is_valid()
                                        ? controller_params
                                        : pool->predict(controller_idx, input.unsqueeze(0), 1.0f);
                result = overrides.isIdentity()
                             ? ppisp.apply_with_controller_params(input, params, controller_idx, region)
                             : ppisp.apply_with_controller_params_and_overrides(
                                   input, params, controller_idx, toRenderOverrides(overrides), region);
            } else {
                result = overrides.isIdentity()
                             ? ppisp.apply(input, camera_id, camera_uid, region)
                             : ppisp.apply_with_overrides(
                                   input, camera_id, camera_uid, toRenderOverrides(overrides), region);
            }

            return (was_hwc && result.is_valid()) ? result.permute({1, 2, 0}).contiguous() : result;
        }

        [[nodiscard]] lfs::core::Tensor applyStandaloneAppearance(
            const lfs::core::Tensor& rgb,
            SceneManager& scene_mgr,
            const int camera_uid,
            const PPISPOverrides& overrides,
            const bool use_controller) {
            auto* ppisp = scene_mgr.getAppearancePPISP();
            if (!ppisp) {
                return rgb;
            }
            auto* const pool = use_controller && scene_mgr.hasAppearanceController()
                                   ? scene_mgr.getAppearanceControllerPool()
                                   : nullptr;
            if (scene_mgr.appearanceUsesTrainingViewport()) {
                // Match the live trainer's viewport controls and novel-view fallback.
                std::unique_lock<std::mutex> controller_lock;
                if (pool) {
                    controller_lock = std::unique_lock(pool->predict_mutex());
                    const bool hwc = rgb.shape()[0] != 3;
                    pool->allocate_buffers(rgb.shape()[hwc ? 0 : 1], rgb.shape()[hwc ? 1 : 2]);
                }
                const auto training_overrides = trainingOverrides<PPISPOverrides>(overrides);
                return applyPpispAppearance(*ppisp, pool, rgb, camera_uid, training_overrides, {}, {}, true);
            }
            return applyPpispAppearance(*ppisp, pool, rgb, camera_uid, overrides);
        }
    } // namespace

    std::shared_ptr<lfs::core::Tensor> applyViewportAppearanceCorrection(
        std::shared_ptr<lfs::core::Tensor> image,
        SceneManager* const scene_manager,
        const RenderSettings& settings,
        const int camera_uid) {
        if (!image || !scene_manager || !settings.apply_appearance_correction || normalViewEnabled(settings)) {
            return image;
        }

        lfs::core::Tensor rgb_input = *image;
        lfs::core::Tensor alpha;
        const bool has_alpha = isImageWithAlpha(*image);
        int alpha_concat_dim = 0;
        if (has_alpha) {
            if (image->shape()[0] == 4) {
                alpha = image->slice(0, 3, 4).contiguous();
                rgb_input = image->slice(0, 0, 3).contiguous();
                alpha_concat_dim = 0;
            } else {
                alpha = image->slice(2, 3, 4).contiguous();
                rgb_input = image->slice(2, 0, 3).contiguous();
                alpha_concat_dim = 2;
            }
        }

        const auto restore_alpha = [&](lfs::core::Tensor corrected_rgb) {
            if (!has_alpha || !corrected_rgb.is_valid()) {
                return corrected_rgb;
            }
            auto alpha_for_copy = alpha;
            if (alpha_for_copy.device() != corrected_rgb.device()) {
                alpha_for_copy = alpha_for_copy.to(corrected_rgb.device());
            }

            std::vector<size_t> restored_shape = corrected_rgb.shape().dims();
            restored_shape[static_cast<size_t>(alpha_concat_dim)] = 4;
            auto restored = lfs::core::Tensor::empty(
                lfs::core::TensorShape(restored_shape),
                corrected_rgb.device(),
                corrected_rgb.dtype());

            restored.slice(static_cast<size_t>(alpha_concat_dim), 0, 3).copy_from(corrected_rgb);
            restored.slice(static_cast<size_t>(alpha_concat_dim), 3, 4).copy_from(alpha_for_copy);
            return restored.contiguous();
        };

        if (const auto* tm = scene_manager->getTrainerManager()) {
            if (const auto* trainer = tm->getTrainer(); trainer && trainer->hasPPISP()) {
                const auto trainer_overrides = settings.ppisp_mode == RenderSettings::PPISPMode::MANUAL
                                                   ? trainingOverrides<lfs::training::PPISPViewportOverrides>(settings.ppisp_overrides)
                                                   : lfs::training::PPISPViewportOverrides{};
                const bool use_controller = (settings.ppisp_mode == RenderSettings::PPISPMode::AUTO);
                try {
                    auto ppisp_input = preparePpispInput(rgb_input);
                    auto corrected = trainer->applyPPISPForViewport(
                        ppisp_input, camera_uid, trainer_overrides, use_controller);
                    corrected = restore_alpha(std::move(corrected));
                    return std::make_shared<lfs::core::Tensor>(std::move(corrected));
                } catch (const std::exception& e) {
                    LOG_WARN("Viewport trainer PPISP correction failed: {}", e.what());
                    return image;
                } catch (...) {
                    LOG_WARN("Viewport trainer PPISP correction failed");
                    return image;
                }
            }
        }

        if (!scene_manager->hasAppearanceModel()) {
            return image;
        }

        const auto& overrides = (settings.ppisp_mode == RenderSettings::PPISPMode::MANUAL)
                                    ? settings.ppisp_overrides
                                    : PPISPOverrides{};
        const bool use_controller = (settings.ppisp_mode == RenderSettings::PPISPMode::AUTO);
        lfs::core::Tensor corrected;
        try {
            auto ppisp_input = preparePpispInput(rgb_input);
            corrected = applyStandaloneAppearance(ppisp_input, *scene_manager, camera_uid, overrides, use_controller);
        } catch (const std::exception& e) {
            LOG_WARN("Standalone viewport PPISP correction failed: {}", e.what());
            return image;
        } catch (...) {
            LOG_WARN("Standalone viewport PPISP correction failed");
            return image;
        }
        if (!corrected.is_valid()) {
            return has_alpha ? std::make_shared<lfs::core::Tensor>(restore_alpha(rgb_input)) : image;
        }

        corrected = restore_alpha(std::move(corrected));
        return std::make_shared<lfs::core::Tensor>(std::move(corrected));
    }

    namespace {

        // Bounds the GPU working set of one export band (~1.1 GB at 32M pixels across
        // the unpack/PPISP/composite intermediates) independent of export size.
        constexpr int kMaxExportBandPixels = 32 * 1024 * 1024;
        constexpr int kThumbnailFallbackWidth = 1920;
        constexpr int kThumbnailFallbackHeight = 1080;

        // Keep straight alpha until the thumbnail and export bands run the same sky composite.
        [[nodiscard]] lfs::core::Tensor sampleExportThumbnail(const lfs::core::Tensor& image_u8_hwc_cpu,
                                                              glm::ivec2 target_size, int& stride) {
            if (target_size.x <= 0 || target_size.y <= 0) {
                target_size = {kThumbnailFallbackWidth, kThumbnailFallbackHeight};
            }
            const int height = static_cast<int>(image_u8_hwc_cpu.size(0));
            const int width = static_cast<int>(image_u8_hwc_cpu.size(1));
            const int channels = static_cast<int>(image_u8_hwc_cpu.size(2));
            stride = 1 + std::max((width - 1) / target_size.x, (height - 1) / target_size.y);
            const int thumb_height = 1 + (height - 1) / stride;
            const int thumb_width = 1 + (width - 1) / stride;

            auto thumbnail = lfs::core::Tensor::empty(
                {static_cast<size_t>(thumb_height), static_cast<size_t>(thumb_width), static_cast<size_t>(channels)},
                lfs::core::Device::CPU, lfs::core::DataType::UInt8);
            const auto* src = image_u8_hwc_cpu.ptr<uint8_t>();
            auto* dst = thumbnail.ptr<uint8_t>();
            for (int y = 0; y < thumb_height; ++y) {
                for (int x = 0; x < thumb_width; ++x) {
                    const auto pixel = (static_cast<size_t>(y) * width + x) * stride;
                    dst = std::copy_n(src + pixel * channels, channels, dst);
                }
            }
            return thumbnail.cuda();
        }

    } // namespace

    std::expected<lfs::core::Tensor, std::string> applyExportPostProcess(
        lfs::core::Tensor image_u8_hwc_cpu,
        SceneManager* const scene_manager,
        const RenderSettings& settings,
        const int camera_uid,
        const ExportPostProcessMode mode,
        const ExportPostProcessView& view) {
        const bool needs_env = mode == ExportPostProcessMode::EnvironmentComposite;
        const int expected_channels = mode == ExportPostProcessMode::Opaque ? 3 : 4;
        if (!image_u8_hwc_cpu.is_valid() || image_u8_hwc_cpu.device() != lfs::core::Device::CPU ||
            image_u8_hwc_cpu.dtype() != lfs::core::DataType::UInt8 || image_u8_hwc_cpu.ndim() != 3 ||
            static_cast<int>(image_u8_hwc_cpu.size(2)) != expected_channels ||
            !image_u8_hwc_cpu.is_contiguous()) {
            return std::unexpected(std::format(
                "export post-process expects a contiguous CPU u8 HWC image with {} channels", expected_channels));
        }
        // Preview exports disable GT comparison before rendering the selected mode.
        if (viewportDisplayMode(settings) == ViewportDisplayMode::Normal) {
            return needs_env ? image_u8_hwc_cpu.slice(2, 0, 3).contiguous() : image_u8_hwc_cpu;
        }
        const int height = static_cast<int>(image_u8_hwc_cpu.size(0));
        const int width = static_cast<int>(image_u8_hwc_cpu.size(1));

        if (width <= 0 || height <= 0)
            return std::unexpected("export requires positive image dimensions");

        // Resolve the PPISP component regardless of owner: an active trainer keeps it
        // internal; the viewer keeps a standalone appearance model on the scene.
        const bool use_controller = settings.ppisp_mode == RenderSettings::PPISPMode::AUTO;
        lfs::training::PPISP* ppisp = nullptr;
        lfs::training::PPISPControllerPool* controller_pool = nullptr;
        lfs::training::Trainer* owner = nullptr;
        if (scene_manager) {
            if (auto* tm = scene_manager->getTrainerManager()) {
                if (auto* trainer = tm->getTrainer(); trainer && trainer->hasPPISP()) {
                    ppisp = trainer->getPPISP();
                    controller_pool = use_controller && trainer->hasPPISPController()
                                          ? trainer->getPPISPControllerPool()
                                          : nullptr;
                    owner = trainer;
                }
            }
            if (ppisp == nullptr && scene_manager->hasAppearanceModel()) {
                ppisp = scene_manager->getAppearancePPISP();
                controller_pool = use_controller && scene_manager->hasAppearanceController()
                                      ? scene_manager->getAppearanceControllerPool()
                                      : nullptr;
            }
        }
        const bool apply_ppisp = settings.apply_appearance_correction && ppisp != nullptr;

        if (!apply_ppisp && !needs_env) {
            return image_u8_hwc_cpu;
        }

        auto overrides = settings.ppisp_mode == RenderSettings::PPISPMode::MANUAL
                             ? settings.ppisp_overrides
                             : PPISPOverrides{};
        if (apply_ppisp && !owner && scene_manager->appearanceUsesTrainingViewport())
            overrides = trainingOverrides<PPISPOverrides>(overrides);
        const auto trainer_overrides = trainingOverrides<lfs::training::PPISPViewportOverrides>(overrides);

        std::shared_ptr<const lfs::rendering::CudaEnvironmentMap> env_map;
        const bool use_skybox_env =
            needs_env && settings.environment_mode == EnvironmentBackgroundMode::Skysphere;
        lfs::rendering::EnvironmentCompositeBandParams env_params;
        if (needs_env) {
            if (use_skybox_env) {
                if (!view.skybox_sh) {
                    return std::unexpected("export learned skybox is unavailable");
                }
            } else {
                auto loaded = lfs::rendering::getOrLoadCudaEnvironmentMap(settings.environment_map_path);
                if (!loaded) {
                    return std::unexpected(std::format("export environment map failed: {}", loaded.error()));
                }
                env_map = std::move(*loaded);
            }
            const auto [focal_x, focal_y] =
                lfs::rendering::computePixelFocalLengths({width, height}, view.focal_length_mm);
            env_params.camera_rotation = view.rotation;
            env_params.full_size = {width, height};
            env_params.focal_x = focal_x;
            env_params.focal_y = focal_y;
            env_params.center_x = static_cast<float>(width) * 0.5f;
            env_params.center_y = static_cast<float>(height) * 0.5f;
            env_params.equirectangular_view = view.equirectangular_view;
            env_params.orthographic = view.orthographic;
            env_params.exposure = settings.environment_exposure;
            env_params.rotation_degrees = settings.environment_rotation_degrees;
            env_params.skybox_world_to_data = view.skybox_world_to_data;
        }

        try {
            const auto prepare_input = [&](const lfs::core::Tensor& pixels, int y, int stride,
                                           lfs::core::Tensor* alpha) -> lfs::rendering::ExportResult<lfs::core::Tensor> {
                if (use_skybox_env) {
                    auto params = env_params;
                    params.y_offset = y;
                    params.sample_stride = stride;
                    const auto rgba = pixels.to(lfs::core::DataType::Float32).mul(1.f / 255.f);
                    auto rgb = lfs::rendering::compositeSkyboxOverRgbaFloat(*view.skybox_sh, params, rgba);
                    if (!rgb)
                        return std::unexpected(std::format("export sky composite failed: {}", rgb.error()));
                    return rgb->permute({2, 0, 1}).contiguous();
                }
                lfs::core::Tensor rgb;
                if (auto unpacked = lfs::rendering::unpackU8HwcBandToChwFloat(pixels, rgb, alpha); !unpacked)
                    return std::unexpected(std::format("export band unpack failed: {}", unpacked.error()));
                return rgb;
            };

            // Protect the entire trainer-backed export PPISP pass (thumbnail prediction + all bands)
            // with shared model_access_mutex_ and the CUDA reader handshake so concurrent PPISP
            // bound projection or optimizer updates cannot change appearance mid-image.
            std::optional<std::shared_lock<std::shared_mutex>> export_model_read_lock;
            struct ExportModelReadGuard {
                lfs::training::Trainer* trainer = nullptr;
                cudaStream_t stream = nullptr;
                ExportModelReadGuard() = default;
                ExportModelReadGuard(const ExportModelReadGuard&) = delete;
                ExportModelReadGuard& operator=(const ExportModelReadGuard&) = delete;
                ~ExportModelReadGuard() {
                    if (trainer) {
                        try {
                            trainer->endModelRead(stream);
                        } catch (const std::exception& e) {
                            LOG_ERROR("ExportModelReadGuard: endModelRead failed: {}", e.what());
                        } catch (...) {
                            LOG_ERROR("ExportModelReadGuard: endModelRead failed with unknown error");
                        }
                    }
                }
            } export_model_read_guard;
            if (apply_ppisp && owner) {
                export_model_read_lock.emplace(owner->getModelAccessMutex());
                const cudaStream_t export_stream = lfs::core::getCurrentCUDAStream();
                (void)owner->beginModelRead(export_stream);
                export_model_read_guard.trainer = owner;
                export_model_read_guard.stream = export_stream;
            }

            // One prediction per image. The trainer resolves photograph and lens IDs
            // and applies any pre-ISP grid to the thumbnail before predicting.
            lfs::training::PPISPExport image_export;
            if (apply_ppisp && controller_pool && camera_uid >= 0 && (owner || ppisp->has_viewport_frame(camera_uid))) {
                const auto thumbnail = sampleExportThumbnail(image_u8_hwc_cpu, view.controller_predict_size,
                                                             image_export.thumbnail_stride);
                auto input = prepare_input(thumbnail, 0, image_export.thumbnail_stride, nullptr);
                if (!input)
                    return std::unexpected(input.error());
                image_export.thumbnail_chw = std::move(*input);
                if (!owner) {
                    const int index = ppisp->camera_index(ppisp->camera_for_frame(camera_uid));
                    if (index < 0 || index >= controller_pool->num_cameras())
                        return std::unexpected("export PPISP controller does not match the selected camera");
                    image_export.prediction = controller_pool->predict_for_export(index, image_export.thumbnail_chw);
                }
            }

            lfs::core::Tensor output = image_u8_hwc_cpu;
            if (needs_env) {
                output = lfs::core::Tensor::empty(
                    {static_cast<size_t>(height), static_cast<size_t>(width), size_t{3}},
                    lfs::core::Device::CPU,
                    lfs::core::DataType::UInt8);
                if (!output.is_valid()) {
                    return std::unexpected("export post-process failed to allocate the output image");
                }
            }

            // The float sky composite holds RGBA and RGB intermediates simultaneously.
            const int band_pixels = use_skybox_env ? kMaxExportBandPixels / 2 : kMaxExportBandPixels;
            const int band_rows = std::clamp(band_pixels / width, 1, height);
            for (int y0 = 0; y0 < height; y0 += band_rows) {
                const int band_height = std::min(band_rows, height - y0);
                const auto band_cuda = image_u8_hwc_cpu
                                           .slice(0, static_cast<size_t>(y0), static_cast<size_t>(y0 + band_height))
                                           .cuda();

                lfs::core::Tensor alpha;
                auto input = prepare_input(band_cuda, y0, 1, expected_channels == 4 ? &alpha : nullptr);
                if (!input)
                    return std::unexpected(input.error());

                lfs::core::Tensor corrected = *input;
                if (apply_ppisp) {
                    const lfs::training::PPISPRegion region{.y_offset = y0, .full_height = height};
                    corrected = owner
                                    ? owner->applyPPISPForViewport(*input, camera_uid, trainer_overrides,
                                                                   controller_pool != nullptr, region, &image_export)
                                    : applyPpispAppearance(*ppisp, controller_pool, *input, camera_uid, overrides,
                                                           region, image_export.prediction, true);
                    if (!corrected.is_valid()) {
                        return std::unexpected("export PPISP correction produced no image");
                    }
                }

                lfs::core::Tensor band_u8;
                if (needs_env && !use_skybox_env) {
                    env_params.y_offset = y0;
                    const auto composited = lfs::rendering::compositeEnvironmentBand(
                        *env_map, env_params, corrected, alpha, band_u8);
                    if (!composited) {
                        return std::unexpected(
                            std::format("export environment composite failed: {}", composited.error()));
                    }
                } else {
                    if (auto packed = lfs::rendering::packChwFloatBandToU8Hwc(
                            corrected, mode == ExportPostProcessMode::Transparent ? &alpha : nullptr, band_u8);
                        !packed) {
                        return std::unexpected(std::format("export band pack failed: {}", packed.error()));
                    }
                }

                output.slice(0, static_cast<size_t>(y0), static_cast<size_t>(y0 + band_height)).copy_from(band_u8);
            }

            lfs::core::Tensor::trim_memory_pool();
            return output;
        } catch (const std::exception& e) {
            lfs::core::Tensor::trim_memory_pool();
            return std::unexpected(std::format("export post-process failed: {}", e.what()));
        }
    }

} // namespace lfs::vis
