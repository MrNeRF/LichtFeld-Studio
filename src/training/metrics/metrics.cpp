/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "metrics.hpp"
#include "../components/corner_wedges.hpp"
#include "../noise_infill.hpp"
#include "core/camera_views.hpp"
#include "core/events.hpp"
#include "core/filename_key.hpp"
#include "core/gpu_device_runtime.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/mesh_data.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/provenance.hpp"
#include "core/scene.hpp"
#include "core/shared_image_ops.hpp"
#include "core/splat_data.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_execution.hpp"
#include "core/tensor_image.hpp"
#include "core/tensor_label.hpp"
#include "core/tensor_upload.hpp"
#include "eval_image_labels.hpp"
#include "eval_mask.hpp"
#include "flip.hpp"
#include "io/filesystem_utils.hpp"
#include "io/loader.hpp"
#include "io/pipelined_image_loader.hpp"
#include "lfs/training/ops/extensions.hpp"
#include "lfs/training/ops/fast_services.hpp"
#include "lfs/training/ops/geometry_types.hpp"
#include "lfs/training/ops/gsplat_services.hpp"
#include "lfs/training/ops/registry.hpp"
#include "mesh_mask.hpp"
#include "training/components/calibration_correction.hpp"
#include "training/rasterization/lens_domain.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <future>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numbers>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lfs::training {

    namespace {
        // LPIPS tiles exactly, so the budget only trades speed for memory: 384 MiB evaluates 10 MP views at
        // full speed instead of reserving 1.5 GiB on top of training.
        constexpr std::size_t kEvalLpipsActivationBudget = 384ULL << 20;

        struct TensorLayoutInfo {
            int n;
            int c;
            int h;
            int w;
        };

        TensorLayoutInfo get_layout_info(const lfs::core::Tensor& t, const char* name) {
            if (t.ndim() == 3) {
                return {
                    .n = 1,
                    .c = static_cast<int>(t.shape()[0]),
                    .h = static_cast<int>(t.shape()[1]),
                    .w = static_cast<int>(t.shape()[2])};
            }
            if (t.ndim() == 4) {
                return {
                    .n = static_cast<int>(t.shape()[0]),
                    .c = static_cast<int>(t.shape()[1]),
                    .h = static_cast<int>(t.shape()[2]),
                    .w = static_cast<int>(t.shape()[3])};
            }

            throw std::runtime_error(std::string(name) + ": expected tensor rank 3 or 4");
        }

        float get_non_empty_mask_sum_or_throw(const lfs::core::Tensor& mask, const char* name) {
            const float mask_sum = mask.sum().item<float>();
            if (!std::isfinite(mask_sum) || mask_sum <= 0.0f) {
                throw std::runtime_error(std::string(name) + ": mask is empty or invalid");
            }
            return mask_sum;
        }

        void validate_mask_shape_or_throw(const lfs::core::Tensor& mask,
                                          const TensorLayoutInfo& layout,
                                          const char* name) {
            if (mask.ndim() != 2) {
                throw std::runtime_error(std::string(name) + ": expected 2D mask [H, W]");
            }

            const int mask_h = static_cast<int>(mask.shape()[0]);
            const int mask_w = static_cast<int>(mask.shape()[1]);
            if (mask_h != layout.h || mask_w != layout.w) {
                throw std::runtime_error(
                    std::string(name) + ": mask shape does not match image shape");
            }
        }
        lfs::core::Tensor expand_mask(const lfs::core::Tensor& mask,
                                      const TensorLayoutInfo& layout,
                                      int target_ndim) {
            assert(mask.ndim() == 2);
            assert(target_ndim == 3 || target_ndim == 4);
            if (target_ndim == 3) {
                return mask.unsqueeze(0).expand({layout.c, layout.h, layout.w});
            }
            return mask.unsqueeze(0).unsqueeze(0).expand({layout.n, layout.c, layout.h, layout.w});
        }

        lfs::core::Tensor image_as_float01(const lfs::core::Tensor& image) {
            return image.dtype() == lfs::core::DataType::UInt8
                       ? image.to(lfs::core::DataType::Float32) / 255.0f
                       : image;
        }

        // Saved evaluation images are named after their camera; a repeated stem keeps its view index.
        std::vector<std::string> eval_image_stems(const CameraDataset& dataset, const std::filesystem::path& directory) {
            std::vector<std::string> stems;
            stems.reserve(dataset.size());
            for (size_t i = 0; i < dataset.size(); ++i) {
                stems.push_back(lfs::core::path_to_utf8(
                    lfs::core::utf8_to_path(dataset.get_camera(i)->image_name()).stem()));
            }
            // Preserve original stems even if a generated suffix would match a later image.
            const bool case_sensitive = lfs::core::detail::artifact_directory_case_sensitive(directory);
            const auto key = [case_sensitive](const std::string& stem) {
                return lfs::core::detail::artifact_filename_key(lfs::core::utf8_to_path(stem + ".png"), case_sensitive);
            };
            std::unordered_set<std::filesystem::path> original;
            for (const auto& stem : stems)
                original.insert(key(stem));
            std::unordered_set<std::filesystem::path> used;
            for (size_t i = 0; i < stems.size(); ++i) {
                auto& stem = stems[i];
                if (!stem.empty() && used.insert(key(stem)).second)
                    continue;
                const auto base = stem.empty() ? std::to_string(i) : std::format("{}_{}", stem, i);
                stem = base;
                for (size_t suffix = 1; original.contains(key(stem)) || !used.insert(key(stem)).second; ++suffix)
                    stem = std::format("{}_{}", base, suffix);
            }
            return stems;
        }

        lfs::core::Tensor mask_as_float01(const lfs::core::Tensor& mask) {
            return (mask.dtype() == lfs::core::DataType::UInt8 || mask.dtype() == lfs::core::DataType::Bool)
                       ? mask.to(lfs::core::DataType::Float32)
                       : mask;
        }

        lfs::core::Tensor mask_image(const lfs::core::Tensor& image,
                                     const lfs::core::Tensor& mask) {
            if (!mask.is_valid())
                return image;
            const auto mask_f = mask_as_float01(mask);
            const int channels = static_cast<int>(image.shape()[image.ndim() - 3]);
            const int height = static_cast<int>(image.shape()[image.ndim() - 2]);
            const int width = static_cast<int>(image.shape()[image.ndim() - 1]);
            const auto expanded = image.ndim() == 3
                                      ? mask_f.unsqueeze(0).expand({channels, height, width})
                                      : mask_f.unsqueeze(0).unsqueeze(0).expand({static_cast<int>(image.shape()[0]), channels, height, width});
            return image * expanded;
        }

        struct RestoreCameraImageDimensions {
            lfs::core::Camera& camera;
            int width;
            int height;
            bool size_loaded;
            bool changed = false;

            void set(const int new_width, const int new_height) {
                if (camera.image_width() == new_width && camera.image_height() == new_height &&
                    camera.image_size_loaded())
                    return;
                camera.set_image_dimensions(new_width, new_height);
                changed = true;
            }

            ~RestoreCameraImageDimensions() {
                if (changed)
                    camera.restore_image_dimensions(width, height, size_loaded);
            }
        };

        // The faces of a wide photograph are scored on its own sensor where the backend can put their renders back
        // together, and each in its own pinhole grid elsewhere.
        bool score_distorted_grid(const lfs::core::Camera& camera,
                                  const lfs::core::param::TrainingParameters& params) {
            if (params.optimization.eval_space != lfs::core::param::EvalSpace::Distorted)
                return false;
            if (!is_view(camera.undistort_params()))
                return true;
            const auto* const lens = training_op_extensions(lfs::core::default_gpu_backend()).lens;
            return lens && lens->stitch_faces;
        }

        bool renders_with_gut(const lfs::core::param::TrainingParameters& params) {
            return params.optimization.raster_backend() == lfs::core::param::RasterBackendId::ThreeDGUT;
        }

        // Whether FastGS projects the camera through its calibrated lens on this backend, not as a pinhole.
        bool fast_projects_native_lens(const lfs::core::Camera& camera) {
            const auto* const fast = training_ops(lfs::core::default_gpu_backend()).fast;
            return fast && fast->native_lens && renders_through_calibrated_lens(camera);
        }

        lfs::io::LoadParams evaluation_load_params(const lfs::core::Camera& camera,
                                                   const lfs::core::param::TrainingParameters& params,
                                                   std::shared_ptr<const lfs::io::video::CubeLut> input_lut) {
            lfs::io::LoadParams load_params;
            load_params.resize_factor = params.dataset.resize_factor;
            load_params.max_width = params.dataset.max_width;
            // Only an 8-bit reference evaluated on the 8-bit grid loads as bytes. Other references are decoded at the
            // file's full precision and put on the requested grid after resizing, so both images are rounded once
            // and alike.
            const bool exact_uint8 =
                evaluation_bit_depth(camera.image_path(), params.optimization.eval_bit_depth) == 8 &&
                evaluation_bit_depth(camera.image_path(), lfs::core::param::EvalBitDepth::Auto) == 8;
            load_params.output_uint8 = exact_uint8;
            load_params.decode_16bit = !exact_uint8;
            load_params.decode_float = !exact_uint8;
            load_params.skip_blob_cache = true;
            if (camera.is_undistort_prepared() && !score_distorted_grid(camera, params))
                load_params.undistort = &camera.undistort_params();
            load_params.input_lut = std::move(input_lut);
            return load_params;
        }
    } // namespace

    std::unique_ptr<lfs::io::PipelinedImageLoader> make_eval_image_loader(
        const lfs::core::param::TrainingParameters& params) {
        lfs::io::PipelinedLoaderConfig config;
        config.backend = lfs::core::default_gpu_backend();
        config.jpeg_batch_size = 1;
        config.prefetch_count = 1;
        config.output_queue_size = 1;
        config.decode_frame_ring_capacity = 2;
        config.decoder_pool_size = 1;
        config.io_threads = 1;
        config.cold_process_threads = 1;
        config.use_16bit_color = params.dataset.loading_params.use_16bit_color;
        return std::make_unique<lfs::io::PipelinedImageLoader>(config);
    }

    lfs::io::LoadParams evaluation_load_params_like_reference(const std::filesystem::path& path,
                                                              const lfs::core::Camera& camera,
                                                              const lfs::core::param::TrainingParameters& params,
                                                              const bool undistort) {
        // The input LUT belongs to the dataset's photos; a test image already has the converted colors.
        auto load_params = evaluation_load_params(camera, params, nullptr);
        if (!undistort)
            load_params.undistort = nullptr;
        if (load_params.output_uint8 &&
            evaluation_bit_depth(path, lfs::core::param::EvalBitDepth::Auto) != 8) {
            load_params.output_uint8 = false;
            load_params.decode_16bit = true;
            load_params.decode_float = true;
        }
        return load_params;
    }

    lfs::core::Tensor image_for_metrics_and_save(const lfs::core::Tensor& image) {
        if (image.device() == lfs::core::Device::GPU && image.dtype() == lfs::core::DataType::Float32) {
            const auto* ops = training_ops(*lfs::core::gpu_backend_of(image)).training_image;
            if (ops && ops->quantize_to_8bit_grid)
                return ops->quantize_to_8bit_grid(image);
        }
        return image.clamp(0.0f, 1.0f)
            .mul(255.0f)
            .add(0.5f)
            .to(lfs::core::DataType::UInt8)
            .to(lfs::core::DataType::Float32)
            .div(255.0f)
            .contiguous();
    }

    lfs::core::Tensor image_for_metrics(const lfs::core::Tensor& image, const int bit_depth) {
        assert(bit_depth == 8 || bit_depth == 16 || bit_depth == 32);
        if (bit_depth == 8)
            return image_for_metrics_and_save(image);
        if (bit_depth == 16) {
            assert(image.device() == lfs::core::Device::GPU && image.dtype() == lfs::core::DataType::Float32);
            const auto* ops = training_ops(*lfs::core::gpu_backend_of(image)).training_image;
            if (ops && ops->quantize_to_grid)
                return ops->quantize_to_grid(image, 65535.0f);
            return image.clamp(0.0f, 1.0f).mul(65535.0f).add(0.5f).to(lfs::core::DataType::Int32).to(lfs::core::DataType::Float32).div(65535.0f).contiguous();
        }
        return image.clamp(0.0f, 1.0f).contiguous();
    }

    int evaluation_bit_depth(const std::filesystem::path& reference, const lfs::core::param::EvalBitDepth setting) {
        using lfs::core::param::EvalBitDepth;
        switch (setting) {
        case EvalBitDepth::Eight:
            return 8;
        case EvalBitDepth::Sixteen:
            return 16;
        case EvalBitDepth::Float:
            return 32;
        case EvalBitDepth::Auto:
            break;
        }
        const float step = lfs::core::image_quantization_step(reference);
        if (step == 1.0f / 255.0f)
            return 8;
        if (step == 1.0f / 65535.0f)
            return 16;
        return 32;
    }

    static float psnr_from_mse(float mse, float range) {
        return 20.0f * std::log10(range / std::sqrt(std::max(mse, 1.e-10f)));
    }

    float PSNR::compute(const lfs::core::Tensor& pred, const lfs::core::Tensor& target,
                        const lfs::core::Tensor& mask, float* mean_squared_error) const {
        if (pred.shape() != target.shape()) {
            throw std::runtime_error("PSNR: prediction and target must have the same shape");
        }

        const auto layout = get_layout_info(pred, "PSNR");
        const auto target_float = image_as_float01(target);

        auto squared_diff = (pred - target_float).square();

        float mse;
        if (mask.is_valid()) {
            const auto mask_f = mask_as_float01(mask);
            validate_mask_shape_or_throw(mask_f, layout, "PSNR");
            const float mask_sum = get_non_empty_mask_sum_or_throw(mask_f, "PSNR");

            const auto expanded = expand_mask(mask_f, layout, pred.ndim());
            const auto weighted_sum = (squared_diff * expanded).sum();

            const float denom = mask_sum * static_cast<float>(layout.c * layout.n);
            mse = weighted_sum.item<float>() / denom;
        } else {
            mse = squared_diff.mean().item<float>();
        }

        if (!std::isfinite(mse)) {
            throw std::runtime_error("PSNR: produced non-finite MSE");
        }

        if (mean_squared_error)
            *mean_squared_error = mse;
        return psnr_from_mse(mse, data_range_);
    }

    // SSIM Implementation using LibTorch-free kernels
    SSIM::SSIM(bool apply_valid_padding)
        : apply_valid_padding_(apply_valid_padding) {
    }

    float SSIM::compute(const lfs::core::Tensor& pred, const lfs::core::Tensor& target,
                        const lfs::core::Tensor& mask) {
        return compute_impl(pred, target, mask, true);
    }

    const lfs::gpu_ops::PhotometricOps& SSIM::ops() {
        if (ops_ == nullptr) {
            const auto backend = lfs::core::default_gpu_backend();
            if (const auto reason = unavailable_training_family(backend, Family::Photometric)) {
                throw std::runtime_error(*reason);
            }
            ops_ = training_ops(backend).photometric;
        }
        if (ops_ == nullptr || ops_->metric == nullptr || ops_->masked_metric_map == nullptr || ops_->create == nullptr) {
            throw std::runtime_error("SSIM: photometric ops are unavailable");
        }
        if (!saved_.backend) {
            saved_.backend = ops_->create();
        }
        return *ops_;
    }

    lfs::core::Tensor SSIM::map(const lfs::core::Tensor& pred, const lfs::core::Tensor& target) {
        (void)ops().metric(saved_, pred, target, true, false);
        return saved_.ssim_map;
    }

    float SSIM::compute_impl(const lfs::core::Tensor& pred, const lfs::core::Tensor& target,
                             const lfs::core::Tensor& mask, const bool normalize_windows,
                             lfs::core::Tensor* const shared_map) {
        if (pred.shape() != target.shape()) {
            throw std::runtime_error("SSIM: prediction and target must have the same shape");
        }

        const auto& photometric = ops();

        if (mask.is_valid()) {
            // Ordinary masks exclude samples from each window as well as its center.
            const auto layout = get_layout_info(pred, "SSIM");
            const auto mask_f = (mask.dtype() == lfs::core::DataType::UInt8 ||
                                 mask.dtype() == lfs::core::DataType::Bool)
                                    ? mask.to(lfs::core::DataType::Float32).clamp(0.0f, 1.0f)
                                    : mask;
            validate_mask_shape_or_throw(mask_f, layout, "SSIM");
            const float mask_sum = get_non_empty_mask_sum_or_throw(mask_f, "SSIM");

            lfs::core::Tensor ssim_map;
            if (normalize_windows) {
                ssim_map = photometric.masked_metric_map(pred, target, mask);
            } else if (shared_map && shared_map->is_valid()) {
                ssim_map = *shared_map;
            } else {
                ssim_map = map(pred, target);
                if (shared_map) {
                    // PhotoSaved::ssim_map is a reused workspace. Own the copy before another set scores.
                    ssim_map = ssim_map.clone();
                    *shared_map = ssim_map;
                }
            }
            assert(ssim_map.ndim() == 4);
            assert(static_cast<int>(ssim_map.shape()[2]) == layout.h);
            assert(static_cast<int>(ssim_map.shape()[3]) == layout.w);

            const auto expanded = expand_mask(mask_f, layout, 4);
            const auto weighted_sum = (ssim_map * expanded).sum();

            const float denom = mask_sum * static_cast<float>(layout.c * layout.n);
            const float masked_ssim = weighted_sum.item<float>() / denom;
            if (!std::isfinite(masked_ssim)) {
                throw std::runtime_error("SSIM: produced non-finite masked SSIM");
            }
            return masked_ssim;
        }

        auto ssim_value = photometric.metric(saved_, pred, target, false, apply_valid_padding_);
        const float value = ssim_value.mean().item<float>();
        if (!std::isfinite(value)) {
            throw std::runtime_error("SSIM: produced non-finite SSIM");
        }
        return value;
    }

    namespace {
        lfs::core::Tensor squeeze_to_hw(const lfs::core::Tensor& t) {
            if (t.ndim() == 3 && t.shape()[0] == 1) {
                return t.squeeze(0);
            }
            return t;
        }

        float bilinear_sample_hw(const float* depth, const int height, const int width,
                                 const float x, const float y) {
            const float px = std::clamp(x - 0.5f, 0.0f, static_cast<float>(std::max(width - 1, 0)));
            const float py = std::clamp(y - 0.5f, 0.0f, static_cast<float>(std::max(height - 1, 0)));
            const int x0 = static_cast<int>(px);
            const int y0 = static_cast<int>(py);
            const int x1 = std::min(x0 + 1, std::max(width - 1, 0));
            const int y1 = std::min(y0 + 1, std::max(height - 1, 0));
            const float wx = px - static_cast<float>(x0);
            const float wy = py - static_cast<float>(y0);
            const float v00 = depth[static_cast<size_t>(y0) * static_cast<size_t>(width) + static_cast<size_t>(x0)];
            const float v10 = depth[static_cast<size_t>(y0) * static_cast<size_t>(width) + static_cast<size_t>(x1)];
            const float v01 = depth[static_cast<size_t>(y1) * static_cast<size_t>(width) + static_cast<size_t>(x0)];
            const float v11 = depth[static_cast<size_t>(y1) * static_cast<size_t>(width) + static_cast<size_t>(x1)];
            // Pixels without depth (empty or outside the valid region) would pull the blend toward zero.
            if (!(v00 > 0.0f && v10 > 0.0f && v01 > 0.0f && v11 > 0.0f))
                return std::numeric_limits<float>::quiet_NaN();
            return v00 * (1.0f - wx) * (1.0f - wy) +
                   v10 * wx * (1.0f - wy) +
                   v01 * (1.0f - wx) * wy +
                   v11 * wx * wy;
        }

        float bilinear_sample_hw_allow_zero(const float* values, const int height, const int width,
                                            const float x, const float y) {
            const float px = std::clamp(x - 0.5f, 0.0f, static_cast<float>((std::max)(width - 1, 0)));
            const float py = std::clamp(y - 0.5f, 0.0f, static_cast<float>((std::max)(height - 1, 0)));
            const int x0 = static_cast<int>(px);
            const int y0 = static_cast<int>(py);
            const int x1 = (std::min)(x0 + 1, (std::max)(width - 1, 0));
            const int y1 = (std::min)(y0 + 1, (std::max)(height - 1, 0));
            const float wx = px - static_cast<float>(x0);
            const float wy = py - static_cast<float>(y0);
            const std::array<size_t, 4> indices{
                static_cast<size_t>(y0) * static_cast<size_t>(width) + static_cast<size_t>(x0),
                static_cast<size_t>(y0) * static_cast<size_t>(width) + static_cast<size_t>(x1),
                static_cast<size_t>(y1) * static_cast<size_t>(width) + static_cast<size_t>(x0),
                static_cast<size_t>(y1) * static_cast<size_t>(width) + static_cast<size_t>(x1)};
            const std::array<float, 4> weights{
                (1.0f - wx) * (1.0f - wy),
                wx * (1.0f - wy),
                (1.0f - wx) * wy,
                wx * wy};
            float result = 0.0f;
            for (size_t i = 0; i < indices.size(); ++i) {
                if (!(weights[i] > 0.0f))
                    continue;
                const float sample = values[indices[i]];
                if (!std::isfinite(sample))
                    return std::numeric_limits<float>::quiet_NaN();
                result += sample * weights[i];
            }
            return result;
        }

        std::optional<RenderCoverage> mean_coverage(const std::vector<RenderCoverage>& views) {
            if (views.empty())
                return std::nullopt;
            const auto mean = [&views](float RenderCoverage::*const member) {
                double sum = 0.0;
                for (const auto& view : views)
                    sum += static_cast<double>(view.*member);
                return static_cast<float>(sum / static_cast<double>(views.size()));
            };
            return RenderCoverage{.mean_alpha = mean(&RenderCoverage::mean_alpha),
                                  .mean_transmittance = mean(&RenderCoverage::mean_transmittance),
                                  .frac_alpha_lt_99 = mean(&RenderCoverage::frac_alpha_lt_99),
                                  .frac_alpha_lt_90 = mean(&RenderCoverage::frac_alpha_lt_90)};
        }

        std::optional<float> mean_of_finite(const std::vector<float>& values) {
            double sum = 0.0;
            size_t count = 0;
            for (const float value : values) {
                if (std::isfinite(value)) {
                    sum += static_cast<double>(value);
                    ++count;
                }
            }
            if (count == 0) {
                return std::nullopt;
            }
            return static_cast<float>(sum / static_cast<double>(count));
        }

        [[nodiscard]] bool eval_uses_masks(const lfs::core::param::MaskMode mode) {
            return mode == lfs::core::param::MaskMode::Segment ||
                   mode == lfs::core::param::MaskMode::Ignore ||
                   mode == lfs::core::param::MaskMode::SegmentAndIgnore;
        }

        [[nodiscard]] nlohmann::json json_metric(const std::optional<float>& value) {
            return value && std::isfinite(*value) ? nlohmann::json(*value) : nlohmann::json(nullptr);
        }

        void write_json_file(const std::filesystem::path& path, const nlohmann::json& document) {
            std::error_code ec;
            lfs::core::native_fs::create_directories(path.parent_path(), ec);
            auto temp_path = path;
            temp_path += ".tmp";
            {
                std::ofstream out;
                if (!lfs::core::open_file_for_write(temp_path, std::ios::out | std::ios::binary, out)) {
                    LOG_WARN("Eval: failed to open '{}'", lfs::core::path_to_utf8(temp_path));
                    return;
                }
                out << document.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
                if (!out) {
                    LOG_WARN("Eval: failed to write '{}'", lfs::core::path_to_utf8(temp_path));
                    return;
                }
            }
            lfs::core::native_fs::rename(temp_path, path, ec);
            if (ec)
                LOG_WARN("Eval: failed to replace '{}': {}", lfs::core::path_to_utf8(path), ec.message());
        }

        void report_green_infill(const int iteration,
                                 lfs::core::SplatData& model,
                                 const size_t rows,
                                 const CameraDataset& cameras,
                                 const EvalMetrics& green,
                                 const std::function<bool()>& on_view_boundary,
                                 const lfs::core::param::TrainingParameters& params) {
            LOG_INFO("Eval: with green inside the mesh: PSNR {:.4f}, SSIM {:.4f}, LPIPS {:.4f}", green.psnr, green.ssim,
                     green.lpips.value_or(0.0f));
            nlohmann::json document{{"iteration", iteration}, {"psnr", green.psnr}, {"ssim", green.ssim}, {"lpips", json_metric(green.lpips)}};
            try {
                // The surface opacity score renders with the pinhole rasterizer.
                if (!renders_with_gut(params)) {
                    const auto scored = surface_see_through(model, rows, cameras, params.optimization.mip_filter, on_view_boundary);
                    if (!scored) {
                        LOG_WARN("Eval: surface opacity not scored: stopped, or no view sees the inside of the mesh");
                        write_json_file(params.dataset.output_path / std::format("green_infill_step_{}.json", iteration), document);
                        return;
                    }
                    const double see_through = *scored;
                    const double score = std::log(see_through + 1e-10) / std::log(1e-10);
                    LOG_INFO("Eval: surface opacity {:.4f}: {:.3e} of the inside shows through the surface", score, see_through);
                    document["see_through"] = see_through;
                    document["surface_opacity"] = score;
                }
            } catch (const std::exception& e) {
                LOG_WARN("Eval: surface opacity not scored ({})", e.what());
            }
            write_json_file(params.dataset.output_path / std::format("green_infill_step_{}.json", iteration), document);
        }

        [[nodiscard]] nlohmann::json read_json_object(const std::filesystem::path& path) {
            std::ifstream in;
            if (!lfs::core::open_file_for_read(path, std::ios::in | std::ios::binary, in))
                return nlohmann::json::object();
            try {
                auto document = nlohmann::json::parse(in);
                if (document.is_object())
                    return document;
            } catch (const nlohmann::json::exception& e) {
                LOG_WARN("Eval: replacing unreadable '{}' ({})", lfs::core::path_to_utf8(path), e.what());
            }
            return nlohmann::json::object();
        }
    } // namespace

    namespace {
        std::pair<lfs::core::Tensor, bool> select_ssim_evaluation_mask(
            const lfs::core::Tensor& mask, const bool complete_windows_only,
            const std::string_view camera_name) {
            if (!complete_windows_only || !mask.is_valid())
                return {mask, false};
            auto complete_windows = lfs::training::erode_metrics_mask(mask, 5);
            if (complete_windows.to(lfs::core::DataType::Float32).sum().item<float>() > 0.0f)
                return {std::move(complete_windows), true};
            LOG_WARN("Eval: camera '{}' has no complete SSIM window inside the evaluated pixels; SSIM includes partial windows",
                     camera_name);
            return {mask, false};
        }
    } // namespace

    lfs::core::Tensor ssim_evaluation_mask(const lfs::core::Tensor& mask, const bool complete_windows_only,
                                           const std::string_view camera_name) {
        return select_ssim_evaluation_mask(mask, complete_windows_only, camera_name).first;
    }

    float SSIM::compute_evaluation(const lfs::core::Tensor& pred, const lfs::core::Tensor& target,
                                   const lfs::core::Tensor& mask, const bool complete_windows_only,
                                   const std::string_view camera_name, lfs::core::Tensor* const shared_map) {
        const auto [centers, complete] = select_ssim_evaluation_mask(mask, complete_windows_only, camera_name);
        // Erosion selects centers, not sample support. These windows already
        // exclude ignored input, so retain their original statistics exactly.
        return compute_impl(pred, target, centers, !complete, shared_map);
    }

    lfs::Error evaluation_error(std::string detail, const lfs::core::SourceSite site) {
        return lfs::make_error(lfs::ErrorInit{
            .code = lfs::ErrorCode::Internal,
            .domain = lfs::ErrorDomain::Training,
            .user_message = detail,
            .detail = std::move(detail),
            .detection = site,
        });
    }

    lfs::Result<EvaluationMesh> load_evaluation_mesh(
        const std::filesystem::path& path, const std::array<float, 3>& training_origin) {
        lfs::io::LoadOptions options;
        options.mesh_geometry_only = true;
        auto loaded = lfs::io::Loader::create()->load(path, options);
        if (!loaded)
            return evaluation_error(loaded.error().format(), LFS_SOURCE_SITE_CURRENT());
        const auto* mesh = std::get_if<std::shared_ptr<lfs::core::MeshData>>(&loaded->data);
        if (!mesh || !*mesh)
            return evaluation_error("the file does not contain a triangle mesh", LFS_SOURCE_SITE_CURRENT());
        const auto& data = **mesh;
        if (!data.indices.is_valid() || data.indices.numel() == 0)
            return evaluation_error("the mesh has no triangles", LFS_SOURCE_SITE_CURRENT());
        assert(data.vertices.ndim() == 2 && data.vertices.shape()[1] == 3);
        assert(data.indices.ndim() == 2 && data.indices.shape()[1] == 3);

        const auto positions = data.vertices.cpu().contiguous().to_vector();
        std::array<float, 3> lower{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                                   std::numeric_limits<float>::max()};
        std::array<float, 3> upper{std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                                   std::numeric_limits<float>::lowest()};
        for (size_t i = 0; i < positions.size(); ++i) {
            lower[i % 3] = std::min(lower[i % 3], positions[i]);
            upper[i % 3] = std::max(upper[i % 3], positions[i]);
        }
        const float diagonal = std::hypot(upper[0] - lower[0], upper[1] - lower[1], upper[2] - lower[2]);

        const auto origin = lfs::core::Tensor::from_vector(
            {training_origin[0], training_origin[1], training_origin[2]},
            lfs::core::TensorShape({1, 3}), lfs::core::Device::GPU);
        return EvaluationMesh{
            .vertices = (data.vertices.to(lfs::core::Device::GPU) - origin).contiguous(),
            .indices = data.indices.to(lfs::core::Device::GPU).contiguous(),
            .z_near = std::max(1.0e-6f, 1.0e-4f * diagonal)};
    }

    lfs::Result<lfs::core::SplatData> load_evaluation_splat(
        const std::filesystem::path& path, const std::array<float, 3>& training_origin) {
        if (!lfs::io::is_gaussian_splat_ply(path))
            return evaluation_error("the file is not a splat PLY", LFS_SOURCE_SITE_CURRENT());
        auto loaded = lfs::io::Loader::create()->load(path);
        if (!loaded)
            return evaluation_error(loaded.error().format(), LFS_SOURCE_SITE_CURRENT());
        auto* const splat = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&loaded->data);
        if (!splat || !*splat || (*splat)->size() == 0)
            return evaluation_error("the file does not contain splats", LFS_SOURCE_SITE_CURRENT());
        auto model = std::move(**splat);
        model.set_sh_degree(0);
        assert(model.means().ndim() == 2 && model.means().shape()[1] == 3);
        const auto origin = lfs::core::Tensor::from_vector(
            {training_origin[0], training_origin[1], training_origin[2]},
            lfs::core::TensorShape({1, 3}), model.means().device());
        model.means() = (model.means() - origin).contiguous();
        return model;
    }

    lfs::Result<lfs::core::Tensor> load_evaluation_points(
        const std::filesystem::path& path, const std::array<float, 3>& training_origin) {
        lfs::core::Tensor means;
        if (lfs::io::is_gaussian_splat_ply(path)) {
            auto loaded = lfs::io::Loader::create()->load(path);
            if (!loaded)
                return evaluation_error(loaded.error().format(), LFS_SOURCE_SITE_CURRENT());
            const auto* splat = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&loaded->data);
            if (!splat || !*splat)
                return evaluation_error("the file does not contain splats", LFS_SOURCE_SITE_CURRENT());
            means = (*splat)->means();
        } else {
            auto cloud = lfs::io::load_ply_point_cloud(path);
            if (!cloud)
                return evaluation_error(cloud.error(), LFS_SOURCE_SITE_CURRENT());
            means = cloud->means;
        }
        if (!means.is_valid() || means.numel() == 0)
            return evaluation_error("the file has no points", LFS_SOURCE_SITE_CURRENT());
        assert(means.ndim() == 2 && means.shape()[1] == 3);
        const auto origin = lfs::core::Tensor::from_vector(
            {training_origin[0], training_origin[1], training_origin[2]},
            lfs::core::TensorShape({1, 3}), lfs::core::Device::GPU);
        return (means.to(lfs::core::Device::GPU).to(lfs::core::DataType::Float32) - origin).contiguous();
    }

    std::array<std::array<float, 3>, 8> axis_aligned_box_corners(
        const std::array<float, 6>& box, const std::array<float, 3>& training_origin) {
        std::array<std::array<float, 3>, 8> corners{};
        for (size_t corner = 0; corner < corners.size(); ++corner) {
            for (size_t axis = 0; axis < 3; ++axis) {
                assert(box[axis] < box[axis + 3]);
                corners[corner][axis] = box[(corner >> axis) & 1 ? axis + 3 : axis] - training_origin[axis];
            }
        }
        return corners;
    }

    EvaluationMesh make_evaluation_box(const std::array<std::array<float, 3>, 8>& corners, const bool invert) {
        std::vector<float> vertices;
        vertices.reserve(8 * 3);
        for (const auto& corner : corners)
            vertices.insert(vertices.end(), corner.begin(), corner.end());
        static const std::vector<int> faces{0, 2, 6, 0, 6, 4, 1, 3, 7, 1, 7, 5,
                                            0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
                                            0, 1, 3, 0, 3, 2, 4, 5, 7, 4, 7, 6};
        const auto& a = corners[0];
        const auto& b = corners[7];
        const float diagonal = std::hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        return EvaluationMesh{
            .vertices = lfs::core::Tensor::from_vector(vertices, lfs::core::TensorShape({8, 3}), lfs::core::Device::GPU),
            .indices = lfs::core::Tensor::from_vector(faces, lfs::core::TensorShape({12, 3}), lfs::core::Device::GPU),
            .z_near = std::max(1.0e-6f, 1.0e-4f * diagonal),
            .invert = invert};
    }

    namespace {
        core::Tensor geometry_mask(const EvaluationMaskSources& sources, const core::Camera& camera,
                                   const EvaluationRenderGeometry& geometry,
                                   const core::UndistortParams* lens = nullptr,
                                   const core::NativeLens* native_lens = nullptr) {
            const auto R = camera.R().cpu().contiguous().to_vector();
            const auto T = camera.T().cpu().contiguous().to_vector();
            const MeshMaskCamera grid{
                {R[0], R[1], R[2], T[0], R[3], R[4], R[5], T[1], R[6], R[7], R[8], T[2]},
                lens ? lens->src_fx : geometry.fx,
                lens ? lens->src_fy : geometry.fy,
                lens ? lens->src_cx : geometry.cx,
                lens ? lens->src_cy : geometry.cy,
                lens ? lens->src_width : geometry.width,
                lens ? lens->src_height : geometry.height};
            if (const auto* mesh = sources.mesh) {
                assert(native_lens == nullptr);
                auto coverage = lens
                                    ? rasterize_mesh_coverage(mesh->vertices, mesh->indices, grid,
                                                              core::inverse_distortion_sample_map(*lens, nullptr), *lens, mesh->z_near)
                                    : rasterize_mesh_coverage(mesh->vertices, mesh->indices, grid, mesh->z_near);
                if (mesh->invert)
                    coverage = coverage.eq(0).to(core::DataType::UInt8);
                return coverage;
            }
            const auto& points = *sources.points;
            if (native_lens)
                return splat_point_coverage(points.means, grid, points.radius, points.close, *native_lens);
            return splat_point_coverage(points.means, grid, points.radius, points.close, lens);
        }

        // Renders the splat mask apart from the scored image. The alpha is read before the renderer goes away.
        class SplatMaskRenderer {
        public:
            core::Tensor alpha(const EvaluationSplat& mask, core::Camera& camera,
                               const core::param::TrainingParameters& params,
                               const core::Tensor& background, const float dilation) {
                const auto backend = core::default_gpu_backend();
                const auto& ops = training_ops(backend);
                auto& model = const_cast<core::SplatData&>(mask.model);
                auto bg = background.is_valid() ? background : core::Tensor::zeros({3}, core::Device::GPU);
                core::Tensor alpha;
                try {
                    if (renders_with_gut(params)) {
                        if (!ops.gsplat)
                            throw std::runtime_error(*unavailable_training_family(backend, Family::Gsplat));
                        if (!gsplat_.backend)
                            gsplat_.backend = ops.gsplat->create();
                        alpha = gsplat_infer(*ops.gsplat, gsplat_, camera, model, bg, 1.0f, params.optimization.mip_filter).alpha;
                    } else {
                        if (!ops.fast)
                            throw std::runtime_error(*unavailable_training_family(backend, Family::Fast));
                        if (!fast_.backend)
                            fast_.backend = ops.fast->create();
                        alpha = fast_infer(*ops.fast, fast_, camera, model, bg, params.optimization.mip_filter, {}, false,
                                           dilation)
                                    .alpha;
                    }
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("splat mask render failed: ") + e.what());
                }
                if (!alpha.is_valid())
                    throw std::runtime_error("splat mask render has no alpha");
                alpha.set_stream(core::TensorExecutionTarget::current());
                return alpha;
            }

        private:
            gpu_ops::GsplatSaved gsplat_;
            gpu_ops::FastSaved fast_;
        };

        struct ParentRender {
            std::vector<core::Camera*> siblings;
            const EvaluationViewSource* source;
            SourceImage stitched;

            lfs::Result<EvaluationRenderResult> render(const EvaluationViewInputs& inputs, const core::param::TrainingParameters& params, const EvaluationMaskSources& masks, const core::Tensor& background) {
                std::vector<FaceImage> images;
                SplatMaskRenderer mask_renderer;
                const auto save = [](const core::Tensor& image) {
                    if (!image.is_valid())
                        return core::Tensor{};
                    image.sync_to_stream(core::TensorExecutionTarget::current());
                    return image.contiguous().clone();
                };
                for (auto* face : siblings) {
                    auto p = core::prepare_undistort_params(face->undistort_params(), inputs.source_width, inputs.source_height,
                                                            params.dataset.resize_factor, params.dataset.max_width);
                    core::Camera camera(*face, face->world_view_transform());
                    camera.set_image_dimensions(p.dst_width, p.dst_height);
                    core::Tensor coverage;
                    if (masks.mesh || masks.points) {
                        coverage = geometry_mask(masks, camera, {p.dst_width, p.dst_height, p.dst_fx, p.dst_fy, p.dst_cx, p.dst_cy, true})
                                       .to(core::DataType::Float32);
                    } else if (masks.splat) {
                        coverage = squeeze_to_hw(mask_renderer.alpha(*masks.splat, camera, params, background, 1.f))
                                       .ge(masks.splat->opacity)
                                       .to(core::DataType::Float32);
                    }
                    auto rendered = source->render(*face, camera, 1.f);
                    if (!rendered)
                        return std::move(rendered.error());
                    const auto& out = rendered->output;
                    const size_t h = static_cast<size_t>(p.dst_height);
                    const size_t w = static_cast<size_t>(p.dst_width);
                    const auto valid_3chw = [&](const core::Tensor& t) {
                        return t.is_valid() && t.device() == core::Device::GPU &&
                               t.dtype() == core::DataType::Float32 &&
                               t.shape() == core::TensorShape({3, h, w});
                    };
                    const auto normalize_hw = [&](const core::Tensor& t) -> std::optional<core::Tensor> {
                        if (!t.is_valid())
                            return core::Tensor{};
                        if (t.device() != core::Device::GPU || t.dtype() != core::DataType::Float32)
                            return std::nullopt;
                        auto hw = squeeze_to_hw(t);
                        if (hw.ndim() != 2 || hw.shape()[0] != h || hw.shape()[1] != w)
                            return std::nullopt;
                        return save(hw);
                    };
                    if (!valid_3chw(out.image))
                        return evaluation_error("Invalid pinhole render dimensions", LFS_SOURCE_SITE_CURRENT());
                    if (rendered->raw_image.is_valid() && !valid_3chw(rendered->raw_image))
                        return evaluation_error("Invalid pinhole raw image plane", LFS_SOURCE_SITE_CURRENT());
                    if (out.normal.is_valid() && !valid_3chw(out.normal))
                        return evaluation_error("Invalid pinhole normal plane", LFS_SOURCE_SITE_CURRENT());
                    const auto alpha_hw = normalize_hw(out.alpha);
                    const auto depth_hw = normalize_hw(out.depth);
                    const auto cov_hw = normalize_hw(coverage);
                    if (!alpha_hw || !depth_hw || !cov_hw)
                        return evaluation_error("Invalid pinhole auxiliary render plane", LFS_SOURCE_SITE_CURRENT());
                    images.push_back({p, save(out.image), save(rendered->raw_image), *alpha_hw, *depth_hw, save(out.normal), *cov_hw});
                }
                const auto consistent = [&](auto member) {
                    const bool any = std::ranges::any_of(images, [&](const FaceImage& img) { return (img.*member).is_valid(); });
                    const bool all = std::ranges::all_of(images, [&](const FaceImage& img) { return (img.*member).is_valid(); });
                    return !any || all;
                };
                if (!consistent(&FaceImage::raw) || !consistent(&FaceImage::alpha) ||
                    !consistent(&FaceImage::depth) || !consistent(&FaceImage::normal) ||
                    !consistent(&FaceImage::coverage)) {
                    return evaluation_error("Inconsistent optional render planes across sibling pinhole views",
                                            LFS_SOURCE_SITE_CURRENT());
                }
                stitched = training_op_extensions(core::default_gpu_backend()).lens->stitch_faces(images, inputs.user_mask);
                EvaluationRenderResult result;
                result.output.image = stitched.rgb;
                result.output.alpha = stitched.alpha;
                result.output.normal = stitched.normal;
                result.output.depth = stitched.depth;
                result.output.width = inputs.source_width;
                result.output.height = inputs.source_height;
                result.raw_image = stitched.raw;
                return result;
            }
        };
    } // namespace

    static lfs::Result<PreparedEvaluationView> prepare_view(
        lfs::core::Camera& camera,
        const lfs::core::param::TrainingParameters& params,
        const EvaluationRenderFn& render,
        const EvaluationViewInputs* cached_inputs,
        lfs::io::PipelinedImageLoader* image_loader,
        const EvaluationMaskSources& mask_sources,
        const lfs::core::Tensor& background,
        const int warp_supersample, const bool depth_is_alpha_accumulated,
        ParentRender* parent, const std::shared_ptr<const lfs::io::video::CubeLut>& input_lut) {
        assert(warp_supersample >= 1);
        const auto* mesh = mask_sources.mesh;
        const auto* points = mask_sources.points;
        const auto* mask_folder = mask_sources.folder;
        const auto* mask_splat = mask_sources.splat;
        RestoreCameraImageDimensions restore_dimensions{
            camera, camera.image_width(), camera.image_height(), camera.image_size_loaded()};

        EvaluationViewInputs inputs;
        std::optional<lfs::core::UndistortParams> scaled_undistort;
        std::unique_ptr<lfs::io::PipelinedImageLoader> fallback_image_loader;
        try {
            // A prepared camera trains and renders in its undistorted grid whatever --undistort says, so it is
            // scored in that grid, or warped back into its source lens.
            const bool undistorted_reference = camera.is_undistort_prepared() && !score_distorted_grid(camera, params);
            if (cached_inputs) {
                inputs = *cached_inputs;
                if (!inputs.gt_image.is_valid() || inputs.source_width <= 0 ||
                    inputs.source_height <= 0) {
                    return evaluation_error("cached evaluation inputs are invalid", LFS_SOURCE_SITE_CURRENT());
                }
            } else {
                if (!image_loader) {
                    fallback_image_loader = make_eval_image_loader(params);
                    image_loader = fallback_image_loader.get();
                }
                inputs.bit_depth = evaluation_bit_depth(camera.image_path(), params.optimization.eval_bit_depth);
                const auto load_params = evaluation_load_params(camera, params, input_lut);
                inputs.gt_image = image_loader->load_image_immediate(camera.image_path(), load_params);
                if (!inputs.gt_image.is_valid() || inputs.gt_image.ndim() != 3 ||
                    inputs.gt_image.shape()[0] != 3)
                    return evaluation_error("failed to load evaluation image", LFS_SOURCE_SITE_CURRENT());
                if (!load_params.output_uint8)
                    inputs.gt_image = image_for_metrics(inputs.gt_image.to(lfs::core::DataType::Float32), inputs.bit_depth);

                if (undistorted_reference) {
                    auto [source_width, source_height, source_channels] =
                        lfs::core::get_image_info(camera.image_path());
                    if (source_width <= 0 || source_height <= 0 || source_channels <= 0)
                        return evaluation_error("failed to read evaluation image dimensions", LFS_SOURCE_SITE_CURRENT());
                    inputs.source_width = source_width;
                    inputs.source_height = source_height;
                } else {
                    inputs.source_height = static_cast<int>(inputs.gt_image.shape()[1]);
                    inputs.source_width = static_cast<int>(inputs.gt_image.shape()[2]);
                }
            }

            if (camera.is_undistort_prepared()) {
                scaled_undistort = lfs::core::prepare_undistort_params(
                    camera.undistort_params(), inputs.source_width, inputs.source_height,
                    params.dataset.resize_factor, params.dataset.max_width);
            }

            if (undistorted_reference && scaled_undistort) {
                if (inputs.gt_image.ndim() != 3 || inputs.gt_image.shape()[0] != 3 ||
                    static_cast<int>(inputs.gt_image.shape()[1]) != scaled_undistort->dst_height ||
                    static_cast<int>(inputs.gt_image.shape()[2]) != scaled_undistort->dst_width) {
                    return evaluation_error("undistorted evaluation image does not match the training grid",
                                            LFS_SOURCE_SITE_CURRENT());
                }
            }

            if (!cached_inputs) {
                if (mask_folder) {
                    const auto mask_path = mask_folder->find(
                        scaled_undistort && is_view(*scaled_undistort)
                            ? lfs::core::photograph_image_name(camera.image_name())
                            : camera.image_name());
                    if (mask_path.empty())
                        return evaluation_error(std::format("no evaluation mask for '{}' in the mask folder",
                                                            camera.image_name()),
                                                LFS_SOURCE_SITE_CURRENT());
                    inputs.user_mask = camera.load_mask_file(
                        mask_path, params.dataset.resize_factor, params.dataset.max_width,
                        false, params.optimization.mask_threshold, true,
                        undistorted_reference);
                    if (inputs.user_mask.shape() != lfs::core::TensorShape({inputs.gt_image.shape()[1], inputs.gt_image.shape()[2]}))
                        return evaluation_error(std::format("evaluation mask '{}' does not match the image size",
                                                            lfs::core::path_to_utf8(mask_path)),
                                                LFS_SOURCE_SITE_CURRENT());
                } else if (!mesh && eval_uses_masks(params.optimization.mask_mode)) {
                    auto mask_config = metrics_mask_config_from(params);
                    mask_config.apply_undistortion = undistorted_reference;
                    mask_config.replace_gt_image = false;
                    const bool alpha_as_mask = params.optimization.use_alpha_as_mask &&
                                               camera.has_alpha();
                    inputs.user_mask = lfs::training::load_eval_mask(
                        &camera, inputs.gt_image, alpha_as_mask, mask_config);
                }
                if (params.optimization.mask_mode == lfs::core::param::MaskMode::None &&
                    params.optimization.use_alpha_as_mask && camera.has_alpha()) {
                    auto alpha_config = metrics_mask_config_from(params);
                    alpha_config.apply_undistortion = undistorted_reference;
                    const auto alpha = lfs::training::load_eval_alpha(camera, alpha_config);
                    if (alpha.numel() != inputs.gt_image.shape()[1] * inputs.gt_image.shape()[2])
                        return evaluation_error("evaluation alpha does not match the evaluation image",
                                                LFS_SOURCE_SITE_CURRENT());
                    const auto& color = params.optimization.bg_color;
                    inputs.gt_image = composite_over_background(
                        inputs.gt_image, alpha,
                        background.is_valid() ? background
                                              : lfs::core::Tensor::from_vector(
                                                    std::vector<float>{color[0], color[1], color[2]}, {3},
                                                    lfs::core::Device::GPU));
                }
            }

            EvaluationRenderGeometry geometry;
            std::optional<lfs::core::UndistortParams> inverse_warp;
            std::optional<lfs::core::Camera> scoped_camera;
            lfs::core::Camera* render_camera = &camera;
            int render_width = inputs.source_width;
            int render_height = inputs.source_height;
            float dilation_scale = 1.0f;
            const bool distorted_evaluation =
                scaled_undistort && !undistorted_reference && !parent;
            const bool native_gut_evaluation = distorted_evaluation && renders_with_gut(params);
            const bool warp_to_distorted = distorted_evaluation && !native_gut_evaluation;
            // Geometric masks follow the lens the scored image was taken with: the source lens when
            // evaluating distorted images, and the camera's own lens when GUT renders it without
            // --undistort. Native FastGS projects them through its own lens below.
            std::optional<lfs::core::UndistortParams> mask_lens;
            if (distorted_evaluation) {
                mask_lens = scaled_undistort;
            } else if (renders_with_gut(params) && !camera.is_undistort_prepared() && camera.has_distortion()) {
                camera.precompute_undistortion();
                if (camera.is_undistort_precomputed())
                    mask_lens = lfs::core::prepare_undistort_params(
                        camera.undistort_params(), inputs.source_width, inputs.source_height,
                        params.dataset.resize_factor, params.dataset.max_width);
            }

            if (parent) {
                const auto& lens = *scaled_undistort;
                geometry = {inputs.source_width, inputs.source_height, lens.src_fx, lens.src_fy, lens.src_cx, lens.src_cy, false};
            } else if (native_gut_evaluation) {
                const auto& native = camera.undistort_params();
                const float source_scale_x = static_cast<float>(inputs.source_width) /
                                             static_cast<float>(native.src_width);
                const float source_scale_y = static_cast<float>(inputs.source_height) /
                                             static_cast<float>(native.src_height);
                scoped_camera.emplace(
                    camera.R(), camera.T(),
                    native.src_fx * source_scale_x, native.src_fy * source_scale_y,
                    native.src_cx * source_scale_x, native.src_cy * source_scale_y,
                    camera.radial_distortion(), camera.tangential_distortion(),
                    camera.camera_model_type(), camera.image_name(), camera.image_path(),
                    camera.mask_path(), inputs.source_width, inputs.source_height,
                    camera.uid(), camera.camera_id(), camera.depth_path(), camera.normal_path());
                if (auto extras = camera.extra_mask_paths(); !extras.empty())
                    scoped_camera->set_extra_mask_paths(std::move(extras));
                render_camera = &*scoped_camera;
                const auto [fx, fy, cx, cy] = render_camera->get_intrinsics();
                geometry = {
                    .width = inputs.source_width,
                    .height = inputs.source_height,
                    .fx = fx,
                    .fy = fy,
                    .cx = cx,
                    .cy = cy,
                    .undistorted = false};
            } else if (scaled_undistort) {
                const int factor = warp_to_distorted ? warp_supersample : 1;
                scoped_camera.emplace(camera, camera.world_view_transform());
                scoped_camera->set_image_dimensions(
                    scaled_undistort->dst_width * factor,
                    scaled_undistort->dst_height * factor);
                render_camera = &*scoped_camera;
                render_width = render_camera->image_width();
                render_height = render_camera->image_height();
                const auto [fx, fy, cx, cy] = render_camera->get_intrinsics();
                if (warp_to_distorted) {
                    inverse_warp = *scaled_undistort;
                    inverse_warp->dst_width = render_width;
                    inverse_warp->dst_height = render_height;
                    inverse_warp->dst_fx = fx;
                    inverse_warp->dst_fy = fy;
                    inverse_warp->dst_cx = cx;
                    inverse_warp->dst_cy = cy;
                    dilation_scale = static_cast<float>(factor * factor);
                    geometry = {
                        .width = inputs.source_width,
                        .height = inputs.source_height,
                        .fx = inverse_warp->src_fx,
                        .fy = inverse_warp->src_fy,
                        .cx = inverse_warp->src_cx,
                        .cy = inverse_warp->src_cy,
                        .undistorted = false};
                } else {
                    geometry = {
                        .width = render_width,
                        .height = render_height,
                        .fx = fx,
                        .fy = fy,
                        .cx = cx,
                        .cy = cy,
                        .undistorted = true};
                }
            } else {
                restore_dimensions.set(inputs.source_width, inputs.source_height);
                const auto [fx, fy, cx, cy] = camera.get_intrinsics();
                geometry = {
                    .width = inputs.source_width,
                    .height = inputs.source_height,
                    .fx = fx,
                    .fy = fy,
                    .cx = cx,
                    .cy = cy,
                    .undistorted = false};
            }

            // FastGS renders an unrectified fisheye or distorted pinhole through its native lens: pixels without a ray
            // in its lens domain are not scored, and point masks project through the same lens.
            std::optional<core::NativeLens> native_lens;
            if (!renders_with_gut(params) && !parent && !scaled_undistort && fast_projects_native_lens(camera)) {
                auto lens = resolve_fastgs_lens(camera);
                if (!lens)
                    return std::move(lens).error();
                native_lens = *lens;
                if (mesh)
                    return evaluation_error("mesh evaluation masks need pinhole views; evaluate fisheye or distorted "
                                            "cameras with them under --undistort or --gut",
                                            LFS_SOURCE_SITE_CURRENT());
            }

            const auto consumer = lfs::core::TensorExecutionTarget::current();
            // The rasterizers hand out per-thread output buffers that the next render overwrites, so the splat mask
            // renders before the scored image and keeps only its coverage. Same camera and rasterizer as the scored
            // image, so it follows the same lens.
            core::Tensor coverage;
            if (mask_splat && !parent) {
                SplatMaskRenderer mask_renderer;
                auto alpha = mask_renderer.alpha(*mask_splat, *render_camera, params, background, dilation_scale);
                if (warp_to_distorted)
                    alpha = lfs::core::distort_mask_to_source_area(alpha, *inverse_warp, alpha.stream());
                coverage = squeeze_to_hw(alpha).ge(mask_splat->opacity).to(lfs::core::DataType::UInt8);
            }

            auto rendered = parent ? parent->render(inputs, params, mask_sources, background) : render(*render_camera, dilation_scale);
            if (!rendered)
                return std::move(rendered.error());
            if (!rendered->output.image.is_valid())
                return evaluation_error("evaluation render is empty", LFS_SOURCE_SITE_CURRENT());

            assert(rendered->output.image.ndim() == 3);
            assert(rendered->output.image.shape()[0] == 3);
            assert(rendered->output.image.shape()[1] == static_cast<size_t>(render_height));
            assert(rendered->output.image.shape()[2] == static_cast<size_t>(render_width));
            if (rendered->raw_image.is_valid()) {
                assert(rendered->raw_image.ndim() == 3);
                assert(rendered->raw_image.shape() == rendered->output.image.shape());
            }

            // The render may finish on another stream; everything below runs on the caller's.
            for (auto* produced : {&rendered->output.image, &rendered->raw_image, &rendered->output.alpha,
                                   &rendered->output.depth, &rendered->output.normal}) {
                if (produced->is_valid())
                    produced->set_stream(consumer);
            }

            auto metric_mask = inputs.user_mask;
            lfs::core::Tensor validity_mask;
            if (warp_to_distorted) {
                rendered->output.image = lfs::core::distort_image_to_source(
                    rendered->output.image, *inverse_warp, validity_mask,
                    rendered->output.image.stream());
                assert(validity_mask.ndim() == 2);
                assert(validity_mask.shape()[0] == static_cast<size_t>(inputs.source_height));
                assert(validity_mask.shape()[1] == static_cast<size_t>(inputs.source_width));
                if (rendered->raw_image.is_valid()) {
                    lfs::core::Tensor raw_validity;
                    rendered->raw_image = lfs::core::distort_image_to_source(
                        rendered->raw_image, *inverse_warp, raw_validity,
                        rendered->raw_image.stream());
                }
                if (rendered->output.alpha.is_valid()) {
                    rendered->output.alpha = lfs::core::distort_mask_to_source_area(
                        rendered->output.alpha, *inverse_warp,
                        rendered->output.alpha.stream());
                }
                if (rendered->output.depth.is_valid()) {
                    rendered->output.depth = depth_is_alpha_accumulated
                                                 ? lfs::core::distort_mask_to_source_area(
                                                       rendered->output.depth, *inverse_warp,
                                                       rendered->output.depth.stream())
                                                 : lfs::core::distort_depth_to_source_area(
                                                       rendered->output.depth, *inverse_warp,
                                                       rendered->output.depth.stream());
                }
                if (rendered->output.normal.is_valid()) {
                    rendered->output.normal = lfs::core::distort_normal_to_source_area(
                        rendered->output.normal, *inverse_warp,
                        rendered->output.normal.stream());
                }
            } else if (parent) {
                validity_mask = parent->stitched.validity;
            } else if (native_lens) {
                validity_mask = native_lens_validity(camera, *native_lens);
            }
            if (validity_mask.is_valid()) {
                const auto validity_float = validity_mask.to(lfs::core::DataType::Float32);
                const auto apply_validity = [&validity_float](lfs::core::Tensor& value) {
                    if (!value.is_valid())
                        return;
                    if (value.ndim() == 2) {
                        value = value * validity_float;
                    } else if (value.ndim() == 3) {
                        value = value * validity_float.unsqueeze(0).expand(
                                            {static_cast<int>(value.shape()[0]),
                                             static_cast<int>(validity_float.shape()[0]),
                                             static_cast<int>(validity_float.shape()[1])});
                    }
                };
                apply_validity(rendered->output.alpha);
                apply_validity(rendered->output.depth);
                apply_validity(rendered->output.normal);
                rendered->output.width = inputs.source_width;
                rendered->output.height = inputs.source_height;
                if (metric_mask.is_valid()) {
                    assert(metric_mask.ndim() == 2);
                    assert(metric_mask.shape() == validity_mask.shape());
                    metric_mask = (metric_mask.to(lfs::core::DataType::Float32) *
                                   validity_mask.to(lfs::core::DataType::Float32))
                                      .gt(0.5f)
                                      .to(lfs::core::DataType::UInt8)
                                      .contiguous();
                } else {
                    metric_mask = validity_mask;
                }
            }

            const auto corner_wedges =
                camera.has_alpha() ? std::optional<CornerWedges>{}
                                   : find_corner_wedges(inputs.gt_image, kResampledPhotoReach);
            if (corner_wedges) {
                const auto outside_wedges = corner_wedge_weight(*corner_wedges, 0, 0, corner_wedges->width,
                                                                corner_wedges->height);
                const auto without_wedges = [&outside_wedges](const lfs::core::Tensor& mask) {
                    const auto kept = mask.is_valid() ? mask.to(lfs::core::DataType::Float32) * outside_wedges
                                                      : outside_wedges;
                    return kept.gt(0.5f).to(lfs::core::DataType::UInt8).contiguous();
                };
                validity_mask = without_wedges(validity_mask);
                metric_mask = without_wedges(metric_mask);
            }

            if (const auto range = lfs::core::param::parse_eval_mask_depth(params.optimization.eval_mask)) {
                if (!rendered->output.depth.is_valid() || !rendered->output.alpha.is_valid())
                    return evaluation_error("a depth evaluation mask needs rendered depth and alpha",
                                            LFS_SOURCE_SITE_CURRENT());
                const auto alpha = squeeze_to_hw(rendered->output.alpha);
                const auto depth = squeeze_to_hw(rendered->output.depth);
                assert(alpha.ndim() == 2 && alpha.shape() == depth.shape());
                // Both rasterizers return alpha-weighted accumulated depth.
                const auto expected = depth / alpha.clamp_min(1.0e-6f);
                const auto coverage = (alpha.gt(0.5f) && expected.ge((*range)[0]) && expected.le((*range)[1]))
                                          .to(lfs::core::DataType::UInt8);
                metric_mask = validity_mask.is_valid()
                                  ? (coverage.to(lfs::core::DataType::Float32) *
                                     validity_mask.to(lfs::core::DataType::Float32))
                                        .gt(0.5f)
                                        .to(lfs::core::DataType::UInt8)
                                        .contiguous()
                                  : coverage.contiguous();
                if (metric_mask.to(lfs::core::DataType::Float32).sum().item<float>() <= 0.0f)
                    return evaluation_error("depth mask covers no evaluated pixel", LFS_SOURCE_SITE_CURRENT());
            }

            if (parent && parent->stitched.coverage.is_valid())
                coverage = parent->stitched.coverage.to(core::DataType::UInt8);
            else if (!parent && (points || mesh))
                coverage = geometry_mask(mask_sources, camera, geometry,
                                         mask_lens ? &*mask_lens : nullptr, native_lens ? &*native_lens : nullptr);
            if (coverage.is_valid()) {
                metric_mask = validity_mask.is_valid()
                                  ? (coverage.to(core::DataType::Float32) * validity_mask.to(core::DataType::Float32))
                                        .gt(0.5f)
                                        .to(core::DataType::UInt8)
                                        .contiguous()
                                  : coverage.contiguous();
                if (metric_mask.to(core::DataType::Float32).sum().item<float>() <= 0.0f)
                    return evaluation_error(std::string(mesh ? "mesh" : points ? "point"
                                                                               : "splat") +
                                                " mask covers no evaluated pixel",
                                            LFS_SOURCE_SITE_CURRENT());
            }

            if (rendered->raw_image.is_valid())
                rendered->raw_image = rendered->raw_image.clamp(0.0f, 1.0f);
            auto unrounded_image = params.optimization.calibration_correction ? rendered->output.image
                                                                              : lfs::core::Tensor{};
            rendered->output.image = image_for_metrics(rendered->output.image, inputs.bit_depth);

            assert(inputs.gt_image.ndim() == 3);
            assert(inputs.gt_image.shape()[0] == 3);
            assert(rendered->output.image.shape() == inputs.gt_image.shape());
            if (rendered->raw_image.is_valid()) {
                assert(rendered->raw_image.ndim() == 3);
                assert(rendered->raw_image.shape() == inputs.gt_image.shape());
            }
            if (metric_mask.is_valid()) {
                assert(metric_mask.ndim() == 2);
                assert(metric_mask.shape()[0] == inputs.gt_image.shape()[1]);
                assert(metric_mask.shape()[1] == inputs.gt_image.shape()[2]);
            }

            const bool user_mask_applied = inputs.user_mask.is_valid() || mesh != nullptr || points != nullptr ||
                                           mask_splat != nullptr ||
                                           lfs::core::param::is_eval_mask_depth(params.optimization.eval_mask);
            return PreparedEvaluationView{
                .inputs = std::move(inputs),
                .output = std::move(rendered->output),
                .raw_image = std::move(rendered->raw_image),
                .unrounded_image = std::move(unrounded_image),
                .metric_mask = std::move(metric_mask),
                .validity_mask = std::move(validity_mask),
                .render_geometry = geometry,
                .validity_mask_applied = parent || warp_to_distorted || native_lens || corner_wedges.has_value(),
                .erode_ssim_mask = parent || warp_to_distorted || mesh != nullptr || points != nullptr || mask_folder != nullptr ||
                                   mask_splat != nullptr || corner_wedges.has_value() ||
                                   lfs::core::param::is_eval_mask_depth(params.optimization.eval_mask),
                .user_mask_applied = user_mask_applied};
        } catch (const std::exception& e) {
            // LFS-CENSUS-OK(empty-catch): converted into a typed evaluation error
            return evaluation_error(e.what(), LFS_SOURCE_SITE_CURRENT());
        }
    }

    lfs::Result<PreparedEvaluationView> prepare_evaluation_view(
        core::Camera& camera, const core::param::TrainingParameters& params,
        const EvaluationRenderFn& render, const EvaluationViewInputs* cached_inputs,
        lfs::io::PipelinedImageLoader* image_loader, const EvaluationMaskSources& mask_sources,
        const core::Tensor& background, int warp_supersample,
        const std::shared_ptr<const lfs::io::video::CubeLut>& input_lut) {
        // An individual live preview has only one chart available.
        if (camera.is_undistort_prepared() && is_view(camera.undistort_params()) && score_distorted_grid(camera, params)) {
            auto local = params;
            local.optimization.eval_space = core::param::EvalSpace::Undistorted;
            return prepare_view(camera, local, render, cached_inputs, image_loader, mask_sources, background,
                                warp_supersample, false, nullptr, input_lut);
        }
        return prepare_view(camera, params, render, cached_inputs, image_loader, mask_sources, background,
                            warp_supersample, false, nullptr, input_lut);
    }

    std::optional<float> mean_normal_angle_deg(
        const lfs::core::Tensor& rendered_normal,
        const lfs::core::Tensor& prior_normal,
        const lfs::core::Tensor& rendered_alpha, const float* prior_to_render) {
        if (!rendered_normal.is_valid() || !prior_normal.is_valid() || !rendered_alpha.is_valid()) {
            return std::nullopt;
        }
        if (rendered_normal.ndim() != 3 || rendered_normal.shape()[0] != 3 ||
            prior_normal.ndim() != 3 || prior_normal.shape()[0] != 3) {
            return std::nullopt;
        }
        const int height = static_cast<int>(rendered_normal.shape()[1]);
        const int width = static_cast<int>(rendered_normal.shape()[2]);
        if (height <= 0 || width <= 0) {
            return std::nullopt;
        }
        if (prior_normal.shape()[1] != static_cast<size_t>(height) ||
            prior_normal.shape()[2] != static_cast<size_t>(width)) {
            return std::nullopt;
        }

        auto alpha = squeeze_to_hw(rendered_alpha);
        if (alpha.ndim() != 2 ||
            alpha.shape()[0] != static_cast<size_t>(height) ||
            alpha.shape()[1] != static_cast<size_t>(width)) {
            return std::nullopt;
        }

        const auto rendered_cpu = rendered_normal.cpu().contiguous();
        const auto prior_cpu = prior_normal.cpu().contiguous();
        const auto alpha_cpu = alpha.cpu().contiguous();
        if (rendered_cpu.dtype() != lfs::core::DataType::Float32 ||
            prior_cpu.dtype() != lfs::core::DataType::Float32 ||
            alpha_cpu.dtype() != lfs::core::DataType::Float32) {
            return std::nullopt;
        }

        const float* const rendered = rendered_cpu.ptr<float>();
        const float* const prior = prior_cpu.ptr<float>();
        const float* const alpha_ptr = alpha_cpu.ptr<float>();
        const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);

        double sum_deg = 0.0;
        size_t count = 0;
        constexpr float kRad2Deg = 57.29577951308232f;
        for (size_t i = 0; i < hw; ++i) {
            const float a = alpha_ptr[i];
            if (!std::isfinite(a) || a <= kernels::kNormalLossMinAlpha) {
                continue;
            }
            const auto component = [&](int row) {
                if (!prior_to_render)
                    return prior[row * hw + i];
                const float* r = prior_to_render + 3 * row;
                return r[0] * prior[i] + r[1] * prior[hw + i] + r[2] * prior[2 * hw + i];
            };
            const float tx = component(0), ty = component(1), tz = component(2);
            const float nx = rendered[i];
            const float ny = rendered[hw + i];
            const float nz = rendered[2 * hw + i];
            if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz) ||
                !std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) {
                continue;
            }
            const float t_norm = std::sqrt(tx * tx + ty * ty + tz * tz);
            const float n_norm = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (t_norm < kernels::kNormalLossMinPriorNorm ||
                n_norm < kernels::kNormalLossMinRenderNorm) {
                continue;
            }
            float cos_ang = (tx * nx + ty * ny + tz * nz) / (t_norm * n_norm);
            cos_ang = std::clamp(cos_ang, -1.0f, 1.0f);
            sum_deg += static_cast<double>(std::acos(cos_ang) * kRad2Deg);
            ++count;
        }
        if (count == 0) {
            return std::nullopt;
        }
        return static_cast<float>(sum_deg / static_cast<double>(count));
    }

    std::optional<float> rendered_point_depth(const float x, const float y, const float z, const bool radial_depth) {
        const float depth = radial_depth ? std::sqrt(x * x + y * y + z * z) : z;
        if (!std::isfinite(depth) || depth <= 1.0e-6f)
            return std::nullopt;
        return depth;
    }

    std::optional<float> median_depth_absrel(
        const lfs::core::Tensor& rendered_depth,
        const std::vector<DepthAbsRelSample>& samples,
        const lfs::core::Tensor& rendered_alpha) {
        if (!rendered_depth.is_valid() || samples.empty()) {
            return std::nullopt;
        }
        auto depth = squeeze_to_hw(rendered_depth);
        if (depth.ndim() != 2) {
            return std::nullopt;
        }
        const int height = static_cast<int>(depth.shape()[0]);
        const int width = static_cast<int>(depth.shape()[1]);
        if (height <= 0 || width <= 0) {
            return std::nullopt;
        }

        const auto depth_cpu = depth.cpu().contiguous();
        if (depth_cpu.dtype() != lfs::core::DataType::Float32) {
            return std::nullopt;
        }
        const float* const depth_ptr = depth_cpu.ptr<float>();
        lfs::core::Tensor alpha_cpu;
        const float* alpha_ptr = nullptr;
        if (rendered_alpha.is_valid()) {
            auto alpha = squeeze_to_hw(rendered_alpha);
            if (alpha.ndim() != 2 || alpha.shape() != depth.shape()) {
                return std::nullopt;
            }
            alpha_cpu = alpha.cpu().contiguous();
            if (alpha_cpu.dtype() != lfs::core::DataType::Float32) {
                return std::nullopt;
            }
            alpha_ptr = alpha_cpu.ptr<float>();
        }

        std::vector<float> errors;
        errors.reserve(samples.size());
        for (const auto& sample : samples) {
            if (!std::isfinite(sample.true_depth) || sample.true_depth <= 1.0e-6f ||
                !std::isfinite(sample.u) || !std::isfinite(sample.v)) {
                continue;
            }
            if (sample.u < 0.0f || sample.v < 0.0f ||
                sample.u > static_cast<float>(width) ||
                sample.v > static_cast<float>(height)) {
                continue;
            }
            float rendered = 0.0f;
            if (alpha_ptr) {
                constexpr float kDepthAbsRelMinAlpha = 1.0e-4f;
                rendered = bilinear_sample_hw_allow_zero(depth_ptr, height, width, sample.u, sample.v);
                const float alpha = bilinear_sample_hw_allow_zero(alpha_ptr, height, width, sample.u, sample.v);
                if (!std::isfinite(alpha) || alpha < kDepthAbsRelMinAlpha) {
                    continue;
                }
                rendered /= alpha;
            } else {
                rendered = bilinear_sample_hw(depth_ptr, height, width, sample.u, sample.v);
            }
            if (!std::isfinite(rendered) || rendered <= 0.0f) {
                continue;
            }
            errors.push_back(std::abs(rendered - sample.true_depth) / sample.true_depth);
        }
        if (errors.empty()) {
            return std::nullopt;
        }
        const size_t mid = errors.size() / 2;
        std::nth_element(errors.begin(), errors.begin() + static_cast<std::ptrdiff_t>(mid), errors.end());
        if (errors.size() % 2 == 0 && mid > 0) {
            const float upper = errors[mid];
            const float lower = *std::max_element(errors.begin(), errors.begin() + static_cast<std::ptrdiff_t>(mid));
            return 0.5f * (lower + upper);
        }
        return errors[mid];
    }

    std::optional<RenderCoverage> render_coverage(const lfs::core::Tensor& rendered_alpha,
                                                  const lfs::core::Tensor& pixels,
                                                  const int height, const int width) {
        if (!rendered_alpha.is_valid())
            return std::nullopt;
        const auto alpha = squeeze_to_hw(rendered_alpha);
        if (alpha.dtype() != lfs::core::DataType::Float32 ||
            alpha.shape() != lfs::core::TensorShape({static_cast<size_t>(height), static_cast<size_t>(width)}))
            return std::nullopt;
        const auto weights = pixels.is_valid() ? mask_as_float01(pixels) : lfs::core::Tensor{};
        const float count = weights.is_valid() ? weights.sum().item<float>()
                                               : static_cast<float>(alpha.numel());
        const auto mean = [&](const lfs::core::Tensor& values) {
            return (weights.is_valid() ? values * weights : values).sum().item<float>() / count;
        };
        const auto fraction_below = [&](const float threshold) {
            return mean(alpha.lt(threshold).to(lfs::core::DataType::Float32));
        };
        const float mean_alpha = mean(alpha);
        if (!std::isfinite(mean_alpha))
            return std::nullopt;
        return RenderCoverage{.mean_alpha = mean_alpha,
                              .mean_transmittance = std::max(1.0f - mean_alpha, 0.0f),
                              .frac_alpha_lt_99 = fraction_below(0.99f),
                              .frac_alpha_lt_90 = fraction_below(0.90f)};
    }

    // Reads the rows in chunks, so the scratch stays at a few megabytes for any model size.
    std::optional<SplatOpacityStats> splat_opacity_stats(const lfs::core::SplatData& model, const size_t first_row) {
        constexpr size_t kChunkRows = size_t{1} << 20;
        const size_t rows = model.size();
        const bool has_deleted = model.deleted_mask_matches_size();
        double live = 0.0, opacity_sum = 0.0, gt_90 = 0.0, gt_99 = 0.0, lt_30 = 0.0;
        for (size_t begin = first_row; begin < rows; begin += kChunkRows) {
            const size_t end = std::min(begin + kChunkRows, rows);
            const auto opacity = model.opacity_raw().slice(0, begin, end).flatten().sigmoid();
            const auto kept = has_deleted
                                  ? model.deleted().slice(0, begin, end).logical_not().to(lfs::core::DataType::Float32)
                                  : lfs::core::Tensor{};
            const auto total = [&kept](const lfs::core::Tensor& values) {
                return static_cast<double>((kept.is_valid() ? values * kept : values).sum().item<float>());
            };
            live += kept.is_valid() ? static_cast<double>(kept.sum().item<float>()) : static_cast<double>(end - begin);
            opacity_sum += total(opacity);
            gt_90 += total(opacity.gt(0.90f).to(lfs::core::DataType::Float32));
            gt_99 += total(opacity.gt(0.99f).to(lfs::core::DataType::Float32));
            lt_30 += total(opacity.lt(0.30f).to(lfs::core::DataType::Float32));
        }
        if (!(live > 0.0) || !std::isfinite(opacity_sum))
            return std::nullopt;
        return SplatOpacityStats{.mean_opacity = static_cast<float>(opacity_sum / live),
                                 .frac_gt_90 = static_cast<float>(gt_90 / live),
                                 .frac_gt_99 = static_cast<float>(gt_99 / live),
                                 .frac_lt_30 = static_cast<float>(lt_30 / live)};
    }

    // MetricsReporter Implementation
    MetricsReporter::MetricsReporter(const std::filesystem::path& output_dir, const bool aligned_scores)
        : output_dir_(output_dir),
          csv_path_(output_dir_ / "metrics.csv"),
          txt_path_(output_dir_ / "metrics_report.txt"),
          per_image_path_(output_dir_ / "per_image_metrics.json") {
        // Create CSV header if file doesn't exist
        if (!lfs::core::native_fs::exists(csv_path_)) {
            std::ofstream csv_file;
            if (lfs::core::open_file_for_write(csv_path_, csv_file)) {
                csv_file << EvalMetrics::to_csv_header(aligned_scores) << std::endl;
                csv_file.close();
            }
            aligned_columns_ = aligned_scores;
            csv_has_rows_ = false;
        } else {
            // Rows appended to an existing file follow its header.
            std::ifstream csv_file;
            std::string header;
            if (lfs::core::open_file_for_read(csv_path_, std::ios::in | std::ios::binary, csv_file) &&
                std::getline(csv_file, header)) {
                if (header.ends_with('\r'))
                    header.pop_back();
                for (const bool aligned : {false, true}) {
                    for (const bool opacity : {false, true}) {
                        if (header != EvalMetrics::to_csv_header(aligned, opacity))
                            continue;
                        aligned_columns_ = aligned;
                        opacity_columns_ = opacity;
                        csv_has_rows_ = csv_file.peek() != std::ifstream::traits_type::eof();
                    }
                }
            }
        }
    }

    std::vector<size_t> unreachable_eval_steps(const std::vector<size_t>& eval_steps, const size_t last_iteration) {
        std::vector<size_t> unreachable;
        std::ranges::copy_if(eval_steps, std::back_inserter(unreachable),
                             [last_iteration](const size_t step) { return step > last_iteration; });
        return unreachable;
    }

    nlohmann::json add_view_evaluation(nlohmann::json document, const ViewMetrics& view, const int step,
                                       const std::string_view split, const bool pixel_sets) {
        if (!document.is_object())
            document = nlohmann::json::object();
        auto& record = document[view.image_name];
        if (!record.is_object())
            record = nlohmann::json::object();
        if (view.width > 0 && view.height > 0) {
            record["width"] = view.width;
            record["height"] = view.height;
        }
        const auto scores_of = [&view](const auto& set) {
            nlohmann::json scores = {
                {"psnr", json_metric(set.psnr)},
                {"ssim", json_metric(set.ssim)},
                {"lpips", json_metric(set.lpips)},
                {"evaluated_pixel_fraction", set.evaluated_pixel_fraction},
            };
            if (view.flip || set.flip)
                scores["flip"] = json_metric(set.flip);
            if (set.psnr_aligned || set.ssim_aligned || set.lpips_aligned) {
                scores["psnr_aligned"] = json_metric(set.psnr_aligned);
                scores["ssim_aligned"] = json_metric(set.ssim_aligned);
                scores["lpips_aligned"] = json_metric(set.lpips_aligned);
            }
            if (set.coverage) {
                scores["mean_alpha"] = set.coverage->mean_alpha;
                scores["light_through"] = set.coverage->mean_transmittance;
                scores["frac_alpha_lt_99"] = set.coverage->frac_alpha_lt_99;
            }
            if (!set.skipped_reason.empty())
                scores["skipped_reason"] = set.skipped_reason;
            return scores;
        };
        nlohmann::json entry = {
            {"step", step},
            {"split", split},
            {"bit_depth", view.bit_depth},
            {"validity_mask_applied", view.validity_mask_applied},
        };
        if (!pixel_sets) {
            entry.update(scores_of(view));
            entry["masked"] = view.masked;
        } else if (!view.skipped_reason.empty()) {
            entry["skipped_reason"] = view.skipped_reason;
        } else {
            for (const auto set : lfs::core::param::kEvalPixelSets)
                if (const auto& scores = view.sets[set])
                    entry[pixel_set_json_key(set)] = scores_of(*scores);
        }

        std::vector<nlohmann::json> evaluations;
        if (const auto existing = record.find("evaluations");
            existing != record.end() && existing->is_array()) {
            for (auto& previous : *existing) {
                if (!previous.is_object())
                    continue;
                const auto previous_step = previous.find("step");
                if (previous_step == previous.end() || !previous_step->is_number_integer())
                    continue;
                const auto previous_split = previous.find("split");
                const bool same_split = previous_split != previous.end() && previous_split->is_string() &&
                                        previous_split->get<std::string>() == split;
                if (previous_step->get<int>() != step || !same_split)
                    evaluations.push_back(std::move(previous));
            }
        }
        evaluations.push_back(std::move(entry));
        std::ranges::stable_sort(evaluations, {}, [](const nlohmann::json& e) { return e.at("step").get<int>(); });
        record["evaluations"] = std::move(evaluations);
        return document;
    }

    void MetricsReporter::add_metrics(const EvalMetrics& metrics) {
        all_metrics_.push_back(metrics);

        // Only the first scored render tells whether there is alpha to report, so its row still sets the header.
        if (!csv_has_rows_ && !opacity_columns_ && (metrics.coverage || metrics.splat_opacity)) {
            std::ofstream csv_file;
            if (lfs::core::open_file_for_write(csv_path_, csv_file)) {
                csv_file << EvalMetrics::to_csv_header(aligned_columns_, true) << std::endl;
                opacity_columns_ = true;
            }
        }
        csv_has_rows_ = true;

        // Append to CSV immediately
        std::ofstream csv_file;
        if (lfs::core::open_file_for_write(csv_path_, std::ios::app, csv_file)) {
            csv_file << metrics.to_csv_row(aligned_columns_, opacity_columns_) << std::endl;
            csv_file.close();
        }
    }

    void MetricsReporter::write_view_evaluations(const EvalMetrics& metrics, const std::string_view split) const {
        if (metrics.views.empty())
            return;
        auto document = read_json_object(per_image_path_);
        const bool pixel_sets = metrics.sets.any();
        for (const auto& view : metrics.views)
            document = add_view_evaluation(std::move(document), view, metrics.iteration, split, pixel_sets);
        write_json_file(per_image_path_, document);
    }

    void MetricsReporter::write_training_config(const lfs::core::param::TrainingParameters& params) const {
        std::error_code ec;
        lfs::core::native_fs::create_directories(output_dir_, ec);
        if (const auto saved = lfs::core::param::save_training_parameters_to_json(
                params, output_dir_ / "training_config.json");
            !saved) {
            LOG_WARN("Eval: failed to write the training configuration: {}", saved.error());
        }
    }

    void MetricsReporter::save_report() const {
        std::ofstream report_file;
        if (!lfs::core::open_file_for_write(txt_path_, report_file)) {
            std::cerr << "Failed to open report file: " << lfs::core::path_to_utf8(txt_path_) << std::endl;
            return;
        }

        // Write header
        report_file << "==============================================\n";
        report_file << "3D Gaussian Splatting Evaluation Report\n";
        report_file << "==============================================\n";
        report_file << "Output Directory: " << lfs::core::path_to_utf8(output_dir_) << "\n";
        report_file << "JPEG Decoder: " << lfs::io::PipelinedImageLoader::jpeg_decoder(lfs::core::default_gpu_backend()) << "\n";

        // Get current time
        const auto now = std::chrono::system_clock::now();
        const auto time_t_val = std::chrono::system_clock::to_time_t(now);
        std::tm tm{};
#ifdef _WIN32
        localtime_s(&tm, &time_t_val);
#else
        localtime_r(&time_t_val, &tm);
#endif
        report_file << "Generated: " << std::put_time(&tm, "%Y-%m-%d %H:%M:%S") << "\n\n";

        // Summary statistics
        if (!all_metrics_.empty()) {
            report_file << "Summary Statistics:\n";
            report_file << "------------------\n";

            // Find best metrics
            const auto best_psnr = std::max_element(all_metrics_.begin(), all_metrics_.end(),
                                                    [](const EvalMetrics& a, const EvalMetrics& b) {
                                                        return a.psnr < b.psnr;
                                                    });
            const auto best_ssim = std::max_element(all_metrics_.begin(), all_metrics_.end(),
                                                    [](const EvalMetrics& a, const EvalMetrics& b) {
                                                        return a.ssim < b.ssim;
                                                    });

            report_file << std::fixed << std::setprecision(4);
            report_file << "Best PSNR:  " << best_psnr->psnr << " (at iteration " << best_psnr->iteration << ")\n";
            report_file << "Best SSIM:  " << best_ssim->ssim << " (at iteration " << best_ssim->iteration << ")\n";

            // Final metrics
            const auto& final = all_metrics_.back();
            report_file << "\nFinal Metrics (iteration " << final.iteration << "):\n";
            if (final.sets.any())
                report_file << "Headline set: " << lfs::core::param::eval_pixel_set_name(final.headline) << "\n";
            report_file << "PSNR:  " << final.psnr << "\n";
            report_file << "SSIM:  " << final.ssim << "\n";
            if (final.lpips && std::isfinite(*final.lpips))
                report_file << "LPIPS: " << *final.lpips << "\n";
            if (final.flip && std::isfinite(*final.flip))
                report_file << "FLIP:  " << *final.flip << "\n";
            if (const auto aligned = final.aligned_scores(); !aligned.empty())
                report_file << "Aligned " << aligned << "\n";
            report_file << "Time per image: " << final.elapsed_time << " seconds\n";
            report_file << "Number of Gaussians: " << final.num_gaussians << "\n";
            report_file << "Bias (raw):  (" << final.bias_r << ", " << final.bias_g << ", " << final.bias_b << ")\n";
            report_file << "Bias (corrected):  (" << final.bias_corr_r << ", " << final.bias_corr_g << ", "
                        << final.bias_corr_b << ")\n";
            if (final.normal_angle_deg && std::isfinite(*final.normal_angle_deg)) {
                report_file << "Normal angle (deg): " << *final.normal_angle_deg << "\n";
            }
            if (final.depth_absrel && std::isfinite(*final.depth_absrel)) {
                report_file << "Depth AbsRel: " << *final.depth_absrel << "\n";
            }
            if (final.coverage)
                report_file << final.coverage->to_string() << "\n";
            if (final.splat_opacity)
                report_file << final.splat_opacity->to_string() << "\n";
            for (const auto& line : final.mask_set_summaries())
                report_file << line << "\n";
        }

        // Detailed results
        report_file << "\nDetailed Results:\n";
        report_file << "-----------------\n";
        report_file << std::setw(10) << "Iteration"
                    << std::setw(10) << "PSNR"
                    << std::setw(10) << "SSIM"
                    << std::setw(10) << "LPIPS"
                    << std::setw(15) << "Time(s/img)"
                    << std::setw(15) << "#Gaussians"
                    << "\n";
        report_file << std::string(60, '-') << "\n";

        for (const auto& m : all_metrics_) {
            report_file << std::setw(10) << m.iteration
                        << std::setw(10) << std::fixed << std::setprecision(4) << m.psnr
                        << std::setw(10) << m.ssim;
            if (m.lpips && std::isfinite(*m.lpips)) {
                report_file << std::setw(10) << *m.lpips;
            } else {
                report_file << std::setw(10) << "";
            }
            report_file << std::setw(15) << m.elapsed_time
                        << std::setw(15) << m.num_gaussians << "\n";
            if (!m.alignment_summary.empty())
                report_file << m.alignment_summary << "\n";
            if (m.coverage)
                report_file << "  " << m.coverage->to_string() << "\n";
            if (m.splat_opacity)
                report_file << "  " << m.splat_opacity->to_string() << "\n";
        }

        report_file.close();
        std::cout << "Evaluation report saved to: " << lfs::core::path_to_utf8(txt_path_) << std::endl;
        std::cout << "Metrics CSV saved to: " << lfs::core::path_to_utf8(csv_path_) << std::endl;
        if (lfs::core::native_fs::exists(per_image_path_))
            std::cout << "Per-image metrics JSON saved to: " << lfs::core::path_to_utf8(per_image_path_) << std::endl;
    }

    // MetricsEvaluator Implementation
    MetricsEvaluator::MetricsEvaluator(const lfs::core::param::TrainingParameters& params, const bool defer_reporter)
        : _params(params) {
        if (!params.optimization.enable_eval) {
            return;
        }

        // Initialize metrics
        _psnr_metric = std::make_unique<PSNR>(1.0f);
        _ssim_metric = std::make_unique<SSIM>(true); // apply_valid_padding = true

        if (!defer_reporter)
            ensure_reporter();
    }

    void MetricsEvaluator::ensure_reporter() {
        // Report files go to the output folder; without one, results are only returned.
        if (!_reporter && is_enabled() && !_params.dataset.output_path.empty())
            _reporter = std::make_unique<MetricsReporter>(_params.dataset.output_path,
                                                          _params.optimization.calibration_correction);
    }

    void MetricsEvaluator::write_training_config(const lfs::core::param::TrainingParameters& params) {
        ensure_reporter();
        if (_reporter)
            _reporter->write_training_config(params);
    }

    bool MetricsEvaluator::should_evaluate(const int iteration, const int final_iteration) const {
        if (!_params.optimization.enable_eval)
            return false;
        if (iteration == final_iteration)
            return true;

        return std::find(_params.optimization.eval_steps.cbegin(), _params.optimization.eval_steps.cend(), iteration) !=
               _params.optimization.eval_steps.cend();
    }

    lfs::Result<bool> MetricsEvaluator::install_eval_mask_source(const std::array<float, 3>& training_origin) {
        namespace param = lfs::core::param;
        const auto& spec = _params.optimization.eval_mask;
        if (const auto file = param::eval_mask_splat_file(spec)) {
            auto splat = load_evaluation_splat(lfs::core::utf8_to_path(std::string(*file)), training_origin);
            if (!splat)
                return evaluation_error(std::format("Failed to load evaluation splat '{}': {}", *file,
                                                    splat.error().detail()),
                                        LFS_SOURCE_SITE_CURRENT());
            LOG_INFO("Evaluation mask: {} splats from {} at opacity {}", splat->size(), *file,
                     _params.optimization.eval_mask_opacity);
            set_eval_splat(EvaluationSplat{.model = std::move(*splat), .opacity = _params.optimization.eval_mask_opacity});
        } else if (const auto file = param::eval_mask_points_file(spec)) {
            auto means = load_evaluation_points(lfs::core::utf8_to_path(std::string(*file)), training_origin);
            if (!means)
                return evaluation_error(std::format("Failed to load evaluation points '{}': {}", *file,
                                                    means.error().detail()),
                                        LFS_SOURCE_SITE_CURRENT());
            LOG_INFO("Evaluation mask: {} points from {}", means->shape()[0], *file);
            set_eval_points(EvaluationPoints{.means = std::move(*means)});
        } else if (param::is_eval_mask_folder(spec)) {
            const auto folder = lfs::core::utf8_to_path(std::string(param::eval_mask_folder(spec)));
            std::error_code folder_error;
            if (!lfs::core::native_fs::is_directory(folder, folder_error))
                return evaluation_error(std::format("Evaluation mask folder '{}' does not exist",
                                                    lfs::core::path_to_utf8(folder)),
                                        LFS_SOURCE_SITE_CURRENT());
            set_eval_mask_folder(std::make_shared<const lfs::io::MaskDirCache>(lfs::io::MaskDirCache::for_folder(folder)));
            LOG_INFO("Evaluation mask: masks from {}", lfs::core::path_to_utf8(folder));
        } else if (const auto box = param::parse_eval_mask_box(spec)) {
            set_eval_mesh(make_evaluation_box(axis_aligned_box_corners(*box, training_origin), false));
            LOG_INFO("Evaluation mask: {}", spec);
        } else if (param::is_eval_mask_cropbox(spec) || param::is_eval_mask_points(spec) ||
                   param::is_eval_mask_depth(spec)) {
            return false;
        } else {
            auto mesh = load_evaluation_mesh(lfs::core::utf8_to_path(spec), training_origin);
            if (!mesh)
                return evaluation_error(std::format("Failed to load evaluation mesh '{}': {}", spec,
                                                    mesh.error().detail()),
                                        LFS_SOURCE_SITE_CURRENT());
            LOG_INFO("Evaluation mask: {} triangles from {}", mesh->indices.shape()[0], spec);
            set_eval_mesh(std::move(*mesh));
        }
        return true;
    }

    EvalMetrics MetricsEvaluator::evaluate(const int iteration,
                                           const lfs::core::SplatData& splatData,
                                           std::shared_ptr<CameraDataset> val_dataset,
                                           lfs::core::Tensor& background,
                                           lfs::io::PipelinedImageLoader* image_loader,
                                           std::function<bool()> on_view_boundary) {
        bool render_normal = false;
        for (size_t image_idx = 0; image_idx < val_dataset->size(); ++image_idx) {
            if (val_dataset->get_camera(image_idx)->has_normal()) {
                render_normal = true;
                break;
            }
        }
        auto& splatData_mutable = const_cast<lfs::core::SplatData&>(splatData);
        const size_t noise_rows = noise_infill_rows(splatData);
        EvaluationViewSource source{
            .num_gaussians = static_cast<int>(splatData.size() - noise_rows),
            .depth_is_alpha_accumulated = true};
        try {
            source.splat_opacity = splat_opacity_stats(splatData, noise_rows);
        } catch (const std::exception& e) {
            LOG_WARN("Eval: splat opacity not summarized ({})", e.what());
        }
        lfs::core::SplatData* rendered = &splatData_mutable;
        source.render = [&](lfs::core::Camera& reference, lfs::core::Camera& render_camera, const float dilation_scale)
            -> lfs::Result<EvaluationRenderResult> {
            try {
                const lfs::core::Tensor bg_image =
                    background_image_ ? background_image_(reference, render_camera) : lfs::core::Tensor{};
                RenderOutput output;
                if (renders_with_gut(_params)) {
                    if (_gsplat_ops == nullptr) {
                        _gsplat_ops = lfs::training::training_ops(lfs::core::default_gpu_backend()).gsplat;
                    }
                    if (_gsplat_ops == nullptr) {
                        throw std::runtime_error(*lfs::training::unavailable_training_family(
                            lfs::core::default_gpu_backend(), lfs::training::Family::Gsplat));
                    }
                    auto& saved = _gsplat_saved != nullptr ? *_gsplat_saved : _gsplat_owned;
                    if (!saved.backend)
                        saved.backend = _gsplat_ops->create();
                    output = gsplat_infer(*_gsplat_ops, saved, render_camera, *rendered, background, 1.0f, _params.optimization.mip_filter,
                                          render_normal ? GsplatRenderMode::RGB_D_N : GsplatRenderMode::RGB_D, bg_image,
                                          {.surface_depth = _params.optimization.surface_consistent_depth});
                } else {
                    if (_fast_ops == nullptr) {
                        _fast_ops = lfs::training::training_ops(lfs::core::default_gpu_backend()).fast;
                    }
                    if (_fast_ops == nullptr) {
                        throw std::runtime_error(*lfs::training::unavailable_training_family(
                            lfs::core::default_gpu_backend(), lfs::training::Family::Fast));
                    }
                    lfs::gpu_ops::FastSaved& saved = _fast_saved != nullptr ? *_fast_saved : _fast_owned;
                    if (!saved.backend) {
                        saved.backend = _fast_ops->create();
                    }
                    output = lfs::training::fast_infer(
                        *_fast_ops, saved, render_camera, *rendered, background,
                        _params.optimization.mip_filter, bg_image, render_normal, dilation_scale,
                        {.surface_depth = _params.optimization.surface_consistent_depth});
                }
                auto raw_image = output.image;
                if (appearance_ && output.image.is_valid())
                    output.image = appearance_(output.image, render_camera);
                return EvaluationRenderResult{
                    .output = std::move(output),
                    .raw_image = std::move(raw_image)};
            } catch (const std::exception& e) {
                // LFS-CENSUS-OK(empty-catch): converted into a typed evaluation error
                return evaluation_error(e.what(), LFS_SOURCE_SITE_CURRENT());
            }
        };

        // The noise infill only guides training: the metrics score the surface alone. A pause between views can save the
        // project, so the model is back in its training state at every view boundary.
        std::optional<RowOverride> hidden_noise;
        const auto hide_noise = [&] { hidden_noise.emplace(splatData_mutable.opacity_raw(), 0, noise_rows, kHiddenOpacity); };
        std::function<bool()> surface_view_boundary = on_view_boundary;
        if (noise_rows > 0) {
            hide_noise();
            if (on_view_boundary) {
                surface_view_boundary = [&] {
                    hidden_noise.reset();
                    const bool keep_going = on_view_boundary();
                    hide_noise();
                    return keep_going;
                };
            }
        }
        auto metrics = evaluate_views(iteration, val_dataset, source, background, image_loader, surface_view_boundary);
        hidden_noise.reset();
        if (!_params.optimization.eval_green_infill || metrics.cancelled)
            return metrics;

        // A second pass with green inside, the paper's starred metrics, on a copy: the model stays as it trains, whoever else
        // reads it. Being optional, this pass never ends the run.
        try {
            std::unique_ptr<lfs::core::SplatData> with_infill;
            size_t infill_rows = noise_rows;
            if (infill_rows > 0) {
                with_infill = std::make_unique<lfs::core::SplatData>(splatData.clone());
            } else {
                const auto mesh = lfs::core::param::eval_green_infill_mesh(_params.optimization);
                assert(mesh);
                auto noise = load_noise_infill(lfs::core::utf8_to_path(std::string(*mesh)), _training_origin);
                if (!noise) {
                    LOG_WARN("Eval: green infill not scored: {}", noise.error().user_message());
                    return metrics;
                }
                infill_rows = static_cast<size_t>(noise->size());
                with_infill = lfs::core::Scene::mergeSplatsWithTransforms({{&*noise, glm::mat4{1.0f}}, {&splatData, glm::mat4{1.0f}}});
                if (!with_infill) {
                    LOG_WARN("Eval: green infill not scored: the model could not take it");
                    return metrics;
                }
            }
            with_infill->opacity_raw().slice(0, 0, infill_rows).fill_(kShownNoiseOpacity);
            auto infill_color = with_infill->sh0().slice(0, 0, infill_rows);
            paint_noise_green(infill_color);
            rendered = with_infill.get();
            auto green_source = source;
            green_source.report_scores = false;
            green_source.image_dir = _params.dataset.output_path / std::format("eval_step_{}_green_infill", iteration);
            green_source.image_labels[1] = "Render, infill green";
            const auto green = evaluate_views(iteration, val_dataset, green_source, background, image_loader, on_view_boundary);
            if (!green.cancelled)
                report_green_infill(iteration, *with_infill, infill_rows, *val_dataset, green, on_view_boundary, _params);
        } catch (const std::exception& e) {
            LOG_WARN("Eval: green infill not scored: {}", e.what());
        }
        return metrics;
    }

    EvalMetrics MetricsEvaluator::evaluate_views(const int iteration,
                                                 std::shared_ptr<CameraDataset> val_dataset,
                                                 const EvaluationViewSource& source,
                                                 const lfs::core::Tensor& background,
                                                 lfs::io::PipelinedImageLoader* image_loader,
                                                 std::function<bool()> on_view_boundary) {
        if (!_params.optimization.enable_eval) {
            throw std::runtime_error("Evaluation is not enabled");
        }
        if (const auto reason = unavailable_training_family(
                lfs::core::default_gpu_backend(), Family::Photometric)) {
            throw std::runtime_error(*reason);
        }
        lfs::core::TensorLabelScope evaluation_label("eval.workspace");

        const auto& input_lut = val_dataset->get_input_lut();
        std::unique_ptr<lfs::io::PipelinedImageLoader> fallback_image_loader;
        if (!image_loader) {
            fallback_image_loader = make_eval_image_loader(_params);
            image_loader = fallback_image_loader.get();
        }

        EvalMetrics result;
        result.num_gaussians = source.num_gaussians;
        result.iteration = iteration;
        result.splat_opacity = source.splat_opacity;

        std::vector<RenderCoverage> coverage_values;
        std::vector<float> psnr_values, ssim_values, lpips_values, flip_values, normal_values, depth_values;
        std::vector<float> bias_r_values, bias_g_values, bias_b_values;
        std::vector<float> bias_corr_r_values, bias_corr_g_values, bias_corr_b_values;
        const auto start_time = std::chrono::steady_clock::now();

        // Create directory for evaluation images
        const std::filesystem::path eval_dir =
            source.image_dir.empty() ? _params.dataset.output_path / ("eval_step_" + std::to_string(iteration))
                                     : source.image_dir;
        const auto flip_dir = eval_dir / "flip";
        if (_params.optimization.enable_save_eval_images) {
            lfs::core::native_fs::create_directories(_params.optimization.eval_flip ? flip_dir : eval_dir);
        }

        const size_t val_dataset_size = val_dataset->size();
        const auto image_stems = _params.optimization.enable_save_eval_images ? eval_image_stems(*val_dataset, eval_dir)
                                                                              : std::vector<std::string>{};
        size_t skipped_images = 0;
        size_t evaluated_images = 0;
        // With calibration correction, the headline pixels are also scored after aligning the render onto the
        // photograph. Only those three scores see the aligned render; the green infill pass scores plain only.
        const bool score_aligned = _params.optimization.calibration_correction && source.report_scores;
        size_t aligned_images = 0;
        std::vector<float> displacement_lengths;
        std::vector<float> psnr_aligned_values, ssim_aligned_values, lpips_aligned_values;
        struct DiagnosticPool {
            double mass = 0, sse = 0, ssim_sum = 0, lpips_mass = 0, lpips_sum = 0;
            void add(double pixels, float mse, float ssim) {
                mass += pixels;
                sse += pixels * mse;
                ssim_sum += pixels * ssim;
            }
            void add_lpips(double pixels, float value) {
                lpips_mass += pixels;
                lpips_sum += pixels * value;
            }
            float psnr() const { return psnr_from_mse(static_cast<float>(sse / mass), 1.f); }
        };
        DiagnosticPool diagnostic_pool;
        size_t saved_images = 0;
        std::optional<std::tuple<int, int, bool>> lpips_preflight_key;
        bool lpips_preflight_cached_ok = false;
        bool lpips_allocator_trimmed = false;
        double lpips_elapsed_ms = 0.0;
        std::size_t lpips_timed_images = 0;
        using lfs::core::param::EvalPixelSet;
        const auto listed_sets = lfs::core::param::parse_eval_pixel_sets(_params.optimization.eval_mask_report);
        assert(listed_sets);
        const auto report = listed_sets.value_or(std::vector<EvalPixelSet>{});
        const EvalPixelSet headline = report.empty() ? EvalPixelSet::Mask : report.front();
        struct MaskSetScores {
            std::vector<float> psnr, ssim, lpips, flip, fraction;
        };
        std::array<MaskSetScores, lfs::core::param::kEvalPixelSets.size()> set_scores;
        bool mask_sets_scored = false;

        // Start decoding the first reference photograph while LPIPS weights/events initialize.
        if (val_dataset_size > 0 && image_loader) {
            const auto* const first = val_dataset->get_camera(0);
            image_loader->decode_ahead(first->image_path(), evaluation_load_params(*first, _params, input_lut));
        }

        if (!_lpips_load_attempted && _lpips_weights_preparer) {
            _lpips_load_attempted = true;
            try {
                if (auto weights = _lpips_weights_preparer()) {
                    constexpr std::size_t kMaxEvalLpipsActivationBudget = 1536ULL << 20;
                    const std::size_t free_vram =
                        lfs::core::gpu_backend_memory_info(lfs::core::default_gpu_backend(), false).free_bytes;
                    const std::size_t lpips_budget = std::clamp(
                        free_vram / 4, kEvalLpipsActivationBudget, kMaxEvalLpipsActivationBudget);
                    auto loaded = lfs::core::nn::models::Lpips::load(
                        *weights, lfs::core::Device::GPU, lfs::core::DataType::Float16,
                        lfs::core::nn::models::InputScaling::Identity, lpips_budget);
                    if (loaded) {
                        const auto backend = lfs::core::default_gpu_backend();
                        const auto* ops = training_ops(backend).lpips;
                        if (!ops)
                            throw std::runtime_error(*unavailable_training_family(backend, Family::Lpips));
                        loaded->set_dispatch(*ops);
                        _lpips_metric.emplace(std::move(*loaded));
                    } else {
                        LOG_WARN("Eval: LPIPS unavailable ({})", loaded.error().detail());
                    }
                }
            } catch (const std::exception& e) {
                LOG_WARN("Eval: LPIPS unavailable ({})", e.what());
            }
        }
        std::unordered_map<int, ParentRender> groups;
        for (size_t i = 0; i < val_dataset_size; ++i) {
            auto* cam = val_dataset->get_camera(i);
            if (cam->is_undistort_prepared() && is_view(cam->undistort_params()) && score_distorted_grid(*cam, _params)) {
                auto& group = groups[cam->photograph_uid()];
                group.source = &source;
                group.siblings.push_back(cam);
            }
        }
        double omega = 0, spherical = 0, rejected = 0, spherical_ssim = 0, spherical_lpips = 0, spherical_lpips_mass = 0;
        double raw_error = 0, corrected_error = 0, pairs = 0, valid_rays = 0, covered = 0;
        double masked_pairs = 0;
        std::array<double, 3> masked_raw_error{}, masked_corrected_error{};
        result.views.reserve(val_dataset_size);
        for (size_t image_idx = 0; image_idx < val_dataset_size; ++image_idx) {
            if (on_view_boundary && !on_view_boundary()) {
                result.cancelled = true;
                break;
            }
            lfs::core::Camera* cam = val_dataset->get_camera(image_idx);
            auto group = groups.find(cam->photograph_uid());
            auto* parent = group != groups.end() ? &group->second : nullptr;
            if (parent && parent->siblings.front() != cam)
                continue;
            auto& view = result.views.emplace_back();
            view.index = static_cast<int>(image_idx);
            view.image_name = parent ? core::photograph_image_name(cam->image_name()) : cam->image_name();
            auto prepared = prepare_view(
                *cam, _params,
                [&](lfs::core::Camera& render_camera, const float dilation_scale) {
                    return source.render(*cam, render_camera, dilation_scale);
                },
                nullptr,
                image_loader,
                mask_sources(),
                background,
                source.warp_supersample, source.depth_is_alpha_accumulated, parent, input_lut);
            if (parent) {
                const auto& diag = parent->stitched;
                raw_error += diag.raw_error;
                corrected_error += diag.corrected_error;
                pairs += diag.pairs;
                masked_pairs += diag.masked_pairs;
                for (int c = 0; c < 3; ++c) {
                    masked_raw_error[c] += diag.masked_raw_error[c];
                    masked_corrected_error[c] += diag.masked_corrected_error[c];
                }
                valid_rays += diag.valid_rays;
                covered += diag.covered;
                rejected += diag.rejected_rays;
                parent->stitched = {};
            }
            // The next reference decodes on the host while this view is scored; its upload waits for its turn.
            if (!parent && image_idx + 1 < val_dataset_size) {
                const auto* const next = val_dataset->get_camera(image_idx + 1);
                image_loader->decode_ahead(next->image_path(), evaluation_load_params(*next, _params, input_lut));
            }
            if (!prepared) {
                LOG_WARN("Eval: skipping camera '{}' (view preparation failed: {})",
                         cam->image_name(), prepared.error().detail());
                view.skipped_reason = std::format("view preparation failed: {}", prepared.error().detail());
                skipped_images++;
                continue;
            }

            auto gt_image = prepared->inputs.gt_image;
            auto mask = prepared->metric_mask;
            auto r_output = std::move(prepared->output);
            auto render_raw = std::move(prepared->raw_image);
            const auto unrounded_render = std::move(prepared->unrounded_image);
            const auto render_geometry = prepared->render_geometry;
            const bool erode_ssim_mask = prepared->erode_ssim_mask;
            const bool user_mask_applied = prepared->user_mask_applied;
            const auto prepared_validity = prepared->validity_mask;
            const bool distorted_coordinates = cam->is_undistort_prepared() && score_distorted_grid(*cam, _params);
            view.height = static_cast<int>(gt_image.shape()[1]);
            view.width = static_cast<int>(gt_image.shape()[2]);
            view.validity_mask_applied = prepared->validity_mask_applied;
            view.bit_depth = prepared->inputs.bit_depth;

            // The sets share the render, the reference and the full-image SSIM map; the headline set takes the
            // place of the mask in every score below.
            const bool score_mask_sets = user_mask_applied && !report.empty();
            const auto pixels_of = [&](const EvalPixelSet set) {
                if (set == EvalPixelSet::Unmasked)
                    return prepared_validity;
                if (set == EvalPixelSet::Mask)
                    return mask;
                const auto valid = prepared_validity.is_valid()
                                       ? mask_as_float01(prepared_validity)
                                       : lfs::core::Tensor::full(mask.shape(), 1.0f, mask.device());
                return ((mask_as_float01(mask) * -1.0f + 1.0f) * valid)
                    .gt(0.5f)
                    .to(lfs::core::DataType::UInt8)
                    .contiguous();
            };
            const auto erodes_ssim_windows = [&](const EvalPixelSet set) {
                return set == EvalPixelSet::Unmasked ? prepared_validity.is_valid() : erode_ssim_mask;
            };
            const auto pixel_fraction = [](const core::Tensor& m) {
                return m.is_valid() ? mask_as_float01(m).mean().item<float>() : 1.0f;
            };
            const double grid_size = double(view.width) * view.height;
            const auto pixel_count = [grid_size](const core::Tensor& m) {
                return m.is_valid() ? double(mask_as_float01(m).sum().item<float>()) : grid_size;
            };
            const auto headline_pixels = score_mask_sets ? pixels_of(headline) : mask;
            const double diagnostic_pixels = parent ? pixel_count(headline_pixels) : 0.0;
            view.evaluated_pixel_fraction = pixel_fraction(headline_pixels);

            lfs::core::Tensor ssim_map;
            float mse = 0, psnr = 0.0f;
            float ssim = 0.0f;
            const bool headline_erodes = score_mask_sets ? erodes_ssim_windows(headline) : erode_ssim_mask;
            try {
                psnr = _psnr_metric->compute(r_output.image, gt_image, headline_pixels, parent ? &mse : nullptr);
                ssim = _ssim_metric->compute_evaluation(r_output.image, gt_image, headline_pixels, headline_erodes,
                                                        cam->image_name(), score_mask_sets ? &ssim_map : nullptr);
            } catch (const std::exception& e) {
                LOG_WARN("Eval: skipping camera '{}' (metric computation failed: {})", cam->image_name(), e.what());
                view.skipped_reason = std::string("metric computation failed: ") + e.what();
                skipped_images++;
                continue;
            }

            if (!std::isfinite(psnr) || !std::isfinite(ssim)) {
                LOG_WARN("Eval: skipping camera '{}' (non-finite metric values: PSNR={}, SSIM={})",
                         cam->image_name(), psnr, ssim);
                view.skipped_reason = "non-finite metric values";
                skipped_images++;
                continue;
            }

            view.psnr = psnr;
            view.ssim = ssim;
            psnr_values.push_back(psnr);
            ssim_values.push_back(ssim);
            if (parent)
                diagnostic_pool.add(diagnostic_pixels, mse, ssim);
            view.masked = headline_pixels.is_valid();
            evaluated_images++;
            try {
                view.coverage = render_coverage(r_output.alpha, headline_pixels, view.height, view.width);
                if (view.coverage)
                    coverage_values.push_back(*view.coverage);
            } catch (const std::exception& e) {
                LOG_WARN("Eval: alpha coverage of camera '{}' not scored ({})", cam->image_name(), e.what());
            }

            struct MaskSet {
                std::string_view name;
                MaskSetMetrics& metrics;
                lfs::core::Tensor pixels;
                bool erode_ssim_mask;
                MaskSetScores& scores;
            };
            std::vector<MaskSet> mask_sets;
            if (score_mask_sets) {
                mask_sets_scored = true;
                for (const auto set : report | std::views::drop(1))
                    mask_sets.push_back({lfs::core::param::eval_pixel_set_name(set), view.sets[set].emplace(),
                                         pixels_of(set), erodes_ssim_windows(set),
                                         set_scores[static_cast<size_t>(set)]});
            }
            for (auto& set : mask_sets) {
                set.metrics.evaluated_pixel_fraction = pixel_fraction(set.pixels);
                set.scores.fraction.push_back(set.metrics.evaluated_pixel_fraction);
                if (set.metrics.evaluated_pixel_fraction <= 0.0f) {
                    set.metrics.skipped_reason = "no pixel in this set";
                    continue;
                }
                try {
                    const float set_psnr = _psnr_metric->compute(r_output.image, gt_image, set.pixels);
                    const float set_ssim = _ssim_metric->compute_evaluation(
                        r_output.image, gt_image, set.pixels, set.erode_ssim_mask, cam->image_name(), &ssim_map);
                    if (!std::isfinite(set_psnr) || !std::isfinite(set_ssim)) {
                        set.metrics.skipped_reason = "non-finite metric values";
                        continue;
                    }
                    set.metrics.psnr = set_psnr;
                    set.metrics.ssim = set_ssim;
                    set.scores.psnr.push_back(set_psnr);
                    set.scores.ssim.push_back(set_ssim);
                } catch (const std::exception& e) {
                    LOG_WARN("Eval: {} pixels of camera '{}' not scored (metric computation failed: {})", set.name,
                             cam->image_name(), e.what());
                    set.metrics.skipped_reason = std::string("metric computation failed: ") + e.what();
                }
            }
            ssim_map = {};

            auto gt_float = image_as_float01(gt_image);
            if (gt_image.dtype() != lfs::core::DataType::UInt8)
                gt_float = gt_float.clamp(0.0f, 1.0f);
            gt_float.set_name("eval.gt_float");
            std::optional<float> lpips;
            std::function<void()> deferred_lpips;
            std::future<void> pending_lpips;
            const auto launch_lpips = [&] {
                if (!deferred_lpips)
                    return;
                auto work = std::exchange(deferred_lpips, {});
                try {
                    pending_lpips = std::async(std::launch::async, work);
                } catch (const std::system_error&) {
                    pending_lpips = std::async(std::launch::deferred, std::move(work));
                }
            };
            // With `paired` the second render is scored in the same call (forward_pair, into *paired_value): the
            // reference goes through LPIPS's network once for both.
            const auto score_lpips = [&](const lfs::core::Tensor& image, const lfs::core::Tensor& pixels,
                                         const bool timed, const lfs::core::Tensor* paired = nullptr,
                                         std::optional<float>* paired_value = nullptr,
                                         const bool spherical_weights = false) -> std::optional<float> {
                try {
                    const auto& support = spherical_weights ? headline_pixels : pixels;
                    const auto pred_lpips = mask_image(image, support);
                    const auto target_lpips = mask_image(gt_float.to(lfs::core::Device::GPU), support);
                    const int image_height = static_cast<int>(gt_image.shape()[1]);
                    const int image_width = static_cast<int>(gt_image.shape()[2]);
                    const std::tuple<int, int, bool> preflight_key{image_height, image_width, pixels.is_valid()};
                    const bool size_changed = !lpips_preflight_key || *lpips_preflight_key != preflight_key;
                    bool lpips_preflight_ok = lpips_preflight_cached_ok;
                    if (size_changed || !lpips_preflight_ok) {
                        lpips_preflight_key = preflight_key;
                        const auto required =
                            _lpips_metric->estimated_peak_bytes(image_height, image_width, pixels.is_valid());
                        const std::size_t free_bytes =
                            lfs::core::gpu_backend_memory_info(lfs::core::default_gpu_backend()).free_bytes;
                        lpips_preflight_ok = free_bytes >= required && free_bytes != 0;
                        lpips_preflight_cached_ok = lpips_preflight_ok;
                        if (!lpips_preflight_ok && size_changed) {
                            const auto shortfall = required > free_bytes ? required - free_bytes : 0;
                            LOG_WARN("Eval: LPIPS skipped for this image size; tile={} required={} free={} shortfall={} bytes",
                                     _lpips_metric->tile_size_for(image_height, image_width), required,
                                     free_bytes, shortfall);
                        } else if (lpips_preflight_ok && size_changed) {
                            LOG_DEBUG("Eval: LPIPS preflight passed; tile={} required={} free={} bytes",
                                      _lpips_metric->tile_size_for(image_height, image_width), required, free_bytes);
                        }
                    }
                    if (!lpips_preflight_ok)
                        return std::nullopt;
                    if (!lpips_allocator_trimmed) {
                        // PSNR/SSIM scalar readback has completed their GPU work.
                        // Return their free blocks before the much larger LPIPS
                        // workspace establishes the terminal evaluation peak.
                        lfs::core::gpu_trim_cached_memory(lfs::core::default_gpu_backend());
                        lpips_allocator_trimmed = true;
                    }
                    auto evaluate_lpips = [this, pred_lpips, target_lpips, pixels, timed, &lpips, &lpips_elapsed_ms,
                                           &lpips_timed_images, &lpips_preflight_key, &lpips_preflight_cached_ok, cam,
                                           paired, paired_value]() -> std::optional<float> {
                        lfs::core::TensorLabelScope lpips_label("eval.lpips");
                        const auto lpips_wall_start = std::chrono::steady_clock::now();
                        lfs::Result<float> value = 0.0f;
                        if (paired) {
                            const auto paired_lpips = mask_image(*paired, pixels);
                            auto values = pixels.is_valid()
                                              ? _lpips_metric->forward_pair(pred_lpips, paired_lpips, target_lpips, pixels,
                                                                            lfs::core::nn::models::InputScaling::Identity)
                                              : _lpips_metric->forward_pair(pred_lpips, paired_lpips, target_lpips,
                                                                            lfs::core::nn::models::InputScaling::Identity);
                            if (!values) {
                                value = values.error();
                            } else {
                                value = (*values)[0];
                                if (std::isfinite((*values)[1]))
                                    *paired_value = (*values)[1];
                                else
                                    LOG_WARN("Eval: LPIPS produced a non-finite value for camera '{}'",
                                             cam->image_name());
                            }
                        } else {
                            value = pixels.is_valid()
                                        ? _lpips_metric->forward(pred_lpips, target_lpips, pixels,
                                                                 lfs::core::nn::models::InputScaling::Identity)
                                        : _lpips_metric->forward(pred_lpips, target_lpips,
                                                                 lfs::core::nn::models::InputScaling::Identity);
                        }
                        if (value && std::isfinite(*value)) {
                            if (timed) {
                                const auto elapsed_ms = std::chrono::duration<float, std::milli>(
                                                            std::chrono::steady_clock::now() - lpips_wall_start)
                                                            .count();
                                if (std::isfinite(elapsed_ms)) {
                                    lpips_elapsed_ms += elapsed_ms;
                                    lpips_timed_images++;
                                }
                                lpips = *value;
                            }
                            return *value;
                        }
                        if (!value) {
                            lpips_preflight_key.reset();
                            lpips_preflight_cached_ok = false;
                            LOG_WARN("Eval: LPIPS failed for camera '{}' ({})", cam->image_name(),
                                     value.error().detail());
                        } else {
                            LOG_WARN("Eval: LPIPS produced a non-finite value for camera '{}'",
                                     cam->image_name());
                        }
                        return std::nullopt;
                    };
                    // Scores that pool the LPIPS of a view need it right away.
                    if (timed && !paired && !parent && !score_mask_sets &&
                        _lpips_metric->prefers_independent_queue() && cam->has_normal()) {
                        // Materialize on the producer queue before sharing with the worker.
                        (void)pred_lpips.data_ptr();
                        (void)target_lpips.data_ptr();
                        deferred_lpips = [evaluate_lpips = std::move(evaluate_lpips),
                                          backend = *lfs::core::gpu_backend_of(pred_lpips),
                                          &lpips_values] {
                            const lfs::core::GpuBackendScope backend_scope(backend);
                            lfs::core::TensorWorkQueue queue(backend);
                            const lfs::core::TensorWorkQueue::Scope scope(queue);
                            if (const auto value = evaluate_lpips())
                                lpips_values.push_back(*value);
                        };
                        return std::nullopt;
                    }
                    return evaluate_lpips();
                } catch (const std::exception& e) {
                    lpips_preflight_key.reset();
                    lpips_preflight_cached_ok = false;
                    LOG_WARN("Eval: LPIPS failed for camera '{}' ({})", cam->image_name(), e.what());
                }
                return std::nullopt;
            };
            if (parent && cam->undistort_params().model_type == core::CameraModelType::EQUIRECTANGULAR) {
                std::vector<float> rows(view.height);
                for (int y = 0; y < view.height; ++y)
                    rows[y] = std::sin(std::numbers::pi * (y + .5) / view.height);
                auto weights = core::Tensor::from_vector(rows, {size_t(view.height), 1}, core::Device::GPU).expand({view.height, view.width});
                if (headline_pixels.is_valid())
                    weights = weights * mask_as_float01(headline_pixels);
                weights = weights.contiguous();
                const double area = weights.sum().item<float>();
                omega += area;
                spherical_ssim += (_ssim_metric->map(r_output.image, gt_image) * weights.unsqueeze(0).unsqueeze(0)).sum().item<float>() / 3.;
                if (_lpips_metric) {
                    const auto lp = score_lpips(r_output.image, weights, false, nullptr, nullptr, true);
                    if (lp && std::isfinite(*lp)) {
                        spherical_lpips += area * *lp;
                        spherical_lpips_mass += area;
                    }
                }
                spherical += ((r_output.image - image_as_float01(gt_image)).square().mean({0}) * weights).sum().item<float>();
            }
            lfs::core::Tensor aligned, aligned_displacement;
            const auto align = [&] {
                // Aligned from the render as rendered and rounded onto the reference's grid once, like the plain one.
                aligned = image_for_metrics(
                    CalibrationCorrection::align_for_scoring(unrounded_render, image_as_float01(gt_image),
                                                             headline_pixels, aligned_displacement),
                    view.bit_depth);
            };
            // Paired, the aligned render is made before LPIPS scores the plain one and goes into the same LPIPS call,
            // so that the reference goes through the network once for both. Where LPIPS would run on a worker queue
            // the two calls stay apart and the aligned render is made after FLIP.
            const bool pair_lpips = score_aligned && _lpips_metric &&
                                    !(_lpips_metric->prefers_independent_queue() && cam->has_normal());
            if (pair_lpips) {
                try {
                    align();
                } catch (const std::exception& e) {
                    LOG_WARN("Eval: camera '{}' has no aligned scores ({})", cam->image_name(), e.what());
                }
            }
            std::optional<float> paired_aligned_lpips;
            if (_lpips_metric) {
                view.lpips = aligned.is_valid()
                                 ? score_lpips(r_output.image, headline_pixels, true, &aligned, &paired_aligned_lpips)
                                 : score_lpips(r_output.image, headline_pixels, true);
                if (view.lpips) {
                    lpips_values.push_back(*view.lpips);
                    if (parent)
                        diagnostic_pool.add_lpips(diagnostic_pixels, *view.lpips);
                }
                for (auto& set : mask_sets) {
                    if (!set.metrics.skipped_reason.empty())
                        continue;
                    set.metrics.lpips = score_lpips(r_output.image, set.pixels, false);
                    if (set.metrics.lpips)
                        set.scores.lpips.push_back(*set.metrics.lpips);
                }
            }

            const auto score_flip = [&](const lfs::core::Tensor& pixels, lfs::core::Tensor& map) -> std::optional<float> {
                try {
                    // Pixels outside the mask are blanked in both images first, so the filters cannot carry
                    // differences from there into the scored area.
                    map = pixels.is_valid()
                              ? flip_error_map(mask_image(gt_float, pixels), mask_image(r_output.image, pixels)) *
                                    mask_as_float01(pixels)
                              : flip_error_map(gt_float, r_output.image);
                    const float flip = pixels.is_valid()
                                           ? map.sum().item<float>() / mask_as_float01(pixels).sum().item<float>()
                                           : map.mean().item<float>();
                    if (std::isfinite(flip))
                        return flip;
                } catch (const std::exception& e) {
                    LOG_WARN("Eval: FLIP failed for camera '{}' ({})", cam->image_name(), e.what());
                }
                return std::nullopt;
            };
            lfs::core::Tensor flip_map;
            if (_params.optimization.eval_flip) {
                view.flip = score_flip(headline_pixels, flip_map);
                if (view.flip)
                    flip_values.push_back(*view.flip);
                for (auto& set : mask_sets) {
                    if (!set.metrics.skipped_reason.empty())
                        continue;
                    lfs::core::Tensor set_map;
                    set.metrics.flip = score_flip(set.pixels, set_map);
                    if (set.metrics.flip)
                        set.scores.flip.push_back(*set.metrics.flip);
                }
            }
            // A paired alignment that failed has already logged its warning.
            if (score_aligned && (!pair_lpips || aligned.is_valid())) {
                try {
                    if (!pair_lpips)
                        align();
                    const float aligned_psnr = _psnr_metric->compute(aligned, gt_image, headline_pixels);
                    const float aligned_ssim = _ssim_metric->compute_evaluation(aligned, gt_image, headline_pixels,
                                                                                headline_erodes, cam->image_name());
                    if (std::isfinite(aligned_psnr) && std::isfinite(aligned_ssim)) {
                        view.psnr_aligned = aligned_psnr;
                        view.ssim_aligned = aligned_ssim;
                        psnr_aligned_values.push_back(aligned_psnr);
                        ssim_aligned_values.push_back(aligned_ssim);
                    }
                    if (_lpips_metric) {
                        view.lpips_aligned = pair_lpips ? paired_aligned_lpips : score_lpips(aligned, headline_pixels, false);
                        if (view.lpips_aligned)
                            lpips_aligned_values.push_back(*view.lpips_aligned);
                    }
                    const auto offsets = aligned_displacement.to_vector();
                    for (size_t i = 0; i < offsets.size(); i += 2)
                        displacement_lengths.push_back(std::hypot(offsets[i], offsets[i + 1]));
                    aligned_images++;
                } catch (const std::exception& e) {
                    LOG_WARN("Eval: camera '{}' has no aligned scores ({})", cam->image_name(), e.what());
                }
            }
            if (score_mask_sets) {
                view.sets[headline] = MaskSetMetrics{.psnr = view.psnr,
                                                     .ssim = view.ssim,
                                                     .lpips = view.lpips,
                                                     .flip = view.flip,
                                                     .evaluated_pixel_fraction = view.evaluated_pixel_fraction,
                                                     .psnr_aligned = view.psnr_aligned,
                                                     .ssim_aligned = view.ssim_aligned,
                                                     .lpips_aligned = view.lpips_aligned,
                                                     .coverage = view.coverage};
                auto& headline_scores = set_scores[static_cast<size_t>(headline)];
                headline_scores.psnr.push_back(psnr);
                headline_scores.ssim.push_back(ssim);
                headline_scores.fraction.push_back(view.evaluated_pixel_fraction);
                if (view.lpips)
                    headline_scores.lpips.push_back(*view.lpips);
                if (view.flip)
                    headline_scores.flip.push_back(*view.flip);
            }
            auto accumulate_bias = [&](const lfs::core::Tensor& image,
                                       std::vector<float>& br,
                                       std::vector<float>& bg,
                                       std::vector<float>& bb) {
                if (!image.is_valid() || image.shape() != gt_float.shape() ||
                    image.ndim() != 3 || image.shape()[0] != 3) {
                    return;
                }
                const auto difference = image - gt_float;
                const auto channel_mean =
                    headline_pixels.is_valid()
                        ? mask_image(difference, headline_pixels).sum({1, 2}) / mask_as_float01(headline_pixels).sum().item<float>()
                        : difference.mean({1, 2});
                const auto channel_cpu = channel_mean.cpu().contiguous();
                const float* const bias = channel_cpu.ptr<float>();
                br.push_back(bias[0]);
                bg.push_back(bias[1]);
                bb.push_back(bias[2]);
            };
            accumulate_bias(render_raw, bias_r_values, bias_g_values, bias_b_values);
            accumulate_bias(r_output.image, bias_corr_r_values, bias_corr_g_values, bias_corr_b_values);

            if (cam->has_normal()) {
                try {
                    if (!r_output.normal.is_valid() || r_output.normal.numel() == 0) {
                        LOG_DEBUG("Eval: normal_angle_deg skipped for '{}': rendered normal is empty",
                                  cam->image_name());
                    } else {
                        lfs::core::Tensor prior = cam->read_normal_prior(
                            _params.dataset.resize_factor,
                            _params.dataset.max_width,
                            _normal_prior_decode,
                            !distorted_coordinates);
                        if (!prior.is_valid() || prior.ndim() != 3 || prior.shape()[0] != 3) {
                            LOG_DEBUG("Eval: normal_angle_deg skipped for '{}': prior normal is missing",
                                      cam->image_name());
                        } else {
                            const int render_h = static_cast<int>(r_output.normal.shape()[1]);
                            const int render_w = static_cast<int>(r_output.normal.shape()[2]);
                            if (static_cast<int>(prior.shape()[1]) != render_h ||
                                static_cast<int>(prior.shape()[2]) != render_w) {
                                prior = lfs::training::training_ops(lfs::core::default_gpu_backend()).shared_image->resize(prior, render_h, render_w, lfs::gpu_ops::Resample::LanczosFloatCHW, 2);
                            }
                            const float* const prior_to_render =
                                parent ? cam->undistort_params().view_rotation : nullptr;
                            std::optional<float> angle;
                            if (deferred_lpips) {
                                // Finish the normal readbacks before LPIPS occupies the GPU.
                                // The unchanged CPU reduction can then run alongside LPIPS.
                                const auto rendered_cpu = r_output.normal.cpu().contiguous();
                                const auto prior_cpu = prior.cpu().contiguous();
                                const auto alpha_cpu = r_output.alpha.cpu().contiguous();
                                launch_lpips();
                                angle = mean_normal_angle_deg(rendered_cpu, prior_cpu, alpha_cpu, prior_to_render);
                            } else {
                                angle = mean_normal_angle_deg(r_output.normal, prior, r_output.alpha, prior_to_render);
                            }
                            if (angle)
                                normal_values.push_back(*angle);
                            if (_params.optimization.enable_save_eval_images &&
                                std::getenv("LFS_EVAL_SAVE_NORMALS")) {
                                const std::vector<lfs::core::Tensor> normal_maps = {
                                    r_output.normal.clamp(-1.0f, 1.0f).mul(0.5f) + 0.5f,
                                    prior.clamp(-1.0f, 1.0f).mul(0.5f) + 0.5f};
                                lfs::core::image_io::save_images_async(
                                    eval_dir / (image_stems[image_idx] + "_normals.png"),
                                    normal_maps,
                                    true, // horizontal: rendered | prior
                                    4,
                                    lfs::core::provenance_to_json(
                                        lfs::core::make_minimal_provenance_stamp()));
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    LOG_DEBUG("Eval: normal_angle_deg skipped for '{}': {}", cam->image_name(), e.what());
                }
            }

            try {
                const auto& observations = cam->sfm_observations();
                if (!observations.empty() &&
                    r_output.depth.is_valid() &&
                    r_output.depth.numel() > 0 &&
                    cam->camera_width() > 0 &&
                    cam->camera_height() > 0) {
                    auto depth = squeeze_to_hw(r_output.depth);
                    if (depth.ndim() == 2) {
                        const int depth_h = static_cast<int>(depth.shape()[0]);
                        const int depth_w = static_cast<int>(depth.shape()[1]);
                        assert(depth_h == render_geometry.height);
                        assert(depth_w == render_geometry.width);
                        const int observation_width = distorted_coordinates
                                                          ? cam->undistort_params().src_width
                                                          : cam->camera_width();
                        const int observation_height = distorted_coordinates
                                                           ? cam->undistort_params().src_height
                                                           : cam->camera_height();
                        const float u_scale = static_cast<float>(depth_w) /
                                              static_cast<float>(observation_width);
                        const float v_scale = static_cast<float>(depth_h) /
                                              static_cast<float>(observation_height);
                        auto R_cpu = cam->R().cpu().contiguous();
                        auto T_cpu = cam->T().cpu().contiguous();
                        const float* const R = R_cpu.ptr<float>();
                        const float* const T = T_cpu.ptr<float>();
                        // GUT renders radial depth for non-pinhole lenses it rasterizes natively, FastGS for
                        // the fisheye lenses it projects natively; their rays may lie behind the image plane.
                        // Pinholes render camera z, distorted or not.
                        const bool radial_depth =
                            parent ||
                            (!render_geometry.undistorted &&
                             cam->camera_model_type() != lfs::core::CameraModelType::PINHOLE &&
                             (renders_with_gut(_params) || fast_projects_native_lens(*cam)));
                        // Observed pixels live in the distorted source image; the undistorted
                        // render is sampled at the point's projection through its own camera.
                        std::vector<DepthAbsRelSample> samples;
                        samples.reserve(observations.size());
                        for (const auto& observation : observations) {
                            const float x = R[0] * observation.x + R[1] * observation.y +
                                            R[2] * observation.z + T[0];
                            const float y = R[3] * observation.x + R[4] * observation.y +
                                            R[5] * observation.z + T[1];
                            const float z = R[6] * observation.x + R[7] * observation.y +
                                            R[8] * observation.z + T[2];
                            const auto depth = rendered_point_depth(x, y, z, radial_depth);
                            if (!depth)
                                continue;
                            if (render_geometry.undistorted) {
                                samples.push_back(DepthAbsRelSample{
                                    .u = render_geometry.fx * x / z + render_geometry.cx,
                                    .v = render_geometry.fy * y / z + render_geometry.cy,
                                    .true_depth = z});
                                continue;
                            }
                            samples.push_back(DepthAbsRelSample{
                                .u = observation.u * u_scale,
                                .v = observation.v * v_scale,
                                .true_depth = *depth});
                        }
                        const auto alpha = source.depth_is_alpha_accumulated
                                               ? squeeze_to_hw(r_output.alpha)
                                               : lfs::core::Tensor{};
                        if (source.depth_is_alpha_accumulated && alpha.ndim() != 2) {
                            LOG_DEBUG("Eval: depth_absrel skipped for '{}': accumulated depth has no alpha plane",
                                      cam->image_name());
                        } else if (const auto absrel = median_depth_absrel(depth, samples, alpha)) {
                            depth_values.push_back(*absrel);
                        }
                    }
                }
            } catch (const std::exception& e) {
                LOG_DEBUG("Eval: depth_absrel skipped for '{}': {}", cam->image_name(), e.what());
            }

            launch_lpips();
            if (pending_lpips.valid()) {
                try {
                    pending_lpips.get();
                } catch (const std::exception& e) {
                    LOG_WARN("Eval: LPIPS failed for camera '{}' ({})", cam->image_name(), e.what());
                }
                view.lpips = lpips;
            }

            if (_params.optimization.enable_save_eval_images) {
                const auto& stem = image_stems[image_idx];
                auto stamp = _params.include_provenance ? lfs::core::make_provenance_stamp()
                                                        : lfs::core::make_minimal_provenance_stamp();
                if (_params.include_provenance) {
                    stamp.iteration = iteration;
                    const auto strategy = lfs::core::param::canonical_strategy_name(_params.optimization.strategy);
                    if (!strategy.empty())
                        stamp.strategy = std::string(strategy);
                }
                const auto metadata = lfs::core::provenance_to_json(stamp);
                auto gt_vis = image_as_float01(gt_image);
                auto render_vis = r_output.image;
                const size_t C = gt_vis.shape()[0], H = gt_vis.shape()[1], W = gt_vis.shape()[2];
                const int tile_width = static_cast<int>(W);
                const int band_height = caption_band_height(static_cast<int>(H));
                const auto gap_column = lfs::core::Tensor::full({C, H, 4}, 1.0f, gt_vis.device());
                const auto captioned_row = [&](const lfs::core::Tensor& left, const lfs::core::Tensor& right,
                                               const std::string_view pixels) {
                    const auto caption = [pixels](const std::string& image) {
                        return pixels.empty() ? image : std::format("{}, {}", image, pixels);
                    };
                    const std::array captions{ImageCaption{0, caption(source.image_labels[0])},
                                              ImageCaption{tile_width + 4, caption(source.image_labels[1])}};
                    return lfs::core::Tensor::cat({caption_band(captions, 2 * tile_width + 4, band_height),
                                                   lfs::core::Tensor::cat({left, gap_column, right}, 2)},
                                                  1);
                };
                lfs::core::Tensor grid;
                if (user_mask_applied) {
                    // Rows: as rendered, with the mask applied, with the inverted mask applied inside the valid view.
                    assert(mask.is_valid() && mask.ndim() == 2);
                    const auto scored = mask_as_float01(mask);
                    const auto valid = prepared_validity.is_valid() ? mask_as_float01(prepared_validity)
                                                                    : lfs::core::Tensor::full(scored.shape(), 1.0f,
                                                                                              scored.device());
                    const auto left_out = (scored * -1.0f + 1.0f) * valid;
                    const auto gap_row = lfs::core::Tensor::full({C, 4, 2 * W + 4}, 1.0f, gt_vis.device());
                    const auto row = [&](const lfs::core::Tensor& weight, const std::string_view pixels) {
                        const auto w = weight.unsqueeze(0).expand({(int)C, (int)H, (int)W});
                        return captioned_row(gt_vis * w, render_vis * w, pixels);
                    };
                    grid = lfs::core::Tensor::cat({captioned_row(gt_vis, render_vis, "Unmasked"), gap_row,
                                                   row(scored, "Mask"), gap_row, row(left_out, "Inverted")},
                                                  1);
                } else {
                    if (mask.is_valid()) {
                        const auto mask_3d = mask_as_float01(mask).unsqueeze(0).expand(
                            {(int)gt_vis.shape()[0], (int)gt_vis.shape()[1], (int)gt_vis.shape()[2]});
                        gt_vis = gt_vis * mask_3d;
                        render_vis = render_vis * mask_3d;
                    }
                    grid = captioned_row(gt_vis, render_vis, "");
                }
                lfs::core::image_io::save_image_async(eval_dir / (stem + ".png"), grid.contiguous(), metadata);
                if (flip_map.is_valid()) {
                    lfs::core::image_io::save_image_async(
                        flip_dir / (stem + ".png"),
                        flip_error_image(flip_map).to(lfs::core::DataType::Float32).div(255.0f));
                }
                saved_images++;
            }
        }
        if (!result.cancelled && on_view_boundary && !on_view_boundary())
            result.cancelled = true;

        // Wait for queued eval PNGs before returning so callers can read them
        // without racing the BatchImageSaver workers.
        if (_params.optimization.enable_save_eval_images) {
            lfs::core::image_io::wait_for_pending_saves();
        }

        if (lpips_timed_images > 0) {
            LOG_DEBUG("Eval: LPIPS-only {:.3f} ms/image over {} images",
                      lpips_elapsed_ms / static_cast<double>(lpips_timed_images), lpips_timed_images);
        }

        if (_lpips_metric) {
            _lpips_metric->release_activations();
            lfs::core::Tensor::trim_memory_pool();
        }
        if (result.cancelled) {
            LOG_INFO("Evaluation stopped at iteration {} after {} views", iteration, result.views.size());
            return result;
        }
        const auto end_time = std::chrono::steady_clock::now();
        const auto elapsed = std::chrono::duration<float>(end_time - start_time).count();

        // Compute averages
        if (!psnr_values.empty()) {
            result.psnr = std::accumulate(psnr_values.begin(), psnr_values.end(), 0.0f) / psnr_values.size();
            result.ssim = std::accumulate(ssim_values.begin(), ssim_values.end(), 0.0f) / ssim_values.size();
        }
        result.lpips = mean_of_finite(lpips_values);
        if (!groups.empty() && diagnostic_pool.mass > 0) {
            const double diag_lpips = diagnostic_pool.lpips_mass > 0
                                          ? diagnostic_pool.lpips_sum / diagnostic_pool.lpips_mass
                                          : -1.0;
            std::array<std::string, 3> masked_raw_channels{"unavailable", "unavailable", "unavailable"};
            std::array<std::string, 3> masked_corrected_channels{"unavailable", "unavailable", "unavailable"};
            std::string masked_pair_count = "unavailable";
            std::string masked_raw = "unavailable";
            std::string masked_corrected = "unavailable";
            if (masked_pairs > 0) {
                masked_pair_count = std::format("{}", masked_pairs);
                double raw_total = 0, corrected_total = 0;
                for (int c = 0; c < 3; ++c) {
                    raw_total += masked_raw_error[c];
                    corrected_total += masked_corrected_error[c];
                    masked_raw_channels[c] = std::format("{}", masked_raw_error[c] / masked_pairs);
                    masked_corrected_channels[c] = std::format("{}", masked_corrected_error[c] / masked_pairs);
                }
                masked_raw = std::format("{}", raw_total / masked_pairs);
                masked_corrected = std::format("{}", corrected_total / masked_pairs);
            }
            LOG_INFO("Source evaluation: pixels={} PSNR={} SSIM={} LPIPS={} coverage={}/{} rejected={} pairs={} E_seam_raw={} E_seam_corrected={} user_masked_pairs={} E_seam_user_masked_raw={} E_seam_user_masked_raw_rgb=[{},{},{}] E_seam_user_masked_corrected={} E_seam_user_masked_corrected_rgb=[{},{},{}]",
                     diagnostic_pool.mass, diagnostic_pool.psnr(), diagnostic_pool.ssim_sum / diagnostic_pool.mass,
                     diag_lpips, covered, valid_rays, rejected, pairs,
                     raw_error / std::max(1., pairs), corrected_error / std::max(1., pairs),
                     masked_pair_count, masked_raw, masked_raw_channels[0], masked_raw_channels[1],
                     masked_raw_channels[2], masked_corrected, masked_corrected_channels[0],
                     masked_corrected_channels[1], masked_corrected_channels[2]);
        }
        if (omega > 0)
            LOG_INFO("Spherical evaluation: MSE_Omega={} PSNR_Omega={} SSIM_Omega={} LPIPS_Omega={}",
                     spherical / omega, -10 * std::log10(std::max(1.e-10, spherical / omega)),
                     spherical_ssim / omega, spherical_lpips_mass > 0 ? spherical_lpips / spherical_lpips_mass : -1.);
        result.flip = mean_of_finite(flip_values);
        if (!bias_r_values.empty()) {
            const auto n = static_cast<float>(bias_r_values.size());
            result.bias_r = std::accumulate(bias_r_values.begin(), bias_r_values.end(), 0.0f) / n;
            result.bias_g = std::accumulate(bias_g_values.begin(), bias_g_values.end(), 0.0f) / n;
            result.bias_b = std::accumulate(bias_b_values.begin(), bias_b_values.end(), 0.0f) / n;
        }
        if (!bias_corr_r_values.empty()) {
            const auto n = static_cast<float>(bias_corr_r_values.size());
            result.bias_corr_r = std::accumulate(bias_corr_r_values.begin(), bias_corr_r_values.end(), 0.0f) / n;
            result.bias_corr_g = std::accumulate(bias_corr_g_values.begin(), bias_corr_g_values.end(), 0.0f) / n;
            result.bias_corr_b = std::accumulate(bias_corr_b_values.begin(), bias_corr_b_values.end(), 0.0f) / n;
        }
        result.normal_angle_deg = mean_of_finite(normal_values);
        result.depth_absrel = mean_of_finite(depth_values);
        result.coverage = mean_coverage(coverage_values);
        const auto summarize = [](const MaskSetScores& scores) {
            MaskSetMetrics summary;
            if (!scores.psnr.empty()) {
                summary.psnr = std::accumulate(scores.psnr.begin(), scores.psnr.end(), 0.0f) / scores.psnr.size();
                summary.ssim = std::accumulate(scores.ssim.begin(), scores.ssim.end(), 0.0f) / scores.ssim.size();
            }
            summary.lpips = mean_of_finite(scores.lpips);
            summary.flip = mean_of_finite(scores.flip);
            summary.evaluated_pixel_fraction = mean_of_finite(scores.fraction).value_or(0.0f);
            return summary;
        };
        if (mask_sets_scored) {
            result.headline = headline;
            for (const auto set : report)
                result.sets[set] = summarize(set_scores[static_cast<size_t>(set)]);
        } else if (!report.empty()) {
            LOG_WARN("Eval: no evaluation mask was applied, so every pixel was scored and the pixel sets {} were not",
                     _params.optimization.eval_mask_report);
        }
        const size_t elapsed_denom = evaluated_images > 0 ? evaluated_images : std::max<size_t>(val_dataset_size, 1);
        result.elapsed_time = elapsed / static_cast<float>(elapsed_denom);

        if (skipped_images > 0) {
            LOG_WARN("Eval: skipped {} / {} images due to mask/metric failures", skipped_images, val_dataset_size);
        }
        if (score_aligned) {
            // Averaged like the plain PSNR and SSIM.
            if (!psnr_aligned_values.empty()) {
                const auto count = static_cast<float>(psnr_aligned_values.size());
                result.psnr_aligned = std::accumulate(psnr_aligned_values.begin(), psnr_aligned_values.end(), 0.0f) / count;
                result.ssim_aligned = std::accumulate(ssim_aligned_values.begin(), ssim_aligned_values.end(), 0.0f) / count;
            }
            result.lpips_aligned = mean_of_finite(lpips_aligned_values);
            const auto n = displacement_lengths.size();
            std::sort(displacement_lengths.begin(), displacement_lengths.end());
            const float median = n ? .5f * (displacement_lengths[(n - 1) / 2] + displacement_lengths[n / 2]) : 0.f;
            const auto scores = result.aligned_scores();
            result.alignment_summary = std::format(
                "Aligned {} views, displacement median {:.3f} px, maximum {:.3f} px{}", aligned_images, median,
                n ? displacement_lengths.back() : 0.f, scores.empty() ? "" : "; aligned " + scores);
            LOG_INFO("{}", result.alignment_summary);
        }
        if (evaluated_images == 0) {
            LOG_WARN("Eval: no images were successfully evaluated at iteration {}", iteration);
            if (source.report_scores) {
                ensure_reporter();
                if (_reporter)
                    _reporter->write_view_evaluations(result, evaluated_split());
            }
            return result;
        }

        result.valid = true;

        if (!source.report_scores)
            return result;

        // Emit evaluation completed event for GUI display and other subscribers.
        lfs::core::events::state::EvaluationCompleted{
            .iteration = result.iteration,
            .psnr = result.psnr,
            .ssim = result.ssim,
            .lpips = result.lpips,
            .elapsed_time = result.elapsed_time,
            .num_gaussians = result.num_gaussians}
            .emit();

        ensure_reporter();
        if (_reporter) {
            _reporter->add_metrics(result);
            _reporter->write_view_evaluations(result, evaluated_split());
        }

        if (_params.optimization.enable_save_eval_images) {
            std::cout << "Saved " << saved_images << " evaluation images to: " << lfs::core::path_to_utf8(eval_dir) << std::endl;
        }

        return result;
    }
} // namespace lfs::training
