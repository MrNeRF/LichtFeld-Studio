/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "bilateral_grid.hpp"
#include "config_serialization.hpp"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/stream_lifetime.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "lfs/kernels/ssim.cuh"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <nvtx3/nvToolsExt.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace lfs::training {

    namespace {
        constexpr uint32_t CHECKPOINT_MAGIC = 0x4C464247; // "LFBG"
        constexpr uint32_t CHECKPOINT_MIN_VERSION = 1;
        constexpr uint32_t CHECKPOINT_VERSION = 3;
        constexpr uint32_t CONFIG_SCHEMA_VERSION = 2;
        constexpr uint32_t CONFIG_SCHEMA_V1_BYTES = 52;
        constexpr uint32_t CONFIG_SCHEMA_V2_BYTES = 56;

        [[nodiscard]] bool is_known_parameterization(const int32_t value) {
            return value == static_cast<int32_t>(BilateralGridParameterization::Affine) ||
                   value == static_cast<int32_t>(BilateralGridParameterization::ExposureChroma);
        }

        struct LegacyConfigV1 {
            double lr;
            double beta1;
            double beta2;
            double eps;
            int warmup_steps;
            double warmup_start_factor;
            double final_lr_factor;
        };

        struct DeserializedGridConfig {
            BilateralGrid::Config config{};
            BilateralGridParameterization parameterization = BilateralGridParameterization::Affine;
        };

        void serialize_config(std::ostream& os,
                              const BilateralGrid::Config& config,
                              const BilateralGridParameterization parameterization) {
            using config_serialization_detail::write_little_endian;

            // Schema is append-only. Bump the schema version and append fields;
            // payload size lets older readers skip the suffix and retain defaults.
            write_little_endian(os, CONFIG_SCHEMA_VERSION, "bilateral-grid config schema");
            write_little_endian(os, CONFIG_SCHEMA_V2_BYTES, "bilateral-grid config size");
            write_little_endian(os, config.lr, "bilateral-grid config lr");
            write_little_endian(os, config.beta1, "bilateral-grid config beta1");
            write_little_endian(os, config.beta2, "bilateral-grid config beta2");
            write_little_endian(os, config.eps, "bilateral-grid config eps");
            write_little_endian(
                os, static_cast<int32_t>(config.warmup_steps), "bilateral-grid config warmup_steps");
            write_little_endian(
                os, config.warmup_start_factor, "bilateral-grid config warmup_start_factor");
            write_little_endian(os, config.final_lr_factor, "bilateral-grid config final_lr_factor");
            write_little_endian(os, static_cast<int32_t>(parameterization),
                                "bilateral-grid config parameterization");
        }

        [[nodiscard]] DeserializedGridConfig deserialize_config(std::istream& is) {
            using config_serialization_detail::read_little_endian;

            const uint32_t schema_version =
                read_little_endian<uint32_t>(is, "bilateral-grid config schema");
            const uint32_t payload_bytes =
                read_little_endian<uint32_t>(is, "bilateral-grid config size");
            if (schema_version == 0) {
                config_serialization_detail::throw_config_data_loss(
                    "bilateral-grid config schema", "version must be positive");
            }
            if (payload_bytes < CONFIG_SCHEMA_V1_BYTES ||
                payload_bytes > config_serialization_detail::MAX_CONFIG_PAYLOAD_BYTES) {
                config_serialization_detail::throw_config_data_loss(
                    "bilateral-grid config size", "payload size is out of bounds");
            }

            DeserializedGridConfig parsed{};
            parsed.config.lr = read_little_endian<double>(is, "bilateral-grid config lr");
            parsed.config.beta1 = read_little_endian<double>(is, "bilateral-grid config beta1");
            parsed.config.beta2 = read_little_endian<double>(is, "bilateral-grid config beta2");
            parsed.config.eps = read_little_endian<double>(is, "bilateral-grid config eps");
            parsed.config.warmup_steps =
                read_little_endian<int32_t>(is, "bilateral-grid config warmup_steps");
            parsed.config.warmup_start_factor =
                read_little_endian<double>(is, "bilateral-grid config warmup_start_factor");
            parsed.config.final_lr_factor =
                read_little_endian<double>(is, "bilateral-grid config final_lr_factor");
            uint32_t consumed = CONFIG_SCHEMA_V1_BYTES;
            if (payload_bytes >= CONFIG_SCHEMA_V2_BYTES) {
                const int32_t parameterization =
                    read_little_endian<int32_t>(is, "bilateral-grid config parameterization");
                if (!is_known_parameterization(parameterization)) {
                    config_serialization_detail::throw_config_data_loss(
                        "bilateral-grid config parameterization", "unknown parameterization");
                }
                parsed.parameterization = static_cast<BilateralGridParameterization>(parameterization);
                consumed = CONFIG_SCHEMA_V2_BYTES;
            }
            config_serialization_detail::skip_bytes(
                is, payload_bytes - consumed, "bilateral-grid config");
            return parsed;
        }

        [[nodiscard]] BilateralGrid::Config deserialize_legacy_config(std::istream& is) {
            static_assert(std::is_standard_layout_v<LegacyConfigV1>);
            static_assert(sizeof(LegacyConfigV1) == 56);
            static_assert(offsetof(LegacyConfigV1, lr) == 0);
            static_assert(offsetof(LegacyConfigV1, beta1) == 8);
            static_assert(offsetof(LegacyConfigV1, beta2) == 16);
            static_assert(offsetof(LegacyConfigV1, eps) == 24);
            static_assert(offsetof(LegacyConfigV1, warmup_steps) == 32);
            static_assert(offsetof(LegacyConfigV1, warmup_start_factor) == 40);
            static_assert(offsetof(LegacyConfigV1, final_lr_factor) == 48);

            LegacyConfigV1 legacy{};
            lfs::core::serialization_detail::read_exact(
                is, &legacy, sizeof(legacy), "legacy bilateral-grid configuration");
            return {
                .lr = legacy.lr,
                .beta1 = legacy.beta1,
                .beta2 = legacy.beta2,
                .eps = legacy.eps,
                .warmup_steps = legacy.warmup_steps,
                .warmup_start_factor = legacy.warmup_start_factor,
                .final_lr_factor = legacy.final_lr_factor,
            };
        }

        struct ImageLayout {
            bool chw = false;
            int height = 0;
            int width = 0;
        };

        [[nodiscard]] size_t validated_grid_elements(
            const int num_images,
            const int grid_width,
            const int grid_height,
            const int grid_guidance,
            const int channels,
            const int total_iterations,
            const BilateralGrid::Config& config) {
            if (num_images <= 0 || grid_width <= 0 || grid_height <= 0 || grid_guidance <= 0)
                throw std::invalid_argument("BilateralGrid dimensions and image count must be positive");
            if (channels <= 0)
                throw std::invalid_argument("BilateralGrid channel count must be positive");
            if (total_iterations <= 0)
                throw std::invalid_argument("BilateralGrid total_iterations must be positive");
            if (!std::isfinite(config.lr) || config.lr < 0.0 ||
                !std::isfinite(config.beta1) || config.beta1 < 0.0 || config.beta1 >= 1.0 ||
                !std::isfinite(config.beta2) || config.beta2 < 0.0 || config.beta2 >= 1.0 ||
                !std::isfinite(config.eps) || config.eps <= 0.0 || config.warmup_steps < 0 ||
                !std::isfinite(config.warmup_start_factor) || config.warmup_start_factor < 0.0 ||
                !std::isfinite(config.final_lr_factor) || config.final_lr_factor <= 0.0) {
                throw std::invalid_argument("Invalid BilateralGrid optimizer configuration");
            }

            uint64_t elements = static_cast<uint64_t>(num_images);
            for (const uint64_t factor : {
                     static_cast<uint64_t>(channels),
                     static_cast<uint64_t>(grid_guidance),
                     static_cast<uint64_t>(grid_height),
                     static_cast<uint64_t>(grid_width)}) {
                if (elements > std::numeric_limits<uint64_t>::max() / factor)
                    throw std::length_error("BilateralGrid allocation size overflows");
                elements *= factor;
            }
            if (elements > lfs::core::MAX_SERIALIZED_TENSOR_BYTES / sizeof(float) ||
                elements > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                throw std::length_error("BilateralGrid allocation exceeds the CUDA kernel index budget");
            }
            return static_cast<size_t>(elements);
        }

        [[nodiscard]] ImageLayout validate_image_tensor(
            const lfs::core::Tensor& tensor,
            const std::string_view operation,
            const bool allow_fp16 = false) {
            if (!tensor.is_valid())
                throw std::invalid_argument(std::string(operation) + ": image tensor is invalid");
            const bool dtype_ok = tensor.dtype() == lfs::core::DataType::Float32 ||
                                  (allow_fp16 && tensor.dtype() == lfs::core::DataType::Float16);
            if (tensor.device() != lfs::core::Device::CUDA || !dtype_ok)
                throw std::invalid_argument(std::string(operation) +
                                            (allow_fp16 ? ": image tensor must be CUDA Float32 or Float16"
                                                        : ": image tensor must be CUDA Float32"));
            if (tensor.ndim() != 3)
                throw std::invalid_argument(std::string(operation) + ": image tensor must have rank 3");

            const auto& shape = tensor.shape();
            const bool chw = shape[0] == 3;
            const bool hwc = shape[2] == 3;
            if (!chw && !hwc)
                throw std::invalid_argument(std::string(operation) + ": expected CHW or HWC image with 3 channels");

            const size_t height = chw ? shape[1] : shape[0];
            const size_t width = chw ? shape[2] : shape[1];
            if (height == 0 || width == 0 ||
                height > static_cast<size_t>(std::numeric_limits<int>::max()) ||
                width > static_cast<size_t>(std::numeric_limits<int>::max()) ||
                height > (static_cast<size_t>(std::numeric_limits<int>::max()) / 3u) / width) {
                throw std::invalid_argument(std::string(operation) + ": image dimensions exceed supported RGB range");
            }
            return {
                .chw = chw,
                .height = static_cast<int>(height),
                .width = static_cast<int>(width),
            };
        }
    } // namespace

    BilateralGrid::BilateralGrid(int num_images, int grid_W, int grid_H, int grid_L,
                                 int total_iterations, Config config,
                                 BilateralGridParameterization parameterization)
        : config_(config),
          current_lr_(config.warmup_steps > 0 ? config.lr * config.warmup_start_factor : config.lr),
          initial_lr_(config.lr),
          total_iterations_(total_iterations),
          num_images_(num_images),
          grid_width_(grid_W),
          grid_height_(grid_H),
          grid_guidance_(grid_L),
          channels_(bilateral_grid_channel_count(parameterization)),
          parameterization_(parameterization) {

        const size_t grid_elements = validated_grid_elements(
            num_images, grid_W, grid_H, grid_L, channels_, total_iterations, config);

        const size_t n = static_cast<size_t>(num_images);
        const size_t c = static_cast<size_t>(channels_);
        const size_t guidance = static_cast<size_t>(grid_L);
        const size_t height = static_cast<size_t>(grid_H);
        const size_t width = static_cast<size_t>(grid_W);
        // Demand-paged zero-initialized pageable host storage (calloc-backed):
        // untouched slots consume zero physical RAM and never pin gigabytes of cudaHostAlloc Shmem.
        grids_ = lfs::core::Tensor::empty_pageable_host({n, c, guidance, height, width});
        exp_avg_ = lfs::core::Tensor::empty_pageable_host(grids_.shape());
        exp_avg_sq_ = lfs::core::Tensor::empty_pageable_host(grids_.shape());
        grid_materialized_.assign(n, 0);
        moments_materialized_.assign(n, 0);
        allocate_resident_slots();
        slice_grad_ = lfs::core::Tensor::zeros(
            {c, guidance, height, width}, lfs::core::Device::CUDA);

        const size_t spatial = guidance * height * width;
        const size_t temp_size = std::max(size_t(2048), (spatial + 255) / 256);
        tv_temp_buffer_ = lfs::core::Tensor::empty({temp_size}, lfs::core::Device::CUDA);
        tv_loss_scalar_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);

        last_step_.assign(n, 0);

        rebuild_identity_mean();
        // Every cell starts at the identity, so the dataset mean is the identity itself.
        set_projection_state(identity_mean_);

        LOG_DEBUG("BilateralGrid: {}x{}x{} for {} images, C={}, lr={:.2e}",
                  grid_W, grid_H, grid_L, num_images, channels_, config.lr);
    }

    BilateralGrid::~BilateralGrid() {
        destroy_dma_events();
    }

    BilateralGrid::BilateralGrid(BilateralGrid&& other) noexcept
        : grids_(std::move(other.grids_)),
          exp_avg_(std::move(other.exp_avg_)),
          exp_avg_sq_(std::move(other.exp_avg_sq_)),
          grid_materialized_(std::move(other.grid_materialized_)),
          moments_materialized_(std::move(other.moments_materialized_)),
          staging_h2d_(std::move(other.staging_h2d_)),
          staging_d2h_(std::move(other.staging_d2h_)),
          identity_grid_template_(std::move(other.identity_grid_template_)),
          resident_grids_(std::move(other.resident_grids_)),
          resident_exp_avg_(std::move(other.resident_exp_avg_)),
          resident_exp_avg_sq_(std::move(other.resident_exp_avg_sq_)),
          slots_(other.slots_),
          dma_(other.dma_),
          slot_clock_(other.slot_clock_),
          copy_stream_(other.copy_stream_),
          slice_grad_(std::move(other.slice_grad_)),
          tv_temp_buffer_(std::move(other.tv_temp_buffer_)),
          tv_loss_scalar_(std::move(other.tv_loss_scalar_)),
          identity_mean_(std::move(other.identity_mean_)),
          shared_offset_(std::move(other.shared_offset_)),
          channel_sum_(std::move(other.channel_sum_)),
          config_(other.config_),
          step_(other.step_),
          last_step_(std::move(other.last_step_)),
          current_lr_(other.current_lr_),
          initial_lr_(other.initial_lr_),
          total_iterations_(other.total_iterations_),
          num_images_(other.num_images_),
          grid_width_(other.grid_width_),
          grid_height_(other.grid_height_),
          grid_guidance_(other.grid_guidance_),
          channels_(other.channels_),
          parameterization_(other.parameterization_) {
        other.slots_ = {};
        other.dma_ = {};
        other.copy_stream_.reset();
    }

    BilateralGrid& BilateralGrid::operator=(BilateralGrid&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        destroy_dma_events();
        grids_ = std::move(other.grids_);
        exp_avg_ = std::move(other.exp_avg_);
        exp_avg_sq_ = std::move(other.exp_avg_sq_);
        grid_materialized_ = std::move(other.grid_materialized_);
        moments_materialized_ = std::move(other.moments_materialized_);
        staging_h2d_ = std::move(other.staging_h2d_);
        staging_d2h_ = std::move(other.staging_d2h_);
        identity_grid_template_ = std::move(other.identity_grid_template_);
        resident_grids_ = std::move(other.resident_grids_);
        resident_exp_avg_ = std::move(other.resident_exp_avg_);
        resident_exp_avg_sq_ = std::move(other.resident_exp_avg_sq_);
        slots_ = other.slots_;
        dma_ = other.dma_;
        slot_clock_ = other.slot_clock_;
        copy_stream_ = other.copy_stream_;
        slice_grad_ = std::move(other.slice_grad_);
        tv_temp_buffer_ = std::move(other.tv_temp_buffer_);
        tv_loss_scalar_ = std::move(other.tv_loss_scalar_);
        identity_mean_ = std::move(other.identity_mean_);
        shared_offset_ = std::move(other.shared_offset_);
        channel_sum_ = std::move(other.channel_sum_);
        config_ = other.config_;
        step_ = other.step_;
        last_step_ = std::move(other.last_step_);
        current_lr_ = other.current_lr_;
        initial_lr_ = other.initial_lr_;
        total_iterations_ = other.total_iterations_;
        num_images_ = other.num_images_;
        grid_width_ = other.grid_width_;
        grid_height_ = other.grid_height_;
        grid_guidance_ = other.grid_guidance_;
        channels_ = other.channels_;
        parameterization_ = other.parameterization_;
        other.slots_ = {};
        other.dma_ = {};
        other.copy_stream_.reset();
        return *this;
    }

    lfs::core::Tensor BilateralGrid::apply(const lfs::core::Tensor& rgb, int image_idx,
                                           kernels::GridCoordinates coords,
                                           const lfs::core::DataType output_dtype, const bool clamp_01) {
        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::apply", /*allow_fp16=*/true);
        if (output_dtype != lfs::core::DataType::Float32 && output_dtype != lfs::core::DataType::Float16)
            throw std::invalid_argument("BilateralGrid::apply: output dtype must be Float32 or Float16");
        const auto& shape = rgb.shape();
        auto output = layout.chw
                          ? lfs::core::Tensor::empty({3, shape[1], shape[2]}, lfs::core::Device::CUDA, output_dtype)
                          : lfs::core::Tensor::empty({shape[0], shape[1], 3}, lfs::core::Device::CUDA, output_dtype);
        apply_into(rgb.contiguous(), output, image_idx, coords, clamp_01);
        return output;
    }

    void BilateralGrid::apply_in_place(lfs::core::Tensor& rgb, int image_idx, kernels::GridCoordinates coords,
                                       const bool clamp_01) {
        if (!rgb.is_valid())
            throw std::invalid_argument("BilateralGrid::apply_in_place: image tensor is invalid");
        (void)rgb.data_ptr();
        LFS_ASSERT_MSG(rgb.is_contiguous(), "BilateralGrid::apply_in_place requires contiguous storage");
        apply_into(rgb, rgb, image_idx, coords, clamp_01);
    }

    void BilateralGrid::apply_into(const lfs::core::Tensor& rgb, lfs::core::Tensor& output, int image_idx,
                                   kernels::GridCoordinates coords, const bool clamp_01) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::apply: image_idx out of range");
        }

        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::apply", /*allow_fp16=*/true);
        const ImageLayout out_layout = validate_image_tensor(output, "BilateralGrid::apply", /*allow_fp16=*/true);
        if (rgb.shape() != output.shape() || layout.chw != out_layout.chw)
            throw std::invalid_argument("BilateralGrid::apply: rgb and output shapes must match");

        const auto rgb_cont = rgb.contiguous();
        (void)output.data_ptr();
        LFS_ASSERT_MSG(output.is_contiguous(), "BilateralGrid::apply: output tensor must be contiguous");
        LFS_ASSERT_MSG(!(rgb_cont.data_ptr() == output.data_ptr() && rgb_cont.dtype() != output.dtype()),
                       "BilateralGrid::apply: mixed-width in-place aliasing is unsupported");

        const cudaStream_t stream = core::getCurrentCUDAStream();
        const int slot = resident_slot(image_idx);
        rgb_cont.sync_to_stream(stream);
        resident_grids_.sync_to_stream(stream);
        shared_offset_.sync_to_stream(stream);
        if (output.data_ptr() != rgb_cont.data_ptr())
            output.sync_to_stream(stream);
        if (output.stream() != stream)
            output.set_stream(stream);

        const float* grid_ptr = device_slice(resident_grids_, slot);
        const float* offset_ptr = shared_offset_.ptr<float>();
        assert(static_cast<int>(grids_.shape()[1]) == channels_);
        const kernels::FloatImageView in_view(rgb_cont);
        const kernels::MutableFloatImageView out_view(output);

        if (layout.chw) {
            if (parameterization_ == BilateralGridParameterization::ExposureChroma) {
                kernels::launch_bilateral_grid_slice_forward_exposure_chroma_chw(
                    grid_ptr, in_view, out_view,
                    grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                    offset_ptr, stream, coords, clamp_01);
            } else {
                kernels::launch_bilateral_grid_slice_forward_chw(
                    grid_ptr, in_view, out_view,
                    grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                    offset_ptr, stream, coords, clamp_01);
            }
            return;
        }

        if (parameterization_ == BilateralGridParameterization::ExposureChroma) {
            kernels::launch_bilateral_grid_slice_forward_exposure_chroma(
                grid_ptr, in_view, out_view,
                grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                offset_ptr, stream, coords, clamp_01);
        } else {
            kernels::launch_bilateral_grid_slice_forward(
                grid_ptr, in_view, out_view,
                grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                offset_ptr, stream, coords, clamp_01);
        }
    }

    lfs::core::Tensor BilateralGrid::backward(const lfs::core::Tensor& rgb,
                                              const lfs::core::Tensor& grad_output,
                                              int image_idx, kernels::GridCoordinates coords) {
        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::backward", /*allow_fp16=*/true);
        const auto& shape = rgb.shape();
        auto grad_rgb = layout.chw
                            ? lfs::core::Tensor::empty({3, shape[1], shape[2]}, lfs::core::Device::CUDA)
                            : lfs::core::Tensor::empty({shape[0], shape[1], 3}, lfs::core::Device::CUDA);
        backward_into(rgb, grad_output, grad_rgb, image_idx, coords);
        return grad_rgb;
    }

    void BilateralGrid::backward_in_place(const lfs::core::Tensor& rgb, lfs::core::Tensor& grad, int image_idx,
                                          kernels::GridCoordinates coords, kernels::AppearanceGradientGate gate) {
        if (!grad.is_valid())
            throw std::invalid_argument("BilateralGrid::backward_in_place: grad tensor is invalid");
        (void)grad.data_ptr();
        LFS_ASSERT_MSG(grad.is_contiguous(), "BilateralGrid::backward_in_place requires contiguous storage");
        backward_into(rgb, grad, grad, image_idx, coords, gate);
    }

    void BilateralGrid::backward_into(const lfs::core::Tensor& rgb,
                                      const lfs::core::Tensor& grad_output,
                                      lfs::core::Tensor& grad_rgb,
                                      int image_idx, kernels::GridCoordinates coords,
                                      kernels::AppearanceGradientGate gate) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::backward: image_idx out of range");
        }

        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::backward", /*allow_fp16=*/true);
        const ImageLayout grad_layout = validate_image_tensor(grad_output, "BilateralGrid::backward");
        const ImageLayout out_layout = validate_image_tensor(grad_rgb, "BilateralGrid::backward");
        if (rgb.shape() != grad_output.shape() || layout.chw != grad_layout.chw ||
            rgb.shape() != grad_rgb.shape() || layout.chw != out_layout.chw)
            throw std::invalid_argument("BilateralGrid::backward: rgb, grad_output, and grad_rgb shapes must match");
        LFS_ASSERT_MSG(kernels::appearance_gradient_gate_valid(gate, layout.width, layout.height),
                       "BilateralGrid appearance gate is incomplete");

        const auto rgb_cont = rgb.contiguous();
        const auto grad_out_cont = grad_output.contiguous();
        if (grad_out_cont.data_ptr() != grad_output.data_ptr()) {
            kernels::record_borrowed_loss_view_use(grad_output, grad_out_cont.stream(), grad_output.stream());
        }
        (void)grad_rgb.data_ptr();
        LFS_ASSERT_MSG(grad_rgb.is_contiguous(), "BilateralGrid::backward: grad_rgb must be contiguous");

        const cudaStream_t stream = core::getCurrentCUDAStream();
        const int slot = resident_slot(image_idx);
        const auto grad_out_producer_stream = grad_out_cont.stream();
        const auto grad_rgb_producer_stream = grad_rgb.stream();
        rgb_cont.sync_to_stream(stream);
        grad_out_cont.sync_to_stream(stream);
        resident_grids_.sync_to_stream(stream);
        shared_offset_.sync_to_stream(stream);
        if (grad_rgb.data_ptr() != grad_out_cont.data_ptr())
            grad_rgb.sync_to_stream(stream);
        if (grad_rgb.stream() != stream)
            grad_rgb.set_stream(stream);
        slice_grad_.sync_to_stream(stream);
        if (slice_grad_.stream() != stream)
            slice_grad_.set_stream(stream);

        const float* grid_ptr = device_slice(resident_grids_, slot);
        const float* offset_ptr = shared_offset_.ptr<float>();
        float* grad_grid_ptr = slice_grad_.ptr<float>();
        assert(static_cast<int>(grids_.shape()[1]) == channels_);

        LFS_CUDA_CHECK(cudaMemsetAsync(
            grad_grid_ptr, 0, slice_elements() * sizeof(float), stream));

        const bool chroma = parameterization_ == BilateralGridParameterization::ExposureChroma;
        const kernels::FloatImageView rgb_view(rgb_cont);
        const auto dispatch = [&](auto kernel) {
            kernel(grid_ptr, rgb_view, grad_out_cont.ptr<float>(), grad_grid_ptr, grad_rgb.ptr<float>(),
                   grid_guidance_, grid_height_, grid_width_, layout.height, layout.width, offset_ptr, stream, coords,
                   gate);
        };
        if (layout.chw && chroma)
            dispatch(kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw);
        else if (layout.chw)
            dispatch(kernels::launch_bilateral_grid_slice_backward_chw);
        else if (chroma)
            dispatch(kernels::launch_bilateral_grid_slice_backward_exposure_chroma);
        else
            dispatch(kernels::launch_bilateral_grid_slice_backward);
        kernels::record_borrowed_loss_view_use(grad_out_cont, stream, grad_out_producer_stream);
        if (grad_rgb.data_ptr() != grad_out_cont.data_ptr())
            kernels::record_borrowed_loss_view_use(grad_rgb, stream, grad_rgb_producer_stream);
    }

    lfs::core::Tensor BilateralGrid::tv_loss_gpu() {
        assert(static_cast<int>(grids_.shape()[1]) == channels_);
        auto total = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
        for (int i = 0; i < num_images_; ++i) {
            total = total.add(tv_loss_gpu(i));
        }
        return total;
    }

    lfs::core::Tensor BilateralGrid::tv_loss_gpu(int image_idx, int normalization, bool periodic) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::tv_loss_gpu: image_idx out of range");
        }
        LFS_CUDA_CHECK(cudaMemsetAsync(
            tv_loss_scalar_.ptr<float>(), 0, sizeof(float), core::getCurrentCUDAStream()));
        kernels::launch_bilateral_grid_tv_forward(
            device_slice(resident_grids_, resident_slot(image_idx)), tv_loss_scalar_.ptr<float>(),
            tv_temp_buffer_.ptr<float>(),
            1, channels_, grid_guidance_, grid_height_, grid_width_,
            normalization > 0 ? normalization : num_images_, core::getCurrentCUDAStream(), periodic);
        return tv_loss_scalar_;
    }

    void BilateralGrid::tv_backward(float tv_weight) {
        for (int i = 0; i < num_images_; ++i) {
            LFS_CUDA_CHECK(cudaMemsetAsync(
                slice_grad_.ptr<float>(), 0, slice_elements() * sizeof(float), core::getCurrentCUDAStream()));
            tv_backward(tv_weight, i);
        }
    }

    void BilateralGrid::tv_backward(float tv_weight, int image_idx, int normalization, bool periodic) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::tv_backward: image_idx out of range");
        }
        kernels::launch_bilateral_grid_tv_backward(
            device_slice(resident_grids_, resident_slot(image_idx)), tv_weight, slice_grad_.ptr<float>(),
            1, channels_, grid_guidance_, grid_height_, grid_width_,
            normalization > 0 ? normalization : num_images_, core::getCurrentCUDAStream(), periodic);
    }

    void BilateralGrid::optimizer_step() {
        for (int i = 0; i < num_images_; ++i) {
            optimizer_step(i);
        }
        flush_resident();
    }

    void BilateralGrid::optimizer_step(int image_idx) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::optimizer_step: image_idx out of range");
        }
        const int slot = resident_slot(image_idx);
        const cudaStream_t stream = core::getCurrentCUDAStream();
        slots_[static_cast<size_t>(slot)].dirty = true;
        float* const exp_avg = device_slice(resident_exp_avg_, slot);
        float* const exp_avg_sq = device_slice(resident_exp_avg_sq_, slot);
        const int64_t K = step_ - last_step_[static_cast<size_t>(image_idx)];
        if (K > 1) {
            const double skipped = static_cast<double>(K - 1);
            const float scale_avg = static_cast<float>(std::pow(config_.beta1, skipped));
            const float scale_avg_sq = static_cast<float>(std::pow(config_.beta2, skipped));
            kernels::launch_bilateral_grid_scale_moments(
                exp_avg, exp_avg_sq,
                static_cast<int>(slice_elements()), scale_avg, scale_avg_sq, stream);
        }
        float bc1_rcp, bc2_sqrt_rcp;
        compute_bias_corrections(bc1_rcp, bc2_sqrt_rcp);
        kernels::launch_bilateral_grid_adam_update(
            device_slice(resident_grids_, slot), exp_avg,
            exp_avg_sq, slice_grad_.ptr<float>(),
            static_cast<int>(slice_elements()),
            static_cast<float>(current_lr_),
            static_cast<float>(config_.beta1), static_cast<float>(config_.beta2),
            bc1_rcp, bc2_sqrt_rcp, static_cast<float>(config_.eps), stream);
        last_step_[static_cast<size_t>(image_idx)] = step_;
    }

    void BilateralGrid::step_image(int image_idx, float tv_weight, int normalization, bool periodic) {
        nvtxRangePush("bilateral_grid_tv_backward");
        tv_backward(tv_weight, image_idx, normalization, periodic);
        nvtxRangePop();

        const bool per_image_mean = parameterization_ == BilateralGridParameterization::ExposureChroma;
        lfs::core::Tensor mean_old;
        if (!per_image_mean)
            mean_old = channel_mean_of_image(image_idx);

        nvtxRangePush("bilateral_grid_adam");
        optimizer_step(image_idx);
        nvtxRangePop();

        nvtxRangePush("bilateral_grid_project_mean");
        if (per_image_mean) {
            // The slice mean was the identity before Adam and is again now, so the
            // dataset sum and the shared offset stay as they are.
            (void)project_slice(image_idx);
        } else {
            const auto mean_new = channel_mean_of_image(image_idx);
            const float spatial = static_cast<float>(
                grid_guidance_ * grid_height_ * grid_width_);
            const float inv_n_spatial = 1.0f / (static_cast<float>(num_images_) * spatial);
            kernels::launch_bilateral_grid_update_shared_offset(
                channel_sum_.ptr<float>(), shared_offset_.ptr<float>(),
                identity_mean_.ptr<float>(), mean_old.ptr<float>(), mean_new.ptr<float>(),
                channels_, spatial, inv_n_spatial, core::getCurrentCUDAStream());
        }
        nvtxRangePop();

        zero_grad();
        scheduler_step();
    }

    void BilateralGrid::zero_grad() {
        LFS_CUDA_CHECK(cudaMemsetAsync(slice_grad_.ptr<float>(), 0,
                                       slice_grad_.numel() * sizeof(float), core::getCurrentCUDAStream()));
    }

    void BilateralGrid::scheduler_step() {
        ++step_;

        if (step_ <= config_.warmup_steps) {
            const double progress = static_cast<double>(step_) / config_.warmup_steps;
            const double scale = config_.warmup_start_factor + (1.0 - config_.warmup_start_factor) * progress;
            current_lr_ = initial_lr_ * scale;
        } else {
            const double gamma = std::pow(config_.final_lr_factor,
                                          1.0 / (total_iterations_ - config_.warmup_steps));
            current_lr_ = initial_lr_ * std::pow(gamma, step_ - config_.warmup_steps);
        }
    }

    void BilateralGrid::rebuild_identity_mean() {
        std::vector<float> identity(static_cast<size_t>(channels_), 0.0f);
        if (parameterization_ == BilateralGridParameterization::Affine) {
            identity[0] = 1.0f;
            identity[5] = 1.0f;
            identity[10] = 1.0f;
        }
        identity_mean_ = lfs::core::Tensor::from_vector(
            identity,
            {static_cast<size_t>(channels_)},
            lfs::core::Device::CUDA);
    }

    void BilateralGrid::rebuild_projection_state() {
        flush_resident();
        const size_t spatial = static_cast<size_t>(grid_guidance_) *
                               static_cast<size_t>(grid_height_) *
                               static_cast<size_t>(grid_width_);
        const size_t elems = slice_elements();
        std::vector<double> channel_sums(static_cast<size_t>(channels_), 0.0);
        const float* const base = grids_.ptr<float>();
        size_t unmaterialized_count = 0;
        for (int img = 0; img < num_images_; ++img) {
            if (!grid_materialized_[static_cast<size_t>(img)]) {
                ++unmaterialized_count;
                continue;
            }
            const float* const img_ptr = base + static_cast<size_t>(img) * elems;
            for (int c = 0; c < channels_; ++c) {
                const float* const ch_ptr = img_ptr + static_cast<size_t>(c) * spatial;
                double sum = 0.0;
                for (size_t k = 0; k < spatial; ++k) {
                    sum += static_cast<double>(ch_ptr[k]);
                }
                channel_sums[static_cast<size_t>(c)] += sum;
            }
        }
        if (parameterization_ == BilateralGridParameterization::Affine && unmaterialized_count > 0) {
            const double unmat_spatial =
                static_cast<double>(unmaterialized_count) * static_cast<double>(spatial);
            channel_sums[0] += unmat_spatial;
            channel_sums[5] += unmat_spatial;
            channel_sums[10] += unmat_spatial;
        }
        const double denom = static_cast<double>(num_images_) * static_cast<double>(spatial);
        std::vector<float> means(static_cast<size_t>(channels_), 0.0f);
        for (int c = 0; c < channels_; ++c) {
            means[static_cast<size_t>(c)] = static_cast<float>(channel_sums[static_cast<size_t>(c)] / denom);
        }
        set_projection_state(lfs::core::Tensor::from_vector(
            means, {static_cast<size_t>(channels_)}, lfs::core::Device::CUDA));
    }

    void BilateralGrid::set_projection_state(const lfs::core::Tensor& mean) {
        const float spatial = static_cast<float>(grid_guidance_ * grid_height_ * grid_width_);
        // Sum over every image's cells: N * L * H * W, not the per-image spatial count.
        const float n_spatial = spatial * static_cast<float>(num_images_);
        channel_sum_ = mean * n_spatial;
        shared_offset_ = identity_mean_.sub(mean);
    }

    size_t BilateralGrid::slice_elements() const {
        return static_cast<size_t>(channels_) *
               static_cast<size_t>(grid_guidance_) *
               static_cast<size_t>(grid_height_) *
               static_cast<size_t>(grid_width_);
    }

    void BilateralGrid::destroy_dma_events() noexcept {
        for (auto& state : dma_) {
            if (state.h2d_done) {
                if (state.h2d_pending) {
                    const cudaError_t err = cudaEventSynchronize(state.h2d_done);
                    if (err != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                    state.h2d_pending = false;
                }
                const cudaError_t err = cudaEventDestroy(state.h2d_done);
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                }
                state.h2d_done = nullptr;
            }
            if (state.d2h_done) {
                if (state.d2h_pending_image >= 0) {
                    const cudaError_t err = cudaEventSynchronize(state.d2h_done);
                    if (err != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                    state.d2h_pending_image = -1;
                }
                const cudaError_t err = cudaEventDestroy(state.d2h_done);
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                }
                state.d2h_done = nullptr;
            }
        }
    }

    void BilateralGrid::allocate_resident_slots() {
        destroy_dma_events();
        const lfs::core::TensorShape shape{
            static_cast<size_t>(kResidentSlots), static_cast<size_t>(channels_),
            static_cast<size_t>(grid_guidance_), static_cast<size_t>(grid_height_),
            static_cast<size_t>(grid_width_)};
        resident_grids_ = lfs::core::Tensor::empty(shape, lfs::core::Device::CUDA);
        resident_exp_avg_ = lfs::core::Tensor::empty(shape, lfs::core::Device::CUDA);
        resident_exp_avg_sq_ = lfs::core::Tensor::empty(shape, lfs::core::Device::CUDA);

        const size_t elems = slice_elements();
        staging_h2d_ = lfs::core::Tensor::empty(
            {static_cast<size_t>(kUploadRows * 3), elems}, lfs::core::Device::CPU, lfs::core::DataType::Float32, /*use_pinned=*/true);
        staging_d2h_ = lfs::core::Tensor::empty(
            {static_cast<size_t>(kResidentSlots * 3), elems}, lfs::core::Device::CPU, lfs::core::DataType::Float32, /*use_pinned=*/true);

        if (parameterization_ == BilateralGridParameterization::Affine) {
            std::vector<float> identity_slice(elems, 0.0f);
            const size_t spatial = static_cast<size_t>(grid_guidance_) *
                                   static_cast<size_t>(grid_height_) *
                                   static_cast<size_t>(grid_width_);
            for (const size_t channel : {size_t{0}, size_t{5}, size_t{10}}) {
                std::fill_n(identity_slice.data() + channel * spatial, spatial, 1.0f);
            }
            identity_grid_template_ = lfs::core::Tensor::from_vector(
                identity_slice,
                {static_cast<size_t>(channels_), static_cast<size_t>(grid_guidance_),
                 static_cast<size_t>(grid_height_), static_cast<size_t>(grid_width_)},
                lfs::core::Device::CUDA);
        } else {
            identity_grid_template_ = {};
        }

        for (auto& state : dma_) {
            state = {};
            LFS_CUDA_CHECK(cudaEventCreateWithFlags(&state.h2d_done, cudaEventDisableTiming));
            LFS_CUDA_CHECK(cudaEventCreateWithFlags(&state.d2h_done, cudaEventDisableTiming));
        }

        slots_ = {};
        slot_clock_ = 0;
        copy_stream_.reset();
    }

    float* BilateralGrid::staging_h2d_slice(const int row, const int component) const {
        return const_cast<lfs::core::Tensor&>(staging_h2d_).ptr<float>() +
               static_cast<size_t>(row * 3 + component) * slice_elements();
    }

    float* BilateralGrid::staging_d2h_slice(const int slot, const int component) const {
        return const_cast<lfs::core::Tensor&>(staging_d2h_).ptr<float>() +
               static_cast<size_t>(slot * 3 + component) * slice_elements();
    }

    void BilateralGrid::commit_pending_writeback(const int slot) const {
        auto& dma = dma_[static_cast<size_t>(slot)];
        if (dma.d2h_pending_image < 0) {
            return;
        }
        LFS_CUDA_CHECK(cudaEventSynchronize(dma.d2h_done));
        auto& self = const_cast<BilateralGrid&>(*this);
        const int img = dma.d2h_pending_image;
        const size_t elems = slice_elements();
        const size_t bytes = elems * sizeof(float);
        const size_t host_offset = static_cast<size_t>(img) * elems;
        std::memcpy(self.grids_.ptr<float>() + host_offset, staging_d2h_slice(slot, 0), bytes);
        std::memcpy(self.exp_avg_.ptr<float>() + host_offset, staging_d2h_slice(slot, 1), bytes);
        std::memcpy(self.exp_avg_sq_.ptr<float>() + host_offset, staging_d2h_slice(slot, 2), bytes);
        grid_materialized_[static_cast<size_t>(img)] = 1;
        moments_materialized_[static_cast<size_t>(img)] = 1;
        dma.d2h_pending_image = -1;
    }

    void BilateralGrid::materialize_all_host_grids() const {
        if (parameterization_ != BilateralGridParameterization::Affine) {
            return;
        }
        auto& self = const_cast<BilateralGrid&>(*this);
        const size_t spatial = static_cast<size_t>(grid_guidance_) *
                               static_cast<size_t>(grid_height_) *
                               static_cast<size_t>(grid_width_);
        const size_t c = static_cast<size_t>(channels_);
        float* const data = self.grids_.ptr<float>();
        for (int image = 0; image < num_images_; ++image) {
            auto& mat = grid_materialized_[static_cast<size_t>(image)];
            if (mat) {
                continue;
            }
            for (const size_t channel : {size_t{0}, size_t{5}, size_t{10}}) {
                std::fill_n(data + (static_cast<size_t>(image) * c + channel) * spatial, spatial, 1.0f);
            }
            mat = 1;
        }
    }

    float* BilateralGrid::device_slice(lfs::core::Tensor& resident, const int slot) const {
        return resident.ptr<float>() + static_cast<size_t>(slot) * slice_elements();
    }

    int BilateralGrid::resident_slot(const int image_idx) {
        assert(image_idx >= 0 && image_idx < num_images_);
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        auto sync_stream_and_resident = [&]() {
            if (copy_stream_) {
                if (lfs::core::is_stream_retired(*copy_stream_)) {
                    copy_stream_.reset();
                } else if (*copy_stream_ != stream) {
                    LFS_CUDA_CHECK(cudaStreamSynchronize(*copy_stream_));
                }
            }
            copy_stream_ = stream;
            for (auto* resident : {&resident_grids_, &resident_exp_avg_, &resident_exp_avg_sq_}) {
                resident->sync_to_stream(stream);
                if (resident->stream() != stream)
                    resident->set_stream(stream);
            }
        };

        size_t victim = 0;
        for (size_t s = 0; s < slots_.size(); ++s) {
            if (slots_[s].image == image_idx) {
                slots_[s].last_use = ++slot_clock_;
                sync_stream_and_resident();
                return static_cast<int>(s);
            }
            if (slots_[s].last_use < slots_[victim].last_use) {
                victim = s;
            }
        }
        // If this image was recently evicted from another slot and its D2H staging copy
        // has not been committed to pageable host memory yet, commit it before reading.
        for (int s = 0; s < kResidentSlots; ++s) {
            if (dma_[static_cast<size_t>(s)].d2h_pending_image == image_idx) {
                commit_pending_writeback(s);
            }
        }
        write_back(static_cast<int>(victim));

        sync_stream_and_resident();
        const size_t elements = slice_elements();
        const size_t bytes = elements * sizeof(float);
        const size_t host_offset = static_cast<size_t>(image_idx) * elements;
        const int v = static_cast<int>(victim);
        const bool grid_mat = grid_materialized_[static_cast<size_t>(image_idx)] != 0;
        const bool moments_mat = moments_materialized_[static_cast<size_t>(image_idx)] != 0;

        const int upload_row = v % kUploadRows;
        auto& dma = dma_[static_cast<size_t>(upload_row)];
        if ((grid_mat || moments_mat) && dma.h2d_pending) {
            LFS_CUDA_CHECK(cudaEventSynchronize(dma.h2d_done));
            dma.h2d_pending = false;
        }

        if (grid_mat) {
            float* const staged = staging_h2d_slice(upload_row, 0);
            std::memcpy(staged, grids_.ptr<float>() + host_offset, bytes);
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                device_slice(resident_grids_, v), staged, bytes, cudaMemcpyHostToDevice, stream));
        } else if (parameterization_ == BilateralGridParameterization::Affine) {
            identity_grid_template_.sync_to_stream(stream);
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                device_slice(resident_grids_, v), identity_grid_template_.ptr<float>(),
                bytes, cudaMemcpyDeviceToDevice, stream));
        } else {
            LFS_CUDA_CHECK(cudaMemsetAsync(device_slice(resident_grids_, v), 0, bytes, stream));
        }

        if (moments_mat) {
            float* const staged_avg = staging_h2d_slice(upload_row, 1);
            float* const staged_avg_sq = staging_h2d_slice(upload_row, 2);
            std::memcpy(staged_avg, exp_avg_.ptr<float>() + host_offset, bytes);
            std::memcpy(staged_avg_sq, exp_avg_sq_.ptr<float>() + host_offset, bytes);
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                device_slice(resident_exp_avg_, v), staged_avg, bytes, cudaMemcpyHostToDevice, stream));
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                device_slice(resident_exp_avg_sq_, v), staged_avg_sq, bytes, cudaMemcpyHostToDevice, stream));
        } else {
            LFS_CUDA_CHECK(cudaMemsetAsync(device_slice(resident_exp_avg_, v), 0, bytes, stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(device_slice(resident_exp_avg_sq_, v), 0, bytes, stream));
        }

        if (grid_mat || moments_mat) {
            LFS_CUDA_CHECK(cudaEventRecord(dma.h2d_done, stream));
            dma.h2d_pending = true;
        }

        slots_[victim] = {.image = image_idx, .dirty = false, .last_use = ++slot_clock_};
        return v;
    }

    void BilateralGrid::write_back(const int slot) const {
        auto& state = slots_[static_cast<size_t>(slot)];
        if (state.image < 0 || !state.dirty) {
            return;
        }
        commit_pending_writeback(slot);
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        if (copy_stream_) {
            if (lfs::core::is_stream_retired(*copy_stream_)) {
                copy_stream_.reset();
            } else if (*copy_stream_ != stream) {
                LFS_CUDA_CHECK(cudaStreamSynchronize(*copy_stream_));
            }
        }
        copy_stream_ = stream;
        auto& self = const_cast<BilateralGrid&>(*this);
        for (auto* resident : {&self.resident_grids_, &self.resident_exp_avg_, &self.resident_exp_avg_sq_}) {
            resident->sync_to_stream(stream);
        }
        const size_t bytes = slice_elements() * sizeof(float);
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            staging_d2h_slice(slot, 0), device_slice(self.resident_grids_, slot),
            bytes, cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            staging_d2h_slice(slot, 1), device_slice(self.resident_exp_avg_, slot),
            bytes, cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            staging_d2h_slice(slot, 2), device_slice(self.resident_exp_avg_sq_, slot),
            bytes, cudaMemcpyDeviceToHost, stream));
        auto& dma = dma_[static_cast<size_t>(slot)];
        LFS_CUDA_CHECK(cudaEventRecord(dma.d2h_done, stream));
        dma.d2h_pending_image = state.image;
        state.dirty = false;
    }

    void BilateralGrid::flush_resident() const {
        for (int s = 0; s < kResidentSlots; ++s) {
            write_back(s);
        }
        for (int s = 0; s < kResidentSlots; ++s) {
            commit_pending_writeback(s);
        }
        if (copy_stream_) {
            if (lfs::core::is_stream_retired(*copy_stream_)) {
                copy_stream_.reset();
            } else {
                LFS_CUDA_CHECK(cudaStreamSynchronize(*copy_stream_));
            }
        }
    }

    void BilateralGrid::drop_resident() {
        flush_resident();
        slots_ = {};
    }

    lfs::core::Tensor& BilateralGrid::grids() {
        drop_resident();
        materialize_all_host_grids();
        grid_materialized_.assign(static_cast<size_t>(num_images_), 1);
        return grids_;
    }

    const lfs::core::Tensor& BilateralGrid::grids() const {
        flush_resident();
        materialize_all_host_grids();
        return grids_;
    }

    lfs::core::Tensor BilateralGrid::channel_mean_of_image(int image_idx) {
        const auto slot = static_cast<size_t>(resident_slot(image_idx));
        return resident_grids_.slice(0, slot, slot + 1).squeeze(0).flatten(1).mean(1);
    }

    lfs::core::Tensor BilateralGrid::project_slice(int image_idx) {
        auto mean = channel_mean_of_image(image_idx);
        const int slot = resident_slot(image_idx);
        slots_[static_cast<size_t>(slot)].dirty = true;
        kernels::launch_bilateral_grid_project_mean(
            device_slice(resident_grids_, slot), mean.ptr<float>(), identity_mean_.ptr<float>(),
            1, channels_, grid_guidance_, grid_height_, grid_width_, 1, core::getCurrentCUDAStream());
        return mean;
    }

    void BilateralGrid::project_image(int image_idx) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::project_image: image_idx out of range");
        }
        const auto mean = project_slice(image_idx);
        const float spatial = static_cast<float>(grid_guidance_ * grid_height_ * grid_width_);
        const float inv_n_spatial = 1.0f / (static_cast<float>(num_images_) * spatial);
        kernels::launch_bilateral_grid_update_shared_offset(
            channel_sum_.ptr<float>(), shared_offset_.ptr<float>(),
            identity_mean_.ptr<float>(), mean.ptr<float>(), identity_mean_.ptr<float>(),
            channels_, spatial, inv_n_spatial, core::getCurrentCUDAStream());
    }

    void BilateralGrid::project_mean(bool per_image) {
        assert(grids_.is_valid());
        assert(grids_.ndim() == 5);
        assert(static_cast<int>(grids_.shape()[0]) == num_images_);
        assert(static_cast<int>(grids_.shape()[1]) == channels_);
        assert(identity_mean_.is_valid());

        if (per_image) {
            for (int i = 0; i < num_images_; ++i) {
                project_image(i);
            }
            flush_resident();
            return;
        }
        rebuild_projection_state();
    }

    float BilateralGrid::max_abs_channel_mean_deviation() const {
        auto sum_cpu = channel_sum_.cpu();
        auto off_cpu = shared_offset_.cpu();
        auto id_cpu = identity_mean_.cpu();
        const float* sum = sum_cpu.ptr<float>();
        const float* off = off_cpu.ptr<float>();
        const float* id = id_cpu.ptr<float>();
        const float denom = static_cast<float>(num_images_) *
                            static_cast<float>(grid_guidance_ * grid_height_ * grid_width_);
        float max_dev = 0.0f;
        for (int c = 0; c < channels_; ++c) {
            const float mean = sum[c] / denom + off[c];
            max_dev = std::max(max_dev, std::abs(mean - id[c]));
        }
        return max_dev;
    }

    void BilateralGrid::log_eval_diagnostics() const {
        LOG_INFO("BilateralGrid drift: max_abs_channel_mean_deviation={:.6e} parameterization={}",
                 max_abs_channel_mean_deviation(),
                 bilateral_grid_parameterization_name(parameterization_));
    }

    void BilateralGrid::serialize(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&CHECKPOINT_MAGIC), sizeof(CHECKPOINT_MAGIC));
        os.write(reinterpret_cast<const char*>(&CHECKPOINT_VERSION), sizeof(CHECKPOINT_VERSION));

        os.write(reinterpret_cast<const char*>(&num_images_), sizeof(num_images_));
        os.write(reinterpret_cast<const char*>(&grid_width_), sizeof(grid_width_));
        os.write(reinterpret_cast<const char*>(&grid_height_), sizeof(grid_height_));
        os.write(reinterpret_cast<const char*>(&grid_guidance_), sizeof(grid_guidance_));

        serialize_config(os, config_, parameterization_);
        os.write(reinterpret_cast<const char*>(&step_), sizeof(step_));
        os.write(reinterpret_cast<const char*>(&current_lr_), sizeof(current_lr_));
        os.write(reinterpret_cast<const char*>(&initial_lr_), sizeof(initial_lr_));
        os.write(reinterpret_cast<const char*>(&total_iterations_), sizeof(total_iterations_));

        flush_resident();
        materialize_all_host_grids();
        os << grids_ << exp_avg_ << exp_avg_sq_;
        assert(last_step_.size() == static_cast<size_t>(num_images_));
        const size_t last_step_bytes = last_step_.size() * sizeof(int64_t);
        os.write(reinterpret_cast<const char*>(last_step_.data()),
                 static_cast<std::streamsize>(last_step_bytes));
    }

    void BilateralGrid::deserialize(std::istream& is) {
        uint32_t magic = 0, version = 0;
        lfs::core::serialization_detail::read_exact(is, &magic, sizeof(magic), "bilateral-grid magic");
        lfs::core::serialization_detail::read_exact(is, &version, sizeof(version), "bilateral-grid version");

        if (magic != CHECKPOINT_MAGIC) {
            throw std::runtime_error("Invalid BilateralGrid checkpoint");
        }
        if (version < CHECKPOINT_MIN_VERSION || version > CHECKPOINT_VERSION) {
            config_serialization_detail::throw_unsupported_component_version(
                "BilateralGrid", version, CHECKPOINT_MIN_VERSION, CHECKPOINT_VERSION);
        }

        int num_images = 0;
        int grid_width = 0;
        int grid_height = 0;
        int grid_guidance = 0;
        Config config{};
        BilateralGridParameterization parameterization = BilateralGridParameterization::Affine;
        int64_t step = 0;
        double current_lr = 0.0;
        double initial_lr = 0.0;
        int total_iterations = 0;
        lfs::core::serialization_detail::read_exact(is, &num_images, sizeof(num_images), "bilateral-grid image count");
        lfs::core::serialization_detail::read_exact(is, &grid_width, sizeof(grid_width), "bilateral-grid width");
        lfs::core::serialization_detail::read_exact(is, &grid_height, sizeof(grid_height), "bilateral-grid height");
        lfs::core::serialization_detail::read_exact(is, &grid_guidance, sizeof(grid_guidance), "bilateral-grid guidance size");
        if (version == CHECKPOINT_MIN_VERSION) {
            config = deserialize_legacy_config(is);
        } else {
            const auto parsed = deserialize_config(is);
            config = parsed.config;
            parameterization = parsed.parameterization;
        }
        lfs::core::serialization_detail::read_exact(is, &step, sizeof(step), "bilateral-grid step");
        lfs::core::serialization_detail::read_exact(is, &current_lr, sizeof(current_lr), "bilateral-grid learning rate");
        lfs::core::serialization_detail::read_exact(is, &initial_lr, sizeof(initial_lr), "bilateral-grid initial learning rate");
        lfs::core::serialization_detail::read_exact(
            is, &total_iterations, sizeof(total_iterations), "bilateral-grid iteration count");

        if (num_images <= 0 || grid_width <= 0 || grid_height <= 0 || grid_guidance <= 0 ||
            num_images > 10'000'000 || grid_width > 4096 || grid_height > 4096 || grid_guidance > 4096 ||
            step < 0 || total_iterations <= 0 ||
            !std::isfinite(current_lr) || current_lr < 0.0 ||
            !std::isfinite(initial_lr) || initial_lr < 0.0 ||
            !std::isfinite(config.lr) || config.lr < 0.0 ||
            !std::isfinite(config.beta1) || config.beta1 < 0.0 || config.beta1 >= 1.0 ||
            !std::isfinite(config.beta2) || config.beta2 < 0.0 || config.beta2 >= 1.0 ||
            !std::isfinite(config.eps) || config.eps <= 0.0 || config.warmup_steps < 0 ||
            !std::isfinite(config.warmup_start_factor) || config.warmup_start_factor < 0.0 ||
            !std::isfinite(config.final_lr_factor) || config.final_lr_factor <= 0.0) {
            throw std::runtime_error("Invalid BilateralGrid checkpoint state");
        }

        const int channels = bilateral_grid_channel_count(parameterization);
        uint64_t grid_elements = static_cast<uint64_t>(num_images);
        for (const auto factor : {static_cast<size_t>(channels),
                                  static_cast<size_t>(grid_guidance),
                                  static_cast<size_t>(grid_height),
                                  static_cast<size_t>(grid_width)}) {
            if (grid_elements > std::numeric_limits<uint64_t>::max() / factor)
                throw std::runtime_error("Invalid BilateralGrid checkpoint: grid size overflows");
            grid_elements *= factor;
        }
        if (grid_elements > lfs::core::MAX_SERIALIZED_TENSOR_BYTES / sizeof(float) ||
            grid_elements > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("Invalid BilateralGrid checkpoint: grid exceeds CUDA kernel index budget");
        }

        lfs::core::Tensor grids, exp_avg, exp_avg_sq;
        lfs::core::serialization_detail::read_serialized_tensor(is, grids, /*use_pinned=*/false);
        lfs::core::serialization_detail::read_serialized_tensor(is, exp_avg, /*use_pinned=*/false);
        lfs::core::serialization_detail::read_serialized_tensor(is, exp_avg_sq, /*use_pinned=*/false);

        std::vector<int64_t> last_step(static_cast<size_t>(num_images), 0);
        if (version >= 3) {
            lfs::core::serialization_detail::read_exact(
                is, last_step.data(), last_step.size() * sizeof(int64_t),
                "bilateral-grid last_step");
            for (const int64_t last : last_step) {
                if (last < 0) {
                    throw std::runtime_error("Invalid BilateralGrid checkpoint last_step");
                }
            }
        }
        const lfs::core::TensorShape expected_shape{
            static_cast<size_t>(num_images), static_cast<size_t>(channels),
            static_cast<size_t>(grid_guidance), static_cast<size_t>(grid_height), static_cast<size_t>(grid_width)};
        if (grids.dtype() != lfs::core::DataType::Float32 || grids.shape() != expected_shape ||
            exp_avg.dtype() != lfs::core::DataType::Float32 || exp_avg.shape() != expected_shape ||
            exp_avg_sq.dtype() != lfs::core::DataType::Float32 || exp_avg_sq.shape() != expected_shape) {
            throw std::runtime_error("Invalid BilateralGrid checkpoint tensor schema");
        }

        // read_serialized_tensor already produces contiguous unpinned CPU tensors;
        // do not call .cpu() because Tensor::cpu() clones into pinned memory.
        assert(grids.device() == lfs::core::Device::CPU);
        assert(exp_avg.device() == lfs::core::Device::CPU);
        assert(exp_avg_sq.device() == lfs::core::Device::CPU);

        const size_t spatial = static_cast<size_t>(grid_guidance) * static_cast<size_t>(grid_height) *
                               static_cast<size_t>(grid_width);
        const size_t temp_size = std::max(size_t(2048), (spatial + 255) / 256);
        auto tv_temp_buffer = lfs::core::Tensor::empty({temp_size}, lfs::core::Device::CUDA);
        auto tv_loss_scalar = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
        auto slice_grad = lfs::core::Tensor::zeros(
            {static_cast<size_t>(channels), static_cast<size_t>(grid_guidance),
             static_cast<size_t>(grid_height), static_cast<size_t>(grid_width)},
            lfs::core::Device::CUDA);

        num_images_ = num_images;
        grid_width_ = grid_width;
        grid_height_ = grid_height;
        grid_guidance_ = grid_guidance;
        channels_ = channels;
        parameterization_ = parameterization;
        config_ = config;
        step_ = step;
        current_lr_ = current_lr;
        initial_lr_ = initial_lr;
        total_iterations_ = total_iterations;
        grids_ = std::move(grids);
        exp_avg_ = std::move(exp_avg);
        exp_avg_sq_ = std::move(exp_avg_sq);
        grid_materialized_.assign(static_cast<size_t>(num_images), 1);
        moments_materialized_.assign(static_cast<size_t>(num_images), 1);
        slice_grad_ = std::move(slice_grad);
        tv_temp_buffer_ = std::move(tv_temp_buffer);
        tv_loss_scalar_ = std::move(tv_loss_scalar);
        last_step_ = std::move(last_step);
        allocate_resident_slots();
        rebuild_identity_mean();
        rebuild_projection_state();
    }

    void BilateralGrid::adopt_checkpoint_state(BilateralGrid& loaded) {
        if (parameterization_ != loaded.parameterization_) {
            throw std::runtime_error(
                std::string("BilateralGrid parameterization mismatch: checkpoint is ") +
                bilateral_grid_parameterization_name(loaded.parameterization_) +
                ", current is " +
                bilateral_grid_parameterization_name(parameterization_));
        }
        std::swap(grids_, loaded.grids_);
        std::swap(exp_avg_, loaded.exp_avg_);
        std::swap(exp_avg_sq_, loaded.exp_avg_sq_);
        std::swap(grid_materialized_, loaded.grid_materialized_);
        std::swap(moments_materialized_, loaded.moments_materialized_);
        std::swap(staging_h2d_, loaded.staging_h2d_);
        std::swap(staging_d2h_, loaded.staging_d2h_);
        std::swap(identity_grid_template_, loaded.identity_grid_template_);
        std::swap(resident_grids_, loaded.resident_grids_);
        std::swap(resident_exp_avg_, loaded.resident_exp_avg_);
        std::swap(resident_exp_avg_sq_, loaded.resident_exp_avg_sq_);
        std::swap(slots_, loaded.slots_);
        std::swap(dma_, loaded.dma_);
        std::swap(slot_clock_, loaded.slot_clock_);
        std::swap(copy_stream_, loaded.copy_stream_);
        std::swap(slice_grad_, loaded.slice_grad_);
        std::swap(tv_temp_buffer_, loaded.tv_temp_buffer_);
        std::swap(tv_loss_scalar_, loaded.tv_loss_scalar_);
        std::swap(identity_mean_, loaded.identity_mean_);
        std::swap(shared_offset_, loaded.shared_offset_);
        std::swap(channel_sum_, loaded.channel_sum_);
        std::swap(config_, loaded.config_);
        std::swap(step_, loaded.step_);
        std::swap(last_step_, loaded.last_step_);
        std::swap(current_lr_, loaded.current_lr_);
        std::swap(initial_lr_, loaded.initial_lr_);
        std::swap(total_iterations_, loaded.total_iterations_);
        std::swap(num_images_, loaded.num_images_);
        std::swap(grid_width_, loaded.grid_width_);
        std::swap(grid_height_, loaded.grid_height_);
        std::swap(grid_guidance_, loaded.grid_guidance_);
        std::swap(channels_, loaded.channels_);
        std::swap(parameterization_, loaded.parameterization_);
    }

} // namespace lfs::training
