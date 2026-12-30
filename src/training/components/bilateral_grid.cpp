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
                !std::isfinite(config.final_lr_factor) || config.final_lr_factor <= 0.0 ||
                !std::isfinite(config.lr_scale) || config.lr_scale < 0.0) {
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
          resident_all_(std::move(other.resident_all_)),
          resident_slots_(other.resident_slots_),
          d2h_rows_(other.d2h_rows_),
          upload_rows_(other.upload_rows_),
          upload_cursor_(other.upload_cursor_),
          slots_(std::move(other.slots_)),
          d2h_dma_(std::move(other.d2h_dma_)),
          h2d_dma_(std::move(other.h2d_dma_)),
          slot_clock_(other.slot_clock_),
          copy_stream_(other.copy_stream_),
          slice_grad_(std::move(other.slice_grad_)),
          interp_slice_dev_(std::move(other.interp_slice_dev_)),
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
        other.resident_slots_ = 0;
        other.d2h_rows_ = 0;
        other.upload_rows_ = 0;
        other.upload_cursor_ = 0;
        other.slots_.clear();
        other.d2h_dma_.clear();
        other.h2d_dma_.clear();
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
        resident_all_ = std::move(other.resident_all_);
        resident_slots_ = other.resident_slots_;
        d2h_rows_ = other.d2h_rows_;
        upload_rows_ = other.upload_rows_;
        upload_cursor_ = other.upload_cursor_;
        slots_ = std::move(other.slots_);
        d2h_dma_ = std::move(other.d2h_dma_);
        h2d_dma_ = std::move(other.h2d_dma_);
        slot_clock_ = other.slot_clock_;
        copy_stream_ = other.copy_stream_;
        slice_grad_ = std::move(other.slice_grad_);
        interp_slice_dev_ = std::move(other.interp_slice_dev_);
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
        other.resident_slots_ = 0;
        other.d2h_rows_ = 0;
        other.upload_rows_ = 0;
        other.upload_cursor_ = 0;
        other.slots_.clear();
        other.d2h_dma_.clear();
        other.h2d_dma_.clear();
        other.copy_stream_.reset();
        return *this;
    }

    lfs::core::Tensor BilateralGrid::apply(const lfs::core::Tensor& rgb, int image_idx,
                                           kernels::GridCoordinates coords,
                                           const lfs::core::DataType output_dtype, const bool clamp_01,
                                           const kernels::GridRegion region) {
        const std::lock_guard lock(resident_mutex_);
        if (image_idx < 0 || image_idx >= num_images_)
            throw std::out_of_range("BilateralGrid::apply: image_idx out of range");
        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::apply", /*allow_fp16=*/true);
        if (output_dtype != lfs::core::DataType::Float32 && output_dtype != lfs::core::DataType::Float16)
            throw std::invalid_argument("BilateralGrid::apply: output dtype must be Float32 or Float16");

        const auto rgb_cont = rgb.contiguous();
        auto output = lfs::core::Tensor::empty(rgb.shape(), lfs::core::Device::CUDA, output_dtype);

        const cudaStream_t stream = core::getCurrentCUDAStream();
        const int slot = resident_slot(image_idx);
        rgb_cont.sync_to_stream(stream);
        resident_all_.sync_to_stream(stream);
        shared_offset_.sync_to_stream(stream);
        output.sync_to_stream(stream);
        if (output.stream() != stream)
            output.set_stream(stream);

        const float* grid_ptr = device_slice(slot, 0);
        const float* offset_ptr = shared_offset_.ptr<float>();
        assert(static_cast<int>(grids_.shape()[1]) == channels_);
        kernels::launch_bilateral_grid_slice_forward(
            grid_ptr, kernels::FloatImageView(rgb_cont), kernels::MutableFloatImageView(output),
            grid_guidance_, grid_height_, grid_width_, layout.height, layout.width, offset_ptr,
            {.chw = layout.chw, .exposure_chroma = parameterization_ == BilateralGridParameterization::ExposureChroma},
            stream, coords, clamp_01, region);
        return output;
    }

    lfs::core::Tensor BilateralGrid::apply_interpolated(const lfs::core::Tensor& rgb, int left_idx, int right_idx,
                                                        float fraction, kernels::GridCoordinates coords,
                                                        lfs::core::DataType output_dtype, const bool clamp_01,
                                                        kernels::GridRegion region) {
        const std::lock_guard lock(resident_mutex_);
        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::apply_interpolated", /*allow_fp16=*/true);
        if (output_dtype != lfs::core::DataType::Float32 && output_dtype != lfs::core::DataType::Float16) {
            throw std::invalid_argument("BilateralGrid::apply_interpolated: output_dtype must be Float32 or Float16");
        }
        const auto identity_output = [&]() {
            lfs::core::Tensor out = rgb.contiguous();
            if (out.dtype() != output_dtype) {
                out = out.to(output_dtype);
            } else {
                out = out.clone();
            }
            if (clamp_01) {
                out = out.clamp(0.0f, 1.0f);
            }
            return out;
        };
        if (left_idx < 0 || left_idx >= num_images_ || right_idx < 0 || right_idx >= num_images_) {
            return identity_output();
        }
        flush_resident();

        const bool left_mat = static_cast<size_t>(left_idx) < grid_materialized_.size() &&
                              grid_materialized_[static_cast<size_t>(left_idx)] != 0u;
        const bool right_mat = static_cast<size_t>(right_idx) < grid_materialized_.size() &&
                               grid_materialized_[static_cast<size_t>(right_idx)] != 0u;
        if (!left_mat && !right_mat) {
            return identity_output();
        }

        const size_t spatial = static_cast<size_t>(grid_guidance_) *
                               static_cast<size_t>(grid_height_) *
                               static_cast<size_t>(grid_width_);
        const size_t elems = static_cast<size_t>(channels_) * spatial;
        const auto id_cpu = identity_mean_.cpu().contiguous();
        const float* id = id_cpu.ptr<float>();
        const auto shared_off_cpu = shared_offset_.is_valid() ? shared_offset_.cpu().contiguous() : lfs::core::Tensor{};
        const float* shared_off = (shared_off_cpu.is_valid() && shared_off_cpu.numel() >= static_cast<size_t>(channels_))
                                      ? shared_off_cpu.ptr<float>()
                                      : nullptr;
        const float* host_grids = grids_.ptr<float>();
        const float* g_left = left_mat ? (host_grids + static_cast<size_t>(left_idx) * elems) : nullptr;
        const float* g_right = right_mat ? (host_grids + static_cast<size_t>(right_idx) * elems) : nullptr;

        const float f = std::clamp(fraction, 0.0f, 1.0f);
        const float w_left = 1.0f - f;
        const float w_right = f;
        const bool distinct_neighbors = (left_idx != right_idx);

        std::vector<float> blended(elems, 0.0f);
        bool any_nonzero = false;
        for (int c = 0; c < channels_; ++c) {
            const double id_c = static_cast<double>(id[c]);
            const double off_c = shared_off ? static_cast<double>(shared_off[c]) : 0.0;
            const size_t off = static_cast<size_t>(c) * spatial;
            double cov = 0.0;
            double blend_e = 0.0;
            for (size_t k = 0; k < spatial; ++k) {
                const double eff_l = g_left ? (static_cast<double>(g_left[off + k]) + off_c) : id_c;
                const double eff_r = g_right ? (static_cast<double>(g_right[off + k]) + off_c) : id_c;
                const double dl = eff_l - id_c;
                const double dr = eff_r - id_c;
                const double db = static_cast<double>(w_left) * dl + static_cast<double>(w_right) * dr;
                cov += dl * dr;
                blend_e += db * db;
            }
            double shrink = 0.0;
            if (blend_e > 1e-12) {
                if (distinct_neighbors) {
                    shrink = cov > 0.0 ? std::clamp(cov / blend_e, 0.0, 1.0) : 0.0;
                } else {
                    shrink = 0.5;
                }
            }
            if (shrink > 1e-6)
                any_nonzero = true;
            for (size_t k = 0; k < spatial; ++k) {
                const double eff_l = g_left ? (static_cast<double>(g_left[off + k]) + off_c) : id_c;
                const double eff_r = g_right ? (static_cast<double>(g_right[off + k]) + off_c) : id_c;
                const double dl = eff_l - id_c;
                const double dr = eff_r - id_c;
                const double db = static_cast<double>(w_left) * dl + static_cast<double>(w_right) * dr;
                blended[off + k] = static_cast<float>(id_c + shrink * db);
            }
        }
        if (!any_nonzero) {
            return identity_output();
        }

        const cudaStream_t stream = core::getCurrentCUDAStream();
        if (!interp_slice_dev_.is_valid() || interp_slice_dev_.numel() != elems) {
            interp_slice_dev_ = lfs::core::Tensor::empty(
                {static_cast<size_t>(channels_), static_cast<size_t>(grid_guidance_),
                 static_cast<size_t>(grid_height_), static_cast<size_t>(grid_width_)},
                lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        }
        interp_slice_dev_.sync_to_stream(stream);
        if (interp_slice_dev_.stream() != stream)
            interp_slice_dev_.set_stream(stream);
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            interp_slice_dev_.ptr<float>(), blended.data(), elems * sizeof(float),
            cudaMemcpyHostToDevice, stream));
        // Wait for pageable H2D copy to complete before stack vector `blended` goes out of scope.
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto rgb_cont = rgb.contiguous();
        auto output = lfs::core::Tensor::empty(rgb.shape(), lfs::core::Device::CUDA, output_dtype);
        rgb_cont.sync_to_stream(stream);
        output.sync_to_stream(stream);
        if (output.stream() != stream)
            output.set_stream(stream);

        // Effective coefficients already include shared_offset_, so pass nullptr here.
        kernels::launch_bilateral_grid_slice_forward(
            interp_slice_dev_.ptr<float>(), kernels::FloatImageView(rgb_cont),
            kernels::MutableFloatImageView(output),
            grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
            nullptr,
            {.chw = layout.chw, .exposure_chroma = parameterization_ == BilateralGridParameterization::ExposureChroma},
            stream, coords, clamp_01, region);
        return output;
    }

    void BilateralGrid::apply_after_ppisp(const lfs::core::Tensor& raw_rgb, lfs::core::Tensor& output,
                                          const kernels::PPISPParamsView& ppisp, int image_idx,
                                          kernels::GridCoordinates coords, const bool clamp_01) {
        const std::lock_guard lock(resident_mutex_);
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::apply_after_ppisp: image_idx out of range");
        }
        const ImageLayout layout = validate_image_tensor(raw_rgb, "BilateralGrid::apply_after_ppisp", /*allow_fp16=*/true);
        const ImageLayout out_layout = validate_image_tensor(output, "BilateralGrid::apply_after_ppisp", /*allow_fp16=*/true);
        if (!layout.chw || !out_layout.chw || raw_rgb.shape() != output.shape()) {
            throw std::invalid_argument("BilateralGrid::apply_after_ppisp: expects matching CHW raw_rgb and output shapes");
        }

        const auto rgb_cont = raw_rgb.contiguous();
        (void)output.data_ptr();
        LFS_ASSERT_MSG(output.is_contiguous(), "BilateralGrid::apply_after_ppisp: output tensor must be contiguous");
        LFS_ASSERT_MSG(!(rgb_cont.data_ptr() == output.data_ptr() && rgb_cont.dtype() != output.dtype()),
                       "BilateralGrid::apply_after_ppisp: mixed-width in-place aliasing is unsupported");

        const cudaStream_t stream = core::getCurrentCUDAStream();
        const int slot = resident_slot(image_idx);
        rgb_cont.sync_to_stream(stream);
        resident_all_.sync_to_stream(stream);
        shared_offset_.sync_to_stream(stream);
        if (output.data_ptr() != rgb_cont.data_ptr())
            output.sync_to_stream(stream);
        if (output.stream() != stream)
            output.set_stream(stream);

        const float* grid_ptr = device_slice(slot, 0);
        const float* offset_ptr = shared_offset_.ptr<float>();
        const bool chroma = parameterization_ == BilateralGridParameterization::ExposureChroma;
        kernels::launch_ppisp_bilateral_slice_forward_chw(
            ppisp, grid_ptr, kernels::FloatImageView(rgb_cont), kernels::MutableFloatImageView(output),
            grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
            offset_ptr, chroma, stream, coords, clamp_01);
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
                                          kernels::GridCoordinates coords, kernels::AppearanceGradientGate gate,
                                          const lfs::core::Tensor& add_grad) {
        if (!grad.is_valid())
            throw std::invalid_argument("BilateralGrid::backward_in_place: grad tensor is invalid");
        (void)grad.data_ptr();
        LFS_ASSERT_MSG(grad.is_contiguous(), "BilateralGrid::backward_in_place requires contiguous storage");
        backward_into(rgb, grad, grad, image_idx, coords, gate, add_grad);
    }

    void BilateralGrid::backward_after_ppisp_in_place(const lfs::core::Tensor& raw_rgb, lfs::core::Tensor& grad,
                                                      const kernels::PPISPParamsView& ppisp, int image_idx,
                                                      kernels::GridCoordinates coords,
                                                      kernels::AppearanceGradientGate gate) {
        const std::lock_guard lock(resident_mutex_);
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::backward_after_ppisp_in_place: image_idx out of range");
        }
        const ImageLayout layout = validate_image_tensor(raw_rgb, "BilateralGrid::backward_after_ppisp_in_place", /*allow_fp16=*/true);
        const ImageLayout grad_layout = validate_image_tensor(grad, "BilateralGrid::backward_after_ppisp_in_place");
        if (!layout.chw || !grad_layout.chw || raw_rgb.shape() != grad.shape()) {
            throw std::invalid_argument("BilateralGrid::backward_after_ppisp_in_place: expects matching CHW raw_rgb and grad shapes");
        }
        LFS_ASSERT_MSG(kernels::appearance_gradient_gate_valid(gate, layout.width, layout.height),
                       "BilateralGrid appearance gate is incomplete");

        const auto rgb_cont = raw_rgb.contiguous();
        (void)grad.data_ptr();
        LFS_ASSERT_MSG(grad.is_contiguous(), "BilateralGrid::backward_after_ppisp_in_place requires contiguous grad");

        const cudaStream_t stream = core::getCurrentCUDAStream();
        const int slot = resident_slot(image_idx);
        const auto grad_producer_stream = grad.stream();
        rgb_cont.sync_to_stream(stream);
        grad.sync_to_stream(stream);
        if (grad.stream() != stream)
            grad.set_stream(stream);
        resident_all_.sync_to_stream(stream);
        shared_offset_.sync_to_stream(stream);
        slice_grad_.sync_to_stream(stream);
        if (slice_grad_.stream() != stream)
            slice_grad_.set_stream(stream);

        const float* grid_ptr = device_slice(slot, 0);
        const float* offset_ptr = shared_offset_.ptr<float>();
        float* grad_grid_ptr = slice_grad_.ptr<float>();
        LFS_CUDA_CHECK(cudaMemsetAsync(grad_grid_ptr, 0, slice_elements() * sizeof(float), stream));

        const bool chroma = parameterization_ == BilateralGridParameterization::ExposureChroma;
        kernels::launch_ppisp_bilateral_slice_backward_chw(
            ppisp, grid_ptr, kernels::FloatImageView(rgb_cont), grad.ptr<float>(), grad_grid_ptr, grad.ptr<float>(),
            grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
            offset_ptr, chroma, stream, coords, gate);
        kernels::record_borrowed_loss_view_use(grad, stream, grad_producer_stream);
    }

    void BilateralGrid::backward_into(const lfs::core::Tensor& rgb,
                                      const lfs::core::Tensor& grad_output,
                                      lfs::core::Tensor& grad_rgb,
                                      int image_idx, kernels::GridCoordinates coords,
                                      kernels::AppearanceGradientGate gate,
                                      const lfs::core::Tensor& add_grad) {
        const std::lock_guard lock(resident_mutex_);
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

        lfs::core::Tensor add_grad_cont;
        std::optional<cudaStream_t> add_grad_producer_stream;
        const float* add_grad_ptr = nullptr;
        if (add_grad.is_valid()) {
            const ImageLayout add_layout = validate_image_tensor(add_grad, "BilateralGrid::backward(add_grad)");
            if (add_grad.shape() != rgb.shape() || add_layout.chw != layout.chw)
                throw std::invalid_argument("BilateralGrid::backward: add_grad shape must match rgb");
            add_grad_cont = add_grad.contiguous();
            if (add_grad_cont.data_ptr() != add_grad.data_ptr()) {
                kernels::record_borrowed_loss_view_use(add_grad, add_grad_cont.stream(), add_grad.stream());
            }
            add_grad_producer_stream = add_grad_cont.stream();
        }

        const cudaStream_t stream = core::getCurrentCUDAStream();
        const int slot = resident_slot(image_idx);
        const auto grad_out_producer_stream = grad_out_cont.stream();
        const auto grad_rgb_producer_stream = grad_rgb.stream();
        rgb_cont.sync_to_stream(stream);
        grad_out_cont.sync_to_stream(stream);
        if (add_grad_cont.is_valid()) {
            add_grad_cont.sync_to_stream(stream);
            add_grad_ptr = add_grad_cont.ptr<float>();
        }
        resident_all_.sync_to_stream(stream);
        shared_offset_.sync_to_stream(stream);
        if (grad_rgb.data_ptr() != grad_out_cont.data_ptr())
            grad_rgb.sync_to_stream(stream);
        if (grad_rgb.stream() != stream)
            grad_rgb.set_stream(stream);
        slice_grad_.sync_to_stream(stream);
        if (slice_grad_.stream() != stream)
            slice_grad_.set_stream(stream);

        const float* grid_ptr = device_slice(slot, 0);
        const float* offset_ptr = shared_offset_.ptr<float>();
        float* grad_grid_ptr = slice_grad_.ptr<float>();
        assert(static_cast<int>(grids_.shape()[1]) == channels_);

        LFS_CUDA_CHECK(cudaMemsetAsync(
            grad_grid_ptr, 0, slice_elements() * sizeof(float), stream));

        kernels::launch_bilateral_grid_slice_backward(
            grid_ptr, kernels::FloatImageView(rgb_cont), grad_out_cont.ptr<float>(), grad_grid_ptr, grad_rgb.ptr<float>(),
            grid_guidance_, grid_height_, grid_width_, layout.height, layout.width, offset_ptr,
            {.chw = layout.chw, .exposure_chroma = parameterization_ == BilateralGridParameterization::ExposureChroma},
            stream, coords, gate, add_grad_ptr);
        kernels::record_borrowed_loss_view_use(grad_out_cont, stream, grad_out_producer_stream);
        if (grad_rgb.data_ptr() != grad_out_cont.data_ptr())
            kernels::record_borrowed_loss_view_use(grad_rgb, stream, grad_rgb_producer_stream);
        if (add_grad_cont.is_valid())
            kernels::record_borrowed_loss_view_use(add_grad_cont, stream, *add_grad_producer_stream);
    }

    lfs::core::Tensor BilateralGrid::tv_loss_gpu() {
        const std::lock_guard lock(resident_mutex_);
        assert(static_cast<int>(grids_.shape()[1]) == channels_);
        auto total = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
        for (int i = 0; i < num_images_; ++i) {
            total = total.add(tv_loss_gpu_locked(i, 0, false));
        }
        return total;
    }

    lfs::core::Tensor BilateralGrid::tv_loss_gpu(int image_idx, int normalization, bool periodic) {
        const std::lock_guard lock(resident_mutex_);
        return tv_loss_gpu_locked(image_idx, normalization, periodic);
    }

    lfs::core::Tensor BilateralGrid::tv_loss_gpu_locked(int image_idx, int normalization, bool periodic) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::tv_loss_gpu: image_idx out of range");
        }
        // Both single-block and stage2 TV kernels directly assign *tv_loss = result (no atomicAdd).
        kernels::launch_bilateral_grid_tv_forward(
            device_slice(resident_slot(image_idx), 0), tv_loss_scalar_.ptr<float>(),
            tv_temp_buffer_.ptr<float>(),
            1, channels_, grid_guidance_, grid_height_, grid_width_,
            normalization > 0 ? normalization : num_images_, core::getCurrentCUDAStream(), periodic);
        return tv_loss_scalar_;
    }

    void BilateralGrid::tv_backward(float tv_weight) {
        const std::lock_guard lock(resident_mutex_);
        for (int i = 0; i < num_images_; ++i) {
            LFS_CUDA_CHECK(cudaMemsetAsync(
                slice_grad_.ptr<float>(), 0, slice_elements() * sizeof(float), core::getCurrentCUDAStream()));
            tv_backward_locked(tv_weight, i, 0, false);
        }
    }

    void BilateralGrid::tv_backward(float tv_weight, int image_idx, int normalization, bool periodic) {
        const std::lock_guard lock(resident_mutex_);
        tv_backward_locked(tv_weight, image_idx, normalization, periodic);
    }

    void BilateralGrid::tv_backward_locked(float tv_weight, int image_idx, int normalization, bool periodic) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::tv_backward: image_idx out of range");
        }
        kernels::launch_bilateral_grid_tv_backward(
            device_slice(resident_slot(image_idx), 0), tv_weight, slice_grad_.ptr<float>(),
            1, channels_, grid_guidance_, grid_height_, grid_width_,
            normalization > 0 ? normalization : num_images_, core::getCurrentCUDAStream(), periodic);
    }

    void BilateralGrid::optimizer_step() {
        const std::lock_guard lock(resident_mutex_);
        for (int i = 0; i < num_images_; ++i) {
            optimizer_step_locked(i, /*zero_grad_after=*/false);
        }
        flush_resident();
    }

    void BilateralGrid::optimizer_step(int image_idx, const bool zero_grad_after) {
        const std::lock_guard lock(resident_mutex_);
        optimizer_step_locked(image_idx, zero_grad_after);
    }

    void BilateralGrid::optimizer_step_locked(int image_idx, const bool zero_grad_after) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::optimizer_step: image_idx out of range");
        }
        const int slot = resident_slot(image_idx);
        const cudaStream_t stream = core::getCurrentCUDAStream();
        slots_[static_cast<size_t>(slot)].dirty = true;
        float* const grid_ptr = device_slice(slot, 0);
        float* const exp_avg = device_slice(slot, 1);
        float* const exp_avg_sq = device_slice(slot, 2);

        float scale_avg = 1.0f;
        float scale_avg_sq = 1.0f;
        const int64_t K = step_ - last_step_[static_cast<size_t>(image_idx)];
        if (K > 1) {
            const double skipped = static_cast<double>(K - 1);
            scale_avg = static_cast<float>(std::pow(config_.beta1, skipped));
            scale_avg_sq = static_cast<float>(std::pow(config_.beta2, skipped));
        }
        float bc1_rcp, bc2_sqrt_rcp;
        compute_bias_corrections(bc1_rcp, bc2_sqrt_rcp);

        const float eff_lr = static_cast<float>(current_lr_ * config_.lr_scale);
        float* const grad_ptr = slice_grad_.ptr<float>();
        kernels::launch_bilateral_grid_adam_update(
            grid_ptr, exp_avg, exp_avg_sq, grad_ptr,
            static_cast<int>(slice_elements()),
            eff_lr,
            static_cast<float>(config_.beta1), static_cast<float>(config_.beta2),
            bc1_rcp, bc2_sqrt_rcp, static_cast<float>(config_.eps), stream,
            scale_avg, scale_avg_sq, zero_grad_after ? grad_ptr : nullptr);
        last_step_[static_cast<size_t>(image_idx)] = step_;
    }

    void BilateralGrid::step_image(int image_idx, float tv_weight, int normalization, bool periodic) {
        const std::lock_guard lock(resident_mutex_);
        nvtxRangePush("bilateral_grid_tv_backward");
        tv_backward_locked(tv_weight, image_idx, normalization, periodic);
        nvtxRangePop();

        const bool per_image_mean = parameterization_ == BilateralGridParameterization::ExposureChroma;
        lfs::core::Tensor mean_old;
        if (!per_image_mean)
            mean_old = channel_mean_of_image(image_idx);

        nvtxRangePush("bilateral_grid_adam");
        optimizer_step_locked(image_idx, /*zero_grad_after=*/true);
        nvtxRangePop();

        nvtxRangePush("bilateral_grid_project_mean");
        if (per_image_mean) {
            // The slice mean was the identity before Adam and is again now, so the
            // dataset sum and the shared offset stay as they are.
            project_slice_discard_mean(image_idx);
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

        scheduler_step_locked();
    }

    void BilateralGrid::zero_grad() {
        const std::lock_guard lock(resident_mutex_);
        LFS_CUDA_CHECK(cudaMemsetAsync(slice_grad_.ptr<float>(), 0,
                                       slice_grad_.numel() * sizeof(float), core::getCurrentCUDAStream()));
    }

    void BilateralGrid::scheduler_step() {
        const std::lock_guard lock(resident_mutex_);
        scheduler_step_locked();
    }

    void BilateralGrid::scheduler_step_locked() {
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
        for (auto& state : h2d_dma_) {
            if (state.done) {
                if (state.pending) {
                    const cudaError_t err = cudaEventSynchronize(state.done);
                    if (err != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                    state.pending = false;
                }
                const cudaError_t err = cudaEventDestroy(state.done);
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                }
                state.done = nullptr;
            }
        }
        for (auto& state : d2h_dma_) {
            if (state.done) {
                if (state.pending_image >= 0) {
                    const cudaError_t err = cudaEventSynchronize(state.done);
                    if (err != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                    state.pending_image = -1;
                }
                const cudaError_t err = cudaEventDestroy(state.done);
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                }
                state.done = nullptr;
            }
        }
    }

    void BilateralGrid::allocate_resident_slots() {
        destroy_dma_events();

        const size_t elems = slice_elements();
        const size_t three_bytes = 3u * elems * sizeof(float);
        constexpr size_t kMaxFullResidentGpuBytes = 4u * 1024u * 1024u;
        // Keep each pinned staging buffer <= 1 MiB so PinnedMemoryAllocator stays in
        // sub-MiB / 1 MiB buckets and total pinned staging stays <= 2 MiB (< 4 MiB limit).
        constexpr size_t kMaxPinnedPerBufferBytes = 1024u * 1024u;
        constexpr int kMaxPagedSlots = 8;

        const size_t total_dataset_bytes = static_cast<size_t>(num_images_) * three_bytes;
        const int max_half_rows = static_cast<int>(
            std::max<size_t>(1u, kMaxPinnedPerBufferBytes / std::max<size_t>(1u, three_bytes)));
        if (total_dataset_bytes <= kMaxFullResidentGpuBytes) {
            resident_slots_ = num_images_;
            d2h_rows_ = std::min(resident_slots_, std::min(kMaxPagedSlots, max_half_rows));
            upload_rows_ = std::min(resident_slots_, std::min(kMaxPagedSlots, max_half_rows));
        } else {
            const int paged = std::min(kMaxPagedSlots, std::max(2, max_half_rows * 2));
            resident_slots_ = std::min(num_images_, paged);
            d2h_rows_ = std::min(resident_slots_, max_half_rows);
            upload_rows_ = std::min(resident_slots_, max_half_rows);
        }
        upload_cursor_ = 0;

        // Pack [grid, exp_avg, exp_avg_sq] contiguously per slot so each D2H/H2D/memset is 1 call instead of 3.
        const lfs::core::TensorShape packed_shape{
            static_cast<size_t>(resident_slots_), size_t{3}, static_cast<size_t>(channels_),
            static_cast<size_t>(grid_guidance_), static_cast<size_t>(grid_height_),
            static_cast<size_t>(grid_width_)};
        resident_all_ = lfs::core::Tensor::empty(packed_shape, lfs::core::Device::CUDA);

        staging_h2d_ = lfs::core::Tensor::empty(
            {static_cast<size_t>(upload_rows_ * 3), elems}, lfs::core::Device::CPU,
            lfs::core::DataType::Float32, /*use_pinned=*/true);
        staging_d2h_ = lfs::core::Tensor::empty(
            {static_cast<size_t>(d2h_rows_ * 3), elems}, lfs::core::Device::CPU,
            lfs::core::DataType::Float32, /*use_pinned=*/true);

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

        h2d_dma_.assign(static_cast<size_t>(upload_rows_), H2dDmaState{});
        for (auto& state : h2d_dma_) {
            LFS_CUDA_CHECK(cudaEventCreateWithFlags(&state.done, cudaEventDisableTiming));
        }
        d2h_dma_.assign(static_cast<size_t>(d2h_rows_), D2hDmaState{});
        for (auto& state : d2h_dma_) {
            LFS_CUDA_CHECK(cudaEventCreateWithFlags(&state.done, cudaEventDisableTiming));
        }

        slots_.assign(static_cast<size_t>(resident_slots_), ResidentSlot{});
        slot_clock_ = 0;
        copy_stream_.reset();
    }

    float* BilateralGrid::staging_h2d_slice(const int row, const int component) const {
        return const_cast<lfs::core::Tensor&>(staging_h2d_).ptr<float>() +
               static_cast<size_t>(row * 3 + component) * slice_elements();
    }

    float* BilateralGrid::staging_d2h_slice(const int row, const int component) const {
        return const_cast<lfs::core::Tensor&>(staging_d2h_).ptr<float>() +
               static_cast<size_t>(row * 3 + component) * slice_elements();
    }

    void BilateralGrid::finalize_writeback_memcpy(const int d2h_row) const {
        auto& dma = d2h_dma_[static_cast<size_t>(d2h_row)];
        const int img = dma.pending_image;
        if (img < 0) {
            return;
        }
        auto& self = const_cast<BilateralGrid&>(*this);
        const size_t elems = slice_elements();
        const size_t bytes = elems * sizeof(float);
        const size_t host_offset = static_cast<size_t>(img) * elems;
        std::memcpy(self.grids_.ptr<float>() + host_offset, staging_d2h_slice(d2h_row, 0), bytes);
        std::memcpy(self.exp_avg_.ptr<float>() + host_offset, staging_d2h_slice(d2h_row, 1), bytes);
        std::memcpy(self.exp_avg_sq_.ptr<float>() + host_offset, staging_d2h_slice(d2h_row, 2), bytes);
        grid_materialized_[static_cast<size_t>(img)] = 1;
        moments_materialized_[static_cast<size_t>(img)] = 1;
        dma.pending_image = -1;
    }

    void BilateralGrid::reap_completed_dma() const {
        for (int r = 0; r < d2h_rows_; ++r) {
            auto& dma = d2h_dma_[static_cast<size_t>(r)];
            if (dma.pending_image >= 0) {
                const cudaError_t q = cudaEventQuery(dma.done);
                if (q == cudaSuccess) {
                    finalize_writeback_memcpy(r);
                } else if (q != cudaErrorNotReady) {
                    LFS_CUDA_CHECK(q);
                }
            }
        }
        for (int r = 0; r < upload_rows_; ++r) {
            auto& dma = h2d_dma_[static_cast<size_t>(r)];
            if (dma.pending) {
                const cudaError_t q = cudaEventQuery(dma.done);
                if (q == cudaSuccess) {
                    dma.pending = false;
                } else if (q != cudaErrorNotReady) {
                    LFS_CUDA_CHECK(q);
                }
            }
        }
    }

    void BilateralGrid::commit_pending_writeback(const int d2h_row) const {
        auto& dma = d2h_dma_[static_cast<size_t>(d2h_row)];
        if (dma.pending_image < 0) {
            return;
        }
        LFS_CUDA_CHECK(cudaEventSynchronize(dma.done));
        finalize_writeback_memcpy(d2h_row);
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

    float* BilateralGrid::device_slice(const int slot, const int component) const {
        return const_cast<lfs::core::Tensor&>(resident_all_).ptr<float>() +
               static_cast<size_t>(slot * 3 + component) * slice_elements();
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
            resident_all_.sync_to_stream(stream);
            if (resident_all_.stream() != stream)
                resident_all_.set_stream(stream);
        };

        for (size_t s = 0; s < slots_.size(); ++s) {
            if (slots_[s].image == image_idx) {
                slots_[s].last_use = ++slot_clock_;
                sync_stream_and_resident();
                return static_cast<int>(s);
            }
        }

        // Reap any already-completed async DMAs without stalling before picking a victim/upload row.
        reap_completed_dma();

        // If this image was recently evicted from another slot and its D2H staging copy
        // has not been committed to pageable host memory yet, commit it before reading.
        for (int r = 0; r < d2h_rows_; ++r) {
            if (d2h_dma_[static_cast<size_t>(r)].pending_image == image_idx) {
                commit_pending_writeback(r);
            }
        }

        // Prefer an empty slot, then oldest LRU slot whose D2H buffer is idle (0 sync),
        // falling back to oldest LRU slot overall only if all D2H buffers are in-flight.
        size_t victim = 0;
        bool found_empty = false;
        size_t idle_victim = slots_.size();
        for (size_t s = 0; s < slots_.size(); ++s) {
            if (slots_[s].image < 0) {
                victim = s;
                found_empty = true;
                break;
            }
            if (slots_[s].last_use < slots_[victim].last_use) {
                victim = s;
            }
            const int d2h_row = static_cast<int>(s) % d2h_rows_;
            if (!slots_[s].dirty || d2h_dma_[static_cast<size_t>(d2h_row)].pending_image < 0) {
                if (idle_victim == slots_.size() || slots_[s].last_use < slots_[idle_victim].last_use) {
                    idle_victim = s;
                }
            }
        }
        if (!found_empty && idle_victim < slots_.size()) {
            victim = idle_victim;
        }

        write_back(static_cast<int>(victim));

        sync_stream_and_resident();
        const size_t elements = slice_elements();
        const size_t bytes = elements * sizeof(float);
        const size_t host_offset = static_cast<size_t>(image_idx) * elements;
        const int v = static_cast<int>(victim);
        const bool grid_mat = grid_materialized_[static_cast<size_t>(image_idx)] != 0;
        const bool moments_mat = moments_materialized_[static_cast<size_t>(image_idx)] != 0;

        if (!grid_mat && !moments_mat) {
            // Fast cold-start path (100% of Epoch 1): 1 packed memset (or 1 D2D + 1 memset), 0 pinned staging.
            if (parameterization_ == BilateralGridParameterization::Affine) {
                identity_grid_template_.sync_to_stream(stream);
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    device_slice(v, 0), identity_grid_template_.ptr<float>(),
                    bytes, cudaMemcpyDeviceToDevice, stream));
                LFS_CUDA_CHECK(cudaMemsetAsync(device_slice(v, 1), 0, 2u * bytes, stream));
            } else {
                LFS_CUDA_CHECK(cudaMemsetAsync(device_slice(v, 0), 0, 3u * bytes, stream));
            }
        } else {
            // Pick an idle H2D upload row first to avoid cudaEventSynchronize stalls.
            int upload_row = upload_cursor_;
            for (int k = 0; k < upload_rows_; ++k) {
                const int cand = (upload_cursor_ + k) % upload_rows_;
                if (!h2d_dma_[static_cast<size_t>(cand)].pending) {
                    upload_row = cand;
                    break;
                }
            }
            upload_cursor_ = (upload_row + 1) % upload_rows_;
            auto& h2d = h2d_dma_[static_cast<size_t>(upload_row)];
            if (h2d.pending) {
                LFS_CUDA_CHECK(cudaEventSynchronize(h2d.done));
                h2d.pending = false;
            }

            if (grid_mat && moments_mat) {
                // Fast warm path (100% of Epoch 2+): 1 packed 3*bytes H2D DMA instead of 3 separate DMAs.
                std::memcpy(staging_h2d_slice(upload_row, 0), grids_.ptr<float>() + host_offset, bytes);
                std::memcpy(staging_h2d_slice(upload_row, 1), exp_avg_.ptr<float>() + host_offset, bytes);
                std::memcpy(staging_h2d_slice(upload_row, 2), exp_avg_sq_.ptr<float>() + host_offset, bytes);
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    device_slice(v, 0), staging_h2d_slice(upload_row, 0),
                    3u * bytes, cudaMemcpyHostToDevice, stream));
            } else if (grid_mat) {
                std::memcpy(staging_h2d_slice(upload_row, 0), grids_.ptr<float>() + host_offset, bytes);
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    device_slice(v, 0), staging_h2d_slice(upload_row, 0),
                    bytes, cudaMemcpyHostToDevice, stream));
                LFS_CUDA_CHECK(cudaMemsetAsync(device_slice(v, 1), 0, 2u * bytes, stream));
            } else {
                if (parameterization_ == BilateralGridParameterization::Affine) {
                    identity_grid_template_.sync_to_stream(stream);
                    LFS_CUDA_CHECK(cudaMemcpyAsync(
                        device_slice(v, 0), identity_grid_template_.ptr<float>(),
                        bytes, cudaMemcpyDeviceToDevice, stream));
                } else {
                    LFS_CUDA_CHECK(cudaMemsetAsync(device_slice(v, 0), 0, bytes, stream));
                }
                std::memcpy(staging_h2d_slice(upload_row, 1), exp_avg_.ptr<float>() + host_offset, bytes);
                std::memcpy(staging_h2d_slice(upload_row, 2), exp_avg_sq_.ptr<float>() + host_offset, bytes);
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    device_slice(v, 1), staging_h2d_slice(upload_row, 1),
                    2u * bytes, cudaMemcpyHostToDevice, stream));
            }
            LFS_CUDA_CHECK(cudaEventRecord(h2d.done, stream));
            h2d.pending = true;
        }

        slots_[victim] = {.image = image_idx, .dirty = false, .last_use = ++slot_clock_};
        return v;
    }

    void BilateralGrid::write_back(const int slot) const {
        auto& state = slots_[static_cast<size_t>(slot)];
        if (state.image < 0 || !state.dirty) {
            return;
        }
        const int d2h_row = slot % d2h_rows_;
        commit_pending_writeback(d2h_row);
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
        self.resident_all_.sync_to_stream(stream);
        const size_t three_bytes = 3u * slice_elements() * sizeof(float);
        // Single packed 3*bytes D2H transfer for [grid, exp_avg, exp_avg_sq].
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            staging_d2h_slice(d2h_row, 0), device_slice(slot, 0),
            three_bytes, cudaMemcpyDeviceToHost, stream));
        auto& dma = d2h_dma_[static_cast<size_t>(d2h_row)];
        LFS_CUDA_CHECK(cudaEventRecord(dma.done, stream));
        dma.pending_image = state.image;
        state.dirty = false;
    }

    void BilateralGrid::flush_resident() const {
        for (int s = 0; s < resident_slots_; ++s) {
            write_back(s);
        }
        for (int r = 0; r < d2h_rows_; ++r) {
            commit_pending_writeback(r);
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
        std::fill(slots_.begin(), slots_.end(), ResidentSlot{});
    }

    lfs::core::Tensor& BilateralGrid::grids() {
        const std::lock_guard lock(resident_mutex_);
        drop_resident();
        materialize_all_host_grids();
        grid_materialized_.assign(static_cast<size_t>(num_images_), 1);
        return grids_;
    }

    const lfs::core::Tensor& BilateralGrid::grids() const {
        const std::lock_guard lock(resident_mutex_);
        flush_resident();
        materialize_all_host_grids();
        return grids_;
    }

    lfs::core::Tensor BilateralGrid::channel_mean_of_image(int image_idx) {
        const auto slot = static_cast<size_t>(resident_slot(image_idx));
        return resident_all_.slice(0, slot, slot + 1).squeeze(0).slice(0, 0, 1).squeeze(0).flatten(1).mean(1);
    }

    lfs::core::Tensor BilateralGrid::project_slice(int image_idx) {
        const int slot = resident_slot(image_idx);
        slots_[static_cast<size_t>(slot)].dirty = true;
        auto mean = lfs::core::Tensor::empty({static_cast<size_t>(channels_)}, lfs::core::Device::CUDA);
        kernels::launch_bilateral_grid_project_slice_in_place(
            device_slice(slot, 0), identity_mean_.ptr<float>(), mean.ptr<float>(),
            channels_, grid_guidance_, grid_height_, grid_width_, core::getCurrentCUDAStream());
        return mean;
    }

    void BilateralGrid::project_slice_discard_mean(int image_idx) {
        const int slot = resident_slot(image_idx);
        slots_[static_cast<size_t>(slot)].dirty = true;
        kernels::launch_bilateral_grid_project_slice_in_place(
            device_slice(slot, 0), identity_mean_.ptr<float>(), nullptr,
            channels_, grid_guidance_, grid_height_, grid_width_, core::getCurrentCUDAStream());
    }

    void BilateralGrid::project_image(int image_idx) {
        const std::lock_guard lock(resident_mutex_);
        project_image_locked(image_idx);
    }

    void BilateralGrid::project_image_locked(int image_idx) {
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
        const std::lock_guard lock(resident_mutex_);
        assert(grids_.is_valid());
        assert(grids_.ndim() == 5);
        assert(static_cast<int>(grids_.shape()[0]) == num_images_);
        assert(static_cast<int>(grids_.shape()[1]) == channels_);
        assert(identity_mean_.is_valid());

        if (per_image) {
            for (int i = 0; i < num_images_; ++i) {
                project_image_locked(i);
            }
            flush_resident();
            return;
        }
        rebuild_projection_state();
    }

    float BilateralGrid::max_abs_channel_mean_deviation() const {
        const std::lock_guard lock(resident_mutex_);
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
        const std::lock_guard lock(resident_mutex_);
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
        const std::lock_guard lock(resident_mutex_);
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
        if (this == &loaded)
            return;
        const std::scoped_lock lock(resident_mutex_, loaded.resident_mutex_);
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
        std::swap(resident_all_, loaded.resident_all_);
        std::swap(resident_slots_, loaded.resident_slots_);
        std::swap(d2h_rows_, loaded.d2h_rows_);
        std::swap(upload_rows_, loaded.upload_rows_);
        std::swap(upload_cursor_, loaded.upload_cursor_);
        std::swap(slots_, loaded.slots_);
        std::swap(d2h_dma_, loaded.d2h_dma_);
        std::swap(h2d_dma_, loaded.h2d_dma_);
        std::swap(slot_clock_, loaded.slot_clock_);
        std::swap(copy_stream_, loaded.copy_stream_);
        std::swap(slice_grad_, loaded.slice_grad_);
        interp_slice_dev_ = {};
        std::swap(tv_temp_buffer_, loaded.tv_temp_buffer_);
        std::swap(tv_loss_scalar_, loaded.tv_loss_scalar_);
        std::swap(identity_mean_, loaded.identity_mean_);
        std::swap(shared_offset_, loaded.shared_offset_);
        std::swap(channel_sum_, loaded.channel_sum_);
        const double preserved_lr_scale = config_.lr_scale;
        std::swap(config_, loaded.config_);
        if (config_.lr_scale == 1.0 && preserved_lr_scale != 1.0) {
            config_.lr_scale = preserved_lr_scale;
        }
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
