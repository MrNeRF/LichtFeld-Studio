/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "bilateral_grid.hpp"
#include "appearance_gate.hpp"
#include "config_serialization.hpp"
#include "core/assert.hpp"
#include "core/logger.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_execution.hpp"
#include "core/tensor_serialization.hpp"
#include "lfs/training/ops/extensions.hpp"
#include "lfs/training/ops/registry.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace lfs::training {

    namespace ops = lfs::gpu_ops;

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
                throw std::length_error("BilateralGrid allocation exceeds the GPU kernel index budget");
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
            if (tensor.device() != lfs::core::Device::GPU || !dtype_ok)
                throw std::invalid_argument(std::string(operation) +
                                            (allow_fp16 ? ": image tensor must be GPU Float32 or Float16"
                                                        : ": image tensor must be GPU Float32"));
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

        [[nodiscard]] const ops::BilateralOps& family_ops() {
            return *training_ops(lfs::core::default_gpu_backend()).bilateral;
        }

        [[nodiscard]] const ops::AppearanceOps* appearance_ops() {
            return training_op_extensions(lfs::core::default_gpu_backend()).appearance;
        }

        // Grid coordinates other than the pixel's place come from wide photographs that train as several views.
        void require_image_coordinates(const bool other_coordinates) {
            if (other_coordinates)
                throw std::runtime_error("The bilateral grid cannot span the views of a wide-lens photograph on this device. "
                                         "Turn it off or train on undistorted images.");
        }

        void ppisp_forward(const ops::AppearanceFrame& frame, const lfs::core::Tensor& rgb, lfs::core::Tensor& output) {
            training_ops(lfs::core::default_gpu_backend())
                .ppisp->forward({frame.exposure, frame.vignetting, frame.color, frame.crf}, rgb, output,
                                {.y_offset = 0,
                                 .full_height = static_cast<int>(rgb.shape()[1]),
                                 .cameras = frame.cameras,
                                 .frames = frame.frames,
                                 .camera_index = frame.camera_index,
                                 .frame_index = frame.frame_index,
                                 .x_offset = 0,
                                 .full_width = static_cast<int>(rgb.shape()[2])});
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
        if (const auto reason = unavailable_training_family(lfs::core::default_gpu_backend(), Family::Bilateral)) {
            throw std::runtime_error(*reason);
        }

        const size_t grid_elements = validated_grid_elements(
            num_images, grid_W, grid_H, grid_L, channels_, total_iterations, config);

        const size_t n = static_cast<size_t>(num_images);
        const size_t c = static_cast<size_t>(channels_);
        const size_t guidance = static_cast<size_t>(grid_L);
        const size_t height = static_cast<size_t>(grid_H);
        const size_t width = static_cast<size_t>(grid_W);
        // Demand-paged zero-initialized pageable host storage (calloc-backed):
        // untouched slots consume zero physical RAM and never pin gigabytes of host memory.
        grids_ = lfs::core::Tensor::empty_pageable_host({n, c, guidance, height, width});
        exp_avg_ = lfs::core::Tensor::empty_pageable_host(grids_.shape());
        exp_avg_sq_ = lfs::core::Tensor::empty_pageable_host(grids_.shape());
        grid_materialized_.assign(n, 0);
        moments_materialized_.assign(n, 0);
        allocate_resident_slots();
        slice_grad_ = lfs::core::Tensor::zeros(
            {c, guidance, height, width}, lfs::core::Device::GPU);

        const size_t spatial = guidance * height * width;
        const size_t temp_size = std::max(size_t(2048), (spatial + 255) / 256);
        tv_temp_buffer_ = lfs::core::Tensor::empty({temp_size}, lfs::core::Device::GPU);
        tv_loss_scalar_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);

        last_step_.assign(n, 0);

        rebuild_identity_mean();
        // Every cell starts at the identity, so the dataset mean is the identity itself.
        set_projection_state(identity_mean_);

        LOG_DEBUG("BilateralGrid: {}x{}x{} for {} images, C={}, lr={:.2e}",
                  grid_W, grid_H, grid_L, num_images, channels_, config.lr);
    }

    BilateralGrid::~BilateralGrid() {
        wait_for_transfers();
    }

    BilateralGrid::BilateralGrid(BilateralGrid&&) noexcept = default;

    BilateralGrid& BilateralGrid::operator=(BilateralGrid&& other) noexcept {
        if (this != &other) {
            wait_for_transfers();
            swap_state(other);
        }
        return *this;
    }

    lfs::gpu_ops::GridSliceParams BilateralGrid::slice_params(const bool chw) const {
        return {.layout = chw ? ops::Layout::CHW : ops::Layout::HWC,
                .transform = parameterization_ == BilateralGridParameterization::ExposureChroma
                                 ? ops::GridTransform::ExposureChroma
                                 : ops::GridTransform::Affine};
    }

    lfs::core::Tensor BilateralGrid::device_grid(const int slot, const int component) const {
        const auto s = static_cast<size_t>(slot);
        const auto c = static_cast<size_t>(component);
        return resident_all_.slice(0, s, s + 1).squeeze(0).slice(0, c, c + 1);
    }

    lfs::core::Tensor BilateralGrid::apply(const lfs::core::Tensor& rgb, int image_idx,
                                           const ops::AppearanceCoordinates& coords,
                                           const lfs::core::DataType output_dtype, const bool clamp_01) {
        if (image_idx < 0 || image_idx >= num_images_)
            throw std::out_of_range("BilateralGrid::apply: image_idx out of range");
        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::apply", /*allow_fp16=*/true);
        if (output_dtype != lfs::core::DataType::Float32 && output_dtype != lfs::core::DataType::Float16)
            throw std::invalid_argument("BilateralGrid::apply: output dtype must be Float32 or Float16");

        const auto rgb_cont = rgb.contiguous();
        const auto* const extended = appearance_ops();
        auto output = lfs::core::Tensor::empty(rgb.shape(), lfs::core::Device::GPU,
                                               extended ? output_dtype : lfs::core::DataType::Float32);

        const auto grid = device_grid(resident_slot(image_idx), 0);
        assert(static_cast<int>(grids_.shape()[1]) == channels_);
        if (extended) {
            extended->grid_forward(grid, rgb_cont, shared_offset_, output, slice_params(layout.chw), coords, clamp_01);
            return output;
        }
        require_image_coordinates(coords.uv.is_valid());
        family_ops().slice_forward(grid, rgb_cont, shared_offset_, output, slice_params(layout.chw));
        if (clamp_01)
            output.clamp_(0.0f, 1.0f);
        return output;
    }

    void BilateralGrid::apply_after_ppisp(const lfs::core::Tensor& raw_rgb, lfs::core::Tensor& output,
                                          const ops::AppearanceFrame& ppisp, int image_idx,
                                          const ops::AppearanceCoordinates& coords, const bool clamp_01) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::apply_after_ppisp: image_idx out of range");
        }
        const ImageLayout layout = validate_image_tensor(raw_rgb, "BilateralGrid::apply_after_ppisp", /*allow_fp16=*/true);
        const ImageLayout out_layout = validate_image_tensor(output, "BilateralGrid::apply_after_ppisp", /*allow_fp16=*/true);
        if (!layout.chw || !out_layout.chw || raw_rgb.shape() != output.shape()) {
            throw std::invalid_argument("BilateralGrid::apply_after_ppisp: expects matching CHW raw_rgb and output shapes");
        }

        const auto rgb_cont = raw_rgb.contiguous();
        const auto grid = device_grid(resident_slot(image_idx), 0);
        const auto params = slice_params(/*chw=*/true);
        if (const auto* const extended = appearance_ops()) {
            (void)output.data_ptr();
            LFS_ASSERT_MSG(output.is_contiguous(), "BilateralGrid::apply_after_ppisp: output tensor must be contiguous");
            LFS_ASSERT_MSG(!(rgb_cont.data_ptr() == output.data_ptr() && rgb_cont.dtype() != output.dtype()),
                           "BilateralGrid::apply_after_ppisp: mixed-width in-place aliasing is unsupported");
            extended->fused_forward(ppisp, grid, rgb_cont, shared_offset_, output, params.transform, coords, clamp_01);
            return;
        }
        require_image_coordinates(coords.uv.is_valid());
        auto middle = lfs::core::Tensor::empty(rgb_cont.shape(), lfs::core::Device::GPU);
        ppisp_forward(ppisp, rgb_cont, middle);
        if (output.dtype() != lfs::core::DataType::Float32 || !output.is_contiguous())
            output = lfs::core::Tensor::empty(rgb_cont.shape(), lfs::core::Device::GPU);
        family_ops().slice_forward(grid, middle, shared_offset_, output, params);
        if (clamp_01)
            output.clamp_(0.0f, 1.0f);
    }

    lfs::core::Tensor BilateralGrid::backward(const lfs::core::Tensor& rgb,
                                              const lfs::core::Tensor& grad_output,
                                              int image_idx, const ops::AppearanceCoordinates& coords) {
        validate_image_tensor(rgb, "BilateralGrid::backward", /*allow_fp16=*/true);
        auto grad_rgb = lfs::core::Tensor::empty(rgb.shape(), lfs::core::Device::GPU);
        backward_into(rgb, grad_output, grad_rgb, image_idx, coords);
        return grad_rgb;
    }

    void BilateralGrid::backward_in_place(const lfs::core::Tensor& rgb, lfs::core::Tensor& grad, int image_idx,
                                          const ops::AppearanceCoordinates& coords, const ops::AppearanceGate& gate,
                                          const lfs::core::Tensor& add_grad) {
        if (!grad.is_valid())
            throw std::invalid_argument("BilateralGrid::backward_in_place: grad tensor is invalid");
        if (!appearance_ops() && !family_ops().in_place) {
            auto grad_rgb = lfs::core::Tensor::empty(grad.shape(), lfs::core::Device::GPU);
            backward_into(rgb, grad, grad_rgb, image_idx, coords, gate, add_grad);
            grad = std::move(grad_rgb);
            return;
        }
        (void)grad.data_ptr();
        LFS_ASSERT_MSG(grad.is_contiguous(), "BilateralGrid::backward_in_place requires contiguous storage");
        backward_into(rgb, grad, grad, image_idx, coords, gate, add_grad);
    }

    void BilateralGrid::backward_after_ppisp_in_place(const lfs::core::Tensor& raw_rgb, lfs::core::Tensor& grad,
                                                      const ops::AppearanceFrame& ppisp, int image_idx,
                                                      const ops::AppearanceCoordinates& coords,
                                                      const ops::AppearanceGate& gate) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::backward_after_ppisp_in_place: image_idx out of range");
        }
        const ImageLayout layout = validate_image_tensor(raw_rgb, "BilateralGrid::backward_after_ppisp_in_place", /*allow_fp16=*/true);
        const ImageLayout grad_layout = validate_image_tensor(grad, "BilateralGrid::backward_after_ppisp_in_place");
        if (!layout.chw || !grad_layout.chw || raw_rgb.shape() != grad.shape()) {
            throw std::invalid_argument("BilateralGrid::backward_after_ppisp_in_place: expects matching CHW raw_rgb and grad shapes");
        }
        LFS_ASSERT_MSG(ops::appearance_gate_valid(gate, layout.width, layout.height),
                       "BilateralGrid appearance gate is incomplete");

        const auto rgb_cont = raw_rgb.contiguous();
        const auto* const extended = appearance_ops();
        if (!extended) {
            auto middle = lfs::core::Tensor::empty(rgb_cont.shape(), lfs::core::Device::GPU);
            ppisp_forward(ppisp, rgb_cont, middle);
            backward_in_place(middle, grad, image_idx, coords, gate);
            return;
        }
        (void)grad.data_ptr();
        LFS_ASSERT_MSG(grad.is_contiguous(), "BilateralGrid::backward_after_ppisp_in_place requires contiguous grad");

        const auto grid = device_grid(resident_slot(image_idx), 0);
        slice_grad_.zero_();
        extended->fused_backward(ppisp, grid, rgb_cont, grad, shared_offset_, slice_grad_, grad,
                                 slice_params(/*chw=*/true).transform, coords, gate);
    }

    void BilateralGrid::backward_into(const lfs::core::Tensor& rgb,
                                      const lfs::core::Tensor& grad_output,
                                      lfs::core::Tensor& grad_rgb,
                                      int image_idx, const ops::AppearanceCoordinates& coords,
                                      const ops::AppearanceGate& gate,
                                      const lfs::core::Tensor& add_grad) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::backward: image_idx out of range");
        }

        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::backward", /*allow_fp16=*/true);
        const ImageLayout grad_layout = validate_image_tensor(grad_output, "BilateralGrid::backward");
        const ImageLayout out_layout = validate_image_tensor(grad_rgb, "BilateralGrid::backward");
        if (rgb.shape() != grad_output.shape() || layout.chw != grad_layout.chw ||
            rgb.shape() != grad_rgb.shape() || layout.chw != out_layout.chw)
            throw std::invalid_argument("BilateralGrid::backward: rgb, grad_output, and grad_rgb shapes must match");
        LFS_ASSERT_MSG(ops::appearance_gate_valid(gate, layout.width, layout.height),
                       "BilateralGrid appearance gate is incomplete");

        const auto rgb_cont = rgb.contiguous();
        const auto grad_out_cont = grad_output.contiguous();
        (void)grad_rgb.data_ptr();
        LFS_ASSERT_MSG(grad_rgb.is_contiguous(), "BilateralGrid::backward: grad_rgb must be contiguous");

        lfs::core::Tensor add_grad_cont;
        if (add_grad.is_valid()) {
            const ImageLayout add_layout = validate_image_tensor(add_grad, "BilateralGrid::backward(add_grad)");
            if (add_grad.shape() != rgb.shape() || add_layout.chw != layout.chw)
                throw std::invalid_argument("BilateralGrid::backward: add_grad shape must match rgb");
            add_grad_cont = add_grad.contiguous();
        }

        const auto grid = device_grid(resident_slot(image_idx), 0);
        const auto params = slice_params(layout.chw);
        assert(static_cast<int>(grids_.shape()[1]) == channels_);
        slice_grad_.zero_();
        if (const auto* const extended = appearance_ops()) {
            extended->grid_backward(grid, rgb_cont, grad_out_cont, shared_offset_, slice_grad_, grad_rgb, params, coords,
                                    gate, add_grad_cont);
            return;
        }
        require_image_coordinates(coords.uv.is_valid());
        if (gate.seal.is_valid()) {
            // The grid sees the gated gradient, the splats the whole one.
            auto unused_image = lfs::core::Tensor::empty(rgb.shape(), lfs::core::Device::GPU);
            family_ops().slice_backward(grid, rgb_cont, gated_gradient(grad_out_cont, gate), shared_offset_, slice_grad_,
                                        unused_image, params);
            auto unused_grid = lfs::core::Tensor::zeros_like(slice_grad_);
            family_ops().slice_backward(grid, rgb_cont, grad_out_cont, shared_offset_, unused_grid, grad_rgb, params);
        } else {
            family_ops().slice_backward(grid, rgb_cont, grad_out_cont, shared_offset_, slice_grad_, grad_rgb, params);
        }
        if (add_grad_cont.is_valid())
            grad_rgb.add_(add_grad_cont);
    }

    lfs::core::Tensor BilateralGrid::tv_loss_gpu() {
        assert(static_cast<int>(grids_.shape()[1]) == channels_);
        auto total = lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);
        for (int i = 0; i < num_images_; ++i) {
            total = total.add(tv_loss_gpu(i));
        }
        return total;
    }

    lfs::core::Tensor BilateralGrid::tv_loss_gpu(int image_idx, int normalization, bool periodic) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::tv_loss_gpu: image_idx out of range");
        }
        const auto grid = device_grid(resident_slot(image_idx), 0);
        const int norm = normalization > 0 ? normalization : num_images_;
        // The kernels assign the scalar.
        if (const auto* const extended = appearance_ops()) {
            extended->grid_tv_forward(grid, tv_loss_scalar_, tv_temp_buffer_, norm, periodic);
        } else {
            require_image_coordinates(periodic);
            family_ops().tv_forward(grid, tv_loss_scalar_, tv_temp_buffer_, norm);
        }
        return tv_loss_scalar_;
    }

    void BilateralGrid::tv_backward(float tv_weight) {
        for (int i = 0; i < num_images_; ++i) {
            slice_grad_.zero_();
            tv_backward(tv_weight, i);
        }
    }

    void BilateralGrid::tv_backward(float tv_weight, int image_idx, int normalization, bool periodic) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::tv_backward: image_idx out of range");
        }
        const auto grid = device_grid(resident_slot(image_idx), 0);
        const int norm = normalization > 0 ? normalization : num_images_;
        if (const auto* const extended = appearance_ops()) {
            extended->grid_tv_backward(grid, slice_grad_, tv_weight, norm, periodic);
        } else {
            require_image_coordinates(periodic);
            family_ops().tv_backward(grid, slice_grad_, tv_weight, norm);
        }
    }

    void BilateralGrid::optimizer_step() {
        for (int i = 0; i < num_images_; ++i) {
            optimizer_step(i, /*zero_grad_after=*/false);
        }
        flush_resident();
    }

    void BilateralGrid::optimizer_step(int image_idx, const bool zero_grad_after) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::optimizer_step: image_idx out of range");
        }
        const int slot = resident_slot(image_idx);
        slots_[static_cast<size_t>(slot)].dirty = true;
        auto grid = device_grid(slot, 0);
        auto exp_avg = device_grid(slot, 1);
        auto exp_avg_sq = device_grid(slot, 2);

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
        const ops::AdamUpdateParams update{eff_lr, static_cast<float>(config_.beta1), static_cast<float>(config_.beta2),
                                           bc1_rcp, bc2_sqrt_rcp, static_cast<float>(config_.eps)};
        if (const auto* const extended = appearance_ops()) {
            extended->grid_adam(grid, exp_avg, exp_avg_sq, slice_grad_, update, scale_avg, scale_avg_sq, zero_grad_after);
        } else {
            if (K > 1)
                family_ops().scale_moments(exp_avg, exp_avg_sq, scale_avg, scale_avg_sq);
            family_ops().adam(grid, exp_avg, exp_avg_sq, slice_grad_, update);
            if (zero_grad_after)
                slice_grad_.zero_();
        }
        last_step_[static_cast<size_t>(image_idx)] = step_;
    }

    void BilateralGrid::step_image(int image_idx, float tv_weight, int normalization, bool periodic) {
        lfs::core::push_gpu_range("bilateral_grid_tv_backward");
        tv_backward(tv_weight, image_idx, normalization, periodic);
        lfs::core::pop_gpu_range();

        const bool per_image_mean = parameterization_ == BilateralGridParameterization::ExposureChroma;
        lfs::core::Tensor mean_old;
        if (!per_image_mean)
            mean_old = channel_mean_of_image(image_idx);

        lfs::core::push_gpu_range("bilateral_grid_adam");
        optimizer_step(image_idx, /*zero_grad_after=*/true);
        lfs::core::pop_gpu_range();

        lfs::core::push_gpu_range("bilateral_grid_project_mean");
        if (per_image_mean) {
            // The slice mean was the identity before Adam and is again now, so the
            // dataset sum and the shared offset stay as they are.
            (void)project_slice(image_idx, /*need_mean=*/false);
        } else {
            const auto mean_new = channel_mean_of_image(image_idx);
            const float spatial = static_cast<float>(
                grid_guidance_ * grid_height_ * grid_width_);
            const float inv_n_spatial = 1.0f / (static_cast<float>(num_images_) * spatial);
            family_ops().update_offset(channel_sum_, shared_offset_, identity_mean_, mean_old, mean_new, spatial,
                                       inv_n_spatial);
        }
        lfs::core::pop_gpu_range();

        scheduler_step();
    }

    void BilateralGrid::zero_grad() {
        slice_grad_.zero_();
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
            lfs::core::Device::GPU);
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
            means, {static_cast<size_t>(channels_)}, lfs::core::Device::GPU));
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

    void BilateralGrid::wait_for_transfers() noexcept {
        // The staging buffers must outlive the copies that use them.
        try {
            for (auto& transfer : h2d_dma_) {
                if (std::exchange(transfer.pending, false))
                    transfer.done.wait();
            }
            for (auto& transfer : d2h_dma_) {
                if (std::exchange(transfer.pending_image, -1) >= 0)
                    transfer.done.wait();
                transfer.readback = {};
            }
        } catch (const std::exception& error) {
            LOG_WARN("Bilateral grid transfer did not finish cleanly: {}", error.what());
        }
    }

    void BilateralGrid::allocate_resident_slots() {
        wait_for_transfers();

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
        resident_all_ = lfs::core::Tensor::empty(packed_shape, lfs::core::Device::GPU);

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
                lfs::core::Device::GPU);
        } else {
            identity_grid_template_ = {};
        }

        const auto backend = lfs::core::gpu_backend_of(resident_all_).value();
        h2d_dma_.clear();
        d2h_dma_.clear();
        for (int row = 0; row < upload_rows_; ++row)
            h2d_dma_.emplace_back(lfs::core::TensorFence(backend));
        for (int row = 0; row < d2h_rows_; ++row)
            d2h_dma_.emplace_back(lfs::core::TensorFence(backend));

        slots_.assign(static_cast<size_t>(resident_slots_), ResidentSlot{});
        slot_clock_ = 0;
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
        if (dma.readback.pending())
            dma.readback.wait(std::as_writable_bytes(std::span(staging_d2h_slice(d2h_row, 0), 3u * elems)));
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
            if (dma.pending_image >= 0 && dma.done.ready()) {
                finalize_writeback_memcpy(r);
            }
        }
        for (int r = 0; r < upload_rows_; ++r) {
            auto& dma = h2d_dma_[static_cast<size_t>(r)];
            if (dma.pending && dma.done.ready()) {
                dma.pending = false;
            }
        }
    }

    void BilateralGrid::commit_pending_writeback(const int d2h_row) const {
        auto& dma = d2h_dma_[static_cast<size_t>(d2h_row)];
        if (dma.pending_image < 0) {
            return;
        }
        dma.done.wait();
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

    int BilateralGrid::resident_slot(const int image_idx) {
        assert(image_idx >= 0 && image_idx < num_images_);
        for (size_t s = 0; s < slots_.size(); ++s) {
            if (slots_[s].image == image_idx) {
                slots_[s].last_use = ++slot_clock_;
                use_resident_on_current_queue();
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

        use_resident_on_current_queue();
        const size_t elements = slice_elements();
        const size_t bytes = elements * sizeof(float);
        const size_t host_offset = static_cast<size_t>(image_idx) * elements;
        const int v = static_cast<int>(victim);
        const bool grid_mat = grid_materialized_[static_cast<size_t>(image_idx)] != 0;
        const bool moments_mat = moments_materialized_[static_cast<size_t>(image_idx)] != 0;

        auto resident = resident_all_.slice(0, victim, victim + 1).squeeze(0); // [grid, exp_avg, exp_avg_sq]
        if (!grid_mat && !moments_mat) {
            // Fast cold-start path (100% of Epoch 1): one or two device-side fills, no pinned staging.
            if (parameterization_ == BilateralGridParameterization::Affine) {
                device_grid(v, 0).squeeze(0).copy_(identity_grid_template_);
                resident.slice(0, 1, 3).zero_();
            } else {
                resident.zero_();
            }
        } else {
            // Pick an idle H2D upload row first so that no upload waits for another.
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
                h2d.done.wait();
                h2d.pending = false;
            }

            const size_t staging_offset = static_cast<size_t>(upload_row) * 3u * elements;
            const size_t device_offset = victim * 3u * elements;
            const auto upload = [&](const size_t first, const size_t count) {
                const std::array hosts{&grids_, &exp_avg_, &exp_avg_sq_};
                for (size_t component = first; component < first + count; ++component) {
                    std::memcpy(staging_h2d_slice(upload_row, static_cast<int>(component)),
                                hosts[component]->ptr<float>() + host_offset, bytes);
                }
                family_ops().upload_slice(staging_h2d_, resident_all_, staging_offset + first * elements,
                                          device_offset + first * elements, count * elements);
            };
            if (grid_mat && moments_mat) {
                // Fast warm path (100% of Epoch 2+): 1 packed upload instead of 3 separate ones.
                upload(0, 3);
            } else if (grid_mat) {
                upload(0, 1);
                resident.slice(0, 1, 3).zero_();
            } else {
                if (parameterization_ == BilateralGridParameterization::Affine)
                    device_grid(v, 0).squeeze(0).copy_(identity_grid_template_);
                else
                    device_grid(v, 0).zero_();
                upload(1, 2);
            }
            h2d.done.record(lfs::core::TensorExecutionTarget::current());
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
        use_resident_on_current_queue();
        auto& self = const_cast<BilateralGrid&>(*this);
        // Single packed transfer for [grid, exp_avg, exp_avg_sq].
        const size_t packed = 3u * slice_elements();
        auto& dma = d2h_dma_[static_cast<size_t>(d2h_row)];
        if (family_ops().async_download)
            family_ops().download_slice(self.staging_d2h_, self.resident_all_, static_cast<size_t>(d2h_row) * packed,
                                        static_cast<size_t>(slot) * packed, packed);
        else
            dma.readback.enqueue_range(resident_all_, static_cast<size_t>(slot) * packed * sizeof(float),
                                       packed * sizeof(float), lfs::core::TensorExecutionTarget::current());
        dma.done.record(lfs::core::TensorExecutionTarget::current());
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
    }

    void BilateralGrid::use_resident_on_current_queue() const {
        const auto queue = lfs::core::TensorExecutionTarget::current();
        auto& self = const_cast<BilateralGrid&>(*this);
        self.resident_all_.sync_to_stream(queue);
        self.resident_all_.set_stream(queue);
    }

    void BilateralGrid::drop_resident() {
        flush_resident();
        std::fill(slots_.begin(), slots_.end(), ResidentSlot{});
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
        return device_grid(resident_slot(image_idx), 0).squeeze(0).flatten(1).mean(1);
    }

    lfs::core::Tensor BilateralGrid::project_slice(int image_idx, const bool need_mean) {
        const int slot = resident_slot(image_idx);
        slots_[static_cast<size_t>(slot)].dirty = true;
        auto grid = device_grid(slot, 0);
        if (const auto* const extended = appearance_ops()) {
            auto mean = need_mean ? lfs::core::Tensor::empty({static_cast<size_t>(channels_)}, lfs::core::Device::GPU)
                                  : lfs::core::Tensor{};
            extended->grid_project(grid, identity_mean_, mean);
            return mean;
        }
        const auto mean = channel_mean_of_image(image_idx);
        family_ops().project_mean(grid, mean, identity_mean_, 1);
        return mean;
    }

    void BilateralGrid::project_image(int image_idx) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::project_image: image_idx out of range");
        }
        const auto mean = project_slice(image_idx, /*need_mean=*/true);
        const float spatial = static_cast<float>(grid_guidance_ * grid_height_ * grid_width_);
        const float inv_n_spatial = 1.0f / (static_cast<float>(num_images_) * spatial);
        family_ops().update_offset(channel_sum_, shared_offset_, identity_mean_, mean, identity_mean_, spatial,
                                   inv_n_spatial);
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
            throw std::runtime_error("Invalid BilateralGrid checkpoint: grid exceeds GPU kernel index budget");
        }

        lfs::core::Tensor grids, exp_avg, exp_avg_sq;
        lfs::core::TensorArchiveReader archive(is);
        for (auto* const tensor : {&grids, &exp_avg, &exp_avg_sq})
            archive.read_host_tensor(*tensor, /*pin_memory=*/false);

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

        // read_host_tensor already produces contiguous unpinned CPU tensors;
        // do not call .cpu() because Tensor::cpu() clones into pinned memory.
        assert(grids.device() == lfs::core::Device::CPU);
        assert(exp_avg.device() == lfs::core::Device::CPU);
        assert(exp_avg_sq.device() == lfs::core::Device::CPU);

        const size_t spatial = static_cast<size_t>(grid_guidance) * static_cast<size_t>(grid_height) *
                               static_cast<size_t>(grid_width);
        const size_t temp_size = std::max(size_t(2048), (spatial + 255) / 256);
        auto tv_temp_buffer = lfs::core::Tensor::empty({temp_size}, lfs::core::Device::GPU);
        auto tv_loss_scalar = lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);
        auto slice_grad = lfs::core::Tensor::zeros(
            {static_cast<size_t>(channels), static_cast<size_t>(grid_guidance),
             static_cast<size_t>(grid_height), static_cast<size_t>(grid_width)},
            lfs::core::Device::GPU);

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
        swap_state(loaded);
    }

    void BilateralGrid::swap_state(BilateralGrid& loaded) noexcept {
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
