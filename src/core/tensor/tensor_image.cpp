/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/tensor_image.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/device/lens_sampling.hpp"
#include "core/shared_image_ops.hpp"
#include "core/tensor_execution.hpp"
#include "internal/image_resample.hpp"
#include "internal/tensor_impl.hpp"
#include "internal/undistort_resample.hpp"
#include <climits>
#include <format>
#include <limits>
#include <stdexcept>

namespace lfs::core::internal {
    Tensor undistort_image_region_tensor(
        const Tensor& input, const UndistortParams& params,
        const int destination_x, const int destination_y, const int width, const int height) {
        if (!input.is_valid() || input.ndim() != 3 || input.size(0) < 1 || input.size(0) > 4 ||
            (input.dtype() != DataType::UInt8 && input.dtype() != DataType::Float32) ||
            params.src_width <= 0 || params.src_height <= 0 ||
            input.size(1) != size_t(params.src_height) || input.size(2) != size_t(params.src_width)) {
            throw std::invalid_argument("undistort_image requires a CHW UInt8 or Float32 tensor matching its parameters");
        }
        if (params.dst_width <= 0 || params.dst_height <= 0 ||
            destination_x < 0 || destination_y < 0 || width <= 0 || height <= 0 ||
            int64_t(destination_x) + width > params.dst_width ||
            int64_t(destination_y) + height > params.dst_height) {
            throw std::invalid_argument("undistort_image destination region is outside the full output");
        }
        detail::validate_undistort_lens(params);
        // Match the full-image fast path: a crop of an identity warp must not
        // enter the area filter and blur pixels that the full call copies exactly.
        if (warp_math::is_identity_resample(params)) {
            auto crop = input.slice(1, destination_y, destination_y + height)
                            .slice(2, destination_x, destination_x + width)
                            .contiguous();
            return crop.dtype() == DataType::UInt8 ? crop.to(DataType::Float32).div(255.0f) : crop.clone();
        }
        auto region = params;
        region.dst_cx -= destination_x;
        region.dst_cy -= destination_y;
        region.dst_width = width;
        region.dst_height = height;
        return warp_image_tensor(input, region, 0, false, nullptr);
    }

    Tensor undistort_image_tensor(const Tensor& input, const UndistortParams& p, const bool mask) {
        LFS_ASSERT_MSG(input.is_valid() && input.dtype() == DataType::Float32 &&
                           input.ndim() == (mask ? 2u : 3u) && p.src_width > 0 && p.src_height > 0 &&
                           p.dst_width > 0 && p.dst_height > 0 &&
                           input.size(input.ndim() - 1) == size_t(p.src_width) && input.size(input.ndim() - 2) == size_t(p.src_height),
                       "Undistortion requires float CHW images or HW masks matching the camera");
        LFS_ASSERT_MSG(size_t(p.src_width) * p.src_height <= INT32_MAX && size_t(p.dst_width) * p.dst_height <= INT32_MAX,
                       "Undistortion pixel count exceeds int32");
        return mask ? undistort_mask_area(input, p, input.stream())
                    : undistort_image(input, p, input.stream());
    }

    Tensor warp_image_tensor(const Tensor& input, const UndistortParams& p, int mode, bool inverse, Tensor* validity) {
        const auto source = input.contiguous();
        const bool rgb8 = source.dtype() == DataType::UInt8;
        LFS_ASSERT_MSG(!rgb8 || (!inverse && mode == 0 && source.ndim() == 3),
                       std::format(
                           "UInt8 image warps require forward RGB undistortion "
                           "(mode={}, inverse={}, ndim={})",
                           mode, inverse, source.ndim()));
        if (!inverse && mode == 0 && warp_math::is_identity_resample(p))
            return rgb8 ? source.to(DataType::Float32).div(255.0f) : source.clone();
        if (input.device() == Device::GPU) {
            pin_operands({&source});
            const auto stream = prepare_inputs_for_stream({&source}, source.stream());
            return backend_ops_for(source).image_warp(source, p, mode, inverse, validity, ExecContext{stream});
        }
        // The lens inverse runs only on the GPU; CPU images round-trip through it.
        if (mode == 4)
            return inverse_distortion_sample_map(p, nullptr).cpu();
        if (inverse) {
            const auto gpu = source.to(Device::GPU);
            Tensor gpu_validity;
            const auto result = mode == 0   ? distort_image_to_source(gpu, p, gpu_validity, nullptr)
                                : mode == 1 ? distort_mask_to_source_area(gpu, p, nullptr)
                                : mode == 2 ? distort_depth_to_source_area(gpu, p, nullptr)
                                            : distort_normal_to_source_area(gpu, p, nullptr);
            if (validity)
                *validity = gpu_validity.cpu();
            return result.cpu();
        }
        const bool scalar = input.ndim() == 2;
        const int channels = scalar ? 1 : int(input.size(0));
        auto output = Tensor::zeros(scalar ? TensorShape{size_t(p.dst_height), size_t(p.dst_width)} : TensorShape{size_t(channels), size_t(p.dst_height), size_t(p.dst_width)}, Device::CPU);
        for (int y = 0; y < p.dst_height; ++y) {
            for (int x = 0; x < p.dst_width; ++x) {
                if (mode == 0) {
                    if (rgb8)
                        lens::undistort_image_pixel<true>(source.ptr<uint8_t>(), output.ptr<float>(), channels, x, y, p);
                    else
                        lens::undistort_image_pixel<true>(source.ptr<float>(), output.ptr<float>(), channels, x, y, p);
                } else {
                    const auto filter = static_cast<lens::AreaFilterMode>(mode - 1);
                    lens::undistort_area_pixel(source.ptr<float>(), output.ptr<float>(), channels, filter, x, y, p);
                }
            }
        }
        return output;
    }

    // A sample of the continuous warp over one class's coverage is that class's share of the sample's labelled
    // taps, so the largest of the three warped coverages is the class that covers the most of the pixel.
    Tensor GpuBackendOps::image_warp_three_class(const Tensor& mask, const UndistortParams& params, ExecContext context) {
        const GpuBackendScope scope(*gpu_backend_of(mask));
        const auto labelled = mask.isfinite();
        const auto coverage = [&](const Tensor& in_class) {
            // Unlabelled texels stay nonfinite, which leaves them out of the warp's weights.
            const auto values = in_class.to(DataType::Float32).masked_fill(labelled.logical_not(), std::numeric_limits<float>::quiet_NaN());
            return image_warp(values, params, 1, false, nullptr, context);
        };
        const auto ignored = coverage(mask.lt(kMaskIgnoreSegmentThreshold));
        const auto kept = coverage(mask.gt(kMaskSegmentKeepThreshold));
        const auto segmented = coverage(mask.ge(kMaskIgnoreSegmentThreshold).logical_and(mask.le(kMaskSegmentKeepThreshold)));
        // Coverages are float means of at most 64 x 64 samples; closer ones are the ties of dominant_three_class.
        constexpr float tie = 1.0e-5f;
        const auto top = ignored.maximum(kept).maximum(segmented);
        const auto keeps = top.sub(kept).le(tie);
        return Tensor::full(top.shape(), kMaskSegmentCanonical, Device::GPU, DataType::Float32)
            .masked_fill(keeps, kMaskKeepCanonical)
            .masked_fill(top.sub(ignored).le(tie), 0.0f);
    }

    Tensor GpuBackendOps::image_warp_region(const Tensor& source, const UndistortParams& params,
                                            int x, int y, int width, int height, ExecContext) {
        return undistort_image_region_tensor(source, params, x, y, width, height);
    }

    Tensor GpuBackendOps::image_warp(const Tensor& input, const UndistortParams& params, int mode, bool inverse, Tensor* validity, ExecContext) {
        const GpuBackendScope scope(*gpu_backend_of(input));
        auto result = warp_image_tensor(input.cpu(), params, mode, inverse, validity).to(Device::GPU);
        if (validity)
            *validity = validity->to(Device::GPU);
        return result;
    }

    Tensor resize_image_prior_tensor(const Tensor& input, int height, int width, bool normal) {
        LFS_ASSERT_MSG(input.is_valid() && input.dtype() == DataType::Float32 &&
                           input.ndim() == (normal ? 3u : 2u) && (!normal || input.size(0) == 3) && height > 0 && width > 0 &&
                           input.size(input.ndim() - 1) > 0 && input.size(input.ndim() - 2) > 0,
                       "Prior resize requires float depth HW or normals CHW and positive dimensions");
        LFS_ASSERT_MSG(input.numel() <= INT32_MAX && size_t(height) * width <= INT32_MAX,
                       "Prior resize pixel count exceeds int32");
        const auto source = input.contiguous();
        if (input.device() == Device::GPU) {
            pin_operands({&source});
            const auto stream = prepare_inputs_for_stream({&source}, source.stream());
            return backend_ops_for(source).image_resize_prior(source, height, width, normal, ExecContext{stream});
        }
        auto output = Tensor::empty(normal ? TensorShape{3, size_t(height), size_t(width)} : TensorShape{size_t(height), size_t(width)}, Device::CPU);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                image_math::resize_prior(source.ptr<float>(), output.ptr<float>(), int(input.size(input.ndim() - 1)),
                                         int(input.size(input.ndim() - 2)), width, height, normal, x, y);
        return output;
    }
} // namespace lfs::core::internal

#if !LFS_HAS_CUDA
// Builds without CUDA use the portable prior resize implementations.
namespace lfs::core {
    Tensor resize_depth_prior(const Tensor& input, const int output_h, const int output_w, cudaStream_t) {
        return internal::resize_image_prior_tensor(input, output_h, output_w, false);
    }

    Tensor resize_normal_prior(const Tensor& input, const int output_h, const int output_w, cudaStream_t) {
        return internal::resize_image_prior_tensor(input, output_h, output_w, true);
    }
} // namespace lfs::core
#endif

namespace lfs::core {
    Tensor fit_image_prior(const Tensor& input, int request_h, int request_w, int render_h, int render_w, bool normal) {
        const auto backend = gpu_backend_of(input).value();
        const GpuBackendScope scope(backend);
        const auto& ops = *shared_image_ops(backend);
        if (request_h <= 0 || request_w <= 0) {
            request_h = render_h;
            request_w = render_w;
        }
        using gpu_ops::Resample;
        auto fitted = ops.resize_prior_async ? ops.resize_prior_async(input, request_h, request_w, normal)
                                             : ops.resize(input, request_h, request_w, normal ? Resample::NormalPrior : Resample::DepthPrior, 2);
        if (request_h != render_h || request_w != render_w)
            fitted = ops.resize(fitted, render_h, render_w, normal ? Resample::LanczosFloatCHW : Resample::LanczosGray, 2);
        return fitted;
    }

    namespace {
        Tensor warp(const Tensor& input, const UndistortParams& params, int mode, bool inverse,
                    Tensor* validity, void* stream) {
            LFS_ASSERT_MSG(!inverse || !params.view, "A camera view only supports forward resampling");
            const int channels = detail::validated_undistort_channels(input, params, !inverse);
            if ((mode == 2 && input.ndim() != 2) || (mode == 3 && (input.ndim() != 3 || channels != 3)))
                throw std::invalid_argument("Undistortion input has the wrong channel layout");
            if (input.device() == Device::CPU)
                return internal::warp_image_tensor(input, params, mode, inverse, validity);
            const auto source = input.contiguous();
            pin_operands({&source});
            const auto queue = prepare_inputs_for_stream({&source}, static_cast<cudaStream_t>(stream));
            return internal::backend_ops_for(source).image_warp(source, params, mode, inverse, validity, {queue});
        }
    } // namespace

    Tensor inverse_distortion_sample_map(const UndistortParams& params, void* stream) {
        detail::validate_undistort_lens(params);
        LFS_ASSERT_MSG(!params.view, "A camera view only supports forward resampling");
        auto source = Tensor::empty({1}, Device::GPU);
        return internal::backend_ops_for(source).image_warp(source, params, 4, true, nullptr, {static_cast<cudaStream_t>(stream)});
    }

    Tensor undistort_image_region(const Tensor& source, const UndistortParams& params,
                                  int x, int y, int width, int height, void* stream) {
        if (source.device() == Device::CPU)
            return internal::undistort_image_region_tensor(source, params, x, y, width, height);
        return internal::backend_ops_for(source).image_warp_region(source, params, x, y, width, height, {static_cast<cudaStream_t>(stream)});
    }

    Tensor undistort_image(const Tensor& src, const UndistortParams& params, void* stream) {
        return undistort_image_region(src, params, 0, 0, params.dst_width, params.dst_height, stream);
    }

    Tensor undistort_mask(const Tensor& src, const UndistortParams& params, void* stream) {
        return undistort_mask_area(src, params, stream);
    }

    Tensor undistort_mask_area(const Tensor& src, const UndistortParams& params, void* stream, const MaskSampling sampling) {
        if (sampling == MaskSampling::Continuous)
            return warp(src, params, 1, false, nullptr, stream);
        if (src.ndim() != 2)
            throw std::invalid_argument("Undistortion input has the wrong channel layout");
        detail::validated_undistort_channels(src, params, true);
        if (src.device() == Device::CPU)
            return internal::warp_image_tensor(src, params, 1 + static_cast<int>(lens::AreaFilterMode::THREE_CLASS), false, nullptr);
        const auto source = src.contiguous();
        pin_operands({&source});
        const auto queue = prepare_inputs_for_stream({&source}, static_cast<cudaStream_t>(stream));
        return internal::backend_ops_for(source).image_warp_three_class(source, params, {queue});
    }

    Tensor resize_three_class_mask(const Tensor& mask, const int height, const int width, void* stream) {
        if (!mask.is_valid() || mask.ndim() != 2 || mask.numel() == 0 || height <= 0 || width <= 0 ||
            mask.size(0) > static_cast<size_t>(INT_MAX) || mask.size(1) > static_cast<size_t>(INT_MAX))
            throw std::invalid_argument("A three-class mask resize needs an HW mask and positive dimensions");
        // Scaling is the undistortion of a lens without distortion whose image plane is the unit square.
        UndistortParams scale{};
        scale.model_type = CameraModelType::PINHOLE;
        scale.src_width = static_cast<int>(mask.size(1));
        scale.src_height = static_cast<int>(mask.size(0));
        scale.dst_width = width;
        scale.dst_height = height;
        scale.src_fx = static_cast<float>(scale.src_width);
        scale.src_fy = static_cast<float>(scale.src_height);
        scale.dst_fx = static_cast<float>(width);
        scale.dst_fy = static_cast<float>(height);
        const auto values = mask.dtype() == DataType::UInt8 ? mask.to(DataType::Float32).div(255.0f) : mask;
        return undistort_mask_area(values, scale, stream, MaskSampling::ThreeClass);
    }

    Tensor undistort_depth_area(const Tensor& src, const UndistortParams& params, void* stream) {
        return warp(src, params, 2, false, nullptr, stream);
    }

    Tensor undistort_normal_area(const Tensor& src, const UndistortParams& params, void* stream) {
        return warp(src, params, 3, false, nullptr, stream);
    }

    Tensor distort_mask_to_source_area(const Tensor& src, const UndistortParams& params, void* stream) {
        return warp(src, params, 1, true, nullptr, stream);
    }

    Tensor distort_depth_to_source_area(const Tensor& src, const UndistortParams& params, void* stream) {
        return warp(src, params, 2, true, nullptr, stream);
    }

    Tensor distort_normal_to_source_area(const Tensor& src, const UndistortParams& params, void* stream) {
        return warp(src, params, 3, true, nullptr, stream);
    }

    Tensor distort_image_to_source(const Tensor& src, const UndistortParams& params, Tensor& validity, void* stream) {
        return warp(src, params, 0, true, &validity, stream);
    }
} // namespace lfs::core
