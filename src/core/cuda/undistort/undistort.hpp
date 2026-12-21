/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"
#include "core/tensor.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::core {

    enum class MaskSampling : std::uint8_t {
        Continuous,
        ThreeClass,
    };

    inline constexpr std::uint8_t kMaskIgnoreUpperByte = 127;
    inline constexpr std::uint8_t kMaskSegmentUpperByte = 250;
    inline constexpr float kMaskIgnoreSegmentThreshold = 127.5f / 255.0f;
    inline constexpr float kMaskSegmentKeepThreshold = 250.5f / 255.0f;
    inline constexpr float kMaskSegmentCanonical = 128.0f / 255.0f;
    inline constexpr float kMaskKeepCanonical = 1.0f;

    [[nodiscard]] __host__ __device__ inline int classify_three_class(const std::uint8_t value) noexcept {
        if (value <= kMaskIgnoreUpperByte)
            return 0;
        if (value <= kMaskSegmentUpperByte)
            return 1;
        return 2;
    }

    [[nodiscard]] __host__ __device__ inline int classify_three_class(const float value) noexcept {
#ifdef __CUDA_ARCH__
        if (!isfinite(value))
#else
        if (!std::isfinite(value))
#endif
            return -1;
        if (value < kMaskIgnoreSegmentThreshold)
            return 0;
        if (value <= kMaskSegmentKeepThreshold)
            return 1;
        return 2;
    }

    [[nodiscard]] __host__ __device__ inline float dominant_three_class(
        const double ignore_mass, const double segment_mass, const double keep_mass) noexcept {
        const double total = ignore_mass + segment_mass + keep_mass;
#ifdef __CUDA_ARCH__
        if (!(total > 0.0) || !isfinite(total))
#else
        if (!(total > 0.0) || !std::isfinite(total))
#endif
            return 0.0f;
        double top_mass = ignore_mass;
        if (segment_mass > top_mass)
            top_mass = segment_mass;
        if (keep_mass > top_mass)
            top_mass = keep_mass;
        // The 8-to-5 error is about 4e-16; 64x64 double taps stay below 1e-9, itself below meaningful mass gaps.
        const double tie_eps = 1.0e-9 * total;
        if (top_mass - ignore_mass <= tie_eps)
            return 0.0f;
        return top_mass - keep_mass <= tie_eps ? kMaskKeepCanonical : kMaskSegmentCanonical;
    }

    struct UndistortParams {
        float src_fx, src_fy, src_cx, src_cy;
        float dst_fx, dst_fy, dst_cx, dst_cy;
        int src_width, src_height;
        int dst_width, dst_height;
        CameraModelType model_type;
        float distortion[12];
        int num_distortion;
        bool crop_solve_failed = false;
        bool view = false;
        // Row-major rotation from the destination pinhole frame to the source frame.
        float view_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    };

    __host__ __device__ inline bool is_view(const UndistortParams& params) {
        assert(params.model_type != CameraModelType::EQUIRECTANGULAR || params.view);
        return params.view;
    }

    // True when undistorted depth priors for this camera remain in ray-distance units
    // (split views or single-view undistorted non-pinhole lenses such as fisheye).
    __host__ __device__ inline bool keeps_ray_distance(const UndistortParams& params) {
        return params.view ||
               (params.model_type != CameraModelType::PINHOLE &&
                params.model_type != CameraModelType::ORTHO);
    }

    struct UndistortGrid {
        int width;
        int height;
        float scale_x;
        float scale_y;
    };

    UndistortParams compute_undistort_params(
        float fx, float fy, float cx, float cy,
        int width, int height,
        const Tensor& radial, const Tensor& tangential,
        CameraModelType model, float blank_pixels = 0.0f);

    UndistortGrid compute_undistort_grid(
        const UndistortParams& params, int resize_factor, int max_width);

    UndistortParams prepare_undistort_params(
        const UndistortParams& params, int actual_src_width, int actual_src_height,
        int resize_factor, int max_width);

    Tensor undistort_image(const Tensor& src, const UndistortParams& params,
                           cudaStream_t stream);

    Tensor distort_image_to_source(const Tensor& src, const UndistortParams& params,
                                   Tensor& validity_mask, cudaStream_t stream);

    Tensor undistort_mask_area(const Tensor& src, const UndistortParams& params, cudaStream_t stream,
                               MaskSampling sampling = MaskSampling::Continuous);

    Tensor undistort_depth_area(const Tensor& src, const UndistortParams& params, cudaStream_t stream);

    Tensor undistort_normal_area(const Tensor& src, const UndistortParams& params, cudaStream_t stream);

    Tensor distort_mask_to_source_area(const Tensor& src, const UndistortParams& params,
                                       cudaStream_t stream);

    Tensor distort_depth_to_source_area(const Tensor& src, const UndistortParams& params,
                                        cudaStream_t stream);

    Tensor distort_normal_to_source_area(const Tensor& src, const UndistortParams& params,
                                         cudaStream_t stream);

    Tensor inverse_distortion_sample_map(const UndistortParams& params, cudaStream_t stream);

} // namespace lfs::core
