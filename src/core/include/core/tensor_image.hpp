/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/camera_types.h"
#include "core/export.hpp"
#include "core/mask_sampling.hpp"
#include "core/tensor_fwd.hpp"

namespace lfs::core {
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
        // Row-major rotation from destination pinhole coordinates to the source camera.
        float view_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    };

    inline bool is_view(const UndistortParams& params) { return params.view; }

    // True when undistorted depth priors for this camera remain in ray-distance units
    // (split views or single-view undistorted non-pinhole lenses such as fisheye).
    inline bool keeps_ray_distance(const UndistortParams& params) {
        return params.view ||
               (params.model_type != CameraModelType::PINHOLE &&
                params.model_type != CameraModelType::ORTHO);
    }

    namespace detail {
        LFS_CORE_API UndistortParams initialize_undistort_params(
            float fx, float fy, float cx, float cy,
            int width, int height,
            const Tensor& radial, const Tensor& tangential,
            CameraModelType model);

        // Throws std::invalid_argument for a lens no undistortion pass can take.
        LFS_CORE_API void validate_undistort_lens(const UndistortParams& params);
        // Validates the lens too, then that `input` is an HW or CHW image of its source or destination grid.
        // Returns the channel count, one to four.
        LFS_CORE_API int validated_undistort_channels(const Tensor& input, const UndistortParams& params,
                                                      bool input_is_source);
    } // namespace detail

    LFS_CORE_API UndistortParams compute_undistort_params(
        float fx, float fy, float cx, float cy,
        int width, int height,
        const Tensor& radial, const Tensor& tangential,
        CameraModelType model, float blank_pixels = 0.0f);

    LFS_CORE_API UndistortParams scale_undistort_params(
        const UndistortParams& params, const int actual_src_width, const int actual_src_height,
        const int max_width = 0);

    struct UndistortGrid {
        int width;
        int height;
        float scale_x;
        float scale_y;
    };

    LFS_CORE_API UndistortGrid compute_undistort_grid(
        const UndistortParams& params, int resize_factor, int max_width);

    LFS_CORE_API UndistortParams prepare_undistort_params(
        const UndistortParams& params, int actual_src_width, int actual_src_height,
        int resize_factor, int max_width);

    // The first monotonic branch of the radial lens map. Distorted radii from `maximum` on fold
    // back and have no ray; `bound` is the undistorted radius there (the incidence angle for
    // fisheye models). Both are infinite when the map never turns.
    struct UndistortRadialBranch {
        float bound;
        float maximum;
    };
    LFS_CORE_API UndistortRadialBranch undistort_radial_branch(const UndistortParams& params);

    LFS_CORE_API Tensor inverse_distortion_sample_map(const UndistortParams& params, void* stream);

    LFS_CORE_API Tensor undistort_image(const Tensor& src, const UndistortParams& params,
                                        void* stream);

    LFS_CORE_API Tensor undistort_image_region(
        const Tensor& source, const UndistortParams& params,
        int destination_x, int destination_y, int width, int height, void* stream);

    LFS_CORE_API Tensor distort_image_to_source(const Tensor& src, const UndistortParams& params,
                                                Tensor& validity_mask, void* stream);

    LFS_CORE_API Tensor undistort_mask_area(const Tensor& src, const UndistortParams& params, void* stream,
                                            MaskSampling sampling = MaskSampling::Continuous);

    LFS_CORE_API Tensor undistort_depth_area(const Tensor& src, const UndistortParams& params, void* stream);

    LFS_CORE_API Tensor undistort_normal_area(const Tensor& src, const UndistortParams& params, void* stream);

    LFS_CORE_API Tensor distort_mask_to_source_area(const Tensor& src, const UndistortParams& params,
                                                    void* stream);

    LFS_CORE_API Tensor distort_depth_to_source_area(const Tensor& src, const UndistortParams& params,
                                                     void* stream);

    LFS_CORE_API Tensor distort_normal_to_source_area(const Tensor& src, const UndistortParams& params,
                                                      void* stream);

    LFS_CORE_API Tensor undistort_mask(const Tensor& src, const UndistortParams& params, void* stream);

    // Resizes an HW label mask by the area each class covers. UInt8 or Float32 in, canonical Float32 out.
    LFS_CORE_API Tensor resize_three_class_mask(const Tensor& mask, int height, int width, void* stream);

    namespace internal {
        LFS_CORE_API Tensor undistort_image_region_tensor(
            const Tensor& input, const UndistortParams& params,
            int destination_x, int destination_y, int width, int height);
        LFS_CORE_API Tensor warp_image_tensor(const Tensor& input, const UndistortParams& params, int mode, bool inverse, Tensor* validity);
        LFS_CORE_API Tensor undistort_image_tensor(const Tensor& input, const UndistortParams& params, bool mask);
        LFS_CORE_API Tensor resize_image_prior_tensor(const Tensor& input, int height, int width, bool normal);
    } // namespace internal
} // namespace lfs::core
