// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "core/cuda/undistort/undistort.hpp"
#include <array>
#include <cstdint>
#include <span>

namespace lfs::training {
    struct FaceWeights {
        core::Tensor validity, measure, uv;
        bool periodic = false;
        float retained_scale = 1;
    };
    // Keep negligible or empty support from amplifying isolated samples.
    inline float retained_scale(float total, float retained) {
        return total / std::max(retained, .01f * total);
    }
    inline core::Tensor owned_error_mean(const core::Tensor& weighted_error, const core::Tensor& support) {
        return weighted_error.sum() / support.sum().clamp_min(1.e-6f);
    }
    float parent_domain_area(std::span<const core::UndistortParams> lenses);
    FaceWeights face_weights(std::span<const core::UndistortParams> lenses, int index, float domain_area,
                             int x, int y, int width, int height);
    struct FaceImage {
        core::UndistortParams lens;
        core::Tensor rgb, raw, alpha, depth, normal, coverage;
    };
    struct SourceImage {
        core::Tensor rgb, raw, alpha, depth, normal, validity, coverage;
        double pairs = 0, raw_error = 0, corrected_error = 0, valid_rays = 0, covered = 0, rejected_rays = 0;
        double masked_pairs = 0;
        std::array<double, 3> masked_raw_error{};
        std::array<double, 3> masked_corrected_error{};
    };
    SourceImage stitch_faces(std::span<const FaceImage> images, const core::Tensor& evaluation_mask = {});
    // Camera-frame rays through the centres of source pixels (x + i, y + j) of an unrectified lens, NaN where it
    // has no ray below limit, and that validity as 1 or 0. Rays scale to the depth FastGS renders: unit for a
    // fisheye, whose depth is the ray distance, and z = 1 for a PINHOLE, whose depth is camera z. rays holds
    // height x width x 3 floats and validity height x width bytes; either may be null.
    void launch_lens_rays(float* rays, uint8_t* validity, const core::UndistortParams& lens, float limit, int x,
                          int y, int width, int height, cudaStream_t stream);
} // namespace lfs::training
