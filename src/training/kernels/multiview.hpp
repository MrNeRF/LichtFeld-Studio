// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "core/cuda/undistort/undistort.hpp"
#include "lfs/training/face_weights.hpp"
#include <array>
#include <cstdint>
#include <span>

namespace lfs::training {
    float parent_domain_area(std::span<const core::UndistortParams> lenses);
    FaceWeights face_weights(std::span<const core::UndistortParams> lenses, int index, float domain_area,
                             int x, int y, int width, int height);
    SourceImage stitch_faces(std::span<const FaceImage> images, const core::Tensor& evaluation_mask = {});
    // Camera-frame rays through the centres of source pixels (x + i, y + j) of an unrectified lens, NaN where it
    // has no ray below limit, and that validity as 1 or 0. Rays scale to the depth FastGS renders: unit for a
    // fisheye, whose depth is the ray distance, and z = 1 for a PINHOLE, whose depth is camera z. rays holds
    // height x width x 3 floats and validity height x width bytes; either may be null.
    void launch_lens_rays(float* rays, uint8_t* validity, const core::UndistortParams& lens, float limit, int x,
                          int y, int width, int height, cudaStream_t stream);
} // namespace lfs::training
