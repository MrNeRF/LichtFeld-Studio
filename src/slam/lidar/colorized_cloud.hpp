/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "lidar/lio_types.hpp"
#include "lidar/voxel_surfel_map.hpp"

#include <core/tensor.hpp>
#include <slam/session.hpp>

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace lfs::slam::lidar {

    struct ColorVoxel {
        Eigen::Vector3f pos_sum = Eigen::Vector3f::Zero();
        Eigen::Vector3f nrm_sum = Eigen::Vector3f::Zero();
        Eigen::Vector3f col_sum = Eigen::Vector3f::Zero();
        float col_weight = 0.0f;
        uint32_t count = 0;
    };

    // Samples linear-blended RGB from a fisheye preview image using explicit mask dimensions.
    [[nodiscard]] bool sampleColorFromImage(
        const PreviewImageBuffer& img,
        const TersusCameraCalibration& cam,
        const Eigen::Vector3d& p_world,
        const uint8_t* lowres_mask,
        int mask_w,
        int mask_h,
        Eigen::Vector3f& rgb_out,
        float& weight_out);

    // Builds circular fisheye FOV + static near-black outer-edge hardware occluder mask.
    // Returns full native resolution [H, W] uint8 CPU tensor (255 = valid, 0 = masked) and
    // fills the low-resolution mask alongside its explicit dimensions.
    [[nodiscard]] core::Tensor buildNativeFisheyeMask(
        const TersusCameraCalibration& cam,
        const std::vector<const PreviewImageBuffer*>& samples,
        std::vector<uint8_t>& lowres_mask_out,
        int& low_w_out,
        int& low_h_out);

    // Exports bounded voxel cloud to Snapshot depth + lightweight sparse point tensors in dataset frame.
    void exportVoxelCloudToSnapshot(
        const std::unordered_map<uint64_t, ColorVoxel>& dense_voxels,
        const Eigen::Matrix3d& R_DW,
        Snapshot& state);

    // Exports two-tier (near fine + true-far coarse) hashed voxel clouds to Snapshot without merging copies.
    void exportVoxelCloudsToSnapshot(
        const std::unordered_map<uint64_t, ColorVoxel, VoxelKeyHash>& near_voxels,
        const std::unordered_map<uint64_t, ColorVoxel, VoxelKeyHash>& far_voxels,
        const Eigen::Matrix3d& R_DW,
        Snapshot& state);

} // namespace lfs::slam::lidar
