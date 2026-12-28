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
#include <functional>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::slam::lidar {

    struct ColorVoxel {
        Eigen::Vector3f pos_sum = Eigen::Vector3f::Zero();
        Eigen::Vector3f nrm_sum = Eigen::Vector3f::Zero();
        Eigen::Vector3f col_sum = Eigen::Vector3f::Zero();
        float col_weight = 0.0f;
        float best_footprint_m = 1e9f;
        float refl_sum = 0.0f;
        float best_range_sq = std::numeric_limits<float>::max();
        float fallback_range_sq = std::numeric_limits<float>::max();
        uint32_t refl_count = 0;
        uint32_t count = 0;
        uint32_t best_kf = UINT32_MAX;
        uint32_t fallback_kf = UINT32_MAX;
    };

    // Best-resolution color fusion: replaces blurry far sky-blended color when a view with < 0.55x
    // pixel footprint arrives, accumulates comparable views within 1.8x, and discards coarser views.
    inline void fuseVoxelColorSample(
        Eigen::Vector3f& col_sum,
        float& col_weight,
        float& best_footprint_m,
        const Eigen::Vector3f& rgb,
        const float weight,
        const float footprint_m) noexcept {
        if (!(weight > 0.0f) || !(footprint_m > 0.0f))
            return;
        if (col_weight <= 0.0f || footprint_m < 0.55f * best_footprint_m) {
            col_sum = weight * rgb;
            col_weight = weight;
            best_footprint_m = footprint_m;
        } else if (footprint_m <= 1.80f * best_footprint_m) {
            col_sum += weight * rgb;
            col_weight += weight;
            if (footprint_m < best_footprint_m)
                best_footprint_m = footprint_m;
        }
    }

    // Adaptive, noise-filtered, incremental GPU-streaming live LiDAR voxel cloud.
    // - Suppresses lone single-hit floating sky/air specks using multi-hit + coarse-neighborhood support.
    // - Streams confirmed voxels incrementally into persistent doubling CUDA storage tagged as
    //   "slam.native_dense" so SlamScenePublisher and Vulkan update O(delta) per publish.
    // - Never stops adding points: on reaching max_voxels, adaptively coarsens voxel_size by sqrt(2),
    //   compacting emitted voxels in place and resuming full-coverage accumulation.
    class LiveDenseCloud {
    public:
        using ColorSamplerFn = std::function<void(
            const Eigen::Vector3d& p_world,
            Eigen::Vector3f& col_sum_inout,
            float& col_weight_inout,
            float& best_footprint_inout)>;

        LiveDenseCloud(double initial_voxel_m, size_t max_voxels, const Eigen::Matrix3d& R_DW);
        ~LiveDenseCloud();
        LiveDenseCloud(const LiveDenseCloud&) = delete;
        LiveDenseCloud& operator=(const LiveDenseCloud&) = delete;

        // Inserts deskewed scan points in world frame (already voxel-downsampled at voxelSize()).
        void insertScan(
            const std::vector<Eigen::Vector3d>& world_pts,
            const Eigen::Vector3d& sensor_pos_world,
            const ColorSamplerFn& sample_color,
            bool has_camera_preview);

        // Publishes confirmed voxels into Snapshot with incremental GPU appends (or full upload
        // on first publish / after adaptive coarsening).
        void publishToSnapshot(Snapshot& state);

        // Releases host and GPU storage cleanly (e.g. before Stage 6 final cloud rebuild).
        void clear();

        [[nodiscard]] size_t emittedCount() const noexcept { return emitted_count_; }
        [[nodiscard]] size_t totalVoxelCount() const noexcept { return voxels_.size(); }
        [[nodiscard]] double voxelSize() const noexcept { return voxel_size_; }
        [[nodiscard]] size_t coarsenCount() const noexcept { return coarsen_count_; }

    private:
        struct LiveVoxel {
            Eigen::Vector3f pos_sum = Eigen::Vector3f::Zero();
            Eigen::Vector3f nrm_sum = Eigen::Vector3f::Zero();
            Eigen::Vector3f col_sum = Eigen::Vector3f::Zero();
            float col_weight = 0.0f;
            float best_footprint_m = 1e9f;
            uint32_t count = 0;
            uint32_t emitted_index = kUnemitted;
        };

        struct FlatU32Table {
            std::vector<uint64_t> keys;
            std::vector<uint32_t> values;
            size_t count = 0;
            size_t mask = 0;

            void reserve(size_t expected_entries);
            void clear();
            void release();
            uint32_t* find(uint64_t key) noexcept;
            const uint32_t* find(uint64_t key) const noexcept;
            std::pair<uint32_t&, bool> emplace(uint64_t key, uint32_t default_val);
            void rehash(size_t new_cap);
        };

        static constexpr uint32_t kUnemitted = UINT32_MAX;
        static constexpr uint64_t kEmptyKey = UINT64_MAX;
        static constexpr size_t kMaxSparsePoints = 4096;
        static constexpr size_t kMaxIncrementalSparsePoints = 256;

        void emitVoxel(LiveVoxel& v);
        void coarsen();
        void pruneTentative();
        [[nodiscard]] bool uploadRange(size_t dst_offset, const float* pts, const float* cols, const float* nrms,
                                       size_t count);
        [[nodiscard]] bool growStorage(size_t min_capacity, size_t keep_count);
        void attachNativeSnapshot(Snapshot& state, size_t count) const;
        void rebuildSparseReservoir(const float* pts, const float* cols, size_t n);
        void appendSparseReservoir(const float* pts, const float* cols, size_t n);
        void publishSparseReservoir(Snapshot& state);

        double voxel_size_ = 0.08;
        double inv_voxel_ = 12.5;
        size_t max_voxels_ = 4'000'000;
        Eigen::Matrix3f R_dw_f_ = Eigen::Matrix3f::Identity();

        std::vector<LiveVoxel> voxels_;
        FlatU32Table fine_table_;
        FlatU32Table coarse_table_;
        std::vector<std::pair<uint32_t, uint64_t>> touched_;

        std::vector<float> pending_pts_;
        std::vector<float> pending_cols_;
        std::vector<float> pending_nrms_;
        std::vector<float> sparse_pts_;
        std::vector<float> sparse_cols_;
        std::vector<float> recent_obs_pts_;
        std::vector<float> recent_obs_cols_;

        core::Tensor pts_storage_;
        core::Tensor cols_storage_;
        core::Tensor nrms_storage_;
        size_t storage_capacity_ = 0;
        size_t uploaded_count_ = 0;
        size_t emitted_count_ = 0;
        size_t coarsen_count_ = 0;
        bool full_rebuild_needed_ = true;
        bool use_cuda_ = false;
    };

    // Samples footprint-weighted RGB from a fisheye image using explicit mask dimensions,
    // guarding thin dark branches silhouetted against overcast sky from white sky bleed.
    // override_circle_radius_fraction: < 0 uses camera default circle, 0 disables circle clipping,
    // > 0 enforces explicit radius fraction relative to min(width, height).
    [[nodiscard]] bool sampleColorFromImage(
        const PreviewImageBuffer& img,
        const TersusCameraCalibration& cam,
        const Eigen::Vector3d& p_world,
        const uint8_t* lowres_mask,
        int mask_w,
        int mask_h,
        Eigen::Vector3f& rgb_out,
        float& weight_out,
        float* footprint_m_out = nullptr,
        double override_circle_radius_fraction = -1.0);

    // Builds circular fisheye FOV + static near-black outer-edge hardware occluder mask.
    // Returns full native resolution [H, W] uint8 CPU tensor (255 = valid, 0 = masked) and
    // fills the low-resolution mask alongside its explicit dimensions.
    [[nodiscard]] core::Tensor buildNativeFisheyeMask(
        const TersusCameraCalibration& cam,
        const std::vector<const PreviewImageBuffer*>& samples,
        std::vector<uint8_t>& lowres_mask_out,
        int& low_w_out,
        int& low_h_out,
        double override_circle_radius_fraction = -1.0);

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
