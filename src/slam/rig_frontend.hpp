/* SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "rig_camera.hpp"
#include "rig_video.hpp"
#include "tensor_sift.hpp"

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

namespace lfs::slam::rig {
    struct RigFrontendCamera {
        int video_stream_index = -1;
        LensCalibration calibration;
        ImageAffine image;
        // R_sr,t_sr map rig coordinates into this sensor's coordinates:
        // p_sensor = R_sr * p_rig + t_sr.
        Eigen::Matrix3d R_sr = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_sr = Eigen::Vector3d::Zero();
        // The caller must justify a physical branch for a non-injective model.
        InverseBranch inverse_branch = InverseBranch::RejectAmbiguous;
        std::string provenance;
    };

    struct RigFrontendOptions {
        std::array<RigFrontendCamera, 2> cameras;
        int processing_width_per_camera = 0;
        int processing_height_per_camera = 0;
        bool canonical_features = true;
        int single_lens = -1;
        bool uses_camera(unsigned camera) const { return single_lens < 0 || unsigned(single_lens) == camera; }
    };

    struct RigFrontendObservation {
        uint64_t pair_index = 0;
        unsigned camera_index = 0;
        int64_t source_pts = std::numeric_limits<int64_t>::min();
        int32_t source_time_base_num = 0, source_time_base_den = 1;
        double timestamp = 0;
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
        Eigen::Vector3d sensor_bearing = Eigen::Vector3d::Zero();
        Eigen::Vector3d rig_origin = Eigen::Vector3d::Zero();
        Eigen::Vector3d rig_direction = Eigen::Vector3d::Zero();
        size_t descriptor_index = 0;
        uint32_t physical_keypoint_index = UINT32_MAX;
        bool calibration_valid = false;
        bool masked_out = false;
        bool fresh_current_frame = false;
        std::array<float, 3> color{0.7f, 0.7f, 0.7f};
    };

    struct RigFrontendLensFeatures {
        std::vector<Keypoint> keypoints;
        DescriptorMatrix descriptors;
        SiftFingerprint fingerprint;
        std::vector<RigFrontendObservation> observations;
        size_t extracted_descriptors = 0, unique_extrema = 0, valid_bearings = 0, masked_keypoints_rejected = 0;
    };

    struct RigFrontendFrame {
        uint64_t pair_index = 0;
        int64_t pair_skew_ns = 0;
        std::array<int64_t, 2> source_in_rig_clock_ns{};
        double timestamp = 0;
        std::array<double, 2> extraction_seconds{};
        std::array<double, 2> ray_mapping_seconds{};
        std::array<double, 2> preprocess_seconds{};
        std::array<double, 2> detect_seconds{};
        double total_seconds = 0;
        std::array<RigFrontendLensFeatures, 2> lenses;
    };

    struct CrossLensSiftMatches {
        std::vector<std::pair<int, int>> forward;
        std::vector<std::pair<int, int>> reverse;
    };

    class RigFrontend {
    public:
        explicit RigFrontend(RigFrontendOptions options);
        RigFrontendFrame extract(const RigVideoFrame& frame, std::stop_token stop = {});
        const RigFrontendOptions& options() const { return options_; }

    private:
        struct ErodedMaskCache {
            core::Tensor source_ref;
            core::Tensor eroded;
        };
        RigFrontendOptions options_;
        // TensorSift serializes access to its process-wide model.  One
        // extractor is therefore deliberately reused for the two lenses.
        std::unique_ptr<TensorSift> extractor_;
        std::mutex mask_cache_mutex_;
        std::array<ErodedMaskCache, 2> mask_cache_;
    };
} // namespace lfs::slam::rig
