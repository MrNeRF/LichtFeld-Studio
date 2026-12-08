/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "features.hpp"
#include <array>
#include <memory>
#include <span>
#include <vector>
namespace lfs::core {
    class Tensor;
}
namespace lfs::slam {
    struct SiftFingerprint {
        uint64_t sequence = 0, canonical = 0;
        size_t features = 0;
        size_t extrema = 0;
        int extract_width = 0, extract_height = 0;
        double preprocess_seconds = 0, detect_seconds = 0;
        bool compute_hashes = false;
    };
    struct TrackingExtractConfig {
        int feature_extract_width = 0;
        int sift_octaves = 4;
        int sift_levels = 3;
        int sift_filter_max_extrema = 4000;
        int sift_filter_grid_size = 8;
        float sift_dog_threshold = 0.008f;
        bool sift_pipeline_overlap = true;
        bool tracker_cpu_affinity = false;
    };
    void setTrackingExtractConfig(const TrackingExtractConfig& config);
    TrackingExtractConfig trackingExtractConfig();
    class TensorSift {
    public:
        TensorSift();
        ~TensorSift();
        void extract(const core::Tensor& rgb, std::vector<Keypoint>& points,
                     DescriptorMatrix& descriptors, bool canonical_order = false,
                     SiftFingerprint* fingerprint = nullptr);
        void extractPair(const std::array<const core::Tensor*, 2>& images,
                         std::array<std::vector<Keypoint>, 2>& points,
                         std::array<DescriptorMatrix, 2>& descriptors,
                         bool canonical_order, std::array<SiftFingerprint, 2>* fingerprints);
        void extractBatch(std::span<const core::Tensor* const> images,
                          std::vector<std::vector<Keypoint>>& points,
                          std::vector<DescriptorMatrix>& descriptors,
                          bool canonical_order = false,
                          std::vector<SiftFingerprint>* fingerprints = nullptr);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lfs::slam
