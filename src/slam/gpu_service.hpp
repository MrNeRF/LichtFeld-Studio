/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "features.hpp"
#include "tensor_sift.hpp"

#include <core/tensor.hpp>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::slam {

    struct SlamGpuServiceStats {
        size_t active_sift_leases = 0;
        size_t active_moge_leases = 0;
        size_t sift_instances_allocated = 0;
        size_t sift_requests_served = 0;
        size_t sift_batches_served = 0;
        size_t moge_instances_allocated = 0;
        size_t moge_requests_served = 0;
        size_t moge_batches_served = 0;
        bool sift_loaded = false;
        bool moge_loaded = false;
    };

    struct SiftExtractRequest {
        core::Tensor rgb;
        bool canonical_order = false;
        bool compute_hashes = false;
        bool allow_low_texture_boost = true;
    };

    struct SiftExtractResult {
        std::vector<Keypoint> keypoints;
        DescriptorMatrix descriptors;
        SiftFingerprint fingerprint;
    };

    struct MogeInferRequest {
        std::filesystem::path weights;
        core::Tensor input_chw_f32; // [3, H, W] float32 in [0, 1], CPU or CUDA.
        int depth_tokens = 0;
        std::stop_token stop;
        std::function<void(std::string)> report_status;
    };

    struct MogeInferResult {
        core::Tensor points_cpu;
        core::Tensor mask_cpu;
        core::Tensor normal_cpu;
        float metric_scale = 0.0f;
    };

    // Centralized process-wide GPU worker service for PopSIFT feature extraction
    // and MoGe-3 dense depth inference. Serializes and micro-batches concurrent
    // worker requests onto one shared PopSIFT context and one shared MoGe-3 model
    // so multiple trackers/sessions never duplicate VRAM.
    class SlamGpuService {
    public:
        class SiftLease {
        public:
            SiftLease() = default;
            ~SiftLease();
            SiftLease(const SiftLease&) = delete;
            SiftLease& operator=(const SiftLease&) = delete;
            SiftLease(SiftLease&& other) noexcept;
            SiftLease& operator=(SiftLease&& other) noexcept;

        private:
            friend class SlamGpuService;
            explicit SiftLease(SlamGpuService* owner) noexcept : owner_(owner) {}
            SlamGpuService* owner_ = nullptr;
        };

        class MogeLease {
        public:
            MogeLease() = default;
            ~MogeLease();
            MogeLease(const MogeLease&) = delete;
            MogeLease& operator=(const MogeLease&) = delete;
            MogeLease(MogeLease&& other) noexcept;
            MogeLease& operator=(MogeLease&& other) noexcept;

        private:
            friend class SlamGpuService;
            explicit MogeLease(SlamGpuService* owner) noexcept : owner_(owner) {}
            SlamGpuService* owner_ = nullptr;
        };

        static SlamGpuService& instance();

        [[nodiscard]] SiftLease acquireSiftLease();
        [[nodiscard]] MogeLease acquireMogeLease();

        std::future<SiftExtractResult> submitSift(SiftExtractRequest request);
        SiftExtractResult extractSift(SiftExtractRequest request);
        std::vector<SiftExtractResult> extractSiftBatch(std::vector<SiftExtractRequest> requests);

        bool ensureMoge(const std::filesystem::path& weights,
                        std::stop_token stop = {},
                        const std::function<void(std::string)>& report_status = {});
        std::future<MogeInferResult> submitMoge(MogeInferRequest request);
        MogeInferResult inferMoge(MogeInferRequest request);

        void releaseSift();
        void releaseMoge();
        void releaseIdleResources();
        [[nodiscard]] SlamGpuServiceStats stats() const;
        void shutdown() noexcept;

    private:
        struct Impl;
        SlamGpuService();
        ~SlamGpuService();
        SlamGpuService(const SlamGpuService&) = delete;
        SlamGpuService& operator=(const SlamGpuService&) = delete;

        void releaseSiftLease() noexcept;
        void releaseMogeLease() noexcept;

        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::slam
