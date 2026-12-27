/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "features.hpp"
#include "tensor_sift.hpp"

#include <core/tensor.hpp>

#include <array>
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
        size_t active_depth_leases = 0;
        size_t sift_instances_allocated = 0;
        size_t sift_requests_served = 0;
        size_t sift_batches_served = 0;
        size_t depth_instances_allocated = 0;
        size_t depth_requests_served = 0;
        size_t depth_batches_served = 0;
        bool sift_loaded = false;
        bool depth_loaded = false;
    };

    struct SiftExtractRequest {
        core::Tensor rgb; // [H, W, 3] RGB or [H, W] uint8 grayscale, CPU or CUDA.
        bool canonical_order = false;
        bool compute_hashes = false;
        bool allow_low_texture_boost = true;
        bool skip_physical_groups = false;
        std::optional<TrackingExtractConfig> config_override;
    };

    struct SiftExtractResult {
        std::vector<Keypoint> keypoints;
        DescriptorMatrix descriptors;
        SiftFingerprint fingerprint;
    };

    struct DepthInferRequest {
        std::filesystem::path weights;
        core::Tensor input_chw_f32; // [3, H, W] float32 in [0, 1], CPU or CUDA.
        int depth_tokens = 0;
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        bool compute_normal = true;
        bool allow_download = true;
        bool high_priority = false;
        std::stop_token stop;
        std::function<void(std::string)> report_status;
    };

    struct DepthInferResult {
        core::Tensor depth_cpu;  // [1, H, W] float32 metric/canonical depth.
        core::Tensor mask_cpu;   // [1, H, W] float32 non-sky validity mask [0, 1] (after edge suppression).
        core::Tensor sky_cpu;    // [1, H, W] float32 raw DA3 sky head response (before edge suppression), or invalid.
        core::Tensor normal_cpu; // [1, H, W, 3] float32 OpenCV camera-space unit normals.
        float metric_scale = 1.0f;
        float sky_threshold = 0.3f;
    };

    inline constexpr size_t kNeuralPlaceDescriptorDim = 1024;

    struct NeuralPlaceRequest {
        std::filesystem::path weights;
        core::Tensor rgb; // [H, W, 3] uint8 or [3, H, W] float32 in [0, 1], CPU or CUDA.
        int tokens = 256;
        bool extract_depth = false; // Also recover compact edge-filtered metric depth map (meters).
        float fx = 0.0f;            // Intrinsics at `rgb` resolution for DA3 metric depth scaling.
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        std::stop_token stop;
    };

    struct NeuralPlaceResult {
        std::array<float, kNeuralPlaceDescriptorDim> descriptor{};
        bool valid = false;
        int depth_w = 0;
        int depth_h = 0;
        float canonical_to_metric = 1.0f;
        int encoder_width = 0, encoder_height = 0;
        std::vector<float> depth_m; // [depth_h * depth_w] metric depth in meters (0 = invalid/edge/sky).
    };

    struct CalibProbeRequest {
        std::filesystem::path weights;
        std::vector<core::Tensor> rgb_frames; // Startup frames [3, H, W] float32 in [0, 1], CPU or CUDA.
        bool fix_principal_point = true;
        std::stop_token stop;
        std::function<void(std::string)> report_status;
    };

    struct CalibProbeResult {
        double focal_over_diag = 0.0; // Median f / hypot(w, h) across valid probe frames.
        double offset_x = 0.0;        // Shared principal point offset as a fraction of image width/height.
        double offset_y = 0.0;
        double radial_k1 = 0.0; // Optional Brown-Conrady k1 when radial fit strongly beats pinhole.
        bool has_radial_prior = false;
        double hfov_deg = 0.0;
        double vfov_deg = 0.0;
        double rms_angular_error_deg = 0.0;
        int views_used = 0;
        bool valid = false;
    };

    // Centralized process-wide GPU worker service for PopSIFT feature extraction,
    // DA3METRIC-LARGE dense depth/place inference, and AnyCalib startup intrinsics.
    // Serializes and micro-batches concurrent worker requests onto one shared
    // PopSIFT context and one shared DA3 model so sessions never duplicate VRAM.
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

        class DepthModelLease {
        public:
            DepthModelLease() = default;
            ~DepthModelLease();
            DepthModelLease(const DepthModelLease&) = delete;
            DepthModelLease& operator=(const DepthModelLease&) = delete;
            DepthModelLease(DepthModelLease&& other) noexcept;
            DepthModelLease& operator=(DepthModelLease&& other) noexcept;
            explicit operator bool() const noexcept { return owner_ != nullptr; }

        private:
            friend class SlamGpuService;
            explicit DepthModelLease(SlamGpuService* owner) noexcept : owner_(owner) {}
            SlamGpuService* owner_ = nullptr;
        };

        static SlamGpuService& instance();

        [[nodiscard]] SiftLease acquireSiftLease();
        [[nodiscard]] DepthModelLease acquireDepthLease();

        std::future<SiftExtractResult> submitSift(SiftExtractRequest request);
        SiftExtractResult extractSift(SiftExtractRequest request);
        std::vector<SiftExtractResult> extractSiftBatch(std::vector<SiftExtractRequest> requests);

        bool ensureDepthModel(const std::filesystem::path& weights,
                              std::stop_token stop = {},
                              const std::function<void(std::string)>& report_status = {});
        std::future<DepthInferResult> submitDepth(DepthInferRequest request);
        DepthInferResult inferDepth(DepthInferRequest request);
        std::future<NeuralPlaceResult> submitPlaceDescriptor(NeuralPlaceRequest request);
        NeuralPlaceResult extractPlaceDescriptor(NeuralPlaceRequest request);
        std::future<CalibProbeResult> submitCalibProbe(CalibProbeRequest request);
        CalibProbeResult estimateCalibration(CalibProbeRequest request);

        void releaseSift();
        void releaseDepthModel();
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
        void releaseDepthLease() noexcept;

        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::slam
