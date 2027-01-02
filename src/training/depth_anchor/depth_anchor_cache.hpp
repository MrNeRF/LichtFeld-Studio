/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda/undistort/undistort.hpp"
#include "core/parameters.hpp"
#include "training/kernels/depth_loss.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lfs::core {
    class Camera;
    class Tensor;
} // namespace lfs::core

namespace lfs::training {

    using RawDepthAnchorMap = std::unordered_map<std::string, kernels::DepthAnchor>;

    // Identifies the geometry, camera data and depth files behind a cached fit.
    struct DepthAnchorFingerprint {
        std::uint64_t hash = 0;
        int version = 0;

        [[nodiscard]] bool operator==(const DepthAnchorFingerprint&) const = default;
    };

    // Robust per-camera affine fit of each depth prior against the point cloud.
    // The GPU projection runs serially on the calling thread; the CPU RANSAC
    // fits drain on a worker pool and overlap the next camera's depth decode.
    // Keyed by depthAnchorCameraKey; returns raw pre-aggregation anchors (both the
    // disparity and depth candidates), so the caller resolves the dataset prior.
    // The optional progress callback fires once per depth camera as it is
    // projected, with (done, total_depth_cameras).
    enum class DepthTargetAlignment {
        Skip,
        Identity,
        FittedAnchor,
    };

    // Determines how a depth target should be aligned against rendered depth:
    // - Projected LiDAR depth is already metric (Identity).
    // - Metric mode with an integer-encoded sidecar (quantization_step > 0, e.g.
    //   normalized 8/16-bit PNGs from DA3) cannot be interpreted as meters (Skip).
    // - Metric mode with float-encoded sidecars (quantization_step == 0, e.g.
    //   32-bit float TIFF in meters) uses Identity.
    // - SSI modes use the per-camera fitted affine anchor.
    [[nodiscard]] inline constexpr DepthTargetAlignment depth_target_alignment(
        const bool from_lidar,
        const bool metric_mode,
        const float quantization_step) noexcept {
        if (from_lidar)
            return DepthTargetAlignment::Identity;
        if (metric_mode)
            return quantization_step == 0.0f ? DepthTargetAlignment::Identity : DepthTargetAlignment::Skip;
        return DepthTargetAlignment::FittedAnchor;
    }

    // The camera's lens as the GPU projection models it; pinhole once undistortion is prepared.
    [[nodiscard]] kernels::DepthCameraProjection depth_camera_projection(const lfs::core::Camera& cam, bool native = true);
    [[nodiscard]] kernels::DepthCameraProjection photograph_projection(const lfs::core::Camera& cam);

    [[nodiscard]] std::optional<kernels::DepthRayGrid> depth_prior_ray_grid(
        const lfs::core::Camera& cam, int tile_x, int tile_y);

    // Mask filtering semantics applied when sampling depth priors for anchor calibration,
    // matching training's mask_policy.hpp contract.
    struct DepthAnchorMaskPolicy {
        lfs::core::param::MaskMode mode = lfs::core::param::MaskMode::Ignore;
        bool invert_masks = false;
        float mask_threshold = 0.5f;
        bool use_alpha_as_mask = false;
    };

    // Content-safe mask decoder shared by depth-anchor fitting and Step-0 volumetric TSDF:
    // decodes disk-backed explicit masks and RGBA alpha masks directly from disk (bypassing
    // CacheLoader's size+mtime cache) with Camera::mask_prior-identical quantization,
    // inversion order, undistortion, and already-resized in-memory mask preservation.
    [[nodiscard]] lfs::core::Tensor loadFreshCameraMaskForPrior(
        const lfs::core::Camera& cam,
        int resize_factor,
        int max_width,
        bool invert_mask,
        float mask_threshold,
        bool binarize_mask,
        bool apply_undistortion,
        lfs::core::MaskSampling sampling,
        bool use_alpha_as_mask);

    using DepthAnchorProgress = std::function<void(std::size_t done, std::size_t total)>;
    [[nodiscard]] std::string depthAnchorCameraKey(const lfs::core::Camera& camera);
    [[nodiscard]] RawDepthAnchorMap computeRawDepthAnchors(
        const lfs::core::Tensor& means,
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
        int resize_factor,
        int max_width,
        const DepthAnchorProgress& progress = {},
        bool native = true,
        const DepthAnchorMaskPolicy& mask_policy = {});

    // Fingerprints the fit's seed geometry, camera observations, intrinsics,
    // pose, mask policy, and depth-file metadata and content. Startup only: the cloud is
    // copied to the host once. Different cloud subsets conservatively miss.
    [[nodiscard]] std::uint64_t computeAnchorSeedFingerprint(const lfs::core::Tensor& means);
    [[nodiscard]] DepthAnchorFingerprint computeAnchorFingerprint(
        std::uint64_t seed_fingerprint,
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
        int resize_factor,
        int max_width,
        const DepthAnchorProgress& progress = {},
        bool native = true,
        const DepthAnchorMaskPolicy& mask_policy = {});

    [[nodiscard]] inline DepthAnchorFingerprint computeAnchorFingerprint(
        const std::uint64_t seed_fingerprint,
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
        const DepthAnchorProgress& progress = {}) {
        return computeAnchorFingerprint(seed_fingerprint, cameras, -1, 0, progress);
    }

    [[nodiscard]] inline DepthAnchorFingerprint computeAnchorFingerprint(
        const lfs::core::Tensor& means,
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
        const int resize_factor = -1,
        const int max_width = 0,
        const DepthAnchorMaskPolicy& mask_policy = {}) {
        return computeAnchorFingerprint(
            computeAnchorSeedFingerprint(means), cameras, resize_factor, max_width, {}, true, mask_policy);
    }

    // Sidecar lives next to the depth priors it aligns: derived from the shared
    // parent of the cameras' depth paths (handles depth/ vs depths/). Empty when
    // no camera carries a depth path.
    [[nodiscard]] std::filesystem::path depthAnchorSidecarPath(
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras);

    bool writeDepthAnchorSidecar(
        const std::filesystem::path& path,
        const RawDepthAnchorMap& anchors,
        const DepthAnchorFingerprint& fingerprint);

    [[nodiscard]] std::expected<RawDepthAnchorMap, std::string_view> readDepthAnchorSidecar(
        const std::filesystem::path& path,
        const DepthAnchorFingerprint& expected);

} // namespace lfs::training
