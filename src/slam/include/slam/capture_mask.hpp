/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <core/error.hpp>
#include <core/tensor.hpp>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lfs::slam {

    // Frame numbering of one clip on the capture timeline that CaptureMaskSpec is indexed by.
    struct SourceFrameClock {
        uint64_t start_frame = 0;
        double fps = 30.0;
        [[nodiscard]] uint64_t at(double local_seconds) const noexcept {
            return start_frame + static_cast<uint64_t>(std::max(0.0, std::round(local_seconds * fps)));
        }
    };

    enum class OperatorMaskStatus : uint8_t { Off,
                                              Masked,
                                              Partial,
                                              NotFound,
                                              MissingWeights,
                                              Failed,
                                              Cancelled };

    [[nodiscard]] constexpr const char* operatorMaskStatusName(const OperatorMaskStatus status) {
        switch (status) {
        case OperatorMaskStatus::Off:
            return "off";
        case OperatorMaskStatus::Masked:
            return "masked";
        case OperatorMaskStatus::Partial:
            return "partial";
        case OperatorMaskStatus::NotFound:
            return "not_found";
        case OperatorMaskStatus::MissingWeights:
            return "missing_weights";
        case OperatorMaskStatus::Failed:
            return "failed";
        case OperatorMaskStatus::Cancelled:
            return "cancelled";
        }
        return "off";
    }

    // Unified per-lens + per-frame valid-pixel mask stack shared across Stage 3 masking,
    // Stage 4 SLAM feature extraction/matching/colorization/BA, and Stage 5 dataset export.
    // Convention: 255 (nonzero) = valid pixel kept for tracking & training; 0 = masked/ignored.
    struct CaptureMaskSpec {
        bool enable_lens_circle = true;
        double lens_circle_radius_fraction = 0.455;
        // Optional per-lens circle radius fraction overrides (relative to min(width, height)).
        // When set for a lens, overrides lens_circle_radius_fraction so asymmetric lenses (e.g. SHARE C1)
        // preserve their exact calibrated aperture across live SIFT, colorization, Stage 4, and SAM 2.
        std::vector<std::optional<double>> per_lens_circle_radius_fraction;
        bool enable_rim_occluder = true;

        [[nodiscard]] double effectiveCircleRadiusFraction(const size_t lens,
                                                           const double default_fraction) const noexcept {
            if (lens < per_lens_circle_radius_fraction.size() && per_lens_circle_radius_fraction[lens].has_value())
                return *per_lens_circle_radius_fraction[lens];
            if (lens_circle_radius_fraction > 0.0 && std::abs(lens_circle_radius_fraction - 0.455) > 1e-6)
                return lens_circle_radius_fraction;
            return default_fraction > 0.0 ? default_fraction : lens_circle_radius_fraction;
        }

        void setLensCircleRadiusFraction(const size_t lens, const double fraction) {
            if (lens >= kMaxMaskLenses)
                return;
            if (per_lens_circle_radius_fraction.size() <= lens)
                per_lens_circle_radius_fraction.resize(lens + 1);
            per_lens_circle_radius_fraction[lens] = fraction;
        }

        static constexpr size_t kMaxMaskLenses = 32;

        // Static per-lens valid-pixel mask (CPU uint8 [H, W], 255=keep, 0=masked).
        // Applies to every frame of that lens (e.g. static brush paint over rig/hand/stick).
        // Default-sized to 2 for backward compatibility; grows up to kMaxMaskLenses for N-camera rigs.
        std::vector<core::Tensor> static_lens_valid_mask{2};

        // Static per-lens unmask mask (CPU uint8 [H, W], nonzero=explicitly erased across all frames).
        // Restores pixels masked by static/rim/tracked-SAM layers while preserving the optical base
        // lens circle, external file-backed static masks, and explicit per-frame painted masks.
        std::vector<core::Tensor> static_lens_unmask_mask{2};

        // External file-backed static lens mask (CPU uint8 [H, W], 255=keep, 0=masked).
        // Stored separately from static_lens_valid_mask so attaching a lens mask PNG does not
        // overwrite static brush paint or rim occluders, and per-frame brush erasers do not
        // erase the external lens mask.
        std::vector<core::Tensor> external_static_lens_valid_mask{2};
        // Additional additive external file-backed static lens mask layers per lens, retained at
        // their native resolution and resampled once at composition time so stacking is associative.
        std::vector<std::vector<core::Tensor>> extra_external_static_lens_masks{2};

        struct ClipMask {
            size_t lens;
            uint64_t first;
            uint64_t stop;
            core::Tensor valid;
        };
        std::vector<ClipMask> clip_masks;
        std::vector<ClipMask> clip_unmask_masks;

        // Per-lens, per-source-frame-index valid-pixel mask (CPU uint8 [H, W], 255=keep, 0=masked).
        // Combines tracked SAM 2 masks and per-frame brush touch-ups.
        struct FrameMask {
            core::Tensor valid;
            // An edited frame can already include the static contribution after erasing.
            bool replaces_static = false;
            // Keep the baked clip paint even when a separate lens mask is supplied.
            bool includes_edited_paint = false;
            // Apply valid on top of an existing disk-backed frame_mask_paths PNG
            // (used for explicit user paint/SAM edits; false for preview copies of disk SAM masks).
            bool apply_over_file_mask = false;
            // Optional per-frame explicit user erasure mask (CPU uint8 [H, W], nonzero = erased).
            core::Tensor unmask;
        };
        std::vector<std::unordered_map<uint64_t, FrameMask>> frame_valid_masks{2};

        [[nodiscard]] const core::Tensor* clipMask(size_t lens, uint64_t frame) const noexcept;
        [[nodiscard]] const core::Tensor* clipUnmaskMask(size_t lens, uint64_t frame) const noexcept;

        [[nodiscard]] const FrameMask* frameMask(size_t lens, uint64_t frame) const noexcept;

        // Optional disk-backed native-resolution PNG masks per source frame (255=keep, 0=masked),
        // e.g. written by mask_video_sequence so COLMAP export preserves full native edge sharpness.
        std::vector<std::unordered_map<uint64_t, std::filesystem::path>> frame_mask_paths{2};

        // Distinguishes a real operator detection from a propagation dropout (empty segmentation)
        // and an explicitly confirmed absence of any operator in this frame.
        enum class AutomaticMaskState : uint8_t {
            Detected = 0,
            EmptySegmentation = 1,
            ConfirmedAbsent = 2,
        };

        // Bit-packed kAutomaticSide^2 occluder mask of one source frame, bit set = masked.
        struct AutomaticMask {
            uint64_t frame = 0;
            std::vector<uint64_t> masked;
            uint64_t clip_first = 0;
            uint64_t clip_stop = std::numeric_limits<uint64_t>::max();
            // Maximum frame gap across which two adjacent samples may interpolate or extrapolate
            // (0 disables gap bounding for legacy direct test fixtures).
            uint64_t max_gap = 0;
            AutomaticMaskState state = AutomaticMaskState::Detected;
        };
        static constexpr int kAutomaticSide = 512;
        static constexpr size_t kAutomaticWords = size_t(kAutomaticSide) * kAutomaticSide / 64;
        // Automatic operator masks per lens, ascending by frame within each clip span.
        // User unmask layers restore pixels masked here.
        std::vector<std::vector<AutomaticMask>> automatic_masks{2};
        bool automatic_masks_partial = false;

        // Gravity-gated + persistent-operator-gated nadir fallback for one lens.
        // Active ONLY when both valid gravity and persistent operator detection are confirmed
        // (never on mounted rigs, vehicles, drones, room scans, or Tersus LiDAR captures).
        // Excludes the inner 10 deg around nadir (clipped to the lens aperture) and unions the
        // neighboring +/-2 automatic masks (same lens, same clip, bounded source-frame gap)
        // within 20 deg of nadir to recover clipped shoes/legs on exact frames.
        struct AutomaticNadirFallback {
            bool enabled = false;
            std::array<double, 3> nadir_camera{0.0, 1.0, 0.0};
            double inner_exclude_deg = 10.0;
            double temporal_union_deg = 20.0;
            // Optional per-clip source-frame spans [first, stop) where THIS lens confirmed persistent
            // operator detections. When non-empty, nadir fallback activates ONLY inside these spans.
            struct ClipSpan {
                uint64_t first = 0;
                uint64_t stop = std::numeric_limits<uint64_t>::max();
            };
            std::vector<ClipSpan> confirmed_clip_spans;
            // Precomputed kAutomaticSide^2 bitmasks (bit set = inside cone and inside lens aperture).
            std::vector<uint64_t> inner_mask;
            std::vector<uint64_t> temporal_zone_mask;
        };
        std::vector<AutomaticNadirFallback> automatic_nadir_fallback{2};

        // Configures gravity-gated + persistent-operator-gated nadir fallback using an equidistant
        // circular fisheye ray model clipped to the lens aperture. Does nothing unless BOTH
        // valid_gravity and persistent_operator_confirmed are true.
        void configureAutomaticNadirFallback(
            size_t lens,
            bool valid_gravity,
            bool persistent_operator_confirmed,
            const std::array<double, 3>& nadir_camera,
            double fov_degrees = 190.0,
            double cx_norm = 0.5,
            double cy_norm = 0.5,
            double radius_norm = 0.455,
            double inner_exclude_deg = 10.0,
            double temporal_union_deg = 20.0,
            const std::vector<AutomaticNadirFallback::ClipSpan>& confirmed_clip_spans = {});

        // Same as above, using an explicit calibrated lens unprojection callback (u_norm, v_norm) -> unit ray.
        void configureAutomaticNadirFallbackWithUnproject(
            size_t lens,
            bool valid_gravity,
            bool persistent_operator_confirmed,
            const std::array<double, 3>& nadir_camera,
            const std::function<bool(double, double, std::array<double, 3>&)>& unproject_ray,
            double cx_norm = 0.5,
            double cy_norm = 0.5,
            double radius_norm = 0.5,
            double inner_exclude_deg = 10.0,
            double temporal_union_deg = 20.0,
            const std::vector<AutomaticNadirFallback::ClipSpan>& confirmed_clip_spans = {});

        // Per-clip source-frame spans [first, stop) where fixed rig calibration swaps
        // calibrated lens 0 <-> lens 1 relative to source-stream order.
        struct LensSwapSpan {
            uint64_t first = 0;
            uint64_t stop = 0;
        };
        std::vector<LensSwapSpan> swapped_dual_lens_spans;
        // True when automatic_masks were generated directly in calibrated lens order.
        bool automatic_masks_in_calibrated_order = false;

        [[nodiscard]] size_t sourceLensFor(size_t lens, uint64_t source_frame_index) const noexcept;
        [[nodiscard]] size_t automaticLensFor(size_t lens, uint64_t source_frame_index) const noexcept;

        [[nodiscard]] CaptureMaskSpec clone() const;
        [[nodiscard]] std::shared_ptr<const CaptureMaskSpec> snapshot() const;
        [[nodiscard]] bool isFrozen() const noexcept { return frozen_; }
        void markFrozen() noexcept {
            native_cache_.entries = {};
            frozen_ = true;
        }

        void ensureLensCount(size_t n);
        bool setStaticLensMaskFromFile(size_t lens, const std::filesystem::path& image_path);
        // Combines another static mask file additively (pixel-wise min) onto `lens`.
        bool addStaticLensMaskFromFile(size_t lens, const std::filesystem::path& image_path);
        size_t loadFrameMasksFromDirectory(size_t lens, const std::filesystem::path& dir_path);

        [[nodiscard]] bool hasExternalMasksForLens(size_t lens) const noexcept;
        [[nodiscard]] bool hasExternalMasks() const noexcept;
        [[nodiscard]] bool hasAutomaticMasks() const noexcept;
        [[nodiscard]] bool hasFrameMask(size_t lens, uint64_t source_frame_index) const noexcept;
        [[nodiscard]] bool hasDynamicMaskForFrame(size_t lens, uint64_t source_frame_index) const noexcept;
        [[nodiscard]] bool hasStaticOverrideForLens(size_t src_lens) const noexcept;

        // Composes only the frame-independent static layers for `src_lens` (optical base_native_mask,
        // external static lens masks, and — unless overridden per-frame/per-clip — static brush paint/erase).
        // Returns an invalid tensor when no static mask layer applies.
        [[nodiscard]] core::Tensor composeStaticLensValidMask(
            size_t src_lens,
            int native_w,
            int native_h,
            const core::Tensor& base_native_mask) const;

        // A single, nearest tracked silhouette for export refinement. Empty for an
        // exact sample or a gap. Never use a union as a SAM prompt.
        [[nodiscard]] core::Tensor operatorPrompt(size_t lens, uint64_t frame) const;

        // Renders the clip-scoped, gap-bounded automatic operator mask for (lens, source_frame_index)
        // into a CPU uint8 [height, width] valid-pixel tensor (255 = keep, 0 = masked), or invalid if none.
        [[nodiscard]] core::Tensor renderAutomaticMask(size_t lens,
                                                       uint64_t source_frame_index,
                                                       int width,
                                                       int height) const;

        // Evaluates whether normalized image coordinate (u_norm, v_norm) in [0, 1]^2 is valid
        // across base_mask (if provided), static_lens_valid_mask[lens], and frame_valid_masks[lens][frame].
        // clearance_norm_px is expressed in the coordinate space of base_w (or 364 if base_w == 0).
        [[nodiscard]] bool isPixelValid(size_t lens,
                                        uint64_t source_frame_index,
                                        double u_norm,
                                        double v_norm,
                                        const uint8_t* base_mask = nullptr,
                                        int base_w = 0,
                                        int base_h = 0,
                                        int clearance_px = 0) const noexcept;

        // Composes base_lowres (size lw*lh, or empty for all-valid) with static and per-frame masks.
        [[nodiscard]] std::vector<uint8_t> composeLowresValidMask(
            size_t lens,
            uint64_t source_frame_index,
            int lw,
            int lh,
            const std::vector<uint8_t>& base_lowres) const;

        // Composes base_native_mask ([native_h, native_w] CPU uint8, or invalid for all-valid)
        // with static and per-frame masks (preferring native-resolution frame_mask_paths if present).
        // Treat the result as immutable. Frozen snapshots share the last composition per lens.
        [[nodiscard]] core::Tensor composeNativeValidMask(
            size_t lens,
            uint64_t source_frame_index,
            int native_w,
            int native_h,
            const core::Tensor& base_native_mask,
            const AutomaticMask* refined = nullptr) const;

    private:
        struct NativeEntry;
        struct NativeCache {
            std::mutex mutex;
            std::array<std::shared_ptr<const NativeEntry>, kMaxMaskLenses> entries{};

            // Layer addresses identify overrides only within this revision.
            NativeCache() = default;
            NativeCache(const NativeCache&) noexcept {}
            NativeCache& operator=(const NativeCache&) noexcept {
                entries = {};
                return *this;
            }
        };
        mutable NativeCache native_cache_;
        bool frozen_ = false;
    };

    // Builds a CPU uint8 [height, width] circular fisheye valid mask (255 inside, 0 outside).
    [[nodiscard]] core::Tensor buildFisheyeCircleMask(int width,
                                                      int height,
                                                      double cx,
                                                      double cy,
                                                      double radius_fraction = 0.455);

    // Normalizes any valid 2D CPU uint8 tensor to contiguous binary 0/255 values.
    [[nodiscard]] core::Tensor normalizeBinaryMaskU8(const core::Tensor& mask);

    // Configuration for automatic dynamic-object and operator/tripod masking applied
    // before SLAM feature extraction and depth fusion.
    struct AutoMaskOptions {
        bool enable_static_operator_tripod = true;
        bool enable_dynamic_motion = true;
        int work_width = 160;
        int work_height = 90;
        size_t static_warmup_frames = 8;
        float static_std_threshold = 4.5f; // Grayscale temporal std cutoff for camera-attached static occluders.
        float nadir_band_fraction = 0.42f; // Bottom vertical band where static operator/tripod may anchor.
        float motion_residual_threshold = 24.0f;
        float min_blob_fraction = 0.004f;  // Minimum connected moving blob area fraction to mask.
        float max_masked_fraction = 0.40f; // Safety guard against masking whole-frame exposure/static camera.
        int dilation_radius = 2;           // Low-res dilation safety halo around masked blobs.
    };

    // Detects a camera-attached static operator/tripod/selfie-stick silhouette anchored to the
    // bottom/nadir border across a sequence of RGB frames. Returns a CPU uint8 [mask_h, mask_w]
    // valid-pixel mask (255 = valid scene, 0 = masked occluder), or invalid tensor if none detected.
    [[nodiscard]] core::Tensor detectStaticOperatorTripodMask(
        const std::vector<core::Tensor>& frames_rgb_u8,
        const AutoMaskOptions& options = {});

    // Detects moving foreground objects between two consecutive RGB frames using ego-motion-
    // compensated block residual + morphological connected-component filtering. Returns a CPU
    // uint8 [mask_h, mask_w] valid-pixel mask (255 = static scene, 0 = dynamic foreground), or
    // invalid tensor if no significant dynamic region is detected.
    [[nodiscard]] core::Tensor detectDynamicMotionMask(
        const core::Tensor& prev_rgb_u8,
        const core::Tensor& curr_rgb_u8,
        const AutoMaskOptions& options = {});

    // Stateful online masker maintaining per-lens previous frames and static operator/tripod
    // accumulators to synthesize valid-pixel masks before tracking and depth fusion.
    class AutoDynamicMasker {
    public:
        explicit AutoDynamicMasker(AutoMaskOptions options = {});

        // Synthesizes automatic static-occluder + dynamic-object valid mask for `rgb_u8` and
        // composes (logical AND) with `existing_valid_mask` (if valid) at native image resolution.
        [[nodiscard]] core::Tensor processFrame(size_t lens,
                                                const core::Tensor& rgb_u8,
                                                const core::Tensor& existing_valid_mask = {},
                                                core::Tensor* automatic_only = nullptr);

        void reset();

    private:
        struct LensState {
            std::vector<uint8_t> prev_gray;
            std::vector<std::vector<uint8_t>> warmup_grays;
            core::Tensor cached_static_mask;
            size_t static_warmup_attempts = 0;
            bool static_evaluated = false;
        };
        AutoMaskOptions options_;
        std::vector<LensState> lenses_;
    };

    // Resolves a CLI --camera-mask selector against the active SLAM capture layout.
    [[nodiscard]] lfs::Result<size_t> resolveSlamCameraMaskTarget(
        std::string_view camera,
        size_t lens_count,
        std::span<const std::string> lens_names = {},
        std::span<const std::filesystem::path> lens_paths = {});

    // Loads an external mask image from disk as a CPU uint8 [H, W] valid-pixel tensor (255=valid, 0=masked).
    [[nodiscard]] std::optional<core::Tensor> loadExternalBinaryMaskU8(const std::filesystem::path& image_path);

    // Detects the clean photometric circular aperture radius (in pixels of `rgb_hwc`, CPU uint8 [H, W, 3])
    // around `(cx, cy)` when all 4 corners are dark. Rejects mechanical dark optical bezels / severe
    // vignette rims where outer radial luminance collapses relative to the inner annulus.
    [[nodiscard]] std::optional<double> detectPhotometricFisheyeApertureRadius(
        const uint8_t* rgb_hwc,
        int width,
        int height,
        double cx,
        double cy,
        double inset_fraction = 0.012);

} // namespace lfs::slam
