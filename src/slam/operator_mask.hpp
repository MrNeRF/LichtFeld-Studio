/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "preprocessing/operator_view.hpp"
#include "rig_video.hpp"
#include "slam/capture_mask.hpp"
#include "slam/session.hpp"
#include <io/capture_range.hpp>

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>

namespace lfs::slam {

    // Detector prompt for the operator: "person ." as BERT token ids with [CLS] and [SEP].
    inline constexpr std::array<int, 4> kPersonPhrase{101, 2711, 1012, 102};

    struct OperatorDetection {
        size_t probe = 0;
        unsigned lens = 0;
        preprocessing::OperatorView view;
        std::array<float, 4> box{}; // Pixels in the virtual view.
    };

    // Rig directions the operator occupies throughout a capture. The operator keeps its place on the rig
    // sphere while the rig moves; bystanders and statues sweep across it and never persist.
    class OperatorZone {
    public:
        OperatorZone() = default;
        OperatorZone(std::span<const OperatorDetection> detections, size_t probes);

        [[nodiscard]] bool empty() const noexcept { return directions_.empty(); }
        [[nodiscard]] bool accepts(const OperatorDetection& detection) const;
        // Number of zone directions inside a virtual view of one lens.
        [[nodiscard]] size_t coverage(unsigned lens, const preprocessing::OperatorView& view) const;
        // True when a kept/ignored lens mask (0 = ignored) covers part of the zone.
        [[nodiscard]] bool touches(unsigned lens, std::span<const uint8_t> keep, int width, int height) const;

    private:
        std::vector<std::array<float, 3>> directions_;
    };

    struct OperatorMasks {
        OperatorMaskStatus status = OperatorMaskStatus::NotFound;
        bool persistent_operator_confirmed = false;
        std::array<bool, 2> persistent_operator_confirmed_per_lens{false, false};
        std::array<std::vector<CaptureMaskSpec::AutomaticMask>, 2> lenses;
    };

    enum class OperatorMaskPhase : uint8_t {
        LoadingWeights,
        Locating,
        Tracking,
    };

    struct OperatorMaskProgress {
        OperatorMaskPhase phase = OperatorMaskPhase::LoadingWeights;
        double fraction = 0.0; // [0, 1] across this clip
        size_t completed = 0;  // probes completed (Locating) or lens-frames tracked (Tracking)
        size_t total = 0;      // total probes (Locating) or total lens-frames (Tracking)
        unsigned lens = 0;     // active lens index during Tracking
        uint64_t source_frame = 0;
        core::Tensor preview_left;       // optional compact CPU uint8 [H, W, 3] raw RGB preview
        core::Tensor preview_right;      // optional compact CPU uint8 [H, W, 3] raw RGB preview
        core::Tensor preview_mask_left;  // optional compact CPU uint8 [H, W] valid mask (255=keep, 0=masked)
        core::Tensor preview_mask_right; // optional compact CPU uint8 [H, W] valid mask (255=keep, 0=masked)
    };

    // Composes an optional CPU uint8 valid mask (255=keep, 0=masked) onto a compact RGB preview.
    [[nodiscard]] core::Tensor renderOperatorPreviewWithTint(
        const core::Tensor& rgb, const core::Tensor& valid_mask = {});

    // Merges an OperatorMaskProgress preview update into persistent dual-lens preview slots without
    // clearing the unaffected lens when only one side carries a frame. Returns true if any slot changed.
    bool mergeOperatorPreviewUpdate(core::Tensor& left, core::Tensor& right,
                                    core::Tensor& mask_left, core::Tensor& mask_right,
                                    const OperatorMaskProgress& update);

    struct OperatorWindowPreviewPair {
        core::Tensor preview_left;
        core::Tensor preview_right;
        core::Tensor mask_left;
        core::Tensor mask_right;
    };

    // Caches compact downscaled Lens 0 valid masks across a tracking window so Lens 1's pass emits
    // synchronized dual-lens previews with operator masks applied on both lenses simultaneously.
    class OperatorWindowPreviewCache {
    public:
        explicit OperatorWindowPreviewCache(size_t frame_count = 0) : lens0_masks_(frame_count) {}

        void reset(size_t frame_count) { lens0_masks_.assign(frame_count, {}); }
        [[nodiscard]] size_t size() const noexcept { return lens0_masks_.size(); }
        [[nodiscard]] bool hasAnyLens0Mask() const noexcept;
        [[nodiscard]] size_t lastLens0MaskedIndex(size_t fallback_index) const noexcept;

        void recordLens0Mask(size_t index, const core::Tensor& rgb_left, const core::Tensor& keep_left);

        [[nodiscard]] OperatorWindowPreviewPair buildPreview(
            size_t index, unsigned active_lens,
            const core::Tensor& rgb_left, const core::Tensor& rgb_right,
            const core::Tensor& active_keep = {}) const;

    private:
        std::vector<core::Tensor> lens0_masks_;
    };

    struct OperatorMaskSpan {
        uint64_t clip_first = 0;
        uint64_t clip_stop = std::numeric_limits<uint64_t>::max();
        std::vector<std::pair<double, double>> segments;
        size_t max_frames = 0;
        // Optional exact eligible local frame ordinals (relative to clip_first) and their
        // local timestamps on the reader clock. When populated, probing and tracking restrict
        // strictly to these ordinals instead of approximating budgets in seconds.
        std::vector<uint64_t> eligible_frames;
        std::vector<double> eligible_times;
        // True when eligible_times come from authoritative container presentation timestamps
        // (or explicit source frame times), enabling sub-millisecond timestamp matching on VFR clips.
        bool exact_timestamps = false;
    };

    struct RigClipTimelineInfo {
        double start_offset = 0.0;
        uint64_t start_frame = 0;
        double duration = 0.0;
        double fps = 30.0;
        uint64_t frame_count = 0;
        bool skip_mask_probe = false;
        // Optional per-clip local rig presentation timestamps (seconds, matching RigVideo::next).
        std::vector<double> frame_times;
    };

    enum class RigFrameDecision : uint8_t {
        Keep,
        Skip,
        SeekLocal,
        JumpClip,
        Stop,
    };

    struct RigFrameStepResult {
        RigFrameDecision decision = RigFrameDecision::Skip;
        size_t target_clip = 0;
        double target_clip_offset = 0.0;
        double seek_local_time = 0.0;
        double global_time = 0.0;
    };

    // Shared multi-clip temporal selection state machine used by both offline decoding and
    // operator-mask prepass planning so clip transitions (including fully excluded intermediate
    // clips), seek-induced cadence resets, density filters, and frame limits stay identical.
    struct RigClipSelectionState {
        std::vector<RigClipTimelineInfo> clips;
        io::CaptureRange range;
        std::vector<io::CaptureSpan> kept_segments;
        double total_duration = 0.0;
        double target_fps = 30.0;
        bool use_range = false;
        bool realtime = false;
        size_t maximum_frames = 0;

        size_t clip_index = 0;
        double active_clip_offset = 0.0;
        double local_next_time = 0.0;
        size_t density_clip_index = std::numeric_limits<size_t>::max();
        size_t density_kept_count = 0;
        bool density_has_kept_time = false;
        double density_last_kept_time = 0.0;
        bool has_emitted = false;
        double last_emitted_global_t = 0.0;
        size_t emitted_count = 0;

        void reset(std::vector<RigClipTimelineInfo> clip_list,
                   const io::CaptureRange& capture_range,
                   double total_dur,
                   double initial_seek_time,
                   double fps,
                   bool is_realtime,
                   size_t max_frames);

        [[nodiscard]] bool reachedLimit() const noexcept {
            return maximum_frames > 0 && emitted_count >= maximum_frames;
        }

        // Advance when the current clip reaches EOF. Returns false if decoding should stop.
        [[nodiscard]] bool advanceToNextClip();

        // Evaluate the next decoded frame at local_t in clip_index and update selection state.
        [[nodiscard]] RigFrameStepResult evaluateFrame(double local_t);
    };

    // Plans per-clip operator-mask spans using the shared RigClipSelectionState state machine.
    [[nodiscard]] std::vector<OperatorMaskSpan> planOperatorMaskSpans(
        std::span<const RigClipTimelineInfo> clips,
        const io::CaptureRange& range,
        double total_duration,
        double initial_seek_time,
        double target_fps,
        size_t maximum_frames,
        const std::vector<double>* source_frame_times = nullptr);

    // Resolves sorted, unique eligible (local_ordinal, local_timestamp) pairs bounded by
    // clip_first..clip_stop, segments, and max_frames.
    [[nodiscard]] std::vector<std::pair<uint64_t, double>> resolveOperatorMaskOrdinals(
        const OperatorMaskSpan& span, SourceFrameClock clock);

    // Selects up to max_probes distinct probe indices spanning eligible frames (empty if < 3).
    [[nodiscard]] std::vector<std::pair<uint64_t, double>> selectOperatorProbeOrdinals(
        std::span<const std::pair<uint64_t, double>> eligible, size_t max_probes = 24);

    // Plans operator tracking timestamps on `eligible` at the configured tracking cadence (~2 Hz),
    // filling between sparse video keyframes so 1-second GOPs do not collapse to 1 Hz.
    [[nodiscard]] std::vector<std::pair<uint64_t, double>> selectOperatorTrackingTargets(
        std::span<const std::pair<uint64_t, double>> eligible,
        std::span<const std::pair<double, double>> segments,
        std::span<const double> keyframes);

    // Advances reader to target_time. When exact_timestamps is true, reads paired frames from
    // the rig origin without an intermediate per-stream cutoff so skewed dual-stream pairs
    // cannot split, stopping at the first frame whose normalized nanosecond timestamp reaches
    // target_time.
    [[nodiscard]] bool decodeOperatorTargetFrame(
        RigVideo& video, double target_time, double min_margin,
        bool exact_timestamps, RigVideoFrame& out);

    // Validates a decoded observation strictly against clip bounds, kept temporal segments,
    // and the sorted eligible (local_ordinal, local_timestamp) set.
    [[nodiscard]] bool isOperatorObservationEligible(
        const OperatorMaskSpan& span,
        std::span<const std::pair<uint64_t, double>> eligible,
        SourceFrameClock clock,
        double timestamp,
        std::optional<uint64_t> reader_source_frame_index,
        uint64_t& out_global_ord);

    // Conservatively bit-packs a binary valid mask (0 = ignored/masked) into an AutomaticMask
    // clipped to the circular fisheye aperture.
    [[nodiscard]] CaptureMaskSpec::AutomaticMask packAutomaticMask(
        uint64_t frame, std::span<const uint8_t> keep, int width, int height,
        uint64_t clip_first = 0, uint64_t clip_stop = std::numeric_limits<uint64_t>::max(),
        uint64_t max_gap = 0);

    // One lazily loaded SAM per export. Different decoder threads may supply lenses concurrently.
    class OperatorMaskRefiner {
    public:
        explicit OperatorMaskRefiner(std::stop_token stop);
        ~OperatorMaskRefiner();
        [[nodiscard]] std::optional<CaptureMaskSpec::AutomaticMask> refine(
            uint64_t frame, const core::Tensor& prompt, const core::Tensor& rgb, std::stop_token stop);

    private:
        struct State;
        std::mutex mutex_;
        std::unique_ptr<State> state_;
    };

    // Finds the person carrying a dual-fisheye rig across the kept local segments of one clip and
    // tracks them through it. Never downloads weights and reports missing operator/weights/cancel as status.
    [[nodiscard]] OperatorMasks findOperatorMasks(
        const RigVideoOptions& reader, SourceFrameClock clock, const OperatorMaskSpan& span,
        std::array<bool, 2> lenses, std::stop_token stop,
        const std::function<void(const OperatorMaskProgress&)>& progress);

    [[nodiscard]] OperatorMasks findOperatorMasks(
        const RigVideoOptions& reader, SourceFrameClock clock, const OperatorMaskSpan& span,
        std::array<bool, 2> lenses, std::stop_token stop,
        const std::function<void(double)>& progress = {});

} // namespace lfs::slam
