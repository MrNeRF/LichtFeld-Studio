/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "preprocessing/operator_view.hpp"
#include "rig_video.hpp"
#include "slam/capture_mask.hpp"
#include "slam/session.hpp"

#include <array>
#include <cstddef>
#include <functional>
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
        std::array<std::vector<CaptureMaskSpec::AutomaticMask>, 2> lenses;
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
    };

    // Resolves sorted, unique eligible (local_ordinal, local_timestamp) pairs bounded by
    // clip_first..clip_stop, segments, and max_frames.
    [[nodiscard]] std::vector<std::pair<uint64_t, double>> resolveOperatorMaskOrdinals(
        const OperatorMaskSpan& span, SourceFrameClock clock);

    // Selects up to max_probes distinct probe indices spanning eligible frames (empty if < 3).
    [[nodiscard]] std::vector<std::pair<uint64_t, double>> selectOperatorProbeOrdinals(
        std::span<const std::pair<uint64_t, double>> eligible, size_t max_probes = 24);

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

    // Finds the person carrying a dual-fisheye rig across the kept local segments of one clip and
    // tracks them through it. Never downloads weights and reports missing operator/weights/cancel as status.
    [[nodiscard]] OperatorMasks findOperatorMasks(
        const RigVideoOptions& reader, SourceFrameClock clock, const OperatorMaskSpan& span,
        std::array<bool, 2> lenses, std::stop_token stop,
        const std::function<void(double)>& progress = {});

} // namespace lfs::slam
