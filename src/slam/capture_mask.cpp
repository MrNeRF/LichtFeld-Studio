/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "slam/capture_mask.hpp"

#include "image_sequence.hpp"

#include <core/image_io.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <core/slam_capture_path.hpp>
#include <core/tensor_spatial_ops.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <numbers>

namespace lfs::slam {
    namespace {
        [[nodiscard]] bool isValidCpuMaskU8(const core::Tensor& t) noexcept {
            return t.is_valid() && t.device() == core::Device::CPU &&
                   t.dtype() == core::DataType::UInt8 && t.ndim() == 2 &&
                   t.is_contiguous() && t.shape()[0] > 0 && t.shape()[1] > 0;
        }

        [[nodiscard]] bool sampleTensorMaskClear(const core::Tensor& mask,
                                                 const double u_norm,
                                                 const double v_norm,
                                                 const int ref_dim,
                                                 const int clearance_px) noexcept {
            if (!isValidCpuMaskU8(mask))
                return true;
            const int mh = static_cast<int>(mask.shape()[0]);
            const int mw = static_cast<int>(mask.shape()[1]);
            const int mx = std::clamp(static_cast<int>(std::lround(u_norm * double(mw) - 0.5)), 0, mw - 1);
            const int my = std::clamp(static_cast<int>(std::lround(v_norm * double(mh) - 0.5)), 0, mh - 1);
            const int r = (clearance_px > 0 && ref_dim > 0)
                              ? std::max(0, static_cast<int>(std::lround(double(clearance_px) * double(mw) / double(ref_dim))))
                              : 0;
            return maskSquareClear(mask.ptr<uint8_t>(), mw, mh, mx, my, r);
        }

        void applyMaskAndNearest(uint8_t* dst, const int dw, const int dh,
                                 const uint8_t* src, const int sw, const int sh) noexcept {
            if (!dst || !src || dw <= 0 || dh <= 0 || sw <= 0 || sh <= 0)
                return;
            if (dw == sw && dh == sh) {
                const size_t n = static_cast<size_t>(dw) * static_cast<size_t>(dh);
                for (size_t i = 0; i < n; ++i) {
                    if (src[i] == 0)
                        dst[i] = 0;
                }
                return;
            }
            const double sx = double(sw) / double(dw);
            const double sy = double(sh) / double(dh);
            for (int y = 0; y < dh; ++y) {
                const int sy_i = std::clamp(static_cast<int>(y * sy), 0, sh - 1);
                const uint8_t* srow = src + static_cast<size_t>(sy_i) * static_cast<size_t>(sw);
                uint8_t* drow = dst + static_cast<size_t>(y) * static_cast<size_t>(dw);
                for (int x = 0; x < dw; ++x) {
                    if (drow[x] == 0)
                        continue;
                    const int sx_i = std::clamp(static_cast<int>(x * sx), 0, sw - 1);
                    if (srow[sx_i] == 0)
                        drow[x] = 0;
                }
            }
        }

        struct AutomaticWindow {
            std::array<const uint64_t*, 2> base{nullptr, nullptr};
            std::array<const uint64_t*, 5> nadir_neighbors{nullptr, nullptr, nullptr, nullptr, nullptr};
            size_t nadir_neighbor_count = 0;
            const uint64_t* nadir_inner = nullptr;
            const uint64_t* nadir_temporal_zone = nullptr;

            [[nodiscard]] bool active() const noexcept {
                return base[0] != nullptr || nadir_inner != nullptr ||
                       (nadir_temporal_zone != nullptr && nadir_neighbor_count > 0);
            }

            [[nodiscard]] uint64_t effectiveWord(const size_t word) const noexcept {
                uint64_t bits = 0;
                if (base[0])
                    bits |= base[0][word];
                if (base[1])
                    bits |= base[1][word];
                if (nadir_inner)
                    bits |= nadir_inner[word];
                if (nadir_temporal_zone && nadir_neighbor_count > 0) {
                    uint64_t nbr = 0;
                    for (size_t k = 0; k < nadir_neighbor_count; ++k)
                        nbr |= nadir_neighbors[k][word];
                    bits |= (nbr & nadir_temporal_zone[word]);
                }
                return bits;
            }

            bool operator==(const AutomaticWindow&) const = default;
        };

        [[nodiscard]] bool inClipSpan(const CaptureMaskSpec::AutomaticMask& entry, const uint64_t frame) noexcept {
            return entry.clip_first <= frame && frame < entry.clip_stop;
        }

        [[nodiscard]] bool sameClipSpan(const CaptureMaskSpec::AutomaticMask& a,
                                        const CaptureMaskSpec::AutomaticMask& b) noexcept {
            return a.clip_first == b.clip_first && a.clip_stop == b.clip_stop;
        }

        [[nodiscard]] bool withinGap(const uint64_t frame_a, const uint64_t frame_b,
                                     const uint64_t gap_a, const uint64_t gap_b) noexcept {
            const uint64_t limit = std::max(gap_a, gap_b);
            if (limit == 0)
                return true;
            const uint64_t dist = frame_a >= frame_b ? (frame_a - frame_b) : (frame_b - frame_a);
            return dist <= limit;
        }

        // The clip-scoped, gap-bounded entries around `frame` (for operator mask prompt lookup).
        [[nodiscard]] std::array<const CaptureMaskSpec::AutomaticMask*, 2> automaticSamples(const CaptureMaskSpec& spec, const size_t lens,
                                                                                            const uint64_t frame) noexcept {
            if (lens >= spec.automatic_masks.size() || spec.automatic_masks[lens].empty())
                return {};
            const auto& masks = spec.automatic_masks[lens];
            const auto after = std::ranges::lower_bound(masks, frame, {}, &CaptureMaskSpec::AutomaticMask::frame);
            const CaptureMaskSpec::AutomaticMask* upper =
                (after != masks.end() && inClipSpan(*after, frame)) ? &*after : nullptr;
            const CaptureMaskSpec::AutomaticMask* lower =
                (after != masks.begin() && inClipSpan(*std::prev(after), frame)) ? &*std::prev(after) : nullptr;
            if (!lower && !upper)
                return {};
            if (upper && upper->frame == frame) {
                if (upper->state == CaptureMaskSpec::AutomaticMaskState::ConfirmedAbsent)
                    return {};
                if (upper->state == CaptureMaskSpec::AutomaticMaskState::Detected &&
                    upper->masked.size() == CaptureMaskSpec::kAutomaticWords) {
                    return {upper, upper};
                }
            }
            const auto usable = [](const CaptureMaskSpec::AutomaticMask* m) {
                return m && m->state == CaptureMaskSpec::AutomaticMaskState::Detected &&
                       m->masked.size() == CaptureMaskSpec::kAutomaticWords;
            };
            if (!usable(lower))
                lower = nullptr;
            if (!usable(upper))
                upper = nullptr;
            if (!lower && !upper)
                return {};
            if (lower && upper) {
                const uint64_t limit = std::max(lower->max_gap, upper->max_gap);
                if (limit == 0 || upper->frame - lower->frame <= limit)
                    return {lower, upper};
                const uint64_t half = limit / 2;
                if (frame - lower->frame <= half)
                    return {lower, lower};
                if (upper->frame - frame <= half)
                    return {upper, upper};
                return {};
            }
            const auto* nearest = lower ? lower : upper;
            const uint64_t dist = lower ? (frame - lower->frame) : (upper->frame - frame);
            if (nearest->max_gap > 0 && dist > nearest->max_gap)
                return {};
            return {nearest, nearest};
        }

        // Clip-scoped, gap-bounded automatic mask window around `frame`, plus optional gravity-gated
        // + persistent-operator-gated nadir exclusion (inner 10 deg) and +/-2 temporal union (within 20 deg).
        [[nodiscard]] AutomaticWindow automaticWindow(const CaptureMaskSpec& spec, const size_t lens,
                                                      const uint64_t frame) noexcept {
            AutomaticWindow out;
            if (lens >= spec.automatic_masks.size() || spec.automatic_masks[lens].empty())
                return out;
            const auto& masks = spec.automatic_masks[lens];
            const auto after = std::ranges::lower_bound(masks, frame, {}, &CaptureMaskSpec::AutomaticMask::frame);
            const ptrdiff_t n = static_cast<ptrdiff_t>(masks.size());
            const ptrdiff_t upper_idx =
                (after != masks.end() && inClipSpan(*after, frame)) ? std::distance(masks.begin(), after) : -1;
            const ptrdiff_t lower_idx =
                (after != masks.begin() && inClipSpan(*std::prev(after), frame))
                    ? std::distance(masks.begin(), std::prev(after))
                    : -1;
            if (lower_idx < 0 && upper_idx < 0)
                return out;

            const bool exact_match = (upper_idx >= 0 && masks[size_t(upper_idx)].frame == frame);
            if (exact_match && masks[size_t(upper_idx)].state == CaptureMaskSpec::AutomaticMaskState::ConfirmedAbsent) {
                // Explicitly confirmed operator absence on this frame: never synthesize a mask.
                return out;
            }

            const auto& clip_ref = (upper_idx >= 0) ? masks[size_t(upper_idx)] : masks[size_t(lower_idx)];

            auto find_valid_left = [&](ptrdiff_t start_idx) -> ptrdiff_t {
                for (ptrdiff_t idx = start_idx; idx >= 0; --idx) {
                    const auto& m = masks[size_t(idx)];
                    if (!sameClipSpan(m, clip_ref) || !inClipSpan(m, frame))
                        break;
                    if (m.state == CaptureMaskSpec::AutomaticMaskState::ConfirmedAbsent)
                        return -1;
                    if (m.state == CaptureMaskSpec::AutomaticMaskState::Detected &&
                        m.masked.size() == CaptureMaskSpec::kAutomaticWords) {
                        return idx;
                    }
                }
                return -1;
            };
            auto find_valid_right = [&](ptrdiff_t start_idx) -> ptrdiff_t {
                for (ptrdiff_t idx = start_idx; idx < n; ++idx) {
                    const auto& m = masks[size_t(idx)];
                    if (!sameClipSpan(m, clip_ref) || !inClipSpan(m, frame))
                        break;
                    if (m.state == CaptureMaskSpec::AutomaticMaskState::ConfirmedAbsent)
                        return -1;
                    if (m.state == CaptureMaskSpec::AutomaticMaskState::Detected &&
                        m.masked.size() == CaptureMaskSpec::kAutomaticWords) {
                        return idx;
                    }
                }
                return -1;
            };

            const bool exact_empty_seg =
                exact_match && masks[size_t(upper_idx)].state == CaptureMaskSpec::AutomaticMaskState::EmptySegmentation;

            if (exact_match && !exact_empty_seg) {
                assert(masks[size_t(upper_idx)].masked.size() == CaptureMaskSpec::kAutomaticWords);
                out.base = {masks[size_t(upper_idx)].masked.data(), masks[size_t(upper_idx)].masked.data()};
            } else {
                const ptrdiff_t left_i = find_valid_left(lower_idx);
                const ptrdiff_t right_i = find_valid_right(exact_empty_seg ? (upper_idx + 1) : upper_idx);
                if (left_i >= 0 && right_i >= 0) {
                    const auto& lower = masks[size_t(left_i)];
                    const auto& upper = masks[size_t(right_i)];
                    const uint64_t limit = std::max(lower.max_gap, upper.max_gap);
                    // Bridging an exact empty-segmentation dropout spans two adjacent hops.
                    const uint64_t span_limit = exact_empty_seg ? (limit > 0 ? limit * 2 : 0) : limit;
                    if (span_limit == 0 || upper.frame - lower.frame <= span_limit) {
                        out.base = {lower.masked.data(), upper.masked.data()};
                    } else {
                        const uint64_t half = span_limit / 2;
                        if (frame - lower.frame <= half)
                            out.base = {lower.masked.data(), lower.masked.data()};
                        else if (upper.frame - frame <= half)
                            out.base = {upper.masked.data(), upper.masked.data()};
                    }
                } else if (left_i >= 0 || right_i >= 0) {
                    const auto& nearest = masks[size_t(left_i >= 0 ? left_i : right_i)];
                    const uint64_t dist =
                        (left_i >= 0) ? (frame - nearest.frame) : (nearest.frame - frame);
                    if (nearest.max_gap == 0 || dist <= nearest.max_gap)
                        out.base = {nearest.masked.data(), nearest.masked.data()};
                }
            }

            if (!out.base[0] && !exact_empty_seg)
                return out;

            // Attach gravity-gated + persistent-operator-gated nadir fallback when enabled for this lens
            // AND (when clip spans are declared) this frame falls inside a clip where THIS lens confirmed
            // persistent operator detections.
            if (lens < spec.automatic_nadir_fallback.size()) {
                const auto& nadir = spec.automatic_nadir_fallback[lens];
                const bool clip_confirmed =
                    nadir.confirmed_clip_spans.empty() ||
                    std::ranges::any_of(nadir.confirmed_clip_spans, [&](const auto& sp) {
                        return sp.first <= frame && frame < sp.stop;
                    });
                if (nadir.enabled && clip_confirmed &&
                    nadir.inner_mask.size() == CaptureMaskSpec::kAutomaticWords &&
                    nadir.temporal_zone_mask.size() == CaptureMaskSpec::kAutomaticWords) {
                    bool clip_has_coverage = (out.base[0] != nullptr);
                    if (!clip_has_coverage && exact_empty_seg) {
                        const auto& cur = masks[size_t(upper_idx)];
                        clip_has_coverage =
                            (lower_idx >= 0 && sameClipSpan(masks[size_t(lower_idx)], cur) &&
                             withinGap(frame, masks[size_t(lower_idx)].frame, cur.max_gap, masks[size_t(lower_idx)].max_gap)) ||
                            (upper_idx + 1 < n && sameClipSpan(masks[size_t(upper_idx + 1)], cur) &&
                             withinGap(frame, masks[size_t(upper_idx + 1)].frame, cur.max_gap, masks[size_t(upper_idx + 1)].max_gap));
                    }
                    if (clip_has_coverage) {
                        out.nadir_inner = nadir.inner_mask.data();
                        out.nadir_temporal_zone = nadir.temporal_zone_mask.data();

                        auto add_neighbor = [&](const uint64_t* words) {
                            if (!words || out.nadir_neighbor_count >= out.nadir_neighbors.size())
                                return;
                            for (size_t k = 0; k < out.nadir_neighbor_count; ++k) {
                                if (out.nadir_neighbors[k] == words)
                                    return;
                            }
                            out.nadir_neighbors[out.nadir_neighbor_count++] = words;
                        };

                        if (exact_match && !exact_empty_seg)
                            add_neighbor(masks[size_t(upper_idx)].masked.data());

                        // Collect up to 2 preceding neighbors within the same clip and step-gap bound.
                        uint64_t prev_frame = frame;
                        uint64_t prev_gap = exact_match ? masks[size_t(upper_idx)].max_gap : clip_ref.max_gap;
                        size_t left_added = 0;
                        for (ptrdiff_t idx = lower_idx; idx >= 0 && left_added < 2; --idx) {
                            const auto& m = masks[size_t(idx)];
                            if (!sameClipSpan(m, clip_ref) || !inClipSpan(m, frame))
                                break;
                            if (m.state == CaptureMaskSpec::AutomaticMaskState::ConfirmedAbsent)
                                break;
                            if (!withinGap(prev_frame, m.frame, prev_gap, m.max_gap))
                                break;
                            prev_frame = m.frame;
                            prev_gap = m.max_gap;
                            if (m.state == CaptureMaskSpec::AutomaticMaskState::Detected &&
                                m.masked.size() == CaptureMaskSpec::kAutomaticWords) {
                                add_neighbor(m.masked.data());
                                ++left_added;
                            }
                        }

                        // Collect up to 2 succeeding neighbors within the same clip and step-gap bound.
                        uint64_t next_frame = frame;
                        uint64_t next_gap = exact_match ? masks[size_t(upper_idx)].max_gap : clip_ref.max_gap;
                        size_t right_added = 0;
                        const ptrdiff_t start_right = exact_match ? (upper_idx + 1) : upper_idx;
                        for (ptrdiff_t idx = start_right; idx >= 0 && idx < n && right_added < 2; ++idx) {
                            const auto& m = masks[size_t(idx)];
                            if (!sameClipSpan(m, clip_ref) || !inClipSpan(m, frame))
                                break;
                            if (m.state == CaptureMaskSpec::AutomaticMaskState::ConfirmedAbsent)
                                break;
                            if (!withinGap(m.frame, next_frame, m.max_gap, next_gap))
                                break;
                            next_frame = m.frame;
                            next_gap = m.max_gap;
                            if (m.state == CaptureMaskSpec::AutomaticMaskState::Detected &&
                                m.masked.size() == CaptureMaskSpec::kAutomaticWords) {
                                add_neighbor(m.masked.data());
                                ++right_added;
                            }
                        }
                    }
                }
            }
            return out;
        }

        [[nodiscard]] bool automaticMasked(const AutomaticWindow& win, const int x, const int y) noexcept {
            const size_t bit = size_t(y) * CaptureMaskSpec::kAutomaticSide + size_t(x);
            return (win.effectiveWord(bit / 64) >> (bit % 64)) & 1u;
        }

        [[nodiscard]] bool automaticClear(const AutomaticWindow& win, const double u_norm, const double v_norm,
                                          const int ref_w, const int ref_h, const int clearance_px) noexcept {
            constexpr int side = CaptureMaskSpec::kAutomaticSide;
            const int cx = std::clamp(static_cast<int>(u_norm * side), 0, side - 1);
            const int cy = std::clamp(static_cast<int>(v_norm * side), 0, side - 1);
            const int rx = clearance_px > 0 && ref_w > 0
                               ? static_cast<int>(std::lround(double(clearance_px) * side / ref_w))
                               : 0;
            const int ry = clearance_px > 0 && ref_h > 0
                               ? static_cast<int>(std::lround(double(clearance_px) * side / ref_h))
                               : 0;
            for (int y = std::max(0, cy - ry); y <= std::min(side - 1, cy + ry); ++y)
                for (int x = std::max(0, cx - rx); x <= std::min(side - 1, cx + rx); ++x)
                    if (automaticMasked(win, x, y))
                        return false;
            return true;
        }

        void applyAutomaticMask(uint8_t* dst, const int width, const int height, const AutomaticWindow& win) {
            constexpr int side = CaptureMaskSpec::kAutomaticSide;
            static_assert(side % 64 == 0);
            // Invert the footprint test. A run of set cells [a,b) overlaps
            // exactly [floor(a*w/side),ceil(b*w/side)) destination columns.
            std::array<int, side + 1> left{}, right{};
            for (int x = 0; x <= side; ++x) {
                left[x] = int(int64_t(x) * width / side);
                right[x] = int((int64_t(x) * width + side - 1) / side);
            }
            for (int y = 0; y < side; ++y) {
                const int top = int(int64_t(y) * height / side);
                const int bottom = int((int64_t(y + 1) * height + side - 1) / side);
                for (int x = 0; x < side; x += 64) {
                    const size_t word = size_t(y * side + x) / 64;
                    uint64_t bits = win.effectiveWord(word);
                    while (bits) {
                        const int start = std::countr_zero(bits);
                        const int stop = start + std::countr_one(bits >> start);
                        const int begin = left[x + start], end = right[x + stop];
                        for (int row = top; row < bottom; ++row)
                            std::memset(dst + size_t(row) * width + begin, 0, size_t(end - begin));
                        bits = stop == 64 ? 0 : bits & (~uint64_t{0} << stop);
                    }
                }
            }
        }

        void applyUnmaskNearest(uint8_t* dst, const uint8_t* floor_mask, const int dw, const int dh,
                                const uint8_t* unmask, const int sw, const int sh) noexcept {
            if (!dst || !floor_mask || !unmask || dw <= 0 || dh <= 0 || sw <= 0 || sh <= 0)
                return;
            if (dw == sw && dh == sh) {
                const size_t n = static_cast<size_t>(dw) * static_cast<size_t>(dh);
                for (size_t i = 0; i < n; ++i) {
                    if (unmask[i] != 0)
                        dst[i] = floor_mask[i];
                }
                return;
            }
            const double sx = double(sw) / double(dw);
            const double sy = double(sh) / double(dh);
            for (int y = 0; y < dh; ++y) {
                const int sy_i = std::clamp(static_cast<int>(y * sy), 0, sh - 1);
                const uint8_t* urow = unmask + static_cast<size_t>(sy_i) * static_cast<size_t>(sw);
                const uint8_t* frow = floor_mask + static_cast<size_t>(y) * static_cast<size_t>(dw);
                uint8_t* drow = dst + static_cast<size_t>(y) * static_cast<size_t>(dw);
                for (int x = 0; x < dw; ++x) {
                    const int sx_i = std::clamp(static_cast<int>(x * sx), 0, sw - 1);
                    if (urow[sx_i] != 0)
                        drow[x] = frow[x];
                }
            }
        }
    } // namespace

    std::optional<core::Tensor> loadExternalBinaryMaskU8(const std::filesystem::path& image_path) {
        if (image_path.empty())
            return std::nullopt;
        std::error_code ec;
        if (!core::native_fs::is_regular_file(image_path, ec))
            return std::nullopt;
        try {
            auto [raw, mw, mh, mc] = core::load_image(image_path);
            const std::unique_ptr<unsigned char, decltype(&core::free_image)> pixels(raw, core::free_image);
            if (!raw || mw <= 0 || mh <= 0 || mc < 1)
                return std::nullopt;
            auto mask = core::Tensor::empty({static_cast<size_t>(mh), static_cast<size_t>(mw)},
                                            core::Device::CPU, core::DataType::UInt8);
            uint8_t* dst = mask.ptr<uint8_t>();
            const size_t n = static_cast<size_t>(mw) * static_cast<size_t>(mh);
            for (size_t i = 0; i < n; ++i) {
                const size_t base = i * static_cast<size_t>(mc);
                const uint8_t luma =
                    mc >= 3 ? static_cast<uint8_t>(
                                  (77 * static_cast<int>(raw[base]) + 150 * static_cast<int>(raw[base + 1]) +
                                   29 * static_cast<int>(raw[base + 2])) >>
                                  8)
                            : raw[base];
                dst[i] = luma > 127 ? 255 : 0;
            }
            return mask;
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): corrupt/unreadable external mask image is ignored safely
            return std::nullopt;
        }
    }

    CaptureMaskSpec CaptureMaskSpec::clone() const {
        CaptureMaskSpec copy;
        copy.enable_lens_circle = enable_lens_circle;
        copy.lens_circle_radius_fraction = lens_circle_radius_fraction;
        copy.per_lens_circle_radius_fraction = per_lens_circle_radius_fraction;
        copy.enable_rim_occluder = enable_rim_occluder;
        auto clone_tensor = [](const core::Tensor& t) -> core::Tensor {
            return isValidCpuMaskU8(t) ? t.contiguous().clone() : core::Tensor{};
        };
        copy.static_lens_valid_mask.resize(static_lens_valid_mask.size());
        for (size_t i = 0; i < static_lens_valid_mask.size(); ++i)
            copy.static_lens_valid_mask[i] = clone_tensor(static_lens_valid_mask[i]);
        copy.static_lens_unmask_mask.resize(static_lens_unmask_mask.size());
        for (size_t i = 0; i < static_lens_unmask_mask.size(); ++i)
            copy.static_lens_unmask_mask[i] = clone_tensor(static_lens_unmask_mask[i]);
        copy.external_static_lens_valid_mask.resize(external_static_lens_valid_mask.size());
        for (size_t i = 0; i < external_static_lens_valid_mask.size(); ++i)
            copy.external_static_lens_valid_mask[i] = clone_tensor(external_static_lens_valid_mask[i]);
        copy.extra_external_static_lens_masks.resize(extra_external_static_lens_masks.size());
        for (size_t i = 0; i < extra_external_static_lens_masks.size(); ++i) {
            copy.extra_external_static_lens_masks[i].reserve(extra_external_static_lens_masks[i].size());
            for (const auto& layer : extra_external_static_lens_masks[i])
                copy.extra_external_static_lens_masks[i].push_back(clone_tensor(layer));
        }
        copy.clip_masks.reserve(clip_masks.size());
        for (const auto& cm : clip_masks)
            copy.clip_masks.push_back({cm.lens, cm.first, cm.stop, clone_tensor(cm.valid)});
        copy.clip_unmask_masks.reserve(clip_unmask_masks.size());
        for (const auto& cm : clip_unmask_masks)
            copy.clip_unmask_masks.push_back({cm.lens, cm.first, cm.stop, clone_tensor(cm.valid)});
        copy.frame_valid_masks.resize(frame_valid_masks.size());
        for (size_t i = 0; i < frame_valid_masks.size(); ++i) {
            copy.frame_valid_masks[i].reserve(frame_valid_masks[i].size());
            for (const auto& [frame_idx, fm] : frame_valid_masks[i]) {
                copy.frame_valid_masks[i].emplace(
                    frame_idx,
                    FrameMask{clone_tensor(fm.valid),
                              fm.replaces_static, fm.includes_edited_paint, fm.apply_over_file_mask,
                              clone_tensor(fm.unmask)});
            }
        }
        copy.frame_mask_paths = frame_mask_paths;
        copy.automatic_masks = automatic_masks;
        copy.automatic_masks_partial = automatic_masks_partial;
        copy.automatic_nadir_fallback = automatic_nadir_fallback;
        copy.swapped_dual_lens_spans = swapped_dual_lens_spans;
        copy.automatic_masks_in_calibrated_order = automatic_masks_in_calibrated_order;
        copy.frozen_ = false;
        return copy;
    }

    std::shared_ptr<const CaptureMaskSpec> CaptureMaskSpec::snapshot() const {
        auto frozen = std::make_shared<CaptureMaskSpec>(clone());
        frozen->markFrozen();
        return frozen;
    }

    void CaptureMaskSpec::ensureLensCount(const size_t n) {
        const size_t target = std::min(n, kMaxMaskLenses);
        if (static_lens_valid_mask.size() < target)
            static_lens_valid_mask.resize(target);
        if (static_lens_unmask_mask.size() < target)
            static_lens_unmask_mask.resize(target);
        if (external_static_lens_valid_mask.size() < target)
            external_static_lens_valid_mask.resize(target);
        if (extra_external_static_lens_masks.size() < target)
            extra_external_static_lens_masks.resize(target);
        if (frame_valid_masks.size() < target)
            frame_valid_masks.resize(target);
        if (frame_mask_paths.size() < target)
            frame_mask_paths.resize(target);
        if (automatic_masks.size() < target)
            automatic_masks.resize(target);
        if (automatic_nadir_fallback.size() < target)
            automatic_nadir_fallback.resize(target);
    }

    void CaptureMaskSpec::configureAutomaticNadirFallbackWithUnproject(
        const size_t lens,
        const bool valid_gravity,
        const bool persistent_operator_confirmed,
        const std::array<double, 3>& nadir_camera,
        const std::function<bool(double, double, std::array<double, 3>&)>& unproject_ray,
        const double cx_norm,
        const double cy_norm,
        const double radius_norm,
        const double inner_exclude_deg,
        const double temporal_union_deg,
        const std::vector<AutomaticNadirFallback::ClipSpan>& confirmed_clip_spans) {
        if (lens >= kMaxMaskLenses)
            return;
        ensureLensCount(lens + 1);
        native_cache_.entries = {};
        auto& cfg = automatic_nadir_fallback[lens];
        cfg = AutomaticNadirFallback{};
        if (!valid_gravity || !persistent_operator_confirmed || !unproject_ray)
            return;
        const double n_norm = std::hypot(nadir_camera[0], std::hypot(nadir_camera[1], nadir_camera[2]));
        if (!std::isfinite(n_norm) || n_norm < 1e-6 || !(radius_norm > 0.0))
            return;
        const std::array<double, 3> down{
            nadir_camera[0] / n_norm,
            nadir_camera[1] / n_norm,
            nadir_camera[2] / n_norm,
        };
        const double inner_deg = std::clamp(inner_exclude_deg, 0.0, 45.0);
        const double temp_deg = std::clamp(temporal_union_deg, inner_deg, 60.0);
        const double cos_inner = std::cos(inner_deg * std::numbers::pi / 180.0);
        const double cos_temp = std::cos(temp_deg * std::numbers::pi / 180.0);
        const double r2_max = radius_norm * radius_norm;

        cfg.nadir_camera = down;
        cfg.inner_exclude_deg = inner_deg;
        cfg.temporal_union_deg = temp_deg;
        cfg.confirmed_clip_spans = confirmed_clip_spans;
        cfg.inner_mask.assign(kAutomaticWords, 0);
        cfg.temporal_zone_mask.assign(kAutomaticWords, 0);

        bool any_bit = false;
        for (int y = 0; y < kAutomaticSide; ++y) {
            const double v = (double(y) + 0.5) / double(kAutomaticSide);
            const double dy = v - cy_norm;
            for (int x = 0; x < kAutomaticSide; ++x) {
                const double u = (double(x) + 0.5) / double(kAutomaticSide);
                const double dx = u - cx_norm;
                // Strictly preserve lens aperture boundary.
                if (dx * dx + dy * dy > r2_max)
                    continue;
                std::array<double, 3> ray{};
                if (!unproject_ray(u, v, ray))
                    continue;
                const double r_len = std::hypot(ray[0], std::hypot(ray[1], ray[2]));
                if (!std::isfinite(r_len) || r_len < 1e-8)
                    continue;
                const double dot = (ray[0] * down[0] + ray[1] * down[1] + ray[2] * down[2]) / r_len;
                const size_t bit = size_t(y) * size_t(kAutomaticSide) + size_t(x);
                if (dot >= cos_temp) {
                    cfg.temporal_zone_mask[bit / 64] |= (uint64_t{1} << (bit % 64));
                    any_bit = true;
                }
                if (inner_deg > 0.0 && dot >= cos_inner) {
                    cfg.inner_mask[bit / 64] |= (uint64_t{1} << (bit % 64));
                    any_bit = true;
                }
            }
        }
        cfg.enabled = any_bit;
        if (!any_bit) {
            cfg.inner_mask.clear();
            cfg.temporal_zone_mask.clear();
        }
    }

    void CaptureMaskSpec::configureAutomaticNadirFallback(
        const size_t lens,
        const bool valid_gravity,
        const bool persistent_operator_confirmed,
        const std::array<double, 3>& nadir_camera,
        const double fov_degrees,
        const double cx_norm,
        const double cy_norm,
        const double radius_norm,
        const double inner_exclude_deg,
        const double temporal_union_deg,
        const std::vector<AutomaticNadirFallback::ClipSpan>& confirmed_clip_spans) {
        if (!valid_gravity || !persistent_operator_confirmed || !(fov_degrees > 10.0) || !(radius_norm > 0.0)) {
            if (lens < automatic_nadir_fallback.size())
                automatic_nadir_fallback[lens] = AutomaticNadirFallback{};
            native_cache_.entries = {};
            return;
        }
        const double half_fov_rad = 0.5 * std::clamp(fov_degrees, 10.0, 240.0) * std::numbers::pi / 180.0;
        configureAutomaticNadirFallbackWithUnproject(
            lens, valid_gravity, persistent_operator_confirmed, nadir_camera,
            [cx_norm, cy_norm, radius_norm, half_fov_rad](const double u, const double v,
                                                          std::array<double, 3>& ray) -> bool {
                const double dx = u - cx_norm;
                const double dy = v - cy_norm;
                const double r = std::hypot(dx, dy);
                if (r > radius_norm)
                    return false;
                const double theta = (r / radius_norm) * half_fov_rad;
                if (r > 1e-9) {
                    const double s = std::sin(theta) / r;
                    ray = {dx * s, dy * s, std::cos(theta)};
                } else {
                    ray = {0.0, 0.0, 1.0};
                }
                return true;
            },
            cx_norm, cy_norm, radius_norm, inner_exclude_deg, temporal_union_deg, confirmed_clip_spans);
    }

    bool CaptureMaskSpec::setStaticLensMaskFromFile(const size_t lens, const std::filesystem::path& image_path) {
        if (lens >= kMaxMaskLenses || image_path.empty())
            return false;
        auto mask = loadExternalBinaryMaskU8(image_path);
        if (!mask)
            return false;
        ensureLensCount(lens + 1);
        native_cache_.entries = {};
        external_static_lens_valid_mask[lens] = std::move(*mask);
        extra_external_static_lens_masks[lens].clear();
        return true;
    }

    bool CaptureMaskSpec::addStaticLensMaskFromFile(const size_t lens, const std::filesystem::path& image_path) {
        if (lens >= kMaxMaskLenses || image_path.empty())
            return false;
        ensureLensCount(lens + 1);
        if (!isValidCpuMaskU8(external_static_lens_valid_mask[lens]))
            return setStaticLensMaskFromFile(lens, image_path);

        auto mask = loadExternalBinaryMaskU8(image_path);
        if (!mask)
            return false;
        native_cache_.entries = {};
        extra_external_static_lens_masks[lens].push_back(std::move(*mask));
        return true;
    }

    size_t CaptureMaskSpec::loadFrameMasksFromDirectory(const size_t lens, const std::filesystem::path& dir_path) {
        if (lens >= kMaxMaskLenses || dir_path.empty())
            return 0;
        std::error_code ec;
        if (!core::native_fs::is_directory(dir_path, ec))
            return 0;
        std::vector<std::filesystem::path> files;
        auto it = core::native_fs::directory_iterator(dir_path, ec);
        for (; !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
            std::error_code f_ec;
            if (!it->is_regular_file(f_ec) || f_ec)
                continue;
            if (core::detail::is_slam_image_extension(it->path()))
                files.push_back(core::native_fs::entry_path(dir_path, it->path()));
        }
        std::sort(files.begin(), files.end(), core::natural_path_less);
        if (files.empty())
            return 0;
        ensureLensCount(lens + 1);
        for (size_t i = 0; i < files.size(); ++i)
            frame_mask_paths[lens][static_cast<uint64_t>(i)] = files[i];
        return files.size();
    }

    size_t CaptureMaskSpec::sourceLensFor(const size_t lens, const uint64_t source_frame_index) const noexcept {
        if (lens >= 2 || swapped_dual_lens_spans.empty())
            return lens;
        for (const auto& span : swapped_dual_lens_spans) {
            if (source_frame_index >= span.first && source_frame_index < span.stop)
                return lens ^ 1u;
        }
        return lens;
    }

    size_t CaptureMaskSpec::automaticLensFor(const size_t lens, const uint64_t source_frame_index) const noexcept {
        return automatic_masks_in_calibrated_order ? lens : sourceLensFor(lens, source_frame_index);
    }

    bool CaptureMaskSpec::hasExternalMasksForLens(const size_t lens) const noexcept {
        const auto raw_has = [this](const size_t l) noexcept {
            const bool has_static = l < static_lens_valid_mask.size() && isValidCpuMaskU8(static_lens_valid_mask[l]);
            const bool has_ext_static =
                (l < external_static_lens_valid_mask.size() && isValidCpuMaskU8(external_static_lens_valid_mask[l])) ||
                (l < extra_external_static_lens_masks.size() &&
                 std::ranges::any_of(extra_external_static_lens_masks[l], isValidCpuMaskU8));
            const bool has_frame = l < frame_valid_masks.size() && !frame_valid_masks[l].empty();
            const bool has_path = l < frame_mask_paths.size() && !frame_mask_paths[l].empty();
            const bool has_automatic = l < automatic_masks.size() && !automatic_masks[l].empty();
            return has_static || has_ext_static || has_frame || has_path || has_automatic ||
                   std::ranges::any_of(clip_masks, [l](const ClipMask& mask) {
                       return mask.lens == l;
                   });
        };
        if (raw_has(lens))
            return true;
        return lens < 2 && !swapped_dual_lens_spans.empty() && raw_has(lens ^ 1u);
    }

    bool CaptureMaskSpec::hasExternalMasks() const noexcept {
        if (!clip_masks.empty())
            return true;
        const size_t n = std::max({static_lens_valid_mask.size(), external_static_lens_valid_mask.size(),
                                   frame_valid_masks.size(), frame_mask_paths.size(), automatic_masks.size()});
        for (size_t lens = 0; lens < n; ++lens) {
            if (hasExternalMasksForLens(lens))
                return true;
        }
        return false;
    }

    bool CaptureMaskSpec::hasAutomaticMasks() const noexcept {
        return std::ranges::any_of(automatic_masks, [](const auto& v) { return !v.empty(); });
    }

    core::Tensor CaptureMaskSpec::operatorPrompt(const size_t lens, const uint64_t frame) const {
        auto [a, b] = automaticSamples(*this, automaticLensFor(lens, frame), frame);
        if (!a || a->frame == frame)
            return {};
        if (a != b && b->frame - frame < frame - a->frame)
            std::swap(a, b);
        const auto empty = [](const AutomaticMask* m) {
            return std::ranges::all_of(m->masked, [](uint64_t word) { return !word; });
        };
        if (empty(a)) {
            if (a == b || empty(b))
                return {};
            a = b;
        }
        auto prompt = core::Tensor::empty_unpinned({kAutomaticSide, kAutomaticSide}, core::DataType::UInt8);
        std::memset(prompt.ptr<uint8_t>(), 255, prompt.numel());
        applyAutomaticMask(prompt.ptr<uint8_t>(), kAutomaticSide, kAutomaticSide,
                           AutomaticWindow{.base = {a->masked.data(), a->masked.data()}});
        return prompt;
    }

    core::Tensor CaptureMaskSpec::renderAutomaticMask(const size_t lens,
                                                      const uint64_t source_frame_index,
                                                      const int width,
                                                      const int height) const {
        if (width <= 0 || height <= 0)
            return {};
        const size_t auto_lens = automaticLensFor(lens, source_frame_index);
        const auto win = automaticWindow(*this, auto_lens, source_frame_index);
        if (!win.active())
            return {};
        auto out = core::Tensor::empty_unpinned({size_t(height), size_t(width)}, core::DataType::UInt8);
        std::memset(out.ptr<uint8_t>(), 255, out.numel());
        // Small previews without nadir fusion can gather directly from the packed words.
        if constexpr (std::endian::native == std::endian::little) {
            if (width <= kAutomaticSide && height <= kAutomaticSide &&
                win.base[0] && !win.nadir_inner && !win.nadir_temporal_zone) {
                const auto bits = [](const uint64_t* words) {
                    return core::Tensor::from_blob(const_cast<uint64_t*>(words), {kAutomaticWords * sizeof(uint64_t)},
                                                   core::Device::CPU, core::DataType::UInt8);
                };
                core::apply_packed_bitmask_footprint_u8_(
                    out, bits(win.base[0]), win.base[0] == win.base[1] ? core::Tensor{} : bits(win.base[1]), kAutomaticSide);
                return out;
            }
        }
        applyAutomaticMask(out.ptr<uint8_t>(), width, height, win);
        return out;
    }

    bool CaptureMaskSpec::hasFrameMask(const size_t lens, const uint64_t source_frame_index) const noexcept {
        const size_t src_lens = sourceLensFor(lens, source_frame_index);
        const bool has_t = src_lens < frame_valid_masks.size() && frame_valid_masks[src_lens].contains(source_frame_index);
        const bool has_p = src_lens < frame_mask_paths.size() && frame_mask_paths[src_lens].contains(source_frame_index);
        return has_t || has_p;
    }

    bool CaptureMaskSpec::hasDynamicMaskForFrame(const size_t lens, const uint64_t source_frame_index) const noexcept {
        if (hasFrameMask(lens, source_frame_index))
            return true;
        if (clipMask(lens, source_frame_index) != nullptr || clipUnmaskMask(lens, source_frame_index) != nullptr)
            return true;
        const size_t auto_lens = automaticLensFor(lens, source_frame_index);
        return automaticWindow(*this, auto_lens, source_frame_index).active();
    }

    bool CaptureMaskSpec::hasStaticOverrideForLens(const size_t src_lens) const noexcept {
        if (src_lens < frame_valid_masks.size()) {
            for (const auto& [_, fm] : frame_valid_masks[src_lens]) {
                if (fm.replaces_static || isValidCpuMaskU8(fm.unmask))
                    return true;
            }
        }
        return std::ranges::any_of(clip_unmask_masks, [src_lens](const ClipMask& cm) {
            return cm.lens == src_lens && isValidCpuMaskU8(cm.valid);
        });
    }

    core::Tensor CaptureMaskSpec::composeStaticLensValidMask(
        const size_t src_lens,
        const int native_w,
        const int native_h,
        const core::Tensor& base_native_mask) const {
        if (native_w <= 0 || native_h <= 0)
            return {};

        const bool has_base = isValidCpuMaskU8(base_native_mask);
        const bool has_ext_static =
            (src_lens < external_static_lens_valid_mask.size() &&
             isValidCpuMaskU8(external_static_lens_valid_mask[src_lens])) ||
            (src_lens < extra_external_static_lens_masks.size() &&
             std::ranges::any_of(extra_external_static_lens_masks[src_lens], isValidCpuMaskU8));
        const bool allow_static_paint = !hasStaticOverrideForLens(src_lens);
        const bool has_static_paint =
            allow_static_paint && src_lens < static_lens_valid_mask.size() &&
            isValidCpuMaskU8(static_lens_valid_mask[src_lens]);
        const core::Tensor* static_unmask =
            (allow_static_paint && src_lens < static_lens_unmask_mask.size() &&
             isValidCpuMaskU8(static_lens_unmask_mask[src_lens]))
                ? &static_lens_unmask_mask[src_lens]
                : nullptr;

        if (!has_base && !has_ext_static && !has_static_paint)
            return {};
        if (!has_ext_static && !has_static_paint)
            return base_native_mask;

        auto out = core::Tensor::empty({static_cast<size_t>(native_h), static_cast<size_t>(native_w)},
                                       core::Device::CPU, core::DataType::UInt8);
        uint8_t* dst = out.ptr<uint8_t>();
        const size_t total = static_cast<size_t>(native_w) * static_cast<size_t>(native_h);
        if (has_base &&
            static_cast<int>(base_native_mask.shape()[1]) == native_w &&
            static_cast<int>(base_native_mask.shape()[0]) == native_h) {
            std::memcpy(dst, base_native_mask.ptr<uint8_t>(), total);
        } else {
            std::memset(dst, 255, total);
            if (has_base) {
                applyMaskAndNearest(dst, native_w, native_h, base_native_mask.ptr<uint8_t>(),
                                    static_cast<int>(base_native_mask.shape()[1]),
                                    static_cast<int>(base_native_mask.shape()[0]));
            }
        }

        if (src_lens < external_static_lens_valid_mask.size() &&
            isValidCpuMaskU8(external_static_lens_valid_mask[src_lens])) {
            const auto& m = external_static_lens_valid_mask[src_lens];
            applyMaskAndNearest(dst, native_w, native_h, m.ptr<uint8_t>(),
                                static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
        }
        if (src_lens < extra_external_static_lens_masks.size()) {
            for (const auto& m : extra_external_static_lens_masks[src_lens]) {
                if (isValidCpuMaskU8(m)) {
                    applyMaskAndNearest(dst, native_w, native_h, m.ptr<uint8_t>(),
                                        static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
                }
            }
        }

        std::vector<uint8_t> floor_mask;
        if (static_unmask && has_static_paint) {
            floor_mask.resize(total);
            std::memcpy(floor_mask.data(), dst, total);
        }
        if (has_static_paint) {
            const auto& m = static_lens_valid_mask[src_lens];
            applyMaskAndNearest(dst, native_w, native_h, m.ptr<uint8_t>(),
                                static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
        }
        if (static_unmask && !floor_mask.empty()) {
            applyUnmaskNearest(dst, floor_mask.data(), native_w, native_h, static_unmask->ptr<uint8_t>(),
                               static_cast<int>(static_unmask->shape()[1]),
                               static_cast<int>(static_unmask->shape()[0]));
        }
        return out;
    }

    const core::Tensor* CaptureMaskSpec::clipMask(const size_t lens, const uint64_t frame) const noexcept {
        const size_t src_lens = sourceLensFor(lens, frame);
        const auto mask = std::ranges::find_if(clip_masks, [src_lens, frame](const ClipMask& clip) {
            return clip.lens == src_lens && clip.first <= frame && frame < clip.stop;
        });
        return mask == clip_masks.end() ? nullptr : &mask->valid;
    }

    const core::Tensor* CaptureMaskSpec::clipUnmaskMask(const size_t lens, const uint64_t frame) const noexcept {
        const size_t src_lens = sourceLensFor(lens, frame);
        const auto mask = std::ranges::find_if(clip_unmask_masks, [src_lens, frame](const ClipMask& clip) {
            return clip.lens == src_lens && clip.first <= frame && frame < clip.stop;
        });
        return mask == clip_unmask_masks.end() ? nullptr : &mask->valid;
    }

    const CaptureMaskSpec::FrameMask* CaptureMaskSpec::frameMask(const size_t lens, const uint64_t frame) const noexcept {
        const size_t src_lens = sourceLensFor(lens, frame);
        if (src_lens >= frame_valid_masks.size())
            return nullptr;
        const auto& masks = frame_valid_masks[src_lens];
        const auto it = masks.find(frame);
        return it == masks.end() ? nullptr : &it->second;
    }

    bool CaptureMaskSpec::isPixelValid(const size_t lens,
                                       const uint64_t source_frame_index,
                                       const double u_norm,
                                       const double v_norm,
                                       const uint8_t* base_mask,
                                       const int base_w,
                                       const int base_h,
                                       const int clearance_px) const noexcept {
        if (u_norm < 0.0 || u_norm > 1.0 || v_norm < 0.0 || v_norm > 1.0)
            return false;
        const size_t src_lens = sourceLensFor(lens, source_frame_index);
        const size_t auto_lens = automaticLensFor(lens, source_frame_index);
        const int ref_w = base_w > 0 ? base_w : 364;
        const int ref_h = base_h > 0 ? base_h : ref_w;
        if (base_mask && base_w > 0 && base_h > 0) {
            const int bx = std::clamp(static_cast<int>(std::lround(u_norm * double(base_w) - 0.5)), 0, base_w - 1);
            const int by = std::clamp(static_cast<int>(std::lround(v_norm * double(base_h) - 0.5)), 0, base_h - 1);
            if (!maskSquareClear(base_mask, base_w, base_h, bx, by, std::max(0, clearance_px)))
                return false;
        }
        if (src_lens < external_static_lens_valid_mask.size() &&
            isValidCpuMaskU8(external_static_lens_valid_mask[src_lens]) &&
            !sampleTensorMaskClear(external_static_lens_valid_mask[src_lens], u_norm, v_norm, ref_w, clearance_px))
            return false;
        if (src_lens < extra_external_static_lens_masks.size()) {
            for (const auto& layer : extra_external_static_lens_masks[src_lens]) {
                if (isValidCpuMaskU8(layer) && !sampleTensorMaskClear(layer, u_norm, v_norm, ref_w, clearance_px))
                    return false;
            }
        }
        const auto* frame = frameMask(lens, source_frame_index);
        if (frame && !sampleTensorMaskClear(frame->valid, u_norm, v_norm, ref_w, clearance_px))
            return false;
        const core::Tensor* clip_unmask = clipUnmaskMask(lens, source_frame_index);
        const core::Tensor* static_unmask =
            (src_lens < static_lens_unmask_mask.size() && isValidCpuMaskU8(static_lens_unmask_mask[src_lens]))
                ? &static_lens_unmask_mask[src_lens]
                : nullptr;
        const core::Tensor* active_unmask = clip_unmask ? clip_unmask : static_unmask;
        const core::Tensor* frame_unmask =
            (frame && isValidCpuMaskU8(frame->unmask)) ? &frame->unmask : nullptr;
        const bool unmasked_here =
            (active_unmask && sampleTensorMaskClear(*active_unmask, u_norm, v_norm, ref_w, clearance_px)) ||
            (frame_unmask && sampleTensorMaskClear(*frame_unmask, u_norm, v_norm, ref_w, clearance_px));
        if (!unmasked_here && (!frame || !frame->replaces_static) && src_lens < static_lens_valid_mask.size() &&
            isValidCpuMaskU8(static_lens_valid_mask[src_lens]) &&
            !sampleTensorMaskClear(static_lens_valid_mask[src_lens], u_norm, v_norm, ref_w, clearance_px))
            return false;
        if (const auto automatic = automaticWindow(*this, auto_lens, source_frame_index);
            automatic.active() && !unmasked_here && !automaticClear(automatic, u_norm, v_norm, ref_w, ref_h, clearance_px))
            return false;
        if (!unmasked_here && (!frame || !frame->includes_edited_paint)) {
            if (const auto* clip = clipMask(lens, source_frame_index);
                clip && !sampleTensorMaskClear(*clip, u_norm, v_norm, ref_w, clearance_px))
                return false;
        }
        return true;
    }

    std::vector<uint8_t> CaptureMaskSpec::composeLowresValidMask(
        const size_t lens,
        const uint64_t source_frame_index,
        const int lw,
        const int lh,
        const std::vector<uint8_t>& base_lowres) const {
        if (lw <= 0 || lh <= 0)
            return {};
        const size_t src_lens = sourceLensFor(lens, source_frame_index);
        const size_t auto_lens = automaticLensFor(lens, source_frame_index);
        const size_t total = static_cast<size_t>(lw) * static_cast<size_t>(lh);
        std::vector<uint8_t> out(total, 255);
        if (base_lowres.size() == total)
            std::memcpy(out.data(), base_lowres.data(), total);

        if (src_lens < external_static_lens_valid_mask.size() &&
            isValidCpuMaskU8(external_static_lens_valid_mask[src_lens])) {
            const auto& m = external_static_lens_valid_mask[src_lens];
            applyMaskAndNearest(out.data(), lw, lh, m.ptr<uint8_t>(),
                                static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
        }
        if (src_lens < extra_external_static_lens_masks.size()) {
            for (const auto& m : extra_external_static_lens_masks[src_lens]) {
                if (isValidCpuMaskU8(m)) {
                    applyMaskAndNearest(out.data(), lw, lh, m.ptr<uint8_t>(),
                                        static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
                }
            }
        }
        const core::Tensor* clip_unmask = clipUnmaskMask(lens, source_frame_index);
        const core::Tensor* static_unmask =
            (src_lens < static_lens_unmask_mask.size() && isValidCpuMaskU8(static_lens_unmask_mask[src_lens]))
                ? &static_lens_unmask_mask[src_lens]
                : nullptr;
        const core::Tensor* active_unmask = clip_unmask ? clip_unmask : static_unmask;
        const auto* frame = frameMask(lens, source_frame_index);
        const core::Tensor* frame_unmask =
            (frame && isValidCpuMaskU8(frame->unmask)) ? &frame->unmask : nullptr;
        std::vector<uint8_t> floor_mask;
        if (active_unmask || frame_unmask)
            floor_mask = out;

        if ((!frame || !frame->replaces_static) && src_lens < static_lens_valid_mask.size() &&
            isValidCpuMaskU8(static_lens_valid_mask[src_lens])) {
            const auto& m = static_lens_valid_mask[src_lens];
            applyMaskAndNearest(out.data(), lw, lh, m.ptr<uint8_t>(),
                                static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
        }
        if (const auto automatic = automaticWindow(*this, auto_lens, source_frame_index); automatic.active())
            applyAutomaticMask(out.data(), lw, lh, automatic);
        if (!frame || !frame->includes_edited_paint) {
            if (const auto* clip = clipMask(lens, source_frame_index))
                applyMaskAndNearest(out.data(), lw, lh, clip->ptr<uint8_t>(),
                                    static_cast<int>(clip->shape()[1]), static_cast<int>(clip->shape()[0]));
        }
        if (active_unmask) {
            applyUnmaskNearest(out.data(), floor_mask.data(), lw, lh, active_unmask->ptr<uint8_t>(),
                               static_cast<int>(active_unmask->shape()[1]),
                               static_cast<int>(active_unmask->shape()[0]));
        }
        if (frame_unmask) {
            applyUnmaskNearest(out.data(), floor_mask.data(), lw, lh, frame_unmask->ptr<uint8_t>(),
                               static_cast<int>(frame_unmask->shape()[1]),
                               static_cast<int>(frame_unmask->shape()[0]));
        }
        if (frame && isValidCpuMaskU8(frame->valid)) {
            const auto& m = frame->valid;
            applyMaskAndNearest(out.data(), lw, lh, m.ptr<uint8_t>(),
                                static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
        }
        return out;
    }

    struct CaptureMaskSpec::NativeEntry {
        struct Key {
            size_t source_lens;
            int width, height;
            AutomaticWindow automatic;
            const FrameMask* frame;
            const core::Tensor* clip;
            const core::Tensor* clip_unmask;
            bool operator==(const Key&) const = default;
        };
        Key key;
        core::Tensor base, composed;
        std::vector<uint64_t> editable_bits;
    };

    core::Tensor CaptureMaskSpec::composeNativeValidMask(
        const size_t lens,
        const uint64_t source_frame_index,
        const int native_w,
        const int native_h,
        const core::Tensor& base_native_mask, const AutomaticMask* refined) const {
        if (native_w <= 0 || native_h <= 0)
            return {};

        const size_t src_lens = sourceLensFor(lens, source_frame_index);
        const size_t auto_lens = automaticLensFor(lens, source_frame_index);
        const auto* frame = frameMask(lens, source_frame_index);
        const bool has_frame_tensor = frame && isValidCpuMaskU8(frame->valid);
        const bool has_ext_static =
            (src_lens < external_static_lens_valid_mask.size() &&
             isValidCpuMaskU8(external_static_lens_valid_mask[src_lens])) ||
            (src_lens < extra_external_static_lens_masks.size() &&
             std::ranges::any_of(extra_external_static_lens_masks[src_lens], isValidCpuMaskU8));
        const bool has_static = !(has_frame_tensor && frame->replaces_static) &&
                                src_lens < static_lens_valid_mask.size() &&
                                isValidCpuMaskU8(static_lens_valid_mask[src_lens]);
        const std::filesystem::path* frame_path = nullptr;
        if (src_lens < frame_mask_paths.size()) {
            const auto& paths = frame_mask_paths[src_lens];
            const auto it = paths.find(source_frame_index);
            std::error_code ec;
            if (it != paths.end() && !it->second.empty() && core::native_fs::is_regular_file(it->second, ec))
                frame_path = &it->second;
        }

        const auto* clip = has_frame_tensor && frame->includes_edited_paint ? nullptr : clipMask(lens, source_frame_index);
        if (refined && (refined->frame != source_frame_index || refined->masked.size() != kAutomaticWords))
            throw std::invalid_argument("Invalid per-frame operator mask");
        const auto automatic = refined
                                   ? AutomaticWindow{.base = {refined->masked.data(), refined->masked.data()}}
                                   : automaticWindow(*this, auto_lens, source_frame_index);
        if (!has_ext_static && !has_static && !has_frame_tensor && !frame_path && !clip && !automatic.active())
            return base_native_mask;

        const auto* clip_unmask = clipUnmaskMask(lens, source_frame_index);
        const core::Tensor* static_unmask =
            (src_lens < static_lens_unmask_mask.size() && isValidCpuMaskU8(static_lens_unmask_mask[src_lens]))
                ? &static_lens_unmask_mask[src_lens]
                : nullptr;
        const core::Tensor* active_unmask = clip_unmask ? clip_unmask : static_unmask;
        const core::Tensor* frame_unmask =
            (frame && isValidCpuMaskU8(frame->unmask)) ? &frame->unmask : nullptr;

        // Within a frozen revision, window and override addresses identify
        // their exact entries. Editable automatic-only specs need a content
        // check because their packed words can change in place.
        const bool automatic_only = automatic.active() && !has_ext_static && !has_static && !frame &&
                                    !clip && !active_unmask;
        // Export overrides are ephemeral and must not enter the frozen tracking cache.
        const bool cacheable = !refined && lens < kMaxMaskLenses && !frame_path && (frozen_ || automatic_only);
        const NativeEntry::Key key{src_lens, native_w, native_h, frozen_ ? automatic : AutomaticWindow{},
                                   frame, clip, clip_unmask};
        const bool has_base = isValidCpuMaskU8(base_native_mask);
        std::shared_ptr<const NativeEntry> previous;
        bool same_base = false;
        if (cacheable) {
            {
                const std::lock_guard lock(native_cache_.mutex);
                previous = native_cache_.entries[lens];
            }
            // The caller owns the aperture and can edit it independently of the snapshot.
            same_base = previous && previous->base.is_valid() == has_base &&
                        (!has_base || (previous->base.shape() == base_native_mask.shape() &&
                                       std::memcmp(previous->base.data_ptr(), base_native_mask.data_ptr(),
                                                   base_native_mask.bytes()) == 0));
            if (same_base && previous->key == key) {
                if (frozen_)
                    return previous->composed;
                size_t word = 0;
                while (word < kAutomaticWords &&
                       previous->editable_bits[word] == automatic.effectiveWord(word))
                    ++word;
                if (word == kAutomaticWords)
                    return previous->composed;
            }
        }

        auto out = core::Tensor::empty_unpinned({size_t(native_h), size_t(native_w)}, core::DataType::UInt8);
        uint8_t* dst = out.ptr<uint8_t>();
        const size_t total = static_cast<size_t>(native_w) * static_cast<size_t>(native_h);
        if (isValidCpuMaskU8(base_native_mask) &&
            static_cast<int>(base_native_mask.shape()[1]) == native_w &&
            static_cast<int>(base_native_mask.shape()[0]) == native_h) {
            std::memcpy(dst, base_native_mask.ptr<uint8_t>(), total);
        } else {
            std::memset(dst, 255, total);
            if (isValidCpuMaskU8(base_native_mask)) {
                applyMaskAndNearest(dst, native_w, native_h, base_native_mask.ptr<uint8_t>(),
                                    static_cast<int>(base_native_mask.shape()[1]),
                                    static_cast<int>(base_native_mask.shape()[0]));
            }
        }

        if (src_lens < external_static_lens_valid_mask.size() &&
            isValidCpuMaskU8(external_static_lens_valid_mask[src_lens])) {
            const auto& m = external_static_lens_valid_mask[src_lens];
            applyMaskAndNearest(dst, native_w, native_h, m.ptr<uint8_t>(),
                                static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
        }
        if (src_lens < extra_external_static_lens_masks.size()) {
            for (const auto& m : extra_external_static_lens_masks[src_lens]) {
                if (isValidCpuMaskU8(m)) {
                    applyMaskAndNearest(dst, native_w, native_h, m.ptr<uint8_t>(),
                                        static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
                }
            }
        }

        std::vector<uint8_t> floor_mask;
        if (active_unmask || frame_unmask) {
            floor_mask.resize(total);
            std::memcpy(floor_mask.data(), dst, total);
        }

        if (has_static) {
            const auto& m = static_lens_valid_mask[src_lens];
            applyMaskAndNearest(dst, native_w, native_h, m.ptr<uint8_t>(),
                                static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
        }

        if (automatic.active())
            applyAutomaticMask(dst, native_w, native_h, automatic);

        if (clip)
            applyMaskAndNearest(dst, native_w, native_h, clip->ptr<uint8_t>(),
                                static_cast<int>(clip->shape()[1]), static_cast<int>(clip->shape()[0]));

        bool applied_frame_path = false;
        if (frame_path) {
            try {
                auto [raw, mw, mh, mc] = core::load_image(*frame_path);
                const std::unique_ptr<unsigned char, decltype(&core::free_image)> pixels(raw, core::free_image);
                if (raw && mw > 0 && mh > 0 && mc >= 1) {
                    std::vector<uint8_t> gray(static_cast<size_t>(mw) * static_cast<size_t>(mh));
                    for (size_t i = 0; i < gray.size(); ++i)
                        gray[i] = raw[i * static_cast<size_t>(mc)] > 127 ? 255 : 0;
                    applyMaskAndNearest(dst, native_w, native_h, gray.data(), mw, mh);
                    applied_frame_path = true;
                }
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): preserve the in-memory fallback when the optional
                // file mask cannot be decoded or allocated. The decoder buffer is owned by RAII.
            }
        }
        if (active_unmask) {
            applyUnmaskNearest(dst, floor_mask.data(), native_w, native_h, active_unmask->ptr<uint8_t>(),
                               static_cast<int>(active_unmask->shape()[1]),
                               static_cast<int>(active_unmask->shape()[0]));
        }
        if (frame_unmask) {
            applyUnmaskNearest(dst, floor_mask.data(), native_w, native_h, frame_unmask->ptr<uint8_t>(),
                               static_cast<int>(frame_unmask->shape()[1]),
                               static_cast<int>(frame_unmask->shape()[0]));
        }
        if (has_frame_tensor && (!applied_frame_path || frame->includes_edited_paint || frame->apply_over_file_mask)) {
            const auto& m = frame->valid;
            applyMaskAndNearest(dst, native_w, native_h, m.ptr<uint8_t>(),
                                static_cast<int>(m.shape()[1]), static_cast<int>(m.shape()[0]));
        }
        if (cacheable) {
            auto entry = std::make_shared<NativeEntry>();
            entry->key = key;
            if (same_base)
                entry->base = previous->base;
            else if (has_base) {
                entry->base = core::Tensor::empty_unpinned(base_native_mask.shape(), core::DataType::UInt8);
                std::memcpy(entry->base.data_ptr(), base_native_mask.data_ptr(), base_native_mask.bytes());
            }
            if (!frozen_) {
                entry->editable_bits.resize(kAutomaticWords);
                for (size_t i = 0; i < kAutomaticWords; ++i)
                    entry->editable_bits[i] = automatic.effectiveWord(i);
            }
            if (previous && previous->composed.shape() == out.shape() &&
                std::memcmp(previous->composed.data_ptr(), dst, total) == 0)
                out = previous->composed;
            entry->composed = out;
            const std::lock_guard lock(native_cache_.mutex);
            native_cache_.entries[lens] = std::move(entry);
        }
        return out;
    }

    core::Tensor buildFisheyeCircleMask(const int width,
                                        const int height,
                                        const double cx,
                                        const double cy,
                                        const double radius_fraction) {
        if (width <= 0 || height <= 0)
            return {};
        auto mask = core::Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width)},
                                        core::Device::CPU, core::DataType::UInt8);
        uint8_t* dst = mask.ptr<uint8_t>();
        const double max_r = radius_fraction * double(std::min(width, height));
        const double max_r2 = max_r * max_r;
        for (int y = 0; y < height; ++y) {
            const double dy = double(y) - cy;
            const double dy2 = dy * dy;
            uint8_t* row = dst + static_cast<size_t>(y) * static_cast<size_t>(width);
            for (int x = 0; x < width; ++x) {
                const double dx = double(x) - cx;
                row[x] = (dx * dx + dy2 <= max_r2) ? 255 : 0;
            }
        }
        return mask;
    }

    core::Tensor normalizeBinaryMaskU8(const core::Tensor& mask) {
        if (!mask.is_valid())
            return {};
        core::Tensor cpu = mask.as_device(core::Device::CPU).as_dtype(core::DataType::UInt8);
        if (cpu.ndim() == 3 && cpu.shape()[2] == 1)
            cpu = cpu.squeeze(2);
        else if (cpu.ndim() == 3 && cpu.shape()[0] == 1)
            cpu = cpu.squeeze(0);
        if (cpu.ndim() != 2 || cpu.shape()[0] == 0 || cpu.shape()[1] == 0)
            return {};
        cpu = cpu.contiguous();
        const size_t h = cpu.shape()[0];
        const size_t w = cpu.shape()[1];
        auto out = core::Tensor::empty({h, w}, core::Device::CPU, core::DataType::UInt8);
        const uint8_t* src = cpu.ptr<uint8_t>();
        uint8_t* dst = out.ptr<uint8_t>();
        const size_t n = h * w;
        for (size_t i = 0; i < n; ++i)
            dst[i] = src[i] != 0 ? 255 : 0;
        return out;
    }

    namespace {
        bool downsampleRgbToGray(const core::Tensor& rgb, int dst_w, int dst_h, std::vector<uint8_t>& out) {
            if (!rgb.is_valid() || dst_w <= 4 || dst_h <= 4)
                return false;
            core::Tensor cpu = rgb.as_device(core::Device::CPU);
            if (cpu.dtype() != core::DataType::UInt8 || cpu.ndim() < 2)
                return false;
            cpu = cpu.contiguous();
            const int src_h = static_cast<int>(cpu.shape()[0]);
            const int src_w = static_cast<int>(cpu.shape()[1]);
            const int channels = cpu.ndim() >= 3 ? static_cast<int>(cpu.shape()[2]) : 1;
            if (src_w <= 0 || src_h <= 0 || channels < 1)
                return false;
            const uint8_t* src = cpu.ptr<uint8_t>();
            out.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h));
            for (int y = 0; y < dst_h; ++y) {
                const int sy = std::clamp(int((double(y) + 0.5) * double(src_h) / double(dst_h)), 0, src_h - 1);
                const uint8_t* srow = src + static_cast<size_t>(sy) * static_cast<size_t>(src_w) * static_cast<size_t>(channels);
                uint8_t* drow = out.data() + static_cast<size_t>(y) * static_cast<size_t>(dst_w);
                for (int x = 0; x < dst_w; ++x) {
                    const int sx = std::clamp(int((double(x) + 0.5) * double(src_w) / double(dst_w)), 0, src_w - 1);
                    const uint8_t* p = srow + static_cast<size_t>(sx) * static_cast<size_t>(channels);
                    if (channels >= 3) {
                        drow[x] = static_cast<uint8_t>((77u * p[0] + 150u * p[1] + 29u * p[2]) >> 8);
                    } else {
                        drow[x] = p[0];
                    }
                }
            }
            return true;
        }

        bool downsampleMaskToValid(const core::Tensor& mask, const int dst_w, const int dst_h,
                                   std::vector<uint8_t>& out) {
            if (!isValidCpuMaskU8(mask) || dst_w <= 4 || dst_h <= 4)
                return false;
            const int src_h = static_cast<int>(mask.shape()[0]);
            const int src_w = static_cast<int>(mask.shape()[1]);
            const uint8_t* src = mask.ptr<uint8_t>();
            out.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h));
            for (int y = 0; y < dst_h; ++y) {
                const int sy = std::clamp(int((double(y) + 0.5) * double(src_h) / double(dst_h)), 0, src_h - 1);
                const uint8_t* srow = src + static_cast<size_t>(sy) * static_cast<size_t>(src_w);
                uint8_t* drow = out.data() + static_cast<size_t>(y) * static_cast<size_t>(dst_w);
                for (int x = 0; x < dst_w; ++x) {
                    const int sx = std::clamp(int((double(x) + 0.5) * double(src_w) / double(dst_w)), 0, src_w - 1);
                    drow[x] = srow[sx] != 0 ? 1 : 0;
                }
            }
            return true;
        }

        // Excludes constant near-black outer circular fisheye vignette corners (seeded strictly from
        // the 4 image corners) so black lens borders never masquerade as bottom-anchored scene occluders
        // or depress upper-scene camera motion statistics.
        void excludeCornerVignette(const std::vector<uint8_t>& max_gray, const int w, const int h,
                                   std::vector<uint8_t>& valid) {
            const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h);
            if (max_gray.size() != total || valid.size() != total)
                return;
            constexpr uint8_t kVignetteMaxGray = 4;
            std::vector<int> queue;
            std::vector<uint8_t> visited(total, 0);
            const std::array<std::pair<int, int>, 4> corners{{{0, 0}, {w - 1, 0}, {0, h - 1}, {w - 1, h - 1}}};
            for (const auto& [cx, cy] : corners) {
                const size_t idx = static_cast<size_t>(cy) * static_cast<size_t>(w) + static_cast<size_t>(cx);
                if (max_gray[idx] <= kVignetteMaxGray && !visited[idx]) {
                    visited[idx] = 1;
                    queue.push_back(static_cast<int>(idx));
                }
            }
            if (queue.empty())
                return;
            size_t head = 0;
            while (head < queue.size()) {
                const int cur = queue[head++];
                const int cy = cur / w;
                const int cx = cur % w;
                const int nx_arr[4] = {cx - 1, cx + 1, cx, cx};
                const int ny_arr[4] = {cy, cy, cy - 1, cy + 1};
                for (int d = 0; d < 4; ++d) {
                    const int nx = nx_arr[d];
                    const int ny = ny_arr[d];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h)
                        continue;
                    const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(w) + static_cast<size_t>(nx);
                    if (!visited[nidx] && max_gray[nidx] <= kVignetteMaxGray) {
                        visited[nidx] = 1;
                        queue.push_back(static_cast<int>(nidx));
                    }
                }
            }
            // Only apply corner-vignette exclusion when black corners form a real vignette border
            // (and never erase an entire all-black frame).
            if (queue.size() >= 16 && queue.size() < total / 2) {
                for (const int idx : queue)
                    valid[static_cast<size_t>(idx)] = 0;
            }
        }

        // Binary morphological erosion/dilation on foreground (1 = masked, 0 = valid).
        void morphFilterForeground(std::vector<uint8_t>& fg, int w, int h, int radius, bool dilate) {
            if (radius <= 0 || w <= 0 || h <= 0)
                return;
            std::vector<uint8_t> tmp(fg.size(), 0);
            for (int y = 0; y < h; ++y) {
                const int y0 = std::max(0, y - radius);
                const int y1 = std::min(h - 1, y + radius);
                for (int x = 0; x < w; ++x) {
                    const int x0 = std::max(0, x - radius);
                    const int x1 = std::min(w - 1, x + radius);
                    uint8_t acc = dilate ? 0 : 1;
                    for (int ny = y0; ny <= y1; ++ny) {
                        const uint8_t* row = fg.data() + static_cast<size_t>(ny) * static_cast<size_t>(w);
                        for (int nx = x0; nx <= x1; ++nx) {
                            if (dilate)
                                acc |= row[nx];
                            else
                                acc &= row[nx];
                        }
                    }
                    tmp[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = acc;
                }
            }
            fg.swap(tmp);
        }

        size_t filterConnectedBlobs(std::vector<uint8_t>& fg, int w, int h, size_t min_area) {
            const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h);
            std::vector<uint8_t> visited(total, 0);
            std::vector<int> queue;
            queue.reserve(256);
            size_t kept_pixels = 0;
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t seed = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                    if (!fg[seed] || visited[seed])
                        continue;
                    queue.clear();
                    queue.push_back(static_cast<int>(seed));
                    visited[seed] = 1;
                    size_t head = 0;
                    while (head < queue.size()) {
                        const int cur = queue[head++];
                        const int cy = cur / w;
                        const int cx = cur % w;
                        const int nx_arr[4] = {cx - 1, cx + 1, cx, cx};
                        const int ny_arr[4] = {cy, cy, cy - 1, cy + 1};
                        for (int d = 0; d < 4; ++d) {
                            const int nx = nx_arr[d];
                            const int ny = ny_arr[d];
                            if (nx < 0 || nx >= w || ny < 0 || ny >= h)
                                continue;
                            const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(w) + static_cast<size_t>(nx);
                            if (fg[nidx] && !visited[nidx]) {
                                visited[nidx] = 1;
                                queue.push_back(static_cast<int>(nidx));
                            }
                        }
                    }
                    if (queue.size() < min_area) {
                        for (const int idx : queue)
                            fg[static_cast<size_t>(idx)] = 0;
                    } else {
                        kept_pixels += queue.size();
                    }
                }
            }
            return kept_pixels;
        }
        core::Tensor detectStaticOperatorTripodMaskFromGrays(
            const std::vector<std::vector<uint8_t>>& grays,
            const int w,
            const int h,
            const AutoMaskOptions& options,
            const std::vector<uint8_t>* external_valid = nullptr,
            bool* out_stationary_retry = nullptr) {
            if (out_stationary_retry)
                *out_stationary_retry = false;
            if (!options.enable_static_operator_tripod || grays.size() < 4)
                return {};
            const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h);

            std::vector<double> sum(total, 0.0);
            std::vector<double> sum_sq(total, 0.0);
            std::vector<uint8_t> max_gray(total, 0);
            size_t used = 0;
            for (const auto& gray : grays) {
                if (gray.size() != total)
                    continue;
                for (size_t i = 0; i < total; ++i) {
                    const double v = double(gray[i]);
                    sum[i] += v;
                    sum_sq[i] += v * v;
                    if (gray[i] > max_gray[i])
                        max_gray[i] = gray[i];
                }
                ++used;
            }
            if (used < 4)
                return {};

            std::vector<uint8_t> valid(total, 1);
            if (external_valid && external_valid->size() == total) {
                for (size_t i = 0; i < total; ++i)
                    valid[i] = (*external_valid)[i] ? 1 : 0;
            }
            excludeCornerVignette(max_gray, w, h, valid);

            // Measure global scene activity across valid upper-half pixels: if the camera itself is
            // stationary (almost zero temporal variance everywhere), signal stationary retry instead
            // of falsely masking scene background or permanently locking out detection.
            const int upper_rows = std::max(1, int(double(h) * (1.0 - std::clamp(options.nadir_band_fraction, 0.1f, 0.6f))));
            size_t upper_active = 0;
            size_t upper_total = 0;
            size_t valid_total = 0;
            const double inv_n = 1.0 / double(used);
            const double std_thresh_sq = double(options.static_std_threshold) * double(options.static_std_threshold);
            std::vector<uint8_t> low_var(total, 0);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                    if (!valid[i])
                        continue;
                    ++valid_total;
                    if (y < upper_rows)
                        ++upper_total;
                    const double mean = sum[i] * inv_n;
                    const double var = std::max(0.0, sum_sq[i] * inv_n - mean * mean);
                    if (var <= std_thresh_sq) {
                        low_var[i] = 1;
                    } else if (y < upper_rows) {
                        ++upper_active;
                    }
                }
            }
            if (valid_total < 32 || upper_total == 0)
                return {};
            // Require camera motion in the upper scene before classifying persistent bottom silhouettes as tripod/operator.
            if (double(upper_active) < 0.25 * double(upper_total)) {
                if (out_stationary_retry)
                    *out_stationary_retry = true;
                return {};
            }

            // Flood-fill valid low-variance pixels strictly anchored to the bottom valid border inside
            // the nadir band (never traversing through invalid/circular-fisheye vignette pixels).
            std::vector<uint8_t> fg(total, 0);
            std::vector<int> queue;
            queue.reserve(valid_total / 4);
            const int min_y = std::clamp(int(double(h) * (1.0 - std::clamp(options.nadir_band_fraction, 0.1f, 0.6f))), 0, h - 1);
            const int rim_x0 = int(double(w) * 0.20);
            const int rim_x1 = int(double(w) * 0.80);
            const int rim_min_y = std::max(min_y, int(double(h) * 0.82));
            for (int x = 0; x < w; ++x) {
                const size_t bot_idx = static_cast<size_t>(h - 1) * static_cast<size_t>(w) + static_cast<size_t>(x);
                if (valid[bot_idx] && low_var[bot_idx]) {
                    fg[bot_idx] = 1;
                    queue.push_back(static_cast<int>(bot_idx));
                } else if (x >= rim_x0 && x <= rim_x1) {
                    // For circular fisheye frames where y = h - 1 sits outside the lens circle,
                    // anchor strictly at the lowest valid pixel along the bottom nadir arc.
                    for (int y = h - 2; y >= rim_min_y; --y) {
                        const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                        if (valid[idx]) {
                            if (low_var[idx] && !fg[idx]) {
                                fg[idx] = 1;
                                queue.push_back(static_cast<int>(idx));
                            }
                            break;
                        }
                    }
                }
            }
            size_t head = 0;
            while (head < queue.size()) {
                const int cur = queue[head++];
                const int cy = cur / w;
                const int cx = cur % w;
                const int nx_arr[4] = {cx - 1, cx + 1, cx, cx};
                const int ny_arr[4] = {cy, cy, cy - 1, cy + 1};
                for (int d = 0; d < 4; ++d) {
                    const int nx = nx_arr[d];
                    const int ny = ny_arr[d];
                    if (nx < 0 || nx >= w || ny < min_y || ny >= h)
                        continue;
                    const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(w) + static_cast<size_t>(nx);
                    if (valid[nidx] && low_var[nidx] && !fg[nidx]) {
                        fg[nidx] = 1;
                        queue.push_back(static_cast<int>(nidx));
                    }
                }
            }

            const size_t min_area = std::max<size_t>(8, size_t(double(valid_total) * double(options.min_blob_fraction)));
            const size_t kept = filterConnectedBlobs(fg, w, h, min_area);
            if (kept == 0 || double(kept) > double(valid_total) * double(options.max_masked_fraction))
                return {};
            morphFilterForeground(fg, w, h, std::max(1, options.dilation_radius), true);

            auto mask = core::Tensor::empty({static_cast<size_t>(h), static_cast<size_t>(w)},
                                            core::Device::CPU, core::DataType::UInt8);
            uint8_t* dst = mask.ptr<uint8_t>();
            for (size_t i = 0; i < total; ++i)
                dst[i] = fg[i] ? 0 : 255;
            return mask;
        }

        core::Tensor detectDynamicMotionMaskFromGrays(
            const std::vector<uint8_t>& prev_g,
            const std::vector<uint8_t>& curr_g,
            const int w,
            const int h,
            const AutoMaskOptions& options,
            const std::vector<uint8_t>* external_valid = nullptr) {
            const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h);
            if (!options.enable_dynamic_motion || prev_g.size() != total || curr_g.size() != total)
                return {};
            const bool has_valid = external_valid && external_valid->size() == total;
            const auto is_valid_px = [&](const size_t idx) -> bool {
                return !has_valid || (*external_valid)[idx] != 0;
            };

            // Estimate dominant global camera shift (dx, dy) via robust median across textured blocks.
            constexpr int kGridX = 8;
            constexpr int kGridY = 6;
            constexpr int kSearchR = 6;
            const int bw = std::max(6, w / kGridX);
            const int bh = std::max(6, h / kGridY);
            std::vector<int> block_dx;
            std::vector<int> block_dy;
            block_dx.reserve(kGridX * kGridY);
            block_dy.reserve(kGridX * kGridY);

            for (int gy = 0; gy < kGridY; ++gy) {
                const int y0 = std::max(kSearchR, gy * bh);
                const int y1 = std::min(h - kSearchR, (gy + 1) * bh);
                for (int gx = 0; gx < kGridX; ++gx) {
                    const int x0 = std::max(kSearchR, gx * bw);
                    const int x1 = std::min(w - kSearchR, (gx + 1) * bw);
                    if (x1 - x0 < 4 || y1 - y0 < 4)
                        continue;
                    double mean = 0.0, mean_sq = 0.0;
                    int cnt = 0;
                    int block_total = 0;
                    for (int y = y0; y < y1; y += 2) {
                        for (int x = x0; x < x1; x += 2) {
                            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                            ++block_total;
                            if (!is_valid_px(idx))
                                continue;
                            const double v = double(curr_g[idx]);
                            mean += v;
                            mean_sq += v * v;
                            ++cnt;
                        }
                    }
                    if (cnt == 0 || cnt * 2 < block_total)
                        continue;
                    mean /= cnt;
                    const double var = mean_sq / cnt - mean * mean;
                    if (var < 25.0)
                        continue;

                    auto block_sad = [&](const int dx, const int dy) -> int64_t {
                        int64_t sad = 0;
                        for (int y = y0; y < y1; y += 2) {
                            const uint8_t* crow = curr_g.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
                            const uint8_t* prow = prev_g.data() + static_cast<size_t>(y - dy) * static_cast<size_t>(w);
                            for (int x = x0; x < x1; x += 2)
                                sad += std::abs(int(crow[x]) - int(prow[x - dx]));
                        }
                        return sad;
                    };

                    int best_dx = 0, best_dy = 0;
                    int64_t best_sad = block_sad(0, 0);
                    // Coarse 2-px step then 1-px refine.
                    for (int dy = -kSearchR; dy <= kSearchR; dy += 2) {
                        for (int dx = -kSearchR; dx <= kSearchR; dx += 2) {
                            const int64_t s = block_sad(dx, dy);
                            if (s < best_sad) {
                                best_sad = s;
                                best_dx = dx;
                                best_dy = dy;
                            }
                        }
                    }
                    const int cx = best_dx, cy = best_dy;
                    for (int dy = std::max(-kSearchR, cy - 1); dy <= std::min(kSearchR, cy + 1); ++dy) {
                        for (int dx = std::max(-kSearchR, cx - 1); dx <= std::min(kSearchR, cx + 1); ++dx) {
                            const int64_t s = block_sad(dx, dy);
                            if (s < best_sad) {
                                best_sad = s;
                                best_dx = dx;
                                best_dy = dy;
                            }
                        }
                    }
                    block_dx.push_back(best_dx);
                    block_dy.push_back(best_dy);
                }
            }

            int global_dx = 0, global_dy = 0;
            if (!block_dx.empty()) {
                std::nth_element(block_dx.begin(), block_dx.begin() + block_dx.size() / 2, block_dx.end());
                std::nth_element(block_dy.begin(), block_dy.begin() + block_dy.size() / 2, block_dy.end());
                global_dx = block_dx[block_dx.size() / 2];
                global_dy = block_dy[block_dy.size() / 2];
            }

            // Ego-motion-compensated residual with local gradient tolerance to reject thin static edges.
            std::vector<uint8_t> fg(total, 0);
            const float thresh = std::max(8.0f, options.motion_residual_threshold);
            for (int y = 1; y < h - 1; ++y) {
                const int py = y - global_dy;
                if (py < 1 || py >= h - 1)
                    continue;
                for (int x = 1; x < w - 1; ++x) {
                    const int px = x - global_dx;
                    if (px < 1 || px >= w - 1)
                        continue;
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                    const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(w) + static_cast<size_t>(px);
                    if (!is_valid_px(idx) || !is_valid_px(pidx))
                        continue;
                    const float diff = std::abs(float(curr_g[idx]) - float(prev_g[pidx]));
                    const float gx = std::abs(float(curr_g[idx + 1]) - float(curr_g[idx - 1]));
                    const float gy = std::abs(float(curr_g[idx + w]) - float(curr_g[idx - w]));
                    const float grad = 0.5f * std::max(gx, gy);
                    if (diff - 0.35f * grad >= thresh)
                        fg[idx] = 1;
                }
            }

            // Morphological opening removes isolated noise speckles before connected-component filtering.
            morphFilterForeground(fg, w, h, 1, false);
            morphFilterForeground(fg, w, h, 1, true);
            const size_t min_area = std::max<size_t>(8, size_t(double(total) * double(options.min_blob_fraction)));
            const size_t kept = filterConnectedBlobs(fg, w, h, min_area);
            if (kept == 0 || double(kept) > double(total) * double(options.max_masked_fraction))
                return {};
            morphFilterForeground(fg, w, h, std::max(1, options.dilation_radius), true);

            auto mask = core::Tensor::empty({static_cast<size_t>(h), static_cast<size_t>(w)},
                                            core::Device::CPU, core::DataType::UInt8);
            uint8_t* dst = mask.ptr<uint8_t>();
            for (size_t i = 0; i < total; ++i)
                dst[i] = fg[i] ? 0 : 255;
            return mask;
        }
    } // namespace

    core::Tensor detectStaticOperatorTripodMask(
        const std::vector<core::Tensor>& frames_rgb_u8,
        const AutoMaskOptions& options) {
        if (!options.enable_static_operator_tripod || frames_rgb_u8.size() < 4)
            return {};
        const int w = std::clamp(options.work_width, 32, 320);
        const int h = std::clamp(options.work_height, 24, 240);
        std::vector<std::vector<uint8_t>> grays;
        grays.reserve(frames_rgb_u8.size());
        for (const auto& f : frames_rgb_u8) {
            std::vector<uint8_t> g;
            if (downsampleRgbToGray(f, w, h, g))
                grays.push_back(std::move(g));
        }
        return detectStaticOperatorTripodMaskFromGrays(grays, w, h, options);
    }

    core::Tensor detectDynamicMotionMask(
        const core::Tensor& prev_rgb_u8,
        const core::Tensor& curr_rgb_u8,
        const AutoMaskOptions& options) {
        if (!options.enable_dynamic_motion || !prev_rgb_u8.is_valid() || !curr_rgb_u8.is_valid())
            return {};
        const int w = std::clamp(options.work_width, 32, 320);
        const int h = std::clamp(options.work_height, 24, 240);
        std::vector<uint8_t> prev_g, curr_g;
        if (!downsampleRgbToGray(prev_rgb_u8, w, h, prev_g) ||
            !downsampleRgbToGray(curr_rgb_u8, w, h, curr_g)) {
            return {};
        }
        return detectDynamicMotionMaskFromGrays(prev_g, curr_g, w, h, options);
    }

    AutoDynamicMasker::AutoDynamicMasker(AutoMaskOptions options) : options_(options) {}

    void AutoDynamicMasker::reset() { lenses_.clear(); }

    core::Tensor AutoDynamicMasker::processFrame(const size_t lens,
                                                 const core::Tensor& rgb_u8,
                                                 const core::Tensor& existing_valid_mask,
                                                 core::Tensor* automatic_only) {
        if (automatic_only)
            *automatic_only = {};
        if (!rgb_u8.is_valid() || rgb_u8.ndim() < 2)
            return existing_valid_mask;
        if (!options_.enable_static_operator_tripod && !options_.enable_dynamic_motion)
            return existing_valid_mask;
        if (lens >= lenses_.size())
            lenses_.resize(lens + 1);

        auto& st = lenses_[lens];
        const int native_h = static_cast<int>(rgb_u8.shape()[0]);
        const int native_w = static_cast<int>(rgb_u8.shape()[1]);
        const int work_w = std::clamp(options_.work_width, 32, 320);
        const int work_h = std::clamp(options_.work_height, 24, 240);

        std::vector<uint8_t> curr_gray;
        if (!downsampleRgbToGray(rgb_u8, work_w, work_h, curr_gray))
            return existing_valid_mask;
        std::vector<uint8_t> valid_lowres;
        const bool have_valid_lowres =
            downsampleMaskToValid(existing_valid_mask, work_w, work_h, valid_lowres);
        const std::vector<uint8_t>* valid_ptr = have_valid_lowres ? &valid_lowres : nullptr;

        if (options_.enable_static_operator_tripod && !st.static_evaluated) {
            const size_t target_warmup = std::max<size_t>(4, options_.static_warmup_frames);
            if (st.warmup_grays.size() >= target_warmup) {
                st.warmup_grays.erase(st.warmup_grays.begin());
            }
            st.warmup_grays.push_back(curr_gray);
            if (st.warmup_grays.size() >= target_warmup) {
                bool stationary_retry = false;
                st.cached_static_mask = detectStaticOperatorTripodMaskFromGrays(
                    st.warmup_grays, work_w, work_h, options_, valid_ptr, &stationary_retry);
                ++st.static_warmup_attempts;
                constexpr size_t kMaxStationaryRetries = 64;
                if (!stationary_retry || st.static_warmup_attempts >= kMaxStationaryRetries) {
                    st.warmup_grays.clear();
                    st.warmup_grays.shrink_to_fit();
                    st.static_evaluated = true;
                }
            }
        }

        core::Tensor dyn_mask;
        if (options_.enable_dynamic_motion && !st.prev_gray.empty()) {
            dyn_mask = detectDynamicMotionMaskFromGrays(
                st.prev_gray, curr_gray, work_w, work_h, options_, valid_ptr);
        }
        st.prev_gray = std::move(curr_gray);

        const bool has_static = isValidCpuMaskU8(st.cached_static_mask);
        const bool has_dyn = isValidCpuMaskU8(dyn_mask);
        if (!has_static && !has_dyn)
            return existing_valid_mask;

        auto out = core::Tensor::empty({static_cast<size_t>(native_h), static_cast<size_t>(native_w)},
                                       core::Device::CPU, core::DataType::UInt8);
        uint8_t* dst = out.ptr<uint8_t>();
        const size_t total = static_cast<size_t>(native_w) * static_cast<size_t>(native_h);
        if (isValidCpuMaskU8(existing_valid_mask) &&
            static_cast<int>(existing_valid_mask.shape()[1]) == native_w &&
            static_cast<int>(existing_valid_mask.shape()[0]) == native_h) {
            std::memcpy(dst, existing_valid_mask.ptr<uint8_t>(), total);
        } else {
            std::memset(dst, 255, total);
            if (isValidCpuMaskU8(existing_valid_mask)) {
                applyMaskAndNearest(dst, native_w, native_h, existing_valid_mask.ptr<uint8_t>(),
                                    static_cast<int>(existing_valid_mask.shape()[1]),
                                    static_cast<int>(existing_valid_mask.shape()[0]));
            }
        }
        const auto apply_automatic = [&](uint8_t* pixels, const int w, const int h) {
            if (has_static) {
                applyMaskAndNearest(pixels, w, h, st.cached_static_mask.ptr<uint8_t>(),
                                    static_cast<int>(st.cached_static_mask.shape()[1]),
                                    static_cast<int>(st.cached_static_mask.shape()[0]));
            }
            if (has_dyn) {
                applyMaskAndNearest(pixels, w, h, dyn_mask.ptr<uint8_t>(),
                                    static_cast<int>(dyn_mask.shape()[1]),
                                    static_cast<int>(dyn_mask.shape()[0]));
            }
        };
        apply_automatic(dst, native_w, native_h);
        if (automatic_only && (has_static || has_dyn)) {
            *automatic_only = core::Tensor::full({size_t(work_h), size_t(work_w)}, 255.0f,
                                                 core::Device::CPU, core::DataType::UInt8);
            apply_automatic(automatic_only->ptr<uint8_t>(), work_w, work_h);
        }
        return out;
    }

    lfs::Result<size_t> resolveSlamCameraMaskTarget(
        const std::string_view camera,
        const size_t lens_count,
        const std::span<const std::string> lens_names,
        const std::span<const std::filesystem::path> lens_paths) {
        const auto fail = [](std::string message) -> lfs::Result<size_t> {
            return lfs::make_error({
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::IO,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        };
        if (lens_count == 0)
            return fail("SLAM capture has no active lenses");
        const size_t active_lenses = std::min(lens_count, CaptureMaskSpec::kMaxMaskLenses);

        std::vector<size_t> name_matches;
        const size_t name_limit = std::min(lens_names.size(), active_lenses);
        for (size_t i = 0; i < name_limit; ++i) {
            if (!lens_names[i].empty() && lens_names[i] == camera)
                name_matches.push_back(i);
        }
        if (name_matches.size() == 1)
            return name_matches.front();
        if (name_matches.size() > 1) {
            return fail(std::format(
                "Ambiguous SLAM camera selector '{}' matches {} lenses", camera, name_matches.size()));
        }

        std::vector<size_t> path_matches;
        const size_t path_limit = std::min(lens_paths.size(), active_lenses);
        for (size_t i = 0; i < path_limit; ++i) {
            if (lens_paths[i].empty())
                continue;
            const auto stem = core::path_to_utf8(lens_paths[i].stem());
            const auto filename = core::path_to_utf8(lens_paths[i].filename());
            const auto parent = core::path_to_utf8(lens_paths[i].parent_path().filename());
            if ((!stem.empty() && camera == stem) ||
                (!filename.empty() && camera == filename) ||
                (!parent.empty() && camera == parent)) {
                path_matches.push_back(i);
            }
        }
        if (path_matches.size() == 1)
            return path_matches.front();
        if (path_matches.size() > 1) {
            return fail(std::format(
                "Ambiguous SLAM camera selector '{}' matches {} capture sources", camera, path_matches.size()));
        }

        std::string lower(camera);
        std::ranges::transform(lower, lower.begin(), [](const unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (lower == "front" || lower == "left") {
            if (active_lenses == 2)
                return size_t{0};
            return fail(std::format(
                "SLAM camera selector '{}' requires a 2-lens capture (capture has {} lens(es))",
                camera, active_lenses));
        }
        if (lower == "back" || lower == "rear" || lower == "right") {
            if (active_lenses == 2)
                return size_t{1};
            return fail(std::format(
                "SLAM camera selector '{}' requires a 2-lens capture (capture has {} lens(es))",
                camera, active_lenses));
        }

        std::string_view digits = lower;
        for (const std::string_view prefix : {"lens_", "lens", "cam_", "cam"}) {
            if (digits.starts_with(prefix)) {
                digits.remove_prefix(prefix.size());
                break;
            }
        }
        if (!digits.empty() && std::ranges::all_of(digits, [](const char c) {
                return std::isdigit(static_cast<unsigned char>(c)) != 0;
            })) {
            size_t idx = 0;
            auto [ptr, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), idx);
            if (ec == std::errc{} && ptr == digits.data() + digits.size()) {
                if (idx < active_lenses)
                    return idx;
                return fail(std::format(
                    "SLAM camera selector '{}' targets lens {}, but capture has only {} lens(es)",
                    camera, idx, active_lenses));
            }
        }

        return fail(std::format(
            "Unknown SLAM camera selector '{}' (capture has {} lens(es); use 0..{}, lens0/cam0, or omit CAMERA: for all lenses)",
            camera, active_lenses, active_lenses - 1));
    }

    std::optional<double> detectPhotometricFisheyeApertureRadius(
        const uint8_t* const rgb_hwc,
        const int width,
        const int height,
        const double cx,
        const double cy,
        const double inset_fraction) {
        if (!rgb_hwc || width < 48 || height < 48 ||
            !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(inset_fraction)) {
            return std::nullopt;
        }
        const auto patch_max = [&](const int x0, const int y0) {
            int mx = 0;
            const int x1 = std::min(width, x0 + 12);
            const int y1 = std::min(height, y0 + 12);
            for (int y = std::max(0, y0); y < y1; ++y) {
                const uint8_t* row = rgb_hwc + static_cast<size_t>(y) * static_cast<size_t>(width) * 3u;
                for (int x = std::max(0, x0); x < x1; ++x) {
                    mx = std::max({mx, int(row[3 * x]), int(row[3 * x + 1]), int(row[3 * x + 2])});
                }
            }
            return mx;
        };
        if (patch_max(0, 0) > 20 || patch_max(width - 12, 0) > 20 ||
            patch_max(0, height - 12) > 20 || patch_max(width - 12, height - 12) > 20) {
            return std::nullopt;
        }

        const double min_dim = static_cast<double>(std::min(width, height));
        const double r_min_side = 0.5 * min_dim;
        const double r_bound = 0.5 * std::hypot(static_cast<double>(width), static_cast<double>(height));

        // Upper bound from inward ray scan (95th percentile of max(RGB) > 20).
        std::vector<double> ray_radii;
        ray_radii.reserve(72);
        for (int ai = 0; ai < 72; ++ai) {
            const double phi = (2.0 * 3.14159265358979323846 * static_cast<double>(ai)) / 72.0;
            const double dx = std::cos(phi);
            const double dy = std::sin(phi);
            double outer_bright = 0.0;
            for (int step = static_cast<int>(std::ceil(r_bound)); step >= 16; --step) {
                const int x = static_cast<int>(std::lround(cx + dx * static_cast<double>(step)));
                const int y = static_cast<int>(std::lround(cy + dy * static_cast<double>(step)));
                if (x < 0 || y < 0 || x >= width || y >= height)
                    continue;
                const uint8_t* px = rgb_hwc + (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
                if (std::max({px[0], px[1], px[2]}) > 20) {
                    outer_bright = static_cast<double>(step);
                    break;
                }
            }
            if (outer_bright > 16.0)
                ray_radii.push_back(outer_bright);
        }
        if (ray_radii.size() < 24)
            return std::nullopt;
        std::sort(ray_radii.begin(), ray_radii.end());
        const double r_outer95 = ray_radii[static_cast<size_t>(0.95 * static_cast<double>(ray_radii.size() - 1))];

        // Build radial luminance rings from 0.55 * r_min_side outward to detect optical bezel / dark vignette cliffs.
        constexpr int kAzimuths = 144;
        std::array<double, kAzimuths> cos_a{}, sin_a{};
        for (int a = 0; a < kAzimuths; ++a) {
            const double phi = (2.0 * 3.14159265358979323846 * static_cast<double>(a)) / static_cast<double>(kAzimuths);
            cos_a[a] = std::cos(phi);
            sin_a[a] = std::sin(phi);
        }

        const double dr = std::max(1.0, min_dim / 256.0);
        const double r_ref_lo = 0.55 * r_min_side;
        const double r_ref_hi = 0.78 * r_min_side;
        const double r_scan_hi = r_bound;

        constexpr int kSectors = 8;
        constexpr int kAzPerSector = kAzimuths / kSectors;
        std::vector<uint8_t> ref_luma;
        std::array<std::vector<uint8_t>, kSectors> sec_ref_luma;
        size_t ref_dark = 0;
        ref_luma.reserve(kAzimuths * 32);
        for (double r = r_ref_lo; r < r_ref_hi; r += dr) {
            for (int a = 0; a < kAzimuths; ++a) {
                const int x = static_cast<int>(std::lround(cx + cos_a[a] * r));
                const int y = static_cast<int>(std::lround(cy + sin_a[a] * r));
                if (x < 0 || y < 0 || x >= width || y >= height)
                    continue;
                const uint8_t* px = rgb_hwc + (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
                const uint8_t luma = static_cast<uint8_t>((54u * px[0] + 183u * px[1] + 19u * px[2]) >> 8);
                ref_luma.push_back(luma);
                sec_ref_luma[std::min(kSectors - 1, a / kAzPerSector)].push_back(luma);
                if (std::max({px[0], px[1], px[2]}) < 30)
                    ++ref_dark;
            }
        }

        if (ref_luma.size() < 64)
            return std::nullopt;
        std::sort(ref_luma.begin(), ref_luma.end());
        const double ref_p10 = static_cast<double>(ref_luma[ref_luma.size() / 10u]);
        const double ref_p50 = static_cast<double>(ref_luma[ref_luma.size() / 2u]);
        const double ref_dark_frac = static_cast<double>(ref_dark) / static_cast<double>(ref_luma.size());
        // Night / uniformly dark scene protection: abstain rather than clipping dark valid scenes.
        if (ref_p50 < 40.0 || ref_p10 < 15.0 || ref_dark_frac > 0.25)
            return std::nullopt;

        double r_raw = r_outer95;
        {
            std::array<double, kSectors> sec_ref_med{};
            for (int s = 0; s < kSectors; ++s) {
                if (sec_ref_luma[s].size() >= 8) {
                    std::sort(sec_ref_luma[s].begin(), sec_ref_luma[s].end());
                    sec_ref_med[s] = static_cast<double>(sec_ref_luma[s][sec_ref_luma[s].size() / 2u]);
                } else {
                    sec_ref_med[s] = ref_p50;
                }
            }

            struct RingStat {
                double r = 0.0;
                double p10 = 0.0;
                double p50 = 0.0;
                double dark_frac = 0.0;
                double med_ratio = 1.0;
                int pop_sectors = 0;
                int sectors_ge65 = 0;
                int sectors_lt25 = 0;
                bool dark_cliff = false;
            };
            std::vector<RingStat> rings;
            std::vector<uint8_t> ring_luma;
            std::array<std::vector<uint8_t>, kSectors> sec_luma;
            std::array<size_t, kSectors> sec_dark{};
            ring_luma.reserve(kAzimuths);
            for (auto& sl : sec_luma)
                sl.reserve(kAzPerSector);
            int baffle_ri = -1;
            for (double r = r_ref_hi; r <= r_scan_hi; r += dr) {
                ring_luma.clear();
                for (int s = 0; s < kSectors; ++s) {
                    sec_luma[s].clear();
                    sec_dark[s] = 0;
                }
                size_t dark_cnt = 0;
                for (int a = 0; a < kAzimuths; ++a) {
                    const int x = static_cast<int>(std::lround(cx + cos_a[a] * r));
                    const int y = static_cast<int>(std::lround(cy + sin_a[a] * r));
                    if (x < 0 || y < 0 || x >= width || y >= height)
                        continue;
                    const uint8_t* px = rgb_hwc + (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
                    const uint8_t luma = static_cast<uint8_t>((54u * px[0] + 183u * px[1] + 19u * px[2]) >> 8);
                    const bool is_dark = std::max({px[0], px[1], px[2]}) < 30;
                    ring_luma.push_back(luma);
                    const int sec = std::min(kSectors - 1, a / kAzPerSector);
                    sec_luma[sec].push_back(luma);
                    if (is_dark) {
                        ++dark_cnt;
                        ++sec_dark[sec];
                    }
                }
                if (ring_luma.size() < 24)
                    continue;
                std::sort(ring_luma.begin(), ring_luma.end());
                const double p10 = static_cast<double>(ring_luma[ring_luma.size() / 10u]);
                const double p50 = static_cast<double>(ring_luma[ring_luma.size() / 2u]);
                const double df = static_cast<double>(dark_cnt) / static_cast<double>(ring_luma.size());

                // Multi-sector normalized radial transmission + azimuth consensus: handles bright
                // overcast sky vs ground while rejecting single-sector dark foreground objects.
                int populated_sectors = 0;
                int dark_sectors = 0;
                int sectors_ge65 = 0;
                int sectors_lt25 = 0;
                std::vector<double> sec_ratios;
                sec_ratios.reserve(kSectors);
                for (int s = 0; s < kSectors; ++s) {
                    if (sec_luma[s].size() < 6)
                        continue;
                    ++populated_sectors;
                    std::sort(sec_luma[s].begin(), sec_luma[s].end());
                    const double sp10 = static_cast<double>(sec_luma[s][sec_luma[s].size() / 10u]);
                    const double sp50 = static_cast<double>(sec_luma[s][sec_luma[s].size() / 2u]);
                    const double sdf = static_cast<double>(sec_dark[s]) / static_cast<double>(sec_luma[s].size());
                    const double ratio = (sec_ref_med[s] >= 15.0) ? (sp50 / sec_ref_med[s]) : 1.0;
                    sec_ratios.push_back(ratio);
                    if (ratio >= 0.65)
                        ++sectors_ge65;
                    if (ratio < 0.25 || sp50 <= 20.0)
                        ++sectors_lt25;
                    const bool sec_cliff =
                        (sp50 <= 24.0) ||
                        (sec_ref_med[s] >= 35.0 && ratio <= 0.40 && sdf >= std::max(0.25, ref_dark_frac + 0.15)) ||
                        (ref_p10 >= 28.0 && sp10 <= 0.35 * ref_p10 && sdf >= std::max(0.25, ref_dark_frac + 0.15)) ||
                        (ref_p50 >= 55.0 && sp50 <= 0.35 * ref_p50 && sdf >= 0.30);
                    if (sec_cliff)
                        ++dark_sectors;
                }
                double med_ratio = 1.0;
                if (!sec_ratios.empty()) {
                    std::sort(sec_ratios.begin(), sec_ratios.end());
                    med_ratio = sec_ratios[sec_ratios.size() / 2u];
                }
                const bool sector_consensus =
                    populated_sectors >= 4 && (dark_sectors * 8 >= populated_sectors * 5);
                const bool global_cliff =
                    (p50 <= 22.0) ||
                    (ref_p10 >= 32.0 && p10 <= 0.35 * ref_p10 && df >= std::max(0.25, ref_dark_frac + 0.18)) ||
                    (ref_p50 >= 55.0 && p50 <= 0.35 * ref_p50 && df >= 0.30);
                if (baffle_ri < 0 && populated_sectors >= 4 && sectors_lt25 * 4 >= populated_sectors * 3)
                    baffle_ri = static_cast<int>(rings.size());
                rings.push_back(RingStat{r, p10, p50, df, med_ratio, populated_sectors, sectors_ge65,
                                         sectors_lt25, global_cliff && sector_consensus});
            }

            const size_t persist_span = static_cast<size_t>(std::max(2.0, std::round(0.04 * min_dim / dr)));
            for (size_t i = 0; i + 1 < rings.size(); ++i) {
                if (!rings[i].dark_cliff || !rings[i + 1].dark_cliff)
                    continue;
                // Confirm darkening persists outward (rejects isolated dark foreground objects near the rim).
                const size_t end = std::min(rings.size(), i + persist_span);
                double sum_df = 0.0;
                double sum_p50 = 0.0;
                for (size_t j = i; j < end; ++j) {
                    sum_df += rings[j].dark_frac;
                    sum_p50 += rings[j].p50;
                }
                const double cnt = static_cast<double>(end - i);
                if ((sum_df / cnt) >= 0.35 || (sum_p50 / cnt) <= 0.45 * std::max(1.0, ref_p50)) {
                    r_raw = std::min(r_raw, rings[i].r);
                    break;
                }
            }

            // Also walk inward from the hard optical baffle using per-sector normalized transmission so
            // overexposed sky sectors cannot hide severe radial vignetting on the ground/building rim.
            if (baffle_ri >= 0) {
                for (int ri = baffle_ri; ri >= 0; --ri) {
                    const auto& rg = rings[static_cast<size_t>(ri)];
                    if (rg.pop_sectors >= 4 && rg.med_ratio >= 0.75 && rg.sectors_ge65 * 8 >= rg.pop_sectors * 5) {
                        r_raw = std::min(r_raw, rg.r);
                        break;
                    }
                }
            }
        }

        const double inset = std::max(0.0, inset_fraction) * min_dim;
        double r_keep = r_raw - inset;
        // Circular fisheyes with dark corners sit inside or near the inscribed sensor circle; never spill past it into bezel crescents.
        r_keep = std::min(r_keep, 0.490 * min_dim);
        if (r_keep > 32.0 && r_keep < 0.495 * std::hypot(static_cast<double>(width), static_cast<double>(height))) {
            return r_keep;
        }
        return std::nullopt;
    }

} // namespace lfs::slam
