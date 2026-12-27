/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "sky_mask_tracker.hpp"

#include "depth_orientation.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/nn/models/da3_default.hpp>
#include <core/path_utils.hpp>
#include <numbers>
#include <utility>

namespace lfs::slam {
    namespace {
        // Separable box erosion of valid (nonzero) mask pixels where out-of-bounds is treated
        // as valid so only interior sky regions expand outward by `radius` pixels.
        std::vector<uint8_t> erodeValidMaskU8(const std::vector<uint8_t>& src,
                                              const int w,
                                              const int h,
                                              const int radius) {
            const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h);
            if (radius <= 0 || w <= 0 || h <= 0 || src.size() != total)
                return src;
            std::vector<uint8_t> tmp(total, 0);
            std::vector<uint8_t> out(total, 0);
            for (int y = 0; y < h; ++y) {
                const uint8_t* row = src.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
                uint8_t* dst_row = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
                int run = radius;
                for (int x = 0; x < w; ++x) {
                    run = row[x] ? (run + 1) : 0;
                    dst_row[x] = (run > radius) ? 255 : 0;
                }
                run = radius;
                for (int x = w - 1; x >= 0; --x) {
                    run = row[x] ? (run + 1) : 0;
                    if (run <= radius)
                        dst_row[x] = 0;
                }
            }
            for (int x = 0; x < w; ++x) {
                int run = radius;
                for (int y = 0; y < h; ++y) {
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                    run = tmp[idx] ? (run + 1) : 0;
                    out[idx] = (run > radius) ? 255 : 0;
                }
                run = radius;
                for (int y = h - 1; y >= 0; --y) {
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                    run = tmp[idx] ? (run + 1) : 0;
                    if (run <= radius)
                        out[idx] = 0;
                }
            }
            return out;
        }

        double rotationAngleDeg(const Eigen::Matrix3d& R_a, const Eigen::Matrix3d& R_b) {
            const Eigen::Matrix3d dR = R_a * R_b.transpose();
            const double tr = std::clamp(0.5 * (dR.trace() - 1.0), -1.0, 1.0);
            return std::acos(tr) * (180.0 / std::numbers::pi);
        }

        std::filesystem::path resolveExistingDa3Weights(const std::filesystem::path& configured) {
            std::filesystem::path candidate = configured;
            if (candidate.empty())
                candidate = core::nn::models::defaultDa3WeightsPath();
            std::error_code ec;
            if (!candidate.empty() && core::native_fs::is_regular_file(candidate, ec) && !ec)
                return candidate;
            return {};
        }
    } // namespace

    std::vector<uint8_t> buildActiveLensPixelMask(
        const uint8_t* max_rgb,
        const int width,
        const int height) {
        if (!max_rgb || width < 8 || height < 8)
            return {};
        const size_t w = static_cast<size_t>(width);
        const size_t h = static_cast<size_t>(height);
        const size_t total = w * h;
        constexpr uint8_t kBorderBlackMaxVal = 8;

        const std::array<std::pair<int, int>, 4> corners{{{0, 0}, {width - 1, 0}, {0, height - 1}, {width - 1, height - 1}}};
        for (const auto& [cx, cy] : corners) {
            if (max_rgb[static_cast<size_t>(cy) * w + static_cast<size_t>(cx)] > kBorderBlackMaxVal)
                return {};
        }

        std::vector<uint8_t> active(total, uint8_t{1});
        std::vector<int> queue;
        queue.reserve(total / 4u);
        for (const auto& [cx, cy] : corners) {
            const size_t idx = static_cast<size_t>(cy) * w + static_cast<size_t>(cx);
            if (active[idx] != 0) {
                active[idx] = 0;
                queue.push_back(static_cast<int>(idx));
            }
        }
        size_t head = 0;
        while (head < queue.size()) {
            const int cur = queue[head++];
            const int cy = cur / width;
            const int cx = cur % width;
            const int nx_arr[4] = {cx - 1, cx + 1, cx, cx};
            const int ny_arr[4] = {cy, cy, cy - 1, cy + 1};
            for (int d = 0; d < 4; ++d) {
                const int nx = nx_arr[d];
                const int ny = ny_arr[d];
                if (nx < 0 || nx >= width || ny < 0 || ny >= height)
                    continue;
                const size_t nidx = static_cast<size_t>(ny) * w + static_cast<size_t>(nx);
                if (active[nidx] != 0 && max_rgb[nidx] <= kBorderBlackMaxVal) {
                    active[nidx] = 0;
                    queue.push_back(static_cast<int>(nidx));
                }
            }
        }
        // Only apply exclusion when black corner regions represent a genuine outside-circle /
        // letterbox border while preserving at least 25% active sensor area (never collapsing
        // denominators on lens-cap or pitch-black frames).
        if (queue.size() < 16u || queue.size() * 100u > total * 75u)
            return {};
        return active;
    }

    SkyValidMaskResult buildSkyValidMask(
        const float* sky_prob,
        const float* raw_depth,
        const int width,
        const int height,
        const float sky_threshold,
        const float erosion_margin_fraction,
        const uint8_t* active_pixel_mask) {
        SkyValidMaskResult out;
        if (!sky_prob || width <= 0 || height <= 0 || !std::isfinite(sky_threshold) || sky_threshold <= 0.0f)
            return out;

        const size_t w = static_cast<size_t>(width);
        const size_t h = static_cast<size_t>(height);
        const size_t count = w * h;
        // Match Da3Metric non-sky transition [sky_threshold - 0.05, sky_threshold + 0.05] -> [1, 0]:
        // confirmed sky corresponds to sky >= sky_threshold + 0.045, avoiding indoor white ceilings.
        const float sky_cutoff = sky_threshold + 0.045f;

        size_t active_pixels = 0;
        std::vector<uint8_t> raw_sky(count, uint8_t{0});
        for (size_t i = 0; i < count; ++i) {
            if (active_pixel_mask && active_pixel_mask[i] == 0)
                continue;
            ++active_pixels;
            const float s = sky_prob[i];
            if (!std::isfinite(s) || s < sky_cutoff)
                continue;
            if (raw_depth) {
                const float z = raw_depth[i];
                if (!std::isfinite(z) || !(z > 0.0f))
                    continue;
            }
            raw_sky[i] = 1;
        }

        // Suppress isolated single-pixel specks via 3x3 neighborhood confirmation (>= 2 sky pixels
        // in the 3x3 window) before applying horizon margin erosion.
        std::vector<uint8_t> raw_valid(count, uint8_t{255});
        size_t sky_pixels = 0;
        for (int y = 0; y < height; ++y) {
            const int y0 = std::max(0, y - 1);
            const int y1 = std::min(height - 1, y + 1);
            for (int x = 0; x < width; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + static_cast<size_t>(x);
                if (!raw_sky[idx])
                    continue;
                const int x0 = std::max(0, x - 1);
                const int x1 = std::min(width - 1, x + 1);
                int neighbors = 0;
                for (int ny = y0; ny <= y1 && neighbors < 2; ++ny) {
                    const uint8_t* nrow = raw_sky.data() + static_cast<size_t>(ny) * w;
                    for (int nx = x0; nx <= x1; ++nx) {
                        if (nrow[nx]) {
                            ++neighbors;
                            if (neighbors >= 2)
                                break;
                        }
                    }
                }
                if (neighbors >= 2) {
                    raw_valid[idx] = 0;
                    ++sky_pixels;
                }
            }
        }

        const size_t denom = active_pixel_mask ? active_pixels : count;
        out.width = width;
        out.height = height;
        out.raw_sky_fraction = denom > 0 ? float(double(sky_pixels) / double(denom)) : 0.0f;

        // Suppress tiny isolated speck false positives (< 0.5% of active frame) so erosion never eats valid structure.
        if (out.raw_sky_fraction < 0.005f) {
            out.valid_mask.assign(count, uint8_t{255});
            out.masked_sky_fraction = 0.0f;
            return out;
        }

        const int short_side = std::min(width, height);
        const int radius =
            erosion_margin_fraction > 0.0f
                ? std::clamp(int(std::lround(double(short_side) * double(erosion_margin_fraction))), 2, 12)
                : 0;
        out.valid_mask = erodeValidMaskU8(raw_valid, width, height, radius);

        size_t masked = 0;
        for (size_t i = 0; i < count; ++i) {
            if (active_pixel_mask && active_pixel_mask[i] == 0)
                continue;
            if (out.valid_mask[i] == 0)
                ++masked;
        }
        out.masked_sky_fraction = denom > 0 ? float(double(masked) / double(denom)) : 0.0f;
        return out;
    }

    SkyMaskTracker::SkyMaskTracker(SkyMaskConfig config, std::stop_token stop, ProbeFn custom_probe)
        : config_(std::move(config)),
          stop_(std::move(stop)),
          custom_probe_(std::move(custom_probe)) {
        if (!config_.enabled)
            return;
        config_.expected_lens_count = std::max<size_t>(1, config_.expected_lens_count);
        cycle_probed_.assign(config_.expected_lens_count, uint8_t{0});
        if (custom_probe_) {
            active_ = true;
            return;
        }
        resolved_weights_ = resolveExistingDa3Weights(config_.weights);
        if (!resolved_weights_.empty()) {
            active_ = true;
            LOG_DEBUG("SLAM sky filter enabled (cache-only DA3 sky head: {})",
                      core::path_to_utf8(resolved_weights_.filename()));
        } else {
            LOG_DEBUG("SLAM sky filter disabled: DA3 weights not present on disk");
        }
    }

    SkyMaskTracker::~SkyMaskTracker() {
        release();
    }

    void SkyMaskTracker::release() {
        depth_lease_ = {};
    }

    void SkyMaskTracker::resetForClip() {
        mode_ = Mode::Active;
        consecutive_no_sky_probes_ = 0;
        keyframes_since_probe_ = 0;
        last_sky_fraction_ = 0.0f;
        consecutive_failures_ = 0;
        next_retry_frame_ = 0;
        next_retry_timestamp_ = -1e9;
        cycle_probed_.assign(std::max<size_t>(1, config_.expected_lens_count), uint8_t{0});
        cycle_max_sky_ = 0.0f;
        wake_cycle_active_ = false;
        cycle_frame_index_ = UINT64_MAX;
        for (auto& l : lenses_) {
            l = LensRef{};
        }
    }

    void SkyMaskTracker::invalidateReference(const size_t lens_slot) {
        if (lens_slot >= lenses_.size())
            return;
        auto& l = lenses_[lens_slot];
        l.has_R_ref = false;
        l.has_valid_mask = false;
        l.valid_mask.clear();
        l.masked_sky_fraction = 0.0f;
    }

    void SkyMaskTracker::invalidateAllReferences() {
        for (size_t i = 0; i < lenses_.size(); ++i)
            invalidateReference(i);
    }

    void SkyMaskTracker::notifyKeyframeInserted() {
        if (!active_)
            return;
        ++keyframes_since_probe_;
    }

    void SkyMaskTracker::ensureLensSlot(const size_t lens_slot) {
        if (lens_slot >= lenses_.size())
            lenses_.resize(lens_slot + 1);
        if (lens_slot >= cycle_probed_.size())
            cycle_probed_.resize(lens_slot + 1, uint8_t{0});
    }

    bool SkyMaskTracker::hasActiveSkyMask(const size_t lens_slot) const noexcept {
        if (!active_ || mode_ == Mode::IndoorSkip || lens_slot >= lenses_.size())
            return false;
        const auto& l = lenses_[lens_slot];
        return l.has_valid_mask && !l.valid_mask.empty() && l.mask_w > 0 && l.mask_h > 0 &&
               l.masked_sky_fraction > 0.0f;
    }

    bool SkyMaskTracker::shouldProbe(const size_t lens_slot,
                                     const bool initialized,
                                     const bool is_new_keyframe,
                                     const double timestamp,
                                     const uint64_t frame_index,
                                     const std::optional<Eigen::Matrix3d>& R_cur_sensor_cw) const {
        if (!active_ || stop_.stop_requested())
            return false;
        if (consecutive_failures_ > 0 &&
            (frame_index < next_retry_frame_ && timestamp < next_retry_timestamp_)) {
            return false;
        }
        if (mode_ == Mode::IndoorSkip) {
            if (wake_cycle_active_ &&
                (lens_slot >= cycle_probed_.size() || !cycle_probed_[lens_slot])) {
                return true;
            }
            return is_new_keyframe && keyframes_since_probe_ >= config_.indoor_wake_keyframe_interval;
        }
        if (lens_slot >= lenses_.size() || !lenses_[lens_slot].has_ever_probed)
            return true;
        const auto& ref = lenses_[lens_slot];
        const double dt = timestamp - ref.last_probe_timestamp;
        const uint64_t df = frame_index >= ref.last_probe_frame ? (frame_index - ref.last_probe_frame) : 0;
        if (!initialized) {
            return df >= config_.init_probe_frame_gap || dt >= config_.min_probe_interval_s;
        }
        // Once initialized with a valid pose, refresh immediately if the reference was invalidated
        // (e.g. post-init, recovery from tracking loss, or map warp) or lacks a reference rotation.
        if (R_cur_sensor_cw && (!ref.has_valid_mask || !ref.has_R_ref))
            return true;
        const bool throttle_ok = dt >= config_.min_probe_interval_s || df >= config_.min_probe_frame_gap;
        if (!throttle_ok)
            return false;
        if (is_new_keyframe)
            return true;
        if (R_cur_sensor_cw && ref.has_R_ref &&
            rotationAngleDeg(ref.R_ref_cw, *R_cur_sensor_cw) >= config_.min_rotation_reprobe_deg) {
            return true;
        }
        return false;
    }

    void SkyMaskTracker::updateAdaptiveMode(const float frame_sky_fraction) {
        last_sky_fraction_ = frame_sky_fraction;
        keyframes_since_probe_ = 0;
        if (frame_sky_fraction < config_.indoor_sky_threshold_fraction) {
            ++consecutive_no_sky_probes_;
            if (mode_ == Mode::Active && consecutive_no_sky_probes_ >= config_.indoor_probe_streak_required) {
                mode_ = Mode::IndoorSkip;
                LOG_INFO("SLAM sky filter entered indoor fast-skip mode (<{:.1f}% sky across {} probes)",
                         100.0f * config_.indoor_sky_threshold_fraction, consecutive_no_sky_probes_);
            }
        } else {
            consecutive_no_sky_probes_ = 0;
            if (mode_ == Mode::IndoorSkip) {
                mode_ = Mode::Active;
                LOG_INFO("SLAM sky filter woke from indoor mode ({:.1f}% sky detected)",
                         100.0f * frame_sky_fraction);
            }
        }
    }

    void SkyMaskTracker::recordProbeCycleResult(const size_t lens_slot,
                                                const uint64_t frame_index,
                                                const float raw_sky_fraction) {
        const size_t required = std::max<size_t>(1, config_.expected_lens_count);
        if (cycle_probed_.size() < required)
            cycle_probed_.resize(required, uint8_t{0});

        const bool any_in_cycle = std::any_of(cycle_probed_.begin(), cycle_probed_.end(),
                                              [](const uint8_t v) { return v != 0; });
        if (mode_ == Mode::IndoorSkip && !wake_cycle_active_) {
            wake_cycle_active_ = true;
            std::fill(cycle_probed_.begin(), cycle_probed_.end(), uint8_t{0});
            cycle_max_sky_ = 0.0f;
            cycle_frame_index_ = frame_index;
        } else if (any_in_cycle && cycle_frame_index_ != UINT64_MAX && frame_index != cycle_frame_index_) {
            // An earlier multi-lens probe cycle never received all active sibling sensors:
            // discard the incomplete cycle WITHOUT advancing indoor-skip counters so missing or
            // intermittently failing sensors can never trigger premature indoor suppression.
            std::fill(cycle_probed_.begin(), cycle_probed_.end(), uint8_t{0});
            cycle_max_sky_ = 0.0f;
            wake_cycle_active_ = (mode_ == Mode::IndoorSkip);
            cycle_frame_index_ = frame_index;
        } else if (!any_in_cycle) {
            cycle_frame_index_ = frame_index;
            cycle_max_sky_ = 0.0f;
        }

        if (lens_slot < cycle_probed_.size())
            cycle_probed_[lens_slot] = 1;
        cycle_max_sky_ = std::max(cycle_max_sky_, raw_sky_fraction);
        last_sky_fraction_ = std::max(last_sky_fraction_, raw_sky_fraction);

        // Positive sky evidence on any single sensor immediately wakes from IndoorSkip and
        // clears any indoor streak, even before sibling sensors finish probing.
        if (raw_sky_fraction >= config_.indoor_sky_threshold_fraction) {
            consecutive_no_sky_probes_ = 0;
            if (mode_ == Mode::IndoorSkip) {
                mode_ = Mode::Active;
                wake_cycle_active_ = false;
                keyframes_since_probe_ = 0;
                LOG_INFO("SLAM sky filter woke from indoor mode ({:.1f}% sky detected)",
                         100.0f * raw_sky_fraction);
            }
        }

        bool all_done = true;
        for (size_t i = 0; i < required; ++i) {
            if (!cycle_probed_[i]) {
                all_done = false;
                break;
            }
        }
        if (all_done) {
            updateAdaptiveMode(cycle_max_sky_);
            std::fill(cycle_probed_.begin(), cycle_probed_.end(), uint8_t{0});
            cycle_max_sky_ = 0.0f;
            wake_cycle_active_ = false;
            cycle_frame_index_ = UINT64_MAX;
        }
    }

    void SkyMaskTracker::recordProbeFailure(const uint64_t frame_index,
                                            const double timestamp,
                                            const bool permanent) {
        if (permanent) {
            LOG_WARN("SLAM sky filter disabled: cached DA3 weights are missing or failed integrity check");
            active_ = false;
            release();
            return;
        }
        ++consecutive_failures_;
        if (consecutive_failures_ >= std::max(1, config_.max_consecutive_failures)) {
            LOG_WARN("SLAM sky filter disabled after {} consecutive probe failures", consecutive_failures_);
            active_ = false;
            release();
            return;
        }
        const int shift = std::min(consecutive_failures_ - 1, 3);
        const uint64_t frame_backoff = config_.min_probe_frame_gap << shift;
        const double time_backoff = config_.min_probe_interval_s * double(1 << shift);
        next_retry_frame_ = frame_index + frame_backoff;
        next_retry_timestamp_ = timestamp + time_backoff;
    }

    SkyValidMaskResult SkyMaskTracker::runDa3SkyProbe(const core::Tensor& rgb,
                                                      const int display_rotation,
                                                      bool& out_permanent_error) {
        out_permanent_error = false;
        SkyValidMaskResult empty;
        if (stop_.stop_requested() || resolved_weights_.empty() || !rgb.is_valid() ||
            rgb.ndim() != 3 || rgb.shape()[2] != 3 || rgb.dtype() != core::DataType::UInt8) {
            return empty;
        }
        const int orig_h = static_cast<int>(rgb.shape()[0]);
        const int orig_w = static_cast<int>(rgb.shape()[1]);
        if (orig_w < 32 || orig_h < 32)
            return empty;

        // Downsample compactly to <= 320x240 budget for ~2-4ms low-token DA3 sky inference.
        int dst_w = orig_w;
        int dst_h = orig_h;
        constexpr double kMaxPixels = 320.0 * 240.0;
        if (double(dst_w) * double(dst_h) > kMaxPixels) {
            const double sc = std::sqrt(kMaxPixels / (double(dst_w) * double(dst_h)));
            dst_w = std::max(64, int(std::lround(double(dst_w) * sc)));
            dst_h = std::max(64, int(std::lround(double(dst_h) * sc)));
        }

        // Pre-stride on CUDA before host readback so we download ~230 KiB instead of 11 MiB.
        core::Tensor cpu_rgb;
        if (rgb.device() == core::Device::CUDA) {
            const int step_y = std::max(1, orig_h / dst_h);
            const int step_x = std::max(1, orig_w / dst_w);
            cpu_rgb = (step_y > 1 || step_x > 1)
                          ? rgb.slice(0, 0, orig_h, step_y).slice(1, 0, orig_w, step_x).contiguous().cpu()
                          : rgb.contiguous().cpu();
        } else {
            cpu_rgb = rgb.contiguous();
        }
        const int src_h = static_cast<int>(cpu_rgb.shape()[0]);
        const int src_w = static_cast<int>(cpu_rgb.shape()[1]);
        if (src_w < 32 || src_h < 32)
            return empty;

        const unsigned quarter = depthQuarterTurnsForDisplayRotation(display_rotation);
        const glm::ivec2 rot_sz = depthRotatedSize(dst_w, dst_h, quarter);
        const int rot_w = rot_sz.x;
        const int rot_h = rot_sz.y;

        auto chw = core::Tensor::empty(
            core::TensorShape{3, static_cast<size_t>(rot_h), static_cast<size_t>(rot_w)},
            core::Device::CPU, core::DataType::Float32);
        const uint8_t* src = cpu_rgb.ptr<uint8_t>();
        float* dst = chw.ptr<float>();
        const size_t plane = static_cast<size_t>(rot_w) * static_cast<size_t>(rot_h);
        constexpr float kInv255 = 1.0f / 255.0f;
        std::vector<uint8_t> max_rgb(plane, uint8_t{0});

        for (int y = 0; y < dst_h; ++y) {
            const int sy = std::min(src_h - 1, (y * src_h) / dst_h);
            const uint8_t* srow = src + static_cast<size_t>(sy) * static_cast<size_t>(src_w) * 3u;
            for (int x = 0; x < dst_w; ++x) {
                const int sx = std::min(src_w - 1, (x * src_w) / dst_w);
                const uint8_t* px = srow + static_cast<size_t>(sx) * 3u;
                const size_t di = (quarter == 0)
                                      ? (static_cast<size_t>(y) * static_cast<size_t>(dst_w) + static_cast<size_t>(x))
                                      : depthRotatedPixel(x, y, dst_w, dst_h, quarter);
                dst[di] = float(px[0]) * kInv255;
                dst[plane + di] = float(px[1]) * kInv255;
                dst[2u * plane + di] = float(px[2]) * kInv255;
                max_rgb[di] = std::max({px[0], px[1], px[2]});
            }
        }
        const auto active_lens_mask = buildActiveLensPixelMask(max_rgb.data(), rot_w, rot_h);

        try {
            DepthInferRequest req;
            req.weights = resolved_weights_;
            req.input_chw_f32 = std::move(chw);
            req.depth_tokens = std::max(64, config_.depth_tokens);
            req.compute_normal = false;
            req.allow_download = !config_.cache_only;
            req.high_priority = true;
            req.stop = stop_;
            const auto res = SlamGpuService::instance().inferDepth(std::move(req));
            if (!res.sky_cpu.is_valid() || res.sky_cpu.ndim() < 2)
                return empty;
            const auto sky_c = res.sky_cpu.device() == core::Device::CPU ? res.sky_cpu.contiguous()
                                                                         : res.sky_cpu.cpu().contiguous();
            const auto depth_c = res.depth_cpu.is_valid()
                                     ? (res.depth_cpu.device() == core::Device::CPU ? res.depth_cpu.contiguous()
                                                                                    : res.depth_cpu.cpu().contiguous())
                                     : core::Tensor{};
            const size_t out_pixels = static_cast<size_t>(rot_w) * static_cast<size_t>(rot_h);
            if (sky_c.numel() != out_pixels)
                return empty;
            const float* depth_ptr = (depth_c.is_valid() && depth_c.numel() == out_pixels)
                                         ? depth_c.ptr<float>()
                                         : nullptr;
            auto upright_mask = buildSkyValidMask(
                sky_c.ptr<float>(), depth_ptr, rot_w, rot_h,
                res.sky_threshold, config_.erosion_margin_fraction,
                active_lens_mask.empty() ? nullptr : active_lens_mask.data());
            if (quarter == 0 || upright_mask.valid_mask.empty())
                return upright_mask;

            // Unrotate the upright valid mask back into sensor pixel coordinates.
            SkyValidMaskResult sensor_mask;
            sensor_mask.width = dst_w;
            sensor_mask.height = dst_h;
            sensor_mask.raw_sky_fraction = upright_mask.raw_sky_fraction;
            sensor_mask.masked_sky_fraction = upright_mask.masked_sky_fraction;
            sensor_mask.valid_mask.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h), uint8_t{255});
            for (int y = 0; y < dst_h; ++y) {
                for (int x = 0; x < dst_w; ++x) {
                    const size_t rot_idx = depthRotatedPixel(x, y, dst_w, dst_h, quarter);
                    sensor_mask.valid_mask[static_cast<size_t>(y) * static_cast<size_t>(dst_w) + static_cast<size_t>(x)] =
                        upright_mask.valid_mask[rot_idx];
                }
            }
            return sensor_mask;
        } catch (const std::exception& e) {
            const std::string msg = e.what();
            if (msg.find("not cached") != std::string::npos ||
                msg.find("SHA-256") != std::string::npos ||
                msg.find("checksum") != std::string::npos ||
                msg.find("integrity") != std::string::npos ||
                msg.find("missing") != std::string::npos ||
                msg.find("Failed to load") != std::string::npos) {
                out_permanent_error = true;
            }
            LOG_DEBUG("SLAM sky probe skipped: {}", msg);
            return empty;
        }
    }

    bool SkyMaskTracker::probeFrame(const size_t lens_slot,
                                    const core::Tensor& rgb,
                                    const int image_width,
                                    const int image_height,
                                    const int display_rotation,
                                    const double timestamp,
                                    const uint64_t frame_index,
                                    const std::optional<Eigen::Matrix3d>& R_ref_sensor_cw) {
        if (!active_ || stop_.stop_requested())
            return false;
        ensureLensSlot(lens_slot);
        if (!custom_probe_ && !depth_lease_.operator bool())
            depth_lease_ = SlamGpuService::instance().acquireDepthLease();

        bool permanent_error = false;
        SkyValidMaskResult res = custom_probe_
                                     ? custom_probe_(lens_slot, rgb, display_rotation)
                                     : runDa3SkyProbe(rgb, display_rotation, permanent_error);
        if (res.valid_mask.empty() || res.width <= 0 || res.height <= 0) {
            if (!stop_.stop_requested())
                recordProbeFailure(frame_index, timestamp, permanent_error);
            return false;
        }

        consecutive_failures_ = 0;
        next_retry_frame_ = 0;
        next_retry_timestamp_ = -1e9;

        auto& ref = lenses_[lens_slot];
        ref.valid_mask = std::move(res.valid_mask);
        ref.mask_w = res.width;
        ref.mask_h = res.height;
        ref.image_w = image_width;
        ref.image_h = image_height;
        if (R_ref_sensor_cw && R_ref_sensor_cw->allFinite()) {
            ref.R_ref_cw = *R_ref_sensor_cw;
            ref.has_R_ref = true;
        } else {
            ref.R_ref_cw = Eigen::Matrix3d::Identity();
            ref.has_R_ref = false;
        }
        ref.raw_sky_fraction = res.raw_sky_fraction;
        ref.masked_sky_fraction = res.masked_sky_fraction;
        ref.last_probe_timestamp = timestamp;
        ref.last_probe_frame = frame_index;
        ref.has_ever_probed = true;
        ref.has_valid_mask = true;
        ++probe_count_;

        recordProbeCycleResult(lens_slot, frame_index, res.raw_sky_fraction);
        return true;
    }

    void SkyMaskTracker::updateReferenceRotation(const size_t lens_slot, const Eigen::Matrix3d& R_ref_sensor_cw) {
        if (lens_slot >= lenses_.size() || !lenses_[lens_slot].has_valid_mask || !R_ref_sensor_cw.allFinite())
            return;
        lenses_[lens_slot].R_ref_cw = R_ref_sensor_cw;
        lenses_[lens_slot].has_R_ref = true;
    }

    SkyFilterResult SkyMaskTracker::filterBearings(
        const size_t lens_slot,
        const std::span<const Eigen::Vector3d> bearings_sensor,
        const std::optional<Eigen::Matrix3d>& R_cur_sensor_cw,
        const engine::CameraModel& camera,
        const unsigned sensor_idx) const {
        SkyFilterResult out;
        const size_t n = bearings_sensor.size();
        out.keep.assign(n, uint8_t{1});
        if (n == 0 || !hasActiveSkyMask(lens_slot))
            return out;

        const auto& ref = lenses_[lens_slot];
        if (ref.image_w <= 0 || ref.image_h <= 0)
            return out;

        const bool cur_valid = R_cur_sensor_cw.has_value() && R_cur_sensor_cw->allFinite();
        // Never silently substitute Identity when one side has a pose and the other does not
        // (for example during tracking loss or stale pre-initialization masks).
        if (ref.has_R_ref != cur_valid)
            return out;

        Eigen::Matrix3d R_ref_from_cur = Eigen::Matrix3d::Identity();
        if (ref.has_R_ref && cur_valid)
            R_ref_from_cur = ref.R_ref_cw * R_cur_sensor_cw->transpose();
        const double sx = double(ref.mask_w) / double(ref.image_w);
        const double sy = double(ref.mask_h) / double(ref.image_h);

        size_t rejected = 0;
        for (size_t i = 0; i < n; ++i) {
            const Eigen::Vector3d b_ref = R_ref_from_cur * bearings_sensor[i];
            Eigen::Vector2d uv_ref;
            if (!camera.projectSensor(sensor_idx, b_ref, uv_ref, /*check_bounds=*/true))
                continue; // Outside reference FOV -> conservatively keep valid.
            const int mx = std::clamp(int(std::floor((uv_ref.x() + 0.5) * sx)), 0, ref.mask_w - 1);
            const int my = std::clamp(int(std::floor((uv_ref.y() + 0.5) * sy)), 0, ref.mask_h - 1);
            if (ref.valid_mask[static_cast<size_t>(my) * static_cast<size_t>(ref.mask_w) +
                               static_cast<size_t>(mx)] == 0) {
                out.keep[i] = 0;
                ++rejected;
            }
        }

        const size_t remaining = n - rejected;
        const double drop_fraction = double(rejected) / double(n);
        if (rejected > 0 &&
            (remaining < config_.min_valid_keypoints_guard ||
             drop_fraction > double(config_.max_drop_fraction_guard))) {
            LOG_DEBUG("SLAM sky filter safety guard triggered on lens {} (would keep {}/{} keypoints, {:.1f}% drop); falling back to unmasked features",
                      lens_slot, remaining, n, 100.0 * drop_fraction);
            std::fill(out.keep.begin(), out.keep.end(), uint8_t{1});
            out.rejected_count = 0;
            out.fallback_triggered = true;
            return out;
        }

        out.rejected_count = rejected;
        return out;
    }

} // namespace lfs::slam
