/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "operator_mask.hpp"

#include "core/cuda_error.hpp"
#include "core/cuda_error_typed.hpp"
#include "core/logger.hpp"
#include "core/nn/models/semantic_mask.hpp"
#include "core/nn/ops.hpp"
#include "core/pinned_memory_allocator.hpp"
#include "core/progress.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "cuda/video_preprocess.cuh"
#include "preprocessing/preprocess.hpp"
#include "preprocessing/video_mask_recovery.hpp"
#include "preprocessing/video_masking.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <unordered_set>
#include <utility>

namespace lfs::slam {
    namespace {
        namespace models = core::nn::models;
        namespace pre = preprocessing;
        using core::DataType;
        using core::Device;
        using core::Tensor;
        using Mask = CaptureMaskSpec::AutomaticMask;

        constexpr float kFisheyeFov = 200.0f;
        constexpr int kFrameWidth = 1024;
        // Views around the lens axis whose down direction points outwards, so a person below the rig stands upright.
        constexpr int kViews = 8;
        constexpr float kViewTilt = 60.0f, kViewFov = 110.0f;
        constexpr int kViewSize = 800;
        constexpr size_t kViewsPerSeed = 3;

        constexpr size_t kProbes = 24;
        constexpr float kConfidence = 0.4f;
        constexpr float kMinBoxArea = 0.01f, kMaxBoxArea = 0.7f;
        constexpr double kMinPersistence = 0.5, kMinZoneOverlap = 0.25;

        // Target 2 Hz so exported frames (~2 Hz) match exact per-frame masks instead of wide 1s bracket unions.
        // Keep bracket gap at 2.0s so a single skipped/failed SAM2 frame does not leave an unmasked hole,
        // and cap each SAM2 decode window to 32 frames to bound per-window working memory.
        constexpr double kMaskFps = 2.0, kWindowSeconds = 30.0, kRedetectSeconds = 120.0;
        constexpr double kMaxTrackingGap = 2.0;
        constexpr double kMaxBracketGap = 2.0;
        constexpr size_t kMaxWindowFrames = 32;
        constexpr int kDilation = 12; // Lens pixels before packing, undone for continuation seeds.
        constexpr int kPreviewMaxDim = 364;
        constexpr auto kPreviewMinInterval = std::chrono::milliseconds(120);

        [[nodiscard]] std::pair<int, int> previewDimensions(const int sw, const int sh) noexcept {
            if (sw <= 0 || sh <= 0)
                return {0, 0};
            int dw = sw, dh = sh;
            if (std::max(sw, sh) > kPreviewMaxDim) {
                if (sw >= sh) {
                    dw = kPreviewMaxDim;
                    dh = std::max(1, int(std::lround(double(sh) * double(kPreviewMaxDim) / double(sw))));
                } else {
                    dh = kPreviewMaxDim;
                    dw = std::max(1, int(std::lround(double(sw) * double(kPreviewMaxDim) / double(sh))));
                }
            }
            return {dw, dh};
        }

        // Downscales a lens RGB frame to a compact CPU uint8 [H, W, 3] preview (<= kPreviewMaxDim).
        [[nodiscard]] Tensor downscalePreviewRgb(const Tensor& rgb) {
            if (!rgb.is_valid() || rgb.ndim() != 3 || rgb.size(2) != 3 || rgb.dtype() != DataType::UInt8)
                return {};
            const int sh = int(rgb.size(0));
            const int sw = int(rgb.size(1));
            const auto [dw, dh] = previewDimensions(sw, sh);
            if (dw <= 0 || dh <= 0)
                return {};

            if (rgb.device() == Device::CUDA && (dw != sw || dh != sh)) {
                const auto stream = core::getCurrentCUDAStream();
                const auto src = rgb.contiguous();
                src.sync_to_stream(stream);
                auto small = Tensor::empty({size_t(dh), size_t(dw), 3}, Device::CUDA, DataType::UInt8);
                small.set_stream(stream);
                cuda::resize_rgb_u8(src, small, stream);
                return small.as_device(Device::CPU);
            }
            const auto rgb_cpu = rgb.as_device(Device::CPU).contiguous();
            auto out = Tensor::empty_unpinned({size_t(dh), size_t(dw), 3}, DataType::UInt8);
            const uint8_t* sptr = rgb_cpu.ptr<uint8_t>();
            uint8_t* dptr = out.ptr<uint8_t>();
            if (sw == dw && sh == dh) {
                std::memcpy(dptr, sptr, size_t(dh) * size_t(dw) * 3);
                return out;
            }
            std::vector<int> sx_lut(static_cast<size_t>(dw));
            for (int x = 0; x < dw; ++x)
                sx_lut[size_t(x)] = (x * sw) / dw;
            for (int y = 0; y < dh; ++y) {
                const int sy = (y * sh) / dh;
                const uint8_t* srow = sptr + size_t(sy) * size_t(sw) * 3;
                uint8_t* drow = dptr + size_t(y) * size_t(dw) * 3;
                for (int x = 0; x < dw; ++x) {
                    const uint8_t* s = srow + size_t(sx_lut[size_t(x)]) * 3;
                    uint8_t* d = drow + size_t(x) * 3;
                    d[0] = s[0];
                    d[1] = s[1];
                    d[2] = s[2];
                }
            }
            return out;
        }

        // Downscales a keep-mask (255=keep, 0=masked) to [dh, dw], keeping pixels outside the
        // circular fisheye aperture valid (255) to match packAutomaticMask.
        [[nodiscard]] Tensor downscaleValidMask(const Tensor& keep, const int dw, const int dh) {
            if (!keep.is_valid() || keep.ndim() != 2 || keep.dtype() != DataType::UInt8 || dw <= 0 || dh <= 0)
                return {};
            const Tensor keep_cpu = keep.as_device(Device::CPU).contiguous();
            const int kh = int(keep_cpu.size(0));
            const int kw = int(keep_cpu.size(1));
            if (kw <= 0 || kh <= 0)
                return {};

            auto out = Tensor::empty_unpinned({size_t(dh), size_t(dw)}, DataType::UInt8);
            const uint8_t* kptr = keep_cpu.ptr<uint8_t>();
            uint8_t* dptr = out.ptr<uint8_t>();
            const double cx = 0.5 * double(dw);
            const double cy = 0.5 * double(dh);
            const double inv_r = 2.0 / double(std::min(dw, dh));

            std::vector<int> kx_lut(static_cast<size_t>(dw));
            for (int x = 0; x < dw; ++x)
                kx_lut[size_t(x)] = (kw == dw) ? x : (x * kw) / dw;
            for (int y = 0; y < dh; ++y) {
                const uint8_t* krow = kptr + size_t((kh == dh) ? y : (y * kh) / dh) * size_t(kw);
                uint8_t* drow = dptr + size_t(y) * size_t(dw);
                const double dv = (double(y) + 0.5 - cy) * inv_r;
                const double dv2 = dv * dv;
                for (int x = 0; x < dw; ++x) {
                    if (krow[kx_lut[size_t(x)]] != 0) {
                        drow[x] = 255;
                    } else {
                        const double du = (double(x) + 0.5 - cx) * inv_r;
                        drow[x] = (du * du + dv2 <= 1.0) ? uint8_t{0} : uint8_t{255};
                    }
                }
            }
            return out;
        }

        [[nodiscard]] std::array<float, 4> imageCircle(const int width, const int height) noexcept {
            const float r = 0.5f * float(std::min(width, height));
            return {0.5f, 0.5f, r / float(width), r / float(height)};
        }

        struct Stream {
            cudaStream_t value = nullptr;
            Stream() { LFS_CUDA_CHECK(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
            ~Stream() {
                LFS_CUDA_LOG_TEARDOWN(cudaStreamSynchronize(value), value, "operator mask stream drain");
                auto& pool = core::CudaMemoryPool::instance();
                pool.release_stream(value);
                LFS_CUDA_LOG_STREAM_DESTROY(value, "operator mask stream teardown");
                if (core::cuda_device_lost())
                    return;
                try {
                    pool.trim_cached_memory();
                    // The trim queues cached block frees on the default stream after its device sync.
                    LFS_CUDA_LOG_TEARDOWN(cudaStreamSynchronize(nullptr), nullptr, "operator mask cache drain");
                    core::PinnedMemoryAllocator::instance().empty_cache();
                } catch (const std::exception& error) {
                    LOG_WARN("Operator mask cache cleanup failed: {}", error.what());
                }
            }
            Stream(const Stream&) = delete;
            Stream& operator=(const Stream&) = delete;
        };

        const std::vector<std::array<float, 3>>& sphereDirections() {
            static const auto directions = [] {
                constexpr int count = 4000;
                std::vector<std::array<float, 3>> out(count);
                for (int i = 0; i < count; ++i) {
                    const double z = 1.0 - (2.0 * i + 1.0) / count;
                    const double angle = std::numbers::pi * (1.0 + std::sqrt(5.0)) * (i + 0.5);
                    const double r = std::sqrt(1.0 - z * z);
                    out[size_t(i)] = {float(r * std::cos(angle)), float(r * std::sin(angle)), float(z)};
                }
                return out;
            }();
            return directions;
        }

        // The lenses sit back to back and share the image's down direction, which is close enough to
        // compare directions before calibration.
        std::array<float, 3> lensDirection(const unsigned lens, const std::array<float, 3>& rig) {
            return lens == 0 ? rig : std::array{-rig[0], rig[1], -rig[2]};
        }

        std::optional<std::array<float, 2>> projectToView(const pre::OperatorView& view, const std::array<float, 3>& d) {
            const auto& r = view.rotation;
            const float x = r[0] * d[0] + r[3] * d[1] + r[6] * d[2];
            const float y = r[1] * d[0] + r[4] * d[1] + r[7] * d[2];
            const float z = r[2] * d[0] + r[5] * d[1] + r[8] * d[2];
            const float theta = std::acos(std::clamp(z, -1.0f, 1.0f));
            if (theta > view.view_half_angle)
                return std::nullopt;
            const float scale = theta / view.view_half_angle / std::max(std::hypot(x, y), 1e-6f);
            const float half = 0.5f * float(view.size);
            return std::array{(1.0f + x * scale) * half, (1.0f + y * scale) * half};
        }

        bool inside(const OperatorDetection& detection, const std::array<float, 3>& rig) {
            const auto pixel = projectToView(detection.view, lensDirection(detection.lens, rig));
            const auto& box = detection.box;
            return pixel && (*pixel)[0] >= box[0] && (*pixel)[0] <= box[2] &&
                   (*pixel)[1] >= box[1] && (*pixel)[1] <= box[3];
        }

        pre::OperatorView uprightView(const int width, const int height, const int index) {
            const float angle = 2.0f * std::numbers::pi_v<float> * float(index) / float(kViews);
            const float c = std::cos(angle), s = std::sin(angle);
            const float radius = kViewTilt / kFisheyeFov;
            const auto circle = imageCircle(width, height);
            const float min_dim = float(std::min(width, height));
            auto view = pre::make_operator_view(width, height,
                                                0.5f * float(width) + radius * c * min_dim - 0.5f,
                                                0.5f * float(height) + radius * s * min_dim - 0.5f,
                                                circle, kFisheyeFov, kViewFov, kViewSize);
            for (int row = 0; row < 3; ++row) {
                const float right = view.rotation[3 * row], down = view.rotation[3 * row + 1];
                view.rotation[3 * row] = s * right - c * down;
                view.rotation[3 * row + 1] = c * right + s * down;
            }
            return view;
        }

        Tensor planarRgb(const Tensor& rgb, const cudaStream_t stream) {
            assert(rgb.ndim() == 3 && rgb.size(2) == 3 && rgb.dtype() == DataType::UInt8);
            const core::CUDAStreamGuard guard(stream);
            const auto device = rgb.as_device(Device::CUDA, stream);
            return device.as_dtype(DataType::Float32).div(255.0f).permute({2, 0, 1}).contiguous();
        }

        [[nodiscard]] bool hasMaskedBit(const Mask& mask) noexcept {
            return std::ranges::any_of(mask.masked, [](const uint64_t word) { return word != 0; });
        }

        [[nodiscard]] int64_t rigTimestampNs(const double seconds) noexcept {
            return static_cast<int64_t>(std::llround(seconds * 1e9));
        }

        template <typename T>
        T take(lfs::Result<T> result) {
            if (!result)
                throw lfs::Exception(std::move(result.error()));
            return std::move(*result);
        }

        Tensor segmentOperatorView(models::Sam2& model, const Tensor& rendered,
                                   const pre::OperatorView& view, const models::SemanticDetections& boxes,
                                   const cudaStream_t stream, const std::stop_token stop) {
            if (auto encoded = model.set_image(rendered); !encoded)
                throw lfs::Exception(std::move(encoded.error()));
            if (stop.stop_requested())
                return {};
            const auto prediction = take(models::segment_semantic_boxes(
                model, boxes, view.size, view.size, stream));
            if (stop.stop_requested() || !prediction || !(prediction->quality >= models::kSam2MinIou))
                return {};
            return pre::restore_operator_mask(prediction->mask.unsqueeze(0).sub(0.5f), view)
                .gt(0)
                .to(DataType::Float32);
        }

        class Finder {
        public:
            Finder(const RigVideoOptions& reader, const SourceFrameClock clock, const OperatorMaskSpan& span,
                   const std::array<bool, 2> lenses, const std::stop_token stop,
                   const std::function<void(const OperatorMaskProgress&)>& progress, const core::nn::WeightFile& detector)
                : reader_(reader), clock_(clock), span_(span), fps_((std::isfinite(clock.fps) && clock.fps > 0.0) ? clock.fps : 30.0), max_gap_(std::max<uint64_t>(2, static_cast<uint64_t>(std::ceil(fps_ * kMaxBracketGap)))), lenses_(lenses), stop_(stop), progress_(progress), detector_(take(models::LlmDet::load(detector, Device::CUDA, DataType::Float16))) {
                eligible_ = resolveOperatorMaskOrdinals(span_, clock_);
                const std::array phrase{std::vector<int>(kPersonPhrase.begin(), kPersonPhrase.end())};
                text_ = take(detector_.encode(phrase));
                LFS_CUDA_CHECK(cudaStreamSynchronize(stream_.value));
            }

            bool locate() {
                auto targets = selectOperatorProbeOrdinals(eligible_, kProbes);
                if (targets.size() < 3)
                    return false;
                emitProgress(OperatorMaskPhase::Locating, 0.0, 0, targets.size(), 0,
                             span_.clip_first + targets.front().first, {}, {}, {}, {});
                RigVideo video(reader_, stop_);
                // Reuse the probe's indexes before opening the tracking decoders.
                keyframes_ = video.keyframeTimestamps();
                aligned_keys_ = reader_.packed_layout ||
                                std::ranges::equal(keyframes_, video.keyframeTimestamps(1), {},
                                                   rigTimestampNs, rigTimestampNs);
                if (!span_.exact_timestamps) {
                    const auto& keyframes = keyframes_;
                    if (!keyframes.empty()) {
                        for (auto& target : targets) {
                            const auto kf_it = std::ranges::lower_bound(keyframes, target.second);
                            double best_kf = -1.0;
                            double best_kf_dist = 0.55;
                            for (const auto cand_it : {kf_it, kf_it != keyframes.begin() ? std::prev(kf_it) : keyframes.end()}) {
                                if (cand_it == keyframes.end())
                                    continue;
                                const double dist = std::abs(*cand_it - target.second);
                                if (dist < best_kf_dist) {
                                    best_kf_dist = dist;
                                    best_kf = *cand_it;
                                }
                            }
                            if (best_kf >= 0.0) {
                                const auto el_it = std::ranges::lower_bound(eligible_, best_kf, {}, &std::pair<uint64_t, double>::second);
                                const std::pair<uint64_t, double>* best_el = nullptr;
                                double best_el_dist = 0.05;
                                for (const auto cand : {el_it, el_it != eligible_.begin() ? std::prev(el_it) : eligible_.end()}) {
                                    if (cand == eligible_.end())
                                        continue;
                                    const double dist = std::abs(cand->second - best_kf);
                                    if (dist < best_el_dist) {
                                        best_el_dist = dist;
                                        best_el = &*cand;
                                    }
                                }
                                if (best_el != nullptr)
                                    target = *best_el;
                            }
                        }
                    }
                }
                std::vector<OperatorDetection> detections;
                std::unordered_set<uint64_t> seen_frames;
                seen_frames.reserve(targets.size());
                size_t probes = 0;
                size_t decode_failures = 0;
                const double seek_margin = 0.5 / fps_;
                const double min_margin = 0.25 / fps_;
                double last_decoded_t = -1.0;
                for (size_t i = 0; i < targets.size() && !stop_.stop_requested(); ++i) {
                    const double time = targets[i].second;
                    RigVideoFrame frame;
                    bool sought = false;
                    if (last_decoded_t >= 0.0 && rigTimestampNs(time) <= rigTimestampNs(last_decoded_t)) {
                        video.seek(std::max(0.0, time - seek_margin));
                        sought = true;
                    } else {
                        sought = video.seekForTarget(last_decoded_t, time);
                        if (!sought && last_decoded_t < 0.0 && time > seek_margin) {
                            video.seek(std::max(0.0, time - seek_margin));
                            sought = true;
                        }
                    }
                    const bool decoded = sought && !span_.exact_timestamps
                                             ? video.nextAtOrAfter(frame, std::max(0.0, time - min_margin))
                                             : decodeOperatorTargetFrame(video, time, min_margin, span_.exact_timestamps, frame);
                    if (!decoded) {
                        ++decode_failures;
                        continue;
                    }
                    last_decoded_t = frame.timestamp;
                    uint64_t actual_ord = 0;
                    if (!isEligibleObservation(frame, actual_ord))
                        continue;
                    if (!seen_frames.insert(actual_ord).second)
                        continue;
                    bool complete = true;
                    for (unsigned lens = 0; lens < 2 && !stop_.stop_requested(); ++lens) {
                        const auto rgb = planarRgb(frame.cameras[lens].rgb, stream_.value).unsqueeze(0);
                        for (int view = 0; view < kViews; ++view) {
                            if (stop_.stop_requested()) {
                                complete = false;
                                break;
                            }
                            const auto upright = uprightView(int(rgb.size(3)), int(rgb.size(2)), view);
                            auto found = detect(pre::render_operator_view(rgb, upright), probes, lens, upright);
                            std::ranges::move(found, std::back_inserter(detections));
                        }
                    }
                    if (!complete || stop_.stop_requested())
                        return false;
                    ++probes;
                    Tensor p0, p1;
                    bool want_preview = false;
                    {
                        const std::lock_guard lock(progress_mutex_);
                        want_preview = shouldPublishPreviewLocked(i == 0 || i + 1 == targets.size());
                    }
                    if (want_preview) {
                        p0 = downscalePreviewRgb(frame.cameras[0].rgb);
                        p1 = downscalePreviewRgb(frame.cameras[1].rgb);
                    }
                    emitProgress(OperatorMaskPhase::Locating,
                                 0.3 * double(i + 1) / double(targets.size()),
                                 i + 1, targets.size(), 0, actual_ord,
                                 std::move(p0), std::move(p1), {}, {});
                }
                if (stop_.stop_requested())
                    return false;
                zone_ = OperatorZone(detections, probes);
                if (zone_.empty()) {
                    const bool insufficient_probes = targets.size() >= 3 && probes < 3;
                    const bool majority_decode_failed =
                        decode_failures > 0 && (probes == 0 || probes * 2 < targets.size());
                    if (insufficient_probes || majority_decode_failed) {
                        locate_failed_ = true;
                        LOG_WARN("Operator locate incomplete ({} probes succeeded, {} decode failures of {} targets)",
                                 probes, decode_failures, targets.size());
                    }
                }
                return !zone_.empty();
            }

            [[nodiscard]] bool locateFailed() const noexcept { return locate_failed_; }
            [[nodiscard]] bool trackDecodeFailed() const noexcept { return track_decode_failed_; }

            std::array<std::vector<Mask>, 2> track(const core::nn::WeightFile& segmenter) {
                if (stop_.stop_requested() || eligible_.empty())
                    return {};
                const auto track_targets = trackingTargets(keyframes_);
                const double seek_margin = 0.5 / fps_;
                const double min_margin = 0.25 / fps_;
                auto stream_keys = keyframeReadPlan(track_targets, min_margin);
                auto track_opts = reader_;
                std::optional<RigVideo> reader;
                int device = 0;
                LFS_CUDA_CHECK(cudaGetDevice(&device));

                const size_t active_lenses = (lenses_[0] ? 1u : 0u) + (lenses_[1] ? 1u : 0u);
                const size_t total_lens_frames = std::max<size_t>(1, active_lenses * track_targets.size());
                size_t tracked_frames = 0;
                {
                    const std::lock_guard lock(progress_mutex_);
                    last_tracking_completed_ = 0;
                }
                emitProgress(OperatorMaskPhase::Tracking, 0.3, 0, total_lens_frames,
                             lenses_[0] ? 0u : 1u, span_.clip_first + track_targets.front().first,
                             {}, {}, {}, {});

                auto model = take(models::Sam2::load(segmenter, Device::CUDA, DataType::Float16));
                size_t cursor = 0;
                std::unordered_set<uint64_t> seen_frames;
                seen_frames.reserve(track_targets.size());
                double last_decoded_t = -1.0;

                const auto decode = [&] {
                    std::vector<RigVideoFrame> window;
                    if (cursor >= track_targets.size() || stop_.stop_requested())
                        return window;
                    LFS_CUDA_CHECK(cudaSetDevice(device));
                    const double window_start_t = track_targets[cursor].second;
                    while (cursor < track_targets.size() && !stop_.stop_requested()) {
                        const auto [target_ord, target_t] = track_targets[cursor];
                        if (!window.empty() && (window.size() >= kMaxWindowFrames ||
                                                target_t - window_start_t >= kWindowSeconds ||
                                                !sameSegment(window.back().timestamp, target_t)))
                            break;
                        const bool keys_only = !stream_keys.empty() && stream_keys[cursor];
                        if (!reader || track_opts.decoding.keyframes_only != keys_only) {
                            // A segment may end between keyframes. Release the filtered
                            // reader before opening a full decoder for that observation.
                            track_opts.decoding.keyframes_only = keys_only;
                            track_opts.decoding.fast_keyframe_seek = !keys_only;
                            reader.emplace(track_opts, stop_);
                            last_decoded_t = -1.0;
                        }
                        auto& video = *reader;
                        bool sought = false;
                        const bool rewind = last_decoded_t >= 0.0 && rigTimestampNs(target_t) <= rigTimestampNs(last_decoded_t);
                        const bool jump = last_decoded_t < 0.0 ? target_t > 2.0 : target_t - last_decoded_t > 10.0;
                        if (rewind || (keys_only && jump)) {
                            video.seek(std::max(0.0, target_t - seek_margin));
                            sought = true;
                        } else if (!keys_only) {
                            sought = video.seekForTarget(last_decoded_t, target_t);
                        }
                        RigVideoFrame frame;
                        // Independent seeks can land on different GOPs. Retain the nominal
                        // clock tolerance while resynchronizing the two presentation clocks.
                        const bool decoded = sought && !span_.exact_timestamps
                                                 ? video.nextAtOrAfter(frame, std::max(0.0, target_t - min_margin))
                                                 : decodeOperatorTargetFrame(video, target_t, min_margin, span_.exact_timestamps, frame);
                        uint64_t actual_ord = 0;
                        const bool eligible = decoded && isEligibleObservation(frame, actual_ord);
                        if (keys_only && (!eligible || actual_ord != span_.clip_first + target_ord)) {
                            // A reordered stream's index may contain DTS. Retry this
                            // target with full decoding and keep it for the rest of the clip.
                            stream_keys.clear();
                            continue;
                        }
                        if (!decoded) {
                            track_decode_failed_ = true;
                            cursor = track_targets.size();
                            break;
                        }
                        ++cursor;
                        last_decoded_t = frame.timestamp;
                        if (!eligible)
                            continue;
                        if (!seen_frames.insert(actual_ord).second)
                            continue;
                        window.push_back(std::exchange(frame, {}));
                    }
                    return window;
                };
                auto pending = std::async(std::launch::async, decode);
                const bool pair_lenses = lenses_[0] && lenses_[1];
                OperatorWindowPreviewCache window_previews;
                while (!stop_.stop_requested()) {
                    const auto window = pending.get();
                    if (window.empty())
                        break;
                    pending = std::async(std::launch::async, decode);
                    window_previews.reset((pair_lenses && progress_) ? window.size() : 0);
                    for (unsigned lens = 0; lens < 2 && !stop_.stop_requested(); ++lens) {
                        if (lenses_[lens]) {
                            trackWindow(model, window, lens, tracked_frames, total_lens_frames,
                                        pair_lenses ? &window_previews : nullptr,
                                        pair_lenses && lens == 0);
                        }
                    }
                }
                if (pending.valid())
                    pending.wait();
                if (!stop_.stop_requested()) {
                    const size_t final_total = std::max(tracked_frames, total_lens_frames);
                    const double final_frac =
                        final_total > 0 ? std::clamp(0.3 + 0.7 * double(tracked_frames) / double(final_total), 0.0, 1.0)
                                        : 1.0;
                    emitProgress(OperatorMaskPhase::Tracking, final_frac, tracked_frames, final_total,
                                 lenses_[1] ? 1u : 0u, span_.clip_first + track_targets.back().first,
                                 {}, {}, {}, {});
                }
                return std::move(masks_);
            }

        private:
            using SteadyClock = std::chrono::steady_clock;

            bool sameSegment(const double previous, const double next) const {
                if (next <= previous || next - previous > kMaxTrackingGap)
                    return false;
                if (span_.segments.empty())
                    return true;
                return std::ranges::any_of(span_.segments, [&](const auto& segment) {
                    return previous >= segment.first - 1e-4 && next <= segment.second + 1e-4;
                });
            }

            std::vector<bool> keyframeReadPlan(const std::span<const std::pair<uint64_t, double>> targets,
                                               const double min_margin) const {
                if (!aligned_keys_ || keyframes_.empty() || targets.empty())
                    return {};
                double previous = targets.front().second;
                const double end = targets.back().second;
                for (const double key : keyframes_) {
                    if (key < previous)
                        continue;
                    if (key > end)
                        break;
                    if (key - previous > kMaxTrackingGap)
                        return {};
                    previous = key;
                }
                if (end - previous > kMaxTrackingGap)
                    return {};

                // The first and last eligible observations of a segment are mandatory,
                // even when they fall between indexed packets. An unmatched interior
                // sample signals a different cadence, so keep indexed seeks throughout.
                std::vector<bool> plan(targets.size());
                for (size_t i = 0; i < targets.size(); ++i) {
                    const double t = targets[i].second;
                    const auto cutoff = rigTimestampNs(span_.exact_timestamps ? t : t - min_margin);
                    const auto key = std::ranges::lower_bound(keyframes_, cutoff, {}, rigTimestampNs);
                    uint64_t ordinal = 0;
                    plan[i] = key != keyframes_.end() && std::abs(*key - t) <= 0.02 &&
                              isOperatorObservationEligible(span_, eligible_, clock_, *key, std::nullopt, ordinal) &&
                              ordinal == span_.clip_first + targets[i].first;
                    if (!plan[i] && i > 0 && i + 1 < targets.size() &&
                        sameSegment(targets[i - 1].second, t) && sameSegment(t, targets[i + 1].second))
                        return {};
                }
                return plan;
            }

            std::vector<std::pair<uint64_t, double>> trackingTargets(const std::span<const double> keyframes) const {
                return selectOperatorTrackingTargets(eligible_, span_.segments, keyframes);
            }

            bool shouldPublishPreviewLocked(const bool force = false) {
                if (!progress_)
                    return false;
                const auto now = SteadyClock::now();
                if (!force && last_preview_time_ != SteadyClock::time_point{} &&
                    (now - last_preview_time_) < kPreviewMinInterval) {
                    return false;
                }
                last_preview_time_ = now;
                return true;
            }

            void emitProgress(const OperatorMaskPhase phase, const double fraction,
                              const size_t completed, const size_t total,
                              const unsigned lens, const uint64_t source_frame,
                              Tensor preview_left, Tensor preview_right,
                              Tensor preview_mask_left, Tensor preview_mask_right) {
                if (!progress_)
                    return;
                const std::lock_guard lock(progress_mutex_);
                size_t reported_completed = completed;
                if (phase == OperatorMaskPhase::Tracking) {
                    last_tracking_completed_ = std::max(last_tracking_completed_, completed);
                    reported_completed = last_tracking_completed_;
                }
                const double clamped_frac = std::clamp(fraction, 0.0, 1.0);
                last_reported_fraction_ = std::max(last_reported_fraction_, clamped_frac);
                OperatorMaskProgress update;
                update.phase = phase;
                update.fraction = last_reported_fraction_;
                update.completed = reported_completed;
                update.total = total;
                update.lens = lens;
                update.source_frame = source_frame;
                update.preview_left = std::move(preview_left);
                update.preview_right = std::move(preview_right);
                update.preview_mask_left = std::move(preview_mask_left);
                update.preview_mask_right = std::move(preview_mask_right);
                progress_(update);
            }

            std::vector<OperatorDetection> detect(const Tensor& rgb, const size_t probe, const unsigned lens,
                                                  const pre::OperatorView& view) {
                const auto found = take(models::detect_semantic_boxes(
                    detector_, rgb, text_, view.size, view.size, stream_.value,
                    {.confidence = kConfidence}));
                std::vector<OperatorDetection> out;
                for (const auto& box : found.boxes) {
                    const float area = (box[2] - box[0]) * (box[3] - box[1]) / float(view.size * view.size);
                    if (area >= kMinBoxArea && area <= kMaxBoxArea)
                        out.push_back({probe, lens, view, box});
                }
                return out;
            }

            // Operator mask [1, 1, H, W] of one lens image, or an invalid tensor when nobody is found in the zone.
            Tensor segment(models::Sam2& model, const Tensor& rgb, const unsigned lens) {
                std::vector<std::pair<size_t, pre::OperatorView>> views;
                for (int index = 0; index < kViews; ++index) {
                    const auto view = uprightView(int(rgb.size(3)), int(rgb.size(2)), index);
                    if (const size_t covered = zone_.coverage(lens, view))
                        views.emplace_back(covered, view);
                }
                std::ranges::stable_sort(views, std::greater{}, &std::pair<size_t, pre::OperatorView>::first);
                views.resize(std::min(views.size(), kViewsPerSeed));
                Tensor mask;
                for (const auto& [covered, view] : views) {
                    if (stop_.stop_requested())
                        return {};
                    models::SemanticDetections accepted;
                    const auto rendered = pre::render_operator_view(rgb, view);
                    for (const auto& detection : detect(rendered, 0, lens, view))
                        if (zone_.accepts(detection))
                            accepted.boxes.push_back(detection.box);
                    if (accepted.boxes.empty() || stop_.stop_requested())
                        continue;
                    const auto restored = segmentOperatorView(model, rendered, view, accepted, stream_.value, stop_);
                    if (stop_.stop_requested())
                        return {};
                    if (!restored.is_valid())
                        continue;
                    mask = mask.is_valid() ? mask.maximum(restored) : restored;
                }
                return mask;
            }

            struct Continuation {
                Tensor rgb, keep;
                double timestamp = 0;
                double detected_at = 0;
            };

            // Revisit the exact image that produced the prompt. Remove the
            // aperture and undo output dilation so it cannot grow on every hop.
            Tensor continuationSeed(const Tensor& keep) const {
                const auto inside = downscaleValidMask(keep, int(keep.size(1)), int(keep.size(0)));
                const auto ignored = inside.as_device(Device::CUDA, stream_.value).eq(0);
                const auto object = ignored.as_dtype(DataType::Float32).unsqueeze(0).unsqueeze(0);
                auto seed = core::nn::offset_binary_disk(object, -kDilation);
                return seed.sum().item<float>() > 0 ? seed : Tensor{};
            }

            Tensor detectSeed(models::Sam2& model, const std::vector<RigVideoFrame>& window,
                              const unsigned lens, size_t& seed_frame) {
                const size_t count = window.size();
                const std::array probes{size_t{0}, count / 2, count / 4, count * 3 / 4, count - 1};
                for (auto it = probes.begin(); it != probes.end() && !stop_.stop_requested(); ++it) {
                    if (std::find(probes.begin(), it, *it) != it)
                        continue;
                    const auto rgb = planarRgb(window[*it].cameras[lens].rgb, stream_.value);
                    auto seed = segment(model, rgb.unsqueeze(0), lens);
                    if (seed.is_valid()) {
                        seed_frame = *it;
                        return seed;
                    }
                }
                return {};
            }

            void trackWindow(models::Sam2& model, const std::vector<RigVideoFrame>& window, const unsigned lens,
                             size_t& tracked_frames, const size_t total_lens_frames,
                             OperatorWindowPreviewCache* const window_previews,
                             const bool defer_preview, Tensor seed = {}, size_t seed_frame = 0) {
                const size_t count = window.size();
                const size_t window_base = tracked_frames;
                auto prior = std::exchange(continuation_[lens], {});
                if (!seed.is_valid() && prior.keep.is_valid() &&
                    sameSegment(prior.timestamp, window.front().timestamp) &&
                    window.back().timestamp - prior.detected_at < kRedetectSeconds &&
                    prior.rgb.shape() == window.front().cameras[lens].rgb.shape())
                    seed = continuationSeed(prior.keep);
                const bool continued = seed.is_valid() && prior.keep.is_valid();
                if (!seed.is_valid())
                    seed = detectSeed(model, window, lens, seed_frame);
                if (!seed.is_valid() || stop_.stop_requested()) {
                    if (!stop_.stop_requested()) {
                        tracked_frames = std::min(total_lens_frames, window_base + count);
                        OperatorWindowPreviewPair pair;
                        size_t preview_idx = window.empty() ? 0 : (window.size() - 1);
                        bool want_preview = false;
                        if (!defer_preview && !window.empty()) {
                            const bool force_paired =
                                (lens == 1 && window_previews != nullptr && window_previews->hasAnyLens0Mask());
                            const std::lock_guard lock(progress_mutex_);
                            want_preview = shouldPublishPreviewLocked(force_paired);
                        }
                        if (want_preview && !window.empty()) {
                            if (lens == 1 && window_previews != nullptr)
                                preview_idx = std::min(window.size() - 1, window_previews->lastLens0MaskedIndex(preview_idx));
                            const OperatorWindowPreviewCache empty_cache;
                            const auto& cache = window_previews ? *window_previews : empty_cache;
                            pair = cache.buildPreview(
                                preview_idx, lens,
                                window[preview_idx].cameras[0].rgb,
                                window[preview_idx].cameras[1].rgb);
                        }
                        emitProgress(OperatorMaskPhase::Tracking,
                                     0.3 + 0.7 * double(tracked_frames) / double(total_lens_frames),
                                     tracked_frames, total_lens_frames, lens,
                                     window.empty() ? span_.clip_first : sourceFrame(window[preview_idx]),
                                     std::move(pair.preview_left), std::move(pair.preview_right),
                                     std::move(pair.mask_left), std::move(pair.mask_right));
                    }
                    return;
                }

                const int height = int(seed.size(2)), width = int(seed.size(3));
                const auto circle = imageCircle(width, height);
                const size_t overlap = continued ? 1 : 0;
                std::vector<pre::VideoMaskFrame> frames(count + overlap);
                if (continued)
                    frames[0] = {.width = width, .height = height, .time_seconds = prior.timestamp};
                for (size_t i = 0; i < count; ++i)
                    frames[i + overlap] = {.width = width, .height = height, .time_seconds = window[i].timestamp};
                std::mutex mutex;
                std::vector<Mask> tracked;
                size_t window_done = 0;
                bool lost = false;
                Tensor last_keep;
                tracked.reserve(count);
                pre::VideoMaskOptions options;
                if (seed_frame == 0)
                    options.direction = pre::VideoMaskDirection::Forward;
                options.allow_download = false;
                options.recenter_fisheye = true;
                options.refine_seed_in_view = false;
                options.fisheye_fov_degrees = kFisheyeFov;
                options.dilation_radius = kDilation;
                // The propagation API normalizes prompts on the host. Transfer
                // only binary bytes for both detector and continuation seeds.
                options.prompt = pre::VideoMaskSeedPrompt{.frame = int(seed_frame), .mask = seed.as_dtype(DataType::UInt8)};
                seed = {};
                options.cancel_requested = [this] { return stop_.stop_requested(); };
                options.load_frame = [&](const size_t index, const cudaStream_t stream) {
                    return planarRgb(index < overlap ? prior.rgb : window[index - overlap].cameras[lens].rgb, stream);
                };
                options.mask_ready = [&](const size_t image, const Tensor& keep, float, const bool reliable) {
                    const std::span pixels(keep.ptr<uint8_t>(), keep.numel());
                    if (image < overlap) {
                        // Validate the prompt without publishing this frame twice.
                        if (!reliable || !zone_.touches(lens, pixels, width, height)) {
                            const std::lock_guard lock(mutex);
                            lost = true;
                        }
                        return;
                    }
                    const size_t index = image - overlap;
                    const uint64_t src_frame = sourceFrame(window[index]);
                    auto mask = packAutomaticMask(
                        src_frame, pixels, width, height,
                        span_.clip_first, span_.clip_stop, max_gap_);
                    const bool absent = !hasMaskedBit(mask);
                    // Because OperatorZone already confirmed a persistent operator in this clip,
                    // an empty propagation mask is an empty-segmentation dropout rather than
                    // confirmed operator absence; mark it explicitly so CaptureMaskSpec can bridge
                    // across adjacent tracked masks instead of silently dropping operator coverage.
                    if (absent)
                        mask.state = CaptureMaskSpec::AutomaticMaskState::EmptySegmentation;
                    const bool keep_mask = absent || (reliable && zone_.touches(lens, pixels, width, height));
                    size_t done_now = 0;
                    {
                        const std::lock_guard lock(mutex);
                        if (!keep_mask || absent)
                            lost = true;
                        else if (index + 1 == count)
                            last_keep = keep;
                        if (keep_mask)
                            tracked.push_back(std::move(mask));
                        if (progress_ && lens == 0 && defer_preview && keep_mask && !absent && window_previews != nullptr)
                            window_previews->recordLens0Mask(index, window[index].cameras[0].rgb, keep);
                        ++window_done;
                        done_now = std::min(total_lens_frames, window_base + window_done);
                        tracked_frames = std::max(tracked_frames, done_now);
                    }
                    if (!progress_)
                        return;
                    bool want_preview = false;
                    if (!defer_preview) {
                        const std::lock_guard lock(progress_mutex_);
                        want_preview = shouldPublishPreviewLocked(done_now == window_base + 1 || done_now == window_base + count);
                    }
                    OperatorWindowPreviewPair pair;
                    if (want_preview) {
                        const Tensor active_keep = (keep_mask && !absent) ? keep : Tensor{};
                        const OperatorWindowPreviewCache empty_cache;
                        const auto& cache = window_previews ? *window_previews : empty_cache;
                        pair = cache.buildPreview(
                            index, lens,
                            window[index].cameras[0].rgb,
                            window[index].cameras[1].rgb,
                            active_keep);
                    }
                    emitProgress(OperatorMaskPhase::Tracking,
                                 0.3 + 0.7 * double(done_now) / double(total_lens_frames),
                                 done_now, total_lens_frames, lens, src_frame,
                                 std::move(pair.preview_left), std::move(pair.preview_right),
                                 std::move(pair.mask_left), std::move(pair.mask_right));
                };
                const auto propagated = pre::mask_video_sequence(
                    frames,
                    {.center_x = circle[0], .center_y = circle[1], .radius_x = circle[2], .radius_y = circle[3]},
                    options, stream_.value, &model);
                model.reset_video();
                if (!propagated && !stop_.stop_requested())
                    throw lfs::Exception(propagated.error());
                // Writers have drained. Retry a failed continuation once from
                // independent detections, without committing duplicate frames.
                if (continued && lost && !stop_.stop_requested()) {
                    size_t retry_frame = 0;
                    auto retry = detectSeed(model, window, lens, retry_frame);
                    if (retry.is_valid()) {
                        if (defer_preview && window_previews)
                            window_previews->reset(progress_ ? count : 0);
                        tracked_frames = window_base;
                        trackWindow(model, window, lens, tracked_frames, total_lens_frames,
                                    window_previews, defer_preview, std::move(retry), retry_frame);
                        return;
                    }
                }
                if (!lost && last_keep.is_valid() && window_done == count) {
                    continuation_[lens] = {window.back().cameras[lens].rgb, std::move(last_keep),
                                           window.back().timestamp, continued ? prior.detected_at : window.front().timestamp};
                }
                tracked_frames = std::min(total_lens_frames, window_base + count);
                std::ranges::sort(tracked, {}, &Mask::frame);
                std::ranges::move(tracked, std::back_inserter(masks_[lens]));
            }

            uint64_t sourceFrame(const RigVideoFrame& frame) const {
                return frame.reader_source_frame_index ? clock_.start_frame + *frame.reader_source_frame_index
                                                       : clock_.at(frame.timestamp);
            }

            bool isEligibleObservation(const RigVideoFrame& frame, uint64_t& out_global_ord) const {
                return isOperatorObservationEligible(
                    span_, eligible_, clock_, frame.timestamp, frame.reader_source_frame_index, out_global_ord);
            }

            const RigVideoOptions& reader_;
            SourceFrameClock clock_;
            OperatorMaskSpan span_;
            double fps_ = 30.0;
            uint64_t max_gap_ = 0;
            std::vector<std::pair<uint64_t, double>> eligible_;
            std::vector<double> keyframes_;
            bool aligned_keys_ = false;
            std::array<bool, 2> lenses_;
            std::stop_token stop_;
            const std::function<void(const OperatorMaskProgress&)>& progress_;
            std::mutex progress_mutex_;
            size_t last_tracking_completed_ = 0;
            double last_reported_fraction_ = 0.0;
            SteadyClock::time_point last_preview_time_{};
            // Destroy the detector, text and continuation tensors before the stream trims the pool.
            Stream stream_;
            core::CUDAStreamGuard guard_{stream_.value};
            models::LlmDet detector_;
            models::LlmDetText text_;
            OperatorZone zone_;
            bool locate_failed_ = false;
            bool track_decode_failed_ = false;
            std::array<Continuation, 2> continuation_;
            std::array<std::vector<Mask>, 2> masks_;
        };
    } // namespace

    struct OperatorMaskRefiner::State {
        core::nn::WeightFile weights;
        std::optional<Stream> stream;
        std::optional<models::Sam2> model;
    };

    OperatorMaskRefiner::OperatorMaskRefiner(const std::stop_token stop) : state_(std::make_unique<State>()) {
        auto weights = pre::ensure_sam2_weights(false, [&] { return stop.stop_requested(); });
        if (stop.stop_requested())
            throw core::OperationCancelled();
        state_->weights = take(std::move(weights));
    }

    OperatorMaskRefiner::~OperatorMaskRefiner() = default;

    std::optional<Mask> OperatorMaskRefiner::refine(const uint64_t frame, const Tensor& prompt,
                                                    const Tensor& rgb, const std::stop_token stop) {
        const std::lock_guard lock(mutex_);
        if (stop.stop_requested())
            return {};
        constexpr int side = CaptureMaskSpec::kAutomaticSide;
        const int width = int(rgb.size(1)), height = int(rgb.size(0));
        if (!state_->stream)
            state_->stream.emplace();
        const auto stream = state_->stream->value;
        const core::CUDAStreamGuard guard(stream);
        if (!state_->model)
            state_->model.emplace(take(models::Sam2::load(state_->weights, Device::CUDA, DataType::Float16)));
        // The tracking prompt is already padded. Use its extent in a recentered
        // view, not its pixels as the answer or as an additional occluder.
        const auto support = prompt.eq(0).as_dtype(DataType::Float32).unsqueeze(0).unsqueeze(0);
        const auto bounds = pre::detail::recovery_box(support.to_vector(), side, width, height);
        if (!bounds)
            return {};
        const auto& [x0, y0, x1, y1] = *bounds;
        pre::OperatorView view;
        try {
            view = pre::make_operator_view(width, height, (x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2,
                                           imageCircle(width, height), kFisheyeFov);
        } catch (const std::invalid_argument&) {
            // Conservative packing can push a boundary prompt outside the lens.
            return {};
        }
        auto grid = view;
        grid.width = grid.height = grid.size = side;
        const auto projected = pre::render_operator_view(support.as_device(Device::CUDA, stream), grid).as_device(Device::CPU).to_vector();
        const auto box = pre::detail::recovery_box(projected, side, view.size, view.size);
        if (!box || stop.stop_requested())
            return {};
        models::SemanticDetections boxes;
        boxes.boxes.push_back(*box);
        const auto rendered = pre::render_operator_view(planarRgb(rgb, stream).unsqueeze(0), view);
        // Restore directly into the same lattice as the original tracking masks.
        grid.size = view.size;
        const auto mask = segmentOperatorView(*state_->model, rendered, grid, boxes, stream, stop);
        if (!mask.is_valid())
            return {};
        // Match the tracking pass's lens-space margin on the packed grid.
        constexpr int padding = kDilation * side / kFrameWidth;
        const auto keep = core::nn::offset_binary_disk(mask, padding).eq(0).as_dtype(DataType::UInt8).as_device(Device::CPU).contiguous();
        const auto* pixels = keep.ptr<uint8_t>();
        const auto* prior = prompt.ptr<uint8_t>();
        auto result = packAutomaticMask(frame, {pixels, keep.numel()}, side, side);
        size_t overlap = 0, predicted = 0, tracked = 0;
        for (size_t i = 0; i < keep.numel(); ++i) {
            const bool hit = (result.masked[i / 64] >> (i % 64)) & 1u;
            predicted += hit;
            tracked += !prior[i];
            overlap += hit && !prior[i];
        }
        // A low-confidence, unrelated or grossly enlarged silhouette must never replace a tracked mask.
        if (!pre::detail::accepts_refinement(overlap, predicted, tracked))
            return {};
        return result;
    }

    OperatorZone::OperatorZone(const std::span<const OperatorDetection> detections, const size_t probes) {
        if (probes < 3)
            return;
        const auto& sphere = sphereDirections();
        std::vector<uint8_t> hit(probes);
        for (const auto& direction : sphere) {
            std::ranges::fill(hit, uint8_t{0});
            for (const auto& detection : detections)
                if (!hit[detection.probe] && inside(detection, direction))
                    hit[detection.probe] = 1;
            size_t count = 0;
            std::array<bool, 3> thirds{};
            for (size_t probe = 0; probe < probes; ++probe) {
                count += hit[probe];
                thirds[probe * 3 / probes] |= hit[probe] != 0;
            }
            if (double(count) >= kMinPersistence * double(probes) && thirds[0] && thirds[1] && thirds[2])
                directions_.push_back(direction);
        }
    }

    bool OperatorZone::accepts(const OperatorDetection& detection) const {
        const auto covers = [&](const auto& direction) { return inside(detection, direction); };
        const auto shared = std::ranges::count_if(directions_, covers);
        const auto smaller = std::min<std::ptrdiff_t>(std::ranges::count_if(sphereDirections(), covers),
                                                      std::ptrdiff_t(directions_.size()));
        return shared > 0 && double(shared) >= kMinZoneOverlap * double(smaller);
    }

    size_t OperatorZone::coverage(const unsigned lens, const pre::OperatorView& view) const {
        return size_t(std::ranges::count_if(directions_, [&](const auto& direction) {
            return projectToView(view, lensDirection(lens, direction)).has_value();
        }));
    }

    CaptureMaskSpec::AutomaticMask packAutomaticMask(
        const uint64_t frame, const std::span<const uint8_t> keep, const int width, const int height,
        const uint64_t clip_first, const uint64_t clip_stop, const uint64_t max_gap) {
        constexpr int side = CaptureMaskSpec::kAutomaticSide;
        assert(width > 0 && height > 0 && keep.size() == size_t(width) * size_t(height));
        Mask mask{frame, std::vector<uint64_t>(CaptureMaskSpec::kAutomaticWords), clip_first, clip_stop, max_gap};
        const double inv_r = 2.0 / double(std::min(width, height));
        const double cx = 0.5 * double(width);
        const double cy = 0.5 * double(height);
        // Any ignored pixel marks every output cell overlapped by its pixel footprint.
        // Outside the circular image aperture nothing is an operator.
        for (int y = 0; y < height; ++y) {
            const double dv = (double(y) + 0.5 - cy) * inv_r;
            const double dv2 = dv * dv;
            if (dv2 > 1.0)
                continue;
            const int oy0 = static_cast<int>(int64_t(y) * side / height);
            const int oy1 = std::min(side, std::max(oy0 + 1, static_cast<int>((int64_t(y + 1) * side + height - 1) / height)));
            const uint8_t* row = keep.data() + size_t(y) * size_t(width);
            for (int x = 0; x < width; ++x) {
                if (row[x])
                    continue;
                const double du = (double(x) + 0.5 - cx) * inv_r;
                if (du * du + dv2 > 1.0)
                    continue;
                // At 2:1 each source pixel overlaps exactly one cell on both axes.
                if (width == 2 * side && height == 2 * side) {
                    const size_t bit = size_t(y / 2) * side + size_t(x / 2);
                    mask.masked[bit / 64] |= uint64_t{1} << (bit % 64);
                    continue;
                }
                const int ox0 = static_cast<int>(int64_t(x) * side / width);
                const int ox1 = std::min(side, std::max(ox0 + 1, static_cast<int>((int64_t(x + 1) * side + width - 1) / width)));
                for (int oy = oy0; oy < oy1; ++oy) {
                    const size_t out_row = size_t(oy) * side;
                    for (int ox = ox0; ox < ox1; ++ox) {
                        const size_t bit = out_row + size_t(ox);
                        mask.masked[bit / 64] |= uint64_t{1} << (bit % 64);
                    }
                }
            }
        }
        return mask;
    }

    bool OperatorZone::touches(const unsigned lens, const std::span<const uint8_t> keep,
                               const int width, const int height) const {
        assert(width > 0 && height > 0 && keep.size() == size_t(width) * size_t(height));
        const float r_px = 0.5f * float(std::min(width, height));
        const float cx = 0.5f * float(width);
        const float cy = 0.5f * float(height);
        return std::ranges::any_of(directions_, [&](const auto& rig) {
            const auto d = lensDirection(lens, rig);
            const float radius = std::acos(std::clamp(d[2], -1.0f, 1.0f)) /
                                 (kFisheyeFov * std::numbers::pi_v<float> / 360.0f);
            if (radius >= 1.0f)
                return false;
            const float scale = radius / std::max(std::hypot(d[0], d[1]), 1e-6f);
            const int x = std::clamp(int(cx + d[0] * scale * r_px), 0, width - 1);
            const int y = std::clamp(int(cy + d[1] * scale * r_px), 0, height - 1);
            return keep[size_t(y) * size_t(width) + size_t(x)] == 0;
        });
    }

    std::vector<std::pair<uint64_t, double>> resolveOperatorMaskOrdinals(
        const OperatorMaskSpan& span, const SourceFrameClock clock) {
        const double fps = (std::isfinite(clock.fps) && clock.fps > 0.0) ? clock.fps : 30.0;
        const uint64_t clip_len =
            span.clip_stop > span.clip_first ? (span.clip_stop - span.clip_first) : uint64_t{0};
        std::vector<std::pair<uint64_t, double>> out;
        if (clip_len == 0)
            return out;
        if (!span.eligible_frames.empty()) {
            out.reserve(span.eligible_frames.size());
            for (size_t i = 0; i < span.eligible_frames.size(); ++i) {
                const uint64_t ord = span.eligible_frames[i];
                if (!span.exact_timestamps && ord >= clip_len)
                    continue;
                const double t = (i < span.eligible_times.size() && std::isfinite(span.eligible_times[i]))
                                     ? span.eligible_times[i]
                                     : double(ord) / fps;
                out.emplace_back(ord, t);
            }
            std::ranges::stable_sort(out, {}, &std::pair<uint64_t, double>::first);
            const auto unique_end = std::unique(
                out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first == b.first; });
            out.erase(unique_end, out.end());
            if (span.max_frames > 0 && out.size() > span.max_frames)
                out.resize(span.max_frames);
            return out;
        }
        std::unordered_set<uint64_t> seen;
        for (const auto& [s, e] : span.segments) {
            if (!std::isfinite(s) || !std::isfinite(e) || e < s)
                continue;
            const int64_t lo_i = std::max<int64_t>(0, static_cast<int64_t>(std::ceil((s - 1e-6) * fps)));
            const int64_t hi_i = static_cast<int64_t>(std::floor((e + 1e-6) * fps));
            if (hi_i < lo_i)
                continue;
            const uint64_t lo = static_cast<uint64_t>(lo_i);
            const uint64_t hi = std::min<uint64_t>(static_cast<uint64_t>(hi_i), clip_len - 1);
            for (uint64_t ord = lo; ord <= hi; ++ord) {
                if (seen.insert(ord).second)
                    out.emplace_back(ord, double(ord) / fps);
                if (span.max_frames > 0 && out.size() >= span.max_frames)
                    break;
            }
            if (span.max_frames > 0 && out.size() >= span.max_frames)
                break;
        }
        std::ranges::sort(out, {}, &std::pair<uint64_t, double>::first);
        return out;
    }

    std::vector<std::pair<uint64_t, double>> selectOperatorProbeOrdinals(
        const std::span<const std::pair<uint64_t, double>> eligible, const size_t max_probes) {
        std::vector<std::pair<uint64_t, double>> probes;
        if (eligible.size() < 3 || max_probes < 3)
            return probes;
        const size_t n = std::min(max_probes, eligible.size());
        probes.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = (i * (eligible.size() - 1)) / (n - 1);
            if (probes.empty() || probes.back().first != eligible[idx].first)
                probes.push_back(eligible[idx]);
        }
        return probes;
    }

    bool decodeOperatorTargetFrame(RigVideo& video, const double target_time, const double min_margin,
                                   const bool exact_timestamps, RigVideoFrame& out) {
        if (!exact_timestamps)
            return video.next(out, std::max(0.0, target_time - min_margin));
        return video.nextAtOrAfter(out, target_time);
    }

    bool isOperatorObservationEligible(
        const OperatorMaskSpan& span,
        const std::span<const std::pair<uint64_t, double>> eligible,
        const SourceFrameClock clock,
        const double timestamp,
        const std::optional<uint64_t> reader_source_frame_index,
        uint64_t& out_global_ord) {
        if (!std::isfinite(timestamp) || eligible.empty())
            return false;
        if (span.exact_timestamps && !reader_source_frame_index.has_value()) {
            const int64_t target_ns = rigTimestampNs(timestamp);
            const auto it = std::lower_bound(
                eligible.begin(), eligible.end(), target_ns,
                [](const auto& entry, const int64_t target) { return rigTimestampNs(entry.second) < target; });
            if (it == eligible.end() || rigTimestampNs(it->second) != target_ns)
                return false;
            out_global_ord = span.clip_first + it->first;
            return true;
        }
        if (!span.exact_timestamps && !span.segments.empty()) {
            const bool inside_segment = std::ranges::any_of(span.segments, [&](const auto& seg) {
                return timestamp >= seg.first - 1e-4 && timestamp <= seg.second + 1e-4;
            });
            if (!inside_segment)
                return false;
        }
        out_global_ord = reader_source_frame_index
                             ? (clock.start_frame + *reader_source_frame_index)
                             : clock.at(timestamp);
        if (out_global_ord < span.clip_first || out_global_ord >= span.clip_stop)
            return false;
        const uint64_t local_ord = out_global_ord - span.clip_first;
        const auto it = std::lower_bound(
            eligible.begin(), eligible.end(), local_ord,
            [](const auto& entry, const uint64_t target) { return entry.first < target; });
        if (it == eligible.end() || it->first != local_ord)
            return false;
        if (span.exact_timestamps) {
            if (rigTimestampNs(timestamp) != rigTimestampNs(it->second))
                return false;
        } else if (!reader_source_frame_index.has_value()) {
            const double fps = (std::isfinite(clock.fps) && clock.fps > 0.0) ? clock.fps : 30.0;
            if (std::abs(timestamp - it->second) > 0.51 / fps)
                return false;
        }
        return true;
    }

    std::vector<std::pair<uint64_t, double>> selectOperatorTrackingTargets(
        const std::span<const std::pair<uint64_t, double>> eligible,
        const std::span<const std::pair<double, double>> segments,
        const std::span<const double> keyframes) {
        constexpr double period = 1.0 / kMaskFps;
        const auto in_same_segment = [&](const double previous, const double next) {
            if (next <= previous || next - previous > kMaxTrackingGap)
                return false;
            if (segments.empty())
                return true;
            return std::ranges::any_of(segments, [&](const auto& segment) {
                return previous >= segment.first - 1e-4 && next <= segment.second + 1e-4;
            });
        };
        std::vector<std::pair<uint64_t, double>> targets;
        const auto has_keyframe_near = [&](const double t_target, const double tol) -> std::optional<double> {
            auto it = std::lower_bound(keyframes.begin(), keyframes.end(), t_target - tol);
            std::optional<double> best;
            double best_dist = tol + 1e-6;
            while (it != keyframes.end() && *it <= t_target + tol) {
                const double d = std::abs(*it - t_target);
                if (d < best_dist) {
                    best_dist = d;
                    best = *it;
                }
                ++it;
            }
            return best;
        };
        const auto pick_nearest_eligible = [&](const size_t seg_begin, const size_t seg_end,
                                               const double target_t) -> size_t {
            auto it = std::lower_bound(
                eligible.begin() + static_cast<std::ptrdiff_t>(seg_begin),
                eligible.begin() + static_cast<std::ptrdiff_t>(seg_end),
                target_t,
                [](const auto& item, const double val) { return item.second < val; });
            if (it == eligible.begin() + static_cast<std::ptrdiff_t>(seg_end))
                return seg_end - 1;
            size_t idx = static_cast<size_t>(it - eligible.begin());
            if (idx > seg_begin &&
                std::abs(eligible[idx - 1].second - target_t) <= std::abs(eligible[idx].second - target_t)) {
                --idx;
            }
            return idx;
        };
        // Iterate each contiguous segment on the absolute half-second grid first, snapping to an
        // indexed keyframe only within a tight local window (<= 0.12s) so irregular GOPs (0.6s/0.8s)
        // never pull samples off the phase-stable cadence.
        const double kf_snap_tol = std::min(0.12, 0.25 * period);
        size_t seg_begin = 0;
        while (seg_begin < eligible.size()) {
            size_t seg_end = seg_begin + 1;
            while (seg_end < eligible.size() && in_same_segment(eligible[seg_end - 1].second, eligible[seg_end].second))
                ++seg_end;
            const double t0 = eligible[seg_begin].second;
            const double t1 = eligible[seg_end - 1].second;
            targets.push_back(eligible[seg_begin]);
            size_t last_idx = seg_begin;
            for (int64_t slot = 1;; ++slot) {
                const double grid_t = t0 + static_cast<double>(slot) * period;
                if (grid_t >= t1 - 0.35 * period)
                    break;
                const double desired_t = has_keyframe_near(grid_t, kf_snap_tol).value_or(grid_t);
                const auto acceptable = [&](const size_t cand) {
                    return cand > last_idx && cand + 1 < seg_end &&
                           eligible[cand].second - eligible[last_idx].second >= 0.35 * period &&
                           t1 - eligible[cand].second >= 0.35 * period;
                };
                size_t pick = pick_nearest_eligible(seg_begin, seg_end, desired_t);
                if (!acceptable(pick) && desired_t != grid_t) {
                    pick = pick_nearest_eligible(seg_begin, seg_end, grid_t);
                }
                if (acceptable(pick)) {
                    targets.push_back(eligible[pick]);
                    last_idx = pick;
                }
            }
            if (seg_end - 1 > last_idx)
                targets.push_back(eligible[seg_end - 1]);
            seg_begin = seg_end;
        }
        return targets;
    }

    bool mergeOperatorPreviewUpdate(core::Tensor& left, core::Tensor& right,
                                    core::Tensor& mask_left, core::Tensor& mask_right,
                                    const OperatorMaskProgress& update) {
        const bool has_left = update.preview_left.is_valid();
        const bool has_right = update.preview_right.is_valid();
        if (!has_left && !has_right)
            return false;
        if (has_left) {
            left = update.preview_left;
            mask_left = update.preview_mask_left;
        }
        if (has_right) {
            right = update.preview_right;
            mask_right = update.preview_mask_right;
        }
        return true;
    }

    bool OperatorWindowPreviewCache::hasAnyLens0Mask() const noexcept {
        return std::ranges::any_of(lens0_masks_, [](const core::Tensor& t) { return t.is_valid(); });
    }

    size_t OperatorWindowPreviewCache::lastLens0MaskedIndex(const size_t fallback_index) const noexcept {
        for (size_t k = lens0_masks_.size(); k > 0; --k) {
            if (lens0_masks_[k - 1].is_valid())
                return k - 1;
        }
        return fallback_index;
    }

    void OperatorWindowPreviewCache::recordLens0Mask(const size_t index,
                                                     const core::Tensor& rgb_left,
                                                     const core::Tensor& keep_left) {
        if (index >= lens0_masks_.size() || !keep_left.is_valid() ||
            !rgb_left.is_valid() || rgb_left.ndim() != 3 || rgb_left.size(2) != 3) {
            return;
        }
        const auto [dw, dh] = previewDimensions(int(rgb_left.size(1)), int(rgb_left.size(0)));
        if (dw <= 0 || dh <= 0)
            return;
        lens0_masks_[index] = downscaleValidMask(keep_left, dw, dh);
    }

    OperatorWindowPreviewPair OperatorWindowPreviewCache::buildPreview(
        const size_t index, const unsigned active_lens,
        const core::Tensor& rgb_left, const core::Tensor& rgb_right,
        const core::Tensor& active_keep) const {
        OperatorWindowPreviewPair out;
        out.preview_left = downscalePreviewRgb(rgb_left);
        out.preview_right = downscalePreviewRgb(rgb_right);
        if (active_lens == 0) {
            if (active_keep.is_valid() && out.preview_left.is_valid()) {
                out.mask_left = downscaleValidMask(
                    active_keep, int(out.preview_left.size(1)), int(out.preview_left.size(0)));
            }
        } else {
            if (index < lens0_masks_.size() && lens0_masks_[index].is_valid())
                out.mask_left = lens0_masks_[index];
            if (active_keep.is_valid() && out.preview_right.is_valid()) {
                out.mask_right = downscaleValidMask(
                    active_keep, int(out.preview_right.size(1)), int(out.preview_right.size(0)));
            }
        }
        return out;
    }

    core::Tensor renderOperatorPreviewWithTint(const core::Tensor& rgb, const core::Tensor& valid_mask) {
        if (!rgb.is_valid() || rgb.ndim() != 3 || rgb.size(2) != 3 || rgb.dtype() != DataType::UInt8)
            return {};
        const Tensor rgb_cpu = rgb.as_device(Device::CPU).contiguous();
        if (!valid_mask.is_valid() || valid_mask.ndim() != 2 || valid_mask.dtype() != DataType::UInt8)
            return rgb_cpu;
        const Tensor mask_cpu = valid_mask.as_device(Device::CPU).contiguous();
        const int h = int(rgb_cpu.size(0));
        const int w = int(rgb_cpu.size(1));
        const int mh = int(mask_cpu.size(0));
        const int mw = int(mask_cpu.size(1));
        if (w <= 0 || h <= 0 || mw <= 0 || mh <= 0)
            return rgb_cpu;

        auto out = Tensor::empty_unpinned({size_t(h), size_t(w), 3}, DataType::UInt8);
        const uint8_t* sptr = rgb_cpu.ptr<uint8_t>();
        const uint8_t* mptr = mask_cpu.ptr<uint8_t>();
        uint8_t* dptr = out.ptr<uint8_t>();
        constexpr float kAlpha = 0.48f;
        constexpr float kInv = 1.0f - kAlpha;
        constexpr float kTintR = 235.0f * kAlpha;
        constexpr float kTintG = 78.0f * kAlpha;
        constexpr float kTintB = 78.0f * kAlpha;
        std::vector<int> mx_lut(static_cast<size_t>(w));
        for (int x = 0; x < w; ++x)
            mx_lut[size_t(x)] = (mw == w) ? x : (x * mw) / w;
        for (int y = 0; y < h; ++y) {
            const uint8_t* srow = sptr + size_t(y) * size_t(w) * 3;
            const uint8_t* mrow = mptr + size_t((mh == h) ? y : (y * mh) / h) * size_t(mw);
            uint8_t* drow = dptr + size_t(y) * size_t(w) * 3;
            for (int x = 0; x < w; ++x) {
                const uint8_t* s = srow + size_t(x) * 3;
                uint8_t* d = drow + size_t(x) * 3;
                if (mrow[mx_lut[size_t(x)]] == 0) {
                    d[0] = static_cast<uint8_t>(std::clamp(kTintR + float(s[0]) * kInv, 0.0f, 255.0f));
                    d[1] = static_cast<uint8_t>(std::clamp(kTintG + float(s[1]) * kInv, 0.0f, 255.0f));
                    d[2] = static_cast<uint8_t>(std::clamp(kTintB + float(s[2]) * kInv, 0.0f, 255.0f));
                } else {
                    d[0] = s[0];
                    d[1] = s[1];
                    d[2] = s[2];
                }
            }
        }
        return out;
    }

    OperatorMasks findOperatorMasks(const RigVideoOptions& reader, const SourceFrameClock clock,
                                    const OperatorMaskSpan& span, const std::array<bool, 2> lenses,
                                    const std::stop_token stop,
                                    const std::function<void(const OperatorMaskProgress&)>& progress) {
        OperatorMasks result;
        if (stop.stop_requested()) {
            result.status = OperatorMaskStatus::Cancelled;
            return result;
        }
        if (reader.decoding.causal_replay) {
            result.status = OperatorMaskStatus::Off;
            LOG_INFO("Operator masking skipped to preserve causal real-time replay");
            return result;
        }
        if (resolveOperatorMaskOrdinals(span, clock).size() < 3) {
            result.status = OperatorMaskStatus::Failed;
            LOG_WARN("Operator masking skipped: fewer than 3 eligible frames in range");
            return result;
        }
        const auto cancelled = [&] { return stop.stop_requested(); };
        try {
            const auto det_state = pre::inspect_cached_model(pre::CachedModel::LlmDet);
            const auto sam_state = pre::inspect_cached_model(pre::CachedModel::Sam2);
            if ((det_state && !det_state->present) || (sam_state && !sam_state->present)) {
                result.status = OperatorMaskStatus::MissingWeights;
                LOG_WARN("Operator masking skipped: detector or SAM2 weights are not installed");
                return result;
            }
            if (progress) {
                progress(OperatorMaskProgress{
                    .phase = OperatorMaskPhase::LoadingWeights,
                    .fraction = 0.0,
                    .completed = 0,
                    .total = 0,
                    .lens = 0,
                    .source_frame = span.clip_first,
                });
            }
            const auto detector = pre::ensure_llmdet_weights(false, cancelled);
            if (!detector) {
                result.status = (stop.stop_requested() || detector.error().code() == lfs::ErrorCode::Cancelled)
                                    ? OperatorMaskStatus::Cancelled
                                    : OperatorMaskStatus::Failed;
                if (result.status == OperatorMaskStatus::Failed)
                    LOG_WARN("Operator masking detector weights unavailable: {}", detector.error().user_message());
                return result;
            }
            auto options = reader;
            options.processing_width_per_camera = kFrameWidth;
            options.decoding.retain_cpu_preview = false;
            options.decoding.native_luma_max_width = 0;
            options.decoding.read_motion_metadata = false;
            options.decoding.fast_keyframe_seek = true;
            options.decoding.keyframes_only = false;
            options.decoding.metadata_callback = {};
            for (auto& camera : options.cameras) {
                camera.attitude_stream_index.reset();
                camera.metadata_format = RigMetadataFormat::None;
            }
            auto finder = std::make_unique<Finder>(options, clock, span, lenses, stop, progress, *detector);
            if (finder->locate() && !stop.stop_requested()) {
                const auto segmenter = pre::ensure_sam2_weights(false, cancelled);
                if (!segmenter) {
                    result.status = (stop.stop_requested() || segmenter.error().code() == lfs::ErrorCode::Cancelled)
                                        ? OperatorMaskStatus::Cancelled
                                        : OperatorMaskStatus::Failed;
                    if (result.status == OperatorMaskStatus::Failed)
                        LOG_WARN("Operator masking SAM2 weights unavailable: {}", segmenter.error().user_message());
                    return result;
                }
                result.lenses = finder->track(*segmenter);
            }
            const bool locate_failed = finder->locateFailed();
            const bool track_decode_failed = finder->trackDecodeFailed();
            finder.reset();
            if (stop.stop_requested()) {
                result.lenses = {};
                result.status = OperatorMaskStatus::Cancelled;
                return result;
            }
            if (locate_failed) {
                result.lenses = {};
                result.status = OperatorMaskStatus::Failed;
                LOG_WARN("Operator masks: locate failed due to incomplete decode");
                return result;
            }
            for (size_t lens = 0; lens < 2; ++lens) {
                const auto& lens_masks = result.lenses[lens];
                size_t detected_nonempty = 0;
                for (const auto& m : lens_masks) {
                    if (m.state == CaptureMaskSpec::AutomaticMaskState::Detected && hasMaskedBit(m))
                        ++detected_nonempty;
                }
                // Require genuine persistence on THIS lens within THIS clip (>= 2 detected frames
                // and at least 25% of evaluated frames on this lens) so a single stray false positive
                // cannot activate gravity nadir fallback.
                result.persistent_operator_confirmed_per_lens[lens] =
                    detected_nonempty >= 2 && detected_nonempty * 4 >= lens_masks.size();
            }
            const bool any_nonempty =
                std::ranges::any_of(result.lenses[0], hasMaskedBit) ||
                std::ranges::any_of(result.lenses[1], hasMaskedBit);
            result.persistent_operator_confirmed =
                result.persistent_operator_confirmed_per_lens[0] ||
                result.persistent_operator_confirmed_per_lens[1];
            if (any_nonempty) {
                result.status = track_decode_failed ? OperatorMaskStatus::Partial : OperatorMaskStatus::Masked;
            } else if (track_decode_failed) {
                result.lenses = {};
                result.persistent_operator_confirmed = false;
                result.persistent_operator_confirmed_per_lens = {false, false};
                result.status = OperatorMaskStatus::Failed;
            } else {
                result.lenses = {};
                result.persistent_operator_confirmed = false;
                result.persistent_operator_confirmed_per_lens = {false, false};
                result.status = OperatorMaskStatus::NotFound;
            }
            LOG_INFO("Operator masks: {} on lens 1, {} on lens 2 ({})",
                     result.lenses[0].size(), result.lenses[1].size(),
                     operatorMaskStatusName(result.status));
        } catch (const std::exception& error) {
            result.lenses = {};
            result.status = stop.stop_requested() ? OperatorMaskStatus::Cancelled : OperatorMaskStatus::Failed;
            if (result.status == OperatorMaskStatus::Failed)
                LOG_WARN("Operator masking failed, continuing without it: {}", error.what());
        }
        return result;
    }

    OperatorMasks findOperatorMasks(const RigVideoOptions& reader, const SourceFrameClock clock,
                                    const OperatorMaskSpan& span, const std::array<bool, 2> lenses,
                                    const std::stop_token stop, const std::function<void(double)>& progress) {
        if (!progress)
            return findOperatorMasks(reader, clock, span, lenses, stop,
                                     std::function<void(const OperatorMaskProgress&)>{});
        return findOperatorMasks(reader, clock, span, lenses, stop,
                                 [&](const OperatorMaskProgress& update) { progress(update.fraction); });
    }

    void RigClipSelectionState::reset(std::vector<RigClipTimelineInfo> clip_list,
                                      const io::CaptureRange& capture_range,
                                      const double total_dur,
                                      const double initial_seek_time,
                                      const double fps,
                                      const bool is_realtime,
                                      const size_t max_frames) {
        clips = std::move(clip_list);
        range = capture_range;
        total_duration = total_dur;
        target_fps = (std::isfinite(fps) && fps > 0.0) ? fps : 30.0;
        use_range = !range.isDefault(total_duration);
        kept_segments = use_range ? range.keptSegments(total_duration) : std::vector<io::CaptureSpan>{};
        realtime = is_realtime;
        maximum_frames = max_frames;

        clip_index = 0;
        while (clip_index + 1 < clips.size() &&
               clips[clip_index + 1].start_offset > clips[clip_index].start_offset &&
               initial_seek_time >= clips[clip_index + 1].start_offset) {
            ++clip_index;
        }
        active_clip_offset = clips.empty() ? 0.0 : clips[clip_index].start_offset;
        local_next_time = std::max(0.0, initial_seek_time - active_clip_offset);
        density_clip_index = std::numeric_limits<size_t>::max();
        density_kept_count = 0;
        density_has_kept_time = false;
        density_last_kept_time = 0.0;
        has_emitted = false;
        last_emitted_global_t = 0.0;
        emitted_count = 0;
    }

    bool RigClipSelectionState::advanceToNextClip() {
        ++clip_index;
        if (clip_index >= clips.size())
            return false;
        const double next_offset = std::max(
            clips[clip_index].start_offset,
            has_emitted ? last_emitted_global_t + 1e-3 : 0.0);
        if (use_range && range.out_time >= 0.0 && next_offset > range.out_time + 1e-3)
            return false;
        active_clip_offset = next_offset;
        local_next_time = 0.0;
        return true;
    }

    RigFrameStepResult RigClipSelectionState::evaluateFrame(const double local_t) {
        if (reachedLimit() || clip_index >= clips.size())
            return {RigFrameDecision::Stop, clip_index, active_clip_offset, local_t, active_clip_offset + local_t};
        local_next_time = local_t + 1.0 / target_fps - 0.001;
        const double global_t = active_clip_offset + local_t;
        if (use_range) {
            if (range.out_time >= 0.0 && global_t > range.out_time + 1e-3)
                return {RigFrameDecision::Stop, clip_index, active_clip_offset, local_t, global_t};
            if (!range.isTimeKept(global_t, 1e-3)) {
                if (!realtime) {
                    double next_kept = -1.0;
                    for (const auto& seg : kept_segments) {
                        if (seg.end > global_t + 1e-3) {
                            next_kept = std::max(seg.start, global_t + 1e-3);
                            break;
                        }
                    }
                    if (next_kept < 0.0)
                        return {RigFrameDecision::Stop, clip_index, active_clip_offset, local_t, global_t};
                    if (clip_index + 1 < clips.size() &&
                        next_kept >= clips[clip_index + 1].start_offset - 1e-3) {
                        size_t target_clip = clip_index + 1;
                        while (target_clip + 1 < clips.size() &&
                               next_kept >= clips[target_clip + 1].start_offset - 1e-3) {
                            ++target_clip;
                        }
                        clip_index = target_clip;
                        active_clip_offset = std::max(
                            clips[clip_index].start_offset,
                            has_emitted ? last_emitted_global_t + 1e-3 : 0.0);
                        const double seek_local = std::max(0.0, next_kept - clips[clip_index].start_offset);
                        local_next_time = seek_local;
                        return {RigFrameDecision::JumpClip, clip_index, active_clip_offset, seek_local, global_t};
                    }
                    if (next_kept > global_t + 1.5) {
                        const double seek_local = std::max(0.0, next_kept - active_clip_offset);
                        local_next_time = seek_local;
                        return {RigFrameDecision::SeekLocal, clip_index, active_clip_offset, seek_local, global_t};
                    }
                }
                return {RigFrameDecision::Skip, clip_index, active_clip_offset, local_t, global_t};
            }
            if (density_clip_index != clip_index) {
                density_clip_index = clip_index;
                density_kept_count = 0;
                density_has_kept_time = false;
                density_last_kept_time = 0.0;
            }
            const auto [clip_density_mode, clip_density_param] =
                range.resolvedClipDensity(static_cast<size_t>(clips[clip_index].start_frame));
            const size_t kept_ordinal = density_kept_count++;
            if (clip_density_mode == io::CaptureDensityMode::EveryNth) {
                const size_t step = static_cast<size_t>(std::max(1LL, std::llround(clip_density_param)));
                if (step > 1 && (kept_ordinal % step) != 0)
                    return {RigFrameDecision::Skip, clip_index, active_clip_offset, local_t, global_t};
            } else if (clip_density_mode == io::CaptureDensityMode::Fps) {
                const double min_dt = 1.0 / std::max(1e-3, clip_density_param);
                if (density_has_kept_time && (global_t - density_last_kept_time) < (min_dt - 1e-3))
                    return {RigFrameDecision::Skip, clip_index, active_clip_offset, local_t, global_t};
            }
            density_has_kept_time = true;
            density_last_kept_time = global_t;
        }
        has_emitted = true;
        last_emitted_global_t = global_t;
        ++emitted_count;
        return {RigFrameDecision::Keep, clip_index, active_clip_offset, local_t, global_t};
    }

    std::vector<OperatorMaskSpan> planOperatorMaskSpans(
        const std::span<const RigClipTimelineInfo> clips,
        const io::CaptureRange& range,
        const double total_duration,
        const double initial_seek_time,
        const double target_fps,
        const size_t maximum_frames,
        const std::vector<double>* const source_frame_times) {
        std::vector<OperatorMaskSpan> spans(clips.size());
        if (clips.empty() || !(total_duration > 0.0))
            return spans;

        const double resolved_fps =
            (std::isfinite(target_fps) && target_fps > 0.0) ? target_fps : 30.0;
        const auto global_kept = range.keptSegments(total_duration);
        for (size_t i = 0; i < clips.size(); ++i) {
            const auto& c = clips[i];
            const double src_fps = c.fps > 0.0 ? c.fps : resolved_fps;
            const uint64_t fcount =
                c.frame_count > 0
                    ? c.frame_count
                    : static_cast<uint64_t>(std::max<int64_t>(0, std::llround(c.duration * src_fps)));
            spans[i].clip_first = c.start_frame;
            spans[i].clip_stop = c.start_frame + fcount;
            for (const auto& seg : global_kept) {
                const double s = std::max({0.0, initial_seek_time - c.start_offset, seg.start - c.start_offset});
                const double e = std::min(c.duration, seg.end - c.start_offset);
                if (e >= s)
                    spans[i].segments.emplace_back(s, e);
            }
        }

        RigClipSelectionState state;
        state.reset(std::vector<RigClipTimelineInfo>(clips.begin(), clips.end()),
                    range, total_duration, initial_seek_time, resolved_fps,
                    /*is_realtime=*/false, maximum_frames);

        while (state.clip_index < clips.size() && !state.reachedLimit()) {
            const size_t ci = state.clip_index;
            const auto& c = clips[ci];
            const double src_fps = c.fps > 0.0 ? c.fps : resolved_fps;
            const uint64_t fcount =
                c.frame_count > 0
                    ? c.frame_count
                    : static_cast<uint64_t>(std::max<int64_t>(0, std::llround(c.duration * src_fps)));
            const bool has_clip_times = !c.frame_times.empty();
            const uint64_t iter_count = has_clip_times ? static_cast<uint64_t>(c.frame_times.size()) : fcount;
            const bool clip_has_src_times =
                !has_clip_times && source_frame_times != nullptr && (c.start_frame + fcount) <= source_frame_times->size();
            const double clip_src_t0 = clip_has_src_times ? (*source_frame_times)[c.start_frame] : 0.0;
            if (has_clip_times)
                spans[ci].exact_timestamps = true;

            bool jumped_or_stopped = false;
            for (uint64_t local_idx = 0; local_idx < iter_count; ++local_idx) {
                const double local_t =
                    has_clip_times
                        ? std::max(0.0, c.frame_times[local_idx])
                        : (clip_has_src_times
                               ? std::max(0.0, (*source_frame_times)[c.start_frame + local_idx] - clip_src_t0)
                               : double(local_idx) / src_fps);
                if (local_t + 1e-6 < state.local_next_time)
                    continue;
                const auto step = state.evaluateFrame(local_t);
                if (step.decision == RigFrameDecision::Stop) {
                    jumped_or_stopped = true;
                    state.clip_index = clips.size();
                    break;
                }
                if (step.decision == RigFrameDecision::JumpClip) {
                    jumped_or_stopped = true;
                    break;
                }
                if (step.decision == RigFrameDecision::Keep) {
                    if (!c.skip_mask_probe) {
                        spans[ci].eligible_frames.push_back(local_idx);
                        spans[ci].eligible_times.push_back(local_t);
                    }
                    if (state.reachedLimit()) {
                        jumped_or_stopped = true;
                        state.clip_index = clips.size();
                        break;
                    }
                }
            }
            if (!jumped_or_stopped && !state.advanceToNextClip())
                break;
        }
        if (maximum_frames > 0) {
            for (auto& span : spans)
                span.max_frames = span.eligible_frames.size();
        }
        return spans;
    }

} // namespace lfs::slam
