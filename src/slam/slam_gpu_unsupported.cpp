/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Builds without CUDA: video decoding, SIFT, dense depth and operator masks have no port to
// the other tensor backends. LiDAR captures do not need them.

#include "lidar_inertial_slam.hpp"
#include "operator_mask.hpp"
#include "recording_metadata.hpp"
#include "session_runner.hpp"
#include "sift_matcher.hpp"
#include "tensor_sift.hpp"
#include "video.hpp"

#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/slam_capture_path.hpp>
#include <stdexcept>

namespace lfs::slam {
    namespace {
        constexpr const char* kUnsupported =
            "Video capture and camera tracking need an NVIDIA graphics card, and this build has no CUDA support. "
            "LiDAR captures still work.";

        [[noreturn]] void unsupported() { throw std::runtime_error(kUnsupported); }

        struct LidarSessionRunner final : SessionRunner {
            void run(const Options& requested, const std::optional<MultiCameraRigOptions>& multi_rig,
                     const std::filesystem::path&, const std::stop_token stop) override {
                const auto started = Clock::now();
                Options options = requested;
                Snapshot state;
                state.tracking_color = options.color;
                state.running = true;
                state.phase = SlamPhase::Opening;
                state.state = "Opening";
                state.message = "Opening capture metadata";
                publish(state);
                try {
                    cleanupOwnedTempStagingDir();
                    if (multi_rig || options.videos.size() > 1)
                        unsupported();
                    if (!options.videos.empty())
                        options.video = options.videos.front();
                    if (core::native_fs::is_directory(options.video) &&
                        !core::discover_slam_video_files(options.video).empty())
                        unsupported();
                    state.source_video_paths = {options.video};
                    state.video_count = 1;
                    state.active_video_index = 0;

                    const auto metadata = readRecordingMetadata(options.video, options.camera_vendor, stop,
                                                                options.packed_fisheye, options.assume_equirectangular);
                    if (metadata.report.value("input_kind", std::string{}) != "lidar_rig_mcap")
                        unsupported();
                    state.resolved_video_colors = std::make_shared<const io::video::VideoStreamColorTable>(
                        io::video::buildVideoStreamColorTable(metadata.stream_hdr_formats, options.color));
                    runLidarInertialSession(
                        options, metadata, state, stop, started,
                        [this](Snapshot& s) { publish(s); },
                        [this](std::stop_token st) { waitWhilePaused(st); },
                        &owned_temp_staging_dir);
                } catch (const std::exception& error) {
                    if (!stop.stop_requested()) {
                        LOG_ERROR("SLAM tracking session failed: {}", error.what());
                        state.phase = SlamPhase::Error;
                        state.state = "Error";
                        state.error = error.what();
                        state.message = "Tracking could not continue";
                    } else {
                        LOG_DEBUG("SLAM tracking exited after stop request: {}", error.what());
                    }
                }
                finish(state, stop);
            }
        };
    } // namespace

    std::string visualSlamUnavailableReason() { return kUnsupported; }

    std::unique_ptr<SessionRunner> makeSessionRunner() { return std::make_unique<LidarSessionRunner>(); }

    struct Video::Impl {};
    Video::Video(const std::filesystem::path&, int, std::stop_token, VideoOptions) { unsupported(); }
    Video::~Video() = default;
    bool Video::next(VideoFrame&, double, std::chrono::steady_clock::time_point) { unsupported(); }
    void Video::seek(double) { unsupported(); }
    bool Video::seekForTarget(double, double) { unsupported(); }
    int Video::width() const { return 0; }
    int Video::height() const { return 0; }
    int Video::sourceWidth() const { return 0; }
    int Video::sourceHeight() const { return 0; }
    double Video::duration() const { return 0.0; }
    bool Video::isImageSequence() const { return false; }
    VideoDiagnostics Video::diagnostics() const { return {}; }
    void Video::setSourceEpoch(std::chrono::steady_clock::time_point) {}
    void Video::shiftSourceEpoch(std::chrono::steady_clock::duration) {}

    void preflightVideoColorStreams(const io::video::VideoStreamColorTable&, std::stop_token, VideoDecoder, bool) {
        unsupported();
    }
    void preflightVideoColorStream(const std::filesystem::path&, std::optional<int>, const io::video::VideoColorOptions&,
                                   const std::shared_ptr<const io::video::VideoStreamColorTable>&, std::stop_token,
                                   VideoDecoder, bool) {
        unsupported();
    }
    void extractNativeVideoFrames(const std::filesystem::path&, std::optional<int>, VideoColorMatrix,
                                  std::vector<NativeFrameRequest>,
                                  const std::function<void(uint64_t, const core::Tensor&)>&, std::stop_token, bool, bool,
                                  const io::video::VideoColorOptions&,
                                  std::shared_ptr<const io::video::VideoStreamColorTable>) {
        unsupported();
    }
    void extractNativeVideoBatches(std::vector<NativeVideoExtractBatch>, VideoColorMatrix,
                                   const std::function<void(uint64_t, const core::Tensor&)>&, std::stop_token, bool, bool,
                                   size_t, const io::video::VideoColorOptions&,
                                   std::shared_ptr<const io::video::VideoStreamColorTable>) {
        unsupported();
    }

    struct TensorSift::Impl {};
    TensorSift::TensorSift() { unsupported(); }
    TensorSift::~TensorSift() = default;
    void TensorSift::extract(const core::Tensor&, std::vector<Keypoint>&, DescriptorMatrix&, bool, SiftFingerprint*) {
        unsupported();
    }
    void TensorSift::extractPair(const std::array<const core::Tensor*, 2>&, std::array<std::vector<Keypoint>, 2>&,
                                 std::array<DescriptorMatrix, 2>&, bool, std::array<SiftFingerprint, 2>*) {
        unsupported();
    }
    void TensorSift::extractBatch(std::span<const core::Tensor* const>, std::vector<std::vector<Keypoint>>&,
                                  std::vector<DescriptorMatrix>&, bool, std::vector<SiftFingerprint>*) {
        unsupported();
    }

    std::vector<std::pair<int, int>> matchSiftGpu(const DescriptorMatrix&, const DescriptorMatrix&, const SiftMatchConfig&) {
        unsupported();
    }
    std::vector<std::pair<int, int>> matchSiftGpuBytes(std::span<const uint8_t>, uint32_t, std::span<const uint8_t>, uint32_t,
                                                       const SiftMatchConfig&) {
        unsupported();
    }
    std::vector<std::vector<std::pair<int, int>>> matchSiftGpuBatch(std::span<const DescriptorBatchItem>,
                                                                    std::span<const DescriptorBatchPair>,
                                                                    const SiftMatchConfig&) {
        unsupported();
    }
    void releaseSiftMatcherGpuCache() noexcept {}

    std::vector<OperatorMaskSpan> planOperatorMaskSpans(std::span<const RigClipTimelineInfo>, const io::CaptureRange&, double,
                                                        double, double, size_t, const std::vector<double>*) {
        unsupported();
    }
    OperatorMasks findOperatorMasks(const RigVideoOptions&, SourceFrameClock, const OperatorMaskSpan&, std::array<bool, 2>,
                                    std::stop_token, const std::function<void(const OperatorMaskProgress&)>&) {
        unsupported();
    }
    OperatorMasks findOperatorMasks(const RigVideoOptions&, SourceFrameClock, const OperatorMaskSpan&, std::array<bool, 2>,
                                    std::stop_token, const std::function<void(double)>&) {
        unsupported();
    }
} // namespace lfs::slam
