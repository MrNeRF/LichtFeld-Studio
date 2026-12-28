/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar_inertial_slam.hpp"

#include "colmap_export.hpp"
#include "image_sequence.hpp"
#include "lidar/colorized_cloud.hpp"
#include "lidar/gnss_rtk.hpp"
#include "lidar/ieskf.hpp"
#include "lidar/lio_types.hpp"
#include "lidar/loop_closure.hpp"
#include "lidar/visual_lidar_refinement.hpp"
#include "preview.hpp"
#include "sift_matcher.hpp"
#include "tensor_sift.hpp"
#include "tersus_mvp_s1.hpp"

#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <io/mcap_reader.hpp>
#include <io/rosbag_reader.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace lfs::slam {
    using namespace lfs::io;
    namespace {
        using namespace lfs::slam::lidar;

        std::filesystem::path createPerRunTempDir() {
            std::random_device rd;
            std::mt19937_64 gen(rd());
            const uint64_t token = gen();
            const auto dir = lfs::core::native_fs::temp_directory_path() / std::format("lfs_slam_lidar_{:016x}", token);
            lfs::core::native_fs::create_directories(dir);
            return dir;
        }

        void removeDirQuietly(const std::filesystem::path& dir) noexcept {
            if (dir.empty())
                return;
            std::error_code ec;
            lfs::core::native_fs::remove_all(dir, ec);
        }

        [[nodiscard]] double effectiveLensCircleFraction(const size_t lens,
                                                         const TersusCameraCalibration& cam,
                                                         const CaptureMaskSpec* capture_masks) noexcept {
            if (!capture_masks)
                return cam.circle_radius_fraction;
            return capture_masks->effectiveCircleRadiusFraction(lens, cam.circle_radius_fraction);
        }

        std::string toLowerAsciiLocal(std::string s) {
            for (char& c : s) {
                if (c >= 'A' && c <= 'Z')
                    c = static_cast<char>(c - 'A' + 'a');
            }
            return s;
        }

        struct LiveLensMatchRef {
            core::Tensor ref_rgb;
            core::Tensor ref_rendered;
            size_t ref_rendered_pair = std::numeric_limits<size_t>::max();
            std::vector<Eigen::Vector2d> ref_xy;
            DescriptorMatrix ref_desc;
            Eigen::Matrix3d R_wc = Eigen::Matrix3d::Identity();
            Eigen::Vector3d C_w = Eigen::Vector3d::Zero();
            size_t pair_idx = 0;
            size_t last_kps = 0;
        };

        void updateLiveFeatureMatchPreview(
            const size_t lens_idx,
            const size_t pidx,
            const uint64_t source_frame_index,
            const PreviewImageBuffer& prev,
            const TersusCameraCalibration& cam,
            const rig::LensCalibration& rcal,
            const CaptureMaskSpec* capture_masks,
            std::unique_ptr<TensorSift>& live_sift,
            bool& live_sift_disabled,
            std::array<LiveLensMatchRef, 2>& refs,
            Snapshot& state) {
            if (prev.rgb.empty() || prev.width <= 0 || prev.height <= 0)
                return;
            auto curr_rgb = core::Tensor::empty({size_t(prev.height), size_t(prev.width), 3},
                                                core::Device::CPU, core::DataType::UInt8);
            std::memcpy(curr_rgb.ptr<uint8_t>(), prev.rgb.data(), prev.rgb.size());

            // Lazy GPU SIFT acquisition; gracefully degrade to raw preview if unavailable.
            if (!live_sift && !live_sift_disabled) {
                try {
                    live_sift = std::make_unique<TensorSift>();
                } catch (const std::exception& err) {
                    LOG_WARN("Live SIFT feature preview unavailable ({}); showing raw camera preview", err.what());
                    live_sift_disabled = true;
                }
            }
            if (!live_sift) {
                if (lens_idx == 0)
                    state.preview = std::move(curr_rgb);
                else
                    state.preview_right = std::move(curr_rgb);
                return;
            }

            std::vector<Keypoint> raw_kps;
            DescriptorMatrix raw_desc;
            try {
                live_sift->extract(curr_rgb, raw_kps, raw_desc, false, nullptr);
            } catch (const std::exception& err) {
                LOG_WARN("Live SIFT extraction disabled after error: {}", err.what());
                live_sift.reset();
                live_sift_disabled = true;
                if (lens_idx == 0)
                    state.preview = std::move(curr_rgb);
                else
                    state.preview_right = std::move(curr_rgb);
                return;
            }

            const double sx = double(cam.width) / double(prev.width);
            const double sy = double(cam.height) / double(prev.height);
            const bool apply_circle = !capture_masks || capture_masks->enable_lens_circle;
            const double circle_frac = std::max(0.1, effectiveLensCircleFraction(lens_idx, cam, capture_masks) - 0.01);
            const double max_r = circle_frac * double(std::min(cam.width, cam.height));

            std::vector<size_t> kept;
            kept.reserve(raw_kps.size());
            std::vector<Eigen::Vector2d> curr_xy;
            curr_xy.reserve(raw_kps.size());
            std::vector<DisplayPoint> display;
            display.reserve(raw_kps.size());
            for (size_t k = 0; k < raw_kps.size(); ++k) {
                const double u = double(raw_kps[k].pt.x) * sx;
                const double v = double(raw_kps[k].pt.y) * sy;
                if (apply_circle && std::hypot(u - cam.cx, v - cam.cy) > max_r) {
                    ++state.masked_keypoints_rejected;
                    continue;
                }
                const double u_norm = u / double(cam.width);
                const double v_norm = v / double(cam.height);
                if (capture_masks &&
                    !capture_masks->isPixelValid(lens_idx, source_frame_index, u_norm, v_norm, nullptr, 0, 0, 2)) {
                    ++state.masked_keypoints_rejected;
                    continue;
                }
                if (capture_masks &&
                    !capture_masks->isPixelValid(lens_idx, source_frame_index, u_norm, v_norm, nullptr, 0, 0, 0)) {
                    ++state.masked_keypoints_in_mask;
                }
                kept.push_back(k);
                curr_xy.emplace_back(u, v);
                display.push_back({glm::vec2(float(u), float(v)), false});
            }

            DescriptorMatrix curr_desc;
            std::vector<uint8_t> qbytes(kept.size() * kRootSiftDim);
            raw_desc.ensureQuantized();
            for (size_t i = 0; i < kept.size(); ++i)
                std::memcpy(qbytes.data() + i * kRootSiftDim, raw_desc.uint8Row(kept[i]), kRootSiftDim);
            curr_desc.setQuantizedOnly(kept.size(), std::move(qbytes));

            auto& ref = refs[lens_idx];
            ref.last_kps = curr_xy.size();
            state.features = refs[0].last_kps + refs[1].last_kps;
            if (state.lens_features.size() < 2)
                state.lens_features.assign(2, 0);
            if (state.lens_inliers.size() < 2)
                state.lens_inliers.assign(2, 0);
            state.lens_features[lens_idx] = curr_xy.size();

            size_t inlier_count = 0;
            core::Tensor rendered;
            core::Tensor ref_rendered;
            if (ref.ref_rgb.is_valid() && ref.ref_desc.rows >= 12 && curr_desc.rows >= 12) {
                std::vector<DescriptorBatchItem> items = {
                    {ref.ref_desc.uint8Bytes(), uint32_t(ref.ref_desc.rows)},
                    {curr_desc.uint8Bytes(), uint32_t(curr_desc.rows)},
                };
                std::vector<DescriptorBatchPair> pairs = {{0u, 1u}};
                SiftMatchConfig mcfg;
                mcfg.max_ratio = 0.78f;
                mcfg.max_distance = 0.65f;
                mcfg.cross_check = true;
                const auto batch = matchSiftGpuBatch(items, pairs, mcfg);
                const auto& matches = batch.empty() ? std::vector<std::pair<int, int>>{} : batch[0];

                MatchPreviewInput minput;
                minput.ref_rgb = ref.ref_rgb;
                minput.ref_width = cam.width;
                minput.ref_height = cam.height;
                minput.ref_keyframe_id = static_cast<uint32_t>(ref.pair_idx);
                minput.matches.reserve(matches.size());

                const Eigen::Vector3d baseline = prev.C_W - ref.C_w;
                const double bl_norm = baseline.norm();
                const Eigen::Matrix3d R_cw_ref = ref.R_wc.transpose();
                const Eigen::Matrix3d R_cw_cur = prev.R_WC.transpose();

                for (const auto& [ri, ci] : matches) {
                    if (ri < 0 || size_t(ri) >= ref.ref_xy.size() || ci < 0 || size_t(ci) >= curr_xy.size())
                        continue;
                    Eigen::Vector3d r0, r1;
                    if (!unprojectFisheyeRay(rcal, ref.ref_xy[size_t(ri)].x(), ref.ref_xy[size_t(ri)].y(), r0) ||
                        !unprojectFisheyeRay(rcal, curr_xy[size_t(ci)].x(), curr_xy[size_t(ci)].y(), r1)) {
                        continue;
                    }
                    const Eigen::Vector3d d0 = (ref.R_wc * r0).normalized();
                    const Eigen::Vector3d d1 = (prev.R_WC * r1).normalized();

                    float depth_m = 4.0f;
                    bool geom_ok = false;
                    if (bl_norm >= 0.08) {
                        const auto tri = engine::triangulateRays(ref.C_w, d0, prev.C_W, d1);
                        if (tri.valid && tri.depth1 > 0.35 && tri.depth1 < 45.0 &&
                            tri.depth2 > 0.35 && tri.depth2 < 45.0) {
                            double u0 = 0.0, v0 = 0.0, u1 = 0.0, v1 = 0.0;
                            if (projectFisheyeWithJacobian(cam, R_cw_ref * (tri.position - ref.C_w), u0, v0) &&
                                projectFisheyeWithJacobian(cam, R_cw_cur * (tri.position - prev.C_W), u1, v1)) {
                                const double e0 = std::hypot(u0 - ref.ref_xy[size_t(ri)].x(), v0 - ref.ref_xy[size_t(ri)].y());
                                const double e1 = std::hypot(u1 - curr_xy[size_t(ci)].x(), v1 - curr_xy[size_t(ci)].y());
                                if (e0 < 10.0 && e1 < 10.0) {
                                    depth_m = static_cast<float>(tri.depth2);
                                    geom_ok = true;
                                }
                            }
                        } else if (d0.dot(d1) > 0.997) {
                            depth_m = 20.0f;
                            geom_ok = true;
                        }
                    } else if (d0.dot(d1) > 0.996) {
                        geom_ok = true;
                    }
                    if (!geom_ok)
                        continue;
                    display[size_t(ci)].mapped = true;
                    minput.matches.push_back({
                        glm::vec2(float(ref.ref_xy[size_t(ri)].x()), float(ref.ref_xy[size_t(ri)].y())),
                        glm::vec2(float(curr_xy[size_t(ci)].x()), float(curr_xy[size_t(ci)].y())),
                        static_cast<uint8_t>(lens_idx),
                        true,
                        depth_m,
                    });
                    ++inlier_count;
                }
                rendered = renderLiveFlowPreview(curr_rgb, display, minput, state);
                if (!ref.ref_rendered.is_valid() || ref.ref_rendered_pair != ref.pair_idx) {
                    ref.ref_rendered = renderRefPreview(ref.ref_rgb, state);
                    ref.ref_rendered_pair = ref.pair_idx;
                    ref_rendered = ref.ref_rendered;
                }
            } else {
                MatchPreviewInput empty_input;
                empty_input.ref_width = cam.width;
                empty_input.ref_height = cam.height;
                rendered = renderLiveFlowPreview(curr_rgb, display, empty_input, state);
                ref_rendered = renderRefPreview(curr_rgb, state);
            }
            state.lens_inliers[lens_idx] = inlier_count;

            if (lens_idx == 0) {
                state.preview = std::move(rendered);
                if (ref_rendered.is_valid())
                    state.preview_ref = std::move(ref_rendered);
            } else {
                state.preview_right = std::move(rendered);
                if (ref_rendered.is_valid())
                    state.preview_ref_right = std::move(ref_rendered);
            }

            if (!ref.ref_rgb.is_valid() || (pidx >= ref.pair_idx + 4) || (inlier_count < 22 && curr_desc.rows >= 40)) {
                ref.ref_rgb = std::move(curr_rgb);
                ref.ref_rendered = core::Tensor{};
                ref.ref_rendered_pair = std::numeric_limits<size_t>::max();
                ref.ref_xy = std::move(curr_xy);
                ref.ref_desc = std::move(curr_desc);
                ref.R_wc = prev.R_WC;
                ref.C_w = prev.C_W;
                ref.pair_idx = pidx;
            }
        }
    } // namespace

    void runLidarInertialSession(
        const Options& options,
        const RecordingMetadata&,
        Snapshot& state,
        const std::stop_token stop,
        const std::chrono::steady_clock::time_point started,
        const std::function<void(Snapshot&)>& publish,
        const std::function<void(std::stop_token)>& wait_if_paused,
        std::filesystem::path* owned_temp_dir) {
        using Clock = std::chrono::steady_clock;
        const LioParams params;

        state.phase = SlamPhase::Opening;
        state.startup_progress = 0.15;
        state.state = "Opening LiDAR rig";
        state.message = "Reading LiDAR rig calibration and container index";
        publish(state);

        TersusMvpS1Capture cap = loadLidarRigCapture(options.video);
        if (cap.isShareC1() && !cap.imu_calibrated) {
            throw std::runtime_error(
                "SHARE capture is missing calibrated LiDAR-IMU extrinsics and cannot run SLAM");
        }
        std::optional<McapSummary> mcap_summary;
        std::optional<RosbagSummary> rosbag_summary;
        uint64_t container_start_ns = 0;
        double container_duration_s = 0.0;

        if (cap.isRos1Bag()) {
            state.message = "Reading " + cap.model + " calibration and ROS 1 bag index";
            publish(state);
            rosbag_summary = readRosbagSummary(cap.mcap_path);
            container_start_ns = rosbag_summary->start_time_ns;
            container_duration_s = rosbag_summary->durationSeconds();
        } else {
            state.message = "Reading Tersus " + cap.model + " calibration and MCAP index";
            publish(state);
            mcap_summary = readMcapSummary(cap.mcap_path);
            container_start_ns = mcap_summary->start_time_ns;
            container_duration_s = mcap_summary->durationSeconds();
        }

        ShareInfoBagTelemetry share_info_telemetry;
        if (cap.isShareC1() && !cap.info_bag_path.empty()) {
            try {
                share_info_telemetry = readShareInfoBag(cap.info_bag_path, cap.lidar_model, cap.project_name, stop);
                LOG_INFO("SHARE C1 auxiliary info bag loaded: {} PPS anchors, {} base_info, {} sys_info, {} shot_triggers",
                         share_info_telemetry.pps_anchors.size(),
                         share_info_telemetry.lidar_base_info_messages,
                         share_info_telemetry.sys_info_messages,
                         share_info_telemetry.shot_trigger_messages);
            } catch (const std::exception& err) {
                LOG_WARN("Failed reading SHARE auxiliary info bag '{}': {}",
                         core::path_to_utf8(cap.info_bag_path), err.what());
            }
        }

        LidarRigClock rig_clock;
        rig_clock.first_log_ns = container_start_ns;
        rig_clock.imu_offset_ns = cap.imu_time_offset_ns;
        rig_clock.has_split_clock = cap.isShareC1();
        if (cap.isShareC1() && !share_info_telemetry.pps_anchors.empty()) {
            const uint64_t rec_start = rosbag_summary ? rosbag_summary->start_time_ns : 0;
            const uint64_t rec_end = rosbag_summary ? rosbag_summary->end_time_ns : 0;
            if (validateSharePpsOverlap(share_info_telemetry.pps_anchors, rec_start, rec_end)) {
                rig_clock.pps_anchors = std::move(share_info_telemetry.pps_anchors);
            } else {
                LOG_WARN("SHARE auxiliary info bag PPS anchors do not overlap main bag host range; using IMU clock fallback");
                share_info_telemetry.pps_anchors.clear();
            }
        }

        state.startup_progress = 0.45;
        publish(state);

        const CaptureMaskSpec* capture_masks = options.capture_masks.get();
        io::CaptureRange active_range = options.range;
        if (options.start_timestamp > 0.0 && active_range.in_time <= 0.0)
            active_range.in_time = options.start_timestamp;
        active_range.normalize(container_duration_s);

        const ResolvedLidarChannels channels = cap.isRos1Bag()
                                                   ? resolveLidarRigChannels(cap, *rosbag_summary)
                                                   : resolveLidarRigChannels(cap, *mcap_summary);
        const std::optional<uint32_t> ch_imu = channels.imu;
        const std::optional<uint32_t> ch_lidar = channels.lidar;
        const std::optional<uint32_t> ch_left = channels.cameras.size() > 0 ? channels.cameras[0] : std::nullopt;
        const std::optional<uint32_t> ch_right = channels.cameras.size() > 1 ? channels.cameras[1] : std::nullopt;
        const std::optional<uint32_t> ch_rtk_nmea = channels.rtk_nmea;
        const std::optional<uint32_t> ch_rtk_time = channels.rtk_time;
        const std::optional<uint32_t> ch_sys_info = channels.system_info;
        const bool left_foxglove = channels.camera_foxglove.size() > 0 ? channels.camera_foxglove[0] : false;
        const bool right_foxglove = channels.camera_foxglove.size() > 1 ? channels.camera_foxglove[1] : false;

        if (!ch_imu || !ch_lidar)
            throw std::runtime_error("LiDAR rig capture missing required IMU or LiDAR topic");

        std::vector<rig::LensCalibration> rig_cals;
        rig_cals.reserve(cap.cameras.size());
        for (const auto& cam : cap.cameras)
            rig_cals.push_back(cam.toRigLensCalibration());

        // Use the configured per-run directory or create owned temporary storage.
        std::filesystem::path stage_dir = options.camera_image_directory.empty()
                                              ? options.work_directory
                                              : options.camera_image_directory;
        std::filesystem::path created_temp_dir;
        auto ensureStageDir = [&]() -> const std::filesystem::path& {
            if (stage_dir.empty()) {
                created_temp_dir = createPerRunTempDir();
                stage_dir = created_temp_dir;
                if (owned_temp_dir)
                    *owned_temp_dir = created_temp_dir;
            } else {
                core::native_fs::create_directories(stage_dir);
            }
            return stage_dir;
        };

        auto finalizeCancelled = [&]() {
            if (!created_temp_dir.empty()) {
                removeDirQuietly(created_temp_dir);
                if (owned_temp_dir)
                    owned_temp_dir->clear();
            }
            state.preview = {};
            state.preview_right = {};
            state.preview_ref = {};
            state.preview_ref_right = {};
            state.phase = SlamPhase::Stopped;
            state.state = "Stopped";
            state.message = "LiDAR tracking stopped";
            publish(state);
        };

        const Eigen::Matrix3d R_DW = datasetFromWorldRotation();

        // Initialize Snapshot metadata.
        state.duration = container_duration_s;
        state.lens_count = (ch_left && ch_right) ? 2u : 1u;
        state.fisheye = true;
        if (cap.isShareC1()) {
            const std::string brand = toLowerAsciiLocal(cap.model).starts_with("share")
                                          ? cap.model
                                          : ("SHARE " + cap.model);
            state.calibration_source = brand + " factory LiDAR-IMU-fisheye calibration";
        } else {
            state.calibration_source = "Tersus " + cap.model + " factory LiDAR-IMU-fisheye calibration";
        }
        state.orientation_status = "LiDAR-Inertial tightly coupled IESKF";
        if (!cap.cameras.empty()) {
            state.image_width = cap.cameras[0].width;
            state.image_height = cap.cameras[0].height;
            state.source_image_width = cap.cameras[0].width;
            state.source_image_height = cap.cameras[0].height;
            state.fx = cap.cameras[0].fx;
            state.fy = cap.cameras[0].fy;
            state.cx = cap.cameras[0].cx;
            state.cy = cap.cameras[0].cy;
            state.radial_distortion = cap.cameras[0].k;
        }
        state.gravity_alignment.available = true;
        state.gravity_alignment.source = GravitySource::Imu;
        state.gravity_alignment.rotation = glm::dmat3(1.0);
        state.gravity_leveling = true;
        state.phase = SlamPhase::Initializing;
        state.startup_progress = 0.70;
        state.state = "Initializing IMU";
        state.message = "Aligning gravity and static gyro bias from IMU";
        state.startup_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        publish(state);

        // Estimator state & bounded containers.
        NavState nav;
        bool imu_initialized = false;
        double accel_scale = 1.0;
        std::vector<Ros1ImuSample> init_imus;
        init_imus.reserve(512);
        ImuLidarSyncBuffer sync_buf(params.max_sync_queued_scans);
        uint64_t last_scan_end_ns = 0;
        bool warned_timebase_fallback = false;
        size_t total_extrapolated_imu = 0;
        size_t rejected_imu_ts_count = 0;
        size_t fallback_cam_ts_count = 0;
        size_t rejected_cam_ts_count = 0;

        VoxelSurfelMap surfel_map(params.surfel_voxel_m, params.surfel_max_pts_per_voxel,
                                  params.surfel_planarity_thresh, params.max_surfel_voxels);
        LiveDenseCloud live_dense_cloud(params.live_voxel_m, params.max_live_dense_voxels, R_DW);

        std::vector<TimedPose> continuous_poses;
        continuous_poses.reserve(60000);
        std::vector<LidarKeyframe> lidar_kfs;
        lidar_kfs.reserve(400);
        std::vector<PoseGraphEdge> pg_edges;
        pg_edges.reserve(600);
        std::vector<std::pair<size_t, size_t>> loop_pairs_found;
        std::vector<CalmImuGravitySample> calm_gravity_samples;
        calm_gravity_samples.reserve(4096);
        TersusGnssParser gnss_parser;
        TersusSystemInfoParser sys_info_parser;

        std::vector<CapturedCameraFrame> cam_frames;
        cam_frames.reserve(1400);
        std::vector<CapturedRigPair> rig_pairs;
        rig_pairs.reserve(700);
        struct CachedLowresCircle {
            int w = 0;
            int h = 0;
            std::vector<uint8_t> mask;
        };
        std::mutex circle_cache_mtx;
        std::array<CachedLowresCircle, 2> cached_circle_lowres;
        auto getCircleLowresMask = [&](const size_t lens, const int lw, const int lh) -> std::vector<uint8_t> {
            if (lens >= 2 || lens >= cap.cameras.size() || lw <= 0 || lh <= 0)
                return {};
            std::lock_guard lock(circle_cache_mtx);
            auto& entry = cached_circle_lowres[lens];
            if (entry.w == lw && entry.h == lh && entry.mask.size() == size_t(lw) * size_t(lh))
                return entry.mask;
            entry.w = lw;
            entry.h = lh;
            if (!capture_masks || capture_masks->enable_lens_circle) {
                const double frac = effectiveLensCircleFraction(lens, cap.cameras[lens], capture_masks);
                const auto c = buildFisheyeCircleMask(
                    lw, lh,
                    cap.cameras[lens].cx * double(lw) / double(std::max(1, cap.cameras[lens].width)),
                    cap.cameras[lens].cy * double(lh) / double(std::max(1, cap.cameras[lens].height)),
                    frac);
                entry.mask.assign(c.ptr<uint8_t>(), c.ptr<uint8_t>() + size_t(lw) * size_t(lh));
            } else {
                entry.mask.assign(size_t(lw) * size_t(lh), 255);
            }
            return entry.mask;
        };

        struct PendingCam {
            size_t lens = 0;
            uint64_t source_frame_index = 0;
            uint64_t log_time_ns = 0;
            Ros1CompressedImage msg;
        };
        std::deque<PendingCam> pending_cams;
        size_t pending_cam_bytes = 0;
        std::array<uint64_t, 2> source_frame_counters{0, 0};
        size_t seen_valid_pairs = 0;
        bool has_last_kept_pair = false;
        Eigen::Vector3d last_kept_p = Eigen::Vector3d::Zero();
        Eigen::Matrix3d last_kept_R = Eigen::Matrix3d::Identity();
        double last_kept_time_s = -1e9;
        size_t skipped_range_pairs = 0;

        struct LiveLensColorSnapshot {
            PreviewImageBuffer preview;
            std::vector<uint8_t> lowres_mask;
            int mask_w = 0;
            int mask_h = 0;
        };

        std::mutex live_color_mtx;
        std::array<std::shared_ptr<const LiveLensColorSnapshot>, 2> latest_live_color;
        std::array<size_t, 2> latest_live_color_cf_idx{0, 0};

        // Drop-oldest background GPU SIFT feature-match preview worker (interactive GUI only).
        // Keeps live side-by-side match thumbnails responsive while taking 0 ms on the SLAM thread.
        struct AsyncLiveMatchWorker {
            struct Job {
                size_t lens_idx = 0;
                size_t pair_idx = 0;
                uint64_t source_frame_index = 0;
                PreviewImageBuffer preview;
                bool valid = false;
            };

            const TersusMvpS1Capture& cap;
            const std::vector<rig::LensCalibration>& rig_cals;
            const CaptureMaskSpec* capture_masks = nullptr;
            std::mutex in_mtx;
            std::condition_variable in_cv;
            std::array<Job, 2> pending{};
            bool stopping = false;

            std::mutex out_mtx;
            core::Tensor preview_left;
            core::Tensor preview_right;
            core::Tensor preview_ref_left;
            core::Tensor preview_ref_right;
            bool has_left = false;
            bool has_right = false;
            bool has_ref_left = false;
            bool has_ref_right = false;
            std::atomic<bool> output_ready{false};
            std::array<size_t, 2> lens_inliers{0, 0};
            std::array<size_t, 2> lens_features{0, 0};
            size_t features = 0;
            size_t masked_rejected_delta = 0;
            size_t masked_in_mask_delta = 0;

            std::jthread worker;

            AsyncLiveMatchWorker(const TersusMvpS1Capture& cap_in,
                                 const std::vector<rig::LensCalibration>& rig_cals_in,
                                 const CaptureMaskSpec* masks_in,
                                 const bool enabled)
                : cap(cap_in), rig_cals(rig_cals_in), capture_masks(masks_in) {
                if (!enabled)
                    return;
                worker = std::jthread([this] { run(); });
            }

            ~AsyncLiveMatchWorker() { stopAndJoin(); }

            void submit(const size_t lens_idx, const size_t pair_idx, const uint64_t src_idx,
                        PreviewImageBuffer prev) {
                if (!worker.joinable() || lens_idx >= 2)
                    return;
                {
                    std::lock_guard lock(in_mtx);
                    if (stopping)
                        return;
                    pending[lens_idx] = Job{lens_idx, pair_idx, src_idx, std::move(prev), true};
                }
                in_cv.notify_one();
            }

            [[nodiscard]] bool hasPendingOutput() const noexcept {
                return output_ready.load(std::memory_order_acquire);
            }

            void applyTo(Snapshot& state) {
                std::lock_guard lock(out_mtx);
                if (has_left) {
                    state.preview = std::move(preview_left);
                    ++state.preview_revision_left;
                    has_left = false;
                }
                if (has_ref_left) {
                    state.preview_ref = std::move(preview_ref_left);
                    ++state.preview_ref_revision_left;
                    has_ref_left = false;
                }
                if (has_right) {
                    state.preview_right = std::move(preview_right);
                    ++state.preview_revision_right;
                    has_right = false;
                }
                if (has_ref_right) {
                    state.preview_ref_right = std::move(preview_ref_right);
                    ++state.preview_ref_revision_right;
                    has_ref_right = false;
                }
                output_ready.store(false, std::memory_order_release);
                if (state.lens_inliers.size() < 2)
                    state.lens_inliers.assign(2, 0);
                if (state.lens_features.size() < 2)
                    state.lens_features.assign(2, 0);
                state.lens_inliers[0] = lens_inliers[0];
                state.lens_inliers[1] = lens_inliers[1];
                state.lens_features[0] = lens_features[0];
                state.lens_features[1] = lens_features[1];
                if (features > 0)
                    state.features = features;
                state.masked_keypoints_rejected += masked_rejected_delta;
                state.masked_keypoints_in_mask += masked_in_mask_delta;
                masked_rejected_delta = 0;
                masked_in_mask_delta = 0;
            }

            void stopAndJoin() {
                if (!worker.joinable())
                    return;
                {
                    std::lock_guard lock(in_mtx);
                    stopping = true;
                }
                in_cv.notify_all();
                worker.join();
            }

        private:
            void run() {
                std::array<LiveLensMatchRef, 2> refs;
                std::unique_ptr<TensorSift> sift;
                bool sift_disabled = false;
                size_t next_slot = 0;
                while (true) {
                    Job job;
                    {
                        std::unique_lock lock(in_mtx);
                        in_cv.wait(lock, [&] { return stopping || pending[0].valid || pending[1].valid; });
                        if (stopping)
                            break;
                        // Round-robin across lenses so high-rate frames on lens 0 never starve lens 1.
                        const size_t slot = pending[next_slot].valid ? next_slot : (1u - next_slot);
                        next_slot = 1u - slot;
                        job = std::move(pending[slot]);
                        pending[slot].valid = false;
                    }
                    if (!job.valid || job.lens_idx >= cap.cameras.size() || job.lens_idx >= rig_cals.size())
                        continue;
                    Snapshot scratch;
                    scratch.image_width = cap.cameras[job.lens_idx].width;
                    scratch.image_height = cap.cameras[job.lens_idx].height;
                    updateLiveFeatureMatchPreview(
                        job.lens_idx, job.pair_idx, job.source_frame_index, job.preview,
                        cap.cameras[job.lens_idx], rig_cals[job.lens_idx],
                        capture_masks, sift, sift_disabled, refs, scratch);
                    std::lock_guard lock(out_mtx);
                    bool updated = false;
                    if (job.lens_idx == 0) {
                        if (scratch.preview.is_valid()) {
                            preview_left = std::move(scratch.preview);
                            has_left = true;
                            updated = true;
                        }
                        if (scratch.preview_ref.is_valid()) {
                            preview_ref_left = std::move(scratch.preview_ref);
                            has_ref_left = true;
                            updated = true;
                        }
                    } else if (job.lens_idx == 1) {
                        if (scratch.preview_right.is_valid()) {
                            preview_right = std::move(scratch.preview_right);
                            has_right = true;
                            updated = true;
                        }
                        if (scratch.preview_ref_right.is_valid()) {
                            preview_ref_right = std::move(scratch.preview_ref_right);
                            has_ref_right = true;
                            updated = true;
                        }
                    }
                    if (updated)
                        output_ready.store(true, std::memory_order_release);
                    if (job.lens_idx < 2) {
                        if (job.lens_idx < scratch.lens_inliers.size())
                            lens_inliers[job.lens_idx] = scratch.lens_inliers[job.lens_idx];
                        if (job.lens_idx < scratch.lens_features.size())
                            lens_features[job.lens_idx] = scratch.lens_features[job.lens_idx];
                    }
                    if (scratch.features > 0)
                        features = scratch.features;
                    masked_rejected_delta += scratch.masked_keypoints_rejected;
                    masked_in_mask_delta += scratch.masked_keypoints_in_mask;
                }
                sift.reset();
            }
        };

        AsyncLiveMatchWorker live_match_worker(cap, rig_cals, capture_masks, options.realtime);

        // Bounded background worker pool for staging kept camera JPEGs to disk and decoding
        // 364px previews directly from RAM (overlaps disk writes & libjpeg DCT with LiDAR IESKF).
        struct AsyncCameraStagePool {
            struct Job {
                size_t cf_idx = 0;
                size_t pair_idx = 0;
                size_t lens_idx = 0;
                uint64_t source_frame_index = 0;
                std::filesystem::path jpg_path;
                std::vector<uint8_t> jpeg_bytes;
                Eigen::Matrix3d R_WC = Eigen::Matrix3d::Identity();
                Eigen::Vector3d C_W = Eigen::Vector3d::Zero();
            };

            size_t max_queued = 24;
            int preview_max_dim = 364;
            std::function<std::vector<uint8_t>(size_t, int, int)> get_circle_mask;
            const CaptureMaskSpec* capture_masks = nullptr;
            std::mutex& live_color_mtx_ref;
            std::array<std::shared_ptr<const LiveLensColorSnapshot>, 2>& latest_live_color_ref;
            std::array<size_t, 2>& latest_live_color_cf_idx_ref;
            AsyncLiveMatchWorker& match_worker;

            std::mutex q_mtx;
            std::condition_variable q_cv;
            std::deque<Job> queue;
            bool draining = false;
            bool cancelled = false;
            std::exception_ptr first_error;

            std::mutex res_mtx;
            std::vector<std::pair<size_t, PreviewImageBuffer>> decoded_previews;

            std::vector<std::jthread> workers;

            AsyncCameraStagePool(
                const int max_dim,
                std::function<std::vector<uint8_t>(size_t, int, int)> get_circle_fn,
                const CaptureMaskSpec* masks_in,
                std::mutex& color_mtx_in,
                std::array<std::shared_ptr<const LiveLensColorSnapshot>, 2>& live_color_in,
                std::array<size_t, 2>& live_cf_idx_in,
                AsyncLiveMatchWorker& match_worker_in)
                : preview_max_dim(max_dim),
                  get_circle_mask(std::move(get_circle_fn)),
                  capture_masks(masks_in),
                  live_color_mtx_ref(color_mtx_in),
                  latest_live_color_ref(live_color_in),
                  latest_live_color_cf_idx_ref(live_cf_idx_in),
                  match_worker(match_worker_in) {
                const unsigned hw = std::thread::hardware_concurrency();
                const size_t n_workers = std::clamp<size_t>(hw >= 8 ? 3 : 2, 1, 3);
                workers.reserve(n_workers);
                for (size_t i = 0; i < n_workers; ++i)
                    workers.emplace_back([this] { runWorker(); });
            }

            ~AsyncCameraStagePool() { finish(true); }

            void submit(Job job) {
                std::unique_lock lock(q_mtx);
                q_cv.wait(lock, [&] { return queue.size() < max_queued || cancelled || draining; });
                if (first_error)
                    std::rethrow_exception(first_error);
                if (cancelled || draining)
                    return;
                queue.push_back(std::move(job));
                lock.unlock();
                q_cv.notify_one();
            }

            void finish(const bool cancel_pending) {
                if (workers.empty())
                    return;
                {
                    std::lock_guard lock(q_mtx);
                    if (cancel_pending) {
                        cancelled = true;
                        queue.clear();
                    } else {
                        draining = true;
                    }
                }
                q_cv.notify_all();
                for (auto& w : workers) {
                    if (w.joinable())
                        w.join();
                }
                workers.clear();
            }

            void rethrowIfFailed() const {
                if (first_error)
                    std::rethrow_exception(first_error);
            }

        private:
            void runWorker() {
                while (true) {
                    Job job;
                    {
                        std::unique_lock lock(q_mtx);
                        q_cv.wait(lock, [&] { return !queue.empty() || draining || cancelled; });
                        if (cancelled)
                            break;
                        if (queue.empty()) {
                            if (draining)
                                break;
                            continue;
                        }
                        job = std::move(queue.front());
                        queue.pop_front();
                    }
                    q_cv.notify_one();

                    try {
                        // Decode RAM preview and submit live match overlay BEFORE staging full JPEG to disk
                        // so filesystem latency never stalls the live video tiles.
                        PreviewImageBuffer decoded;
                        decoded.R_WC = job.R_WC;
                        decoded.C_W = job.C_W;
                        if (!job.jpeg_bytes.empty()) {
                            auto [rgb_ptr, pw, ph, pc] = core::load_image_dct_preview_from_memory(
                                job.jpeg_bytes.data(), job.jpeg_bytes.size(), preview_max_dim);
                            if (rgb_ptr && pw > 0 && ph > 0 && pc >= 3) {
                                decoded.width = pw;
                                decoded.height = ph;
                                decoded.rgb.resize(size_t(pw) * size_t(ph) * 3);
                                if (pc == 3) {
                                    std::memcpy(decoded.rgb.data(), rgb_ptr, decoded.rgb.size());
                                } else {
                                    for (size_t i = 0, n = size_t(pw) * size_t(ph); i < n; ++i) {
                                        decoded.rgb[3 * i + 0] = rgb_ptr[pc * i + 0];
                                        decoded.rgb[3 * i + 1] = rgb_ptr[pc * i + 1];
                                        decoded.rgb[3 * i + 2] = rgb_ptr[pc * i + 2];
                                    }
                                }
                                if (pw >= 3 && ph >= 3)
                                    decoded.sharpness = computeOpticalSharpness(decoded.rgb.data(), pw, ph);
                            }
                            if (rgb_ptr)
                                core::free_image(rgb_ptr);
                        }

                        // Publish decoded preview for live colorization & drop-oldest SIFT preview.
                        if (decoded.width > 0 && decoded.height > 0 && job.lens_idx < 2) {
                            auto snap = std::make_shared<LiveLensColorSnapshot>();
                            snap->preview = decoded;
                            const int lw = decoded.width;
                            const int lh = decoded.height;
                            const auto base_circle = get_circle_mask(job.lens_idx, lw, lh);
                            if (capture_masks) {
                                snap->lowres_mask = capture_masks->composeLowresValidMask(
                                    job.lens_idx, job.source_frame_index, lw, lh, base_circle);
                            } else {
                                snap->lowres_mask = base_circle;
                            }
                            snap->mask_w = lw;
                            snap->mask_h = lh;
                            bool newer = false;
                            {
                                std::lock_guard lock(live_color_mtx_ref);
                                if (!latest_live_color_ref[job.lens_idx] ||
                                    job.cf_idx >= latest_live_color_cf_idx_ref[job.lens_idx]) {
                                    latest_live_color_ref[job.lens_idx] = snap;
                                    latest_live_color_cf_idx_ref[job.lens_idx] = job.cf_idx;
                                    newer = true;
                                }
                            }
                            if (newer)
                                match_worker.submit(job.lens_idx, job.pair_idx, job.source_frame_index, decoded);
                        }

                        {
                            std::ofstream out(lfs::core::native_fs::native_path(job.jpg_path), std::ios::binary);
                            if (!out) {
                                throw std::runtime_error(
                                    "Cannot create staged camera image: " + core::path_to_utf8(job.jpg_path));
                            }
                            out.write(reinterpret_cast<const char*>(job.jpeg_bytes.data()),
                                      static_cast<std::streamsize>(job.jpeg_bytes.size()));
                            if (!out) {
                                throw std::runtime_error(
                                    "Failed writing staged camera image: " + core::path_to_utf8(job.jpg_path));
                            }
                        }

                        {
                            std::lock_guard lock(res_mtx);
                            decoded_previews.emplace_back(job.cf_idx, std::move(decoded));
                        }
                    } catch (...) {
                        // LFS-CENSUS-OK(empty-catch): forward camera staging exception to caller via std::exception_ptr
                        std::lock_guard lock(q_mtx);
                        if (!first_error)
                            first_error = std::current_exception();
                        cancelled = true;
                        queue.clear();
                        q_cv.notify_all();
                        break;
                    }
                }
            }
        };

        AsyncCameraStagePool camera_stage_pool(
            params.preview_max_dim, getCircleLowresMask, capture_masks,
            live_color_mtx, latest_live_color, latest_live_color_cf_idx, live_match_worker);

        auto enqueueStageAndDecode = [&](const size_t pair_idx,
                                         const size_t lens_idx, const uint64_t source_frame_idx,
                                         const Eigen::Matrix3d& R_wc, const Eigen::Vector3d& C_w,
                                         Ros1CompressedImage&& msg) -> size_t {
            const auto jpg_path = ensureStageDir() / std::format("rig_{:012}_lens{}.jpg", pair_idx, lens_idx + 1);
            CapturedCameraFrame cf;
            cf.pair_index = pair_idx;
            cf.source_frame_index = source_frame_idx;
            cf.lens_index = lens_idx;
            cf.timestamp_ns = msg.timestamp_ns;
            cf.staged_jpg_path = jpg_path;
            cf.preview.R_WC = R_wc;
            cf.preview.C_W = C_w;

            const size_t idx = cam_frames.size();
            cam_frames.push_back(std::move(cf));

            AsyncCameraStagePool::Job job;
            job.cf_idx = idx;
            job.pair_idx = pair_idx;
            job.lens_idx = lens_idx;
            job.source_frame_index = source_frame_idx;
            job.jpg_path = jpg_path;
            job.jpeg_bytes = std::move(msg.data);
            job.R_WC = R_wc;
            job.C_W = C_w;
            camera_stage_pool.submit(std::move(job));
            return idx;
        };

        auto flushPendingCameras = [&](const uint64_t up_to_ns, const bool force_all = false) {
            if (pending_cams.size() > 1) {
                std::sort(pending_cams.begin(), pending_cams.end(), [](const PendingCam& a, const PendingCam& b) {
                    return a.msg.timestamp_ns < b.msg.timestamp_ns;
                });
            }
            while (!pending_cams.empty()) {
                if (!force_all && pending_cams.front().msg.timestamp_ns + params.camera_pair_lookahead_ns > up_to_ns)
                    break;
                auto first = std::move(pending_cams.front());
                pending_cam_bytes -= std::min(pending_cam_bytes, first.msg.data.size());
                pending_cams.pop_front();

                std::optional<PendingCam> partner;
                for (auto it = pending_cams.begin(); it != pending_cams.end(); ++it) {
                    if (it->lens != first.lens) {
                        const uint64_t dt = first.msg.timestamp_ns > it->msg.timestamp_ns
                                                ? (first.msg.timestamp_ns - it->msg.timestamp_ns)
                                                : (it->msg.timestamp_ns - first.msg.timestamp_ns);
                        if (dt < params.camera_pair_max_skew_ns) {
                            pending_cam_bytes -= std::min(pending_cam_bytes, it->msg.data.size());
                            partner = std::move(*it);
                            pending_cams.erase(it);
                            break;
                        }
                    }
                }

                const size_t pidx = rig_pairs.size();
                CapturedRigPair rp;
                rp.pair_index = pidx;
                uint64_t pair_log_ns = first.log_time_ns;
                if (partner) {
                    rp.timestamp_ns = (first.msg.timestamp_ns / 2) + (partner->msg.timestamp_ns / 2);
                    pair_log_ns = (first.log_time_ns / 2) + (partner->log_time_ns / 2);
                    state.pair_skew_ns = int64_t(first.msg.timestamp_ns) - int64_t(partner->msg.timestamp_ns);
                } else {
                    rp.timestamp_ns = first.msg.timestamp_ns;
                }
                if (!interpolatePose(continuous_poses, rp.timestamp_ns, rp.R_WI_lidar, rp.p_WI_lidar,
                                     params.pose_interp_tolerance_ns)) {
                    continue;
                }
                rp.R_WI = rp.R_WI_lidar;
                rp.p_WI = rp.p_WI_lidar;

                // Enforce shared CaptureRange on camera pairs while LiDAR+IMU track continuously.
                const double pair_rel_t = rig_clock.logSeconds(pair_log_ns);
                if (!active_range.isTimeKept(pair_rel_t, 0.05)) {
                    ++skipped_range_pairs;
                    continue;
                }
                const size_t cur_valid_idx = seen_valid_pairs++;
                bool keep_by_density = true;
                if (active_range.density == io::CaptureDensityMode::EveryNth) {
                    keep_by_density = (cur_valid_idx % static_cast<size_t>(std::max(1, active_range.every_n))) == 0;
                } else if (active_range.density == io::CaptureDensityMode::ByDistance && has_last_kept_pair) {
                    const double dist = (rp.p_WI_lidar - last_kept_p).norm();
                    const double rot_deg = engine::logSO3(last_kept_R.transpose() * rp.R_WI_lidar).norm() *
                                           (180.0 / 3.14159265358979323846);
                    keep_by_density = (dist >= active_range.min_distance_m) || (rot_deg >= active_range.min_angle_deg);
                } else if (active_range.density == io::CaptureDensityMode::Fps && has_last_kept_pair) {
                    const double min_dt = 1.0 / std::max(1e-3, active_range.target_fps);
                    keep_by_density = (pair_rel_t - last_kept_time_s) >= (min_dt - 0.02);
                }
                if (!keep_by_density) {
                    ++skipped_range_pairs;
                    continue;
                }
                has_last_kept_pair = true;
                last_kept_p = rp.p_WI_lidar;
                last_kept_R = rp.R_WI_lidar;
                last_kept_time_s = pair_rel_t;

                auto attach = [&](PendingCam& pc_item) {
                    Eigen::Matrix3d R_wi = rp.R_WI_lidar;
                    Eigen::Vector3d p_wi = rp.p_WI_lidar;
                    if (pc_item.msg.timestamp_ns != rp.timestamp_ns &&
                        interpolatePose(continuous_poses, pc_item.msg.timestamp_ns, R_wi, p_wi,
                                        params.pose_interp_tolerance_ns)) {
                        rp.frame_dR[pc_item.lens] = engine::orthonormalizeSO3(rp.R_WI_lidar.transpose() * R_wi);
                        rp.frame_dp[pc_item.lens] = rp.R_WI_lidar.transpose() * (p_wi - rp.p_WI_lidar);
                    }
                    const auto& cam = cap.cameras[pc_item.lens];
                    const Eigen::Matrix3d R_wc = R_wi * cam.R_cam_imu.transpose();
                    const Eigen::Vector3d C_w = p_wi - R_wc * cam.t_cam_imu;
                    const size_t cf_idx = enqueueStageAndDecode(
                        pidx, pc_item.lens, pc_item.source_frame_index,
                        R_wc, C_w, std::move(pc_item.msg));
                    rp.cam_frame_idx[pc_item.lens] = cf_idx;
                };
                attach(first);
                if (partner)
                    attach(*partner);

                rig_pairs.push_back(std::move(rp));
            }
        };

        size_t published_rig_pairs = 0;
        auto publishLiveCamerasAndTrajectory = [&](const Eigen::Matrix3d& R_wi_now, const Eigen::Vector3d& p_wi_now,
                                                   const double rel_time_s) {
            const Eigen::Matrix3d R_c0_imu =
                !cap.cameras.empty() ? cap.cameras[0].R_cam_imu : Eigen::Matrix3d::Identity();
            const Eigen::Vector3d t_c0_imu = !cap.cameras.empty() ? cap.cameras[0].t_cam_imu : Eigen::Vector3d::Zero();
            const Eigen::Matrix3d R_d_now = R_DW * R_wi_now * R_c0_imu.transpose();
            const Eigen::Vector3d C_d_now = R_DW * (p_wi_now - (R_wi_now * R_c0_imu.transpose()) * t_c0_imu);

            CameraSample traj_pt;
            traj_pt.id = static_cast<uint32_t>(state.trajectory.size());
            traj_pt.timestamp = rel_time_s;
            traj_pt.rotation = toGlmMat3(R_d_now);
            traj_pt.center = toGlmVec3(C_d_now);
            state.trajectory.push_back(traj_pt);

            while (!state.cameras.empty() &&
                   (state.cameras.back().id == UINT32_MAX || state.cameras.back().id == UINT32_MAX - 1)) {
                state.cameras.pop_back();
            }

            if (published_rig_pairs < rig_pairs.size()) {
                state.cameras.reserve(cam_frames.size() + 2);
                for (size_t ri = published_rig_pairs; ri < rig_pairs.size(); ++ri) {
                    const auto& rp = rig_pairs[ri];
                    for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                        if (!rp.cam_frame_idx[l])
                            continue;
                        const auto& cf = cam_frames[*rp.cam_frame_idx[l]];
                        const auto& cam = cap.cameras[l];
                        Eigen::Matrix3d R_wc;
                        Eigen::Vector3d C_w;
                        computeLensPoseWorld(rp, l, cam, R_wc, C_w);
                        CameraSample s;
                        s.id = static_cast<uint32_t>(state.cameras.size());
                        s.pair_index = rp.pair_index;
                        s.source_frame_index = cf.source_frame_index;
                        s.lens_index = static_cast<unsigned>(l);
                        s.timestamp = rig_clock.sensorSeconds(cf.timestamp_ns);
                        s.rotation = toGlmMat3(R_DW * R_wc);
                        s.center = toGlmVec3(R_DW * C_w);
                        s.is_slam_keyframe = true;
                        s.sharpness = cf.preview.sharpness;
                        s.source_image_path = cf.staged_jpg_path;
                        s.image_path = cf.staged_jpg_path;
                        s.image_width = cam.width;
                        s.image_height = cam.height;
                        s.fx = cam.fx;
                        s.fy = cam.fy;
                        s.cx = cam.cx;
                        s.cy = cam.cy;
                        s.theta_max_rad = cam.theta_max;
                        s.colmap_model_id = 5; // OPENCV_FISHEYE
                        s.colmap_width = cam.width;
                        s.colmap_height = cam.height;
                        s.colmap_params = {cam.fx, cam.fy, cam.cx, cam.cy, cam.k[0], cam.k[1], cam.k[2], cam.k[3]};
                        state.cameras.push_back(std::move(s));
                    }
                }
                published_rig_pairs = rig_pairs.size();
            }

            // Append live frustums with UINT32_MAX / UINT32_MAX-1 for Chase Cam and live overlays.
            for (size_t l = 0; l < cap.cameras.size() && l < 2; ++l) {
                const auto& cam = cap.cameras[l];
                const Eigen::Matrix3d R_wc = R_wi_now * cam.R_cam_imu.transpose();
                const Eigen::Vector3d C_w = p_wi_now - R_wc * cam.t_cam_imu;
                CameraSample live_s;
                live_s.id = (l == 0) ? UINT32_MAX : (UINT32_MAX - 1);
                live_s.pair_index = rig_pairs.size();
                live_s.lens_index = static_cast<unsigned>(l);
                live_s.timestamp = rel_time_s;
                live_s.rotation = toGlmMat3(R_DW * R_wc);
                live_s.center = toGlmVec3(R_DW * C_w);
                live_s.is_slam_keyframe = false;
                live_s.image_width = cam.width;
                live_s.image_height = cam.height;
                live_s.fx = cam.fx;
                live_s.fy = cam.fy;
                live_s.cx = cam.cx;
                live_s.cy = cam.cy;
                live_s.theta_max_rad = cam.theta_max;
                live_s.colmap_model_id = 5; // OPENCV_FISHEYE
                live_s.colmap_width = cam.width;
                live_s.colmap_height = cam.height;
                live_s.colmap_params = {cam.fx, cam.fy, cam.cx, cam.cy, cam.k[0], cam.k[1], cam.k[2], cam.k[3]};
                state.cameras.push_back(live_s);
            }
        };

        size_t scans_processed = 0;
        size_t seeded_map_scans = 0;
        bool map_bootstrap_done = false;
        size_t degenerate_scans = 0;
        size_t innovation_rejected_scans = 0;
        double total_scan_ms = 0.0;
        double max_scan_ms = 0.0;
        auto last_publish_wall = Clock::now();
        Eigen::Matrix3d last_kf_R = Eigen::Matrix3d::Identity();
        Eigen::Vector3d last_kf_p = Eigen::Vector3d::Zero();
        size_t last_loop_kf_idx = 0;
        bool pending_kf_degen = false;
        double pending_span_rmse_sum = 0.0;
        size_t pending_span_rmse_cnt = 0;
        double pending_span_min_inlier_ratio = 1.0;
        KeyframeDenseAccumulator active_kf_acc(
            params.keyframe_dense_voxel_m, params.far_cloud_voxel_m,
            params.max_active_kf_voxels, params.max_keyframe_dense_pts,
            params.far_preserve_range_m);
        StationarySubmapBuilder stationary_builder;
        KeyframePoseClone kf_clone;

        auto processReadyScan = [&](const LivoxLidarScan& scan) {
            if (scan.points.empty())
                return;
            if (scan.timebase_fell_back_to_header && !warned_timebase_fallback) {
                LOG_WARN("LiDAR scan timebase differed from header stamp; using header stamp for synchronization");
                warned_timebase_fallback = true;
            }
            const uint64_t scan_end_ns = ImuLidarSyncBuffer::scanEndNs(scan);

            if (!imu_initialized) {
                const bool force_fallback = init_imus.size() >= params.imu_init_max_samples;
                const auto init = initImuFromStatic(init_imus, params, nav, force_fallback);
                if (!init.initialized)
                    return;
                accel_scale = init.accel_scale;
                imu_initialized = true;
                last_scan_end_ns = scan_end_ns;
                if (rig_clock.first_log_ns == 0)
                    rig_clock.first_log_ns = scan.timebase_ns;
                if (rig_clock.first_sensor_ns == 0)
                    rig_clock.first_sensor_ns = scan.timebase_ns;
                continuous_poses.push_back({last_scan_end_ns, nav.R, nav.p});
                LOG_INFO("LiDAR-IMU initialized: accel_scale={:.5f} ({}), |acc_raw|={:.4f}, gyro_std={:.4f}, static={}",
                         accel_scale, accel_scale > 2.0 ? "g->m/s^2" : "m/s^2",
                         init.raw_accel_norm, init.gyro_std, init.static_verified);
                for (const auto& s : init_imus) {
                    if (s.timestamp_ns > last_scan_end_ns)
                        sync_buf.pushImu(s);
                }
                init_imus.clear();
                init_imus.shrink_to_fit();
            }

            const auto scan_wall_start = Clock::now();
            auto upd = propagateDeskewAndUpdateIeskf(
                scan, sync_buf.imuQueue(), last_scan_end_ns, accel_scale,
                cap.R_imu_lidar, cap.t_imu_lidar, params, surfel_map, nav, &kf_clone);
            if (!upd.accepted)
                return;
            total_extrapolated_imu += upd.extrapolated_imu_steps;
            if (upd.degenerate_translation) {
                ++degenerate_scans;
                pending_kf_degen = true;
            }
            if (upd.innovation_rejected) {
                ++innovation_rejected_scans;
                pending_kf_degen = true;
            }
            if (map_bootstrap_done && upd.inliers < 30) {
                pending_kf_degen = true;
            }
            if (upd.inliers >= 30 && !upd.scan_reg.empty()) {
                pending_span_rmse_sum += upd.rmse_m;
                ++pending_span_rmse_cnt;
                pending_span_min_inlier_ratio = std::min(
                    pending_span_min_inlier_ratio, double(upd.inliers) / double(upd.scan_reg.size()));
            }

            for (size_t i = 1; i < upd.scan_imu_poses.size(); ++i)
                continuous_poses.push_back(upd.scan_imu_poses[i]);
            if (upd.imu_calm_gravity && upd.calm_accel_count >= 5) {
                const Eigen::Vector3d a_up = upd.calm_accel_body_sum.normalized();
                if (a_up.allFinite())
                    calm_gravity_samples.push_back({scan_end_ns, a_up});
            }

            if (!map_bootstrap_done && seeded_map_scans >= 5 && surfel_map.voxelCount() > 50)
                map_bootstrap_done = true;
            const bool map_bootstrapping = !map_bootstrap_done;
            const bool scan_reliable_for_map =
                map_bootstrapping || (!upd.innovation_rejected && upd.inliers >= 30);

            if (scan_reliable_for_map) {
                const double surfel_max_r2 = params.surfel_max_range_m * params.surfel_max_range_m;
                // On a moving start (first scan not kinematically static), 0.25 m registration voxels
                // yield <= 2.6 pts per 0.40 m planar surfel (< 5 needed), forcing scan 1 to run blind
                // and smearing perpendicular walls across consecutive scans. Seed scan 0 at
                // 0.375 * surfel_voxel_m (~0.15 m) ONLY when starting in motion so single-scan planes
                // form immediately while static starts retain multi-sweep averaging.
                DownsampledCloud seed_ds;
                const bool use_fine_seed = (seeded_map_scans == 0 && nav.static_imu_streak == 0 &&
                                            !upd.deskewed_imu.empty());
                if (use_fine_seed) {
                    const double seed_leaf = std::min(params.reg_voxel_m, 0.375 * params.surfel_voxel_m);
                    seed_ds = voxelDownsampleWithReflectivity(
                        upd.deskewed_imu, upd.deskewed_reflectivity, seed_leaf);
                }
                const auto& insert_pts = (use_fine_seed && !seed_ds.points.empty()) ? seed_ds.points : upd.scan_reg;
                const auto& insert_refl =
                    (use_fine_seed && !seed_ds.points.empty()) ? seed_ds.reflectivity : upd.scan_reg_reflectivity;
                const bool has_reg_refl = (insert_refl.size() == insert_pts.size());
                std::vector<Eigen::Vector3d> world_reg;
                std::vector<uint8_t> world_refl;
                world_reg.reserve(insert_pts.size());
                if (has_reg_refl)
                    world_refl.reserve(insert_pts.size());
                for (size_t i = 0; i < insert_pts.size(); ++i) {
                    const auto& pb = insert_pts[i];
                    if (pb.squaredNorm() <= surfel_max_r2) {
                        world_reg.push_back(nav.R * pb + nav.p);
                        if (has_reg_refl)
                            world_refl.push_back(insert_refl[i]);
                    }
                }
                if (!world_reg.empty())
                    ++seeded_map_scans;
                surfel_map.insert(world_reg, has_reg_refl ? &world_refl : nullptr);
                surfel_map.finalizePlanes();
                surfel_map.evictIfNeeded(nav.p);
            }

            flushPendingCameras(scan_end_ns, false);

            // Accumulate into adaptive noise-filtered live dense display cloud.
            if (scan_reliable_for_map) {
                const auto dense_sample = voxelDownsample(upd.deskewed_imu, live_dense_cloud.voxelSize());
                std::vector<Eigen::Vector3d> dense_world;
                dense_world.reserve(dense_sample.size());
                for (const auto& pb : dense_sample)
                    dense_world.push_back(nav.R * pb + nav.p);
                std::array<std::shared_ptr<const LiveLensColorSnapshot>, 2> color_snaps;
                {
                    std::lock_guard lock(live_color_mtx);
                    color_snaps = latest_live_color;
                }
                const bool has_cam_preview =
                    (!cap.cameras.empty() && color_snaps[0] && !color_snaps[0]->preview.rgb.empty()) ||
                    (cap.cameras.size() > 1 && color_snaps[1] && !color_snaps[1]->preview.rgb.empty());
                live_dense_cloud.insertScan(
                    dense_world, nav.p,
                    [&](const Eigen::Vector3d& pw, Eigen::Vector3f& col_sum, float& col_weight, float& best_fp) {
                        for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                            const auto& snap = color_snaps[l];
                            if (!snap || snap->preview.rgb.empty())
                                continue;
                            Eigen::Vector3f rgb;
                            float w = 0.0f;
                            float fp = 1e9f;
                            const uint8_t* lm = snap->lowres_mask.empty() ? nullptr : snap->lowres_mask.data();
                            const double eff_frac = (!capture_masks || capture_masks->enable_lens_circle)
                                                        ? effectiveLensCircleFraction(l, cap.cameras[l], capture_masks)
                                                        : 0.0;
                            if (sampleColorFromImage(snap->preview, cap.cameras[l], pw,
                                                     lm, snap->mask_w, snap->mask_h, rgb, w, &fp, eff_frac)) {
                                fuseVoxelColorSample(col_sum, col_weight, best_fp, rgb, w, fp);
                            }
                        }
                    },
                    has_cam_preview);
            }

            // Keyframe creation & online loop closure.
            const double moved = lidar_kfs.empty() ? 10.0 : (nav.p - last_kf_p).norm();
            const double turned = lidar_kfs.empty() ? 10.0 : engine::logSO3(last_kf_R.transpose() * nav.R).norm();
            if (lidar_kfs.empty() || moved >= params.keyframe_dist_m || turned >= params.keyframe_rot_rad) {
                if (!lidar_kfs.empty())
                    active_kf_acc.flushTo(lidar_kfs.back(), &surfel_map);

                LidarKeyframe kf;
                kf.id = lidar_kfs.size();
                kf.t_ns = scan_end_ns;
                kf.end_t_ns = scan_end_ns;
                kf.R_WI = nav.R;
                kf.p_WI = nav.p;
                kf.has_degenerate_scan = pending_kf_degen;
                kf.span_mean_rmse_m =
                    pending_span_rmse_cnt > 0 ? (pending_span_rmse_sum / double(pending_span_rmse_cnt)) : 0.0;
                kf.span_min_inlier_ratio = pending_span_rmse_cnt > 0 ? pending_span_min_inlier_ratio : 1.0;
                pending_kf_degen = false;
                pending_span_rmse_sum = 0.0;
                pending_span_rmse_cnt = 0;
                pending_span_min_inlier_ratio = 1.0;
                kf.gravity_body_down.setZero();
                kf.gravity_body_down_sum.setZero();
                kf.gravity_obs_count = 0;
                kf.has_gravity_obs = false;
                if (upd.imu_calm_gravity && upd.calm_accel_count >= 5 && upd.calm_accel_body_sum.norm() > 1e-3) {
                    accumulateKeyframeGravity(kf, nav.R, upd.calm_accel_body_sum);
                }
                {
                    auto icp_ds = voxelDownsampleWithReflectivity(
                        upd.deskewed_imu, upd.deskewed_reflectivity, params.keyframe_icp_voxel_m);
                    kf.scan_imu_icp = std::move(icp_ds.points);
                    kf.scan_imu_icp_refl = std::move(icp_ds.reflectivity);
                }

                if (!lidar_kfs.empty()) {
                    kf.has_rel_cov = computeRelativePoseCovariance(kf_clone, nav, kf.rel_cov_6x6);
                    pg_edges.push_back(makeOdometryEdge(lidar_kfs.back(), kf));
                }

                const size_t cur_id = kf.id;
                lidar_kfs.push_back(std::move(kf));
                last_kf_R = nav.R;
                last_kf_p = nav.p;
                kf_clone.resetFrom(nav);
                active_kf_acc.reset(nav.R, nav.p);

                if (cur_id >= 25 && (cur_id - last_loop_kf_idx) >= 3) {
                    IcpResult icp;
                    bool had_cand = false;
                    if (auto edge = tryLoopClosure(lidar_kfs, cur_id, 25, 10.0, &icp, &had_cand,
                                                   5.0, 3.5, &loop_pairs_found)) {
                        pg_edges.push_back(*edge);
                        loop_pairs_found.emplace_back(edge->from, edge->to);
                        const double t_from = rig_clock.sensorSeconds(lidar_kfs[edge->from].t_ns);
                        const double t_to = rig_clock.sensorSeconds(lidar_kfs[edge->to].t_ns);
                        state.loop_arcs.emplace_back(std::min(t_from, t_to), std::max(t_from, t_to));
                        ++state.loop_closures;
                        last_loop_kf_idx = cur_id;
                        LOG_INFO("LiDAR loop closure: kf {} <-> kf {} (inliers={}, ratio={:.2f}, med={:.4f} m)",
                                 edge->from, edge->to, icp.inliers, icp.inlier_ratio, icp.median_res);
                    }
                    if (had_cand) {
                        ++state.loop_checks;
                        ++state.loop_candidates;
                    }
                }
            }

            // Accumulate every deskewed 10 Hz scan into the active keyframe's local IMU frame so
            // intermediate scans preserve sparse 12-65 m background returns while rigidly warping
            // with kf.R_WI / kf.p_WI after loop closure + 6-DOF pose graph optimization.
            if (scan_reliable_for_map && !lidar_kfs.empty()) {
                active_kf_acc.accumulate(
                    upd.deskewed_imu, nav.R, nav.p, scan_end_ns,
                    upd.deskewed_reflectivity.size() == upd.deskewed_imu.size() ? &upd.deskewed_reflectivity : nullptr);
            }
            if (upd.imu_calm_gravity && upd.calm_accel_count >= 5 && !lidar_kfs.empty() &&
                lidar_kfs.back().t_ns != scan_end_ns) {
                accumulateKeyframeGravity(lidar_kfs.back(), nav.R, upd.calm_accel_body_sum);
            }
            if (scan_reliable_for_map && !lidar_kfs.empty()) {
                stationary_builder.feedScan(
                    scan_end_ns, upd.deskewed_imu, nav.R, nav.p, nav.static_imu_streak,
                    upd.imu_calm_gravity ? upd.calm_accel_count : 0u, upd.calm_accel_body_sum, lidar_kfs.back());
            }

            ++scans_processed;
            const double scan_ms = std::chrono::duration<double, std::milli>(Clock::now() - scan_wall_start).count();
            total_scan_ms += scan_ms;
            if (scan_ms > max_scan_ms)
                max_scan_ms = scan_ms;
            const double rel_t = rig_clock.sensorSeconds(scan_end_ns);

            state.phase = SlamPhase::Tracking;
            state.startup_progress = 1.0;
            state.state = "Tracking";
            state.message = "LiDAR-Inertial SLAM active";
            state.frames = scans_processed;
            state.tracked_frames = scans_processed;
            state.keyframes = lidar_kfs.size();
            state.inliers = upd.inliers;
            state.map_points = std::max(live_dense_cloud.emittedCount(), surfel_map.voxelCount());
            state.timestamp = rel_t;
            state.processing_ms = scan_ms;
            state.lidar_rmse_m = upd.rmse_m;
            state.rmse = upd.rmse_m;
            state.depth_views = scans_processed;

            const auto now = Clock::now();
            const double since_pub = std::chrono::duration<double>(now - last_publish_wall).count();
            const bool preview_ready = live_match_worker.hasPendingOutput();
            if (scans_processed == 3 || since_pub >= 0.05 || (preview_ready && since_pub >= 0.016)) {
                ++state.map_version;
                publishLiveCamerasAndTrajectory(nav.R, nav.p, rel_t);
                live_dense_cloud.publishToSnapshot(state);
                live_match_worker.applyTo(state);
                state.depth_message = std::format(
                    "Live LiDAR fusion: {} voxels ({:.1f} cm), {} loops",
                    live_dense_cloud.emittedCount(), live_dense_cloud.voxelSize() * 100.0, state.loop_closures);
                publish(state);
                last_publish_wall = now;
            }
        };

        // Stream container (MCAP or ROS 1 bag) chronologically in log_time order.
        std::vector<uint32_t> wanted = {*ch_imu, *ch_lidar};
        if (ch_left)
            wanted.push_back(*ch_left);
        if (ch_right)
            wanted.push_back(*ch_right);
        if (ch_rtk_nmea)
            wanted.push_back(*ch_rtk_nmea);
        if (ch_rtk_time)
            wanted.push_back(*ch_rtk_time);
        if (ch_sys_info)
            wanted.push_back(*ch_sys_info);

        auto onContainerMessage = [&](const uint32_t channel_id,
                                      const uint64_t log_time_ns,
                                      const std::span<const uint8_t> data) -> bool {
            wait_if_paused(stop);
            if (stop.stop_requested())
                return false;

            if (channel_id == *ch_imu) {
                Ros1ImuSample s;
                if (decodeRos1Imu(data, s)) {
                    uint64_t corrected_ts = s.timestamp_ns;
                    if (!checkedAddSignedNs(s.timestamp_ns, rig_clock.imu_offset_ns, corrected_ts)) {
                        ++rejected_imu_ts_count;
                        return !stop.stop_requested();
                    }
                    s.timestamp_ns = corrected_ts;
                    rig_clock.recordFallbackImuSample(s.timestamp_ns, log_time_ns);
                    if (!imu_initialized) {
                        if (init_imus.size() < params.imu_init_max_samples)
                            init_imus.push_back(s);
                    } else {
                        sync_buf.pushImu(s);
                        while (sync_buf.hasReadyScan(false) && !stop.stop_requested())
                            processReadyScan(sync_buf.popReadyScan());
                    }
                }
            } else if (channel_id == *ch_lidar) {
                LivoxLidarScan scan;
                if (decodeRos1LivoxCustomMsg(data, scan)) {
                    if (rig_clock.first_sensor_ns == 0 && scan.timebase_ns > 0)
                        rig_clock.first_sensor_ns = scan.timebase_ns;
                    sync_buf.pushScan(std::move(scan));
                    if (!imu_initialized && init_imus.size() >= params.imu_init_min_samples) {
                        while (sync_buf.hasReadyScan(true) && !stop.stop_requested()) {
                            processReadyScan(sync_buf.popReadyScan());
                            if (imu_initialized)
                                break;
                        }
                    } else {
                        while (sync_buf.hasReadyScan(false) && !stop.stop_requested())
                            processReadyScan(sync_buf.popReadyScan());
                    }
                }
            } else if ((ch_left && channel_id == *ch_left) || (ch_right && channel_id == *ch_right)) {
                const size_t lens = (ch_left && channel_id == *ch_left) ? 0 : 1;
                const uint64_t src_frame_idx = source_frame_counters[lens]++;
                // Frames arriving before IMU initialization cannot receive a pose and would overflow the
                // pending camera budget on moving-start captures waiting for the fallback window.
                if (!imu_initialized)
                    return !stop.stop_requested();
                Ros1CompressedImage img;
                if (decodeRos1CompressedImage(data, lens == 0 ? left_foxglove : right_foxglove, img)) {
                    if (img.timestamp_ns == 0) {
                        if (!rig_clock.has_split_clock) {
                            if (log_time_ns == 0) {
                                ++rejected_cam_ts_count;
                                return !stop.stop_requested();
                            }
                            img.timestamp_ns = log_time_ns;
                            ++fallback_cam_ts_count;
                        } else {
                            const auto sensor_ts = rig_clock.hostToSensorNs(log_time_ns);
                            if (!sensor_ts || *sensor_ts == 0) {
                                ++rejected_cam_ts_count;
                                return !stop.stop_requested();
                            }
                            img.timestamp_ns = *sensor_ts;
                            ++fallback_cam_ts_count;
                        }
                    }
                    if (pending_cams.size() >= params.max_pending_cam_frames ||
                        pending_cam_bytes + img.data.size() > params.max_pending_cam_bytes) {
                        throw std::runtime_error(
                            "Pending camera buffer exceeded budget; LiDAR timestamps are not advancing");
                    }
                    pending_cam_bytes += img.data.size();
                    pending_cams.push_back({lens, src_frame_idx, log_time_ns, std::move(img)});
                }
            } else if (ch_rtk_nmea && channel_id == *ch_rtk_nmea) {
                std::string text;
                if (decodeRos1String(data, text))
                    gnss_parser.feedNmea(text, log_time_ns);
            } else if (ch_rtk_time && channel_id == *ch_rtk_time) {
                std::string text;
                if (decodeRos1String(data, text))
                    gnss_parser.feedRtkTime(text, log_time_ns);
            } else if (ch_sys_info && channel_id == *ch_sys_info) {
                std::string text;
                if (decodeRos1String(data, text))
                    sys_info_parser.feedJson(text, log_time_ns);
            }
            if (active_range.out_time > 0.0 && imu_initialized) {
                const double rel_msg_t = rig_clock.logSeconds(log_time_ns);
                if (rel_msg_t > active_range.out_time + 2.5)
                    return false;
            }
            return !stop.stop_requested();
        };

        if (cap.isRos1Bag()) {
            streamRosbagMessages(
                cap.mcap_path, *rosbag_summary, wanted,
                [&](const RosbagMessageView& msg) -> bool {
                    return onContainerMessage(msg.conn_id, msg.log_time_ns, msg.data);
                },
                stop);
        } else {
            std::vector<uint16_t> wanted_mcap;
            wanted_mcap.reserve(wanted.size());
            for (const uint32_t cid : wanted) {
                if (cid <= std::numeric_limits<uint16_t>::max())
                    wanted_mcap.push_back(static_cast<uint16_t>(cid));
            }
            streamMcapMessages(
                cap.mcap_path, *mcap_summary, wanted_mcap,
                [&](const McapMessageView& msg) -> bool {
                    return onContainerMessage(static_cast<uint32_t>(msg.channel_id), msg.log_time_ns, msg.data);
                },
                stop);
        }

        // Drain any remaining queued scans at EOF and flush the final active keyframe accumulator.
        while (!stop.stop_requested() && sync_buf.hasReadyScan(true))
            processReadyScan(sync_buf.popReadyScan());

        if (!lidar_kfs.empty())
            active_kf_acc.flushTo(lidar_kfs.back(), &surfel_map);
        active_kf_acc.release();

        if (stop.stop_requested()) {
            camera_stage_pool.finish(true);
            live_match_worker.stopAndJoin();
            finalizeCancelled();
            return;
        }

        if (!continuous_poses.empty())
            flushPendingCameras(continuous_poses.back().t_ns + params.pose_interp_tolerance_ns, true);

        // Drain all staged JPEG writes & in-memory DCT decodes, then stop live SIFT preview cleanly.
        camera_stage_pool.finish(false);
        camera_stage_pool.rethrowIfFailed();
        for (auto& [cf_idx, decoded] : camera_stage_pool.decoded_previews) {
            if (cf_idx < cam_frames.size())
                cam_frames[cf_idx].preview = std::move(decoded);
        }
        camera_stage_pool.decoded_previews.clear();
        live_match_worker.stopAndJoin();
        live_match_worker.applyTo(state);

        if (lidar_kfs.empty()) {
            state.preview = {};
            state.preview_right = {};
            state.preview_ref = {};
            state.preview_ref_right = {};
            state.phase = SlamPhase::Error;
            state.state = "Error";
            state.error = "No LiDAR keyframes tracked from capture";
            state.message = state.error;
            publish(state);
            return;
        }

        // Stop re-emitting the last live match pair once tracking has finished.
        state.preview = {};
        state.preview_right = {};
        state.preview_ref = {};
        state.preview_ref_right = {};
        state.processing_ms = 0.0;

        const double mean_scan_ms = scans_processed > 0 ? (total_scan_ms / double(scans_processed)) : 0.0;
        LOG_INFO("LiDAR stream summary: {} scans (mean={:.2f} ms, max={:.2f} ms, degen={}, innov_rej={}), {} KFs, {} kept pairs ({} skipped by range), "
                 "ba=({:.3f},{:.3f},{:.3f}) m/s^2, {} masked keypoints rejected ({} in-mask audit), {} extrapolated IMU steps, {} out-of-order scans dropped",
                 scans_processed, mean_scan_ms, max_scan_ms, degenerate_scans, innovation_rejected_scans,
                 lidar_kfs.size(), rig_pairs.size(), skipped_range_pairs,
                 nav.ba.x(), nav.ba.y(), nav.ba.z(),
                 state.masked_keypoints_rejected, state.masked_keypoints_in_mask,
                 total_extrapolated_imu, sync_buf.droppedOutOfOrderScans());

        if (rejected_imu_ts_count > 0) {
            LOG_WARN("LiDAR stream rejected {} IMU sample(s) due to timestamp underflow/overflow after offset",
                     rejected_imu_ts_count);
        }
        if (fallback_cam_ts_count > 0) {
            LOG_INFO("LiDAR stream resolved {} zero-timestamp camera frame(s) from container log time",
                     fallback_cam_ts_count);
        }
        if (rejected_cam_ts_count > 0) {
            LOG_WARN("LiDAR stream rejected {} zero-timestamp camera frame(s) with no valid clock mapping",
                     rejected_cam_ts_count);
        }

        // Finalize rig telemetry (preloaded SHARE auxiliary info bag or streamed Tersus /system_info) and GNSS.
        if (cap.isShareC1()) {
            state.rig_telemetry = share_info_telemetry.telemetry;
        } else {
            state.rig_telemetry = sys_info_parser.summary();
        }
        if (state.rig_telemetry.available) {
            LOG_INFO("{} telemetry: {} msgs, model='{}', time_sync_ok={} (false={}), "
                     "temp=[{:.1f},{:.1f}] C, rtk_max_sats={}, rtcm={}",
                     cap.isShareC1() ? "SHARE C1" : "Tersus /system_info",
                     state.rig_telemetry.message_count, state.rig_telemetry.lidar_model,
                     state.rig_telemetry.lidar_time_sync_all_ok, state.rig_telemetry.lidar_time_sync_false_count,
                     state.rig_telemetry.lidar_temp_min_c, state.rig_telemetry.lidar_temp_max_c,
                     state.rig_telemetry.rtk_max_sats, state.rig_telemetry.rtk_rtcm_ever_received);
            for (const auto& warn : state.rig_telemetry.warnings)
                LOG_WARN("LiDAR rig telemetry warning: {}", warn);
        }

        GnssParserStats gnss_stats;
        const auto gnss_epochs = gnss_parser.finalize(&gnss_stats);
        EnuAlignmentResult rtk_alignment;
        auto rtk_priors = buildRtkPoseGraphFactors(
            lidar_kfs, gnss_epochs, &rtk_alignment, cap.t_imu_gnss, &continuous_poses);
        const bool rtk_has_3d = std::any_of(rtk_priors.begin(), rtk_priors.end(),
                                            [](const GnssPriorFactor& f) { return f.use_vertical; });
        if (!gnss_epochs.empty()) {
            LOG_INFO("Tersus GNSS parsed: {} GGA epochs ({} GST paired, {} time syncs), RTK PGO factors={}",
                     gnss_epochs.size(), gnss_stats.gst_paired, gnss_stats.valid_time_syncs, rtk_priors.size());
        }

        if (!rtk_has_3d) {
            if (const auto grav = applyGlobalGravityLeveling(
                    calm_gravity_samples, continuous_poses, lidar_kfs, rig_pairs, params.pose_interp_tolerance_ns);
                grav.applied) {
                LOG_INFO("Global gravity leveling (pre-loop): {:.2f} deg ({} calm IMU windows)",
                         grav.tilt_deg, grav.samples_used);
                if (!rtk_priors.empty()) {
                    rtk_priors = buildRtkPoseGraphFactors(
                        lidar_kfs, gnss_epochs, &rtk_alignment, cap.t_imu_gnss, &continuous_poses);
                }
            }
        }

        // Stage 3: Iterative multi-pass global loop zipper + 6-DOF GNC pose graph optimization + outlier pruning.
        auto hasNearLoopPair = [&](const size_t a_new, const size_t b_new) -> bool {
            for (const auto& [a, b] : loop_pairs_found) {
                const size_t da = a > a_new ? (a - a_new) : (a_new - a);
                const size_t db = b > b_new ? (b - b_new) : (b_new - b);
                if (da <= 4 && db <= 4)
                    return true;
                const size_t da2 = a > b_new ? (a - b_new) : (b_new - a);
                const size_t db2 = b > a_new ? (b - a_new) : (a_new - b);
                if (da2 <= 4 && db2 <= 4)
                    return true;
            }
            return false;
        };

        auto runGlobalLoopSweep = [&](const int pass_idx,
                                      const std::vector<Eigen::Vector3d>* prev_p = nullptr) -> size_t {
            if (lidar_kfs.size() < 25 || stop.stop_requested())
                return 0;

            auto hasLongRangeLoopNear = [&](const size_t cur_id) -> bool {
                for (const auto& [a, b] : loop_pairs_found) {
                    const size_t gap = b > a ? (b - a) : (a - b);
                    if (gap < 60)
                        continue;
                    const size_t db = b > cur_id ? (b - cur_id) : (cur_id - b);
                    if (db <= 4)
                        return true;
                }
                return false;
            };

            // Evaluate every 2nd keyframe on pass 1 (always including the final keyframe and every
            // stationary dwell keyframe), and every unclosed / moved KF on subsequent zipper passes.
            std::vector<uint8_t> cand_mask(lidar_kfs.size(), 0);
            for (size_t cur_id = 20; cur_id < lidar_kfs.size(); cur_id += 2)
                cand_mask[cur_id] = 1;
            if (lidar_kfs.size() > 20)
                cand_mask[lidar_kfs.size() - 1] = 1;
            for (const auto& sm : stationary_builder.submaps()) {
                if (sm.kf_id >= 20 && sm.kf_id < lidar_kfs.size())
                    cand_mask[sm.kf_id] = 1;
            }
            std::vector<size_t> cand_ids;
            cand_ids.reserve(lidar_kfs.size() / 2 + 8);
            for (size_t cur_id = 20; cur_id < lidar_kfs.size(); ++cur_id) {
                if (!cand_mask[cur_id])
                    continue;
                if (hasLongRangeLoopNear(cur_id))
                    continue;
                if (pass_idx >= 2 && prev_p && cur_id < prev_p->size()) {
                    const double moved = (lidar_kfs[cur_id].p_WI - (*prev_p)[cur_id]).norm();
                    if (moved < 0.25)
                        continue;
                }
                cand_ids.push_back(cur_id);
            }
            if (cand_ids.empty())
                return 0;

            const auto existing_snapshot = loop_pairs_found;
            struct SweepOut {
                std::optional<PoseGraphEdge> edge;
                IcpResult icp;
                bool had_cand = false;
            };
            std::vector<SweepOut> results(cand_ids.size());

            tbb::parallel_for(tbb::blocked_range<size_t>(0, cand_ids.size()), [&](const tbb::blocked_range<size_t>& r) {
                for (size_t i = r.begin(); i < r.end(); ++i) {
                    if (stop.stop_requested())
                        return;
                    results[i].edge = tryLoopClosure(
                        lidar_kfs, cand_ids[i], 20, 20.0, &results[i].icp, &results[i].had_cand,
                        15.0, 12.0, &existing_snapshot);
                }
            });

            if (stop.stop_requested())
                return 0;
            size_t added = 0;
            for (size_t i = 0; i < cand_ids.size(); ++i) {
                if (results[i].had_cand) {
                    ++state.loop_checks;
                    ++state.loop_candidates;
                }
                if (results[i].edge && !hasNearLoopPair(results[i].edge->from, results[i].edge->to)) {
                    const auto& edge = *results[i].edge;
                    const auto& icp = results[i].icp;
                    pg_edges.push_back(edge);
                    loop_pairs_found.emplace_back(edge.from, edge.to);
                    const double t_from = rig_clock.sensorSeconds(lidar_kfs[edge.from].t_ns);
                    const double t_to = rig_clock.sensorSeconds(lidar_kfs[edge.to].t_ns);
                    state.loop_arcs.emplace_back(std::min(t_from, t_to), std::max(t_from, t_to));
                    ++state.loop_closures;
                    ++added;
                    LOG_INFO("Global LiDAR loop closure (pass {}): kf {} <-> kf {} (inliers={} {:.1f}%, med={:.3f}m)",
                             pass_idx, edge.from, edge.to, icp.inliers, 100.0 * icp.inlier_ratio, icp.median_res);
                }
            }
            return added;
        };

        stationary_builder.flush();
        if (lidar_kfs.size() >= 25 && !stop.stop_requested()) {
            state.phase = SlamPhase::LoopClosure;
            state.state = "Loop detection";
            state.message = "Verifying revisiting submap loop closures";
            publish(state);
            (void)runGlobalLoopSweep(1);
        }
        if (stationary_builder.submaps().size() >= 2 && !stop.stop_requested()) {
            const auto stat_edges =
                registerStationarySubmaps(lidar_kfs, stationary_builder.submaps(), &loop_pairs_found);
            for (const auto& se : stat_edges) {
                pg_edges.push_back(se);
                loop_pairs_found.emplace_back(se.from, se.to);
                const double t_from = rig_clock.sensorSeconds(lidar_kfs[se.from].t_ns);
                const double t_to = rig_clock.sensorSeconds(lidar_kfs[se.to].t_ns);
                state.loop_arcs.emplace_back(std::min(t_from, t_to), std::max(t_from, t_to));
                ++state.loop_closures;
            }
            if (!stat_edges.empty()) {
                LOG_INFO("Registered {} bidirectional stationary-submap constraints from {} stationary dwells",
                         stat_edges.size(), stationary_builder.submaps().size());
            }
        }

        if (stop.stop_requested()) {
            finalizeCancelled();
            return;
        }

        size_t n_grav_kfs = 0;
        for (const auto& kf : lidar_kfs) {
            if (kf.has_gravity_obs)
                ++n_grav_kfs;
        }
        bool post_loop_leveled = false;
        if (!loop_pairs_found.empty() || !rtk_priors.empty() || (n_grav_kfs >= 2 && lidar_kfs.size() >= 3)) {
            state.phase = SlamPhase::LoopClosure;
            state.state = "Loop optimization";
            state.message = std::format("Optimizing 6-DOF pose graph ({} loop closures, {} RTK priors)",
                                        loop_pairs_found.size(), rtk_priors.size());
            publish(state);

            std::vector<Eigen::Matrix3d> R_orig(lidar_kfs.size()), R_opt(lidar_kfs.size());
            std::vector<Eigen::Vector3d> p_orig(lidar_kfs.size()), p_opt(lidar_kfs.size());
            std::vector<Eigen::Vector3d> grav_b(lidar_kfs.size());
            std::vector<uint8_t> has_grav(lidar_kfs.size(), 0);
            for (size_t i = 0; i < lidar_kfs.size(); ++i) {
                R_orig[i] = R_opt[i] = lidar_kfs[i].R_WI;
                p_orig[i] = p_opt[i] = lidar_kfs[i].p_WI;
                grav_b[i] = lidar_kfs[i].gravity_body_down;
                has_grav[i] = lidar_kfs[i].has_gravity_obs ? 1 : 0;
            }

            const std::vector<GnssPriorFactor>* gnss_prior_ptr = rtk_priors.empty() ? nullptr : &rtk_priors;
            constexpr int kMaxZipperPasses = 5;
            double max_pg_corr = 0.0;
            for (int pass = 1; pass <= kMaxZipperPasses && !stop.stop_requested(); ++pass) {
                const std::vector<Eigen::Vector3d> p_before = p_opt;
                optimizePoseGraph(R_opt, p_opt, pg_edges, grav_b, &has_grav, gnss_prior_ptr, pass > 1);

                // After the initial global solve, prune GNSS priors strongly inconsistent with
                // pose-graph consensus (e.g. false-ambiguity bursts) and re-solve cleanly before
                // subsequent loop discovery and loop-edge pruning.
                if (pass == 1 && !rtk_priors.empty()) {
                    const size_t pruned_gnss = pruneInconsistentGnssPriors(R_opt, p_opt, rtk_priors);
                    if (pruned_gnss > 0) {
                        LOG_WARN("Pruned {} inconsistent RTK priors after initial PGO; re-solving cleanly",
                                 pruned_gnss);
                        R_opt = R_orig;
                        p_opt = p_orig;
                        optimizePoseGraph(R_opt, p_opt, pg_edges, grav_b, &has_grav, gnss_prior_ptr, false);
                    }
                }

                double pass_corr = 0.0;
                max_pg_corr = 0.0;
                for (size_t i = 0; i < lidar_kfs.size(); ++i) {
                    pass_corr = std::max(pass_corr, (p_opt[i] - p_before[i]).norm());
                    max_pg_corr = std::max(max_pg_corr, (p_opt[i] - p_orig[i]).norm());
                    lidar_kfs[i].R_WI = R_opt[i];
                    lidar_kfs[i].p_WI = p_opt[i];
                }

                if (pass == kMaxZipperPasses || (pass >= 2 && pass_corr < 0.08))
                    break;

                const size_t added_next = runGlobalLoopSweep(pass + 1, &p_before);
                if (added_next == 0)
                    break;
                state.message = std::format("Re-optimizing 6-DOF pose graph ({} loop closures, {} RTK priors, pass {})",
                                            loop_pairs_found.size(), rtk_priors.size(), pass + 1);
                publish(state);
            }

            // Iteratively prune any remaining inconsistent GNSS priors or loop edges and re-solve
            // cleanly until the pose graph reaches a self-consistent consensus.
            for (int prune_pass = 0; prune_pass < 3 && !stop.stop_requested(); ++prune_pass) {
                const size_t pruned_gnss_final =
                    rtk_priors.empty() ? 0 : pruneInconsistentGnssPriors(R_opt, p_opt, rtk_priors);
                const size_t pruned_loops =
                    loop_pairs_found.empty() ? 0 : pruneInconsistentLoopEdges(R_opt, p_opt, pg_edges, 0.35, 0.08);
                if (pruned_gnss_final == 0 && pruned_loops == 0)
                    break;
                LOG_WARN("Pruned {} inconsistent loop edges and {} RTK priors after PGO (pass {}); re-solving cleanly",
                         pruned_loops, pruned_gnss_final, prune_pass + 1);
                if (pruned_loops > 0) {
                    loop_pairs_found.clear();
                    state.loop_arcs.clear();
                    for (const auto& e : pg_edges) {
                        if (e.is_loop) {
                            loop_pairs_found.emplace_back(e.from, e.to);
                            const double t_from = rig_clock.sensorSeconds(lidar_kfs[e.from].t_ns);
                            const double t_to = rig_clock.sensorSeconds(lidar_kfs[e.to].t_ns);
                            state.loop_arcs.emplace_back(std::min(t_from, t_to), std::max(t_from, t_to));
                        }
                    }
                    state.loop_closures = loop_pairs_found.size();
                }
                R_opt = R_orig;
                p_opt = p_orig;
                optimizePoseGraph(R_opt, p_opt, pg_edges, grav_b, &has_grav, gnss_prior_ptr);
                max_pg_corr = 0.0;
                for (size_t i = 0; i < lidar_kfs.size(); ++i) {
                    max_pg_corr = std::max(max_pg_corr, (p_opt[i] - p_orig[i]).norm());
                    lidar_kfs[i].R_WI = R_opt[i];
                    lidar_kfs[i].p_WI = p_opt[i];
                }
            }

            LOG_INFO("Pose graph converged: {} KFs, {} loop edges, {} RTK priors, max correction {:.3f} m",
                     lidar_kfs.size(), loop_pairs_found.size(), rtk_priors.size(), max_pg_corr);

            for (auto& tp : continuous_poses) {
                warpPoseWithKeyframeCorrections(lidar_kfs, R_orig, p_orig, R_opt, p_opt, tp.t_ns, tp.R, tp.p);
            }
            for (auto& rp : rig_pairs) {
                if (interpolatePose(continuous_poses, rp.timestamp_ns, rp.R_WI_lidar, rp.p_WI_lidar,
                                    params.pose_interp_tolerance_ns)) {
                    rp.R_WI = rp.R_WI_lidar;
                    rp.p_WI = rp.p_WI_lidar;
                }
            }
            updateRigPairFrameOffsets(rig_pairs, cam_frames, continuous_poses, 0, params.pose_interp_tolerance_ns);
            // Skip post-loop calm-IMU gravity tilt when 3D RTK PGO already anchored true geodetic vertical;
            // re-leveling from biased accelerometers would tilt the 3D RTK frame away from ENU Z-up.
            if (!rtk_has_3d) {
                if (const auto grav = applyGlobalGravityLeveling(
                        calm_gravity_samples, continuous_poses, lidar_kfs, rig_pairs, params.pose_interp_tolerance_ns);
                    grav.applied) {
                    post_loop_leveled = true;
                    LOG_INFO("Global gravity leveling (post-loop): {:.2f} deg ({} calm IMU windows)",
                             grav.tilt_deg, grav.samples_used);
                }
            }

            // Immediately publish the loop-closed trajectory so the viewport reflects PGO before Stage 5 BA.
            if (!rig_pairs.empty()) {
                const Eigen::Matrix3d R_c0_imu =
                    !cap.cameras.empty() ? cap.cameras[0].R_cam_imu : Eigen::Matrix3d::Identity();
                const Eigen::Vector3d t_c0_imu =
                    !cap.cameras.empty() ? cap.cameras[0].t_cam_imu : Eigen::Vector3d::Zero();
                state.trajectory.clear();
                state.trajectory.reserve(rig_pairs.size());
                for (size_t ri = 0; ri < rig_pairs.size(); ++ri) {
                    const auto& rp = rig_pairs[ri];
                    const Eigen::Matrix3d R_wc = rp.R_WI * R_c0_imu.transpose();
                    const Eigen::Vector3d C_w = rp.p_WI - R_wc * t_c0_imu;
                    CameraSample traj_pt;
                    traj_pt.id = static_cast<uint32_t>(ri);
                    traj_pt.timestamp = rig_clock.sensorSeconds(rp.timestamp_ns);
                    traj_pt.rotation = toGlmMat3(R_DW * R_wc);
                    traj_pt.center = toGlmVec3(R_DW * C_w);
                    state.trajectory.push_back(std::move(traj_pt));
                }
                ++state.pose_revision;
                publish(state);
            }
        }

        // Compute georeferencing anchor (populated even for single-point GNSS when RTK PGO is gated off).
        if (!gnss_epochs.empty()) {
            state.geo_reference = buildGeoReferenceInfo(
                lidar_kfs, gnss_epochs, !rtk_priors.empty(), rtk_priors.size(),
                cap.t_imu_gnss, (!rtk_priors.empty() && !post_loop_leveled) ? &rtk_alignment : nullptr,
                &continuous_poses);
            if (state.geo_reference.valid) {
                LOG_INFO("Georeferencing anchor ready: origin=({:.6f}, {:.6f}, {:.2f} m), max_fix_q={}, "
                         "rtk_fixed={:.1f}%, med_hrms={:.3f} m, align_res={:.3f} m, rtk_pgo={} ({} factors)",
                         state.geo_reference.origin_lat_deg, state.geo_reference.origin_lon_deg,
                         state.geo_reference.origin_alt_m, state.geo_reference.max_fix_quality,
                         100.0 * state.geo_reference.rtk_fixed_fraction, state.geo_reference.median_hrms_m,
                         state.geo_reference.alignment_residual_m, state.geo_reference.rtk_pgo_applied,
                         state.geo_reference.rtk_factors_used);
            }
        }

        // Live-preview SIFT worker was already stopped & joined before Stage 3.

        // Stage 4: Build per-lens fisheye, rim occluder, and unified per-frame masks.
        std::array<core::Tensor, 2> native_masks;
        std::array<std::vector<uint8_t>, 2> lowres_masks;
        std::array<int, 2> mask_w{0, 0}, mask_h{0, 0};
        if (!cam_frames.empty() && !stop.stop_requested()) {
            state.phase = SlamPhase::Refining;
            state.state = "Refining poses";
            state.message = "Computing unified masks and Visual-LiDAR bundle adjustment";
            publish(state);

            const bool use_circle = !capture_masks || capture_masks->enable_lens_circle;
            const bool use_rim = !capture_masks || capture_masks->enable_rim_occluder;
            for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                std::vector<const PreviewImageBuffer*> samples;
                if (use_rim) {
                    for (const auto& cf : cam_frames) {
                        if (cf.lens_index == l && !cf.preview.rgb.empty())
                            samples.push_back(&cf.preview);
                    }
                }
                if (use_circle) {
                    const double eff_frac = effectiveLensCircleFraction(l, cap.cameras[l], capture_masks);
                    native_masks[l] = buildNativeFisheyeMask(
                        cap.cameras[l], samples, lowres_masks[l], mask_w[l], mask_h[l], eff_frac);
                } else {
                    const int w = cap.cameras[l].width;
                    const int h = cap.cameras[l].height;
                    int lw = params.preview_max_dim;
                    int lh = params.preview_max_dim;
                    if (!samples.empty() && samples[0]->width > 0 && samples[0]->height > 0) {
                        lw = samples[0]->width;
                        lh = samples[0]->height;
                    } else if (w > 0 && h > 0 && w != h) {
                        if (w >= h)
                            lh = std::max(32, int(std::lround(double(params.preview_max_dim) * double(h) / double(w))));
                        else
                            lw = std::max(32, int(std::lround(double(params.preview_max_dim) * double(w) / double(h))));
                    }
                    mask_w[l] = lw;
                    mask_h[l] = lh;
                    lowres_masks[l].assign(size_t(mask_w[l]) * size_t(mask_h[l]), 255);
                    native_masks[l] = core::Tensor::full(
                        {size_t(cap.cameras[l].height), size_t(cap.cameras[l].width)},
                        uint8_t(255), core::Device::CPU, core::DataType::UInt8);
                }
            }

            // Compose per-frame unified low-res masks (fisheye + rim + static paint + per-frame paint/SAM2)
            // for Visual-LiDAR BA feature filtering and final LiDAR point cloud colorization.
            for (auto& cf : cam_frames) {
                const size_t l = cf.lens_index;
                if (l >= 2)
                    continue;
                cf.unified_mask_w = mask_w[l];
                cf.unified_mask_h = mask_h[l];
                cf.unified_lowres_mask = capture_masks
                                             ? capture_masks->composeLowresValidMask(
                                                   l, cf.source_frame_index, mask_w[l], mask_h[l], lowres_masks[l])
                                             : lowres_masks[l];
            }

            // Build loop-closed global LiDAR surfel map to constrain visual landmarks during Visual-LiDAR BA.
            VoxelSurfelMap global_ba_surfels(0.30, 20, 0.10, 500'000);
            for (const auto& kf : lidar_kfs) {
                std::vector<Eigen::Vector3d> wpts;
                wpts.reserve(kf.scan_imu_icp.size());
                for (const auto& pt : kf.scan_imu_icp)
                    wpts.push_back(kf.R_WI * pt + kf.p_WI);
                const auto* kf_refl = (!kf.scan_imu_icp_refl.empty() &&
                                       kf.scan_imu_icp_refl.size() == wpts.size())
                                          ? &kf.scan_imu_icp_refl
                                          : nullptr;
                global_ba_surfels.insert(wpts, kf_refl);
            }
            global_ba_surfels.finalizePlanes();

            // Stage 5: Non-fatal LiDAR-anchored visual refinement (retains LiDAR poses on failure).
            try {
                const auto ba_stats = runVisualLidarRefinement(
                    rig_pairs, cam_frames, cap, continuous_poses, lowres_masks, mask_w, mask_h,
                    params, stop, capture_masks, &global_ba_surfels);
                state.masked_keypoints_rejected += ba_stats.masked_keypoints_rejected;
                state.masked_keypoints_in_mask += ba_stats.masked_keypoints_in_mask;
                if (!stop.stop_requested() && ba_stats.num_tracks > 0) {
                    for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                        cap.cameras[l].fx = ba_stats.refined_cameras[l].fx;
                        cap.cameras[l].fy = ba_stats.refined_cameras[l].fy;
                        cap.cameras[l].cx = ba_stats.refined_cameras[l].cx;
                        cap.cameras[l].cy = ba_stats.refined_cameras[l].cy;
                        cap.cameras[l].k = ba_stats.refined_cameras[l].k;
                        cap.cameras[l].theta_max = ba_stats.refined_cameras[l].theta_max;
                        cap.cameras[l].R_cam_imu = ba_stats.refined_R_cam_imu[l];
                        cap.cameras[l].t_cam_imu = ba_stats.refined_t_cam_imu[l];
                        // Keep R_cam_lidar / t_cam_lidar consistent with refined R_cam_imu / t_cam_imu.
                        cap.cameras[l].R_cam_lidar =
                            engine::orthonormalizeSO3(cap.cameras[l].R_cam_imu * cap.R_imu_lidar);
                        cap.cameras[l].t_cam_lidar =
                            cap.cameras[l].R_cam_imu * cap.t_imu_lidar + cap.cameras[l].t_cam_imu;
                    }

                    // Smoothly warp LiDAR keyframes by Visual-LiDAR BA rig-pose deltas so the final
                    // colorized LiDAR cloud and refined cameras stay geometrically aligned.
                    if (!rig_pairs.empty()) {
                        for (auto& kf : lidar_kfs) {
                            const auto it = std::lower_bound(
                                rig_pairs.begin(), rig_pairs.end(), kf.t_ns,
                                [](const CapturedRigPair& r, const uint64_t t) { return r.timestamp_ns < t; });
                            size_t i0 = 0, i1 = 0;
                            double alpha = 0.0;
                            if (it == rig_pairs.begin()) {
                                i0 = i1 = 0;
                            } else if (it == rig_pairs.end()) {
                                i0 = i1 = rig_pairs.size() - 1;
                            } else {
                                i1 = size_t(it - rig_pairs.begin());
                                i0 = i1 - 1;
                                const double den = double(rig_pairs[i1].timestamp_ns - rig_pairs[i0].timestamp_ns);
                                alpha = den > 0.0
                                            ? std::clamp(double(kf.t_ns - rig_pairs[i0].timestamp_ns) / den, 0.0, 1.0)
                                            : 0.0;
                            }
                            const Eigen::Matrix3d dR0 = rig_pairs[i0].R_WI * rig_pairs[i0].R_WI_lidar.transpose();
                            const Eigen::Vector3d dt0 = rig_pairs[i0].p_WI - dR0 * rig_pairs[i0].p_WI_lidar;
                            const Eigen::Matrix3d dR1 = rig_pairs[i1].R_WI * rig_pairs[i1].R_WI_lidar.transpose();
                            const Eigen::Vector3d dt1 = rig_pairs[i1].p_WI - dR1 * rig_pairs[i1].p_WI_lidar;
                            const Eigen::Matrix3d dR =
                                Eigen::Quaterniond(dR0).slerp(alpha, Eigen::Quaterniond(dR1)).toRotationMatrix();
                            const Eigen::Vector3d dt = (1.0 - alpha) * dt0 + alpha * dt1;
                            const Eigen::Vector3d p_new = dR * kf.p_WI + dt;
                            if ((p_new - kf.p_WI).norm() < 0.40 && engine::logSO3(dR).norm() < 0.08) {
                                kf.R_WI = engine::orthonormalizeSO3(dR * kf.R_WI);
                                kf.p_WI = p_new;
                            }
                        }
                    }

                    state.final_ba_attempted = true;
                    state.final_ba_applied = true;
                    if (!gnss_epochs.empty()) {
                        state.geo_reference = buildGeoReferenceInfo(
                            lidar_kfs, gnss_epochs, !rtk_priors.empty(), rtk_priors.size(),
                            cap.t_imu_gnss, !rtk_priors.empty() ? &rtk_alignment : nullptr, &continuous_poses);
                    }
                    state.image_rmse = ba_stats.reproj_after_rmse_px;
                    state.reprojection_median_px = ba_stats.reproj_after_median_px;
                    state.rmse = ba_stats.reproj_after_median_px;
                    state.final_ba_status = std::format(
                        "Visual-LiDAR BA: {:.2f}->{:.2f} px med ({:.2f} px RMSE), dt={:.1f} ms, {} tracks ({} surfel priors)",
                        ba_stats.reproj_before_median_px, ba_stats.reproj_after_median_px,
                        ba_stats.reproj_after_rmse_px, ba_stats.optimal_dt_ms, ba_stats.num_tracks,
                        ba_stats.lidar_surfel_priors);
                    if (!ba_stats.visual_points.empty() &&
                        ba_stats.visual_points.size() == ba_stats.visual_colors.size()) {
                        const size_t vn = ba_stats.visual_points.size();
                        auto vpts = core::Tensor::empty({vn, 3}, core::Device::CPU, core::DataType::Float32);
                        auto vcols = core::Tensor::empty({vn, 3}, core::Device::CPU, core::DataType::UInt8);
                        float* vp = vpts.ptr<float>();
                        uint8_t* vc = vcols.ptr<uint8_t>();
                        const Eigen::Matrix3f R_dw_f = R_DW.cast<float>();
                        for (size_t k = 0; k < vn; ++k) {
                            const Eigen::Vector3f p_d = R_dw_f * ba_stats.visual_points[k];
                            vp[k * 3 + 0] = p_d.x();
                            vp[k * 3 + 1] = p_d.y();
                            vp[k * 3 + 2] = p_d.z();
                            vc[k * 3 + 0] = ba_stats.visual_colors[k][0];
                            vc[k * 3 + 1] = ba_stats.visual_colors[k][1];
                            vc[k * 3 + 2] = ba_stats.visual_colors[k][2];
                        }
                        state.visual_points = std::move(vpts);
                        state.visual_colors = std::move(vcols);
                        LOG_INFO("Visual-LiDAR BA retained {} far-field visual landmarks for Zone-B sidecar", vn);
                    }
                }
            } catch (const std::exception& err) {
                LOG_WARN("Visual-LiDAR refinement failed ({}); keeping loop-closed LiDAR poses", err.what());
                state.final_ba_attempted = true;
                state.final_ba_applied = false;
                state.final_ba_status = std::string("Visual refinement skipped: ") + err.what();
            }
        }

        if (stop.stop_requested()) {
            finalizeCancelled();
            return;
        }

        // Stage 6: Rebuild final colorized metric LiDAR cloud using refined poses and unified masks.
        const auto stage6_t0 = std::chrono::steady_clock::now();
        auto last_stage6_pub = stage6_t0 - std::chrono::seconds(1);
        auto publishStage6Progress = [&](const size_t done, const size_t total, std::string msg, const bool force = false) {
            const auto now = std::chrono::steady_clock::now();
            if (!force && (now - last_stage6_pub) < std::chrono::milliseconds(180))
                return;
            last_stage6_pub = now;
            state.depth_views = done;
            state.depth_total = total;
            state.message = std::move(msg);
            publish(state);
        };

        state.phase = SlamPhase::Colorizing;
        state.state = "Colorizing LiDAR";
        publishStage6Progress(0, 100, "Building final colorized metric LiDAR point cloud", /*force=*/true);

        live_dense_cloud.clear();

        for (auto& rp : rig_pairs) {
            for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                if (!rp.cam_frame_idx[l])
                    continue;
                auto& cf = cam_frames[*rp.cam_frame_idx[l]];
                const auto& cam = cap.cameras[l];
                computeLensPoseWorld(rp, l, cam, cf.preview.R_WC, cf.preview.C_W);
            }
        }

        // Two-tier zero-overlap final voxel cloud:
        // - final_near (3.5 cm): full ultra-crisp resolution for all geometry seen within < far_preserve_range_m.
        // - final_far  (8.0 cm): dense gap-free background (vans, trees, roofs, street ends) for regions ONLY
        //   observed at >= far_preserve_range_m, skipping any 8 cm cell already covered by final_near.
        // SplitMix64 hashing ensures spatially uniform coverage with zero strip-clustered holes even if capped.
        const double kNearInvVoxel = 1.0 / params.final_cloud_voxel_m;
        const double kFarInvVoxel = 1.0 / params.far_cloud_voxel_m;
        const size_t near_budget = std::max<size_t>(1, (params.max_final_dense_voxels * 75) / 100);
        std::unordered_map<uint64_t, ColorVoxel, VoxelKeyHash> final_near;
        std::unordered_map<uint64_t, ColorVoxel, VoxelKeyHash> final_far;
        std::unordered_set<uint64_t, VoxelKeyHash> near_far_cells;
        final_near.reserve(std::min<size_t>(near_budget, 1'200'000));
        final_far.reserve(std::min<size_t>(params.max_final_dense_voxels / 4, 500'000));
        near_far_cells.reserve(400'000);

        // Precompute camera rig-pair windows spanning each keyframe's accumulated scan interval.
        std::vector<std::pair<size_t, size_t>> kf_pair_windows(lidar_kfs.size(), {0, 0});
        if (!rig_pairs.empty()) {
            for (size_t k = 0; k < lidar_kfs.size(); ++k) {
                const auto& kf = lidar_kfs[k];
                const auto it0 = std::lower_bound(rig_pairs.begin(), rig_pairs.end(), kf.t_ns,
                                                  [](const CapturedRigPair& r, uint64_t t) { return r.timestamp_ns < t; });
                const size_t start_idx =
                    it0 == rig_pairs.end() ? (rig_pairs.size() - 1) : size_t(it0 - rig_pairs.begin());
                const uint64_t end_t = std::max(kf.t_ns, kf.end_t_ns);
                const auto it1 = std::lower_bound(rig_pairs.begin(), rig_pairs.end(), end_t,
                                                  [](const CapturedRigPair& r, uint64_t t) { return r.timestamp_ns < t; });
                const size_t end_idx =
                    it1 == rig_pairs.end() ? (rig_pairs.size() - 1) : size_t(it1 - rig_pairs.begin());
                const size_t p0 = start_idx > 1 ? start_idx - 1 : 0;
                const size_t p1 = std::min({rig_pairs.size() - 1, std::max(start_idx + 1, end_idx + 1), p0 + 5});
                kf_pair_windows[k] = {p0, p1};
            }
        }

        auto recordVoxelObservation = [](ColorVoxel& v, const Eigen::Vector3d& pb, const size_t kf_idx) {
            const float r2 = static_cast<float>(pb.squaredNorm());
            const uint32_t k = static_cast<uint32_t>(kf_idx);
            const auto farEnough = [](const uint32_t a, const uint32_t b) {
                return a != UINT32_MAX && b != UINT32_MAX && (a > b ? a - b : b - a) >= 2u;
            };
            if (r2 < v.best_range_sq) {
                if (farEnough(v.best_kf, k) && v.best_range_sq < v.fallback_range_sq) {
                    v.fallback_kf = v.best_kf;
                    v.fallback_range_sq = v.best_range_sq;
                }
                v.best_range_sq = r2;
                v.best_kf = k;
            } else if (farEnough(v.best_kf, k) && r2 < v.fallback_range_sq) {
                v.fallback_range_sq = r2;
                v.fallback_kf = k;
            }
        };

        auto isFarPoint = [&](const LidarKeyframe& kf, const size_t i) -> bool {
            if (i < kf.scan_imu_is_far.size())
                return kf.scan_imu_is_far[i] != 0;
            return kf.scan_imu_dense[i].squaredNorm() >=
                   static_cast<float>(params.far_preserve_range_m * params.far_preserve_range_m);
        };

        // Phase 1: Interleaved near-field (< far_preserve_range_m) geometry at full 3.5 cm resolution.
        constexpr size_t kInterleaveRounds = 4;
        for (size_t round = 0; round < kInterleaveRounds; ++round) {
            for (size_t k = 0; k < lidar_kfs.size(); ++k) {
                if (stop.stop_requested()) {
                    finalizeCancelled();
                    return;
                }
                const auto& kf = lidar_kfs[k];
                for (size_t i = round; i < kf.scan_imu_dense.size(); i += kInterleaveRounds) {
                    if (isFarPoint(kf, i))
                        continue;
                    const Eigen::Vector3d pb = kf.scan_imu_dense[i].cast<double>();
                    const Eigen::Vector3d pw = kf.R_WI * pb + kf.p_WI;
                    const Eigen::Vector3f nw = (kf.R_WI * kf.scan_imu_nrm[i].cast<double>()).cast<float>();
                    const uint64_t key = voxelKeyFor(pw, kNearInvVoxel);
                    auto vit = final_near.find(key);
                    if (vit == final_near.end()) {
                        if (final_near.size() >= near_budget)
                            continue;
                        vit = final_near.emplace(key, ColorVoxel{}).first;
                        near_far_cells.insert(voxelKeyFor(pw, kFarInvVoxel));
                    }
                    auto& v = vit->second;
                    v.pos_sum += pw.cast<float>();
                    v.nrm_sum += nw;
                    if (i < kf.scan_imu_dense_refl.size()) {
                        v.refl_sum += static_cast<float>(kf.scan_imu_dense_refl[i]);
                        ++v.refl_count;
                    }
                    ++v.count;
                    recordVoxelObservation(v, pb, k);
                }
            }
            publishStage6Progress(3 + round * 3, 100,
                                  std::format("Building final voxel map ({}/4)", round + 1));
        }

        // Phase 2: Interleaved true-far (>= far_preserve_range_m) geometry at 8.0 cm resolution,
        // skipping coarse cells already covered at 3.5 cm by Phase 1 so there is zero overlap.
        const size_t far_budget = params.max_final_dense_voxels > final_near.size()
                                      ? (params.max_final_dense_voxels - final_near.size())
                                      : 0;
        for (size_t round = 0; round < kInterleaveRounds && far_budget > 0; ++round) {
            for (size_t k = 0; k < lidar_kfs.size(); ++k) {
                if (stop.stop_requested()) {
                    finalizeCancelled();
                    return;
                }
                const auto& kf = lidar_kfs[k];
                for (size_t i = round; i < kf.scan_imu_dense.size(); i += kInterleaveRounds) {
                    if (!isFarPoint(kf, i))
                        continue;
                    const Eigen::Vector3d pb = kf.scan_imu_dense[i].cast<double>();
                    const Eigen::Vector3d pw = kf.R_WI * pb + kf.p_WI;
                    const uint64_t fkey = voxelKeyFor(pw, kFarInvVoxel);
                    if (near_far_cells.contains(fkey))
                        continue;
                    const Eigen::Vector3f nw = (kf.R_WI * kf.scan_imu_nrm[i].cast<double>()).cast<float>();
                    auto vit = final_far.find(fkey);
                    if (vit == final_far.end()) {
                        if (final_far.size() >= far_budget)
                            continue;
                        vit = final_far.emplace(fkey, ColorVoxel{}).first;
                    }
                    auto& v = vit->second;
                    v.pos_sum += pw.cast<float>();
                    v.nrm_sum += nw;
                    if (i < kf.scan_imu_dense_refl.size()) {
                        v.refl_sum += static_cast<float>(kf.scan_imu_dense_refl[i]);
                        ++v.refl_count;
                    }
                    ++v.count;
                    recordVoxelObservation(v, pb, k);
                }
            }
        }
        // Phase 3: If Phase 1 hit near_budget while Phase 2 left unused capacity, top up remaining near voxels.
        const size_t near_topup_budget = params.max_final_dense_voxels > final_far.size()
                                             ? (params.max_final_dense_voxels - final_far.size())
                                             : 0;
        if (final_near.size() >= near_budget && final_near.size() < near_topup_budget) {
            for (size_t round = 0; round < kInterleaveRounds && final_near.size() < near_topup_budget; ++round) {
                for (size_t k = 0; k < lidar_kfs.size() && final_near.size() < near_topup_budget; ++k) {
                    if (stop.stop_requested()) {
                        finalizeCancelled();
                        return;
                    }
                    const auto& kf = lidar_kfs[k];
                    for (size_t i = round; i < kf.scan_imu_dense.size(); i += kInterleaveRounds) {
                        if (isFarPoint(kf, i))
                            continue;
                        const Eigen::Vector3d pb = kf.scan_imu_dense[i].cast<double>();
                        const Eigen::Vector3d pw = kf.R_WI * pb + kf.p_WI;
                        const uint64_t key = voxelKeyFor(pw, kNearInvVoxel);
                        if (final_near.contains(key) || final_far.contains(voxelKeyFor(pw, kFarInvVoxel)))
                            continue;
                        if (final_near.size() >= near_topup_budget)
                            break;
                        const Eigen::Vector3f nw = (kf.R_WI * kf.scan_imu_nrm[i].cast<double>()).cast<float>();
                        auto& v = final_near.emplace(key, ColorVoxel{}).first->second;
                        v.pos_sum += pw.cast<float>();
                        v.nrm_sum += nw;
                        if (i < kf.scan_imu_dense_refl.size()) {
                            v.refl_sum += static_cast<float>(kf.scan_imu_dense_refl[i]);
                            ++v.refl_count;
                        }
                        ++v.count;
                        recordVoxelObservation(v, pb, k);
                    }
                }
            }
        }

        publishStage6Progress(20, 100, "Colorizing final LiDAR cloud", /*force=*/true);

        // Phase 4: Batched multi-threaded voxel colorization.
        // Each final voxel is bucketed by its closest observing keyframe (with an automatic fallback
        // keyframe pass for any voxel occluded by a per-frame mask), so each 1080px DCT JPEG is
        // decoded in parallel at most once per batch and every voxel projects lock-free across cores.
        if (!rig_pairs.empty() && !lidar_kfs.empty()) {
            constexpr int kFinalColorMaxDim = 1080;
            constexpr size_t kKfBatch = 16;

            struct ResolvedCamView {
                const PreviewImageBuffer* img = nullptr;
                const TersusCameraCalibration* cam = nullptr;
                const uint8_t* mask = nullptr;
                int mw = 0;
                int mh = 0;
                double circle_frac = -1.0;
            };

            auto decodeFinalImage = [&](const size_t cf_idx) -> PreviewImageBuffer {
                const auto& cf = cam_frames[cf_idx];
                PreviewImageBuffer hi;
                hi.R_WC = cf.preview.R_WC;
                hi.C_W = cf.preview.C_W;
                if (cf.staged_jpg_path.empty())
                    return hi;
                try {
                    auto [rgb_ptr, pw_img, ph_img, pc_img] =
                        core::load_image_dct_preview(cf.staged_jpg_path, kFinalColorMaxDim);
                    if (rgb_ptr && pw_img > 0 && ph_img > 0 && pc_img >= 3) {
                        hi.width = pw_img;
                        hi.height = ph_img;
                        const size_t npix = size_t(pw_img) * size_t(ph_img);
                        hi.rgb.resize(npix * 3);
                        if (pc_img == 3) {
                            std::memcpy(hi.rgb.data(), rgb_ptr, npix * 3);
                        } else {
                            for (size_t p = 0; p < npix; ++p) {
                                hi.rgb[3 * p + 0] = rgb_ptr[size_t(pc_img) * p + 0];
                                hi.rgb[3 * p + 1] = rgb_ptr[size_t(pc_img) * p + 1];
                                hi.rgb[3 * p + 2] = rgb_ptr[size_t(pc_img) * p + 2];
                            }
                        }
                    }
                    if (rgb_ptr)
                        core::free_image(rgb_ptr);
                } catch (const std::exception& e) {
                    LOG_DEBUG("LiDAR colorize: staged preview '{}' unavailable ({}); falling back to low-res preview",
                              cf.staged_jpg_path.string(), e.what());
                }
                return hi;
            };

            std::unordered_map<size_t, PreviewImageBuffer> batch_img_cache;

            auto colorizeBuckets = [&](const std::vector<std::vector<ColorVoxel*>>& buckets,
                                       const size_t prog_start,
                                       const size_t prog_span,
                                       const char* label) -> bool {
                const size_t n_kfs = buckets.size();
                for (size_t kb = 0; kb < n_kfs; kb += kKfBatch) {
                    if (stop.stop_requested())
                        return false;
                    const size_t ke = std::min(n_kfs, kb + kKfBatch);

                    std::unordered_set<size_t> needed_cf;
                    size_t batch_voxel_total = 0;
                    for (size_t k = kb; k < ke; ++k) {
                        if (buckets[k].empty())
                            continue;
                        batch_voxel_total += buckets[k].size();
                        const auto [p0, p1] = kf_pair_windows[k];
                        for (size_t pi = p0; pi <= p1 && pi < rig_pairs.size(); ++pi) {
                            for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                                if (rig_pairs[pi].cam_frame_idx[l])
                                    needed_cf.insert(*rig_pairs[pi].cam_frame_idx[l]);
                            }
                        }
                    }
                    if (batch_voxel_total == 0)
                        continue;

                    for (auto it = batch_img_cache.begin(); it != batch_img_cache.end();) {
                        if (!needed_cf.contains(it->first))
                            it = batch_img_cache.erase(it);
                        else
                            ++it;
                    }

                    std::vector<size_t> to_decode;
                    to_decode.reserve(needed_cf.size());
                    for (const size_t cf_idx : needed_cf) {
                        if (!batch_img_cache.contains(cf_idx) && !cam_frames[cf_idx].staged_jpg_path.empty())
                            to_decode.push_back(cf_idx);
                    }
                    if (!to_decode.empty()) {
                        std::vector<PreviewImageBuffer> decoded(to_decode.size());
                        tbb::parallel_for(tbb::blocked_range<size_t>(0, to_decode.size()),
                                          [&](const tbb::blocked_range<size_t>& range) {
                                              for (size_t i = range.begin(); i < range.end(); ++i) {
                                                  if (stop.stop_requested())
                                                      return;
                                                  decoded[i] = decodeFinalImage(to_decode[i]);
                                              }
                                          });
                        if (stop.stop_requested())
                            return false;
                        for (size_t i = 0; i < to_decode.size(); ++i)
                            batch_img_cache.emplace(to_decode[i], std::move(decoded[i]));
                    }

                    // Pre-resolve up to 12 camera views per keyframe once so the hot voxel loop has zero lookups.
                    std::vector<std::vector<ResolvedCamView>> batch_views(ke - kb);
                    std::vector<std::pair<ColorVoxel*, uint32_t>> batch_tasks;
                    batch_tasks.reserve(batch_voxel_total);
                    for (size_t k = kb; k < ke; ++k) {
                        if (buckets[k].empty())
                            continue;
                        auto& views = batch_views[k - kb];
                        const auto [p0, p1] = kf_pair_windows[k];
                        views.reserve((p1 - p0 + 1) * 2);
                        for (size_t pi = p0; pi <= p1 && pi < rig_pairs.size(); ++pi) {
                            for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                                if (!rig_pairs[pi].cam_frame_idx[l])
                                    continue;
                                const size_t cf_idx = *rig_pairs[pi].cam_frame_idx[l];
                                const auto& cf = cam_frames[cf_idx];
                                const auto cit = batch_img_cache.find(cf_idx);
                                const PreviewImageBuffer* img =
                                    (cit != batch_img_cache.end() && !cit->second.rgb.empty()) ? &cit->second : &cf.preview;
                                const bool use_frame_mask = !cf.unified_lowres_mask.empty() &&
                                                            cf.unified_mask_w > 0 && cf.unified_mask_h > 0;
                                const uint8_t* mptr = use_frame_mask
                                                          ? cf.unified_lowres_mask.data()
                                                          : (lowres_masks[l].empty() ? nullptr : lowres_masks[l].data());
                                const int mw = use_frame_mask ? cf.unified_mask_w : mask_w[l];
                                const int mh = use_frame_mask ? cf.unified_mask_h : mask_h[l];
                                const double eff_frac = (!capture_masks || capture_masks->enable_lens_circle)
                                                            ? effectiveLensCircleFraction(l, cap.cameras[l], capture_masks)
                                                            : 0.0;
                                views.push_back({img, &cap.cameras[l], mptr, mw, mh, eff_frac});
                            }
                        }
                        if (views.empty())
                            continue;
                        const uint32_t local_k = static_cast<uint32_t>(k - kb);
                        for (ColorVoxel* v : buckets[k])
                            batch_tasks.emplace_back(v, local_k);
                    }

                    tbb::parallel_for(tbb::blocked_range<size_t>(0, batch_tasks.size(), 2048),
                                      [&](const tbb::blocked_range<size_t>& range) {
                                          for (size_t i = range.begin(); i < range.end(); ++i) {
                                              ColorVoxel* v = batch_tasks[i].first;
                                              const auto& views = batch_views[batch_tasks[i].second];
                                              const Eigen::Vector3d centroid =
                                                  v->pos_sum.cast<double>() / static_cast<double>(v->count);
                                              for (const auto& view : views) {
                                                  Eigen::Vector3f rgb;
                                                  float w = 0.0f;
                                                  float fp = 1e9f;
                                                  if (sampleColorFromImage(*view.img, *view.cam, centroid,
                                                                           view.mask, view.mw, view.mh, rgb, w, &fp,
                                                                           view.circle_frac)) {
                                                      fuseVoxelColorSample(v->col_sum, v->col_weight,
                                                                           v->best_footprint_m, rgb, w, fp);
                                                  }
                                              }
                                          }
                                      });

                    const size_t pct = prog_start + (ke * prog_span) / std::max<size_t>(1, n_kfs);
                    publishStage6Progress(pct, 100, std::format("{} ({}/{})", label, ke, n_kfs));
                }
                return true;
            };

            std::vector<std::vector<ColorVoxel*>> primary_buckets(lidar_kfs.size());
            auto collectPrimary = [&](auto& map) {
                for (auto& [key, v] : map) {
                    (void)key;
                    if (v.count > 0 && v.best_kf < primary_buckets.size())
                        primary_buckets[v.best_kf].push_back(&v);
                }
            };
            collectPrimary(final_near);
            collectPrimary(final_far);

            if (!colorizeBuckets(primary_buckets, 20, 45, "Colorizing LiDAR cloud")) {
                finalizeCancelled();
                return;
            }

            // Fallback pass only for voxels occluded in their closest keyframe window (e.g. by SAM 2 mask).
            std::vector<std::vector<ColorVoxel*>> fallback_buckets(lidar_kfs.size());
            size_t fallback_count = 0;
            auto collectFallback = [&](auto& map) {
                for (auto& [key, v] : map) {
                    (void)key;
                    if (v.count > 0 && v.col_weight <= 0.0f && v.fallback_kf < fallback_buckets.size()) {
                        fallback_buckets[v.fallback_kf].push_back(&v);
                        ++fallback_count;
                    }
                }
            };
            collectFallback(final_near);
            collectFallback(final_far);
            if (fallback_count > 0) {
                if (!colorizeBuckets(fallback_buckets, 65, 10, "Filling occluded voxel colors")) {
                    finalizeCancelled();
                    return;
                }
            }
            batch_img_cache.clear();
        }

        near_far_cells.clear();
        const size_t total_final_voxels = final_near.size() + final_far.size();
        LOG_INFO("Final colorized LiDAR cloud: {} voxels (near_3.5cm={}, true_far_8cm={}, cap={})",
                 total_final_voxels, final_near.size(), final_far.size(), params.max_final_dense_voxels);

        // Precompute per-lens static-only composed native masks (fisheye + rim + static paint)
        // so frames without per-frame masks share one immutable tensor pointer for fast COLMAP export.
        std::array<core::Tensor, 2> static_native_masks = native_masks;
        if (capture_masks) {
            for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                const bool has_static = l < capture_masks->static_lens_valid_mask.size() &&
                                        capture_masks->static_lens_valid_mask[l].is_valid();
                const bool has_ext_static =
                    (l < capture_masks->external_static_lens_valid_mask.size() &&
                     capture_masks->external_static_lens_valid_mask[l].is_valid()) ||
                    (l < capture_masks->extra_external_static_lens_masks.size() &&
                     !capture_masks->extra_external_static_lens_masks[l].empty());
                if (has_static || has_ext_static) {
                    CaptureMaskSpec static_only;
                    static_only.enable_lens_circle = capture_masks->enable_lens_circle;
                    static_only.lens_circle_radius_fraction = capture_masks->lens_circle_radius_fraction;
                    static_only.per_lens_circle_radius_fraction = capture_masks->per_lens_circle_radius_fraction;
                    static_only.enable_rim_occluder = capture_masks->enable_rim_occluder;
                    if (has_static)
                        static_only.static_lens_valid_mask[l] = capture_masks->static_lens_valid_mask[l];
                    if (l < capture_masks->external_static_lens_valid_mask.size() &&
                        capture_masks->external_static_lens_valid_mask[l].is_valid())
                        static_only.external_static_lens_valid_mask[l] = capture_masks->external_static_lens_valid_mask[l];
                    if (l < capture_masks->extra_external_static_lens_masks.size() &&
                        !capture_masks->extra_external_static_lens_masks[l].empty())
                        static_only.extra_external_static_lens_masks[l] = capture_masks->extra_external_static_lens_masks[l];
                    static_native_masks[l] = static_only.composeNativeValidMask(
                        l, 0, cap.cameras[l].width, cap.cameras[l].height, native_masks[l]);
                }
            }
        }

        // Publish final trajectory, calibrated OPENCV_FISHEYE cameras with unified masks, and final dense cloud.
        ++state.map_version;
        state.trajectory.clear();
        state.cameras.clear();

        if (!rig_pairs.empty()) {
            struct MaskStageJob {
                size_t cam_slot = 0;
                size_t lens = 0;
                uint64_t source_frame_index = 0;
                uint64_t pair_index = 0;
                int width = 0;
                int height = 0;
            };
            std::vector<MaskStageJob> mask_jobs;

            state.trajectory.reserve(rig_pairs.size());
            state.cameras.reserve(cam_frames.size());
            for (const auto& rp : rig_pairs) {
                const double rel_t = rig_clock.sensorSeconds(rp.timestamp_ns);
                const Eigen::Matrix3d R_tr = R_DW * rp.R_WI * cap.cameras[0].R_cam_imu.transpose();
                const Eigen::Vector3d C_tr =
                    R_DW * (rp.p_WI - (rp.R_WI * cap.cameras[0].R_cam_imu.transpose()) * cap.cameras[0].t_cam_imu);
                CameraSample tp;
                tp.id = static_cast<uint32_t>(rp.pair_index);
                tp.timestamp = rel_t;
                tp.rotation = toGlmMat3(R_tr);
                tp.center = toGlmVec3(C_tr);
                state.trajectory.push_back(tp);

                for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                    if (!rp.cam_frame_idx[l])
                        continue;
                    const auto& cf = cam_frames[*rp.cam_frame_idx[l]];
                    const auto& cam = cap.cameras[l];
                    Eigen::Matrix3d R_wc;
                    Eigen::Vector3d C_w;
                    computeLensPoseWorld(rp, l, cam, R_wc, C_w);

                    CameraSample s;
                    s.id = static_cast<uint32_t>(state.cameras.size());
                    s.pair_index = rp.pair_index;
                    s.source_frame_index = cf.source_frame_index;
                    s.lens_index = static_cast<unsigned>(l);
                    s.timestamp = rig_clock.sensorSeconds(cf.timestamp_ns);
                    s.rotation = toGlmMat3(R_DW * R_wc);
                    s.center = toGlmVec3(R_DW * C_w);
                    s.is_slam_keyframe = true;
                    s.sharpness = cf.preview.sharpness;
                    s.source_image_path = cf.staged_jpg_path;
                    s.image_path = cf.staged_jpg_path;
                    s.image_width = cam.width;
                    s.image_height = cam.height;
                    s.fx = cam.fx;
                    s.fy = cam.fy;
                    s.cx = cam.cx;
                    s.cy = cam.cy;
                    s.theta_max_rad = cam.theta_max;
                    s.colmap_model_id = 5; // OPENCV_FISHEYE
                    s.colmap_width = cam.width;
                    s.colmap_height = cam.height;
                    s.colmap_params = {cam.fx, cam.fy, cam.cx, cam.cy, cam.k[0], cam.k[1], cam.k[2], cam.k[3]};
                    if (capture_masks && capture_masks->hasFrameMask(l, cf.source_frame_index)) {
                        mask_jobs.push_back({state.cameras.size(), l, cf.source_frame_index,
                                             rp.pair_index, cam.width, cam.height});
                    } else {
                        s.native_valid_mask = static_native_masks[l];
                    }
                    state.cameras.push_back(std::move(s));
                }
            }

            if (!mask_jobs.empty()) {
                // Compose, erode (4 px JPEG-ringing guard), and stage per-frame unified masks in parallel
                // so thousands of SAM 2 frames complete in seconds instead of blocking on a single core.
                const auto stage_dir = ensureStageDir();
                const size_t total_masks = mask_jobs.size();
                const unsigned n_workers = std::min<unsigned>(
                    static_cast<unsigned>(total_masks),
                    std::clamp(std::thread::hardware_concurrency(), 1u, 8u));
                std::atomic<size_t> next_job{0};
                std::atomic<size_t> done_jobs{0};

                auto runMaskWorker = [&]() {
                    for (;;) {
                        if (stop.stop_requested())
                            return;
                        const size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= total_masks)
                            return;
                        const auto& job = mask_jobs[idx];
                        auto composed = capture_masks->composeNativeValidMask(
                            job.lens, job.source_frame_index, job.width, job.height, native_masks[job.lens]);
                        if (composed.is_valid()) {
                            composed = erodeBinaryMaskU8(composed, 4);
                            const auto mask_stage_path =
                                stage_dir / std::format("rig_{:012}_lens{}_mask.png",
                                                        job.pair_index, job.lens + 1);
                            auto& cam_out = state.cameras[job.cam_slot];
                            if (core::save_png(mask_stage_path, composed.ptr<uint8_t>(),
                                               job.width, job.height, 1, 8, 1))
                                cam_out.source_mask_path = mask_stage_path;
                            else
                                cam_out.native_valid_mask = std::move(composed);
                        }
                        done_jobs.fetch_add(1, std::memory_order_release);
                    }
                };

                publishStage6Progress(75, 100, std::format("Staging per-frame masks (0/{})", total_masks),
                                      /*force=*/true);
                if (n_workers <= 1 || total_masks <= 4) {
                    runMaskWorker();
                } else {
                    std::vector<std::thread> workers;
                    workers.reserve(n_workers);
                    for (unsigned w = 0; w < n_workers; ++w)
                        workers.emplace_back(runMaskWorker);
                    while (true) {
                        const size_t done = done_jobs.load(std::memory_order_acquire);
                        if (done >= total_masks || stop.stop_requested())
                            break;
                        const size_t pct = 75 + (done * 20) / total_masks;
                        publishStage6Progress(pct, 100,
                                              std::format("Staging per-frame masks ({}/{})", done, total_masks));
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    }
                    for (auto& worker : workers)
                        worker.join();
                }
                if (stop.stop_requested()) {
                    finalizeCancelled();
                    return;
                }
            }
        } else {
            // LiDAR-only capture (no camera streams): publish keyframe IMU trajectory.
            state.trajectory.reserve(lidar_kfs.size());
            for (const auto& kf : lidar_kfs) {
                CameraSample tp;
                tp.id = static_cast<uint32_t>(kf.id);
                tp.timestamp = rig_clock.sensorSeconds(kf.t_ns);
                tp.rotation = toGlmMat3(R_DW * kf.R_WI);
                tp.center = toGlmVec3(R_DW * kf.p_WI);
                state.trajectory.push_back(tp);
            }
        }

        publishStage6Progress(96, 100, "Finalizing point cloud", /*force=*/true);
        exportVoxelCloudsToSnapshot(final_near, final_far, R_DW, state);
        const double stage6_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - stage6_t0).count();
        LOG_INFO("Stage 6 LiDAR colorization & mask staging finished in {:.2f}s ({} final points)",
                 stage6_s, state.depth_point_count);
        const size_t exported_final_points = state.depth_point_count;
        state.keyframes = !rig_pairs.empty() ? rig_pairs.size() : lidar_kfs.size();
        state.phase = SlamPhase::Finished;
        state.preview = {};
        state.preview_right = {};
        state.preview_ref = {};
        state.preview_ref_right = {};
        state.state = "Finished";
        state.message = state.final_ba_status.empty()
                            ? std::format("LiDAR-Inertial SLAM complete ({} points, {} loops)",
                                          exported_final_points, state.loop_closures)
                            : state.final_ba_status;
        state.depth_message = std::format("Colorized LiDAR cloud: {} points", exported_final_points);
        publish(state);
    }

} // namespace lfs::slam
