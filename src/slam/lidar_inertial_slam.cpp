/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar_inertial_slam.hpp"

#include "lidar/colorized_cloud.hpp"
#include "lidar/ieskf.hpp"
#include "lidar/lio_types.hpp"
#include "lidar/loop_closure.hpp"
#include "lidar/visual_lidar_refinement.hpp"
#include "preview.hpp"
#include "sift_matcher.hpp"
#include "tensor_sift.hpp"
#include "tersus_mvp_s1.hpp"
#include <io/mcap_reader.hpp>

#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <deque>
#include <format>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <unordered_map>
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

        struct LiveLensMatchRef {
            core::Tensor ref_rgb;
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
            const PreviewImageBuffer& prev,
            const TersusCameraCalibration& cam,
            const rig::LensCalibration& rcal,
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
            const double max_r = 0.445 * double(std::min(cam.width, cam.height));

            std::vector<size_t> kept;
            kept.reserve(raw_kps.size());
            std::vector<Eigen::Vector2d> curr_xy;
            curr_xy.reserve(raw_kps.size());
            std::vector<DisplayPoint> display;
            display.reserve(raw_kps.size());
            for (size_t k = 0; k < raw_kps.size(); ++k) {
                const double u = double(raw_kps[k].pt.x) * sx;
                const double v = double(raw_kps[k].pt.y) * sy;
                if (std::hypot(u - cam.cx, v - cam.cy) > max_r)
                    continue;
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

            size_t inlier_count = 0;
            core::Tensor rendered;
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
                rendered = renderSideBySideMatchPreview(curr_rgb, display, minput, state);
            } else {
                rendered = renderPreview(curr_rgb, display, {}, state);
            }

            if (lens_idx == 0)
                state.preview = std::move(rendered);
            else
                state.preview_right = std::move(rendered);

            if (!ref.ref_rgb.is_valid() || (pidx >= ref.pair_idx + 4) || (inlier_count < 22 && curr_desc.rows >= 40)) {
                ref.ref_rgb = std::move(curr_rgb);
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

        state.state = "Opening LiDAR rig";
        state.message = "Reading Tersus MVP-S1 calibration and MCAP index";
        publish(state);

        TersusMvpS1Capture cap = loadTersusMvpS1Capture(options.video);
        const McapSummary summary = readMcapSummary(cap.mcap_path);

        auto ch_imu = summary.findChannelByTopic(cap.imu_topic);
        if (!ch_imu)
            ch_imu = summary.findChannelBySchemaSuffix("/Imu");
        auto ch_lidar = summary.findChannelByTopic(cap.lidar_topic);
        if (!ch_lidar)
            ch_lidar = summary.findChannelBySchemaSuffix("/CustomMsg");
        if (!ch_imu || !ch_lidar)
            throw std::runtime_error("Tersus MCAP missing required IMU or LiDAR topic");

        const auto ch_left = cap.cameras.size() > 0 ? summary.findChannelByTopic(cap.cameras[0].topic) : std::nullopt;
        const auto ch_right = cap.cameras.size() > 1 ? summary.findChannelByTopic(cap.cameras[1].topic) : std::nullopt;

        auto isFoxgloveSchema = [&](const std::optional<uint16_t> cid) {
            if (!cid)
                return true;
            const std::string schema = summary.channelSchemaName(*cid);
            return schema.find("foxglove") != std::string::npos || schema.empty();
        };
        const bool left_foxglove = isFoxgloveSchema(ch_left);
        const bool right_foxglove = isFoxgloveSchema(ch_right);

        std::vector<rig::LensCalibration> rig_cals;
        rig_cals.reserve(cap.cameras.size());
        for (const auto& cam : cap.cameras)
            rig_cals.push_back(cam.toRigLensCalibration());

        // Per-run staging directory (never inside the user's capture folder).
        std::filesystem::path stage_dir = options.camera_image_directory;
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
            state.state = "Stopped";
            state.message = "LiDAR tracking stopped";
            publish(state);
        };

        const Eigen::Matrix3d R_DW = datasetFromWorldRotation();

        // Initialize Snapshot metadata.
        state.duration = summary.durationSeconds();
        state.lens_count = (ch_left && ch_right) ? 2u : 1u;
        state.fisheye = true;
        state.calibration_source = "Tersus " + cap.model + " factory LiDAR-IMU-fisheye calibration";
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
        uint64_t first_ts_ns = summary.start_time_ns;
        bool warned_timebase_fallback = false;
        size_t total_extrapolated_imu = 0;

        VoxelSurfelMap surfel_map(params.surfel_voxel_m, params.surfel_max_pts_per_voxel,
                                  params.surfel_planarity_thresh, params.max_surfel_voxels);
        std::unordered_map<uint64_t, ColorVoxel> live_dense_map;
        live_dense_map.reserve(262144);
        const double kLiveInvVoxel = 1.0 / params.live_voxel_m;

        std::vector<TimedPose> continuous_poses;
        continuous_poses.reserve(60000);
        std::vector<LidarKeyframe> lidar_kfs;
        lidar_kfs.reserve(400);
        std::vector<PoseGraphEdge> pg_edges;
        pg_edges.reserve(600);
        std::vector<std::pair<size_t, size_t>> loop_pairs_found;

        std::vector<CapturedCameraFrame> cam_frames;
        cam_frames.reserve(1400);
        std::vector<CapturedRigPair> rig_pairs;
        rig_pairs.reserve(700);
        std::array<PreviewImageBuffer, 2> latest_previews;

        struct PendingCam {
            size_t lens = 0;
            Ros1CompressedImage msg;
        };
        std::deque<PendingCam> pending_cams;
        size_t pending_cam_bytes = 0;

        std::array<LiveLensMatchRef, 2> live_match_ref;
        std::unique_ptr<TensorSift> live_sift_extractor;
        bool live_sift_disabled = false;

        auto stageAndDecodePreview = [&](const size_t pair_idx, const size_t lens_idx,
                                         const Ros1CompressedImage& msg) -> size_t {
            const auto jpg_path = ensureStageDir() / std::format("rig_{:012}_lens{}.jpg", pair_idx, lens_idx + 1);
            {
                std::ofstream out(lfs::core::native_fs::native_path(jpg_path), std::ios::binary);
                if (!out)
                    throw std::runtime_error("Cannot create staged camera image: " + core::path_to_utf8(jpg_path));
                out.write(reinterpret_cast<const char*>(msg.data.data()), static_cast<std::streamsize>(msg.data.size()));
                out.flush();
                if (!out)
                    throw std::runtime_error("Failed writing staged camera image: " + core::path_to_utf8(jpg_path));
            }

            CapturedCameraFrame cf;
            cf.pair_index = pair_idx;
            cf.lens_index = lens_idx;
            cf.timestamp_ns = msg.timestamp_ns;
            cf.staged_jpg_path = jpg_path;

            auto [rgb_ptr, pw, ph, pc] = core::load_image_dct_preview(jpg_path, params.preview_max_dim);
            if (rgb_ptr && pw > 0 && ph > 0 && pc >= 3) {
                cf.preview.width = pw;
                cf.preview.height = ph;
                cf.preview.rgb.resize(size_t(pw) * size_t(ph) * 3);
                if (pc == 3) {
                    std::memcpy(cf.preview.rgb.data(), rgb_ptr, cf.preview.rgb.size());
                } else {
                    for (size_t i = 0, n = size_t(pw) * size_t(ph); i < n; ++i) {
                        cf.preview.rgb[3 * i + 0] = rgb_ptr[pc * i + 0];
                        cf.preview.rgb[3 * i + 1] = rgb_ptr[pc * i + 1];
                        cf.preview.rgb[3 * i + 2] = rgb_ptr[pc * i + 2];
                    }
                }
            }
            if (rgb_ptr)
                core::free_image(rgb_ptr);

            const size_t idx = cam_frames.size();
            cam_frames.push_back(std::move(cf));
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
                if (partner) {
                    rp.timestamp_ns = (first.msg.timestamp_ns / 2) + (partner->msg.timestamp_ns / 2);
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

                std::array<bool, 2> updated_lens = {false, false};
                auto attach = [&](const PendingCam& pc_item) {
                    const size_t cf_idx = stageAndDecodePreview(pidx, pc_item.lens, pc_item.msg);
                    rp.cam_frame_idx[pc_item.lens] = cf_idx;
                    auto& cf = cam_frames[cf_idx];
                    Eigen::Matrix3d R_wi = rp.R_WI_lidar;
                    Eigen::Vector3d p_wi = rp.p_WI_lidar;
                    (void)interpolatePose(continuous_poses, pc_item.msg.timestamp_ns, R_wi, p_wi,
                                          params.pose_interp_tolerance_ns);
                    const auto& cam = cap.cameras[pc_item.lens];
                    cf.preview.R_WC = R_wi * cam.R_cam_imu.transpose();
                    cf.preview.C_W = p_wi - cf.preview.R_WC * cam.t_cam_imu;
                    latest_previews[pc_item.lens] = cf.preview;
                    updated_lens[pc_item.lens] = true;
                };
                attach(first);
                if (partner)
                    attach(*partner);

                rig_pairs.push_back(std::move(rp));

                // Update live side-by-side feature-matching preview only for arrived lens(es).
                for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                    if (updated_lens[l] && !latest_previews[l].rgb.empty()) {
                        updateLiveFeatureMatchPreview(l, pidx, latest_previews[l], cap.cameras[l], rig_cals[l],
                                                      live_sift_extractor, live_sift_disabled, live_match_ref, state);
                    }
                }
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
                        const Eigen::Matrix3d R_wc = rp.R_WI * cam.R_cam_imu.transpose();
                        const Eigen::Vector3d C_w = rp.p_WI - R_wc * cam.t_cam_imu;
                        CameraSample s;
                        s.id = static_cast<uint32_t>(state.cameras.size());
                        s.pair_index = rp.pair_index;
                        s.lens_index = static_cast<unsigned>(l);
                        s.timestamp = double(cf.timestamp_ns > first_ts_ns ? (cf.timestamp_ns - first_ts_ns) : 0ULL) * 1e-9;
                        s.rotation = toGlmMat3(R_DW * R_wc);
                        s.center = toGlmVec3(R_DW * C_w);
                        s.is_slam_keyframe = true;
                        s.source_image_path = cf.staged_jpg_path;
                        s.image_path = cf.staged_jpg_path;
                        s.image_width = cam.width;
                        s.image_height = cam.height;
                        s.fx = cam.fx;
                        s.fy = cam.fy;
                        s.cx = cam.cx;
                        s.cy = cam.cy;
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
                live_s.colmap_model_id = 5; // OPENCV_FISHEYE
                live_s.colmap_width = cam.width;
                live_s.colmap_height = cam.height;
                live_s.colmap_params = {cam.fx, cam.fy, cam.cx, cam.cy, cam.k[0], cam.k[1], cam.k[2], cam.k[3]};
                state.cameras.push_back(live_s);
            }
        };

        size_t scans_processed = 0;
        auto last_publish_wall = Clock::now();
        Eigen::Matrix3d last_kf_R = Eigen::Matrix3d::Identity();
        Eigen::Vector3d last_kf_p = Eigen::Vector3d::Zero();
        size_t last_loop_kf_idx = 0;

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
                if (first_ts_ns == 0)
                    first_ts_ns = scan.timebase_ns;
                continuous_poses.push_back({last_scan_end_ns, nav.R, nav.p});
                LOG_INFO("LiDAR-IMU initialized: accel_scale={:.5f} ({}), |acc_raw|={:.4f}, gyro_std={:.4f}, static={}",
                         accel_scale, accel_scale > 2.0 ? "g->m/s^2" : "m/s^2",
                         init.raw_accel_norm, init.gyro_std, init.static_verified);
                init_imus.clear();
                init_imus.shrink_to_fit();
            }

            const auto scan_wall_start = Clock::now();
            auto upd = propagateDeskewAndUpdateIeskf(
                scan, sync_buf.imuQueue(), last_scan_end_ns, accel_scale,
                cap.R_imu_lidar, cap.t_imu_lidar, params, surfel_map, nav);
            if (!upd.accepted)
                return;
            total_extrapolated_imu += upd.extrapolated_imu_steps;

            for (size_t i = 1; i < upd.scan_imu_poses.size(); ++i)
                continuous_poses.push_back(upd.scan_imu_poses[i]);

            std::vector<Eigen::Vector3d> world_reg;
            world_reg.reserve(upd.scan_reg.size());
            for (const auto& pb : upd.scan_reg)
                world_reg.push_back(nav.R * pb + nav.p);
            surfel_map.insert(world_reg);
            surfel_map.finalizePlanes();
            surfel_map.evictIfNeeded(nav.p);

            flushPendingCameras(scan_end_ns, false);

            // Accumulate into bounded live dense display cloud.
            const auto dense_sample = voxelDownsample(upd.deskewed_imu, params.live_voxel_m);
            for (const auto& pb : dense_sample) {
                const Eigen::Vector3d pw = nav.R * pb + nav.p;
                const uint64_t key = voxelKeyFor(pw, kLiveInvVoxel);
                auto it = live_dense_map.find(key);
                if (it == live_dense_map.end()) {
                    if (live_dense_map.size() >= params.max_live_dense_voxels)
                        continue;
                    it = live_dense_map.emplace(key, ColorVoxel{}).first;
                }
                auto& v = it->second;
                v.pos_sum += pw.cast<float>();
                ++v.count;
                v.nrm_sum += (nav.p - pw).normalized().cast<float>();
                for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                    Eigen::Vector3f rgb;
                    float w = 0.0f;
                    if (sampleColorFromImage(latest_previews[l], cap.cameras[l], pw, nullptr, 0, 0, rgb, w)) {
                        v.col_sum += w * rgb;
                        v.col_weight += w;
                    }
                }
            }

            // Keyframe creation & online loop closure.
            const double moved = lidar_kfs.empty() ? 10.0 : (nav.p - last_kf_p).norm();
            const double turned = lidar_kfs.empty() ? 10.0 : engine::logSO3(last_kf_R.transpose() * nav.R).norm();
            if (lidar_kfs.empty() || moved >= params.keyframe_dist_m || turned >= params.keyframe_rot_rad) {
                LidarKeyframe kf;
                kf.id = lidar_kfs.size();
                kf.t_ns = scan_end_ns;
                kf.R_WI = nav.R;
                kf.p_WI = nav.p;
                kf.gravity_body_down = nav.R.transpose() * Eigen::Vector3d(0.0, 0.0, -1.0);
                kf.scan_imu_icp = voxelDownsample(upd.deskewed_imu, params.keyframe_icp_voxel_m);

                const auto dense_kf = voxelDownsample(upd.deskewed_imu, params.keyframe_dense_voxel_m);
                const size_t kf_stride = std::max<size_t>(1, dense_kf.size() / params.max_keyframe_dense_pts);
                kf.scan_imu_dense.reserve(std::min(dense_kf.size(), params.max_keyframe_dense_pts));
                kf.scan_imu_nrm.reserve(std::min(dense_kf.size(), params.max_keyframe_dense_pts));
                for (size_t i = 0; i < dense_kf.size(); i += kf_stride) {
                    const auto& pb = dense_kf[i];
                    kf.scan_imu_dense.push_back(pb.cast<float>());
                    const Eigen::Vector3d pw = nav.R * pb + nav.p;
                    Eigen::Vector3d c_pln, n_pln;
                    if (surfel_map.findNearestPlane(pw, 0.45 * 0.45, c_pln, n_pln)) {
                        if (n_pln.dot(nav.p - pw) < 0.0)
                            n_pln = -n_pln;
                        kf.scan_imu_nrm.push_back((nav.R.transpose() * n_pln).cast<float>());
                    } else {
                        kf.scan_imu_nrm.push_back((-pb.normalized()).cast<float>());
                    }
                }

                if (!lidar_kfs.empty()) {
                    const auto& prev = lidar_kfs.back();
                    PoseGraphEdge oe;
                    oe.from = prev.id;
                    oe.to = kf.id;
                    oe.R_from_to = prev.R_WI.transpose() * kf.R_WI;
                    oe.t_from_to = prev.R_WI.transpose() * (kf.p_WI - prev.p_WI);
                    oe.info_r = 1.0 / (0.005 * 0.005);
                    oe.info_t = 1.0 / (0.015 * 0.015);
                    oe.is_loop = false;
                    pg_edges.push_back(oe);
                }

                const size_t cur_id = kf.id;
                lidar_kfs.push_back(std::move(kf));
                last_kf_R = nav.R;
                last_kf_p = nav.p;

                if (cur_id >= 25 && (cur_id - last_loop_kf_idx) >= 3) {
                    IcpResult icp;
                    bool had_cand = false;
                    if (auto edge = tryLoopClosure(lidar_kfs, cur_id, 25, 10.0, &icp, &had_cand)) {
                        pg_edges.push_back(*edge);
                        loop_pairs_found.emplace_back(edge->from, edge->to);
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

            ++scans_processed;
            const double scan_ms = std::chrono::duration<double, std::milli>(Clock::now() - scan_wall_start).count();
            const double rel_t = double(scan_end_ns > first_ts_ns ? (scan_end_ns - first_ts_ns) : 0ULL) * 1e-9;

            state.state = "Tracking";
            state.message = "LiDAR-Inertial SLAM active";
            state.frames = scans_processed;
            state.tracked_frames = scans_processed;
            state.keyframes = lidar_kfs.size();
            state.inliers = upd.inliers;
            state.map_points = surfel_map.voxelCount();
            state.timestamp = rel_t;
            state.processing_ms = scan_ms;
            state.rmse = upd.rmse_m;
            state.depth_views = scans_processed;
            state.depth_updates = scans_processed;

            const auto now = Clock::now();
            const double since_pub = std::chrono::duration<double>(now - last_publish_wall).count();
            if (scans_processed == 3 || since_pub >= 0.25) {
                ++state.map_version;
                publishLiveCamerasAndTrajectory(nav.R, nav.p, rel_t);
                exportVoxelCloudToSnapshot(live_dense_map, R_DW, state);
                state.depth_message =
                    std::format("Live LiDAR fusion: {} voxels, {} loops", live_dense_map.size(), state.loop_closures);
                publish(state);
                last_publish_wall = now;
            }
        };

        // Stream MCAP chronologically in log_time order.
        std::vector<uint16_t> wanted = {*ch_imu, *ch_lidar};
        if (ch_left)
            wanted.push_back(*ch_left);
        if (ch_right)
            wanted.push_back(*ch_right);

        streamMcapMessages(
            cap.mcap_path, summary, wanted,
            [&](const McapMessageView& msg) -> bool {
                wait_if_paused(stop);
                if (stop.stop_requested())
                    return false;

                if (msg.channel_id == *ch_imu) {
                    Ros1ImuSample s;
                    if (decodeRos1Imu(msg.data, s)) {
                        if (!imu_initialized) {
                            if (init_imus.size() < params.imu_init_max_samples)
                                init_imus.push_back(s);
                        } else {
                            sync_buf.pushImu(s);
                            while (sync_buf.hasReadyScan(false) && !stop.stop_requested())
                                processReadyScan(sync_buf.popReadyScan());
                        }
                    }
                } else if (msg.channel_id == *ch_lidar) {
                    LivoxLidarScan scan;
                    if (decodeRos1LivoxCustomMsg(msg.data, scan)) {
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
                } else if ((ch_left && msg.channel_id == *ch_left) || (ch_right && msg.channel_id == *ch_right)) {
                    const size_t lens = (ch_left && msg.channel_id == *ch_left) ? 0 : 1;
                    Ros1CompressedImage img;
                    if (decodeRos1CompressedImage(msg.data, lens == 0 ? left_foxglove : right_foxglove, img)) {
                        if (pending_cams.size() >= params.max_pending_cam_frames ||
                            pending_cam_bytes + img.data.size() > params.max_pending_cam_bytes) {
                            throw std::runtime_error(
                                "Pending camera buffer exceeded budget; LiDAR timestamps are not advancing");
                        }
                        pending_cam_bytes += img.data.size();
                        pending_cams.push_back({lens, std::move(img)});
                    }
                }
                return !stop.stop_requested();
            },
            stop);

        // Drain any remaining queued scans at EOF.
        while (!stop.stop_requested() && sync_buf.hasReadyScan(true))
            processReadyScan(sync_buf.popReadyScan());

        if (stop.stop_requested()) {
            finalizeCancelled();
            return;
        }

        if (!continuous_poses.empty())
            flushPendingCameras(continuous_poses.back().t_ns + params.pose_interp_tolerance_ns, true);

        if (lidar_kfs.empty()) {
            state.state = "Error";
            state.error = "No LiDAR keyframes tracked from capture";
            state.message = state.error;
            publish(state);
            return;
        }

        LOG_INFO("LiDAR stream summary: {} scans, {} KFs, {} extrapolated IMU steps, {} out-of-order scans dropped",
                 scans_processed, lidar_kfs.size(), total_extrapolated_imu, sync_buf.droppedOutOfOrderScans());

        // Stage 3: Global multi-submap loop closure sweep + 6-DOF pose graph optimization.
        if (lidar_kfs.size() >= 25 && !stop.stop_requested()) {
            state.state = "Loop detection";
            state.message = "Verifying revisiting submap loop closures";
            publish(state);

            auto hasNearLoopTo = [&](const size_t cur_id) -> bool {
                for (const auto& [a, b] : loop_pairs_found) {
                    if (b + 2 >= cur_id && cur_id + 2 >= b)
                        return true;
                }
                return false;
            };

            for (size_t cur_id = 20; cur_id < lidar_kfs.size() && !stop.stop_requested(); cur_id += 2) {
                if (hasNearLoopTo(cur_id))
                    continue;
                IcpResult icp;
                bool had_cand = false;
                if (auto edge = tryLoopClosure(lidar_kfs, cur_id, 20, 9.0, &icp, &had_cand)) {
                    pg_edges.push_back(*edge);
                    loop_pairs_found.emplace_back(edge->from, edge->to);
                    ++state.loop_closures;
                    LOG_INFO("Global LiDAR loop closure: kf {} <-> kf {} (inliers={} {:.1f}%, med={:.3f}m)",
                             edge->from, edge->to, icp.inliers, 100.0 * icp.inlier_ratio, icp.median_res);
                }
                if (had_cand) {
                    ++state.loop_checks;
                    ++state.loop_candidates;
                }
            }
        }

        if (stop.stop_requested()) {
            finalizeCancelled();
            return;
        }

        if (!loop_pairs_found.empty()) {
            state.state = "Loop optimization";
            state.message = std::format("Optimizing 6-DOF pose graph ({} loop closures)", loop_pairs_found.size());
            publish(state);

            std::vector<Eigen::Matrix3d> R_orig(lidar_kfs.size()), R_opt(lidar_kfs.size());
            std::vector<Eigen::Vector3d> p_orig(lidar_kfs.size()), p_opt(lidar_kfs.size());
            std::vector<Eigen::Vector3d> grav_b(lidar_kfs.size());
            for (size_t i = 0; i < lidar_kfs.size(); ++i) {
                R_orig[i] = R_opt[i] = lidar_kfs[i].R_WI;
                p_orig[i] = p_opt[i] = lidar_kfs[i].p_WI;
                grav_b[i] = lidar_kfs[i].gravity_body_down;
            }

            optimizePoseGraph(R_opt, p_opt, pg_edges, grav_b);

            double max_pg_corr = 0.0;
            for (size_t i = 0; i < lidar_kfs.size(); ++i) {
                max_pg_corr = std::max(max_pg_corr, (p_opt[i] - p_orig[i]).norm());
                lidar_kfs[i].R_WI = R_opt[i];
                lidar_kfs[i].p_WI = p_opt[i];
            }
            LOG_INFO("Pose graph converged: {} KFs, {} loop edges, max correction {:.3f} m",
                     lidar_kfs.size(), loop_pairs_found.size(), max_pg_corr);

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
        }

        // Release live-preview SIFT singleton before high-res BA extractor.
        live_sift_extractor.reset();

        // Stage 4: Build per-lens fisheye and static occluder masks.
        std::array<core::Tensor, 2> native_masks;
        std::array<std::vector<uint8_t>, 2> lowres_masks;
        std::array<int, 2> mask_w{0, 0}, mask_h{0, 0};
        if (!cam_frames.empty() && !stop.stop_requested()) {
            state.state = "Refining poses";
            state.message = "Computing fisheye masks and Visual-LiDAR bundle adjustment";
            publish(state);

            for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                std::vector<const PreviewImageBuffer*> samples;
                for (const auto& cf : cam_frames) {
                    if (cf.lens_index == l && !cf.preview.rgb.empty())
                        samples.push_back(&cf.preview);
                }
                native_masks[l] = buildNativeFisheyeMask(cap.cameras[l], samples, lowres_masks[l], mask_w[l], mask_h[l]);
            }

            // Stage 5: Non-fatal LiDAR-anchored visual refinement (retains LiDAR poses on failure).
            try {
                const auto ba_stats = runVisualLidarRefinement(
                    rig_pairs, cam_frames, cap, continuous_poses, lowres_masks, mask_w, mask_h, params, stop);
                if (!stop.stop_requested() && ba_stats.num_tracks > 0) {
                    for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                        cap.cameras[l].R_cam_imu = ba_stats.refined_R_cam_imu[l];
                        cap.cameras[l].t_cam_imu = ba_stats.refined_t_cam_imu[l];
                        // Keep R_cam_lidar / t_cam_lidar consistent with refined R_cam_imu / t_cam_imu.
                        cap.cameras[l].R_cam_lidar =
                            engine::orthonormalizeSO3(cap.cameras[l].R_cam_imu * cap.R_imu_lidar);
                        cap.cameras[l].t_cam_lidar =
                            cap.cameras[l].R_cam_imu * cap.t_imu_lidar + cap.cameras[l].t_cam_imu;
                    }
                    state.final_ba_attempted = true;
                    state.final_ba_applied = true;
                    state.image_rmse = ba_stats.reproj_after_rmse_px;
                    state.rmse = ba_stats.reproj_after_median_px;
                    state.final_ba_status = std::format(
                        "Visual-LiDAR BA: {:.2f}->{:.2f} px med ({:.2f} px RMSE), dt={:.1f} ms, {} tracks",
                        ba_stats.reproj_before_median_px, ba_stats.reproj_after_median_px,
                        ba_stats.reproj_after_rmse_px, ba_stats.optimal_dt_ms, ba_stats.num_tracks);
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

        // Stage 6: Rebuild final colorized metric LiDAR cloud using refined poses.
        state.state = "Colorizing LiDAR";
        state.message = "Building final colorized metric LiDAR point cloud";
        publish(state);

        live_dense_map.clear();

        for (auto& rp : rig_pairs) {
            for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                if (!rp.cam_frame_idx[l])
                    continue;
                auto& cf = cam_frames[*rp.cam_frame_idx[l]];
                const auto& cam = cap.cameras[l];
                cf.preview.R_WC = rp.R_WI * cam.R_cam_imu.transpose();
                cf.preview.C_W = rp.p_WI - cf.preview.R_WC * cam.t_cam_imu;
            }
        }

        std::unordered_map<uint64_t, ColorVoxel> final_dense;
        final_dense.reserve(600000);
        const double kFinalInvVoxel = 1.0 / params.final_cloud_voxel_m;

        for (const auto& kf : lidar_kfs) {
            if (stop.stop_requested()) {
                finalizeCancelled();
                return;
            }
            const auto it = std::lower_bound(rig_pairs.begin(), rig_pairs.end(), kf.t_ns,
                                             [](const CapturedRigPair& r, uint64_t t) { return r.timestamp_ns < t; });
            const size_t center_idx = it == rig_pairs.end() ? (rig_pairs.empty() ? 0 : rig_pairs.size() - 1)
                                                            : size_t(it - rig_pairs.begin());
            const size_t p0 = center_idx > 1 ? center_idx - 1 : 0;
            const size_t p1 = rig_pairs.empty() ? 0 : std::min(rig_pairs.size() - 1, center_idx + 1);

            for (size_t i = 0; i < kf.scan_imu_dense.size(); ++i) {
                const Eigen::Vector3d pb = kf.scan_imu_dense[i].cast<double>();
                const Eigen::Vector3d pw = kf.R_WI * pb + kf.p_WI;
                const Eigen::Vector3f nw = (kf.R_WI * kf.scan_imu_nrm[i].cast<double>()).cast<float>();
                const uint64_t key = voxelKeyFor(pw, kFinalInvVoxel);
                auto vit = final_dense.find(key);
                if (vit == final_dense.end()) {
                    if (final_dense.size() >= params.max_final_dense_voxels)
                        continue;
                    vit = final_dense.emplace(key, ColorVoxel{}).first;
                }
                auto& v = vit->second;
                v.pos_sum += pw.cast<float>();
                v.nrm_sum += nw;
                ++v.count;

                for (size_t pi = p0; pi <= p1 && pi < rig_pairs.size(); ++pi) {
                    for (size_t l = 0; l < 2 && l < cap.cameras.size(); ++l) {
                        if (!rig_pairs[pi].cam_frame_idx[l])
                            continue;
                        const auto& cf = cam_frames[*rig_pairs[pi].cam_frame_idx[l]];
                        Eigen::Vector3f rgb;
                        float w = 0.0f;
                        if (sampleColorFromImage(cf.preview, cap.cameras[l], pw,
                                                 lowres_masks[l].empty() ? nullptr : lowres_masks[l].data(),
                                                 mask_w[l], mask_h[l], rgb, w)) {
                            v.col_sum += w * rgb;
                            v.col_weight += w;
                        }
                    }
                }
            }
        }

        // Publish final trajectory, calibrated OPENCV_FISHEYE cameras with masks, and final dense cloud.
        ++state.map_version;
        state.trajectory.clear();
        state.cameras.clear();

        if (!rig_pairs.empty()) {
            state.trajectory.reserve(rig_pairs.size());
            state.cameras.reserve(cam_frames.size());
            for (const auto& rp : rig_pairs) {
                const double rel_t = double(rp.timestamp_ns > first_ts_ns ? (rp.timestamp_ns - first_ts_ns) : 0ULL) * 1e-9;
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
                    const Eigen::Matrix3d R_wc = rp.R_WI * cam.R_cam_imu.transpose();
                    const Eigen::Vector3d C_w = rp.p_WI - R_wc * cam.t_cam_imu;

                    CameraSample s;
                    s.id = static_cast<uint32_t>(state.cameras.size());
                    s.pair_index = rp.pair_index;
                    s.lens_index = static_cast<unsigned>(l);
                    s.timestamp = double(cf.timestamp_ns > first_ts_ns ? (cf.timestamp_ns - first_ts_ns) : 0ULL) * 1e-9;
                    s.rotation = toGlmMat3(R_DW * R_wc);
                    s.center = toGlmVec3(R_DW * C_w);
                    s.is_slam_keyframe = true;
                    s.source_image_path = cf.staged_jpg_path;
                    s.image_path = cf.staged_jpg_path;
                    s.image_width = cam.width;
                    s.image_height = cam.height;
                    s.fx = cam.fx;
                    s.fy = cam.fy;
                    s.cx = cam.cx;
                    s.cy = cam.cy;
                    s.colmap_model_id = 5; // OPENCV_FISHEYE
                    s.colmap_width = cam.width;
                    s.colmap_height = cam.height;
                    s.colmap_params = {cam.fx, cam.fy, cam.cx, cam.cy, cam.k[0], cam.k[1], cam.k[2], cam.k[3]};
                    s.native_valid_mask = native_masks[l];
                    state.cameras.push_back(std::move(s));
                }
            }
        } else {
            // LiDAR-only capture (no camera streams): publish keyframe IMU trajectory.
            state.trajectory.reserve(lidar_kfs.size());
            for (const auto& kf : lidar_kfs) {
                CameraSample tp;
                tp.id = static_cast<uint32_t>(kf.id);
                tp.timestamp = double(kf.t_ns > first_ts_ns ? (kf.t_ns - first_ts_ns) : 0ULL) * 1e-9;
                tp.rotation = toGlmMat3(R_DW * kf.R_WI);
                tp.center = toGlmVec3(R_DW * kf.p_WI);
                state.trajectory.push_back(tp);
            }
        }

        exportVoxelCloudToSnapshot(final_dense, R_DW, state);
        state.keyframes = !rig_pairs.empty() ? rig_pairs.size() : lidar_kfs.size();
        state.state = "Finished";
        state.message = state.final_ba_status.empty()
                            ? std::format("LiDAR-Inertial SLAM complete ({} points, {} loops)",
                                          final_dense.size(), state.loop_closures)
                            : state.final_ba_status;
        state.depth_message = std::format("Colorized LiDAR cloud: {} points", final_dense.size());
        publish(state);
    }

} // namespace lfs::slam
