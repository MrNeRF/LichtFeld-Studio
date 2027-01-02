/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "tracker.hpp"
#include "capture_motion.hpp"
#include "colmap_export.hpp"
#include "cuda/klt_se2.cuh"
#include "depth_orientation.hpp"
#include "engine/camera_model.hpp"
#include "engine/slam_engine.hpp"
#include "gpu_service.hpp"
#include "gravity_estimator.hpp"
#include "image_sequence.hpp"
#include "physical_observation.hpp"
#include "recording_metadata.hpp"
#include "rig_observation_provenance.hpp"
#include "sift_matcher.hpp"
#include "sky_mask_tracker.hpp"
#include "sparse_point_buffer.hpp"
#include "tensor_sift.hpp"
#include "video.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <core/image_io.hpp>
#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/nn/models/da3_default.hpp>
#include <core/path_utils.hpp>
#include <cstring>
#include <deque>
#include <format>
#include <fstream>
#include <io/sharpness_score.hpp>
#include <limits>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <stdexcept>
#include <tbb/parallel_for.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace lfs::slam {

    namespace {
        core::Tensor cameraThumbnail(const core::Tensor& rgb) {
            if (!rgb.is_valid())
                return {};
            const auto cpu = rgb.device() == core::Device::CPU ? rgb.contiguous() : rgb.cpu().contiguous();
            const int src_h = int(cpu.shape()[0]);
            const int src_w = int(cpu.shape()[1]);
            if (src_w <= 640)
                return cpu;
            const int dst_w = 640;
            const int dst_h = std::max(2, (src_h * dst_w) / src_w);
            auto out = core::Tensor::empty({size_t(dst_h), size_t(dst_w), 3}, core::Device::CPU, core::DataType::UInt8);
            const uint8_t* src = cpu.ptr<uint8_t>();
            uint8_t* dst = out.ptr<uint8_t>();
            for (int y = 0; y < dst_h; ++y) {
                const int sy = (y * src_h) / dst_h;
                for (int x = 0; x < dst_w; ++x) {
                    const int sx = (x * src_w) / dst_w;
                    std::copy_n(src + (sy * src_w + sx) * 3, 3, dst + (y * dst_w + x) * 3);
                }
            }
            return out;
        }

        CameraSample makeCameraSample(const engine::SE3& pose_cw, double timestamp, uint32_t id) {
            CameraSample s;
            s.timestamp = timestamp;
            s.id = id;
            const engine::SE3 wc = pose_cw.inverse();
            for (int r = 0; r < 3; ++r) {
                s.center[r] = wc.t[r];
                for (int c = 0; c < 3; ++c)
                    s.rotation[c][r] = wc.R(r, c);
            }
            return s;
        }

        double extractSensorReadoutHint(const RecordingMetadata* metadata) {
            if (!metadata)
                return 0.0;
            for (const auto& om : metadata->dji_osmo) {
                if (om.has_sensor_readout_seconds && std::isfinite(om.sensor_readout_seconds) &&
                    om.sensor_readout_seconds > 1e-4 && om.sensor_readout_seconds <= 0.10) {
                    return om.sensor_readout_seconds;
                }
            }
            if (metadata->dji_osmo_telemetry &&
                std::isfinite(metadata->dji_osmo_telemetry->sensor_readout_seconds) &&
                metadata->dji_osmo_telemetry->sensor_readout_seconds > 1e-4 &&
                metadata->dji_osmo_telemetry->sensor_readout_seconds <= 0.10) {
                return metadata->dji_osmo_telemetry->sensor_readout_seconds;
            }
            return 0.0;
        }

        struct PoseKinematics {
            Eigen::Vector3d omega_rig = Eigen::Vector3d::Zero();
            Eigen::Vector3d velocity_world = Eigen::Vector3d::Zero();
            bool has_omega_rig = false;
            bool has_velocity_world = false;
            bool omega_from_gyro = false;
        };

        PoseKinematics estimateTrajectoryKinematics(
            const std::vector<engine::TrackedPoseRecord>& trajectory,
            const std::vector<engine::SE3>& resolved_poses,
            const size_t resolved_base,
            const size_t idx,
            const engine::SlamEngine::RollingShutterState& rs) {
            PoseKinematics out;
            if (idx >= trajectory.size() || idx < resolved_base ||
                idx - resolved_base >= resolved_poses.size()) {
                return out;
            }
            const auto& rec = trajectory[idx];
            if (rec.pruned || !std::isfinite(rec.timestamp))
                return out;

            if (const auto w_gyro = rs.sampleRigOmega(rec.timestamp, rec.clip_id)) {
                out.omega_rig = *w_gyro;
                out.has_omega_rig = true;
                out.omega_from_gyro = true;
            }

            constexpr double kMinDt = 1e-4;
            constexpr double kMaxDt = 0.5;
            const size_t resolved_end = resolved_base + resolved_poses.size();

            size_t prev_idx = idx;
            bool has_prev = false;
            if (!rec.starts_segment && idx > resolved_base) {
                for (size_t j = idx; j-- > resolved_base;) {
                    const auto& cand = trajectory[j];
                    if (cand.clip_id != rec.clip_id)
                        break;
                    if (!cand.pruned && std::isfinite(cand.timestamp)) {
                        const double dt = rec.timestamp - cand.timestamp;
                        if (dt > kMaxDt)
                            break;
                        if (dt >= kMinDt) {
                            prev_idx = j;
                            has_prev = true;
                            break;
                        }
                    }
                    if (cand.starts_segment)
                        break;
                }
            }

            size_t next_idx = idx;
            bool has_next = false;
            for (size_t j = idx + 1; j < trajectory.size() && j < resolved_end; ++j) {
                const auto& cand = trajectory[j];
                if (cand.clip_id != rec.clip_id || cand.starts_segment)
                    break;
                if (!cand.pruned && std::isfinite(cand.timestamp)) {
                    const double dt = cand.timestamp - rec.timestamp;
                    if (dt > kMaxDt)
                        break;
                    if (dt >= kMinDt) {
                        next_idx = j;
                        has_next = true;
                        break;
                    }
                }
            }

            size_t a = idx;
            size_t b = idx;
            if (has_prev && has_next && (trajectory[next_idx].timestamp - trajectory[prev_idx].timestamp) <= kMaxDt) {
                a = prev_idx;
                b = next_idx;
            } else if (has_prev) {
                a = prev_idx;
                b = idx;
            } else if (has_next) {
                a = idx;
                b = next_idx;
            }
            if (a != b) {
                const double dt = trajectory[b].timestamp - trajectory[a].timestamp;
                if (dt >= kMinDt && dt <= kMaxDt) {
                    const engine::SE3& pose_a = resolved_poses[a - resolved_base];
                    const engine::SE3& pose_b = resolved_poses[b - resolved_base];
                    const Eigen::Vector3d vel = (pose_b.center() - pose_a.center()) / dt;
                    if (vel.allFinite()) {
                        out.velocity_world = vel;
                        out.has_velocity_world = true;
                    }
                    if (!out.has_omega_rig) {
                        const Eigen::Vector3d w_fd = engine::logSO3(pose_a.R * pose_b.R.transpose()) / dt;
                        if (w_fd.allFinite()) {
                            out.omega_rig = w_fd;
                            out.has_omega_rig = true;
                            out.omega_from_gyro = false;
                        }
                    }
                }
            }
            return out;
        }

        float sigmaForOctave(int octave) {
            // `octave` stores the fine DoG scale-space level (3 levels/octave, 0..11).
            // Keep sub-pixel weighting tight so Global BA outlier gates reject 2.5-5 px errors cleanly.
            return 1.0f + 0.08f * float(std::clamp(octave, 0, 9));
        }

        rig::MapPoint packMapPoint(const uint64_t id, const engine::Landmark& lm) {
            std::array<float, 3> nrm{0.f, 0.f, 0.f};
            if (lm.mean_normal.allFinite() && lm.mean_normal.squaredNorm() > 1e-8) {
                const Eigen::Vector3d out = (-lm.mean_normal).normalized();
                nrm = {float(out.x()), float(out.y()), float(out.z())};
            }
            return rig::MapPoint{
                id,
                lm.position,
                lm.color,
                nrm,
                uint16_t(std::min<size_t>(lm.observations.size(), size_t(UINT16_MAX))),
                lm.max_parallax_deg,
            };
        }

        void collectDirtyTrajectoryIndices(const engine::SlamMap& map,
                                           const size_t published_size,
                                           std::vector<size_t>& out) {
            out.clear();
            const size_t n = map.trajectory.size();
            const size_t appended = n > published_size ? (n - published_size) : 0;
            out.reserve(appended + map.dirty_trajectory_indices.size() + map.dirty_pose_keyframes.size() * 8);
            for (size_t i = published_size; i < n; ++i)
                out.push_back(i);
            for (const size_t idx : map.dirty_trajectory_indices) {
                if (idx < n)
                    out.push_back(idx);
            }
            for (const uint32_t kf_id : map.dirty_pose_keyframes) {
                if (const auto it = map.trajectory_by_ref_kf.find(kf_id); it != map.trajectory_by_ref_kf.end()) {
                    for (const size_t idx : it->second) {
                        if (idx < n)
                            out.push_back(idx);
                    }
                }
            }
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
        }

        void clearMapDirtySets(engine::SlamMap& map) {
            map.dirty_landmarks.clear();
            map.removed_landmarks.clear();
            map.dirty_keyframes.clear();
            map.removed_keyframes.clear();
            map.dirty_pose_keyframes.clear();
            map.dirty_covisibility_keyframes.clear();
            map.removed_keyframe_pairs.clear();
            map.dirty_trajectory_indices.clear();
            map.publication_reset = false;
        }
    } // namespace

    struct PreparedSlamFeatures {
        double timestamp = 0.0;
        std::vector<Keypoint> keypoints;
        DescriptorMatrix descriptors;
        std::chrono::steady_clock::time_point feature_started;
        std::chrono::steady_clock::time_point feature_ready;
        std::atomic_bool consumed{false};

        double feature_ms() const {
            return std::chrono::duration<double, std::milli>(feature_ready - feature_started).count();
        }
    };

    rig::CrossLensSiftMatches matchRigCrossLensSift(const rig::RigFrontendFrame& frame) {
        rig::CrossLensSiftMatches out;
        const auto& d0 = frame.lenses[0].descriptors;
        const auto& d1 = frame.lenses[1].descriptors;
        if (d0.empty() || d1.empty())
            return out;
        SiftMatchConfig cfg;
        cfg.max_ratio = 0.80f;
        cfg.max_distance = 0.70f;
        cfg.cross_check = true;
        cfg.min_num_matches = 4;
        out.forward = matchSiftGpu(d0, d1, cfg);
        out.reverse.reserve(out.forward.size());
        for (const auto& [a, b] : out.forward)
            out.reverse.emplace_back(b, a);
        return out;
    }

    struct Tracker::Impl {
        Calibration calibration;
        std::vector<rig::RigFrontendOptions> rig_bodies;
        std::optional<rig::RigFrontendOptions> rig_options;
        engine::CameraModel camera;
        std::unique_ptr<engine::SlamEngine> engine;
        std::unique_ptr<TensorSift> extractor;
        std::mutex extractor_mutex;
        CaptureMotion motion;
        GravityEstimator gravity;
        bool gravity_is_stabilized = false;

        std::stop_token stop_token;
        std::filesystem::path camera_image_directory;
        VideoColorMatrix source_color_matrix = VideoColorMatrix::SoftwareDefault;
        io::video::VideoColorOptions source_color{};
        double bulk_publish_interval = 0.2;
        double final_sparse_ba_budget_seconds = 10.0;

        std::chrono::steady_clock::time_point last_bulk_publish{};
        uint64_t last_published_geometry_version = 0;

        // Mono & dual-lens thumbnails + async JPEG export for keyframes.
        std::map<double, core::Tensor> thumbnails;
        std::array<std::map<double, core::Tensor>, 2> rig_thumbnails;
        std::map<double, core::Tensor> full_frames;
        std::map<double, core::Tensor> pending_kf_full_frames;
        struct SavedCameraImage {
            std::filesystem::path path;
            int width = 0, height = 0;
        };
        std::unordered_map<uint32_t, SavedCameraImage> camera_images;
        struct ErodedMaskCache {
            core::Tensor source_ref;
            core::Tensor eroded;
        } mono_mask_cache;
        bool canonical_features = true;
        bool klt_enabled = true;
        bool ordered_offline_reconstruction = false;
        std::atomic<bool> skip_eager_prepare{false};
        cuda::GrayPyramidU8 klt_prev_pyr;
        cuda::GrayPyramidU8 klt_curr_pyr;
        std::array<cuda::GrayPyramidU8, 2> klt_rig_prev_pyr;
        std::array<cuda::GrayPyramidU8, 2> klt_rig_curr_pyr;
        // Declared after pyramid tensors so C++ reverse destruction synchronizes and
        // destroys the workspace stream BEFORE the pyramid tensor allocations are released.
        std::unique_ptr<cuda::KltSe2Workspace> klt_workspace;
        bool klt_prev_valid = false;
        bool klt_rig_prev_valid = false;
        uint64_t klt_rig_curr_pyr_pair = UINT64_MAX;
        bool klt_rig_hit_kf_due = false;
        bool klt_rig_entered_cooldown = false;
        size_t klt_streak = 0;
        bool klt_clip_disabled = false;
        size_t klt_cooldown_remaining = 0;
        size_t klt_consecutive_failures = 0;
        size_t klt_probe_failures = 0;
        size_t klt_failed_probes = 0;
        size_t klt_cooldowns_entered = 0;
        size_t klt_clip_accepted = 0;
        uint32_t klt_recent_mask = 0;
        size_t klt_recent_count = 0;
        size_t klt_frames_total = 0;
        size_t sift_frames_total = 0;
        size_t klt_skip_prepared = 0;
        size_t klt_fail_seed = 0;
        size_t klt_fail_low_track = 0;
        size_t klt_fail_pose = 0;
        size_t klt_fail_kf_due = 0;
        size_t klt_fail_warp = 0;

        void resetKltClipState() {
            klt_prev_valid = false;
            klt_rig_prev_valid = false;
            klt_rig_curr_pyr_pair = UINT64_MAX;
            klt_rig_hit_kf_due = false;
            klt_rig_entered_cooldown = false;
            klt_streak = 0;
            klt_clip_disabled = false;
            klt_cooldown_remaining = 0;
            klt_consecutive_failures = 0;
            klt_probe_failures = 0;
            klt_failed_probes = 0;
            klt_cooldowns_entered = 0;
            klt_clip_accepted = 0;
            klt_recent_mask = 0;
            klt_recent_count = 0;
            skip_eager_prepare.store(false, std::memory_order_release);
        }
        std::map<double, core::Tensor> full_masks;
        std::unordered_map<uint32_t, core::Tensor> clip_tracking_aperture_masks;
        std::unordered_map<uint32_t, core::Tensor> clip_eroded_aperture_masks;
        std::unordered_map<uint32_t, core::Tensor> clip_native_valid_masks;
        std::atomic<size_t> camera_images_written{0};
        std::atomic<size_t> jpeg_encodes{0};
        std::atomic<size_t> jpeg_failures{0};

        struct JpegJob {
            uint32_t keyframe_id = 0;
            std::filesystem::path path;
            core::Tensor pixels;
        };
        std::mutex jpeg_mutex;
        std::condition_variable jpeg_cv;
        std::deque<JpegJob> jpeg_queue;
        std::unordered_set<uint32_t> saved_camera_image_ids;
        std::vector<uint32_t> newly_saved_camera_image_ids;
        bool jpeg_stop = false;
        std::jthread jpeg_thread;

        // Compressed high-resolution grayscale keyframe cache (Q95 1-channel JPEG, ~300 KB/KF)
        // populated asynchronously on keyframes from NVDEC GPU luma so Stage 3E avoids a second decode.
        struct HrLumaJob {
            double timestamp = 0.0;
            core::Tensor luma_cpu;
            size_t raw_bytes = 0;
        };
        static constexpr size_t kMaxHrLumaCacheBytes = 512ULL * 1024ULL * 1024ULL;
        static constexpr size_t kMaxHrLumaPending = 12;
        std::mutex hr_luma_mutex;
        std::condition_variable hr_luma_cv;
        std::deque<HrLumaJob> hr_luma_queue;
        std::map<double, std::vector<uint8_t>> hr_luma_cache;
        size_t hr_luma_cache_bytes = 0;
        size_t hr_luma_pending_bytes = 0;
        size_t hr_luma_init_bytes = 0;
        bool hr_luma_stop = false;
        std::jthread hr_luma_thread;
        std::map<double, core::Tensor> pending_init_hr_luma;

        // Live preview & receipts.
        std::vector<DisplayPoint> image_points;
        mutable std::vector<LoopClosureReceipt> loop_receipts;

        // Cached rectification Jacobians for mono & rig provenance.
        std::unordered_map<uint64_t, glm::dmat2> rectification_jacobians;
        struct CachedRigEndpoint {
            uint8_t status = 0; // 1 = valid, 2 = unmapped_face, 3 = invalid_jacobian
            uint32_t depth_view_id = 0;
            uint8_t lens = 0;
            uint8_t face = 0;
            Eigen::Matrix2d jj_t = Eigen::Matrix2d::Zero();
        };
        mutable std::unordered_map<uint64_t, CachedRigEndpoint> rig_endpoint_cache;

        // Rig incremental map publication cursor.
        mutable uint64_t rig_published_max_pair = 0;
        mutable bool rig_published_initialized = false;
        mutable size_t rig_published_trajectory_size = 0;
        mutable uint64_t rig_published_warp_epoch = 0;
        mutable size_t rig_published_prov_count = 0;
        mutable size_t rig_prov_dropped_missing_kf = 0;
        mutable size_t rig_prov_dropped_unmapped_face = 0;
        mutable size_t rig_prov_dropped_invalid_jac = 0;
        mutable size_t rig_prov_dropped_same_view = 0;
        mutable std::vector<rig::MapObservationLink> rig_cached_observation_links;
        mutable std::unordered_map<uint64_t, rig::FramePose> rig_published_poses;
        mutable std::unordered_map<uint32_t, uint64_t> rig_kf_id_to_pair;

        // Monocular incremental map publication state.
        rig::SparsePointBuffer mono_sparse_points;
        std::unordered_map<uint32_t, Eigen::Vector3d> mono_lm_positions;
        std::map<uint32_t, CameraSample> mono_camera_cache;
        bool mono_published_initialized = false;
        size_t mono_published_trajectory_size = 0;
        uint64_t mono_published_warp_epoch = 0;
        size_t mono_published_prov_count = 0;
        uint64_t mono_prev_traj_fid = 0;
        uint32_t mono_prev_traj_clip = 0;
        bool mono_has_prev_traj = false;
        std::chrono::steady_clock::time_point last_mono_gravity_estimate{};

        // Active multi-video clip state.
        uint32_t active_clip_id = 0;
        uint8_t active_mono_camera_index = 0;
        uint8_t active_rig_body_index = 0;

        // Optional DINOv2-ViT-L (DA3METRIC-LARGE encoder) neural place recognition state.
        std::filesystem::path neural_place_weights;
        SlamGpuService::DepthModelLease neural_place_lease;
        bool ignore_sky = true;
        SkyMaskTracker sky_tracker;
        uint64_t last_sky_warp_epoch = 0;

        static std::optional<rig::RigFrontendOptions> selectInitialRigBody(
            const std::vector<rig::RigFrontendOptions>& bodies, const uint8_t initial_body) {
            if (bodies.empty())
                return std::nullopt;
            return bodies[std::min<size_t>(initial_body, bodies.size() - 1)];
        }

        Impl(const Calibration& cal, const Options& options, std::stop_token stop,
             std::vector<rig::RigFrontendOptions> bodies = {},
             const uint8_t initial_body = 0,
             const RecordingMetadata* metadata = nullptr)
            : calibration(cal),
              rig_bodies(std::move(bodies)),
              rig_options(selectInitialRigBody(rig_bodies, initial_body)),
              camera(!rig_bodies.empty() ? engine::CameraModel::fromRigBodies(rig_bodies)
                                         : engine::CameraModel::fromMono(cal)),
              motion(options.use_orientation, metadata, rig_options ? &*rig_options : nullptr),
              stop_token(stop),
              camera_image_directory(options.camera_image_directory),
              source_color_matrix(options.color_matrix == "bt709"   ? VideoColorMatrix::BT709
                                  : options.color_matrix == "bt601" ? VideoColorMatrix::BT601
                                                                    : VideoColorMatrix::SoftwareDefault),
              source_color(options.color),
              bulk_publish_interval(options.bulk_publish_interval),
              final_sparse_ba_budget_seconds(options.final_sparse_ba_budget_seconds),
              active_rig_body_index(
                  !rig_bodies.empty()
                      ? static_cast<uint8_t>(std::min<size_t>(initial_body, rig_bodies.size() - 1))
                      : uint8_t(0)),
              ignore_sky(options.ignore_sky),
              sky_tracker(SkyMaskConfig{
                              .enabled = options.ignore_sky,
                              .cache_only = true,
                              .expected_lens_count = rig_bodies.empty() ? size_t(1) : size_t(2),
                              .weights = options.depth_weights,
                              .min_probe_interval_s = rig_bodies.empty() ? 0.5 : 2.0,
                              .min_probe_frame_gap = rig_bodies.empty() ? uint64_t(15) : uint64_t(60),
                              .min_rotation_reprobe_deg = rig_bodies.empty() ? 15.0 : 30.0,
                          },
                          stop) {
            if (rig_bodies.empty()) {
                extractor = std::make_unique<TensorSift>();
            }
            canonical_features = true;
            ordered_offline_reconstruction = options.ordered_offline_reconstruction;
            klt_enabled = !options.deterministic_ordered_mapping;
            resetKltClipState();
            seedGpmfGravity(metadata, 0.0);
            engine::EngineConfig cfg;
            cfg.enable_loop_closure = true;
            cfg.deterministic_ordered_mapping = options.deterministic_ordered_mapping;
            cfg.allow_load_shedding = options.realtime && !cfg.deterministic_ordered_mapping;
            cfg.final_global_ba_budget_seconds = options.final_sparse_ba_budget_seconds;
            cfg.enable_inertial_recovery = (metadata != nullptr && metadata->vi_mcap != nullptr);
            cfg.sensor_readout_seconds = extractSensorReadoutHint(metadata);
            if (options.ordered_offline_reconstruction && !options.realtime && rig_bodies.empty() &&
                !cfg.enable_inertial_recovery && cfg.final_global_ba_budget_seconds > 0)
                cfg.final_global_ba_budget_seconds = std::numeric_limits<double>::infinity();
            engine = std::make_unique<engine::SlamEngine>(camera, cfg, stop);

            if (rig_bodies.empty()) {
                std::filesystem::path wpath = options.depth_weights;
                if (wpath.empty())
                    wpath = core::nn::models::defaultDa3WeightsPath();
                std::error_code wec;
                if (!wpath.empty() && core::native_fs::is_regular_file(wpath, wec)) {
                    neural_place_weights = std::move(wpath);
                    neural_place_lease = SlamGpuService::instance().acquireDepthLease();
                    engine->setNeuralPlaceImageCallback(
                        [this](uint64_t /*fid*/, const core::Tensor& rgb_in, uint8_t camera_index,
                               bool need_depth, engine::SlamEngine::NeuralPriorOutput& out) -> bool {
                            if (stop_token.stop_requested() || neural_place_weights.empty() || !rgb_in.is_valid())
                                return false;
                            core::Tensor rgb = rgb_in;
                            const auto& cam_cal = engine->camera().monoCalibration(camera_index);
                            float fx = 0.0f, fy = 0.0f, cx = 0.0f, cy = 0.0f;
                            if (cam_cal.width > 0 && cam_cal.height > 0 && cam_cal.fx > 0.0 && cam_cal.fy > 0.0 &&
                                rgb.ndim() == 3) {
                                const int rgb_h = (rgb.shape()[0] == 3 && rgb.shape()[2] != 3)
                                                      ? static_cast<int>(rgb.shape()[1])
                                                      : static_cast<int>(rgb.shape()[0]);
                                const int rgb_w = (rgb.shape()[0] == 3 && rgb.shape()[2] != 3)
                                                      ? static_cast<int>(rgb.shape()[2])
                                                      : static_cast<int>(rgb.shape()[1]);
                                const double sx = double(rgb_w) / double(cam_cal.width);
                                const double sy = double(rgb_h) / double(cam_cal.height);
                                fx = static_cast<float>(cam_cal.fx * sx);
                                fy = static_cast<float>(cam_cal.fy * sy);
                                cx = static_cast<float>(cam_cal.cx * sx);
                                cy = static_cast<float>(cam_cal.cy * sy);
                            }
                            const auto res = SlamGpuService::instance().extractPlaceDescriptor(
                                NeuralPlaceRequest{neural_place_weights, std::move(rgb), /*tokens=*/256,
                                                   need_depth, fx, fy, cx, cy, stop_token});
                            if (!res.valid && res.depth_m.empty())
                                return false;
                            out.place_desc = res.descriptor;
                            out.has_place = res.valid;
                            if (need_depth && res.depth_w > 0 && res.depth_h > 0 && !res.depth_m.empty()) {
                                out.depth_w = res.depth_w;
                                out.depth_h = res.depth_h;
                                out.canonical_to_metric = res.canonical_to_metric;
                                out.encoder_width = res.encoder_width;
                                out.encoder_height = res.encoder_height;
                                out.depth_m = res.depth_m;
                            }
                            return out.has_place || !out.depth_m.empty();
                        });
                }
            }

            if (!camera_image_directory.empty() && rig_bodies.empty()) {
                lfs::core::native_fs::create_directories(camera_image_directory);
                jpeg_thread = std::jthread([this] { jpegLoop(); });
            }
        }

        void seedGpmfGravity(const RecordingMetadata* metadata, const double time_offset) {
            if (!metadata || !metadata->gpmf || !metadata->gpmf->recognized)
                return;
            const auto& gpmf = *metadata->gpmf;
            const auto insert_dir = [&](const double t_s, const Eigen::Vector3d& g) {
                const double n = g.norm();
                if (!std::isfinite(t_s) || !g.allFinite() || !(n > 0.5))
                    return;
                const Eigen::Vector3d u = g / n;
                gravity.down_camera[t_s + time_offset] = glm::dvec3(u.x(), u.y(), u.z());
            };
            if (!gpmf.gravity.empty()) {
                for (const auto& s : gpmf.gravity)
                    insert_dir(s.time_s, s.value);
            } else if (gpmf.accelerometer.size() >= 20) {
                const double t0 = gpmf.accelerometer.front().time_s;
                const double t1 = gpmf.accelerometer.back().time_s;
                for (double t = t0; t <= t1 + 1e-6; t += 0.1) {
                    if (const auto g = gpmf.gravityAt(t))
                        insert_dir(t, *g);
                }
            }
            if (!gravity.down_camera.empty()) {
                gravity_is_stabilized = !gpmf.stabilization_off;
                gravity.source = "Embedded GPMF telemetry gravity";
            }
        }

        ~Impl() {
            if (engine)
                engine->stopWorkers();
            if (klt_workspace) {
                try {
                    klt_workspace->synchronize();
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): destructor must not throw while draining KLT stream
                }
            }
            klt_prev_pyr.reset();
            klt_curr_pyr.reset();
            drainJpeg();
            drainHrLuma();
        }

        void jpegLoop() {
            for (;;) {
                JpegJob job;
                {
                    std::unique_lock lock(jpeg_mutex);
                    jpeg_cv.wait(lock, [&] { return jpeg_stop || !jpeg_queue.empty(); });
                    if (jpeg_queue.empty())
                        break;
                    job = std::move(jpeg_queue.front());
                    jpeg_queue.pop_front();
                }
                try {
                    jpeg_encodes.fetch_add(1, std::memory_order_relaxed);
                    core::save_image_u8(job.path, job.pixels, 92);
                    camera_images_written.fetch_add(1, std::memory_order_relaxed);
                    if (job.keyframe_id != 0) {
                        std::lock_guard lock(jpeg_mutex);
                        if (saved_camera_image_ids.insert(job.keyframe_id).second)
                            newly_saved_camera_image_ids.push_back(job.keyframe_id);
                    }
                } catch (const std::exception& error) {
                    LOG_WARN("Failed to save SLAM camera image {}: {}", core::path_to_utf8(job.path), error.what());
                    jpeg_failures.fetch_add(1, std::memory_order_relaxed);
                } catch (...) {
                    LOG_WARN("Failed to save SLAM camera image {} (unknown error)", core::path_to_utf8(job.path));
                    jpeg_failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }

        void enqueueJpeg(const uint32_t keyframe_id, const std::filesystem::path& path, core::Tensor pixels) {
            {
                std::lock_guard lock(jpeg_mutex);
                jpeg_queue.push_back({keyframe_id, path, std::move(pixels)});
            }
            jpeg_cv.notify_one();
        }

        void drainJpeg() {
            {
                std::lock_guard lock(jpeg_mutex);
                jpeg_stop = true;
            }
            jpeg_cv.notify_all();
            if (jpeg_thread.joinable())
                jpeg_thread.join();
        }

        bool canAcceptHrLuma(const size_t raw_bytes) {
            std::lock_guard lock(hr_luma_mutex);
            return !hr_luma_stop &&
                   hr_luma_queue.size() < kMaxHrLumaPending &&
                   hr_luma_cache_bytes + hr_luma_pending_bytes + hr_luma_init_bytes + raw_bytes <= kMaxHrLumaCacheBytes;
        }

        void clearPendingInitHrLuma() {
            pending_init_hr_luma.clear();
            std::lock_guard lock(hr_luma_mutex);
            hr_luma_init_bytes = 0;
        }

        void clearHrLumaCache() {
            drainHrLuma();
            clearPendingInitHrLuma();
            std::lock_guard lock(hr_luma_mutex);
            hr_luma_cache.clear();
            hr_luma_cache_bytes = 0;
            hr_luma_pending_bytes = 0;
        }

        void hrLumaLoop() {
            for (;;) {
                HrLumaJob job;
                {
                    std::unique_lock lock(hr_luma_mutex);
                    hr_luma_cv.wait(lock, [&] { return hr_luma_stop || !hr_luma_queue.empty(); });
                    if (hr_luma_queue.empty())
                        break;
                    job = std::move(hr_luma_queue.front());
                    hr_luma_queue.pop_front();
                }
                struct PendingBytesGuard {
                    Impl& self;
                    size_t bytes;
                    ~PendingBytesGuard() {
                        std::lock_guard lock(self.hr_luma_mutex);
                        self.hr_luma_pending_bytes =
                            (self.hr_luma_pending_bytes >= bytes) ? (self.hr_luma_pending_bytes - bytes) : 0;
                    }
                } pending_guard{*this, job.raw_bytes};
                try {
                    if (!job.luma_cpu.is_valid() || job.luma_cpu.ndim() != 2 ||
                        job.luma_cpu.dtype() != core::DataType::UInt8) {
                        continue;
                    }
                    const int h = int(job.luma_cpu.shape()[0]);
                    const int w = int(job.luma_cpu.shape()[1]);
                    if (w <= 0 || h <= 0)
                        continue;
                    std::vector<uint8_t> encoded;
                    if (core::encode_jpeg_memory(job.luma_cpu.ptr<uint8_t>(), w, h, 1, 95, encoded) &&
                        !encoded.empty()) {
                        std::lock_guard lock(hr_luma_mutex);
                        const auto it = hr_luma_cache.find(job.timestamp);
                        const size_t prev_bytes = (it != hr_luma_cache.end()) ? it->second.size() : 0;
                        const size_t base_bytes =
                            (hr_luma_cache_bytes >= prev_bytes) ? (hr_luma_cache_bytes - prev_bytes) : 0;
                        const size_t other_pending =
                            (hr_luma_pending_bytes >= job.raw_bytes) ? (hr_luma_pending_bytes - job.raw_bytes) : 0;
                        const size_t encoded_bytes = encoded.size();
                        if (base_bytes + other_pending + hr_luma_init_bytes + encoded_bytes <= kMaxHrLumaCacheBytes) {
                            // Mutate hr_luma_cache_bytes ONLY AFTER map insertion/assignment succeeds.
                            if (it != hr_luma_cache.end()) {
                                it->second = std::move(encoded);
                            } else {
                                hr_luma_cache.emplace(job.timestamp, std::move(encoded));
                            }
                            hr_luma_cache_bytes = base_bytes + encoded_bytes;
                        }
                    }
                } catch (const std::exception& error) {
                    LOG_WARN("Failed to encode high-res SLAM luma cache frame at t={:.3f}s: {}",
                             job.timestamp, error.what());
                } catch (...) {
                    LOG_WARN("Failed to encode high-res SLAM luma cache frame at t={:.3f}s (unknown error)",
                             job.timestamp);
                }
            }
        }

        void enqueueHrLuma(const double timestamp, core::Tensor luma) {
            if (!luma.is_valid() || luma.ndim() != 2 || luma.dtype() != core::DataType::UInt8)
                return;
            const size_t raw_bytes = luma.shape()[0] * luma.shape()[1];
            if (raw_bytes == 0 || !canAcceptHrLuma(raw_bytes))
                return;
            core::Tensor cpu = luma.device() == core::Device::CPU ? luma.contiguous()
                                                                  : luma.to(core::Device::CPU).contiguous();
            {
                std::lock_guard lock(hr_luma_mutex);
                if (hr_luma_stop || hr_luma_queue.size() >= kMaxHrLumaPending ||
                    hr_luma_cache_bytes + hr_luma_pending_bytes + hr_luma_init_bytes + raw_bytes >
                        kMaxHrLumaCacheBytes) {
                    return;
                }
                if (!hr_luma_thread.joinable())
                    hr_luma_thread = std::jthread([this] { hrLumaLoop(); });
                // Mutate hr_luma_pending_bytes ONLY AFTER queue insertion succeeds.
                hr_luma_queue.push_back({timestamp, std::move(cpu), raw_bytes});
                hr_luma_pending_bytes += raw_bytes;
            }
            hr_luma_cv.notify_one();
        }

        void drainHrLuma() {
            {
                std::lock_guard lock(hr_luma_mutex);
                hr_luma_stop = true;
            }
            hr_luma_cv.notify_all();
            if (hr_luma_thread.joinable())
                hr_luma_thread.join();
        }

        void publishMonoSnapshot(Snapshot& state, bool force_bulk) {
            const auto now = std::chrono::steady_clock::now();
            const bool due = force_bulk || last_bulk_publish == std::chrono::steady_clock::time_point{} ||
                             std::chrono::duration<double>(now - last_bulk_publish).count() >= bulk_publish_interval;

            auto& map = engine->map();
            const auto& curr = engine->currentFrame();

            // Always update lightweight live pose in state.cameras tail!
            state.loop_detection_enabled = true;
            state.local_ba_runs = engine->localBaRuns();
            state.loop_checks = engine->loopChecks();
            state.loop_candidates = engine->loopCandidates();
            state.loop_closures = engine->loopClosures();
            if (state.loop_closures != state.loop_arcs.size()) {
                state.loop_arcs.clear();
                for (const auto& r : engine->loopReceipts()) {
                    if (r.applied)
                        state.loop_arcs.emplace_back(std::min(r.candidate_timestamp, r.current_timestamp),
                                                     std::max(r.candidate_timestamp, r.current_timestamp));
                }
            }

            const auto collect_active_tracked_landmarks = [&]() -> std::vector<ActiveLandmarkSample> {
                std::vector<ActiveLandmarkSample> result;
                if (!curr.pose_valid || curr.landmark_ids.empty())
                    return result;
                std::lock_guard lock(map.mutex);
                constexpr size_t kMaxActiveTracked = 128;
                const size_t n_obs = curr.landmark_ids.size();
                const size_t obs_stride = std::max<size_t>(1, n_obs / (kMaxActiveTracked * 2));
                result.reserve(std::min(n_obs, kMaxActiveTracked));
                for (size_t i = 0; i < n_obs && result.size() < kMaxActiveTracked; i += obs_stride) {
                    const uint32_t lm_id = curr.landmark_ids[i];
                    if (lm_id == 0)
                        continue;
                    const auto lm = map.getLandmark(lm_id);
                    if (!lm || lm->erased || !lm->position.allFinite())
                        continue;
                    const uint8_t lens_idx =
                        i < curr.observations.size() ? static_cast<uint8_t>(curr.observations[i].sensor % 2u) : 0u;
                    result.push_back({
                        .id = lm_id,
                        .position = {static_cast<float>(lm->position.x()),
                                     static_cast<float>(lm->position.y()),
                                     static_cast<float>(lm->position.z())},
                        .lens_index = lens_idx,
                        .track_length = static_cast<uint16_t>(
                            std::min<size_t>(lm->observations.size(), size_t(UINT16_MAX))),
                        .parallax_deg = lm->max_parallax_deg,
                    });
                }
                return result;
            };

            if (!due) {
                if (curr.pose_valid) {
                    auto live_cam = makeCameraSample(curr.pose_cw, state.timestamp, UINT32_MAX);
                    if (!state.cameras.empty() && state.cameras.back().id == UINT32_MAX)
                        state.cameras.back() = live_cam;
                    else
                        state.cameras.push_back(live_cam);
                    state.active_tracked_landmarks = collect_active_tracked_landmarks();
                } else {
                    state.active_tracked_landmarks.clear();
                }
                return;
            }

            // Snapshot coherent map state (complete or incremental delta) under brief lock!
            const auto rs_state = engine->rollingShutterState();
            state.rolling_shutter_readout_s = rs_state.calibrated ? rs_state.readout_s : 0.0;
            state.rolling_shutter_residual_reduction = rs_state.calibrated ? rs_state.residual_reduction : 0.0;

            struct KfSnap {
                uint32_t id = 0;
                uint64_t frame_id = 0;
                uint32_t clip_id = 0;
                uint8_t mono_camera_index = 0;
                uint32_t spanning_root = 1;
                double timestamp = 0.0;
                double source_local_timestamp = 0.0;
                int64_t source_pts = std::numeric_limits<int64_t>::min();
                std::filesystem::path source_video_path;
                int video_stream_index = -1;
                std::filesystem::path source_image_path;
                std::filesystem::path source_mask_path;
                int display_rotation = 0;
                int source_image_width = 0;
                int source_image_height = 0;
                float sharpness = -1.0f;
                engine::SE3 pose_cw;
                PoseKinematics kinematics{};
                std::vector<engine::Observation> obs;
                std::vector<uint32_t> lm_ids;
            };
            struct TrajSnap {
                size_t traj_index = 0;
                uint64_t frame_id = 0;
                uint32_t clip_id = 0;
                uint8_t mono_camera_index = 0;
                double timestamp = 0.0;
                double source_local_timestamp = -1.0;
                int64_t source_pts = std::numeric_limits<int64_t>::min();
                int source_image_width = 0;
                int source_image_height = 0;
                int display_rotation = -1;
                float sharpness = -1.0f;
                std::filesystem::path source_image_path;
                std::filesystem::path source_mask_path;
                engine::SE3 pose_cw;
                PoseKinematics kinematics{};
                bool starts_segment = false;
            };
            struct MonoProvSnap {
                engine::ProvenanceLink rec;
                uint8_t cam_idx_a = 0;
                uint8_t cam_idx_b = 0;
                Eigen::Vector3d bearing_a = Eigen::Vector3d::UnitZ();
                Eigen::Vector3d bearing_b = Eigen::Vector3d::UnitZ();
            };

            std::vector<KfSnap> kfs;
            std::vector<uint32_t> removed_kfs;
            std::vector<rig::MapPoint> changed_points;
            std::vector<uint64_t> removed_points;
            std::vector<TrajSnap> traj;
            std::vector<MonoProvSnap> prov;
            std::vector<ActiveLandmarkSample> tracked_landmarks;
            uint64_t geom_ver = 0;
            uint64_t warp_ep = 0;
            bool complete = false;
            size_t prev_traj_size = 0;

            {
                std::lock_guard lock(map.mutex);
                geom_ver = map.geometry_version;
                warp_ep = map.warp_epoch;
                if (curr.pose_valid && !curr.landmark_ids.empty()) {
                    constexpr size_t kMaxActiveTracked = 128;
                    const size_t n_obs = curr.landmark_ids.size();
                    const size_t obs_stride = std::max<size_t>(1, n_obs / (kMaxActiveTracked * 2));
                    tracked_landmarks.reserve(std::min(n_obs, kMaxActiveTracked));
                    for (size_t i = 0; i < n_obs && tracked_landmarks.size() < kMaxActiveTracked; i += obs_stride) {
                        const uint32_t lm_id = curr.landmark_ids[i];
                        if (lm_id == 0)
                            continue;
                        const auto lm = map.getLandmark(lm_id);
                        if (!lm || lm->erased || !lm->position.allFinite())
                            continue;
                        const uint8_t lens_idx =
                            i < curr.observations.size() ? static_cast<uint8_t>(curr.observations[i].sensor % 2u) : 0u;
                        tracked_landmarks.push_back({
                            .id = lm_id,
                            .position = {static_cast<float>(lm->position.x()),
                                         static_cast<float>(lm->position.y()),
                                         static_cast<float>(lm->position.z())},
                            .lens_index = lens_idx,
                            .track_length = static_cast<uint16_t>(
                                std::min<size_t>(lm->observations.size(), size_t(UINT16_MAX))),
                            .parallax_deg = lm->max_parallax_deg,
                        });
                    }
                }
                prev_traj_size = mono_published_trajectory_size;
                complete = force_bulk || !mono_published_initialized || map.publication_reset ||
                           map.warp_epoch != mono_published_warp_epoch ||
                           map.trajectory.size() < mono_published_trajectory_size ||
                           map.provenance.size() < mono_published_prov_count;

                auto copy_kf = [&](const engine::Keyframe& kf) {
                    kfs.push_back({kf.id, kf.frame_id, kf.clip_id, kf.mono_camera_index, kf.spanning_root, kf.timestamp, kf.source_local_timestamp, kf.source_pts, kf.source_video_path, kf.video_stream_index, kf.source_image_path, kf.source_mask_path, kf.display_rotation, kf.source_image_width, kf.source_image_height, kf.sharpness, kf.pose_cw, {}, kf.observations, kf.landmark_ids});
                };

                if (complete) {
                    kfs.reserve(map.keyframes.size());
                    for (const uint32_t id : map.keyframe_order) {
                        if (const auto kf = map.getKeyframe(id))
                            copy_kf(*kf);
                    }
                    changed_points.reserve(map.landmarks.size());
                    for (const auto& [id, lm] : map.landmarks) {
                        if (!lm || lm->erased || !lm->position.allFinite())
                            continue;
                        changed_points.push_back(packMapPoint(id, *lm));
                    }
                    const auto resolved_poses = map.resolveTrajectoryPoses();
                    std::unordered_map<uint64_t, PoseKinematics> kf_kin_by_frame;
                    kf_kin_by_frame.reserve(map.trajectory.size());
                    traj.reserve(map.trajectory.size());
                    bool pending_segment_break = false;
                    for (size_t i = 0; i < map.trajectory.size(); ++i) {
                        const auto& rec = map.trajectory[i];
                        if (rec.pruned) {
                            pending_segment_break = pending_segment_break || rec.starts_segment;
                            continue;
                        }
                        const bool starts_seg = pending_segment_break || rec.starts_segment;
                        pending_segment_break = false;
                        const auto kin = estimateTrajectoryKinematics(map.trajectory, resolved_poses, 0, i, rs_state);
                        kf_kin_by_frame.emplace(rec.frame_id, kin);
                        traj.push_back({i, rec.frame_id, rec.clip_id, rec.mono_camera_index, rec.timestamp,
                                        rec.source_local_timestamp, rec.source_pts, rec.source_image_width,
                                        rec.source_image_height, rec.display_rotation, rec.sharpness,
                                        rec.source_image_path, rec.source_mask_path,
                                        resolved_poses[i], kin, starts_seg});
                    }
                    for (auto& k : kfs) {
                        if (const auto kit = kf_kin_by_frame.find(k.frame_id); kit != kf_kin_by_frame.end()) {
                            k.kinematics = kit->second;
                        } else if (const auto w_gyro = rs_state.sampleRigOmega(k.timestamp, k.clip_id)) {
                            k.kinematics.omega_rig = *w_gyro;
                            k.kinematics.has_omega_rig = true;
                            k.kinematics.omega_from_gyro = true;
                        }
                    }
                } else {
                    std::unordered_set<uint32_t> dirty_kf_ids;
                    dirty_kf_ids.reserve(map.dirty_keyframes.size() + map.dirty_pose_keyframes.size());
                    dirty_kf_ids.insert(map.dirty_keyframes.begin(), map.dirty_keyframes.end());
                    dirty_kf_ids.insert(map.dirty_pose_keyframes.begin(), map.dirty_pose_keyframes.end());
                    kfs.reserve(dirty_kf_ids.size());
                    for (const uint32_t id : dirty_kf_ids) {
                        if (const auto kf = map.getKeyframe(id))
                            copy_kf(*kf);
                    }
                    removed_kfs.assign(map.removed_keyframes.begin(), map.removed_keyframes.end());

                    removed_points.reserve(map.removed_landmarks.size());
                    for (const uint32_t id : map.removed_landmarks)
                        removed_points.push_back(id);
                    changed_points.reserve(map.dirty_landmarks.size());
                    for (const uint32_t id : map.dirty_landmarks) {
                        if (const auto lm = map.getLandmark(id); lm && lm->position.allFinite())
                            changed_points.push_back(packMapPoint(id, *lm));
                        else
                            removed_points.push_back(id);
                    }

                    std::vector<size_t> dirty_traj;
                    collectDirtyTrajectoryIndices(map, mono_published_trajectory_size, dirty_traj);
                    size_t resolved_base = 0;
                    const auto resolved_poses =
                        dirty_traj.empty()
                            ? std::vector<engine::SE3>{}
                            : map.resolveTrajectoryPosesFrom(dirty_traj.front(), resolved_base);
                    std::unordered_map<uint64_t, PoseKinematics> kf_kin_by_frame;
                    kf_kin_by_frame.reserve(dirty_traj.size());
                    traj.reserve(dirty_traj.size());
                    for (const size_t idx : dirty_traj) {
                        const auto& rec = map.trajectory[idx];
                        if (rec.pruned)
                            continue;
                        const auto kin =
                            estimateTrajectoryKinematics(map.trajectory, resolved_poses, resolved_base, idx, rs_state);
                        kf_kin_by_frame.emplace(rec.frame_id, kin);
                        traj.push_back({idx, rec.frame_id, rec.clip_id, rec.mono_camera_index, rec.timestamp,
                                        rec.source_local_timestamp, rec.source_pts, rec.source_image_width,
                                        rec.source_image_height, rec.display_rotation, rec.sharpness,
                                        rec.source_image_path, rec.source_mask_path,
                                        resolved_poses[idx - resolved_base], kin, rec.starts_segment});
                    }
                    for (auto& k : kfs) {
                        if (const auto kit = kf_kin_by_frame.find(k.frame_id); kit != kf_kin_by_frame.end()) {
                            k.kinematics = kit->second;
                        } else if (const auto w_gyro = rs_state.sampleRigOmega(k.timestamp, k.clip_id)) {
                            k.kinematics.omega_rig = *w_gyro;
                            k.kinematics.has_omega_rig = true;
                            k.kinematics.omega_from_gyro = true;
                        }
                    }
                }

                const size_t prov_begin = complete ? 0 : mono_published_prov_count;
                if (prov_begin < map.provenance.size()) {
                    prov.reserve(map.provenance.size() - prov_begin);
                    for (size_t i = prov_begin; i < map.provenance.size(); ++i) {
                        const auto& rec = map.provenance[i];
                        const auto ka = map.getKeyframe(rec.kf_a);
                        const auto kb = map.getKeyframe(rec.kf_b);
                        if (!ka || !kb || rec.obs_a >= ka->observations.size() || rec.obs_b >= kb->observations.size())
                            continue;
                        prov.push_back({rec, ka->mono_camera_index, kb->mono_camera_index,
                                        ka->observations[rec.obs_a].bearing_sensor,
                                        kb->observations[rec.obs_b].bearing_sensor});
                    }
                }

                mono_published_trajectory_size = map.trajectory.size();
                mono_published_warp_epoch = map.warp_epoch;
                mono_published_prov_count = map.provenance.size();
                mono_published_initialized = true;
                clearMapDirtySets(map);
            }

            last_bulk_publish = now;
            state.map_version = geom_ver;
            state.map_warp_epoch = warp_ep;
            if (geom_ver != last_published_geometry_version || force_bulk) {
                last_published_geometry_version = geom_ver;
                ++state.bulk_revision;
            }

            // Update incremental sparse point cloud and landmark position lookup.
            if (complete) {
                mono_lm_positions.clear();
                mono_lm_positions.reserve(changed_points.size());
            } else {
                for (const uint64_t id : removed_points)
                    mono_lm_positions.erase(uint32_t(id));
            }
            for (const auto& pt : changed_points)
                mono_lm_positions[uint32_t(pt.id)] = pt.position;
            if (mono_sparse_points.apply(changed_points, removed_points, complete)) {
                mono_sparse_points.publish(state.points, state.colors, &state.point_normals,
                                           &state.point_track_lengths, &state.point_parallax_deg, &state.point_ids);
            }
            state.map_points = mono_sparse_points.points().size();
            state.active_tracked_landmarks = std::move(tracked_landmarks);

            // Update cached CameraSamples incrementally (only dirty keyframes rebuild anchors/metadata).
            const uint64_t snap_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                  now.time_since_epoch())
                                                  .count());
            if (complete) {
                mono_camera_cache.clear();
            } else {
                for (const uint32_t rid : removed_kfs)
                    mono_camera_cache.erase(rid);
            }

            const bool heterogeneous_mono = !camera.isRig() && camera.monoCameraCount() > 1;
            const auto jpeg_start = std::chrono::steady_clock::now();
            std::unordered_set<uint32_t> persisted_ids;
            std::vector<uint32_t> newly_persisted_ids;
            engine::LiveMatchSnapshot live_ref;
            if (!camera_image_directory.empty()) {
                {
                    std::lock_guard lock(jpeg_mutex);
                    persisted_ids = saved_camera_image_ids;
                    newly_persisted_ids.swap(newly_saved_camera_image_ids);
                }
                live_ref = engine->liveMatches();
            }
            for (const auto& k : kfs) {
                auto c = makeCameraSample(k.pose_cw, k.timestamp, k.id);
                c.is_slam_keyframe = true;
                c.source_video_index = k.clip_id;
                c.source_video_path = k.source_video_path;
                c.video_stream_index = k.video_stream_index;
                c.source_local_timestamp = k.source_local_timestamp;
                c.source_display_rotation = k.display_rotation;
                c.source_image_width = k.source_image_width;
                c.source_image_height = k.source_image_height;
                c.source_pts = k.source_pts;
                c.sharpness = k.sharpness;
                if (k.kinematics.has_omega_rig) {
                    c.omega_camera = {k.kinematics.omega_rig.x(), k.kinematics.omega_rig.y(), k.kinematics.omega_rig.z()};
                    c.has_omega_camera = true;
                    c.omega_from_gyro = k.kinematics.omega_from_gyro;
                }
                if (k.kinematics.has_velocity_world) {
                    const Eigen::Vector3d v_cam = k.pose_cw.R * k.kinematics.velocity_world;
                    if (v_cam.allFinite()) {
                        c.velocity_camera = {v_cam.x(), v_cam.y(), v_cam.z()};
                        c.has_velocity_camera = true;
                    }
                }
                c.source_image_path = k.source_image_path;
                c.source_mask_path = k.source_mask_path;
                c.snapshot_ns = snap_ns;
                c.spanning_root_id = k.spanning_root;
                c.map_version = state.map_version;
                c.depth_image_quarter_turns = depthQuarterTurnsForDisplayRotation(
                    k.display_rotation >= 0 ? k.display_rotation : state.display_rotation);
                if (heterogeneous_mono) {
                    const Calibration& cal = camera.monoCalibration(k.mono_camera_index);
                    c.image_width = cal.width;
                    c.image_height = cal.height;
                    c.fx = cal.fx;
                    c.fy = cal.fy;
                    c.cx = cal.cx;
                    c.cy = cal.cy;
                    const int col_w = k.source_image_width > 0 ? k.source_image_width : cal.width;
                    const int col_h = k.source_image_height > 0 ? k.source_image_height : cal.height;
                    const double sx = cal.width > 0 ? double(col_w) / double(cal.width) : 1.0;
                    const double sy = cal.height > 0 ? double(col_h) / double(cal.height) : 1.0;
                    c.colmap_width = col_w;
                    c.colmap_height = col_h;
                    if (cal.model == Calibration::Model::Fisheye) {
                        c.colmap_model_id = 5;
                        c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                           cal.k[0], cal.k[1], cal.k[2], cal.k[3]};
                    } else if (cal.model == Calibration::Model::RadialTangential) {
                        if (std::abs(cal.k[2]) > 1e-12) {
                            c.colmap_model_id = 6; // FULL_OPENCV (preserves k3)
                            c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                               cal.k[0], cal.k[1], cal.p1, cal.p2, cal.k[2], 0.0, 0.0, 0.0};
                        } else {
                            c.colmap_model_id = 4; // OPENCV
                            c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy,
                                               cal.k[0], cal.k[1], cal.p1, cal.p2};
                        }
                    } else {
                        c.colmap_model_id = 1;
                        c.colmap_params = {cal.fx * sx, cal.fy * sy, (cal.cx + 0.5) * sx, (cal.cy + 0.5) * sy};
                    }
                }

                std::vector<float> anchors;
                auto measured = std::make_shared<DepthAnchorObservations>();
                auto sparse_obs = std::make_shared<SparseFeatureObservations>();
                const Calibration& obs_cal = camera.monoCalibration(k.mono_camera_index);
                sparse_obs->width = obs_cal.width > 0 ? obs_cal.width : state.image_width;
                sparse_obs->height = obs_cal.height > 0 ? obs_cal.height : state.image_height;
                sparse_obs->observations.reserve(k.lm_ids.size());
                anchors.reserve(k.obs.size() * 3);
                for (size_t i = 0; i < k.lm_ids.size(); ++i) {
                    const uint32_t lm_id = k.lm_ids[i];
                    if (lm_id == 0)
                        continue;
                    const auto lmit = mono_lm_positions.find(lm_id);
                    if (lmit == mono_lm_positions.end())
                        continue;
                    const Eigen::Vector3d pc = k.pose_cw * lmit->second;
                    if (!pc.allFinite() || pc.z() <= 1e-4)
                        continue;
                    anchors.push_back(float(pc.x()));
                    anchors.push_back(float(pc.y()));
                    anchors.push_back(float(pc.z()));
                    measured->landmark_ids.push_back(lm_id);
                    measured->keypoint_indices.push_back(uint32_t(i));
                    measured->observation_ids.push_back(((uint64_t(k.id) << 32) | uint32_t(i)) + 1);
                    measured->physical_observation_ids.push_back(
                        ((uint64_t(k.id) << 32) | k.obs[i].physical_group) + 1);
                    const auto& b = k.obs[i].bearing_sensor;
                    measured->observed_bearings.push_back({b.x(), b.y(), b.z()});
                    const Eigen::Vector2d& raw_px = k.obs[i].immutableRawPixel();
                    if (raw_px.allFinite()) {
                        sparse_obs->observations.push_back(SparseFeatureObservation{
                            .x = raw_px.x(),
                            .y = raw_px.y(),
                            .landmark_id = lm_id,
                        });
                    }
                }
                const size_t count = anchors.size() / 3;
                c.depth_anchors = core::Tensor::from_vector(anchors, {count, 3}, core::Device::CPU);
                c.depth_observations = std::move(measured);
                if (!sparse_obs->observations.empty())
                    c.sparse_observations = std::move(sparse_obs);

                if (auto it = thumbnails.find(k.timestamp); it != thumbnails.end())
                    c.image_rgb = it->second;
                if (auto mit = full_masks.find(k.timestamp); mit != full_masks.end() && mit->second.is_valid())
                    c.depth_valid_mask = mit->second;
                if (auto nmit = clip_native_valid_masks.find(k.clip_id);
                    nmit != clip_native_valid_masks.end() && nmit->second.is_valid()) {
                    c.native_valid_mask = nmit->second;
                }

                if (!camera_image_directory.empty()) {
                    auto cit = camera_images.find(c.id);
                    if (cit == camera_images.end()) {
                        core::Tensor pixels;
                        if (auto pkf = pending_kf_full_frames.find(k.timestamp);
                            pkf != pending_kf_full_frames.end() && pkf->second.is_valid()) {
                            pixels = std::move(pkf->second);
                            pending_kf_full_frames.erase(pkf);
                            full_frames.erase(k.timestamp);
                        } else if (auto ff = full_frames.find(k.timestamp);
                                   ff != full_frames.end() && ff->second.is_valid()) {
                            pixels = std::move(ff->second);
                            full_frames.erase(ff);
                        } else if (auto th = thumbnails.find(k.timestamp);
                                   th != thumbnails.end() && th->second.is_valid()) {
                            pixels = th->second;
                        }
                        if (pixels.is_valid()) {
                            const int w = int(pixels.shape()[1]);
                            const int h = int(pixels.shape()[0]);
                            const auto path = state.video_count > 1
                                                  ? (camera_image_directory /
                                                     std::format("clip{:02}_frame_{:012}.jpg", c.source_video_index, std::llround(c.timestamp * 1e6)))
                                                  : (camera_image_directory /
                                                     std::format("frame_{:012}.jpg", std::llround(c.timestamp * 1e6)));
                            if (jpeg_thread.joinable()) {
                                enqueueJpeg(c.id, path, std::move(pixels));
                            } else {
                                jpeg_encodes.fetch_add(1, std::memory_order_relaxed);
                                core::save_image_u8(path, pixels, 92);
                                camera_images_written.fetch_add(1, std::memory_order_relaxed);
                                persisted_ids.insert(c.id);
                                std::lock_guard lock(jpeg_mutex);
                                saved_camera_image_ids.insert(c.id);
                            }
                            cit = camera_images.insert_or_assign(c.id, SavedCameraImage{path, w, h}).first;
                        }
                    }
                    if (cit != camera_images.end()) {
                        c.image_path = cit->second.path;
                        c.image_width = cit->second.width;
                        c.image_height = cit->second.height;
                        // Evict raw RGB from RAM once the JPEG is flushed to disk (keep active match-preview ref).
                        if (persisted_ids.contains(c.id)) {
                            c.image_rgb = {};
                            if (live_ref.ref_keyframe_id != c.id &&
                                std::abs(c.timestamp - live_ref.ref_timestamp) > 1e-6) {
                                thumbnails.erase(c.timestamp);
                            }
                        }
                    }
                }
                mono_camera_cache[k.id] = std::move(c);
            }
            bool evicted_any_rgb = false;
            if (!camera_image_directory.empty() && !newly_persisted_ids.empty()) {
                for (const uint32_t saved_id : newly_persisted_ids) {
                    if (auto mit = mono_camera_cache.find(saved_id); mit != mono_camera_cache.end()) {
                        if (mit->second.image_rgb.is_valid()) {
                            mit->second.image_rgb = {};
                            evicted_any_rgb = true;
                        }
                        if (live_ref.ref_keyframe_id != saved_id &&
                            std::abs(mit->second.timestamp - live_ref.ref_timestamp) > 1e-6) {
                            thumbnails.erase(mit->second.timestamp);
                        }
                    }
                }
            }
            if (!camera_image_directory.empty()) {
                state.camera_images_written = camera_images_written.load(std::memory_order_relaxed);
                state.jpeg_encodes = jpeg_encodes.load(std::memory_order_relaxed);
                state.jpeg_failures = jpeg_failures.load(std::memory_order_relaxed);
            }
            state.jpeg_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - jpeg_start)
                                .count();

            // Refresh state.cameras only when keyframes actually changed (or on complete sync).
            const bool cameras_changed = complete || !kfs.empty() || !removed_kfs.empty() || evicted_any_rgb || state.cameras.empty();
            if (cameras_changed) {
                state.cameras.clear();
                state.cameras.reserve(mono_camera_cache.size() + 1);
                for (const auto& [id, cam] : mono_camera_cache)
                    state.cameras.push_back(cam);
                if (curr.pose_valid)
                    state.cameras.push_back(makeCameraSample(curr.pose_cw, state.timestamp, UINT32_MAX));
            } else if (curr.pose_valid) {
                auto live_cam = makeCameraSample(curr.pose_cw, state.timestamp, UINT32_MAX);
                if (!state.cameras.empty() && state.cameras.back().id == UINT32_MAX)
                    state.cameras.back() = std::move(live_cam);
                else
                    state.cameras.push_back(std::move(live_cam));
            }
            state.keyframes = mono_camera_cache.size();

            // Build or incrementally append mono observation provenance links for DepthProcessor scale graph.
            auto lens_jacobian = [&](uint32_t kf_id, uint32_t obs_idx, uint8_t cam_idx,
                                     const Eigen::Vector3d& bearing) -> const glm::dmat2* {
                const uint64_t key = (uint64_t(kf_id) << 32) | obs_idx;
                auto cached = rectification_jacobians.find(key);
                if (cached == rectification_jacobians.end()) {
                    const Calibration& cal = camera.isRig() ? calibration : camera.monoCalibration(cam_idx);
                    const auto raw = cal.project({bearing.x(), bearing.y(), bearing.z()});
                    if (!raw)
                        return nullptr;
                    glm::dmat2 J(0.0);
                    for (int axis = 0; axis < 2; ++axis) {
                        glm::dvec2 off(0.0);
                        off[axis] = 0.5;
                        const auto lo = cal.bearing(*raw - off);
                        const auto hi = cal.bearing(*raw + off);
                        if (!lo || !hi || lo->z <= 1e-6 || hi->z <= 1e-6)
                            return nullptr;
                        J[axis] = glm::dvec2(cal.fx * (hi->x / hi->z - lo->x / lo->z),
                                             cal.fy * (hi->y / hi->z - lo->y / lo->z));
                    }
                    cached = rectification_jacobians.emplace(key, J).first;
                }
                return &cached->second;
            };

            if (complete) {
                state.observation_links.clear();
                state.observation_links.reserve(prov.size());
                std::erase_if(rectification_jacobians,
                              [&](const auto& e) { return !mono_camera_cache.contains(uint32_t(e.first >> 32)); });
            } else if (!removed_kfs.empty()) {
                std::unordered_set<uint32_t> removed_set(removed_kfs.begin(), removed_kfs.end());
                std::erase_if(state.observation_links, [&](const ObservationLink& l) {
                    return removed_set.contains(l.keyframe_a) || removed_set.contains(l.keyframe_b);
                });
                std::erase_if(rectification_jacobians,
                              [&](const auto& e) { return removed_set.contains(uint32_t(e.first >> 32)); });
            }
            if (!prov.empty()) {
                state.observation_links.reserve(state.observation_links.size() + prov.size());
                for (const auto& entry : prov) {
                    const auto& rec = entry.rec;
                    const auto* ja_ptr = lens_jacobian(rec.kf_a, rec.obs_a, entry.cam_idx_a, entry.bearing_a);
                    if (!ja_ptr)
                        continue;
                    const glm::dmat2 ja = *ja_ptr;
                    const auto* jb_ptr = lens_jacobian(rec.kf_b, rec.obs_b, entry.cam_idx_b, entry.bearing_b);
                    if (!jb_ptr)
                        continue;
                    const glm::dmat2 jb = *jb_ptr;
                    ObservationLink link;
                    link.observation_id = rec.observation_id;
                    link.track_id = rec.chain_id;
                    link.chain_id_a = rec.chain_id;
                    link.chain_id_b = rec.chain_id;
                    link.keyframe_a = rec.kf_a;
                    link.keyframe_b = rec.kf_b;
                    link.keypoint_a = rec.obs_a;
                    link.keypoint_b = rec.obs_b;
                    link.origin = rec.origin == engine::LinkOrigin::Loop            ? ObservationOrigin::Loop
                                  : rec.origin == engine::LinkOrigin::LocalGeometry ? ObservationOrigin::LocalGeometry
                                                                                    : ObservationOrigin::Sequential;
                    link.image_sigma_px = 0.5f * (rec.sigma_a + rec.sigma_b);
                    const auto cov_proxy = [](const glm::dmat2& J, double sigma) {
                        const double v = std::max(0.0625, sigma * sigma);
                        return v * J * glm::transpose(J);
                    };
                    link.endpoint_covariance_a = cov_proxy(ja, rec.sigma_a);
                    link.endpoint_covariance_b = cov_proxy(jb, rec.sigma_b);
                    link.rectified_covariance = 0.5 * (link.endpoint_covariance_a + link.endpoint_covariance_b);
                    const double rv = 0.5 * (link.rectified_covariance[0][0] + link.rectified_covariance[1][1]);
                    if (!std::isfinite(rv))
                        continue;
                    link.empirical_weight = float(1.0 / std::sqrt(std::max(1.0, rv)));
                    state.observation_links.push_back(link);
                }
            }

            // Incremental persistent trajectory history (avoids O(T) copies on live ticks and Snapshot clones).
            if (complete || !traj.empty()) {
                auto history = (!complete && state.trajectory_history)
                                   ? std::make_shared<RevisionedBuffer<TrackedCameraPose>>(*state.trajectory_history)
                                   : std::make_shared<RevisionedBuffer<TrackedCameraPose>>();
                if (complete)
                    mono_has_prev_traj = false;
                const uint64_t traj_rev = std::max<uint64_t>(1, state.bulk_revision);
                for (const auto& tp : traj) {
                    const auto sample = makeCameraSample(tp.pose_cw, tp.timestamp, uint32_t(tp.frame_id));
                    bool starts_seg = tp.starts_segment;
                    if (!complete && tp.traj_index < prev_traj_size) {
                        if (const auto* old = history->find(tp.frame_id))
                            starts_seg = old->starts_segment;
                    } else {
                        if (!mono_has_prev_traj || tp.frame_id != mono_prev_traj_fid + 1 || tp.clip_id != mono_prev_traj_clip)
                            starts_seg = true;
                        mono_prev_traj_fid = tp.frame_id;
                        mono_prev_traj_clip = tp.clip_id;
                        mono_has_prev_traj = true;
                    }
                    TrackedCameraPose tcp;
                    tcp.id = sample.id;
                    tcp.timestamp = sample.timestamp;
                    tcp.rotation = sample.rotation;
                    tcp.center = sample.center;
                    tcp.starts_segment = starts_seg;
                    tcp.source_video_index = tp.clip_id;
                    tcp.source_local_timestamp = tp.source_local_timestamp;
                    tcp.source_pts = tp.source_pts;
                    tcp.source_image_width = tp.source_image_width;
                    tcp.source_image_height = tp.source_image_height;
                    tcp.source_display_rotation = tp.display_rotation;
                    tcp.sharpness = tp.sharpness;
                    tcp.source_image_path = tp.source_image_path;
                    tcp.source_mask_path = tp.source_mask_path;
                    if (tp.kinematics.has_omega_rig) {
                        tcp.omega_camera = {
                            tp.kinematics.omega_rig.x(), tp.kinematics.omega_rig.y(), tp.kinematics.omega_rig.z()};
                        tcp.has_omega_camera = true;
                        tcp.omega_from_gyro = tp.kinematics.omega_from_gyro;
                    }
                    if (tp.kinematics.has_velocity_world) {
                        const Eigen::Vector3d v_cam = tp.pose_cw.R * tp.kinematics.velocity_world;
                        if (v_cam.allFinite()) {
                            tcp.velocity_camera = {v_cam.x(), v_cam.y(), v_cam.z()};
                            tcp.has_velocity_camera = true;
                        }
                    }
                    history->upsert(tp.frame_id, std::move(tcp), traj_rev);
                }
                state.trajectory.clear();
                state.trajectory_history = std::move(history);
            }

            // Prune stale non-keyframe thumbnails, masks, and orphaned pending keyframe full-frames.
            const double prune_cutoff = state.timestamp - std::max(2.0, bulk_publish_interval * 2.0);
            if ((!thumbnails.empty() && thumbnails.begin()->first < prune_cutoff) ||
                (!full_masks.empty() && full_masks.begin()->first < prune_cutoff) ||
                (!pending_kf_full_frames.empty() && pending_kf_full_frames.begin()->first < prune_cutoff)) {
                std::set<double> retained_times;
                for (const auto& [id, cam] : mono_camera_cache)
                    retained_times.insert(cam.timestamp);
                for (auto it = thumbnails.begin(); it != thumbnails.end() && it->first < prune_cutoff;) {
                    if (!retained_times.contains(it->first))
                        it = thumbnails.erase(it);
                    else
                        ++it;
                }
                for (auto it = full_masks.begin(); it != full_masks.end() && it->first < prune_cutoff;) {
                    if (!retained_times.contains(it->first))
                        it = full_masks.erase(it);
                    else
                        ++it;
                }
                for (auto it = pending_kf_full_frames.begin();
                     it != pending_kf_full_frames.end() && it->first < prune_cutoff;) {
                    if (!retained_times.contains(it->first))
                        it = pending_kf_full_frames.erase(it);
                    else
                        ++it;
                }
            }

            // Re-estimate gravity only on finalization, map reset/warp, or low-cadence periodic refresh.
            const double since_gravity =
                last_mono_gravity_estimate == std::chrono::steady_clock::time_point{}
                    ? std::numeric_limits<double>::infinity()
                    : std::chrono::duration<double>(now - last_mono_gravity_estimate).count();
            const bool gravity_due = force_bulk || complete ||
                                     (!state.gravity_alignment.available && since_gravity >= 1.0) ||
                                     since_gravity >= 3.0;
            if (gravity_due) {
                last_mono_gravity_estimate = now;
                const auto traj_samples = state.trajectorySamples();
                auto imu_est = gravity.estimate(traj_samples);
                imu_est.stabilized_imu = gravity_is_stabilized;
                if (imu_est.available && (!imu_est.stabilized_imu || state.gravity_alignment.source != GravitySource::VisualNormals)) {
                    state.gravity_alignment = imu_est;
                } else if (engine && engine->lastGpsMetricReport().rescaled &&
                           engine->lastGpsMetricReport().has_enu_orientation) {
                    const auto& greport = engine->lastGpsMetricReport();
                    glm::dmat3 R_enu(1.0);
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            R_enu[c][r] = greport.R_map_from_enu(r, c);
                    const auto gps_grav = makeGpsEnuAlignment(R_enu, greport.inliers, greport.median_err_m);
                    if (gps_grav.available)
                        state.gravity_alignment = gps_grav;
                } else if (state.gravity_alignment.source != GravitySource::VisualNormals &&
                           state.gravity_alignment.source != GravitySource::Gps) {
                    const auto visual = estimateVisualGravityFromPoses(traj_samples, nullptr, 0, state.display_rotation);
                    if (visual.available) {
                        // Pruning can leave fewer poses than the live estimate used. At finalization,
                        // let the full retained trajectory replace it if the directions still agree.
                        const bool final_trajectory = force_bulk &&
                                                      state.gravity_alignment.source == GravitySource::VisualTrajectory &&
                                                      visual.samples == traj_samples.size();
                        const bool accept_visual =
                            !state.gravity_alignment.available ||
                            ((final_trajectory || visual.samples >= state.gravity_alignment.samples) &&
                             glm::dot(visual.down_map, state.gravity_alignment.down_map) > 0.85);
                        if (accept_visual)
                            state.gravity_alignment = visual;
                    }
                }
            }
        }
    };

    Tracker::Tracker(const Calibration& calibration, const Options& options, std::stop_token stop,
                     const RecordingMetadata* metadata)
        : impl_(std::make_unique<Impl>(calibration, options, stop, std::vector<rig::RigFrontendOptions>{}, 0, metadata)) {}

    Tracker::Tracker(const rig::RigFrontendOptions& cameras, const Options& options, std::stop_token stop,
                     const RecordingMetadata& metadata)
        : impl_(std::make_unique<Impl>(Calibration{}, options, stop, std::vector<rig::RigFrontendOptions>{cameras}, 0,
                                       &metadata)) {}

    Tracker::Tracker(const std::vector<rig::RigFrontendOptions>& rig_bodies, const uint8_t initial_body_index,
                     const Options& options, std::stop_token stop, const RecordingMetadata& metadata)
        : impl_(std::make_unique<Impl>(Calibration{}, options, stop, rig_bodies, initial_body_index, &metadata)) {}

    Tracker::~Tracker() = default;

    const std::vector<DisplayPoint>& Tracker::imagePoints() const { return impl_->image_points; }

    void Tracker::cacheRigPreview(const double timestamp, const unsigned sensor, const core::Tensor& preview_rgb) {
        if (sensor >= 2 || !preview_rgb.is_valid())
            return;
        auto& cache = impl_->rig_thumbnails[sensor];
        cache[timestamp] = preview_rgb;
        if (cache.size() > 32) {
            // Retain recent thumbnails while keeping the active match-preview keyframe warm.
            const auto live = impl_->engine->liveMatches();
            for (auto it = cache.begin(); it != cache.end() && cache.size() > 24;) {
                const bool is_live_ref =
                    live.ref_keyframe_id != 0 && std::abs(it->first - live.ref_timestamp) < 0.08;
                if (!is_live_ref && it->first < timestamp - 1.5)
                    it = cache.erase(it);
                else
                    ++it;
            }
            while (cache.size() > 32)
                cache.erase(cache.begin());
        }
    }

    MatchPreviewInput Tracker::matchPreviewInput(const unsigned sensor) const {
        MatchPreviewInput out;
        const bool multi_body_rig = impl_->camera.rigBodyCount() > 1;
        const unsigned engine_sensor =
            multi_body_rig ? (unsigned(impl_->active_rig_body_index) * 2u + sensor) : sensor;
        if ((multi_body_rig && sensor >= 2) || engine_sensor >= impl_->camera.sensorCount())
            return out;
        const auto live = impl_->engine->liveMatches();
        out.ref_keyframe_id = live.ref_keyframe_id;
        unsigned cam_s = impl_->camera.isRig() ? engine_sensor : unsigned(impl_->active_mono_camera_index);
        if (live.ref_keyframe_id != 0 && (!impl_->camera.isRig() || multi_body_rig)) {
            std::lock_guard lock(impl_->engine->map().mutex);
            if (const auto ref_kf = impl_->engine->map().getKeyframe(live.ref_keyframe_id)) {
                if (multi_body_rig) {
                    const unsigned ref_s = unsigned(ref_kf->mono_camera_index) * 2u + sensor;
                    if (ref_s < impl_->camera.sensorCount())
                        cam_s = ref_s;
                } else {
                    cam_s = unsigned(ref_kf->mono_camera_index);
                }
            }
        }
        out.ref_width = impl_->camera.width(cam_s);
        out.ref_height = impl_->camera.height(cam_s);
        if (impl_->camera.isRig()) {
            const unsigned thumb_slot = sensor < 2 ? sensor : 0u;
            const auto& cache = impl_->rig_thumbnails[thumb_slot];
            if (auto it = cache.find(live.ref_timestamp); it != cache.end())
                out.ref_rgb = it->second;
            else if (!cache.empty()) {
                auto lb = cache.lower_bound(live.ref_timestamp);
                if (lb != cache.end() && std::abs(lb->first - live.ref_timestamp) < 0.08)
                    out.ref_rgb = lb->second;
                else if (lb != cache.begin() && std::abs(std::prev(lb)->first - live.ref_timestamp) < 0.08)
                    out.ref_rgb = std::prev(lb)->second;
            }
        } else {
            if (auto it = impl_->thumbnails.find(live.ref_timestamp); it != impl_->thumbnails.end())
                out.ref_rgb = it->second;
        }
        out.matches.reserve(live.pairs.size());
        for (const auto& p : live.pairs) {
            if (impl_->camera.isRig() && p.sensor != engine_sensor)
                continue;
            const uint8_t display_sensor = multi_body_rig ? uint8_t(sensor) : p.sensor;
            out.matches.push_back({{p.ref_x, p.ref_y}, {p.curr_x, p.curr_y}, display_sensor, p.inlier, p.depth});
        }
        return out;
    }

    uint8_t Tracker::beginNewClip(const uint32_t clip_id, const Calibration* mono_calibration,
                                  const double time_offset, const RecordingMetadata* rig_metadata,
                                  const uint8_t rig_body_index) {
        auto& p = *impl_;
        const uint8_t mono_idx = p.engine->beginNewClip(clip_id, mono_calibration);
        p.active_clip_id = clip_id;
        p.active_mono_camera_index = mono_idx;
        if (!p.rig_bodies.empty()) {
            p.active_rig_body_index =
                static_cast<uint8_t>(std::min<size_t>(rig_body_index, p.rig_bodies.size() - 1));
            p.rig_options = p.rig_bodies[p.active_rig_body_index];
        }
        p.camera = p.engine->camera();
        if (!p.camera.isRig()) {
            p.calibration = p.camera.monoCalibration(mono_idx);
        }
        p.motion.resetForClip(time_offset, rig_metadata, p.rig_options ? &*p.rig_options : nullptr);
        if (const double readout_hint = extractSensorReadoutHint(rig_metadata); readout_hint > 0.0)
            p.engine->setSensorReadoutHint(readout_hint);
        p.seedGpmfGravity(rig_metadata, time_offset);
        p.resetKltClipState();
        p.sky_tracker.resetForClip();
        return mono_idx;
    }

    bool Tracker::shouldSkipEagerPrepare() const {
        return impl_->skip_eager_prepare.load(std::memory_order_acquire);
    }

    bool Tracker::isTrackingConfidently() const {
        return impl_->engine && impl_->engine->isTrackingConfidently();
    }

    Tracker::KltDiagnostics Tracker::kltDiagnostics() const {
        const auto& p = *impl_;
        return {
            p.klt_enabled,
            p.klt_clip_disabled,
            p.klt_cooldown_remaining,
            p.klt_consecutive_failures,
            p.klt_failed_probes,
            p.klt_clip_accepted,
            p.klt_frames_total,
            p.sift_frames_total,
            p.klt_fail_seed,
            p.klt_fail_low_track,
            p.klt_fail_pose,
            p.klt_fail_kf_due,
            p.klt_fail_warp,
        };
    }

    void Tracker::setApertureMasks(const uint32_t clip_id, core::Tensor tracking_mask, core::Tensor native_mask) {
        if (tracking_mask.is_valid()) {
            impl_->clip_eroded_aperture_masks[clip_id] = erodeBinaryMaskU8(tracking_mask, 7);
            impl_->clip_tracking_aperture_masks[clip_id] = std::move(tracking_mask);
        } else {
            impl_->clip_tracking_aperture_masks.erase(clip_id);
            impl_->clip_eroded_aperture_masks.erase(clip_id);
        }
        if (native_mask.is_valid())
            impl_->clip_native_valid_masks[clip_id] = std::move(native_mask);
        else
            impl_->clip_native_valid_masks.erase(clip_id);
    }

    const std::vector<LoopClosureReceipt>& Tracker::loopClosureReceipts() const {
        const auto raw = impl_->engine->loopReceipts();
        impl_->loop_receipts.clear();
        impl_->loop_receipts.reserve(raw.size());
        for (const auto& r : raw) {
            impl_->loop_receipts.push_back({
                r.closure_serial,
                r.applied,
                r.current_keyframe_id,
                r.candidate_keyframe_id,
                r.current_timestamp,
                r.candidate_timestamp,
                r.raw_matches,
                r.optimized_inliers,
                r.final_projection_matches,
                r.candidate_to_current_scale,
                r.candidate_to_current_rotation,
                r.candidate_to_current_translation,
            });
        }
        return impl_->loop_receipts;
    }

    std::shared_ptr<PreparedSlamFeatures> Tracker::prepare(const VideoFrame& frame) {
        auto& p = *impl_;
        auto prepared = std::make_shared<PreparedSlamFeatures>();
        prepared->timestamp = frame.timestamp;
        prepared->feature_started = std::chrono::steady_clock::now();
        {
            std::lock_guard lock(p.extractor_mutex);
            p.extractor->extract(frame.rgb, prepared->keypoints, prepared->descriptors, p.canonical_features);
        }
        prepared->feature_ready = std::chrono::steady_clock::now();
        return prepared;
    }

    void Tracker::process(const VideoFrame& frame, Snapshot& state,
                          const std::shared_ptr<PreparedSlamFeatures>& prepared) {
        auto& p = *impl_;
        state.map_lock_wait_ms = 0.0;
        state.jpeg_ms = 0.0;
        if (frame.gravity_down_optical) {
            p.gravity.down_camera[frame.timestamp] = *frame.gravity_down_optical;
            p.gravity_is_stabilized = frame.attitude_is_stabilized;
            p.gravity.source = frame.attitude_is_gimbal       ? "DJI gimbal attitude; reference down +Z"
                               : frame.attitude_is_stabilized ? "DJI stabilized frame q9; reference down +Z"
                                                              : "DJI frame q9; reference down +Z";
        }

        // Synchronize active clip camera intrinsics metadata (first frame or after clip switch).
        if (state.image_width != p.calibration.width || state.image_height != p.calibration.height ||
            std::abs(state.fx - p.calibration.fx) > 1e-6 || std::abs(state.fy - p.calibration.fy) > 1e-6) {
            state.image_width = p.calibration.width;
            state.image_height = p.calibration.height;
            state.fx = p.calibration.fx;
            state.fy = p.calibration.fy;
            state.cx = p.calibration.cx;
            state.cy = p.calibration.cy;
            state.fisheye = p.calibration.model == Calibration::Model::Fisheye;
            state.radial_distortion = p.calibration.k;
            state.tangential_distortion = {p.calibration.p1, p.calibration.p2};
            state.lens_count = 1;
        }

        const uint8_t cam_idx = p.active_mono_camera_index;
        const Calibration& active_cal = p.camera.monoCalibration(cam_idx);

        // Prepare pre-eroded aperture & user mask pointers once so both KLT and SIFT paths share
        // identical mask rejection with O(1) lookup on static masks.
        const uint8_t* mask_ptr = nullptr;
        bool mask_pre_eroded = false;
        int mask_w = 0, mask_h = 0;
        if (frame.mask.is_valid() && frame.mask.device() == core::Device::CPU &&
            frame.mask.dtype() == core::DataType::UInt8 && frame.mask.ndim() == 2 &&
            frame.mask.shape()[0] > 0 && frame.mask.shape()[1] > 0) {
            const bool same_static_mask =
                p.mono_mask_cache.source_ref.is_valid() &&
                p.mono_mask_cache.source_ref.ptr<uint8_t>() == frame.mask.ptr<uint8_t>() &&
                p.mono_mask_cache.source_ref.shape() == frame.mask.shape();
            if (same_static_mask) {
                if (!p.mono_mask_cache.eroded.is_valid())
                    p.mono_mask_cache.eroded = erodeBinaryMaskU8(frame.mask, 7);
                mask_ptr = p.mono_mask_cache.eroded.ptr<uint8_t>();
                mask_pre_eroded = true;
            } else {
                p.mono_mask_cache.source_ref = frame.mask;
                p.mono_mask_cache.eroded = {};
                mask_ptr = frame.mask.ptr<uint8_t>();
            }
            mask_h = int(frame.mask.shape()[0]);
            mask_w = int(frame.mask.shape()[1]);
        }
        const uint8_t* aperture_ptr = nullptr;
        bool aperture_pre_eroded = false;
        int aperture_w = 0, aperture_h = 0;
        if (const auto eit = p.clip_eroded_aperture_masks.find(frame.source_video_index);
            eit != p.clip_eroded_aperture_masks.end() && eit->second.is_valid() &&
            eit->second.device() == core::Device::CPU && eit->second.dtype() == core::DataType::UInt8 &&
            eit->second.ndim() == 2 && eit->second.shape()[0] > 0 && eit->second.shape()[1] > 0) {
            aperture_ptr = eit->second.ptr<uint8_t>();
            aperture_pre_eroded = true;
            aperture_h = int(eit->second.shape()[0]);
            aperture_w = int(eit->second.shape()[1]);
        } else if (const auto ait = p.clip_tracking_aperture_masks.find(frame.source_video_index);
                   ait != p.clip_tracking_aperture_masks.end() && ait->second.is_valid() &&
                   ait->second.device() == core::Device::CPU && ait->second.dtype() == core::DataType::UInt8 &&
                   ait->second.ndim() == 2 && ait->second.shape()[0] > 0 && ait->second.shape()[1] > 0) {
            aperture_ptr = ait->second.ptr<uint8_t>();
            aperture_h = int(ait->second.shape()[0]);
            aperture_w = int(ait->second.shape()[1]);
        }
        const auto pixel_clear_of_masks = [&](const Eigen::Vector2d& px) -> bool {
            if (aperture_ptr && active_cal.width > 0 && active_cal.height > 0) {
                const int ax = int(std::lround((px.x() + 0.5) * double(aperture_w) / double(active_cal.width) - 0.5));
                const int ay = int(std::lround((px.y() + 0.5) * double(aperture_h) / double(active_cal.height) - 0.5));
                const bool clear =
                    aperture_pre_eroded
                        ? (ax >= 0 && ay >= 0 && ax < aperture_w && ay < aperture_h &&
                           aperture_ptr[static_cast<size_t>(ay) * static_cast<size_t>(aperture_w) +
                                        static_cast<size_t>(ax)] != 0)
                        : maskSquareClear(aperture_ptr, aperture_w, aperture_h, ax, ay, 7);
                if (!clear) {
                    ++state.masked_keypoints_rejected;
                    return false;
                }
            }
            if (mask_ptr && active_cal.width > 0 && active_cal.height > 0) {
                const int mx = int(std::lround((px.x() + 0.5) * double(mask_w) / double(active_cal.width) - 0.5));
                const int my = int(std::lround((px.y() + 0.5) * double(mask_h) / double(active_cal.height) - 0.5));
                const bool clear =
                    mask_pre_eroded
                        ? (mx >= 0 && my >= 0 && mx < mask_w && my < mask_h &&
                           mask_ptr[static_cast<size_t>(my) * static_cast<size_t>(mask_w) +
                                    static_cast<size_t>(mx)] != 0)
                        : maskSquareClear(mask_ptr, mask_w, mask_h, mx, my, 7);
                if (!clear) {
                    ++state.masked_keypoints_rejected;
                    return false;
                }
            }
            return true;
        };

        // Hybrid CUDA fused SE(2) KLT fast-path for monocular non-keyframes:
        // skips PopSIFT, CPU thumbnail readback, and local-map descriptor search on video streams
        // and >=1280px image sequences while keeping overlapped PopSIFT active on low-res sequences
        // (and auto-disabling on unordered high-res photo folders via the adaptive circuit breaker).
        const bool is_image_seq = !frame.source_image_path.empty();
        const bool low_res_image_seq = is_image_seq && std::max(active_cal.width, active_cal.height) < 1280;
        const bool klt_capable =
            p.klt_enabled && p.rig_bodies.empty() && !low_res_image_seq &&
            frame.rgb.is_valid() &&
            frame.rgb.ndim() == 3 && frame.rgb.shape()[2] == 3 && frame.rgb.dtype() == core::DataType::UInt8 &&
            frame.rgb.shape()[0] >= 32 && frame.rgb.shape()[1] >= 32 &&
            int(frame.rgb.shape()[1]) == active_cal.width && int(frame.rgb.shape()[0]) == active_cal.height;
        const bool klt_allowed = klt_capable && !p.klt_clip_disabled && p.klt_cooldown_remaining == 0;
        bool curr_pyr_built = false;
        bool entered_cooldown_this_frame = false;
        bool klt_hit_kf_due_this_frame = false;
        double rejected_klt_ms = 0.0;
        float cached_sharpness = -1.0f;
        auto record_klt_tracking_failure = [&]() {
            ++p.klt_consecutive_failures;
            ++p.klt_probe_failures;
            p.klt_recent_mask = ((p.klt_recent_mask << 1) | 1u) & 0x3FFu;
            if (p.klt_recent_count < 10)
                ++p.klt_recent_count;
            const size_t recent_fails = static_cast<size_t>(std::popcount(p.klt_recent_mask));
            const bool high_fail_rate =
                p.klt_clip_accepted == 0 ||
                (p.klt_recent_count > 0 && recent_fails * 10 > p.klt_recent_count * 7);
            const bool thrashing_window =
                p.klt_recent_count >= 10 && recent_fails * 10 >= p.klt_recent_count * 4;
            if ((p.klt_probe_failures >= 3 && high_fail_rate) || thrashing_window) {
                if (p.klt_clip_accepted == 0)
                    ++p.klt_failed_probes;
                if (p.klt_cooldowns_entered > 0 && is_image_seq &&
                    (p.klt_consecutive_failures >= 6 ||
                     (p.klt_failed_probes >= 2 && p.klt_clip_accepted == 0))) {
                    p.klt_clip_disabled = true;
                    p.klt_cooldown_remaining = 0;
                    p.klt_probe_failures = 0;
                    LOG_INFO("Adaptive KLT disabled for image-sequence clip {} after {} consecutive tracking failures",
                             frame.source_video_index, p.klt_consecutive_failures);
                } else {
                    ++p.klt_cooldowns_entered;
                    p.klt_cooldown_remaining = 25;
                    p.klt_probe_failures = 0;
                    p.klt_recent_mask = 0;
                    p.klt_recent_count = 0;
                    entered_cooldown_this_frame = true;
                }
            }
        };
        const bool allow_klt_over_prepared = !prepared || p.ordered_offline_reconstruction || is_image_seq;
        if (klt_allowed && !allow_klt_over_prepared && p.klt_prev_valid)
            ++p.klt_skip_prepared;
        if (klt_allowed && allow_klt_over_prepared && p.klt_prev_valid && p.klt_streak < 15 &&
            p.engine->canUseKltNonKeyframe(frame.source_video_index, cam_idx)) {
            const auto klt_begin = std::chrono::steady_clock::now();
            const auto fmotion = p.motion.frame(frame.timestamp, frame.orientation, frame.gps_position_enu,
                                                frame.attitude_is_gimbal, frame.attitude_is_stabilized);
            engine::SlamEngine::KltSeedContext seed;
            if (!p.engine->prepareKltSeed(frame.source_video_index, cam_idx, frame.timestamp, fmotion, seed, 384)) {
                ++p.klt_fail_seed;
                record_klt_tracking_failure();
            } else {
                if (!p.klt_workspace)
                    p.klt_workspace = std::make_unique<cuda::KltSe2Workspace>();
                const bool async_pyr =
                    (frame.rgb.device() != core::Device::CUDA) || frame.rgb.is_contiguous();
                cuda::buildGrayPyramidU8(frame.rgb, p.klt_curr_pyr, p.klt_workspace->stream(),
                                         /*sync=*/!async_pyr, p.klt_workspace.get());
                struct PyrSyncGuard {
                    cudaStream_t stream = nullptr;
                    bool armed = false;
                    ~PyrSyncGuard() {
                        if (armed && stream)
                            (void)cudaStreamSynchronize(stream);
                    }
                } pyr_sync_guard{p.klt_workspace->stream(),
                                 frame.rgb.device() == core::Device::CUDA && async_pyr};
                curr_pyr_built = true;
                if (p.klt_curr_pyr.width == p.klt_prev_pyr.width &&
                    p.klt_curr_pyr.height == p.klt_prev_pyr.height) {
                    const uint64_t cur_warp = p.engine->mapWarpEpoch();
                    if (cur_warp != p.last_sky_warp_epoch) {
                        p.sky_tracker.invalidateAllReferences();
                        p.last_sky_warp_epoch = cur_warp;
                    }
                    // Filter predicted KLT seeds BEFORE GPU launch so sky seeds are never tracked
                    // and commitKltFrame() evaluates inlier ratio against the surviving non-sky seed count.
                    size_t klt_sky_rejected = 0;
                    if (p.sky_tracker.hasActiveSkyMask(0) && !seed.points.empty()) {
                        std::vector<Eigen::Vector3d> seed_bearings;
                        std::vector<size_t> seed_indices;
                        seed_bearings.reserve(seed.points.size());
                        seed_indices.reserve(seed.points.size());
                        for (size_t si = 0; si < seed.points.size(); ++si) {
                            if (const auto b = p.camera.unprojectSensor(cam_idx, seed.points[si].init_pixel)) {
                                seed_bearings.push_back(*b);
                                seed_indices.push_back(si);
                            }
                        }
                        if (!seed_bearings.empty()) {
                            const auto sky_res = p.sky_tracker.filterBearings(
                                0, seed_bearings, seed.predicted_pose.R, p.camera, cam_idx);
                            if (sky_res.rejected_count > 0 && !sky_res.fallback_triggered) {
                                std::vector<uint8_t> keep_seed(seed.points.size(), 1);
                                for (size_t bi = 0; bi < seed_indices.size(); ++bi)
                                    keep_seed[seed_indices[bi]] = sky_res.keep[bi];
                                std::vector<engine::SlamEngine::KltSeedPoint> kept_seeds;
                                kept_seeds.reserve(seed.points.size() - sky_res.rejected_count);
                                for (size_t si = 0; si < seed.points.size(); ++si) {
                                    if (keep_seed[si])
                                        kept_seeds.push_back(seed.points[si]);
                                }
                                if (kept_seeds.size() >= 24) {
                                    seed.points = std::move(kept_seeds);
                                    klt_sky_rejected = sky_res.rejected_count;
                                }
                            }
                        }
                    }

                    std::vector<cuda::KltPointInput> klt_in;
                    klt_in.reserve(seed.points.size());
                    for (const auto& sp : seed.points) {
                        klt_in.push_back({static_cast<float>(sp.prev_pixel.x()), static_cast<float>(sp.prev_pixel.y()),
                                          static_cast<float>(sp.init_pixel.x()), static_cast<float>(sp.init_pixel.y()),
                                          sp.init_theta});
                    }
                    std::vector<cuda::KltPointResult> klt_out;
                    cuda::KltSe2Options klt_opts;
                    klt_opts.max_iterations = 5;
                    klt_opts.exit_step_px = 0.05f;
                    klt_opts.max_fb_err_px = seed.max_fb_err_px;
                    klt_opts.max_pyramid_level =
                        (seed.use_coarse_level || p.klt_consecutive_failures > 0) ? 3 : 2;
                    cuda::trackKltSe2ForwardBackward(p.klt_prev_pyr, p.klt_curr_pyr, klt_in, klt_out, klt_opts,
                                                     p.klt_workspace.get());
                    pyr_sync_guard.armed = false;
                    const auto klt_done = std::chrono::steady_clock::now();

                    const size_t masked_before_klt = state.masked_keypoints_rejected;
                    std::vector<engine::SlamEngine::KltTrackedObservation> tracked_obs;
                    tracked_obs.reserve(klt_out.size());
                    for (size_t i = 0; i < klt_out.size(); ++i) {
                        if (!klt_out[i].valid)
                            continue;
                        const Eigen::Vector2d px(klt_out[i].x, klt_out[i].y);
                        if (!pixel_clear_of_masks(px))
                            continue;
                        tracked_obs.push_back({i, px});
                    }

                    engine::FrameData klt_fdata;
                    klt_fdata.frame_id = state.frames;
                    klt_fdata.clip_id = frame.source_video_index;
                    klt_fdata.mono_camera_index = cam_idx;
                    klt_fdata.timestamp = frame.timestamp;
                    klt_fdata.source_local_timestamp =
                        !frame.source_video_path.empty() ? frame.source_local_timestamp : frame.timestamp;
                    klt_fdata.source_pts = frame.source_pts;
                    klt_fdata.source_video_path = frame.source_video_path;
                    klt_fdata.video_stream_index = frame.source_stream_index;
                    klt_fdata.source_image_path = frame.source_image_path;
                    klt_fdata.source_mask_path = frame.source_mask_path;
                    klt_fdata.display_rotation = frame.display_rotation;
                    klt_fdata.source_image_width = frame.source_image_width;
                    klt_fdata.source_image_height = frame.source_image_height;
                    klt_fdata.motion = fmotion;
                    cached_sharpness = computeOpticalSharpness(frame.rgb);
                    klt_fdata.sharpness = cached_sharpness;

                    engine::TrackingMetrics metrics;
                    engine::SlamEngine::KltCommitStatus klt_status = engine::SlamEngine::KltCommitStatus::Accepted;
                    if (p.engine->commitKltFrame(klt_fdata, seed, tracked_obs, metrics,
                                                 /*prev_was_klt=*/p.klt_streak > 0, &klt_status)) {
                        const auto tracked_done = std::chrono::steady_clock::now();
                        std::swap(p.klt_prev_pyr, p.klt_curr_pyr);
                        ++p.klt_streak;
                        ++p.klt_frames_total;
                        ++p.klt_clip_accepted;
                        p.klt_consecutive_failures = 0;
                        p.klt_probe_failures = 0;
                        p.klt_failed_probes = 0;
                        p.klt_cooldowns_entered = 0;
                        p.klt_recent_mask = (p.klt_recent_mask << 1) & 0x3FFu;
                        if (p.klt_recent_count < 10)
                            ++p.klt_recent_count;
                        p.skip_eager_prepare.store(true, std::memory_order_release);

                        state.feature_ms = std::chrono::duration<double, std::milli>(klt_done - klt_begin).count();
                        state.tracking_ms = std::chrono::duration<double, std::milli>(tracked_done - klt_done).count();
                        state.map_lock_wait_ms = metrics.map_lock_wait_ms;
                        state.motion_track_ms = state.feature_ms;
                        state.local_map_search_ms = 0.0;
                        state.pose_optimize_ms = metrics.pose_optimize_ms;
                        state.relocalization_ms = 0.0;
                        state.relocalization_candidates = 0;
                        state.local_landmarks_considered = seed.points.size();
                        state.backend_inliers = metrics.inliers;
                        if (metrics.imu_prior_used)
                            ++state.orientation_predictions;

                        ++state.frames;
                        ++state.tracked_frames;
                        if (klt_sky_rejected > 0)
                            p.sky_tracker.recordRejections(klt_sky_rejected);
                        state.sky_masked_keypoints = p.sky_tracker.totalRejectedKeypoints();
                        state.sky_fraction = p.sky_tracker.lastSkyFraction();
                        state.features = seed.points.size();
                        state.inliers = metrics.inliers;
                        state.rmse = metrics.rmse_px;
                        state.image_rmse = metrics.rmse_px;
                        state.orientation_samples = frame.orientation_samples;
                        state.has_orientation = frame.orientation.has_value();
                        if (frame.orientation)
                            state.orientation = *frame.orientation;
                        state.state = "Tracking";
                        state.message = "Native SLAM tracking and loop detection active";
                        p.motion.observe(klt_fdata.motion, metrics.pose_cw.R, true);
                        state.orientation_status = p.motion.status();

                        p.image_points.clear();
                        p.image_points.reserve(klt_fdata.observations.size());
                        for (size_t i = 0; i < klt_fdata.observations.size(); ++i) {
                            const auto& obs = klt_fdata.observations[i];
                            p.image_points.push_back({{float(obs.pixel.x()), float(obs.pixel.y())},
                                                      klt_fdata.landmark_ids[i] != 0});
                        }
                        const auto pub_start = std::chrono::steady_clock::now();
                        p.publishMonoSnapshot(state, false);
                        state.publish_ms =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pub_start).count();
                        return;
                    }
                    state.masked_keypoints_rejected = masked_before_klt;
                    switch (klt_status) {
                    case engine::SlamEngine::KltCommitStatus::LowTracked:
                        ++p.klt_fail_low_track;
                        record_klt_tracking_failure();
                        break;
                    case engine::SlamEngine::KltCommitStatus::PoseRejected:
                        ++p.klt_fail_pose;
                        record_klt_tracking_failure();
                        break;
                    case engine::SlamEngine::KltCommitStatus::KeyframeDue:
                        ++p.klt_fail_kf_due;
                        klt_hit_kf_due_this_frame = true;
                        break;
                    case engine::SlamEngine::KltCommitStatus::WarpChanged: ++p.klt_fail_warp; break;
                    case engine::SlamEngine::KltCommitStatus::Accepted: break;
                    }
                }
            }
            rejected_klt_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - klt_begin).count();
        }

        std::vector<Keypoint> keypoints;
        DescriptorMatrix descriptors;
        std::chrono::steady_clock::time_point extracted;
        if (prepared) {
            if (prepared->timestamp != frame.timestamp)
                throw std::invalid_argument("Prepared RootSIFT features do not match the video frame");
            if (prepared->consumed.exchange(true))
                throw std::logic_error("Prepared RootSIFT features were consumed more than once");
            keypoints = std::move(prepared->keypoints);
            descriptors = std::move(prepared->descriptors);
            state.feature_ms = prepared->feature_ms() + rejected_klt_ms;
            extracted = std::chrono::steady_clock::now();
        } else {
            const auto begin = std::chrono::steady_clock::now();
            {
                std::lock_guard lock(p.extractor_mutex);
                p.extractor->extract(frame.rgb, keypoints, descriptors, p.canonical_features);
            }
            extracted = std::chrono::steady_clock::now();
            state.feature_ms =
                std::chrono::duration<double, std::milli>(extracted - begin).count() + rejected_klt_ms;
        }

        const auto thumb = frame.preview_rgb.is_valid() ? frame.preview_rgb : cameraThumbnail(frame.rgb);
        p.thumbnails[frame.timestamp] = thumb;
        if (mask_ptr)
            p.full_masks[frame.timestamp] = frame.mask;
        if (!p.camera_image_directory.empty() && frame.rgb.is_valid()) {
            constexpr size_t kMaxFullFrames = 16;
            p.full_frames[frame.timestamp] = frame.rgb.cpu().contiguous();
            if (p.full_frames.size() > kMaxFullFrames) {
                const auto live = p.engine->liveMatches();
                const double protected_ts = live.ref_keyframe_id == 0 ? live.ref_timestamp : -1.0;
                for (auto it = p.full_frames.begin(); it != p.full_frames.end() && p.full_frames.size() > kMaxFullFrames;) {
                    if (protected_ts >= 0.0 && std::abs(it->first - protected_ts) < 1e-6)
                        ++it;
                    else
                        it = p.full_frames.erase(it);
                }
            }
        }

        // Build native FrameData (filter valid bearings + sample thumbnail colors).
        engine::FrameData fdata;
        fdata.frame_id = state.frames;
        fdata.clip_id = frame.source_video_index;
        fdata.mono_camera_index = cam_idx;
        fdata.timestamp = frame.timestamp;
        fdata.source_local_timestamp =
            !frame.source_video_path.empty() ? frame.source_local_timestamp : frame.timestamp;
        fdata.source_pts = frame.source_pts;
        fdata.source_video_path = frame.source_video_path;
        fdata.video_stream_index = frame.source_stream_index;
        fdata.source_image_path = frame.source_image_path;
        fdata.source_mask_path = frame.source_mask_path;
        fdata.display_rotation = frame.display_rotation;
        fdata.source_image_width = frame.source_image_width;
        fdata.source_image_height = frame.source_image_height;
        fdata.motion = p.motion.frame(frame.timestamp, frame.orientation, frame.gps_position_enu,
                                      frame.attitude_is_gimbal, frame.attitude_is_stabilized);
        fdata.observations.reserve(keypoints.size());
        fdata.descriptors.reserve(keypoints.size() * kRootSiftDim);

        const bool have_thumb = thumb.is_valid() && thumb.device() == core::Device::CPU &&
                                thumb.ndim() == 3 && thumb.shape()[2] == 3 && thumb.dtype() == core::DataType::UInt8;
        const int tw = have_thumb ? int(thumb.shape()[1]) : 0;
        const int th = have_thumb ? int(thumb.shape()[0]) : 0;
        const uint8_t* tptr = have_thumb ? thumb.ptr<uint8_t>() : nullptr;
        // Compute unsaturated optical Laplacian sharpness at working/full resolution directly on
        // GPU or CPU (never on the tiny downsampled preview thumbnail unless full frame is absent).
        if (cached_sharpness >= 0.0f) {
            fdata.sharpness = cached_sharpness;
        } else if (frame.rgb.is_valid() && frame.rgb.ndim() == 3 && frame.rgb.shape()[2] == 3 &&
                   frame.rgb.dtype() == core::DataType::UInt8 &&
                   frame.rgb.shape()[1] >= 3 && frame.rgb.shape()[0] >= 3) {
            fdata.sharpness = computeOpticalSharpness(frame.rgb);
        } else if (const auto it = p.full_frames.find(frame.timestamp);
                   it != p.full_frames.end() && it->second.is_valid() &&
                   it->second.shape()[1] >= 3 && it->second.shape()[0] >= 3) {
            fdata.sharpness = computeOpticalSharpness(it->second);
        } else if (have_thumb && tw >= 3 && th >= 3) {
            fdata.sharpness = computeOpticalSharpness(tptr, tw, th);
        }

        const uint64_t pre_warp_epoch = p.engine->mapWarpEpoch();
        if (pre_warp_epoch != p.last_sky_warp_epoch) {
            p.sky_tracker.invalidateAllReferences();
            p.last_sky_warp_epoch = pre_warp_epoch;
        }
        const auto& prev_curr = p.engine->currentFrame();
        const bool sky_initialized = (state.keyframes >= 2) || prev_curr.pose_valid;
        const std::optional<Eigen::Matrix3d> sky_R_est =
            p.engine->predictCurrentRotation(frame.timestamp, frame.source_video_index, fdata.motion);
        bool sky_probed_before = false;
        if (p.sky_tracker.enabled() &&
            p.sky_tracker.shouldProbe(0, sky_initialized, /*is_new_keyframe=*/false,
                                      frame.timestamp, state.frames, sky_R_est)) {
            const core::Tensor& probe_rgb = have_thumb ? thumb : frame.rgb;
            if (probe_rgb.is_valid()) {
                sky_probed_before = p.sky_tracker.probeFrame(
                    0, probe_rgb, active_cal.width, active_cal.height,
                    frame.display_rotation, frame.timestamp, state.frames, sky_R_est);
            }
        }

        struct CandidateFeature {
            size_t raw_idx = 0;
            Eigen::Vector2d px = Eigen::Vector2d::Zero();
            Eigen::Vector3d bearing = Eigen::Vector3d::UnitZ();
        };
        std::vector<CandidateFeature> candidates;
        candidates.reserve(keypoints.size());
        for (size_t i = 0; i < keypoints.size(); ++i) {
            const auto& kp = keypoints[i];
            const Eigen::Vector2d px(kp.pt.x, kp.pt.y);
            if (!pixel_clear_of_masks(px))
                continue;
            const auto b = p.camera.unprojectSensor(cam_idx, px);
            if (!b)
                continue;
            candidates.push_back({i, px, *b});
        }
        std::vector<uint8_t> sky_keep;
        if (p.sky_tracker.hasActiveSkyMask(0) && !candidates.empty()) {
            std::vector<Eigen::Vector3d> cand_bearings;
            cand_bearings.reserve(candidates.size());
            for (const auto& c : candidates)
                cand_bearings.push_back(c.bearing);
            const auto sky_res = p.sky_tracker.filterBearings(
                0, cand_bearings, sky_R_est, p.camera, cam_idx);
            if (sky_res.rejected_count > 0 && !sky_res.fallback_triggered) {
                p.sky_tracker.recordRejections(sky_res.rejected_count);
                sky_keep = sky_res.keep;
            }
        }
        state.sky_masked_keypoints = p.sky_tracker.totalRejectedKeypoints();
        state.sky_fraction = p.sky_tracker.lastSkyFraction();

        for (size_t ci = 0; ci < candidates.size(); ++ci) {
            if (!sky_keep.empty() && !sky_keep[ci])
                continue;
            const size_t i = candidates[ci].raw_idx;
            const auto& kp = keypoints[i];
            const Eigen::Vector2d& px = candidates[ci].px;
            const Eigen::Vector3d& b = candidates[ci].bearing;
            engine::Observation obs;
            obs.pixel = px;
            obs.bearing_sensor = b;
            obs.rig_origin = Eigen::Vector3d::Zero();
            obs.rig_dir = b;
            obs.octave = kp.octave;
            obs.sigma_px = sigmaForOctave(kp.octave);
            obs.angle_deg = kp.angle;
            obs.sensor = cam_idx;
            obs.physical_group = kp.class_id >= 0 ? uint32_t(kp.class_id) : uint32_t(i);
            obs.raw_index = uint32_t(i);
            if (have_thumb && active_cal.width > 0 && active_cal.height > 0) {
                const int x = std::clamp(int(px.x() * tw / active_cal.width), 0, tw - 1);
                const int y = std::clamp(int(px.y() * th / active_cal.height), 0, th - 1);
                const uint8_t* rgb = tptr + (y * tw + x) * 3;
                obs.color = {rgb[0] / 255.0f, rgb[1] / 255.0f, rgb[2] / 255.0f};
            }
            fdata.observations.push_back(obs);
            const uint8_t* row = descriptors.uint8Row(i);
            fdata.descriptors.insert(fdata.descriptors.end(), row, row + kRootSiftDim);
        }
        fdata.grids[0].build(fdata.observations, cam_idx, active_cal.width, active_cal.height);

        const auto pre_live = p.engine->liveMatches();
        const double pre_init_ref_ts = pre_live.ref_keyframe_id == 0 ? pre_live.ref_timestamp : -1.0;

        if (!p.neural_place_weights.empty()) {
            if (have_thumb) {
                fdata.neural_rgb = std::make_shared<const core::Tensor>(thumb);
            } else if (frame.rgb.is_valid()) {
                fdata.neural_rgb = std::make_shared<const core::Tensor>(frame.rgb.cpu().contiguous().clone());
            }
        }

        const auto metrics = p.engine->processFrame(fdata);
        if (p.sky_tracker.enabled()) {
            const uint64_t post_warp_epoch = p.engine->mapWarpEpoch();
            const bool warped = (post_warp_epoch != p.last_sky_warp_epoch);
            p.last_sky_warp_epoch = post_warp_epoch;
            if (metrics.status == engine::TrackingStatus::Lost) {
                p.sky_tracker.invalidateReference(0);
            } else if (metrics.pose_valid) {
                const std::optional<Eigen::Matrix3d> exact_R(metrics.pose_cw.R);
                if (warped && !sky_probed_before)
                    p.sky_tracker.invalidateReference(0);
                if (metrics.inserted_keyframe) {
                    p.sky_tracker.notifyKeyframeInserted();
                    if (!sky_probed_before &&
                        p.sky_tracker.shouldProbe(0, true, /*is_new_keyframe=*/true,
                                                  frame.timestamp, state.frames, exact_R)) {
                        const core::Tensor& probe_rgb = have_thumb ? thumb : frame.rgb;
                        if (probe_rgb.is_valid()) {
                            (void)p.sky_tracker.probeFrame(
                                0, probe_rgb, active_cal.width, active_cal.height,
                                frame.display_rotation, frame.timestamp, state.frames, exact_R);
                        }
                    } else if (sky_probed_before) {
                        p.sky_tracker.updateReferenceRotation(0, *exact_R);
                    }
                } else if (sky_probed_before) {
                    p.sky_tracker.updateReferenceRotation(0, *exact_R);
                }
            }
            state.sky_fraction = p.sky_tracker.lastSkyFraction();
        }
        ++p.sift_frames_total;
        if (!entered_cooldown_this_frame && p.klt_cooldown_remaining > 0)
            --p.klt_cooldown_remaining;
        if (klt_hit_kf_due_this_frame && !metrics.inserted_keyframe && !p.klt_clip_disabled) {
            // SIFT confirmed no keyframe is due yet despite KLT KeyframeDue; briefly pause KLT so
            // overlapped SIFT runs instead of repeatedly rejecting KLT on borderline frames.
            p.klt_cooldown_remaining = std::max<size_t>(p.klt_cooldown_remaining, 6);
        }
        const bool klt_allowed_next = klt_capable && !p.klt_clip_disabled && p.klt_cooldown_remaining == 0;
        const bool klt_supported =
            klt_allowed_next && p.engine->hasKltTrackingSupport(frame.source_video_index, cam_idx);
        const bool klt_ready_next =
            klt_supported && p.engine->canUseKltNonKeyframe(frame.source_video_index, cam_idx);
        if (klt_ready_next) {
            if (!p.klt_workspace)
                p.klt_workspace = std::make_unique<cuda::KltSe2Workspace>();
            if (curr_pyr_built)
                std::swap(p.klt_prev_pyr, p.klt_curr_pyr);
            else
                cuda::buildGrayPyramidU8(frame.rgb, p.klt_prev_pyr, p.klt_workspace->stream(),
                                         /*sync=*/frame.rgb.device() == core::Device::CUDA,
                                         p.klt_workspace.get());
            p.klt_prev_valid = p.klt_prev_pyr.valid();
            p.klt_streak = 0;
        } else {
            p.klt_prev_valid = false;
            p.klt_streak = 0;
        }
        p.skip_eager_prepare.store(klt_ready_next && p.klt_prev_valid, std::memory_order_release);
        if (frame.highres_luma.is_valid()) {
            if (metrics.inserted_keyframe) {
                core::Tensor promoted_init;
                if (pre_init_ref_ts >= 0.0) {
                    if (auto hit = p.pending_init_hr_luma.find(pre_init_ref_ts);
                        hit != p.pending_init_hr_luma.end() && hit->second.is_valid()) {
                        promoted_init = std::move(hit->second);
                    }
                    p.clearPendingInitHrLuma();
                }
                p.enqueueHrLuma(frame.timestamp, frame.highres_luma);
                if (promoted_init.is_valid())
                    p.enqueueHrLuma(pre_init_ref_ts, std::move(promoted_init));
            } else if (metrics.status == engine::TrackingStatus::Initializing) {
                if (p.engine->needsInitializerImage(fdata.frame_id)) {
                    const size_t raw_bytes = frame.highres_luma.ndim() == 2
                                                 ? frame.highres_luma.shape()[0] * frame.highres_luma.shape()[1]
                                                 : 0;
                    p.clearPendingInitHrLuma();
                    if (raw_bytes > 0 && p.canAcceptHrLuma(raw_bytes)) {
                        core::Tensor init_cpu = frame.highres_luma.to(core::Device::CPU).contiguous();
                        p.pending_init_hr_luma.emplace(frame.timestamp, std::move(init_cpu));
                        std::lock_guard lock(p.hr_luma_mutex);
                        p.hr_luma_init_bytes = raw_bytes;
                    }
                }
            } else if (!p.pending_init_hr_luma.empty()) {
                p.clearPendingInitHrLuma();
            }
        }
        if (!p.camera_image_directory.empty() && metrics.inserted_keyframe) {
            if (auto it = p.full_frames.find(frame.timestamp); it != p.full_frames.end() && it->second.is_valid()) {
                p.pending_kf_full_frames[frame.timestamp] = std::move(it->second);
                p.full_frames.erase(it);
            }
            // During initialization, kf1 was promoted from the earlier buffered ref frame (pre_init_ref_ts):
            // pin it before the rolling full_frames window can evict it under slow bulk_publish_interval.
            if (pre_init_ref_ts >= 0.0) {
                if (auto rit = p.full_frames.find(pre_init_ref_ts);
                    rit != p.full_frames.end() && rit->second.is_valid()) {
                    p.pending_kf_full_frames[pre_init_ref_ts] = std::move(rit->second);
                    p.full_frames.erase(rit);
                }
            }
        }
        if (!p.camera.isRig() && p.camera.monoCameraCount() == 1) {
            const auto& eng_cam = p.engine->camera();
            const Calibration& eng_cal = eng_cam.monoCalibration();
            if (eng_cal.model != p.calibration.model ||
                std::abs(eng_cal.fx - p.calibration.fx) > 1e-6 ||
                std::abs(eng_cal.fy - p.calibration.fy) > 1e-6 ||
                std::abs(eng_cal.cx - p.calibration.cx) > 1e-6 ||
                std::abs(eng_cal.cy - p.calibration.cy) > 1e-6 ||
                std::abs(eng_cal.k[0] - p.calibration.k[0]) > 1e-6 ||
                std::abs(eng_cal.k[1] - p.calibration.k[1]) > 1e-6) {
                p.camera = eng_cam;
                p.calibration = eng_cal;
                p.rectification_jacobians.clear();
                state.fx = eng_cal.fx;
                state.fy = eng_cal.fy;
                state.cx = eng_cal.cx;
                state.cy = eng_cal.cy;
                state.fisheye = eng_cal.model == Calibration::Model::Fisheye;
                state.radial_distortion = eng_cal.k;
                state.tangential_distortion = {eng_cal.p1, eng_cal.p2};
            }
        }
        const auto tracked_done = std::chrono::steady_clock::now();

        state.tracking_ms = std::chrono::duration<double, std::milli>(tracked_done - extracted).count();
        state.map_lock_wait_ms = metrics.map_lock_wait_ms;
        state.motion_track_ms = metrics.motion_track_ms;
        state.local_map_search_ms = metrics.local_map_search_ms;
        state.pose_optimize_ms = metrics.pose_optimize_ms;
        state.relocalization_ms = metrics.relocalization_ms;
        state.relocalization_candidates = metrics.relocalization_candidates;
        state.local_landmarks_considered = metrics.local_landmarks_considered;
        state.backend_inliers = metrics.inliers;
        if (metrics.relocalized)
            ++state.relocalizations;
        if (metrics.imu_prior_used)
            ++state.orientation_predictions;

        ++state.frames;
        state.features = keypoints.size();
        state.inliers = metrics.inliers;
        state.rmse = metrics.rmse_px;
        state.image_rmse = metrics.rmse_px;
        state.orientation_samples = frame.orientation_samples;
        state.has_orientation = frame.orientation.has_value();
        if (frame.orientation)
            state.orientation = *frame.orientation;

        state.state = metrics.status == engine::TrackingStatus::Tracking ? "Tracking"
                      : metrics.status == engine::TrackingStatus::Lost   ? "Lost"
                                                                         : "Initializing";
        if (state.state == "Tracking")
            ++state.tracked_frames;
        else if (state.state == "Lost")
            ++state.lost_frames;

        auto init_status_message = [](const engine::InitStatus st, const uint32_t sharp_promotions) -> const char* {
            switch (st) {
            case engine::InitStatus::WaitingForFeatures:
                return "Waiting for a sharper, textured frame…";
            case engine::InitStatus::RefPromotedSharper:
                return "Sharper start frame found — updating anchor…";
            case engine::InitStatus::WaitingForSharperCommit:
                return "Waiting for a sharper frame to lock map…";
            case engine::InitStatus::WaitingForMotion:
                return sharp_promotions > 0 ? "Sharp start frame locked — move sideways to establish depth"
                                            : "Move sideways to establish depth";
            case engine::InitStatus::Initialized:
            case engine::InitStatus::None:
                return "Move sideways to establish depth";
            }
            return "Move sideways to establish depth";
        };
        state.message = state.state == "Initializing"
                            ? init_status_message(metrics.init_status, metrics.init_sharp_promotions)
                        : state.state == "Lost" ? "Searching the map for relocalization"
                                                : "Native SLAM tracking and loop detection active";

        p.motion.observe(fdata.motion, metrics.pose_cw.R, metrics.pose_valid && metrics.status == engine::TrackingStatus::Tracking);
        state.orientation_status = p.motion.status();

        // Populate live 2D feature points for overlay.
        p.image_points.clear();
        p.image_points.reserve(fdata.observations.size());
        for (size_t i = 0; i < fdata.observations.size(); ++i) {
            const auto& obs = fdata.observations[i];
            p.image_points.push_back({{float(obs.pixel.x()), float(obs.pixel.y())}, fdata.landmark_ids[i] != 0});
        }

        const auto pub_start = std::chrono::steady_clock::now();
        p.publishMonoSnapshot(state, false);
        state.publish_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pub_start).count();
    }

    bool Tracker::tryProcessRigKlt(const uint64_t pair_index, const double timestamp,
                                   const std::array<core::Tensor, 2>& lens_rgb,
                                   const std::array<core::Tensor, 2>& lens_masks,
                                   Snapshot& state, rig::RigTrackingState& out,
                                   double* out_klt_ms) {
        auto& p = *impl_;
        p.klt_rig_curr_pyr_pair = UINT64_MAX;
        p.klt_rig_hit_kf_due = false;
        p.klt_rig_entered_cooldown = false;
        if (out_klt_ms)
            *out_klt_ms = 0.0;
        if (!p.rig_options || !p.klt_enabled || p.klt_clip_disabled ||
            p.klt_cooldown_remaining > 0 || !p.klt_rig_prev_valid || p.klt_streak >= 25) {
            return false;
        }
        const uint8_t body_idx = p.active_rig_body_index;
        const unsigned s_base = unsigned(body_idx) * 2u;
        if (!p.engine->canUseKltNonKeyframe(p.active_clip_id, body_idx))
            return false;

        std::array<bool, 2> active_lens{false, false};
        for (unsigned lens = 0; lens < 2; ++lens) {
            const unsigned s = s_base + lens;
            if (!p.camera.usesSensor(s))
                continue;
            const auto& rgb = lens_rgb[lens];
            if (!rgb.is_valid() || rgb.ndim() != 3 || rgb.shape()[2] != 3 ||
                rgb.dtype() != core::DataType::UInt8 ||
                int(rgb.shape()[1]) != p.camera.width(s) || int(rgb.shape()[0]) != p.camera.height(s) ||
                !p.klt_rig_prev_pyr[lens].valid() ||
                p.klt_rig_prev_pyr[lens].width != p.camera.width(s) ||
                p.klt_rig_prev_pyr[lens].height != p.camera.height(s)) {
                return false;
            }
            active_lens[lens] = true;
        }
        if (!active_lens[0] && !active_lens[1])
            return false;

        const auto klt_begin = std::chrono::steady_clock::now();
        auto record_failure = [&]() {
            ++p.klt_consecutive_failures;
            ++p.klt_probe_failures;
            p.klt_recent_mask = ((p.klt_recent_mask << 1) | 1u) & 0x3FFu;
            if (p.klt_recent_count < 10)
                ++p.klt_recent_count;
            const size_t recent_fails = static_cast<size_t>(std::popcount(p.klt_recent_mask));
            const bool high_fail_rate =
                p.klt_clip_accepted == 0 ||
                (p.klt_recent_count > 0 && recent_fails * 10 > p.klt_recent_count * 7);
            const bool thrashing_window =
                p.klt_recent_count >= 10 && recent_fails * 10 >= p.klt_recent_count * 4;
            if ((p.klt_probe_failures >= 3 && high_fail_rate) || thrashing_window) {
                if (p.klt_clip_accepted == 0)
                    ++p.klt_failed_probes;
                ++p.klt_cooldowns_entered;
                p.klt_cooldown_remaining = p.engine->hasLiveRigVi() ? 6 : 20;
                p.klt_probe_failures = 0;
                p.klt_recent_mask = 0;
                p.klt_recent_count = 0;
                p.klt_rig_entered_cooldown = true;
            }
        };

        const auto fmotion = p.motion.frame(timestamp);
        engine::SlamEngine::KltSeedContext seed;
        if (!p.engine->prepareKltSeed(p.active_clip_id, body_idx, timestamp, fmotion, seed, 512)) {
            ++p.klt_fail_seed;
            record_failure();
            if (out_klt_ms)
                *out_klt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - klt_begin).count();
            return false;
        }

        if (!p.klt_workspace)
            p.klt_workspace = std::make_unique<cuda::KltSe2Workspace>();
        bool any_cuda_async = false;
        for (unsigned lens = 0; lens < 2; ++lens) {
            if (!active_lens[lens])
                continue;
            const auto& rgb = lens_rgb[lens];
            const bool async_pyr = (rgb.device() != core::Device::CUDA) || rgb.is_contiguous();
            cuda::buildGrayPyramidU8(rgb, p.klt_rig_curr_pyr[lens], p.klt_workspace->stream(),
                                     /*sync=*/!async_pyr, p.klt_workspace.get());
            if (rgb.device() == core::Device::CUDA && async_pyr)
                any_cuda_async = true;
        }
        struct RigPyrSyncGuard {
            cudaStream_t stream = nullptr;
            bool armed = false;
            ~RigPyrSyncGuard() {
                if (armed && stream)
                    (void)cudaStreamSynchronize(stream);
            }
        } pyr_sync_guard{p.klt_workspace->stream(), any_cuda_async};
        p.klt_rig_curr_pyr_pair = pair_index;

        // Filter predicted seeds per active lens against active sky masks before GPU tracking.
        const uint64_t cur_warp = p.engine->mapWarpEpoch();
        if (cur_warp != p.last_sky_warp_epoch) {
            p.sky_tracker.invalidateAllReferences();
            p.last_sky_warp_epoch = cur_warp;
        }
        size_t klt_sky_rejected = 0;
        if (p.sky_tracker.enabled() && !seed.points.empty()) {
            std::vector<uint8_t> keep_seed(seed.points.size(), 1);
            size_t total_rej = 0;
            for (unsigned lens = 0; lens < 2; ++lens) {
                const unsigned s = s_base + lens;
                if (!active_lens[lens] || !p.sky_tracker.hasActiveSkyMask(lens))
                    continue;
                std::vector<Eigen::Vector3d> bearings;
                std::vector<size_t> indices;
                for (size_t si = 0; si < seed.points.size(); ++si) {
                    if (unsigned(seed.points[si].sensor) != s)
                        continue;
                    if (const auto b = p.camera.unprojectSensor(s, seed.points[si].init_pixel)) {
                        bearings.push_back(*b);
                        indices.push_back(si);
                    }
                }
                if (bearings.empty())
                    continue;
                const Eigen::Matrix3d R_sensor = p.camera.R_sr(s) * seed.predicted_pose.R;
                const auto sky_res = p.sky_tracker.filterBearings(lens, bearings, R_sensor, p.camera, s);
                if (sky_res.rejected_count > 0 && !sky_res.fallback_triggered) {
                    for (size_t bi = 0; bi < indices.size(); ++bi)
                        keep_seed[indices[bi]] = sky_res.keep[bi];
                    total_rej += sky_res.rejected_count;
                }
            }
            if (total_rej > 0 && seed.points.size() > total_rej + 40) {
                std::vector<engine::SlamEngine::KltSeedPoint> kept;
                kept.reserve(seed.points.size() - total_rej);
                for (size_t si = 0; si < seed.points.size(); ++si) {
                    if (keep_seed[si])
                        kept.push_back(seed.points[si]);
                }
                seed.points = std::move(kept);
                klt_sky_rejected = total_rej;
            }
        }

        cuda::KltSe2Options klt_opts;
        klt_opts.max_iterations = 5;
        klt_opts.exit_step_px = 0.05f;
        klt_opts.max_fb_err_px = seed.max_fb_err_px;
        klt_opts.max_pyramid_level =
            (seed.use_coarse_level || p.klt_consecutive_failures > 0) ? 3 : 2;

        std::vector<engine::SlamEngine::KltTrackedObservation> tracked_obs;
        tracked_obs.reserve(seed.points.size());
        std::vector<cuda::KltPointInput> klt_in;
        std::vector<size_t> lens_seed_indices;
        std::vector<cuda::KltPointResult> klt_out;
        bool any_klt_synced = false;
        for (unsigned lens = 0; lens < 2; ++lens) {
            const unsigned s = s_base + lens;
            if (!active_lens[lens])
                continue;
            klt_in.clear();
            lens_seed_indices.clear();
            for (size_t si = 0; si < seed.points.size(); ++si) {
                if (unsigned(seed.points[si].sensor) != s)
                    continue;
                const auto& sp = seed.points[si];
                klt_in.push_back({static_cast<float>(sp.prev_pixel.x()), static_cast<float>(sp.prev_pixel.y()),
                                  static_cast<float>(sp.init_pixel.x()), static_cast<float>(sp.init_pixel.y()),
                                  sp.init_theta});
                lens_seed_indices.push_back(si);
            }
            if (klt_in.empty())
                continue;
            cuda::trackKltSe2ForwardBackward(p.klt_rig_prev_pyr[lens], p.klt_rig_curr_pyr[lens],
                                             klt_in, klt_out, klt_opts, p.klt_workspace.get());
            any_klt_synced = true;
            const auto& mask = lens_masks[lens];
            const bool have_mask = mask.is_valid() && mask.device() == core::Device::CPU &&
                                   mask.dtype() == core::DataType::UInt8 && mask.ndim() == 2 &&
                                   mask.is_contiguous();
            const uint8_t* mask_ptr = have_mask ? mask.ptr<uint8_t>() : nullptr;
            const int mh = have_mask ? int(mask.shape()[0]) : 0;
            const int mw = have_mask ? int(mask.shape()[1]) : 0;
            const int w = p.camera.width(s);
            const int h = p.camera.height(s);
            for (size_t i = 0; i < klt_out.size(); ++i) {
                if (!klt_out[i].valid)
                    continue;
                const Eigen::Vector2d px(klt_out[i].x, klt_out[i].y);
                if (mask_ptr && w > 0 && h > 0) {
                    const int mx = std::clamp(int(std::lround(px.x() * double(mw) / double(w))), 0, mw - 1);
                    const int my = std::clamp(int(std::lround(px.y() * double(mh) / double(h))), 0, mh - 1);
                    if (!maskSquareClear(mask_ptr, mw, mh, mx, my, 2))
                        continue;
                }
                tracked_obs.push_back({lens_seed_indices[i], px});
            }
        }
        if (any_klt_synced)
            pyr_sync_guard.armed = false;
        const auto klt_done = std::chrono::steady_clock::now();

        engine::FrameData klt_fdata;
        klt_fdata.frame_id = pair_index;
        klt_fdata.clip_id = p.active_clip_id;
        klt_fdata.mono_camera_index = body_idx;
        klt_fdata.timestamp = timestamp;
        klt_fdata.motion = fmotion;

        engine::TrackingMetrics metrics;
        engine::SlamEngine::KltCommitStatus klt_status = engine::SlamEngine::KltCommitStatus::Accepted;
        if (p.engine->commitKltFrame(klt_fdata, seed, tracked_obs, metrics,
                                     /*prev_was_klt=*/p.klt_streak > 0, &klt_status)) {
            const auto tracked_done = std::chrono::steady_clock::now();
            std::swap(p.klt_rig_prev_pyr, p.klt_rig_curr_pyr);
            p.klt_rig_curr_pyr_pair = UINT64_MAX;
            ++p.klt_streak;
            ++p.klt_frames_total;
            ++p.klt_clip_accepted;
            p.klt_consecutive_failures = 0;
            p.klt_probe_failures = 0;
            p.klt_failed_probes = 0;
            p.klt_cooldowns_entered = 0;
            p.klt_recent_mask = (p.klt_recent_mask << 1) & 0x3FFu;
            if (p.klt_recent_count < 10)
                ++p.klt_recent_count;
            p.skip_eager_prepare.store(true, std::memory_order_release);

            p.motion.observe(klt_fdata.motion, metrics.pose_cw.R, true);
            if (klt_sky_rejected > 0)
                p.sky_tracker.recordRejections(klt_sky_rejected);
            state.sky_masked_keypoints = p.sky_tracker.totalRejectedKeypoints();
            state.sky_fraction = p.sky_tracker.lastSkyFraction();
            state.loop_detection_enabled = true;
            state.local_ba_runs = p.engine->localBaRuns();
            state.loop_checks = p.engine->loopChecks();
            state.loop_candidates = p.engine->loopCandidates();
            state.loop_closures = p.engine->loopClosures();
            if (state.loop_closures != state.loop_arcs.size()) {
                state.loop_arcs.clear();
                for (const auto& r : p.engine->loopReceipts()) {
                    if (r.applied)
                        state.loop_arcs.emplace_back(std::min(r.candidate_timestamp, r.current_timestamp),
                                                     std::max(r.candidate_timestamp, r.current_timestamp));
                }
            }
            state.orientation_status = p.motion.status();
            state.orientation_samples = p.motion.samplesThrough(timestamp);
            if (metrics.imu_prior_used)
                ++state.orientation_predictions;

            const double klt_ms = std::chrono::duration<double, std::milli>(klt_done - klt_begin).count();
            state.feature_ms = klt_ms;
            state.tracking_ms = std::chrono::duration<double, std::milli>(tracked_done - klt_done).count();
            state.map_lock_wait_ms = metrics.map_lock_wait_ms;
            state.motion_track_ms = klt_ms;
            state.local_map_search_ms = 0.0;
            state.pose_optimize_ms = metrics.pose_optimize_ms;
            state.relocalization_ms = 0.0;
            state.relocalization_candidates = 0;
            state.local_landmarks_considered = seed.points.size();
            state.backend_inliers = metrics.inliers;
            if (p.camera.rigBodyCount() > 1) {
                state.lens_inliers = {
                    s_base < metrics.sensor_inliers.size() ? metrics.sensor_inliers[s_base] : 0,
                    (s_base + 1u) < metrics.sensor_inliers.size() ? metrics.sensor_inliers[s_base + 1u] : 0,
                };
            } else {
                state.lens_inliers = metrics.sensor_inliers;
            }
            state.rmse = metrics.rmse_px;
            state.image_rmse = metrics.rmse_px;
            {
                std::lock_guard lock(p.engine->map().mutex);
                state.keyframes = p.engine->map().numKeyframes();
                state.map_points = p.engine->map().numLandmarks();
                out.landmarks = state.map_points;
            }
            out.frame_count = pair_index + 1;
            out.initialized = true;
            out.lost = false;
            out.pose_valid = true;
            out.last_frame_was_keyframe = false;
            out.matches = metrics.inliers;
            out.inliers = metrics.inliers;
            out.rotation = metrics.pose_cw.R;
            out.center = metrics.pose_cw.center();
            out.reason = "tracking";
            if (out_klt_ms)
                *out_klt_ms = klt_ms;
            return true;
        }

        switch (klt_status) {
        case engine::SlamEngine::KltCommitStatus::LowTracked:
            ++p.klt_fail_low_track;
            record_failure();
            break;
        case engine::SlamEngine::KltCommitStatus::PoseRejected:
            ++p.klt_fail_pose;
            record_failure();
            break;
        case engine::SlamEngine::KltCommitStatus::KeyframeDue:
            ++p.klt_fail_kf_due;
            p.klt_rig_hit_kf_due = true;
            break;
        case engine::SlamEngine::KltCommitStatus::WarpChanged:
            ++p.klt_fail_warp;
            break;
        case engine::SlamEngine::KltCommitStatus::Accepted:
            break;
        }
        if (out_klt_ms)
            *out_klt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - klt_begin).count();
        return false;
    }

    rig::RigTrackingState Tracker::process(const rig::RigFrontendFrame& frame, Snapshot& state,
                                           const rig::CrossLensSiftMatches* cross_lens_matches,
                                           const std::array<core::Tensor, 2>* lens_rgb,
                                           const std::array<core::Tensor, 2>* klt_lens_rgb) {
        auto& p = *impl_;
        const auto began = std::chrono::steady_clock::now();
        rig::RigTrackingState out;
        out.frame_count = frame.pair_index + 1;

        // Build unified 2-sensor FrameData from RigFrontendFrame mapped to the active rig body's sensor slots.
        const uint8_t body_idx = p.active_rig_body_index;
        const unsigned s_base = unsigned(body_idx) * 2u;
        engine::FrameData fdata;
        fdata.frame_id = frame.pair_index;
        fdata.clip_id = p.active_clip_id;
        fdata.mono_camera_index = body_idx;
        fdata.timestamp = frame.timestamp;
        fdata.motion = p.motion.frame(frame.timestamp);
        fdata.ensureGridCount(p.camera.sensorCount());

        const uint64_t pre_warp_epoch = p.engine->mapWarpEpoch();
        if (pre_warp_epoch != p.last_sky_warp_epoch) {
            p.sky_tracker.invalidateAllReferences();
            p.last_sky_warp_epoch = pre_warp_epoch;
        }
        const auto& prev_curr = p.engine->currentFrame();
        const bool sky_initialized = (state.keyframes >= 2) || prev_curr.pose_valid;
        const std::optional<Eigen::Matrix3d> rig_R_est =
            p.engine->predictCurrentRotation(frame.timestamp, fdata.clip_id, fdata.motion);
        std::array<bool, 2> sky_probed_before{false, false};

        size_t valid_total = 0;
        for (unsigned lens = 0; lens < 2; ++lens) {
            const unsigned s = s_base + lens;
            if (!p.camera.usesSensor(s))
                continue;
            for (const auto& src : frame.lenses[lens].observations)
                if (src.calibration_valid)
                    ++valid_total;
        }
        fdata.observations.reserve(valid_total);
        fdata.descriptors.resize(valid_total * kRootSiftDim);
        size_t desc_write = 0;

        std::array<std::vector<int32_t>, 2> raw_to_obs;
        for (unsigned lens_idx = 0; lens_idx < 2; ++lens_idx) {
            const unsigned s = s_base + lens_idx;
            if (!p.camera.usesSensor(s))
                continue;
            const auto& lens = frame.lenses[lens_idx];
            const std::optional<Eigen::Matrix3d> R_sensor_est =
                rig_R_est ? std::optional<Eigen::Matrix3d>(p.camera.R_sr(s) * (*rig_R_est)) : std::nullopt;
            if (p.sky_tracker.enabled() && lens_rgb && (*lens_rgb)[lens_idx].is_valid() &&
                p.sky_tracker.shouldProbe(lens_idx, sky_initialized, /*is_new_keyframe=*/false,
                                          frame.timestamp, frame.pair_index, R_sensor_est)) {
                sky_probed_before[lens_idx] = p.sky_tracker.probeFrame(
                    lens_idx, (*lens_rgb)[lens_idx], p.camera.width(s), p.camera.height(s),
                    0, frame.timestamp, frame.pair_index, R_sensor_est);
            }

            std::vector<uint8_t> sky_keep;
            std::vector<size_t> valid_obs_indices;
            if (p.sky_tracker.hasActiveSkyMask(lens_idx)) {
                std::vector<Eigen::Vector3d> bearings;
                bearings.reserve(lens.observations.size());
                valid_obs_indices.reserve(lens.observations.size());
                for (size_t i = 0; i < lens.observations.size(); ++i) {
                    if (!lens.observations[i].calibration_valid)
                        continue;
                    bearings.push_back(lens.observations[i].sensor_bearing);
                    valid_obs_indices.push_back(i);
                }
                if (!bearings.empty()) {
                    const auto sky_res = p.sky_tracker.filterBearings(
                        lens_idx, bearings, R_sensor_est, p.camera, s);
                    if (sky_res.rejected_count > 0 && !sky_res.fallback_triggered) {
                        p.sky_tracker.recordRejections(sky_res.rejected_count);
                        sky_keep.assign(lens.observations.size(), 1);
                        for (size_t bi = 0; bi < valid_obs_indices.size(); ++bi)
                            sky_keep[valid_obs_indices[bi]] = sky_res.keep[bi];
                    }
                }
            }

            const auto desc_bytes = lens.descriptors.uint8Bytes();
            raw_to_obs[lens_idx].assign(lens.observations.size(), -1);
            for (size_t i = 0; i < lens.observations.size(); ++i) {
                const auto& src = lens.observations[i];
                if (!src.calibration_valid)
                    continue;
                if (!sky_keep.empty() && !sky_keep[i])
                    continue;
                const int32_t new_idx = int32_t(fdata.observations.size());
                raw_to_obs[lens_idx][i] = new_idx;
                engine::Observation obs;
                obs.pixel = src.pixel;
                obs.bearing_sensor = src.sensor_bearing;
                obs.rig_origin = src.rig_origin;
                obs.rig_dir = src.rig_direction;
                obs.octave = i < lens.keypoints.size() ? lens.keypoints[i].octave : 0;
                obs.sigma_px = sigmaForOctave(obs.octave);
                obs.angle_deg = i < lens.keypoints.size() ? lens.keypoints[i].angle : 0.0f;
                obs.sensor = uint8_t(s);
                obs.physical_group = src.physical_keypoint_index;
                obs.raw_index = uint32_t(i);
                obs.color = src.color;
                fdata.observations.push_back(obs);
                std::memcpy(fdata.descriptors.data() + desc_write * kRootSiftDim,
                            desc_bytes.data() + src.descriptor_index * kRootSiftDim,
                            kRootSiftDim);
                ++desc_write;
            }
            fdata.grids[s].build(fdata.observations, s, p.camera.width(s), p.camera.height(s));
        }
        fdata.descriptors.resize(desc_write * kRootSiftDim);
        state.sky_masked_keypoints = p.sky_tracker.totalRejectedKeypoints();
        state.sky_fraction = p.sky_tracker.lastSkyFraction();

        // Attach cross-lens stereo partner indices when available.
        if (cross_lens_matches && p.camera.usesSensor(s_base) && p.camera.usesSensor(s_base + 1u)) {
            for (const auto& [i0, i1] : cross_lens_matches->forward) {
                if (i0 < 0 || size_t(i0) >= raw_to_obs[0].size() || i1 < 0 || size_t(i1) >= raw_to_obs[1].size())
                    continue;
                const int32_t o0 = raw_to_obs[0][i0];
                const int32_t o1 = raw_to_obs[1][i1];
                if (o0 >= 0 && o1 >= 0) {
                    fdata.observations[o0].stereo_partner = o1;
                    fdata.observations[o1].stereo_partner = o0;
                }
            }
        }

        const auto metrics = p.engine->processFrame(fdata);
        if (p.sky_tracker.enabled()) {
            const uint64_t post_warp_epoch = p.engine->mapWarpEpoch();
            const bool warped = (post_warp_epoch != p.last_sky_warp_epoch);
            p.last_sky_warp_epoch = post_warp_epoch;
            if (metrics.status == engine::TrackingStatus::Lost) {
                p.sky_tracker.invalidateAllReferences();
            } else if (metrics.pose_valid) {
                if (metrics.inserted_keyframe)
                    p.sky_tracker.notifyKeyframeInserted();
                for (unsigned lens_idx = 0; lens_idx < 2; ++lens_idx) {
                    const unsigned s = s_base + lens_idx;
                    if (!p.camera.usesSensor(s))
                        continue;
                    if (warped && !sky_probed_before[lens_idx])
                        p.sky_tracker.invalidateReference(lens_idx);
                    const std::optional<Eigen::Matrix3d> exact_R(p.camera.R_sr(s) * metrics.pose_cw.R);
                    if (metrics.inserted_keyframe && !sky_probed_before[lens_idx] &&
                        lens_rgb && (*lens_rgb)[lens_idx].is_valid() &&
                        p.sky_tracker.shouldProbe(lens_idx, true, /*is_new_keyframe=*/true,
                                                  frame.timestamp, frame.pair_index, exact_R)) {
                        (void)p.sky_tracker.probeFrame(
                            lens_idx, (*lens_rgb)[lens_idx], p.camera.width(s), p.camera.height(s),
                            0, frame.timestamp, frame.pair_index, exact_R);
                    } else if (sky_probed_before[lens_idx]) {
                        p.sky_tracker.updateReferenceRotation(lens_idx, *exact_R);
                    }
                }
            }
            state.sky_fraction = p.sky_tracker.lastSkyFraction();
        }
        p.motion.observe(fdata.motion, metrics.pose_cw.R,
                         metrics.pose_valid && metrics.status == engine::TrackingStatus::Tracking);

        state.loop_detection_enabled = true;
        state.local_ba_runs = p.engine->localBaRuns();
        state.loop_checks = p.engine->loopChecks();
        state.loop_candidates = p.engine->loopCandidates();
        state.loop_closures = p.engine->loopClosures();
        if (state.loop_closures != state.loop_arcs.size()) {
            state.loop_arcs.clear();
            for (const auto& r : p.engine->loopReceipts()) {
                if (r.applied)
                    state.loop_arcs.emplace_back(std::min(r.candidate_timestamp, r.current_timestamp),
                                                 std::max(r.candidate_timestamp, r.current_timestamp));
            }
        }
        state.orientation_status = p.motion.status();
        state.orientation_samples = p.motion.samplesThrough(frame.timestamp);
        if (metrics.imu_prior_used)
            ++state.orientation_predictions;
        if (metrics.relocalized)
            ++state.relocalizations;

        state.tracking_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
        state.map_lock_wait_ms = metrics.map_lock_wait_ms;
        state.motion_track_ms = metrics.motion_track_ms;
        state.local_map_search_ms = metrics.local_map_search_ms;
        state.pose_optimize_ms = metrics.pose_optimize_ms;
        state.relocalization_ms = metrics.relocalization_ms;
        state.relocalization_candidates = metrics.relocalization_candidates;
        state.local_landmarks_considered = metrics.local_landmarks_considered;
        state.backend_inliers = metrics.inliers;
        if (p.camera.rigBodyCount() > 1) {
            state.lens_inliers = {
                s_base < metrics.sensor_inliers.size() ? metrics.sensor_inliers[s_base] : 0,
                (s_base + 1u) < metrics.sensor_inliers.size() ? metrics.sensor_inliers[s_base + 1u] : 0,
            };
        } else {
            state.lens_inliers = metrics.sensor_inliers;
        }
        state.rmse = metrics.rmse_px;
        state.image_rmse = metrics.rmse_px;

        {
            std::lock_guard lock(p.engine->map().mutex);
            state.keyframes = p.engine->map().numKeyframes();
            state.map_points = p.engine->map().numLandmarks();
            out.landmarks = state.map_points;
        }

        ++p.sift_frames_total;
        if (!p.klt_rig_entered_cooldown && p.klt_cooldown_remaining > 0)
            --p.klt_cooldown_remaining;
        if (p.klt_rig_hit_kf_due && !metrics.inserted_keyframe && !p.klt_clip_disabled && !p.engine->hasLiveRigVi())
            p.klt_cooldown_remaining = std::max<size_t>(p.klt_cooldown_remaining, 1);
        p.klt_rig_hit_kf_due = false;
        p.klt_rig_entered_cooldown = false;
        const bool klt_allowed_next = p.klt_enabled && !p.klt_clip_disabled && p.klt_cooldown_remaining == 0;
        const bool klt_ready_next =
            klt_allowed_next && p.engine->canUseKltNonKeyframe(p.active_clip_id, body_idx);
        if (klt_ready_next && (p.klt_rig_curr_pyr_pair == frame.pair_index || klt_lens_rgb != nullptr)) {
            if (p.klt_rig_curr_pyr_pair == frame.pair_index) {
                std::swap(p.klt_rig_prev_pyr, p.klt_rig_curr_pyr);
            } else {
                if (!p.klt_workspace)
                    p.klt_workspace = std::make_unique<cuda::KltSe2Workspace>();
                bool any_cuda = false;
                for (unsigned lens = 0; lens < 2; ++lens) {
                    const unsigned s = s_base + lens;
                    if (!p.camera.usesSensor(s))
                        continue;
                    const auto& rgb = (*klt_lens_rgb)[lens];
                    if (rgb.is_valid() && rgb.ndim() == 3 && rgb.shape()[2] == 3 &&
                        rgb.dtype() == core::DataType::UInt8 &&
                        int(rgb.shape()[1]) == p.camera.width(s) && int(rgb.shape()[0]) == p.camera.height(s)) {
                        cuda::buildGrayPyramidU8(rgb, p.klt_rig_prev_pyr[lens], p.klt_workspace->stream(),
                                                 /*sync=*/false, p.klt_workspace.get());
                        if (rgb.device() == core::Device::CUDA)
                            any_cuda = true;
                    } else {
                        p.klt_rig_prev_pyr[lens] = {};
                    }
                }
                if (any_cuda)
                    (void)cudaStreamSynchronize(p.klt_workspace->stream());
            }
            bool all_valid = true;
            for (unsigned lens = 0; lens < 2; ++lens) {
                const unsigned s = s_base + lens;
                if (p.camera.usesSensor(s) && !p.klt_rig_prev_pyr[lens].valid())
                    all_valid = false;
            }
            p.klt_rig_prev_valid = all_valid;
            p.klt_streak = 0;
        } else {
            p.klt_rig_prev_valid = false;
            p.klt_streak = 0;
        }
        p.klt_rig_curr_pyr_pair = UINT64_MAX;
        // Before VI lock, only the first queued frame after a keyframe needs SIFT.
        p.skip_eager_prepare.store(klt_allowed_next && p.engine->hasKltTrackingSupport(p.active_clip_id, body_idx),
                                   std::memory_order_release);

        out.initialized = metrics.status != engine::TrackingStatus::Initializing;
        out.lost = metrics.status == engine::TrackingStatus::Lost;
        out.pose_valid = metrics.pose_valid;
        out.last_frame_was_keyframe = metrics.inserted_keyframe;
        out.matches = metrics.inliers;
        out.inliers = metrics.inliers;
        if (metrics.pose_valid) {
            out.rotation = metrics.pose_cw.R;
            out.center = metrics.pose_cw.center();
        }
        if (metrics.status == engine::TrackingStatus::Tracking) {
            out.reason = "tracking";
        } else if (metrics.status == engine::TrackingStatus::Lost) {
            out.reason = "lost";
        } else {
            switch (metrics.init_status) {
            case engine::InitStatus::WaitingForFeatures:
                out.reason = "Waiting for a sharper, textured frame…";
                break;
            case engine::InitStatus::RefPromotedSharper:
                out.reason = "Sharper start frame found — updating anchor…";
                break;
            case engine::InitStatus::WaitingForSharperCommit:
                out.reason = "Waiting for a sharper frame to lock map…";
                break;
            case engine::InitStatus::WaitingForMotion:
                out.reason = metrics.init_sharp_promotions > 0
                                 ? "Sharp start frame locked — move sideways to establish depth"
                                 : "Move sideways to establish depth";
                break;
            case engine::InitStatus::Initialized:
            case engine::InitStatus::None:
                out.reason = "Move sideways to establish depth";
                break;
            }
        }
        return out;
    }

    std::optional<Eigen::Vector3d> Tracker::rigImageUp(double timestamp) const {
        return impl_->motion.imageUp(timestamp);
    }

    void Tracker::publishSnapshot(Snapshot& state, bool force_bulk) {
        impl_->publishMonoSnapshot(state, force_bulk);
    }

    engine::SlamMap& Tracker::map() { return impl_->engine->map(); }

    const engine::SlamMap& Tracker::map() const { return impl_->engine->map(); }

    engine::CameraModel Tracker::cameraModel() const { return impl_->engine->camera(); }

    std::vector<Tracker::SlamKeyframePose> Tracker::slamKeyframePoses() const {
        std::vector<SlamKeyframePose> out;
        if (!impl_ || !impl_->engine)
            return out;
        const auto& m = impl_->engine->map();
        std::lock_guard lock(m.mutex);
        out.reserve(m.keyframes.size());
        for (const uint32_t id : m.keyframe_order) {
            const auto kf = m.getKeyframe(id);
            if (!kf || kf->erased)
                continue;
            out.push_back({kf->frame_id, kf->timestamp, kf->pose_cw.R, kf->pose_cw.t});
        }
        std::sort(out.begin(), out.end(),
                  [](const SlamKeyframePose& a, const SlamKeyframePose& b) { return a.timestamp < b.timestamp; });
        return out;
    }

    std::vector<Tracker::SlamKeyframePose> Tracker::trackedTrajectoryPoses() const {
        std::vector<SlamKeyframePose> out;
        if (!impl_ || !impl_->engine)
            return out;
        const auto& m = impl_->engine->map();
        std::lock_guard lock(m.mutex);
        out.reserve(m.trajectory.size());
        const auto resolved = m.resolveTrajectoryPoses();
        for (size_t ti = 0; ti < m.trajectory.size(); ++ti) {
            const auto& rec = m.trajectory[ti];
            if (rec.pruned)
                continue;
            const engine::SE3& pose = resolved[ti];
            if (!pose.R.allFinite() || !pose.t.allFinite())
                continue;
            out.push_back({rec.frame_id, rec.timestamp, pose.R, pose.t});
        }
        std::sort(out.begin(), out.end(),
                  [](const SlamKeyframePose& a, const SlamKeyframePose& b) { return a.timestamp < b.timestamp; });
        return out;
    }

    rig::MapSnapshot Tracker::rigMap(bool bulk, bool include_depth_provenance, bool incremental,
                                     const std::unordered_set<uint64_t>* depth_view_pairs,
                                     const std::unordered_set<uint64_t>* refresh_depth_pairs,
                                     const std::unordered_set<uint64_t>* sparse_obs_pairs) const {
        auto& p = *impl_;
        if (!p.rig_options)
            throw std::logic_error("Rig snapshot requested from a monocular tracker");
        const auto rs_state = p.engine->rollingShutterState();
        const auto wait_begin = std::chrono::steady_clock::now();
        auto& map = p.engine->map();
        std::unique_lock lock(map.mutex);
        const auto locked = std::chrono::steady_clock::now();

        rig::MapSnapshot result;
        result.map_lock_wait_ms = std::chrono::duration<double, std::milli>(locked - wait_begin).count();
        result.geometry_version = map.geometry_version;
        result.warp_epoch = map.warp_epoch;
        result.rolling_shutter_readout_s = rs_state.calibrated ? rs_state.readout_s : 0.0;
        result.rolling_shutter_residual_reduction = rs_state.calibrated ? rs_state.residual_reduction : 0.0;
        result.covisibility_changed = false;
        result.graph_complete = false;

        struct RigProvWork {
            engine::ProvenanceLink rec;
            uint64_t pair_a = 0;
            uint64_t pair_b = 0;
            uint8_t sensor_a = 0;
            uint8_t sensor_b = 0;
            uint32_t phys_a = 0;
            uint32_t phys_b = 0;
            Eigen::Vector3d bearing_a = Eigen::Vector3d::UnitZ();
            Eigen::Vector3d bearing_b = Eigen::Vector3d::UnitZ();
            Eigen::Vector2d pixel_a = Eigen::Vector2d::Zero();
            Eigen::Vector2d pixel_b = Eigen::Vector2d::Zero();
        };
        std::vector<RigProvWork> prov_work;
        std::unordered_set<uint32_t> live_kf_ids;
        bool any_kf_removed_for_prov = false;
        std::chrono::steady_clock::time_point prov_start{};

        const bool complete = !incremental || !p.rig_published_initialized || map.publication_reset ||
                              map.warp_epoch != p.rig_published_warp_epoch ||
                              map.trajectory.size() < p.rig_published_trajectory_size;
        const bool selective_depth = include_depth_provenance && depth_view_pairs != nullptr &&
                                     refresh_depth_pairs != nullptr;
        if (bulk) {
            // Export tracked rig poses (complete or genuinely incremental delta).
            result.poses_complete = complete;
            if (result.poses_complete) {
                result.poses.reserve(map.trajectory.size());
                p.rig_published_poses.clear();
                const auto resolved_poses = map.resolveTrajectoryPoses();
                for (size_t ti = 0; ti < map.trajectory.size(); ++ti) {
                    const auto& rec = map.trajectory[ti];
                    if (rec.pruned)
                        continue;
                    const engine::SE3& pose_cw = resolved_poses[ti];
                    const auto kin = estimateTrajectoryKinematics(map.trajectory, resolved_poses, 0, ti, rs_state);
                    rig::FramePose fp{rec.frame_id, rec.timestamp, pose_cw.R, pose_cw.center(),
                                      kin.omega_rig, kin.velocity_world,
                                      kin.has_omega_rig, kin.has_velocity_world, kin.omega_from_gyro};
                    p.rig_published_poses[fp.pair_index] = fp;
                    result.poses.push_back(fp);
                    p.rig_published_max_pair = std::max(p.rig_published_max_pair, fp.pair_index);
                }
            } else {
                std::vector<size_t> candidate_indices;
                collectDirtyTrajectoryIndices(map, p.rig_published_trajectory_size, candidate_indices);
                result.poses.reserve(candidate_indices.size());
                size_t resolved_base = 0;
                const auto resolved_poses =
                    candidate_indices.empty()
                        ? std::vector<engine::SE3>{}
                        : map.resolveTrajectoryPosesFrom(candidate_indices.front(), resolved_base);
                for (const size_t idx : candidate_indices) {
                    const auto& rec = map.trajectory[idx];
                    if (rec.pruned) {
                        p.rig_published_poses.erase(rec.frame_id);
                        continue;
                    }
                    const engine::SE3& pose_cw = resolved_poses[idx - resolved_base];
                    const auto kin =
                        estimateTrajectoryKinematics(map.trajectory, resolved_poses, resolved_base, idx, rs_state);
                    rig::FramePose fp{rec.frame_id, rec.timestamp, pose_cw.R, pose_cw.center(),
                                      kin.omega_rig, kin.velocity_world,
                                      kin.has_omega_rig, kin.has_velocity_world, kin.omega_from_gyro};
                    auto it = p.rig_published_poses.find(fp.pair_index);
                    const bool changed =
                        it == p.rig_published_poses.end() ||
                        (it->second.center - fp.center).squaredNorm() > 1e-12 ||
                        (it->second.rotation - fp.rotation).squaredNorm() > 1e-12 ||
                        it->second.has_omega_rig != fp.has_omega_rig ||
                        (fp.has_omega_rig && (it->second.omega_rig - fp.omega_rig).squaredNorm() > 1e-12) ||
                        it->second.has_velocity_world != fp.has_velocity_world ||
                        (fp.has_velocity_world && (it->second.velocity_world - fp.velocity_world).squaredNorm() > 1e-12);
                    if (changed) {
                        p.rig_published_poses[fp.pair_index] = fp;
                        result.poses.push_back(fp);
                    }
                    p.rig_published_max_pair = std::max(p.rig_published_max_pair, fp.pair_index);
                }
            }

            // Export landmarks (complete or incremental).
            result.points_complete = complete;
            if (complete) {
                result.points.reserve(map.landmarks.size());
                for (const auto& [id, lm] : map.landmarks) {
                    if (!lm || lm->erased || !lm->position.allFinite())
                        continue;
                    result.points.push_back(packMapPoint(id, *lm));
                }
            } else {
                result.removed_point_ids.reserve(map.removed_landmarks.size());
                for (const uint32_t id : map.removed_landmarks)
                    result.removed_point_ids.push_back(id);
                result.points.reserve(map.dirty_landmarks.size());
                for (const uint32_t id : map.dirty_landmarks) {
                    if (const auto lm = map.getLandmark(id); lm && lm->position.allFinite())
                        result.points.push_back(packMapPoint(id, *lm));
                    else
                        result.removed_point_ids.push_back(id);
                }
            }

            // Export covisibility graph keyed by exact source pair_index (kf->frame_id).
            // Full graph rebuilds run only on complete sync / reset / loop warp / finalization;
            // live ticks export only changed keyframe rows and skip depth-only covisibility maps
            // unless depth provenance is requested.
            const auto cov_start = std::chrono::steady_clock::now();
            std::unordered_set<uint64_t> effective_refresh_pairs;
            if (selective_depth) {
                effective_refresh_pairs = complete ? *depth_view_pairs : *refresh_depth_pairs;
                for (const auto& pose : result.poses) {
                    if (depth_view_pairs->contains(pose.pair_index))
                        effective_refresh_pairs.insert(pose.pair_index);
                }
            }
            if (include_depth_provenance && (!selective_depth || !effective_refresh_pairs.empty())) {
                result.landmark_replacements.reserve(map.landmark_replacements.size());
                for (const auto& [old_id, new_id] : map.landmark_replacements)
                    result.landmark_replacements.emplace(old_id, new_id);
                result.landmark_erasures.reserve(map.landmark_erasures.size());
                for (const auto& [id, reason] : map.landmark_erasures)
                    result.landmark_erasures.emplace(id, reason);
            }
            if (complete) {
                p.rig_kf_id_to_pair.clear();
                p.rig_kf_id_to_pair.reserve(map.keyframes.size());
                for (const auto& [id, kf] : map.keyframes) {
                    if (kf && !kf->erased)
                        p.rig_kf_id_to_pair[id] = kf->frame_id;
                }
                result.graph_complete = true;
                result.covisibility_changed = true;
                result.graph_changes.reserve(map.keyframes.size());
                for (const auto& [id, kf] : map.keyframes) {
                    if (!kf || kf->erased)
                        continue;
                    const uint64_t pair = kf->frame_id;
                    CovisibilityEdgeChanges edge_row;
                    edge_row.pair_index = pair;
                    edge_row.timestamp = kf->timestamp;
                    edge_row.slam_keyframe_id = id;
                    edge_row.complete = true;
                    edge_row.neighbours.reserve(kf->ordered_covisibles.size());
                    std::vector<std::pair<uint64_t, unsigned>>* weights = nullptr;
                    std::vector<uint64_t>* pairs = nullptr;
                    const bool want_depth_cov =
                        include_depth_provenance && (!selective_depth || effective_refresh_pairs.contains(pair));
                    if (want_depth_cov) {
                        pairs = &result.depth_covisibility_neighbour_pairs[pair];
                        pairs->reserve(kf->ordered_covisibles.size());
                        if (!selective_depth) {
                            result.slam_keyframe_id_by_pair[pair] = id;
                            result.slam_keyframe_time_by_pair[pair] = kf->timestamp;
                            weights = &result.depth_covisibility_neighbour_weights[pair];
                            weights->reserve(kf->ordered_covisibles.size());
                        }
                    }
                    for (const auto& [nb_id, w] : kf->ordered_covisibles) {
                        const auto it = p.rig_kf_id_to_pair.find(nb_id);
                        if (it == p.rig_kf_id_to_pair.end())
                            continue;
                        edge_row.neighbours.push_back({it->second, w});
                        if (pairs)
                            pairs->push_back(it->second);
                        if (weights)
                            weights->emplace_back(it->second, w);
                    }
                    result.graph_changes.push_back(std::move(edge_row));
                }
            } else {
                for (const uint32_t rid : map.removed_keyframes)
                    p.rig_kf_id_to_pair.erase(rid);
                for (const uint32_t cid : map.dirty_covisibility_keyframes) {
                    if (const auto kf = map.getKeyframe(cid))
                        p.rig_kf_id_to_pair[cid] = kf->frame_id;
                }
                for (const uint32_t kid : map.dirty_keyframes) {
                    if (const auto kf = map.getKeyframe(kid))
                        p.rig_kf_id_to_pair[kid] = kf->frame_id;
                }
                if (!map.dirty_covisibility_keyframes.empty() || !map.removed_keyframe_pairs.empty()) {
                    result.graph_complete = false;
                    result.covisibility_changed = true;
                    result.removed_graph_pairs.assign(map.removed_keyframe_pairs.begin(),
                                                      map.removed_keyframe_pairs.end());
                    result.graph_changes.reserve(map.dirty_covisibility_keyframes.size());
                    for (const uint32_t id : map.dirty_covisibility_keyframes) {
                        const auto kf = map.getKeyframe(id);
                        if (!kf)
                            continue;
                        CovisibilityEdgeChanges edge_row;
                        edge_row.pair_index = kf->frame_id;
                        edge_row.timestamp = kf->timestamp;
                        edge_row.slam_keyframe_id = id;
                        edge_row.complete = true;
                        edge_row.neighbours.reserve(kf->ordered_covisibles.size());
                        for (const auto& [nb_id, w] : kf->ordered_covisibles) {
                            const auto it = p.rig_kf_id_to_pair.find(nb_id);
                            if (it == p.rig_kf_id_to_pair.end())
                                continue;
                            edge_row.neighbours.push_back({it->second, w});
                        }
                        result.graph_changes.push_back(std::move(edge_row));
                    }
                }
                if (include_depth_provenance) {
                    for (const auto& [id, kf] : map.keyframes) {
                        if (!kf || kf->erased)
                            continue;
                        const uint64_t pair = kf->frame_id;
                        p.rig_kf_id_to_pair[id] = pair;
                        if (selective_depth && !effective_refresh_pairs.contains(pair))
                            continue;
                        auto& pairs = result.depth_covisibility_neighbour_pairs[pair];
                        pairs.reserve(kf->ordered_covisibles.size());
                        std::vector<std::pair<uint64_t, unsigned>>* weights = nullptr;
                        if (!selective_depth) {
                            result.slam_keyframe_id_by_pair[pair] = id;
                            result.slam_keyframe_time_by_pair[pair] = kf->timestamp;
                            weights = &result.depth_covisibility_neighbour_weights[pair];
                            weights->reserve(kf->ordered_covisibles.size());
                        }
                        for (const auto& [nb_id, w] : kf->ordered_covisibles) {
                            const auto it = p.rig_kf_id_to_pair.find(nb_id);
                            if (it == p.rig_kf_id_to_pair.end())
                                continue;
                            pairs.push_back(it->second);
                            if (weights)
                                weights->emplace_back(it->second, w);
                        }
                    }
                }
            }
            result.covisibility_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - cov_start)
                                         .count();

            // Copy raw depth observations & provenance endpoints under lock; Jacobian math runs lock-free below.
            if (include_depth_provenance) {
                prov_start = std::chrono::steady_clock::now();
                auto& handoff = result.provenance_handoff;
                handoff.live_keyframe_pair_indices.reserve(map.keyframes.size());
                live_kf_ids.reserve(map.keyframes.size());

                std::unordered_set<uint64_t> needed_obs_pairs;
                if (selective_depth && !effective_refresh_pairs.empty()) {
                    constexpr size_t kMaxAnchorSources = 11;
                    // Build timestamp index for observed depth-view keyframes (used only when
                    // a refreshed view has fewer than kMaxAnchorSources covisible neighbors).
                    std::vector<std::pair<double, uint64_t>> depth_view_times;
                    std::unordered_map<uint64_t, double> refresh_times;
                    depth_view_times.reserve(depth_view_pairs->size());
                    refresh_times.reserve(effective_refresh_pairs.size());
                    for (const auto& [_, kf] : map.keyframes) {
                        if (!kf || kf->erased)
                            continue;
                        const uint64_t pair = kf->frame_id;
                        if (effective_refresh_pairs.contains(pair))
                            refresh_times[pair] = kf->timestamp;
                        if (depth_view_pairs->contains(pair)) {
                            const bool has_obs = std::any_of(kf->landmark_ids.begin(), kf->landmark_ids.end(),
                                                             [](uint32_t id) { return id != 0; });
                            if (has_obs && std::isfinite(kf->timestamp))
                                depth_view_times.emplace_back(kf->timestamp, pair);
                        }
                    }
                    needed_obs_pairs.reserve(effective_refresh_pairs.size() * kMaxAnchorSources);
                    for (const uint64_t pair : effective_refresh_pairs) {
                        std::vector<uint64_t> sources;
                        sources.reserve(kMaxAnchorSources);
                        sources.push_back(pair);
                        const auto unseen = [&](const uint64_t other) {
                            return std::find(sources.begin(), sources.end(), other) == sources.end();
                        };
                        if (const auto it = result.depth_covisibility_neighbour_pairs.find(pair);
                            it != result.depth_covisibility_neighbour_pairs.end()) {
                            for (const uint64_t other : it->second) {
                                if (unseen(other))
                                    sources.push_back(other);
                                if (sources.size() == kMaxAnchorSources)
                                    break;
                            }
                        }
                        if (sources.size() < kMaxAnchorSources && !depth_view_times.empty()) {
                            if (const auto tit = refresh_times.find(pair);
                                tit != refresh_times.end() && std::isfinite(tit->second)) {
                                std::vector<std::pair<double, uint64_t>> temporal;
                                temporal.reserve(depth_view_times.size());
                                for (const auto& [ts, other] : depth_view_times) {
                                    if (unseen(other))
                                        temporal.emplace_back(std::abs(ts - tit->second), other);
                                }
                                const size_t take = std::min(kMaxAnchorSources - sources.size(), temporal.size());
                                std::partial_sort(temporal.begin(), temporal.begin() + take, temporal.end());
                                for (size_t i = 0; i < take; ++i)
                                    sources.push_back(temporal[i].second);
                            }
                        }
                        needed_obs_pairs.insert(sources.begin(), sources.end());
                    }
                }

                // Avoid reallocating and copying the dense observation array under the map lock.
                size_t mapped_rows = 0;
                for (const auto& [_, kf] : map.keyframes) {
                    if (!kf || kf->erased)
                        continue;
                    if (selective_depth && !needed_obs_pairs.contains(kf->frame_id))
                        continue;
                    mapped_rows += std::count_if(kf->landmark_ids.begin(), kf->landmark_ids.end(),
                                                 [](uint32_t id) { return id != 0; });
                }
                result.keyframe_depth_observations.reserve(mapped_rows);
                for (const auto& [id, kf] : map.keyframes) {
                    if (!kf || kf->erased)
                        continue;
                    live_kf_ids.insert(id);
                    handoff.live_keyframe_pair_indices.push_back(kf->frame_id);
                    ++handoff.keyframes_unique_source_frame;
                    if (selective_depth && !needed_obs_pairs.contains(kf->frame_id))
                        continue;
                    for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
                        const uint32_t lm_id = kf->landmark_ids[i];
                        if (lm_id == 0)
                            continue;
                        const auto lm = map.getLandmark(lm_id);
                        if (!lm || !lm->position.allFinite())
                            continue;
                        const auto& obs = kf->observations[i];
                        result.keyframe_depth_observations.push_back({
                            lm_id,
                            static_cast<unsigned>(obs.sensor % 2u),
                            uint32_t(i),
                            obs.bearing_sensor,
                            lm->position,
                            obs.physical_group,
                            kf->frame_id,
                            obs.immutableRawPixel(),
                        });
                    }
                }
                std::sort(handoff.live_keyframe_pair_indices.begin(), handoff.live_keyframe_pair_indices.end());
                handoff.keyframe_measured_observations = result.keyframe_depth_observations.size();

                handoff.provenance_records = map.provenance.size();
                if (!p.rig_published_initialized || map.publication_reset ||
                    map.provenance.size() < p.rig_published_prov_count ||
                    (p.rig_endpoint_cache.empty() && p.rig_published_prov_count > 0)) {
                    p.rig_published_prov_count = 0;
                    p.rig_prov_dropped_missing_kf = 0;
                    p.rig_prov_dropped_unmapped_face = 0;
                    p.rig_prov_dropped_invalid_jac = 0;
                    p.rig_prov_dropped_same_view = 0;
                    p.rig_cached_observation_links.clear();
                }
                const size_t new_prov = map.provenance.size() - p.rig_published_prov_count;
                prov_work.reserve(new_prov);
                for (size_t pi = p.rig_published_prov_count; pi < map.provenance.size(); ++pi) {
                    const auto& rec = map.provenance[pi];
                    const auto ka = map.getKeyframe(rec.kf_a);
                    const auto kb = map.getKeyframe(rec.kf_b);
                    if (!ka || !kb || rec.obs_a >= ka->observations.size() || rec.obs_b >= kb->observations.size()) {
                        ++p.rig_prov_dropped_missing_kf;
                        continue;
                    }
                    const auto& oa = ka->observations[rec.obs_a];
                    const auto& ob = kb->observations[rec.obs_b];
                    prov_work.push_back({
                        rec,
                        ka->frame_id,
                        kb->frame_id,
                        oa.sensor,
                        ob.sensor,
                        oa.physical_group,
                        ob.physical_group,
                        oa.bearing_sensor,
                        ob.bearing_sensor,
                        oa.pixel,
                        ob.pixel,
                    });
                }
                p.rig_published_prov_count = map.provenance.size();
            } else if (!incremental) {
                // On forced full-map snapshots (including --no-dense rig runs), still export
                // per-keyframe 2D feature observations so COLMAP export preserves real tracks.
                size_t mapped_rows = 0;
                for (const auto& [_, kf] : map.keyframes) {
                    if (!kf || kf->erased)
                        continue;
                    mapped_rows += std::count_if(kf->landmark_ids.begin(), kf->landmark_ids.end(),
                                                 [](uint32_t id) { return id != 0; });
                }
                result.keyframe_depth_observations.reserve(mapped_rows);
                for (const auto& [_, kf] : map.keyframes) {
                    if (!kf || kf->erased)
                        continue;
                    for (size_t i = 0; i < kf->landmark_ids.size(); ++i) {
                        const uint32_t lm_id = kf->landmark_ids[i];
                        if (lm_id == 0)
                            continue;
                        const auto lm = map.getLandmark(lm_id);
                        if (!lm || !lm->position.allFinite())
                            continue;
                        const auto& obs = kf->observations[i];
                        result.keyframe_depth_observations.push_back({
                            lm_id,
                            static_cast<unsigned>(obs.sensor % 2u),
                            uint32_t(i),
                            obs.bearing_sensor,
                            lm->position,
                            obs.physical_group,
                            kf->frame_id,
                            obs.immutableRawPixel(),
                        });
                    }
                }
            }

            // Preserve measured raw KLT anchor associations on non-keyframe exported display pairs
            // (Astra SLAM P0.1: eliminates the 91% keyframe-vs-display-sample intersection drop so
            // COLMAP export and SfmFreeSpaceCarver receive the full multi-view measurement graph).
            if (sparse_obs_pairs != nullptr && !sparse_obs_pairs->empty() && !map.trajectory.empty()) {
                std::unordered_set<uint64_t> kf_emitted_pairs;
                kf_emitted_pairs.reserve(map.keyframes.size());
                for (const auto& obs : result.keyframe_depth_observations)
                    kf_emitted_pairs.insert(obs.pair_index);
                auto resolve_lm_id = [&](uint32_t lm_id) -> uint32_t {
                    for (int hop = 0; hop < 32; ++hop) {
                        const auto it = map.landmark_replacements.find(lm_id);
                        if (it == map.landmark_replacements.end() || it->second == lm_id)
                            break;
                        lm_id = it->second;
                    }
                    return lm_id;
                };
                size_t traj_obs_est = 0;
                for (const auto& rec : map.trajectory) {
                    if (!rec.pruned && !rec.anchors.empty() &&
                        sparse_obs_pairs->contains(rec.frame_id) && !kf_emitted_pairs.contains(rec.frame_id)) {
                        traj_obs_est += rec.anchors.size();
                    }
                }
                result.trajectory_sparse_observations.reserve(traj_obs_est);
                for (const auto& rec : map.trajectory) {
                    if (rec.pruned || rec.anchors.empty() ||
                        !sparse_obs_pairs->contains(rec.frame_id) || kf_emitted_pairs.contains(rec.frame_id)) {
                        continue;
                    }
                    for (const auto& a : rec.anchors) {
                        if (a.lm_id == 0)
                            continue;
                        const uint32_t canon_id = resolve_lm_id(a.lm_id);
                        const auto lm = map.getLandmark(canon_id);
                        if (!lm || lm->erased || !lm->position.allFinite())
                            continue;
                        const Eigen::Vector2d raw_px(double(a.u), double(a.v));
                        if (!raw_px.allFinite())
                            continue;
                        result.trajectory_sparse_observations.push_back(rig::TrajectorySparseObservation{
                            .pair_index = rec.frame_id,
                            .landmark_id = canon_id,
                            .lens = static_cast<unsigned>(a.sensor % 2u),
                            .pixel = raw_px,
                        });
                    }
                }
            }

            any_kf_removed_for_prov = !map.removed_keyframes.empty();
            clearMapDirtySets(map);
            p.rig_published_trajectory_size = map.trajectory.size();
            p.rig_published_warp_epoch = map.warp_epoch;
            p.rig_published_initialized = true;
            if (bulk && include_depth_provenance && any_kf_removed_for_prov && !p.rig_cached_observation_links.empty()) {
                const size_t before_prune = p.rig_cached_observation_links.size();
                std::erase_if(p.rig_cached_observation_links, [&](const rig::MapObservationLink& link) {
                    return !live_kf_ids.contains(link.slam_keyframe_a) || !live_kf_ids.contains(link.slam_keyframe_b);
                });
                p.rig_prov_dropped_missing_kf += before_prune - p.rig_cached_observation_links.size();
            }
        }

        // Export current tracked frame's pose & depth observations.
        const auto& curr = p.engine->currentFrame();
        if (curr.pose_valid) {
            if (!bulk) {
                result.poses.push_back({curr.frame_id, curr.timestamp, curr.pose_cw.R, curr.pose_cw.center()});
            }
            for (size_t i = 0; i < curr.landmark_ids.size(); ++i) {
                const uint32_t lm_id = curr.landmark_ids[i];
                if (lm_id == 0)
                    continue;
                const auto lm = map.getLandmark(lm_id);
                if (!lm || !lm->position.allFinite())
                    continue;
                const auto& obs = curr.observations[i];
                result.depth_observations.push_back({
                    lm_id,
                    static_cast<unsigned>(obs.sensor % 2u),
                    uint32_t(i),
                    obs.bearing_sensor,
                    lm->position,
                    obs.physical_group,
                    curr.frame_id,
                    obs.pixel,
                });
            }
        }

        // Release map.mutex before Jacobian / provenance link projection so tracking & local BA never block.
        lock.unlock();

        if (bulk && include_depth_provenance) {
            auto& handoff = result.provenance_handoff;
            auto lookup_rig_endpoint = [&](const uint32_t kf_id, const uint64_t pair_index, const uint32_t obs_idx,
                                           const uint8_t sensor, const Eigen::Vector3d& bearing,
                                           const Eigen::Vector2d& pixel) -> const Impl::CachedRigEndpoint& {
                const uint64_t key = (uint64_t(kf_id) << 32) | obs_idx;
                auto [it, inserted] = p.rig_endpoint_cache.emplace(key, Impl::CachedRigEndpoint{});
                if (inserted) {
                    const auto mapped = rigMapMeasuredDepthEndpoint(
                        pair_index, static_cast<unsigned>(sensor % 2u), bearing.x(), bearing.y(), bearing.z());
                    if (!mapped) {
                        it->second.status = 2;
                    } else {
                        const size_t body_idx = p.camera.rigBodyIndex(sensor);
                        const auto& body_opts =
                            body_idx < p.rig_bodies.size() ? p.rig_bodies[body_idx] : *p.rig_options;
                        const auto& lc = body_opts.cameras[mapped->lens];
                        const auto jac = rigRawToCubeJacobian(lc.calibration, lc.image, lc.inverse_branch, pixel, mapped->face);
                        if (!jac) {
                            it->second.status = 3;
                        } else {
                            it->second.status = 1;
                            it->second.depth_view_id = mapped->depth_view_id;
                            it->second.lens = uint8_t(mapped->lens);
                            it->second.face = uint8_t(mapped->face);
                            it->second.jj_t = (*jac) * jac->transpose();
                        }
                    }
                }
                return it->second;
            };

            p.rig_cached_observation_links.reserve(p.rig_cached_observation_links.size() + prov_work.size());
            for (const auto& item : prov_work) {
                const auto& rec = item.rec;
                const auto& ea = lookup_rig_endpoint(rec.kf_a, item.pair_a, rec.obs_a,
                                                     item.sensor_a, item.bearing_a, item.pixel_a);
                const auto& eb = lookup_rig_endpoint(rec.kf_b, item.pair_b, rec.obs_b,
                                                     item.sensor_b, item.bearing_b, item.pixel_b);
                if (ea.status == 2 || eb.status == 2) {
                    ++p.rig_prov_dropped_unmapped_face;
                    continue;
                }
                if (ea.status != 1 || eb.status != 1) {
                    ++p.rig_prov_dropped_invalid_jac;
                    continue;
                }
                if (ea.depth_view_id == eb.depth_view_id) {
                    ++p.rig_prov_dropped_same_view;
                    continue;
                }
                rig::MapObservationLink link;
                link.observation_id = rec.observation_id;
                link.track_id = rec.chain_id;
                link.chain_id_a = rec.chain_id;
                link.chain_id_b = rec.chain_id;
                link.depth_view_a = ea.depth_view_id;
                link.depth_view_b = eb.depth_view_id;
                link.slam_keyframe_a = rec.kf_a;
                link.slam_keyframe_b = rec.kf_b;
                link.keypoint_a = rec.obs_a;
                link.keypoint_b = rec.obs_b;
                link.slam_keypoint_a = rec.obs_a;
                link.slam_keypoint_b = rec.obs_b;
                link.physical_keypoint_index_a = item.phys_a;
                link.physical_keypoint_index_b = item.phys_b;
                link.physical_observation_id_a = rigPhysicalObservationId(item.pair_a, ea.lens, item.phys_a);
                link.physical_observation_id_b = rigPhysicalObservationId(item.pair_b, eb.lens, item.phys_b);
                link.pair_index_a = item.pair_a;
                link.pair_index_b = item.pair_b;
                link.lens_a = ea.lens;
                link.lens_b = eb.lens;
                link.face_a = ea.face;
                link.face_b = eb.face;
                link.origin = uint8_t(rec.origin);
                link.image_sigma_px = 0.5f * (rec.sigma_a + rec.sigma_b);
                const double va = std::max(0.0625, double(rec.sigma_a) * double(rec.sigma_a));
                const double vb = std::max(0.0625, double(rec.sigma_b) * double(rec.sigma_b));
                link.endpoint_covariance_a = va * ea.jj_t;
                link.endpoint_covariance_b = vb * eb.jj_t;
                link.rectified_covariance = 0.5 * (link.endpoint_covariance_a + link.endpoint_covariance_b);
                const double rv = 0.5 * (link.rectified_covariance(0, 0) + link.rectified_covariance(1, 1));
                if (!std::isfinite(rv))
                    continue;
                link.empirical_weight = float(1.0 / std::sqrt(std::max(1.0, rv)));
                p.rig_cached_observation_links.push_back(link);
            }
            if (depth_view_pairs != nullptr) {
                for (const auto& link : p.rig_cached_observation_links) {
                    if (depth_view_pairs->contains(link.pair_index_a) &&
                        depth_view_pairs->contains(link.pair_index_b)) {
                        result.observation_links.push_back(link);
                    }
                }
            } else {
                result.observation_links = p.rig_cached_observation_links;
            }
            handoff.dropped_missing_keyframe = p.rig_prov_dropped_missing_kf;
            handoff.dropped_unmapped_face = p.rig_prov_dropped_unmapped_face;
            handoff.dropped_invalid_jacobian = p.rig_prov_dropped_invalid_jac;
            handoff.dropped_same_depth_view = p.rig_prov_dropped_same_view;
            handoff.links_emitted = result.observation_links.size();
            if (any_kf_removed_for_prov) {
                std::erase_if(p.rig_endpoint_cache, [&](const auto& e) {
                    return !live_kf_ids.contains(uint32_t(e.first >> 32));
                });
            }
            result.provenance_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - prov_start)
                                       .count();
        }

        result.map_export_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - locked)
                                   .count();
        return result;
    }

    GravityAlignment Tracker::finish(Snapshot& state, const std::function<void()>& publish,
                                     const std::function<bool(engine::SlamMap&, engine::CameraModel&)>& on_refine_camera,
                                     const RecordingMetadata* metadata) {
        GravityAlignment flight_gravity;
        auto& p = *impl_;
        state.phase = SlamPhase::Refining;
        state.state = "Refining";
        state.message = "Finishing map optimization";
        publish();
        p.engine->drainMapping([&] {
            if (!p.rig_options)
                p.publishMonoSnapshot(state, false);
            publish();
        });
        p.neural_place_lease = {};
        p.sky_tracker.release();
        p.drainHrLuma();
        p.clearPendingInitHrLuma();
        bool has_highres_sources = false;
        if (!p.rig_options && p.camera.monoCameraCount() == 1) {
            const Calibration trk_cal = p.engine->camera().monoCalibration(0);
            const int trk_max = std::max(trk_cal.width, trk_cal.height);
            if (trk_max > 0) {
                size_t active_kfs = 0;
                size_t usable_hr_kfs = 0;
                std::unordered_map<std::string, bool> file_exists_cache;
                auto has_readable_file = [&](const std::filesystem::path& path) -> bool {
                    if (path.empty())
                        return false;
                    const std::string key = core::path_to_utf8(path);
                    if (const auto it = file_exists_cache.find(key); it != file_exists_cache.end())
                        return it->second;
                    std::error_code ec;
                    bool ok = core::native_fs::is_regular_file(path, ec) && !ec;
                    if (ok) {
                        std::ifstream probe(lfs::core::native_fs::native_path(path), std::ios::binary);
                        ok = probe.good();
                    }
                    file_exists_cache.emplace(key, ok);
                    return ok;
                };
                const auto& map = p.engine->map();
                std::lock_guard lock(map.mutex);
                for (const uint32_t id : map.keyframe_order) {
                    const auto kf = map.getKeyframe(id);
                    if (!kf || kf->erased)
                        continue;
                    ++active_kfs;
                    const int nat_max = std::max(kf->source_image_width, kf->source_image_height);
                    if (nat_max <= 0 || nat_max * 4 < trk_max * 5)
                        continue;
                    const auto cit = p.hr_luma_cache.find(kf->timestamp);
                    const bool has_cache = (cit != p.hr_luma_cache.end() && !cit->second.empty());
                    if (has_cache || has_readable_file(kf->source_image_path) ||
                        has_readable_file(kf->source_video_path)) {
                        ++usable_hr_kfs;
                    }
                }
                has_highres_sources = (active_kfs >= 8 && usable_hr_kfs * 100 >= active_kfs * 85);
            }
        }
        engine::SlamEngine::HighResExtractFn on_extract_highres;
        if (!p.rig_options && p.camera.monoCameraCount() == 1 && has_highres_sources) {
            on_extract_highres = [&p, resolved_video_colors = state.resolved_video_colors](
                                     const std::vector<engine::SlamEngine::HighResKeyframeRequest>& requests,
                                     std::vector<engine::SlamEngine::HighResKeyframeFeatures>& out_features,
                                     const std::chrono::steady_clock::time_point deadline) -> bool {
                using OwnedImageData = std::unique_ptr<unsigned char, decltype(&core::free_image)>;
                const auto deadline_reached = [&]() {
                    return p.stop_token.stop_requested() ||
                           (deadline != std::chrono::steady_clock::time_point::max() &&
                            std::chrono::steady_clock::now() >= deadline);
                };
                if (requests.size() < 8 || deadline_reached())
                    return false;
                const Calibration trk_cal = p.engine->camera().monoCalibration(0);
                if (trk_cal.width <= 0 || trk_cal.height <= 0)
                    return false;
                const int trk_max = std::max(trk_cal.width, trk_cal.height);

                // Activate when >= 85% of keyframes have native source dimensions exceeding tracking resolution.
                int ref_src_w = 0;
                int ref_src_h = 0;
                size_t eligible_res_kfs = 0;
                for (const auto& r : requests) {
                    if (r.source_width <= 0 || r.source_height <= 0)
                        continue;
                    const int r_max = std::max(r.source_width, r.source_height);
                    if (r_max * 4 >= trk_max * 5) {
                        ++eligible_res_kfs;
                        if (ref_src_w == 0) {
                            ref_src_w = r.source_width;
                            ref_src_h = r.source_height;
                        }
                    }
                }
                if (ref_src_w <= 0 || ref_src_h <= 0 || eligible_res_kfs * 100 < requests.size() * 85)
                    return false;
                const int nat_max = std::max(ref_src_w, ref_src_h);

                constexpr int kMaxHrDim = 3200;
                int target_w = ref_src_w;
                if (nat_max > kMaxHrDim) {
                    target_w = (ref_src_w >= ref_src_h)
                                   ? kMaxHrDim
                                   : std::max(2, (ref_src_w * kMaxHrDim / ref_src_h) & ~1);
                }
                TrackingExtractConfig hr_cfg = trackingExtractConfig();
                hr_cfg.feature_extract_width = target_w;
                hr_cfg.sift_octaves = 4;
                hr_cfg.sift_levels = 3;
                hr_cfg.sift_filter_max_extrema = 5000;
                hr_cfg.sift_filter_grid_size = 8;
                hr_cfg.sift_dog_threshold = 0.005f;
                hr_cfg.sift_pipeline_overlap = true;

                out_features.assign(requests.size(), {});
                std::atomic<size_t> extracted_ok{0};

                auto pack_result = [&](size_t idx, int src_w, int src_h, const SiftExtractResult& res) {
                    if (idx >= requests.size() || src_w <= 0 || src_h <= 0 || res.keypoints.empty())
                        return;
                    const auto& req = requests[idx];
                    const int ext_w = res.fingerprint.extract_width > 0 ? res.fingerprint.extract_width : src_w;
                    const int ext_h = res.fingerprint.extract_height > 0 ? res.fingerprint.extract_height : src_h;
                    const double sx = double(trk_cal.width) / double(src_w);
                    const double sy = double(trk_cal.height) / double(src_h);
                    const double res_scale =
                        (ext_w > 0) ? std::clamp(double(trk_cal.width) / double(ext_w), 0.25, 1.0) : 1.0;

                    const uint8_t* aperture_ptr = nullptr;
                    int aperture_w = 0, aperture_h = 0;
                    if (const auto ait = p.clip_tracking_aperture_masks.find(req.clip_id);
                        ait != p.clip_tracking_aperture_masks.end() && ait->second.is_valid() &&
                        ait->second.device() == core::Device::CPU && ait->second.dtype() == core::DataType::UInt8 &&
                        ait->second.ndim() == 2 && ait->second.shape()[0] > 0 && ait->second.shape()[1] > 0) {
                        aperture_ptr = ait->second.ptr<uint8_t>();
                        aperture_h = int(ait->second.shape()[0]);
                        aperture_w = int(ait->second.shape()[1]);
                    }
                    const uint8_t* mask_ptr = nullptr;
                    int mask_w = 0, mask_h = 0;
                    if (const auto mit = p.full_masks.find(req.timestamp);
                        mit != p.full_masks.end() && mit->second.is_valid() &&
                        mit->second.device() == core::Device::CPU && mit->second.dtype() == core::DataType::UInt8 &&
                        mit->second.ndim() == 2 && mit->second.shape()[0] > 0 && mit->second.shape()[1] > 0) {
                        mask_ptr = mit->second.ptr<uint8_t>();
                        mask_h = int(mit->second.shape()[0]);
                        mask_w = int(mit->second.shape()[1]);
                    }

                    auto& dst = out_features[idx];
                    dst.kf_id = req.kf_id;
                    dst.extract_width = ext_w;
                    dst.extract_height = ext_h;
                    dst.pixels.clear();
                    dst.sigmas.clear();
                    dst.descriptors.clear();
                    dst.pixels.reserve(res.keypoints.size());
                    dst.sigmas.reserve(res.keypoints.size());
                    dst.descriptors.reserve(res.keypoints.size() * kRootSiftDim);
                    for (size_t k = 0; k < res.keypoints.size(); ++k) {
                        const auto& kp = res.keypoints[k];
                        const double tx = (double(kp.pt.x) + 0.5) * sx - 0.5;
                        const double ty = (double(kp.pt.y) + 0.5) * sy - 0.5;
                        if (!std::isfinite(tx) || !std::isfinite(ty))
                            continue;
                        if (aperture_ptr) {
                            const int ax = int(std::lround((tx + 0.5) * double(aperture_w) / double(trk_cal.width) - 0.5));
                            const int ay = int(std::lround((ty + 0.5) * double(aperture_h) / double(trk_cal.height) - 0.5));
                            if (!maskSquareClear(aperture_ptr, aperture_w, aperture_h, ax, ay, 7))
                                continue;
                        }
                        if (mask_ptr) {
                            const int mx = int(std::lround((tx + 0.5) * double(mask_w) / double(trk_cal.width) - 0.5));
                            const int my = int(std::lround((ty + 0.5) * double(mask_h) / double(trk_cal.height) - 0.5));
                            if (!maskSquareClear(mask_ptr, mask_w, mask_h, mx, my, 7))
                                continue;
                        }
                        dst.pixels.emplace_back(tx, ty);
                        const float sig = static_cast<float>(
                            res_scale * (1.0 + 0.06 * double(std::clamp(kp.octave, 0, 9))));
                        dst.sigmas.push_back(sig);
                        const uint8_t* row = res.descriptors.uint8Row(k);
                        dst.descriptors.insert(dst.descriptors.end(), row, row + kRootSiftDim);
                    }
                    if (dst.pixels.size() >= 60)
                        extracted_ok.fetch_add(1, std::memory_order_relaxed);
                };

                // Partition requests: (0) cached in-memory grayscale JPEGs, (1) image-sequence files,
                // (2) native video fallback for any uncached, unreadable, or low-feature cached keyframes.
                std::vector<size_t> cached_indices;
                std::vector<size_t> img_indices;
                struct NativeVideoGroup {
                    std::filesystem::path path;
                    int stream_index = -1;
                    std::vector<size_t> indices;
                };
                std::map<std::pair<std::string, int>, NativeVideoGroup> video_groups;
                std::unordered_map<std::string, bool> fallback_readable_cache;
                auto fallback_file_readable = [&](const std::filesystem::path& path) -> bool {
                    if (path.empty())
                        return false;
                    const std::string key = core::path_to_utf8(path);
                    if (const auto it = fallback_readable_cache.find(key); it != fallback_readable_cache.end())
                        return it->second;
                    std::error_code ec;
                    bool ok = core::native_fs::is_regular_file(path, ec) && !ec;
                    if (ok) {
                        std::ifstream probe(lfs::core::native_fs::native_path(path), std::ios::binary);
                        ok = probe.good();
                    }
                    fallback_readable_cache.emplace(key, ok);
                    return ok;
                };
                auto enqueue_native_fallback = [&](const size_t i) {
                    const auto& r = requests[i];
                    if (fallback_file_readable(r.source_image_path)) {
                        img_indices.push_back(i);
                    } else if (fallback_file_readable(r.source_video_path)) {
                        const auto key = std::make_pair(core::path_to_utf8(r.source_video_path), r.video_stream_index);
                        auto& g = video_groups[key];
                        if (g.path.empty()) {
                            g.path = r.source_video_path;
                            g.stream_index = r.video_stream_index;
                        }
                        g.indices.push_back(i);
                    }
                };
                for (size_t i = 0; i < requests.size(); ++i) {
                    if (p.hr_luma_cache.contains(requests[i].timestamp)) {
                        cached_indices.push_back(i);
                        continue;
                    }
                    enqueue_native_fallback(i);
                }

                // 0. Fast zero-redecode cached high-res luma path: double-buffered TBB grayscale JPEG decode
                // overlapped with batched GPU PopSIFT + parallel result packing.
                std::vector<size_t> failed_cache_indices;
                if (!cached_indices.empty() && !deadline_reached()) {
                    constexpr size_t kCacheChunk = 8;
                    struct DecodedChunk {
                        std::vector<SiftExtractRequest> batch;
                        std::vector<std::tuple<size_t, int, int>> meta;
                        std::vector<size_t> failed_indices;
                    };
                    auto decode_chunk = [&](size_t base) -> DecodedChunk {
                        DecodedChunk out;
                        const size_t end = std::min(cached_indices.size(), base + kCacheChunk);
                        const size_t cnt = end - base;
                        std::vector<core::Tensor> decoded(cnt);
                        tbb::parallel_for(size_t(0), cnt, [&](size_t j) {
                            if (deadline_reached())
                                return;
                            const auto& request = requests[cached_indices[base + j]];
                            const auto it = p.hr_luma_cache.find(request.timestamp);
                            if (it == p.hr_luma_cache.end() || it->second.empty())
                                return;
                            try {
                                auto [raw_data, w, h] = core::load_image_grayscale_from_memory(
                                    it->second.data(), it->second.size());
                                OwnedImageData data(raw_data, &core::free_image);
                                if (data && w > 0 && h > 0) {
                                    auto gray = core::Tensor::empty({size_t(h), size_t(w)},
                                                                    core::Device::CPU, core::DataType::UInt8);
                                    std::memcpy(gray.ptr<uint8_t>(), data.get(), size_t(w) * size_t(h));
                                    decoded[j] = std::move(gray);
                                }
                            } catch (const std::exception& error) {
                                LOG_DEBUG("High-res cached luma frame {} could not be decoded: {}",
                                          request.kf_id, error.what());
                            } catch (...) {
                                LOG_DEBUG("High-res cached luma frame {} could not be decoded (unknown error)",
                                          request.kf_id);
                            }
                        });
                        out.batch.reserve(cnt);
                        out.meta.reserve(cnt);
                        for (size_t j = 0; j < cnt; ++j) {
                            const size_t req_idx = cached_indices[base + j];
                            if (!decoded[j].is_valid()) {
                                out.failed_indices.push_back(req_idx);
                                continue;
                            }
                            SiftExtractRequest sreq;
                            sreq.rgb = std::move(decoded[j]);
                            sreq.canonical_order = true;
                            sreq.allow_low_texture_boost = false;
                            sreq.skip_physical_groups = true;
                            sreq.config_override = hr_cfg;
                            out.meta.emplace_back(req_idx, int(sreq.rgb.shape()[1]), int(sreq.rgb.shape()[0]));
                            out.batch.push_back(std::move(sreq));
                        }
                        return out;
                    };
                    DecodedChunk cur = decode_chunk(0);
                    for (size_t base = 0; base < cached_indices.size() && !deadline_reached(); base += kCacheChunk) {
                        const size_t next_base = base + kCacheChunk;
                        std::future<DecodedChunk> next_fut;
                        if (next_base < cached_indices.size()) {
                            next_fut = std::async(std::launch::async, decode_chunk, next_base);
                        }
                        failed_cache_indices.insert(failed_cache_indices.end(),
                                                    cur.failed_indices.begin(), cur.failed_indices.end());
                        if (!cur.batch.empty()) {
                            try {
                                auto results = SlamGpuService::instance().extractSiftBatch(std::move(cur.batch));
                                tbb::parallel_for(size_t(0), results.size(), [&](size_t j) {
                                    pack_result(std::get<0>(cur.meta[j]), std::get<1>(cur.meta[j]),
                                                std::get<2>(cur.meta[j]), results[j]);
                                });
                                // Retry via native fallback if cached JPEG yielded insufficient features.
                                for (const auto& m : cur.meta) {
                                    const size_t req_idx = std::get<0>(m);
                                    if (out_features[req_idx].pixels.size() < 60)
                                        failed_cache_indices.push_back(req_idx);
                                }
                            } catch (const std::exception& e) {
                                LOG_WARN("High-res cached luma SIFT batch skipped: {}", e.what());
                                for (const auto& m : cur.meta)
                                    failed_cache_indices.push_back(std::get<0>(m));
                            }
                        }
                        if (next_fut.valid())
                            cur = next_fut.get();
                    }
                    p.clearHrLumaCache();
                }
                if (!failed_cache_indices.empty() && !deadline_reached()) {
                    for (const size_t fi : failed_cache_indices)
                        enqueue_native_fallback(fi);
                }

                // 1. Image-sequence path: parallel CPU load + batched GPU PopSIFT.
                if (!img_indices.empty() && !deadline_reached()) {
                    constexpr size_t kImgChunk = 4;
                    for (size_t base = 0; base < img_indices.size() && !deadline_reached(); base += kImgChunk) {
                        const size_t end = std::min(img_indices.size(), base + kImgChunk);
                        const size_t cnt = end - base;
                        std::vector<core::Tensor> loaded(cnt);
                        tbb::parallel_for(size_t(0), cnt, [&](size_t j) {
                            if (deadline_reached())
                                return;
                            const auto& path = requests[img_indices[base + j]].source_image_path;
                            try {
                                auto [raw_data, w, h, c] = core::load_image(path);
                                OwnedImageData data(raw_data, &core::free_image);
                                if (data && w > 0 && h > 0 && c >= 3) {
                                    auto rgb = core::Tensor::empty({size_t(h), size_t(w), 3},
                                                                   core::Device::CPU, core::DataType::UInt8);
                                    uint8_t* dst = rgb.ptr<uint8_t>();
                                    if (c == 3) {
                                        std::memcpy(dst, data.get(), size_t(w) * size_t(h) * 3u);
                                    } else {
                                        const uint8_t* src = data.get();
                                        for (size_t px = 0; px < size_t(w) * size_t(h); ++px) {
                                            dst[px * 3 + 0] = src[px * size_t(c) + 0];
                                            dst[px * 3 + 1] = src[px * size_t(c) + 1];
                                            dst[px * 3 + 2] = src[px * size_t(c) + 2];
                                        }
                                    }
                                    loaded[j] = std::move(rgb);
                                }
                            } catch (const std::exception& error) {
                                LOG_DEBUG("High-res image '{}' could not be loaded: {}", core::path_to_utf8(path), error.what());
                            } catch (...) {
                                LOG_DEBUG("High-res image '{}' could not be loaded (unknown error)", core::path_to_utf8(path));
                            }
                        });
                        std::vector<SiftExtractRequest> batch;
                        std::vector<std::tuple<size_t, int, int>> meta;
                        for (size_t j = 0; j < cnt; ++j) {
                            if (!loaded[j].is_valid())
                                continue;
                            SiftExtractRequest sreq;
                            sreq.rgb = std::move(loaded[j]);
                            sreq.canonical_order = true;
                            sreq.allow_low_texture_boost = false;
                            sreq.skip_physical_groups = true;
                            sreq.config_override = hr_cfg;
                            meta.emplace_back(img_indices[base + j], int(sreq.rgb.shape()[1]), int(sreq.rgb.shape()[0]));
                            batch.push_back(std::move(sreq));
                        }
                        if (!batch.empty() && !deadline_reached()) {
                            try {
                                auto results = SlamGpuService::instance().extractSiftBatch(std::move(batch));
                                tbb::parallel_for(size_t(0), results.size(), [&](size_t j) {
                                    pack_result(std::get<0>(meta[j]), std::get<1>(meta[j]), std::get<2>(meta[j]), results[j]);
                                });
                            } catch (const std::exception& e) {
                                LOG_WARN("High-res image-sequence SIFT batch skipped: {}", e.what());
                            }
                        }
                    }
                }

                // 2. Native video fallback: parallel NVDEC GPU-resident decoding for any uncached keyframes.
                for (auto& [vkey, vgroup] : video_groups) {
                    (void)vkey;
                    if (deadline_reached())
                        break;
                    auto& idxs = vgroup.indices;
                    std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
                        const double ta = requests[a].source_local_timestamp >= 0.0 ? requests[a].source_local_timestamp
                                                                                    : requests[a].timestamp;
                        const double tb = requests[b].source_local_timestamp >= 0.0 ? requests[b].source_local_timestamp
                                                                                    : requests[b].timestamp;
                        if (ta != tb)
                            return ta < tb;
                        if (requests[a].source_pts != requests[b].source_pts)
                            return requests[a].source_pts < requests[b].source_pts;
                        return a < b;
                    });
                    const size_t num_workers = std::min<size_t>(3, std::max<size_t>(1, idxs.size() / 24));
                    std::vector<std::jthread> workers;
                    workers.reserve(num_workers);
                    for (size_t wi = 0; wi < num_workers; ++wi) {
                        const size_t lo = (wi * idxs.size()) / num_workers;
                        const size_t hi = ((wi + 1) * idxs.size()) / num_workers;
                        if (lo >= hi)
                            continue;
                        workers.emplace_back([&, lo, hi]() {
                            try {
                                std::stop_source worker_stop;
                                std::stop_callback forward_stop(p.stop_token, [&] { worker_stop.request_stop(); });
                                std::vector<NativeFrameRequest> nreqs;
                                nreqs.reserve(hi - lo);
                                for (size_t k = lo; k < hi; ++k) {
                                    const size_t ri = idxs[k];
                                    const double t = requests[ri].source_local_timestamp >= 0.0
                                                         ? requests[ri].source_local_timestamp
                                                         : requests[ri].timestamp;
                                    // Enforce exact source PTS / timestamp correspondence on native video fallback.
                                    nreqs.push_back(
                                        {uint64_t(ri), t, requests[ri].source_pts, /*exact_timestamp=*/true});
                                }
                                std::vector<SiftExtractRequest> pending_sift;
                                std::vector<std::tuple<size_t, int, int>> pending_meta;
                                pending_sift.reserve(4);
                                pending_meta.reserve(4);
                                auto flush_sift = [&]() {
                                    if (pending_sift.empty())
                                        return;
                                    if (!deadline_reached()) {
                                        try {
                                            auto results =
                                                SlamGpuService::instance().extractSiftBatch(std::move(pending_sift));
                                            for (size_t j = 0; j < results.size(); ++j) {
                                                pack_result(std::get<0>(pending_meta[j]),
                                                            std::get<1>(pending_meta[j]),
                                                            std::get<2>(pending_meta[j]),
                                                            results[j]);
                                            }
                                        } catch (const std::exception& e) {
                                            LOG_WARN("High-res video SIFT batch skipped: {}", e.what());
                                        }
                                    }
                                    pending_sift.clear();
                                    pending_meta.clear();
                                };
                                const std::optional<int> stream_opt =
                                    vgroup.stream_index >= 0 ? std::optional<int>(vgroup.stream_index) : std::nullopt;
                                extractNativeVideoFrames(
                                    vgroup.path, stream_opt, p.source_color_matrix, std::move(nreqs),
                                    [&](uint64_t user_id, const core::Tensor& rgb) {
                                        if (deadline_reached()) {
                                            worker_stop.request_stop();
                                            return;
                                        }
                                        if (!rgb.is_valid() || rgb.ndim() != 3)
                                            return;
                                        SiftExtractRequest sreq;
                                        sreq.rgb = rgb;
                                        sreq.canonical_order = true;
                                        sreq.allow_low_texture_boost = false;
                                        sreq.skip_physical_groups = true;
                                        sreq.config_override = hr_cfg;
                                        pending_meta.emplace_back(size_t(user_id), int(rgb.shape()[1]),
                                                                  int(rgb.shape()[0]));
                                        pending_sift.push_back(std::move(sreq));
                                        if (pending_sift.size() >= 4)
                                            flush_sift();
                                    },
                                    worker_stop.get_token(),
                                    /*reuse_identical_requests=*/false, /*keep_decoded_device=*/true,
                                    p.source_color, resolved_video_colors);
                                flush_sift();
                            } catch (const std::exception& e) {
                                LOG_WARN("High-res native video decode worker skipped: {}", e.what());
                            } catch (...) {
                                LOG_WARN("High-res native video decode worker skipped (unknown error)");
                            }
                        });
                    }
                    workers.clear(); // join all decode workers
                }

                return !deadline_reached() && extracted_ok.load(std::memory_order_relaxed) >= 8;
            };
        }

        const auto ba_start = std::chrono::steady_clock::now();
        if (p.klt_frames_total > 0 || p.klt_fail_low_track > 0 || p.klt_fail_pose > 0 || p.klt_fail_kf_due > 0) {
            const size_t total_f = p.klt_frames_total + p.sift_frames_total;
            LOG_INFO("Monocular hybrid frontend: {} KLT non-KF frames, {} SIFT frames ({:.1f}% KLT; "
                     "skip_prep={} fail_seed={} low_trk={} pose_rej={} kf_due={} warp={})",
                     p.klt_frames_total, p.sift_frames_total,
                     total_f > 0 ? (100.0 * double(p.klt_frames_total) / double(total_f)) : 0.0,
                     p.klt_skip_prepared, p.klt_fail_seed, p.klt_fail_low_track,
                     p.klt_fail_pose, p.klt_fail_kf_due, p.klt_fail_warp);
        }
        const auto pre_finish_camera = p.camera;
        const auto ba = p.engine->finish(
            [&] {
                if (!p.rig_options)
                    p.publishMonoSnapshot(state, false);
                publish();
            },
            [&](engine::SlamMap& map, engine::CameraModel& cam) -> bool {
                // Stage candidate calibration without mutating tracker state; commit atomically
                // after engine->finish() completes and transactional settling BA succeeds.
                return on_refine_camera ? on_refine_camera(map, cam) : false;
            },
            on_extract_highres,
            [&](const std::string_view stage_msg) {
                state.message = std::string(stage_msg);
                publish();
            });
        state.final_ba_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - ba_start).count();
        state.final_ba_attempted = p.final_sparse_ba_budget_seconds > 0.0;
        state.final_ba_applied = ba.applied;
        state.final_ba_iterations = size_t(ba.iterations);
        state.final_ba_initial_cost = ba.initial_cost;
        state.final_ba_final_cost = ba.final_cost;
        state.final_ba_status = !ba.applied
                                    ? "skipped"
                                    : (ba.budget_exhausted ? "budget_exhausted" : "converged");

        // Publish committed camera, rig bodies, and active rig options atomically from engine->camera().
        p.camera = p.engine->camera();
        if (p.camera.rigBodyCount() > 0) {
            bool rig_changed = (p.camera.rigBodyCount() != pre_finish_camera.rigBodyCount());
            for (size_t b = 0; !rig_changed && b < p.camera.rigBodyCount(); ++b) {
                const auto& prev_b = pre_finish_camera.rigBodyOptions(b);
                const auto& next_b = p.camera.rigBodyOptions(b);
                for (unsigned s = 0; s < 2; ++s) {
                    if (prev_b.cameras[s].calibration.camera_matrix != next_b.cameras[s].calibration.camera_matrix ||
                        prev_b.cameras[s].calibration.theta_polynomial != next_b.cameras[s].calibration.theta_polynomial ||
                        prev_b.cameras[s].calibration.theta_polynomial5 != next_b.cameras[s].calibration.theta_polynomial5 ||
                        prev_b.cameras[s].calibration.theta_tangential != next_b.cameras[s].calibration.theta_tangential ||
                        prev_b.cameras[s].calibration.theta_max != next_b.cameras[s].calibration.theta_max ||
                        prev_b.cameras[s].R_sr != next_b.cameras[s].R_sr ||
                        prev_b.cameras[s].t_sr != next_b.cameras[s].t_sr) {
                        rig_changed = true;
                        break;
                    }
                }
            }
            p.rig_bodies.resize(p.camera.rigBodyCount());
            for (size_t b = 0; b < p.camera.rigBodyCount(); ++b)
                p.rig_bodies[b] = p.camera.rigBodyOptions(b);
            p.rig_options = p.rig_bodies[std::min<size_t>(p.active_rig_body_index, p.rig_bodies.size() - 1)];
            if (rig_changed) {
                p.rig_endpoint_cache.clear();
                p.rig_published_prov_count = 0;
                p.rig_cached_observation_links.clear();
            }
        }
        // Refresh reprojection telemetry from actual post-BA map residuals instead of leaving
        // stale online tracking RMSE from the final frame.
        {
            std::vector<double> reproj_errs;
            {
                const auto& map = p.engine->map();
                std::lock_guard lock(map.mutex);
                reproj_errs.reserve(map.landmarks.size() * 3);
                for (const auto& [lm_id, lm] : map.landmarks) {
                    if (!lm || lm->erased || lm->observations.size() < 2 || !lm->position.allFinite())
                        continue;
                    for (const auto& [kf_id, obs_idx] : lm->observations) {
                        const auto kf = map.getKeyframe(kf_id);
                        if (!kf || kf->erased || obs_idx >= kf->observations.size())
                            continue;
                        const auto& obs = kf->observations[obs_idx];
                        const unsigned s = p.camera.effectiveSensor(obs.sensor, kf->mono_camera_index);
                        Eigen::Vector2d uv;
                        if (p.camera.projectRig(s, kf->pose_cw * lm->position, uv, true)) {
                            const double e = (uv - obs.pixel).norm();
                            if (std::isfinite(e))
                                reproj_errs.push_back(e);
                        }
                    }
                }
            }
            if (!reproj_errs.empty()) {
                double sq_sum = 0.0;
                for (const double e : reproj_errs)
                    sq_sum += e * e;
                const double rms_px = std::sqrt(sq_sum / double(reproj_errs.size()));
                const size_t mid = reproj_errs.size() / 2;
                std::nth_element(reproj_errs.begin(), reproj_errs.begin() + std::ptrdiff_t(mid), reproj_errs.end());
                const double med_px = reproj_errs[mid];
                state.reprojection_median_px = med_px;
                state.reprojection_rms_px = rms_px;
                state.rmse = med_px;
                state.image_rmse = med_px;
                LOG_INFO("Post-BA map reprojection: med={:.3f} px, rms={:.3f} px across {} observations",
                         med_px, rms_px, reproj_errs.size());
            }
        }
        state.sky_masked_keypoints = p.sky_tracker.totalRejectedKeypoints();
        state.sky_fraction = p.sky_tracker.lastSkyFraction();
        if (!p.rig_options) {
            const Calibration& refined = p.camera.monoCalibration();
            const bool intr_changed =
                std::abs(refined.fx - p.calibration.fx) > 1e-6 ||
                std::abs(refined.fy - p.calibration.fy) > 1e-6 ||
                std::abs(refined.cx - p.calibration.cx) > 1e-6 ||
                std::abs(refined.cy - p.calibration.cy) > 1e-6 ||
                std::abs(refined.k[0] - p.calibration.k[0]) > 1e-6 ||
                std::abs(refined.k[1] - p.calibration.k[1]) > 1e-6 ||
                refined.model != p.calibration.model;
            p.calibration = refined;
            state.fx = refined.fx;
            state.fy = refined.fy;
            state.cx = refined.cx;
            state.cy = refined.cy;
            state.fisheye = refined.model == Calibration::Model::Fisheye;
            state.radial_distortion = refined.k;
            state.tangential_distortion = {refined.p1, refined.p2};
            if (intr_changed) {
                p.rectification_jacobians.clear();
                LOG_INFO("Monocular Global BA refined intrinsics ({}x{}): fx={:.2f} fy={:.2f} cx={:.2f} cy={:.2f} k1={:.5f} k2={:.5f}",
                         refined.width, refined.height, refined.fx, refined.fy,
                         refined.cx, refined.cy, refined.k[0], refined.k[1]);
            }
            if (metadata && !p.engine->isMetricMap() && !p.engine->lastGpsMetricReport().valid) {
                if (auto flight = estimateFlightAlignment(p.engine->map(), p.camera, *metadata, p.stop_token)) {
                    p.engine->rescaleWorld(flight->meters_per_unit);
                    flight_gravity = std::move(flight->gravity);
                }
            }
            p.publishMonoSnapshot(state, true);
        }
        LOG_INFO("SLAM sky filter: ignore_sky={}, active={}, mode={}, probes={}, "
                 "sky_masked_keypoints={}, last_sky_fraction={:.1f}%",
                 p.ignore_sky ? "on" : "off",
                 p.sky_tracker.enabled() ? "on" : "off",
                 p.sky_tracker.mode() == SkyMaskTracker::Mode::IndoorSkip ? "indoor_skip" : "active",
                 p.sky_tracker.probeCount(),
                 state.sky_masked_keypoints,
                 100.0f * state.sky_fraction);
        p.drainJpeg();
        p.clearHrLumaCache();
        if (!p.camera_image_directory.empty() && !p.rig_options) {
            state.camera_images_written = p.camera_images_written.load(std::memory_order_relaxed);
            state.jpeg_encodes = p.jpeg_encodes.load(std::memory_order_relaxed);
            state.jpeg_failures = p.jpeg_failures.load(std::memory_order_relaxed);
        }
        return flight_gravity;
    }

} // namespace lfs::slam
