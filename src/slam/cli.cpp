/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "depth.hpp"
#include "vocabulary.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <core/crash_handler.hpp>
#include <core/native_fs.hpp>
#include <core/nn/weight_file.hpp>
#include <core/path_utils.hpp>
#include <core/user_paths.hpp>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <glm/gtc/quaternion.hpp>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <slam/session.hpp>
#include <spdlog/cfg/env.h>
#include <stdexcept>
#include <string>
#include <thread>

static_assert(std::atomic<int>::is_always_lock_free);
static std::atomic<int> interruption_signal{0};
static void interrupt_handler(int signal) {
    int expected = 0;
    interruption_signal.compare_exchange_strong(expected, signal, std::memory_order_relaxed);
}

static int run_cli(int argc, char** argv) {
    spdlog::cfg::load_env_levels();
    using namespace lfs::slam;
    if (argc >= 3 && std::string_view(argv[1]) == "--inspect-recording") {
        try {
            if (argc > 4)
                throw std::invalid_argument("Usage: lfs_slam_cli --inspect-recording VIDEO [auto|dji|insta360]");
            std::cout << inspectRecordingMetadata(lfs::core::utf8_to_path(argv[2]),
                                                  cameraVendorFromString(argc == 4 ? argv[3] : "auto"))
                      << '\n';
            return 0;
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): CLI entrypoint reports exception to stderr and returns exit code 1
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc >= 4 && std::string_view(argv[1]) == "--probe-features") {
        try {
            probeFeatureOrdering(lfs::core::utf8_to_path(argv[2]), lfs::core::utf8_to_path(argv[3]),
                                 argc > 4 ? std::stoull(argv[4]) : 7, argc > 5 ? std::stoull(argv[5]) : 4);
            return 0;
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): CLI entrypoint reports exception to stderr and returns exit code 1
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc >= 4 && std::string_view(argv[1]) == "--train-vocabulary") {
        try {
            trainVocabulary(lfs::core::utf8_to_path(argv[2]), lfs::core::utf8_to_path(argv[3]),
                            argc > 4 ? std::stoi(argv[4]) : 1920, argc > 5 ? std::stoul(argv[5]) : 24);
            return 0;
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): CLI entrypoint reports exception to stderr and returns exit code 1
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc < 2) {
        std::cerr << "Usage: lfs_slam_cli VIDEO [CALIBRATION.json|-] [WIDTH] [REPORT.json] [on|off] [FRAME_EXPORT_DIRECTORY] [--colmap-output PATH] [--gravity-leveling on|off] [--final-drain-budget SECONDS] [--surface-consolidation on|off] [--diagnostic-surface-carving on|off] [--depth-method auto|learned|none] [--no-dense] [--depth-weights PATH] [--depth-tokens N] [--inertial-same-frame-recovery on|off] [--inertial-initialization-reoptimization on|off] [--sparse-publish-interval SECONDS] [--rig-display-interval SECONDS] [--connected-rig-revisits on|off] [--diagnostic-revisit-gate-trace on|off] [--diagnostic-temporal-capture-history on|off] [--diagnostic-fusion-local-plane on|off] [--diagnostic-capture-fusion-evidence on|off] [--diagnostic-anchor-quality on|off] [--diagnostic-local-ba shed|off] [--depth-calibration affine|scale] [--depth-view-gate permissive|median|strict] [--diagnostic-loop-settings PATH|off] [--diagnostic-admission-cohort PATH|off] [--diagnostic-fusion-directory PATH|off]\n";
        return 2;
    }
    try {
        Options options;
        std::filesystem::path surface_output;
        std::filesystem::path colmap_output;
        std::filesystem::path timings_output;
        options.video = lfs::core::utf8_to_path(argv[1]);
        if (argc > 2 && std::string_view(argv[2]) != "-")
            options.calibration = lfs::core::utf8_to_path(argv[2]);
        if (argc > 3)
            options.processing_width = std::stoi(argv[3]);
        if (argc > 5)
            options.use_orientation = std::string_view(argv[5]) != "off";
        if (argc > 6)
            options.frame_export_directory = lfs::core::utf8_to_path(argv[6]);
        options.realtime = false;
        // Trailing named options preserve the historical positional interface.
        for (int i = 7; i < argc; ++i) {
            const std::string arg = argv[i];
            const auto value = [&]() -> std::string {
                if (i + 1 >= argc)
                    throw std::invalid_argument("Missing value for " + arg);
                return argv[++i];
            };
            if (arg == "--vocabulary")
                options.vocabulary = lfs::core::utf8_to_path(value());
            else if (arg == "--decoder")
                options.decoder = value();
            else if (arg == "--camera-vendor")
                options.camera_vendor = cameraVendorFromString(value());
            else if (arg == "--color-matrix")
                options.color_matrix = value();
            else if (arg == "--depth-weights")
                options.depth_weights = lfs::core::utf8_to_path(value());
            else if (arg == "--depth-tokens") {
                options.depth_tokens = std::stoi(value());
                if (options.depth_tokens <= 0 || options.depth_tokens > 20000)
                    throw std::invalid_argument("--depth-tokens requires an integer from 1 to 20000");
            } else if (arg == "--depth-method")
                options.depth_method = depthMethodFromString(value());
            else if (arg == "--camera-images") {
                options.camera_image_directory = lfs::core::utf8_to_path(value());
                options.save_camera_images = true;
            } else if (arg == "--save-camera-images")
                options.save_camera_images = true;
            else if (arg == "--diagnostics")
                options.diagnostics_directory = lfs::core::utf8_to_path(value());
            else if (arg == "--timings")
                timings_output = lfs::core::utf8_to_path(value());
            else if (arg == "--surface-output")
                surface_output = lfs::core::utf8_to_path(value());
            else if (arg == "--colmap-output")
                colmap_output = lfs::core::utf8_to_path(value());
            else if (arg == "--surface-consolidation") {
                options.surface_consolidation = surfaceConsolidationModeFromString(value());
            } else if (arg == "--diagnostic-surface-carving") {
                const auto mode = value();
                if (mode != "on" && mode != "off")
                    throw std::invalid_argument("--diagnostic-surface-carving requires on|off");
                options.diagnostic_surface_carving = mode == "on";
            } else if (arg == "--gravity-leveling") {
                const auto mode = value();
                if (mode != "on" && mode != "off")
                    throw std::invalid_argument("--gravity-leveling requires on|off");
                options.gravity_leveling = mode == "on";
            } else if (arg == "--maximum-frames")
                options.maximum_frames = std::stoull(value());
            else if (arg == "--final-drain-budget")
                options.final_drain_budget_seconds = std::stod(value());
            else if (arg == "--start-time")
                options.start_timestamp = std::stod(value());
            else if (arg == "--paced")
                options.realtime = true;
            else if (arg == "--temporal-association")
                options.temporal_association = true;
            else if (arg == "--inertial-same-frame-recovery") {
                const auto text = value();
                if (text == "on")
                    options.inertial_same_frame_recovery = true;
                else if (text == "off")
                    options.inertial_same_frame_recovery = false;
                else
                    throw std::invalid_argument("--inertial-same-frame-recovery requires on|off");
            } else if (arg == "--inertial-initialization-reoptimization") {
                const auto text = value();
                if (text == "on")
                    options.inertial_initialization_reoptimization = true;
                else if (text == "off")
                    options.inertial_initialization_reoptimization = false;
                else
                    throw std::invalid_argument("--inertial-initialization-reoptimization requires on|off");
            } else if (arg == "--connected-rig-revisits") {
                const auto mode = value();
                if (mode != "on" && mode != "off")
                    throw std::invalid_argument("--connected-rig-revisits requires on|off");
                options.connected_rig_revisits = mode == "on";
            } else if (arg == "--diagnostic-revisit-gate-trace") {
                const auto mode = value();
                if (mode != "on" && mode != "off")
                    throw std::invalid_argument("--diagnostic-revisit-gate-trace requires on|off");
                options.diagnostic_revisit_gate_trace = mode == "on";
            } else if (arg == "--diagnostic-temporal-capture-history") {
                const auto mode = value();
                if (mode != "on" && mode != "off")
                    throw std::invalid_argument("--diagnostic-temporal-capture-history requires on|off");
                options.diagnostic_temporal_capture_history = mode == "on";
            } else if (arg == "--diagnostic-fusion-local-plane") {
                const auto mode = value();
                if (mode != "on" && mode != "off")
                    throw std::invalid_argument("--diagnostic-fusion-local-plane requires on|off");
                options.diagnostic_fusion_local_plane = mode == "on";
            } else if (arg == "--diagnostic-capture-fusion-evidence") {
                const auto mode = value();
                if (mode != "on" && mode != "off")
                    throw std::invalid_argument("--diagnostic-capture-fusion-evidence requires on|off");
                options.diagnostic_capture_fusion_evidence = mode == "on";
            } else if (arg == "--diagnostic-anchor-quality") {
                const auto mode = value();
                if (mode != "on" && mode != "off")
                    throw std::invalid_argument("--diagnostic-anchor-quality requires on|off");
                options.diagnostic_anchor_quality = mode == "on";
            } else if (arg == "--diagnostic-local-ba") {
                options.diagnostic_local_ba = value();
                if (options.diagnostic_local_ba != "shed" && options.diagnostic_local_ba != "off")
                    throw std::invalid_argument("--diagnostic-local-ba requires shed|off");
            } else if (arg == "--depth-calibration") {
                options.depth_calibration = value();
                if (options.depth_calibration != "affine" && options.depth_calibration != "scale")
                    throw std::invalid_argument("--depth-calibration requires affine|scale");
            } else if (arg == "--depth-view-gate") {
                options.depth_view_gate = value();
                if (options.depth_view_gate != "strict" && options.depth_view_gate != "median" &&
                    options.depth_view_gate != "permissive")
                    throw std::invalid_argument("--depth-view-gate requires strict|median|permissive");
            } else if (arg == "--diagnostic-loop-settings") {
                const auto path = value();
                if (path.empty() || path.starts_with("--"))
                    throw std::invalid_argument("--diagnostic-loop-settings requires PATH|off");
                options.diagnostic_loop_settings = path == "off" ? std::filesystem::path{} : lfs::core::utf8_to_path(path);
            } else if (arg == "--diagnostic-admission-cohort") {
                const auto path = value();
                if (path.empty() || path.starts_with("--"))
                    throw std::invalid_argument("--diagnostic-admission-cohort requires PATH|off");
                options.diagnostic_admission_cohort = path == "off" ? std::filesystem::path{} : lfs::core::utf8_to_path(path);
            } else if (arg == "--diagnostic-fusion-directory") {
                const auto path = value();
                if (path.empty() || path.starts_with("--"))
                    throw std::invalid_argument("--diagnostic-fusion-directory requires PATH|off");
                options.diagnostic_fusion_directory = path == "off" ? std::filesystem::path{} : lfs::core::utf8_to_path(path);
            } else if (arg == "--native-feature-order")
                options.canonical_features = false;
            else if (arg == "--serial-features")
                options.feature_overlap = false;
            else if (arg == "--clamp-rig-seam") {
                const auto text = value();
                if (text == "on")
                    options.clamp_rig_seam = true;
                else if (text == "off")
                    options.clamp_rig_seam = false;
                else
                    throw std::invalid_argument("--clamp-rig-seam requires on|off");
            } else if (arg == "--deterministic-replay")
                options.deterministic_replay = true;
            else if (arg == "--pipeline-queue-capacity")
                options.pipeline_queue_capacity = std::stoull(value());
            else if (arg == "--sparse-publish-interval")
                options.sparse_publish_interval = std::stod(value());
            else if (arg == "--rig-display-interval")
                options.rig_display_interval_s = std::stod(value());
            else if (arg == "--rig-face-size") {
                options.rig_face_size = std::stoi(value());
                if (options.rig_face_size < 256 || options.rig_face_size > 1536)
                    throw std::invalid_argument("--rig-face-size must be between 256 and 1536");
            } else if (arg == "--fps") {
                options.target_fps = std::stod(value());
                if (!std::isfinite(options.target_fps) || options.target_fps < 1.0 || options.target_fps > 60.0)
                    throw std::invalid_argument("--fps must be between 1 and 60");
            } else if (arg == "--no-dense")
                options.no_dense = true;
            else if (arg == "--feature-width")
                options.feature_extract_width = std::stoi(value());
            else if (arg == "--sift-octaves")
                options.sift_octaves = std::stoi(value());
            else if (arg == "--sift-max-extrema")
                options.sift_filter_max_extrema = std::stoi(value());
            else if (arg == "--sift-pipeline-overlap")
                options.sift_pipeline_overlap = true;
            else if (arg == "--tracker-affinity")
                options.tracker_cpu_affinity = true;
            else if (arg == "--diagnostic-depth-delay-ms")
                options.diagnostic_depth_delay_ms = std::stoi(value());
            else if (arg == "--diagnostic-final-ba-iterations")
                options.diagnostic_final_ba_iterations = std::stoi(value());
            else if (arg == "--diagnostic-final-ba-budget-ms")
                options.diagnostic_final_ba_budget_ms = std::stoi(value());
            else if (arg == "--final-sparse-ba-budget")
                options.final_sparse_ba_budget_seconds = std::stod(value());
            else if (arg == "--diagnostic-single-lens")
                options.diagnostic_single_lens = std::stoi(value());
            else if (arg == "--diagnostic-legacy-fusion")
                options.diagnostic_legacy_fusion = true;
            else if (arg == "--no-clean-surfaces")
                options.surface_policy = "complete";
            else if (arg == "--surface-policy")
                options.surface_policy = value();
            else if (arg == "--upright-learned-depth")
                options.upright_learned_depth = true;
            else if (arg == "--no-upright-learned-depth")
                options.upright_learned_depth = false;
            else if (arg == "--physical-landmark-consensus")
                options.physical_landmark_consensus = true;
            else if (arg == "--no-learned-depth-refinement")
                options.learned_depth_refinement = false;
            else if (arg == "--learned-depth-refinement-sources")
                options.learned_depth_refinement_sources = std::stoi(value());
            else if (arg == "--no-learned-depth-refinement-diverse")
                options.learned_depth_refinement_diverse = false;
            else if (arg == "--learned-depth-refinement-diverse")
                options.learned_depth_refinement_diverse = true;
            else if (arg == "--learned-depth-refinement-pyramid")
                options.learned_depth_refinement_pyramid = true;
            else if (arg == "--diagnostic-ordered-mapping")
                options.diagnostic_ordered_mapping = true;
            else if (arg == "--diagnostic-loop-candidates")
                options.diagnostic_loop_candidate_window = std::array{std::stod(value()), std::stod(value())};
            else if (arg == "--depth-diagnostics")
                options.diagnostic_depth_outputs = true;
            else if (arg == "--no-depth-diagnostics")
                options.diagnostic_depth_outputs = false;
            else if (arg == "--depth-at-eof")
                options.progressive_depth = false;
            else
                throw std::invalid_argument("Unknown option " + arg);
        }
        options.resolveDepthDefaults();
        options.tracking_diagnostics = !timings_output.empty() || !options.diagnostics_directory.empty();
        if (options.frame_export_directory == "-")
            options.frame_export_directory.clear();
        if (options.deterministic_replay) {
            // Replay must consume one decoded frame and one feature result at a
            // time.  This removes the decoder/feature-worker look-ahead that can
            // otherwise overlap GPU SIFT with tracking and mapping.
            options.feature_overlap = false;
            options.pipeline_queue_capacity = 1;
        }
        if (options.feature_extract_width < 0 ||
            (options.feature_extract_width > 0 &&
             (options.feature_extract_width < 640 || options.feature_extract_width > options.processing_width)))
            throw std::invalid_argument("--feature-width must be 0 or in [640, processing width]");
        if (options.sift_octaves < 1 || options.sift_octaves > 6)
            throw std::invalid_argument("--sift-octaves must be between 1 and 6");
        if (options.sift_filter_max_extrema < 500 || options.sift_filter_max_extrema > 10000)
            throw std::invalid_argument("--sift-max-extrema must be between 500 and 10000");
        if (options.pipeline_queue_capacity < 1 || options.pipeline_queue_capacity > 16)
            throw std::invalid_argument("--pipeline-queue-capacity must be between 1 and 16");
        if (!std::isfinite(options.sparse_publish_interval) || options.sparse_publish_interval < 0)
            throw std::invalid_argument("--sparse-publish-interval must be finite and nonnegative");
        if (!std::isfinite(options.rig_display_interval_s) || options.rig_display_interval_s <= 0)
            throw std::invalid_argument("--rig-display-interval must be finite and positive");
        if (!colmap_output.empty()) {
            if (options.camera_image_directory.empty())
                options.camera_image_directory = colmap_output / "images";
            options.save_camera_images = true;
        }
        applyTrackingSessionOptions(options);
        setClampRigSeam(options.clamp_rig_seam);
        if (options.learned_depth_refinement_sources < 2 || options.learned_depth_refinement_sources > 8)
            throw std::invalid_argument("--learned-depth-refinement-sources must be between 2 and 8");
        if (!std::isfinite(options.final_drain_budget_seconds) || options.final_drain_budget_seconds < 0)
            throw std::invalid_argument("--final-drain-budget must be finite and nonnegative (0 is unbounded)");
        if (!surface_output.empty() && lfs::core::native_fs::exists(surface_output))
            throw std::invalid_argument("Surface output already exists");
        std::signal(SIGINT, interrupt_handler);
        std::signal(SIGTERM, interrupt_handler);
        Session session;
        std::jthread stop_before_drain;
        const auto began = std::chrono::steady_clock::now();
        session.start(options);
        uint64_t revision = 0;
        nlohmann::json frames = nlohmann::json::array();
        std::shared_ptr<const Snapshot> snapshot;
        int interrupted = 0;
        bool grace_expired = false, interrupted_during_drain = false;
        std::chrono::steady_clock::time_point interrupted_at{};
        do {
            snapshot = session.snapshot();
            if (!interrupted && interruption_signal.load(std::memory_order_relaxed)) {
                interrupted = interruption_signal.load(std::memory_order_relaxed);
                interrupted_at = std::chrono::steady_clock::now();
                interrupted_during_drain = session.interruptFinalDrain(interrupted);
                if (!interrupted_during_drain)
                    stop_before_drain = std::jthread([&] { session.stop(); });
            }
            if (interrupted && snapshot->running &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - interrupted_at).count() >= 30) {
                grace_expired = true;
                break;
            }
            if (snapshot->revision != revision) {
                revision = snapshot->revision;
                if (snapshot->frames) {
                    nlohmann::json row = {{"frame", snapshot->frames}, {"time", snapshot->timestamp}, {"state", snapshot->state}, {"features", snapshot->features}, {"inliers", snapshot->inliers}, {"map_points", snapshot->map_points}, {"depth_points", snapshot->depth_point_count}, {"depth_views", snapshot->depth_views}, {"depth_updates", snapshot->depth_updates}, {"depth_pending", snapshot->depth_pending_views}, {"depth_message", snapshot->depth_message}, {"depth_error", snapshot->depth_error}, {"map_version", snapshot->map_version}, {"depth_map_version", snapshot->depth_map_version}, {"depth_surface_stale", snapshot->depth_surface_stale}, {"feature_ms", snapshot->feature_ms}, {"tracking_ms", snapshot->tracking_ms}, {"publish_ms", snapshot->publish_ms}, {"image_rmse_px", snapshot->image_rmse}, {"loop_checks", snapshot->loop_checks}, {"loop_candidates", snapshot->loop_candidates}, {"loop_closures", snapshot->loop_closures}, {"local_ba_runs", snapshot->local_ba_runs}, {"relocalizations", snapshot->relocalizations}, {"rmse_px", snapshot->rmse}, {"processing_ms", snapshot->processing_ms}, {"orientation", snapshot->orientation_status}};
                    if (snapshot->lens_count == 2) {
                        row["rmse_px"] = nullptr;
                        row["image_rmse_px"] = nullptr;
                    }
                    if (snapshot->has_orientation) {
                        const auto q = snapshot->orientation;
                        row["metadata_quaternion_wxyz"] = {q.w, q.x, q.y, q.z};
                    }
                    if (snapshot->frames % 500 == 0)
                        row["memory"] = {{"rectified_rgb_bytes", snapshot->depth_memory_rectified_rgb_bytes},
                                         {"raw_depth_bytes", snapshot->depth_memory_raw_depth_bytes},
                                         {"accepted_depth_bytes", snapshot->depth_memory_accepted_depth_bytes},
                                         {"learned_payload_bytes", snapshot->depth_memory_learned_payload_bytes},
                                         {"refinement_bytes", snapshot->depth_memory_refinement_bytes},
                                         {"fusion_bytes", snapshot->depth_memory_fusion_bytes},
                                         {"keyframe_preview_bytes", snapshot->depth_memory_keyframe_preview_bytes},
                                         {"cached_views", snapshot->depth_memory_cached_views},
                                         {"evicted_views", snapshot->depth_memory_evicted_views},
                                         {"host_memory_high_water_bytes", kDepthHostMemoryHighWaterBytes},
                                         {"host_memory_low_water_bytes", kDepthHostMemoryLowWaterBytes},
                                         {"host_memory_limit_bytes", kDepthHostMemoryLimitBytes},
                                         {"total_bytes", snapshot->depth_memory_total_bytes}};
                    frames.push_back(row);
                    std::cout << row.dump() << std::endl;
                }
            }
            if (snapshot->running)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
        } while (snapshot->running);
        if (stop_before_drain.joinable())
            stop_before_drain.join();
        if (!grace_expired)
            session.stop();
        snapshot = session.snapshot();
        const auto depth_snapshot = session.depthSnapshot();
        const auto surface_snapshot = depth_snapshot ? depth_snapshot : snapshot;
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        nlohmann::json result = {{"frames", snapshot->frames}, {"tracked_frames", snapshot->tracked_frames}, {"lost_frames", snapshot->lost_frames}, {"duration", snapshot->duration}, {"timestamp", snapshot->timestamp}, {"keyframes", snapshot->keyframes}, {"map_points", snapshot->map_points}, {"elapsed_seconds", elapsed}, {"orientation_status", snapshot->orientation_status}, {"orientation_samples", snapshot->orientation_samples}, {"orientation_predictions", snapshot->orientation_predictions}, {"acceleration_predictions", snapshot->acceleration_predictions}, {"error", snapshot->error}, {"calibration", snapshot->calibration_source}, {"observations", frames}};
        if (options.depth_method == DepthMethod::Learned && !options.depth_weights.empty() &&
            lfs::core::native_fs::is_regular_file(options.depth_weights)) {
            auto archive = lfs::core::nn::WeightFile::open(options.depth_weights);
            if (!archive)
                throw std::runtime_error(std::string(archive.error().detail()));
            const auto& meta = archive->meta();
            result["depth_model"] = {{"model_id", meta.value("model_id", std::string("unknown"))},
                                     {"architecture", meta.value("architecture", std::string("unknown"))},
                                     {"architecture_schema", meta.value("architecture_schema", 0)},
                                     {"archive", options.depth_weights.string()},
                                     {"archive_bytes", archive->size_bytes()},
                                     {"requested_tokens", options.depth_tokens},
                                     {"refine_steps", 0},
                                     {"precision", "mixed_float16_float32"},
                                     {"native", true}};
        }
        result["loop_detection_enabled"] = snapshot->loop_detection_enabled;
        result["loop_checks"] = snapshot->loop_checks;
        result["loop_candidates"] = snapshot->loop_candidates;
        result["loop_closures"] = snapshot->loop_closures;
        result["local_ba_runs"] = snapshot->local_ba_runs;
        result["relocalizations"] = snapshot->relocalizations;
        result["loop_ba_running"] = snapshot->loop_ba_running;
        result["inertial_recovery_attempts"] = snapshot->inertial_recovery_attempts;
        result["inertial_recoveries"] = snapshot->inertial_recoveries;
        result["vocabulary_source"] = snapshot->vocabulary_source;
        result["vocabulary_hash"] = snapshot->vocabulary_hash;
        result["decoder"] = options.decoder;
        result["color_matrix"] = options.color_matrix;
        result["camera_vendor"] = cameraVendorName(options.camera_vendor);
        result["lens_count"] = snapshot->lens_count;
        result["diagnostic_single_lens"] = options.diagnostic_single_lens;
        result["diagnostic_legacy_fusion"] = options.diagnostic_legacy_fusion;
        result["connected_rig_revisits"] = options.connected_rig_revisits;
        result["diagnostic_revisit_gate_trace"] = options.diagnostic_revisit_gate_trace;
        result["diagnostic_temporal_capture_history"] = options.diagnostic_temporal_capture_history;
        result["diagnostic_fusion_local_plane"] = options.diagnostic_fusion_local_plane;
        result["diagnostic_capture_fusion_evidence"] = options.diagnostic_capture_fusion_evidence;
        result["diagnostic_anchor_quality"] = options.diagnostic_anchor_quality;
        result["diagnostic_loop_settings"] = options.diagnostic_loop_settings.string();
        result["diagnostic_admission_cohort"] = options.diagnostic_admission_cohort.string();
        result["diagnostic_fusion_directory"] = options.diagnostic_fusion_directory.string();

        result["memory"] = {{"rectified_rgb_bytes", snapshot->depth_memory_rectified_rgb_bytes},
                            {"raw_depth_bytes", snapshot->depth_memory_raw_depth_bytes},
                            {"accepted_depth_bytes", snapshot->depth_memory_accepted_depth_bytes},
                            {"learned_payload_bytes", snapshot->depth_memory_learned_payload_bytes},
                            {"refinement_bytes", snapshot->depth_memory_refinement_bytes},
                            {"fusion_bytes", snapshot->depth_memory_fusion_bytes},
                            {"keyframe_preview_bytes", snapshot->depth_memory_keyframe_preview_bytes},
                            {"cached_views", snapshot->depth_memory_cached_views},
                            {"evicted_views", snapshot->depth_memory_evicted_views},
                            {"host_memory_high_water_bytes", kDepthHostMemoryHighWaterBytes},
                            {"host_memory_low_water_bytes", kDepthHostMemoryLowWaterBytes},
                            {"host_memory_limit_bytes", kDepthHostMemoryLimitBytes},
                            {"total_bytes", snapshot->depth_memory_total_bytes}};
        result["surface_policy"] = options.surface_policy;
        result["upright_learned_depth"] = options.upright_learned_depth;
        result["physical_landmark_consensus"] = options.physical_landmark_consensus;
        result["learned_depth_refinement"] = options.learned_depth_refinement;
        result["learned_depth_refinement_configured"] = options.learned_depth_refinement;
        result["learned_depth_refinement_effective_attempts"] = snapshot->learned_depth_refinement_attempts;
        result["learned_depth_refinement_skipped"] = snapshot->learned_depth_refinement_skipped;
        result["learned_depth_refinement_effective"] = snapshot->learned_depth_refinement_attempts > 0;
        result["learned_depth_refinement_skip_reason"] = !options.learned_depth_refinement
                                                             ? "disabled"
                                                         : snapshot->learned_depth_refinement_attempts > 0 ? ""
                                                         : snapshot->lens_count == 1                       ? "live_mono_not_rectified"
                                                                                                           : "no_refinement_attempt_recorded";
        result["learned_depth_refinement_sources"] = options.learned_depth_refinement_sources;
        result["learned_depth_refinement_diverse"] = options.learned_depth_refinement_diverse;
        result["learned_depth_refinement_pyramid"] = options.learned_depth_refinement_pyramid;
        result["diagnostic_ordered_mapping"] = options.diagnostic_ordered_mapping;
        result["diagnostic_depth_outputs"] = options.diagnostic_depth_outputs;
        result["depth_method"] = depthMethodName(options.depth_method);
        result["depth_calibration"] = options.depth_calibration;
        result["depth_view_gate"] = options.depth_view_gate;
        result["depth_tokens"] = options.depth_tokens;
        if (options.diagnostic_loop_candidate_window)
            result["diagnostic_loop_candidate_window"] = *options.diagnostic_loop_candidate_window;
        result["tracking_lens_count"] = options.diagnostic_single_lens >= 0 ? 1 : snapshot->lens_count;
        result["pair_skew_ns"] = snapshot->pair_skew_ns;
        result["lens_inliers"] = snapshot->lens_inliers;
        result["start_time"] = options.start_timestamp;
        result["canonical_features"] = options.canonical_features;
        result["feature_overlap"] = options.feature_overlap;
        result["clamp_rig_seam"] = options.clamp_rig_seam;
        result["deterministic_replay"] = options.deterministic_replay;
        result["diagnostic_local_ba"] = options.diagnostic_local_ba;
        result["pipeline_queue_capacity"] = options.pipeline_queue_capacity;
        result["sparse_publish_interval"] = options.sparse_publish_interval;
        result["rig_display_interval_s"] = options.rig_display_interval_s;
        result["rig_face_size"] = options.rig_face_size;
        result["target_fps"] = options.target_fps;
        result["no_dense"] = options.no_dense;
        result["inertial_same_frame_recovery"] = options.inertial_same_frame_recovery;
        result["inertial_initialization_reoptimization"] = options.inertial_initialization_reoptimization;
        result["save_camera_images"] = options.save_camera_images;
        result["camera_image_directory"] = lfs::core::path_to_utf8(options.camera_image_directory);
        result["jpeg_ms"] = snapshot->jpeg_ms;
        result["jpeg_ms_median"] = snapshot->jpeg_ms_median;
        result["jpeg_ms_mean"] = snapshot->jpeg_ms_mean;
        result["jpeg_ms_p95"] = snapshot->jpeg_ms_p95;
        result["jpeg_encodes"] = snapshot->jpeg_encodes;
        result["jpeg_failures"] = snapshot->jpeg_failures;
        result["jpeg_copies"] = snapshot->jpeg_copies;
        result["jpeg_copy_ms_median"] = snapshot->jpeg_copy_ms_median;
        result["jpeg_copy_ms_mean"] = snapshot->jpeg_copy_ms_mean;
        result["jpeg_copy_ms_p95"] = snapshot->jpeg_copy_ms_p95;
        result["camera_images_written"] = snapshot->camera_images_written;
        result["pose_revision"] = snapshot->pose_revision;
        nlohmann::json covisibility = nlohmann::json::array();
        for (const auto& row : session.covisibility()) {
            nlohmann::json neighbours = nlohmann::json::array();
            for (const auto& neighbour : row.neighbours)
                neighbours.push_back({{"pair_index", neighbour.pair_index},
                                      {"shared_landmarks", neighbour.shared_landmarks}});
            covisibility.push_back({{"pair_index", row.pair_index},
                                    {"timestamp", row.timestamp},
                                    {"slam_keyframe_id", row.slam_keyframe_id},
                                    {"neighbours", std::move(neighbours)}});
        }
        result["covisibility"] = std::move(covisibility);
        result["feature_extract_width"] = options.feature_extract_width;
        result["sift_octaves"] = options.sift_octaves;
        result["sift_filter_max_extrema"] = options.sift_filter_max_extrema;
        result["sift_pipeline_overlap"] = options.sift_pipeline_overlap;
        result["tracker_cpu_affinity"] = options.tracker_cpu_affinity;
        result["diagnostic_depth_delay_ms"] = options.diagnostic_depth_delay_ms;
        result["diagnostic_final_ba_iterations"] = options.diagnostic_final_ba_iterations;
        result["diagnostic_final_ba_budget_ms"] = options.diagnostic_final_ba_budget_ms;
        result["final_sparse_ba_budget_seconds"] = options.final_sparse_ba_budget_seconds;
        result["final_ba_seconds"] = snapshot->final_ba_seconds;
        result["final_ba_attempted"] = snapshot->final_ba_attempted;
        result["final_ba_applied"] = snapshot->final_ba_applied;
        result["final_ba_status"] = snapshot->final_ba_status;
        result["final_ba_iterations"] = snapshot->final_ba_iterations;
        result["final_ba_initial_cost"] = snapshot->final_ba_initial_cost;
        result["final_ba_final_cost"] = snapshot->final_ba_final_cost;
        result["hardware_frames"] = snapshot->hardware_frames;
        result["software_frames"] = snapshot->software_frames;
        result["startup_seconds"] = snapshot->startup_seconds;
        result["required_drain_seconds"] = snapshot->required_drain_seconds;
        result["optimization_drain_seconds"] = snapshot->optimization_drain_seconds;
        result["final_depth_drain_seconds"] = snapshot->final_depth_drain_seconds;
        result["final_drain_budget_seconds"] = options.final_drain_budget_seconds;
        result["final_drain"] = nlohmann::json::parse(session.finalDrainReport());
        if (interrupted) {
            auto& drain = result["final_drain"];
            if (!drain.is_object())
                drain = nlohmann::json::object();
            drain["interrupted"] = true;
            drain["signal"] = interrupted;
            drain["signal_name"] = interrupted == SIGTERM ? "SIGTERM" : "SIGINT";
            drain["interrupted_during_drain"] = interrupted_during_drain;
            drain["grace_seconds"] = 30;
            drain["grace_expired"] = grace_expired || drain.value("grace_expired", false);
            if (grace_expired && drain.value("phase", "") != "complete") {
                const auto now = std::chrono::steady_clock::now().time_since_epoch();
                const auto current_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
                drain["seconds"] = double(uint64_t(current_ns) - drain.value("started_ns", uint64_t(current_ns))) / 1e9;
                drain["phase"] = "interrupted";
                result["final_depth_drain_seconds"] = drain["seconds"];
            }
        }
        result["depth_points"] = surface_snapshot->depth_point_count;
        result["fusion_rebuilt"] = surface_snapshot->fusion_rebuilt;
        result["fusion_rebuild_seconds"] = surface_snapshot->fusion_rebuild_seconds;
        result["surface_consolidation"] = surface_snapshot->surface_consolidation;
        result["surface_consolidation_points_moved"] = surface_snapshot->surface_consolidation_points_moved;
        result["surface_consolidation_coherent_points"] = surface_snapshot->surface_consolidation_coherent_points;
        result["surface_consolidation_bimodal_points"] = surface_snapshot->surface_consolidation_bimodal_points;
        result["surface_consolidation_clamped_radii"] = surface_snapshot->surface_consolidation_clamped_radii;
        result["surface_consolidation_minor_mode_removed"] = surface_snapshot->surface_consolidation_minor_mode_removed;
        result["surface_consolidation_free_space_removed"] = surface_snapshot->surface_consolidation_free_space_removed;
        result["surface_carving_see_through_removed"] = surface_snapshot->surface_carving_see_through_removed;
        result["surface_carving_tube_removed"] = surface_snapshot->surface_carving_tube_removed;
        result["surface_carving_seconds"] = surface_snapshot->surface_carving_seconds;
        result["surface_carving_peak_extra_bytes"] = surface_snapshot->surface_carving_peak_extra_bytes;
        result["surface_carving_tube_radius"] = surface_snapshot->surface_carving_tube_radius;
        result["surface_carving_height"] = surface_snapshot->surface_carving_height;
        result["surface_carving_height_valid"] = surface_snapshot->surface_carving_height_valid;
        result["surface_carving_clearance"] = surface_snapshot->surface_carving_clearance;
        result["surface_carving_views"] = surface_snapshot->surface_carving_views;
        result["surface_carving_up_source"] = surface_snapshot->surface_carving_up_source;
        result["surface_carving_tube_radius_source"] = surface_snapshot->surface_carving_tube_radius_source;
        result["surface_carving_spared_grazing"] = surface_snapshot->surface_carving_spared_grazing;
        result["surface_carving_spared_depth_smooth"] = surface_snapshot->surface_carving_spared_depth_smooth;
        result["surface_carving_spared_incidence_margin"] = surface_snapshot->surface_carving_spared_incidence_margin;
        result["surface_carving_spared_dense"] = surface_snapshot->surface_carving_spared_dense;
        result["surface_carving_spared_floor"] = surface_snapshot->surface_carving_spared_floor;
        result["surface_carving_spared_ceiling"] = surface_snapshot->surface_carving_spared_ceiling;
        result["surface_carving_spared_wall"] = surface_snapshot->surface_carving_spared_wall;
        result["surface_carving_spared_clutter"] = surface_snapshot->surface_carving_spared_clutter;
        result["surface_carving_spared_grazing_floor"] = surface_snapshot->surface_carving_spared_grazing_floor;
        result["surface_carving_spared_grazing_ceiling"] = surface_snapshot->surface_carving_spared_grazing_ceiling;
        result["surface_carving_spared_grazing_wall"] = surface_snapshot->surface_carving_spared_grazing_wall;
        result["surface_carving_spared_grazing_clutter"] = surface_snapshot->surface_carving_spared_grazing_clutter;
        result["surface_carving_spared_depth_smooth_floor"] = surface_snapshot->surface_carving_spared_depth_smooth_floor;
        result["surface_carving_spared_depth_smooth_ceiling"] = surface_snapshot->surface_carving_spared_depth_smooth_ceiling;
        result["surface_carving_spared_depth_smooth_wall"] = surface_snapshot->surface_carving_spared_depth_smooth_wall;
        result["surface_carving_spared_depth_smooth_clutter"] = surface_snapshot->surface_carving_spared_depth_smooth_clutter;
        result["surface_carving_spared_incidence_margin_floor"] = surface_snapshot->surface_carving_spared_incidence_margin_floor;
        result["surface_carving_spared_incidence_margin_ceiling"] = surface_snapshot->surface_carving_spared_incidence_margin_ceiling;
        result["surface_carving_spared_incidence_margin_wall"] = surface_snapshot->surface_carving_spared_incidence_margin_wall;
        result["surface_carving_spared_incidence_margin_clutter"] = surface_snapshot->surface_carving_spared_incidence_margin_clutter;
        result["surface_carving_spared_dense_floor"] = surface_snapshot->surface_carving_spared_dense_floor;
        result["surface_carving_spared_dense_ceiling"] = surface_snapshot->surface_carving_spared_dense_ceiling;
        result["surface_carving_spared_dense_wall"] = surface_snapshot->surface_carving_spared_dense_wall;
        result["surface_carving_spared_dense_clutter"] = surface_snapshot->surface_carving_spared_dense_clutter;
        result["diagnostic_surface_carving"] = options.diagnostic_surface_carving;
        result["surface_consolidation_clamped_radius_share"] =
            surface_snapshot->depth_point_count == 0
                ? 0.0
                : static_cast<double>(surface_snapshot->surface_consolidation_clamped_radii) /
                      static_cast<double>(surface_snapshot->depth_point_count);
        result["surface_consolidation_median_radius"] = surface_snapshot->surface_consolidation_median_radius;
        result["surface_consolidation_radius_percentile"] = surface_snapshot->surface_consolidation_radius_percentile;
        result["surface_consolidation_cell_side"] = surface_snapshot->surface_consolidation_cell_side;
        result["surface_consolidation_peak_extra_bytes"] = surface_snapshot->surface_consolidation_peak_extra_bytes;
        result["surface_consolidation_seconds"] = surface_snapshot->surface_consolidation_seconds;
        result["depth_accepted"] = surface_snapshot->depth_accepted;
        result["depth_error"] = snapshot->depth_error;
        result["depth_seconds"] = snapshot->depth_seconds;
        result["depth_updates"] = snapshot->depth_updates;
        result["stale_depth_results"] = snapshot->stale_depth_results;
        result["depth_surface_stale"] = snapshot->depth_surface_stale;
        result["maximum_frames"] = options.maximum_frames;
        result["processed_capture_span"] = snapshot->timestamp;
        result["depth_admission_gap_seconds"] = kDepthAdmissionGapSeconds;
        result["causal_replay"] = options.realtime;
        result["timing_boundary"] = "Native session including configured camera assets and depth; no GUI consumption";
        if (!grace_expired && !timings_output.empty())
            session.writeDiagnostics(timings_output);
        if (!grace_expired && !options.diagnostics_directory.empty())
            session.writeDiagnostics(options.diagnostics_directory / "timings.json");
        result["camera"] = {{"model", snapshot->fisheye ? "OPENCV_FISHEYE" : "PINHOLE"},
                            {"width", snapshot->image_width},
                            {"height", snapshot->image_height},
                            {"fx", snapshot->fx},
                            {"fy", snapshot->fy},
                            {"cx", snapshot->cx},
                            {"cy", snapshot->cy},
                            {"k", snapshot->radial_distortion},
                            {"p", snapshot->tangential_distortion}};
        if (snapshot->lens_count == 2) {
            result["display_camera"] = result["camera"];
            result["display_camera"]["purpose"] = "Rectangular viewport frustum approximation";
            result["camera"] = {{"model", "FIXED_CAMERA_RIG"}, {"lens_count", 2}, {"calibration_source", snapshot->calibration_source}};
            result["keyframes_definition"] = "Display camera pairs sampled at 1.0 seconds";
            result["timing_boundary"] = "Native synchronized decode, both feature sets, shared tracking, configured calibrated depth and camera assets; no GUI consumption";
            std::array<size_t, 2> depth_views{};
            for (const auto& view : snapshot->depth_cameras)
                if (view.lens_index < 2)
                    ++depth_views[view.lens_index];
            result["depth_input_views_per_lens"] = depth_views;
        }
        const auto& gravity = snapshot->gravity_alignment;
        const auto alignment = snapshot->outputAlignment();
        result["gravity_alignment"] = {
            {"available", gravity.available},
            {"enabled", snapshot->gravity_leveling},
            {"source", gravitySourceName(gravity.source)},
            {"status", snapshot->gravity_leveling ? gravity.status : "Gravity leveling disabled"},
            {"samples", gravity.samples},
            {"map_version", snapshot->map_version},
            {"trajectory_population", snapshot->trajectorySamples().size()},
            {"down_map", {gravity.down_map.x, gravity.down_map.y, gravity.down_map.z}},
            {"median_degrees", gravity.median_degrees},
            {"p95_degrees", gravity.p95_degrees},
            {"rotation_rows", {{alignment[0][0], alignment[1][0], alignment[2][0]}, {alignment[0][1], alignment[1][1], alignment[2][1]}, {alignment[0][2], alignment[1][2], alignment[2][2]}}},
            {"input_frame", "raw SLAM map"},
            {"output_frame", "dataset coordinates; leveling target is physical +Y"},
            {"inverse", "transpose(rotation_rows)"},
            {"diagnostic_geometry_frame", "raw SLAM map; diagnostic auxiliary PLYs are not leveled"}};
        auto write_leveled_ply = [&](const std::filesystem::path& path, const lfs::core::Tensor& points,
                                     const lfs::core::Tensor& colors, const lfs::core::Tensor& normals_in,
                                     const char* what) {
            if (!points.is_valid() || points.ndim() != 2 || points.shape()[1] != 3 || points.shape()[0] == 0)
                throw std::runtime_error(std::string("Cannot save ") + what);
            const auto positions = points.cpu().contiguous();
            const auto colour = colors.cpu().contiguous();
            const bool has_normals = normals_in.is_valid() && normals_in.ndim() == 2 &&
                                     normals_in.shape()[0] == positions.shape()[0] && normals_in.shape()[1] == 3;
            const auto normals = has_normals ? normals_in.cpu().contiguous() : lfs::core::Tensor{};
            std::ofstream surface(lfs::core::native_fs::native_path(path), std::ios::binary);
            surface << "ply\nformat " << (std::endian::native == std::endian::little ? "binary_little_endian" : "binary_big_endian")
                    << " 1.0\nelement vertex " << positions.shape()[0]
                    << "\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz"
                    << "\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
            for (size_t i = 0; i < positions.shape()[0]; ++i) {
                const auto* raw = positions.ptr<float>() + 3 * i;
                const glm::vec3 position(alignment * glm::dvec3(raw[0], raw[1], raw[2]));
                surface.write(reinterpret_cast<const char*>(&position[0]), 3 * sizeof(float));
                if (has_normals) {
                    const auto* raw_normal = normals.ptr<float>() + 3 * i;
                    const glm::vec3 normal(alignment * glm::dvec3(raw_normal[0], raw_normal[1], raw_normal[2]));
                    surface.write(reinterpret_cast<const char*>(&normal[0]), 3 * sizeof(float));
                } else {
                    const float zero_normals[3] = {};
                    surface.write(reinterpret_cast<const char*>(zero_normals), sizeof(zero_normals));
                }
                for (int c = 0; c < 3; ++c) {
                    const auto value = static_cast<unsigned char>(std::clamp(colour.ptr<float>()[3 * i + c], 0.f, 1.f) * 255.f);
                    surface.write(reinterpret_cast<const char*>(&value), 1);
                }
            }
            if (!surface)
                throw std::runtime_error(std::string("Cannot save ") + what);
            surface.close();
            if (!surface)
                throw std::runtime_error(std::string("Cannot finish ") + what);
        };
        if (surface_output.empty() && options.diagnostic_depth_outputs && !options.diagnostics_directory.empty())
            surface_output = options.diagnostics_directory / "depth_surface.ply";
        if (!surface_output.empty() && surface_snapshot->depth_point_count) {
            const auto export_started = std::chrono::steady_clock::now();
            write_leveled_ply(surface_output, surface_snapshot->depth_points, surface_snapshot->depth_colors,
                              surface_snapshot->depth_normals, "the reconstructed depth surface");
            result["surface_output"] = lfs::core::path_to_utf8(surface_output);
            result["surface_map_version"] = surface_snapshot->depth_map_version;
            result["surface_export_seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - export_started).count();
        }
        if (!colmap_output.empty() && !grace_expired && !interrupted && snapshot->error.empty()) {
            session.exportColmap(colmap_output);
            result["colmap_output"] = lfs::core::path_to_utf8(colmap_output);
        }
        result["trajectory"] = nlohmann::json::array();
        for (const auto& camera : snapshot->trajectorySamples()) {
            const auto q = glm::quat_cast(alignment * camera.rotation);
            const auto center = alignment * camera.center;
            result["trajectory"].push_back({{"frame", camera.id + 1}, {"time", camera.timestamp}, {"center", {center.x, center.y, center.z}}, {"quaternion_wxyz", {q.w, q.x, q.y, q.z}}, {"starts_segment", camera.starts_segment}});
        }
        result["trajectory_poses"] = result["trajectory"].size();
        if (argc > 4) {
            std::ofstream output(lfs::core::native_fs::native_path(lfs::core::utf8_to_path(argv[4])));
            output << result.dump(2) << '\n';
            output.close();
            if (!output)
                throw std::runtime_error("Cannot write tracking report");
        }
        result.erase("observations");
        result.erase("trajectory");
        std::cout << result.dump() << std::endl;
        // A processor call that outlasts the grace must not keep Session's
        // destructor joining after the last published surface is saved.
        if (grace_expired)
            std::_Exit(128 + interrupted);
        return interrupted ? 128 + interrupted : snapshot->error.empty() ? 0
                                                                         : 1;
    } catch (const std::exception& error) {
        // LFS-CENSUS-OK(empty-catch): CLI entrypoint reports exception to stderr and returns exit code 1
        std::cerr << error.what() << '\n';
        return 1;
    }
}

int main(int argc, char** argv) {
    const int result = run_cli(argc, argv);
    // The session, worker streams and output tensors have left scope. Release
    // the shared GPU services before C++ static destruction, as in the app.
    lfs::core::teardown_gpu_before_exit();
    return result;
}
