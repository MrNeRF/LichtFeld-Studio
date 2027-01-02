/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "py_slam.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "py_slam_playback.hpp"
#include "py_slam_scene.hpp"
#include "py_tensor.hpp"
#include "py_video_color.hpp"
#include "python/python_runtime.hpp"
#include "slam/calibration.hpp"
#include "slam/colmap_export.hpp"
#include "visualizer/core/parameter_manager.hpp"
#include "visualizer/scene/scene_manager.hpp"
#include <chrono>
#include <cmath>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <core/progress.hpp>
#include <core/slam_capture_path.hpp>
#include <core/user_paths.hpp>
#include <core/uuid.hpp>
#include <io/camera_mask_resolver.hpp>
#include <io/capture_range.hpp>
#include <io/video/video_color.hpp>
#include <memory>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <slam/capture_mask.hpp>
#include <slam/capture_source.hpp>
#include <slam/session.hpp>

namespace lfs::python {
    namespace {
        // Keep only the last conversion in this binding, under the GIL. Immutable
        // tuples can be shared by status-only snapshots without exposing mutable lists.
        struct WorkerTimelineCache {
            std::weak_ptr<const slam::SubmapTimeline> source;
            nb::tuple marks, trace;

            void publish(const std::shared_ptr<const slam::SubmapTimeline>& timeline, nb::dict& result) {
                if (!timeline) {
                    if (marks.size() || trace.size())
                        *this = {};
                    return;
                }
                if (source.lock() != timeline) {
                    nb::list times, errors;
                    size_t count = 0;
                    for (double t : timeline->keyframe_timestamps)
                        times.append(nb::make_tuple(t, ++count));
                    for (const auto& [t, error] : timeline->fit_trace)
                        errors.append(nb::make_tuple(t, error, 0.0));
                    *this = {timeline, nb::tuple(times), nb::tuple(errors)};
                }
                result["followed_submap_kf_marks"] = marks;
                result["followed_submap_fit_trace"] = trace;
            }
        };

        std::optional<glm::dmat4> datasetOutputTransform(const std::optional<std::array<double, 16>>& value) {
            if (!value)
                return std::nullopt;
            glm::dmat4 matrix(1.0);
            for (int c = 0; c < 4; ++c)
                for (int r = 0; r < 4; ++r)
                    matrix[c][r] = (*value)[4 * c + r];
            return matrix;
        }

        uint64_t slamSceneEpoch() {
            const auto* scene = get_application_scene();
            return scene ? scene->replacementEpoch() : 0;
        }

        std::filesystem::path validateSlamWorkDirectory(const std::string& value) {
            const auto root = core::utf8_to_path(value);
            std::error_code error;
            if (!root.is_absolute() || !core::native_fs::is_directory(root, error))
                throw std::runtime_error(LOCF("capture.err_slam_work_directory", value));
            return root;
        }

        struct PreparedSlamHandoff {
            std::optional<slam::Session::InMemoryDatasetResult> dataset;
            std::filesystem::path owned_cache;
            bool handed_to_scene = false;

            void dispose() noexcept {
                dataset.reset();
                if (!handed_to_scene && !owned_cache.empty()) {
                    std::error_code error;
                    core::native_fs::remove_all(owned_cache, error);
                    owned_cache.clear();
                }
            }

            ~PreparedSlamHandoff() { dispose(); }
        };

        nb::dict applySlamHandoff(slam::Session::InMemoryDatasetResult built, bool* storage_adopted = nullptr) {
            auto* sm = get_scene_manager();
            if (!sm)
                throw std::runtime_error("No active SceneManager available for in-memory SLAM handoff");
            core::param::TrainingParameters train_params;
            if (auto* pm = get_parameter_manager()) {
                train_params.optimization = pm->copyActiveParams();
            }
            train_params.dataset.data_path = built.staging_root;
            train_params.dataset.min_track_length = 0;
            train_params.dataset.camera_masks = built.camera_masks;
            if (auto applied = sm->applyLoadedDataset(
                    built.staging_root, train_params, std::move(built.load_result), storage_adopted);
                !applied) {
                throw std::runtime_error(applied.error());
            }
            nb::dict out;
            out["cameras"] = built.camera_count;
            out["points"] = built.point_count;
            out["masks"] = built.mask_count;
            out["staging_root"] = core::path_to_utf8(built.staging_root);
            out["in_memory"] = true;
            nb::list camera_masks_out;
            for (const auto& cm : built.camera_masks) {
                nb::dict item;
                item["camera"] = cm.camera;
                item["file"] = core::path_to_utf8(cm.file);
                camera_masks_out.append(std::move(item));
            }
            out["camera_masks"] = std::move(camera_masks_out);
            return out;
        }

        nb::list covisibilityToPython(const std::vector<slam::CovisibilityKeyframe>& rows) {
            nb::list result;
            for (const auto& row : rows) {
                nb::dict item;
                item["pair_index"] = row.pair_index;
                item["timestamp"] = row.timestamp;
                item["slam_keyframe_id"] = row.slam_keyframe_id;
                nb::list neighbours;
                for (const auto& neighbour : row.neighbours)
                    neighbours.append(nb::make_tuple(neighbour.pair_index, neighbour.shared_landmarks));
                item["neighbours"] = neighbours;
                result.append(item);
            }
            return result;
        }

        nb::list keyframeSamplesToPython(const std::vector<slam::CameraSample>& samples) {
            nb::list result;
            for (const auto& sample : samples) {
                nb::dict item;
                item["pair_index"] = sample.pair_index;
                item["source_frame_index"] = sample.source_frame_index;
                item["sample_revision"] = sample.sample_revision;
                item["pose_revision"] = sample.pose_revision;
                item["timestamp_s"] = sample.timestamp;
                item["lens"] = sample.lens_index;
                item["source_video_index"] = sample.source_video_index;
                if (sample.image_path.empty())
                    item["image_path"] = nb::none();
                else
                    item["image_path"] = core::path_to_utf8(sample.image_path);
                if (sample.image_rgb.is_valid())
                    item["image_rgb"] = nb::cast(PyTensor(sample.image_rgb));
                else
                    item["image_rgb"] = nb::none();
                item["width"] = sample.image_width;
                item["height"] = sample.image_height;
                item["fx"] = sample.fx;
                item["fy"] = sample.fy;
                item["cx"] = sample.cx;
                item["cy"] = sample.cy;
                item["theta_max_rad"] = sample.theta_max_rad;
                const auto c2w = slam::cameraToWorldRowMajor(sample);
                nb::list matrix;
                for (double value : c2w)
                    matrix.append(value);
                item["c2w"] = matrix;
                item["is_slam_keyframe"] = sample.is_slam_keyframe;
                item["nearest_slam_pair_index"] = sample.nearest_slam_pair_index
                                                      ? nb::cast(*sample.nearest_slam_pair_index)
                                                      : nb::none();
                result.append(item);
            }
            return result;
        }

        slam::DatasetFrameSelectionOptions parseFrameSelection(const std::optional<nb::dict>& obj) {
            slam::DatasetFrameSelectionOptions opts;
            if (!obj)
                return opts;
            const auto& d = *obj;
            opts.enabled = d.contains("enabled") ? nb::cast<bool>(d["enabled"]) : true;
            if (d.contains("sharp_only"))
                opts.sharp_only = nb::cast<bool>(d["sharp_only"]);
            if (d.contains("min_sharpness_ratio"))
                opts.min_sharpness_ratio = nb::cast<float>(d["min_sharpness_ratio"]);
            if (d.contains("spatial_select"))
                opts.spatial_select = nb::cast<bool>(d["spatial_select"]);
            if (d.contains("max_overlap_pct"))
                opts.max_overlap_pct = nb::cast<float>(d["max_overlap_pct"]);
            if (d.contains("target_max_frames"))
                opts.target_max_frames = nb::cast<size_t>(d["target_max_frames"]);
            if (d.contains("default_export_fps"))
                opts.default_export_fps = nb::cast<float>(d["default_export_fps"]);
            if (d.contains("target_export_fps"))
                opts.target_export_fps = nb::cast<float>(d["target_export_fps"]);
            if (d.contains("use_tracked_trajectory"))
                opts.use_tracked_trajectory = nb::cast<bool>(d["use_tracked_trajectory"]);
            if (d.contains("exact_operator_masks"))
                opts.exact_operator_masks = nb::cast<bool>(d["exact_operator_masks"]);
            return opts;
        }
    } // namespace

    void register_slam(nb::module_& module) {
        module.def("_scene_epoch", &slamSceneEpoch);
        module.def("_capture_submap_workers", [](size_t clips, double duration, const io::CaptureRange& range) {
            return slam::submapWorkers(clips, duration, range, false, 0, 0.0);
        });
        module.def("_resolve_rig_calibration", [](const std::string& path, const std::vector<std::string>& paths) {
            std::vector<std::filesystem::path> videos;
            videos.reserve(paths.size());
            for (const auto& video : paths)
                videos.push_back(core::utf8_to_path(video));
            bool positional = false;
            const auto rig = slam::resolveMultiCameraRigCalibration(core::utf8_to_path(path), videos, &positional);
            nb::dict result;
            if (rig) {
                nb::list names;
                for (const auto& sensor : rig->sensors)
                    names.append(nb::str(sensor.name.c_str()));
                result["cameras"] = names;
                result["positional"] = positional;
            }
            return result; }, nb::arg("path"), nb::arg("videos"));
        module.def("_validate_work_directory", [](const std::string& path) { (void)validateSlamWorkDirectory(path); }, nb::arg("path"));
        module.attr("DEPTH_PRODUCTION_TOKENS") = lfs::core::nn::models::kDa3ProductionTokens;
        module.def(
            "inspect_recording",
            [](const std::string& video, const std::string& vendor) {
                std::string report;
                {
                    nb::gil_scoped_release release;
                    report = slam::inspectRecordingMetadata(core::utf8_to_path(video),
                                                            slam::cameraVendorFromString(vendor));
                }
                return nb::module_::import_("json").attr("loads")(report);
            },
            nb::arg("video"), nb::arg("vendor") = "auto",
            "Read embedded vendor calibration and sensor metadata without decoding video.");

        module.def(
            "inspect_recording",
            [](const std::vector<std::string>& videos, const std::string& vendor) {
                std::vector<std::filesystem::path> paths;
                paths.reserve(videos.size());
                for (const auto& v : videos)
                    paths.push_back(core::utf8_to_path(v));
                std::string report;
                {
                    nb::gil_scoped_release release;
                    report = slam::inspectMultiVideoMetadata(paths, slam::cameraVendorFromString(vendor));
                }
                return nb::module_::import_("json").attr("loads")(report);
            },
            nb::arg("videos"), nb::arg("vendor") = "auto",
            "Read combined calibration and metadata across multiple videos without decoding video.");

        module.def(
            "discover_video_files",
            [](const std::string& path) -> std::vector<std::string> {
                std::vector<std::filesystem::path> discovered;
                {
                    nb::gil_scoped_release release;
                    discovered = core::discover_slam_video_files(core::utf8_to_path(path));
                }
                std::vector<std::string> out;
                out.reserve(discovered.size());
                for (const auto& p : discovered)
                    out.push_back(core::path_to_utf8(p));
                return out;
            },
            nb::arg("path"),
            "Discover naturally ordered SLAM video files from a file or folder (including camera/clip subdirectories).");

        module.def(
            "resolve_capture_path",
            [](const std::string& path) -> std::string {
                const auto resolved = core::resolve_slam_capture_path(core::utf8_to_path(path));
                return resolved ? core::path_to_utf8(*resolved) : std::string{};
            },
            nb::arg("path"),
            "Resolve a SLAM capture file or folder (.mp4, .mov, .insv, .osv, .mcap, .bag, Tersus/SHARE folder, multi-video folder, or image sequence) without matching training datasets.");

        module.def(
            "classify_capture_drop",
            [](const std::vector<std::string>& paths) {
                std::vector<std::filesystem::path> fs_paths;
                fs_paths.reserve(paths.size());
                for (const auto& p : paths)
                    fs_paths.push_back(core::utf8_to_path(p));
                core::DroppedSlamCaptureBundle bundle;
                {
                    nb::gil_scoped_release release;
                    bundle = core::classify_slam_capture_drop(fs_paths);
                }
                auto to_list = [](const std::vector<std::filesystem::path>& items) {
                    nb::list out;
                    for (const auto& item : items)
                        out.append(core::path_to_utf8(item));
                    return out;
                };
                nb::dict d;
                d["videos"] = to_list(bundle.videos);
                d["mcap"] = to_list(bundle.mcap_paths);
                d["image_sequences"] = to_list(bundle.image_sequence_dirs);
                d["calibration"] = bundle.calibration_json.empty() ? std::string{} : core::path_to_utf8(bundle.calibration_json);
                d["masks"] = to_list(bundle.mask_paths);
                d["unhandled"] = to_list(bundle.unhandled);
                d["is_clean_slam_drop"] = bundle.is_clean_slam_drop();
                return d;
            },
            nb::arg("paths"),
            "Classify a mixed drag-and-drop list into SLAM videos, LiDAR containers (.mcap/.bag), image sequences, calibration JSON, and masks.");

        nb::class_<slam::Session>(module, "Session")
            .def(nb::init<>())
            .def(
                "start",
                [](slam::Session& session,
                   const nb::object& video,
                   const std::string& calibration,
                   int width,
                   double fps,
                   bool realtime,
                   bool use_orientation,
                   bool depth_detail,
                   const std::string& decoder,
                   bool progressive_depth,
                   size_t maximum_frames,
                   const std::string& color_matrix,
                   bool feature_overlap,
                   const std::string& camera_vendor,
                   double start_time,
                   const std::string& depth_method,
                   bool learned_depth_refinement,
                   int learned_depth_refinement_sources,
                   bool learned_depth_refinement_diverse,
                   bool learned_depth_refinement_pyramid,
                   const std::string& surface_policy,
                   double final_drain_budget_seconds,
                   bool no_dense,
                   int feature_extract_width,
                   int sift_octaves,
                   int sift_filter_max_extrema,
                   bool sift_pipeline_overlap,
                   bool tracker_cpu_affinity,
                   bool save_camera_images,
                   double final_sparse_ba_budget_seconds,
                   double rig_display_interval_s,
                   bool gravity_leveling,
                   const std::string& depth_calibration,
                   const std::string& depth_view_gate,
                   int depth_tokens,
                   const std::string& surface_consolidation,
                   int rig_face_size,
                   std::optional<io::CaptureRange> capture_range,
                   std::shared_ptr<slam::CaptureMaskSpec> capture_masks,
                   const std::vector<std::string>& videos,
                   double bulk_publish_interval,
                   int parallel_submap_workers,
                   bool auto_order_clips,
                   bool auto_dynamic_mask,
                   const std::string& work_directory,
                   const std::string& packed_fisheye_layout,
                   const bool reverse_packed_lenses,
                   const bool assume_equirectangular,
                   std::shared_ptr<slam::CaptureSource> capture_source,
                   const bool operator_mask,
                   const std::optional<bool> convert_hdr_to_sdr,
                   const std::string& color_transform, const ClipColorTransforms& clip_color_transforms,
                   const bool ignore_sky) {
                    if (!std::isfinite(final_sparse_ba_budget_seconds) || final_sparse_ba_budget_seconds < 0)
                        throw std::invalid_argument(
                            "final_sparse_ba_budget_seconds must be finite and nonnegative (0 disables final sparse BA)");
                    if (!std::isfinite(final_drain_budget_seconds) || final_drain_budget_seconds < 0)
                        throw std::invalid_argument(
                            "final_drain_budget_seconds must be finite and nonnegative (0 is unbounded)");
                    if (!std::isfinite(bulk_publish_interval) || bulk_publish_interval < 0)
                        throw std::invalid_argument(
                            "bulk_publish_interval must be finite and nonnegative");
                    if (parallel_submap_workers < 0 || parallel_submap_workers > 4)
                        throw std::invalid_argument(
                            "parallel_submap_workers must be between 0 (auto) and 4");

                    slam::Options options;
                    if (!videos.empty()) {
                        options.videos.reserve(videos.size());
                        for (const auto& v : videos) {
                            if (!v.empty())
                                options.videos.push_back(core::utf8_to_path(v));
                        }
                    }
                    if (nb::isinstance<nb::str>(video)) {
                        options.video = core::utf8_to_path(nb::cast<std::string>(video));
                    } else if (nb::hasattr(video, "__fspath__")) {
                        options.video = core::utf8_to_path(nb::cast<std::string>(video.attr("__fspath__")()));
                    } else if (!video.is_none()) {
                        std::vector<std::string> seq;
                        if (nb::isinstance<nb::list>(video) || nb::isinstance<nb::tuple>(video)) {
                            for (const auto& item : video) {
                                if (nb::isinstance<nb::str>(item))
                                    seq.push_back(nb::cast<std::string>(item));
                                else if (nb::hasattr(item, "__fspath__"))
                                    seq.push_back(nb::cast<std::string>(item.attr("__fspath__")()));
                                else
                                    throw nb::type_error("video sequence elements must be path strings or os.PathLike");
                            }
                        } else {
                            throw nb::type_error("video must be a path string, os.PathLike, or sequence of paths");
                        }
                        if (options.videos.empty()) {
                            options.videos.reserve(seq.size());
                            for (const auto& v : seq) {
                                if (!v.empty())
                                    options.videos.push_back(core::utf8_to_path(v));
                            }
                        }
                    }
                    if (!options.videos.empty())
                        options.video = options.videos.front();
                    options.calibration = core::utf8_to_path(calibration);
                    options.camera_vendor = slam::cameraVendorFromString(camera_vendor);
                    options.start_timestamp = start_time;
                    options.processing_width = width;
                    options.target_fps = fps;
                    options.realtime = realtime;
                    options.use_orientation = use_orientation;
                    options.gravity_leveling = gravity_leveling;
                    options.decoder = decoder;
                    options.color_matrix = color_matrix;
                    options.progressive_depth = progressive_depth;
                    options.maximum_frames = maximum_frames;
                    options.feature_overlap = feature_overlap;
                    options.depth_method = slam::depthMethodFromString(depth_method);
                    options.learned_depth_refinement = learned_depth_refinement;
                    options.learned_depth_refinement_sources = learned_depth_refinement_sources;
                    options.learned_depth_refinement_diverse = learned_depth_refinement_diverse;
                    options.learned_depth_refinement_pyramid = learned_depth_refinement_pyramid;
                    options.surface_policy = surface_policy;
                    options.surface_consolidation = slam::surfaceConsolidationModeFromString(surface_consolidation);
                    options.final_drain_budget_seconds = final_drain_budget_seconds;
                    options.no_dense = no_dense;
                    options.feature_extract_width = feature_extract_width;
                    options.sift_octaves = sift_octaves;
                    options.sift_filter_max_extrema = sift_filter_max_extrema;
                    options.sift_pipeline_overlap = sift_pipeline_overlap;
                    options.tracker_cpu_affinity = tracker_cpu_affinity;
                    options.save_camera_images = save_camera_images;
                    options.color = resolvePythonVideoColorOptions(
                        convert_hdr_to_sdr, color_transform, io::video::VideoColorMode::Original, clip_color_transforms);
                    options.final_sparse_ba_budget_seconds = final_sparse_ba_budget_seconds;
                    options.rig_display_interval_s = rig_display_interval_s;
                    options.depth_calibration = depth_calibration;
                    options.depth_view_gate = depth_view_gate;
                    options.depth_tokens = depth_tokens;
                    options.rig_face_size = rig_face_size;
                    options.bulk_publish_interval = bulk_publish_interval;
                    options.parallel_submap_workers = parallel_submap_workers;
                    options.auto_order_clips = auto_order_clips;
                    options.auto_dynamic_mask = auto_dynamic_mask;
                    options.operator_mask = operator_mask;
                    options.ignore_sky = ignore_sky;
                    if (capture_range)
                        options.range = *capture_range;
                    options.assume_equirectangular = assume_equirectangular;
                    if (!packed_fisheye_layout.empty())
                        options.packed_fisheye = slam::packedFisheyeFromString(packed_fisheye_layout, reverse_packed_lenses);
                    options.capture_source = std::move(capture_source);
                    if (capture_masks)
                        options.capture_masks = capture_masks->snapshot();
                    options.on_update = [] { request_redraw(); };

                    const auto run_id = core::generate_uuid_v4().to_string();
                    if (work_directory.empty()) {
                        const auto paths = core::UserPaths::resolve();
                        if (!paths)
                            throw std::runtime_error("Cannot resolve camera image storage");
                        options.camera_image_directory = paths->dataDir() / "slam" / run_id;
                    } else {
                        const auto root = validateSlamWorkDirectory(work_directory);
                        // Capture discovery skips dot-prefixed directories. The chosen root
                        // may itself contain the source image sequence.
                        options.work_directory = root / (".lfs-slam-" + run_id);
                        options.camera_image_directory = options.work_directory / "images";
                    }
                    if (depth_detail && !no_dense)
                        options.depth_weights = lfs::core::nn::models::defaultDa3WeightsPath();

                    nb::gil_scoped_release release;
                    session.start(options);
                },
                nb::arg("video"),
                nb::arg("calibration") = "",
                nb::arg("width") = 1920,
                nb::arg("fps") = 30.0,
                nb::arg("realtime") = false,
                nb::arg("use_orientation") = true,
                nb::arg("depth_detail") = true,
                nb::arg("decoder") = "auto",
                nb::arg("progressive_depth") = true,
                nb::arg("maximum_frames") = size_t(0),
                nb::arg("color_matrix") = "legacy",
                nb::arg("feature_overlap") = true,
                nb::arg("camera_vendor") = "auto",
                nb::arg("start_time") = 0.0,
                nb::arg("depth_method") = "auto",
                nb::arg("learned_depth_refinement") = true,
                nb::arg("learned_depth_refinement_sources") = 5,
                nb::arg("learned_depth_refinement_diverse") = true,
                nb::arg("learned_depth_refinement_pyramid") = true,
                nb::arg("surface_policy") = "balanced",
                nb::arg("final_drain_budget_seconds") = 30.0,
                nb::arg("no_dense") = false,
                nb::arg("feature_extract_width") = 0,
                nb::arg("sift_octaves") = 4,
                nb::arg("sift_filter_max_extrema") = 4000,
                nb::arg("sift_pipeline_overlap") = true,
                nb::arg("tracker_cpu_affinity") = false,
                nb::arg("save_camera_images") = false,
                nb::arg("final_sparse_ba_budget_seconds") = 85.0,
                nb::arg("rig_display_interval_s") = 0.5,
                nb::arg("gravity_leveling") = true,
                nb::arg("depth_calibration") = "scale",
                nb::arg("depth_view_gate") = "permissive",
                nb::arg("depth_tokens") = lfs::core::nn::models::kDa3ProductionTokens,
                nb::arg("surface_consolidation") = "on",
                nb::arg("rig_face_size") = 512,
                nb::arg("capture_range") = std::nullopt,
                nb::arg("capture_masks") = nullptr,
                nb::arg("videos") = std::vector<std::string>{},
                nb::arg("bulk_publish_interval") = 0.2,
                nb::arg("parallel_submap_workers") = 0,
                nb::arg("auto_order_clips") = true,
                nb::arg("auto_dynamic_mask") = false,
                nb::arg("work_directory") = "",
                nb::arg("packed_fisheye_layout") = "",
                nb::arg("reverse_packed_lenses") = false,
                nb::arg("assume_equirectangular") = false,
                nb::arg("capture_source") = nullptr,
                nb::arg("operator_mask") = true,
                nb::kw_only(),
                nb::arg("convert_hdr_to_sdr") = nb::none(),
                nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{},
                nb::arg("ignore_sky") = true)
            .def("gravity_alignment", [](const slam::Session& session) {
                const auto snapshot = session.snapshot();
                const auto& g = snapshot->gravity_alignment;
                nb::dict result;
                result["status"] = snapshot->gravity_leveling ? g.status : "Gravity leveling disabled";
                result["enabled"] = snapshot->gravity_leveling;
                result["source"] = slam::gravitySourceName(g.source);
                const auto rotation = snapshot->outputAlignment();
                result["available"] = g.available;
                result["samples"] = g.samples;
                result["down_map"] = nb::make_tuple(g.down_map.x, g.down_map.y, g.down_map.z);
                result["median_degrees"] = g.median_degrees;
                result["p95_degrees"] = g.p95_degrees;
                nb::list rows;
                for (int row = 0; row < 3; ++row)
                    rows.append(nb::make_tuple(rotation[0][row], rotation[1][row], rotation[2][row]));
                result["rotation_rows"] = rows;
                return result;
            })
            .def("pause", &slam::Session::pause, nb::arg("paused"))
            .def("stop", &slam::Session::stop, nb::call_guard<nb::gil_scoped_release>())
            .def("set_followed_submap", &slam::Session::setFollowedSubmap, nb::arg("chunk_index") = -1, "Select which submap worker (-1 = auto) streams live 3D map and preview during parallel tracking.")
            .def_prop_ro("followed_submap", &slam::Session::followedSubmap)
            .def("propose_keyframes", [](const slam::Session& session, const bool sharp_only, const float min_sharpness_ratio, const bool spatial_select, const float max_overlap_pct, const size_t target_max_frames, const float default_export_fps, const float target_export_fps, const bool use_tracked_trajectory) {
                    slam::DatasetFrameSelectionOptions opts;
                    opts.enabled = true;
                    opts.sharp_only = sharp_only;
                    opts.min_sharpness_ratio = min_sharpness_ratio;
                    opts.spatial_select = spatial_select;
                    opts.max_overlap_pct = max_overlap_pct;
                    opts.target_max_frames = target_max_frames;
                    opts.default_export_fps = default_export_fps;
                    opts.target_export_fps = target_export_fps;
                    opts.use_tracked_trajectory = use_tracked_trajectory;
                    slam::DatasetFrameProposal proposal;
                    {
                        nb::gil_scoped_release release;
                        proposal = session.proposeDatasetKeyframes(opts);
                    }
                    nb::dict out;
                    out["total_keyframes"] = proposal.total_keyframes;
                    out["proposed_keyframes"] = proposal.proposed_keyframes;
                    out["proposed_by_clip"] = proposal.proposed_by_clip;
                    out["blurry_rejected"] = proposal.blurry_rejected;
                    out["spatial_rejected"] = proposal.spatial_rejected;
                    out["median_sharpness"] = proposal.median_sharpness;
                    out["auto_target_frames"] = proposal.auto_target_frames;
                    out["total_tracked_frames"] = proposal.total_tracked_frames;
                    out["tracked_duration_sec"] = proposal.tracked_duration_sec;
                    nb::list ids;
                    for (const uint32_t id : proposal.selected_camera_ids)
                        ids.append(id);
                    out["selected_camera_ids"] = std::move(ids);
                    return out; }, nb::arg("sharp_only") = true, nb::arg("min_sharpness_ratio") = 0.80f, nb::arg("spatial_select") = true, nb::arg("max_overlap_pct") = 70.0f, nb::arg("target_max_frames") = size_t(0), nb::arg("default_export_fps") = 2.0f, nb::arg("target_export_fps") = 0.0f, nb::arg("use_tracked_trajectory") = true, "Propose sharp, spatially distinct frames post-hoc for 3DGS dataset creation using target_export_fps (or default_export_fps) without an artificial frame cap.")
            .def("export_colmap", [](const slam::Session& session, const std::string& output_dir, size_t max_points, const std::optional<nb::dict>& frame_selection, const bool binary, const bool undistort, const std::optional<bool> convert_hdr_to_sdr, const std::string& color_transform, const ClipColorTransforms& clip_color_transforms, const std::optional<nb::callable>& progress, const std::optional<std::array<double, 16>>& output_transform, std::stop_source* const cancel) {
                    const auto path = core::utf8_to_path(output_dir);
                    const auto sel = parseFrameSelection(frame_selection);
                    slam::DatasetExportOptions options{.binary = binary, .undistort = undistort};
                    options.color = resolveOptionalPythonVideoColorOptions(convert_hdr_to_sdr, color_transform, clip_color_transforms);
                    options.output_transform = datasetOutputTransform(output_transform);
                    options.stop = cancel ? cancel->get_token() : std::stop_token{};
                    if (progress) {
                        auto cb_mutex = std::make_shared<std::mutex>();
                        const auto stop = options.stop;
                        options.progress = [&, cb_mutex, stop, last_phase = std::optional<slam::DatasetExportPhase>{},
                                            last_update = std::chrono::steady_clock::time_point{}](
                                               slam::DatasetExportPhase phase, size_t done, size_t total) mutable {
                            if (stop.stop_requested())
                                return;
                            {
                                std::lock_guard lock(*cb_mutex);
                                const auto now = std::chrono::steady_clock::now();
                                if (phase == last_phase && done != total &&
                                    now - last_update < std::chrono::milliseconds(100))
                                    return;
                                last_phase = phase;
                                last_update = now;
                            }
                            if (stop.stop_requested())
                                return;
                            nb::gil_scoped_acquire acquire;
                            (*progress)(static_cast<int>(phase), done, total);
                        };
                    }
                    {
                        nb::gil_scoped_release release;
                        session.exportColmap(path, max_points, sel, options);
                    }
                    return core::path_to_utf8(path); }, nb::arg("output_dir"), nb::arg("max_points") = size_t(4000000), nb::arg("frame_selection") = nb::none(), nb::kw_only(), nb::arg("binary") = true, nb::arg("undistort") = false, nb::arg("convert_hdr_to_sdr") = nb::none(), nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{}, nb::arg("progress") = nb::none(), nb::arg("output_transform") = nb::none(), nb::arg("cancel") = nb::none(), "Export a COLMAP dataset with optional image and mask undistortion, HDR video tone mapping to SDR, progress(phase, completed, total), and cooperative cancellation via capture.OpenCancellation. Phases: 0 preparation, 1 images, 2 masks, 3 undistortion, 4 sparse model. output_transform optionally places the gravity-aligned dataset using a column-major 4x4 similarity matrix.")
            .def("_export_colmap_with_masks", [](const slam::Session& session, const std::string& output_dir, size_t max_points, const std::optional<nb::dict>& frame_selection, const bool binary, const bool undistort, const std::optional<bool> convert_hdr_to_sdr, const std::string& color_transform, const ClipColorTransforms& clip_color_transforms, const std::optional<nb::callable>& progress, const std::optional<std::array<double, 16>>& output_transform, std::stop_source* const cancel) {
                    const auto path = core::utf8_to_path(output_dir);
                    const auto sel = parseFrameSelection(frame_selection);
                    // Capture training presets apply only to visual depth, including when masks require disk staging.
                    slam::DatasetExportOptions options{.binary = binary, .undistort = undistort, .visual_seed_only = true};
                    options.color = resolveOptionalPythonVideoColorOptions(convert_hdr_to_sdr, color_transform, clip_color_transforms);
                    options.output_transform = datasetOutputTransform(output_transform);
                    options.stop = cancel ? cancel->get_token() : std::stop_token{};
                    if (progress) {
                        auto cb_mutex = std::make_shared<std::mutex>();
                        const auto stop = options.stop;
                        options.progress = [&, cb_mutex, stop, last_phase = std::optional<slam::DatasetExportPhase>{},
                                            last_update = std::chrono::steady_clock::time_point{}](
                                               slam::DatasetExportPhase phase, size_t done, size_t total) mutable {
                            if (stop.stop_requested())
                                return;
                            {
                                std::lock_guard lock(*cb_mutex);
                                const auto now = std::chrono::steady_clock::now();
                                if (phase == last_phase && done != total &&
                                    now - last_update < std::chrono::milliseconds(100))
                                    return;
                                last_phase = phase;
                                last_update = now;
                            }
                            if (stop.stop_requested())
                                return;
                            nb::gil_scoped_acquire acquire;
                            (*progress)(static_cast<int>(phase), done, total);
                        };
                    }
                    std::vector<core::param::CameraMaskSpec> exported_camera_masks;
                    {
                        nb::gil_scoped_release release;
                        session.exportColmap(path, max_points, sel, options, &exported_camera_masks);
                    }
                    nb::list masks_out;
                    for (const auto& cm : exported_camera_masks) {
                        nb::dict item;
                        item["camera"] = cm.camera;
                        item["file"] = core::path_to_utf8(cm.file);
                        masks_out.append(std::move(item));
                    }
                    return nb::make_tuple(core::path_to_utf8(path), std::move(masks_out)); }, nb::arg("output_dir"), nb::arg("max_points") = size_t(4000000), nb::arg("frame_selection") = nb::none(), nb::kw_only(), nb::arg("binary") = true, nb::arg("undistort") = false, nb::arg("convert_hdr_to_sdr") = nb::none(), nb::arg("color_transform") = "", nb::arg("clip_color_transforms") = ClipColorTransforms{}, nb::arg("progress") = nb::none(), nb::arg("output_transform") = nb::none(), nb::arg("cancel") = nb::none())
            .def("handoff_to_scene", [](const slam::Session& session, const std::string& image_cache_dir, const size_t max_points, const std::optional<nb::dict>& frame_selection, const std::optional<std::array<double, 16>>& output_transform, std::stop_source* const cancel) {
                    const auto sel = parseFrameSelection(frame_selection);
                    const auto stop = cancel ? cancel->get_token() : std::stop_token{};
                    if (stop.stop_requested())
                        throw core::OperationCancelled();
                    PreparedSlamHandoff prepared;
                    const auto caller_cache = image_cache_dir.empty()
                                                  ? std::filesystem::path{}
                                                  : core::utf8_to_path(image_cache_dir);
                    {
                        nb::gil_scoped_release release;
                        try {
                            std::filesystem::path effective_cache = caller_cache;
                            if (effective_cache.empty()) {
                                auto cache = core::native_fs::temp_directory_path() /
                                             ("lichtfeld_slam_handoff_" + core::generate_uuid_v4().to_string());
                                if (!core::native_fs::create_directory(cache))
                                    throw std::runtime_error("Could not reserve the SLAM handoff cache");
                                prepared.owned_cache = std::move(cache);
                                effective_cache = prepared.owned_cache;
                            }
                            prepared.dataset.emplace(session.buildInMemoryDataset(
                                effective_cache, max_points, sel, {}, false,
                                datasetOutputTransform(output_transform), stop));
                            if (stop.stop_requested()) {
                                prepared.dispose();
                                throw core::OperationCancelled();
                            }
                        } catch (...) {
                            prepared.dispose();
                            throw;
                        }
                    }
                    if (stop.stop_requested()) {
                        nb::gil_scoped_release release;
                        prepared.dispose();
                        throw core::OperationCancelled();
                    }
                    auto built = std::move(*prepared.dataset);
                    prepared.dataset.reset();
                    auto* storage_adopted = (!prepared.owned_cache.empty() && built.staging_root == prepared.owned_cache)
                                                ? &prepared.handed_to_scene
                                                : nullptr;
                    return applySlamHandoff(std::move(built), storage_adopted); }, nb::arg("image_cache_dir") = "", nb::arg("max_points") = size_t(0), nb::arg("frame_selection") = nb::none(), nb::kw_only(), nb::arg("output_transform") = nb::none(), nb::arg("cancel") = nb::none(), "Zero-copy in-memory SLAM -> 3DGS scene handoff skipping disk COLMAP round-trip. output_transform optionally places the gravity-aligned dataset using a column-major 4x4 similarity matrix.")
            .def("_validate_dataset_destination", [](const slam::Session& session, const std::string& destination, const std::vector<std::string>& extra_sources) {
                    const auto state = session.snapshot();
                    if (!state)
                        throw std::runtime_error("No SLAM snapshot available to export");
                    std::vector<std::filesystem::path> protected_sources;
                    protected_sources.reserve(extra_sources.size());
                    for (const auto& source : extra_sources) {
                        if (!source.empty())
                            protected_sources.push_back(core::utf8_to_path(source));
                    }
                    nb::gil_scoped_release release;
                    slam::validateDatasetExportDestination(*state, core::utf8_to_path(destination), protected_sources); }, nb::arg("destination"), nb::arg("extra_sources") = std::vector<std::string>{})
            .def("_prepare_handoff", [](const slam::Session& session, const std::optional<nb::dict>& frame_selection, uint64_t scene_generation, const std::optional<nb::callable>& progress, const std::string& staging_dir, const size_t max_points, const std::optional<std::array<double, 16>>& output_transform, std::stop_source* const cancel) {
                    const auto selection = parseFrameSelection(frame_selection);
                    const auto stop = cancel ? cancel->get_token() : std::stop_token{};
                    auto prepared = std::make_shared<PreparedSlamHandoff>();
                    slam::DatasetExportProgress progress_cb;
                    if (progress) {
                        auto cb_mutex = std::make_shared<std::mutex>();
                        progress_cb = [&, cb_mutex, stop, last_phase = std::optional<slam::DatasetExportPhase>{},
                                       last_update = std::chrono::steady_clock::time_point{}](
                                          slam::DatasetExportPhase phase, size_t done, size_t total) mutable {
                            if (stop.stop_requested())
                                return;
                            {
                                std::lock_guard lock(*cb_mutex);
                                const auto now = std::chrono::steady_clock::now();
                                if (phase == last_phase && done != total &&
                                    now - last_update < std::chrono::milliseconds(100))
                                    return;
                                last_phase = phase;
                                last_update = now;
                            }
                            if (stop.stop_requested())
                                return;
                            nb::gil_scoped_acquire acquire;
                            (*progress)(static_cast<int>(phase), done, total);
                        };
                    }
                    {
                        nb::gil_scoped_release release;
                        try {
                            if (stop.stop_requested())
                                throw core::OperationCancelled();
                            if (staging_dir.empty()) {
                                auto cache = core::native_fs::temp_directory_path() /
                                             ("lichtfeld_slam_handoff_" + core::generate_uuid_v4().to_string());
                                if (!core::native_fs::create_directory(cache))
                                    throw std::runtime_error("Could not reserve the SLAM handoff cache");
                                prepared->owned_cache = std::move(cache);
                                prepared->dataset.emplace(session.buildInMemoryDataset(prepared->owned_cache, max_points, selection, progress_cb, false, datasetOutputTransform(output_transform), stop, true));
                            } else {
                                prepared->dataset.emplace(session.buildInMemoryDataset(
                                    validateSlamWorkDirectory(staging_dir), max_points, selection, progress_cb, true, datasetOutputTransform(output_transform), stop, true));
                            }
                            if (stop.stop_requested()) {
                                prepared->dispose();
                                throw core::OperationCancelled();
                            }
                        } catch (...) {
                            prepared->dispose();
                            throw;
                        }
                    }
                    return nb::cpp_function([prepared, scene_generation, stop, persistent = !staging_dir.empty()](const std::string& destination, const bool discard) -> nb::object {
                        if (discard) {
                            {
                                nb::gil_scoped_release release;
                                prepared->dispose();
                            }
                            return nb::none();
                        }
                        if (stop.stop_requested()) {
                            {
                                nb::gil_scoped_release release;
                                prepared->dispose();
                            }
                            throw core::OperationCancelled();
                        }
                        if (slamSceneEpoch() != scene_generation) {
                            {
                                nb::gil_scoped_release release;
                                prepared->dispose();
                            }
                            return nb::none();
                        }
                        if (!prepared->dataset)
                            throw std::runtime_error("SLAM handoff already consumed");
                        if (persistent != !destination.empty())
                            throw std::invalid_argument("A persistent SLAM handoff requires its published dataset folder");
                        auto built = std::move(*prepared->dataset);
                        prepared->dataset.reset();
                        if (persistent) {
                            const auto final_path = validateSlamWorkDirectory(destination);
                            auto& scene = std::get<io::LoadedScene>(built.load_result.data);
                            for (auto& camera : scene.cameras)
                                camera->rebase_asset_paths(built.staging_root, final_path);
                            io::rebase_camera_mask_specs(built.camera_masks, built.staging_root, final_path);
                            built.staging_root = final_path;
                        }
                        auto* storage_adopted = (!prepared->owned_cache.empty() && built.staging_root == prepared->owned_cache)
                                                    ? &prepared->handed_to_scene
                                                    : nullptr;
                        return applySlamHandoff(std::move(built), storage_adopted);
                    }, nb::arg("destination") = "", nb::kw_only(), nb::arg("discard") = false); }, nb::arg("frame_selection"), nb::arg("scene_generation"), nb::arg("progress") = nb::none(), nb::kw_only(), nb::arg("staging_dir") = "", nb::arg("max_points") = size_t(0), nb::arg("output_transform") = nb::none(), nb::arg("cancel") = nb::none())
            .def("trajectory", [](const slam::Session& session) {
                    nb::list result;
                    for (const auto& camera : session.snapshot()->trajectorySamples()) {
                        nb::dict row;
                        const auto q = glm::quat_cast(camera.rotation);
                        row["frame"] = camera.id + 1;
                        row["time"] = camera.timestamp;
                        row["center"] = nb::make_tuple(camera.center.x, camera.center.y, camera.center.z);
                        row["quaternion_wxyz"] = nb::make_tuple(q.w, q.x, q.y, q.z);
                        row["starts_segment"] = camera.starts_segment;
                        result.append(row);
                    }
                    return result; }, "Final/current camera-to-world poses in processing-frame order")
            .def("snapshot", [timeline = std::make_shared<WorkerTimelineCache>()](const slam::Session& session, uint64_t since) -> nb::object {
                    const auto s = session.snapshot();
                    if (s->revision == since)
                        return nb::none();
                    nb::dict result;
                    result["revision"] = s->revision;
                    result["pose_revision"] = s->pose_revision;
                    result["sample_revision"] = s->keyframe_samples ? s->keyframe_samples->revision : 0;
                    result["covisibility_revision"] = s->covisibility_revision;
                    result["lens_count"] = s->lens_count;
                    result["video_count"] = s->video_count;
                    result["active_video_index"] = s->active_video_index;
                    {
                        nb::list vpaths;
                        for (const auto& vp : s->source_video_paths)
                            vpaths.append(core::path_to_utf8(vp));
                        result["source_video_paths"] = std::move(vpaths);
                    }
                    result["pair_skew_ns"] = s->pair_skew_ns;
                    result["source_pts"] = nb::make_tuple(s->source_pts[0], s->source_pts[1]);
                    nb::list inliers_list;
                    for (const size_t cnt : s->lens_inliers)
                        inliers_list.append(cnt);
                    result["lens_inliers"] = nb::tuple(inliers_list);
                    nb::list features_list;
                    for (const size_t cnt : s->lens_features)
                        features_list.append(cnt);
                    result["lens_features"] = nb::tuple(features_list);
                    nb::list arcs_list;
                    for (const auto& [t_from, t_to] : s->loop_arcs)
                        arcs_list.append(nb::make_tuple(t_from, t_to));
                    result["loop_arcs"] = std::move(arcs_list);
                    result["running"] = s->running;
                    result["paused"] = s->paused;
                    result["phase"] = std::string(slam::slamPhaseName(s->phase));
                    result["startup_progress"] = s->startup_progress;
                    result["operator_mask"] = slam::operatorMaskStatusName(s->operator_mask_status);
                    result["state"] = s->state;
                    result["message"] = s->message;
                    result["error"] = s->error;
                    result["calibration_source"] = s->calibration_source;
                    result["centered_principal_point"] = s->centered_principal_point;
                    result["frames"] = s->frames;
                    result["tracked_frames"] = s->tracked_frames;
                    result["lost_frames"] = s->lost_frames;
                    result["features"] = s->features;
                    result["inliers"] = s->inliers;
                    result["keyframes"] = s->keyframes;
                    result["map_points"] = s->map_points;
                    result["masked_keypoints_rejected"] = s->masked_keypoints_rejected;
                    result["masked_keypoints_in_mask"] = s->masked_keypoints_in_mask;
                    result["sky_masked_keypoints"] = s->sky_masked_keypoints;
                    result["sky_fraction"] = s->sky_fraction;
                    result["parallel_submap_active"] = s->parallel_submap_active;
                    result["followed_submap_index"] = s->followed_submap_index;
                    result["requested_submap_index"] = s->requested_submap_index;
                    result["followed_submap_label"] = s->followed_submap_label;
                    result["followed_submap_state"] = s->followed_submap_state;
                    result["followed_submap_loop_closures"] = s->followed_submap_loop_closures;
                    {
                        nb::list followed_arcs;
                        for (const auto& [t_from, t_to] : s->followed_submap_loop_arcs)
                            followed_arcs.append(nb::make_tuple(t_from, t_to));
                        result["followed_submap_loop_arcs"] = std::move(followed_arcs);
                    }
                    timeline->publish(s->followed_submap_timeline, result);
                    result["followed_submap_timestamp"] = s->followed_submap_timestamp;
                    result["followed_submap_duration"] = s->followed_submap_duration;
                    result["live_camera_is_ghost"] = s->live_camera_is_ghost;
                    {
                        nb::list workers;
                        for (const auto& w : s->submap_workers) {
                            nb::dict wd;
                            wd["clip_index"] = w.clip_index;
                            wd["chunk_index"] = w.chunk_index;
                            wd["clip_label"] = w.clip_label;
                            wd["take_group_index"] = w.take_group_index;
                            wd["take_label"] = w.take_label;
                            const char* state_str = "queued";
                            switch (w.state) {
                            case slam::SubmapWorkerState::Queued: state_str = "queued"; break;
                            case slam::SubmapWorkerState::Tracking: state_str = "tracking"; break;
                            case slam::SubmapWorkerState::Done: state_str = "done"; break;
                            case slam::SubmapWorkerState::Merging: state_str = "merging"; break;
                            case slam::SubmapWorkerState::Failed: state_str = "failed"; break;
                            case slam::SubmapWorkerState::Cancelled: state_str = "cancelled"; break;
                            }
                            wd["state"] = state_str;
                            wd["progress"] = w.progress;
                            wd["frames_processed"] = w.frames_processed;
                            wd["keyframes"] = w.keyframes;
                            wd["median_reproj_px"] = w.median_reproj_px;
                            wd["rot_priors"] = w.rot_priors;
                            wd["orphan_submaps"] = w.orphan_submaps;
                            wd["has_attitude"] = w.has_attitude;
                            wd["empty_warning"] = w.empty_warning;
                            wd["high_reproj_warning"] = w.high_reproj_warning;
                            wd["warning_text"] = w.warning_text;
                            workers.append(std::move(wd));
                        }
                        result["submap_workers"] = std::move(workers);
                    }
                    {
                        nb::dict ms;
                        const auto& sum = s->submap_merge_summary;
                        ms["valid"] = sum.valid;
                        ms["submaps_total"] = sum.submaps_total;
                        ms["submaps_merged"] = sum.submaps_merged;
                        ms["submaps_disconnected"] = sum.submaps_disconnected;
                        ms["submaps_empty"] = sum.submaps_empty;
                        ms["submaps_failed"] = sum.submaps_failed;
                        ms["submaps_cancelled"] = sum.submaps_cancelled;
                        ms["seam_matches"] = sum.seam_matches;
                        ms["fused_landmarks"] = sum.fused_landmarks;
                        ms["global_ba_applied"] = sum.global_ba_applied;
                        ms["global_ba_budget_exhausted"] = sum.global_ba_budget_exhausted;
                        ms["merge_seconds"] = sum.merge_seconds;
                        if (sum.valid) {
                            const auto& d = sum.diagnostics;
                            nb::list passes;
                            for (const auto& pass : d.verification)
                                passes.append(nb::make_tuple(pass.verified, pass.matched, pass.low()));
                            ms["verification"] = std::move(passes);
                            ms["seam_errors"] = d.seam_errors;
                            ms["scales"] = d.scales;
                            ms["focal_lengths"] = d.focal_lengths;
                            ms["depth_requested"] = d.depth_requested;
                            ms["pruned"] = d.pruned;
                            ms["disconnected_ids"] = d.disconnected_ids;
                            ms["empty_ids"] = d.empty_ids;
                            ms["non_kf"] = d.non_kf;
                            ms["refined"] = d.refined;
                            ms["bridged"] = d.bridged;
                            ms["fallback"] = d.fallback;
                            ms["median_error"] = d.median_error;
                            ms["ba_runs"] = d.ba_runs;
                            ms["ba_applied"] = d.ba_applied;
                            ms["solver_seconds"] = d.solver_seconds;
                            ms["budget_seconds"] = d.budget_seconds;
                            ms["rejected_cameras"] = d.rejected_cameras;
                            nb::dict clips;
                            for (const auto& [id, clip] : d.clips)
                                clips[nb::int_(id)] = nb::make_tuple(clip.non_kf, clip.fallback, clip.rejected_intrinsics);
                            ms["clip_diagnostics"] = std::move(clips);
                        }
                        nb::list disc;
                        for (const auto& name : sum.disconnected_clip_names)
                            disc.append(name);
                        ms["disconnected_clip_names"] = std::move(disc);
                        nb::list empty_names;
                        for (const auto& name : sum.empty_clip_names)
                            empty_names.append(name);
                        ms["empty_clip_names"] = std::move(empty_names);
                        nb::list failed_names;
                        for (const auto& name : sum.failed_clip_names)
                            failed_names.append(name);
                        ms["failed_clip_names"] = std::move(failed_names);
                        result["submap_merge_summary"] = std::move(ms);
                    }
                    {
                        nb::list groups;
                        for (const int gi : s->clip_take_group_indices)
                            groups.append(gi);
                        result["clip_take_group_indices"] = std::move(groups);
                        nb::list glabels;
                        for (const auto& gl : s->clip_take_labels)
                            glabels.append(gl);
                        result["clip_take_labels"] = std::move(glabels);
                    }
                    result["orientation_status"] = s->orientation_status;
                    result["orientation_samples"] = s->orientation_samples;
                    result["orientation_predictions"] = s->orientation_predictions;
                    result["acceleration_predictions"] = s->acceleration_predictions;
                    result["timestamp"] = s->timestamp;
                    result["duration"] = s->duration;
                    result["rmse"] = s->rmse;
                    result["lidar_rmse_m"] = s->lidar_rmse_m;
                    result["reprojection_median_px"] = s->reprojection_median_px;
                    result["processing_ms"] = s->processing_ms;
                    result["image_rmse"] = s->image_rmse;
                    result["feature_ms"] = s->feature_ms;
                    result["tracking_ms"] = s->tracking_ms;
                    result["publish_ms"] = s->publish_ms;
                    result["bulk_revision"] = s->bulk_revision;
                    result["map_version"] = s->map_version;
                    result["decode_ms"] = s->decode_ms;
                    result["conversion_ms"] = s->conversion_ms;
                    result["map_lock_wait_ms"] = s->map_lock_wait_ms;
                    result["jpeg_ms"] = s->jpeg_ms;
                    result["jpeg_ms_median"] = s->jpeg_ms_median;
                    result["jpeg_ms_mean"] = s->jpeg_ms_mean;
                    result["jpeg_ms_p95"] = s->jpeg_ms_p95;
                    result["jpeg_encodes"] = s->jpeg_encodes;
                    result["jpeg_failures"] = s->jpeg_failures;
                    result["camera_images_written"] = s->camera_images_written;
                    result["track_lock_hold_ms"] = s->track_lock_hold_ms;
                    result["motion_track_ms"] = s->motion_track_ms;
                    result["bow_track_ms"] = s->bow_track_ms;
                    result["robust_track_ms"] = s->robust_track_ms;
                    result["local_map_search_ms"] = s->local_map_search_ms;
                    result["pose_optimize_ms"] = s->pose_optimize_ms;
                    result["update_last_frame_ms"] = s->update_last_frame_ms;
                    result["backend_inliers"] = s->backend_inliers;
                    result["local_landmarks_considered"] = s->local_landmarks_considered;
                    result["bounded_association_frames"] = s->bounded_association_frames;
                    result["association_fallback_frames"] = s->association_fallback_frames;
                    result["provenance_dropped"] = s->provenance_dropped;
                    result["viewport_queue_overflows"] = s->viewport_queue_overflows;
                    result["startup_seconds"] = s->startup_seconds;
                    result["optimization_drain_seconds"] = s->optimization_drain_seconds;
                    result["final_depth_drain_seconds"] = s->final_depth_drain_seconds;
                    result["required_drain_seconds"] = s->required_drain_seconds;
                    result["final_ba_seconds"] = s->final_ba_seconds;
                    result["final_ba_attempted"] = s->final_ba_attempted;
                    result["final_ba_applied"] = s->final_ba_applied;
                    result["final_ba_status"] = s->final_ba_status;
                    result["final_ba_iterations"] = s->final_ba_iterations;
                    result["final_ba_initial_cost"] = s->final_ba_initial_cost;
                    result["final_ba_final_cost"] = s->final_ba_final_cost;
                    result["waiting_selected_frames"] = s->waiting_selected_frames;
                    result["peak_waiting_selected_frames"] = s->peak_waiting_selected_frames;
                    result["decoded_source_frames"] = s->decoded_source_frames;
                    result["hardware_frames"] = s->hardware_frames;
                    result["software_frames"] = s->software_frames;
                    result["color_converted_frames"] = s->color_converted_frames;
                    result["hw_to_cpu_transfers"] = s->hw_to_cpu_transfers;
                    result["hdr_tonemap_init_seconds"] = s->hdr_tonemap_init_seconds;
                    result["hdr_tonemap_seconds"] = s->hdr_tonemap_seconds;
                    result["hdr_tonemap_readback_seconds"] = s->hdr_tonemap_readback_seconds;
                    result["color_conversion_backend"] = s->color_conversion_backend;
                    result["hardware_decode"] = s->hardware_decode;
                    result["decoder_fallback"] = s->decoder_fallback;
                    result["fisheye"] = s->fisheye;
                    result["loop_detection_enabled"] = s->loop_detection_enabled;
                    result["loop_ba_running"] = s->loop_ba_running;
                    result["loop_checks"] = s->loop_checks;
                    result["loop_candidates"] = s->loop_candidates;
                    result["loop_closures"] = s->loop_closures;
                    result["local_ba_runs"] = s->local_ba_runs;
                    result["relocalizations"] = s->relocalizations;
                    result["relocalization_ms"] = s->relocalization_ms;
                    result["relocalization_candidates"] = s->relocalization_candidates;
                    result["depth_points"] = s->depth_point_count;
                    result["has_visual_depth_seed"] = slam::exportPointSource(*s) == slam::ExportPointSource::VisualDepth;
                    result["depth_views"] = s->depth_views;
                    result["depth_total"] = s->depth_total;
                    result["depth_accepted"] = s->depth_accepted;
                    result["depth_message"] = s->depth_message;
                    result["depth_error"] = s->depth_error;
                    result["depth_seconds"] = s->depth_seconds;
                    result["depth_updates"] = s->depth_updates;
                    result["depth_pending_views"] = s->depth_pending_views;
                    result["surface_consolidation_seconds"] = s->surface_consolidation_seconds;
                    result["surface_consolidation_peak_extra_bytes"] = s->surface_consolidation_peak_extra_bytes;
                    result["surface_consolidation_minor_mode_removed"] = s->surface_consolidation_minor_mode_removed;
                    result["surface_consolidation_free_space_removed"] = s->surface_consolidation_free_space_removed;
                    result["surface_carving_seconds"] = s->surface_carving_seconds;
                    result["surface_carving_peak_extra_bytes"] = s->surface_carving_peak_extra_bytes;
                    result["surface_carving_see_through_removed"] = s->surface_carving_see_through_removed;
                    result["surface_carving_tube_removed"] = s->surface_carving_tube_removed;
                    result["surface_carving_tube_radius"] = s->surface_carving_tube_radius;
                    result["surface_carving_clearance"] = s->surface_carving_clearance;
                    result["surface_carving_height"] = s->surface_carving_height;
                    result["learned_depth_refinement_attempts"] = s->learned_depth_refinement_attempts;
                    result["learned_depth_refinement_skipped"] = s->learned_depth_refinement_skipped;
                    result["depth_revision"] = s->depth_revision;
                    result["depth_completed_ns"] = s->depth_completed_ns;
                    result["depth_source_timestamp"] = s->depth_source_timestamp;
                    result["depth_work_source_timestamp"] = s->depth_work_source_timestamp;
                    result["depth_surface_stale"] = s->depth_surface_stale;
                    result["depth_map_version"] = s->depth_map_version;
                    result["depth_surface_compatible_map_version"] = s->depth_surface_compatible_map_version;
                    result["depth_dependency_version_matches"] = s->depth_dependency_version_matches;
                    result["depth_dependency_version_failures"] = s->depth_dependency_version_failures;
                    result["stale_depth_results"] = s->stale_depth_results;
                    result["preview"] = s->preview.is_valid() ? nb::cast(PyTensor(s->preview)) : nb::none();
                    result["preview_right"] = s->preview_right.is_valid() ? nb::cast(PyTensor(s->preview_right)) : nb::none();
                    result["preview_ref"] = s->preview_ref.is_valid() ? nb::cast(PyTensor(s->preview_ref)) : nb::none();
                    result["preview_ref_right"] = s->preview_ref_right.is_valid() ? nb::cast(PyTensor(s->preview_ref_right)) : nb::none();
                    result["preview_revision_left"] = s->preview_revision_left;
                    result["preview_revision_right"] = s->preview_revision_right;
                    result["preview_ref_revision_left"] = s->preview_ref_revision_left;
                    result["preview_ref_revision_right"] = s->preview_ref_revision_right;
                    result["preview_source_frame_left"] =
                        s->has_preview_source_frame_left ? nb::cast(s->preview_source_frame_left) : nb::none();
                    result["preview_source_frame_right"] =
                        s->has_preview_source_frame_right ? nb::cast(s->preview_source_frame_right) : nb::none();
                    result["preview_source_lens_left"] = s->preview_source_lens_left;
                    result["preview_source_lens_right"] = s->preview_source_lens_right;
                    {
                        nb::dict tp;
                        tp["fps"] = s->throughput.fps;
                        tp["avg_fps"] = s->throughput.avg_fps;
                        tp["rate_instant"] = s->throughput.rate_instant;
                        tp["realtime_factor"] = s->throughput.realtime_factor;
                        tp["avg_realtime_factor"] = s->throughput.avg_realtime_factor;
                        tp["active_elapsed_sec"] = s->throughput.active_elapsed_sec;
                        tp["stage_elapsed_sec"] = s->throughput.stage_elapsed_sec;
                        tp["stage_eta_sec"] = s->throughput.stage_eta_sec;
                        tp["processed_frames"] = s->throughput.processed_frames;
                        tp["media_advanced_sec"] = s->throughput.media_advanced_sec;
                        tp["source_fps"] = s->throughput.source_fps;
                        tp["target_media_sec"] = s->throughput.target_media_sec;
                        tp["rate_unit"] = s->throughput.rate_unit;
                        result["throughput"] = std::move(tp);
                    }
                    return result; }, nb::arg("since") = uint64_t(-1))
            .def("release_finished_resources", [](slam::Session& session) {
                    nb::gil_scoped_release release;
                    session.releaseFinishedResources(); }, "Release heavy point/image/depth buffers retained after session completion")
            .def("covisibility", [](const slam::Session& session) {
                    std::vector<slam::CovisibilityKeyframe> rows;
                    {
                        nb::gil_scoped_release release;
                        rows = session.covisibility();
                    }
                    return covisibilityToPython(rows); }, "Keyframe covisibility: pair index, timestamp, neighbours (other pair, shared landmarks) sorted descending")
            .def("keyframe_samples", [](const slam::Session& session, uint64_t since_pair_index) {
                    std::vector<slam::CameraSample> samples;
                    {
                        nb::gil_scoped_release release;
                        samples = session.keyframeSamples(since_pair_index);
                    }
                    return keyframeSamplesToPython(samples); }, nb::arg("since_pair_index") = uint64_t(0), "Display samples at or after since_pair_index with latest published poses; OpenCV camera-to-world row-major c2w")
            .def("keyframe_sample_changes", [](const slam::Session& session, uint64_t since_revision) {
                    slam::KeyframeSampleChanges changes;
                    {
                        nb::gil_scoped_release release;
                        changes = session.keyframeSampleChanges(since_revision);
                    }
                    nb::dict result;
                    result["revision"] = changes.revision;
                    result["samples"] = keyframeSamplesToPython(changes.samples);
                    return result; }, nb::arg("since_revision") = uint64_t(0))
            .def("covisibility_changes", [](const slam::Session& session, uint64_t since_revision) {
                    slam::CovisibilityChanges changes;
                    {
                        nb::gil_scoped_release release;
                        changes = session.covisibilityChanges(since_revision);
                    }
                    nb::dict result;
                    result["revision"] = changes.revision;
                    result["keyframes"] = covisibilityToPython(changes.keyframes);
                    nb::list removed;
                    for (const auto pair : changes.removed_pair_indices)
                        removed.append(pair);
                    result["removed_pair_indices"] = removed;
                    return result; }, nb::arg("since_revision") = uint64_t(0))
            .def_prop_ro("pose_revision", [](const slam::Session& session) {
                    nb::gil_scoped_release release;
                    return session.poseRevision(); }, "Increments when published keyframe poses change");

        register_slam_scene(module);
        register_slam_playback(module);
    }
} // namespace lfs::python
