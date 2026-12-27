/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_slam_scene.hpp"
#include "py_tensor.hpp"
#include "python/python_runtime.hpp"
#include "visualizer/scene/slam_scene_publisher.hpp"

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <slam/session.hpp>

namespace lfs::python {

    void register_slam_scene(nanobind::module_& module) {
        module.def(
            "point_bounds",
            [](const PyTensor& points) { return vis::slamPointBounds(points.tensor()); },
            nanobind::arg("points"), nanobind::call_guard<nanobind::gil_scoped_release>());

        nanobind::class_<vis::SlamScenePublisher>(module, "ScenePublisher")
            .def(nanobind::init<bool>(), nanobind::arg("record_presentations") = false)
            .def("publish", &vis::SlamScenePublisher::publish, nanobind::arg("session"),
                 nanobind::arg("publish_dense") = true)
            .def("sync_proposed_cameras", [](vis::SlamScenePublisher& self, const slam::Session& session, const std::optional<std::vector<uint32_t>>& selected_ids) { return self.syncProposedCameras(session, selected_ids); }, nanobind::arg("session"), nanobind::arg("selected_ids") = std::nullopt)
            .def("tick_visuals", &vis::SlamScenePublisher::tickVisuals)
            .def("dataset_output_transform", [](const vis::SlamScenePublisher& self) -> std::optional<std::array<double, 16>> {
                const auto* scene = get_application_scene();
                return scene ? self.datasetOutputTransform(*scene) : std::nullopt; }, "Capture the SLAM root placement relative to gravity alignment (column-major matrix).")
            .def("viewport_state", [](const vis::SlamScenePublisher& self) {
                     nanobind::dict result;
                     const auto state = self.viewportState();
                     if (!state)
                         return result;
                     result["center"] = state->center;
                     result["forward"] = state->forward;
                     result["up"] = state->up;
                     result["camera_span"] = state->camera_span;
                     result["scene_scale_unit"] = state->scene_scale_unit;
                     result["ceiling_cutaway_active"] = state->ceiling_cutaway_active;
                     result["loop_closures"] = state->loop_closures;
                     if (state->has_path_bounds) {
                         result["map_center"] = state->map_center;
                         result["map_min"] = state->map_min;
                         result["map_max"] = state->map_max;
                     }
                     if (state->fit_fov)
                         result["fit_fov"] = *state->fit_fov;
                     result["root_uuid"] = state->root_uuid;
                     return result; })
            .def("presentation_receipts", [](const vis::SlamScenePublisher& self) {
                     nanobind::list result;
                     for (const auto& pub : self.presentationReceipts()) {
                         nanobind::dict row;
                         row["consumed_ns"] = pub.consumed_ns;
                         row["presented_ns"] = pub.presented_ns;
                         row["camera_frame"] = pub.camera_frame;
                         row["map_version"] = pub.map_version;
                         row["surface_revision"] = pub.surface_revision;
                         row["surface_points"] = pub.surface_points;
                         row["surface_visible"] = pub.surface_visible;
                         result.append(row);
                     }
                     return result; })
            .def("render_cache_stats", [](const vis::SlamScenePublisher& self) {
                     const auto s = self.renderCacheStats();
                     nanobind::dict result;
                     if (s.has_manager_stats) {
                         result["merge_builds"] = s.merge_builds;
                         result["cache_hits"] = s.cache_hits;
                         result["merge_build_seconds"] = s.merge_build_seconds;
                         result["device_bytes_moved"] = s.device_bytes_moved;
                         result["append_device_bytes"] = s.append_device_bytes;
                         result["pose_device_bytes"] = s.pose_device_bytes;
                         result["visibility_device_bytes"] = s.visibility_device_bytes;
                         result["deletion_rebuild_bytes"] = s.deletion_rebuild_bytes;
                     }
                     result["depth_sequence"] = s.depth_sequence;
                     result["depth_generation"] = s.depth_generation;
                     result["depth_append_publications"] = s.depth_append_publications;
                     result["depth_reset_publications"] = s.depth_reset_publications;
                     result["depth_update_points"] = s.depth_update_points;
                     result["depth_upload_bytes"] = s.depth_upload_bytes;
                     result["held_bulk_updates"] = s.held_bulk_updates;
                     result["displayed_map_version"] = s.displayed_map_version;
                     result["displayed_surface_revision"] = s.displayed_surface_revision;
                     result["displayed_surface_map_version"] = s.displayed_surface_map_version;
                     result["displayed_surface_completed_ns"] = s.displayed_surface_completed_ns;
                     result["camera_nodes"] = s.camera_nodes;
                     result["trajectory_points"] = s.trajectory_points;
                     result["trajectory_sequence"] = s.trajectory_sequence;
                     result["trajectory_generation"] = s.trajectory_generation;
                     result["trajectory_append_publications"] = s.trajectory_append_publications;
                     result["trajectory_reset_publications"] = s.trajectory_reset_publications;
                     result["trajectory_update_points"] = s.trajectory_update_points;
                     result["trajectory_upload_bytes"] = s.trajectory_upload_bytes;
                     result["trajectory_upload_bytes_total"] = s.trajectory_upload_bytes_total;
                     result["trajectory_uuid"] = s.trajectory_uuid;
                     result["root_uuid"] = s.root_uuid;
                     result["surface_uuid"] = s.surface_uuid;
                     result["publication_consumed_ns"] = s.publication_consumed_ns;
                     result["publication_presented_ns"] = s.publication_presented_ns;
                     result["displayed_surface_points"] = s.displayed_surface_points;
                     result["surface_node_present"] = s.surface_node_present;
                     result["surface_shares_snapshot_storage"] = s.surface_shares_snapshot_storage;
                     result["surface_node_visible"] = s.surface_node_visible;
                     return result; })
            .def("set_lidar_color", &vis::SlamScenePublisher::setLidarColor, nanobind::arg("enabled"))
            .def("lidar_color", &vis::SlamScenePublisher::lidarColor)
            .def("set_transient", &vis::SlamScenePublisher::setTransient, nanobind::arg("enabled"))
            .def("transient", &vis::SlamScenePublisher::transient)
            .def("set_color_mode", [](vis::SlamScenePublisher& self, const std::string& mode) {
                     if (mode == "lidar")
                         self.setColorMode(vis::SlamColorMode::LidarHeight);
                     else if (mode == "rgb")
                         self.setColorMode(vis::SlamColorMode::RawRgb);
                     else
                         self.setColorMode(vis::SlamColorMode::LiveRgb); }, nanobind::arg("mode"))
            .def("color_mode", [](const vis::SlamScenePublisher& self) {
                     switch (self.colorMode()) {
                     case vis::SlamColorMode::LidarHeight: return std::string("lidar");
                     case vis::SlamColorMode::RawRgb: return std::string("rgb");
                     default: return std::string("live_rgb");
                     } })
            .def("set_cutaway_mode", [](vis::SlamScenePublisher& self, const std::string& mode) {
                     if (mode == "off")
                         self.setCutawayMode(vis::SlamCutawayMode::Off);
                     else if (mode == "on")
                         self.setCutawayMode(vis::SlamCutawayMode::On);
                     else
                         self.setCutawayMode(vis::SlamCutawayMode::Auto); }, nanobind::arg("mode"))
            .def("cutaway_mode", [](const vis::SlamScenePublisher& self) {
                     switch (self.cutawayMode()) {
                     case vis::SlamCutawayMode::Off: return std::string("off");
                     case vis::SlamCutawayMode::On: return std::string("on");
                     default: return std::string("auto");
                     } })
            .def("ceiling_cutaway_active", &vis::SlamScenePublisher::ceilingCutawayActive)
            .def("set_camera_color_mode", [](vis::SlamScenePublisher& self, const std::string& mode) {
                     if (mode == "clip")
                         self.setCameraColorMode(vis::SlamCameraColorMode::ByClip);
                     else if (mode == "group")
                         self.setCameraColorMode(vis::SlamCameraColorMode::ByGroup);
                     else
                         self.setCameraColorMode(vis::SlamCameraColorMode::Default); }, nanobind::arg("mode"))
            .def("camera_color_mode", [](const vis::SlamScenePublisher& self) {
                     switch (self.cameraColorMode()) {
                     case vis::SlamCameraColorMode::ByClip: return std::string("clip");
                     case vis::SlamCameraColorMode::ByGroup: return std::string("group");
                     default: return std::string("default");
                     } })
            .def("set_timeline_hover_time", &vis::SlamScenePublisher::setTimelineHoverTime, nanobind::arg("timestamp") = std::nullopt)
            .def("set_hovered_loop_arc", &vis::SlamScenePublisher::setHoveredLoopArc, nanobind::arg("arc") = std::nullopt)
            .def("set_hovered_legend_bucket", &vis::SlamScenePublisher::setHoveredLegendBucket, nanobind::arg("bucket") = std::nullopt)
            .def("visual_options", [](const vis::SlamScenePublisher& self) {
                     const auto o = self.visualOptions();
                     nanobind::dict d;
                     d["scan_wavefront"] = o.scan_wavefront;
                     d["show_overlays"] = o.show_overlays;
                     d["show_trajectory_ribbon"] = o.show_trajectory_ribbon;
                     d["show_camera_frustum"] = o.show_camera_frustum;
                     d["show_scan_beam"] = o.show_scan_beam;
                     d["show_active_landmarks"] = o.show_active_landmarks;
                     d["show_sighting_rays"] = o.show_sighting_rays;
                     d["show_loop_rings"] = o.show_loop_rings;
                     d["sparse_gap_fill"] = o.sparse_gap_fill;
                     return d; })
            .def("set_visual_options", [](vis::SlamScenePublisher& self, const nanobind::dict& values) {
                     auto o = self.visualOptions();
                     auto read_bool = [&](const char* key, bool& dst) {
                         if (values.contains(key))
                             dst = nanobind::cast<bool>(values[key]);
                     };
                     read_bool("scan_wavefront", o.scan_wavefront);
                     read_bool("show_overlays", o.show_overlays);
                     read_bool("show_trajectory_ribbon", o.show_trajectory_ribbon);
                     read_bool("show_camera_frustum", o.show_camera_frustum);
                     read_bool("show_scan_beam", o.show_scan_beam);
                     read_bool("show_active_landmarks", o.show_active_landmarks);
                     read_bool("show_sighting_rays", o.show_sighting_rays);
                     read_bool("show_loop_rings", o.show_loop_rings);
                     read_bool("sparse_gap_fill", o.sparse_gap_fill);
                     self.setVisualOptions(o); }, nanobind::arg("options"))
            .def("release_gpu_resources", &vis::SlamScenePublisher::releaseGpuResources, "Release resident GPU/host caches held by the SLAM scene publisher")
            .def_prop_ro("name", &vis::SlamScenePublisher::name);
    }

} // namespace lfs::python
