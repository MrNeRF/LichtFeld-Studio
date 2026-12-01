/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_slam_scene.hpp"
#include "py_tensor.hpp"
#include "visualizer/scene/slam_scene_publisher.hpp"

#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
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
            .def("viewport_state",
                 [](const vis::SlamScenePublisher& self) {
                     nanobind::dict result;
                     const auto state = self.viewportState();
                     if (!state)
                         return result;
                     result["center"] = state->center;
                     result["forward"] = state->forward;
                     result["up"] = state->up;
                     result["camera_span"] = state->camera_span;
                     if (state->has_path_bounds) {
                         result["map_center"] = state->map_center;
                         result["map_min"] = state->map_min;
                         result["map_max"] = state->map_max;
                     }
                     if (state->fit_fov)
                         result["fit_fov"] = *state->fit_fov;
                     result["root_uuid"] = state->root_uuid;
                     return result;
                 })
            .def("presentation_receipts",
                 [](const vis::SlamScenePublisher& self) {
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
                     return result;
                 })
            .def("render_cache_stats",
                 [](const vis::SlamScenePublisher& self) {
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
                     return result;
                 })
            .def("set_lidar_color", &vis::SlamScenePublisher::setLidarColor, nanobind::arg("enabled"))
            .def("lidar_color", &vis::SlamScenePublisher::lidarColor)
            .def_prop_ro("name", &vis::SlamScenePublisher::name);
    }

} // namespace lfs::python
