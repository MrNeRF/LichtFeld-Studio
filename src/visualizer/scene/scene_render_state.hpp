/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/mesh_data.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "rendering/rendering.hpp"
#include <glm/glm.hpp>
#include <memory>
#include <string>
#include <vector>

namespace lfs::vis {

    // Snapshot of scene state for rendering.
    // metadata_only skips combined-model concatenation and per-gaussian
    // transform/selection aggregates. Overlay and comparison paths use it so a
    // split view cannot hide a second full-scene GPU copy behind GUI work.
    struct SceneRenderStateOptions {
        bool metadata_only = false;
        // Captures wait for an in-flight combined-model rebuild instead of drawing the previous scene.
        bool current_geometry = false;
    };

    struct SceneRenderState {
        const lfs::core::SplatData* combined_model = nullptr;
        // UI/selection queries can replace the aggregate before this snapshot is drawn.
        // Keep its buffers alive alongside their matching transform/selection metadata.
        std::shared_ptr<const lfs::core::SplatData> owned_combined_model;
        const lfs::core::PointCloud* point_cloud = nullptr;             // For pre-training point cloud rendering
        std::shared_ptr<const lfs::core::PointCloud> owned_point_cloud; // Keeps merged point clouds alive
        glm::mat4 point_cloud_transform{1.0f};
        std::vector<core::Scene::VisibleMesh> meshes; // Visible mesh nodes with transforms
        std::vector<glm::mat4> model_transforms;
        // Maps visualizer world ray directions into the learned skybox's training data space.
        glm::mat3 skybox_world_to_data{1.0f, 0.0f, 0.0f,
                                       0.0f, -1.0f, 0.0f,
                                       0.0f, 0.0f, -1.0f};
        std::vector<int> node_active_sh_degrees;
        std::vector<glm::mat4> camera_scene_transforms;
        std::shared_ptr<lfs::core::Tensor> transform_indices; // Per-Gaussian index into model_transforms
        std::shared_ptr<lfs::core::Tensor> selection_mask;    // Per-Gaussian selection group ID
        std::vector<bool> selected_node_mask;                 // Per-node: true = selected, false = desaturate
        std::vector<bool> node_visibility_mask;               // Per-node: true = visible, false = culled (for consolidated models)
        std::string selected_node_name;
        std::vector<core::Scene::RenderableCropBox> cropboxes;
        std::vector<core::Scene::RenderableEllipsoid> ellipsoids;
        std::vector<core::Scene::RenderableCropPolygon> crop_polygons;
        int selected_cropbox_index = -1;
        bool has_selection = false;
        size_t visible_splat_count = 0;
        std::optional<lfs::rendering::GaussianRevealState> reveal;
        std::optional<lfs::rendering::GaussianCustomEffectState> custom_effect;
    };

} // namespace lfs::vis
