/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/error.hpp"
#include "core/events.hpp"
#include "core/mesh_data.hpp"
#include "core/scene.hpp"
#include "py_mesh.hpp"
#include "py_prop.hpp"
#include "py_splat_data.hpp"
#include "py_tensor.hpp"
#include "visualizer/core/editor_context.hpp"
#include "visualizer/scene/external_preview.hpp"
#include "visualizer/scene/point_cloud_updates.hpp"
#include <cstdint>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <optional>
#include <stdexcept>

namespace nb = nanobind;

namespace lfs::python {

    // Shared viewer-thread dispatch for the two Python scene-clear entry points.
    lfs::Result<void> clear_application_scene();

    struct PySelectionGroup {
        uint8_t id;
        std::string name;
        std::tuple<float, float, float> color;
        size_t count;
        bool locked;
    };

    class PyCropBox {
    public:
        explicit PyCropBox(core::CropBoxData* data) : data_(data),
                                                      prop_(data, "crop_box") {
            assert(data_ != nullptr);
        }

        [[nodiscard]] const std::string& property_group() const { return prop_.group_id(); }
        [[nodiscard]] nb::object get(const std::string& name) const { return prop_.getattr(name); }
        void set(const std::string& name, nb::object value) { prop_.setattr(name, value); }
        [[nodiscard]] nb::dict prop_info(const std::string& name) const {
            return prop_.prop_info(name);
        }
        [[nodiscard]] nb::object prop_getattr(const std::string& name) const {
            return prop_.getattr(name);
        }
        void prop_setattr(const std::string& name, nb::object value) { set(name, value); }
        [[nodiscard]] bool has_prop(const std::string& name) const {
            return core::prop::PropertyRegistry::instance().get_property(prop_.group_id(), name).has_value();
        }
        [[nodiscard]] nb::list python_dir() const {
            nb::list result;
            result.append("role");
            result.append("prop_info");
            result.append("get");
            result.append("set");
            const nb::list props = prop_.dir();
            for (size_t i = 0; i < nb::len(props); ++i) {
                result.append(props[i]);
            }
            return result;
        }
        [[nodiscard]] core::CropBoxData* data() { return data_; }
        [[nodiscard]] const core::CropBoxData* data() const { return data_; }

    private:
        core::CropBoxData* data_;
        PyProp<core::CropBoxData> prop_;
    };

    class PyEllipsoid {
    public:
        explicit PyEllipsoid(core::EllipsoidData* data) : data_(data),
                                                          prop_(data, "ellipsoid") {
            assert(data_ != nullptr);
        }

        [[nodiscard]] const std::string& property_group() const { return prop_.group_id(); }
        [[nodiscard]] nb::object get(const std::string& name) const { return prop_.getattr(name); }
        void set(const std::string& name, nb::object value) { prop_.setattr(name, value); }
        [[nodiscard]] nb::dict prop_info(const std::string& name) const {
            return prop_.prop_info(name);
        }
        [[nodiscard]] nb::object prop_getattr(const std::string& name) const {
            return prop_.getattr(name);
        }
        void prop_setattr(const std::string& name, nb::object value) { set(name, value); }
        [[nodiscard]] bool has_prop(const std::string& name) const {
            return core::prop::PropertyRegistry::instance().get_property(prop_.group_id(), name).has_value();
        }
        [[nodiscard]] nb::list python_dir() const {
            nb::list result;
            result.append("role");
            result.append("prop_info");
            result.append("get");
            result.append("set");
            const nb::list props = prop_.dir();
            for (size_t i = 0; i < nb::len(props); ++i) {
                result.append(props[i]);
            }
            return result;
        }
        [[nodiscard]] core::EllipsoidData* data() { return data_; }
        [[nodiscard]] const core::EllipsoidData* data() const { return data_; }

    private:
        core::EllipsoidData* data_;
        PyProp<core::EllipsoidData> prop_;
    };

    class PyCropPolygon {
    public:
        explicit PyCropPolygon(core::CropPolygonData* data) : data_(data),
                                                              prop_(data, "crop_polygon") {
            assert(data_ != nullptr);
        }

        [[nodiscard]] const std::string& property_group() const { return prop_.group_id(); }
        [[nodiscard]] nb::object get(const std::string& name) const { return prop_.getattr(name); }
        void set(const std::string& name, nb::object value) { prop_.setattr(name, value); }
        [[nodiscard]] nb::dict prop_info(const std::string& name) const {
            return prop_.prop_info(name);
        }
        [[nodiscard]] nb::object prop_getattr(const std::string& name) const {
            return prop_.getattr(name);
        }
        void prop_setattr(const std::string& name, nb::object value) { set(name, value); }
        [[nodiscard]] bool has_prop(const std::string& name) const {
            return core::prop::PropertyRegistry::instance().get_property(prop_.group_id(), name).has_value();
        }
        // Read-only here; the crop tool's vertex handles edit the outline.
        [[nodiscard]] std::vector<std::tuple<float, float>> vertices() const {
            std::vector<std::tuple<float, float>> result;
            result.reserve(data_->vertices.size());
            for (const auto& vertex : data_->vertices) {
                result.emplace_back(vertex.x, vertex.y);
            }
            return result;
        }
        [[nodiscard]] nb::list python_dir() const {
            nb::list result;
            result.append("role");
            result.append("prop_info");
            result.append("get");
            result.append("set");
            result.append("vertices");
            const nb::list props = prop_.dir();
            for (size_t i = 0; i < nb::len(props); ++i) {
                result.append(props[i]);
            }
            return result;
        }
        [[nodiscard]] core::CropPolygonData* data() { return data_; }
        [[nodiscard]] const core::CropPolygonData* data() const { return data_; }

    private:
        core::CropPolygonData* data_;
        PyProp<core::CropPolygonData> prop_;
    };

    class PyPointCloud {
    public:
        explicit PyPointCloud(std::shared_ptr<core::PointCloud> owner)
            : owner_(std::move(owner)) {
            assert(owner_ != nullptr);
        }

        PyPointCloud(core::SceneNode* node, core::Scene* scene);

        PyTensor means() const;
        PyTensor colors() const;
        std::optional<PyTensor> normals() const;
        std::optional<PyTensor> sh0() const;
        std::optional<PyTensor> shN() const;
        std::optional<PyTensor> opacity() const;
        std::optional<PyTensor> scaling() const;
        std::optional<PyTensor> rotation() const;
        int64_t size() const;
        bool is_gaussian() const;
        std::vector<std::string> attribute_names() const;
        void normalize_colors();

        // Filter points by boolean mask - keeps points where mask is True
        int64_t filter(const PyTensor& keep_mask);

        // Filter points by index tensor - keeps points at specified indices
        int64_t filter_indices(const PyTensor& indices);

        // Replace point cloud data (for live updates)
        void set_data(const PyTensor& points, const PyTensor& colors);
        std::shared_ptr<vis::PointCloudUpdateTicket> set_data_async(
            nb::object points, nb::object colors,
            std::optional<std::tuple<float, float, float>> centroid, const std::string& queue_policy);
        void set_colors(const PyTensor& colors);
        void set_means(const PyTensor& points);

        std::shared_ptr<core::PointCloud> retain_data() const;

    private:
        core::SceneNode& resolve_node() const;

        std::shared_ptr<core::PointCloud> owner_;
        core::Uuid node_uuid_;
        vis::PointCloudUpdateTarget update_target_;
        core::Scene* scene_ = nullptr;
    };

    class PyMeshInfo {
    public:
        explicit PyMeshInfo(std::shared_ptr<core::MeshData> mesh) : mesh_(std::move(mesh)) {
            assert(mesh_);
        }

        int64_t vertex_count() const { return mesh_->vertex_count(); }
        int64_t face_count() const { return mesh_->face_count(); }
        bool has_normals() const { return mesh_->has_normals(); }
        bool has_tangents() const { return mesh_->has_tangents(); }
        bool has_texcoords() const { return mesh_->has_texcoords(); }
        bool has_colors() const { return mesh_->has_colors(); }
        size_t material_count() const { return mesh_->materials.size(); }
        size_t submesh_count() const { return mesh_->submeshes.size(); }
        size_t texture_count() const { return mesh_->texture_images.size(); }
        PyMeshData mesh_data() const { return PyMeshData(mesh_); }

    private:
        std::shared_ptr<core::MeshData> mesh_;
    };

    struct PyKeyframeData {
        size_t keyframe_index;
        float time;
        std::tuple<float, float, float> position;
        std::tuple<float, float, float, float> rotation;
        float focal_length_mm;
        int easing;
    };

    class PySceneNode {
    public:
        PySceneNode(core::SceneNode* node, core::Scene* scene)
            : scene_(scene),
              property_group_("scene_node") {
            assert(node != nullptr);
            assert(scene_ != nullptr);
            node_uuid_ = node->uuid;
        }

        int32_t id() const { return node().id; }
        std::string uuid() const {
            (void)node();
            return node_uuid_.to_string();
        }
        int32_t parent_id() const { return node().parent_id; }
        [[nodiscard]] std::optional<std::string> crop_role() const {
            const auto& live = node();
            const auto role = live.cropRole();
            const auto* owner = scene_->getNodeById(live.parent_id);
            // Only the dataset point cloud's volumes and the training ROI have a pre-training role.
            if (!role || !owner || (!vis::isPreTrainingPointCloud(*scene_, *owner) && !vis::isTrainingRoi(*scene_, live)))
                return std::nullopt;
            return *role == core::CropRole::Secondary ? "crop" : "roi";
        }
        std::vector<int32_t> children() const { return node().children; }
        core::NodeType type() const { return node().type; }
        bool read_only() const { return node().isExternalPreview(); }

        // Transform (special matrix conversion)
        void set_local_transform(nb::ndarray<float, nb::device::cpu, nb::shape<4, 4>> transform);
        nb::tuple local_transform() const;
        nb::tuple world_transform() const;

        // Metadata (read-only)
        size_t gaussian_count() const { return node().gaussian_count.load(std::memory_order_acquire); }
        std::tuple<float, float, float> centroid() const {
            const auto& live = node();
            return {live.centroid.x, live.centroid.y, live.centroid.z};
        }

        // Data accessors
        std::optional<PySplatData> splat_data();
        std::optional<PyPointCloud> point_cloud();
        std::optional<PyMeshInfo> mesh();
        std::optional<PyCropBox> cropbox();
        std::optional<PyEllipsoid> ellipsoid();
        std::optional<PyCropPolygon> crop_polygon();
        std::optional<PyKeyframeData> keyframe_data();

        // Camera node specific
        int camera_uid() const { return node().camera_uid; }
        std::string image_path() const { return node().image_path; }
        std::string mask_path() const { return node().mask_path; }
        std::string depth_path() const { return node().depth_path; }
        bool has_camera() const { return node().camera != nullptr; }
        bool has_mask() const {
            const auto& live = node();
            if (!live.camera)
                return false;
            return live.camera->has_mask();
        }
        bool has_depth() const {
            const auto& live = node();
            if (!live.camera)
                return false;
            return live.camera->has_depth();
        }
        bool has_distortion() const {
            const auto& live = node();
            if (!live.camera)
                return false;
            return live.camera->has_distortion();
        }
        std::optional<PyTensor> load_mask(int resize_factor = 1, int max_width = 0,
                                          bool invert = false, float threshold = 0.5f) {
            const auto& live = node();
            if (!live.camera || !live.camera->has_mask())
                return std::nullopt;
            return PyTensor(live.camera->load_and_get_mask(resize_factor, max_width, invert, threshold), true);
        }
        std::optional<PyTensor> load_depth(int resize_factor = 1, int max_width = 0) {
            const auto& live = node();
            if (!live.camera || !live.camera->has_depth())
                return std::nullopt;
            return PyTensor(live.camera->load_and_get_depth(resize_factor, max_width), true);
        }
        std::optional<PyTensor> camera_R() const {
            const auto& live = node();
            if (!live.camera)
                return std::nullopt;
            return live.isExternalPreview() ? PyTensor(live.camera->R().clone()) : PyTensor(live.camera->R(), false);
        }
        std::optional<PyTensor> camera_T() const {
            const auto& live = node();
            if (!live.camera)
                return std::nullopt;
            return live.isExternalPreview() ? PyTensor(live.camera->T().clone()) : PyTensor(live.camera->T(), false);
        }
        std::optional<float> camera_focal_x() const {
            const auto& live = node();
            if (!live.camera)
                return std::nullopt;
            return live.camera->focal_x();
        }
        std::optional<float> camera_focal_y() const {
            const auto& live = node();
            if (!live.camera)
                return std::nullopt;
            return live.camera->focal_y();
        }
        std::optional<float> camera_center_x() const {
            const auto& live = node();
            if (!live.camera)
                return std::nullopt;
            return live.camera->center_x();
        }
        std::optional<float> camera_center_y() const {
            const auto& live = node();
            if (!live.camera)
                return std::nullopt;
            return live.camera->center_y();
        }
        std::optional<int> camera_width() const {
            const auto& live = node();
            if (!live.camera)
                return std::nullopt;
            return live.camera->camera_width();
        }
        std::optional<int> camera_height() const {
            const auto& live = node();
            if (!live.camera)
                return std::nullopt;
            return live.camera->camera_height();
        }

        // Property group interface for generic prop()
        const std::string& property_group() const {
            (void)node();
            return property_group_;
        }
        nb::object get(const std::string& name) const {
            return property().getattr(name);
        }
        void set(const std::string& name, nb::object value) {
            if (node().isExternalPreview() && name != "visible")
                throw std::runtime_error("External preview is read-only");
            if (name == "local_transform" && scene_->isNodeEffectivelyLocked(node().id))
                return;
            property().setattr(name, value);
        }

        // Property introspection
        nb::dict prop_info(const std::string& name) const {
            return property().prop_info(name);
        }

        // Descriptor protocol support
        nb::object prop_getattr(const std::string& name) const {
            return property().getattr(name);
        }
        void prop_setattr(const std::string& name, nb::object value) { set(name, value); }

        bool has_prop(const std::string& name) const {
            (void)node();
            return core::prop::PropertyRegistry::instance().get_property(
                                                               property_group_, name)
                .has_value();
        }

        nb::list python_dir() const {
            (void)node();
            nb::list result;
            for (const char* attr : {"id", "uuid", "parent_id", "children", "type", "crop_role",
                                     "local_transform", "world_transform", "set_local_transform",
                                     "gaussian_count", "centroid", "read_only",
                                     "splat_data", "point_cloud", "mesh", "cropbox", "ellipsoid", "crop_polygon",
                                     "keyframe_data",
                                     "camera_uid", "image_path", "mask_path", "depth_path", "has_camera",
                                     "has_mask", "has_depth", "load_mask", "load_depth",
                                     "camera_R", "camera_T", "camera_focal_x", "camera_focal_y",
                                     "camera_center_x", "camera_center_y", "camera_width", "camera_height",
                                     "prop_info"}) {
                result.append(attr);
            }
            nb::list props = property().dir();
            for (size_t i = 0; i < nb::len(props); ++i) {
                result.append(props[i]);
            }
            return result;
        }

    private:
        core::SceneNode& node() const {
            if (scene_ == nullptr) {
                throw std::runtime_error("SceneNode has been deleted");
            }
            if (auto* const live = scene_->getNodeByUuid(node_uuid_)) {
                return *live;
            }
            throw std::runtime_error("SceneNode has been deleted");
        }

        PyProp<core::SceneNode> property() const {
            return PyProp<core::SceneNode>(&node(), property_group_);
        }

        core::Uuid node_uuid_;
        vis::PointCloudUpdateTarget update_target_;
        core::Scene* scene_;
        std::string property_group_;
    };

    // Node collection for scene.nodes property
    class PyNodeCollection {
    public:
        explicit PyNodeCollection(core::Scene* scene) : scene_(scene) {
            assert(scene_ != nullptr);
        }

        size_t size() const { return scene_->getNodeCount(); }

        PySceneNode getitem(int64_t index) const {
            auto nodes = scene_->getNodes();
            if (index < 0) {
                index += static_cast<int64_t>(nodes.size());
            }
            if (index < 0 || static_cast<size_t>(index) >= nodes.size()) {
                throw nb::index_error("Node index out of range");
            }
            return PySceneNode(const_cast<core::SceneNode*>(nodes[static_cast<size_t>(index)]),
                               scene_);
        }

        std::vector<PySceneNode> items() const {
            std::vector<PySceneNode> result;
            for (const auto* node : scene_->getNodes()) {
                result.emplace_back(const_cast<core::SceneNode*>(node), scene_);
            }
            return result;
        }

        class Iterator {
        public:
            Iterator(core::Scene* scene)
                : scene_(scene),
                  index_(0),
                  nodes_(scene->getNodes()) {}

            PySceneNode next() {
                if (index_ >= nodes_.size()) {
                    throw nb::stop_iteration();
                }
                return PySceneNode(const_cast<core::SceneNode*>(nodes_[index_++]), scene_);
            }

        private:
            core::Scene* scene_;
            size_t index_;
            std::vector<const core::SceneNode*> nodes_;
        };

        Iterator iter() const { return Iterator(scene_); }

    private:
        core::Scene* scene_;
    };

    // Main scene wrapper
    class PySceneSplatSnapshot {
    public:
        explicit PySceneSplatSnapshot(core::Scene::SplatSnapshot snapshot) : snapshot_(std::move(snapshot)) {}
        [[nodiscard]] const core::Scene::SplatSnapshot& snapshot() const { return snapshot_; }

    private:
        core::Scene::SplatSnapshot snapshot_;
    };

    class PyScene {
    public:
        explicit PyScene(core::Scene* scene);

        // Thread-safe validity checking
        bool is_valid() const;
        uint64_t generation() const;
        uint64_t render_generation() const;
        uint64_t camera_list_generation() const;
        uint64_t camera_training_generation() const;

        // Node CRUD
        int32_t add_group(const std::string& name, int32_t parent = core::NULL_NODE);
        std::string create_external_preview(const std::string& name, const std::string& model_name);
        bool upload_external_preview(std::shared_ptr<vis::ExternalPreviewUpdate> update);
        void cancel_external_preview_upload();
        bool apply_external_preview(const std::string& uuid, std::shared_ptr<vis::ExternalPreviewUpdate> update,
                                    const std::string& cameras_label);
        void remove_external_preview(const std::string& uuid);
        int32_t add_splat(const std::string& name,
                          const PyTensor& means,
                          const PyTensor& sh0,
                          const PyTensor& shN,
                          const PyTensor& scaling,
                          const PyTensor& rotation,
                          const PyTensor& opacity,
                          int sh_degree,
                          float scene_scale,
                          int32_t parent = core::NULL_NODE,
                          bool transient = false);
        int32_t add_point_cloud(const std::string& name,
                                const PyTensor& points,
                                const PyTensor& colors,
                                int32_t parent = core::NULL_NODE,
                                bool transient = false);
        int32_t add_mesh(const std::string& name,
                         const PyTensor& vertices,
                         const PyTensor& indices,
                         std::optional<PyTensor> colors = std::nullopt,
                         std::optional<PyTensor> normals = std::nullopt,
                         int32_t parent = core::NULL_NODE,
                         std::optional<PyTensor> texcoords = std::nullopt,
                         std::optional<PyTensor> tangents = std::nullopt,
                         std::optional<core::Material> material = std::nullopt,
                         std::optional<PyTensor> albedo_tex = std::nullopt,
                         std::optional<PyTensor> normal_tex = std::nullopt,
                         std::optional<PyTensor> metallic_roughness_tex = std::nullopt);
        int32_t add_mesh_data(const std::string& name,
                              const PyMeshData& mesh_data,
                              int32_t parent = core::NULL_NODE);
        int32_t add_camera_group(const std::string& name, int32_t parent, size_t camera_count);
        int32_t add_camera(const std::string& name,
                           int32_t parent,
                           const PyTensor& R,
                           const PyTensor& T,
                           float focal_x,
                           float focal_y,
                           int width,
                           int height,
                           const std::string& image_path = "",
                           int uid = -1,
                           std::optional<PyTensor> mask = std::nullopt);
        void remove_node(const std::string& name, bool keep_children = false);
        bool rename_node(const std::string& old_name, const std::string& new_name);
        void clear();

        // Hierarchy
        bool reparent(int32_t node_id, int32_t new_parent_id);
        std::vector<int32_t> root_nodes() const { return scene_->getRootNodes(); }

        // Queries
        std::optional<PySceneNode> get_node_by_id(int32_t id);
        std::optional<PySceneNode> get_node_by_uuid(const std::string& uuid);
        std::optional<PySceneNode> get_node(const std::string& name);
        std::vector<PySceneNode> get_nodes();
        std::vector<PySceneNode> get_visible_nodes();
        std::vector<PySceneSplatSnapshot> snapshot_visible_splats();
        bool is_node_effectively_visible(int32_t id) const {
            return scene_->isNodeEffectivelyVisible(id);
        }

        // Transforms
        nb::tuple get_world_transform(int32_t node_id) const;
        void set_node_transform(const std::string& name,
                                nb::ndarray<float, nb::device::cpu, nb::shape<4, 4>> transform);
        void set_node_transform_tensor(const std::string& name, const PyTensor& transform);

        // Combined model
        std::optional<PySplatData> combined_model();
        void apply_crop_filter(PyTensor& mask);
        std::optional<PySplatData> training_model();
        void set_training_model_node(const std::string& name);
        std::string training_model_node_name() const {
            return scene_->getTrainingModelNodeName();
        }
        bool set_node_transient(const std::string& name, bool transient);

        // Bounds
        std::optional<std::tuple<std::tuple<float, float, float>, std::tuple<float, float, float>>>
        get_node_bounds(int32_t id) const;
        std::tuple<float, float, float> get_node_bounds_center(int32_t id) const;

        // CropBox operations
        int32_t get_cropbox_for_splat(int32_t splat_id) const {
            return scene_->getCropBoxForSplat(splat_id);
        }
        int32_t get_or_create_cropbox_for_splat(int32_t splat_id);
        std::optional<PyCropBox> get_cropbox_data(int32_t cropbox_id);
        void set_cropbox_data(int32_t cropbox_id, const PyCropBox& data);

        // Selection (auto-invalidate + redraw for UI update)
        std::optional<PyTensor> selection_mask() const;
        std::optional<PyTensor> visible_selection_mask() const;
        void set_selection(const std::vector<size_t>& indices);
        void set_selection_mask(const PyTensor& mask);
        void preview_selection_mask(const PyTensor& mask);
        void commit_selection_preview();
        void cancel_selection_preview();
        void clear_selection();
        bool has_selection() const { return scene_->hasSelection(); }

        // Selection groups
        uint8_t add_selection_group(const std::string& name, std::tuple<float, float, float> color);
        void remove_selection_group(uint8_t id);
        void rename_selection_group(uint8_t id, const std::string& name);
        void set_selection_group_color(uint8_t id, std::tuple<float, float, float> color);
        void set_selection_group_locked(uint8_t id, bool locked);
        bool is_selection_group_locked(uint8_t id) const {
            return scene_->isSelectionGroupLocked(id);
        }
        void set_active_selection_group(uint8_t id);
        uint8_t active_selection_group() const {
            return scene_->getActiveSelectionGroup();
        }
        std::vector<PySelectionGroup> selection_groups() const;
        void update_selection_group_counts() { scene_->updateSelectionGroupCounts(); }
        void clear_selection_group(uint8_t id);
        void reset_selection_state();

        // Camera training control
        void set_camera_training_enabled(const std::string& name, bool enabled);
        void set_camera_training_flags(const std::vector<std::pair<std::string, bool>>& flags);
        size_t active_camera_count() const { return scene_->getActiveCameraCount(); }
        size_t active_training_view_count(bool undistort) const {
            return scene_->getActiveTrainingViewCount(undistort);
        }
        std::vector<PySceneNode> get_active_cameras();
        bool has_active_distorted_cameras() const;
        bool can_undistort_active_cameras() const;
        bool can_use_gut_active_cameras() const;
        bool has_active_native_non_pinhole_cameras() const;

        // Training data
        bool has_training_data() const { return scene_->hasTrainingData(); }
        bool is_point_cloud_modified() const { return scene_->isPointCloudModified(); }
        void set_point_cloud_modified(bool modified) { scene_->setPointCloudModified(modified); }
        std::optional<PyTensor> scene_center() const;

        // Counts
        size_t node_count() const { return scene_->getNodeCount(); }
        size_t total_gaussian_count() const { return scene_->getTotalGaussianCount(); }
        bool has_nodes() const { return scene_->hasNodes(); }

        // Operations
        size_t apply_deleted() { return scene_->applyDeleted(); }
        size_t refresh_sidecars();
        void invalidate_cache() { scene_->invalidateCache(); }
        void notify_changed() { scene_->notifyMutation(core::Scene::MutationType::MODEL_CHANGED); }
        std::string duplicate_node(const std::string& name);
        std::string merge_group(const std::string& group_name);

        // Collection property for scene.nodes
        PyNodeCollection nodes() { return PyNodeCollection(scene_); }

        // Access underlying scene (for internal use)
        core::Scene* scene() { return scene_; }
        const core::Scene* scene() const { return scene_; }

    private:
        core::Scene* scene_;
        uint64_t generation_;
    };

    // Register scene classes with nanobind module
    void register_scene(nb::module_& m);

} // namespace lfs::python
