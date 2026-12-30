/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/animatable_property.hpp"
#include "core/camera.hpp"
#include "core/crop_polygon.hpp"
#include "core/export.hpp"
#include "core/mesh_data.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/uuid.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lfs::core {

    enum class ExportFormat;
    using NodeId = int32_t;
    constexpr NodeId NULL_NODE = -1;

    // Identifies a camera across a dataset reload: its image, calibration and capture
    // time, and which repeat of those it is in load order.
    struct CameraReloadIdentity {
        std::filesystem::path image_path;
        std::string image_name;
        std::optional<double> capture_seconds;
        int camera_id = 0;
        size_t occurrence = 0;

        auto operator<=>(const CameraReloadIdentity&) const = default;
    };

    // Identifies cameras taken in order, numbering the repeats of each.
    class CameraReloadIdentities {
    public:
        static bool less(const Camera& lhs, const Camera& rhs) {
            if (lhs.image_name() != rhs.image_name())
                return lhs.image_name() < rhs.image_name();
            return lhs.uid() < rhs.uid();
        }

        [[nodiscard]] CameraReloadIdentity next(const Camera& camera, const std::filesystem::path& image_path) {
            CameraReloadIdentity identity{
                .image_path = image_path.lexically_normal(),
                .image_name = camera.image_name(),
                .capture_seconds = camera.capture_seconds(),
                .camera_id = camera.camera_id(),
            };
            identity.occurrence = repeats_[identity]++;
            return identity;
        }

    private:
        std::map<CameraReloadIdentity, size_t> repeats_;
    };

    // Train/eval membership by camera reload identity.
    using CameraSplitByIdentity = std::map<CameraReloadIdentity, CameraSplit>;

    [[nodiscard]] LFS_CORE_API std::string makeUniqueNodeName(
        const std::unordered_set<std::string>& existing_names,
        std::string_view base_name);

    class LFS_CORE_API SelectionTopologyError final : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

    enum class NodeType : uint8_t {
        SPLAT,          // Contains gaussian splat data
        POINTCLOUD,     // Contains point cloud (pre-training, can be cropped)
        GROUP,          // Empty transform node for organization
        CROPBOX,        // Crop box visualization (child of SPLAT, POINTCLOUD, or DATASET)
        ELLIPSOID,      // Ellipsoid selection (child of SPLAT, POINTCLOUD, or DATASET)
        DATASET,        // Root node for training dataset (contains cameras + model)
        CAMERA_GROUP,   // Container for camera nodes (e.g., "Training", "Validation")
        CAMERA,         // Individual camera from dataset (may have mask_path)
        IMAGE_GROUP,    // Container for image nodes
        IMAGE,          // Individual image file reference (not loaded, just path)
        MESH,           // Triangle mesh (imported via Assimp, processed via OpenMesh)
        KEYFRAME_GROUP, // Container for keyframe nodes (camera animation)
        KEYFRAME,       // Individual camera animation keyframe
        PLY_SEQUENCE,   // Container for ordered PLY sequence frames
        CROP_POLYGON,   // Extruded polygon crop volume (child of SPLAT or POINTCLOUD)
        COLLISION
    };

    [[nodiscard]] inline bool isSceneNodeParentCompatible(const NodeType parent,
                                                          const NodeType child) {
        // Crop polygons attach to splats and point clouds only, like the other crop volumes.
        if (child == NodeType::CROP_POLYGON)
            return parent == NodeType::SPLAT || parent == NodeType::POINTCLOUD;
        if (child == NodeType::COLLISION && parent == NodeType::SPLAT)
            return true;
        const bool group_like = parent == NodeType::GROUP ||
                                parent == NodeType::DATASET ||
                                parent == NodeType::CAMERA_GROUP ||
                                parent == NodeType::IMAGE_GROUP ||
                                parent == NodeType::KEYFRAME_GROUP ||
                                parent == NodeType::PLY_SEQUENCE;
        if (group_like)
            return true;
        return (parent == NodeType::SPLAT || parent == NodeType::POINTCLOUD) &&
               (child == NodeType::CROPBOX || child == NodeType::ELLIPSOID);
    }

    enum class SelectionDomain : uint8_t {
        Splat = 1,
        PointCloud = 2,
    };

    enum class CropRole : uint8_t { Primary,
                                    Secondary };

    struct CropBoxData {
        glm::vec3 min{-1.0f, -1.0f, -1.0f};
        glm::vec3 max{1.0f, 1.0f, 1.0f};
        bool inverse = false; // Invert crop (keep outside instead of inside)
        bool enabled = false; // Whether to use for filtering gaussians
        glm::vec3 color{1.0f, 1.0f, 0.0f};
        float line_width = 2.0f;
        float flash_intensity = 0.0f;
        CropRole role = CropRole::Primary;
    };

    struct EllipsoidData {
        glm::vec3 radii{1.0f, 1.0f, 1.0f};
        bool inverse = false;
        bool enabled = false;
        glm::vec3 color{1.0f, 1.0f, 0.0f};
        float line_width = 2.0f;
        float flash_intensity = 0.0f;
        CropRole role = CropRole::Primary;
    };

    inline constexpr std::size_t kMaxCropPolygonVertices = crop_polygon::kMaxVertices;

    // Outline in the node's local XY plane, extruded over local z in
    // [-half_depth, half_depth]. Writers keep the outline's AABB centred on
    // the origin, so the prism's local box is centred at 0 like the ellipsoid.
    struct CropPolygonData {
        std::vector<glm::vec2> vertices;
        float half_depth = 1.0f;
        bool inverse = false;
        bool enabled = true;
        glm::vec3 color{1.0f, 1.0f, 0.0f};
        float line_width = 2.0f;
        float flash_intensity = 0.0f;
        CropRole role = CropRole::Primary;
    };

    struct GeoreferencePose {
        glm::dquat rotation{1.0, 0.0, 0.0, 0.0};
        glm::dvec3 translation{0.0};

        friend bool operator==(const GeoreferencePose&,
                               const GeoreferencePose&) = default;
    };

    inline constexpr float DEFAULT_KEYFRAME_FOCAL_MM = 35.0f;

    struct KeyframeData {
        size_t keyframe_index = 0;
        float time = 0.0f;
        glm::vec3 position{0.0f};
        glm::quat rotation{1, 0, 0, 0};
        float focal_length_mm = DEFAULT_KEYFRAME_FOCAL_MM;
        uint8_t easing = 0; // 0=LINEAR, 1=EASE_IN, 2=EASE_OUT, 3=EASE_IN_OUT
    };

    struct SelectionGroup {
        uint8_t id = 0; // 1-255, 0 means unselected
        std::string name;
        glm::vec3 color{1.0f, 0.0f, 0.0f};
        size_t count = 0;    // Number of selected Gaussians
        bool locked = false; // If true, painting with other groups won't overwrite
    };

    // Same group Scene creates for a new scene: id 1, "Group 1", palette red.
    [[nodiscard]] inline SelectionGroup defaultSelectionGroup() {
        SelectionGroup group;
        group.id = 1;
        group.name = "Group 1";
        group.color = {1.0f, 0.3f, 0.3f};
        return group;
    }

    class Scene;
    struct CombinedModelBuildLifetimeRegistry;

    // Project payload hydration is tracked at the chapter/node boundary. A
    // geometry node may exist in the interactive scene shell before its heavy
    // payload has been decoded.
    enum class PayloadHydrationState : std::uint8_t {
        NotApplicable,
        Unloaded,
        Hydrating,
        Loaded,
        Failed,
    };

    class LFS_CORE_API SceneNode {
    public:
        SceneNode() = default;
        explicit SceneNode(Scene* scene);

        void initObservables(Scene* scene);

        NodeId id = NULL_NODE;
        NodeId parent_id = NULL_NODE;
        std::vector<NodeId> children;
        Uuid uuid;
        NodeType type = NodeType::SPLAT;
        std::string name;

        std::unique_ptr<lfs::core::SplatData> model;
        std::shared_ptr<lfs::core::PointCloud> point_cloud;
        std::shared_ptr<lfs::core::MeshData> mesh;
        std::shared_ptr<const struct CollisionVolume> collision;
        std::unique_ptr<CropBoxData> cropbox;
        std::unique_ptr<EllipsoidData> ellipsoid;
        std::unique_ptr<CropPolygonData> crop_polygon;
        std::unique_ptr<KeyframeData> keyframe;
        std::atomic<size_t> gaussian_count{0};
        glm::vec3 centroid{0.0f};

        std::shared_ptr<lfs::core::Camera> camera;
        int camera_uid = -1;
        bool training_enabled = true;
        // In-memory payload no longer matches the source file (edited, generated,
        // pasted, ...); drives the embed-vs-reference decision on project save.
        bool payload_diverged = false;
        bool point_cloud_source = false;
        // Shown in the viewer but never saved to the project, e.g. a preview
        // that its owner fetches again when the project is opened.
        bool transient = false;
        PayloadHydrationState payload_hydration =
            PayloadHydrationState::NotApplicable;
        std::optional<GeoreferencePose> georef_pose;

        std::string image_path;
        std::string mask_path;
        std::string depth_path;

        mutable glm::mat4 world_transform{1.0f};
        mutable bool transform_dirty = true;

        lfs::core::prop::AnimatableProperty<glm::mat4> local_transform{glm::mat4{1.0f}};
        lfs::core::prop::AnimatableProperty<bool> visible{true};
        lfs::core::prop::AnimatableProperty<bool> locked{false};

        [[nodiscard]] std::optional<CropRole> cropRole() const {
            if (cropbox)
                return cropbox->role;
            if (ellipsoid)
                return ellipsoid->role;
            if (crop_polygon)
                return crop_polygon->role;
            return std::nullopt;
        }

        [[nodiscard]] const glm::mat4& transform() const { return local_transform.get(); }
        [[nodiscard]] bool isExternalPreview() const { return external_preview_; }

    private:
        friend class Scene;
        bool external_preview_ = false;
        glm::mat4 external_transform_{1.0f};
        struct ModelBoundsCache {
            const SplatData* model = nullptr;
            const void* means = nullptr;
            size_t count = 0;
            uint64_t content_generation = 0;
            uint64_t deleted_version = 0;
            glm::vec3 min{0.0f};
            glm::vec3 max{0.0f};
            bool valid = false;
            bool has_bounds = false;
        };
        struct PointCloudBoundsCache {
            const PointCloud* point_cloud = nullptr;
            const void* means = nullptr;
            size_t count = 0;
            uint64_t content_generation = 0;
            uint64_t revision = 0;
            glm::vec3 min{0.0f};
            glm::vec3 max{0.0f};
            bool valid = false;
            bool has_bounds = false;
        };
        mutable std::mutex model_bounds_mutex_;
        mutable ModelBoundsCache model_bounds_cache_;
        mutable ModelBoundsCache reveal_bounds_cache_;
        mutable PointCloudBoundsCache point_cloud_bounds_cache_;
        Scene* scene_ = nullptr;
    };

    class LFS_CORE_API Scene {
    public:
        using SelectionGroupCounts = std::array<size_t, 256>;
        using PerNodeSelectionSlices = std::unordered_map<Uuid, lfs::core::Tensor>;
        using Node = SceneNode;

        struct SelectionStateSnapshot {
            std::shared_ptr<lfs::core::Tensor> mask;
            std::vector<SelectionGroup> groups;
            uint8_t active_group_id = 0;
            uint8_t next_group_id = 1;
            bool has_selection = false;
        };

        struct SelectionStateMetadata {
            std::vector<SelectionGroup> groups;
            uint8_t active_group_id = 0;
            uint8_t next_group_id = 1;
            bool has_selection = false;
        };

        struct RestoreNodeDesc {
            Uuid uuid;
            NodeId preferred_id = NULL_NODE;
            NodeType type = NodeType::GROUP;
            std::string name;
            NodeId parent = NULL_NODE;
            size_t gaussian_count = 0;
            glm::mat4 local_transform{1.0f};
            bool visible = true;
            bool locked = false;
            bool training_enabled = true;
            bool payload_diverged = false;
            bool point_cloud_source = false;
            PayloadHydrationState payload_hydration =
                PayloadHydrationState::NotApplicable;
            std::optional<GeoreferencePose> georef_pose;

            std::unique_ptr<lfs::core::SplatData> model{};
            std::shared_ptr<lfs::core::PointCloud> point_cloud{};
            std::shared_ptr<lfs::core::MeshData> mesh{};
            std::unique_ptr<CropBoxData> cropbox{};
            std::unique_ptr<EllipsoidData> ellipsoid{};
            std::shared_ptr<lfs::core::Camera> camera{};
            std::unique_ptr<KeyframeData> keyframe{};
            std::unique_ptr<CropPolygonData> crop_polygon{};
            std::shared_ptr<const CollisionVolume> collision{};
        };

        struct RestoreSelectionState {
            std::shared_ptr<lfs::core::Tensor> splat_mask;
            std::shared_ptr<lfs::core::Tensor> point_cloud_mask;
            std::vector<SelectionGroup> groups;
            uint8_t active_group_id = 0;
            uint8_t next_group_id = 1;
            bool has_splat_selection = false;
            bool has_point_cloud_selection = false;
        };

        struct PayloadHydrationCommitReport {
            std::size_t hydrated_units = 0;
            std::size_t invalidated_units = 0;
            bool selection_installed = false;
        };

        struct CameraTrainingCounts {
            size_t enabled = 0;
            size_t total = 0;
            size_t enabled_views = 0;
            size_t total_views = 0;
        };

        struct CameraTrainingFlag {
            NodeId camera_id = NULL_NODE;
            bool enabled = false;

            friend bool operator==(const CameraTrainingFlag&, const CameraTrainingFlag&) = default;
        };

        enum class CameraTrainingMaskError : uint8_t {
            InvalidCamera,
            ExternalPreview,
            DuplicateCamera,
        };

        enum class MutationType : uint32_t {
            NODE_ADDED = 1 << 0,
            NODE_REMOVED = 1 << 1,
            NODE_RENAMED = 1 << 2,
            NODE_REPARENTED = 1 << 3,
            TRANSFORM_CHANGED = 1 << 4,
            VISIBILITY_CHANGED = 1 << 5,
            MODEL_CHANGED = 1 << 6,
            SELECTION_CHANGED = 1 << 7,
            CLEARED = 1 << 8,
            CAMERA_TRAINING_CHANGED = 1 << 9,
            CAMERA_MASK_CHANGED = 1 << 10,
            CAMERA_IMAGE_AVAILABILITY_CHANGED = 1 << 11,
        };

        void notifyMutation(MutationType type, bool transient = false);

        class LFS_CORE_API Transaction {
        public:
            explicit Transaction(Scene& scene, bool transient = false);
            ~Transaction();
            Transaction(const Transaction&) = delete;
            Transaction& operator=(const Transaction&) = delete;

        private:
            Scene& scene_;
            bool transient_;
        };

        Scene();
        ~Scene();

        Scene(const Scene&) = delete;
        Scene& operator=(const Scene&) = delete;

        Scene(Scene&&) = default;
        Scene& operator=(Scene&&) = default;

        [[nodiscard]] std::optional<std::string_view> cameraRemovalError(NodeId id) const;
        void removeNode(std::string name, bool keep_children = false);
        void removeNodeById(NodeId id, bool keep_children = false);
        // Removes several subtrees in one pass over the scene. Ids that are gone, or that removeNodeById
        // would refuse, are skipped.
        void removeNodesById(std::span<const NodeId> ids);
        [[nodiscard]] std::vector<std::pair<Uuid, std::unique_ptr<lfs::core::SplatData>>> detachSplatModelsForRemoval(
            NodeId id,
            bool keep_children = false);
        void replaceNodeModel(const std::string& name, std::unique_ptr<lfs::core::SplatData> model);
        // Swap a node's model in place, returning the previous model so the caller can
        // recycle its (e.g. Vulkan-external) backing storage. Cheap: no disk/parse/upload,
        // just a pointer swap + MODEL_CHANGED. Used by the PLY-sequence streaming player.
        [[nodiscard]] std::unique_ptr<lfs::core::SplatData> swapNodeModel(
            const std::string& name, std::unique_ptr<lfs::core::SplatData> model);
        [[nodiscard]] bool setPayloadHydrationState(
            const Uuid& uuid, PayloadHydrationState state);
        void setNodeVisibility(const std::string& name, bool visible);
        void setNodeVisibility(NodeId id, bool visible);
        void setNodeLocked(const std::string& name, bool locked);
        void setNodeTransform(const std::string& name, const glm::mat4& transform);
        void setNodeTransform(NodeId id, const glm::mat4& transform);
        glm::mat4 getNodeTransform(const std::string& name) const;
        glm::mat4 getNodeTransform(NodeId id) const;
        bool renameNode(NodeId id, const std::string& new_name);
        bool renameNode(std::string old_name, const std::string& new_name);
        void clear(bool internal_import = false);
        std::pair<std::string, std::string> cycleVisibilityWithNames();

        NodeId addGroup(const std::string& name, NodeId parent = NULL_NODE);
        NodeId addPlySequence(const std::string& name, NodeId parent = NULL_NODE, size_t frame_count = 0);
        NodeId addSplatPlaceholder(const std::string& name, NodeId parent = NULL_NODE);
        // Transient observer nodes are owned by the session reader, independently
        // of the user-toggleable lock. These operations run on the scene thread.
        NodeId addExternalPreview(const std::string& name, const std::string& model_name);
        [[nodiscard]] bool hasExternalPreview(NodeId root = NULL_NODE) const;
        [[nodiscard]] std::unique_ptr<SplatData> updateExternalPreview(
            const Uuid& uuid, std::unique_ptr<SplatData> model,
            const glm::mat4& transform, const glm::vec3& centroid);
        struct ExternalPreviewCamera {
            std::shared_ptr<Camera> camera;
            glm::mat4 transform{1.0f};
        };
        bool updateExternalPreviewCameras(
            const Uuid& uuid, const std::string& group_name,
            std::vector<ExternalPreviewCamera>& cameras);
        // Detach on the scene thread; the upload owner reclaims returned resources.
        std::pair<std::unique_ptr<SplatData>, std::vector<ExternalPreviewCamera>>
        removeExternalPreview(const Uuid& uuid);
        NodeId addSplat(const std::string& name, std::unique_ptr<lfs::core::SplatData> model, NodeId parent = NULL_NODE, Uuid* inserted_uuid = nullptr);
        NodeId addPointCloud(const std::string& name, std::shared_ptr<lfs::core::PointCloud> point_cloud, NodeId parent = NULL_NODE);
        NodeId addMesh(const std::string& name, std::shared_ptr<lfs::core::MeshData> mesh_data, NodeId parent = NULL_NODE, Uuid* inserted_uuid = nullptr);
        NodeId addCollision(const std::string& name, std::shared_ptr<const CollisionVolume> volume, NodeId parent = NULL_NODE);
        struct CollisionSourceIdentity {
            Uuid uuid;
            NodeId id = NULL_NODE, parent = NULL_NODE;
            uint64_t scene_epoch = 0, content_generation = 0;
            const SplatData* model = nullptr;
            uint64_t deleted_version = 0, layout_generation = 0;
            glm::mat4 world_transform{1.0f};
            bool operator==(const CollisionSourceIdentity&) const = default;
        };
        // Scene-owner thread only. Render/visibility invalidation is not a content edit.
        [[nodiscard]] std::optional<CollisionSourceIdentity> collisionSourceIdentity(NodeId id) const;
        [[nodiscard]] struct CollisionSource captureCollisionSource(NodeId id, CollisionSourceIdentity* identity = nullptr) const;
        // Each returns the parent's existing volume of the same role and shape instead of a second one.
        NodeId addCropBox(const std::string& name, NodeId parent_id, CropRole role = CropRole::Primary);
        NodeId addEllipsoid(const std::string& name, NodeId parent_id, CropRole role = CropRole::Primary);
        // Returns the existing polygon of parent_id with data.role, or NULL_NODE for an invalid outline.
        NodeId addCropPolygon(const std::string& name, NodeId parent_id, CropPolygonData data,
                              const glm::mat4& local_transform = glm::mat4(1.0f));
        NodeId addDataset(const std::string& name);
        NodeId addCameraGroup(const std::string& name, NodeId parent, size_t camera_count);
        NodeId addCamera(const std::string& name, NodeId parent,
                         std::shared_ptr<lfs::core::Camera> camera,
                         bool training_enabled = true);
        NodeId addKeyframeGroup(const std::string& name, NodeId parent = NULL_NODE);
        NodeId addKeyframe(const std::string& name, NodeId parent, std::unique_ptr<KeyframeData> data);
        // Identity-preserving insert for history and future SCNG hydration only.
        // Rejects nil/live-duplicate UUIDs and never mints a replacement UUID.
        [[nodiscard]] NodeId restoreNodeWithUuid(RestoreNodeDesc desc);
        // A restore stage owns a complete replacement scene but binds node
        // observables to target. Building and populating it is fallible and
        // must happen before commit. commitRestoreStage is a move-only,
        // allocation-free state exchange and therefore cannot fail. The
        // returned unique_ptr holds the outgoing scene graph after the swap.
        [[nodiscard]] static std::unique_ptr<Scene>
        createRestoreStage(Scene& target);
        void installRestoreSelectionState(
            RestoreSelectionState state) noexcept;
        std::unique_ptr<Scene>
        commitRestoreStage(std::unique_ptr<Scene> staged) noexcept;
        // Attach staged heavy payloads by stable node UUID without replacing
        // the live shell. Deleted/replaced/previously hydrated nodes are
        // invalidated independently, so an edit to one unit cannot discard
        // hydration for unrelated units.
        [[nodiscard]] PayloadHydrationCommitReport
        commitPayloadHydrationStage(
            std::unique_ptr<Scene> staged,
            bool install_selection) noexcept;
        void removeKeyframeNodes();
        [[nodiscard]] bool reparent(NodeId node, NodeId new_parent);
        enum class ReparentLockPolicy { Respect,
                                        PreserveForReplacement };
        [[nodiscard]] bool reparent(NodeId node, NodeId new_parent, ReparentLockPolicy lock_policy, size_t index = SIZE_MAX,
                                    std::optional<glm::mat4> replacement_local_transform = std::nullopt);
        [[nodiscard]] bool moveNode(NodeId node, NodeId new_parent, int index);
        // Numbered sequences require the caller's node map to attach their playback source.
        [[nodiscard]] std::string duplicateNode(const std::string& name,
                                                std::unordered_map<NodeId, NodeId>* duplicated_nodes = nullptr,
                                                const std::unordered_set<NodeId>& streamed_frames = {});
        [[nodiscard]] std::string mergeGroup(NodeId group_id);
        [[nodiscard]] std::string mergeGroup(std::string group_name);
        [[nodiscard]] const glm::mat4& getWorldTransform(NodeId node) const;
        [[nodiscard]] std::vector<NodeId> getRootNodes() const;
        [[nodiscard]] SceneNode* getNodeById(NodeId id);
        [[nodiscard]] const SceneNode* getNodeById(NodeId id) const;
        [[nodiscard]] SceneNode* getNodeByUuid(const Uuid& uuid);
        [[nodiscard]] const SceneNode* getNodeByUuid(const Uuid& uuid) const;
        [[nodiscard]] NodeId getNodeIdByUuid(const Uuid& uuid) const;
        [[nodiscard]] Uuid getNodeUuid(NodeId id) const;
        void markPayloadDiverged(NodeId id);

        [[nodiscard]] bool isNodeEffectivelyVisible(NodeId id) const;
        [[nodiscard]] bool isNodeEffectivelyLocked(NodeId id) const;
        [[nodiscard]] glm::vec3 getNodeBoundsCenter(NodeId id) const;
        [[nodiscard]] bool getNodeBounds(NodeId id, glm::vec3& out_min, glm::vec3& out_max) const;
        // Robust local bounds for reveal timing; ignores the most distant sampled splats.
        [[nodiscard]] bool getNodeRevealBounds(NodeId id, glm::vec3& out_min, glm::vec3& out_max) const;

        [[nodiscard]] NodeId getCropForRole(NodeId owner_id, CropRole role, NodeType type) const;
        // The *ForSplat lookups return the primary volume: the splat's crop or the training ROI.
        [[nodiscard]] NodeId getCropBoxForSplat(NodeId splat_id) const;
        [[nodiscard]] NodeId getOrCreateCropBoxForSplat(NodeId splat_id);
        [[nodiscard]] CropBoxData* getCropBoxData(NodeId cropbox_id);
        [[nodiscard]] const CropBoxData* getCropBoxData(NodeId cropbox_id) const;
        void setCropBoxData(NodeId cropbox_id, const CropBoxData& data);

        struct RenderableCropBox {
            NodeId node_id = NULL_NODE;
            NodeId parent_splat_id = NULL_NODE;
            int parent_node_index = -1;
            const CropBoxData* data = nullptr;
            glm::mat4 world_transform{1.0f};
            glm::mat4 local_transform{1.0f};
            bool effectively_visible = false;
            bool parent_effectively_visible = false;
        };
        [[nodiscard]] std::vector<RenderableCropBox> getRenderableCropBoxes() const;

        [[nodiscard]] NodeId getEllipsoidForSplat(NodeId splat_id) const;
        [[nodiscard]] EllipsoidData* getEllipsoidData(NodeId ellipsoid_id);
        [[nodiscard]] const EllipsoidData* getEllipsoidData(NodeId ellipsoid_id) const;
        void setEllipsoidData(NodeId ellipsoid_id, const EllipsoidData& data);

        struct RenderableEllipsoid {
            NodeId node_id = NULL_NODE;
            NodeId parent_splat_id = NULL_NODE;
            int parent_node_index = -1;
            const EllipsoidData* data = nullptr;
            glm::mat4 world_transform{1.0f};
            glm::mat4 local_transform{1.0f};
            bool effectively_visible = false;
            bool parent_effectively_visible = false;
        };
        [[nodiscard]] std::vector<RenderableEllipsoid> getRenderableEllipsoids() const;

        [[nodiscard]] NodeId getCropPolygonForSplat(NodeId splat_id) const;
        [[nodiscard]] CropPolygonData* getCropPolygonData(NodeId polygon_id);
        [[nodiscard]] const CropPolygonData* getCropPolygonData(NodeId polygon_id) const;
        // Rejects an invalid outline or half depth and keeps the current data.
        bool setCropPolygonData(NodeId polygon_id, const CropPolygonData& data);

        struct RenderableCropPolygon {
            NodeId node_id = NULL_NODE;
            NodeId parent_splat_id = NULL_NODE;
            int parent_node_index = -1;
            const CropPolygonData* data = nullptr;
            glm::mat4 world_transform{1.0f};
            glm::mat4 local_transform{1.0f};
            bool effectively_visible = false;
            bool parent_effectively_visible = false;
        };
        [[nodiscard]] std::vector<RenderableCropPolygon> getRenderableCropPolygons() const;

        const lfs::core::SplatData* getCombinedModel() const;
        // Like getCombinedModel, but never serves the previous geometry while a worker rebuilds it:
        // waits for that build, then rebuilds synchronously if the scene changed again. For captures.
        const lfs::core::SplatData* getCurrentCombinedModel() const;
        // True when a combined or single-node alias is already installed.
        // Does not poll the worker or start a rebuild.
        [[nodiscard]] bool hasPreparedCombinedModel() const;
        // Installed combined/single-node alias, or null. Does not build.
        [[nodiscard]] const lfs::core::SplatData* peekCombinedModel() const;
        // Retain the installed aggregate without polling/building or copying buffers.
        // Single-node aliases remain owned by their scene node.
        [[nodiscard]] std::shared_ptr<const lfs::core::SplatData> sharePreparedCombinedModel() const;
        // Drop redundant aggregate storage while rendering owned nodes. A running
        // worker is drained on a later call; consolidated storage is preserved.
        void discardUnconsolidatedModelCache() const;
        // Installed per-gaussian transform indices, or null. Does not build.
        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> peekTransformIndices() const;
        // Slice of the full-scene splat selection covering one node. Does not
        // consult or build the combined model.
        [[nodiscard]] std::shared_ptr<lfs::core::Tensor>
        selectionMaskSliceForNode(NodeId node_id) const;

        struct CombinedModelBuildInput {
            std::shared_ptr<const lfs::core::SplatData> model;
            bool visible = true;
            size_t selection_offset = 0;
            NodeId node_id = NULL_NODE;
        };

        struct CombinedModelBuild {
            std::vector<CombinedModelBuildInput> inputs;
            size_t full_selection_count = 0;
            SplatTensorAllocator allocator;
            std::shared_ptr<lfs::core::SplatData> model;
            std::shared_ptr<lfs::core::Tensor> transform_indices;
            std::shared_ptr<lfs::core::Tensor> visible_selection_indices;
            // The worker records this after all output tensors have been ordered
            // onto worker_stream. The consumer synchronizes it before install.
            std::shared_ptr<void> ready_event;
            cudaStream_t worker_stream = nullptr;
            uint64_t generation = 0;
            bool includes_hidden_splats = false;
            bool needs_memory_pool_trim = false;
            std::string error;
        };

        // The inputs are captured without copying model tensors. The caller must
        // keep the source models alive until buildCombinedModelCache returns.
        [[nodiscard]] CombinedModelBuild captureCombinedModelBuild(
            bool include_hidden_splats = false) const;
        [[nodiscard]] static CombinedModelBuild buildCombinedModelCache(
            std::vector<CombinedModelBuildInput> inputs,
            size_t full_selection_count,
            SplatTensorAllocator allocator = {},
            uint64_t generation = 0,
            bool include_hidden_splats = false);
        [[nodiscard]] bool installCombinedModelCache(CombinedModelBuild build) const;
        [[nodiscard]] bool installCombinedModelCache(
            std::shared_ptr<lfs::core::SplatData> model,
            uint64_t generation) const;
        void requestCombinedModelBuild(bool include_hidden_splats = false) const;
        [[nodiscard]] bool combinedModelBuildPending() const;
        [[nodiscard]] std::string combinedModelBuildError() const;
        void setImportValidation(bool enabled) {
            import_validation_.store(enabled);
            combined_model_build_failure_.reset();
        }

        void setCombinedModelAllocator(SplatTensorAllocator allocator);

        size_t consolidateNodeModels();
        // Gallery imports retain source precision independently of the render cache.
        void preserveSourceModels() { preserve_source_models_ = true; }
        [[nodiscard]] bool isConsolidated() const { return consolidated_; }
        void setConsolidatedAntialiased(bool antialiased);
        // Copy one SPLAT node's combined-model range (walks NULL_NODE slots).
        [[nodiscard]] std::unique_ptr<lfs::core::SplatData>
        extractConsolidatedNodeModel(const Uuid& uuid) const;
        [[nodiscard]] std::vector<bool> getNodeVisibilityMask() const;

        struct ConsolidatedNodeSlot {
            NodeId id = NULL_NODE;
            size_t gaussian_count = 0;
            int active_sh_degree = -1; // Legacy snapshots fall back to the combined degree.
            bool antialiased = false;
        };

        struct ConsolidatedCompactionSnapshot {
            std::shared_ptr<const lfs::core::SplatData> model;
            std::vector<ConsolidatedNodeSlot> slots;
            uint64_t generation = 0;
            uint64_t deleted_mask_version = 0;
            Tensor deleted_mask;
            SplatTensorAllocator allocator;
        };

        [[nodiscard]] std::optional<ConsolidatedCompactionSnapshot> captureConsolidatedCompaction() const;
        [[nodiscard]] static std::shared_ptr<lfs::core::SplatData> compactConsolidatedSnapshot(
            const ConsolidatedCompactionSnapshot& snapshot,
            std::vector<ConsolidatedNodeSlot>& compacted_slots);
        [[nodiscard]] bool installConsolidatedCompaction(const std::shared_ptr<lfs::core::SplatData>& model,
                                                         std::vector<ConsolidatedNodeSlot> slots,
                                                         uint64_t generation,
                                                         std::optional<uint64_t> expected_deleted_mask_version = std::nullopt);

        struct VisibleSplatNodeSlot {
            const SceneNode* node = nullptr;
            size_t slot_index = 0;
        };
        [[nodiscard]] std::vector<VisibleSplatNodeSlot> getVisibleSplatNodeSlots() const;
        [[nodiscard]] std::vector<VisibleSplatNodeSlot> getCombinedSplatNodeSlots(const SplatData* expected_model = nullptr) const;

        struct SplatSnapshot {
            std::shared_ptr<lfs::core::SplatData> data;
            glm::mat4 world_transform{1.0f};
            size_t row_offset = 0;
            size_t row_count = 0;
            int active_sh_degree = 0;
            bool antialiased = false;
            // Worker-side extraction; never touches the live Scene.
            [[nodiscard]] LFS_CORE_API std::shared_ptr<lfs::core::SplatData> materialize() const;
        };
        // Call at a scene/UI safe point. Owns all copied storage, including
        // inactive SH and deletion masks; safe for subsequent worker-side IO.
        [[nodiscard]] std::vector<SplatSnapshot> snapshotVisibleSplats() const;

        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> getVisibleSelectionIndices() const;
        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> getVisibleSelectionMask() const;
        // UI-thread identity of the installed node graph.
        [[nodiscard]] uint64_t replacementEpoch() const noexcept { return collision_scene_epoch_; }

        [[nodiscard]] uint64_t renderGeneration() const noexcept {
            return render_generation_.load(std::memory_order_acquire);
        }
        [[nodiscard]] uint64_t selectionGeneration() const noexcept { return selection_generation_; }

        // Install before publishing a live scene to workers. Detached and restore
        // staging scenes have no consumer and must not invalidate the live view.
        using RenderInvalidationCallback = void (*)();
        void setRenderInvalidationCallback(RenderInvalidationCallback callback) noexcept {
            render_invalidation_callback_ = callback;
        }
        void setTransformInvalidationCallback(RenderInvalidationCallback callback) noexcept {
            transform_invalidation_callback_ = callback;
        }

        enum class MergeStorageMode {
            Clone,
            BorrowSingleIdentity,
            CloneGroupPlayback,
        };

        [[nodiscard]] static std::unique_ptr<lfs::core::SplatData> mergeSplatsWithTransforms(
            const std::vector<std::pair<const lfs::core::SplatData*, glm::mat4>>& splats,
            MergeStorageMode storage_mode = MergeStorageMode::Clone,
            // Limit private pieces before affine SH mixing; -1 retains all bands.
            int sh_degree_limit = -1);

        struct VisibleMesh {
            const lfs::core::MeshData* mesh;
            glm::mat4 transform;
            NodeId node_id = NULL_NODE;
            bool is_selected = false;
            std::shared_ptr<const CollisionVolume> collision{};
        };
        [[nodiscard]] std::vector<VisibleMesh> getVisibleMeshes(bool include_collision = false) const;

        std::vector<glm::mat4> getVisibleNodeTransforms() const;
        [[nodiscard]] std::vector<int> getVisibleNodeActiveShDegrees() const;
        [[nodiscard]] std::vector<uint8_t> getVisibleNodeAntialiased() const;
        std::shared_ptr<lfs::core::Tensor> getTransformIndices() const;
        [[nodiscard]] int getVisibleNodeIndex(const std::string& name) const;
        [[nodiscard]] int getVisibleNodeIndex(NodeId node_id) const;

        [[nodiscard]] std::vector<bool> getSelectedNodeMask(const std::string& selected_node_name) const;
        [[nodiscard]] std::vector<bool> getSelectedNodeMask(const std::vector<std::string>& selected_node_names) const;

        std::shared_ptr<lfs::core::Tensor> getSelectionMask() const;
        [[nodiscard]] std::shared_ptr<lfs::core::Tensor>
        getSelectionMask(SelectionDomain domain) const;
        [[nodiscard]] size_t
        getSelectionCapacity(SelectionDomain domain) const;
        [[nodiscard]] PerNodeSelectionSlices capturePerNodeSelectionSlices() const;
        [[nodiscard]] PerNodeSelectionSlices
        capturePerNodeSelectionSlices(SelectionDomain domain) const;
        void applyPerNodeSelectionSlices(const PerNodeSelectionSlices& slices);
        void applyPerNodeSelectionSlices(
            SelectionDomain domain,
            const PerNodeSelectionSlices& slices);
        void setSelection(const std::vector<size_t>& selected_indices);
        void setSelectionMask(std::shared_ptr<lfs::core::Tensor> mask);
        void setSelectionMask(
            SelectionDomain domain,
            std::shared_ptr<lfs::core::Tensor> mask);
        void setSelectionMaskWithGroupCounts(std::shared_ptr<lfs::core::Tensor> mask,
                                             size_t selected_count,
                                             const SelectionGroupCounts& group_counts);
        // Interactive selection commit. The mask is normalized in place and
        // installed without reducing it on the host. Counts are filled by the
        // selection service's deferred GPU readback.
        void setSelectionMaskDeferred(std::shared_ptr<lfs::core::Tensor> mask,
                                      bool has_selection,
                                      size_t selected_count_hint = 0);
        void applyDeferredSelectionCounts(size_t selected_count,
                                          const SelectionGroupCounts& group_counts);
        // Returns the last completed count unless the selection mask changed
        // before its asynchronous histogram completed; then it recomputes from
        // the current masks.
        [[nodiscard]] size_t selectedCount() const;
        void clearSelection();
        bool hasSelection() const;
        [[nodiscard]] SelectionStateMetadata captureSelectionStateMetadata() const;
        [[nodiscard]] SelectionStateSnapshot captureSelectionState() const;
        void restoreSelectionState(const SelectionStateSnapshot& snapshot);

        uint8_t addSelectionGroup(const std::string& name, const glm::vec3& color);
        void removeSelectionGroup(uint8_t id);
        void renameSelectionGroup(uint8_t id, const std::string& name);
        void setSelectionGroupColor(uint8_t id, const glm::vec3& color);
        void setSelectionGroupLocked(uint8_t id, bool locked);
        [[nodiscard]] bool isSelectionGroupLocked(uint8_t id) const;
        void setActiveSelectionGroup(uint8_t id);
        [[nodiscard]] uint8_t getActiveSelectionGroup() const { return active_selection_group_; }
        [[nodiscard]] const std::vector<SelectionGroup>& getSelectionGroups() const { return selection_groups_; }
        [[nodiscard]] const SelectionGroup* getSelectionGroup(uint8_t id) const;
        [[nodiscard]] bool selectionGroupCountsDirty() const { return selection_group_counts_dirty_; }
        void updateSelectionGroupCounts();
        void clearSelectionGroup(uint8_t id);
        // Deselects every splat outside a locked group; clears everything when no group is locked.
        void clearUnlockedSelection();
        void resetSelectionState();

        void setInitialPointCloud(std::shared_ptr<lfs::core::PointCloud> point_cloud);
        void setSceneCenter(lfs::core::Tensor scene_center);
        // Original dataset origin removed by centralization. External training
        // initialization files must receive this same translation.
        void setTrainingDataOrigin(const glm::vec3& origin) { training_data_origin_ = origin; }
        [[nodiscard]] glm::vec3 getTrainingDataOrigin() const { return training_data_origin_; }
        void setImagesHaveAlpha(bool have_alpha) { images_have_alpha_ = have_alpha; }

        void setPointCloudModified(bool modified) { point_cloud_modified_ = modified; }
        [[nodiscard]] bool isPointCloudModified() const { return point_cloud_modified_; }

        [[nodiscard]] std::shared_ptr<lfs::core::PointCloud> getInitialPointCloud() const { return initial_point_cloud_; }
        // Resolve the training seed by its retained identity or DATASET ancestry,
        // never by the display order of unrelated point-cloud nodes.
        [[nodiscard]] const SceneNode* getDatasetPointCloudNode() const;

        [[nodiscard]] const lfs::core::Tensor& getSceneCenter() const { return scene_center_; }
        [[nodiscard]] bool imagesHaveAlpha() const { return images_have_alpha_; }

        [[nodiscard]] bool hasTrainingData(bool include_temporal = true) const;

        [[nodiscard]] std::shared_ptr<lfs::core::Camera> getCameraByUid(int uid);
        [[nodiscard]] std::shared_ptr<const lfs::core::Camera> getCameraByUid(int uid) const;
        void syncCameraUidIndex(NodeId id, std::optional<int> previous_uid = std::nullopt);
        [[nodiscard]] std::vector<std::shared_ptr<lfs::core::Camera>> getAllCameras() const;
        // Immutable snapshot; the training thread and the UI read it concurrently.
        [[nodiscard]] std::shared_ptr<const std::vector<std::shared_ptr<lfs::core::Camera>>>
        getAllCamerasCached() const;
        [[nodiscard]] std::uint64_t cameraListGeneration() const noexcept {
            return camera_list_generation_;
        }
        [[nodiscard]] std::uint64_t cameraTrainingGeneration() const noexcept {
            return camera_training_generation_;
        }
        [[nodiscard]] std::vector<std::shared_ptr<lfs::core::Camera>> getActiveCameras() const;
        [[nodiscard]] static bool contributesTrainingImage(const SceneNode& node,
                                                           bool training_enabled) noexcept;
        [[nodiscard]] static bool contributesTrainingImage(const SceneNode& node) noexcept {
            return contributesTrainingImage(node, node.training_enabled);
        }
        // Rebases every camera node's asset paths from old_root to new_root and
        // refreshes the SceneNode mirror strings. Returns the number of cameras
        // touched.
        size_t rebaseCameraAssetPaths(const std::filesystem::path& old_root,
                                      const std::filesystem::path& new_root);
        // Synchronizes each camera SceneNode mirror string (image/mask/depth_path) with
        // its underlying Camera object after out-of-band discovery. Returns nodes updated.
        size_t syncCameraAssetPaths(bool emit_mask_mutation = true, bool transient = true);
        // Aligns each camera's has_image with whether its image_path is a regular
        // file. Empty image_path is left unchanged (dummy/test cameras). Returns
        // the image names of cameras whose files are currently missing.
        std::vector<std::string> revalidateCameraImagePresence();
        [[nodiscard]] bool setCameraImageAvailable(NodeId camera_id, bool available);
        // Points the camera at another photograph, available when the path is not empty.
        void setCameraImageSource(NodeId camera_id, std::filesystem::path image_path);
        [[nodiscard]] size_t getActiveCameraCount() const;
        [[nodiscard]] size_t getActiveTrainingViewCount(bool undistort) const;
        [[nodiscard]] size_t getProspectiveTrainingViewCount(
            bool undistort, std::span<const CameraTrainingFlag> overrides) const;
        [[nodiscard]] lfs::Result<std::unordered_set<double>>
        getProspectiveTrainingCaptureTimes(std::span<const CameraTrainingFlag> overrides = {}) const;
        [[nodiscard]] CameraTrainingCounts getCameraTrainingCounts(NodeId camera_group_id, bool undistort = false) const;
        void setCameraTrainingEnabled(const std::string& name, bool enabled);
        void setCameraTrainingEnabled(NodeId id, bool enabled);
        [[nodiscard]] std::vector<CameraTrainingFlag>
        getCameraTrainingToggleFlags(NodeId camera_id, bool enabled) const;
        // Sets the global training selection in one scene mutation.  A camera
        // is enabled exactly when its id occurs in enabled_camera_ids.
        [[nodiscard]] bool setCameraTrainingSelection(const std::unordered_set<NodeId>& enabled_camera_ids);
        // Sets the direct camera children of a camera group in one scene mutation.
        [[nodiscard]] bool setCameraGroupTrainingSelection(NodeId camera_group_id,
                                                           const std::unordered_set<NodeId>& enabled_camera_ids);
        [[nodiscard]] std::expected<void, CameraTrainingMaskError>
        validateCameraTrainingFlags(std::span<const CameraTrainingFlag> flags) const;
        [[nodiscard]] std::expected<bool, CameraTrainingMaskError>
        setCameraTrainingFlags(std::span<const CameraTrainingFlag> flags);
        void setAllCameraTrainingEnabled(bool enabled);
        void invertAllCameraTrainingEnabled();

        [[nodiscard]] std::unordered_set<int> getTrainingDisabledCameraUids() const;
        [[nodiscard]] bool isCameraTrainingEnabled(int uid) const;

        [[nodiscard]] lfs::core::SplatData* getTrainingModel();
        [[nodiscard]] const lfs::core::SplatData* getTrainingModel() const;
        [[nodiscard]] bool isTrainingModelEffectivelyVisible() const;
        [[nodiscard]] size_t getTrainingModelGaussianCount() const;
        [[nodiscard]] size_t getVisibleGaussianCount() const;
        [[nodiscard]] std::unordered_map<NodeId, size_t> getActiveGaussianCountsByNode() const;

        void setTrainingModelNode(const std::string& name);
        void setTrainingModelNode(NodeId id);
        void setTrainingModelNode(const Uuid& uuid);
        [[nodiscard]] const std::string& getTrainingModelNodeName() const { return training_model_node_; }
        [[nodiscard]] const Uuid& getTrainingModelNodeUuid() const { return training_model_uuid_; }
        [[nodiscard]] NodeId getTrainingModelNodeId() const;

        void setTrainingModel(std::unique_ptr<lfs::core::SplatData> splat_data, const std::string& name);
        void syncTrainingModelTopology(size_t gaussian_count, bool notify_viewport = true);

        size_t getNodeCount() const { return nodes_.size(); }
        size_t getTotalGaussianCount() const;
        size_t getSelectionGaussianCount() const;
        std::vector<const SceneNode*> getNodes() const;
        const SceneNode* getNode(const std::string& name) const;
        SceneNode* getMutableNode(const std::string& name);
        [[nodiscard]] NodeId getNodeIdByName(const std::string& name) const;
        bool hasNodes() const { return !nodes_.empty(); }

        std::vector<const SceneNode*> getVisibleNodes() const;
        [[nodiscard]] bool hasVisibleTemporalSplats() const;
        [[nodiscard]] std::vector<std::shared_ptr<const lfs::core::Camera>> getVisibleCameras() const;
        // Immutable snapshot; the training thread and the UI read it concurrently.
        [[nodiscard]] std::shared_ptr<const std::vector<std::shared_ptr<const lfs::core::Camera>>>
        getVisibleCamerasCached() const;
        [[nodiscard]] std::vector<glm::mat4> getVisibleCameraSceneTransforms() const;
        void setTemporalCameraFrame(std::optional<double> seconds);
        [[nodiscard]] std::optional<double> temporalCameraFrame() const;
        [[nodiscard]] std::optional<glm::mat4> getCameraSceneTransformByUid(int uid) const;

        void invalidateCache(const bool notify_viewport = true) {
            // Visibility rebuilds caches too; only geometry writers advance collision content.
            bounds_generation_.fetch_add(1, std::memory_order_release);
            model_cache_valid_.store(false, std::memory_order_release);
            transform_cache_valid_.store(false, std::memory_order_release);
            cached_visible_selection_indices_.reset();
            invalidateVisibleSelectionMaskCache();
            if (notify_viewport) {
                publishRenderInvalidation();
            } else {
                render_generation_.fetch_add(1, std::memory_order_acq_rel);
            }
        }
        void invalidateTransformCache() {
            transform_cache_valid_.store(false, std::memory_order_release);
            publishRenderInvalidation(true);
        }
        // Geometry writers publish here without invalidating resident render inputs.
        void invalidateBounds() noexcept {
            bounds_generation_.fetch_add(1, std::memory_order_release);
            collision_content_generation_.fetch_add(1, std::memory_order_release);
        }
        void markDirty() { invalidateCache(); }
        void markTransformDirty(NodeId node);

        /// Wire the trainer step-boundary mutex (Trainer::render_mutex_) so
        /// rebuildModelCacheIfNeeded and other live-model readers share ONE
        /// exclusion with densify commit / trim / preview draw.
        void setLiveModelMutex(std::shared_mutex* mutex) noexcept {
            live_model_mutex_.store(mutex, std::memory_order_release);
        }
        [[nodiscard]] std::shared_mutex* liveModelMutex() const noexcept {
            return live_model_mutex_.load(std::memory_order_acquire);
        }

        /// Nesting note for threads that already hold liveModelMutex() shared
        /// (preview draw). Prevents non-recursive re-acquire in rebuild.
        static void noteLiveModelMutexAcquired(const std::shared_mutex* mutex) noexcept {
            ++live_model_lock_depth();
            if (!mutex) {
                return;
            }
            auto& entries = live_model_mutex_depths();
            for (auto& [m, count] : entries) {
                if (m == mutex) {
                    ++count;
                    return;
                }
            }
            entries.emplace_back(mutex, 1);
        }
        static void noteLiveModelMutexReleased(const std::shared_mutex* mutex) noexcept {
            auto& d = live_model_lock_depth();
            if (d > 0) {
                --d;
            }
            if (!mutex) {
                return;
            }
            auto& entries = live_model_mutex_depths();
            for (auto it = entries.begin(); it != entries.end(); ++it) {
                if (it->first == mutex) {
                    if (it->second <= 1) {
                        entries.erase(it);
                    } else {
                        --it->second;
                    }
                    return;
                }
            }
        }
        [[nodiscard]] static bool isLiveModelMutexHeldByCurrentThread(const std::shared_mutex* mutex) noexcept {
            if (!mutex) {
                return false;
            }
            const auto& entries = live_model_mutex_depths();
            for (const auto& [m, count] : entries) {
                if (m == mutex && count > 0) {
                    return true;
                }
            }
            return false;
        }
        void noteLiveModelLockAcquired() const noexcept {
            noteLiveModelMutexAcquired(liveModelMutex());
        }
        void noteLiveModelLockReleased() const noexcept {
            noteLiveModelMutexReleased(liveModelMutex());
        }
        [[nodiscard]] static int& live_model_lock_depth() noexcept {
            thread_local int depth = 0;
            return depth;
        }

        /// Re-entrant-safe shared lock for Trainer::render_mutex_ / Scene::liveModelMutex().
        /// Tracks ownership per mutex pointer on the current thread so nested scene
        /// operations never recursively re-acquire std::shared_mutex (UB / writer-preferring
        /// pthread_rwlock self-deadlock).
        class LiveModelSharedLock {
        public:
            LiveModelSharedLock() = default;
            explicit LiveModelSharedLock(std::shared_mutex* mutex, const bool try_lock = false) {
                if (!mutex) {
                    engaged_ = true;
                    return;
                }
                if (isLiveModelMutexHeldByCurrentThread(mutex)) {
                    mutex_ = mutex;
                    noteLiveModelMutexAcquired(mutex_);
                    engaged_ = true;
                    return;
                }
                if (try_lock) {
                    std::shared_lock<std::shared_mutex> candidate(*mutex, std::try_to_lock);
                    if (!candidate.owns_lock()) {
                        engaged_ = false;
                        return;
                    }
                    lock_ = std::move(candidate);
                } else {
                    lock_ = std::shared_lock<std::shared_mutex>(*mutex);
                }
                mutex_ = mutex;
                noteLiveModelMutexAcquired(mutex_);
                engaged_ = true;
            }
            LiveModelSharedLock(LiveModelSharedLock&& other) noexcept
                : lock_(std::move(other.lock_)),
                  mutex_(std::exchange(other.mutex_, nullptr)),
                  engaged_(std::exchange(other.engaged_, false)) {}
            LiveModelSharedLock& operator=(LiveModelSharedLock&& other) noexcept {
                if (this != &other) {
                    release();
                    lock_ = std::move(other.lock_);
                    mutex_ = std::exchange(other.mutex_, nullptr);
                    engaged_ = std::exchange(other.engaged_, false);
                }
                return *this;
            }
            ~LiveModelSharedLock() {
                release();
            }
            LiveModelSharedLock(const LiveModelSharedLock&) = delete;
            LiveModelSharedLock& operator=(const LiveModelSharedLock&) = delete;

            [[nodiscard]] bool owns_lock() const noexcept { return engaged_ && mutex_ != nullptr; }
            [[nodiscard]] bool acquired() const noexcept { return engaged_; }
            explicit operator bool() const noexcept { return engaged_; }
            void reset() noexcept { release(); }

        private:
            void release() noexcept {
                if (mutex_) {
                    noteLiveModelMutexReleased(mutex_);
                    mutex_ = nullptr;
                }
                if (lock_.owns_lock()) {
                    lock_.unlock();
                }
                engaged_ = false;
            }
            std::shared_lock<std::shared_mutex> lock_;
            const std::shared_mutex* mutex_ = nullptr;
            bool engaged_ = false;
        };

    private:
        [[nodiscard]] static std::vector<std::pair<const std::shared_mutex*, int>>& live_model_mutex_depths() noexcept {
            thread_local std::vector<std::pair<const std::shared_mutex*, int>> depths;
            return depths;
        }

    public:

        /// E2 discrimination: exclusive access to the combined-model cache mutex.
        /// Trainer holds this across commit+trim for the experiment; production
        /// uses live_model_mutex_ (render_mutex_) instead.
        [[nodiscard]] std::unique_lock<std::mutex> acquireCombinedModelExclusive() const {
            return std::unique_lock<std::mutex>(combined_model_mutex_);
        }

        size_t applyDeleted();

    private:
        struct RestoreStageTag {};
        explicit Scene(RestoreStageTag, Scene& target) noexcept;

        std::vector<std::unique_ptr<SceneNode>> nodes_;
        std::unordered_map<NodeId, size_t> id_to_index_;
        std::unordered_map<std::string, NodeId> name_to_id_;
        std::unordered_map<Uuid, NodeId> uuid_to_id_;
        std::unordered_map<int, NodeId> camera_uid_to_id_;
        std::unordered_map<int, std::vector<NodeId>> duplicate_camera_uid_ids_;
        NodeId next_node_id_ = 0;

        uint32_t pending_mutations_ = 0;
        bool pending_document_change_ = false;
        bool pending_selection_resize_ = false;
        int transaction_depth_ = 0;
        int transient_transaction_depth_ = 0;
        std::uint64_t camera_list_generation_ = 0;
        std::uint64_t camera_training_generation_ = 0;
        void indexCameraNode(const SceneNode& node);
        void unindexCameraNode(NodeId id, int uid);
        [[nodiscard]] SceneNode* findCameraNodeByUid(int uid);
        [[nodiscard]] const SceneNode* findCameraNodeByUid(int uid) const;
        void syncSelectionMasksToCapacity();
        void notifyMutationInternal(MutationType type, bool transient, bool may_affect_selection_capacity);
        void flushMutations();
        void removeConsolidatedNodeData(NodeId id);
        void rebuildConsolidatedTransformIndices() const;
        [[nodiscard]] NodeId insertNode(
            std::unique_ptr<SceneNode> node,
            bool allow_duplicate_name = false,
            std::optional<NodeId> preferred_id = std::nullopt,
            Uuid* inserted_uuid = nullptr);
        mutable std::shared_ptr<lfs::core::SplatData> cached_combined_;
        mutable bool cached_combined_includes_hidden_ = false;
        mutable std::shared_ptr<lfs::core::Tensor> cached_transform_indices_;
        mutable std::shared_ptr<lfs::core::Tensor> cached_visible_selection_indices_;
        mutable std::shared_ptr<lfs::core::Tensor> cached_visible_selection_mask_;
        mutable const lfs::core::Tensor* cached_visible_selection_mask_source_ = nullptr;
        mutable const lfs::core::SplatData* cached_visible_selection_mask_model_ = nullptr;
        mutable const lfs::core::Tensor* cached_visible_selection_mask_indices_ = nullptr;
        mutable uint64_t cached_visible_selection_mask_selection_generation_ = 0;
        mutable uint64_t cached_visible_selection_mask_visibility_generation_ = 0;
        mutable std::atomic<bool> model_cache_valid_{false};
        mutable const lfs::core::SplatData* single_node_model_ = nullptr;
        mutable NodeId single_node_id_ = NULL_NODE;
        mutable size_t single_node_selection_offset_ = 0;
        mutable size_t single_node_full_selection_count_ = 0;
        mutable std::vector<NodeId> cached_combined_node_ids_;

        mutable std::mutex combined_model_mutex_;
        SplatTensorAllocator combined_model_allocator_;
        mutable std::optional<CombinedModelBuild> completed_combined_model_build_;
        mutable std::optional<std::pair<uint64_t, std::string>> combined_model_build_failure_;
        std::atomic<bool> import_validation_{false};
        mutable std::mutex combined_model_build_mutex_;
        mutable std::atomic<bool> combined_model_build_running_{false};
        mutable std::shared_ptr<CombinedModelBuildLifetimeRegistry>
            combined_model_lifetime_;

        /// Points at Trainer::render_mutex_ while a trainer owns this scene.
        /// Null when idle / headless without a live GUI trainer.
        mutable std::atomic<std::shared_mutex*> live_model_mutex_{nullptr};

        mutable std::vector<glm::mat4> cached_transforms_;
        mutable std::atomic<bool> transform_cache_valid_{false};
        mutable std::mutex camera_cache_mutex_;
        mutable std::shared_ptr<const std::vector<std::shared_ptr<const lfs::core::Camera>>> cached_visible_cameras_;
        std::optional<double> temporal_camera_frame_;
        [[nodiscard]] bool isCameraVisibleInViewport(const SceneNode& node) const;
        mutable uint64_t cached_visible_cameras_render_generation_ = 0;
        mutable uint64_t cached_visible_cameras_camera_list_generation_ = 0;
        mutable std::shared_ptr<const std::vector<std::shared_ptr<lfs::core::Camera>>> cached_all_cameras_;
        mutable uint64_t cached_all_cameras_render_generation_ = 0;
        mutable uint64_t cached_all_cameras_camera_list_generation_ = 0;
        mutable bool consolidated_ = false;
        mutable std::vector<ConsolidatedNodeSlot> consolidated_node_slots_;
        mutable uint64_t consolidated_generation_ = 0;
        bool preserve_source_models_ = false;
        mutable std::atomic<uint64_t> render_generation_{0};
        RenderInvalidationCallback render_invalidation_callback_ = nullptr;
        RenderInvalidationCallback transform_invalidation_callback_ = nullptr;
        std::atomic<uint64_t> bounds_generation_{1};
        std::atomic<uint64_t> collision_content_generation_{0};
        uint64_t collision_scene_epoch_ = 0;
        void publishRenderInvalidation(const bool transform_only = false) {
            render_generation_.fetch_add(1, std::memory_order_acq_rel);
            if (transform_only && transform_invalidation_callback_)
                transform_invalidation_callback_();
            else if (render_invalidation_callback_)
                render_invalidation_callback_();
        }
        mutable uint64_t selection_generation_ = 0;

        mutable std::shared_mutex selection_mutex_;
        mutable std::shared_ptr<lfs::core::Tensor> selection_mask_;
        mutable std::shared_ptr<lfs::core::Tensor>
            point_cloud_selection_mask_;
        mutable lfs::core::Tensor cached_live_selection_mask_;
        mutable size_t cached_live_selection_size_ = 0;
        mutable Device cached_live_selection_device_ = Device::CPU;
        mutable DataType cached_live_selection_dtype_ = DataType::UInt8;
        mutable const lfs::core::SplatData* cached_live_selection_model_ = nullptr;
        mutable uint64_t cached_live_selection_revision_ = 0;
        mutable bool has_selection_ = false;
        mutable bool has_point_cloud_selection_ = false;
        mutable size_t selected_count_ = 0;
        mutable bool selected_count_valid_ = true;

        std::vector<SelectionGroup> selection_groups_;
        uint8_t active_selection_group_ = 1;
        uint8_t next_group_id_ = 1;
        bool selection_group_counts_dirty_ = true;

        // Must be declared last: its destructor joins before any member touched
        // by the worker is destroyed. ~Scene also performs this join explicitly
        // so the completion event and result are drained in a documented order.
        mutable std::optional<std::jthread> combined_model_build_thread_;

        void rebuildCacheIfNeeded() const;
        void invalidateVisibleSelectionMaskCache() const {
            cached_visible_selection_mask_.reset();
            cached_visible_selection_mask_source_ = nullptr;
            cached_visible_selection_mask_model_ = nullptr;
            cached_visible_selection_mask_indices_ = nullptr;
            cached_visible_selection_mask_selection_generation_ = 0;
            cached_visible_selection_mask_visibility_generation_ = 0;
        }

        void rebuildModelCacheIfNeeded() const;
        void rebuildModelCacheIfNeeded(bool include_hidden_splats) const;
        void pollCombinedModelBuild() const;
        void waitForCombinedModelBuild() const;
        void requestCombinedModelBuildIfNeeded(bool include_hidden_splats = false) const;
        [[nodiscard]] std::shared_ptr<const lfs::core::SplatData>
        borrowCombinedModel(const lfs::core::SplatData* model) const;
        [[nodiscard]] std::unique_ptr<lfs::core::SplatData>
        retireCombinedModelIfInFlight(
            std::unique_ptr<lfs::core::SplatData> model) const;
        // Slot layout for an all-node cache or geometry retained during a worker rebuild.
        // Empty when the visible-node ordering or consolidated slot table applies.
        [[nodiscard]] std::span<const NodeId> retainedModelSlotIds() const;
        void rebuildTransformCacheIfNeeded() const;
        void updateWorldTransform(const SceneNode& node) const;
        void removeNodes(std::span<const NodeId> roots, bool keep_children);
        void removeNodesInternal(std::span<const NodeId> roots, bool keep_children);
        std::unique_ptr<SplatData> swapNodeModelInternal(
            SceneNode& node, std::unique_ptr<SplatData> model, const glm::vec3& centroid);
        void validateConsolidatedSelectionTopology() const;
        [[nodiscard]] size_t currentSelectionCapacity() const;
        [[nodiscard]] size_t
        currentSelectionCapacity(SelectionDomain domain) const;
        [[nodiscard]] size_t
        nodeSelectionCapacity(const SceneNode& node,
                              SelectionDomain domain) const;
        [[nodiscard]] lfs::core::Tensor liveSelectionMask(size_t expected_size,
                                                          Device device,
                                                          DataType dtype) const;
        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> normalizeSelectionMask(
            std::shared_ptr<lfs::core::Tensor> mask,
            size_t expected_size,
            size_t* selected_count = nullptr) const;
        void resizeSelectionIfSizeMismatch(size_t expected_size);
        void resizeSelectionIfSizeMismatch(
            SelectionDomain domain,
            size_t expected_size);

        SelectionGroup* findGroup(uint8_t id);
        const SelectionGroup* findGroup(uint8_t id) const;
        void applySelectionGroupCounts(const SelectionGroupCounts& group_counts);
        void clearSelectionGroupCounts();

        std::shared_ptr<lfs::core::PointCloud> initial_point_cloud_;
        glm::vec3 training_data_origin_{0.0f};
        lfs::core::Tensor scene_center_;
        bool images_have_alpha_ = false;
        bool point_cloud_modified_ = false;
        Uuid training_model_uuid_;
        // Derived display label retained for additive name-based APIs. UUID is
        // the sole authority for resolving the training node.
        std::string training_model_node_;

        Scene* restore_target_ = nullptr;
        bool restore_staging_ = false;
    };

} // namespace lfs::core
