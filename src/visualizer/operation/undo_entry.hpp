/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "core/tensor_image.hpp"
#include "rendering/depth_window_state.hpp"
#include "rendering/dirty_flags.hpp"
#include "rendering/rendering_types.hpp"
#include "visualizer/core/parameter_manager.hpp"
#include <any>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <glm/glm.hpp>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace lfs::vis {
    class RenderingManager;
    class SceneManager;
} // namespace lfs::vis

namespace lfs::vis::op {

    struct LFS_VIS_API UndoMemoryBreakdown {
        size_t cpu_bytes = 0;
        size_t gpu_bytes = 0;

        [[nodiscard]] size_t totalBytes() const { return cpu_bytes + gpu_bytes; }

        UndoMemoryBreakdown& operator+=(const UndoMemoryBreakdown& other) {
            cpu_bytes += other.cpu_bytes;
            gpu_bytes += other.gpu_bytes;
            return *this;
        }
    };

    struct LFS_VIS_API UndoMetadata {
        std::string id;
        std::string label;
        std::string source = "system";
        std::string scope = "general";
    };

    class LFS_VIS_API HistoryCorruptionError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

    // Thrown before an entry mutates anything when the scene no longer matches the
    // state the entry was recorded against. Only that entry is unusable; entries
    // below it validate their own preconditions on replay.
    class LFS_VIS_API HistoryStaleEntryError : public HistoryCorruptionError {
    public:
        using HistoryCorruptionError::HistoryCorruptionError;
    };

    struct SceneTopologyNodeProof {
        lfs::core::Uuid uuid;
        lfs::core::Uuid parent_uuid;
        lfs::core::NodeType type =
            lfs::core::NodeType::GROUP;
        std::size_t primary_extent = 0;
        std::size_t secondary_extent = 0;
        std::vector<lfs::core::Uuid> children;

        friend bool operator==(
            const SceneTopologyNodeProof&,
            const SceneTopologyNodeProof&) =
            default;
    };

    struct SceneTopologyProof {
        std::vector<lfs::core::Uuid> roots;
        std::vector<SceneTopologyNodeProof> nodes;
        lfs::core::Uuid training_model_uuid;
        bool consolidated = false;
        std::size_t consolidated_extent = 0;
        bool scoped = false;
        bool ignore_stream_residency = false;

        friend bool operator==(
            const SceneTopologyProof&,
            const SceneTopologyProof&) =
            default;
    };

    class LFS_VIS_API UndoEntry {
    public:
        virtual ~UndoEntry() = default;
        virtual void undo() = 0;
        virtual void redo() = 0;
        [[nodiscard]] virtual std::string name() const = 0;
        [[nodiscard]] virtual UndoMetadata metadata() const {
            const auto entry_name = name();
            return UndoMetadata{
                .id = entry_name,
                .label = entry_name,
            };
        }
        [[nodiscard]] virtual size_t estimatedBytes() const { return 0; }
        [[nodiscard]] virtual UndoMemoryBreakdown memoryBreakdown() const {
            return UndoMemoryBreakdown{
                .cpu_bytes = estimatedBytes(),
                .gpu_bytes = 0,
            };
        }
        virtual bool tryMerge(const UndoEntry& incoming) {
            (void)incoming;
            return false;
        }
        virtual void offloadToCPU() {}
        virtual void restoreToPreferredDevice() {}
        [[nodiscard]] virtual DirtyMask dirtyFlags() const { return DirtyFlag::ALL; }
    };

    using UndoEntryPtr = std::unique_ptr<UndoEntry>;

    enum class ModifiesFlag : uint8_t {
        NONE = 0,
        SELECTION = 1 << 0,
        TRANSFORMS = 1 << 1,
        TOPOLOGY = 1 << 2
    };

    inline ModifiesFlag operator|(ModifiesFlag a, ModifiesFlag b) {
        return static_cast<ModifiesFlag>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
    }

    inline ModifiesFlag operator&(ModifiesFlag a, ModifiesFlag b) {
        return static_cast<ModifiesFlag>(static_cast<uint8_t>(a) & static_cast<uint8_t>(b));
    }

    inline bool hasFlag(ModifiesFlag flags, ModifiesFlag flag) {
        return (static_cast<uint8_t>(flags) & static_cast<uint8_t>(flag)) != 0;
    }

    enum class TensorSwapStorageMode : uint8_t {
        NONE = 0,
        DENSE = 1,
        SPARSE = 2,
    };

    struct TensorSwapStorage {
        TensorSwapStorageMode mode = TensorSwapStorageMode::NONE;
        lfs::core::Tensor indices;
        lfs::core::Tensor stored_values;
        size_t total_size = 0;
        lfs::core::Device device = lfs::core::Device::GPU;
        lfs::core::DataType dtype = lfs::core::DataType::UInt8;
        bool before_present = false;
        bool after_present = false;
        std::optional<size_t> max_index;

        [[nodiscard]] bool hasChanges() const {
            switch (mode) {
            case TensorSwapStorageMode::DENSE:
                return stored_values.is_valid() || before_present != after_present;
            case TensorSwapStorageMode::SPARSE:
                return (indices.is_valid() && indices.numel() > 0) || before_present != after_present;
            case TensorSwapStorageMode::NONE:
            default:
                return false;
            }
        }

        [[nodiscard]] size_t estimatedBytes() const {
            size_t total = 0;
            if (indices.is_valid()) {
                total += indices.bytes();
            }
            if (stored_values.is_valid()) {
                total += stored_values.bytes();
            }
            return total;
        }

        [[nodiscard]] UndoMemoryBreakdown memoryBreakdown() const;
        void offloadToCPU();
        void restoreToDevice();
    };

    struct TensorPresenceSnapshot {
        std::shared_ptr<lfs::core::Tensor> tensor;
        size_t total_size = 0;
        lfs::core::Device device = lfs::core::Device::GPU;
        bool present = false;
    };

    class LFS_VIS_API SceneSnapshot : public UndoEntry {
    public:
        explicit SceneSnapshot(SceneManager& scene, std::string name = "Operation");

        void setSelectionChangeHint(bool changed, bool prefer_dense_storage = false);
        void captureSelection();
        void captureTransforms(const std::vector<std::string>& nodes);
        [[nodiscard]] bool captureTransformsBefore(const std::vector<std::string>& nodes,
                                                   const std::vector<glm::mat4>& transforms);
        void captureTopology();
        void captureAfter();
        void captureAfterSelection(std::shared_ptr<lfs::core::Tensor> mask,
                                   lfs::core::Scene::SelectionStateMetadata metadata);
        void completePendingSelectionCounts();

        void undo() override;
        void redo() override;
        [[nodiscard]] std::string name() const override { return name_; }
        [[nodiscard]] UndoMetadata metadata() const override;
        [[nodiscard]] bool hasChanges() const;
        [[nodiscard]] UndoMemoryBreakdown memoryBreakdown() const override;
        void offloadToCPU() override;
        void restoreToPreferredDevice() override;
        [[nodiscard]] DirtyMask dirtyFlags() const override;

    private:
        SceneManager& scene_;
        std::string name_;

        lfs::core::Scene::SelectionStateSnapshot selection_before_;
        lfs::core::Scene::SelectionStateMetadata selection_after_metadata_;
        TensorSwapStorage selection_mask_storage_;
        bool selection_change_known_ = false;
        bool selection_changed_ = false;
        bool prefer_dense_selection_storage_ = false;

        std::unordered_map<lfs::core::Uuid, glm::mat4> transforms_before_;
        std::unordered_map<lfs::core::Uuid, glm::mat4> transforms_after_;

        std::unordered_map<lfs::core::Uuid, TensorPresenceSnapshot> deleted_masks_before_;
        std::unordered_map<lfs::core::Uuid, TensorSwapStorage> deleted_mask_storage_;
        std::unordered_map<lfs::core::Uuid, bool> payload_diverged_before_;
        std::unordered_map<lfs::core::Uuid, bool> payload_diverged_after_;
        std::optional<TensorPresenceSnapshot> combined_deleted_before_;
        TensorSwapStorage combined_deleted_storage_;

        ModifiesFlag captured_ = ModifiesFlag::NONE;
        SceneTopologyProof topology_before_;
        SceneTopologyProof expected_topology_;

        void captureDeletedMasks(std::unordered_map<lfs::core::Uuid, TensorPresenceSnapshot>& target);
        void compactSelection(const std::shared_ptr<lfs::core::Tensor>& after_mask = nullptr);
        void compactTopology();
        void applySelection(bool undo_direction);
        void applyTopology(bool undo_direction);

    public:
        [[nodiscard]] size_t estimatedBytes() const override;
    };

    LFS_VIS_API bool pushSceneSnapshotIfChanged(std::unique_ptr<SceneSnapshot> snapshot);

    class LFS_VIS_API TensorUndoEntry : public UndoEntry {
    public:
        using TensorAccessor = std::function<lfs::core::Tensor*()>;

        TensorUndoEntry(std::string name,
                        UndoMetadata metadata,
                        std::string target_name,
                        lfs::core::Tensor before,
                        TensorAccessor accessor,
                        SceneManager* scene = nullptr);

        void captureAfter();
        [[nodiscard]] bool hasChanges() const;

        void undo() override;
        void redo() override;
        [[nodiscard]] std::string name() const override { return name_; }
        [[nodiscard]] UndoMetadata metadata() const override { return metadata_; }
        [[nodiscard]] size_t estimatedBytes() const override { return storage_.estimatedBytes(); }
        [[nodiscard]] UndoMemoryBreakdown memoryBreakdown() const override { return storage_.memoryBreakdown(); }
        void offloadToCPU() override { storage_.offloadToCPU(); }
        void restoreToPreferredDevice() override { storage_.restoreToDevice(); }
        [[nodiscard]] DirtyMask dirtyFlags() const override;

    private:
        void apply();

        std::string name_;
        UndoMetadata metadata_;
        std::string target_name_;
        TensorAccessor accessor_;
        lfs::core::Tensor before_;
        TensorSwapStorage storage_;
        lfs::core::TensorShape tensor_shape_;
        size_t element_count_ = 0;
        lfs::core::DataType dtype_ = lfs::core::DataType::Float32;
        bool captured_after_ = false;
        SceneManager* scene_ = nullptr;
        std::optional<SceneTopologyProof>
            expected_topology_;
    };

    class LFS_VIS_API ShNCanonicalRowsUndoEntry : public UndoEntry {
    public:
        ShNCanonicalRowsUndoEntry(std::string name,
                                  UndoMetadata metadata,
                                  std::string node_name,
                                  lfs::core::Tensor indices,
                                  lfs::core::Tensor before_rows,
                                  lfs::core::Tensor after_rows,
                                  SceneManager* scene);

        void undo() override;
        void redo() override;
        [[nodiscard]] std::string name() const override { return name_; }
        [[nodiscard]] UndoMetadata metadata() const override { return metadata_; }
        [[nodiscard]] size_t estimatedBytes() const override;
        [[nodiscard]] UndoMemoryBreakdown memoryBreakdown() const override;
        void offloadToCPU() override;
        void restoreToPreferredDevice() override;
        [[nodiscard]] DirtyMask dirtyFlags() const override;

    private:
        void apply(const lfs::core::Tensor& rows);

        std::string name_;
        UndoMetadata metadata_;
        std::string node_name_;
        SceneManager* scene_ = nullptr;
        lfs::core::Tensor indices_;
        lfs::core::Tensor before_rows_;
        lfs::core::Tensor after_rows_;
        lfs::core::Device preferred_device_ = lfs::core::Device::GPU;
        std::optional<size_t> max_index_;
        std::optional<SceneTopologyProof> expected_topology_;
    };

    struct DepthWindowModeSnapshot {
        std::uint32_t view = 0;
        std::uint64_t screen_epoch = 0;
        std::uint64_t lifetime_epoch = 0;
        DepthWindowState window{};
        std::uint64_t mode_epoch = 0;
        friend bool operator==(const DepthWindowModeSnapshot&,
                               const DepthWindowModeSnapshot&) = default;
    };

    class LFS_VIS_API DepthWindowSettingsUndoEntry : public UndoEntry {
    public:
        DepthWindowSettingsUndoEntry(RenderingManager& rendering_manager,
                                     DepthWindowModeSnapshot before,
                                     DepthWindowModeSnapshot after,
                                     bool rebase_readout);

        void undo() override;
        void redo() override;
        [[nodiscard]] std::string name() const override { return "selection.depth_window_drag"; }
        [[nodiscard]] UndoMetadata metadata() const override;
        [[nodiscard]] size_t estimatedBytes() const override { return sizeof(*this); }
        // Applying this entry dirties its owning view directly.
        [[nodiscard]] DirtyMask dirtyFlags() const override { return 0; }

    private:
        [[nodiscard]] bool isExpired() const;
        bool apply(const DepthWindowModeSnapshot& state);

        RenderingManager& rendering_manager_;
        DepthWindowModeSnapshot before_;
        DepthWindowModeSnapshot after_;
        bool rebase_readout_ = false;
    };

    class LFS_VIS_API CropBoxUndoEntry : public UndoEntry {
    public:
        CropBoxUndoEntry(SceneManager& scene,
                         RenderingManager* rendering_manager,
                         std::string node_name,
                         lfs::core::CropBoxData before,
                         glm::mat4 transform_before,
                         bool show_before,
                         bool use_before);

        void undo() override;
        void redo() override;
        [[nodiscard]] bool hasChanges() const;
        [[nodiscard]] std::string name() const override { return "cropbox.transform"; }
        [[nodiscard]] UndoMetadata metadata() const override;
        [[nodiscard]] size_t estimatedBytes() const override { return sizeof(*this) + node_name_.size(); }
        [[nodiscard]] DirtyMask dirtyFlags() const override;

    private:
        void captureAfter();

        SceneManager& scene_;
        RenderingManager* rendering_manager_ = nullptr;
        std::string node_name_;
        lfs::core::Uuid node_uuid_;
        SceneTopologyProof expected_topology_;
        lfs::core::CropBoxData before_;
        lfs::core::CropBoxData after_;
        glm::mat4 transform_before_;
        glm::mat4 transform_after_;
        bool show_before_ = false;
        bool use_before_ = false;
        bool show_after_ = false;
        bool use_after_ = false;
    };

    class LFS_VIS_API EllipsoidUndoEntry : public UndoEntry {
    public:
        EllipsoidUndoEntry(SceneManager& scene,
                           RenderingManager* rendering_manager,
                           std::string node_name,
                           lfs::core::EllipsoidData before,
                           glm::mat4 transform_before,
                           bool show_before,
                           bool use_before);

        void undo() override;
        void redo() override;
        [[nodiscard]] bool hasChanges() const;
        [[nodiscard]] std::string name() const override { return "ellipsoid.transform"; }
        [[nodiscard]] UndoMetadata metadata() const override;
        [[nodiscard]] size_t estimatedBytes() const override { return sizeof(*this) + node_name_.size(); }
        [[nodiscard]] DirtyMask dirtyFlags() const override;

    private:
        void captureAfter();

        SceneManager& scene_;
        RenderingManager* rendering_manager_ = nullptr;
        std::string node_name_;
        lfs::core::Uuid node_uuid_;
        SceneTopologyProof expected_topology_;
        lfs::core::EllipsoidData before_;
        lfs::core::EllipsoidData after_;
        glm::mat4 transform_before_;
        glm::mat4 transform_after_;
        bool show_before_ = false;
        bool use_before_ = false;
        bool show_after_ = false;
        bool use_after_ = false;
    };

    // Crop tool edits of a polygon: its transform, or its outline from the vertex handles.
    class LFS_VIS_API CropPolygonUndoEntry : public UndoEntry {
    public:
        CropPolygonUndoEntry(SceneManager& scene,
                             std::string node_name,
                             lfs::core::CropPolygonData before,
                             glm::mat4 transform_before,
                             bool show_before);

        void undo() override;
        void redo() override;
        [[nodiscard]] bool hasChanges() const;
        [[nodiscard]] std::string name() const override { return "crop_polygon.transform"; }
        [[nodiscard]] UndoMetadata metadata() const override;
        [[nodiscard]] size_t estimatedBytes() const override;
        [[nodiscard]] DirtyMask dirtyFlags() const override;

    private:
        void captureAfter();
        void apply(const lfs::core::CropPolygonData& data, const glm::mat4& transform, bool show);

        SceneManager& scene_;
        std::string node_name_;
        lfs::core::Uuid node_uuid_;
        SceneTopologyProof expected_topology_;
        lfs::core::CropPolygonData before_;
        lfs::core::CropPolygonData after_;
        glm::mat4 transform_before_;
        glm::mat4 transform_after_;
        bool show_before_ = false;
        bool show_after_ = false;
    };

    class LFS_VIS_API PropertyChangeUndoEntry : public UndoEntry {
    public:
        PropertyChangeUndoEntry(std::string property_path,
                                std::any before,
                                std::any after,
                                std::function<void(const std::any&)> applier,
                                SceneManager* scene = nullptr);

        void undo() override;
        void redo() override;
        [[nodiscard]] std::string name() const override { return label_; }
        [[nodiscard]] UndoMetadata metadata() const override;
        [[nodiscard]] size_t estimatedBytes() const override { return estimated_bytes_; }
        bool tryMerge(const UndoEntry& incoming) override;
        [[nodiscard]] DirtyMask dirtyFlags() const override;

    private:
        std::string property_path_;
        std::string label_;
        std::any before_;
        std::any after_;
        std::function<void(const std::any&)> applier_;
        size_t estimated_bytes_ = 0;
        std::chrono::steady_clock::time_point updated_at_;
        SceneManager* scene_ = nullptr;
        std::optional<SceneTopologyProof>
            expected_topology_;
    };

    enum class SceneGraphCaptureMode : uint8_t {
        FULL,
    };

    struct SceneGraphCaptureOptions {
        SceneGraphCaptureMode mode = SceneGraphCaptureMode::FULL;
        bool include_selected_nodes = true;
        bool include_scene_context = true;
        bool preserve_node_ids = false;
        bool scoped_topology = false;
        bool preserve_stream_frame_visibility = false;
        // A missing allowlist preserves the legacy FULL capture behavior. An
        // engaged allowlist captures payloads only for these node UUIDs.
        std::optional<std::vector<lfs::core::Uuid>> payload_uuids = std::nullopt;
        bool capture_splat_payload_on_cpu = false;
    };

    struct CameraMaskAssetSnapshot {
        size_t bytes = 0;
        std::function<void()> restore;
    };

    struct SceneGraphCameraSnapshot {
        lfs::core::Tensor R;
        lfs::core::Tensor T;
        lfs::core::Tensor radial_distortion;
        lfs::core::Tensor tangential_distortion;
        lfs::core::Device device = lfs::core::Device::GPU;
        lfs::core::CameraModelType camera_model_type = lfs::core::CameraModelType::PINHOLE;
        std::string image_name;
        std::filesystem::path image_path;
        std::filesystem::path mask_path;
        std::optional<lfs::core::Uuid> mask_asset_uuid;
        std::shared_ptr<const void> mask_asset_owner;
        std::shared_ptr<CameraMaskAssetSnapshot> mask_asset;
        std::vector<std::filesystem::path> extra_mask_paths;
        std::filesystem::path depth_path;
        std::filesystem::path normal_path;
        lfs::core::Camera::PriorSize depth_prior_size;
        lfs::core::Camera::PriorSize normal_prior_size;
        bool has_image = true;
        bool has_alpha = false;
        std::optional<double> capture_seconds;
        lfs::core::CameraSplit split = lfs::core::CameraSplit::Train;
        float focal_x = 0.0f;
        float focal_y = 0.0f;
        float center_x = 0.0f;
        float center_y = 0.0f;
        int camera_width = 0;
        int camera_height = 0;
        int image_width = 0;
        int image_height = 0;
        int uid = -1;
        int camera_id = 0;
        bool undistort_precomputed = false;
        bool undistort_prepared = false;
        lfs::core::UndistortParams undistort_params{};
    };

    struct LFS_VIS_API SceneGraphNodeSnapshot {
        SceneGraphNodeSnapshot();
        SceneGraphNodeSnapshot(const SceneGraphNodeSnapshot& other);
        SceneGraphNodeSnapshot(SceneGraphNodeSnapshot&& other) noexcept;
        SceneGraphNodeSnapshot& operator=(const SceneGraphNodeSnapshot& other);
        SceneGraphNodeSnapshot& operator=(SceneGraphNodeSnapshot&& other) noexcept;
        ~SceneGraphNodeSnapshot();

        lfs::core::Uuid uuid;
        lfs::core::NodeId id = lfs::core::NULL_NODE;
        lfs::core::Uuid parent_uuid;
        std::string name;
        std::string parent_name;
        lfs::core::NodeType type = lfs::core::NodeType::SPLAT;
        glm::mat4 local_transform{1.0f};
        bool visible = true;
        bool locked = false;
        bool training_enabled = true;
        bool payload_diverged = false;
        bool point_cloud_source = false;
        bool transient = false;
        lfs::core::PayloadHydrationState payload_hydration =
            lfs::core::PayloadHydrationState::NotApplicable;
        size_t gaussian_count = 0;
        glm::vec3 centroid{0.0f};
        int order_index = -1;
        lfs::core::Device payload_device = lfs::core::Device::GPU;
        lfs::core::Device selection_slice_device = lfs::core::Device::GPU;
        std::optional<std::filesystem::path> source_path;
        std::shared_ptr<lfs::core::Tensor> selection_slice;
        std::unique_ptr<lfs::core::SplatData> model;
        std::shared_ptr<const lfs::core::SplatData> shared_model;
        // A mask-only snapshot borrows the other state's immutable model.
        // An engaged invalid tensor represents the absence of a deleted mask.
        std::optional<lfs::core::Tensor> deleted_mask_override;
        std::shared_ptr<lfs::core::PointCloud> point_cloud;
        std::shared_ptr<lfs::core::MeshData> mesh;
        std::shared_ptr<const lfs::core::CollisionVolume> collision;
        std::unique_ptr<lfs::core::CropBoxData> cropbox;
        std::unique_ptr<lfs::core::EllipsoidData> ellipsoid;
        std::unique_ptr<lfs::core::CropPolygonData> crop_polygon;
        std::unique_ptr<lfs::core::KeyframeData> keyframe;
        std::optional<SceneGraphCameraSnapshot> camera;
        std::vector<SceneGraphNodeSnapshot> children;
    };

    struct SceneGraphContextSnapshot {
        int content_type = 0;
        std::filesystem::path dataset_path;
        bool colmap_from_scene = false;
        lfs::core::Uuid training_model_uuid;
        std::string training_model_node_name;
        std::vector<lfs::core::param::CameraMaskSpec> camera_masks;
    };

    struct LFS_VIS_API SceneGraphStateSnapshot {
        std::vector<SceneGraphNodeSnapshot> roots;
        bool preserve_node_ids = false;
        bool complete_root_order = false;
        bool scoped_topology = false;
        bool preserve_stream_frame_visibility = false;
        std::optional<std::vector<lfs::core::Uuid>> selected_node_uuids;
        std::optional<std::vector<std::string>> selected_node_names;
        std::optional<SceneGraphContextSnapshot> context;
    };

    struct LFS_VIS_API SceneGraphNodeMetadataSnapshot {
        lfs::core::Uuid uuid;
        lfs::core::Uuid parent_uuid;
        std::string name;
        std::string parent_name;
        glm::mat4 local_transform{1.0f};
        bool visible = true;
        bool locked = false;
        bool training_enabled = true;
        bool payload_diverged = false;
        bool point_cloud_source = false;
        std::optional<std::filesystem::path> source_path;
        int order_index = -1;
    };

    struct SceneGraphNodeMetadataDiff {
        SceneGraphNodeMetadataSnapshot before;
        SceneGraphNodeMetadataSnapshot after;
    };

    struct PendingHydratedPayload {
        bool payload_diverged = false;
        bool point_cloud_source = false;
        const void* storage_identity = nullptr;
    };

    class LFS_VIS_API SceneGraphMetadataEntry : public UndoEntry {
    public:
        static std::vector<SceneGraphNodeMetadataSnapshot> captureNodes(const SceneManager& scene,
                                                                        const std::vector<std::string>& node_names);

        SceneGraphMetadataEntry(SceneManager& scene,
                                std::string name,
                                std::vector<SceneGraphNodeMetadataDiff> diffs);

        void undo() override;
        void redo() override;
        [[nodiscard]] std::string name() const override { return name_; }
        [[nodiscard]] UndoMetadata metadata() const override;
        [[nodiscard]] size_t estimatedBytes() const override;
        bool tryMerge(const UndoEntry& incoming) override;
        [[nodiscard]] DirtyMask dirtyFlags() const override;

    private:
        void apply(bool use_after_state);

        SceneManager& scene_;
        std::string name_;
        std::vector<SceneGraphNodeMetadataDiff> diffs_;
        std::chrono::steady_clock::time_point updated_at_;
        SceneTopologyProof expected_topology_;
    };

    struct CameraTrainingFlagDiff {
        lfs::core::Uuid camera_uuid;
        bool before = true;
        bool after = true;
    };

    struct CameraTrainingScheduleDiff {
        ParameterManager::StepScheduleState before;
        ParameterManager::StepScheduleState after;
        ParameterManager::StepScheduleEligibility before_eligibility;
        ParameterManager::StepScheduleEligibility after_eligibility;
    };

    class LFS_VIS_API CameraTrainingMaskEntry : public UndoEntry {
    public:
        CameraTrainingMaskEntry(SceneManager& scene,
                                std::string name,
                                std::vector<CameraTrainingFlagDiff> diffs,
                                std::optional<CameraTrainingScheduleDiff> schedule_diff = std::nullopt);

        void undo() override;
        void redo() override;
        [[nodiscard]] std::string name() const override { return name_; }
        [[nodiscard]] UndoMetadata metadata() const override;
        [[nodiscard]] size_t estimatedBytes() const override;
        [[nodiscard]] DirtyMask dirtyFlags() const override;

    private:
        void apply(bool use_after_state);

        SceneManager& scene_;
        std::string name_;
        std::vector<CameraTrainingFlagDiff> diffs_;
        std::optional<CameraTrainingScheduleDiff> schedule_diff_;
    };

    class LFS_VIS_API SceneGraphPatchEntry : public UndoEntry {
    public:
        static SceneGraphStateSnapshot captureState(const SceneManager& scene,
                                                    const std::vector<std::string>& root_names,
                                                    SceneGraphCaptureOptions options = {});
        static SceneGraphStateSnapshot captureStateByIds(const SceneManager& scene,
                                                         const std::vector<lfs::core::NodeId>& root_ids,
                                                         SceneGraphCaptureOptions options = {});

        SceneGraphPatchEntry(SceneManager& scene,
                             std::string name,
                             SceneGraphStateSnapshot before,
                             SceneGraphStateSnapshot after);

        void undo() override;
        void redo() override;
        [[nodiscard]] std::string name() const override { return name_; }
        [[nodiscard]] UndoMetadata metadata() const override;
        [[nodiscard]] size_t estimatedBytes() const override;
        [[nodiscard]] UndoMemoryBreakdown memoryBreakdown() const override;
        void offloadToCPU() override;
        void restoreToPreferredDevice() override;
        [[nodiscard]] DirtyMask dirtyFlags() const override;
        void bindHydratedPayloadStorage(std::span<const lfs::core::Uuid> node_uuids);

    private:
        void applyState(const SceneGraphStateSnapshot& desired,
                        const SceneGraphStateSnapshot& current);
        void retainRemovedPlySources();

        SceneManager& scene_;
        std::string name_;
        SceneGraphStateSnapshot before_;
        SceneGraphStateSnapshot after_;
        SceneTopologyProof expected_topology_;
        std::unordered_map<lfs::core::Uuid, PendingHydratedPayload> pending_hydration_nodes_;
        std::vector<std::shared_ptr<const lfs::core::Uuid>> removed_ply_sources_;
    };

} // namespace lfs::vis::op
