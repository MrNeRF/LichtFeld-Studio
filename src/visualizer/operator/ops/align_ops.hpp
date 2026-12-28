/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "geometry/level_estimation.hpp"
#include "point_pick_operator.hpp"
#include <glm/glm.hpp>
#include <optional>
#include <utility>
#include <vector>

namespace lfs::vis::op {

    // How the picked plane is seen. A perspective camera looks at a point along
    // (camera_pos - point). Every orthographic ray shares the camera's backward axis, so there
    // the facing test must not depend on where the triangle sits in the view.
    struct AlignViewFacing {
        glm::vec3 camera_pos{};
        glm::vec3 camera_backward{0.0f, 0.0f, 1.0f};
        bool orthographic = false;

        [[nodiscard]] glm::vec3 towardViewer(const glm::vec3& point) const {
            return orthographic ? camera_backward : camera_pos - point;
        }
    };

    class LFS_VIS_API AlignPickPointOperator : public PointPickOperator {
    public:
        AlignPickPointOperator();

        static LFS_LOCAL_SYMBOL const OperatorDescriptor DESCRIPTOR;

        [[nodiscard]] const OperatorDescriptor& descriptor() const override { return DESCRIPTOR; }
        [[nodiscard]] bool poll(const OperatorContext& ctx, const OperatorProperties* props = nullptr) const override;

        // Starts without a point when the "auto_level" property is set, and only if it finds a level.
        OperatorResult invoke(OperatorContext& ctx, OperatorProperties& props) override;

        // The floor found from the scene itself instead of three picked points.
        struct AutoLevel {
            struct Choice {
                glm::mat4 transform; // Visualizer world to leveled visualizer world.
                bool floor_found = false;
            };
            std::vector<Choice> choices; // Best first.
            std::size_t current = 0;
            geometry::LevelConfidence confidence = geometry::LevelConfidence::Uncertain;
            // Where the targets stood. The choices are void once one of them moves.
            std::vector<std::pair<core::Uuid, glm::mat4>> targets;
        };
        [[nodiscard]] const std::optional<AutoLevel>& autoLevel() const { return auto_level_; }

        // View captured with the last accepted pick; review, preview and apply orient the normal with it.
        [[nodiscard]] AlignViewFacing capturedFacing() const;
        // View a pick made now would capture: the pick panel's camera, not the panel under the mouse.
        [[nodiscard]] AlignViewFacing pickPanelFacing() const;

    private:
        friend class AlignPreviewTest;

        struct PreviewTarget {
            core::NodeId id;
            core::Uuid uuid;
            glm::mat4 local;
            glm::mat4 world;
        };
        std::vector<PreviewTarget> preview_targets_;
        std::optional<AutoLevel> auto_level_;
        std::optional<glm::mat4> preview_snap_world_;
        AlignViewFacing preview_facing_{};
        // The camera position of a pick lives in Services; these complete its facing.
        glm::vec3 pick_camera_backward_{0.0f, 0.0f, 1.0f};
        bool pick_orthographic_ = false;
        // Finds the floor and previews it. While it is previewed, goes on to the next direction.
        void autoLevelOrNext(OperatorContext& ctx);
        // Drops a level that was found for another selection, or for one that has moved since.
        void dropStaleAutoLevel(OperatorContext& ctx);
        void pointsWillChange() override { auto_level_.reset(); }
        void pointsCleared() override;
        void restorePreview(OperatorContext& ctx);
        [[nodiscard]] bool updatePreview(OperatorContext& ctx);
        [[nodiscard]] bool applyAlignment(OperatorContext& ctx);
        bool applyPickedPoints(OperatorContext& ctx, float value) override;
        std::optional<OperatorResult> prepareModal(OperatorContext& ctx) override;
        bool pointEditingBlocked() const override;
        void beforePointEdit(OperatorContext& ctx) override;
        void pointSampleApplied() override;
        void handleToolUiAction(OperatorContext& ctx, PointPickState::UiAction action) override;
        OperatorResult handleToolAction(OperatorContext& ctx, input::Action action) override;
    };

    // Whether the selection holds splats, points or photos, which Auto level needs. Meshes alone do not count.
    [[nodiscard]] LFS_VIS_API bool canAutoLevel(const OperatorContext& ctx);

    void registerAlignOperators();
    void unregisterAlignOperators();

    // Shared by apply path and overlay preview. Returns true if normal was snapped.
    inline constexpr float kAlignAxisSnapDegrees = 3.0f;
    [[nodiscard]] LFS_VIS_API bool snapAlignNormalToNodeAxes(glm::vec3& normal,
                                                             const glm::mat4& node_world,
                                                             float max_degrees = kAlignAxisSnapDegrees);

    // Flip face normal so it points toward the viewer (shared by apply + overlay preview).
    LFS_VIS_API void faceNormalTowardViewer(glm::vec3& normal, const glm::vec3& center, const AlignViewFacing& facing);

    // True when exactly 3 points define a non-degenerate triangle (cross length > 1e-6).
    [[nodiscard]] LFS_VIS_API bool pointsAreNonDegenerate(const std::vector<glm::vec3>& points);

    // Optional in-plane yaw after normal→up: aligns projected (p1-p0) with world +X.
    // Returns the yaw rotation to left-multiply onto the up-alignment rotation (identity if skipped).
    [[nodiscard]] LFS_VIS_API glm::mat4 alignEdgeToWorldXRotation(const glm::mat4& up_rotation,
                                                                  const glm::vec3& p0,
                                                                  const glm::vec3& p1);

    // Rotation that turns a direction onto +Y by the shortest way. Identity for a zero or non-finite one.
    [[nodiscard]] LFS_VIS_API glm::mat4 rotationToWorldUp(const glm::vec3& up);

    // Levels a scene around its center. With a floor height, measured along -down, the floor lands on y = 0;
    // without one the center stays where it is. Identity for input that is not finite or has no direction.
    [[nodiscard]] LFS_VIS_API glm::mat4 computeLevelTransform(const glm::vec3& down, const glm::vec3& center,
                                                              std::optional<float> floor_height);

    struct AlignTransformInputs {
        glm::vec3 p0{};
        glm::vec3 p1{};
        glm::vec3 p2{};
        glm::vec3 camera_pos{};
        std::optional<glm::mat4> snap_node_world;
        bool edge_to_world_x = false;
        // Orthographic views face the plane along camera_backward instead of from camera_pos.
        bool orthographic = false;
        glm::vec3 camera_backward{0.0f, 0.0f, 1.0f};

        void setFacing(const AlignViewFacing& facing) {
            camera_pos = facing.camera_pos;
            camera_backward = facing.camera_backward;
            orthographic = facing.orthographic;
        }
        [[nodiscard]] AlignViewFacing facing() const { return {camera_pos, camera_backward, orthographic}; }
    };

    // Visualizer-world transform mapping the picked plane normal (viewer-facing, optionally
    // snapped) onto +Y with the triangle centroid moved to y = 0, or nullopt if degenerate.
    [[nodiscard]] LFS_VIS_API std::optional<glm::mat4> computeAlignTransform(const AlignTransformInputs& in);

    [[nodiscard]] LFS_VIS_API std::optional<glm::mat4> resolveAlignSnapTargetWorld(const SceneManager& scene);

} // namespace lfs::vis::op
