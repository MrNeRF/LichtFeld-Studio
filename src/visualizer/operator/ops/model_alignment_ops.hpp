/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/scene.hpp"
#include "point_pick_operator.hpp"
#include "rendering/rendering_types.hpp"
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>

namespace lfs::vis::op {
    enum class ModelAlignmentDisplayMode { Separate,
                                           OverlayLeft,
                                           OverlayRight,
                                           Wipe };
    struct ModelAlignmentState {
        bool active = false;
        bool preview = false;
        bool can_apply = false;
        bool linked = false;
        ModelAlignmentDisplayMode display_mode = ModelAlignmentDisplayMode::Separate;
        bool can_swap_roles = false;
        bool can_delete_pair = false;
        bool has_pairs = false;
        bool can_undo = false;
        bool auto_running = false;
    };

    class LFS_VIS_API ModelAlignmentOperator : public PointPickOperator {
    public:
        ModelAlignmentOperator();
        ~ModelAlignmentOperator() override;
        OperatorResult invoke(OperatorContext&, OperatorProperties&) override;
        void cancel(OperatorContext&) override;
        static LFS_LOCAL_SYMBOL const OperatorDescriptor DESCRIPTOR;
        const OperatorDescriptor& descriptor() const override { return DESCRIPTOR; }
        bool poll(const OperatorContext&, const OperatorProperties* = nullptr) const override;

        struct Session {
            std::array<core::Uuid, 2> nodes;
            std::array<glm::mat4, 2> world;
            SplitViewMode previous_mode;
            float previous_position;
            size_t previous_offset;
            std::optional<int32_t> previous_left_node_id;
            std::optional<int32_t> previous_right_node_id;
            SplitViewPanelId previous_focus;
            Viewport* primary_viewport;
            Viewport previous_primary;
            Viewport previous_secondary;
            // Global orthographic zoom at entry. Zooming the primary panel writes it during the
            // session, and a restored viewport without an override of its own falls back to it.
            float previous_ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE;
            std::optional<glm::mat4> preview;
            ModelAlignmentDisplayMode display_mode = ModelAlignmentDisplayMode::Separate;
            [[nodiscard]] std::optional<SplitViewPanelId> compositePanel() const {
                if (display_mode == ModelAlignmentDisplayMode::OverlayLeft)
                    return SplitViewPanelId::Left;
                if (display_mode == ModelAlignmentDisplayMode::OverlayRight)
                    return SplitViewPanelId::Right;
                return std::nullopt;
            }
            std::optional<std::array<Viewport, 2>> free_views;
            bool linked = false;
        };
        // Non-owning viewer-thread access; lifetime belongs to the modal operator.
        static ModelAlignmentOperator* active() { return active_; }
        const Session* session() const { return session_.get(); }
        // Project saves may run on the training worker. Only the immutable previous_*
        // fields are safe there; this lease keeps them alive through modal teardown.
        static std::shared_ptr<const Session> savedViewSession();
        static constexpr bool blocksSceneAction(const input::Action action) {
            return action == input::Action::DELETE_NODE || action == input::Action::PIE_MENU ||
                   action == input::Action::APPLY_CROP_BOX || action == input::Action::TOGGLE_SELECTION_CROP_FILTER;
        }
        PointPickState& pointState() { return point_state_; }
        const PointPickState& pointState() const { return point_state_; }
        bool canUndoPointEdit() const { return !edits_.empty(); }
        struct Pair {
            size_t slot;
            std::array<std::optional<size_t>, 2> endpoints;
            bool complete() const { return endpoints[0] && endpoints[1]; }
        };
        const std::vector<Pair>& pairs() const { return pair_edit_.pairs; }
        size_t completePairCount() const;
        size_t nextPointColorSlot(SplitViewPanelId panel) const;
        [[nodiscard]] const Pair* targetPair(SplitViewPanelId panel) const;
        void selectPair(size_t slot);
        struct PreviewFeedback {
            std::optional<int> focus;
            std::string summary;
        };
        const PreviewFeedback& feedback() const { return feedback_; }
        // Finds the alignment from the shapes of both models on a worker thread and opens the preview.
        // With three or more complete pairs it refines their fit instead of searching.
        void startAutoAlign(const SceneManager& manager);
        [[nodiscard]] std::optional<float> autoAlignProgress() const;
        [[nodiscard]] bool hasAutoFit() const { return auto_fit_.has_value(); }
        static bool canBegin(const core::Scene&, const core::SceneNode&, const core::SceneNode&);
        bool begin(Viewport&, const core::Scene&, const core::SceneNode&, const core::SceneNode&);
        void end();
        void setPreview(std::optional<glm::mat4>);
        bool canSwapRoles(const core::Scene&) const;
        ModelAlignmentState state() const;
        void swapRoles(const core::Scene&);
        void setDisplayMode(ModelAlignmentDisplayMode mode);
        void toggleCameraLink();
        void syncCamera(const Viewport&);
        // Frames world bounds in one alignment panel. An orthographic view keeps its projected
        // size when the camera moves back, so the panel zoom is fitted to the bounds as well.
        bool frameBounds(Viewport& viewport, const glm::vec3& bounds_min, const glm::vec3& bounds_max);

    private:
        friend class ModelAlignmentTest;
        static ModelAlignmentOperator* active_;
        PointPickState point_state_;
        PreviewFeedback feedback_;
        std::shared_ptr<Session> session_;
        static std::mutex published_session_mutex_;
        static std::weak_ptr<const Session> published_session_;
        void publishSavedView();
        struct PairEdit {
            std::vector<Pair> pairs;
            std::optional<size_t> target_slot;
        } pair_edit_;
        // Identity and content revision of both models, reference first.
        using ModelContent = std::array<core::Scene::CollisionSourceIdentity, 2>;
        [[nodiscard]] std::optional<ModelContent> modelContent(const core::Scene& scene) const;
        struct AutoFit {
            glm::mat4 transform;
            std::string summary;
            ModelContent content; // The models this fit was found for.
        };
        struct AutoJob;
        std::optional<AutoFit> auto_fit_;
        std::shared_ptr<AutoJob> auto_job_;
        // Stopped searches that may still be winding down. The viewer thread never waits for them while a
        // session is open; the destructor joins what is left.
        std::vector<std::shared_ptr<AutoJob>> retired_jobs_;
        // Takes the result of a search that has ended. False while there is none.
        bool collectAutoAlign(const core::Scene& scene);
        // Drops a fit that was found for other model content than the scene holds now.
        bool dropStaleAutoFit(OperatorContext& ctx);
        void showAutoFit(AutoFit fit);
        void stopAutoAlign();
        void dropAutoAlign();
        struct PointEdit {
            std::vector<glm::vec3> points;
            std::optional<int> selected;
            std::optional<SplitViewPanelId> panel;
            PairEdit pair;
        };
        std::vector<PointEdit> edits_;
        bool supportsPointEditing() const override { return true; }
        [[nodiscard]] bool cyclePair(SplitViewPanelId panel, int direction);
        const Pair* pairForPoint(size_t index) const;
        void pointSelected(size_t index) override;
        void pointsWillChange() override;
        void undoPointEdit();
        void pointsCleared() override {
            pair_edit_ = {};
            dropAutoAlign();
        }
        void appendPickedPoint(const PointSample&) override;
        void erasePickedPoint(size_t, bool) override;
        bool acceptsPointSample(const PointSample&, std::optional<int>) const override;
        bool applyPickedPoints(OperatorContext&, float) override;
        std::optional<OperatorResult> prepareModal(OperatorContext&) override;
        bool pointEditingBlocked() const override;
        void beforePointEdit(OperatorContext&) override;
        void handleToolUiAction(OperatorContext&, PointPickState::UiAction) override;
        OperatorResult handleToolAction(OperatorContext&, input::Action) override;
        std::optional<glm::mat4> computePairPreviewTransform() const;
        // The automatic fit until a point changes, the fit of the pairs otherwise.
        std::optional<glm::mat4> currentFit() const;
        bool updatePreview(OperatorContext&);
        void restorePreview(OperatorContext&);
        bool applyAlignment(OperatorContext&);
        void reportPairFitFailure() const;
        void publishPairPreviewFeedback(const glm::mat4&);
        void publishView();
    };
    inline const ModelAlignmentOperator::Session* modelAlignmentSession() {
        const auto* op = ModelAlignmentOperator::active();
        return op ? op->session() : nullptr;
    }
    [[nodiscard]] LFS_VIS_API std::optional<glm::dmat4> computePairAlignment(
        std::span<const glm::dvec3> source, std::span<const glm::dvec3> reference, bool adjust_scale);
} // namespace lfs::vis::op
