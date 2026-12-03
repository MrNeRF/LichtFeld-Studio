/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "gui/rmlui/rml_tooltip.hpp"

#include "core/modal_request.hpp"
#include "gui/rmlui/rml_input_utils.hpp"
#include "gui/rmlui/rmlui_manager.hpp"

#include <RmlUi/Core/EventListener.h>
#include <chrono>
#include <core/export.hpp>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace Rml {
    class Context;
    class Element;
    class ElementDocument;
} // namespace Rml

namespace lfs::vis {
    class SequencerFrameDemandTest;
    class VisualizerImplResetTest_RecoveryDeclineKeepsSidecarSuppressesRepeatAndExplicitSaveDeletesIt_Test;
    class VisualizerImplResetTest_NewProjectClearsRecoveryPromptPendingSoNextOpenProceeds_Test;
    class VisualizerImplResetTest_RecoveredPublishUsesRecoveredCommitKind_Test;
    class VisualizerImplResetTest_RecoveredProjectSwitchDeletesTempOnlyAfterReplacement_Test;
    class VisualizerImplResetTest_FailedNewProjectKeepsRecoveredSessionTemp_Test;
    class VisualizerImplResetTest_RecoveredCloseDeletesTempAfterDocumentTeardown_Test;
    class VisualizerImplResetTest_StartupOffersRecoveryAfterUncleanShutdown_Test;
    class VisualizerImplResetTest_StartupWithCleanLastSessionLeavesBlankSession_Test;
    class VisualizerImplResetTest_RecoveryDismissalPersistsAndNewerCandidateIsOffered_Test;
    class VisualizerImplResetTest_RecoverThenCleanQuitDoesNotReoffer_Test;
    class VisualizerImplResetTest_RecoverThenDiscardExitRemovesMasterSidecar_Test;
    class VisualizerImplResetTest_RecoverThenCrashStillOffersRecovery_Test;
    class VisualizerImplResetTest_RecoverThenAutosaveEditsForNextRecovery_Test;
    class VisualizerImplResetTest_StartupOffersScratchRecoveryAsUntitled_Test;
    class VisualizerImplResetTest_StartupSweepsEmptyScratchAndDoesNotOffer_Test;
    class VisualizerImplResetTest_RecoverTempWithSidecarThenDiscardExitLeavesNoTempFiles_Test;
    class VisualizerImplResetTest_RecoverLegacyScratchThenSaveAsRemovesLegacyFile_Test;
    class VisualizerImplResetTest_ModalOverlayQueuedRequestDoesNotAnimateActiveModal_Test;
} // namespace lfs::vis
namespace lfs::vis::gui {

    class RmlUIManager;
    class ModalFormBehaviorTest;
    class SequencerExportWorkflowTest;
    struct PanelInputState;

    struct LFS_VIS_API ModalSnapshot {
        std::string title;
        std::string body_text;
        std::vector<std::string> button_labels;
        std::vector<bool> button_enabled;
        bool has_input = false;
    };

    class LFS_VIS_API RmlModalOverlay {
    public:
        explicit RmlModalOverlay(RmlUIManager* rml_manager);
        ~RmlModalOverlay();

        RmlModalOverlay(const RmlModalOverlay&) = delete;
        RmlModalOverlay& operator=(const RmlModalOverlay&) = delete;

        void enqueue(lfs::core::ModalRequest request);
        void activatePending();
        void processInput(const PanelInputState& input);
        void render(int screen_w, int screen_h);
        void releaseRendererResources();
        void reloadResources();
        void preload();

        [[nodiscard]] bool isOpen() const;
        [[nodiscard]] std::optional<ModalSnapshot> current() const;
        [[nodiscard]] std::size_t pending_count() const;
        bool dismiss(const std::string& button_label);
        bool updateForm(const std::string& key, const std::optional<std::string>& body_rml,
                        const std::vector<lfs::core::ModalButtonSpec>& buttons);
        bool setFormValues(const std::string& key, const std::unordered_map<std::string, std::string>& values);
        [[nodiscard]] bool hasPendingRequest() const;
        [[nodiscard]] bool hasPendingRenderWork() const;
        [[nodiscard]] bool needsAnimationFrame() const;
        [[nodiscard]] std::optional<double> secondsUntilNextUpdate() const;
        [[nodiscard]] std::string animationDemandDescription() const;

    private:
        friend class ModalFormBehaviorTest;
        friend class SequencerExportWorkflowTest;
        friend class lfs::vis::SequencerFrameDemandTest;
        friend class lfs::vis::VisualizerImplResetTest_RecoveryDeclineKeepsSidecarSuppressesRepeatAndExplicitSaveDeletesIt_Test;
        friend class lfs::vis::VisualizerImplResetTest_NewProjectClearsRecoveryPromptPendingSoNextOpenProceeds_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoveredPublishUsesRecoveredCommitKind_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoveredProjectSwitchDeletesTempOnlyAfterReplacement_Test;
        friend class lfs::vis::VisualizerImplResetTest_FailedNewProjectKeepsRecoveredSessionTemp_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoveredCloseDeletesTempAfterDocumentTeardown_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupOffersRecoveryAfterUncleanShutdown_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupWithCleanLastSessionLeavesBlankSession_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoveryDismissalPersistsAndNewerCandidateIsOffered_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverThenCleanQuitDoesNotReoffer_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverThenDiscardExitRemovesMasterSidecar_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverThenCrashStillOffersRecovery_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverThenAutosaveEditsForNextRecovery_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupOffersScratchRecoveryAsUntitled_Test;
        friend class lfs::vis::VisualizerImplResetTest_StartupSweepsEmptyScratchAndDoesNotOffer_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverTempWithSidecarThenDiscardExitLeavesNoTempFiles_Test;
        friend class lfs::vis::VisualizerImplResetTest_RecoverLegacyScratchThenSaveAsRemovesLegacyFile_Test;
        friend class lfs::vis::VisualizerImplResetTest_ModalOverlayQueuedRequestDoesNotAnimateActiveModal_Test;
        void initContext();
        bool syncTheme();
        void cacheElements();

        void showNext();
        void applyFormUpdate(const std::optional<std::string>& body_rml,
                             const std::vector<lfs::core::ModalButtonSpec>& buttons);
        void flushPendingActions();
        void updateButtons(const std::vector<lfs::core::ModalButtonSpec>& buttons);
        bool dismissFirstEnabledButton();
        void bindTextInputRevert();
        void resetTooltip();
        void cancel();
        lfs::core::ModalResult collectFormValues() const;

        struct OverlayEventListener : Rml::EventListener {
            RmlModalOverlay* overlay = nullptr;
            void ProcessEvent(Rml::Event& event) override;
        };

        struct DispatchScope {
            explicit DispatchScope(RmlModalOverlay& overlay, bool flush = true);
            ~DispatchScope();
            RmlModalOverlay& overlay;
            bool flush;
        };

        struct PendingAction {
            enum class Kind { Update,
                              Dismiss,
                              Cancel } kind;
            std::optional<std::string> body_rml;
            std::vector<lfs::core::ModalButtonSpec> buttons;
            std::string button_label;
        };

        std::deque<PendingAction> pending_actions_;
        int dispatch_depth_ = 0;
        bool flushing_actions_ = false;
        bool close_pending_ = false;

        RmlUIManager* rml_manager_;
        OverlayEventListener listener_;
        bool setting_form_values_ = false;
        rml_input::TextInputEscapeRevertController text_input_revert_;

        Rml::Context* rml_context_ = nullptr;
        Rml::ElementDocument* document_ = nullptr;

        Rml::Element* el_backdrop_ = nullptr;
        Rml::Element* el_dialog_ = nullptr;
        Rml::Element* el_title_ = nullptr;
        Rml::Element* el_form_ = nullptr;
        Rml::Element* el_content_ = nullptr;
        Rml::Element* el_input_row_ = nullptr;
        Rml::Element* el_input_ = nullptr;
        Rml::Element* el_button_row_ = nullptr;

        bool elements_cached_ = false;

        mutable std::mutex queue_mutex_;
        std::deque<lfs::core::ModalRequest> queue_;
        std::optional<lfs::core::ModalRequest> active_;

        std::string base_rcss_;
        std::size_t last_theme_signature_ = 0;
        bool has_theme_signature_ = false;
        int width_ = 0;
        int height_ = 0;
        CachedVulkanContextRender direct_cache_;
        RmlTooltipController tooltip_;
        Rml::Element* tooltip_suppressed_target_ = nullptr;
        bool render_needed_ = true;
        std::optional<std::chrono::steady_clock::time_point> next_update_at_;
        bool dialog_position_valid_ = false;
        float last_dialog_left_ = 0.0f;
        float last_dialog_top_ = 0.0f;
        bool last_mouse_valid_ = false;
        int last_mouse_x_ = 0;
        int last_mouse_y_ = 0;
    };

} // namespace lfs::vis::gui
