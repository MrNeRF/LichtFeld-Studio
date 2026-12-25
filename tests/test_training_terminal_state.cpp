/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/event_bridge/command_api.hpp"
#include "core/event_bridge/control_boundary.hpp"
#include "core/events.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "cuda_backend_test.hpp"
#include "training/trainer.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <limits>
#include <memory>
#include <vector>

namespace lfs::training {
    struct TrainerPausedProgressTestAccess {
        static void set_iteration(Trainer& trainer, const int iteration, const bool paused, const bool running = true) {
            trainer.current_iteration_.store(iteration);
            trainer.is_paused_.store(paused);
            trainer.is_running_.store(running);
        }

        static int snapshot_iteration(const Trainer& trainer) {
            return trainer.project_snapshot_iteration();
        }

        static void handle_controls(Trainer& trainer, const int iteration) {
            trainer.handle_control_requests(iteration, {});
        }

        static bool service_evaluation_controls(Trainer& trainer, const int iteration) {
            return trainer.service_evaluation_controls(iteration, {});
        }

        static bool stop_requested(const Trainer& trainer) {
            return trainer.stop_requested_.load();
        }

        static void set_stop_requested(Trainer& trainer, const bool stop_requested) {
            trainer.stop_requested_.store(stop_requested);
        }

        static void set_evaluation_active(Trainer& trainer, const bool active) {
            trainer.evaluation_active_.store(active);
        }
    };
} // namespace lfs::training

namespace {

    [[nodiscard]] std::shared_ptr<lfs::core::Camera> make_command_camera() {
        return std::make_shared<lfs::core::Camera>(
            lfs::core::Tensor::eye(3, lfs::core::Device::CPU),
            lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU),
            100.0f, 100.0f, 32.0f, 32.0f,
            lfs::core::Tensor(), lfs::core::Tensor(),
            lfs::core::CameraModelType::PINHOLE,
            "camera.png", std::filesystem::path{}, std::filesystem::path{},
            64, 64, 0);
    }

    class TrainingTerminalStateTest : public lfs::test::CudaBackendTest {
    protected:
        void SetUp() override {
            LFS_CUDA_BACKEND_OR_RETURN();
            const auto cameras = scene_.addGroup("Cameras");
            scene_.addCamera("camera.png", cameras, make_command_camera());
            trainer_ = std::make_unique<lfs::training::Trainer>(scene_);
            lfs::training::CommandCenter::instance().bind_state_events();
        }

        void TearDown() override {
            if (IsSkipped()) {
                return;
            }
            auto& command_center = lfs::training::CommandCenter::instance();
            command_center.clear_snapshot(command_center.snapshot().trainer);
            trainer_.reset();
        }

        lfs::core::Scene scene_;
        std::unique_ptr<lfs::training::Trainer> trainer_;
    };

    TEST_F(TrainingTerminalStateTest, PausedProgressMatchesCompletedSnapshotIteration) {
        using Access = lfs::training::TrainerPausedProgressTestAccess;
        for (const int upcoming : {1, 2, 1400, 30000}) {
            Access::set_iteration(*trainer_, upcoming, true);
            EXPECT_EQ(Access::snapshot_iteration(*trainer_), upcoming - 1);
            EXPECT_EQ(trainer_->get_progress_iteration(), upcoming - 1);
            EXPECT_EQ(trainer_->get_current_iteration(), upcoming);
        }
    }

    TEST_F(TrainingTerminalStateTest, UnpausedProgressAndSnapshotIterationStayUnchanged) {
        using Access = lfs::training::TrainerPausedProgressTestAccess;
        // Fresh, running, loaded checkpoint, and completed trainers keep their counter.
        for (const int iteration : {0, 1, 1399, 30000}) {
            Access::set_iteration(*trainer_, iteration, false);
            EXPECT_EQ(trainer_->get_progress_iteration(), iteration);
            EXPECT_EQ(trainer_->get_current_iteration(), iteration);
            EXPECT_EQ(Access::snapshot_iteration(*trainer_), iteration);
        }
        Access::set_iteration(*trainer_, 0, true);
        EXPECT_EQ(trainer_->get_progress_iteration(), 0);
        EXPECT_EQ(trainer_->get_current_iteration(), 0);
        EXPECT_EQ(Access::snapshot_iteration(*trainer_), 0);
        // A paused trainer without a worker has no upcoming step to subtract.
        Access::set_iteration(*trainer_, 1399, true, false);
        EXPECT_EQ(trainer_->get_progress_iteration(), 1399);
        EXPECT_EQ(trainer_->get_current_iteration(), 1399);
    }

    TEST_F(TrainingTerminalStateTest, PauseNotificationReportsCompletedStepAndResumeKeepsUpcomingStep) {
        using Access = lfs::training::TrainerPausedProgressTestAccess;
        Access::set_iteration(*trainer_, 1400, false);
        int paused_iteration = -1;
        trainer_->setOnPaused([&](const int iteration) { paused_iteration = iteration; });
        trainer_->request_pause();
        Access::handle_controls(*trainer_, 1400);
        ASSERT_TRUE(trainer_->is_paused());
        EXPECT_EQ(paused_iteration, 1399);
        EXPECT_EQ(trainer_->get_progress_iteration(), 1399);
        EXPECT_EQ(trainer_->get_current_iteration(), 1400);
        EXPECT_EQ(Access::snapshot_iteration(*trainer_), 1399);

        trainer_->request_resume();
        Access::handle_controls(*trainer_, 1400);
        EXPECT_FALSE(trainer_->is_paused());
        EXPECT_EQ(trainer_->get_progress_iteration(), 1400);
        EXPECT_EQ(trainer_->get_current_iteration(), 1400);
        EXPECT_EQ(Access::snapshot_iteration(*trainer_), 1400);
    }

    TEST_F(TrainingTerminalStateTest, PauseDuringEvaluationReportsTheCompletedStep) {
        using Access = lfs::training::TrainerPausedProgressTestAccess;
        Access::set_iteration(*trainer_, 400, false);
        Access::set_evaluation_active(*trainer_, true);
        int paused_iteration = -1;
        trainer_->setOnPaused([&](const int iteration) { paused_iteration = iteration; });

        trainer_->request_pause();
        Access::handle_controls(*trainer_, 400);
        ASSERT_TRUE(trainer_->is_paused());
        EXPECT_EQ(paused_iteration, 400);
        EXPECT_EQ(trainer_->get_progress_iteration(), 400);
        EXPECT_EQ(Access::snapshot_iteration(*trainer_), 400);

        trainer_->request_resume();
        Access::handle_controls(*trainer_, 400);
        EXPECT_FALSE(trainer_->is_paused());
        EXPECT_EQ(trainer_->get_progress_iteration(), 400);
        Access::set_evaluation_active(*trainer_, false);
    }

    TEST_F(TrainingTerminalStateTest, StopDuringPausedEvaluationCancelsAtBoundary) {
        using Access = lfs::training::TrainerPausedProgressTestAccess;
        Access::set_iteration(*trainer_, 400, false);
        Access::set_evaluation_active(*trainer_, true);

        trainer_->request_stop();
        EXPECT_FALSE(Access::service_evaluation_controls(*trainer_, 400));
        EXPECT_TRUE(Access::stop_requested(*trainer_));

        Access::set_stop_requested(*trainer_, false);
        trainer_->request_pause();
        Access::handle_controls(*trainer_, 400);
        ASSERT_TRUE(trainer_->is_paused());

        trainer_->request_stop();
        EXPECT_FALSE(Access::service_evaluation_controls(*trainer_, 400));
        EXPECT_TRUE(Access::stop_requested(*trainer_));
        Access::set_evaluation_active(*trainer_, false);
    }

    TEST_F(TrainingTerminalStateTest, UnregisterCancelsAlreadyPendingCallback) {
        auto& boundary = lfs::training::ControlBoundary::instance();
        boundary.clear_all();

        int calls = 0;
        const auto handle = boundary.register_callback(
            lfs::training::ControlHook::TrainingEnd,
            [&](const lfs::training::HookContext&) { ++calls; });
        ASSERT_NE(handle, 0U);

        boundary.notify(lfs::training::ControlHook::TrainingEnd, {});
        boundary.unregister_callback(lfs::training::ControlHook::TrainingEnd, handle);
        boundary.drain_callbacks();

        EXPECT_EQ(calls, 0);
        boundary.clear_all();
    }

    TEST_F(TrainingTerminalStateTest, TerminalSnapshotIsInvalidatedOnlyByOwningTrainer) {
        auto& command_center = lfs::training::CommandCenter::instance();
        auto* const trainer = trainer_.get();
        const lfs::training::HookContext context{
            .iteration = 17,
            .loss = 0.25f,
            .num_gaussians = 42,
            .trainer = trainer};

        command_center.update_snapshot(
            context, 100, false, true, false, lfs::training::TrainingPhase::SafeControl);
        command_center.clear_snapshot(nullptr);
        EXPECT_EQ(command_center.snapshot().trainer, trainer);

        command_center.clear_snapshot(trainer);
        const auto snapshot = command_center.snapshot();
        EXPECT_EQ(snapshot.trainer, nullptr);
        EXPECT_FALSE(snapshot.is_running);
        EXPECT_EQ(snapshot.phase, lfs::training::TrainingPhase::Idle);
        // The finished run stays readable (MCP training.get_state, scene/state).
        EXPECT_EQ(snapshot.iteration, 17);
        EXPECT_EQ(snapshot.max_iterations, 100);
        EXPECT_EQ(snapshot.num_gaussians, 42u);
        EXPECT_FLOAT_EQ(snapshot.loss, 0.25f);

        command_center.reset_snapshot();
        EXPECT_EQ(command_center.snapshot().iteration, 0);
        EXPECT_EQ(command_center.snapshot().num_gaussians, 0u);
    }

    TEST_F(TrainingTerminalStateTest, ModelCommandsQueueWithoutDereferencingCallerThreadSnapshot) {
        auto& command_center = lfs::training::CommandCenter::instance();
        auto* const trainer = trainer_.get();
        const lfs::training::HookContext context{.trainer = trainer};
        command_center.update_snapshot(
            context, 100, false, true, false, lfs::training::TrainingPhase::SafeControl);

        lfs::training::Command command{
            .target = lfs::training::CommandTarget::Model,
            .op = "scale_attribute",
            .selection = {.kind = lfs::training::SelectionKind::All},
            .args = {{"attribute", std::string("means")}, {"factor", 2.0}}};

        EXPECT_TRUE(command_center.execute(command));
        command_center.clear_snapshot(trainer);
    }

    TEST_F(TrainingTerminalStateTest, QueuedCommandsRejectInvalidArgumentsSynchronously) {
        auto& command_center = lfs::training::CommandCenter::instance();
        auto* const trainer = trainer_.get();
        const lfs::training::HookContext context{.trainer = trainer};
        command_center.update_snapshot(
            context, 100, false, true, false, lfs::training::TrainingPhase::Forward);

        lfs::training::Command command{
            .target = lfs::training::CommandTarget::Optimizer,
            .op = "set_lr",
            .selection = {.kind = lfs::training::SelectionKind::All},
            .args = {{"value", std::numeric_limits<double>::quiet_NaN()}}};

        const auto result = command_center.execute(command);
        ASSERT_FALSE(result);
        EXPECT_NE(result.error().find("Non-finite"), std::string::npos);

        for (const double lr : {0.0, -1e-3, 1e6}) {
            command.args = {{"value", lr}};
            const auto rejected = command_center.execute(command);
            ASSERT_FALSE(rejected) << "set_lr accepted " << lr;
            EXPECT_NE(rejected.error().find("'value'"), std::string::npos) << rejected.error();
        }
        command.op = "scale_lr";
        command.args = {{"factor", 0.0}};
        EXPECT_FALSE(command_center.execute(command)) << "scale_lr accepted a zero factor";
        command_center.clear_snapshot(trainer);
    }

    TEST_F(TrainingTerminalStateTest, APauseOfThePerDayColorsEndsWithTheirResumeAndWithTheDays) {
        using lfs::training::CommandCenter;
        auto& command_center = CommandCenter::instance();
        std::vector<CommandCenter::SessionControl> controls;
        command_center.begin_session_colors(
            [&](const CommandCenter::SessionControl control) { controls.push_back(control); });
        struct EndDays {
            CommandCenter& center;
            ~EndDays() { center.end_session_colors(); }
        } end_days{command_center};
        // As TrainerManager::pauseTraining pauses a day and tells the panel.
        const auto pause_day = [&] {
            ASSERT_TRUE(command_center.control_session_colors(CommandCenter::SessionControl::Pause));
            lfs::core::events::state::TrainingPaused{.iteration = 1500}.emit();
            ASSERT_TRUE(command_center.snapshot().is_paused);
        };

        pause_day();
        ASSERT_TRUE(command_center.control_session_colors(CommandCenter::SessionControl::Resume));
        EXPECT_FALSE(command_center.snapshot().is_paused) << "A resumed day still reads as paused";

        pause_day();
        command_center.end_session_colors();
        EXPECT_FALSE(command_center.snapshot().is_paused) << "After days that ended paused, the run still reads as paused";
        EXPECT_EQ(controls.size(), 3u);
    }

    TEST_F(TrainingTerminalStateTest, TrainingPausedSeedsSnapshotIterationAndPaused) {
        auto& command_center = lfs::training::CommandCenter::instance();
        command_center.clear_snapshot(command_center.snapshot().trainer);

        lfs::core::events::state::TrainingPaused{.iteration = 8200}.emit();

        const auto snapshot = command_center.snapshot();
        EXPECT_EQ(snapshot.iteration, 8200);
        EXPECT_TRUE(snapshot.is_paused);
        EXPECT_FALSE(snapshot.is_running);
    }

} // namespace
