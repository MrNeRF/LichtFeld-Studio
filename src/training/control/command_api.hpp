/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "control_boundary.hpp"
#include "core/tensor.hpp"
#include "training/training_snapshot_service.hpp"

#include <atomic>
#include <cstddef>
#include <expected>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace lfs::core {
    class SplatData;
} // namespace lfs::core

namespace lfs::training {

    enum class CommandTarget { Model,
                               Optimizer,
                               Session };

    enum class SelectionKind { All,
                               Range,
                               Indices };

    struct Selection {
        SelectionKind kind = SelectionKind::All;
        int64_t start = 0;
        int64_t end = 0; // exclusive
        std::vector<int64_t> indices;
    };

    enum class TrainingPhase {
        Idle,
        IterationStart,
        Forward,
        Backward,
        OptimizerStep,
        SafeControl
    };

    enum class ArgType { Int,
                         Float,
                         Bool,
                         String,
                         IntList,
                         FloatList };

    using ArgValue = std::variant<int64_t, double, bool, std::string, std::vector<int64_t>, std::vector<double>>;

    struct ArgSpec {
        std::string name;
        ArgType type;
        bool required = true;
        std::optional<std::string> description;
        std::optional<double> exclusive_minimum;
        std::optional<double> maximum;
    };

    struct OperationInfo {
        std::string name;
        CommandTarget target;
        std::vector<SelectionKind> selectors;
        std::vector<ArgSpec> args;
        std::string description;
    };

    struct MutableFieldInfo {
        std::string name;
        CommandTarget target;
        std::string shape;
        std::string description;
        bool writable = true;
    };

    struct Command {
        CommandTarget target;
        std::string op;
        Selection selection;
        std::unordered_map<std::string, ArgValue> args;
    };

    struct TrainingSnapshot {
        int iteration = 0;
        int max_iterations = 0;
        float loss = 0.0f;
        std::size_t num_gaussians = 0;
        bool is_refining = false;
        bool is_paused = false;
        bool is_running = false;
        bool stop_requested = false;
        TrainingPhase phase = TrainingPhase::Idle;
        Trainer* trainer = nullptr; // non-owning
        std::string strategy;
        bool session_hydrated = true;
        TrainingSnapshotServiceMetrics project_snapshot;
        std::string project_snapshot_path;
        std::string project_snapshot_writer_error;
        double project_snapshot_pre_step_mean_ms = 0.0;
        double project_snapshot_post_step_mean_ms = 0.0;
        double project_snapshot_step_regression_percent = 0.0;
        int project_snapshot_pre_step_first_iteration = 0;
        int project_snapshot_pre_step_last_iteration = 0;
        std::size_t project_snapshot_pre_step_samples = 0;
        int project_snapshot_post_step_first_iteration = 0;
        int project_snapshot_post_step_last_iteration = 0;
        std::size_t project_snapshot_post_step_samples = 0;
        bool project_snapshot_step_regression_gate_evaluated = false;
        bool project_snapshot_step_regression_within_gate = false;
        bool project_snapshot_writer_in_flight = false;
    };

    struct LossHistoryPoint {
        int iteration;
        float loss;
    };

    // Stateless helper shared by training consumers; no DLL-owned state.
    inline core::Tensor expand_row_mask(const core::Tensor& row_mask, const core::TensorShape& target_shape) {
        if (row_mask.shape().rank() == 0 || target_shape.rank() == 0) {
            return row_mask;
        }
        if (row_mask.shape().rank() == 1 && target_shape.rank() > 1) {
            std::vector<size_t> dims(target_shape.rank(), 1);
            dims[0] = row_mask.shape()[0];
            return row_mask.reshape(core::TensorShape{dims}).expand(target_shape);
        }
        return row_mask;
    }

    class CommandCenter {
    public:
        static LFS_BRIDGE_API CommandCenter& instance();

        void set_phase(TrainingPhase phase);

        void update_snapshot(const HookContext& ctx, int max_iterations, bool is_paused, bool is_running, bool stop_requested, TrainingPhase phase);
        void overlay_stored_session(std::string strategy, bool hydrated);
        LFS_BRIDGE_API void bind_state_events();
        void clear_snapshot(const Trainer* trainer);
        // Drop trainer-owned snapshot fields after teardown (no trainer loaded).
        void reset_snapshot();

        [[nodiscard]] TrainingSnapshot snapshot() const;
        [[nodiscard]] std::vector<LossHistoryPoint> loss_history() const;
        void clear_loss_history();
        void replace_loss_history(
            std::vector<LossHistoryPoint> history);

        std::expected<void, std::string> execute(const Command& cmd);

        void drain_enqueued(TrainingSnapshot& view);
        [[nodiscard]] std::size_t queued_command_count() const;

        enum class SessionControl { Pause,
                                    Resume,
                                    Stop };
        // Between begin and end, per-day colors train after the main run. request_stop ends them through `control`;
        // other commands are refused, since the run they were meant for has ended. The application pauses and
        // resumes the day with control_session_colors, beside its own training state. Since no step of the ended
        // run updates the snapshot any more, a resume and the end of the days clear the snapshot's pause themselves.
        void begin_session_colors(std::function<void(SessionControl)> control);
        void end_session_colors();
        // Acts on the per-day colors in training; false when none train.
        bool control_session_colors(SessionControl control);

        std::vector<OperationInfo> operations(std::optional<CommandTarget> target = std::nullopt) const;
        std::vector<MutableFieldInfo> mutables(std::optional<CommandTarget> target = std::nullopt) const;

    private:
        CommandCenter();

        std::expected<void, std::string> exec_model(const Command& cmd, TrainingSnapshot& view);
        std::expected<void, std::string> exec_optimizer(const Command& cmd, TrainingSnapshot& view);
        std::expected<void, std::string> exec_session(const Command& cmd, TrainingSnapshot& view);

        // Helpers
        static std::expected<core::Tensor, std::string> build_row_mask(const Selection& sel, std::size_t rows, core::Device device);
        static std::expected<void, std::string> apply_set(core::Tensor& tensor, const core::Tensor& mask_rows, const ArgValue& value);
        static std::expected<void, std::string> apply_scale(core::Tensor& tensor, const core::Tensor& mask_rows, double factor);
        static std::expected<void, std::string> apply_clamp(core::Tensor& tensor, const core::Tensor& mask_rows, const std::optional<double>& minv, const std::optional<double>& maxv);

        static std::expected<core::Tensor*, std::string> resolve_attribute(lfs::core::SplatData& model, const std::string& name, size_t& row_dim_out);

        void reset_snapshot_locked();

        // Registry
        std::vector<OperationInfo> ops_;
        std::vector<MutableFieldInfo> mutable_fields_;

        std::vector<Command> pending_commands_;

        mutable std::mutex mutex_;
        TrainingSnapshot snapshot_{};
        std::atomic<TrainingPhase> phase_{TrainingPhase::Idle};
        std::vector<LossHistoryPoint> loss_history_;
        int last_recorded_iteration_ = -1;
        std::optional<std::size_t> training_paused_handler_id_;
        // Held while `session_colors_control_` runs, so end_session_colors waits for a control in flight. Taken
        // before mutex_, never after it.
        std::mutex session_colors_mutex_;
        std::function<void(SessionControl)> session_colors_control_;
    };

} // namespace lfs::training
