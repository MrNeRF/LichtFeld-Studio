/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/scene.hpp"
#include "visualizer/core/parameter_manager.hpp"

#include <filesystem>
#include <mutex>
#include <optional>
#include <span>
#include <string>

namespace lfs::vis {

    class LFS_VIS_API AutoSchedulePolicy {
    public:
        enum class Outcome : uint8_t {
            Skipped,
            Unchanged,
            Applied,
            Failed,
            Stale,
        };

        struct Result {
            Outcome outcome = Outcome::Skipped;
            std::string error;
            bool observable_state_changed = false;

            [[nodiscard]] bool failed() const noexcept { return outcome == Outcome::Failed; }
            [[nodiscard]] bool applied() const noexcept { return outcome == Outcome::Applied; }
        };

        struct PrepareOptions {
            bool eligible = false;
            bool temporal = false;
            bool resume_manual = false;
            bool force = false;
            bool mask_will_change = false;
            std::span<const core::Scene::CameraTrainingFlag> mask_overrides;
        };

        class Prepared {
        public:
            [[nodiscard]] Outcome outcome() const noexcept { return outcome_; }
            [[nodiscard]] const std::string& error() const noexcept { return error_; }

        private:
            friend class AutoSchedulePolicy;

            struct Marker {
                bool temporal = false;
                bool undistort = false;
                size_t static_count = 0;
                std::string strategy;
                std::uint64_t camera_list_generation = 0;
                std::uint64_t camera_training_generation = 0;
                std::uint64_t schedule_revision = 0;
                bool generation_tracked = false;

                friend bool operator==(const Marker&, const Marker&) = default;
            };

            Outcome outcome_ = Outcome::Skipped;
            std::string error_;
            std::optional<ParameterManager::PreparedAutoScale> parameters_;
            Marker marker_;
            std::uint64_t policy_revision_ = 0;
            std::uint64_t param_serial_ = 0;
            bool marker_only_ = false;
            bool clear_static_manual_override_ = false;
        };

        [[nodiscard]] Prepared prepare(ParameterManager& parameters, const core::Scene& scene,
                                       const PrepareOptions& options);
        [[nodiscard]] Prepared prepareForCount(ParameterManager& parameters, size_t image_count,
                                               const PrepareOptions& options);
        [[nodiscard]] Result commit(ParameterManager& parameters, Prepared prepared);
        [[nodiscard]] Result recordFailure(Prepared prepared);

        void bindDataset(const std::filesystem::path& path);
        void clearSession();
        void invalidateMarker();
        void syncMarkerToRestoredSchedule(const ParameterManager& parameters,
                                          const core::Scene& scene, bool temporal);

        [[nodiscard]] bool locked() const;
        void setLocked(bool locked);
        [[nodiscard]] bool staticManualOverride() const;
        void setStaticManualOverride(bool manual);
        void clearStaticManualOverrideAndMarker();
        [[nodiscard]] std::string unresolvedError() const;
        [[nodiscard]] bool clearUnresolvedError();
        [[nodiscard]] bool clearUnresolvedErrorIfObsolete(bool manual_mode, bool manual_valid);
        [[nodiscard]] std::uint64_t generation() const;
        [[nodiscard]] bool shouldRelock(bool locked, bool temporal_manual) const;
        void finishRelock();

        void suspend();
        [[nodiscard]] bool resume();

    private:
        struct UnresolvedError {
            std::string message;
            std::uint64_t param_serial = 0;
            bool automatic = true;
        };

        void bindDatasetLocked(const std::filesystem::path& path);

        mutable std::mutex mutex_;
        bool locked_ = true;
        bool static_manual_override_ = false;
        std::optional<Prepared::Marker> marker_;
        std::filesystem::path marker_dataset_;
        std::optional<UnresolvedError> unresolved_error_;
        std::uint32_t suspension_depth_ = 0;
        bool reconciliation_pending_ = false;
        std::uint64_t revision_ = 0;
    };

} // namespace lfs::vis
