/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/argument_parser.hpp"
#include "python_runtime_api.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace lfs::python {

    struct HeadlessPortalSyncConfig {
        std::filesystem::path wal_path;
        std::string training_id;
        std::string training_title;
        std::string run_name;
        std::string run_uuid;
        std::string origin_project_uuid;
        std::string dataset_fingerprint;
        std::string resume_mode;
        bool explicit_training_title = false;
    };

    LFS_PYTHON_RUNTIME_API int run_portal_command(const lfs::core::args::PortalMode& mode);

    // Resolves or creates a Portal Training UUID once for batch-train parent coordinators.
    // Returns std::nullopt on offline/auth/gating failures so training is never blocked.
    LFS_PYTHON_RUNTIME_API std::optional<std::string> resolve_portal_batch_training(
        const std::string& training_hint,
        const std::string& fallback_title,
        const std::string& origin_project_uuid = {},
        const std::string& dataset_fingerprint = {});

    // Starts/stops a background Portal WAL sync worker for headless training.
    // Strictly failure-isolated: network/auth/quota errors never fail training.
    LFS_PYTHON_RUNTIME_API bool start_headless_portal_sync(const HeadlessPortalSyncConfig& config);
    LFS_PYTHON_RUNTIME_API void stop_headless_portal_sync(std::string_view final_status = "completed",
                                                          double timeout_seconds = 15.0);

} // namespace lfs::python
