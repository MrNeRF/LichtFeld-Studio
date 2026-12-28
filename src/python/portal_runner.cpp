/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "portal_runner.hpp"
#include "gil.hpp"
#include "runner.hpp"

#include <core/logger.hpp>
#include <core/path_utils.hpp>
#include <memory>
#include <print>
#include <type_traits>

namespace lfs::python {
    namespace {
        using PyRef = std::unique_ptr<PyObject, decltype(&Py_DecRef)>;

        template <typename T, typename... Args>
        std::optional<T> call_portal(const char* name, const char* format, Args... values) {
            if (!ensure_initialized()) {
                LOG_WARN("Portal {}: embedded Python unavailable", name);
                return std::nullopt;
            }
            const GilAcquire gil;
            const PyRef module(PyImport_ImportModule("lfs_plugins.training_sync"), Py_DecRef);
            const PyRef func(module ? PyObject_GetAttrString(module.get(), name) : nullptr, Py_DecRef);
            const PyRef args(func ? PyTuple_New(0) : nullptr, Py_DecRef);
            const PyRef kwargs(args ? Py_BuildValue(format, values...) : nullptr, Py_DecRef);
            const PyRef result(kwargs ? PyObject_Call(func.get(), args.get(), kwargs.get()) : nullptr, Py_DecRef);
            if (result) {
                if constexpr (std::is_same_v<T, std::string>) {
                    if (result.get() == Py_None)
                        return std::nullopt;
                    if (const char* id = PyUnicode_AsUTF8(result.get()); id && *id)
                        return std::string(id);
                } else if constexpr (std::is_same_v<T, bool>) {
                    if (PyBool_Check(result.get()))
                        return result.get() == Py_True;
                } else {
                    const long code = PyLong_AsLong(result.get());
                    if (!PyErr_Occurred())
                        return static_cast<int>(code);
                }
            }
            LOG_WARN("Portal {}: {}", name, PyErr_Occurred() ? extract_python_error() : "invalid result");
            return std::nullopt;
        }
    } // namespace

    int run_portal_command(const lfs::core::args::PortalMode& mode) {
        if (mode.action == lfs::core::args::PortalMode::Action::SYNC_RUN) {
            return call_portal<int>("cli_sync_run", "{s:s,s:s,s:s,s:s}",
                                    "path", lfs::core::path_to_utf8(mode.path).c_str(), "training", mode.training.c_str(),
                                    "run_name", mode.run_name.c_str(), "fmt", mode.format.c_str())
                .value_or(1);
        }
        const auto id = call_portal<std::string>("cli_resolve_training", "{s:s,s:s,s:s}",
                                                 "training", mode.training.c_str(), "origin_project_uuid", mode.origin_project_uuid.c_str(),
                                                 "dataset_fingerprint", mode.dataset_fingerprint.c_str());
        if (!id)
            return 1;
        std::println("{}", *id);
        return 0;
    }

    std::optional<std::string> resolve_portal_batch_training(
        const std::string& hint, const std::string& title, const std::string& project, const std::string& fingerprint) {
        return call_portal<std::string>("resolve_batch_training", "{s:s,s:s,s:s,s:s}",
                                        "training", hint.c_str(), "fallback_title", title.c_str(),
                                        "origin_project_uuid", project.c_str(), "dataset_fingerprint", fingerprint.c_str());
    }

    bool start_headless_portal_sync(const HeadlessPortalSyncConfig& config) {
        return call_portal<bool>("start_headless_sync", "{s:s,s:s,s:s,s:s,s:s,s:s,s:s,s:s,s:O}",
                                 "wal_path", lfs::core::path_to_utf8(config.wal_path).c_str(),
                                 "training_id", config.training_id.c_str(), "training_title", config.training_title.c_str(),
                                 "run_name", config.run_name.c_str(), "run_uuid", config.run_uuid.c_str(),
                                 "origin_project_uuid", config.origin_project_uuid.c_str(),
                                 "dataset_fingerprint", config.dataset_fingerprint.c_str(), "resume_mode", config.resume_mode.c_str(),
                                 "explicit_training_title", config.explicit_training_title ? Py_True : Py_False)
            .value_or(false);
    }

    void stop_headless_portal_sync(const std::string_view final_status, const double timeout_seconds) {
        if (init_state().state != PyInitState::Ready)
            return;
        if (!call_portal<bool>("finish_headless_sync", "{s:s,s:d}", "final_status", std::string(final_status).c_str(),
                               "timeout", timeout_seconds)
                 .value_or(false))
            LOG_WARN("Portal sync did not drain. Unsent telemetry remains on disk.");
    }
} // namespace lfs::python
