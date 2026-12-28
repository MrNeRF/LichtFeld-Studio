/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_telemetry.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "training/telemetry_sink.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <cmath>
#include <nlohmann/json.hpp>

namespace nb = nanobind;

namespace lfs::python {

    namespace {

        nlohmann::json py_to_json(const nb::handle obj, const int depth = 0) {
            if (depth > 8 || obj.is_none()) {
                return nullptr;
            }
            if (nb::isinstance<nb::bool_>(obj)) {
                return nb::cast<bool>(obj);
            }
            if (nb::isinstance<nb::int_>(obj)) {
                return nb::cast<std::int64_t>(obj);
            }
            if (nb::isinstance<nb::float_>(obj)) {
                const double val = nb::cast<double>(obj);
                return std::isfinite(val) ? nlohmann::json(val) : nlohmann::json(nullptr);
            }
            if (nb::isinstance<nb::str>(obj)) {
                return nb::cast<std::string>(obj);
            }
            if (nb::isinstance<nb::dict>(obj)) {
                nlohmann::json out = nlohmann::json::object();
                for (auto [k, v] : nb::borrow<nb::dict>(obj)) {
                    out[nb::cast<std::string>(nb::str(k))] = py_to_json(v, depth + 1);
                }
                return out;
            }
            if (nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj)) {
                nlohmann::json out = nlohmann::json::array();
                for (auto item : obj) {
                    out.push_back(py_to_json(item, depth + 1));
                }
                return out;
            }
            return nb::cast<std::string>(nb::str(obj));
        }

    } // namespace

    void register_telemetry(nb::module_& m) {
        m.def(
            "log_scalar",
            [](const std::string& tag, const double value, const std::optional<int> step) -> bool {
                auto sink = lfs::training::get_active_telemetry_sink();
                if (!sink || tag.empty() || !std::isfinite(value)) {
                    return false;
                }
                const int resolved_step = step ? *step : sink->snapshot().last_step;
                return sink->record_scalar(tag, resolved_step, value);
            },
            nb::arg("tag"),
            nb::arg("value"),
            nb::arg("step") = nb::none(),
            "Log a custom scalar metric into the active training telemetry WAL (and Portal if enabled).");

        m.def(
            "log_event",
            [](const std::string& kind,
               const std::string& label,
               const std::optional<int> step,
               const std::string& severity,
               const std::optional<nb::dict> metadata) -> bool {
                auto sink = lfs::training::get_active_telemetry_sink();
                if (!sink || kind.empty()) {
                    return false;
                }
                const int resolved_step = step ? *step : sink->snapshot().last_step;
                nlohmann::json meta = metadata ? py_to_json(*metadata) : nlohmann::json::object();
                return sink->record_event(resolved_step, kind, label.empty() ? kind : label, severity, std::move(meta));
            },
            nb::arg("kind"),
            nb::arg("label") = "",
            nb::arg("step") = nb::none(),
            nb::arg("severity") = "milestone",
            nb::arg("metadata") = nb::none(),
            "Log a discrete timeline event annotation into the active training telemetry WAL.");

        m.def(
            "log_image",
            [](const std::string& tag,
               const std::string& path,
               const std::optional<int> step,
               const std::string& camera_name) -> bool {
                auto sink = lfs::training::get_active_telemetry_sink();
                if (!sink || tag.empty() || path.empty()) {
                    return false;
                }
                const auto file_path = lfs::core::native_fs::display_path(lfs::core::utf8_to_path(path));
                const int resolved_step = step ? *step : sink->snapshot().last_step;
                return sink->record_media("custom", resolved_step, camera_name, tag, file_path);
            },
            nb::arg("tag"),
            nb::arg("path"),
            nb::arg("step") = nb::none(),
            nb::arg("camera_name") = "",
            "Log an image file (PNG/WebP/JPEG) into the active training telemetry WAL for Portal Training Board upload.");

        m.def(
            "log_hparams",
            [](const nb::dict& hparams) -> bool {
                auto sink = lfs::training::get_active_telemetry_sink();
                if (!sink) {
                    return false;
                }
                nlohmann::json patch = py_to_json(hparams);
                if (!patch.is_object() || patch.empty()) {
                    return false;
                }
                return sink->record_hparams_patch(std::move(patch));
            },
            nb::arg("hparams"),
            "Merge custom hyperparameters into the active training run metadata.");

        m.def(
            "enable_telemetry_recording",
            [] {
                auto sink = lfs::training::get_active_telemetry_sink();
                return sink && sink->activate_recording();
            },
            nb::call_guard<nb::gil_scoped_release>(),
            "Start recording the active training telemetry WAL.");

        m.def(
            "get_telemetry_state",
            []() -> nb::dict {
                nb::dict out;
                auto sink = lfs::training::get_active_telemetry_sink();
                const auto snap = sink ? sink->snapshot() : lfs::training::TelemetrySinkSnapshot{};
                out["active"] = snap.active;
                out["recording"] = snap.recording;
                out["wal_path"] = snap.wal_path;
                out["media_dir"] = snap.media_dir;
                out["output_dir"] = snap.output_dir;
                out["run_uuid"] = snap.run_uuid;
                out["origin_project_uuid"] = snap.origin_project_uuid;
                out["origin_commit_uuid"] = snap.origin_commit_uuid;
                out["dataset_fingerprint"] = snap.dataset_fingerprint;
                out["run_name"] = snap.run_name;
                out["training_title"] = snap.training_title;
                out["dataset_name"] = snap.dataset_name;
                out["last_step"] = snap.last_step;
                out["records_written"] = snap.records_written;
                out["dropped_records"] = snap.dropped_records;
                return out;
            },
            "Return status and paths of the active training telemetry sink (WAL, capture fingerprint, project UUID).");
    }

} // namespace lfs::python
