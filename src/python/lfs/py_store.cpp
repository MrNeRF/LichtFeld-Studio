/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_store.hpp"

#include "core/logger.hpp"
#include "py_error.hpp"
#include "python/gil.hpp"
#include "visualizer/app_store.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace nb = nanobind;

namespace lfs::python {

    namespace {
        struct PyStoreSubscription {
            nb::object callback;
            lfs::core::reactive::SubscriptionToken token;
        };

        std::mutex g_subscriptions_mutex;
        std::unordered_map<std::uint64_t, std::shared_ptr<PyStoreSubscription>> g_subscriptions;
        std::atomic_uint64_t g_next_subscription_id{1};
        thread_local bool g_test_drain_with_current_gil = false;

        template <typename Invoke>
        void invoke_python_subscription(
            const std::weak_ptr<PyStoreSubscription>& weak_subscription,
            Invoke&& invoke) {
            const bool can_acquire = can_acquire_gil();
            const bool use_current_gil =
                !can_acquire && g_test_drain_with_current_gil && PyGILState_Check();
            if (!can_acquire && !use_current_gil)
                return;

            const auto invoke_callback = [&] {
                // Lock inside the GIL-held scope so self-unsubscription cannot
                // release the final Python callback reference without the GIL.
                const auto subscription = weak_subscription.lock();
                if (!subscription)
                    return;

                try {
                    invoke(subscription->callback);
                } catch (nb::python_error& e) {
                    (void)contain_python_callback(e, PyCallbackPolicy::WarnAndContinue);
                } catch (const std::exception& e) {
                    (void)contain_cxx_callback(e.what(), PyCallbackPolicy::WarnAndContinue);
                }
            };

            if (can_acquire) {
                const GilAcquire gil;
                invoke_callback();
            } else {
                // Test drain already entered from Python with the GIL held.
                invoke_callback();
            }
        }

        template <typename Observable>
        std::uint64_t subscribe_observable(Observable& observable, nb::object callback) {
            const auto id = g_next_subscription_id.fetch_add(1, std::memory_order_relaxed);
            auto subscription = std::make_shared<PyStoreSubscription>();
            subscription->callback = std::move(callback);
            const std::weak_ptr<PyStoreSubscription> weak_subscription = subscription;
            subscription->token = observable.subscribe([weak_subscription](const auto& value) {
                invoke_python_subscription(
                    weak_subscription,
                    [&value](const nb::object& callback) { callback(value); });
            });

            {
                std::lock_guard lock(g_subscriptions_mutex);
                g_subscriptions.emplace(id, std::move(subscription));
            }
            return id;
        }

        template <typename Observable, typename Convert>
        std::uint64_t subscribe_observable_as(Observable& observable, nb::object callback, Convert convert) {
            const auto id = g_next_subscription_id.fetch_add(1, std::memory_order_relaxed);
            auto subscription = std::make_shared<PyStoreSubscription>();
            subscription->callback = std::move(callback);
            const std::weak_ptr<PyStoreSubscription> weak_subscription = subscription;
            subscription->token = observable.subscribe([weak_subscription, convert = std::move(convert)](const auto& value) {
                invoke_python_subscription(
                    weak_subscription,
                    [&](const nb::object& callback) { callback(convert(value)); });
            });

            {
                std::lock_guard lock(g_subscriptions_mutex);
                g_subscriptions.emplace(id, std::move(subscription));
            }
            return id;
        }

        [[noreturn]] void throw_unknown_field(const std::string_view field) {
            throw std::invalid_argument(std::string("Unknown app store field: ") + std::string(field));
        }

        template <typename T>
        T dict_value(const nb::dict& dict, const char* key, T fallback) {
            const auto py_key = nb::str(key);
            if (!dict.contains(py_key))
                return fallback;
            return nb::cast<T>(dict[py_key]);
        }

        nb::dict import_overlay_state_to_dict(const lfs::vis::AppStore::ImportOverlayState& value) {
            nb::dict state;
            state["active"] = value.active;
            state["show_completion"] = value.show_completion;
            state["progress"] = value.progress;
            state["stage"] = value.stage;
            state["dataset_type"] = value.dataset_type;
            state["path"] = value.path;
            state["success"] = value.success;
            state["error"] = value.error;
            state["num_images"] = value.num_images;
            state["num_points"] = value.num_points;
            state["seconds_since_completion"] = value.seconds_since_completion;
            return state;
        }

        lfs::vis::AppStore::ImportOverlayState import_overlay_state_from_object(const nb::object& value) {
            if (value.is_none())
                return {};
            if (!nb::isinstance<nb::dict>(value))
                throw nb::type_error("import_overlay_state must be a dict");

            const nb::dict dict = nb::cast<nb::dict>(value);
            lfs::vis::AppStore::ImportOverlayState state;
            state.active = dict_value(dict, "active", false);
            state.show_completion = dict_value(dict, "show_completion", false);
            state.progress = dict_value(dict, "progress", 0.0f);
            state.stage = dict_value(dict, "stage", std::string{});
            state.dataset_type = dict_value(dict, "dataset_type", std::string{});
            state.path = dict_value(dict, "path", std::string{});
            state.success = dict_value(dict, "success", false);
            state.error = dict_value(dict, "error", std::string{});
            state.num_images = dict_value(dict, "num_images", std::uint64_t{0});
            state.num_points = dict_value(dict, "num_points", std::uint64_t{0});
            state.seconds_since_completion = dict_value(dict, "seconds_since_completion", 0.0f);
            return state;
        }

        nb::dict account_state_to_dict(const lfs::vis::AppStore::AccountState& value) {
            nb::dict state;
            state["signed_in"] = value.signed_in;
            state["authorized"] = value.authorized;
            state["linking"] = value.linking;
            state["disconnecting"] = value.disconnecting;
            state["error"] = value.error;
            state["membership_required"] = value.membership_required;
            state["label"] = value.label;
            state["email"] = value.email;
            state["connected_since"] = value.connected_since;
            state["display_name"] = value.display_name;
            state["tier"] = value.tier;
            state["tooltip"] = value.tooltip;
            return state;
        }

        lfs::vis::AppStore::AccountState account_state_from_object(const nb::object& value) {
            if (value.is_none())
                return {};
            if (!nb::isinstance<nb::dict>(value))
                throw nb::type_error("account_state must be a dict");

            const nb::dict dict = nb::cast<nb::dict>(value);
            lfs::vis::AppStore::AccountState state;
            state.signed_in = dict_value(dict, "signed_in", false);
            state.authorized = dict_value(dict, "authorized", false);
            state.linking = dict_value(dict, "linking", false);
            state.disconnecting = dict_value(dict, "disconnecting", false);
            state.error = dict_value(dict, "error", std::string{});
            state.membership_required = dict_value(dict, "membership_required", false);
            state.label = dict_value(dict, "label", std::string{});
            state.email = dict_value(dict, "email", std::string{});
            state.connected_since = dict_value(dict, "connected_since", std::string{});
            state.display_name = dict_value(dict, "display_name", std::string{});
            state.tier = dict_value(dict, "tier", std::string{});
            state.tooltip = dict_value(dict, "tooltip", std::string{});
            return state;
        }

        nb::dict gallery_state_to_dict(const lfs::vis::AppStore::GalleryState& value) {
            nb::dict state;
            state["signed_in"] = value.signed_in;
            state["relink_required"] = value.relink_required;
            state["active_uploads"] = value.active_uploads;
            state["active_downloads"] = value.active_downloads;
            state["paused"] = value.paused;
            state["attention"] = value.attention;
            state["percent"] = value.percent;
            state["label"] = value.label;
            state["detail"] = value.detail;
            state["tooltip"] = value.tooltip;
            state["tone"] = value.tone;
            state["epoch"] = value.epoch;
            return state;
        }

        lfs::vis::AppStore::GalleryState gallery_state_from_object(const nb::object& value) {
            if (value.is_none())
                return {};
            if (!nb::isinstance<nb::dict>(value))
                throw nb::type_error("gallery_state must be a dict");

            const nb::dict dict = nb::cast<nb::dict>(value);
            lfs::vis::AppStore::GalleryState state;
            state.signed_in = dict_value(dict, "signed_in", false);
            state.relink_required = dict_value(dict, "relink_required", false);
            state.active_uploads = dict_value(dict, "active_uploads", 0);
            state.active_downloads = dict_value(dict, "active_downloads", 0);
            state.paused = dict_value(dict, "paused", 0);
            state.attention = dict_value(dict, "attention", 0);
            state.percent = dict_value(dict, "percent", -1);
            state.label = dict_value(dict, "label", std::string{});
            state.detail = dict_value(dict, "detail", std::string{});
            state.tooltip = dict_value(dict, "tooltip", std::string{});
            state.tone = dict_value(dict, "tone", std::string{"idle"});
            state.epoch = dict_value(dict, "epoch", std::uint64_t{0});
            return state;
        }

        nb::dict video_export_overlay_state_to_dict(const lfs::vis::AppStore::VideoExportOverlayState& value) {
            nb::dict state;
            state["active"] = value.active;
            state["progress"] = value.progress;
            state["current_frame"] = value.current_frame;
            state["total_frames"] = value.total_frames;
            state["stage"] = value.stage;
            return state;
        }

        lfs::vis::AppStore::VideoExportOverlayState video_export_overlay_state_from_object(const nb::object& value) {
            if (value.is_none())
                return {};
            if (!nb::isinstance<nb::dict>(value))
                throw nb::type_error("video_export_overlay_state must be a dict");

            const nb::dict dict = nb::cast<nb::dict>(value);
            lfs::vis::AppStore::VideoExportOverlayState state;
            state.active = dict_value(dict, "active", false);
            state.progress = dict_value(dict, "progress", 0.0f);
            state.current_frame = dict_value(dict, "current_frame", 0);
            state.total_frames = dict_value(dict, "total_frames", 0);
            state.stage = dict_value(dict, "stage", std::string{});
            return state;
        }

        nb::dict export_progress_state_to_dict(const lfs::vis::AppStore::ExportProgressState& value) {
            nb::dict state;
            state["active"] = value.active;
            state["progress"] = value.progress;
            state["stage"] = value.stage;
            state["outcome"] = value.outcome;
            state["format"] = value.format;
            state["error"] = value.error;
            state["warning"] = value.warning;
            state["path"] = value.path;
            return state;
        }

        lfs::vis::AppStore::ExportProgressState export_progress_state_from_object(const nb::object& value) {
            if (value.is_none())
                return {};
            if (!nb::isinstance<nb::dict>(value))
                throw nb::type_error("export_progress_state must be a dict");

            const nb::dict dict = nb::cast<nb::dict>(value);
            lfs::vis::AppStore::ExportProgressState state;
            state.active = dict_value(dict, "active", false);
            state.progress = dict_value(dict, "progress", 0.0f);
            state.stage = dict_value(dict, "stage", std::string{});
            state.outcome = dict_value(dict, "outcome", std::string{"idle"});
            state.format = dict_value(dict, "format", std::string{});
            state.error = dict_value(dict, "error", std::string{});
            state.warning = dict_value(dict, "warning", std::string{});
            state.path = dict_value(dict, "path", std::string{});
            return state;
        }

        nb::dict task_progress_state_to_dict(const lfs::vis::AppStore::TaskProgressState& value) {
            nb::dict state;
            state["handle"] = value.handle;
            state["active"] = value.active;
            state["progress"] = value.progress;
            state["stage"] = value.stage;
            state["error"] = value.error;
            state["source_name"] = value.source_name;
            state["output_name"] = value.output_name;
            return state;
        }

        // Carry the reference values so undo can rebase a view while it is hidden.
        nb::dict depth_window_draw_commit_to_dict(const lfs::vis::AppStore::DepthWindowDrawCommit& value) {
            nb::dict state;
            state["generation"] = value.generation;
            state["view"] = value.view;
            state["scale_x"] = value.scale_x;
            state["scale_y"] = value.scale_y;
            return state;
        }
        lfs::vis::AppStore::DepthWindowDrawCommit depth_window_draw_commit_from_object(const nb::object& value) {
            if (value.is_none())
                return {};
            if (!nb::isinstance<nb::dict>(value))
                throw nb::type_error("depth window draw commit must be a dict");

            const nb::dict dict = nb::cast<nb::dict>(value);
            lfs::vis::AppStore::DepthWindowDrawCommit state;
            state.generation = dict_value(dict, "generation", std::uint64_t{0});
            state.view = dict_value(dict, "view", lfs::vis::kNoView);
            state.scale_x = dict_value(dict, "scale_x", 0.35f);
            state.scale_y = dict_value(dict, "scale_y", 0.35f);
            return state;
        }
        lfs::vis::AppStore::TaskProgressState task_progress_state_from_object(const nb::object& value) {
            if (value.is_none())
                return {};
            if (!nb::isinstance<nb::dict>(value))
                throw nb::type_error("task progress state must be a dict");

            const nb::dict dict = nb::cast<nb::dict>(value);
            lfs::vis::AppStore::TaskProgressState state;
            state.handle = dict_value(dict, "handle", std::uint64_t{0});
            state.active = dict_value(dict, "active", false);
            state.progress = dict_value(dict, "progress", 0.0f);
            state.stage = dict_value(dict, "stage", std::string{});
            state.error = dict_value(dict, "error", std::string{});
            state.source_name = dict_value(dict, "source_name", std::string{});
            state.output_name = dict_value(dict, "output_name", std::string{});
            return state;
        }

        void set_field(const std::string& field, nb::object value) {
            auto& store = lfs::vis::app_store();
            if (field == "iteration")
                store.iteration.set(nb::cast<int>(value));
            else if (field == "total_iterations")
                store.total_iterations.set(nb::cast<int>(value));
            else if (field == "loss")
                store.loss.set(nb::cast<float>(value));
            else if (field == "num_gaussians")
                store.num_gaussians.set(nb::cast<std::int64_t>(value));
            else if (field == "max_gaussians")
                store.max_gaussians.set(nb::cast<std::int64_t>(value));
            else if (field == "training_running")
                store.training_running.set(nb::cast<bool>(value));
            else if (field == "training_state")
                store.training_state.set(nb::cast<std::string>(value));
            else if (field == "trainer_loaded")
                store.trainer_loaded.set(nb::cast<bool>(value));
            else if (field == "eval_psnr")
                store.eval_psnr.set(value.is_none() ? std::optional<float>{}
                                                    : std::optional<float>{nb::cast<float>(value)});
            else if (field == "eval_ssim")
                store.eval_ssim.set(value.is_none() ? std::optional<float>{}
                                                    : std::optional<float>{nb::cast<float>(value)});
            else if (field == "eval_lpips")
                store.eval_lpips.set(value.is_none() ? std::optional<float>{}
                                                     : std::optional<float>{nb::cast<float>(value)});
            else if (field == "scene_generation")
                store.scene_generation.set(nb::cast<std::uint64_t>(value));
            else if (field == "stored_session_generation")
                store.stored_session_generation.set(nb::cast<std::uint64_t>(value));
            else if (field == "selection_generation")
                store.selection_generation.set(nb::cast<std::uint64_t>(value));
            else if (field == "mode_text")
                store.mode_text.set(nb::cast<std::string>(value));
            else if (field == "active_tool")
                store.active_tool.set(nb::cast<std::string>(value));
            else if (field == "active_submode")
                store.active_submode.set(nb::cast<std::string>(value));
            else if (field == "transform_space")
                store.transform_space.set(nb::cast<int>(value));
            else if (field == "pivot_mode")
                store.pivot_mode.set(nb::cast<int>(value));
            else if (field == "multi_transform_mode")
                store.multi_transform_mode.set(nb::cast<int>(value));
            else if (field == "import_overlay_state")
                store.import_overlay_state.set(import_overlay_state_from_object(value));
            else if (field == "account_state")
                store.account_state.set(account_state_from_object(value));
            else if (field == "gallery_state")
                store.gallery_state.set(gallery_state_from_object(value));
            else if (field == "video_export_overlay_state")
                store.video_export_overlay_state.set(video_export_overlay_state_from_object(value));
            else if (field == "export_progress_state")
                store.export_progress_state.set(export_progress_state_from_object(value));
            else if (field == "mesh2splat_state")
                store.mesh2splat_state.set(task_progress_state_from_object(value));
            else if (field == "splat_simplify_state")
                store.splat_simplify_state.set(task_progress_state_from_object(value));
            else if (field == "camera_selection_state")
                store.camera_selection_state.set(task_progress_state_from_object(value));
            else if (field == "scripts_generation")
                store.scripts_generation.set(nb::cast<std::uint64_t>(value));
            else if (field == "language_generation")
                store.language_generation.set(nb::cast<std::uint64_t>(value));
            else if (field == "render_settings_generation")
                store.render_settings_generation.set(nb::cast<std::uint64_t>(value));
            else if (field == "depth_window_draw_generation")
                store.depth_window_draw_generation.set(nb::cast<std::uint64_t>(value));
            else if (field == "depth_window_draw_commit")
                store.depth_window_draw_commit.set(depth_window_draw_commit_from_object(value));
            else if (field == "viewport_toolbar_generation")
                store.viewport_toolbar_generation.set(nb::cast<std::uint64_t>(value));
            else
                throw_unknown_field(field);
        }

        nb::object get_field(const std::string& field) {
            auto& store = lfs::vis::app_store();
            if (field == "iteration")
                return nb::cast(store.iteration.get());
            if (field == "total_iterations")
                return nb::cast(store.total_iterations.get());
            if (field == "loss")
                return nb::cast(store.loss.get());
            if (field == "num_gaussians")
                return nb::cast(store.num_gaussians.get());
            if (field == "max_gaussians")
                return nb::cast(store.max_gaussians.get());
            if (field == "training_running")
                return nb::cast(store.training_running.get());
            if (field == "training_state")
                return nb::cast(store.training_state.get());
            if (field == "trainer_loaded")
                return nb::cast(store.trainer_loaded.get());
            if (field == "eval_psnr")
                return nb::cast(store.eval_psnr.get());
            if (field == "eval_ssim")
                return nb::cast(store.eval_ssim.get());
            if (field == "eval_lpips")
                return nb::cast(store.eval_lpips.get());
            if (field == "scene_generation")
                return nb::cast(store.scene_generation.get());
            if (field == "stored_session_generation")
                return nb::cast(store.stored_session_generation.get());
            if (field == "selection_generation")
                return nb::cast(store.selection_generation.get());
            if (field == "mode_text")
                return nb::cast(store.mode_text.get());
            if (field == "active_tool")
                return nb::cast(store.active_tool.get());
            if (field == "active_submode")
                return nb::cast(store.active_submode.get());
            if (field == "transform_space")
                return nb::cast(store.transform_space.get());
            if (field == "pivot_mode")
                return nb::cast(store.pivot_mode.get());
            if (field == "multi_transform_mode")
                return nb::cast(store.multi_transform_mode.get());
            if (field == "import_overlay_state")
                return import_overlay_state_to_dict(store.import_overlay_state.get());
            if (field == "account_state")
                return account_state_to_dict(store.account_state.get());
            if (field == "gallery_state")
                return gallery_state_to_dict(store.gallery_state.get());
            if (field == "video_export_overlay_state")
                return video_export_overlay_state_to_dict(store.video_export_overlay_state.get());
            if (field == "export_progress_state")
                return export_progress_state_to_dict(store.export_progress_state.get());
            if (field == "mesh2splat_state")
                return task_progress_state_to_dict(store.mesh2splat_state.get());
            if (field == "splat_simplify_state")
                return task_progress_state_to_dict(store.splat_simplify_state.get());
            if (field == "camera_selection_state")
                return task_progress_state_to_dict(store.camera_selection_state.get());
            if (field == "scripts_generation")
                return nb::cast(store.scripts_generation.get());
            if (field == "language_generation")
                return nb::cast(store.language_generation.get());
            if (field == "render_settings_generation")
                return nb::cast(store.render_settings_generation.get());
            if (field == "depth_window_draw_generation")
                return nb::cast(store.depth_window_draw_generation.get());
            if (field == "depth_window_draw_commit")
                return depth_window_draw_commit_to_dict(store.depth_window_draw_commit.get());
            if (field == "viewport_toolbar_generation")
                return nb::cast(store.viewport_toolbar_generation.get());
            if (field == "viewport_focus_generation")
                return nb::cast(store.viewport_focus_generation.get());
            throw_unknown_field(field);
        }

        std::uint64_t subscribe_field(const std::string& field, nb::object callback) {
            auto& store = lfs::vis::app_store();
            if (field == "iteration")
                return subscribe_observable(store.iteration, std::move(callback));
            if (field == "total_iterations")
                return subscribe_observable(store.total_iterations, std::move(callback));
            if (field == "loss")
                return subscribe_observable(store.loss, std::move(callback));
            if (field == "num_gaussians")
                return subscribe_observable(store.num_gaussians, std::move(callback));
            if (field == "max_gaussians")
                return subscribe_observable(store.max_gaussians, std::move(callback));
            if (field == "training_running")
                return subscribe_observable(store.training_running, std::move(callback));
            if (field == "training_state")
                return subscribe_observable(store.training_state, std::move(callback));
            if (field == "trainer_loaded")
                return subscribe_observable(store.trainer_loaded, std::move(callback));
            if (field == "eval_psnr")
                return subscribe_observable(store.eval_psnr, std::move(callback));
            if (field == "eval_ssim")
                return subscribe_observable(store.eval_ssim, std::move(callback));
            if (field == "eval_lpips")
                return subscribe_observable(store.eval_lpips, std::move(callback));
            if (field == "scene_generation")
                return subscribe_observable(store.scene_generation, std::move(callback));
            if (field == "stored_session_generation")
                return subscribe_observable(store.stored_session_generation, std::move(callback));
            if (field == "selection_generation")
                return subscribe_observable(store.selection_generation, std::move(callback));
            if (field == "mode_text")
                return subscribe_observable(store.mode_text, std::move(callback));
            if (field == "active_tool")
                return subscribe_observable(store.active_tool, std::move(callback));
            if (field == "active_submode")
                return subscribe_observable(store.active_submode, std::move(callback));
            if (field == "transform_space")
                return subscribe_observable(store.transform_space, std::move(callback));
            if (field == "pivot_mode")
                return subscribe_observable(store.pivot_mode, std::move(callback));
            if (field == "multi_transform_mode")
                return subscribe_observable(store.multi_transform_mode, std::move(callback));
            if (field == "import_overlay_state")
                return subscribe_observable_as(
                    store.import_overlay_state, std::move(callback), import_overlay_state_to_dict);
            if (field == "account_state")
                return subscribe_observable_as(
                    store.account_state, std::move(callback), account_state_to_dict);
            if (field == "gallery_state")
                return subscribe_observable_as(
                    store.gallery_state, std::move(callback), gallery_state_to_dict);
            if (field == "video_export_overlay_state")
                return subscribe_observable_as(
                    store.video_export_overlay_state, std::move(callback), video_export_overlay_state_to_dict);
            if (field == "export_progress_state")
                return subscribe_observable_as(
                    store.export_progress_state, std::move(callback), export_progress_state_to_dict);
            if (field == "mesh2splat_state")
                return subscribe_observable_as(
                    store.mesh2splat_state, std::move(callback), task_progress_state_to_dict);
            if (field == "splat_simplify_state")
                return subscribe_observable_as(
                    store.splat_simplify_state, std::move(callback), task_progress_state_to_dict);
            if (field == "camera_selection_state")
                return subscribe_observable_as(
                    store.camera_selection_state, std::move(callback), task_progress_state_to_dict);
            if (field == "scripts_generation")
                return subscribe_observable(store.scripts_generation, std::move(callback));
            if (field == "language_generation")
                return subscribe_observable(store.language_generation, std::move(callback));
            if (field == "render_settings_generation")
                return subscribe_observable(store.render_settings_generation, std::move(callback));
            if (field == "depth_window_draw_generation")
                return subscribe_observable(store.depth_window_draw_generation, std::move(callback));
            if (field == "depth_window_draw_commit")
                return subscribe_observable_as(
                    store.depth_window_draw_commit, std::move(callback), depth_window_draw_commit_to_dict);
            if (field == "viewport_toolbar_generation")
                return subscribe_observable(store.viewport_toolbar_generation, std::move(callback));
            if (field == "viewport_focus_generation")
                return subscribe_observable(store.viewport_focus_generation, std::move(callback));
            throw_unknown_field(field);
        }

        void unsubscribe_field(const std::uint64_t token) {
            std::lock_guard lock(g_subscriptions_mutex);
            g_subscriptions.erase(token);
        }

        void begin_batch() {
            lfs::vis::app_store().store().begin_batch();
        }

        void end_batch() {
            lfs::vis::app_store().store().end_batch();
        }

        bool drain_for_tests() {
            struct ScopedTestDrain {
                bool previous;
                explicit ScopedTestDrain(const bool enabled)
                    : previous(g_test_drain_with_current_gil) {
                    g_test_drain_with_current_gil = enabled;
                }
                ~ScopedTestDrain() {
                    g_test_drain_with_current_gil = previous;
                }
            };

            const ScopedTestDrain allow_current_gil(true);
            return lfs::vis::app_store().store().drain_dirty_into_frame();
        }
    } // namespace

    void clear_store_subscriptions() {
        std::unordered_map<std::uint64_t, std::shared_ptr<PyStoreSubscription>> subscriptions;
        {
            std::lock_guard lock(g_subscriptions_mutex);
            subscriptions.swap(g_subscriptions);
        }
    }

    void shutdown_store_bridge() {
        if (!can_acquire_gil())
            return;

        const GilAcquire gil;
        clear_store_subscriptions();
    }

    void shutdown_store_bridge_at_exit() {
        // Python invokes atexit handlers with the GIL held. A standalone
        // extension import never sets the app runtime's GIL-ready flag.
        clear_store_subscriptions();
    }

    void register_store(nb::module_& ui_module) {
        auto store = ui_module.def_submodule("store", "Reactive C++ app store bridge");
        store.def("set", &set_field, nb::arg("field"), nb::arg("value").none(), "Set an app store field");
        store.def("get", &get_field, "Get an app store field");
        store.def("subscribe", &subscribe_field, "Subscribe to an app store field");
        store.def("unsubscribe", &unsubscribe_field, "Unsubscribe from an app store field");
        store.def("begin_batch", &begin_batch, "Begin a batched app store update");
        store.def("end_batch", &end_batch, "End a batched app store update");
        store.def("_drain_for_tests", &drain_for_tests, "Drain pending app store notifications in tests");
        nb::module_::import_("atexit").attr("register")(
            nb::cpp_function(&shutdown_store_bridge_at_exit));
    }

} // namespace lfs::python
