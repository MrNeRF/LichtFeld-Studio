/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_params.hpp"

#include "core/camera_metrics.hpp"
#include "core/event_bridge/command_api.hpp"
#include "core/event_bridge/command_center_bridge.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/logger.hpp"
#include "core/optimization_properties.hpp"
#include "core/optimization_step_schedule.hpp"
#include "core/path_utils.hpp"
#include "core/property_defaults.hpp"
#include "core/property_display_name.hpp"
#include "core/schedule_policy.hpp"
#include "python/python_runtime.hpp"
#if LFS_BUILD_TRAINER
#include "training/trainer.hpp"
#endif
#include "visualizer/core/parameter_manager.hpp"
#include "visualizer/core/training_manager.hpp"
#include "visualizer/post_work_utils.hpp"
#include "visualizer/scene/scene_manager.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <any>
#include <cmath>
#include <format>
#include <mutex>
#include <set>
#include <stdexcept>

namespace lfs::python {

    using namespace lfs::core::param;
    using namespace lfs::core::prop;
    using lfs::training::CommandCenter;

    namespace {

        const core::Scene* temporal_training_scene() {
#if LFS_BUILD_TRAINER
            const auto* manager = get_trainer_manager();
            const auto* trainer = manager ? manager->getTrainer() : nullptr;
            return trainer && trainer->isTemporalTraining() ? trainer->getScene() : nullptr;
#else
            return nullptr;
#endif
        }

        void validate_resize_factor(const int value) {
            if (value < -1 || value == 0) {
                throw std::invalid_argument("resize_factor must be -1 (auto) or a positive factor");
            }
        }

        void set_sharpen_kernel(DatasetConfig& config, const std::string& name) {
            const auto kernel = lfs::core::sharpen_kernel_from_string(name);
            if (!kernel)
                throw std::invalid_argument("sharpen_kernel must be 'usm', 'laplacian4' or 'laplacian8'");
            config.loading_params.sharpen.kernel = *kernel;
        }

        float checked_sharpen_value(const std::string_view name, const float value, const float min_value,
                                    const float max_value) {
            if (!std::isfinite(value) || value < min_value || value > max_value)
                throw std::invalid_argument(std::format("{} must be within [{}, {}]", name, min_value, max_value));
            return value;
        }

        template <typename F>
        auto on_viewer_thread(F&& fn) -> std::invoke_result_t<F> {
            using Result = std::invoke_result_t<F>;
            auto* const viewer = get_visualizer();
            if (!viewer || viewer->isOnViewerThread())
                return std::invoke(std::forward<F>(fn));
            nb::gil_scoped_release release;
            return vis::post_work_and_wait(
                [viewer](vis::Visualizer::WorkItem work) {
                    return viewer->postWork(std::move(work));
                },
                std::forward<F>(fn),
                []() -> Result {
                    throw std::runtime_error(LOC("runtime.viewer_shutting_down"));
                });
        }

        bool auto_schedule_changed(const vis::TrainerManager::AutoScheduleResult& result) {
            if (result.failed())
                throw std::invalid_argument(result.error);
            if (result.outcome == vis::AutoSchedulePolicy::Outcome::Stale)
                throw std::runtime_error(LOC("scene.camera_training_schedule_changed"));
            return result.applied();
        }

        bool get_auto_schedule_locked() {
            if (const auto* const manager = get_trainer_manager())
                return manager->autoScheduleLocked();
            return true;
        }

        void set_auto_schedule_locked_prop(const bool locked) {
            on_viewer_thread([locked] {
                if (auto* const manager = get_trainer_manager())
                    auto_schedule_changed(manager->setAutoScheduleLocked(locked));
            });
        }

        bool get_auto_schedule_static_manual_override() {
            if (const auto* const manager = get_trainer_manager())
                return manager->autoScheduleStaticManualOverride();
            return false;
        }

        std::string get_auto_schedule_unresolved_error() {
            if (const auto* const manager = get_trainer_manager())
                return manager->autoScheduleUnresolvedError();
            return {};
        }

        std::uint64_t get_auto_schedule_generation() {
            if (const auto* const manager = get_trainer_manager())
                return manager->autoScheduleGeneration();
            return 0;
        }

        bool reconcile_auto_schedule() {
            return on_viewer_thread([] {
                if (auto* const manager = get_trainer_manager())
                    return auto_schedule_changed(manager->reconcileTrainingSchedule(false));
                return false;
            });
        }

        bool set_auto_schedule_locked_method(const bool locked, const bool resume_manual) {
            return on_viewer_thread([locked, resume_manual] {
                if (auto* const manager = get_trainer_manager())
                    return auto_schedule_changed(
                        manager->setAutoScheduleLocked(locked, resume_manual));
                return false;
            });
        }

        bool restore_auto_schedule_locked_method(const bool locked) {
            return on_viewer_thread([locked] {
                if (auto* const manager = get_trainer_manager())
                    return manager->restoreAutoScheduleLocked(locked);
                return false;
            });
        }

        bool clear_auto_schedule_manual_override_and_reconcile() {
            return on_viewer_thread([] {
                if (auto* const manager = get_trainer_manager())
                    return auto_schedule_changed(
                        manager->clearAutoScheduleManualOverrideAndReconcile());
                return false;
            });
        }

        void auto_scale_steps_legacy(const size_t image_count, const bool resume_manual) {
            on_viewer_thread([image_count, resume_manual] {
                if (auto* const manager = get_trainer_manager()) {
                    static_cast<void>(auto_schedule_changed(
                        manager->applyLegacyAutoScaleSteps(image_count, resume_manual)));
                    return;
                }
                if (auto* const pm = get_parameter_manager())
                    pm->autoScaleSteps(image_count, temporal_training_scene(), resume_manual);
            });
        }

    } // namespace

    std::any resolve_optimization_default(
        const PropertyMeta& meta,
        const OptimizationParameters& source) {
        if (!meta.getter)
            throw std::runtime_error("Optimization property has no getter: " + meta.id);
        auto resolved_source = source;
        resolved_source.resolve_mrnf_capacity_defaults();
        auto ref = PropertyObjectRef::cpp(&resolved_source);
        return meta.getter(ref);
    }

    std::any resolve_optimization_builtin_default(const PropertyMeta& meta, const OptimizationParameters& active) {
        auto source = OptimizationParameters::defaults_for_strategy(active.strategy);
        if (meta.id == "training_schedule")
            return resolve_optimization_default(meta, source);
        if (meta.id != "training_profile" &&
            core::param::canonical_training_profile_name(active.training_profile) ==
                core::param::kTrainingProfileLidar) {
            source.apply_training_profile(core::param::kTrainingProfileLidar);
        }
        // Capacity-dependent defaults follow the current capacity, not edited rates.
        if (meta.id != "max_cap")
            source.max_cap = active.max_cap;
        if (active.fast_schedule) {
            source.apply_automatic_schedule(core::param::views_for_image_count_scaler(active.image_count_scaler));
            return resolve_optimization_default(meta, source);
        }
        // Resetting iterations removes a manual override but retains dataset scaling.
        const float scale = meta.id == "iterations" ? active.image_count_scaler : active.steps_scaler;
        if (std::isfinite(scale) && scale > 0.0f && scale != 1.0f)
            source.scale_steps(scale);
        return resolve_optimization_default(meta, source);
    }

    void register_dataset_properties() {
        PropertyGroup group;
        group.id = "dataset";
        group.name = "Dataset";

        auto add_string = [&](const std::string& id, const std::string& name, const std::string& default_val,
                              const std::string& desc, bool readonly, std::function<std::string(const DatasetConfig&)> getter,
                              std::function<void(DatasetConfig&, const std::string&)> setter = nullptr) {
            PropertyMeta meta;
            meta.id = id;
            meta.name = name;
            meta.description = desc;
            meta.type = PropType::String;
            meta.default_value = default_val;
            if (readonly) {
                meta.flags = PROP_READONLY;
            }
            meta.getter = [getter](const PropertyObjectRef& ref) -> std::any {
                assert(ref.is_cpp() && "Cannot call C++ property getter with Python object");
                return getter(*static_cast<const DatasetConfig*>(ref.ptr));
            };
            if (setter) {
                meta.setter = [setter](PropertyObjectRef& ref, const std::any& val) {
                    assert(ref.is_cpp() && "Cannot call C++ property setter with Python object");
                    setter(*static_cast<DatasetConfig*>(ref.ptr), std::any_cast<std::string>(val));
                };
            }
            group.properties.push_back(std::move(meta));
        };

        auto add_int = [&](const std::string& id, const std::string& name, int default_val, int min_val, int max_val,
                           const std::string& desc, bool readonly, std::function<int(const DatasetConfig&)> getter,
                           std::function<void(DatasetConfig&, int)> setter = nullptr) {
            PropertyMeta meta;
            meta.id = id;
            meta.name = name;
            meta.description = desc;
            meta.type = PropType::Int;
            meta.default_value = static_cast<int64_t>(default_val);
            meta.min_value = min_val;
            meta.max_value = max_val;
            meta.soft_min = min_val;
            meta.soft_max = max_val;
            meta.step = 1.0;
            if (readonly) {
                meta.flags = PROP_READONLY;
            }
            meta.getter = [getter](const PropertyObjectRef& ref) -> std::any {
                assert(ref.is_cpp() && "Cannot call C++ property getter with Python object");
                return getter(*static_cast<const DatasetConfig*>(ref.ptr));
            };
            if (setter) {
                meta.setter = [setter](PropertyObjectRef& ref, const std::any& val) {
                    assert(ref.is_cpp() && "Cannot call C++ property setter with Python object");
                    setter(*static_cast<DatasetConfig*>(ref.ptr), std::any_cast<int>(val));
                };
            }
            group.properties.push_back(std::move(meta));
        };

        auto add_float = [&](const std::string& id, const std::string& name, float default_val, float min_val,
                             float max_val, double step, const std::string& desc,
                             std::function<float(const DatasetConfig&)> getter,
                             std::function<void(DatasetConfig&, float)> setter) {
            PropertyMeta meta;
            meta.id = id;
            meta.name = name;
            meta.description = desc;
            meta.type = PropType::Float;
            meta.default_value = static_cast<double>(default_val);
            meta.min_value = min_val;
            meta.max_value = max_val;
            meta.soft_min = min_val;
            meta.soft_max = max_val;
            meta.step = step;
            meta.getter = [getter](const PropertyObjectRef& ref) -> std::any {
                assert(ref.is_cpp() && "Cannot call C++ property getter with Python object");
                return getter(*static_cast<const DatasetConfig*>(ref.ptr));
            };
            meta.setter = [setter](PropertyObjectRef& ref, const std::any& val) {
                assert(ref.is_cpp() && "Cannot call C++ property setter with Python object");
                setter(*static_cast<DatasetConfig*>(ref.ptr), std::any_cast<float>(val));
            };
            group.properties.push_back(std::move(meta));
        };

        auto add_bool = [&](const std::string& id, const std::string& name, bool default_val, const std::string& desc,
                            bool readonly, std::function<bool(const DatasetConfig&)> getter,
                            std::function<void(DatasetConfig&, bool)> setter = nullptr) {
            PropertyMeta meta;
            meta.id = id;
            meta.name = name;
            meta.description = desc;
            meta.type = PropType::Bool;
            meta.default_value = default_val;
            if (readonly) {
                meta.flags = PROP_READONLY;
            }
            meta.getter = [getter](const PropertyObjectRef& ref) -> std::any {
                assert(ref.is_cpp() && "Cannot call C++ property getter with Python object");
                return getter(*static_cast<const DatasetConfig*>(ref.ptr));
            };
            if (setter) {
                meta.setter = [setter](PropertyObjectRef& ref, const std::any& val) {
                    assert(ref.is_cpp() && "Cannot call C++ property setter with Python object");
                    setter(*static_cast<DatasetConfig*>(ref.ptr), std::any_cast<bool>(val));
                };
            }
            group.properties.push_back(std::move(meta));
        };

        add_string(
            "data_path", "Data Path", "", "Path to training data", true,
            [](const DatasetConfig& c) { return lfs::core::path_to_utf8(c.data_path); });

        add_string(
            "output_path", "Output Path", "", "Path for output files", true,
            [](const DatasetConfig& c) { return lfs::core::path_to_utf8(c.output_path); });

        add_string(
            "images", "Images Folder", "images", "Subfolder containing images", true,
            [](const DatasetConfig& c) { return c.images; });

        add_int(
            "resize_factor", "Resize Factor", -1, -1, 8, "Image resize factor (-1 = auto)", false,
            [](const DatasetConfig& c) { return c.resize_factor; },
            [](DatasetConfig& c, int v) {
                validate_resize_factor(v);
                c.resize_factor = v;
            });

        add_int(
            "test_every", "Test Every", 8, 1, 10000, "Use every Nth image for testing", true,
            [](const DatasetConfig& c) { return c.test_every; });

        add_int(
            "max_width", "Max Width", 3840, 0, 65535, "Maximum image width; 0 disables the cap", false,
            [](const DatasetConfig& c) { return c.max_width; },
            [](DatasetConfig& c, int v) { c.max_width = v; });

        add_int(
            "min_track_length", "Minimum Track Length", 0, 0, 65535,
            "Minimum COLMAP sparse point track length; 0 disables filtering", false,
            [](const DatasetConfig& c) { return c.min_track_length; },
            [](DatasetConfig& c, int v) { c.min_track_length = v; });

        add_int(
            "dataloader_seed", "Dataloader Seed", 42, 0, std::numeric_limits<int>::max(),
            "Seed controlling training image shuffle order", false,
            [](const DatasetConfig& c) { return c.dataloader_seed; },
            [](DatasetConfig& c, int v) { c.dataloader_seed = v; });

        add_bool(
            "use_cpu_cache", "CPU Cache", true, "Cache images in CPU memory", false,
            [](const DatasetConfig& c) { return c.loading_params.use_cpu_memory; },
            [](DatasetConfig& c, bool v) { c.loading_params.use_cpu_memory = v; });

        add_bool(
            "use_16bit_color", "16-bit Color", false, "Train with 16-bit color images (HDR); caches losslessly as JPEG 2000", false,
            [](const DatasetConfig& c) { return c.loading_params.use_16bit_color; },
            [](DatasetConfig& c, bool v) { c.loading_params.use_16bit_color = v; });

        add_string(
            "sharpen_kernel", "Sharpen Kernel", "usm", "Training image sharpening filter: usm, laplacian4 or laplacian8",
            false,
            [](const DatasetConfig& c) { return std::string(lfs::core::sharpen_kernel_name(c.loading_params.sharpen.kernel)); },
            set_sharpen_kernel);

        add_float(
            "sharpen_amount", "Sharpen Amount", 0.0f, 0.0f, lfs::core::kMaxSharpenAmount, 0.05,
            "Strength of training image sharpening; 0 turns it off",
            [](const DatasetConfig& c) { return c.loading_params.sharpen.amount; },
            [](DatasetConfig& c, float v) {
                c.loading_params.sharpen.amount = checked_sharpen_value("sharpen_amount", v, 0.0f, lfs::core::kMaxSharpenAmount);
            });

        add_float(
            "sharpen_radius", "Sharpen Radius", 1.0f, lfs::core::kMinSharpenRadius, lfs::core::kMaxSharpenRadius, 0.1,
            "Blur sigma of the usm kernel in pixels of the resized image",
            [](const DatasetConfig& c) { return c.loading_params.sharpen.radius; },
            [](DatasetConfig& c, float v) {
                c.loading_params.sharpen.radius = checked_sharpen_value(
                    "sharpen_radius", v, lfs::core::kMinSharpenRadius, lfs::core::kMaxSharpenRadius);
            });

        add_float(
            "sharpen_threshold", "Sharpen Threshold", 0.0f, 0.0f, 1.0f, 0.005,
            "Luma differences below this value (0 to 1) stay unsharpened",
            [](const DatasetConfig& c) { return c.loading_params.sharpen.threshold; },
            [](DatasetConfig& c, float v) {
                c.loading_params.sharpen.threshold = checked_sharpen_value("sharpen_threshold", v, 0.0f, 1.0f);
            });

        add_string(
            "input_lut", "Input LUT", "",
            "Color conversion of the dataset images, evaluation included: builtin:<profile> or a .cube path; empty keeps the stored colors",
            false,
            [](const DatasetConfig& c) { return c.loading_params.input_lut; },
            [](DatasetConfig& c, const std::string& v) {
                if (const auto problem = lfs::core::param::check_input_lut(v))
                    throw std::invalid_argument("input_lut: " + *problem);
                c.loading_params.input_lut = v;
            });

        PropertyRegistry::instance().register_group(std::move(group));
    }

    namespace {
        std::mutex python_property_subscriptions_mutex;
        std::set<size_t> python_property_subscriptions;

        nb::dict python_backend_capabilities(const TrainingBackendCapabilities& capabilities) {
            nb::dict result;
            const auto add = [&result](const char* id, const TrainingFeatureSupport support) {
                result[id] = std::string(training_feature_support_name(support));
            };
            add("mcmc", capabilities.mcmc);
            add("mrnf", capabilities.mrnf);
            add("igs_plus", capabilities.igs_plus);
            add("undistort", capabilities.undistort);
            add("mip_filter", capabilities.mip_filter);
            add("depth_supervision", capabilities.depth_supervision);
            add("normal_supervision", capabilities.normal_supervision);
            add("masking", capabilities.masking);
            add("segmentation", capabilities.segmentation);
            add("background_modes", capabilities.background_modes);
            add("exposure_correction", capabilities.exposure_correction);
            add("bilateral_grid", capabilities.bilateral_grid);
            add("ppisp", capabilities.ppisp);
            add("sparsity", capabilities.sparsity);
            return result;
        }

        void track_python_property_subscription(const size_t id) {
            std::lock_guard lock(python_property_subscriptions_mutex);
            python_property_subscriptions.insert(id);
        }

        void forget_python_property_subscription(const size_t id) {
            std::lock_guard lock(python_property_subscriptions_mutex);
            python_property_subscriptions.erase(id);
        }

        void clear_python_property_subscriptions() {
            std::set<size_t> subscriptions;
            {
                std::lock_guard lock(python_property_subscriptions_mutex);
                subscriptions.swap(python_property_subscriptions);
            }
            for (const size_t id : subscriptions) {
                PropertyRegistry::instance().unsubscribe(id);
            }
        }

        core::param::OptimizationParameters& get_default_params() {
            static core::param::OptimizationParameters default_params =
                core::param::OptimizationParameters::mrnf_defaults();
            return default_params;
        }

        core::param::OptimizationParameters copy_optimization_default_source() {
            if (auto* pm = get_parameter_manager())
                return pm->copySessionParams();
            return core::param::OptimizationParameters::defaults_for_strategy(get_default_params().strategy);
        }

        struct PropertyChange {
            std::string id;
            std::any old_value;
            std::any new_value;
        };

        // Runs a write and returns every registered property of the group whose value it changed,
        // so that every writer reaches on_property_change subscribers such as the training panel.
        template <typename Object, typename F>
        std::vector<PropertyChange> write_tracking_changes(const std::string& group_id, Object& object, F&& write) {
            const auto* group = PropertyRegistry::instance().get_group(group_id);
            const auto ref = PropertyObjectRef::cpp(&object);
            std::vector<std::any> before;
            if (group) {
                before.reserve(group->properties.size());
                for (const auto& meta : group->properties)
                    before.push_back(meta.getter ? meta.getter(ref) : std::any{});
            }
            write(object);
            std::vector<PropertyChange> changes;
            for (size_t i = 0; i < before.size(); ++i) {
                const auto& meta = group->properties[i];
                if (!meta.getter)
                    continue;
                auto after = meta.getter(ref);
                if (!meta.values_equal(before[i], after))
                    changes.push_back({meta.id, std::move(before[i]), std::move(after)});
            }
            return changes;
        }

        void notify_changes(const std::string& group_id, const std::vector<PropertyChange>& changes) {
            for (const auto& change : changes)
                PropertyRegistry::instance().notify(group_id, change.id, change.old_value, change.new_value);
        }

        template <typename F>
        void modify_params(F&& fn, std::optional<std::string_view> manual_temporal_strategy = std::nullopt) {
            std::vector<PropertyChange> changes;
            const auto write = [&](OptimizationParameters& p) {
                changes = write_tracking_changes("optimization", p, fn);
            };
            if (auto* pm = get_parameter_manager())
                pm->modifyActiveParams(write, manual_temporal_strategy);
            else
                write(get_default_params());
            notify_changes("optimization", changes);
        }

        template <typename F>
        void modify_dataset(PyDatasetConfig& self, F&& fn) {
            std::vector<PropertyChange> changes;
            on_viewer_thread([&] {
                if (!self.can_edit()) {
                    throw std::runtime_error("Cannot edit dataset params during training");
                }
                if (auto* pm = get_parameter_manager()) {
                    pm->modifyDatasetConfig([&](DatasetConfig& cfg) {
                        changes = write_tracking_changes("dataset", cfg, fn);
                    });
                } else {
                    changes = write_tracking_changes("dataset", self.params(), fn);
                }
            });
            notify_changes("dataset", changes);
        }

        template <typename Fn>
        void run_dataset_camera_mask_mutation(Fn&& fn, const bool tolerate_invalid_specs = false) {
            auto invoke = [&]() -> lfs::Status {
                auto* sm = get_scene_manager();
                if (!sm) {
                    return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::FailedPrecondition,
                        .domain = lfs::ErrorDomain::App,
                        .user_message = "No active SceneManager available",
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                }
                auto* pm = get_parameter_manager();
                if (!pm) {
                    return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::FailedPrecondition,
                        .domain = lfs::ErrorDomain::App,
                        .user_message = "No active ParameterManager available",
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                }
                if (const auto* tm = get_trainer_manager(); tm && !tm->isDatasetEditable()) {
                    return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::FailedPrecondition,
                        .domain = lfs::ErrorDomain::App,
                        .user_message = "Cannot edit dataset params during training",
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                }
                auto specs = pm->copyDatasetConfig().camera_masks;
                if (auto status = fn(specs); !status)
                    return status;
                return sm->setDatasetCameraMasks(std::move(specs), tolerate_invalid_specs);
            };
            lfs::Status result;
            if (auto* viewer = get_visualizer(); viewer && !viewer->isOnViewerThread()) {
                nb::gil_scoped_release release;
                vis::post_work_and_wait(
                    [viewer](vis::Visualizer::WorkItem work) { return viewer->postWork(std::move(work)); },
                    [&]() { result = invoke(); },
                    [&]() {
                        result = lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                            .code = lfs::ErrorCode::Cancelled,
                            .domain = lfs::ErrorDomain::App,
                            .user_message = "Viewer is shutting down",
                            .detection = LFS_SOURCE_SITE_CURRENT(),
                        }));
                    });
            } else {
                result = invoke();
            }
            if (!result) {
                const std::string msg(result.error().user_message());
                if (result.error().code() == lfs::ErrorCode::FailedPrecondition ||
                    result.error().code() == lfs::ErrorCode::Cancelled)
                    throw std::runtime_error(msg);
                if (result.error().code() == lfs::ErrorCode::NotFound)
                    throw std::out_of_range(msg);
                throw std::invalid_argument(msg);
            }
        }

        std::vector<lfs::io::DatasetCameraGroup> get_dataset_camera_groups_marshaled() {
            if (auto* viewer = get_visualizer(); viewer && !viewer->isOnViewerThread()) {
                std::vector<lfs::io::DatasetCameraGroup> groups;
                nb::gil_scoped_release release;
                vis::post_work_and_wait(
                    [viewer](vis::Visualizer::WorkItem work) { return viewer->postWork(std::move(work)); },
                    [&groups]() {
                        if (const auto* sm = get_scene_manager())
                            groups = sm->getDatasetCameraGroups();
                    },
                    []() {});
                return groups;
            }
            if (const auto* sm = get_scene_manager())
                return sm->getDatasetCameraGroups();
            return {};
        }

        std::vector<CameraMaskSpec> get_dataset_camera_masks_marshaled() {
            auto read = []() -> std::vector<CameraMaskSpec> {
                if (const auto* pm = get_parameter_manager())
                    return pm->copyDatasetConfig().camera_masks;
                return {};
            };
            if (auto* viewer = get_visualizer(); viewer && !viewer->isOnViewerThread()) {
                std::vector<CameraMaskSpec> masks;
                nb::gil_scoped_release release;
                vis::post_work_and_wait(
                    [viewer](vis::Visualizer::WorkItem work) { return viewer->postWork(std::move(work)); },
                    [&masks, &read]() { masks = read(); },
                    []() {});
                return masks;
            }
            return read();
        }

        CameraMaskSpec parse_python_camera_mask_spec(const nb::handle item) {
            if (nb::isinstance<nb::str>(item)) {
                const auto raw = nb::cast<std::string>(item);
                auto parsed = lfs::core::param::parse_camera_mask_spec(raw);
                if (!parsed)
                    throw std::invalid_argument(std::format("Invalid camera mask specification: '{}'", raw));
                return std::move(*parsed);
            }
            if (nb::isinstance<nb::dict>(item)) {
                const auto d = nb::borrow<nb::dict>(item);
                const std::string camera = d.contains("camera") && !d["camera"].is_none()
                                               ? nb::cast<std::string>(d["camera"])
                                               : std::string{};
                if (!d.contains("file") || d["file"].is_none())
                    throw std::invalid_argument("Camera mask entry requires a 'file' path");
                const std::string file = nb::cast<std::string>(d["file"]);
                if (file.empty())
                    throw std::invalid_argument("Camera mask 'file' path must not be empty");
                return CameraMaskSpec{.camera = camera, .file = lfs::core::utf8_to_path(file)};
            }
            if (nb::isinstance<nb::tuple>(item) || nb::isinstance<nb::list>(item)) {
                const auto seq = nb::borrow<nb::sequence>(item);
                if (nb::len(seq) != 2)
                    throw std::invalid_argument("Camera mask tuple must be (camera, file)");
                const std::string camera = seq[0].is_none() ? std::string{} : nb::cast<std::string>(seq[0]);
                const std::string file = nb::cast<std::string>(seq[1]);
                if (file.empty())
                    throw std::invalid_argument("Camera mask file path must not be empty");
                return CameraMaskSpec{.camera = camera, .file = lfs::core::utf8_to_path(file)};
            }
            throw std::invalid_argument("Camera mask entry must be a string, (camera, file) pair, or dict");
        }

        void set_active_strategy(const std::string_view strategy) {
            if (auto* viewer = get_visualizer(); viewer && !viewer->isOnViewerThread()) {
                // Admission and preset mutation must share the viewer queue with
                // trainer reset/replacement. Own the argument while the worker waits.
                const std::string requested(strategy);
                nb::gil_scoped_release release;
                vis::post_work_and_wait(
                    [viewer](vis::Visualizer::WorkItem work) { return viewer->postWork(std::move(work)); },
                    [requested] { set_active_strategy(requested); },
                    []() {});
                return;
            }
            const auto canonical_strategy = core::param::canonical_strategy_name(strategy);
            if (canonical_strategy.empty())
                throw std::invalid_argument("Strategy must be 'mcmc', 'mrnf', or 'igs+'");
            if (const auto* tm = get_trainer_manager(); tm && !tm->canChangeStrategy(canonical_strategy))
                throw std::invalid_argument(LOC("training.reset_before_strategy_change"));

            if (auto* pm = get_parameter_manager()) {
                pm->modifyActiveParams([&](auto&) {
                    pm->setActiveStrategy(canonical_strategy);
                    // Presets retain independent editable values. A stale GUT
                    // value in the destination IGS+ slot must not survive a
                    // GUI/Python-driven strategy reset into an invalid state.
                    if (canonical_strategy == core::param::kStrategyIGSPlus)
                        pm->getActiveParams().gut = false;
                });
            } else {
                get_default_params() = core::param::OptimizationParameters::defaults_for_strategy(canonical_strategy);
            }
        }

        void set_active_training_profile(const std::string_view profile) {
            const auto canonical = core::param::canonical_training_profile_name(profile);
            if (canonical.empty())
                throw std::invalid_argument("training_profile must be 'sfm' or 'lidar'");
            if (const auto meta = PropertyRegistry::instance().get_property("optimization", "training_profile");
                meta && meta->needs_restart()) {
                if (const auto* tm = get_trainer_manager()) {
                    const auto* current_params = get_parameter_manager()
                                                     ? &get_parameter_manager()->getActiveParams()
                                                     : &get_default_params();
                    const std::any current_val = current_params->training_profile;
                    const std::any new_val = std::string(canonical);
                    if (!tm->canChangeProperty(*meta, current_val, new_val)) {
                        throw std::invalid_argument(
                            LOCF("training.reset_before_param_change", core::prop::property_display_name(*meta)));
                    }
                }
            }
            modify_params([target = std::string(canonical)](auto& p) {
                auto candidate = p;
                candidate.apply_training_profile(target);
                if (const auto error = candidate.validate(); !error.empty())
                    throw std::invalid_argument(error);
                if (const auto* tm = get_trainer_manager()) {
                    if (auto error = tm->validateTemporalOptimizationEdit(candidate); !error.empty())
                        throw std::invalid_argument(error);
                }
                p = std::move(candidate);
            });
        }

        void set_active_training_schedule(const std::string_view schedule) {
            const auto canonical = core::param::canonical_training_schedule_name(schedule);
            if (canonical.empty())
                throw std::invalid_argument("training_schedule must be 'fast' or 'linear'");
            auto* const pm = get_parameter_manager();
            if (const auto meta = PropertyRegistry::instance().get_property("optimization", "training_schedule");
                meta && meta->needs_restart()) {
                if (const auto* tm = get_trainer_manager()) {
                    const auto* current_params = pm ? &pm->getActiveParams() : &get_default_params();
                    const std::any current_val = current_params->training_schedule;
                    const std::any new_val = std::string(canonical);
                    if (!tm->canChangeProperty(*meta, current_val, new_val)) {
                        throw std::invalid_argument(
                            LOCF("training.reset_before_param_change", core::prop::property_display_name(*meta)));
                    }
                }
            }
            if (!pm) {
                modify_params([canonical](auto& p) { p.apply_training_schedule(canonical); });
                return;
            }
            const auto changes = write_tracking_changes(
                "optimization", pm->getActiveParams(), [&](auto&) { pm->setTrainingSchedule(canonical); });
            notify_changes("optimization", changes);
            // A count typed earlier no longer holds the run back from following the views.
            if (canonical == core::param::kTrainingScheduleFast &&
                core::param::is_mrnf_strategy(pm->getActiveStrategy()) && get_auto_schedule_static_manual_override())
                static_cast<void>(clear_auto_schedule_manual_override_and_reconcile());
        }
    } // namespace

    bool PyOptimizationParams::has_params() const {
        auto* pm = get_parameter_manager();
        return pm != nullptr;
    }

    core::param::OptimizationParameters& PyOptimizationParams::params() {
        auto* pm = get_parameter_manager();
        if (!pm) {
            return get_default_params();
        }
        return pm->getActiveParams();
    }

    const core::param::OptimizationParameters& PyOptimizationParams::params() const {
        auto* pm = get_parameter_manager();
        if (!pm) {
            return get_default_params();
        }
        return pm->getActiveParams();
    }

    nb::object PyOptimizationParams::get(const std::string& prop_id) const {
        if (prop_id == "raster_backend")
            return nb::cast(std::string(training_backend_descriptor(params().raster_backend()).wire_name));
        auto meta = PropertyRegistry::instance().get_property("optimization", prop_id);
        if (!meta) {
            throw std::runtime_error("Unknown property: " + prop_id);
        }

        if (auto* tm = get_trainer_manager(); tm && tm->isFixedTemporalProperty(prop_id))
            return nb::cast(false);
        auto p = params();
        p.resolve_mrnf_capacity_defaults();
        auto ref = PropertyObjectRef::cpp(&p);
        std::any value = meta->getter(ref);

        switch (meta->type) {
        case PropType::Bool:
            return nb::cast(std::any_cast<bool>(value));
        case PropType::Int:
            return nb::cast(std::any_cast<int>(value));
        case PropType::Float:
            return nb::cast(std::any_cast<float>(value));
        case PropType::String:
            return nb::cast(std::any_cast<std::string>(value));
        case PropType::SizeT:
            return nb::cast(std::any_cast<size_t>(value));
        case PropType::Enum:
            return nb::cast(std::any_cast<int>(value));
        default:
            throw std::runtime_error("Unsupported property type");
        }
    }

    nb::object PyOptimizationParams::builtin_default(const std::string& prop_id) const {
        if (prop_id == "bg_color") {
            const auto source = OptimizationParameters::defaults_for_strategy(params().strategy);
            return nb::make_tuple(source.bg_color[0], source.bg_color[1], source.bg_color[2]);
        }
        auto meta = PropertyRegistry::instance().get_property("optimization", prop_id);
        if (!meta) {
            throw std::runtime_error("Unknown property: " + prop_id);
        }

        const std::any value = resolve_optimization_builtin_default(*meta, params());

        switch (meta->type) {
        case PropType::Bool:
            return nb::cast(std::any_cast<bool>(value));
        case PropType::Int:
            return nb::cast(std::any_cast<int>(value));
        case PropType::Float:
            return nb::cast(std::any_cast<float>(value));
        case PropType::String:
            return nb::cast(std::any_cast<std::string>(value));
        case PropType::SizeT:
            return nb::cast(std::any_cast<size_t>(value));
        case PropType::Enum:
            return nb::cast(std::any_cast<int>(value));
        default:
            throw std::runtime_error("Unsupported property type");
        }
    }

    void PyOptimizationParams::set_scaled_iterations_cpp(
        const size_t target, const bool manual_override) {
        auto meta = PropertyRegistry::instance().get_property("optimization", "iterations");
        if (!meta)
            throw std::runtime_error("Unknown property: iterations");
        if (meta->is_readonly())
            throw std::runtime_error("Property is read-only: iterations");

        const std::any new_value = target;
        if (meta->needs_restart()) {
            if (const auto* tm = get_trainer_manager()) {
                auto current_ref = PropertyObjectRef::cpp(&params());
                auto current_val = meta->getter(current_ref);
                if (!tm->canChangeProperty(*meta, current_val, new_value)) {
                    throw std::invalid_argument(LOCF(
                        "training.reset_before_param_change",
                        core::prop::property_display_name(*meta)));
                }
            }
        }
        if (const auto* tm = get_trainer_manager(); tm && tm->rejectsIterationLimit(target)) {
            throw std::invalid_argument(LOC("training.iterations_must_exceed_current"));
        }

        std::optional<std::string_view> manual_temporal_strategy;
        if (temporal_training_scene()) {
            if (const auto* const manager = get_parameter_manager())
                manual_temporal_strategy = manager->getActiveStrategy();
        }
        const bool selects_schedule = !vis::ParameterManager::runInProgress() && !temporal_training_scene();
        modify_params([&](auto& p) {
            // Before a run, a new count scales the classic schedule. The default count brings back the default steps
            // themselves, because scaling a shorter schedule back up would round them.
            auto source = p;
            const bool selects_linear =
                selects_schedule && target != p.iterations && core::param::is_mrnf_strategy(p.strategy);
            if (selects_schedule && target != p.iterations) {
                if (p.fast_schedule) {
                    source = vis::ParameterManager::classicSchedule(p);
                } else if (core::param::is_mrnf_strategy(p.strategy)) {
                    auto defaults = p;
                    defaults.apply_classic_mrnf_schedule_defaults(p.image_count_scaler);
                    if (target == defaults.iterations)
                        source = std::move(defaults);
                }
            }
            auto candidate = source.scaled_to_iterations(target);
            auto candidate_ref = PropertyObjectRef::cpp(&candidate);
            meta->setter(candidate_ref, new_value);
            if (selects_linear)
                candidate.training_schedule = std::string(core::param::kTrainingScheduleLinear);
            if (const auto error = candidate.validate(); !error.empty())
                throw std::invalid_argument(error);
            if (const auto* tm = get_trainer_manager()) {
                if (auto error = tm->validateTemporalOptimizationEdit(candidate); !error.empty())
                    throw std::invalid_argument(error);
            }
            p = std::move(candidate);
        },
                      manual_temporal_strategy);

        if (manual_override) {
            if (auto* const manager = get_trainer_manager();
                manager && !temporal_training_scene()) {
                manager->markAutoScheduleStaticManualOverride();
            }
        }
    }

    void PyOptimizationParams::set_scaled_iterations(
        const size_t target, const bool manual_override) {
        on_viewer_thread([this, target, manual_override] {
            nb::gil_scoped_acquire gil;
            set_scaled_iterations_cpp(target, manual_override);
        });
    }

    void PyOptimizationParams::set(const std::string& prop_id, nb::object value) {
        if (prop_id == "raster_backend") {
            if (!nb::isinstance<nb::str>(value))
                throw std::invalid_argument("Training raster_backend must be a string: 3dgs or 3dgut");
            const auto name = nb::cast<std::string>(value);
            const auto backend = parse_training_backend(name);
            if (!backend)
                throw std::invalid_argument("Unknown training raster_backend: " + name);
            // Reuse the gut property setter and its notification contract.
            set("gut", nb::cast(*backend == RasterBackendId::ThreeDGUT));
            return;
        }
        auto meta = PropertyRegistry::instance().get_property("optimization", prop_id);
        if (!meta) {
            throw std::runtime_error("Unknown property: " + prop_id);
        }

        if (meta->is_readonly()) {
            throw std::runtime_error("Property is read-only: " + prop_id);
        }

        if (prop_id == "strategy") {
            const std::any old_value = params().strategy;
            set_active_strategy(nb::cast<std::string>(value));
            const std::any new_value = params().strategy;
            PropertyRegistry::instance().notify("optimization", prop_id, old_value, new_value);
            return;
        }
        if (prop_id == "training_profile") {
            set_active_training_profile(nb::cast<std::string>(value));
            return;
        }
        if (prop_id == "training_schedule") {
            set_active_training_schedule(nb::cast<std::string>(value));
            return;
        }

        std::any new_value;
        switch (meta->type) {
        case PropType::Bool:
            new_value = nb::cast<bool>(value);
            break;
        case PropType::Int:
            new_value = nb::cast<int>(value);
            break;
        case PropType::Float:
            new_value = nb::cast<float>(value);
            break;
        case PropType::String:
            new_value = nb::cast<std::string>(value);
            break;
        case PropType::SizeT:
            new_value = static_cast<size_t>(nb::cast<int64_t>(value));
            break;
        case PropType::Enum:
            new_value = nb::cast<int>(value);
            break;
        default:
            throw std::runtime_error("Unsupported property type");
        }

        if (auto* tm = get_trainer_manager(); tm && tm->isFixedTemporalProperty(prop_id)) {
            if (std::any_cast<bool>(new_value))
                throw std::invalid_argument(std::string(LOC("training.parameters_rejected")) + " " + core::prop::property_display_name(*meta));
            return;
        }
        if (meta->needs_restart()) {
            if (const auto* tm = get_trainer_manager()) {
                auto current_ref = PropertyObjectRef::cpp(&params());
                auto current_val = meta->getter(current_ref);
                if (!tm->canChangeProperty(*meta, current_val, new_value)) {
                    throw std::invalid_argument(LOCF("training.reset_before_param_change", core::prop::property_display_name(*meta)));
                }
            }
        }

        if (prop_id == "iterations") {
            if (const auto* tm = get_trainer_manager(); tm &&
                                                        tm->rejectsIterationLimit(std::any_cast<size_t>(new_value))) {
                throw std::invalid_argument(
                    LOC("training.iterations_must_exceed_current"));
            }
        }

        std::optional<std::string_view> manual_temporal_strategy;
        if (prop_id == "iterations" && temporal_training_scene()) {
            if (const auto* const manager = get_parameter_manager())
                manual_temporal_strategy = manager->getActiveStrategy();
        }
        modify_params([&](auto& p) {
            auto candidate = p;
            auto candidate_ref = PropertyObjectRef::cpp(&candidate);
            meta->setter(candidate_ref, new_value);
            if (prop_id == "bg_mode") {
                candidate.bg_modulation = (candidate.bg_mode == BackgroundMode::Modulation);
            }
            if (const auto error = candidate.validate(); !error.empty())
                throw std::invalid_argument(error);
            if (const auto* tm = get_trainer_manager()) {
                if (auto error = tm->validateTemporalOptimizationEdit(candidate); !error.empty())
                    throw std::invalid_argument(error);
            }
            p = std::move(candidate);
        },
                      manual_temporal_strategy);
    }

    nb::dict PyOptimizationParams::prop_info(const std::string& prop_id) const {
        auto meta = PropertyRegistry::instance().get_property("optimization", prop_id);
        if (!meta) {
            throw std::runtime_error("Unknown property: " + prop_id);
        }

        nb::dict info;
        info["id"] = meta->id;
        info["name"] = meta->name;
        info["description"] = meta->description;
        info["group"] = meta->group;
        info["readonly"] = meta->is_readonly();
        info["live_update"] = meta->is_live_update();
        info["needs_restart"] = meta->needs_restart();
        info["advanced"] = meta->is_advanced();
        info["locale_key"] = meta->ui_locale_key;
        info["tooltip_key"] = meta->ui_tooltip_key;
        info["step"] = meta->step;
        if (meta->ui_precision) {
            info["precision"] = *meta->ui_precision;
        }

        const auto default_source = copy_optimization_default_source();
        const std::any default_value = resolve_optimization_default(*meta, default_source);

        switch (meta->type) {
        case PropType::Float:
            info["type"] = "float";
            info["min"] = meta->min_value.value();
            info["max"] = meta->max_value.value();
            info["default"] = std::any_cast<float>(default_value);
            break;
        case PropType::Int:
            info["type"] = "int";
            info["min"] = static_cast<int>(meta->min_value.value());
            info["max"] = static_cast<int>(meta->max_value.value());
            info["default"] = std::any_cast<int>(default_value);
            break;
        case PropType::SizeT:
            info["type"] = "int";
            info["min"] = static_cast<int64_t>(meta->min_value.value());
            info["max"] = static_cast<int64_t>(meta->max_value.value());
            info["default"] = static_cast<int64_t>(std::any_cast<size_t>(default_value));
            break;
        case PropType::Bool:
            info["type"] = "bool";
            info["default"] = std::any_cast<bool>(default_value);
            break;
        case PropType::String:
            info["type"] = "string";
            info["default"] = std::any_cast<std::string>(default_value);
            break;
        case PropType::Enum:
            info["type"] = "enum";
            info["default"] = std::any_cast<int>(default_value);
            info["default_identifier"] = enum_identifier(*meta, std::any_cast<int>(default_value));
            {
                nb::list items;
                for (const auto& ei : meta->enum_items) {
                    nb::dict item;
                    item["name"] = ei.name;
                    item["identifier"] = ei.identifier;
                    item["value"] = ei.value;
                    item["locale_key"] = ei.locale_key;
                    items.append(item);
                }
                info["items"] = items;
            }
            break;
        default:
            info["type"] = "unknown";
            break;
        }

        return info;
    }

    void PyOptimizationParams::reset(const std::string& prop_id) {
        auto meta = PropertyRegistry::instance().get_property("optimization", prop_id);
        if (!meta) {
            throw std::runtime_error("Unknown property: " + prop_id);
        }
        if (meta->is_readonly()) {
            throw std::runtime_error("Property is read-only: " + prop_id);
        }

        if (prop_id == "training_profile") {
            set_active_training_profile(core::param::kTrainingProfileSfm);
            return;
        }
        if (prop_id == "training_schedule") {
            set_active_training_schedule(
                OptimizationParameters::defaults_for_strategy(params().strategy).training_schedule);
            return;
        }

        auto default_source = copy_optimization_default_source();
        if (core::param::canonical_training_profile_name(params().training_profile) ==
                core::param::kTrainingProfileLidar &&
            core::param::canonical_training_profile_name(default_source.training_profile) !=
                core::param::kTrainingProfileLidar) {
            default_source.apply_training_profile(core::param::kTrainingProfileLidar);
        }
        std::any default_val = resolve_optimization_default(*meta, default_source);
        if (is_mrnf_strategy(default_source.strategy) &&
            (prop_id == "grow_fraction" || prop_id == "shs_lr")) {
            default_val = -1.0f;
        }
        modify_params([&](auto& p) {
            auto ref = PropertyObjectRef::cpp(&p);
            meta->setter(ref, default_val);
        });
    }

    nb::list PyOptimizationParams::properties() const {
        const auto group = PropertyRegistry::instance().get_group_snapshot("optimization");
        if (!group) {
            return nb::list();
        }

        nb::list result;
        for (const auto& prop : group->properties) {
            nb::dict item;
            item["id"] = prop.id;
            item["name"] = prop.name;
            item["group"] = prop.group;
            item["value"] = get(prop.id);
            result.append(item);
        }
        return result;
    }

    nb::dict PyOptimizationParams::get_all_properties() const {
        nb::dict result;
        const auto group = PropertyRegistry::instance().get_group_snapshot("optimization");
        if (!group) {
            return result;
        }

        nb::module_ props_module = nb::module_::import_("lfs_plugins.props");
        const auto default_source = copy_optimization_default_source();

        for (const auto& meta : group->properties) {
            nb::object prop_obj;
            const std::any default_value = resolve_optimization_default(meta, default_source);

            switch (meta.type) {
            case PropType::Float: {
                nb::object cls = props_module.attr("FloatProperty");
                prop_obj = cls(
                    nb::arg("default") = std::any_cast<float>(default_value),
                    nb::arg("min") = static_cast<float>(meta.min_value.value()),
                    nb::arg("max") = static_cast<float>(meta.max_value.value()),
                    nb::arg("step") = static_cast<float>(meta.step),
                    nb::arg("name") = meta.name,
                    nb::arg("description") = meta.description);
                break;
            }
            case PropType::Int: {
                nb::object cls = props_module.attr("IntProperty");
                prop_obj = cls(
                    nb::arg("default") = std::any_cast<int>(default_value),
                    nb::arg("min") = static_cast<int>(meta.min_value.value()),
                    nb::arg("max") = static_cast<int>(meta.max_value.value()),
                    nb::arg("step") = static_cast<int>(meta.step),
                    nb::arg("name") = meta.name,
                    nb::arg("description") = meta.description);
                break;
            }
            case PropType::SizeT: {
                nb::object cls = props_module.attr("IntProperty");
                prop_obj = cls(
                    nb::arg("default") = static_cast<int>(std::any_cast<size_t>(default_value)),
                    nb::arg("min") = static_cast<int>(meta.min_value.value()),
                    nb::arg("max") = static_cast<int>(meta.max_value.value()),
                    nb::arg("step") = static_cast<int>(meta.step),
                    nb::arg("name") = meta.name,
                    nb::arg("description") = meta.description);
                break;
            }
            case PropType::Bool: {
                nb::object cls = props_module.attr("BoolProperty");
                prop_obj = cls(
                    nb::arg("default") = std::any_cast<bool>(default_value),
                    nb::arg("name") = meta.name,
                    nb::arg("description") = meta.description);
                break;
            }
            case PropType::String: {
                nb::object cls = props_module.attr("StringProperty");
                prop_obj = cls(
                    nb::arg("default") = std::any_cast<std::string>(default_value),
                    nb::arg("name") = meta.name,
                    nb::arg("description") = meta.description);
                break;
            }
            case PropType::Enum: {
                nb::object cls = props_module.attr("EnumProperty");
                nb::list items;
                const int default_enum = std::any_cast<int>(default_value);
                const auto default_id = enum_identifier(meta, default_enum);
                for (const auto& item : meta.enum_items) {
                    items.append(nb::make_tuple(item.identifier, item.name, ""));
                }
                prop_obj = cls(
                    nb::arg("items") = items,
                    nb::arg("default") = default_id,
                    nb::arg("name") = meta.name,
                    nb::arg("description") = meta.description);
                break;
            }
            default:
                continue;
            }

            result[meta.id.c_str()] = prop_obj;
        }

        return result;
    }

    bool PyDatasetConfig::has_params() const {
        return get_trainer_manager() != nullptr;
    }

    bool PyDatasetConfig::can_edit() const {
        return on_viewer_thread([]() {
            const auto* tm = get_trainer_manager();
            if (!tm)
                return false;
            return tm->hasTrainer() && tm->isDatasetEditable();
        });
    }

    std::string PyDatasetConfig::init_path() const {
        const auto* tm = get_trainer_manager();
        if (!tm || !tm->hasTrainer())
            return {};
#if LFS_BUILD_TRAINER
        const auto* trainer = tm->getTrainer();
        return trainer ? trainer->getParams().init_path.value_or(std::string{}) : std::string{};
#else
        return {};
#endif
    }

    core::param::DatasetConfig& PyDatasetConfig::params() {
        auto* tm = get_trainer_manager();
        if (!tm) {
            throw std::runtime_error("TrainerManager not available");
        }
        return tm->getEditableDatasetParams();
    }

    core::param::DatasetConfig PyDatasetConfig::params() const {
        return on_viewer_thread([this]() -> core::param::DatasetConfig {
            const auto* tm = get_trainer_manager();
            if (!tm) {
                throw std::runtime_error("TrainerManager not available");
            }
#if LFS_BUILD_TRAINER
            if (!can_edit() && tm->hasTrainer()) {
                if (const auto* trainer = tm->getTrainer()) {
                    return trainer->getParams().dataset;
                }
            }
#endif
            if (const auto* pm = get_parameter_manager()) {
                return pm->copyDatasetConfig();
            }
            return tm->getEditableDatasetParams();
        });
    }

    nb::object PyDatasetConfig::get(const std::string& prop_id) const {
        auto meta = PropertyRegistry::instance().get_property("dataset", prop_id);
        if (!meta) {
            throw std::runtime_error("Unknown property: " + prop_id);
        }

        const auto& p = params();
        auto ref = PropertyObjectRef::cpp(const_cast<DatasetConfig*>(&p));
        std::any value = meta->getter(ref);

        switch (meta->type) {
        case PropType::Bool:
            return nb::cast(std::any_cast<bool>(value));
        case PropType::Int:
            return nb::cast(std::any_cast<int>(value));
        case PropType::Float:
            return nb::cast(std::any_cast<float>(value));
        case PropType::String:
            return nb::cast(std::any_cast<std::string>(value));
        case PropType::SizeT:
            return nb::cast(std::any_cast<size_t>(value));
        default:
            throw std::runtime_error("Unsupported property type");
        }
    }

    void PyDatasetConfig::set(const std::string& prop_id, nb::object value) {
        auto meta = PropertyRegistry::instance().get_property("dataset", prop_id);
        if (!meta) {
            throw std::runtime_error("Unknown property: " + prop_id);
        }

        if (meta->is_readonly()) {
            throw std::runtime_error("Property is read-only: " + prop_id);
        }

        std::any new_value;
        switch (meta->type) {
        case PropType::Bool:
            new_value = nb::cast<bool>(value);
            break;
        case PropType::Int:
            new_value = nb::cast<int>(value);
            break;
        case PropType::Float:
            new_value = nb::cast<float>(value);
            break;
        case PropType::String:
            new_value = nb::cast<std::string>(value);
            break;
        case PropType::SizeT:
            new_value = static_cast<size_t>(nb::cast<int64_t>(value));
            break;
        default:
            throw std::runtime_error("Unsupported property type");
        }

        std::any old_value;
        on_viewer_thread([&] {
            if (!can_edit()) {
                throw std::runtime_error("Cannot edit dataset params during training");
            }
            if (auto* pm = get_parameter_manager()) {
                pm->modifyDatasetConfig([&](DatasetConfig& p) {
                    auto ref = PropertyObjectRef::cpp(&p);
                    old_value = meta->getter(ref);
                    meta->setter(ref, new_value);
                });
            } else {
                auto& p = params();
                auto ref = PropertyObjectRef::cpp(&p);
                old_value = meta->getter(ref);
                meta->setter(ref, new_value);
            }
        });
        PropertyRegistry::instance().notify("dataset", prop_id, old_value, new_value);
    }

    nb::dict PyDatasetConfig::prop_info(const std::string& prop_id) const {
        auto meta = PropertyRegistry::instance().get_property("dataset", prop_id);
        if (!meta) {
            throw std::runtime_error("Unknown property: " + prop_id);
        }

        nb::dict info;
        info["id"] = meta->id;
        info["name"] = meta->name;
        info["description"] = meta->description;
        info["group"] = meta->group;
        info["readonly"] = meta->is_readonly();

        switch (meta->type) {
        case PropType::Float:
            info["type"] = "float";
            info["min"] = meta->min_value.value();
            info["max"] = meta->max_value.value();
            info["default"] = std::get<double>(meta->default_value.value());
            break;
        case PropType::Int:
            info["type"] = "int";
            info["min"] = static_cast<int>(meta->min_value.value());
            info["max"] = static_cast<int>(meta->max_value.value());
            info["default"] = static_cast<int>(std::get<int64_t>(meta->default_value.value()));
            break;
        case PropType::SizeT:
            info["type"] = "int";
            info["min"] = static_cast<int64_t>(meta->min_value.value());
            info["max"] = static_cast<int64_t>(meta->max_value.value());
            info["default"] = std::get<int64_t>(meta->default_value.value());
            break;
        case PropType::Bool:
            info["type"] = "bool";
            info["default"] = std::get<bool>(meta->default_value.value());
            break;
        case PropType::String:
            info["type"] = "string";
            info["default"] = std::get<std::string>(meta->default_value.value());
            break;
        default:
            info["type"] = "unknown";
            break;
        }

        return info;
    }

    nb::list PyDatasetConfig::properties() const {
        auto* group = PropertyRegistry::instance().get_group("dataset");
        if (!group) {
            return nb::list();
        }

        nb::list result;
        for (const auto& prop : group->properties) {
            nb::dict item;
            item["id"] = prop.id;
            item["name"] = prop.name;
            item["group"] = prop.group;
            item["value"] = get(prop.id);
            result.append(item);
        }
        return result;
    }

    nb::dict PyDatasetConfig::get_all_properties() const {
        nb::dict result;
        const auto* group = PropertyRegistry::instance().get_group("dataset");
        if (!group) {
            return result;
        }

        nb::module_ props_module = nb::module_::import_("lfs_plugins.props");

        for (const auto& meta : group->properties) {
            nb::object prop_obj;

            switch (meta.type) {
            case PropType::Float: {
                nb::object cls = props_module.attr("FloatProperty");
                prop_obj = cls(
                    nb::arg("default") = static_cast<float>(std::get<double>(meta.default_value.value())),
                    nb::arg("min") = static_cast<float>(meta.min_value.value()),
                    nb::arg("max") = static_cast<float>(meta.max_value.value()),
                    nb::arg("step") = static_cast<float>(meta.step),
                    nb::arg("name") = meta.name,
                    nb::arg("description") = meta.description);
                break;
            }
            case PropType::Int: {
                nb::object cls = props_module.attr("IntProperty");
                prop_obj = cls(
                    nb::arg("default") = static_cast<int>(std::get<int64_t>(meta.default_value.value())),
                    nb::arg("min") = static_cast<int>(meta.min_value.value()),
                    nb::arg("max") = static_cast<int>(meta.max_value.value()),
                    nb::arg("step") = static_cast<int>(meta.step),
                    nb::arg("name") = meta.name,
                    nb::arg("description") = meta.description);
                break;
            }
            case PropType::SizeT: {
                nb::object cls = props_module.attr("IntProperty");
                prop_obj = cls(
                    nb::arg("default") = static_cast<int>(std::get<int64_t>(meta.default_value.value())),
                    nb::arg("min") = static_cast<int>(meta.min_value.value()),
                    nb::arg("max") = static_cast<int>(meta.max_value.value()),
                    nb::arg("step") = static_cast<int>(meta.step),
                    nb::arg("name") = meta.name,
                    nb::arg("description") = meta.description);
                break;
            }
            case PropType::Bool: {
                nb::object cls = props_module.attr("BoolProperty");
                prop_obj = cls(
                    nb::arg("default") = std::get<bool>(meta.default_value.value()),
                    nb::arg("name") = meta.name,
                    nb::arg("description") = meta.description);
                break;
            }
            case PropType::String: {
                nb::object cls = props_module.attr("StringProperty");
                prop_obj = cls(
                    nb::arg("default") = std::get<std::string>(meta.default_value.value()),
                    nb::arg("name") = meta.name,
                    nb::arg("description") = meta.description);
                break;
            }
            default:
                continue;
            }

            result[meta.id.c_str()] = prop_obj;
        }

        return result;
    }

    void register_params(nb::module_& m) {
        core::param::ensure_optimization_properties_registered();
        register_dataset_properties();

        nb::enum_<MaskMode>(m, "MaskMode")
            .value("NONE", MaskMode::None)
            .value("SEGMENT", MaskMode::Segment)
            .value("IGNORE", MaskMode::Ignore)
            .value("SEGMENT_AND_IGNORE", MaskMode::SegmentAndIgnore)
            .value("ALPHA_CONSISTENT", MaskMode::AlphaConsistent);

        nb::enum_<EvalSpace>(m, "EvalSpace")
            .value("DISTORTED", EvalSpace::Distorted)
            .value("UNDISTORTED", EvalSpace::Undistorted);

        nb::enum_<EvalBitDepth>(m, "EvalBitDepth")
            .value("AUTO", EvalBitDepth::Auto)
            .value("EIGHT", EvalBitDepth::Eight)
            .value("SIXTEEN", EvalBitDepth::Sixteen)
            .value("FLOAT", EvalBitDepth::Float);

        nb::enum_<DensifyErrorMap>(m, "DensifyErrorMap")
            .value("SSIM", DensifyErrorMap::Ssim)
            .value("SSIM_CS", DensifyErrorMap::SsimCs);

        nb::enum_<NormalLossSpace>(m, "NormalLossSpace")
            .value("AUTO", NormalLossSpace::Auto)
            .value("CAMERA_OPENCV", NormalLossSpace::CameraOpenCV)
            .value("CAMERA_OPENGL", NormalLossSpace::CameraOpenGL)
            .value("WORLD", NormalLossSpace::World);

        nb::enum_<BackgroundMode>(m, "BackgroundMode")
            .value("SOLID_COLOR", BackgroundMode::SolidColor)
            .value("MODULATION", BackgroundMode::Modulation)
            .value("IMAGE", BackgroundMode::Image)
            .value("RANDOM", BackgroundMode::Random)
            .value("SKYSPHERE", BackgroundMode::Skysphere);

        m.def("training_backends", [] {
            nb::list result;
            if constexpr (!LFS_BUILD_TRAINER)
                return result;
            for (const auto& backend : core::param::kTrainingBackends) {
                nb::dict item;
                item["id"] = std::string(backend.wire_name);
                item["label"] = std::string(backend.label);
                item["viewer_backend"] = std::string(backend.viewer_name);
                item["description"] = std::string(backend.description);
                item["capabilities"] = python_backend_capabilities(backend.capabilities);
                result.append(item);
            }
            return result; }, "Available training backends and their viewer mapping");

        nb::class_<PyOptimizationParams>(m, "OptimizationParams")
            .def(nb::init<>())
            .def_prop_ro(
                "__property_group__", [](PyOptimizationParams&) { return "optimization"; }, "Property group identifier")
            .def("get", &PyOptimizationParams::get, nb::arg("name"), "Get property value by name")
            .def("builtin_default", &PyOptimizationParams::builtin_default, nb::arg("name"),
                 "Get the built-in default for the active method and step scaling")
            .def("set_scaled_iterations", &PyOptimizationParams::set_scaled_iterations, nb::arg("target"), nb::arg("manual_override") = false,
                 "Set the iteration limit and rescale its schedule together")
            .def("set", &PyOptimizationParams::set, nb::arg("name"), nb::arg("value"), "Set property value by name")
            .def("__getattr__", &PyOptimizationParams::get, nb::arg("name"), "Get property value by attribute name")
            .def("prop_info", &PyOptimizationParams::prop_info, nb::arg("prop_id"),
                 "Get metadata for a property")
            .def("reset", &PyOptimizationParams::reset, nb::arg("prop_id"),
                 "Reset property to default value")
            .def("properties", &PyOptimizationParams::properties,
                 "List all properties with their current values")
            .def("get_all_properties", &PyOptimizationParams::get_all_properties,
                 "Get all property descriptors as Python Property objects")
            .def("has_params", &PyOptimizationParams::has_params,
                 "Check if ParameterManager is available")
            .def(
                "validate", [](PyOptimizationParams& self) { return self.params().validate(); },
                "Validate parameter consistency, returns empty string if valid")
            .def_prop_ro(
                "backend_conflict",
                [](PyOptimizationParams& self) {
                    return std::string(training_backend_conflict_descriptor(
                                           self.params().backend_conflict())
                                           .id);
                },
                "Stable identifier for the selected backend incompatibility, or an empty string")
            .def_prop_ro(
                "backend_conflict_context",
                [](PyOptimizationParams& self) {
                    const auto descriptor = training_backend_conflict_descriptor(
                        self.params().backend_conflict());
                    nb::dict context;
                    if (!descriptor.id.empty()) {
                        context["id"] = std::string(descriptor.id);
                        context["backend"] = std::string(descriptor.backend_name);
                        context["feature"] = std::string(descriptor.feature_name);
                        context["fallback_backend"] =
                            std::string(descriptor.fallback_backend_name);
                    }
                    return context;
                },
                "Structured values used to render the selected backend incompatibility")
            .def_prop_ro(
                "backend_conflict_message",
                [](PyOptimizationParams& self) { return self.params().backend_conflict_message(); },
                "Native CLI message for the selected backend incompatibility, or an empty string")
            .def_prop_rw(
                "iterations",
                [](PyOptimizationParams& self) { return self.params().iterations; },
                [](PyOptimizationParams& self, size_t v) { self.set("iterations", nb::cast(v)); },
                "Maximum training iterations")
            .def_prop_rw(
                "means_lr",
                [](PyOptimizationParams& self) { return self.params().means_lr; },
                [](PyOptimizationParams& self, float v) { self.set("means_lr", nb::cast(v)); },
                "Learning rate for gaussian positions")
            .def_prop_rw(
                "means_lr_end",
                [](PyOptimizationParams& self) { return self.params().means_lr_end; },
                [](PyOptimizationParams& self, float v) { self.set("means_lr_end", nb::cast(v)); },
                "Target end learning rate for gaussian positions")
            .def_prop_rw(
                "shs_lr",
                [](PyOptimizationParams& self) { return self.params().shs_lr; },
                [](PyOptimizationParams& self, float v) { self.set("shs_lr", nb::cast(v)); },
                "Learning rate for spherical harmonics")
            .def_prop_rw(
                "opacity_lr",
                [](PyOptimizationParams& self) { return self.params().opacity_lr; },
                [](PyOptimizationParams& self, float v) { self.set("opacity_lr", nb::cast(v)); },
                "Learning rate for opacity")
            .def_prop_rw(
                "scaling_lr",
                [](PyOptimizationParams& self) { return self.params().scaling_lr; },
                [](PyOptimizationParams& self, float v) { self.set("scaling_lr", nb::cast(v)); },
                "Learning rate for gaussian scales")
            .def_prop_rw(
                "scaling_lr_end",
                [](PyOptimizationParams& self) { return self.params().scaling_lr_end; },
                [](PyOptimizationParams& self, float v) { self.set("scaling_lr_end", nb::cast(v)); },
                "Target end learning rate for gaussian scales")
            .def_prop_rw(
                "rotation_lr",
                [](PyOptimizationParams& self) { return self.params().rotation_lr; },
                [](PyOptimizationParams& self, float v) { self.set("rotation_lr", nb::cast(v)); },
                "Learning rate for rotations")
            .def_prop_rw(
                "cropbox_lr_scale",
                [](PyOptimizationParams& self) { return self.params().cropbox_lr_scale; },
                [](PyOptimizationParams& self, float v) { self.set("cropbox_lr_scale", nb::cast(v)); },
                "Scales Adam steps and refinement signals for rejected splats; strategy noise, decay, and resets remain active")
            .def_prop_rw(
                "cropbox_loss_weight",
                [](PyOptimizationParams& self) { return self.params().cropbox_loss_weight; },
                [](PyOptimizationParams& self, float v) { self.set("cropbox_loss_weight", nb::cast(v)); },
                "Scales pixel losses for camera rays outside the active crop box")
            .def_prop_rw(
                "cropbox_growth_inside",
                [](PyOptimizationParams& self) { return self.params().cropbox_growth_inside; },
                [](PyOptimizationParams& self, float v) { self.set("cropbox_growth_inside", nb::cast(v)); },
                "Share of new splats placed inside the active crop box")
            .def_prop_rw(
                "lambda_dssim",
                [](PyOptimizationParams& self) { return self.params().lambda_dssim; },
                [](PyOptimizationParams& self, float v) { self.set("lambda_dssim", nb::cast(v)); },
                "Weight for structural similarity loss")
            .def_prop_rw(
                "color_variance_weight",
                [](PyOptimizationParams& self) { return self.params().color_variance_weight; },
                [](PyOptimizationParams& self, float v) { self.set("color_variance_weight", nb::cast(v)); },
                "Reduces noise in stochastic rendering by aligning visible splat colors; 0 disables")
            .def_prop_rw(
                "color_variance_warmup_iters",
                [](PyOptimizationParams& self) { return self.params().color_variance_warmup_iters; },
                [](PyOptimizationParams& self, size_t v) { self.set("color_variance_warmup_iters", nb::cast(v)); },
                "Completed training iterations before color variance starts")
            .def_prop_rw(
                "sh_degree",
                [](PyOptimizationParams& self) { return self.params().sh_degree; },
                [](PyOptimizationParams& self, int v) { self.set("sh_degree", nb::cast(v)); },
                "Spherical harmonics degree (0-3)")
            .def_prop_rw(
                "max_cap",
                [](PyOptimizationParams& self) { return self.params().max_cap; },
                [](PyOptimizationParams& self, int v) { self.set("max_cap", nb::cast(v)); },
                "Maximum number of gaussians")
            .def_prop_ro(
                "strategy", [](PyOptimizationParams& self) { return self.params().strategy; },
                "Active optimization strategy name")
            .def(
                "set_strategy",
                [](PyOptimizationParams& /*self*/, const std::string& strategy) { set_active_strategy(strategy); },
                nb::arg("strategy"),
                "Set active strategy ('mcmc', 'mrnf', or 'igs+')")
            .def_prop_ro(
                "headless", [](PyOptimizationParams& self) { return self.params().headless; },
                "Whether running without visualization")
            .def_prop_rw(
                "enable_eval",
                [](PyOptimizationParams& self) { return self.params().enable_eval; },
                [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.enable_eval = v; }); },
                "Enable evaluation during training")
            .def_prop_rw(
                "eval_all",
                [](PyOptimizationParams& self) { return self.params().eval_all; },
                [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.eval_all = v; }); },
                "Train on every image and evaluate all of them; no image is held out")
            .def_prop_rw(
                "eval_flip",
                [](PyOptimizationParams& self) { return self.params().eval_flip; },
                [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.eval_flip = v; }); },
                "Also compute FLIP per evaluated image and save its error map next to the evaluation images")
            .def_prop_rw(
                "eval_green_infill",
                [](PyOptimizationParams& self) { return self.params().eval_green_infill; },
                [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.eval_green_infill = v; }); },
                "Also score with opaque green filling the inside of a mesh, so a see-through surface loses score")
            .def_prop_rw(
                "eval_mask",
                [](PyOptimizationParams& self) { return self.params().eval_mask; },
                [](PyOptimizationParams& self, const std::string& v) {
                    self.set("eval_mask", nb::cast(lfs::core::param::normalize_eval_mask(v)));
                },
                "Scores only part of each evaluated image (a mesh, a box, the crop box, a mask folder, a depth range, points or a splat); training is not affected")
            .def_prop_rw(
                "eval_mask_report",
                [](PyOptimizationParams& self) { return self.params().eval_mask_report; },
                [](PyOptimizationParams&, const std::string& v) {
                    if (const auto sets = lfs::core::param::parse_eval_pixel_sets(v); !sets)
                        throw std::invalid_argument(std::format("eval_mask_report: {}", sets.error().user_message()));
                    modify_params([v](auto& p) { p.eval_mask_report = v; });
                },
                "Pixel sets scored with the evaluation mask, comma list of mask, unmasked and inverted; the first is the headline set, whose scores go to metrics.csv, the log and the training panel. Empty: the mask")
            .def_prop_rw(
                "eval_mask_opacity",
                [](PyOptimizationParams& self) { return self.params().eval_mask_opacity; },
                [](PyOptimizationParams& self, float v) { self.set("eval_mask_opacity", nb::cast(v)); },
                "Rendered opacity a pixel needs to count as covered by a splat mask; lower widens the mask past the outline, higher pulls it in")
            .def_prop_rw(
                "densify_error_map",
                [](PyOptimizationParams& self) { return self.params().densify_error_map; },
                [](PyOptimizationParams&, DensifyErrorMap v) {
                    modify_params([v](auto& p) { p.densify_error_map = v; });
                },
                "Densification error map: full SSIM or contrast-structure only")
            .def_prop_rw(
                "max_screen_share",
                [](PyOptimizationParams& self) { return self.params().max_screen_share; },
                [](PyOptimizationParams& self, float v) { self.set("max_screen_share", nb::cast(v)); },
                "Shrink Gaussians that cover more than this share of the view; 0 or 1 disables")
            .def_prop_rw(
                "screen_share_penalty",
                [](PyOptimizationParams& self) { return self.params().screen_share_penalty; },
                [](PyOptimizationParams& self, float v) { self.set("screen_share_penalty", nb::cast(v)); },
                "Soft hinge weight on log-scale for Gaussians over the screen-share cap")
            .def_prop_rw(
                "steps_scaler",
                [](PyOptimizationParams& self) { return self.params().steps_scaler; },
                [](PyOptimizationParams& self, float v) { self.set("steps_scaler", nb::cast(v)); },
                "Scale factor for training step counts")
            .def(
                "apply_step_scaling",
                [](PyOptimizationParams&, float new_scaler) {
                    const bool selects_schedule = !vis::ParameterManager::runInProgress();
                    modify_params([new_scaler, selects_schedule](auto& opt) {
                        auto candidate = selects_schedule && opt.fast_schedule
                                             ? vis::ParameterManager::classicSchedule(opt)
                                             : opt;
                        if (selects_schedule && opt.fast_schedule)
                            candidate.training_schedule = std::string(core::param::kTrainingScheduleLinear);
                        const float clamped = std::max(0.0f, new_scaler);
                        const float prev = candidate.steps_scaler;
                        if (clamped > 0.0f) {
                            const float ratio = (prev > 0.0f) ? (clamped / prev) : clamped;
                            candidate.scale_steps(ratio);
                        }
                        candidate.steps_scaler = clamped;
                        if (const auto error = candidate.validate(); !error.empty())
                            throw std::invalid_argument(error);
                        opt = std::move(candidate);
                    });
                },
                nb::arg("new_scaler"),
                "Set steps_scaler and scale all step-related parameters by the ratio")
            .def_prop_ro(
                "temporal_training", [](PyOptimizationParams&) { return temporal_training_scene() != nullptr; },
                "Whether the current trainer uses a temporal capture")
            .def_prop_ro(
                "temporal_auto_manual", [](PyOptimizationParams&) {
                    if (const auto* const manager = get_parameter_manager())
                        return manager->temporalAutoManual();
                    return false;
                },
                "Whether the temporal iteration schedule was set manually")
            .def_prop_rw("auto_schedule_locked", [](PyOptimizationParams&) { return get_auto_schedule_locked(); }, [](PyOptimizationParams&, const bool locked) { set_auto_schedule_locked_prop(locked); }, "Whether automatic training schedule reconciliation is locked")
            .def_prop_ro("auto_schedule_static_manual_override", [](PyOptimizationParams&) { return get_auto_schedule_static_manual_override(); }, "Whether static iterations have a manual override")
            .def_prop_ro("auto_schedule_unresolved_error", [](PyOptimizationParams&) { return get_auto_schedule_unresolved_error(); }, "Last unresolved automatic schedule validation error")
            .def_prop_ro("auto_schedule_generation", [](PyOptimizationParams&) { return get_auto_schedule_generation(); }, "Automatic schedule policy generation")
            .def("reconcile_auto_schedule", [](PyOptimizationParams&) { return reconcile_auto_schedule(); }, "Reconcile the training schedule with the active camera mask")
            .def("set_auto_schedule_locked", [](PyOptimizationParams&, const bool locked, const bool resume_manual) { return set_auto_schedule_locked_method(locked, resume_manual); }, nb::arg("locked"), nb::arg("resume_manual") = false, "Set the automatic schedule lock and optionally resume a temporal manual schedule")
            .def("restore_auto_schedule_locked", [](PyOptimizationParams&, const bool locked) { return restore_auto_schedule_locked_method(locked); }, nb::arg("locked"), "Restore the automatic schedule lock without reconciling parameters")
            .def("clear_auto_schedule_manual_override_and_reconcile", [](PyOptimizationParams&) { return clear_auto_schedule_manual_override_and_reconcile(); }, "Clear the static manual override and reconcile the current camera count")
            .def("auto_scale_steps", [](PyOptimizationParams&, const size_t image_count, const bool resume_manual) { auto_scale_steps_legacy(image_count, resume_manual); }, nb::arg("image_count"), nb::arg("resume_manual") = false, "Auto-scale schedules using active capture times for temporal training or image count for static training")
            .def_prop_rw("raster_backend", [](PyOptimizationParams& self) { return std::string(core::param::training_backend_descriptor(self.params().raster_backend()).wire_name); }, [](PyOptimizationParams& self, const std::string& name) { self.set("raster_backend", nb::cast(name)); }, "Training raster backend: 3dgs or 3dgut; shares storage with legacy gut")
            .def_prop_ro("backend_capabilities", [](PyOptimizationParams& self) { return python_backend_capabilities(core::param::training_backend_descriptor(self.params().raster_backend()).capabilities); }, "Verified capabilities for the selected training backend")
            .def_prop_rw("gut", [](PyOptimizationParams& self) { return self.params().gut; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.gut = v; }); }, "Enable Gaussian Unscented Transform")
            .def_prop_rw("use_exposure_correction", [](PyOptimizationParams& self) { return self.params().use_exposure_correction; }, [](PyOptimizationParams& self, bool v) { self.set("use_exposure_correction", nb::cast(v)); }, "Enable combined per-photo exposure correction")
            .def_prop_rw("exposure_correction_grid_start_iter", [](PyOptimizationParams& self) { return self.params().exposure_correction_grid_start_iter; }, [](PyOptimizationParams& self, int v) { self.set("exposure_correction_grid_start_iter", nb::cast(v)); }, "Iteration at which the local residual grid starts training")
            .def_prop_rw("use_bilateral_grid", [](PyOptimizationParams& self) { return self.params().use_bilateral_grid; }, [](PyOptimizationParams& self, bool v) { self.set("use_bilateral_grid", nb::cast(v)); }, "Enable bilateral grid color correction")
            .def_prop_rw("enable_sparsity", [](PyOptimizationParams& self) { return self.params().enable_sparsity; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.enable_sparsity = v; }); }, "Run POPSpa sparsification after training")
            .def_prop_rw("popspa_target_count", [](PyOptimizationParams& self) { return self.params().popspa_target_count; }, [](PyOptimizationParams&, int v) { modify_params([v](auto& p) { p.popspa_target_count = v; }); })
            .def_prop_rw("popspa_first_prune_count", [](PyOptimizationParams& self) { return self.params().popspa_first_prune_count; }, [](PyOptimizationParams&, int v) { modify_params([v](auto& p) { p.popspa_first_prune_count = v; }); })
            .def_prop_rw("popspa_sparsify_steps", [](PyOptimizationParams& self) { return self.params().popspa_sparsify_steps; }, [](PyOptimizationParams&, int v) { modify_params([v](auto& p) { p.popspa_sparsify_steps = v; }); })
            .def_prop_rw("popspa_refine_steps", [](PyOptimizationParams& self) { return self.params().popspa_refine_steps; }, [](PyOptimizationParams&, int v) { modify_params([v](auto& p) { p.popspa_refine_steps = v; }); })
            .def_prop_rw("popspa_projection_interval", [](PyOptimizationParams& self) { return self.params().popspa_projection_interval; }, [](PyOptimizationParams&, int v) { modify_params([v](auto& p) { p.popspa_projection_interval = v; }); })
            .def_prop_rw("popspa_seed", [](PyOptimizationParams& self) { return self.params().popspa_seed; }, [](PyOptimizationParams&, int v) { modify_params([v](auto& p) { p.popspa_seed = v; }); })
            .def_prop_rw("popspa_rho", [](PyOptimizationParams& self) { return self.params().popspa_rho; }, [](PyOptimizationParams&, float v) { modify_params([v](auto& p) { p.popspa_rho = v; }); })
            .def_prop_rw("popspa_erank_weight", [](PyOptimizationParams& self) { return self.params().popspa_erank_weight; }, [](PyOptimizationParams&, float v) { modify_params([v](auto& p) { p.popspa_erank_weight = v; }); })
            .def_prop_rw("popspa_thin_scale_weight", [](PyOptimizationParams& self) { return self.params().popspa_thin_scale_weight; }, [](PyOptimizationParams&, float v) { modify_params([v](auto& p) { p.popspa_thin_scale_weight = v; }); })
            .def_prop_rw("popspa_erank_epsilon", [](PyOptimizationParams& self) { return self.params().popspa_erank_epsilon; }, [](PyOptimizationParams&, float v) { modify_params([v](auto& p) { p.popspa_erank_epsilon = v; }); })
            .def_prop_rw("popspa_means_lr", [](PyOptimizationParams& self) { return self.params().popspa_means_lr; }, [](PyOptimizationParams&, float v) { modify_params([v](auto& p) { p.popspa_means_lr = v; }); })
            .def_prop_rw("popspa_scales_lr", [](PyOptimizationParams& self) { return self.params().popspa_scales_lr; }, [](PyOptimizationParams&, float v) { modify_params([v](auto& p) { p.popspa_scales_lr = v; }); })
            .def_prop_rw("popspa_opacities_lr", [](PyOptimizationParams& self) { return self.params().popspa_opacities_lr; }, [](PyOptimizationParams&, float v) { modify_params([v](auto& p) { p.popspa_opacities_lr = v; }); })
            .def_prop_rw("popspa_quaternions_lr", [](PyOptimizationParams& self) { return self.params().popspa_quaternions_lr; }, [](PyOptimizationParams&, float v) { modify_params([v](auto& p) { p.popspa_quaternions_lr = v; }); })
            .def_prop_rw("popspa_sh0_lr", [](PyOptimizationParams& self) { return self.params().popspa_sh0_lr; }, [](PyOptimizationParams&, float v) { modify_params([v](auto& p) { p.popspa_sh0_lr = v; }); })
            .def_prop_rw("popspa_shn_lr", [](PyOptimizationParams& self) { return self.params().popspa_shn_lr; }, [](PyOptimizationParams&, float v) { modify_params([v](auto& p) { p.popspa_shn_lr = v; }); })
            .def_prop_rw("popspa_ssim_weight", [](PyOptimizationParams& self) { return self.params().popspa_ssim_weight; }, [](PyOptimizationParams&, float v) { modify_params([v](auto& p) { p.popspa_ssim_weight = v; }); })
            .def_prop_rw("mip_filter", [](PyOptimizationParams& self) { return self.params().mip_filter; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.mip_filter = v; }); }, "Enable mip filtering (anti-aliasing)")
            .def_prop_rw("pose_opt", [](PyOptimizationParams& self) { return self.params().pose_opt; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.pose_opt = v; }); }, "Refine the training camera poses during training; the refined poses replace the cameras' own")
            .def_prop_rw("calibration_correction", [](PyOptimizationParams& self) { return self.params().calibration_correction; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.calibration_correction = v; }); }, "Fits a small, smooth warp to every training photo that absorbs what the calibration missed "
                                                                                                                                                                                                                                          "(rolling shutter, stabilization, focus breathing, a slightly wrong pose), so photos that "
                                                                                                                                                                                                                                          "disagree by a pixel no longer blur the scene. Starts at step 1000, scaled with the step "
                                                                                                                                                                                                                                          "count; evaluation scores each held-out view as rendered and, in addition, after aligning the render "
                                                                                                                                                                                                                                          "to the photo.")
            .def_prop_rw("ppisp", [](PyOptimizationParams& self) { return self.params().use_ppisp; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.use_ppisp = v; }); }, "Enable per-pixel image signal processing")
            .def_prop_rw("ppisp_exposure_from_exif", [](PyOptimizationParams& self) { return self.params().ppisp_exposure_from_exif; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.ppisp_exposure_from_exif = v; }); }, "Seed per-frame PPISP exposure from image EXIF")
            .def_prop_rw("ppisp_use_controller", [](PyOptimizationParams& self) { return self.params().ppisp_use_controller; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.ppisp_use_controller = v; }); }, "Enable PPISP controller for novel view synthesis")
            .def_prop_rw("ppisp_freeze_from_sidecar", [](PyOptimizationParams& self) { return self.params().ppisp_freeze_from_sidecar; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.ppisp_freeze_from_sidecar = v; }); }, "Freeze PPISP learning and reuse a PPISP sidecar during training")
            .def_prop_rw("ppisp_sidecar_path", [](PyOptimizationParams& self) { return lfs::core::path_to_utf8(self.params().ppisp_sidecar_path); }, [](PyOptimizationParams& self, const std::string& v) { self.params().ppisp_sidecar_path = lfs::core::utf8_to_path(v); }, "Path to a PPISP sidecar used for frozen PPISP training")
            .def_prop_rw("ppisp_controller_activation_step", [](PyOptimizationParams& self) { return self.params().ppisp_controller_activation_step; }, [](PyOptimizationParams& self, int v) { self.set("ppisp_controller_activation_step", nb::cast(v)); }, "Iteration to start controller distillation (negative = default schedule)")
            .def_prop_ro("resolved_ppisp_activation_step", [](PyOptimizationParams& self) { return core::param::SchedulePolicy(self.params()).ppisp_controller_start; }, "Resolved controller activation iteration for the current schedule")
            .def_prop_rw("ppisp_controller_lr", [](PyOptimizationParams& self) { return self.params().ppisp_controller_lr; }, [](PyOptimizationParams& self, float v) { self.set("ppisp_controller_lr", nb::cast(v)); }, "Learning rate for PPISP controller")
            .def_prop_rw("ppisp_freeze_gaussians", [](PyOptimizationParams& self) { return self.params().ppisp_freeze_gaussians_on_distill; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.ppisp_freeze_gaussians_on_distill = v; }); }, "Freeze Gaussians during controller distillation")
            .def_prop_rw("export_sky_shell", [](PyOptimizationParams& self) { return self.params().export_sky_shell; }, [](PyOptimizationParams& self, bool v) { self.set("export_sky_shell", nb::cast(v)); }, "Export the learned skysphere as a separate Gaussian shell")
            .def_prop_rw("bg_mode", [](PyOptimizationParams& self) { return self.params().bg_mode; }, [](PyOptimizationParams&, BackgroundMode v) { modify_params([v](auto& p) { p.bg_mode = v; p.bg_modulation = (v == BackgroundMode::Modulation); }); }, "Background rendering mode")
            .def_prop_rw("bg_color", [](PyOptimizationParams& self) {
                    auto& c = self.params().bg_color;
                    return std::make_tuple(c[0], c[1], c[2]); }, [](PyOptimizationParams&, std::tuple<float, float, float> v) { modify_params([v](auto& p) { p.bg_color = {std::get<0>(v), std::get<1>(v), std::get<2>(v)}; }); }, "Background color as (r, g, b) tuple")
            .def_prop_rw("bg_image_path", [](PyOptimizationParams& self) { return lfs::core::path_to_utf8(self.params().bg_image_path); }, [](PyOptimizationParams&, const std::string& v) { modify_params([&v](auto& p) { p.bg_image_path = lfs::core::utf8_to_path(v); }); }, "Path to background image")
            .def_prop_rw("random", [](PyOptimizationParams& self) { return self.params().random; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.random = v; }); }, "Use random initialization instead of SfM")
            .def_prop_rw("mask_mode", [](PyOptimizationParams& self) { return self.params().mask_mode; }, [](PyOptimizationParams& self, MaskMode v) { self.set("mask_mode", nb::cast(static_cast<int>(v))); }, "Attention mask behavior during training")
            .def_prop_rw("invert_masks", [](PyOptimizationParams& self) { return self.params().invert_masks; }, [](PyOptimizationParams& self, bool v) { self.set("invert_masks", nb::cast(v)); }, "Swap object and background in masks")
            .def_prop_rw("use_alpha_as_mask", [](PyOptimizationParams& self) { return self.params().use_alpha_as_mask; }, [](PyOptimizationParams& self, bool v) { self.set("use_alpha_as_mask", nb::cast(v)); }, "Use alpha channel from RGBA images as mask source")
            .def_prop_rw("use_depth_loss", [](PyOptimizationParams& self) { return self.params().use_depth_loss; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.use_depth_loss = v; }); }, "Load depth maps and use depth-map supervision during training")
            .def_prop_rw("depth_loss_weight", [](PyOptimizationParams& self) { return self.params().depth_loss_weight; }, [](PyOptimizationParams& self, float v) { self.set("depth_loss_weight", nb::cast(v)); }, "Weight for depth-map supervision")
            .def_prop_rw("depth_loss_mode", [](PyOptimizationParams& self) { return self.params().depth_loss_mode; }, [](PyOptimizationParams&, const std::string& v) { modify_params([v](auto& p) { p.depth_loss_mode = v; }); }, "Depth prior convention: 'ssi' (auto-detect), 'ssi-disparity', 'ssi-depth', or 'metric'")
            .def_prop_rw("depth_auto_generate", [](PyOptimizationParams& self) { return self.params().depth_auto_generate; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.depth_auto_generate = v; }); }, "Generate missing or size-mismatched depth maps with DA3 from the full-resolution images/ folder")
            .def_prop_rw("surface_consistent_depth", [](PyOptimizationParams& self) { return self.params().surface_consistent_depth; }, [](PyOptimizationParams& self, bool v) { self.set("surface_consistent_depth", nb::cast(v)); }, "Evaluate per-fragment surface depth instead of Gaussian center depth")
            .def_prop_rw("lidar_depth_weight", [](PyOptimizationParams& self) { return self.params().lidar_depth_weight; }, [](PyOptimizationParams& self, float v) { self.set("lidar_depth_weight", nb::cast(v)); }, "Calibrated metric Huber depth loss weight for LiDAR priors (0 falls back to legacy Geman-McClure)")
            .def_prop_rw("lidar_depth_late_floor", [](PyOptimizationParams& self) { return self.params().lidar_depth_late_floor; }, [](PyOptimizationParams& self, float v) { self.set("lidar_depth_late_floor", nb::cast(v)); }, "Post-45% C1 cosine anchor floor for measured LiDAR depth (0 disables late anchors)")
            .def_prop_rw("training_profile", [](PyOptimizationParams& self) { return self.params().training_profile; }, [](PyOptimizationParams&, const std::string& v) { set_active_training_profile(v); }, "Training profile preset: 'sfm' or 'lidar' (flat surface Gaussians with LiDAR depth + normal supervision)")
            .def("apply_training_profile", [](PyOptimizationParams&, const std::string& v) { set_active_training_profile(v); }, nb::arg("profile"), "Apply a named training profile ('sfm' or 'lidar')")
            .def_prop_rw("training_schedule", [](PyOptimizationParams& self) { return self.params().training_schedule; }, [](PyOptimizationParams&, const std::string& v) { set_active_training_schedule(v); }, "Training schedule preset: 'fast' (16k steps, sublinear above 300 images) or 'linear' (classic 30k steps, 10k per 100 images)")
            .def_prop_ro("supports_training_schedule", [](PyOptimizationParams& self) { return self.params().supports_automatic_schedule() && !temporal_training_scene(); }, "Whether these settings can train on the fast schedule: MRNF without GUT, LiDAR, frozen geometry and temporal data")
            .def_prop_rw("flat_init", [](PyOptimizationParams& self) { return self.params().flat_init; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.flat_init = v; }); }, "Initialize Gaussians as flat surfels aligned to point cloud surface normals")
            .def_prop_rw("flat_init_ratio", [](PyOptimizationParams& self) { return self.params().flat_init_ratio; }, [](PyOptimizationParams& self, float v) { self.set("flat_init_ratio", nb::cast(v)); }, "Initial normal-to-tangent thickness ratio when flat_init is enabled")
            .def_prop_rw("flat_init_tangent_scale", [](PyOptimizationParams& self) { return self.params().flat_init_tangent_scale; }, [](PyOptimizationParams& self, float v) { self.set("flat_init_tangent_scale", nb::cast(v)); }, "Tangent disk scale multiplier relative to local kNN spacing when flat_init is enabled")
            .def_prop_rw("max_flatness_ratio", [](PyOptimizationParams& self) { return self.params().max_flatness_ratio; }, [](PyOptimizationParams& self, float v) { self.set("max_flatness_ratio", nb::cast(v)); }, "Hard cap on s_min/s_mid flatness ratio enforced during training (0 disables)")
            .def_prop_rw("max_elongation_ratio", [](PyOptimizationParams& self) { return self.params().max_elongation_ratio; }, [](PyOptimizationParams& self, float v) { self.set("max_elongation_ratio", nb::cast(v)); }, "Upper cap on s_max/s_mid elongation ratio enforced during training to tame needle-shaped Gaussians (<= 1 disables)")
            .def_prop_rw("use_lidar_priors", [](PyOptimizationParams& self) { return self.params().use_lidar_priors; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.use_lidar_priors = v; }); }, "Project metric depth and surface normal priors on GPU directly from the seed LiDAR point cloud")
            .def_prop_rw("lidar_solid_field", [](PyOptimizationParams& self) { return self.params().lidar_solid_field; }, [](PyOptimizationParams& self, bool v) { self.set("lidar_solid_field", nb::cast(v)); }, "Enable LiDAR Solid Field (analytic TSDF, foreground/sky labels, planar gap bridging)")
            .def_prop_rw("lidar_solid_opacity", [](PyOptimizationParams& self) { return self.params().lidar_solid_opacity; }, [](PyOptimizationParams& self, float v) { self.set("lidar_solid_opacity", nb::cast(v)); }, "Band-restricted opacity completeness weight on verified LiDAR solid surfaces (0 disables)")
            .def_prop_rw("use_normal_loss", [](PyOptimizationParams& self) { return self.params().use_normal_loss; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.use_normal_loss = v; }); }, "Load normal maps and use normal-map supervision during training")
            .def_prop_rw("normal_auto_generate", [](PyOptimizationParams& self) { return self.params().normal_auto_generate; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.normal_auto_generate = v; }); }, "Generate missing or size-mismatched maps with DA3 from the full-resolution images/ folder so they work at every training resolution")
            .def_prop_rw("normal_loss_weight", [](PyOptimizationParams& self) { return self.params().normal_loss_weight; }, [](PyOptimizationParams& self, float v) { self.set("normal_loss_weight", nb::cast(v)); }, "Weight for prior normal supervision")
            .def_prop_rw("normal_prior_depth_weight", [](PyOptimizationParams& self) { return self.params().normal_prior_depth_weight; }, [](PyOptimizationParams& self, float v) { self.set("normal_prior_depth_weight", nb::cast(v)); }, "Weight for depth-derived normal prior loss (-1 auto: 0 when metric Huber LiDAR depth is active, else normal_loss_weight; 0 disables)")
            .def_prop_rw("normal_consistency_weight", [](PyOptimizationParams& self) { return self.params().normal_consistency_weight; }, [](PyOptimizationParams& self, float v) { self.set("normal_consistency_weight", nb::cast(v)); }, "Weight for depth-normal consistency supervision")
            .def_prop_rw("normal_flatten_weight", [](PyOptimizationParams& self) { return self.params().normal_flatten_weight; }, [](PyOptimizationParams& self, float v) { self.set("normal_flatten_weight", nb::cast(v)); }, "Min-axis scale flattening weight while normal supervision is active")
            .def_prop_rw("normal_start_fraction", [](PyOptimizationParams& self) { return self.params().normal_start_fraction; }, [](PyOptimizationParams& self, float v) { self.set("normal_start_fraction", nb::cast(v)); }, "Fraction of total iterations at which normal supervision starts")
            .def_prop_rw("normal_end_fraction", [](PyOptimizationParams& self) { return self.params().normal_end_fraction; }, [](PyOptimizationParams& self, float v) { self.set("normal_end_fraction", nb::cast(v)); }, "Fraction of total iterations at which normal supervision stops; 1.0 keeps it on until the end")
            .def_prop_rw("normal_loss_space", [](PyOptimizationParams& self) { return std::string(normal_loss_space_name(self.params().normal_loss_space)); }, [](PyOptimizationParams&, const std::string& v) {
                    const auto parsed = normal_loss_space_from_string(v);
                    if (!parsed) {
                        throw std::invalid_argument(
                            "normal_loss_space must be 'auto', 'camera-opencv', 'camera-opengl', or 'world'");
                    }
                    modify_params([value = *parsed](auto& p) { p.normal_loss_space = value; }); }, "Normal prior coordinate space: 'auto', 'camera-opencv', 'camera-opengl', or 'world'")
            .def_prop_rw("undistort", [](PyOptimizationParams& self) { return self.params().undistort; }, [](PyOptimizationParams&, bool v) { modify_params([v](auto& p) { p.undistort = v; }); }, "Remove lens distortion before training: each image and its mask, depth and "
                                                                                                                                                                                                   "normal map are resampled once from full resolution into a distortion-free "
                                                                                                                                                                                                   "pinhole camera, which training then uses. Alternative to --gut for distorted "
                                                                                                                                                                                                   "or non-pinhole cameras")
            .def_prop_rw("eval_space", [](PyOptimizationParams& self) { return self.params().eval_space; }, [](PyOptimizationParams&, EvalSpace v) { modify_params([v](auto& p) { p.eval_space = v; }); }, "Reference images for evaluation with --undistort: distorted = the original "
                                                                                                                                                                                                           "images, with the render warped into the original lens; undistorted = the "
                                                                                                                                                                                                           "undistorted training images")
            .def_prop_rw("eval_bit_depth", [](PyOptimizationParams& self) { return self.params().eval_bit_depth; }, [](PyOptimizationParams&, EvalBitDepth v) { modify_params([v](auto& p) { p.eval_bit_depth = v; }); }, "Grid the render is quantized to before evaluation metrics: auto = each reference "
                                                                                                                                                                                                                          "image's own encoding (8-bit, 16-bit or float)")
            .def_prop_ro("save_steps", [](PyOptimizationParams& self) -> std::vector<size_t> { return self.params().save_steps; }, "List of iterations at which to save the project (project.licht)")
            .def_prop_rw("keep_all_checkpoints", [](PyOptimizationParams& self) { return self.params().keep_all_checkpoints; }, [](PyOptimizationParams&, bool value) { modify_params([value](auto& p) { p.keep_all_checkpoints = value; }); }, "Keep every training checkpoint; otherwise replace the superseded checkpoint and preserve existing history")
            .def("add_save_step", [](PyOptimizationParams&, size_t step) { modify_params([step](auto& p) {
                                                                               if (std::find(p.save_steps.begin(), p.save_steps.end(), step) == p.save_steps.end()) {
                                                                                   p.save_steps.push_back(step);
                                                                                   std::sort(p.save_steps.begin(), p.save_steps.end());
                                                                               }
                                                                           }); }, nb::arg("step"), "Add a save step (ignored if duplicate)")
            .def("remove_save_step", [](PyOptimizationParams&, size_t step) { modify_params([step](auto& p) {
                                                                                  p.save_steps.erase(std::remove(p.save_steps.begin(), p.save_steps.end(), step), p.save_steps.end());
                                                                              }); }, nb::arg("step"), "Remove a save step")
            .def("clear_save_steps", [](PyOptimizationParams&) { modify_params([](auto& p) { p.save_steps.clear(); }); }, "Clear all save steps")
            .def_prop_ro("eval_steps", [](PyOptimizationParams& self) -> std::vector<size_t> { return self.params().eval_steps; }, "List of iterations at which to run evaluation")
            .def("add_eval_step", [](PyOptimizationParams&, size_t step) { modify_params([step](auto& p) {
                                                                               if (std::find(p.eval_steps.begin(), p.eval_steps.end(), step) == p.eval_steps.end()) {
                                                                                   p.eval_steps.push_back(step);
                                                                                   std::sort(p.eval_steps.begin(), p.eval_steps.end());
                                                                               }
                                                                           }); }, nb::arg("step"), "Add an eval step (ignored if duplicate)")
            .def("remove_eval_step", [](PyOptimizationParams&, size_t step) { modify_params([step](auto& p) {
                                                                                  p.eval_steps.erase(std::remove(p.eval_steps.begin(), p.eval_steps.end(), step), p.eval_steps.end());
                                                                              }); }, nb::arg("step"), "Remove an eval step")
            .def("clear_eval_steps", [](PyOptimizationParams&) { modify_params([](auto& p) { p.eval_steps.clear(); }); }, "Clear all eval steps");

        m.def(
            "optimization_params", []() { return PyOptimizationParams{}; },
            "Get the optimization parameters object");

        nb::class_<PyDatasetConfig>(m, "DatasetParams")
            .def(nb::init<>())
            .def_prop_ro(
                "__property_group__", [](PyDatasetConfig&) { return "dataset"; }, "Property group identifier")
            .def("get", &PyDatasetConfig::get, nb::arg("name"), "Get property value by name")
            .def("set", &PyDatasetConfig::set, nb::arg("name"), nb::arg("value"), "Set property value by name")
            .def("prop_info", &PyDatasetConfig::prop_info, nb::arg("prop_id"), "Get metadata for a property")
            .def("properties", &PyDatasetConfig::properties, "List all properties with their current values")
            .def("get_all_properties", &PyDatasetConfig::get_all_properties,
                 "Get all property descriptors as Python Property objects")
            .def("has_params", &PyDatasetConfig::has_params,
                 "Check if TrainerManager is available")
            .def("can_edit", &PyDatasetConfig::can_edit,
                 "Check if dataset params can be edited (before training starts)")
            .def_prop_ro(
                "data_path", [](const PyDatasetConfig& self) { return lfs::core::path_to_utf8(self.params().data_path); },
                "Path to training data directory")
            .def_prop_ro(
                "output_path", [](const PyDatasetConfig& self) { return lfs::core::path_to_utf8(self.params().output_path); },
                "Path for output files")
            .def_prop_ro(
                "images", [](const PyDatasetConfig& self) { return self.params().images; },
                "Subfolder name containing images")
            .def_prop_ro(
                "init_path", &PyDatasetConfig::init_path,
                "Training initialization file; empty when training starts from the dataset's points")
            .def_prop_rw(
                "test_every",
                [](const PyDatasetConfig& self) { return self.params().test_every; },
                [](PyDatasetConfig& self, int v) {
                    modify_dataset(self, [v](auto& c) {
                        if (v < 1)
                            throw std::invalid_argument("test_every must be at least 1");
                        c.test_every = v;
                    });
                },
                "Use every Nth image for testing")
            .def_prop_rw(
                "resize_factor",
                [](const PyDatasetConfig& self) { return self.params().resize_factor; },
                [](PyDatasetConfig& self, int v) {
                    modify_dataset(self, [v](auto& c) {
                        validate_resize_factor(v);
                        c.resize_factor = v;
                    });
                },
                "Image resize factor (-1 = auto)")
            .def_prop_rw(
                "max_width",
                [](const PyDatasetConfig& self) { return self.params().max_width; },
                [](PyDatasetConfig& self, int v) {
                    modify_dataset(self, [v](auto& c) {
                        if (v < 0)
                            throw std::invalid_argument("max_width must be non-negative; 0 disables the cap");
                        c.max_width = v;
                    });
                },
                "Maximum image width in pixels; 0 disables the cap")
            .def_prop_rw(
                "min_track_length",
                [](const PyDatasetConfig& self) { return self.params().min_track_length; },
                [](PyDatasetConfig& self, int v) {
                    modify_dataset(self, [v](auto& c) {
                        if (v < 0)
                            throw std::invalid_argument("min_track_length must be non-negative; 0 disables filtering");
                        c.min_track_length = v;
                    });
                },
                "Minimum COLMAP sparse point track length; 0 disables filtering")
            .def_prop_rw(
                "dataloader_seed",
                [](const PyDatasetConfig& self) { return self.params().dataloader_seed; },
                [](PyDatasetConfig& self, int v) {
                    modify_dataset(self, [v](auto& c) {
                        if (v < 0)
                            throw std::invalid_argument("dataloader_seed must be non-negative");
                        c.dataloader_seed = v;
                    });
                },
                "Seed controlling training image shuffle order")
            .def_prop_rw(
                "use_cpu_cache",
                [](const PyDatasetConfig& self) { return self.params().loading_params.use_cpu_memory; },
                [](PyDatasetConfig& self, bool v) {
                    modify_dataset(self, [v](auto& c) { c.loading_params.use_cpu_memory = v; });
                },
                "Cache images in CPU memory")
            .def_prop_rw(
                "use_16bit_color",
                [](const PyDatasetConfig& self) { return self.params().loading_params.use_16bit_color; },
                [](PyDatasetConfig& self, bool v) {
                    modify_dataset(self, [v](auto& c) { c.loading_params.use_16bit_color = v; });
                },
                "Train with 16-bit color images (HDR); caches losslessly as JPEG 2000")
            .def_prop_rw(
                "sharpen_kernel",
                [](const PyDatasetConfig& self) {
                    return std::string(lfs::core::sharpen_kernel_name(self.params().loading_params.sharpen.kernel));
                },
                [](PyDatasetConfig& self, const std::string& v) { self.set("sharpen_kernel", nb::cast(v)); },
                "Training image sharpening filter: 'usm', 'laplacian4' or 'laplacian8'")
            .def_prop_rw(
                "sharpen_amount",
                [](const PyDatasetConfig& self) { return self.params().loading_params.sharpen.amount; },
                [](PyDatasetConfig& self, float v) { self.set("sharpen_amount", nb::cast(v)); },
                "Strength of training image sharpening, 0 to 5; 0 turns it off")
            .def_prop_rw(
                "sharpen_radius",
                [](const PyDatasetConfig& self) { return self.params().loading_params.sharpen.radius; },
                [](PyDatasetConfig& self, float v) { self.set("sharpen_radius", nb::cast(v)); },
                "Blur sigma of the usm kernel in pixels of the resized image, 0.3 to 10")
            .def_prop_rw(
                "sharpen_threshold",
                [](const PyDatasetConfig& self) { return self.params().loading_params.sharpen.threshold; },
                [](PyDatasetConfig& self, float v) { self.set("sharpen_threshold", nb::cast(v)); },
                "Luma differences below this value (0 to 1) stay unsharpened")
            .def_prop_rw(
                "input_lut",
                [](const PyDatasetConfig& self) { return self.params().loading_params.input_lut; },
                [](PyDatasetConfig& self, const std::string& v) { self.set("input_lut", nb::cast(v)); },
                "Color conversion of the dataset images, evaluation included: 'builtin:<profile>' or a .cube path; "
                "empty keeps the stored colors")
            .def_prop_ro(
                "centralize_dataset",
                [](const PyDatasetConfig& self) { return self.params().centralize_dataset; },
                "Dataset centralization mode used for the last load: 'off', 'by_pointcloud', 'by_cameras'")
            .def_prop_ro(
                "camera_groups",
                [](const PyDatasetConfig&) {
                    nb::list out;
                    for (const auto& g : get_dataset_camera_groups_marshaled()) {
                        nb::dict item;
                        item["key"] = g.key;
                        item["width"] = g.width;
                        item["height"] = g.height;
                        item["image_count"] = g.image_count;
                        item["total_image_count"] = g.total_image_count;
                        item["is_folder"] = g.is_folder;
                        out.append(std::move(item));
                    }
                    return out;
                },
                "Per-camera mask target groups in the loaded dataset (camera folder or COLMAP camera ID)")
            .def_prop_ro(
                "camera_masks",
                [](const PyDatasetConfig&) {
                    nb::list out;
                    for (const auto& cm : get_dataset_camera_masks_marshaled()) {
                        const auto file_utf8 = lfs::core::path_to_utf8(cm.file);
                        nb::dict item;
                        item["camera"] = cm.camera;
                        item["file"] = file_utf8;
                        item["spec"] = cm.camera.empty() ? file_utf8 : (cm.camera + ":" + file_utf8);
                        out.append(std::move(item));
                    }
                    return out;
                },
                "Active static per-camera masks (--camera-mask=[CAMERA:]FILE)")
            .def(
                "set_camera_masks",
                [](PyDatasetConfig&, const nb::sequence specs) {
                    std::vector<CameraMaskSpec> parsed;
                    parsed.reserve(nb::len(specs));
                    for (const nb::handle entry : specs)
                        parsed.push_back(parse_python_camera_mask_spec(entry));
                    run_dataset_camera_mask_mutation([parsed = std::move(parsed)](auto& current) mutable -> lfs::Status {
                        current = std::move(parsed);
                        return {};
                    });
                },
                nb::arg("specs"),
                "Replace and apply static per-camera masks onto the loaded dataset cameras")
            .def(
                "add_camera_mask",
                [](PyDatasetConfig&, const std::string& camera, const std::string& file) {
                    if (file.empty())
                        throw std::invalid_argument("Camera mask file path must not be empty");
                    const auto candidate_path = lfs::core::utf8_to_path(file);
                    run_dataset_camera_mask_mutation([&](auto& specs) -> lfs::Status {
                        const bool exists = std::ranges::any_of(specs, [&](const CameraMaskSpec& existing) {
                            return existing.camera == camera &&
                                   lfs::io::paths_equivalent_or_lexically_equal(existing.file, candidate_path);
                        });
                        if (!exists)
                            specs.push_back(CameraMaskSpec{.camera = camera, .file = candidate_path});
                        return {};
                    });
                },
                nb::arg("camera"), nb::arg("file"),
                "Add a static per-camera mask (empty camera targets all cameras)")
            .def(
                "remove_camera_mask",
                [](PyDatasetConfig&, const size_t index) {
                    run_dataset_camera_mask_mutation(
                        [index](auto& specs) -> lfs::Status {
                            if (index >= specs.size()) {
                                return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                                    .code = lfs::ErrorCode::NotFound,
                                    .domain = lfs::ErrorDomain::App,
                                    .user_message = "Camera mask index out of range",
                                    .detection = LFS_SOURCE_SITE_CURRENT(),
                                }));
                            }
                            specs.erase(specs.begin() + static_cast<std::ptrdiff_t>(index));
                            return {};
                        },
                        /*tolerate_invalid_specs=*/true);
                },
                nb::arg("index"),
                "Remove a static per-camera mask by index")
            .def(
                "clear_camera_masks",
                [](PyDatasetConfig&, const std::optional<std::string>& camera) {
                    run_dataset_camera_mask_mutation(
                        [&camera](auto& specs) -> lfs::Status {
                            if (!camera.has_value()) {
                                specs.clear();
                            } else {
                                std::erase_if(specs, [&](const CameraMaskSpec& cm) { return cm.camera == *camera; });
                            }
                            return {};
                        },
                        /*tolerate_invalid_specs=*/true);
                },
                nb::arg("camera") = std::nullopt,
                "Clear all static per-camera masks, or only those targeting `camera`");

        m.def(
            "dataset_params", []() { return PyDatasetConfig{}; },
            "Get the dataset parameters object");

        // Property change callback
        m.def(
            "on_property_change",
            [](const std::string& property_path, nb::callable callback) {
                // Parse property_path like "optimization.means_lr"
                auto dot_pos = property_path.find('.');
                if (dot_pos == std::string::npos) {
                    throw std::runtime_error("Invalid property path. Use 'group.property' format");
                }
                std::string group_id = property_path.substr(0, dot_pos);
                std::string prop_id = property_path.substr(dot_pos + 1);

                // Wrap Python callback
                nb::object cb_obj = nb::cast<nb::object>(callback);
                auto cpp_callback = [cb_obj](const std::string& /*group*/,
                                             const std::string& /*prop*/,
                                             const std::any& old_val,
                                             const std::any& new_val) {
                    nb::gil_scoped_acquire gil;
                    try {
                        // Convert std::any to Python objects
                        nb::object py_old, py_new;
                        if (old_val.type() == typeid(float)) {
                            py_old = nb::cast(std::any_cast<float>(old_val));
                            py_new = nb::cast(std::any_cast<float>(new_val));
                        } else if (old_val.type() == typeid(int)) {
                            py_old = nb::cast(std::any_cast<int>(old_val));
                            py_new = nb::cast(std::any_cast<int>(new_val));
                        } else if (old_val.type() == typeid(bool)) {
                            py_old = nb::cast(std::any_cast<bool>(old_val));
                            py_new = nb::cast(std::any_cast<bool>(new_val));
                        } else if (old_val.type() == typeid(size_t)) {
                            py_old = nb::cast(std::any_cast<size_t>(old_val));
                            py_new = nb::cast(std::any_cast<size_t>(new_val));
                        } else if (old_val.type() == typeid(std::string)) {
                            py_old = nb::cast(std::any_cast<std::string>(old_val));
                            py_new = nb::cast(std::any_cast<std::string>(new_val));
                        } else {
                            py_old = nb::none();
                            py_new = nb::none();
                        }
                        cb_obj(py_old, py_new);
                    } catch (const std::exception& e) {
                        LOG_ERROR("Property change callback error: {}", e.what());
                    }
                };

                const size_t sub_id = PropertyRegistry::instance().subscribe(group_id, prop_id, cpp_callback);
                track_python_property_subscription(sub_id);
                return sub_id;
            },
            nb::arg("property_path"), nb::arg("callback"),
            "Register a callback for property changes. Returns subscription ID.\n"
            "Usage: lf.on_property_change('optimization.means_lr', lambda old, new: print(f'{old} -> {new}'))");

        m.def(
            "unsubscribe_property_change",
            [](size_t subscription_id) {
                PropertyRegistry::instance().unsubscribe(subscription_id);
                forget_python_property_subscription(subscription_id);
            },
            nb::arg("subscription_id"),
            "Unsubscribe from property change notifications");

        // Decorator-style callback registration
        m.def(
            "property_callback",
            [](const std::string& property_path) {
                return nb::cpp_function([property_path](nb::object func) {
                    auto dot_pos = property_path.find('.');
                    if (dot_pos == std::string::npos) {
                        throw std::runtime_error("Invalid property path. Use 'group.property' format");
                    }
                    std::string group_id = property_path.substr(0, dot_pos);
                    std::string prop_id = property_path.substr(dot_pos + 1);

                    nb::object cb_obj = func;
                    auto cpp_callback = [cb_obj](const std::string&, const std::string&,
                                                 const std::any& old_val, const std::any& new_val) {
                        nb::gil_scoped_acquire gil;
                        try {
                            nb::object py_old, py_new;
                            if (old_val.type() == typeid(float)) {
                                py_old = nb::cast(std::any_cast<float>(old_val));
                                py_new = nb::cast(std::any_cast<float>(new_val));
                            } else if (old_val.type() == typeid(int)) {
                                py_old = nb::cast(std::any_cast<int>(old_val));
                                py_new = nb::cast(std::any_cast<int>(new_val));
                            } else if (old_val.type() == typeid(bool)) {
                                py_old = nb::cast(std::any_cast<bool>(old_val));
                                py_new = nb::cast(std::any_cast<bool>(new_val));
                            } else if (old_val.type() == typeid(size_t)) {
                                py_old = nb::cast(std::any_cast<size_t>(old_val));
                                py_new = nb::cast(std::any_cast<size_t>(new_val));
                            } else if (old_val.type() == typeid(std::string)) {
                                py_old = nb::cast(std::any_cast<std::string>(old_val));
                                py_new = nb::cast(std::any_cast<std::string>(new_val));
                            } else {
                                py_old = nb::none();
                                py_new = nb::none();
                            }
                            cb_obj(py_old, py_new);
                        } catch (const std::exception& e) {
                            LOG_ERROR("Property change callback error: {}", e.what());
                        }
                    };

                    const size_t sub_id = PropertyRegistry::instance().subscribe(group_id, prop_id, cpp_callback);
                    track_python_property_subscription(sub_id);
                    return func;
                });
            },
            nb::arg("property_path"),
            "Decorator for property change handlers.\n"
            "Usage: @lf.property_callback('optimization.means_lr')\n"
            "       def on_lr_change(old_val, new_val): ...");

        m.def("_clear_property_callbacks", &clear_python_property_subscriptions);
        nb::module_::import_("atexit").attr("register")(m.attr("_clear_property_callbacks"));
    }

} // namespace lfs::python
