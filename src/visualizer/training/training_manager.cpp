/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/training_manager.hpp"
#include "core/camera_training.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/error.hpp"
#include "core/error_bus.hpp"
#include "core/error_envelope.hpp"
#include "core/error_reporter.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/guarded_task.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/optimization_properties.hpp"
#include "core/parameter_manager.hpp"
#include "core/path_utils.hpp"
#include "core/reactive/store.hpp"
#include "core/scene.hpp"
#include "core/services.hpp"
#include "core/shareable_allocation_limit.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/size_bucketed_pool.hpp"
#include "core/tensor/internal/tensor_ops.hpp"
#include "core/transform_utils.hpp"
#include "gui/gui_manager.hpp"
#include "io/camera_mask_resolver.hpp"
#include "python/gil.hpp"
#include "python/python_runtime.hpp"
#include "rendering/vulkan_external_tensor.hpp"
#include "training/camera_training_notice.hpp"
#include "training/control/command_api.hpp"
#include "training/rasterization/fast_rasterizer.hpp"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/session_colors.hpp"
#include "training/skybox_training_notice.hpp"
#include "training/training_cropbox_mask.hpp"
#include "training/training_setup.hpp"

#include "visualizer/app_store.hpp"
#include "visualizer/post_work_utils.hpp"
#include "visualizer/visualizer_impl.hpp"
#include "window/vulkan_context.hpp"
#include "window/window_manager.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <utility>

#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace lfs::vis {

    namespace {
#ifdef __GLIBC__
        std::atomic<training_memory_detail::ClearTrainerTrimHook> clear_trainer_trim_hook{nullptr};

        class HeapTrimWorker {
        public:
            HeapTrimWorker()
                : worker_([this] { run(); }) {}

            ~HeapTrimWorker() {
                shutdown();
            }

            void shutdown() {
                {
                    std::lock_guard lock(mutex_);
                    stopping_ = true;
                }
                condition_.notify_one();
                if (worker_.joinable())
                    worker_.join();
            }

            void request() {
                {
                    std::lock_guard lock(mutex_);
                    if (stopping_) {
                        if (worker_.joinable())
                            return;
                        stopping_ = false;
                        worker_ = std::thread([this] { run(); });
                    }
                    pending_ = true;
                }
                condition_.notify_one();
            }

        private:
            void run() {
                std::unique_lock lock(mutex_);
                while (true) {
                    condition_.wait(lock, [this] { return stopping_ || pending_; });
                    if (stopping_ && !pending_)
                        return;
                    pending_ = false;
                    lock.unlock();
                    if (const auto hook = clear_trainer_trim_hook.load(std::memory_order_acquire))
                        hook();
                    else
                        (void)malloc_trim(0);
                    lock.lock();
                }
            }

            std::mutex mutex_;
            std::condition_variable condition_;
            std::thread worker_;
            bool pending_ = false;
            bool stopping_ = false;
        };

        HeapTrimWorker& heap_trim_worker() {
            static HeapTrimWorker worker;
            return worker;
        }

        void shutdown_heap_trim_worker() {
            heap_trim_worker().shutdown();
        }
#else
        void shutdown_heap_trim_worker() {}
#endif
    } // namespace

    void training_memory_detail::setClearTrainerTrimHookForTesting(ClearTrainerTrimHook hook) noexcept {
#ifdef __GLIBC__
        clear_trainer_trim_hook.store(hook, std::memory_order_release);
#else
        (void)hook;
#endif
    }

    void training_memory_detail::shutdownHeapTrimWorker() noexcept {
        shutdown_heap_trim_worker();
    }

    using namespace lfs::core::events;

    namespace {
        std::optional<core::param::OptimizationParameters> ready_presentation_params(const TrainerManager& manager) {
            const auto* trainer = manager.getTrainer();
            if (!trainer || trainer->isInitialized() || manager.getState() != TrainingState::Ready)
                return std::nullopt;

            // Before Start, the editable configuration is authoritative; the
            // placeholder trainer receives these parameters in applyPendingParams.
            if (const auto* params = services().paramsOrNull(); params && params->isLoaded())
                return params->copyActiveParams();
            return manager.getEditableOptParams();
        }

        [[nodiscard]] std::vector<size_t> normalize_save_steps(std::vector<size_t> steps) {
            steps.erase(std::remove(steps.begin(), steps.end(), 0), steps.end());
            std::sort(steps.begin(), steps.end());
            steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
            return steps;
        }

        void apply_save_steps(lfs::core::param::OptimizationParameters& params,
                              const std::vector<size_t>& steps) {
            params.save_steps = steps;
            if (params.enable_eval)
                params.eval_steps = steps;
        }

        [[nodiscard]] lfs::Error training_start_error(std::string message, const lfs::ErrorCode code) {
            return lfs::make_legacy_error(std::move(message), lfs::LegacyErrorContext{
                                                                  .code = code,
                                                                  .domain = lfs::ErrorDomain::Training,
                                                                  .operation = "training.start",
                                                                  .source = LFS_SOURCE_SITE_CURRENT(),
                                                                  .operation_id = lfs::OperationId::generate(),
                                                              });
        }

        [[nodiscard]] lfs::Error training_initialization_error(std::string message) {
            return training_start_error(std::move(message), lfs::ErrorCode::FailedPrecondition);
        }

        void refreshCameraEvaluationSplit(
            std::vector<std::shared_ptr<lfs::core::Camera>> cameras,
            const core::param::TrainingParameters& params) {
            std::erase_if(cameras, [](const auto& camera) {
                return !camera || !camera->has_image();
            });
            std::sort(
                cameras.begin(), cameras.end(),
                [](const auto& lhs, const auto& rhs) {
                    if (lhs->image_name() != rhs->image_name())
                        return lhs->image_name() < rhs->image_name();
                    return lhs->uid() < rhs->uid();
                });

            lfs::training::assignEvaluationSplit(
                params, cameras, std::max(1, params.dataset.test_every));
            const size_t eval_count = static_cast<size_t>(std::ranges::count_if(
                cameras, [](const auto& camera) {
                    return camera->split() == lfs::core::CameraSplit::Eval;
                }));

            LOG_INFO(
                "Refreshed camera evaluation split: {} train, {} val images",
                cameras.size() - eval_count,
                eval_count);
        }

        [[nodiscard]] bool evaluationSplitNeedsRefresh(
            const core::param::TrainingParameters& previous,
            const core::param::TrainingParameters& next,
            const std::vector<std::shared_ptr<core::Camera>>& cameras) {
            const bool hold_out = next.optimization.holds_out_eval_images();
            return previous.optimization.holds_out_eval_images() != hold_out ||
                   previous.dataset.test_every != next.dataset.test_every ||
                   (hold_out && std::ranges::none_of(cameras, [](const auto& camera) {
                        return camera && camera->has_image() && camera->split() == core::CameraSplit::Eval;
                    }));
        }

        [[nodiscard]] lfs::Result<void> validateFreshStartCameras(
            const core::Scene* const scene,
            const core::param::TrainingParameters& start_params,
            const std::vector<std::shared_ptr<core::Camera>>& eligible_cameras,
            const bool evaluation_split_changed) {
            if (eligible_cameras.empty()) {
                return lfs::Result<void>::failure(training_start_error(
                    LOC("training.no_usable_cameras"),
                    lfs::ErrorCode::FailedPrecondition));
            }
            if (start_params.temporal_training) {
                std::unordered_set<double> capture_times;
                for (const auto& camera : eligible_cameras) {
                    const auto seconds = core::temporalObservationTime(camera.get());
                    if (!seconds) {
                        return lfs::Result<void>::failure(training_start_error(
                            std::string(seconds.error().user_message()),
                            lfs::ErrorCode::InvalidArgument));
                    }
                    capture_times.insert(*seconds);
                }
                if (capture_times.size() < 2) {
                    return lfs::Result<void>::failure(training_start_error(
                        LOC("training.temporal_two_capture_times"),
                        lfs::ErrorCode::FailedPrecondition));
                }
            }
            if (start_params.optimization.holds_out_eval_images()) {
                const bool keep_project_split =
                    start_params.resume_project && scene &&
                    std::ranges::any_of(scene->getAllCameras(), [](const auto& camera) {
                        return camera && camera->split() == lfs::core::CameraSplit::Eval;
                    });
                const bool recompute_split =
                    evaluation_split_changed ||
                    start_params.overrides.has_dataset_key("test_every") ||
                    (!keep_project_split &&
                     (start_params.overrides.has_optimization_key("enable_eval") ||
                      start_params.overrides.has_optimization_key("eval_all")));

                size_t train_count = 0;
                size_t eval_count = 0;
                if (recompute_split) {
                    const auto split_interval = static_cast<size_t>(std::max(1, start_params.dataset.test_every));
                    eval_count = (eligible_cameras.size() + split_interval - 1) / split_interval;
                    train_count = eligible_cameras.size() - eval_count;
                } else {
                    for (const auto& camera : eligible_cameras) {
                        if (!camera)
                            continue;
                        if (camera->split() == lfs::core::CameraSplit::Eval)
                            ++eval_count;
                        else
                            ++train_count;
                    }
                }
                if (train_count == 0) {
                    return lfs::Result<void>::failure(training_start_error(
                        "Evaluation split leaves no training images. Increase Test Every or disable evaluation.",
                        lfs::ErrorCode::FailedPrecondition));
                }
                if (eval_count == 0) {
                    return lfs::Result<void>::failure(training_start_error(
                        "Evaluation is enabled but the validation split is empty. Decrease Test Every or disable evaluation.",
                        lfs::ErrorCode::FailedPrecondition));
                }
            }
            return {};
        }

        [[nodiscard]] lfs::io::project::TrainingFinishReason
        toIoFinishReason(const FinishReason reason) {
            switch (reason) {
            case FinishReason::Completed:
                return lfs::io::project::TrainingFinishReason::Completed;
            case FinishReason::UserStopped:
                return lfs::io::project::TrainingFinishReason::UserStopped;
            case FinishReason::Error:
                return lfs::io::project::TrainingFinishReason::Error;
            case FinishReason::None:
                break;
            }
            return lfs::io::project::TrainingFinishReason::None;
        }

        struct SignalGilBatch {
            SignalGilBatch() {
                if (lfs::python::can_acquire_gil()) {
                    gil_ = std::make_unique<lfs::python::GilAcquire>();
                }
            }
            std::unique_ptr<lfs::python::GilAcquire> gil_;
        };

        struct LastStoredSessionPublish {
            const TrainerManager* owner = nullptr;
            bool valid = false;
            bool available = false;
            bool completed = false;
            bool stopped = false;
            bool hydrated = false;
            bool restoring = false;
            int iteration = 0;
            int max_iterations = 0;
            int num_gaussians = 0;
            std::string strategy;
            std::string restore_error;
        };

        LastStoredSessionPublish g_last_stored_session_publish;

        [[nodiscard]] FinishReason
        fromIoFinishReason(
            const lfs::io::project::TrainingFinishReason reason) {
            switch (reason) {
            case lfs::io::project::TrainingFinishReason::Completed:
                return FinishReason::Completed;
            case lfs::io::project::TrainingFinishReason::UserStopped:
                return FinishReason::UserStopped;
            case lfs::io::project::TrainingFinishReason::Error:
                return FinishReason::Error;
            case lfs::io::project::TrainingFinishReason::None:
                break;
            }
            return FinishReason::None;
        }

        template <typename Fn>
        class ScopeExit final {
        public:
            explicit ScopeExit(Fn fn) : fn_(std::move(fn)) {}
            ScopeExit(const ScopeExit&) = delete;
            ScopeExit& operator=(const ScopeExit&) = delete;

            ~ScopeExit() noexcept {
                if (active_) {
                    fn_();
                }
            }

            void release() noexcept { active_ = false; }

        private:
            Fn fn_;
            bool active_ = true;
        };

        void release_training_thread_local_cuda_caches() noexcept {
            (void)lfs::training::release_fast_rasterizer_thread_local_caches();
            (void)lfs::training::release_gsplat_rasterizer_thread_local_caches();
            (void)gsplat_lfs::release_intersect_thread_local_cache();
            (void)lfs::core::tensor_ops::release_nan_check_thread_buffers();
        }

        [[nodiscard]] std::uint64_t thread_id_for_logging(const std::thread::id id) noexcept {
            return static_cast<std::uint64_t>(std::hash<std::thread::id>{}(id));
        }

        void join_thread_if_not_current(std::jthread& thread, const std::string_view name) {
            if (!thread.joinable()) {
                return;
            }
            const auto target_id = thread_id_for_logging(thread.get_id());
            const auto caller_id = thread_id_for_logging(std::this_thread::get_id());
            LOG_DEBUG("Joining {} thread: target={}, caller={}", name, target_id, caller_id);
            if (thread.get_id() == std::this_thread::get_id()) {
                // A worker must never join itself. Detach before destruction so
                // std::jthread does not retry the self-join from its destructor.
                LOG_ERROR("Skipping self-join of {} thread", name);
                thread.detach();
                return;
            }
            thread.join();
        }

        [[nodiscard]] lfs::core::SplatTensorAllocator makeVulkanTrainingTensorAllocator(VisualizerImpl* viewer) {
            if (!viewer || !viewer->getWindowManager()) {
                return {};
            }
            auto* const context = viewer->getWindowManager()->getVulkanContext();
            if (!context || !context->externalMemoryInteropEnabled()) {
                return {};
            }

            return [context](lfs::core::TensorShape shape,
                             const size_t capacity,
                             const lfs::core::DataType dtype,
                             const std::string_view name) -> lfs::core::Tensor {
                auto allocate = [context,
                                 shape = std::move(shape),
                                 capacity,
                                 dtype,
                                 debug_name = std::string{name}]() mutable -> lfs::core::Tensor {
                    if (keepFloatShNInPooledCuda(debug_name, dtype)) {
                        auto pooled = lfs::core::Tensor::zeros_direct(
                            std::move(shape), capacity, lfs::core::Device::CUDA, dtype);
                        pooled.set_name(debug_name);
                        return pooled;
                    }
                    auto tensor = makeVulkanExternalTensor(
                        *context,
                        std::move(shape),
                        dtype,
                        capacity,
                        debug_name.c_str());
                    if (!tensor) {
                        const auto message = std::format(
                            "Vulkan-external training tensor allocation failed for '{}': {}",
                            debug_name,
                            tensor.error());
                        if (lfs::core::is_shareable_allocation_limit_message(tensor.error())) {
                            throw lfs::core::ShareableAllocationLimitError(message);
                        }
                        throw lfs::core::TensorError(message);
                    }
                    tensor->set_name(debug_name);
                    return std::move(*tensor);
                };

                // Execute directly on the calling thread: VulkanContext external-memory
                // import is thread-safe, and hopping synchronously to the viewer thread
                // while holding render_mutex_ / model_access_mutex_ deadlocks against any
                // viewer-thread render lock acquisition.
                return allocate();
            };
        }

        struct TrainingSceneInitializationRollback {
            using OwnerRunner = std::function<void(std::function<void()>)>;

            explicit TrainingSceneInitializationRollback(lfs::core::Scene& scene,
                                                         OwnerRunner run_on_owner = {},
                                                         std::function<void()> release_gpu_before_restore = {})
                : scene(&scene),
                  initial_point_cloud(scene.getInitialPointCloud()),
                  point_cloud_modified(scene.isPointCloudModified()),
                  run_on_owner(std::move(run_on_owner)),
                  release_gpu_before_restore(std::move(release_gpu_before_restore)) {
                const auto* const model_node =
                    scene.getNodeByUuid(scene.getTrainingModelNodeUuid());
                // Training starts from the dataset over a transient preview
                // (see prepareTrainingModel); a rollback binds the preview again.
                if (model_node && model_node->transient) {
                    transient_model_uuid = model_node->uuid;
                } else if (model_node && model_node->model) {
                    had_model = true;
                    model_name = model_node->name;
                    // Kept in host memory: a second device copy would raise the
                    // VRAM peak while the training storage is allocated.
                    const auto& means = model_node->model->means_raw();
                    original_model_device =
                        means.is_valid() ? means.device() : lfs::core::Device::CUDA;
                    original_model = std::make_unique<lfs::core::SplatData>(
                        model_node->model->to(lfs::core::Device::CPU));
                }

                for (const auto& camera : scene.getAllCameras()) {
                    if (camera) {
                        camera_splits.emplace_back(camera, camera->split());
                    }
                }

                if (!had_model) {
                    if (const auto* node = scene.getDatasetPointCloudNode()) {
                        point_cloud = makeRestoreNodeDesc(*node);
                        point_cloud_parent = scene.getNodeUuid(node->parent_id);
                        for (const auto child_id : node->children) {
                            const auto* child = scene.getNodeById(child_id);
                            if (child && child->cropRole())
                                crop_volumes.push_back(makeRestoreNodeDesc(*child));
                        }
                    }
                }
            }

            TrainingSceneInitializationRollback(const TrainingSceneInitializationRollback&) = delete;
            TrainingSceneInitializationRollback& operator=(const TrainingSceneInitializationRollback&) = delete;

            ~TrainingSceneInitializationRollback() {
                if (committed) {
                    return;
                }
                auto body = [this] { restore(); };
                if (run_on_owner) {
                    try {
                        run_on_owner(std::move(body));
                    } catch (const std::exception& error) {
                        LOG_ERROR("Failed to dispatch training initialization scene rollback: {}",
                                  error.what());
                    } catch (...) {
                        LOG_ERROR("Failed to dispatch training initialization scene rollback");
                    }
                } else {
                    restore();
                }
            }

            void commit() noexcept {
                committed = true;
                original_model.reset();
                point_cloud.reset();
                crop_volumes.clear();
                initial_point_cloud.reset();
                camera_splits.clear();
            }
            std::optional<core::Scene::RestoreNodeDesc> takePointCloud() { return std::exchange(point_cloud, std::nullopt); }
            core::Uuid pointCloudParent() const { return point_cloud_parent; }
            bool pointCloudWasModified() const { return point_cloud_modified; }

            void noteGraphWillMutate() noexcept { graph_mutated = true; }

        private:
            static lfs::core::Scene::RestoreNodeDesc makeRestoreNodeDesc(
                const lfs::core::SceneNode& node) {
                lfs::core::Scene::RestoreNodeDesc result{};
                result.uuid = node.uuid;
                result.type = node.type;
                result.name = node.name;
                result.parent = node.parent_id;
                result.gaussian_count = node.gaussian_count.load(std::memory_order_acquire);
                result.local_transform = node.transform();
                result.visible = node.visible.get();
                result.locked = node.locked.get();
                result.training_enabled = node.training_enabled;
                result.payload_diverged = node.payload_diverged;
                result.point_cloud_source = node.point_cloud_source;
                result.payload_hydration = node.payload_hydration;
                result.georef_pose = node.georef_pose;
                result.point_cloud = node.point_cloud;
                if (node.cropbox) {
                    result.cropbox = std::make_unique<lfs::core::CropBoxData>(*node.cropbox);
                }
                if (node.ellipsoid) {
                    result.ellipsoid = std::make_unique<lfs::core::EllipsoidData>(*node.ellipsoid);
                }
                if (node.crop_polygon) {
                    result.crop_polygon = std::make_unique<lfs::core::CropPolygonData>(*node.crop_polygon);
                }
                return result;
            }

            void releaseDeviceStorage() noexcept {
                if (!release_gpu_before_restore) {
                    return;
                }
                try {
                    release_gpu_before_restore();
                } catch (const std::exception& error) {
                    LOG_ERROR("Training rollback could not release the training storage: {}", error.what());
                } catch (...) {
                    LOG_ERROR("Training rollback could not release the training storage");
                }
            }

            // Leaves the host copy intact, so a failed upload loses nothing.
            [[nodiscard]] std::unique_ptr<lfs::core::SplatData> uploadOriginalModel() const {
                const auto allocator = makeViewerSplatTensorAllocator(/*preserve_float_shN=*/true);
                if (!allocator) {
                    return std::make_unique<lfs::core::SplatData>(
                        original_model->to(lfs::core::Device::CUDA));
                }
                // The viewport draws only Vulkan-external tensors. Moving them one by one
                // from host memory avoids a second full copy on a device that just ran out.
                auto restored = std::make_unique<lfs::core::SplatData>(
                    original_model->to(lfs::core::Device::CPU));
                lfs::core::param::TrainingParameters params;
                params.optimization.max_cap = 0;
                if (auto migrated = lfs::training::migrateTrainingModelToAllocator(params, *restored, allocator);
                    !migrated) {
                    throw std::runtime_error(migrated.error());
                }
                for (auto* const tensor :
                     {&restored->deleted(), &restored->_densification_info, &restored->_max_screen_share}) {
                    if (tensor->is_valid()) {
                        *tensor = tensor->to(lfs::core::Device::CUDA);
                    }
                }
                return restored;
            }

            void restoreOriginalModel() {
                // Observers see one change. The node is empty in between, which must
                // not resize the selection.
                lfs::core::Scene::Transaction transaction(*scene);
                std::unique_ptr<lfs::core::SplatData> replaced;
                {
                    lfs::core::Scene::Transaction staging(*scene, /*transient=*/true);
                    replaced = scene->swapNodeModel(model_name, nullptr);
                }
                // Frees the tensors but keeps the object: the strategy of a resumed
                // trainer still points at it.
                if (replaced) {
                    *replaced = lfs::core::SplatData{};
                }
                releaseDeviceStorage();

                const auto install = [&](std::unique_ptr<lfs::core::SplatData> model) {
                    if (replaced) {
                        *replaced = std::move(*model);
                        model = std::move(replaced);
                    }
                    scene->replaceNodeModel(model_name, std::move(model));
                };
                if (original_model_device != lfs::core::Device::CUDA) {
                    install(std::move(original_model));
                    return;
                }

                std::unique_ptr<lfs::core::SplatData> uploaded;
                std::string upload_error;
                try {
                    uploaded = uploadOriginalModel();
                } catch (const std::exception& error) {
                    upload_error = error.what();
                    LOG_ERROR("Training rollback could not copy model '{}' back to the device; "
                              "keeping it in host memory: {}",
                              model_name, upload_error);
                } catch (...) {
                    upload_error = "unknown error";
                    LOG_ERROR("Training rollback could not copy model '{}' back to the device; "
                              "keeping it in host memory: {}",
                              model_name, upload_error);
                }
                if (uploaded) {
                    install(std::move(uploaded));
                    original_model.reset();
                    return;
                }
                // The viewport cannot draw a host model, but saving and exporting can read it.
                install(std::move(original_model));
                lfs::ErrorBus::instance().publish({
                    .error = lfs::make_error({
                        .code = lfs::ErrorCode::ResourceExhausted,
                        .domain = lfs::ErrorDomain::Training,
                        .severity = lfs::Severity::Warning,
                        .user_message = std::format(
                            "Not enough GPU memory to display '{}' again. The model is intact in system "
                            "memory: save the project, free GPU memory, and reopen it.",
                            model_name),
                        .detail = std::move(upload_error),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }),
                    .surface = lfs::ErrorSurface::Toast,
                    .actions = {},
                    .operation_id = lfs::OperationId::generate(),
                });
            }

            void restore() noexcept {
                try {
                    for (const auto& [camera, split] : camera_splits) {
                        if (camera) {
                            camera->set_split(split);
                        }
                    }

                    if (had_model) {
                        restoreOriginalModel();
                    } else if (graph_mutated) {
                        const auto model_id = scene->getTrainingModelNodeId();
                        if (model_id != lfs::core::NULL_NODE &&
                            scene->getTrainingModelNodeUuid() != transient_model_uuid) {
                            scene->removeNodeById(model_id, false);
                        }
                        if (point_cloud) {
                            auto restored_point_cloud = std::move(*point_cloud);
                            const auto point_cloud_id =
                                scene->restoreNodeWithUuid(std::move(restored_point_cloud));
                            if (point_cloud_id != lfs::core::NULL_NODE) {
                                for (auto& volume : crop_volumes) {
                                    volume.parent = point_cloud_id;
                                    static_cast<void>(scene->restoreNodeWithUuid(std::move(volume)));
                                }
                            }
                        }
                        scene->setTrainingModelNode(scene->getNodeByUuid(transient_model_uuid)
                                                        ? transient_model_uuid
                                                        : lfs::core::Uuid{});
                    }
                    if (!had_model) {
                        releaseDeviceStorage();
                    }
                    scene->setInitialPointCloud(initial_point_cloud);
                    scene->setPointCloudModified(point_cloud_modified);
                } catch (const std::exception& error) {
                    LOG_ERROR("Failed to roll back training initialization scene changes: {}",
                              error.what());
                } catch (...) {
                    LOG_ERROR("Failed to roll back training initialization scene changes");
                }
            }

            lfs::core::Scene* scene = nullptr;
            bool had_model = false;
            lfs::core::Uuid transient_model_uuid;
            std::string model_name;
            std::unique_ptr<lfs::core::SplatData> original_model;
            lfs::core::Device original_model_device = lfs::core::Device::CUDA;
            std::optional<lfs::core::Scene::RestoreNodeDesc> point_cloud;
            core::Uuid point_cloud_parent;
            std::vector<lfs::core::Scene::RestoreNodeDesc> crop_volumes;
            std::shared_ptr<lfs::core::PointCloud> initial_point_cloud;
            bool point_cloud_modified = false;
            std::vector<std::pair<std::shared_ptr<lfs::core::Camera>, lfs::core::CameraSplit>> camera_splits;
            OwnerRunner run_on_owner;
            std::function<void()> release_gpu_before_restore;
            bool committed = false;
            bool graph_mutated = false;
        };

        // Noise infill rows come on top of max_cap and are known only once the mesh is voxelized, so the reserve then
        // follows device memory, as without a cap (0).
        [[nodiscard]] std::size_t configuredSplatCapacity(const lfs::core::param::TrainingParameters& params) {
            return params.optimization.max_cap > 0 && params.optimization.noise_infill_mesh.empty()
                       ? static_cast<std::size_t>(params.optimization.max_cap)
                       : 0;
        }

        // Rows that fit in total device memory: the reserve of a run without a configured capacity. 0 if unknown.
        [[nodiscard]] std::size_t deviceSplatCapacity(const int sh_degree) {
            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                return 0;
            }
            const std::size_t per_splat = lfs::core::SplatExportableStorage::layoutBytesPerSplat(sh_degree);
            return std::min(total_bytes / std::max<std::size_t>(per_splat, 1), std::size_t{0x7fffffff});
        }
    } // namespace

    struct TrainerManager::ResetSeed {
        core::Scene::RestoreNodeDesc point_cloud;
        core::Uuid model_uuid;
        core::Uuid parent_uuid;
        bool point_cloud_modified = false;
    };

    TrainerManager::TrainerManager() {
        setupEventHandlers();
        setupStateMachineCallbacks();
        completion_reaper_ = std::jthread([this](const std::stop_token stop_token) {
            completionReaperLoop(stop_token);
        });
        LOG_DEBUG("TrainerManager created");
    }

    TrainerManager::AutoScheduleSuspension::AutoScheduleSuspension(
        TrainerManager& manager, const bool defer_ready_publication)
        : manager_(&manager), defer_ready_publication_(defer_ready_publication) {
        manager_->auto_schedule_policy_.suspend();
        if (defer_ready_publication_)
            ++manager_->ready_publication_defer_depth_;
    }

    TrainerManager::AutoScheduleSuspension::AutoScheduleSuspension(
        AutoScheduleSuspension&& other) noexcept
        : manager_(std::exchange(other.manager_, nullptr)),
          defer_ready_publication_(std::exchange(other.defer_ready_publication_, false)) {}

    TrainerManager::AutoScheduleSuspension& TrainerManager::AutoScheduleSuspension::operator=(
        AutoScheduleSuspension&& other) noexcept {
        if (this == &other)
            return *this;
        if (manager_)
            manager_->finishAutoScheduleSuspension(defer_ready_publication_);
        manager_ = std::exchange(other.manager_, nullptr);
        defer_ready_publication_ = std::exchange(other.defer_ready_publication_, false);
        return *this;
    }

    TrainerManager::AutoScheduleSuspension::~AutoScheduleSuspension() {
        if (manager_)
            manager_->finishAutoScheduleSuspension(defer_ready_publication_);
    }

    TrainerManager::AutoScheduleSuspension TrainerManager::suspendAutoScheduleReconciliation(
        const bool defer_ready_publication) {
        return AutoScheduleSuspension(*this, defer_ready_publication);
    }

    void TrainerManager::finishAutoScheduleSuspension(const bool defer_ready_publication) {
        const bool resumed_pending = auto_schedule_policy_.resume();
        bool publish_ready = false;
        if (defer_ready_publication && ready_publication_defer_depth_ > 0) {
            --ready_publication_defer_depth_;
            if (ready_publication_defer_depth_ == 0 && deferred_ready_publication_) {
                deferred_ready_publication_ = false;
                publish_ready = trainer_ != nullptr;
            }
        }
        if (publish_ready) {
            finalizeReadyPublication();
        } else if (resumed_pending) {
            requestAutoScheduleReconciliation();
        }
    }

    void TrainerManager::finalizeReadyPublication() {
        if (!trainer_)
            return;
        auto_schedule_policy_.bindDataset(trainer_->getParams().dataset.data_path);
        {
            finalizing_ready_publication_ = true;
            ScopeExit clear_flag([this] { finalizing_ready_publication_ = false; });
            static_cast<void>(reconcileTrainingSchedule(true));
        }
        if (!state_machine_.transitionTo(TrainingState::Ready)) {
            LOG_WARN("Failed to transition to Ready");
        }
        if (viewer_)
            viewer_->bindTrainerProjectSnapshotTarget();
        internal::TrainerReady{}.emit();
    }

    void TrainerManager::publishReadySchedulePresentation() {
        if (!trainer_ || trainer_->isInitialized() || getState() != TrainingState::Ready)
            return;
        const int total = getTotalIterations();
        app_store().total_iterations.set(total);
        python::update_trainer_loaded(true, total, getCurrentIteration());
    }

    bool TrainerManager::currentManualScheduleValid() const {
        const auto* const parameters = services().paramsOrNull();
        if (!parameters || !parameters->isLoaded())
            return true;
        const auto active = parameters->copyActiveParams();
        if (!active.validate().empty())
            return false;
        if (!validateTemporalOptimizationEdit(active).empty())
            return false;
        return true;
    }

    bool TrainerManager::revalidateObsoleteAutoScheduleError() {
        const auto* const parameters = services().paramsOrNull();
        const bool temporal = trainer_ && trainer_->isTemporalTraining();
        const bool manual_mode =
            !auto_schedule_policy_.locked() ||
            (temporal ? (parameters && parameters->temporalAutoManual())
                      : auto_schedule_policy_.staticManualOverride());
        if (!manual_mode)
            return false;
        const bool cleared = auto_schedule_policy_.clearUnresolvedErrorIfObsolete(
            manual_mode, currentManualScheduleValid());
        if (cleared && viewer_)
            python::bump_scene_generation();
        return cleared;
    }

    std::string TrainerManager::autoScheduleUnresolvedError() const {
        auto error = auto_schedule_policy_.unresolvedError();
        if (error.empty())
            return error;
        const auto* const parameters = services().paramsOrNull();
        const bool temporal = trainer_ && trainer_->isTemporalTraining();
        const bool manual_mode =
            !auto_schedule_policy_.locked() ||
            (temporal ? (parameters && parameters->temporalAutoManual())
                      : auto_schedule_policy_.staticManualOverride());
        if (manual_mode && currentManualScheduleValid())
            return {};
        return error;
    }

    AutoSchedulePolicy::PrepareOptions TrainerManager::autoSchedulePrepareOptions(
        const std::span<const core::Scene::CameraTrainingFlag> mask,
        const bool mask_will_change, const bool resume_manual, const bool force) const {
        AutoSchedulePolicy::PrepareOptions options{
            .eligible = trainer_ &&
                        (getState() == TrainingState::Ready || finalizing_ready_publication_) &&
                        getCurrentIteration() == 0,
            .temporal = trainer_ && trainer_->getParams().temporal_training,
            .resume_manual = resume_manual,
            .force = force,
            .mask_will_change = mask_will_change,
            .mask_overrides = mask,
        };
        return options;
    }

    TrainerManager::PreparedAutoSchedule TrainerManager::prepareTrainingScheduleForMask(
        const std::span<const core::Scene::CameraTrainingFlag> mask,
        const bool mask_will_change) {
        auto* const parameters = services().paramsOrNull();
        if (!parameters || !scene_)
            return {};
        return auto_schedule_policy_.prepare(
            *parameters, *scene_, autoSchedulePrepareOptions(mask, mask_will_change));
    }

    TrainerManager::AutoScheduleResult TrainerManager::commitPreparedTrainingSchedule(
        PreparedAutoSchedule prepared) {
        auto* const parameters = services().paramsOrNull();
        if (!parameters)
            return {.outcome = AutoSchedulePolicy::Outcome::Skipped, .error = {}};
        auto result = auto_schedule_policy_.commit(*parameters, std::move(prepared));
        publishAutoScheduleResult(result, false);
        return result;
    }

    TrainerManager::AutoScheduleResult TrainerManager::reconcileTrainingSchedule(
        const bool surface_failure) {
        auto* const parameters = services().paramsOrNull();
        if (!parameters || !scene_)
            return {.outcome = AutoSchedulePolicy::Outcome::Skipped, .error = {}};
        auto_schedule_policy_.bindDataset(parameters->copyDatasetConfig().data_path);

        auto result = executeAutoSchedule(
            *parameters, autoSchedulePrepareOptions({}, false));
        if (result.outcome == AutoSchedulePolicy::Outcome::Skipped &&
            revalidateObsoleteAutoScheduleError()) {
            result.observable_state_changed = true;
        }
        publishAutoScheduleResult(result, surface_failure);
        return result;
    }

    TrainerManager::AutoScheduleResult TrainerManager::executeAutoSchedule(
        ParameterManager& parameters,
        const AutoSchedulePolicy::PrepareOptions& options) {
        for (int attempt = 0; attempt < 3; ++attempt) {
            auto prepared = auto_schedule_policy_.prepare(parameters, *scene_, options);
            AutoScheduleResult result;
            if (prepared.outcome() == AutoSchedulePolicy::Outcome::Failed)
                result = auto_schedule_policy_.recordFailure(std::move(prepared));
            else if (prepared.outcome() == AutoSchedulePolicy::Outcome::Applied)
                result = auto_schedule_policy_.commit(parameters, std::move(prepared));
            else
                result = {.outcome = prepared.outcome(), .error = prepared.error()};
            if (result.outcome == AutoSchedulePolicy::Outcome::Stale)
                continue;
            return result;
        }
        return {.outcome = AutoSchedulePolicy::Outcome::Stale, .error = {}};
    }

    void TrainerManager::publishAutoScheduleResult(const AutoScheduleResult& result,
                                                   const bool surface_failure) {
        if (result.applied() || result.observable_state_changed) {
            publishReadySchedulePresentation();
            if (viewer_)
                python::bump_scene_generation();
        }
        if (!surface_failure || !result.failed() || !result.observable_state_changed || !viewer_)
            return;
        if (auto* const gui = viewer_->getGuiManager()) {
            gui->enqueueToast({
                .title = LOC("window.training"),
                .message = result.error,
                .level = gui::ErrorNoticeLevel::Error,
                .fingerprint = 0x4c46534155544f00ULL ^ std::hash<std::string>{}(result.error),
            });
        }
    }

    void TrainerManager::requestAutoScheduleReconciliation(const bool defer) {
        if (viewer_ && (defer || !viewer_->isOnViewerThread())) {
            static_cast<void>(viewer_->postWork({
                .run = [this] { static_cast<void>(reconcileTrainingSchedule(true)); },
                .cancel = {},
            }));
            return;
        }
        static_cast<void>(reconcileTrainingSchedule(true));
    }

    TrainerManager::AutoScheduleResult TrainerManager::setAutoScheduleLocked(
        const bool locked, const bool resume_manual) {
        auto* const parameters = services().paramsOrNull();
        if (parameters)
            auto_schedule_policy_.bindDataset(parameters->copyDatasetConfig().data_path);
        const bool temporal_manual = parameters && parameters->temporalAutoManual();
        if (!auto_schedule_policy_.shouldRelock(locked, temporal_manual))
            return {.outcome = AutoSchedulePolicy::Outcome::Unchanged, .error = {}};
        if (!locked) {
            auto_schedule_policy_.setLocked(false);
            if (parameters)
                parameters->useClassicSchedule();
            static_cast<void>(revalidateObsoleteAutoScheduleError());
            if (viewer_)
                python::bump_scene_generation();
            return {.outcome = AutoSchedulePolicy::Outcome::Unchanged,
                    .error = {},
                    .observable_state_changed = true};
        }
        if (!parameters || !scene_)
            return {.outcome = AutoSchedulePolicy::Outcome::Skipped, .error = {}};

        parameters->releaseImportedSteps();
        auto result = executeAutoSchedule(
            *parameters,
            autoSchedulePrepareOptions({}, false, resume_manual, true));
        if (!result.failed() && result.outcome != AutoSchedulePolicy::Outcome::Stale) {
            auto_schedule_policy_.finishRelock();
            result.observable_state_changed = true;
        }
        publishAutoScheduleResult(result, false);
        return result;
    }

    bool TrainerManager::restoreAutoScheduleLocked(const bool locked) {
        if (auto_schedule_policy_.locked() == locked)
            return false;
        auto_schedule_policy_.setLocked(locked);
        if (!locked)
            static_cast<void>(revalidateObsoleteAutoScheduleError());
        if (viewer_)
            python::bump_scene_generation();
        return true;
    }

    TrainerManager::AutoScheduleResult
    TrainerManager::clearAutoScheduleManualOverrideAndReconcile() {
        auto_schedule_policy_.clearStaticManualOverrideAndMarker();
        auto* const parameters = services().paramsOrNull();
        if (!parameters || !scene_)
            return {.outcome = AutoSchedulePolicy::Outcome::Skipped, .error = {}};
        auto_schedule_policy_.bindDataset(parameters->copyDatasetConfig().data_path);
        parameters->releaseImportedSteps();
        auto result = executeAutoSchedule(
            *parameters, autoSchedulePrepareOptions({}, false));
        publishAutoScheduleResult(result, false);
        return result;
    }

    TrainerManager::AutoScheduleResult TrainerManager::applyLegacyAutoScaleSteps(
        const size_t image_count, const bool resume_manual) {
        auto* const parameters = services().paramsOrNull();
        if (!parameters)
            return {.outcome = AutoSchedulePolicy::Outcome::Skipped, .error = {}};
        auto_schedule_policy_.bindDataset(parameters->copyDatasetConfig().data_path);
        const bool temporal = trainer_ && trainer_->getParams().temporal_training;
        const bool eligible = !trainer_ ||
                              ((getState() == TrainingState::Ready || finalizing_ready_publication_) &&
                               getCurrentIteration() == 0);

        AutoScheduleResult result{.outcome = AutoSchedulePolicy::Outcome::Skipped, .error = {}};
        if (temporal && scene_) {
            result = executeAutoSchedule(
                *parameters,
                AutoSchedulePolicy::PrepareOptions{
                    .eligible = eligible,
                    .temporal = true,
                    .resume_manual = resume_manual,
                    .force = false,
                });
        } else {
            const AutoSchedulePolicy::PrepareOptions options{
                .eligible = eligible,
                .temporal = false,
                .resume_manual = resume_manual,
                .force = false,
            };
            result.outcome = AutoSchedulePolicy::Outcome::Stale;
            for (int attempt = 0; attempt < 3; ++attempt) {
                auto prepared = auto_schedule_policy_.prepareForCount(
                    *parameters, image_count, options);
                if (prepared.outcome() == AutoSchedulePolicy::Outcome::Applied) {
                    result = auto_schedule_policy_.commit(*parameters, std::move(prepared));
                } else {
                    result = {.outcome = prepared.outcome(), .error = prepared.error()};
                }
                if (result.outcome != AutoSchedulePolicy::Outcome::Stale)
                    break;
            }
        }
        publishAutoScheduleResult(result, false);
        return result;
    }

    void TrainerManager::syncAutoScheduleMarkerToCurrentScene() {
        const auto* const parameters = services().paramsOrNull();
        if (!parameters || !scene_)
            return;
        const bool temporal = trainer_ && trainer_->getParams().temporal_training;
        auto_schedule_policy_.syncMarkerToRestoredSchedule(*parameters, *scene_, temporal);
        publishReadySchedulePresentation();
        if (viewer_)
            python::bump_scene_generation();
    }

    void TrainerManager::markAutoScheduleStaticManualOverride() {
        auto_schedule_policy_.setStaticManualOverride(true);
        static_cast<void>(revalidateObsoleteAutoScheduleError());
        if (viewer_)
            python::bump_scene_generation();
    }

    // Counting undistorted views can read calibration tensors. Do it on the
    // proposed graph while a failed read can still reject the replacement.
    static bool needsSavedStaticSchedule(const lfs::training::Trainer& trainer) {
        const auto* const parameters = services().paramsOrNull();
        if (!parameters || !parameters->isLoaded() || trainer.getParams().temporal_training)
            return false;
        const auto active = parameters->copyActiveParams();
        const auto views = trainer.getScene()->getProspectiveTrainingViewCount(active.undistort, {});
        return views != 0 && !parameters->isCliStepLocked(active.strategy) &&
               active.image_count_scaler != ParameterManager::imageCountScaler(views);
    }

    void TrainerManager::preserveStaticScheduleOnReset() {
        if (trainer_ && needsSavedStaticSchedule(*trainer_)) {
            auto_schedule_policy_.bindDataset(trainer_->getParams().dataset.data_path);
            markAutoScheduleStaticManualOverride();
        }
    }

    void TrainerManager::clearAutoScheduleSession() {
        auto_schedule_policy_.clearSession();
    }

    lfs::Result<lfs::core::SplatTensorAllocator>
    TrainerManager::createTrainingSplatTensorAllocator(
        const lfs::core::param::TrainingParameters& params,
        const std::size_t min_capacity) {
        splat_interop_allocator_ = {};
        splat_interop_parent_.reset();
        splat_storage_.reset();
        lfs::core::SplatTensorAllocator tensor_allocator;

        const std::size_t configured_capacity = configuredSplatCapacity(params);
        const int sh_degree = params.optimization.sh_degree;

        // size the exportable block to live N (+ 1.5× headroom), not
        // max_cap. Virtual-reserve max_cap so densify can grow in place.
        std::size_t live_estimate = min_capacity;
        if (live_estimate == 0 && params.optimization.random) {
            live_estimate = static_cast<std::size_t>(
                std::max(params.optimization.init_num_pts, 1));
        }
        if (live_estimate == 0) {
            live_estimate = 1;
        }

        std::size_t exportable_capacity =
            lfs::core::SplatExportableStorage::growthCapacity(live_estimate, configured_capacity);
        // As in growExportableForDensify: headroom past the live rows must not
        // take the free VRAM the rasterizer arena needs. The whole block is new
        // here and coexists with the source model, so it must fit as well.
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (exportable_capacity > live_estimate &&
            cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            const std::size_t per_splat = lfs::core::SplatExportableStorage::layoutBytesPerSplat(sh_degree);
            const std::size_t headroom_bytes = (exportable_capacity - live_estimate) * per_splat;
            if (free_bytes < exportable_capacity * per_splat ||
                free_bytes < headroom_bytes + 2 * lfs::core::RasterizerMemoryArena::growth_headroom_bytes(total_bytes)) {
                exportable_capacity = live_estimate;
            }
        }
        std::size_t reserve_capacity = configured_capacity;
        if (reserve_capacity == 0) {
            reserve_capacity = std::max(deviceSplatCapacity(sh_degree), exportable_capacity);
            LOG_INFO("Exportable splat reserve derived from device memory: reserve_capacity={} "
                     "(exportable_capacity={}, sh_degree={})",
                     reserve_capacity,
                     exportable_capacity,
                     sh_degree);
        }

        VulkanContext* vk_ctx = nullptr;
        if (viewer_ && viewer_->getWindowManager()) {
            vk_ctx = viewer_->getWindowManager()->getVulkanContext();
        }
        const bool vulkan_interop_available =
            vk_ctx && vk_ctx->externalMemoryInteropEnabled();

        if (vulkan_interop_available && exportable_capacity > 0) {
            auto storage_result = lfs::core::SplatExportableStorage::create(
                exportable_capacity, sh_degree, /*device=*/0, reserve_capacity);
            if (storage_result) {
                splat_storage_ = std::move(*storage_result);
                auto make_interop_allocator = [this, vk_ctx] {
                    core::ScopedTimer timer("Training Vulkan import", 50.0,
                                            core::LogLevel::Info, LFS_SOURCE_SITE_CURRENT());
                    return makeSplatExportableInteropAllocator(
                        *vk_ctx, *splat_storage_, &splat_interop_parent_);
                };
                // Execute directly on the calling thread: VulkanContext importExportableBlock
                // and bindNewChunks are thread-safe, avoiding viewer-thread AB-BA deadlocks.
                auto interop_alloc_result = make_interop_allocator();
                if (interop_alloc_result) {
                    splat_interop_allocator_ = std::move(*interop_alloc_result);
                    tensor_allocator = splat_interop_allocator_;
                } else {
                    LOG_WARN("Exportable-interop allocator failed ({}); dropping storage "
                             "and falling back to legacy Vulkan-external allocator",
                             lfs::format_for_developer(interop_alloc_result.error()));
                    if (interop_alloc_result.error().code() == lfs::ErrorCode::Cancelled) {
                        splat_interop_parent_.reset();
                        splat_storage_.reset();
                        return lfs::Result<lfs::core::SplatTensorAllocator>(
                            std::move(interop_alloc_result.error()));
                    }
                    splat_interop_parent_.reset();
                    splat_storage_.reset();
                }
            } else if (lfs::core::is_shareable_allocation_limit_message(storage_result.error())) {
                LOG_WARN("SplatExportableStorage creation exceeded the shareable allocation "
                         "limit ({}); falling back to legacy Vulkan-external allocator",
                         storage_result.error());
            } else {
                LOG_WARN("SplatExportableStorage creation failed ({}); falling back to "
                         "legacy Vulkan-external allocator",
                         storage_result.error());
            }
        }

        if (!tensor_allocator) {
            tensor_allocator = makeVulkanTrainingTensorAllocator(viewer_);
            if (tensor_allocator) {
                LOG_INFO("Training model tensors will use Vulkan-external CUDA storage");
            }
        }

        return lfs::Result<lfs::core::SplatTensorAllocator>(std::move(tensor_allocator));
    }

    void TrainerManager::installExportableCapacityEnsure(lfs::core::SplatData& model) {
        if (!splat_storage_ || !splat_storage_->valid()) {
            return;
        }
        // Thin trampoline only: rebindSplatData assigns into the live SplatData and
        // would destroy a capturing std::function mid-call. The real work lives in
        // growExportableForDensify (member function, immune to that).
        model.set_capacity_ensure([this](std::size_t needed_rows) -> bool {
            return growExportableForDensify(needed_rows);
        });
    }

    void TrainerManager::installExportableDensifyBarrier() {
        if (!trainer_) {
            return;
        }
        if (!splat_storage_ || !splat_storage_->valid()) {
            trainer_->setExportableDensifyBarrier({}, {});
            return;
        }
        trainer_->setExportableDensifyBarrier(
            [this]() -> bool { return beginExportableDensifyBarrier(); },
            [this]() -> bool { return endExportableDensifyBarrier(); });
    }

    bool TrainerManager::beginExportableDensifyBarrier() {
        if (!splat_storage_ || !splat_storage_->valid()) {
            return false;
        }
        if (exportable_densify_barrier_depth_ > 0) {
            ++exportable_densify_barrier_depth_;
            return true;
        }
        // Stream-sync under render_mutex exclusive + waitForModelReaders.
        // All prior training writes and viewer release waits are ordered on
        // the trainer stream, so syncing this stream avoids stalling unrelated
        // decode/sidecar streams on every refine step.
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            LOG_ERROR("cudaStreamSynchronize before densify exportable barrier failed: {} ({})",
                      cudaGetErrorName(err),
                      cudaGetErrorString(err));
            return false;
        }
        exportable_densify_barrier_depth_ = 1;
        return true;
    }

    bool TrainerManager::endExportableDensifyBarrier() {
        if (exportable_densify_barrier_depth_ <= 0) {
            return true;
        }
        --exportable_densify_barrier_depth_;
        if (exportable_densify_barrier_depth_ > 0) {
            return true;
        }
        const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            LOG_ERROR("cudaStreamSynchronize after densify exportable barrier failed: {} ({})",
                      cudaGetErrorName(err),
                      cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    bool TrainerManager::growExportableForDensify(std::size_t needed_rows) {
        if (!splat_storage_ || !splat_storage_->valid()) {
            return false;
        }
        if (splat_storage_->capacity() >= needed_rows) {
            return true;
        }
        auto* model_ptr = scene_ ? scene_->getTrainingModel() : nullptr;
        if (!model_ptr) {
            return false;
        }

        std::size_t want = lfs::core::SplatExportableStorage::growthCapacity(
            needed_rows, splat_storage_->reservedCapacity());
        // Densification grows the model up to the VRAM limit; headroom past
        // needed_rows must not take the free VRAM the rasterizer arena needs.
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (want > needed_rows && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            const std::size_t headroom_bytes =
                (want - splat_storage_->capacity()) *
                lfs::core::SplatExportableStorage::layoutBytesPerSplat(model_ptr->get_max_sh_degree());
            if (free_bytes < headroom_bytes + 2 * lfs::core::RasterizerMemoryArena::growth_headroom_bytes(total_bytes)) {
                want = needed_rows;
            }
        }

        const std::size_t old_capacity = splat_storage_->capacity();
        const auto old_bytes = splat_storage_->region_bytes;
        const std::uint64_t old_generation = splat_storage_->generation();

        if (const cudaError_t err = cudaDeviceSynchronize(); err != cudaSuccess) {
            LOG_ERROR("cudaDeviceSynchronize before exportable grow failed: {} ({})",
                      cudaGetErrorName(err),
                      cudaGetErrorString(err));
            return false;
        }

        auto grew = splat_storage_->grow(want);
        if (!grew) {
            LOG_ERROR("Exportable splat grow failed (need={}): {}", needed_rows, grew.error());
            return false;
        }
        if (splat_storage_->capacity() < needed_rows) {
            LOG_ERROR("Exportable splat grow left capacity {} < needed {}",
                      splat_storage_->capacity(),
                      needed_rows);
            splat_storage_->restoreCapacity(old_capacity, old_bytes, old_generation);
            return false;
        }

        if (splat_interop_parent_) {
            // Bind new sparse chunks directly on the training thread rather than
            // synchronously posting to the viewer thread while render_mutex_ and
            // combined_model_mutex_ are held exclusively (AB-BA deadlock with
            // viewer-thread render/depth/selection locks).
            const bool bound = splat_interop_parent_->bindNewExportableChunks(*splat_storage_->block);
            if (!bound) {
                LOG_ERROR("Exportable Vulkan bindNewChunks after grow failed; restoring capacity");
                splat_storage_->restoreCapacity(old_capacity, old_bytes, old_generation);
                return false;
            }
        }

        model_ptr = scene_ ? scene_->getTrainingModel() : nullptr;
        if (!model_ptr) {
            splat_storage_->restoreCapacity(old_capacity, old_bytes, old_generation);
            return false;
        }

        const auto alloc = splat_interop_allocator_ ? splat_interop_allocator_
                                                    : splat_storage_->make_allocator();
        if (auto ok = splat_storage_->rebindSplatData(*model_ptr, alloc); !ok) {
            LOG_ERROR("Exportable rebind after grow failed: {}", ok.error());
            splat_storage_->restoreCapacity(old_capacity, old_bytes, old_generation);
            return false;
        }
        installExportableCapacityEnsure(*model_ptr);
        if (trainer_) {
            trainer_->setSplatTensorAllocator(alloc);
        }
        model_ptr = scene_ ? scene_->getTrainingModel() : nullptr;
        return model_ptr && model_ptr->means_raw().capacity() >= needed_rows;
    }

    void TrainerManager::setupStateMachineCallbacks() {
        state_machine_.setStateChangeCallback([this](TrainingState, TrainingState new_state) {
            // Entering the training budget can evict cached CUDA blocks. The
            // initialization worker performs that sweep before allocating the model.
            if (new_state != TrainingState::Starting) {
                const bool training_cache_active =
                    new_state == TrainingState::Running ||
                    new_state == TrainingState::Paused ||
                    new_state == TrainingState::Stopping;
                lfs::core::SizeBucketedPool::instance().set_training_active(training_cache_active);
            }

            if (new_state == TrainingState::Starting) {
                auto& store = app_store();
                lfs::core::reactive::BatchUpdate batch(store.store());
                store.trainer_loaded.set(true);
                store.training_running.set(false);
                store.training_state.set("starting");
                const int iterations = getTotalIterations();
                store.total_iterations.set(iterations);
                python::update_trainer_loaded(true, iterations);
                python::update_training_state(false, "starting");
            }

            // Emit events on state changes
            if (new_state == TrainingState::Idle) {
                {
                    std::lock_guard<std::mutex> lock(loss_buffer_mutex_);
                    loss_buffer_.clear();
                }
                clearEvaluationMetrics();
                {
                    std::lock_guard<std::mutex> lock(last_error_mutex_);
                    last_error_.clear();
                }
                last_training_error_.clear();
            }
        });
    }

    TrainerManager::~TrainerManager() {
        for (const auto& [type, id] : event_handlers_) {
            lfs::event::EventBridge::instance().unsubscribe(type, id);
        }
        if (g_last_stored_session_publish.owner == this) {
            g_last_stored_session_publish = {};
        }
        if (isCompletionPending()) {
            LOG_INFO("Stopping training thread during destruction...");
            if (canStop()) {
                stopTraining();
            } else if (trainer_) {
                trainer_->request_stop();
            }
            if (!waitForCompletion()) {
                LOG_WARN("Training worker exceeded the shutdown completion timeout");
            }
        }
        {
            // Publish the stop request under the predicate mutex so it cannot
            // race between the reaper's predicate check and its wait.
            std::lock_guard lock(training_thread_mutex_);
            completion_reaper_.request_stop();
        }
        training_thread_cv_.notify_all();
        join_thread_if_not_current(completion_reaper_, "completion reaper");
        if (trainer_) {
            lfs::training::CommandCenter::instance().reset_snapshot();
        }
    }

    std::optional<bool> TrainerManager::resetFromCurrentDataset(const core::param::TrainingParameters& params, PreparedTrainingReset& reset) {
        if (!scene_ || !trainer_ || params.temporal_training)
            return std::nullopt;

        if (isTrainingActive() || isCompletionPending() || trainer_->is_running_save_hooks())
            return false;
        if (trainer_->getParams().temporal_training)
            return std::nullopt;

        auto& scene = *scene_;
        // The prepared grid replaces the source calibration on the live camera.
        // Reload through the existing dataset path to recover the original grid.
        const auto cameras = scene.getAllCamerasCached();
        if (std::ranges::any_of(*cameras, [](const auto& camera) {
                return camera && camera->is_undistort_prepared();
            }))
            return std::nullopt;

        const auto model_id = scene.getTrainingModelNodeId();
        const ResetSeed* reset_seed = nullptr;
        if (trainer_->isInitialized()) {
            // The worker has finished. Capture its publication before scene-owner teardown.
            std::lock_guard lock(trainer_lifetime_mutex_);
            reset_seed = reset_seed_.get();
            if (!reset_seed || scene.getTrainingModelNodeUuid() != reset_seed->model_uuid)
                return std::nullopt;
        } else if (model_id != core::NULL_NODE || !scene.getDatasetPointCloudNode()) {
            return std::nullopt;
        }
        if (!scene.hasTrainingData(false))
            return false;

        auto active_cameras = scene.getActiveCameras();
        // Reset keeps the membership of held-out cameras disabled for training.
        const bool refresh_split = evaluationSplitNeedsRefresh(trainer_->getParams(), params, *scene.getAllCamerasCached());

        // A temporary Trainer binds its render mutex in the constructor and clears it on destruction.
        // Keep the installed trainer's binding until the reset commits, including on early returns.
        auto* const previous_trainer = trainer_.get();
        auto* const previous_mutex = scene.liveModelMutex();
        ScopeExit restore_live_model_mutex([&] {
            if (trainer_.get() == previous_trainer)
                scene.setLiveModelMutex(previous_mutex);
        });
        auto replacement = std::make_unique<lfs::training::Trainer>(scene);
        scene.setLiveModelMutex(previous_mutex);
        if (!replacement->setParams(params))
            return false;
        PreparedTrainer prepared(std::move(replacement));
        prepared.reset = &reset;
        if (trainer_->isInitialized()) {
            const auto* model = scene.getNodeById(model_id);
            if (!model || scene.hasExternalPreview(model_id))
                return false;

            const auto& seed = reset_seed->point_cloud;
            auto seed_parent = scene.getNodeIdByUuid(reset_seed->parent_uuid);
            if (!reset_seed->parent_uuid.is_nil() && seed_parent == core::NULL_NODE)
                seed_parent = model->parent_id;
            const auto seed_transform = core::finiteLocalTransform(
                seed_parent == core::NULL_NODE ? glm::mat4(1.0f) : scene.getWorldTransform(seed_parent),
                scene.getWorldTransform(model_id));
            if (!seed_transform)
                return false;

            auto seed_name = seed.name;
            if (scene.getNode(seed_name)) {
                std::unordered_set<std::string> names;
                for (const auto* node : scene.getNodes())
                    names.insert(node->name);
                seed_name = core::makeUniqueNodeName(names, seed_name);
            }

            const auto original_points = scene.getInitialPointCloud();
            const bool original_points_modified = scene.isPointCloudModified();
            const auto children = model->children;
            const auto model_parent = model->parent_id;
            constexpr auto lock_policy = core::Scene::ReparentLockPolicy::PreserveForReplacement;
            struct MovedChild {
                core::NodeId id;
                glm::mat4 transform;
                size_t index;
            };
            std::vector<MovedChild> moved;
            moved.reserve(children.size());
            core::Scene::Transaction transaction(scene);
            std::optional<core::Scene::Transaction> staging(std::in_place, scene, true);
            const auto seed_id = scene.restoreNodeWithUuid({
                .uuid = seed.uuid,
                .preferred_id = seed.preferred_id,
                .type = core::NodeType::POINTCLOUD,
                .name = std::move(seed_name),
                .parent = seed_parent,
                .gaussian_count = seed.gaussian_count,
                .local_transform = *seed_transform,
                .visible = seed.visible,
                .locked = seed.locked,
                .training_enabled = seed.training_enabled,
                .payload_diverged = seed.payload_diverged,
                .point_cloud_source = seed.point_cloud_source,
                .payload_hydration = seed.payload_hydration,
                .georef_pose = seed.georef_pose,
                .point_cloud = seed.point_cloud,
            });
            if (seed_id == core::NULL_NODE)
                return false;

            ScopeExit rollback([&] {
                try {
                    for (const auto& child : moved) {
                        if (!scene.reparent(child.id, model_id, lock_policy, child.index, child.transform))
                            LOG_ERROR("Training reset could not restore child {}", child.id);
                    }
                    // If restoration fails, keep any children still attached to the seed.
                    if (const auto* restored = scene.getNodeById(seed_id); restored && restored->children.empty())
                        scene.removeNodeById(seed_id, false);
                    scene.setInitialPointCloud(original_points);
                    scene.setPointCloudModified(original_points_modified);
                } catch (const std::exception& error) {
                    LOG_ERROR("Training reset rollback failed: {}", error.what());
                }
            });
            for (size_t index = 0; index < children.size(); ++index) {
                const auto id = children[index];
                const auto* child = scene.getNodeById(id);
                if (!child)
                    continue;
                const auto transform = child->transform();
                if (!scene.reparent(id, child->cropRole() ? seed_id : model_parent, lock_policy))
                    return false;
                moved.push_back({id, transform, index});
            }

            const auto points = seed.point_cloud;
            const bool point_cloud_modified = reset_seed->point_cloud_modified;
            if (!retireTrainer(&prepared, /*restore_training_poses=*/true))
                return false;
            rollback.release();
            staging.reset();
            scene.removeNodeById(model_id, false);
            scene.setInitialPointCloud(original_points ? original_points : points);
            scene.setPointCloudModified(point_cloud_modified);
        } else if (!retireTrainer(&prepared)) {
            return false;
        }
        for (const auto& camera : *cameras) {
            if (!camera)
                continue;
            camera->restore_image_dimensions(camera->camera_width(), camera->camera_height(), false);
            camera->release_depth_cache();
            camera->release_normal_cache();
        }
        if (refresh_split)
            refreshCameraEvaluationSplit(std::move(active_cameras), params);
        installTrainer(std::move(prepared));
        restore_live_model_mutex.release();
        return true;
    }

    void TrainerManager::setTrainer(std::unique_ptr<lfs::training::Trainer> trainer) {
        LOG_TIMER_TRACE("TrainerManager::setTrainer");

        if (!clearTrainer()) {
            LOG_ERROR("Cannot install trainer while the previous training worker is still stopping");
            return;
        }

        if (trainer) {
            PreparedTrainer prepared(std::move(trainer));
            prepared.bindParameters();
            installTrainer(std::move(prepared));
        }
    }

    TrainerManager::PreparedTrainer::PreparedTrainer(std::shared_ptr<lfs::training::Trainer> replacement)
        : trainer(std::move(replacement)), optimization(trainer->getParams().optimization), dataset(trainer->getParams().dataset) {
        trainer->prewarm_image_decoders();
    }

    void TrainerManager::PreparedTrainer::bindParameters() const {
        if (auto* const manager = services().paramsOrNull())
            manager->bindTrainingDataset(dataset, trainer->getParams().temporal_training, false, default_mask,
                                         default_mask_from_camera_masks);
    }

    void TrainerManager::installTrainer(PreparedTrainer prepared) {
        clearStoredSessionPresentation();
        pending_opt_params_ = std::move(prepared.optimization);
        pending_dataset_params_ = std::move(prepared.dataset);
        // A new training run has no resumable elapsed-time authority.
        clearRestoredProjectMetrics();
        accumulated_training_time_ =
            std::chrono::steady_clock::duration{0};
        checkpoint_baseline_iteration_.reset();

        {
            std::lock_guard<std::mutex> lock(trainer_lifetime_mutex_);
            trainer_ = std::move(prepared.trainer);
            // One-lock: Scene live-model readers (cache rebuild, status) share the
            // trainer step-boundary mutex with densify commit/trim and preview draw.
            if (scene_ && trainer_) {
                scene_->setLiveModelMutex(&trainer_->getRenderMutex());
            }
            active_run_pose_opt_.store(false, std::memory_order_release);
        }
        if (auto* reset = prepared.reset) {
            reset->lifecycle.commitTrainingSnapshot(std::move(reset->snapshot), /*replacing=*/true);
            clearMetricHistory();
        }
        if (ready_publication_defer_depth_ > 0) {
            deferred_ready_publication_ = true;
        } else {
            finalizeReadyPublication();
        }
    }

    void TrainerManager::setTrainerFromCheckpoint(std::unique_ptr<lfs::training::Trainer> trainer, int checkpoint_iteration) {
        LOG_TIMER_TRACE("TrainerManager::setTrainerFromCheckpoint");

        if (!clearTrainer()) {
            LOG_ERROR("Cannot install checkpoint trainer while the previous training worker is still stopping");
            return;
        }

        if (trainer) {
            clearStoredSessionPresentation();
            const auto& params = trainer->getParams();
            pending_opt_params_ = params.optimization;
            pending_dataset_params_ = params.dataset;
            // METR may already have been applied (panels-ready before
            // hydration). Keep that elapsed time; otherwise start at zero
            // until restoreProjectMetrics runs.
            accumulated_training_time_ =
                restored_accumulated_training_time_.value_or(
                    std::chrono::steady_clock::duration{0});
            checkpoint_baseline_iteration_ = checkpoint_iteration;

            {
                std::lock_guard<std::mutex> lock(trainer_lifetime_mutex_);
                trainer_ = std::move(trainer);
                if (scene_ && trainer_) {
                    scene_->setLiveModelMutex(&trainer_->getRenderMutex());
                }
                trainer_->prewarm_image_decoders();
                active_run_pose_opt_.store(pending_opt_params_.pose_opt, std::memory_order_release);
            }
            internal::TrainerReady{}.emit();

            const FinishReason finish_reason =
                resolvedRestoredFinishReason();
            if (finish_reason != FinishReason::None) {
                if (!state_machine_.transitionToFinished(finish_reason)) {
                    LOG_WARN("Failed to transition restored trainer to Finished");
                }
            } else {
                if (!state_machine_.transitionTo(TrainingState::Paused)) {
                    LOG_WARN("Failed to transition to Paused");
                }

                state::TrainingPaused{.iteration = checkpoint_iteration}.emit();
                LOG_DEBUG("Trainer paused from checkpoint (iteration {})", checkpoint_iteration);
            }
            applyRestoredCheckpointPresentation();
        }
        if (viewer_) {
            viewer_->bindTrainerProjectSnapshotTarget();
        }
    }

    bool TrainerManager::hasTrainer() const {
        return trainer_ != nullptr;
    }

    std::string_view TrainerManager::getResourceBlockedReason(const TrainingAction action) const {
        if ((action == TrainingAction::Start || action == TrainingAction::Resume) &&
            viewer_ && viewer_->jobs().anyRunning(JobType::AssistedMask))
            return LOC("image_preview.sam_training_blocked");
        if (action == TrainingAction::Start && trainer_ && !trainer_->isInitialized() && viewer_) {
            if (const auto* const gui = viewer_->getGuiManager();
                gui && gui->asyncTasks().activeCameraSelectionMutatesTrainingMask()) {
                return LOC("scene.camera_selection_already_running");
            }
        }
        return {};
    }

    std::string_view TrainerManager::getActionBlockedReason(const TrainingAction action) const {
        if (action == TrainingAction::Start || action == TrainingAction::Resume)
            if (const auto blocked = getResourceBlockedReason(action); !blocked.empty())
                return blocked;
        if (action == TrainingAction::Resume && !trainer_ && viewer_ && getState() == TrainingState::Paused) {
            const auto session = viewer_->projectTrainingSessionState();
            if (session.available && !session.hydrated && !session.restoring && session.error.empty())
                return {};
            return LOC("runtime.training_session_not_ready");
        }
        return state_machine_.getActionBlockedReason(action);
    }

    bool TrainerManager::canPerform(const TrainingAction action) const {
        if (viewer_ && viewer_->isTrainingStartPending()) {
            return action == TrainingAction::Stop;
        }
        if (action == TrainingAction::Stop && !trainer_ && viewer_ &&
            getState() == TrainingState::Paused) {
            const auto session = viewer_->projectTrainingSessionState();
            return session.available && !session.hydrated && !session.restoring;
        }
        return getActionBlockedReason(action).empty();
    }

    TrainingState TrainerManager::getState() const {
        const auto state = state_machine_.getState();
        if (trainer_ || state != TrainingState::Idle) {
            return state;
        }
        if (stored_session_presentation_active_) {
            return stored_session_presentation_completed_
                       ? TrainingState::Finished
                       : TrainingState::Paused;
        }
        return state;
    }

    void TrainerManager::clearStoredSessionPresentation() {
        stored_session_presentation_active_ = false;
        stored_session_presentation_completed_ = false;
        stored_session_presentation_gut_ = false;
        stored_session_presentation_iteration_ = 0;
        stored_session_presentation_max_iterations_ = 0;
        stored_session_presentation_max_cap_ = 0;
        stored_session_presentation_strategy_.clear();
    }

    void TrainerManager::publishStoredSessionPresentation() {
        Visualizer::ProjectTrainingSessionState session;
        if (viewer_) {
            session = viewer_->projectTrainingSessionState();
        }
        if (trainer_) {
            // The live trainer owns the presentation. Panels still re-read the stored
            // session when a restore hydrates it or a Reset abandons it under this trainer.
            const auto& last = g_last_stored_session_publish;
            const bool session_changed =
                last.owner == this && last.valid &&
                (last.available != session.available || last.hydrated != session.hydrated);
            clearStoredSessionPresentation();
            if (session_changed) {
                auto& generation =
                    app_store().stored_session_generation;
                generation.set(generation.get() + 1);
            }
            g_last_stored_session_publish = {};
            g_last_stored_session_publish.owner = this;
            g_last_stored_session_publish.valid = true;
            g_last_stored_session_publish.available = session.available;
            g_last_stored_session_publish.hydrated = session.hydrated;
            return;
        }

        LastStoredSessionPublish desired;
        desired.owner = this;
        desired.valid = true;
        desired.available = session.available;
        desired.restoring = session.restoring;
        desired.restore_error = session.error;
        if (session.available) {
            const core::Scene* scene = scene_;
            if (!scene && viewer_) {
                scene = &viewer_->getScene();
            }
            desired.completed = session.completed;
            desired.stopped = isFinished() && state_machine_.getFinishReason() == FinishReason::UserStopped;
            desired.hydrated = session.hydrated;
            desired.iteration = session.iteration;
            desired.max_iterations = session.max_iterations;
            if (scene) {
                desired.num_gaussians = static_cast<int>(
                    scene->getTrainingModelGaussianCount());
            }
            desired.strategy =
                session.strategy.empty() ? "unknown" : session.strategy;
        }

        const bool stored_matches = desired.available
                                        ? (stored_session_presentation_active_ &&
                                           stored_session_presentation_completed_ == desired.completed &&
                                           stored_session_presentation_iteration_ == desired.iteration &&
                                           stored_session_presentation_max_iterations_ ==
                                               desired.max_iterations &&
                                           stored_session_presentation_strategy_ == desired.strategy)
                                        : !stored_session_presentation_active_;
        const auto& last = g_last_stored_session_publish;
        if (last.owner == this && last.valid && stored_matches &&
            last.available == desired.available &&
            last.completed == desired.completed &&
            last.stopped == desired.stopped &&
            last.hydrated == desired.hydrated &&
            last.restoring == desired.restoring &&
            last.iteration == desired.iteration &&
            last.max_iterations == desired.max_iterations &&
            last.num_gaussians == desired.num_gaussians &&
            last.strategy == desired.strategy &&
            last.restore_error == desired.restore_error) {
            return;
        }

        const bool restore_state_changed =
            !last.valid || last.owner != this ||
            last.available != desired.available ||
            last.hydrated != desired.hydrated ||
            last.restoring != desired.restoring ||
            last.restore_error != desired.restore_error;

        if (!session.available) {
            clearStoredSessionPresentation();
            auto& store = app_store();
            lfs::core::reactive::BatchUpdate batch(store.store());
            store.trainer_loaded.set(false);
            store.training_running.set(false);
            store.training_state.set("idle");
            store.iteration.set(0);
            store.total_iterations.set(0);
            {
                SignalGilBatch gil_batch;
                python::update_training_state(false, "idle");
                python::update_trainer_loaded(false, 0, 0);
                python::flush_signals();
            }
            if (restore_state_changed) {
                app_store().stored_session_generation.set(
                    app_store().stored_session_generation.get() + 1);
            }
            g_last_stored_session_publish = desired;
            return;
        }

        stored_session_presentation_active_ = true;
        stored_session_presentation_completed_ = session.completed;
        stored_session_presentation_iteration_ = session.iteration;
        stored_session_presentation_max_iterations_ =
            session.max_iterations;
        stored_session_presentation_strategy_ = desired.strategy;
        stored_session_presentation_gut_ = false;
        stored_session_presentation_max_cap_ = 0;
        if (const auto* params = services().paramsOrNull();
            params && params->isLoaded()) {
            const auto& active = params->getActiveParams();
            stored_session_presentation_gut_ = active.gut;
            stored_session_presentation_max_cap_ = active.max_cap;
        }
        const char* const presented_state =
            desired.stopped ? "stopped" : session.completed ? "completed"
                                                            : "paused";

        auto& store = app_store();
        {
            lfs::core::reactive::BatchUpdate batch(store.store());
            store.trainer_loaded.set(false);
            store.training_running.set(false);
            store.training_state.set(presented_state);
            store.iteration.set(session.iteration);
            store.total_iterations.set(session.max_iterations);
            store.num_gaussians.set(
                static_cast<std::int64_t>(desired.num_gaussians));
        }

        {
            SignalGilBatch gil_batch;
            python::update_trainer_loaded(
                false, session.max_iterations, session.iteration);
            python::update_training_state(false, presented_state);
            python::update_training_progress(
                session.iteration, 0.0f,
                static_cast<std::size_t>(std::max(0, desired.num_gaussians)));
            python::flush_signals();
        }
        if (restore_state_changed) {
            app_store().stored_session_generation.set(
                app_store().stored_session_generation.get() + 1);
        }

        lfs::training::CommandCenter::instance().update_snapshot(
            lfs::training::HookContext{
                .iteration = session.iteration,
                .num_gaussians = static_cast<std::size_t>(
                    std::max(0, desired.num_gaussians)),
                .trainer = nullptr},
            session.max_iterations,
            !session.completed && !desired.stopped,
            false,
            false,
            lfs::training::TrainingPhase::Idle);
        lfs::training::CommandCenter::instance().overlay_stored_session(
            stored_session_presentation_strategy_, session.hydrated);
        g_last_stored_session_publish = desired;
    }

    bool TrainerManager::clearTrainer() {
        return retireTrainer(nullptr);
    }

    std::shared_ptr<lfs::training::Trainer> TrainerManager::retainTrainerForProjectWrite() const {
        std::lock_guard lock(trainer_lifetime_mutex_);
        return trainer_;
    }

    bool TrainerManager::retireTrainer(PreparedTrainer* replacement, const bool restore_training_poses) {
        if (replacement && (!canPerform(TrainingAction::ClearScene) || isCompletionPending()))
            return false;
        // A save hook running on this thread, as lf.clear_scene() from one does, cannot
        // release the trainer it runs for: refused before anything changes. With a training
        // thread, the stop below waits for that thread, and so for any hook it is running.
        if (trainer_ && !hasLiveTrainingThread() && trainer_->is_running_save_hooks()) {
            LOG_ERROR("Trainer clear refused: its save hooks are running");
            return false;
        }

        const auto state = state_machine_.getState();
        if (!replacement && (state == TrainingState::Running || state == TrainingState::Paused)) {
            LOG_INFO("Stopping active training before clearing");
            if (state == TrainingState::Paused && trainer_) {
                trainer_->request_resume();
            }
            suppressCompletionNotification();
            stopTraining();
        }

        if (isCompletionPending()) {
            if (viewer_ && viewer_->isOnViewerThread()) {
                LOG_ERROR("Trainer clear deferred until the training completion event");
                return false;
            }
            LOG_INFO("Waiting for training thread before clearing trainer");
            if (!waitForCompletion()) {
                LOG_ERROR("Trainer clear deferred: training worker did not reach its terminal state");
                return false;
            }
        }

        const bool manual_schedule = replacement && replacement->reset && replacement->reset->preserve_schedule &&
                                     needsSavedStaticSchedule(*replacement->trainer);
        [[maybe_unused]] bool released_trainer = false;
        {
            std::lock_guard<std::mutex> lock(trainer_lifetime_mutex_);
            // A lifecycle writer pins the trainer until its polling thread has
            // joined. Serialize acquisition of that pin with destruction.
            if (trainer_.use_count() > 1)
                return false;
            if (trainer_) {
                const auto metrics = trainer_->get_project_snapshot_metrics();
                if (metrics.request_pending || (replacement && replacement->reset &&
                                                (metrics.capture.completed_snapshots != replacement->reset->snapshot.count || !metrics.last_writer_error.empty())))
                    return false;
            }
            if (restore_training_poses && trainer_) {
                try {
                    trainer_->restore_camera_poses_before_reset();
                } catch (const std::exception& error) {
                    LOG_ERROR("Training reset could not restore camera poses: {}", error.what());
                    return false;
                }
            }

            if (replacement) {
                // Last fallible preparation. A baseline checkpoint has no worker,
                // so no deferred Stop event may follow the new Ready publication.
                replacement->bindParameters();
                if (state == TrainingState::Paused && !state_machine_.transitionToFinished(FinishReason::UserStopped))
                    return false;
                if (state != TrainingState::Idle && !state_machine_.transitionTo(TrainingState::Idle))
                    return false;
                if (manual_schedule) {
                    auto_schedule_policy_.bindDataset(replacement->dataset.data_path);
                    auto_schedule_policy_.setStaticManualOverride(true);
                }
            }
            lfs::training::CommandCenter::instance().reset_snapshot();
            if (scene_) {
                scene_->setLiveModelMutex(nullptr);
            }
            released_trainer = trainer_ != nullptr;
            trainer_.reset();
            active_run_pose_opt_.store(false, std::memory_order_release);
            reset_seed_.reset();
            trainer_generation_.fetch_add(1, std::memory_order_release);
            // Model tensors retain their own shared ownership while edit/view mode
            // still uses the exportable block. The manager must not remain the final
            // owner after scene teardown.
            splat_interop_allocator_ = {};
            splat_interop_parent_.reset();
            splat_storage_.reset();
        }
        checkpoint_baseline_iteration_.reset();
        deferred_ready_publication_ = false;
        {
            std::lock_guard lock(pending_fresh_start_mutex_);
            pending_fresh_start_.reset();
        }
        if (replacement)
            return true;
        // Trainer::shutdown() trims before Tensor-valued members are destroyed.
        // Trim again after destruction so those returned blocks do not survive clear.
        lfs::core::Tensor::trim_memory_pool();
#ifdef __GLIBC__
        if (released_trainer) {
            try {
                heap_trim_worker().request();
            } catch (const std::system_error& error) {
                LOG_WARN("Could not schedule background heap trim: {}", error.what());
            }
        }
#endif

        if (state_machine_.getState() != TrainingState::Idle && !state_machine_.transitionTo(TrainingState::Idle)) {
            LOG_WARN("Failed to transition to Idle");
        }

        python::update_training_state(false, "idle");
        python::update_trainer_loaded(false, 0);
        return true;
    }

    bool TrainerManager::hasLiveTrainingThread() const {
        // stopTraining's no-thread branch uses this same flag: the reaper
        // steals training_thread_ immediately, so joinable() is not the
        // live-worker signal.
        return isCompletionPending();
    }

    bool TrainerManager::isPausedAtCheckpointBaseline() const {
        if (!trainer_ || !checkpoint_baseline_iteration_) {
            return false;
        }
        if (isCompletionPending()) {
            return false;
        }
        if (!isPaused()) {
            return false;
        }
        return getCurrentIteration() == *checkpoint_baseline_iteration_;
    }

    void TrainerManager::syncCropBox() {
        if (!trainer_ || !scene_)
            return;
        trainer_->setCropBoxSnapshot(lfs::training::resolve_training_cropbox_geom(*scene_));
    }

    std::optional<lfs::training::TrainingCropBoxGeometry> TrainerManager::exportCropBox() const {
        // The editable setting is what the toolbar shows; it reaches the trainer only while training runs.
        const auto* const params = services().paramsOrNull();
        const bool crop = params && params->isLoaded()
                              ? params->getActiveParams().crop_to_cropbox
                              : trainer_ && trainer_->getParams().optimization.crop_to_cropbox;
        if (!crop || !scene_)
            return std::nullopt;
        return lfs::training::resolve_training_cropbox_geom(*scene_);
    }

    void TrainerManager::notifyUnusedCameraMasks() {
        auto* const gui = viewer_ ? viewer_->getGuiManager() : nullptr;
        if (!gui || !scene_ || !trainer_)
            return;
        detail::dispatch_unused_camera_mask_notice(*scene_, trainer_->getParams().optimization.mask_mode, [gui] {
            gui->enqueueToast({
                .title = LOC("window.training"),
                .message = LOC("toast.camera_masks_disabled"),
                .level = gui::ErrorNoticeLevel::Warning,
                .fingerprint = 0x4c46534d41530001ULL,
            });
        });
    }

    void TrainerManager::notifySkysphereNotice() {
        auto* const gui = viewer_ ? viewer_->getGuiManager() : nullptr;
        if (!gui || !trainer_)
            return;
        detail::dispatch_skysphere_training_notice(trainer_->skybox_notice(), [gui] {
            gui->enqueueToast({
                .title = LOC("window.training"),
                .message = LOC("toast.skysphere_weak_detection"),
                .level = gui::ErrorNoticeLevel::Warning,
                .fingerprint = 0x4c4653534b590002ULL,
            });
        });
    }

    std::optional<int> TrainerManager::pendingFreshStartTotalIterations() const {
        std::lock_guard lock(pending_fresh_start_mutex_);
        if (!pending_fresh_start_)
            return std::nullopt;
        return pending_fresh_start_->params.optimization.resolved_total_iterations();
    }

    lfs::Result<void> TrainerManager::validateFreshStartSnapshot(
        const PendingFreshStartSnapshot& snapshot) const {
        if (auto error = snapshot.params.validate(); !error.empty()) {
            return lfs::Result<void>::failure(
                training_start_error(std::move(error), lfs::ErrorCode::InvalidArgument));
        }
        if (scene_) {
            return validateFreshStartCameras(
                scene_, snapshot.params, snapshot.eligible_cameras, false);
        }
        return {};
    }

    lfs::Result<TrainerManager::PendingFreshStartSnapshot>
    TrainerManager::validateAndCaptureFreshStart() {
        if (!trainer_) {
            return training_start_error(
                "Cannot start training - no trainer available",
                lfs::ErrorCode::FailedPrecondition);
        }
        const auto reconciliation = reconcileTrainingSchedule(false);
        if (reconciliation.failed()) {
            return training_start_error(reconciliation.error, lfs::ErrorCode::InvalidArgument);
        }
        if (reconciliation.outcome == AutoSchedulePolicy::Outcome::Stale) {
            return training_start_error(
                LOC("scene.camera_training_schedule_changed"),
                lfs::ErrorCode::FailedPrecondition);
        }
        static_cast<void>(revalidateObsoleteAutoScheduleError());
        if (auto unresolved = autoScheduleUnresolvedError(); !unresolved.empty()) {
            return training_start_error(std::move(unresolved), lfs::ErrorCode::InvalidArgument);
        }

        const auto previous_params = trainer_->getParams();
        auto start_params = pendingTrainingParams(previous_params);
        if (auto error = start_params.validate(); !error.empty()) {
            return training_start_error(std::move(error), lfs::ErrorCode::InvalidArgument);
        }

        if (scene_ && !scene_->hasTrainingData(start_params.temporal_training)) {
            return training_start_error(
                "Scene has no cameras", lfs::ErrorCode::FailedPrecondition);
        }

        std::vector<std::shared_ptr<core::Camera>> eligible_cameras;
        bool evaluation_split_changed = false;
        if (scene_) {
            for (const auto* node : scene_->getNodes()) {
                if (node && core::Scene::contributesTrainingImage(*node)) {
                    eligible_cameras.push_back(node->camera);
                }
            }
            evaluation_split_changed = evaluationSplitNeedsRefresh(previous_params, start_params, eligible_cameras);
            if (auto valid = validateFreshStartCameras(
                    scene_, start_params, eligible_cameras, evaluation_split_changed);
                !valid) {
                return std::move(valid.error());
            }
        }

        return PendingFreshStartSnapshot{
            .params = std::move(start_params),
            .eligible_cameras = std::move(eligible_cameras),
            .refresh_evaluation_split = evaluation_split_changed,
        };
    }

    lfs::Result<void> TrainerManager::preflightFreshStart() {
        if (!trainer_ || trainer_->isInitialized())
            return {};
        auto validated = validateAndCaptureFreshStart();
        if (!validated)
            return lfs::Result<void>::failure(std::move(validated.error()));
        return {};
    }

    bool TrainerManager::startTraining() {
        LOG_TIMER("TrainerManager::startTraining");
        core::ScopedTimer start_timer("Training start on viewer", core::LogLevel::Info, LFS_SOURCE_SITE_CURRENT());

        if (!canStart()) {
            LOG_WARN("Cannot start: {}", getActionBlockedReason(TrainingAction::Start));
            return false;
        }

        if (!trainer_) {
            LOG_ERROR("Cannot start training - no trainer available");
            return false;
        }

        clearEvaluationMetrics();

        const auto reject_start = [this](std::string message, const lfs::ErrorCode code) {
            LOG_ERROR("Cannot start training: {}", message);
            {
                std::lock_guard lock(last_error_mutex_);
                last_error_ = message;
            }
            lfs::Error typed = training_start_error(message, code);
            state::TrainingCompleted{
                .iteration = 0,
                .final_loss = 0.0f,
                .elapsed_seconds = 0.0f,
                .success = false,
                .user_stopped = false,
                .error = message,
                .error_info = core::to_wire_error(typed)}
                .emit();
            last_training_error_.set(std::move(typed));
            return false;
        };

        const bool fresh_start = !trainer_->isInitialized();
        if (fresh_start) {
            auto validated = validateAndCaptureFreshStart();
            if (!validated) {
                return reject_start(
                    std::string(validated.error().user_message()),
                    validated.error().code());
            }
            if (scene_ && validated->refresh_evaluation_split) {
                refreshCameraEvaluationSplit(
                    validated->eligible_cameras, validated->params);
                validated->refresh_evaluation_split = false;
            }
            {
                std::lock_guard lock(pending_fresh_start_mutex_);
                pending_fresh_start_.emplace(std::move(*validated));
            }
        } else {
            // Parameter validation is deliberately synchronous: callers get an
            // immediate rejection without starting a worker or touching the scene.
            const auto start_params = trainer_->getParams();
            if (auto error = start_params.validate(); !error.empty()) {
                return reject_start(std::move(error), lfs::ErrorCode::InvalidArgument);
            }
            if (scene_ && !scene_->hasTrainingData(start_params.temporal_training)) {
                return reject_start("Scene has no cameras", lfs::ErrorCode::FailedPrecondition);
            }
            std::lock_guard lock(pending_fresh_start_mutex_);
            pending_fresh_start_.reset();
        }

        if (!state_machine_.transitionTo(TrainingState::Starting)) {
            {
                std::lock_guard lock(pending_fresh_start_mutex_);
                pending_fresh_start_.reset();
            }
            LOG_WARN("Failed to transition to Starting");
            return false;
        }
        launchTrainingThread();

        return true;
    }

    lfs::Result<void> TrainerManager::waitForInitialization() {
        if (viewer_ && viewer_->isOnViewerThread()) {
            return lfs::Result<void>::failure(training_initialization_error(
                "Cannot wait for training initialization on the viewer thread"));
        }

        std::unique_lock lock(initialization_mutex_);
        initialization_cv_.wait(lock, [this] {
            return !training_preparation_pending_ && initialization_complete_;
        });
        if (initialization_error_) {
            return lfs::Result<void>::failure(*initialization_error_);
        }
        return {};
    }

    void TrainerManager::beginTrainingStartPreparation() {
        std::lock_guard lock(initialization_mutex_);
        training_preparation_pending_ = true;
        initialization_error_.reset();
    }

    void TrainerManager::finishTrainingStartPreparation(std::optional<lfs::Error> error) {
        {
            std::lock_guard lock(initialization_mutex_);
            training_preparation_pending_ = false;
            if (error)
                initialization_error_ = std::move(error);
        }
        initialization_cv_.notify_all();
    }

    void TrainerManager::runOnSceneOwnerThread(std::function<void()> run,
                                               std::function<void()> cancel) {
        const bool use_queue = static_cast<bool>(test_scene_owner_poster_) ||
                               (viewer_ && !viewer_->isOnViewerThread());
        if (!use_queue) {
            run();
            return;
        }
        const auto queued_at = std::chrono::steady_clock::now();
        post_work_and_wait(
            [this](Visualizer::WorkItem work) {
                if (test_scene_owner_poster_) {
                    return test_scene_owner_poster_(std::move(work.run), std::move(work.cancel));
                }
                return viewer_->postWork(std::move(work));
            },
            [queued_at, run = std::move(run)] {
                const auto wait_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - queued_at)
                                         .count();
                if (wait_ms >= 50.0)
                    LOG_INFO("Training scene owner queue wait {:.2f} ms", wait_ms);
                run();
            },
            std::move(cancel));
    }

    lfs::Result<void>
    TrainerManager::initializeTrainingOnWorker(const std::stop_token stop_token) {
        if (!trainer_) {
            return lfs::Result<void>::failure(training_initialization_error(
                "Trainer disappeared during training initialization"));
        }

        {
            core::ScopedTimer timer("Training CUDA cache eviction", 50.0,
                                    core::LogLevel::Info, LFS_SOURCE_SITE_CURRENT());
            core::SizeBucketedPool::instance().set_training_active(true);
        }
        std::optional<PendingFreshStartSnapshot> frozen_start;
        {
            std::lock_guard lock(pending_fresh_start_mutex_);
            if (pending_fresh_start_) {
                frozen_start.emplace(PendingFreshStartSnapshot{
                    .params = pending_fresh_start_->params,
                    .eligible_cameras = std::move(pending_fresh_start_->eligible_cameras),
                    .refresh_evaluation_split = pending_fresh_start_->refresh_evaluation_split,
                });
            }
        }
        const auto clear_pending_fresh_start = [this] {
            std::lock_guard lock(pending_fresh_start_mutex_);
            pending_fresh_start_.reset();
        };
        struct PendingFreshStartReset {
            decltype(clear_pending_fresh_start)& clear;
            ~PendingFreshStartReset() { clear(); }
        } pending_fresh_start_reset{clear_pending_fresh_start};

        // Applying parameters can call Trainer::apply_param_side_effects(),
        // which takes render_mutex_ exclusively. Keep it off the caller thread
        // so startTraining() can acknowledge Starting while that mutex is used
        // to gate initialization.
        if (!trainer_->isInitialized() && frozen_start) {
            core::ScopedTimer timer("Training parameter setup", 50.0,
                                    core::LogLevel::Info, LFS_SOURCE_SITE_CURRENT());
            if (auto valid = validateFreshStartSnapshot(*frozen_start); !valid)
                return lfs::Result<void>::failure(std::move(valid.error()));
            trainer_->setParams(frozen_start->params);
        } else {
            if (auto error = applyPendingParams(); !error.empty())
                return lfs::Result<void>::failure(training_initialization_error(std::move(error)));
        }
        clear_pending_fresh_start();
        const auto& params = trainer_->getParams();

        if (evaluation_weights_preparer_ && trainer_->getParams().optimization.enable_eval)
            trainer_->set_lpips_weights_preparer([preparer = evaluation_weights_preparer_, allow_download = !trainer_->getParams().no_download] { return preparer(allow_download); });

        std::optional<TrainingSceneInitializationRollback> scene_rollback;
        core::Uuid installed_model_uuid;
        std::optional<lfs::training::TrainingModelGraphCapture> graph_capture;
        std::vector<std::shared_ptr<core::Camera>> frozen_cameras;
        std::vector<std::shared_ptr<core::Camera>> all_scene_cameras;
        if (frozen_start)
            frozen_cameras = std::move(frozen_start->eligible_cameras);
        if (scene_) {
            if (stop_token.stop_requested()) {
                return lfs::Result<void>::failure(training_initialization_error(
                    "Training stop requested before scene snapshot"));
            }
            std::string snapshot_cancel;
            runOnSceneOwnerThread(
                [&] {
                    core::ScopedTimer timer("Training scene snapshot", core::LogLevel::Info, LFS_SOURCE_SITE_CURRENT());
                    scene_rollback.emplace(
                        *scene_,
                        [this](std::function<void()> work) {
                            runOnSceneOwnerThread(std::move(work), [] {
                                LOG_WARN("Training scene rollback skipped because the owner thread cancelled the work");
                            });
                        },
                        // Runs on the scene owner thread while this worker waits in the rollback
                        // destructor. No training thread exists yet, so nothing else uses the storage.
                        // render_mutex stays free, as for the graph install: the owner may take it shared.
                        [this] {
                            // Drawn frames keep the storage they read until the next frame retires them.
                            // Wait for them here, so the upload that follows gets their memory.
                            if (auto* const rendering = viewer_ ? viewer_->getRenderingManager() : nullptr) {
                                rendering->releaseSceneModelResources();
                            }
                            if (trainer_) {
                                trainer_->setSplatTensorAllocator({});
                            }
                            splat_interop_allocator_ = {};
                            splat_interop_parent_.reset();
                            splat_storage_.reset();
                            lfs::core::Tensor::trim_memory_pool();
                        });
                    graph_capture = lfs::training::captureTrainingModelGraph(*scene_);
                    if (!trainer_->isInitialized() && !params.dataset.camera_masks.empty()) {
                        all_scene_cameras = scene_->getAllCameras();
                    }
                    if (!trainer_->isInitialized() && !frozen_start) {
                        for (const auto* node : scene_->getNodes()) {
                            if (node && core::Scene::contributesTrainingImage(*node)) {
                                frozen_cameras.push_back(node->camera);
                            }
                        }
                    }
                },
                [&] {
                    snapshot_cancel =
                        "Training scene snapshot cancelled during viewer shutdown";
                });
            if (!snapshot_cancel.empty()) {
                return lfs::Result<void>::failure(training_initialization_error(
                    std::move(snapshot_cancel)));
            }
        }

        if (!trainer_->isInitialized() && params.init_path && !params.init_path->empty()) {
            std::error_code path_error;
            const auto init_path = lfs::core::utf8_to_path(*params.init_path);
            if (!lfs::core::native_fs::exists(init_path, path_error)) {
                const auto reason = path_error
                                        ? std::format("Cannot access training initialization file '{}': {}",
                                                      *params.init_path,
                                                      path_error.message())
                                        : std::format("Training initialization file '{}' does not exist",
                                                      *params.init_path);
                return lfs::Result<void>::failure(training_initialization_error(reason));
            }
        }

        if (trainer_->isInitialized()) {
            if (scene_) {
                auto* const model = graph_capture->training_model;
                const std::size_t model_size = model ? static_cast<std::size_t>(model->size()) : 0;
                const std::size_t configured_capacity = configuredSplatCapacity(params);
                // Densification cannot grow past the reserve, so a block reserved for
                // an earlier, smaller cap does not serve a raised or removed one.
                const std::size_t needed_reserve =
                    configured_capacity > 0 ? configured_capacity
                                            : deviceSplatCapacity(params.optimization.sh_degree);
                bool force_reallocation = splat_storage_.has_value();
                lfs::core::SplatTensorAllocator tensor_allocator;
                if (splat_storage_ && splat_storage_->valid() && splat_interop_allocator_ &&
                    splat_storage_->capacity() >= model_size &&
                    splat_storage_->shDegree() == params.optimization.sh_degree &&
                    splat_storage_->reservedCapacity() >= needed_reserve) {
                    // A new block would coexist with this one until the model has
                    // moved over. Copy only a model whose tensors left the block.
                    tensor_allocator = splat_interop_allocator_;
                    const auto block_begin =
                        reinterpret_cast<std::uintptr_t>(splat_storage_->block->device_ptr);
                    const auto means_address =
                        model && model->means_raw().is_valid()
                            ? reinterpret_cast<std::uintptr_t>(model->means_raw().data_ptr())
                            : std::uintptr_t{0};
                    const bool model_in_block =
                        means_address >= block_begin &&
                        means_address - block_begin < splat_storage_->block->reserved_bytes;
                    force_reallocation = model && !model_in_block;
                } else {
                    auto tensor_allocator_result = createTrainingSplatTensorAllocator(params, model_size);
                    if (!tensor_allocator_result) {
                        return lfs::Result<void>::failure(std::move(tensor_allocator_result.error()));
                    }
                    tensor_allocator = std::move(*tensor_allocator_result);
                }
                if (tensor_allocator) {
                    trainer_->setSplatTensorAllocator(tensor_allocator);
                    if (model) {
                        std::unique_lock scene_lock(trainer_->getRenderMutex());
                        if (auto result = lfs::training::migrateTrainingModelToAllocator(
                                params, *model, tensor_allocator, force_reallocation);
                            !result) {
                            return lfs::Result<void>::failure(
                                training_initialization_error(result.error()));
                        }
                        installExportableCapacityEnsure(*model);
                    }
                }
            }
            if (scene_) {
                installExportableDensifyBarrier();
            }
            if (params.optimization.pose_opt) {
                active_run_pose_opt_.store(true, std::memory_order_release);
            }
            LOG_DEBUG("Resuming from iteration {}", trainer_->get_current_iteration());
        } else {
            std::optional<lfs::training::TrainingModelGraphInstall> pending_install;
            std::optional<lfs::training::TemporalTrainingInput> temporal_input;
            std::vector<std::shared_ptr<core::Camera>> capture_cameras;
            if (params.temporal_training) {
                auto captures = lfs::training::loadSelectedTemporalTrainingCapture(
                    params, frozen_cameras, true, stop_token);
                if (!captures)
                    return lfs::Result<void>::failure(std::move(captures.error()));
                auto prepared = lfs::training::prepareTemporalTrainingInput(params, std::move(*captures), stop_token);
                if (!prepared)
                    return lfs::Result<void>::failure(std::move(prepared.error()));
                temporal_input = std::move(*prepared);
                capture_cameras = temporal_input->scene->getActiveCameras();
                const auto model_name = temporal_input->scene->getTrainingModelNodeName();
                pending_install.emplace();
                pending_install->model = temporal_input->scene->swapNodeModel(model_name, nullptr);
                if (!pending_install->model)
                    return lfs::Result<void>::failure(training_initialization_error("The prepared temporal scene has no training model"));
            } else {
                capture_cameras = std::move(frozen_cameras);
                if (!params.dataset.camera_masks.empty()) {
                    core::ScopedTimer timer("Training camera mask resolution and publication", 50.0,
                                            core::LogLevel::Info, LFS_SOURCE_SITE_CURRENT());
                    const auto norm_root =
                        params.dataset.data_path.empty()
                            ? std::filesystem::path{}
                            : lfs::io::normalize_absolute_dir_path(
                                  lfs::io::resolve_dataset_root(params.dataset.data_path));
                    const auto norm_images =
                        (!norm_root.empty() && !params.dataset.images.empty())
                            ? lfs::io::normalize_absolute_dir_path(
                                  norm_root / lfs::core::utf8_to_path(params.dataset.images))
                            : std::filesystem::path{};
                    const auto& validation_cameras =
                        !all_scene_cameras.empty() ? all_scene_cameras : capture_cameras;
                    if (auto synced = lfs::io::sync_camera_masks_on_cameras(
                            validation_cameras, params.dataset.camera_masks, norm_root, norm_images,
                            /*check_dimensions=*/true, /*tolerate_invalid_specs=*/false);
                        !synced) {
                        return lfs::Result<void>::failure(
                            training_initialization_error(synced.error().message));
                    }
                    if (scene_) {
                        runOnSceneOwnerThread(
                            [this] {
                                if (scene_) {
                                    core::ScopedTimer path_timer("Training camera path sync", 50.0,
                                                                 core::LogLevel::Info, LFS_SOURCE_SITE_CURRENT());
                                    const size_t nodes_synced =
                                        scene_->syncCameraAssetPaths(true, /*transient=*/false);
                                    if (nodes_synced == 0) {
                                        scene_->notifyMutation(
                                            core::Scene::MutationType::CAMERA_MASK_CHANGED,
                                            /*transient=*/false);
                                    }
                                }
                            },
                            [] {});
                    }
                }
            }
            if (scene_) {
                // The shared tensor storage is sized from the assembled model: splats appended with
                // --add-splat are only known once prepareTrainingModel has loaded them.
                if (!temporal_input) {
                    core::ScopedTimer timer("Training model preparation", 50.0,
                                            core::LogLevel::Info, LFS_SOURCE_SITE_CURRENT());
                    // With captured inputs a new model is private until the owner-thread install.
                    std::unique_lock scene_lock(trainer_->getRenderMutex(), std::defer_lock);
                    if (!graph_capture || graph_capture->training_model)
                        scene_lock.lock();
                    auto prepared = lfs::training::prepareTrainingModel(
                        params, *scene_, {}, graph_capture ? &*graph_capture : nullptr);
                    if (!prepared)
                        return lfs::Result<void>::failure(training_initialization_error(prepared.error()));
                    pending_install = std::move(*prepared);
                }
                auto* const model = pending_install ? pending_install->model.get() : graph_capture->training_model;

                auto tensor_allocator_result = createTrainingSplatTensorAllocator(
                    params, model ? static_cast<std::size_t>(model->size()) : 0);
                if (!tensor_allocator_result) {
                    return lfs::Result<void>::failure(std::move(tensor_allocator_result.error()));
                }
                auto tensor_allocator = std::move(*tensor_allocator_result);
                trainer_->setSplatTensorAllocator(tensor_allocator);
                if (model) {
                    std::unique_lock scene_lock(trainer_->getRenderMutex(), std::defer_lock);
                    if (!pending_install)
                        scene_lock.lock();
                    if (auto result = lfs::training::migrateTrainingModelToAllocator(params, *model, tensor_allocator);
                        !result) {
                        return lfs::Result<void>::failure(training_initialization_error(result.error()));
                    }
                }
            }

            if (scene_) {
                if (stop_token.stop_requested()) {
                    return lfs::Result<void>::failure(training_initialization_error(
                        "Training stop requested before scene-graph install"));
                }
                // Graph writes must run on the scene-owner thread. Do not hold
                // render_mutex across this wait: the owner thread may take it shared.
                std::expected<void, std::string> install_result;
                runOnSceneOwnerThread(
                    [&] {
                        core::ScopedTimer timer("Training model install", 50.0,
                                                core::LogLevel::Info, LFS_SOURCE_SITE_CURRENT());
                        if (pending_install) {
                            if (scene_rollback) {
                                scene_rollback->noteGraphWillMutate();
                            }
                            install_result = lfs::training::installTrainingModel(
                                *scene_, std::move(*pending_install));
                            if (install_result && graph_capture->point_cloud_node_id != core::NULL_NODE &&
                                !scene_->getNodeById(graph_capture->point_cloud_node_id)) {
                                installed_model_uuid = scene_->getTrainingModelNodeUuid();
                            }
                        } else if (auto* model = graph_capture->training_model) {
                            scene_->syncTrainingModelTopology(static_cast<size_t>(model->size()));
                            scene_->notifyMutation(lfs::core::Scene::MutationType::MODEL_CHANGED);
                        }
                        if (install_result) {
                            if (auto* model = scene_->getTrainingModel()) {
                                installExportableCapacityEnsure(*model);
                            }
                        }
                    },
                    [&] {
                        install_result = std::unexpected(
                            "Training scene-graph install cancelled during viewer shutdown");
                    });
                if (!install_result) {
                    return lfs::Result<void>::failure(
                        training_initialization_error(install_result.error()));
                }
            }

            std::optional<lfs::training::Trainer::TemporalInitialization> temporal_init;
            if (temporal_input)
                temporal_init.emplace(temporal_input->motion);
            if (auto result = trainer_->initialize(params, std::move(capture_cameras), std::move(temporal_init)); !result) {
                return lfs::Result<void>::failure(
                    training_initialization_error(result.error()));
            }
            active_run_pose_opt_.store(params.optimization.pose_opt, std::memory_order_release);
            lfs::core::Tensor::trim_memory_pool();
            if (scene_) {
                installExportableDensifyBarrier();
            }
        }

        if (stop_token.stop_requested()) {
            LOG_DEBUG("Training stop requested during initialization");
        }
        if (scene_rollback) {
            if (!params.temporal_training && !installed_model_uuid.is_nil()) {
                auto seed = std::make_unique<ResetSeed>();
                if (auto source = scene_rollback->takePointCloud()) {
                    source->preferred_id = graph_capture->point_cloud_node_id;
                    seed->point_cloud = std::move(*source);
                    seed->model_uuid = installed_model_uuid;
                    seed->parent_uuid = scene_rollback->pointCloudParent();
                    seed->point_cloud_modified = scene_rollback->pointCloudWasModified();
                    std::lock_guard lock(trainer_lifetime_mutex_);
                    reset_seed_ = std::move(seed);
                }
            }
            scene_rollback->commit();
        }

        // TrainingStarted is synchronously delivered to its subscribers. Keep
        // the completion handoff on the viewer thread and hold the training
        // worker behind it so renderer/GUI state is ready before train().
        const int total_iterations = getTotalIterations();
        const auto open_initialization_gate = [this](const bool failed) {
            {
                std::lock_guard lock(initialization_gate_mutex_);
                initialization_main_step_failed_ = failed;
                initialization_gate_open_ = true;
            }
            initialization_gate_cv_.notify_all();
        };
        const auto main_thread_step = [this, stop_token, total_iterations, open_initialization_gate] {
            bool failed = false;
            try {
                if (viewer_) {
                    auto* const rendering_manager = viewer_->getRenderingManager();
                    auto* const window_manager = viewer_->getWindowManager();
                    auto* const vulkan_context = window_manager ? window_manager->getVulkanContext() : nullptr;
                    std::shared_lock scene_lock(trainer_->getRenderMutex(), std::defer_lock);
                    if (scene_) {
                        scene_lock.lock();
                    }
                    auto* const model = scene_ ? scene_->getTrainingModel() : nullptr;
                    if (rendering_manager && vulkan_context && model) {
                        glm::ivec2 prime_size = rendering_manager->getRenderedSize();
                        if (prime_size.x <= 0 || prime_size.y <= 0) {
                            prime_size = window_manager ? window_manager->getWindowSize() : glm::ivec2{1280, 720};
                        }
                        if (auto ok = rendering_manager->ensureVksplatTrainingSharedScratchReady(
                                *vulkan_context, *model, prime_size);
                            !ok) {
                            LOG_WARN("VkSplat training shared-scratch pre-start prime skipped: {}", ok.error());
                        }
                    }
                }

                // Initialization has applied the editable parameters and the
                // worker is still behind this handoff's gate.
                if (!stop_token.stop_requested() && !trainer_->has_stopped()) {
                    if (scene_) {
                        (void)scene_->syncCameraAssetPaths(true, /*transient=*/true);
                    }
                    notifyUnusedCameraMasks();
                    notifySkysphereNotice();
                }
                if (state_machine_.getState() == TrainingState::Starting &&
                    !stop_token.stop_requested() &&
                    !trainer_->has_stopped()) {
                    if (!state_machine_.transitionTo(TrainingState::Running)) {
                        LOG_WARN("Failed to transition to Running");
                    }
                    training_start_time_ = std::chrono::steady_clock::now();
                    accumulated_training_time_ = std::chrono::steady_clock::duration{0};
                    state::TrainingStarted{.total_iterations = total_iterations}.emit();
                    if (initialization_pause_requested_.load(std::memory_order_acquire)) {
                        if (!state_machine_.transitionTo(TrainingState::Paused)) {
                            LOG_WARN("Failed to transition to Paused after initialization pause request");
                        }
                    }
                }
            } catch (const std::exception& error) {
                LOG_ERROR("Training main-thread initialization handoff failed: {}", error.what());
                failed = true;
            } catch (...) {
                LOG_ERROR("Training main-thread initialization handoff failed");
                failed = true;
            }
            open_initialization_gate(failed);
        };

        const auto cancel_main_thread_step = [open_initialization_gate] {
            open_initialization_gate(true);
        };
        if (viewer_) {
            if (!viewer_->postWork({
                    .run = main_thread_step,
                    .cancel = cancel_main_thread_step,
                })) {
                cancel_main_thread_step();
            }
        } else {
            main_thread_step();
        }

        {
            std::unique_lock lock(initialization_gate_mutex_);
            initialization_gate_cv_.wait(lock, [this] { return initialization_gate_open_; });
            if (initialization_main_step_failed_) {
                return lfs::Result<void>::failure(training_initialization_error(
                    "Training main-thread initialization handoff was cancelled"));
            }
        }
        return {};
    }

    void TrainerManager::pauseTraining() {
        if (!canPause()) {
            LOG_TRACE("Cannot pause: {}", getActionBlockedReason(TrainingAction::Pause));
            return;
        }

        if (trainer_) {
            trainer_->request_pause();
            // A day of per-day colors is detached, so the panel hears its pause from here.
            if (lfs::training::CommandCenter::instance().control_session_colors(
                    lfs::training::CommandCenter::SessionControl::Pause))
                dispatchTrainingPaused(getCurrentIteration());
            if (getState() == TrainingState::Starting) {
                initialization_pause_requested_.store(true, std::memory_order_release);
                LOG_INFO("Training pause requested during initialization");
                return;
            }
            accumulated_training_time_ += std::chrono::steady_clock::now() - training_start_time_;

            if (!state_machine_.transitionTo(TrainingState::Paused)) {
                LOG_WARN("Failed to transition to Paused");
            }

            LOG_INFO("Training pause requested at iteration {}", getCurrentIteration());
        }
    }

    void TrainerManager::resumeTraining() {
        if (!canResume()) {
            LOG_TRACE("Cannot resume: {}", getActionBlockedReason(TrainingAction::Resume));
            return;
        }
        if (!trainer_ && viewer_) {
            const auto session =
                viewer_->projectTrainingSessionState();
            if (session.available && !session.hydrated) {
                if (auto restored =
                        viewer_->restoreProjectTrainingSession(
                            true);
                    !restored) {
                    LOG_ERROR(
                        "Failed to restore training session: {}",
                        lfs::format_for_developer(restored.error()));
                }
                return;
            }
        }
        if (!trainer_)
            return;

        const int iter = getCurrentIteration();
        const bool need_thread = !isCompletionPending();

        if (!need_thread) {
            notifyUnusedCameraMasks();
            notifySkysphereNotice();
            trainer_->request_resume();
            lfs::training::CommandCenter::instance().control_session_colors(
                lfs::training::CommandCenter::SessionControl::Resume);
        }

        training_start_time_ = std::chrono::steady_clock::now();
        if (!state_machine_.transitionTo(TrainingState::Running)) {
            LOG_WARN("Failed to transition to Running");
        }
        if (need_thread) {
            // Checkpoint resume: publish Running before the worker begins its
            // off-thread storage preparation, avoiding a state race.
            launchTrainingThread();
        }

        state::TrainingResumed{.iteration = iter}.emit();
        LOG_INFO("Training resumed at iteration {}", iter);
    }

    void TrainerManager::pauseTrainingTemporary() {
        if (!isRunning() || !trainer_) {
            return;
        }

        const int iteration = getCurrentIteration();
        const bool was_paused = trainer_->is_paused();
        {
            std::lock_guard lock(temporary_pause_mutex_);
            if (temporary_pause_depth_ == 0) {
                temporary_pause_initially_paused_ = was_paused && !temporary_pause_resume_in_flight_;
                temporary_pause_resume_in_flight_ = false;
            }
            ++temporary_pause_depth_;
        }

        trainer_->request_pause();
        LOG_TRACE("Training temporary pause requested at iteration {}", iteration);
    }

    void TrainerManager::resumeTrainingTemporary() {
        const bool running = isRunning();
        const int iteration = getCurrentIteration();
        const bool trainer_present = trainer_ != nullptr;
        bool resume_training = false;
        bool root_initially_paused = false;
        {
            std::lock_guard lock(temporary_pause_mutex_);
            if (temporary_pause_depth_ == 0) {
                LOG_WARN("Temporary training resume ignored without active lease: iteration={}, running={}, trainer_present={}",
                         iteration,
                         running,
                         trainer_present);
                return;
            }
            root_initially_paused = temporary_pause_initially_paused_;
            --temporary_pause_depth_;
            resume_training = temporary_pause_depth_ == 0 && !root_initially_paused;
            if (temporary_pause_depth_ == 0) {
                temporary_pause_initially_paused_ = false;
                temporary_pause_resume_in_flight_ = resume_training && running && trainer_present;
            }
        }

        if (resume_training && running && trainer_) {
            trainer_->request_resume();
            LOG_TRACE("Training resumed from temporary pause at iteration {}", iteration);
        }
    }

    void TrainerManager::stopTraining() {
        if (viewer_ && !viewer_->isOnViewerThread()) {
            runOnSceneOwnerThread([this] { stopTraining(); }, [] {});
            return;
        }
        if (viewer_ && viewer_->cancelTrainingStartPreparation()) {
            return;
        }
        if (!canStop()) {
            LOG_TRACE("Cannot stop: {}", getActionBlockedReason(TrainingAction::Stop));
            return;
        }

        // A reopened project presents its checkpoint as paused before a live
        // trainer exists. Stop that stored session without allocating an
        // optimizer or executing a training step just to reach Edit Mode.
        if (!trainer_ && stored_session_presentation_active_) {
            if (!state_machine_.transitionTo(TrainingState::Paused)) {
                return;
            }
        }

        LOG_DEBUG("Requesting training stop");
        if (getState() == TrainingState::Running) {
            accumulated_training_time_ += std::chrono::steady_clock::now() - training_start_time_;
        }
        if (!state_machine_.transitionTo(TrainingState::Stopping)) {
            LOG_WARN("Failed to transition to Stopping");
        }

        if (trainer_) {
            trainer_->request_stop();
        }

        const bool has_thread = isCompletionPending();
        std::optional<std::stop_source> stop_source;
        if (has_thread) {
            std::lock_guard lock(training_thread_mutex_);
            stop_source = training_stop_source_;
        }
        if (stop_source) {
            stop_source->request_stop();
        }

        state::TrainingStopped{.iteration = getCurrentIteration(), .user_requested = true}.emit();
        LOG_INFO("Training stop requested at iteration {}", getCurrentIteration());

        if (!has_thread) {
            handleTrainingComplete(true);
            finishTrainingThreadJoin();
        }
    }

    bool TrainerManager::requestSaveProject() {
        if (viewer_) {
            const bool dispatched = viewer_->postWork({
                .run = [viewer = viewer_] {
                    if (auto saved = viewer->projectSave(true);
                        !saved) {
                        if (viewer->project_lifecycle_)
                            viewer->project_lifecycle_->publishSaveFailure(saved.error());
                    }
                },
                .cancel = {},
            });
            if (!dispatched) {
                LOG_WARN("Project save request dropped during viewer shutdown");
            }
            return dispatched;
        }

        if (trainer_ && isTrainingActive() &&
            trainer_->bound_project_path()) {
            static_cast<void>(
                trainer_
                    ->request_project_save());
            LOG_INFO("Project save requested at iteration {}", getCurrentIteration());
            return true;
        }
        LOG_WARN("Cannot save project snapshot - training not active or no project destination is bound");
        return false;
    }

    bool TrainerManager::waitForCompletion() {
        std::unique_lock<std::mutex> lock(completion_mutex_);
        if (viewer_ && viewer_->isOnViewerThread() && !training_joined_) {
            LOG_ERROR("Refusing to block the viewer thread on training completion");
            return false;
        }
        if (!completion_cv_.wait_for(lock, std::chrono::seconds(COMPLETION_TIMEOUT_SEC),
                                     [this] { return training_joined_; })) {
            LOG_ERROR("Training thread join timed out ({}s)", COMPLETION_TIMEOUT_SEC);
            return false;
        }
        return true;
    }

    void TrainerManager::launchTrainingThread() {
        if (trainer_)
            trainer_->resetFirstTrainingStep();
        suppress_completion_notification_.store(false, std::memory_order_relaxed);
        {
            std::lock_guard lock(training_thread_mutex_);
            training_stop_source_.reset();
            initialization_thread_done_ = false;
        }
        {
            std::lock_guard lock(completion_mutex_);
            training_joined_ = false;
            pending_completion_.reset();
        }
        {
            std::lock_guard lock(initialization_mutex_);
            initialization_complete_ = false;
            initialization_error_.reset();
        }
        {
            std::lock_guard lock(initialization_gate_mutex_);
            initialization_gate_open_ = false;
            initialization_main_step_failed_ = false;
        }
        initialization_pause_requested_.store(false, std::memory_order_release);
        completion_pending_.store(true, std::memory_order_release);

        last_training_error_.clear();
        bool worker_launched = false;
        struct LaunchRollbackGuard {
            TrainerManager* self;
            bool* launched;
            ~LaunchRollbackGuard() {
                if (*launched) {
                    return;
                }
                const auto err = training_initialization_error(
                    "Failed to launch training initialization thread");
                {
                    std::lock_guard lock(self->initialization_mutex_);
                    self->training_preparation_pending_ = false;
                    self->initialization_complete_ = true;
                    if (!self->initialization_error_) {
                        self->initialization_error_ = err;
                    }
                }
                self->initialization_cv_.notify_all();
                {
                    std::lock_guard lock(self->completion_mutex_);
                    self->training_joined_ = true;
                    self->pending_completion_.reset();
                }
                self->completion_pending_.store(false, std::memory_order_release);
                self->completion_cv_.notify_all();
                if (self->state_machine_.getState() == TrainingState::Starting) {
                    (void)self->state_machine_.transitionTo(TrainingState::Ready);
                }
            }
        } rollback_guard{this, &worker_launched};

        syncCropBox();
        auto worker = std::make_unique<std::jthread>(
            [this](const std::stop_token stop_token) {
                trainingInitializationThreadFunc(stop_token);
            });
        {
            std::lock_guard lock(training_thread_mutex_);
            training_stop_source_ = worker->get_stop_source();
            initialization_thread_ = std::move(worker);
        }
        worker_launched = true;
        training_thread_cv_.notify_one();
    }

    void TrainerManager::completionReaperLoop(const std::stop_token stop_token) {
        while (true) {
            std::unique_ptr<std::jthread> initialization_worker;
            std::unique_ptr<std::jthread> training_worker;
            {
                std::unique_lock lock(training_thread_mutex_);
                training_thread_cv_.wait(lock, [this, stop_token] {
                    return stop_token.stop_requested() ||
                           (initialization_thread_ && initialization_thread_done_) ||
                           training_thread_ != nullptr;
                });
                if (initialization_thread_ &&
                    (initialization_thread_done_ || stop_token.stop_requested())) {
                    initialization_worker = std::move(initialization_thread_);
                }
                training_worker = std::move(training_thread_);

                if (!initialization_worker && !training_worker && stop_token.stop_requested()) {
                    return;
                }
            }

            if (initialization_worker) {
                join_thread_if_not_current(*initialization_worker, "training initialization");
            }
            if (training_worker) {
                join_thread_if_not_current(*training_worker, "training execution");
            }

            // Initialization failures do not launch a training worker, but
            // still publish through the same completion/reaper path.
            bool completion_ready = false;
            {
                std::lock_guard lock(completion_mutex_);
                completion_ready = pending_completion_.has_value();
            }
            if (training_worker || completion_ready) {
                finishTrainingThreadJoin();
            }
        }
    }

    void TrainerManager::finishTrainingThreadJoin() {
        std::optional<TrainingCompletionData> completion;
        {
            std::lock_guard lock(completion_mutex_);
            training_joined_ = true;
            completion = std::move(pending_completion_);
            pending_completion_.reset();
        }
        completion_cv_.notify_all();

        if (!completion) {
            completion_pending_.store(false, std::memory_order_release);
            LOG_ERROR("Training worker exited without terminal completion data");
            return;
        }
        dispatchTrainingCompleted(std::move(*completion));
    }

    void TrainerManager::dispatchTrainingCompleted(TrainingCompletionData completion) {
        auto emit_completion = [this, completion = std::move(completion)]() mutable {
            if (!state_machine_.transitionToFinished(completion.reason)) {
                LOG_WARN("Failed to transition to Finished");
            }
            LOG_INFO("Training finished: iter={}, loss={:.6f}, time={:.1f}s",
                     completion.iteration, completion.final_loss, completion.elapsed_seconds);
            completion_pending_.store(false, std::memory_order_release);
            std::string error_message_key;
            if (completion.typed_error && !completion.typed_error->frames().empty()) {
                for (const auto& field : completion.typed_error->frames().front().fields.entries()) {
                    if (field.key == "message_key") {
                        if (const auto* key = std::get_if<std::string>(&field.value))
                            error_message_key = *key;
                    }
                }
            }
            const bool project_save_failed = completion.typed_error && std::ranges::any_of(completion.typed_error->frames(), [](const auto& frame) {
                                                 return frame.operation == lfs::training::Trainer::kTerminalSaveOperation;
                                             });
            if (project_save_failed && viewer_ && viewer_->project_lifecycle_)
                viewer_->project_lifecycle_->publishSaveFailure(*completion.typed_error);
            state::TrainingCompleted{
                .iteration = completion.iteration,
                .final_loss = completion.final_loss,
                .elapsed_seconds = completion.elapsed_seconds,
                .success = completion.success,
                .user_stopped = completion.user_stopped,
                .error = std::move(completion.error),
                .resource_exhausted = completion.resource_exhausted,
                .error_info = completion.typed_error
                                  ? std::optional(core::to_wire_error(*completion.typed_error))
                                  : std::nullopt,
                .suppress_notification = suppress_completion_notification_.exchange(false, std::memory_order_relaxed),
                .error_message_key = std::move(error_message_key),
                .project_save_failed = project_save_failed}
                .emit();
        };

        if (viewer_) {
            if (!viewer_->postWork({
                    .run = std::move(emit_completion),
                    .cancel = [this] {
                        completion_pending_.store(false, std::memory_order_release);
                    },
                })) {
                completion_pending_.store(false, std::memory_order_release);
                LOG_WARN("Training completion event dropped during viewer shutdown");
            }
            return;
        }
        emit_completion();
    }

    void TrainerManager::dispatchTrainingPaused(const int iteration) {
        auto emit_paused = [iteration] {
            state::TrainingPaused{.iteration = iteration}.emit();
        };

        if (viewer_) {
            if (!viewer_->postWork({
                    .run = std::move(emit_paused),
                    .cancel = [] {},
                })) {
                LOG_WARN("Training pause event dropped during viewer shutdown");
            }
            return;
        }
        emit_paused();
    }

    bool TrainerManager::isWaitingForFirstTrainingProgress() const {
        const auto state = getState();
        if (state == TrainingState::Starting)
            return true;
        if (!isCompletionPending() || !trainer_)
            return false;
        const bool can_be_in_first_step = state == TrainingState::Running || state == TrainingState::Stopping ||
                                          (state == TrainingState::Paused && !trainer_->is_paused());
        return can_be_in_first_step && !trainer_->hasCompletedFirstTrainingStep();
    }

    int TrainerManager::getCurrentIteration() const {
        if (trainer_) {
            return trainer_->get_progress_iteration();
        }
        if (stored_session_presentation_active_) {
            return stored_session_presentation_iteration_;
        }
        return 0;
    }

    float TrainerManager::getCurrentLoss() const {
        return trainer_ ? trainer_->get_current_loss() : 0.0f;
    }

    int TrainerManager::getTotalIterations() const {
        if (const auto params = ready_presentation_params(*this))
            return params->resolved_total_iterations();
        if (const auto frozen = pendingFreshStartTotalIterations())
            return *frozen;
        if (trainer_) {
            return trainer_->get_total_iterations();
        }
        if (stored_session_presentation_active_) {
            return stored_session_presentation_max_iterations_;
        }
        return 0;
    }

    int TrainerManager::getNumSplats() const {
        if (!trainer_) {
            if (stored_session_presentation_active_) {
                const core::Scene* scene = scene_;
                if (!scene && viewer_) {
                    scene = &viewer_->getScene();
                }
                if (scene) {
                    return static_cast<int>(
                        scene->getTrainingModelGaussianCount());
                }
            }
            return 0;
        }

        // Prefer scene metadata so UI polling does not dereference the live
        // training model while topology-changing refinement is in progress.
        const auto without_noise = [this](const std::size_t rows) {
            const std::size_t noise_rows = trainer_->noise_infill_row_count();
            return static_cast<int>(rows > noise_rows ? rows - noise_rows : 0);
        };
        if (scene_) {
            return without_noise(scene_->getTrainingModelGaussianCount());
        }

        // Legacy fallback for non-scene-backed trainers.
        if (trainer_->isInitialized()) {
            const std::shared_lock lock(trainer_->getRenderMutex());
            return without_noise(trainer_->get_strategy().get_model().size());
        }
        return 0;
    }

    int TrainerManager::getMaxGaussians() const {
        if (const auto params = ready_presentation_params(*this))
            return params->max_cap;
        if (!trainer_) {
            if (stored_session_presentation_active_)
                return stored_session_presentation_max_cap_;
            return 0;
        }
        return trainer_->getParams().optimization.max_cap;
    }

    std::optional<lfs::training::DensificationVramRoom> TrainerManager::getDensificationVramRoom() const {
        if (!trainer_)
            return std::nullopt;
        return lfs::training::densification_vram_room();
    }

    std::vector<size_t> TrainerManager::getSaveSteps() const {
        if (auto* const param_mgr = services().paramsOrNull(); param_mgr && param_mgr->isLoaded())
            return param_mgr->copyActiveParams().save_steps;
        if (trainer_)
            return trainer_->getParams().optimization.save_steps;
        return pending_opt_params_.save_steps;
    }

    void TrainerManager::setSaveSteps(std::vector<size_t> save_steps) {
        save_steps = normalize_save_steps(std::move(save_steps));
        apply_save_steps(pending_opt_params_, save_steps);

        bool updated_active_params = false;
        if (auto* const param_mgr = services().paramsOrNull()) {
            if (const auto loaded = param_mgr->ensureLoaded(); loaded) {
                param_mgr->modifyActiveParams([&save_steps](auto& params) {
                    apply_save_steps(params, save_steps);
                });
                updated_active_params = true;
            } else {
                LOG_WARN("Could not update save steps: {}", loaded.error());
            }
        }

        if (!updated_active_params && trainer_) {
            auto params = trainer_->getParams();
            apply_save_steps(params.optimization, save_steps);
            trainer_->setParams(params);
        }
    }

    const char* TrainerManager::getStrategyType() const {
        if (const auto params = ready_presentation_params(*this)) {
            // Return a static name: other threads (TCP, MCP, Python) read this
            // while the panel may replace the editable strategy string.
            const auto name = core::param::canonical_strategy_name(params->strategy);
            return name.empty() ? "unknown" : name.data();
        }
        if (trainer_ && trainer_->isInitialized()) {
            return trainer_->get_strategy().strategy_type();
        }
        if (stored_session_presentation_active_ &&
            !stored_session_presentation_strategy_.empty()) {
            return stored_session_presentation_strategy_.c_str();
        }
        return "unknown";
    }

    bool TrainerManager::isGutEnabled() const {
        if (const auto params = ready_presentation_params(*this))
            return params->gut;
        if (!trainer_) {
            if (stored_session_presentation_active_)
                return stored_session_presentation_gut_;
            return false;
        }
        return trainer_->getParams().optimization.gut;
    }

    float TrainerManager::getElapsedSeconds() const {
        const auto state = getState();
        if (state == TrainingState::Running) {
            const auto current = std::chrono::steady_clock::now() - training_start_time_;
            return std::chrono::duration<float>(accumulated_training_time_ + current).count();
        }
        return std::chrono::duration<float>(
                   accumulated_training_time_)
            .count();
    }

    float TrainerManager::getEstimatedRemainingSeconds() const {
        const float elapsed = getElapsedSeconds();
        const int current_iter = getCurrentIteration();
        const int total_iter = getTotalIterations();

        if (current_iter <= 0 || elapsed <= 0.0f || total_iter <= current_iter)
            return 0.0f;

        const float secs_per_iter = elapsed / static_cast<float>(current_iter);
        return secs_per_iter * static_cast<float>(total_iter - current_iter);
    }

    void TrainerManager::updateLoss(float loss) {
        std::lock_guard<std::mutex> lock(loss_buffer_mutex_);
        loss_buffer_.push_back(loss);
        while (loss_buffer_.size() > static_cast<size_t>(MAX_LOSS_POINTS)) {
            loss_buffer_.pop_front();
        }
        LOG_TRACE("Loss updated: {:.6f} (buffer size: {})", loss, loss_buffer_.size());
    }

    std::deque<float> TrainerManager::getLossBuffer() const {
        std::lock_guard<std::mutex> lock(loss_buffer_mutex_);
        return loss_buffer_;
    }

    void TrainerManager::updatePSNR(float psnr) {
        std::lock_guard<std::mutex> lock(psnr_buffer_mutex_);
        psnr_buffer_.push_back(psnr);
        while (psnr_buffer_.size() > static_cast<size_t>(MAX_PSNR_POINTS)) {
            psnr_buffer_.pop_front();
        }
    }

    std::deque<float> TrainerManager::getPSNRBuffer() const {
        std::lock_guard<std::mutex> lock(psnr_buffer_mutex_);
        return psnr_buffer_;
    }

    void TrainerManager::updateEvaluationMetrics(int iteration, float psnr, float ssim,
                                                 std::optional<float> lpips) {
        updatePSNR(psnr);
        std::lock_guard<std::mutex> lock(eval_metrics_mutex_);
        last_eval_metrics_ = EvaluationMetricsSnapshot{
            .iteration = iteration,
            .psnr = psnr,
            .ssim = ssim,
            .lpips = lpips};
        const auto position = std::lower_bound(
            evaluation_history_.begin(),
            evaluation_history_.end(), iteration,
            [](const EvaluationMetricsSnapshot& sample,
               const int target_iteration) {
                return sample.iteration <
                       target_iteration;
            });
        if (position != evaluation_history_.end() &&
            position->iteration == iteration) {
            *position = *last_eval_metrics_;
        } else {
            evaluation_history_.insert(
                position, *last_eval_metrics_);
        }
    }

    std::optional<TrainerManager::EvaluationMetricsSnapshot> TrainerManager::getLastEvaluationMetrics() const {
        std::lock_guard<std::mutex> lock(eval_metrics_mutex_);
        return last_eval_metrics_;
    }

    void TrainerManager::clearEvaluationMetrics() {
        {
            std::lock_guard<std::mutex> lock(psnr_buffer_mutex_);
            psnr_buffer_.clear();
        }
        {
            std::lock_guard<std::mutex> lock(eval_metrics_mutex_);
            last_eval_metrics_.reset();
            evaluation_history_.clear();
        }
    }

    lfs::io::project::MetricsChapter
    TrainerManager::captureProjectMetrics() const {
        using lfs::io::project::LastEvaluationMetrics;
        using lfs::io::project::MetricHistorySample;

        lfs::io::project::MetricsChapter result;
        const auto loss =
            lfs::training::CommandCenter::instance()
                .loss_history();
        result.loss_history.reserve(loss.size());
        for (const auto& sample : loss) {
            result.loss_history.push_back(
                MetricHistorySample{
                    .iteration = sample.iteration,
                    .value = sample.loss,
                });
        }
        {
            std::lock_guard<std::mutex> lock(
                eval_metrics_mutex_);
            result.psnr_history.reserve(
                evaluation_history_.size());
            for (const auto& sample :
                 evaluation_history_) {
                result.psnr_history.push_back(
                    MetricHistorySample{
                        .iteration =
                            sample.iteration,
                        .value = sample.psnr,
                    });
            }
            if (last_eval_metrics_) {
                result.last_evaluation =
                    LastEvaluationMetrics{
                        .iteration =
                            last_eval_metrics_
                                ->iteration,
                        .psnr =
                            last_eval_metrics_->psnr,
                        .ssim =
                            last_eval_metrics_->ssim,
                    };
            }
        }
        result.accumulated_training_seconds =
            getElapsedSeconds();
        result.finish_reason =
            toIoFinishReason(state_machine_.getFinishReason());
        return result;
    }

    void TrainerManager::restoreProjectMetrics(
        const lfs::io::project::MetricsChapter&
            metrics) {
        std::vector<
            lfs::training::LossHistoryPoint>
            loss;
        loss.reserve(metrics.loss_history.size());
        for (const auto& sample :
             metrics.loss_history) {
            loss.push_back({
                .iteration = sample.iteration,
                .loss = sample.value,
            });
        }
        lfs::training::CommandCenter::instance()
            .replace_loss_history(std::move(loss));

        {
            std::lock_guard<std::mutex> lock(
                loss_buffer_mutex_);
            loss_buffer_.clear();
            const std::size_t begin =
                metrics.loss_history.size() >
                        static_cast<std::size_t>(
                            MAX_LOSS_POINTS)
                    ? metrics.loss_history.size() -
                          MAX_LOSS_POINTS
                    : 0;
            for (std::size_t index = begin;
                 index < metrics.loss_history.size();
                 ++index) {
                loss_buffer_.push_back(
                    metrics.loss_history[index]
                        .value);
            }
        }
        {
            std::scoped_lock lock(
                psnr_buffer_mutex_,
                eval_metrics_mutex_);
            psnr_buffer_.clear();
            evaluation_history_.clear();
            evaluation_history_.reserve(
                metrics.psnr_history.size());
            const std::size_t begin =
                metrics.psnr_history.size() >
                        static_cast<std::size_t>(
                            MAX_PSNR_POINTS)
                    ? metrics.psnr_history.size() -
                          MAX_PSNR_POINTS
                    : 0;
            for (std::size_t index = 0;
                 index < metrics.psnr_history.size();
                 ++index) {
                const auto& sample =
                    metrics.psnr_history[index];
                evaluation_history_.push_back({
                    .iteration = sample.iteration,
                    .psnr = sample.value,
                    .ssim = 0.0f,
                    .lpips = std::nullopt,
                });
                if (index >= begin)
                    psnr_buffer_.push_back(
                        sample.value);
            }
            if (metrics.last_evaluation) {
                last_eval_metrics_ = {
                    .iteration =
                        metrics.last_evaluation
                            ->iteration,
                    .psnr =
                        metrics.last_evaluation
                            ->psnr,
                    .ssim =
                        metrics.last_evaluation
                            ->ssim,
                    .lpips = std::nullopt,
                };
                if (!evaluation_history_.empty() &&
                    evaluation_history_.back()
                            .iteration ==
                        last_eval_metrics_
                            ->iteration) {
                    evaluation_history_.back()
                        .ssim =
                        last_eval_metrics_->ssim;
                }
            } else {
                last_eval_metrics_.reset();
            }
        }
        accumulated_training_time_ =
            std::chrono::duration_cast<
                std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(
                    metrics
                        .accumulated_training_seconds));
        restored_accumulated_training_time_ =
            accumulated_training_time_;
        restored_finish_reason_ = metrics.finish_reason;
        restored_finish_published_ = false;
        if (trainer_) {
            applyRestoredCheckpointPresentation();
        }
    }

    void TrainerManager::clearRestoredProjectMetrics() {
        restored_accumulated_training_time_.reset();
        restored_finish_reason_.reset();
        restored_finish_published_ = false;
    }

    void TrainerManager::clearMetricHistory() {
        lfs::training::CommandCenter::instance().clear_loss_history();
        {
            std::lock_guard<std::mutex> lock(loss_buffer_mutex_);
            loss_buffer_.clear();
        }
        clearEvaluationMetrics();
        auto& store = app_store();
        lfs::core::reactive::BatchUpdate batch(store.store());
        store.eval_psnr.set(std::nullopt);
        store.eval_ssim.set(std::nullopt);
        store.eval_lpips.set(std::nullopt);
    }

    FinishReason TrainerManager::resolvedRestoredFinishReason() const {
        // UserStopped and Error are saved pauses: resume unless the run
        // already hit total. An error terminal save is a valid safe-point
        // snapshot; the persisted Error value is provenance, not a restore
        // directive. Only Completed still restores as Finished.
        if (restored_finish_reason_ &&
            *restored_finish_reason_ !=
                lfs::io::project::TrainingFinishReason::None &&
            *restored_finish_reason_ !=
                lfs::io::project::TrainingFinishReason::UserStopped &&
            *restored_finish_reason_ !=
                lfs::io::project::TrainingFinishReason::Error) {
            return fromIoFinishReason(*restored_finish_reason_);
        }
        int iteration = getCurrentIteration();
        if (checkpoint_baseline_iteration_ &&
            *checkpoint_baseline_iteration_ > iteration) {
            iteration = *checkpoint_baseline_iteration_;
        }
        const int total = getTotalIterations();
        if (total > 0 && iteration >= total) {
            return FinishReason::Completed;
        }
        return FinishReason::None;
    }

    void TrainerManager::applyRestoredCheckpointPresentation() {
        if (!trainer_) {
            return;
        }
        if (restored_accumulated_training_time_) {
            accumulated_training_time_ =
                *restored_accumulated_training_time_;
        }
        {
            std::lock_guard<std::mutex> lock(loss_buffer_mutex_);
            if (!loss_buffer_.empty()) {
                trainer_->restore_current_loss(loss_buffer_.back());
            }
        }
        const FinishReason finish_reason =
            resolvedRestoredFinishReason();
        if (finish_reason == FinishReason::None &&
            restored_finish_reason_ &&
            *restored_finish_reason_ ==
                lfs::io::project::TrainingFinishReason::
                    Error) {
            int iteration = getCurrentIteration();
            if (checkpoint_baseline_iteration_ &&
                *checkpoint_baseline_iteration_ >
                    iteration) {
                iteration =
                    *checkpoint_baseline_iteration_;
            }
            LOG_INFO(
                "Previous training run ended in an error; restoring as paused at iteration {}",
                iteration);
        }
        if (finish_reason != FinishReason::None &&
            getState() != TrainingState::Finished) {
            if (!state_machine_.transitionToFinished(finish_reason)) {
                LOG_WARN(
                    "Failed to install restored finish state {}",
                    static_cast<int>(finish_reason));
            }
        }
        if (finish_reason != FinishReason::None &&
            getState() == TrainingState::Finished &&
            !restored_finish_published_) {
            restored_finish_published_ = true;
            suppress_completion_notification_.store(
                true, std::memory_order_relaxed);
            state::TrainingCompleted{
                .iteration = getCurrentIteration(),
                .final_loss = getCurrentLoss(),
                .elapsed_seconds = getElapsedSeconds(),
                .success = finish_reason != FinishReason::Error,
                .user_stopped =
                    finish_reason == FinishReason::UserStopped,
                .error = std::nullopt,
                .resource_exhausted = false,
                .error_info = std::nullopt,
                .suppress_notification = true}
                .emit();
        }
        publishRestoredTrainingStore();
    }

    void TrainerManager::publishRestoredTrainingStore() {
        int iteration = getCurrentIteration();
        if (checkpoint_baseline_iteration_ &&
            *checkpoint_baseline_iteration_ > iteration) {
            iteration = *checkpoint_baseline_iteration_;
        }
        const int total_iterations = getTotalIterations();
        const float loss = getCurrentLoss();
        const int num_gaussians = getNumSplats();

        auto& store = app_store();
        lfs::core::reactive::BatchUpdate batch(store.store());
        store.iteration.set(iteration);
        store.total_iterations.set(total_iterations);
        store.loss.set(loss);
        store.num_gaussians.set(
            static_cast<std::int64_t>(num_gaussians));
        if (const auto last = getLastEvaluationMetrics()) {
            store.eval_psnr.set(last->psnr);
            store.eval_ssim.set(last->ssim);
            store.eval_lpips.set(last->lpips);
        }

        if (!trainer_) {
            return;
        }
        lfs::training::CommandCenter::instance().update_snapshot(
            lfs::training::HookContext{
                .iteration = iteration,
                .loss = loss,
                .num_gaussians = static_cast<std::size_t>(
                    std::max(0, num_gaussians)),
                .trainer = trainer_.get()},
            total_iterations,
            isPaused(),
            isRunning(),
            false,
            lfs::training::TrainingPhase::Idle);
    }

    void TrainerManager::trainingInitializationThreadFunc(std::stop_token stop_token) {
        lfs::Result<void> initialization_result;
        try {
            initialization_result = initializeTrainingOnWorker(stop_token);
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): normalize initialization exceptions into typed training errors.
            initialization_result = lfs::Result<void>::failure(training_initialization_error(
                std::format("Failed to initialize training: {}", error.what())));
        } catch (...) {
            // LFS-CENSUS-OK(empty-catch): normalize unknown initialization exceptions into typed training errors.
            initialization_result = lfs::Result<void>::failure(training_initialization_error(
                "Failed to initialize training: unknown error"));
        }

        if (!initialization_result) {
            const lfs::Error typed = initialization_result.error();
            const std::string error_message = typed.user_message().empty()
                                                  ? std::string(typed.detail())
                                                  : std::string(typed.user_message());
            const bool user_stopped = stop_token.stop_requested();
            if (!user_stopped) {
                LOG_ERROR("Training initialization failed: {}", error_message);
                {
                    std::lock_guard lock(last_error_mutex_);
                    last_error_ = error_message;
                }
                last_training_error_.set(typed);
            }

            // The initialization helper rolls back all scene changes before
            // this existing completion/error path is made observable. Keep
            // this worker-side path limited to completion data: the reaper
            // owns the joins, and joining initialization_thread_ here would
            // self-join.
            {
                std::lock_guard lock(completion_mutex_);
                pending_completion_ = TrainingCompletionData{
                    .iteration = 0,
                    .final_loss = 0.0f,
                    .elapsed_seconds = 0.0f,
                    .success = user_stopped,
                    .user_stopped = user_stopped,
                    .resource_exhausted = false,
                    .reason = user_stopped ? FinishReason::UserStopped : FinishReason::Error,
                    .error = user_stopped ? std::string{} : error_message,
                    .typed_error = user_stopped ? std::nullopt : std::optional{typed}};
            }
            {
                std::lock_guard lock(initialization_mutex_);
                initialization_complete_ = true;
                initialization_error_ = user_stopped ? std::nullopt : std::optional{typed};
            }
            initialization_cv_.notify_all();
            release_training_thread_local_cuda_caches();
            {
                std::lock_guard lock(training_thread_mutex_);
                initialization_thread_done_ = true;
            }
            training_thread_cv_.notify_one();
            LOG_INFO("Training initialization thread finished");
            return;
        }

        // The initialization thread must not execute train(). A new jthread
        // gives the training loop a clean CUDA/tensor thread-local context.
        auto training_worker = std::make_unique<std::jthread>(
            [this](const std::stop_token training_stop_token) {
                trainingThreadFunc(training_stop_token);
            });
        {
            std::lock_guard lock(training_thread_mutex_);
            training_stop_source_ = training_worker->get_stop_source();
            if (stop_token.stop_requested()) {
                training_stop_source_->request_stop();
            }
            training_thread_ = std::move(training_worker);
            initialization_thread_done_ = true;
        }
        {
            std::lock_guard lock(initialization_mutex_);
            initialization_complete_ = true;
            initialization_error_.reset();
        }
        initialization_cv_.notify_all();
        release_training_thread_local_cuda_caches();
        training_thread_cv_.notify_one();
    }

    void TrainerManager::trainingThreadFunc(std::stop_token stop_token) {
        {
            std::unique_lock lock(initialization_gate_mutex_);
            initialization_gate_cv_.wait(lock, [this] { return initialization_gate_open_; });
            if (initialization_main_step_failed_) {
                LOG_ERROR("Training execution blocked because the main-thread initialization handoff failed");
                return;
            }
        }
        LOG_TIMER("Training execution");

        trainer_->setOnIterationStart([this] {
            if (auto* pm = services().paramsOrNull(); pm && pm->consumeDirty()) {
                const auto serial = pm->dirtySerial();
                if (auto error = applyPendingParams(); !error.empty()) {
                    pm->restoreActiveParamsIfUnchanged(serial, trainer_->getParams().optimization);
                    python::bump_scene_generation();
                    const auto operation = lfs::OperationId::generate();
                    lfs::ErrorBus::instance().publish({
                        .error = lfs::make_error({
                            .code = lfs::ErrorCode::InvalidArgument,
                            .domain = lfs::ErrorDomain::Training,
                            .severity = lfs::Severity::Warning,
                            .user_message = LOC("training.parameters_rejected"),
                            .detail = std::move(error),
                            .detection = LFS_SOURCE_SITE_CURRENT(),
                        }),
                        .surface = lfs::ErrorSurface::Toast,
                        .actions = {},
                        .operation_id = operation,
                    });
                }
            }
        });
        trainer_->setOnPaused([this](const int iteration) {
            dispatchTrainingPaused(iteration);
        });

        lfs::core::run_guarded<void>(
            lfs::core::TaskContext{
                .name = "training-worker",
                .domain = lfs::ErrorDomain::Training,
                .operation_id = lfs::OperationId::generate(),
                .site = LFS_SOURCE_SITE_CURRENT(),
            },
            [this, stop_token]() -> lfs::Result<void> {
                LOG_DEBUG("Starting trainer->train() with stop token");
                if (auto trained = trainer_->train(stop_token); !trained || stop_token.stop_requested())
                    return trained;
                return refitSessionColors(stop_token);
            },
            [this](lfs::Result<void>&& result) {
                if (result) {
                    handleTrainingComplete(true);
                } else {
                    const auto& error = result.error();
                    const std::string message =
                        error.user_message().empty() ? std::string(error.detail())
                                                     : std::string(error.user_message());
                    LOG_ERROR("Training failed: {}", message);
                    lfs::core::ErrorReporter::get().report(error, lfs::core::ReportChannel::OwnerLog);
                    handleTrainingComplete(
                        false, message,
                        error.code() == lfs::ErrorCode::ResourceExhausted, error);
                }
            });

        release_training_thread_local_cuda_caches();
    }

    lfs::Status TrainerManager::refitSessionColors(const std::stop_token stop_token) {
        auto prepared = lfs::training::prepare_session_colors(*trainer_, trainer_->getParams());
        if (!prepared)
            return lfs::Status::failure(std::move(prepared.error()));
        if (!*prepared)
            return {};
        auto* const gui_manager = viewer_ ? viewer_->getGuiManager() : nullptr;
        auto refit = lfs::training::run_session_colors_beside(
            *trainer_, **prepared, stop_token,
            [this, gui_manager](const lfs::training::SessionRefit& refit, const size_t day, const size_t days) {
                if (isPaused() && lfs::training::CommandCenter::instance().control_session_colors(
                                      lfs::training::CommandCenter::SessionControl::Pause))
                    dispatchTrainingPaused(getCurrentIteration());
                if (!gui_manager)
                    return;
                const auto date = lfs::training::format_capture_day(refit.day);
                gui_manager->enqueueToast({
                    .title = LOC("window.training"),
                    .message = std::vformat(LOC("toast.session_colors_day"), std::make_format_args(day, days, date)),
                    .level = gui::ErrorNoticeLevel::Info,
                    .fingerprint = 0x4c4653534e434c00ULL + day,
                });
            });
        if (!refit && refit.error().code() == lfs::ErrorCode::Cancelled) {
            LOG_WARN("{}; the main outputs are complete", lfs::format_for_developer(refit.error()));
            return {};
        }
        return refit;
    }

    void TrainerManager::handleTrainingComplete(const bool success, const std::string& error,
                                                const bool resource_exhausted,
                                                const std::optional<lfs::Error>& typed_error) {
        if (!error.empty()) {
            {
                std::lock_guard lock(last_error_mutex_);
                last_error_ = error;
            }
            LOG_ERROR("Training error: {}", error);
        }
        if (typed_error) {
            last_training_error_.set(*typed_error);
        }

        const float elapsed = getElapsedSeconds();
        const int final_iter = getCurrentIteration();
        const float final_loss = getCurrentLoss();
        const bool user_stopped = (getState() == TrainingState::Stopping);

        if (!user_stopped) {
            if (!state_machine_.transitionTo(TrainingState::Stopping)) {
                LOG_WARN("Failed to transition to Stopping");
            }
        }

        const FinishReason reason = !success       ? FinishReason::Error
                                    : user_stopped ? FinishReason::UserStopped
                                                   : FinishReason::Completed;

        {
            std::lock_guard lock(completion_mutex_);
            pending_completion_ = TrainingCompletionData{
                .iteration = final_iter,
                .final_loss = final_loss,
                .elapsed_seconds = elapsed,
                .success = success,
                .user_stopped = user_stopped,
                .resource_exhausted = resource_exhausted,
                .reason = reason,
                .error = error.empty() ? std::nullopt : std::optional(error),
                .typed_error = typed_error};
        }
    }

    void TrainerManager::setupEventHandlers() {
        using namespace lfs::core::events;

        lfs::training::CommandCenter::instance().bind_state_events();

        const auto keep = [this](const std::type_index type, const lfs::event::HandlerId id) {
            event_handlers_.emplace_back(type, id);
        };

        // Training control commands
        keep(typeid(cmd::StartTraining), cmd::StartTraining::when([this](const auto&) {
                 if (viewer_) {
                     if (auto result = viewer_->startTraining();
                         !result) {
                         LOG_ERROR(
                             "Failed to start training: {}",
                             result.error());
                     }
                     return;
                 }
                 startTraining();
             }));

        keep(typeid(cmd::PauseTraining), cmd::PauseTraining::when([this](const auto&) {
                 pauseTraining();
             }));

        keep(typeid(cmd::ResumeTraining), cmd::ResumeTraining::when([this](const auto&) {
                 resumeTraining();
             }));

        keep(typeid(cmd::StopTraining), cmd::StopTraining::when([this](const auto&) {
                 stopTraining();
             }));

        keep(typeid(state::SceneChanged), state::SceneChanged::when([this](const auto& event) {
                 constexpr std::uint32_t reconcile_flags =
                     static_cast<std::uint32_t>(core::Scene::MutationType::CAMERA_TRAINING_CHANGED) |
                     static_cast<std::uint32_t>(core::Scene::MutationType::CAMERA_IMAGE_AVAILABILITY_CHANGED) |
                     static_cast<std::uint32_t>(core::Scene::MutationType::NODE_ADDED) |
                     static_cast<std::uint32_t>(core::Scene::MutationType::NODE_REMOVED) |
                     static_cast<std::uint32_t>(core::Scene::MutationType::CLEARED);
                 if (event.mutation_flags & reconcile_flags)
                     requestAutoScheduleReconciliation();

                 auto* const gui_manager = viewer_ ? viewer_->getGuiManager() : nullptr;
                 if (gui_manager) {
                     const bool training_active = hasLiveTrainingThread() && (isRunning() || isPaused());
                     detail::dispatch_camera_training_notice(event.mutation_flags, training_active, [gui_manager] {
                         gui_manager->enqueueToast({
                             .title = LOC("window.training"),
                             .message = LOC("toast.camera_training_next_run"),
                             .level = gui::ErrorNoticeLevel::Info,
                             .fingerprint = 0x4c465343414d0001ULL,
                         });
                     });
                 }
             }));

        // Listen for training progress events - update loss buffer
        keep(typeid(state::TrainingProgress), state::TrainingProgress::when([this](const auto& event) {
                 updateLoss(event.loss);
             }));

        // Listen for evaluation completed events - update PSNR buffer
        keep(typeid(state::EvaluationCompleted), state::EvaluationCompleted::when([this](const auto& event) {
                 updateEvaluationMetrics(event.iteration, event.psnr, event.ssim,
                                         event.lpips);
             }));
    }

    std::vector<std::shared_ptr<lfs::core::Camera>> TrainerManager::getAllCamList() const {
        if (scene_) {
            return scene_->getAllCameras();
        }
        return {};
    }

    std::expected<lfs::training::Trainer::CameraMetricsSnapshot, std::string>
    TrainerManager::computeCameraMetricsForCameraId(
        const int camera_id,
        const bool include_ssim,
        const lfs::training::Trainer::CameraMetricsAppearanceConfig& appearance) const {
        std::shared_ptr<lfs::training::Trainer> trainer;
        std::shared_ptr<lfs::core::Camera> cam;
        {
            std::lock_guard<std::mutex> lock(trainer_lifetime_mutex_);
            if (!trainer_) {
                return std::unexpected("trainer unavailable");
            }
            if (!scene_) {
                return std::unexpected("scene unavailable");
            }
            trainer = trainer_;
            cam = scene_->getCameraByUid(camera_id);
        }

        if (!cam) {
            return std::unexpected(std::format("camera {} not found", camera_id));
        }

        // Release trainer_lifetime_mutex_ before acquiring render_mutex_ inside
        // computeCameraMetrics to avoid three-thread lock inversion with project writes.
        return trainer->computeCameraMetrics(*cam, include_ssim, appearance);
    }

    bool TrainerManager::hasInitializedTrainer() const {
        std::lock_guard<std::mutex> lock(trainer_lifetime_mutex_);
        return trainer_ && trainer_->isInitialized();
    }

    lfs::core::param::DatasetConfig& TrainerManager::getEditableDatasetParams() {
        if (auto* const param_mgr = services().paramsOrNull())
            return param_mgr->getDatasetConfig();
        return pending_dataset_params_;
    }

    const lfs::core::param::DatasetConfig& TrainerManager::getEditableDatasetParams() const {
        if (const auto* const param_mgr = services().paramsOrNull())
            return param_mgr->getDatasetConfig();
        return pending_dataset_params_;
    }

    bool TrainerManager::isDatasetEditable() const {
        return !hasTrainer() || (getState() == TrainingState::Ready && getCurrentIteration() == 0);
    }

    bool TrainerManager::canChangeStrategy(const std::string_view strategy) const {
        if (!trainer_)
            return true;
        // A finished run cannot continue: Start resets to a fresh trainer that takes the edited preset.
        if (isFinished())
            return true;
        const auto canonical = core::param::canonical_strategy_name(strategy);
        if (trainer_->isInitialized())
            return canonical == trainer_->get_strategy().strategy_type();
        if (isDatasetEditable())
            return true;
        return canonical == core::param::canonical_strategy_name(trainer_->getParams().optimization.strategy);
    }

    bool TrainerManager::rejectsIterationLimit(const std::size_t iterations) const {
        return isPaused() &&
               iterations <= static_cast<std::size_t>(std::max(0, getCurrentIteration()));
    }

    std::string TrainerManager::validateTemporalOptimizationEdit(const core::param::OptimizationParameters& candidate) const {
        if (!trainer_ || !trainer_->isTemporalTraining())
            return {};
        auto proposed = trainer_->getParams();
        if (isDatasetEditable())
            proposed.dataset = getEditableDatasetParams();
        proposed.optimization = candidate;
        proposed.apply_temporal_defaults();
        return proposed.validate_temporal_options();
    }

    bool TrainerManager::isFixedTemporalProperty(const std::string_view property) const {
        const auto fields = core::param::temporal_calibration_properties();
        return std::ranges::find(fields, property, &core::param::TemporalCalibrationProperty::id) != fields.end() &&
               trainer_ && trainer_->isTemporalTraining();
    }

    bool TrainerManager::canChangeProperty(const core::prop::PropertyMeta& meta,
                                           const std::any& current_value,
                                           const std::any& new_value) const {
        if (!meta.needs_restart())
            return true;
        if (!trainer_ || isDatasetEditable() || isFinished())
            return true;
        return meta.values_equal(current_value, new_value);
    }

    lfs::core::param::TrainingParameters TrainerManager::getEditableTrainingParams(
        const ParameterManager& parameter_manager) const {
        const auto configured_dataset = parameter_manager.copyDatasetConfig();
        auto params = parameter_manager.createForDataset(
            configured_dataset.data_path,
            configured_dataset.output_path);
        if (hasTrainer() && trainer_->isInitialized() && !isDatasetEditable()) {
            params.dataset = trainer_->getParams().dataset;
        } else if (services().paramsOrNull()) {
            params.dataset = configured_dataset;
        } else if (hasTrainer() || !pending_dataset_params_.data_path.empty()) {
            params.dataset = pending_dataset_params_;
        }
        return params;
    }

    core::param::TrainingParameters TrainerManager::pendingTrainingParams(const core::param::TrainingParameters& previous_params) const {
        auto params = previous_params;

        // Export and training use the same shared editable configuration.
        if (auto* const param_mgr = services().paramsOrNull()) {
            const auto editable_params = getEditableTrainingParams(*param_mgr);
            params.dataset = editable_params.dataset;
            params.optimization = editable_params.optimization;
            params.server = editable_params.server;
            LOG_DEBUG("Applied params: strategy={}, iter={}, max_cap={}",
                      params.optimization.strategy, params.optimization.iterations, params.optimization.max_cap);
        } else {
            params.dataset = pending_dataset_params_;
            params.optimization = pending_opt_params_;
        }

        if (params.temporal_training)
            params.apply_temporal_defaults();
        return params;
    }

    std::optional<lfs::training::Trainer::EquirectBackgroundView> TrainerManager::equirectBackgroundView() const {
        if (!trainer_)
            return std::nullopt;
        // Follow the panel only where applyPendingParams() would hand its values to this trainer.
        const auto* const param_mgr = services().paramsOrNull();
        if (param_mgr && param_mgr->isLoaded() && !isFinished() &&
            !(trainer_->isInitialized() && trainer_->getParams().resume_checkpoint.has_value())) {
            if (const auto active = param_mgr->copyActiveParams(); canChangeStrategy(active.strategy))
                return trainer_->equirect_background_view(active);
        }
        return trainer_->equirect_background_view(trainer_->getParams().optimization);
    }

    std::string TrainerManager::applyPendingParams() {
        if (!trainer_)
            return {};

        if (trainer_->isInitialized() && trainer_->getParams().resume_checkpoint.has_value()) {
            if (auto* const param_mgr = services().paramsOrNull()) {
                auto params = trainer_->getParams();
                const auto active = param_mgr->copyActiveParams();
                params.optimization.save_steps = active.save_steps;
                params.optimization.keep_all_checkpoints = active.keep_all_checkpoints;
                trainer_->setParams(params);
                param_mgr->importTrainingParams(params);
            }
            LOG_DEBUG("Applied save preferences for checkpoint-backed trainer");
            return {};
        }

        const auto previous_params = trainer_->getParams();
        auto params = pendingTrainingParams(previous_params);

        if (params.temporal_training) {
            if (auto error = params.validate_temporal_options(); !error.empty())
                return error;
        }

        // A different preset belongs to the next run. The current strategy owns
        // optimizer/refinement state that cannot consume another strategy's settings.
        const bool first_start = !trainer_->isInitialized() && getState() == TrainingState::Starting;
        if (!first_start && !canChangeStrategy(params.optimization.strategy))
            return {};

        if (!trainer_->isInitialized() && scene_) {
            auto cameras = scene_->getActiveCameras();
            if (evaluationSplitNeedsRefresh(previous_params, params, cameras))
                refreshCameraEvaluationSplit(std::move(cameras), params);
        }
        trainer_->setParams(params);
        return {};
    }

} // namespace lfs::vis
