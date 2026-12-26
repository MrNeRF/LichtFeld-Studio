/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "model_alignment_ops.hpp"
#include "core/logger.hpp"
#include "core/services.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "geometry/model_registration.hpp"
#include "gui/gui_manager.hpp"
#include "operation/undo_entry.hpp"
#include "operation/undo_history.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/viewport_request_builder.hpp"
#include "scene/scene_manager.hpp"
#include "training/trainer.hpp"
#include "training/training_manager.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "visualizer_impl.hpp"
#include <algorithm>
#include <cmath>
#include <expected>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <shared_mutex>
#include <stdexcept>
#include <utility>

namespace lfs::vis::op {

    ModelAlignmentOperator* ModelAlignmentOperator::active_ = nullptr;
    std::mutex ModelAlignmentOperator::published_session_mutex_;
    std::weak_ptr<const ModelAlignmentOperator::Session> ModelAlignmentOperator::published_session_;

    std::shared_ptr<const ModelAlignmentOperator::Session> ModelAlignmentOperator::savedViewSession() {
        const std::lock_guard lock(published_session_mutex_);
        return published_session_.lock();
    }

    void ModelAlignmentOperator::publishSavedView() {
        const std::lock_guard lock(published_session_mutex_);
        published_session_ = session_;
    }
    const OperatorDescriptor ModelAlignmentOperator::DESCRIPTOR = {
        .builtin_id = BuiltinOp::ModelAlignment,
        .label = "Align Models",
        .description = "Align two models using matching points",
        .icon = "align",
        .flags = OperatorFlags::REGISTER,
        .source = OperatorSource::CPP,
        .poll_deps = PollDependency::SCENE | PollDependency::SELECTION,
    };
    ModelAlignmentOperator::ModelAlignmentOperator()
        : PointPickOperator(point_state_, std::numeric_limits<int>::max(), "align.status_no_surface"),
          point_state_(publish_align_state_generation, true) {}
    namespace {
        std::array<const core::SceneNode*, 2> selectedPair(const OperatorContext& ctx, const OperatorProperties* props) {
            auto names = ctx.scene().getSelectedNodeNames();
            if (names.size() != 2)
                return {};
            const auto& scene = ctx.scene().getScene();
            // Use scene order for callers without explicit roles.
            for (const auto* node : scene.getNodes()) {
                if (node->name == names[0])
                    break;
                if (node->name == names[1]) {
                    std::swap(names[0], names[1]);
                    break;
                }
            }
            const auto reference = props ? props->get_or<std::string>("reference", names[0]) : names[0];
            const auto moving = props ? props->get_or<std::string>("moving", names[1]) : names[1];
            if (reference == moving || std::find(names.begin(), names.end(), reference) == names.end() ||
                std::find(names.begin(), names.end(), moving) == names.end())
                return {};
            return {scene.getNode(reference), scene.getNode(moving)};
        }

        // Copies an even share of the splats to the CPU, in the frame of the model.
        std::vector<geometry::RegistrationSplat> snapshotSplats(const core::SplatData& model) {
            constexpr size_t MAX_SPLATS = 1'500'000;
            const bool has_tree = model.lod_tree && model.lod_tree->has_tree();
            const auto leaves = has_tree ? core::make_lod_leaf_view(model) : nullptr;
            const auto& source = leaves ? *leaves : model;
            const size_t total = source.size();
            const size_t stride = (total + MAX_SPLATS - 1) / MAX_SPLATS;
            const size_t count = total == 0 ? 0 : (total + stride - 1) / stride;
            if (count == 0)
                return {};
            std::vector<int> rows(count);
            for (size_t i = 0; i < count; ++i)
                rows[i] = static_cast<int>(i * stride);
            const auto fetch = [&](const core::Tensor& tensor) {
                const auto index = core::Tensor::from_vector(rows, {count}, tensor.device());
                return tensor.index_select(0, index).cpu().contiguous();
            };
            const auto fetch_floats = [&](const core::Tensor& tensor) {
                const auto selected = fetch(tensor);
                return selected.dtype() == core::DataType::Float32 ? selected : selected.to(core::DataType::Float32).contiguous();
            };
            const auto means = fetch_floats(source.means_raw());
            const auto rotations = fetch_floats(source.rotation_raw());
            const auto scales = fetch_floats(source.scaling_raw());
            const auto opacities = fetch_floats(source.opacity_raw());
            const auto colors = fetch_floats(source.sh0_raw());
            const auto deleted = source.has_deleted_mask() && source.deleted_mask_matches_size()
                                     ? fetch(source.deleted()).to(core::DataType::Float32).contiguous()
                                     : core::Tensor{};
            const auto* const p = means.ptr<float>();
            const auto* const r = rotations.ptr<float>();
            const auto* const s = scales.ptr<float>();
            const auto* const o = opacities.ptr<float>();
            const auto* const c = colors.ptr<float>();
            const auto* const d = deleted.is_valid() ? deleted.ptr<float>() : nullptr;
            constexpr float SH_C0 = 0.28209479177387814f;

            std::vector<geometry::RegistrationSplat> out;
            out.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                if (d && d[i] != 0.0f)
                    continue;
                out.push_back({
                    .position = glm::vec3(p[3 * i], p[3 * i + 1], p[3 * i + 2]),
                    .rotation = glm::quat(r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]),
                    .scale = glm::exp(glm::vec3(s[3 * i], s[3 * i + 1], s[3 * i + 2])),
                    .color = glm::clamp(SH_C0 * glm::vec3(c[3 * i], c[3 * i + 1], c[3 * i + 2]) + 0.5f, 0.0f, 1.0f),
                    .opacity = 1.0f / (1.0f + std::exp(-o[i])),
                });
            }
            return out;
        }

        // Whether some trainer may still step. Stopping counts, and so does a worker that has not wound down.
        bool trainingMayStep() {
            const auto* const trainers = services().trainerOrNull();
            if (!trainers)
                return false;
            const auto state = trainers->getStateMachine().getState();
            if (state == TrainingState::Paused)
                return false;
            return state == TrainingState::Starting || state == TrainingState::Running || state == TrainingState::Stopping ||
                   trainers->hasLiveTrainingThread();
        }

        // Keeps a trainer from writing its model for as long as this lives. The render lock holds the topology,
        // the access lock the values, and the read bracket orders GPU copies after the last optimizer step.
        class ModelReadGuard {
        public:
            explicit ModelReadGuard(training::Trainer* const trainer) : trainer_(trainer) {
                if (!trainer_)
                    return;
                render_lock_ = std::shared_lock(trainer_->getRenderMutex());
                access_lock_ = std::shared_lock(trainer_->getModelAccessMutex());
                (void)trainer_->beginModelRead(stream_);
            }
            ~ModelReadGuard() {
                if (!trainer_)
                    return;
                try {
                    trainer_->endModelRead(stream_);
                } catch (const std::exception& e) {
                    // The copies ended on the CPU, so nothing on the GPU is still reading.
                    LOG_ERROR("Automatic model alignment could not close its model read: {}", e.what());
                }
            }
            ModelReadGuard(const ModelReadGuard&) = delete;
            ModelReadGuard& operator=(const ModelReadGuard&) = delete;

        private:
            training::Trainer* trainer_;
            cudaStream_t stream_ = core::getCurrentCUDAStream();
            std::shared_lock<std::shared_mutex> render_lock_, access_lock_;
        };
    } // namespace
    struct ModelAlignmentOperator::AutoJob {
        std::atomic<float> progress{0.0f};
        std::atomic<bool> done{false}; // Set once the result is final, collected by the modal tick.
        ModelContent content;
        std::expected<geometry::RegistrationResult, geometry::RegistrationError> result =
            std::unexpected(geometry::RegistrationError::Cancelled);
        std::jthread thread; // Last, so that it joins before the rest goes away.
    };

    ModelAlignmentOperator::~ModelAlignmentOperator() {
        end();
        for (const auto& job : retired_jobs_)
            job->thread.join();
    }

    std::optional<ModelAlignmentOperator::ModelContent> ModelAlignmentOperator::modelContent(const core::Scene& scene) const {
        if (!session_)
            return std::nullopt;
        ModelContent content;
        for (size_t i = 0; i < content.size(); ++i) {
            const auto* node = scene.getNodeByUuid(session_->nodes[i]);
            const auto identity = node ? scene.collisionSourceIdentity(node->id) : std::nullopt;
            if (!identity)
                return std::nullopt;
            content[i] = *identity;
        }
        return content;
    }

    void ModelAlignmentOperator::startAutoAlign(const SceneManager& manager) {
        auto* gui = services().guiOrNull();
        auto* viewer = gui ? gui->getViewer() : nullptr;
        if (!session_ || auto_job_ || pointEditingBlocked())
            return;
        const auto& scene = manager.getScene();
        // Every step changes its model, and the content revision that a result is checked against covers the
        // whole scene. Training a third model would therefore void the search as well.
        if (trainingMayStep()) {
            setStatus("align.auto_training", 5.0);
            return;
        }
        geometry::RegistrationOptions options;
        if (completePairCount() >= 3) {
            // The user has settled which places match. Searching again could only disagree.
            const auto pair_fit = computePairPreviewTransform();
            if (!pair_fit) {
                reportPairFitFailure();
                return;
            }
            options.initial_guesses.emplace_back(*pair_fit);
            options.global_search = false;
        } else {
            options.initial_guesses.emplace_back(1.0); // Models that already sit nearly right.
        }
        // Taken before the copy: a change in between makes the result stale instead of wrong.
        const auto content = modelContent(scene);
        if (!viewer || !content)
            return;
        std::array<std::vector<geometry::RegistrationSplat>, 2> splats;
        try {
            // A paused trainer may still finish a step.
            auto* const trainers = services().trainerOrNull();
            const ModelReadGuard guard(trainers ? trainers->getTrainer() : nullptr);
            for (size_t i = 0; i < splats.size(); ++i) {
                const auto* node = scene.getNodeByUuid(session_->nodes[i]);
                if (!node || !node->model)
                    throw std::runtime_error("a model is not loaded");
                splats[i] = snapshotSplats(*node->model);
            }
        } catch (const std::exception& e) {
            LOG_ERROR("Automatic model alignment could not read the models: {}", e.what());
            setStatus("align.auto_failed", 8.0);
            return;
        }
        auto_fit_.reset();
        const auto job = std::make_shared<AutoJob>();
        job->content = *content;
        const auto wake = [viewer] {
            (void)viewer->postWork({.run = [] {
                                        if (active_)
                                            active_->markOverlayDirty();
                                    },
                                    .cancel = {}});
        };
        // The job owns its thread, so the thread holds a plain pointer to it. Whoever drops a job joins first.
        auto search = [job = job.get(), wake, world = session_->world, splats = std::move(splats),
                       options = std::move(options)](const std::stop_token stop) mutable {
            try {
                options.stop = stop;
                options.progress = [job, wake, &stop](const float progress) {
                    job->progress.store(progress, std::memory_order_relaxed);
                    if (!stop.stop_requested())
                        wake();
                };
                if (geometry::transformSplats(splats[0], world[0], stop) && geometry::transformSplats(splats[1], world[1], stop)) {
                    const auto reference = geometry::sampleRegistrationCloud(splats[0], geometry::DEFAULT_SAMPLE_COUNT, 1, stop);
                    const auto moving = geometry::sampleRegistrationCloud(splats[1], geometry::DEFAULT_SAMPLE_COUNT, 1, stop);
                    splats = {};
                    job->result = geometry::registerModels(moving, reference, options);
                } else {
                    job->result = std::unexpected(geometry::RegistrationError::NoMatch);
                }
            } catch (const std::exception& e) {
                job->result = std::unexpected(geometry::RegistrationError::NoMatch);
                LOG_ERROR("Automatic model alignment failed: {}", e.what());
            } catch (...) {
                job->result = std::unexpected(geometry::RegistrationError::NoMatch);
                LOG_ERROR("Automatic model alignment failed with an unknown error");
            }
            job->done.store(true, std::memory_order_release);
            // Only wakes the viewer up. The modal tick of every frame looks at the flag, so the result also
            // arrives when the queue drops this item or refuses it.
            try {
                if (!stop.stop_requested())
                    wake();
            } catch (const std::exception& e) {
                LOG_WARN("Automatic model alignment could not wake the viewer: {}", e.what());
            } catch (...) {
                LOG_WARN("Automatic model alignment could not wake the viewer");
            }
        };
        try {
            job->thread = std::jthread(std::move(search));
        } catch (const std::exception& e) { // Out of threads or memory.
            LOG_ERROR("Automatic model alignment could not start: {}", e.what());
            setStatus("align.auto_failed", 8.0);
            return;
        }
        auto_job_ = job;
        publish_align_state_generation();
        markOverlayDirty();
    }

    bool ModelAlignmentOperator::collectAutoAlign(const core::Scene& scene) {
        if (!session_ || !auto_job_ || !auto_job_->done.load(std::memory_order_acquire))
            return false;
        const auto job = auto_job_;
        stopAutoAlign();
        if (modelContent(scene) != job->content) {
            setStatus(trainingMayStep() ? "align.auto_training" : "align.auto_changed", 8.0);
            return true;
        }
        if (!job->result || !job->result->reliable) {
            if (job->result)
                LOG_INFO("Automatic alignment rejected: similarity {:.3f}, overlap {:.2f}, next best {:.3f}, observability {:.4f}, sharpened {}",
                         job->result->similarity, job->result->overlap, job->result->runner_up, job->result->observability, job->result->sharpened);
            setStatus("align.auto_failed", 8.0);
            return true;
        }
        const auto& fit = *job->result;
        LOG_INFO("Automatic alignment: scale {:.5g}, overlap {:.2f}, RMS {:.4g}, similarity {:.3f}, next best {:.3f}, observability {:.4f}, sharpened {}",
                 fit.scale, fit.overlap, fit.rms, fit.similarity, fit.runner_up, fit.observability, fit.sharpened);
        showAutoFit({
            .transform = glm::mat4(fit.transform),
            .summary = LOCF("align.auto_fit", fit.scale, static_cast<int>(std::lround(100.0 * fit.overlap)), fit.rms),
            .content = job->content,
        });
        return true;
    }

    bool ModelAlignmentOperator::dropStaleAutoFit(OperatorContext& ctx) {
        if (!auto_fit_ || modelContent(ctx.scene().getScene()) == auto_fit_->content)
            return false;
        dropAutoAlign();
        restorePreview(ctx);
        setStatus(trainingMayStep() ? "align.auto_training" : "align.auto_changed", 8.0);
        return true;
    }

    void ModelAlignmentOperator::showAutoFit(AutoFit fit) {
        auto_fit_ = std::move(fit);
        pending_pick_.reset();
        press_active_ = false;
        setPreview(auto_fit_->transform);
        feedback_ = {.focus = std::nullopt, .summary = auto_fit_->summary};
    }

    void ModelAlignmentOperator::stopAutoAlign() {
        if (!auto_job_)
            return;
        auto_job_->thread.request_stop();
        retired_jobs_.push_back(std::move(auto_job_));
        auto_job_.reset();
        // Joining a finished thread returns at once.
        std::erase_if(retired_jobs_, [](const auto& job) {
            if (!job->done.load(std::memory_order_acquire))
                return false;
            job->thread.join();
            return true;
        });
        publish_align_state_generation();
        markOverlayDirty();
    }

    void ModelAlignmentOperator::dropAutoAlign() {
        stopAutoAlign();
        auto_fit_.reset();
    }

    std::optional<float> ModelAlignmentOperator::autoAlignProgress() const {
        return auto_job_ ? std::optional(auto_job_->progress.load(std::memory_order_relaxed)) : std::nullopt;
    }

    std::optional<glm::mat4> ModelAlignmentOperator::currentFit() const {
        return auto_fit_ ? std::optional(auto_fit_->transform) : computePairPreviewTransform();
    }

    bool ModelAlignmentOperator::poll(const OperatorContext& ctx, const OperatorProperties* props) const {
        const auto& scene = ctx.scene().getScene();
        const auto [reference, mobile] = session_
                                             ? std::array{scene.getNodeByUuid(session_->nodes[0]), scene.getNodeByUuid(session_->nodes[1])}
                                             : selectedPair(ctx, props);
        return reference && mobile && canBegin(scene, *reference, *mobile);
    }
    OperatorResult ModelAlignmentOperator::invoke(OperatorContext& ctx, OperatorProperties& props) {
        if (!session_) {
            auto* gui = services().guiOrNull();
            if (!gui || !gui->getViewer())
                return OperatorResult::CANCELLED;
            const auto& scene = ctx.scene().getScene();
            const auto [reference, mobile] = selectedPair(ctx, &props);
            if (!reference || !mobile || !begin(gui->getViewer()->getViewport(), scene, *reference, *mobile))
                return OperatorResult::CANCELLED;
        }
        edits_.clear();
        feedback_ = {};
        const auto result = PointPickOperator::invoke(ctx, props);
        // The scene graph command starts the session without a viewport press.
        press_active_ = false;
        return result;
    }
    void ModelAlignmentOperator::cancel(OperatorContext& ctx) {
        edits_.clear();
        PointPickOperator::cancel(ctx);
        end();
    }
    const ModelAlignmentOperator::Pair* ModelAlignmentOperator::pairForPoint(const size_t index) const {
        for (const auto& pair : pairs()) {
            if (pair.endpoints[0] == index || pair.endpoints[1] == index)
                return &pair;
        }
        return nullptr;
    }

    bool ModelAlignmentOperator::acceptsPointSample(const PointSample& sample, std::optional<int> index) const {
        if (!index)
            return true;
        const auto* pair = pairForPoint(static_cast<size_t>(*index));
        return pair && pair->endpoints[splitViewPanelIndex(sample.panel)] == static_cast<size_t>(*index);
    }

    size_t ModelAlignmentOperator::completePairCount() const {
        return static_cast<size_t>(std::ranges::count_if(pairs(), &Pair::complete));
    }

    std::optional<glm::mat4> ModelAlignmentOperator::computePairPreviewTransform() const {
        std::vector<glm::dvec3> source, target;
        for (const auto& pair : pairs()) {
            if (!pair.complete())
                continue;
            target.emplace_back(picked_points_[*pair.endpoints[0]]);
            source.emplace_back(picked_points_[*pair.endpoints[1]]);
        }
        if (source.size() < 3)
            return std::nullopt;
        const auto fit = computePairAlignment(source, target, true);
        return fit ? std::optional<glm::mat4>(glm::mat4(*fit)) : std::nullopt;
    }

    void ModelAlignmentOperator::reportPairFitFailure() const {
        setStatus(completePairCount() >= 3 ? "align.pair_degenerate" : "align.pair_incomplete", 3.0);
    }

    void ModelAlignmentOperator::publishPairPreviewFeedback(const glm::mat4& transform) {
        const auto& points = picked_points_;
        double squared_error = 0.0;
        double largest_squared_error = 0.0;
        double squared_coordinate_scale = 0.0;
        size_t largest_error_index = 0;
        size_t largest_error_slot = 0;
        for (const auto& pair : pairs()) {
            if (!pair.complete())
                continue;
            const size_t i = *pair.endpoints[0];
            const glm::dvec3 reference(points[i]);
            const glm::dvec3 mobile(transform * glm::vec4(points[*pair.endpoints[1]], 1.0f));
            const auto delta = reference - mobile;
            const double error = glm::dot(delta, delta);
            squared_error += error;
            squared_coordinate_scale = std::max({squared_coordinate_scale,
                                                 glm::dot(reference, reference), glm::dot(mobile, mobile)});
            if (error > largest_squared_error) {
                largest_squared_error = error;
                largest_error_index = i;
                largest_error_slot = pair.slot;
            }
        }
        const auto pair_count = completePairCount();
        const double mean_squared_error = squared_error / static_cast<double>(pair_count);
        // Suppress ties and residuals at the precision of the viewport coordinates.
        constexpr double float_tolerance = 8.0 * std::numeric_limits<float>::epsilon();
        const bool distinct = pair_count > 3 && largest_squared_error >
                                                    std::max(2.25 * mean_squared_error, float_tolerance * float_tolerance * squared_coordinate_scale);
        const auto scale = glm::length(glm::dvec3(transform[0]));
        const auto rms = std::sqrt(mean_squared_error);
        feedback_ = {
            .focus = distinct ? std::optional{static_cast<int>(largest_error_index)} : std::nullopt,
            .summary = distinct ? LOCF("align.pair_fit_worst", scale, rms, largest_error_slot + 1)
                                : LOCF("align.pair_fit", scale, rms),
        };
    }

    void ModelAlignmentOperator::pointsWillChange() {
        dropAutoAlign();
        edits_.push_back({picked_points_, selected_point_, pick_panel_, pair_edit_});
    }
    void ModelAlignmentOperator::undoPointEdit() {
        if (edits_.empty())
            return;
        auto edit = std::move(edits_.back());
        edits_.pop_back();
        clearAllPoints();
        picked_points_ = std::move(edit.points);
        selected_point_ = edit.selected;
        pick_panel_ = edit.panel;
        pair_edit_ = std::move(edit.pair);
        syncPickedPointsToServices();
    }
    const ModelAlignmentOperator::Pair* ModelAlignmentOperator::targetPair(const SplitViewPanelId panel) const {
        const auto side = splitViewPanelIndex(panel);
        const Pair* first = nullptr;
        for (const auto& pair : pairs()) {
            if (pair.endpoints[side])
                continue;
            if (pair.slot == pair_edit_.target_slot)
                return &pair;
            if (!first || pair.slot < first->slot)
                first = &pair;
        }
        return first;
    }

    size_t ModelAlignmentOperator::nextPointColorSlot(const SplitViewPanelId panel) const {
        if (const auto* pair = targetPair(panel))
            return pair->slot;
        size_t slot = 0;
        for (const auto& pair : pairs()) {
            if (pair.slot != slot)
                break;
            ++slot;
        }
        return slot;
    }

    void ModelAlignmentOperator::pointSelected(const size_t index) {
        if (const auto* pair = pending_pick_ ? nullptr : pairForPoint(index))
            pair_edit_.target_slot = pair->slot;
    }

    void ModelAlignmentOperator::selectPair(const size_t slot) {
        if (!session_ || press_active_ || pending_pick_ || pointEditingBlocked())
            return;
        const auto pair = std::ranges::find(pairs(), slot, &Pair::slot);
        if (pair == pairs().end())
            return;
        const auto index = pair->endpoints[0] ? *pair->endpoints[0] : *pair->endpoints[1];
        selected_point_ = static_cast<int>(index);
        pointSelected(index);
        syncPickedPointsToServices();
    }

    bool ModelAlignmentOperator::cyclePair(const SplitViewPanelId panel, const int direction) {
        const auto* current = targetPair(panel);
        if (!current || press_active_ || pending_pick_ || pointEditingBlocked())
            return false;
        const auto side = splitViewPanelIndex(panel);
        const Pair* next = nullptr;
        const Pair* wrap = nullptr;
        for (const auto& pair : pairs()) {
            if (pair.endpoints[side])
                continue;
            const auto before = [direction](size_t a, size_t b) { return direction > 0 ? a < b : a > b; };
            if (!wrap || before(pair.slot, wrap->slot))
                wrap = &pair;
            if (before(current->slot, pair.slot) && (!next || before(pair.slot, next->slot)))
                next = &pair;
        }
        const auto* destination = next ? next : wrap;
        if (destination == current)
            return false;
        selectPair(destination->slot);
        return true;
    }

    void ModelAlignmentOperator::appendPickedPoint(const PointSample& sample) {
        const auto slot = nextPointColorSlot(sample.panel);
        auto& all = pair_edit_.pairs;
        auto pair = std::ranges::lower_bound(all, slot, {}, &Pair::slot);
        if (pair == all.end() || pair->slot != slot)
            pair = all.insert(pair, Pair{slot, {}});
        pair->endpoints[splitViewPanelIndex(sample.panel)] = picked_points_.size();
        if (pair->complete())
            pair_edit_.target_slot.reset();
        PointPickOperator::appendPickedPoint(sample);
    }

    void ModelAlignmentOperator::erasePickedPoint(const size_t index, const bool selected) {
        auto& all = pair_edit_.pairs;
        const auto* pair = pairForPoint(index);
        if (!pair)
            return;
        auto removed = pair->endpoints;
        if (!selected)
            removed[removed[0] == index ? 1 : 0].reset();
        if (removed[0] && removed[1] && *removed[0] < *removed[1])
            std::swap(removed[0], removed[1]);
        for (const auto point : removed) {
            if (!point)
                continue;
            picked_points_.erase(picked_points_.begin() + *point);
            for (auto& entry : all) {
                for (auto& endpoint : entry.endpoints) {
                    if (endpoint == point)
                        endpoint.reset();
                    else if (endpoint && *endpoint > *point)
                        --*endpoint;
                }
            }
        }
        std::erase_if(all, [](const Pair& entry) { return !entry.endpoints[0] && !entry.endpoints[1]; });
        pair_edit_.target_slot.reset();
    }
    std::optional<OperatorResult> ModelAlignmentOperator::prepareModal(OperatorContext& ctx) {
        auto* renderer = services().renderingOrNull();
        if (!session_ || !renderer || renderer->getSplitViewMode() != SplitViewMode::IndependentDual)
            return OperatorResult::CANCELLED;
        const auto& scene = ctx.scene().getScene();
        const auto* reference = scene.getNodeByUuid(session_->nodes[0]);
        const auto* mobile = scene.getNodeByUuid(session_->nodes[1]);
        if (!reference || !mobile || !canBegin(scene, *reference, *mobile))
            return OperatorResult::CANCELLED;
        const std::array world{scene_coords::nodeVisualizerWorldTransform(scene, reference->id),
                               scene_coords::nodeVisualizerWorldTransform(scene, mobile->id)};
        if (world != session_->world) {
            const bool had_points = !picked_points_.empty();
            restorePreview(ctx);
            edits_.clear();
            clearAllPoints();
            (void)point_state_.takeUiAction();
            session_->world = world;
            if (had_points)
                setStatus("align.pair_moved", 3.0);
            return OperatorResult::RUNNING_MODAL;
        }
        // Only on the tick, so that no input is lost. An action that was requested before the result showed up
        // was not meant for it.
        const auto* const event = ctx.event();
        if ((!event || event->type == ModalEvent::Type::NONE) && collectAutoAlign(scene)) {
            (void)point_state_.takeUiAction();
            return OperatorResult::RUNNING_MODAL;
        }
        return std::nullopt;
    }
    bool ModelAlignmentOperator::pointEditingBlocked() const { return session_ && session_->preview.has_value(); }
    void ModelAlignmentOperator::beforePointEdit(OperatorContext& ctx) { restorePreview(ctx); }
    bool ModelAlignmentOperator::applyPickedPoints(OperatorContext& ctx, float) { return applyAlignment(ctx); }
    void ModelAlignmentOperator::restorePreview(OperatorContext&) {
        setPreview(std::nullopt);
        feedback_ = {};
    }
    bool ModelAlignmentOperator::updatePreview(OperatorContext& ctx) {
        if (dropStaleAutoFit(ctx))
            return false;
        const auto transform = currentFit();
        if (!transform || !session_) {
            reportPairFitFailure();
            return false;
        }
        setPreview(transform);
        if (auto_fit_)
            feedback_ = {.focus = std::nullopt, .summary = auto_fit_->summary};
        else
            publishPairPreviewFeedback(*transform);
        return true;
    }
    void ModelAlignmentOperator::handleToolUiAction(OperatorContext& ctx, const PointPickState::UiAction action) {
        if (action == PointPickState::UiAction::TogglePreview) {
            if (pointEditingBlocked()) {
                restorePreview(ctx);
            } else {
                stopAutoAlign();
                (void)updatePreview(ctx);
            }
        } else if (action == PointPickState::UiAction::AutoAlign) {
            if (auto_job_)
                stopAutoAlign();
            else
                startAutoAlign(ctx.scene());
        } else if (action == PointPickState::UiAction::RefreshPreview && pointEditingBlocked()) {
            (void)updatePreview(ctx);
        }
    }

    OperatorResult ModelAlignmentOperator::handleToolAction(OperatorContext& ctx, const input::Action action) {
        if (action == input::Action::ALIGN_PREVIOUS_PAIR || action == input::Action::ALIGN_NEXT_PAIR) {
            if (pointEditingBlocked() || !session_)
                return OperatorResult::PASS_THROUGH;
            const auto* event = ctx.event();
            const auto* input = event ? event->as<ActionEvent>() : nullptr;
            const auto* renderer = services().renderingOrNull();
            const auto* gui = services().guiOrNull();
            if (!input || !renderer || !gui)
                return OperatorResult::PASS_THROUGH;
            const auto position = glm::vec2(input->position);
            const auto panel = renderer->resolveViewerPanel(*session_->primary_viewport, gui->getViewportPos(),
                                                            gui->getViewportSize(), position);
            if (!panel || !panel->valid() || position.x < panel->x || position.y < panel->y ||
                position.x >= panel->x + panel->width || position.y >= panel->y + panel->height)
                return OperatorResult::PASS_THROUGH;
            return cyclePair(panel->panel, action == input::Action::ALIGN_NEXT_PAIR ? 1 : -1)
                       ? OperatorResult::RUNNING_MODAL
                       : OperatorResult::PASS_THROUGH;
        }
        if (blocksSceneAction(action))
            return OperatorResult::RUNNING_MODAL;
        if (action == input::Action::REDO)
            return OperatorResult::RUNNING_MODAL;
        if (action == input::Action::UNDO) {
            if (pointEditingBlocked())
                restorePreview(ctx);
            else
                undoPointEdit();
            return OperatorResult::RUNNING_MODAL;
        }
        if (action != input::Action::APPLY_ALIGNMENT)
            return OperatorResult::PASS_THROUGH;
        if (applyPickedPoints(ctx, 0.0f)) {
            clearAllPoints();
            return OperatorResult::FINISHED;
        }
        return OperatorResult::RUNNING_MODAL;
    }

    bool ModelAlignmentOperator::applyAlignment(OperatorContext& ctx) {
        // Until the search ends, the only fit at hand is the rough one of the pairs.
        if (!session_ || auto_job_ || dropStaleAutoFit(ctx))
            return false;
        auto& scene = ctx.scene().getScene();
        const auto* mobile = scene.getNodeByUuid(session_->nodes[1]);
        const auto fit = currentFit();
        if (!fit) {
            reportPairFitFailure();
            return false;
        }
        if (!mobile || scene.isNodeEffectivelyLocked(mobile->id)) {
            setStatus("align.status_no_target");
            return false;
        }
        const auto local = scene_coords::nodeLocalTransformFromVisualizerWorld(scene, mobile->id, *fit * session_->world[1]);
        if (!local) {
            setStatus("align.status_no_target");
            return false;
        }
        auto entry = std::make_unique<SceneSnapshot>(ctx.scene(), "transform.align");
        if (!entry->captureTransformsBefore({mobile->name}, {mobile->transform()}))
            return false;
        if (!ctx.scene().setNodeTransform(mobile->name, *local))
            return false;
        entry->captureAfter();
        pushSceneSnapshotIfChanged(std::move(entry));
        end();
        return true;
    }
    bool ModelAlignmentOperator::canBegin(
        const core::Scene& scene, const core::SceneNode& reference, const core::SceneNode& mobile) {
        if (reference.type != core::NodeType::SPLAT ||
            mobile.type != core::NodeType::SPLAT || !reference.model || !mobile.model ||
            reference.model->size() == 0 || mobile.model->size() == 0 ||
            !scene.isNodeEffectivelyVisible(reference.id) || !scene.isNodeEffectivelyVisible(mobile.id) ||
            scene.isNodeEffectivelyLocked(mobile.id))
            return false;
        for (auto* parent = &reference; parent; parent = scene.getNodeById(parent->parent_id)) {
            if (parent->id == mobile.id)
                return false;
        }

        return true;
    }

    bool ModelAlignmentOperator::begin(Viewport& primary, const core::Scene& scene,
                                       const core::SceneNode& reference, const core::SceneNode& mobile) {
        auto* renderer = services().renderingOrNull();
        if (session_ || active_ || !renderer || !canBegin(scene, reference, mobile))
            return false;
        const auto settings = renderer->getSettings();
        session_ = std::make_shared<Session>(Session{
            .nodes = {reference.uuid, mobile.uuid},
            .world = {scene_coords::nodeVisualizerWorldTransform(scene, reference.id), scene_coords::nodeVisualizerWorldTransform(scene, mobile.id)},
            .previous_mode = settings.split_view_mode,
            .previous_position = settings.split_position,
            .previous_offset = settings.split_view_offset,
            .previous_left_node_id = settings.split_view_left_node_id,
            .previous_right_node_id = settings.split_view_right_node_id,
            .previous_focus = renderer->getFocusedSplitPanel(),
            .primary_viewport = &primary,
            .previous_primary = primary,
            .previous_secondary = renderer->projectSecondaryViewport(),
            .previous_ortho_scale = settings.ortho_scale,
        });
        active_ = this;
        publishSavedView();
        renderer->restoreSplitViewMode(SplitViewMode::IndependentDual, primary,
                                       splitViewUsesIndependentPanels(settings.split_view_mode) ? std::nullopt : std::optional{0.5f});
        auto& secondary = renderer->projectSecondaryViewport();
        primary.ortho_scale_override = primary.effectiveOrthoScale(settings.ortho_scale);
        secondary.ortho_scale_override = secondary.effectiveOrthoScale(settings.ortho_scale);
        renderer->setFocusedSplitPanel(SplitViewPanelId::Left);
        publishView();
        return true;
    }
    namespace {
        void restoreAlignmentCamera(Viewport& target, const Viewport& saved) {
            target.camera = saved.camera;
            target.ortho_scale_override = saved.ortho_scale_override;
        }
    } // namespace
    void ModelAlignmentOperator::end() {
        if (!session_)
            return;
        dropAutoAlign();
        const auto saved = session_;
        session_.reset();
        active_ = nullptr;
        if (auto* renderer = services().renderingOrNull()) {
            renderer->setIndependentPanelOverrides(std::nullopt);
            // Restored before the split view, which seeds panel zoom from the global scale.
            if (renderer->getCameraProjectionSettings().ortho_scale != saved->previous_ortho_scale)
                renderer->setOrthographicScale(saved->previous_ortho_scale);
            auto& primary = *saved->primary_viewport;
            auto restored_mode = saved->previous_mode;
            auto restored_left = saved->previous_left_node_id;
            auto restored_right = saved->previous_right_node_id;
            if (auto* scene_mgr = services().sceneOrNull()) {
                const auto& scene = scene_mgr->getScene();
                auto validate_pin = [&](std::optional<int32_t>& id) {
                    if (!id)
                        return;
                    const auto* const node = scene.getNodeById(*id);
                    if (!node || !isNodeComparable(scene, *node))
                        id.reset();
                };
                validate_pin(restored_left);
                validate_pin(restored_right);
                if (restored_left && restored_right && *restored_left == *restored_right)
                    restored_right.reset();
                if (splitViewUsesNodeComparison(restored_mode) &&
                    !resolveNodeComparisonPair(scene, saved->previous_offset, restored_left, restored_right)) {
                    restored_mode = SplitViewMode::Disabled;
                }
            }
            renderer->restoreSplitViewMode(restored_mode, primary, saved->previous_position, saved->previous_offset,
                                           restored_left, restored_right);
            restoreAlignmentCamera(primary, saved->previous_primary);
            restoreAlignmentCamera(renderer->projectSecondaryViewport(), saved->previous_secondary);
            renderer->setFocusedSplitPanel(saved->previous_focus);
        }
        {
            const std::lock_guard lock(published_session_mutex_);
            published_session_.reset();
        }
        publish_align_state_generation();
    }
    void ModelAlignmentOperator::publishView() {
        auto* renderer = services().renderingOrNull();
        if (!renderer || !session_)
            return;
        RenderingManager::IndependentSplitOverrides overrides{
            .exact_surface_picking = !session_->preview,
            .wipe = session_->display_mode == ModelAlignmentDisplayMode::Wipe,
        };
        for (size_t i = 0; i < overrides.panels.size(); ++i) {
            auto& panel = overrides.panels[i];
            if (const auto composite = session_->compositePanel(); composite && splitViewPanelIndex(*composite) == i)
                panel.visible_nodes = {session_->nodes[0], session_->nodes[1]};
            else
                panel.visible_nodes = {session_->nodes[i]};
            if (session_->preview)
                panel.transforms.emplace_back(session_->nodes[1], *session_->preview);
        }
        renderer->setIndependentPanelOverrides(std::move(overrides));
        publish_align_state_generation();
    }
    void ModelAlignmentOperator::setPreview(std::optional<glm::mat4> transform) {
        auto* renderer = services().renderingOrNull();
        if (!renderer || !session_)
            return;
        auto& primary = *session_->primary_viewport;

        auto& view = *session_;
        auto& right = renderer->projectSecondaryViewport();
        if (transform && !view.preview) {
            view.free_views = std::array{primary, right};
            const float scale = glm::length(glm::vec3((*transform)[0]));
            const glm::mat3 rotation = glm::mat3(*transform) / scale;
            right.camera.t = glm::vec3(*transform * glm::vec4(right.camera.t, 1.0f));
            right.camera.pivot = glm::vec3(*transform * glm::vec4(right.camera.pivot, 1.0f));
            right.camera.R = rotation * right.camera.R;
            if (right.ortho_scale_override)
                *right.ortho_scale_override /= scale;
            view.display_mode = ModelAlignmentDisplayMode::OverlayRight;
        } else if (!transform && view.preview) {
            if (view.free_views) {
                restoreAlignmentCamera(primary, (*view.free_views)[0]);
                restoreAlignmentCamera(right, (*view.free_views)[1]);
            }
            view.free_views.reset();
            view.display_mode = ModelAlignmentDisplayMode::Separate;
            view.linked = false;
        }
        view.preview = std::move(transform);
        publishView();
    }

    bool ModelAlignmentOperator::canSwapRoles(const core::Scene& scene) const {
        auto* renderer = services().renderingOrNull();
        if (!renderer || !session_)
            return false;
        if (session_->preview || !picked_points_.empty())
            return false;
        const auto& nodes = session_->nodes;
        const auto* reference = scene.getNodeByUuid(nodes[0]);
        const auto* mobile = scene.getNodeByUuid(nodes[1]);
        return reference && mobile && canBegin(scene, *mobile, *reference);
    }

    ModelAlignmentState ModelAlignmentOperator::state() const {
        ModelAlignmentState result;
        if (!session_)
            return result;
        result.active = true;
        result.has_pairs = !pairs().empty();
        result.preview = session_->preview.has_value();
        result.can_apply = !auto_job_ && (auto_fit_ || completePairCount() >= 3);
        result.auto_running = auto_job_ != nullptr;
        result.linked = session_->linked && session_->display_mode != ModelAlignmentDisplayMode::Wipe;
        result.display_mode = session_->display_mode;
        const auto* manager = services().sceneOrNull();
        result.can_swap_roles = manager && canSwapRoles(manager->getScene());
        result.can_delete_pair = !session_->preview && point_state_.getSelectedPoint().has_value();
        result.can_undo = session_->preview.has_value() || canUndoPointEdit();
        return result;
    }
    void ModelAlignmentOperator::swapRoles(const core::Scene& scene) {
        auto* renderer = services().renderingOrNull();
        if (!renderer || !session_)
            return;
        auto& primary = *session_->primary_viewport;

        if (!canSwapRoles(scene))
            return;
        dropAutoAlign();
        std::swap(session_->nodes[0], session_->nodes[1]);
        std::swap(session_->world[0], session_->world[1]);
        auto& right = renderer->projectSecondaryViewport();
        std::swap(primary.camera, right.camera);
        std::swap(primary.ortho_scale_override, right.ortho_scale_override);
        publishView();
    }

    void ModelAlignmentOperator::setDisplayMode(const ModelAlignmentDisplayMode mode) {
        if (!session_ || !session_->preview || session_->display_mode == mode)
            return;
        const bool leaving_wipe = session_->display_mode == ModelAlignmentDisplayMode::Wipe;
        session_->display_mode = mode;
        if (leaving_wipe && session_->linked)
            syncCamera(*session_->primary_viewport);
        publishView();
    }

    void ModelAlignmentOperator::toggleCameraLink() {
        auto* renderer = services().renderingOrNull();
        if (!renderer || !session_)
            return;
        auto& primary = *session_->primary_viewport;

        if (!session_->preview || session_->display_mode == ModelAlignmentDisplayMode::Wipe)
            return;
        auto& view = *session_;
        auto& right = renderer->projectSecondaryViewport();
        view.linked = !view.linked;
        if (view.linked)
            syncCamera(renderer->getFocusedSplitPanel() == SplitViewPanelId::Right ? right : primary);
        publishView();
    }

    void ModelAlignmentOperator::syncCamera(const Viewport& source) {
        auto* renderer = services().renderingOrNull();
        if (!renderer || !session_)
            return;
        auto& primary = *session_->primary_viewport;

        if (!session_->linked || session_->display_mode == ModelAlignmentDisplayMode::Wipe)
            return;
        auto& right = renderer->projectSecondaryViewport();
        auto& target = &source == &right ? primary : right;
        target.camera.t = source.camera.t;
        target.camera.pivot = source.camera.pivot;
        target.camera.R = source.camera.R;
        target.ortho_scale_override = source.ortho_scale_override;
    }

    bool ModelAlignmentOperator::frameBounds(Viewport& viewport, const glm::vec3& bounds_min,
                                             const glm::vec3& bounds_max) {
        auto* renderer = services().renderingOrNull();
        if (!renderer || !session_ || glm::any(glm::greaterThan(bounds_min, bounds_max)))
            return false;
        if (!renderer->getCameraProjectionSettings().orthographic) {
            viewport.camera.focusOnBounds(bounds_min, bounds_max);
            return true;
        }

        // The stored zoom counts on-screen pixels of the panel that shows this viewport,
        // whatever the size of its render target.
        glm::ivec2 panel_size = viewport.windowSize;
        if (const auto* gui = services().guiOrNull(); gui && gui->getViewer()) {
            const bool secondary = &viewport == &renderer->projectSecondaryViewport();
            const auto panel = secondary ? SplitViewPanelId::Right : SplitViewPanelId::Left;
            const auto info = std::as_const(*renderer).resolveViewerPanel(
                *session_->primary_viewport, gui->getViewportPos(), gui->getViewportSize(), std::nullopt, panel);
            if (info && info->valid())
                panel_size = {static_cast<int>(std::lround(info->width)), static_cast<int>(std::lround(info->height))};
        }
        // A panel override is not bound by the interactive zoom minimum, so a large model still fits.
        if (const auto scale = viewport.camera.focusOnBoundsOrthographic(bounds_min, bounds_max, panel_size))
            viewport.ortho_scale_override = std::min(*scale, lfs::rendering::MAX_ORTHO_SCALE);
        else
            viewport.camera.focusOnBounds(bounds_min, bounds_max);
        return true;
    }

    std::optional<glm::dmat4> computePairAlignment(
        std::span<const glm::dvec3> source, std::span<const glm::dvec3> reference, bool adjust_scale) {
        if (source.size() < 3 || source.size() != reference.size())
            return std::nullopt;

        glm::dvec3 source_center(0.0), reference_center(0.0);
        for (size_t i = 0; i < source.size(); ++i) {
            source_center += source[i];
            reference_center += reference[i];
        }
        source_center /= static_cast<double>(source.size());
        reference_center /= static_cast<double>(reference.size());

        const auto has_plane = [](std::span<const glm::dvec3> points, glm::dvec3 center) {
            // A triangle whose height is tiny relative to its extent has an
            // unstable orientation for landmarks picked from rendered depth.
            constexpr double min_relative_height = 1e-3;
            glm::dvec3 axis(0.0);
            double radius_squared = 0.0;
            for (const auto point : points) {
                const auto offset = point - center;
                const double squared = glm::dot(offset, offset);
                if (!std::isfinite(squared))
                    return false;
                if (squared > radius_squared) {
                    axis = offset;
                    radius_squared = squared;
                }
            }
            if (radius_squared <= 0.0)
                return false;
            for (const auto point : points) {
                const auto cross = glm::cross(axis, point - center);
                if (glm::length(cross) / radius_squared > min_relative_height)
                    return true;
            }
            return false;
        };
        if (!has_plane(source, source_center) || !has_plane(reference, reference_center))
            return std::nullopt;

        glm::dmat3 covariance(0.0);
        double variance = 0.0;
        for (size_t i = 0; i < source.size(); ++i) {
            const auto from = source[i] - source_center;
            const auto to = reference[i] - reference_center;
            covariance += glm::outerProduct(from, to);
            variance += glm::dot(from, from);
        }
        double magnitude = 0.0;
        for (int i = 0; i < 3; ++i)
            magnitude = std::max(magnitude, glm::length(covariance[i]));
        if (!(magnitude > 0.0) || !std::isfinite(magnitude) || !std::isfinite(variance))
            return std::nullopt;
        covariance /= magnitude;

        // Horn's quaternion matrix for the source-to-reference rotation.
        const double xx = covariance[0][0], xy = covariance[1][0], xz = covariance[2][0];
        const double yx = covariance[0][1], yy = covariance[1][1], yz = covariance[2][1];
        const double zx = covariance[0][2], zy = covariance[1][2], zz = covariance[2][2];
        glm::dmat4 symmetric(
            xx + yy + zz, yz - zy, zx - xz, xy - yx,
            yz - zy, xx - yy - zz, xy + yx, zx + xz,
            zx - xz, xy + yx, -xx + yy - zz, yz + zy,
            xy - yx, zx + xz, yz + zy, -xx - yy + zz);
        glm::dmat4 eigenvectors(1.0);
        for (int sweep = 0; sweep < 12; ++sweep) {
            for (int p = 0; p < 4; ++p) {
                for (int q = p + 1; q < 4; ++q) {
                    if (std::abs(symmetric[q][p]) <= 1e-14)
                        continue;
                    const double angle = 0.5 * std::atan2(
                                                   2.0 * symmetric[q][p], symmetric[p][p] - symmetric[q][q]);
                    glm::dmat4 jacobi(1.0);
                    jacobi[p][p] = jacobi[q][q] = std::cos(angle);
                    jacobi[p][q] = std::sin(angle);
                    jacobi[q][p] = -jacobi[p][q];
                    symmetric = glm::transpose(jacobi) * symmetric * jacobi;
                    eigenvectors *= jacobi;
                }
            }
        }
        int best = 0;
        for (int i = 1; i < 4; ++i) {
            if (symmetric[i][i] > symmetric[best][best])
                best = i;
        }
        for (int i = 0; i < 4; ++i) {
            if (i != best && symmetric[best][best] - symmetric[i][i] <= 1e-10)
                return std::nullopt;
        }
        const auto q = eigenvectors[best];
        const auto rotation = glm::mat3_cast(glm::dquat(q[0], q[1], q[2], q[3]));
        const double scale = adjust_scale ? symmetric[best][best] * magnitude / variance : 1.0;
        if (!(scale > 0.0) || !std::isfinite(scale))
            return std::nullopt;
        const glm::dmat3 linear = scale * rotation;
        const auto translation = reference_center - linear * source_center;
        if (!std::isfinite(glm::length(translation)))
            return std::nullopt;
        glm::dmat4 result(linear);
        result[3] = glm::dvec4(translation, 1.0);
        return result;
    }
} // namespace lfs::vis::op
