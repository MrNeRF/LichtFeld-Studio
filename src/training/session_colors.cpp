/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "session_colors.hpp"
#include "control/command_api.hpp"
#include "core/assert.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/provenance.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "io/exporter.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "strategies/istrategy.hpp"
#include "strategies/strategy_utils.hpp"
#include "trainer.hpp"
#include "training_setup.hpp"

#include <array>
#include <cmath>
#include <cuda_runtime.h>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stop_token>
#include <system_error>
#include <utility>

namespace lfs::training {
    namespace {
        constexpr double kMiB = 1024.0 * 1024.0;
        // An upper bound on one PLY's header: its lines, provenance and format comments.
        constexpr uint64_t kPlyHeaderBytes = uint64_t{64} << 10;

        // One-sided 97.5 % quantiles of Student's t by degrees of freedom.
        constexpr std::array<std::pair<int, double>, 33> kStudentT975{{
            {1, 12.706},
            {2, 4.303},
            {3, 3.182},
            {4, 2.776},
            {5, 2.571},
            {6, 2.447},
            {7, 2.365},
            {8, 2.306},
            {9, 2.262},
            {10, 2.228},
            {11, 2.201},
            {12, 2.179},
            {13, 2.160},
            {14, 2.145},
            {15, 2.131},
            {16, 2.120},
            {17, 2.110},
            {18, 2.101},
            {19, 2.093},
            {20, 2.086},
            {21, 2.080},
            {22, 2.074},
            {23, 2.069},
            {24, 2.064},
            {25, 2.060},
            {26, 2.056},
            {27, 2.052},
            {28, 2.048},
            {29, 2.045},
            {30, 2.042},
            {40, 2.021},
            {60, 2.000},
            {120, 1.980},
        }};

        // Between and past the tabulated degrees, the entry at the next smaller one, which is never below the quantile.
        [[nodiscard]] double student_t_975(const int degrees) {
            LFS_ASSERT_MSG(degrees >= 1, "a t bound takes one degree of freedom");
            double t = kStudentT975.front().second;
            for (const auto& [tabulated, quantile] : kStudentT975)
                if (tabulated <= degrees)
                    t = quantile;
            return t;
        }

        lfs::Error session_error(const lfs::ErrorCode code, std::string message, const lfs::core::SourceSite site) {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::Training,
                .user_message = message,
                .detail = std::move(message),
                .detection = site,
            });
        }

        [[nodiscard]] uint64_t device_bytes_in_use() {
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || total_bytes < free_bytes) {
                (void)cudaGetLastError();
                return 0;
            }
            return total_bytes - free_bytes;
        }

        [[nodiscard]] uint64_t host_bytes(const lfs::core::SplatData& model) {
            uint64_t bytes = 0;
            for (const auto* tensor : {&model.means(), &model.sh0(), &model.shN(), &model.shN_value_bounds(),
                                       &model.scaling_raw(), &model.rotation_raw(), &model.opacity_raw(),
                                       &model.deleted()})
                if (tensor->is_valid())
                    bytes += tensor->bytes();
            return bytes;
        }

        // The day in training, for the application's pause, resume and stop while the days run.
        class DayControl {
        public:
            void apply(const CommandCenter::SessionControl control) {
                if (control == CommandCenter::SessionControl::Stop) {
                    stop_.request_stop();
                    return;
                }
                std::lock_guard lock(mutex_);
                paused_ = control == CommandCenter::SessionControl::Pause;
                if (trainer_)
                    paused_ ? trainer_->request_pause() : trainer_->request_resume();
            }

            void attach(Trainer* const trainer) {
                std::lock_guard lock(mutex_);
                trainer_ = trainer;
                if (trainer_ && paused_)
                    trainer_->request_pause();
            }

            [[nodiscard]] std::stop_source& stop() { return stop_; }

        private:
            std::mutex mutex_;
            Trainer* trainer_ = nullptr;
            bool paused_ = false;
            std::stop_source stop_;
        };

        class AttachedDay {
        public:
            AttachedDay(DayControl& control, Trainer& trainer) : control_(control) { control_.attach(&trainer); }
            ~AttachedDay() { control_.attach(nullptr); }
            AttachedDay(const AttachedDay&) = delete;
            AttachedDay& operator=(const AttachedDay&) = delete;

        private:
            DayControl& control_;
        };

        // True when the day beat the main model and its file was written.
        [[nodiscard]] lfs::Result<bool> refit_one_day(const SessionColors& session_colors, const SessionRefit& refit,
                                                      const std::filesystem::path& file, DayControl& control) {
            const auto stop = control.stop().get_token();
            const lfs::event::DetachedScope detached;
            const auto& final_model = session_colors.final_model;
            const auto child = session_child_parameters(session_colors.params, refit, final_model.size());
            lfs::core::Scene scene;
            if (auto loaded = loadTrainingDataIntoScene(child, scene); !loaded)
                return session_error(lfs::ErrorCode::FailedPrecondition, loaded.error(),
                                     LFS_SOURCE_SITE_CURRENT());
            const auto model_id = scene.addSplat("Model", std::make_unique<lfs::core::SplatData>(
                                                              final_model.to(lfs::core::Device::CUDA)));
            if (model_id == lfs::core::NULL_NODE)
                return session_error(lfs::ErrorCode::Internal,
                                     "Failed to add the final splat to a session's scene",
                                     LFS_SOURCE_SITE_CURRENT());
            scene.setTrainingModelNode(model_id);
            if (auto initialized = initializeTrainingModel(child, scene); !initialized)
                return session_error(lfs::ErrorCode::FailedPrecondition, initialized.error(),
                                     LFS_SOURCE_SITE_CURRENT());

            restart_tensor_pool_high_marks();
            Trainer trainer(scene);
            if (auto initialized = trainer.initialize(child); !initialized)
                return session_error(lfs::ErrorCode::FailedPrecondition, initialized.error(),
                                     LFS_SOURCE_SITE_CURRENT());
            const AttachedDay attached(control, trainer);
            auto trained = trainer.train(stop);
            if (trained && stop.stop_requested())
                trained = lfs::Status::failure(session_error(lfs::ErrorCode::Cancelled,
                                                             "Session colors stopped before the day was trained",
                                                             LFS_SOURCE_SITE_CURRENT()));
            bool ships = false;
            if (trained) {
                const auto& model = trainer.get_strategy().get_model();
                LFS_ASSERT_MSG(model.size() == final_model.size(), "a session refit keeps every row");
                LOG_INFO("Session colors {}: training peaked at {:.0f} MiB of tensor memory; the device has {:.0f} MiB in use by all processes",
                         format_capture_day(refit.day),
                         static_cast<double>(tensor_pool_used_high_bytes()) / kMiB,
                         static_cast<double>(device_bytes_in_use()) / kMiB);
                const auto& evaluation = trainer.latest_evaluation();
                const auto gate = evaluation ? gate_session(evaluation->views, session_colors.main_view_psnr)
                                             : SessionGate{};
                LOG_INFO("Session colors {}: {:+.2f} dB over the main model on {} held-out views, 97.5 % lower "
                         "bound {:+.2f} dB{}",
                         format_capture_day(refit.day), gate.mean_gain, gate.views, gate.lower_bound,
                         gate.ships() ? "" : "; the day stays on the main model and writes no file");
                ships = gate.ships();
            }
            if (ships) {
                const auto& model = trainer.get_strategy().get_model();
                auto stamp = child.include_provenance ? lfs::core::make_provenance_stamp()
                                                      : lfs::core::make_minimal_provenance_stamp();
                if (child.include_provenance) {
                    stamp.iteration = trainer.get_current_iteration();
                    stamp.strategy = child.optimization.strategy;
                }
                if (auto saved = lfs::io::save_ply(model, {.output_path = file, .provenance = stamp}); !saved) {
                    std::error_code ec;
                    lfs::core::native_fs::remove(file, ec);
                    trained = lfs::Status::failure(session_error(
                        lfs::ErrorCode::DataLoss,
                        std::format("Writing '{}' failed: {}", lfs::core::path_to_utf8(file), saved.error().message),
                        LFS_SOURCE_SITE_CURRENT()));
                }
            }
            trainer.shutdown();
            if (!trained)
                return trained.error();
            return ships;
        }
    } // namespace

    SessionGate gate_session(const std::span<const ViewMetrics> day_views,
                             const std::unordered_map<std::string, float>& main_view_psnr) {
        std::vector<double> gains;
        for (const auto& view : day_views) {
            const auto main = main_view_psnr.find(view.image_name);
            if (view.psnr && std::isfinite(*view.psnr) && main != main_view_psnr.end() && std::isfinite(main->second))
                gains.push_back(double{*view.psnr} - main->second);
        }
        SessionGate gate{.views = static_cast<int>(gains.size())};
        if (gains.empty())
            return gate;
        const double n = static_cast<double>(gains.size());
        gate.mean_gain = std::accumulate(gains.begin(), gains.end(), 0.0) / n;
        if (gains.size() < 2)
            return gate;
        double squares = 0.0;
        for (const double gain : gains)
            squares += (gain - gate.mean_gain) * (gain - gate.mean_gain);
        const double standard_error = std::sqrt(squares / (n - 1.0) / n);
        gate.lower_bound = gate.mean_gain - student_t_975(static_cast<int>(gains.size()) - 1) * standard_error;
        return gate;
    }

    lfs::Result<std::optional<SessionColors>> prepare_session_colors(
        const Trainer& trainer, const lfs::core::param::TrainingParameters& export_params) {
        auto params = trainer.getParams();
        if (!params.optimization.session_colors)
            return std::optional<SessionColors>{};
        const auto sessions = trainer.capture_sessions();
        auto refits = plan_session_refits(sessions, kSessionRefitVisitsPerImage);
        if (refits.empty()) {
            LOG_INFO("Session colors: {}, nothing to refit",
                     sessions.size() < 2
                         ? "the photos span fewer than two capture days"
                         : "no capture day has two held-out photos to show its colors beat the main model");
            return std::optional<SessionColors>{};
        }
        const auto& evaluation = trainer.latest_evaluation();
        if (!evaluation || evaluation->iteration != static_cast<int>(params.optimization.iterations)) {
            LOG_WARN("Session colors skipped: the run has no evaluation at its last step to test the days against");
            return std::optional<SessionColors>{};
        }
        if (params.optimization.pose_opt) {
            LOG_WARN("Session colors skipped: the run refined camera poses, and a day's refit would load the photos' "
                     "own poses");
            return std::optional<SessionColors>{};
        }
        LOG_INFO("Main run: training peaked at {:.0f} MiB of tensor memory; with its trainer the device has {:.0f} MiB in use by all processes",
                 static_cast<double>(tensor_pool_used_high_bytes()) / kMiB,
                 static_cast<double>(device_bytes_in_use()) / kMiB);
        SessionColors session_colors{
            .params = std::move(params),
            .folder = export_params.dataset.output_path / "sessions",
            .refits = std::move(refits),
        };
        for (const auto& view : evaluation->views)
            if (view.psnr)
                session_colors.main_view_psnr.emplace(view.image_name, *view.psnr);
        if (auto copied = with_final_export_model(trainer, export_params, [&](const lfs::core::SplatData& model) {
                session_colors.final_model = model.to(lfs::core::Device::CPU);
                return lfs::Status{};
            });
            !copied)
            return copied.error();
        const auto steps = std::accumulate(session_colors.refits.begin(), session_colors.refits.end(), int64_t{0},
                                           [](const int64_t sum, const SessionRefit& refit) { return sum + refit.steps; });
        const auto run = static_cast<int64_t>(session_colors.params.optimization.iterations);
        LOG_INFO("Session colors: {} capture days, {} steps in all at {} per training photo ({:.2f} of the run's {}); "
                 "the final splat's {} rows are kept on the host in {:.0f} MiB",
                 session_colors.refits.size(), steps, kSessionRefitVisitsPerImage,
                 run > 0 ? static_cast<double>(steps) / run : 0.0, run, session_colors.final_model.size(),
                 static_cast<double>(host_bytes(session_colors.final_model)) / kMiB);
        return std::optional<SessionColors>{std::move(session_colors)};
    }

    lfs::core::param::TrainingParameters session_child_parameters(const lfs::core::param::TrainingParameters& main,
                                                                  const SessionRefit& refit, const int64_t rows) {
        LFS_ASSERT_MSG(refit.steps > 0, "a session refit trains");
        LFS_ASSERT_MSG(refit.held_out_images >= kSessionGateViews, "a session refit is scored on its held-out photos");
        LFS_ASSERT_MSG(rows > 0 && rows <= std::numeric_limits<int>::max(), "a session refit has rows to train");
        lfs::core::param::TrainingParameters child;
        child.dataset = main.dataset;
        child.dataset.capture_day = refit.day;
        child.dataset.output_path.clear();
        child.dataset.timelapse_images.clear();
        child.import_cameras_path = main.import_cameras_path;
        child.disabled_camera_uids = main.disabled_camera_uids;
        child.no_download = main.no_download;
        child.include_provenance = main.include_provenance;

        auto& opt = child.optimization;
        opt = main.optimization.scaled_to_iterations(static_cast<size_t>(refit.steps));
        opt.iterations = static_cast<size_t>(refit.steps);
        opt.colors_only = true;
        opt.session_colors = false;
        opt.shs_lr = kSessionRefitShRate;
        opt.late_lr_anneal = kSessionRefitLateAnneal;
        opt.pose_opt = false;
        // Evaluation draws the held-out split, which keeps the day's held-out photos out of its training, and scores
        // the day against the main model.
        opt.enable_eval = true;
        opt.enable_save_eval_images = false;
        opt.eval_flip = false;
        opt.headless = true;
        opt.save_steps.clear();
        opt.eval_steps.clear();
        opt.crop_to_cropbox = false;
        opt.noise_infill_mesh.clear();
        opt.max_cap = static_cast<int>(rows);
        opt.perf_bench = false;
        opt.profile_start_iter = opt.profile_stop_iter = -1;
        opt.debug_python = false;
        return child;
    }

    uint64_t session_file_bytes(const lfs::core::SplatData& model) {
        const uint64_t columns = lfs::io::get_ply_attribute_names(model).size();
        return kPlyHeaderBytes + uint64_t{model.visible_count()} * columns * sizeof(float);
    }

    lfs::Status run_session_colors(const SessionColors& session_colors, const std::stop_token stop,
                                   const SessionDayStarted& on_day, const std::optional<uint64_t> free_bytes) {
        const auto& folder = session_colors.folder;
        const uint64_t file_bytes = session_file_bytes(session_colors.final_model);
        const uint64_t needed = file_bytes * session_colors.refits.size();
        std::error_code ec;
        lfs::core::native_fs::create_directories(folder, ec);
        if (ec)
            return lfs::Status::failure(session_error(
                lfs::ErrorCode::PermissionDenied,
                std::format("Cannot create '{}': {}", lfs::core::path_to_utf8(folder), ec.message()),
                LFS_SOURCE_SITE_CURRENT()));
        const auto space = lfs::core::native_fs::space(folder, ec);
        const uint64_t available = free_bytes ? *free_bytes : (ec ? 0 : space.available);
        if (available < needed)
            return lfs::Status::failure(session_error(
                lfs::ErrorCode::ResourceExhausted,
                std::format("Session colors need {:.0f} MiB for {} files in '{}', but only {:.0f} MiB are free; "
                            "nothing was written",
                            static_cast<double>(needed) / kMiB, session_colors.refits.size(),
                            lfs::core::path_to_utf8(folder), static_cast<double>(available) / kMiB),
                LFS_SOURCE_SITE_CURRENT()));
        LOG_INFO("Session colors: before the first day the device has {:.0f} MiB in use by all processes",
                 static_cast<double>(device_bytes_in_use()) / kMiB);

        DayControl control;
        const std::stop_callback forward_stop(stop, [&control] { control.stop().request_stop(); });
        CommandCenter::instance().begin_session_colors(
            [&control](const CommandCenter::SessionControl command) { control.apply(command); });
        struct EndSessionColors {
            ~EndSessionColors() { CommandCenter::instance().end_session_colors(); }
        } end_session_colors;

        const auto& refits = session_colors.refits;
        size_t written = 0;
        for (size_t index = 0; index < refits.size(); ++index) {
            const auto& refit = refits[index];
            if (control.stop().stop_requested())
                return lfs::Status::failure(session_error(lfs::ErrorCode::Cancelled, "Session colors stopped",
                                                          LFS_SOURCE_SITE_CURRENT()));
            const auto file = folder / (format_capture_day(refit.day) + ".ply");
            LOG_INFO("Session colors {} (day {} of {}): {} steps, writing at most {:.0f} MiB to '{}'",
                     format_capture_day(refit.day), index + 1, refits.size(), refit.steps,
                     static_cast<double>(file_bytes) / kMiB, lfs::core::path_to_utf8(file));
            if (on_day)
                on_day(refit, index + 1, refits.size());
            const auto refitted = refit_one_day(session_colors, refit, file, control);
            if (!refitted)
                return lfs::Status::failure(refitted.error());
            written += *refitted ? 1 : 0;
            // The next day reuses none of what this day's trainer cached in the pool.
            lfs::core::Tensor::trim_memory_pool();
        }
        LOG_INFO("Session colors: {} of {} days beat the main model on their held-out views and were written to '{}'",
                 written, refits.size(), lfs::core::path_to_utf8(folder));
        return {};
    }

    namespace {
        class MomentsOnHost {
        public:
            explicit MomentsOnHost(AdamOptimizer& optimizer) : optimizer_(optimizer) {
                try {
                    const size_t bytes = optimizer_.move_moments_to(lfs::core::Device::CPU);
                    lfs::core::Tensor::trim_memory_pool();
                    LOG_INFO("Session colors: the main run's optimizer moments wait on the host through the days: "
                             "{:.0f} MiB",
                             static_cast<double>(bytes) / kMiB);
                } catch (const std::exception& e) {
                    LOG_WARN("Session colors: the main run's optimizer moments could not move to the host ({}); the "
                             "days run with them on the device",
                             e.what());
                    return_to_device();
                } catch (...) {
                    LOG_WARN("Session colors: the main run's optimizer moments could not move to the host; the days "
                             "run with them on the device");
                    return_to_device();
                }
            }
            MomentsOnHost(const MomentsOnHost&) = delete;
            MomentsOnHost& operator=(const MomentsOnHost&) = delete;
            ~MomentsOnHost() { return_to_device(); }

        private:
            void return_to_device() noexcept {
                try {
                    optimizer_.move_moments_to(lfs::core::Device::CUDA);
                } catch (const std::exception& e) {
                    LOG_ERROR("Session colors: the main run's optimizer could not return to the device: {}", e.what());
                } catch (...) {
                    LOG_ERROR("Session colors: the main run's optimizer could not return to the device");
                }
            }

            AdamOptimizer& optimizer_;
        };
    } // namespace

    lfs::Status run_session_colors_beside(Trainer& main, const SessionColors& session_colors,
                                          const std::stop_token stop, const SessionDayStarted& on_day) {
        const MomentsOnHost parked(main.get_strategy_mutable().get_optimizer());
        return run_session_colors(session_colors, stop, on_day);
    }
} // namespace lfs::training
