/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer_telemetry.hpp"
#include "components/bilateral_grid.hpp"
#include "components/camera_pose_refinement.hpp"
#include "components/ppisp.hpp"
#include "core/event_bridge/telemetry_sink_bridge.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/provenance.hpp"
#include "core/system_info.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "kernels/camera_loss_heatmap.cuh"
#include "lfs/training/vram_ledger.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "strategies/istrategy.hpp"
#include <numeric>

namespace lfs::training {
    using Json = nlohmann::json;
    namespace {
        Json system_info() {
            const auto sys = core::system_info::collect();
            const auto build = core::make_provenance_stamp();
            Json result = {{"os", sys.os}, {"os_build", sys.os_build}, {"cpu", sys.cpu}, {"ram_mb", sys.ram_mb},
                           {"cuda_runtime", sys.cuda_runtime}, {"app_version", build.app_version}, {"build_commit", build.build_commit}};
            int device;
            cudaDeviceProp gpu{};
            if (cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&gpu, device) == cudaSuccess) {
                result["gpu_name"] = gpu.name;
                result["gpu_vram_mb"] = gpu.totalGlobalMem >> 20;
                result["gpu_compute_cap"] = std::format("{}.{}", gpu.major, gpu.minor);
            }
            return result;
        }

        void strip_path(Json& fields, const char* key) {
            if (auto it = fields.find(key); it != fields.end() && it->is_string()) {
                auto& path = it->get_ref<std::string&>();
                path.erase(0, path.find_last_of("/\\") + 1);
            }
        }

        void hardware(TelemetryScalars& out, IStrategy& strategy) {
            constexpr double mb = 1024 * 1024;
            size_t free, total;
            if (cudaMemGetInfo(&free, &total) == cudaSuccess)
                out.emplace_back("vram/cuda_used_mb", (total - free) / mb);
            int device;
            cudaMemPool_t pool;
            uint64_t high;
            if (cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess &&
                cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &high) == cudaSuccess)
                out.emplace_back("vram/pool_used_hwm_mb", high / mb);
            const auto ledger = compute_training_state_ledger(strategy.get_model(), &strategy.get_optimizer());
            out.emplace_back("vram/params_mb", ledger.params_bytes / mb);
            out.emplace_back("vram/optimizer_mb", ledger.optimizer_bytes / mb);
            out.emplace_back("vram/bytes_per_splat", ledger.bytes_per_splat);
        }

        void distributions(TrainingTelemetrySink& sink, const core::SplatData& model, int step, int64_t ms) {
            const auto& opacity = model.opacity_raw();
            const auto& scale = model.scaling_raw();
            const auto& mask = model.deleted();
            const size_t count = model.size();
            const int n = std::min<size_t>(count, 16384);
            if (!n || !opacity.is_valid() || !scale.is_valid() || opacity.numel() < count || scale.numel() < count * 3)
                return;
            auto samples = core::Tensor::empty({size_t(n), 4}, core::Device::CUDA);
            auto stream = core::getCurrentCUDAStream();
            for (const auto* tensor : {&opacity, &scale, &mask}) {
                if (!tensor->is_valid())
                    continue;
                if (tensor->device() != core::Device::CUDA || !tensor->is_contiguous() ||
                    tensor->dtype() != (tensor == &mask ? core::DataType::Bool : core::DataType::Float32))
                    return;
                tensor->sync_to_stream(stream);
            }
            sample_splats(opacity.ptr<float>(), scale.ptr<float>(), mask.is_valid() && mask.numel() >= count ? mask.ptr<bool>() : nullptr,
                          count, samples.ptr<float>(), n, stream);
            samples.set_stream(stream);
            const auto host = samples.cpu(); // At most 16,384 float4 rows (256 KiB).
            constexpr const char* tags[] = {"opacity", "scale_max", "volume", "anisotropy", "erank"};
            std::array<std::vector<double>, std::size(tags)> values;
            for (auto& v : values)
                v.reserve(n);
            for (int i = 0; i < n; ++i) {
                const float* p = host.ptr<float>() + 4 * i;
                if (!std::isfinite(p[0]))
                    continue;
                const auto axis = [&](int k) { return std::exp(std::clamp(double(p[k]), -20., 10.)); };
                const double a = axis(1), b = axis(2), c = axis(3);
                const auto [lo, hi] = std::minmax({a, b, c});
                double entropy = 0;
                for (double x : {a, b, c}) {
                    const double q = x * x / (a * a + b * b + c * c);
                    entropy -= q * std::log(q);
                }
                values[0].push_back(1 / (1 + std::exp(-double(p[0]))));
                values[1].push_back(hi);
                values[2].push_back(4.188790204786391 * a * b * c);
                values[3].push_back(std::min(1e4, hi / std::max(1e-8, lo)));
                values[4].push_back(std::exp(entropy));
            }
            for (size_t i = 0; i < values.size(); ++i) {
                auto& v = values[i];
                std::erase_if(v, [](double x) { return !std::isfinite(x); });
                if (v.empty())
                    continue;
                const auto [lo, hi] = std::ranges::minmax(v);
                TelemetryHistogramSample h{tags[i], step, ms, lo, hi};
                h.count = v.size();
                h.bins.resize(32);
                const double width = (hi > lo ? hi - lo : 1e-6) / h.bins.size();
                for (size_t j = 0; j <= h.bins.size(); ++j)
                    h.edges.push_back(lo + width * j);
                for (double x : v) {
                    h.sum += x;
                    h.sum_squares += x * x;
                    ++h.bins[std::min(h.bins.size() - 1, size_t((x - lo) / width))];
                }
                sink.record_histogram(std::move(h));
            }
        }
    } // namespace

    void Trainer::init_telemetry() {
        if (event::DetachedScope::active() || staged_initialization_)
            return;
        try {
            std::lock_guard lock(project_snapshot_mutex_);
            telemetry_ = std::make_unique<TrainerTelemetry>(*this);
            if (evaluator_)
                evaluator_->set_telemetry_sink(telemetry_->sink);
            event::TelemetrySinkBridge::instance().set(telemetry_->sink);
        } catch (const std::exception& e) {
            LOG_WARN("Telemetry unavailable: {}", e.what());
        }
    }

    void Trainer::reset_telemetry() {
        std::unique_ptr<TrainerTelemetry> previous;
        std::lock_guard lock(project_snapshot_mutex_);
        previous.swap(telemetry_);
    }

    std::shared_ptr<TrainingTelemetrySink> Trainer::telemetry_sink() const {
        std::lock_guard lock(project_snapshot_mutex_);
        return telemetry_ ? telemetry_->sink : nullptr;
    }

    void Trainer::set_telemetry_origin_project_uuid(core::Uuid uuid) {
        std::lock_guard lock(project_snapshot_mutex_);
        if (!uuid.is_nil() && telemetry_origin_project_uuid_ != uuid) {
            telemetry_origin_project_uuid_ = uuid;
            if (telemetry_)
                telemetry_->sink->set_origin_project_identity(uuid.to_string());
        }
    }

    TrainerTelemetry::TrainerTelemetry(Trainer& trainer) : t(trainer) {
        const auto& p = t.params_;
        const auto& opt = p.optimization;
        TrainingTelemetryConfig cfg;
        cfg.output_dir = p.dataset.output_path;
        cfg.portal_sync = p.portal_sync;
        cfg.system_info = system_info;
        auto path = p.dataset.data_path.lexically_normal();
        cfg.dataset_name = core::path_to_utf8((path.has_filename() ? path : path.parent_path()).filename());
        cfg.training_title = p.portal_training.empty() ? cfg.dataset_name : p.portal_training;
        if (cfg.training_title.empty())
            cfg.training_title = "LichtFeld Training";
        cfg.run_name = p.portal_run_name.empty()
                           ? std::format("{}-{}-{}k", core::param::canonical_strategy_name(opt.strategy),
                                         opt.training_schedule.empty() ? "fast" : opt.training_schedule, std::max(1, int(opt.iterations / 1000)))
                           : p.portal_run_name;
        const auto origin_uuid =
            t.telemetry_origin_project_uuid_.is_nil() ? t.project_uuid_ : t.telemetry_origin_project_uuid_;
        if (!origin_uuid.is_nil())
            cfg.origin_project_uuid = origin_uuid.to_string();
        std::vector<std::tuple<std::string, int, int>> cameras;
        if (t.train_dataset_)
            for (const auto& cam : t.train_dataset_->get_cameras())
                if (cam)
                    cameras.emplace_back(cam->image_name(), cam->image_width(), cam->image_height());
        auto dataset = p.dataset.to_json();
        dataset["train_cameras"] = cameras.size();
        dataset["val_cameras"] = t.val_dataset_ ? t.val_dataset_->size() : 0;
        dataset["dataset_name"] = cfg.dataset_name;
        cfg.dataset_fingerprint = TrainingTelemetrySink::compute_dataset_fingerprint(std::move(cameras));
        dataset["dataset_fingerprint"] = cfg.dataset_fingerprint;
        for (auto key : {"data_path", "output_path", "output_folder"})
            dataset.erase(key);
        if (dataset.contains("camera_masks"))
            for (auto& mask : dataset["camera_masks"])
                strip_path(mask, "file");
        if (auto it = dataset.find("loading_params"); it != dataset.end() && it->is_object())
            strip_path(*it, "input_lut");
        auto params = opt.to_json();
        for (auto key : {"ppisp_sidecar_path", "bg_image_path", "eval_mask"})
            strip_path(params, key);
        for (auto key : {"resize_factor", "max_width", "test_every"})
            params[key] = dataset[key];
        params["use_ppisp"] = opt.ppisp_active();
        sink = std::make_shared<TrainingTelemetrySink>(std::move(cfg));
        if (!sink->record_meta(std::move(params), std::move(dataset)) || !sink->start())
            throw std::runtime_error("Cannot initialize training telemetry");
        sky_ = t.sky_floater_pruned_total_;
        seeds_ = t.void_seeds_injected_total_;
        sh_ = t.strategy_->get_model().get_active_sh_degree();
        scale_ = t.train_frame_scale_;
        resume(t.current_iteration_);
    }

    TrainerTelemetry::~TrainerTelemetry() { finish("interrupted"); }

    void TrainerTelemetry::finish(std::string_view status) {
        event::TelemetrySinkBridge::instance().clear_if_same(sink);
        sink->finish(status);
    }

    int64_t TrainerTelemetry::wall_ms() const {
        const auto now = std::chrono::steady_clock::now();
        if (t.train_log_start_ == decltype(t.train_log_start_){})
            return sink->elapsed_wall_ms();
        const auto elapsed = t.train_log_paused_at_.value_or(now) - t.train_log_start_ - t.train_log_paused_total_;
        return std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
    }

    void TrainerTelemetry::resume(int iter) {
        if (iter > 0 && recording() && !std::exchange(resumed_, true))
            sink->record_event(iter, "resume", std::format("Resumed from iteration {}", iter), "milestone", {{"resumedAtStep", iter}}, 0);
    }

    void TrainerTelemetry::milestones(int iter, bool controller, bool popspa) {
        const auto& opt = t.params_.optimization;
        const auto mark = [&](auto kind, auto label, Json data = {}) {
            sink->record_event(iter, kind, label, "milestone", std::move(data), wall_ms());
        };
        const int sh = t.strategy_->get_model().get_active_sh_degree();
        if (sh > std::exchange(sh_, sh))
            mark("sh_bump", std::format("SH degree {}", sh), {{"shDegree", sh}});
        if (std::abs(scale_ - t.train_frame_scale_) > 1e-4f) {
            scale_ = t.train_frame_scale_;
            mark("resolution_change", std::format("Resolution scale {:.2f}x", scale_), {{"frameScale", scale_}});
        }
        if (iter == int(opt.start_refine))
            mark("start_refine", "Refinement started");
        if (iter == int(opt.stop_refine))
            mark("stop_refine", "Refinement stopped");
        if (opt.reset_every && iter % opt.reset_every == 0 && iter < int(opt.stop_refine) &&
            iter < opt.resolved_total_iterations() && core::param::canonical_strategy_name(opt.strategy) == "igs+")
            mark("opacity_reset", "Opacity reset");
        if (popspa && !std::exchange(popspa_, true))
            mark("popspa_start", "POPSpa sparsification started");
        if (controller && !std::exchange(controller_, true))
            mark("ppisp_controller_start", "PPISP controller started");
    }

    void TrainerTelemetry::timing(double ms) { times_[ticks_++ % times_.size()] = ms; }

    TrainerTelemetry* TrainerTelemetry::begin_view(bool first) {
        if (first) {
            sampling_ = recording();
            if (sampling_) {
                valid_ = 0;
                terms_ = {};
                if (!packed_.is_valid())
                    packed_ = core::Tensor::empty({loss_count}, core::Device::CUDA);
            }
        }
        return sampling_ ? this : nullptr;
    }

    void TrainerTelemetry::term(LossTerm id, const core::Tensor& tensor) {
        if (tensor.is_valid() && tensor.numel() && tensor.dtype() == core::DataType::Float32 && tensor.device() == core::Device::CUDA)
            terms_[int(id)] = tensor;
    }

    void TrainerTelemetry::accumulate(float weight) {
        LossInputs inputs;
        const bool reset = !valid_;
        for (int i = 0; i < loss_count; ++i) {
            if (terms_[i].is_valid()) {
                terms_[i].sync_to_stream(t.training_stream_);
                inputs.ptr[i] = terms_[i].ptr<float>();
                valid_ |= 1u << i;
            }
        }
        pack_losses(inputs, packed_.ptr<float>(), weight, reset, t.training_stream_);
        terms_ = {};
    }

    bool TrainerTelemetry::submit(Trainer::LossReadbackSlot& slot, int iter, const core::Tensor& total,
                                  const core::Tensor& region, bool controller, size_t count) {
        auto& sample = samples_[t.loss_slot_head_];
        sample.valid = 0;
        if (!sampling_ || !recording())
            return false;
        term(LossTerm::Total, total);
        term(LossTerm::RegionWeight, region);
        accumulate(1.f);
        if (cudaMemcpyAsync(slot.pinned, packed_.ptr<float>(), loss_count * sizeof(float),
                            cudaMemcpyDeviceToHost, t.training_stream_) != cudaSuccess)
            return false;
        const auto& opt = t.params_.optimization;
        auto& strategy = *t.strategy_;
        auto& s = sample.scalars;
        sample.valid = valid_;
        sample.ms = wall_ms();
        s.clear();
        s.reserve(52);
        s.emplace_back("gaussians/total", count);
        s.emplace_back("gaussians/sh_degree", strategy.get_model().get_active_sh_degree());
        s.emplace_back("train/frame_scale", t.train_frame_scale_);
        s.emplace_back("train/phase", int(t.get_progress_phase(iter, controller, &opt)));
        s.emplace_back("perf/wall_seconds", sample.ms / 1000.);
        if (opt.max_cap > 0)
            s.emplace_back("gaussians/cap_utilization", double(count) / opt.max_cap);
        const auto nonzero = [&](auto tag, size_t value) {
            if (value)
                s.emplace_back(tag, value);
        };
        nonzero("gaussians/noise_infill_rows", t.noise_infill_row_count());
        const auto stats = strategy.consume_refinement_stats();
        nonzero("refine/added", stats.added);
        nonzero("refine/pruned", stats.pruned);
        nonzero("refine/relocated", stats.relocated);
        nonzero("refine/morton_reorders", std::exchange(reorders, 0));
        nonzero("refine/sky_floaters_pruned", t.sky_floater_pruned_total_ - std::exchange(sky_, t.sky_floater_pruned_total_));
        nonzero("refine/void_seeds_injected", t.void_seeds_injected_total_ - std::exchange(seeds_, t.void_seeds_injected_total_));
        constexpr const char* lr[] = {"lr/means", "lr/sh0", "lr/sh_rest", "lr/scaling", "lr/rotation", "lr/opacity"};
        for (size_t i = 0; i < std::size(lr); ++i)
            s.emplace_back(lr[i], strategy.get_optimizer().get_param_lr(ParamType(i)));
        if (t.ppisp_)
            s.emplace_back("lr/ppisp", t.ppisp_->get_lr());
        if (t.bilateral_grid_)
            s.emplace_back("lr/bilateral_grid", t.bilateral_grid_->get_lr());
        if (const auto f = t.active_temporal_frame_.load(); f.total > 0) {
            s.emplace_back("temporal/frame_index", f.index);
            s.emplace_back("temporal/frame_progress", double(f.index) / f.total);
        }
        if (const size_t n = std::min(ticks_, times_.size())) {
            auto sorted = times_;
            std::sort(sorted.begin(), sorted.begin() + n);
            const auto mean = std::accumulate(sorted.begin(), sorted.begin() + n, 0.) / n;
            s.emplace_back("perf/step_ms_p50", sorted[n / 2]);
            s.emplace_back("perf/step_ms_p95", sorted[n * 95 / 100]);
            s.emplace_back("perf/iter_per_sec", 1000. / mean);
            s.emplace_back("perf/eta_seconds", std::max(0, opt.resolved_total_iterations() - iter) * mean / 1000.);
        }
        sample.hardware = sample.ms - hardware_ms_ >= 5000;
        if (sample.hardware) {
            hardware_ms_ = sample.ms;
            hardware(s, strategy);
        }
        return true;
    }

    void TrainerTelemetry::harvest(const Trainer::LossReadbackSlot& slot) {
        auto& sample = samples_[&slot - t.loss_slots_.data()];
        if (!sample.valid)
            return sink->record_loss(slot.iter, slot.pinned[0], wall_ms());
        constexpr const char* tags[] = {"train/loss_total", nullptr, "train/loss_photometric", "train/loss_mask",
            "train/loss_depth", "train/loss_normal", "train/loss_normal_consistency", "train/loss_normal_prior_depth",
            "train/loss_color_variance", "train/reg_scale", "train/reg_opacity", "train/reg_erank", "train/reg_dc",
            "train/reg_sh_rest", "train/loss_bilateral_tv", "train/loss_ppisp_reg", "train/loss_sparsity"};
        static_assert(std::size(tags) == loss_count);
        for (int i = 0; i < loss_count; ++i) {
            if (tags[i] && (sample.valid & (1u << i))) {
                float value = slot.pinned[i];
                if (i == int(LossTerm::Photometric))
                    value -= slot.pinned[int(LossTerm::Mask)];
                sample.scalars.emplace_back(tags[i], value);
            }
        }
        sink->record_scalars(slot.iter, std::move(sample.scalars), sample.ms, sample.hardware);
    }

    void TrainerTelemetry::evaluate(const EvalMetrics& m) try {
        if (!m.valid || m.cancelled)
            return;
        const auto ms = wall_ms();
        const auto scores = [](const auto& item, Json& out, const std::string& prefix = "") {
            const auto add = [&](const char* name, std::optional<float> x) {
                if (x && std::isfinite(*x))
                    out[prefix + name] = *x;
            };
            add("psnr", item.psnr);
            add("ssim", item.ssim);
            add("lpips", item.lpips);
            add("flip", item.flip);
            add("psnr_aligned", item.psnr_aligned);
            add("ssim_aligned", item.ssim_aligned);
            add("lpips_aligned", item.lpips_aligned);
        };
        Json metrics = {{"time_per_image_sec", m.elapsed_time}, {"bias_r", m.bias_r}, {"bias_g", m.bias_g},
                        {"bias_b", m.bias_b}, {"bias_corr_r", m.bias_corr_r}, {"bias_corr_g", m.bias_corr_g},
                        {"bias_corr_b", m.bias_corr_b}};
        scores(m, metrics);
        if (m.depth_absrel)
            metrics["depth_absrel"] = *m.depth_absrel;
        if (m.normal_angle_deg)
            metrics["normal_angle_deg"] = *m.normal_angle_deg;
        if (auto c = m.coverage)
            metrics.update({{"mean_alpha", c->mean_alpha}, {"mean_transmittance", c->mean_transmittance},
                            {"frac_alpha_lt_99", c->frac_alpha_lt_99}, {"frac_alpha_lt_90", c->frac_alpha_lt_90}});
        for (auto key : core::param::kEvalPixelSets) {
            if (const auto& set = m.sets[key]) {
                const auto prefix = std::string(core::param::eval_pixel_set_name(key)) + "_";
                scores(*set, metrics, prefix);
                metrics[prefix + "evaluated_pixel_fraction"] = set->evaluated_pixel_fraction;
            }
        }
        Json views = Json::array();
        const bool detailed = recording();
        if (detailed) {
            for (const auto& view : m.views) {
                views.push_back({{"camera", view.image_name}});
                scores(view, views.back());
            }
            TelemetryScalars s;
            for (const auto& [key, value] : metrics.items())
                s.emplace_back("eval/" + key, value.get<double>());
            if (auto o = m.splat_opacity)
                s.insert(s.end(), {{"splat/mean_opacity", o->mean_opacity}, {"splat/frac_gt_90", o->frac_gt_90},
                                   {"splat/frac_gt_99", o->frac_gt_99}, {"splat/frac_lt_30", o->frac_lt_30}});
            sink->record_scalars(m.iteration, std::move(s), ms);
        }
        sink->record_eval(m.iteration, std::move(metrics), std::move(views), ms);
        if (detailed) {
            distributions(*sink, t.strategy_->get_model(), m.iteration, ms);
            (void)t.capture_sessions_for_report(m.iteration);
        }
    } catch (const std::exception& e) {
        LOG_WARN("Evaluation telemetry skipped: {}", e.what());
    }

    void TrainerTelemetry::cameras(int iter, const Trainer::CameraLossHeatmapState* map,
                                   std::span<const kernels::CameraLossRecord> rows, const std::vector<CaptureSession>& sessions) try {
        TelemetryScalars s;
        Json diag, outliers = Json::array();
        std::vector<double> losses;
        const auto loss = [](const auto& r) { return r.ema_loss >= 0 ? r.ema_loss : r.latest_loss; };
        for (const auto& row : rows)
            if (const auto x = loss(row); std::isfinite(x) && x >= 0)
                losses.push_back(x);
        if (!losses.empty()) {
            std::sort(losses.begin(), losses.end());
            for (int p : {5, 50, 95}) {
                const auto x = losses[(losses.size() - 1) * p / 100];
                diag["lossQuantiles"][std::format("p{}", p)] = x;
                s.emplace_back(std::format("cameras/loss_p{}", p), x);
            }
        }
        size_t count = 0;
        if (map && map->outliers && t.train_dataset_) {
            const auto flags = map->outliers->confirmed_outlier_flags();
            for (size_t i = 0; i < std::min(flags.size(), map->outlier_slots.size()); ++i) {
                const auto j = map->outlier_slots[i];
                if (!flags[i] || j >= rows.size() || ++count > 64)
                    continue;
                const auto& cams = t.train_dataset_->get_cameras();
                const auto it = std::ranges::find_if(cams, [&](const auto& c) { return c && c->uid() == map->camera_uids[j]; });
                if (it != cams.end())
                    outliers.push_back({{"camera", (*it)->image_name()}, {"loss", loss(rows[j])}});
            }
        }
        s.emplace_back("cameras/outlier_count", count);
        diag["outlierCount"] = count;
        diag["outliers"] = std::move(outliers);
        for (const auto& session : sessions) {
            Json info = {{"session", format_capture_day(session.day)}, {"trainingImages", session.training_images},
                         {"heldOutImages", session.held_out_images}};
            if (session.mean_loss)
                info["meanLoss"] = *session.mean_loss;
            if (session.need)
                info["need"] = *session.need;
            diag["captureSessions"].push_back(std::move(info));
        }
        if (t.ppisp_ && t.ppisp_->isFinalized()) {
            std::vector<double> ev;
            for (const auto& [uid, x] : t.ppisp_->frame_exposures_by_uid())
                if (std::isfinite(x))
                    ev.push_back(x);
            if (!ev.empty()) {
                std::sort(ev.begin(), ev.end());
                const double mean = std::accumulate(ev.begin(), ev.end(), 0.) / ev.size();
                double var = 0;
                for (double x : ev)
                    var += (x - mean) * (x - mean);
                for (const auto& [key, x] : TelemetryScalars{{"min", ev.front()}, {"max", ev.back()},
                                                             {"p50", ev[ev.size()/2]}, {"std", std::sqrt(var / ev.size())}}) {
                    s.emplace_back("ppisp/ev_" + key, x);
                    diag["ppispExposureEv"][key] = x;
                }
            }
        }
        if (const auto& pose = t.pose_refinement_) {
            const auto r = pose->shared_rho(), p = pose->shared_trans();
            if (pose->is_rig_coupled()) {
                s.emplace_back("pose_opt/shared_rho_norm", std::hypot(r[0], r[1], r[2]));
                s.emplace_back("pose_opt/shared_trans_norm", std::hypot(p[0], p[1], p[2]));
            }
            diag["poseRefinement"] = {{"summary", pose->summary(iter)}, {"rigCoupled", pose->is_rig_coupled()},
                                      {"sharedRho", {r[0], r[1], r[2]}}, {"sharedTrans", {p[0], p[1], p[2]}}};
        }
        const size_t accepted = t.lidar_mono_depth_anchors_accepted_, rejected = t.lidar_mono_depth_anchors_rejected_;
        if (accepted + rejected) {
            const double rate = double(accepted) / (accepted + rejected);
            s.insert(s.end(), {{"lidar/anchors_accepted", accepted}, {"lidar/anchors_rejected", rejected},
                               {"lidar/anchor_accept_rate", rate}});
            diag["lidarAnchors"] = {{"accepted", accepted}, {"rejected", rejected}, {"acceptRate", rate}};
        }
        sink->record_scalars(iter, std::move(s), wall_ms());
        sink->record_camera_diagnostics(iter, std::move(diag), wall_ms());
    } catch (const std::exception& e) {
        LOG_WARN("Camera diagnostics skipped: {}", e.what());
    }
} // namespace lfs::training
