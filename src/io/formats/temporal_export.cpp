/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/temporal_export.hpp"
#include "asog_motion.hpp"
#include "asog_motion_conversion.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/splat_data.hpp"
#include "training/components/temporal_motion_state.hpp"
#include <atomic>
#include <format>
#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>
#include <utility>

namespace lfs::io {
    using namespace core;

    namespace {
        template <typename... Args>
        std::string export_message(const char* key, std::format_string<Args...> fallback, Args&&... args) {
            if (lfs::event::LocalizationManager::getInstance().hasKey(key))
                return LOCF(key, args...);
            return std::format(fallback, std::forward<Args>(args)...);
        }

        double cutoff_error(double cutoff) {
            return std::abs(cutoff - asog::opacity_cutoff) /
                   (1.0 - std::min(cutoff, asog::opacity_cutoff));
        }

        double asog_opacity_error(const SplatData& model, const bool* mask) {
            const double cutoff = model.playback_timeline ? model.playback_timeline->opacity_cutoff : 0;
            if (cutoff == asog::opacity_cutoff || !model.has_temporal_motion())
                return 0;
            const auto& rows = *model.temporal_rows;
            const auto it = std::ranges::find_if(rows, [](const auto& row) { return row[2] != 1; });
            if (it == rows.end())
                return 0;
            if (mask && std::none_of(it, rows.end(), [&](const auto& row) { return row[2] != 1 && !mask[&row - rows.data()]; }))
                return 0;
            return cutoff_error(cutoff);
        }

        std::string asog_opacity_message(const SplatData& model, double alpha_error) {
            const double cutoff = model.playback_timeline ? model.playback_timeline->opacity_cutoff : 0;
            return export_message("io.asog_opacity_tolerance",
                                  "ASOG opacity cutoff changes from {:.6g} to {:.6g}; allow a per-Gaussian alpha error of at least {}",
                                  cutoff, asog::opacity_cutoff, alpha_error);
        }
    } // namespace

    std::string asog_opacity_rejection(const SplatData& model, double tolerance) {
        if (!model.has_temporal_motion())
            return {};
        const double cutoff = model.playback_timeline ? model.playback_timeline->opacity_cutoff : 0;
        if (cutoff_error(cutoff) <= tolerance)
            return {};
        const auto deleted = model.has_deleted_mask() ? model.deleted().cpu().contiguous() : Tensor{};
        const double error = asog_opacity_error(model, deleted.is_valid() ? deleted.ptr<bool>() : nullptr);
        return error > tolerance ? asog_opacity_message(model, error) : std::string{};
    }

    bool temporal_ply_can_omit_cutoff(const TemporalPlaybackTimeline& timeline, double tolerance) {
        return !timeline.audio && timeline.opacity_cutoff <= tolerance &&
               std::ranges::all_of(timeline.groups, [&](const auto& group) {
                   if (group.clip < 0)
                       return true;
                   const auto& clip = timeline.clips.at(group.clip);
                   return clip.active_start <= 0 && clip.active_end >= timeline.frames && !clip.fade_in && !clip.fade_out;
               });
    }

    Result<TemporalExportPrecision> prepare_temporal_export(
        const SplatData& model, core::ExportFormat format, const core::TemporalExportOptions& params,
        const std::function<bool()>& cancelled) {
        TemporalExportPrecision precision;
        if (params.motion_tolerance && (!std::isfinite(*params.motion_tolerance) || *params.motion_tolerance <= 0))
            return make_error(ErrorCode::INVALID_DATASET, export_message("io.motion_tolerance_invalid", "Motion tolerance must be positive and finite"));
        if (params.opacity_tolerance && ((format != core::ExportFormat::PLY && format != core::ExportFormat::ASOG) ||
                                         !std::isfinite(*params.opacity_tolerance) || *params.opacity_tolerance < 0 || *params.opacity_tolerance > 1))
            return make_error(ErrorCode::INVALID_DATASET, export_message("io.opacity_tolerance_invalid", "Opacity tolerance requires PLY or ASOG output and a value between zero and one"));
        if (params.fps && (!std::isfinite(*params.fps) || *params.fps <= 0))
            return make_error(ErrorCode::INVALID_DATASET, export_message("io.temporal_fps_invalid", "Output FPS must be positive and finite"));
        const bool to_asog = format == core::ExportFormat::ASOG;
        if (!model.has_temporal_motion() ||
            (!to_asog && format != core::ExportFormat::TRIGSBIN && format != core::ExportFormat::PLY))
            return precision;
        const auto& original = *model.temporal_rows;
        const auto needs_conversion = [&](const auto& row) {
            return row[2] == (to_asog ? 0.0 : axial_quartic_motion_tag);
        };
        const auto& timeline = model.playback_timeline;
        const bool flatten_cutoff = format == core::ExportFormat::PLY && timeline &&
                                    params.opacity_tolerance && temporal_ply_can_omit_cutoff(*timeline, *params.opacity_tolerance);
        const auto deleted = model.has_deleted_mask() ? model.deleted().cpu().contiguous() : Tensor{};
        const auto* mask = deleted.is_valid() ? deleted.ptr<bool>() : nullptr;
        const double alpha_error = to_asog ? asog_opacity_error(model, mask) : 0;
        const auto visible = [&](const auto& row) {
            return !mask || !mask[&row - original.data()];
        };
        if (alpha_error > 0) {
            if (alpha_error > params.opacity_tolerance.value_or(0.0))
                return make_error(ErrorCode::UNSUPPORTED_FORMAT, asog_opacity_message(model, alpha_error));
            precision.opacity_error = alpha_error;
        }
        // These are wire-format constraints. The normal writers own the
        // errors and still enforce them for GUI and scripting callers.
        if (timeline && ((format == core::ExportFormat::PLY && timeline->requires_clip_playback() && !flatten_cutoff) ||
                         (format == core::ExportFormat::TRIGSBIN &&
                          (timeline->audio || timeline->requires_extended_clip_boundaries()))))
            return precision;
        const auto omit_cutoff = [&] {
            if (!flatten_cutoff)
                return;
            precision.opacity_error = timeline->opacity_cutoff;
            precision.omit_timeline = true;
        };
        if (!std::ranges::any_of(original, [&](const auto& row) { return needs_conversion(row) && visible(row); })) {
            omit_cutoff();
            return precision;
        }
        const double budget = params.motion_tolerance.value_or(1e-6);
        const auto bounds = *model.temporal_time_range;
        const auto means = model.means_raw().cpu().contiguous();
        const auto* positions = means.ptr<float>();
        const double source_cutoff = timeline && !flatten_cutoff ? timeline->opacity_cutoff : 0;
        const double cutoff = to_asog ? std::min(source_cutoff, asog::opacity_cutoff) : source_cutoff;
        const double radius_factor = cutoff > 0 ? std::sqrt(-2 * std::log(cutoff)) : INFINITY;
        auto converted = std::make_shared<std::vector<TemporalSplatRow>>(original);
        size_t prepared = 0;
        struct Check {
            size_t row = SIZE_MAX;
            double error = 0;
        };
        const auto worst = [](Check a, Check b) {
            return b.error > a.error || (b.error == a.error && b.row < a.row) ? b : a;
        };
        Check maximum;
        const auto convert_group = [&](size_t count, double first, double last, double time_origin) -> Result<void> {
            std::atomic<bool> interrupted{false};
            const auto check = tbb::parallel_reduce(
                tbb::blocked_range<size_t>(prepared, prepared + count, 512), Check{},
                [&](const tbb::blocked_range<size_t>& indices, Check result) {
                    for (size_t row_index = indices.begin(); row_index != indices.end(); ++row_index) {
                        if (cancelled && (interrupted.load(std::memory_order_relaxed) || cancelled())) {
                            interrupted.store(true, std::memory_order_relaxed);
                            return result;
                        }
                        if (!needs_conversion(original[row_index]) || (mask && mask[row_index]))
                            continue;
                        const auto& row = original[row_index];
                        const auto from = training::decode_temporal_motion_row(row);
                        const auto duration = std::exp(row[1]);
                        const auto radius = radius_factor * std::max(1e-6, duration);
                        const double begin = std::max(first, row[0] - radius);
                        const double end_time = std::min(last, row[0] + radius);
                        const auto* xyz = positions + 3 * row_index;
                        const glm::dvec3 position(xyz[0], xyz[1], xyz[2]);
                        const glm::dquat identity(1, 0, 0, 0);
                        const auto measure = [&](TemporalSplatRow wire) -> double {
                            if (!to_asog) {
                                wire[0] -= time_origin;
                                for (auto& coefficient : wire)
                                    coefficient = static_cast<float>(coefficient);
                                wire[0] += time_origin;
                            }
                            if (!valid_playback_motion_row(wire, to_asog))
                                return INFINITY;
                            const auto to = training::decode_temporal_motion_row(wire);
                            double maximum = 0;
                            if (begin <= end_time) {
                                constexpr size_t intervals = 128;
                                for (size_t sample = 0; sample <= intervals; ++sample) {
                                    const double time = std::lerp(begin, end_time, static_cast<double>(sample) / intervals);
                                    const auto a = training::evaluate_temporal_motion(position, identity, from, time);
                                    const auto b = training::evaluate_temporal_motion(position, identity, to, time);
                                    const double error = glm::length(a.mean - b.mean);
                                    if (!std::isfinite(error))
                                        return INFINITY;
                                    maximum = std::max(maximum, error);
                                }
                            }
                            return maximum;
                        };
                        auto fitted = to_asog ? lfs::io::asog::project_axial_motion(row) : fit_axial_motion(row);
                        auto error = measure(fitted);
                        if (!to_asog && params.motion_tolerance && error > 1e-6 && begin < end_time) {
                            auto sampled = fit_sampled_axial_motion(row, begin, end_time);
                            const double sampled_error = measure(sampled);
                            if (sampled_error < error) {
                                fitted = std::move(sampled);
                                error = sampled_error;
                            }
                        }
                        result = worst(result, {row_index, error});
                        (*converted)[row_index] = fitted;
                    }
                    return result;
                },
                worst);
            if (interrupted.load(std::memory_order_relaxed))
                return make_error(ErrorCode::CANCELLED, "Export cancelled");
            prepared += count;
            maximum = worst(maximum, check);
            return {};
        };
        if (timeline) {
            for (const auto& group : timeline->groups) {
                if (group.clip < 0) {
                    if (auto result = convert_group(group.rows, bounds.first_seconds, bounds.last_seconds,
                                                    format == core::ExportFormat::TRIGSBIN ? bounds.first_seconds : 0);
                        !result)
                        return std::unexpected(std::move(result.error()));
                } else {
                    const auto& clip = timeline->clips.at(group.clip);
                    if (auto result = convert_group(group.rows, std::max(bounds.first_seconds, clip.active_start / timeline->fps),
                                                    std::min(bounds.last_seconds, clip.active_end / timeline->fps),
                                                    format == core::ExportFormat::TRIGSBIN ? bounds.first_seconds + clip.local_origin / timeline->fps : 0);
                        !result)
                        return std::unexpected(std::move(result.error()));
                }
            }
        } else if (auto result = convert_group(model.size(), bounds.first_seconds, bounds.last_seconds,
                                               format == core::ExportFormat::TRIGSBIN ? bounds.first_seconds : 0);
                   !result) {
            return std::unexpected(std::move(result.error()));
        }
        if (maximum.error > budget)
            return make_error(ErrorCode::UNSUPPORTED_FORMAT,
                              export_message("io.temporal_motion_error",
                                             "Gaussian {} has the maximum sampled position error {}, above the {} scene-unit limit",
                                             maximum.row, maximum.error, budget));
        precision.motion_rows = std::move(converted);
        omit_cutoff();
        precision.motion_error = maximum.error;
        return precision;
    }
} // namespace lfs::io
