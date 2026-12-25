/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "asog_stream.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/event_bridge/localization_manager.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/splat_data.hpp"
#include "core/temporal_motion.hpp"
#include "core/tensor_splat.hpp"
#include "cuda/emeans.hpp"
#include "io/atomic_output.hpp"
#include "io/exporter.hpp"
#include "io/loader.hpp"
#include "io/temporal_export.hpp"
#include "sog_quantization.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <unordered_map>

namespace lfs::io {
    namespace {
        using nlohmann::json;
        using Vec = std::array<double, 3>;

        double dot(const Vec& a, const Vec& b) {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        int64_t quantize(double x) {
            if (!std::isfinite(x) || x < -0x1p62 || x > 0x1p62)
                throw std::runtime_error("ASOG quantization exceeds the supported integer range");
            return std::llround(x);
        }

        struct AttributeTable {
            std::vector<float> values;

            explicit AttributeTable(const core::Tensor& data) {
                const auto* start = data.ptr<float>();
                std::set<float> exact;
                for (size_t i = 0; i < data.numel(); ++i) {
                    if (!std::isfinite(start[i]))
                        throw std::runtime_error("Non-finite ASOG attribute");
                    if (exact.size() <= 256)
                        exact.insert(start[i]);
                }
                if (exact.size() <= 256) {
                    values.assign(exact.begin(), exact.end());
                    values.resize(256, values.back());
                } else {
                    values = sog::cluster_codebook(start, data.numel());
                    std::ranges::sort(values);
                }
            }

            uint8_t index(float value) const {
                const auto next = std::ranges::lower_bound(values, value);
                const auto best = next == values.end() ||
                                          (next != values.begin() && value - next[-1] < *next - value)
                                      ? next - 1
                                      : next;
                return static_cast<uint8_t>(best - values.begin());
            }
        };

        json clip_json(const core::TemporalPlaybackClip& clip, double fps) {
            constexpr int64_t origin_limit = static_cast<int64_t>(INT32_MAX) - INT32_MIN;
            if (clip.local_origin < -origin_limit || clip.local_origin > origin_limit)
                throw std::runtime_error("ASOG clip local origin exceeds the supported frame range");
            const auto start = std::clamp(static_cast<int64_t>(clip.active_start),
                                          std::max<int64_t>(INT32_MIN, clip.local_origin + INT32_MIN),
                                          std::min<int64_t>(INT32_MAX, clip.local_origin + INT32_MAX));
            json global{{"frameStart", start}, {"activeTimeStart", clip.active_start / fps}, {"activeTimeEnd", clip.active_end / fps}, {"coreTimeStart", clip.core_start / fps}, {"coreTimeEnd", clip.core_end / fps}};
            if (!clip.has_fractional_boundaries()) {
                global["activeFrameStart"] = static_cast<int64_t>(clip.active_start);
                global["activeFrameEndExclusive"] = static_cast<int64_t>(clip.active_end);
                global["coreFrameStart"] = static_cast<int64_t>(clip.core_start);
                global["coreFrameEndExclusive"] = static_cast<int64_t>(clip.core_end);
                global["frameEndExclusive"] = static_cast<int64_t>(clip.active_end);
            }
            return {{"global", std::move(global)},
                    {"local", {{"frameStart", start - clip.local_origin}}},
                    {"render", {{"fadeInFrames", clip.fade_in}, {"fadeOutFrames", clip.fade_out}, {"fadeCurve", "smoothstep"}, {"blendMode", "weighted_opacity"}, {"transitionMode", clip.fade_in || clip.fade_out ? "opacity_fade" : "hard_cut"}}}};
        }
    } // namespace

    Result<void> save_asog(const core::SplatData& model, const std::filesystem::path& output,
                           std::optional<double> fps, const ExportProgressCallback& progress,
                           const core::TemporalExportOptions& options, const std::function<bool()>& cancelled) {
        if (!model.has_temporal_motion() || !model.temporal_time_range->valid())
            return make_error(ErrorCode::INVALID_DATASET, "Animated SOG requires temporal motion and a capture interval", output);
        const auto range = *model.temporal_time_range;
        const auto timeline = model.playback_timeline;
        const auto clock = temporal_export_clock(model, fps);
        if (!clock)
            return make_error(clock.error().code, clock.error().message, output);
        const auto [rate, frames] = *clock;
        try {
            constexpr auto stage_key = "runtime.export_preparing_data";
            const auto stage = lfs::event::LocalizationManager::getInstance().hasKey(stage_key)
                                   ? LOC(stage_key)
                                   : "Preparing export data";
            if (!report_export_progress(progress, 0.0f, stage))
                return make_error(ErrorCode::CANCELLED, "Export cancelled", output);
            const auto deleted = model.has_deleted_mask() ? model.deleted().cpu().contiguous() : core::Tensor{};
            if (auto reason = asog_clip_rejection(model, deleted.is_valid() ? deleted.ptr<bool>() : nullptr); !reason.empty())
                return make_error(ErrorCode::UNSUPPORTED_FORMAT, std::move(reason), output);
            const auto planned = prepare_temporal_export(model, core::ExportFormat::ASOG, options, cancelled);
            if (!planned)
                return std::unexpected(planned.error());
            if (planned->opacity_error)
                LOG_INFO("ASOG opacity cutoff approximation: per-Gaussian alpha error bounded by {}", *planned->opacity_error);
            if (planned->motion_error)
                LOG_INFO("ASOG maximum sampled position error before compression: {}", *planned->motion_error);
            const auto& motion_rows = planned->motion_rows ? *planned->motion_rows : *model.temporal_rows;
            const double end_frame = static_cast<double>(frames);
            auto clips = timeline ? timeline->clips : std::vector<core::TemporalPlaybackClip>{{0, end_frame, 0, end_frame}};
            std::vector<size_t> rows;
            std::vector<int64_t> flags;
            size_t row = 0;
            std::optional<size_t> backdrop;
            const auto assign = [&](size_t count, int clip) {
                for (const size_t end = row + count; row < end; ++row) {
                    if (deleted.is_valid() && deleted.ptr<bool>()[row])
                        continue;
                    const auto& r = motion_rows.at(row);
                    if (!core::valid_playback_motion_row(r, true) || (clip < 0 && r[2] != 1))
                        throw std::runtime_error("Invalid source motion row");
                    if (clip < 0 && !backdrop) {
                        backdrop = clips.size();
                        clips.push_back({0, end_frame, 0, end_frame});
                    }
                    rows.push_back(row);
                    flags.push_back(2 * static_cast<int64_t>(clip < 0 ? *backdrop : static_cast<size_t>(clip)) + (r[2] == 1));
                }
            };
            if (timeline) {
                for (const auto& group : timeline->groups)
                    assign(group.rows, group.clip);
            } else {
                assign(model.size(), 0);
            }
            if (rows.empty())
                throw std::runtime_error("Animated SOG requires at least one visible Gaussian");
            // A v2 clip must belong to a segment. Drop clips emptied by soft
            // deletion while keeping the original clock and clip intervals.
            std::vector<size_t> clip_ids(clips.size(), 0);
            for (const auto flag : flags)
                clip_ids[flag / 2] = 1;
            size_t clip_count = 0;
            for (size_t i = 0; i < clips.size(); ++i) {
                if (!clip_ids[i])
                    continue;
                const auto clip = clips[i];
                clips[clip_count] = clip;
                clip_ids[i] = clip_count++;
            }
            clips.resize(clip_count);
            for (auto& flag : flags)
                flag = 2 * static_cast<int64_t>(clip_ids[flag / 2]) + (flag % 2);
            const auto means = model.means_raw().cpu().contiguous();
            const auto scales = model.scaling_raw().cpu().contiguous();
            const auto rotations = model.rotation_raw().cpu().contiguous();
            const auto logits = model.opacity_raw().cpu().contiguous();
            const auto dc = model.sh0_raw().cpu().contiguous();
            const auto sh = model.shN_canonical_cpu();
            const AttributeTable scale_table(scales), dc_table(dc);
            Vec minimum{INFINITY, INFINITY, INFINITY}, maximum{-INFINITY, -INFINITY, -INFINITY};
            std::array<std::vector<double>, 3> axis_coords;
            for (auto& coords : axis_coords)
                coords.reserve(rows.size());
            const auto logged = [](double x) { return std::copysign(std::log1p(std::abs(x)), x); };
            double duration_min = INFINITY, duration_max = -INFINITY;
            for (const auto i : rows) {
                for (size_t axis = 0; axis < 3; ++axis) {
                    const double linear = means.ptr<float>()[i * 3 + axis];
                    axis_coords[axis].push_back(linear);
                    const auto value = logged(linear);
                    minimum[axis] = std::min(minimum[axis], value);
                    maximum[axis] = std::max(maximum[axis], value);
                }
                if (motion_rows.at(i)[2] != 1) {
                    duration_min = std::min(duration_min, motion_rows.at(i)[1]);
                    duration_max = std::max(duration_max, motion_rows.at(i)[1]);
                }
            }
            if (duration_min == INFINITY)
                duration_min = duration_max = 0;
            // Use the robust 5th-95th percentile extent so distant floaters do not
            // coarsen motion quantization for the foreground scene.
            Vec robust_span{};
            for (size_t axis = 0; axis < 3; ++axis) {
                auto& coords = axis_coords[axis];
                if (coords.size() >= 2) {
                    const size_t lo = (coords.size() - 1) * 5 / 100;
                    const size_t hi = (coords.size() - 1) * 95 / 100;
                    std::nth_element(coords.begin(), coords.begin() + lo, coords.end());
                    const double p05 = coords[lo];
                    std::nth_element(coords.begin() + lo, coords.begin() + hi, coords.end());
                    const double p95 = coords[hi];
                    robust_span[axis] = std::max(0.0, p95 - p05);
                }
            }
            const double scene_diag = std::hypot(robust_span[0], robust_span[1], robust_span[2]);
            const double scale_ref = std::clamp(scene_diag / 10.0, 1e-4, 1e4);
            const double position_step = 0.002 * scale_ref;
            const double anchor_step = 0.008 * scale_ref;
            const double min_radius = 0.02 * scale_ref;
            constexpr double support_scale = 2.45;
            constexpr size_t reference_samples = 9;
            const bool segmented = clips.size() > 1;
            json manifest{{"format", "asog"}, {"version", segmented ? 2 : 1}, {"count", rows.size()}, {"clips", json::array()}, {"timeline", {{"frameRate", rate}, {"totalFrames", frames}, {"durationSeconds", frames / rate}}}, {"means", {{"mins", minimum}, {"maxs", maximum}}}, {"scales", {{"codebook", scale_table.values}}}, {"sh0", {{"codebook", dc_table.values}}}, {"mu", {{"scale", 2048}}}, {"logsigma", {{"min", duration_min}, {"max", duration_max}, {"bits", 16u}}}, {"motion", {{"qp", position_step * 1000.0}, {"qa", anchor_step * 1000.0}, {"sm", support_scale}, {"midO", 1}, {"midG", 1}, {"mref_samples", reference_samples}, {"r_min", min_radius}}}, {"streams", json::array()}};
            for (const auto& clip : clips)
                manifest["clips"].push_back(clip_json(clip, rate));
            std::vector<asog::EncodedStream> streams;
            struct SegmentOutput {
                std::vector<size_t> rows;
                std::vector<asog::EncodedStream> streams;
            };
            std::vector<SegmentOutput> segments(segmented ? clips.size() : 0);
            if (segmented) {
                for (size_t i = 0; i < flags.size(); ++i)
                    segments[flags[i] / 2].rows.push_back(i);
            }
            const auto push_stream = [&](const char* name, size_t width, std::span<const int64_t> values) {
                if (!segmented) {
                    streams.push_back(asog::encode_stream(name, rows.size(), width, values));
                    return;
                }
                for (auto& segment : segments) {
                    if (segment.rows.empty())
                        continue;
                    std::vector<int64_t> packed(segment.rows.size() * width);
                    for (size_t i = 0; i < segment.rows.size(); ++i)
                        std::copy_n(values.begin() + segment.rows[i] * width, width, packed.begin() + i * width);
                    segment.streams.push_back(asog::encode_stream(name, segment.rows.size(), width, packed));
                }
            };
            size_t encoded_count = 0;
            float reported = 0;
            const auto update = [&](float percent, const char* stage) {
                reported = std::max(reported, percent);
                if (progress && !progress(reported, stage))
                    throw LoadCancelledError("Animated SOG export cancelled");
            };
            const auto add = [&](const char* name, size_t width, auto fill) {
                std::vector<int64_t> values(rows.size() * width);
                for (size_t i = 0; i < rows.size(); ++i) {
                    if (!(i & 0x3fff))
                        update(reported, "Encoding Animated SOG");
                    fill(i, rows[i], std::span(values).subspan(i * width, width));
                }
                push_stream(name, width, values);
                update(static_cast<float>(++encoded_count) * 6, "Encoding Animated SOG");
            };
            const auto qmean = [&](double value, size_t axis) {
                return maximum[axis] == minimum[axis] ? INT64_C(0) : quantize((logged(value) - minimum[axis]) * 65535 / (maximum[axis] - minimum[axis]));
            };
            add("means", 3, [&](size_t, size_t row, auto values) {
                for (size_t axis = 0; axis < 3; ++axis)
                    values[axis] = qmean(means.ptr<float>()[row * 3 + axis], axis);
            });
            std::vector<int64_t> modes(rows.size());
            add("quats", 3, [&](size_t i, size_t row, auto values) {
                const auto* q = rotations.ptr<float>() + row * 4;
                size_t largest = 0;
                double norm2 = 0;
                for (size_t k = 0; k < 4; ++k) {
                    norm2 += static_cast<double>(q[k]) * q[k];
                    if (std::abs(q[k]) > std::abs(q[largest]))
                        largest = k;
                }
                if (!std::isfinite(norm2) || norm2 == 0)
                    throw std::runtime_error("Invalid ASOG source quaternion");
                modes[i] = largest;
                const auto normalization = std::copysign(1 / std::sqrt(2 * norm2), q[largest]);
                for (size_t k = 0, j = 0; k < 4; ++k)
                    if (k != largest)
                        values[j++] = quantize(std::clamp(q[k] * normalization + 0.5, 0.0, 1.0) * 255);
            });
            push_stream("quatmode", 1, modes);
            const auto encode_table = [&](const char* name, const core::Tensor& tensor, const AttributeTable& table) {
                add(name, 3, [&](size_t, size_t row, auto values) {
                    for (size_t k = 0; k < 3; ++k)
                        values[k] = table.index(tensor.ptr<float>()[row * 3 + k]);
                });
            };
            encode_table("scales", scales, scale_table);
            encode_table("sh0", dc, dc_table);
            add("opacity", 1, [&](size_t, size_t row, auto values) { values[0] = quantize(255 / (1 + std::exp(-logits.ptr<float>()[row]))); });
            if (sh.is_valid() && sh.numel()) {
                AttributeTable table(sh);
                const size_t width = sh.numel() / model.size();
                std::unordered_map<std::string, size_t> entries;
                std::vector<int64_t> palette;
                std::vector<int64_t> labels(rows.size());
                bool needs_clustering = false;
                for (size_t i = 0; i < rows.size(); ++i) {
                    std::string key(width, '\0');
                    for (size_t k = 0; k < width; ++k)
                        key[k] = static_cast<char>(table.index(sh.ptr<float>()[rows[i] * width + k]));
                    const auto [found, inserted] = entries.try_emplace(key, entries.size());
                    if (inserted) {
                        if (entries.size() > 65536) {
                            needs_clustering = true;
                            break;
                        }
                        for (const unsigned char value : key)
                            palette.push_back(value);
                    }
                    labels[i] = found->second;
                }
                if (needs_clustering) {
                    update(40, "Clustering Animated SOG SH palette");
                    const auto active_n = rows.size();
                    const auto coeffs = static_cast<uint32_t>(width / 3);
                    core::Tensor active_sh_cpu;
                    if (active_n == static_cast<size_t>(model.size())) {
                        active_sh_cpu = sh;
                    } else {
                        active_sh_cpu = core::Tensor::empty({active_n, coeffs, 3}, core::Device::CPU, core::DataType::Float32);
                        const auto* src_sh = sh.ptr<float>();
                        auto* dst_sh = active_sh_cpu.ptr<float>();
                        for (size_t i = 0; i < active_n; ++i)
                            std::copy_n(src_sh + rows[i] * width, width, dst_sh + i * width);
                    }
                    const auto canonical = active_sh_cpu.gpu();
                    auto swizzled = core::Tensor::zeros({core::sh_swizzled_float_count(active_n, coeffs)}, core::Device::GPU);
                    core::sh_codec(canonical, swizzled,
                                   {.source_format = core::ShFormat::Canonical,
                                    .destination_format = core::ShFormat::Float32,
                                    .source_rows = active_n,
                                    .destination_rows = active_n,
                                    .count = active_n,
                                    .source_rest = coeffs,
                                    .destination_rest = coeffs});
                    auto [centroids, assignment] = emeans_sh_swizzled(swizzled, static_cast<int>(active_n), static_cast<int>(coeffs), 4096);
                    if (!centroids.is_valid() || !assignment.is_valid() || !centroids.numel())
                        throw std::runtime_error("Cannot cluster the Animated SOG spherical harmonic palette");
                    centroids = centroids.cpu().contiguous();
                    assignment = assignment.cpu().contiguous();
                    table = AttributeTable(centroids);
                    palette.resize(centroids.numel());
                    for (size_t k = 0; k < palette.size(); ++k)
                        palette[k] = table.index(centroids.ptr<float>()[k]);
                    for (size_t i = 0; i < active_n; ++i)
                        labels[i] = assignment.ptr<int32_t>()[i];
                }
                const auto palette_count = palette.size() / width;
                push_stream("shlabels", 1, labels);
                streams.push_back(asog::encode_stream("shpalette", palette_count, width, palette));
                manifest["shN"] = {{"count", palette_count}, {"coeffs", width / 3}, {"codebook", table.values}};
            }
            const auto qduration = [&](double value) { return duration_min == duration_max ? INT64_C(0) : quantize((value - duration_min) * 65535 / (duration_max - duration_min)); };
            add("mu", 1, [&](size_t i, size_t row, auto values) {
                if (!(flags[i] & 1))
                    values[0] = quantize((motion_rows.at(row)[0] - range.first_seconds - clips[flags[i] / 2].local_origin / rate) * 2048);
            });
            add("logsigma", 1, [&](size_t i, size_t row, auto values) {
                if (!(flags[i] & 1))
                    values[0] = qduration(motion_rows.at(row)[1]);
            });
            add("anchor", 3, [&](size_t, size_t row, auto values) {
                const auto& motion = motion_rows.at(row);
                if (motion[2] != 1)
                    for (size_t k = 0; k < 3; ++k)
                        values[k] = quantize(motion[3 + k] / anchor_step);
            });
            const auto quant = asog::MotionQuantization::parse(manifest);
            double max_quant_position_error = 0.0;
            std::vector<int64_t> translation(rows.size() * 5);
            add("omega", 9, [&](size_t i, size_t row, auto values) {
                const auto& r = motion_rows.at(row);
                if (r[2] == 1)
                    return;
                const int64_t qdur = qduration(r[1]);
                const double life = support_scale * std::exp(std::lerp(duration_min, duration_max, qdur / 65535.0));
                Vec quantized_xyz{};
                Vec relative{};
                std::array<int64_t, 3> qanchor{};
                for (size_t k = 0; k < 3; ++k) {
                    const auto log = std::lerp(minimum[k], maximum[k], qmean(means.ptr<float>()[row * 3 + k], k) / 65535.0);
                    quantized_xyz[k] = std::copysign(std::expm1(std::abs(log)), log);
                    qanchor[k] = quantize(r[3 + k] / anchor_step);
                    relative[k] = quantized_xyz[k] - qanchor[k] * anchor_step;
                }
                const auto step = position_step / std::max(std::sqrt(dot(relative, relative)), min_radius);
                std::array<Vec, 3> scaled{};
                for (size_t k = 0; k < 3; ++k) {
                    for (size_t axis = 0; axis < 3; ++axis) {
                        const double angular = r[6 + axis] + r[12 + 6 * k + axis];
                        values[k * 3 + axis] = quantize(angular * life / step);
                        scaled[k][axis] = values[k * 3 + axis] * step;
                    }
                }
                const auto blend = [](const auto& curve, double t) {
                    Vec value{};
                    for (size_t k = 0; k < 3; ++k)
                        value[k] = (1 - t) * (1 - t) * curve[0][k] + 2 * t * (1 - t) * curve[1][k] + t * t * curve[2][k];
                    return value;
                };
                double reference = INFINITY;
                for (size_t s = 0; s < reference_samples; ++s) {
                    const double t = static_cast<double>(s) / (reference_samples - 1);
                    const auto w = blend(scaled, t);
                    reference = std::min(reference, std::sqrt(dot(w, w)));
                }
                const auto qstep = std::max(reference, 1e-9) * position_step / life / life;
                asog::QuantizedMotion encoded{};
                encoded.center = quantize((r[0] - range.first_seconds - clips[flags[i] / 2].local_origin / rate) * 2048);
                encoded.duration = qdur;
                encoded.anchor = qanchor;
                for (size_t k = 0; k < 9; ++k)
                    encoded.rotation[k] = values[k];
                for (size_t k = 0; k < core::axial_quartic_slots.size(); ++k) {
                    translation[i * 5 + k] = quantize(r[core::axial_quartic_slots[k]] / qstep);
                    encoded.translation[k] = translation[i * 5 + k];
                }
                const auto decoded = asog::decode_motion(quant, encoded, quantized_xyz);
                core::TemporalSplatRow decoded_row{};
                decoded_row[0] = decoded.center + range.first_seconds + clips[flags[i] / 2].local_origin / rate;
                decoded_row[1] = decoded.log_duration;
                decoded_row[2] = core::axial_quartic_motion_tag;
                for (size_t k = 0; k < 3; ++k)
                    decoded_row[3 + k] = decoded.anchor[k];
                for (size_t k = 0; k < 3; ++k)
                    for (size_t axis = 0; axis < 3; ++axis)
                        decoded_row[12 + 6 * k + axis] = decoded.rotation[3 * k + axis];
                for (size_t k = 0; k < core::axial_quartic_slots.size(); ++k)
                    decoded_row[core::axial_quartic_slots[k]] = decoded.axial_dot[k];
                const auto src_motion = core::decode_temporal_motion_row(r);
                const auto dst_motion = core::decode_temporal_motion_row(decoded_row);
                const glm::dvec3 orig_xyz(means.ptr<float>()[row * 3], means.ptr<float>()[row * 3 + 1], means.ptr<float>()[row * 3 + 2]);
                const glm::dvec3 quant_xyz(quantized_xyz[0], quantized_xyz[1], quantized_xyz[2]);
                const glm::dquat identity(1.0, 0.0, 0.0, 0.0);
                const double t0 = std::clamp(r[0] - life, range.first_seconds, range.last_seconds);
                const double t1 = std::clamp(r[0], range.first_seconds, range.last_seconds);
                const double t2 = std::clamp(r[0] + life, range.first_seconds, range.last_seconds);
                for (const double sample_t : {t0, t1, t2}) {
                    const auto a = core::evaluate_temporal_motion(orig_xyz, identity, src_motion, sample_t);
                    const auto b = core::evaluate_temporal_motion(quant_xyz, identity, dst_motion, sample_t);
                    const double err = glm::length(a.mean - b.mean);
                    if (std::isfinite(err))
                        max_quant_position_error = std::max(max_quant_position_error, err);
                }
            });
            LOG_INFO("Animated SOG export post-quantization max position error: {:.6g} (position_step={:.6g}, scene_diag={:.6g})",
                     max_quant_position_error, position_step, scene_diag);
            push_stream("g", 5, translation);
            push_stream("flags", 1, flags);
            uint64_t payload_size = 0;
            const auto describe_streams = [&](auto& collection, auto& descriptors) {
                for (auto& stream : collection) {
                    stream.descriptor["byteOffset"] = payload_size;
                    payload_size += stream.bytes.size();
                    descriptors.push_back(stream.descriptor);
                }
            };
            describe_streams(streams, manifest["streams"]);
            if (segmented) {
                manifest["segments"] = json::array();
                std::vector<size_t> order(segments.size());
                for (size_t i = 0; i < order.size(); ++i)
                    order[i] = i;
                std::ranges::stable_sort(order, {}, [&](size_t i) { return clips[i].active_start; });
                for (const auto i : order) {
                    auto& segment = segments[i];
                    if (segment.rows.empty())
                        continue;
                    const auto start = payload_size;
                    json entry{{"clips", json::array({i})}, {"count", segment.rows.size()}, {"byteOffset", start}, {"timeStart", clips[i].active_start / rate}, {"timeEnd", clips[i].active_end / rate}, {"streams", json::array()}};
                    describe_streams(segment.streams, entry["streams"]);
                    entry["byteLength"] = payload_size - start;
                    manifest["segments"].push_back(std::move(entry));
                    for (auto& stream : segment.streams)
                        streams.push_back(std::move(stream));
                }
            }
            const auto text = manifest.dump();
            const uint64_t payload_offset = (64 + text.size() + 63) & ~uint64_t{63};
            const animated::Header header{{'A', 'S', 'O', 'G'}, 0, 0, 64, text.size(), payload_offset, payload_size};
            ScopedAtomicOutputFile staged(output);
            std::ofstream out;
            if (!core::open_file_for_write(staged.temp_path(), std::ios::binary, out))
                return make_error(ErrorCode::PATH_NOT_WRITABLE, "Cannot create Animated SOG output", output);
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out.write(reinterpret_cast<const char*>(&header), sizeof(header));
            out.write(text.data(), text.size());
            constexpr std::array<char, 64> padding{};
            out.write(padding.data(), payload_offset - sizeof(header) - text.size());
            uint64_t written = 0;
            const auto write_payload = [&](std::span<const std::byte> bytes) {
                while (!bytes.empty()) {
                    update(65 + static_cast<float>(34.0 * written / payload_size), "Writing Animated SOG");
                    const auto chunk = bytes.first(std::min<size_t>(bytes.size(), 4 * 1024 * 1024));
                    out.write(reinterpret_cast<const char*>(chunk.data()), chunk.size());
                    written += chunk.size();
                    bytes = bytes.subspan(chunk.size());
                }
            };
            for (const auto& stream : streams)
                write_payload(stream.bytes);
            out.close();
            update(100, "Writing Animated SOG");
            return staged.commit();
        } catch (const LoadCancelledError& error) {
            return make_error(ErrorCode::CANCELLED, error.what(), output);
        } catch (const std::exception& error) {
            return make_error(ErrorCode::ENCODING_FAILED, error.what(), output);
        }
    }
} // namespace lfs::io
